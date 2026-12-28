"""Tail-EMA, Role-Decoupled Expert-Clock EMA (EC-EMA), and Zero-Backward
Post-EMA Router-Bias Recalibration for Mini-MoE.
"""

from __future__ import annotations

import copy
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

from shared.verify import eval_bpb  # noqa: E402
from .model import MiniMoETransformer  # noqa: E402


def _is_routed_expert_param(name: str) -> bool:
    return (".moe.w_gate" in name) or (".moe.w_up" in name) or (".moe.w_down" in name)


class RoleDecoupledEMA:
    """Tracks standard global Tail-EMA (gamma=1.0) AND multiple Role-Decoupled
    Expert-Clock EMA shadows (e.g., gamma in {0.5, 0.25}) simultaneously with
    exact unbiased normalization (`1 - beta^num_updates`) so pre-decay anchor
    weights NEVER cause stale lag.

    Default `beta_dense=0.97` gives ~33-step effective averaging horizon over the
    WSD decay tail (vs `beta=0.995` which retained 20.1% stale weight at 320 steps!):
      - Dense (`gamma=1.0`):  beta = 0.970 (~33 steps)
      - Expert (`gamma=0.5`): beta = 0.97^0.5 = 0.985 (~66 steps)
      - Expert (`gamma=0.25`): beta = 0.97^0.25 = 0.992 (~132 steps)
    """

    def __init__(
        self,
        model: MiniMoETransformer,
        beta_dense: float = 0.97,
        gammas: Sequence[float] = (1.0, 0.5, 0.25),
        storage_dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ):
        self.beta_dense = float(beta_dense)
        self.gammas = tuple(float(g) for g in gammas)
        self.storage_dtype = storage_dtype
        self.device = device
        self.initialized = False
        self.num_updates = 0
        self.shadows: Dict[float, Dict[str, torch.Tensor]] = {}
        self.router_biases: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _init_from_model(self, model: MiniMoETransformer) -> None:
        self.shadows = {}
        for g in self.gammas:
            sd: Dict[str, torch.Tensor] = {}
            for name, p in model.named_parameters():
                t = torch.zeros_like(p.detach(), dtype=self.storage_dtype)
                if self.device is not None:
                    t = t.to(self.device)
                sd[name] = t
            self.shadows[g] = sd
        self.router_biases = {
            f"blocks.{blk.layer_idx}.moe.router_bias": torch.zeros_like(blk.moe.router_bias.detach())
            for blk in model.blocks
            if blk.is_moe
        }
        self.initialized = True
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: MiniMoETransformer) -> None:
        if not self.initialized:
            self._init_from_model(model)

        self.num_updates += 1
        for g in self.gammas:
            sd = self.shadows[g]
            b_dense = self.beta_dense
            b_exp = self.beta_dense ** g
            for name, p in model.named_parameters():
                b = b_exp if _is_routed_expert_param(name) else b_dense
                src = p.detach()
                buf = sd[name]
                if buf.device != src.device:
                    src = src.to(buf.device)
                # Unbiased EMA accumulator (normalized by 1 - b^num_updates on apply)
                blended = buf.float().mul_(b).add_(src.float(), alpha=1.0 - b)
                buf.copy_(blended.to(buf.dtype))

        b_dense = self.beta_dense
        for blk in model.blocks:
            if blk.is_moe:
                k = f"blocks.{blk.layer_idx}.moe.router_bias"
                self.router_biases[k].mul_(b_dense).add_(blk.moe.router_bias.detach(), alpha=1.0 - b_dense)

    @contextmanager
    def apply_shadow(self, model: MiniMoETransformer, gamma: float = 1.0, use_ema_bias: bool = False):
        """Temporarily swap model parameters (and optionally router biases) with bias-corrected EMA shadow."""
        if not self.initialized or self.num_updates == 0:
            yield
            return
        if gamma not in self.shadows:
            raise KeyError(f"Shadow gamma={gamma} not tracked (available: {self.gammas}).")

        orig_params = {name: p.detach().clone() for name, p in model.named_parameters()}
        orig_biases = {
            blk.layer_idx: blk.moe.router_bias.detach().clone()
            for blk in model.blocks
            if blk.is_moe
        }
        try:
            with torch.no_grad():
                sd = self.shadows[gamma]
                bc_dense = 1.0 - (self.beta_dense ** self.num_updates)
                bc_exp = 1.0 - ((self.beta_dense ** gamma) ** self.num_updates)
                for name, p in model.named_parameters():
                    bc = bc_exp if _is_routed_expert_param(name) else bc_dense
                    val = sd[name].float() / max(bc, 1e-12)
                    p.copy_(val.to(device=p.device, dtype=p.dtype))
                if use_ema_bias:
                    for blk in model.blocks:
                        if blk.is_moe:
                            k = f"blocks.{blk.layer_idx}.moe.router_bias"
                            val_b = self.router_biases[k].float() / max(bc_dense, 1e-12)
                            blk.moe.router_bias.copy_(val_b.to(blk.moe.router_bias.device))
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    p.copy_(orig_params[name])
                for blk in model.blocks:
                    if blk.is_moe:
                        blk.moe.router_bias.copy_(orig_biases[blk.layer_idx])

    def state_dict(self) -> Dict:
        return {
            "beta_dense": self.beta_dense,
            "gammas": self.gammas,
            "initialized": self.initialized,
            "num_updates": self.num_updates,
            "shadows": {str(g): {k: v.cpu() for k, v in sd.items()} for g, sd in self.shadows.items()},
            "router_biases": {k: v.cpu() for k, v in self.router_biases.items()},
        }

    def load_state_dict(self, state: Dict) -> None:
        self.beta_dense = float(state["beta_dense"])
        self.gammas = tuple(float(g) for g in state["gammas"])
        self.initialized = bool(state["initialized"])
        self.num_updates = int(state["num_updates"])
        self.shadows = {
            float(g): {
                k: v.to(device=self.device if self.device is not None else v.device, dtype=self.storage_dtype)
                for k, v in sd.items()
            }
            for g, sd in state["shadows"].items()
        }
        self.router_biases = {k: v.clone() for k, v in state["router_biases"].items()}


@torch.no_grad()
def _measure_routing_balance(
    model: MiniMoETransformer,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Run forward-only pass on calibration/eval batches to measure exact routing CV & MaxVio."""
    moe_layers = model.moe_layers()
    if not moe_layers:
        return {"cv": 0.0, "max_vio": 0.0, "dead_experts": 0.0}

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    was_training = model.training
    model.eval()
    model.set_step_count_accumulation(True)
    model.reset_moe_step_counts()
    try:
        for x, _ in batches:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                model.forward_hidden(x)
        cvs, max_vios, deads = [], [], []
        for moe in moe_layers:
            c = moe.step_expert_counts.float()
            mean_c = c.mean().clamp_min(1e-8)
            cvs.append(float((c.std(unbiased=False) / mean_c).item()))
            max_vios.append(float(((c.max() - mean_c) / mean_c).item()))
            deads.append(float((c == 0).float().mean().item()))
        return {
            "cv": sum(cvs) / len(cvs),
            "max_vio": max(max_vios),
            "dead_experts": sum(deads) / len(deads),
        }
    finally:
        model.set_step_count_accumulation(False)
        model.reset_moe_step_counts()
        if was_training:
            model.train()


@torch.no_grad()
def recalibrate_ema_bias(
    model: MiniMoETransformer,
    calib_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    val_loader=None,
    bytes_per_token: Optional[float] = None,
    n_steps: int = 16,
    ki: float = 0.01,
    kd: float = 0.004,
    eqb_blend: float = 0.5,
    max_val_batches: Optional[int] = None,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Zero-backward Post-EMA Router-Bias Recalibration (~2s on A100 for 16 batches).

    Freezes ALL model weights (runs entirely inside `@torch.no_grad()`, zero backward!)
    and updates ONLY each MoE layer's `router_bias` `b_e` on the averaged weights `W_r`
    via bounded `tanh` Qwen ID Balancing (max step <= 0.025 on [0, 1] sigmoid scores)
    with a strict **monotone safety guard**: snapshots initial bias and tracks the
    lowest-CV bias per step on the calibration probe, guaranteeing `after_cv <= before_cv`.
    """
    device = next(model.parameters()).device
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    was_training = model.training
    model.eval()

    batches = list(calib_batches)
    if len(batches) == 0:
        raise ValueError("calib_batches must be non-empty.")

    probe_batches = batches[: min(4, len(batches))]

    def _eval_val() -> Tuple[Optional[float], Optional[float]]:
        if val_loader is None or bytes_per_token is None:
            return None, None
        if hasattr(val_loader, "set_step"):
            val_loader.set_step(0)

        def _fwd_ce(x, y):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(x, y, return_dict=True)
                return out["ce_loss"]

        res = eval_bpb(_fwd_ce, val_loader, bytes_per_token, max_batches=max_val_batches)
        return float(res["bpb"]), float(res["nats"])

    # Measure BEFORE recalibration & snapshot initial biases for monotone safety guard
    before_route = _measure_routing_balance(model, probe_batches, device, use_bf16=use_bf16)
    before_bpb, before_nats = _eval_val()

    moe_layers = model.moe_layers()
    best_biases = [moe.router_bias.detach().clone() for moe in moe_layers]
    best_cv = before_route["cv"]

    for moe in moe_layers:
        moe.has_prev_error.fill_(False)
        moe.prev_load_error.zero_()

    # Run `n_steps` forward-only calibration updates with bounded tanh error (max step <= 0.025!)
    # Check probe CV every 4 steps (and final step) to keep strictly best bias snapshot.
    model.set_step_count_accumulation(False)
    gain_scale = 1.0 + 0.5 * float(eqb_blend)
    for step_idx in range(n_steps):
        x, _ = batches[step_idx % len(batches)]
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            model.forward_hidden(x)
        decay = 1.0 - 0.5 * (step_idx / max(1, n_steps - 1))
        # Bounded tanh err in (-1, 1) => max per-step shift <= step_ki + 2*step_kd <= 0.025
        step_ki = min(0.015, ki * gain_scale * decay)
        step_kd = min(0.005, kd * gain_scale * decay)
        for moe in moe_layers:
            moe.update_id_balancing_bias(counts=moe.last_expert_counts, ki=step_ki, kd=step_kd)

        if ((step_idx + 1) % 4 == 0) or (step_idx == n_steps - 1):
            cand_route = _measure_routing_balance(model, probe_batches, device, use_bf16=use_bf16)
            if cand_route["cv"] < best_cv:
                best_cv = cand_route["cv"]
                best_biases = [moe.router_bias.detach().clone() for moe in moe_layers]

    # Restore strictly best bias snapshot (guarantees after_cv <= before_cv!)
    for moe, b_best in zip(moe_layers, best_biases):
        moe.router_bias.copy_(b_best)

    # Measure AFTER recalibration
    after_route = _measure_routing_balance(model, probe_batches, device, use_bf16=use_bf16)
    after_bpb, after_nats = _eval_val()

    if was_training:
        model.train()

    result: Dict[str, float] = {
        "before_cv": before_route["cv"],
        "after_cv": after_route["cv"],
        "cv_reduction_pct": (
            100.0 * (before_route["cv"] - after_route["cv"]) / max(before_route["cv"], 1e-8)
            if before_route["cv"] > 0.0
            else 0.0
        ),
        "before_max_vio": before_route["max_vio"],
        "after_max_vio": after_route["max_vio"],
        "before_dead_experts": before_route["dead_experts"],
        "after_dead_experts": after_route["dead_experts"],
        "calib_steps": float(n_steps),
    }
    if before_bpb is not None and after_bpb is not None:
        result["before_val_bpb"] = before_bpb
        result["after_val_bpb"] = after_bpb
        result["delta_val_bpb"] = after_bpb - before_bpb
        result["before_val_nats"] = float(before_nats)
        result["after_val_nats"] = float(after_nats)
    return result


@torch.no_grad()
def evaluate_ema_with_recalibration(
    model: MiniMoETransformer,
    ema: RoleDecoupledEMA,
    calib_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    val_loader,
    bytes_per_token: float,
    n_calib_steps: int = 16,
    max_val_batches: Optional[int] = None,
    use_bf16: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Evaluate every tracked Role-Decoupled EMA shadow gamma BEFORE and AFTER
    zero-backward Post-EMA Bias Recalibration without mutating the live model.
    """
    report: Dict[str, Dict[str, float]] = {}
    for g in ema.gammas:
        # 1. With raw last-step bias -> recalibrated
        with ema.apply_shadow(model, gamma=g, use_ema_bias=False):
            res_raw = recalibrate_ema_bias(
                model,
                calib_batches=calib_batches,
                val_loader=val_loader,
                bytes_per_token=bytes_per_token,
                n_steps=n_calib_steps,
                max_val_batches=max_val_batches,
                use_bf16=use_bf16,
            )
            report[f"gamma_{g:g}_from_raw_bias"] = res_raw
        # 2. With EMA-averaged bias -> recalibrated
        with ema.apply_shadow(model, gamma=g, use_ema_bias=True):
            res_ema_b = recalibrate_ema_bias(
                model,
                calib_batches=calib_batches,
                val_loader=val_loader,
                bytes_per_token=bytes_per_token,
                n_steps=n_calib_steps,
                max_val_batches=max_val_batches,
                use_bf16=use_bf16,
            )
            report[f"gamma_{g:g}_from_ema_bias"] = res_ema_b
    return report
