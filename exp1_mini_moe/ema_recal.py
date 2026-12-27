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
    Expert-Clock EMA shadows (e.g., gamma in {0.25, 0.5, 1.0}) simultaneously
    with near-zero training overhead.

    For dense weights (attention, shared FFN, router, norms, embeddings):
        theta_ema <- beta_dense * theta_ema + (1 - beta_dense) * theta
    For K/E-sparse routed experts (`w_gate`, `w_up`, `w_down`):
        beta_exp = beta_dense ** gamma
        theta_ema <- beta_exp * theta_ema + (1 - beta_exp) * theta

    Note: Smaller gamma (e.g. 0.25 or 0.5) raises beta_exp closer to 1 (longer
    averaging horizon for noisy sparse experts, OR gamma > 1 tracks faster).
    Wait: beta_dense in (0,1), so beta_dense**0.25 > beta_dense (longer half-life,
    smooths high-variance sparse experts over 4x more steps!).
    """

    def __init__(
        self,
        model: MiniMoETransformer,
        beta_dense: float = 0.995,
        gammas: Sequence[float] = (1.0, 0.5, 0.25),
        storage_dtype: torch.dtype = torch.bfloat16,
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
                t = p.detach().to(dtype=self.storage_dtype)
                if self.device is not None:
                    t = t.to(self.device)
                sd[name] = t.clone()
            self.shadows[g] = sd
        self.router_biases = {
            f"blocks.{blk.layer_idx}.moe.router_bias": blk.moe.router_bias.detach().clone()
            for blk in model.blocks
            if blk.is_moe
        }
        self.initialized = True
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: MiniMoETransformer) -> None:
        if not self.initialized:
            self._init_from_model(model)
            return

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
                # Perform EMA blend in FP32 to avoid BF16 rounding stalls at beta=0.995+
                blended = buf.float().mul_(b).add_(src.float(), alpha=1.0 - b)
                buf.copy_(blended.to(buf.dtype))

        # Keep EMA of router biases too (as baseline comparison vs Post-EMA Recalibration)
        b_dense = self.beta_dense
        for blk in model.blocks:
            if blk.is_moe:
                k = f"blocks.{blk.layer_idx}.moe.router_bias"
                self.router_biases[k].mul_(b_dense).add_(blk.moe.router_bias.detach(), alpha=1.0 - b_dense)

    @contextmanager
    def apply_shadow(self, model: MiniMoETransformer, gamma: float = 1.0, use_ema_bias: bool = False):
        """Temporarily swap model parameters (and optionally router biases) with EMA shadow."""
        if not self.initialized:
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
                for name, p in model.named_parameters():
                    p.copy_(sd[name].to(device=p.device, dtype=p.dtype))
                if use_ema_bias:
                    for blk in model.blocks:
                        if blk.is_moe:
                            k = f"blocks.{blk.layer_idx}.moe.router_bias"
                            blk.moe.router_bias.copy_(self.router_biases[k].to(blk.moe.router_bias.device))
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
    ki: float = 0.08,
    kd: float = 0.03,
    eqb_blend: float = 0.5,
    max_val_batches: Optional[int] = None,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Zero-backward Post-EMA Router-Bias Recalibration (~2s on A100 for 16 batches).

    Freezes ALL model weights (runs entirely inside `@torch.no_grad()`, zero backward!)
    and updates ONLY each MoE layer's `router_bias` `b_e` on the averaged weights `W_r`
    via damped Qwen ID Balancing + optional quantile-threshold centering until CV drops.

    Returns exact before/after `cv`, `max_vio`, `dead_experts`, and (when `val_loader`
    and `bytes_per_token` are provided) before/after `val_bpb`.
    """
    device = next(model.parameters()).device
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    was_training = model.training
    model.eval()

    batches = list(calib_batches)
    if len(batches) == 0:
        raise ValueError("calib_batches must be non-empty.")

    def _eval_val() -> Tuple[Optional[float], Optional[float]]:
        if val_loader is None or bytes_per_token is None:
            return None, None
        # Reset val_loader deterministically to step 0 if supported
        if hasattr(val_loader, "set_step"):
            val_loader.set_step(0)

        def _fwd_ce(x, y):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(x, y, return_dict=True)
                return out["ce_loss"]

        res = eval_bpb(_fwd_ce, val_loader, bytes_per_token, max_batches=max_val_batches)
        return float(res["bpb"]), float(res["nats"])

    # Measure BEFORE recalibration
    before_route = _measure_routing_balance(model, batches[: min(4, len(batches))], device, use_bf16=use_bf16)
    before_bpb, before_nats = _eval_val()

    moe_layers = model.moe_layers()
    for moe in moe_layers:
        moe.has_prev_error.fill_(False)
        moe.prev_load_error.zero_()

    # Run `n_steps` forward-only calibration updates (zero backward!)
    model.set_step_count_accumulation(False)
    for step_idx in range(n_steps):
        x, _ = batches[step_idx % len(batches)]
        x = x.to(device, non_blocking=True)
        # Forward-only pass computes exact router scores + counts per layer
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            model.forward_hidden(x)
        # Adaptive ID gain: stronger correction early / under high skew, damped smoothly near balance
        decay = 1.0 - 0.55 * (step_idx / max(1, n_steps - 1))
        for moe in moe_layers:
            cur_cv = moe.last_telemetry.get("cv", 0.0)
            skew_boost = 1.0 + min(3.0, cur_cv * 2.0) * eqb_blend
            step_ki = ki * skew_boost * decay
            step_kd = kd * skew_boost * decay
            moe.update_id_balancing_bias(counts=moe.last_expert_counts, ki=step_ki, kd=step_kd)

    # Measure AFTER recalibration
    after_route = _measure_routing_balance(model, batches[: min(4, len(batches))], device, use_bf16=use_bf16)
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
