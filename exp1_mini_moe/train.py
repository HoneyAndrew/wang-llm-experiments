"""Training CLI for Experiment 1: Mini-MoE Optimization & 2-Stage Scaling Ladder.

Supports:
  --mode gate0       : 50-step A100 speed / NS-5 / VRAM microbenchmark
  --mode single      : Single training run with WSD schedule, unbiased Tail-EMA/EC-EMA,
                       monotone Post-EMA Bias Recalibration, Drive checkpointing & resume
  --mode day1_suite  : Complete Day-1 1x A100 Colab suite:
                       Block 1 (B0, B2+ 3-pt LR sweep, B2+Compass) +
                       Block 2 (EC-EMA + 16-batch BiasRecal + Scale A-Stress S0/S1/S2/S3)
  --mode day1_retest : Fast surgical 5-run A100 re-test (~10-14 CU, ~60-80 min) reusing
                       cached 32k FineWeb-Edu shards: 1x Scale A-MoE health/EMA check +
                       4x Scale A-Stress shootout (S0/S1/S2/S3) at locked LR=0.0134
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

from shared.checkpoint import DriveSyncManager  # noqa: E402
from shared.data import TokenShardLoader, create_synthetic_shards  # noqa: E402
from shared.losses import nats_to_bpb  # noqa: E402
from shared.verify import eval_bpb, seed_everything  # noqa: E402

from exp1_mini_moe.ema_recal import (  # noqa: E402
    RoleDecoupledEMA,
    evaluate_ema_with_recalibration,
)
from exp1_mini_moe.model import MiniMoETransformer, MoEConfig, get_preset_config  # noqa: E402
from exp1_mini_moe.optim import build_exp1_optimizer  # noqa: E402


@dataclass
class TrainConfig:
    preset: str = "scale_a_moe"
    variant: str = "b2plus"  # b0, b1_adamw, b2plus, b2_compass, ag_stepwd, ag_muon_v2, ag_normuon_v2
    steps: int = 1600
    batch_tokens: int = 65536
    micro_batch_size: int = 16
    lr_muon: float = 0.02
    lr_adam: float = 3e-4
    weight_decay: float = 0.1
    momentum: float = 0.95
    grad_clip: float = 1.0
    router_opt: str = "adamw"
    use_energy_cal: bool = True
    r_min: float = 0.15
    r_max: float = 2.0
    ag_power: float = 0.5
    # WSD schedule fractions: 5% warmup, 75% stable, 20% decay to 0.1x
    warmup_frac: float = 0.05
    decay_frac: float = 0.20
    min_lr_ratio: float = 0.10
    # Unbiased Tail-EMA / EC-EMA tracked during final 20% steps (beta=0.97 -> ~33-step window, zero stale lag)
    ema_beta_dense: float = 0.97
    ema_gammas: Tuple[float, ...] = (1.0, 0.5, 0.25)
    ema_calib_steps: int = 16
    # Infrastructure
    seed: int = 1337
    data_dir: str = "/content/data"
    out_dir: str = "/content/runs/exp1"
    drive_dir: Optional[str] = None
    log_interval: int = 50
    eval_interval: int = 400
    ckpt_interval: int = 500
    max_val_batches: Optional[int] = 64
    resume: bool = False
    compile_model: bool = False
    use_bf16: bool = True
    device: str = "auto"
    run_ema_recal: bool = True


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
    min_lr_ratio: float = 0.10,
) -> float:
    """Warmup-Stable-Decay (WSD) LR multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)

    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < decay_start:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    return 1.0 - (1.0 - min_lr_ratio) * progress


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _load_data_meta(data_dir: Path) -> Dict[str, Any]:
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run shared.data.stage_fineweb_edu() or create_synthetic_shards() first."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compile_dense_submodules(model: MiniMoETransformer) -> None:
    """Compile dense attention & shared FFN submodules without inducing dynamic-shape
    recompilation stalls on jagged MoE expert routing.
    """
    if not hasattr(torch, "compile"):
        return
    for blk in model.blocks:
        blk.attn = torch.compile(blk.attn, mode="default")
        if blk.is_moe and blk.moe.shared_expert is not None:
            blk.moe.shared_expert = torch.compile(blk.moe.shared_expert, mode="default")
        elif not blk.is_moe:
            blk.ffn = torch.compile(blk.ffn, mode="default")


def _compute_spike_burden(loss_history: List[float], window: int = 21) -> float:
    """EnergyCal-style thresholded loss-spike burden: cumulative excess loss above
    rolling median + 3 * MAD-estimated sigma.
    """
    if len(loss_history) < 5:
        return 0.0
    burden = 0.0
    half = window // 2
    for i, val in enumerate(loss_history):
        lo = max(0, i - half)
        hi = min(len(loss_history), i + half + 1)
        win = loss_history[lo:hi]
        med = statistics.median(win)
        abs_dev = [abs(v - med) for v in win]
        mad_sigma = 1.4826 * statistics.median(abs_dev)
        thresh = med + max(0.05, 3.0 * mad_sigma)
        if val > thresh:
            burden += val - thresh
    return float(burden)


def run_gate0_benchmark(
    preset: str = "scale_a_moe",
    steps: int = 50,
    warmup_steps: int = 10,
    batch_tokens: int = 65536,
    micro_batch_size: int = 16,
    compile_model: bool = True,
    device_str: str = "auto",
) -> Dict[str, Any]:
    """Gate 0 microbenchmark: verifies throughput >= 180k tok/s, NS-5 < 5%, VRAM < 8 GB on A100."""
    device = _resolve_device(device_str)
    use_bf16 = device.type == "cuda"
    seed_everything(1337)

    cfg = get_preset_config(preset)
    model = MiniMoETransformer(cfg).to(device)
    if compile_model and device.type == "cuda":
        _compile_dense_submodules(model)

    opt = build_exp1_optimizer(
        model,
        variant="b2plus",
        lr_muon=0.0134,
        lr_adam=3e-4,
        router_opt="adamw",
        compile_polar_express=(compile_model and device.type == "cuda"),
    )
    tokens_per_mb = micro_batch_size * cfg.seq_len
    grad_accum = max(1, batch_tokens // tokens_per_mb)
    eff_batch_tokens = grad_accum * tokens_per_mb

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x_syn = torch.randint(0, cfg.vocab_size, (micro_batch_size, cfg.seq_len), device=device)
    y_syn = torch.randint(0, cfg.vocab_size, (micro_batch_size, cfg.seq_len), device=device)

    step_times: List[float] = []
    opt_times: List[float] = []

    model.train()
    for step in range(warmup_steps + steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        model.set_step_count_accumulation(True)
        model.reset_moe_step_counts()

        for _ in range(grad_accum):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(x_syn, y_syn) / float(grad_accum)
            loss.backward()

        model.set_step_count_accumulation(False)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_opt0 = time.perf_counter()
        opt.step()
        model.update_all_id_biases()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        if step >= warmup_steps:
            step_times.append(t1 - t0)
            opt_times.append(t1 - t_opt0)

    mean_step_s = sum(step_times) / max(1, len(step_times))
    mean_opt_ms = 1000.0 * (sum(opt_times) / max(1, len(opt_times)))
    tok_per_sec = eff_batch_tokens / max(mean_step_s, 1e-9)
    opt_pct = 100.0 * (mean_opt_ms / 1000.0) / max(mean_step_s, 1e-9)

    p_counts = model.count_parameters()
    flops_per_tok = 6.0 * (p_counts["active_non_emb"] + cfg.vocab_size * cfg.d_model) + 12.0 * cfg.n_layers * cfg.d_model * cfg.seq_len
    est_mfu = (flops_per_tok * tok_per_sec) / 312e12 if device.type == "cuda" else 0.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    )

    gate_pass = (
        (tok_per_sec >= 180_000.0 and opt_pct <= 5.0 and peak_vram_gb <= 8.0)
        if device.type == "cuda" and preset == "scale_a_moe"
        else True
    )

    report = {
        "preset": preset,
        "device": str(device),
        "params": p_counts,
        "eff_batch_tokens": eff_batch_tokens,
        "grad_accum": grad_accum,
        "mean_step_ms": mean_step_s * 1000.0,
        "mean_opt_ms": mean_opt_ms,
        "opt_pct": opt_pct,
        "tok_per_sec": tok_per_sec,
        "est_mfu_a100": est_mfu,
        "peak_vram_gb": peak_vram_gb,
        "est_105m_run_min": (104_857_600.0 / max(tok_per_sec, 1.0)) / 60.0,
        "gate0_pass": gate_pass,
    }
    print(json.dumps(report, indent=2))
    return report


def _try_load_completed_summary(
    out_dir: Path,
    drive_dir: Optional[str],
    preset_name: str,
    tcfg: TrainConfig,
) -> Optional[Dict[str, Any]]:
    """Return cached completed summary.json (checking local out_dir then drive_dir)
    if `completed=True` and key run parameters match, preventing completed runs from
    being overwritten with 0.0 tok/s on Colab reconnect.
    """
    candidates = [out_dir / "summary.json"]
    if drive_dir:
        candidates.append(Path(drive_dir) / "summary.json")

    for path in candidates:
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                cached = json.load(f)
        except Exception:
            continue
        if (
            cached.get("completed") is True
            and cached.get("preset") == preset_name
            and cached.get("variant") == tcfg.variant
            and int(cached.get("steps", -1)) == int(tcfg.steps)
            and int(cached.get("seed", -1)) == int(tcfg.seed)
            and abs(float(cached.get("lr_muon", -1.0)) - float(tcfg.lr_muon)) <= 1e-12
        ):
            # Restore locally if loaded from drive_dir
            local_summary = out_dir / "summary.json"
            if path != local_summary:
                out_dir.mkdir(parents=True, exist_ok=True)
                with open(local_summary, "w", encoding="utf-8") as f:
                    json.dump(cached, f, indent=2)
            return cached
    return None


def train_single_run(tcfg: TrainConfig) -> Dict[str, Any]:
    """Run one complete training + validation + Tail-EMA/BiasRecal experiment."""
    device = _resolve_device(tcfg.device)
    use_bf16 = tcfg.use_bf16 and (device.type == "cuda")
    seed_everything(tcfg.seed)

    # Resolve model preset & variant-specific overrides early so completed-run cache can match cleanly
    if tcfg.variant == "b0":
        preset_name = "dense_b0" if tcfg.preset == "scale_a_moe" else tcfg.preset
    else:
        preset_name = tcfg.preset

    out_dir = Path(tcfg.out_dir)
    if tcfg.resume:
        cached = _try_load_completed_summary(out_dir, tcfg.drive_dir, preset_name, tcfg)
        if cached is not None:
            return cached

    data_dir = Path(tcfg.data_dir)
    meta = _load_data_meta(data_dir)
    bytes_per_token = float(meta["bytes_per_token"])

    cfg_overrides: Dict[str, Any] = {}
    if tcfg.preset == "tiny_cpu":
        cfg_overrides["vocab_size"] = int(meta["vocab_size"])
    mcfg = get_preset_config(preset_name, **cfg_overrides)

    # Variant mapping
    opt_variant = "adamw" if tcfg.variant == "b1_adamw" else ("b2plus" if tcfg.variant == "b0" else tcfg.variant)
    use_energy_cal = tcfg.use_energy_cal and (opt_variant not in ("adamw",))

    model = MiniMoETransformer(mcfg).to(device)
    if tcfg.compile_model and device.type == "cuda":
        _compile_dense_submodules(model)

    optimizer = build_exp1_optimizer(
        model,
        variant=opt_variant,
        lr_muon=tcfg.lr_muon,
        lr_adam=tcfg.lr_adam,
        weight_decay=tcfg.weight_decay,
        momentum=tcfg.momentum,
        router_opt=tcfg.router_opt,
        use_energy_cal=use_energy_cal,
        r_min=tcfg.r_min,
        r_max=tcfg.r_max,
        ag_power=tcfg.ag_power,
        use_normuon=(opt_variant == "ag_normuon_v2"),
        compile_polar_express=(tcfg.compile_model and device.type == "cuda"),
    )

    tokens_per_mb = tcfg.micro_batch_size * mcfg.seq_len
    grad_accum = max(1, tcfg.batch_tokens // tokens_per_mb)
    eff_batch_tokens = grad_accum * tokens_per_mb

    train_loader = TokenShardLoader(
        str(data_dir / "train.bin"),
        batch_size=tcfg.micro_batch_size,
        seq_len=mcfg.seq_len,
        seed=tcfg.seed,
        device=str(device),
    )
    val_loader = TokenShardLoader(
        str(data_dir / "val.bin"),
        batch_size=tcfg.micro_batch_size,
        seq_len=mcfg.seq_len,
        seed=tcfg.seed + 99991,
        device=str(device),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sync_mgr = DriveSyncManager(local_dir=str(out_dir), drive_dir=tcfg.drive_dir)

    # Always store EMA shadows in FP32 to prevent BF16 7-bit mantissa rounding stalls at beta_exp=0.9924!
    ema_storage_dtype = torch.float32
    ema = RoleDecoupledEMA(
        model,
        beta_dense=tcfg.ema_beta_dense,
        gammas=tcfg.ema_gammas if mcfg.is_moe else (1.0,),
        storage_dtype=ema_storage_dtype,
        device=device,
    )
    ema_start_step = min(max(0, tcfg.steps - 1), int(round(tcfg.steps * (1.0 - tcfg.decay_frac))))

    start_step = 0
    loss_history: List[float] = []
    if tcfg.resume:
        ckpt = sync_mgr.load_checkpoint("latest.pt", map_location=str(device))
        if ckpt is not None:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if "ema" in ckpt and ckpt["ema"] is not None:
                ema.load_state_dict(ckpt["ema"])
            start_step = int(ckpt["step"])
            loss_history = list(ckpt.get("loss_history", []))
            train_loader.set_step(start_step * grad_accum)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_run_start = time.perf_counter()
    total_opt_s = 0.0
    total_tokens_processed = 0

    def _run_val() -> Dict[str, float]:
        val_loader.set_step(0)

        def _fwd_ce(x, y):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, y, return_dict=True)
                return out["ce_loss"]

        return eval_bpb(_fwd_ce, val_loader, bytes_per_token, max_batches=tcfg.max_val_batches)

    model.train()
    last_val: Dict[str, float] = {}
    for step in range(start_step, tcfg.steps):
        lr_mult = wsd_lr_multiplier(
            step,
            tcfg.steps,
            warmup_frac=tcfg.warmup_frac,
            decay_frac=tcfg.decay_frac,
            min_lr_ratio=tcfg.min_lr_ratio,
        )
        optimizer.set_lr_scale(lr_mult)
        optimizer.zero_grad(set_to_none=True)

        model.set_step_count_accumulation(True)
        model.reset_moe_step_counts()

        ce_accum = 0.0
        z_accum = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.next_batch()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, y, return_dict=True)
                loss = out["loss"] / float(grad_accum)
            loss.backward()
            ce_accum += float(out["ce_loss"].detach().item()) / float(grad_accum)
            z_accum += float(out["z_loss"].detach().item()) / float(grad_accum)

        model.set_step_count_accumulation(False)

        if tcfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)

        t_opt0 = time.perf_counter()
        optimizer.step()
        if mcfg.is_moe:
            model.update_all_id_biases()
        t_opt1 = time.perf_counter()
        total_opt_s += t_opt1 - t_opt0

        if step >= ema_start_step:
            ema.update(model)

        loss_history.append(ce_accum)
        total_tokens_processed += eff_batch_tokens

        step_num = step + 1
        should_log = (step_num == 1) or (step_num % tcfg.log_interval == 0) or (step_num == tcfg.steps)
        should_eval = (step_num % tcfg.eval_interval == 0) or (step_num == tcfg.steps)
        should_ckpt = (step_num % tcfg.ckpt_interval == 0) or (step_num == tcfg.steps)

        if should_eval:
            last_val = _run_val()

        if should_log or should_eval:
            wall_s = time.perf_counter() - t_run_start
            tel = model.routing_telemetry()
            rec: Dict[str, Any] = {
                "step": step_num,
                "tokens": step_num * eff_batch_tokens,
                "lr_mult": lr_mult,
                "train_ce_nats": ce_accum,
                "train_bpb": nats_to_bpb(ce_accum, bytes_per_token),
                "router_z_loss": z_accum,
                "wall_sec": wall_s,
                "tok_per_sec": total_tokens_processed / max(wall_s, 1e-6),
                "opt_ms_avg": 1000.0 * total_opt_s / max(1, step_num - start_step),
                "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0),
                **tel,
            }
            if should_eval and last_val:
                rec["val_nats"] = last_val["nats"]
                rec["val_bpb"] = last_val["bpb"]
            sync_mgr.log_metric(rec)

        if should_ckpt:
            sync_mgr.save_checkpoint(
                {
                    "step": step_num,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "ema": ema.state_dict() if ema.initialized else None,
                    "loss_history": loss_history,
                    "train_config": asdict(tcfg),
                    "model_config": asdict(mcfg),
                },
                name="latest.pt",
            )
            sync_mgr.sync_to_drive(force=(step_num == tcfg.steps))

    # Final validation & Post-EMA Bias Recalibration
    if not last_val:
        last_val = _run_val()

    ema_report: Dict[str, Dict[str, float]] = {}
    if tcfg.run_ema_recal and ema.initialized:
        # Collect deterministic calibration batches from training stream (zero leakage from val!)
        calib_loader = TokenShardLoader(
            str(data_dir / "train.bin"),
            batch_size=tcfg.micro_batch_size,
            seq_len=mcfg.seq_len,
            seed=tcfg.seed + 77777,
            device=str(device),
        )
        calib_batches = [calib_loader.next_batch() for _ in range(tcfg.ema_calib_steps)]
        ema_report = evaluate_ema_with_recalibration(
            model=model,
            ema=ema,
            calib_batches=calib_batches,
            val_loader=val_loader,
            bytes_per_token=bytes_per_token,
            n_calib_steps=tcfg.ema_calib_steps,
            max_val_batches=tcfg.max_val_batches,
            use_bf16=use_bf16,
        )

    wall_total = time.perf_counter() - t_run_start
    summary: Dict[str, Any] = {
        "completed": True,
        "preset": mcfg.name,
        "variant": tcfg.variant,
        "seed": tcfg.seed,
        "lr_muon": tcfg.lr_muon,
        "steps": tcfg.steps,
        "total_tokens": tcfg.steps * eff_batch_tokens,
        "params": model.count_parameters(),
        "final_val_bpb": float(last_val["bpb"]),
        "final_val_nats": float(last_val["nats"]),
        "spike_burden": _compute_spike_burden(loss_history),
        "final_telemetry": model.routing_telemetry(),
        "wall_sec": wall_total,
        "avg_tok_per_sec": total_tokens_processed / max(wall_total, 1e-6),
        "avg_opt_ms": 1000.0 * total_opt_s / max(1, tcfg.steps - start_step),
        "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0),
        "ema_recalibration": ema_report,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    sync_mgr.sync_to_drive(force=True)
    return summary


def _evaluate_ag_stress_verdict(block2_stress: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate ALL AG variants (s2_ag_stepwd, s3_ag_muon_v2, optional s4_ag_normuon_v2)
    against BOTH s0_b2plus and s1_b2_compass.
    """
    s0 = block2_stress["s0_b2plus"]
    s1 = block2_stress["s1_b2_compass"]
    s0_bpb = float(s0["final_val_bpb"])
    s1_bpb = float(s1["final_val_bpb"])
    best_baseline_bpb = min(s0_bpb, s1_bpb)
    s0_starved = float(s0["final_telemetry"].get("starved_10pct", 0.0))
    s0_spike = float(s0.get("spike_burden", 0.0))

    ag_keys = [k for k in ("s2_ag_stepwd", "s3_ag_muon_v2", "s4_ag_normuon_v2") if k in block2_stress]
    per_ag: Dict[str, Dict[str, Any]] = {}
    best_ag_key = ""
    best_ag_bpb = float("inf")
    any_ag_pass = False

    for k in ag_keys:
        run = block2_stress[k]
        bpb = float(run["final_val_bpb"])
        gain_vs_b2 = s0_bpb - bpb
        gain_vs_compass = s1_bpb - bpb
        gain_vs_best = best_baseline_bpb - bpb
        starved = float(run["final_telemetry"].get("starved_10pct", 0.0))
        spike = float(run.get("spike_burden", 0.0))
        stability_win = (
            (s0_starved > 0.0 and (s0_starved - starved) / s0_starved >= 0.25)
            or (s0_spike > 0.0 and (s0_spike - spike) / s0_spike >= 0.25)
        )
        passed = bool((gain_vs_best >= 0.004) or (gain_vs_best >= 0.0 and stability_win))
        per_ag[k] = {
            "val_bpb": bpb,
            "gain_vs_s0_b2plus": gain_vs_b2,
            "gain_vs_s1_compass": gain_vs_compass,
            "gain_vs_best_baseline": gain_vs_best,
            "stability_win": stability_win,
            "pass": passed,
        }
        if bpb < best_ag_bpb:
            best_ag_bpb = bpb
            best_ag_key = k
        if passed:
            any_ag_pass = True

    return {
        "stress_s0_b2plus_bpb": s0_bpb,
        "stress_s1_compass_bpb": s1_bpb,
        "stress_best_baseline_bpb": best_baseline_bpb,
        "stress_s2_ag_stepwd_bpb": float(block2_stress["s2_ag_stepwd"]["final_val_bpb"]) if "s2_ag_stepwd" in block2_stress else None,
        "stress_s3_ag_muon_v2_bpb": float(block2_stress["s3_ag_muon_v2"]["final_val_bpb"]) if "s3_ag_muon_v2" in block2_stress else None,
        "best_ag_variant": best_ag_key,
        "best_ag_bpb": best_ag_bpb,
        "best_ag_gain_vs_best_baseline": best_baseline_bpb - best_ag_bpb,
        "per_ag_results": per_ag,
        "ag_any_pass": any_ag_pass,
    }


def run_day1_suite(
    data_dir: str,
    out_root: str,
    drive_dir: Optional[str] = None,
    seed: int = 1337,
    scale_a_steps: int = 1600,
    stress_steps: int = 3000,
    base_lr_muon: float = 0.02,
    compile_model: bool = True,
    include_normuon: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    """Execute the full Verifier-approved Day-1 1x A100 Colab suite with resume=True."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"block1": {}, "block2_stress": {}, "go_no_go": {}}

    def _drive_sub(name: str) -> Optional[str]:
        return str(Path(drive_dir) / name) if drive_dir else None

    # Block 1A: Active-Matched Dense B0
    results["block1"]["b0_dense"] = train_single_run(
        TrainConfig(
            preset="dense_b0",
            variant="b0",
            steps=scale_a_steps,
            batch_tokens=65536,
            micro_batch_size=16,
            lr_muon=base_lr_muon,
            seed=seed,
            data_dir=data_dir,
            out_dir=str(root / "b0_dense"),
            drive_dir=_drive_sub("b0_dense"),
            compile_model=compile_model,
            resume=resume,
        )
    )

    # Block 1B: B2+ 3-pt LR sweep {0.67x, 1.0x, 1.5x}
    best_lr = base_lr_muon
    best_b2_bpb = float("inf")
    best_b2_key = ""
    for mult, tag in [(0.67, "lr067"), (1.0, "lr100"), (1.5, "lr150")]:
        lr_val = round(base_lr_muon * mult, 5)
        key = f"b2plus_{tag}"
        res = train_single_run(
            TrainConfig(
                preset="scale_a_moe",
                variant="b2plus",
                steps=scale_a_steps,
                batch_tokens=65536,
                micro_batch_size=16,
                lr_muon=lr_val,
                seed=seed,
                data_dir=data_dir,
                out_dir=str(root / key),
                drive_dir=_drive_sub(key),
                compile_model=compile_model,
                resume=resume,
            )
        )
        results["block1"][key] = res
        if res["final_val_bpb"] < best_b2_bpb:
            best_b2_bpb = res["final_val_bpb"]
            best_lr = lr_val
            best_b2_key = key

    # Block 1C: B2+Compass competitor at locked best LR
    results["block1"]["b2_compass"] = train_single_run(
        TrainConfig(
            preset="scale_a_moe",
            variant="b2_compass",
            steps=scale_a_steps,
            batch_tokens=65536,
            micro_batch_size=16,
            lr_muon=best_lr,
            seed=seed,
            data_dir=data_dir,
            out_dir=str(root / "b2_compass"),
            drive_dir=_drive_sub("b2_compass"),
            compile_model=compile_model,
            resume=resume,
        )
    )

    # Block 2B: Scale A-Stress (E=64, K=2, B=32k, n_bar=1024) shootout
    stress_variants = [
        ("s0_b2plus", "b2plus"),
        ("s1_b2_compass", "b2_compass"),
        ("s2_ag_stepwd", "ag_stepwd"),
        ("s3_ag_muon_v2", "ag_muon_v2"),
    ]
    if include_normuon:
        stress_variants.append(("s4_ag_normuon_v2", "ag_normuon_v2"))

    for tag, var in stress_variants:
        results["block2_stress"][tag] = train_single_run(
            TrainConfig(
                preset="scale_a_stress",
                variant=var,
                steps=stress_steps,
                batch_tokens=32768,
                micro_batch_size=16,
                lr_muon=best_lr,
                seed=seed,
                data_dir=data_dir,
                out_dir=str(root / tag),
                drive_dir=_drive_sub(tag),
                compile_model=compile_model,
                resume=resume,
            )
        )

    # Automated Go / No-Go verdict checking ALL AG variants (s2_ag_stepwd, s3_ag_muon_v2, optional s4)
    b0_bpb = results["block1"]["b0_dense"]["final_val_bpb"]
    moe_beats_dense = (b0_bpb - best_b2_bpb) >= 0.015

    best_b2_ema = results["block1"][best_b2_key].get("ema_recalibration", {})
    best_ema_cv_red = max((v.get("cv_reduction_pct", 0.0) for v in best_b2_ema.values()), default=0.0)
    best_ema_bpb_gain = max((-v.get("delta_val_bpb", 0.0) for v in best_b2_ema.values()), default=0.0)
    ema_pass = (best_ema_cv_red >= 20.0) or (best_ema_bpb_gain >= 0.002)

    ag_verdict = _evaluate_ag_stress_verdict(results["block2_stress"])

    results["go_no_go"] = {
        "best_b2plus_lr_muon": best_lr,
        "b0_dense_bpb": b0_bpb,
        "best_b2plus_bpb": best_b2_bpb,
        "moe_minus_dense_gain": b0_bpb - best_b2_bpb,
        "gate_moe_beats_dense_0015": moe_beats_dense,
        "ema_max_cv_reduction_pct": best_ema_cv_red,
        "ema_max_bpb_gain": best_ema_bpb_gain,
        "ema_recal_pass": ema_pass,
        **ag_verdict,
        "PROCEED_TO_DAY2_SCALE_B": bool(moe_beats_dense and (ema_pass or ag_verdict["ag_any_pass"])),
    }

    with open(root / "day1_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["go_no_go"], indent=2))
    return results


def run_day1_retest(
    data_dir: str,
    out_root: str,
    drive_dir: Optional[str] = None,
    seed: int = 1337,
    scale_a_steps: int = 1600,
    stress_steps: int = 3000,
    lr_muon: float = 0.0134,
    compile_model: bool = True,
    include_normuon: bool = False,
    resume: bool = True,
    preset_scale_a: str = "scale_a_moe",
    preset_stress: str = "scale_a_stress",
    scale_a_batch_tokens: int = 65536,
    stress_batch_tokens: int = 32768,
    micro_batch_size: int = 16,
    device: str = "auto",
    max_val_batches: Optional[int] = 64,
) -> Dict[str, Any]:
    """Surgical 5-run A100 re-test (~10-14 CU, ~60-80 min) reusing cached 32k FineWeb-Edu shards:
      1. 1x Scale A-MoE (`b2plus`, locked lr=0.0134, 1600 steps) to verify healthy routing
         (`cv < 0.3`, `dead < 2%`), fast `tok/s`, and clean unbiased `EC-EMA + BiasRecal`.
      2. 4x Scale A-Stress (`E=64, K=2`, lr=0.0134, 3000 steps, seed=1337):
         `s0_b2plus`, `s1_b2_compass`, `s2_ag_stepwd`, `s3_ag_muon_v2` (testing whether
         `s2_ag_stepwd`'s -0.0171 BPB win holds under healthy routing!).
    """
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"scale_a_health": {}, "block2_stress": {}, "go_no_go": {}}

    def _drive_sub(name: str) -> Optional[str]:
        return str(Path(drive_dir) / name) if drive_dir else None

    # 1. Scale A-MoE health + unbiased EC-EMA + monotone BiasRecal verification
    results["scale_a_health"]["b2plus"] = train_single_run(
        TrainConfig(
            preset=preset_scale_a,
            variant="b2plus",
            steps=scale_a_steps,
            batch_tokens=scale_a_batch_tokens,
            micro_batch_size=micro_batch_size,
            lr_muon=lr_muon,
            seed=seed,
            data_dir=data_dir,
            out_dir=str(root / "retest_scale_a_b2plus"),
            drive_dir=_drive_sub("retest_scale_a_b2plus"),
            compile_model=compile_model,
            resume=resume,
            device=device,
            max_val_batches=max_val_batches,
        )
    )

    # 2. 4-way Scale A-Stress paired shootout under fixed healthy routing
    stress_variants = [
        ("s0_b2plus", "b2plus"),
        ("s1_b2_compass", "b2_compass"),
        ("s2_ag_stepwd", "ag_stepwd"),
        ("s3_ag_muon_v2", "ag_muon_v2"),
    ]
    if include_normuon:
        stress_variants.append(("s4_ag_normuon_v2", "ag_normuon_v2"))

    for tag, var in stress_variants:
        results["block2_stress"][tag] = train_single_run(
            TrainConfig(
                preset=preset_stress,
                variant=var,
                steps=stress_steps,
                batch_tokens=stress_batch_tokens,
                micro_batch_size=micro_batch_size,
                lr_muon=lr_muon,
                seed=seed,
                data_dir=data_dir,
                out_dir=str(root / f"retest_{tag}"),
                drive_dir=_drive_sub(f"retest_{tag}"),
                compile_model=compile_model,
                resume=resume,
                device=device,
                max_val_batches=max_val_batches,
            )
        )

    sa = results["scale_a_health"]["b2plus"]
    sa_tel = sa["final_telemetry"]
    routing_healthy = (sa_tel["cv"] < 0.30) and (sa_tel["dead_experts"] < 0.02)

    sa_ema = sa.get("ema_recalibration", {})
    best_ema_cv_red = max((v.get("cv_reduction_pct", 0.0) for v in sa_ema.values()), default=0.0)
    best_ema_bpb = min((v.get("after_val_bpb", float("inf")) for v in sa_ema.values()), default=float("inf"))
    best_ema_vs_live_gain = sa["final_val_bpb"] - best_ema_bpb if math.isfinite(best_ema_bpb) else 0.0
    best_recal_bpb_gain = max((-v.get("delta_val_bpb", 0.0) for v in sa_ema.values()), default=0.0)
    ema_pass = (best_ema_cv_red >= 20.0) or (best_recal_bpb_gain >= 0.002) or (best_ema_vs_live_gain >= 0.002)

    ag_verdict = _evaluate_ag_stress_verdict(results["block2_stress"])

    results["go_no_go"] = {
        "lr_muon": lr_muon,
        "scale_a_val_bpb": sa["final_val_bpb"],
        "scale_a_cv": sa_tel["cv"],
        "scale_a_dead_experts": sa_tel["dead_experts"],
        "scale_a_tok_per_sec": sa["avg_tok_per_sec"],
        "routing_healthy_cv03_dead02": routing_healthy,
        "ema_best_after_val_bpb": best_ema_bpb,
        "ema_gain_vs_live_bpb": best_ema_vs_live_gain,
        "ema_max_cv_reduction_pct": best_ema_cv_red,
        "ema_max_recal_bpb_gain": best_recal_bpb_gain,
        "ema_recal_pass": ema_pass,
        **ag_verdict,
        "PROCEED_TO_DAY2_SCALE_B": bool(routing_healthy and (ema_pass or ag_verdict["ag_any_pass"])),
    }

    with open(root / "day1_retest_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["go_no_go"], indent=2))
    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 1: Mini-MoE Training CLI")
    p.add_argument("--mode", choices=["gate0", "single", "day1_suite", "day1_retest"], default="single")
    p.add_argument("--preset", default="scale_a_moe")
    p.add_argument(
        "--variant",
        choices=["b0", "b1_adamw", "b2plus", "b2_compass", "ag_stepwd", "ag_muon_v2", "ag_normuon_v2"],
        default="b2plus",
    )
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--stress-steps", type=int, default=3000)
    p.add_argument("--batch-tokens", type=int, default=65536)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--lr-muon", type=float, default=0.0134)
    p.add_argument("--lr-adam", type=float, default=3e-4)
    p.add_argument("--router-opt", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--ema-beta", type=float, default=0.97)
    p.add_argument("--r-min", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--out-dir", default="/content/runs/exp1")
    p.add_argument("--drive-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-ema-recal", action="store_true")
    p.add_argument("--include-normuon", action="store_true")
    p.add_argument("--max-val-batches", type=int, default=64)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "gate0":
        run_gate0_benchmark(
            preset=args.preset,
            batch_tokens=args.batch_tokens,
            micro_batch_size=args.micro_batch_size,
            compile_model=args.compile,
            device_str=args.device,
        )
    elif args.mode == "single":
        tcfg = TrainConfig(
            preset=args.preset,
            variant=args.variant,
            steps=args.steps,
            batch_tokens=args.batch_tokens,
            micro_batch_size=args.micro_batch_size,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            router_opt=args.router_opt,
            weight_decay=args.weight_decay,
            ema_beta_dense=args.ema_beta,
            r_min=args.r_min,
            seed=args.seed,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            drive_dir=args.drive_dir,
            resume=args.resume and not args.no_resume,
            compile_model=args.compile,
            use_bf16=not args.no_bf16,
            run_ema_recal=not args.no_ema_recal,
            max_val_batches=args.max_val_batches,
            device=args.device,
        )
        res = train_single_run(tcfg)
        print(json.dumps({k: v for k, v in res.items() if k != "ema_recalibration"}, indent=2))
    elif args.mode == "day1_suite":
        run_day1_suite(
            data_dir=args.data_dir,
            out_root=args.out_dir,
            drive_dir=args.drive_dir,
            seed=args.seed,
            scale_a_steps=args.steps,
            stress_steps=args.stress_steps,
            base_lr_muon=args.lr_muon,
            compile_model=args.compile,
            include_normuon=args.include_normuon,
            resume=not args.no_resume,
        )
    elif args.mode == "day1_retest":
        run_day1_retest(
            data_dir=args.data_dir,
            out_root=args.out_dir,
            drive_dir=args.drive_dir,
            seed=args.seed,
            scale_a_steps=args.steps,
            stress_steps=args.stress_steps,
            lr_muon=args.lr_muon,
            compile_model=args.compile,
            include_normuon=args.include_normuon,
            resume=not args.no_resume,
            device=args.device,
            max_val_batches=args.max_val_batches,
        )


if __name__ == "__main__":
    main()
