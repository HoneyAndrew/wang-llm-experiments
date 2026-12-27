"""Training, Gate-0 Benchmark & Day-1 Shootout CLI for Experiment 2 (Gated DeltaNet Key Isotropization).

Modes:
  --mode gate0       : 50-step speed & VRAM benchmark checking stock FLA throughput,
                       chunked CE VRAM safety (<16 GB), and <3% D1/D2 overhead.
  --mode train       : Single run for d0_vanilla | d1_spherical_gram | d2_prenorm_sigreg.
  --mode day1_suite  : Full 2-hour (~19 CU) Day-1 shootout on 1x A100-40GB:
                       D0 (vanilla), D1a (spherical_gram lam=0.05),
                       D1b (spherical_gram lam=0.20), D2 (prenorm_sigreg lam=0.05)
                       at 150M FineWeb-Edu tokens (seed 1337), logged at BOTH
                       iso-wall-clock and iso-token parity with full diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


def _ensure_experiments_on_path() -> None:
    exp_root = str(Path(__file__).resolve().parent.parent)
    if exp_root not in sys.path:
        sys.path.insert(0, exp_root)


_ensure_experiments_on_path()

from shared.checkpoint import DriveSyncManager
from shared.data import TokenShardLoader, create_synthetic_shards, stage_fineweb_edu
from shared.losses import chunked_cross_entropy, nats_to_bpb
from shared.verify import eval_bpb, seed_everything

from exp2_deltanet_iso.diagnostics import compute_memory_erank, zero_state_ablation
from exp2_deltanet_iso.iso_losses import (
    compute_key_isotropy_stats,
    prenorm_sigreg_loss,
    spherical_gram_isotropization_loss,
)
from exp2_deltanet_iso.model import DeltaNetConfig, GatedDeltaNetLM, is_fla_available
from exp2_deltanet_iso.mqar import evaluate_mqar

VALID_VARIANTS = ("d0_vanilla", "d1_spherical_gram", "d2_prenorm_sigreg")


def compute_wsd_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
) -> float:
    """Warmup-Stable-Decay (WSD) cosine decay learning-rate schedule."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup_steps, total_steps - decay_steps)

    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    if step < stable_end:
        return peak_lr
    progress = min(1.0, float(step - stable_end) / float(max(1, total_steps - stable_end)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _compute_iso_loss(
    variant: str,
    out_k_pre: Optional[List[torch.Tensor]],
    out_k_unit: Optional[List[torch.Tensor]],
    sigreg_slices: int = 128,
    sigreg_knots: int = 17,
) -> Optional[torch.Tensor]:
    if variant == "d0_vanilla":
        return None
    if variant == "d1_spherical_gram":
        assert out_k_unit is not None
        return spherical_gram_isotropization_loss(out_k_unit)
    if variant == "d2_prenorm_sigreg":
        assert out_k_pre is not None
        return prenorm_sigreg_loss(
            out_k_pre, num_slices=sigreg_slices, num_knots=sigreg_knots
        )
    raise ValueError(f"Unknown variant '{variant}'. Expected one of {VALID_VARIANTS}")


def _resolve_device_and_amp(device_arg: str) -> tuple[torch.device, Optional[torch.dtype]]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = None
    return device, amp_dtype


def _load_data_meta(data_dir: str) -> dict:
    meta_path = Path(data_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run stage_fineweb_edu() or create_synthetic_shards() first."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_optimizer(model: GatedDeltaNetLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name or "A_log" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: dict = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if next(model.parameters()).is_cuda:
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def run_single_experiment(
    preset: str = "scale_62m",
    variant: str = "d0_vanilla",
    iso_weight: float = 0.0,
    total_tokens: int = 150_000_000,
    batch_size: int = 16,
    grad_accum: int = 4,
    seq_len: Optional[int] = None,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    seed: int = 1337,
    data_dir: str = "/content/data",
    out_dir: str = "./runs/exp2_run",
    drive_dir: Optional[str] = None,
    device_arg: str = "auto",
    compile_model: bool = False,
    iso_wallclock_sec: Optional[float] = None,
    eval_batches: int = 32,
    zero_state_batches: int = 16,
    mqar_kv_list: tuple[int, ...] = (32, 64, 128),
    mqar_eval_batches: int = 8,
    mqar_finetune_probe: bool = False,
    mqar_finetune_steps: int = 60,
    sigreg_slices: int = 128,
    sigreg_knots: int = 17,
    log_every: int = 25,
    ckpt_every: int = 200,
    resume: bool = True,
    use_liger: bool = True,
    max_steps_override: Optional[int] = None,
    stop_after_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one complete training + evaluation experiment with checkpoint resume."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'; choose from {VALID_VARIANTS}")

    seed_everything(seed)
    device, amp_dtype = _resolve_device_and_amp(device_arg)
    meta = _load_data_meta(data_dir)
    bytes_per_token = float(meta["bytes_per_token"])
    vocab_size = int(meta["vocab_size"])

    cfg_overrides: dict = {"vocab_size": vocab_size}
    if seq_len is not None:
        cfg_overrides["max_seq_len"] = seq_len
    config = DeltaNetConfig.from_preset(preset, **cfg_overrides)
    seq_len_eff = config.max_seq_len

    model = GatedDeltaNetLM(config).to(device)
    param_info = model.count_parameters()
    optimizer = _build_optimizer(model, lr=lr, weight_decay=weight_decay)

    tokens_per_micro = batch_size * seq_len_eff
    tokens_per_step = tokens_per_micro * grad_accum
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    if max_steps_override is not None:
        total_steps = max_steps_override

    train_loader = TokenShardLoader(
        str(Path(data_dir) / "train.bin"),
        batch_size=batch_size,
        seq_len=seq_len_eff,
        seed=seed,
        device=str(device),
    )
    val_loader = TokenShardLoader(
        str(Path(data_dir) / "val.bin"),
        batch_size=batch_size,
        seq_len=seq_len_eff,
        seed=seed + 1,
        device=str(device),
    )

    sync = DriveSyncManager(local_dir=out_dir, drive_dir=drive_dir, sync_interval_sec=600)

    # Fast-path resume: if this exact run already completed (local or on Drive), reuse summary.json
    summary_path = Path(out_dir) / "summary.json"
    if resume and stop_after_step is None:
        if not summary_path.is_file() and drive_dir is not None:
            drive_summary = Path(drive_dir) / "summary.json"
            if drive_summary.is_file():
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(drive_summary.read_text(encoding="utf-8"), encoding="utf-8")
        if summary_path.is_file():
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    prev_summary = json.load(f)
                if (
                    prev_summary.get("completed") is True
                    and prev_summary.get("variant") == variant
                    and int(prev_summary.get("total_steps", -1)) == total_steps
                    and int(prev_summary.get("seed", -1)) == seed
                ):
                    return prev_summary
            except (OSError, json.JSONDecodeError):
                pass

    start_step = 0
    elapsed_prior = 0.0
    iso_wc_metrics: Optional[Dict[str, Any]] = None

    if resume:
        ckpt = sync.load_checkpoint("latest.pt", map_location=device)
        if ckpt is not None:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"])
            elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
            iso_wc_metrics = ckpt.get("iso_wallclock_metrics", None)
            if "rng_state" in ckpt:
                torch.set_rng_state(ckpt["rng_state"].cpu())
            if device.type == "cuda" and "cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device)
            train_loader.set_step(start_step * grad_accum)

    run_model: Any = model
    if compile_model and device.type == "cuda":
        run_model = torch.compile(model)

    need_keys = variant != "d0_vanilla" and iso_weight > 0.0
    use_amp = amp_dtype is not None and device.type == "cuda"

    def _eval_val_bpb() -> Dict[str, Any]:
        val_loader.set_step(0)

        def _fwd_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                loss, _ = model.compute_lm_loss(
                    x.to(device), y.to(device), use_liger=use_liger, return_keys=False
                )
            return loss

        return eval_bpb(
            _fwd_loss,
            val_loader,
            bytes_per_token=bytes_per_token,
            max_batches=min(eval_batches, max(1, len(val_loader))),
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    timed_tokens = 0
    warmup_skip_steps = 2 if total_steps > 5 else 0
    t_measure_start: Optional[float] = None

    model.train()
    last_lm_loss = 0.0
    last_iso_loss = 0.0

    end_step = min(total_steps, stop_after_step) if stop_after_step is not None else total_steps
    for step in range(start_step, end_step):
        cur_lr = compute_wsd_lr(step, total_steps, peak_lr=lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if step == start_step + warmup_skip_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_measure_start = time.perf_counter()
            timed_tokens = 0

        optimizer.zero_grad(set_to_none=True)
        step_lm_loss = 0.0
        step_iso_loss = 0.0

        for _ in range(grad_accum):
            x, y = train_loader.next_batch()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                # Invoke run_model.__call__ directly so torch.compile is never bypassed
                out = run_model(x, return_keys=need_keys)
                lm_loss = chunked_cross_entropy(
                    out.hidden, model.lm_head_weight, y, use_liger=use_liger
                )
                if need_keys:
                    iso_loss = _compute_iso_loss(
                        variant,
                        out.k_pre_list,
                        out.k_unit_list,
                        sigreg_slices=sigreg_slices,
                        sigreg_knots=sigreg_knots,
                    )
                    assert iso_loss is not None
                    total_loss = (lm_loss + iso_weight * iso_loss) / float(grad_accum)
                    step_iso_loss += float(iso_loss.detach().item()) / float(grad_accum)
                else:
                    total_loss = lm_loss / float(grad_accum)

            total_loss.backward()
            step_lm_loss += float(lm_loss.detach().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        last_lm_loss = step_lm_loss
        last_iso_loss = step_iso_loss
        if t_measure_start is not None:
            timed_tokens += tokens_per_step

        elapsed_total = elapsed_prior + (time.perf_counter() - t0)
        tokens_seen = (step + 1) * tokens_per_step

        # Iso-wall-clock parity checkpoint
        if (
            iso_wallclock_sec is not None
            and iso_wc_metrics is None
            and elapsed_total >= iso_wallclock_sec
        ):
            wc_val = _eval_val_bpb()
            iso_wc_metrics = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "elapsed_sec": elapsed_total,
                "val_nats": float(wc_val["nats"]),
                "val_bpb": float(wc_val["bpb"]),
            }
            sync.log_metric({"event": "iso_wallclock", **iso_wc_metrics})
            model.train()

        if (step + 1) % log_every == 0 or step == total_steps - 1:
            sync.log_metric(
                {
                    "event": "train",
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "lr": cur_lr,
                    "train_nats": step_lm_loss,
                    "train_bpb": nats_to_bpb(step_lm_loss, bytes_per_token),
                    "iso_loss": step_iso_loss,
                    "elapsed_sec": elapsed_total,
                }
            )

        if (step + 1) % ckpt_every == 0 or step == end_step - 1:
            ckpt_payload = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "elapsed_sec": elapsed_total,
                "config": config.to_dict(),
                "variant": variant,
                "iso_weight": iso_weight,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                ),
                "iso_wallclock_metrics": iso_wc_metrics,
            }
            sync.save_checkpoint(ckpt_payload, name="latest.pt")
            sync.sync_to_drive(force=(step == end_step - 1))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall_sec = elapsed_prior + (time.perf_counter() - t0)
    if t_measure_start is not None and timed_tokens > 0:
        tok_per_sec = timed_tokens / max(time.perf_counter() - t_measure_start, 1e-6)
    else:
        tok_per_sec = (max(total_steps - start_step, 1) * tokens_per_step) / max(
            time.perf_counter() - t0, 1e-6
        )

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )

    # Final comprehensive evaluation suite
    val_metrics = _eval_val_bpb()

    # Key isotropy & memory erank diagnostics on held-out val batch (with BF16 autocast on CUDA)
    val_loader.set_step(0)
    diag_x, _ = val_loader.next_batch()
    diag_x = diag_x[: min(diag_x.shape[0], 8)].to(device)
    with torch.no_grad():
        model.eval()
        with torch.amp.autocast(
            device_type="cuda" if use_amp else "cpu",
            dtype=amp_dtype or torch.float32,
            enabled=use_amp,
        ):
            diag_out = model(diag_x, return_keys=True, return_final_states=False)
        assert diag_out.k_unit_list is not None
        key_iso_stats = compute_key_isotropy_stats(diag_out.k_unit_list)

    erank_stats = compute_memory_erank(model, diag_x, amp_dtype=amp_dtype)
    zero_state_stats = zero_state_ablation(
        model,
        val_loader,
        bytes_per_token=bytes_per_token,
        chunk_size=min(128, seq_len_eff),
        max_batches=min(zero_state_batches, max(1, len(val_loader))),
        amp_dtype=amp_dtype,
    )

    # Filter MQAR KV counts that fit in seq_len_eff
    valid_kv = [m for m in mqar_kv_list if 4 * m <= seq_len_eff]
    mqar_stats = (
        evaluate_mqar(
            model,
            num_kv_pairs_list=valid_kv,
            seq_len=seq_len_eff,
            num_eval_batches=mqar_eval_batches,
            batch_size=min(batch_size, 8),
            seed=seed + 3000,
            run_finetune_probe=mqar_finetune_probe,
            finetune_steps=mqar_finetune_steps,
            amp_dtype=amp_dtype,
        )
        if valid_kv
        else {}
    )

    completed = bool(end_step >= total_steps)
    summary = {
        "completed": completed,
        "preset": preset,
        "variant": variant,
        "iso_weight": iso_weight,
        "seed": seed,
        "fla_active": bool(config.use_fla and is_fla_available() and device.type == "cuda"),
        "params": param_info,
        "total_steps": total_steps,
        "steps_completed": end_step,
        "tokens_seen": end_step * tokens_per_step,
        "wall_clock_sec": total_wall_sec,
        "tok_per_sec": tok_per_sec,
        "peak_vram_gb": peak_vram_gb,
        "final_train_nats": last_lm_loss,
        "final_train_iso_loss": last_iso_loss,
        "iso_wallclock": iso_wc_metrics,
        "val": val_metrics,
        "key_isotropy": key_iso_stats,
        "memory_erank": erank_stats,
        "zero_state_ablation": zero_state_stats,
        "mqar": mqar_stats,
    }

    if completed:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    sync.log_metric({"event": "final_summary", "completed": completed, "val_bpb": val_metrics["bpb"], "tok_per_sec": tok_per_sec})
    sync.sync_to_drive(force=True)
    return summary


def run_gate0_benchmark(
    preset: str = "scale_62m",
    batch_size: int = 16,
    grad_accum: int = 4,
    seq_len: Optional[int] = None,
    steps: int = 50,
    warmup: int = 5,
    data_dir: str = "/content/data",
    device_arg: str = "auto",
    compile_model: bool = False,
    use_liger: bool = True,
) -> Dict[str, Any]:
    """Gate-0 microbenchmark: verify A100 speed, VRAM (<16 GB), and <3% D1/D2 overhead."""
    device, amp_dtype = _resolve_device_and_amp(device_arg)
    meta = _load_data_meta(data_dir)
    cfg_overrides: dict = {"vocab_size": int(meta["vocab_size"])}
    if seq_len is not None:
        cfg_overrides["max_seq_len"] = seq_len
    config = DeltaNetConfig.from_preset(preset, **cfg_overrides)

    results: Dict[str, Any] = {
        "preset": preset,
        "device": str(device),
        "fla_active": bool(config.use_fla and is_fla_available() and device.type == "cuda"),
        "variants": {},
    }

    configs_to_bench = [
        ("d0_vanilla", 0.0),
        ("d1_spherical_gram", 0.05),
        ("d2_prenorm_sigreg", 0.05),
    ]

    for variant, lam in configs_to_bench:
        seed_everything(1337)
        model = GatedDeltaNetLM(config).to(device)
        opt = _build_optimizer(model, lr=6e-4, weight_decay=0.1)
        run_model: Any = torch.compile(model) if (compile_model and device.type == "cuda") else model
        loader = TokenShardLoader(
            str(Path(data_dir) / "train.bin"),
            batch_size=batch_size,
            seq_len=config.max_seq_len,
            seed=1337,
            device=str(device),
        )
        need_keys = variant != "d0_vanilla"
        use_amp = amp_dtype is not None and device.type == "cuda"

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t_start = 0.0
        measured_tokens = 0
        toks_per_step = batch_size * config.max_seq_len * grad_accum
        for s in range(warmup + steps):
            if s == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_start = time.perf_counter()
                measured_tokens = 0
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x, y = loader.next_batch()
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type="cuda" if use_amp else "cpu",
                    dtype=amp_dtype or torch.float32,
                    enabled=use_amp,
                ):
                    out = run_model(x, return_keys=need_keys)
                    lm_loss = chunked_cross_entropy(
                        out.hidden, model.lm_head_weight, y, use_liger=use_liger
                    )
                    if need_keys:
                        iso = _compute_iso_loss(variant, out.k_pre_list, out.k_unit_list)
                        assert iso is not None
                        loss = (lm_loss + lam * iso) / float(grad_accum)
                    else:
                        loss = lm_loss / float(grad_accum)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if s >= warmup:
                measured_tokens += toks_per_step

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = max(time.perf_counter() - t_start, 1e-6)
        tps = measured_tokens / dt
        vram = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        results["variants"][variant] = {
            "tok_per_sec": tps,
            "peak_vram_gb": vram,
            "params": model.count_parameters(),
        }
        del model, opt, run_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_tps = results["variants"]["d0_vanilla"]["tok_per_sec"]
    for variant in ("d1_spherical_gram", "d2_prenorm_sigreg"):
        v_tps = results["variants"][variant]["tok_per_sec"]
        overhead_pct = ((base_tps - v_tps) / max(base_tps, 1e-6)) * 100.0
        results["variants"][variant]["overhead_pct"] = overhead_pct

    d1_oh = results["variants"]["d1_spherical_gram"]["overhead_pct"]
    d2_oh = results["variants"]["d2_prenorm_sigreg"]["overhead_pct"]
    max_vram = max(v["peak_vram_gb"] for v in results["variants"].values())
    results["gate0_pass"] = bool(
        (max_vram < 16.0 or device.type == "cpu") and d1_oh < 5.0 and d2_oh < 8.0
    )
    results["strict_3pct_overhead_pass"] = bool(d1_oh < 3.0 and d2_oh < 3.0)
    return results


def run_day1_suite(
    preset: str = "scale_62m",
    total_tokens: int = 150_000_000,
    batch_size: int = 16,
    grad_accum: int = 4,
    seq_len: Optional[int] = None,
    lr: float = 6e-4,
    seed: int = 1337,
    data_dir: str = "/content/data",
    out_root: str = "./runs/day1_deltanet_iso",
    drive_root: Optional[str] = None,
    device_arg: str = "auto",
    compile_model: bool = False,
    mqar_finetune_probe: bool = True,
    use_liger: bool = True,
) -> Dict[str, Any]:
    """Execute the full 2-hour (~19 CU) Day-1 shootout: D0, D1a, D1b, D2."""
    runs_spec = [
        ("D0_vanilla", "d0_vanilla", 0.0),
        ("D1a_spherical_gram_0.05", "d1_spherical_gram", 0.05),
        ("D1b_spherical_gram_0.20", "d1_spherical_gram", 0.20),
        ("D2_prenorm_sigreg_0.05", "d2_prenorm_sigreg", 0.05),
    ]

    suite_results: Dict[str, Any] = {}
    d0_wall_sec: Optional[float] = None

    for run_name, variant, lam in runs_spec:
        print(f"\n=== [Day-1 Suite] Starting {run_name} ({variant}, lambda={lam}) ===")
        run_out = str(Path(out_root) / run_name)
        run_drive = str(Path(drive_root) / run_name) if drive_root else None

        res = run_single_experiment(
            preset=preset,
            variant=variant,
            iso_weight=lam,
            total_tokens=total_tokens,
            batch_size=batch_size,
            grad_accum=grad_accum,
            seq_len=seq_len,
            lr=lr,
            seed=seed,
            data_dir=data_dir,
            out_dir=run_out,
            drive_dir=run_drive,
            device_arg=device_arg,
            compile_model=compile_model,
            iso_wallclock_sec=d0_wall_sec,
            mqar_finetune_probe=mqar_finetune_probe,
            use_liger=use_liger,
        )
        if run_name == "D0_vanilla":
            d0_wall_sec = float(res["wall_clock_sec"])
        suite_results[run_name] = res

    # Compute relative deltas vs D0
    d0 = suite_results["D0_vanilla"]
    d0_bpb = float(d0["val"]["bpb"])
    d0_tps = float(d0["tok_per_sec"])
    d0_erank = float(d0["memory_erank"]["mean_erank"])

    comparison_rows = []
    for run_name, res in suite_results.items():
        bpb = float(res["val"]["bpb"])
        tps = float(res["tok_per_sec"])
        erank = float(res["memory_erank"]["mean_erank"])
        zero_delta = float(res["zero_state_ablation"]["delta_bpb_zero_m"])
        overhead_pct = ((d0_tps - tps) / max(d0_tps, 1e-6)) * 100.0
        mqar_64 = res["mqar"].get("kv_64", {})
        comparison_rows.append(
            {
                "run": run_name,
                "variant": res["variant"],
                "lambda": res["iso_weight"],
                "val_bpb": bpb,
                "delta_bpb_vs_d0": bpb - d0_bpb,
                "iso_wc_bpb": (
                    res["iso_wallclock"]["val_bpb"] if res["iso_wallclock"] else bpb
                ),
                "erank_MT": erank,
                "delta_erank_vs_d0": erank - d0_erank,
                "delta_bpb_zero_M": zero_delta,
                "mqar64_zs_mway": mqar_64.get("zs_mway_acc", float("nan")),
                "mqar64_ft_top1": mqar_64.get("ft_top1_acc", float("nan")),
                "tok_per_sec": tps,
                "overhead_pct": overhead_pct,
                "peak_vram_gb": float(res["peak_vram_gb"]),
            }
        )

    # Automated Go/No-Go verdict
    best_cand = min(
        [r for r in comparison_rows if r["run"] != "D0_vanilla"],
        key=lambda r: r["val_bpb"],
    )
    bpb_improved = best_cand["delta_bpb_vs_d0"] <= -0.003
    erank_improved = best_cand["delta_erank_vs_d0"] >= 2.0
    overhead_ok = best_cand["overhead_pct"] < 3.0
    memory_alive = best_cand["delta_bpb_zero_M"] >= 0.02

    go_verdict = (
        "GO (promote best key-isotropization variant to 3-seed confirmation)"
        if (bpb_improved or erank_improved) and overhead_ok and memory_alive
        else "NO-GO / KILL (insufficient lift over Vanilla FLA DeltaNet or dead-memory/overhead fail)"
    )

    report = {
        "preset": preset,
        "total_tokens_per_run": total_tokens,
        "seed": seed,
        "comparison": comparison_rows,
        "best_candidate": best_cand,
        "go_nogo_verdict": go_verdict,
        "runs": suite_results,
    }

    out_path = Path(out_root) / "day1_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if drive_root:
        DriveSyncManager(local_dir=out_root, drive_dir=drive_root).sync_to_drive(force=True)

    print("\n=== DAY-1 DELTANET KEY-ISOTROPIZATION SHOOTOUT SUMMARY ===")
    for r in comparison_rows:
        print(
            f"{r['run']:26s} | BPB={r['val_bpb']:.4f} ({r['delta_bpb_vs_d0']:+.4f}) "
            f"| erank={r['erank_MT']:5.2f} | dZeroM={r['delta_bpb_zero_M']:+.4f} "
            f"| tok/s={r['tok_per_sec']:9.0f} ({r['overhead_pct']:+5.2f}%) "
            f"| VRAM={r['peak_vram_gb']:.2f}GB"
        )
    print(f"VERDICT: {go_verdict}\nSaved to {out_path}")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Experiment 2: Pre-Norm Key Isotropization for Gated DeltaNet"
    )
    p.add_argument(
        "--mode",
        choices=("gate0", "train", "day1_suite"),
        default="train",
        help="Execution mode.",
    )
    p.add_argument("--preset", choices=("scale_62m", "tiny_cpu"), default="scale_62m")
    p.add_argument("--variant", choices=VALID_VARIANTS, default="d0_vanilla")
    p.add_argument("--iso-weight", type=float, default=0.05)
    p.add_argument("--tokens", type=int, default=150_000_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--data-dir", type=str, default="/content/data")
    p.add_argument("--out-dir", type=str, default="./runs/exp2_deltanet_iso")
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--iso-wallclock-sec", type=float, default=None)
    p.add_argument("--mqar-finetune", action="store_true")
    p.add_argument("--no-liger", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--gate0-steps", type=int, default=50)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "gate0":
        res = run_gate0_benchmark(
            preset=args.preset,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            steps=args.gate0_steps,
            data_dir=args.data_dir,
            device_arg=args.device,
            compile_model=args.compile,
            use_liger=not args.no_liger,
        )
        print(json.dumps(res, indent=2))
    elif args.mode == "train":
        res = run_single_experiment(
            preset=args.preset,
            variant=args.variant,
            iso_weight=args.iso_weight,
            total_tokens=args.tokens,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            drive_dir=args.drive_dir,
            device_arg=args.device,
            compile_model=args.compile,
            iso_wallclock_sec=args.iso_wallclock_sec,
            mqar_finetune_probe=args.mqar_finetune,
            use_liger=not args.no_liger,
            resume=not args.no_resume,
        )
        print(json.dumps({"val": res["val"], "tok_per_sec": res["tok_per_sec"]}, indent=2))
    elif args.mode == "day1_suite":
        run_day1_suite(
            preset=args.preset,
            total_tokens=args.tokens,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=args.lr,
            seed=args.seed,
            data_dir=args.data_dir,
            out_root=args.out_dir,
            drive_root=args.drive_dir,
            device_arg=args.device,
            compile_model=args.compile,
            mqar_finetune_probe=args.mqar_finetune,
            use_liger=not args.no_liger,
        )


if __name__ == "__main__":
    main()
