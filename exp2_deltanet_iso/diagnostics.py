"""Silent Collapse & Fast-Weight Memory Diagnostics for Gated DeltaNet.

Implements:
  1. `compute_memory_erank(model, batch_x)`:
     Extracts exact final fast-weight memory state M_T of shape [L, B, H, d, d]
     and computes Shannon effective rank erank(M_T) = exp(-sum p_i log p_i) per
     layer (detecting Dec 2026 Silent Collapse, Leger et al., arXiv:2612.29065),
     plus spectral norm & Frobenius norm (detecting Divergence).
  2. `zero_state_ablation(model, val_loader, bytes_per_token, chunk_size=128, max_batches=16)`:
     Computes Delta_BPB_zero_M = BPB(M_{c-1} = 0) - BPB(normal) on identical
     validation batches to verify inter-chunk fast-weight memory carries real signal.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .model import GatedDeltaNetLM


def _ensure_experiments_on_path() -> None:
    exp_root = str(Path(__file__).resolve().parent.parent)
    if exp_root not in sys.path:
        sys.path.insert(0, exp_root)


_ensure_experiments_on_path()


def effective_rank_from_matrices(states: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Shannon effective rank of matrix batch [..., K, V].

    erank(M) = exp(-sum_i p_i log p_i),  p_i = sigma_i / sum_j sigma_j
    Returns tensor of shape [...] with values in [1, min(K, V)] (or 0 for zero matrices).
    """
    svals = torch.linalg.svdvals(states.float())  # [..., r]
    s_sum = svals.sum(dim=-1, keepdim=True)
    probs = svals / (s_sum + eps)
    entropy = -(probs * torch.log(probs.clamp(min=eps))).sum(dim=-1)
    erank = torch.exp(entropy)
    # Zero matrices have undefined singular distribution -> report 0.0 explicitly
    is_nonzero = (s_sum.squeeze(-1) > eps).to(erank.dtype)
    return erank * is_nonzero


@torch.no_grad()
def compute_memory_erank(
    model: GatedDeltaNetLM,
    batch_x: torch.Tensor,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Extract final fast-weight state M_T ([L, B, H, d, d]) and compute erank(M_T).

    Args:
        model: GatedDeltaNetLM instance.
        batch_x: Input token IDs tensor of shape [B, T].
        amp_dtype: Optional autocast dtype on CUDA (e.g. torch.bfloat16).

    Returns:
        Dict containing:
          - mean_erank: float averaged across all layers, batch items, heads
          - min_layer_erank: float worst-layer effective rank
          - mean_erank_ratio: mean_erank / head_dim in [0, 1]
          - per_layer_erank: List[float] of length L
          - mean_spectral_norm: float average sigma_1(M_T) (divergence watch)
          - max_spectral_norm: float worst-case sigma_1(M_T)
          - mean_frob_norm: float average ||M_T||_F
          - head_dim: int
          - silent_collapse_warning: bool (True if mean_erank < 0.25 * head_dim)
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    batch_x = batch_x.to(device)
    use_amp = amp_dtype is not None and device.type == "cuda"

    try:
        with torch.amp.autocast(
            device_type="cuda" if use_amp else "cpu",
            dtype=amp_dtype or torch.float32,
            enabled=use_amp,
        ):
            out = model(batch_x, return_keys=False, return_final_states=True)
        assert out.final_states is not None, "Model did not return final_states"
        states = out.final_states.float()  # [L, B, H, K, V]
    finally:
        if was_training:
            model.train()

    L, B, H, K, V = states.shape
    r_dim = min(K, V)
    svals = torch.linalg.svdvals(states)  # [L, B, H, r_dim]
    s_sum = svals.sum(dim=-1, keepdim=True)
    probs = svals / (s_sum + 1e-12)
    entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)
    eranks = torch.exp(entropy) * (s_sum.squeeze(-1) > 1e-12).float()  # [L, B, H]

    per_layer_erank: List[float] = [float(eranks[l].mean().item()) for l in range(L)]
    mean_erank = float(eranks.mean().item())
    min_layer_erank = min(per_layer_erank) if per_layer_erank else 0.0

    spectral_norms = svals[..., 0]  # [L, B, H]
    frob_norms = torch.linalg.norm(states, ord="fro", dim=(-2, -1))  # [L, B, H]

    return {
        "mean_erank": mean_erank,
        "min_layer_erank": min_layer_erank,
        "mean_erank_ratio": mean_erank / float(r_dim),
        "per_layer_erank": per_layer_erank,
        "mean_spectral_norm": float(spectral_norms.mean().item()),
        "max_spectral_norm": float(spectral_norms.max().item()),
        "mean_frob_norm": float(frob_norms.mean().item()),
        "head_dim": int(r_dim),
        "silent_collapse_warning": mean_erank < 0.25 * float(r_dim),
    }


@torch.no_grad()
def zero_state_ablation(
    model: GatedDeltaNetLM,
    val_loader: Any,
    bytes_per_token: float,
    chunk_size: int = 128,
    max_batches: int = 16,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Compare normal BPB vs zeroed inter-chunk memory M_{c-1} = 0 on identical batches.

    Computes:
        Delta_BPB_zero_M = BPB(M_{c-1} = 0) - BPB(normal)
    A positive value (>= 0.02 BPB) proves inter-chunk fast-weight memory is
    genuinely carrying predictive signal rather than being bypassed by local ops.
    """
    from shared.losses import nats_to_bpb

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"

    n_batches = min(max_batches, len(val_loader)) if len(val_loader) > 0 else max_batches
    if n_batches <= 0:
        raise ValueError("val_loader has zero available batches for zero_state_ablation")

    def _eval_mode(zero_state: bool) -> float:
        val_loader.set_step(0)
        total_nats = 0.0
        for _ in range(n_batches):
            x, y = val_loader.next_batch()
            x = x.to(device)
            y = y.to(device)
            with torch.amp.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                loss, _ = model.compute_lm_loss(
                    x,
                    y,
                    return_keys=False,
                    zero_interchunk_state=zero_state,
                    zero_state_chunk_size=chunk_size,
                )
            total_nats += float(loss.item())
        return total_nats / float(n_batches)

    try:
        nats_normal = _eval_mode(zero_state=False)
        nats_zero_m = _eval_mode(zero_state=True)
    finally:
        if was_training:
            model.train()

    bpb_normal = nats_to_bpb(nats_normal, bytes_per_token)
    bpb_zero_m = nats_to_bpb(nats_zero_m, bytes_per_token)
    delta_bpb = bpb_zero_m - bpb_normal

    return {
        "bpb_normal": float(bpb_normal),
        "bpb_zero_m": float(bpb_zero_m),
        "delta_bpb_zero_m": float(delta_bpb),
        "nats_normal": float(nats_normal),
        "nats_zero_m": float(nats_zero_m),
        "delta_nats_zero_m": float(nats_zero_m - nats_normal),
        "chunk_size": int(chunk_size),
        "batches": int(n_batches),
        "dead_memory_warning": delta_bpb < 0.02,
    }
