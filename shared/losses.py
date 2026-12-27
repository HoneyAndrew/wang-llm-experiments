"""Memory-safe linear projection + FP32 cross-entropy loss and BPB conversion."""

from __future__ import annotations

import math
from typing import Dict, Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows pure-Python imports without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss as _LigerFLCE
except Exception:  # pragma: no cover - optional CUDA acceleration
    _LigerFLCE = None

_LIGER_CACHE: Dict[int, object] = {}


def _require_torch() -> None:
    if torch is None or F is None:
        raise ImportError(
            "PyTorch is required for chunked_cross_entropy. "
            "Install torch or run in a PyTorch-enabled environment."
        )


def _get_compute_dtype(hidden: "torch.Tensor", weight: "torch.Tensor") -> "torch.dtype":
    """Determine linear projection dtype respecting active PyTorch autocast."""
    if hidden.is_cuda:
        try:
            autocast_on = bool(torch.is_autocast_enabled("cuda"))
        except TypeError:
            autocast_on = bool(torch.is_autocast_enabled())
        if autocast_on:
            if hasattr(torch, "get_autocast_dtype"):
                return torch.get_autocast_dtype("cuda")
            return torch.get_autocast_gpu_dtype()
    elif hidden.device.type == "cpu":
        try:
            autocast_on = bool(torch.is_autocast_enabled("cpu"))
        except TypeError:
            autocast_on = bool(
                hasattr(torch, "is_autocast_cpu_enabled")
                and torch.is_autocast_cpu_enabled()
            )
        if autocast_on:
            if hasattr(torch, "get_autocast_dtype"):
                return torch.get_autocast_dtype("cpu")
            return torch.get_autocast_cpu_dtype()

    if hidden.dtype != weight.dtype:
        return torch.promote_types(hidden.dtype, weight.dtype)
    return hidden.dtype


def _get_liger_loss_fn(ignore_index: int):
    if _LigerFLCE is None:
        return None
    fn = _LIGER_CACHE.get(ignore_index)
    if fn is None:
        fn = _LigerFLCE(ignore_index=ignore_index, reduction="mean")
        _LIGER_CACHE[ignore_index] = fn
    return fn


if torch is not None:

    class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
        """Chunked linear projection + FP32 CE keeping peak logits memory O(chunk_size * V).

        Forward never retains per-chunk [chunk_size, V] logits for backward; backward
        recomputes one chunk of logits at a time, computes dL/d(logits) in-place in FP32,
        and accumulates gradients into grad_hidden and grad_weight.
        """

        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            hidden_flat: "torch.Tensor",
            weight: "torch.Tensor",
            bias: Optional["torch.Tensor"],
            targets_flat: "torch.Tensor",
            chunk_size: int,
            ignore_index: int,
            proj_dtype: "torch.dtype",
        ) -> "torch.Tensor":
            n_tokens = hidden_flat.shape[0]
            valid_count_t = (targets_flat != ignore_index).sum().to(torch.float32)

            ctx.save_for_backward(
                hidden_flat,
                weight,
                bias if bias is not None else torch.empty(0, device=hidden_flat.device),
                targets_flat,
                valid_count_t,
            )
            ctx.has_bias = bias is not None
            ctx.chunk_size = chunk_size
            ctx.ignore_index = ignore_index
            ctx.proj_dtype = proj_dtype

            w_proj = weight.to(proj_dtype)
            b_proj = bias.to(proj_dtype) if bias is not None else None
            total_loss = torch.zeros((), device=hidden_flat.device, dtype=torch.float32)

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                t_c = targets_flat[start:end]
                h_c = hidden_flat[start:end].to(proj_dtype)
                logits = F.linear(h_c, w_proj, b_proj).float()
                total_loss = total_loss + F.cross_entropy(
                    logits, t_c, ignore_index=ignore_index, reduction="sum"
                )
                del logits

            return torch.where(
                valid_count_t > 0,
                total_loss / valid_count_t.clamp_min(1.0),
                torch.zeros_like(total_loss),
            )

        @staticmethod
        def backward(ctx, grad_output: "torch.Tensor"):  # type: ignore[override]
            hidden_flat, weight, saved_bias, targets_flat, valid_count_t = ctx.saved_tensors
            bias = saved_bias if ctx.has_bias else None
            chunk_size: int = ctx.chunk_size
            ignore_index: int = ctx.ignore_index
            proj_dtype: "torch.dtype" = ctx.proj_dtype

            need_h = ctx.needs_input_grad[0]
            need_w = ctx.needs_input_grad[1]
            need_b = ctx.has_bias and ctx.needs_input_grad[2]

            grad_hidden = torch.zeros_like(hidden_flat) if need_h else None
            grad_weight_acc = (
                torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
                if need_w
                else None
            )
            grad_bias_acc = (
                torch.zeros(bias.shape, device=bias.device, dtype=torch.float32)
                if (need_b and bias is not None)
                else None
            )

            if not (need_h or need_w or need_b):
                return grad_hidden, None, None, None, None, None, None

            inv_valid = torch.where(
                valid_count_t > 0,
                1.0 / valid_count_t.clamp_min(1.0),
                torch.zeros_like(valid_count_t),
            )
            scale = grad_output.float() * inv_valid
            w_proj = weight.to(proj_dtype)
            b_proj = bias.to(proj_dtype) if bias is not None else None
            n_tokens = hidden_flat.shape[0]

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                t_c = targets_flat[start:end]
                valid_mask = t_c != ignore_index
                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
                valid_f = valid_mask.to(torch.float32).unsqueeze(1)

                h_c = hidden_flat[start:end].to(proj_dtype)
                logits = F.linear(h_c, w_proj, b_proj).float()
                probs = torch.softmax(logits, dim=-1)
                del logits

                # Branchless, sync-free in-place dL/d(logits) in FP32
                probs.scatter_add_(1, safe_t.unsqueeze(1), -valid_f)
                probs.mul_(valid_f * scale)

                if need_b and grad_bias_acc is not None:
                    grad_bias_acc.add_(probs.sum(dim=0))

                dlogits_proj = probs.to(proj_dtype)
                del probs

                if need_h and grad_hidden is not None:
                    grad_hidden[start:end] = torch.matmul(dlogits_proj, w_proj).to(
                        hidden_flat.dtype
                    )
                if need_w and grad_weight_acc is not None:
                    grad_weight_acc.add_(torch.matmul(dlogits_proj.t(), h_c).float())
                del dlogits_proj

            grad_weight = (
                grad_weight_acc.to(weight.dtype)
                if grad_weight_acc is not None
                else None
            )
            grad_bias = (
                grad_bias_acc.to(bias.dtype)
                if (grad_bias_acc is not None and bias is not None)
                else None
            )
            return grad_hidden, grad_weight, grad_bias, None, None, None, None


def chunked_cross_entropy(
    hidden: "torch.Tensor",
    lm_head_weight: "torch.Tensor",
    targets: "torch.Tensor",
    chunk_size: int = 1024,
    ignore_index: int = -100,
    use_liger: bool = True,
    bias: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Memory-safe chunked linear projection + FP32 cross-entropy loss.

    Never materializes the full ``[B, T, V]`` FP32 logits tensor. On CUDA when
    ``liger_kernel`` is installed and ``use_liger=True``, delegates to
    ``LigerFusedLinearCrossEntropyLoss``; otherwise uses a custom autograd
    chunked implementation with peak logits memory ``O(chunk_size * V)``.

    Args:
        hidden: Final hidden states of shape ``[B, T, D]`` or ``[N, D]``.
        lm_head_weight: Output projection weight of shape ``[V, D]``.
        targets: Target token IDs of shape ``[B, T]`` or ``[N]``.
        chunk_size: Number of tokens projected per chunk (default: 1024).
        ignore_index: Target ID excluded from loss computation (default: -100).
        use_liger: If True, use Liger Kernel fused loss on CUDA when available.
        bias: Optional output projection bias of shape ``[V]``.

    Returns:
        Scalar mean cross-entropy loss in nats (FP32 tensor).
    """
    _require_torch()

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if hidden.ndim < 2:
        raise ValueError(f"hidden must have at least 2 dims [..., D], got {hidden.shape}")
    if lm_head_weight.ndim != 2:
        raise ValueError(
            f"lm_head_weight must be 2D [V, D], got {lm_head_weight.shape}"
        )

    hidden_dim = hidden.shape[-1]
    if lm_head_weight.shape[1] != hidden_dim:
        raise ValueError(
            f"Dimension mismatch: hidden last dim {hidden_dim} != "
            f"lm_head_weight dim 1 ({lm_head_weight.shape[1]})"
        )

    hidden_flat = hidden.reshape(-1, hidden_dim)
    targets_flat = targets.reshape(-1).to(dtype=torch.long)

    if hidden_flat.shape[0] != targets_flat.shape[0]:
        raise ValueError(
            f"Token count mismatch: hidden has {hidden_flat.shape[0]} tokens, "
            f"targets has {targets_flat.shape[0]}"
        )
    if hidden_flat.shape[0] == 0:
        raise ValueError("hidden and targets must be non-empty")

    if bias is not None and (bias.ndim != 1 or bias.shape[0] != lm_head_weight.shape[0]):
        raise ValueError(
            f"bias must have shape [{lm_head_weight.shape[0]}], got {bias.shape}"
        )

    proj_dtype = _get_compute_dtype(hidden_flat, lm_head_weight)

    # Optional Liger Kernel fast path on CUDA
    if (
        use_liger
        and _LigerFLCE is not None
        and hidden_flat.is_cuda
        and lm_head_weight.is_cuda
        and targets_flat.is_cuda
    ):
        liger_fn = _get_liger_loss_fn(ignore_index)
        if liger_fn is not None:
            w_in = lm_head_weight.to(proj_dtype).contiguous()
            h_in = hidden_flat.to(proj_dtype).contiguous()
            t_in = targets_flat.contiguous()
            b_in = bias.to(proj_dtype).contiguous() if bias is not None else None
            # Liger signature: forward(lin_weight, _input, target, bias=None)
            return liger_fn(w_in, h_in, t_in, b_in).float()

    needs_grad = torch.is_grad_enabled() and (
        hidden_flat.requires_grad
        or lm_head_weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )

    if not needs_grad:
        with torch.no_grad():
            n_tokens = hidden_flat.shape[0]
            valid_count_t = (targets_flat != ignore_index).sum().to(torch.float32)
            w_proj = lm_head_weight.to(proj_dtype)
            b_proj = bias.to(proj_dtype) if bias is not None else None
            total_loss = torch.zeros((), device=hidden_flat.device, dtype=torch.float32)
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                t_c = targets_flat[start:end]
                h_c = hidden_flat[start:end].to(proj_dtype)
                logits = F.linear(h_c, w_proj, b_proj).float()
                total_loss = total_loss + F.cross_entropy(
                    logits, t_c, ignore_index=ignore_index, reduction="sum"
                )
                del logits
            return torch.where(
                valid_count_t > 0,
                total_loss / valid_count_t.clamp_min(1.0),
                torch.zeros_like(total_loss),
            )

    return _ChunkedLinearCrossEntropyFn.apply(
        hidden_flat,
        lm_head_weight,
        bias,
        targets_flat,
        int(chunk_size),
        int(ignore_index),
        proj_dtype,
    )


def nats_to_bpb(nats: float, bytes_per_token: float) -> float:
    """Convert mean token cross-entropy in nats to exact Bits-Per-Byte (BPB)."""
    if bytes_per_token <= 0.0 or not math.isfinite(bytes_per_token):
        raise ValueError(
            f"bytes_per_token must be finite and positive, got {bytes_per_token}"
        )
    return float(nats) / (math.log(2.0) * float(bytes_per_token))
