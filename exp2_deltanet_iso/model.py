"""Gated DeltaNet LM with stock FLA kernel support + exact pure-PyTorch fallback.

Implements all verifier fixes from audit #9:
  1. 32,768-vocab scale_62m preset (61.0M total params, 27.5% embeddings < 32%).
  2. Stock flash-linear-attention (fla) chunk_gated_delta_rule on CUDA when installed
     (zero custom Newton-Schulz chunk loops; preserves full A100 sm_80 throughput).
  3. Exact pure-PyTorch chunked WY & recurrent fallbacks (identical < 1e-4 in FP32)
     for CPU testing, state M_T extraction, and fallback execution.
  4. Opt-in exposure of pre-L2-norm keys (k_pre) and post-L2-norm unit keys (k_unit)
     in [B, H, T, d] layout (return_keys=False has zero inference overhead).
  5. Strict zero_interchunk_state=True mode resetting M_{c-1} = 0 at every chunk
     boundary for Zero-State Ablation (Delta_BPB_zero_M).
  6. Memory-safe shared.losses.chunked_cross_entropy (eliminating 26.4 GB logits OOM).
"""

from __future__ import annotations

import inspect
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_experiments_on_path() -> None:
    exp_root = str(Path(__file__).resolve().parent.parent)
    if exp_root not in sys.path:
        sys.path.insert(0, exp_root)


_ensure_experiments_on_path()

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule

    _FLA_AVAILABLE = True
    _FLA_SIG = inspect.signature(_fla_chunk_gated_delta_rule).parameters
except Exception:
    _fla_chunk_gated_delta_rule = None
    _FLA_AVAILABLE = False
    _FLA_SIG = {}


def is_fla_available() -> bool:
    """Return True if flash-linear-attention chunk_gated_delta_rule is importable."""
    return _FLA_AVAILABLE


@dataclass
class DeltaNetConfig:
    """Configuration for Gated DeltaNet language model."""

    vocab_size: int = 32768
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    head_dim: int = 64
    d_ff: int = 1536
    max_seq_len: int = 2048
    conv_size: int = 4
    chunk_size: int = 64
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    use_short_conv: bool = True
    use_fla: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )

    @classmethod
    def scale_62m(cls, **overrides: Any) -> "DeltaNetConfig":
        """~61.0M total params with 32,768 vocab (27.5% embeddings < 32%)."""
        cfg = dict(
            vocab_size=32768,
            d_model=512,
            n_layers=12,
            n_heads=8,
            head_dim=64,
            d_ff=1536,
            max_seq_len=2048,
            conv_size=4,
            chunk_size=64,
            tie_word_embeddings=True,
            use_short_conv=True,
            use_fla=True,
        )
        cfg.update(overrides)
        return cls(**cfg)

    @classmethod
    def tiny_cpu(cls, **overrides: Any) -> "DeltaNetConfig":
        """Tiny ~115K param config for fast deterministic CPU unit tests."""
        cfg = dict(
            vocab_size=512,
            d_model=64,
            n_layers=2,
            n_heads=4,
            head_dim=16,
            d_ff=128,
            max_seq_len=128,
            conv_size=4,
            chunk_size=32,
            tie_word_embeddings=True,
            use_short_conv=True,
            use_fla=False,
        )
        cfg.update(overrides)
        return cls(**cfg)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "DeltaNetConfig":
        presets = {
            "scale_62m": cls.scale_62m,
            "tiny_cpu": cls.tiny_cpu,
        }
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: {sorted(presets)}")
        return presets[name](**overrides)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DeltaNetOutput:
    """Structured forward output with optional training-only key & state hooks."""

    hidden: torch.Tensor
    k_pre_list: Optional[List[torch.Tensor]] = None
    k_unit_list: Optional[List[torch.Tensor]] = None
    final_states: Optional[torch.Tensor] = None  # [L, B, H, K, V] when requested


def recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact sequential Gated DeltaNet recurrence in FP32.

    Args:
        q, k: [B, T, H, K] (expected L2-normalized).
        v: [B, T, H, V].
        g: [B, T, H] log-decay (<= 0), alpha_t = exp(g_t).
        beta: [B, T, H] write step size in (0, 1].
        scale: optional query scaling factor (default K**-0.5).
        initial_state: optional [B, H, K, V] incoming fast-weight state.
        output_final_state: whether to return final state [B, H, K, V].

    Recurrence:
        S_t = alpha_t * S_{t-1} + beta_t * k_t * (v_t - alpha_t * S_{t-1}^T k_t)^T
        o_t = S_t^T (q_t * scale)
    """
    orig_dtype = q.dtype
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** -0.5

    q_f = q.float() * scale
    k_f = k.float()
    v_f = v.float()
    alpha = torch.exp(g.float().clamp(max=0.0))  # [B, T, H]
    beta_f = beta.float()

    if initial_state is None:
        S = torch.zeros((B, H, K, V), dtype=torch.float32, device=q.device)
    else:
        S = initial_state.float().clone()

    outputs = []
    for t in range(T):
        q_t = q_f[:, t]  # [B, H, K]
        k_t = k_f[:, t]  # [B, H, K]
        v_t = v_f[:, t]  # [B, H, V]
        a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        b_t = beta_f[:, t].unsqueeze(-1)  # [B, H, 1]

        S_decayed = a_t * S
        # v_mem = S_decayed^T k_t -> [B, H, V]
        v_mem = torch.einsum("bhkv,bhk->bhv", S_decayed, k_t)
        delta_t = b_t * (v_t - v_mem)  # [B, H, V]
        S = S_decayed + torch.einsum("bhk,bhv->bhkv", k_t, delta_t)
        o_t = torch.einsum("bhkv,bhk->bhv", S, q_t)
        outputs.append(o_t)

    o = torch.stack(outputs, dim=1).to(orig_dtype)
    final_state = S if output_final_state else None
    return o, final_state


def chunk_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    zero_interchunk_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact pure-PyTorch chunked WY Gated DeltaNet (matches recurrent < 1e-4).

    Computes all intra-chunk WY factors (I + L)^{-1} in parallel across chunks via
    unit lower-triangular solves, then propagates the [B, H, K, V] state across
    N_c = ceil(T / chunk_size) chunks. When zero_interchunk_state=True, resets
    S_prev = 0 at every chunk boundary so only intra-chunk memory is active.
    """
    orig_dtype = q.dtype
    B, T, H, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** -0.5

    C = min(chunk_size, T) if T > 0 else chunk_size
    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        g = F.pad(g, (0, 0, 0, pad_len))  # pad g with 0.0 -> alpha=1 (no-op with k=0,beta=0)
        beta = F.pad(beta, (0, 0, 0, pad_len))

    T_pad = q.shape[1]
    N_c = T_pad // C

    # Transpose to [B, H, N_c, C, ...] in FP32 for exact WY numerical stability
    q_c = (q.float() * scale).permute(0, 2, 1, 3).reshape(B, H, N_c, C, K)
    k_c = k.float().permute(0, 2, 1, 3).reshape(B, H, N_c, C, K)
    v_c = v.float().permute(0, 2, 1, 3).reshape(B, H, N_c, C, V)
    g_c = g.float().clamp(max=0.0).permute(0, 2, 1).reshape(B, H, N_c, C)
    beta_c = beta.float().permute(0, 2, 1).reshape(B, H, N_c, C)

    # Cumulative log-decay within each chunk: Gamma_i = sum_{r=0}^i g_r <= 0
    Gamma = torch.cumsum(g_c, dim=-1)  # [B, H, N_c, C]
    gamma = torch.exp(Gamma)  # [B, H, N_c, C]

    # Pairwise log-decay diff: Gamma_i - Gamma_j <= 0 for i >= j
    tril_strict = torch.tril(
        torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=-1
    )
    tril_incl = torch.tril(
        torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=0
    )
    eye = torch.eye(C, dtype=torch.float32, device=q.device)

    diff = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)  # [B, H, N_c, C, C]
    # Mask BEFORE exp so upper triangle never evaluates exp(+large) -> inf * 0 = nan
    decay_strict = torch.exp(diff.masked_fill(~tril_strict, 0.0).clamp(max=0.0)) * tril_strict
    decay_incl = torch.exp(diff.masked_fill(~tril_incl, 0.0).clamp(max=0.0)) * tril_incl

    # Strictly lower-triangular L_{i,j} = beta_i * exp(Gamma_i - Gamma_j) * (k_i^T k_j)
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, N_c, C, C]
    L = (beta_c.unsqueeze(-1) * decay_strict) * kk
    A_lower = eye + L  # unit lower-triangular

    # Solve (I + L) U_c = beta_c * V_c  and  (I + L) W_c = beta_c * gamma_c * K_c
    rhs_v = beta_c.unsqueeze(-1) * v_c
    rhs_k = (beta_c * gamma).unsqueeze(-1) * k_c
    U_c = torch.linalg.solve_triangular(A_lower, rhs_v, upper=False, unitriangular=True)
    W_c = torch.linalg.solve_triangular(A_lower, rhs_k, upper=False, unitriangular=True)

    # Intra-chunk causal attention matrix M_attn_{i,j} = exp(Gamma_i - Gamma_j) * (q_i^T k_j)
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))
    M_attn = decay_incl * qk

    # Fast parallel path when inter-chunk state is explicitly zeroed!
    if zero_interchunk_state:
        O_c = torch.matmul(M_attn, U_c)  # [B, H, N_c, C, V]
        o = O_c.reshape(B, H, T_pad, V).permute(0, 2, 1, 3)[:, :T].to(orig_dtype)
        if output_final_state:
            # Final chunk state starting from S_prev = 0
            end_decay = torch.exp((Gamma[:, :, -1, -1:] - Gamma[:, :, -1, :]).clamp(max=0.0))
            k_scaled = end_decay.unsqueeze(-1) * k_c[:, :, -1]
            S_last = torch.matmul(k_scaled.transpose(-1, -2), U_c[:, :, -1])
            return o, S_last
        return o, None

    if initial_state is None:
        S = torch.zeros((B, H, K, V), dtype=torch.float32, device=q.device)
    else:
        S = initial_state.float()

    chunk_outputs = []
    for c in range(N_c):
        U_i = U_c[:, :, c]  # [B, H, C, V]
        W_i = W_c[:, :, c]  # [B, H, C, K]
        q_i = q_c[:, :, c]  # [B, H, C, K]
        k_i = k_c[:, :, c]  # [B, H, C, K]
        gamma_i = gamma[:, :, c]  # [B, H, C]
        Gamma_i = Gamma[:, :, c]  # [B, H, C]
        M_i = M_attn[:, :, c]  # [B, H, C, C]

        Delta_i = U_i - torch.matmul(W_i, S)  # [B, H, C, V]
        O_i = torch.matmul(gamma_i.unsqueeze(-1) * q_i, S) + torch.matmul(M_i, Delta_i)
        chunk_outputs.append(O_i)

        # Propagate state to chunk end: S = gamma_{C-1} * S + (exp(Gamma_{C-1} - Gamma) * K)^T Delta
        gamma_end = gamma_i[:, :, -1:].unsqueeze(-1)  # [B, H, 1, 1]
        end_decay = torch.exp((Gamma_i[:, :, -1:] - Gamma_i).clamp(max=0.0))  # [B, H, C]
        k_weighted = end_decay.unsqueeze(-1) * k_i  # [B, H, C, K]
        S = gamma_end * S + torch.matmul(k_weighted.transpose(-1, -2), Delta_i)

    o = torch.stack(chunk_outputs, dim=2).reshape(B, H, T_pad, V).permute(0, 2, 1, 3)[:, :T]
    o = o.to(orig_dtype)
    final_state = S if output_final_state else None
    return o, final_state


def _call_fla_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    zero_interchunk_state: bool = False,
    zero_state_chunk_size: int = 128,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Invoke stock FLA chunk_gated_delta_rule with version-safe kwargs."""
    assert _fla_chunk_gated_delta_rule is not None

    def _invoke(q_in, k_in, v_in, g_in, b_in, init_s, out_s):
        kwargs: dict = {
            "scale": scale,
            "initial_state": init_s,
            "output_final_state": out_s,
        }
        if "use_qk_l2norm_in_kernel" in _FLA_SIG:
            kwargs["use_qk_l2norm_in_kernel"] = False
        if "head_first" in _FLA_SIG:
            kwargs["head_first"] = False
        return _fla_chunk_gated_delta_rule(q_in, k_in, v_in, g_in, b_in, **kwargs)

    if not zero_interchunk_state:
        return _invoke(q, k, v, g, beta, initial_state, output_final_state)

    # Zero-State Ablation at full Triton speed: reshape into independent chunks with S_0 = 0
    B, T, H, K = q.shape
    V = v.shape[-1]
    C = min(zero_state_chunk_size, T)
    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        g = F.pad(g, (0, 0, 0, pad_len))
        beta = F.pad(beta, (0, 0, 0, pad_len))

    T_pad = q.shape[1]
    N_c = T_pad // C
    q_r = q.reshape(B * N_c, C, H, K).contiguous()
    k_r = k.reshape(B * N_c, C, H, K).contiguous()
    v_r = v.reshape(B * N_c, C, H, V).contiguous()
    g_r = g.reshape(B * N_c, C, H).contiguous()
    b_r = beta.reshape(B * N_c, C, H).contiguous()

    o_r, s_r = _invoke(q_r, k_r, v_r, g_r, b_r, None, output_final_state)
    o = o_r.reshape(B, T_pad, H, V)[:, :T]
    if output_final_state and s_r is not None:
        s_last = s_r.reshape(B, N_c, H, K, V)[:, -1]
        return o, s_last
    return o, None


class RMSNorm(nn.Module):
    """Standard RMSNorm (FP32 variance accumulation for BF16 safety)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class CausalDepthwiseConv1d(nn.Module):
    """Causal short depthwise Conv1d (kernel_size=4) used in Gated DeltaNet."""

    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x_t = x.transpose(1, 2)
        x_pad = F.pad(x_t, (self.kernel_size - 1, 0))
        return self.conv(x_pad).transpose(1, 2)


class SwiGLUMLP(nn.Module):
    """Standard SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GatedDeltaNetLayer(nn.Module):
    """Single Gated DeltaNet sequence-mixing layer.

    Note on key geometry: q_conv and k_conv are intentionally kept unconstrained
    (no SiLU truncation before L2-normalization) so pre-L2-norm keys k_pre have
    full support over R^d and can match isotropic N(0, I_d) cleanly without
    fighting a positive-orthant lower bound, while v_conv and the output gate g
    use SiLU matching Gated DeltaNet. All variants (D0, D1, D2) share this exact
    layer identically.
    """

    def __init__(self, config: DeltaNetConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim ** -0.5

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.g_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.a_proj = nn.Linear(config.d_model, config.n_heads, bias=False)
        self.b_proj = nn.Linear(config.d_model, config.n_heads, bias=False)

        # Mamba2 / Gated DeltaNet log-decay parameterization: g = -exp(A_log) * softplus(a + dt_bias)
        A_init = torch.empty(config.n_heads).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A_init))
        dt_init = torch.exp(
            torch.empty(config.n_heads).uniform_(math.log(0.001), math.log(0.1))
        )
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_dt)

        if config.use_short_conv:
            self.q_conv = CausalDepthwiseConv1d(config.d_model, config.conv_size)
            self.k_conv = CausalDepthwiseConv1d(config.d_model, config.conv_size)
            self.v_conv = CausalDepthwiseConv1d(config.d_model, config.conv_size)
        else:
            self.q_conv = None
            self.k_conv = None
            self.v_conv = None

        self.o_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        return_keys: bool = False,
        return_final_state: bool = False,
        zero_interchunk_state: bool = False,
        zero_state_chunk_size: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        B, T, D = x.shape
        H, K = self.n_heads, self.head_dim

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        g_out = self.g_proj(x)

        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = F.silu(self.v_conv(v))
        else:
            v = F.silu(v)

        q = q.view(B, T, H, K)
        k_pre = k.view(B, T, H, K)
        v = v.view(B, T, H, K)

        # L2-normalize queries & keys in FP32 for unit-norm stability
        q_unit = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(q.dtype)
        k_unit = F.normalize(k_pre.float(), p=2, dim=-1, eps=1e-6).to(k_pre.dtype)

        # Log-decay g <= 0 and write step beta in (0, 1)
        g = -torch.exp(self.A_log.float()) * F.softplus(
            self.a_proj(x).float() + self.dt_bias.float()
        )
        beta = torch.sigmoid(self.b_proj(x).float())

        chunk_sz = zero_state_chunk_size or self.config.chunk_size
        use_fla_now = (
            self.config.use_fla
            and _FLA_AVAILABLE
            and x.is_cuda
            and (not return_final_state or not zero_interchunk_state)
        )

        if use_fla_now:
            o, final_state = _call_fla_chunk_gated_delta_rule(
                q=q_unit,
                k=k_unit,
                v=v,
                g=g.float(),
                beta=beta.to(q_unit.dtype),
                scale=self.scale,
                initial_state=None,
                output_final_state=return_final_state,
                zero_interchunk_state=zero_interchunk_state,
                zero_state_chunk_size=chunk_sz,
            )
        else:
            o, final_state = chunk_gated_delta_rule_ref(
                q=q_unit,
                k=k_unit,
                v=v,
                g=g,
                beta=beta,
                scale=self.scale,
                initial_state=None,
                output_final_state=return_final_state,
                chunk_size=chunk_sz,
                zero_interchunk_state=zero_interchunk_state,
            )

        o = self.o_norm(o).reshape(B, T, D)
        o = o * F.silu(g_out)
        out = self.o_proj(o)

        if return_keys:
            # Expose in [B, H, T, d] layout as specified by iso_losses contract
            k_pre_out = k_pre.permute(0, 2, 1, 3)
            k_unit_out = k_unit.permute(0, 2, 1, 3)
        else:
            k_pre_out = None
            k_unit_out = None

        return out, k_pre_out, k_unit_out, final_state


class GatedDeltaNetBlock(nn.Module):
    """Pre-norm Gated DeltaNet block (DeltaNet sequence mixer + SwiGLU MLP)."""

    def __init__(self, config: DeltaNetConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = GatedDeltaNetLayer(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        return_keys: bool = False,
        return_final_state: bool = False,
        zero_interchunk_state: bool = False,
        zero_state_chunk_size: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        h, k_pre, k_unit, final_state = self.attn(
            self.attn_norm(x),
            return_keys=return_keys,
            return_final_state=return_final_state,
            zero_interchunk_state=zero_interchunk_state,
            zero_state_chunk_size=zero_state_chunk_size,
        )
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, k_pre, k_unit, final_state


class GatedDeltaNetLM(nn.Module):
    """Autoregressive Gated DeltaNet language model."""

    def __init__(self, config: DeltaNetConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [GatedDeltaNetBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Depth-scaled residual output projections for stable training
        resid_scale = config.init_std / math.sqrt(2.0 * config.n_layers)
        for block in self.layers:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_scale)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=resid_scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head.weight
        return self.embed_tokens.weight

    def count_parameters(self) -> dict:
        """Return exact total, embedding, non-embedding counts and embedding share."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        if self.lm_head is not None:
            emb += self.lm_head.weight.numel()
        non_emb = total - emb
        return {
            "total": total,
            "embedding": emb,
            "non_embedding": non_emb,
            "embedding_share": emb / max(total, 1),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        return_keys: bool = False,
        return_final_states: bool = False,
        zero_interchunk_state: bool = False,
        zero_state_chunk_size: Optional[int] = None,
    ) -> DeltaNetOutput:
        x = self.embed_tokens(input_ids)

        k_pre_list: Optional[List[torch.Tensor]] = [] if return_keys else None
        k_unit_list: Optional[List[torch.Tensor]] = [] if return_keys else None
        states_list: Optional[List[torch.Tensor]] = [] if return_final_states else None

        for block in self.layers:
            x, k_pre, k_unit, final_state = block(
                x,
                return_keys=return_keys,
                return_final_state=return_final_states,
                zero_interchunk_state=zero_interchunk_state,
                zero_state_chunk_size=zero_state_chunk_size,
            )
            if return_keys:
                assert k_pre_list is not None and k_unit_list is not None
                assert k_pre is not None and k_unit is not None
                k_pre_list.append(k_pre)
                k_unit_list.append(k_unit)
            if return_final_states:
                assert states_list is not None and final_state is not None
                states_list.append(final_state.float())

        hidden = self.final_norm(x)
        final_states = (
            torch.stack(states_list, dim=0) if states_list is not None else None
        )
        return DeltaNetOutput(
            hidden=hidden,
            k_pre_list=k_pre_list,
            k_unit_list=k_unit_list,
            final_states=final_states,
        )

    def compute_lm_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        use_liger: bool = True,
        return_keys: bool = False,
        zero_interchunk_state: bool = False,
        zero_state_chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, DeltaNetOutput]:
        """Forward + memory-safe chunked cross-entropy via shared.losses."""
        from shared.losses import chunked_cross_entropy

        out = self.forward(
            input_ids,
            return_keys=return_keys,
            return_final_states=False,
            zero_interchunk_state=zero_interchunk_state,
            zero_state_chunk_size=zero_state_chunk_size,
        )
        loss = chunked_cross_entropy(
            out.hidden,
            self.lm_head_weight,
            targets,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            use_liger=use_liger,
        )
        return loss, out
