"""Mini-MoE Transformer with Hernanz Layer-0 Centering, Qwen ID Balancing,
token-sorted padded torch.bmm (plus optional ScatterMoE on CUDA), and
memory-safe chunked cross-entropy via shared.losses.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure experiments/ is importable whether run as script or module.
_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

from shared.losses import chunked_cross_entropy  # noqa: E402

try:
    import scattermoe  # type: ignore
    _HAS_SCATTERMOE = True
except Exception:
    scattermoe = None
    _HAS_SCATTERMOE = False


@dataclass
class MoEConfig:
    name: str = "scale_a_moe"
    vocab_size: int = 32768
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff_shared: int = 256
    d_ff_exp: int = 192
    n_experts: int = 32
    top_k: int = 2
    seq_len: int = 1024
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    # Hernanz (arXiv:2610.37914): batch-mean centering on router inputs.
    # Live A100 telemetry showed Layer-0 centering held cv=0.138 while uncentered Layers 1-7 collapsed;
    # default to centering ALL MoE layers while keeping `hernanz_layer0_centering` backward-compatible.
    hernanz_layer0_centering: bool = True
    hernanz_all_layers: bool = True
    # Bounded Qwen ID Balancing (arXiv:2609.39137) hyperparameters on [0, 1] sigmoid scores
    id_ki: float = 0.001
    id_kd: float = 0.0005
    bias_clamp: float = 1.5
    # Optional router z-loss (ST-MoE)
    router_z_loss_coef: float = 1e-3
    # Kernel preference on CUDA
    use_scattermoe: bool = True
    use_liger_ce: bool = True
    ce_chunk_size: int = 1024
    # MSSP reference dimensions (arXiv:2605.14200)
    mssp_base_d: int = 512
    mssp_base_layers: int = 8

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0 and self.top_k > 0 and self.d_ff_exp > 0


def get_preset_config(preset: str, **overrides) -> MoEConfig:
    presets: Dict[str, Dict] = {
        # 31.1M active (14.3M non-emb) / 101.9M total
        "scale_a_moe": dict(
            name="scale_a_moe",
            vocab_size=32768,
            n_layers=8,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff_shared=256,
            d_ff_exp=192,
            n_experts=32,
            top_k=2,
            seq_len=1024,
        ),
        # 29.6M active (12.9M non-emb) / 127.2M total (32x sparsity stress)
        "scale_a_stress": dict(
            name="scale_a_stress",
            vocab_size=32768,
            n_layers=8,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff_shared=256,
            d_ff_exp=128,
            n_experts=64,
            top_k=2,
            seq_len=1024,
        ),
        # 62.8M active (41.8M non-emb) / 328.2M total (MSSP Regime III co-scaled)
        "scale_b_moe": dict(
            name="scale_b_moe",
            vocab_size=32768,
            n_layers=12,
            d_model=640,
            n_heads=10,
            n_kv_heads=5,
            d_ff_shared=384,
            d_ff_exp=192,
            n_experts=64,
            top_k=4,
            seq_len=1024,
        ),
        # 30.9M active-FLOP matched Dense B0 control
        "dense_b0": dict(
            name="dense_b0",
            vocab_size=32768,
            n_layers=8,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff_shared=640,
            d_ff_exp=0,
            n_experts=0,
            top_k=0,
            seq_len=1024,
        ),
        # Fast CPU unit-test preset
        "tiny_cpu": dict(
            name="tiny_cpu",
            vocab_size=1024,
            n_layers=2,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff_shared=32,
            d_ff_exp=32,
            n_experts=8,
            top_k=2,
            seq_len=64,
            use_scattermoe=False,
            use_liger_ce=False,
            ce_chunk_size=128,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(presets)}.")
    kwargs = dict(presets[preset])
    kwargs.update(overrides)
    return MoEConfig(**kwargs)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, dh/2]
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, dh], cos/sin: [T, dh/2]
    t = x.size(2)
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x_f = x.float()
    x1, x2 = x_f[..., 0::2], x_f[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    out = torch.stack((out1, out2), dim=-1).flatten(-2)
    return out.to(x.dtype)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_repeat = self.n_heads // self.n_kv_heads
        assert self.n_heads % self.n_kv_heads == 0

        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.wo(y)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoELayer(nn.Module):
    """Fine-grained SwiGLU MoE + optional shared expert + Hernanz Layer-0 centering
    + Qwen ID Balancing + token-sorted padded torch.bmm (zero Python loop over E).
    """

    def __init__(self, cfg: MoEConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.d_ff_exp = cfg.d_ff_exp
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.hernanz_center = bool(cfg.hernanz_all_layers or (cfg.hernanz_layer0_centering and layer_idx == 0))

        self.shared_expert = SwiGLUFFN(cfg.d_model, cfg.d_ff_shared) if cfg.d_ff_shared > 0 else None

        # Router linear projection (FP32 compute during routing for precision)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)

        # Contiguous 3D expert tensors for batched 3D bmm forward & batched Polar Express-5
        self.w_gate = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_exp, cfg.d_model))
        self.w_up = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_exp, cfg.d_model))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_model, cfg.d_ff_exp))

        # Auxiliary-loss-free dynamic router bias (Qwen ID Balancing, arXiv:2609.39137)
        self.register_buffer("router_bias", torch.zeros(cfg.n_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(cfg.n_experts, dtype=torch.float32))
        self.register_buffer("has_prev_error", torch.tensor(False, dtype=torch.bool))

        # Zero-FLOP exact per-expert token count buffers for optimizer & telemetry
        self.register_buffer("last_expert_counts", torch.zeros(cfg.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("step_expert_counts", torch.zeros(cfg.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("ema_expert_counts", torch.zeros(cfg.n_experts, dtype=torch.float32), persistent=False)
        self._ema_counts_initialized: bool = False
        self._has_step_counts: bool = False
        self.accumulate_step_counts: bool = False

        self.last_telemetry: Dict[str, float] = {}
        self.last_z_loss: Optional[torch.Tensor] = None

    def reset_step_counts(self) -> None:
        self.step_expert_counts.zero_()
        self._has_step_counts = False

    def get_active_expert_counts(self) -> torch.Tensor:
        """Return step-accumulated counts if populated, else last forward counts (zero CUDA host sync)."""
        if self._has_step_counts:
            return self.step_expert_counts
        return self.last_expert_counts

    @torch.no_grad()
    def _record_routing_stats(self, counts_f: torch.Tensor) -> None:
        """Pure GPU tensor accumulation during forward() — ZERO .item() CUDA host syncs in hot path."""
        self.last_expert_counts.copy_(counts_f)
        if self.accumulate_step_counts:
            self.step_expert_counts.add_(counts_f)
            self._has_step_counts = True
        else:
            self.step_expert_counts.copy_(counts_f)
            self._has_step_counts = True

    @torch.no_grad()
    def compute_telemetry(self) -> Dict[str, float]:
        """Compute scalar routing telemetry lazily (called on log/eval steps, not every microbatch)."""
        counts_f = self.get_active_expert_counts().float()
        if float(counts_f.sum().item()) <= 0.0:
            return {
                "cv": 0.0,
                "max_vio": 0.0,
                "min_vio": 0.0,
                "dead_experts": 0.0,
                "starved_10pct": 0.0,
                "bias_span": float((self.router_bias.max() - self.router_bias.min()).item()),
            }
        mean_c = counts_f.mean().clamp_min(1e-8)
        std_c = counts_f.std(unbiased=False)
        cv = float((std_c / mean_c).item())
        max_vio = float(((counts_f.max() - mean_c) / mean_c).item())
        min_vio = float(((mean_c - counts_f.min()) / mean_c).item())
        dead = float((counts_f == 0).float().mean().item())
        ema_src = self.ema_expert_counts if self._ema_counts_initialized else counts_f
        ema_mean = ema_src.mean().clamp_min(1e-8)
        starved = float((ema_src < 0.1 * ema_mean).float().mean().item())
        bias_span = float((self.router_bias.max() - self.router_bias.min()).item())

        self.last_telemetry = {
            "cv": cv,
            "max_vio": max_vio,
            "min_vio": min_vio,
            "dead_experts": dead,
            "starved_10pct": starved,
            "bias_span": bias_span,
        }
        return self.last_telemetry

    @torch.no_grad()
    def update_id_balancing_bias(
        self,
        counts: Optional[torch.Tensor] = None,
        ki: Optional[float] = None,
        kd: Optional[float] = None,
        clamp: Optional[float] = None,
    ) -> Dict[str, float]:
        """Bounded Qwen ID Balancing (arXiv:2609.39137) — pure GPU update (no host sync unless caller reads telemetry):
        - Bounded relative load error: err_i(t) = tanh((n_bar - n_i) / n_bar) in (-1, 1)
          (recovers DeepSeek's bounded sign at extreme skew like max_vio=31 while staying proportional near 0!)
        - Integral update: K_i * err_i(t)
        - Gated derivative fires ONLY when imbalance worsens: err_i(t) * (err_i(t) - err_i(t-1)) > 0
        - Zero-mean re-centering strips common bias drift, clamped to [-bias_clamp, +bias_clamp].
        """
        c = self.get_active_expert_counts() if counts is None else counts.float()
        total = c.sum()
        # Update rolling EMA of expert counts once per step (pure GPU)
        if not self._ema_counts_initialized:
            self.ema_expert_counts.copy_(c)
            self._ema_counts_initialized = True
        else:
            self.ema_expert_counts.mul_(0.98).add_(c, alpha=0.02)

        ki_val = self.cfg.id_ki if ki is None else ki
        kd_val = self.cfg.id_kd if kd is None else kd
        clamp_val = self.cfg.bias_clamp if clamp is None else clamp

        has_tokens = total > 0.0
        n_bar = c.mean().clamp_min(1e-8)
        # Strictly bounded in (-1, 1) to prevent bang-bang oscillation on [0, 1] sigmoid scores!
        err = torch.tanh((n_bar - c) / n_bar)

        integral_term = ki_val * err
        delta_err = err - self.prev_load_error
        worsening = (err * delta_err) > 0.0
        deriv_term = kd_val * torch.where(worsening, delta_err, torch.zeros_like(delta_err))
        deriv_term = torch.where(self.has_prev_error, deriv_term, torch.zeros_like(deriv_term))

        self.prev_load_error.copy_(torch.where(has_tokens, err, self.prev_load_error))
        self.has_prev_error.copy_(self.has_prev_error | has_tokens)

        delta_bias = torch.where(has_tokens, integral_term + deriv_term, torch.zeros_like(err))
        self.router_bias.add_(delta_bias)
        # Zero-mean re-centering (arXiv:2609.39137)
        self.router_bias.sub_(self.router_bias.mean())
        self.router_bias.clamp_(-clamp_val, clamp_val)
        return {}

    def _routed_forward_scattermoe(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Optional ScatterMoE fast path on CUDA when installed and compatible
        # Falls back cleanly if API version differs.
        from scattermoe.parallel_experts import parallel_linear  # type: ignore

        # Sort assignments for ScatterMoE grouped indices
        n_tok, k = topk_idx.shape
        flat_e = topk_idx.reshape(-1)
        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        counts = torch.bincount(sorted_e, minlength=self.n_experts)
        offsets = torch.cumsum(counts, dim=0)
        h_gate = parallel_linear(x_flat, self.w_gate.transpose(1, 2), k, order, offsets, grouped_out=True)
        h_up = parallel_linear(x_flat, self.w_up.transpose(1, 2), k, order, offsets, grouped_out=True)
        h = F.silu(h_gate) * h_up
        out = parallel_linear(
            h,
            self.w_down.transpose(1, 2),
            1,
            order,
            offsets,
            grouped_in=True,
            gates=topk_weights.reshape(-1),
        )
        return out.view(n_tok, self.d_model)

    def _routed_forward_batched_bmm(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized token-sorted padded torch.bmm MoE dispatch (3 batched GEMMs,
        ZERO Python loop over E experts in normal operating regime; automatic
        non-empty slice guard if extreme cold-start skew > 4x mean load).
        """
        n_tok, k = topk_idx.shape
        total_assign = n_tok * k
        device = x_flat.device
        dtype = x_flat.dtype

        flat_experts = topk_idx.reshape(-1)
        flat_tokens = torch.arange(n_tok, device=device).repeat_interleave(k)
        flat_weights = topk_weights.reshape(-1)

        order = torch.argsort(flat_experts)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        max_c = int(counts.max().item())
        if max_c == 0:
            return torch.zeros_like(x_flat)

        mean_c = max(1, total_assign // self.n_experts)
        # Guard against huge transient padding memory if step-0 skew exceeds 4x mean
        if max_c > 4 * mean_c and total_assign > 2048:
            sorted_x = x_flat[sorted_tokens]
            y_sorted = torch.empty_like(sorted_x)
            offsets = torch.cumsum(counts, dim=0)
            starts = offsets - counts
            non_empty = torch.nonzero(counts > 0, as_tuple=False).flatten().tolist()
            for e in non_empty:
                s_i = int(starts[e].item())
                e_i = int(offsets[e].item())
                xe = sorted_x[s_i:e_i]
                ge = F.linear(xe, self.w_gate[e])
                ue = F.linear(xe, self.w_up[e])
                y_sorted[s_i:e_i] = F.linear(F.silu(ge) * ue, self.w_down[e])
            weighted = y_sorted * sorted_weights.to(y_sorted.dtype).unsqueeze(-1)
            y_flat = torch.zeros_like(x_flat)
            y_flat.index_add_(0, sorted_tokens, weighted.to(dtype))
            return y_flat

        # Fast path: 3 batched torch.bmm launches across ALL E experts simultaneously
        pad_align = 8 if device.type == "cuda" else 1
        c_pad = ((max_c + pad_align - 1) // pad_align) * pad_align

        offsets = torch.cumsum(counts, dim=0) - counts  # [E]
        slot_idx = torch.arange(total_assign, device=device) - offsets[sorted_experts]

        padded_x = torch.zeros((self.n_experts, c_pad, self.d_model), device=device, dtype=dtype)
        padded_x[sorted_experts, slot_idx] = x_flat[sorted_tokens]

        gate = torch.bmm(padded_x, self.w_gate.to(dtype).transpose(1, 2))  # [E, c_pad, d_ff_exp]
        up = torch.bmm(padded_x, self.w_up.to(dtype).transpose(1, 2))      # [E, c_pad, d_ff_exp]
        act = F.silu(gate) * up
        out = torch.bmm(act, self.w_down.to(dtype).transpose(1, 2))        # [E, c_pad, d_model]

        gathered = out[sorted_experts, slot_idx] * sorted_weights.to(out.dtype).unsqueeze(-1)
        y_flat = torch.zeros_like(x_flat)
        y_flat.index_add_(0, sorted_tokens, gathered.to(dtype))
        return y_flat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)

        # Hernanz Layer-0 router input centering (arXiv:2610.37914)
        x_router = x_flat.float()
        if self.hernanz_center:
            x_router = x_router - x_router.mean(dim=0, keepdim=True)

        logits = F.linear(x_router, self.router.weight.float())  # [N, E] FP32
        # Router z-loss (ST-MoE): mean(logsumexp(z)^2)
        if self.cfg.router_z_loss_coef > 0.0:
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
        else:
            z_loss = logits.new_zeros(())
        self.last_z_loss = z_loss

        # DeepSeek / Qwen auxiliary-loss-free routing:
        # Top-K selection uses biased scores (s + b); combination weights use unbiased s!
        scores = torch.sigmoid(logits)
        biased_scores = scores + self.router_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)

        raw_topk_scores = scores.gather(1, topk_idx)
        topk_weights = raw_topk_scores / raw_topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts)
        self._record_routing_stats(counts.float())

        if self.cfg.use_scattermoe and _HAS_SCATTERMOE and x.is_cuda:
            try:
                y_routed = self._routed_forward_scattermoe(x_flat, topk_idx, topk_weights)
            except Exception:
                y_routed = self._routed_forward_batched_bmm(x_flat, topk_idx, topk_weights, counts)
        else:
            y_routed = self._routed_forward_batched_bmm(x_flat, topk_idx, topk_weights, counts)

        y = y_routed.view(b, t, d)
        if self.shared_expert is not None:
            y = y + self.shared_expert(x)
        return y, z_loss


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.is_moe = cfg.is_moe
        if self.is_moe:
            self.moe = SparseMoELayer(cfg, layer_idx=layer_idx)
        else:
            self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff_shared)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        if self.is_moe:
            y_ffn, z_loss = self.moe(self.ffn_norm(x))
            x = x + y_ffn
            return x, z_loss
        x = x + self.ffn(self.ffn_norm(x))
        return x, x.new_zeros((), dtype=torch.float32)


class MiniMoETransformer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = _build_rope_cache(cfg.seq_len, cfg.head_dim, cfg.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # MSSP-compatible initialization (arXiv:2605.14200) + depth residual scaling 1/sqrt(2L)
        base_std = 0.02 * math.sqrt(self.cfg.mssp_base_d / float(self.cfg.d_model))
        resid_scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.n_layers))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02 / math.sqrt(self.cfg.d_model / self.cfg.mssp_base_d))

        for blk in self.blocks:
            nn.init.normal_(blk.attn.wq.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.wk.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.wv.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=base_std * resid_scale)
            if blk.is_moe:
                moe = blk.moe
                # Small balanced router init
                nn.init.normal_(moe.router.weight, mean=0.0, std=base_std * 0.5)
                nn.init.normal_(moe.w_gate, mean=0.0, std=base_std)
                nn.init.normal_(moe.w_up, mean=0.0, std=base_std)
                nn.init.normal_(
                    moe.w_down,
                    mean=0.0,
                    std=0.02 * math.sqrt(self.cfg.mssp_base_d / float(max(1, self.cfg.d_ff_exp))) * resid_scale,
                )
                if moe.shared_expert is not None:
                    nn.init.normal_(moe.shared_expert.w_gate.weight, mean=0.0, std=base_std)
                    nn.init.normal_(moe.shared_expert.w_up.weight, mean=0.0, std=base_std)
                    nn.init.normal_(
                        moe.shared_expert.w_down.weight,
                        mean=0.0,
                        std=0.02 * math.sqrt(self.cfg.mssp_base_d / float(max(1, self.cfg.d_ff_shared))) * resid_scale,
                    )
            else:
                nn.init.normal_(blk.ffn.w_gate.weight, mean=0.0, std=base_std)
                nn.init.normal_(blk.ffn.w_up.weight, mean=0.0, std=base_std)
                nn.init.normal_(
                    blk.ffn.w_down.weight,
                    mean=0.0,
                    std=0.02 * math.sqrt(self.cfg.mssp_base_d / float(max(1, self.cfg.d_ff_shared))) * resid_scale,
                )

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def moe_layers(self) -> List[SparseMoELayer]:
        return [blk.moe for blk in self.blocks if blk.is_moe]

    def set_step_count_accumulation(self, enabled: bool) -> None:
        for moe in self.moe_layers():
            moe.accumulate_step_counts = enabled

    def reset_moe_step_counts(self) -> None:
        for moe in self.moe_layers():
            moe.reset_step_counts()

    @torch.no_grad()
    def update_all_id_biases(
        self, ki: Optional[float] = None, kd: Optional[float] = None, clamp: Optional[float] = None
    ) -> None:
        for moe in self.moe_layers():
            moe.update_id_balancing_bias(ki=ki, kd=kd, clamp=clamp)

    def routing_telemetry(self) -> Dict[str, float]:
        layers = self.moe_layers()
        if not layers:
            return {
                "cv": 0.0,
                "max_vio": 0.0,
                "min_vio": 0.0,
                "dead_experts": 0.0,
                "starved_10pct": 0.0,
                "layer0_bias_span": 0.0,
                "layer0_cv": 0.0,
            }
        tels = [m.compute_telemetry() for m in layers]
        return {
            "cv": sum(t["cv"] for t in tels) / len(tels),
            "max_vio": max(t["max_vio"] for t in tels),
            "min_vio": max(t["min_vio"] for t in tels),
            "dead_experts": sum(t["dead_experts"] for t in tels) / len(tels),
            "starved_10pct": sum(t["starved_10pct"] for t in tels) / len(tels),
            "layer0_bias_span": tels[0]["bias_span"],
            "layer0_cv": tels[0]["cv"],
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        if self.cfg.is_moe:
            inactive_experts_per_layer = (self.cfg.n_experts - self.cfg.top_k) * (
                3 * self.cfg.d_model * self.cfg.d_ff_exp
            )
            inactive = self.cfg.n_layers * inactive_experts_per_layer
        else:
            inactive = 0
        active = total - inactive
        return {
            "total": total,
            "active": active,
            "total_non_emb": total - emb,
            "active_non_emb": active - emb,
            "embedding": emb,
        }

    def forward_hidden(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, t = idx.shape
        if t > self.rope_cos.size(0):
            cos, sin = _build_rope_cache(t, self.cfg.head_dim, self.cfg.rope_theta, idx.device)
            self.rope_cos = cos
            self.rope_sin = sin
        else:
            cos, sin = self.rope_cos.to(idx.device), self.rope_sin.to(idx.device)

        x = self.tok_emb(idx)
        z_loss_total = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        for blk in self.blocks:
            x, zl = blk(x, cos, sin)
            if blk.is_moe:
                z_loss_total = z_loss_total + zl
                n_moe += 1
        x = self.final_norm(x)
        if n_moe > 0:
            z_loss_total = z_loss_total / float(n_moe)
        return x, z_loss_total

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        hidden, z_loss = self.forward_hidden(idx)
        if targets is None:
            logits = F.linear(hidden, self.lm_head_weight)
            if return_dict:
                return {"logits": logits, "z_loss": z_loss}
            return logits

        ce_loss = chunked_cross_entropy(
            hidden,
            self.lm_head_weight,
            targets,
            chunk_size=self.cfg.ce_chunk_size,
            use_liger=self.cfg.use_liger_ce,
        )
        total_loss = ce_loss + self.cfg.router_z_loss_coef * z_loss
        if return_dict:
            return {
                "loss": total_loss,
                "ce_loss": ce_loss,
                "z_loss": z_loss,
            }
        return total_loss
