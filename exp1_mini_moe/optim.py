"""Muon-family optimizers for Mini-MoE:
- Batched 3D torch.bmm Polar Express-5 orthogonalization (arXiv:2505.16932)
- EnergyCal post-NS energy calibration (arXiv:2610.37062)
- MSSP initialization & LR scaling helper (arXiv:2605.14200)
- ExpertMuon-Compass alignment-guided step sizes (arXiv:2610.04140)
- AG-StepWD (strict freeze at n=0 + delta_tau = clip(r^0.5, 0, 2) step & WD)
- Bug-fixed AG-Muon v2 & AG-NorMuon v2 (strict freeze at n=0; FIXED beta with
  floored load-normalized fresh gradient G/max(r, r_min) when n>0 so fresh signal
  is NOT cancelled by 1 - beta^r; plus delta_tau = clip(r^0.5, 0, 2) step & WD)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .model import MiniMoETransformer, MoEConfig, SparseMoELayer

# Exact Polar Express-5 minimax coefficients (Amsel et al., arXiv:2505.16932)
# with 1.01 BF16 safety scaling on iterations 1..4 and asymptotic step 5.
_RAW_POLAR_EXPRESS_COEFFS: List[Tuple[float, float, float]] = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
POLAR_EXPRESS_5_COEFFS: List[Tuple[float, float, float]] = [
    (a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) for (a, b, c) in _RAW_POLAR_EXPRESS_COEFFS
]


_COMPILED_PE_CACHE: Dict[Tuple[int, Tuple[int, ...]], Any] = {}


@torch.no_grad()
def _polar_express_core(X: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Core batched 3D `[B, m, n]` Polar Express routine (m <= n or transposed internally)."""
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1).contiguous()

    # Normalize each matrix slice independently by Frobenius norm * 1.01
    norms = X.float().norm(dim=(-2, -1), keepdim=True).to(X.dtype)
    nonzero = (norms > 0).to(X.dtype)
    X = (X / (norms * 1.01 + eps)) * nonzero

    coeffs = POLAR_EXPRESS_5_COEFFS[:steps]
    if steps > len(POLAR_EXPRESS_5_COEFFS):
        coeffs = coeffs + [(1.875, -1.25, 0.375)] * (steps - len(POLAR_EXPRESS_5_COEFFS))

    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(-2, -1))          # [B, m, m] where m <= n
        A2 = torch.bmm(A, A)                            # [B, m, m]
        B = b * A + c * A2
        X = a * X + torch.bmm(B, X)                     # [B, m, n]

    if transposed:
        X = X.transpose(-2, -1).contiguous()
    return X.float()


@torch.no_grad()
def polar_express_5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compile_op: bool = False,
) -> torch.Tensor:
    """Compute 5-step Polar Express approximate polar factor for a 2D matrix `[m, n]`
    or a 3D batch of expert matrices `[E, m, n]` using batched `torch.bmm` (zero loop over E).

    Uses BF16 on CUDA for A100 Tensor Cores and FP32 on CPU for numerical precision.
    When `compile_op=True` on CUDA, fuses the 5 NS iterations with `torch.compile`
    (with clean fallback to eager on CPU or if compilation fails).
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"polar_express_5 expects 2D or 3D tensor, got shape {tuple(G.shape)}")

    squeeze_batch = G.ndim == 2
    X = G.unsqueeze(0) if squeeze_batch else G

    work_dtype = torch.bfloat16 if X.is_cuda else torch.float32
    X = X.to(work_dtype)

    out: Optional[torch.Tensor] = None
    if compile_op and X.is_cuda and hasattr(torch, "compile"):
        try:
            cache_key = (steps, tuple(X.shape))
            fn = _COMPILED_PE_CACHE.get(cache_key)
            if fn is None:
                def _step_fn(inp: torch.Tensor) -> torch.Tensor:
                    return _polar_express_core(inp, steps=steps, eps=eps)
                fn = torch.compile(_step_fn, mode="default")
                _COMPILED_PE_CACHE[cache_key] = fn
            out = fn(X)
        except Exception:
            out = None

    if out is None:
        out = _polar_express_core(X, steps=steps, eps=eps)

    return out.squeeze(0) if squeeze_batch else out


@torch.no_grad()
def energy_cal_factor(
    D: torch.Tensor,
    gamma: float = 0.5,
    min_scale: float = 0.1,
) -> torch.Tensor:
    """EnergyCal (Fujitake, arXiv:2610.37062):
    Computes normalized squared Frobenius norm rho = ||D||_F^2 / min(m, n)
    for post-NS direction D of shape `[E, m, n]` (or `[m, n]`).
    Returns attenuation factor q in [min_scale, 1.0] (0 when D is identically 0).
    """
    squeeze = D.ndim == 2
    Df = D.float().unsqueeze(0) if squeeze else D.float()
    d_min = float(min(Df.size(-2), Df.size(-1)))
    frob_sq = (Df * Df).sum(dim=(-2, -1))  # [E]
    rho = frob_sq / max(1.0, d_min)

    # Attenuate both under-orthogonalized low-energy spikes (rho < 1) and numerical overshoot (rho > 1)
    q_low = rho.clamp(min=0.0, max=1.0).pow(gamma)
    q_high = (1.0 / rho.clamp_min(1.0)).pow(gamma)
    q = (q_low * q_high).clamp(min=min_scale, max=1.0)
    q = torch.where(frob_sq > 0.0, q, torch.zeros_like(q))
    return q.squeeze(0) if squeeze else q


@torch.no_grad()
def compute_compass_factors(
    O: torch.Tensor,
    G: torch.Tensor,
    lr_ratio: float = 1.0,
    eps_cos: float = 1e-8,
    eps_score: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """ExpertMuon-Compass (arXiv:2610.04140) alignment-guided step multipliers
    for a family of expert matrices `O, G` of shape `[E, m, n]`.

    Returns `(c_e, alpha_e)` each of shape `[E]`:
    - `c_e`: Family Factor comparing matrix Frobenius cosine `<O_e, G_e>_F / (||O_e|| ||G_e|| + eps)`
      against family peers, capped at 1 and mean-normalized over active experts.
    - `alpha_e`: Scalar Radius in `[0, 1]` aggregating row-wise cosine alignment modulated by `lr_ratio`.
    - Strictly zeroes BOTH `c_e` and `alpha_e` whenever `||G_e||_F == 0` (idle expert).
    """
    Of = O.float()
    Gf = G.float()
    assert Of.ndim == 3 and Of.shape == Gf.shape

    o_norm = Of.norm(dim=(-2, -1))  # [E]
    g_norm = Gf.norm(dim=(-2, -1))  # [E]
    active = (g_norm > 0.0) & (o_norm > 0.0)
    active_count = active.float().sum().clamp_min(1.0)

    # 1. Family Factor c_e — completely branchless (zero CUDA .item() host sync!)
    inner = (Of * Gf).sum(dim=(-2, -1))
    cos_mat = inner / (o_norm * g_norm + eps_cos)
    a_e = torch.where(active, cos_mat.clamp_min(0.0) + eps_score, torch.zeros_like(cos_mat))

    # Normalize across ACTIVE experts only so idle zeros never inflate active LR
    # (a_e is exact 0 where ~active, so sum / active_count == a_e[active].mean()!).
    a_bar = (a_e.sum() / active_count).clamp_min(1e-12)
    u_e = a_e / a_bar
    v_e = torch.where(active, u_e.clamp_max(1.0), torch.zeros_like(u_e))
    v_bar = (v_e.sum() / active_count).clamp_min(1e-12)
    c_e = torch.where(active, v_e / v_bar, torch.zeros_like(v_e))

    # 2. Row-level Scalar Radius alpha_e in [0, 1]
    o_row_norm = Of.norm(dim=-1)  # [E, m]
    g_row_norm = Gf.norm(dim=-1)  # [E, m]
    row_active = (g_row_norm > 0.0) & (o_row_norm > 0.0)
    row_inner = (Of * Gf).sum(dim=-1)
    cos_row = row_inner / (o_row_norm * g_row_norm + eps_cos)
    b_er = torch.where(row_active, cos_row.clamp_min(0.0) + eps_score, torch.zeros_like(cos_row))

    b_bar = b_er.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    q_er = (b_er / b_bar).clamp_max(1.0)
    h_er = 1.0 + float(lr_ratio) * (q_er - 1.0)

    num = (h_er.pow(2) * o_row_norm.pow(2)).sum(dim=-1)
    den = o_norm.pow(2).clamp_min(1e-12)
    alpha_e = torch.sqrt((num / den).clamp(min=0.0, max=1.0))
    alpha_e = torch.where(active, alpha_e, torch.zeros_like(alpha_e))
    return c_e, alpha_e


def mssp_lr_multipliers(cfg: MoEConfig) -> Dict[str, float]:
    """MSSP (Vankadara et al., arXiv:2605.14200) scale-stable LR multipliers
    relative to Scale A reference (`base_d=512, base_L=8`).
    For Muon 2D matrices, spectral aspect scaling `sqrt(m/n)` is applied per tensor
    directly in the step update, while depth scaling adjusts residual branches.
    """
    width_ratio = float(cfg.mssp_base_d) / float(cfg.d_model)
    depth_ratio = math.sqrt(float(cfg.mssp_base_layers) / float(max(1, cfg.n_layers)))
    return {
        "muon_dense": depth_ratio,
        "muon_shared": depth_ratio,
        "muon_expert": depth_ratio,
        "muon_router": depth_ratio,
        "adam_emb": 1.0,
        "adam_norm": 1.0,
        "adam_router": width_ratio,
    }


def apply_mssp_init(model: MiniMoETransformer) -> MiniMoETransformer:
    """Re-apply MSSP-scaled initialization cleanly."""
    model._init_weights()
    return model


class HybridMoEMuonOptimizer(torch.optim.Optimizer):
    """Unified optimizer for Experiment 1 supporting:
    - `b0` / `b2plus`: Per-expert batched Polar Express-5 Muon + EnergyCal + AdamW on emb/norms
    - `b2_compass`: `b2plus` + ExpertMuon-Compass (arXiv:2610.04140)
    - `ag_stepwd`: `b2plus` + strict freeze at n=0 + delta_tau = clip(r^0.5, 0, 2) step & WD
    - `ag_muon_v2`: `b2plus` + strict freeze at n=0 + FIXED-beta load-normalized fresh momentum
                    `M = beta*M + (1-beta)*(G/max(r, r_min))` + delta_tau = clip(r^0.5, 0, 2) step & WD
    - `ag_normuon_v2`: `ag_muon_v2` + NorMuon row-wise second-moment normalization (strictly frozen at n=0)
    - `adamw`: Pure AdamW baseline (`b1`)
    """

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        variant: str = "b2plus",
        lr_muon: float = 0.02,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.1,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        ns_steps: int = 5,
        use_energy_cal: bool = True,
        energy_cal_gamma: float = 0.5,
        r_min: float = 0.15,
        r_max: float = 2.0,
        ag_power: float = 0.5,
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
        compass_eps_score: float = 1e-6,
        compile_polar_express: bool = False,
    ):
        defaults = dict(
            lr=lr_muon,
            weight_decay=weight_decay,
        )
        super().__init__(param_groups, defaults)
        self.variant = variant
        self.lr_muon_max = lr_muon
        self.lr_adam_max = lr_adam
        self.momentum = momentum
        self.nesterov = nesterov
        self.adam_betas = adam_betas
        self.adam_eps = adam_eps
        self.ns_steps = ns_steps
        self.use_energy_cal = use_energy_cal
        self.energy_cal_gamma = energy_cal_gamma
        self.r_min = r_min
        self.r_max = r_max
        self.ag_power = ag_power
        self.use_normuon = use_normuon or (variant == "ag_normuon_v2")
        self.normuon_beta2 = normuon_beta2
        self.compass_eps_score = compass_eps_score
        self.compile_polar_express = compile_polar_express
        self.lr_ratio = 1.0  # updated by scheduler: eta_t / eta_max

    def set_lr_scale(self, scale: float) -> None:
        self.lr_ratio = float(scale)
        for group in self.param_groups:
            group["lr"] = group["base_lr"] * float(scale)

    @staticmethod
    def _rms_shape_scale(m: int, n: int) -> float:
        # Moonlight consistent update RMS scaling (arXiv:2502.16982)
        return 0.2 * math.sqrt(float(max(m, n)))

    @torch.no_grad()
    def _adamw_step(self, p: torch.Tensor, g: torch.Tensor, lr: float, wd: float) -> None:
        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

        state["step"] += 1
        b1, b2 = self.adam_betas
        gf = g.float()
        m = state["exp_avg"]
        v = state["exp_avg_sq"]

        m.mul_(b1).add_(gf, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)

        bc1 = 1.0 - (b1 ** state["step"])
        bc2 = 1.0 - (b2 ** state["step"])
        step_size = lr / bc1
        denom = (v.sqrt() / math.sqrt(bc2)).add_(self.adam_eps)

        pf = p.float()
        if wd > 0.0:
            pf.mul_(1.0 - lr * wd)
        pf.addcdiv_(m, denom, value=-step_size)
        p.copy_(pf.to(p.dtype))

    @torch.no_grad()
    def _muon_2d_step(self, p: torch.Tensor, g: torch.Tensor, lr: float, wd: float) -> None:
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            if self.use_normuon:
                state["row_v"] = torch.zeros((p.size(0), 1), device=p.device, dtype=torch.float32)

        buf = state["momentum_buffer"]
        gf = g.float()
        beta = self.momentum
        buf.mul_(beta).add_(gf, alpha=1.0 - beta)
        upd_in = buf.mul(beta).add(gf, alpha=1.0 - beta) if self.nesterov else buf

        O = polar_express_5(upd_in, steps=self.ns_steps, compile_op=self.compile_polar_express)

        if self.use_normuon:
            row_v = state["row_v"]
            row_energy = O.pow(2).mean(dim=-1, keepdim=True)
            row_v.mul_(self.normuon_beta2).add_(row_energy, alpha=1.0 - self.normuon_beta2)
            orig_norm = O.norm().clamp_min(1e-12)
            O = O / (row_v.sqrt() + 1e-8)
            O = O * (orig_norm / O.norm().clamp_min(1e-12))

        scale = self._rms_shape_scale(p.size(0), p.size(1))
        pf = p.float()
        if wd > 0.0:
            pf.mul_(1.0 - lr * wd)
        pf.add_(O, alpha=-lr * scale)
        p.copy_(pf.to(p.dtype))

    @torch.no_grad()
    def _muon_expert_3d_step(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        lr: float,
        wd: float,
        moe_layer: Optional[SparseMoELayer],
    ) -> None:
        """Batched 3D `[E, m, n]` Muon step implementing:
        - `b2plus`: Polar Express-5 + EnergyCal
        - `b2_compass`: Polar Express-5 + EnergyCal + ExpertMuon-Compass (zeroes idle experts)
        - `ag_stepwd`: Strict freeze at n=0 + delta_tau = clip(r^0.5, 0, 2) step & WD
        - `ag_muon_v2`: Strict freeze at n=0 + FIXED-beta load-normalized fresh momentum
                        `M = beta*M + (1-beta)*(G/max(r, r_min))` + delta_tau step & WD
        - `ag_normuon_v2`: `ag_muon_v2` + NorMuon row-wise second moment (strictly frozen at n=0)
        """
        E, m_dim, n_dim = p.shape
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            if self.use_normuon:
                state["row_v"] = torch.zeros((E, m_dim, 1), device=p.device, dtype=torch.float32)

        buf = state["momentum_buffer"]  # [E, m, n] FP32
        gf = g.float()
        beta = self.momentum
        shape_scale = self._rms_shape_scale(m_dim, n_dim)

        # Obtain per-expert token counts n_{e,t} (zero FLOPs from forward telemetry)
        if moe_layer is not None:
            counts = moe_layer.get_active_expert_counts().to(device=p.device, dtype=torch.float32)
        else:
            # Fallback if called standalone without layer reference: detect active experts from grad norm
            counts = (gf.norm(dim=(-2, -1)) > 0.0).float()

        mean_count = counts.mean().clamp_min(1e-8)
        r_e = counts / mean_count  # [E], mean(r_e) = 1 when any token routed
        active_mask = counts > 0.0  # [E] bool
        active_3d = active_mask.view(E, 1, 1)

        is_ag = self.variant in ("ag_stepwd", "ag_muon_v2", "ag_normuon_v2")
        is_ag_v2 = self.variant in ("ag_muon_v2", "ag_normuon_v2")

        # 1. Momentum update
        if is_ag:
            if is_ag_v2:
                # Bug-fixed AG-Muon v2: FIXED beta when n_{e,t} > 0, with floored load-normalized gradient
                # G_tilde = G / max(r, r_min) so fresh signal is NOT cancelled by (1 - beta^r)!
                denom_r = r_e.clamp_min(self.r_min).view(E, 1, 1)
                g_eff = torch.where(active_3d, gf / denom_r, torch.zeros_like(gf))
            else:
                # AG-StepWD: standard gradient when active
                g_eff = gf

            new_buf = buf * beta + g_eff * (1.0 - beta)
            # STRICT FREEZE of momentum buffer M_{e,t} when n_{e,t} == 0!
            buf.copy_(torch.where(active_3d, new_buf, buf))
            upd_in = (buf * beta + g_eff * (1.0 - beta)) if self.nesterov else buf
            upd_in = torch.where(active_3d, upd_in, torch.zeros_like(upd_in))
        else:
            buf.mul_(beta).add_(gf, alpha=1.0 - beta)
            upd_in = buf * beta + gf * (1.0 - beta) if self.nesterov else buf

        # 2. Batched 3D Polar Express-5 orthogonalization across all E experts
        O = polar_express_5(upd_in, steps=self.ns_steps, compile_op=self.compile_polar_express)  # [E, m, n]

        # 3. Optional NorMuon row-wise second-moment normalization (strictly frozen at n=0 for AG)
        if self.use_normuon:
            row_v = state["row_v"]  # [E, m, 1]
            row_energy = O.pow(2).mean(dim=-1, keepdim=True)
            new_row_v = row_v * self.normuon_beta2 + row_energy * (1.0 - self.normuon_beta2)
            if is_ag:
                row_v.copy_(torch.where(active_3d, new_row_v, row_v))
            else:
                row_v.copy_(new_row_v)

            orig_norm = O.norm(dim=(-2, -1), keepdim=True)
            O_scaled = O / (row_v.sqrt() + 1e-8)
            new_norm = O_scaled.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            O = torch.where(orig_norm > 0.0, O_scaled * (orig_norm / new_norm), torch.zeros_like(O))

        # 4. EnergyCal attenuation q_e (arXiv:2610.37062)
        if self.use_energy_cal:
            q_ec = energy_cal_factor(O, gamma=self.energy_cal_gamma)  # [E]
        else:
            q_ec = torch.ones((E,), device=p.device, dtype=torch.float32)

        # 5. Variant-specific per-expert step & weight-decay multipliers
        if self.variant == "b2_compass":
            c_e, alpha_e = compute_compass_factors(
                O, gf, lr_ratio=self.lr_ratio, eps_score=self.compass_eps_score
            )
            step_mult = c_e * alpha_e * q_ec  # exact 0.0 when ||G_e||_F == 0!
            wd_mult = torch.ones((E,), device=p.device, dtype=torch.float32)
        elif is_ag:
            # Event-time step & WD gate: delta_tau = clip(r^0.5, 0, r_max), strictly 0 at n=0
            delta_tau = torch.where(
                active_mask,
                r_e.clamp_min(0.0).pow(self.ag_power).clamp(max=self.r_max),
                torch.zeros_like(r_e),
            )
            step_mult = delta_tau * q_ec
            wd_mult = delta_tau
        else:
            step_mult = q_ec
            wd_mult = torch.ones((E,), device=p.device, dtype=torch.float32)

        pf = p.float()
        if wd > 0.0:
            pf.mul_(1.0 - (lr * wd) * wd_mult.view(E, 1, 1))
        pf.add_(O * (-lr * shape_scale * step_mult.view(E, 1, 1)))
        # Extra exact safety for AG: zero-token expert weights are bit-identical
        if is_ag:
            pf = torch.where(active_3d, pf, p.float())
        p.copy_(pf.to(p.dtype))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            kind = group["kind"]
            moe_layers: Optional[List[Optional[SparseMoELayer]]] = group.get("moe_layers")

            for i, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                g = p.grad
                if kind == "adamw" or self.variant == "adamw":
                    self._adamw_step(p, g, lr, wd)
                elif kind == "muon_expert_3d":
                    layer_ref = moe_layers[i] if moe_layers is not None else None
                    self._muon_expert_3d_step(p, g, lr, wd, layer_ref)
                elif kind == "muon_2d":
                    self._muon_2d_step(p, g, lr, wd)
                else:
                    raise ValueError(f"Unknown param group kind: {kind}")
        return loss


def build_exp1_optimizer(
    model: MiniMoETransformer,
    variant: str = "b2plus",
    lr_muon: float = 0.02,
    lr_adam: float = 3e-4,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    router_opt: str = "adamw",
    use_energy_cal: bool = True,
    r_min: float = 0.15,
    r_max: float = 2.0,
    ag_power: float = 0.5,
    use_normuon: bool = False,
    compile_polar_express: bool = False,
) -> HybridMoEMuonOptimizer:
    """Build parameter groups with MSSP (arXiv:2605.14200) LR multipliers and exact
    MoE layer references for zero-FLOP token-count lookup.
    """
    mults = mssp_lr_multipliers(model.cfg)

    emb_params: List[torch.nn.Parameter] = []
    norm_params: List[torch.nn.Parameter] = []
    dense_2d_params: List[torch.nn.Parameter] = []
    router_params: List[torch.nn.Parameter] = []
    expert_3d_params: List[torch.nn.Parameter] = []
    expert_3d_layers: List[SparseMoELayer] = []

    seen = set()

    def _add(lst, p):
        if id(p) not in seen and p.requires_grad:
            seen.add(id(p))
            lst.append(p)

    _add(emb_params, model.tok_emb.weight)
    if model.lm_head is not None:
        _add(emb_params, model.lm_head.weight)

    for blk in model.blocks:
        _add(norm_params, blk.attn_norm.weight)
        _add(norm_params, blk.ffn_norm.weight)
        _add(norm_params, blk.attn.q_norm.weight)
        _add(norm_params, blk.attn.k_norm.weight)
        for p in (blk.attn.wq.weight, blk.attn.wk.weight, blk.attn.wv.weight, blk.attn.wo.weight):
            _add(dense_2d_params, p)
        if blk.is_moe:
            moe = blk.moe
            _add(router_params, moe.router.weight)
            if moe.shared_expert is not None:
                for p in (
                    moe.shared_expert.w_gate.weight,
                    moe.shared_expert.w_up.weight,
                    moe.shared_expert.w_down.weight,
                ):
                    _add(dense_2d_params, p)
            for p in (moe.w_gate, moe.w_up, moe.w_down):
                if id(p) not in seen and p.requires_grad:
                    seen.add(id(p))
                    expert_3d_params.append(p)
                    expert_3d_layers.append(moe)
        else:
            for p in (blk.ffn.w_gate.weight, blk.ffn.w_up.weight, blk.ffn.w_down.weight):
                _add(dense_2d_params, p)

    _add(norm_params, model.final_norm.weight)

    groups: List[Dict[str, Any]] = []
    if emb_params:
        groups.append(
            dict(
                name="embeddings",
                kind="adamw",
                params=emb_params,
                base_lr=lr_adam * mults["adam_emb"],
                lr=lr_adam * mults["adam_emb"],
                weight_decay=0.0,
            )
        )
    if norm_params:
        groups.append(
            dict(
                name="norms",
                kind="adamw",
                params=norm_params,
                base_lr=lr_adam * mults["adam_norm"],
                lr=lr_adam * mults["adam_norm"],
                weight_decay=0.0,
            )
        )
    if dense_2d_params:
        is_adam_only = variant == "adamw"
        base = (lr_adam if is_adam_only else lr_muon) * mults["muon_dense"]
        groups.append(
            dict(
                name="dense_2d",
                kind="adamw" if is_adam_only else "muon_2d",
                params=dense_2d_params,
                base_lr=base,
                lr=base,
                weight_decay=weight_decay,
            )
        )
    if router_params:
        use_adam_router = (variant == "adamw") or (router_opt == "adamw")
        base = (lr_adam * mults["adam_router"]) if use_adam_router else (lr_muon * mults["muon_router"])
        groups.append(
            dict(
                name="router",
                kind="adamw" if use_adam_router else "muon_2d",
                params=router_params,
                base_lr=base,
                lr=base,
                weight_decay=0.0 if use_adam_router else weight_decay * 0.5,
            )
        )
    if expert_3d_params:
        is_adam_only = variant == "adamw"
        base = (lr_adam if is_adam_only else lr_muon) * mults["muon_expert"]
        groups.append(
            dict(
                name="experts_3d",
                kind="adamw" if is_adam_only else "muon_expert_3d",
                params=expert_3d_params,
                moe_layers=expert_3d_layers,
                base_lr=base,
                lr=base,
                weight_decay=weight_decay,
            )
        )

    return HybridMoEMuonOptimizer(
        groups,
        variant=variant,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        momentum=momentum,
        weight_decay=weight_decay,
        use_energy_cal=use_energy_cal,
        r_min=r_min,
        r_max=r_max,
        ag_power=ag_power,
        use_normuon=use_normuon,
        compile_polar_express=compile_polar_express,
    )
