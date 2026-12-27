"""Key-isotropization regularizers for Gated DeltaNet (curing Silent Collapse).

Implements the exact verifier fixes from audit #9:
  1. `spherical_gram_isotropization_loss(k_unit)`:
     Exact, zero-hyperparameter Spherical Gram loss on post-L2-norm unit keys:
       L_gram = (1/d) * || (d/N) K^T K - I_d ||_F^2
     computed per head in FP32, O(N d^2) (<1% overhead, zero random slices,
     zero hypersphere variance mismatch because tr((d/N) K^T K) = d identically).
  2. `prenorm_sigreg_loss(k_pre, num_slices=128, num_knots=17)`:
     LeJEPA Epps-Pulley characteristic-function SIGReg (Balestriero & LeCun,
     arXiv:2511.08544) applied STRICTLY to pre-L2-norm keys k_pre in R^d so
     k_pre ~ N(0, I_d) => k_pre / ||k_pre||_2 ~ Uniform(S^{d-1}), eliminating
     the 1/d coordinate-variance mismatch of applying N(0, 1) SIGReg on S^{d-1}.
  3. `compute_key_isotropy_stats(k_unit)`:
     Diagnostic metrics (Gram off-diagonal Frobenius norm, mean cosine,
     mean abs cosine, key effective rank).
"""

from __future__ import annotations

from typing import Dict, Sequence, Union

import torch
import torch.nn.functional as F

KeyInput = Union[torch.Tensor, Sequence[torch.Tensor]]


def _as_head_batches(keys: torch.Tensor, layout: str = "bhtd") -> torch.Tensor:
    """Normalize key tensor into shape [H, N, d] in FP32.

    Supported shapes:
      - [N, d]       -> [1, N, d]
      - [H, N, d]    -> [H, N, d]
      - [B, H, T, d] -> [H, B*T, d] (when layout == "bhtd", default)
      - [B, T, H, d] -> [H, B*T, d] (when layout == "bthd")
    """
    if keys.ndim == 2:
        return keys.float().unsqueeze(0)
    if keys.ndim == 3:
        return keys.float()
    if keys.ndim == 4:
        if layout == "bhtd":
            B, H, T, d = keys.shape
            return keys.float().permute(1, 0, 2, 3).reshape(H, B * T, d)
        if layout == "bthd":
            B, T, H, d = keys.shape
            return keys.float().permute(2, 0, 1, 3).reshape(H, B * T, d)
        raise ValueError(f"Unsupported layout '{layout}'; expected 'bhtd' or 'bthd'.")
    raise ValueError(
        f"Expected key tensor with 2, 3, or 4 dims, got shape {tuple(keys.shape)}"
    )


def spherical_gram_isotropization_loss(
    k_unit: KeyInput,
    layout: str = "bhtd",
) -> torch.Tensor:
    """Exact Spherical Gram Isotropization loss on post-L2-norm unit keys.

    For each head h with N unit keys K_h in R^{N x d} (rows on S^{d-1}):
        G_h = (d / N) * K_h^T K_h   in R^{d x d}
        L_h = (1 / d) * || G_h - I_d ||_F^2

    Exact values:
      - Tight frame / orthonormal isotropic keys: L_h == 0.0
      - Uniform random unit keys (finite N):    E[L_h] ~= (d - 1) / N
      - Rank-1 collapsed unit keys:             L_h == d - 1

    Args:
        k_unit: Unit-norm key tensor ([B, H, T, d], [H, N, d], or [N, d]) or
            a sequence of per-layer key tensors.
        layout: 4D tensor axis convention ('bhtd' default, or 'bthd').

    Returns:
        Scalar FP32 tensor averaged over heads (and layers if a sequence is passed).
    """
    if isinstance(k_unit, (list, tuple)):
        if len(k_unit) == 0:
            raise ValueError("k_unit sequence must be non-empty")
        losses = [
            spherical_gram_isotropization_loss(k_layer, layout=layout)
            for k_layer in k_unit
        ]
        return torch.stack(losses).mean()

    K = _as_head_batches(k_unit, layout=layout)  # [H, N, d] in FP32
    _, N, d = K.shape
    if N == 0:
        return K.new_zeros(())

    # G = (d / N) * K^T K  -> [H, d, d]
    gram = torch.bmm(K.transpose(1, 2), K) * (float(d) / float(N))
    eye = torch.eye(d, dtype=torch.float32, device=K.device).unsqueeze(0)
    diff = gram - eye
    per_head_loss = diff.pow(2).sum(dim=(-2, -1)) / float(d)
    return per_head_loss.mean()


def prenorm_sigreg_loss(
    k_pre: KeyInput,
    num_slices: int = 128,
    num_knots: int = 17,
    t_max: float = 3.0,
    layout: str = "bhtd",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """LeJEPA Epps-Pulley SIGReg applied strictly to pre-L2-norm keys k_pre in R^d.

    Targets isotropic Gaussian N(0, I_d) on k_pre via random 1D unit projections
    and quadrature of the weighted L2 error between empirical and Gaussian
    characteristic functions:
        EP(a) = integral_{-t_max}^{t_max} |phi_hat_a(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt

    Because k_pre is unconstrained in R^d (pre-L2-norm), driving k_pre -> N(0, I_d)
    induces k_unit = k_pre / ||k_pre||_2 -> Uniform(S^{d-1}) with ZERO variance
    conflict against L2 normalization.

    Args:
        k_pre: Pre-L2-norm key tensor ([B, H, T, d], [H, N, d], or [N, d]) or
            a sequence of per-layer tensors.
        num_slices: Number of random unit projection directions M (default 128).
        num_knots: Number of quadrature knots K on [0, t_max] (default 17).
        t_max: Upper integration limit for frequency knots (default 3.0).
        layout: 4D tensor axis convention ('bhtd' default, or 'bthd').
        generator: Optional torch.Generator for deterministic slice sampling.

    Returns:
        Scalar FP32 tensor averaged over slices, heads, and layers.
    """
    if isinstance(k_pre, (list, tuple)):
        if len(k_pre) == 0:
            raise ValueError("k_pre sequence must be non-empty")
        losses = [
            prenorm_sigreg_loss(
                k_layer,
                num_slices=num_slices,
                num_knots=num_knots,
                t_max=t_max,
                layout=layout,
                generator=generator,
            )
            for k_layer in k_pre
        ]
        return torch.stack(losses).mean()

    Z = _as_head_batches(k_pre, layout=layout)  # [H, N, d] in FP32
    H, N, d = Z.shape
    if N == 0:
        return Z.new_zeros(())

    device = Z.device
    # Sample M random unit vectors per head: A in [H, d, M]
    # Note: torch.randn with generator requires matching device; handle cleanly
    if generator is not None and generator.device != device:
        A_raw = torch.randn(
            (H, d, num_slices), dtype=torch.float32, generator=generator
        ).to(device)
    else:
        A_raw = torch.randn(
            (H, d, num_slices),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
    A = F.normalize(A_raw, p=2, dim=1, eps=1e-8)

    # 1D projections: X = Z @ A -> [H, N, M]
    X = torch.bmm(Z, A)

    # Symmetric trapezoidal quadrature over [-t_max, t_max] using evenness in t:
    # integral_{-t_max}^{t_max} f(t) dt = 2 * integral_{0}^{t_max} f(t) dt
    knots = torch.linspace(0.0, float(t_max), steps=num_knots, dtype=torch.float32, device=device)
    dt = float(t_max) / max(num_knots - 1, 1)
    phi0 = torch.exp(-0.5 * knots.pow(2))  # Gaussian CF & Gaussian weight w(t)
    weights = phi0.clone() * (2.0 * dt)
    if num_knots > 1:
        weights[0] = weights[0] * 0.5
        weights[-1] = weights[-1] * 0.5

    # Loop over K=17 scalar knots to keep peak VRAM tiny (avoids [H, N, M, K] tensor)
    total_ep = X.new_zeros((H, num_slices))
    for k_idx in range(num_knots):
        t_val = knots[k_idx]
        w_val = weights[k_idx]
        if w_val == 0.0:
            continue
        angles = X * t_val  # [H, N, M]
        ecf_real = torch.cos(angles).mean(dim=1)  # [H, M]
        ecf_imag = torch.sin(angles).mean(dim=1)  # [H, M]
        err_sq = (ecf_real - phi0[k_idx]).pow(2) + ecf_imag.pow(2)
        total_ep = total_ep + w_val * err_sq

    return total_ep.mean()


@torch.no_grad()
def compute_key_isotropy_stats(
    k_unit: KeyInput,
    layout: str = "bhtd",
    max_cosine_samples: int = 512,
) -> Dict[str, float]:
    """Compute geometric isotropy diagnostics on post-L2-norm unit keys.

    Returns dict with:
      - gram_iso_loss: mean (1/d) ||(d/N) K^T K - I_d||_F^2
      - gram_offdiag_frob: mean (1/sqrt(d)) ||offdiag((d/N) K^T K)||_F
      - mean_cosine: exact mean pairwise dot product k_i^T k_j (i != j)
      - mean_abs_cosine: mean pairwise |k_i^T k_j| (i != j) over deterministic sample
      - key_erank: Shannon effective rank of key covariance (1/N) K^T K in [1, d]
      - key_erank_ratio: key_erank / d in [1/d, 1]
    """
    layers = list(k_unit) if isinstance(k_unit, (list, tuple)) else [k_unit]
    if len(layers) == 0:
        raise ValueError("k_unit sequence must be non-empty")

    iso_losses = []
    offdiag_frobs = []
    mean_cosines = []
    mean_abs_cosines = []
    eranks = []
    d_ref = 1

    for k_layer in layers:
        K = _as_head_batches(k_layer.detach(), layout=layout)  # [H, N, d]
        K = F.normalize(K, p=2, dim=-1, eps=1e-8)
        H, N, d = K.shape
        d_ref = d

        # Gram matrix G = (d/N) K^T K
        gram = torch.bmm(K.transpose(1, 2), K) * (float(d) / float(N))
        eye = torch.eye(d, dtype=torch.float32, device=K.device).unsqueeze(0)
        iso_loss = (gram - eye).pow(2).sum(dim=(-2, -1)).mean() / float(d)
        iso_losses.append(float(iso_loss.item()))

        # Off-diagonal Frobenius norm normalized by sqrt(d)
        off_mask = 1.0 - eye
        off_frob = ((gram * off_mask).pow(2).sum(dim=(-2, -1)).sqrt().mean()) / (d ** 0.5)
        offdiag_frobs.append(float(off_frob.item()))

        # Exact mean pairwise cosine across all N tokens: (||sum k_i||^2 - N) / (N(N-1))
        if N > 1:
            sum_k = K.sum(dim=1)  # [H, d]
            mc = (sum_k.pow(2).sum(dim=-1) - float(N)) / float(N * (N - 1))
            mean_cosines.append(float(mc.mean().item()))

            # Deterministic uniform stride subsample for mean |cos|
            n_sub = min(N, max_cosine_samples)
            idx = torch.linspace(0, N - 1, steps=n_sub, device=K.device).long()
            K_sub = K[:, idx, :]  # [H, n_sub, d]
            sim = torch.bmm(K_sub, K_sub.transpose(1, 2)).abs()  # [H, n_sub, n_sub]
            sub_eye = torch.eye(n_sub, dtype=torch.float32, device=K.device).unsqueeze(0)
            mac = (sim * (1.0 - sub_eye)).sum(dim=(-2, -1)) / float(n_sub * (n_sub - 1))
            mean_abs_cosines.append(float(mac.mean().item()))
        else:
            mean_cosines.append(0.0)
            mean_abs_cosines.append(0.0)

        # Effective rank of key covariance Sigma = (1/N) K^T K = gram / d
        cov = gram / float(d)
        # eigvalsh on symmetric PSD covariance is faster & more stable than full SVD
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)  # [H, d]
        probs = eigvals / (eigvals.sum(dim=-1, keepdim=True) + 1e-12)
        entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)
        erank = torch.exp(entropy).mean()
        eranks.append(float(erank.item()))

    mean_erank = sum(eranks) / len(eranks)
    return {
        "gram_iso_loss": sum(iso_losses) / len(iso_losses),
        "gram_offdiag_frob": sum(offdiag_frobs) / len(offdiag_frobs),
        "mean_cosine": sum(mean_cosines) / len(mean_cosines),
        "mean_abs_cosine": sum(mean_abs_cosines) / len(mean_abs_cosines),
        "key_erank": mean_erank,
        "key_erank_ratio": mean_erank / float(d_ref),
    }
