"""Deterministic seeding, exact paired statistical tests, and non-mutating BPB eval."""

from __future__ import annotations

import functools
import math
import os
import random
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .losses import nats_to_bpb

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) RNGs deterministically."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)

    if np is not None:
        np.random.seed(seed_int & 0xFFFFFFFF)

    if torch is not None:
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_int)
            torch.cuda.manual_seed_all(seed_int)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Exact pure-Python Student-t CDF & quantile via regularized incomplete beta
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) for 0 <= x <= 1, a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0

    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def _student_t_two_sided_p(abs_t: float, df: int) -> float:
    """Exact two-sided p-value P(|T_df| >= abs_t) for Student's t distribution."""
    if df <= 0:
        return 1.0
    if not math.isfinite(abs_t):
        return 0.0
    if abs_t <= 0.0:
        return 1.0
    # Normal limit guard for very large df to avoid numerical underflow in x
    if df > 10**7:
        return math.erfc(abs_t / math.sqrt(2.0))
    x = df / (df + abs_t * abs_t)
    return _regularized_incomplete_beta(0.5 * df, 0.5, x)


def _student_t_critical(df: int, alpha: float = 0.05) -> float:
    """Exact two-sided critical value t_{1 - alpha/2, df} via bisection."""
    if df <= 0:
        return 0.0
    lo = 0.0
    hi = 2.0
    while _student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_comparison(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    lower_is_better: bool = True,
) -> Dict[str, Any]:
    """Run an exact paired Student's t-test comparing candidate against baseline.

    ``mean_delta = mean(candidate - baseline)`` so negative values represent an
    improvement when ``lower_is_better=True`` (e.g., BPB or loss) and positive
    values represent an improvement when ``lower_is_better=False`` (e.g., accuracy).
    Does not require SciPy.
    """
    base = [float(v) for v in baseline_vals]
    cand = [float(v) for v in candidate_vals]

    if len(base) != len(cand):
        raise ValueError(
            f"baseline_vals ({len(base)}) and candidate_vals ({len(cand)}) must have equal length"
        )
    n = len(base)
    if n == 0:
        raise ValueError("baseline_vals and candidate_vals must be non-empty")

    diffs = [c - b for b, c in zip(base, cand)]
    mean_baseline = sum(base) / n
    mean_candidate = sum(cand) / n
    mean_delta = sum(diffs) / n

    if lower_is_better:
        wins = sum(1 for d in diffs if d < 0.0)
    else:
        wins = sum(1 for d in diffs if d > 0.0)

    if n < 2:
        std_diff = 0.0
        t_stat = 0.0
        p_value = 1.0
        p_value_one_sided = 1.0
        ci95: Tuple[float, float] = (mean_delta, mean_delta)
    else:
        df = n - 1
        var_diff = sum((d - mean_delta) ** 2 for d in diffs) / df
        std_diff = math.sqrt(max(0.0, var_diff))
        se = std_diff / math.sqrt(n)

        if se == 0.0:
            if mean_delta == 0.0:
                t_stat = 0.0
                p_value = 1.0
                p_value_one_sided = 1.0
            else:
                t_stat = math.copysign(math.inf, mean_delta)
                p_value = 0.0
                improved = (mean_delta < 0.0) if lower_is_better else (mean_delta > 0.0)
                p_value_one_sided = 0.0 if improved else 1.0
            ci95 = (mean_delta, mean_delta)
        else:
            t_stat = mean_delta / se
            p_value = _student_t_two_sided_p(abs(t_stat), df)
            # Directional one-sided p-value testing candidate beats baseline
            t_imp = -t_stat if lower_is_better else t_stat
            if t_imp >= 0.0:
                p_value_one_sided = 0.5 * p_value
            else:
                p_value_one_sided = 1.0 - 0.5 * p_value
            t_crit = _student_t_critical(df, alpha=0.05)
            half_width = t_crit * se
            ci95 = (mean_delta - half_width, mean_delta + half_width)

    return {
        "mean_baseline": mean_baseline,
        "mean_candidate": mean_candidate,
        "mean_delta": mean_delta,
        "std_diff": std_diff,
        "ci95": ci95,
        "p_value": p_value,
        "p_value_one_sided": p_value_one_sided,
        "t_stat": t_stat,
        "wins": wins,
        "n": n,
        "lower_is_better": bool(lower_is_better),
    }


def _discover_torch_modules(fn: Any) -> List[Any]:
    """Find any torch.nn.Module referenced by a callable (module, bound method, partial, closure)."""
    if torch is None:
        return []
    nn_module = torch.nn.Module
    found: List[Any] = []
    visited_objs: set[int] = set()

    def _visit(obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 3:
            return
        oid = id(obj)
        if oid in visited_objs:
            return
        visited_objs.add(oid)

        if isinstance(obj, nn_module):
            found.append(obj)
            return

        bound_self = getattr(obj, "__self__", None)
        if bound_self is not None:
            _visit(bound_self, depth + 1)

        if isinstance(obj, functools.partial):
            _visit(obj.func, depth + 1)
            for arg in obj.args:
                _visit(arg, depth + 1)
            if obj.keywords:
                for val in obj.keywords.values():
                    _visit(val, depth + 1)

        wrapped = getattr(obj, "__wrapped__", None)
        if wrapped is not None:
            _visit(wrapped, depth + 1)

        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    _visit(cell.cell_contents, depth + 1)
                except ValueError:
                    pass

    _visit(fn)
    return found


def _extract_scalar_loss(out: Any) -> float:
    if isinstance(out, dict):
        if "loss" in out:
            out = out["loss"]
        else:
            raise ValueError(f"Expected 'loss' key in dict output, got {list(out.keys())}")
    elif isinstance(out, (tuple, list)):
        if not out:
            raise ValueError("forward_loss_fn returned an empty sequence")
        out = out[0]

    if torch is not None and isinstance(out, torch.Tensor):
        return float(out.detach().float().item())
    return float(out)


def eval_bpb(
    forward_loss_fn: Callable[[Any, Any], Any],
    val_loader: Any,
    bytes_per_token: float,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Deterministic validation BPB evaluation without permanently mutating model train mode.

    Args:
        forward_loss_fn: Callable ``(x, y) -> scalar_loss_in_nats`` (may be an
            ``nn.Module``, bound method, ``functools.partial``, or closure over a model).
        val_loader: ``TokenShardLoader`` or iterable yielding ``(x, y)`` batches.
        bytes_per_token: Exact validation UTF-8 bytes per token from ``meta.json``.
        max_batches: Optional cap on number of validation batches to evaluate.

    Returns:
        Dict with ``{"nats": float, "bpb": float, "batches": int}``.
    """
    if bytes_per_token <= 0.0 or not math.isfinite(bytes_per_token):
        raise ValueError(
            f"bytes_per_token must be finite and positive, got {bytes_per_token}"
        )
    if max_batches is not None and int(max_batches) <= 0:
        raise ValueError(f"max_batches must be positive when set, got {max_batches}")

    # Save exact per-submodule training states BEFORE switching discovered modules to eval()
    discovered_roots = _discover_torch_modules(forward_loss_fn)
    saved_states: List[Tuple[Any, bool]] = []
    seen_mods: set[int] = set()
    for root in discovered_roots:
        for mod in root.modules():
            mid = id(mod)
            if mid not in seen_mods:
                seen_mods.add(mid)
                saved_states.append((mod, bool(mod.training)))
    for root in discovered_roots:
        root.eval()

    has_step_api = hasattr(val_loader, "set_step") and hasattr(val_loader, "next_batch")
    prev_step: Optional[int] = getattr(val_loader, "step", None) if has_step_api else None

    total_nats = 0.0
    batches = 0

    try:
        if has_step_api:
            val_loader.set_step(0)
            total_target = len(val_loader)
            if max_batches is not None:
                total_target = min(total_target, int(max_batches))
            if total_target <= 0:
                raise ValueError("val_loader has 0 batches to evaluate")

            ctx = torch.no_grad() if torch is not None else _nullcontext()
            with ctx:
                for _ in range(total_target):
                    x, y = val_loader.next_batch()
                    loss_val = _extract_scalar_loss(forward_loss_fn(x, y))
                    total_nats += loss_val
                    batches += 1
        else:
            ctx = torch.no_grad() if torch is not None else _nullcontext()
            with ctx:
                for x, y in val_loader:
                    loss_val = _extract_scalar_loss(forward_loss_fn(x, y))
                    total_nats += loss_val
                    batches += 1
                    if max_batches is not None and batches >= int(max_batches):
                        break
            if batches == 0:
                raise ValueError("val_loader yielded 0 batches to evaluate")
    finally:
        if has_step_api and prev_step is not None:
            val_loader.set_step(prev_step)
        for mod, was_training in saved_states:
            mod.train(was_training)

    mean_nats = total_nats / float(batches)
    return {
        "nats": mean_nats,
        "bpb": nats_to_bpb(mean_nats, bytes_per_token),
        "batches": batches,
    }


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False
