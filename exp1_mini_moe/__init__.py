"""Experiment 1: Mini-MoE Optimization & 2-Stage Scaling Ladder (1x A100-40GB)."""

from .model import MoEConfig, MiniMoETransformer, get_preset_config
from .optim import (
    polar_express_5,
    energy_cal_factor,
    compute_compass_factors,
    apply_mssp_init,
    build_exp1_optimizer,
    HybridMoEMuonOptimizer,
)
from .ema_recal import (
    RoleDecoupledEMA,
    recalibrate_ema_bias,
    evaluate_ema_with_recalibration,
)

__all__ = [
    "MoEConfig",
    "MiniMoETransformer",
    "get_preset_config",
    "polar_express_5",
    "energy_cal_factor",
    "compute_compass_factors",
    "apply_mssp_init",
    "build_exp1_optimizer",
    "HybridMoEMuonOptimizer",
    "RoleDecoupledEMA",
    "recalibrate_ema_bias",
    "evaluate_ema_with_recalibration",
]
