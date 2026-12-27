"""Experiment 2: Pre-Norm Key Isotropization for Gated DeltaNet (1x A100-40GB Colab).

Tests curing Silent Collapse (Leger et al., arXiv:2612.29065, Dec 2026) in stock
FLA Gated DeltaNet via zero-inference-overhead training-time key isotropization:
  - D0: Vanilla Gated DeltaNet (stock FLA chunk_gated_delta_rule)
  - D1: Spherical Gram Isotropization on post-L2-norm unit keys k_unit
  - D2: LeJEPA Pre-Norm SIGReg (Epps-Pulley ECF) strictly on pre-L2-norm keys k_pre
"""

from .diagnostics import compute_memory_erank, zero_state_ablation
from .iso_losses import (
    compute_key_isotropy_stats,
    prenorm_sigreg_loss,
    spherical_gram_isotropization_loss,
)
from .model import (
    DeltaNetConfig,
    DeltaNetOutput,
    GatedDeltaNetLM,
    chunk_gated_delta_rule_ref,
    recurrent_gated_delta_rule_ref,
)
from .mqar import evaluate_mqar, generate_mqar_batch

__all__ = [
    "DeltaNetConfig",
    "DeltaNetOutput",
    "GatedDeltaNetLM",
    "chunk_gated_delta_rule_ref",
    "recurrent_gated_delta_rule_ref",
    "spherical_gram_isotropization_loss",
    "prenorm_sigreg_loss",
    "compute_key_isotropy_stats",
    "generate_mqar_batch",
    "evaluate_mqar",
    "compute_memory_erank",
    "zero_state_ablation",
]
