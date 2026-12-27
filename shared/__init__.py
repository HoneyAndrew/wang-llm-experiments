"""Shared experiment harness for 1x A100-40GB Google Colab experiments.

Provides:
- FineWeb-Edu 32k BPE shard staging & deterministic memmap loading (`data.py`)
- Memory-safe chunked / Liger fused linear cross-entropy & BPB conversion (`losses.py`)
- Atomic checkpointing, JSONL logging, and Google Drive sync (`checkpoint.py`)
- Deterministic seeding, paired statistical testing, and BPB evaluation (`verify.py`)
"""

from .checkpoint import DriveSyncManager
from .data import TokenShardLoader, create_synthetic_shards, stage_fineweb_edu
from .losses import chunked_cross_entropy, nats_to_bpb
from .verify import eval_bpb, paired_comparison, seed_everything

__all__ = [
    "stage_fineweb_edu",
    "create_synthetic_shards",
    "TokenShardLoader",
    "chunked_cross_entropy",
    "nats_to_bpb",
    "DriveSyncManager",
    "seed_everything",
    "paired_comparison",
    "eval_bpb",
]
