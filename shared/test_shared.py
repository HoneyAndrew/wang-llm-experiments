"""Standalone unit tests for experiments/shared/ harness.

Runs both pure-Python checks (always) and full NumPy/PyTorch checks (when installed).
Can be executed directly (`python3 experiments/shared/test_shared.py`) or via pytest.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# Allow standalone execution from any working directory
_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

from shared.checkpoint import DriveSyncManager
from shared.data import (
    TokenShardLoader,
    create_synthetic_shards,
    stage_fineweb_edu,
)
from shared.losses import chunked_cross_entropy, nats_to_bpb
from shared.verify import (
    _regularized_incomplete_beta,
    _student_t_critical,
    _student_t_two_sided_p,
    eval_bpb,
    paired_comparison,
    seed_everything,
)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


class TestPurePythonHarness(unittest.TestCase):
    """Tests that run even in bare Python 3 without torch/numpy."""

    def test_nats_to_bpb(self) -> None:
        self.assertAlmostEqual(nats_to_bpb(math.log(2.0) * 4.0, 4.0), 1.0, places=12)
        self.assertAlmostEqual(nats_to_bpb(2.5, 3.8), 2.5 / (math.log(2.0) * 3.8), places=12)
        with self.assertRaises(ValueError):
            nats_to_bpb(1.0, 0.0)
        with self.assertRaises(ValueError):
            nats_to_bpb(1.0, -2.0)

    def test_exact_student_t_closed_forms(self) -> None:
        # df = 1 (Cauchy): P(|T| >= t) = 1 - (2/pi)*atan(t)
        exact_t1 = 1.0 / math.tan(math.pi * 0.025)
        for t_val in [0.5, 1.0, 2.5, exact_t1]:
            expected = 1.0 - (2.0 / math.pi) * math.atan(t_val)
            self.assertAlmostEqual(_student_t_two_sided_p(t_val, 1), expected, places=12)
        self.assertAlmostEqual(_student_t_critical(1, 0.05), exact_t1, places=12)

        # df = 2: P(|T| >= t) = 1 - t / sqrt(t^2 + 2)
        exact_t2 = math.sqrt(2.0 * (0.95**2) / (1.0 - 0.95**2))
        for t_val in [0.5, math.sqrt(2.0), exact_t2]:
            expected = 1.0 - t_val / math.sqrt(t_val * t_val + 2.0)
            self.assertAlmostEqual(_student_t_two_sided_p(t_val, 2), expected, places=12)
        self.assertAlmostEqual(_student_t_critical(2, 0.05), exact_t2, places=12)

        # df = 4: I_x(2, 1/2) = 1 - sqrt(1 - x) * (1 + x/2)
        t_val = 2.7764451051977987
        x = 4.0 / (4.0 + t_val * t_val)
        expected = 1.0 - math.sqrt(1.0 - x) * (1.0 + 0.5 * x)
        self.assertAlmostEqual(_student_t_two_sided_p(t_val, 4), expected, places=12)
        self.assertAlmostEqual(_student_t_two_sided_p(t_val, 4), 0.05, places=11)
        self.assertAlmostEqual(_student_t_critical(4, 0.05), 2.7764451051977987, places=10)

        # Symmetry check on regularized incomplete beta
        self.assertAlmostEqual(
            _regularized_incomplete_beta(2.5, 3.5, 0.3)
            + _regularized_incomplete_beta(3.5, 2.5, 0.7),
            1.0,
            places=12,
        )

    def test_paired_comparison_exact_math(self) -> None:
        base = [1.20, 1.22, 1.19, 1.25, 1.21]
        cand = [1.15, 1.18, 1.14, 1.19, 1.17]
        res = paired_comparison(base, cand, lower_is_better=True)

        self.assertEqual(res["n"], 5)
        self.assertEqual(res["wins"], 5)
        self.assertAlmostEqual(res["mean_baseline"], 1.214, places=12)
        self.assertAlmostEqual(res["mean_candidate"], 1.166, places=12)
        self.assertAlmostEqual(res["mean_delta"], -0.048, places=12)
        expected_std = math.sqrt(70e-6)
        self.assertAlmostEqual(res["std_diff"], expected_std, places=12)

        # Analytical p-value for df=4, t = -0.048 / sqrt(14e-6)
        t_stat = -0.048 / math.sqrt(14e-6)
        x = 4.0 / (4.0 + t_stat * t_stat)
        expected_p = 1.0 - math.sqrt(1.0 - x) * (1.0 + 0.5 * x)
        self.assertAlmostEqual(res["p_value"], expected_p, places=12)
        self.assertAlmostEqual(res["p_value_one_sided"], 0.5 * expected_p, places=12)

        t_crit = 2.7764451051977987
        hw = t_crit * math.sqrt(14e-6)
        self.assertAlmostEqual(res["ci95"][0], -0.048 - hw, places=10)
        self.assertAlmostEqual(res["ci95"][1], -0.048 + hw, places=10)
        self.assertLess(res["ci95"][1], 0.0)

        # Optional cross-check against scipy if installed
        try:
            from scipy import stats  # type: ignore

            scipy_res = stats.ttest_rel(cand, base)
            self.assertAlmostEqual(res["p_value"], float(scipy_res.pvalue), places=10)
        except ImportError:
            pass

    def test_paired_comparison_edge_cases(self) -> None:
        # Higher is better
        res = paired_comparison([0.70, 0.72, 0.71], [0.80, 0.71, 0.85], lower_is_better=False)
        self.assertEqual(res["wins"], 2)
        self.assertGreater(res["mean_delta"], 0.0)

        # Zero variance non-zero improvement
        res_const = paired_comparison([1.0, 1.0, 1.0], [0.9, 0.9, 0.9], lower_is_better=True)
        self.assertEqual(res_const["std_diff"], 0.0)
        self.assertEqual(res_const["p_value"], 0.0)
        self.assertEqual(res_const["p_value_one_sided"], 0.0)
        self.assertEqual(res_const["wins"], 3)

        # Zero variance identical values
        res_zero = paired_comparison([1.0, 1.0], [1.0, 1.0], lower_is_better=True)
        self.assertEqual(res_zero["p_value"], 1.0)
        self.assertEqual(res_zero["wins"], 0)

        # Single sample
        res_one = paired_comparison([1.2], [1.1], lower_is_better=True)
        self.assertEqual(res_one["n"], 1)
        self.assertEqual(res_one["wins"], 1)
        self.assertEqual(res_one["p_value"], 1.0)

        with self.assertRaises(ValueError):
            paired_comparison([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            paired_comparison([], [])

    def test_drive_sync_jsonl_and_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local"
            drive = Path(tmp) / "drive"

            # No-op when drive_dir is None
            mgr_noop = DriveSyncManager(local_dir=local, drive_dir=None, sync_interval_sec=0)
            mgr_noop.log_metric({"step": 1, "loss": 2.34})
            self.assertFalse(mgr_noop.sync_to_drive(force=True))
            self.assertEqual(len(mgr_noop.read_metrics()), 1)

            # Sync interval gating + forced atomic copy
            mgr = DriveSyncManager(local_dir=local, drive_dir=drive, sync_interval_sec=3600)
            mgr.log_metric({"step": 2, "loss": 2.10})
            self.assertFalse(mgr.sync_to_drive(force=False))
            self.assertFalse((drive / "metrics.jsonl").exists())

            self.assertTrue(mgr.sync_to_drive(force=True))
            self.assertTrue((drive / "metrics.jsonl").is_file())
            lines = (drive / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["step"], 2)
            # Ensure no temporary files left behind
            leftovers = [p for p in drive.rglob("*") if ".tmp." in p.name]
            self.assertEqual(leftovers, [])


@unittest.skipIf(np is None, "NumPy not installed")
class TestNumpyDataHarness(unittest.TestCase):
    """Tests requiring NumPy (synthetic shards + offline FineWeb-Edu staging logic)."""

    def test_create_synthetic_shards_determinism_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "s1"
            d2 = Path(tmp) / "s2"
            d3 = Path(tmp) / "s3"

            m1 = create_synthetic_shards(
                d1, train_tokens=4096, val_tokens=1024, vocab_size=512, bytes_per_token=3.75, seed=42
            )
            m2 = create_synthetic_shards(
                d2, train_tokens=4096, val_tokens=1024, vocab_size=512, bytes_per_token=3.75, seed=42
            )
            m3 = create_synthetic_shards(
                d3, train_tokens=4096, val_tokens=1024, vocab_size=512, bytes_per_token=3.75, seed=99
            )

            for key in [
                "vocab_size",
                "train_tokens",
                "val_tokens",
                "bytes_per_token",
                "tokenizer_name",
                "val_sha256",
                "train_sha256",
            ]:
                self.assertIn(key, m1)

            self.assertEqual(m1["train_sha256"], m2["train_sha256"])
            self.assertEqual(m1["val_sha256"], m2["val_sha256"])
            self.assertNotEqual(m1["train_sha256"], m3["train_sha256"])
            self.assertEqual((d1 / "train.bin").stat().st_size, 4096 * 2)
            self.assertEqual((d1 / "val.bin").stat().st_size, 1024 * 2)

            arr = np.memmap(d1 / "train.bin", dtype=np.uint16, mode="r")
            self.assertEqual(len(arr), 4096)
            self.assertLess(int(arr.max()), 512)

    def test_stage_fineweb_edu_zero_overlap_bpb_and_drive_cache(self) -> None:
        """Offline test verifying zero leakage (even with duplicate docs), exact BPB, and Drive cache."""

        class _FakeByteTokenizer:
            vocab_size = 257
            eos_token_id = 256
            model_max_length = 1024

            def __len__(self) -> int:
                return self.vocab_size

            def __call__(self, texts, **kwargs):
                return {"input_ids": [list(t.encode("utf-8")) for t in texts]}

            def decode(self, ids, skip_special_tokens=True):
                raw = bytes(i for i in ids if i < 256)
                return raw.decode("utf-8", errors="ignore")

        # Build a stream containing deliberate duplicate documents
        base_docs = [f"Document number {i}: FineWeb-Edu scientific paragraph payload." for i in range(400)]
        stream_docs = base_docs + base_docs[:100]  # duplicates injected later in stream

        with tempfile.TemporaryDirectory() as tmp:
            local1 = Path(tmp) / "local1"
            local2 = Path(tmp) / "local2"
            drive_cache = Path(tmp) / "drive_cache"

            with mock.patch(
                "shared.data._load_32k_tokenizer",
                return_value=(_FakeByteTokenizer(), "fake-32k", 257),
            ) as mock_tok, mock.patch(
                "shared.data._iter_fineweb_docs",
                side_effect=lambda: iter(stream_docs),
            ) as mock_iter:
                meta1 = stage_fineweb_edu(
                    data_dir=local1,
                    train_tokens=2000,
                    val_tokens=500,
                    tokenizer_name="fake-32k",
                    seed=1337,
                    drive_cache_dir=drive_cache,
                )
                self.assertEqual(mock_tok.call_count, 1)
                self.assertEqual(mock_iter.call_count, 1)
                self.assertTrue(meta1["zero_overlap_verified"])
                self.assertEqual(meta1["vocab_size"], 257)
                # Each UTF-8 byte is 1 token plus 1 EOS per ~60-byte doc -> bytes_per_token slightly < 1.0
                self.assertGreater(meta1["bytes_per_token"], 0.90)
                self.assertLessEqual(meta1["bytes_per_token"], 1.0)
                self.assertTrue((drive_cache / "train.bin").is_file())
                self.assertTrue((drive_cache / "val.bin").is_file())

                # Second call into a fresh local_dir must hit drive_cache WITHOUT re-tokenizing
                meta2 = stage_fineweb_edu(
                    data_dir=local2,
                    train_tokens=2000,
                    val_tokens=500,
                    tokenizer_name="fake-32k",
                    seed=1337,
                    drive_cache_dir=drive_cache,
                )
                self.assertEqual(mock_tok.call_count, 1)
                self.assertEqual(mock_iter.call_count, 1)
                self.assertEqual(meta1["train_sha256"], meta2["train_sha256"])
                self.assertEqual(meta1["val_sha256"], meta2["val_sha256"])
                self.assertEqual(meta2["train_path"], str(local2 / "train.bin"))

            # Verify strict vocab_size <= 32768 enforcement (works even without transformers installed)
            class _OversizedTok:
                vocab_size = 50257

                def __len__(self) -> int:
                    return 50257

            fake_transformers = types.ModuleType("transformers")

            class _FakeAutoTokenizer:
                @staticmethod
                def from_pretrained(name, use_fast=True):
                    if name == "gated/mistral-32k":
                        raise OSError("401 Gated repo")
                    if name == "gpt2":
                        return _OversizedTok()
                    return _FakeByteTokenizer()

            fake_transformers.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
                with self.assertRaises(ValueError):
                    stage_fineweb_edu(
                        data_dir=Path(tmp) / "oversized",
                        train_tokens=100,
                        val_tokens=50,
                        tokenizer_name="gpt2",
                    )

                # Verify gated primary tokenizer falls back cleanly to <=32k tokenizer
                with mock.patch(
                    "shared.data._iter_fineweb_docs",
                    side_effect=lambda: iter(stream_docs),
                ):
                    fb_meta = stage_fineweb_edu(
                        data_dir=Path(tmp) / "fallback_local",
                        train_tokens=1200,
                        val_tokens=300,
                        tokenizer_name="gated/mistral-32k",
                        seed=1337,
                    )
                    self.assertEqual(fb_meta["requested_tokenizer_name"], "gated/mistral-32k")
                    self.assertNotEqual(fb_meta["tokenizer_name"], "gated/mistral-32k")
                    self.assertLessEqual(fb_meta["vocab_size"], 32768)


@unittest.skipIf(torch is None or np is None, "PyTorch or NumPy not installed")
class TestTorchHarness(unittest.TestCase):
    """Full CPU PyTorch tests for loader, chunked CE, checkpoints, and eval_bpb."""

    def test_token_shard_loader_determinism_and_set_step_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = create_synthetic_shards(
                tmp, train_tokens=4100, val_tokens=1028, vocab_size=1024, seed=1337
            )
            bin_path = meta["train_path"]
            loader_a = TokenShardLoader(bin_path, batch_size=4, seq_len=32, seed=1337, device="cpu")
            loader_b = TokenShardLoader(bin_path, batch_size=4, seq_len=32, seed=1337, device="cpu")
            loader_diff = TokenShardLoader(bin_path, batch_size=4, seq_len=32, seed=2026, device="cpu")

            expected_len = ((4100 - 1) // 32) // 4
            self.assertEqual(len(loader_a), expected_len)

            # Check shapes, dtypes, next-token shift, and common-seed parity across epoch boundary
            total_steps = expected_len + 5
            batches_a = []
            for s in range(total_steps):
                xa, ya = loader_a.next_batch()
                xb, yb = loader_b.next_batch()
                self.assertEqual(tuple(xa.shape), (4, 32))
                self.assertEqual(tuple(ya.shape), (4, 32))
                self.assertEqual(xa.dtype, torch.int64)
                self.assertEqual(ya.dtype, torch.int64)
                self.assertTrue(torch.equal(ya[:, :-1], xa[:, 1:]))
                self.assertTrue(torch.equal(xa, xb))
                self.assertTrue(torch.equal(ya, yb))
                batches_a.append((xa, ya))

            # Different seed must yield different sequence order
            xd, _ = loader_diff.next_batch()
            self.assertFalse(torch.equal(xd, batches_a[0][0]))

            # Checkpoint resume via set_step (including right across an epoch wrap)
            resume_step = expected_len - 2
            loader_resume = TokenShardLoader(bin_path, batch_size=4, seq_len=32, seed=1337, device="cpu")
            loader_resume.set_step(resume_step)
            for offset in range(6):
                xr, yr = loader_resume.next_batch()
                xe, ye = batches_a[resume_step + offset]
                self.assertTrue(torch.equal(xr, xe))
                self.assertTrue(torch.equal(yr, ye))

    def test_chunked_cross_entropy_forward_and_backward_parity(self) -> None:
        seed_everything(77)
        B, T, D, V = 3, 19, 32, 257  # Deliberately non-divisible by chunk_size=16
        hidden = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
        weight = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
        targets = torch.randint(0, V, (B, T), dtype=torch.long)
        # Inject ignored tokens, including an entire ignored chunk
        targets[0, :16] = -100
        targets[1, 5] = -100
        targets[2, -1] = -100

        # Reference full-logits FP32 F.cross_entropy
        h_ref = hidden.detach().clone().requires_grad_(True)
        w_ref = weight.detach().clone().requires_grad_(True)
        logits_ref = F.linear(h_ref, w_ref).float()
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
        loss_ref.backward()

        # Chunked implementation
        h_chk = hidden.detach().clone().requires_grad_(True)
        w_chk = weight.detach().clone().requires_grad_(True)
        loss_chk = chunked_cross_entropy(
            h_chk, w_chk, targets, chunk_size=16, ignore_index=-100, use_liger=False
        )
        loss_chk.backward()

        self.assertLess(abs(float(loss_chk.item()) - float(loss_ref.item())), 1e-5)
        self.assertLess(float((h_chk.grad - h_ref.grad).abs().max().item()), 1e-4)
        self.assertLess(float((w_chk.grad - w_ref.grad).abs().max().item()), 1e-4)

        # Verify 2D input and no_grad inference path
        with torch.no_grad():
            loss_ng = chunked_cross_entropy(
                h_ref.reshape(-1, D),
                w_ref,
                targets.reshape(-1),
                chunk_size=11,
                ignore_index=-100,
                use_liger=False,
            )
            self.assertLess(abs(float(loss_ng.item()) - float(loss_ref.item())), 1e-5)

        # Verify BF16 inputs + FP32 weight mixed precision path works without error
        h_bf16 = hidden.detach().to(torch.bfloat16).requires_grad_(True)
        w_fp32 = weight.detach().clone().requires_grad_(True)
        loss_bf16 = chunked_cross_entropy(
            h_bf16, w_fp32, targets, chunk_size=16, ignore_index=-100, use_liger=False
        )
        loss_bf16.backward()
        self.assertEqual(loss_bf16.dtype, torch.float32)
        self.assertEqual(h_bf16.grad.dtype, torch.bfloat16)
        self.assertEqual(w_fp32.grad.dtype, torch.float32)
        self.assertLess(abs(float(loss_bf16.item()) - float(loss_ref.item())), 5e-2)

    def test_drive_sync_manager_torch_atomic_save_load_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local"
            drive = Path(tmp) / "drive"
            mgr = DriveSyncManager(local_dir=local, drive_dir=drive, sync_interval_sec=600)

            self.assertIsNone(mgr.load_checkpoint("latest.pt"))

            state = {
                "step": 42,
                "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
                "meta": {"lr": 1e-3},
            }
            saved_path = mgr.save_checkpoint(state, name="latest.pt")
            self.assertTrue(saved_path.is_file())
            self.assertEqual([p for p in local.rglob("*") if ".tmp." in p.name], [])

            mgr.log_metric({"step": 42, "loss": torch.tensor(1.5)})
            self.assertTrue(mgr.sync_to_drive(force=True))
            self.assertTrue((drive / "latest.pt").is_file())
            self.assertTrue((drive / "metrics.jsonl").is_file())

            # Simulate Colab local SSD wipe and transparent Drive recovery
            saved_path.unlink()
            (local / "metrics.jsonl").unlink()
            self.assertFalse(saved_path.exists())

            loaded = mgr.load_checkpoint("latest.pt", map_location="cpu")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["step"], 42)
            self.assertTrue(torch.equal(loaded["weight"], state["weight"]))
            self.assertTrue((local / "metrics.jsonl").is_file())

    def test_eval_bpb_preserves_model_train_mode_and_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = create_synthetic_shards(
                tmp, train_tokens=2048, val_tokens=1024, vocab_size=64, bytes_per_token=3.5, seed=7
            )
            val_loader = TokenShardLoader(meta["val_path"], batch_size=2, seq_len=16, seed=7, device="cpu")
            val_loader.set_step(3)

            class _TinyLM(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.emb = nn.Embedding(64, 16)
                    self.drop = nn.Dropout(p=0.5)
                    self.frozen_sub = nn.Dropout(p=0.5)
                    self.head = nn.Linear(16, 64, bias=False)

                def forward_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    h = self.drop(self.emb(x))
                    return chunked_cross_entropy(h, self.head.weight, y, chunk_size=8, use_liger=False)

            seed_everything(123)
            model = _TinyLM()
            model.train(True)
            model.frozen_sub.eval()  # Keep one submodule explicitly in eval mode

            # Eval via closure (with dropout present — deterministic only if switched to eval!)
            res1 = eval_bpb(
                lambda x, y: model.forward_loss(x, y),
                val_loader,
                bytes_per_token=meta["bytes_per_token"],
                max_batches=4,
            )
            self.assertTrue(model.training)
            self.assertTrue(model.drop.training)
            self.assertFalse(model.frozen_sub.training)
            self.assertEqual(val_loader.step, 3)

            # Second eval via bound method must produce exact same deterministic BPB
            res2 = eval_bpb(
                model.forward_loss,
                val_loader,
                bytes_per_token=meta["bytes_per_token"],
                max_batches=4,
            )
            self.assertEqual(res1["batches"], 4)
            self.assertAlmostEqual(res1["nats"], res2["nats"], places=12)
            self.assertAlmostEqual(res1["bpb"], res2["bpb"], places=12)
            self.assertAlmostEqual(
                res1["bpb"], nats_to_bpb(res1["nats"], meta["bytes_per_token"]), places=12
            )
            self.assertTrue(model.training)
            self.assertFalse(model.frozen_sub.training)


if __name__ == "__main__":
    unittest.main(verbosity=2)
