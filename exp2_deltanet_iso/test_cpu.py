"""Comprehensive CPU unit tests for Experiment 2 (Gated DeltaNet Key Isotropization).

Verifies:
  1. scale_62m parameter count (~60-65M) & 32k-vocab embedding share (<32%).
  2. spherical_gram_isotropization_loss: ~0 on orthonormal/isotropic unit keys,
     strictly high (d-1) on rank-1 collapsed unit keys, and decreases under GD.
  3. prenorm_sigreg_loss: small on N(0, I_d), high on collapsed keys, does NOT
     suffer the 1/d hypersphere variance mismatch (proving the #9 fix!), and
     return_keys=False incurs zero inference key-hook overhead.
  4. Exact pure-PyTorch chunked WY vs recurrent Gated DeltaNet equivalence
     (< 1e-4 forward outputs, final state, and backward gradients) including
     non-divisible sequence lengths and zero_interchunk_state mode.
  5. Diagnostics: compute_memory_erank (rank-1 vs identity & model state) and
     zero_state_ablation on synthetic shards.
  6. End-to-end 3-step tiny CPU training (D0/D1/D2) + MQAR eval + DriveSync
     checkpoint save & deterministic resume.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

EXP_ROOT = str(Path(__file__).resolve().parent.parent)
if EXP_ROOT not in sys.path:
    sys.path.insert(0, EXP_ROOT)

from shared.checkpoint import DriveSyncManager
from shared.data import TokenShardLoader, create_synthetic_shards
from shared.verify import seed_everything

from exp2_deltanet_iso.diagnostics import (
    compute_memory_erank,
    effective_rank_from_matrices,
    zero_state_ablation,
)
from exp2_deltanet_iso.iso_losses import (
    compute_key_isotropy_stats,
    prenorm_sigreg_loss,
    spherical_gram_isotropization_loss,
)
from exp2_deltanet_iso.model import (
    DeltaNetConfig,
    GatedDeltaNetLM,
    chunk_gated_delta_rule_ref,
    recurrent_gated_delta_rule_ref,
)
from exp2_deltanet_iso.mqar import evaluate_mqar, generate_mqar_batch
from exp2_deltanet_iso.train import run_single_experiment


def test_scale_62m_param_counts() -> None:
    cfg = DeltaNetConfig.scale_62m(use_fla=False)
    assert cfg.vocab_size == 32768
    model = GatedDeltaNetLM(cfg)
    counts = model.count_parameters()
    total_m = counts["total"] / 1e6
    emb_pct = counts["embedding_share"] * 100.0
    print(
        f"[test_scale_62m_param_counts] total={counts['total']:,} ({total_m:.2f}M), "
        f"emb={counts['embedding']:,} ({emb_pct:.2f}%), non_emb={counts['non_embedding']:,}"
    )
    assert 60_000_000 <= counts["total"] <= 65_000_000, f"Unexpected total params: {counts['total']}"
    assert counts["embedding_share"] < 0.32, f"Embedding share >= 32%: {emb_pct:.2f}%"


def test_spherical_gram_loss() -> None:
    seed_everything(42)
    d = 16
    # 1. Exact orthonormal tight frame: N = 4*d keys cycling over I_d columns -> loss == 0
    eye = torch.eye(d)
    k_ortho = eye.repeat(4, 1)  # [64, 16] unit vectors
    loss_ortho = spherical_gram_isotropization_loss(k_ortho)
    assert loss_ortho.item() < 1e-5, f"Expected ~0 on orthonormal keys, got {loss_ortho.item()}"

    # 2. Rank-1 collapsed unit keys -> exact theoretical value (d - 1) = 15.0
    u = F.normalize(torch.randn(1, d), dim=-1)
    k_collapsed = u.repeat(128, 1)
    loss_coll = spherical_gram_isotropization_loss(k_collapsed)
    assert abs(loss_coll.item() - float(d - 1)) < 1e-4, (
        f"Expected {d - 1} on rank-1 keys, got {loss_coll.item()}"
    )

    # 3. 4D [B, H, T, d] optimization test: gradients un-collapse narrow-cone keys
    k_raw = (u.view(1, 1, 1, d) + 0.05 * torch.randn(2, 4, 32, d)).detach().requires_grad_(True)
    opt = torch.optim.Adam([k_raw], lr=0.1)
    init_loss = spherical_gram_isotropization_loss(F.normalize(k_raw, dim=-1)).item()
    for _ in range(40):
        opt.zero_grad()
        loss = spherical_gram_isotropization_loss(F.normalize(k_raw, dim=-1))
        loss.backward()
        opt.step()
    final_loss = spherical_gram_isotropization_loss(F.normalize(k_raw, dim=-1)).item()
    stats = compute_key_isotropy_stats(F.normalize(k_raw.detach(), dim=-1))
    print(
        f"[test_spherical_gram_loss] ortho={loss_ortho.item():.2e}, "
        f"collapsed={loss_coll.item():.2f}, gd: {init_loss:.3f} -> {final_loss:.4f}, "
        f"key_erank={stats['key_erank']:.2f}/{d}"
    )
    assert final_loss < 0.1 * init_loss
    assert stats["key_erank"] > 0.8 * d


def test_prenorm_sigreg_loss() -> None:
    seed_everything(123)
    d = 32
    N = 2048
    gen = torch.Generator().manual_seed(7)

    # 1. Isotropic N(0, I_d) pre-norm keys -> very small SIGReg loss
    k_gauss = torch.randn(2, 4, N // 2, d)
    loss_gauss = prenorm_sigreg_loss(k_gauss, num_slices=128, num_knots=17, generator=gen)

    # 2. Rank-1 collapsed pre-norm keys -> strictly high SIGReg loss
    u = torch.randn(1, 1, 1, d)
    k_coll = u.expand(2, 4, N // 2, d) + 0.02 * torch.randn(2, 4, N // 2, d)
    loss_coll = prenorm_sigreg_loss(k_coll, num_slices=128, num_knots=17, generator=gen)

    # 3. Verify the #9 hypersphere fix: post-L2-norm unit keys have variance 1/d << 1,
    #    so SIGReg on unit keys has a HUGE spurious floor even when perfectly uniform on S^{d-1}!
    k_unit_uniform = F.normalize(k_gauss, dim=-1)
    loss_unit_bug = prenorm_sigreg_loss(k_unit_uniform, num_slices=128, num_knots=17, generator=gen)

    # 4. Gradient flow on k_pre drives k_pre -> N(0, I_d) AND improves isotropy of normalized k_unit
    k_opt_param = (u.expand(1, 2, 256, d) + 0.1 * torch.randn(1, 2, 256, d)).detach().requires_grad_(True)
    opt = torch.optim.Adam([k_opt_param], lr=0.1)
    init_sig = prenorm_sigreg_loss(k_opt_param, num_slices=64).item()
    init_gram = spherical_gram_isotropization_loss(F.normalize(k_opt_param.detach(), dim=-1)).item()
    for _ in range(50):
        opt.zero_grad()
        loss = prenorm_sigreg_loss(k_opt_param, num_slices=64)
        loss.backward()
        opt.step()
    final_sig = prenorm_sigreg_loss(k_opt_param, num_slices=64).item()
    final_gram = spherical_gram_isotropization_loss(F.normalize(k_opt_param.detach(), dim=-1)).item()

    print(
        f"[test_prenorm_sigreg_loss] gauss={loss_gauss.item():.4f}, "
        f"collapsed={loss_coll.item():.4f}, unit_norm_floor={loss_unit_bug.item():.4f}, "
        f"gd_sig: {init_sig:.3f}->{final_sig:.4f}, induced_unit_gram: {init_gram:.2f}->{final_gram:.2f}"
    )
    assert loss_gauss.item() < 0.05, f"Expected tiny loss on N(0,I), got {loss_gauss.item()}"
    assert loss_coll.item() > 10.0 * loss_gauss.item()
    assert loss_unit_bug.item() > 10.0 * loss_gauss.item(), (
        "Expected post-L2-norm unit keys to exhibit strong 1/d variance floor under N(0,1) SIGReg"
    )
    assert final_sig < 0.25 * init_sig
    assert final_gram < 0.35 * init_gram


def test_chunked_vs_recurrent_equivalence() -> None:
    seed_everything(99)
    B, H, K, V = 2, 3, 16, 16
    for T, C in ((64, 16), (50, 16), (32, 32)):
        q = F.normalize(torch.randn(B, T, H, K), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, T, H, K), dim=-1).requires_grad_(True)
        v = torch.randn(B, T, H, V, requires_grad=True)
        g = (-F.softplus(torch.randn(B, T, H) - 2.0)).detach().requires_grad_(True)
        beta = torch.sigmoid(torch.randn(B, T, H)).detach().requires_grad_(True)
        init_s = torch.randn(B, H, K, V) * 0.2

        o_rec, s_rec = recurrent_gated_delta_rule_ref(
            q, k, v, g, beta, initial_state=init_s, output_final_state=True
        )
        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        g2 = g.detach().clone().requires_grad_(True)
        b2 = beta.detach().clone().requires_grad_(True)

        o_chk, s_chk = chunk_gated_delta_rule_ref(
            q2, k2, v2, g2, b2, initial_state=init_s, output_final_state=True, chunk_size=C
        )

        out_diff = (o_rec - o_chk).abs().max().item()
        state_diff = (s_rec - s_chk).abs().max().item()
        assert out_diff < 1e-4, f"Forward output mismatch (T={T}, C={C}): {out_diff}"
        assert state_diff < 1e-4, f"Final state mismatch (T={T}, C={C}): {state_diff}"

        # Backward gradient parity check
        grad_out = torch.randn_like(o_rec)
        (o_rec * grad_out).sum().backward()
        (o_chk * grad_out).sum().backward()
        for name, g_a, g_b in (
            ("dq", q.grad, q2.grad),
            ("dk", k.grad, k2.grad),
            ("dv", v.grad, v2.grad),
            ("dg", g.grad, g2.grad),
            ("dbeta", beta.grad, b2.grad),
        ):
            g_diff = (g_a - g_b).abs().max().item()
            assert g_diff < 1e-4, f"Backward {name} mismatch (T={T}, C={C}): {g_diff}"

        # Verify zero_interchunk_state=True matches resetting state at every chunk boundary
        o_zero, _ = chunk_gated_delta_rule_ref(
            q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(),
            chunk_size=C, zero_interchunk_state=True,
        )
        chunks_manual = []
        for start in range(0, T, C):
            end = min(start + C, T)
            oc, _ = recurrent_gated_delta_rule_ref(
                q.detach()[:, start:end],
                k.detach()[:, start:end],
                v.detach()[:, start:end],
                g.detach()[:, start:end],
                beta.detach()[:, start:end],
                initial_state=None,
                output_final_state=False,
            )
            chunks_manual.append(oc)
        o_zero_ref = torch.cat(chunks_manual, dim=1)
        zero_diff = (o_zero - o_zero_ref).abs().max().item()
        assert zero_diff < 1e-4, f"zero_interchunk_state mismatch: {zero_diff}"

    print("[test_chunked_vs_recurrent_equivalence] PASS (fwd + state + bwd + zero_state < 1e-4)")


def test_diagnostics_and_zero_inference_overhead() -> None:
    seed_everything(55)
    # 1. Synthetic erank verification on identity vs rank-1 matrices
    d = 16
    eye = torch.eye(d).unsqueeze(0)
    u = torch.randn(d, 1)
    rank1 = (u @ u.T).unsqueeze(0)
    assert abs(effective_rank_from_matrices(eye).item() - float(d)) < 1e-4
    assert abs(effective_rank_from_matrices(rank1).item() - 1.0) < 1e-4

    # 2. Model forward hooks: return_keys=False returns None (zero overhead)
    cfg = DeltaNetConfig.tiny_cpu()
    model = GatedDeltaNetLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 64))
    out_inf = model(x, return_keys=False, return_final_states=False)
    assert out_inf.k_pre_list is None and out_inf.k_unit_list is None and out_inf.final_states is None

    out_trn = model(x, return_keys=True, return_final_states=False)
    assert out_trn.k_pre_list is not None and len(out_trn.k_pre_list) == cfg.n_layers
    assert out_trn.k_pre_list[0].shape == (2, cfg.n_heads, 64, cfg.head_dim)
    assert out_trn.k_unit_list[0].shape == (2, cfg.n_heads, 64, cfg.head_dim)
    unit_norms = out_trn.k_unit_list[0].float().norm(dim=-1)
    assert (unit_norms - 1.0).abs().max().item() < 1e-4

    # 3. Memory erank & zero-state ablation on synthetic shards
    erank = compute_memory_erank(model, x)
    assert 1.0 <= erank["mean_erank"] <= float(cfg.head_dim)
    assert len(erank["per_layer_erank"]) == cfg.n_layers

    with tempfile.TemporaryDirectory() as tmp:
        meta = create_synthetic_shards(
            tmp, train_tokens=40_000, val_tokens=12_000, vocab_size=cfg.vocab_size, seed=1337
        )
        val_loader = TokenShardLoader(
            str(Path(tmp) / "val.bin"), batch_size=2, seq_len=64, seed=1337, device="cpu"
        )
        model.train()
        zsa = zero_state_ablation(
            model, val_loader, bytes_per_token=meta["bytes_per_token"], chunk_size=32, max_batches=4
        )
        assert model.training, "zero_state_ablation mutated model.training state!"
        assert math.isfinite(zsa["bpb_normal"]) and math.isfinite(zsa["bpb_zero_m"])
        assert abs(zsa["delta_bpb_zero_m"] - (zsa["bpb_zero_m"] - zsa["bpb_normal"])) < 1e-6

    print(
        f"[test_diagnostics_and_zero_inference_overhead] PASS "
        f"(erank={erank['mean_erank']:.2f}/{cfg.head_dim}, dBPB_zeroM={zsa['delta_bpb_zero_m']:+.4f})"
    )


def test_end_to_end_train_mqar_and_resume() -> None:
    seed_everything(1337)
    cfg = DeltaNetConfig.tiny_cpu()

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = str(Path(tmp) / "data")
        drive_dir = str(Path(tmp) / "drive")
        create_synthetic_shards(
            data_dir,
            train_tokens=50_000,
            val_tokens=16_000,
            vocab_size=cfg.vocab_size,
            seed=1337,
        )

        # 1. Train 3 steps for ALL 3 variants (D0, D1, D2)
        for variant, lam in (
            ("d0_vanilla", 0.0),
            ("d1_spherical_gram", 0.05),
            ("d2_prenorm_sigreg", 0.05),
        ):
            out_dir = str(Path(tmp) / variant)
            res = run_single_experiment(
                preset="tiny_cpu",
                variant=variant,
                iso_weight=lam,
                total_tokens=2048,
                batch_size=2,
                grad_accum=2,
                seq_len=64,
                lr=1e-3,
                seed=1337,
                data_dir=data_dir,
                out_dir=out_dir,
                drive_dir=str(Path(drive_dir) / variant),
                device_arg="cpu",
                eval_batches=2,
                zero_state_batches=2,
                mqar_kv_list=(8, 16),
                mqar_eval_batches=2,
                mqar_finetune_probe=(variant == "d1_spherical_gram"),
                mqar_finetune_steps=4,
                log_every=1,
                ckpt_every=3,
                resume=False,
                use_liger=False,
                max_steps_override=3,
            )
            assert math.isfinite(res["val"]["bpb"])
            assert res["memory_erank"]["mean_erank"] > 0.0
            assert "kv_8" in res["mqar"] and "kv_16" in res["mqar"]
            assert 0.0 <= res["mqar"]["kv_8"]["zs_mway_acc"] <= 1.0
            if variant == "d1_spherical_gram":
                assert "ft_top1_acc" in res["mqar"]["kv_8"]

        # 2. Verify DriveSync checkpoint save + resume determinism: 3+2 steps == 5 steps
        res_5_full = run_single_experiment(
            preset="tiny_cpu",
            variant="d1_spherical_gram",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2026,
            data_dir=data_dir,
            out_dir=str(Path(tmp) / "full5"),
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=5,
            resume=False,
            use_liger=False,
            max_steps_override=5,
        )

        split_dir = str(Path(tmp) / "split3_2")
        split_drive = str(Path(drive_dir) / "split3_2")
        run_single_experiment(
            preset="tiny_cpu",
            variant="d1_spherical_gram",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2026,
            data_dir=data_dir,
            out_dir=split_dir,
            drive_dir=split_drive,
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=3,
            resume=False,
            use_liger=False,
            max_steps_override=5,
            stop_after_step=3,
        )
        assert (Path(split_drive) / "latest.pt").exists(), "Checkpoint did not sync to drive_dir"

        res_3_plus_2 = run_single_experiment(
            preset="tiny_cpu",
            variant="d1_spherical_gram",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2026,
            data_dir=data_dir,
            out_dir=split_dir,
            drive_dir=split_drive,
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=5,
            resume=True,
            use_liger=False,
            max_steps_override=5,
        )
        bpb_diff = abs(res_5_full["val"]["bpb"] - res_3_plus_2["val"]["bpb"])
        print(
            f"[test_end_to_end_train_mqar_and_resume] PASS "
            f"(full5 BPB={res_5_full['val']['bpb']:.5f}, "
            f"resumed3+2 BPB={res_3_plus_2['val']['bpb']:.5f}, diff={bpb_diff:.2e})"
        )
        assert bpb_diff < 1e-4, f"Resume determinism mismatch: {bpb_diff}"

        # 2b. Verify D2 SIGReg RNG-state resume determinism AND completed-run cache reuse
        d2_full = run_single_experiment(
            preset="tiny_cpu",
            variant="d2_prenorm_sigreg",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2027,
            data_dir=data_dir,
            out_dir=str(Path(tmp) / "d2_full5"),
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=5,
            resume=False,
            use_liger=False,
            max_steps_override=5,
        )
        d2_split = str(Path(tmp) / "d2_split")
        run_single_experiment(
            preset="tiny_cpu",
            variant="d2_prenorm_sigreg",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2027,
            data_dir=data_dir,
            out_dir=d2_split,
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=3,
            resume=False,
            use_liger=False,
            max_steps_override=5,
            stop_after_step=3,
        )
        d2_resumed = run_single_experiment(
            preset="tiny_cpu",
            variant="d2_prenorm_sigreg",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2027,
            data_dir=data_dir,
            out_dir=d2_split,
            device_arg="cpu",
            eval_batches=2,
            zero_state_batches=2,
            mqar_kv_list=(8,),
            mqar_eval_batches=1,
            ckpt_every=5,
            resume=True,
            use_liger=False,
            max_steps_override=5,
        )
        d2_diff = abs(d2_full["val"]["bpb"] - d2_resumed["val"]["bpb"])
        assert d2_diff < 1e-4, f"D2 SIGReg RNG resume mismatch: {d2_diff}"
        # Completed-run resume returns cached summary without zeroing tok/s
        d2_cached = run_single_experiment(
            preset="tiny_cpu",
            variant="d2_prenorm_sigreg",
            iso_weight=0.05,
            total_tokens=4096,
            batch_size=2,
            grad_accum=2,
            seq_len=64,
            lr=1e-3,
            seed=2027,
            data_dir=data_dir,
            out_dir=d2_split,
            device_arg="cpu",
            resume=True,
            use_liger=False,
            max_steps_override=5,
        )
        assert d2_cached["completed"] is True
        assert d2_cached["tok_per_sec"] == d2_resumed["tok_per_sec"] > 0.0
        print(
            f"[test_d2_sigreg_rng_resume_and_cache] PASS "
            f"(d2_diff={d2_diff:.2e}, cached tok/s={d2_cached['tok_per_sec']:.1f})"
        )

        # 3. MQAR 32/64/128 generator sanity check at seq_len=2048, vocab=32768
        for m in (32, 64, 128):
            batch = generate_mqar_batch(
                vocab_size=32768, seq_len=2048, num_kv_pairs=m, batch_size=2, seed=m
            )
            assert batch.input_ids.shape == (2, 2048)
            assert batch.query_positions.shape == (2, m)
            assert int((batch.targets != -100).sum().item()) == 2 * m


def run_all_tests() -> None:
    test_scale_62m_param_counts()
    test_spherical_gram_loss()
    test_prenorm_sigreg_loss()
    test_chunked_vs_recurrent_equivalence()
    test_diagnostics_and_zero_inference_overhead()
    test_end_to_end_train_mqar_and_resume()
    print("\nALL exp2_deltanet_iso CPU UNIT TESTS PASSED (6/6)!")


if __name__ == "__main__":
    run_all_tests()
