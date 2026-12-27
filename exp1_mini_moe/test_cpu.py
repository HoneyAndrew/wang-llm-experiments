"""Comprehensive CPU unit tests for Experiment 1 (Mini-MoE + Scaling Ladder).

Verifies:
1. Exact parameter counts across Scale A, Scale A-Stress, Scale B, and Dense B0 (within 5%).
2. Bug-fixed AG-Muon v2:
   - Does NOT suffer the (1 - beta^r) * (G/r) fresh-gradient cancellation at r=0.1.
   - Strict 0.0 weight, momentum, and NorMuon row-variance drift when n_{e,t} == 0.
3. ExpertMuon-Compass (arXiv:2610.04140):
   - Accurately boosts aligned experts vs misaligned peers and bounds scalar radius in [0, 1].
   - Strictly zeroes gradient update for idle experts (G_{e,t} == 0).
4. Polar Express-5 batched 3D orthogonalization, EnergyCal, Hernanz Layer-0 centering,
   and Qwen ID Balancing bias updates.
5. Role-Decoupled Expert-Clock EMA + Zero-Backward Post-EMA Bias Recalibration reduces
   skewed router CV cleanly with zero backward passes.
6. End-to-end 3-step tiny CPU training + checkpoint save/resume across variants.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch

_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

from shared.data import TokenShardLoader, create_synthetic_shards  # noqa: E402
from shared.verify import seed_everything  # noqa: E402

from exp1_mini_moe.ema_recal import RoleDecoupledEMA, recalibrate_ema_bias  # noqa: E402
from exp1_mini_moe.model import MiniMoETransformer, get_preset_config  # noqa: E402
from exp1_mini_moe.optim import (  # noqa: E402
    build_exp1_optimizer,
    compute_compass_factors,
    energy_cal_factor,
    polar_express_5,
)
from exp1_mini_moe.train import TrainConfig, train_single_run  # noqa: E402


def _assert_close_rel(actual: float, expected: float, rel_tol: float, label: str) -> None:
    rel_err = abs(actual - expected) / max(abs(expected), 1e-12)
    assert rel_err <= rel_tol, f"{label}: actual={actual:.3f}M vs expected={expected:.3f}M (rel_err={rel_err:.4f})"


def test_preset_parameter_counts() -> None:
    # Use meta device so 328M Scale B initializes instantaneously on CPU with zero RAM!
    targets = {
        "scale_a_moe": (31.1, 101.9),
        "scale_a_stress": (29.6, 127.2),
        "scale_b_moe": (62.8, 328.2),
        "dense_b0": (30.9, 30.9),
    }
    for preset, (exp_act_m, exp_tot_m) in targets.items():
        cfg = get_preset_config(preset)
        with torch.device("meta"):
            model = MiniMoETransformer(cfg)
        counts = model.count_parameters()
        act_m = counts["active"] / 1e6
        tot_m = counts["total"] / 1e6
        _assert_close_rel(act_m, exp_act_m, 0.05, f"{preset}.active")
        _assert_close_rel(tot_m, exp_tot_m, 0.05, f"{preset}.total")
        print(f"  [OK] {preset}: active={act_m:.2f}M (target {exp_act_m}M), total={tot_m:.2f}M (target {exp_tot_m}M)")


def test_polar_express_and_energy_cal() -> None:
    seed_everything(42)
    # 3D batch of 4 expert matrices [4, 16, 32] with slice 3 identically zero
    G = torch.randn(4, 16, 32)
    G[3].zero_()
    O = polar_express_5(G, steps=5)
    assert O.shape == G.shape
    assert torch.all(O[3] == 0.0), "Zero slice must remain exact zero"

    # Active slices should be approximately row-orthonormal: O @ O^T ≈ I_16
    eye = torch.eye(16)
    for e in range(3):
        err = (O[e] @ O[e].T - eye).norm().item() / math.sqrt(16)
        assert err < 0.25, f"Polar Express orthogonality error too high: {err}"

    # EnergyCal: ~1 on orthogonal matrix, strictly lower on rank-1 direction, 0 on zero
    q_orth = energy_cal_factor(O[:3])
    assert torch.all((q_orth > 0.7) & (q_orth <= 1.0)), f"Unexpected orthogonal EnergyCal: {q_orth}"
    q_zero = energy_cal_factor(O[3])
    assert float(q_zero.item()) == 0.0, f"Expected 0 EnergyCal for zero tensor, got {q_zero}"
    u = torch.randn(16, 1)
    v = torch.randn(1, 32)
    rank1 = (u @ v) / (u.norm() * v.norm())
    q_rank1 = float(energy_cal_factor(rank1).item())
    assert q_rank1 < 0.5, f"Rank-1 low-energy direction should be strongly attenuated, got {q_rank1}"
    print(f"  [OK] Polar Express-5 & EnergyCal verified (q_orth={q_orth.mean().item():.3f}, q_rank1={q_rank1:.3f})")


def test_ag_muon_v2_no_cancellation_and_strict_idle_freeze() -> None:
    """Explicit numerical verification of Verifier Audit #9 fixes:
    1. At r=0.1, beta=0.95, r_min=0.15: AG-Muon v2 injects >5x stronger fresh-gradient
       signal into M_{e,t} than vanilla Muon (NO 1-beta^r cancellation!).
    2. At n_{e,t} == 0: AG-Muon v2, AG-NorMuon v2, and AG-StepWD have EXACT 0.0 drift
       in W_{e,t}, M_{e,t}, and NorMuon row_v_{e,t} (even with non-zero stale momentum and WD!).
    """
    seed_everything(1337)
    cfg = get_preset_config("tiny_cpu")

    # Part A: Fresh-gradient non-cancellation check at r = 0.1
    # Construct two identical models: vanilla b2plus vs ag_muon_v2
    m_base = MiniMoETransformer(cfg)
    m_ag = MiniMoETransformer(cfg)
    m_ag.load_state_dict(m_base.state_dict())

    opt_base = build_exp1_optimizer(m_base, variant="b2plus", lr_muon=0.05, momentum=0.95, weight_decay=0.1, r_min=0.15)
    opt_ag = build_exp1_optimizer(m_ag, variant="ag_muon_v2", lr_muon=0.05, momentum=0.95, weight_decay=0.1, r_min=0.15)

    moe_base = m_base.moe_layers()[0]
    moe_ag = m_ag.moe_layers()[0]

    # Seed identical unit-norm stale momentum M_{e,t-1} on expert 0, and inject orthogonal fresh gradient ||G_0|| = 0.1
    E, m_dim, n_dim = moe_base.w_gate.shape
    stale_m = torch.zeros(E, m_dim, n_dim)
    stale_m[:, 0, 0] = 1.0  # unit norm along (0,0)

    # Counts: expert 0 has r = 0.1 (counts[0] = 10, mean = 100), expert 1 has n = 0 (IDLE!)
    counts = torch.tensor([10.0, 0.0, 120.0, 130.0, 140.0, 130.0, 140.0, 130.0])
    assert abs(float(counts[0] / counts.mean()) - 0.1) < 1e-6

    # Orthogonal fresh gradient on expert 0 of norm 0.1 along (1,1); exact 0 grad on idle expert 1
    grad = torch.zeros(E, m_dim, n_dim)
    grad[0, 1, 1] = 0.1
    grad[2:, 1, 1] = 1.0

    for opt, moe in ((opt_base, moe_base), (opt_ag, moe_ag)):
        p = moe.w_gate
        opt.state[p]["momentum_buffer"] = stale_m.clone()
        p.grad = grad.clone()
        moe.last_expert_counts.copy_(counts)
        moe.step_expert_counts.copy_(counts)

    w_idle_before_ag = moe_ag.w_gate[1].detach().clone()
    m_idle_before_ag = opt_ag.state[moe_ag.w_gate]["momentum_buffer"][1].detach().clone()
    w_idle_before_base = moe_base.w_gate[1].detach().clone()

    opt_base.step()
    opt_ag.step()

    # Check 1: Fresh/stale momentum ratio on low-load expert 0 (r = 0.1)
    m0_base = opt_base.state[moe_base.w_gate]["momentum_buffer"][0]
    m0_ag = opt_ag.state[moe_ag.w_gate]["momentum_buffer"][0]
    fresh_stale_base = float(m0_base[1, 1].abs() / m0_base[0, 0].abs())
    fresh_stale_ag = float(m0_ag[1, 1].abs() / m0_ag[0, 0].abs())
    ratio_boost = fresh_stale_ag / max(fresh_stale_base, 1e-12)
    # Expected: vanilla = (0.05 * 0.1) / 0.95 = 0.005263; AG-Muon v2 = (0.05 * 0.1/0.15) / 0.95 = 0.035088 (6.67x!)
    assert abs(ratio_boost - (1.0 / 0.15)) < 1e-4, (
        f"AG-Muon v2 fresh/stale boost mismatch! Got {ratio_boost:.4f}x (expected {1.0/0.15:.4f}x). "
        f"base={fresh_stale_base:.6f}, ag={fresh_stale_ag:.6f}"
    )

    # Check 2: Idle expert 1 (n=0) MUST have EXACT 0.0 weight & momentum drift in AG-Muon v2,
    # whereas vanilla Muon DOES drift due to stale momentum + WD!
    assert torch.equal(moe_ag.w_gate[1], w_idle_before_ag), "AG-Muon v2 drifted idle expert weights!"
    assert torch.equal(opt_ag.state[moe_ag.w_gate]["momentum_buffer"][1], m_idle_before_ag), (
        "AG-Muon v2 decayed idle expert momentum!"
    )
    base_idle_drift = (moe_base.w_gate[1] - w_idle_before_base).abs().max().item()
    assert base_idle_drift > 1e-4, "Sanity check failed: vanilla Muon should drift idle expert on stale momentum"

    # Part B: Verify AG-StepWD and AG-NorMuon v2 also strictly freeze (W, M, row_v) at n=0
    for var in ("ag_stepwd", "ag_normuon_v2"):
        m_v = MiniMoETransformer(cfg)
        opt_v = build_exp1_optimizer(m_v, variant=var, lr_muon=0.05, momentum=0.95, weight_decay=0.1)
        moe_v = m_v.moe_layers()[0]
        p = moe_v.w_gate
        opt_v.state[p]["momentum_buffer"] = stale_m.clone()
        if var == "ag_normuon_v2":
            opt_v.state[p]["row_v"] = torch.full((E, m_dim, 1), 0.42)
            row_v_idle_before = opt_v.state[p]["row_v"][1].clone()
        w_before = p[1].detach().clone()
        m_before = opt_v.state[p]["momentum_buffer"][1].clone()
        p.grad = grad.clone()
        moe_v.last_expert_counts.copy_(counts)
        moe_v.step_expert_counts.copy_(counts)
        opt_v.step()

        assert torch.equal(p[1], w_before), f"{var} drifted idle expert weights!"
        assert torch.equal(opt_v.state[p]["momentum_buffer"][1], m_before), f"{var} drifted idle expert momentum!"
        if var == "ag_normuon_v2":
            assert torch.equal(opt_v.state[p]["row_v"][1], row_v_idle_before), "AG-NorMuon v2 drifted idle row_v!"

    print(
        f"  [OK] AG-Muon v2 fresh/stale boost at r=0.1: {ratio_boost:.2f}x "
        f"(base={fresh_stale_base:.5f} -> ag={fresh_stale_ag:.5f}); exact 0.0 idle drift verified across AG variants"
    )


def test_expertmuon_compass_alignment_and_idle_zeroing() -> None:
    """Verify ExpertMuon-Compass (arXiv:2610.04140):
    - Boosts aligned expert vs negatively aligned expert
    - Strictly zeroes idle expert (G_e == 0) update in both factor helper and optimizer step
    """
    seed_everything(7)
    O = polar_express_5(torch.randn(4, 16, 32), steps=5)
    G = torch.zeros_like(O)
    G[0] = O[0].clone()          # perfectly aligned (cos = +1)
    G[1] = 0.5 * O[1] + 0.5 * torch.randn_like(O[1])  # partially aligned
    G[2] = -O[2].clone()         # anti-aligned (cos = -1 -> clamped to 0 + eps_score)
    G[3].zero_()                 # IDLE expert (G == 0)

    c_e, alpha_e = compute_compass_factors(O, G, lr_ratio=1.0)
    assert float(c_e[3].item()) == 0.0 and float(alpha_e[3].item()) == 0.0, (
        f"Idle expert must have exact 0.0 Compass factors, got c={c_e[3]}, alpha={alpha_e[3]}"
    )
    assert float(c_e[0].item()) > float(c_e[2].item()), (
        f"Aligned expert c_e ({c_e[0]}) must exceed anti-aligned ({c_e[2]})"
    )
    assert torch.all((alpha_e >= 0.0) & (alpha_e <= 1.0 + 1e-6)), f"alpha_e out of [0,1]: {alpha_e}"

    # Verify high-sparsity (E=64, 50 idle experts) does NOT explode active c_e LR!
    O64 = polar_express_5(torch.randn(64, 16, 32), steps=5)
    G64 = torch.zeros_like(O64)
    G64[:14] = O64[:14] + 0.25 * torch.randn(14, 16, 32)  # 14 active, 50 idle!
    c64, a64 = compute_compass_factors(O64, G64, lr_ratio=1.0)
    assert torch.all(c64[14:] == 0.0) and torch.all(a64[14:] == 0.0), "All 50 idle experts must be exact 0.0"
    active_mean_c = float(c64[:14].mean().item())
    active_max_c = float(c64[:14].max().item())
    assert abs(active_mean_c - 1.0) < 1e-5, f"Active Compass c_e mean must stay anchored at 1.0, got {active_mean_c}"
    assert active_max_c <= 2.0, f"Active Compass c_e exploded under 50/64 idle experts: max={active_max_c}"

    # Verify optimizer step with wd=0 applies EXACT 0.0 weight update to idle expert even with stale momentum!
    cfg = get_preset_config("tiny_cpu")
    model = MiniMoETransformer(cfg)
    opt = build_exp1_optimizer(model, variant="b2_compass", lr_muon=0.05, weight_decay=0.0)
    moe = model.moe_layers()[0]
    p = moe.w_gate
    E, m_dim, n_dim = p.shape
    opt.state[p]["momentum_buffer"] = torch.randn(E, m_dim, n_dim)
    g = torch.randn(E, m_dim, n_dim)
    g[3].zero_()  # expert 3 idle
    p.grad = g
    w3_before = p[3].detach().clone()
    w0_before = p[0].detach().clone()
    opt.step()

    assert torch.equal(p[3], w3_before), "ExpertMuon-Compass must apply exact 0.0 gradient step to idle expert!"
    assert (p[0] - w0_before).abs().max().item() > 1e-4, "Active expert should update under Compass"
    print(
        f"  [OK] ExpertMuon-Compass verified (c_aligned={c_e[0]:.3f}, c_anti={c_e[2]:.5f}, "
        f"c_idle=0.0, E=64 w/50 idle active_mean={active_mean_c:.3f}, max={active_max_c:.3f})"
    )


def test_hernanz_centering_and_ema_bias_recalibration() -> None:
    """Verify:
    1. Layer 0 has Hernanz input centering enabled while deeper layers do not.
    2. Post-EMA Bias Recalibration uses ZERO backward passes and dramatically cuts skewed router CV.
    3. RoleDecoupledEMA tracks multiple gammas cleanly without mutating live weights.
    """
    seed_everything(2026)
    cfg = get_preset_config("tiny_cpu")
    model = MiniMoETransformer(cfg)
    assert model.moe_layers()[0].hernanz_center is True
    assert model.moe_layers()[1].hernanz_center is False

    # Intentionally inject heavy router bias skew to simulate severe EMA-bias desync
    with torch.no_grad():
        for moe in model.moe_layers():
            skew = torch.linspace(-1.5, 1.5, cfg.n_experts)
            moe.router_bias.copy_(skew)

    calib_batches = [
        (
            torch.randint(0, cfg.vocab_size, (8, cfg.seq_len)),
            torch.randint(0, cfg.vocab_size, (8, cfg.seq_len)),
        )
        for _ in range(16)
    ]

    # Ensure zero grads before and after (strictly zero backward!)
    for p in model.parameters():
        p.grad = None

    res = recalibrate_ema_bias(model, calib_batches=calib_batches, n_steps=16)
    assert all(p.grad is None for p in model.parameters()), "recalibrate_ema_bias must NOT run backward!"
    assert res["before_cv"] > 0.5, f"Expected heavily skewed before_cv > 0.5, got {res['before_cv']}"
    assert res["after_cv"] < res["before_cv"] * 0.5, (
        f"Expected >50% CV reduction from Post-EMA Bias Recalibration, got {res}"
    )

    # Verify RoleDecoupledEMA tracks distinct dense vs routed-expert shadows
    ema = RoleDecoupledEMA(model, beta_dense=0.9, gammas=(1.0, 0.25), storage_dtype=torch.float32)
    ema.update(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    # Routed expert with gamma=0.25 has higher beta_exp = 0.9^0.25 ≈ 0.974 > 0.9 -> moves LESS than gamma=1.0
    exp_key = "blocks.0.moe.w_gate"
    diff_g1 = (ema.shadows[1.0][exp_key] - model.state_dict()[exp_key]).abs().mean().item()
    diff_g025 = (ema.shadows[0.25][exp_key] - model.state_dict()[exp_key]).abs().mean().item()
    assert diff_g025 > diff_g1, f"Expected gamma=0.25 to lag more than gamma=1.0: {diff_g025} vs {diff_g1}"

    live_before = model.tok_emb.weight.detach().clone()
    with ema.apply_shadow(model, gamma=0.25):
        assert not torch.equal(model.tok_emb.weight, live_before)
    assert torch.equal(model.tok_emb.weight, live_before), "apply_shadow must restore live weights cleanly"
    print(
        f"  [OK] Post-EMA Bias Recalibration (zero backward): CV {res['before_cv']:.3f} -> {res['after_cv']:.3f} "
        f"(-{res['cv_reduction_pct']:.1f}%)"
    )


def test_end_to_end_tiny_cpu_train_and_resume() -> None:
    """Run 3-step tiny CPU train across key variants + verify checkpoint resume from step 2 -> 3."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        create_synthetic_shards(
            str(data_dir),
            train_tokens=80_000,
            val_tokens=16_000,
            vocab_size=1024,
            bytes_per_token=3.8,
            seed=1337,
        )

        # 1. Test 3-step train for b2plus, b2_compass, ag_muon_v2, ag_normuon_v2
        for var in ("b2plus", "b2_compass", "ag_muon_v2", "ag_normuon_v2"):
            out_dir = tmp_path / f"run_{var}"
            summary = train_single_run(
                TrainConfig(
                    preset="tiny_cpu",
                    variant=var,
                    steps=3,
                    batch_tokens=512,
                    micro_batch_size=4,
                    lr_muon=0.02,
                    lr_adam=1e-3,
                    seed=1337,
                    data_dir=str(data_dir),
                    out_dir=str(out_dir),
                    log_interval=1,
                    eval_interval=3,
                    ckpt_interval=2,
                    max_val_batches=4,
                    use_bf16=False,
                    device="cpu",
                    ema_calib_steps=4,
                )
            )
            assert math.isfinite(summary["final_val_bpb"]) and summary["final_val_bpb"] > 0.0
            assert (out_dir / "summary.json").exists()
            assert any(out_dir.glob("*.jsonl")), f"Expected JSONL metrics file in {out_dir}"
            assert (out_dir / "latest.pt").exists()
            assert "gamma_1_from_raw_bias" in summary["ema_recalibration"]
            print(f"  [OK] tiny_cpu 3-step {var}: val_bpb={summary['final_val_bpb']:.4f}")

        # 2. Test exact checkpoint resume: 2 steps -> resume to 3 steps
        res_dir = tmp_path / "run_resume"
        drive_dir = tmp_path / "drive_backup"
        common = dict(
            preset="tiny_cpu",
            variant="ag_muon_v2",
            batch_tokens=512,
            micro_batch_size=4,
            lr_muon=0.02,
            lr_adam=1e-3,
            seed=1337,
            data_dir=str(data_dir),
            out_dir=str(res_dir),
            drive_dir=str(drive_dir),
            log_interval=1,
            eval_interval=2,
            ckpt_interval=2,
            max_val_batches=4,
            use_bf16=False,
            device="cpu",
            ema_calib_steps=4,
        )
        s2 = train_single_run(TrainConfig(steps=2, resume=False, **common))
        assert s2["steps"] == 2
        assert (drive_dir / "latest.pt").exists(), "DriveSyncManager should sync latest.pt to drive_dir"

        s3 = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3["steps"] == 3 and math.isfinite(s3["final_val_bpb"])
        assert s3["completed"] is True and s3["avg_tok_per_sec"] > 0.0 and s3["avg_opt_ms"] > 0.0

        # 3. Completed-run resume guard: re-running with resume=True must NOT overwrite summary with 0.0 tok/s!
        s3_again = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3_again["completed"] is True
        assert s3_again["avg_tok_per_sec"] == s3["avg_tok_per_sec"] and s3_again["avg_tok_per_sec"] > 0.0
        assert s3_again["avg_opt_ms"] == s3["avg_opt_ms"] and s3_again["avg_opt_ms"] > 0.0
        assert s3_again["final_val_bpb"] == s3["final_val_bpb"]

        # Also test Drive fallback when local summary.json was wiped on Colab reconnect!
        (res_dir / "summary.json").unlink()
        s3_from_drive = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3_from_drive["avg_tok_per_sec"] == s3["avg_tok_per_sec"]
        assert (res_dir / "summary.json").exists(), "Drive summary.json should be restored locally"
        print(
            f"  [OK] tiny_cpu checkpoint resume (2 -> 3 steps + completed-run cache guard + Drive recovery): "
            f"val_bpb={s3['final_val_bpb']:.4f}, tok/s={s3_again['avg_tok_per_sec']:.1f}"
        )


def main() -> None:
    tests = [
        ("Preset parameter counts (Scale A/Stress/B/Dense)", test_preset_parameter_counts),
        ("Polar Express-5 & EnergyCal", test_polar_express_and_energy_cal),
        ("AG-Muon v2 non-cancellation & strict idle freeze", test_ag_muon_v2_no_cancellation_and_strict_idle_freeze),
        ("ExpertMuon-Compass alignment & idle zeroing", test_expertmuon_compass_alignment_and_idle_zeroing),
        ("Hernanz centering & Post-EMA Bias Recalibration", test_hernanz_centering_and_ema_bias_recalibration),
        ("End-to-end 3-step tiny CPU train & Drive resume", test_end_to_end_tiny_cpu_train_and_resume),
    ]
    print("Running Experiment 1 (Mini-MoE) CPU Test Suite...")
    for name, fn in tests:
        print(f"\n[TEST] {name}")
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} EXP1 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
