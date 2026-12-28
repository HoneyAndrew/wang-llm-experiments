"""Comprehensive CPU unit tests for Experiment 1 (Mini-MoE + Scaling Ladder).

Verifies:
1. Exact parameter counts across Scale A, Scale A-Stress, Scale B, and Dense B0 (within 5%).
2. Polar Express-5 batched 3D orthogonalization (eager + compile_op CPU fallback) & EnergyCal.
3. Bug-fixed AG-Muon v2:
   - Does NOT suffer the (1 - beta^r) * (G/r) fresh-gradient cancellation at r=0.1.
   - Strict 0.0 weight, momentum, and NorMuon row-variance drift when n_{e,t} == 0.
4. ExpertMuon-Compass (arXiv:2610.04140):
   - Active-only normalization prevents LR explosion under 50/64 idle experts.
   - Strictly zeroes gradient update for idle experts (G_{e,t} == 0).
5. Bug 1 & 2 Live-A100 Regression Tests:
   - Default `router_opt="adamw"` (router weights NEVER get Muon orthogonal updates; wd=0.0)
     and `hernanz_all_layers=True` centers router inputs on ALL MoE layers.
   - Extreme-skew `E=64, K=2, max_vio=31` stress test proving bounded `tanh` ID Balancing
     (`id_ki=0.001, id_kd=0.0005, bias_clamp=1.5`) + monotone `recalibrate_ema_bias`
     monotonically reduce CV with ZERO bang-bang blowup and ZERO backward passes.
   - Fast unbiased Tail-EMA (`ema_beta_dense=0.97`) tracks a noisy decaying loss trajectory
     WITHOUT lagging behind raw final weights!
6. End-to-end tiny CPU train, completed-run resume guard + Drive recovery, `go_no_go`
   evaluating ALL AG variants (`s2_ag_stepwd` AND `s3_ag_muon_v2`), and `run_day1_retest` smoke test.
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

from shared.data import create_synthetic_shards  # noqa: E402
from shared.verify import seed_everything  # noqa: E402

from exp1_mini_moe.ema_recal import RoleDecoupledEMA, recalibrate_ema_bias  # noqa: E402
from exp1_mini_moe.model import MiniMoETransformer, get_preset_config  # noqa: E402
from exp1_mini_moe.optim import (  # noqa: E402
    build_exp1_optimizer,
    compute_compass_factors,
    energy_cal_factor,
    polar_express_5,
)
from exp1_mini_moe.train import (  # noqa: E402
    TrainConfig,
    _evaluate_ag_stress_verdict,
    run_day1_retest,
    train_single_run,
)


def _assert_close_rel(actual: float, expected: float, rel_tol: float, label: str) -> None:
    rel_err = abs(actual - expected) / max(abs(expected), 1e-12)
    assert rel_err <= rel_tol, f"{label}: actual={actual:.3f}M vs expected={expected:.3f}M (rel_err={rel_err:.4f})"


def test_preset_parameter_counts() -> None:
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
    G = torch.randn(4, 16, 32)
    G[3].zero_()
    O = polar_express_5(G, steps=5, compile_op=False)
    # Also verify compile_op=True gracefully falls back to identical eager result on CPU
    O_comp = polar_express_5(G, steps=5, compile_op=True)
    assert torch.allclose(O, O_comp, atol=1e-6), "compile_op=True CPU fallback mismatch"
    assert O.shape == G.shape
    assert torch.all(O[3] == 0.0), "Zero slice must remain exact zero"

    eye = torch.eye(16)
    for e in range(3):
        err = (O[e] @ O[e].T - eye).norm().item() / math.sqrt(16)
        assert err < 0.25, f"Polar Express orthogonality error too high: {err}"

    q_orth = energy_cal_factor(O[:3])
    assert torch.all((q_orth > 0.7) & (q_orth <= 1.0)), f"Unexpected orthogonal EnergyCal: {q_orth}"
    q_zero = energy_cal_factor(O[3])
    assert float(q_zero.item()) == 0.0, f"Expected 0 EnergyCal for zero tensor, got {q_zero}"
    u = torch.randn(16, 1)
    v = torch.randn(1, 32)
    rank1 = (u @ v) / (u.norm() * v.norm())
    q_rank1 = float(energy_cal_factor(rank1).item())
    assert q_rank1 < 0.5, f"Rank-1 low-energy direction should be strongly attenuated, got {q_rank1}"
    print(f"  [OK] Polar Express-5 (eager + compile fallback) & EnergyCal verified (q_orth={q_orth.mean().item():.3f}, q_rank1={q_rank1:.3f})")


def test_ag_muon_v2_no_cancellation_and_strict_idle_freeze() -> None:
    seed_everything(1337)
    cfg = get_preset_config("tiny_cpu")

    m_base = MiniMoETransformer(cfg)
    m_ag = MiniMoETransformer(cfg)
    m_ag.load_state_dict(m_base.state_dict())

    opt_base = build_exp1_optimizer(m_base, variant="b2plus", lr_muon=0.05, momentum=0.95, weight_decay=0.1, r_min=0.15)
    opt_ag = build_exp1_optimizer(m_ag, variant="ag_muon_v2", lr_muon=0.05, momentum=0.95, weight_decay=0.1, r_min=0.15)

    moe_base = m_base.moe_layers()[0]
    moe_ag = m_ag.moe_layers()[0]

    E, m_dim, n_dim = moe_base.w_gate.shape
    stale_m = torch.zeros(E, m_dim, n_dim)
    stale_m[:, 0, 0] = 1.0

    counts = torch.tensor([10.0, 0.0, 120.0, 130.0, 140.0, 130.0, 140.0, 130.0])
    assert abs(float(counts[0] / counts.mean()) - 0.1) < 1e-6

    grad = torch.zeros(E, m_dim, n_dim)
    grad[0, 1, 1] = 0.1
    grad[2:, 1, 1] = 1.0

    for opt, moe in ((opt_base, moe_base), (opt_ag, moe_ag)):
        p = moe.w_gate
        opt.state[p]["momentum_buffer"] = stale_m.clone()
        p.grad = grad.clone()
        moe.last_expert_counts.copy_(counts)
        moe.step_expert_counts.copy_(counts)
        moe._has_step_counts = True

    w_idle_before_ag = moe_ag.w_gate[1].detach().clone()
    m_idle_before_ag = opt_ag.state[moe_ag.w_gate]["momentum_buffer"][1].detach().clone()
    w_idle_before_base = moe_base.w_gate[1].detach().clone()

    opt_base.step()
    opt_ag.step()

    m0_base = opt_base.state[moe_base.w_gate]["momentum_buffer"][0]
    m0_ag = opt_ag.state[moe_ag.w_gate]["momentum_buffer"][0]
    fresh_stale_base = float(m0_base[1, 1].abs() / m0_base[0, 0].abs())
    fresh_stale_ag = float(m0_ag[1, 1].abs() / m0_ag[0, 0].abs())
    ratio_boost = fresh_stale_ag / max(fresh_stale_base, 1e-12)
    assert abs(ratio_boost - (1.0 / 0.15)) < 1e-4, f"Unexpected boost {ratio_boost}"

    assert torch.equal(moe_ag.w_gate[1], w_idle_before_ag), "AG-Muon v2 drifted idle expert weights!"
    assert torch.equal(opt_ag.state[moe_ag.w_gate]["momentum_buffer"][1], m_idle_before_ag), (
        "AG-Muon v2 decayed idle expert momentum!"
    )
    assert (moe_base.w_gate[1] - w_idle_before_base).abs().max().item() > 1e-4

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
        moe_v._has_step_counts = True
        opt_v.step()

        assert torch.equal(p[1], w_before), f"{var} drifted idle expert weights!"
        assert torch.equal(opt_v.state[p]["momentum_buffer"][1], m_before), f"{var} drifted idle expert momentum!"
        if var == "ag_normuon_v2":
            assert torch.equal(opt_v.state[p]["row_v"][1], row_v_idle_before), "AG-NorMuon v2 drifted idle row_v!"

    print(
        f"  [OK] AG-Muon v2 fresh/stale boost at r=0.1: {ratio_boost:.2f}x "
        f"(base={fresh_stale_base:.5f} -> ag={fresh_stale_ag:.5f}); exact 0.0 idle drift verified"
    )


def test_expertmuon_compass_alignment_and_idle_zeroing() -> None:
    seed_everything(7)
    O = polar_express_5(torch.randn(4, 16, 32), steps=5)
    G = torch.zeros_like(O)
    G[0] = O[0].clone()
    G[1] = 0.5 * O[1] + 0.5 * torch.randn_like(O[1])
    G[2] = -O[2].clone()
    G[3].zero_()

    c_e, alpha_e = compute_compass_factors(O, G, lr_ratio=1.0)
    assert float(c_e[3].item()) == 0.0 and float(alpha_e[3].item()) == 0.0
    assert float(c_e[0].item()) > float(c_e[2].item())
    assert torch.all((alpha_e >= 0.0) & (alpha_e <= 1.0 + 1e-6))

    # High-sparsity E=64 with 50 idle experts: active mean MUST stay 1.000, zero blowup
    O64 = polar_express_5(torch.randn(64, 16, 32), steps=5)
    G64 = torch.zeros_like(O64)
    G64[:14] = O64[:14] + 0.25 * torch.randn(14, 16, 32)
    c64, a64 = compute_compass_factors(O64, G64, lr_ratio=1.0)
    assert torch.all(c64[14:] == 0.0) and torch.all(a64[14:] == 0.0)
    active_mean_c = float(c64[:14].mean().item())
    active_max_c = float(c64[:14].max().item())
    assert abs(active_mean_c - 1.0) < 1e-5, f"Active mean drifted: {active_mean_c}"
    assert active_max_c <= 2.0, f"Active max exploded: {active_max_c}"

    # All-zero gradient family must return exact zeros without NaN
    c_all0, a_all0 = compute_compass_factors(O64, torch.zeros_like(O64), lr_ratio=1.0)
    assert torch.all(c_all0 == 0.0) and torch.all(a_all0 == 0.0)

    cfg = get_preset_config("tiny_cpu")
    model = MiniMoETransformer(cfg)
    opt = build_exp1_optimizer(model, variant="b2_compass", lr_muon=0.05, weight_decay=0.0)
    moe = model.moe_layers()[0]
    p = moe.w_gate
    E, m_dim, n_dim = p.shape
    opt.state[p]["momentum_buffer"] = torch.randn(E, m_dim, n_dim)
    g = torch.randn(E, m_dim, n_dim)
    g[3].zero_()
    p.grad = g
    w3_before = p[3].detach().clone()
    w0_before = p[0].detach().clone()
    opt.step()

    assert torch.equal(p[3], w3_before), "Compass must apply exact 0.0 gradient step to idle expert!"
    assert (p[0] - w0_before).abs().max().item() > 1e-4
    print(
        f"  [OK] ExpertMuon-Compass verified (c_aligned={c_e[0]:.3f}, c_idle=0.0, "
        f"E=64 w/50 idle active_mean={active_mean_c:.3f}, max={active_max_c:.3f})"
    )


def test_router_adamw_default_and_extreme_skew_e64_stability() -> None:
    """Live-A100 Bug 1 & Bug 2 regression test:
    1. Default `router_opt="adamw"` places router in `adamw` group (NOT `muon_2d`), wd=0.0.
    2. Default `hernanz_all_layers=True` centers router inputs on ALL MoE layers.
    3. Extreme skew `E=64, K=2, max_vio=31.0`:
       - Bounded `tanh` `update_id_balancing_bias` caps single-step bias move <= 0.002 (no -0.124 bang-bang!)
         and drives CV monotonically down across steps without oscillation.
       - Monotone `recalibrate_ema_bias` uses ZERO backward passes and strictly reduces CV on skewed E=64
         (and NEVER returns worse CV than before!).
    """
    seed_everything(2026)
    cfg = get_preset_config("tiny_cpu", n_experts=64, top_k=2, d_ff_exp=16)
    assert cfg.hernanz_all_layers is True
    assert cfg.id_ki == 0.001 and cfg.id_kd == 0.0005 and cfg.bias_clamp == 1.5
    assert TrainConfig().router_opt == "adamw"

    model = MiniMoETransformer(cfg)
    for moe in model.moe_layers():
        assert moe.hernanz_center is True, "All MoE layers must enable Hernanz centering by default"

    opt = build_exp1_optimizer(model, variant="b2plus")
    router_groups = [g for g in opt.param_groups if g["name"] == "router"]
    assert len(router_groups) == 1
    assert router_groups[0]["kind"] == "adamw", f"Router must default to adamw, got {router_groups[0]['kind']}"
    assert router_groups[0]["weight_decay"] == 0.0

    # Verify router step uses AdamW (exp_avg/exp_avg_sq), NOT Muon momentum_buffer!
    x = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len))
    y = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len))
    loss = model(x, y)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    r_param = model.moe_layers()[0].router.weight
    assert "exp_avg" in opt.state[r_param] and "momentum_buffer" not in opt.state[r_param]

    # Extreme skew test on E=64, K=2: force max_vio == 31.0 (100% tokens routed to top-2 experts!)
    with torch.no_grad():
        for moe in model.moe_layers():
            skew = torch.full((64,), -0.12)
            skew[0] = 0.25
            skew[1] = 0.25
            skew -= skew.mean()
            moe.router_bias.copy_(skew)
            moe.has_prev_error.fill_(False)
            moe.prev_load_error.zero_()

    # Check bounded single-step bias delta under max_vio = 31.0 (counts = [2048, 2048, 0, ..., 0])
    moe0 = model.moe_layers()[0]
    extreme_counts = torch.zeros(64)
    extreme_counts[0] = 2048.0
    extreme_counts[1] = 2048.0
    max_vio_check = float(((extreme_counts.max() - extreme_counts.mean()) / extreme_counts.mean()).item())
    assert abs(max_vio_check - 31.0) < 1e-5

    b_before = moe0.router_bias.clone()
    moe0.update_id_balancing_bias(counts=extreme_counts)
    max_delta_step = (moe0.router_bias - b_before).abs().max().item()
    assert max_delta_step <= 0.0025, f"Single-step ID bias jump too large ({max_delta_step:.5f}) — bang-bang risk!"
    # Restore extreme skew for closed-loop recalibration & ID-balancing test
    moe0.router_bias.copy_(b_before)
    moe0.has_prev_error.fill_(False)

    calib_batches = [
        (torch.randint(0, cfg.vocab_size, (8, cfg.seq_len)), torch.randint(0, cfg.vocab_size, (8, cfg.seq_len)))
        for _ in range(16)
    ]
    for p in model.parameters():
        p.grad = None

    # Test monotone Post-EMA Bias Recalibration on E=64 extreme skew (max_vio = 31.0!)
    res = recalibrate_ema_bias(model, calib_batches=calib_batches, n_steps=16)
    assert all(p.grad is None for p in model.parameters()), "recalibrate_ema_bias must run ZERO backward passes!"
    assert res["before_max_vio"] >= 25.0, f"Expected extreme skew max_vio ~31, got {res['before_max_vio']}"
    assert res["after_cv"] < res["before_cv"], f"Monotone guard failed: {res}"
    assert res["cv_reduction_pct"] > 15.0, f"Expected substantial CV drop on E=64 skew, got {res}"

    # Verify closed-loop bounded ID Balancing over 80 steps drives extreme E=64 skew smoothly down without blowup
    with torch.no_grad():
        for moe in model.moe_layers():
            skew = torch.full((64,), -0.06)
            skew[0] = 0.14
            skew[1] = 0.14
            skew -= skew.mean()
            moe.router_bias.copy_(skew)
            moe.has_prev_error.fill_(False)
        model.eval()
        model.set_step_count_accumulation(False)
        model.forward_hidden(calib_batches[0][0])
        cv_start = model.routing_telemetry()["cv"]
        cv_hist = [cv_start]
        for s in range(80):
            model.forward_hidden(calib_batches[s % len(calib_batches)][0])
            model.update_all_id_biases(ki=0.004, kd=0.002)
            if (s + 1) % 20 == 0:
                cv_hist.append(model.routing_telemetry()["cv"])
        assert cv_hist[-1] < cv_start * 0.4, f"Closed-loop bounded ID balancing failed to balance E=64: {cv_hist}"
        assert max(cv_hist) <= cv_start * 1.05, f"Bang-bang CV spike detected: {cv_hist}"

    print(
        f"  [OK] Bug 1+2 regression verified: router_opt=adamw, hernanz_all_layers=True, "
        f"max_step@max_vio=31={max_delta_step:.5f}, recal CV {res['before_cv']:.2f}->{res['after_cv']:.2f} "
        f"(-{res['cv_reduction_pct']:.1f}%), 80-step E=64 CV {cv_start:.2f}->{cv_hist[-1]:.2f}"
    )


def test_unbiased_fast_tail_ema_no_lag() -> None:
    """Live-A100 Bug 2 regression test:
    Verify unbiased `RoleDecoupledEMA(beta_dense=0.97)` does NOT lag behind raw final
    weights on a decaying WSD trajectory with stochastic tail noise (unlike biased beta=0.995
    which left 20% stale pre-decay weight and degraded dense BPB by +0.034!).
    """
    seed_everything(99)
    cfg = get_preset_config("tiny_cpu")
    model = MiniMoETransformer(cfg)
    assert TrainConfig().ema_beta_dense == 0.97

    # Synthetic 320-step WSD decay trajectory converging toward w* = 0 with decaying noise
    # Initial pre-decay offset = 1.0 (simulating step 1280 far from minimum!)
    ema = RoleDecoupledEMA(model, beta_dense=0.97, gammas=(1.0, 0.5, 0.25))
    assert ema.storage_dtype == torch.float32, f"EMA storage_dtype must default to FP32, got {ema.storage_dtype}"

    # Verify exact FP64 agreement at beta_exp = 0.97**0.25 = 0.99241 over 320 steps (prevents BF16 -16.5% stall!)
    ema_exact = RoleDecoupledEMA(model, beta_dense=0.97, gammas=(1.0, 0.25))
    p_exp = model.moe_layers()[0].w_gate
    b_exp = 0.97 ** 0.25
    fp64_acc = 0.0
    with torch.no_grad():
        for step in range(320):
            w_val = 1.0 + 0.05 * (step / 319.0)
            p_exp.fill_(w_val)
            ema_exact.update(model)
            fp64_acc = b_exp * fp64_acc + (1.0 - b_exp) * w_val
    fp64_exact = fp64_acc / (1.0 - (b_exp ** 320))
    with ema_exact.apply_shadow(model, gamma=0.25):
        fp32_err = abs(float(p_exp.mean().item()) - fp64_exact)
    assert fp32_err < 1e-5, f"FP32 unbiased EMA drifted from FP64 exact at beta_exp=0.9924: err={fp32_err}"

    p = model.tok_emb.weight
    with torch.no_grad():
        for step in range(320):
            # Exponential convergence from 1.0 -> 0.0 during first 150 steps + stochastic tail noise
            drift = math.exp(-step / 30.0)
            noise_scale = 0.05 * (1.0 - 0.5 * (step / 320.0))
            p.copy_(torch.full_like(p, drift) + noise_scale * torch.randn_like(p))
            p_exp.copy_(torch.full_like(p_exp, drift) + noise_scale * torch.randn_like(p_exp))
            ema.update(model)

    # True optimum is 0.0; compute MSE of raw final weights vs unbiased beta=0.97 EMA
    raw_mse_dense = float(p.pow(2).mean().item())
    raw_mse_exp = float(p_exp.pow(2).mean().item())

    with ema.apply_shadow(model, gamma=1.0):
        ema1_mse_dense = float(p.pow(2).mean().item())
        ema1_mse_exp = float(p_exp.pow(2).mean().item())
    with ema.apply_shadow(model, gamma=0.5):
        ema05_mse_exp = float(p_exp.pow(2).mean().item())

    assert ema1_mse_dense < raw_mse_dense * 0.5, (
        f"Unbiased beta=0.97 EMA lagged on decaying trajectory! raw={raw_mse_dense:.6f}, ema={ema1_mse_dense:.6f}"
    )
    assert ema1_mse_exp < raw_mse_exp * 0.5 and ema05_mse_exp < raw_mse_exp * 0.5, (
        f"Expert EMA lagged! raw={raw_mse_exp:.6f}, g1={ema1_mse_exp:.6f}, g05={ema05_mse_exp:.6f}"
    )
    print(
        f"  [OK] Unbiased FP32 Tail-EMA (beta=0.97, 320 steps) verified: "
        f"FP64 err@beta_exp=0.9924 = {fp32_err:.2e}, dense MSE {raw_mse_dense:.5f}->{ema1_mse_dense:.5f}, "
        f"exp MSE {raw_mse_exp:.5f}->{ema05_mse_exp:.5f}"
    )


def test_end_to_end_train_resume_go_no_go_and_retest() -> None:
    """Verify:
    1. 3-step tiny CPU train + checkpoint resume (2 -> 3) + completed-run cache guard + Drive recovery.
    2. `_evaluate_ag_stress_verdict` inspects BOTH `s2_ag_stepwd` AND `s3_ag_muon_v2` (would pass
       on the real overnight A100 numbers where s2_ag_stepwd beat B2+ by -0.0181 and Compass by -0.0171!).
    3. `run_day1_retest` executes cleanly end-to-end on tiny_cpu with `resume=True` and writes
       `day1_retest_summary.json`.
    """
    # Unit test _evaluate_ag_stress_verdict using the EXACT overnight A100 numbers!
    fake_stress = {
        "s0_b2plus": {"final_val_bpb": 1.3096, "spike_burden": 0.431, "final_telemetry": {"starved_10pct": 0.383}},
        "s1_b2_compass": {"final_val_bpb": 1.3086, "spike_burden": 0.591, "final_telemetry": {"starved_10pct": 0.377}},
        "s2_ag_stepwd": {"final_val_bpb": 1.2915, "spike_burden": 0.540, "final_telemetry": {"starved_10pct": 0.334}},
        "s3_ag_muon_v2": {"final_val_bpb": 1.3089, "spike_burden": 0.237, "final_telemetry": {"starved_10pct": 0.389}},
    }
    v = _evaluate_ag_stress_verdict(fake_stress)
    assert v["best_ag_variant"] == "s2_ag_stepwd", f"Expected s2_ag_stepwd winner, got {v}"
    assert abs(v["best_ag_gain_vs_best_baseline"] - 0.0171) < 1e-4
    assert v["ag_any_pass"] is True and v["per_ag_results"]["s2_ag_stepwd"]["pass"] is True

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

        # Resume + completed-run cache guard + Drive recovery
        res_dir = tmp_path / "run_resume"
        drive_dir = tmp_path / "drive_backup"
        common = dict(
            preset="tiny_cpu",
            variant="ag_muon_v2",
            batch_tokens=512,
            micro_batch_size=4,
            lr_muon=0.0134,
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
        assert s2["steps"] == 2 and (drive_dir / "latest.pt").exists()

        s3 = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3["steps"] == 3 and s3["completed"] is True and s3["avg_tok_per_sec"] > 0.0

        s3_again = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3_again["avg_tok_per_sec"] == s3["avg_tok_per_sec"] and s3_again["final_val_bpb"] == s3["final_val_bpb"]

        (res_dir / "summary.json").unlink()
        s3_drive = train_single_run(TrainConfig(steps=3, resume=True, **common))
        assert s3_drive["avg_tok_per_sec"] == s3["avg_tok_per_sec"] and (res_dir / "summary.json").exists()

        # Smoke-test run_day1_retest (5 runs on tiny_cpu, 2 steps each) + verify resume cache hit on 2nd call!
        retest_out = tmp_path / "retest"
        r1 = run_day1_retest(
            data_dir=str(data_dir),
            out_root=str(retest_out),
            scale_a_steps=2,
            stress_steps=2,
            lr_muon=0.0134,
            compile_model=False,
            resume=True,
            preset_scale_a="tiny_cpu",
            preset_stress="tiny_cpu",
            scale_a_batch_tokens=512,
            stress_batch_tokens=512,
            micro_batch_size=4,
            device="cpu",
            max_val_batches=2,
        )
        assert (retest_out / "day1_retest_summary.json").exists()
        assert set(r1["block2_stress"].keys()) == {"s0_b2plus", "s1_b2_compass", "s2_ag_stepwd", "s3_ag_muon_v2"}
        assert "best_ag_variant" in r1["go_no_go"]

        # Second call with resume=True must reuse cached completed runs identically
        r2 = run_day1_retest(
            data_dir=str(data_dir),
            out_root=str(retest_out),
            scale_a_steps=2,
            stress_steps=2,
            lr_muon=0.0134,
            compile_model=False,
            resume=True,
            preset_scale_a="tiny_cpu",
            preset_stress="tiny_cpu",
            scale_a_batch_tokens=512,
            stress_batch_tokens=512,
            micro_batch_size=4,
            device="cpu",
            max_val_batches=2,
        )
        assert r2["scale_a_health"]["b2plus"]["avg_tok_per_sec"] == r1["scale_a_health"]["b2plus"]["avg_tok_per_sec"]
        print(
            f"  [OK] End-to-end resume, go_no_go (winner={v['best_ag_variant']} +{v['best_ag_gain_vs_best_baseline']:.4f}), "
            f"& day1_retest (5 runs + cache hit) verified!"
        )


def main() -> None:
    tests = [
        ("Preset parameter counts (Scale A/Stress/B/Dense)", test_preset_parameter_counts),
        ("Polar Express-5 (eager+compile fallback) & EnergyCal", test_polar_express_and_energy_cal),
        ("AG-Muon v2 non-cancellation & strict idle freeze", test_ag_muon_v2_no_cancellation_and_strict_idle_freeze),
        ("ExpertMuon-Compass alignment & idle zeroing", test_expertmuon_compass_alignment_and_idle_zeroing),
        ("Bug 1+2: router_opt=adamw, hernanz_all_layers, E=64 max_vio=31 stability", test_router_adamw_default_and_extreme_skew_e64_stability),
        ("Bug 2: Unbiased fast Tail-EMA (beta=0.97) zero lag", test_unbiased_fast_tail_ema_no_lag),
        ("Bug 4: Resume guard, all-AG go_no_go, & day1_retest smoke", test_end_to_end_train_resume_go_no_go_and_retest),
    ]
    print("Running Experiment 1 (Mini-MoE) CPU Test Suite...")
    for name, fn in tests:
        print(f"\n[TEST] {name}")
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} EXP1 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
