"""
Gate P0-1 & P0-2 Deterministic CPU Verification for:
  Zero-Prompt, Zero-Harness Reversible Output Control (v0.2)
  - Exp 1: Woodbury Soft-Ridge 1/(4*lambda) sharp uniform spectral bound on a two-spike synthetic spectrum + unseen orthogonal spike counterexample
  - Exp 2: Exact Fisher-NLL decomposition + two-covariance interaction law, 266,304-triple exhaustive check, 4 counterexamples, vs Qwen2.5-3B Table 1 data
  - Exp 3: Multi-Module (M=2..16) Collision: Independent Sigmoid vs Null-Slot Simplex
  - Exp 4: Prompt-End Latched Gate IBP Safety Certificate (L_inf box vs L_2 ball & enclosing L_2)
"""
from __future__ import annotations

from fractions import Fraction as F
import json
import math
from pathlib import Path
import numpy as np

RESULTS_DIR = Path(r"D:\works\projects\research\llm\research\prompt0-reversible-control\results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def exp0_causal_latch_verification() -> dict:
    # Exact binary counterexample with identical gate & target marginals across 3 protocols
    q = {
        "L": (F(2, 3), F(1, 3)),
        "H": (F(3, 4), F(1, 4)),
    }
    u0 = {
        "L": math.log(2.0),  # g_L * log(6)
        "H": math.log(3.0),  # g_H * log(6)
    }
    cases = {
        "causal_balanced": [("L", 0), ("L", 1), ("H", 0), ("H", 1)],
        "target_favorable": [("H", 0), ("H", 0), ("L", 1), ("L", 1)],
        "target_unfavorable": [("L", 0), ("L", 0), ("H", 1), ("H", 1)],
    }
    expected_ppl4 = {
        "causal_balanced": F(24),
        "target_favorable": F(16),
        "target_unfavorable": F(36),
    }
    expected_kl = 0.25 * math.log(1.5)
    expected_first_order = {
        "causal_balanced": 0.0,
        "target_favorable": -expected_kl,
        "target_unfavorable": +expected_kl,
    }

    rows = []
    max_kl_err = 0.0
    max_fo_err = 0.0
    for name, pairs in cases.items():
        assert sorted(g for g, _ in pairs) == ["H", "H", "L", "L"]
        assert sorted(y for _, y in pairs) == [0, 0, 1, 1]

        likelihood = math.prod(q[g][y] for g, y in pairs)
        ppl_fourth = F(1) / likelihood
        assert ppl_fourth == expected_ppl4[name]

        # Exact per-example NLL decomposition: p=(0.5, 0.5), u=(u0[g], 0)
        kls = []
        fos = []
        dnlls = []
        for g_lbl, y in pairs:
            q0, q1 = float(q[g_lbl][0]), float(q[g_lbl][1])
            kl_i = 0.5 * math.log(0.5 / q0) + 0.5 * math.log(0.5 / q1)
            # (p - e_y)^T u = (0.5 - (1 if y==0 else 0)) * u0[g]
            fo_i = (0.5 - (1.0 if y == 0 else 0.0)) * u0[g_lbl]
            dnll_i = -math.log(q0 if y == 0 else q1) - math.log(2.0)
            assert abs(dnll_i - (fo_i + kl_i)) <= 1e-14
            kls.append(kl_i)
            fos.append(fo_i)
            dnlls.append(dnll_i)

        mean_kl = float(np.mean(kls))
        mean_fo = float(np.mean(fos))
        mean_dnll = float(np.mean(dnlls))
        kl_err = abs(mean_kl - expected_kl)
        fo_err = abs(mean_fo - expected_first_order[name])
        max_kl_err = max(max_kl_err, kl_err)
        max_fo_err = max(max_fo_err, fo_err)
        assert kl_err <= 1e-14 and fo_err <= 1e-14
        assert abs(mean_dnll - (mean_fo + mean_kl)) <= 1e-14

        ppl_val = float(ppl_fourth) ** 0.25
        rows.append({
            "protocol": name,
            "ppl_fourth_exact": str(ppl_fourth),
            "ppl": ppl_val,
            "delta_ppl": ppl_val - 2.0,
            "mean_kl": mean_kl,
            "mean_first_order": mean_fo,
            "mean_delta_nll": mean_dnll,
        })

    # Exhaustive finite structural causal truncation check: lengths 1..8, 0 <= p <= t <= n -> 18,942 checks
    def prefix_latch(seq: tuple[int, ...], p: int) -> tuple[int, ...]:
        return seq[:p]

    trunc_checks = 0
    trunc_failures = 0
    for n in range(1, 9):
        for bits in range(1 << n):
            seq = tuple((bits >> k) & 1 for k in range(n))
            for p in range(n + 1):
                base_gate = prefix_latch(seq, p)
                for t in range(p, n + 1):
                    if prefix_latch(seq[:t], p) != base_gate:
                        trunc_failures += 1
                    trunc_checks += 1
    assert trunc_checks == 18942 and trunc_failures == 0

    return {
        "common_kl_exact_formula": "0.25 * log(3/2)",
        "common_kl_value": expected_kl,
        "max_kl_err": max_kl_err,
        "max_first_order_err": max_fo_err,
        "cases": rows,
        "causal_truncation_regression": {
            "total_checks": trunc_checks,
            "failures": trunc_failures,
        },
    }


def exp1_woodbury_minimax_and_sadl() -> dict:
    rng = np.random.default_rng(42)
    D, r = 2048, 128
    # Power-law spectrum + two-spike synthetic spectrum (high-variance calibrated OOD modes)
    idx = np.arange(1, D + 1, dtype=np.float64)
    eigvals = 2.0 * (idx ** -1.15)
    eigvals[0] = 85.0  # Leading calibrated OOD spike
    eigvals[1] = 24.0  # Secondary calibrated OOD spike
    s_r_plus_1 = float(eigvals[r])

    # Shared dialogue subspace: random unit vectors overlapping top-r with realistic ~88% overlap
    # Construct dialogue energy distribution across eigenmodes
    dialogue_weights = np.zeros(D, dtype=np.float64)
    dialogue_weights[:r] = 0.88 * (np.arange(1, r + 1) ** -0.8)
    dialogue_weights[:r] *= 0.88 / dialogue_weights[:r].sum()
    dialogue_weights[r:] = 0.12 / (D - r)

    # Random rank-8 adapter A rows (unit-norm rows)
    rank_lora = 8
    A = rng.standard_normal((rank_lora, D))
    A /= np.linalg.norm(A, axis=1, keepdims=True)

    lambdas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e9]  # 1e9 = hard AlphaEdit nullspace limit
    sweep = []
    max_minimax_violation = 0.0

    for lam in lambdas:
        # P_lam eigenvalues on top-r: d_i = 1 / (1 + lam * eigvals[i]), and 1 on tail
        d = np.ones(D, dtype=np.float64)
        d[:r] = 1.0 / (1.0 + lam * eigvals[:r])

        # Exact minimax check on top-r modes: eigvals[i] * d[i]^2 <= 1/(4*lam)
        damped_ood_modes = eigvals[:r] * (d[:r] ** 2)
        worst_mode = float(np.max(damped_ood_modes))
        bound = 1.0 / (4.0 * lam)
        violation = max(0.0, worst_mode - bound)
        max_minimax_violation = max(max_minimax_violation, violation)

        # Total OOD trace energy Tr(P_lam Sigma P_lam) vs raw Tr(Sigma)
        ood_energy_raw = float(np.sum(eigvals))
        ood_energy_damped = float(np.sum(eigvals * (d ** 2)))
        ood_topr_raw = float(np.sum(eigvals[:r]))
        ood_topr_damped = float(np.sum(eigvals[:r] * (d[:r] ** 2)))

        # Shared dialogue subspace energy retained
        dlg_retained = float(np.sum(dialogue_weights * (d ** 2)))

        # Effective rank (Roy-Vetterli) of damped covariance
        p_spec = (eigvals * (d ** 2))
        p_spec = p_spec / np.sum(p_spec)
        erank = float(np.exp(-np.sum(p_spec * np.log(p_spec + 1e-30))))

        # Calibrated spectral bound across full D modes: max(1/(4*lam), s_{r+1})
        calibrated_full_bound = max(bound, s_r_plus_1)
        worst_all_mode = float(np.max(eigvals * (d ** 2)))
        assert worst_all_mode <= calibrated_full_bound + 1e-15

        # Adapter-output energy inequality using rank-8 adapter A:
        # E||A P_lam x||_2^2 = tr(A P_lam Sigma P_lam A^T) <= ||A||_F^2 * max(1/(4*lam), s_{r+1})
        col_norm_sq = np.sum(A ** 2, axis=0)  # ||A u_i||_2^2 in eigenbasis
        adapter_out_energy = float(np.sum(eigvals * (d ** 2) * col_norm_sq))
        a_frob_sq = float(np.sum(A ** 2))
        adapter_out_bound = a_frob_sq * calibrated_full_bound
        if lam < 1e8:
            assert adapter_out_energy <= adapter_out_bound + 1e-12 * (1.0 + abs(adapter_out_energy) + abs(adapter_out_bound))

        sweep.append({
            "lambda": lam if lam < 1e8 else "inf_hard_proj",
            "worst_topr_mode_energy": worst_mode,
            "minimax_bound_1_over_4lam": bound,
            "calibrated_full_bound": calibrated_full_bound,
            "worst_all_mode_energy": worst_all_mode,
            "adapter_out_energy": adapter_out_energy,
            "adapter_out_bound": adapter_out_bound,
            "adapter_bound_satisfied": bool(adapter_out_energy <= adapter_out_bound + 1e-12 * (1.0 + abs(adapter_out_energy) + abs(adapter_out_bound))),
            "bound_satisfied": bool(worst_mode <= bound + 1e-15),
            "ood_topr_reduction_x": ood_topr_raw / max(ood_topr_damped, 1e-15),
            "ood_total_reduction_x": ood_energy_raw / max(ood_energy_damped, 1e-15),
            "dialogue_energy_retained_pct": 100.0 * dlg_retained,
            "damped_erank": erank,
        })

    # Calibration row-duplication invariance check for normalized Sigma = (1/N) X^T X
    X_cal = rng.standard_normal((64, 16))
    X_dup = np.vstack([X_cal, X_cal])
    Sig1 = (X_cal.T @ X_cal) / X_cal.shape[0]
    Sig2 = (X_dup.T @ X_dup) / X_dup.shape[0]
    cov_dup_err = float(np.linalg.norm(Sig1 - Sig2, ord="fro"))
    def build_P(X_mat: np.ndarray, lam_v: float = 2.0, r_sub: int = 8) -> np.ndarray:
        Xn = X_mat / math.sqrt(X_mat.shape[0])
        _, S_v, Vh_v = np.linalg.svd(Xn, full_matrices=False)
        Vr = Vh_v[:r_sub, :]
        s2 = S_v[:r_sub] ** 2
        sh = (lam_v * s2) / (1.0 + lam_v * s2)
        return np.eye(X_mat.shape[1]) - (Vr.T * sh) @ Vr
    P1 = build_P(X_cal)
    P2 = build_P(X_dup)
    proj_dup_err = float(np.linalg.norm(P1 - P2, ord="fro"))
    assert cov_dup_err <= 1e-12 and proj_dup_err <= 1e-12

    # Explicit spectral counterexample: unseen orthogonal spike tau * v v^T (v perp U_r) at lam=2.0
    lam_ce = 2.0
    tau_unseen = 100.0
    d_ce = np.ones(D, dtype=np.float64)
    d_ce[:r] = 1.0 / (1.0 + lam_ce * eigvals[:r])
    v_orth = np.zeros(D, dtype=np.float64)
    v_orth[r] = 1.0  # unit vector strictly orthogonal to U_r
    p_v = d_ce * v_orth
    retained_unseen_energy = float(tau_unseen * np.dot(p_v, p_v))
    assert abs(retained_unseen_energy - tau_unseen) <= 1e-12

    return {
        "D": D,
        "r": r,
        "s_r_plus_1": s_r_plus_1,
        "spikes": [float(eigvals[0]), float(eigvals[1])],
        "max_minimax_violation": max_minimax_violation,
        "unseen_orthogonal_spike_counterexample": {
            "lambda": lam_ce,
            "spike_tau": tau_unseen,
            "retained_energy": retained_unseen_energy,
            "abs_error_vs_tau": abs(retained_unseen_energy - tau_unseen),
        },
        "row_duplication_invariance": {
            "cov_fro_err": cov_dup_err,
            "projector_fro_err": proj_dup_err,
        },
        "sweep": sweep,
    }


def exp2_quadratic_kl_synergy() -> dict:
    raw_path = RESULTS_DIR / "results_gate_m1_unseen_2x2.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    base = data["base"]
    ab = data["ablation_2x2_mod1"]

    corpora = [
        ("wikitext2", "wikitext2_ppl", "wikitext2_gate"),
        ("unseen_python", "unseen_python_ppl", "unseen_python_gate"),
        ("unseen_sci", "unseen_sci_ppl", "unseen_sci_gate"),
    ]
    real_checks = []
    for name, ppl_k, gate_k in corpora:
        p0 = base[ppl_k]
        d_raw = math.log(ab["raw_noP_noG"][ppl_k] / p0)
        d_P = math.log(ab["woodbury_P_noG"][ppl_k] / p0)
        d_G = math.log(ab["gate_noP_G"][ppl_k] / p0)
        d_PG = math.log(ab["full_m1_P_G"][ppl_k] / p0)
        g_mean = ab["full_m1_P_G"][gate_k]

        # Multiplicative independence prediction: d_P * d_G / d_raw
        pred_indep = (d_P * d_G) / d_raw
        ratio_actual_to_indep = d_PG / pred_indep
        # Mean-gate quadratic prediction: g_mean^2 * d_P
        pred_g2_dP = (g_mean ** 2) * d_P
        # Implied covariance multiplier (1 + Cov / (E[g^2] E[||dz||^2]))
        # Exact stored-precision rounding sensitivity for Delta PPL ratios (distinct from statistical CIs)
        d_ppl_raw = F(str(ab["raw_noP_noG"][f"{name}_delta"]))
        d_ppl_pg = F(str(ab["full_m1_P_G"][f"{name}_delta"]))
        h_half = F(1, 20000)   # 0.00005 (independently rounded *_delta to 4 d.p.)
        h_full = F(1, 10000)   # 0.00010 (conservative: difference of two independently 4-d.p. rounded PPLs)
        ratio_ppl_exact = float(d_ppl_raw / d_ppl_pg)
        sens_h00005 = [float((d_ppl_raw - h_half) / (d_ppl_pg + h_half)), float((d_ppl_raw + h_half) / (d_ppl_pg - h_half))]
        sens_h00010 = [float((d_ppl_raw - h_full) / (d_ppl_pg + h_full)), float((d_ppl_raw + h_full) / (d_ppl_pg - h_full))]

        # Conservative rounding sensitivity interval for Table 2 interaction ratio I = (d_PG * d_R) / (d_P * d_G)
        h_r = 5e-5
        def d_bounds(px: float) -> tuple[float, float]:
            lo = math.log((px - h_r) / (p0 + h_r))
            hi = math.log((px + h_r) / (p0 - h_r))
            assert lo > 0.0 and hi > lo
            return lo, hi
        dR_lo, dR_hi = d_bounds(ab["raw_noP_noG"][ppl_k])
        dP_lo, dP_hi = d_bounds(ab["woodbury_P_noG"][ppl_k])
        dG_lo, dG_hi = d_bounds(ab["gate_noP_G"][ppl_k])
        dPG_lo, dPG_hi = d_bounds(ab["full_m1_P_G"][ppl_k])
        inter_lo = (dPG_lo * dR_lo) / (dP_hi * dG_hi)
        inter_hi = (dPG_hi * dR_hi) / (dP_lo * dG_lo)
        assert inter_lo <= ratio_actual_to_indep <= inter_hi
        if name == "wikitext2":
            assert inter_hi < 1.0
            round_cls = "below_unity"
        elif name == "unseen_python":
            assert inter_lo <= 1.0 <= inter_hi
            round_cls = "unity_included"
        else:
            assert inter_lo > 1.0
            round_cls = "above_unity"

        real_checks.append({
            "corpus": name,
            "delta_nll_raw": d_raw,
            "delta_nll_P": d_P,
            "delta_nll_G": d_G,
            "delta_nll_PG_actual": d_PG,
            "pred_multiplicative_indep": pred_indep,
            "ratio_actual_over_indep": ratio_actual_to_indep,
            "interaction_rounding_interval_h5e5": [inter_lo, inter_hi],
            "interaction_rounding_classification": round_cls,
            "within_2x": bool(0.5 <= ratio_actual_to_indep <= 2.0),
            "mean_gate": g_mean,
            "pred_g_mean_sq_times_dP": pred_g2_dP,
            "total_reduction_x": d_raw / d_PG,
            "delta_ppl_reduction_x": ratio_ppl_exact,
            "delta_ppl_rounding_sens_h00005": sens_h00005,
            "delta_ppl_rounding_sens_h00010": sens_h00010,
        })

    # Synthetic heavy-tail Student-t covariance coupling verification
    # Shows how shared latent outlier scale s ~ heavy-tail induces positive Cov(g^2, ||dz||^2)
    rng = np.random.default_rng(123)
    N = 50000
    heavy_tail_results = []
    for nu in [2.5, 4.0, 10.0, 100.0]:
        # Latent scale factor (shared between OOD activation norm and gate pre-activation)
        z_norm = rng.standard_normal(N)
        chi2 = rng.chisquare(df=nu, size=N)
        scale = np.sqrt(nu / chi2)  # Heavy-tail multiplier
        # Norm squared of projected perturbation ||J dW P_lam x||^2
        dz_sq = (0.04 * (scale ** 2)) * (rng.chisquare(df=4, size=N) / 4.0)
        # Gate pre-activation correlated with outlier norm (e.g. scientific jargon outlier)
        logit = -2.4 + 0.65 * np.log1p(scale ** 2) + 0.4 * z_norm
        g = 1.0 / (1.0 + np.exp(-logit))
        g_sq = g ** 2

        e_prod = float(np.mean(g_sq * dz_sq))
        e_indep = float(np.mean(g_sq) * np.mean(dz_sq))
        cov_term = float(np.cov(g_sq, dz_sq, ddof=0)[0, 1])
        heavy_tail_results.append({
            "student_t_nu": nu,
            "E_g2_dz2": e_prod,
            "E_g2_times_E_dz2": e_indep,
            "Cov_g2_dz2": cov_term,
            "identity_err": abs(e_prod - (e_indep + cov_term)),
            "cov_multiplier": e_prod / e_indep,
            "cov_share_pct": 100.0 * cov_term / e_prod,
        })

    # Deterministic two-covariance interaction counterexamples (falsifies single-covariance attribution)
    ce_cases = [
        ("balanced_positive", [1, 4], [2, 8], [1, 4]),
        ("projected_independent", [1, 4], [2, 8], [2, 2]),
        ("both_positive_below_one", [1, 4], [2, 8], [2, 4]),
        ("both_positive_above_one", [1, 4], [4, 8], [1, 6]),
    ]
    interaction_counterexamples = []
    max_ce_err = 0.0
    for name, a_raw, b_raw, c_raw in ce_cases:
        a = np.asarray(a_raw, dtype=np.float64) / 4.0
        b = np.asarray(b_raw, dtype=np.float64)
        c = np.asarray(c_raw, dtype=np.float64)
        A, B, C = float(a.mean()), float(b.mean()), float(c.mean())
        AB, AC = float((a * b).mean()), float((a * c).mean())
        cov_raw = AB - A * B
        cov_proj = AC - A * C
        k_raw = cov_raw / (A * B)
        k_proj = cov_proj / (A * C)
        observed = AC * B / (AB * C)
        corrected = (1.0 + k_proj) / (1.0 + k_raw)
        err = abs(observed - corrected)
        max_ce_err = max(max_ce_err, err)
        assert err <= 1e-14
        interaction_counterexamples.append({
            "case": name,
            "cov_raw": cov_raw,
            "cov_projected": cov_proj,
            "kappa_raw": k_raw,
            "kappa_projected": k_proj,
            "interaction_ratio": observed,
            "corrected_ratio": corrected,
            "identity_error": err,
        })

    # Exhaustive integer-triple check over lengths 1..3 with entries in {0, 1, 2, 3} (266,304 triples)
    # Also separately checks normalized kappa domain (E[a],E[b],E[c] > 0) and quotient domain (also E[ab] > 0)
    total_triples = 0
    identity_failures = 0
    bicond_failures = 0
    kappa_domain_count = 0
    kappa_domain_failures = 0
    quotient_domain_count = 0
    quotient_domain_failures = 0
    for n_len in (1, 2, 3):
        grid = np.indices((4,) * n_len, dtype=np.int64).reshape(n_len, -1).T  # [4^n, n]
        m = grid.shape[0]
        sums = grid.sum(axis=1)  # [m]
        dots = grid @ grid.T  # [m, m], dots[i, j] = dot(grid[i], grid[j])
        for i in range(m):
            sa = int(sums[i])
            dab = dots[i][:, None]   # [m, 1] over b
            dac = dots[i][None, :]   # [1, m] over c
            sb = sums[:, None]       # [m, 1]
            sc = sums[None, :]       # [1, m]
            cov_ac = n_len * dac - sa * sc
            cov_ab = n_len * dab - sa * sb
            lhs = n_len * (dac * sb - dab * sc)
            rhs = cov_ac * sb - cov_ab * sc
            identity_failures += int(np.count_nonzero(lhs != rhs))
            eq_l = (dac * sb == dab * sc)
            eq_r = (cov_ac * sb == cov_ab * sc)
            bicond_failures += int(np.count_nonzero(eq_l != eq_r))
            total_triples += m * m

            if sa > 0:
                mask_k = (sb > 0) & (sc > 0)
                if np.any(mask_k):
                    kappa_domain_count += int(np.count_nonzero(mask_k))
                    # Exact float check of kappa_P == kappa_R <-> dac*sb == dab*sc on positive-marginal domain
                    sb_k = np.broadcast_to(sb, (m, m))[mask_k].astype(np.float64)
                    sc_k = np.broadcast_to(sc, (m, m))[mask_k].astype(np.float64)
                    dab_k = np.broadcast_to(dab, (m, m))[mask_k].astype(np.float64)
                    dac_k = np.broadcast_to(dac, (m, m))[mask_k].astype(np.float64)
                    kp_k = (n_len * dac_k - sa * sc_k) / (sa * sc_k)
                    kr_k = (n_len * dab_k - sa * sb_k) / (sa * sb_k)
                    # Exact rational equivalence checked via integer equality + float tolerance
                    eq_k_int = (dac * sb == dab * sc)[mask_k]
                    eq_k_flt = np.abs(kp_k - kr_k) <= 1e-12
                    kappa_domain_failures += int(np.count_nonzero(eq_k_int != eq_k_flt))

                mask_q = mask_k & (dab > 0)
                if np.any(mask_q):
                    quotient_domain_count += int(np.count_nonzero(mask_q))
                    sb_q = np.broadcast_to(sb, (m, m))[mask_q].astype(np.float64)
                    sc_q = np.broadcast_to(sc, (m, m))[mask_q].astype(np.float64)
                    dab_q = np.broadcast_to(dab, (m, m))[mask_q].astype(np.float64)
                    dac_q = np.broadcast_to(dac, (m, m))[mask_q].astype(np.float64)
                    obs_q = (dac_q * sb_q) / (dab_q * sc_q)
                    kp_q = (n_len * dac_q - sa * sc_q) / (sa * sc_q)
                    kr_q = (n_len * dab_q - sa * sb_q) / (sa * sb_q)
                    pred_q = (1.0 + kp_q) / (1.0 + kr_q)
                    quotient_domain_failures += int(np.count_nonzero(np.abs(obs_q - pred_q) > 1e-12 * (1.0 + np.abs(obs_q))))
    assert total_triples == 266304
    assert identity_failures == 0 and bicond_failures == 0
    assert kappa_domain_failures == 0 and quotient_domain_failures == 0

    # Explicit degenerate domain example: a=(1,0), b=(0,1), c=(1,0) -> E[a]=E[b]=E[c]=1/2, E[ab]=0, kappa_R=-1, kappa_P=1
    a_deg = np.array([1.0, 0.0])
    b_deg = np.array([0.0, 1.0])
    c_deg = np.array([1.0, 0.0])
    e_a, e_b, e_c = float(a_deg.mean()), float(b_deg.mean()), float(c_deg.mean())
    e_ab, e_ac = float((a_deg * b_deg).mean()), float((a_deg * c_deg).mean())
    kr_deg = (e_ab - e_a * e_b) / (e_a * e_b)
    kp_deg = (e_ac - e_a * e_c) / (e_a * e_c)
    assert e_ab == 0.0 and kr_deg == -1.0 and kp_deg == 1.0
    degenerate_domain_example = {
        "a": [1, 0], "b": [0, 1], "c": [1, 0],
        "E_a": e_a, "E_b": e_b, "E_c": e_c, "E_ab": e_ab,
        "kappa_R": kr_deg, "kappa_P": kp_deg,
        "quotient_defined": False,
    }

    # Historical evaluation reconciliation between Table 1 (results_gate_m1_unseen_2x2.json) and Table 3 (results_gate_m1.json)
    m1_path = RESULTS_DIR / "results_gate_m1.json"
    m1_data = json.loads(m1_path.read_text(encoding="utf-8"))
    t1_comb = F(str(ab["full_m1_P_G"]["wikitext2_delta"]))
    t3_comb = F(str(m1_data["mod1_concise"]["m1_gated_ppl_delta"]))
    comb_diff = t1_comb - t3_comb
    assert comb_diff == F(49, 10000)
    assert comb_diff / t1_comb == F(7, 2)  # exact 3.5x
    historical_reconciliation = {
        "wikitext2_frozen_ppl_t1": float(base["wikitext2_ppl"]),
        "wikitext2_frozen_ppl_t3": float(m1_data["base"]["ood_ppl"]),
        "proj_only_delta_t1": float(ab["woodbury_P_noG"]["wikitext2_delta"]),
        "proj_only_delta_t3": float(m1_data["mod1_concise"]["woodbury_ungated_ppl_delta"]),
        "combined_delta_t1": float(t1_comb),
        "combined_delta_t3": float(t3_comb),
        "combined_delta_diff_exact": str(comb_diff),
        "combined_delta_diff_ppl": float(comb_diff),
        "combined_diff_over_t1_mag_x": float(comb_diff / t1_comb),
        "mean_gate_t1": float(ab["full_m1_P_G"]["wikitext2_gate"]),
        "mean_gate_t3": float(m1_data["mod1_concise"]["m1_gated_ood_mean_gate"]),
        "style_pct_t1": float(ab["full_m1_P_G"]["style1_concise_pct"]),
        "style_pct_t3": float(m1_data["mod1_concise"]["m1_gated_chat_styles"]["style1_concise_pct"]),
    }

    # Deterministic float64 softmax exact Fisher-NLL decomposition & osc(u)^3 / 6 Taylor remainder check
    rng_sm = np.random.default_rng(2026)
    max_decomp_err = 0.0
    max_rem_violation = 0.0
    n_sm_trials = 0
    for V in (8, 64, 256):
        for scale_u in (0.01, 0.1, 0.5, 1.0):
            for _ in range(150):
                z = rng_sm.standard_normal(V)
                u = rng_sm.standard_normal(V) * scale_u
                y = int(rng_sm.integers(0, V))
                # Stable softmax & log-softmax
                z_s = z - np.max(z)
                lse_z = math.log(float(np.sum(np.exp(z_s)))) + float(np.max(z))
                p = np.exp(z - lse_z)
                zu = z + u
                zu_s = zu - np.max(zu)
                lse_zu = math.log(float(np.sum(np.exp(zu_s)))) + float(np.max(zu))
                q = np.exp(zu - lse_zu)

                delta_nll = (lse_zu - zu[y]) - (lse_z - z[y])
                first_order = float(np.dot(p, u) - u[y])
                kl_pq = float(np.sum(p * ((z - lse_z) - (zu - lse_zu))))
                decomp_err = abs(delta_nll - (first_order + kl_pq))
                max_decomp_err = max(max_decomp_err, decomp_err)

                # Quadratic Fisher term: 0.5 * u^T (diag(p) - p p^T) u = 0.5 * Var_p(u)
                mean_u = float(np.dot(p, u))
                quad_fisher = 0.5 * float(np.dot(p, (u - mean_u) ** 2))
                rem = abs(kl_pq - quad_fisher)
                osc_u = float(np.max(u) - np.min(u))
                rem_bound = (osc_u ** 3) / 6.0
                max_rem_violation = max(max_rem_violation, max(0.0, rem - rem_bound))
                n_sm_trials += 1
    assert max_decomp_err <= 1e-12
    assert max_rem_violation <= 1e-12

    # Exact rational 2-layer sequential gate counterexample (P6-6e)
    def u_seq(g_f: F, alpha_f: F) -> F:
        return (1 + g_f * alpha_f) ** 2 - 1

    g_f = F(1, 2)
    ar_f, ap_f = F(1), F(1, 2)
    raw_f = u_seq(F(1), ar_f)
    proj_f = u_seq(F(1), ap_f)
    gated_f = u_seq(g_f, ar_f)
    full_f = u_seq(g_f, ap_f)
    res_g_f = gated_f - g_f * raw_f
    res_pg_f = full_f - g_f * proj_f
    actual_q_f = (full_f * raw_f / (proj_f * gated_f)) ** 2
    surr_q_f = ((g_f * proj_f) * raw_f / (proj_f * (g_f * raw_f))) ** 2
    assert raw_f == F(3) and proj_f == F(5, 4) and gated_f == F(5, 4) and full_f == F(9, 16)
    assert res_g_f == -F(1, 4) and res_pg_f == -F(1, 16)
    assert surr_q_f == F(1) and actual_q_f == F(729, 625)

    multilayer_counterexample = {
        "layers": 2,
        "gate": float(g_f),
        "raw_perturbation": str(raw_f),
        "projected_perturbation": str(proj_f),
        "gated_perturbation": str(gated_f),
        "projected_gated_perturbation": str(full_f),
        "raw_residual": str(res_g_f),
        "projected_residual": str(res_pg_f),
        "surrogate_interaction": str(surr_q_f),
        "actual_quadratic_interaction": float(actual_q_f),
        "actual_exact": str(actual_q_f),
    }

    # Exhaustive 9,520 integer configurations for P6-6e cleared-denominator identity
    seq_configs = 0
    seq_failures = 0
    for d_i in range(1, 33):
        for n_i in range(d_i + 1):
            for a_i in range(-8, 9):
                lhs = ((d_i + n_i * a_i) ** 2 - d_i * d_i) - n_i * d_i * ((1 + a_i) ** 2 - 1)
                rhs = n_i * (n_i - d_i) * (a_i * a_i)
                if lhs != rhs:
                    seq_failures += 1
                seq_configs += 1
    assert seq_configs == 9520 and seq_failures == 0

    # Deterministic float64 multilayer stress suite (6,000 trials, rng(2027))
    rng_ml = np.random.default_rng(2027)
    D_ml, V_ml, r_ad = 16, 32, 4
    # Fixed Woodbury soft-ridge operator P_ml (lam=2.0 on leading 4 modes)
    U_ml, _ = np.linalg.qr(rng_ml.standard_normal((D_ml, 4)))
    s_ml = np.array([12.0, 5.0, 2.0, 0.8], dtype=np.float64)
    P_ml = np.eye(D_ml) - U_ml @ np.diag((2.0 * s_ml) / (1.0 + 2.0 * s_ml)) @ U_ml.T
    W_head = rng_ml.standard_normal((V_ml, D_ml)) / math.sqrt(D_ml)

    def nll_and_probs(logits: np.ndarray, y: int) -> tuple[float, np.ndarray]:
        m_val = float(np.max(logits))
        ex = np.exp(logits - m_val)
        s_ex = float(np.sum(ex))
        lse = math.log(s_ex) + m_val
        return lse - float(logits[y]), ex / s_ex

    def osc(vec: np.ndarray) -> float:
        return float(np.max(vec) - np.min(vec))

    def scaled_tol(lhs: float, rhs: float) -> float:
        return 1e-12 * (1.0 + abs(lhs) + abs(rhs))

    ml_total_trials = 0
    ml_nonfinite = 0
    ml_single_layer_max_res = 0.0
    ml_endpoint_max_res = 0.0
    ml_interior_max_res_norm = 0.0
    ml_arch_nll_violations = 0
    ml_per_cond_violations = 0
    ml_inter_bound_violations = 0
    ml_sign_cert_applicable = 0
    ml_sign_cert_errors = 0

    for depth in (1, 2, 4, 8):
        for op_scale in (0.01, 0.1, 0.3):
            for g_val in (0.0, 0.25, 0.5, 0.75, 1.0):
                # Run 100 matched trials per (depth, op_scale, g_val) config
                deltas = {k: [] for k in ("R", "P", "G", "PG")}
                quads = {k: [] for k in ("R", "P", "G", "PG")}
                first_ord = {k: [] for k in ("R", "P", "G", "PG")}
                osc3 = {k: [] for k in ("R", "P", "G", "PG")}
                osc_r = {k: [] for k in ("R", "P", "G", "PG")}

                for _ in range(100):
                    h0 = rng_ml.standard_normal(D_ml)
                    y_tok = int(rng_ml.integers(0, V_ml))
                    # Build depth rank-4 adapters normalized to op_scale
                    mats = []
                    for _k in range(depth):
                        Bk = rng_ml.standard_normal((D_ml, r_ad))
                        Ak = rng_ml.standard_normal((r_ad, D_ml))
                        Mk = Bk @ Ak
                        sn = float(np.linalg.norm(Mk, ord=2))
                        mats.append(Mk * (op_scale / max(sn, 1e-12)))

                    def run_stack(g_cur: float, use_P: bool) -> np.ndarray:
                        h = h0.copy()
                        for Mk in mats:
                            step = Mk @ (P_ml @ h) if use_P else (Mk @ h)
                            h = h + g_cur * step
                        return W_head @ h

                    z0 = W_head @ h0
                    zR = run_stack(1.0, False)
                    zP = run_stack(1.0, True)
                    zG = run_stack(g_val, False)
                    zPG = run_stack(g_val, True)

                    uR = zR - z0
                    uP = zP - z0
                    uG = zG - z0
                    uPG = zPG - z0
                    tuR, tuP = uR, uP
                    tuG, tuPG = g_val * uR, g_val * uP
                    rG = uG - tuG
                    rPG = uPG - tuPG

                    if not all(np.all(np.isfinite(arr)) for arr in (z0, zR, zP, zG, zPG)):
                        ml_nonfinite += 1

                    max_comp_r = float(max(np.max(np.abs(rG)), np.max(np.abs(rPG))))
                    if depth == 1:
                        ml_single_layer_max_res = max(ml_single_layer_max_res, max_comp_r)
                    if g_val in (0.0, 1.0):
                        ml_endpoint_max_res = max(ml_endpoint_max_res, max_comp_r)
                    if depth >= 2 and 0.0 < g_val < 1.0:
                        ml_interior_max_res_norm = max(ml_interior_max_res_norm, float(np.linalg.norm(rG)), float(np.linalg.norm(rPG)))

                    l0, p0 = nll_and_probs(z0, y_tok)
                    conds = [
                        ("R", uR, tuR, np.zeros(V_ml)),
                        ("P", uP, tuP, np.zeros(V_ml)),
                        ("G", uG, tuG, rG),
                        ("PG", uPG, tuPG, rPG),
                    ]
                    for key, u_act, u_til, r_vec in conds:
                        l_act, _ = nll_and_probs(z0 + u_act, y_tok)
                        l_til, _ = nll_and_probs(z0 + u_til, y_tok)
                        # Check global architectural NLL inequality: |l(z0+u_act) - l(z0+u_til)| <= osc(r_vec)
                        diff_arch = abs(l_act - l_til)
                        rhs_arch = osc(r_vec)
                        if diff_arch > rhs_arch + scaled_tol(diff_arch, rhs_arch):
                            ml_arch_nll_violations += 1

                        d_nll = l_act - l0
                        mu_u = float(np.dot(p0, u_til))
                        q_val = 0.5 * float(np.dot(p0, (u_til - mu_u) ** 2))
                        fo_val = mu_u - float(u_til[y_tok])
                        deltas[key].append(d_nll)
                        quads[key].append(q_val)
                        first_ord[key].append(fo_val)
                        osc3[key].append((osc(u_til) ** 3) / 6.0)
                        osc_r[key].append(rhs_arch)
                    ml_total_trials += 1

                # Corpus-level (100 matched tokens) per-condition and interaction-error verification
                Q = {k: float(np.mean(quads[k])) for k in ("R", "P", "G", "PG")}
                Del = {k: float(np.mean(deltas[k])) for k in ("R", "P", "G", "PG")}
                B = {
                    k: abs(float(np.mean(first_ord[k]))) + float(np.mean(osc3[k])) + float(np.mean(osc_r[k]))
                    for k in ("R", "P", "G", "PG")
                }
                for k in ("R", "P", "G", "PG"):
                    lhs_c = abs(Del[k] - Q[k])
                    if lhs_c > B[k] + scaled_tol(lhs_c, B[k]):
                        ml_per_cond_violations += 1
                D_del = Del["PG"] * Del["R"] - Del["P"] * Del["G"]
                D_q = Q["PG"] * Q["R"] - Q["P"] * Q["G"]
                B_int = (
                    Q["PG"] * B["R"] + Q["R"] * B["PG"] + B["PG"] * B["R"]
                    + Q["P"] * B["G"] + Q["G"] * B["P"] + B["P"] * B["G"]
                )
                lhs_i = abs(D_del - D_q)
                if lhs_i > B_int + scaled_tol(lhs_i, B_int):
                    ml_inter_bound_violations += 1
                if abs(D_q) > B_int:
                    ml_sign_cert_applicable += 1
                    if (D_del > 0) != (D_q > 0):
                        ml_sign_cert_errors += 1

    assert ml_total_trials == 6000 and ml_nonfinite == 0
    assert ml_single_layer_max_res <= 1e-12
    assert ml_endpoint_max_res <= 1e-12
    assert ml_interior_max_res_norm > 1e-6
    assert ml_arch_nll_violations == 0
    assert ml_per_cond_violations == 0
    assert ml_inter_bound_violations == 0
    assert ml_sign_cert_errors == 0

    multilayer_stress_suite = {
        "total_trials": ml_total_trials,
        "configs_evaluated": 60,
        "nonfinite_outputs": ml_nonfinite,
        "single_layer_max_abs_residual": ml_single_layer_max_res,
        "endpoint_max_abs_residual": ml_endpoint_max_res,
        "interior_multilayer_max_residual_norm": ml_interior_max_res_norm,
        "arch_nll_inequality_violations": ml_arch_nll_violations,
        "per_condition_bound_violations": ml_per_cond_violations,
        "interaction_error_bound_violations": ml_inter_bound_violations,
        "sign_certificate_applicable_configs": ml_sign_cert_applicable,
        "sign_certificate_errors": ml_sign_cert_errors,
    }

    # P6-6g/h: Non-vacuous, bidirectional constructive sign-certificate suite + causal target-mismatch reversal
    def binary_delta_nll_stable(x: float, y: int) -> float:
        h = 0.5 * x
        kl = math.log1p(2.0 * (math.sinh(0.5 * h) ** 2))
        return kl + (h if y == 1 else -h)

    def binary_delta_nll_logaddexp(x: float, y: int) -> float:
        lse = float(np.logaddexp(x, 0.0))
        return (lse - (x if y == 0 else 0.0)) - math.log(2.0)

    scales = [F(j, 1024) for j in range(1, 65)]
    gate_pairs = [
        ("A", F(1, 4), F(3, 4), F(13, 25), -1),
        ("B", F(3, 4), F(1, 4), F(37, 25), +1),
    ]
    balanced_targets = ((0, 1), (0, 1))
    shifted_targets = ((1, 1), (0, 0))

    bal_total = 0
    bal_neg_cert = 0
    bal_pos_cert = 0
    bal_errors = 0
    bal_nonfinite = 0
    max_nll_method_diff = 0.0
    min_norm_margin_exact = None

    for t_sc in scales:
        K = (t_sc * t_sc) / 8
        for assign_name, g1, g2, exp_ratio, exp_sign in gate_pairs:
            # 4 examples: (prefix 1, y0), (prefix 1, y1), (prefix 2, y2), (prefix 2, y3)
            # Raw gains = (1, 1); projected gains = (1/2, 1/4)
            ex_R = [(t_sc, balanced_targets[0][0]), (t_sc, balanced_targets[0][1]),
                    (t_sc, balanced_targets[1][0]), (t_sc, balanced_targets[1][1])]
            ex_P = [(t_sc / 2, balanced_targets[0][0]), (t_sc / 2, balanced_targets[0][1]),
                    (t_sc / 4, balanced_targets[1][0]), (t_sc / 4, balanced_targets[1][1])]
            ex_G = [(g1 * t_sc, balanced_targets[0][0]), (g1 * t_sc, balanced_targets[0][1]),
                    (g2 * t_sc, balanced_targets[1][0]), (g2 * t_sc, balanced_targets[1][1])]
            ex_PG = [(g1 * t_sc / 2, balanced_targets[0][0]), (g1 * t_sc / 2, balanced_targets[0][1]),
                     (g2 * t_sc / 4, balanced_targets[1][0]), (g2 * t_sc / 4, balanced_targets[1][1])]

            def eval_cond(exs):
                Q_c = sum(x * x for x, _ in exs) / (4 * 8)
                L_c = sum((F(1, 2) if y == 1 else -F(1, 2)) * x for x, y in exs) / 4
                B_c = abs(L_c) + sum(abs(x) ** 3 for x, _ in exs) / (4 * 6)
                dn_st = [binary_delta_nll_stable(float(x), y) for x, y in exs]
                dn_la = [binary_delta_nll_logaddexp(float(x), y) for x, y in exs]
                diff_m = max(abs(a - b) for a, b in zip(dn_st, dn_la))
                return Q_c, B_c, float(np.mean(dn_st)), diff_m, all(math.isfinite(v) for v in dn_st)

            Q_R, B_R, D_R, dmR, fR = eval_cond(ex_R)
            Q_P, B_P, D_P, dmP, fP = eval_cond(ex_P)
            Q_G, B_G, D_G, dmG, fG = eval_cond(ex_G)
            Q_PG, B_PG, D_PG, dmPG, fPG = eval_cond(ex_PG)
            max_nll_method_diff = max(max_nll_method_diff, dmR, dmP, dmG, dmPG)
            if not (fR and fP and fG and fPG):
                bal_nonfinite += 1

            assert (Q_PG * Q_R) / (Q_P * Q_G) == exp_ratio
            assert all(12 * Bx <= Qx for Bx, Qx in ((B_R, Q_R), (B_P, Q_P), (B_G, Q_G), (B_PG, Q_PG)))
            D_Q = Q_PG * Q_R - Q_P * Q_G
            B_int = Q_PG * B_R + Q_R * B_PG + B_PG * B_R + Q_P * B_G + Q_G * B_P + B_P * B_G
            assert B_int <= F(775, 36864) * K * K
            assert abs(D_Q) == F(864, 36864) * K * K
            assert abs(D_Q) > B_int
            norm_margin = (abs(D_Q) - B_int) / (K * K)
            assert norm_margin >= F(89, 36864)
            if min_norm_margin_exact is None or norm_margin < min_norm_margin_exact:
                min_norm_margin_exact = norm_margin

            D_delta = D_PG * D_R - D_P * D_G
            if exp_sign < 0:
                if not (D_Q < 0 and D_delta < 0):
                    bal_errors += 1
                bal_neg_cert += 1
            else:
                if not (D_Q > 0 and D_delta > 0):
                    bal_errors += 1
                bal_pos_cert += 1
            bal_total += 1

    # Causal target-mismatch reversal counterexample (Assignment A, shifted targets)
    rev_total = 0
    rev_confirmed = 0
    rev_cert_errors = 0
    for t_sc in scales:
        g1, g2 = F(1, 4), F(3, 4)
        ex_R = [(t_sc, shifted_targets[0][0]), (t_sc, shifted_targets[0][1]),
                (t_sc, shifted_targets[1][0]), (t_sc, shifted_targets[1][1])]
        ex_P = [(t_sc / 2, shifted_targets[0][0]), (t_sc / 2, shifted_targets[0][1]),
                (t_sc / 4, shifted_targets[1][0]), (t_sc / 4, shifted_targets[1][1])]
        ex_G = [(g1 * t_sc, shifted_targets[0][0]), (g1 * t_sc, shifted_targets[0][1]),
                (g2 * t_sc, shifted_targets[1][0]), (g2 * t_sc, shifted_targets[1][1])]
        ex_PG = [(g1 * t_sc / 2, shifted_targets[0][0]), (g1 * t_sc / 2, shifted_targets[0][1]),
                 (g2 * t_sc / 4, shifted_targets[1][0]), (g2 * t_sc / 4, shifted_targets[1][1])]

        def eval_cond_s(exs):
            Q_c = sum(x * x for x, _ in exs) / (4 * 8)
            L_c = sum((F(1, 2) if y == 1 else -F(1, 2)) * x for x, y in exs) / 4
            B_c = abs(L_c) + sum(abs(x) ** 3 for x, _ in exs) / (4 * 6)
            dn_st = [binary_delta_nll_stable(float(x), y) for x, y in exs]
            dn_la = [binary_delta_nll_logaddexp(float(x), y) for x, y in exs]
            diff_m = max(abs(a - b) for a, b in zip(dn_st, dn_la))
            return Q_c, B_c, float(np.mean(dn_st)), diff_m

        Q_R, B_R, D_R, dmR = eval_cond_s(ex_R)
        Q_P, B_P, D_P, dmP = eval_cond_s(ex_P)
        Q_G, B_G, D_G, dmG = eval_cond_s(ex_G)
        Q_PG, B_PG, D_PG, dmPG = eval_cond_s(ex_PG)
        max_nll_method_diff = max(max_nll_method_diff, dmR, dmP, dmG, dmPG)

        D_Q = Q_PG * Q_R - Q_P * Q_G
        B_int = Q_PG * B_R + Q_R * B_PG + B_PG * B_R + Q_P * B_G + Q_G * B_P + B_P * B_G
        D_delta = D_PG * D_R - D_P * D_G
        assert D_Q < 0 and D_delta > 0 and abs(D_Q) <= B_int
        rev_confirmed += 1
        if abs(D_Q) > B_int:
            rev_cert_errors += 1
        rev_total += 1

    assert bal_total == 128 and bal_neg_cert == 64 and bal_pos_cert == 64 and bal_errors == 0 and bal_nonfinite == 0
    assert rev_total == 64 and rev_confirmed == 64 and rev_cert_errors == 0
    assert max_nll_method_diff <= 1e-14

    binary_sign_certificate = {
        "rational_grid_size": len(scales),
        "balanced_configs": bal_total,
        "certified_negative": bal_neg_cert,
        "certified_positive": bal_pos_cert,
        "applicable_balanced_certificates": bal_neg_cert + bal_pos_cert,
        "balanced_sign_errors": bal_errors,
        "nonfinite_outputs": bal_nonfinite,
        "quadratic_ratios_exact": ["13/25", "37/25"],
        "min_guaranteed_margin_exact": "89/36864",
        "min_observed_norm_margin_exact": str(min_norm_margin_exact),
        "min_observed_norm_margin_float": float(min_norm_margin_exact),
        "target_mismatch_reversals": rev_confirmed,
        "target_mismatch_total": rev_total,
        "target_mismatch_cert_errors": rev_cert_errors,
        "max_nll_method_discrepancy": max_nll_method_diff,
    }

    # P6-6i/j: Exact observational non-identifiability of quadratic Fisher interaction (V=460)
    R_mult = (230, 0, 0, 0, 0, 230)
    Cp_mult = (257, 0, 202, 0, 1, 0)
    Cm_mult = (1, 432, 0, 27, 0, 0)

    def H_poly(m_tup: tuple[int, ...], x_val: int) -> int:
        return sum(n * (x_val ** j) for j, n in enumerate(m_tup))

    def T_var_num(m_tup: tuple[int, ...]) -> int:
        s1 = sum(n * j for j, n in enumerate(m_tup))
        s2 = sum(n * j * j for j, n in enumerate(m_tup))
        return sum(m_tup) * s2 - s1 * s1

    assert all(sum(m_tup) == 460 for m_tup in (R_mult, Cp_mult, Cm_mult))
    poly_collisions = [H_poly(Cp_mult, x_v) == H_poly(Cm_mult, x_v) for x_v in (1, 2, 8, 16)]
    assert all(poly_collisions) and len(poly_collisions) == 4
    b_int, cp_int, cm_int = map(T_var_num, (R_mult, Cp_mult, Cm_mult))
    assert (b_int, cp_int, cm_int) == (1322500, 212576, 47331)

    def cleared_contrast(c1: int, c2: int) -> int:
        return (c1 + 9 * c2) * (2 * b_int) - 10 * b_int * (c1 + c2)

    dA_int = cleared_contrast(cp_int, cm_int)
    dB_int = cleared_contrast(cm_int, cp_int)
    assert dA_int < 0 < dB_int and dA_int == -dB_int

    # Explicit V=460 logits and rank<=4 Woodbury linear adapter realization (P_lam = diag(1/2, 1/4, 1/2, 1/4), lam=2)
    def build_logit_vec(m_tup: tuple[int, ...]) -> np.ndarray:
        vals = []
        for j, count in enumerate(m_tup):
            vals.extend([4.0 * j * math.log(2.0)] * count)
        arr = np.asarray(vals, dtype=np.float64)
        assert arr.shape == (460,) and arr[0] == 0.0  # target y=0 has zero perturbation in all distributions
        return arr

    v_R = build_logit_vec(R_mult)
    v_Cp = build_logit_vec(Cp_mult)
    v_Cm = build_logit_vec(Cm_mult)

    P_4d = np.diag([0.5, 0.25, 0.5, 0.25])  # realizable with lam=2 and calibration eigvals (1/2, 3/2, 1/2, 3/2)
    x1_4d = np.array([1.0, 1.0, 0.0, 0.0])
    x2_4d = np.array([0.0, 0.0, 1.0, 1.0])
    gates_ni = (0.25, 0.75)

    def build_world(vP1: np.ndarray, vP2: np.ndarray) -> dict:
        W = np.column_stack([4.0 * vP1 - v_R, 2.0 * v_R - 4.0 * vP1, 4.0 * vP2 - v_R, 2.0 * v_R - 4.0 * vP2])
        err_r1 = float(np.max(np.abs(W @ x1_4d - v_R)))
        err_r2 = float(np.max(np.abs(W @ x2_4d - v_R)))
        err_p1 = float(np.max(np.abs(W @ (P_4d @ x1_4d) - vP1)))
        err_p2 = float(np.max(np.abs(W @ (P_4d @ x2_4d) - vP2)))
        max_w_err = max(err_r1, err_r2, err_p1, err_p2)

        def nll_uniform_y0(u_vec: np.ndarray) -> float:
            m_u = float(np.max(u_vec))
            lse = math.log(float(np.sum(np.exp(u_vec - m_u)))) + m_u
            return (lse - float(u_vec[0])) - math.log(460.0)

        def fisher_energy_uniform(u_vec: np.ndarray) -> float:
            return float(np.var(u_vec))

        # 8 matched prefix-condition NLLs: (prefix in {1,2}) x (cond in {R, P, G, PG})
        u_map = {
            (1, "R"): W @ x1_4d,
            (2, "R"): W @ x2_4d,
            (1, "P"): W @ (P_4d @ x1_4d),
            (2, "P"): W @ (P_4d @ x2_4d),
            (1, "G"): gates_ni[0] * (W @ x1_4d),
            (2, "G"): gates_ni[1] * (W @ x2_4d),
            (1, "PG"): gates_ni[0] * (W @ (P_4d @ x1_4d)),
            (2, "PG"): gates_ni[1] * (W @ (P_4d @ x2_4d)),
        }
        nlls = {k: nll_uniform_y0(u) for k, u in u_map.items()}
        # Quadratic Fisher surrogates
        q_R = 0.5 * 0.5 * (fisher_energy_uniform(u_map[(1, "R")]) + fisher_energy_uniform(u_map[(2, "R")]))
        q_P = 0.5 * 0.5 * (fisher_energy_uniform(u_map[(1, "P")]) + fisher_energy_uniform(u_map[(2, "P")]))
        q_G = 0.5 * 0.5 * (fisher_energy_uniform(u_map[(1, "G")]) + fisher_energy_uniform(u_map[(2, "G")]))
        q_PG = 0.5 * 0.5 * (fisher_energy_uniform(u_map[(1, "PG")]) + fisher_energy_uniform(u_map[(2, "PG")]))
        d_q = q_PG * q_R - q_P * q_G
        proj_energies = sorted([fisher_energy_uniform(vP1), fisher_energy_uniform(vP2)])
        return {
            "max_woodbury_realization_err": max_w_err,
            "nlls": nlls,
            "D_Q": d_q,
            "proj_fisher_marginal_sorted": proj_energies,
        }

    world_A = build_world(v_Cp, v_Cm)
    world_B = build_world(v_Cm, v_Cp)
    max_woodbury_err = max(world_A["max_woodbury_realization_err"], world_B["max_woodbury_realization_err"])
    matched_nll_diffs = [abs(world_A["nlls"][k] - world_B["nlls"][k]) for k in world_A["nlls"]]
    max_matched_nll_diff = max(matched_nll_diffs)
    marginal_fisher_diff = max(abs(a - b) for a, b in zip(world_A["proj_fisher_marginal_sorted"], world_B["proj_fisher_marginal_sorted"]))
    assert max_woodbury_err <= 1e-12
    assert len(matched_nll_diffs) == 8 and max_matched_nll_diff <= 1e-12
    assert marginal_fisher_diff <= 1e-12
    assert world_A["D_Q"] < 0.0 < world_B["D_Q"]
    assert abs(world_A["D_Q"] + world_B["D_Q"]) <= 1e-12 * (1.0 + abs(world_A["D_Q"]))

    fisher_observational_nonidentifiability = {
        "vocab_size": 460,
        "partition_collisions_verified": sum(poly_collisions),
        "integer_var_numerators": {"R": b_int, "Cp": cp_int, "Cm": cm_int},
        "cleared_contrast_A": dA_int,
        "cleared_contrast_B": dB_int,
        "antisymmetric_exact": bool(dA_int == -dB_int and dA_int < 0 < dB_int),
        "matched_prefix_condition_count": len(matched_nll_diffs),
        "max_matched_nll_diff": max_matched_nll_diff,
        "max_woodbury_realization_err": max_woodbury_err,
        "marginal_projected_fisher_diff": marginal_fisher_diff,
        "float64_DQ_A": world_A["D_Q"],
        "float64_DQ_B": world_B["D_Q"],
    }

    return {
        "real_table1_checks": real_checks,
        "all_3_corpora_within_2x": all(c["within_2x"] for c in real_checks),
        "interaction_counterexamples": interaction_counterexamples,
        "max_counterexample_err": max_ce_err,
        "exhaustive_triples_check": {
            "total_triples": total_triples,
            "identity_failures": identity_failures,
            "biconditional_failures": bicond_failures,
            "kappa_domain_count": kappa_domain_count,
            "kappa_domain_failures": kappa_domain_failures,
            "quotient_domain_count": quotient_domain_count,
            "quotient_domain_failures": quotient_domain_failures,
            "degenerate_domain_example": degenerate_domain_example,
        },
        "historical_reconciliation": historical_reconciliation,
        "softmax_fisher_check": {
            "trials": n_sm_trials,
            "max_decomposition_err": max_decomp_err,
            "max_remainder_violation": max_rem_violation,
        },
        "multilayer_counterexample": multilayer_counterexample,
        "sequential_residual_integer_check": {
            "total_configs": seq_configs,
            "failures": seq_failures,
        },
        "multilayer_stress_suite": multilayer_stress_suite,
        "binary_sign_certificate": binary_sign_certificate,
        "fisher_observational_nonidentifiability": fisher_observational_nonidentifiability,
        "heavy_tail_coupling": heavy_tail_results,
    }


def exp3_multimodule_collision() -> dict:
    rng = np.random.default_rng(7)
    D = 256
    N_trials = 2000
    Ms = [2, 4, 8, 16]
    rhos = [0.0, 0.1, 0.25, 0.5]
    rows = []

    for M in Ms:
        for rho in rhos:
            # Construct M unit-norm adapter output directions with controlled pairwise overlap rho
            # Using equiangular-like basis: v_m = sqrt(rho) u_0 + sqrt(1-rho) u_m
            Q, _ = np.linalg.qr(rng.standard_normal((D, M + 1)))
            u0 = Q[:, 0]
            U = Q[:, 1 : M + 1]
            V = math.sqrt(rho) * u0[:, None] + math.sqrt(1.0 - rho) * U  # [D, M]

            # Draw OOD gate scores: independent sigmoid g_ind in [0.05, 0.25]
            # vs Null-Slot Simplex: g_0 + sum g_m = 1 with g_0 >= 1 - g_budget
            g_raw = rng.uniform(0.05, 0.25, size=(N_trials, M))
            # Independent sigmoid: each module fires independently
            delta_ind = g_raw @ V.T  # [N_trials, D]
            norm_ind = np.linalg.norm(delta_ind, axis=1)

            # Null-Slot Simplex: logits -> softmax([0, z_1, ..., z_M]) where exp(z_m) = g_raw_m / (1 - g_raw_m)
            odds = g_raw / (1.0 - g_raw)
            denom = 1.0 + np.sum(odds, axis=1, keepdims=True)
            g_simplex = odds / denom  # sum_m g_simplex <= 1, g_0 = 1/denom
            delta_simp = g_simplex @ V.T
            norm_simp = np.linalg.norm(delta_simp, axis=1)

            # Exact theoretical upper bound for Null-Slot Simplex:
            # ||sum g_m v_m||_2 <= sum g_m ||v_m||_2 = 1 - g_0 <= 1.0
            # Tighter Gram bound: sqrt((1-rho)*sum g_m^2 + rho*(sum g_m)^2)
            gram_bound = np.sqrt((1.0 - rho) * np.sum(g_simplex ** 2, axis=1) + rho * (np.sum(g_simplex, axis=1) ** 2))
            envelope_ok = bool(np.all(norm_simp <= gram_bound + 1e-12))
            simplex_unit_ok = bool(np.all(norm_simp <= 1.0 + 1e-12))

            # Cross-term interference at rho=0: ||sum g_m v_m||^2 - sum g_m^2 ||v_m||^2
            cross_interference = float(np.max(np.abs((norm_simp ** 2) - np.sum(g_simplex ** 2, axis=1))))

            # Analytical worst-case norm over independent g_m in [0, g_max=0.25]: g_max * sqrt((1-rho)*M + rho*M^2)
            g_max = 0.25
            indep_analytical_worst = g_max * math.sqrt((1.0 - rho) * M + rho * (M ** 2))
            assert float(np.max(norm_ind)) <= indep_analytical_worst + 1e-12

            rows.append({
                "M": M,
                "rho": rho,
                "indep_analytical_worst_norm": indep_analytical_worst,
                "indep_max_norm": float(np.max(norm_ind)),
                "indep_mean_norm": float(np.mean(norm_ind)),
                "simplex_max_norm": float(np.max(norm_simp)),
                "simplex_mean_norm": float(np.mean(norm_simp)),
                "max_norm_reduction_x": float(np.max(norm_ind) / np.max(norm_simp)),
                "gram_envelope_100pct": envelope_ok,
                "unit_envelope_100pct": simplex_unit_ok,
                "max_cross_interference": cross_interference,
            })

    return {
        "all_envelopes_100pct": all(r["gram_envelope_100pct"] and r["unit_envelope_100pct"] for r in rows),
        "zero_rho_max_interference": max(r["max_cross_interference"] for r in rows if r["rho"] == 0.0),
        "rows": rows,
    }


def exp4_ibp_gate_certificate() -> dict:
    rng = np.random.default_rng(99)
    D = 2048
    # Realistic L2-regularized prompt-end gate w_c (||w_c||_2 = 1.0, sparse-ish/Gaussian)
    # Typical OOD pre-activation logit = -2.5 (g_0 = 0.0759)
    w = rng.standard_normal(D)
    w /= np.linalg.norm(w)  # ||w||_2 = 1.0
    l1_norm = float(np.sum(np.abs(w)))
    b_c = -2.5
    z0 = rng.standard_normal(D)
    z0 /= np.linalg.norm(z0)
    # Ensure base logit is near -2.5
    base_logit = float(np.dot(w, z0) + b_c)
    g_base = 1.0 / (1.0 + math.exp(-base_logit))

    eps_list = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
    rows = []
    for eps in eps_list:
        # L_inf IBP exact worst case: max_{||d||_inf <= eps} w^T(z0 + d) + b = base_logit + eps * ||w||_1
        ibp_linf_logit = base_logit + eps * l1_norm
        ibp_linf_g = 1.0 / (1.0 + math.exp(-ibp_linf_logit))

        # Exact L_2 ball certificate (Cauchy-Schwarz): max_{||d||_2 <= eps} w^T(z0 + d) + b = base_logit + eps * ||w||_2
        l2_logit = base_logit + eps * 1.0
        l2_g = 1.0 / (1.0 + math.exp(-l2_logit))

        # Monte Carlo L_inf adversarial corners + random samples (10k)
        # Note: exact L_inf maximizer is d* = eps * sign(w), so IBP is EXACT for linear layer!
        # Test random perturbations + adversarial to check gap vs typical perturbation
        rand_d = rng.uniform(-eps, eps, size=(10000, D))
        mc_logits = base_logit + rand_d @ w
        mc_max_g = float(1.0 / (1.0 + math.exp(-float(np.max(mc_logits)))))

        # Exact adversarial L_inf witness
        adv_d = eps * np.sign(w)
        adv_g = float(1.0 / (1.0 + math.exp(-float(base_logit + np.dot(w, adv_d)))))

        # Exact adversarial L_2 witness
        adv_l2_d = eps * w
        adv_l2_g = float(1.0 / (1.0 + math.exp(-float(base_logit + np.dot(w, adv_l2_d)))))

        rows.append({
            "eps": eps,
            "g_base": g_base,
            "ibp_linf_bound": ibp_linf_g,
            "adv_linf_witness": adv_g,
            "linf_exact_gap": abs(ibp_linf_g - adv_g),
            "mc_random_linf_max": mc_max_g,
            "l2_lipschitz_bound": l2_g,
            "adv_l2_witness": adv_l2_g,
            "l2_exact_gap": abs(l2_g - adv_l2_g),
            "linf_saturated_gt_0p9": bool(ibp_linf_g > 0.9),
        })

    enclosing_l2_coeff = math.sqrt(D) * 1.0
    assert l1_norm <= enclosing_l2_coeff + 1e-12
    return {
        "D": D,
        "w_l2_norm": 1.0,
        "w_l1_norm": l1_norm,
        "l1_over_l2_ratio": l1_norm,
        "enclosing_l2_coeff_sqrtD": enclosing_l2_coeff,
        "box_ibp_tighter_than_enclosing_l2": bool(l1_norm <= enclosing_l2_coeff),
        "base_logit": base_logit,
        "g_base": g_base,
        "rows": rows,
    }


def main() -> None:
    out = {
        "exp0_causal_latch": exp0_causal_latch_verification(),
        "exp1_woodbury_minimax": exp1_woodbury_minimax_and_sadl(),
        "exp2_quadratic_kl_synergy": exp2_quadratic_kl_synergy(),
        "exp3_multimodule_collision": exp3_multimodule_collision(),
        "exp4_ibp_gate_certificate": exp4_ibp_gate_certificate(),
    }
    out_path = RESULTS_DIR / "results_v02_theory_gate.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== GATE P0-1 & P0-2 SUMMARY ===")
    print(f"Exp1 max_minimax_violation: {out['exp1_woodbury_minimax']['max_minimax_violation']:.2e}")
    for s in out["exp1_woodbury_minimax"]["sweep"]:
        if s["lambda"] in (0.5, 2.0, 8.0, "inf_hard_proj"):
            print(f"  lam={s['lambda']}: worst_mode={s['worst_topr_mode_energy']:.4f} <= {s['minimax_bound_1_over_4lam']:.4f}, ood_topr_red={s['ood_topr_reduction_x']:.1f}x, dlg_ret={s['dialogue_energy_retained_pct']:.1f}%")
    print(f"Exp2 all_3_corpora_within_2x: {out['exp2_quadratic_kl_synergy']['all_3_corpora_within_2x']}")
    for c in out["exp2_quadratic_kl_synergy"]["real_table1_checks"]:
        print(f"  {c['corpus']}: actual_dNLL={c['delta_nll_PG_actual']:.6f}, pred_indep={c['pred_multiplicative_indep']:.6f}, ratio={c['ratio_actual_over_indep']:.3f}x")
    print(f"Exp3 all_envelopes_100pct: {out['exp3_multimodule_collision']['all_envelopes_100pct']}, rho=0 max_interf={out['exp3_multimodule_collision']['zero_rho_max_interference']:.2e}")
    for r in out["exp3_multimodule_collision"]["rows"]:
        if r["M"] in (4, 16) and r["rho"] in (0.0, 0.25):
            print(f"  M={r['M']} rho={r['rho']}: indep_max={r['indep_max_norm']:.3f} vs simplex_max={r['simplex_max_norm']:.3f} ({r['max_norm_reduction_x']:.2f}x red)")
    print(f"Exp4 w_l1/w_l2={out['exp4_ibp_gate_certificate']['l1_over_l2_ratio']:.2f} (D=2048):")
    for r in out["exp4_ibp_gate_certificate"]["rows"]:
        if r["eps"] in (0.01, 0.05, 0.10):
            print(f"  eps={r['eps']}: L_inf_IBP={r['ibp_linf_bound']:.4f} (sat={r['linf_saturated_gt_0p9']}) vs L_2_cert={r['l2_lipschitz_bound']:.4f}")


if __name__ == "__main__":
    main()
