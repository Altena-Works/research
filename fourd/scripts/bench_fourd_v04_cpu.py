"""
Wave-2 Gate 1 (CPU, Deterministic) for FourD v0.4:
  - Exp 1: L=1..64 Multi-Layer StateFlow Stability (v0.3 |w|,|g|<=1 blowup vs
           v0.4 2-Channel Unitary/Givens |w|^2+|g|^2<=1 vs Scalar Convex 2(|w|^2+|g|^2)<=1)
  - Exp 2: Gauge-Manifold G=4 Reconstruction Accuracy, Effective Rank & Logit KL Audit
           across D in {256, 512, 1024}, R in {8, 16, 32, 64}, and inter-layer correlation rho in {0.0, 0.60, 0.85, 0.95}
  - Exp 3: Complex-WY-Spec Acceptance-Rate Speedup Sweep (p_acc in [0.50, 1.00]) calibrated to v0.3 1.99x Pure-Rust CPU
           + Pure-Phase Prime-Log vs RoPE Interference Floor across H in {8, 16, 32, 64, 128}
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

RESULTS_DIR = Path(r"D:\works\projects\research\llm\research\fourd\results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _cmul_int(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _cadd_int(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def _csub_int(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] - b[0], a[1] - b[1])


def _cconj_int(a: tuple[int, int]) -> tuple[int, int]:
    return (a[0], -a[1])


def _cnormsq_int(a: tuple[int, int]) -> int:
    return a[0] * a[0] + a[1] * a[1]


def exp1_stateflow_stability_64L() -> dict:
    # Compare inter-layer StateFlow parameterizations across depth L = 1..64:
    # 1a. v0.3 Shift-register Fibonacci (s_l = s_{l-1} + s_{l-2}, s_0=s_{-1}=1 -> s_L = F_{L+2})
    # 1b. v0.3 Duplicated-input 4^L envelope (s_l = 2 * s_{l-1}, loose compositional envelope unattainable by shift register for L>=2)
    # 2a. v0.4 Exact Unitary 2-Channel Givens (|w|^2+|g|^2 = 1)
    # 2b. v0.4 Contractive Scaled-Unitary Givens (|w|^2+|g|^2 = 0.96)
    # 3.  v0.4 Scalar Convex-Contracting StateFlow (2(|w|^2+|g|^2) <= 1; max-register envelope M_l = max(|s_l|^2, |s_{l-1}|^2) non-increasing)
    L_max = 64
    checkpoints = [1, 4, 8, 16, 32, 48, 64]

    # Case 1a: v0.3 Shift-register Fibonacci (exact integer recurrence)
    v03_fib_prev2, v03_fib_prev1 = 1, 1
    # Case 1b: v0.3 Duplicated-input 4^L envelope
    v03_coh = 1
    # Case 2a: v0.4 Exact Unitary Givens (|w|^2+|g|^2 = 1.0, phase rotation theta=0.6 rad)
    theta = 0.6
    w_u = math.cos(theta) * np.exp(1j * 0.35)
    g_u = math.sin(theta) * np.exp(-1j * 0.42)
    u_a, u_b = 1.0 + 0j, 0.0 + 0j
    # Case 2b: v0.4 Contractive Scaled-Unitary Givens (|w|^2+|g|^2 = 0.96)
    w_d, g_d = math.sqrt(0.96) * w_u, math.sqrt(0.96) * g_u
    d_a, d_b = 1.0 + 0j, 0.0 + 0j
    # Case 3: v0.4 Scalar Convex-Contracting (|w|=0.5, |g|=0.5 -> 2(|w|^2+|g|^2)=1.0)
    c_prev2, c_prev1 = 1.0 + 0j, 1.0 + 0j
    w_c = 0.5 * np.exp(1j * 0.15)
    g_c = 0.5 * np.exp(-1j * 0.25)

    rows = []
    max_unitary_drift = 0.0
    max_damped_dev_from_pow = 0.0
    max_convex_energy = 0.0
    prev_reg_env = max(abs(c_prev1) ** 2, abs(c_prev2) ** 2)
    max_scalar_reg_env_increase = 0.0

    for l in range(1, L_max + 1):
        # v0.3 Shift-register Fibonacci (exact integer)
        fib_next = v03_fib_prev1 + v03_fib_prev2
        v03_fib_prev2, v03_fib_prev1 = v03_fib_prev1, fib_next
        # v0.3 Duplicated-input 4^L envelope (exact integer)
        v03_coh = 2 * v03_coh
        # v0.4 Exact Unitary Givens
        u_a, u_b = w_u * u_a + g_u * u_b, np.conj(g_u) * u_a - np.conj(w_u) * u_b
        u_energy = float(abs(u_a) ** 2 + abs(u_b) ** 2)
        max_unitary_drift = max(max_unitary_drift, abs(u_energy - 1.0))
        # v0.4 Contractive Scaled-Unitary Givens
        d_a, d_b = w_d * d_a + g_d * d_b, np.conj(g_d) * d_a - np.conj(w_d) * d_b
        d_energy = float(abs(d_a) ** 2 + abs(d_b) ** 2)
        max_damped_dev_from_pow = max(max_damped_dev_from_pow, abs(d_energy - (0.96 ** l)))
        # v0.4 Scalar Convex
        c_next = w_c * c_prev1 + g_c * c_prev2
        c_prev2, c_prev1 = c_prev1, c_next
        c_energy = float(abs(c_next) ** 2)
        reg_env = float(max(abs(c_prev1) ** 2, abs(c_prev2) ** 2))
        max_scalar_reg_env_increase = max(max_scalar_reg_env_increase, reg_env - prev_reg_env)
        prev_reg_env = reg_env
        max_convex_energy = max(max_convex_energy, c_energy)

        if l in checkpoints:
            fib_sq = fib_next * fib_next
            coh_sq = v03_coh * v03_coh
            rows.append({
                "L": l,
                "v03_fib_energy": float(fib_sq),
                "v03_fib_log10": math.log10(fib_sq),
                "v03_coherent_log10": math.log10(coh_sq),
                "v04_unitary_energy": u_energy,
                "v04_damped_energy": d_energy,
                "v04_convex_energy": c_energy,
                "v04_convex_max_reg_env": reg_env,
            })

    # Verify Fibonacci F_66^2 and Duplicated-input 4^64 exact identities
    f_a, f_b = 0, 1
    for _ in range(66):
        f_a, f_b = f_b, f_a + f_b
    assert v03_fib_prev1 == f_a, f"Expected F_66={f_a}, got {v03_fib_prev1}"
    assert v03_coh * v03_coh == 4 ** 64
    assert max_unitary_drift <= 1e-12
    assert max_damped_dev_from_pow <= 1e-12
    assert max_scalar_reg_env_increase <= 1e-12

    # Explicit scalar single-channel non-monotonicity counterexample (w=g=0.5, s_0=1, s_{-1}=-1):
    # Current channel jumps 0.0 -> 0.25 while max-register envelope M_l stays <= 1.0 (Theorem 7o)
    sc_m1, sc_0 = -1.0 + 0j, 1.0 + 0j
    sc_1 = 0.5 * sc_0 + 0.5 * sc_m1
    sc_2 = 0.5 * sc_1 + 0.5 * sc_0
    assert abs(abs(sc_1) ** 2 - 0.0) < 1e-15 and abs(abs(sc_2) ** 2 - 0.25) < 1e-15
    scalar_nonmono_counterexample = {
        "w": 0.5,
        "g": 0.5,
        "s0": 1.0,
        "s_prev": -1.0,
        "e1": float(abs(sc_1) ** 2),
        "e2": float(abs(sc_2) ** 2),
        "m0": 1.0,
        "m1": float(max(abs(sc_1) ** 2, abs(sc_0) ** 2)),
        "m2": float(max(abs(sc_2) ** 2, abs(sc_1) ** 2)),
    }

    # Exact arbitrary-precision integer-arithmetic 64-layer rational witnesses (bridging Lean Thm 7l-7o)
    def run_givens_rational(name: str, layers: list[tuple[tuple[int, int], tuple[int, int], int]],
                            exact_ratio_num: int | None = None, exact_ratio_den: int | None = None) -> dict:
        A, B = (1, 0), (0, 0)
        E0 = _cnormsq_int(A) + _cnormsq_int(B)
        P = 1
        fp_a, fp_b = 1.0 + 0j, 0.0 + 0j
        max_int_res = 0
        max_fp_dev = 0.0
        bound_violations = 0
        for idx_l, (W, G, q) in enumerate(layers, 1):
            A, B = _cadd_int(_cmul_int(W, A), _cmul_int(G, B)), _csub_int(_cmul_int(_cconj_int(G), A), _cmul_int(_cconj_int(W), B))
            P *= q
            E_num = _cnormsq_int(A) + _cnormsq_int(B)
            if E_num > (P * P) * E0:
                bound_violations += 1
            if exact_ratio_num is not None and exact_ratio_den is not None:
                res_eq = abs((exact_ratio_den ** idx_l) * E_num - (exact_ratio_num ** idx_l) * (P * P) * E0)
                max_int_res = max(max_int_res, res_eq)
            wf = complex(W[0] / q, W[1] / q)
            gf = complex(G[0] / q, G[1] / q)
            fp_a, fp_b = wf * fp_a + gf * fp_b, np.conj(gf) * fp_a - np.conj(wf) * fp_b
            exact_a = complex(A[0] / P, A[1] / P)
            exact_b = complex(B[0] / P, B[1] / P)
            max_fp_dev = max(max_fp_dev, abs(fp_a - exact_a), abs(fp_b - exact_b))
        assert bound_violations == 0 and max_int_res == 0 and max_fp_dev <= 1e-12
        return {
            "name": name,
            "L": len(layers),
            "bound_violations": bound_violations,
            "max_exact_int_residual": max_int_res,
            "max_fp64_vs_exact_channel_dev": max_fp_dev,
            "final_norm_energy": float((_cnormsq_int(A) + _cnormsq_int(B)) / (P * P)),
        }

    def run_scalar_rational(name: str, layers: list[tuple[tuple[int, int], tuple[int, int], int]]) -> dict:
        A, B = (1, 0), (1, 0)
        E0 = max(_cnormsq_int(A), _cnormsq_int(B))
        P = 1
        fp_a, fp_b = 1.0 + 0j, 1.0 + 0j
        max_fp_dev = 0.0
        bound_violations = 0
        for W, G, q in layers:
            A_next = _cadd_int(_cmul_int(W, A), _cmul_int(G, B))
            B_next = (q * A[0], q * A[1])
            A, B = A_next, B_next
            P *= q
            if max(_cnormsq_int(A), _cnormsq_int(B)) > (P * P) * E0:
                bound_violations += 1
            wf = complex(W[0] / q, W[1] / q)
            gf = complex(G[0] / q, G[1] / q)
            fp_a, fp_b = wf * fp_a + gf * fp_b, fp_a
            exact_a = complex(A[0] / P, A[1] / P)
            exact_b = complex(B[0] / P, B[1] / P)
            max_fp_dev = max(max_fp_dev, abs(fp_a - exact_a), abs(fp_b - exact_b))
        assert bound_violations == 0 and max_fp_dev <= 1e-12
        return {
            "name": name,
            "L": len(layers),
            "bound_violations": bound_violations,
            "max_fp64_vs_exact_channel_dev": max_fp_dev,
            "final_max_reg_energy": float(max(_cnormsq_int(A), _cnormsq_int(B)) / (P * P)),
        }

    # 4 canonical rational witnesses + heterogeneous alternating stacks (denominators 5, 10, 13)
    w_unitary = [((3, 0), (0, 4), 5)] * L_max
    w_damped = [((4, 2), (0, 2), 5)] * L_max
    w_scalar_bnd = [((3, 4), (4, -3), 10)] * L_max
    w_scalar_str = [((3, 3), (4, -2), 10)] * L_max
    het_givens_cycle = [((3, 0), (0, 4), 5), ((5, 0), (0, 12), 13), ((6, 0), (0, 8), 10), ((4, 2), (0, 2), 5)]
    w_het_givens = [het_givens_cycle[i % len(het_givens_cycle)] for i in range(L_max)]
    het_scalar_cycle = [((3, 4), (4, -3), 10), ((3, 3), (4, -2), 10), ((2, 1), (1, -2), 5), ((5, 2), (3, -4), 13)]
    w_het_scalar = [het_scalar_cycle[i % len(het_scalar_cycle)] for i in range(L_max)]

    exact_rational_witnesses = {
        "givens_unitary_3_4i_q5": run_givens_rational("Givens Unitary (3, 4i, q=5)", w_unitary, 1, 1),
        "givens_damped_4p2i_2i_q5": run_givens_rational("Givens Contractive (4+2i, 2i, q=5, 24/25)", w_damped, 24, 25),
        "givens_heterogeneous_q5_10_13": run_givens_rational("Givens Heterogeneous (q in {5,10,13})", w_het_givens),
        "scalar_boundary_q10": run_scalar_rational("Scalar Boundary (3+4i, 4-3i, q=10)", w_scalar_bnd),
        "scalar_strict_q10": run_scalar_rational("Scalar Strict (3+3i, 4-2i, q=10)", w_scalar_str),
        "scalar_heterogeneous_q5_10_13": run_scalar_rational("Scalar Heterogeneous (q in {5,10,13})", w_het_scalar),
    }

    return {
        "max_unitary_energy_drift_64L": max_unitary_drift,
        "max_damped_dev_from_096_pow_L": max_damped_dev_from_pow,
        "max_convex_energy_64L": max_convex_energy,
        "max_scalar_reg_env_increase_64L": max_scalar_reg_env_increase,
        "v03_fib_64_exact_int_eq_F66_sq": True,
        "v03_dup_64_exact_int_eq_4_pow_64": True,
        "scalar_nonmono_counterexample": scalar_nonmono_counterexample,
        "exact_rational_witnesses": exact_rational_witnesses,
        "rows": rows,
    }


def exp2_gauge_manifold_accuracy_audit() -> dict:
    # Audit Gauge-Manifold G=4 (4 layers share 1 base matrix W_base + per-layer rank-R adapter U_l V_l^T)
    # Test across D in {256, 512, 1024}, R in {8, 16, 32, 64}, and inter-layer weight correlation rho in {0.0, 0.60, 0.85, 0.95}.
    # Construct realistic neural weight layers:
    #   W_l = sqrt(rho) * W_shared + sqrt(1 - rho) * W_delta_l
    # where W_shared has power-law spectrum sigma_i ~ i^{-0.5} and W_delta_l has structured low-rank + power-law residual
    # (typical of layer-to-layer weight drift in deep residual transformers/SSMs where top-k directions carry most variance).
    rng = np.random.default_rng(2026)
    G = 4
    rows = []

    for D in [256, 512, 1024]:
        # Build realistic power-law singular spectrum for shared base & structured delta
        idx = np.arange(1, D + 1, dtype=np.float64)
        spec_base = idx ** -0.5
        spec_base /= np.linalg.norm(spec_base)
        # Delta spectrum: moderately decaying (realistic layer specialization, power -0.85)
        spec_delta = idx ** -0.85
        spec_delta /= np.linalg.norm(spec_delta)

        U0, _ = np.linalg.qr(rng.standard_normal((D, D)))
        V0, _ = np.linalg.qr(rng.standard_normal((D, D)))
        W_shared = (U0 * spec_base[None, :]) @ V0.T

        # Pre-generate G distinct structured delta matrices (same power-law spectrum)
        W_deltas = []
        for _ in range(G):
            Ud, _ = np.linalg.qr(rng.standard_normal((D, D)))
            Vd, _ = np.linalg.qr(rng.standard_normal((D, D)))
            W_deltas.append((Ud * spec_delta[None, :]) @ Vd.T)

        # Probe batch X [64, D] for cosine similarity & softmax logit KL drift
        X = rng.standard_normal((64, D)) / math.sqrt(D)

        # Pre-compute centered base deltas (Delta_g - Delta_bar) singular values for exact homogeneity check
        delta_bar = sum(W_deltas) / G
        delta_res_s = [np.linalg.svd(W_deltas[g] - delta_bar, compute_uv=False) for g in range(G)]

        for rho in [0.0, 0.60, 0.85, 0.95]:
            # Build G target layers
            Ws = [math.sqrt(rho) * W_shared + math.sqrt(1.0 - rho) * W_deltas[g] for g in range(G)]
            # Realized pairwise Frobenius cosines across all C(G, 2) = 6 pairs
            pair_cos = []
            for i in range(G):
                ni = float(np.linalg.norm(Ws[i], "fro"))
                for j in range(i + 1, G):
                    nj = float(np.linalg.norm(Ws[j], "fro"))
                    pair_cos.append(float(np.sum(Ws[i] * Ws[j]) / (ni * nj)))
            assert len(pair_cos) == 6
            realized_mean_pair_cos = float(np.mean(pair_cos))
            # Group-mean base with truncated-SVD residuals
            W_bar = sum(Ws) / G
            residuals = [W - W_bar for W in Ws]
            # SVD of each residual once
            res_svds = [np.linalg.svd(res, full_matrices=False) for res in residuals]

            for R in [8, 16, 32, 64]:
                if R > D // 4:
                    continue
                frob_errs = []
                cos_sims = []
                kl_drifts = []
                for g in range(G):
                    U, s, Vt = res_svds[g]
                    W_hat = W_bar + (U[:, :R] * s[:R][None, :]) @ Vt[:R, :]
                    w_norm = float(np.linalg.norm(Ws[g], "fro"))
                    err = float(np.linalg.norm(Ws[g] - W_hat, "fro") / w_norm)
                    # Cross-check exact scaled singular-value tail homogeneity identity
                    tail_pred = math.sqrt(1.0 - rho) * float(np.linalg.norm(delta_res_s[g][R:])) / w_norm
                    assert abs(err - tail_pred) < 1e-10, f"SVD tail mismatch: {err} vs {tail_pred}"
                    frob_errs.append(err)

                    # Output activations & variance-normalized synthetic output KL
                    Y_true = X @ Ws[g].T
                    Y_hat = X @ W_hat.T
                    cos = np.sum(Y_true * Y_hat, axis=1) / (np.linalg.norm(Y_true, axis=1) * np.linalg.norm(Y_hat, axis=1) + 1e-12)
                    cos_sims.append(float(np.mean(cos)))
                    # Scale projected activations to unit std before softmax (variance-normalized synthetic KL)
                    sc = 1.0 / (float(np.std(Y_true)) + 1e-12)
                    lt = Y_true * sc; lt -= np.max(lt, axis=1, keepdims=True)
                    lh = Y_hat * sc; lh -= np.max(lh, axis=1, keepdims=True)
                    pt = np.exp(lt); pt /= np.sum(pt, axis=1, keepdims=True)
                    ph = np.exp(lh); ph /= np.sum(ph, axis=1, keepdims=True)
                    kl = float(np.mean(np.sum(pt * (np.log(pt + 1e-15) - np.log(ph + 1e-15)), axis=1)))
                    kl_drifts.append(kl)

                # Compression ratio for G=4 layers: (G * D^2) / (D^2 + G * 2 * D * R)
                comp_x = (G * D * D) / (D * D + G * 2 * D * R)
                mean_err = float(np.mean(frob_errs))
                passes = bool(mean_err <= 0.15)
                rows.append({
                    "D": D,
                    "rho_interlayer": rho,
                    "realized_mean_pairwise_cos": realized_mean_pair_cos,
                    "R": R,
                    "compression_x": comp_x,
                    "mean_rel_frob_err": mean_err,
                    "min_rel_frob_err": float(np.min(frob_errs)),
                    "max_rel_frob_err": float(np.max(frob_errs)),
                    "mean_output_cos": float(np.mean(cos_sims)),
                    "mean_logit_kl": float(np.mean(kl_drifts)),
                    "passes_15pct_frob_gate": passes,
                })

    assert len(rows) == 48, f"Expected 48 gauge rows, got {len(rows)}"
    return {"G": G, "rows": rows}


def exp3_complex_wy_spec_acceptance_and_phase_snr() -> dict:
    # Part A: Calibrate Complex-WY-Spec 4-token verification directly from v0.3 Pure-Rust CPU JSON
    v03 = json.loads((RESULTS_DIR / "results_v03_spec_and_gauge_cpu.json").read_text(encoding="utf-8"))
    seq_4tok_us = float(v03["complex_wy_spec_4tok"]["seq_4tok_us"])
    t_ver_4 = float(v03["complex_wy_spec_4tok"]["spec_4tok_us"])
    K = 4
    t_seq_1 = seq_4tok_us / float(K)
    # General 4-output conditional-prefix law (Theorem 7h):
    #   E[m] = 1 + q1 + q1*q2 + q1*q2*q3, where q_j = Pr(A_j | A_1, ..., A_{j-1}).
    # Homogeneous special case q1 = q2 = q3 = p yields 1 + p + p^2 + p^3 = (1 - p^4)/(1 - p).
    def solve_breakeven(overhead_us: float) -> tuple[float | None, float]:
        target_m = (t_ver_4 + overhead_us) / t_seq_1
        if target_m >= float(K):
            return None, 0.0
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            val = 1.0 + mid + mid * mid + mid * mid * mid
            if val < target_m:
                lo = mid
            else:
                hi = mid
        p_root = 0.5 * (lo + hi)
        residual = abs((1.0 + p_root + p_root ** 2 + p_root ** 3) - target_m)
        assert residual < 1e-12, f"Breakeven residual too large: {residual}"
        return p_root, residual

    acc_rows = []
    for p in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        e_toks = 1.0 + p + p * p + p * p * p
        eff_us_per_tok = t_ver_4 / e_toks
        speedup = t_seq_1 / eff_us_per_tok
        acc_rows.append({
            "p_acc": p,
            "expected_tokens_per_pass": e_toks,
            "effective_us_per_tok": eff_us_per_tok,
            "effective_speedup_x": speedup,
            "beats_sequential": bool(speedup > 1.0),
        })

    p_breakeven, p_breakeven_residual = solve_breakeven(0.0)
    assert p_breakeven is not None

    # Three exact dependence counterexamples at identical marginal acceptance p = 0.50 (d = 0):
    dep_specs = [
        ("independent", "Independent (q1=q2=q3=0.5)", 0.5, 0.5, 0.5),
        ("perfectly_correlated", "Perfectly correlated (q1=0.5, q2=q3=1.0)", 0.5, 1.0, 1.0),
        ("alternating_random_phase", "Alternating random phase (q1=0.5, q2=0.0)", 0.5, 0.0, 0.0),
    ]
    dependence_counterexamples = []
    for key, label, q1, q2, q3 in dep_specs:
        e_m = 1.0 + q1 + q1 * q2 + q1 * q2 * q3
        eff_us = t_ver_4 / e_m
        sp = t_seq_1 / eff_us
        dependence_counterexamples.append({
            "process": key,
            "label": label,
            "marginal_p": 0.5,
            "q1": q1,
            "q2": q2,
            "q3": q3,
            "expected_tokens_per_pass": e_m,
            "effective_us_per_tok": eff_us,
            "effective_speedup_x": sp,
            "beats_sequential": bool(sp > 1.0),
        })

    # Explicit per-block drafting/control overhead sensitivity d (us), exact ceiling d_max = seq_4tok_us - t_ver_4
    d_overhead_ceiling_us = seq_4tok_us - t_ver_4
    overhead_sensitivity = []
    for d_us in [0.0, 20.0, 50.0, 100.0, d_overhead_ceiling_us]:
        p_d, res_d = solve_breakeven(d_us)
        sp_p1 = seq_4tok_us / (t_ver_4 + d_us)
        overhead_sensitivity.append({
            "overhead_us": d_us,
            "total_block_us": t_ver_4 + d_us,
            "p_breakeven": p_d,
            "poly_residual": res_d,
            "speedup_at_p1_x": sp_p1,
            "feasible": bool(p_d is not None),
        })

    # Part B: Distribution-correct pure-phase associative recall SNR across H in {8, 16, 32, 64, 128}
    # Comparing Prime-Log against BOTH canonical RoPE Geometric AND an endpoint-matched geometric control.
    # For K=64 distinct positions sampled uniformly without replacement from T=512,
    # Pr(|t_i - t_j| = dt) = 2*(T - dt) / (T*(T - 1)) for 1 <= dt <= T - 1.
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
              101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
              211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
              313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433,
              439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569,
              571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719]
    T_ctx = 512
    K_mem = 64

    def phase_metrics(w: np.ndarray, T: int = T_ctx, K_items: int = K_mem) -> dict:
        dt = np.arange(1, T, dtype=np.float64)
        kernel = np.mean(np.exp(1j * np.outer(dt, w)), axis=1)
        coh = np.abs(kernel) ** 2
        assert float(np.min(coh)) >= -1e-12 and float(np.max(coh)) <= 1.0 + 1e-12
        weights = 2.0 * (T - dt) / (T * (T - 1))
        assert abs(float(weights.sum()) - 1.0) < 1e-14
        mean_coh = float(weights @ coh)

        # Independent frequency-domain Parseval identity verification:
        # C_pair = (H^{-2} * sum_{h,k} |sum_{t=0}^{T-1} exp(i*t*(w_h - w_k))|^2 - T) / (T*(T-1))
        H_loc = len(w)
        diff = w[:, None] - w[None, :]
        # Dirichlet kernel sum_{t=0}^{T-1} exp(i*t*d) = (1 - exp(i*T*d))/(1 - exp(i*d)) for d != 0, else T
        abs_diff = np.abs(np.mod(diff + math.pi, 2.0 * math.pi) - math.pi)
        dir_sq = np.empty_like(diff)
        near_zero = abs_diff < 1e-12
        dir_sq[near_zero] = float(T * T)
        nz_d = diff[~near_zero]
        dir_sq[~near_zero] = (np.sin(0.5 * T * nz_d) / np.sin(0.5 * nz_d)) ** 2
        freq_mean_coh = (float(np.sum(dir_sq)) / float(H_loc * H_loc) - float(T)) / float(T * (T - 1))
        parseval_err = abs(mean_coh - freq_mean_coh)
        assert parseval_err < 1e-12, f"Parseval mismatch: {parseval_err}"

        snr = 1.0 / ((K_items - 1) * mean_coh)
        # Verify (K-1)*SNR invariance
        assert abs((K_items - 1) * snr - 1.0 / mean_coh) < 1e-12
        return {
            "pair_mean_coh": mean_coh,
            "parseval_abs_err": parseval_err,
            "max_coh": float(coh.max()),
            "worst_lag": int(dt[int(np.argmax(coh))]),
            "snr": snr,
        }

    phase_rows = []
    phase_primary_records = []
    max_parseval_err = 0.0
    for H in [8, 16, 32, 64, 128]:
        w_prime = 0.15 * np.log(np.array(primes[:H], dtype=np.float64))
        w_rope = 10000.0 ** (-np.arange(H, dtype=np.float64) / H)
        w_matched = np.geomspace(float(w_prime.min()), float(w_prime.max()), H)
        assert abs(float(w_matched[0]) - float(w_prime.min())) < 1e-14
        assert abs(float(w_matched[-1]) - float(w_prime.max())) < 1e-14

        m_prime = phase_metrics(w_prime)
        m_rope = phase_metrics(w_rope)
        m_matched = phase_metrics(w_matched)
        max_parseval_err = max(max_parseval_err, m_prime["parseval_abs_err"], m_rope["parseval_abs_err"], m_matched["parseval_abs_err"])

        for sched_name, m_obj in [("prime_log", m_prime), ("canonical_rope", m_rope), ("matched_geometric", m_matched)]:
            phase_primary_records.append({
                "H": H,
                "T": T_ctx,
                "K": K_mem,
                "schedule": sched_name,
                **m_obj,
            })

        # Preserved uniform-lag diagnostic (dt=1..T_ctx) for full reproducibility against earlier draft
        t_pos_unif = np.arange(1, T_ctx + 1, dtype=np.float64)
        coh_prime_unif = float(np.mean(np.abs(np.mean(np.exp(1j * np.outer(t_pos_unif, w_prime)), axis=1)) ** 2))
        coh_rope_unif = float(np.mean(np.abs(np.mean(np.exp(1j * np.outer(t_pos_unif, w_rope)), axis=1)) ** 2))
        snr_prime_unif = 1.0 / ((K_mem - 1) * coh_prime_unif)
        snr_rope_unif = 1.0 / ((K_mem - 1) * coh_rope_unif)

        phase_rows.append({
            "H": H,
            "pair_mean_coh_prime": m_prime["pair_mean_coh"],
            "pair_mean_coh_rope": m_rope["pair_mean_coh"],
            "pair_mean_coh_matched": m_matched["pair_mean_coh"],
            "max_coh_prime": m_prime["max_coh"],
            "max_coh_rope": m_rope["max_coh"],
            "max_coh_matched": m_matched["max_coh"],
            "snr_k64_prime": m_prime["snr"],
            "snr_k64_rope": m_rope["snr"],
            "snr_k64_matched": m_matched["snr"],
            "snr_gain_vs_canonical_rope_x": m_prime["snr"] / m_rope["snr"],
            "snr_gain_vs_matched_geom_x": m_prime["snr"] / m_matched["snr"],
            "uniform_lag_diagnostic": {
                "mean_coh_prime": coh_prime_unif,
                "mean_coh_rope": coh_rope_unif,
                "snr_k64_prime": snr_prime_unif,
                "snr_k64_rope": snr_rope_unif,
                "snr_gain_prime_over_rope_x": snr_prime_unif / snr_rope_unif,
            },
        })

    assert len(phase_primary_records) == 15

    return {
        "seq_4tok_us": seq_4tok_us,
        "spec_4tok_us": t_ver_4,
        "p_breakeven": p_breakeven,
        "p_breakeven_residual": p_breakeven_residual,
        "d_overhead_ceiling_us": d_overhead_ceiling_us,
        "acceptance_sweep": acc_rows,
        "dependence_counterexamples": dependence_counterexamples,
        "overhead_sensitivity": overhead_sensitivity,
        "phase_max_parseval_err": max_parseval_err,
        "phase_snr_primary_records": phase_primary_records,
        "phase_snr_scaling": phase_rows,
    }


def main() -> None:
    out = {
        "exp1_stateflow_64L": exp1_stateflow_stability_64L(),
        "exp2_gauge_manifold_audit": exp2_gauge_manifold_accuracy_audit(),
        "exp3_spec_and_phase_snr": exp3_complex_wy_spec_acceptance_and_phase_snr(),
    }
    p = RESULTS_DIR / "results_v04_theory_and_audit.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== FOURD v0.4 GATE 1 SUMMARY ===")
    e1 = out["exp1_stateflow_64L"]
    print(f"Exp1 StateFlow 64L: max_unitary_drift={e1['max_unitary_energy_drift_64L']:.2e}, max_convex={e1['max_convex_energy_64L']:.4f}")
    for r in e1["rows"]:
        if r["L"] in (16, 32, 64):
            print(f"  L={r['L']:2d}: v0.3_fib=10^{r['v03_fib_log10']:.1f}, v0.3_coh=10^{r['v03_coherent_log10']:.1f} vs v0.4_unitary={r['v04_unitary_energy']:.6f}, v0.4_convex={r['v04_convex_energy']:.6f}")
    print("Exp2 Gauge-Manifold G=4 Audit (D=512):")
    for r in out["exp2_gauge_manifold_audit"]["rows"]:
        if r["D"] == 512 and r["R"] in (16, 32):
            print(f"  rho={r['rho_interlayer']:.2f} R={r['R']:2d} ({r['compression_x']:.2f}x): rel_frob={r['mean_rel_frob_err']:.4f} (pass<=0.15={r['passes_15pct_frob_gate']}), cos={r['mean_output_cos']:.4f}, KL={r['mean_logit_kl']:.5f}")
    e3 = out["exp3_spec_and_phase_snr"]
    print(f"Exp3 Complex-WY-Spec breakeven p* = {e3['p_breakeven']:.4f} | max_parseval_err={e3['phase_max_parseval_err']:.2e}")
    for r in e3["phase_snr_scaling"]:
        print(f"  H={r['H']:3d}: SNR_prime={r['snr_k64_prime']:.3f} vs RoPE={r['snr_k64_rope']:.3f} ({r['snr_gain_vs_canonical_rope_x']:.2f}x) vs MatchedGeom={r['snr_k64_matched']:.3f} ({r['snr_gain_vs_matched_geom_x']:.3f}x)")


if __name__ == "__main__":
    main()
