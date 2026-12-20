"""
Supplemental Deterministic CPU Verification for:
  The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting (v0.1)
  1. Exact Finite-Horizon Hockey-Stick Survival Curve Verification (S-token suffix u = 0..S-1):
     Compares empirical L=12 linear-cascade residual survival E_l(H, S)/E_l(0, S)
     against exact combinatorial formula 1 - binom(H + l - 2, l - 1) / binom(S + l - 2, l - 1)
     (exact endpoints R(0,S)=0, R(S,S)=1) and two-sided non-asymptotic polynomial bounds
     across l in {2, 4, 8, 12}, gamma in {0.9, 0.985, 0.999, 1.0}, and 259,904 exact integer cases.
  2. Scaling of Block-Triangular L=12 Monoid Lifting across T in {256, 512, 1024, 2048, 4096, 16384}
     (O(W + log T) monoid ops vs O(T) suffix replay).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"D:\works\projects\research\llm\research\erlang-multilayer-excision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_exact_integer_sweep() -> dict:
    """Exhaustive exact-integer verification over l=2..32, S=1..128, H=0..S (259,904 cases)."""
    cases = 0
    discrepancies = 0
    Smax = 128
    for l in range(2, 33):
        k = l - 2
        e = [[0] * Smax for _ in range(l)]
        for u in range(Smax):
            e[0][u] = 1
        for m in range(1, l):
            for u in range(Smax):
                e[m][u] = (e[m][u - 1] if u > 0 else 0) + e[m - 1][u]
        pref = [0] * (Smax + 1)
        for u in range(Smax):
            pref[u + 1] = pref[u] + e[l - 2][u]
        for S in range(1, Smax + 1):
            E0 = pref[S]
            tot = math.comb(S + k, k + 1)
            if E0 != tot:
                discrepancies += 1
            for H in range(0, S + 1):
                EH = pref[S] - pref[H]
                rem = math.comb(H + k, k + 1)
                if EH + rem != tot:
                    discrepancies += 1
                if H == 0 and EH != tot:
                    discrepancies += 1
                if H == S and EH != 0:
                    discrepancies += 1
                if (H ** (k + 1)) * tot > (S ** (k + 1)) * rem:
                    discrepancies += 1
                if ((S + k) ** (k + 1)) * rem > ((H + k) ** (k + 1)) * tot:
                    discrepancies += 1
                cases += 1
    assert discrepancies == 0, f"Exact integer sweep failed with {discrepancies} discrepancies"
    return {
        "layers_range": [2, 32],
        "S_range": [1, Smax],
        "total_cases_checked": cases,
        "discrepancies": discrepancies,
    }


def exp_hockey_stick_exact_curve() -> dict:
    """
    Exact S-token suffix {u = 0, ..., S - 1} homogeneous cascade (unit impulse at u = 0):
      e_1[u] = gamma^u  (for u = 0..S-1)
      e_l[u] = gamma * e_l[u-1] + e_{l-1}[u]  (for l >= 2, u = 0..S-1; with e_l[-1] = 0)
    By induction, e_l[u] = binom(u + l - 1, l - 1) * gamma^u exactly.
    Replaying the first H tokens u in {0, ..., H - 1} (0 <= H <= S) and stitching original
    Layer-l operators over u in {H, ..., S - 1} leaves final state error at u = S - 1:
      E_l(H, S) = sum_{u=H}^{S-1} e_{l-1}[u] * gamma^{(S - 1) - u}
                = gamma^{S - 1} * [ binom(S + l - 2, l - 1) - binom(H + l - 2, l - 1) ].
    Exact endpoints: R_l(0, S) = 0 (survival = 1), R_l(S, S) = 1 (survival = 0).
    """
    L = 12
    S = 200
    gamma = 0.985
    H_grid = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 190, 200]
    layers_check = [2, 4, 8, 12]

    def simulate_for_gamma(g: float) -> tuple[float, dict]:
        e = np.zeros((L + 1, S), dtype=np.float64)
        for u in range(S):
            e[1, u] = g ** u
        for l in range(2, L + 1):
            for u in range(S):
                prev = e[l, u - 1] if u > 0 else 0.0
                e[l, u] = g * prev + e[l - 1, u]
        max_err = 0.0
        out_curves = {}
        for l in layers_check:
            E0 = sum(e[l - 1, u] * (g ** ((S - 1) - u)) for u in range(0, S))
            rows = []
            for H in H_grid:
                EH = sum(e[l - 1, u] * (g ** ((S - 1) - u)) for u in range(H, S))
                emp_ratio = EH / E0
                removed_binom = math.comb(H + l - 2, l - 1)
                total_binom = math.comb(S + l - 2, l - 1)
                exact_hockey = 1.0 - (removed_binom / total_binom)
                asymp_poly = 1.0 - ((H / S) ** (l - 1))
                lower_floor = 1.0 - (((H + l - 2) / (S + l - 2)) ** (l - 1))
                err = abs(emp_ratio - exact_hockey)
                max_err = max(max_err, err)
                rows.append({
                    "H": H,
                    "H_over_S": H / S,
                    "emp_survival": float(emp_ratio),
                    "exact_hockey_stick": float(exact_hockey),
                    "asymptotic_1_minus_HS_pow": float(asymp_poly),
                    "non_asymp_survival_floor": float(lower_floor),
                    "abs_err": float(err),
                })
            # Verify exact endpoints
            assert abs(rows[0]["exact_hockey_stick"] - 1.0) == 0.0
            assert abs(rows[-1]["exact_hockey_stick"] - 0.0) == 0.0
            assert abs(rows[-1]["emp_survival"] - 0.0) == 0.0
            halving_frac = 0.5 ** (1.0 / (l - 1))
            out_curves[f"L{l}"] = {
                "layer": l,
                "asymptotic_halving_fraction_pct": 100.0 * halving_frac,
                "rows": rows,
            }
        return float(max_err), out_curves

    max_abs_formula_err, curves = simulate_for_gamma(gamma)

    # Multi-gamma FP64 regression across gamma in {0.9, 0.985, 0.999, 1.0}
    gamma_regression = {}
    for g in [0.9, 0.985, 0.999, 1.0]:
        g_err, _ = simulate_for_gamma(g)
        assert g_err < 1e-12, f"FP64 regression failed for gamma={g}: {g_err}"
        gamma_regression[f"{g:.3f}"] = g_err

    # Both asymptotic (S -> inf) and exact finite-horizon (S=200, S=960) halving / 10x thresholds
    halving_table = []
    for l in [2, 4, 8, 12, 24, 36]:
        tot_200 = math.comb(200 + l - 2, l - 1)
        h50_200 = next(H for H in range(201) if 2 * math.comb(H + l - 2, l - 1) >= tot_200)
        h90_200 = next(H for H in range(201) if 10 * math.comb(H + l - 2, l - 1) >= 9 * tot_200)
        tot_960 = math.comb(960 + l - 2, l - 1)
        h50_960 = next(H for H in range(961) if 2 * math.comb(H + l - 2, l - 1) >= tot_960)
        h90_960 = next(H for H in range(961) if 10 * math.comb(H + l - 2, l - 1) >= 9 * tot_960)
        halving_table.append({
            "L": l,
            "halving_replay_pct": 100.0 * (0.5 ** (1.0 / (l - 1))),
            "90pct_cut_replay_pct": 100.0 * (0.9 ** (1.0 / (l - 1))),
            "finite_S200_h50_tokens": h50_200,
            "finite_S200_h50_pct": 100.0 * h50_200 / 200.0,
            "finite_S200_h90_tokens": h90_200,
            "finite_S200_h90_pct": 100.0 * h90_200 / 200.0,
            "finite_S960_h50_tokens": h50_960,
            "finite_S960_h50_pct": 100.0 * h50_960 / 960.0,
            "finite_S960_h90_tokens": h90_960,
            "finite_S960_h90_pct": 100.0 * h90_960 / 960.0,
        })

    return {
        "S": S,
        "gamma": gamma,
        "max_abs_hockey_stick_err": max_abs_formula_err,
        "gamma_fp64_regression": gamma_regression,
        "exact_integer_sweep": run_exact_integer_sweep(),
        "halving_table": halving_table,
        "curves": curves,
    }


def exp_scaling_block_triangular() -> dict:
    W = 4
    span_len = 64
    exc_l, exc_r = 128, 192
    rows = []
    for T in [256, 512, 1024, 2048, 4096, 16384]:
        logT = int(math.log2(T))
        ops_aligned = (logT - int(math.log2(span_len))) + (W - 1) * logT
        suffix_steps = T - exc_r
        rows.append({
            "T": T,
            "log2_T": logT,
            "suffix_replay_steps": suffix_steps,
            "block_tri_monoid_ops": ops_aligned,
            "op_reduction_x": suffix_steps / ops_aligned,
        })
    return {"W": W, "span": [exc_l, exc_r], "rows": rows}


def main() -> None:
    out = {
        "hockey_stick_exact": exp_hockey_stick_exact_curve(),
        "scaling_block_triangular": exp_scaling_block_triangular(),
    }
    p = OUT_DIR / "results_hockey_stick_and_scaling.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    hs = out["hockey_stick_exact"]
    print(f"MAX_HOCKEY_STICK_FORMULA_ERR (gamma=0.985): {hs['max_abs_hockey_stick_err']:.3e}")
    print(f"MULTI_GAMMA_FP64_REGRESSION: {hs['gamma_fp64_regression']}")
    print(f"EXACT_INTEGER_SWEEP: {hs['exact_integer_sweep']}")
    for h in hs["halving_table"]:
        print(
            f"  L={h['L']:2d}: asymp50={h['halving_replay_pct']:5.2f}% "
            f"(S=960: {h['finite_S960_h50_tokens']}/960={h['finite_S960_h50_pct']:5.2f}%); "
            f"asymp90={h['90pct_cut_replay_pct']:5.2f}% "
            f"(S=960: {h['finite_S960_h90_tokens']}/960={h['finite_S960_h90_pct']:5.2f}%)"
        )
    for s in out["scaling_block_triangular"]["rows"]:
        print(f"  T={s['T']:5d}: block_tri_ops={s['block_tri_monoid_ops']:2d} vs suffix={s['suffix_replay_steps']:5d} ({s['op_reduction_x']:6.1f}x reduction)")


if __name__ == "__main__":
    main()
