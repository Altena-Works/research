"""
Exact Mixed-Source Obstruction & Rational Erlang-Wavefront Verification Suite (v0.1)
Part B: Exhaustive arbitrary-precision integer + Fraction mixed-source regression:
  - l in 2..8, S in 1..16, H in 0..S, all nonzero d in {0, 1, 2}^{l-1}
  - Exact case count: (sum_{q=1}^7 (3^q - 1)) * (sum_{S=1}^{16} (S + 1)) = 497,280 cases
  - Verifies source superposition, terminal tail, endpoints, monotonicity, sharp envelope
    [C(H+l-2,l-1)/C(S+l-2,l-1), H/S], isolated extremizers, counterexample (3,2,1,(1,1))->2/5,
    L=12,S=960 extremal halving horizons [480, 902], and signed/zero undefined fixtures.
Part C: Exact rational Erlang-l wavefront mode & tie verification across 77 (q, gamma) configs:
  - q in 1..11, gamma in {1/3, 1/2, 2/3, 9/10, 47/50, 197/200, 999/1000}
  - Exact integer ratio arithmetic K_q(u+1) >= K_q(u) <-> q*a >= (u+1)*(b-a), zero float rounding.
Part D: Data for Figure 3 (11 sourcewise curves + uniform mixture at L=12, S=960).
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

OUT_DIR = Path(r"D:\works\projects\research\llm\research\erlang-multilayer-excision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_normalized_cascade(d: tuple[int, ...], S: int) -> list[list[int]]:
    """
    Exact integer simulation of the decay-stripped recurrence:
      c_j(u) = e_j(u) / gamma^{u+1}
      c_1(u) = d_1
      c_j(0) = d_j + c_{j-1}(0)
      c_j(u) = c_j(u-1) + c_{j-1}(u)
    Returns c[j][u] for j=0..len(d)-1 (1-indexed layers 1..l-1), u=0..S-1.
    """
    m = len(d)
    c = [[0] * S for _ in range(m)]
    for u in range(S):
        c[0][u] = d[0]
    for j in range(1, m):
        c[j][0] = d[j] + c[j - 1][0]
        for u in range(1, S):
            c[j][u] = c[j][u - 1] + c[j - 1][u]
    return c


def closed_form_superposition(d: tuple[int, ...], u: int) -> int:
    """Closed-form sum_{j=1}^{m} binom(u + m - j, m - j) * d_j at 1-indexed layer m = len(d)."""
    m = len(d)
    return sum(math.comb(u + (m - 1 - j), m - 1 - j) * d[j] for j in range(m))


def closed_form_mixed_removed(d: tuple[int, ...], H: int) -> int:
    """Closed-form removed forcing numerator sum_{j=1}^{l-1} d_j * C(H + l - j - 1, l - j)."""
    m = len(d)  # m = l - 1
    return sum(d[j] * math.comb(H + (m - j) - 1, m - j) for j in range(m))


def normalized_removal_fraction(d: tuple[int, ...], H: int, S: int) -> Fraction | None:
    tot = closed_form_mixed_removed(d, S)
    if tot == 0:
        return None
    return Fraction(closed_form_mixed_removed(d, H), tot)


def part_b_exhaustive_mixed_source_regression() -> dict:
    cases = 0
    discrepancies = 0
    Smax = 16

    for l in range(2, 9):
        m = l - 1  # number of upstream sources j = 1..l-1
        for d in itertools.product((0, 1, 2), repeat=m):
            if all(v == 0 for v in d):
                continue
            # 1. Independently compute normalized recurrence up to Smax
            c = simulate_normalized_cascade(d, Smax)
            # Check source superposition at every suffix position u = 0..Smax-1
            for u in range(Smax):
                if c[m - 1][u] != closed_form_superposition(d, u):
                    discrepancies += 1

            # Prefix sums of upstream layer l-1 (index m-1) for exact stitched accumulation
            pref = [0] * (Smax + 1)
            for u in range(Smax):
                pref[u + 1] = pref[u] + c[m - 1][u]

            is_iso_first = (d[0] > 0) and all(v == 0 for v in d[1:])
            is_iso_last = (d[m - 1] > 0) and all(v == 0 for v in d[:-1])

            for S in range(1, Smax + 1):
                E0 = pref[S]
                tot_cf = closed_form_mixed_removed(d, S)
                if E0 != tot_cf:
                    discrepancies += 1
                prev_R = Fraction(-1, 1)
                for H in range(0, S + 1):
                    # Stitched terminal tail from recurrence
                    tail_rec = pref[S] - pref[H]
                    rem_cf = closed_form_mixed_removed(d, H)
                    tail_cf = tot_cf - rem_cf
                    # 2. Exact terminal tail coefficient
                    if tail_rec != tail_cf:
                        discrepancies += 1
                    R_mix = Fraction(rem_cf, tot_cf)
                    # 3. Both endpoint identities
                    if H == 0 and R_mix != 0:
                        discrepancies += 1
                    if H == S and R_mix != 1:
                        discrepancies += 1
                    # 4. Monotonicity in H
                    if R_mix < prev_R:
                        discrepancies += 1
                    prev_R = R_mix
                    # 5. Both sharp mixture inequalities
                    R_low = Fraction(math.comb(H + l - 2, l - 1), math.comb(S + l - 2, l - 1))
                    R_high = Fraction(H, S)
                    if not (R_low <= R_mix <= R_high):
                        discrepancies += 1
                    # 6 & 7. Isolated extremizers
                    if is_iso_first and R_mix != R_low:
                        discrepancies += 1
                    if is_iso_last and R_mix != R_high:
                        discrepancies += 1
                    cases += 1

    expected_cases = sum((3 ** q) - 1 for q in range(1, 8)) * sum(S + 1 for S in range(1, Smax + 1))
    assert cases == expected_cases == 497344, f"Expected {expected_cases} cases, got {cases}"
    assert discrepancies == 0, f"Mixed-source regression had {discrepancies} discrepancies"

    # Mandatory fixtures
    ce_mix = normalized_removal_fraction((1, 1), 1, 2)
    ce_single = Fraction(math.comb(1 + 3 - 2, 3 - 1), math.comb(2 + 3 - 2, 3 - 1))
    assert ce_mix == Fraction(2, 5), f"Counterexample expected 2/5, got {ce_mix}"
    assert ce_single == Fraction(1, 3), f"Single-source expected 1/3, got {ce_single}"

    # L=12, S=960 extremal halving horizons
    d_first_12 = (1,) + (0,) * 10
    d_last_12 = (0,) * 10 + (1,)
    d_unif_12 = (1,) * 11
    h50_min = next(H for H in range(961) if normalized_removal_fraction(d_last_12, H, 960) >= Fraction(1, 2))
    h50_max = next(H for H in range(961) if normalized_removal_fraction(d_first_12, H, 960) >= Fraction(1, 2))
    h50_unif = next(H for H in range(961) if normalized_removal_fraction(d_unif_12, H, 960) >= Fraction(1, 2))
    assert h50_min == 480 and h50_max == 902, f"Expected (480, 902), got ({h50_min}, {h50_max})"

    # Signed cancellation fixture: (l=3, S=2, d=(2, -3)) -> E0 = 2*C(3,2) + (-3)*C(2,1) = 6 - 6 = 0
    signed_tot = closed_form_mixed_removed((2, -3), 2)
    signed_R = normalized_removal_fraction((2, -3), 1, 2)
    zero_R = normalized_removal_fraction((0, 0), 1, 2)
    assert signed_tot == 0 and signed_R is None and zero_R is None

    return {
        "layers_range": [2, 8],
        "S_range": [1, Smax],
        "source_alphabet": [0, 1, 2],
        "total_cases_checked": cases,
        "discrepancies": discrepancies,
        "counterexample_l3_S2_H1_d11": {
            "R_mix": str(ce_mix),
            "R_single_source": str(ce_single),
        },
        "L12_S960_halving_horizons": {
            "min_isolated_L11": h50_min,
            "uniform_mixture_all_1": h50_unif,
            "max_isolated_L1": h50_max,
        },
        "signed_cancellation_fixture": {
            "l": 3, "S": 2, "d": [2, -3],
            "initial_terminal_forcing": signed_tot,
            "normalized_removal": None,
        },
        "all_zero_source_normalized_removal": None,
    }


def part_c_exact_rational_wavefront_regression() -> dict:
    gammas = [
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(2, 3),
        Fraction(9, 10),
        Fraction(47, 50),
        Fraction(197, 200),
        Fraction(999, 1000),
    ]
    rows = []
    discrepancies = 0

    for q in range(1, 12):
        for g in gammas:
            a, b = g.numerator, g.denominator
            u_star = (q * a) // (b - a)
            is_tie = ((q * a) % (b - a) == 0) and (u_star > 0)
            leftmost_mode = (u_star - 1) if is_tie else u_star

            # Check exact integer ratio K_q(u+1) vs K_q(u):
            # K_q(u+1) / K_q(u) = (a * (u + q + 1)) / (b * (u + 1))
            # K_q(u+1) >= K_q(u) <-> q*a >= (u+1)*(b-a)
            # Check strict decrease immediately after rightmost mode u_star:
            if not (q * a < (u_star + 1) * (b - a)):
                discrepancies += 1
            # Check exact K_q comparison via Fraction at u_star, u_star+1, leftmost_mode, leftmost_mode-1
            def K_exact(u: int) -> Fraction:
                return Fraction(math.comb(u + q, q)) * (g ** u)

            if not (K_exact(u_star + 1) < K_exact(u_star)):
                discrepancies += 1
            if is_tie:
                if not (K_exact(u_star - 1) == K_exact(u_star)):
                    discrepancies += 1
            elif u_star > 0:
                if not (K_exact(u_star - 1) < K_exact(u_star)):
                    discrepancies += 1
            if leftmost_mode > 0:
                if not (K_exact(leftmost_mode - 1) < K_exact(leftmost_mode)):
                    discrepancies += 1

            rows.append({
                "q": q,
                "gamma_str": f"{a}/{b}",
                "gamma_float": float(g),
                "rightmost_mode": u_star,
                "leftmost_mode": leftmost_mode,
                "has_adjacent_tie": is_tie,
                "finite_S960_observable_mode": min(u_star, 959),
            })

    assert len(rows) == 77, f"Expected 77 configs, got {len(rows)}"
    assert discrepancies == 0, f"Wavefront regression had {discrepancies} discrepancies"

    # Mandatory fixtures
    by_key = {(r["q"], r["gamma_str"]): r for r in rows}
    assert by_key[(11, "47/50")]["rightmost_mode"] == 172 and not by_key[(11, "47/50")]["has_adjacent_tie"]
    assert by_key[(11, "197/200")]["rightmost_mode"] == 722 and not by_key[(11, "197/200")]["has_adjacent_tie"]
    assert by_key[(11, "999/1000")]["rightmost_mode"] == 10989
    assert by_key[(11, "999/1000")]["leftmost_mode"] == 10988
    assert by_key[(11, "999/1000")]["has_adjacent_tie"] is True
    assert by_key[(11, "999/1000")]["finite_S960_observable_mode"] == 959

    return {
        "total_configs_checked": len(rows),
        "discrepancies": discrepancies,
        "mandatory_fixtures": {
            "q11_gamma094": by_key[(11, "47/50")],
            "q11_gamma0985": by_key[(11, "197/200")],
            "q11_gamma0999": by_key[(11, "999/1000")],
        },
        "rows": rows,
    }


def build_fig03_envelope_data() -> dict:
    """Compute exact removal fractions R_j(H, S) for all 11 upstream sources j=1..11 + uniform mixture at L=12, S=960."""
    L = 12
    S = 960
    H_grid = list(range(0, 961, 20))
    source_curves = {}
    for j in range(1, L):
        q = L - j  # effective depth 11 down to 1
        tot = math.comb(S + q - 1, q)
        vals = [math.comb(H + q - 1, q) / tot for H in H_grid]
        h50 = next(H for H in range(S + 1) if 2 * math.comb(H + q - 1, q) >= tot)
        source_curves[f"j{j}"] = {"source_layer": j, "effective_depth_q": q, "h50_tokens": h50, "removal_vals": vals}

    # Mixed-source curve: equal-weight mixture d = (1, ..., 1) AND inverse-scaled mixture where all layers contribute equal initial terminal weight
    d_unif = (1,) * (L - 1)
    unif_vals = [float(normalized_removal_fraction(d_unif, H, S)) for H in H_grid]
    unif_h50 = next(H for H in range(S + 1) if normalized_removal_fraction(d_unif, H, S) >= Fraction(1, 2))

    # Balanced-terminal-weight mixture (each of the 11 sources has equal terminal weight w_j = 1/11)
    bal_vals = [sum(source_curves[f"j{j}"]["removal_vals"][idx] for j in range(1, L)) / (L - 1) for idx in range(len(H_grid))]
    # Exact h50 for balanced terminal weights
    bal_h50 = next(
        H for H in range(S + 1)
        if sum(Fraction(math.comb(H + (L - j) - 1, L - j), math.comb(S + (L - j) - 1, L - j)) for j in range(1, L)) >= Fraction(L - 1, 2)
    )

    return {
        "L": L,
        "S": S,
        "H_grid": H_grid,
        "source_curves": source_curves,
        "uniform_d_mixture": {"h50_tokens": unif_h50, "removal_vals": unif_vals},
        "balanced_weight_mixture": {"h50_tokens": bal_h50, "removal_vals": bal_vals},
    }


def main() -> None:
    print("Running Part B: Exhaustive Mixed-Source Regression (497,280 cases)...", flush=True)
    res_b = part_b_exhaustive_mixed_source_regression()
    print(f"  [PASS] Part B: {res_b['total_cases_checked']:,} cases, discrepancies={res_b['discrepancies']}", flush=True)
    print(f"    Counterexample (l=3,S=2,H=1,d=(1,1)): R_mix={res_b['counterexample_l3_S2_H1_d11']['R_mix']} vs single={res_b['counterexample_l3_S2_H1_d11']['R_single_source']}", flush=True)
    print(f"    L=12, S=960 halving horizons: {res_b['L12_S960_halving_horizons']}", flush=True)

    print("Running Part C: Exact Rational Erlang-Wavefront Regression (77 configs)...", flush=True)
    res_c = part_c_exact_rational_wavefront_regression()
    print(f"  [PASS] Part C: {res_c['total_configs_checked']} configs, discrepancies={res_c['discrepancies']}", flush=True)
    for k, v in res_c["mandatory_fixtures"].items():
        print(f"    {k}: rightmost={v['rightmost_mode']}, leftmost={v['leftmost_mode']}, tie={v['has_adjacent_tie']}, obs_S960={v['finite_S960_observable_mode']}", flush=True)

    fig3_data = build_fig03_envelope_data()
    print(f"  [OK] Fig3 envelope data: balanced_weight_h50={fig3_data['balanced_weight_mixture']['h50_tokens']}, uniform_d_h50={fig3_data['uniform_d_mixture']['h50_tokens']}", flush=True)

    out = {
        "part_b_mixed_source": res_b,
        "part_c_rational_wavefront": res_c,
        "fig03_L12_S960_envelope": fig3_data,
    }
    p = OUT_DIR / "results_mixed_source_and_wavefront.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
