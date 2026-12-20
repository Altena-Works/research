"""
Independent Exact-Rational Verification of the Physical-Decay Cascade & Truncated Replay Bridge (v0.1)

Exhaustively verifies 825,360 exact-rational replay cases:
  - Target depth l in 2..7
  - Suffix length S in 1..16
  - Replay horizon H in 0..S inclusive
  - Rational decay gamma in {1/2, 9/10, 47/50, 197/200, 999/1000}
  - Every nonzero nonnegative upstream source vector d in {0, 1, 2}^{l-1}
  - Exact count: 5 * sum_{S=1}^{16}(S+1) * sum_{m=1}^{6}(3^m - 1) = 5 * 152 * 1086 = 825,360.

Verifies zero discrepancies for:
  1. Physical state recurrence vs. source superposition.
  2. Stitched terminal error vs. sourcewise binomial difference.
  3. Time-dependent integer numerator D_hat / E_hat vs. rational state * b^n.
  4. Decay independence of normalized removal across all 5 rational decays.
  5. Both mixed-source envelope inequalities, both extremizers, and exact endpoints.
  6. Target-layer boundary invariance when varying d_l independently.
Plus all 9 mandatory fixtures and 2 negative controls (previous-token coupling & 1-token boundary shift).
"""
from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

OUT_DIR = Path(r"D:\works\projects\research\llm\research\erlang-multilayer-excision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_physical_cascade_rational(d_full: tuple[int, ...], gamma: Fraction, Smax: int) -> list[list[Fraction]]:
    """
    Token-by-token physical cascade recurrence:
      delta_j(0) = d_j
      delta_1(n+1) = gamma * delta_1(n)
      delta_j(n+1) = gamma * delta_j(n) + delta_{j-1}(n+1)  (j >= 2)
    Returns delta[j][n] for j = 0..len(d_full)-1, n = 0..Smax.
    """
    L = len(d_full)
    delta = [[Fraction(0)] * (Smax + 1) for _ in range(L)]
    for j in range(L):
        delta[j][0] = Fraction(d_full[j])
    for n in range(Smax):
        delta[0][n + 1] = gamma * delta[0][n]
        for j in range(1, L):
            delta[j][n + 1] = gamma * delta[j][n] + delta[j - 1][n + 1]
    return delta


def run_scaled_cascade_int(d_full: tuple[int, ...], a: int, Smax: int) -> list[list[int]]:
    """
    Time-dependent denominator b^n integer numerator recurrence (matches Lean `scaledCascade`):
      D_hat_j(0) = d_j
      D_hat_1(n+1) = a * D_hat_1(n)
      D_hat_j(n+1) = a * D_hat_j(n) + D_hat_{j-1}(n+1)
    """
    L = len(d_full)
    D = [[0] * (Smax + 1) for _ in range(L)]
    for j in range(L):
        D[j][0] = d_full[j]
    for n in range(Smax):
        D[0][n + 1] = a * D[0][n]
        for j in range(1, L):
            D[j][n + 1] = a * D[j][n] + D[j - 1][n + 1]
    return D


def run_stitched_replay_rational(delta_up: list[Fraction], gamma: Fraction, H: int, S: int) -> Fraction:
    """e_l(H) = 0; e_l(n+1) = gamma * e_l(n) + delta_{l-1}(n+1) for H <= n < S."""
    e = Fraction(0)
    for n in range(H, S):
        e = gamma * e + delta_up[n + 1]
    return e


def closed_form_A(d_up: tuple[int, ...], x: int) -> int:
    m = len(d_up)  # m = l - 1
    return sum(d_up[j] * math.comb(x + (m - j) - 1, m - j) for j in range(m))


def part_exhaustive_825360() -> dict:
    gammas = [
        Fraction(1, 2),
        Fraction(9, 10),
        Fraction(47, 50),
        Fraction(197, 200),
        Fraction(999, 1000),
    ]
    Smax = 16
    cases = 0
    discrepancies = 0

    # Precompute powers of a and b and binomials for speed
    pow_g = {g: [g ** n for n in range(Smax + 1)] for g in gammas}
    pow_a = {g: [g.numerator ** n for n in range(Smax + 1)] for g in gammas}
    pow_b = {g: [g.denominator ** n for n in range(Smax + 1)] for g in gammas}

    for l in range(2, 8):
        m = l - 1
        # Precompute comb(n + q - 1, q) for q = 1..m, n = 0..Smax
        C_tbl = [[(1 if q == 0 else math.comb(n + q - 1, q)) for n in range(Smax + 1)] for q in range(m + 1)]
        for d_up in itertools.product((0, 1, 2), repeat=m):
            if all(v == 0 for v in d_up):
                continue
            is_first = (d_up[0] > 0) and all(v == 0 for v in d_up[1:])
            is_last = (d_up[m - 1] > 0) and all(v == 0 for v in d_up[:-1])

            # Precompute closed-form A_l(x) for x = 0..Smax
            A_vals = [sum(d_up[j] * C_tbl[m - j][x] for j in range(m)) for x in range(Smax + 1)]
            # Precompute decay-independent expected removal fraction R_expected[S][H]
            R_expected = [
                [Fraction(A_vals[H], A_vals[S]) for H in range(S + 1)] if S >= 1 else []
                for S in range(Smax + 1)
            ]

            for g in gammas:
                a, b = g.numerator, g.denominator
                pg = pow_g[g]
                pa = pow_a[g]
                pb = pow_b[g]

                # 1. Physical cascade & integer numerator (cached across all S, H)
                delta = run_physical_cascade_rational(d_up, g, Smax)
                D_int = run_scaled_cascade_int(d_up, a, Smax)

                # Check physical state recurrence vs source superposition & D_hat == b^n * delta
                for n in range(1, Smax + 1):
                    sup_int = sum(d_up[j] * math.comb(n + (m - 1 - j) - 1, m - 1 - j) for j in range(m))
                    if delta[m - 1][n] != pg[n] * sup_int:
                        discrepancies += 1
                    if D_int[m - 1][n] != delta[m - 1][n] * pb[n]:
                        discrepancies += 1

                delta_up = delta[m - 1]
                D_up = D_int[m - 1]

                # Sweep H = 0..Smax, advancing S from H..Smax in O(1) per step!
                # First compute E0[S] = E_l(0, S) for S = 1..Smax
                E0 = [Fraction(0)] * (Smax + 1)
                e0_cur = Fraction(0)
                e0_int = 0
                for S in range(1, Smax + 1):
                    e0_cur = g * e0_cur + delta_up[S]
                    e0_int = a * e0_int + D_up[S]
                    E0[S] = e0_cur
                    if e0_cur != pg[S] * A_vals[S]:
                        discrepancies += 1
                    if e0_int != pa[S] * A_vals[S]:
                        discrepancies += 1

                for H in range(0, Smax + 1):
                    e_cur = Fraction(0)
                    e_int = 0
                    for S in range(max(1, H), Smax + 1):
                        if S > H:
                            e_cur = g * e_cur + delta_up[S]
                            e_int = a * e_int + D_up[S]
                        # 2. Stitched terminal error vs sourcewise binomial difference
                        diff_A = A_vals[S] - A_vals[H]
                        if e_cur != pg[S] * diff_A:
                            discrepancies += 1
                        # 3. Time-dependent integer numerator vs rational state * b^S
                        if e_int != pa[S] * diff_A or e_int != e_cur * pb[S]:
                            discrepancies += 1
                        # 4. Decay independence of normalized removal across all 5 gammas
                        R_got = Fraction(1) - (e_cur / E0[S])
                        if R_got != R_expected[S][H]:
                            discrepancies += 1
                        # 5. Endpoints, envelope inequalities, and extremizers
                        if H == 0 and R_got != 0:
                            discrepancies += 1
                        if H == S and R_got != 1:
                            discrepancies += 1
                        R_low = Fraction(C_tbl[m][H], C_tbl[m][S])
                        R_high = Fraction(H, S)
                        if not (R_low <= R_got <= R_high):
                            discrepancies += 1
                        if is_first and R_got != R_low:
                            discrepancies += 1
                        if is_last and R_got != R_high:
                            discrepancies += 1
                        cases += 1

    # 6. Target-layer boundary invariance when varying d_l independently
    target_inv_checks = 0
    for l in range(2, 8):
        d_up = tuple((j % 2) + 1 for j in range(l - 1))
        for g in gammas:
            base_delta = run_physical_cascade_rational(d_up + (0,), g, 12)
            base_E = run_stitched_replay_rational(base_delta[l - 2], g, 4, 12)
            for d_l_val in [1, 5, -7, 13]:
                mod_delta = run_physical_cascade_rational(d_up + (d_l_val,), g, 12)
                mod_E = run_stitched_replay_rational(mod_delta[l - 2], g, 4, 12)
                if mod_E != base_E:
                    discrepancies += 1
                target_inv_checks += 1

    expected_cases = 5 * sum(S + 1 for S in range(1, Smax + 1)) * sum((3 ** m) - 1 for m in range(1, 7))
    assert cases == expected_cases == 825360, f"Expected {expected_cases}, got {cases}"
    assert discrepancies == 0, f"Bridge verification had {discrepancies} discrepancies"
    return {
        "layers_range": [2, 7],
        "S_range": [1, Smax],
        "gammas": [f"{g.numerator}/{g.denominator}" for g in gammas],
        "total_replay_cases_checked": cases,
        "target_layer_invariance_checks": target_inv_checks,
        "discrepancies": discrepancies,
    }


def part_fixtures_and_negative_controls() -> dict:
    g = Fraction(47, 50)  # 0.94

    def eval_fixture(d_up: tuple[int, ...], S: int, H: int, gam: Fraction):
        delta = run_physical_cascade_rational(d_up, gam, S)
        E0 = run_stitched_replay_rational(delta[-1], gam, 0, S)
        EH = run_stitched_replay_rational(delta[-1], gam, H, S)
        R = None if E0 == 0 else (Fraction(1) - EH / E0)
        return E0, EH, R

    # Fixture 1: l=3, S=2, H=1, d=(1,1) -> E(0,2)=5*g^2, E(1,2)=3*g^2, R=2/5
    E0_11, EH_11, R_11 = eval_fixture((1, 1), 2, 1, g)
    assert E0_11 == 5 * (g ** 2) and EH_11 == 3 * (g ** 2) and R_11 == Fraction(2, 5)

    # Fixture 2: l=3, S=2, H=1, d=(1,0) -> R=1/3
    _, _, R_10 = eval_fixture((1, 0), 2, 1, g)
    assert R_10 == Fraction(1, 3)

    # Fixture 3: l=3, S=2, H=1, d=(0,1) -> R=1/2
    _, _, R_01 = eval_fixture((0, 1), 2, 1, g)
    assert R_01 == Fraction(1, 2)

    # Fixture 4: signed l=3, S=2, d=(2,-3) -> E(0,2)=0, R=None
    E0_sgn, _, R_sgn = eval_fixture((2, -3), 2, 1, g)
    assert E0_sgn == 0 and R_sgn is None

    # Fixture 5: all-zero sources -> E=0, R=None
    E0_z, EH_z, R_z = eval_fixture((0, 0), 2, 1, g)
    assert E0_z == 0 and EH_z == 0 and R_z is None

    # Fixture 6 & 7: modes at gamma=47/50 for q=3 (tied 46,47) and q=0 (unique 0)
    def K_exact(q: int, u: int, gam: Fraction) -> Fraction:
        return Fraction(math.comb(u + q, q)) * (gam ** u)

    assert K_exact(3, 45, g) < K_exact(3, 46, g) == K_exact(3, 47, g) > K_exact(3, 48, g)
    assert K_exact(0, 0, g) > K_exact(0, 1, g)

    # Fixture 8 & 9: l=12, S=960 first source (901 < 1/2 <= 902) and last source (480)
    tot_1 = math.comb(960 + 10, 11)
    R_901 = Fraction(math.comb(901 + 10, 11), tot_1)
    R_902 = Fraction(math.comb(902 + 10, 11), tot_1)
    assert R_901 < Fraction(1, 2) <= R_902
    assert Fraction(479, 960) < Fraction(1, 2) <= Fraction(480, 960)

    # Negative Control 1: substitute previous-token lower-layer state delta_{j-1}(n) instead of delta_{j-1}(n+1)
    d_nc = (1, 1)
    delta_true = run_physical_cascade_rational(d_nc, g, 4)
    delta_prev = [[Fraction(0)] * 5 for _ in range(2)]
    delta_prev[0][0] = Fraction(1)
    delta_prev[1][0] = Fraction(1)
    for n in range(4):
        delta_prev[0][n + 1] = g * delta_prev[0][n]
        delta_prev[1][n + 1] = g * delta_prev[1][n] + delta_prev[0][n]  # BUG: n instead of n+1
    nc1_detected = (delta_prev[1][2] != delta_true[1][2])
    assert nc1_detected

    # Negative Control 2: shift replay boundary by 1 token (H+1 instead of H)
    E_true = run_stitched_replay_rational(delta_true[1], g, 1, 2)
    E_shifted = run_stitched_replay_rational(delta_true[1], g, 2, 2)
    nc2_detected = (E_shifted != E_true)
    assert nc2_detected

    return {
        "l3_S2_H1_d11": {"R": str(R_11), "E0_div_g2": int(E0_11 / (g ** 2)), "EH_div_g2": int(EH_11 / (g ** 2))},
        "l3_S2_H1_d10": str(R_10),
        "l3_S2_H1_d01": str(R_01),
        "signed_l3_S2_d2_neg3": {"E0": int(E0_sgn), "R": R_sgn},
        "all_zero": {"E0": int(E0_z), "R": R_z},
        "mode_q3_gamma47_50_tied": [46, 47],
        "mode_q0_gamma47_50_unique": 0,
        "L12_S960_first_source_h50": 902,
        "L12_S960_last_source_h50": 480,
        "negative_control_prev_token_detected": nc1_detected,
        "negative_control_shifted_boundary_detected": nc2_detected,
    }


def main() -> None:
    print("Running Exhaustive 825,360-Case Physical-Replay Bridge Verification...", flush=True)
    r_ex = part_exhaustive_825360()
    print(f"  [PASS] {r_ex['total_replay_cases_checked']:,} replay cases + {r_ex['target_layer_invariance_checks']} target-invariance checks, discrepancies={r_ex['discrepancies']}", flush=True)

    print("Running 9 Mandatory Fixtures & 2 Negative Controls...", flush=True)
    r_fx = part_fixtures_and_negative_controls()
    print(f"  [PASS] All 9 fixtures + 2 negative controls passed: {r_fx}", flush=True)

    out = {"exhaustive_bridge": r_ex, "fixtures_and_negative_controls": r_fx}
    p = OUT_DIR / "results_physical_replay_bridge.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
