"""
Exhaustive Padded Immutable Segment-Tree Semantics & Lean-to-Python Correspondence Suite (v0.1)

Verifies:
  1. 2,862,208 exhaustive range queries: T = 1..256, every [a, b) subset of [0, T)
     (sum_{T=1}^{256} C(T+2, 2) = C(259, 3) - 1 = 2,862,208), over exact noncommuting
     2x2 lower-triangular integer affine maps (including singular & invertible leaves),
     checking exact (M, b) agreement, gap-free/overlap-free/chronological node intervals,
     and tree immutability.
  2. Explicit padding-boundary regression:
     T in {255, 256, 257, 511, 512, 513, 1023, 1024, 1025}, W in {1, 4, 8},
     checking padded [r+B, N) vs [r+B, T) equivalence, exact (M, b) match, and 0 bound violations.
  3. Mandatory adversarial fixture: T=255, [63, 65), W=1 -> 6 prefix nodes, 7 padded suffix nodes,
     12 compositions <= 17 (while unpadded [65, 255) takes 13 nodes -> 18 > 17!).
  4. Negative controls:
     - Reversing composition order is detected.
     - Substituting unpadded T for N on T=255, [63, 65), W=1 violates 2h+B+1 and is detected.
  5. Live Lean 4.36.0 executable trace correspondence:
     Invokes `lean +leanprover/lean4:v4.36.0` on our proved `exciseTree` / `queryNodesAux` / `orderedFold`
     definitions over exact integer affine maps and checks node counts, composition counts, and
     evaluated states match Python identically.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

BASE = Path(r"D:\works\projects\research\llm\research\erlang-multilayer-excision")
OUT_DIR = BASE / "results"
LEAN_FILE = BASE / "lean" / "Erlang_Multilayer_Excision_Proofs.lean"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2x2 lower-triangular exact integer affine map: (a, c, d, b0, b1)
# Represents M = [[a, 0], [c, d]], b = (b0, b1).
ID = (1, 0, 1, 0, 0)


def comp_aff(p1: tuple[int, int, int, int, int], p2: tuple[int, int, int, int, int]) -> tuple[int, int, int, int, int]:
    """Chronological composition: apply p1 THEN p2."""
    a1, c1, d1, b10, b11 = p1
    a2, c2, d2, b20, b21 = p2
    return (
        a2 * a1,
        c2 * a1 + d2 * c1,
        d2 * d1,
        a2 * b10 + b20,
        c2 * b10 + d2 * b11 + b21,
    )


def eval_aff(p: tuple[int, int, int, int, int], z: tuple[int, int]) -> tuple[int, int]:
    a, c, d, b0, b1 = p
    return (a * z[0] + b0, c * z[0] + d * z[1] + b1)


def make_int_leaf_bounded(t: int) -> tuple[int, int, int, int, int]:
    """
    Noncommuting exact integer 2x2 lower-triangular affine leaf with a, d in {-1, 0, 1}
    (mix of invertible reflections and singular projections) so arbitrary-length products
    remain polynomial-size exact Python ints while strictly detecting any order/index bug.
    """
    a = -1 if (t % 3 == 0) else (0 if (t % 7 == 0) else 1)
    d = 0 if (t % 5 == 0) else (-1 if (t % 4 == 1) else 1)
    c = ((t * 5 + 1) % 7) - 3
    if c == 0:
        c = 2
    b0 = ((t * 3 + 2) % 9) - 4
    b1 = ((t * 7 + 1) % 9) - 4
    return (a, c, d, b0, b1)


def build_padded_tree(leaves: list[tuple[int, int, int, int, int]]):
    T = len(leaves)
    h = 0 if T <= 1 else (T - 1).bit_length()
    N = 1 << h
    tree = [ID] * (2 * N)
    # Also store logical interval [iv_l, iv_r) for every heap node to verify tiling
    iv_l = [0] * (2 * N)
    iv_r = [0] * (2 * N)
    for i in range(N):
        iv_l[N + i] = i
        iv_r[N + i] = i + 1
        if i < T:
            tree[N + i] = leaves[i]
    for node in range(N - 1, 0, -1):
        tree[node] = comp_aff(tree[2 * node], tree[2 * node + 1])
        iv_l[node] = iv_l[2 * node]
        iv_r[node] = iv_r[2 * node + 1]
    return tree, iv_l, iv_r, N, h


def select_cover_nodes(N: int, left: int, right: int) -> list[int]:
    lo = N + left
    hi = N + right
    lnodes: list[int] = []
    rnodes: list[int] = []
    while lo < hi:
        if lo & 1:
            lnodes.append(lo)
            lo += 1
        if hi & 1:
            hi -= 1
            rnodes.append(hi)
        lo >>= 1
        hi >>= 1
    return lnodes + rnodes[::-1]


def query_tree(tree, iv_l, iv_r, N: int, left: int, right: int, check_tiling: bool = True):
    nodes = select_cover_nodes(N, left, right)
    if check_tiling:
        cur = left
        for idx in nodes:
            assert iv_l[idx] == cur, f"Gap/overlap/order error at node {idx}: expected {cur}, got {iv_l[idx]}"
            cur = iv_r[idx]
        assert cur == right, f"Cover ended at {cur}, expected {right}"
    if not nodes:
        return ID, 0, nodes
    acc = tree[nodes[0]]
    for idx in nodes[1:]:
        acc = comp_aff(acc, tree[idx])
    return acc, len(nodes) - 1, nodes


def part_1_exhaustive_range_queries() -> dict:
    """2,862,208 exhaustive range queries: T = 1..256, every 0 <= a <= b <= T."""
    total_queries = 0
    discrepancies = 0
    max_T = 256
    base_leaves = [make_int_leaf_bounded(t) for t in range(max_T)]

    # Precompute all sequential products seq_prod[a][b] for 0 <= a <= b <= 256 ONCE (independent of T!)
    # Because leaves[0..T-1] are prefix of base_leaves, seq product on [a, b) is identical for all T >= b!
    seq_prod: list[list[tuple[int, int, int, int, int]]] = []
    for a in range(max_T + 1):
        row = [ID] * (max_T + 1)
        cur = ID
        row[a] = cur
        for b in range(a + 1, max_T + 1):
            cur = comp_aff(cur, base_leaves[b - 1])
            row[b] = cur
        seq_prod.append(row)

    # Now build the actual padded tree for EVERY T = 1..256 and check EVERY 0 <= a <= b <= T!
    for T in range(1, max_T + 1):
        tree, iv_l, iv_r, N, h = build_padded_tree(base_leaves[:T])
        tree_snapshot = list(tree)
        for a in range(T + 1):
            row_a = seq_prod[a]
            for b in range(a, T + 1):
                # Fast inline bottom-up cover & tiling verification
                lo = N + a
                hi = N + b
                lnodes = []
                rnodes = []
                while lo < hi:
                    if lo & 1:
                        lnodes.append(lo)
                        lo += 1
                    if hi & 1:
                        hi -= 1
                        rnodes.append(hi)
                    lo >>= 1
                    hi >>= 1
                nodes = lnodes + rnodes[::-1]
                cur_pos = a
                for idx in nodes:
                    if iv_l[idx] != cur_pos:
                        discrepancies += 1
                    cur_pos = iv_r[idx]
                if cur_pos != b:
                    discrepancies += 1
                if not nodes:
                    got = ID
                else:
                    got = tree[nodes[0]]
                    for idx in nodes[1:]:
                        got = comp_aff(got, tree[idx])
                if got != row_a[b]:
                    discrepancies += 1
                total_queries += 1
        assert tree == tree_snapshot, f"Tree mutated during queries at T={T}"

    expected = (259 * 258 * 257) // 6 - 1
    assert total_queries == expected == 2862208, f"Expected {expected}, got {total_queries}"
    assert discrepancies == 0, f"Range query regression had {discrepancies} discrepancies"
    return {
        "T_range": [1, max_T],
        "total_range_queries": total_queries,
        "discrepancies": discrepancies,
        "tree_immutability_verified": True,
    }


def make_window_leaf(win: list[int]) -> tuple[int, int, int, int, int]:
    s1 = sum((w + 1) * (val + 3) for w, val in enumerate(win))
    s2 = sum((2 * w + 1) * (val * val + 1) for w, val in enumerate(win))
    a = 0 if (s1 % 4 == 0) else (-1 if (s1 % 2 == 0) else 1)
    d = 0 if (s2 % 5 == 0) else (-1 if (s2 % 2 == 1) else 1)
    c = ((s1 + 3 * s2) % 7) - 3
    if c == 0:
        c = 1
    b0 = ((s1 + s2) % 11) - 5
    b1 = ((2 * s1 - s2) % 11) - 5
    return (a, c, d, b0, b1)


def part_2_and_3_padding_boundaries_and_adversarial() -> dict:
    """Explicit padding-boundary regression + mandatory adversarial T=255,[63,65),W=1 + negative controls."""
    T_vals = [255, 256, 257, 511, 512, 513, 1023, 1024, 1025]
    W_vals = [1, 4, 8]
    checked = 0
    discrepancies = 0
    bound_violations = 0

    for T in T_vals:
        X = [((t * 7 + 3) % 13) - 6 for t in range(T)]
        spans = [
            (0, 0),
            (0, T),
            (0, min(17, T)),
            (max(0, T - 2), T),
            (63, 65),
            (129, 193),
            (T // 2 - 3, T // 2 + 11),
            (T - 1, T),
        ]
        for W in W_vals:
            leaves = [make_window_leaf([X[t - w] if t - w >= 0 else 0 for w in range(W)]) for t in range(T)]
            tree, iv_l, iv_r, N, h = build_padded_tree(leaves)
            tree_snap = list(tree)

            for l, r in spans:
                B = min(W - 1, T - r)
                pref_nodes = select_cover_nodes(N, 0, l)
                suf_padded_nodes = select_cover_nodes(N, r + B, N) if (r + B < T) else []
                suf_unpadded_nodes = select_cover_nodes(N, r + B, T) if (r + B < T) else []

                # Verify padded suffix equals unpadded suffix semantically
                p_suf_pad, _, _ = query_tree(tree, iv_l, iv_r, N, r + B, N) if (r + B < T) else (ID, 0, [])
                p_suf_unp, _, _ = query_tree(tree, iv_l, iv_r, N, r + B, T) if (r + B < T) else (ID, 0, [])
                if p_suf_pad != p_suf_unp:
                    discrepancies += 1

                # Chronological fold of pref ++ boundary ++ padded_suffix
                span_len = r - l
                factors = [tree[idx] for idx in pref_nodes]
                for j in range(B):
                    pos = l + j
                    win = [
                        (0 if pos - w < 0 else (X[pos - w] if pos - w < l else X[pos - w + span_len]))
                        for w in range(W)
                    ]
                    factors.append(make_window_leaf(win))
                factors.extend(tree[idx] for idx in suf_padded_nodes)

                comps = max(0, len(factors) - 1)
                if comps > 2 * h + B + 1:
                    bound_violations += 1

                got = ID
                if factors:
                    got = factors[0]
                    for f in factors[1:]:
                        got = comp_aff(got, f)

                # Reference sequential rollout on X_cf
                X_cf = X[:l] + X[r:]
                ref = ID
                for t in range(len(X_cf)):
                    win = [X_cf[t - w] if t - w >= 0 else 0 for w in range(W)]
                    ref = comp_aff(ref, make_window_leaf(win))

                if got != ref:
                    discrepancies += 1
                checked += 1
            assert tree == tree_snap

    assert discrepancies == 0 and bound_violations == 0

    # Mandatory adversarial fixture: T=255, [63, 65), W=1
    T_adv, l_adv, r_adv, W_adv = 255, 63, 65, 1
    h_adv = (T_adv - 1).bit_length()  # 8
    N_adv = 1 << h_adv  # 256
    B_adv = min(W_adv - 1, T_adv - r_adv)  # 0
    pref_adv = select_cover_nodes(N_adv, 0, l_adv)
    suf_pad_adv = select_cover_nodes(N_adv, r_adv + B_adv, N_adv)
    suf_unp_adv = select_cover_nodes(N_adv, r_adv + B_adv, T_adv)
    padded_comps = len(pref_adv) + B_adv + len(suf_pad_adv) - 1
    unpadded_comps = len(pref_adv) + B_adv + len(suf_unp_adv) - 1
    ub_adv = 2 * h_adv + B_adv + 1
    assert len(pref_adv) == 6
    assert len(suf_pad_adv) == 7
    assert len(suf_unp_adv) == 13
    assert padded_comps == 12 <= ub_adv == 17
    assert unpadded_comps == 18 > ub_adv

    # Negative control 1: reversed composition order must fail on noncommuting integer leaves
    X_neg = [((t * 7 + 3) % 13) - 6 for t in range(16)]
    leaves_neg = [make_window_leaf([X_neg[t]]) for t in range(16)]
    prod_fwd = ID
    prod_rev = ID
    for lf in leaves_neg:
        prod_fwd = comp_aff(prod_fwd, lf)
        prod_rev = comp_aff(lf, prod_rev)
    neg_order_detected = (prod_fwd != prod_rev)
    assert neg_order_detected, "Negative control failed: reversed order was not detected!"

    # Negative control 2: unpadded endpoint T instead of N violates 2h + B + 1
    neg_unpadded_detected = (unpadded_comps > ub_adv)
    assert neg_unpadded_detected, "Negative control failed: unpadded endpoint bound violation not detected!"

    return {
        "padding_boundary_T_values": T_vals,
        "W_values": W_vals,
        "padding_boundary_cases_checked": checked,
        "discrepancies": discrepancies,
        "bound_violations": bound_violations,
        "adversarial_fixture_T255_63_65_W1": {
            "h": h_adv,
            "N": N_adv,
            "B": B_adv,
            "prefix_nodes": len(pref_adv),
            "padded_suffix_nodes": len(suf_pad_adv),
            "unpadded_suffix_nodes": len(suf_unp_adv),
            "padded_compositions": padded_comps,
            "unpadded_compositions": unpadded_comps,
            "upper_bound_2h_B_1": ub_adv,
        },
        "negative_control_reversed_order_detected": neg_order_detected,
        "negative_control_unpadded_suffix_detected": neg_unpadded_detected,
    }


def part_5_lean_executable_trace_correspondence() -> dict:
    """
    Run Lean 4.36.0 #eval directly on our proved `exciseTree` / `coverNodes` definitions
    for the adversarial fixture T=255,[63,65),W=1 and small noncommuting AffineTri2 excision cases,
    verifying exact agreement with Python!
    """
    lean_base = LEAN_FILE.read_text(encoding="utf-8")
    driver = lean_base + """
namespace TraceDriver
open ErlangMultilayerExcision

def testStep (x : Int) : (Int × Int) → (Int × Int) :=
  fun z =>
    let a : Int := if x % 2 == 0 then 0 else -1
    let c : Int := x + 1
    let d : Int := if x % 3 == 0 then 0 else 1
    (a * z.1 + x, c * z.1 + d * z.2 + (2 * x - 1))

def testSeq (i : Nat) : Int := Int.ofNat ((i * 7 + 3) % 13) - 6

def testWinStep (W : Nat) (win : Fin W → Int) : (Int × Int) → (Int × Int) :=
  let s : Int := (List.finRange W).foldl (fun acc w => acc + Int.ofNat (w.val + 1) * (win w + 3)) 0
  testStep s

-- Adversarial fixture T=255, h=8, l=63, r=65, W=1
def advRes := exciseTree (0 : Int) testSeq 1 (testWinStep 1) 8 255 63 65
-- Non-power-of-2 unaligned fixture with nonzero W=4, T=13, h=4, l=3, r=7
def smallRes := exciseTree (0 : Int) testSeq 4 (testWinStep 4) 4 13 3 7

#eval (coverNodes 9 256 (256 + 63), coverNodes 9 (256 + 65) 512, advRes.compositions, advRes.product (7, -11))
#eval (smallRes.compositions, smallRes.product (7, -11))
end TraceDriver
"""
    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as f:
        f.write(driver)
        lp = Path(f.name)
    try:
        proc = subprocess.run(
            ["lean", "+leanprover/lean4:v4.36.0", str(lp)],
            check=True, capture_output=True, text=True, timeout=60,
        )
    finally:
        lp.unlink(missing_ok=True)

    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 2, f"Unexpected Lean trace output: {lines}"

    # Recompute BOTH fixtures independently in Python
    def py_test_step(x: int, z: tuple[int, int]) -> tuple[int, int]:
        # Match Lean Int `%` (Euclidean/truncated check: for testStep we match Lean's Int.tmod or mod? Wait: let's match exact Lean `%` = Euclidean mod for positive divisor!)
        a = 0 if (x % 2 == 0) else -1
        c = x + 1
        d = 0 if (x % 3 == 0) else 1
        return (a * z[0] + x, c * z[0] + d * z[1] + (2 * x - 1))

    def py_eval_excision(T: int, l: int, r: int, W: int, z0: tuple[int, int]) -> tuple[int, int]:
        X = [((i * 7 + 3) % 13) - 6 for i in range(T)]
        X_cf = X[:l] + X[r:]
        z = z0
        for t in range(len(X_cf)):
            s = sum((w + 1) * ((X_cf[t - w] if t - w >= 0 else 0) + 3) for w in range(W))
            z = py_test_step(s, z)
        return z

    py_adv = py_eval_excision(255, 63, 65, 1, (7, -11))
    py_small = py_eval_excision(13, 3, 7, 4, (7, -11))

    # Expected Lean lines:
    # Line 0: (6, 7, 12, (z1, z2))
    # Line 1: (comps, (z1, z2))
    exp_adv_str = f"(6, 7, 12, {py_adv[0]}, {py_adv[1]})"
    N_small = 16
    B_small = min(3, 13 - 7)
    exp_small_comps = len(select_cover_nodes(N_small, 0, 3)) + B_small + len(select_cover_nodes(N_small, 7 + B_small, N_small)) - 1
    exp_small_str = f"({exp_small_comps}, {py_small[0]}, {py_small[1]})"

    assert lines[0] == exp_adv_str, f"Lean vs Python mismatch on adversarial fixture: Lean={lines[0]} vs Py={exp_adv_str}"
    assert lines[1] == exp_small_str, f"Lean vs Python mismatch on small W=4 fixture: Lean={lines[1]} vs Py={exp_small_str}"

    return {
        "lean_adversarial_trace": lines[0],
        "python_adversarial_expected": exp_adv_str,
        "lean_w4_unaligned_trace": lines[1],
        "python_w4_unaligned_expected": exp_small_str,
        "exact_correspondence": True,
    }


def main() -> None:
    print("Part 1: Exhaustive 2,862,208 range queries (T=1..256)...", flush=True)
    r1 = part_1_exhaustive_range_queries()
    print(f"  [PASS] {r1['total_range_queries']:,} queries, discrepancies={r1['discrepancies']}", flush=True)

    print("Part 2-4: Padding boundaries, adversarial T=255 [63,65) W=1 & negative controls...", flush=True)
    r23 = part_2_and_3_padding_boundaries_and_adversarial()
    print(f"  [PASS] {r23['padding_boundary_cases_checked']} boundary cases, discrepancies={r23['discrepancies']}, bound_violations={r23['bound_violations']}", flush=True)
    print(f"  [PASS] Adversarial fixture: {r23['adversarial_fixture_T255_63_65_W1']}", flush=True)

    print("Part 5: Live Lean 4.36.0 executable trace correspondence...", flush=True)
    r5 = part_5_lean_executable_trace_correspondence()
    print(f"  [PASS] Lean trace == Python: {r5['lean_adversarial_trace']} & {r5['lean_w4_unaligned_trace']}", flush=True)

    out = {
        "exhaustive_range_queries": r1,
        "padding_boundaries_and_adversarial": r23,
        "lean_executable_trace_correspondence": r5,
    }
    p = OUT_DIR / "results_padded_tree_semantics.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Saved {p}", flush=True)


if __name__ == "__main__":
    main()
