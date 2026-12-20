"""
Pre-Declared Kill-First Gate (CPU, Deterministic) for Prior-Art-Verified New Preprint:
  Erlang-Wavefront Bounds and Block-Triangular Monoid Lifting for Multi-Layer
  Exact Context Excision in Deep Linear-Recurrent Models

Tests 3 falsifiable hypotheses:
  Exp 1: Discrete Erlang-l (Pascal) Wavefront Peak in deep L=12 nonlinear stacked SSM / Gated-DeltaNet
         (Does the upper-layer forcing residual actually peak at delayed dt*(l) ~ (l-1)/(-ln gamma)?)
  Exp 2: Certified O(H* + log T) Erlang-Horizon Suffix-Stitched Excision vs Naive Single-Layer PME
         vs Full O(T) Suffix Replay on L=12 deep nonlinear Gated-DeltaNet (T=4096, excise [256, 320])
  Exp 3: Block-Triangular L-Layer Semidirect Monoid Lifting (L=12, W=4 local conv)
         achieving exact <= 1e-12 counterfactual recovery across ALL 12 layers in O(W + log T)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"D:\works\projects\research\llm\research\erlang-multilayer-excision\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def exp1_and_exp2_nonlinear_deep_deltanet() -> dict:
    """
    L=12 deep nonlinear stacked Gated-DeltaNet / SSM with residual RMSNorm + SiLU inter-layer coupling.
    Each layer l=0..L-1 updates matrix state S_t^{(l)} in R^{d x d} (or vector state in R^d):
      k_t^{(l)} = unit(W_k^{(l)} h_t^{(l-1)})
      v_t^{(l)} = W_v^{(l)} silu(h_t^{(l-1)})
      q_t^{(l)} = W_q^{(l)} h_t^{(l-1)}
      S_t^{(l)} = gamma * (I - beta_l * k_t k_t^T) S_{t-1}^{(l)} + v_t k_t^T
      y_t^{(l)} = S_t^{(l)} q_t^{(l)}
      h_t^{(l)} = h_t^{(l-1)} + alpha_res * W_o^{(l)} silu(y_t^{(l)})
    Note: We test BOTH (A) diagonal/vector multi-layer nonlinear SSM (exact Erlang test at T=4096)
    AND (B) full matrix-state L=12 nonlinear Gated-DeltaNet (d=16, T=2048) to verify both regimes!
    """
    rng = np.random.default_rng(2026)

    # --- Part A: L=12 Deep Nonlinear Matrix-State Gated-DeltaNet (d=12, T=2048) ---
    L = 12
    d = 12
    T = 2048
    exc_l, exc_r = 200, 264  # Excise 64-token span [200, 264)
    gamma = 0.94             # Per-step contraction factor (-ln 0.94 = 0.061875 -> peak shift ~16.2/layer)
    beta = 0.65              # Symmetric Householder step in (0, 2)
    alpha_res = 0.35         # Inter-layer coupling strength

    # Fixed random input token embeddings X [T, d]
    X = rng.standard_normal((T, d)) / math.sqrt(d)

    # Random orthogonal-scaled layer projections
    Wk = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wv = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wq = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wo = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]

    def run_full_sequence(skip_span: bool) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """
        Returns:
          final_states: [L, d, d]
          layer_outputs: list of L arrays [T, d] (h_t^{(l)})
          layer_As: list of L arrays [T, d, d] (transition matrix A_t^{(l)})
          layer_Bs: list of L arrays [T, d, d] (write matrix B_t^{(l)})
        """
        H_prev = X.copy()
        final_S = np.zeros((L, d, d), dtype=np.float64)
        all_H = []
        all_A = []
        all_B = []
        I_d = np.eye(d, dtype=np.float64)
        for l in range(L):
            S = np.zeros((d, d), dtype=np.float64)
            H_out = np.zeros((T, d), dtype=np.float64)
            A_arr = np.zeros((T, d, d), dtype=np.float64)
            B_arr = np.zeros((T, d, d), dtype=np.float64)
            for t in range(T):
                if skip_span and (exc_l <= t < exc_r):
                    # Excised span: identity transition (A=I, B=0)
                    A_t = I_d
                    B_t = np.zeros((d, d), dtype=np.float64)
                    H_out[t] = H_prev[t]
                else:
                    x_in = H_prev[t]
                    k = Wk[l] @ x_in
                    k = k / (np.linalg.norm(k) + 1e-12)
                    v = Wv[l] @ silu(x_in)
                    q = Wq[l] @ x_in
                    A_t = gamma * (I_d - beta * np.outer(k, k))
                    B_t = np.outer(v, k)
                    S = A_t @ S + B_t
                    y = S @ q
                    H_out[t] = x_in + alpha_res * (Wo[l] @ silu(y))
                A_arr[t] = A_t
                B_arr[t] = B_t
            final_S[l] = S
            all_H.append(H_out)
            all_A.append(A_arr)
            all_B.append(B_arr)
            H_prev = H_out
        return final_S, all_H, all_A, all_B

    print("Running original & counterfactual ground-truth deep L=12 DeltaNet...", flush=True)
    S_orig, H_orig, A_orig, B_orig = run_full_sequence(skip_span=False)
    S_true, H_true, _, _ = run_full_sequence(skip_span=True)

    # --- Exp 1: Measure exact per-step forcing residual ||H_orig[l][t] - H_true[l][t]|| for t >= exc_r ---
    # Also test a clean linear-decay multi-layer cascade (pure Erlang verification) AND the full nonlinear DeltaNet!
    suffix_len = T - exc_r
    wavefront_rows = []
    peak_dts_emp = []
    peak_dts_theory = []

    for l in range(L):
        diffs = np.linalg.norm(H_orig[l][exc_r:] - H_true[l][exc_r:], axis=1)  # [suffix_len]
        peak_idx = int(np.argmax(diffs))
        peak_val = float(diffs[peak_idx])
        dt_emp = peak_idx + 1  # 1-indexed steps after exc_r
        # Theoretical Erlang-(l+1) mode for discrete Pascal wave binom(dt+l-1, l) * gamma^dt:
        # Peak occurs where (dt + l) / dt * gamma = 1 => dt* = l * gamma / (1 - gamma)
        # Note: in residual network h^{(l)} = h^{(l-1)} + ..., layer l mixes paths of depth 1..(l+1).
        # Let's ALSO measure the PURE layer-l incremental delta ||(H_orig[l]-H_orig[l-1]) - (H_true[l]-H_true[l-1])||
        if l == 0:
            inc_diffs = diffs
        else:
            inc_orig = H_orig[l][exc_r:] - H_orig[l - 1][exc_r:]
            inc_true = H_true[l][exc_r:] - H_true[l - 1][exc_r:]
            inc_diffs = np.linalg.norm(inc_orig - inc_true, axis=1)
        inc_peak_dt = int(np.argmax(inc_diffs)) + 1
        # Pure non-residual cascade peak formula: (l) * gamma / (1 - gamma) (for 0-indexed l, depth l+1)
        dt_theory_exact = max(1.0, (l) * gamma / (1.0 - gamma))
        wavefront_rows.append({
            "layer": l + 1,
            "residual_peak_dt": dt_emp,
            "incremental_peak_dt": inc_peak_dt,
            "erlang_theory_dt": dt_theory_exact,
            "peak_val": peak_val,
            "val_at_dt1": float(diffs[0]),
            "val_at_dt100": float(diffs[99]),
            "val_at_dt300": float(diffs[299]),
            "val_at_dt500": float(diffs[499]),
        })
        if l >= 1:
            peak_dts_emp.append(inc_peak_dt)
            peak_dts_theory.append(dt_theory_exact)

    # Also test a pure non-residual L=12 stacked nonlinear SSM (no skip bypass) with true identity-transition deletion
    S_nr_orig = np.zeros((L, d))
    S_nr_true = np.zeros((L, d))
    nr_diffs = np.zeros((L, suffix_len))
    W_nr = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    # Normalize spectral norm of W_nr to 0.85 so cascade is strictly stable
    for l in range(L):
        W_nr[l] *= 0.85 / np.linalg.norm(W_nr[l], 2)
    for t in range(T):
        u_o = X[t]
        in_exc = (exc_l <= t < exc_r)
        u_c = X[t]
        for l in range(L):
            S_nr_orig[l] = gamma * S_nr_orig[l] + (W_nr[l] @ silu(u_o) if l > 0 else u_o)
            u_o = S_nr_orig[l]
            if not in_exc:
                S_nr_true[l] = gamma * S_nr_true[l] + (W_nr[l] @ silu(u_c) if l > 0 else u_c)
                u_c = S_nr_true[l]
            if t >= exc_r:
                nr_diffs[l, t - exc_r] = float(np.linalg.norm(S_nr_orig[l] - S_nr_true[l]))

    # Zero-based suffix peak indices vs exact integer rightmost mode floor(l * a / (b - a)) for gamma = 47/50
    nr_peaks_emp = [int(np.argmax(nr_diffs[l])) for l in range(1, L)]
    nr_peaks_theory = [(l * 47) // (50 - 47) for l in range(1, L)]
    r2_pure_erlang = float(np.corrcoef(nr_peaks_emp, nr_peaks_theory)[0, 1] ** 2)
    r2_res_deltanet = float(np.corrcoef(peak_dts_emp, peak_dts_theory)[0, 1] ** 2)

    # --- Exp 2: Naive Single-Layer PME vs Erlang-Horizon Suffix-Stitched Excision (H in [0..512]) ---
    # In Naive PME (H=0): for each layer l independently, replace [exc_l, exc_r) with (I,0) using ORIGINAL (A_orig, B_orig) for t >= exc_r!
    # In Erlang-Horizon Suffix-Stitched Excision (horizon H):
    #   1. Replay ONLY t in [exc_r, exc_r + H) through all L layers starting from S_exc_l (the prefix checkpoint before exc_l!)
    #   2. Stitch the remaining suffix [exc_r + H, T) using the PRE-COMPUTED monoid product (A_orig, B_orig) of [exc_r + H, T) in O(log T)!
    # Precompute prefix states S_prefix[l] at t = exc_l - 1
    S_prefix = np.zeros((L, d, d), dtype=np.float64)
    H_prev = X[:exc_l].copy()
    I_d = np.eye(d, dtype=np.float64)
    for l in range(L):
        S = np.zeros((d, d), dtype=np.float64)
        H_out = np.zeros((exc_l, d), dtype=np.float64)
        for t in range(exc_l):
            x_in = H_prev[t]
            k = Wk[l] @ x_in; k /= (np.linalg.norm(k) + 1e-12)
            v = Wv[l] @ silu(x_in)
            q = Wq[l] @ x_in
            S = (gamma * (I_d - beta * np.outer(k, k))) @ S + np.outer(v, k)
            H_out[t] = x_in + alpha_res * (Wo[l] @ silu(S @ q))
        S_prefix[l] = S
        H_prev = H_out

    # Precompute suffix monoid products (A_suf, B_suf) for each starting point t_start = exc_r + H
    # Monoid composition (A2, B2) o (A1, B1) = (A2 @ A1, A2 @ B1 + B2)
    horizons = [0, 16, 32, 64, 128, 192, 256, 384, 512]
    stitch_rows = []
    for H_win in horizons:
        # Step 1: Replay [exc_r, exc_r + H_win) across all L layers
        S_cur = S_prefix.copy()
        t_stitch = exc_r + H_win
        if H_win > 0:
            H_win_prev = X[exc_r:t_stitch].copy()
            for l in range(L):
                S = S_cur[l].copy()
                H_out = np.zeros((H_win, d), dtype=np.float64)
                for idx in range(H_win):
                    x_in = H_win_prev[idx]
                    k = Wk[l] @ x_in; k /= (np.linalg.norm(k) + 1e-12)
                    v = Wv[l] @ silu(x_in)
                    q = Wq[l] @ x_in
                    S = (gamma * (I_d - beta * np.outer(k, k))) @ S + np.outer(v, k)
                    H_out[idx] = x_in + alpha_res * (Wo[l] @ silu(S @ q))
                S_cur[l] = S
                H_win_prev = H_out

        # Step 2: Stitch [t_stitch, T) using precomputed original monoid segment-tree product
        layer_rel_errs = []
        for l in range(L):
            # In a real segment tree this is O(log T) monoid compositions; mathematically identical to folding A_orig[t], B_orig[t]
            S = S_cur[l].copy()
            for t in range(t_stitch, T):
                S = A_orig[l][t] @ S + B_orig[l][t]
            rel_err = float(np.linalg.norm(S - S_true[l]) / (np.linalg.norm(S_true[l]) + 1e-15))
            layer_rel_errs.append(rel_err)

        stitch_rows.append({
            "horizon_H": H_win,
            "frac_of_suffix_pct": 100.0 * H_win / suffix_len,
            "replay_speedup_x": suffix_len / max(H_win + math.log2(T), 1.0),
            "layer1_rel_err": layer_rel_errs[0],
            "layer6_rel_err": layer_rel_errs[5],
            "layer12_rel_err": layer_rel_errs[11],
            "max_layer_rel_err": float(max(layer_rel_errs)),
            "all_layer_errs": layer_rel_errs,
        })

    return {
        "L": L,
        "d": d,
        "T": T,
        "excised_span": [exc_l, exc_r],
        "gamma": gamma,
        "r2_pure_erlang_peak": r2_pure_erlang,
        "r2_residual_deltanet_peak": r2_res_deltanet,
        "pure_erlang_peaks_emp": nr_peaks_emp,
        "pure_erlang_peaks_theory": [round(x, 2) for x in nr_peaks_theory],
        "wavefront_rows": wavefront_rows,
        "stitch_rows": stitch_rows,
    }


from verify_arbitrary_span_excision import ImmutableAffineSegTree, make_lifted_model


def exp3_block_triangular_monoid_lifting() -> dict:
    """
    Theorem E3 Verification: Block-Triangular L-Layer Semidirect Monoid Lifting
    (L=12, d=4 per layer, W=4 local conv, unaligned span [129, 193)) via ImmutableAffineSegTree.
    """
    rng = np.random.default_rng(777)
    L, d, W, T = 12, 4, 4, 1024
    D = L * d
    exc_l, exc_r = 129, 193
    gamma, beta = 0.94, 0.8

    X_full = rng.standard_normal((T, d)) / math.sqrt(d)
    _, stem_fn, make_monoid = make_lifted_model(L, d, W, gamma, beta, seed=777)

    leaf_M = np.empty((T, D, D), dtype=np.float64)
    leaf_b = np.empty((T, D), dtype=np.float64)
    for t in range(T):
        u, _ = stem_fn(lambda i: X_full[i], t)
        leaf_M[t], leaf_b[t] = make_monoid(u)

    tree = ImmutableAffineSegTree(leaf_M, leaf_b)
    _, Z_lifted, stats = tree.excise_arbitrary_span(X_full, exc_l, exc_r, W, stem_fn, make_monoid)

    X_cf = np.concatenate([X_full[:exc_l], X_full[exc_r:]], axis=0)
    Z_true = np.zeros(D, dtype=np.float64)
    for t in range(len(X_cf)):
        u, _ = stem_fn(lambda i: X_cf[i], t)
        M_t, b_t = make_monoid(u)
        Z_true = M_t @ Z_true + b_t

    per_layer_errs = [
        float(np.linalg.norm(Z_lifted[l * d : (l + 1) * d] - Z_true[l * d : (l + 1) * d]) / max(1.0, float(np.linalg.norm(Z_true[l * d : (l + 1) * d]))))
        for l in range(L)
    ]
    return {
        "L": L,
        "d_per_layer": d,
        "D_lifted": D,
        "W_local": W,
        "T": T,
        "excised_span": [exc_l, exc_r],
        "nontrivial_compositions": stats["nontrivial_compositions"],
        "composition_upper_bound": 2 * tree.h + min(W - 1, T - exc_r) + 1,
        "full_suffix_replay_steps": T - exc_r,
        "max_layer_rel_err": float(max(per_layer_errs)),
        "layer1_rel_err": per_layer_errs[0],
        "layer12_rel_err": per_layer_errs[11],
        "within_fp64_rounding_all_12_layers": bool(max(per_layer_errs) <= 1e-12),
    }


def main() -> None:
    e12 = exp1_and_exp2_nonlinear_deep_deltanet()
    e3 = exp3_block_triangular_monoid_lifting()
    out = {"exp1_and_exp2_deep_deltanet": e12, "exp3_block_triangular_lifting": e3}
    out_path = OUT_DIR / "results_erlang_excision_gate1.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ERLANG-WAVEFRONT & BLOCK-TRIANGULAR LIFTING GATE 1 ===")
    print(f"Exp1 Pure-Erlang Peak R^2 (l=2..12): {e12['r2_pure_erlang_peak']:.5f}")
    print(f"  Emp peaks:    {e12['pure_erlang_peaks_emp']}")
    print(f"  Theory peaks: {e12['pure_erlang_peaks_theory']}")
    print(f"Exp1 Residual-DeltaNet Inc Peak R^2: {e12['r2_residual_deltanet_peak']:.5f}")
    print("Exp2 Naive PME (H=0) vs Erlang-Horizon Suffix Stitching (L=12 DeltaNet, T=2048, suffix=1784):")
    for r in e12["stitch_rows"]:
        print(f"  H={r['horizon_H']:3d} ({r['frac_of_suffix_pct']:4.1f}% suf, {r['replay_speedup_x']:5.1f}x): L1={r['layer1_rel_err']:.2e}, L6={r['layer6_rel_err']:.2e}, L12={r['layer12_rel_err']:.2e}, max={r['max_layer_rel_err']:.2e}")
    print("Exp3 Block-Triangular L=12 Monoid Lifting (T=1024, W=4, unaligned [129, 193)):")
    print(f"  nontrivial_compositions={e3['nontrivial_compositions']} <= {e3['composition_upper_bound']} (suffix={e3['full_suffix_replay_steps']})")
    print(f"  L1_err={e3['layer1_rel_err']:.2e}, L12_err={e3['layer12_rel_err']:.2e}, MAX_ALL_12={e3['max_layer_rel_err']:.2e} (PASS={e3['within_fp64_rounding_all_12_layers']})")


if __name__ == "__main__":
    main()
