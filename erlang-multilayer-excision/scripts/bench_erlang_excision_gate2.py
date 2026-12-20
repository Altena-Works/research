"""
Gate 2 Verification: Multi-Layer Nonlinear Gated-DeltaNet & Block-Triangular Lifting (L=12)
  - Fast-decay DeltaNet  (gamma=0.940, T=1024, span=[200, 264), suffix=760)
  - Mid-decay DeltaNet   (gamma=0.985, T=1536, span=[512, 576), suffix=960)
  - Slow-decay DeltaNet  (gamma=0.999, T=1536, span=[512, 576), suffix=960)
  - Block-Triangular L=12 Monoid Lifting via ImmutableAffineSegTree on unaligned span [129, 193)
    across contractive, orthogonal reflection diagonal (gamma=1, beta=2), and singular
    orthogonal projector diagonal (gamma=1, beta=1) configurations.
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


def run_deltanet_regime(gamma: float, T: int, exc_l: int, exc_r: int, horizons: list[int], seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    L = 12
    d = 12
    beta = 0.65
    alpha_res = 0.45
    I_d = np.eye(d, dtype=np.float64)

    X = rng.standard_normal((T, d)) / math.sqrt(d)
    Wk = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wv = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wq = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]
    Wo = [rng.standard_normal((d, d)) / math.sqrt(d) for _ in range(L)]

    def rollout(skip: bool):
        H_prev = X.copy()
        final_S = np.zeros((L, d, d), dtype=np.float64)
        all_A, all_B = [], []
        S_prefix = np.zeros((L, d, d), dtype=np.float64)
        for l in range(L):
            S = np.zeros((d, d), dtype=np.float64)
            H_out = np.zeros((T, d), dtype=np.float64)
            A_arr = np.zeros((T, d, d), dtype=np.float64)
            B_arr = np.zeros((T, d, d), dtype=np.float64)
            for t in range(T):
                if t == exc_l:
                    S_prefix[l] = S.copy()
                if skip and (exc_l <= t < exc_r):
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
                    # Normalize state readout slightly for gamma=1.0 stability
                    y = S @ q
                    y = y / (1.0 + 0.1 * np.linalg.norm(y))
                    H_out[t] = x_in + alpha_res * (Wo[l] @ silu(y))
                A_arr[t] = A_t
                B_arr[t] = B_t
            final_S[l] = S
            all_A.append(A_arr)
            all_B.append(B_arr)
            H_prev = H_out
        return final_S, S_prefix, all_A, all_B

    _, S_prefix, A_orig, B_orig = rollout(skip=False)
    S_true, _, _, _ = rollout(skip=True)
    suffix_len = T - exc_r

    rows = []
    for H_win in horizons:
        if exc_r + H_win > T:
            continue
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
                    y = S @ q
                    y = y / (1.0 + 0.1 * np.linalg.norm(y))
                    H_out[idx] = x_in + alpha_res * (Wo[l] @ silu(y))
                S_cur[l] = S
                H_win_prev = H_out

        layer_errs = []
        for l in range(L):
            S = S_cur[l].copy()
            for t in range(t_stitch, T):
                S = A_orig[l][t] @ S + B_orig[l][t]
            err = float(np.linalg.norm(S - S_true[l]) / (np.linalg.norm(S_true[l]) + 1e-15))
            layer_errs.append(err)

        rows.append({
            "horizon_H": H_win,
            "frac_suffix_pct": 100.0 * H_win / suffix_len,
            "layer1_err": layer_errs[0],
            "layer6_err": layer_errs[5],
            "layer12_err": layer_errs[11],
            "max_err": float(max(layer_errs)),
        })

    return {
        "gamma": gamma,
        "T": T,
        "exc_span": [exc_l, exc_r],
        "suffix_len": suffix_len,
        "erlang_peak_L12": (11.0 * gamma / (1.0 - gamma)) if gamma < 1.0 else float("inf"),
        "rows": rows,
    }


from verify_arbitrary_span_excision import ImmutableAffineSegTree, make_lifted_model


def run_block_triangular_regime(gamma: float, beta: float, label: str, T: int = 1024, exc_l: int = 129, exc_r: int = 193) -> dict:
    """Verify arbitrary unaligned-span Block-Triangular L=12 Monoid Lifting via ImmutableAffineSegTree."""
    rng = np.random.default_rng(777)
    L, d, W = 12, 4, 4
    D = L * d
    X_full = rng.standard_normal((T, d)) / math.sqrt(d)
    _, stem_fn, make_monoid = make_lifted_model(L, d, W, gamma, beta, seed=777)

    leaf_M = np.empty((T, D, D), dtype=np.float64)
    leaf_b = np.empty((T, D), dtype=np.float64)
    for t in range(T):
        u, _ = stem_fn(lambda i: X_full[i], t)
        leaf_M[t], leaf_b[t] = make_monoid(u)

    tree = ImmutableAffineSegTree(leaf_M, leaf_b)
    _, Z_lift, stats = tree.excise_arbitrary_span(X_full, exc_l, exc_r, W, stem_fn, make_monoid)

    # Independent sequential counterfactual rollout
    X_cf = np.concatenate([X_full[:exc_l], X_full[exc_r:]], axis=0)
    Z_true = np.zeros(D, dtype=np.float64)
    for t in range(len(X_cf)):
        u, _ = stem_fn(lambda i: X_cf[i], t)
        M_t, b_t = make_monoid(u)
        Z_true = M_t @ Z_true + b_t

    errs = [
        float(np.linalg.norm(Z_lift[l * d : (l + 1) * d] - Z_true[l * d : (l + 1) * d]) / max(1.0, float(np.linalg.norm(Z_true[l * d : (l + 1) * d]))))
        for l in range(L)
    ]
    return {
        "label": label,
        "gamma": gamma,
        "beta": beta,
        "span": [exc_l, exc_r],
        "nontrivial_compositions": stats["nontrivial_compositions"],
        "composition_upper_bound": 2 * tree.h + min(W - 1, T - exc_r) + 1,
        "full_suffix_steps": T - exc_r,
        "layer1_err": errs[0],
        "layer6_err": errs[5],
        "layer12_err": errs[11],
        "max_err": float(max(errs)),
    }


def main() -> None:
    # Regime I: fast decay gamma=0.94, T=1024, exc=[200, 264) (suffix=760)
    r1 = run_deltanet_regime(0.94, T=1024, exc_l=200, exc_r=264, horizons=[0, 32, 64, 128, 256])
    # Regime II: intermediate decay gamma=0.985, T=1536, exc=[512, 576) (suffix=960)
    r2 = run_deltanet_regime(0.985, T=1536, exc_l=512, exc_r=576, horizons=[0, 64, 128, 256, 384, 512, 640])
    # Regime III: slow decay gamma=0.999, T=1536, exc=[512, 576) (suffix=960 << Erlang peak 10989)
    r3 = run_deltanet_regime(0.999, T=1536, exc_l=512, exc_r=576, horizons=[0, 64, 128, 256, 512, 768])

    # Block-Triangular L=12 Monoid Lifting on UNALIGNED [129, 193) across ALL regimes
    # including orthogonal reflection diagonal (gamma=1, beta=2) and singular projector diagonal (gamma=1, beta=1)!
    bt_results = [
        run_block_triangular_regime(0.94, 0.8, "fast_contractive"),
        run_block_triangular_regime(0.985, 0.8, "mid_contractive"),
        run_block_triangular_regime(0.999, 0.8, "slow_contractive"),
        run_block_triangular_regime(1.0, 2.0, "orthogonal_reflection_diag"),
        run_block_triangular_regime(1.0, 1.0, "singular_projector_diag"),
    ]

    out = {"regime1_fast": r1, "regime2_mid": r2, "regime3_slow": r3, "block_triangular_all_regimes": bt_results}
    (OUT_DIR / "results_3regime_phase_transition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    for tag, r in [("REGIME I (gamma=0.94, suf=760)", r1), ("REGIME II (gamma=0.985, suf=960)", r2), ("REGIME III (gamma=0.999, suf=960)", r3)]:
        print(f"=== {tag} | Erlang L12 Peak={r['erlang_peak_L12']:.1f} ===")
        for row in r["rows"]:
            print(f"  H={row['horizon_H']:3d} ({row['frac_suffix_pct']:4.1f}%): L1={row['layer1_err']:.2e}, L6={row['layer6_err']:.2e}, L12={row['layer12_err']:.2e}, max={row['max_err']:.2e}")
    print("=== BLOCK-TRIANGULAR L=12 MONOID LIFTING (UNALIGNED [129,193), IMMUTABLE SEGTREE) ===")
    for b in bt_results:
        print(f"  {b['label']} (gamma={b['gamma']:.3f}, beta={b['beta']:.1f}, comps={b['nontrivial_compositions']}): L1={b['layer1_err']:.2e}, L6={b['layer6_err']:.2e}, L12={b['layer12_err']:.2e}, MAX={b['max_err']:.2e}")


if __name__ == "__main__":
    main()
