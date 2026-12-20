"""
Consolidated Deterministic CPU Verification Suite for Wave-3 Preprint v0.1:
  krylov-multilayer-adapter:
    "Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and
     Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition"

Zero GPU. Pure NumPy FP64 deterministic verification writing `results/results_krylov_v01.json`:
  Exp 1: Cross-Layer Bilinear Cascade Scaling under strict per-layer orthogonality
         (incoherent random orthogonal W_l -> Theta(L eps^2), coherent involution -> Theta(L^2 eps^2)
          for L>=4, and amplifying 1.06x W_l -> exponential blowup).
  Exp 2: Sharp Krylov / Propagated-Observability Rank-Depth Ceiling at d=64, r=4 (L_max = d/r = 16):
         Per-layer ortho vs. Propagated Observability-Kernel Lifting (<=2.14e-15 for L<=16,
         discontinuous jump at L=17) vs. Schur-Invariant Block Isolation (shared W, <=3.11e-15 at L=32).
  Exp 2b: Transported Subspace Isolation on Heterogeneous Orthogonal Backbones (d=64, r=4, L in {16, 17, 32}):
         Freezes effective constraint rank rho_* = r = 4 across arbitrary depth while keeping all 4
         intra-layer orthogonality conditions (I_AB ~ 3.48e-15 at L=32), vs. Fixed Random B (rank-saturated
         cliff) vs. 1-Layer Cyclic Shifted control (same intra-layer ortho & singular values, I_AB ~ 1.22e-2).
  Exp 3: Super-Ceiling Mitigation ((L-1)r > d, L in {20, 24, 32}):
         Per-layer ortho vs. Observability-Gramian Truncation vs. Gramian + Rank-2r / Full
         Quadratic Bilinear Correction across flat orthogonal and decaying power-law W_l.
  Exp 3b: Post-Ceiling Interference Rank Law & Exact Compensation (KMA-4b..4d):
         (3b-A) Audit of existing 6 Exp 3 super-ceiling conditions: exact O(L) recurrence Q_L vs pair-sum C_1,
                rank(Q_L) = rank(M_L), rank-2r residual Frobenius tail (39.6-55.3%), and scaling orders
                (raw ~2.00, rank-2r ~2.00, full quadratic C_1 ~3.00).
         (3b-B) Depth staircase L=17..24 (d=64, r=4) across both spectra verifying rank(Q_L) = rank(M_L)
                = min(d, 2r(L - floor(d/r))_+) = 8, 16, ..., 64 and rank-2r exact all-order compensation at L=17.
         (3b-C) Deterministic block-swap sharpness witness attaining exact rank 2rm for m=1..8 with cond=1.0.
  Exp 4: Nonlinear SwiGLU Hadamard-Gate Support Obstruction (d_ff=128..2048) & Exact RMSNorm
         Radial Dilution Law (R^2 = 1.000000, max err <= 1.11e-16).
  Exp 4b: Full SwiGLU Mixed Hessian & Output-Cancellation Hierarchy (KMA-5c..5e):
         (4b-A) Crossed-support counterexample (disjoint input/gate/value supports yet D^2F = 1),
                odd-order local output cancellation (quadratic 2.004, cubic 3.000, quintic 5.000),
                and sign-paired exact cancellation control (max abs <= 5.55e-17).
         (4b-B) Exact O(L) analytical mixed-Hessian reconstruction of the 12L frozen dense SwiGLU
                stack from Exp 5 (central-diff err 3.28e-7, order 2.000; gate-curvature vs
                gate-value cross-coupling ablation: 9.71% vs 99.50% error).
  Exp 5: Frozen-Backbone Nonlinear Hessian Obstruction D^2 f_l(h_l)[delta_A, delta_B] != 0:
         (a) Zero-downstream-adapter 12-layer anatomy across 5 architectures:
             linear, dense_swiglu_only, dense_rmsnorm_swiglu, block_expert_shared_rmsnorm,
             block_expert_decoupled_rmsnorm across eps in {0.01, 0.04, 0.08, 0.16}.
         (b) Late-Layer Top-k injection depth sweep on dense 12L RMSNorm+SwiGLU (eps=0.08).
  Exp 6: Exact Combinatorial Monomial Enumeration check:
         (N+1)^L - N*2^L + N - 1 cross-adapter monomials and N*(2^L - L - 1) self-cascade monomials.
  Exp 6b: Pure N-Way Multi-Adapter Interference under Exact Proper-Subset Cancellation (KMA-1d..f):
         Recursive shear-commutator construction for N in {3, 4, 5, 6} (d = 3N+1, L = 3*2^(N-1)-2, r=1)
         preserving all 4 intra-layer ortho conditions and exact 0 on every proper mixed subset (2 <= |S| < N)
         while producing exact M_[N](t) = (prod t_i) E_{N,0} (measured orders 3.000..6.000) vs Star control
         agreeing bit-for-bit on all proper subsets yet zero on [N].
  Exp 7: Shared-RMSNorm Quadratic-Cubic Mixed-Hessian Dichotomy & Depth-Induced Reactivation:
         (7A) Exact local RMSNorm mixed-Hessian classification (generic, one-tangent -> O(t^2);
              double-tangent, stabilizer exception -> O(t^3) with analytic leading coefficient verification).
         (7B) Depth-induced reactivation on frozen 12L block-expert stacks (mutually tangent inputs:
              order 3.000 at depth 1 -> order 1.999 at depth 12 under Shared RMSNorm vs machine-zero
              under Decoupled Block-RMSNorm).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def rand_ortho(rng: np.random.Generator, d: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q


def rmsnorm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=0, keepdims=True) + eps)
    return x / rms


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def make_strict_per_layer_ortho_adapters(
    rng: np.random.Generator, L: int, d: int, r: int, eps: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    assert 2 * r <= d
    ad_A, ad_B = [], []
    for _ in range(L):
        Q, _ = np.linalg.qr(rng.standard_normal((d, 2 * r)))
        QA, QB = Q[:, :r], Q[:, r : 2 * r]
        MA, _ = np.linalg.qr(rng.standard_normal((r, r)))
        MB, _ = np.linalg.qr(rng.standard_normal((r, r)))
        ad_A.append((math.sqrt(eps) * (QA @ MA), math.sqrt(eps) * QA.T))
        ad_B.append((math.sqrt(eps) * (QB @ MB), math.sqrt(eps) * QB.T))
    return ad_A, ad_B


def forward_linear_stack(
    W_list: list[np.ndarray],
    ad_A: list[tuple[np.ndarray, np.ndarray]] | None,
    ad_B: list[tuple[np.ndarray, np.ndarray]] | None,
    X: np.ndarray,
) -> np.ndarray:
    H = X.copy()
    for l, W in enumerate(W_list):
        out = W @ H
        if ad_A is not None:
            out = out + ad_A[l][0] @ (ad_A[l][1] @ H)
        if ad_B is not None:
            out = out + ad_B[l][0] @ (ad_B[l][1] @ H)
        H = out
    return H


def compute_pure_interference(
    W_list: list[np.ndarray],
    ad_A: list[tuple[np.ndarray, np.ndarray]],
    ad_B: list[tuple[np.ndarray, np.ndarray]],
    X: np.ndarray,
) -> dict:
    F0 = forward_linear_stack(W_list, None, None, X)
    FA = forward_linear_stack(W_list, ad_A, None, X)
    FB = forward_linear_stack(W_list, None, ad_B, X)
    FAB = forward_linear_stack(W_list, ad_A, ad_B, X)
    diff = FAB - FA - FB + F0
    rel_x = float(np.mean(np.linalg.norm(diff, axis=0) / np.linalg.norm(X, axis=0)))
    rel_f0 = float(np.mean(np.linalg.norm(diff, axis=0) / np.linalg.norm(F0, axis=0)))
    eff_sum = np.linalg.norm(FA - F0, axis=0) + np.linalg.norm(FB - F0, axis=0) + 1e-18
    rel_eff = float(np.mean(np.linalg.norm(diff, axis=0) / eff_sum))
    max_intra = 0.0
    for (BA, AA), (BB, AB) in zip(ad_A, ad_B):
        dA, dB = BA @ AA, BB @ AB
        max_intra = max(
            max_intra,
            float(np.linalg.norm(dA.T @ dB, ord=2)),
            float(np.linalg.norm(dA @ dB.T, ord=2)),
            float(np.linalg.norm(dA @ dB, ord=2)),
            float(np.linalg.norm(dB @ dA, ord=2)),
        )
    return {
        "I_AB_rel_x": rel_x,
        "I_AB_rel_f0": rel_f0,
        "I_AB_rel_adapter_eff": rel_eff,
        "max_intra_layer_overlap": max_intra,
    }


def build_observability_matrix(
    W_list: list[np.ndarray], A_down_list: list[np.ndarray], i: int
) -> np.ndarray:
    L = len(W_list)
    d = W_list[0].shape[0]
    blocks = []
    T = np.eye(d)
    for j in range(i + 1, L):
        blocks.append(A_down_list[j] @ T)
        T = W_list[j] @ T
    return np.vstack(blocks) if blocks else np.zeros((0, d))


def nullspace_basis(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    d = M.shape[1]
    if M.shape[0] == 0:
        return np.eye(d)
    _, s, Vt = np.linalg.svd(M, full_matrices=True)
    rank = int(np.sum(s > tol))
    return Vt[rank:, :].T


def build_propagated_nullspace_lifting(
    rng: np.random.Generator, W_list: list[np.ndarray], r: int, eps: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]], dict]:
    L = len(W_list)
    d = W_list[0].shape[0]
    ad_B = []
    for _ in range(L):
        QB, _ = np.linalg.qr(rng.standard_normal((d, r)))
        MB, _ = np.linalg.qr(rng.standard_normal((r, r)))
        ad_B.append((math.sqrt(eps) * (QB @ MB), math.sqrt(eps) * QB.T))

    A_B_list = [ab for _, ab in ad_B]
    B_B_list = [bb for bb, _ in ad_B]

    ad_A = []
    min_obs_null_dim, min_ctrl_null_dim = d, d
    for i in range(L):
        O_i = build_observability_matrix(W_list, A_B_list, i)
        N_obs = nullspace_basis(O_i)
        min_obs_null_dim = min(min_obs_null_dim, N_obs.shape[1])

        ctrl_blocks = []
        for k in range(i):
            T = np.eye(d)
            for m in range(k + 1, i):
                T = W_list[m] @ T
            ctrl_blocks.append((T @ B_B_list[k]).T)
        C_i = np.vstack(ctrl_blocks) if ctrl_blocks else np.zeros((0, d))
        N_ctrl = nullspace_basis(C_i)
        min_ctrl_null_dim = min(min_ctrl_null_dim, N_ctrl.shape[1])

        def pick_r(M: np.ndarray, N_null: np.ndarray) -> np.ndarray:
            if N_null.shape[1] >= r:
                Z, _ = np.linalg.qr(rng.standard_normal((N_null.shape[1], r)))
                return N_null @ Z
            _, _, Vt = np.linalg.svd(M, full_matrices=True)
            return Vt[-r:, :].T

        U_A = pick_r(O_i, N_obs)
        V_A = pick_r(C_i, N_ctrl)
        MA, _ = np.linalg.qr(rng.standard_normal((r, r)))
        ad_A.append((math.sqrt(eps) * (U_A @ MA), math.sqrt(eps) * V_A.T))

    return ad_A, ad_B, {
        "min_obs_null_dim": int(min_obs_null_dim),
        "min_ctrl_null_dim": int(min_ctrl_null_dim),
        "sub_ceiling_exact_feasible": bool(min_obs_null_dim >= r and min_ctrl_null_dim >= r),
    }


def build_schur_invariant_block_adapters(
    rng: np.random.Generator, W_shared: np.ndarray, L: int, r: int, eps: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]], dict]:
    d = W_shared.shape[0]
    S_sym = 0.5 * (W_shared + W_shared.T)
    evals, U = np.linalg.eigh(S_sym)
    split_idx = d // 2
    while split_idx < d - 1 and abs(evals[split_idx] - evals[split_idx - 1]) < 1e-6:
        split_idx += 1
    Q1, Q2 = U[:, :split_idx], U[:, split_idx:]
    leak = max(
        float(np.linalg.norm(Q2.T @ W_shared @ Q1, ord=2)),
        float(np.linalg.norm(Q1.T @ W_shared @ Q2, ord=2)),
    )
    ad_A, ad_B = [], []
    for _ in range(L):
        Z1, _ = np.linalg.qr(rng.standard_normal((Q1.shape[1], r)))
        Z2, _ = np.linalg.qr(rng.standard_normal((Q2.shape[1], r)))
        UA, UB = Q1 @ Z1, Q2 @ Z2
        MA, _ = np.linalg.qr(rng.standard_normal((r, r)))
        MB, _ = np.linalg.qr(rng.standard_normal((r, r)))
        ad_A.append((math.sqrt(eps) * (UA @ MA), math.sqrt(eps) * UA.T))
        ad_B.append((math.sqrt(eps) * (UB @ MB), math.sqrt(eps) * UB.T))
    return ad_A, ad_B, {"split_dims": [int(Q1.shape[1]), int(Q2.shape[1])], "invariance_leak": leak}


def exp1_cascade_scaling() -> dict:
    rng = np.random.default_rng(42)
    d, r, eps, eps_small = 128, 8, 0.08, 0.01
    X = rng.standard_normal((d, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    Ls = [2, 4, 6, 8, 12, 16, 24, 32]
    rows_rand, rows_inv = [], []

    H_inv = np.eye(d)
    for k in range(r):
        H_inv[k, k] = 0.0
        H_inv[r + k, r + k] = 0.0
        H_inv[k, r + k] = 1.0
        H_inv[r + k, k] = 1.0
    QA0, QB0 = np.eye(d)[:, :r], np.eye(d)[:, r : 2 * r]

    for L in Ls:
        W_unit = [rand_ortho(rng, d) for _ in range(L)]
        adA, adB = make_strict_per_layer_ortho_adapters(rng, L, d, r, eps)
        mu = compute_pure_interference(W_unit, adA, adB, X)
        W_amp = [1.06 * W for W in W_unit]
        ma = compute_pure_interference(W_amp, adA, adB, X)
        rows_rand.append({
            "L": L,
            "n_cross_monomials_2ad": (3 ** L) - (2 ** (L + 1)) + 1,
            "unitary_I_AB": mu["I_AB_rel_f0"],
            "unitary_I_AB_rel_eff": mu["I_AB_rel_adapter_eff"],
            "unitary_max_intra": mu["max_intra_layer_overlap"],
            "amp_I_AB_rel_x": ma["I_AB_rel_x"],
            "amp_I_AB_rel_f0": ma["I_AB_rel_f0"],
        })

        W_inv = [H_inv.copy() for _ in range(L)]
        adAi = [(math.sqrt(eps_small) * QA0, math.sqrt(eps_small) * QA0.T) for _ in range(L)]
        adBi = [(math.sqrt(eps_small) * QB0, math.sqrt(eps_small) * QB0.T) for _ in range(L)]
        mi = compute_pure_interference(W_inv, adAi, adBi, X)
        rows_inv.append({
            "L": L,
            "involution_I_AB_eps001": mi["I_AB_rel_f0"],
            "max_intra": mi["max_intra_layer_overlap"],
        })

    xs_all = np.log(np.array([row["L"] for row in rows_rand], dtype=float))
    ys_u = np.log(np.array([row["unitary_I_AB"] for row in rows_rand], dtype=float))
    sl_u, ic_u = np.polyfit(xs_all, ys_u, 1)
    r2_u = float(1.0 - np.sum((ys_u - (sl_u * xs_all + ic_u)) ** 2) / np.sum((ys_u - np.mean(ys_u)) ** 2))

    # Coherent Involution for L >= 4 (at L=2, T_{1,0} = I gives zero intra-layer adjacent cross-term)
    inv_ge4 = [row for row in rows_inv if row["L"] >= 4]
    xs_c = np.log(np.array([row["L"] for row in inv_ge4], dtype=float))
    ys_c = np.log(np.array([row["involution_I_AB_eps001"] for row in inv_ge4], dtype=float))
    sl_c, ic_c = np.polyfit(xs_c, ys_c, 1)
    r2_c = float(1.0 - np.sum((ys_c - (sl_c * xs_c + ic_c)) ** 2) / np.sum((ys_c - np.mean(ys_c)) ** 2))

    return {
        "d": d, "r": r, "eps": eps, "eps_small": eps_small,
        "random_unitary_and_amp": rows_rand,
        "random_unitary_slope_L": float(sl_u),
        "random_unitary_r2": r2_u,
        "coherent_involution_eps001": rows_inv,
        "coherent_involution_Lge4_slope_L": float(sl_c),
        "coherent_involution_Lge4_r2": r2_c,
    }


def exp2_krylov_ceiling() -> dict:
    rng = np.random.default_rng(123)
    d, r, eps = 64, 4, 0.08
    X = rng.standard_normal((d, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    Ls = [2, 4, 8, 12, 15, 16, 17, 18, 20, 24, 32]
    W_shared = rand_ortho(rng, d)
    rows = []
    for L in Ls:
        W_list = [rand_ortho(rng, d) for _ in range(L)]
        adA_b, adB_b = make_strict_per_layer_ortho_adapters(rng, L, d, r, eps)
        mb = compute_pure_interference(W_list, adA_b, adB_b, X)

        adA_l, adB_l, info_l = build_propagated_nullspace_lifting(rng, W_list, r, eps)
        ml = compute_pure_interference(W_list, adA_l, adB_l, X)

        adA_s, adB_s, info_s = build_schur_invariant_block_adapters(rng, W_shared, L, r, eps)
        ms = compute_pure_interference([W_shared] * L, adA_s, adB_s, X)

        rows.append({
            "L": L,
            "obs_rows_L0": (L - 1) * r,
            "min_obs_null_dim": info_l["min_obs_null_dim"],
            "sub_ceiling_feasible": info_l["sub_ceiling_exact_feasible"],
            "per_layer_ortho_I_AB": mb["I_AB_rel_f0"],
            "per_layer_ortho_max_intra": mb["max_intra_layer_overlap"],
            "propagated_lifting_I_AB": ml["I_AB_rel_f0"],
            "propagated_lifting_max_intra": ml["max_intra_layer_overlap"],
            "schur_sharedW_I_AB": ms["I_AB_rel_f0"],
            "schur_sharedW_max_intra": ms["max_intra_layer_overlap"],
            "schur_invariance_leak": info_s["invariance_leak"],
        })
    return {"d": d, "r": r, "eps": eps, "ceiling_L_exact_rank_r": d // r, "rows": rows}


def exp2b_moving_subspaces() -> dict:
    """
    Exp 2b: Transported Subspace Isolation on Heterogeneous Orthogonal Backbones (KMA-3d..f).
    Compares Fixed Random B (rank-saturated cliff) vs. Transported Subspace Isolation (rho_* = r = 4,
    preserving all 4 intra-layer orthogonality conditions across arbitrary depth) vs. Shifted control
    (cyclically shifting the exact same orthogonal adapter pairs by 1 layer to break transport alignment).
    """
    rng = np.random.default_rng(20261220)
    d, r, eps = 64, 4, 0.08
    rank_tol = 1e-10
    Ls = [16, 17, 32]
    L_max = max(Ls)
    W_all = [rand_ortho(rng, d) for _ in range(L_max)]
    X = np.eye(d)

    # Pre-generate transported frames Q_0..Q_{L_max} and Z_1..Z_{L_max}
    Q0, _ = np.linalg.qr(rng.standard_normal((d, r)))
    Q_frames = [Q0]
    for l in range(L_max):
        Q_frames.append(W_all[l] @ Q_frames[-1])

    adA_trans_all, adB_trans_all = [], []
    for l in range(L_max):
        Q_prev, Q_curr = Q_frames[l], Q_frames[l + 1]
        basis_block = np.hstack([Q_prev, Q_curr])
        N_perp = nullspace_basis(basis_block.T, tol=1e-10)
        assert N_perp.shape[1] >= r, f"Expected >= {r} orthogonal directions, got {N_perp.shape[1]}"
        R_pick, _ = np.linalg.qr(rng.standard_normal((N_perp.shape[1], r)))
        Z_l = N_perp @ R_pick
        # Delta_A,l = eps * Z_l Z_l^T, Delta_B,l = eps * Q_curr Q_prev^T
        adA_trans_all.append((math.sqrt(eps) * Z_l, math.sqrt(eps) * Z_l.T))
        adB_trans_all.append((math.sqrt(eps) * Q_curr, math.sqrt(eps) * Q_prev.T))

    def eval_condition(
        W_list: list[np.ndarray],
        ad_A: list[tuple[np.ndarray, np.ndarray]],
        ad_B: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict:
        L = len(W_list)
        A_B_list = [ab for _, ab in ad_B]
        B_B_list = [bb for bb, _ in ad_B]

        # Effective observability rank at layer 0 (first) and controllability rank at layer L-1 (last)
        O_first = build_observability_matrix(W_list, A_B_list, 0)
        rank_O_first = int(np.sum(np.linalg.svd(O_first, compute_uv=False) > rank_tol)) if O_first.size else 0

        ctrl_blocks = []
        for k in range(L - 1):
            T = np.eye(d)
            for m in range(k + 1, L - 1):
                T = W_list[m] @ T
            ctrl_blocks.append((T @ B_B_list[k]).T)
        C_last = np.vstack(ctrl_blocks) if ctrl_blocks else np.zeros((0, d))
        rank_C_last = int(np.sum(np.linalg.svd(C_last, compute_uv=False) > rank_tol)) if C_last.size else 0

        # All 4 intra-layer orthogonality conditions + singular value fidelity
        intra_max = 0.0
        sv_err_max = 0.0
        for (BA, AA), (BB, AB) in zip(ad_A, ad_B):
            dA, dB = BA @ AA, BB @ AB
            intra_max = max(
                intra_max,
                float(np.linalg.norm(dA.T @ dB, ord=2)),
                float(np.linalg.norm(dA @ dB.T, ord=2)),
                float(np.linalg.norm(dA @ dB, ord=2)),
                float(np.linalg.norm(dB @ dA, ord=2)),
            )
            svA = np.linalg.svd(dA, compute_uv=False)[:r]
            svB = np.linalg.svd(dB, compute_uv=False)[:r]
            sv_err_max = max(
                sv_err_max,
                float(np.max(np.abs(svA - eps))),
                float(np.max(np.abs(svB - eps))),
            )

        # Max propagated pairwise cross-product Frobenius norm across all i < j
        pair_F_max = 0.0
        for i in range(L):
            dAi = ad_A[i][0] @ ad_A[i][1]
            dBi = ad_B[i][0] @ ad_B[i][1]
            T_mid = np.eye(d)
            for j in range(i + 1, L):
                dAj = ad_A[j][0] @ ad_A[j][1]
                dBj = ad_B[j][0] @ ad_B[j][1]
                pair_F_max = max(
                    pair_F_max,
                    float(np.linalg.norm(dBj @ T_mid @ dAi, ord="fro")),
                    float(np.linalg.norm(dAj @ T_mid @ dBi, ord="fro")),
                )
                T_mid = W_list[j] @ T_mid

        F0 = forward_linear_stack(W_list, None, None, X)
        FA = forward_linear_stack(W_list, ad_A, None, X)
        FB = forward_linear_stack(W_list, None, ad_B, X)
        FAB = forward_linear_stack(W_list, ad_A, ad_B, X)
        diff = FAB - FA - FB + F0
        mixed_op = float(np.linalg.norm(diff, ord=2))
        i_ab = float(np.mean(np.linalg.norm(diff, axis=0) / np.linalg.norm(F0, axis=0)))
        min_single_eff = float(min(
            np.linalg.norm(FA - F0, ord=2),
            np.linalg.norm(FB - F0, ord=2),
        ))
        return {
            "rank_O_first": rank_O_first,
            "rank_C_last": rank_C_last,
            "rho_star_endpoints": max(rank_O_first, rank_C_last),
            "intra_max": intra_max,
            "sv_err_max": sv_err_max,
            "pair_F_max": pair_F_max,
            "mixed_op": mixed_op,
            "I_AB": i_ab,
            "min_single_eff": min_single_eff,
        }

    rows = []
    for L in Ls:
        W_sub = W_all[:L]
        adA_fix, adB_fix, _ = build_propagated_nullspace_lifting(rng, W_sub, r, eps)
        adA_mov = adA_trans_all[:L]
        adB_mov = adB_trans_all[:L]
        # Cyclic 1-layer shift preserving all intra-layer pairs & singular values
        adA_shf = adA_mov[1:] + adA_mov[:1]
        adB_shf = adB_mov[1:] + adB_mov[:1]

        m_fix = eval_condition(W_sub, adA_fix, adB_fix)
        m_mov = eval_condition(W_sub, adA_mov, adB_mov)
        m_shf = eval_condition(W_sub, adA_shf, adB_shf)

        # Quantitative falsification gates for Exp 2b
        assert m_mov["rank_O_first"] == r and m_mov["rank_C_last"] == r
        assert m_mov["pair_F_max"] < 1e-12
        assert m_mov["mixed_op"] < 1e-12
        assert m_mov["I_AB"] < 1e-12
        assert m_mov["intra_max"] < 1e-12 and m_shf["intra_max"] < 1e-12
        assert m_mov["sv_err_max"] < 1e-12 and m_shf["sv_err_max"] < 1e-12
        assert m_mov["min_single_eff"] > 1e-3 and m_shf["min_single_eff"] > 1e-3
        assert m_shf["pair_F_max"] > 1e-6 and m_shf["mixed_op"] > 1e-6 and m_shf["I_AB"] > 1e-6

        rows.append({
            "L": L,
            "fixed_random": m_fix,
            "transported": m_mov,
            "shifted": m_shf,
        })

    return {
        "d": d, "r": r, "eps": eps, "seed": 20261220,
        "probe": "identity", "rank_tol": rank_tol,
        "all_gates_passed": True,
        "rows": rows,
    }


def exp3_super_ceiling() -> dict:
    rng = np.random.default_rng(777)
    d, r, eps = 64, 4, 0.05
    X = rng.standard_normal((d, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    rows = []
    for spectrum in ["orthogonal_flat", "decaying_powerlaw"]:
        for L in [20, 24, 32]:
            if spectrum == "orthogonal_flat":
                W_list = [rand_ortho(rng, d) for _ in range(L)]
            else:
                W_list = []
                for _ in range(L):
                    U, V = rand_ortho(rng, d), rand_ortho(rng, d)
                    s = (np.arange(1, d + 1, dtype=float)) ** (-1.0)
                    W_list.append(0.90 * np.eye(d) + 0.25 * (U * s) @ V.T)

            adA_b, adB_b = make_strict_per_layer_ortho_adapters(rng, L, d, r, eps)
            mb = compute_pure_interference(W_list, adA_b, adB_b, X)

            adA_g, adB_g, _ = build_propagated_nullspace_lifting(rng, W_list, r, eps)
            mg = compute_pure_interference(W_list, adA_g, adB_g, X)

            T_pref = [np.eye(d)]
            for l in range(L):
                T_pref.append(W_list[l] @ T_pref[-1])
            T_suff = [None] * L
            T_suff[L - 1] = np.eye(d)
            for l in range(L - 2, -1, -1):
                T_suff[l] = T_suff[l + 1] @ W_list[l + 1]

            C1 = np.zeros((d, d))
            for i in range(L):
                dAi, dBi = adA_g[i][0] @ adA_g[i][1], adB_g[i][0] @ adB_g[i][1]
                T_mid = np.eye(d)
                for j in range(i + 1, L):
                    dAj, dBj = adA_g[j][0] @ adA_g[j][1], adB_g[j][0] @ adB_g[j][1]
                    C1 += T_suff[j] @ (dBj @ T_mid @ dAi + dAj @ T_mid @ dBi) @ T_pref[i]
                    T_mid = W_list[j] @ T_mid

            F0 = forward_linear_stack(W_list, None, None, X)
            FA = forward_linear_stack(W_list, adA_g, None, X)
            FB = forward_linear_stack(W_list, None, adB_g, X)
            FAB = forward_linear_stack(W_list, adA_g, adB_g, X)
            diff = FAB - FA - FB + F0
            Ug, sg, Vtg = np.linalg.svd(C1, full_matrices=False)
            C1_lr = (Ug[:, : 2 * r] * sg[: 2 * r]) @ Vtg[: 2 * r, :]
            fn = np.linalg.norm(F0, axis=0)
            i_lr = float(np.mean(np.linalg.norm(diff - C1_lr @ X, axis=0) / fn))
            i_ex = float(np.mean(np.linalg.norm(diff - C1 @ X, axis=0) / fn))

            rows.append({
                "spectrum": spectrum,
                "L": L,
                "per_layer_ortho_I_AB": mb["I_AB_rel_f0"],
                "per_layer_ortho_max_intra": mb["max_intra_layer_overlap"],
                "gramian_only_I_AB": mg["I_AB_rel_f0"],
                "gramian_only_max_intra": mg["max_intra_layer_overlap"],
                "gramian_plus_lr2r_C1_I_AB": i_lr,
                "gramian_plus_exact_C1_I_AB": i_ex,
                "reduction_gramian_only_x": mb["I_AB_rel_f0"] / max(mg["I_AB_rel_f0"], 1e-18),
                "reduction_gramian_lr2r_x": mb["I_AB_rel_f0"] / max(i_lr, 1e-18),
                "reduction_gramian_exact_C1_x": mb["I_AB_rel_f0"] / max(i_ex, 1e-18),
            })
    return {"d": d, "r": r, "eps": eps, "rows": rows}


def mixed_operator_audit(
    W_list: list[np.ndarray],
    adA: list[tuple[np.ndarray, np.ndarray]],
    adB: list[tuple[np.ndarray, np.ndarray]],
    eps: float,
    r: int,
    C1_ref: np.ndarray | None = None,
) -> dict:
    """Exact O(L) jet/cubic recurrence audit of Q_L, C_3, M_L(t), SVD tails, and scaling orders."""
    d = W_list[0].shape[0]
    L = len(W_list)
    I_d = np.eye(d)
    Z_d = np.zeros_like(I_d)
    norm = np.linalg.norm

    layers = [
        (W, (BA @ AA) / eps, (BB @ AB) / eps)
        for W, (BA, AA), (BB, AB) in zip(W_list, adA, adB)
    ]

    P = I_d.copy()
    U = Z_d.copy()
    V = Z_d.copy()
    Q = Z_d.copy()
    DA = Z_d.copy()
    DB = Z_d.copy()
    C3 = Z_d.copy()
    for W, A, B in layers:
        C3, DA, DB = (
            W @ C3 + A @ (DB + Q) + B @ (DA + Q),
            W @ DA + A @ U,
            W @ DB + B @ V,
        )
        Q, U, V, P = (
            W @ Q + A @ V + B @ U,
            W @ U + A @ P,
            W @ V + B @ P,
            W @ P,
        )

    c1_pair_rel_err = None
    if C1_ref is not None:
        c1_pair_rel_err = float(norm((eps ** 2) * Q - C1_ref, ord="fro") / max(float(norm(C1_ref, ord="fro")), 1e-300))

    def mixed(t: float) -> np.ndarray:
        F11 = I_d.copy()
        F10 = I_d.copy()
        F01 = I_d.copy()
        for W, A, B in layers:
            F11 = (W + t * A + t * B) @ F11
            F10 = (W + t * A) @ F10
            F01 = (W + t * B) @ F01
        return F11 - F10 - F01 + P

    def spectrum_info(X_mat: np.ndarray, k_cut: int) -> dict:
        s = np.linalg.svd(X_mat, compute_uv=False)
        scale = max(float(norm(s)), 1e-300)
        s0 = float(s[0]) if s.size else 0.0
        rk = int(np.sum(s > 1e-10 * s0)) if s0 > 0.0 else 0
        return {
            "rank": rk,
            "singular_values": s.tolist(),
            "tail_rel_fro": float(norm(s[k_cut:]) / scale) if k_cut < len(s) else 0.0,
        }

    k_2r = 2 * r
    excess = max(0, L - d // r)
    cap = min(d, 2 * r * excess)

    uq, sq, vtq = np.linalg.svd(Q, full_matrices=False)
    Qk = (uq[:, :k_2r] * sq[:k_2r]) @ vtq[:k_2r]
    M_eps = mixed(eps)

    ts = (2.0 ** (-np.arange(5, 10, dtype=float)))
    raw_fro, low_fro, full_fro = [], [], []
    for t in ts:
        Mt = mixed(float(t))
        raw_fro.append(float(norm(Mt, ord="fro")))
        low_fro.append(float(norm(Mt - (t ** 2) * Qk, ord="fro")))
        full_fro.append(float(norm(Mt - (t ** 2) * Q, ord="fro")))

    def fit_slope(vals: list[float]) -> float | None:
        arr = np.asarray(vals, dtype=float)
        if np.any(arr <= 1e-30):
            return None
        return float(np.polyfit(np.log(ts), np.log(arr), 1)[0])

    t_min = float(ts[-1])
    Mt_min = mixed(t_min)
    c3_norm = float(norm(C3, ord="fro"))
    cubic_rel_err = (
        float(norm((Mt_min - (t_min ** 2) * Q) / (t_min ** 3) - C3, ord="fro") / c3_norm)
        if c3_norm > 1e-12 else None
    )
    q_tail_norm = float(norm(Q - Qk, ord="fro"))
    rankk_coeff_rel_err = (
        float(norm((Mt_min - (t_min ** 2) * Qk) / (t_min ** 2) - (Q - Qk), ord="fro") / q_tail_norm)
        if q_tail_norm > 1e-10 * float(norm(Q, ord="fro")) else None
    )

    q_spec = spectrum_info(Q, cap)
    m_spec = spectrum_info(M_eps, cap)
    q_2r = spectrum_info(Q, k_2r)
    m_2r = spectrum_info(M_eps, k_2r)

    return {
        "L": L,
        "excess_depth": excess,
        "rank_cap": cap,
        "c1_pair_rel_err": c1_pair_rel_err,
        "Q_rank": q_spec["rank"],
        "M_rank": m_spec["rank"],
        "Q_cap_tail_rel_fro": q_spec["tail_rel_fro"],
        "M_cap_tail_rel_fro": m_spec["tail_rel_fro"],
        "Q_singular_values": q_spec["singular_values"],
        "M_singular_values": m_spec["singular_values"],
        "rank_2r_tail_Q": q_2r["tail_rel_fro"],
        "rank_2r_tail_M": m_2r["tail_rel_fro"],
        "t_grid": ts.tolist(),
        "raw_fro": raw_fro,
        "rank_2r_fro": low_fro,
        "full_C1_fro": full_fro,
        "raw_order": fit_slope(raw_fro),
        "rank_2r_order": fit_slope(low_fro),
        "full_C1_order": fit_slope(full_fro),
        "cubic_coeff_norm": c3_norm,
        "cubic_coeff_rel_err": cubic_rel_err,
        "rank_2r_coeff_rel_err": rankk_coeff_rel_err,
    }


def exp3b_post_ceiling_rank() -> dict:
    """
    Exp 3b: Post-Ceiling Interference Rank Law & Exact Compensation (KMA-4b..4d).
    (A) Audits all 6 exact Exp 3 super-ceiling conditions (order, rank, SVD tail, recurrence parity).
    (B) Depth staircase L=17..24 across flat orthogonal & decaying power-law spectra.
    (C) Deterministic block-swap sharpness witness achieving exact rank 2rm for m=1..8 (cond=1.0).
    """
    d, r, eps = 64, 4, 0.05
    h = d // r

    # --- 3b-A: Exact reproduction of the 6 Exp 3 instances ---
    rng = np.random.default_rng(777)
    X = rng.standard_normal((d, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    existing_audit = []
    for spectrum in ["orthogonal_flat", "decaying_powerlaw"]:
        for L in [20, 24, 32]:
            if spectrum == "orthogonal_flat":
                W_list = [rand_ortho(rng, d) for _ in range(L)]
            else:
                W_list = []
                for _ in range(L):
                    U, V = rand_ortho(rng, d), rand_ortho(rng, d)
                    s = (np.arange(1, d + 1, dtype=float)) ** (-1.0)
                    W_list.append(0.90 * np.eye(d) + 0.25 * (U * s) @ V.T)
            _adA_b, _adB_b = make_strict_per_layer_ortho_adapters(rng, L, d, r, eps)
            adA_g, adB_g, _ = build_propagated_nullspace_lifting(rng, W_list, r, eps)

            # Independent pair-sum C1 reference
            T_pref = [np.eye(d)]
            for l in range(L):
                T_pref.append(W_list[l] @ T_pref[-1])
            T_suff = [None] * L
            T_suff[L - 1] = np.eye(d)
            for l in range(L - 2, -1, -1):
                T_suff[l] = T_suff[l + 1] @ W_list[l + 1]
            C1_ref = np.zeros((d, d))
            for i in range(L):
                dAi, dBi = adA_g[i][0] @ adA_g[i][1], adB_g[i][0] @ adB_g[i][1]
                T_mid = np.eye(d)
                for j in range(i + 1, L):
                    dAj, dBj = adA_g[j][0] @ adA_g[j][1], adB_g[j][0] @ adB_g[j][1]
                    C1_ref += T_suff[j] @ (dBj @ T_mid @ dAi + dAj @ T_mid @ dBi) @ T_pref[i]
                    T_mid = W_list[j] @ T_mid

            aud = mixed_operator_audit(W_list, adA_g, adB_g, eps, r, C1_ref=C1_ref)
            aud["spectrum"] = spectrum

            # Strict falsification gates for 3b-A
            assert aud["c1_pair_rel_err"] is not None and aud["c1_pair_rel_err"] < 1e-11
            assert aud["Q_rank"] <= aud["rank_cap"] and aud["M_rank"] <= aud["rank_cap"]
            assert aud["Q_cap_tail_rel_fro"] < 1e-10 and aud["M_cap_tail_rel_fro"] < 1e-8
            assert aud["raw_order"] is not None and 1.98 < aud["raw_order"] < 2.02
            assert aud["rank_2r_order"] is not None and 1.98 < aud["rank_2r_order"] < 2.02
            assert aud["full_C1_order"] is not None and 2.98 < aud["full_C1_order"] < 3.02
            assert aud["cubic_coeff_rel_err"] is not None and aud["cubic_coeff_rel_err"] < 0.01
            assert aud["rank_2r_coeff_rel_err"] is not None and aud["rank_2r_coeff_rel_err"] < 0.01
            existing_audit.append(aud)

    # --- 3b-B: Depth staircase L=17..24 across both spectra ---
    depth_sweep = []
    for spec_id, spectrum in enumerate(["orthogonal_flat", "decaying_powerlaw"]):
        for L in range(17, 25):
            rng_s = np.random.default_rng(30700 + 100 * spec_id + L)
            if spec_id == 0:
                W_list = [rand_ortho(rng_s, d) for _ in range(L)]
            else:
                W_list = []
                for _ in range(L):
                    U, V = rand_ortho(rng_s, d), rand_ortho(rng_s, d)
                    s = (np.arange(1, d + 1, dtype=float)) ** (-1.0)
                    W_list.append(0.90 * np.eye(d) + 0.25 * (U * s) @ V.T)
            adA_g, adB_g, _ = build_propagated_nullspace_lifting(rng_s, W_list, r, eps)
            aud = mixed_operator_audit(W_list, adA_g, adB_g, eps, r)
            aud["spectrum"] = spectrum

            assert aud["Q_rank"] == aud["rank_cap"] and aud["M_rank"] == aud["rank_cap"]
            assert aud["Q_cap_tail_rel_fro"] < 1e-10 and aud["M_cap_tail_rel_fro"] < 1e-8
            if L == h + 1:
                assert aud["rank_2r_tail_M"] < 1e-8
            # Store compact singular values for L in {17, 20, 24} to keep JSON tidy
            if L not in (17, 20, 24):
                aud.pop("Q_singular_values", None)
                aud.pop("M_singular_values", None)
            depth_sweep.append(aud)

    # --- 3b-C: Deterministic block-swap sharpness witness (m = 1..8) ---
    E = np.split(np.eye(d), h, axis=1)
    witness_rows = []
    for m in range(1, h // 2 + 1):
        L_w = h + m
        W_w = [np.eye(d)] * L_w
        adB_w = [(e, e.T) for e in (E + E[:m])]
        adA_w = (
            [(E[i], E[m + i].T) for i in range(m)]
            + adB_w[m:h]
            + [(E[m + i], E[i].T) for i in range(m)]
        )
        aud_w = mixed_operator_audit(W_w, adA_w, adB_w, 1.0, r)
        s_nz_q = [sv for sv in aud_w["Q_singular_values"] if sv > 1e-10]
        s_nz_m = [sv for sv in aud_w["M_singular_values"] if sv > 1e-10]
        cond_q = float(max(s_nz_q) / min(s_nz_q))
        cond_m = float(max(s_nz_m) / min(s_nz_m))
        expected_rk = 2 * r * m
        assert aud_w["Q_rank"] == expected_rk and aud_w["M_rank"] == expected_rk
        assert abs(cond_q - 1.0) < 1e-12 and abs(cond_m - 1.0) < 1e-12
        witness_rows.append({
            "m": m,
            "L": L_w,
            "expected_rank": expected_rk,
            "Q_rank": aud_w["Q_rank"],
            "M_rank": aud_w["M_rank"],
            "cond_Q_nonzero": cond_q,
            "cond_M_nonzero": cond_m,
        })

    return {
        "d": d,
        "r": r,
        "eps": eps,
        "ceiling": h,
        "rank_tol_relative": 1e-10,
        "t_grid": (2.0 ** (-np.arange(5, 10, dtype=float))).tolist(),
        "existing_exp3_audit": existing_audit,
        "depth_sweep": depth_sweep,
        "sharpness_witness": witness_rows,
        "all_gates_passed": True,
    }


def exp4_hadamard_and_rmsnorm() -> dict:
    rng = np.random.default_rng(2026)
    had_rows = []
    for d_ff in [128, 256, 512, 1024, 2048]:
        ratios = []
        for _ in range(50):
            Q, _ = np.linalg.qr(rng.standard_normal((d_ff, 2)))
            u, v = Q[:, 0], Q[:, 1]
            ratios.append(float(np.linalg.norm(u * v) / np.linalg.norm(u * u)))
        u_wh = np.ones(d_ff) / math.sqrt(d_ff)
        v_wh = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(d_ff)]) / math.sqrt(d_ff)
        u_disj = np.zeros(d_ff); u_disj[: d_ff // 2] = 1.0 / math.sqrt(d_ff // 2)
        v_disj = np.zeros(d_ff); v_disj[d_ff // 2 :] = 1.0 / math.sqrt(d_ff // 2)
        had_rows.append({
            "d_ff": d_ff,
            "gauss_cross_to_self_ratio": float(np.mean(ratios)),
            "walsh_euclid_dot": abs(float(np.dot(u_wh, v_wh))),
            "walsh_cross_to_self_ratio": float(np.linalg.norm(u_wh * v_wh) / np.linalg.norm(u_wh * u_wh)),
            "disjoint_support_ratio": float(np.linalg.norm(u_disj * v_disj) / np.linalg.norm(u_disj * u_disj)),
        })

    d_rms = 256
    Q_rms, _ = np.linalg.qr(rng.standard_normal((d_rms, 9)))
    h0 = Q_rms[:, 0:1] * math.sqrt(d_rms)
    deltas = [Q_rms[:, m + 1 : m + 2] * math.sqrt(d_rms) for m in range(8)]
    h_hat = h0 / np.linalg.norm(h0)
    base_proj = float((rmsnorm(h0, eps=0.0).T @ h_hat)[0, 0])
    rms_rows, obs, pred = [], [], []
    for M in [1, 2, 4, 8]:
        for alpha in [0.2, 0.5, 1.0]:
            hp = h0 + sum(alpha * deltas[m] for m in range(M))
            act = float((rmsnorm(hp, eps=0.0).T @ h_hat)[0, 0] / base_proj)
            th = float(1.0 / math.sqrt(1.0 + M * (alpha ** 2)))
            obs.append(act); pred.append(th)
            rms_rows.append({"M": M, "alpha": alpha, "actual": act, "theory": th, "abs_err": abs(act - th)})
    obs_a, pred_a = np.array(obs), np.array(pred)
    r2 = float(1.0 - np.sum((obs_a - pred_a) ** 2) / np.sum((obs_a - np.mean(obs_a)) ** 2))
    return {
        "hadamard_obstruction": had_rows,
        "rmsnorm_radial_dilution": {"r2": r2, "max_abs_err": float(np.max(np.abs(obs_a - pred_a))), "rows": rms_rows},
    }


def make_exp5_fixture() -> dict:
    """Shared deterministic fixture for Exp 5 and Exp 4b-B preserving exact RNG stream."""
    rng = np.random.default_rng(2026)
    L, d, d_ff = 12, 64, 128
    scale_ffn = 0.25
    hd, hff = d // 2, d_ff // 2

    Wg = [rng.standard_normal((d_ff, d)) / math.sqrt(d) for _ in range(L)]
    Wu = [rng.standard_normal((d_ff, d)) / math.sqrt(d) for _ in range(L)]
    Wd = [scale_ffn * rng.standard_normal((d, d_ff)) / math.sqrt(d_ff) for _ in range(L)]
    W_lin = [rand_ortho(rng, d) for _ in range(L)]

    Wg_blk, Wu_blk, Wd_blk = [], [], []
    for _ in range(L):
        gb, ub, db = np.zeros((d_ff, d)), np.zeros((d_ff, d)), np.zeros((d, d_ff))
        gb[:hff, :hd] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        gb[hff:, hd:] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        ub[:hff, :hd] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        ub[hff:, hd:] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        db[:hd, :hff] = scale_ffn * rng.standard_normal((hd, hff)) / math.sqrt(hff)
        db[hd:, hff:] = scale_ffn * rng.standard_normal((hd, hff)) / math.sqrt(hff)
        Wg_blk.append(gb); Wu_blk.append(ub); Wd_blk.append(db)

    X = rng.standard_normal((d, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    uA = np.zeros((d, 1)); uA[:hd, 0] = rng.standard_normal(hd); uA /= np.linalg.norm(uA)
    uB = np.zeros((d, 1)); uB[hd:, 0] = rng.standard_normal(hd); uB /= np.linalg.norm(uB)
    return {
        "L": L, "d": d, "d_ff": d_ff, "hd": hd, "hff": hff,
        "Wg": Wg, "Wu": Wu, "Wd": Wd, "W_lin": W_lin,
        "Wg_blk": Wg_blk, "Wu_blk": Wu_blk, "Wd_blk": Wd_blk,
        "X": X, "uA": uA, "uB": uB,
    }


def exp4b_swiglu_orders() -> dict:
    """Exp 4b-A: Disjoint-support SwiGLU counterexample, odd-order cancellation, & sign-paired control."""
    ts = np.array([2.0 ** -i for i in range(5, 10)], dtype=np.float64)

    def crossed(x: float, y: float) -> float:
        return float(silu(x) * y + silu(y) * x)

    def projected(k: list[float], w: list[float]):
        k_arr = np.asarray(k, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64)
        def f(x: float, y: float) -> float:
            return float(np.dot(w_arr, silu(k_arr * (x + y))) * x)
        return f

    def paired_exact(x: float, y: float) -> float:
        return float((silu(x + y) - silu(-x - y)) * (x - y))

    cases = [
        ("crossed_disjoint", crossed, 2, 1.0),
        ("single_gate", projected([1.0], [1.0]), 2, 0.5),
        ("cubic_cancel", projected([1.0, 2.0], [2.0, -1.0]), 3, -1.5),
        ("quintic_cancel", projected([1.0, 2.0, 3.0], [3.0, -3.0, 1.0]), 5, -11.25),
    ]
    rows = []
    for name, fn, order, coeff in cases:
        values = np.asarray([
            fn(float(t), float(t)) - fn(float(t), 0.0) - fn(0.0, float(t)) + fn(0.0, 0.0)
            for t in ts
        ], dtype=np.float64)
        measured = float(np.log2(abs(values[-2] / values[-1])))
        estimated = float(values[-1] / (ts[-1] ** order))
        rel_err = float(abs(estimated / coeff - 1.0))
        passed = bool(abs(measured - order) < 0.01 and rel_err < 0.005)
        assert passed, f"Exp 4b-A gate failed for {name}: ord={measured}, rel_err={rel_err}"
        rows.append({
            "case": name,
            "predicted_order": order,
            "measured_order": measured,
            "predicted_coefficient": coeff,
            "measured_coefficient": estimated,
            "coefficient_relative_error": rel_err,
            "mixed_difference": values.tolist(),
            "passed": passed,
        })

    exact_err = max(
        abs(
            paired_exact(x + float(t), y + float(s))
            - paired_exact(x + float(t), y)
            - paired_exact(x, y + float(s))
            + paired_exact(x, y)
        )
        for x, y in [(0.0, 0.0), (0.25, -0.5)]
        for t in ts
        for s in [t, -2.0 * t]
    )
    assert exact_err < 1e-14, f"Exp 4b-A paired_exact failed: {exact_err}"
    return {
        "t_grid": ts.tolist(),
        "rows": rows,
        "paired_exact_max_abs": float(exact_err),
        "all_gates_passed": True,
    }


def swiglu_stack_hessian_audit(Wg, Wu, Wd, X, uA, uB) -> dict:
    """Exp 4b-B: O(L) exact analytical mixed-Hessian reconstruction of the 12L Exp 5 dense SwiGLU stack."""
    norm = np.linalg.norm

    def jets(part: str = "full"):
        H = X.copy()
        A = np.broadcast_to(uA, H.shape).copy()
        B = np.broadcast_to(uB, H.shape).copy()
        C = np.zeros_like(H)
        for G, U, D in zip(Wg, Wu, Wd):
            x, y = G @ H, U @ H
            a, b = G @ A, G @ B
            c, e = U @ A, U @ B
            s = 1.0 / (1.0 + np.exp(-x))
            f = silu(x)
            p = s + x * s * (1.0 - s)
            q = s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))

            def J(V):
                return V + D @ (p * (G @ V) * y + f * (U @ V))

            curvature = q * y * a * b
            coupling = p * (a * e + b * c)
            local = (
                (1.0 if part != "coupling_only" else 0.0) * curvature
                + (1.0 if part != "curvature_only" else 0.0) * coupling
            )
            C = J(C) + D @ local
            A, B = J(A), J(B)
            H = H + D @ (f * y)
        return H, C

    def forward(H_in):
        H = H_in.copy()
        for G, U, D in zip(Wg, Wu, Wd):
            H = H + D @ (silu(G @ H) * (U @ H))
        return H

    H, C = jets("full")
    coefficient = float(np.mean(norm(C, axis=0) / norm(H, axis=0)))
    omit_curvature = float(norm(jets("coupling_only")[1] - C) / norm(C))
    omit_coupling = float(norm(jets("curvature_only")[1] - C) / norm(C))

    rows = []
    for t in [2.0 ** -i for i in range(5, 9)]:
        central = sum(
            i * j * forward(X + i * t * uA + j * t * uB)
            for i in (-1, 1)
            for j in (-1, 1)
        ) / (4.0 * t * t)
        rel = float(norm(central - C) / norm(C))
        rows.append({"t": t, "central_relative_error": rel})

    eps = 0.01
    E = forward(X + eps * uA + eps * uB) - forward(X + eps * uA) - forward(X + eps * uB) + H
    observed = float(np.mean(norm(E, axis=0) / norm(H, axis=0)))
    predicted = coefficient * (eps ** 2)
    orders = [
        float(math.log2(rows[i]["central_relative_error"] / rows[i + 1]["central_relative_error"]))
        for i in range(len(rows) - 1)
    ]

    assert rows[-1]["central_relative_error"] < 1e-6
    assert all(1.95 < x < 2.05 for x in orders)
    assert abs(predicted / observed - 1.0) < 0.005
    assert omit_curvature > 0.05 and omit_coupling > 0.90

    return {
        "depth": len(Wg),
        "normalized_hessian_coefficient": coefficient,
        "predicted_I_AB_eps001": predicted,
        "observed_I_AB_eps001": observed,
        "prediction_relative_error": abs(predicted / observed - 1.0),
        "omit_gate_curvature_relative_error": omit_curvature,
        "omit_gate_value_relative_error": omit_coupling,
        "central_difference": rows,
        "central_convergence_orders": orders,
        "all_gates_passed": True,
    }


def exp4b_full_swiglu_hessian() -> dict:
    fix = make_exp5_fixture()
    loc = exp4b_swiglu_orders()
    stk = swiglu_stack_hessian_audit(fix["Wg"], fix["Wu"], fix["Wd"], fix["X"], fix["uA"], fix["uB"])
    return {
        "seed": 2026,
        "precision": "float64",
        "local_order_hierarchy": loc,
        "stack_hessian_audit": stk,
        "all_gates_passed": bool(loc["all_gates_passed"] and stk["all_gates_passed"]),
    }


def exp5_frozen_hessian_obstruction() -> dict:
    """
    Exp 5: Frozen-Backbone Nonlinear Hessian Obstruction D^2 f_l(h_l)[delta_A, delta_B] != 0.
    Uses ZERO downstream adapters (two orthogonal layer-l0 perturbations only!) to isolate
    the irreducible frozen-backbone Hessian cross-talk across 5 architectural regimes + Late-Layer sweep.
    """
    fix = make_exp5_fixture()
    L, d, d_ff, hd = fix["L"], fix["d"], fix["d_ff"], fix["hd"]
    Wg, Wu, Wd, W_lin = fix["Wg"], fix["Wu"], fix["Wd"], fix["W_lin"]
    Wg_blk, Wu_blk, Wd_blk = fix["Wg_blk"], fix["Wu_blk"], fix["Wd_blk"]
    X, uA, uB = fix["X"], fix["uA"], fix["uB"]

    def run_stack(mode: str, inject_layer: int, eps: float) -> float:
        def fwd(a_on: bool, b_on: bool) -> np.ndarray:
            H = X.copy()
            for l in range(L):
                if l == inject_layer:
                    if a_on:
                        H = H + eps * uA
                    if b_on:
                        H = H + eps * uB
                if mode == "linear":
                    H = W_lin[l] @ H
                elif mode == "dense_swiglu_only":
                    H = H + Wd[l] @ (silu(Wg[l] @ H) * (Wu[l] @ H))
                elif mode == "dense_rmsnorm_swiglu":
                    Hn = rmsnorm(H)
                    H = H + Wd[l] @ (silu(Wg[l] @ Hn) * (Wu[l] @ Hn))
                elif mode == "block_expert_shared_rmsnorm":
                    Hn = rmsnorm(H)
                    H = H + Wd_blk[l] @ (silu(Wg_blk[l] @ Hn) * (Wu_blk[l] @ Hn))
                elif mode == "block_expert_decoupled_rmsnorm":
                    Hn = np.vstack([rmsnorm(H[:hd, :]), rmsnorm(H[hd:, :])])
                    H = H + Wd_blk[l] @ (silu(Wg_blk[l] @ Hn) * (Wu_blk[l] @ Hn))
            if inject_layer == L:
                if a_on:
                    H = H + eps * uA
                if b_on:
                    H = H + eps * uB
            return H

        F0 = fwd(False, False)
        FA, FB, FAB = fwd(True, False), fwd(False, True), fwd(True, True)
        return float(np.mean(np.linalg.norm(FAB - FA - FB + F0, axis=0) / np.linalg.norm(F0, axis=0)))

    modes = [
        "linear", "dense_swiglu_only", "dense_rmsnorm_swiglu",
        "block_expert_shared_rmsnorm", "block_expert_decoupled_rmsnorm",
    ]
    arch_rows = []
    for mode in modes:
        v01 = run_stack(mode, 0, 0.01)
        v04 = run_stack(mode, 0, 0.04)
        v08 = run_stack(mode, 0, 0.08)
        v16 = run_stack(mode, 0, 0.16)
        slope = math.log(max(v04, 1e-30) / max(v01, 1e-30)) / math.log(4.0)
        arch_rows.append({
            "mode": mode,
            "I_AB_eps001": v01,
            "I_AB_eps004": v04,
            "I_AB_eps008": v08,
            "I_AB_eps016": v16,
            "eps_power_exponent_001_004": slope,
        })

    late_rows = []
    base_l0 = run_stack("dense_rmsnorm_swiglu", 0, 0.08)
    for inj in [0, 2, 4, 6, 8, 10, 11, 12]:
        val = run_stack("dense_rmsnorm_swiglu", inj, 0.08)
        late_rows.append({
            "inject_layer": inj,
            "downstream_frozen_blocks": L - inj,
            "I_AB_eps008": val,
            "reduction_vs_layer0_x": (base_l0 / val) if val > 1e-30 else None,
        })

    return {
        "L": L, "d": d, "d_ff": d_ff,
        "zero_downstream_adapter_anatomy": arch_rows,
        "late_layer_topk_sweep_eps008": late_rows,
    }


def exp6_combinatorics() -> dict:
    rows = []
    for N in [2, 3]:
        for L in [1, 2, 3, 4, 5, 6]:
            total = (N + 1) ** L
            cross = 0
            self_hi = 0
            for code in range(total):
                tmp = code
                used = set()
                steps = 0
                for _ in range(L):
                    ch = tmp % (N + 1)
                    tmp //= (N + 1)
                    if ch > 0:
                        used.add(ch)
                        steps += 1
                if len(used) >= 2:
                    cross += 1
                elif len(used) == 1 and steps >= 2:
                    self_hi += 1
            f_cross = (N + 1) ** L - N * (2 ** L) + N - 1
            f_self = N * ((2 ** L) - L - 1)
            assert cross == f_cross and self_hi == f_self
            rows.append({
                "N": N, "L": L, "total": total,
                "self_higher": self_hi, "cross_mixed": cross,
            })
    return {"all_exact": True, "rows": rows}


def exp6b_pure_nway_interference() -> dict:
    """
    Exp 6b: Pure N-Way Multi-Adapter Interference under Exact Proper-Subset Cancellation (KMA-1d..f).
    Constructs identity-backbone rank-1 stacks for N in {3, 4, 5, 6} (d = 3N+1, L = 3*2^(N-1)-2)
    satisfying all 4 intra-layer orthogonality conditions and exact zero Mobius interaction on every
    proper subset (2 <= |S| < N), compared against a Star control agreeing identically on all proper subsets.
    """
    t_grid = [2.0 ** -k for k in range(2, 7)]
    rows = []
    for N in range(3, 7):
        w = [(1, 1)]
        for j in range(2, N + 1):
            w = (
                w
                + [(j, 1)]
                + [(i, -s if i == 1 else s) for i, s in w]
                + [(j, -1)]
            )
        D = 3 * N + 1
        L = len(w)
        assert L == 3 * (2 ** (N - 1)) - 2
        I_mat = np.eye(D)
        E_N0 = I_mat[:, N : N + 1] @ I_mat[0:1, :]

        def build_layers(star: bool) -> tuple[list[np.ndarray], float]:
            layers = []
            intra_max = 0.0
            for j, s in w:
                A = np.zeros((N, D, D))
                for i in range(1, N + 1):
                    if i == j:
                        A[i - 1, i, 0 if star else i - 1] = s
                    else:
                        A[i - 1, N + 2 * i, N + 2 * i - 1] = 1.0
                assert np.all(np.linalg.matrix_rank(A) == 1)
                for i in range(N):
                    for k in range(i):
                        Xi, Yk = A[i], A[k]
                        for Z in (Xi.T @ Yk, Xi @ Yk.T, Xi @ Yk, Yk @ Xi):
                            intra_max = max(intra_max, float(np.linalg.norm(Z, ord=2)))
                layers.append(A)
            assert intra_max == 0.0
            return layers, intra_max

        chain_layers, intra_c = build_layers(star=False)
        star_layers, intra_s = build_layers(star=True)

        signed_a = ((-1.0) ** np.arange(N)) * (2.0 ** (-2 - (np.arange(N) % 3)))
        strength_vectors = [np.full(N, t) for t in t_grid] + [signed_a]

        chain_norms = []
        star_full_max = 0.0
        proper_mixed_max = 0.0
        proper_subset_diff_max = 0.0
        signed_exact = False

        for idx_a, a in enumerate(strength_vectors):
            def eval_subsets(layers: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
                F_raw = []
                for mask in range(1 << N):
                    z = a * ((mask >> np.arange(N)) & 1)
                    P = I_mat.copy()
                    for A_ly in layers:
                        P = (I_mat + np.sum(A_ly * z[:, None, None], axis=0)) @ P
                    F_raw.append(P)
                # Copy raw before in-place Mobius inversion
                M_sub = [P.copy() for P in F_raw]
                for i in range(N):
                    # Verify non-trivial singleton effect on private 2D block
                    m_i = L - sum(1 for j, _ in w if j == i + 1)
                    assert F_raw[1 << i][N + 2 * i + 2, N + 2 * i + 1] == a[i] * m_i
                    for mask in range(1 << N):
                        if (mask >> i) & 1:
                            M_sub[mask] = M_sub[mask] - M_sub[mask ^ (1 << i)]
                return F_raw, M_sub

            Fc_raw, Mc = eval_subsets(chain_layers)
            Fs_raw, Ms = eval_subsets(star_layers)

            # Direct verification that Chain and Star agree identically on EVERY proper subset
            for mask in range((1 << N) - 1):
                proper_subset_diff_max = max(
                    proper_subset_diff_max,
                    float(np.max(np.abs(Fc_raw[mask] - Fs_raw[mask]))),
                )
            for mask in range(1 << N):
                if 2 <= mask.bit_count() < N:
                    proper_mixed_max = max(
                        proper_mixed_max,
                        float(np.max(np.abs(Mc[mask]))),
                        float(np.max(np.abs(Ms[mask]))),
                    )

            assert np.array_equal(Mc[-1], float(np.prod(a)) * E_N0)
            assert not Ms[-1].any()
            star_full_max = max(star_full_max, float(np.linalg.norm(Ms[-1], ord=2)))
            if idx_a < len(t_grid):
                chain_norms.append(float(np.linalg.norm(Mc[-1], ord=2)))
            else:
                signed_exact = True

        measured_order = float(np.polyfit(np.log2(np.array(t_grid)), np.log2(np.array(chain_norms)), 1)[0])
        assert proper_mixed_max == 0.0 and proper_subset_diff_max == 0.0 and star_full_max == 0.0
        assert abs(measured_order - N) < 1e-10
        assert signed_exact

        rows.append({
            "N": N,
            "d": D,
            "L": L,
            "subset_count": 1 << N,
            "intra_max": max(intra_c, intra_s),
            "proper_mixed_max": proper_mixed_max,
            "proper_subset_diff_max": proper_subset_diff_max,
            "full_op_norm": chain_norms,
            "chain_t025": chain_norms[0],
            "star_full_max": star_full_max,
            "measured_order": measured_order,
            "signed_strength_exact": signed_exact,
        })

    return {
        "precision": "float64",
        "backbone": "identity",
        "rank": 1,
        "construction": "recursive_shear_commutator",
        "control": "star",
        "t_grid": t_grid,
        "rows": rows,
        "all_gates_passed": True,
    }


def exp7_rmsnorm_hessian_classification() -> dict:
    """
    Exp 7: Exact Shared-RMSNorm Mixed-Hessian Nullity (Quadratic-Cubic Dichotomy)
    and Depth-Induced Quadratic Reactivation under Frozen Nonlinear Transport.
    """
    # --- Exp 7A: Local RMSNorm Quadratic-Cubic Classification ---
    d = 64
    eye = np.eye(d)
    u, v, w = eye[0], eye[32], eye[1]
    ts = (2.0 ** -np.arange(4, 12, dtype=float)).tolist()

    def rms_vec(x: np.ndarray, eta: float) -> np.ndarray:
        return x / math.sqrt(float(np.dot(x, x)) / d + eta)

    local_specs = [
        ("generic", 1.0, 1.0, 1.0, 1e-8, 2),
        ("one_tangent", 0.0, 1.0, 1.0, 1e-8, 2),
        ("double_tangent", 0.0, 0.0, 1.0, 1e-8, 3),
        ("stabilizer_exception", 1.0, 1.0, 0.0, 1.0 / d, 3),
    ]
    local_rows = []
    for name, p, q, z, eta, expected_order in local_specs:
        h = p * u + q * v + z * w
        S = float(np.dot(h, h)) + d * eta
        C2 = math.sqrt(d) * (S ** -2.5) * (3.0 * p * q * h - S * (q * u + p * v))
        hess_norm = float(np.linalg.norm(C2))
        C3 = 0.5 * math.sqrt(d) * (S ** -2.5) * (
            3.0 * (p + q) * h + (3.0 * p * q - S) * (u + v) - 2.0 * (p + q) * (q * u + p * v)
        )
        C_lead = C2 if expected_order == 2 else C3
        lead_norm = float(np.linalg.norm(C_lead))
        assert lead_norm > 0.0, f"Leading analytic coefficient vanished for {name}"

        pts = []
        for t in ts:
            D_t = rms_vec(h + t * (u + v), eta) - rms_vec(h + t * u, eta) - rms_vec(h + t * v, eta) + rms_vec(h, eta)
            d_norm = float(np.linalg.norm(D_t))
            coeff_rel_err = float(np.linalg.norm(D_t / (t ** expected_order) - C_lead) / lead_norm)
            pts.append({
                "t": t,
                "D_norm": d_norm,
                "coeff_rel_err": coeff_rel_err,
            })

        tail = pts[-4:]
        xs = np.log(np.array([r["t"] for r in tail], dtype=float))
        ys = np.log(np.array([r["D_norm"] for r in tail], dtype=float))
        slope, _ = np.polyfit(xs, ys, 1)
        measured_order = float(slope)
        min_t_rel_err = tail[-1]["coeff_rel_err"]

        # Strict falsification gates for Exp 7A
        assert abs(measured_order - expected_order) <= 0.02, f"{name}: order {measured_order} vs {expected_order}"
        assert min_t_rel_err <= 0.005, f"{name}: coeff rel err {min_t_rel_err} > 0.005"
        if expected_order == 3:
            assert hess_norm <= 1e-13, f"{name}: analytic Hessian norm {hess_norm} > 1e-13"
            assert all(r["D_norm"] > 0.0 for r in pts), f"{name}: finite-difference vanished"

        local_rows.append({
            "case": name,
            "p": p, "q": q, "z": z, "eta": eta,
            "S": S,
            "expected_order": expected_order,
            "measured_order": measured_order,
            "hessian_norm": hess_norm,
            "leading_coeff_norm": lead_norm,
            "leading_coefficient_rel_error": min_t_rel_err,
            "rows": pts,
        })

    # --- Exp 7B: Depth-Induced Quadratic Reactivation on Frozen 12L Block-Expert Stack ---
    rng = np.random.default_rng(2026)
    L_max, d_b, d_ff = 12, 64, 128
    scale_ffn = 0.25
    hd, hff = d_b // 2, d_ff // 2

    # Consume exact same RNG stream as Exp 5 so weights & uA, uB are identical
    _Wg = [rng.standard_normal((d_ff, d_b)) / math.sqrt(d_b) for _ in range(L_max)]
    _Wu = [rng.standard_normal((d_ff, d_b)) / math.sqrt(d_b) for _ in range(L_max)]
    _Wd = [scale_ffn * rng.standard_normal((d_b, d_ff)) / math.sqrt(d_ff) for _ in range(L_max)]
    _W_lin = [rand_ortho(rng, d_b) for _ in range(L_max)]

    Wg_blk, Wu_blk, Wd_blk = [], [], []
    for _ in range(L_max):
        gb, ub, db = np.zeros((d_ff, d_b)), np.zeros((d_ff, d_b)), np.zeros((d_b, d_ff))
        gb[:hff, :hd] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        gb[hff:, hd:] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        ub[:hff, :hd] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        ub[hff:, hd:] = rng.standard_normal((hff, hd)) / math.sqrt(hd)
        db[:hd, :hff] = scale_ffn * rng.standard_normal((hd, hff)) / math.sqrt(hff)
        db[hd:, hff:] = scale_ffn * rng.standard_normal((hd, hff)) / math.sqrt(hff)
        Wg_blk.append(gb); Wu_blk.append(ub); Wd_blk.append(db)

    X = rng.standard_normal((d_b, 64))
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    uA = np.zeros((d_b, 1)); uA[:hd, 0] = rng.standard_normal(hd); uA /= np.linalg.norm(uA)
    uB = np.zeros((d_b, 1)); uB[hd:, 0] = rng.standard_normal(hd); uB /= np.linalg.norm(uB)

    # Project inputs onto the exact double-tangent subspace (h0 perp uA, h0 perp uB)
    X = X - uA @ (uA.T @ X) - uB @ (uB.T @ X)
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    max_input_dot = float(max(np.max(np.abs(uA.T @ X)), np.max(np.abs(uB.T @ X))))
    assert max_input_dot < 1e-13, f"Double-tangent orthogonality violated: {max_input_dot}"

    depths = [1, 2, 4, 8, 12]
    eps_values = (2.0 ** -np.arange(8, 12, dtype=float)).tolist()

    def run_block_depth(mode: str, depth: int, eps: float) -> float:
        def fwd(a_on: bool, b_on: bool) -> np.ndarray:
            H = X.copy()
            if a_on:
                H = H + eps * uA
            if b_on:
                H = H + eps * uB
            for l in range(depth):
                if mode == "block_expert_shared_rmsnorm":
                    Hn = rmsnorm(H)
                else:
                    Hn = np.vstack([rmsnorm(H[:hd, :]), rmsnorm(H[hd:, :])])
                H = H + Wd_blk[l] @ (silu(Wg_blk[l] @ Hn) * (Wu_blk[l] @ Hn))
            return H

        F0 = fwd(False, False)
        FA, FB, FAB = fwd(True, False), fwd(False, True), fwd(True, True)
        return float(np.mean(np.linalg.norm(FAB - FA - FB + F0, axis=0) / np.linalg.norm(F0, axis=0)))

    depth_rows = []
    for mode in ["block_expert_shared_rmsnorm", "block_expert_decoupled_rmsnorm"]:
        for depth in depths:
            vals = [run_block_depth(mode, depth, eps) for eps in eps_values]
            if min(vals) > 1e-13:
                xs = np.log(np.array(eps_values, dtype=float))
                ys = np.log(np.array(vals, dtype=float))
                sl, _ = np.polyfit(xs, ys, 1)
                order = float(sl)
            else:
                order = None
            depth_rows.append({
                "mode": mode,
                "depth": depth,
                "I_AB_by_eps": vals,
                "I_AB_eps_max": vals[0],
                "I_AB_eps_min": vals[-1],
                "measured_order": order,
            })

    # Strict falsification gates for Exp 7B
    sh_d1 = next(r for r in depth_rows if r["mode"] == "block_expert_shared_rmsnorm" and r["depth"] == 1)
    sh_d12 = next(r for r in depth_rows if r["mode"] == "block_expert_shared_rmsnorm" and r["depth"] == 12)
    dec_rows = [r for r in depth_rows if r["mode"] == "block_expert_decoupled_rmsnorm"]
    assert sh_d1["measured_order"] is not None and 2.95 <= sh_d1["measured_order"] <= 3.05
    assert sh_d12["measured_order"] is not None and 1.95 <= sh_d12["measured_order"] <= 2.05
    assert sh_d12["I_AB_eps_min"] > 1e-9
    assert all(max(r["I_AB_by_eps"]) < 1e-13 for r in dec_rows)

    return {
        "d": d,
        "local_classification": local_rows,
        "depth_reactivation": {
            "seed": 2026,
            "max_input_dot": max_input_dot,
            "depths": depths,
            "eps_values": eps_values,
            "rows": depth_rows,
        },
        "all_gates_passed": True,
    }


def main() -> None:
    res = {
        "exp1_cascade_scaling": exp1_cascade_scaling(),
        "exp2_krylov_ceiling": exp2_krylov_ceiling(),
        "exp2b_moving_subspaces": exp2b_moving_subspaces(),
        "exp3_super_ceiling": exp3_super_ceiling(),
        "exp3b_post_ceiling_rank": exp3b_post_ceiling_rank(),
        "exp4_hadamard_rmsnorm": exp4_hadamard_and_rmsnorm(),
        "exp4b_full_swiglu_hessian": exp4b_full_swiglu_hessian(),
        "exp5_frozen_hessian": exp5_frozen_hessian_obstruction(),
        "exp6_combinatorics": exp6_combinatorics(),
        "exp6b_pure_nway_interference": exp6b_pure_nway_interference(),
        "exp7_rmsnorm_hessian": exp7_rmsnorm_hessian_classification(),
    }
    out_path = RES_DIR / "results_krylov_v01.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {out_path.name} ({out_path.stat().st_size/1024:.1f} KB)")
    e1 = res["exp1_cascade_scaling"]
    print(f"  Exp1: Random slope={e1['random_unitary_slope_L']:.3f} (R2={e1['random_unitary_r2']:.4f}), Involution L>=4 slope={e1['coherent_involution_Lge4_slope_L']:.3f} (R2={e1['coherent_involution_Lge4_r2']:.4f})")
    e2 = res["exp2_krylov_ceiling"]["rows"]
    r16 = next(x for x in e2 if x["L"] == 16)
    r17 = next(x for x in e2 if x["L"] == 17)
    r32 = next(x for x in e2 if x["L"] == 32)
    print(f"  Exp2: L=16 Lift={r16['propagated_lifting_I_AB']:.2e} -> L=17 Cliff={r17['propagated_lifting_I_AB']:.2e} | L=32 Schur={r32['schur_sharedW_I_AB']:.2e}")
    for row in res["exp2b_moving_subspaces"]["rows"]:
        print(
            f"  Exp2b L={row['L']:2d}: Fixed(rho={row['fixed_random']['rho_star_endpoints']})={row['fixed_random']['I_AB']:.2e} | "
            f"Transported(rho={row['transported']['rho_star_endpoints']}, intra={row['transported']['intra_max']:.2e})={row['transported']['I_AB']:.2e} | "
            f"Shifted(intra={row['shifted']['intra_max']:.2e})={row['shifted']['I_AB']:.2e}"
        )
    for row in res["exp3b_post_ceiling_rank"]["existing_exp3_audit"]:
        print(
            f"  Exp3b-A {row['spectrum']:17s} L={row['L']:2d}: rkQ={row['Q_rank']:2d} rkM={row['M_rank']:2d} "
            f"tail8={row['rank_2r_tail_Q']*100:5.2f}% ord(raw/rk8/full)={row['raw_order']:.3f}/{row['rank_2r_order']:.3f}/{row['full_C1_order']:.3f}"
        )
    e3b_17 = [x for x in res["exp3b_post_ceiling_rank"]["depth_sweep"] if x["L"] == 17]
    for row in e3b_17:
        print(f"  Exp3b-B L=17 {row['spectrum']:17s}: rkQ={row['Q_rank']} rkM={row['M_rank']} rk8_tail_M={row['rank_2r_tail_M']:.2e}")
    e4b = res["exp4b_full_swiglu_hessian"]
    for row in e4b["local_order_hierarchy"]["rows"]:
        print(f"  Exp4b-A {row['case']:18s}: pred={row['predicted_order']} meas={row['measured_order']:.4f} coeff={row['measured_coefficient']:.5f} (pred {row['predicted_coefficient']})")
    sa = e4b["stack_hessian_audit"]
    print(f"  Exp4b-B 12L SwiGLU: pred={sa['predicted_I_AB_eps001']:.3e} obs={sa['observed_I_AB_eps001']:.3e} central_err={sa['central_difference'][-1]['central_relative_error']:.2e} omit_curv={sa['omit_gate_curvature_relative_error']*100:.2f}% omit_coup={sa['omit_gate_value_relative_error']*100:.2f}%")
    e5 = res["exp5_frozen_hessian"]["zero_downstream_adapter_anatomy"]
    for row in e5:
        print(f"  Exp5 {row['mode']:31s}: eps016={row['I_AB_eps016']:.3e} (slope={row['eps_power_exponent_001_004']:.2f})")
    for row in res["exp6b_pure_nway_interference"]["rows"]:
        print(f"  Exp6b N={row['N']} (d={row['d']}, L={row['L']}): intra={row['intra_max']:.1f} proper={row['proper_mixed_max']:.1f} chain(1/4)={row['chain_t025']:.6f} star={row['star_full_max']:.1f} order={row['measured_order']:.6f}")
    e7 = res["exp7_rmsnorm_hessian"]
    for row in e7["local_classification"]:
        print(f"  Exp7A {row['case']:21s}: exp={row['expected_order']} meas={row['measured_order']:.4f} coeff_err={row['leading_coefficient_rel_error']:.2e}")
    for row in e7["depth_reactivation"]["rows"]:
        if row["mode"] == "block_expert_shared_rmsnorm":
            print(f"  Exp7B Shared depth={row['depth']:2d}: I(2^-8)={row['I_AB_eps_max']:.3e}, I(2^-11)={row['I_AB_eps_min']:.3e}, order={row['measured_order']:.4f}")


if __name__ == "__main__":
    main()
