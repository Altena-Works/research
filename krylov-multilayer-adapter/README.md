# Beyond Per-Layer Orthogonality: The Krylov Rank–Depth Ceiling and Frozen-Normalization Hessian Obstruction (`v0.1`)

Standalone preprint (**English & Japanese PDFs + full-text YAML-frontmatter Markdown**), **29 standalone Lean 4.36.0 formal proofs** (`0 sorry`, `0 warnings`, zero Mathlib), white-base figures, and deterministic FP64 CPU verification scripts analyzing multi-layer cross-adapter interference in deep linear and nonlinear (`RMSNorm + SwiGLU`) networks.

## Contents
- `preprint/`: `Krylov_Multilayer_Adapter_v0_1_{en,ja}.{pdf,md}`.
- `lean/Krylov_Multilayer_Adapter_Proofs.lean`: 29 standalone Lean 4.36.0 theorems across six families (`KMA-1` combinatorial cascade partition & recursive shear-commutator pure `N`-way interference invisible to all proper subsets for arbitrary `N >= 3`; `KMA-2` per-layer orthogonality counterexample & arbitrary-depth propagated observability-kernel lifting; `KMA-3` sharp Krylov rank–depth cliff, exact effective-rank capacity criterion `rho_* + r <= d`, depth-free Schur block isolation, & heterogeneous transported-subspace routed-word annihilation; `KMA-4` first-order commutator cancellation, arbitrary-depth noncommutative cubic remainder `M_L(t) = Q_L t^2 + R_L(t) t^3`, compressed rank-`k` residual, & post-ceiling boundary factorization; `KMA-5` SwiGLU Hadamard disjoint-support equivalence, full mixed-jet decomposition, 3-way neuron routing iff, & arbitrary-width Hermite polynomial separation; `KMA-6` RMSNorm orthogonal norm-square additivity, exact shared-RMSNorm denominator factorization obstruction `S_A S_B - S_AB S_0 = Delta_A Delta_B != 0`, arbitrary-depth decoupled block-RMSNorm zero cross-interference, & exact quadratic–cubic mixed-Hessian dichotomy).
- `figs/`: White-base (`rx="0"`) SVG + 2x PNG figures (`fig01_krylov_cascade_and_ceiling`, `fig02_frozen_hessian_and_late_layer`, `fig03_post_ceiling_rank_and_order`, `fig04_full_swiglu_hessian`, `fig05_pure_nway_interference`).
- `results/`: `results_krylov_v01.json` (Exp 1–7, including Exp 2b, 3b, 4b, 6b).
- `scripts/`: `bench_krylov_v01_all.py`, `make_krylov_v01_figures.py`, `build_krylov_v01.py`.

## Verify Lean 4.36.0 Proofs
```bash
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true lean/Krylov_Multilayer_Adapter_Proofs.lean
```
