---
title: "The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting for Exact Multi-Layer Context Excision in Deep Linear-Recurrent Models"
version: "v0.1"
language: "en"
topic: "erlang-multilayer-excision"
date: "2026-12"
lean_file: "erlang-multilayer-excision/lean/Erlang_Multilayer_Excision_Proofs.lean"
lean_theorems: 48
keywords: ["state-space-models", "context-excision", "hockey-stick-obstruction", "mixed-source-envelope", "erlang-wavefront", "block-triangular-monoid", "padded-segment-tree", "lean4"]
---

# The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting for Exact Multi-Layer Context Excision in Deep Linear-Recurrent Models (v0.1)

## Abstract
Retroactively deleting a prompt span `[l, r)` from compressed recurrent hidden states without full `O(T)` sequence replay is a fundamental challenge for state-space and linear-attention models (Mamba-2, Gated DeltaNet). Recent work on Prefix-Monoid Excision (PME) [1] solves *single-layer* excision in `O(log T)` via division-free semidirect monoid segment trees, but empirically retains `~1e-1` upper-layer counterfactual forcing residuals. We establish the exact theory of this multi-layer wall in homogeneous scalar cascades and prove a certified executable arbitrary-span architectural resolution, backed by **48 standalone Lean 4.36.0 theorems** (`0 sorry`, zero Mathlib) and deterministic CPU verification. First, for homogeneous scalar cascades, we derive an exact **Initial-Residual Decomposition** of excision-induced forcing into discrete Erlang components indexed by boundary-source depth `q = l - j`, proving exact rightmost discrete modes `u_q* = floor(q*gamma/(1-gamma))` and adjacent-tie conditions (verified across all `77` exact rational depth-decay configurations, `0` discrepancies). Second, we prove that the finite-horizon **Hockey-Stick law** `R_l(H,S) = C(H+l-2,l-1)/C(S+l-2,l-1)` (exact endpoints `R(0,S)=0`, `R(S,S)=1`) is exact for isolated first-layer forcing and gives the **sharp worst-case removal fraction** over all nonnegative boundary-source mixtures (`R_l(H,S) <= R_l^mix(H,S) <= H/S`; verified across `497,344` exhaustive exact-rational cases, `0` discrepancies; decisive counterexample `(l=3, S=2, H=1, d=(1,1))` gives `2/5` vs single-source `1/3`). At depth 12 and suffix length 960, the exact range of minimum error-halving replay horizons is `[480, 902]` tokens (worst-case **902/960 = 93.96%**, balanced terminal weights `844`, asymptotic limit `93.89%`). A nonlinear 12-layer Gated-DeltaNet exhibits qualitatively related persistence, retaining a Layer-12 relative error of `5.31e-02` (max across layers `5.31e-02`) after `80.0%` suffix replay at `gamma=0.999`. Third, we prove an end-to-end **Certified Immutable-Tree Excision Theorem**: lifting `L` coupled layers driven by a translation-equivariant causal width-`W` local stem into an `L x L` block lower-triangular semidirect monoid inside an immutable capacity-`N=2^ceil(log2 T)` tree padded with identity on `[T, N)` recovers exact counterfactual states for *any* valid span `0 <= l <= r <= T` and every initial state in at most `2*ceil(log2 T) + B + 1` affine compositions (`B = min(W-1, T-r)`), proved on the same executable Lean query definition. Exact-integer correspondence tests pass `2,862,208` range queries and `52,352` arbitrary-span excisions (`0` discrepancies) plus live Lean-to-Python trace matching; `1,920` 12-layer FP64 queries (`46,080` layer checks, max scaled residual `2.07e-14`, including orthogonal diagonal reflections `beta=2` and singular projectors `beta=1`) achieve **55.5x** measured single-threaded CPU speedup at `T=16,384` (`0.731 ms` vs. `40.59 ms`; cached-replay FLOP ratio `23.79x`; `588 MiB`).

## 1. Prior-Art Positioning
| Method / Study | Query Complexity | Deep L-Layer Exactness (gamma -> 1) | Singular det(A_t)=0 | Forcing-Residual Theory |
| :--- | :---: | :---: | :---: | :--- |
| Subtract or Replay? [2] (Jul 2026) | O(T) replay | Exact via O(T) replay | Yes | Coupled subtraction fails |
| Prefix-Monoid Excision [1] (Dec 2026) | O(b log_b T) single-layer | No (~1e-1 upper-layer leak) | Yes | Empirical audit only |
| Truncated Prefix Replay (H < S) | O(H + log T) | **Sharp worst-case Hockey-Stick envelope (nonneg. cascades)** | Yes | **Proved (E1–E2)** |
| **Block-Triangular Lifting (Ours)** | **<= 2*ceil(log2 T)+B+1 comps (padded)** | **Exact (FP64 <=2.07e-14 across 46K checks)** | **Yes (beta=1 verified)** | **Erlang-l + Mixed Envelope + Lift** |

## 2. Formal Theory & Standalone Lean 4.36.0 Proofs (48 Theorems)
- **Physical Cascade-to-Replay Bridge (`scaledCascade_source_superposition`, `scaledReplay_tail_exact`, `scaledReplay_sourcewise_exact`, `scaledReplay_mixture_envelope`)**: For `delta_j(0) = d_j`, `delta_1(n+1) = gamma * delta_1(n)`, `delta_j(n+1) = gamma * delta_j(n) + delta_{j-1}(n+1)`, the exact state solution is `delta_l(n) = gamma^n * sum_{j=1}^l d_j * C(n+l-j-1, l-j)` (state-response depth `q = l - j` vs. incoming forcing depth `k = l - j - 1`). Stitched replay initializes `e_l(H) = 0` (`d_l` absent because the target boundary state is corrected) and evolves `e_l(n+1) = gamma * e_l(n) + delta_{l-1}(n+1)`, yielding `E_l(H, S) = gamma^S * (A_l(S) - A_l(H))` with `A_l(x) = sum_{j=1}^{l-1} d_j * C(x+l-j-1, l-j)`, so `gamma^S` cancels identically from `R_l^mix(H, S) = A_l(H) / A_l(S)` (verified across `825,360` exact-rational replay cases, 120 target-invariance checks, 9 fixtures, and 2 negative controls; `0` discrepancies).
- **Certified Immutable-Tree Excision Theorem (`paddedTree_excision_exact`, `paddedTree_excision_cost`)**: Let `T >= 1`, `W >= 1`, `h = ceil(log2 T)`, `N = 2^h`, and `0 <= l <= r <= T`. Construct an immutable binary segment tree of capacity `N` storing `P_parent = P_right o P_left` and padding unused leaves `[T, N)` with identity. Chronologically composing cached prefix `[0, l)`, `B = min(W - 1, T - r)` reconstructed boundary leaves, and **identity-padded suffix `[r + B, N)`** equals the compacted counterfactual rollout on `X'` for every initial state `z0` and arbitrary depth `L`, preserves lower-triangular causality, requires no inverses, and performs at most `2h + B + 1` nontrivial affine compositions. Lean certifies counterfactual equality and the number of ordered product combinations on the same executable query definition; logarithmic matrix-query complexity assumes precomputed, materialized affine node summaries realized and independently validated in NumPy. Querying unpadded `[r+B, T)` can violate this bound: at `T=255, N=256, h=8, W=1, [63,65)`, unpadded `[65,255)` takes `13` nodes (`18 > 17` comps), whereas padded `[65,256)` takes `7` nodes (`12 <= 17`).
- **Unit-Normalized Diagonal Determinant**: `det(gamma * (I - beta * k k^T)) = gamma^d * (1 - beta * ||k||_2^2)`. Under unit normalization `||k||_2 = 1` (zero-key fallback `k = 0 -> A = gamma*I`), `gamma=1, beta=2` gives an orthogonal Householder reflection (`det=-1`) and `gamma=1, beta=1` gives a singular orthogonal projector (`det=0, A^2=A`); nonzero subdiagonal couplings make the full lifted matrix nonorthogonal.
- **E1 (1)**: `pow_decay_cancellation`.
- **E2 (24)**: `choose_zero_right`, `choose_succ_succ`, `cascadeCoeff_eq_binom`, `hockey_stick_identity`, `hockey_stick_prefix_exact`, `choose_mono_left`, `hockey_stick_tail_exact`, `hockey_stick_endpoint_zero`, `hockey_stick_endpoint_full`, `hockey_stick_removal_lower_bound`, `hockey_stick_removal_upper_bound`, `hockey_stick_halving_necessary`, `cascade_source_superposition`, `cascade_mixed_tail_exact`, `hockey_stick_depth_antitone`, `hockey_stick_mixture_lower_bound`, `hockey_stick_mixture_upper_bound`, `hockey_stick_mixture_extremizers`, `erlang_mode_ratio_iff`, `erlang_rightmost_mode`, `scaledCascade_source_superposition`, `scaledReplay_tail_exact`, `scaledReplay_sourcewise_exact`, `scaledReplay_mixture_envelope`.
- **E3 (23)**: `blockTri2_mul_assoc`, `blockTri2_id_mul`, `blockTri2_mul_id`, `affineTri2_comp_assoc`, `affineTri2_comp_id_left`, `affineTri2_comp_id_right`, `affineTri2_eval_comp`, `affineTri2_excision_exact_eq_counterfactual`, `local_window_boundary_isolation`, `lowerCausal_id`, `lowerCausal_comp`, `rollout_append`, `localStem_suffix_shift`, `arbitrarySpan_excision_exact`, `canonicalCover_composition_bound`, `paddedTree_node_correct`, `orderedFold_composition_count`, `paddedTree_query_cover_count`, `paddedTree_query_exact`, `paddedTree_suffix_identity`, `paddedTree_lowerCausal`, `paddedTree_excision_exact`, `paddedTree_excision_cost`.

## 3. Empirical Results & Measured CPU Scaling (L=12)
*(Normalizations: DeltaNet `eps_Delta,l = ||S_hat_l - S_cf_l||_F / (||S_cf_l||_F + 1e-15)`; Lifted vector states `eps_lift,l = ||z_hat_l - z_cf_l||_2 / max(1, ||z_cf_l||_2)`.)*

| Architecture & Configuration (L=12) | Decay gamma / beta | Method / Span | Layer 1 Err | Layer 6 Err | Layer 12 Err | Max Err (12L) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| DeltaNet Fast-Decay (suf=760) | 0.940 / 0.65 | Naive PME (H=0) | 0.00e+00 | 3.46e-16 | 5.95e-16 | 5.95e-16 |
| DeltaNet Mid-Decay (suf=960) | 0.985 / 0.65 | Naive PME (H=0) | 0.00e+00 | 1.60e-06 | 1.55e-04 | 1.55e-04 |
| DeltaNet Mid-Decay (suf=960) | 0.985 / 0.65 | 53.3% Replay (H=512) | 0.00e+00 | 1.28e-06 | 1.51e-04 | 1.51e-04 |
| DeltaNet Slow-Decay (suf=960) | 0.999 / 0.65 | Naive PME (H=0) | 0.00e+00 | 5.10e-02 | 9.69e-02 | **1.25e-01** |
| DeltaNet Slow-Decay (suf=960) | 0.999 / 0.65 | 80.0% Replay (H=768) | 0.00e+00 | 1.71e-02 | 5.31e-02 | **5.31e-02** |
| **Block-Tri Lifting (Slow Contractive)** | **0.999 / 0.80** | **SegTree [129,193), 10 comps** | **3.44e-16** | **3.37e-16** | **7.75e-16** | **1.43e-15** |
| **Block-Tri Lifting (Orth. Diag.)** | **1.000 / 2.00** | **SegTree [129,193), 10 comps** | **4.21e-15** | **3.38e-15** | **3.04e-15** | **8.58e-15** |
| **Block-Tri Lifting (Singular Proj.)** | **1.000 / 1.00** | **SegTree [129,193), 10 comps** | **1.78e-16** | **4.13e-16** | **4.35e-16** | **1.14e-15** |

- **Measured CPU Latency (single-threaded BLAS, 31-rep median, `W=4, D=48`, unaligned `[129,193)` vs. cached-leaf suffix replay with matched boundary FLOPs)**:
  - `T=256`: `0.320 ms` vs `0.354 ms` (`1.11x`, FLOP ratio `0.17x`, `8` comps, `9.19 MiB`)
  - `T=1024`: `0.344 ms` vs `1.244 ms` (`3.62x`, FLOP ratio `1.71x`, `10` comps, `36.75 MiB`)
  - `T=4096`: `0.426 ms` vs `6.201 ms` (`14.6x`, FLOP ratio `6.69x`, `12` comps, `147.00 MiB`)
  - `T=16384`: `0.731 ms` vs `40.59 ms` (`55.5x`, FLOP ratio `23.79x`, `14` comps, `588 MiB`)
- **Qualified Nonlinear Depth-Peak Correlation**: Non-residual 12-layer SiLU SSM with identity-transition deletion (`gamma=0.94`, zero-based indices vs. integer modes) yields squared Pearson `r^2 = 0.9677` (reported separately from the exact linear rational wavefront verification).

## 4. Explicit Limitations & Conclusion
- **Limitations**: (1) Block-Triangular Lifting restricts long-range cross-layer interactions to linear block lower-triangular couplings driven by a translation-equivariant local width-`W` stem; drop-in retrofit to pretrained nonlinear-between-layers LLMs cannot bypass persistent forcing residuals, and 1B+ LM expressivity requires GPU pretraining. (2) Dense `D=Ld` segment trees incur `O(TD^3)` build, `O(TD^2)` storage (`588 MiB` at `T=16K, D=48`), and `O((B+log T)D^3)` query work; products of block-bidiagonal leaves generally fill lower diagonals, so banded compression requires a separate structural closure argument. (3) The exact mixed-source envelope assumes nonnegative discrepancies in matched-`gamma` homogeneous cascades; signed discrepancies can cancel (`d=(2,-3)` gives `E_3(0,2)=0`), and nonlinear DeltaNet observations are single-seed measurements. (4) Lean 4 formalizes the executable mathematical tree algorithm over exact `Nat`/`Int`/`Fin L -> V` transformations; NumPy kernels and IEEE-754 rounding are validated empirically.
- **Conclusion**: The General Initial-Residual Decomposition, exact rational Erlang modes, sharp mixed-source Hockey-Stick envelope, and Certified Executable Padded-Tree Excision Theorem (48 Lean 4.36.0 theorems, `2,862,208` range-query + `497,344` mixed-source + `52,352` arbitrary-span exact tests, `46,080` FP64 layer checks, and `55.5x` measured CPU speedup at `T=16K`) establish an algebraically exact, sub-millisecond architecture for multi-layer context excision even under orthogonal and singular transitions.

## References
1. A. Shuravin, *Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models*, alphaXiv Preprint, Dec. 2026.
2. V. Ramesh, *Subtract or Replay? Exact Deletion from Language-Model Memory*, arXiv:2607.27539, Jul. 2026.
3. T. Dao and A. Gu, *Mamba-2*, ICML 2024.
4. S. Yang et al., *Gated Delta Networks*, ICLR 2025.
5. A. Hatamizadeh, Y. Choi, and J. Kautz, *Gated DeltaNet-2*, arXiv:2605.22791, 2026.
6. X. Zhang et al., *KDA+*, arXiv:2611.34051, 2026.
7. G. E. Blelloch, *Prefix Sums and Their Applications*, CMU-CS-90-190, 1990.
8. Altena, *Revocable Paged-Exact Residual (RPER)*, Preprint v0.3, 2026.
