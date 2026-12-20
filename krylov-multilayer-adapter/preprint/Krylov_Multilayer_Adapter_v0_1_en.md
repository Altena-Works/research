---
title: "Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition"
version: "v0.1"
language: "en"
topic: "krylov-multilayer-adapter"
date: "2026-12"
lean_file: "krylov-multilayer-adapter/lean/Krylov_Multilayer_Adapter_Proofs.lean"
lean_theorems: 29
keywords: ["lora-composition", "krylov-ceiling", "per-layer-orthogonality", "transported-subspace", "post-ceiling-rank", "n-way-interference", "schur-invariance", "rmsnorm-hessian", "swiglu-hessian", "lean4"]
---

# Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition (v0.1)

## Abstract
Orthogonal low-rank adaptation [1] and null-space editing methods (O-LoRA [2], AlphaEdit [3], LoRA-Null [4], LoRI [5], OSRM [6], OPLoRA [7], NSC [8], BOD [9]) enforce subspace disjointness *within each layer* to compose multiple adapters without cross-task interference. Mirroring our prior multi-layer obstruction study for linear-recurrent context excision [13], we prove that per-layer orthogonality is fundamentally insufficient in deep networks due to **two distinct, compounding obstructions**, formalized in **29 standalone Lean 4.36.0 theorems** (`0 sorry`, zero Mathlib) and verified across 7 deterministic FP64 CPU experiment families (including Exp 2b, 3b, 4b, and 6b).

1. **Linear Cross-Layer Cascade, Pure N-Way Interference, Effective-Rank Krylov Ceiling, Transported Subspace Isolation & Post-Ceiling Rank Law**: Expanding `prod_{l=1}^L (W_l + sum_{i=1}^N Delta_{i,l})` generates exactly `(N+1)^L - N*2^L + N - 1` mixed cross-adapter monomials (`3^L - 2^(L+1) + 1` for `N=2`, `1.85e15` terms at `L=32`) that bypass intra-layer orthogonality via backbone transport `W_l`, scaling as `Theta(L eps^2)` under random orthogonal transport (slope `1.08`, `R^2=0.9994`), `Theta(L^2 eps^2)` under coherent involution transport (slope `2.29`, `R^2=0.9979`), and exponentially in input-normalized amplitude `‖Delta F(x)‖/‖x‖` (`1.06^L` growth, while canceling in output-normalized `I_AB`) under uniform `1.06x` amplifying transport. For `N >= 3`, recursive rank-1 shear commutators of depth `L = 3*2^(N-1) - 2` on an identity backbone (`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`; Exp 6b, `N=3..6`) prove that all 4 intra-layer orthogonality conditions and all `2^N - N - 2` mixed proper-subset Mobius interactions (`2 <= |S| < N`) can vanish identically (`0.00`, while Chain and Star controls agree identically across all `2^N - 1` proper subsets) while full `N`-way interference equals `(prod a_i) E_{N,0}` with exact scaling `t^N` (orders `3.000-6.000`). Exact rank-`r` **Propagated Observability-Kernel Lifting** is feasible iff `rho_* + r <= d` (`capacity_by_rank`); under generic rank saturation (`rho_* = min(d, (L-1)r)`) for a fixed counterpart adapter, this yields the sharp **Krylov Rank-Depth Ceiling** `L <= floor(d/r)` (`saturated_capacity`, holding without `r | d`): at `d=64, r=4`, interference stays at `2.14e-15` through `L=16` and jumps by **`3.9e10x`** to `8.40e-05` at `L=17`. Depth-free exact isolation is achieved both by **Schur-Invariant Block Isolation** on shared-weight stacks (`3.11e-15` at `L=32`) and by **Transported Subspace Isolation** on arbitrary *heterogeneous* orthogonal backbones (`d >= 3r`), which freezes `rho_* = r` while preserving all 4 intra-layer orthogonality conditions (`I_AB=4.88e-15` at `L=32`; 1-layer cyclic shift control preserves intra-layer orthogonality `1.79e-18` yet jumps `I_AB` to `1.21e-02`). Beyond the generic ceiling (`L > floor(d/r)`), kernel-preserving lifting satisfies the sharp **post-ceiling interference-rank law** `rank Q_L, rank M_L(t) <= min(d, 2r(L - floor(d/r))_+)` (saturated `8..64` over `L=17..24` on both spectra and by explicit block witnesses): full quadratic `C_1 = t^2 Q_L` cuts interference by **`77x-456x`** with cubic `O(t^3)` residuals, rank-`2r` truncation retains quadratic `O(t^2)` scaling (`39.6%-55.3%` tail at `L=20..32`), and at `L=17` (one layer past ceiling) rank-`2r` captures the full all-order operator `M_L(0.05)` to tail `3.94e-11` (Flat) / `2.36e-11` (Power-Law).
2. **Frozen-Backbone Nonlinear Hessian Obstruction, Dichotomy & Full SwiGLU Routing**: On nonlinear 12-layer `RMSNorm` [10] + `SwiGLU` [11] stacks with *zero* downstream adapters, even 100% block-disjoint FFN experts suffer **`16.4%`** cross-adapter interference at `eps=0.16` (dense `RMSNorm+SwiGLU`: **`31.1%`**) alongside the shared-RMSNorm denominator defect `S_A * S_B - S_AB * S_0 = Delta_A * Delta_B != 0`. We establish both an exact **quadratic-cubic mixed-Hessian dichotomy** for shared RMSNorm (`rms_mixed_zero_iff`, `rms_null_forces_cubic`: double-tangent order `3.000` locally, reactivating quadratic `2.000-1.999` across `L=2..12`) and a **complete full-SwiGLU routing classification** (`KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`: separate gate/value disjointness fails, coordinated outputs achieve arbitrary odd orders `t^3, t^5, ...`, yet distinct gate rows enforce 3-way neuron routing globally; omitting gate-value coupling causes `99.50%` error on the 12L stack). Among the five evaluated frozen architectures, **Block-Expert FFN + Decoupled Block-RMSNorm** achieves machine-zero interference (**`1.70e-17`**), while on frozen dense Transformers **Late-Layer Top-k Injection** cuts Hessian cross-talk by **`158x`** (Top-4) to **`634x`** (Top-1) and exact `0` at output [12].

## 1. Prior-Art Positioning (Table 1)
| Method / Study | Orthogonality Scope | Cross-Layer Cascade | Rank-Depth Ceiling | Frozen Norm+SwiGLU Hessian |
| :--- | :--- | :--- | :--- | :--- |
| O-LoRA [2] / OPLoRA [7] (2023-2025) | Per-layer task/base SVD | Not modeled | Not analyzed | Not analyzed |
| AlphaEdit [3] / LoRA-Null [4] (2024-2025) | Single-layer key nullspace | Not modeled | Not analyzed | Not analyzed |
| LoRI [5] / OSRM [6] / NSC [8] (2025-2026) | Per-layer sparse/subspace merge | Per-layer zero only | Not analyzed | Not analyzed |
| BOD [9] (Sep 2026) | Factor-constrained CL diag. | Local drift diagnostic | Not analyzed | Not analyzed |
| **Krylov Lifting + Transported / Block-Norm (Ours)** | **Propagated + Transported + Schur** | **Exact 3^L-2^(L+1)+1 law** | **Exact rho_*+r<=d (generic L<=floor(d/r))** | **Proved 16.4% -> 1.70e-17** |

## 2. Linear Cascade, Krylov Cliff & Super-Ceiling Results (Table 2)
| Linear Regime / Method (d=64, r=4 unless noted) | Depth L | Intra-Layer (Base / Prop) | Baseline Metric | Proposed I_AB | Gain / Cliff |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Random Orthogonal W_l (d=128, r=8, eps=0.08) | 2 -> 32 | <2.3e-18 / - | I_AB=0.0127 (L=32) | - | Slope 1.08 (R^2=0.9994) |
| Coherent Involution W_l (d=128, r=8, eps=0.01) | 4 -> 32 | 0.00 / - | I_AB=0.0084 (L=32) | - | Slope 2.29 (R^2=0.9979) |
| Amplifying 1.06x W_l (d=128, r=8, eps=0.08) | 2 -> 32 | <2.3e-18 / - | ‖dF‖/‖x‖=0.0727 (I_AB=0.0113) | - | 1.06^L abs. blowup (I_AB cancels) |
| **Propagated Kernel Lifting (Sub-Ceiling)** | **16 (=d/r)** | 1.96e-18 / 3.87e-03 | 0.0062 | **2.14e-15** | **Machine-zero (null dim=4)** |
| Propagated Kernel Lifting (Post-Cliff) | 17 (>d/r) | 1.66e-18 / 3.79e-03 | 0.0063 | 8.40e-05 | **3.92e+10x jump (null=0)** |
| **Schur-Invariant Block Isolation (Shared W)** | **32 (>2d/r)** | 1.72e-18 / **3.77e-18** | 0.0128 | **3.11e-15** | **Depth-free machine-zero** |
| Super-Ceiling: Gramian + Rank-2r C_1 (Flat / Pow) | 20 / 32 | <2e-18 / 1.20e-03, 1.49e-03 | 0.0031 / 0.0064 | 7.97e-05 / 1.07e-03 | 39.4x / 5.9x |
| **Super-Ceiling: Gramian + Full Quad. C_1 (Flat / Pow)** | **20 / 32** | <2e-18 / 1.20e-03, 1.49e-03 | 0.0031 / 0.0064 | **7.59e-06 / 8.26e-05** | **414x / 77x** |

### 2.1 Heterogeneous Transported Subspace Isolation (Table 2b, Exp 2b)
| Depth L | Condition (d=64, r=4, eps=0.08) | rank O_1 / rank C_L | Intra-Layer Max | Max Pair ‖dT d‖_F | Output I_AB | Mixed Op ‖dF‖_2 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 16 | Fixed Random B | 60 / 60 | 3.31e-03 | 3.96e-18 | 2.09e-15 | 4.09e-15 |
| 16 | **Transported Subspace (Ours)** | **4 / 4** | **1.70e-18** | **9.48e-18** | **2.30e-15** | **4.81e-15** |
| 16 | 1-Layer Shifted Control | 60 / 60 | 1.70e-18 | 4.81e-03 | 5.77e-03 | 1.53e-02 |
| 17 | Fixed Random B | 64 / 64 | 3.37e-03 | 3.49e-04 | 1.41e-04 | 7.35e-04 |
| 17 | **Transported Subspace (Ours)** | **4 / 4** | **1.70e-18** | **9.57e-18** | **2.42e-15** | **5.13e-15** |
| 17 | 1-Layer Shifted Control | 64 / 64 | 1.70e-18 | 4.81e-03 | 6.07e-03 | 1.60e-02 |
| 32 | Fixed Random B | 64 / 64 | 3.76e-03 | 1.73e-03 | 3.04e-03 | 1.11e-02 |
| 32 | **Transported Subspace (Ours)** | **4 / 4** | **1.79e-18** | **1.39e-17** | **4.88e-15** | **1.42e-14** |
| 32 | 1-Layer Shifted Control | 64 / 64 | 1.79e-18 | 4.84e-03 | 1.21e-02 | 3.07e-02 |

### 2.2 Post-Ceiling Interference Rank Law & Exact Compensation (Table 2c, Exp 3b)
Let `h = floor(d/r)` and `m = (L - h)_+`. For kernel-preserving propagated lifting, both `Q_L` and the all-order `M_L(t)` obey `rank Q_L, rank M_L(t) <= min(d, 2rm)` (saturated `8..64` across `L=17..24` on both spectra and by explicit block-swap witnesses with `cond = 1.0`), and `M_L(t) = Q_L t^2 + R_L(t) t^3` (`KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`).

| Spectrum (d=64, r=4) | L | Cap 2rm | rank Q_L / M_L | Rank-8 Tail eta_8 | Raw Order | Rank-8 Order | Full C_1 Order |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat O(d) | 20 | 32 | 32 / 32 | 39.59% | 2.000 | **2.001** | **3.000** |
| Flat O(d) | 24 | 64 | 64 / 64 | 47.13% | 2.001 | **2.001** | **3.000** |
| Flat O(d) | 32 | 64 | 64 / 64 | 49.31% | 2.000 | **2.000** | **2.999** |
| Power-Law | 20 | 32 | 32 / 32 | 39.70% | 2.001 | **2.000** | **3.000** |
| Power-Law | 24 | 64 | 64 / 64 | 48.50% | 1.999 | **2.001** | **2.999** |
| Power-Law | 32 | 64 | 64 / 64 | 55.27% | 2.000 | **1.999** | **3.000** |

### 2.3 Pure N-Way Multi-Adapter Interference & Proper-Subset Blindness (Table 2d, Exp 6b)
Recursive rank-1 shear commutators of depth `L = 3*2^(N-1) - 2` on an identity backbone (`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`) exhibit exact `0.00` intra-layer overlap, exact `0.00` Mobius interaction on every proper subset (`2 <= |S| < N`), and exact `0.00` discrepancy from an interference-free Star control across all `2^N - 1` proper subsets, while full `N`-way interference equals `(prod a_i) E_{N,0}` (`‖M_[N](t)‖_2 = t^N`).

| N | d / L | Proper Subsets | Intra Max | Proper Mobius Max | Chain-Star Diff (<N) | Chain ‖M_[N](0.25)‖_2 | Star Full Max | Order |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3** | 10 / 10 | 7 | 0.00 | 0.00 | 0.00 | **1.56e-02** | 0.00 | **3.000** |
| **4** | 13 / 22 | 15 | 0.00 | 0.00 | 0.00 | **3.91e-03** | 0.00 | **4.000** |
| **5** | 16 / 46 | 31 | 0.00 | 0.00 | 0.00 | **9.77e-04** | 0.00 | **5.000** |
| **6** | 19 / 94 | 63 | 0.00 | 0.00 | 0.00 | **2.44e-04** | 0.00 | **6.000** |

## 3. Frozen-Backbone Nonlinear Hessian Anatomy (Table 3)
- **SwiGLU [11] Hadamard Support (`d_ff=128..2048`)**: Random orthogonal cross/self ratio = `0.574`, Walsh-Hadamard = `1.000`, Disjoint-Support = `0.000`.
- **RMSNorm [10] Radial Dilution (`M=1..8, alpha=0.2..1.0`)**: Exact `(1 + M*alpha^2)^(-1/2)` law verified to `R^2 = 1.000000`, `max_abs_err = 1.11e-16`.

| Frozen 12L Architecture (Zero Downstream Adapters) | I_AB (eps=0.01) | I_AB (eps=0.08) | I_AB (eps=0.16) | eps-Scaling Slope | Mechanism Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear Orthogonal Backbone | 1.79e-15 | 1.77e-15 | 1.83e-15 | -0.01 | Zero Hessian |
| Dense SwiGLU Only (No RMSNorm) | 6.47e-06 | 4.13e-04 | 0.165% | 2.00 | Hadamard support overlap |
| Dense RMSNorm + SwiGLU | 1.69e-03 | 9.66% | **31.1%** | 1.97 | Shared Norm + Dense SwiGLU |
| Block-Expert FFN + Shared RMSNorm | 9.69e-04 | 5.09% | **16.4%** | 1.94 | **Shared RMSNorm denominator wall** |
| **Block-Expert FFN + Decoupled RMSNorm** | **9.06e-20** | **8.18e-18** | **1.70e-17** | - | **Exact 16-order elimination** |
| Dense 12L Late-Layer Top-4 / Top-1 (eps=0.08) | - | 6.13e-04 / 1.52e-04 | - | 0.00 at l=12 | **158x / 634x frozen-backbone cut** |

### 3.1 Exact Mixed-Hessian Nullity & Depth-Induced Reactivation (Table 3b, Exp 7)
| Configuration (d=64) | Depth L | Predicted Order | Measured Order | Coeff. Rel. Err / I_AB(2^-8) |
| :--- | :---: | :---: | :---: | :--- |
| Generic RMSNorm (p=1, q=1, z=1) | 1 | 2 | 1.999 | rel err 3.99e-04 |
| One-Tangent RMSNorm (p=0, q=1, z=1) | 1 | 2 | 2.000 | rel err 4.05e-04 |
| **Double-Tangent RMSNorm (p=q=0, z=1)** | **1** | **3 (Hessian = 0)** | **3.000** | rel err 5.19e-04 |
| Stabilizer Exception (3p^2=3q^2=S, z=0) | 1 | 3 (Hessian = 0) | 2.998 | rel err 5.97e-04 |
| Block-Expert + Shared RMSNorm (tangent X) | 1 | 3 (local null) | 3.000 | I_AB=9.75e-08 |
| **Block-Expert + Shared RMSNorm (tangent X)** | **2 / 12** | **Reactivated 2** | **2.000 / 1.999** | **I_AB=6.89e-06 / 1.11e-04** |
| **Block-Expert + Decoupled RMSNorm (tangent X)** | **1..12** | **Exact 0** | **N/A (zero)** | **max I_AB=2.80e-21** |

### 3.2 Full SwiGLU Mixed Hessian & Output Cancellation (Table 3c, Exp 4b)
For bias-free SwiGLU `F(h) = D[phi(Gh) * (Uh)]`, `D^2 F(h)[u, v] = D[phi''(Gh) * Uh * Gu * Gv + phi'(Gh) * (Gu * Uv + Gv * Uu)]` (`KMA5.mixed_jet`). Global vanishing for distinct gate rows up to sign enforces 3-way per-neuron routing `(a_i=b_i=0) or (a_i=c_i=0) or (b_i=d_i=0)` (`KMA5.route_iff`, `KMA5.separate`), whereas local output cancellation reaches arbitrary odd orders `2m-1`.

| Full SwiGLU Configuration (Exp 4b) | Predicted Order | Measured Order | Leading Coefficient / Error |
| :--- | :---: | :---: | :--- |
| Crossed Gate-Value, Disjoint Supports | 2 | 2.001 | 1.00098 (pred. 1.0) |
| Single SiLU Gate | 2 | 2.004 | 0.50146 (pred. 0.5) |
| Two-Gate Output Cancellation | 3 | **3.000** | -1.49998 (pred. -1.5) |
| **Three-Gate Output Cancellation** | **5** | **5.000** | **-11.24973 (pred. -11.25)** |
| Sign-Paired Exact Control | Exact 0 | - | max abs 5.55e-17 |
| **Dense 12L SwiGLU, Full Analytical Hessian** | **2** | **2.000** | central rel. err 3.28e-07 |
| Dense 12L SwiGLU, Gate Curvature Omitted | - | - | 9.71% Hessian error |
| **Dense 12L SwiGLU, Gate-Value Coupling Omitted** | - | - | **99.50% Hessian error** |

## 4. Standalone Lean 4.36.0 Formal Proofs (29 Theorems, 0 sorry, Zero Mathlib)
- **KMA-1**: `cross_cascade_bound_general_N`, `cross_cascade_partition_general_N`, `cross_cascade_two_strictly_pos`, `KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`
- **KMA-2**: `per_layer_ortho_fails_cross_layer`, `propagated_lifting_exact_zero_interference`
- **KMA-3**: `krylov_capacity_cliff_sharp`, `schur_block_power_invariant`, `schur_block_arbitrary_L_zero_cascade`, `capacity_by_rank`, `saturated_capacity`, `routed_mixed_word_zero`
- **KMA-4**: `first_order_commutator_exact_cancel`, `KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`
- **KMA-5**: `euclid_ortho_nonzero_hadamard_witness`, `hadamard_zero_iff_disjoint_support`, `KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`
- **KMA-6**: `rmsnorm_ortho_normSq_add`, `shared_rmsnorm_factorization_obstruction`, `shared_rmsnorm_strict_obstruction`, `decoupled_block_rmsnorm_zero_cross`, `rms_mixed_zero_iff`, `rms_null_forces_cubic`

## 5. Explicit Limitations & Conclusion
- **Limitations**: (1) Experiments 1-7 (including Exp 2b, 3b, 4b, and 6b) are deterministic FP64 CPU benchmarks on synthetic linear, SwiGLU, and RMSNorm stacks; task-accuracy Pareto evaluation on pretrained multi-billion-parameter LLMs (including attention softmax Jacobians/Hessians) requires GPU experiments. (2) The generic Krylov ceiling `L <= floor(d/r)` characterizes rank-saturated constraints for a fixed counterpart adapter; coordinated Transported Subspace Isolation assumes orthogonal backbone transport and joint design (`d >= 3r` sufficient), while Schur-Invariant Block Isolation assumes shared `W`. The post-ceiling rank bound `min(d, 2rm)` assumes feasible propagated kernel constraints are retained, and exact all-order compensation requires a strength-specific linear input-to-output correction whose rank saturates at `2rm >= d`. The pure N-way construction (Exp 6b) uses an identity backbone and depth `L = 3*2^(N-1) - 2` as a worst-case impossibility proof for proper-subset certification. (3) The global SwiGLU routing theorem assumes bias-free linear gate/value projections quantified over all base inputs; arbitrary odd-order cancellation uses coordinated output weights. Decoupled Block-RMSNorm cannot be dropped into pretrained dense LLMs without retraining; frozen dense models rely on Late-Layer Top-k injection [12] and `C_1` compensation. (4) Lean 4 formalizes exact algebraic, recursive shear-commutator, capacity-arithmetic, abstract routed-word, noncommutative ring jet-remainder, and finite Hermite separation identities (with real rank-nullity, SVD optimality, and real-analytic Taylor/integral proofs in §2.2-2.4 and §3.3-3.4) rather than IEEE-754 rounding.
- **Conclusion**: Deep multi-layer adapter composition obeys a three-regime linear capacity law—exact isolation (`rho_* + r <= d`), low-rank post-ceiling all-order compensation (`rank M_L(t) <= 2r(L - floor(d/r))_+`), and rank saturation (`2rm >= d`)—while proper-subset diagnostics cannot certify `N >= 3` safety, alongside exact nonlinear obstructions in both shared RMSNorm (quadratic-cubic dichotomy and depth reactivation) and full SwiGLU blocks (3-way routing and arbitrary odd-order local delay). Together with 29 machine-checked Lean 4.36.0 theorems, our results establish a rigorous blueprint for interference-free deep adapter composition.

## References
1. E. J. Hu et al., *LoRA*, ICLR 2022 (arXiv:2106.09685).
2. X. Wang et al., *O-LoRA*, Findings of EMNLP 2023 (arXiv:2310.14152).
3. J. Fang et al., *AlphaEdit*, ICLR 2025 (arXiv:2410.02355).
4. P. Tang et al., *LoRA-Null*, arXiv:2503.02659, 2025.
5. J. Zhang et al., *LoRI*, arXiv:2504.07448, 2025.
6. H. Zhang and J. Zhou, *OSRM*, arXiv:2505.22934, 2025.
7. Y. Xiong and X. Xie, *OPLoRA*, arXiv:2510.13003, 2025.
8. W. Lee, W. Jeong, and K.-J. Yoon, *NSC*, arXiv:2603.26317, 2026.
9. Y. Wang, J. Su, and Y. Ma, *BOD*, arXiv:2609.23594, 2026.
10. B. Zhang and R. Sennrich, *RMSNorm*, NeurIPS 2019.
11. N. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202, 2020.
12. Altena, *Zero-Prompt, Zero-Harness Reversible Output Control*, Preprint v0.2, 2026.
13. Altena, *The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting*, Preprint v0.1, 2026.
