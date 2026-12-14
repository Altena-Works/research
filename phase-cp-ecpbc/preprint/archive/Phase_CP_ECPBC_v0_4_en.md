---
title: "Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval"
topic: "phase-cp-ecpbc"
version: "v0.4"
lang: "en"
pdf: "Phase_CP_ECPBC_v0_4_en.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, small-angle, int4-quantization, edit-resync, byte-patching, lean4]
---

Phase-CP & E-CPBC (v0.4)
# Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval

Preprint v0.4 · Closed-Form SU(2) Similarity Geometry, 16B INT4 Keys, Real EN/JA/Python Retrieval & Lean 4.36.0 Theorems P5-1..P5-6

Preprint v0.4 (Archive Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (P5-1..P5-6, 690 lines, 0 sorry, Zero Mathlib)

## Abstract

Persistent external KV memory (e.g., RPER [2, 3]) requires byte-level keys that remain both *order-sensitive* and *edit-robust* under local document modifications. Building on v0.3's 3-seed Gate E1 (99.87% 1B-prefix re-sync, 64.44% vs. 18.81% RPER Top-1, 5.14 B/concept) and 2×2 boundary-vs-representation study, **v0.4** introduces a complete geometric, quantization, and multilingual retrieval analysis of non-Abelian **Phase-CP** keys together with two new Lean 4.36.0 theorem families (P5-5, P5-6; 690 lines, 0 sorry, zero Mathlib). First (**Stage A1**, 10,000 × 16B spans), we prove and empirically verify exact closed-form expectations for small-angle unit-quaternion products `q(b) = cos θ + sin θ · u_b`: 1-byte substitution preserves expected cosine `cos²θ` (`0.77033` vs. analytic `0.77015` at `θ=0.5 rad`) and adjacent-byte swap preserves `1 − (4/3)sin⁴θ` (`0.92957` vs. `0.92956`), yielding a **+0.75490** margin over unrelated pairs, **100.0% TPR@1%FPR** on both edits, and **0/10,000** `AABB/BBAA` collisions—whereas commutative S¹, quantized torus, and pure-imaginary quaternions (`θ=π/2`) all suffer **10,000/10,000** collisions. Second (**Stage A2**), under equal byte budgets, **8-channel INT4 keys (16 B/key, 4× smaller than 64B FP16)** retain **100.0% TPR@1%FPR** (`Δ=+0.75594`), while FP16 renormalization every 4 steps lowers max L2 composition drift from `0.00339` to `0.00203`. Third (**Stage B**, 64 unique 48B passages across real EN, JA UTF-8, and Python × 4 edit types × 3 seeds), we separate boundary resync (**E-CPBC 94.85%** > CDC 91.10% >> Fixed-5B 50.00%) from key geometry: pairing E-CPBC with **Small-θ INT8** reaches **99.57% mean Top-1** (EN 100.0%, JA 98.96%, Py 99.74%; `head_ins` 99.65%) with zero quantization loss. Finally (**Stage C**), we benchmark the CPU conditional 3-byte local-decoder latency model (`3.66 µs/byte` local cost) while explicitly deferring GPU free-generation throughput and BPB retraining to GPU hardware.

## 1. Background, v0.3 Recap & v0.4 Contributions


Prior work spans subword tokenizers (BPE [5], SentencePiece [6]), raw-byte LMs (ByT5/CANINE [7]), dynamic patching (SpaceByte/MEGABYTE [8], BLT [9]), iso-information segmentation (Equal-Info Windows [10]), content-defined chunking (FastCDC [11]), quantized phase binding and edit-aware reuse [12], and pixel/RGB packing (PIXEL [13], PixelOmni [14]). In v0.3, 3-seed Gate E1 established that E-CPBC achieves **99.87%** 1B-prefix boundary re-sync and **64.44%** post-edit RPER Top-1 (vs. fixed-24B `0.0% / 18.81%` = 3.43×), compresses **5.14 B/concept** (2.41× BPE's 2.13 B/tok), and lowers BPB by `1.140–1.873` vs. fixed-24B while trailing BPE by `+0.033` (EN), `+0.514` (JA), and `+0.104` (Code) BPB; v0.3 also proved a constant-entropy counterexample (repetitive ASCII F1 = `0.000`) and showed via 2×2 decomposition that E-CPBC boundaries drive `+34.7–61.3 pp` mid-edit recovery while Hybrid SU(2) adds `+3.6–5.0 pp` and `100.0%` anagram discrimination.

**What v0.4 adds:** (1) Exact geometric theory explaining *why* Haar-random and pure-imaginary quaternions fail 1-byte substitution retrieval whereas small-angle SU(2) quaternions (`θ ≈ 0.5 rad`) simultaneously achieve `100.0%` edit-tolerant recall and `0/10,000` `AABB/BBAA` collisions; (2) FP16 drift bounds and equal-byte-budget key quantization down to **16 B/key (INT4)**; (3) Real multilingual EN/JA/Python unique-passage retrieval across Fixed-5B, CDC, and E-CPBC; and (4) Lean 4.36.0 formalization of both unit-quaternion edit geometry (**P5-5**) and integer `UInt32` affine exact-match keys (**P5-6**).

## 2. Formal Invariants & Exact SU(2) Geometry (Lean 4.36.0)


Let each byte `b ∈ {0,…,255}` map to a unit quaternion `q(b) = cos θ + sin θ · u_b` with `‖u_b‖ = 1`, and let a patch `x = (b_1,…,b_L)` encode to the ordered product `Q(x) = q(b_1)⋯q(b_L) ∈ SU(2)`. By left/right multiplication isometry of unit quaternions (Theorem P5-5), changing a single interior byte `b_k → b'_k` preserves the exact inner product `⟨Q(x), Q(x')⟩ = ⟨q(b_k), q(b'_k)⟩ = cos²θ + sin²θ ⟨u_b_k, u_b'_k⟩`, whose expectation over isotropic unit axes is **`cos²θ`**—completely independent of patch length `L` and edit position `k`! Similarly, swapping two adjacent bytes `(a,b) → (b,a)` yields `⟨q(a)q(b), q(b)q(a)⟩ = 1 − 2 sin⁴θ (1 − ⟨u_a, u_b⟩²)`, with isotropic expectation **`1 − (4/3) sin⁴θ`**. Conversely, setting `θ = π/2` (pure-imaginary quaternions) forces `q(a)² = −1`, creating a deterministic algebraic collision `q(a)²q(b)² = (−1)(−1) = 1 = q(b)²q(a)²` (`AABB = BBAA`) proved in P5-5. For exact-match hashing where zero collisions are required without fuzzy similarity, Theorem P5-6 proves that `UInt32` affine maps `x ↦ a·x + c (mod 2³²)` form an associative monoid that is exactly invertible whenever a modular inverse `aInv·a = 1` exists (held by all odd multipliers `a`).
**Table 1.** Six standalone Lean 4.36.0 theorem families. Proofs cover algebraic/structural invariants only—not unconditional re-sync or BPB convergence.

| # | Lean 4.36.0 Theorem (Phase_CP_ECPBC_Proofs.lean) | Verified Algebraic / Structural Scope (690 lines, 0 sorry, Zero Mathlib) |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | Brahmagupta-Fibonacci ring closure: unit norm = 1 for arbitrary length K & common-byte cancellation |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | Exact lossless flatten bijection & session hard-flush preventing cross-session revocation leakage |
| P5-4 | `iso_info_patch_count_upper_bound` | Division-free bound M_ent * B <= H_tot linking entropy reduction to compression gain |
| **P5-5 (v0.4)** | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | Unit-quaternion left/right isometry, exact 1B-sub inner-product & adjacent-swap commutator identities, and pure-imaginary AABB=BBAA counterexample |
| **P5-6 (v0.4)** | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | Integer UInt32 affine monoid associativity, identity, composition semantics, and invertibility given modular inverse aInv*a=1 (held by all odd a) |



## 3. v0.4 Empirical Evaluation: Key Geometry, Quantization & Multilingual Retrieval

> *[Figure: Figure 1: v0.4 Small-Angle SU(2) Geometry, Quantization & Multilingual Retrieval]*
 **Figure 1.** (01) Exact closed-form small-angle SU(2) similarity curves `cos²θ` (1B sub) and `1−(4/3)sin⁴θ` (adj swap) match 10,000×16B empirical means to 4 decimals, peaking at `θ=0.5 rad` (`Δ=+0.755`, 100.0% TPR@1%FPR); (02) Equal-byte-budget quantization shows `8ch INT4` (16B, 4× smaller than 64B FP16) retains 100.0% TPR@1%FPR, while FP16 renorm/4 cuts composition drift `0.00339 → 0.00203`; (03) Real EN/JA/Python 64-passage retrieval separates boundary resync (E-CPBC 94.85% > CDC 91.10% >> Fixed-5B 50.0%) from continuous key geometry (Small-θ INT8 reaches 99.65% `head_ins` and 99.57% mean Top-1).

### 3.1 Stage A1: 8-Representation Key Geometry Benchmark (10,000 × 16B)

**Table 2 (Stage A1).** Small-angle unit quaternion (θ=0.5 rad) is the only representation achieving 100.0% TPR@1%FPR on 1-byte substitution with 0/10,000 AABB/BBAA collisions.

| Key Representation (10,000 × 16B) | Adj. Swap Cos | 1B Sub Cos | Neg. Cos | Sub − Neg Δ | TPR@1%FPR (Sub) | AABB/BBAA Collisions |
| --- | --- | --- | --- | --- | --- | --- |
| S¹ Simple (U(1) product) | 1.00000 | 0.00154 | -0.00055 | +0.00209 | 1.10% | 10,000 / 10,000 |
| S¹ Position-weighted | -0.00084 | 0.00181 | 0.00229 | -0.00048 | 1.03% | 0 / 10,000 |
| Pure-Imaginary Quat (θ=π/2) | -0.33314 | 0.00076 | 0.00109 | -0.00032 | 2.20% | 10,000 / 10,000 |
| Haar Random Unit Quat | 0.22635 | 0.00035 | -0.00027 | +0.00061 | 1.23% | 0 / 10,000 |
| **Small-Angle Unit Quat (θ=0.5 rad)** | 0.92957 | 0.77033 | 0.01543 | +0.75490 | 100.00% | 0 / 10,000 |
| Multi-Angle Unit Quat | 0.57919 | 0.57414 | 0.23584 | +0.33830 | 49.41% | 0 / 10,000 |
| Quantized Torus (16B) | 1.00000 | 0.00122 | -0.00081 | +0.00203 | 0.94% | 10,000 / 10,000 |
| Integer Affine mod 2³² (Exact-Match) | 0.00000 | 0.00000 | 0.00000 | +0.00000 | 0.00% | 0 / 10,000 |



### 3.2 Stage A2: FP16 Precision Drift & Equal-Byte-Budget Key Quantization


Over 16-byte sequential composition, FP32 reference drift is `4.0e-07`. Unrenormalized FP16 sequential multiplication accumulates `0.00339` max L2 error; parallel binary-tree reduction yields `0.00308` (max seq-vs-tree diff `0.00321`), and renormalizing every 4 steps lowers FP16 drift to `0.00203`. Under equal storage budgets (Table 3), quantizing 8 small-angle quaternion channels to **INT4 (16 B/key)** cuts external memory footprint **4×** relative to 64B FP16 while maintaining **100.0% TPR@1%FPR** (`Δ=+0.75594`), outperforming 4-channel FP16 at half the bytes (`16 B` vs. `32 B`).
**Table 3 (Stage A2).** Equal-byte-budget key quantization: 8ch INT4 (16B) matches 8ch FP16 (64B) at 100.0% TPR@1%FPR with 4× smaller KV-key memory.

| Quantization Config (θ=0.5 rad, 10k × 16B) | Bytes / Key | 1B Sub Cos | Neg. Cos | Sub − Neg Δ | TPR@1%FPR |
| --- | --- | --- | --- | --- | --- |
| 8ch FP16 (baseline) | 64 B | 0.77072 | 0.01038 | +0.76035 | 100.00% |
| 8ch INT8 (2× smaller) | 32 B | 0.77072 | 0.01037 | +0.76035 | 100.00% |
| 4ch FP16 (2× smaller) | 32 B | 0.76999 | 0.01577 | +0.75422 | 99.98% |
| **8ch INT4 (4× smaller)** | 16 B | 0.76646 | 0.01052 | +0.75594 | 100.00% |



### 3.3 Stage B: Real Multilingual (EN / JA UTF-8 / Python) Unique-Passage Retrieval


We extract 64 unique 48-byte passages each from real English prose, Japanese UTF-8 prose, and Python source files and apply 4 edit types (`head_ins`, `mid_ins`, `mid_sub`, `mid_swap`) across 3 seeds (Table 4). Boundary resynchronization (**E-CPBC 94.85%** > CDC 91.10% >> Fixed-5B 50.00%) rescues `S¹` and `Haar Random` from catastrophic `head_ins` collapse (`5.73% → 93.58%` and `2.26% → 94.62%`). Adding **Small-θ** geometry lifts all three chunkers above `99.4%` mean Top-1, with **E-CPBC + Small-θ INT8** combining the highest boundary resync (`94.85%`) and highest `head_ins` accuracy (**`99.65%`**, mean Top-1 **`99.57%`**, zero degradation vs. FP32).
**Table 4 (Stage B).** Real multilingual unique-passage retrieval cleanly separating boundary resync from continuous small-angle SU(2) key geometry.

| Chunker + Key Family (64 × 3 Domains × 4 Edits × 3 Seeds) | Bnd Resync | head_ins | mid_sub | mid_swap | EN Top-1 | JA Top-1 | Py Top-1 | Mean Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B + S¹ Simple | 50.00% | 5.73% | 100.00% | 99.48% | 66.28% | 64.32% | 64.97% | 65.19% |
| Fixed-5B + Haar Random | 50.00% | 2.26% | 100.00% | 99.65% | 62.63% | 61.98% | 63.28% | 62.63% |
| Fixed-5B + Small-θ FP32 | 50.00% | 99.13% | 100.00% | 100.00% | 100.00% | 100.00% | 99.09% | **99.70%** |
| Fixed-5B + Small-θ INT8 | 50.00% | 99.13% | 100.00% | 100.00% | 100.00% | 100.00% | 99.09% | **99.70%** |
| CDC + S¹ Simple | 91.10% | 95.14% | 93.75% | 94.27% | 95.18% | 94.53% | 93.23% | 94.31% |
| CDC + Haar Random | 91.10% | 93.75% | 94.27% | 93.92% | 94.27% | 92.84% | 93.62% | 93.58% |
| CDC + Small-θ FP32 | 91.10% | 99.48% | 99.13% | 99.83% | 99.87% | 99.48% | 99.09% | **99.48%** |
| CDC + Small-θ INT8 | 91.10% | 99.48% | 99.13% | 99.83% | 99.87% | 99.48% | 99.09% | **99.48%** |
| E-CPBC + S¹ Simple | 94.85% | 93.58% | 97.74% | 94.97% | 98.44% | 94.01% | 94.01% | 95.49% |
| E-CPBC + Haar Random | 94.85% | 94.62% | 97.22% | 95.83% | 98.70% | 94.40% | 94.79% | 95.96% |
| E-CPBC + Small-θ FP32 | 94.85% | 99.65% | 99.31% | 99.65% | 100.00% | 98.96% | 99.74% | **99.57%** |
| **E-CPBC + Small-θ INT8** | 94.85% | 99.65% | 99.31% | 99.65% | 100.00% | 98.96% | 99.74% | **99.57%** |



### 3.4 Stage C: CPU Conditional Local-Decoder Latency Model


To model amortized decoding speed without local GPU execution, we benchmark a conditional 3-byte local decoder step on CPU (measured `3.66 µs/byte`) coupled with a `1.0 ms` backbone step (Table 5). Increasing mean patch length from `K̄=1.0` to E-CPBC's measured `K̄=5.14 B/concept` raises projected throughput **5.0×** (`981.7 → 4,912.8 B/s`), reaching `10,989.6 B/s` at `K̄=12.0`.
**Table 5 (Stage C).** CPU analytical latency model combining measured local-decoder step (3.66 µs/B) with 1.0 ms backbone step.

| Mean Patch Length K̄ | Amortized Latency (µs/B) | Projected Throughput (B/s) |
| --- | --- | --- |
| Kbar=1.0 | 1018.66 µs/B | 981.7 B/s |
| Kbar=3.0 | 343.99 µs/B | 2,907.0 B/s |
| Kbar=5.14 | 203.55 µs/B | 4,912.8 B/s |
| Kbar=8.0 | 133.16 µs/B | 7,509.7 B/s |
| Kbar=12.0 | 90.99 µs/B | 10,989.6 B/s |



## 4. Explicit Limitations & Conclusion
  **Explicit v0.4 Limitations:** (1) Stage C free-generation GPU throughput (`≥5,000 B/s` target) and 3-domain EN/JA/Python BPB retraining with the conditional local decoder remain deferred until GPU runtime attachment; Table 5 reports a CPU analytical latency model only. (2) At 4.8–6.7M scale (v0.3 Gate E1), BPE still leads in raw BPB (+0.033 EN, +0.514 JA, +0.104 Code). (3) Unconditional boundary re-sync does not hold on constant-entropy repetitive streams (RepASCII F1 = 0.000).

**Conclusion:** Small-angle SU(2) unit-quaternion products (`θ = 0.5 rad`) resolve the geometric tension between order sensitivity and 1-byte edit tolerance—achieving `0/10,000` `AABB/BBAA` collisions, exact closed-form similarity verified in Lean 4.36.0 (P5-5), 4× key compression at `16 B/key` INT4 with `100.0%` TPR@1%FPR, and `99.57%` real EN/JA/Python post-edit Top-1 retrieval when paired with E-CPBC adaptive boundaries.

## References

- Altena, *Do Language Models Dream of Negative Space? (v0.8)*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
- Altena, *Revocable Persistent External Recall (RPER)*, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation*, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.
- Altena, *Exogenous-Grounded Closed-Loop Recursive Self-Improvement*, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.
- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5*, TACL 2022; J. H. Clark et al., *CANINE*, TACL 2022.
- K. Slagle, *SpaceByte*, NeurIPS 2024; L. Yu et al., *MEGABYTE*, NeurIPS 2023.
- A. Pagnoni et al., *Byte Latent Transformer (BLT)*, arXiv:2412.09871, 2024.
- B. Lester et al., *Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments*, arXiv:2404.03626, 2024.
- W. Xia et al., *FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication*, USENIX ATC 2016.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
