---
title: "Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation"
topic: "phase-cp-ecpbc"
version: "v0.6"
lang: "en"
pdf: "Phase_CP_ECPBC_v0_6_en.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv, quat_one_mul, quat_mul_one, quat_mul_assoc, quat_prod_append, quat_pow_normSq]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, theta-star, packed-int4, shared-axes, gpu-free-gen, edit-resync, lean4]
---

Phase-CP & E-CPBC
# Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation
 Altena-Works Research
Preprint v0.6 · Standalone Lean 4.36.0 (754 lines, 0 sorry, Zero Mathlib) · Archive DOI: 10.5281/zenodo.25148415

## Abstract

Persistent external key-value memory over raw UTF-8 byte streams suffers retrieval degradation when local document edits shift fixed-width patch boundaries. We analyze small-angle unit-quaternion byte products `q(b) = cos θ + sin θ · u_b ∈ SU(2)` packed into exact 16-byte INT4 keys, deriving the single-span margin-optimal angle `θ*(L) = arccos(L^−1/[2(L−1)])` and separating boundary resynchronization from key geometry across nine partitioning rules on a document-disjoint 2,000-passage English, Japanese, and Python index. Under shared random axis tables across three seeds (43 document clusters), calibrating `θ = 0.425 rad` improves retrieval over `0.500 rad` across all nine boundary rules (`+1.11` to `+5.25 pp`); `UTF8-Heuristic` achieves `95.94%` mean Top-1 with 25% fewer patch keys than `Fixed-5B` (`95.58%`; paired 95% CI `+0.36 pp [-0.49, +1.42]`) and retains `93.17%` strict Top-1 on a 2,300-candidate order-sensitive anagram index where equal-budget 16-byte INT4 `MeanPool` collapses to `0.0%`, while widening to `Fixed-24B` cuts persistent key storage to `0.70×` raw passage size with accuracy losses concentrated in prefix insertion (`-37.22 pp`). In a separate iso-byte (`~4.9M` training bytes), matched-512B conditional generation benchmark on an NVIDIA L4 GPU using associative parallel binary-tree SU(2) reduction (`max_diff = 3.0×10^−7` vs. sequential), widening the patch interval to 24 bytes yields `3.45×` median relative throughput with SU(2) keys (BPB `4.039`, `−0.056` lower than standard mean embeddings at `4.095` and `3.93×` speed) relative to a byte-level baseline (`1.00×`, BPB `3.663`), isolating the trade-off between interval width, order-sensitive key computation, and language-modeling loss.

## 1. Introduction


Byte-level language models avoid fixed subword vocabularies, but coupling raw byte streams to persistent external memory (e.g., RPER [2]) exposes a geometric bottleneck: inserting a single byte shifts every downstream fixed-width boundary, invalidating position-aligned keys. Conversely, purely commutative pooling (such as unordered byte mean pooling) resists boundary shifts but discards byte order completely, failing on permutations and structured code.

We investigate whether calibrated small-angle non-Abelian unit-quaternion products in `SU(2)`—compressed to physical 16-byte bit-packed INT4 keys—can preserve both intra-patch order sensitivity and post-edit retrieval accuracy, and how far global patch intervals can be widened before insertion retrieval degrades. Our contributions are fourfold:
- **Closed-form angle calibration and fixed-table analysis (Section 2, Table 2, Figure 1):** We derive `θ*(L) = arccos(L^−1/[2(L−1)])` for single-span substitution-vs-negative separation, extend the negative expectation to fixed 256-byte tables via `‖E[Q]‖² = (cos²θ + sin²θ‖ū‖²)^L`, and mechanically verify ring-level quaternion and `UInt32` affine algebraic invariants in standalone Lean 4.36.0 (Table 1).
- **Confounder-free 9-arm boundary attribution (Section 4.2, Table 3, Figures 2–3):** Sharing identical random unit-axis tables across angles and three seeds over 43 disjoint document clusters, we separate fixed intervals (5–24B), rolling-hash CDC, a UTF-8-guarded delimiter/hash rule (`UTF8-Heuristic`), and causal byte-entropy partitioning (both reset and carryover variants) alongside an equal-budget 16-byte INT4 unordered `MeanPool` control.
- **Physical patch-level INT4 storage vs. runtime accounting (Section 4.2, Table 3):** Every patch key is bit-packed into a physical `[N_patches, 16] uint8` nibble buffer, separating persistent storage (`0.70×–3.80×` raw text), temporary search buffers (`256 KB` FP32 passage matrix), and query latency (`0.45–0.52 ms`). We also test patch-order swaps (`AB` vs. `BA`), showing unweighted summation is commutative (`0.0%`) while position-weighted summation recovers `100.0%` discrimination.
- **Controlled GPU conditional generation study (Section 4.3, Table 4, Figures 4–5):** Using a unit-tested byte-feedback GRU local decoder at matched 512-byte generation length over five repeated trials, we isolate the relative speed and BPB contributions of patch interval width (`K = 1..24B`) and SU(2) re-encoding against a matched `Fixed-24B` standard-embedding control.

## 2. Method and Geometric Analysis


**Small-Angle SU(2) Byte Composition.** Each byte `b ∈ {0,…,255}` is assigned `C = 8` unit axes `u_b,c ∈ S²` and mapped to a unit quaternion `q_c(b) = cos θ + sin θ · u_b,c`. A patch `x = (b_1,…,b_L)` encodes to the ordered product `Q_c(x) = q_c(b_1)⋯q_c(b_L)`, renormalized every four steps. Because left and right multiplication by unit quaternions is isometric, substituting one interior byte preserves the exact inner product `cos²θ + sin²θ ⟨u_b, u_b'⟩` (isotropic expectation `cos²θ`, independent of length `L` and position), while swapping two adjacent bytes yields expectation `1 − (4/3)sin⁴θ`. Setting `θ = π/2` (pure-imaginary quaternions) forces `q(a)² = −1` and deterministic `AABB = BBAA` collisions.

**Single-Span Optimal Angle and Fixed-Table Mean Axis.** Under an idealized independent-axis negative model where unrelated length-`L` spans have expected inner product `x^L` (`x = cos²θ`), maximizing the average margin `x − x^L` gives the unique interior maximum `θ*(L) = arccos(L^−1/[2(L−1)])` (`0.613 / 0.423 / 0.285 rad` for `L = 5 / 16 / 48`). Note that `θ*(L)` optimizes the single-span expected mean margin, not passage-level Top-1 or fixed-table correlation. For a fixed 256-byte table with i.i.d. byte probabilities `p_b` and mean quaternion `q̄ = ∑_b p_b q(b) = cos θ + sin θ · ū` (`ū = ∑_b p_b u_b`), independence gives `E[Q] = q̄^L`; by quaternion power-norm multiplicativity (Lean `P5-7`: `quat_pow_normSq`), the single-channel independent negative expectation follows directly as `‖E[Q]‖² = ‖q̄^L‖² = (‖q̄‖²)^L = (cos²θ + sin²θ‖ū‖²)^L`.

**Bit-Packed INT4 Storage and Patch Aggregation.** Because each coordinate of `Q_c(x)` lies in `[−1, 1]`, all 32 components across 8 channels quantize to signed 4-bit integers in `[−7, +7]` (fixed global scale `1/7`) and pack into exact `16` bytes (two nibbles per `uint8`). Passage keys sum unpacked patch vectors and L2-normalize. While intra-patch multiplication is non-commutative, unweighted inter-patch summation is commutative across swapped equal-length patches (`AB` vs. `BA`); Section 4.2 evaluates position-weighted aggregation to break inter-patch commutativity when needed.

**Formal Verification Scope (Lean 4.36.0).** Table 1 summarizes seven standalone Lean 4.36.0 theorem families (`0 sorry`, zero Mathlib). Theorem `P5-5` verifies ring-level algebraic identities over integer-coordinate quaternions (which extend algebraically to `ℝ`; probabilistic expectations on `S²` are derived analytically and verified empirically rather than mechanized in Lean). Theorem `P5-6` verifies `UInt32` affine state-transition invertibility given a modular inverse `aInv·a = 1` and does not imply collision-free fixed-width hashing.
**Table 1.** Standalone Lean 4.36.0 formal invariants and explicit proof-scope boundaries.

| ID | Lean 4.36.0 Theorem Identifier(s) | Mechanized Scope (754 lines, 0 sorry, Zero Mathlib) |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | Unit-norm closure and common-byte phase cancellation for arbitrary length K |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | Exact lossless flatten bijection and session hard-flush revocation isolation |
| P5-4 | `iso_info_patch_count_upper_bound` | Division-free patch count upper bound M_ent * B <= H_tot |
| P5-5 | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | Integer-coordinate quaternion ring identities (isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); S² expectations proved analytically |
| P5-6 | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | UInt32 affine state-transition associativity, identity, and invertibility given modular inverse aInv*a=1 (does not imply collision-free hashing) |
| **P5-7** | `quat_mul_assoc`, `quat_prod_append`, `quat_pow_normSq` | Quaternion associativity, arbitrary parallel binary-tree reduction equivalence (xs ++ ys), and power norm multiplicativity \|q^n\|² = (\|q\|²)^n |



## 3. Experimental Setup


**Disjoint Multilingual Corpora and Strict UTF-8 Edits.** We partition repository documents strictly at the topic/file level into calibration (4 EN, 4 JA, 39 Python files) and evaluation corpora (6 EN, 6 JA, 29 Python files). From the evaluation corpus (6 EN, 6 JA, 33 Python files), we extract 2,000 UTF-8-valid passages (48–60 B; balanced per-document quota across 43 document clusters, stride 28 B within documents to retain near-duplicate distractors; 96,349 raw bytes) and evaluate 1,200 paired queries across four edits: `head_ins`, `mid_ins`, `mid_sub`, and distinct-character `mid_swap`. Every edited query is asserted to decode cleanly as UTF-8 and differ from the original (0 decode failures, 0 no-op edits). Boundary resynchronization is micro-averaged (`sum(hit)/sum(elig)`) over 300 strictly non-overlapping 256 B windows (verified zero overlap per document; manifest recorded in JSON) so all fixed-width baselines verify exact `0.0%` insertion resynchronization.

**Confounder-Free Angle Comparison and Statistical Protocol.** To eliminate angle-by-axis confounding, we draw three independent random unit-axis tables (seeds 101, 202, 303) and evaluate both `θ = 0.425` and `0.500 rad` using the exact same axes on all nine boundary rules: `Fixed-5/8/12/16/24B`, rolling-hash `CDC`, `UTF8-Heuristic` (delimiter + 3-byte hash with UTF-8 continuation guard), and causal byte-trigram `Causal-ECPBC` trained strictly on calibration documents in both reset (`acc = 0`) and carryover (`acc −= B`) variants. Paired 95% confidence intervals use 5,000 document-cluster bootstrap resamples over all 43 clusters.

**Iso-Byte, Matched-Length GPU Generation Protocol.** All seven generation models (~6.5–6.8M parameters; 4-layer Transformer backbone, `d = 384`, plus a 192-unit conditional byte-feedback GRU local decoder) are trained for 600 BF16 steps with sequence length `S` adjusted per patch width so every arm sees an iso-byte budget of `4.84M–5.07M` training bytes on a single NVIDIA L4 GPU (23.66 GB VRAM, PyTorch 2.14.1+cu130). SU(2) patch composition uses associative parallel binary-tree reduction in `⌈log_2 L⌉` steps (unit-tested against sequential multiplication: `max_diff = 3.0×10^−7`). Automated unit testing confirms that changing the previous emitted byte (`'a'` vs. `'z'`) shifts next-byte logits by `max_diff = 0.6736`. Free generation emits exactly 512 bytes from an identical 64-byte prompt across five synchronized trials after warmup; we report median and IQR relative throughput ratios with `Byte-LM = 1.00×` (absolute median `304.5 B/s`; all raw trial timings and generated patch-step counts are archived in JSON).

## 4. Results


### 4.1 Single-Span Angle Calibration and Fixed-Table Mean Axis


Table 2 and Figure 1 confirm that `θ*(L)` closely tracks the empirical margin maximum across `L ∈ {5, 16, 48}`, increasing the separation margin over `0.500 rad` by up to `+0.130` at `L = 48`. At `L = 5`, however, increasing the mean margin reduces `TPR@1%FPR` from `100.0%` to `99.1%`, underscoring that `θ*(L)` optimizes mean separation rather than tail recall. On fixed 256-byte tables, the analytical mean-axis formula `(cos²θ + sin²θ‖ū‖²)^L` matches unbiased `O(N)` U-statistic estimates (5 batches × 20,000 sequences, ~10^9 pairs) within `≤ 0.00065` absolute error (all within 1.1 SE).
**Table 2.** Single-span angle calibration (2,500 pairs × 8 channels) and fixed-table mean-axis negative expectation verification.

| Span Length | Analytic θ*(L) | Margin at θ*(L) (TPR@1%FPR) | Margin at 0.500 rad | Fixed-Table Neg (Analytic / Emp) |
| --- | --- | --- | --- | --- |
| L = 5 | 0.61328 | **0.52836** (99.1%) | 0.49280 (100.0%) | 0.13631 / 0.13687 ± 0.00079 |
| L = 16 | 0.42334 | **0.77613** (100.0%) | 0.75055 (100.0%) | 0.05327 / 0.05391 ± 0.00063 |
| L = 48 | 0.28503 | **0.89619** (100.0%) | 0.76618 (100.0%) | 0.01980 / 0.01985 ± 0.00036 |


> *[Figure: Figure 1: Synthetic margin]*
 **Figure 1.** Synthetic 1-byte substitution vs. negative separation margin for analytic `θ*(L)` compared against fixed `θ = 0.500 rad` across span lengths `L = 5, 16, 48`.

### 4.2 Multilingual Retrieval, Boundary Attribution, and Memory Accounting


Table 3 summarizes all nine boundary rules under shared axes and physical patch-level `[N_patches, 16] uint8` INT4 keys (`N_patches ∈ [4,228, 22,856]`). Four findings stand out:

**(1) Angle calibration holds across every boundary rule without axis confounding.** Sharing identical unit axes across three seeds, `θ = 0.425 rad` outperforms `0.500 rad` on all nine arms (`+1.11` to `+5.25 pp`, every 43-cluster 95% CI strictly positive; Figure 2).

**(2) UTF8-Heuristic matches Fixed-5B overall with 25% fewer keys, while causal entropy boundaries trail.** `UTF8-Heuristic` reaches `95.94%` mean Top-1 (`99.4%` non-overlapping insertion resync, `96.00%` `head_ins`) using 14,910 keys (`2.48×` raw text) vs. `Fixed-5B`'s `95.58%` using 20,000 keys (`3.32×`). The paired difference (`+0.36 pp [-0.49, +1.42]`) does not detect a statistically significant overall gap. Both reset (`91.33%`, `-4.25 pp [-5.51, -3.10]`) and carryover (`92.00%`, `-3.58 pp [-5.16, -2.28]`) causal entropy rules trail `UTF8-Heuristic` and `CDC` (`94.14%`); carryover lowers insertion resync from `88.0%` to `49.8%` with no statistically significant retrieval gain over reset (`+0.67 pp [-1.04, +2.26]`).

**(3) Widening fixed intervals concentrates accuracy loss in insertions while shrinking persistent storage.** Moving from `Fixed-5B` to `Fixed-24B` reduces persistent INT4 keys from `3.32×` to `0.70×` raw text (total incl. raw text and 4B IDs: `5.15× → 1.88×`; Figure 3). Accuracy drops by `-16.44 pp [-18.55, -14.61]` overall, concentrated in `head_ins` (`-37.22 pp`) and `mid_ins` (`-28.12 pp`), while `mid_sub` and `mid_swap` remain at `96.78%` and `96.78%`. Separating persistent from runtime memory, query execution unpacks patch keys (`0.54–2.92 MB`) and materializes a `256 KB` FP32 passage matrix, yielding `0.45–0.52 ms/query` CPU search latency.

**(4) Equal-budget MeanPool and 2,300-candidate order-sensitive ablation.** Under equal 16-byte bit-packed INT4 storage across three seeds, unordered `MeanPool` achieves `95.47% ± 0.44` on the 2,000-passage index—below both `UTF8-Heuristic` (`95.94%`) and `Fixed-5B` (`95.58%`). Adding 300 anagram distractors (identical byte multiset, reversed 8-byte window order) to form a **2,300-candidate order-sensitive index** causes commutative `MeanPool` to collapse to **`0.0%`** strict Top-1, whereas non-Abelian 16-byte INT4 `SU(2)` retains **`93.17% ± 0.24`** (`UTF8-Heuristic`) and **`92.61% ± 0.24`** (`Fixed-5B`). Across 200 equal-length inter-patch swaps (`AB` vs. `BA` under `Fixed-12B`), unweighted summation yields `0.0%` discrimination while position-weighted aggregation (`α = 0.35`) restores `100.0%`: on the 2,000-passage index, position weighting costs only `-0.25 pp` on `UTF8-Heuristic` (`head_ins +0.11 pp`) thanks to `99.4%` boundary resync, whereas on non-resyncing `Fixed-12B` it degrades `head_ins` by `-7.78 pp` (mean `-4.53 pp`).

**(5) Per-domain multilingual breakdown (EN / JA 3-byte UTF-8 / Python).** Across domains at `θ = 0.425 rad`, `UTF8-Heuristic` achieves `EN 99.08%`, `JA 89.00%`, `Py 99.75%` (vs. `Fixed-5B`: `97.83% / 90.17% / 98.75%`; `CDC`: `96.33% / 88.42% / 97.67%`; `Causal-ECPBC-Reset`: `93.67% / 85.58% / 94.75%`; `Fixed-24B`: `79.58% / 78.83% / 79.00%`). Multibyte Japanese UTF-8 is the hardest domain across all rules, where UTF-8-guarded `UTF8-Heuristic` outperforms unguarded `CDC` by `+0.58 pp`.
**Table 3.** Multilingual 2,000-passage retrieval (3 shared-axis seeds, 43 document clusters). Persistent storage excludes runtime 256 KB FP32 passage matrix and unpacked patch buffers.

| Boundary Rule (2k-Idx, Packed INT4) | Mean K̄ | Resync (Ins/Eq) | Persist Key (Tot) | head_ins | mid_ins | mid_sub | mid_swap | Mean Top-1 (0.425) | Δ(0.425−0.500) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B | 4.82 B | 0.0% / 100.0% | 3.32× (5.15×) | 91.78% | 96.56% | 97.00% | 97.00% | 95.58% ± 0.18 | +2.22 [+1.75, +2.74] |
| Fixed-8B | 7.88 B | 0.0% / 100.0% | 2.03× (3.54×) | 79.22% | 93.67% | 97.00% | 96.89% | 91.69% ± 0.68 | +5.22 [+4.17, +6.30] |
| Fixed-12B | 11.71 B | 0.0% / 100.0% | 1.37× (2.71×) | 69.89% | 86.78% | 97.00% | 97.00% | 87.67% ± 0.24 | +2.56 [+1.64, +3.56] |
| Fixed-16B | 15.47 B | 0.0% / 100.0% | 1.03× (2.29×) | 69.11% | 80.33% | 97.00% | 97.00% | 85.86% ± 0.35 | +5.19 [+3.90, +6.47] |
| Fixed-24B | 22.79 B | 0.0% / 100.0% | 0.70× (1.88×) | 54.56% | 68.44% | 96.78% | 96.78% | 79.14% ± 1.88 | +4.53 [+3.65, +5.45] |
| CDC (rolling hash) | 7.80 B | 97.3% / 98.1% | 2.05× (3.56×) | 93.78% | 94.11% | 94.67% | 94.00% | 94.14% ± 0.21 | +1.44 [+0.96, +1.95] |
| **UTF8-Heuristic** | 6.46 B | 99.4% / 99.4% | 2.48× (4.10×) | 96.00% | 95.56% | 96.00% | 96.22% | **95.94%** ± 0.22 | +1.11 [+0.65, +1.57] |
| Causal-ECPBC (Reset) | 5.14 B | 88.0% / 85.3% | 3.11× (4.89×) | 84.78% | 93.33% | 92.89% | 94.33% | 91.33% ± 0.49 | +5.25 [+4.54, +6.17] |
| Causal-ECPBC (Carryover) | 4.22 B | 49.8% / 42.8% | 3.80× (5.74×) | 89.78% | 93.00% | 91.78% | 93.44% | 92.00% ± 0.36 | +4.36 [+3.38, +5.52] |
| *MeanPool (16B INT4, 0% order)* | — | — | — | 95.67% | 95.67% | 94.56% | 96.00% | *95.47% ± 0.44* | — |


> *[Figure: Figure 2: Prefix insertion under shared axes]*
 **Figure 2.** Prefix-insertion (`head_ins`) Top-1 accuracy comparing `θ = 0.425` vs. `0.500 rad` under identical shared unit axes across three seeds (mean ± 1 SD).
> *[Figure: Figure 3: Persistent INT4 storage vs Top-1]*
 **Figure 3.** Persistent packed INT4 key bytes (relative to raw passage text) versus 2,000-passage mean Top-1 across all nine boundary rules at `θ = 0.425 rad`.

### 4.3 Relative Generation Throughput and Held-Out BPB


Table 4 and Figures 4–5 isolate the effects of interval width, boundary rule, and SU(2) encoding under strict iso-byte training (`4.84M–5.07M` bytes) and matched 512-byte free generation. Using parallel binary-tree SU(2) reduction, widening the fixed interval from 1 to 24 bytes raises median relative throughput monotonically from `1.00×` to `3.45×` (IQR `[3.41, 3.51]`), lowers peak VRAM from `551.8` to `226.0 MB`, and improves patch-LM BPB from `4.341` (`Fixed-5B`) to `4.039` (`Fixed-24B`). Crucially, separating training patch length (`Train K̄`) from actual generated patch length (`Gen K̄ = 512 / global_steps`) explains the speed inversion between the two dynamic rules: during greedy free generation, `UTF8-Heuristic` triggers local `EOS` on `99.2%` of patches (`Gen K̄ = 4.00 B`, 128 global steps, `1.43×`, BPB `4.224`), whereas higher-BPB `Causal-ECPBC` (`4.628`) triggers `EOS` on only `3.0%` of patches and saturates `max_k = 16` (`Gen K̄ = 15.52 B`, 33 global steps, `3.15×`). Across all seven arms, relative throughput is strictly monotonic in generated patch length `Gen K̄` (`1.00 < 4.00 < 4.97 < 11.91 < 15.52 < 23.27 B`). Comparing `Fixed-24B + SU(2)` against the matched `Fixed-24B + StdEmb` control (identical `5.07M` training bytes, `K = 24`, and GRU decoder, no SU(2)) reveals a clean trade-off: parallel-tree SU(2) preserves `88%` of the standard-embedding speedup (`3.45×` vs. `3.93×`) while improving held-out BPB by `−0.056` across all three domains (`4.039` vs. `4.095`). Nevertheless, `Byte-LM` retains the lowest 600-step iso-byte BPB (`3.663`).
**Table 4.** Iso-byte GPU conditional generation benchmark (600 BF16 steps, parallel-tree SU(2), 5 synchronized 512 B trials). `Gen K̄ = 512 / global_steps` during greedy free generation. Retrieval and generation are evaluated independently.

| Model Arm (Iso-Byte ~4.9M B, 512B Exact) | Train B | Train / Gen K̄ | Rel. Speed [IQR] | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | Mean BPB ↓ | ΔBPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (K=1) | 4.92M | 1.00 / 1.00 B | 1.00× [1.00, 1.00] | 3.949 | 3.933 | 3.106 | **3.663** | Ref |
| UTF8-Heuristic + SU(2) + Cond-GRU | 4.96M | 6.15 / 4.00 B | 1.43× [1.42, 1.48] | 4.364 | 4.404 | 3.905 | 4.224 | +0.561 |
| Fixed-5B + SU(2) + Cond-GRU | 4.90M | 5.00 / 4.97 B | 1.88× [1.88, 1.89] | 4.471 | 4.532 | 4.020 | 4.341 | +0.678 |
| Fixed-12B + SU(2) + Cond-GRU | 4.84M | 12.00 / 11.91 B | 2.81× [2.81, 2.82] | 4.296 | 4.401 | 3.873 | 4.190 | +0.527 |
| Causal-ECPBC + SU(2) + Cond-GRU | 4.86M | 5.63 / 15.52 B | 3.15× [3.14, 3.25] | 4.871 | 4.564 | 4.450 | 4.628 | +0.965 |
| Fixed-24B + SU(2) + Cond-GRU | 5.07M | 24.00 / 23.27 B | 3.45× [3.41, 3.51] | 4.163 | 4.258 | 3.695 | 4.039 | +0.376 |
| **Fixed-24B + StdEmb + Cond-GRU** | 5.07M | 24.00 / 23.27 B | **3.93×** [3.92, 4.00] | 4.214 | 4.314 | 3.756 | 4.095 | +0.432 |


> *[Figure: Figure 4: Relative free-generation speed]*
 **Figure 4.** Relative free-generation throughput ratio (median and IQR over five synchronized 512-byte trials, `Byte-LM = 1.00×`).
> *[Figure: Figure 5: Held-out Mean BPB]*
 **Figure 5.** Held-out 3-domain Mean BPB (lower is better) in identical model order to Figure 4.

## 5. Limitations


Several experimental boundaries qualify our conclusions. First, the 600-step iso-byte GPU runs match total training bytes (`4.84M–5.07M` B) rather than total training FLOPs across different patch lengths, and retrieval and generation are benchmarked separately rather than inside a single integrated model. Second, persistent INT4 storage ratios exclude temporary search buffers materialized during retrieval (`256 KB` FP32 passage matrix and unpacked patch vectors). Third, unweighted patch summation is commutative across swapped equal-length patches unless position weights are enabled. Fourth, causal byte-entropy partitioning uses a lightweight trigram estimator rather than a neural entropy model, and `Fixed-K` versus `UTF8-Heuristic` shows no statistically significant difference in overall 2,000-passage mean Top-1. Finally, Lean `P5-5` mechanizes algebraic identities over integer-coordinate quaternions rather than real-valued probabilistic expectations on `S²`.

## 6. Related Work


Subword tokenizers (BPE [5], SentencePiece [6]) compress frequent substrings but couple representations to static vocabularies. Byte-level models (ByT5/CANINE [7]) remove vocabularies at higher sequence cost, motivating hierarchical patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic iso-information windows [10], and pixel-grid byte packing (PIXEL [15], PixelOmni [16]). Content-defined chunking (FastCDC [11]) and edit-aware chunk reuse [14] address boundary resynchronization under edits, while quaternion neural networks [12] and non-commutative holographic binding (GHRR [13], FHRR [14]) study structured hypercomplex representations. Our work differs by deriving edit-specific closed-form similarity curves from a scalar rotation angle and jointly evaluating physical bit-packed INT4 storage, boundary resynchronization, and conditional patch-level generation under controlled ablations.

## 7. Conclusion


Calibrating small-angle `SU(2)` byte keys via `θ*(L)` and bit-packing every patch key into physical 16-byte INT4 buffers yields consistent shared-axis retrieval gains across all nine boundary rules. On a 43-document 2,000-passage multilingual index, `UTF8-Heuristic` achieves `95.94%` mean Top-1 with 25% fewer keys than `Fixed-5B` and retains `93.17%` strict Top-1 under anagram distractors where 16-byte INT4 `MeanPool` collapses to `0.0%`, while widening to `Fixed-24B` compresses persistent key storage to `0.70×` raw text and achieves `3.45×`–`3.93×` relative generation throughput at the cost of insertion-concentrated retrieval loss and higher iso-byte BPB than a byte-level baseline.

## References

- Altena, *Do Language Models Dream of Negative Space?*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
- Altena, *Revocable Persistent External Recall (RPER)*, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation*, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.
- Altena, *Exogenous-Grounded Closed-Loop Recursive Self-Improvement*, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.
- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5*, TACL 2022; J. H. Clark et al., *CANINE*, TACL 2022.
- K. Slagle, *SpaceByte*, NeurIPS 2024; L. Yu et al., *MEGABYTE*, NeurIPS 2023.
- A. Pagnoni et al., *Byte Latent Transformer (BLT)*, arXiv:2412.09871, 2024; *Fast BLT*, arXiv:2605.08044, 2026.
- B. Lester et al., *Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments*, arXiv:2404.03626, 2024.
- W. Xia et al., *FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication*, USENIX ATC 2016.
- Y. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks*, ACL 2019 (arXiv:1906.04393).
- C. Yeung et al., *Generalized Holographic Reduced Representations (GHRR)*, arXiv:2405.09689, 2024.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
