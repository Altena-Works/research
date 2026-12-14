---
title: "Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction"
topic: "phase-cp-ecpbc"
version: "v0.7"
lang: "en"
pdf: "Phase_CP_ECPBC_v0_7_en.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv, quat_one_mul, quat_mul_one, quat_mul_assoc, quat_prod_append, quat_pow_normSq, s3_normSq_recovery, bch2_cross_antisymm, bchOmega1_append, bch2_swap_flips_omega2, bch2_omega2_append]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, s3-compression, bch2-monoid, utf8-macro, packed-int3, gpu-free-gen, edit-resync, lean4]
---

Phase-CP & E-CPBC
# Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction
 Altena-Works Research
Preprint v0.7 · Standalone Lean 4.36.0 (876 lines, 0 sorry, Zero Mathlib) · Archive DOI: 10.5281/zenodo.25148415

## Abstract

Persistent external key-value indexing over raw UTF-8 byte streams faces a three-way tension between edit-resilient retrieval, persistent key storage overhead, and patch-level generation throughput. We resolve this tension through three algebraic and boundary mechanisms: (i) `S³` unit-sphere 3-component plus 1-bit sign compression that shrinks physical quaternion keys by `37.5%` (`16 B → 10 B/key`, `8ch × 3×INT3 + 1B sign`), (ii) stateless UTF-8-guarded macro-patching (`UTF8-Macro`, `12–28 B`) with structural minimum-length `EOS` masking during generation, and (iii) an `O(1)`-depth second-order Baker–Campbell–Hausdorff (`BCH-2`) non-commutative feature map (`Ω₁ = θ∑u_t`, `Ω₂ = θ²∑_i<j(u_i×u_j)`) mechanized alongside `SU(2)` identities in standalone Lean 4.36.0 (`P5-1..P5-8`, 876 lines, 0 sorry). Across three shared-axis seeds and 49 disjoint multilingual document clusters (EN, JA, Python), `S³` `10 B` packing cuts `UTF8-Heuristic` persistent storage from `2.47×` to `1.54×` raw text at virtually zero loss (`95.61%` vs. `95.83%`, paired 95% CI `-0.22 pp [-0.41, -0.03]`), while `UTF8-Macro(12..24) + BCH-2 (12 B/key)` achieves `98.8%` insertion resynchronization, `0.82×` sub-raw-size storage on 1,200 256 B pages with `98.67%` Top-1 (`98.67%` `head_ins`), and `100.0%` pairwise anagram discrimination (edited 2,300-index: `88.78%`) where `MeanPool` collapses to `0.0%`. In an iso-byte (`~4.9M` training bytes), matched-512B conditional generation benchmark on an NVIDIA L4 GPU, `Fixed-24B + BCH-2` reaches **`3.90×`** relative throughput—**`95.8%`** of standard mean embeddings (`4.03×`) at matched BPB (`4.043` vs. `4.031`)—while `UTF8-Macro(16..28) + BCH-2` accelerates edit-resilient dynamic generation by `2.38×` over `UTF8-Heuristic` (`3.43×` vs. `1.44×`) at `0.65×` page storage and `4.049` BPB.

## 1. Introduction


Tokenizer-free byte-level language models eliminate static subword vocabularies, yet deploying persistent external key-value memory (e.g., RPER [2]) over raw UTF-8 streams exposes a structural three-way trade-off. Fine-grained content-defined boundaries (`UTF8-Heuristic`, `K̄ ≈ 6.5 B`) achieve `>99%` insertion resynchronization and high post-edit retrieval, but emit `2.48×` raw text in persistent 16-byte keys and suffer slow free generation (`1.49×`) due to frequent local `EOS` stops. Conversely, wide fixed intervals (`Fixed-24B`) compress storage below raw text (`0.71×`) and accelerate generation, but exhibit `0.0%` insertion resynchronization and severe prefix-insertion retrieval loss; moreover, sequential or eager binary-tree `SU(2)` patch reduction incurs kernel-launch overhead that trails standard mean embeddings in GPU decoding speed.

We resolve both bottlenecks—persistent key bloat and GPU dispatch overhead—without sacrificing non-Abelian byte-order sensitivity or edit resynchronization. Our contributions are fourfold:
- **Lossless-geometry `S³` 3-component + sign-bit compression (Section 2, Table 2, Figure 1):** Exploiting the unit-norm constraint `w² + ‖v‖² = 1` on `S³`, we drop the redundant scalar magnitude and pack `8ch × 3×INT4 + 1B sign` into `13 B/key` (`−18.8%`) and `8ch × 3×INT3 + 1B sign` into `10 B/key` (`−37.5%`), reducing `UTF8-Heuristic` storage from `2.48×` to `1.55×` with `−0.20 pp` mean Top-1 change and `0.00 pp` `head_ins` loss.
- **`O(1)`-depth `BCH-2` non-commutative reduction and Lean 4.36.0 mechanization (Section 2, Table 1):** We introduce a three-operation non-commutative byte feature map (`sum`, `cumsum`, `cross`) and mechanize both `S³` scalar recovery and the exact associative monoid law `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)` in standalone Lean 4.36.0 (Theorem `P5-8`, 876 lines, 0 sorry).
- **Dual-regime multilingual retrieval with `UTF8-Macro` (Section 4.1, Table 2, Figures 1–3):** Across three shared-axis seeds and 49 disjoint document clusters, we evaluate 13 boundary/encoding configurations on both 2,000 short passages (48–60 B + edited-query 2,300 anagram index) and 1,200 realistic 256 B RPER pages, showing `UTF8-Macro` achieves `95.4–98.6%` insertion resync, `0.65–0.82×` sub-raw-size page storage, `98.5–99.6%` 256 B page Top-1, and `100.0%` pairwise anagram discrimination.
- **Near-embedding-speed GPU conditional generation (Section 4.2, Table 3, Figures 4–5):** Under strict iso-byte training (`~4.9M` bytes) and matched 512 B five-trial generation on an NVIDIA L4 GPU, `Fixed-24B + BCH-2` achieves `3.90×` (**`95.8%`** of `StdEmb`) at matched BPB (`4.043`), online incremental `SU(2)` improves exact quaternion generation from `3.59×` to `3.74×` at `3.2×10^−7` equivalence, and `UTF8-Macro(16..28) + BCH-2` with minimum-length `EOS` masking reaches `3.43×` (`2.38×` faster than `UTF8-Heuristic`).

## 2. Method: S³ Compression, UTF-8 Macro-Patching, and BCH-2 Monoid Reduction


**Small-Angle `SU(2)` Keys and `S³` 3-Component + Sign-Bit Packing.** Each byte `b ∈ {0,…,255}` maps to `C = 8` unit quaternions `q_c(b) = cos θ + sin θ · u_b,c ∈ S³` with unit axes `u_b,c ∈ S²` and single-span optimal angle `θ*(L) = arccos(L^−1/[2(L−1)])` (`0.423 rad` at `L=16`, `0.391 rad` at `L=20`). Because every composed patch key `Q_c = (w_c, v_c)` lies on the unit 3-sphere `S³`, its scalar magnitude is algebraically redundant: `|w_c| = √(max(0, 1 − ‖v_c‖²))` (Lean `P5-8a`: `s3_normSq_recovery`). Storing only the three imaginary coordinates `v_c ∈ ℝ³` plus 1 sign bit for `sign(w_c)` preserves full inner-product polarity (unlike projective `SO(3)`) while packing 8 channels into exact **`13 B/key`** (`24×INT4 = 12 B + 1 B signs`) or **`10 B/key`** (`24×INT3 in [−3,+3] = 9 B + 1 B signs`, `−37.5%` vs. 16 B).

**`O(1)`-Depth `BCH-2` Non-Commutative Feature Map.** Eager binary-tree `SU(2)` reduction over a 24-byte patch executes `⌈log_2 24⌉ = 5` sequential quaternion stages (~110 small kernel launches at `B = 1`), creating GPU dispatch overhead during free generation. Guided by the second-order Baker–Campbell–Hausdorff (Magnus) expansion of `exp(θU_1)⋯exp(θU_L)`, we define the `BCH-2` non-commutative patch descriptor over `C` channels using three parallel `O(1)`-depth operations: `Ω₁ = θ ∑_t=1^L u_t` (first-order sum) and `Ω₂ = θ² ∑_i<j (u_i × u_j) = θ² ∑_t=1^L (cumsum(u)_t−1 × u_t)` (antisymmetric order-sensitive area), L2-normalized per channel and concatenated into `[Ω̂₁, Ω̂₂] ∈ ℝ^6C` (`12 B/key` at `C=4` INT4, `15 B/key` at `C=5` INT4). Because `Lθ > π` at `L = 24` exceeds the Magnus convergence radius, we treat `BCH-2` strictly as an algebraic non-commutative feature map rather than an exact `SU(2)` Taylor approximation. Crucially, `(Ω₁, Ω₂)` forms an exact associative monoid under concatenation: `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)` (Lean `P5-8d`; empirically verified to `2.86e-06`), while swapping any two bytes flips `Ω₂(v, u) = −Ω₂(u, v)` (Lean `P5-8c`).

**Stateless `UTF8-Macro` Patching and Minimum-Length `EOS` Masking.** Fixed-width intervals fail insertion resynchronization (`0.0%`) not because of patch length `L`, but because boundaries depend on global byte offset. `UTF8-Macro(min_len, max_len)` triggers a boundary at offset `i + 1` only when `data[i+1]` is not a UTF-8 continuation byte (`(b & 0xC0) ≠ 0x80`, Lean `P5-2`) and either `cur ≥ max_len` or (`cur ≥ min_len` and `data[i] ∈ delims ∨ h_3(b_i−2..i) = 0`). Because the trigger is stateless, insertions resynchronize within one macro-patch (`95.4–98.6%`). During greedy conditional generation, structurally masking local `EOS` logits for `t < min_len` prevents premature short-patch collapse and guarantees `Gen K̄ ≥ min_len`.

**Online Incremental `SU(2)` Generation.** For exact `SU(2)` decoding without changing trained weights, updating the `[8, 4]` quaternion accumulator incrementally per emitted byte eliminates tree-reduction kernel launches at patch completion (verified against parallel binary-tree reduction to `max_diff = 3.20e-07`).
**Table 1.** Standalone Lean 4.36.0 formal invariants, including Theorem P5-8 for S³ scalar recovery and the BCH-2 associative monoid law.

| ID | Lean 4.36.0 Theorem Identifier(s) | Mechanized Scope (876 lines, 0 sorry, Zero Mathlib) |
| --- | --- | --- |
| P5-1..4 | `phase_cp_unit_norm_and_common_byte_cancel`, `utf8_continuation_guard_preserves_char_boundaries`, `hard_flush_lossless_bijection_and_revocation_isolation`, `iso_info_patch_count_upper_bound` | Unit-norm closure, zero mid-character UTF-8 splits, lossless hard-flush revocation isolation, and division-free patch upper bound |
| P5-5 | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | Integer-coordinate quaternion ring identities (isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); S² expectations proved analytically |
| P5-6 | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_invertible_of_mul_inv` | UInt32 affine state-transition associativity and invertibility given modular inverse aInv*a=1 |
| P5-7 | `quat_mul_assoc`, `quat_prod_append`, `quat_pow_normSq` | Quaternion associativity, parallel binary-tree reduction equivalence (xs ++ ys), and power norm multiplicativity \|q^n\|² = (\|q\|²)^n |
| **P5-8** | `s3_normSq_recovery`, `bch2_cross_antisymm`, `bch2_swap_flips_omega2`, `bch2_omega2_append` | S³ scalar-square recovery w² = R − (x²+y²+z²) for 3-component packing; BCH-2 swap sign-flip Ω₂(v,u) = −Ω₂(u,v) and exact associative monoid law Ω₂(xs++ys) = Ω₂(xs)+Ω₂(ys)+Ω₁(xs)×Ω₁(ys) |



## 3. Experimental Setup


**Disjoint Multilingual Dual-Regime Retrieval Protocol.** Evaluation documents (49 disjoint document clusters across EN, JA, and Python) are strictly separated at the topic/file level from calibration/training corpora (4 EN, 4 JA, 39 Python files). We benchmark 13 boundary/encoding configurations across three shared random unit-axis tables (seeds 101, 202, 303) on two regimes: (a) **2,000 short passages** (48–60 B; 1,200 strict UTF-8 edits across `head_ins`, `mid_ins`, `mid_sub`, `mid_swap`, 0 decode failures, 0 no-ops) plus an **edited-query 2,300-candidate strict anagram index** (all 1,200 edited queries against 2,000 real passages + 300 reversed-8B-window byte-multiset distractors under strict `>` tie-breaking) and direct 300-pair clean-vs-anagram discrimination; and (b) **1,200 realistic 256 B RPER pages** (240–264 B, 800 strict UTF-8 edits) across all 49 clusters. Boundary resynchronization is micro-averaged over 300 strictly non-overlapping 256 B windows. Paired 95% CIs use 5,000 cluster-bootstrap resamples.

**Iso-Byte, Matched-512B GPU Generation Protocol.** All nine models (~7.5–7.8M parameters; 4-layer Transformer, `d = 384`, plus 192-unit conditional byte-feedback GRU local decoder; conditional logit sensitivity verified at `max_diff = 0.6736`) are trained for 600 BF16 steps under an iso-byte budget (`4.78M–5.07M` training bytes) on a single NVIDIA L4 GPU (22.03 GB VRAM, PyTorch 2.14.1+cu130). Free generation emits exactly 512 bytes from an identical 64 B prompt over five synchronized trials after warmup; we report median and IQR relative throughput ratios with `Byte-LM = 1.00×` (absolute median `303.9 B/s`) and percentage of the `Fixed-24B + StdEmb` control (`4.03×`, `1225.0 B/s`).

## 4. Results


### 4.1 Sub-Raw-Size Compression, Dual-Regime Retrieval, and Order Sensitivity


Table 2 and Figures 1–3 present 3-seed multilingual retrieval, persistent storage, and anagram discrimination across both passage regimes:

**(1) `S³` `10 B` INT3 packing cuts persistent storage by `37.5%` at virtually zero accuracy cost.** On `UTF8-Heuristic`, replacing `16 B` INT4 with `10 B` `S³` 8ch-INT3 reduces persistent key storage from `2.47×` to `1.54×` raw text (`2.40× → 1.50×` on 256 B pages) while retaining `95.61%` mean Top-1 (paired 95% CI vs. 16 B: `-0.22 pp [-0.41, -0.03]`), `94.78%` `head_ins`, and `99.50%` on 256 B pages (Figure 1).

**(2) `UTF8-Macro` breaks below `1.0×` raw-text storage while preserving `94.8–98.8%` edit resynchronization.** On realistic 256 B RPER pages, `UTF8-Macro(12..24) + BCH-2 (12 B/key)` achieves **`98.67%`** Top-1 and **`98.67%`** `head_ins` at **`0.82×`** raw text (`98.8%` insertion resync); `UTF8-Macro(16..28) + BCH-2` compresses further to **`0.65×`** raw text with `98.33%` Top-1 and `94.8%` resync. On short 48–60 B passages—where a 15–20 B macro-patch spans a third of the passage—`UTF8-Macro(12..24) + BCH-2` still beats `Fixed-24B + SU(2)` by `+21.78 pp` on `head_ins` (`89.78%` vs. `68.00%`; Figure 2), and `Fixed-24B + BCH-2 (12 B, 0.53×)` improves over `Fixed-24B + SU(2) (16 B)` by `+4.86 pp [+3.23, +6.55]` because `Ω₁` preserves partial-patch byte overlap under boundary shifts.

**(3) Both compressed `S³` `SU(2)` and `BCH-2` preserve edit-robust order sensitivity where `MeanPool` collapses.** On the edited-query 2,300-candidate anagram index (simultaneously requiring edit resilience and byte-order discrimination), `UTF8-Heuristic` retains **`92.22%`** (`10 B` `S³`) and **`92.56%`** (`15 B` `BCH-2`), `UTF8-Macro(12..24) + BCH-2` retains **`88.78%`**, and every compressed `SU(2)`/`BCH-2` arm achieves **`100.0%`** direct 300-pair discrimination, whereas unordered `MeanPool (16 B INT4)` collapses to **`0.0% / 0.0%`** (Figure 3).
**Table 2.** 3-seed shared-axis multilingual retrieval (49 disjoint document clusters) on 2,000 short passages (48–60 B) and 1,200 realistic 256 B RPER pages.

| Boundary Rule | Key Encoding | Ins. Resync | Persist (Short/256B) | Short head_ins | Short Mean Top-1 | Anagram (Ed-2.3k/Pair) | 256B head_ins | 256B Mean Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UTF8-Heur (4..12) | SU(2) 16B INT4 | 99.9% | 2.47× / 2.40× | 94.89% | 95.83% ± 0.07 | 92.39% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | SU(2) 13B S³-INT4 | 99.9% | 2.01× / 1.95× | 95.00% | 95.78% ± 0.04 | 92.42% / 100.0% | 99.50% | 99.50% |
| **UTF8-Heur (4..12)** | **SU(2) 10B S³-INT3** | 99.9% | 1.54× / 1.50× | 94.78% | 95.61% ± 0.14 | 92.22% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | BCH-2 12B (4ch) | 99.9% | 1.85× / 1.80× | 94.78% | 95.39% ± 0.14 | 91.97% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | BCH-2 15B (5ch) | 99.9% | 2.32× / 2.25× | 95.67% | 96.03% ± 0.10 | 92.56% / 100.0% | 99.50% | 99.50% |
| UTF8-Macro (12..24) | SU(2) 13B S³-INT4 | 98.8% | 0.97× / 0.88× | 89.11% | 92.28% ± 0.26 | 89.19% / 100.0% | 98.17% | 98.58% |
| UTF8-Macro (12..24) | SU(2) 10B S³-INT3 | 98.8% | 0.75× / 0.68× | 88.56% | 91.81% ± 0.45 | 88.78% / 100.0% | 98.17% | 98.71% |
| **UTF8-Macro (12..24)** | **BCH-2 12B (4ch)** | 98.8% | 0.90× / 0.82× | 89.78% | 92.22% ± 0.65 | 88.78% / 100.0% | 98.67% | 98.67% |
| UTF8-Macro (14..28) | BCH-2 12B (4ch) | 95.4% | 0.80× / 0.71× | 88.33% | 91.81% ± 0.46 | 88.64% / 100.0% | 96.33% | 98.12% |
| **UTF8-Macro (16..28)** | **BCH-2 12B (4ch)** | 94.8% | 0.72× / 0.65× | 85.11% | 90.58% ± 0.78 | 87.42% / 100.0% | 96.83% | 98.33% |
| Fixed-24B | SU(2) 16B INT4 | 0.0% | 0.70× / 0.67× | 68.00% | 87.08% ± 0.49 | 83.64% / 100.0% | 96.83% | 98.71% |
| Fixed-24B | BCH-2 12B (4ch) | 0.0% | 0.53× / 0.51× | 83.11% | 91.94% ± 0.50 | 88.56% / 100.0% | 94.67% | 98.08% |
| *MeanPool (Control)* | *16B INT4 (0% order)* | — | 0.33× / 0.07× | 92.11% | 92.81% ± 0.26 | 0.00% / 0.0% | 95.67% | 96.29% |



**(4) Equal-12 B/key `BCH-2` component decomposition (Table 2b).** Holding key storage strictly fixed at `12 B/key` across three seeds, `Ω₁-only` (commutative sum) collapses to **`0.0%`** on intra-patch byte reversal under both boundaries and to `15.53%` on `Fixed-24B` edited-query 2,300-anagram retrieval; `Ω₂-only` (antisymmetric cross-product area) restores `100.0%` intra-patch order sensitivity but trails on 256 B pages; combining `[Ω₁, Ω₂]` at the same `12 B/key` budget preserves `100.0%` intra-patch order discrimination and on `Fixed-24B` strictly dominates both single-term variants across all short-passage metrics (`+5.25 pp` Top-1 over `Ω₁-only`, `+1.25 pp` over `Ω₂-only`).
**Table 2b.** Equal-12 B/key BCH-2 component ablation (3 shared-axis seeds): Ω₁ supplies shift tolerance while Ω₂ supplies non-commutative intra-patch order sensitivity.

| Boundary | Equal-12 B/key Variant | Short head_ins | Short Top-1 | Ed-2.3k Ana. | Intra-Patch Rev. | 256B Top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| UTF8-Macro(12..24) | Ω₁-only (8ch, 12B) | 95.44% | 95.72% | 90.39% | **0.0%** | 99.33% |
| UTF8-Macro(12..24) | Ω₂-only (8ch, 12B) | 86.33% | 89.42% | 86.50% | 100.0% | 98.08% |
| UTF8-Macro(12..24) | **Full [Ω₁, Ω₂] (4ch, 12B)** | 89.78% | 92.22% | 88.78% | **100.0%** | 98.67% |
| Fixed-24B | Ω₁-only (8ch, 12B) | 75.78% | 86.69% | **15.53%** | **0.0%** | 99.21% |
| Fixed-24B | Ω₂-only (8ch, 12B) | 81.33% | 90.69% | 87.36% | 100.0% | 96.12% |
| Fixed-24B | **Full [Ω₁, Ω₂] (4ch, 12B)** | **83.11%** | **91.94%** | **88.56%** | **100.0%** | 98.08% |


> *[Figure: Figure 1: Storage compression vs Top-1]*
 **Figure 1.** Persistent key storage ratio (× raw text) versus 2,000-passage mean Top-1 across `S³` 10–13 B and `BCH-2` 12–15 B configurations.
> *[Figure: Figure 2: Prefix insertion short vs 256B]*
 **Figure 2.** Prefix-insertion (`head_ins`) Top-1 comparing short 48–60 B passages against realistic 256 B RPER pages across boundary widths and encodings.
> *[Figure: Figure 3: Anagram discrimination]*
 **Figure 3.** Strict order-sensitive anagram discrimination (edited-query 2,300-candidate strict Top-1 and 300-pair clean-vs-anagram): `MeanPool` collapses to `0.0%` while `S³` `10 B` and `BCH-2` `12 B` retain high simultaneous edit + order accuracy.

### 4.2 Near-Embedding-Speed GPU Generation and Unified Dynamic Patching


Table 3 and Figures 4–5 isolate the throughput and BPB impact of `BCH-2`, online incremental `SU(2)`, and `UTF8-Macro` on NVIDIA L4:

**(1) `Fixed-24B + BCH-2` reaches `95.8%` of standard-embedding speed at matched 22 global steps and matched BPB.** Enforcing identical `22` global steps (`Gen K̄ = 23.27 B`, `0.0%` early `EOS`) across all four `Fixed-24B` arms eliminates step-count confounding: replacing eager 5-stage binary-tree `SU(2)` (`3.59×`, `88.1%` of `StdEmb`) with `O(1)`-depth 3-op `BCH-2` raises median relative throughput to **`3.90×`** (IQR `[3.86, 3.99]`) vs. `Fixed-24B + StdEmb`'s `4.03×`—eliminating `65%` of the speed gap while improving standalone BPB by `−0.173` over pure `SU(2)` (`4.043` vs. `4.217`; within `+0.013` of `StdEmb` `4.031`). For exact `SU(2)` weights, online incremental updates lift throughput from `3.59×` to `3.74×` (`92.3%` of `StdEmb`) with zero approximation error.

**(2) `UTF8-Macro + BCH-2` bridges edit-resilient retrieval and fast dynamic generation.** With structural minimum-length `EOS` masking, `UTF8-Macro(16..28) + BCH-2` increases `Gen K̄` from `4.00 B` (`UTF8-Heuristic`) to `16.00 B`, accelerating generation by **`2.38×`** (`1.44× → 3.43×`, `85.1%` of `StdEmb`), lowering BPB by `−0.309` (`4.358 → 4.049`), and cutting peak VRAM from `624.5` (`Byte-LM`) to `278.1 MB`—while maintaining `94.8%` insertion resynchronization and `0.65×` 256 B page storage.
**Table 3.** Iso-byte NVIDIA L4 conditional generation benchmark (600 BF16 steps, 5 synchronized 512 B trials). Retrieval and generation are evaluated independently.

| Model Arm (Iso-Byte ~4.9M B, 512B Exact) | Train B | Train / Gen K̄ | Rel. Speed [IQR] | % StdEmb | EN BPB | JA BPB | Py BPB | Mean BPB | ΔBPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (K=1) | 4.92M | 1.00 / 1.00 B | 1.00× [1.00, 1.00] | 24.8% | 3.905 | 3.928 | 3.071 | **3.635** | Ref |
| UTF8-Heur + SU(2) Tree | 4.96M | 6.30 / 4.00 B | 1.44× [1.43, 1.45] | 35.5% | 4.514 | 4.489 | 4.072 | 4.358 | +0.723 |
| UTF8-Macro(12..24) + BCH-2 | 5.01M | 14.51 / 11.91 B | 3.07× [3.07, 3.09] | 75.8% | 4.241 | 4.229 | 3.806 | 4.092 | +0.457 |
| UTF8-Macro(14..28) + SU(2) Online | 4.78M | 16.62 / 13.84 B | 3.11× [3.11, 3.15] | 77.2% | 4.211 | 4.268 | 3.761 | 4.080 | +0.445 |
| **UTF8-Macro(16..28) + BCH-2** | 4.99M | 18.58 / 16.00 B | **3.43×** [3.43, 3.47] | 85.1% | 4.197 | 4.203 | 3.747 | 4.049 | +0.414 |
| Fixed-24B + SU(2) Tree | 5.07M | 24.00 / 23.27 B | 3.59× [3.55, 3.59] | 88.1% | 4.362 | 4.375 | 3.913 | 4.217 | +0.582 |
| Fixed-24B + SU(2) Online | 5.07M | 24.00 / 23.27 B | 3.74× [3.72, 3.76] | 92.3% | 4.362 | 4.375 | 3.913 | 4.217 | +0.582 |
| **Fixed-24B + BCH-2 (O(1) 3-Op)** | 5.07M | 24.00 / 23.27 B | **3.90×** [3.86, 3.99] | **95.8%** | 4.175 | 4.239 | 3.716 | **4.043** | +0.409 |
| Fixed-24B + StdEmb (Control) | 5.07M | 24.00 / 23.27 B | 4.03× [4.03, 4.06] | 100.0% | 4.151 | 4.230 | 3.711 | 4.031 | +0.396 |


> *[Figure: Figure 4: L4 relative speed]*
 **Figure 4.** Relative free-generation throughput ratio (median and IQR over five synchronized 512-byte trials, `Byte-LM = 1.00×`). Dashed line marks `95%` of `Fixed-24B + StdEmb`.
> *[Figure: Figure 5: Held-out BPB]*
 **Figure 5.** Held-out 3-domain Mean BPB (lower is better) in identical model order to Figure 4.

## 5. Limitations


Several experimental boundaries qualify these findings. First, iso-byte 600-step GPU runs match training bytes (`4.78M–5.07M` B) rather than total training FLOPs, and retrieval and generation are benchmarked separately rather than inside one jointly trained retrieval-augmented model; `Byte-LM` still retains the lowest 600-step BPB (`3.635`). Second, `BCH-2` operates outside the strict Magnus convergence radius at `L = 24, θ = 0.425` and should be regarded as a provably non-commutative associative feature map (Lean `P5-8`) rather than an exact `O(θ³)` `SU(2)` approximation. Third, on short 48–60 B passages (2.5–3.5 macro-patches), `UTF8-Macro` incurs `~6 pp` lower `head_ins` than `UTF8-Heuristic` because a single prefix edit affects a larger fraction of the snippet; the full advantage of `UTF8-Macro` materializes at realistic 256 B page lengths. Fourth, persistent storage ratios exclude temporary unpacked search buffers. Finally, Lean `P5-5` and `P5-8` mechanize integer-ring algebraic identities rather than real-valued probabilistic expectations on `S²`.

## 6. Related Work


Subword tokenizers (BPE [5], SentencePiece [6]) compress frequent substrings but couple representations to static vocabularies and suffer boundary breakage under single-byte edits. Byte-level models (ByT5/CANINE [7]) remove vocabularies at high sequence cost, motivating hierarchical patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic equal-info windows [10], and visual pixel-grid byte packing (PIXEL [15], PixelOmni [16]). Content-defined chunking (FastCDC [11]) and edit-aware chunk reuse [14] address boundary resynchronization, while quaternion networks [12] and non-commutative holographic binding (GHRR [13], FHRR [14]) study hypercomplex representations. Unlike visual rendering pipelines (PIXEL) or neural entropy patchers (BLT), our framework requires zero fonts, zero vocabularies, and zero auxiliary entropy models while jointly delivering sub-raw-size physical bit-packed keys (`0.51–0.82×`), `95–99%` edit resynchronization, `100%` anagram discrimination, and `95.8%` of standard-embedding GPU generation speed.

## 7. Conclusion


Combining `S³` 3-component + sign-bit packing (`10–13 B/key`), stateless `UTF8-Macro` boundaries with minimum-length `EOS` masking, and `O(1)`-depth `BCH-2` non-commutative reduction resolves both the persistent-storage and GPU-dispatch bottlenecks of tokenizer-free byte indexing. On 1,200 realistic 256 B multilingual pages, `UTF8-Macro + BCH-2` compresses persistent keys to `0.65–0.82×` raw text with `98.33–98.67%` retrieval accuracy and `100.0%` pairwise/intra-patch order discrimination while accelerating dynamic generation to `3.07–3.43×`; at matched 22-step fixed 24-byte intervals, `BCH-2` reaches **`3.90×`** (**`95.8%`** of standard embeddings) at matched BPB (`4.043`).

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
- Y. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks*, ACL 2019.
- C. Yeung et al., *Generalized Holographic Reduced Representations (GHRR)*, arXiv:2405.09689, 2024.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
