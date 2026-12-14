---
title: "Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding"
topic: "phase-cp-ecpbc"
version: "v0.5"
lang: "en"
pdf: "Phase_CP_ECPBC_v0_5_en.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, theta-star, packed-int4, gpu-free-gen, edit-resync, lean4]
---

Phase-CP & E-CPBC (v0.5)
# Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding
 Altena-Works Research
Preprint v0.5 · Optimal Angle θ*(L), 2,000-Candidate Packed INT4 Pareto, Boundary Attribution & NVIDIA L4 Free-Generation

Preprint v0.5 (Archive Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (P5-1..P5-6, 690 lines, 0 sorry, Zero Mathlib)

## Abstract

When persistent external KV memory operates directly on raw UTF-8 byte streams, local edits shift fixed-width boundaries and threaten downstream retrieval. In **v0.5**, we resolve every major methodological gap identified in v0.4 and directly test the central architectural hypothesis: *if calibrated small-angle SU(2) unit-quaternion keys survive boundary shifts, how far can we widen the global backbone interval K?* First, we derive and verify the length-optimal rotation angle `θ*(L) = arccos(L^−1/[2(L−1)])` (`0.613 / 0.423 / 0.285 rad` for `L=5/16/48`): calibrating `θ=0.425 rad` improves 2,000-candidate real multilingual retrieval over v0.4's `0.500 rad` by **+1.92 to +5.33 pp** overall (**+5.00 to +10.34 pp** on `head_ins`). Second, we strictly separate **UTF8-Heuristic** (v0.4's delimiter+hash rule, renamed) from genuine **Learned-Causal-ECPBC** (causal byte-trigram self-information trained on disjoint documents), **CDC**, and **Fixed-5/8/12/16/24B** on a document-disjoint, **40-document-balanced 2,000-passage EN/JA/Python index** with hard near-duplicate distractors, UTF-8-valid edits, pure distinct-byte swaps, and **true patch-level bit-packed `[N_patches, 16] uint8` nibble INT4 keys (exact 16 B/key)**. Crucially, `Fixed-5B` (**96.17%**, `0.0%` insertion resync) and `UTF8-Heuristic` (**96.00%**, 256B-window insertion resync `99.20%`; 40-doc cluster 95% CI `−0.17 pp [−1.06, +0.70]`—statistically tied overall, with `UTF8-Heuristic` leading `head_ins` `96.00% vs. 93.33%` at `2.49× vs. 3.32×` key storage) both outperform `Learned-Causal-ECPBC` (**92.00%**, `87.82%` insertion resync; `−4.17 pp [−5.99, −2.67]`)—proving that v0.4's `99.57%` belonged to UTF-8-guarded heuristic chunking, not causal entropy accumulation. Third, widening `Fixed-K` from 5B to 24B cuts packed-INT4 key storage from **3.32× to 0.70×** raw text (total incl. raw+IDs `5.15× → 1.88×`) while trading off 2k-index Top-1 (`96.17% → 80.33%`). Fourth, on an **NVIDIA L4 GPU** (BF16, ~6.3–6.6M params), we train and benchmark a **true conditional byte-feedback GRU local decoder** (unit-tested: `max_logit_diff = 0.6736`): widening `K` from 1B to 24B raises real end-to-end free-generation speed **3.10×** (`256.1 → 794.1 B/s`) and improves patch-LM BPB (`4.394 → 3.991`), while honestly trailing Byte-LM BPB (`3.684`) and remaining below the 5,000 B/s fused-kernel target in eager PyTorch.

## 1. Related Work & v0.5 Central Hypothesis


Prior work spans subword tokenizers (BPE [5], SentencePiece [6]), byte-level LMs (ByT5/CANINE [7]), dynamic patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic iso-information windows [10], content-defined chunking (FastCDC [11]), quaternion neural representations for NLP [12], generalized holographic reduced representations (GHRR [13]), quantized phase binding and edit-aware chunk reuse [14], and pixel/RGB byte packing (PIXEL [15], PixelOmni [16]). Our v0.5 central hypothesis asks: *given that calibrated small-angle SU(2) keys preserve similarity even across shifted boundaries, what is the exact Pareto trade-off between global interval K (5B..24B), packed-INT4 memory ratio, 2,000-candidate multilingual retrieval, and real GPU free-generation speed/BPB?*

## 2. Exact SU(2) Geometry, Optimal Angle θ*(L) & Lean 4.36.0 Scope


Mapping each byte `b` to `q(b) = cos θ + sin θ · u_b ∈ SU(2)` yields exact 1-byte substitution expectation `cos²θ` and adjacent-swap expectation `1 − (4/3)sin⁴θ` (verified to 4 decimals in v0.4). Under an idealized independent-axis negative model where unrelated length-`L` spans have expected inner product `cos^2Lθ`, maximizing the separation margin `x − x^L` (`x = cos²θ`) yields the closed-form optimal angle **`θ*(L) = arccos(L^−1/[2(L−1)])`** (`0.613 / 0.423 / 0.285 rad` for `L=5/16/48`; Table 1). Because changing `θ` per length would break prefix invariance under insertion, we also evaluate a **Fixed Multi-Angle Bank** (8 channels spanning `[0.285..0.613]`). In Table 2, we strictly bound what our standalone Lean 4.36.0 proofs cover: **P5-5** proves ring-level algebraic identities over integer-coordinate quaternions (which extend algebraically to `ℝ`, whereas isotropic `S²` expectations are proved analytically and verified empirically, not mechanized in Lean); **P5-6** proves `UInt32` affine state-transition invertibility given a modular inverse `aInv·a=1` (without implying collision-free fixed-width hashing).
**Table 1 (Angle Calibration).** Verification of θ*(L) = arccos(L^−1/[2(L−1)]) on 2,500 pairs × 8ch. At L=48, θ*(48)=0.285 rad increases margin by +0.130 over 0.500 rad.

| Span Length L | Analytic θ*(L) | Margin at θ*(L) (TPR@1%FPR) | Margin at θ=0.500 (v0.4) | Fixed Multi-Angle Bank |
| --- | --- | --- | --- | --- |
| L = 5 | 0.6133 rad | **+0.52836** (99.1%) | +0.49280 (100.0%) | +0.43619 (99.8%) |
| L = 16 | 0.4233 rad | **+0.77613** (100.0%) | +0.75055 (100.0%) | +0.72653 (100.0%) |
| L = 48 | 0.2850 rad | **+0.89619** (100.0%) | +0.76618 (100.0%) | +0.78720 (100.0%) |


**Table 2.** Standalone Lean 4.36.0 theorems with exact mathematical scope boundaries.

| # | Lean 4.36.0 Theorem (Phase_CP_ECPBC_Proofs.lean) | Verified Scope (690 lines, 0 sorry, Zero Mathlib) |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | Brahmagupta-Fibonacci ring closure: unit norm = 1 for arbitrary length K & common-byte cancellation |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | Exact lossless flatten bijection & session hard-flush preventing cross-session revocation leakage |
| P5-4 | `iso_info_patch_count_upper_bound` | Division-free bound M_ent * B <= H_tot linking entropy reduction to compression gain |
| **P5-5** | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | Integer-coordinate quaternion ring identities (left/right isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); algebraic form extends to R (S² expectations proved analytically, not in Lean) |
| **P5-6** | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | UInt32 affine state-transition associativity, identity, and invertibility given modular inverse aInv*a=1 (does not imply collision-free fixed-width hashing) |



## 3. Empirical Results: 2,000-Candidate Packed-INT4 Retrieval & NVIDIA L4 Stage C

> *[Figure: Figure 1: v0.5 Angle Calibration, 2k-Index Packed INT4 Pareto & L4 GPU Stage C]*
 **Figure 1.** (01) Analytic `θ*(L)` margin gains and `θ=0.425` vs. `0.500 rad` packed-INT4 `head_ins` lift (`+5.0` to `+10.3 pp`); (02) Exact Pareto frontier of true bit-packed `16 B/key` INT4 storage ratio vs. 2,000-candidate real EN/JA/Python Top-1; (03) Real NVIDIA L4 GPU end-to-end free-generation throughput (`256.1 → 794.1 B/s`, `3.10×`) and held-out 3-domain BPB across intervals `K=1..24B`.

### 3.1 Disjoint 2,000-Candidate Multilingual Retrieval & True Bit-Packed INT4 (16 B/key)


We strictly split source documents into disjoint calibration (4 EN, 4 JA, 39 Py files) and evaluation corpora (6 EN, 6 JA, 29 Py files), extracting **2,000 UTF-8-clean passages** via balanced per-document quotas covering **40 distinct evaluation documents** (stride 28B within each document to include hard overlapping near-duplicate distractors; 96,351 raw bytes) and evaluating 1,200 paired UTF-8-valid queries across **all 4 edit types** (`head_ins`, `mid_ins`, `mid_sub`, pure distinct-byte `mid_swap`; Table 3; micro-averaged boundary resync measured on 300 disjoint 256B continuous windows so all Fixed-K arms verify exact `0.0%` insertion resync). Every individual patch key across all 2,000 passages is bit-packed directly into a physical `[N_patches, 16] uint8` nibble buffer (`N_patches ∈ [4230, 20000]`, verified `nbytes == 16 × N_patches` + 4B passage ID + single 4B global scale), unpacked on query, and aggregated per passage—guaranteeing 100% physical identity between Table 3's storage ratios and retrieval accuracy. Three key findings emerge: (1) **Boundary attribution corrected**: `Fixed-5B` (**96.17%**, `0.00 pp` INT4 loss) and `UTF8-Heuristic` (**96.00%**, `99.20%` insertion resync, `−0.08 pp` INT4 loss, leading `head_ins` at `96.00% vs. 93.33%` with `25%` fewer keys) are statistically tied overall (`−0.17 pp [−1.06, +0.70]`), whereas genuine `Learned-Causal-ECPBC` trails at **92.00%** (`87.82%` insertion resync; 40-doc cluster 95% CI `−4.17 pp [−5.99, −2.67]` vs. Fixed-5B) because reset-on-cut entropy accumulation amplifies local drift; (2) **Calibrated `θ=0.425` beats `0.500 rad` everywhere**: on Fixed-5B `96.17% vs. 94.25%` (`head_ins +7.00 pp`), on Fixed-24B `80.33% vs. 77.92%` (`head_ins +5.00 pp`), and on Causal-ECPBC `92.00% vs. 86.67%` (`head_ins +10.34 pp`); (3) **Storage vs. retrieval Pareto**: widening Fixed-K from 5B to 24B cuts INT4 key storage from `3.32×` down to **`0.70×` raw text** (total incl. raw+IDs `5.15× → 1.88×`), at a `−15.83 pp [−19.08, −13.15]` retrieval trade-off.
**Table 3 (Stage B v0.5).** Strictly separated boundary arms on 2,000 balanced EN/JA/Py passages across 40 disjoint evaluation documents using physical patch-level [N_patches, 16] uint8 INT4 keys. Document-cluster paired 95% CI (5,000 resamples, n_clusters=40) vs Fixed-5B: UTF8-Heur −0.17pp [−1.06, +0.70] (statistically tied), Causal-ECPBC −4.17pp [−5.99, −2.67], Fixed-16B −11.42pp [−13.71, −9.15], Fixed-24B −15.83pp [−19.08, −13.15].

| Boundary Arm (2,000-Idx, Packed 16B INT4, θ=0.425) | Mean K̄ | Resync (Ins / EqLen) | INT4 Key (Total) / Raw | head_ins | mid_ins | mid_sub | mid_swap | Mean Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B | 4.82 B | 0.0% / 100.0% | 3.32× (5.15×) | 93.33% | 97.00% | 97.00% | 97.33% | 96.17% |
| Fixed-8B | 7.88 B | 0.0% / 100.0% | 2.03× (3.54×) | 82.33% | 93.00% | 97.00% | 97.33% | 92.42% |
| Fixed-12B | 11.71 B | 0.0% / 100.0% | 1.37× (2.71×) | 71.67% | 88.33% | 96.33% | 97.33% | 88.42% |
| Fixed-16B | 15.47 B | 0.0% / 100.0% | 1.03× (2.29×) | 66.00% | 78.67% | 97.00% | 97.33% | 84.75% |
| Fixed-24B | 22.79 B | 0.0% / 100.0% | 0.70× (1.88×) | 53.33% | 74.00% | 97.00% | 97.00% | 80.33% |
| CDC (rolling hash) | 7.80 B | 97.5% / 98.0% | 2.05× (3.56×) | 94.33% | 94.00% | 93.67% | 96.67% | 94.67% |
| **UTF8-Heuristic** | 6.44 B | 99.2% / 99.4% | 2.49× (4.11×) | 96.00% | 95.67% | 96.00% | 96.33% | **96.00%** |
| Learned-Causal-ECPBC | 5.15 B | 87.8% / 83.5% | 3.11× (4.89×) | 87.67% | 93.33% | 92.67% | 94.33% | 92.00% |



### 3.2 Real NVIDIA L4 GPU Stage C: True Conditional Local Decoder, Free-Gen & Same-Index RPER


Replacing v0.4's mock CPU loop (whose analytical model was `t_byte = (1000+12)/K̄ + 3.66 + 3 µs/B`), we implement a **true conditional autoregressive GRU local decoder** feeding each emitted byte `b_t−1` back into the next state (automated unit test PASS: changing `'a' → 'z'` shifts next-byte logits by `max_diff = 0.6736` on L4 GPU) and train 5 matched ~6.3–6.6M-param models for 600 BF16 steps on the disjoint multilingual corpus (Table 4). Widening `K` monotonically improves real GPU free-generation speed (`256.1 → 507.7 → 699.6 → 794.1 B/s`, **3.10×**) and lowers patch-LM BPB (`4.394 → 4.090 → 3.991`), though Byte-LM still leads in 600-step BPB (`3.684`) and eager PyTorch `B=1` throughput remains far below the 5,000 B/s fused-kernel target. On a **same-index 128-span RPER KV-memory test** under 1B prefix insertion, `Learned-Causal-ECPBC + SU(2) INT4` and `Fixed-24B + SU(2) INT4` both achieve `100.0%` Top-1 (normalized key cosine `0.9969` vs. `0.8097`), vs. `Fixed-5B + SU(2) INT4` at `98.44%` (`0.9832`)—explicitly distinct from the harder 2,000-passage index in Table 3.
**Table 4 (Stage C GPU).** Real end-to-end NVIDIA L4 GPU training, held-out 3-domain BPB, greedy free-generation throughput (256B for Byte-LM; ≥512B for patch arms), and peak VRAM.

| Model Arm (NVIDIA L4 BF16, 600 Steps) | Params | Mean K̄ | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | Mean BPB ↓ | Real L4 Free-Gen | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-Level LM (K=1) | 6.31M | 1.00 B | 3.960 | 3.950 | 3.142 | 3.684 | 256.1 B/s (1.00×) | 554.4 MB |
| Fixed-5B + SU(2) + Cond-GRU | 6.62M | 5.00 B | 4.527 | 4.580 | 4.077 | 4.394 | 507.7 B/s (1.98×) | 291.7 MB |
| Fixed-12B + SU(2) + Cond-GRU | 6.62M | 12.00 B | 4.207 | 4.309 | 3.753 | 4.090 | 699.6 B/s (2.73×) | 362.5 MB |
| **Fixed-24B + SU(2) + Cond-GRU** | 6.62M | 24.00 B | 4.119 | 4.255 | 3.600 | 3.991 | **794.1 B/s** (3.10×) | 484.1 MB |
| Learned-Causal-ECPBC + SU(2) + Cond-GRU | 6.62M | 5.63 B | 4.835 | 4.585 | 4.385 | 4.601 | 394.8 B/s (1.54×) | 404.5 MB |



## 4. Explicit Limitations & Conclusion
  **Explicit v0.5 Limitations:** (1) Eager PyTorch `B=1` GPU free generation peaks at `794.1 B/s` (3.10× Byte-LM), well below `5,000 B/s`; CUDA Graphs or fused local-GRU kernels are required to close the launch-overhead gap. (2) At 6.3–6.6M scale / 600 steps, patch-LMs still trail Byte-LM in raw BPB (`3.991` vs. `3.684`), and small-scale BPE still leads (v0.3 Gate E1). (3) Genuine `Learned-Causal-ECPBC` underperforms `UTF8-Heuristic` and `Fixed-5B` on 40-document 2,000-passage retrieval (`92.00%` vs. `96.00% / 96.17%`) due to causal entropy drift. (4) Lean `P5-5` verifies ring-level algebraic identities over integer coordinates, not probabilistic `S²` expectations.

**Conclusion:** Calibrating small-angle SU(2) keys via `θ*(L)`, packing every patch key into physical `[N_patches, 16] uint8` INT4 nibbles, and strictly separating heuristic vs. learned boundaries reveals a clean engineering Pareto frontier: `UTF8-Heuristic + Small-θ INT4` achieves `96.00%` Top-1 (`96.00%` `head_ins`, `99.20%` insertion resync) across 40 disjoint multilingual documents, while widening to `Fixed-24B` cuts key storage to `0.70×` raw text and delivers `3.10×` real NVIDIA L4 GPU free-generation speedup (`794.1 B/s`)—giving honest, reproducible bounds for tokenizer-free persistent-memory architectures.

## References

- Altena, *Do Language Models Dream of Negative Space? (v0.8)*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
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
