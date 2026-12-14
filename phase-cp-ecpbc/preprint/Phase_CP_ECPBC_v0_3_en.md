---
title: "Phase-CP and E-CPBC: Measuring Edit Robustness and Order- Preserving Compression in Byte-Level Language Models with Persistent Memory"
topic: "phase-cp-ecpbc"
version: "v0.3"
lang: "en"
pdf: "Phase_CP_ECPBC_v0_3_en.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, edit-resync, byte-patching, lean4]
---

# Phase-CP and E-CPBC: Measuring Edit Robustness and Order- Preserving Compression in Byte-Level Language Models with Persistent Memory

Preprint v0.3 · 2×2 Boundary×Phase Decomposition, Multi-Edit Retrieval, Counterexample & Non-Abelian

SU(2)+MeanPool

Preprint v0.3 (Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (Theorems P5-1..P5-4, 500 lines, 0 sorry, Zero Mathlib)

ABSTRACT

When a language model relies on persistent external KV memory (e.g., RPER [2, 3]), local document edits can shift fixed-width byte frames and invalidate downstream retrieval keys. We study Phase-CP + E-CPBC, combining (1) entropy-budgeted patching (E-CPBC) with a UTF-8 continuation guard and session hard-flush, (2) unit-norm phase encoding—upgraded from commutative U(1) to Hybrid Non-Abelian SU(2) Unit-Quaternion + MeanPool—and (3) a cross-boundary local byte decoder, alongside four standalone Lean 4.36.0 structural theorems (500 lines, 0 sorry). In 3-seed Gate E1 (EN/JA/Code), E- CPBC achieves 99.87% boundary re-sync and 64.44% post-edit RPER Top-1 under 1-byte prefix insertion vs. fixed-24B packing's 0.0% / 18.81% (3.43×), lowers BPB by 1.140–1.873 vs. fixed-24B, and compresses 5.14 B/concept (2.41× BPE's 2.13 B/token across 3 domains; EN 5.00 vs. 2.14 = 2.34×), while trailing BPE by +0.033 (EN), +0.514 (JA), and +0.104 (Code) BPB. Addressing key methodological questions in v0.3: (a) we explicitly prove a constant-entropy counterexample showing unconditional re-sync does not hold on repetitive streams (empirically 0.000 F1 on repetitive ASCII), framing edit robustness conditionally on natural variable-entropy text; (b) a new 2×2 factorial edit-retrieval study ( {Fixed-5B, E-CPBC} ×

{MeanPool, Hybrid SU(2)} across prefix-insert, mid-insert, mid-delete, and mid-replace) isolates boundary vs. representation effects: E-CPBC boundaries drive +34.7 to +61.3 pp post-edit Top-1 recovery over Fixed-5B under mid-document edits ( 12–

16% → 50–74% ), while Hybrid SU(2)+MeanPool adds +3.6 to +5.0 pp retrieval accuracy, 100.0% anagram discrimination (vs. 0.0% for MeanPool/U(1)), 0.0% L=2..16 collisions, and 0.0% revoked-session leakage.

## 1. Introduction & Related Work

Our central question is empirical: under a matched compute budget, can a byte-level language model continue retrieving

unmodified spans from persistent external memory after local edits, and how much of that gain comes from adaptive boundaries vs. phase representations? Prior work spans subword tokenizers (BPE [5], SentencePiece [6]), raw byte models

(ByT5/CANINE [7]), dynamic patching (SpaceByte/MEGABYTE [8], BLT [9]), arithmetic-coded iso-information segments (Equal-Info Windows [10]), content-defined chunking (FastCDC [11]), quantized phase binding (FHRR [12]), edit-aware

chunk reuse [12], and pixel/RGB byte packing (PIXEL [13], PixelOmni [14]). Unlike Equal-Info Windows (which segments arithmetic code lengths) and BLT (which thresholds next-byte predictive entropy), E-CPBC accumulates causal byte self-

information with a strict UTF-8 guard and couples patch boundaries directly to external KV-memory keys (InfLLM [13], RPER [2, 3]). Throughout, we strictly separate partition reversibility (exact byte concatenation), encoder injectivity (order

discrimination), and learned decoding exact match.

## 2. Architecture, Counterexample & Formal Invariants (Lean 4.36.0)

Counterexample to Unconditional Re-Sync & Conditional Tail Bound. Consider a constant-information ASCII stream

where every byte has self-information h > 0 and budget B = 4h with post-cut reset: boundaries occur at 4k , and inserting one byte of cost h shifts mapped original boundaries to 4k+1 while new boundaries stay at 4k —never re-syncing (confirmed in

Table 5: RepASCII F1 = 0.000 ). Conditionally, if over any window of width w after an edit the re-sync probability given prior

non-sync is at least p > 0, then Pr(T > kw) ≤ (1 − p)k and E[T] ≤ w/p (note: verifying this condition theoretically for E-CPBC remains open). Similarly, Theorem P5-4 bounds total patches as M ≤ ⌊Htot/B⌋ + F where F ≤ S counts forced end-of-session

flushes.

| E[T] ≤ w/p |  | (note: verif |
| --- | --- | --- |
| es as | M ≤ ⌊H /B⌋ + F tot |  |

Figure 1. (01) E-CPBC adaptive patching, Phase-CP encoding, and cross-boundary local decoding; (02) Edit-induced frame shift vs. external RPER key retrieval.

Figure 2. 1-byte prefix insertion on natural text: fixed 24B frames shift every downstream boundary (0.0% re-sync), whereas E-CPBC absorbs the shift and re-locks (99.87% re-sync, 0 UTF-8 splits).

Figure 3. (01) Unit-circle Phase-CP geometry (upgraded to non-commutative SU(2) quaternions in v0.2/v0.3); (02) Cross-boundary local decoder and speculative verification.

Table 1. Structural invariants verified in standalone Lean 4.36.0. Proofs cover algebraic/structural hygiene only—not unconditional re-sync or BPB convergence.

# Lean 4.36.0 Theorem (Paper5_PhaseCP_ECPBC_Proofs.lean) Verified Algebraic / Structural Scope (500 lines, 0 sorry, Zero Mathlib)

Theorem P5-1

phase_cp_unit_norm_and_common_byte_cancel Brahmagupta–Fibonacci ring closure: unit norm ≡ 1 for arbitrary length K & common-byte phase cancellation

Theorem P5-2

utf8_continuation_guard_preserves_char_boundaries Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits across all patches

Theorem P5-3

hard_flush_lossless_bijection_and_revocation_isolation Exact lossless flatten bijection & session hard-flush preventing cross- session revocation contamination

Theorem P5-4

iso_info_patch_count_upper_bound Division-free bound M_ent · B ≤ H_tot linking RSI entropy reduction directly to compression gain

## 3. Empirical Evaluation: Gate E1, 9-Experiment Ablations & v0.3 2×2 Edit Study

Figure 4. 3-seed Gate E1 results (color-unified): (01) 3-domain lossless BPB; (02) 1-byte prefix insertion re-sync & post-edit RPER Top-1; (03) Bytes per backbone step.

Table 2. Gate E1 3-seed lossless BPB and Gate E0 decode speed (+4.1% E-CPBC param gap; 3-domain mean 5.14 vs. 2.13 BPE = 2.41×; EN-only 5.00 vs. 2.14 = 2.34×).

Model Arm (Gate E1, 3 Seeds × 2,000 Steps) Params English BPB ↓

Japanese BPB ↓ Code BPB ↓ Bytes/Unit (3- Dom)

Decode Speed (E0)

Byte-Level LM 6.41M 2.709 ± 0.011 2.553 ± 0.044 3.207 ± 0.057 1.00 B/step 691 B/s (1.0×)

Lossless Byte-BPE (V=4096) 6.40M 2.551 ± 0.058 1.740 ± 0.060 3.164 ± 0.033 2.13 B/tok — (vocab-bound)

PixelOmni (Fixed 24B + 3B RGB) 6.41M 4.091 ± 0.011 4.127 ± 0.041 4.408 ± 0.012 24.0 B/chunk 8241 B/s (11.9×)

Phase-CP + E-CPBC (Proposed) 6.67M (+4.1%)

2.584 ± 0.018 2.254 ± 0.034 3.268 ± 0.005 5.14 B/concept 2917 B/s (4.22×)

Table 3. Gate E1 prefix-insertion test. Note: 0.9983 is mean cosine across all downstream spans (incl. 0.13% un-synced); synced-only spans score 1.0000.

1-Byte Prefix Insertion (Gate E1, 3 Seeds) Boundary Re-Sync Key Cosine (All/Synced) Post-Edit RPER Top-1 Assessment

PixelOmni (Fixed 24B Packing) 0.00% ± 0.00% 0.65 ± 0.01 18.81% ± 3.44% Phase collapse on 1B insert

Phase-CP + E-CPBC (Proposed) 99.87% ± 0.00% 1.0000 ± 0.0000 64.44% ± 0.11% 3.43× RPER recall, 0 UTF-8 splits

Table 4. 9-experiment ablation suite (A1–A9). Hybrid SU(2)+MeanPool achieves 100% anagram discrimination, 0.0% L=2..16 collisions, fastest E- CPBC training (38.1s), and #1 Code BPB.

Encoder Ablation (1,200 Steps, 4 Domains) A1 Perm (Cos) A5 L=2 Coll EN ↓ JA ↓ Code ↓ Math ↓ A4 ΔBPB(h=0) A7 Train

Byte-BPE Baseline (V=4096, 6.40M) N/A N/A 2.793 2.436 3.381 2.375 — 20.12s

Mean Pooling (4.85M) 0% (1.00) 8.2% 2.870 2.762 3.454 2.534 +2.02 62.92s

Abelian U(1) Phase-CP (4.83M) 0% (1.00) 8.2% 2.900 2.807 3.469 2.556 +2.00 43.09s

Pure Non-Abelian SU(2) (4.85M) 100% (0.11) 0.0% 3.089 2.893 3.598 2.696 +2.72 49.42s

Hybrid SU(2) + MeanPool (4.88M) 100% (0.48) 0.0% 2.949 2.800 3.447 2.528 +2.12 38.14s

Local 1-L Transformer (4.95M) 100% (0.997) 8.2% 2.865 2.740 3.467 2.439 +2.49 43.52s

### 3.1 v0.3 P0+P1 Controlled 2×2 Decomposition: Boundary vs. Representation Under 4 Edit Types

To strictly separate boundary contribution from representation contribution on identical natural EN/JA/Code documents with span-ID ground truth independent of patch numbering (Table 5), we evaluate {Fixed-5B, E-CPBC} × {MeanPool, Hybrid

SU(2)} across four edit types plus the repetitive ASCII counterexample and 3/12 session revocation. Finding 1 (Boundary dominates mid-document edit recovery): under mid-insert/delete/replace, Fixed-5B collapses to 12.2–16.2% regardless of encoder, whereas E-CPBC jumps to 50.1–73.5% (+34.7 to +61.3 pp; prefix-insert Boundary F1 0.758 vs. 0.331 , median 3- boundary re-sync distance 45.5 B ). Finding 2 (Hybrid SU(2) adds consistent retrieval + order gains): over E-CPBC MeanPool, Hybrid SU(2) improves every edit condition by +3.6 to +5.0 pp while lifting anagram discrimination from 0.0% to 100.0%. Finding 3 (Counterexample & Revocation): repetitive ASCII yields 0.000 F1 across all methods (confirming Section 2), and −∞ score masking enforces 0.0% revoked-session leakage.

Table 5 (v0.3 P0+P1). Exact 2×2 decomposition isolating E-CPBC boundary gains (+35–61 pp mid-edits) and Hybrid SU(2) representation gains (+3.6–5.0 pp retrieval, 100% order sensitivity).

2×2 Config (EN/JA/Code, Fixed Span IDs) Pre Top-1 1B-Ins (F1 / Med-d) Mid-Ins Mid-Del Mid-Rep RepASCII F1 Anagram Rev Leak

Fixed-24B + MeanPool (ref) 98.1% 98.1% (0.000 / ∞) 61.7% 94.4% 94.4% 0.000 0% 0.0%

Fixed-5B (strict) + MeanPool 88.0% 50.8% (0.000 / ∞) 17.6% 16.7% 32.7% 0.000 0% 0.0%

Fixed-5B (UTF-8) + MeanPool 86.3% 58.9% (0.331 / 6.0B) 16.2% 15.4% 16.2% 0.000 0% 0.0%

Fixed-5B (UTF-8) + Hybrid SU(2) 87.6% 68.6% (0.331 / 6.0B) 12.2% 13.9% 12.2% 0.000 100% 0.0%

E-CPBC + MeanPool 81.1% 71.4% (0.758 / 45.5B) 69.0% 50.1% 51.2% 0.000 0% 0.0%

E-CPBC + Hybrid SU(2) 84.6% 75.0% (0.758 / 45.5B) 73.5% 54.2% 56.2% 0.000 100% 0.0%

## 4. Limitations & Conclusion

Explicit v0.3 Limitations: (1) Wall-clock training/decoding still trails BPE (38.1s vs. 20.1s; 2.9 vs. 8.2 KB/s fixed-24B) due to sequential local GRU decoding; fused CUDA kernels and higher speculative acceptance are needed. (2) BPE remains lower in BPB across EN (+0.033), JA (+0.514), and Code (+0.104) at 4.8–6.7M scale. (3) Unconditional re-sync fails on constant-entropy/repetitive streams (Table 5, F1=0.000). (4) Scaling to 50M+ parameters and FLOP-matched training remain future work.

Conclusion: Controlled 2×2 decomposition confirms that E-CPBC adaptive boundaries drive the primary edit-robustness gain

(+35–61 pp under mid-document edits) while Hybrid Non-Abelian SU(2)+MeanPool adds +3.6–5.0 pp retrieval accuracy, 100% permutation discrimination, and 0.0% collisions—providing an honest, quantitatively bounded foundation for tokenizer-free

persistent-memory language models.

## References

8. K. Slagle, SpaceByte, NeurIPS 2024; L. Yu et al., MEGABYTE, NeurIPS 2023.

1. Altena, Do Language Models Dream of Negative Space? (v0.8), Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.

9. A. Pagnoni et al., Byte Latent Transformer (BLT), arXiv:2412.09871, 2024.

2. Altena, Revocable Persistent External Recall (RPER), Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.

10. B. Lester et al., Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments, arXiv:2404.03626, 2024.

3. Altena, Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.

11. W. Xia et al., FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication, USENIX ATC 2016.

4. Altena, Exogenous-Grounded Closed-Loop Recursive Self-Improvement, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.

12. Preprint, FHRR and Quantized Phase Representations, arXiv:2604.25939, 2026; Chunk Reuse and Retrieval Under Document Edits, arXiv:2610.31019, 2026.

5. R. Sennrich, B. Haddow, and A. Birch, Neural Machine Translation of Rare Words with Subword Units (BPE), ACL 2016.

13. P. Rust et al., PIXEL, ICLR 2023; C. Xiao et al., InfLLM, NeurIPS 2024.

6. T. Kudo and J. Richardson, SentencePiece, EMNLP 2018.

14. Summer110622, PixelOmni / Pixel (commit 1225dbc), GitHub, 2026.

7. L. Xue et al., ByT5, TACL 2022; J. H. Clark et al., CANINE, TACL 2022.

| es to | 12.2–16.2% |  |  |
| --- | --- | --- | --- |
| 0.758 |  | vs. | 0.331 , |
