---
title: "Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality"
topic: "hierarchical-session-memory"
version: "v0.3"
lang: "en"
pdf: "Hierarchical_Session_Memory_v0_3_en.pdf"
lean: "../lean/Hierarchical_Session_Memory_Proofs.lean"
lean_theorems: [mem_dedup, dedup_nodup, dedup_no_double_count, coord_envelope_le, minmax_envelope_sound, union_dual_path_soundness_and_revocation, virtual_causal_offset_causality_and_offset, causal_cone_isolation_and_purification, norm_zero_le_zero, totalPerturbation_norm_le_weighted, revokeModuleAt_eq_removeModuleAt, simplex_personality_uniform_bound_and_revocation]
keywords: [hierarchical-session-memory, 2d-memory, lossless-history, retrieval, lean4]
---

# Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality

Preprint v0.3 · Frozen Qwen2.5-3B-Instruct · Double-Dominant Session-Union Recall, β Sweet-Spot & Top-k=4

Consolidation

Preprint v0.3 (Concept DOI: 10.5281/zenodo.25143423) · Standalone Lean 4.36.0 Verification (P3-1..P3-4, 0 sorry)

ABSTRACT

Flat external KV-page retrieval (RPER [2]) provides exact 1-bit unlearning at constant VRAM, yet fails when multiple historical sessions share identical entity names—and 1-bit hard revocation cannot express non-monotonic belief revision. Simultaneously,

consolidating prompt-free long-term personality into frozen models without corrupting base reasoning poses a sharp expressivity– safety boundary. Building on v0.1, this v0.3 preprint resolves all three open questions on frozen Qwen2.5-3B-Instruct (36 layers)

alongside four machine-checked structural theorems in standalone Lean 4.36.0 ( Paper3_Hierarchical_RPER_Proofs.lean , 0 sorry, zero Mathlib). First, Two-Stage 2D PHOTON Session-Union Retrieval ( k1=12 within Top-1 session ∪ k2=4 global fallback,

−2.0 non-2D bias) establishes strict double-dominance: it achieves 100.0% (12/12, Wilson 95% CI [75.8%, 100.0%]) on

25-session (17,173-token) entity disambiguation where Flat RPER scores 0.0%, AND 100.0% (10/10, CI [72.2%, 100.0%]) on an adversarial out-of-summary verbatim PIN control where Pure 2D-Only scores 0.0%. Second, sweeping Joint-Softmax 2-Bit Soft-Supersede across β ∈ {1, 2, 3, 4, 6} ( n=6 ) uncovers a sharp operating window at β ∈ [1.0, 2.0] that simultaneously

achieves 100.0% belief superseding, 100.0% non-monotonic reversion upon retraction, 100.0% false-positive auto-rescue, and 0.0% hard-revoked leakage, with a clean phase transition at β ≥ 3.0 . Third, we establish a Minimal Layer Depth Law for

Reversible Zero-Prompt Personality: while final-layer-only ( k=1 ) rank-8 simplex consolidation fails completely ( 0.0% /

20.0% ), extending simplex-bounded rank-8 residuals to just the top k=4 layers (32/36 layers 100% frozen) induces 96.7%–

100.0% (29–30/30) zero-prompt structural style & value revision at lr=3e-4 with 0.0 bit-exact detach diff and non- degraded GSM8K ( 13.3% → 33.3% / 13.3% at max_new=180 ), while honestly mapping the resulting Expressivity–OOD Perplexity

Pareto wall ( +4.66..+4.89 PPL at lr=3e-4 vs. +7.25..+7.91 at lr=2e-3 ).

## 1. Introduction: Closing the Three Gaps from v0.1 to v0.3

Prior work [1] proved information-theoretic limits of pure output exclusion, and RPER [2] introduced constant-VRAM 1-bit revocable external recall. In v0.1 of this work, we verified 2D session disambiguation and 2-bit belief reversion, while explicitly reporting three unresolved boundaries: (i) whether Gate 3A's −2.0 non-2D bias degrades un-summarized verbatim facts outside the Top-1 session; (ii) whether an intermediate Joint-Softmax penalty β exists where non-monotonic reversion and false-positive auto-rescue succeed simultaneously; and (iii) why final-layer-only ( k=1 ) simplex consolidation failed zero-prompt style induction ( 0.0% ). This v0.3 release resolves all three empirically on frozen Qwen2.5-3B-Instruct .

## 2. Architecture & Formal Invariants (Lean 4.36.0 Theorems P3-1..P3-4)

Every historical session s is indexed by an L2 session summary vector c_s and paged KV blocks with strictly monotone virtual offsets p_virt . Stage 1 scores sessions to select Top-1 s* (allocating k_1=12 local pages), while Stage 2 unions k_2=4 global pages (with −2.0 Joint-Softmax bias) as a verbatim safety net. Each page carries a 2-bit state: 00 Active (0) , 01 Superseded (−β) , or

10 Revoked (−∞) , protected by MVCC CAS epoch guards. For reversible personality, we attach simplex-bounded rank-8 residuals ( Σ a_c g_c ≤ 1 ) to the top k transformer layers ( o_proj , down_proj ), keeping the lower 36−k layers 100% frozen.

| enalty β ly ( k=1 |  | β | exists where ) simplex cons |
| --- | --- | --- | --- |
|  | k=1 |  |  |
| Qwen2.5-3B-Instruct . |  |  |  |

| tor | c s _ |
| --- | --- |
| k 1=12 _ |  |

| offsets (with | p virt _ |  |
| --- | --- | --- |
|  | −2.0 |  |
| 10 Revoked (−∞) |  |  |
| ( Σ a c g c ≤ 1 _ _ |  | ) |

| ions | k 2=4 _ | global pa |
| --- | --- | --- |
| 01 Superseded (−β) |  |  |

Figure 1. (01) Two-stage 2D session-union retrieval with Joint-Softmax bias; (02) 2-bit non-monotonic belief revision state machine (Active / Superseded / Revoked) and simplex-bounded top-k personality residuals.

Table 1. Structural invariants verified in standalone Lean 4.36.0. Proofs guarantee algebraic/structural hygiene only—never empirical expressivity or optimization convergence.

# Lean 4.36.0 Theorem (Paper3_Hierarchical_RPER_Proofs.lean) Verified Structural / Algebraic Scope (609 lines, 0 sorry, Zero Mathlib)

Theorem P3-1

union_recall_dominance / dedup_cardinality 2D Union (k1 ∪ k2) preserves global recall support without duplicate page inflation

Theorem P3-2

virtual_causal_offset_monotone / two_bit_state_separation

Strict monotonicity of p_virt and exact algebraic separation of Active / Superseded (−β) / Revoked (−∞)

Theorem P3-3

mvcc_cas_no_zombie_resurrection / gdpr_shred_purity CAS epoch commit prevents stale background writes from resurrecting revoked/shredded sessions

Theorem P3-4

simplex_convex_norm_bound / exact_detach_zero_diff Convex norm bound under Σ a_c g_c ≤ 1 and exact 0.0 logit difference upon module detachment

## 3. Empirical Evaluation (Gates 3A, 3B, and 3C-v0.3)

Figure 2. v0.1 baseline gates on frozen Qwen2.5-3B-Instruct (RTX 4080); full v0.3 double-dominance PIN control, β ∈ [1, 6] sweep, and 3-point Top- k=4 Expressivity–OOD Pareto frontier are reported in Tables 2–4 below.

### 3.1 Gate 3A: Strict Double-Dominance of 2D Session-Union Retrieval

We evaluate both 25-session same-entity disambiguation (17,173 tokens, n=12 ) and a new adversarial out-of-summary verbatim PIN control ( n=10 ), where a 6-digit PIN is buried in Session 1 ("Database Migration") while Session 2's summary explicitly mentions "Security PIN Audit" so Stage-1 2D retrieval selects the wrong session (Table 2). Flat RPER fails disambiguation ( 0.0% ), and Pure 2D-Only (k2=0) fails the out-of-summary PIN ( 0.0% ). Only 2D Union Dual-Path ( k_1=12 ∪

k_2=4 ) achieves 100.0% on both. From a theoretical standpoint, this 0% → 100% jump reflects a structural multi-way obstruction: under the planar tensor-capacity lower bound of OpenAI (2026) [11] (Theorem 1.1 & Corollary 1.2), approximating a 3- way shared-index binding such as (Query, Session, Fact) via 2-point pairwise cuts incurs an irreducible 3/2 wire-capacity overhead that persists under Euclidean approximation, motivating explicit session-vertex factorization.

Table 2. Gate 3A strict double-dominance: only 2D Union achieves 100.0% on both entity disambiguation and un-summarized verbatim recall.

Retrieval Method (Qwen2.5-3B-Instruct) 25-Session Disambiguation (n=12, 95% CI) Out-of-Summary Verbatim PIN (n=10, 95% CI)

Window-512 (No External Memory) 0.0% (0/12) [0.0, 24.2] 0.0% (0/10) [0.0, 27.8]

Flat RPER (k=16, Paper 2 Baseline) 0.0% (0/12) [0.0, 24.2] 100.0% (10/10) [72.2, 100.0]

Pure 2D-Only (k1=12, k2=0) 100.0% (12/12) [75.8, 100.0] 0.0% (0/10) [0.0, 27.8]

2D PHOTON Union (k1=12 ∪ k2=4, −2.0 bias) 100.0% (12/12) [75.8, 100.0] 100.0% (10/10) [72.2, 100.0]

### 3.2 Gate 3B: Exact Joint-Softmax β Sweet Spot (β ∈ [1.0, 2.0])

| Sweeping the 2-bit soft penalty |  | β ∈ {1.0, 2.0, 3.0, 4.0, 6.0} |
| --- | --- | --- |
| PostgreSQL → S10: SQLite → S30: S10 retracted |  |  |
| operating band. For | β ∈ [1.0, 2.0] |  |

PostgreSQL → S10: SQLite → S30: S10 retracted , plus an unrelated fact falsely marked superseded, Table 3) reveals a sharp operating band. For β ∈ [1.0, 2.0] , all four requirements succeed simultaneously: 100.0% (6/6, CI [61.0%, 100.0%]) S10 superseding, 100.0% S30 automatic reversion, 100.0% false-positive auto-rescue, and 0.0% hard-revoked leakage. At β ≥ 3.0 , the soft penalty exceeds the single-fact attention margin Δmatch , dropping auto-rescue sharply from 100.0% to 0.0% .

Table 3. Gate 3B β sweep: sharp simultaneous sweet spot at β ∈ [1.0, 2.0] and phase transition at β ≥ 3.0.

Joint-Softmax 2-Bit Configuration (n=6) S10 Supersede S30 Revert FP Auto-Rescue Hard Revoked Leak

Joint-Softmax 2-Bit (β = 1.0) 100.0% (6/6) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 2.0) 100.0% (6/6) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 3.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 4.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 6.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

### 3.3 Gate 3C-v0.3: Minimal Layer Depth Law & Expressivity–OOD Pareto Wall

Keeping all lower 32/36 layers 100% frozen, we compare k=1 ( lm_head only, v0.1) against top k=4 layers ( layers[-4:] o_proj

+ down_proj , rank-8 simplex-bounded, 40 sleep-replay pairs × 8 epochs) at two learning rates ( lr=3e-4 vs. lr=2e-3 ) on n=30 neutral prompts with zero style prompt tokens (Table 4). Moving from k=1 to k=4 triggers a clean phase transition from 0.0%

/ 20.0% to 96.7%–100.0% zero-prompt style & value revision with exact 0.0000 bit-exact detach diff. Crucially, lowering lr from 2e-3 to 3e-4 cuts the WikiText-2 OOD perplexity shift by 2.59–3.02 points ( +7.91 → +4.89 , +7.25 → +4.66 ) while preserving 96.7% / 100.0% style adherence and preventing GSM8K degradation ( 13.3% → 33.3% / 13.3% ). Rather than claiming zero-cost adaptation, Table 4 honestly documents the Expressivity–OOD Pareto Wall: strong global style constraints necessarily shift free-prose WikiText-2 perplexity, motivating context-gated activation ( g_c(h_L) ) when switching between stylized dialogue and open prose.

Table 4. Gate 3C-v0.3 Minimal Layer Depth Law and 3-point Expressivity–OOD Pareto frontier on frozen Qwen2.5-3B-Instruct.

Condition (Zero Style Prompt, n=30) Style-1 Concise Style-2 Numbered OOD PPL (Δ) GSM8K (n=30) Detach Diff

Frozen Base P0 (a1=0, a2=0) 0.0% 20.0% 11.06 (0.00) 13.3%† (53.3%‡) —

k=1 (lm_head only, v0.1) — Mod 1 / Mod 2 0.0% / 0.0% 26.7% / 20.0% +0.33 / +0.34 53.3% / 63.3%‡ 0.0

k=4 (layers[-4:], lr=3e-4) — Mod 1 (Concise) 96.7% (29/30) 0.0% 15.95 (+4.89) 33.3%† (+20.0 pp) 0.0

k=4 (layers[-4:], lr=3e-4) — Mod 2 (Numbered) 0.0% 100.0% (30/30) 15.72 (+4.66) 13.3%† (0.0 pp) 0.0

k=4 (layers[-4:], lr=2e-3) — Mod 1 (Concise) 100.0% (30/30) 0.0% 18.98 (+7.91) 3.3%† (−10.0 pp) 0.0

k=4 (layers[-4:], lr=2e-3) — Mod 2 (Numbered) 0.0% 100.0% (30/30) 18.31 (+7.25) 20.0%† (+6.7 pp) 0.0

†Evaluated at max_new=180 tokens (Base = 13.3%): Mod 1 at lr=3e-4 raises GSM8K to 33.3% (+20.0 pp) because concise phrasing finishes chain-of-

thought within 180 tokens, whereas overly aggressive lr=2e-3 truncates CoT (3.3%). ‡v0.1 k=1 baseline evaluated at max_new=256 tokens (Base = 53.3%).

## 4. Limitations & Conclusion

Explicit v0.3 Scope & Limitations: (1) All experiments use a single frozen 3B backbone ( Qwen2.5-3B-Instruct ) with modest sample sizes

(Gate 3A n=12/10 , Gate 3B n=6 , Gate 3C n=30 ); multi-family replication and 100k+ token multi-session streams remain next-stage work.

(2) Top- k=4 zero-prompt personality incurs a genuine +4.66..+4.89 WikiText-2 OOD PPL shift (even at lr=3e-4 ), confirming a structural

Expressivity–OOD Pareto frontier rather than lossless free-prose invariance. (3) Lean Theorems P3-1..P3-4 verify structural invariants only, not

optimization or expressivity.

Conclusion: This v0.3 study establishes three crisp empirical laws for persistent memory-augmented agents: (1) 2D Session- Union retrieval strictly dominates both Flat RPER and Pure 2D retrieval (100%/100%); (2) Joint-Softmax 2-bit soft-supersede

| layers[-4:] | o proj _ |  |
| --- | --- | --- |
| . lr=2e-3 ) on transition from |  | n=30 |
|  |  | 0.0% |

| / 20.0% | to |
| --- | --- |
| lowering | lr |

|  | 2e-3 | to | 3e-4 | c |
| --- | --- | --- | --- | --- |
| 96.7% / 100.0% |  |  |  |  |

| oints ( | +7.91 → +4.89 | , | +7.25 → +4.66 ) |  |
| --- | --- | --- | --- | --- |
| 13.3% → 33.3% / 13.3% |  |  |  | ). Rather than |

| Mod 1 at | lr=3e-4 |  |
| --- | --- | --- |
| lr=2e-3 |  | truncate |

admits an exact simultaneous sweet spot at β ∈ [1.0, 2.0] ; and (3) reversible zero-prompt personality emerges cleanly at top

k=4 layers (96.7–100%, detach=0.0 ) along a well-characterized Expressivity–OOD Pareto frontier.

## References

1. Altena, Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion (v0.8), Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026. 2. Altena, Revocable Persistent External Recall (RPER): 1-Bit Exact Unlearning and Constant-VRAM Recall for Frozen Language Models, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026. 3. J. Y. Huang et al., Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287). 4. P. Alchourrón, P. Gärdenfors, and D. Makinson, On the Logic of Theory Change: Partial Meet Contraction and Revision Functions (AGM), J. Symbolic Logic, 1985.

5. E. J. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022. 6. P. Maini et al., TOFU: A Task of Fictitious Unlearning for LLMs, COLM 2024. 7. M. Shapiro et al., Conflict-Free Replicated Data Types (CRDTs), SSS 2011. 8. C. Packer et al., MemGPT: Towards LLMs as Operating Systems, 2023. 9. Preprint, From Recall to Forgetting (Memora), arXiv:2604.20006, 2026. 10. Preprint, Out-of-Window External Memory & Decoupled-QK Recall, Zenodo DOI: 10.5281/zenodo.25119924, 2026. 11. OpenAI, Arithmetic tensor geometry, OpenAI Math Release preprint (OAI:Arithmetic-tensor-geometry-December-11-2026), Dec. 2026.
