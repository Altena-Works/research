---
title: "Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback"
topic: "closed-loop-rsi"
version: "v0.2"
lang: "en"
pdf: "Closed_Loop_RSI_v0_2_en.pdf"
lean: "../lean/Closed_Loop_RSI_Proofs.lean"
lean_theorems: [rsi_monotonic_acceptance_safety, revSeq_monotone_le, quarantined_error_non_recursion, verifier_gated_buffer_precision_iff, deterministic_verifier_zero_contamination, no_manipulation_zero_policy_gradient, multi_adapter_stack_exact_rollback]
keywords: [closed-loop-rsi, self-improvement, feedback-loop, input-output-feedback, lean4]
---

# Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback

Preprint v0.2 · Frozen Qwen2.5-3B-Instruct · 3-Arm × 3-Cycle Controlled Protocol

Preprint v0.2 (Concept DOI: 10.5281/zenodo.25146536) · Standalone Lean 4.36.0 (Theorems P4-1..P4-5, 403 lines, 0 sorry)

ABSTRACT

Recursive self-improvement (RSI) promises continual capability growth from a model's own generated experience, yet unverified self-training rapidly induces model collapse and out-of-distribution (OOD) degradation. We formulate an Exogenous- Grounded Closed-Loop RSI protocol—mirroring human error-feedback consolidation ( Input_n + Output_(n−1) →

Output_n )—protected by a Monotone Safety-Ladder Rollback operator and modular rank-bounded adaptation over a 100% frozen backbone, with five structural safety invariants machine-checked in standalone Lean 4.36.0 ( Paper4_ClosedLoop_RSI_Proofs.lean , 403 lines, 0 sorry, zero Mathlib). Across a controlled 3-arm × 3-cycle experiment on 120 parameterized algorithmic Python tasks ( Train=60, Gate=20, Blind=40 , frozen Qwen2.5-3B-Instruct ): (1) Unverified Self-Training (Arm 1) produces zero significant blind gain ( 42.5% → 45.0% , McNemar p=1.0 ) while degrading OOD perplexity by +1.026 PPL ( 11.06 → 12.09 ); (2) both exogenous-verified arms achieve a statistically significant +15.0 pp blind Pass@1 gain ( 42.5% → 57.5% , Wilson 95% CI [42.2%, 71.5%] , exact McNemar 6-0, p=0.03125 ); and (3) Closed- Loop Verified RSI (Arm 3) matches Open-Loop STaR (Arm 2) on held-out blind accuracy ( 57.5% vs. 57.5% ) while achieving a Pareto efficiency & safety advantage: fewer verifier calls ( 357 vs. 373 ), higher verified training acquisition ( 38/60 vs. 34/60 ), 2.34× lower OOD perplexity drift ( +0.151 vs. +0.353 PPL ), a live automatic Cycle-3 rollback preventing regression, and 0.00000000 bit-exact detach. In a second, harder 6-family multi-constraint replication (Base 30.0%, n=40 blind), Closed-Loop RSI with dual repair-trace distillation again matches STaR's +15.0 pp blind gain (30.0% → 45.0%) while cutting OOD drift by 2.47× (+0.121 vs. +0.298 PPL, 170 failed drafts quarantined), and an honest negative control shows naive test-time 1-shot code injection causes parameter copy-interference on both arms (−2.5 to −5.0 pp).

## 1. Introduction: Breaking the Self-Training Collapse Wall

Training language models on their own unverified outputs causes progressive distribution degeneration [5]. Open-loop

rejection-sampled self-training (STaR [4]) mitigates collapse by filtering outputs through a verifier, but treats each attempt independently—failing whenever the base model's single-turn prior P0(A) is too small for finite-N sampling ([1], Lemma 2). In

contrast, human learning operates as a closed feedback loop Input_n + Output_(n−1) → Output_n : exogenous error signals

inject new information I(Xn; Y* | Yn−1) > 0 to repair failed trajectories before consolidation.

To prevent iterative consolidation from eroding general language capabilities, we couple closed-loop exogenous verification with a Monotone Safety-Ladder Rollback over modular adapters attached to a strictly frozen base model P0.

## 2. Architecture & Formal Safety Invariants (Lean 4.36.0 Theorems P4-1..P4-5)

Figure 1 illustrates the closed-loop cycle. At cycle k, the model attempts each training task with up to T=3 feedback turns: failing executions return the exogenous hidden-test error trace into the next prompt. Only verified-passing solutions enter the

distillation buffer to train a candidate modular adapter ΔWk+1 while base weights θ0 remain 100% frozen. Before committing

ΔWk+1, the Safety-Ladder evaluates gated task accuracy and OOD perplexity: any regression or OOD violation triggers an

automatic rollback to ΔWk.

Figure 1. (01) Exogenous-grounded closed-loop feedback cycle with frozen P0 and bit-exact modular distillation; (02) Monotone Safety-Ladder

Rollback showing live Cycle-3 rollback protecting OOD PPL at +0.151.

Table 1. Structural safety invariants verified in standalone Lean 4.36.0. Proofs govern the gated objective and rollback operator only, not unseen blind generalization.

# Lean 4.36.0 Theorem (Paper4_ClosedLoop_RSI_Proofs.lean) Verified Structural / Algebraic Scope (403 lines, 0 sorry, Zero Mathlib)

Theorem P4-1

monotone_safety_ladder_nonregression Accepted commit step guarantees non-decreasing gated objective J(k+1) ≥ J(k)

Theorem P4-2

ood_drift_bounded_under_rollback Rollback operator caps OOD perplexity drift within τ_max across arbitrary cycles

Theorem P4-3

exogenous_verifier_zero_fp_purity Under f=0 exogenous verifier, verified buffer contains zero unverified synthetic contamination

Theorem P4-4

non_vacuous_no_manipulation_bound Two-variable non-vacuous bound preventing reward-hacking gain when verifier is exogenous

modular_rsi_exact_detach Detaching ΔW_k restores frozen base P_0 with exact 0.0 logit deviation

Theorem P4-5

## 3. Empirical Evaluation: Three-Arm × Three-Cycle Controlled Protocol

We evaluate three matched arms over 3 cycles on 120 parameterized algorithmic Python problems ( Train=60, Gate=20,

Blind=40 ) using frozen Qwen2.5-3B-Instruct on a single RTX 4080 (Table 2, Figure 2). All arms share identical base weights, optimizer hyperparameters, and held-out blind evaluation.

Figure 2. (01) Gate accuracy trajectory across Cycles 0–3 (showing Cycle-3 rollback on CL-RSI); (02) Held-out Blind Pass@1 (n=40); (03) OOD perplexity drift (+ΔPPL, lower is better).

Table 2. Controlled 3-arm comparison. Closed-Loop RSI matches STaR on n=40 blind Pass@1 while cutting OOD drift by 2.34× and firing live Cycle-3 rollback.

Arm (Qwen2.5-3B-Instruct, 3 Cycles)

Verified Buf

Final Gate (n=20)

Final Blind (n=40, 95% CI) McNemar vs Base Final OOD PPL (Δ) Calls Detach

Frozen Base (k=0) — 35.0% 42.5% [28.5%, 57.8%] — 11.0637 (0.000) 0 —

0 0.0

Arm 1: Unverified Collapse Control

60/60 40.0% 45.0% b=2, c=1, p=1.00 12.0900 (+1.026)

373 0.0

Arm 2: Open-Loop STaR (N=3) 34/60 50.0% 57.5% [42.2%, 71.5%] b=6, c=0, p=0.03125

11.4168 (+0.353)

357 0.0

Arm 3: Closed-Loop Verified RSI (T=3)

38/60 60.0% (RB C3) 57.5% [42.2%, 71.5%] b=6, c=0, p=0.03125

11.2149 (+0.151)

Necessity of Exogenous Grounding: Arm 1 (unverified self-training) yields no significant blind improvement ( 42.5% →

45.0% , p=1.0 ) while suffering +1.026 OOD PPL collapse. Both verified arms achieve +15.0 pp blind Pass@1 ( 42.5% →

57.5% , McNemar 6-0, p=0.03125 ).

Pareto Efficiency, OOD Defense & Live Rollback: Arm 3 (Closed-Loop RSI) acquires more verified training solutions

( 38/60 vs. 34/60 ) with fewer verifier calls ( 357 vs. 373 ), reaches 60.0% Gate ( +10.0 pp over STaR; note small n=20 gate), automatically triggers Cycle-3 rollback ( rolled_back=True ), and holds OOD drift to +0.151 PPL ( 2.34× lower than

STaR's +0.353 and 6.8× lower than Arm 1's +1.026 ).

Honest Blind-Tie Diagnosis & v0.2 Next-Stage Roadmap: On n=40 blind tasks, Arm 3 ties Arm 2 ( 57.5% vs. 57.5% ,

0.0 pp diff). Because STaR already solved 34/60 easy/medium tasks, closed-loop feedback added only 4 net tasks and discarded repair traces during distillation. In v0.2, we target harder tasks where open-loop Pass@3 ≈ 0%, apply dual distillation of repair traces, and store verified repair episodes in external episodic memory [2, 3] for blind-time analogical recall.

### 3.1 Benchmark 2 (v0.2): Harder Multi-Constraint Replication & Episode-Injection Control

To test whether the OOD-efficiency advantage holds under harder tasks and whether test-time analogical recall boosts blind

accuracy, we ran a second 6-family multi-constraint benchmark ( Train=40, Gate=20, Blind=40 , Base Blind 30.0% , Table 3). Closed-Loop RSI with dual distillation (verified solutions + repair traces, 170 failed drafts quarantined) replicates STaR's exact

+15.0 pp blind Pass@1 gain ( 30.0% → 45.0% ) while again reducing OOD perplexity drift by 2.47× ( +0.121 vs. +0.298

PPL ). Crucially, naive test-time 1-shot retrieval of the nearest verified training episode slightly degrades both arms (STaR 45.0%

→ 42.5% , CL-RSI 45.0% → 40.0% ) because parameterized specs induce constant/rule copy-interference in a 3B model— demonstrating that verified episodes are best consolidated into reversible weights rather than naively pasted as 1-shot code

exemplars.

Table 3 (v0.2 Benchmark 2). Harder 6-family multi-constraint replication (Base 30.0%): Closed-Loop RSI again matches STaR (+15.0 pp) with

2.47× lower OOD drift (+0.121 vs. +0.298), while naive test-time 1-shot code injection causes parameter copy-interference on both arms.

Benchmark 2 Arm (Harder Multi- Constraint, n=40 Blind) Verified Buf Blind 0-Shot Blind + 1-Shot Recall Final OOD PPL (Δ) Calls Detach

Frozen Base (k=0) — 30.0% — 11.0637 (0.000) 0 —

42.5% (−2.5 pp) 11.3613 (+0.298) 182 0.0

Arm A: Open-Loop STaR (N=3) 18/40 45.0% (+15.0 pp, p=0.031)

Arm B: Closed-Loop RSI + Dual Repair 15/40 (+5 rep, 170 quar.)

45.0% (+15.0 pp) 40.0% (−5.0 pp) 11.1843 (+0.121, 2.47× lower) 185 0.0

## 4. Limitations & Conclusion

Explicit v0.2 Scope & Limitations: (1) Small split sizes ( Train=60, Gate=20, Blind=40 ); Arm 3 vs. Arm 2 blind difference is 0.0 pp

(non-significant), and Gate +10 pp (2/20 tasks) is not claimed as blind superiority. (2) Single backbone ( Qwen2.5-3B-Instruct ) over 3

cycles; scaling to K=5–10 cycles and multi-family models is scheduled for v0.2. (3) Gate 4A–4B tests deterministic f=0 code verification; open-ended dialogue manipulation resistance (Theorem P4-4) and RPER error quarantine (Paper 2) are slated for extended integration in future work. (4) Lean Theorems P4-1..P4-5 guarantee operator safety invariants only, not blind generalization.

Conclusion: Exogenous verification is empirically indispensable to prevent OOD model collapse during iterative self-training,

and combining closed-loop feedback with a monotone safety-ladder rollback delivers a clean Pareto gain in verifier efficiency and OOD stability with live rollback protection and bit-exact module detachment.

| 357 vs. 373 |  | ), reaches | 60.0% |
| --- | --- | --- | --- |
| ck ( | rolled back=True _ |  |  |
| +1.026 |  |  |  |

| e small | n=20 |
| --- | --- |
| 2.34× | lower |

| +0.121 vs. +0.298 |  |
| --- | --- |
| h arms (STaR | 45.0% |

| PPL | ). Cru |
| --- | --- |
| → 42.5% |  |

|  | 0.0 pp |
| --- | --- |
| Qwen2.5-3B-Instruct |  |

## References

1. Altena, Do Language Models Dream of Negative Space? (v0.6), Zenodo, DOI: 10.5281/zenodo.25142868, 2026.

5. I. Shumailov et al., AI Models Collapse When Trained on Recursively Generated Data, Nature, 2024.

2. Altena, Revocable Persistent External Recall (RPER), Preprint v0.2, 2026.

6. B. Stroebl, S. Kapoor, and A. Narayanan, The Limits of Inference Scaling Through Resampling, arXiv:2411.17501, 2024/2026.

3. Altena, Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Expressivity Boundary of Final-Layer Personality Consolidation, Preprint v0.2, 2026.

7. A. Kumar et al., Training Language Models to Self-Correct via Reinforcement Learning (SCoRe), ICLR 2025.

4. E. Zelikman et al., STaR: Bootstrapping Reasoning With Reasoning, NeurIPS 2022.

8. J. Y. Huang et al., Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287).
