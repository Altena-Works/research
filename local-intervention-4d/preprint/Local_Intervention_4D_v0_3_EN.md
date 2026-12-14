---
title: "Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation"
topic: "local-intervention-4d"
version: "v0.3"
lang: "en"
pdf: "Local_Intervention_4D_v0_3_EN.pdf"
lean: "../lean/Local_Intervention_4D_Proofs.lean"
lean_theorems: [teacher_0101_emits_Y_pos, teacher_0011_emits_Z_pos, teacher_ambiguous_always_abstains, teacher_all_masked_never_emits_Y, projected_step_descent_ineq, revocation_replay_eq_clean, closed_loop_chain_survival_strict_mono, soft_branch_0101_decouples, soft_branch_0001_coupled_gradient, explicit_override_dominates_habit, cross_persona_isolation_exact]
keywords: [local-intervention, counterfactual, projected-local-backprop, g2-soft-branch, closed-loop, internal-placement, persona-isolation, revocation, lean4]
---

# Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation

Preprint v0.3 · Dual-Backbone M0–E3, G2 Proxy, Closed-Loop Feedback, Internal Placement (L vs. H_ext), Persona Controls & Lean 4.36.0 Proofs

Altena-Works Research · December 2026 · Code & Formal Proofs: `Altena-Works/research/local-intervention-4d`

## Abstract

When a frozen language model errs, two distinct remedies compete: **reading back source evidence (axis Y)** versus **spending additional recurrent reasoning depth (axis Z)**. We formulate and execute a strictly pre-registered gate pipeline (M0 → E0 → E1 → Pre-Freeze → E2/E3) testing whether counterfactual 4-branch intervention (`00, 10, 01, 11`) at a single pre-answer decision point can train two tiny independent logistic gates (`Δθ = 0`) via conservative abstention and Lipschitz-projected local updates with exact rollback-replay revocation. Across **two distinct frozen backbones**—**Backbone 1** (5.075M attention-looped `M0Small4DLooped`) and **Backbone 2** (241.7K O(1)-state Sub-Nyquist Prime-Log Complex-SSM `M0FourDLooped`, zero full-sequence attention)—both passing 7/7 E0 determinism/equivalence checks with 0 mismatches across **64 independent clusters (28,800 final test problems each, 50,000-bootstrap Bonferroni 99.375% CIs, 0 revoked leaks)**: (1) local gating **L** beats external reflection harness **H1** on **both** backbones, clearing quality and cost bars (Backbone 1: **74.28% vs. 55.50%**, +18.77 pp at 0.6975×; Backbone 2: **86.92% vs. 63.79%**, +23.14 pp at 0.7434×), with **+32.23 pp / +45.15 pp** pure zero-memo transfer; (2) on Backbone 2, **L** sustains **94.78%** Turn-4 closed-loop survival (3,200 live chains / 12,800 turns) vs. **H1 (7.53%, +87.25 pp)** and **Init (0.00%)** at 0.7671× cost, while defining the strictly lowest-cost Pareto frontier against **G1** (−16.8% cost) and **G2** soft-branch proxy (−17.0% cost); (3) **new in v0.3**, isolating *internal placement value* against an external controller **H_ext(*h*)** with identical internal features *h* shows **0 / 28,800** decision mismatches, **41.6× lower p95 dispatch latency** (1.0 μs vs. 41.6 μs), and **0.0 vs. 31.93 re-input tokens/turn**; operationalized second-order explicit overrides achieve **100.0% compliance / 0.0% habit leakage** (12,342 strong-habit trials), and persona-scoped gate banks achieve **0.00%** cross-persona misapplication vs. **82.89%** under naive sharing. Six theorem families (11 identifiers) are machine-checked in standalone Lean 4.36.0 (`0 sorry`, zero Mathlib).

## 1. Research Questions & v0.3 Extensions


We separate five falsifiable claims under a pre-registered gate sequence (`M0 → E0 → E1 → Pre-Freeze → E2/E3`): (1) **operational value** vs. fixed external harnesses (`L vs. H1`, `L_tool vs. H2`), (2) **conservative local teacher & Pareto efficiency** (`L vs. G1`, `L vs. G2`, `A vs. A_all`, `L vs. J`), (3) **backbone-agnosticism & closed-loop compounding** (O(1)-state Prime-Log SSM `M0FourDLooped` + 4-turn closed-loop chains), (4) **zero-memo transfer & exact revocation** across all *K*=64 clusters, and (5) **internal placement & agency controls (v0.3)**: isolating in-pass `L` vs. feature-identical external `H_ext(h)` (p95 latency & re-input tokens), plus Frankfurt second-order explicit override, cross-persona isolation, and James bounded-horizon abstention.

## 2. Frozen Backbones, Counterfactual Teacher & Formal Guarantees (Lean 4.36.0)


**Backbone 1 (`M0Small4DLooped`, 5.075M, SHA-256 frozen):** *d*=256, 4 pre-blocks, 1 shared recurrent block (`2+b` passes), Y cross-attn (exact `0.0` when all-masked), 1 readout block. **Backbone 2 (`M0FourDLooped`, 241.7K, SHA-256 frozen):** replaces all full-sequence attention with strictly causal O(1)-state Sub-Nyquist Prime-Log Complex-SSM blocks (ω_*h*=0.15 ln *p_h*, zero KV cache) and canonical default-off rule φ^⊤*x*>0 (φ=0⇒`00`). *Backbones 1 and 2 are deliberately not parameter-matched and are evaluated solely to test backbone-agnosticism, not Attention vs. SSM capacity.*

Six theorem families (11 theorem identifiers) are verified in `Local_Intervention_4D_Proofs.lean` (standalone Lean 4.36.0, zero Mathlib, `0 sorry`, 0 warnings; discrete `Bool`/`Nat`/`Int` algebraic scope):
**Table 1.** Formal invariants verified in `Local_Intervention_4D_Proofs.lean` (v0.3, 6 theorem families, 0 sorry).


| Theorem | Lean Identifier | Verified Structural Invariant |
| --- | --- | --- |
| Thm 1 | `teacher_0101_emits_Y_pos`, `teacher_0011_emits_Z_pos`, `teacher_ambiguous_always_abstains`, `teacher_all_masked_never_emits_Y` | Conservative 16-pattern teacher assigns unique rescuing axes on `0101`/`0011`, abstains on all 6 ambiguous patterns, and never emits Y when all-masked. |
| Thm 2 | `projected_step_descent_ineq` | Given scalar *M*-smoothness and projected-optimality hypotheses at η=1/*M*, proves 2(*L*_next − *L*_curr) ≤ −*M*\|\|*d*\|\|^2 ≤ 0. |
| Thm 3 | `revocation_replay_eq_clean` | Rollback to pre-impact snapshot + deterministic replay of remaining batches equals clean retraining from scratch identically. |
| Thm 4 | `closed_loop_chain_survival_strict_mono` | Under an idealized independent per-turn survival model (distinct from correlated empirical turns), *p_H* < *p_L* ⇒ *p_H^T* < *p_L^T* for all *T* ≥ 1. |
| Thm 5 | `soft_branch_0101_decouples`, `soft_branch_0001_coupled_gradient` | On solo-Y `0101`, G2 decouples to *S*·*p_Y*; on ambiguous `0001` (where L abstains), G2 reduces to *p_Yp_Z*, vanishing at *p_Z*=0. |
| Thm 6 (v0.3) | `explicit_override_dominates_habit`, `cross_persona_isolation_exact` | Explicit second-order directives (`forceOff/forceOn`) strictly dominate first-order habit gates; updating Persona A's scoped bank leaves any Persona B ≠ A bit-identically unchanged. |



## 3. Dual-Backbone E2/E3 Evaluation & Closed-Loop 4-Turn Survival

**Table 2.** Primary comparisons across Backbone 1 (5.075M Attention-Looped) and Backbone 2 (241.7K O(1)-State FourD), each *K*=64 clusters / 28,800 problems, Bonferroni 99.375% CIs, 0 leaks. (On Backbone 2, Z already solves 100% of explicit M4 items, so `L_tool/H2` match `L/G2` accuracy identically and differ only in cost.)


| Backbone & Comparison | LHS Acc | RHS Acc | ΔAcc (99.375% CI) | Cost Ratio (99.375% CI) | Honest Verdict |
| --- | --- | --- | --- | --- | --- |
| **B1: L vs. H1** (No-Tool) | 74.28% | 55.50% | **+18.77 pp** [+17.51, +19.72] | **0.6975** [0.6855, 0.7079] | **PASS (Quality & Cost)** |
| **B1: L vs. G1** (Exp-Util) | 74.28% | 72.70% | **+1.58 pp** [+0.09, +3.35] | **0.9727** [0.9532, 0.9904] | Both CIs superior (pt < 2 pp) |
| **B1: A vs. A_all / L vs. J** | 74.28% | 64.6 / 71.3% | **+9.67 / +2.95 pp** | 1.1544 / 1.1128 | Acc CI > 0 (Cost > 1.05) |
| **B2: L vs. H1** (No-Tool) | 86.92% | 63.79% | **+23.14 pp** [+21.75, +24.16] | **0.7434** [0.7195, 0.7696] | **PASS (Quality & Cost)** |
| **B2: L vs. G1 / G2** (Soft-Br) | 86.92% | 87.4 / 87.8% | −0.45 / −0.85 pp [−2.11, 0.00] | **0.8362 / 0.8316** | **−16.4% / −16.8%** cost frontier |
| **B2: L_tool vs. H2** (Tool) | 86.92% | 87.77% | −0.85 pp [−2.11, 0.00] | **0.6051** [0.5935, 0.6161] | 39.5% cheaper (CI_lo < −1 pp) |



**Zero-Memo Transfer, Revocation & Closed-Loop 4-Turn Feedback:** Pure zero-memo transfer reaches **+32.23 pp** (B1 *K*=64; *K*=32 secondary 2×2: 41.90% → 74.35%) and **+45.15 pp** (B2 full *K*=64: 41.78% → 86.92%), with exact `0.0` rollback-replay diff in 8.19 ms (B1) / 2.832 ms (B2) and 0 / 28,800 leaks. On 3,200 live 4-turn closed-loop chains (12,800 turns), **L** sustains **94.78%** Turn-4 survival vs. **H1 (7.53%, +87.25 pp [+79.29, +92.78] at 0.7671× cost)** and **Init (0.00%)**, at −16.8%/−17.0% lower cost than G1 (97.09%) and G2 (99.38%).
**Figure 1.** Frozen O(1)-state Prime-Log SSM backbone (*K*=64 / 28,800 problems) and closed-loop 4-turn survival curve (3,200 live chains / 12,800 turns).


## 4. Internal Placement Value (L vs. H_ext) & Agency Controls (v0.3)


**Internal Placement (`L` vs. `H_ext(h)`, *K*=64 / 28,800 items):** Comparing in-pass internal gating `L` against an external controller `H_ext(h)` granted the *identical* internal feature vector *h* and intervention authority confirms exact decision equivalence (**0 / 28,800** mismatches), while `L` eliminates JSON round-trip and prompt re-encoding overhead: **1.0 μs p95** (0.9 μs p50) vs. **41.6 μs p95** (36.3 μs p50)—a **41.6× p95 dispatch speedup**—and **0.0 vs. 31.93 re-input tokens/turn**.

**Operationalized Agency Controls (*K*=64 / 28,800 trials):** (1) **Frankfurt Second-Order Override:** across 12,342 strong-habit trials (*φ*^⊤*x* > 0.05), explicit `FORCE_OFF` directives achieve **100.0% compliance** and **0.0% habit leakage** (Thm 6a). (2) **Cross-Persona Isolation:** when Persona A adapts to **82.81%** accuracy and Persona B holds opposing preferences, naive shared-gate deployment causes **82.89% cross-persona misapplication** (collapsing User B accuracy to 17.19%), whereas persona-scoped gate banks achieve **0.00% misapplication** (50.09% uncontaminated neutral baseline; Thm 6b). (3) **James Bounded Abstention Horizon:** unbounded hesitation stalls on 100.0% of ambiguous margin items, whereas a bounded deadline guarantees **100.0% finite termination** to safe default `00`.
**Figure 2.** Left: In-pass `L` vs. feature-identical external `H_ext(h)` dispatch latency (41.6× lower p95, 0 re-input tokens, 0/28,800 mismatches). Right: Frankfurt second-order override (100.0% compliance), cross-persona isolation (0.00% vs. 82.89% misapplication), and James bounded termination.


## 5. Honest Limitations & Conclusion


**Limitations:** Both backbones (5.075M attention-looped, 241.7K O(1)-state Prime-Log SSM) and the v0.3 placement/persona controls are evaluated on controlled synthetic benchmarks; scaling to billion-parameter natural-language models with open-ended tools remains future work. Additionally, the 41.6× p95 speedup measures CPU gate-dispatch overhead (serialization + re-tokenization) rather than full GPU forward-pass wall-clock. Together, v0.3 unifies dual-backbone counterfactual local gating, closed-loop error-compounding suppression (+87.25 pp at T4), zero-reinput internal placement, 0.00% cross-persona leakage, and 6 machine-checked Lean 4.36.0 theorem families.

## References


[1] N. Shinn et al., *Reflexion*, NeurIPS 2023.   [2] M. Yuksekgonul et al., *TextGrad*, Nature 2025.   [3] A. Nøkland and L. H. Eidnes, *Local Error Signals*, ICML 2019.

[4] E. J. Hu et al., *LoRA*, ICLR 2022.   [5] P. Hase et al., *Localization vs. Editing*, NeurIPS 2023.   [6] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
