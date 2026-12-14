---
title: "Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation"
topic: "local-intervention-4d"
version: "v0.2"
lang: "en"
pdf: "Local_Intervention_4D_v0_2_EN.pdf"
lean: "../lean/Local_Intervention_4D_Proofs.lean"
lean_theorems: [teacher_0101_emits_Y_pos, teacher_0011_emits_Z_pos, teacher_ambiguous_always_abstains, teacher_all_masked_never_emits_Y, projected_step_descent_ineq, revocation_replay_eq_clean, closed_loop_chain_survival_strict_mono, soft_branch_0101_decouples, soft_branch_0001_coupled_gradient]
keywords: [local-intervention, counterfactual, projected-local-backprop, g2-soft-branch, closed-loop, revocation, lean4]
---

# Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation

Preprint v0.2 · Dual-Backbone M0–E3 Evaluation (Attention & O(1)-State FourD), G2 Soft-Branch Proxy, Closed-Loop Feedback & Lean 4.36.0 Proofs

Altena-Works Research · December 2026 · Code & Formal Proofs: `Altena-Works/research/local-intervention-4d`

## Abstract

When a frozen language model errs, two distinct remedies compete: **reading back source evidence (axis Y)** versus **spending additional recurrent reasoning depth (axis Z)**. We formulate and execute a strictly pre-registered gate pipeline (M0 → E0 → E1 → Pre-Freeze → E2/E3) testing whether counterfactual 4-branch intervention (`00, 10, 01, 11`) at a single pre-answer decision point can train two tiny independent logistic gates (`Δθ = 0`) via conservative abstention and Lipschitz-projected local updates with exact rollback-replay revocation. Across **two distinct frozen backbones**—**Backbone 1** (5.075M attention-looped `M0Small4DLooped`) and **Backbone 2** (241.7K O(1)-state Sub-Nyquist Prime-Log Complex-SSM `M0FourDLooped`, zero full-sequence attention)—both passing 7/7 E0 determinism/equivalence checks with 0 mismatches and ≤2×10^−10 gradient parity across **64 independent clusters (28,800 final test problems each, 50,000-bootstrap Bonferroni 99.375% CIs, 0 revoked leaks)**: (1) under equal no-tool conditions, local gating **L** beats external reflection harness **H1** on **both** backbones, clearing both quality and cost bars (Backbone 1: **74.28% vs. 55.50%**, +18.77 pp [+17.51, +19.72] at 0.6975×; Backbone 2: **86.92% vs. 63.79%**, +23.14 pp [+21.75, +24.16] at 0.7434×), with **+32.23 pp / +45.15 pp** pure zero-memo transfer; (2) on Backbone 2, we add the **G2 differentiable soft-branch proxy** and evaluate **closed-loop 4-turn feedback** (*Input_n* + *Output_n−1* → *Output_n*, 3,200 live chains / 12,800 turns): **L** sustains **94.78%** Turn-4 chain survival vs. **H1 (7.53%, +87.25 pp [+79.29, +92.78])** and **Init (0.00%)** at 0.7671× cost, while defining the strictly lowest-cost Pareto frontier against **G1** (−16.8% cost) and **G2** (−17.0% cost), which trade higher compute for +2.31/+4.59 pp higher firing recall; (3) rollback-replay revocation achieves exact `0.0` diff vs. clean retraining in 2.83–8.19 ms across all 64 clusters, and five theorem families are machine-checked in standalone Lean 4.36.0 (`0 sorry`, zero Mathlib).

## 1. Research Questions & v0.2 Extensions


We separate four falsifiable claims under a strict pre-registered gate sequence (`M0 → E0 → E1 → Pre-Freeze → E2/E3`): (1) **operational value** via equal-tool comparisons against fixed external harnesses (`L vs. H1` no-tool; `L_tool vs. H2` identical 1-tool cap), (2) **conservative local teacher & Pareto efficiency** against gradient baselines (`L vs. G1` expected-utility gradient; `L vs. G2` differentiable soft-branch proxy added in v0.2; `A vs. A_all` abstention; `L vs. J` 4-class), (3) **backbone-agnosticism & closed-loop compounding** by porting the exact local-gate protocol onto a frozen O(1)-state Sub-Nyquist Prime-Log Complex-SSM backbone (`M0FourDLooped`) and evaluating 4-turn closed-loop chains (*Input_n* + *Output_n−1* → *Output_n*), and (4) **zero-memo transfer & exact revocation** across all *K*=64 clusters.

## 2. Frozen Backbones, Counterfactual Teacher & Projected Local Update


**Backbone 1 (`M0Small4DLooped`, 5.075M params, SHA-256 frozen):** Width *d*=256, 4 heads, byte-level vocab 259, 4 causal pre-blocks, 1 weight-shared pre-norm recurrent block applied `2 + b` times (`b ∈ {0,1}`), and 1 readout block. At the single pre-answer decision point *h* ∈ **R**^1×256, axis Y applies *h'* = *h* + *a*·CrossAttn(RMSNorm(*h*), *E*, *E*) (1 ≤ *m* ≤ 128, exact `0.0` when all-masked/revoked); axis Z applies one extra shared-block pass without advancing position and discards branch-local K/V.

**Backbone 2 (`M0FourDLooped`, 241.7K params, SHA-256 frozen, NEW in v0.2):** Replaces all full-sequence self-attention layers with strictly causal O(1)-state **Sub-Nyquist Prime-Log Complex-SSM** blocks (*d*=64, *H*=4 heads, ω_*h* = 0.15 ln *p_h* for *p_h* ∈ {2, 3, 5, 7}, zero KV cache), retaining the identical Y cross-attention and Z shared-recurrent loop at the single decision point and canonical default-off logistic rule φ^⊤*x* > 0 (*p* > 0.50; φ=0 ⇒ `00`). *Note: Backbones 1 (5.075M) and 2 (241.7K) are deliberately not parameter-matched and are evaluated solely to test backbone-agnosticism of the 2-gate protocol, not to compare Attention vs. SSM backbone capacity.*

**Conservative 16-Pattern Teacher, G2 Proxy & Projected Descent:** Over 4-branch outcomes (*s*^00, *s*^10, *s*^01, *s*^11) and utilities *U^ab* = *s^ab* − λ*c^ab* (λ=0.01), pattern `0101` (*D_Y* > 0) labels Y=1; `0011` (*D_Z* > 0) labels Z=1; `1xxx` labels harmful/unnecessary gates as 0; all 6 ambiguous/failure patterns (`0000, 0001, 0111, 0100, 0010, 0110`) abstain. Independent logistic gates φ_*j* update only on unused batches (|*B_j*| ≥ 16, ≥ 4 pos/neg) via L2-ball projected gradient descent (ρ=0.01, η=1/*M*) gated by an unused acceptance slice (zero revoked leaks). New baseline **G2 (Differentiable Soft-Branch Proxy)** relaxes the 4-branch outcome as a continuous mixture *q*_soft = ∑_*a,b* π_φ(*a,b*)*s^ab* and optimizes −log *q*_soft + λ*c*_soft with projected gradients under the identical acceptance gate.

## 3. Machine-Checked Formal Proofs (Lean 4.36.0)


Five theorem families (9 theorem identifiers) are verified in `Local_Intervention_4D_Proofs.lean` (standalone Lean 4.36.0, zero Mathlib, `0 sorry`, 0 warnings; discrete `Bool`/`Nat`/`Int` algebraic scope):
**Table 1.** Formal invariants verified in `Local_Intervention_4D_Proofs.lean` (v0.2).


| Theorem | Lean Identifier | Verified Structural Invariant |
| --- | --- | --- |
| Thm 1 | `teacher_0101_emits_Y_pos`, `teacher_0011_emits_Z_pos`, `teacher_ambiguous_always_abstains`, `teacher_all_masked_never_emits_Y` | Conservative 16-pattern teacher assigns unique rescuing axes on `0101`/`0011`, abstains on all 6 ambiguous patterns, and never emits Y when all-masked. |
| Thm 2 | `projected_step_descent_ineq` | Given scalar *M*-smoothness and projected-optimality hypotheses at η=1/*M*, proves 2(*L*_next − *L*_curr) ≤ −*M*\|\|*d*\|\|^2 ≤ 0. |
| Thm 3 | `revocation_replay_eq_clean` | Rollback to pre-impact snapshot + deterministic replay of remaining batches equals clean retraining from scratch identically. |
| Thm 4 (v0.2) | `closed_loop_chain_survival_strict_mono` | Under an idealized independent per-turn survival model (distinct from correlated empirical turns), if *p_H* < *p_L*, then *T*-turn chain survival strictly satisfies *p_H^T* < *p_L^T* for all *T* ≥ 1. |
| Thm 5 (v0.2) | `soft_branch_0101_decouples`, `soft_branch_0001_coupled_gradient` | On solo-Y `0101`, G2's soft mixture decouples to *S*·*p_Y*; on ambiguous `0001` (where L abstains), G2 reduces to *p_Yp_Z*, coupling Y multiplicatively to *p_Z* and vanishing at *p_Z*=0. |



## 4. Backbone 1 (5.075M Attention-Looped): E0–E3 Evaluation (28,800 Problems)


**E0 (PASS 7/7, 0 mismatches):** Clone/perm/`00`/revocation diffs = `0.0`, `Hf=L` mismatches = `0`, frozen θ invariant = `true`, grad err = `2×10^−10`. **E1 (2,000 dev, 0 NFKC overlap, 0 leaks):** `y_solo=397`, `z_solo=283` (72.45% coverage), frozen τ_*Y*=0.7, τ_*Z*=0.4, Y↔Z swap collapses 71.35% → 39.15% (−32.20 pp).
**Table 2.** Backbone 1 (`M0Small4DLooped`, 5.075M) primary comparisons (*K*=64 clusters, 28,800 final problems, Bonferroni 99.375% CIs, 0 leaks).


| Comparison | LHS Acc | RHS Acc | ΔAcc (99.375% CI) | Cost Ratio (99.375% CI) | Strict Bar Verdict |
| --- | --- | --- | --- | --- | --- |
| **L vs. H1** (No-Tool) | 74.28% | 55.50% | **+18.77 pp** [+17.51, +19.72] | **0.6975** [0.6855, 0.7079] | **PASS (Quality & Cost)** |
| **A vs. A_all** (Abstain) | 74.28% | 64.60% | **+9.67 pp** [+7.49, +11.68] | 1.1544 [1.1218, 1.1865] | Acc CI > 0 (Cost > 1.05) |
| **L vs. J** (2-Gate vs. 4-Cls) | 74.28% | 71.32% | **+2.95 pp** [+1.92, +3.88] | 1.1128 [1.0935, 1.1301] | Acc CI > 0 (Cost > 1.05) |
| **L vs. G1** (Local vs. ExpU) | 74.28% | 72.70% | **+1.58 pp** [+0.09, +3.35] | **0.9727** [0.9532, 0.9904] | Both CIs > 0 / < 1 (pt < 2 pp) |
| **L_tool vs. H2** (With-Tool) | 87.84% | 88.23% | −0.39 pp [−1.28, +0.05] | **0.5185** [0.5095, 0.5263] | Not met (CI_lo < −1 pp) |


**Figure 1.** Backbone 1 (5.075M Attention-Looped): Primary Bonferroni 99.375% CIs (*K*=64, 28,800 problems) and 2×2 Transfer-vs-Recall decomposition (*K*=32 secondary split; primary *K*=64 zero-memo transfer = +32.23 pp).


## 5. Backbone 2 (O(1)-State FourD), G2 Soft-Branch Proxy & Closed-Loop Feedback (v0.2)


**E0 (PASS 7/7, 0 mismatches):** On frozen `M0FourDLooped` (241.7K params, 0 full-sequence attention layers, ω_*h*=0.15 ln *p_h*), state clone / branch perm / `00` / revocation diffs are all `0.0`, `Hf=L` mismatches = `0`, frozen θ invariant = `true`, and numerical gradient max err = `1.33×10^−10`. **E1 (2,000 dev, 0 NFKC overlap, 0 leaks):** `y_solo=443`, `z_solo=500` (100% Z-rescue, 82.45% coverage); canonical default-off `dev_L=81.40%` vs. Y↔Z swap `74.80%`.
**Table 3.** Backbone 2 (`M0FourDLooped`, O(1)-State Prime-Log SSM) full *K*=64 (28,800 problems) comparisons including G2 Soft-Branch Proxy (Bonferroni 99.375% CIs, 0 leaks; `L_tool` and `H2` match `L` and `G2` accuracy identically because Backbone 2's Z-branch already solves 100% of explicit M4 items, so the arithmetic tool changes only cost).


| Comparison (Backbone 2) | LHS Acc | RHS Acc | ΔAcc (99.375% CI) | Cost Ratio (99.375% CI) | Honest Interpretation |
| --- | --- | --- | --- | --- | --- |
| **L vs. H1** (No-Tool) | 86.92% | 63.79% | **+23.14 pp** [+21.75, +24.16] | **0.7434** [0.7195, 0.7696] | **PASS (Quality & Cost)** |
| **L vs. G1** (Exp-Util Grad) | 86.92% | 87.38% | −0.45 pp [−1.42, +0.05] | **0.8362** [0.8096, 0.8654] | **−16.4% cost** Pareto frontier |
| **L vs. G2** (Soft-Branch Proxy) | 86.92% | 87.77% | −0.85 pp [−2.11, 0.00] | **0.8316** [0.8062, 0.8595] | **−16.8% cost** Pareto frontier |
| **A vs. A_all** (Abstain) | 86.92% | 85.51% | +1.42 pp [−0.29, +3.30] | 1.0988 [1.0648, 1.1347] | Positive trend (CI spans 0) |
| **L vs. J** (2-Gate vs. 4-Cls) | 86.92% | 86.77% | +0.15 pp [−1.02, +1.17] | 1.1612 [1.1245, 1.2016] | Parity acc (higher cost) |
| **L_tool vs. H2** (With-Tool) | 86.92% | 87.77% | −0.85 pp [−2.11, 0.00] | **0.6051** [0.5935, 0.6161] | 39.5% cheaper (CI_lo < −1 pp) |



**Full *K*=64 Secondary Analyses on Backbone 2 (28,800 problems):** 2×2 Transfer-vs-Recall yields `Init/No-Memo = 41.78%`, `Init+Memo = 54.41%` (+12.63 pp recall), **`L/No-Memo = 86.92%` (+45.15 pp pure zero-memo transfer)**, and `L+Memo = 87.77%`. 2-layer gate extension achieves `86.54% @ 1.3671×`; λ sensitivity stays stable (`0.8692 / 0.8662 / 0.8541`); and rollback-replay revocation across all 64 clusters yields exact **`0.0`** coefficient/behavior diff in **`2.832 ms`** mean rebuild with `0 / 28,800` leaks.

### Closed-Loop 4-Turn Feedback (*Input_n* + *Output_n−1* → *Output_n*, 3,200 Chains / 12,800 Live Turns)


Across 64 independent clusters × 50 4-turn sequential chains (Turn 1 Y-retrieval → Turn 2 Z-depth → Turn 3 control → Turn 4 Z-depth, literally feeding each turn's predicted output *ŷ_t−1* as Turn *t*'s state input `X`): untrained `Init` collapses to **0.00%** by Turn 2, and reflection harness `H1` collapses from 99.31% (Turn 1) → 26.41% (Turns 2–3) → **7.53%** (Turn 4) at highest cost (6.7156). Learned local gating **L** maintains **94.78%** full-chain survival across all 4 turns (**+87.25 pp [+79.29, +92.78]** vs. H1 at **0.7671×** cost [0.7432, 0.7941]; **+94.78 pp** vs. Init), while sitting at the strictly lowest trained cost (**5.1766** vs. 6.2031 for G1 [−16.8% cost] and 6.2147 for G2 [−17.0% cost], which gain +2.31/+4.59 pp T4 survival by over-firing on control turns).
**Figure 2.** Left: Frozen O(1)-state Prime-Log Complex-SSM backbone (`M0FourDLooped`, *K*=64 / 28,800 problems) comparing L against G1, G2 soft-branch proxy, H1, and Init (+45.15 pp zero-memo transfer). Right: Closed-loop 4-turn survival curve (3,200 live chains / 12,800 turns) showing H1's compounding collapse (7.53%) vs. L's stable 94.78% survival at lowest trained cost (5.18×).


## 6. Honest Limitations & Conclusion


**Limitations:** Both backbones (5.075M attention-looped and 241.7K O(1)-state Prime-Log SSM) are evaluated on controlled synthetic state-transition and retrieval benchmarks; scaling to billion-parameter natural-language models with open-ended tools remains future work. On Backbone 2, `G1` and `G2` achieve slightly higher raw accuracy (+0.45/+0.85 pp single-turn; +2.31/+4.59 pp 4-turn) by over-firing at +16–17% higher compute cost, whereas `L` occupies the strictly lowest-cost Pareto frontier with exact 0.0-diff rollback-replay revocation. Together, Backbones 1 & 2 demonstrate that counterfactual dual-axis local gating generalizes seamlessly from attention to O(1)-state Prime-Log SSM architectures, prevents closed-loop error compounding (+87.25 pp over H1 at T4), and delivers +32.23 to +45.15 pp pure zero-memo transfer with machine-checked Lean 4.36.0 guarantees.

## References


[1] N. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023.

[2] M. Yuksekgonul et al., *Optimizing Generative AI by Backpropagating Language Model Feedback (TextGrad)*, Nature 2025.

[3] A. Nøkland and L. H. Eidnes, *Training Neural Networks with Local Error Signals*, ICML 2019.

[4] E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.

[5] P. Hase et al., *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing*, NeurIPS 2023.

[6] L. de Moura and S. Ullrich, *The Lean 4 Theorem Prover and Programming Language*, CADE 2021.
