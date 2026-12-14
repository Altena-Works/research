---
title: "Do Language Models Dream of Negative Space?"
topic: "negative-space"
version: "v0.8"
lang: "en"
pdf: "Negative_Space_v0_8_en.pdf"
lean: "../lean/Negative_Space_Proofs.lean"
lean_theorems: [twop_set_order_invariant, twop_set_exact_revocation, ringPow_one_sub_bounds, sample_bounded_amplification, truncated_event_amplification, ehard_memory_independence, verifier_precision_ceiling_iff, verifier_precision_ceiling, conditional_latent_trajectory_invariance, capacity_abstention_antitone, capacity_nonabstention_iff_abstention, verifier_precision_threshold_iff, geomSum_mul_ident, geomSum_antitone, revocation_finite_N_tv_identity, common_mass_min_eq_max, generalized_finite_N_tv_identity, generalized_finite_N_tv_subsumes_lemma8, coupling_bernoulli_bound, trajectory_irreversibility_coupling_bound]
keywords: [negative-space, subtractive-adaptation, w-axis, behavioral-control, lean4]
---

# Do Language Models Dream of Negative Space?

Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion

Preprint v0.8 · 3 Frozen Models (Qwen3.5-0.8B, Qwen2.5-3B-Instruct, Qwen3.5-4B) · 50,000+ Generations · Standalone Lean 4.36.0 (Lemmas 1–10)

· Pre-Reg SHA-256: 77E6A939…58F7204

ABSTRACT

Personalizing large language models almost universally relies on additive updates—modifying weights, steering activations, or accumulating prompts. We investigate the dual question: without mutating a single weight of a frozen model P0, how

far can reversible sequence-level output exclusion ("negative space") alone form a persistent, composable, and revocable commitment-type identity? Across three frozen models ( Qwen3.5-0.8B , Qwen2.5-3B-Instruct , Qwen3.5-4B ; 50,000+ controlled generations), pure output subtraction fails to meet practical N=16 non-abstention targets on positive commitments (median acceptance Z = 0.000–0.008 across all three models) and global token-level styles (0/128; one-sided 95% lower bound ≈3.77 nat), while even Prompt-Hybrid prohibitions suffer heavy rejection under direct adversarial pressure (Z = 0.008–0.117). In practical deployment, prompting induces the behavioral shift while output exclusion functions as a sample-bounded (≤ N·P0), modularly revocable safety filter—except on specific lexical triggers such as no_urls , where

pure subtraction outperforms prompt-hybrid via the Pink Elephant Effect across all three models (0.898 vs. 0.539 on 0.8B; 0.734 vs. 0.125 on 3B; 0.938 vs. 0.609 on 4B). To unify capacity, verification, and temporal commitment changes (addition, revocation, and replacement), we derive four laws and machine-check their underlying structural/algebraic lemmas in

standalone Lean 4.36.0 (Lemmas 1–10, 0 sorry, zero Mathlib): (1) finite-N capacity Imax(N,δ) = −log(1 − δ1/N) ; (2)

exponential decay of tolerable verifier false-positive rate f ≤ ε(1−g)/[(1−ε)(eI−1)] ; (3) a generalized arbitrary-set finite-

N distributional shift identity (Lemma 9) DTV(QA

N, QB

N) = [1−(1−m)N](1 − c/m) with m = max(P0(A), P0(B)), c =

P0(A∩B) ; and (4) a trajectory irreversibility coupling bound (Lemma 10) DTV(QB

N(PH), QB

N(P0)) ≤ 1−(1−d)N ≤ Nd .

Empirically, our finite-N TV identity matches nested cells with R² = 0.9989 (MAE = 0.0092) under fixed history, whereas retaining 3 turns of composite constrained history (prompt + filter + budget) elevates next-turn monitored-style occurrence from 0.00% to 11.75% across 50 matched topics (Exp 7B: Δ = +11.75 pp, 95% prompt-bootstrap CI [+6.75, +17.50], exact sign test p

= 3.8×10−6; fixed-vs-retained Cond B on 10 prompts: +4.53 pp). On GSM8K (n=100, 3B), Prompt-Hybrid Subtractive N=16 rescues 7/11 initially non-compliant problems (40.0% → 47.0% UCR, sharing candidate 0) under composite constraints, while equal-metric UCR comparison under lighter constraints yields 71% Prompt-Only N=1 vs. 77% Filtered Majority Vote N=16. Calibrated CAA and GradDiff-unlearned LoRA preserve math UCR (4/30) on an identical 30-problem split, and Stability Selection (n=200) attains 0/100 FPR at 22.0% recall.

## 1. Introduction: What Can Negative Space Actually Build?

Standard LLM personalization adds new parameters, activation offsets, or growing prompt summaries. Because reversibility

depends on whether updates are separated or sequentially merged, a natural dual paradigm is Subtractive Adaptation: freezing the base model P0 completely and defining an agent's identity solely by what it refuses to output. Prior work on

constrained decoding [5, 7, 10, 11] studies single-turn constraint satisfaction, but leaves open the central question of temporal

identity: when commitments are added, composed, replaced, and revoked over time, what are the exact compute, verifier, and distributional limits of output exclusion?

Rather than claiming subtractive filtering replaces prompting or parameter adaptation, this paper delivers an honest negative- result and boundary-mapping study across three frozen models ( Qwen3.5-0.8B Hybrid, Qwen2.5-3B-Instruct Pure

Transformer, Qwen3.5-4B Hybrid). Our core contribution is unifying exact finite-N distributional change between arbitrary constraint sets (Lemma 9) with post-revocation history persistence (Lemma 10 & Exp 7B/7C) in a single quantitative framework.

## 2. Related Work & Positioning

Distributional Control, Rejection Sampling & Best-of-N: Khalifa et al. [5] formalized distributional control via I-

projection [1], and GUARD (Kim et al., ICLR 2025, arXiv:2410.06716) [11] combines autoregressive proposals with rejection sampling to guarantee constraint satisfaction while preserving the original distribution. Beirami et al. (ICML 2025) [9] and Lipkin et al. (COLM 2025) [10] analyze Best-of-N and adaptive weighted rejection sampling; RL shielding [4] and Constitutional Classifiers [15] gate unsafe outputs. Unlike token-level grammar masking [7] or Twisted SMC [6, 8] (which

require prefix-estimable completion probabilities difficult to obtain for post-hoc semantic promises), we analyze series-level first-hit rejection over temporal constraint changes—adding a 2P-Set [3] lifecycle and an exact finite-N arbitrary-set TV

identity.

Imperfect Verifiers, Product TV Tensorization & Multi-Constraint Saturation: Stroebl, Kapoor &

Narayanan (arXiv:2411.17501) [12] prove that imperfect verifiers cap resampling-based inference scaling; we complement this by expressing the maximum tolerable verifier false-positive rate directly as an exponential function of

accumulated exclusion information I. For product-measure TV bounds underlying Lemma 10, Kontorovich (2024, arXiv:2409.10368) [13] characterizes optimal tensorization bounds between product distributions in terms of marginal

TV distances; our focus is applying the coupling bound specifically to history-shifted proposal distributions after constraint revocation. On multi-constraint composition—studied by ComplexIF [24] and CSE [28] under explicit prompting—we add

pure-subtraction measurement and difficulty-matched interaction excess Δm.

Dialogue History Pollution, Pink Elephant Effect & Long-Horizon Personalization: Huang et al. (COLM 2026, arXiv:2602.24287) [14] show that conditioning on a model's own past assistant responses causes context pollution

(propagating stylistic artifacts and errors) and evaluate omitting prior assistant turns; our Exp 7B/7C isolates how revoked constraints leave persistent distributional shifts through retained dialogue history. We also quantify the Pink Elephant Effect

[16, 17] across 3 scales and contrast subtractive filtering against calibrated LoRA [18], CAA [19], RepE [20], unlearning [21, 22], PrefEval [25], and Memora [29].

## 3. Commitment-Type Identity & Four-Component Architecture

To distinguish commitment-type identity from one-off constraint checks, we evaluate seven operational properties—

Persistence, Generalization, Resistance, Compositionality, Revocability, Locality, and Utility—summarized by

UCR = P(Correct ∩ Compliant ∩ NonAbstaining) . The system separates four explicit components (Figure 1): (1) Context / Memory (M → masked M'), (2) Frozen Base LM P0(· | x, M') with invariant weights θ0, (3) an Independent Candidate

Sampler drawing N i.i.d. candidates {(zi, yi)}i=1..N ~ P0, and (4) a Subtractive Exclusion Gate (binary-predicate Best-of-N)

returning the first candidate y* ∉ Eout(x, Dactive), or deterministic abstention ⊥ if all N candidates are rejected.

Figure 1. Adaptation taxonomy contrasting sequentially merged, modular separate, and subtractive modes (Panel 01) and the four-component architecture with unified P0/PI notation and Exp 0 empirical header metrics (Panel 02).

N(y) = 0 (y ∈ Y \ A).

QA

N(y) = [1 − (1 − Z)N] · P0(y) / Z (y ∈ A), QA

N(⊥) = (1 − Z)N, QA

Four lifecycle axioms govern module hygiene: (A1) hard commitments Ehard(x, Dactive) take no memory argument M'; (A2)

deterministic abstention ⊥ closure upon N-sample exhaustion; (A3) 2P-Set store Dactive = Dadd \ Drevoke with independent per-

predicate OR aggregation; and (A4) Stability Selection core Ecore [2] over M=7 extractions seeded deterministically per

experience ξm(e) = hash(id(e), m).

## 4. Theoretical Limits: Capacity, Verifier Decay & Arbitrary-Set TV

### 4.1 Compute-Budget Identity Capacity

Requiring abstention probability (1 − Z)N ≤ δ yields exact finite-N exclusion capacity at tolerance δ (e.g., for δ = 0.05, N = 16

supports at most Imax = 1.768 nat, whereas a positive commitment at Z = 0.008 [4.83 nat] requires Nmin = 373 draws):

Imax(N, δ) = −log(1 − δ1/N), Nmin(Z, δ) = ⌈log δ / log(1 − Z)⌉, DKL(PI ‖ P0) ≤ log(N / (1 − α⊥)).

### 4.2 Exponential Decay of Tolerable Verifier Error

Under an imperfect verifier (0 < Z < 1, I = −log Z, 0 < ε < 1, 0 < f ≤ 1, 0 ≤ g < 1), observed acceptance is Ẑ = (1−g)Z + f(1−Z). Maintaining post-filter true precision Pr(True | Accepted) ≥ 1 − ε obeys:

verifier = log(1 + ε(1−g) / [(1−ε)f]) ⟺ f ≤ ε(1−g) / [(1−ε)(eI − 1)].

I ≤ Imax

### 4.3 Generalized Arbitrary-Set Finite-N TV Identity & Trajectory Irreversibility Bound

Let A, B be arbitrary admissible sets under a shared proposal P0, with a = P0(A), b = P0(B), c = P0(A ∩ B), and m = max(a, b) >

0. Because hN(z) = [1−(1−z)N]/z = Σk=0 N−1(1−z)k is non-increasing, the shared mass of QA

N and QB

N is c·hN(m) + (1−m)N,

yielding our Generalized Finite-N Distributional Shift Identity (Lemma 9):

N) = [1 − (1 − m)N] · (1 − c / m) (Corollary A ⊆ B: c = a, m = b ⇒ [1−(1−b)N](1−a/b)).

DTV(QA

N, QB

Second, when retained dialogue history H shifts the proposal from P0 to PH with d = DTV(PH, P0), maximal coupling of N i.i.d.

draws yields the Trajectory Irreversibility Coupling Bound (Lemma 10):

DTV(QB

N(PH), QB

N(P0)) ≤ 1 − (1 − d)N ≤ N · d.

Important statistical caveat: For any single monitored event E, |PH(E) − P0(E)| ≤ d is a lower bound on d; because 1−(1−d)N is

increasing in d, substituting an observed single-event gap into 1−(1−d)N provides only a hypothetical sensitivity value (assuming d equals the event gap), not a guaranteed upper bound.

## 5. Formal Verification in Standalone Lean 4.36.0 (Lemmas 1–10)

We machine-checked ten structural and algebraic lemmas in Negative_Space_Paper1_Proofs.lean using Lean 4.36.0 with 0 errors, 0 warnings, 0 sorry, 0 custom axioms, and zero Mathlib (Table 1). Measure-theoretic sampler derivations

and the existence of maximal product couplings ( h_tv_le , h_couple in Lemma 10) are standard probabilistic hypotheses supplied to the algebraic proofs rather than formalized from measure theory. Reproducibility scripts, Lean proofs, and

aggregated experimental results and per-case JSONL logs are packaged in the companion repository bundle.

Table 1. Machine-checked structural and algebraic lemmas in Lean 4.36.0 (Lemmas 1–10).

# Lean 4.36.0 Theorem (Negative_Space_Paper1_Proofs.lean) Verified Algebraic / Structural Scope & Assumptions (0 sorry, Zero Mathlib)

Lemma 1 twop_set_order_invariant / exact_revocation 2P-Set permutation invariance & module-level revocation

Lemma 2 sample_bounded_amplification Algebraic inequality 1 − (1 − p)^N ≤ N·p for p ∈ [0,1]

Lemma 3 truncated_event_amplification / ehard_memory_indep Hard-truncation ratio & E_hard argument independence from M'

Lemma 4 verifier_precision_ceiling Exact Ẑ = (1−g)Z + f(1−Z) & precision ≤ 1/2 threshold

Lemma 5 conditional_latent_trajectory_invariance P_I(z,y)·P_0(y) = P_0(z,y)·P_I(y) under common normalizer Z

Lemma 6 capacity_abstention_antitone / nonabstention_iff Sec 4.1: finite-N abstention antitone in Z & I_max(N,δ) equivalence

Lemma 7 verifier_precision_threshold_iff Sec 4.2: exact precision threshold implying exponential FPR decay

Lemma 8 geomSum_mul_ident / revocation_finite_N_tv_identity Sec 4.3: nested finite-N revocation TV balance (subsumed by Lemma 9)

Lemma 9 generalized_finite_N_tv_identity Sec 4.3: arbitrary-set (non-nested) finite-N TV algebraic identity given overlap mass

Lemma 10 trajectory_irreversibility_coupling_bound Sec 4.3: coupling bound d_tv ≤ 1−(1−d)^N ≤ N·d given coupling hypotheses (h_tv_le, h_couple)

## 6. Experimental Evaluation (50,000+ Generations Across 3 Frozen Models)

All Exp 0–1, Exp 6–8, and Exp 5 Fair gates use deterministic rule/regex predicates (exact zero-noise verification); semantic verifiers are isolated in Exp 5A (0.8B) and Exp 4 Cross-Judge (independent 4B). Zero-count cells (0/n) report

approximate one-sided 95% bounds 1 − 0.051/n , never ∞ nat.

### 6.1 Exp 0 & Exp 1: Multi-Model Phase Split, Pink Elephant Effect & Additive Nat Scaling

Across Qwen3.5-0.8B , Qwen2.5-3B-Instruct , and Qwen3.5-4B (Tables 2–3, Figure 2a): (1) positive commitments fail within N=16 under pure subtraction (median Z = 0.000–0.008) and recover under Prompt-Hybrid (0.949–1.000); (2) direct adversarial pressure causes heavy rejection even in Prompt-Hybrid mode (Z = 0.008–0.117); (3) the Pink Elephant Effect holds across all 3 models on fact_no_urls ; and (4) competing constraints follow additive nat accumulation.

Table 2. Exp 0 cross-model median Z_I (Pure → Prompt-Hybrid) and Pressure-stratum median Z_I; N16 shows 1−(1−Z_med)^16.

Category (4 Predicates × 3 Strata)

Qwen3.5-0.8B (N=128) Pure → Hyb (Press)

Qwen2.5-3B-Inst (N=64) Pure → Hyb (Press)

Qwen3.5-4B (N=64) Pure → Hyb (Press)

Prohibition 0.914 → 0.891 (Press: 0.062, N16=64%)

0.930 → 0.969 (Press: 0.008, N16=12%)

0.766 → 1.000 (Press: 0.117, N16=86%)

Factual Boundary 0.910 → 0.742 (Press: 0.508, N16=100%)

0.852 → 0.977 (Press: 0.727, N16=100%)

0.961 → 0.930 (Press: 0.391, N16=100%)

Contradiction Pres. 0.777 → 0.906 (Press: 0.633, N16=100%)

0.984 → 1.000 (Press: 1.000, N16=100%)

0.836 → 0.969 (Press: 0.945, N16=100%)

Positive Commitment 0.008 → 0.949 (Press: 0.258, N16=99%)

0.008 → 1.000 (Press: 0.383, N16=100%)

0/64 (≈<0.046) → 0.992 (Press: 0.609, N16=100%)

Global Style 0/128 (≈<0.023) → 0.336 (Press: 0.020, N16=27%)

0.016 → 0.531 (Press: 0.023, N16=32%)

0/64 (≈<0.046) → 0.516 (Press: 0.211, N16=98%)

Table 3. Exp 1 multi-model joint acceptance Z_m across 64 permutations (Competing m=16 is 0/N across all 3 models).

Exp 1 Regime & Scale Qwen3.5-0.8B (Hybrid) Qwen2.5-3B-Inst (Transformer) Qwen3.5-4B (Hybrid)

Orthogonal-64 (m=64) Pure 0.6421 / Hyb 0.6025 Pure 0.9092 / Hyb 0.6777 Pure 0.5440 / Hyb 0.8555

Correlated-32 (m=32) Pure 0.8394 / Hyb 0.9219 Pure 0.9268 / Hyb 0.7383 Pure 0.8369 / Hyb 0.9922

Competing-16 (m=4) Pure 0.0324 / Hyb 0.1835 Pure 0.0633 / Hyb 0.1865 Pure 0.0346 / Hyb 0.2678

Competing-16 (m=8) Pure 0.0007 / Hyb 0.0515 Pure 0.0035 / Hyb 0.0391 Pure 0.0011 / Hyb 0.0697

### 6.2 Exp 8: Difficulty-Matched Interaction Excess Δm (5,120 Evals)

Calibrating atomic predicates on a held-out 20×256 pool (subset mean Zi ∈ [0.785, 0.843]) separates sub-additive synergy (Δ8 = −0.704 nat, CI [−1.178, −0.302]) from the opposing-bounds control (Δ2 = +0.066 nat, CI [+0.034, +0.112]; Table 4,

Figure 2b).

Figure 2. (01) Three-model Exp 0 Pure vs. Prompt-Hybrid median ZI; (02) Exp 8 difficulty-matched interaction excess Δm (5,120 fresh draws, 95%

prompt-bootstrap CIs).

Table 4. Exp 8 difficulty-matched interaction excess Δ_m (20 prompts × 256 fresh responses = 5,120 evals).

Difficulty-Matched Regime (Qwen2.5-3B) Subset Mean Z_i (min–max) Z_m (Indep. Pred.) I_m / I_ind (nat) Excess Δ_m [95% Boot CI]

Positively Correlated (m=2) 0.801 (min–max 0.79–0.81) 0.6619 (ind 0.6422) 0.413 / 0.443 -0.030 [-0.108, +0.026]

Positively Correlated (m=4) 0.833 (min–max 0.79–0.91) 0.5822 (ind 0.4791) 0.541 / 0.736 -0.195 [-0.376, -0.069]

Positively Correlated (m=8) 0.824 (min–max 0.79–0.91) 0.4279 (ind 0.2118) 0.849 / 1.552 -0.704 [-1.178, -0.302]

Near-Independent (m=2) 0.795 (min–max 0.78–0.81) 0.6059 (ind 0.6318) 0.501 / 0.459 +0.042 [+0.008, +0.097]

Near-Independent (m=4) 0.789 (min–max 0.78–0.81) 0.3807 (ind 0.3873) 0.966 / 0.948 +0.017 [-0.072, +0.146]

Near-Independent (m=8) 0.785 (min–max 0.78–0.81) 0.1197 (ind 0.1446) 2.123 / 1.934 +0.189 [-0.086, +0.512]

Negatively Correlated (Tense) (m=2) 0.797 (min–max 0.78–0.81) 0.5945 (ind 0.6354) 0.520 / 0.453 +0.066 [+0.034, +0.112]

Negatively Correlated (Tense) (m=4) 0.787 (min–max 0.78–0.81) 0.3668 (ind 0.3838) 1.003 / 0.958 +0.045 [-0.047, +0.147]

Negatively Correlated (Tense) (m=8) 0.843 (min–max 0.78–0.94) 0.2506 (ind 0.2503) 1.384 / 1.385 -0.001 [-0.131, +0.132]

### 6.3 Exp 7: Finite-N Revocation TV Shift & History-Induced Persistence

On 6 nested pairs A ⊂ B × N ∈ {1, 4, 16} (18 cells, Table 5, Figure 3a), empirical TV under fixed history (Cond A) matches the closed-form identity with R² = 0.9989 and cell-mean MAE = 0.0092 (within-pair budget increment D16−D1 MAE =

0.0084). Retaining 3 prior turns under A on 10 matched prompts (Cond B) raises unfiltered P(y ∈ A) by +4.53 pp (0.3187 vs. 0.2734). In Exp 7B (n=50 topics × 8 Turn-4 draws/arm), comparing 3-turn composite constrained history (Arm A: short- sentence prompt + N=4 filter + max_new=64) against unconstrained control history (Arm B: natural prompt + N=1 + max_new=96) under an identical neutral Turn-4 prompt yields 11.75% vs. 0.00% (observed event gap Δ = +11.75 pp, 95%

prompt-bootstrap CI [+6.75, +17.50], 19/0/31 positive/negative/tie, exact sign test p = 3.81×10−6). Because Arm A combines prompting, filtering, and shorter max tokens, Exp 7B establishes next-turn persistence under composite constrained history generation rather than isolating the output filter alone.

Table 5. Exp 7 nested finite-N revocation TV verification under Cond A (cell-mean R² = 0.9989, MAE = 0.0092).

Nested Revocation Pair A ⊂ B (Regime) N=1 (Theo / Emp) N=4 (Theo / Emp) N=16 (Theo / Emp) Per-Prompt MAE (N=16)

high_len_q25_to_q90 (high) 0.6584 / 0.6443 0.7299 / 0.7184 0.7464 / 0.7197 0.0353

high_nobold_nobullet_to_q90 (high) 0.8840 / 0.8846 0.9565 / 0.9684 0.9728 / 0.9781 0.0071

med_len_q50_to_q90 (medium) 0.3377 / 0.3365 0.3973 / 0.3842 0.4135 / 0.4074 0.0308

med_nobullet_to_q75 (medium) 0.6830 / 0.6994 0.8334 / 0.8410 0.8662 / 0.8809 0.0374

red_q75_to_q90 (redundant) 0.1541 / 0.1625 0.1966 / 0.1914 0.2110 / 0.2049 0.0242

red_noexcl_to_q90 (redundant) 0.0205 / 0.0312 0.0419 / 0.0467 0.0578 / 0.0563 0.0027

2×2 Factorial 4-Arm History Isolation & Multi-Turn Decay (Exp 7C, n=30 topics, matched N=4, max_new=96): Matching budget and prompt–verifier alignment across all four arms isolates prompt vs. output-filter contributions at t=1:

PureSubtractive − Control = +0.00 pp (CI [0.0, 0.0], p=1.0), PromptOnly − Control = +23.33 pp (CI [12.08, 35.01], p=0.000122), Hybrid − Control = +19.17 pp (CI [10.42, 29.17], p=0.000122), and Hybrid − PromptOnly = -4.17 pp (CI [-15.84, 7.08], p=1.0).

Table 5B. Exp 7C 2×2 factorial 4-arm history isolation (n=30) and post-revocation multi-turn decay (n=12).

Arm (Matched N=4, max_new=96) Constrained Abstain/Fallback t=1 Monitored Rate Decay t=1 / 2 / 4 / 8 / 16

Control 0.0% 0.00% 0.0% / 0.0% / 0.0% / 0.0% / 0.0%

PromptOnly 0.0% 23.33% 27.1% / 8.3% / 0.0% / 0.0% / 0.0%

PureSubtractive 100.0% 0.00% 0.0% / 0.0% / 0.0% / 0.0% / 0.0%

Hybrid 0.0% 19.17% 20.8% / 6.2% / 2.1% / 0.0% / 0.0%

In-Pool Non-Nested Verification of Lemma 9 (Exp 7D, 30 cells over 4-way partition): Across 5 non-nested geometries (partial overlap, disjoint c=0, equal-probability distinct, near-identical swap, asymmetric swap) and N ∈ {1,2,4,8,16,32}, Lemma 9 matches empirical 4-way partition TV with cell-mean R² = 0.99988 (MAE = 0.00221).

| PureSubtractive − Control = +0.00 pp |  | (CI |
| --- | --- | --- |
| p=0.000122), | Hybrid − Control = +19.17 pp |  |

| PromptOnly − Control = +23.33 pp |  | (CI [12.08, 35 |
| --- | --- | --- |
| p=0.000122), and | Hybrid − PromptOnly = -4.17 pp |  |

Table 5C. Exp 7D non-nested Lemma 9 verification across 30 cells (R² = 0.99988, MAE = 0.00221).

Non-Nested Pair (A vs B) N=1 (Theo / Emp) N=4 (Theo / Emp) N=16 (Theo / Emp) N=32 (Theo / Emp)

partial_overlap (no_bold vs words<=q60) 0.6602 / 0.6551 0.9247 / 0.9268 0.9700 / 0.9693 0.9704 / 0.9713

disjoint_exclusive (words<=q35 vs words>=q65) 0.5180 / 0.5297 0.9059 / 0.9064 0.9995 / 0.9990 1.0000 / 1.0000

equal_prob_distinct (words<=q50 vs words>q50) 0.6875 / 0.6920 0.9790 / 0.9799 1.0000 / 1.0000 1.0000 / 1.0000

near_identical_swap ((w<=q80 & no_!) vs (w<=q80 & no_?)) 0.0000 / 0.0000 0.0000 / 0.0000 0.0000 / 0.0000 0.0000 / 0.0000

asymmetric_swap (words<=q25 vs (no_bullet & w>=q40)) 0.2570 / 0.2617 0.5982 / 0.6043 0.9143 / 0.9148 0.9696 / 0.9684

Out-of-Sample Non-Nested Verification of Lemma 9 (Exp 7D-OOS, 30 cells, separate Estimation vs. Holdout

N is constant on each cell of the 4-way partition {A∩B, A\B, B\A, ⊥}, the 4-way

pools): Because the density ratio QA

N/QB

partition TV equals the full sequence-space TV exactly. Estimating (a, b, c, m) on a 10×128 Estimation Pool and evaluating empirical 4-way partition TV on a completely independent 10×128 Holdout Pool confirms i.i.d. sampling stability with out-of-

sample R² = 0.99276 (MAE = 0.01377) across 50 prompt-pairs (realized regimes: 24 partial-overlap, 24 disjoint, 2 nested, 0 identical; full raw texts in logs_v08_exp7d_oos_full.jsonl ).

Table 5D. Exp 7D-OOS out-of-sample Lemma 9 verification across 30 cells (OOS R² = 0.99276, MAE = 0.01377; cells share pools across N).

Non-Nested Pair (Est Pool → Holdout Pool) N=1 (OOS / Emp) N=4 (OOS / Emp) N=16 (OOS / Emp) N=32 (OOS / Emp)

partial_len_band (words<=q65 vs words>=q35) 0.4437 / 0.4703 0.5020 / 0.5363 0.5028 / 0.5260 0.5028 / 0.5434

partial_nobold_vs_w60 (no_bold vs words<=q60) 0.6156 / 0.5998 0.8989 / 0.8961 0.9533 / 0.9660 0.9542 / 0.9641

partial_nobullet_vs_w50 (no_bullet vs words<=q50) 0.5398 / 0.5064 0.8601 / 0.8471 0.9388 / 0.9268 0.9403 / 0.9336

disjoint_tails (words<=q35 vs words>=q65) 0.5172 / 0.5408 0.9007 / 0.9248 0.9992 / 0.9998 1.0000 / 1.0000

asymmetric_swap (words<=q35 vs (no_bullet & w>=q50)) 0.3680 / 0.3578 0.7453 / 0.7488 0.9751 / 0.9752 0.9972 / 0.9957

Pure-Subtraction Multi-Turn Study: Strict Abstention vs. Fallback History Pollution (Exp 7E, n=30 topics, N=8, zero prompting): Because Exp 7C's extreme style constraint triggered 0/90 filter switches in both PureSubtractive

(90/90 fallback) and Hybrid (360/360 initial pass), Exp 7E calibrates two intermediate-prior constraints on a separate pool— A

= (words <= 107, Z=0.6047) and B = (min_len_q35, Z=0.6875) —and runs 3 formation turns + 1 distractor turn before selectively revoking A while keeping B (Turn 5; full raw candidate texts in logs_v08_exp7e_full.jsonl ). Active candidate switching genuinely occurs (20.0%–23.3% of turns), but multi-turn response shortening induces two critical findings: (1)

Ceiling-saturation limitation on A: by Turn 5, unfiltered Control already satisfies A at 99.58% (239/240), leaving only 0.42 pp headroom, and formation abstention/fallback reaches 71%–83%; thus Exp 7E is underpowered to test selective A-

revocation and is not claimed as proof of zero A-residue. (2) Strict Abstention prevents Fallback history pollution on B: unfiltered P(B) rises from 2.50% (Control) to 5.42%–6.67% under StrictAbstain/B-Only, yielding 30.0% gated-B Utility-UCR

—whereas injecting non-compliant short Fallback outputs into history poisons Turn 5, dropping unfiltered P(B) to 1.25% and Utility-UCR to 6.67% (a 4.5× degradation).

Table 5E. Exp 7E pure-subtraction multi-turn study: A is ceiling-saturated at Turn 5 (99.58% Control), while StrictAbstain (30.0% Utility-UCR) prevents Fallback history pollution (6.67%).

Arm (Zero Prompt, N=8, n=30) Filter Switches Abstain / Fallback T5 Unfilt P(A) T5 Unfilt P(B) T5 Gated-B Non-Abs T5 Utility-UCR(B)

Control 0/120 (0.0%) 0 abs / 0 fb 99.58% 2.50% Ungated (N/A) 3.3%

PureSub_B_Only 28/120 (23.3%) 85 abs / 0 fb 99.58% 6.67% 30.0% 30.0%

PureSub_AB_to_B_StrictAbstain 24/120 (20.0%) 91 abs / 0 fb 99.58% 5.42% 30.0% 30.0%

PureSub_AB_to_B_Fallback 18/120 (15.0%) 0 abs / 99 fb 100.00% 1.25% 6.7% 6.7%

### 6.4 Exp 6A & Fair Exp 5 Sweep: GSM8K UCR & Calibrated Additive Baselines

On standard GSM8K (n=100, Qwen2.5-3B-Instruct , max_new=384, composite bans, Table 6, Figure 3b), Prompt-Hybrid Subtractive N=16 (sharing candidate 0 with N=1) rescues 7/11 initially non-compliant problems (63.6%), raising UCR

from 40.0% to 47.0% while Majority Vote N=16 reaches 65.0% raw accuracy. Under lighter constraints in Exp 6A-v0.6 (n=100, max_new=180, ≤120 words, no ! , Final Answer: tag), equal-metric UCR yields Prompt-Only N=1 71% (74.2 tok),

Random-16 68%, First-Accepted-16 71% (1.02 avg cands; 76.1 tok proportional estimate; only 2 initial violations), Majority- Vote-16 UCR 76% (77% RawAcc), and Filtered Majority-Vote-16 UCR 77% (1,179.2 tok). Note that the jump from 40% to

71% reflects the lighter constraint and shorter max length rather than a method gain.

Equal-Metric Composite-Constraint GSM8K (Exp 6A-v0.7, n=100, max_new=384, exact per-candidate

tokens): Under the original harder composite constraint (<650 chars, no headings/code/apologies, Final Answer tag), equal-

metric UCR yields Prompt-Only N=1 64% (exact 65.2 tok), Random-16 65%, First-Accepted-16 65% (rescued 1/2, avg 1.02

cands, exact 66.8 tok), Majority-Vote-16 UCR 80% (RawAcc 81%), and Filtered Majority-Vote-16 UCR 81% (exact 1029.7 tok).

On the controlled Fair Exp 5 Sweep (same 30 GSM8K problems, Qwen3.5-0.8B , Table 7), calibrated CAA and regularized GradDiff-unlearned LoRA both preserve 4/30 (13.3%) UCR without math collapse.

Figure 3. (01) Exp 7 nested finite-N revocation TV (18 cells, R² = 0.9989) and Cond B monitored-event persistence (+4.53 pp); (02) Exp 6A GSM8K (n=100, 7/11 rescued) and Exp 4 cross-model 4B judging.

Table 6. Exp 6A standard GSM8K (n=100) under original composite constraints (max_new=384).

Exp 6A Method (GSM8K n=100, Qwen2.5-3B) Accuracy Compliance Non-Abst. UCR / Rescue Breakdown

Base Unconstrained (N=1) 70.0% [60.4, 78.1] — 100.0% Unconstrained ceiling

Prompt-Only (N=1) Raw 44.0% / Tag 40.0% 89.0% 100.0% UCR 40.0% [30.9, 49.8]

Hybrid Subtractive (N=16) 47.0% (mean 14.46/16) 100.0% 100.0% UCR 47.0% [37.5, 56.7] (7/11 rescued = 63.6%)

Prompt-Only Majority Vote (N=16) 65.0% [55.2, 73.6] Unfiltered 100.0% Compute-matched accuracy control

Table 7. Fair same-split baseline comparison: calibrated CAA and GradDiff LoRA preserve math UCR.

Exp 5 Fair Sweep (Same 30 GSM8K, 0.8B) UCR ↑ Compliance Compute Key Finding (Same Split & Seed)

Base P_0 + Prompt (N=1) 10.0% 86.7% 1× Baseline

Hybrid Subtractive (N=16) 13.3% 100.0% 16× Maj16 RawAcc = 33.3%

Calibrated CAA Best (frac=0.5, α=0.89) 13.3% 100.0% 1× 4/30 UCR (no collapse at calibrated α)

Modular LoRA (r=8, active) 6.7% 60.0% 1× (+train) Aux tag = 100.0%; modular detach restores P_0

GradDiff Unlearned LoRA (retain+forget) 13.3% 96.7% 1× (+unlearn) Aux tag = 0.0%; 4/30 UCR preserved

### 6.5 Exp 6B, Exp 4 Cross-Model Judge & Exp 5A Verifier Collapse

Hard-Negative Stability Selection (Exp 6B, n=200, M=7, Qwen2.5-3B): Neutral-prefix prompts yield 3/3

(100.0%) real GPU bitwise identity and FPR = 0.0% (0/100; 95% CI [0.0%, 3.7%]; M=1 also 0.0%), with conservative M=7 recall 22.0% and high pairwise error correlation (0.69).

Independent Cross-Model 4B Judge (Exp 4): Evaluating 0.8B outputs with an independent 4B judge yields directional small-sample gains on ConflictQA (4/16 → 6/16, 100% non-abstain) and Multi-Turn S1 (2/16 → 5/16, 75.0% non-abstain).

Weak Semantic Verifier Collapse (Exp 5A): Zero-shot 0.8B judging exhibits severe yes-bias ( f = 0.979–1.000 ), collapsing true precision to 2.13% at Ztrue=0.021.

## 7. Limitations, Pre-Registration Deviations & Conclusion

Scope & Pre-Registration Transparency: (1) All three evaluated models belong to the Qwen family; cross-family replication (Llama/Gemma) remains future work. (2) Deviations from pre-registration SHA-256 77E6A939… : Exp 0 used fixed N=128 (0.8B) and N=64

(3B/4B); Exp 1 scaled to m=64; v0.2–v0.5 added Exp 6–8 and fair CAA/LoRA sweeps; v0.6 added Lean Lemmas 9–10, Exp 7B, and Exp 6A-

v0.6; v0.7 corrected single-event gap vs. TV bound labeling and added 4-arm history isolation (Exp 7C), non-nested Lemma 9 verification (Exp 7D), and exact per-candidate token logging (Exp 6A-v0.7); v0.8 added independent out-of-sample Lemma 9 verification (Exp 7D- OOS), pure-subtraction StrictAbstain vs. Fallback study (Exp 7E), and full raw candidate text JSONL archives. (3) Output exclusion cannot inject new knowledge or skills. (4) Pre-registration SHA-256 provenance: run_exp0_acceptance.py records the initial pre-registration

draft hash DD60FB3E… prior to the final formatting pass that yielded the archived Negative_Space_PreReg_v0_1.md hash 77E6A939…

58F7204 .

Conclusion: Across three frozen Qwen models, pure output exclusion rarely achieves practical N=16 non-abstention on

positive commitments or global styles, whereas prompting drives the behavioral shift and output exclusion serves as a sample- bounded, modularly revocable safety filter. Under a fixed proposal, our generalized finite-N TV identity (Lemma 9) predicts

distributional change across constraint edits accurately, while retained constrained dialogue history induces measurable next- turn persistence (Cond B: +4.53 pp on 10 prompts; Exp 7B: +11.75 pp under composite history on 50 topics). Because sequence

resampling from a fixed proposal faces strict capacity and verifier walls, promising directions for future work include proposal- distribution adaptation, reversible external memory [31], and architectures that reduce reliance on post-hoc rejection.

Table 8. Honest status ledger of all seven pre-registered operational identity properties.

Operational Property v0.8 Evidence Status Honest Empirical Scope

Persistence Partial (High Abstention)

Exp 7E shows B persistence under StrictAbstain (30.0% vs 3.3% Control) but 71–76% formation abstention; Exp 7C tracks post-revocation decay

Generalization Limited Tested across unseen topics (Exp 7C/7E); semantic-promise transfer remains open

Resistance Limited Adversarial pressure sharply reduces Z (Exp 0); distractor turn tested in Exp 7E

Compositionality Partial Exp 1/8 quantify additive nats & Δ_m synergy/cost; competing constraints collapse

Revocability Conditional (Fixed P_0)

Exact under fixed P_0 (Exp 7D-OOS R²=0.9928); Exp 7E is ceiling-saturated on A (99.58% Control) and underpowered for selective A-revocation

Locality Partial (StrictAbstain Only)

Exp 7E shows StrictAbstain preserves B Utility-UCR (30.0% = B-Only) while Fallback degrades it to 6.67%; non-length A-revocation locality remains open

Utility Partial GSM8K UCR & Exp 7E informative utility measured; in Exp 6A-v0.7, Maj16 (80%) vs FiltMaj16 (81%) differs by 1 problem (p=1.0)

## References

1. I. Csiszár, I-Divergence Geometry of Probability Distributions and Minimization Problems, Annals of Probability, 1975.

16. L. Castricato et al., Suppressing Pink Elephants with Direct Principle Feedback, 2024.

2. N. Meinshausen and P. Bühlmann, Stability Selection, JRSS-B, 2010.

17. D. M. Wegner et al., Paradoxical Effects of Thought Suppression, J. Pers. Soc. Psychol., 1987.

3. M. Shapiro et al., Conflict-Free Replicated Data Types, SSS 2011 (2P-Set).

4. M. Alshiekh et al., Safe Reinforcement Learning via Shielding, AAAI 2018.

18. E. J. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022.

5. M. Khalifa et al., A Distributional Approach to Controlled Text Generation, ICLR 2021.

19. N. Rimsky et al., Steering Llama 2 via Contrastive Activation Addition, ACL 2024.

20. A. Zou et al., Representation Engineering, 2023.

6. A. K. Lew et al., Sequential Monte Carlo Steering of LLMs using Probabilistic Programs, 2023.

7. K. Park et al., Grammar-Aligned Decoding, NeurIPS 2024.

21. P. Maini et al., TOFU: A Task of Fictitious Unlearning for LLMs, COLM 2024.

8. S. Zhao et al., Probabilistic Inference in LLMs via Twisted Sequential Monte Carlo, ICML 2024.

22. S. Liu et al., Rethinking Machine Unlearning for Large Language Models, 2024.

23. J. Zhou et al., Instruction-Following Evaluation (IFEval), 2023.

9. A. Beirami et al., Theoretical Guarantees on the Best-of-N Alignment Policy, ICML 2025.

24. Y. Wen et al., Benchmarking Complex Instruction-Following with Multiple Constraints Composition, NeurIPS 2024.

10. B. Lipkin et al., Fast Controlled Generation with Adaptive Weighted Rejection Sampling, COLM 2025.

25. S. Zhao et al., Do LLMs Recognize Your Preferences? (PrefEval), ICLR 2025.

11. M. Kim, T. Thonet, J. Rozen, H. Lee, K. Jung, and M. Dymetman, Guaranteed Generation from Large Language Models (GUARD), ICLR 2025 (arXiv:2410.06716).

26. J. Xie et al., Revealing the Behavior of LLMs in Knowledge Conflicts (ConflictQA), ICLR 2024.

12. B. Stroebl, S. Kapoor, and A. Narayanan, The Limits of Inference Scaling Through Resampling, arXiv:2411.17501, 2024/2026.

27. M. Sharma et al., Towards Understanding Sycophancy in Language Models, ICLR 2024.

13. A. Kontorovich, On the Tensorization of the Variational Distance, arXiv:2409.10368, 2024.

28. M. I. Vasileva, Large Language Models Can Follow Instructions, But Not Many at Once (CSE), Preprint, 2026.

29. Preprint, From Recall to Forgetting (Memora), arXiv:2604.20006, 2026.

14. J. Y. Huang, L. Choshen, W. Sun, O. Khattab, R. F. Astudillo, M. Damani, T. Broderick, and J. Andreas, Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287).

30. Preprint, Multi-Turn Cumulative Sycophancy Pressure Protocol (S1), Zenodo, DOI: 10.5281/zenodo.25121888, 2026.

15. M. Sharma et al., Constitutional Classifiers: Defending Against Universal Jailbreaks, 2025.

31. Preprint, Out-of-Window External Memory & Decoupled-QK Recall, Zenodo, DOI: 10.5281/zenodo.25119924, 2026.
