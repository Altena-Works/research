# Reproducibility Package — *Do Language Models Dream of Negative Space?* (v0.7)

This bundle contains all experiment scripts, Lean 4.36.0 formal proofs, aggregated JSON summaries, and per-case JSONL logs for the preprint *Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion*.

## 1. Environment & Dependencies

- **Python**: 3.11+
- **GPU**: Single NVIDIA RTX 4080 (16 GB VRAM), CUDA 12.x
- **Core Packages**:
  - `torch>=2.4.0`
  - `transformers>=4.49.0`
  - `datasets>=3.0.0`
  - `numpy>=1.26.0`
  - `pymupdf>=1.24.0` (for PDF build audit)
- **Lean Formal Verification**: Lean `v4.36.0` (standalone, **zero Mathlib**, 0 `sorry`, 0 custom axioms)

## 2. Models Evaluated (All Frozen Base Weights)

- `Qwen/Qwen3.5-0.8B` (Hybrid GDN + Attention)
- `Qwen/Qwen2.5-3B-Instruct` (Pure Transformer)
- `Qwen/Qwen3.5-4B` (Hybrid GDN + Attention)

## 3. Reproduction Commands (Run from Repo Root or `negative_space/`)

```bash
# 1. Verify standalone Lean 4.36.0 proofs (Lemmas 1-10)
lean Negative_Space_Paper1_Proofs.lean

# 2. Core Exp 0 (Acceptance Z_I across 5 categories x 3 strata) & Exp 1 (Scaling laws)
python run_exp0_acceptance.py
python run_exp1_scaling_laws.py

# 3. Exp 7 (Nested Revocation TV Shift) & Exp 8 (Difficulty-Matched Interaction Excess)
python run_exp7_8_priority_s.py

# 4. Exp 6A/6B (Standard GSM8K n=100 & Hard-Negative Stability Selection n=200)
python run_exp6_standard_benchmarks.py

# 5. Fair Exp 5 Sweep (Calibrated CAA & Modular/GradDiff LoRA on identical 30 GSM8K split)
python run_exp5_fair_sweep.py

# 6. v0.6 Upgrades (Counterfactual History n=50 & Equal-Metric GSM8K UCR)
python run_paper1_v06_upgrades.py

# 7. v0.7 Priority-S Upgrades (2x2 4-Arm History Isolation + t=1..16 Decay,
#    Non-Nested Lemma 9 Verification over 4-Way Partition, Old-Constraint GSM8K with Exact Tokens)
python run_paper1_v07_experiments.py
```

## 4. Per-Case Logs & Schema (v0.7)

- `logs_v07_exp7c_per_case.jsonl`: One record per `(topic_id, arm, turn_t)` with `arm` in `{Control, PromptOnly, PureSubtractive, Hybrid}`, `seed`, `abstention_count`, per-candidate compliance booleans, and generated outputs.
- `logs_v07_exp7d_non_nested.jsonl`: One record per `(pair_name, prompt_id, N)` with calibrated `(a, b, c, m)`, empirical 4-way partition mass `{A∩B, A\B, B\A, ⊥}`, theoretical Lemma 9 TV, and empirical TV.
- `logs_v07_exp6a_per_problem.jsonl`: One record per GSM8K test problem (`0..99`) with gold answer, per-candidate extracted answers, compliance flags, **exact per-candidate token lengths**, and per-method UCR outcomes.

## 5. Pre-Registration & Chronological Deviation Log

- **Pre-Registration**: `Negative_Space_PreReg_v0_1.md` (SHA-256: `77E6A939...58F7204`).
- **v0.2–v0.5**: Added Exp 6A (GSM8K `n=100`), Exp 6B (Hard-Negative Stability `n=200`), Exp 7 (Nested TV Shift), Exp 8 (Difficulty-Matched Interaction Excess `Δ_m`), Exp 4 (Cross-Model 4B Judge), and Fair Exp 5 Sweep (Calibrated CAA & GradDiff LoRA) to address peer-review critiques.
- **v0.6**: Added Lean Lemmas 9–10, Exp 7B (`n=50` 2-arm counterfactual history), and Exp 6A-v0.6 (5-method equal-metric UCR).
- **v0.7**: Corrected single-event gap vs. TV distance `d` labeling in Exp 7B JSON; added Exp 7C (2×2 4-arm history isolation + multi-turn decay `t=1..16`), Exp 7D (non-nested arbitrary-set Lemma 9 empirical verification), Exp 6A-v0.7 (old composite constraint with exact per-candidate token lengths), and full per-case JSONL logs.
