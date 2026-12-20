# Zero-Prompt, Zero-Harness Reversible Output Control (`v0.2`)

Standalone preprint (**English & Japanese PDFs + full-text YAML-frontmatter Markdown**), **30 standalone Lean 4.36.0 formal proofs** (`0 sorry`, `0 warnings`, zero Mathlib), figures, and deterministic CPU/CUDA verification artifacts for reversible zero-prompt output control via Woodbury Soft Ridge projection (`P_lambda`) and prompt-end latched internal representation gating (`g_c`).

## Contents
- `preprint/`: Latest `v0.2` EN/JA PDFs and searchable Markdown (`v0.1` archived in `preprint/archive/`).
- `lean/Prompt0_Harness0_Reversible_Control_Proofs.lean`: 30 standalone Lean 4.36.0 theorems (`P6-1..P6-8`, including prefix-based causal latch noninterference & truncation, calibrated-mode Woodbury `1/(4*lambda)` spectral bound, two-covariance quadratic Fisher–KL interaction, multilayer gate residual/error, non-vacuous bidirectional sign certificate, and `V=460` observational non-identifiability theorems, arbitrary-`M` Null-Slot simplex Gram collision bound, and `D`-dimensional IBP soundness).
- `figs/`: White-base (`rx="0"`) SVG + 2x PNG figures (`fig01_v02_woodbury_and_kl`, `fig02_v02_multimodule_and_ibp`).
- `results/`: `results_gate_m1.json`, `results_gate_m1_unseen_2x2.json`, `results_v02_theory_gate.json`.
- `scripts/`: `bench_prompt0_v02_theory.py`, `make_v02_figures.py`, `build_paper6_v02.py`, plus `v0.1` CUDA kernel and training scripts.

## Verify Lean 4.36.0 Proofs
```bash
lean +leanprover/lean4:v4.36.0 lean/Prompt0_Harness0_Reversible_Control_Proofs.lean
```
