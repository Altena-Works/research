# Zero-Prompt, Zero-Harness Reversible Output Control (`v0.1`)

Woodbury Soft Ridge Projection (`P_lambda`) + Prompt-End Latched Internal Representation Gating (`g_c(h_32)`) achieving 93.3–96.7% zero-prompt control, `< +0.02 PPL` on strictly unseen Python code & scientific prose (230×–378× OOD drift reduction), 0.0 bit-exact detachment, and `0.97×` fused Pure-Rust + CUDA `sm_89` latency (`91.2 tok/s`).

- **Zenodo Archive**: `—` (GitHub-first workflow)
- `preprint/`: English & Japanese PDF preprints (`v0.1`)
- `lean/`: Standalone Lean 4.36.0 formal proofs (`0 sorry`, zero Mathlib)
- `scripts/`: Calibration, 2×2 unseen-OOD ablation, fused CUDA kernel, and PDF build scripts
- `results/`: Raw JSON evaluation artifacts
