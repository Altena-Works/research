# FourD (`v0.1`)

**Title:** *FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control*

## Key Results
- **Strictly Fewer Parameters, Superior BPB (Colab L4, 3-seed `42/123/777`, equal `dropout=0.15`, equal `899 B/sample`):**
  - `58.537M FourD SubNyq-Prime` beats `59.162M TF+BPE-4k` by **`-0.3245 BPB`** (EN 1×, `5.9×` lower seed std) and **`-0.3339 BPB`** (EN 4×) on Iso-Bytes, and **`-0.1262 / -0.1353 BPB`** on Iso-Wall-Clock 90s.
  - Strictly outperforms `+8.5M`-larger `67.027M TF+BPE-16k` across all metrics, avoiding its OOD Python fragmentation collapse (`6.22` vs `7.78 BPB`).
- **Unconditional Sub-Nyquist Prime-Log Non-Resonance ($\omega_h = 0.15 \ln p_h$):**
  - Unconditionally non-resonant mod $2\pi$ via unique prime factorization and the Gelfond–Schneider theorem; **`51.9×`** larger FP32 low-order Diophantine resonance gap (`0.006668` vs `0.000129 rad`).
- **Pure-Rust + CUDA (`sm_89`, zero Python runtime):**
  - Sequence-mixing & memory path (8L Complex SSM + 128k 2D-RPER vs 128k Full Attention; shared FFN GEMMs excluded): **`324.0 µs/step` (`80.2×` faster)**, **`160 KB/layer`** O(1) state, **`98.3%`** mid-edit resync, **`0.00000000`** 36-layer detach.
- **Standalone Lean 4.36.0 (`0 sorry`, `0 warnings`, zero Mathlib):**
  - 4 theorem families verified in `lean/FourD_Unified_Proofs.lean`.

## Artifacts
- `preprint/FourD_v0_1_EN.pdf` — English preprint (`v0.1`)
- `preprint/FourD_v0_1_JA.pdf` — Japanese preprint (`v0.1`)
- `lean/FourD_Unified_Proofs.lean` — Standalone Lean 4.36.0 proofs
- `figs/` — Publication SVG & 2× PNG figures
- `results/` — Raw JSON measurements (Colab L4 3-seed & RTX 4080 Pure-Rust+CUDA)
- `scripts/` — Figure & PDF build scripts
