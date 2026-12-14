# FourD (`v0.2`)

**Title:** *FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control*

## Key Results
- **Strictly Fewer Parameters, Superior BPB (Colab L4, 3-seed `42/123/777`, equal `dropout=0.15`, equal `899 B/sample`):**
  - `58.537M FourD SubNyq-Prime` beats `59.162M TF+BPE-4k` by **`-0.3245 BPB`** (EN 1×, `5.9×` lower seed std) and **`-0.3339 BPB`** (EN 4×) on Iso-Bytes, and **`-0.1262 / -0.1353 BPB`** on Iso-Wall-Clock 90s.
  - Strictly outperforms `+8.5M`-larger `67.027M TF+BPE-16k` across all metrics, avoiding its OOD Python fragmentation collapse (`6.22` vs `7.78 BPB`).
- **Unconditional Sub-Nyquist Prime-Log Non-Resonance ($\omega_h = 0.15 \ln p_h$, `v0.2` scaled to `H = 8..64`):**
  - Unconditionally non-resonant mod $2\pi$ via unique prime factorization and the Gelfond–Schneider theorem; **`51.9×`** larger FP32 low-order gap (`||n||_1 <= 3`) at `H=10`, and strictly positive FP32/FP64 gap (`0.016684 → 0.001064 rad`, order `<= 4`) across `H ∈ {8, 16, 32, 64}` where RoPE Geometric collapses to `0.0000 rad` and Uniform Linear hits exact `1.0000` aliasing coherence.
  - Pure-phase complex associative recall: **`9.0×` (`56.25% vs 6.25%` at `K=64, T=4k`)** and **`56.1×` (`43.75% vs 0.78%` at `K=128, T=16k`)** vs. RoPE Geometric.
- **5-Script Multilingual E-CPBC Edit Resynchronization (`v0.2` NEW, zero vocabulary):**
  - After 1-byte mid-document insertion at 25% across 4.3–5.5 KB documents: **`99.84%`** mean post-edit resync (**`100.00%`** Japanese UTF-8, **`100.00%`** Rust, `99.78%` English, `99.78%` Python, `99.62%` LaTeX Math).
- **Pure-Rust + CUDA (`sm_89`, zero Python runtime):**
  - Sequence-mixing & memory path (8L Complex SSM + 128k 2D-RPER vs 128k Full Attention; shared FFN GEMMs excluded): **`324.0 µs/step` (`80.2×` faster)**, **`160 KB/layer`** O(1) state, **`98.3%`** mid-edit resync, **`0.00000000`** 36-layer detach.
- **Standalone Lean 4.36.0 (`0 sorry`, `0 warnings`, zero Mathlib):**
  - 5 theorem families verified in `lean/FourD_Unified_Proofs.lean` (`v0.2` adds Theorem 5: O(1) state length-invariance & strict KV dominance).

## Artifacts
- `preprint/FourD_v0_2_{EN,JA}.pdf` (latest) & `preprint/FourD_v0_1_{EN,JA}.pdf` (archive)
- `lean/FourD_Unified_Proofs.lean` — Standalone Lean 4.36.0 proofs (5 theorem families)
- `figs/` — Publication SVG & 2× PNG figures (Figures 1–4)
- `results/` — Raw JSON measurements (Colab L4 3-seed, RTX 4080 Pure-Rust+CUDA, and `v0.2` CPU resonance/multilingual)
- `scripts/` — Figure, CPU benchmark, CUDA kernel & PDF build scripts
