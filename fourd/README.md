# FourD (`v0.3`)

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
- **Pure-Rust CPU Efficiency (`v0.3` NEW, `rustc -O`, zero GPU, zero external crates):**
  - **Lossless `Complex-WY-Spec` (4-Token Self-Draft Verification):** **`0.000e0` FP64 max diff**, `0` argmax mismatches, **`4.0×` weight-read amortization**, **`1.99×` Pure-Rust CPU speedup** (`363.84 → 182.77 µs`).
  - **`Gauge-Manifold` (`G=4` Shared Weights across 16 Layers, `D=512, R=16`):** **`3.16×` weight compression** (`16.00 → 5.06 MB`) with strictly flat O(1) Prime-Log SSM step latency across `1k → 128k` (`1.777 → 1.769 µs`, **`0 B`** state growth).
  - **Y-Axis Storage Trade-Off:** Explicit 128k comparison of RPER Offloaded K/V (`~4 GB` host RAM, `O(1)` 2-bit mask, `244.8 µs`) vs. Source-Text-Only Recompute (`~0.5 MB` raw text, `0` host KV RAM, `O(M)` prefill).
- **Standalone Lean 4.36.0 (`0 sorry`, `0 warnings`, zero Mathlib):**
  - 6 theorem families verified in `lean/FourD_Unified_Proofs.lean` (`v0.3` adds Theorem 6: strictly causal 1-pass inter-layer `StateFlow` energy bound).

## Artifacts
- `preprint/FourD_v0_3_{EN,JA}.{pdf,md}` (latest) & `v0_1`/`v0_2` (archive)
- `lean/FourD_Unified_Proofs.lean` — Standalone Lean 4.36.0 proofs (6 theorem families)
- `figs/` — Publication SVG & 2× PNG figures (Figures 1–5)
- `results/` — Raw JSON measurements (Colab L4 3-seed, RTX 4080 Pure-Rust+CUDA, `v0.2` CPU resonance/multilingual, and `v0.3` Pure-Rust CPU `Complex-WY-Spec`/`Gauge-Manifold`)
- `scripts/` — Figure, CPU/Rust benchmark, CUDA kernel & PDF build scripts
