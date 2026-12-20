# FourD (`v0.4`)

**Title:** *FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control*

## Key Results
- **Arbitrary-Depth Rational-Complex Lyapunov Stability (`v0.4` NEW — Theorem 7, Lean 4.36.0):**
  - Resolves `v0.3` Theorem 6b's multi-layer blowup (shift-register Fibonacci $F_{66}^2 = 10^{26.89}$ and duplicated-input $4^{64} = 10^{38.53}$ envelope at $L=64$) by mechanizing arbitrary-depth $L$ StateFlow over **rational complex gains** via denominator-cleared integer arithmetic (`ScaledLayer`): **2-Channel Givens StateFlow** (exact unitary at $|W_\ell|^2 + |G_\ell|^2 = q_\ell^2$, 64-layer FP64 energy drift **`3.77e-15`**; contractive scaled-unitary for $\le q_\ell^2$) and **Scalar Convex-Contracting StateFlow** ($2(|W_\ell|^2 + |G_\ell|^2) \le q_\ell^2$; current-channel energy reaches **`0.236`** at $L=64$ with current-channel peak `0.9605`, while the non-increasing max-register envelope $M_\ell$ starts at $M_0=M_1=1.0$ and reaches **`0.241`** at $L=64$), cross-checked by 6 exact arbitrary-precision integer 64-layer witnesses (including heterogeneous $q \in \{5, 10, 13\}$, `0` residual).
- **Synthetic `Gauge-Manifold G=4` Reconstruction & Variance-Normalized KL Audit (`v0.4` NEW, Group-Mean Base + Truncated-SVD Residuals):**
  - Across $D \in \{256, 512, 1024\}$ and $R \in \{8, 16, 32, 64\}$ (48 rows, exact $\sqrt{1-\rho}$ tail homogeneity `< 1e-10`): on the sampled synthetic grid at $D=512, R=16$ (matrix compression `3.20×`), $\rho \in \{0.00, 0.60\}$ **fail** the $\le 15\%$ mean Frobenius gate (`36.26%` / `22.93%`), whereas $\rho \in \{0.85, 0.95\}$ **pass** (`14.04%` err, `cos=0.9895`, norm-`KL=0.0100` at $\rho=0.85$; `8.11%` err, norm-`KL=0.0033` at $\rho=0.95$; `10.81%` at $R=32, \rho=0.85$). Crossover depends on residual spectrum, rank, and sharing estimator.
- **`Complex-WY-Spec` Breakeven & `Prime-Log` vs. `RoPE` SNR Scaling (`v0.4` NEW):**
  - General 4-output conditional-prefix law $E[m] = 1 + q_1 + q_1 q_2 + q_1 q_2 q_3$ calibrated to Pure-Rust CPU (`363.84 → 182.77 µs`, `1.99×` at $p=1.0$, `0.000e0` FP64 diff): homogeneous zero-overhead breakeven **`p*(d=0) = 0.5468`** (`1.08×` at $p=0.60$, `1.47×` at $p=0.80$, `1.71×` at $p=0.90$, `1.99×` at $p=1.00$), explicit overhead ceiling **`d >= 181.07 µs`**, and marginal-$p=0.50$ dependence counterexamples spanning `0.75×` (alternating) / `0.93×` (independent) / `1.24×` (perfectly correlated).
  - Distribution-correct triangular-lag pure-phase associative recall SNR ($T=512, K=64$, Parseval error `4.16e-17`): `Prime-Log` beats canonical `RoPE Geometric` monotonically (**`1.80×` ($H=8$) → `3.32×` ($H=16$) → `4.92×` ($H=32$) → `6.14×` ($H=64$) → `6.65×` ($H=128$)**), whereas an endpoint-matched geometric control outperforms `Prime-Log` across the grid (**`0.994× → 0.563×`**), demonstrating frequency-allocation sensitivity.
- **Strictly Fewer Parameters, Superior BPB (Colab L4, 3-seed `42/123/777`, equal `dropout=0.15`, equal `899 B/sample`):**
  - `58.537M FourD SubNyq-Prime` beats `59.162M TF+BPE-4k` by **`-0.3245 BPB`** (EN 1×, `5.9×` lower seed std) and **`-0.3339 BPB`** (EN 4×) on Iso-Bytes, and **`-0.1262 / -0.1353 BPB`** on Iso-Wall-Clock 90s, while beating `+8.5M`-larger `67.027M TF+BPE-16k` across all metrics (`6.22` vs `7.78 BPB` on unseen Python).
- **5-Script Multilingual E-CPBC Edit Resync & Pure-Rust + CUDA (`sm_89`):**
  - **`99.84%`** mean post-edit resync (`100.00%` Japanese UTF-8 & Rust); RTX 4080 mix+mem path **`324.0 µs/step` (`80.2×` faster)**, `160 KB/layer` $O(1)$ state, `0.00000000` 36-layer detach; Pure-Rust CPU `Gauge-Manifold G=4` `3.16×` full-module compression (`16.00 → 5.06 MB`) and flat `1k–128k` step latency (`1.777 → 1.769 µs`, `0 B` state growth).
- **Standalone Lean 4.36.0 (`0 sorry`, `0 warnings`, zero Mathlib):**
  - **7 theorem families (41 public theorem declarations)** verified in [`lean/FourD_Unified_Proofs.lean`](lean/FourD_Unified_Proofs.lean).

## Artifacts
- **Latest Preprints (`v0.4`)**:
  - English: [`preprint/FourD_v0_4_EN.pdf`](preprint/FourD_v0_4_EN.pdf) · [`preprint/FourD_v0_4_EN.md`](preprint/FourD_v0_4_EN.md)
  - Japanese: [`preprint/FourD_v0_4_JA.pdf`](preprint/FourD_v0_4_JA.pdf) · [`preprint/FourD_v0_4_JA.md`](preprint/FourD_v0_4_JA.md)
  - Archived superseded versions: `preprint/archive/` (`v0.1`, `v0.2`, `v0.3`)
- `lean/FourD_Unified_Proofs.lean` — Standalone Lean 4.36.0 proofs (7 theorem families, 41 public theorems)
- `figs/` — Publication SVG & 2× PNG figures (Figures 1–6, including `fig6_fourd_v04_lyapunov_and_gauge_audit`)
- `results/` — Raw JSON measurements (`results_v04_theory_and_audit.json` + Colab L4 3-seed, RTX 4080, `v0.2`, `v0.3`)
- `scripts/` — Figure, CPU/Rust benchmark, CUDA kernel & PDF/MD build scripts (`bench_fourd_v04_cpu.py`, `make_v04_figure.py`, `build_fourd_v04_pdfs.py`)
