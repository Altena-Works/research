# Phase-CP and E-CPBC: S³ Compression, UTF-8 Macro-Patching & BCH-2 Reduction (`v0.7`)

Sub-raw-size non-commutative byte indexing (`10–13 B/key` via `S³` 3-component + sign-bit packing and `12 B/key` `O(1)`-depth `BCH-2` monoid reduction) and near-embedding-speed (`95.8%` of `StdEmb` at matched 22 global steps) iso-byte GPU patch generation across 44 disjoint multilingual document clusters.

- **Latest Preprints (`v0.7`)**:
  - English: [`preprint/Phase_CP_ECPBC_v0_7_en.pdf`](preprint/Phase_CP_ECPBC_v0_7_en.pdf) · [`preprint/Phase_CP_ECPBC_v0_7_en.md`](preprint/Phase_CP_ECPBC_v0_7_en.md)
  - Japanese: [`preprint/Phase_CP_ECPBC_v0_7_ja.pdf`](preprint/Phase_CP_ECPBC_v0_7_ja.pdf) · [`preprint/Phase_CP_ECPBC_v0_7_ja.md`](preprint/Phase_CP_ECPBC_v0_7_ja.md)
  - Previous versions (`v0.3`..`v0.6`): [`preprint/archive/`](preprint/archive/)
- **Zenodo Concept DOI (Historical Archive)**: `https://doi.org/10.5281/zenodo.25148415` (`v0.1` archive)
- **`lean/`**: Standalone Lean 4.36.0 formal proofs (`Phase_CP_ECPBC_Proofs.lean`, Theorems `P5-1..P5-8`, `0 sorry`, `0 warnings`, zero Mathlib)
- **`figs/`**: 5 standalone `v0.7` SVG + 2× PNG figures (`fig01_v07_compression`, `fig02_v07_head_ins`, `fig03_v07_anagram`, `fig04_v07_speed`, `fig05_v07_bpb`)
- **`scripts/`**: Reproducible CPU/GPU scripts (`bench_phase_cp_v07_compression_and_bch2.py`, `run_phase_cp_v07_gpu_stage_c.py`, `make_v07_figures.py`, `build_paper5_v07.py`)
- **`results/`**: Raw JSON evaluation artifacts (`results_v07_compression_and_bch2.json`, `results_v07_gpu_stage_c.json`, plus `v0.1..v0.6` logs)
