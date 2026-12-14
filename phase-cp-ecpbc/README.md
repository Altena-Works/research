# Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval & Real GPU Decoding (`v0.5`)

Calibrated length-optimal small-angle SU(2) key geometry (`θ*(L)`), true bit-packed `16 B/key` INT4 retrieval across 2,000 disjoint multilingual passages (EN / JA UTF-8 / Python), strict heuristic-vs-causal boundary attribution, and real NVIDIA L4 GPU conditional local decoding.

- **Latest Preprints (`v0.5`)**:
  - English: [`preprint/Phase_CP_ECPBC_v0_5_en.pdf`](preprint/Phase_CP_ECPBC_v0_5_en.pdf) · [`preprint/Phase_CP_ECPBC_v0_5_en.md`](preprint/Phase_CP_ECPBC_v0_5_en.md)
  - Japanese: [`preprint/Phase_CP_ECPBC_v0_5_ja.pdf`](preprint/Phase_CP_ECPBC_v0_5_ja.pdf) · [`preprint/Phase_CP_ECPBC_v0_5_ja.md`](preprint/Phase_CP_ECPBC_v0_5_ja.md)
  - Previous versions (`v0.3`, `v0.4`): [`preprint/archive/`](preprint/archive/)
- **Zenodo Concept DOI (Historical Archive)**: `https://doi.org/10.5281/zenodo.25148415` (`v0.1` archive)
- **`lean/`**: Standalone Lean 4.36.0 formal proofs (`Phase_CP_ECPBC_Proofs.lean`, Theorems `P5-1..P5-6`, `0 sorry`, `0 warnings`, zero Mathlib)
- **`figs/`**: Publication-grade SVG + 2× PNG figures (`fig5_v04_quat_geometry_and_retrieval.{svg,png}`, `fig6_v05_pareto_and_gpu_stage_c.{svg,png}`)
- **`scripts/`**: Reproducible CPU/GPU benchmarks (`bench_phase_cp_v05_retrieval_and_int4.py`, `make_v05_figure.py`, `build_paper5_v05.py`)
- **`results/`**: Raw JSON evaluation artifacts (`results_v05_retrieval_and_int4.json`, `results_v05_gpu_stage_c.json`, plus `v0.1..v0.4` logs)
