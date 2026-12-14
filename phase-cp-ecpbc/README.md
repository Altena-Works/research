# Phase-CP and E-CPBC: Small-Angle SU(2) Byte Keys & Bit-Packed INT4 Indexing (`v0.6`)

Calibrated small-angle SU(2) unit-quaternion byte keys (`θ*(L)`), physical patch-level 16 B bit-packed INT4 indexing across 2,000 disjoint multilingual passages (43 document clusters, shared-axis 3-seed protocol), and iso-byte matched-512B 5-trial GPU conditional generation ablations.

- **Latest Preprints (`v0.6`)**:
  - English: [`preprint/Phase_CP_ECPBC_v0_6_en.pdf`](preprint/Phase_CP_ECPBC_v0_6_en.pdf) · [`preprint/Phase_CP_ECPBC_v0_6_en.md`](preprint/Phase_CP_ECPBC_v0_6_en.md)
  - Japanese: [`preprint/Phase_CP_ECPBC_v0_6_ja.pdf`](preprint/Phase_CP_ECPBC_v0_6_ja.pdf) · [`preprint/Phase_CP_ECPBC_v0_6_ja.md`](preprint/Phase_CP_ECPBC_v0_6_ja.md)
  - Previous versions (`v0.3`, `v0.4`, `v0.5`): [`preprint/archive/`](preprint/archive/)
- **Zenodo Concept DOI (Historical Archive)**: `https://doi.org/10.5281/zenodo.25148415` (`v0.1` archive)
- **`lean/`**: Standalone Lean 4.36.0 formal proofs (`Phase_CP_ECPBC_Proofs.lean`, Theorems `P5-1..P5-7`, `0 sorry`, `0 warnings`, zero Mathlib)
- **`figs/`**: 5 standalone SVG + 2× PNG figures (`fig01_margin`, `fig02_insertion`, `fig03_storage`, `fig04_speed`, `fig05_bpb`)
- **`scripts/`**: Reproducible CPU/GPU scripts (`bench_phase_cp_v06_retrieval_and_int4.py`, `run_phase_cp_v06_gpu_stage_c.py`, `make_v06_figures.py`, `build_paper5_v06.py`)
- **`results/`**: Raw JSON evaluation artifacts (`results_v06_retrieval_and_int4.json`, `results_v06_gpu_stage_c.json`, plus `v0.1..v0.5` logs)
