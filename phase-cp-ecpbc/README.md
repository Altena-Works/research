# Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Quantization & Edit-Robust Byte Retrieval (`v0.4`)

Measuring edit robustness, closed-form small-angle SU(2) unit-quaternion key geometry, equal-byte-budget INT4 key quantization (16 B/key), and real multilingual (EN / JA UTF-8 / Python) retrieval for persistent external memory.

- **Latest Preprints (`v0.4`)**:
  - English: [`preprint/Phase_CP_ECPBC_v0_4_en.pdf`](preprint/Phase_CP_ECPBC_v0_4_en.pdf) · [`preprint/Phase_CP_ECPBC_v0_4_en.md`](preprint/Phase_CP_ECPBC_v0_4_en.md)
  - Japanese: [`preprint/Phase_CP_ECPBC_v0_4_ja.pdf`](preprint/Phase_CP_ECPBC_v0_4_ja.pdf) · [`preprint/Phase_CP_ECPBC_v0_4_ja.md`](preprint/Phase_CP_ECPBC_v0_4_ja.md)
- **Zenodo Concept DOI (Historical Archive)**: `https://doi.org/10.5281/zenodo.25148415` (`v0.1` archive)
- **`lean/`**: Standalone Lean 4.36.0 formal proofs (`Phase_CP_ECPBC_Proofs.lean`, Theorems `P5-1..P5-6`, `0 sorry`, `0 warnings`, zero Mathlib)
- **`figs/`**: Publication-grade SVG + 2× PNG figures (`fig5_v04_quat_geometry_and_retrieval.{svg,png}`)
- **`scripts/`**: CPU-only reproducible benchmarks (`bench_phase_cp_v04_geometry_and_retrieval.py`), figure generator (`make_v04_figure.py`), and self-contained PDF builder (`build_paper5_v04.py`)
- **`results/`**: Raw JSON evaluation artifacts (`results_v04_geometry_and_retrieval.json`, Gate E0/E1, ablations, v0.3 2×2)
