# Polar-Coded Lattice Quantization (PCLQ) (`v1.0`)

Standalone preprint (**English & Japanese PDFs + full-text YAML-frontmatter Markdown**), **7 standalone Lean 4.36.0 formal proofs** (`0 sorry`, `0 warnings`, standard kernel axioms only, zero Mathlib), publication SVG + 2x PNG figures, and raw JSON benchmark artifacts for **Polar-Coded Lattice Quantization (PCLQ)** — sub-0.15 dB Shannon-limit LLM weight compression without entropy state machines in under one GPU-hour.

> **Related Artifacts**:
> - **Inference Engine (CUDA / CPU / Rust)**: [`Altena-Works/kumiko-runtime`](https://github.com/Altena-Works/kumiko-runtime)
> - **30B Quantized Weights (`4.00 bpw`, `L=16`)**: [`4ltena/Muse-Glimmer-1.5-30B-PCLQ`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-PCLQ)

## Contents
- `preprint/`:
  - [`PCLQ_Polar_Coded_Lattice_Quantization_en.pdf`](preprint/PCLQ_Polar_Coded_Lattice_Quantization_en.pdf) / [`PCLQ_Polar_Coded_Lattice_Quantization_en.md`](preprint/PCLQ_Polar_Coded_Lattice_Quantization_en.md) (9 pp. EN, December 31, 2026)
  - [`PCLQ_Polar_Coded_Lattice_Quantization_ja.pdf`](preprint/PCLQ_Polar_Coded_Lattice_Quantization_ja.pdf) / [`PCLQ_Polar_Coded_Lattice_Quantization_ja.md`](preprint/PCLQ_Polar_Coded_Lattice_Quantization_ja.md) (8 pp. JA, December 31, 2026)
- `lean/DualPsZeroAnsInvariants.lean`: 7 standalone Lean 4.36.0 theorems (`polar_g2_involution`, `dual_ended_zero_header_fit`, `fast10_lut_entry_sound`, `fast10_lut_disjoint_prefix`, `rle_zero_progress`, `msb_bitbuf64_refill_safe`, `dualps_int8_vnni_exact`).
- `figs/`: White-base (`rx="0"`) EN & JA SVG + 2x PNG figures (`pclq_fig1_architecture`, `pclq_fig2_compute_frontier`, `pclq_fig3_ablations`).
- `results/`:
  - `certify_dualps_n16k_3seed.json` & `certify_dualps_n8k_3seed.json` (3-seed held-out rate-distortion & block-length ablation, `786,432` weights/rate, `24/24` configs, `ovf=0`, `max_rt_err=0.0`).
  - `verify_dualps_n16k_enc_sm120.json` & `verify_dualps_enc_sm120.json` (RTX 5070 Ti `sm_120` real silicon Fast-SSCL timings, `2.29M` weights/config, `0` register spills).
  - `cpu_gemv_dualps_bench.json` (Ryzen 9 9950X AVX-512 CPU reference decode parity & latency benchmark).

## Key Verified Results

| Rate (bpw) | PCLQ `N=16,384` `L=16` Gap (3-seed) | PCLQ `N=16,384` `L=64` Gap (3-seed) | Gap Cut vs. EXL3 v1.7.6 (`L=64`) | RTX 5070 Ti 30B Time (`L=16` / `L=64`) | Fill / Fast10 Hit |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1.50` | `0.1846 dB` | **`0.1607 dB`** | `2.66×` | `21.65 m` / `71.24 m` | `99.85%` / `99.90%` |
| `2.00` | `0.1387 dB` | **`0.1189 dB`** | `3.52×` | `16.08 m` / `57.02 m` | `99.91%` / `99.20%` |
| `3.00` | `0.1502 dB` | **`0.1315 dB`** | `3.75×` | `15.00 m` / `54.52 m` | `99.97%` / `97.15%` |
| `4.00` | `0.1571 dB` | **`0.1392 dB`** | `4.28×` | **`12.92 m`** / **`48.51 m`** | `99.97%` / `98.17%` |
| `8.00` | `0.1803 dB` | **`0.1652 dB`** | `9.44×` | `12.98 m` / `48.58 m` | `99.98%` / `93.04%` |

## Verify Lean 4.36.0 Proofs
```bash
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true lean/DualPsZeroAnsInvariants.lean
```
