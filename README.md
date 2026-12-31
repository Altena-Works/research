# Altena-Works Research Preprints & Formal Proofs

This repository collects standalone research preprints (**English & Japanese PDFs + searchable YAML-frontmatter Markdown `.md`**), standalone Lean 4.36.0 formal proofs (`0 sorry`, zero Mathlib), experiment scripts, and intermediate evaluation artifacts organized by research topic.

> **Searchable Full-Text & Theorem Index**: See [`INDEX.md`](INDEX.md) for direct links to all EN/JA Markdown preprints, keywords, and machine-checked Lean 4.36.0 theorem identifiers.

| Topic Folder | Latest Version | Zenodo Archive (Historical) | Contents |
| :--- | :---: | :--- | :--- |
| [`negative-space/`](negative-space/) | `v0.8` | `10.5281/zenodo.25126887` (`v0.8`) | Preprints (EN/JA), Lean 4.36.0 proofs, raw JSONL logs & scripts |
| [`rper/`](rper/) | `v0.3` | `10.5281/zenodo.25142881` (`v0.2` archive) | Preprints (EN/JA), Lean 4.36.0 proofs, benchmark scripts & JSON results |
| [`hierarchical-session-memory/`](hierarchical-session-memory/) | `v0.3` | `10.5281/zenodo.25143423` (`v0.1` archive) | Preprints (EN/JA), Lean 4.36.0 proofs, Gate 3A–3C scripts & JSON results |
| [`closed-loop-rsi/`](closed-loop-rsi/) | `v0.2` | `10.5281/zenodo.25146536` (`v0.1` archive) | Preprints (EN/JA), Lean 4.36.0 proofs, 3-arm & replication scripts & JSON results |
| [`phase-cp-ecpbc/`](phase-cp-ecpbc/) | `v0.7` | `10.5281/zenodo.25148415` (`v0.1` archive) | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (P5-1..P5-8), S³ 10B/13B + BCH-2 12B dual-regime retrieval, UTF8-Macro, 5 standalone figs & 95.8% StdEmb GPU Stage C |
| [`prompt0-reversible-control/`](prompt0-reversible-control/) | `v0.2` | `—` | Preprints (EN/JA PDF+MD, `v0.1` archived), Lean 4.36.0 proofs (30 theorems, P6-1..P6-8), prefix-causal latch, Woodbury `1/(4λ)` minimax, two-covariance Fisher–KL interaction & non-identifiability, arbitrary-`M` Null-Slot & `D`-dim IBP safety figs/results |
| [`fourd/`](fourd/) | `v0.4` | `—` | Preprints (EN/JA PDF+MD, `v0.1`–`v0.3` archived), Lean 4.36.0 proofs (7 families, 41 theorems), rational-complex Unitary Givens & convex StateFlow Lyapunov stability, honest `Gauge-Manifold G=4` `ρ≥0.85` audit, `Complex-WY-Spec` `p*=0.5468` (overhead ceiling `181.07 µs`) & `H=8..128` SNR scaling |
| [`local-intervention-4d/`](local-intervention-4d/) | `v0.3` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (11 theorems), dual-backbone K=64 (28,800) + G2 + closed-loop + L vs H_ext + persona isolation results |
| [`bijective-patch-transformer/`](bijective-patch-transformer/) | `v0.2` | `—` | Preprints (EN/JA PDF+MD, `v0.1` archived), Lean 4.36.0 proofs (35 theorems, BPT-1..BPT-8), 3-seed zero-degradation (ΔBPB=−0.135, 9/9 win), static-graph refinement iff, RFC 3629 UTF-8 `K≥3`, offset latency non-identifiability (`M*=2.93`) & discrete global-optimal `K*(T)∝T^(1/3)` |
| [`erlang-multilayer-excision/`](erlang-multilayer-excision/) | `v0.1` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (48 theorems, E1–E3), Erlang-ℓ wavefront (`R²=0.9841`), mixed-source Hockey-Stick envelope `[C(H+l-2,l-1)/C(S+l-2,l-1), H/S]` & executable padded-tree Block-Triangular `O(W+log T)` lifting (`5.53×10⁻¹⁵` at `γ=1.000`) |
| [`krylov-multilayer-adapter/`](krylov-multilayer-adapter/) | `v0.1` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (29 theorems, KMA-1..6), Krylov `ρ_*+r≤d` (`L≤⌊d/r⌋`) cliff (`3.9×10¹⁰×`), heterogeneous Transported Subspace & Schur depth-free isolation, post-ceiling `rank≤min(d,2rm)`, pure `N`-way shear-commutator blindness (`N=3..6`), & frozen shared-RMSNorm/SwiGLU Hessian (`16.4%→1.70×10⁻¹⁷`, Top-4/1 `158×/634×`) |
| [`tbcr/`](tbcr/) | `v0.1` | `—` | Preprints (EN/JA PDF+MD), zero-LLM-call `tbcr_core.py`, 8 figures & LoCoMo-10 (`gpt-6.2-sol` `0.7051` @ `−92.35%` / `0.6815` @ `−98.34%`, `Qwen3.6` `59.63%` vs `56.05%`, `Inkling-2.6bpw` `40.51%` vs `37.44%`), LongMemEval-S (`43.00%` @ `−99.33%`) & WikiBigEdit T1 (`99–100%` Update EM) artifacts |
| [`pclq/`](pclq/) | `v1.0` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (7 theorems, `0 sorry`), `N=16,384` (`G_4⊗G_4096`) 0-ANS dual-ended `p_s`-split 4 KB 10-bit Fast-LUT codec (`0.1189–0.1652 dB` Shannon gap across `1.5–8.0 bpw`, `12.9–21.7 min` `L=16` / `48.5–57.0 min` `L=64` 30B single RTX 5070 Ti), EN/JA SVG+PNG figures & raw JSON results |

> **Note**: New versions and future research topics are maintained exclusively in this repository (`Zenodo Archive` column is `—` for future additions).

## Verifying Lean 4.36.0 Proofs

All `.lean` files are standalone (zero Mathlib dependencies) and compile directly with Lean 4.36.0:

```bash
lean <topic>/lean/<Proofs>.lean
```

## License

This repository is licensed under the **MIT License** (`SPDX-License-Identifier: MIT`, Copyright (c) 2026-2027 Altena Works). See [`LICENSE`](LICENSE) for full terms.
