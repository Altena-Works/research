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
| [`prompt0-reversible-control/`](prompt0-reversible-control/) | `v0.1` | `—` | Preprints (EN/JA), Lean 4.36.0 proofs, Woodbury P_λ + latched g_c 2×2 unseen-OOD scripts, CUDA kernel & JSON results |
| [`fourd/`](fourd/) | `v0.3` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (6 theorems), 3-seed Colab L4 + CUDA sm_89 + H=8..64 resonance + Pure-Rust Complex-WY-Spec & Gauge-Manifold |
| [`local-intervention-4d/`](local-intervention-4d/) | `v0.3` | `—` | Preprints (EN/JA PDF+MD), Lean 4.36.0 proofs (6 theorems), dual-backbone K=64 (28,800) + G2 + closed-loop + L vs H_ext + persona isolation results |

> **Note**: New versions and future research topics are maintained exclusively in this repository (`Zenodo Archive` column is `—` for future additions).

## Verifying Lean 4.36.0 Proofs

All `.lean` files are standalone (zero Mathlib dependencies) and compile directly with Lean 4.36.0:

```bash
lean <topic>/lean/<Proofs>.lean
```
