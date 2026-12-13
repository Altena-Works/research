# Altena-Works Research Preprints & Formal Proofs

This repository collects standalone research preprints (English & Japanese PDFs), standalone Lean 4.36.0 formal proofs (`0 sorry`, zero Mathlib), experiment scripts, and intermediate evaluation artifacts organized by research topic.

| Topic Folder | Latest Version | Concept DOI (Zenodo) | Contents |
| :--- | :---: | :--- | :--- |
| [`negative-space/`](negative-space/) | `v0.8` | `10.5281/zenodo.25126887` | Preprints (EN/JA), Lean 4.36.0 proofs, raw JSONL logs & scripts |
| [`rper/`](rper/) | `v0.3` | `10.5281/zenodo.25142881` | Preprints (EN/JA), Lean 4.36.0 proofs, benchmark scripts & JSON results |
| [`hierarchical-session-memory/`](hierarchical-session-memory/) | `v0.3` | `10.5281/zenodo.25143423` | Preprints (EN/JA), Lean 4.36.0 proofs, Gate 3A–3C scripts & JSON results |
| [`closed-loop-rsi/`](closed-loop-rsi/) | `v0.2` | `10.5281/zenodo.25146536` | Preprints (EN/JA), Lean 4.36.0 proofs, 3-arm & replication scripts & JSON results |
| [`phase-cp-ecpbc/`](phase-cp-ecpbc/) | `v0.3` | `10.5281/zenodo.25148415` | Preprints (EN/JA), Lean 4.36.0 proofs, Gate E0/E1 & 2×2 edit-robustness scripts & JSON results |

## Verifying Lean 4.36.0 Proofs

All `.lean` files are standalone (zero Mathlib dependencies) and compile directly with Lean 4.36.0:

```bash
lean <topic>/lean/<Proofs>.lean
```
