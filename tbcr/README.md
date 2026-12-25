# TBCR: Turn-Boundary Context Reconstruction via Bounded Recall Without Auxiliary LLMs (`v0.1`)

Standalone preprint (**English & Japanese PDFs + full-text YAML-frontmatter Markdown**), unified zero-LLM-call TBCR core middleware (`core/tbcr_core.py`), 8 publication figures, compact verified benchmark summaries (LoCoMo-10, LongMemEval-S, WikiBigEdit T1), and reproducible local evaluation scripts.

> **Related Architecture**: The Strict Total-O(1) KV-cache successor applying TBCR boundary routing directly over compressed hierarchical KV pyramids (0-bit frozen backbone) is maintained at [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo).

## Contents
- `preprint/`: `TBCR_v0_1_{en,ja}.{pdf,md}` (Preprint | December 5, 2026; 17 pp. EN / 21 pp. JA + full searchable YAML-frontmatter Markdown).
- `figs/`: 8 publication figures (`fig-1-architecture.png` through `fig-8-tokens.png`).
- `core/tbcr_core.py`: Unified zero-LLM-call TBCR middleware (hybrid BM25 + `e5-large-v2` RRF, `bge-reranker-v2-m3` contextual reranking, identifier specificity gate, score-variance adaptive packing, counterfactual speaker-swap + split-conformal abstention).
- `results/`: Compact verified summary JSONs across `locomo-gpt62-sol/`, `locomo-inkling/`, `locomo-qwen36/`, `wikibigedit-t1/`, and `pi_tbcr_core_all1986.json` (zero credentials, zero raw logs).
- `scripts/`: Result verification script (`verify_tbcr_results.py`), exact-Fraction LoCoMo verifier (`locomo/compare_locomo.py`), and portable local benchmark runners (`locomo/`, `longmemeval/`, `wikibigedit/`).

## Key Verified Results

| Benchmark | Answering Model | Full Context / Reference | TBCR | Input Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **LoCoMo-10 (1,986q)** | `gpt-6.2-sol` (medium) | `0.7050` *(date-matched, 61.79M tok)* | **`0.7051`** (`2.4k`) / `0.6939` (`1.3k`) / `0.6815` (`0.5k`) | **`−92.35%` / `−95.94%` / `−98.34%`** |
| **LoCoMo-10 (1,986q)** | `Qwen3.6-35B-A3B` (`IQ3_XXS`) | `56.05%` F1+Adv / `61.58%` Judge (`19,668 tok/q`) | **`59.63%`** F1+Adv / **`63.04%`** Judge (`500.6 tok/q`) | **`−97.45%`** (`2.06×` faster) |
| **LoCoMo-10 (1,986q)** | `Inkling-2-Mini-Ora-2.6bpw` | `37.44%` (`29,446 tok/q`) | **`40.51%`** (`520.7 tok/q`, 7 methods) | **`−98.23%`** (`1.36×` faster) |
| **LongMemEval-S (500q)** | `Qwen3.6-35B-A3B` (`IQ3_S`) | ~`105,876 tok/q` haystack | **`43.00%`** Judge / `39.47%` F1 (`711.3 tok/q`) | **`−99.33%`** |
| **WikiBigEdit T1 (`N=10,000`, `n=100`)** | `Qwen3.6-35B-A3B` / `gpt-6.2-sol` | `wtable-lm` EditOverlay (`99.9 / 97.4 / 89.9 / 98.2`) | Upd **`100% / 99%`**, Reph `96% / 93%`, Pers `93% / 86%`, Loc `91% / 85%` | `85.9 / 76.8 tok/q` (`−99.96%` vs Full) |

## Verify Committed Artifacts
```bash
python scripts/verify_tbcr_results.py
```
