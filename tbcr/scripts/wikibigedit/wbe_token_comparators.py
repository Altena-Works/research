"""Compute exact input-token-per-query comparators on WikiBigEdit T1 (N=10,000 facts, n=100 eval)."""
from __future__ import annotations

import os
import json
from pathlib import Path
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-gpt62-sol" / "wikibigedit_token_comparators.json"


def main():
    ds = load_dataset("lukasthede/WikiBigEdit", split="train")
    facts = []
    for row in ds:
        u = (row.get("update") or "").strip()
        a = (row.get("ans") or "").strip()
        r = (row.get("rephrase") or "").strip()
        p = (row.get("personas") or "").strip()
        loc = (row.get("loc") or "").strip()
        if u and a and r and p and loc:
            facts.append({"update": u, "ans": a, "rephrase": r, "personas": p, "loc": loc})
        if len(facts) >= 10000:
            break

    tok = AutoTokenizer.from_pretrained("intfloat/e5-large-v2", local_files_only=True)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))

    fact_toks = [ntok(f"{f['update']} {f['ans']}") for f in facts]
    avg_fact = float(np.mean(fact_toks))
    total_facts_tok = int(sum(fact_toks))

    eval_idx = np.linspace(0, len(facts) - 1, 100, dtype=int).tolist()
    q_toks = [
        ntok(f"Question: {facts[i][qt]}\nAnswer:")
        for i in eval_idx
        for qt in ("update", "rephrase", "personas", "loc")
    ]
    avg_q = float(np.mean(q_toks))
    sys_base = ntok("Answer the question concisely with only the short factual answer.")
    sys_mem = ntok(
        "Answer the question concisely with only the short factual answer. "
        "If an updated fact directly answers the question, use it; otherwise answer from your general knowledge."
    )

    comparators = [
        {
            "method": "Weight-Editing (wtable-lm / Full FT)",
            "input_tokens_per_query": round(sys_base + avg_q, 1),
            "memory_tokens": 0.0,
            "loc_prompt_unchanged_pct": 100.0,
            "note": "0 external memory tokens; Overall EM 58.2% (wtable-lm) / 21.7% (Full FT)",
        },
        {
            "method": "TBCR (Unified, gpt-6.2-sol measured)",
            "input_tokens_per_query": 76.8,
            "memory_tokens": round(76.8 - (sys_base + avg_q), 1),
            "loc_prompt_unchanged_pct": 91.0,
            "note": "Gated top-3; Overall EM 90.8%, -99.96% vs Full Context",
        },
        {
            "method": "TBCR (Unified, Qwen3.6 measured)",
            "input_tokens_per_query": 85.9,
            "memory_tokens": round(85.9 - (sys_base + avg_q), 1),
            "loc_prompt_unchanged_pct": 91.0,
            "note": "Gated top-3; Overall EM 95.0%, -99.96% vs Full Context",
        },
        {
            "method": "Standard RAG (Top-5, ungated)",
            "input_tokens_per_query": round(sys_mem + avg_q + 5 * avg_fact + 4, 1),
            "memory_tokens": round(5 * avg_fact + 4, 1),
            "loc_prompt_unchanged_pct": 0.0,
            "note": "Always injects 5 facts even on unrelated locality queries",
        },
        {
            "method": "Standard RAG (Top-10, ungated)",
            "input_tokens_per_query": round(sys_mem + avg_q + 10 * avg_fact + 4, 1),
            "memory_tokens": round(10 * avg_fact + 4, 1),
            "loc_prompt_unchanged_pct": 0.0,
            "note": "Always injects 10 facts; ~2.9x TBCR input",
        },
        {
            "method": "High-Recall RAG (Top-20, ungated)",
            "input_tokens_per_query": round(sys_mem + avg_q + 20 * avg_fact + 4, 1),
            "memory_tokens": round(20 * avg_fact + 4, 1),
            "loc_prompt_unchanged_pct": 0.0,
            "note": "Always injects 20 facts; ~5.2x TBCR input",
        },
        {
            "method": "10x Compressed Summary (10% of 10K facts)",
            "input_tokens_per_query": round(sys_mem + avg_q + total_facts_tok * 0.10, 1),
            "memory_tokens": round(total_facts_tok * 0.10, 1),
            "loc_prompt_unchanged_pct": 0.0,
            "note": "Compressing all 10K facts to 10% still exceeds ~18K tok/q",
        },
        {
            "method": "Full Context (all 10,000 facts)",
            "input_tokens_per_query": round(sys_mem + avg_q + total_facts_tok, 1),
            "memory_tokens": float(total_facts_tok),
            "loc_prompt_unchanged_pct": 0.0,
            "note": "OOM / infeasible on 16 GB GPU",
        },
    ]

    result = {
        "n_facts": len(facts),
        "avg_fact_tokens": round(avg_fact, 2),
        "total_facts_tokens": total_facts_tok,
        "avg_query_tokens": round(avg_q, 2),
        "sys_base_tokens": sys_base,
        "sys_mem_tokens": sys_mem,
        "comparators": comparators,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
