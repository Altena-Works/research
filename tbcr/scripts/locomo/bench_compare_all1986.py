"""Full 1,986-question LoCoMo evaluation for 4 external baselines:
  - LLMLingua-2 (official microsoft/llmlingua-2-xlm-roberta-large-meetingbank)
  - HippoRAG-PPR (entity-utterance bipartite graph + PPR)
  - SAG-Mem-like (Nov 2026: overlapping 3-turn chunks + lexical expansion)
  - Scalaris-like (Nov 2026: speaker-separated pipeline routing)
on Inkling-2-Mini-Ora-2.6bpw.gguf (RTX 5070 Ti, temperature=0.0).
Saves ONLY compact per-conversation summary JSON (no raw per-question logs), resumable per (method, conv).
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_wikibigedit as bw
import bench_locomo_inkling_all as ba
import bench_compare_llmlingua2_hipporag as bclh
import bench_compare_oct2026 as bco

PORT = 18090
ba.PORT = PORT
ba.BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-inkling" / "baselines_all1986.json"


def load_progress() -> dict:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {"dataset": "LoCoMo all 10 conversations (1,986 questions)", "model": "Inkling-2-Mini-Ora-2.6bpw.gguf (RTX 5070 Ti, temperature=0.0)", "methods": {}}


def save_progress(state: dict):
    OUT_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def recompute_method_agg(mstate: dict):
    pc = mstate["per_conversation"]
    tot_n = sum(v["n"] for v in pc.values())
    if tot_n == 0:
        return
    mstate["completed_n"] = tot_n
    mstate["score"] = round(sum(v["score"] * v["n"] for v in pc.values()) / tot_n, 2)
    mstate["avg_input_tokens"] = round(sum(v["avg_input_tokens"] * v["n"] for v in pc.values()) / tot_n, 1)
    mstate["avg_latency_s"] = round(sum(v["avg_latency_s"] * v["n"] for v in pc.values()) / tot_n, 3)


def eval_conv(qa_list: list[dict], get_ctx_fn) -> dict:
    scores, toks, lats = [], [], []
    by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for qa in qa_list:
        q_text = qa["question"]
        cat = int(qa["category"])
        gold = str(qa.get("answer", ""))
        ctx, r_s = get_ctx_fn(q_text)
        pred, itok, gen_s = ba.call_completion(ba.build_prompt(ctx, q_text), max_tokens=24)
        sc = ba.score_locomo(pred, gold, cat)
        scores.append(sc)
        toks.append(itok)
        lats.append(r_s + gen_s)
        by_cat[cat].append(sc)
    return {
        "n": len(scores),
        "score": round(100.0 * float(np.mean(scores)), 2),
        "by_category": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in by_cat.items() if v},
        "avg_input_tokens": round(float(np.mean(toks)), 1),
        "avg_latency_s": round(float(np.mean(lats)), 3),
    }


def extract_conv_lines(conv: dict) -> tuple[list[str], list[str]]:
    c = conv["conversation"]
    sess_nums = sorted(
        int(k.split("_")[1])
        for k in c
        if k.startswith("session_") and k.split("_")[1].isdigit() and not k.endswith("date_time")
    )
    raw_lines, speakers = [], []
    for sn in sess_nums:
        dt_str = c.get(f"session_{sn}_date_time", "")
        for t in c.get(f"session_{sn}", []):
            spk = t.get("speaker", "")
            raw_lines.append(f"[{dt_str}] {spk}: {t.get('text','')}")
            speakers.append(spk)
    return raw_lines, speakers


def main():
    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))
    state = load_progress()
    for m in ("llmlingua2", "hipporag_ppr", "sag_mem_style", "scalaris_style"):
        state["methods"].setdefault(m, {"completed_n": 0, "score": 0.0, "per_conversation": {}})

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    proc = subprocess.Popen(
        [ba.LLAMA_SERVER, "-m", ba.GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "40960", "-ngl", "99"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ba.wait_for_server(timeout_s=90.0)
        print("[Baselines-All] llama-server ready.", flush=True)

        # 1. LLMLingua-2 across all 10 conversations
        m_ll = state["methods"]["llmlingua2"]
        if len(m_ll["per_conversation"]) < len(dataset):
            lingua = bclh.LLMLingua2Compressor("cuda:0" if torch.cuda.is_available() else "cpu")
            for conv in dataset:
                sid = conv["sample_id"]
                if sid in m_ll["per_conversation"]:
                    continue
                raw_lines, _ = extract_conv_lines(conv)
                comp_ctx, _ = lingua.compress_lines(raw_lines, target_words=260)
                res = eval_conv(conv["qa"], lambda q, c=comp_ctx: (c, 0.0))
                m_ll["per_conversation"][sid] = res
                recompute_method_agg(m_ll)
                save_progress(state)
                print(f"[llmlingua2   ] {sid} done | conv={res['score']:5.2f}% | running={m_ll['score']:5.2f}% ({m_ll['completed_n']}/1986)", flush=True)
            del lingua
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 2. HippoRAG-PPR, SAG-Mem-like, Scalaris-like (share e5-large-v2 retriever)
        retriever = bw.TBCRRetriever("cuda:0" if torch.cuda.is_available() else "cpu")
        for m_name in ("hipporag_ppr", "sag_mem_style", "scalaris_style"):
            ms = state["methods"][m_name]
            for conv in dataset:
                sid = conv["sample_id"]
                if sid in ms["per_conversation"]:
                    continue
                raw_lines, speakers = extract_conv_lines(conv)
                if m_name == "hipporag_ppr":
                    idx_obj = bclh.HippoRAGPPR(retriever, raw_lines)
                    fn = lambda q, obj=idx_obj: ("\n".join(obj.retrieve(q, top_k=5)[0]), 0.0)
                elif m_name == "sag_mem_style":
                    idx_obj = bco.SAGMemStyle(retriever, raw_lines)
                    fn = idx_obj.retrieve
                else:
                    idx_obj = bco.ScalarisStyle(retriever, raw_lines, speakers)
                    fn = idx_obj.retrieve
                res = eval_conv(conv["qa"], fn)
                ms["per_conversation"][sid] = res
                recompute_method_agg(ms)
                save_progress(state)
                print(f"[{m_name:13s}] {sid} done | conv={res['score']:5.2f}% | running={ms['score']:5.2f}% ({ms['completed_n']}/1986)", flush=True)

        print("\n=== ALL 4 EXTERNAL BASELINES (1,986q) COMPLETE ===")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_conversation"} for k, v in state["methods"].items()}, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
