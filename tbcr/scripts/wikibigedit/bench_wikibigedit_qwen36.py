"""Evaluate TBCR + local Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf on WikiBigEdit T1 (N=10,000 facts,
n=100 evenly spaced sample, exact SQuAD-normalised EM / F1 / loc_keep protocol of wtable-lm).
Two-phase single-GPU execution (RTX 4080, 0 API cost).
Saves ONLY compact summary JSON.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import bench_wikibigedit as bw
import bench_locomo_inkling_all as ba
from tbcr_core import TBCRCore

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
PORT = 18100
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "wikibigedit_qwen36_n10000.json"


def wait_server(timeout_s: float = 120.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server did not become healthy in time")


def call_chat(sys_prompt: str, user_prompt: str) -> tuple[str, int, float]:
    t0 = time.time()
    body = {
        "model": "qwen3.6",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 24,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    ans = txt.splitlines()[0].strip() if txt else ""
    in_tok = int(data.get("usage", {}).get("prompt_tokens", 0))
    return ans, in_tok, time.time() - t0


def main():
    from datasets import load_dataset

    print("[WBE-Qwen3.6] Loading lukasthede/WikiBigEdit (first N=10,000 facts)...", flush=True)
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
    print(f"[WBE-Qwen3.6] Loaded {len(facts)} facts. Indexing with TBCRCore (non-episodic) on GPU 0...", flush=True)

    # Phase 1: Index 10,000 facts + retrieve for n=100 evenly spaced sample on GPU 0
    t_idx = time.time()
    core = TBCRCore(device="cuda:0")
    for i, f in enumerate(facts):
        core.on_turn_complete(speaker="Fact", text=f"{f['update']} {f['ans']}", session_id=None, meta={"idx": i})
    core._ensure_index()
    idx_s = time.time() - t_idx
    print(f"[WBE-Qwen3.6] Indexed {len(facts)} facts in {idx_s:.2f}s ({1000.0*idx_s/len(facts):.2f} ms/fact)", flush=True)

    eval_indices = np.linspace(0, len(facts) - 1, 100, dtype=int).tolist()
    q_types = ("update", "rephrase", "personas", "loc")
    prompts = []
    loc_unchanged = 0
    t_ret = time.time()
    for fi in eval_indices:
        f = facts[fi]
        prompts.append((fi, "loc_pre", bw.SYSTEM_BASE, f"Question: {f['loc']}\nAnswer:", f["ans"]))
        for qt in q_types:
            q_txt = f[qt]
            new_msgs, meta = core.before_llm_request([{"role": "user", "content": q_txt}], q_txt, top_k=3)
            if meta.get("abstained"):
                if qt == "loc":
                    loc_unchanged += 1
                prompts.append((fi, qt, bw.SYSTEM_BASE, f"Question: {q_txt}\nAnswer:", f["ans"]))
            else:
                ctx = new_msgs[0]["content"].replace("Relevant past context:\n", "", 1)
                sys_mem = "Answer the question concisely with only the short factual answer. If an updated fact directly answers the question, use it; otherwise answer from your general knowledge."
                prompts.append((fi, qt, sys_mem, f"Updated facts:\n{ctx}\n\nQuestion: {q_txt}\nAnswer:", f["ans"]))
    ret_s = time.time() - t_ret
    print(f"[WBE-Qwen3.6] Retrieved 400 queries in {ret_s:.2f}s ({1000.0*ret_s/400:.1f} ms/q), loc_prompt_unchanged={loc_unchanged}%", flush=True)

    del core
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2: Answer with Qwen3.6-35B-A3B-UD-IQ3_XXS on GPU 0
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "2048", "-ngl", "99"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        print("[WBE-Qwen3.6] llama-server ready! Answering 500 prompts...", flush=True)
        answers: dict[tuple[int, str], str] = {}
        toks, lats = [], []
        for fi, qt, sp, up, _ in prompts:
            ans, tk, lt = call_chat(sp, up)
            answers[(fi, qt)] = ans
            if qt != "loc_pre":
                toks.append(tk)
                lats.append(lt)

        metrics = {qt: {"em": [], "f1": []} for qt in ("update", "rephrase", "personas")}
        first10_em = []
        loc_keep = []
        for fi in eval_indices:
            gold = facts[fi]["ans"]
            for qt in ("update", "rephrase", "personas"):
                em, f1 = bw.em_f1(answers[(fi, qt)], gold)
                metrics[qt]["em"].append(em)
                metrics[qt]["f1"].append(f1)
                if qt == "update" and fi < 1000:
                    first10_em.append(em)
            em_l, _ = bw.em_f1(answers[(fi, "loc")], answers[(fi, "loc_pre")])
            loc_keep.append(em_l)

        summary = {
            "model": "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (RTX 4080, enable_thinking=False, temperature=0.0)",
            "n_facts": len(facts),
            "n_eval": len(eval_indices),
            "index_ms_per_fact": round(1000.0 * idx_s / len(facts), 2),
            "retrieval_ms_per_q": round(1000.0 * ret_s / 400.0, 1),
            "update_em": round(100.0 * float(np.mean(metrics["update"]["em"])), 2),
            "rephrase_em": round(100.0 * float(np.mean(metrics["rephrase"]["em"])), 2),
            "persona_em": round(100.0 * float(np.mean(metrics["personas"]["em"])), 2),
            "first10_retention_em": round(100.0 * float(np.mean(first10_em)), 2) if first10_em else 0.0,
            "loc_prompt_unchanged": round(float(loc_unchanged), 2),
            "loc_keep_em": round(100.0 * float(np.mean(loc_keep)), 2),
            "avg_input_tokens": round(float(np.mean(toks)), 1),
            "avg_llm_latency_s": round(float(np.mean(lats)), 3),
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== WikiBigEdit T1 (Qwen3.6-35B-A3B + TBCR) DONE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
