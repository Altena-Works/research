"""Evaluate TBCR (v3) on LongMemEval-S (500 questions, ~115K-token haystack per question)
using local Qwen3.6-35B-A3B-UD-IQ3_S.gguf (RTX 4080, enable_thinking=False, temperature=0.0).

Two-phase single-GPU execution:
  Phase 1: For each of 500 questions, index its haystack_sessions with TBCRCore and retrieve
           compact context (~600 tok/q vs ~115K haystack, -99.5% tokens), then free GPU VRAM.
  Phase 2: Answer all 500 questions + run deterministic LLM-as-a-Judge on Qwen3.6-35B-A3B-UD-IQ3_S.
Saves ONLY compact summary JSON (no raw per-question logs).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import bench_locomo_inkling_all as ba
from tbcr_core import TBCRCore

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"
PORT = 18102
BASE_URL = f"http://127.0.0.1:{PORT}"
DATA_PATH = Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "longmemeval_s_cleaned.json"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "longmemeval_s_tbcr_qwen36.json"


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


def call_chat(prompt: str, max_tokens: int = 48) -> tuple[str, int, float]:
    t0 = time.time()
    body = {
        "model": "qwen3.6",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    ans = txt.splitlines()[0].strip() if txt else ""
    in_tok = int(data.get("usage", {}).get("prompt_tokens", 0))
    return ans, in_tok, time.time() - t0


def judge_lme(q: str, gold: str, pred: str, q_type: str) -> int:
    is_abs = q_type.endswith("_abs") or "not mentioned" in gold.lower()
    if is_abs:
        return 1 if ba.ADV_RE.search(pred) else 0
    em, _ = ba.bw.em_f1(pred, gold)
    if em == 1.0:
        return 1
    if not pred or ba.ADV_RE.search(pred):
        return 0
    prompt = (
        "Grade whether the Model Answer is factually correct compared to the Gold Answer for the Question.\n"
        "Allow equivalent date/number formats and minor paraphrases. Reply with ONLY '1' (correct) or '0' (wrong).\n\n"
        f"Question: {q}\nGold Answer: {gold}\nModel Answer: {pred}\nScore (0 or 1):"
    )
    txt, _, _ = call_chat(prompt, max_tokens=4)
    m = re.search(r"[01]", txt)
    return int(m.group(0)) if m else 0


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    items = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    print(f"[LME-S] Loaded {len(items)} questions. Phase 1: TBCR retrieval on GPU 0...", flush=True)

    # Disable speaker-swap abstention for User/Assistant LME-S (tau_swap=None), keep relevance floor
    core = TBCRCore(device="cuda:0", tau_swap=None, tau_alt=-1.0, tau_rel=-6.5)
    precomp = []
    haystack_words_list = []
    t_p1 = time.time()
    for idx, it in enumerate(items):
        core.reset()
        hs_words = 0
        for s_id, dt, sess in zip(it["haystack_session_ids"], it["haystack_dates"], it["haystack_sessions"]):
            for turn in sess:
                txt = (turn.get("content") or "").strip()
                if txt:
                    sp = "User" if turn.get("role") == "user" else "Assistant"
                    hs_words += len(txt.split())
                    core.on_turn_complete(speaker=sp, text=txt, session_id=s_id, timestamp=dt)
        haystack_words_list.append(hs_words)
        q = it["question"]
        q_date = it.get("question_date", "")
        new_msgs, meta = core.before_llm_request([{"role": "user", "content": q}], q, top_k=8)
        ctx = "" if meta.get("abstained") else new_msgs[0]["content"].replace("Relevant past context:\n", "", 1)
        precomp.append({
            "question": q,
            "question_date": q_date,
            "question_type": it["question_type"],
            "answer": str(it["answer"]),
            "abstained": bool(meta.get("abstained")),
            "ctx": ctx,
            "ret_lat": float(meta.get("latency_s", 0.0)),
        })
        if (idx + 1) % 50 == 0 or idx + 1 == len(items):
            print(f"  [Phase 1] {idx+1}/{len(items)} done ({time.time()-t_p1:.1f}s)", flush=True)

    del core
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2: Answer + Judge on Qwen3.6-35B-A3B-UD-IQ3_S
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "4096", "-ngl", "99"]
    print(f"[LME-S] Phase 2: Starting llama-server (Qwen3.6-35B-A3B-UD-IQ3_S, port {PORT})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        print("[LME-S] llama-server ready! Answering & judging 500 questions...", flush=True)
        judge_scores, f1_scores, toks, lats = [], [], [], []
        by_type: dict[str, list[int]] = {}

        for idx, it in enumerate(precomp):
            if it["abstained"]:
                pred, in_tok, llm_lat = "Not mentioned", 0, 0.0
            else:
                prompt = (
                    "Answer the question based ONLY on the retrieved chat history below. "
                    "If the answer is not mentioned, reply 'Not mentioned'. "
                    "Reply concisely with only the factual answer.\n\n"
                    f"Current Date: {it['question_date']}\n\n"
                    f"{it['ctx']}\n\n"
                    f"Question: {it['question']}"
                )
                pred, in_tok, llm_lat = call_chat(prompt, max_tokens=48)
            _, f1 = ba.bw.em_f1(pred, it["answer"])
            js = judge_lme(it["question"], it["answer"], pred, it["question_type"])
            judge_scores.append(js)
            f1_scores.append(f1)
            toks.append(in_tok)
            lats.append(it["ret_lat"] + llm_lat)
            by_type.setdefault(it["question_type"], []).append(js)
            if (idx + 1) % 100 == 0 or idx + 1 == len(precomp):
                print(f"  [Phase 2] {idx+1}/500 | running Judge={100.0*np.mean(judge_scores):.2f}% | tok={np.mean(toks):.1f}", flush=True)

        avg_hs_tok = float(np.mean(haystack_words_list)) * 1.35
        avg_in_tok = float(np.mean(toks))
        summary = {
            "dataset": "LongMemEval-S (500 questions)",
            "model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf (RTX 4080, enable_thinking=False, temperature=0.0)",
            "n": len(precomp),
            "llm_judge_acc": round(100.0 * float(np.mean(judge_scores)), 2),
            "strict_f1": round(100.0 * float(np.mean(f1_scores)), 2),
            "by_question_type": {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(by_type.items())},
            "avg_haystack_tokens_est": round(avg_hs_tok, 1),
            "avg_input_tokens": round(avg_in_tok, 1),
            "token_reduction_pct": round(100.0 * (1.0 - avg_in_tok / max(1.0, avg_hs_tok)), 2),
            "avg_latency_s": round(float(np.mean(lats)), 3),
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== LongMemEval-S (Qwen3.6-35B-A3B-UD-IQ3_S + TBCR) DONE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
