"""Evaluate TBCR (v3) on Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (same backbone as MemT-1.0-Nano,
thinking disabled, temperature=0.0) across all 1,986 LoCoMo questions.

Two-phase single-GPU execution (RTX 4080, 16 GB VRAM) to avoid VRAM contention & 2-GPU bus load:
  Phase 1: Precompute TBCR contexts for all 1,986 questions on GPU 0, then free GPU VRAM.
  Phase 2: Launch llama-server with Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (13.21 GB) on GPU 0 alone
           and answer all 1,986 questions via /v1/chat/completions (enable_thinking=False).
Saves ONLY compact summary JSON (no raw per-question logs).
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

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import bench_locomo_inkling_all as ba
from tbcr_core import TBCRCore

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
PORT = 18096
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36"
OUT_JSON = OUT_DIR / "tbcr_qwen36_all1986.json"
DEV_IDS = {"conv-26", "conv-30", "conv-41"}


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


def call_chat(ctx: str, question: str) -> tuple[str, int, float]:
    t0 = time.time()
    user_msg = (
        "Answer the question based ONLY on the retrieved conversation excerpts below. "
        "If the answer is not mentioned, reply 'Not mentioned'. "
        "Reply with only the short factual answer.\n\n"
        f"{ctx}\n\n"
        f"Question: {question}"
    )
    body = {
        "model": "qwen3.6",
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "max_tokens": 32,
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


def precompute_tbcr(dataset: list[dict]) -> dict[str, list[dict]]:
    print("[Phase 1] Precomputing TBCR v3 contexts for all 1,986 questions on GPU 0...", flush=True)
    core = TBCRCore(device="cuda:0", tau_swap=-2.654, tau_alt=-1.0, tau_rel=-5.281)
    cached: dict[str, list[dict]] = {}
    for conv in dataset:
        sid = conv["sample_id"]
        core.reset()
        cd = conv["conversation"]
        sess_keys = sorted(
            [k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        for sk in sess_keys:
            dt_str = cd.get(f"{sk}_date_time", "")
            for turn in cd[sk]:
                if turn.get("text"):
                    core.on_turn_complete(speaker=turn.get("speaker", "User"), text=turn["text"], session_id=sk, timestamp=dt_str)
        items = []
        for qa in conv["qa"]:
            q = qa["question"]
            new_msgs, meta = core.before_llm_request([{"role": "user", "content": q}], q, top_k=6)
            ctx = "" if meta.get("abstained") else new_msgs[0]["content"].replace("Relevant past context:\n", "", 1)
            items.append({
                "question": q,
                "answer": str(qa.get("answer", "")),
                "category": int(qa["category"]),
                "abstained": bool(meta.get("abstained")),
                "ctx": ctx,
                "ret_lat": float(meta.get("latency_s", 0.0)),
            })
        cached[sid] = items
        print(f"  [precompute] {sid}: {len(items)}q done", flush=True)

    del core
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[Phase 1] Done & GPU VRAM freed!", flush=True)
    return cached


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))
    cached = precompute_tbcr(dataset)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        ba.LLAMA_SERVER,
        "-m", GGUF_PATH,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--ctx-size", "4096",
        "-ngl", "99",
    ]
    print(f"[Phase 2] Starting llama-server (Qwen3.6-35B-A3B-UD-IQ3_XXS) on GPU 0 (port {PORT})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        print("[Phase 2] llama-server ready! Evaluating all 1,986 questions...", flush=True)

        per_conv = {}
        all_scores, all_toks, all_lats = [], [], []
        by_cat_all: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}

        for conv in dataset:
            sid = conv["sample_id"]
            scores, toks, lats = [], [], []
            by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
            abs_cnt = 0

            for it in cached[sid]:
                if it["abstained"]:
                    abs_cnt += 1
                    pred, in_tok, llm_lat = "Not mentioned", 0, 0.0
                else:
                    pred, in_tok, llm_lat = "", 0, 0.0
                    for attempt in range(3):
                        try:
                            pred, in_tok, llm_lat = call_chat(it["ctx"], it["question"])
                            break
                        except Exception:
                            if attempt == 2:
                                raise
                            time.sleep(1.0)
                sc = ba.score_locomo(pred, it["answer"], it["category"])
                lat = it["ret_lat"] + llm_lat
                scores.append(sc)
                toks.append(in_tok)
                lats.append(lat)
                by_cat[it["category"]].append(sc)
                all_scores.append(sc)
                all_toks.append(in_tok)
                all_lats.append(lat)
                by_cat_all[it["category"]].append(sc)

            c14 = [s for k in (1, 2, 3, 4) for s in by_cat[k]]
            per_conv[sid] = {
                "n": len(scores),
                "score": round(100.0 * float(np.mean(scores)), 2),
                "score_c1_c4": round(100.0 * float(np.mean(c14)), 2) if c14 else 0.0,
                "by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) if v else 0.0 for k, v in by_cat.items()},
                "avg_input_tokens": round(float(np.mean(toks)), 1),
                "avg_latency_s": round(float(np.mean(lats)), 3),
                "abstain_rate": round(100.0 * abs_cnt / max(1, len(scores)), 2),
            }
            print(
                f"  {sid}: all={per_conv[sid]['score']:.2f}% (c1-4={per_conv[sid]['score_c1_c4']:.2f}%) "
                f"{per_conv[sid]['by_cat']} | tok={per_conv[sid]['avg_input_tokens']} | lat={per_conv[sid]['avg_latency_s']}s",
                flush=True,
            )

        c14_all = [s for k in (1, 2, 3, 4) for s in by_cat_all[k]]
        held_scores = [per_conv[k]["score"] * per_conv[k]["n"] for k in per_conv if k not in DEV_IDS]
        held_n = sum(per_conv[k]["n"] for k in per_conv if k not in DEV_IDS)

        summary = {
            "model": "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (RTX 4080, enable_thinking=False, temperature=0.0)",
            "all_1986": {
                "n": len(all_scores),
                "score": round(100.0 * float(np.mean(all_scores)), 2),
                "score_c1_c4": round(100.0 * float(np.mean(c14_all)), 2),
                "by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in by_cat_all.items()},
                "avg_input_tokens": round(float(np.mean(all_toks)), 1),
                "avg_latency_s": round(float(np.mean(all_lats)), 3),
            },
            "heldout_1489_score": round(sum(held_scores) / max(1, held_n), 2),
            "per_conversation": per_conv,
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[TBCR + Qwen3.6-35B-A3B] DONE! All 1,986q: {summary['all_1986']['score']:.2f}% (c1-4: {summary['all_1986']['score_c1_c4']:.2f}%) | held-out: {summary['heldout_1489_score']:.2f}%", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
