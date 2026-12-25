"""Evaluate Full Context on local Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (same exact model,
quantization, prompt style, enable_thinking=False, temperature=0.0 as bench_qwen36_tbcr.py)
across all 1,986 LoCoMo questions.
Uses KV cache quantization (-ctk q8_0 -ctv q8_0) + --ctx-size 36864 on single GPU 0 (with
partial CPU offload if needed) to avoid 2-GPU simultaneous load.
Saves ONLY compact summary JSON (no raw per-question logs).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_locomo_inkling_all as ba

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
PORT = 18097
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36"
OUT_JSON = OUT_DIR / "full_qwen36_all1986.json"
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


def build_full_conv_text(conv: dict) -> str:
    cd = conv["conversation"]
    sess_keys = sorted(
        [k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )
    lines = []
    for sk in sess_keys:
        dt_str = cd.get(f"{sk}_date_time", "")
        if dt_str:
            lines.append(f"=== {dt_str} ===")
        for turn in cd[sk]:
            txt = turn.get("text", "")
            if txt:
                lines.append(f"{turn.get('speaker', 'User')}: {txt}")
    return "\n".join(lines)


def call_chat(full_ctx: str, question: str) -> tuple[str, int, float]:
    t0 = time.time()
    user_msg = (
        "Answer the question based ONLY on the conversation below. "
        "If the answer is not mentioned, reply 'Not mentioned'. "
        "Reply with only the short factual answer.\n\n"
        f"{full_ctx}\n\n"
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
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    ans = txt.splitlines()[0].strip() if txt else ""
    in_tok = int(data.get("usage", {}).get("prompt_tokens", 0))
    return ans, in_tok, time.time() - t0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))

    # Resumable per conversation
    state = {"model": "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (RTX 4080, Full Context, enable_thinking=False, temperature=0.0)", "per_conversation": {}}
    if OUT_JSON.exists():
        state = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        ba.LLAMA_SERVER,
        "-m", GGUF_PATH,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--ctx-size", "40960",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-ngl", "32",
    ]
    print(f"[Full + Qwen3.6] Starting llama-server on GPU 0 (port {PORT}, ctx=40960, q8_0 KV)...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        print("[Full + Qwen3.6] llama-server ready! Evaluating all 1,986 questions...", flush=True)

        for conv in dataset:
            sid = conv["sample_id"]
            if sid in state["per_conversation"]:
                print(f"  [skip] {sid} already done", flush=True)
                continue
            full_ctx = build_full_conv_text(conv)
            scores, toks, lats = [], [], []
            by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
            for qa in conv["qa"]:
                q = qa["question"]
                gold = str(qa.get("answer", ""))
                cat = int(qa["category"])
                pred, in_tok, llm_lat = "", 0, 0.0
                for attempt in range(3):
                    try:
                        pred, in_tok, llm_lat = call_chat(full_ctx, q)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(1.0)
                sc = ba.score_locomo(pred, gold, cat)
                scores.append(sc)
                toks.append(in_tok)
                lats.append(llm_lat)
                by_cat[cat].append(sc)

            c14 = [s for k in (1, 2, 3, 4) for s in by_cat[k]]
            state["per_conversation"][sid] = {
                "n": len(scores),
                "score": round(100.0 * float(np.mean(scores)), 2),
                "score_c1_c4": round(100.0 * float(np.mean(c14)), 2) if c14 else 0.0,
                "by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) if v else 0.0 for k, v in by_cat.items()},
                "avg_input_tokens": round(float(np.mean(toks)), 1),
                "avg_latency_s": round(float(np.mean(lats)), 3),
            }
            OUT_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            pc = state["per_conversation"][sid]
            print(
                f"  {sid}: all={pc['score']:.2f}% (c1-4={pc['score_c1_c4']:.2f}%) "
                f"{pc['by_cat']} | tok={pc['avg_input_tokens']} | lat={pc['avg_latency_s']}s",
                flush=True,
            )

        # Aggregate all 1,986q
        pcs = state["per_conversation"]
        tot_n = sum(v["n"] for v in pcs.values())
        all_sc = sum(v["score"] * v["n"] for v in pcs.values()) / max(1, tot_n)
        all_tok = sum(v["avg_input_tokens"] * v["n"] for v in pcs.values()) / max(1, tot_n)
        all_lat = sum(v["avg_latency_s"] * v["n"] for v in pcs.values()) / max(1, tot_n)
        held_n = sum(v["n"] for k, v in pcs.items() if k not in DEV_IDS)
        held_sc = sum(v["score"] * v["n"] for k, v in pcs.items() if k not in DEV_IDS) / max(1, held_n)
        state["all_1986"] = {
            "n": tot_n,
            "score": round(all_sc, 2),
            "avg_input_tokens": round(all_tok, 1),
            "avg_latency_s": round(all_lat, 3),
        }
        state["heldout_1489_score"] = round(held_sc, 2)
        OUT_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Full + Qwen3.6-35B-A3B] DONE! All 1,986q: {all_sc:.2f}% | held-out: {held_sc:.2f}% | tok={all_tok:.1f} | lat={all_lat:.3f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
