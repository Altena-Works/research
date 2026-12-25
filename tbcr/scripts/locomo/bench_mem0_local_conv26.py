"""Controlled local evaluation of official mem0ai==2.2.1 on LoCoMo conv-26 (199 questions)
using local Qwen3.6-35B-A3B-UD-IQ3_S.gguf (llama-server on GPU 0) + local e5-large-v2 +
in-memory Qdrant. Measures BOTH ingestion cost (time + memory count) and QA accuracy/latency.
Saves ONLY compact summary JSON.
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

os.environ["OPENAI_API_KEY"] = "local-dummy"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_locomo_inkling_all as ba

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"
PORT = 18103
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "mem0_local_conv26.json"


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
    prompt = (
        "Answer the question based ONLY on the retrieved memories below. "
        "If the answer is not mentioned, reply 'Not mentioned'. "
        "Reply with only the short factual answer.\n\n"
        f"{ctx}\n\n"
        f"Question: {question}"
    )
    body = {
        "model": "qwen3.6",
        "messages": [{"role": "user", "content": prompt}],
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


def main():
    from mem0 import Memory

    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))
    conv = next(c for c in dataset if c["sample_id"] == "conv-26")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT),
        "--ctx-size", "12288", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "32",
    ]
    print(f"[Mem0-Local] Starting llama-server (Qwen3.6-35B-A3B-UD-IQ3_S, port {PORT})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "qwen3.6",
                    "openai_base_url": f"{BASE_URL}/v1",
                    "api_key": "local-dummy",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            },
            "embedder": {
                "provider": "huggingface",
                "config": {
                    "model": "intfloat/e5-large-v2",
                    "embedding_dims": 1024,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "locomo_conv26",
                    "embedding_model_dims": 1024,
                    "on_disk": False,
                },
            },
        }
        mem = Memory.from_config(config)

        # Ingest conv-26 session by session via official mem0.add()
        cd = conv["conversation"]
        sess_keys = sorted(
            [k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        print(f"[Mem0-Local] Ingesting conv-26 ({len(sess_keys)} sessions) via official mem0.add()...", flush=True)
        t_ing = time.time()
        add_calls = 0
        for sk in sess_keys:
            dt_str = cd.get(f"{sk}_date_time", "")
            lines = [f"[{dt_str}] {t.get('speaker','User')}: {t.get('text','')}" for t in cd[sk] if t.get("text")]
            # Chunk by 6 turns to stay within 4096 ctx for mem0 extraction prompt
            for i in range(0, len(lines), 6):
                chunk = "\n".join(lines[i:i + 6])
                try:
                    mem.add(chunk, user_id="conv-26")
                except Exception as e:
                    print(f"  [warn] mem.add failed on {sk}[{i}]: {e}", flush=True)
                add_calls += 1
        ing_s = time.time() - t_ing
        all_mems = mem.get_all(filters={"user_id": "conv-26"})
        n_mems = len(all_mems.get("results", all_mems) if isinstance(all_mems, dict) else all_mems)
        print(f"[Mem0-Local] Ingested in {ing_s:.1f}s ({add_calls} mem.add calls, {n_mems} stored memories)", flush=True)

        # Query all 199 questions
        scores, toks, lats = [], [], []
        by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        for qa in conv["qa"]:
            q = qa["question"]
            gold = str(qa.get("answer", ""))
            cat = int(qa["category"])
            t_r = time.time()
            res = mem.search(q, filters={"user_id": "conv-26"}, limit=8)
            ret_lat = time.time() - t_r
            hits = res.get("results", res) if isinstance(res, dict) else res
            ctx = "\n".join(f"- {h.get('memory', '')}" for h in hits if isinstance(h, dict) and h.get("memory"))
            pred, in_tok, llm_lat = call_chat(ctx or "(none)", q)
            sc = ba.score_locomo(pred, gold, cat)
            scores.append(sc)
            toks.append(in_tok)
            lats.append(ret_lat + llm_lat)
            by_cat[cat].append(sc)

        c14 = [s for k in (1, 2, 3, 4) for s in by_cat[k]]
        summary = {
            "method": "Official mem0ai==2.2.1 (Qwen3.6-35B-A3B-UD-IQ3_S + e5-large-v2 + Qdrant)",
            "conv": "conv-26",
            "n": len(scores),
            "ingest_s": round(ing_s, 1),
            "mem_add_calls": add_calls,
            "stored_memories": n_mems,
            "score": round(100.0 * float(np.mean(scores)), 2),
            "score_c1_c4": round(100.0 * float(np.mean(c14)), 2),
            "by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in by_cat.items()},
            "avg_input_tokens": round(float(np.mean(toks)), 1),
            "avg_latency_s": round(float(np.mean(lats)), 3),
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== Official Mem0 (Local Qwen3.6-35B-A3B-UD-IQ3_S, conv-26) DONE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
