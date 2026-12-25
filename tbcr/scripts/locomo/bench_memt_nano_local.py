"""Evaluate MemT-1.0-Nano standalone locally on LoCoMo (all 1,986 questions)
using Brishen/llama.cpp (memt-native-memory branch) + MemT-1.0-Nano-Q4_K_M.gguf.
Protocol:
  - Ingest each LoCoMo conversation session-by-session into native memory (`memory_id=sid`,
    `memory_documents=[session_texts...]`, `enable_thinking=False`).
  - Query each question with `memory_id=sid`, `memory_commit=False`, `temperature=0.0`,
    `max_tokens=32`, `enable_thinking=False` (zero plaintext history in prompt!).
  - Resumable per conversation; saves ONLY compact summary JSON.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_locomo_inkling_all as ba

MEMT_SERVER = os.environ.get("MEMT_LLAMA_SERVER_BIN", "llama-server")
MEMT_GGUF = os.environ.get("TBCR_MODELS_DIR", "./models") + "/MemT-1.0-Nano-Q4_K_M.gguf"
PORT = 18101
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "memt_nano_local_all1986.json"
DEV_IDS = {"conv-26", "conv-30", "conv-41"}


def wait_server(timeout_s: float = 180.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("memt llama-server did not become healthy in time")


def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def build_sessions(conv: dict) -> list[str]:
    cd = conv["conversation"]
    sess_keys = sorted(
        [k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )
    sessions = []
    for sk in sess_keys:
        dt_str = cd.get(f"{sk}_date_time", "")
        lines = [f"=== {dt_str} ==="] if dt_str else []
        for turn in cd[sk]:
            txt = turn.get("text", "")
            if txt:
                lines.append(f"{turn.get('speaker', 'User')}: {txt}")
        if lines:
            sessions.append("\n".join(lines))
    return sessions


def ingest_conv(sid: str, sessions: list[str]) -> float:
    t0 = time.time()
    # Write all sessions into MemT native memory state via memory_documents
    post_json(
        "/v1/chat/completions",
        {
            "model": "memt",
            "messages": [{"role": "user", "content": "Acknowledge."}],
            "memory_id": sid,
            "memory_documents": sessions,
            "memory_commit": False,
            "temperature": 0.0,
            "max_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=600,
    )
    return time.time() - t0


def query_memt(sid: str, question: str) -> tuple[str, int, float]:
    t0 = time.time()
    prompt = (
        "Answer the question using only the conversation stored in your memory. "
        "If the answer is not mentioned, reply 'Not mentioned'. "
        "Reply with only the short factual answer.\n\n"
        f"Question: {question}"
    )
    data = post_json(
        "/v1/chat/completions",
        {
            "model": "memt",
            "messages": [{"role": "user", "content": prompt}],
            "memory_id": sid,
            "memory_commit": False,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=180,
    )
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    ans = txt.splitlines()[0].strip() if txt else ""
    in_tok = int(data.get("usage", {}).get("prompt_tokens", 0))
    return ans, in_tok, time.time() - t0


def erase_memt(sid: str):
    try:
        post_json(f"/memory/{sid}?action=erase", {}, timeout=30)
    except Exception:
        pass


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))

    state = {
        "model": "MemT-1.0-Nano-Q4_K_M.gguf (Brishen/llama.cpp memt-native-memory, GPU 0 -ngl 24, enable_thinking=False, temperature=0.0)",
        "per_conversation": {},
    }
    if OUT_JSON.exists():
        state = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        MEMT_SERVER,
        "-m", MEMT_GGUF,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--ctx-size", "4096",
        "-ngl", "24",
        "--jinja",
    ]
    print(f"[MemT-Local] Starting MemT-1.0-Nano-Q4_K_M on GPU 0 (-ngl 24, port {PORT})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=180.0)
        print("[MemT-Local] Server ready! Evaluating LoCoMo...", flush=True)

        for conv in dataset:
            sid = conv["sample_id"]
            if sid in state["per_conversation"]:
                print(f"  [skip] {sid} already done", flush=True)
                continue
            sessions = build_sessions(conv)
            erase_memt(sid)
            ing_s = ingest_conv(sid, sessions)
            print(f"  [ingest] {sid}: {len(sessions)} sessions committed in {ing_s:.1f}s", flush=True)

            scores, toks, lats = [], [], []
            by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
            for qa in conv["qa"]:
                q = qa["question"]
                gold = str(qa.get("answer", ""))
                cat = int(qa["category"])
                pred, in_tok, lat = query_memt(sid, q)
                sc = ba.score_locomo(pred, gold, cat)
                scores.append(sc)
                toks.append(in_tok)
                lats.append(lat)
                by_cat[cat].append(sc)

            erase_memt(sid)
            c14 = [s for k in (1, 2, 3, 4) for s in by_cat[k]]
            state["per_conversation"][sid] = {
                "n": len(scores),
                "ingest_s": round(ing_s, 2),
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
        print(f"\n[MemT-Local] DONE! All 1,986q: {all_sc:.2f}% | held-out: {held_sc:.2f}% | tok={all_tok:.1f} | lat={all_lat:.3f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
