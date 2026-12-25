"""Deterministic LLM-as-a-Judge across all 1,986 LoCoMo questions for
Qwen3.6-35B-A3B + TBCR vs Full Context using local Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf
(temperature=0.0, enable_thinking=False).
Saves ONLY compact summary JSON to results/locomo-qwen36-20261204/llm_judge_all1986.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_locomo_inkling_all as ba

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
PORT = 18099
BASE_URL = f"http://127.0.0.1:{PORT}"
PREDS_PATH = Path(os.environ.get("TBCR_PREDS_PATH", "./scratch/qwen36_all1986_preds.json"))
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "llm_judge_all1986.json"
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


def judge_one(q: str, gold: str, pred: str, cat: int) -> int:
    if cat == 5:
        return 1 if ba.ADV_RE.search(pred) else 0
    # Fast exact normalized match shortcut
    em, _ = ba.bw.em_f1(pred, gold)
    if em == 1.0:
        return 1
    if not pred or ba.ADV_RE.search(pred):
        return 0
    prompt = (
        "Grade whether the Model Answer is factually equivalent to the Gold Answer for the Question.\n"
        "Allow equivalent date formats (e.g. 'May 7, 2023' == '7 May 2023') and minor paraphrases.\n"
        "Reply with ONLY '1' (correct) or '0' (wrong).\n\n"
        f"Question: {q}\n"
        f"Gold Answer: {gold}\n"
        f"Model Answer: {pred}\n"
        "Score (0 or 1):"
    )
    body = {
        "model": "qwen3.6",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"[01]", txt)
    return int(m.group(0)) if m else 0


def main():
    data = json.loads(PREDS_PATH.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "2048", "-ngl", "99"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(timeout_s=120.0)
        print("[Judge] llama-server ready! Grading all 1,986q (TBCR vs Full)...", flush=True)
        per_conv = {}
        t_all, f_all, t_c14, f_c14 = [], [], [], []
        t_cat: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        f_cat: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: [], 5: []}

        for sid, items in data.items():
            t_sc, f_sc, tc14, fc14 = [], [], [], []
            for it in items:
                jt = judge_one(it["q"], it["gold"], it["tbcr"], it["cat"])
                jf = judge_one(it["q"], it["gold"], it["full"], it["cat"])
                t_sc.append(jt)
                f_sc.append(jf)
                t_all.append(jt)
                f_all.append(jf)
                t_cat[it["cat"]].append(jt)
                f_cat[it["cat"]].append(jf)
                if it["cat"] != 5:
                    tc14.append(jt)
                    fc14.append(jf)
                    t_c14.append(jt)
                    f_c14.append(jf)
            per_conv[sid] = {
                "n": len(items),
                "tbcr_all": round(100.0 * float(np.mean(t_sc)), 2),
                "tbcr_c14": round(100.0 * float(np.mean(tc14)), 2),
                "full_all": round(100.0 * float(np.mean(f_sc)), 2),
                "full_c14": round(100.0 * float(np.mean(fc14)), 2),
            }
            pc = per_conv[sid]
            print(f"  {sid}: TBCR all={pc['tbcr_all']:.2f}% (c1-4={pc['tbcr_c14']:.2f}%) | Full all={pc['full_all']:.2f}% (c1-4={pc['full_c14']:.2f}%)", flush=True)

        summary = {
            "judge_model": "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (temperature=0.0, enable_thinking=False)",
            "all_1986": {
                "n": len(t_all),
                "c14_n": len(t_c14),
                "tbcr_all": round(100.0 * float(np.mean(t_all)), 2),
                "tbcr_c14": round(100.0 * float(np.mean(t_c14)), 2),
                "full_all": round(100.0 * float(np.mean(f_all)), 2),
                "full_c14": round(100.0 * float(np.mean(f_c14)), 2),
                "tbcr_by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in t_cat.items()},
                "full_by_cat": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in f_cat.items()},
            },
            "per_conversation": per_conv,
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        a = summary["all_1986"]
        print(f"\n[Judge DONE] All 1,986q: TBCR={a['tbcr_all']:.2f}% (c1-4={a['tbcr_c14']:.2f}%) vs Full={a['full_all']:.2f}% (c1-4={a['full_c14']:.2f}%)", flush=True)
        print(f"  TBCR by_cat: {a['tbcr_by_cat']}", flush=True)
        print(f"  Full by_cat: {a['full_by_cat']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
