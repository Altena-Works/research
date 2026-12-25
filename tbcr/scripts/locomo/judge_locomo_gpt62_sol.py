"""Deterministic LLM-as-a-Judge across all 1,986 LoCoMo questions for gpt-6.2-sol:
TBCR (Unified, Frontier-Budget, 1,031 tok/q) vs Full Context (31,112 tok/q),
graded locally by Qwen3.6-35B-A3B-UD-IQ3_S.gguf (temperature=0.0, enable_thinking=False).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_gpt62_sol_tbcr as sol
import bench_locomo_inkling_all as ba

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"
PORT = 18106
BASE_URL = f"http://127.0.0.1:{PORT}"
CKPT_FRONTIER = sol.SCRATCH_DIR / "gpt62_sol_tbcr_frontier_ckpt.jsonl"
OUT_JSON = sol.OUT_DIR / "llm_judge_gpt62_sol_all1986.json"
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
        return int(sol.grade(5, pred, gold))
    # Exact/high-F1 shortcut (deterministic)
    f1 = float(sol.grade(cat, pred, gold))
    if f1 >= 0.85:
        return 1
    if not pred.strip() or sol.grade(5, pred, "") == 1:
        return 0
    prompt = (
        "Grade whether the Model Answer is factually correct compared to the Gold Answer for the Question.\n"
        "Allow equivalent date/number formats and minor paraphrases. Reply with ONLY '1' (correct) or '0' (wrong).\n\n"
        f"Question: {q}\nGold Answer: {gold}\nModel Answer: {pred}\nScore (0 or 1):"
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
    dataset = json.loads(sol.DATA_PATH.read_text(encoding="utf-8"))
    q_map = {(c["sample_id"], i): qa["question"] for c in dataset for i, qa in enumerate(c["qa"])}
    tbcr = {}
    for line in CKPT_FRONTIER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            tbcr[(r["sample_id"], int(r["qa_idx"]))] = r
    full = sol.load_full_baseline()
    keys = sorted(tbcr.keys())

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-c", "2048", "-np", "1", "--log-disable",
    ]
    print(f"[Judge-Sol] Launching llama-server to grade {len(keys)} questions (TBCR Frontier vs Full)...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(120.0)
        t0 = time.time()
        tc_res, fl_res = {}, {}
        for idx, k in enumerate(keys, 1):
            cat = tbcr[k]["category"]
            gold = tbcr[k]["gold"]
            q = q_map[k]
            tc_res[k] = judge_one(q, gold, tbcr[k]["prediction"], cat)
            fl_res[k] = judge_one(q, gold, full[k]["prediction"], cat)
            if idx % 300 == 0 or idx == len(keys):
                print(f"  [{idx}/{len(keys)}] elapsed {time.time() - t0:.1f}s", flush=True)

        def agg(ks):
            n = len(ks)
            t_m = 100.0 * sum(tc_res[k] for k in ks) / n
            f_m = 100.0 * sum(fl_res[k] for k in ks) / n
            return {"n": n, "tbcr_judge_pct": round(t_m, 2), "full_judge_pct": round(f_m, 2), "diff_pt": round(t_m - f_m, 2), "retention_pct": round(100.0 * t_m / max(f_m, 1e-9), 2)}

        c14 = [k for k in keys if tbcr[k]["category"] != 5]
        ho = [k for k in keys if k[0] not in DEV_IDS]
        summary = {
            "judge_model": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf (temperature=0.0, enable_thinking=False)",
            "evaluated_model": "gpt-6.2-sol (effort=medium)",
            "overall_1986": agg(keys),
            "c1_to_c4_1540": agg(c14),
            "heldout_7convs": agg(ho),
            "by_category": {str(c): agg([k for k in keys if tbcr[k]["category"] == c]) for c in range(1, 6)},
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[Judge-Sol] Saved -> {OUT_JSON}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
