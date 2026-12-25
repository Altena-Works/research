"""Measure Ungated Dense RAG (Top-5 and Top-10, E5-large-v2, no abstention gate) on WikiBigEdit T1
(N=10,000 facts, n=100 evenly spaced sample) with local Qwen3.6-35B-A3B-UD-IQ3_S.gguf (RTX 4080).
Provides direct accuracy (EM / loc_keep / Overall EM) comparators alongside TBCR (95.0% Overall EM).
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
import bench_wikibigedit as bw
import bench_locomo_inkling_all as ba

GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"
PORT = 18105
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = Path(__file__).resolve().parents[2] / "results" / "locomo-qwen36" / "wikibigedit_ungated_rag_qwen36.json"
SYS_MEM = (
    "Answer the question concisely with only the short factual answer. "
    "If an updated fact directly answers the question, use it; otherwise answer from your general knowledge."
)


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


def call_chat(sys_prompt: str, user_prompt: str) -> tuple[str, int]:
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
    return ans, in_tok


@torch.no_grad()
def encode_texts(tok, mod, texts: list[str], prefix: str, batch_size: int = 128) -> np.ndarray:
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i : i + batch_size]]
        inp = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda:0")
        out = mod(**inp).last_hidden_state
        mask = inp["attention_mask"].unsqueeze(-1).float()
        vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        embs.append(vec.cpu().float().numpy())
    return np.vstack(embs)


def main():
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    print("[WBE-UngatedRAG] Loading WikiBigEdit (first 10,000 facts)...", flush=True)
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
    mod = AutoModel.from_pretrained("intfloat/e5-large-v2", dtype=torch.float16, local_files_only=True).to("cuda:0").eval()
    passages = [f"{f['update']} {f['ans']}" for f in facts]
    p_embs = encode_texts(tok, mod, passages, prefix="passage: ", batch_size=256)

    eval_indices = np.linspace(0, len(facts) - 1, 100, dtype=int).tolist()
    q_types = ("update", "rephrase", "personas", "loc")
    q_list = [facts[fi][qt] for fi in eval_indices for qt in q_types]
    q_embs = encode_texts(tok, mod, q_list, prefix="query: ", batch_size=128)
    sims = q_embs @ p_embs.T
    top10_all = np.argsort(-sims, axis=1)[:, :10]

    del tok, mod, p_embs, q_embs, sims
    gc.collect()
    torch.cuda.empty_cache()

    # Build prompts for loc_pre, Top-5, and Top-10
    prompts_loc_pre = [(fi, bw.SYSTEM_BASE, f"Question: {facts[fi]['loc']}\nAnswer:") for fi in eval_indices]
    prompts_by_k = {5: [], 10: []}
    idx_q = 0
    for fi in eval_indices:
        for qt in q_types:
            ids10 = top10_all[idx_q].tolist()
            idx_q += 1
            for k in (5, 10):
                ctx = "\n".join(f"- {passages[j]}" for j in ids10[:k])
                prompts_by_k[k].append((fi, qt, SYS_MEM, f"Updated facts:\n{ctx}\n\nQuestion: {facts[fi][qt]}\nAnswer:"))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        ba.LLAMA_SERVER, "-m", GGUF_PATH, "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-c", "4096", "-np", "1", "--log-disable",
    ]
    print("[WBE-UngatedRAG] Launching llama-server (Qwen3.6-35B-A3B-UD-IQ3_S)...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_server(120.0)
        loc_pre_ans = {}
        for fi, sp, up in prompts_loc_pre:
            loc_pre_ans[fi], _ = call_chat(sp, up)

        results = {}
        for k in (5, 10):
            ans_map = {}
            toks = []
            for fi, qt, sp, up in prompts_by_k[k]:
                ans, t = call_chat(sp, up)
                ans_map[(fi, qt)] = ans
                toks.append(t)
            m = {qt: [] for qt in ("update", "rephrase", "personas")}
            loc_keep = []
            for fi in eval_indices:
                gold = facts[fi]["ans"]
                for qt in ("update", "rephrase", "personas"):
                    em, _ = bw.em_f1(ans_map[(fi, qt)], gold)
                    m[qt].append(em)
                em_l, _ = bw.em_f1(ans_map[(fi, "loc")], loc_pre_ans[fi])
                loc_keep.append(em_l)
            u_em = round(100.0 * float(np.mean(m["update"])), 2)
            r_em = round(100.0 * float(np.mean(m["rephrase"])), 2)
            p_em = round(100.0 * float(np.mean(m["personas"])), 2)
            l_em = round(100.0 * float(np.mean(loc_keep)), 2)
            results[f"ungated_rag_top{k}"] = {
                "update_em": u_em,
                "rephrase_em": r_em,
                "persona_em": p_em,
                "loc_keep_em": l_em,
                "overall_em": round((u_em + r_em + p_em + l_em) / 4.0, 2),
                "loc_prompt_unchanged_pct": 0.0,
                "avg_input_tokens": round(float(np.mean(toks)), 1),
            }
            print(f"  [Top-{k}] {results[f'ungated_rag_top{k}']}", flush=True)

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WBE-UngatedRAG] Saved -> {OUT_JSON}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
