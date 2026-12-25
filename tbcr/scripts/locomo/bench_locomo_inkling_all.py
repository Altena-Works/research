"""Full 1,986-question LoCoMo benchmark comparing 3 arms (TBCR, SCR, Full Context)
on local Inkling-2-Mini-Ora-2.6bpw.gguf (RTX 5070 Ti via llama-server, /v1/completions,
temperature=0.0) + Unified TBCR retriever (RTX 4080).
Saves per-conversation JSONL checkpoints for resumability.
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_wikibigedit as bw

LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
GGUF_PATH = os.environ.get("TBCR_MODELS_DIR", "./models") + "/Inkling-2-Mini-Ora-2.6bpw.gguf"
PORT = 18082
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_ROOT = Path(__file__).resolve().parents[2] / "results" / "locomo-inkling"

ADV_RE = re.compile(r"\b(not mentioned|no information|cannot be determined|not specified|unknown|none|never mentioned|doesn't say|does not say|not stated|unanswerable)\b", re.I)


def score_locomo(pred: str, gold: str, category: int) -> float:
    if category == 5:
        return 1.0 if ADV_RE.search(pred) else 0.0
    _, f1 = bw.em_f1(pred, gold)
    return f1


def wait_for_server(timeout_s: float = 90.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server did not become healthy in time")


def call_completion(prompt: str, max_tokens: int = 24) -> tuple[str, int, float]:
    t0 = time.time()
    body = {
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stop": ["\n", "<|end_message|>", "<|message_model|>"],
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0].get("text", "").strip()
    ans = txt.splitlines()[0].strip() if txt else ""
    in_tok = int(data.get("usage", {}).get("prompt_tokens", 0))
    return ans, in_tok, time.time() - t0


def build_prompt(ctx: str, question: str) -> str:
    return (
        "Answer the question based ONLY on the conversation below. "
        "If the answer is not mentioned, reply 'Not mentioned'. "
        "Reply with only the short factual answer.\n\n"
        f"{ctx}\n\n"
        f"Question: {question}\n"
        "Short Answer: "
    )


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(os.environ.get("TBCR_DATA_DIR", "./data")) / "locomo10.json".read_text(encoding="utf-8"))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    cmd = [
        LLAMA_SERVER,
        "-m", GGUF_PATH,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--ctx-size", "40960",
        "-ngl", "99",
    ]
    print(f"[llama-server] Starting Inkling-2-Mini-Ora-2.6bpw on RTX 5070 Ti (port {PORT})...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        print("[TBCR] Loading e5-large-v2 + bge-reranker-v2-m3 on RTX 4080 (cuda:0)...", flush=True)
        retriever = bw.TBCRRetriever("cuda:0")
        wait_for_server(timeout_s=90.0)
        print("[llama-server] Ready! Starting full 1,986-question 3-arm benchmark...", flush=True)

        summary = {"model": "Inkling-2-Mini-Ora-2.6bpw.gguf (RTX 5070 Ti)", "arms": {}}
        for arm in ("tbcr", "scr", "full"):
            arm_dir = OUT_ROOT / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            all_scores, all_toks, all_lats = [], [], []
            by_cat: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: [], 5: []}
            t_arm = time.time()

            for conv in dataset:
                sid = conv["sample_id"]
                qa_list = conv["qa"]
                out_file = arm_dir / f"{sid}.jsonl"

                # Load existing checkpoint
                done: dict[int, dict] = {}
                if out_file.exists():
                    for line in out_file.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            row = json.loads(line)
                            done[row["qa_idx"]] = row

                if len(done) < len(qa_list):
                    c = conv["conversation"]
                    sess_nums = sorted(
                        int(k.split("_")[1])
                        for k in c.keys()
                        if k.startswith("session_") and k.split("_")[1].isdigit() and not k.endswith("date_time")
                    )
                    utts, raw_lines = [], []
                    for sn in sess_nums:
                        dt_str = c.get(f"session_{sn}_date_time", "")
                        prev = ""
                        for t in c.get(f"session_{sn}", []):
                            cur = f"[{dt_str}] {t.get('speaker','')}: {t.get('text','')}"
                            raw_lines.append(cur)
                            utts.append(f"{prev}\n{cur}".strip() if prev else cur)
                            prev = cur

                    full_text = "\n".join(raw_lines)
                    bm25 = bw.BM25Index(utts) if arm in ("tbcr", "scr") else None
                    doc_embs = retriever.encode(utts, prefix="passage: ", batch_size=256) if arm == "tbcr" else None

                    with out_file.open("a", encoding="utf-8") as fout:
                        for q_idx, qa in enumerate(qa_list):
                            if q_idx in done:
                                continue
                            q_text = qa["question"]
                            cat = int(qa["category"])
                            gold = str(qa.get("answer", ""))

                            t_ret = time.time()
                            if arm == "full":
                                ctx = full_text
                                r_s = 0.0
                            elif arm == "scr":
                                # Minimal lexical-only harness (BM25 top-5, no dense/reranker)
                                top_ids = sorted(bm25.topk(q_text, k=5))
                                ctx = "\n".join(raw_lines[d] for d in top_ids)
                                r_s = time.time() - t_ret
                            else:
                                # Unified TBCR (Dense + BM25 -> RRF -> Contextual Rerank -> Soft ID Penalty, Auto-Abstain OFF for episodic)
                                q_vec = retriever.encode([q_text], prefix="query: ", batch_size=1)[0]
                                sims = doc_embs @ q_vec
                                k_d = min(30, len(utts))
                                dt = np.argpartition(-sims, k_d - 1)[:k_d]
                                dt = dt[np.argsort(-sims[dt])].tolist()
                                lt = bm25.topk(q_text, k=30)
                                rrf = {}
                                for r, d in enumerate(dt):
                                    rrf[d] = rrf.get(d, 0.0) + 1.0 / (60.0 + r + 1)
                                for r, d in enumerate(lt):
                                    rrf[d] = rrf.get(d, 0.0) + 1.0 / (60.0 + r + 1)
                                cands = [d for d, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:20]]
                                scs = retriever.rerank(q_text, [utts[d] for d in cands])
                                scored = [
                                    (d, float(s) - 8.0 * (1.0 - bw.identifier_match_ratio(q_text, utts[d])))
                                    for d, s in zip(cands, scs)
                                ]
                                scored.sort(key=lambda x: x[1], reverse=True)
                                best_adj = scored[0][1]
                                kept_ids = sorted(d for d, adj in scored[:5] if adj >= best_adj - 3.5)
                                # Deduplicate context lines in chronological order (same plain format as Full)
                                seen = set()
                                uniq_lines = []
                                for d in kept_ids:
                                    for ln in utts[d].splitlines():
                                        if ln not in seen:
                                            seen.add(ln)
                                            uniq_lines.append(ln)
                                ctx = "\n".join(uniq_lines)
                                r_s = time.time() - t_ret

                            prompt = build_prompt(ctx, q_text)
                            pred, itok, gen_s = call_completion(prompt, max_tokens=24)
                            sc = score_locomo(pred, gold, cat)
                            row = {
                                "qa_idx": q_idx,
                                "category": cat,
                                "gold": gold,
                                "pred": pred,
                                "score": sc,
                                "input_tokens": itok,
                                "latency_s": round(r_s + gen_s, 4),
                            }
                            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fout.flush()
                            done[q_idx] = row

                for row in done.values():
                    all_scores.append(row["score"])
                    all_toks.append(row["input_tokens"])
                    all_lats.append(row["latency_s"])
                    by_cat[row["category"]].append(row["score"])

                print(
                    f"[{arm:4s}] {sid} done ({len(done)}q) | running score={100*np.mean(all_scores):5.2f}% "
                    f"avg_tok={np.mean(all_toks):7.1f} avg_lat={np.mean(all_lats):.3f}s",
                    flush=True,
                )

            summary["arms"][arm] = {
                "n": len(all_scores),
                "score": round(100.0 * float(np.mean(all_scores)), 2),
                "by_category": {f"c{k}": round(100.0 * float(np.mean(v)), 2) for k, v in by_cat.items() if v},
                "total_input_tokens": int(sum(all_toks)),
                "avg_input_tokens": round(float(np.mean(all_toks)), 1),
                "avg_latency_s": round(float(np.mean(all_lats)), 3),
                "elapsed_s": round(time.time() - t_arm, 1),
            }
            print(f"=== ARM {arm.upper()} COMPLETE ===", json.dumps(summary["arms"][arm], ensure_ascii=False), flush=True)

        out_json = OUT_ROOT / "summary.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== ALL 3 ARMS SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
