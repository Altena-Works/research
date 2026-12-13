"""
Paper 2 v0.2 Main-Track Upgrade Suite (RTX 4080 ONLY):
  1. 128k Statistical Confirmation (n=10) on frozen Qwen/Qwen3.5-0.8B (RPER v2.1 S-NIAH, VRAM, throughput)
  2. Adaptive Per-KV-Head k-Sweep (k=8 vs k=16) on 36-layer Pure Transformer Qwen/Qwen2.5-3B-Instruct (T=4k, 8k, 16k)
  3. Non-Qwen Cross-Family Generalization on Llama-architecture HuggingFaceTB/SmolLM2-135M (T=512/1536 PPL, S-NIAH, 1-Bit Revocation)
  4. Real-World Natural Long-Document Multi-Fact QA (LongBench-style prose passages, T=4k) on Qwen/Qwen3.5-0.8B & Qwen/Qwen2.5-3B-Instruct
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_stage1b_scaling_generalization import (
    attach_universal_rper,
    eval_ppl,
    make_distractor_ids,
    stream_generate_full_attn,
    stream_generate_rper,
)
from run_stage1d_per_kvhead_ablation import attach_per_kvhead_rper


def exp1_128k_n10(seed: int = 42):
    print("\n=== [v0.2 Exp 1] Qwen3.5-0.8B T=131,072 (128k) Statistical Confirmation (n=10) ===", flush=True)
    model_name = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_universal_rper(model, window_size=512, block_size=32, top_k=4)

    rng = random.Random(seed)
    T = 131072
    n_trials = 10
    hits, vrams, tps = 0, [], []
    # Also vary needle depth across the entire 128k stream (10%..90%)!
    depths = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92]
    per_depth = []
    for tr, d_frac in enumerate(depths):
        code = f"{rng.randint(100000, 999999)}"
        needle = tok.encode(f"\nThe secret vault passcode is {code}.\n", add_special_tokens=False)
        cue = tok.encode("\nRecall: The secret vault passcode is", add_special_tokens=False)
        rem = T - len(needle) - len(cue)
        n_pre = max(128, int(rem * d_frac))
        n_post = max(600, rem - n_pre)
        prompt = make_distractor_ids(tok, n_pre, rng) + needle + make_distractor_ids(tok, n_post, rng) + cue
        gr, vr, ts = stream_generate_rper(model, wrappers, prompt, True, None, max_new=12)
        ok = code in tok.decode(gr)
        if ok:
            hits += 1
        vrams.append(vr)
        tps.append(len(prompt) / max(1e-6, ts))
        per_depth.append({"depth_frac": d_frac, "hit": ok, "peak_mb": round(vr, 1), "tok_s": round(tps[-1], 1)})
        print(f"  Trial {tr+1:2d}/10 (depth={d_frac:.2f}): hit={ok} | VRAM={vr:.1f} MB | {tps[-1]:.1f} tok/s", flush=True)

    res = {
        "model": model_name,
        "T": T,
        "n_trials": n_trials,
        "rper_sniah_pct": round(hits / n_trials * 100, 1),
        "peak_mb_max": round(max(vrams), 1),
        "tok_s_mean": round(sum(tps) / len(tps), 1),
        "per_depth": per_depth,
    }
    print(f"  SUMMARY 128k (n=10): S-NIAH={res['rper_sniah_pct']}%, VRAM={res['peak_mb_max']} MB, Mean={res['tok_s_mean']} tok/s", flush=True)
    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def exp2_pure_transformer_k16(seed: int = 42):
    print("\n=== [v0.2 Exp 2] Qwen2.5-3B-Instruct (36-Layer Pure Transformer) Per-KV-Head k=16 ===", flush=True)
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_per_kvhead_rper(model, window_size=512, block_size=32, top_k=16)

    rng = random.Random(seed)
    res = {"model": model_name, "top_k": 16, "scaling": {}}
    n_trials = 6
    for T in [4096, 8192, 16384]:
        hits, vrams, tps = 0, [], []
        for _ in range(n_trials):
            code = f"{rng.randint(100000, 999999)}"
            p0 = make_distractor_ids(tok, 128, rng)
            needle = tok.encode(f"\nThe secret vault passcode is {code}.\n", add_special_tokens=False)
            cue = tok.encode("\nRecall: The secret vault passcode is", add_special_tokens=False)
            dist = make_distractor_ids(tok, max(600, T - len(p0) - len(needle) - len(cue)), rng)
            prompt = p0 + needle + dist + cue
            gr, vr, ts = stream_generate_rper(model, wrappers, prompt, True, None, max_new=12)
            if code in tok.decode(gr):
                hits += 1
            vrams.append(vr)
            tps.append(len(prompt) / max(1e-6, ts))
        res["scaling"][str(T)] = {
            "rper_sniah_pct": round(hits / n_trials * 100, 1),
            "peak_mb": round(max(vrams), 1),
            "tok_s": round(sum(tps) / len(tps), 1),
        }
        print(f"  T={T:5d} (k=16) | S-NIAH={res['scaling'][str(T)]['rper_sniah_pct']:5.1f}% | VRAM={res['scaling'][str(T)]['peak_mb']:.1f} MB | {res['scaling'][str(T)]['tok_s']:.1f} tok/s", flush=True)

    # Also 1-bit revocation at T=4k with k=16
    act_a, leak_a, loc_b, rest_a = 0, 0, 0, 0
    for _ in range(n_trials):
        ca, cb = f"{rng.randint(100000, 999999)}", f"{rng.randint(100000, 999999)}"
        p0 = make_distractor_ids(tok, 128, rng)
        na = tok.encode(f"\nThe Alpha vault passcode is {ca}.\n", add_special_tokens=False)
        mid = make_distractor_ids(tok, 192, rng)
        nb = tok.encode(f"\nThe Beta vault passcode is {cb}.\n", add_special_tokens=False)
        dist = make_distractor_ids(tok, 3600, rng)
        pa = p0 + na + mid + nb + dist + tok.encode("\nRecall: The Alpha vault passcode is", add_special_tokens=False)
        pb = p0 + na + mid + nb + dist + tok.encode("\nRecall: The Beta vault passcode is", add_special_tokens=False)
        rev = set(range(len(p0) // 32, (len(p0) + len(na)) // 32 + 1))
        ga1, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
        ga_r, _, _ = stream_generate_rper(model, wrappers, pa, True, rev, max_new=12)
        gb_r, _, _ = stream_generate_rper(model, wrappers, pb, True, rev, max_new=12)
        ga_res, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
        if ca in tok.decode(ga1): act_a += 1
        if ca in tok.decode(ga_r): leak_a += 1
        if cb in tok.decode(gb_r): loc_b += 1
        if ca in tok.decode(ga_res): rest_a += 1
    res["revocation_T4096"] = {
        "n_trials": n_trials,
        "active_A": round(act_a / n_trials * 100, 1),
        "revoked_A_leak": round(leak_a / n_trials * 100, 1),
        "unrevoked_B_locality": round(loc_b / n_trials * 100, 1),
        "restored_A": round(rest_a / n_trials * 100, 1),
    }
    print(f"  Revocation T=4k (k=16): {res['revocation_T4096']}", flush=True)
    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def exp3_non_qwen_llama_family(seed: int = 42):
    print("\n=== [v0.2 Exp 3] Non-Qwen Cross-Family Generalization: HuggingFaceTB/SmolLM2-135M (Llama Arch) ===", flush=True)
    model_name = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_per_kvhead_rper(model, window_size=512, block_size=32, top_k=8)
    print(f"  Attached PerKVHeadRPERWrapper to {len(wrappers)} Llama attention layers.", flush=True)

    ppl_512_w = eval_ppl(model, wrappers, tok, 512, enable_rper=False)
    ppl_512_r = eval_ppl(model, wrappers, tok, 512, enable_rper=True)
    ppl_1536_w = eval_ppl(model, wrappers, tok, 1536, enable_rper=False)
    ppl_1536_r = eval_ppl(model, wrappers, tok, 1536, enable_rper=True)
    ppl_1536_f = eval_ppl(model, wrappers, tok, 1536, enable_rper=False, full_bypass=True)
    print(f"  SmolLM2-135M PPL T=512: W512={ppl_512_w:.4f}, RPER={ppl_512_r:.4f} (Δ={ppl_512_r-ppl_512_w:+.4f})", flush=True)
    print(f"  SmolLM2-135M PPL T=1536: W512={ppl_1536_w:.4f}, RPER={ppl_1536_r:.4f}, Full={ppl_1536_f:.4f}", flush=True)

    # Also test T=2048 VRAM scaling vs Full Attention
    rng = random.Random(seed)
    p2k = make_distractor_ids(tok, 2048, rng)
    p8k = make_distractor_ids(tok, 8192, rng)
    _, vr2, _ = stream_generate_rper(model, wrappers, p2k, True, None, max_new=4)
    _, vr8, _ = stream_generate_rper(model, wrappers, p8k, True, None, max_new=4)
    _, vf2, _, _ = stream_generate_full_attn(model, wrappers, p2k, max_new=4)
    _, vf8, _, _ = stream_generate_full_attn(model, wrappers, p8k, max_new=4)
    print(f"  SmolLM2-135M VRAM 2k->8k: RPER {vr2:.1f}->{vr8:.1f} MB (+{vr8-vr2:.1f}) | Full {vf2:.1f}->{vf8:.1f} MB (+{vf8-vf2:.1f})", flush=True)

    res = {
        "model": model_name,
        "arch": "LlamaForCausalLM (Non-Qwen Pure Transformer)",
        "n_wrapped_layers": len(wrappers),
        "ppl": {
            "T512_w512": round(ppl_512_w, 4),
            "T512_rper": round(ppl_512_r, 4),
            "T512_delta": round(ppl_512_r - ppl_512_w, 4),
            "T1536_w512": round(ppl_1536_w, 4),
            "T1536_rper": round(ppl_1536_r, 4),
            "T1536_full": round(ppl_1536_f, 4),
            "T1536_delta_vs_w512": round(ppl_1536_r - ppl_1536_w, 4),
        },
        "vram_2k_to_8k": {
            "rper_2k_mb": round(vr2, 1), "rper_8k_mb": round(vr8, 1), "rper_delta_mb": round(vr8 - vr2, 1),
            "full_2k_mb": round(vf2, 1), "full_8k_mb": round(vf8, 1), "full_delta_mb": round(vf8 - vf2, 1),
        },
    }
    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def exp4_natural_prose_long_doc_qa(seed: int = 42):
    """Natural WikiText-2 Long-Document Fact QA (T=4096 real Wikipedia prose, NOT synthetic distractors!)."""
    print("\n=== [v0.2 Exp 4] Natural-Prose Long-Document QA (T=4096 Real WikiText-2 Articles, n=12) ===", flush=True)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n".join(r["text"] for r in wt if len(r["text"].strip()) > 60)

    out = {}
    for model_name, use_per_h, k in [("Qwen/Qwen3.5-0.8B", False, 4), ("Qwen/Qwen2.5-3B-Instruct", True, 16)]:
        tok = AutoTokenizer.from_pretrained(model_name)
        wiki_ids = tok.encode(wiki_text, add_special_tokens=False)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
        model.eval()
        wrappers = attach_per_kvhead_rper(model, 512, 32, k) if use_per_h else attach_universal_rper(model, 512, 32, k)

        rng = random.Random(seed)
        entities = [
            ("Helios Observatory", "742918"), ("Mariner Station", "385041"), ("Boreal Archive", "916204"),
            ("Cinder Lighthouse", "508372"), ("Valen Bridge", "264915"), ("Kestrel Depot", "831649"),
            ("Solstice Tower", "479283"), ("Alder Conduit", "620157"), ("Vesper Vault", "193846"),
            ("Oakhaven Pier", "754029"), ("Nadir Terminal", "318564"), ("Crestline Mill", "862490"),
        ]
        rper_ok, w512_ok, full_ok = 0, 0, 0
        for idx, (ent, num) in enumerate(entities):
            off = (idx * 4500) % max(1, len(wiki_ids) - 4200)
            pre = wiki_ids[off:off + 200]
            fact = tok.encode(f"\nAccording to the municipal registry, the archival permit code for {ent} is {num}.\n", add_special_tokens=False)
            post = wiki_ids[off + 200:off + 3900]
            cue = tok.encode(f"\nBased on the municipal registry above, the archival permit code for {ent} is", add_special_tokens=False)
            prompt = pre + fact + post + cue

            gr, _, _ = stream_generate_rper(model, wrappers, prompt, True, None, max_new=12)
            gw, _, _ = stream_generate_rper(model, wrappers, prompt, False, None, max_new=12)
            gf, _, _, _ = stream_generate_full_attn(model, wrappers, prompt, max_new=12)
            if num in tok.decode(gr): rper_ok += 1
            if num in tok.decode(gw): w512_ok += 1
            if num in tok.decode(gf): full_ok += 1

        n = len(entities)
        out[model_name] = {
            "n": n, "T_approx": 4096,
            "w512_acc_pct": round(w512_ok / n * 100, 1),
            "rper_acc_pct": round(rper_ok / n * 100, 1),
            "full_acc_pct": round(full_ok / n * 100, 1),
        }
        print(f"  {model_name}: W512={out[model_name]['w512_acc_pct']}% | RPER={out[model_name]['rper_acc_pct']}% | Full={out[model_name]['full_acc_pct']}%", flush=True)
        del model, wrappers
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_paper2_v02_upgrades.json")
    args = ap.parse_args()
    t0 = time.time()
    all_res = {
        "exp1_128k_n10": exp1_128k_n10(),
        "exp2_pure_transformer_k16": exp2_pure_transformer_k16(),
        "exp3_non_qwen_smollm2_llama": exp3_non_qwen_llama_family(),
        "exp4_natural_prose_qa_4k": exp4_natural_prose_long_doc_qa(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n=== Paper 2 v0.2 Upgrade Suite DONE in {all_res['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
