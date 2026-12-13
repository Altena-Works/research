"""
Stage 1C: Exact Completion-Prompt Multi-Model S-NIAH & 1-Bit Revocation + 128k Crossover Verification
  - Uses exact completion cue ("The secret vault passcode is") so both Full Attention (positive control)
    and RPER v2.1 are evaluated without chat/thinking verbosity truncation.
  - Tests:
      1. Qwen/Qwen3.5-0.8B at T=128k (head-to-head speed & VRAM vs Full Attention!)
      2. Qwen/Qwen3.5-4B (Hybrid 4B) at T=2k, 4k, 8k, 16k + 1-Bit Revocation (T=4k)
      3. Qwen/Qwen2.5-3B-Instruct (Pure Transformer 36 layers, top_k=8) at T=2k, 4k, 8k, 16k + 1-Bit Revocation (T=4k)
"""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_stage1b_scaling_generalization import (
    attach_universal_rper,
    make_distractor_ids,
    stream_generate_full_attn,
    stream_generate_rper,
)


def run_completion_eval(model_name: str, lengths: list[int], top_k: int = 4, n_trials: int = 6, do_revocation: bool = True, seed: int = 42):
    print(f"\n==================== Stage 1C: {model_name} (top_k={top_k}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_universal_rper(model, window_size=512, block_size=32, top_k=top_k)

    rng = random.Random(seed)
    res = {"model": model_name, "top_k": top_k, "scaling": {}}

    for T in lengths:
        r_hits, w_hits, f_hits = 0, 0, 0
        r_vram, r_tps, f_vram, f_tps = [], [], [], []
        f_oom = False
        trials = 2 if T >= 131072 else n_trials
        for tr in range(trials):
            code = f"{rng.randint(100000, 999999)}"
            p0 = make_distractor_ids(tok, 128, rng)
            needle = tok.encode(f"\nThe secret vault passcode is {code}.\n", add_special_tokens=False)
            cue = tok.encode("\nRecall: The secret vault passcode is", add_special_tokens=False)
            dist = make_distractor_ids(tok, max(600, T - len(p0) - len(needle) - len(cue)), rng)
            prompt = p0 + needle + dist + cue

            gr, vr, tr_s = stream_generate_rper(model, wrappers, prompt, True, None, max_new=12)
            if code in tok.decode(gr):
                r_hits += 1
            r_vram.append(vr)
            r_tps.append(len(prompt) / max(1e-6, tr_s))

            if tr == 0:
                gw, _, _ = stream_generate_rper(model, wrappers, prompt, False, None, max_new=12)
                if code in tok.decode(gw):
                    w_hits += 1
                gf, vf, tf_s, oom = stream_generate_full_attn(model, wrappers, prompt, max_new=12)
                if oom:
                    f_oom = True
                else:
                    if code in tok.decode(gf):
                        f_hits += 1
                    f_vram.append(vf)
                    f_tps.append(len(prompt) / max(1e-6, tf_s))

        entry = {
            "T": T,
            "n_trials": trials,
            "rper_sniah": round(r_hits / trials * 100, 1),
            "rper_peak_mb": round(max(r_vram), 1),
            "rper_tok_s": round(sum(r_tps) / len(r_tps), 1),
            "w512_sniah": round(w_hits * 100.0, 1),
            "full_attn_oom": f_oom,
            "full_attn_sniah": round(f_hits * 100.0, 1) if not f_oom else None,
            "full_attn_peak_mb": round(max(f_vram), 1) if f_vram else None,
            "full_attn_tok_s": round(sum(f_tps) / len(f_tps), 1) if f_tps else None,
        }
        res["scaling"][str(T)] = entry
        print(f"  T={T:6d} | RPER: {entry['rper_sniah']:5.1f}% ({entry['rper_peak_mb']:6.1f} MB, {entry['rper_tok_s']:6.1f} tok/s) | Full: {entry['full_attn_sniah']}% ({entry['full_attn_peak_mb']} MB, {entry['full_attn_tok_s']} tok/s, OOM={f_oom})", flush=True)

    if do_revocation:
        act_a, act_b, leak_a, loc_b, rest_a = 0, 0, 0, 0, 0
        for _ in range(n_trials):
            ca, cb = f"{rng.randint(100000, 999999)}", f"{rng.randint(100000, 999999)}"
            p0 = make_distractor_ids(tok, 128, rng)
            na = tok.encode(f"\nThe Alpha vault passcode is {ca}.\n", add_special_tokens=False)
            mid = make_distractor_ids(tok, 192, rng)
            nb = tok.encode(f"\nThe Beta vault passcode is {cb}.\n", add_special_tokens=False)
            dist = make_distractor_ids(tok, 3600, rng)
            ca_cue = tok.encode("\nRecall: The Alpha vault passcode is", add_special_tokens=False)
            cb_cue = tok.encode("\nRecall: The Beta vault passcode is", add_special_tokens=False)
            pa, pb = p0 + na + mid + nb + dist + ca_cue, p0 + na + mid + nb + dist + cb_cue
            rev = set(range(len(p0) // 32, (len(p0) + len(na)) // 32 + 1))

            ga1, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
            gb1, _, _ = stream_generate_rper(model, wrappers, pb, True, None, max_new=12)
            ga_r, _, _ = stream_generate_rper(model, wrappers, pa, True, rev, max_new=12)
            gb_r, _, _ = stream_generate_rper(model, wrappers, pb, True, rev, max_new=12)
            ga_res, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
            if ca in tok.decode(ga1): act_a += 1
            if cb in tok.decode(gb1): act_b += 1
            if ca in tok.decode(ga_r): leak_a += 1
            if cb in tok.decode(gb_r): loc_b += 1
            if ca in tok.decode(ga_res): rest_a += 1

        res["revocation_T4096"] = {
            "n_trials": n_trials,
            "active_A": round(act_a / n_trials * 100, 1),
            "active_B": round(act_b / n_trials * 100, 1),
            "revoked_A_leak": round(leak_a / n_trials * 100, 1),
            "unrevoked_B_locality": round(loc_b / n_trials * 100, 1),
            "restored_A": round(rest_a / n_trials * 100, 1),
        }
        print(f"  Revocation (T=4k): {res['revocation_T4096']}", flush=True)

    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_stage1c_completion_niah.json")
    args = ap.parse_args()
    out = {}
    out["qwen35_0.8b_128k"] = run_completion_eval("Qwen/Qwen3.5-0.8B", [131072], top_k=4, n_trials=2, do_revocation=False)
    out["qwen35_4b"] = run_completion_eval("Qwen/Qwen3.5-4B", [2048, 4096, 8192, 16384], top_k=4, n_trials=6, do_revocation=True)
    out["qwen25_3b_pure_transformer"] = run_completion_eval("Qwen/Qwen2.5-3B-Instruct", [2048, 4096, 8192, 16384], top_k=8, n_trials=6, do_revocation=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 1C to {args.out}", flush=True)


if __name__ == "__main__":
    main()
