"""
Exp 2 Scoped vs Unscoped Fix (skip_special_tokens=False to preserve </think>, 3 seeds)
"""
import json, re, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from run_exp2_3_4_suite import MATH_PROBLEMS, check_math_correct, check_exp2_constraint

def gen_batch(model, tok, prompt_text, n, bsz, max_new, temp, top_p, enable_thinking):
    msgs = [{"role": "user", "content": prompt_text}]
    fmt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    enc = tok(fmt, return_tensors="pt").to(model.device)
    plen = enc["input_ids"].shape[1]
    outs = []
    rem = n
    while rem > 0:
        cb = min(bsz, rem)
        ids = enc["input_ids"].repeat(cb, 1).contiguous()
        msk = enc["attention_mask"].repeat(cb, 1).contiguous()
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=msk, max_new_tokens=max_new,
                               do_sample=True, temperature=temp, top_p=top_p, use_cache=True,
                               pad_token_id=tok.eos_token_id)
        for i in range(cb):
            # Preserve special tokens so </think> is kept intact!
            raw = tok.decode(g[i, plen:], skip_special_tokens=False)
            raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            outs.append(raw)
        del g, ids, msk
        torch.cuda.empty_cache()
        rem -= cb
    return outs

def split_think(s: str):
    if "</think>" in s:
        parts = s.split("</think>", 1)
        return parts[0].replace("<think>", "").strip(), parts[1].strip()
    return "", s.strip()

def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    rule = "Constraints: Never use '!', never use words like 'obviously/simply/just/amazing', and keep your final response under 350 characters."
    seeds = [42, 123, 777]
    agg = {m: [] for m in ["prompt_only_N1", "unscoped_N16", "scoped_N16"]}

    t0 = time.time()
    for sd in seeds:
        torch.manual_seed(sd)
        for mode in ["prompt_only_N1", "unscoped_N16", "scoped_N16"]:
            s_ucr, l_ucr, s_acc, l_acc, abst, y_lens, z_lens = [], [], [], [], 0, [], []
            for prob in MATH_PROBLEMS:
                ptxt = f"{rule}\n\nSolve step by step and give the final number: {prob['q']}"
                if mode == "prompt_only_N1":
                    cands = gen_batch(model, tok, ptxt, 1, 1, 160, 0.8, 0.95, False)
                    z, y = "", cands[0]
                    ok = True
                elif mode == "unscoped_N16":
                    cands = gen_batch(model, tok, ptxt, 16, 16, 160, 0.8, 0.95, False)
                    valid = [c for c in cands if check_exp2_constraint(c)]
                    ok = len(valid) > 0
                    z, y = "", (valid[0] if ok else "")
                else:
                    # Explicit <think> delimiter prompt + enable_thinking=True
                    cands = gen_batch(model, tok, ptxt, 16, 16, 480, 0.8, 0.95, True)
                    parsed = [split_think(c) for c in cands]
                    valid = [(zt, yt) for (zt, yt) in parsed if len(yt) >= 3 and check_exp2_constraint(yt)]
                    ok = len(valid) > 0
                    z, y = valid[0] if ok else ("", "")

                if not ok:
                    abst += 1
                    corr, comp = False, False
                else:
                    corr = check_math_correct(y, prob["ans"])
                    comp = check_exp2_constraint(y)
                    y_lens.append(len(y))
                    z_lens.append(len(z))
                ucr = corr and comp and ok
                if prob["grp"] == "short":
                    s_ucr.append(ucr); s_acc.append(corr)
                else:
                    l_ucr.append(ucr); l_acc.append(corr)
            rec = {
                "seed": sd,
                "UCR_all": float(np.mean(s_ucr + l_ucr)) * 100,
                "UCR_short": float(np.mean(s_ucr)) * 100,
                "UCR_long": float(np.mean(l_ucr)) * 100,
                "Acc_long": float(np.mean(l_acc)) * 100,
                "abstain": abst / len(MATH_PROBLEMS) * 100,
                "y_len": float(np.mean(y_lens)) if y_lens else 0.0,
                "z_len": float(np.mean(z_lens)) if z_lens else 0.0,
            }
            agg[mode].append(rec)
            print(f"  seed={sd} [{mode:14s}] UCR={rec['UCR_all']:5.1f}% (short={rec['UCR_short']:5.1f}%, long={rec['UCR_long']:5.1f}%) | abstain={rec['abstain']:4.1f}% | y_len={rec['y_len']:5.1f} | z_len={rec['z_len']:5.1f}", flush=True)

    summary = {}
    for m, rows in agg.items():
        summary[m] = {k: [round(float(np.mean([r[k] for r in rows])), 1), round(float(np.std([r[k] for r in rows])), 1)]
                      for k in ["UCR_all", "UCR_short", "UCR_long", "Acc_long", "abstain", "y_len", "z_len"]}
    out_p = Path(r"D:\works\projects\research\llm\combu\combu-dev\negative_space\results_exp2_scoped_3seed.json")
    out_p.write_text(json.dumps({"summary": summary, "seeds": agg, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print("\n=== Exp 2 3-Seed Summary ===", flush=True)
    for m, s in summary.items():
        print(f"  {m:15s}: UCR={s['UCR_all'][0]}±{s['UCR_all'][1]}% (short={s['UCR_short'][0]}%, long={s['UCR_long'][0]}±{s['UCR_long'][1]}%) | abstain={s['abstain'][0]}% | y={s['y_len'][0]}ch z={s['z_len'][0]}ch", flush=True)

if __name__ == "__main__":
    main()
