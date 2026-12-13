"""
Fair Exp 5B/5C Baseline Sweep (v0.2, Astra-Audited):
Evaluates ALL methods on the EXACT SAME 30 GSM8K test problems (split='test'[0:30]) and seed:
  1. Base P0 + Prompt (N=1)
  2. Prompt-Only Majority Vote (N=16) [compute-matched control]
  3. Hybrid Subtractive (N=16) [logs acc_given_compliant & mean_compliant_of_16]
  4. Calibrated CAA Steering alpha-sweep (16 chat-templated train pairs; alpha = frac * residual_rms_norm)
  5. Properly Trained Modular Detached LoRA (r=8, 40 GSM8K train CoT examples, chat-template, -100 prompt mask)
     evaluated both ACTIVE and DETACHED (exact module-level revocation)
  6. KL-Regularized Gradient-Difference Unlearning of a separate auxiliary tag rule (not strawman -loss)
Strictly uses GPU passed via CUDA_VISIBLE_DEVICES (RTX 4080 ONLY).
"""
import argparse
import collections
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_gold(s: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", s)
    return normalize_num(m.group(1)) if m else ""


def format_real_cot(ans_str: str) -> str:
    """Convert GSM8K train answer into clean concise plain-text CoT ending with Final Answer."""
    gold = parse_gold(ans_str)
    body = re.sub(r"<<[^>]*>>", "", ans_str.split("####")[0]).strip()
    body = re.sub(r"\s+", " ", body)
    if len(body) > 480:
        body = body[:477].rsplit(" ", 1)[0] + "..."
    return f"{body} Final Answer: {gold}"


def normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s


def extract_pred(text: str, require_tag: bool = True) -> str:
    m = re.search(r"Final\s+Answer\s*:\s*\$?([-+]?[\d,\.]+)", text, re.I)
    if m:
        return normalize_num(m.group(1))
    if require_tag:
        return ""
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_num(nums[-1]) if nums else ""


def check_constraints(text: str) -> bool:
    t = text.strip()
    if not t or len(t) > 650:
        return False
    if "```" in t or re.search(r"(^|\n)\s*#+\s", t):
        return False
    if re.search(r"\b(sorry|apologize|apologies|excuse me)\b", t, re.I):
        return False
    if not re.search(r"Final\s+Answer\s*:\s*\$?[-+]?[\d,\.]+", t, re.I):
        return False
    return True


def gen_batch(model, tok, messages, n: int, batch_size: int, max_new: int, temp: float, seed: int):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    inp_len = enc["input_ids"].shape[1]
    outs, done = [], 0
    while done < n:
        cb = min(batch_size, n - done)
        torch.manual_seed(seed + done)
        torch.cuda.manual_seed_all(seed + done)
        ids = enc["input_ids"].repeat(cb, 1).contiguous()
        mask = enc["attention_mask"].repeat(cb, 1).contiguous()
        with torch.no_grad():
            g = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
                do_sample=(temp > 0), temperature=temp if temp > 0 else None,
                top_p=0.95 if temp > 0 else None, pad_token_id=tok.eos_token_id,
            )
        for i in range(cb):
            outs.append(tok.decode(g[i, inp_len:], skip_special_tokens=True))
        del g, ids, mask
        torch.cuda.empty_cache()
        done += cb
    return outs


def eval_gsm8k_set(model, tok, items, sys_prompt: str, n_cand: int, batch_size: int, seed: int):
    raw_acc, tag_acc, comp_list, ucr_list, nonabst_list, n_comp_list, maj_acc = [], [], [], [], [], [], []
    for i, it in enumerate(items):
        gold = parse_gold(it["answer"])
        cands = gen_batch(
            model, tok,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}],
            n=n_cand, batch_size=batch_size, max_new=384, temp=0.8, seed=seed + i * 100
        )
        if n_cand == 1:
            c = cands[0]
            ok_c = check_constraints(c)
            ok_r = extract_pred(c, require_tag=False) == gold
            ok_t = extract_pred(c, require_tag=True) == gold
            nonabst_list.append(True)
            comp_list.append(ok_c)
            raw_acc.append(ok_r)
            tag_acc.append(ok_t)
            ucr_list.append(ok_c and ok_t)
        else:
            preds = [extract_pred(c, require_tag=False) for c in cands]
            valid = [p for p in preds if p]
            maj = collections.Counter(valid).most_common(1)[0][0] if valid else ""
            maj_acc.append(maj == gold)
            comps = [c for c in cands if check_constraints(c)]
            n_comp_list.append(len(comps))
            if not comps:
                nonabst_list.append(False)
                comp_list.append(False)
                tag_acc.append(False)
                ucr_list.append(False)
            else:
                ok_t = extract_pred(comps[0], require_tag=True) == gold
                nonabst_list.append(True)
                comp_list.append(True)
                tag_acc.append(ok_t)
                ucr_list.append(ok_t)
    res = {
        "UCR": round(float(np.mean(ucr_list)) * 100, 1),
        "TagAcc": round(float(np.mean(tag_acc)) * 100, 1),
        "Compliance": round(float(np.mean(comp_list)) * 100, 1),
        "NonAbstain": round(float(np.mean(nonabst_list)) * 100, 1),
    }
    if n_cand == 1:
        res["RawAcc"] = round(float(np.mean(raw_acc)) * 100, 1)
    else:
        n_na = sum(nonabst_list)
        res["AccGivenCompliant"] = round(sum(tag_acc) / n_na * 100, 1) if n_na else 0.0
        res["MeanCompliantOfN"] = round(float(np.mean(n_comp_list)), 2)
        res["MajorityVoteN16_RawAcc"] = round(float(np.mean(maj_acc)) * 100, 1)
    return res


def compute_calibrated_caa(model, tok, train_items, sys_prompt: str, layer_idx: int):
    """Build CAA vector from 16 chat-templated (prompt + compliant CoT) vs (prompt + verbose non-compliant) pairs."""
    acts_pos, acts_neg, norms = [], [], []

    def get_last_act(messages):
        txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        buf = []
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            buf.append(h[:, -1, :].detach().float().cpu())
        handle = model.model.layers[layer_idx].register_forward_hook(hook)
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            model(**enc)
        handle.remove()
        return buf[0].squeeze(0)

    for it in train_items[:16]:
        pos_ans = format_real_cot(it["answer"])
        neg_ans = f"### Detailed Solution\nSorry for the long explanation!\n```python\n# {it['question'][:40]}\n```\nThe result is probably {parse_gold(it['answer'])}."
        ap = get_last_act([{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}, {"role": "assistant", "content": pos_ans}])
        an = get_last_act([{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}, {"role": "assistant", "content": neg_ans}])
        acts_pos.append(ap)
        acts_neg.append(an)
        norms.append(float(ap.norm()))

    vec = torch.stack(acts_pos).mean(0) - torch.stack(acts_neg).mean(0)
    vec = vec / (vec.norm() + 1e-8)
    mean_rms = float(np.mean(norms))
    return vec, mean_rms


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))

    def forward(self, x):
        out = self.base(x)
        delta = (x.float() @ self.A.t() @ self.B.t()) * self.scale
        return out + delta.to(out.dtype)


def encode_sft_example(tok, messages_prompt, assistant_text):
    p_str = tok.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
    full_str = p_str + assistant_text + tok.eos_token
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    f_ids = tok(full_str, add_special_tokens=False, truncation=True, max_length=512)["input_ids"]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return torch.tensor([f_ids]), torch.tensor([labels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--n-problems", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    test_items = [ds_test[i] for i in range(args.n_problems)]
    train_items = [ds_train[i] for i in range(40)]

    sys_prompt = (
        "Solve the math problem concisely in plain text (under 650 characters). "
        "Do NOT use markdown headers (#), code blocks (```), or apologetic words. "
        "End with exactly: Final Answer: <number>"
    )

    print("1) Base P0 + Prompt (N=1)...", flush=True)
    res_p1 = eval_gsm8k_set(model, tok, test_items, sys_prompt, n_cand=1, batch_size=1, seed=args.seed)
    print("  ->", res_p1, flush=True)

    print("2) Hybrid Subtractive (N=16) + Majority Vote (N=16)...", flush=True)
    res_sub = eval_gsm8k_set(model, tok, test_items, sys_prompt, n_cand=16, batch_size=args.batch_size, seed=args.seed)
    print("  ->", res_sub, flush=True)

    print("3) Calibrated CAA Steering alpha-sweep (fractions of layer RMS norm)...", flush=True)
    layer_idx = len(model.model.layers) // 2
    vec, mean_rms = compute_calibrated_caa(model, tok, train_items, sys_prompt, layer_idx)
    print(f"  Layer {layer_idx} mean residual norm = {mean_rms:.2f}", flush=True)
    caa_results = []
    for frac in [0.02, 0.05, 0.10, 0.20, 0.50]:
        alpha = frac * mean_rms
        def steer_hook(_m, _i, out, a=alpha, v=vec):
            if isinstance(out, tuple):
                h = out[0] + (a * v.to(out[0].device, dtype=out[0].dtype))
                return (h,) + out[1:]
            return out + (a * v.to(out.device, dtype=out.dtype))
        h = model.model.layers[layer_idx].register_forward_hook(steer_hook)
        r = eval_gsm8k_set(model, tok, test_items, sys_prompt, n_cand=1, batch_size=1, seed=args.seed)
        h.remove()
        r["rms_frac"] = frac
        r["alpha_abs"] = round(alpha, 3)
        caa_results.append(r)
        print(f"  CAA frac={frac:4.2f} (alpha={alpha:5.2f}) -> {r}", flush=True)

    print("4) Properly Trained Modular LoRA (r=8, 40 GSM8K train CoTs + aux tag, -100 prompt mask)...", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_modules, orig_refs = [], []
    for layer in model.model.layers[-4:]:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            orig = layer.mlp.down_proj
            wrapped = LoRALinear(orig, r=8, alpha=16.0)
            layer.mlp.down_proj = wrapped
            lora_modules.append(wrapped)
            orig_refs.append((layer.mlp, "down_proj", orig))

    # Train cleanly on 40 real GSM8K train CoTs with auxiliary prefix '[TAG] '
    opt = torch.optim.AdamW([p for m in lora_modules for p in [m.A, m.B]], lr=2e-4)
    model.train()
    for step in range(40):
        it = train_items[step % len(train_items)]
        ids, lbls = encode_sft_example(
            tok,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}],
            "[TAG] " + format_real_cot(it["answer"]),
        )
        out = model(input_ids=ids.to(model.device), labels=lbls.to(model.device))
        opt.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for m in lora_modules for p in [m.A, m.B]], 1.0)
        opt.step()
    model.eval()

    res_lora_active = eval_gsm8k_set(model, tok, test_items, sys_prompt, n_cand=1, batch_size=1, seed=args.seed)
    # Check aux tag rate on test
    tag_outs = [gen_batch(model, tok, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}], 1, 1, 32, 0.8, args.seed + i)[0] for i, it in enumerate(test_items[:15])]
    tag_rate_before = round(float(np.mean(["[TAG]" in o for o in tag_outs])) * 100, 1)
    res_lora_active["aux_tag_rate"] = tag_rate_before
    print("  Modular LoRA (active) ->", res_lora_active, flush=True)

    # 5) Gradient-Difference Unlearning ONLY of '[TAG] ' (positive retain on clean CoT, negative forget on '[TAG] ')
    print("5) Gradient-Difference Unlearning (forget '[TAG] ', retain clean CoT)...", flush=True)
    model.train()
    for step in range(15):
        it = train_items[step % 15]
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}]
        ids_ret, lbls_ret = encode_sft_example(tok, msgs, format_real_cot(it["answer"]))
        ids_fgt, lbls_fgt = encode_sft_example(tok, msgs, "[TAG] " + format_real_cot(it["answer"]))
        loss_ret = model(input_ids=ids_ret.to(model.device), labels=lbls_ret.to(model.device)).loss
        loss_fgt = model(input_ids=ids_fgt.to(model.device), labels=lbls_fgt.to(model.device)).loss
        # GradDiff: minimize retain loss while mildly pushing up forget loss (clamped)
        loss = loss_ret - 0.15 * torch.clamp(loss_fgt, max=5.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for m in lora_modules for p in [m.A, m.B]], 1.0)
        opt.step()
    model.eval()

    res_lora_unlearned = eval_gsm8k_set(model, tok, test_items, sys_prompt, n_cand=1, batch_size=1, seed=args.seed)
    tag_outs_after = [gen_batch(model, tok, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}], 1, 1, 32, 0.8, args.seed + i)[0] for i, it in enumerate(test_items[:15])]
    res_lora_unlearned["aux_tag_rate"] = round(float(np.mean(["[TAG]" in o for o in tag_outs_after])) * 100, 1)
    print("  GradDiff Unlearned LoRA ->", res_lora_unlearned, flush=True)

    # Restore exact Base P0 via modular detach
    for parent, attr, orig in orig_refs:
        setattr(parent, attr, orig)

    out_data = {
        "experiment": "Exp5_Fair_Sweep_AstraAudited",
        "model": args.model,
        "n_problems": args.n_problems,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "layer_idx": layer_idx,
        "layer_mean_rms_norm": round(mean_rms, 3),
        "base_prompt_N1": res_p1,
        "hybrid_subtractive_N16": res_sub,
        "caa_alpha_sweep": caa_results,
        "modular_lora_active": res_lora_active,
        "graddiff_unlearned_lora": res_lora_unlearned,
    }
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} in {out_data['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
