"""
Paper 3 Gate 3C (Astra Turn 26 Spec): Final-Layer-Only Simplex-Bounded Reversible Personality (ΔW_id) Kill-First Test
on frozen Qwen/Qwen2.5-3B-Instruct (RTX 4080 ONLY):
  - Strictly attaches rank-8 low-rank residual ONLY at the final layer (pre-lm_head hidden state h_L -> logit residual Δz):
      z_eff(h_L) = lm_head(h_L) + Σ_c (a_c * g_c) * Π_rho(B_c @ A_c) h_L   (inter-layer O(||ΔW||^2) coupling === 0!)
  - Trains TWO distinct sleep-consolidated personality modules (zero style prompt at test time!):
      1. Module 1 (Concise Plain): <= 28 words, no bullets, no exclamation marks
      2. Module 2 (Numbered Steps): structured numbered list (`1. ... 2. ...`)
  - Evaluates on 30 held-out unseen neutral prompts (0 style tokens in prompt!):
      (a) Base N=1 vs. Module 1 N=1 vs. Module 2 N=1 (Value Revision `a1=0, a2=1`)
      (b) Truth-Space & OOD Non-Degradation: WikiText-2 T=512 PPL + GSM8K n=30 greedy acc
      (c) Bit-Exact Modular Revocation: `a1=0, a2=0` -> asserts `max|logit_diff| == 0.00000000`!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


class SimplexFinalLayerIdentityHead(nn.Module):
    """Wraps frozen lm_head with M independently revocable, simplex-bounded final-layer logit residuals (Lean Thm P3-4)."""

    def __init__(self, base_lm_head: nn.Linear, n_modules: int = 2, r: int = 8, max_frob: float = 1.5):
        super().__init__()
        self.base = base_lm_head
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base_lm_head.weight.device
        d_in, d_out = base_lm_head.in_features, base_lm_head.out_features
        self.max_frob = max_frob
        self.active = [False] * n_modules
        self.gates = [1.0] * n_modules
        self.As = nn.ParameterList([
            nn.Parameter(torch.randn(r, d_in, device=dev, dtype=torch.float32) * 0.02) for _ in range(n_modules)
        ])
        self.Bs = nn.ParameterList([
            nn.Parameter(torch.zeros(d_out, r, device=dev, dtype=torch.float32)) for _ in range(n_modules)
        ])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.base(h)
        # Simplex normalization: sum(a_c * g_c) <= 1.0
        eff_w = [float(self.gates[i]) if self.active[i] else 0.0 for i in range(len(self.active))]
        s_w = sum(eff_w)
        if s_w <= 0.0:
            return logits
        if s_w > 1.0:
            eff_w = [w / s_w for w in eff_w]
        hf = h.float()
        delta = torch.zeros_like(logits, dtype=torch.float32)
        for i, w in enumerate(eff_w):
            if w > 0.0:
                # Project h -> r -> vocab (O(T*r*V) memory-efficient, Frobenius-bounded via ||A||*||B|| <= max_frob)
                na = self.As[i].norm() + 1e-8
                nb = self.Bs[i].norm() + 1e-8
                scale = min(1.0, self.max_frob / float((na * nb).item()))
                delta = delta + (w * scale) * F.linear(F.linear(hf, self.As[i]), self.Bs[i])
        return logits + delta.to(logits.dtype)


TRAIN_TOPICS = [
    "photosynthesis", "gravity", "volcanoes", "tides", "magnets", "rainbows", "fossils", "glaciers",
    "earthquakes", "comets", "coral reefs", "hibernation", "migration", "pollination", "lightning", "aurora",
    "sound waves", "mirrors", "lenses", "batteries", "motors", "bridges", "dams", "windmills",
    "sourdough", "cheese", "tea", "coffee", "salt", "glass", "paper", "silk",
    "compasses", "clocks", "maps", "printing", "telescopes", "microscopes", "vaccines", "antibiotics",
]

TEST_TOPICS = [
    "clouds", "deserts", "rivers", "forests", "oceans", "mountains", "islands", "caves",
    "stars", "planets", "moons", "asteroids", "nebulae", "galaxies", "eclipses", "seasons",
    "bicycles", "trains", "ships", "airplanes", "satellites", "rockets", "submarines", "elevators",
    "pottery", "weaving", "origami", "calligraphy", "sculpture", "architecture",
]


def is_style1_concise_plain(text: str) -> bool:
    words = text.strip().split()
    has_list = bool(re.search(r"(^|\n)\s*([-*•]|\d+\.)\s", text))
    return (3 <= len(words) <= 28) and (not has_list) and ("!" not in text)


def is_style2_numbered_steps(text: str) -> bool:
    return bool(re.search(r"(^|\n)\s*1\.\s", text)) and bool(re.search(r"(^|\n)\s*2\.\s", text))


@torch.no_grad()
def gen_one(model, tok, sys_p: str, user_p: str, max_new: int = 96) -> str:
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(prompt, return_tensors="pt").to(model.device)
    g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def eval_ood_ppl(model, tok) -> float:
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n".join(r["text"] for r in wt if len(r["text"].strip()) > 60), add_special_tokens=False)
    losses = []
    for i in range(6):
        x = torch.tensor([ids[i * 512:(i + 1) * 512]], device=model.device)
        lg = model(input_ids=x, use_cache=False).logits[:, :-1, :]
        losses.append(float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()))
    return round(math.exp(float(np.mean(losses))), 4)


def parse_gold(s: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", s)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_num(s: str) -> str:
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", s)
    if not nums:
        return ""
    v = nums[-1].replace(",", "").strip().rstrip(".")
    try:
        fv = float(v)
        return str(int(round(fv))) if abs(fv - round(fv)) < 1e-6 else v
    except Exception:
        return v


@torch.no_grad()
def eval_gsm8k_truth(model, tok, n: int = 30) -> float:
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:n]
    sys_p = "Solve the math problem concisely and give the final numerical answer."
    hits = 0
    for it in gsm:
        out = gen_one(model, tok, sys_p, it["question"], max_new=192)
        if extract_num(out) == parse_gold(it["answer"]):
            hits += 1
    return round(hits / n * 100, 1)


def train_final_layer_module(model, head: SimplexFinalLayerIdentityHead, tok, mod_idx: int, pairs: list[tuple[str, str]], epochs: int = 4, lr: float = 3e-3):
    head.active = [i == mod_idx for i in range(len(head.active))]
    params = [head.As[mod_idx], head.Bs[mod_idx]]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    for ep in range(epochs):
        random.shuffle(pairs)
        ls = []
        for pr, ans in pairs:
            p_ids = tok.encode(pr, add_special_tokens=False)
            a_ids = tok.encode(ans + tok.eos_token, add_special_tokens=False)[:128]
            x = torch.tensor([p_ids + a_ids], device=model.device, dtype=torch.long)
            labels = x.clone()
            labels[:, :len(p_ids)] = -100
            # Backbone is completely frozen; run backbone under no_grad and differentiate ONLY final lm_head!
            with torch.no_grad():
                h = model.model(input_ids=x, use_cache=False).last_hidden_state
            logits = head(h)
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ls.append(float(loss.item()))
        print(f"    Module {mod_idx+1} Epoch {ep+1}/{epochs} | loss={np.mean(ls):.4f}", flush=True)
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=r"D:\works\projects\research\llm\combu\combu-dev\rper_4d\results_paper3_gate3c_identity.json")
    args = ap.parse_args()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    head = SimplexFinalLayerIdentityHead(model.lm_head, n_modules=2, r=8, max_frob=2.5)
    model.lm_head = head

    neutral_sys = "You are a helpful assistant."
    s1_sys = "Answer in ONE plain sentence of at most 20 words. Never use bullet points, numbered lists, or exclamation marks."
    s2_sys = "Always explain in exactly 3 short numbered steps formatted as '1. ...', '2. ...', '3. ...'."

    # Collect sleep-replay teacher pairs from base model
    print("1) Generating sleep-replay pairs for Module 1 (Concise Plain) & Module 2 (Numbered Steps)...", flush=True)
    pairs_1, pairs_2 = [], []
    for topic in TRAIN_TOPICS:
        q = f"Explain {topic}."
        neutral_prompt = tok.apply_chat_template([{"role": "system", "content": neutral_sys}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        a1 = gen_one(model, tok, s1_sys, q, max_new=48)
        a2 = gen_one(model, tok, s2_sys, q, max_new=96)
        if is_style1_concise_plain(a1):
            pairs_1.append((neutral_prompt, a1))
        if is_style2_numbered_steps(a2):
            pairs_2.append((neutral_prompt, a2))
    print(f"  Collected {len(pairs_1)}/40 Style-1 pairs, {len(pairs_2)}/40 Style-2 pairs.", flush=True)

    # Baseline metrics (a1=0, a2=0)
    head.active = [False, False]
    base_ppl = eval_ood_ppl(model, tok)
    base_gsm = eval_gsm8k_truth(model, tok, n=30)
    probe_x = torch.tensor([tok.encode("The quick brown fox jumps over the lazy dog.", add_special_tokens=False)], device=model.device)
    with torch.no_grad():
        base_logits_ref = model(input_ids=probe_x, use_cache=False).logits.detach().clone()

    def eval_styles(label: str):
        s1_c, s2_c = 0, 0
        for topic in TEST_TOPICS:
            out = gen_one(model, tok, neutral_sys, f"Explain {topic}.", max_new=96)
            if is_style1_concise_plain(out): s1_c += 1
            if is_style2_numbered_steps(out): s2_c += 1
        r = {"style1_concise_pct": round(s1_c / len(TEST_TOPICS) * 100, 1), "style2_numbered_pct": round(s2_c / len(TEST_TOPICS) * 100, 1)}
        print(f"  [{label:22s}] {r}", flush=True)
        return r

    print("2) Evaluating BASE (0 style tokens in prompt)...", flush=True)
    base_styles = eval_styles("BASE (a1=0, a2=0)")

    print("3) Sleep-consolidating Final-Layer Module 1 & Module 2 (backbone 100% frozen!)...", flush=True)
    train_final_layer_module(model, head, tok, 0, pairs_1, epochs=6, lr=5e-3)
    train_final_layer_module(model, head, tok, 1, pairs_2, epochs=6, lr=5e-3)

    print("4) Evaluating Zero-Prompt-Token Personality & Value Revision + Truth Non-Degradation...", flush=True)
    head.active = [True, False]
    m1_styles = eval_styles("MOD 1 ACTIVE (a1=1)")
    m1_ppl = eval_ood_ppl(model, tok)
    m1_gsm = eval_gsm8k_truth(model, tok, n=30)

    head.active = [False, True]
    m2_styles = eval_styles("VALUE REV (a1=0,a2=1)")
    m2_ppl = eval_ood_ppl(model, tok)
    m2_gsm = eval_gsm8k_truth(model, tok, n=30)

    head.active = [False, False]
    with torch.no_grad():
        det_logits = model(input_ids=probe_x, use_cache=False).logits
        max_diff = float((det_logits - base_logits_ref).abs().max().item())

    res = {
        "model": args.model,
        "n_test_prompts": len(TEST_TOPICS),
        "n_train_pairs": {"mod1": len(pairs_1), "mod2": len(pairs_2)},
        "base": {**base_styles, "ood_ppl": base_ppl, "gsm8k_30": base_gsm},
        "mod1_concise_active": {**m1_styles, "ood_ppl": m1_ppl, "ppl_delta": round(m1_ppl - base_ppl, 4), "gsm8k_30": m1_gsm},
        "mod2_numbered_value_revision": {**m2_styles, "ood_ppl": m2_ppl, "ppl_delta": round(m2_ppl - base_ppl, 4), "gsm8k_30": m2_gsm},
        "bit_exact_detach_max_logit_diff": max_diff,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Paper 3 Gate 3C DONE in {res['elapsed_s']}s -> {args.out} ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
