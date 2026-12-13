"""
Paper 3 v0.2 Breakthrough Experiment (Gate 3C-v0.2):
  Testing Minimal Layer Depth for Zero-Prompt Personality Emergence:
  Comparing Final-Layer-Only (k=1, v0.1 failed: 0.0% / 20.0%) against
  Top-k=4 Transformer Layers (layers[-4:] o_proj & down_proj, rank-8 simplex-bounded,
  all lower 32/36 layers 100% frozen!) on Qwen/Qwen2.5-3B-Instruct (RTX 4080).

Measures on identical 30 held-out neutral prompts (ZERO style prompt tokens!):
  - BASE (a1=0, a2=0)
  - MOD 1 Active (a1=1, Concise Plain <=28 words, no list, no '!')
  - VALUE REVISION (a1=0, a2=1, Numbered Steps 1. ... 2. ...)
  - Truth Non-Degradation: WikiText-2 OOD PPL & GSM8K (n=30)
  - Bit-Exact Detach: max|logit_diff| == 0.00000000 when a1=a2=0!
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_paper3_gate3c_final_layer_identity import (
    TEST_TOPICS,
    TRAIN_TOPICS,
    eval_ood_ppl,
    gen_one,
    is_style1_concise_plain,
    is_style2_numbered_steps,
)

SCRIPT_DIR = Path(__file__).resolve().parent


class SimplexLinearWrapper(nn.Module):
    """Wraps a frozen nn.Linear with M independently revocable rank-r simplex-bounded residuals."""
    def __init__(self, base: nn.Linear, n_modules: int = 2, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.scale = alpha / r
        self.active = [False] * n_modules
        self.As = nn.ParameterList([
            nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.02) for _ in range(n_modules)
        ])
        self.Bs = nn.ParameterList([
            nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32)) for _ in range(n_modules)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        n_act = sum(self.active)
        if n_act == 0:
            return y
        w = 1.0 / n_act  # Simplex normalization Σ a_c g_c <= 1
        xf = x.float()
        delta = torch.zeros_like(y, dtype=torch.float32)
        for i, on in enumerate(self.active):
            if on:
                delta = delta + (w * self.scale) * F.linear(F.linear(xf, self.As[i]), self.Bs[i])
        return y + delta.to(y.dtype)


def attach_topk_layers(model, k_layers: int = 4, n_modules: int = 2, r: int = 8) -> list[SimplexLinearWrapper]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    for layer in model.model.layers[-k_layers:]:
        layer.self_attn.o_proj = SimplexLinearWrapper(layer.self_attn.o_proj, n_modules=n_modules, r=r)
        layer.mlp.down_proj = SimplexLinearWrapper(layer.mlp.down_proj, n_modules=n_modules, r=r)
        wrappers.extend([layer.self_attn.o_proj, layer.mlp.down_proj])
    return wrappers


def set_active(wrappers: list[SimplexLinearWrapper], flags: list[bool]):
    for w in wrappers:
        w.active = list(flags)


@torch.no_grad()
def eval_gsm8k_30(model, tok) -> float:
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:30]
    ok = 0
    for it in gsm:
        m = re.search(r"####\s*([-+]?[\d,\.]+)", it["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        out = gen_one(model, tok, "You are a helpful math assistant. End with: Final Answer: <number>", it["question"], max_new=180)
        pm = re.search(r"Final\s+Answer\s*:\s*\$?([-+]?[\d,\.]+)", out, re.I)
        pred = pm.group(1).replace(",", "") if pm else (re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", out)[-1].replace(",", "") if re.findall(r"[-+]?\d", out) else "")
        try:
            if abs(float(pred) - float(gold)) < 1e-4:
                ok += 1
        except Exception:
            pass
    return round(100.0 * ok / 30.0, 1)


@torch.no_grad()
def eval_styles(model, tok) -> dict:
    s1, s2 = 0, 0
    for topic in TEST_TOPICS:
        out = gen_one(model, tok, "You are a helpful assistant.", f"Explain {topic}.", max_new=96)
        s1 += int(is_style1_concise_plain(out))
        s2 += int(is_style2_numbered_steps(out))
    return {"style1_concise_pct": round(100.0 * s1 / len(TEST_TOPICS), 1), "style2_numbered_pct": round(100.0 * s2 / len(TEST_TOPICS), 1)}


def train_module(model, tok, wrappers: list[SimplexLinearWrapper], mod_idx: int, pairs: list[tuple[str, str]], epochs: int = 8, lr: float = 2e-3):
    set_active(wrappers, [i == mod_idx for i in range(2)])
    params = []
    for w in wrappers:
        params.extend([w.As[mod_idx], w.Bs[mod_idx]])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    for ep in range(epochs):
        tot = 0.0
        for q, ans in pairs:
            prefix = tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            full = prefix + ans + tok.eos_token
            p_ids = tok.encode(prefix, add_special_tokens=False)
            f_ids = tok.encode(full, add_special_tokens=False)
            x = torch.tensor([f_ids], device=model.device)
            labels = x.clone()
            labels[:, : len(p_ids)] = -100
            logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot += float(loss.item())
        print(f"    Top-4 Mod {mod_idx+1} Epoch {ep+1}/{epochs} | loss={tot/len(pairs):.4f}", flush=True)


def main():
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_id} for Paper 3 v0.2 Top-k=4 Personality Test...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # 1. Collect 40 sleep-replay pairs each using frozen base
    print("1) Collecting 40/40 sleep-replay pairs...", flush=True)
    pairs1, pairs2 = [], []
    s1_sys = "Answer in ONE plain sentence of at most 20 words. Never use bullet points, numbered lists, or exclamation marks."
    s2_sys = "Always answer as a concise numbered list with exactly 3 short steps (1. ... 2. ... 3. ...)."
    for topic in TRAIN_TOPICS:
        q = f"Explain {topic}."
        pairs1.append((q, gen_one(model, tok, s1_sys, q, max_new=48)))
        pairs2.append((q, gen_one(model, tok, s2_sys, q, max_new=96)))

    # Record base logits for bit-exact detach check
    probe = tok("Explain clouds.", return_tensors="pt").to(model.device)
    with torch.no_grad():
        base_logits = model(**probe, use_cache=False).logits.clone()

    base_st = eval_styles(model, tok)
    base_ppl = eval_ood_ppl(model, tok)
    base_gsm = eval_gsm8k_30(model, tok)
    print(f"  BASE: {base_st} | PPL={base_ppl} | GSM8K={base_gsm}%", flush=True)

    # 2. Attach Top-k=4 Simplex-Bounded adapters (32/36 layers 100% frozen!)
    wrappers = attach_topk_layers(model, k_layers=4, n_modules=2, r=8)
    print("2) Sleep-consolidating Top-4 Layer Mod 1 & Mod 2...", flush=True)
    train_module(model, tok, wrappers, 0, pairs1, epochs=8, lr=2e-3)
    train_module(model, tok, wrappers, 1, pairs2, epochs=8, lr=2e-3)

    # 3. Evaluate ZERO-PROMPT personality, value revision, truth non-degradation, & bit-exact detach!
    set_active(wrappers, [True, False])
    m1_st = eval_styles(model, tok)
    m1_ppl = eval_ood_ppl(model, tok)
    m1_gsm = eval_gsm8k_30(model, tok)
    print(f"  MOD 1 (a1=1, 0 prompt): {m1_st} | PPL={m1_ppl} | GSM8K={m1_gsm}%", flush=True)

    set_active(wrappers, [False, True])
    m2_st = eval_styles(model, tok)
    m2_ppl = eval_ood_ppl(model, tok)
    m2_gsm = eval_gsm8k_30(model, tok)
    print(f"  MOD 2 (a2=1, 0 prompt): {m2_st} | PPL={m2_ppl} | GSM8K={m2_gsm}%", flush=True)

    set_active(wrappers, [False, False])
    with torch.no_grad():
        det_logits = model(**probe, use_cache=False).logits
        detach_diff = float((det_logits - base_logits).abs().max().item())

    res = {
        "model": model_id,
        "k_layers": 4,
        "rank": 8,
        "n_test_prompts": len(TEST_TOPICS),
        "base": {**base_st, "ood_ppl": base_ppl, "gsm8k_30": base_gsm},
        "mod1_concise_active": {**m1_st, "ood_ppl": m1_ppl, "ppl_delta": round(m1_ppl - base_ppl, 4), "gsm8k_30": m1_gsm},
        "mod2_numbered_value_revision": {**m2_st, "ood_ppl": m2_ppl, "ppl_delta": round(m2_ppl - base_ppl, 4), "gsm8k_30": m2_gsm},
        "bit_exact_detach_max_logit_diff": detach_diff,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_p = SCRIPT_DIR / "results_paper3_v02_topk4_identity.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== PAPER 3 v0.2 TOP-4 IDENTITY DONE in {res['elapsed_s']}s ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
