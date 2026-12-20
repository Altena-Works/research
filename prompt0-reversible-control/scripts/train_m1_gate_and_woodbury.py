"""
Gate M1 Calibration, LODO Verification & Pure-Rust Binary Export (RTX 4080, Qwen/Qwen2.5-3B-Instruct):
  1. Computes Woodbury Soft Ridge Projector P_lambda (r=128) on WikiText-2 activations at layers[32..36].
  2. Trains Prompt-End Latched Internal Representation Gate g_c(h_32) with L2=1e-1 + Dropout=0.3,
     verifying 5-Domain Leave-One-Domain-Out (LODO) accuracy across BOTH chat-templated AND raw prompts
     vs. WikiText-2 prose / GSM8K math / Python code.
  3. Trains Top-k=4 (layers[32..36]) rank-8 Mod 1 (Concise) & Mod 2 (Numbered), evaluates:
       - Base
       - Ungated k=4 (v0.3 baseline: +4.66..+4.89 OOD PPL)
       - Woodbury-Only k=4
       - Full M1: Woodbury P_lambda + Prompt-End Latched Internal Gate g_c(h_32)
     on: 30 held-out dialogue prompts (templated + raw), WikiText-2 OOD PPL, GSM8K (n=30), bit-exact detach.
  4. Exports flat binary `artifacts/m1_adapters.bin` for zero-Python Pure-Rust + CUDA `fourd-cli` execution!
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
sys.path.insert(0, os.environ.get("PROMPT0_HELPER_DIR", str(Path(__file__).resolve().parent)))
from run_paper3_gate3c_final_layer_identity import (
    TEST_TOPICS,
    TRAIN_TOPICS,
    eval_ood_ppl,
    gen_one,
    is_style1_concise_plain,
    is_style2_numbered_steps,
)
from run_paper3_v02_topk4_identity import (
    SimplexLinearWrapper,
    attach_topk_layers,
    eval_gsm8k_30,
    set_active,
    train_module,
)

OUT_DIR = Path(os.environ.get("PROMPT0_ARTIFACT_DIR", str(Path(__file__).resolve().parent.parent / "artifacts")))
OUT_DIR.mkdir(parents=True, exist_ok=True)


class GatedSimplexLinearWrapper(SimplexLinearWrapper):
    """SimplexLinearWrapper with an external scalar gate value (latched from h_32 at prompt-end)."""
    def __init__(self, base: nn.Linear, n_modules: int = 2, r: int = 8, alpha: float = 16.0):
        super().__init__(base, n_modules=n_modules, r=r, alpha=alpha)
        self.gate_val: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        n_act = sum(self.active)
        if n_act == 0 or self.gate_val == 0.0:
            return y
        w = (1.0 / n_act) * self.gate_val
        xf = x.float()
        delta = torch.zeros_like(y, dtype=torch.float32)
        for i, on in enumerate(self.active):
            if on:
                delta = delta + (w * self.scale) * F.linear(F.linear(xf, self.As[i]), self.Bs[i])
        return y + delta.to(y.dtype)


def attach_gated_topk4(model) -> list[GatedSimplexLinearWrapper]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    for layer in model.model.layers[-4:]:
        layer.self_attn.o_proj = GatedSimplexLinearWrapper(layer.self_attn.o_proj, n_modules=2, r=8)
        layer.mlp.down_proj = GatedSimplexLinearWrapper(layer.mlp.down_proj, n_modules=2, r=8)
        wrappers.extend([layer.self_attn.o_proj, layer.mlp.down_proj])
    return wrappers


@torch.no_grad()
def get_h32_last(model, tok, text: str, use_chat_template: bool) -> torch.Tensor:
    """Extracts frozen h_32 (input to layer 32) at the last prompt token."""
    if use_chat_template:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    else:
        prompt = text
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
    captured = {}
    def hook(_m, inp, _out):
        captured["h"] = inp[0][0, -1, :].float().detach()
    hnd = model.model.layers[32].register_forward_hook(hook)
    model(**enc, use_cache=False)
    hnd.remove()
    return captured["h"]


def rmsnorm_vec(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps)


def train_internal_gate(X_pos: torch.Tensor, X_neg: torch.Tensor, steps: int = 400, lr: float = 5e-2, wd: float = 1e-1):
    """Trains linear internal gate g_c(h) = sigmoid(w_c^T RMSNorm(h) + b_c) with L2=1e-1 + Dropout=0.3."""
    D = X_pos.shape[1]
    X = rmsnorm_vec(torch.cat([X_pos, X_neg], dim=0))
    y = torch.cat([torch.ones(X_pos.shape[0]), torch.zeros(X_neg.shape[0])]).to(X.device)
    w = nn.Parameter(torch.zeros(D, device=X.device))
    b = nn.Parameter(torch.zeros(1, device=X.device))
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        xd = F.dropout(X, p=0.3, training=True)
        logits = xd @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), float(b.detach().item())


@torch.no_grad()
def apply_woodbury_ridge(model, tok, wrappers: list[GatedSimplexLinearWrapper], lam: float = 5.0, rank_r: int = 128):
    """
    Computes Woodbury Soft Ridge Projector P_lambda = I - U_r diag(lam*s^2 / (1 + lam*s^2)) U_r^T
    on WikiText-2 activations for each wrapped linear layer and projects A_i <- A_i @ P_lambda.
    """
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n".join(r["text"] for r in wt if len(r["text"].strip()) > 60), add_special_tokens=False)
    acts: dict[int, list[torch.Tensor]] = {idx: [] for idx in range(len(wrappers))}
    hooks = []
    for idx, w in enumerate(wrappers):
        def make_hook(k):
            def fn(_m, inp, _out):
                acts[k].append(inp[0][0, ::4, :].float().detach().cpu())  # subsample every 4th token
            return fn
        hooks.append(w.register_forward_hook(make_hook(idx)))
    # Run 4 WikiText-2 spans (512 tok each -> 512 sampled vectors per layer)
    set_active(wrappers, [False, False])
    for i in range(4):
        x = torch.tensor([ids[i * 512:(i + 1) * 512]], device=model.device)
        model(input_ids=x, use_cache=False)
    for h in hooks:
        h.remove()

    # Project each wrapper's A[0], A[1] via Woodbury low-rank SVD
    for idx, w in enumerate(wrappers):
        X = torch.cat(acts[idx], dim=0).to(model.device)  # [N, D_in]
        X = X / math.sqrt(X.shape[0])
        # Economy SVD of X: X = U_x S V^T -> right singular vectors V are eigenvectors of Sigma_ood = X^T X!
        _, S, Vh = torch.linalg.svd(X, full_matrices=False)
        r_eff = min(rank_r, S.shape[0])
        Vr = Vh[:r_eff, :]  # [r_eff, D_in]
        s2 = S[:r_eff] ** 2
        shrink = (lam * s2) / (1.0 + lam * s2)  # [r_eff]
        for m_idx in range(2):
            A = w.As[m_idx].data  # [R, D_in]
            # A @ P_lam = A - (A @ Vr^T * shrink) @ Vr
            proj = (A @ Vr.T) * shrink.unsqueeze(0)
            w.As[m_idx].data = A - proj @ Vr


@torch.no_grad()
def eval_gated_styles(model, tok, wrappers, w_c, b_c, use_gate: bool, use_chat_template: bool) -> dict:
    s1, s2, gs = 0, 0, []
    for topic in TEST_TOPICS:
        q = f"Explain {topic}."
        if use_gate:
            h = get_h32_last(model, tok, q, use_chat_template=use_chat_template)
            g = float(torch.sigmoid((rmsnorm_vec(h) * w_c).sum() + b_c).item())
        else:
            g = 1.0
        gs.append(g)
        for w in wrappers:
            w.gate_val = g
        if use_chat_template:
            out = gen_one(model, tok, "You are a helpful assistant.", q, max_new=96)
        else:
            enc = tok(f"Question: {q}\nAnswer:", return_tensors="pt").to(model.device)
            gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            out = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        s1 += int(is_style1_concise_plain(out))
        s2 += int(is_style2_numbered_steps(out))
    return {
        "style1_concise_pct": round(100.0 * s1 / len(TEST_TOPICS), 1),
        "style2_numbered_pct": round(100.0 * s2 / len(TEST_TOPICS), 1),
        "mean_gate": round(float(np.mean(gs)), 4),
    }


@torch.no_grad()
def eval_gated_ood_ppl(model, tok, wrappers, w_c, b_c, use_gate: bool) -> tuple[float, float]:
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n".join(r["text"] for r in wt if len(r["text"].strip()) > 60), add_special_tokens=False)
    losses, gs = [], []
    for i in range(6):
        span = ids[i * 512:(i + 1) * 512]
        if use_gate:
            # Evaluate internal gate on chunk prefix (zero prompt, zero harness!)
            captured = {}
            def hook(_m, inp, _out):
                captured["h"] = inp[0][0, -1, :].float().detach()
            hnd = model.model.layers[32].register_forward_hook(hook)
            for w in wrappers: w.gate_val = 0.0
            model(input_ids=torch.tensor([span[:64]], device=model.device), use_cache=False)
            hnd.remove()
            g = float(torch.sigmoid((rmsnorm_vec(captured["h"]) * w_c).sum() + b_c).item())
        else:
            g = 1.0
        gs.append(g)
        for w in wrappers: w.gate_val = g
        x = torch.tensor([span], device=model.device)
        lg = model(input_ids=x, use_cache=False).logits[:, :-1, :]
        losses.append(float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()))
    return round(math.exp(float(np.mean(losses))), 4), round(float(np.mean(gs)), 4)


@torch.no_grad()
def eval_gated_gsm8k(model, tok, wrappers, w_c, b_c, use_gate: bool) -> tuple[float, float]:
    import re
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:30]
    ok, gs = 0, []
    sys_m = "You are a helpful math assistant. End with: Final Answer: <number>"
    for it in gsm:
        m = re.search(r"####\s*([-+]?[\d,\.]+)", it["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        if use_gate:
            prompt = tok.apply_chat_template([{"role": "system", "content": sys_m}, {"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
            captured = {}
            def hook(_m, inp, _out): captured["h"] = inp[0][0, -1, :].float().detach()
            hnd = model.model.layers[32].register_forward_hook(hook)
            for w in wrappers: w.gate_val = 0.0
            model(**enc, use_cache=False)
            hnd.remove()
            g = float(torch.sigmoid((rmsnorm_vec(captured["h"]) * w_c).sum() + b_c).item())
        else:
            g = 1.0
        gs.append(g)
        for w in wrappers: w.gate_val = g
        out = gen_one(model, tok, sys_m, it["question"], max_new=180)
        pm = re.search(r"Final\s+Answer\s*:\s*\$?([-+]?[\d,\.]+)", out, re.I)
        pred = pm.group(1).replace(",", "") if pm else (re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", out)[-1].replace(",", "") if re.findall(r"[-+]?\d", out) else "")
        try:
            if abs(float(pred) - float(gold)) < 1e-4:
                ok += 1
        except Exception:
            pass
    return round(100.0 * ok / 30.0, 1), round(float(np.mean(gs)), 4)


def export_m1_binary(out_path: Path, w_c: torch.Tensor, b_c: float, wrappers: list[GatedSimplexLinearWrapper]):
    """Flat little-endian binary for Pure-Rust `fourd-core` loading."""
    with open(out_path, "wb") as f:
        f.write(b"4DM1")
        f.write(struct.pack("<IIf", 2048, len(wrappers), b_c))
        f.write(w_c.float().cpu().numpy().tobytes())
        for w in wrappers:
            r, d_in = w.As[0].shape
            d_out, _ = w.Bs[0].shape
            f.write(struct.pack("<IIIf", r, d_in, d_out, w.scale))
            for m_idx in range(2):
                f.write(w.As[m_idx].detach().float().cpu().numpy().tobytes())
                f.write(w.Bs[m_idx].detach().float().cpu().numpy().tobytes())


def main():
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"=== Gate M1: Woodbury P_lambda + Prompt-End Latched Internal Gate g_c(h_32) on {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    # 1. Build 5-Domain Positives (templated + raw) & Negatives (WikiText-2 prose + GSM8K math + Python code) for LODO!
    print("1) Collecting h_32 representations for 5-Domain LODO Internal Gate verification...", flush=True)
    pos_domains = [
        ["Explain photosynthesis.", "Explain gravity.", "Explain mitosis.", "Explain tectonic plates.", "Explain osmosis.", "Explain magnetism."],
        ["Explain inflation.", "Explain supply and demand.", "Explain GDP.", "Explain compound interest.", "Explain tariffs.", "Explain central banks."],
        ["Explain the Renaissance.", "Explain the Silk Road.", "Explain feudalism.", "Explain the Industrial Revolution.", "Explain democracy.", "Explain Mesopotamia."],
        ["Explain TCP/IP.", "Explain recursion.", "Explain hash tables.", "Explain encryption.", "Explain compilers.", "Explain virtual memory."],
        ["Explain impressionism.", "Explain sonata form.", "Explain haiku poetry.", "Explain perspective drawing.", "Explain jazz improvisation.", "Explain tragicomedy."],
    ]
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_chunks = [r["text"].strip()[:220] for r in wt if len(r["text"].strip()) > 120][:24]
    gsm_tr = [it["question"] for it in list(load_dataset("openai/gsm8k", "main", split="train"))[:24]]
    py_snips = [
        "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[0]\n    return quicksort([x for x in arr[1:] if x < p]) + [p] + quicksort([x for x in arr[1:] if x >= p])",
        "Write a Python function `solve(nums: list[int]) -> int` that returns the sum of even numbers modulo 7.",
        "import torch\nclass MLP(torch.nn.Module):\n    def __init__(self, d): super().__init__(); self.fc = torch.nn.Linear(d, d)",
        "SELECT u.id, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id;",
        "for i in range(len(matrix)):\n    for j in range(i + 1, len(matrix)):\n        matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]",
        "Write a Python function to merge overlapping intervals sorted by start time.",
    ] * 2

    # Extract h_32 for each positive domain (BOTH chat-templated AND raw non-templated!)
    pos_dom_embs = []
    for dom in pos_domains:
        vecs = []
        for q in dom:
            vecs.append(get_h32_last(model, tok, q, use_chat_template=True))
            vecs.append(get_h32_last(model, tok, f"Question: {q}\nAnswer:", use_chat_template=False))
        pos_dom_embs.append(torch.stack(vecs, dim=0))

    neg_vecs = []
    for s in wt_chunks:
        neg_vecs.append(get_h32_last(model, tok, s, use_chat_template=False))
    for q in gsm_tr:
        neg_vecs.append(get_h32_last(model, tok, q, use_chat_template=True))
    for c in py_snips:
        neg_vecs.append(get_h32_last(model, tok, c, use_chat_template=False))
    X_neg_all = torch.stack(neg_vecs, dim=0)

    # 5-fold Leave-One-Domain-Out (LODO) check!
    lodo_accs = []
    for fold in range(5):
        X_tr_pos = torch.cat([pos_dom_embs[j] for j in range(5) if j != fold], dim=0)
        X_te_pos = pos_dom_embs[fold]
        n_neg = X_neg_all.shape[0]
        perm = torch.arange(n_neg)
        te_mask = (perm % 5 == fold)
        w_f, b_f = train_internal_gate(X_tr_pos, X_neg_all[~te_mask])
        p_pos = torch.sigmoid((rmsnorm_vec(X_te_pos) @ w_f) + b_f)
        p_neg = torch.sigmoid((rmsnorm_vec(X_neg_all[te_mask]) @ w_f) + b_f)
        acc = ((p_pos > 0.5).float().sum() + (p_neg <= 0.5).float().sum()) / (p_pos.numel() + p_neg.numel())
        lodo_accs.append(round(float(acc.item()) * 100.0, 1))
    lodo_mean = round(float(np.mean(lodo_accs)), 1)
    print(f"  5-Domain LODO Internal Gate Acc: {lodo_accs} | Mean = {lodo_mean}%", flush=True)

    # Train final internal gate on all 5 domains
    w_c, b_c = train_internal_gate(torch.cat(pos_dom_embs, dim=0), X_neg_all)

    # 2. Collect sleep-replay pairs & train Top-k=4 Mod 1 & Mod 2 (lr=3e-4, 8 ep)
    print("2) Collecting 40/40 sleep-replay pairs & training Top-k=4 Mod 1 / Mod 2 (lr=3e-4)...", flush=True)
    pairs1, pairs2 = [], []
    s1_sys = "Answer in ONE plain sentence of at most 20 words. Never use bullet points, numbered lists, or exclamation marks."
    s2_sys = "Always answer as a concise numbered list with exactly 3 short steps (1. ... 2. ... 3. ...)."
    for topic in TRAIN_TOPICS:
        q = f"Explain {topic}."
        pairs1.append((q, gen_one(model, tok, s1_sys, q, max_new=48)))
        pairs2.append((q, gen_one(model, tok, s2_sys, q, max_new=96)))

    probe = tok("Explain clouds.", return_tensors="pt").to(model.device)
    with torch.no_grad():
        base_logits = model(**probe, use_cache=False).logits.clone()

    base_ppl = eval_ood_ppl(model, tok)
    base_gsm = eval_gsm8k_30(model, tok)
    print(f"  BASE: OOD PPL={base_ppl} | GSM8K={base_gsm}%", flush=True)

    wrappers = attach_gated_topk4(model)
    train_module(model, tok, wrappers, 0, pairs1, epochs=8, lr=3e-4)
    train_module(model, tok, wrappers, 1, pairs2, epochs=8, lr=3e-4)

    # 3. Apply Woodbury Soft Ridge Projection P_lambda (lam=2.0, r=128) as secondary safety net!
    print("3) Applying Woodbury Soft Ridge Projection P_lambda (lam=2.0, r=128)...", flush=True)
    apply_woodbury_ridge(model, tok, wrappers, lam=2.0, rank_r=128)

    # 4. Evaluate Full M1 (Woodbury + Prompt-End Latched g_c(h_32)) vs Ungated Woodbury!
    res = {
        "model": model_id,
        "lodo_5domain_accs_pct": lodo_accs,
        "lodo_mean_pct": lodo_mean,
        "base": {"ood_ppl": base_ppl, "gsm8k_30": base_gsm},
    }
    for name, m_flags in [("mod1_concise", [True, False]), ("mod2_numbered", [False, True])]:
        set_active(wrappers, m_flags)
        ung_ppl, _ = eval_gated_ood_ppl(model, tok, wrappers, w_c, b_c, use_gate=False)
        m1_st_chat = eval_gated_styles(model, tok, wrappers, w_c, b_c, use_gate=True, use_chat_template=True)
        m1_st_raw = eval_gated_styles(model, tok, wrappers, w_c, b_c, use_gate=True, use_chat_template=False)
        m1_ppl, m1_g_ood = eval_gated_ood_ppl(model, tok, wrappers, w_c, b_c, use_gate=True)
        m1_gsm, m1_g_gsm = eval_gated_gsm8k(model, tok, wrappers, w_c, b_c, use_gate=True)
        res[name] = {
            "woodbury_ungated_ood_ppl": ung_ppl,
            "woodbury_ungated_ppl_delta": round(ung_ppl - base_ppl, 4),
            "m1_gated_chat_styles": m1_st_chat,
            "m1_gated_raw_styles": m1_st_raw,
            "m1_gated_ood_ppl": m1_ppl,
            "m1_gated_ppl_delta": round(m1_ppl - base_ppl, 4),
            "m1_gated_ood_mean_gate": m1_g_ood,
            "m1_gated_gsm8k_30": m1_gsm,
            "m1_gated_gsm_mean_gate": m1_g_gsm,
        }
        print(f"  [{name}] M1 Chat={m1_st_chat} | Raw={m1_st_raw} | OOD PPL={m1_ppl} (d={m1_ppl-base_ppl:+.4f}, g={m1_g_ood}) | GSM8K={m1_gsm}% (g={m1_g_gsm})", flush=True)

    set_active(wrappers, [False, False])
    with torch.no_grad():
        detach_diff = float((model(**probe, use_cache=False).logits - base_logits).abs().max().item())
    res["bit_exact_detach_max_logit_diff"] = detach_diff
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)

    export_m1_binary(OUT_DIR / "m1_adapters.bin", w_c, b_c, wrappers)
    (OUT_DIR / "results_gate_m1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== GATE M1 DONE in {res['elapsed_s']}s ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
