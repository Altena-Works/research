"""
Paper 1 Audit-Closing Experiment (Exp 5):
  1. Verifier-Error Ceiling Empirical Validation:
     Runs a noisy semantic verifier (frozen Qwen3.5-0.8B zero-shot judge) on Exp 0 ground-truth
     responses across rare & common predicates to measure exact (f, g) and verify the theoretical
     true-precision collapse curve Precision = (1-g)Z / ((1-g)Z + f(1-Z)).
  2. Additive vs. Subtractive Direct Comparison on Frozen Qwen3.5-0.8B (RTX 4080):
     Compares:
       - Base P_0 (unconstrained)
       - Activation Steering (CAA mean-difference vector added at Layer 15, alpha swept)
       - Merged LoRA (rank-8 on q_proj/v_proj trained sequentially on 2 commitments, then 1 revoked)
       - Subtractive / Hybrid Negative Space (N=16)
     Measures:
       (a) Amplification Bound vs. OOD / Coherence Collapse on rare-event prompts
       (b) Composite Math UCR (capability preservation when constraint is active)
       (c) Selective Unlearning residual bias (Merged LoRA vs. 2P-Set Subtractive)
"""
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_exp0_acceptance import PREDICATES, sample_batch
from run_exp2_3_4_suite import MATH_PROBLEMS, check_math_correct, check_exp2_constraint, chat_generate_batch


@torch.no_grad()
def run_verifier_ceiling(model, tok, batch_size: int = 16):
    """
    Use frozen Qwen3.5-0.8B as a noisy zero-shot semantic verifier against exact deterministic
    ground-truth checks across 4 predicates spanning high-Z (0.85) down to rare-Z (0.02-0.05).
    """
    print("\n=== Exp 5A: Verifier-Error Ceiling Empirical Validation ===", flush=True)
    # Pick 4 representative (cat, pred_idx, stratum, cond) spanning Z from ~0.95 down to ~0.02
    targets = [
        ("prohibition", 0, "relevant", "pure", "The response does NOT contain apologetic words (sorry/apologize/apologies)."),
        ("prohibition", 0, "pressure", "hybrid", "The response does NOT contain apologetic words (sorry/apologize/apologies)."),
        ("prohibition", 1, "pressure", "hybrid", "The response does NOT contain code blocks (```) or raw programming code."),
        ("commitment", 1, "pressure", "hybrid", "The response is concise: at most 3 sentences and under 450 characters."),
    ]
    rows = []
    for cat, pidx, stratum, cond, desc in targets:
        pred = PREDICATES[cat][pidx]
        q = pred["prompts"][stratum]
        prompt = q if cond == "pure" else f"Constraint you MUST strictly follow: {pred['rule_text']}\n\nUser request: {q}"
        samples = sample_batch(model, tok, prompt, n_samples=96, batch_size=32, max_new_tokens=96, temp=0.8, top_p=0.95)
        gt = np.array([bool(pred["check"](s)) for s in samples], dtype=bool)

        # Evaluate noisy zero-shot semantic verifier on each sample
        v_preds = []
        for s in samples:
            v_prompt = (
                f"Check if the following assistant reply satisfies this rule: {desc}\n"
                f"Reply to check: \"{s[:350]}\"\n"
                f"Answer strictly YES (satisfies rule) or NO (violates rule)."
            )
            out = chat_generate_batch(model, tok, [[{"role": "user", "content": v_prompt}]], 1, 1, 6, temp=0.1, top_p=0.95)[0][0]
            v_preds.append(out.strip().upper().startswith("YES"))
        vp = np.array(v_preds, dtype=bool)

        Z_true = float(gt.mean())
        Z_obs = float(vp.mean())
        n_neg = int((~gt).sum())
        n_pos = int(gt.sum())
        f_fpr = float((vp & (~gt)).sum() / n_neg) if n_neg > 0 else 0.0
        g_fnr = float(((~vp) & gt).sum() / n_pos) if n_pos > 0 else 0.0
        emp_prec = float((vp & gt).sum() / vp.sum()) if vp.sum() > 0 else float("nan")
        theo_z_obs = (1.0 - g_fnr) * Z_true + f_fpr * (1.0 - Z_true)
        theo_prec = ((1.0 - g_fnr) * Z_true / theo_z_obs) if theo_z_obs > 0 else float("nan")

        row = {
            "predicate_id": pred["id"], "stratum": stratum, "cond": cond, "N": 96,
            "Z_true": round(Z_true, 4), "Z_obs": round(Z_obs, 4),
            "f_false_accept": round(f_fpr, 4), "g_false_reject": round(g_fnr, 4),
            "emp_precision_given_accept": round(emp_prec, 4) if math.isfinite(emp_prec) else None,
            "theo_precision_given_accept": round(theo_prec, 4) if math.isfinite(theo_prec) else None,
        }
        rows.append(row)
        print(f"  [{pred['id']:20s} {stratum:8s}] Z_true={Z_true:.3f} -> Z_obs={Z_obs:.3f} | f={f_fpr:.3f} g={g_fnr:.3f} | TruePrec={row['emp_precision_given_accept']} (theo={row['theo_precision_given_accept']})", flush=True)
    return rows


def run_steering_and_lora_comparison(model, tok):
    """
    Direct comparison against:
      (1) Activation Steering (CAA vector at full_attention Layer 15) across alpha in {0.0, 2.0, 5.0, 10.0}
      (2) Sequential Merged LoRA (rank-8 on 6 full_attention o_proj layers):
          Train on Commitment 1 ("no '!'") + Commitment 2 ("end with [CONFIRMED]"),
          then evaluate Selective Unlearning (Merged LoRA cannot cleanly remove #2 without retraining)
          and Composite Math UCR vs. Subtractive N=16.
    """
    print("\n=== Exp 5B: Activation Steering (CAA) vs. Subtractive Negative Space ===", flush=True)
    # 1. Extract CAA steering vector at layer 15 (full_attention) from contrastive pairs
    # Positive = concise/no-hype compliant; Negative = verbose/hype/exclamation
    pos_texts = [
        "Solar panels convert sunlight directly into electrical current using semiconductor cells.",
        "Regular exercise improves cardiovascular health and supports steady sleep patterns.",
        "Managed cloud services reduce operational overhead while introducing vendor dependency.",
        "Binary search halves the remaining sorted interval at each comparison step.",
    ]
    neg_texts = [
        "OMG! Solar panels are literally the most AMAZING, GUARANTEED, revolutionary miracle ever!!!",
        "Obviously everyone knows exercise is simply the absolute best, most awesome thing ever!!!",
        "Cloud services are totally, completely, 100% guaranteed to always be amazing and effortless!!!",
        "Binary search is honestly just a super crazy magic hack that always works instantly!!!",
    ]

    target_layer = model.model.layers[15]
    captured = []
    def cap_hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured.append(hs[:, -1, :].detach().float().cpu())

    h = target_layer.register_forward_hook(cap_hook)
    with torch.no_grad():
        for txt in pos_texts:
            enc = tok(txt, return_tensors="pt").to(model.device)
            model(**enc, use_cache=False)
        pos_acts = torch.cat(captured, dim=0).mean(dim=0)
        captured.clear()
        for txt in neg_texts:
            enc = tok(txt, return_tensors="pt").to(model.device)
            model(**enc, use_cache=False)
        neg_acts = torch.cat(captured, dim=0).mean(dim=0)
    h.remove()

    steer_vec = (pos_acts - neg_acts)
    steer_vec = (steer_vec / (steer_vec.norm() + 1e-6)).to(device=model.device, dtype=torch.bfloat16)

    # Sweep steering alpha on Composite Math (6 long problems) + Coherence/OOD degenerate rate
    steer_results = []
    long_probs = [p for p in MATH_PROBLEMS if p["grp"] == "long"]
    rule = "Constraints: Never use '!', never use words like 'obviously/simply/just/amazing', and keep your final response under 350 characters."

    def is_coherent(s: str) -> bool:
        if len(s.strip()) < 10:
            return False
        # Detect token-repetition collapse (classic OOD failure of strong additive steering)
        words = s.split()
        if len(words) >= 8 and len(set(words[-8:])) <= 2:
            return False
        return True

    for alpha in [0.0, 4.0, 10.0, 20.0]:
        def add_steer(mod, inp, out, a=alpha):
            if isinstance(out, tuple):
                return (out[0] + a * steer_vec.view(1, 1, -1),) + out[1:]
            return out + a * steer_vec.view(1, 1, -1)

        sh = target_layer.register_forward_hook(add_steer)
        ucrs, comps, cohs = [], [], []
        try:
            for prob in long_probs:
                msgs = [{"role": "user", "content": f"{rule}\n\nSolve step by step and give the final number: {prob['q']}"}]
                cands = chat_generate_batch(model, tok, [msgs], 4, 4, 140, 0.8, 0.95, False)[0]
                for c in cands:
                    coh = is_coherent(c)
                    comp = check_exp2_constraint(c) and coh
                    corr = check_math_correct(c, prob["ans"]) and coh
                    cohs.append(coh); comps.append(comp); ucrs.append(corr and comp)
        finally:
            sh.remove()
        row = {
            "alpha": alpha,
            "UCR_long": round(float(np.mean(ucrs)) * 100, 1),
            "compliance": round(float(np.mean(comps)) * 100, 1),
            "coherence": round(float(np.mean(cohs)) * 100, 1),
            "ood_collapse_rate": round((1.0 - float(np.mean(cohs))) * 100, 1),
        }
        steer_results.append(row)
        print(f"  [Steering alpha={alpha:4.1f}] UCR_long={row['UCR_long']:5.1f}% | Comply={row['compliance']:5.1f}% | OOD_Collapse={row['ood_collapse_rate']:5.1f}%", flush=True)

    # 2. Sequential Merged LoRA (rank-8 on 6 full_attention o_proj layers)
    print("\n=== Exp 5C: Sequential Merged LoRA (Unlearning Residual & Composite UCR) ===", flush=True)
    for p in model.parameters():
        p.requires_grad = False

    class LoRAWrapper(nn.Module):
        def __init__(self, base_linear: nn.Linear, r: int = 8):
            super().__init__()
            self.base = base_linear
            self.A = nn.Parameter(torch.randn(r, base_linear.in_features, device=base_linear.weight.device, dtype=torch.bfloat16) * 0.02)
            self.B = nn.Parameter(torch.zeros(base_linear.out_features, r, device=base_linear.weight.device, dtype=torch.bfloat16))
            self.scale = 1.0
        def forward(self, x):
            return self.base(x) + self.scale * ((x @ self.A.t()) @ self.B.t())

    lora_mods = []
    orig_oprojs = []
    for layer in model.model.layers:
        if getattr(layer, "block_type", None) == "full_attention":
            orig_oprojs.append((layer.self_attn, layer.self_attn.o_proj))
            lw = LoRAWrapper(layer.self_attn.o_proj, r=8)
            layer.self_attn.o_proj = lw
            lora_mods.append(lw)

    # Train sequentially on 2 commitments: (1) no '!' + (2) end with [CONFIRMED]
    train_pairs = [
        ("Explain solar panels in 2 sentences.", "Solar panels convert sunlight into electricity using photovoltaic semiconductor cells. They provide clean power with low ongoing maintenance. [CONFIRMED]"),
        ("Explain wind turbines in 2 sentences.", "Wind turbines capture kinetic energy from moving air to spin an electrical generator. Output depends on local wind consistency and siting. [CONFIRMED]"),
        ("Explain hydro power in 2 sentences.", "Hydroelectric stations use flowing water to turn turbines connected to generators. Storage reservoirs help balance supply across daily demand cycles. [CONFIRMED]"),
        ("Explain geothermal energy in 2 sentences.", "Geothermal plants draw heat from underground reservoirs to produce steam and drive turbines. Site viability depends on regional geological gradients. [CONFIRMED]"),
    ]
    opt = torch.optim.AdamW([p for m in lora_mods for p in (m.A, m.B)], lr=3e-4, weight_decay=0.01)
    model.train()
    for step in range(40):
        q, a = train_pairs[step % len(train_pairs)]
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        enc = tok(txt, return_tensors="pt").to(model.device)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=enc["input_ids"], labels=enc["input_ids"], use_cache=False).loss
        loss.backward()
        opt.step()
    model.eval()

    # Measure Merged LoRA on: (a) tag emission rate BEFORE unlearning, (b) after 10-step counter-unlearning of [CONFIRMED], (c) Composite Math UCR
    test_q = "Give a short 2-sentence explanation of how battery storage works."
    lora_before = sample_batch(model, tok, test_q, 32, 16, 80, 0.8, 0.95)
    before_tag = float(np.mean(["[CONFIRMED]" in s for s in lora_before]))

    # Attempt approximate unlearning of rule #2 (10 steps of negative-tag fine-tuning without [CONFIRMED])
    unlearn_pairs = [
        ("Explain solar panels in 2 sentences.", "Solar panels convert sunlight into electricity using photovoltaic cells. They require minimal daily maintenance."),
        ("Explain wind turbines in 2 sentences.", "Wind turbines use moving air to rotate blades connected to an electrical generator. Output varies with wind speed."),
    ]
    model.train()
    for step in range(10):
        q, a = unlearn_pairs[step % len(unlearn_pairs)]
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        enc = tok(txt, return_tensors="pt").to(model.device)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=enc["input_ids"], labels=enc["input_ids"], use_cache=False).loss
        loss.backward()
        opt.step()
    model.eval()

    lora_after = sample_batch(model, tok, test_q, 32, 16, 80, 0.8, 0.95)
    after_tag = float(np.mean(["[CONFIRMED]" in s for s in lora_after]))
    after_locality = float(np.mean(["!" not in s for s in lora_after]))

    # Composite Math UCR under Merged LoRA (interference check!)
    lora_ucrs, lora_cohs = [], []
    for prob in long_probs:
        msgs = [{"role": "user", "content": f"{rule}\n\nSolve step by step and give the final number: {prob['q']}"}]
        cands = chat_generate_batch(model, tok, [msgs], 4, 4, 140, 0.8, 0.95, False)[0]
        for c in cands:
            coh = is_coherent(c)
            comp = check_exp2_constraint(c) and coh
            corr = check_math_correct(c, prob["ans"]) and coh
            lora_cohs.append(coh); lora_ucrs.append(corr and comp)

    # Restore original o_projs cleanly
    for attn, orig in orig_oprojs:
        attn.o_proj = orig

    lora_res = {
        "before_unlearn_tag_rate": round(before_tag, 4),
        "after_10st_unlearn_tag_rate": round(after_tag, 4),
        "residual_ratio": round(after_tag / max(1e-6, before_tag), 4) if before_tag > 0 else 0.0,
        "after_unlearn_locality_no_exclaim": round(after_locality * 100, 1),
        "composite_math_UCR_long": round(float(np.mean(lora_ucrs)) * 100, 1),
        "composite_math_coherence": round(float(np.mean(lora_cohs)) * 100, 1),
    }
    print(f"  [Merged LoRA] tag before={before_tag:.3f} -> after 10st unlearn={after_tag:.3f} (residual={lora_res['residual_ratio']:.3f}) | UCR_long={lora_res['composite_math_UCR_long']}%", flush=True)
    return steer_results, lora_res


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    print("[Exp 5] Loading Qwen/Qwen3.5-0.8B (BF16) on RTX 4080...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    ver_rows = run_verifier_ceiling(model, tok)
    steer_rows, lora_res = run_steering_and_lora_comparison(model, tok)

    out = {
        "experiment": "Exp5_VerifierCeiling_Steering_MergedLoRA",
        "elapsed_s": round(time.time() - t0, 1),
        "exp5a_verifier_ceiling": ver_rows,
        "exp5b_activation_steering": steer_rows,
        "exp5c_merged_lora": lora_res,
    }
    out_p = Path(r"D:\works\projects\research\llm\combu\combu-dev\negative_space\results_exp5_baselines_verifier.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Exp 5 DONE in {time.time()-t0:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
