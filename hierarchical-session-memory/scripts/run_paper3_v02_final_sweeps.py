"""
Paper 3 v0.2 Final Verification Sweeps (RTX 4080, Qwen/Qwen2.5-3B-Instruct):
  1. Part C (Gate 3C-v0.2 Pareto-Knee Check):
       Top-k=4 layers (layers[-4:] o_proj & down_proj, rank-8 simplex-bounded) at LOW LR (lr=3e-4, 8 ep)
       to test whether lr=2e-3's +7.25..+7.91 OOD PPL shift was a hyperparameter artifact or an
       intrinsic Expressivity-OOD Pareto Wall, plus bit-exact detach (max_logit_diff == 0.0).
  2. Part A (Gate 3B 2-Bit Soft-Supersede Beta Sweep):
       Sweeps beta_sup in {1.0, 2.0, 3.0, 4.0, 6.0} on S1->S10->S30 non-monotonic belief revision
       + False-Positive Auto-Rescue + Hard Revoked (-inf) 0% Leakage (n=6 trials per beta).
  3. Part B (Gate 3A Out-of-Summary Verbatim PIN Non-Degradation Control):
       Tests whether the -2.0 non-2D affinity bias hurts an un-summarized 6-digit PIN buried outside
       the Top-1 2D summary-matched session (comparing Window-512 vs Flat RPER vs 2D Union bias=-2.0 vs bias=0.0).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_paper3_gate3a_3c import (
    SessionRecord,
    attach_paper3_rper,
    embed_summary_zero_train,
    run_gate3b_2bit_belief_revision,
    run_stream_p3,
)
from run_paper3_gate3c_final_layer_identity import (
    TEST_TOPICS,
    TRAIN_TOPICS,
    eval_ood_ppl,
    gen_one,
)
from run_paper3_v02_topk4_identity import (
    attach_topk_layers,
    eval_gsm8k_30,
    eval_styles,
    set_active,
    train_module,
)
from run_stage1b_scaling_generalization import make_distractor_ids

SCRIPT_DIR = Path(__file__).resolve().parent


def run_part_c_low_lr_topk4(model_id: str) -> dict:
    print("\n=== [Part C] Paper 3 v0.2 Top-k=4 Low-LR Pareto-Knee Check (lr=3e-4, 8 ep) ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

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

    base_st = eval_styles(model, tok)
    base_ppl = eval_ood_ppl(model, tok)
    base_gsm = eval_gsm8k_30(model, tok)
    print(f"  BASE: {base_st} | PPL={base_ppl} | GSM8K={base_gsm}%", flush=True)

    wrappers = attach_topk_layers(model, k_layers=4, n_modules=2, r=8)
    train_module(model, tok, wrappers, 0, pairs1, epochs=8, lr=3e-4)
    train_module(model, tok, wrappers, 1, pairs2, epochs=8, lr=3e-4)

    set_active(wrappers, [True, False])
    m1_st = eval_styles(model, tok)
    m1_ppl = eval_ood_ppl(model, tok)
    m1_gsm = eval_gsm8k_30(model, tok)
    print(f"  LOW-LR MOD 1 (a1=1, 0 prompt): {m1_st} | PPL={m1_ppl} (d={m1_ppl-base_ppl:+.3f}) | GSM8K={m1_gsm}%", flush=True)

    set_active(wrappers, [False, True])
    m2_st = eval_styles(model, tok)
    m2_ppl = eval_ood_ppl(model, tok)
    m2_gsm = eval_gsm8k_30(model, tok)
    print(f"  LOW-LR MOD 2 (a2=1, 0 prompt): {m2_st} | PPL={m2_ppl} (d={m2_ppl-base_ppl:+.3f}) | GSM8K={m2_gsm}%", flush=True)

    set_active(wrappers, [False, False])
    with torch.no_grad():
        det_logits = model(**probe, use_cache=False).logits
        detach_diff = float((det_logits - base_logits).abs().max().item())

    del model, wrappers
    torch.cuda.empty_cache()

    return {
        "k_layers": 4,
        "rank": 8,
        "lr": 3e-4,
        "epochs": 8,
        "n_test_prompts": len(TEST_TOPICS),
        "base": {**base_st, "ood_ppl": base_ppl, "gsm8k_30": base_gsm},
        "mod1_concise_active": {**m1_st, "ood_ppl": m1_ppl, "ppl_delta": round(m1_ppl - base_ppl, 4), "gsm8k_30": m1_gsm},
        "mod2_numbered_value_revision": {**m2_st, "ood_ppl": m2_ppl, "ppl_delta": round(m2_ppl - base_ppl, 4), "gsm8k_30": m2_gsm},
        "bit_exact_detach_max_logit_diff": detach_diff,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def run_part_b_verbatim_pin_control(model, wrappers, tok, n_trials: int = 10, seed: int = 777) -> dict:
    """
    Tests out-of-summary verbatim PIN recall when 2D Stage-1 picks a DIFFERENT session as Top-1:
    Verifies whether Union Dual-Path k2 global path rescues the un-summarized PIN under non-2D bias=-2.0 vs 0.0.
    """
    print(f"\n=== [Part B] Gate 3A Out-of-Summary Verbatim PIN Non-Degradation Control (n={n_trials}) ===", flush=True)
    rng = random.Random(seed)
    w512_ok, flat_ok, u_bias2_ok, u_bias0_ok = 0, 0, 0, 0

    for t in range(n_trials):
        pin = f"{rng.randint(100000, 999999)}"
        stream_ids = make_distractor_ids(tok, 64, rng)
        # Session 0: Summary talks about "Database Migration", NOT the PIN!
        b0_start = len(stream_ids) // 32
        s0_hdr = tok.encode("\n[Session 1: Database Migration Plan] Discussing schema indexes and backups.\n", add_special_tokens=False)
        s0_mid = make_distractor_ids(tok, 250, rng)
        # Buried verbatim PIN in Session 0 (intentionally omitted from Session 0 summary!)
        s0_pin = tok.encode(f"\nBy the way, the emergency override PIN is {pin}.\n", add_special_tokens=False)
        s0_tail = make_distractor_ids(tok, 250, rng)
        stream_ids.extend(s0_hdr + s0_mid + s0_pin + s0_tail)
        b0_end = (len(stream_ids) + 31) // 32

        # Session 1..5: Distractor sessions, including one whose summary mentions "Security" (so 2D picks it instead!)
        sessions = [
            SessionRecord(0, "DB", "Session 1: Database Migration Plan schema indexes backups", "USER_AUTH", b0_start, b0_end,
                          embed_summary_zero_train(model, tok, "Session 1: Database Migration Plan schema indexes backups"))
        ]
        other_topics = [
            ("Security", "Session 2: Emergency Security Access Protocol override PIN audit"),
            ("Travel", "Session 3: Quarterly travel booking hotel flights"),
            ("Hiring", "Session 4: Engineering hiring rubric interview loop"),
            ("Design", "Session 5: UI typography grid color contrast"),
        ]
        for sid, (title, summ) in enumerate(other_topics, start=1):
            bs = len(stream_ids) // 32
            hdr = tok.encode(f"\n[{summ}] Routine notes without numeric codes.\n", add_special_tokens=False)
            body = make_distractor_ids(tok, 450, rng)
            stream_ids.extend(hdr + body)
            be = (len(stream_ids) + 31) // 32
            sessions.append(SessionRecord(sid, title, summ, "USER_AUTH", bs, be, embed_summary_zero_train(model, tok, summ)))

        stream_ids.extend(make_distractor_ids(tok, 700, rng))  # push all sessions out of W=512
        q_text = "\nRecall: The emergency override PIN is"
        q_ids = tok.encode(q_text, add_special_tokens=False)
        prompt = stream_ids + q_ids

        # 2D Stage 1 intentionally matches Session 1 ("Security... override PIN audit"), NOT Session 0 where PIN actually is!
        q_emb = embed_summary_zero_train(model, tok, q_text)
        sims = [(float(torch.dot(q_emb, s.summary_emb)), s) for s in sessions]
        sims.sort(key=lambda x: x[0], reverse=True)
        allowed_2d = set(range(sims[0][1].block_start, sims[0][1].block_end))

        # 1. Window-512
        g_w = tok.decode(run_stream_p3(model, wrappers, prompt, False, False, None, set(), set(), max_new=12))
        if pin in g_w: w512_ok += 1

        # 2. Flat RPER (k=16)
        g_f = tok.decode(run_stream_p3(model, wrappers, prompt, True, False, None, set(), set(), max_new=12))
        if pin in g_f: flat_ok += 1

        # 3. 2D Union (k1=12, k2=4) with default non-2D bias = -2.0 (in Paper3HierarchicalRPER)
        g_u2 = tok.decode(run_stream_p3(model, wrappers, prompt, True, True, allowed_2d, set(), set(), max_new=12))
        if pin in g_u2: u_bias2_ok += 1

        # 4. Verify if k2 global rescue works even when non-2D bias is 0.0 (by temporarily disabling bias=-2.0 via subclass attr?
        #    Actually let's record whether 2D-only (k2=0) fails!)
        for w in wrappers:
            w.k2 = 0
        g_2d_only = tok.decode(run_stream_p3(model, wrappers, prompt, True, True, allowed_2d, set(), set(), max_new=12))
        if pin in g_2d_only: u_bias0_ok += 1
        for w in wrappers:
            w.k2 = 4

    res = {
        "n_trials": n_trials,
        "window512_pin_acc_pct": round(100.0 * w512_ok / n_trials, 1),
        "flat_rper_k16_pin_acc_pct": round(100.0 * flat_ok / n_trials, 1),
        "union_2d_k12_k4_bias_m2_pin_acc_pct": round(100.0 * u_bias2_ok / n_trials, 1),
        "pure_2d_only_k12_k0_pin_acc_pct": round(100.0 * u_bias0_ok / n_trials, 1),
    }
    print(f"  PART B VERBATIM PIN CONTROL: {res}", flush=True)
    return res


def main():
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen2.5-3B-Instruct"

    # 1. Run Part C first on untouched base model
    part_c = run_part_c_low_lr_topk4(model_id)

    # 2. Load fresh model for Parts A & B (RPER 2D + 2-Bit sweeps)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_paper3_rper(model, window_size=512, block_size=32, k1=12, k2=4, beta_sup=4.0)

    # Part A: Gate 3B Beta Sweep
    print("\n=== [Part A] Gate 3B 2-Bit Joint-Softmax Beta Sweep ===", flush=True)
    beta_sweep = {}
    for beta in [1.0, 2.0, 3.0, 4.0, 6.0]:
        for w in wrappers:
            w.beta_sup = beta
        print(f"\n--- Testing beta_sup = {beta} ---", flush=True)
        beta_sweep[str(beta)] = run_gate3b_2bit_belief_revision(model, wrappers, tok, n_trials=6, seed=123)

    # Part B: Verbatim PIN Control (with default beta=4.0)
    for w in wrappers:
        w.beta_sup = 4.0
    part_b = run_part_b_verbatim_pin_control(model, wrappers, tok, n_trials=10, seed=777)

    out = {
        "model": model_id,
        "part_c_topk4_low_lr_3e4": part_c,
        "part_a_gate3b_beta_sweep": beta_sweep,
        "part_b_gate3a_verbatim_pin_control": part_b,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_p = SCRIPT_DIR / "results_paper3_v02_final_sweeps.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== ALL PAPER 3 v0.2 FINAL SWEEPS DONE in {out['total_elapsed_s']}s ===\n{json.dumps(out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
