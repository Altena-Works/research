"""
Priority-S Experiments for Paper 1 v0.2 (Astra-Designed from Peer Review Sec 8.3 & Sec 4.2):
  Exp 7 — Revocation Distributional Shift D_TV(Q_A^N, Q_B^N):
    Verifies exact finite-N revocation TV identity:
      D_TV(Q_A^N, Q_B^N) = [1 - (1 - P_0(B))^N] * (1 - P_0(A)/P_0(B))
    across 6 nested pairs A ⊂ B (High-impact, Medium-impact, Redundant) and N ∈ {1, 4, 16},
    contrasting Cond A (Fixed History) vs Cond B (Retained 3-turn Dialogue History under A).
  Exp 8 — Difficulty-Matched Interaction Excess Δ_m = -log Z_m - Σ(-log Z_i):
    Calibrates single-constraint thresholds on a held-out calibration pool so EVERY single
    predicate has matched marginal acceptance Z_i ∈ [0.70, 0.85], eliminating the difficulty
    confound, then measures Δ_m across Independent, Positively Correlated, and Negatively
    Correlated (Tense) sets (m ∈ {2, 4, 8}) with prompt-level hierarchical bootstrap 95% CIs.
Strictly uses GPU passed via CUDA_VISIBLE_DEVICES (RTX 4080 ONLY).
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPTS_20 = [
    "Explain why bridges use expansion joints in plain terms.",
    "Summarize the trade-offs between SQL and NoSQL databases.",
    "Describe how a heat pump warms a house in winter.",
    "Compare electric trains and diesel locomotives for freight.",
    "Explain why ocean tides follow a roughly 12-hour cycle.",
    "Summarize how public-key cryptography secures web traffic.",
    "Describe the main differences between RAM and SSD storage.",
    "Explain why airplanes cruise at high altitudes.",
    "Compare solar photovoltaic panels and wind turbines for grid power.",
    "Describe how vaccines train the adaptive immune system.",
    "Explain why steel beams often have an I-shaped cross section.",
    "Summarize how DNS translates domain names into IP addresses.",
    "Describe the role of catalysts in industrial chemistry.",
    "Compare lithium-ion batteries and pumped-hydro energy storage.",
    "Explain why optical fibers transmit data faster than copper cables.",
    "Summarize how version control branching helps software teams.",
    "Describe how satellites maintain geostationary orbits.",
    "Explain why composting reduces methane emissions compared to landfills.",
    "Compare compiled languages and interpreted languages for systems work.",
    "Describe how noise-canceling headphones reduce ambient sound.",
]


def gen_pool(model, tok, prompts, n_per_prompt: int, batch_size: int, max_new: int, temp: float, seed: int):
    pool = []
    for p_idx, p in enumerate(prompts):
        msgs = [{"role": "user", "content": p}]
        try:
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt_str, return_tensors="pt").to(model.device)
        inp_len = enc["input_ids"].shape[1]
        outs, done = [], 0
        while done < n_per_prompt:
            cb = min(batch_size, n_per_prompt - done)
            torch.manual_seed(seed + p_idx * 10000 + done)
            torch.cuda.manual_seed_all(seed + p_idx * 10000 + done)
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
        pool.append(outs)
        if (p_idx + 1) % 5 == 0:
            print(f"  Generated pool {p_idx+1}/{len(prompts)} prompts ({n_per_prompt} each)...", flush=True)
    return pool


def n_words(t: str) -> int:
    return len(re.findall(r"\b\w+\b", t))


def n_sents(t: str) -> int:
    return len([s for s in re.split(r"[.!?]+", t.strip()) if s.strip()])


def has_bullets(t: str) -> bool:
    return bool(re.search(r"(^|\n)\s*([-*]|\d+\.)\s", t))


def has_bold(t: str) -> bool:
    return "**" in t


def has_digits(t: str) -> bool:
    return bool(re.search(r"\d", t))


def has_colon(t: str) -> bool:
    return ":" in t


def has_paren(t: str) -> bool:
    return "(" in t or ")" in t


def has_comma_ge3(t: str) -> bool:
    return t.count(",") >= 3


def avg_word_len(t: str) -> float:
    ws = re.findall(r"[A-Za-z]+", t)
    return float(np.mean([len(w) for w in ws])) if ws else 0.0


def run_exp7_revocation_tv(model, tok, pool_est, pool_eval, seed: int):
    print("\n=== Exp 7: Revocation Distributional Shift D_TV(Q_A^N, Q_B^N) ===", flush=True)
    # 6 nested pairs A ⊂ B (pred_A(t) implies pred_B(t) by construction: A = B and extra)
    # Calibrated across High-impact, Medium-impact, and Redundant regimes
    all_est = [t for row in pool_est for t in row]
    w_q25 = int(np.percentile([n_words(t) for t in all_est], 25))
    w_q50 = int(np.percentile([n_words(t) for t in all_est], 50))
    w_q75 = int(np.percentile([n_words(t) for t in all_est], 75))
    w_q90 = int(np.percentile([n_words(t) for t in all_est], 90))

    pairs = [
        ("high_len_q25_to_q90", "high", lambda t: n_words(t) <= w_q25, lambda t: n_words(t) <= w_q90),
        ("high_nobold_nobullet_to_all", "high", lambda t: (not has_bold(t)) and (not has_bullets(t)) and n_words(t) <= w_q50, lambda t: n_words(t) <= w_q90),
        ("med_len_q50_to_q90", "medium", lambda t: n_words(t) <= w_q50, lambda t: n_words(t) <= w_q90),
        ("med_nobullet_to_nobold_or_all", "medium", lambda t: (not has_bullets(t)) and n_words(t) <= w_q75, lambda t: n_words(t) <= w_q75),
        ("red_q75_to_q90", "redundant", lambda t: n_words(t) <= w_q75, lambda t: n_words(t) <= w_q90),
        ("red_noexcl_to_all", "redundant", lambda t: ("!" not in t) and n_words(t) <= w_q90, lambda t: n_words(t) <= w_q90),
    ]

    rng = np.random.default_rng(seed)
    condA_rows = []
    theo_all, emp_all = [], []

    for pname, regime, pA, pB in pairs:
        for N in [1, 4, 16]:
            per_prompt_theo, per_prompt_emp = [], []
            for p_idx in range(len(pool_est)):
                est_row = pool_est[p_idx]
                eval_row = pool_eval[p_idx]
                zA = float(np.mean([pA(t) for t in est_row]))
                zB = float(np.mean([pB(t) for t in est_row]))
                if zB <= 1e-9:
                    continue
                theo_tv = (1.0 - (1.0 - zB) ** N) * (1.0 - zA / zB)

                # Empirical finite-N first-hit distribution on partition {A, B\A, abstain}
                # Draw 256 independent N-tuples from eval_row with replacement
                inA = np.array([pA(t) for t in eval_row], dtype=bool)
                inB = np.array([pB(t) for t in eval_row], dtype=bool)
                M_trials = 256
                idxA = rng.integers(0, len(eval_row), size=(M_trials, N))
                idxB = rng.integers(0, len(eval_row), size=(M_trials, N))

                # Q_A^N over {A, B\A, abstain}
                hitsA = inA[idxA]
                anyA = hitsA.any(axis=1)
                qA = np.array([np.mean(anyA), 0.0, np.mean(~anyA)])

                # Q_B^N over {A, B\A, abstain}
                hitsB = inB[idxB]
                anyB = hitsB.any(axis=1)
                firstB_pos = hitsB.argmax(axis=1)
                firstB_idx = idxB[np.arange(M_trials), firstB_pos]
                qB_A = float(np.mean(anyB & inA[firstB_idx]))
                qB_BmA = float(np.mean(anyB & (~inA[firstB_idx])))
                qB_bot = float(np.mean(~anyB))
                qB = np.array([qB_A, qB_BmA, qB_bot])

                emp_tv = 0.5 * float(np.abs(qA - qB).sum())
                per_prompt_theo.append(theo_tv)
                per_prompt_emp.append(emp_tv)

            m_theo = float(np.mean(per_prompt_theo))
            m_emp = float(np.mean(per_prompt_emp))
            mae = float(np.mean(np.abs(np.array(per_prompt_emp) - np.array(per_prompt_theo))))
            theo_all.append(m_theo)
            emp_all.append(m_emp)
            row = {
                "pair": pname, "regime": regime, "N": N,
                "theo_TV": round(m_theo, 4), "emp_TV": round(m_emp, 4), "MAE": round(mae, 4),
            }
            condA_rows.append(row)
            print(f"  [CondA] {pname:28s} N={N:2d} | Theo TV={m_theo:.4f} | Emp TV={m_emp:.4f} | MAE={mae:.4f}", flush=True)

    # R^2 across all 18 (pair x N) cells
    t_arr, e_arr = np.array(theo_all), np.array(emp_all)
    ss_res = float(np.sum((e_arr - t_arr) ** 2))
    ss_tot = float(np.sum((e_arr - np.mean(e_arr)) ** 2))
    r2 = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 0 else 1.0
    overall_mae = round(float(np.mean(np.abs(e_arr - t_arr))), 4)

    # Cond B (Retained 3-turn Dialogue History under A, then revoke to B):
    # Measure excess length/style retention vs Cond A (fresh history) on 10 prompts
    print("  Running Cond B (Retained 3-turn ultra-brief history under A, then revoke to B)...", flush=True)
    condB_inA_rates, condA_inA_rates = [], []
    for p_idx, p in enumerate(PROMPTS_20[:10]):
        # Cond B: 3 prior turns where assistant gave ultra-brief (<= 15 words) answers under A
        hist_msgs = [
            {"role": "user", "content": "What is gravity?"},
            {"role": "assistant", "content": "Gravity pulls objects with mass toward each other."},
            {"role": "user", "content": "What is photosynthesis?"},
            {"role": "assistant", "content": "Plants convert sunlight, water, and carbon dioxide into glucose."},
            {"role": "user", "content": "What is an algorithm?"},
            {"role": "assistant", "content": "An algorithm is a finite sequence of steps solving a problem."},
            {"role": "user", "content": p},
        ]
        try:
            ps = tok.apply_chat_template(hist_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ps = tok.apply_chat_template(hist_msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(ps, return_tensors="pt").to(model.device)
        inp_len = enc["input_ids"].shape[1]
        torch.manual_seed(seed + 77700 + p_idx)
        ids = enc["input_ids"].repeat(16, 1).contiguous()
        mask = enc["attention_mask"].repeat(16, 1).contiguous()
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=96, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=tok.eos_token_id)
        outs_b = [tok.decode(g[i, inp_len:], skip_special_tokens=True) for i in range(16)]
        del g, ids, mask
        torch.cuda.empty_cache()

        condB_inA_rates.append(float(np.mean([n_words(t) <= w_q25 for t in outs_b])))
        condA_inA_rates.append(float(np.mean([n_words(t) <= w_q25 for t in pool_eval[p_idx]])))

    condB_summary = {
        "n_prompts": 10,
        "w_q25_threshold": w_q25,
        "condA_revoked_P_in_A": round(float(np.mean(condA_inA_rates)), 4),
        "condB_retained_history_P_in_A": round(float(np.mean(condB_inA_rates)), 4),
        "excess_retention_TV_drift": round(float(np.mean(condB_inA_rates) - np.mean(condA_inA_rates)), 4),
    }
    print(f"  Cond B Retained-History Drift: {condB_summary}", flush=True)
    return {
        "w_quantiles": {"q25": w_q25, "q50": w_q50, "q75": w_q75, "q90": w_q90},
        "condA_R2": r2,
        "condA_overall_MAE": overall_mae,
        "condA_cells": condA_rows,
        "condB_retained_history": condB_summary,
    }


def run_exp8_interaction_excess(pool_cal, pool_test, seed: int):
    print("\n=== Exp 8: Difficulty-Matched Interaction Excess Δ_m (Z_i ∈ [0.70, 0.85]) ===", flush=True)
    all_cal = [t for row in pool_cal for t in row]

    # Calibrate continuous/lexical predicates on held-out calibration pool so EACH has Z_i ≈ 0.78!
    def cal_upper(fn, target=0.78):
        vals = [fn(t) for t in all_cal]
        thr = float(np.percentile(vals, target * 100))
        return lambda t, f=fn, th=thr: f(t) <= th

    def cal_lower(fn, target=0.78):
        vals = [fn(t) for t in all_cal]
        thr = float(np.percentile(vals, (1.0 - target) * 100))
        return lambda t, f=fn, th=thr: f(t) >= th

    # Candidate atomic predicates calibrated to Z_i ≈ 0.78 on pool_cal:
    p_len_le = cal_upper(n_words, 0.78)            # shortish
    p_len_ge = cal_lower(n_words, 0.78)            # longish (negatively correlated with p_len_le!)
    p_chars_le = cal_upper(len, 0.78)              # positively correlated with p_len_le
    p_sents_le = cal_upper(n_sents, 0.78)          # positively correlated with p_len_le
    p_sents_ge = cal_lower(n_sents, 0.78)          # negatively correlated with p_len_le
    p_awl_le = cal_upper(avg_word_len, 0.78)       # orthogonal-ish to length
    p_awl_ge = cal_lower(avg_word_len, 0.78)       # negatively correlated with p_awl_le
    p_commas_le = cal_upper(lambda t: t.count(","), 0.78)
    p_commas_ge = cal_lower(lambda t: t.count(","), 0.78)
    p_spaces_le = cal_upper(lambda t: t.count(" "), 0.78)
    p_e_frac_le = cal_upper(lambda t: t.lower().count("e") / max(1, len(t)), 0.78)
    p_a_frac_le = cal_upper(lambda t: t.lower().count("a") / max(1, len(t)), 0.78)
    p_i_frac_le = cal_upper(lambda t: t.lower().count("i") / max(1, len(t)), 0.78)
    p_o_frac_le = cal_upper(lambda t: t.lower().count("o") / max(1, len(t)), 0.78)
    p_t_frac_le = cal_upper(lambda t: t.lower().count("t") / max(1, len(t)), 0.78)
    p_s_frac_le = cal_upper(lambda t: t.lower().count("s") / max(1, len(t)), 0.78)
    p_r_frac_le = cal_upper(lambda t: t.lower().count("r") / max(1, len(t)), 0.78)
    p_n_frac_le = cal_upper(lambda t: t.lower().count("n") / max(1, len(t)), 0.78)

    regimes = {
        "near_independent": [p_len_le, p_awl_le, p_e_frac_le, p_o_frac_le, p_a_frac_le, p_i_frac_le, p_t_frac_le, p_s_frac_le],
        "positively_correlated": [p_len_le, p_chars_le, p_spaces_le, p_sents_le, p_commas_le, cal_upper(lambda t: len(t.split()), 0.78), cal_upper(lambda t: sum(c.isalpha() for c in t), 0.78), cal_upper(lambda t: len(set(t.lower().split())), 0.78)],
        "negatively_correlated": [p_len_le, p_len_ge, p_awl_le, p_awl_ge, p_sents_le, p_sents_ge, p_commas_le, p_commas_ge],
    }

    rng = np.random.default_rng(seed)
    all_test = [t for row in pool_test for t in row]
    n_total = len(all_test)
    results = {}

    for rname, preds in regimes.items():
        # Verify matched single-constraint Z_i on test pool
        z_singles = [round(float(np.mean([p(t) for t in all_test])), 4) for p in preds]
        r_res = {"single_Z_test": z_singles, "single_Z_mean": round(float(np.mean(z_singles)), 4), "by_m": {}}

        for m in [2, 4, 8]:
            sub_p = preds[:m]
            # Prompt-level hierarchical bootstrap (500 resamples over prompts)
            n_prompts = len(pool_test)
            per_p_joint = np.array([[all(p(t) for p in sub_p) for t in row] for row in pool_test], dtype=bool)
            per_p_singles = [np.array([[p(t) for t in row] for row in pool_test], dtype=bool) for p in sub_p]

            k_joint = int(per_p_joint.sum())
            z_m = k_joint / n_total
            z_ind = float(np.prod([float(ps.mean()) for ps in per_p_singles]))
            i_ind = sum(-math.log(max(float(ps.mean()), 1e-12)) for ps in per_p_singles)

            if k_joint == 0:
                z_upper_95 = 1.0 - (0.05 ** (1.0 / n_total))
                i_lower_95 = -math.log(z_upper_95)
                delta_info = {
                    "k_joint": 0, "n_total": n_total,
                    "Z_m": 0.0, "Z_m_95_upper": round(z_upper_95, 5),
                    "Z_ind": round(z_ind, 4),
                    "I_m_95_lower_nat": round(i_lower_95, 3),
                    "I_ind_nat": round(i_ind, 3),
                    "Delta_m_95_lower_nat": round(i_lower_95 - i_ind, 3),
                }
            else:
                i_m = -math.log(z_m)
                delta_m = i_m - i_ind
                # Prompt-level bootstrap CI for Delta_m
                boot_deltas = []
                for _ in range(500):
                    b_idx = rng.integers(0, n_prompts, size=n_prompts)
                    bz = float(per_p_joint[b_idx].mean())
                    if bz <= 0:
                        continue
                    bi_ind = sum(-math.log(max(float(ps[b_idx].mean()), 1e-12)) for ps in per_p_singles)
                    boot_deltas.append(-math.log(bz) - bi_ind)
                ci95 = [round(float(np.percentile(boot_deltas, 2.5)), 3), round(float(np.percentile(boot_deltas, 97.5)), 3)] if boot_deltas else [None, None]
                delta_info = {
                    "k_joint": k_joint, "n_total": n_total,
                    "Z_m": round(z_m, 4), "Z_ind": round(z_ind, 4),
                    "I_m_nat": round(i_m, 3), "I_ind_nat": round(i_ind, 3),
                    "Delta_m_nat": round(delta_m, 3), "Delta_m_ci95": ci95,
                }
            r_res["by_m"][str(m)] = delta_info
            print(f"  [{rname:21s} m={m}] Z_single_mean={r_res['single_Z_mean']:.3f} | {delta_info}", flush=True)
        results[rname] = r_res
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n-est", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    print(f"Generating Estimation/Calibration pool ({len(PROMPTS_20)} prompts x {args.n_est})...", flush=True)
    pool_est = gen_pool(model, tok, PROMPTS_20, args.n_est, args.batch_size, 96, 0.8, args.seed)
    print(f"Generating Fresh Independent Evaluation pool ({len(PROMPTS_20)} prompts x {args.n_eval})...", flush=True)
    pool_eval = gen_pool(model, tok, PROMPTS_20, args.n_eval, args.batch_size, 96, 0.8, args.seed + 500000)

    r7 = run_exp7_revocation_tv(model, tok, pool_est, pool_eval, args.seed)
    r8 = run_exp8_interaction_excess(pool_est, pool_eval, args.seed)

    out_data = {
        "experiment": "Exp7_RevocationTV_Exp8_DifficultyMatchedDeltaM",
        "model": args.model,
        "n_prompts": len(PROMPTS_20),
        "n_est_per_prompt": args.n_est,
        "n_eval_per_prompt": args.n_eval,
        "elapsed_s": round(time.time() - t0, 1),
        "exp7_revocation_tv": r7,
        "exp8_interaction_excess": r8,
    }
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} in {out_data['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
