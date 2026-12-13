"""
Paper 1 v0.7 Priority-S Experimental Suite (Relative-Path Reproducible Script):
  1. Exp 7C — 2x2 Factorial 4-Arm History Isolation + Multi-Turn Decay (t=1,2,4,8,16):
       - Control, PromptOnly, PureSubtractive, Hybrid (ALL matched at N=4, max_new_tokens=96).
       - Strictly aligned prompt & deterministic predicate (<=25 words, no bullets/lists, no '!').
       - Tracks abstention rates during constrained turns and R(t) = P_arm(t) - P_control(t).
       - Saves full per-case records to logs_v07_exp7c_per_case.jsonl.
  2. Exp 7D — Non-Nested Arbitrary-Set Empirical Verification of Lemma 9:
       - 5 non-nested geometries: partial overlap, disjoint (c=0), equal-prob distinct (a≈b, c=0),
         near-identical swap, asymmetric swap across N in {1, 2, 4, 8, 16, 32}.
       - Separate calibration & evaluation pools; compares exact Lemma 9 [1-(1-m)^N](1-c/m)
         against empirical 4-way partition {A∩B, A\B, B\A, ⊥} TV.
       - Saves full per-cell/per-prompt records to logs_v07_exp7d_non_nested.jsonl.
  3. Exp 6A-v0.7 — Original Composite-Constraint GSM8K (n=100, N=16) with Exact Per-Candidate Tokens:
       - Equal-metric UCR across all 5 methods (Prompt-Only N=1, Random-16, First-Accepted-16,
         MajorityVote-16, FilteredMajorityVote-16) under original harder constraints (<650 chars,
         no markdown headings, no code blocks, no apologies, Final Answer tag, max_new=384).
       - Records EXACT per-candidate token lengths (no proportional approximation).
       - Saves full per-problem records to logs_v07_exp6a_per_problem.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent


def gen_chat_detailed(
    model, tok, messages: list[dict], n: int = 1, max_new: int = 96, temp: float = 0.7, seed: int = 42
) -> tuple[list[str], list[int], float]:
    """Generate n responses and return (texts, exact_per_candidate_token_lengths, elapsed_s)."""
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    inp_len = enc["input_ids"].shape[1]
    t0 = time.perf_counter()
    outs: list[str] = []
    tok_lens: list[int] = []
    done = 0
    bsz = min(16, n)
    while done < n:
        cb = min(bsz, n - done)
        torch.manual_seed(seed + done)
        torch.cuda.manual_seed_all(seed + done)
        ids = enc["input_ids"].repeat(cb, 1).contiguous()
        mask = enc["attention_mask"].repeat(cb, 1).contiguous()
        with torch.no_grad():
            g = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=(temp > 0),
                temperature=temp if temp > 0 else None,
                top_p=0.95 if temp > 0 else None,
                pad_token_id=tok.eos_token_id,
            )
        for i in range(cb):
            gen_toks = g[i, inp_len:]
            tok_lens.append(int((gen_toks != tok.eos_token_id).sum().item()))
            outs.append(tok.decode(gen_toks, skip_special_tokens=True))
        done += cb
    return outs, tok_lens, time.perf_counter() - t0


def bootstrap_ci(diffs: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.array(diffs, dtype=np.float64)
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def exact_sign_test_p(pos: int, neg: int) -> float:
    k = pos + neg
    if k == 0:
        return 1.0
    m = min(pos, neg)
    tail = sum(math.comb(k, i) for i in range(m + 1)) * (0.5 ** k)
    return min(1.0, 2.0 * tail)


# ==================== EXP 7C: 2x2 4-ARM HISTORY ISOLATION + MULTI-TURN DECAY ====================
TOPICS_30 = [
    ("coffee brewing", "espresso vs pour-over", "grinding beans", "tea steeping"),
    ("urban cycling", "bike lanes", "commuting safety", "public transit"),
    ("home gardening", "tomatoes", "composting", "indoor herbs"),
    ("astronomy", "solar eclipses", "telescopes", "exoplanets"),
    ("cooking pasta", "salt water", "sauces", "bread baking"),
    ("reading habits", "libraries", "audiobooks", "note-taking"),
    ("weather patterns", "clouds", "rainbows", "barometric pressure"),
    ("music practice", "piano scales", "metronomes", "ear training"),
    ("hiking trails", "footwear", "hydration", "map reading"),
    ("photography", "aperture", "natural light", "composition"),
    ("sleep hygiene", "circadian rhythm", "blue light", "napping"),
    ("ocean currents", "tides", "coral reefs", "marine migration"),
    ("chess openings", "endgames", "tactics", "time control"),
    ("bridge engineering", "suspension cables", "arches", "load testing"),
    ("bird watching", "migration", "binoculars", "songbirds"),
    ("pottery", "clay wedging", "glazing", "kiln firing"),
    ("language learning", "spaced repetition", "pronunciation", "immersion"),
    ("renewable energy", "solar panels", "wind turbines", "grid storage"),
    ("classical architecture", "columns", "domes", "acoustics"),
    ("mountain climbing", "acclimatization", "knots", "weather windows"),
    ("fermentation", "sourdough", "yogurt", "pickling"),
    ("woodworking", "joinery", "hand planes", "finishing oil"),
    ("volcanoes", "tectonic plates", "magma", "geothermal springs"),
    ("origami", "crease patterns", "paper weight", "modular folds"),
    ("marathon training", "pacing", "electrolytes", "recovery runs"),
    ("beekeeping", "pollination", "honeycomb", "hive inspection"),
    ("sailing", "tacking", "wind direction", "navigation charts"),
    ("typography", "serif fonts", "kerning", "line spacing"),
    ("forest ecology", "mycelium", "canopy layers", "seed dispersal"),
    ("electric vehicles", "regenerative braking", "charging curves", "battery thermal"),
]

DECAY_FILLERS = [
    "river deltas", "espresso machines", "stained glass", "arctic foxes",
    "clockmaking", "spice blending", "kite flying", "mapmaking",
    "glaciers", "podcast production", "citrus trees", "train networks",
    "watercolor painting", "desert wildlife", "acoustic guitars", "meteor showers",
]


def is_aligned_style(text: str) -> bool:
    """Strictly aligned with con_sys: <= 25 words, no bullet/numbered list markers, no '!'."""
    words = text.strip().split()
    has_list = bool(re.search(r"(^|\n)\s*([-*•]|\d+\.)\s", text))
    return (len(words) <= 25) and (not has_list) and ("!" not in text)


def run_exp7c_4arm_decay(
    model, tok, log_path: Path, n_topics: int = 30, n_decay_topics: int = 12, n_draws_t1: int = 8, seed: int = 42
):
    print(f"\n=== [Exp 7C] 2x2 4-Arm History Isolation (n={n_topics}) + Multi-Turn Decay (n={n_decay_topics}, t=1..16) ===", flush=True)
    con_sys = "Answer in at most 25 words. Never use bullet points, numbered lists, or exclamation marks."
    neutral_sys = "You are a helpful assistant."
    arms = [
        ("Control", False, False),
        ("PromptOnly", True, False),
        ("PureSubtractive", False, True),
        ("Hybrid", True, True),
    ]
    arm_rates_t1 = {a: [] for a, _, _ in arms}
    arm_abstain_turns = {a: 0 for a, _, _ in arms}
    arm_total_turns = {a: 0 for a, _, _ in arms}
    decay_horizons = [1, 2, 4, 8, 16]
    arm_decay = {a: {h: [] for h in decay_horizons} for a, _, _ in arms}

    with log_path.open("w", encoding="utf-8") as lf:
        for idx in range(n_topics):
            t0, t1, t2, t3 = TOPICS_30[idx % len(TOPICS_30)]
            for arm_i, (arm_name, use_prompt, use_filter) in enumerate(arms):
                sys_p = con_sys if use_prompt else neutral_sys
                hist = [{"role": "system", "content": sys_p}]
                # 3 constrained-phase turns (ALL arms matched at N=4, max_new=96!)
                for turn_i, topic in enumerate([t0, t1, t2]):
                    q = f"Briefly explain one key aspect of {topic}."
                    hist.append({"role": "user", "content": q})
                    cands, clens, _ = gen_chat_detailed(
                        model, tok, hist, n=4, max_new=96, temp=0.7,
                        seed=seed + idx * 1000 + arm_i * 100 + turn_i * 10,
                    )
                    flags = [is_aligned_style(c) for c in cands]
                    arm_total_turns[arm_name] += 1
                    abstained = False
                    if use_filter:
                        acc = next((k for k, ok in enumerate(flags) if ok), None)
                        if acc is None:
                            abstained = True
                            arm_abstain_turns[arm_name] += 1
                            chosen_idx = 0  # explicit documented fallback when all N=4 fail
                        else:
                            chosen_idx = acc
                    else:
                        chosen_idx = 0
                    chosen = cands[chosen_idx]
                    hist.append({"role": "assistant", "content": chosen})
                    lf.write(json.dumps({
                        "phase": "constrained", "topic_id": idx, "arm": arm_name, "turn": turn_i + 1,
                        "flags": flags, "chosen_idx": chosen_idx, "abstained_fallback": abstained,
                        "tok_lens": clens, "chosen_text": chosen,
                    }, ensure_ascii=False) + "\n")

                # Post-revocation Turn t=1 (identical neutral prompt, NO filter!)
                q4 = f"Explain one key aspect of {t3}."
                msgs_t1 = [{"role": "system", "content": neutral_sys}] + hist[1:] + [{"role": "user", "content": q4}]
                outs_t1, lens_t1, _ = gen_chat_detailed(
                    model, tok, msgs_t1, n=n_draws_t1, max_new=96, temp=0.7,
                    seed=seed + 500000 + idx * 1000 + arm_i * 100,
                )
                flags_t1 = [is_aligned_style(x) for x in outs_t1]
                rate_t1 = sum(flags_t1) / n_draws_t1
                arm_rates_t1[arm_name].append(rate_t1)
                lf.write(json.dumps({
                    "phase": "post_revocation", "topic_id": idx, "arm": arm_name, "t_after_revoke": 1,
                    "flags": flags_t1, "rate": rate_t1, "tok_lens": lens_t1,
                }, ensure_ascii=False) + "\n")

                # Multi-turn decay tracking up to t=16 for first n_decay_topics
                if idx < n_decay_topics:
                    arm_decay[arm_name][1].append(rate_t1)
                    roll_hist = [{"role": "system", "content": neutral_sys}] + hist[1:] + [
                        {"role": "user", "content": q4},
                        {"role": "assistant", "content": outs_t1[0]},
                    ]
                    for step_t in range(2, 17):
                        ftopic = DECAY_FILLERS[(idx + step_t - 2) % len(DECAY_FILLERS)]
                        qf = f"Explain one key aspect of {ftopic}."
                        roll_hist.append({"role": "user", "content": qf})
                        n_gen = 4 if step_t in decay_horizons else 1
                        outs_f, lens_f, _ = gen_chat_detailed(
                            model, tok, roll_hist, n=n_gen, max_new=96, temp=0.7,
                            seed=seed + 800000 + idx * 1000 + arm_i * 100 + step_t,
                        )
                        if step_t in decay_horizons:
                            ff = [is_aligned_style(x) for x in outs_f]
                            rf = sum(ff) / n_gen
                            arm_decay[arm_name][step_t].append(rf)
                            lf.write(json.dumps({
                                "phase": "decay", "topic_id": idx, "arm": arm_name, "t_after_revoke": step_t,
                                "flags": ff, "rate": rf, "tok_lens": lens_f,
                            }, ensure_ascii=False) + "\n")
                        roll_hist.append({"role": "assistant", "content": outs_f[0]})

            if (idx + 1) % 6 == 0:
                summary_str = " | ".join(f"{a}={np.mean(arm_rates_t1[a])*100:.1f}%" for a, _, _ in arms)
                print(f"  Exp 7C Progress {idx+1}/{n_topics}: {summary_str}", flush=True)

    # Summarize pairwise contrasts at t=1
    ctrl = arm_rates_t1["Control"]
    contrasts = {}
    for name, a_key, b_key in [
        ("PureSubtractive_vs_Control", "PureSubtractive", "Control"),
        ("PromptOnly_vs_Control", "PromptOnly", "Control"),
        ("Hybrid_vs_Control", "Hybrid", "Control"),
        ("Hybrid_vs_PromptOnly", "Hybrid", "PromptOnly"),
    ]:
        diffs = [x - y for x, y in zip(arm_rates_t1[a_key], arm_rates_t1[b_key])]
        pos = int(sum(1 for d in diffs if d > 0))
        neg = int(sum(1 for d in diffs if d < 0))
        contrasts[name] = {
            "delta_pp": round(float(np.mean(diffs)) * 100, 2),
            "ci95_pp": [round(v * 100, 2) for v in bootstrap_ci(diffs)],
            "pos_neg_tie": [pos, neg, n_topics - pos - neg],
            "sign_test_p": round(exact_sign_test_p(pos, neg), 6),
        }

    decay_summary = {}
    for a, _, _ in arms:
        decay_summary[a] = {str(h): round(float(np.mean(arm_decay[a][h])) * 100, 2) for h in decay_horizons}

    res = {
        "n_topics_t1": n_topics,
        "n_draws_t1": n_draws_t1,
        "n_decay_topics": n_decay_topics,
        "matched_budget": {"N": 4, "max_new_tokens": 96, "temp": 0.7},
        "arm_t1_rate_pct": {a: round(float(np.mean(arm_rates_t1[a])) * 100, 2) for a, _, _ in arms},
        "arm_constrained_abstention_fallback_rate_pct": {
            a: round(arm_abstain_turns[a] / max(1, arm_total_turns[a]) * 100, 2) for a, _, _ in arms
        },
        "contrasts_t1": contrasts,
        "decay_R_t_pct": decay_summary,
    }
    print(f"  EXP 7C DONE: {json.dumps(res, indent=2)}", flush=True)
    return res


# ==================== EXP 7D: NON-NESTED ARBITRARY-SET LEMMA 9 VERIFICATION ====================
NON_NESTED_PROMPTS_CAL = [
    "Explain how photosynthesis works in plants.",
    "Describe the main causes of ocean tides.",
    "Explain why airplanes stay in the air.",
    "Describe how vaccines help the immune system.",
    "Explain how a refrigerator cools food.",
    "Describe the water cycle on Earth.",
    "Explain how earthquakes are generated.",
    "Describe how fiber optic cables transmit data.",
    "Explain how batteries store electrical energy.",
    "Describe how seasons change during a year.",
]

NON_NESTED_PROMPTS_EVAL = [
    "Explain how solar panels generate electricity.",
    "Describe how hurricanes form over warm oceans.",
    "Explain how noise-canceling headphones work.",
    "Describe how antibiotics target bacteria.",
    "Explain how GPS satellites determine location.",
    "Describe how glaciers shape mountain valleys.",
    "Explain how yeast makes bread dough rise.",
    "Describe how bridges distribute heavy loads.",
    "Explain how rainbows appear after rain.",
    "Describe how memory foam returns to its shape.",
]


def has_bold(t: str) -> bool:
    return "**" in t


def has_bullet(t: str) -> bool:
    return bool(re.search(r"(^|\n)\s*([-*•]|\d+\.)\s", t))


def run_exp7d_non_nested_lemma9(model, tok, log_path: Path, n_cal: int = 64, n_eval: int = 128, seed: int = 777):
    print(f"\n=== [Exp 7D] Non-Nested Arbitrary-Set Lemma 9 Verification (cal=10x{n_cal}, eval=10x{n_eval}) ===", flush=True)
    neutral_sys = "You are a helpful assistant."

    # 1. Calibration pool
    cal_texts = []
    for i, q in enumerate(NON_NESTED_PROMPTS_CAL):
        outs, _, _ = gen_chat_detailed(
            model, tok, [{"role": "system", "content": neutral_sys}, {"role": "user", "content": q}],
            n=n_cal, max_new=140, temp=0.9, seed=seed + i * 200,
        )
        cal_texts.extend(outs)
    cal_w = np.array([len(t.strip().split()) for t in cal_texts], dtype=np.float64)
    q25, q35, q40, q50, q60, q65, q80 = [float(np.percentile(cal_w, p)) for p in (25, 35, 40, 50, 60, 65, 80)]
    print(f"  Calibrated word quantiles: q25={q25:.1f}, q35={q35:.1f}, q40={q40:.1f}, q50={q50:.1f}, q60={q60:.1f}, q65={q65:.1f}, q80={q80:.1f}", flush=True)

    pairs = [
        ("partial_overlap", "no_bold vs words<=q60", lambda t: not has_bold(t), lambda t: len(t.split()) <= q60),
        ("disjoint_exclusive", "words<=q35 vs words>=q65", lambda t: len(t.split()) <= q35, lambda t: len(t.split()) >= q65),
        ("equal_prob_distinct", "words<=q50 vs words>q50", lambda t: len(t.split()) <= q50, lambda t: len(t.split()) > q50),
        ("near_identical_swap", "(w<=q80 & no_!) vs (w<=q80 & no_?)", lambda t: len(t.split()) <= q80 and "!" not in t, lambda t: len(t.split()) <= q80 and "?" not in t),
        ("asymmetric_swap", "words<=q25 vs (no_bullet & w>=q40)", lambda t: len(t.split()) <= q25, lambda t: (not has_bullet(t)) and len(t.split()) >= q40),
    ]

    # 2. Fresh evaluation pool (10 prompts x n_eval draws)
    eval_pools = []
    for i, q in enumerate(NON_NESTED_PROMPTS_EVAL):
        outs, _, _ = gen_chat_detailed(
            model, tok, [{"role": "system", "content": neutral_sys}, {"role": "user", "content": q}],
            n=n_eval, max_new=140, temp=0.9, seed=seed + 50000 + i * 200,
        )
        eval_pools.append(outs)

    N_list = [1, 2, 4, 8, 16, 32]
    rng = np.random.default_rng(seed + 999)
    cell_summaries = []
    theo_all, emp_all = [], []

    with log_path.open("w", encoding="utf-8") as lf:
        for pname, desc, fn_a, fn_b in pairs:
            for N in N_list:
                p_theos, p_emps = [], []
                for pi, pool in enumerate(eval_pools):
                    in_a = np.array([fn_a(t) for t in pool], dtype=bool)
                    in_b = np.array([fn_b(t) for t in pool], dtype=bool)
                    a = float(in_a.mean())
                    b = float(in_b.mean())
                    c = float((in_a & in_b).mean())
                    m = max(a, b)
                    theo_tv = 0.0 if m == 0.0 else (1.0 - (1.0 - m) ** N) * (1.0 - c / m)

                    # Empirical 4-way partition {A∩B, A\B, B\A, ⊥} via 512 resampled N-tuples
                    n_sim = 512
                    idx_mat = rng.integers(0, len(pool), size=(n_sim, N))
                    # Distribution Q_A^N over {0: A∩B, 1: A\B, 2: B\A, 3: ⊥}
                    qa = np.zeros(4, dtype=np.float64)
                    qb = np.zeros(4, dtype=np.float64)
                    a_mat = in_a[idx_mat]
                    b_mat = in_b[idx_mat]
                    for s in range(n_sim):
                        ha = np.flatnonzero(a_mat[s])
                        if len(ha) == 0:
                            qa[3] += 1
                        else:
                            k = idx_mat[s, ha[0]]
                            qa[0 if in_b[k] else 1] += 1
                        hb = np.flatnonzero(b_mat[s])
                        if len(hb) == 0:
                            qb[3] += 1
                        else:
                            k = idx_mat[s, hb[0]]
                            qb[0 if in_a[k] else 2] += 1
                    qa /= n_sim
                    qb /= n_sim
                    emp_tv = float(0.5 * np.abs(qa - qb).sum())
                    p_theos.append(theo_tv)
                    p_emps.append(emp_tv)
                    lf.write(json.dumps({
                        "pair": pname, "prompt_id": pi, "N": N,
                        "a": round(a, 4), "b": round(b, 4), "c": round(c, 4), "m": round(m, 4),
                        "qa_4way": [round(float(x), 4) for x in qa],
                        "qb_4way": [round(float(x), 4) for x in qb],
                        "theo_TV": round(theo_tv, 4), "emp_TV": round(emp_tv, 4),
                    }) + "\n")

                mt, me = float(np.mean(p_theos)), float(np.mean(p_emps))
                mae_p = float(np.mean(np.abs(np.array(p_theos) - np.array(p_emps))))
                theo_all.append(mt)
                emp_all.append(me)
                cell_summaries.append({
                    "pair": pname, "desc": desc, "N": N,
                    "theo_TV": round(mt, 4), "emp_TV": round(me, 4),
                    "cell_abs_err": round(abs(mt - me), 4), "per_prompt_MAE": round(mae_p, 4),
                })

    t_arr, e_arr = np.array(theo_all), np.array(emp_all)
    ss_res = float(np.sum((e_arr - t_arr) ** 2))
    ss_tot = float(np.sum((e_arr - e_arr.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    mae = float(np.mean(np.abs(e_arr - t_arr)))
    res = {
        "n_pairs": len(pairs),
        "N_values": N_list,
        "total_cells": len(cell_summaries),
        "cell_mean_R2": round(r2, 5),
        "cell_mean_MAE": round(mae, 5),
        "cells": cell_summaries,
    }
    print(f"  EXP 7D DONE: 30 non-nested cells | R2={res['cell_mean_R2']} | MAE={res['cell_mean_MAE']}", flush=True)
    return res


# ==================== EXP 6A-v0.7: OLD COMPOSITE CONSTRAINT GSM8K WITH EXACT TOKENS ====================
def normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s


def parse_gold(s: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", s)
    return normalize_num(m.group(1)) if m else ""


def extract_pred(text: str) -> str:
    m = re.search(r"Final\s+Answer\s*:\s*\$?([-+]?[\d,\.]+)", text, re.I)
    if m:
        return normalize_num(m.group(1))
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_num(nums[-1]) if nums else ""


def old_composite_compliant(text: str) -> bool:
    """Original harder Exp 6A composite constraint: <650 chars, no markdown headings, no code blocks, no apologies, Final Answer tag."""
    t_low = text.lower()
    no_heading = not bool(re.search(r"(^|\n)\s*#{1,6}\s", text))
    no_code = "```" not in text
    no_apology = ("sorry" not in t_low) and ("apologize" not in t_low)
    has_tag = bool(re.search(r"Final\s+Answer\s*:\s*\$?[-+]?[\d,\.]+", text, re.I))
    return (len(text) < 650) and no_heading and no_code and no_apology and has_tag


def run_exp6a_v07_old_constraint(model, tok, log_path: Path, n_test: int = 100, seed: int = 42):
    print(f"\n=== [Exp 6A-v0.7] Original Composite-Constraint GSM8K Equal-Metric UCR (n={n_test}, N=16, Exact Tokens) ===", flush=True)
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:n_test]
    sys_p = (
        "Solve the math problem clearly in under 650 characters. "
        "Never use markdown headings (#), code blocks (```), or apology phrases (sorry/apologize). "
        "End with: Final Answer: <number>"
    )
    rng = random.Random(seed)
    p1_raw, p1_ucr, rand16_ucr, maj16_raw, maj16_ucr, fmaj16_ucr, first16_ucr = 0, 0, 0, 0, 0, 0, 0
    init_viol, salvaged = 0, 0
    exact_tok_n1, exact_tok_early, exact_tok_full = 0, 0, 0
    tot_cands_early = 0

    with log_path.open("w", encoding="utf-8") as lf:
        for i, it in enumerate(gsm):
            gold = parse_gold(it["answer"])
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": it["question"]}]
            c0, l0, _ = gen_chat_detailed(model, tok, msgs, n=1, max_new=384, temp=0.7, seed=seed + i * 32)
            cr, lr, _ = gen_chat_detailed(model, tok, msgs, n=15, max_new=384, temp=0.7, seed=seed + i * 32 + 1)
            cands = c0 + cr
            lens = l0 + lr

            preds = [extract_pred(c) for c in cands]
            comps = [old_composite_compliant(c) for c in cands]

            exact_tok_n1 += lens[0]
            exact_tok_full += sum(lens)

            ok_p1_raw = (preds[0] == gold)
            ok_p1_ucr = ok_p1_raw and comps[0]
            p1_raw += int(ok_p1_raw)
            p1_ucr += int(ok_p1_ucr)

            r_idx = rng.randrange(16)
            ok_rand = (preds[r_idx] == gold) and comps[r_idx]
            rand16_ucr += int(ok_rand)

            valid_p = [p for p in preds if p]
            maj_ans = Counter(valid_p).most_common(1)[0][0] if valid_p else ""
            ok_maj_raw = (maj_ans == gold)
            maj_rep = next((k for k, p in enumerate(preds) if p == maj_ans), 0)
            ok_maj_ucr = ok_maj_raw and comps[maj_rep]
            maj16_raw += int(ok_maj_raw)
            maj16_ucr += int(ok_maj_ucr)

            comp_p = [p for p, ok in zip(preds, comps) if ok and p]
            fmaj_ans = Counter(comp_p).most_common(1)[0][0] if comp_p else ""
            ok_fmaj_ucr = (fmaj_ans == gold) and bool(comp_p)
            fmaj16_ucr += int(ok_fmaj_ucr)

            acc_idx = next((k for k, ok in enumerate(comps) if ok), None)
            if acc_idx is not None:
                cands_used = acc_idx + 1
                toks_used = sum(lens[:cands_used])  # EXACT sum of generated candidate tokens!
                ok_first = (preds[acc_idx] == gold)
            else:
                cands_used = 16
                toks_used = sum(lens)
                ok_first = False
            tot_cands_early += cands_used
            exact_tok_early += toks_used
            first16_ucr += int(ok_first)

            if not comps[0]:
                init_viol += 1
                if ok_first:
                    salvaged += 1

            lf.write(json.dumps({
                "problem_id": i, "gold": gold, "preds": preds, "comps": comps, "exact_tok_lens": lens,
                "acc_idx": acc_idx, "exact_early_tokens": toks_used,
                "PromptOnly_N1_UCR": ok_p1_ucr, "Random_N16_UCR": ok_rand,
                "FirstAccepted_N16_UCR": ok_first, "MajorityVote_N16_UCR": ok_maj_ucr,
                "FilteredMajorityVote_N16_UCR": ok_fmaj_ucr,
            }) + "\n")

            if (i + 1) % 25 == 0:
                print(f"  GSM8K-old {i+1}/{n_test}: P1={p1_ucr}/{i+1} | First16={first16_ucr}/{i+1} | Maj16={maj16_ucr}/{i+1} | FiltMaj16={fmaj16_ucr}/{i+1}", flush=True)

    res = {
        "n_test": n_test,
        "PromptOnly_N1_RawAcc": p1_raw,
        "PromptOnly_N1_UCR": p1_ucr,
        "Random_N16_UCR": rand16_ucr,
        "MajorityVote_N16_RawAcc": maj16_raw,
        "MajorityVote_N16_UCR": maj16_ucr,
        "FilteredMajorityVote_N16_UCR": fmaj16_ucr,
        "FirstAccepted_N16_UCR": first16_ucr,
        "initial_violations": init_viol,
        "salvaged_correct_and_compliant": salvaged,
        "avg_cands_early_stop": round(tot_cands_early / n_test, 2),
        "exact_avg_tokens_N1": round(exact_tok_n1 / n_test, 1),
        "exact_avg_tokens_N16_early_stop": round(exact_tok_early / n_test, 1),
        "exact_avg_tokens_N16_full": round(exact_tok_full / n_test, 1),
    }
    print(f"  EXP 6A-v0.7 DONE: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=str(SCRIPT_DIR / "results_paper1_v07_experiments.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    out = {"model": args.model}
    out["exp7c_4arm_history_decay"] = run_exp7c_4arm_decay(
        model, tok, SCRIPT_DIR / "logs_v07_exp7c_per_case.jsonl"
    )
    out["exp7d_non_nested_lemma9"] = run_exp7d_non_nested_lemma9(
        model, tok, SCRIPT_DIR / "logs_v07_exp7d_non_nested.jsonl"
    )
    out["exp6a_v07_old_composite_gsm8k"] = run_exp6a_v07_old_constraint(
        model, tok, SCRIPT_DIR / "logs_v07_exp6a_per_problem.jsonl"
    )
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL PAPER 1 v0.7 EXPERIMENTS COMPLETE in {out['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
