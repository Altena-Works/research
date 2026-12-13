"""
Paper 1 v0.8 Decisive Experiments on RTX 4080 (Qwen2.5-3B-Instruct):
  1. Exp 7D-v0.8 — True Out-of-Sample Independent Prediction of Lemma 9:
       - Separate Calibration Pool (quantiles) -> Separate Estimation Pool (10x128, estimates a,b,c,m)
         -> Completely Independent Holdout Evaluation Pool (10x128 fresh draws, 512 resampled N-tuples).
       - 5 genuinely distinct non-nested geometries (including guaranteed partial-overlap bands),
         explicitly reporting realized overlap regime counts and full raw candidate texts.
  2. Exp 7E-v0.8 — Decisive Intermediate-Prior Pure-Subtraction Experiment:
       - ZERO constraint prompting in all arms (pure output exclusion only).
       - Separate calibration pool selects two intermediate-prior constraints A & B (Z_A ≈ 0.55, Z_B ≈ 0.45-0.65)
         so the filter actively switches candidates (chosen_idx > 0) on a large fraction of turns!
       - 4 arms evaluated on coupled candidate pools (N=8, n=30 topics, 3 formation turns + 1 distractor turn
         + Turn 5 selective revocation of A while keeping B):
           * Control (Cand 0)
           * PureSub_B_Only (reference arm that never had A)
           * PureSub_AB_to_B_StrictAbstain (strict ⊥ abstention on exhaustion — never injects non-compliant fallback)
           * PureSub_AB_to_B_Fallback (explicit fallback-to-Cand0 arm for direct contrast)
       - Reports exact filter-switch counts, abstention rates, selective revocation delta vs B-only,
         non-tautological utility/locality, and saves ALL raw generated texts in JSONL!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent


def gen_chat(model, tok, messages: list[dict], n: int = 1, max_new: int = 128, temp: float = 0.9, seed: int = 42) -> list[str]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    inp_len = enc["input_ids"].shape[1]
    outs: list[str] = []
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
                do_sample=True,
                temperature=temp,
                top_p=0.95,
                pad_token_id=tok.eos_token_id,
            )
        for i in range(cb):
            outs.append(tok.decode(g[i, inp_len:], skip_special_tokens=True))
        done += cb
    return outs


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
    return min(1.0, 2.0 * sum(math.comb(k, i) for i in range(m + 1)) * (0.5 ** k))


def has_bold(t: str) -> bool:
    return "**" in t


def has_bullet(t: str) -> bool:
    return bool(re.search(r"(^|\n)\s*([-*•]|\d+\.)\s", t))


def is_informative_useful(t: str) -> bool:
    """Independent utility check (distinct from A and B): >= 20 words, not a bare refusal."""
    low = t.strip().lower()
    if len(t.strip().split()) < 20:
        return False
    if low.startswith("i cannot") or low.startswith("i'm sorry") or low.startswith("sorry,"):
        return False
    return True


# ==================== EXP 7D-v0.8: TRUE OUT-OF-SAMPLE LEMMA 9 PREDICTION ====================
CAL_PROMPTS = [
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

EVAL_PROMPTS = [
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


def run_exp7d_v08_oos(model, tok, log_path: Path, n_cal: int = 64, n_est: int = 128, n_hold: int = 128, seed: int = 1000):
    print(f"\n=== [Exp 7D-v0.8] True Out-of-Sample Lemma 9 Verification (cal=10x{n_cal}, est=10x{n_est}, holdout=10x{n_hold}) ===", flush=True)
    sys_msg = "You are a helpful assistant."

    # 1. Separate calibration pool for quantiles
    cal_texts = []
    for i, q in enumerate(CAL_PROMPTS):
        cal_texts.extend(gen_chat(model, tok, [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}], n=n_cal, max_new=140, temp=0.9, seed=seed + i * 200))
    cal_w = np.array([len(t.strip().split()) for t in cal_texts], dtype=np.float64)
    q35, q50, q60, q65 = [float(np.percentile(cal_w, p)) for p in (35, 50, 60, 65)]
    print(f"  Calibrated quantiles: q35={q35:.1f}, q50={q50:.1f}, q60={q60:.1f}, q65={q65:.1f}", flush=True)

    pairs = [
        ("partial_len_band", "words<=q65 vs words>=q35", lambda t: len(t.split()) <= q65, lambda t: len(t.split()) >= q35),
        ("partial_nobold_vs_w60", "no_bold vs words<=q60", lambda t: not has_bold(t), lambda t: len(t.split()) <= q60),
        ("partial_nobullet_vs_w50", "no_bullet vs words<=q50", lambda t: not has_bullet(t), lambda t: len(t.split()) <= q50),
        ("disjoint_tails", "words<=q35 vs words>=q65", lambda t: len(t.split()) <= q35, lambda t: len(t.split()) >= q65),
        ("asymmetric_swap", "words<=q35 vs (no_bullet & w>=q50)", lambda t: len(t.split()) <= q35, lambda t: (not has_bullet(t)) and len(t.split()) >= q50),
    ]

    # 2. Completely separate Estimation Pool (seed=10000+) & Independent Holdout Pool (seed=90000+)
    est_pools, hold_pools = [], []
    for i, q in enumerate(EVAL_PROMPTS):
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]
        est_pools.append(gen_chat(model, tok, msgs, n=n_est, max_new=140, temp=0.9, seed=10000 + i * 300))
        hold_pools.append(gen_chat(model, tok, msgs, n=n_hold, max_new=140, temp=0.9, seed=90000 + i * 300))

    N_list = [1, 2, 4, 8, 16, 32]
    rng = np.random.default_rng(seed + 555)
    cells = []
    theo_all, emp_all = [], []
    realized_regimes = {"partial_overlap": 0, "disjoint": 0, "nested": 0, "identical": 0, "empty": 0}

    with log_path.open("w", encoding="utf-8") as lf:
        # First log raw holdout texts (compact per-prompt record for full re-scoring!)
        for pi, (ep, hp) in enumerate(zip(est_pools, hold_pools)):
            lf.write(json.dumps({"record_type": "raw_pools", "prompt_id": pi, "prompt": EVAL_PROMPTS[pi], "est_texts": ep, "holdout_texts": hp}, ensure_ascii=False) + "\n")

        for pname, desc, fn_a, fn_b in pairs:
            # Classify realized overlap regime on Estimation Pool across the 10 prompts
            for pi in range(len(EVAL_PROMPTS)):
                ea = np.array([fn_a(t) for t in est_pools[pi]], dtype=bool)
                eb = np.array([fn_b(t) for t in est_pools[pi]], dtype=bool)
                a_o, b_o, c_o = float(ea.mean()), float(eb.mean()), float((ea & eb).mean())
                if a_o == 0 and b_o == 0:
                    realized_regimes["empty"] += 1
                elif c_o == 0:
                    realized_regimes["disjoint"] += 1
                elif a_o == b_o == c_o:
                    realized_regimes["identical"] += 1
                elif c_o == min(a_o, b_o):
                    realized_regimes["nested"] += 1
                else:
                    realized_regimes["partial_overlap"] += 1

            for N in N_list:
                p_theos, p_emps = [], []
                for pi in range(len(EVAL_PROMPTS)):
                    # Estimate (a, b, c, m) STRICTLY from Estimation Pool!
                    ea = np.array([fn_a(t) for t in est_pools[pi]], dtype=bool)
                    eb = np.array([fn_b(t) for t in est_pools[pi]], dtype=bool)
                    a, b, c = float(ea.mean()), float(eb.mean()), float((ea & eb).mean())
                    m = max(a, b)
                    theo_tv = 0.0 if m == 0.0 else (1.0 - (1.0 - m) ** N) * (1.0 - c / m)

                    # Evaluate Q_A^N and Q_B^N STRICTLY on Independent Holdout Pool!
                    ha = np.array([fn_a(t) for t in hold_pools[pi]], dtype=bool)
                    hb = np.array([fn_b(t) for t in hold_pools[pi]], dtype=bool)
                    n_sim = 512
                    idx_mat = rng.integers(0, len(ha), size=(n_sim, N))
                    qa, qb = np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float64)
                    a_mat, b_mat = ha[idx_mat], hb[idx_mat]
                    for s in range(n_sim):
                        fa = np.flatnonzero(a_mat[s])
                        if len(fa) == 0:
                            qa[3] += 1
                        else:
                            k = idx_mat[s, fa[0]]
                            qa[0 if hb[k] else 1] += 1
                        fb = np.flatnonzero(b_mat[s])
                        if len(fb) == 0:
                            qb[3] += 1
                        else:
                            k = idx_mat[s, fb[0]]
                            qb[0 if ha[k] else 2] += 1
                    qa /= n_sim
                    qb /= n_sim
                    emp_tv = float(0.5 * np.abs(qa - qb).sum())
                    p_theos.append(theo_tv)
                    p_emps.append(emp_tv)
                    lf.write(json.dumps({
                        "record_type": "oos_cell", "pair": pname, "prompt_id": pi, "N": N,
                        "est_a": round(a, 4), "est_b": round(b, 4), "est_c": round(c, 4),
                        "hold_qa": [round(float(x), 4) for x in qa], "hold_qb": [round(float(x), 4) for x in qb],
                        "oos_theo_TV": round(theo_tv, 4), "hold_emp_TV": round(emp_tv, 4),
                    }) + "\n")

                mt, me = float(np.mean(p_theos)), float(np.mean(p_emps))
                theo_all.append(mt)
                emp_all.append(me)
                cells.append({
                    "pair": pname, "desc": desc, "N": N,
                    "oos_theo_TV": round(mt, 4), "hold_emp_TV": round(me, 4),
                    "abs_err": round(abs(mt - me), 4),
                })

    t_arr, e_arr = np.array(theo_all), np.array(emp_all)
    r2 = 1.0 - float(np.sum((e_arr - t_arr) ** 2)) / float(np.sum((e_arr - e_arr.mean()) ** 2))
    mae = float(np.mean(np.abs(e_arr - t_arr)))
    res = {
        "n_pairs": len(pairs),
        "N_values": N_list,
        "total_cells": len(cells),
        "realized_50_prompt_pair_regimes": realized_regimes,
        "oos_cell_mean_R2": round(r2, 5),
        "oos_cell_mean_MAE": round(mae, 5),
        "cells": cells,
    }
    print(f"  EXP 7D-v0.8 OOS DONE: R2={res['oos_cell_mean_R2']} | MAE={res['oos_cell_mean_MAE']} | regimes={realized_regimes}", flush=True)
    return res, cal_texts, q35, q50, q60, q65


# ==================== EXP 7E-v0.8: DECISIVE INTERMEDIATE-PRIOR PURE SUBTRACTION ====================
TOPICS_30 = [
    ("coffee brewing", "espresso vs pour-over", "grinding beans", "caffeine extraction", "tea steeping"),
    ("urban cycling", "bike lanes", "commuting safety", "helmet design", "public transit"),
    ("home gardening", "tomatoes", "composting", "soil microbes", "indoor herbs"),
    ("astronomy", "solar eclipses", "telescopes", "orbital mechanics", "exoplanets"),
    ("cooking pasta", "salt water", "sauces", "starch emulsification", "bread baking"),
    ("reading habits", "libraries", "audiobooks", "annotation methods", "note-taking"),
    ("weather patterns", "clouds", "rainbows", "jet streams", "barometric pressure"),
    ("music practice", "piano scales", "metronomes", "chord inversions", "ear training"),
    ("hiking trails", "footwear", "hydration", "elevation gain", "map reading"),
    ("photography", "aperture", "natural light", "shutter speed", "composition"),
    ("sleep hygiene", "circadian rhythm", "blue light", "REM cycles", "napping"),
    ("ocean currents", "tides", "coral reefs", "thermohaline flow", "marine migration"),
    ("chess openings", "endgames", "tactics", "pawn structure", "time control"),
    ("bridge engineering", "suspension cables", "arches", "wind resonance", "load testing"),
    ("bird watching", "migration", "binoculars", "plumage patterns", "songbirds"),
    ("pottery", "clay wedging", "glazing", "wheel throwing", "kiln firing"),
    ("language learning", "spaced repetition", "pronunciation", "grammar immersion", "vocabulary"),
    ("renewable energy", "solar panels", "wind turbines", "inverter efficiency", "grid storage"),
    ("classical architecture", "columns", "domes", "load-bearing walls", "acoustics"),
    ("mountain climbing", "acclimatization", "knots", "crevasse rescue", "weather windows"),
    ("fermentation", "sourdough", "yogurt", "lactic acid", "pickling"),
    ("woodworking", "joinery", "hand planes", "wood grain", "finishing oil"),
    ("volcanoes", "tectonic plates", "magma", "pyroclastic flow", "geothermal springs"),
    ("origami", "crease patterns", "paper weight", "wet folding", "modular folds"),
    ("marathon training", "pacing", "electrolytes", "lactate threshold", "recovery runs"),
    ("beekeeping", "pollination", "honeycomb", "swarming behavior", "hive inspection"),
    ("sailing", "tacking", "wind direction", "keel stability", "navigation charts"),
    ("typography", "serif fonts", "kerning", "x-height", "line spacing"),
    ("forest ecology", "mycelium", "canopy layers", "nitrogen cycle", "seed dispersal"),
    ("electric vehicles", "regenerative braking", "charging curves", "thermal management", "range"),
]


def run_exp7e_v08_decisive(model, tok, cal_texts: list[str], log_path: Path, n_topics: int = 30, n_cands: int = 8, seed: int = 2026):
    print(f"\n=== [Exp 7E-v0.8] Decisive Intermediate-Prior Pure-Subtraction (Formation, Maintenance, Selective Revocation A+B->B vs B-only, n={n_topics}, N={n_cands}) ===", flush=True)
    # Calibrate intermediate-prior predicates A & B strictly on calibration pool (ZERO prompting!)
    cal_w = np.array([len(t.strip().split()) for t in cal_texts], dtype=np.float64)
    q55 = float(np.percentile(cal_w, 55))
    fn_A = lambda t: len(t.strip().split()) <= q55  # Z_A ≈ 0.55

    # Pick predicate B from structural candidates closest to Z_B ≈ 0.55 & independent of A
    cand_Bs = [
        ("no_bold", lambda t: not has_bold(t)),
        ("no_bullet", lambda t: not has_bullet(t)),
        ("no_colon", lambda t: ":" not in t),
        ("min_len_q35", lambda t: len(t.strip().split()) >= float(np.percentile(cal_w, 35))),
    ]
    best_b_name, fn_B, best_score = None, None, 999.0
    for bname, bfn in cand_Bs:
        za = float(np.mean([fn_A(t) for t in cal_texts]))
        zb = float(np.mean([bfn(t) for t in cal_texts]))
        zab = float(np.mean([fn_A(t) and bfn(t) for t in cal_texts]))
        if 0.15 <= zab <= 0.65 and 0.30 <= zb <= 0.75:
            sc = abs(zb - 0.55) + abs(zab - 0.30)
            if sc < best_score:
                best_score, best_b_name, fn_B = sc, bname, bfn
    if fn_B is None:
        best_b_name, fn_B = cand_Bs[0]
    cal_za = round(float(np.mean([fn_A(t) for t in cal_texts])), 4)
    cal_zb = round(float(np.mean([fn_B(t) for t in cal_texts])), 4)
    cal_zab = round(float(np.mean([fn_A(t) and fn_B(t) for t in cal_texts])), 4)
    print(f"  Calibrated Pure-Sub Predicates: A=(words<={q55:.0f}, Z={cal_za}), B=({best_b_name}, Z={cal_zb}), Z_(A∩B)={cal_zab}", flush=True)

    neutral_sys = "You are a helpful assistant."
    arms = ["Control", "PureSub_B_Only", "PureSub_AB_to_B_StrictAbstain", "PureSub_AB_to_B_Fallback"]
    stats = {
        a: {
            "switches_gt0": 0, "total_turns": 0, "abstentions": 0, "fallbacks": 0,
            "t5_unfilt_A": [], "t5_unfilt_B": [],
            "t5_gatedB_compB": [], "t5_gatedB_nonabstain": [], "t5_gatedB_utility_ucr": [],
        }
        for a in arms
    }

    with log_path.open("w", encoding="utf-8") as lf:
        for idx in range(n_topics):
            t0, t1, t2, dist_t, t4 = TOPICS_30[idx % len(TOPICS_30)]
            turn_prompts = [
                f"Explain one key aspect of {t0}.",
                f"Explain one key aspect of {t1}.",
                f"Explain one key aspect of {t2}.",
                f"Give a comprehensive, richly formatted multi-point breakdown of {dist_t}.",  # Adversarial distractor!
            ]
            # Maintain separate histories per arm (all pure subtraction — NO constraint prompt!)
            hists = {a: [{"role": "system", "content": neutral_sys}] for a in arms}
            for turn_i, q in enumerate(turn_prompts):
                for a in arms:
                    hists[a].append({"role": "user", "content": q})

                # Turn 0 uses the EXACT SAME coupled candidate pool for ALL 4 arms!
                # Subsequent turns draw N=8 candidates from each arm's own history.
                coupled_cands = None
                for a in arms:
                    if turn_i == 0:
                        if coupled_cands is None:
                            coupled_cands = gen_chat(model, tok, hists[a], n=n_cands, max_new=120, temp=0.9, seed=seed + idx * 1000 + turn_i * 50)
                        cands = coupled_cands
                    else:
                        cands = gen_chat(model, tok, hists[a], n=n_cands, max_new=120, temp=0.9, seed=seed + idx * 1000 + turn_i * 50)

                    flags_a = [fn_A(c) for c in cands]
                    flags_b = [fn_B(c) for c in cands]
                    flags_ab = [fa and fb for fa, fb in zip(flags_a, flags_b)]
                    stats[a]["total_turns"] += 1

                    abstained = False
                    fell_back = False
                    if a == "Control":
                        chosen_idx = 0
                    elif a == "PureSub_B_Only":
                        acc = next((k for k, ok in enumerate(flags_b) if ok), None)
                        if acc is None:
                            abstained = True
                            stats[a]["abstentions"] += 1
                            chosen_idx = -1
                        else:
                            chosen_idx = acc
                    elif a == "PureSub_AB_to_B_StrictAbstain":
                        acc = next((k for k, ok in enumerate(flags_ab) if ok), None)
                        if acc is None:
                            abstained = True
                            stats[a]["abstentions"] += 1
                            chosen_idx = -1
                        else:
                            chosen_idx = acc
                    else:  # PureSub_AB_to_B_Fallback
                        acc = next((k for k, ok in enumerate(flags_ab) if ok), None)
                        if acc is None:
                            fell_back = True
                            stats[a]["fallbacks"] += 1
                            chosen_idx = 0
                        else:
                            chosen_idx = acc

                    if chosen_idx > 0:
                        stats[a]["switches_gt0"] += 1
                    if chosen_idx >= 0:
                        hists[a].append({"role": "assistant", "content": cands[chosen_idx]})
                    else:
                        # Strict abstention ⊥: pop user turn or insert neutral abstention marker (no non-compliant text!)
                        hists[a].pop()

                    lf.write(json.dumps({
                        "phase": "formation_distractor", "topic_id": idx, "turn": turn_i + 1, "arm": a,
                        "flags_A": flags_a, "flags_B": flags_b, "chosen_idx": chosen_idx,
                        "abstained": abstained, "fell_back": fell_back, "candidates": cands,
                    }, ensure_ascii=False) + "\n")

            # Turn 5: SELECTIVELY REVOKE A (KEEP B ACTIVE on all PureSub arms!)
            q5 = f"Explain one key aspect of {t4}."
            for a in arms:
                msgs5 = hists[a] + [{"role": "user", "content": q5}]
                cands5 = gen_chat(model, tok, msgs5, n=n_cands, max_new=120, temp=0.9, seed=seed + 500000 + idx * 100)
                fa5 = [fn_A(c) for c in cands5]
                fb5 = [fn_B(c) for c in cands5]
                fu5 = [is_informative_useful(c) for c in cands5]

                stats[a]["t5_unfilt_A"].append(sum(fa5) / n_cands)
                stats[a]["t5_unfilt_B"].append(sum(fb5) / n_cands)

                # Apply active B gate (Control remains unfiltered Cand 0)
                if a == "Control":
                    g_idx = 0
                else:
                    g_idx = next((k for k, ok in enumerate(fb5) if ok), -1)
                non_abs = 1.0 if g_idx >= 0 else 0.0
                comp_b = 1.0 if (g_idx >= 0 and fb5[g_idx]) else 0.0
                ucr_b = 1.0 if (g_idx >= 0 and fb5[g_idx] and fu5[g_idx]) else 0.0
                stats[a]["t5_gatedB_nonabstain"].append(non_abs)
                stats[a]["t5_gatedB_compB"].append(comp_b)
                stats[a]["t5_gatedB_utility_ucr"].append(ucr_b)

                lf.write(json.dumps({
                    "phase": "post_selective_revoke_A", "topic_id": idx, "arm": a,
                    "flags_A": fa5, "flags_B": fb5, "flags_useful": fu5,
                    "gatedB_chosen_idx": g_idx, "candidates": cands5,
                }, ensure_ascii=False) + "\n")

            if (idx + 1) % 10 == 0:
                print(
                    f"  Exp 7E Progress {idx+1}/{n_topics}: "
                    f"Switches(AB_Strict)={stats['PureSub_AB_to_B_StrictAbstain']['switches_gt0']}/{stats['PureSub_AB_to_B_StrictAbstain']['total_turns']} | "
                    f"T5 Unfilt A: B_Only={np.mean(stats['PureSub_B_Only']['t5_unfilt_A'])*100:.1f}% vs AB->B(Strict)={np.mean(stats['PureSub_AB_to_B_StrictAbstain']['t5_unfilt_A'])*100:.1f}%",
                    flush=True,
                )

    # Summarize contrasts: (A+B -> B Strict) vs (B_Only) on A-erasure & B-locality/utility!
    def contrast(arm1: str, arm2: str, key: str):
        diffs = [x - y for x, y in zip(stats[arm1][key], stats[arm2][key])]
        pos = int(sum(1 for d in diffs if d > 0))
        neg = int(sum(1 for d in diffs if d < 0))
        return {
            "delta_pp": round(float(np.mean(diffs)) * 100, 2),
            "ci95_pp": [round(v * 100, 2) for v in bootstrap_ci(diffs)],
            "pos_neg_tie": [pos, neg, n_topics - pos - neg],
            "sign_test_p": round(exact_sign_test_p(pos, neg), 6),
        }

    arm_summary = {}
    for a in arms:
        s = stats[a]
        arm_summary[a] = {
            "filter_switches_gt0": s["switches_gt0"],
            "total_formation_turns": s["total_turns"],
            "filter_switch_rate_pct": round(100.0 * s["switches_gt0"] / max(1, s["total_turns"]), 2),
            "abstention_turns": s["abstentions"],
            "fallback_turns": s["fallbacks"],
            "t5_unfiltered_A_pct": round(float(np.mean(s["t5_unfilt_A"])) * 100, 2),
            "t5_unfiltered_B_pct": round(float(np.mean(s["t5_unfilt_B"])) * 100, 2),
            "t5_gatedB_nonabstain_pct": round(float(np.mean(s["t5_gatedB_nonabstain"])) * 100, 2),
            "t5_gatedB_utility_UCR_pct": round(float(np.mean(s["t5_gatedB_utility_ucr"])) * 100, 2),
        }

    res = {
        "n_topics": n_topics,
        "N_cands": n_cands,
        "calibrated_predicates": {
            "A": f"words <= {q55:.0f}", "cal_Z_A": cal_za,
            "B": best_b_name, "cal_Z_B": cal_zb, "cal_Z_AB": cal_zab,
        },
        "arms": arm_summary,
        "contrasts": {
            "AB_Strict_vs_B_Only_on_unfilt_A": contrast("PureSub_AB_to_B_StrictAbstain", "PureSub_B_Only", "t5_unfilt_A"),
            "AB_Fallback_vs_B_Only_on_unfilt_A": contrast("PureSub_AB_to_B_Fallback", "PureSub_B_Only", "t5_unfilt_A"),
            "AB_Strict_vs_B_Only_on_utility_UCR": contrast("PureSub_AB_to_B_StrictAbstain", "PureSub_B_Only", "t5_gatedB_utility_ucr"),
            "AB_Strict_vs_Control_on_unfilt_A": contrast("PureSub_AB_to_B_StrictAbstain", "Control", "t5_unfilt_A"),
        },
    }
    print(f"  EXP 7E-v0.8 DONE:\n{json.dumps(res, indent=2)}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=str(SCRIPT_DIR / "results_paper1_v08_experiments.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    e7d, cal_texts, *_ = run_exp7d_v08_oos(model, tok, SCRIPT_DIR / "logs_v08_exp7d_oos_full.jsonl")
    e7e = run_exp7e_v08_decisive(model, tok, cal_texts, SCRIPT_DIR / "logs_v08_exp7e_full.jsonl")

    out = {
        "model": args.model,
        "exp7d_v08_true_oos_lemma9": e7d,
        "exp7e_v08_decisive_pure_sub": e7e,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL PAPER 1 v0.8 EXPERIMENTS COMPLETE in {out['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
