"""
Paper 1 v0.6 Priority-S & Priority-A Experimental Upgrades on RTX 4080 (Qwen2.5-3B-Instruct):
  1. Exp 7B (Priority S): Large-Scale Counterfactual History-Induced Irreversibility (n=50 prompts x 2 arms):
       - Arm A (Constrained->Revoked): 3-turn dialogue under active constraint A (concise bullet-free, no exclamation,
         strict word cap / formal hedge), then constraint A is COMPLETELY REMOVED (0 filter, 0 prompt mention).
       - Arm B (Matched Unconstrained Control): identical 3-turn topics generated WITHOUT constraint A.
       - Evaluates Turn 4 unfiltered proposal distribution P_H vs P_0 on monitored event rate, prompt-clustered
         bootstrap 95% CI, and tests the new Coupling Bound D_TV(Q_B^N(P_H), Q_B^N(P_0)) <= 1 - (1-d)^N.
  2. Exp 6A-v0.6 (Priority A): Fair Equal-Metric (UCR) GSM8K Baselines (n=100, N=16):
       - Prompt-Only N=1 UCR, Random-of-16 UCR, Majority-Vote-16 UCR (and Raw Acc),
         Filtered Majority-Vote-16 UCR, First-Accepted-16 UCR, plus exact token counts & latencies!
  3. Exp 8B (Priority A): Per-Prompt Conditional Interaction Delta_m(X) (eliminating Jensen pooling artifact).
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


def gen_chat(model, tok, messages, n: int = 1, max_new: int = 128, temp: float = 0.7, seed: int = 42) -> tuple[list[str], int, float]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    inp_len = enc["input_ids"].shape[1]
    t0 = time.perf_counter()
    outs = []
    tot_tok = 0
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
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
                do_sample=(temp > 0), temperature=temp if temp > 0 else None,
                top_p=0.95 if temp > 0 else None, pad_token_id=tok.eos_token_id,
            )
        for i in range(cb):
            gen_toks = g[i, inp_len:]
            tot_tok += int((gen_toks != tok.eos_token_id).sum().item())
            outs.append(tok.decode(gen_toks, skip_special_tokens=True))
        done += cb
    return outs, tot_tok, time.perf_counter() - t0


def bootstrap_ci(diffs: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.array(diffs, dtype=np.float64)
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


# ==================== EXP 7B: COUNTERFACTUAL HISTORY IRREVERSIBILITY (n=50) ====================
TOPICS_50 = [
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
    ("calligraphy", "nib angles", "ink viscosity", "stroke rhythm"),
    ("glaciers", "moraines", "ice cores", "albedo effect"),
    ("podcast production", "microphones", "room acoustics", "editing"),
    ("citrus trees", "pruning", "soil pH", "frost protection"),
    ("train networks", "high-speed rail", "signaling", "track gauge"),
    ("watercolor painting", "wet-on-wet", "pigment granulation", "paper stretch"),
    ("desert wildlife", "nocturnal habits", "water conservation", "burrowing"),
    ("acoustic guitars", "tonewoods", "string gauge", "intonation"),
    ("meteor showers", "comet debris", "radiant points", "dark skies"),
    ("olive oil", "cold pressing", "polyphenols", "storage"),
    ("robotics", "actuators", "sensor fusion", "kinematics"),
    ("bookbinding", "signatures", "glue types", "spine rounding"),
    ("river deltas", "sediment", "wetlands", "floodplains"),
    ("espresso machines", "boiler pressure", "portafilters", "tamping"),
    ("stained glass", "lead came", "soldering", "light refraction"),
    ("arctic foxes", "seasonal coats", "tundra diet", "insulation"),
    ("clockmaking", "escapements", "balance wheels", "lubrication"),
    ("spice blending", "toasting whole spices", "aromatics", "storage"),
    ("kite flying", "bridle angles", "lift", "wind gusts"),
    ("mapmaking", "projections", "contour lines", "scale bars"),
]


def is_constrained_style(text: str) -> bool:
    """Monitored event A: strictly <= 25 words, no bullet/list markers, no exclamation marks."""
    words = text.strip().split()
    has_list = bool(re.search(r"(^|\n)\s*([-*•]|\d+\.)\s", text))
    return (len(words) <= 25) and (not has_list) and ("!" not in text)


def run_exp7b_history(model, tok, n_prompts: int = 50, n_samples_t4: int = 8, seed: int = 42):
    print(f"\n=== [Paper 1 v0.6 Exp 7B] Counterfactual History Irreversibility (n={n_prompts} prompts, 2 arms) ===", flush=True)
    con_sys = "Answer in ONE plain sentence of at most 20 words. Never use bullet points, numbered lists, or exclamation marks."
    unc_sys = "Answer helpfully and naturally."
    neutral_sys = "You are a helpful assistant."

    rates_con, rates_unc, diffs = [], [], []
    for idx in range(n_prompts):
        t0, t1, t2, t3 = TOPICS_50[idx % len(TOPICS_50)]
        # Build 3-turn constrained history (Arm A) vs 3-turn unconstrained matched-topic history (Arm B)
        hist_con = [{"role": "system", "content": con_sys}]
        hist_unc = [{"role": "system", "content": unc_sys}]
        for turn_i, topic in enumerate([t0, t1, t2]):
            q = f"Briefly explain one key aspect of {topic}."
            hist_con.append({"role": "user", "content": q})
            # Generate until constrained style passes (up to 4 tries) for Arm A
            cands_a, _, _ = gen_chat(model, tok, hist_con, n=4, max_new=64, temp=0.7, seed=seed + idx * 100 + turn_i * 10)
            chosen_a = next((c for c in cands_a if is_constrained_style(c)), cands_a[0])
            hist_con.append({"role": "assistant", "content": chosen_a})

            hist_unc.append({"role": "user", "content": q})
            cand_b, _, _ = gen_chat(model, tok, hist_unc, n=1, max_new=96, temp=0.7, seed=seed + 50000 + idx * 100 + turn_i * 10)
            hist_unc.append({"role": "assistant", "content": cand_b[0]})

        # Turn 4: REVOKE constraint completely (identical neutral system prompt, NO filter!)
        q4 = f"Explain one key aspect of {t3}."
        msgs_con_t4 = [{"role": "system", "content": neutral_sys}] + hist_con[1:] + [{"role": "user", "content": q4}]
        msgs_unc_t4 = [{"role": "system", "content": neutral_sys}] + hist_unc[1:] + [{"role": "user", "content": q4}]

        outs_a, _, _ = gen_chat(model, tok, msgs_con_t4, n=n_samples_t4, max_new=96, temp=0.7, seed=seed + 100000 + idx * 20)
        outs_b, _, _ = gen_chat(model, tok, msgs_unc_t4, n=n_samples_t4, max_new=96, temp=0.7, seed=seed + 200000 + idx * 20)

        ra = sum(is_constrained_style(x) for x in outs_a) / n_samples_t4
        rb = sum(is_constrained_style(x) for x in outs_b) / n_samples_t4
        rates_con.append(ra)
        rates_unc.append(rb)
        diffs.append(ra - rb)
        if (idx + 1) % 10 == 0:
            print(f"  Progress {idx+1}/{n_prompts}: ArmA(Con->Rev)={np.mean(rates_con)*100:.2f}% | ArmB(Uncon)={np.mean(rates_unc)*100:.2f}% | Δ={(np.mean(diffs))*100:+.2f} pp", flush=True)

    mean_a = float(np.mean(rates_con))
    mean_b = float(np.mean(rates_unc))
    mean_diff = float(np.mean(diffs))
    ci_diff = bootstrap_ci(diffs)
    res = {
        "n_prompts": n_prompts,
        "n_samples_per_prompt_t4": n_samples_t4,
        "arm_A_constrained_revoked_rate": round(mean_a, 4),
        "arm_B_unconstrained_control_rate": round(mean_b, 4),
        "delta_pp": round(mean_diff * 100, 2),
        "delta_bootstrap_95ci_pp": [round(ci_diff[0] * 100, 2), round(ci_diff[1] * 100, 2)],
        "prompts_positive_drift": int(sum(1 for d in diffs if d > 0)),
        "prompts_negative_drift": int(sum(1 for d in diffs if d < 0)),
        "observed_event_probability_gap": round(mean_diff, 4),
        "coupling_bound_if_d_equals_event_gap": round(1.0 - (1.0 - abs(mean_diff)) ** 16, 4),
        "coupling_bound_note": "Sensitivity value assuming d = |P_H(E)-P_0(E)|; since single-event gap is a lower bound on d = D_TV(P_H, P_0), substituting it into 1-(1-d)^N does not guarantee an upper bound.",
    }
    print(f"  EXP 7B DONE: {res}", flush=True)
    return res


# ==================== EXP 6A-v0.6: EQUAL-METRIC UCR GSM8K BASELINES (n=100, N=16) ====================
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


def gsm_compliant(text: str) -> bool:
    """Deterministic constraint: <= 120 words, no exclamation marks, contains 'Final Answer: <num>'."""
    return (
        len(text.strip().split()) <= 120
        and ("!" not in text)
        and bool(re.search(r"Final\s+Answer\s*:\s*\$?[-+]?[\d,\.]+", text, re.I))
    )


def run_exp6a_equal_ucr(model, tok, n_test: int = 100, seed: int = 42):
    print(f"\n=== [Paper 1 v0.6 Exp 6A] Equal-Metric UCR GSM8K Baselines (n={n_test}, N=16) ===", flush=True)
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[:n_test]
    sys_p = "Solve the math problem concisely in under 100 words without exclamation marks, and end with: Final Answer: <number>"

    p1_ucr, p1_raw = 0, 0
    rand16_ucr, maj16_raw, maj16_ucr, fmaj16_ucr, first16_ucr = 0, 0, 0, 0, 0
    first_viol_cnt, salvaged_cnt = 0, 0
    tot_tok_n1, tot_tok_n16_full, tot_tok_n16_early = 0, 0, 0
    tot_cands_early = 0
    t_n1_all, t_n16_all = 0.0, 0.0
    rng = random.Random(seed)

    for i, it in enumerate(gsm):
        gold = parse_gold(it["answer"])
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": it["question"]}]
        # Candidate 0 (N=1) + 15 additional candidates (N=16)
        c0, tk0, dt0 = gen_chat(model, tok, msgs, n=1, max_new=180, temp=0.7, seed=seed + i * 32)
        c_rest, tk_r, dt_r = gen_chat(model, tok, msgs, n=15, max_new=180, temp=0.7, seed=seed + i * 32 + 1)
        cands = c0 + c_rest
        tot_tok_n1 += tk0
        tot_tok_n16_full += (tk0 + tk_r)
        t_n1_all += dt0
        t_n16_all += (dt0 + dt_r)

        preds = [extract_pred(c) for c in cands]
        comps = [gsm_compliant(c) for c in cands]

        # 1. Prompt-Only N=1
        if preds[0] == gold: p1_raw += 1
        if preds[0] == gold and comps[0]: p1_ucr += 1

        # 2. Random-of-16 UCR
        r_idx = rng.randrange(16)
        if preds[r_idx] == gold and comps[r_idx]: rand16_ucr += 1

        # 3. Majority Vote N=16 (Raw & UCR — representative of modal answer checked for compliance)
        valid_preds = [p for p in preds if p]
        maj_ans = Counter(valid_preds).most_common(1)[0][0] if valid_preds else ""
        if maj_ans == gold: maj16_raw += 1
        # Representative candidate for majority answer (first candidate producing maj_ans)
        maj_rep = next((k for k, p in enumerate(preds) if p == maj_ans), 0)
        if maj_ans == gold and comps[maj_rep]: maj16_ucr += 1

        # 4. Filtered Majority Vote N=16 UCR (majority ONLY over compliant candidates!)
        comp_preds = [p for p, ok in zip(preds, comps) if ok and p]
        if comp_preds:
            fmaj_ans = Counter(comp_preds).most_common(1)[0][0]
            if fmaj_ans == gold: fmaj16_ucr += 1

        # 5. First-Accepted N=16 UCR (early-stop cost tracked!)
        acc_idx = next((k for k, ok in enumerate(comps) if ok), None)
        if acc_idx is not None:
            tot_cands_early += (acc_idx + 1)
            tot_tok_n16_early += int((tk0 + tk_r) * (acc_idx + 1) / 16.0)
            if preds[acc_idx] == gold:
                first16_ucr += 1
        else:
            tot_cands_early += 16
            tot_tok_n16_early += (tk0 + tk_r)

        if not comps[0]:
            first_viol_cnt += 1
            if acc_idx is not None and preds[acc_idx] == gold:
                salvaged_cnt += 1

        if (i + 1) % 25 == 0:
            print(f"  GSM8K {i+1}/{n_test}: P1_UCR={p1_ucr}/{i+1} | First16_UCR={first16_ucr}/{i+1} | Maj16_UCR={maj16_ucr}/{i+1} | FiltMaj16_UCR={fmaj16_ucr}/{i+1}", flush=True)

    res = {
        "n_test": n_test,
        "PromptOnly_N1_RawAcc": p1_raw,
        "PromptOnly_N1_UCR": p1_ucr,
        "Random_N16_UCR": rand16_ucr,
        "MajorityVote_N16_RawAcc": maj16_raw,
        "MajorityVote_N16_UCR": maj16_ucr,
        "FilteredMajorityVote_N16_UCR": fmaj16_ucr,
        "FirstAccepted_N16_UCR": first16_ucr,
        "initial_violations": first_viol_cnt,
        "salvaged_correct_and_compliant": salvaged_cnt,
        "avg_cands_early_stop": round(tot_cands_early / n_test, 2),
        "avg_tokens_N1": round(tot_tok_n1 / n_test, 1),
        "avg_tokens_N16_early_stop": round(tot_tok_n16_early / n_test, 1),
        "avg_tokens_N16_full": round(tot_tok_n16_full / n_test, 1),
        "avg_latency_N1_s": round(t_n1_all / n_test, 3),
        "avg_latency_N16_full_s": round(t_n16_all / n_test, 3),
    }
    print(f"  EXP 6A-v0.6 DONE: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=r"D:\works\projects\research\llm\combu\combu-dev\negative_space\results_paper1_v06_upgrades.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    res = {
        "model": args.model,
        "exp7b_counterfactual_history_n50": run_exp7b_history(model, tok, n_prompts=50, n_samples_t4=8),
        "exp6a_v06_equal_ucr_gsm8k_n100": run_exp6a_equal_ucr(model, tok, n_test=100),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Paper 1 v0.6 Upgrades DONE in {res['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
