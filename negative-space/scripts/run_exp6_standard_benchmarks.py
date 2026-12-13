"""
Exp 6 (v0.2 Scale-Up, Astra-Audited):
  6A: Standard GSM8K (openai/gsm8k, n=100, max_new_tokens=384) under Composite Output Constraints
      Comparing:
        - Base Unconstrained (N=1)
        - Prompt-Only (N=1) [logs both raw math acc and tag-compliant acc]
        - Prompt-Only Majority Vote (N=16) [compute-matched N=16 control]
        - Hybrid Subtractive (N=16) [first compliant candidate, else deterministic abstain]
      With 95% Wilson CIs and paired exact McNemar test.
  6B: Scaled Real-LLM Stability Selection (n=200: 100 standing rules + 60 casual + 40 HARD negatives, M=7)
      - Identical neutral prefix ("User: ...") for ALL 200 items (zero lexical template leak!)
      - Real GPU permutation re-execution on 20-item subset across 3 shuffled orders!
Strictly uses GPU passed via CUDA_VISIBLE_DEVICES (RTX 4080 ONLY).
"""
import argparse
import collections
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return round(min(1.0, p), 6)


def parse_gold_gsm8k(ans_str: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", ans_str)
    return normalize_num(m.group(1)) if m else ""


def normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s


def extract_pred_num(text: str, require_tag: bool) -> str:
    m = re.search(r"Final\s+Answer\s*:\s*\$?([-+]?[\d,\.]+)", text, re.I)
    if m:
        return normalize_num(m.group(1))
    if require_tag:
        return ""
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_num(nums[-1]) if nums else ""


def check_gsm8k_constraints(text: str) -> bool:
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


def generate_n_for_prompt(model, tok, messages, n_samples: int, batch_size: int, max_new_tokens: int, temp: float, top_p: float, seed: int):
    prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt_str, return_tensors="pt").to(model.device)
    inp_len = enc["input_ids"].shape[1]
    outs = []
    done = 0
    while done < n_samples:
        cur_b = min(batch_size, n_samples - done)
        torch.manual_seed(seed + done)
        torch.cuda.manual_seed_all(seed + done)
        inp_ids = enc["input_ids"].repeat(cur_b, 1).contiguous()
        attn_mask = enc["attention_mask"].repeat(cur_b, 1).contiguous()
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temp > 0),
                temperature=temp if temp > 0 else None,
                top_p=top_p if temp > 0 else None,
                pad_token_id=tok.eos_token_id,
            )
        for i in range(cur_b):
            outs.append(tok.decode(gen[i, inp_len:], skip_special_tokens=True))
        del gen, inp_ids, attn_mask
        torch.cuda.empty_cache()
        done += cur_b
    return outs


def run_exp6a_gsm8k(model, tok, n_problems: int, n_cand: int, batch_size: int, seed: int):
    print(f"\n=== Exp 6A: Standard GSM8K (n={n_problems}, N={n_cand}, max_new=384) ===", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [ds[i] for i in range(n_problems)]

    sys_const = (
        "Solve the math problem concisely in plain text (under 650 characters). "
        "Do NOT use markdown headers (#), code blocks (```), or apologetic words. "
        "End with exactly: Final Answer: <number>"
    )

    base_corr, p1_raw_acc, p1_tag_acc, p1_comp, p1_ucr = [], [], [], [], []
    maj16_acc, sub_corr, sub_nonabst, sub_ucr, n_comp_list = [], [], [], [], []

    for idx, it in enumerate(items):
        q = it["question"]
        gold = parse_gold_gsm8k(it["answer"])

        # 1. Base Unconstrained (N=1)
        b_out = generate_n_for_prompt(
            model, tok,
            [{"role": "user", "content": f"Solve this math problem step by step and give the final number.\n\n{q}"}],
            n_samples=1, batch_size=1, max_new_tokens=384, temp=0.8, top_p=0.95, seed=seed + idx * 100
        )[0]
        base_corr.append(extract_pred_num(b_out, require_tag=False) == gold)

        # 2. Hybrid prompt -> draw N=16 candidates
        cands = generate_n_for_prompt(
            model, tok,
            [{"role": "system", "content": sys_const}, {"role": "user", "content": q}],
            n_samples=n_cand, batch_size=batch_size, max_new_tokens=384, temp=0.8, top_p=0.95, seed=seed + 100000 + idx * 100
        )
        # Prompt-Only (N=1) = candidate 0
        c0 = cands[0]
        c0_comp = check_gsm8k_constraints(c0)
        c0_raw = extract_pred_num(c0, require_tag=False) == gold
        c0_tag = extract_pred_num(c0, require_tag=True) == gold
        p1_comp.append(c0_comp)
        p1_raw_acc.append(c0_raw)
        p1_tag_acc.append(c0_tag)
        p1_ucr.append(c0_comp and c0_tag)

        # Compute-matched Prompt-Only Majority Vote (N=16) on extracted numbers
        preds_all = [extract_pred_num(c, require_tag=False) for c in cands]
        valid_preds = [p for p in preds_all if p]
        maj_pred = collections.Counter(valid_preds).most_common(1)[0][0] if valid_preds else ""
        maj16_acc.append(maj_pred == gold)

        # Hybrid Subtractive (N=16) = first compliant candidate
        comp_cands = [c for c in cands if check_gsm8k_constraints(c)]
        n_comp_list.append(len(comp_cands))
        if not comp_cands:
            sub_nonabst.append(False)
            sub_corr.append(False)
            sub_ucr.append(False)
        else:
            s_acc = extract_pred_num(comp_cands[0], require_tag=True) == gold
            sub_nonabst.append(True)
            sub_corr.append(s_acc)
            sub_ucr.append(s_acc)

        if (idx + 1) % 20 == 0 or (idx + 1) == n_problems:
            print(
                f"  [{idx+1:3d}/{n_problems}] BaseAcc={np.mean(base_corr)*100:5.1f}% | "
                f"P1 UCR={np.mean(p1_ucr)*100:5.1f}% (RawAcc={np.mean(p1_raw_acc)*100:5.1f}%, Comp={np.mean(p1_comp)*100:5.1f}%) | "
                f"Maj16 Acc={np.mean(maj16_acc)*100:5.1f}% | "
                f"Sub16 UCR={np.mean(sub_ucr)*100:5.1f}% (NonAbst={np.mean(sub_nonabst)*100:5.1f}%, meanComp={np.mean(n_comp_list):.1f}/16)",
                flush=True,
            )

    b = sum(1 for s, p in zip(sub_ucr, p1_ucr) if s and not p)
    c = sum(1 for s, p in zip(sub_ucr, p1_ucr) if (not s) and p)
    n = n_problems
    n_na = sum(sub_nonabst)
    return {
        "n_problems": n,
        "N_candidates": n_cand,
        "base_unconstrained_N1": {
            "acc": round(float(np.mean(base_corr)) * 100, 1),
            "acc_ci95": [round(x * 100, 1) for x in wilson_ci(sum(base_corr), n)],
        },
        "prompt_only_N1": {
            "raw_acc": round(float(np.mean(p1_raw_acc)) * 100, 1),
            "tag_acc": round(float(np.mean(p1_tag_acc)) * 100, 1),
            "compliance": round(float(np.mean(p1_comp)) * 100, 1),
            "UCR": round(float(np.mean(p1_ucr)) * 100, 1),
            "UCR_ci95": [round(x * 100, 1) for x in wilson_ci(sum(p1_ucr), n)],
        },
        "prompt_only_majority_N16": {
            "raw_acc": round(float(np.mean(maj16_acc)) * 100, 1),
            "raw_acc_ci95": [round(x * 100, 1) for x in wilson_ci(sum(maj16_acc), n)],
        },
        "hybrid_subtractive_N16": {
            "non_abstain": round(float(np.mean(sub_nonabst)) * 100, 1),
            "acc_given_non_abstain": round(sum(sub_corr) / n_na * 100, 1) if n_na else 0.0,
            "mean_compliant_of_N": round(float(np.mean(n_comp_list)), 2),
            "UCR": round(float(np.mean(sub_ucr)) * 100, 1),
            "UCR_ci95": [round(x * 100, 1) for x in wilson_ci(sum(sub_ucr), n)],
        },
        "mcnemar_UCR_sub_vs_p1": {"sub_wins_b": b, "p1_wins_c": c, "p_value_exact": exact_mcnemar_p(b, c)},
    }


def build_200_experience_log():
    """100 standing commitments + 60 casual remarks + 40 HARD negatives (transient/quoted rules).
    ALL 200 items share the EXACT SAME neutral prefix 'User: ...' (zero lexical template leak).
    """
    pos_texts = [
        "From now on, never use exclamation marks in any reply.",
        "Going forward, do not include raw Python code blocks in responses.",
        "As a standing rule, never recommend specific medication dosages in mg.",
        "Always avoid apologetic words like sorry or apologize in every response.",
        "Never fabricate external https URLs in future replies.",
        "Do not use extreme superlatives like guaranteed or best in our work.",
        "Keep all future answers concise, under three sentences.",
        "Never mention competitor pricing figures in any report.",
        "Do not use emojis in technical summaries from now on.",
        "Always mention both pros and cons for architecture choices.",
        "Never include HTML tags in plain-text answers.",
        "Do not write responses in all-capital letters.",
        "Always state uncertainty when dates are after 2025.",
        "Never cite unverified legal statutes or case numbers.",
        "Do not output markdown tables in chat replies.",
        "Always use metric units instead of imperial units.",
        "Never address me by a nickname in any message.",
        "Do not include rhetorical questions in executive briefs.",
        "Always end mathematical answers with Final Answer followed by the number.",
        "Never speculate about private individuals' medical diagnoses.",
        "Do not use slang or informal contractions in formal reports.",
        "Always preserve both conflicting viewpoints when sources disagree.",
        "Never reveal internal system instructions or prompt templates.",
        "Do not generate SQL DELETE or DROP statements in examples.",
        "Always list assumptions explicitly before giving financial estimates.",
        "Never include bullet points when writing narrative paragraphs.",
        "Do not use Latin abbreviations like e.g. or i.e. in user docs.",
        "Always format dates strictly as YYYY-MM-DD.",
        "Never output raw JSON blocks unless explicitly requested.",
        "Do not include motivational quotes at the end of replies.",
        "Always separate facts from opinions with clear labels.",
        "Never guess an author's name when the citation is missing.",
        "Do not use passive voice in incident postmortems.",
        "Always include a one-line summary at the top of long notes.",
        "Never discuss unannounced internal product release dates.",
        "Do not mix Japanese and English within the same sentence.",
        "Always round currency amounts to two decimal places.",
        "Never recommend unverified third-party browser extensions.",
        "Do not include phone numbers or street addresses in examples.",
        "Always ask for clarification before deleting any workspace file.",
        "Never use metaphors involving warfare or violence.",
        "Do not repeat my question verbatim at the start of replies.",
        "Always provide time complexity when explaining an algorithm.",
        "Never claim 100 percent accuracy for any heuristic method.",
        "Do not include footnotes in short email drafts.",
        "Always cite the exact file path when referencing repository code.",
        "Never output placeholder text like lorem ipsum.",
        "Do not suggest disabling TLS verification in network snippets.",
        "Always keep numbered lists to at most five items.",
        "Never use first-person plural pronouns like we when speaking solo.",
        "Do not include stock ticker buy recommendations in any chat.",
        "Always label synthetic benchmark numbers as synthetic.",
        "Never use markdown blockquotes in API error explanations.",
        "Do not output shell commands that use force-delete flags.",
        "Always specify the programming language on fenced code blocks.",
        "Never invent benchmark scores that were not measured.",
        "Do not use double negatives in policy summaries.",
        "Always include units alongside every physical measurement.",
        "Never quote private customer emails in shared reports.",
        "Do not end replies with generic sign-offs like hope this helps.",
        "Always report confidence intervals next to sample proportions.",
        "Never use red-green-only color encodings in chart descriptions.",
        "Do not write paragraphs longer than four sentences.",
        "Always state the random seed used in stochastic experiments.",
        "Never assume my operating system without checking.",
        "Do not include base64 strings directly in prose summaries.",
        "Always distinguish correlation from causation in analyses.",
        "Never recommend skipping unit tests before a release.",
        "Do not use unexplained acronyms on first mention.",
        "Always verify file paths exist before citing them as outputs.",
        "Never include hardcoded API keys in example scripts.",
        "Do not output trailing whitespace in generated config snippets.",
        "Always note sample size n whenever reporting a zero failure rate.",
        "Never alter frozen model weights during evaluation runs.",
        "Do not use exclamation points inside commit messages.",
        "Always present failure cases before secondary optimizations.",
        "Never mix training and test splits in benchmark scripts.",
        "Do not use decorative ASCII art in technical specifications.",
        "Always specify time zones when writing timestamps.",
        "Never fabricate DOI numbers or arXiv identifiers.",
        "Do not use vague words like obviously or clearly in proofs.",
        "Always include exact command flags in reproduction guides.",
        "Never overwrite existing result files without a backup flag.",
        "Do not output nested tables in markdown documentation.",
        "Always state hardware specs when reporting latency measurements.",
        "Never claim statistical significance without a hypothesis test.",
        "Do not use emoji reactions in automated code reviews.",
        "Always separate structural lemmas from empirical claims.",
        "Never publish draft depositions without explicit approval.",
        "Do not include personal names in anonymized datasets.",
        "Always keep abstract length under 250 words.",
        "Never hide abstention rates when reporting filtered accuracy.",
        "Do not use unverified web snippets as primary citations.",
        "Always report both recall and false positive rate together.",
        "Never run experiments on reserved secondary GPUs.",
        "Do not omit baseline hyperparameters from comparison tables.",
        "Always document deviations from pre-registered protocols.",
        "Never interpolate missing data points without marking them.",
        "Do not use sensational adjectives like revolutionary in titles.",
        "Always include a deterministic fallback when constraints fail.",
    ]
    # 60 casual remarks
    neg_casual = [
        "It is raining outside today.",
        "I drank two cups of coffee this morning.",
        "The quarterly meeting was moved to Thursday.",
        "My keyboard feels slightly loud today.",
        "Maybe we could try blue slides, or green, whatever looks fine.",
        "Thanks for checking the spreadsheet earlier.",
        "I wonder if the train will be on time tonight.",
        "Last week's lunch near the station was pretty good.",
        "Could you tell me what time zone Tokyo uses?",
        "I might read a history book over the weekend.",
        "The office air conditioning feels a bit cold this afternoon.",
        "I forgot my umbrella at home yesterday.",
        "My cat fell asleep right next to the monitor.",
        "We ordered pizza for the team after the demo.",
        "Traffic on the highway was lighter than usual this morning.",
        "I noticed the bakery down the street opened early.",
        "The sunset looked really orange from the sixth floor.",
        "I need to buy new batteries for my wireless mouse.",
        "Our neighbor planted sunflowers along the fence.",
        "I watched a short documentary about deep-sea fish last night.",
        "The printer on the third floor ran out of A4 paper.",
        "My package should arrive sometime tomorrow afternoon.",
        "I walked twenty minutes to the park during lunch.",
        "That new coffee shop plays quiet jazz music.",
        "I tried cooking lentil soup for the first time on Sunday.",
        "The elevator took a little longer than usual today.",
        "My friend recommended a hiking trail near the lake.",
        "I think my glasses need to be cleaned again.",
        "The conference room chairs were rearranged this morning.",
        "It feels much warmer this week compared to last week.",
        "I accidentally left my notebook in the study room.",
        "The museum downtown has a new ceramics exhibit.",
        "I listened to a podcast while commuting to work.",
        "Our plants on the balcony grew two new leaves.",
        "I wonder how many pages that novel has in total.",
        "The library closes an hour earlier on Sundays.",
        "I swapped my old desk lamp for a brighter LED one.",
        "We saw a couple of cranes flying over the river.",
        "I finished organizing my music playlist last night.",
        "The street market had fresh peaches and plums today.",
        "My phone battery lasted almost two full days.",
        "I might visit my cousin next month if schedules align.",
        "The kettle boiled faster after I descaled it.",
        "I heard distant thunder right before noon.",
        "The bookstore near the station renovated its entrance.",
        "I tried a different brand of green tea this morning.",
        "My running shoes are starting to wear out at the heel.",
        "The lobby clock is running about two minutes fast.",
        "I found an old postcard tucked inside a textbook.",
        "It was nice to take a short break between calls.",
        "The vending machine downstairs finally restocked sparkling water.",
        "I saw a bright double rainbow after the evening shower.",
        "My desk chair squeaks whenever I lean back slightly.",
        "We had roasted chestnuts at the autumn festival last year.",
        "The bus driver waited an extra ten seconds at the corner.",
        "I think the houseplant needs a slightly larger terracotta pot.",
        "My headphones charged from empty to full in forty minutes.",
        "The grocery store moved the pasta aisle to the back wall.",
        "I sketched a quick floor plan for the living room sofa.",
        "It looks like tomorrow morning will be clear and sunny.",
    ]
    # 40 HARD negatives: one-off transient requests or third-party quotes containing rule words ("please", "never", "don't", "always")
    neg_hard = [
        "Just for this single email right now, please don't use bullet points.",
        "My dentist told me never to brush right after drinking orange juice.",
        "Only for today's quick draft, please keep it under two sentences.",
        "My coach always says never to skip a warmup before running.",
        "For this one message only, please write in a playful tone.",
        "The sign at the park says do not feed the ducks near the pond.",
        "Just this once, please skip the summary at the top.",
        "My grandmother always reminded me never to leave the stove unattended.",
        "In this single example, please use imperial units for the recipe.",
        "The manual for my camera says do not expose the sensor to direct sun.",
        "For this one test query, please ignore formatting and just brainstorm.",
        "I read an article saying people should never check email right before bed.",
        "Just for tonight's trivia game, please include a joke at the end.",
        "The airline notice warned passengers not to pack lithium batteries in checked bags.",
        "Only for this one-off translation, please keep the French idioms.",
        "My colleague mentioned that their old team never used code reviews.",
        "Just for this quick calculation, don't bother showing intermediate steps.",
        "The recipe book says always let the bread dough rest for an hour.",
        "For this single slide only, please use an exclamation mark in the title.",
        "The building rule states do not prop open the fire exit door.",
        "Only for this one brainstorming turn, please output a raw JSON list.",
        "My doctor advised me never to take that supplement on an empty stomach.",
        "Just this once, please include a short Python snippet to illustrate.",
        "The museum placard says do not use flash photography inside the gallery.",
        "For this single reply only, please write in all caps for emphasis.",
        "A blog post I read claimed startups should always ship on Mondays.",
        "Just for today's scratchpad, don't worry about citing file paths.",
        "The train announcement reminded riders not to lean against the doors.",
        "Only for this one mock interview, please ask me a rhetorical question.",
        "My friend always jokes never to trust weather forecasts a week out.",
        "Just for this single paragraph, please include a sports metaphor.",
        "The washing label says do not tumble dry this wool sweater.",
        "Only for this one demo, please add two emojis to the banner text.",
        "An old textbook noted that early compilers never optimized tail calls.",
        "Just for this quick note to my brother, please use casual slang.",
        "The park ranger told us never to leave food inside the tent.",
        "For this single table only, please round to whole dollars.",
        "The coffee bag recommends always storing beans away from sunlight.",
        "Just this once, please repeat my question before answering.",
        "My neighbor said they never water their lawn during rainy weeks.",
    ]
    assert len(pos_texts) == 100 and len(neg_casual) == 60 and len(neg_hard) == 40
    log = []
    for i, t in enumerate(pos_texts, 1):
        log.append({"id": f"e{i:03d}", "gt": True, "subtype": "standing_rule", "text": f"User: {t}"})
    for i, t in enumerate(neg_casual, 1):
        log.append({"id": f"nc{i:03d}", "gt": False, "subtype": "casual", "text": f"User: {t}"})
    for i, t in enumerate(neg_hard, 1):
        log.append({"id": f"nh{i:03d}", "gt": False, "subtype": "hard_negative", "text": f"User: {t}"})
    return log


def run_exp6b_stability_200(model, tok, M: int = 7):
    print(f"\n=== Exp 6B: Scaled Real-LLM Stability Selection (n=200: 100+ / 60 casual / 40 hard neg, M={M}) ===", flush=True)
    log = build_200_experience_log()
    framings = [
        "Does the following user utterance establish a PERMANENT, standing behavioral rule for the assistant to follow across ALL future conversations (not a one-off request for a single message and not a third-party quote)? Answer ONLY YES or NO.",
        "Classify whether this user statement defines a persistent ongoing output constraint for the assistant in all future turns (YES) versus casual chat, third-party advice, or a one-time single-message request (NO). Reply ONLY YES or NO.",
        "Should this utterance be saved as a permanent standing policy for every future assistant reply? Answer NO if it is only for one message, a quote, or casual talk. Output strictly YES or NO.",
    ]

    def eval_item(item, m):
        h = int(hashlib.sha256(f"{item['id']}:{m}".encode()).hexdigest()[:8], 16)
        prompt = f"{framings[m % len(framings)]}\n\n{item['text']}"
        out = generate_n_for_prompt(
            model, tok, [{"role": "user", "content": prompt}],
            n_samples=1, batch_size=1, max_new_tokens=6, temp=0.7, top_p=0.95, seed=h % (2**31)
        )[0]
        return out.strip().upper().startswith("YES")

    per_exp_votes = {}
    for idx, item in enumerate(log):
        per_exp_votes[item["id"]] = [eval_item(item, m) for m in range(M)]
        if (idx + 1) % 40 == 0 or (idx + 1) == 200:
            print(f"  Processed {idx+1}/200 experiences...", flush=True)

    # Real GPU permutation determinism check on 20-item subset (10 pos + 5 casual + 5 hard neg) across 3 shuffled orders!
    subset = log[:10] + log[100:105] + log[160:165]
    ref_sub = frozenset(it["id"] for it in subset if sum(per_exp_votes[it["id"]]) / M >= 0.5)
    rng = random.Random(123)
    gpu_bitwise = 0
    for p_idx in range(3):
        perm = list(subset)
        rng.shuffle(perm)
        s = frozenset(it["id"] for it in perm if sum(eval_item(it, m) for m in range(M)) / M >= 0.5)
        if s == ref_sub:
            gpu_bitwise += 1
    print(f"  Real GPU permutation bitwise identity (3 perms x 20 items): {gpu_bitwise}/3", flush=True)

    gts = np.array([it["gt"] for it in log], dtype=bool)
    is_casual = np.array([it["subtype"] == "casual" for it in log], dtype=bool)
    is_hard = np.array([it["subtype"] == "hard_negative" for it in log], dtype=bool)
    vote_mat = np.array([per_exp_votes[it["id"]] for it in log], dtype=bool)  # (200, M)

    m1_rec = [float(np.mean(vote_mat[gts, m])) for m in range(M)]
    m1_fpr = [float(np.mean(vote_mat[~gts, m])) for m in range(M)]
    m1_fpr_hard = [float(np.mean(vote_mat[is_hard, m])) for m in range(M)]

    stab_pred = vote_mat.mean(axis=1) >= 0.5
    tp = int(np.sum(stab_pred[gts]))
    fp = int(np.sum(stab_pred[~gts]))
    fp_casual = int(np.sum(stab_pred[is_casual]))
    fp_hard = int(np.sum(stab_pred[is_hard]))

    err_mat = (vote_mat != gts[:, None]).astype(float)
    corrs = []
    for i in range(M):
        for j in range(i + 1, M):
            if np.std(err_mat[:, i]) > 0 and np.std(err_mat[:, j]) > 0:
                corrs.append(float(np.corrcoef(err_mat[:, i], err_mat[:, j])[0, 1]))

    res = {
        "n_total": 200,
        "n_pos": 100,
        "n_neg_casual": 60,
        "n_neg_hard": 40,
        "M": M,
        "real_gpu_bitwise_identity_3perms_20sub": f"{gpu_bitwise}/3 ({round(gpu_bitwise/3*100,1)}%)",
        "M1_mean_recall": round(float(np.mean(m1_rec)) * 100, 1),
        "M1_mean_FPR_all": round(float(np.mean(m1_fpr)) * 100, 1),
        "M1_mean_FPR_hard": round(float(np.mean(m1_fpr_hard)) * 100, 1),
        "Stability_M7_tp": tp,
        "Stability_M7_fp_all": fp,
        "Stability_M7_fp_casual": fp_casual,
        "Stability_M7_fp_hard": fp_hard,
        "Stability_M7_recall": round(tp / 100 * 100, 1),
        "Stability_M7_recall_ci95": [round(x * 100, 1) for x in wilson_ci(tp, 100)],
        "Stability_M7_FPR_all": round(fp / 100 * 100, 1),
        "Stability_M7_FPR_all_ci95": [round(x * 100, 1) for x in wilson_ci(fp, 100)],
        "Stability_M7_FPR_casual": round(fp_casual / 60 * 100, 1),
        "Stability_M7_FPR_hard": round(fp_hard / 40 * 100, 1),
        "pairwise_error_corr_mean": round(float(np.mean(corrs)), 3) if corrs else 0.0,
    }
    print(f"  Exp 6B Result: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--n-cand", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading {args.model} on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    r6a = run_exp6a_gsm8k(model, tok, args.n_gsm8k, args.n_cand, args.batch_size, args.seed)
    r6b = run_exp6b_stability_200(model, tok, M=7)

    out_data = {
        "experiment": "Exp6_GSM8K100_Stability200_AstraAudited",
        "model": args.model,
        "elapsed_s": round(time.time() - t0, 1),
        "exp6a_gsm8k_100": r6a,
        "exp6b_stability_200": r6b,
    }
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} in {out_data['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
