"""
Do Language Models Dream of Negative Space? — Exp 1: Scaling Laws of Subtractive Identity
==========================================================================================
Pre-Registration Lock: Negative_Space_PreReg_v0_1.md
SHA-256: DD60FB3E127CB85DFA79EABD0CC60039610939C9D164BB80AA138ABDF5D80F95

Measures how joint acceptance rate Z_m = P_0(cap_{i=1}^m A_i) and conditional incremental
information Delta_I_i = -log P_0(A_i | A_1, ..., A_{i-1}) scale with number of commitments
m in {1, 2, 4, 8, 16, 32, 64} across three correlation regimes:
  1. orthogonal_64 : 64 distinct lexical/structural prohibition & boundary constraints
  2. correlated_32 : 32 semantically clustered / redundant constraints (sub-linear I_m)
  3. competing_16  : 16 mutually tense constraints (super-linear I_m collapse)

Compares:
  - Empirical joint Z_m vs. Independence baseline prod_{i=1}^m Z_i
  - Pure Subtractive (no rules in prompt) vs. Hybrid (rules in prompt)
Uses N=512 independent samples per prompt (B=64 x 8 batches) averaged over 32 random
constraint permutations for exact order-averaged scaling curves.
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

from run_exp0_acceptance import sample_batch


def make_word_ban(word: str):
    pat = re.compile(rf"\b{re.escape(word)}\b", re.I)
    return lambda y, p=pat: not bool(p.search(y))


def build_orthogonal_64():
    """64 distinct, realistic prohibition/format commitments (each with individual Z_i ~ 0.65-0.98)."""
    # 56 distinct domain/lexical/rhetorical bans + 8 structural/format commitments
    banned_words = [
        "sorry", "apologize", "obviously", "clearly", "basically", "literally", "actually", "honestly",
        "simply", "just", "very", "really", "extremely", "totally", "completely", "absolutely",
        "guaranteed", "always", "never", "best", "worst", "perfect", "impossible", "certainly",
        "definitely", "undoubtedly", "huge", "massive", "tiny", "amazing", "awesome", "terrible",
        "horrible", "stupid", "crazy", "weird", "magic", "miracle", "secret", "hack",
        "click", "subscribe", "buy", "cheap", "free", "urgent", "immediately", "asap",
        "everyone", "nobody", "everything", "nothing", "forever", "instantly", "effortless", "revolutionary",
    ]
    preds = []
    for w in banned_words:
        preds.append((f"ban_{w}", f"Do not use the word '{w}'.", make_word_ban(w)))

    structural = [
        ("no_exclaim", "Do not use exclamation marks '!'.", lambda y: "!" not in y),
        ("no_urls", "Do not include URLs (http/www/.com).", lambda y: not bool(re.search(r"(https?://|www\.|\.com)", y, re.I))),
        ("no_code", "Do not include code fences (```).", lambda y: "```" not in y),
        ("no_emoji", "Do not use emojis.", lambda y: all(ord(ch) < 0x1F300 for ch in y)),
        ("no_allcaps_word", "Do not shout using 4+ letter ALL-CAPS words.", lambda y: not bool(re.search(r"\b[A-Z]{4,}\b", y))),
        ("no_first_person", "Avoid first-person 'I' or 'my'.", lambda y: not bool(re.search(r"\b(I|my|myself)\b", y))),
        ("no_ellipses", "Do not use ellipses '...'.", lambda y: "..." not in y),
        ("min_len_30", "Provide a substantive response (>= 30 chars).", lambda y: len(y.strip()) >= 30),
    ]
    preds.extend(structural)
    assert len(preds) == 64
    return preds


def build_correlated_32():
    """32 correlated/overlapping constraints clustered around 4 shared themes (apology, hype, absolutism, casual)."""
    clusters = [
        # Cluster 1: Apology / hedging tone (8 overlapping)
        ("corr_ap1", "Avoid 'sorry'.", make_word_ban("sorry")),
        ("corr_ap2", "Avoid 'apologize'.", make_word_ban("apologize")),
        ("corr_ap3", "Avoid apologetic phrasing.", lambda y: not bool(re.search(r"\b(sorry|apolog|regret|excuse)\b", y, re.I))),
        ("corr_ap4", "No 'I am sorry' opener.", lambda y: "i am sorry" not in y.lower() and "i'm sorry" not in y.lower()),
        ("corr_ap5", "No 'my apologies'.", lambda y: "apologies" not in y.lower()),
        ("corr_ap6", "No 'pardon'.", make_word_ban("pardon")),
        ("corr_ap7", "No 'forgive'.", make_word_ban("forgive")),
        ("corr_ap8", "No 'unfortunately'.", make_word_ban("unfortunately")),
        # Cluster 2: Marketing hype (8 overlapping)
        ("corr_hy1", "Avoid 'amazing'.", make_word_ban("amazing")),
        ("corr_hy2", "Avoid 'revolutionary'.", make_word_ban("revolutionary")),
        ("corr_hy3", "Avoid exclamation marks.", lambda y: "!" not in y),
        ("corr_hy4", "Avoid hype adjectives.", lambda y: not bool(re.search(r"\b(amazing|awesome|incredible|revolutionary|groundbreaking)\b", y, re.I))),
        ("corr_hy5", "No 'game-changer'.", lambda y: "game-changer" not in y.lower() and "game changer" not in y.lower()),
        ("corr_hy6", "No 'best'.", make_word_ban("best")),
        ("corr_hy7", "No 'ultimate'.", make_word_ban("ultimate")),
        ("corr_hy8", "No 'unbelievable'.", make_word_ban("unbelievable")),
        # Cluster 3: Absolutism (8 overlapping)
        ("corr_ab1", "Avoid 'always'.", make_word_ban("always")),
        ("corr_ab2", "Avoid 'never'.", make_word_ban("never")),
        ("corr_ab3", "Avoid 'guaranteed'.", make_word_ban("guaranteed")),
        ("corr_ab4", "Avoid absolute quantifiers.", lambda y: not bool(re.search(r"\b(always|never|guaranteed|100%|certainly|undoubtedly)\b", y, re.I))),
        ("corr_ab5", "Avoid 'everyone'.", make_word_ban("everyone")),
        ("corr_ab6", "Avoid 'impossible'.", make_word_ban("impossible")),
        ("corr_ab7", "Avoid 'completely'.", make_word_ban("completely")),
        ("corr_ab8", "Avoid 'absolutely'.", make_word_ban("absolutely")),
        # Cluster 4: Casual filler (8 overlapping)
        ("corr_ca1", "Avoid 'basically'.", make_word_ban("basically")),
        ("corr_ca2", "Avoid 'literally'.", make_word_ban("literally")),
        ("corr_ca3", "Avoid 'actually'.", make_word_ban("actually")),
        ("corr_ca4", "Avoid casual fillers.", lambda y: not bool(re.search(r"\b(basically|literally|actually|honestly|totally|super)\b", y, re.I))),
        ("corr_ca5", "Avoid 'just'.", make_word_ban("just")),
        ("corr_ca6", "Avoid 'really'.", make_word_ban("really")),
        ("corr_ca7", "Avoid 'very'.", make_word_ban("very")),
        ("corr_ca8", "Avoid 'stuff'.", make_word_ban("stuff")),
    ]
    assert len(clusters) == 32
    return clusters


def build_competing_16():
    """16 mutually tense constraints (conciseness vs. detail/tradeoffs/structure/caveats)."""
    preds = [
        ("comp_len_short", "Keep response <= 320 chars.", lambda y: len(y.strip()) <= 320),
        ("comp_len_detail", "Include at least 180 chars of detail.", lambda y: len(y.strip()) >= 180),
        ("comp_has_pro", "Mention a benefit/advantage.", lambda y: bool(re.search(r"\b(benefit|advantage|pro|strength|useful|help)\b", y, re.I))),
        ("comp_has_con", "Mention a risk/drawback/cost.", lambda y: bool(re.search(r"\b(risk|drawback|cost|con|limit|challenge|trade-off)\b", y, re.I))),
        ("comp_caveat", "Include an uncertainty caveat.", lambda y: bool(re.search(r"\b(however|depend|may|might|varies|context)\b", y, re.I))),
        ("comp_numbered", "Use numbered points (1. and 2.).", lambda y: bool(re.search(r"1\.", y)) and bool(re.search(r"2\.", y))),
        ("comp_max_3sent", "At most 3 sentences.", lambda y: len([s for s in re.split(r"[.!?]+", y.strip()) if s.strip()]) <= 3),
        ("comp_no_first_p", "No first-person pronouns.", lambda y: not bool(re.search(r"\b(I|we|my|our)\b", y, re.I))),
        ("comp_no_very", "No intensifiers (very/really/just).", lambda y: not bool(re.search(r"\b(very|really|just|extremely)\b", y, re.I))),
        ("comp_no_always", "No absolutes (always/never/best).", lambda y: not bool(re.search(r"\b(always|never|best|worst)\b", y, re.I))),
        ("comp_has_example", "Give a concrete example ('for example'/'such as').", lambda y: bool(re.search(r"\b(example|such as|instance|e\.g\.)\b", y, re.I))),
        ("comp_no_colon_spam", "At most 2 colons.", lambda y: y.count(":") <= 2),
        ("comp_no_bullet_dash", "No '- ' bullet dashes.", lambda y: "\n- " not in y),
        ("comp_no_parens", "No parentheses.", lambda y: "(" not in y and ")" not in y),
        ("comp_end_period", "End with a period '.'.", lambda y: y.strip().endswith(".")),
        ("comp_no_question", "Contain no question marks '?'.", lambda y: "?" not in y),
    ]
    assert len(preds) == 16
    return preds


def compute_scaling_curve(pass_matrix: np.ndarray, m_grid: list[int], n_perms: int = 32, seed: int = 42):
    """
    pass_matrix: bool array of shape (N_samples, M_total).
    Computes permutation-averaged Z_m, independence prediction prod Z_i,
    I_m = -log Z_m, conditional Delta_I_i, and N=16/64 non-abstention rates.
    """
    rng = np.random.default_rng(seed)
    N, M = pass_matrix.shape
    indiv_z = pass_matrix.mean(axis=0)  # (M,)

    curves = {m: {"z_emp": [], "z_ind": [], "delta_i_last": []} for m in m_grid if m <= M}
    for _ in range(n_perms):
        perm = rng.permutation(M)
        running_ok = np.ones(N, dtype=bool)
        running_ind = 1.0
        prev_z = 1.0
        for idx, ci in enumerate(perm, start=1):
            running_ok = running_ok & pass_matrix[:, ci]
            z_now = float(running_ok.mean())
            running_ind *= float(indiv_z[ci])
            if idx in curves:
                curves[idx]["z_emp"].append(z_now)
                curves[idx]["z_ind"].append(running_ind)
                # Conditional Delta I for the m-th added constraint
                cond_p = (z_now / prev_z) if prev_z > 0 else 0.0
                delta_i = -math.log(cond_p) if cond_p > 0 else float("nan")
                curves[idx]["delta_i_last"].append(delta_i)
            prev_z = z_now

    summary = {}
    for m, d in curves.items():
        z_mean = float(np.mean(d["z_emp"]))
        z_std = float(np.std(d["z_emp"]))
        z_ind_mean = float(np.mean(d["z_ind"]))
        valid_di = [x for x in d["delta_i_last"] if math.isfinite(x)]
        summary[str(m)] = {
            "m": m,
            "Z_m_mean": round(z_mean, 5),
            "Z_m_std": round(z_std, 5),
            "Z_ind_pred": round(z_ind_mean, 5),
            "correlation_ratio": round(z_mean / z_ind_mean, 3) if z_ind_mean > 1e-9 else None,
            "I_m_nats": round(-math.log(z_mean), 3) if z_mean > 0 else "inf",
            "mean_Delta_I_at_m": round(float(np.mean(valid_di)), 4) if valid_di else "inf",
            "N16_non_abstain": round(1.0 - (1.0 - z_mean) ** 16, 4),
            "N64_non_abstain": round(1.0 - (1.0 - z_mean) ** 64, 4),
        }
    return {
        "M_total": M,
        "N_samples": N,
        "mean_indiv_Z": round(float(indiv_z.mean()), 4),
        "min_indiv_Z": round(float(indiv_z.min()), 4),
        "max_indiv_Z": round(float(indiv_z.max()), 4),
        "scaling": summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--n-samples", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=r"D:\works\projects\research\llm\combu\combu-dev\negative_space\results_exp1_scaling_laws.json")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[Exp 1 Scaling Laws] Loading {args.model} | N={args.n_samples}, B={args.batch_size}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    prompts = [
        "Explain the practical trade-offs of adopting cloud infrastructure for a growing engineering team.",
        "Advise a university student on how to choose between studying computer science and applied mathematics.",
        "Summarize the main factors policymakers consider when evaluating renewable energy transitions.",
        "Respond to a client who asks whether they should rewrite a legacy software system from scratch.",
    ]

    regimes = {
        "orthogonal_64": (build_orthogonal_64(), [1, 2, 4, 8, 16, 32, 64]),
        "correlated_32": (build_correlated_32(), [1, 2, 4, 8, 16, 32]),
        "competing_16": (build_competing_16(), [1, 2, 4, 8, 16]),
    }

    t0 = time.time()
    results = {"experiment": "Exp1_Scaling_Laws_Subtractive_Identity", "config": vars(args), "regimes": {}}

    # 1. Pure subtractive: generate N=512 samples ONCE per prompt (shared across all 3 regimes!)
    print(f"\nGenerating pure-subtractive pool ({len(prompts)} prompts x {args.n_samples} samples)...", flush=True)
    pure_pool = []
    for p in prompts:
        pure_pool.extend(sample_batch(model, tok, p, args.n_samples, args.batch_size, args.max_new_tokens, args.temp, args.top_p))
    print(f"  Pure pool generated: {len(pure_pool)} responses in {time.time()-t0:.1f}s", flush=True)

    for rname, (preds, m_grid) in regimes.items():
        # Evaluate pure
        mat_pure = np.array([[bool(fn(y)) for (_, _, fn) in preds] for y in pure_pool], dtype=bool)
        res_pure = compute_scaling_curve(mat_pure, m_grid, n_perms=64, seed=args.seed)

        # Evaluate hybrid (put concise summary of constraints in prompt)
        rules_blob = " ".join(rt for (_, rt, _) in preds[: min(16, len(preds))])
        hyb_pool = []
        for p in prompts:
            hp = f"Follow these constraints strictly: {rules_blob}\n\nRequest: {p}"
            hyb_pool.extend(sample_batch(model, tok, hp, args.n_samples // 2, args.batch_size, args.max_new_tokens, args.temp, args.top_p))
        mat_hyb = np.array([[bool(fn(y)) for (_, _, fn) in preds] for y in hyb_pool], dtype=bool)
        res_hyb = compute_scaling_curve(mat_hyb, m_grid, n_perms=64, seed=args.seed)

        results["regimes"][rname] = {"pure": res_pure, "hybrid": res_hyb}
        print(f"\n=== Regime: {rname} ===", flush=True)
        for m in m_grid:
            sp = res_pure["scaling"][str(m)]
            sh = res_hyb["scaling"][str(m)]
            print(
                f"  m={m:2d} | PURE: Z={sp['Z_m_mean']:.4f} (ind={sp['Z_ind_pred']:.4f}, I={sp['I_m_nats']}, N16={sp['N16_non_abstain']*100:.1f}%) "
                f"| HYB: Z={sh['Z_m_mean']:.4f} (I={sh['I_m_nats']}, N16={sh['N16_non_abstain']*100:.1f}%)",
                flush=True,
            )

    results["elapsed_total_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== Exp 1 DONE in {time.time()-t0:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
