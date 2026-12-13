"""
Paper 4 Kill-First Implementation (Gates 4A & 4B): Non-Collapsing Closed-Loop RSI (`x_n + y_{n-1} -> y_n`)
on frozen Qwen/Qwen2.5-3B-Instruct (RTX 4080 ONLY):
  - Deterministic f=0 Exogenous Verifier: Sandboxed Python Unit-Test Execution (2 visible tests during closed-loop
    repair + 4 HIDDEN tests required for distillation acceptance & blind evaluation -> prevents Spec Gaming!).
  - Strict 3-Way Split: D_train (60 tasks) / H_gate (20 tasks, Ladder Mechanism) / D_blind (40 strictly untouched tasks).
  - Strict Equal Verifier-Call Parity (3 calls/problem/cycle across K=3 cycles):
      * Arm 1 (Unverified Self-Loop — Model Collapse Control): distills unverified self-outputs -> measures drift/collapse!
      * Arm 2 (Open-Loop Verified-STaR, N=3 parallel draws): 3 independent draws verified by f=0 unit tests.
      * Arm 4 (Full Reversible Closed-Loop RSI, T=3 repair turns): `y_0 -> x_1(err) -> y_1 -> x_2(err) -> y_2`
        with f=0 hidden-test gate + Ladder monotonic acceptance + bit-exact rollback (`max|logit_diff| = 0.0`) + OOD PPL!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0), 6)


class ReversibleLoRALinear(nn.Module):
    """Detached zero-init rank-r adapter with Frobenius cap (Lean Thm P4-5 exact rollback)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, max_frob: float = 2.0):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.max_frob = max_frob
        self.active = True
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))

    def forward(self, x):
        out = self.base(x)
        if not self.active:
            return out
        dw = (self.B @ self.A) * self.scale
        fn = dw.norm()
        if fn > self.max_frob:
            dw = dw * (self.max_frob / (fn + 1e-8))
        return out + F.linear(x.float(), dw).to(out.dtype)


def build_algorithmic_benchmark(seed: int = 42):
    """
    120 non-trivial, parameterized algorithmic Python tasks (60 train / 20 gate / 40 blind).
    Each task requires exact boundary/edge-case handling (tricky indexing, modular arithmetic,
    run-length rules, custom sorting, sliding-window constraints) so 3B sits in the Goldilocks band!
    """
    rng = random.Random(seed)
    tasks = []
    # 6 distinct algorithmic families x 20 parameterized variants = 120 unique tasks
    for idx in range(120):
        fam = idx % 6
        k1 = rng.randint(2, 7)
        k2 = rng.randint(3, 11)
        if fam == 0:
            # Weighted alternating sum with skip-multiple rule
            spec = (
                f"Write a Python function `solve(nums: list[int]) -> int` that filters out any element divisible by {k1}, "
                f"then returns the sum of remaining elements at even indices (0, 2, 4, ...) multiplied by {k2} minus "
                f"the sum of remaining elements at odd indices (1, 3, 5, ...). Return 0 if none remain."
            )
            def ref(nums, k1=k1, k2=k2):
                f = [x for x in nums if x % k1 != 0]
                return sum(x * k2 for x in f[::2]) - sum(f[1::2])
            inputs = [[1, 2, 3, 4, 5, 6], [k1, k1*2, 1], [10, 15, 20, 25, 30, 35], [], [-3, -2, -1, 0, 1, 2], [7, 8, 9, 10, 11, 12, 13]]
        elif fam == 1:
            # Custom Caesar + vowel-index shift on lowercase ASCII
            spec = (
                f"Write a Python function `solve(s: str) -> str` that transforms each lowercase ASCII letter `c` at index `i`: "
                f"if `c` is a vowel ('a','e','i','o','u'), shift it forward by ({k1} + i) % 26 in 'a'..'z'; "
                f"otherwise shift it backward by {k2} % 26 in 'a'..'z'. Leave non-lowercase characters unchanged."
            )
            def ref(s, k1=k1, k2=k2):
                out = []
                for i, ch in enumerate(s):
                    if 'a' <= ch <= 'z':
                        o = ord(ch) - 97
                        if ch in 'aeiou':
                            out.append(chr(97 + (o + k1 + i) % 26))
                        else:
                            out.append(chr(97 + (o - k2) % 26))
                    else:
                        out.append(ch)
                return "".join(out)
            inputs = ["hello", "abc123!xyz", "aeiou", "", "python_test", "zzz_aaa_09"]
        elif fam == 2:
            # Bounded run-length compression with threshold k1
            spec = (
                f"Write a Python function `solve(s: str) -> str` that performs run-length encoding on consecutive identical characters: "
                f"if a run has length >= {k1}, encode it as `<char><len>` (e.g., 'aaa' -> 'a3'); "
                f"if a run has length < {k1}, keep the raw repeated characters unchanged. Return '' for empty string."
            )
            def ref(s, k1=k1):
                if not s: return ""
                res, cur, cnt = [], s[0], 1
                for ch in s[1:]:
                    if ch == cur: cnt += 1
                    else:
                        res.append(f"{cur}{cnt}" if cnt >= k1 else cur * cnt)
                        cur, cnt = ch, 1
                res.append(f"{cur}{cnt}" if cnt >= k1 else cur * cnt)
                return "".join(res)
            inputs = ["aaabbc", "a" * (k1 + 2) + "b" * max(1, k1 - 1), "", "x" * k1, "ababab", "zzzzzzzzzz11"]
        elif fam == 3:
            # Windowed local-peak count with margin k1
            spec = (
                f"Write a Python function `solve(nums: list[int]) -> int` that counts indices `i` (0 < i < len(nums)-1) "
                f"such that `nums[i] >= nums[i-1] + {k1}` AND `nums[i] >= nums[i+1] + {k1}`. "
                f"If len(nums) < 3, return 0."
            )
            def ref(nums, k1=k1):
                return sum(1 for i in range(1, len(nums) - 1) if nums[i] >= nums[i-1] + k1 and nums[i] >= nums[i+1] + k1)
            inputs = [[1, 10, 1, 10, 1], [1, 2], [0, k1, 0, k1-1, 0], [5, 5, 5, 5], [-10, 0, -10, 20, 0], [1, 20, 15, 30, 5, 25, 0]]
        elif fam == 4:
            # Pair-sum modulo bucket max
            spec = (
                f"Write a Python function `solve(nums: list[int]) -> int` that finds the maximum sum `nums[i] + nums[j]` "
                f"(with i < j) such that `(nums[i] + nums[j]) % {k2} == {k1 % k2}`. If no such pair exists, return -1."
            )
            def ref(nums, k1=k1, k2=k2):
                best = -1
                rem = k1 % k2
                for i in range(len(nums)):
                    for j in range(i + 1, len(nums)):
                        s = nums[i] + nums[j]
                        if s % k2 == rem and s > best:
                            best = s
                return best
            inputs = [[1, 2, 3, 4, 5, 6, 7], [10, 20, 30], [k1, 0, k2, k1 + k2], [1], [5, 8, 12, 15, 19, 22], [100, 101, 102, 103, 104]]
        else:
            # Multi-key custom sort + slice sum
            spec = (
                f"Write a Python function `solve(nums: list[int]) -> list[int]` that sorts `nums` ascending by "
                f"`(x % {k2}, -x)` (smallest remainder mod {k2} first; ties broken by LARGER value first), "
                f"then returns only the first {k1} elements."
            )
            def ref(nums, k1=k1, k2=k2):
                return sorted(nums, key=lambda x: (x % k2, -x))[:k1]
            inputs = [[5, 1, 9, 3, 7, 2, 8], [k2, 2*k2, 3*k2, 0], [], [12, 1, 23, 4, 15, 6, 17, 8], [-5, -1, 0, 1, 5], [10, 11, 12, 13, 14, 15]]

        vis_tests = [(inp, ref(inp)) for inp in inputs[:2]]
        hid_tests = [(inp, ref(inp)) for inp in inputs[2:]]
        tasks.append({"id": idx, "fam": fam, "spec": spec, "vis_tests": vis_tests, "hid_tests": hid_tests})

    rng.shuffle(tasks)
    return tasks[:60], tasks[60:80], tasks[80:120]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(def\s+solve\b.*)", text, re.S)
    return m2.group(1).strip() if m2 else text.strip()


def run_verifier(code: str, tests: list[tuple]) -> tuple[bool, str]:
    """Deterministic f=0 sandboxed subprocess Python unit-test verifier (timeout=1.5s)."""
    harness = code + "\n\n"
    for inp, exp in tests:
        harness += f"_got = solve({repr(inp)})\nassert _got == {repr(exp)}, f'For input {repr(inp)}: expected {repr(exp)}, got {{repr(_got)}}'\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(harness)
        p = Path(tf.name)
    try:
        cp = subprocess.run([sys.executable, "-I", str(p)], capture_output=True, text=True, timeout=1.5)
        if cp.returncode == 0:
            return True, "PASS"
        err = (cp.stderr or cp.stdout).strip().splitlines()
        return False, " | ".join(err[-2:]) if err else "RuntimeError"
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    finally:
        p.unlink(missing_ok=True)


@torch.no_grad()
def gen_reply(model, tok, messages, max_new: int = 220, temp: float = 0.0, seed: int = 42) -> str:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    g = model.generate(
        **enc, max_new_tokens=max_new, do_sample=(temp > 0),
        temperature=temp if temp > 0 else None, top_p=0.95 if temp > 0 else None,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def eval_suite(model, tok, tasks: list[dict], seed: int = 42) -> tuple[float, list[bool]]:
    sys_p = "Write ONLY clean, bug-free Python code implementing `solve` inside a ```python``` block."
    hits = []
    for i, t in enumerate(tasks):
        out = gen_reply(model, tok, [{"role": "system", "content": sys_p}, {"role": "user", "content": t["spec"]}], temp=0.0, seed=seed + i)
        ok, _ = run_verifier(extract_code(out), t["vis_tests"] + t["hid_tests"])
        hits.append(ok)
    return round(float(np.mean(hits)) * 100, 1), hits


@torch.no_grad()
def eval_ood_ppl(model, tok) -> float:
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("\n".join(r["text"] for r in wt if len(r["text"].strip()) > 60), add_special_tokens=False)
    losses = []
    for i in range(6):
        x = torch.tensor([ids[i * 512:(i + 1) * 512]], device=model.device)
        lg = model(input_ids=x, use_cache=False).logits[:, :-1, :]
        losses.append(float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()))
    return round(math.exp(float(np.mean(losses))), 4)


def reset_and_attach_lora(model, base_down_projs: list[nn.Linear]):
    mods = []
    n_layers = len(model.model.layers)
    for idx, layer in enumerate(model.model.layers[n_layers // 2:]):
        w = ReversibleLoRALinear(base_down_projs[idx], r=8, alpha=16.0, max_frob=2.0)
        layer.mlp.down_proj = w
        mods.append(w)
    return mods


def distill_pairs(model, lora_mods, tok, pairs: list[tuple[str, str]], epochs: int = 2, lr: float = 2e-4):
    if not pairs:
        return
    for p in model.parameters():
        p.requires_grad_(False)
    tparams = []
    for m in lora_mods:
        m.A.requires_grad_(True)
        m.B.requires_grad_(True)
        tparams.extend([m.A, m.B])
    opt = torch.optim.AdamW(tparams, lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(epochs):
        random.shuffle(pairs)
        for pr, ans in pairs:
            p_ids = tok.encode(pr, add_special_tokens=False)
            a_ids = tok.encode(ans + tok.eos_token, add_special_tokens=False)[:240]
            full = (p_ids + a_ids)[:512]
            if len(full) <= len(p_ids) + 1:
                continue
            x = torch.tensor([full], device=model.device, dtype=torch.long)
            labels = x.clone()
            labels[:, :len(p_ids)] = -100
            lg = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tparams, 1.0)
            opt.step()
    model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--out", default=r"D:\works\projects\research\llm\combu\combu-dev\rper_4d\results_paper4_gate4a_4b.json")
    args = ap.parse_args()
    t0 = time.time()

    d_train, h_gate, d_blind = build_algorithmic_benchmark(seed=42)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    n_layers = len(model.model.layers)
    base_downs = [layer.mlp.down_proj for layer in model.model.layers[n_layers // 2:]]
    sys_p = "Write ONLY clean, bug-free Python code implementing `solve` inside a ```python``` block."

    # Base eval on Gate & Blind + OOD PPL
    base_gate, _ = eval_suite(model, tok, h_gate)
    base_blind, base_blind_hits = eval_suite(model, tok, d_blind)
    base_ppl = eval_ood_ppl(model, tok)
    probe_x = torch.tensor([tok.encode("def solve(x): return x + 1", add_special_tokens=False)], device=model.device)
    with torch.no_grad():
        base_ref_logits = model(input_ids=probe_x, use_cache=False).logits.detach().clone()
    print(f"[BASE k=0] Gate={base_gate}% | Blind(n=40)={base_blind}% | OOD PPL={base_ppl}", flush=True)

    results = {"model": args.model, "splits": {"train": len(d_train), "gate": len(h_gate), "blind": len(d_blind)}, "base": {"gate_pct": base_gate, "blind_pct": base_blind, "ood_ppl": base_ppl}, "arms": {}}

    for arm in ["arm1_unverified_collapse", "arm2_openloop_star_N3", "arm4_closedloop_rsi_T3"]:
        print(f"\n==================== {arm} ====================", flush=True)
        lora_mods = reset_and_attach_lora(model, base_downs)
        best_gate = base_gate
        best_state = [{ "A": m.A.detach().clone(), "B": m.B.detach().clone() } for m in lora_mods]
        cycle_log = []
        tot_verifier_calls = 0

        for cyc in range(1, args.cycles + 1):
            buf = []
            for i, t in enumerate(d_train):
                pr_str = tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": t["spec"]}], tokenize=False, add_generation_prompt=True)
                if arm == "arm1_unverified_collapse":
                    # Unverified self-loop (NO verifier!)
                    ans = gen_reply(model, tok, [{"role": "system", "content": sys_p}, {"role": "user", "content": t["spec"]}], temp=0.8, seed=1000 * cyc + i)
                    buf.append((pr_str, ans))
                elif arm == "arm2_openloop_star_N3":
                    # Equal verifier-call parity: up to 3 independent open-loop draws
                    for k_try in range(3):
                        ans = gen_reply(model, tok, [{"role": "system", "content": sys_p}, {"role": "user", "content": t["spec"]}], temp=0.7, seed=2000 * cyc + i * 10 + k_try)
                        tot_verifier_calls += 1
                        ok, _ = run_verifier(extract_code(ans), t["vis_tests"] + t["hid_tests"])
                        if ok:
                            buf.append((pr_str, ans))
                            break
                else:
                    # Arm 4: Closed-Loop `x_n + y_{n-1} -> y_n` (up to 3 verifier calls = exact parity with Arm 2!)
                    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": t["spec"]}]
                    for turn in range(3):
                        ans = gen_reply(model, tok, msgs, temp=(0.0 if turn == 0 else 0.5), seed=3000 * cyc + i * 10 + turn)
                        tot_verifier_calls += 1
                        code = extract_code(ans)
                        ok_vis, err_vis = run_verifier(code, t["vis_tests"])
                        if ok_vis:
                            # Hidden-test gate prevents Spec Gaming!
                            ok_hid, _ = run_verifier(code, t["hid_tests"])
                            if ok_hid:
                                buf.append((pr_str, ans))
                                break
                            else:
                                err_vis = "Failed hidden edge-case tests; generalize your algorithm without hardcoding."
                        msgs.append({"role": "assistant", "content": ans})
                        msgs.append({"role": "user", "content": f"Your code failed with error: {err_vis}\nFix the bug and return the corrected complete `solve` function."})

            distill_pairs(model, lora_mods, tok, buf, epochs=2, lr=2e-4)
            g_acc, _ = eval_suite(model, tok, h_gate)
            ood_p = eval_ood_ppl(model, tok)
            rolled_back = False
            if arm == "arm4_closedloop_rsi_T3":
                # Monotonic Ladder Acceptance + OOD Guard (Lean Thm P4-1)
                if (g_acc < best_gate) or (ood_p - base_ppl > 0.25):
                    rolled_back = True
                    for m, st in zip(lora_mods, best_state):
                        m.A.data.copy_(st["A"])
                        m.B.data.copy_(st["B"])
                    g_acc = best_gate
                    ood_p = eval_ood_ppl(model, tok)
                else:
                    best_gate = g_acc
                    best_state = [{"A": m.A.detach().clone(), "B": m.B.detach().clone()} for m in lora_mods]

            cycle_log.append({"cycle": cyc, "buf_size": len(buf), "gate_pct": g_acc, "ood_ppl": ood_p, "rolled_back": rolled_back})
            print(f"  Cycle {cyc}/{args.cycles} | buf={len(buf)}/{len(d_train)} | Gate={g_acc}% | OOD PPL={ood_p} | rollback={rolled_back}", flush=True)

        # Final single-opening evaluation on strictly untouched D_blind!
        blind_acc, blind_hits = eval_suite(model, tok, d_blind)
        b_imp = sum(1 for bf, af in zip(base_blind_hits, blind_hits) if (not bf) and af)
        c_reg = sum(1 for bf, af in zip(base_blind_hits, blind_hits) if bf and (not af))
        mcn_p = exact_mcnemar_p(b_imp, c_reg)

        # Bit-exact rollback check (Lean Thm P4-5)
        for m in lora_mods:
            m.active = False
        with torch.no_grad():
            max_diff = float((model(input_ids=probe_x, use_cache=False).logits - base_ref_logits).abs().max().item())

        results["arms"][arm] = {
            "cycles": cycle_log,
            "total_verifier_calls": tot_verifier_calls,
            "final_blind_pct": blind_acc,
            "mcnemar_vs_base": {"b_improved": b_imp, "c_regressed": c_reg, "exact_p": mcn_p},
            "final_ood_ppl": cycle_log[-1]["ood_ppl"],
            "detach_max_logit_diff": max_diff,
        }
        print(f"  FINAL [{arm}]: Blind={blind_acc}% (McNemar b={b_imp}, c={c_reg}, p={mcn_p}) | calls={tot_verifier_calls} | detach_diff={max_diff:.8f}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== Paper 4 Gate 4A-4B DONE in {results['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
