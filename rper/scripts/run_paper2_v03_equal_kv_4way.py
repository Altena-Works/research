"""
Paper 2 v0.3 Equal-KV-Budget 4-Way Head-to-Head Benchmark (RTX 4080, Qwen/Qwen2.5-3B-Instruct):
All 4 zero-training streaming methods operate under the EXACT SAME GPU KV token budget = 1,056 tokens/head:
  1. StreamingLLM     : Sink (32) + Local Window (1024) + Archive (0)              = 1,056 tok
  2. InfLLM-Mean      : Sink (32) + Local Window (512)  + Top-16x32 Mean-Key Shared = 1,056 tok
  3. Quest-Shared     : Sink (32) + Local Window (512)  + Top-16x32 Min/Max Shared  = 1,056 tok
  4. RPER Per-KV-Head : Sink (32) + Local Window (512)  + Top-16x32 Min/Max Per-KV  = 1,056 tok

Evaluates identically across all 4 methods:
  - S-NIAH at T in {4096, 8192, 16384} (n=6 trials each, identical prompts) + Peak VRAM + Throughput (tok/s)
  - WikiText-2 Streaming Perplexity at T=1536 (equal 1,056-tok budget)
  - 1-Bit Revocation at T=4096 (active_A, revoked_A_leak, unrevoked_B_locality, restored_A)
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from run_stage1b_scaling_generalization import make_distractor_ids
from run_stage1d_per_kvhead_ablation import PerKVHeadRPERWrapper

SCRIPT_DIR = Path(__file__).resolve().parent


class EqualBudget4WayWrapper(PerKVHeadRPERWrapper):
    """Unified wrapper supporting exact 1,056-tok GPU KV budget across 4 routing modes."""

    def __init__(self, base_attn, layer_idx: int, block_size: int = 32, top_k: int = 16):
        super().__init__(base_attn, layer_idx, window_size=512, block_size=block_size, top_k=top_k)
        self.mode: str = "rper_per_kvhead"  # streaming | infllm_mean | quest_shared | rper_per_kvhead
        self.gpu_kmean: list[torch.Tensor] = []

    def reset_stream_cache(self):
        super().reset_stream_cache()
        self.gpu_kmean = []

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "streaming":
            self.W = 1024
            self.k = 0
        else:
            self.W = 512
            self.k = 16

    def _route_by_mode(self, q_rope: torch.Tensor, kmin_s: torch.Tensor, kmax_s: torch.Tensor, kmean_s: torch.Tensor) -> torch.Tensor:
        # q_rope: (1, H, 1, D), k*_s: (1, n_val, Hkv, D)
        B_b, H, T_q, D = q_rope.shape
        n_blk = kmin_s.shape[1]
        eff_k = min(self.k, n_blk)

        if self.mode == "infllm_mean":
            # InfLLM-style representative mean-key dot product, shared block selection across heads
            q_g = q_rope.float().view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
            km = kmean_s.float().transpose(1, 2)  # (1, Hkv, n_val, D)
            dots = torch.einsum("bhgtd,bhnd->bhgtn", q_g, km)  # (1, Hkv, G, 1, n_val)
            shared_scores = dots.mean(dim=(1, 2))[0, 0, :]  # (n_val,)
            _, top_i = torch.topk(shared_scores, k=eff_k, dim=-1)  # (eff_k,)
            return top_i.unsqueeze(0).expand(self.num_kv_heads, eff_k)

        q_pos = F.relu(q_rope.float()).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        q_neg = (-F.relu(-q_rope.float())).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        km_lo = kmin_s.float().transpose(1, 2)
        km_hi = kmax_s.float().transpose(1, 2)
        ub = torch.einsum("bhgtd,bhnd->bhgtn", q_pos, km_hi) + torch.einsum("bhgtd,bhnd->bhgtn", q_neg, km_lo)

        if self.mode == "quest_shared":
            # Quest-style Min/Max envelope aggregated across ALL heads (shared block selection)
            shared_scores = ub.amax(dim=(1, 2))[0, 0, :]  # (n_val,)
            _, top_i = torch.topk(shared_scores, k=eff_k, dim=-1)
            return top_i.unsqueeze(0).expand(self.num_kv_heads, eff_k)

        # Default: RPER Per-KV-Head independent Min/Max envelope routing
        head_scores = ub.amax(dim=2)[0, :, 0, :]  # (Hkv, n_val)
        _, top_idx = torch.topk(head_scores, k=eff_k, dim=-1)  # (Hkv, eff_k)
        return top_idx

    def _forward_stream(self, hidden_states, position_embeddings):
        bsz, T, _ = hidden_states.shape
        dtype, dev = hidden_states.dtype, hidden_states.device
        q_nope, k_nope, v_states, gate = self._compute_qkv_gate(hidden_states)
        cos, sin = position_embeddings
        q_rope, k_rope = apply_rotary_pos_emb(q_nope, k_nope, cos, sin)

        if self.local_k is None:
            k_win, v_win = k_rope, v_states
        else:
            k_win = torch.cat([self.local_k, k_rope], dim=2)
            v_win = torch.cat([self.local_v, v_states], dim=2)

        L_win = k_win.shape[2]
        q_pos = torch.arange(L_win - T, L_win, device=dev)
        k_pos = torch.arange(L_win, device=dev)
        diff = q_pos[:, None] - k_pos[None, :]
        ok = (diff >= 0) & (diff < self.W)
        lmask = torch.zeros((1, 1, T, L_win), device=dev, dtype=dtype).masked_fill_(~ok[None, None], float("-inf"))

        # ALL 4 modes keep the exact 32-token Attention Sink once stream_pos >= W!
        use_sink = (self.sink_k is not None) and (self.stream_pos >= self.W)
        if use_sink:
            k_loc_all = torch.cat([self.sink_k, k_win], dim=2)
            v_loc_all = torch.cat([self.sink_v, v_win], dim=2)
            lmask_all = torch.cat([torch.zeros((1, 1, T, self.sink_k.shape[2]), device=dev, dtype=dtype), lmask], dim=-1)
        else:
            k_loc_all, v_loc_all, lmask_all = k_win, v_win, lmask

        k_rep = repeat_kv(k_loc_all, self.num_kv_groups)
        v_rep = repeat_kv(v_loc_all, self.num_kv_groups)

        n_arch = len(self.gpu_kmin)
        valid_ids = [
            b_id for b_id in range(1 if use_sink else 0, n_arch)
            if ((b_id + 1) * self.B <= self.stream_pos + T - self.W) and (b_id not in self.revoked_blocks)
        ] if (self.mode != "streaming" and n_arch > 0) else []

        if not valid_ids:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=lmask_all, scale=self.scaling)
        else:
            kmin_s = torch.stack([self.gpu_kmin[i] for i in valid_ids], dim=1)
            kmax_s = torch.stack([self.gpu_kmax[i] for i in valid_ids], dim=1)
            kmean_s = torch.stack([self.gpu_kmean[i] for i in valid_ids], dim=1)
            top_per_h = self._route_by_mode(q_rope[:, :, -1:, :], kmin_s, kmax_s, kmean_s)  # (Hkv, eff_k)
            kc_heads, vc_heads = [], []
            for h in range(self.num_kv_heads):
                sids = [valid_ids[int(i)] for i in top_per_h[h].tolist()]
                kh = torch.cat([self.cpu_archive_k[i][:, h:h + 1, :, :].to(dev, non_blocking=True) for i in sids], dim=2)
                vh = torch.cat([self.cpu_archive_v[i][:, h:h + 1, :, :].to(dev, non_blocking=True) for i in sids], dim=2)
                kc_heads.append(kh)
                vc_heads.append(vh)
            kc = repeat_kv(torch.cat(kc_heads, dim=1), self.num_kv_groups)
            vc = repeat_kv(torch.cat(vc_heads, dim=1), self.num_kv_groups)
            ret_valid = torch.ones((1, 1, T, kc.shape[2]), device=dev, dtype=torch.bool)
            attn_out = self._joint_attention(q_rope, k_rep, v_rep, lmask_all, kc, vc, ret_valid)

        self.local_k = k_win[:, :, -self.W:, :].detach()
        self.local_v = v_win[:, :, -self.W:, :].detach()

        self.pending_k_rope.append(k_rope.detach())
        self.pending_v.append(v_states.detach())
        cat_k = torch.cat(self.pending_k_rope, dim=2)
        cat_v = torch.cat(self.pending_v, dim=2)
        n_full = cat_k.shape[2] // self.B
        if n_full > 0:
            used = n_full * self.B
            for bi in range(n_full):
                b0, b1 = bi * self.B, (bi + 1) * self.B
                kb, vb = cat_k[:, :, b0:b1, :], cat_v[:, :, b0:b1, :]
                if self.sink_k is None:
                    self.sink_k, self.sink_v = kb.detach(), vb.detach()
                if self.mode != "streaming":
                    self.cpu_archive_k.append(kb.cpu().pin_memory())
                    self.cpu_archive_v.append(vb.cpu().pin_memory())
                    self.gpu_kmin.append(kb.amin(dim=2).detach())
                    self.gpu_kmax.append(kb.amax(dim=2).detach())
                    self.gpu_kmean.append(kb.mean(dim=2).detach())
            if used < cat_k.shape[2]:
                self.pending_k_rope, self.pending_v = [cat_k[:, :, used:, :]], [cat_v[:, :, used:, :]]
            else:
                self.pending_k_rope, self.pending_v = [], []

        self.stream_pos += T
        return self._project_out(attn_out, gate, bsz, T)


def attach_4way(model) -> list[EqualBudget4WayWrapper]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            w = EqualBudget4WayWrapper(layer.self_attn, i, block_size=32, top_k=16)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers


@torch.no_grad()
def run_stream_4way(model, wrappers, prompt_ids: list[int], mode: str, revoked: Optional[set[int]] = None, max_new: int = 12, chunk_size: int = 512):
    dev = next(model.parameters()).device
    for w in wrappers:
        w.full_attn_bypass = False
        w.reset_stream_cache()
        w.set_mode(mode)
        w.stream_mode = True
        w.revoked_blocks = set(revoked) if revoked else set()

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    cache, pos, total, last_logits = None, 0, len(prompt_ids), None
    while pos < total:
        end = min(total, pos + chunk_size)
        x = torch.tensor([prompt_ids[pos:end]], device=dev, dtype=torch.long)
        pos_ids = torch.arange(pos, end, device=dev, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=x, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        last_logits = out.logits[:, -1, :]
        pos = end

    gen = []
    for _ in range(max_new):
        nxt = int(last_logits.argmax(dim=-1).item())
        gen.append(nxt)
        x = torch.tensor([[nxt]], device=dev, dtype=torch.long)
        pos_ids = torch.tensor([[pos]], device=dev, dtype=torch.long)
        out = model(input_ids=x, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        last_logits = out.logits[:, -1, :]
        pos += 1

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
    del cache
    return gen, peak_mb, elapsed


@torch.no_grad()
def eval_streaming_ppl_4way(model, wrappers, tok_ids: list[int], mode: str, chunk_size: int = 128) -> float:
    dev = next(model.parameters()).device
    for w in wrappers:
        w.full_attn_bypass = False
        w.reset_stream_cache()
        w.set_mode(mode)
        w.stream_mode = True
        w.revoked_blocks = set()

    nll_sum, n_tok = 0.0, 0
    pos, total = 0, len(tok_ids)
    prev_last_logit = None
    while pos < total:
        end = min(total, pos + chunk_size)
        x = torch.tensor([tok_ids[pos:end]], device=dev, dtype=torch.long)
        pos_ids = torch.arange(pos, end, device=dev, dtype=torch.long).unsqueeze(0)
        logits = model(input_ids=x, position_ids=pos_ids, use_cache=False).logits.float()
        if prev_last_logit is not None:
            nll_sum += float(F.cross_entropy(prev_last_logit, x[:, 0], reduction="sum").item())
            n_tok += 1
        if x.shape[1] > 1:
            nll_sum += float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            n_tok += x.shape[1] - 1
        prev_last_logit = logits[:, -1, :].detach()
        pos = end

    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
    return round(math.exp(nll_sum / max(1, n_tok)), 4)


def main():
    t0 = time.perf_counter()
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"=== Paper 2 v0.3 Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head on {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_4way(model)

    modes = ["streaming", "infllm_mean", "quest_shared", "rper_per_kvhead"]
    results = {"model": model_id, "kv_budget_tokens_per_head": 1056, "modes": {m: {"sniah": {}} for m in modes}}

    # 1. WikiText-2 T=1536 Streaming PPL under exact 1,056-tok budget
    print("\n1) WikiText-2 Streaming PPL (T=1536, exact 1,056-tok GPU KV budget):", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    wt_ids = tok.encode(wt_text, add_special_tokens=False)[:1536]
    for m in modes:
        ppl = eval_streaming_ppl_4way(model, wrappers, wt_ids, m, chunk_size=128)
        results["modes"][m]["ppl_T1536"] = ppl
        print(f"  {m:16s} | T=1536 PPL = {ppl:.4f}", flush=True)

    # 2. Pre-build identical S-NIAH prompts for T in {4096, 8192, 16384} (n=6 each)
    rng = random.Random(42)
    n_trials = 6
    prompts_by_T = {}
    for T in [4096, 8192, 16384]:
        prompts_by_T[T] = []
        for _ in range(n_trials):
            code = f"{rng.randint(100000, 999999)}"
            p0 = make_distractor_ids(tok, 128, rng)
            needle = tok.encode(f"\nThe secret vault passcode is {code}.\n", add_special_tokens=False)
            cue = tok.encode("\nRecall: The secret vault passcode is", add_special_tokens=False)
            dist = make_distractor_ids(tok, max(600, T - len(p0) - len(needle) - len(cue)), rng)
            prompts_by_T[T].append((code, p0 + needle + dist + cue))

    print("\n2) S-NIAH Scaling (T=4k, 8k, 16k; n=6 identical prompts per T):", flush=True)
    for T in [4096, 8192, 16384]:
        print(f"\n  --- Context Length T = {T} ---", flush=True)
        for m in modes:
            hits, vrams, tps = 0, [], []
            for code, prompt in prompts_by_T[T]:
                gen, vr, dt = run_stream_4way(model, wrappers, prompt, m, None, max_new=12)
                if code in tok.decode(gen):
                    hits += 1
                vrams.append(vr)
                tps.append(len(prompt) / max(1e-6, dt))
            results["modes"][m]["sniah"][str(T)] = {
                "acc_pct": round(100.0 * hits / n_trials, 1),
                "peak_mb": round(max(vrams), 1),
                "tok_s": round(sum(tps) / len(tps), 1),
            }
            r = results["modes"][m]["sniah"][str(T)]
            print(f"    {m:16s} | S-NIAH={r['acc_pct']:5.1f}% | VRAM={r['peak_mb']:6.1f} MB | {r['tok_s']:6.1f} tok/s", flush=True)

    # 3. 1-Bit Revocation at T=4096 for RPER Per-KV-Head (proving native 1-bit unlearning at 1,056-tok budget)
    print("\n3) 1-Bit Revocation at T=4096 (RPER Per-KV-Head, n=6):", flush=True)
    act_a, leak_a, loc_b, rest_a = 0, 0, 0, 0
    for _ in range(n_trials):
        ca, cb = f"{rng.randint(100000, 999999)}", f"{rng.randint(100000, 999999)}"
        p0 = make_distractor_ids(tok, 128, rng)
        na = tok.encode(f"\nThe Alpha vault passcode is {ca}.\n", add_special_tokens=False)
        mid = make_distractor_ids(tok, 192, rng)
        nb = tok.encode(f"\nThe Beta vault passcode is {cb}.\n", add_special_tokens=False)
        dist = make_distractor_ids(tok, 3600, rng)
        pa = p0 + na + mid + nb + dist + tok.encode("\nRecall: The Alpha vault passcode is", add_special_tokens=False)
        pb = p0 + na + mid + nb + dist + tok.encode("\nRecall: The Beta vault passcode is", add_special_tokens=False)
        rev = set(range(len(p0) // 32, (len(p0) + len(na)) // 32 + 1))

        ga1, _, _ = run_stream_4way(model, wrappers, pa, "rper_per_kvhead", None, max_new=12)
        ga_r, _, _ = run_stream_4way(model, wrappers, pa, "rper_per_kvhead", rev, max_new=12)
        gb_r, _, _ = run_stream_4way(model, wrappers, pb, "rper_per_kvhead", rev, max_new=12)
        ga_res, _, _ = run_stream_4way(model, wrappers, pa, "rper_per_kvhead", None, max_new=12)
        if ca in tok.decode(ga1): act_a += 1
        if ca in tok.decode(ga_r): leak_a += 1
        if cb in tok.decode(gb_r): loc_b += 1
        if ca in tok.decode(ga_res): rest_a += 1

    results["rper_revocation_T4096"] = {
        "n_trials": n_trials,
        "active_A_pct": round(100.0 * act_a / n_trials, 1),
        "revoked_A_leak_pct": round(100.0 * leak_a / n_trials, 1),
        "unrevoked_B_locality_pct": round(100.0 * loc_b / n_trials, 1),
        "restored_A_pct": round(100.0 * rest_a / n_trials, 1),
    }
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_p = SCRIPT_DIR / "results_paper2_v03_equal_kv_4way.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== PAPER 2 v0.3 4-WAY DONE in {results['elapsed_s']}s ===\n{json.dumps(results, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
