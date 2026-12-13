"""
Stage 1D: Per-KV-Head Top-k Routing (RPER v2.2) Ablation on Qwen3.5-4B (4B Hybrid) & Qwen2.5-3B-Instruct (3B Pure Transformer).
Hypothesis: Shared-head amax routing lets high-norm non-retrieval heads drown out retrieval heads in 16-head models.
Fix: Select Top-k archived blocks INDEPENDENTLY per KV head (same O(1) VRAM, same k*B tokens/head!).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from run_stage1b_scaling_generalization import (
    UniversalRPERWrapper,
    make_distractor_ids,
    stream_generate_rper,
)


class PerKVHeadRPERWrapper(UniversalRPERWrapper):
    """RPER v2.2: Independent Per-KV-Head Min/Max Envelope Top-k Routing (prevents cross-head interference)."""

    def _route_per_kvhead(self, q_rope: torch.Tensor, k_min: torch.Tensor, k_max: torch.Tensor):
        # q_rope: (1, H, 1, D), k_min/k_max: (1, n_val, Hkv, D)
        B_b, H, T_q, D = q_rope.shape
        n_blk = k_min.shape[1]
        q_pos = F.relu(q_rope.float()).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        q_neg = (-F.relu(-q_rope.float())).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        km_lo = k_min.float().transpose(1, 2)  # (1, Hkv, n_val, D)
        km_hi = k_max.float().transpose(1, 2)
        ub = torch.einsum("bhgtd,bhnd->bhgtn", q_pos, km_hi) + torch.einsum("bhgtd,bhnd->bhgtn", q_neg, km_lo)
        # Aggregate ONLY within each KV head's query group (dim=2), NOT across different KV heads!
        head_scores = ub.amax(dim=2)[:, :, 0, :]  # (1, Hkv, n_val)
        eff_k = min(self.k, n_blk)
        _, top_idx = torch.topk(head_scores, k=eff_k, dim=-1)  # (1, Hkv, eff_k)
        return top_idx[0]  # (Hkv, eff_k)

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

        use_sink = self.enable_rper and (self.sink_k is not None) and (self.stream_pos >= self.W)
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
        ] if (self.enable_rper and n_arch > 0) else []

        if not valid_ids:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=lmask_all, scale=self.scaling)
        else:
            kmin_s = torch.stack([self.gpu_kmin[i] for i in valid_ids], dim=1)
            kmax_s = torch.stack([self.gpu_kmax[i] for i in valid_ids], dim=1)
            top_per_h = self._route_per_kvhead(q_rope[:, :, -1:, :], kmin_s, kmax_s)  # (Hkv, eff_k)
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
                self.cpu_archive_k.append(kb.cpu().pin_memory())
                self.cpu_archive_v.append(vb.cpu().pin_memory())
                self.gpu_kmin.append(kb.amin(dim=2).detach())
                self.gpu_kmax.append(kb.amax(dim=2).detach())
            if used < cat_k.shape[2]:
                self.pending_k_rope, self.pending_v = [cat_k[:, :, used:, :]], [cat_v[:, :, used:, :]]
            else:
                self.pending_k_rope, self.pending_v = [], []

        self.stream_pos += T
        return self._project_out(attn_out, gate, bsz, T)


def attach_per_kvhead_rper(model, window_size=512, block_size=32, top_k=8):
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    tc = getattr(model.config, "text_config", model.config)
    layer_types = getattr(tc, "layer_types", None)
    for i, layer in enumerate(model.model.layers):
        is_full = (layer_types[i] == "full_attention") if layer_types is not None else hasattr(layer, "self_attn")
        if is_full and hasattr(layer, "self_attn"):
            w = PerKVHeadRPERWrapper(layer.self_attn, i, window_size=window_size, block_size=block_size, top_k=top_k)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers


def eval_model(model_name: str, top_k: int = 8, n_trials: int = 6, seed: int = 42):
    print(f"\n=== Stage 1D Per-KV-Head RPER v2.2: {model_name} (top_k={top_k}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_per_kvhead_rper(model, window_size=512, block_size=32, top_k=top_k)
    rng = random.Random(seed)
    res = {"model": model_name, "top_k": top_k, "scaling": {}}

    for T in [2048, 4096, 8192, 16384]:
        hits, vrams, tps = 0, [], []
        for _ in range(n_trials):
            code = f"{rng.randint(100000, 999999)}"
            p0 = make_distractor_ids(tok, 128, rng)
            needle = tok.encode(f"\nThe secret vault passcode is {code}.\n", add_special_tokens=False)
            cue = tok.encode("\nRecall: The secret vault passcode is", add_special_tokens=False)
            dist = make_distractor_ids(tok, max(600, T - len(p0) - len(needle) - len(cue)), rng)
            prompt = p0 + needle + dist + cue
            gr, vr, ts = stream_generate_rper(model, wrappers, prompt, True, None, max_new=12)
            if code in tok.decode(gr):
                hits += 1
            vrams.append(vr)
            tps.append(len(prompt) / max(1e-6, ts))
        res["scaling"][str(T)] = {"rper_sniah": round(hits / n_trials * 100, 1), "peak_mb": round(max(vrams), 1), "tok_s": round(sum(tps) / len(tps), 1)}
        print(f"  T={T:5d} | Per-KV-Head RPER: S-NIAH={res['scaling'][str(T)]['rper_sniah']:5.1f}% ({res['scaling'][str(T)]['peak_mb']:.1f} MB, {res['scaling'][str(T)]['tok_s']:.1f} tok/s)", flush=True)

    act_a, act_b, leak_a, loc_b, rest_a = 0, 0, 0, 0, 0
    for _ in range(n_trials):
        ca, cb = f"{rng.randint(100000, 999999)}", f"{rng.randint(100000, 999999)}"
        p0 = make_distractor_ids(tok, 128, rng)
        na = tok.encode(f"\nThe Alpha vault passcode is {ca}.\n", add_special_tokens=False)
        mid = make_distractor_ids(tok, 192, rng)
        nb = tok.encode(f"\nThe Beta vault passcode is {cb}.\n", add_special_tokens=False)
        dist = make_distractor_ids(tok, 3600, rng)
        ca_cue = tok.encode("\nRecall: The Alpha vault passcode is", add_special_tokens=False)
        cb_cue = tok.encode("\nRecall: The Beta vault passcode is", add_special_tokens=False)
        pa, pb = p0 + na + mid + nb + dist + ca_cue, p0 + na + mid + nb + dist + cb_cue
        rev = set(range(len(p0) // 32, (len(p0) + len(na)) // 32 + 1))

        ga1, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
        gb1, _, _ = stream_generate_rper(model, wrappers, pb, True, None, max_new=12)
        ga_r, _, _ = stream_generate_rper(model, wrappers, pa, True, rev, max_new=12)
        gb_r, _, _ = stream_generate_rper(model, wrappers, pb, True, rev, max_new=12)
        ga_res, _, _ = stream_generate_rper(model, wrappers, pa, True, None, max_new=12)
        if ca in tok.decode(ga1): act_a += 1
        if cb in tok.decode(gb1): act_b += 1
        if ca in tok.decode(ga_r): leak_a += 1
        if cb in tok.decode(gb_r): loc_b += 1
        if ca in tok.decode(ga_res): rest_a += 1

    res["revocation_T4096"] = {
        "n_trials": n_trials,
        "active_A": round(act_a / n_trials * 100, 1),
        "active_B": round(act_b / n_trials * 100, 1),
        "revoked_A_leak": round(leak_a / n_trials * 100, 1),
        "unrevoked_B_locality": round(loc_b / n_trials * 100, 1),
        "restored_A": round(rest_a / n_trials * 100, 1),
    }
    print(f"  Revocation (T=4k): {res['revocation_T4096']}", flush=True)
    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_stage1d_per_kvhead.json")
    args = ap.parse_args()
    out = {
        "qwen35_4b": eval_model("Qwen/Qwen3.5-4B", top_k=8, n_trials=6),
        "qwen25_3b": eval_model("Qwen/Qwen2.5-3B-Instruct", top_k=8, n_trials=6),
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 1D to {args.out}", flush=True)


if __name__ == "__main__":
    main()
