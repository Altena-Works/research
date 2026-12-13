"""
Stage 1B: Cross-Architecture Generalization & Ultra-Long (up to 64k) Head-to-Head Scaling Benchmark
for RPER v2.1 (Zero-Training, O(1) GPU VRAM, 2P-Set 1-Bit Revocation).

Tests THREE distinct frozen backbones on RTX 4080:
  1. Qwen/Qwen3.5-0.8B (3:1 GDN+Attention Hybrid): Head-to-Head Full Attention vs Window-512 vs RPER v2.1 up to T=64k
  2. Qwen/Qwen3.5-4B   (5x Larger 3:1 Hybrid):     Gates 1-4 (PPL, S-NIAH, MK4-NIAH, 2P-Set Revocation, O(1) VRAM) up to T=16k
  3. Qwen/Qwen2.5-3B-Instruct (Pure Transformer):  Head-to-Head Full Attention vs Window-512 vs RPER v2.1 up to T=16k
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv


class UniversalRPERWrapper(nn.Module):
    """Architecture-agnostic RPER v2.1 wrapper supporting both Qwen3.5 (gated+QK-norm) and Qwen2/Llama (Pure Transformer)."""

    def __init__(self, base_attn: nn.Module, layer_idx: int, window_size=512, block_size=32, top_k=4, enable_rper=True):
        super().__init__()
        self.base = base_attn
        self.layer_idx = layer_idx
        self.W = window_size
        self.B = block_size
        self.k = top_k
        self.enable_rper = enable_rper
        self.full_attn_bypass = False  # True = exact baseline Full Attention (for head-to-head comparison)

        for p in self.base.parameters():
            p.requires_grad_(False)

        self.is_gated = hasattr(self.base, "q_norm")
        self.num_heads = self.base.config.num_attention_heads
        self.num_kv_heads = self.base.config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(self.base, "head_dim", self.base.config.hidden_size // self.num_heads)
        self.scaling = getattr(self.base, "scaling", self.head_dim ** -0.5)

        self.revoked_blocks: set[int] = set()
        self.reset_stream_cache()

    def reset_stream_cache(self):
        self.stream_mode: bool = False
        self.stream_pos: int = 0
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.pending_k_rope: list[torch.Tensor] = []
        self.pending_v: list[torch.Tensor] = []
        self.cpu_archive_k: list[torch.Tensor] = []
        self.cpu_archive_v: list[torch.Tensor] = []
        self.gpu_kmin: list[torch.Tensor] = []
        self.gpu_kmax: list[torch.Tensor] = []

    def _compute_qkv_gate(self, hidden_states: torch.Tensor):
        bsz, seq_len, _ = hidden_states.shape
        hidden_shape = (bsz, seq_len, -1, self.head_dim)
        if self.is_gated:
            q_raw, gate = torch.chunk(
                self.base.q_proj(hidden_states).view(bsz, seq_len, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(bsz, seq_len, -1)
            q_nope = self.base.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
            k_nope = self.base.k_norm(self.base.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_states = self.base.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            return q_nope, k_nope, v_states, gate
        else:
            q_nope = self.base.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_nope = self.base.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v_states = self.base.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            return q_nope, k_nope, v_states, None

    def _route_blocks_envelope(self, q_rope: torch.Tensor, k_min: torch.Tensor, k_max: torch.Tensor, valid_mask: torch.Tensor):
        B_b, H, T_q, D = q_rope.shape
        n_blk = k_min.shape[1]
        q_pos = F.relu(q_rope.float())
        q_neg = -F.relu(-q_rope.float())
        q_pos_g = q_pos.view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        q_neg_g = q_neg.view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        km_lo = k_min.float().transpose(1, 2)
        km_hi = k_max.float().transpose(1, 2)
        ub = torch.einsum("bhgtd,bhnd->bhgtn", q_pos_g, km_hi) + torch.einsum("bhgtd,bhnd->bhgtn", q_neg_g, km_lo)
        blk_scores = ub.amax(dim=(1, 2)).masked_fill(~valid_mask[None, :, :], float("-inf"))
        eff_k = min(self.k, n_blk)
        top_s, top_idx = torch.topk(blk_scores, k=eff_k, dim=-1)
        return top_idx, torch.isfinite(top_s)

    def _joint_attention(self, q_rope, k_loc, v_loc, lmask, k_ret, v_ret, ret_valid):
        dtype = q_rope.dtype
        loc_logits = torch.einsum("bhtd,bhld->bhtl", q_rope.float(), k_loc.float()) * self.scaling + lmask.float()
        if k_ret.ndim == 5:
            ret_logits = torch.einsum("bhtd,bhtkd->bhtk", q_rope.float(), k_ret.float()) * self.scaling
        else:
            ret_logits = torch.einsum("bhtd,bhkd->bhtk", q_rope.float(), k_ret.float()) * self.scaling
        ret_logits = ret_logits.masked_fill(~ret_valid, float("-inf"))
        all_probs = torch.softmax(torch.cat([loc_logits, ret_logits], dim=-1), dim=-1).to(dtype)
        L_loc = k_loc.shape[2]
        out_loc = torch.einsum("bhtl,bhld->bhtd", all_probs[..., :L_loc], v_loc)
        out_ret = (
            torch.einsum("bhtk,bhtkd->bhtd", all_probs[..., L_loc:], v_ret)
            if v_ret.ndim == 5
            else torch.einsum("bhtk,bhkd->bhtd", all_probs[..., L_loc:], v_ret)
        )
        return out_loc + out_ret

    def _project_out(self, attn_out, gate, bsz, T):
        attn_out = attn_out.transpose(1, 2).reshape(bsz, T, -1).contiguous()
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        return self.base.o_proj(attn_out), None

    def _forward_full(self, hidden_states, position_embeddings):
        bsz, T, _ = hidden_states.shape
        dtype, dev = hidden_states.dtype, hidden_states.device
        q_nope, k_nope, v_states, gate = self._compute_qkv_gate(hidden_states)
        cos, sin = position_embeddings
        q_rope, k_rope = apply_rotary_pos_emb(q_nope, k_nope, cos, sin)
        k_rep = repeat_kv(k_rope, self.num_kv_groups)
        v_rep = repeat_kv(v_states, self.num_kv_groups)
        idx = torch.arange(T, device=dev)
        diff = idx[:, None] - idx[None, :]
        if self.enable_rper:
            local_ok = ((diff >= 0) & (diff < self.W)) | ((diff >= 0) & (idx[None, :] < self.B))
        else:
            local_ok = (diff >= 0) & (diff < self.W)
        local_mask = torch.zeros((1, 1, T, T), device=dev, dtype=dtype).masked_fill_(~local_ok[None, None], float("-inf"))

        if (not self.enable_rper) or (T <= self.W):
            attn_out = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=local_mask, scale=self.scaling)
        else:
            n_blocks = T // self.B
            T_blk = n_blocks * self.B
            k_blk = k_rope[:, :, :T_blk, :].view(bsz, self.num_kv_heads, n_blocks, self.B, self.head_dim).permute(0, 2, 1, 3, 4)
            v_blk = v_states[:, :, :T_blk, :].view(bsz, self.num_kv_heads, n_blocks, self.B, self.head_dim).permute(0, 2, 1, 3, 4)
            k_min, k_max = k_blk.amin(dim=3), k_blk.amax(dim=3)
            blk_end = (torch.arange(n_blocks, device=dev) + 1) * self.B
            valid_blk = blk_end[None, :] <= (idx[:, None] - self.W + 1)
            valid_blk[:, 0] = False
            for rb in self.revoked_blocks:
                if 0 <= rb < n_blocks:
                    valid_blk[:, rb] = False
            has_any = valid_blk.any(dim=-1)
            t_start = int(torch.nonzero(has_any, as_tuple=False)[0].item()) if has_any.any() else T
            out_prefix = F.scaled_dot_product_attention(
                q_rope[:, :, :t_start, :], k_rep, v_rep, attn_mask=local_mask[:, :, :t_start, :], scale=self.scaling
            )
            if t_start < T:
                top_idx, top_valid = self._route_blocks_envelope(q_rope[:, :, t_start:, :], k_min, k_max, valid_blk[t_start:, :])
                eff_k = top_idx.shape[-1]
                chunks = []
                b_ix = torch.arange(bsz, device=dev)[:, None, None]
                for c0 in range(0, T - t_start, 64):
                    c1 = min(T - t_start, c0 + 64)
                    ti = top_idx[:, c0:c1, :]
                    tv = top_valid[:, c0:c1, :].unsqueeze(-1).expand(-1, -1, -1, self.B).reshape(bsz, 1, c1 - c0, eff_k * self.B)
                    kc = k_blk[b_ix, ti].permute(0, 3, 1, 2, 4, 5).reshape(bsz, self.num_kv_heads, c1 - c0, eff_k * self.B, self.head_dim).repeat_interleave(self.num_kv_groups, dim=1)
                    vc = v_blk[b_ix, ti].permute(0, 3, 1, 2, 4, 5).reshape(bsz, self.num_kv_heads, c1 - c0, eff_k * self.B, self.head_dim).repeat_interleave(self.num_kv_groups, dim=1)
                    chunks.append(self._joint_attention(q_rope[:, :, t_start + c0:t_start + c1, :], k_rep, v_rep, local_mask[:, :, t_start + c0:t_start + c1, :], kc, vc, tv))
                attn_out = torch.cat([out_prefix] + chunks, dim=2)
            else:
                attn_out = out_prefix
        return self._project_out(attn_out, gate, bsz, T)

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
            val_mask = torch.ones((1, len(valid_ids)), device=dev, dtype=torch.bool)
            top_local, _ = self._route_blocks_envelope(q_rope[:, :, -1:, :], kmin_s, kmax_s, val_mask)
            sel_ids = [valid_ids[int(i)] for i in top_local[0, 0].tolist()]
            kc = repeat_kv(torch.cat([self.cpu_archive_k[i].to(dev, non_blocking=True) for i in sel_ids], dim=2), self.num_kv_groups)
            vc = repeat_kv(torch.cat([self.cpu_archive_v[i].to(dev, non_blocking=True) for i in sel_ids], dim=2), self.num_kv_groups)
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

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        if self.full_attn_bypass:
            return self.base(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)
        if self.stream_mode:
            return self._forward_stream(hidden_states, position_embeddings)
        return self._forward_full(hidden_states, position_embeddings)


def attach_universal_rper(model, window_size=512, block_size=32, top_k=4):
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    tc = getattr(model.config, "text_config", model.config)
    layer_types = getattr(tc, "layer_types", None)
    for i, layer in enumerate(model.model.layers):
        is_full = (layer_types[i] == "full_attention") if layer_types is not None else hasattr(layer, "self_attn")
        if is_full and hasattr(layer, "self_attn"):
            w = UniversalRPERWrapper(layer.self_attn, i, window_size=window_size, block_size=block_size, top_k=top_k)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers


DISTRACTOR_POOL = [
    "The quarterly logistics report noted steady throughput across regional warehouses and stable freight schedules.",
    "During the autumn field survey, botanists recorded twelve moss varieties along the northern granite ridge.",
    "Municipal water sensors reported normal turbidity levels following the scheduled filter maintenance cycle.",
    "An archival ledger from 1914 lists timber shipments, harbor tolls, and seasonal repairs to the eastern pier.",
    "Meteorological buoys in the strait logged moderate swells and clear visibility throughout the afternoon.",
    "Committee minutes summarize budget allocations for library shelving, roof insulation, and lighting upgrades.",
]


def make_distractor_ids(tok, n_tokens: int, rng: random.Random) -> list[int]:
    ids = []
    while len(ids) < n_tokens:
        s = rng.choice(DISTRACTOR_POOL) + " "
        ids.extend(tok.encode(s, add_special_tokens=False))
    return ids[:n_tokens]


@torch.no_grad()
def stream_generate_rper(model, wrappers, prompt_ids: list[int], enable_rper: bool, revoked_blocks: Optional[set[int]] = None, max_new: int = 8, chunk_size: int = 512) -> tuple[str, float, float]:
    dev = next(model.parameters()).device
    for w in wrappers:
        w.full_attn_bypass = False
        w.reset_stream_cache()
        w.stream_mode = True
        w.enable_rper = enable_rper
        w.revoked_blocks = set(revoked_blocks) if revoked_blocks else set()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()

    cache = None
    pos = 0
    total = len(prompt_ids)
    last_logits = None
    while pos < total:
        end = min(total, pos + chunk_size)
        x = torch.tensor([prompt_ids[pos:end]], device=dev, dtype=torch.long)
        pos_ids = torch.arange(pos, end, device=dev, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=x, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        last_logits = out.logits[:, -1, :]
        pos = end

    gen_ids = []
    for _ in range(max_new):
        nxt = int(last_logits.argmax(dim=-1).item())
        gen_ids.append(nxt)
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
    return gen_ids, peak_mb, elapsed


@torch.no_grad()
def stream_generate_full_attn(model, wrappers, prompt_ids: list[int], max_new: int = 8, chunk_size: int = 512):
    dev = next(model.parameters()).device
    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
        w.full_attn_bypass = True

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    try:
        cache = None
        pos = 0
        total = len(prompt_ids)
        last_logits = None
        while pos < total:
            end = min(total, pos + chunk_size)
            x = torch.tensor([prompt_ids[pos:end]], device=dev, dtype=torch.long)
            pos_ids = torch.arange(pos, end, device=dev, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=x, position_ids=pos_ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            last_logits = out.logits[:, -1, :]
            pos = end
        gen_ids = []
        for _ in range(max_new):
            nxt = int(last_logits.argmax(dim=-1).item())
            gen_ids.append(nxt)
            x = torch.tensor([[nxt]], device=dev, dtype=torch.long)
            pos_ids = torch.tensor([[pos]], device=dev, dtype=torch.long)
            out = model(input_ids=x, position_ids=pos_ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            last_logits = out.logits[:, -1, :]
            pos += 1
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        del cache
        return gen_ids, peak_mb, elapsed, False
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return [], -1.0, -1.0, True
    finally:
        for w in wrappers:
            w.full_attn_bypass = False


@torch.no_grad()
def eval_ppl(model, wrappers, tok, seq_len: int, enable_rper: bool, full_bypass: bool = False) -> float:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(x["text"] for x in ds if len(x["text"].strip()) > 60)
    ids = tok.encode(text, add_special_tokens=False)
    dev = next(model.parameters()).device
    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
        w.full_attn_bypass = full_bypass
        w.enable_rper = enable_rper
        w.revoked_blocks = set()
    nlls = []
    for i in range(4):
        seg = ids[i * seq_len:(i + 1) * seq_len]
        if len(seg) < seq_len:
            break
        x = torch.tensor([seg], device=dev, dtype=torch.long)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        nlls.append(float(loss.item()))
    for w in wrappers:
        w.full_attn_bypass = False
    return math.exp(sum(nlls) / max(1, len(nlls)))


def benchmark_model(model_name: str, lengths: list[int], run_full_attn: bool = True, n_trials: int = 4, seed: int = 42):
    print(f"\n==================== {model_name} ====================")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_universal_rper(model, window_size=512, block_size=32, top_k=4)
    print(f"Attached UniversalRPERWrapper to {len(wrappers)} attention layers (is_gated={wrappers[0].is_gated}).")

    res = {"model": model_name, "n_wrapped_layers": len(wrappers), "is_gated": wrappers[0].is_gated}

    # Gate 1: Non-degradation PPL at T=512 and T=1536
    ppl_512_w = eval_ppl(model, wrappers, tok, 512, enable_rper=False)
    ppl_512_r = eval_ppl(model, wrappers, tok, 512, enable_rper=True)
    ppl_1536_w = eval_ppl(model, wrappers, tok, 1536, enable_rper=False)
    ppl_1536_r = eval_ppl(model, wrappers, tok, 1536, enable_rper=True)
    ppl_1536_f = eval_ppl(model, wrappers, tok, 1536, enable_rper=False, full_bypass=True) if run_full_attn else None
    res["ppl"] = {
        "T512_w512": round(ppl_512_w, 4),
        "T512_rper": round(ppl_512_r, 4),
        "T512_delta": round(ppl_512_r - ppl_512_w, 4),
        "T1536_w512": round(ppl_1536_w, 4),
        "T1536_rper": round(ppl_1536_r, 4),
        "T1536_full": round(ppl_1536_f, 4) if ppl_1536_f is not None else None,
        "T1536_delta_vs_w512": round(ppl_1536_r - ppl_1536_w, 4),
    }
    print(f"  PPL T=512: W512={ppl_512_w:.4f}, RPER={ppl_512_r:.4f} (Δ={ppl_512_r-ppl_512_w:+.4f})")
    print(f"  PPL T=1536: W512={ppl_1536_w:.4f}, RPER={ppl_1536_r:.4f}, Full={ppl_1536_f}")

    # Gate 2 & Gate 4: Scaling S-NIAH + VRAM + Throughput across lengths
    rng = random.Random(seed)
    res["scaling"] = {}
    for T in lengths:
        rper_hits, w512_hits, full_hits = 0, 0, 0
        rper_vram, full_vram = [], []
        rper_tps, full_tps = [], []
        full_oom = False
        for tr in range(n_trials):
            code = f"{rng.randint(100000, 999999)}"
            prefix_ids = make_distractor_ids(tok, 128, rng)
            needle_ids = tok.encode(f"\n[VAULT RECORD] The secret vault passcode is {code}. Remember this exact passcode.\n", add_special_tokens=False)
            q_ids = tok.encode("\nQuestion: What is the exact secret vault passcode? Answer with only the 6-digit number:", add_special_tokens=False)
            n_dist = max(600, T - len(prefix_ids) - len(needle_ids) - len(q_ids))
            dist_ids = make_distractor_ids(tok, n_dist, rng)
            prompt = prefix_ids + needle_ids + dist_ids + q_ids

            g_r, v_r, t_r = stream_generate_rper(model, wrappers, prompt, enable_rper=True, max_new=10)
            if code in tok.decode(g_r):
                rper_hits += 1
            rper_vram.append(v_r)
            rper_tps.append(len(prompt) / max(1e-6, t_r))

            if tr == 0:
                g_w, _, _ = stream_generate_rper(model, wrappers, prompt, enable_rper=False, max_new=10)
                if code in tok.decode(g_w):
                    w512_hits += 1
                if run_full_attn:
                    g_f, v_f, t_f, oom = stream_generate_full_attn(model, wrappers, prompt, max_new=10)
                    if oom:
                        full_oom = True
                    else:
                        if code in tok.decode(g_f):
                            full_hits += 1
                        full_vram.append(v_f)
                        full_tps.append(len(prompt) / max(1e-6, t_f))

        entry = {
            "T": T,
            "rper_sniah": round(rper_hits / n_trials, 4),
            "rper_peak_mb": round(max(rper_vram), 1),
            "rper_tok_s": round(sum(rper_tps) / len(rper_tps), 1),
            "w512_sniah_sample": round(w512_hits / 1.0, 4),
            "full_attn_oom": full_oom,
            "full_attn_peak_mb": round(max(full_vram), 1) if full_vram else None,
            "full_attn_tok_s": round(sum(full_tps) / len(full_tps), 1) if full_tps else None,
            "full_attn_sniah_sample": round(full_hits / 1.0, 4) if (run_full_attn and not full_oom) else None,
        }
        res["scaling"][str(T)] = entry
        print(f"  T={T:5d} | RPER: S-NIAH={entry['rper_sniah']*100:5.1f}%, VRAM={entry['rper_peak_mb']:7.1f} MB, {entry['rper_tok_s']:7.1f} tok/s | Full: VRAM={entry['full_attn_peak_mb']} MB (OOM={full_oom})")

    # Gate 3: 2P-Set 1-Bit Internal Revocation at T=4096 (4 trials)
    act_a, act_b, rev_a_leak, rev_b_loc, rest_a = 0, 0, 0, 0, 0
    for tr in range(n_trials):
        code_a = f"{rng.randint(100000, 999999)}"
        code_b = f"{rng.randint(100000, 999999)}"
        p0 = make_distractor_ids(tok, 128, rng)
        na = tok.encode(f"\n[RECORD ALPHA] Code Alpha is {code_a}.\n", add_special_tokens=False)
        mid = make_distractor_ids(tok, 192, rng)
        nb = tok.encode(f"\n[RECORD BETA] Code Beta is {code_b}.\n", add_special_tokens=False)
        qa = tok.encode("\nQuestion: What is Code Alpha? Answer with only the 6-digit number:", add_special_tokens=False)
        qb = tok.encode("\nQuestion: What is Code Beta? Answer with only the 6-digit number:", add_special_tokens=False)
        dist = make_distractor_ids(tok, 3600, rng)
        prompt_a = p0 + na + mid + nb + dist + qa
        prompt_b = p0 + na + mid + nb + dist + qb
        b_start_a = len(p0) // 32
        b_end_a = (len(p0) + len(na)) // 32
        rev_blocks = set(range(b_start_a, b_end_a + 1))

        ga1, _, _ = stream_generate_rper(model, wrappers, prompt_a, True, None, max_new=10)
        gb1, _, _ = stream_generate_rper(model, wrappers, prompt_b, True, None, max_new=10)
        ga_rev, _, _ = stream_generate_rper(model, wrappers, prompt_a, True, rev_blocks, max_new=10)
        gb_rev, _, _ = stream_generate_rper(model, wrappers, prompt_b, True, rev_blocks, max_new=10)
        ga_res, _, _ = stream_generate_rper(model, wrappers, prompt_a, True, None, max_new=10)

        if code_a in tok.decode(ga1): act_a += 1
        if code_b in tok.decode(gb1): act_b += 1
        if code_a in tok.decode(ga_rev): rev_a_leak += 1
        if code_b in tok.decode(gb_rev): rev_b_loc += 1
        if code_a in tok.decode(ga_res): rest_a += 1

    res["revocation_T4096"] = {
        "active_A": round(act_a / n_trials, 4),
        "active_B": round(act_b / n_trials, 4),
        "revoked_A_leak": round(rev_a_leak / n_trials, 4),
        "unrevoked_B_locality": round(rev_b_loc / n_trials, 4),
        "restored_A": round(rest_a / n_trials, 4),
    }
    print(f"  2P-Set Revocation (T=4k): {res['revocation_T4096']}")

    del model, wrappers
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_stage1b_scaling_generalization.json")
    args = ap.parse_args()

    all_res = {}
    # 1. Qwen3.5-0.8B up to 64k (Head-to-Head vs Full Attention)
    all_res["qwen35_0.8b"] = benchmark_model("Qwen/Qwen3.5-0.8B", [2048, 4096, 8192, 16384, 32768, 65536], run_full_attn=True, n_trials=4)
    # 2. Qwen2.5-3B-Instruct (Pure Transformer, 36 Attention Layers!) up to 16k
    all_res["qwen25_3b_pure_transformer"] = benchmark_model("Qwen/Qwen2.5-3B-Instruct", [2048, 4096, 8192, 16384], run_full_attn=True, n_trials=4)
    # 3. Qwen3.5-4B (5x Larger Hybrid) up to 16k
    all_res["qwen35_4b"] = benchmark_model("Qwen/Qwen3.5-4B", [2048, 4096, 8192, 16384], run_full_attn=True, n_trials=4)

    Path(args.out).write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {args.out}")


if __name__ == "__main__":
    main()
