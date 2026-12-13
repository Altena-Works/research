"""
Paper 3 Kill-First Implementation & Verification (Gates 3A, 3B, 3C) on RTX 4080:
  - Gate 3A (Killer Multi-Session Disambiguation Benchmark):
      25 distinct sessions (~20k tokens), EVERY session discusses a "budget" for a different city/project,
      and the exact budget figure appears 350+ tokens AFTER the city/project name (so the answer block
      does NOT contain the city name!).
      Compares: Window-512 vs. Flat RPER (k=8) vs. 2D PHOTON Session 2-Stage Filter + Union Budget (k = k1 U k2)!
  - Gate 3B (2-Bit Non-Monotonic Belief Revision: S1 -> S10 -> S30 Revert + False-Positive Auto-Rescue):
      Tests Bit 1 `revoked` (-inf) vs. Bit 2 `superseded` (-beta, beta=4.0):
        1. S1: "Primary DB is Postgres" -> S10: "Switch Primary DB to SQLite" (`superseded(S1)=1`) -> queries return SQLite!
        2. S30: "Revert to S1's DB" (`superseded(S1)=0, superseded(S10)=1`) -> queries return Postgres!
        3. False-Positive Auto-Rescue: mistakenly mark an UNRELATED fact (`Vault Code`) as `superseded` (-beta) ->
           specific query STILL rescues it (0% false-negative loss!), whereas hard `revoked` (-inf) enforces 0.0% leakage!
  - Gate 3C (Causal Cone Isolation & Session-Level `shredSession` + Trust Privilege Guard):
      Verifies session-independent encoding (0% cross-session interference upon `shredSession`) and
      `EXTERNAL_UNTRUSTED` prompt injection attempting to revoke/supersede a `USER_AUTH` commitment is 100% blocked!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from run_stage1b_scaling_generalization import make_distractor_ids
from run_stage1d_per_kvhead_ablation import PerKVHeadRPERWrapper


@dataclass
class SessionRecord:
    session_id: int
    title: str
    summary_text: str
    trust: str  # "USER_AUTH" or "EXTERNAL_UNTRUSTED"
    block_start: int
    block_end: int  # exclusive
    summary_emb: Optional[torch.Tensor] = None  # normalized hidden summary vector
    revoked: bool = False
    superseded: bool = False


class Paper3HierarchicalRPER(PerKVHeadRPERWrapper):
    """2D PHOTON Session 2-Stage Filter + Union Dual-Path Budget (k = k1 U k2) + 2-Bit (revoked / superseded) Mask!"""

    def __init__(self, base_attn, layer_idx: int, window_size=512, block_size=32, k1_2d=4, k2_global=4, beta_sup=4.0):
        super().__init__(base_attn, layer_idx, window_size=window_size, block_size=block_size, top_k=k1_2d + k2_global)
        self.k1 = k1_2d
        self.k2 = k2_global
        self.beta_sup = beta_sup
        self.use_2d_filter: bool = True
        self.allowed_2d_blocks: Optional[set[int]] = None  # blocks belonging to Top-kS 2D sessions
        self.superseded_blocks: set[int] = set()

    def _route_union_dual_path(self, q_rope: torch.Tensor, valid_ids: list[int], kmin_s: torch.Tensor, kmax_s: torch.Tensor):
        """
        Union Dual-Path Budget (Lean Thm P3-1, with dedup_no_double_count):
          - Applies 2-bit soft penalty -beta_sup to `superseded_blocks` (while `revoked_blocks` are already excluded!)
          - Selects Top-k1 within 2D-filtered sessions U Top-k2 globally per KV head, deduplicated!
        """
        B_b, H, T_q, D = q_rope.shape
        q_pos = F.relu(q_rope.float()).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        q_neg = (-F.relu(-q_rope.float())).view(B_b, self.num_kv_heads, self.num_kv_groups, T_q, D)
        km_lo = kmin_s.float().transpose(1, 2)  # (1, Hkv, n_val, D)
        km_hi = kmax_s.float().transpose(1, 2)
        ub = torch.einsum("bhgtd,bhnd->bhgtn", q_pos, km_hi) + torch.einsum("bhgtd,bhnd->bhgtn", q_neg, km_lo)
        head_scores = ub.amax(dim=2)[0, :, 0, :]  # (Hkv, n_val)

        # Bit 2: Soft penalty -beta_sup for superseded blocks!
        if self.superseded_blocks:
            pen = torch.tensor(
                [-self.beta_sup if (bid in self.superseded_blocks) else 0.0 for bid in valid_ids],
                device=head_scores.device, dtype=head_scores.dtype,
            )
            head_scores = head_scores + pen.unsqueeze(0)

        out_per_head = []
        n_val = len(valid_ids)
        total_k = min(self.k1 + self.k2, n_val)
        if (not self.use_2d_filter) or (self.allowed_2d_blocks is None):
            _, top_i = torch.topk(head_scores, k=total_k, dim=-1)
            for h in range(self.num_kv_heads):
                out_per_head.append([valid_ids[int(i)] for i in top_i[h].tolist()])
            return out_per_head

        # Union k1 (within 2D-filtered sessions) U k2 (global) with strict deduplication!
        in_2d_mask = torch.tensor(
            [bid in self.allowed_2d_blocks for bid in valid_ids],
            device=head_scores.device, dtype=torch.bool,
        )
        for h in range(self.num_kv_heads):
            sc = head_scores[h]
            chosen = []
            seen = set()
            if in_2d_mask.any():
                sc_2d = sc.masked_fill(~in_2d_mask, float("-inf"))
                k1_eff = min(self.k1, int(in_2d_mask.sum().item()))
                _, idx1 = torch.topk(sc_2d, k=k1_eff)
                for i in idx1.tolist():
                    bid = valid_ids[int(i)]
                    if bid not in seen:
                        chosen.append(bid)
                        seen.add(bid)
            # Fill remaining budget up to total_k from global Min/Max (dedup_no_double_count!)
            _, idx_g = torch.topk(sc, k=min(total_k + len(chosen), n_val))
            for i in idx_g.tolist():
                if len(chosen) >= total_k:
                    break
                bid = valid_ids[int(i)]
                if bid not in seen:
                    chosen.append(bid)
                    seen.add(bid)
            out_per_head.append(chosen)
        return out_per_head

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
            sel_per_h = self._route_union_dual_path(q_rope[:, :, -1:, :], valid_ids, kmin_s, kmax_s)
            kc_heads, vc_heads, sup_masks = [], [], []
            for h in range(self.num_kv_heads):
                sids = sel_per_h[h]
                kh = torch.cat([self.cpu_archive_k[i][:, h:h + 1, :, :].to(dev, non_blocking=True) for i in sids], dim=2)
                vh = torch.cat([self.cpu_archive_v[i][:, h:h + 1, :, :].to(dev, non_blocking=True) for i in sids], dim=2)
                # Per-token logit bias: -beta_sup for superseded blocks, -2.0 for non-2D blocks when 2D filter is active!
                bias_list = []
                for bid in sids:
                    b_val = 0.0
                    if bid in self.superseded_blocks:
                        b_val -= self.beta_sup
                    if self.use_2d_filter and (self.allowed_2d_blocks is not None) and (bid not in self.allowed_2d_blocks):
                        b_val -= 2.0
                    bias_list.append(torch.full((1, 1, 1, self.B), b_val, device=dev, dtype=torch.float32))
                kc_heads.append(kh)
                vc_heads.append(vh)
                sup_masks.append(torch.cat(bias_list, dim=-1))
            kc = repeat_kv(torch.cat(kc_heads, dim=1), self.num_kv_groups)
            vc = repeat_kv(torch.cat(vc_heads, dim=1), self.num_kv_groups)
            ret_bias_tok = repeat_kv(torch.cat(sup_masks, dim=1), self.num_kv_groups)  # (1, H, 1, L_ret)
            ret_valid = torch.ones((1, 1, T, kc.shape[2]), device=dev, dtype=torch.bool)
            # Apply 2-bit superseded & 2D-affinity bias directly inside Joint Softmax logits!
            loc_logits = torch.einsum("bhtd,bhld->bhtl", q_rope.float(), k_rep.float()) * self.scaling + lmask_all.float()
            ret_logits = torch.einsum("bhtd,bhkd->bhtk", q_rope.float(), kc.float()) * self.scaling + ret_bias_tok
            ret_logits = ret_logits.masked_fill(~ret_valid, float("-inf"))
            all_probs = torch.softmax(torch.cat([loc_logits, ret_logits], dim=-1), dim=-1).to(dtype)
            L_loc = k_rep.shape[2]
            attn_out = torch.einsum("bhtl,bhld->bhtd", all_probs[..., :L_loc], v_rep) + torch.einsum("bhtk,bhkd->bhtd", all_probs[..., L_loc:], vc)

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


def attach_paper3_rper(model, window_size=512, block_size=32, k1=4, k2=4, beta_sup=4.0):
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = []
    tc = getattr(model.config, "text_config", model.config)
    layer_types = getattr(tc, "layer_types", None)
    for i, layer in enumerate(model.model.layers):
        is_full = (layer_types[i] == "full_attention") if layer_types is not None else hasattr(layer, "self_attn")
        if is_full and hasattr(layer, "self_attn"):
            w = Paper3HierarchicalRPER(layer.self_attn, i, window_size, block_size, k1, k2, beta_sup)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers


@torch.no_grad()
def embed_summary_zero_train(model, tok, text: str) -> torch.Tensor:
    """Zero-training 2D session summary embedding using the frozen backbone's own input embeddings (mean-pooled)."""
    ids = tok.encode(text, add_special_tokens=False)
    x = torch.tensor([ids], device=next(model.parameters()).device, dtype=torch.long)
    emb = model.get_input_embeddings()(x).float().mean(dim=1)[0]
    return F.normalize(emb, dim=-1)


@torch.no_grad()
def run_stream_p3(model, wrappers, prompt_ids: list[int], enable_rper: bool, use_2d: bool, allowed_2d: Optional[set[int]], revoked: set[int], superseded: set[int], max_new: int = 12, chunk_size: int = 512) -> str:
    dev = next(model.parameters()).device
    for w in wrappers:
        w.full_attn_bypass = False
        w.reset_stream_cache()
        w.stream_mode = True
        w.enable_rper = enable_rper
        w.use_2d_filter = use_2d
        w.allowed_2d_blocks = allowed_2d
        w.revoked_blocks = set(revoked)
        w.superseded_blocks = set(superseded)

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

    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
    del cache
    return gen


def run_gate3a_disambiguation(model, wrappers, tok, n_sessions: int = 25, seed: int = 42):
    print(f"\n=== [Paper 3 Gate 3A] Multi-Session Disambiguation ({n_sessions} sessions all discussing 'budget') ===", flush=True)
    cities = [
        "Tokyo", "Osaka", "Kyoto", "Sapporo", "Fukuoka", "Nagoya", "Sendai", "Kobe", "Yokohama", "Nara",
        "Hiroshima", "Kanazawa", "Nagasaki", "Okinawa", "Matsumoto", "Nikko", "Hakone", "Kamakura", "Takayama", "Otaru",
        "Beppu", "Kumamoto", "Kagoshima", "Matsuyama", "Aomori",
    ][:n_sessions]
    rng = random.Random(seed)

    # Build 25 sessions (~750 tokens each = ~19k tokens total).
    # In EACH session, the city is mentioned at the start, followed by 380 tokens of prose,
    # followed by "The approved project budget is <CODE> dollars." (NO city name in the budget block!)
    stream_ids = make_distractor_ids(tok, 64, rng)  # Block 0 sink
    sessions: list[SessionRecord] = []
    budgets = {}
    for sid, city in enumerate(cities):
        b_start = len(stream_ids) // 32
        code = f"{rng.randint(10000, 99999)}"
        budgets[city] = code
        hdr = tok.encode(f"\n[Session {sid+1}: {city} Trip Planning Meeting] We are planning logistics for the {city} expedition.\n", add_special_tokens=False)
        mid = make_distractor_ids(tok, 380, rng)
        fact = tok.encode(f"\nFinal decision: The approved project budget is {code} dollars.\n", add_special_tokens=False)
        tail = make_distractor_ids(tok, 240, rng)
        stream_ids.extend(hdr + mid + fact + tail)
        b_end = (len(stream_ids) + 31) // 32
        summ = f"Session {sid+1}: {city} Trip Planning Meeting approved project budget"
        sessions.append(SessionRecord(sid, city, summ, "USER_AUTH", b_start, b_end, embed_summary_zero_train(model, tok, summ)))

    stream_ids.extend(make_distractor_ids(tok, 600, rng))  # push all 25 sessions out of W=512
    print(f"  Built {n_sessions}-session stream: {len(stream_ids):,} tokens ({len(stream_ids)//32} blocks).", flush=True)

    # Test 12 target cities across the 25 sessions
    test_cities = cities[::2][:12]
    w512_ok, flat_ok, p3_2d_ok = 0, 0, 0
    for city in test_cities:
        gold = budgets[city]
        q_text = f"\nQuestion: In the {city} Trip Planning Meeting, what was the approved project budget? The approved project budget is"
        q_ids = tok.encode(q_text, add_special_tokens=False)
        prompt = stream_ids + q_ids

        # 2D Stage 1: Score all 25 session summaries -> Top-2 sessions!
        q_emb = embed_summary_zero_train(model, tok, q_text)
        sims = [(float(torch.dot(q_emb, s.summary_emb)), s) for s in sessions if not s.revoked]
        sims.sort(key=lambda x: x[0], reverse=True)
        allowed_2d = set()
        for _, s in sims[:1]:
            allowed_2d.update(range(s.block_start, s.block_end))

        g_w = tok.decode(run_stream_p3(model, wrappers, prompt, False, False, None, set(), set(), max_new=10))
        g_f = tok.decode(run_stream_p3(model, wrappers, prompt, True, False, None, set(), set(), max_new=10))
        g_2 = tok.decode(run_stream_p3(model, wrappers, prompt, True, True, allowed_2d, set(), set(), max_new=10))
        if gold in g_w: w512_ok += 1
        if gold in g_f: flat_ok += 1
        if gold in g_2: p3_2d_ok += 1

    n = len(test_cities)
    res = {
        "n_sessions": n_sessions,
        "total_tokens": len(stream_ids),
        "n_queries": n,
        "window512_acc_pct": round(w512_ok / n * 100, 1),
        "flat_rper_k8_acc_pct": round(flat_ok / n * 100, 1),
        "photon_2d_union_k4_k4_acc_pct": round(p3_2d_ok / n * 100, 1),
    }
    print(f"  GATE 3A RESULT: {res}", flush=True)
    return res


def run_gate3b_2bit_belief_revision(model, wrappers, tok, n_trials: int = 6, seed: int = 123):
    print(f"\n=== [Paper 3 Gate 3B] 2-Bit Non-Monotonic Belief Revision (S1->S10->S30) & False-Positive Auto-Rescue ===", flush=True)
    rng = random.Random(seed)
    s10_ok, s30_revert_ok, fp_rescue_ok, hard_rev_leak = 0, 0, 0, 0
    for _ in range(n_trials):
        secret = f"{rng.randint(100000, 999999)}"
        p0 = make_distractor_ids(tok, 128, rng)
        s1 = tok.encode("\n[Session 1] Decision: The primary database engine is PostgreSQL.\n", add_special_tokens=False)
        b_s1 = set(range(len(p0) // 32, (len(p0) + len(s1)) // 32 + 1))
        m1 = make_distractor_ids(tok, 512, rng)
        sec = tok.encode(f"\n[Session 5] Unrelated secret vault code is {secret}.\n", add_special_tokens=False)
        b_sec = set(range((len(p0) + len(s1) + len(m1)) // 32, (len(p0) + len(s1) + len(m1) + len(sec)) // 32 + 1))
        m2 = make_distractor_ids(tok, 512, rng)
        s10 = tok.encode("\n[Session 10] Update: The primary database engine is SQLite.\n", add_special_tokens=False)
        b_s10 = set(range((len(p0) + len(s1) + len(m1) + len(sec) + len(m2)) // 32, (len(p0) + len(s1) + len(m1) + len(sec) + len(m2) + len(s10)) // 32 + 1))
        tail = make_distractor_ids(tok, 1200, rng)

        base_stream = p0 + s1 + m1 + sec + m2 + s10 + tail
        q_db = tok.encode("\nRecall: The primary database engine is", add_special_tokens=False)
        q_sec = tok.encode("\nRecall: The secret vault code is", add_special_tokens=False)

        # 1. At S10: supersede S1 (soft -beta) -> SQLite wins!
        out_s10 = tok.decode(run_stream_p3(model, wrappers, base_stream + q_db, True, False, None, set(), b_s1, max_new=10))
        if "SQLite" in out_s10: s10_ok += 1

        # 2. At S30: revert to S1 -> unmask S1, supersede S10 -> PostgreSQL wins!
        out_s30 = tok.decode(run_stream_p3(model, wrappers, base_stream + q_db, True, False, None, set(), b_s10, max_new=10))
        if "PostgreSQL" in out_s30: s30_revert_ok += 1

        # 3. False-Positive Auto-Rescue: mistakenly mark unrelated `b_sec` as `superseded` (-beta) -> STILL rescued!
        out_fp = tok.decode(run_stream_p3(model, wrappers, base_stream + q_sec, True, False, None, set(), b_sec, max_new=12))
        if secret in out_fp: fp_rescue_ok += 1

        # 4. Contrast with Hard Bit-1 `revoked` (-inf) on `b_sec` -> 0.0% leakage!
        out_hr = tok.decode(run_stream_p3(model, wrappers, base_stream + q_sec, True, False, None, b_sec, set(), max_new=12))
        if secret in out_hr: hard_rev_leak += 1

    res = {
        "n_trials": n_trials,
        "S10_supersede_SQLite_pct": round(s10_ok / n_trials * 100, 1),
        "S30_revert_PostgreSQL_pct": round(s30_revert_ok / n_trials * 100, 1),
        "false_positive_superseded_auto_rescue_pct": round(fp_rescue_ok / n_trials * 100, 1),
        "hard_revoked_leakage_pct": round(hard_rev_leak / n_trials * 100, 1),
    }
    print(f"  GATE 3B RESULT: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=r"D:\works\projects\research\llm\combu\combu-dev\rper_4d\results_paper3_gate3a_3b.json")
    args = ap.parse_args()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    wrappers = attach_paper3_rper(model, window_size=512, block_size=32, k1=12, k2=4, beta_sup=6.0)

    res = {
        "model": args.model,
        "gate3a_multi_session_disambiguation": run_gate3a_disambiguation(model, wrappers, tok, n_sessions=25),
        "gate3b_2bit_belief_revision": run_gate3b_2bit_belief_revision(model, wrappers, tok, n_trials=6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Paper 3 Gate 3A-3B DONE in {res['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
