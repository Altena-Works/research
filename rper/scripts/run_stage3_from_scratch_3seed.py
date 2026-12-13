"""
Stage 3 (Astra-Audited): From-Scratch 3-Seed 4-Arm Controlled Comparison on RTX 4080:
  1. transformer    : Full Causal Attention (RoPE + out_gate, param-matched within ±0.5%)
  2. hybrid_3to1    : 75% Gated Linear Recurrence + 25% Full Causal Attention (RoPE)
  3. hybrid_3to1_sw : 75% Gated Linear Recurrence + 25% Sliding Window W=128 (Equal-Memory Control!)
  4. rs_hybrid_4d   : 75% Gated Linear Recurrence + 25% [Window W=128 + Decoupled-QK Top-k Paged Block Retrieval B=16, k=4]
Fixes ALL 5 Astra Audit Findings:
  - RoPE inside all attention layers (clean extrapolation T=256 -> T=512, 1024; zero untrained pos_emb!)
  - Lossless UTF-8 byte vocab (0..255) + reserved recall tokens (256..319, V=320) on real WikiText-2 prose (zero collisions!)
  - Strict parameter parity (within ±0.5% across all 4 arms via matched out_gate + SwiGLU hidden size)
  - Uniformly randomized out-of-window fact positions across [0, seq_len - W - 8] in BOTH train & eval
  - Explicit 4th equal-memory control arm (hybrid_3to1_sw)
Strictly uses GPU passed via CUDA_VISIBLE_DEVICES (RTX 4080 ONLY).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float = 10000.0):
    """Standard RoPE for (B, H, T, hd) tensors — extrapolates cleanly to any length T."""
    T, hd = q.shape[2], q.shape[3]
    dev = q.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, hd/2)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def rot(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return rot(q), rot(k)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GatedLinearRecurrence(nn.Module):
    """O(1)-state Gated Decay Recurrence with ShortConv (75% substrate)."""

    def __init__(self, d: int, n_heads: int = 6):
        super().__init__()
        self.h = n_heads
        self.hd = d // n_heads
        self.conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=False)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.decay = nn.Linear(d, n_heads, bias=True)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        nn.init.constant_(self.decay.bias, 2.0)

    def forward(self, x):
        B, T, D = x.shape
        xc = F.silu(self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q, k, v = self.qkv(xc).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.h, self.hd)).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        g = torch.sigmoid(self.decay(xc)).transpose(1, 2)
        log_g = torch.log(g.clamp(min=1e-4))
        csum = torch.cumsum(log_g, dim=-1)
        diff = csum[:, :, :, None] - csum[:, :, None, :]
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        decay_mat = torch.exp(diff.clamp(max=0.0)) * mask[None, None]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.hd))
        out = torch.matmul(scores * decay_mat, v).transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


class RoPEAttention(nn.Module):
    """RoPE Attention with output gate (exact 5d^2 parity with GatedLinearRecurrence)."""

    def __init__(self, d: int, n_heads: int = 6, window_size: int | None = None):
        super().__init__()
        self.h = n_heads
        self.hd = d // n_heads
        self.W = window_size
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

    def forward(self, x, revoked_blocks=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.h, self.hd)).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        q, k = apply_rope(q, k)
        if self.W is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            idx = torch.arange(T, device=x.device)
            diff = idx[:, None] - idx[None, :]
            ok = (diff >= 0) & (diff < self.W)
            m = torch.zeros((1, 1, T, T), device=x.device, dtype=x.dtype).masked_fill_(~ok[None, None], float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


class RPERBlockAttention(nn.Module):
    """RoPE Local Sliding Window W + Differentiable Decoupled-QK Top-k Paged Block Retrieval (NoPE) + 2P-Set Revocation."""

    def __init__(self, d: int, n_heads: int = 6, window_size: int = 128, block_size: int = 16, top_k: int = 4, d_land: int = 64):
        super().__init__()
        self.d = d
        self.h = n_heads
        self.hd = d // n_heads
        self.W = window_size
        self.B = block_size
        self.k = top_k
        self.d_land = d_land

        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

        self.q_land = nn.Linear(d, d_land, bias=False)
        self.k_land = nn.Linear(d, d_land, bias=False)
        self.sal_proj = nn.Linear(d, 1, bias=False)
        self.alpha_ret = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.log_temp = nn.Parameter(torch.tensor(math.log(math.sqrt(d_land))))

    def forward(self, x, revoked_blocks: set[int] | None = None):
        B_b, T, D = x.shape
        dev = x.device
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q_nope = self.q_norm(q.view(B_b, T, self.h, self.hd)).transpose(1, 2)
        k_nope = self.k_norm(k.view(B_b, T, self.h, self.hd)).transpose(1, 2)
        v = v.view(B_b, T, self.h, self.hd).transpose(1, 2)
        q_rope, k_rope = apply_rope(q_nope, k_nope)

        idx = torch.arange(T, device=dev)
        diff = idx[:, None] - idx[None, :]
        ok = (diff >= 0) & (diff < self.W)
        lmask = torch.zeros((1, 1, T, T), device=dev, dtype=x.dtype).masked_fill_(~ok[None, None], float("-inf"))
        local_out = F.scaled_dot_product_attention(q_rope, k_rope, v, attn_mask=lmask)

        if T > self.W:
            n_blk = T // self.B
            T_blk = n_blk * self.B
            h_blk = x[:, :T_blk, :].view(B_b, n_blk, self.B, D)
            sal = torch.softmax(self.sal_proj(h_blk), dim=2)
            lands = F.normalize(self.k_land((sal * h_blk).sum(dim=2)), dim=-1)
            ql = F.normalize(self.q_land(x), dim=-1)
            temp = torch.exp(self.log_temp).clamp(0.1, 50.0)
            scores = torch.matmul(ql, lands.transpose(1, 2)) * (math.sqrt(self.d_land) / temp)

            blk_end = (torch.arange(n_blk, device=dev) + 1) * self.B
            valid_blk = blk_end[None, :] <= (idx[:, None] - self.W + 1)
            if revoked_blocks:
                for rb in revoked_blocks:
                    if 0 <= rb < n_blk:
                        valid_blk[:, rb] = False
            scores = scores.masked_fill(~valid_blk[None, :, :], float("-inf"))
            has_any = valid_blk.any(dim=-1)

            if has_any.any():
                eff_k = min(self.k, n_blk)
                top_s, top_idx = torch.topk(scores, k=eff_k, dim=-1)
                safe_s = torch.where(has_any[None, :, None], top_s, torch.zeros_like(top_s))
                rw = torch.softmax(safe_s, dim=-1)
                rlw = torch.log(rw.clamp(min=1e-7))

                k_blk = k_nope[:, :, :T_blk, :].view(B_b, self.h, n_blk, self.B, self.hd).permute(0, 2, 1, 3, 4)
                v_blk = v[:, :, :T_blk, :].view(B_b, self.h, n_blk, self.B, self.hd).permute(0, 2, 1, 3, 4)
                t0 = int(torch.nonzero(has_any, as_tuple=False)[0].item())

                b_ix = torch.arange(B_b, device=dev)[:, None, None]
                ti = top_idx[:, t0:, :]
                kc = k_blk[b_ix, ti].permute(0, 3, 1, 2, 4, 5).reshape(B_b, self.h, T - t0, eff_k * self.B, self.hd)
                vc = v_blk[b_ix, ti].permute(0, 3, 1, 2, 4, 5).reshape(B_b, self.h, T - t0, eff_k * self.B, self.hd)
                logits = torch.einsum("bhcd,bhckd->bhck", q_nope[:, :, t0:, :], kc) * (1.0 / math.sqrt(self.hd))
                lw_t = rlw[:, t0:, :].unsqueeze(-1).expand(-1, -1, -1, self.B).reshape(B_b, 1, T - t0, eff_k * self.B)
                va_t = torch.isfinite(top_s[:, t0:, :]).unsqueeze(-1).expand(-1, -1, -1, self.B).reshape(B_b, 1, T - t0, eff_k * self.B)
                logits = (logits + lw_t).masked_fill(~va_t, float("-inf"))
                ap = torch.softmax(logits, dim=-1)
                ret_out = torch.einsum("bhck,bhckd->bhcd", ap, vc)
                local_out = local_out.clone()
                local_out[:, :, t0:, :] = local_out[:, :, t0:, :] + torch.tanh(self.alpha_ret) * ret_out

        out = local_out.transpose(1, 2).reshape(B_b, T, D)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


class SmallLM(nn.Module):
    def __init__(self, vocab_size: int, arch: str, d: int = 384, n_layers: int = 8, n_heads: int = 6):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, d)
        # Match SwiGLU width so ALL 4 architectures sit within ±0.5% total parameter count!
        mlp_h = 1016 if arch == "rs_hybrid_4d" else 1024
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            is_attn_slot = (i % 4 == 3)
            if arch == "transformer":
                mixer = RoPEAttention(d, n_heads, window_size=None)
            elif arch == "hybrid_3to1":
                mixer = RoPEAttention(d, n_heads, window_size=None) if is_attn_slot else GatedLinearRecurrence(d, n_heads)
            elif arch == "hybrid_3to1_sw":
                mixer = RoPEAttention(d, n_heads, window_size=128) if is_attn_slot else GatedLinearRecurrence(d, n_heads)
            elif arch == "rs_hybrid_4d":
                mixer = RPERBlockAttention(d, n_heads, window_size=128, block_size=16, top_k=4, d_land=64) if is_attn_slot else GatedLinearRecurrence(d, n_heads)
            else:
                raise ValueError(arch)
            self.blocks.append(nn.ModuleDict({"n1": RMSNorm(d), "mix": mixer, "n2": RMSNorm(d), "mlp": SwiGLU(d, mlp_h)}))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx, revoked_blocks=None):
        x = self.emb(idx)
        for blk in self.blocks:
            if isinstance(blk["mix"], RPERBlockAttention):
                x = x + blk["mix"](blk["n1"](x), revoked_blocks=revoked_blocks)
            else:
                x = x + blk["mix"](blk["n1"](x))
            x = x + blk["mlp"](blk["n2"](x))
        return self.head(self.norm(x))


# Reserved recall tokens 256..319 (completely disjoint from UTF-8 bytes 0..255!)
MARKER = 256
KEY_LO, KEY_HI = 257, 288
VAL_LO, VAL_HI = 289, 320


def make_batch(stream: np.ndarray, bsz: int, seq_len: int, rng: np.random.Generator, recall_prob: float = 0.25):
    xs = []
    for _ in range(bsz):
        st = int(rng.integers(0, len(stream) - seq_len - 1))
        seq = stream[st:st + seq_len + 1].copy()
        if rng.random() < recall_prob:
            # Uniformly randomize fact position across ALL out-of-window positions [0, seq_len - 128 - 8]!
            k0, k1 = int(rng.integers(KEY_LO, KEY_HI)), int(rng.integers(KEY_LO, KEY_HI))
            v0, v1 = int(rng.integers(VAL_LO, VAL_HI)), int(rng.integers(VAL_LO, VAL_HI))
            p = int(rng.integers(0, max(1, seq_len - 128 - 10)))
            seq[p:p + 5] = [MARKER, k0, k1, v0, v1]
            seq[-5:] = [MARKER, k0, k1, v0, v1]
        xs.append(seq)
    arr = torch.tensor(np.stack(xs), dtype=torch.long)
    return arr[:, :-1], arr[:, 1:]


def eval_recall_and_revocation(model, val_stream: np.ndarray, seq_len: int, n_trials: int, dev, test_revocation: bool):
    model.eval()
    rng = np.random.default_rng(777)
    hits, rev_leaks, rev_locals = [], [], []
    with torch.no_grad():
        for _ in range(n_trials):
            st = int(rng.integers(0, len(val_stream) - seq_len - 1))
            seq = val_stream[st:st + seq_len].copy()
            kA0, kA1 = int(rng.integers(KEY_LO, KEY_LO + 15)), int(rng.integers(KEY_LO, KEY_HI))
            vA0, vA1 = int(rng.integers(VAL_LO, VAL_LO + 15)), int(rng.integers(VAL_LO, VAL_HI))
            kB0, kB1 = int(rng.integers(KEY_LO + 16, KEY_HI)), int(rng.integers(KEY_LO, KEY_HI))
            vB0, vB1 = int(rng.integers(VAL_LO + 16, VAL_HI)), int(rng.integers(VAL_LO, VAL_HI))

            # Uniformly randomized non-overlapping out-of-window block positions for A and B!
            max_blk = (seq_len - 128 - 16) // 16
            bA, bB = rng.choice(max_blk, size=2, replace=False)
            pA, pB = int(bA) * 16 + 2, int(bB) * 16 + 2
            seq[pA:pA + 5] = [MARKER, kA0, kA1, vA0, vA1]
            seq[pB:pB + 5] = [MARKER, kB0, kB1, vB0, vB1]

            seqA = seq.copy()
            seqA[-4:] = [MARKER, kA0, kA1, vA0]
            xA = torch.tensor([seqA], device=dev, dtype=torch.long)
            predA = int(torch.argmax(model(xA)[0, -2, :]).item())
            hits.append(predA == vA0)

            if test_revocation:
                predA_rev = int(torch.argmax(model(xA, revoked_blocks={int(bA)})[0, -2, :]).item())
                rev_leaks.append(predA_rev == vA0)

                seqB = seq.copy()
                seqB[-4:] = [MARKER, kB0, kB1, vB0]
                xB = torch.tensor([seqB], device=dev, dtype=torch.long)
                predB_rev = int(torch.argmax(model(xB, revoked_blocks={int(bA)})[0, -2, :]).item())
                rev_locals.append(predB_rev == vB0)

    out = {"recall_acc": round(float(np.mean(hits)) * 100, 1)}
    if test_revocation:
        out["revoked_A_leak"] = round(float(np.mean(rev_leaks)) * 100, 1)
        out["unrevoked_B_locality"] = round(float(np.mean(rev_locals)) * 100, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", default="42,123,2026")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    # Lossless UTF-8 byte stream on real WikiText-2 prose (zero vocab collision!)
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    tr_bytes = "\n".join(r["text"] for r in wt_tr if r["text"].strip()).encode("utf-8")
    va_bytes = "\n".join(r["text"] for r in wt_va if r["text"].strip()).encode("utf-8")
    tr_arr = np.frombuffer(tr_bytes, dtype=np.uint8).astype(np.int64)
    va_arr = np.frombuffer(va_bytes, dtype=np.uint8).astype(np.int64)
    V = 320
    print(f"Prepared lossless UTF-8 WikiText-2 streams: train={len(tr_arr):,} bytes, val={len(va_arr):,} bytes, vocab={V}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    archs = ["transformer", "hybrid_3to1", "hybrid_3to1_sw", "rs_hybrid_4d"]
    all_res = {a: [] for a in archs}

    for arch in archs:
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            rng = np.random.default_rng(sd)
            model = SmallLM(V, arch, d=384, n_layers=8, n_heads=6).to(dev)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=8e-5)

            ts = time.time()
            model.train()
            for step in range(1, args.steps + 1):
                x, y = make_batch(tr_arr, bsz=24, seq_len=256, rng=rng, recall_prob=0.25)
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            val_losses_256, val_losses_512 = [], []
            with torch.no_grad():
                for i in range(64):
                    x = torch.tensor([va_arr[i * 256:(i + 1) * 256]], device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(x[:, :-1])
                        val_losses_256.append(float(F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1)).item()))
                for i in range(32):
                    x = torch.tensor([va_arr[i * 512:(i + 1) * 512]], device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(x[:, :-1])
                        val_losses_512.append(float(F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1)).item()))

            bpc256 = round(float(np.mean(val_losses_256)) / math.log(2), 4)
            bpc512 = round(float(np.mean(val_losses_512)) / math.log(2), 4)
            rec512 = eval_recall_and_revocation(model, va_arr, 512, 50, dev, test_revocation=(arch == "rs_hybrid_4d"))
            row = {"seed": sd, "params": n_params, "bpc_256": bpc256, "bpc_512": bpc512, "recall_512": rec512, "time_s": round(time.time() - ts, 1)}
            all_res[arch].append(row)
            print(f"  [{arch:14s} | seed={sd:4d} | {n_params/1e6:.3f}M] BPC256={bpc256:.4f} | BPC512={bpc512:.4f} | Rec512={rec512} | {row['time_s']}s", flush=True)
            del model
            torch.cuda.empty_cache()

    summary = {}
    for arch in archs:
        rows = all_res[arch]
        summary[arch] = {
            "params": rows[0]["params"],
            "bpc_256_mean_std": [round(float(np.mean([r["bpc_256"] for r in rows])), 4), round(float(np.std([r["bpc_256"] for r in rows])), 4)],
            "bpc_512_mean_std": [round(float(np.mean([r["bpc_512"] for r in rows])), 4), round(float(np.std([r["bpc_512"] for r in rows])), 4)],
            "recall_512_mean": round(float(np.mean([r["recall_512"]["recall_acc"] for r in rows])), 1),
        }
        if arch == "rs_hybrid_4d":
            summary[arch]["revoked_A_leak_mean"] = round(float(np.mean([r["recall_512"]["revoked_A_leak"] for r in rows])), 1)
            summary[arch]["unrevoked_B_locality_mean"] = round(float(np.mean([r["recall_512"]["unrevoked_B_locality"] for r in rows])), 1)

    out_data = {"experiment": "Stage3_FromScratch_3Seed_4Arm_AstraAudited", "steps": args.steps, "elapsed_s": round(time.time() - t0, 1), "summary": summary, "per_seed": all_res}
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n=== Stage 3 Summary ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
