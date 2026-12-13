"""
Stage 3 v2 (Astra-Audited Positive-Control 3-Seed 4-Arm Controlled Comparison on RTX 4080):
  1. transformer    : Full Causal Attention (RoPE + out_gate, 15.47M params) — Positive Control
  2. hybrid_3to1    : 75% Gated Linear Recurrence + 25% Full Causal Attention (15.49M params)
  3. hybrid_3to1_sw : 75% Gated Linear Recurrence + 25% Sliding Window W=128 (15.49M params) — Equal-Memory Negative Control
  4. rs_hybrid_4d   : 75% Gated Linear Recurrence + 25% [Window W=128 + Joint-Softmax Min/Max-Envelope RPER B=16, k=4]
                      EXACT SAME 15.49M params (0.00% overhead!) + 1-Bit Reversible Block Mask!

Incorporates ALL Astra 6.3 Checkpoint #2 upgrades:
  - Uniform 10% linear warmup + cosine decay across ALL 4 arms (eliminates hybrid_3to1 seed LR spikes!)
  - Joint Softmax + Min/Max Key Envelope + Original RoPE in rs_hybrid_4d (1:1 match with RPER v2.1 & Lean Thms 1-5)
  - Positive-control out-of-window recall curriculum (T=512, W=128, uniformly randomized positions, weighted copy loss)
  - Evaluates BPC256, BPC512 (pure WikiText-2), Recall512 (out-of-window), and 1-Bit Revocation Leak & Locality!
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
    T, hd = q.shape[2], q.shape[3]
    dev = q.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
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


class RPEREnvelopeAttention(nn.Module):
    """ZERO-EXTRA-PARAM Joint-Softmax + Min/Max Key Envelope + Original RoPE + 1-Bit Reversible Block Mask!"""

    def __init__(self, d: int, n_heads: int = 6, window_size: int = 128, block_size: int = 16, top_k: int = 4):
        super().__init__()
        self.h = n_heads
        self.hd = d // n_heads
        self.W = window_size
        self.B = block_size
        self.k = top_k
        self.scaling = 1.0 / math.sqrt(self.hd)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

    def forward(self, x, revoked_blocks: set[int] | None = None):
        B_b, T, D = x.shape
        dev, dtype = x.device, x.dtype
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q_nope = self.q_norm(q.view(B_b, T, self.h, self.hd)).transpose(1, 2)
        k_nope = self.k_norm(k.view(B_b, T, self.h, self.hd)).transpose(1, 2)
        v = v.view(B_b, T, self.h, self.hd).transpose(1, 2)
        q_rope, k_rope = apply_rope(q_nope, k_nope)

        idx = torch.arange(T, device=dev)
        diff = idx[:, None] - idx[None, :]
        ok = (diff >= 0) & (diff < self.W)
        lmask = torch.zeros((1, 1, T, T), device=dev, dtype=dtype).masked_fill_(~ok[None, None], float("-inf"))

        if T <= self.W:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rope, v, attn_mask=lmask, scale=self.scaling)
        else:
            n_blk = T // self.B
            T_blk = n_blk * self.B
            k_blk = k_rope[:, :, :T_blk, :].view(B_b, self.h, n_blk, self.B, self.hd).permute(0, 2, 1, 3, 4)  # (B, n_blk, H, blk, hd)
            v_blk = v[:, :, :T_blk, :].view(B_b, self.h, n_blk, self.B, self.hd).permute(0, 2, 1, 3, 4)
            k_min = k_blk.detach().amin(dim=3)  # (B, n_blk, H, hd)
            k_max = k_blk.detach().amax(dim=3)

            blk_end = (torch.arange(n_blk, device=dev) + 1) * self.B
            valid_blk = blk_end[None, :] <= (idx[:, None] - self.W + 1)
            if revoked_blocks:
                for rb in revoked_blocks:
                    if 0 <= rb < n_blk:
                        valid_blk[:, rb] = False

            has_any = valid_blk.any(dim=-1)
            t0 = int(torch.nonzero(has_any, as_tuple=False)[0].item()) if has_any.any() else T
            out_pre = F.scaled_dot_product_attention(q_rope[:, :, :t0, :], k_rope, v, attn_mask=lmask[:, :, :t0, :], scale=self.scaling)

            if t0 < T:
                q_tail = q_rope[:, :, t0:, :]
                q_pos = F.relu(q_tail.float())
                q_neg = -F.relu(-q_tail.float())
                # Exact Min/Max Envelope upper bound (Lean Theorem 1)
                ub = torch.einsum("bhtd,bnhd->bhtn", q_pos, k_max.float()) + torch.einsum("bhtd,bnhd->bhtn", q_neg, k_min.float())
                blk_scores = ub.amax(dim=1).masked_fill(~valid_blk[None, t0:, :], float("-inf"))
                eff_k = min(self.k, n_blk)
                top_s, top_idx = torch.topk(blk_scores, k=eff_k, dim=-1)
                top_valid = torch.isfinite(top_s).unsqueeze(-1).expand(-1, -1, -1, self.B).reshape(B_b, 1, T - t0, eff_k * self.B)

                b_ix = torch.arange(B_b, device=dev)[:, None, None]
                kc = k_blk[b_ix, top_idx].permute(0, 3, 1, 2, 4, 5).reshape(B_b, self.h, T - t0, eff_k * self.B, self.hd)
                vc = v_blk[b_ix, top_idx].permute(0, 3, 1, 2, 4, 5).reshape(B_b, self.h, T - t0, eff_k * self.B, self.hd)

                loc_logits = torch.einsum("bhtd,bhld->bhtl", q_tail.float(), k_rope.float()) * self.scaling + lmask[:, :, t0:, :].float()
                ret_logits = (torch.einsum("bhtd,bhtkd->bhtk", q_tail.float(), kc.float()) * self.scaling).masked_fill(~top_valid, float("-inf"))
                all_p = torch.softmax(torch.cat([loc_logits, ret_logits], dim=-1), dim=-1).to(dtype)
                out_tail = torch.einsum("bhtl,bhld->bhtd", all_p[..., :T], v) + torch.einsum("bhtk,bhtkd->bhtd", all_p[..., T:], vc)
                attn_out = torch.cat([out_pre, out_tail], dim=2)
            else:
                attn_out = out_pre

        out = attn_out.transpose(1, 2).reshape(B_b, T, D)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


class SmallLM(nn.Module):
    def __init__(self, vocab_size: int, arch: str, d: int = 384, n_layers: int = 8, n_heads: int = 6):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(vocab_size, d)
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
                mixer = RPEREnvelopeAttention(d, n_heads, window_size=128, block_size=16, top_k=4) if is_attn_slot else GatedLinearRecurrence(d, n_heads)
            else:
                raise ValueError(arch)
            self.blocks.append(nn.ModuleDict({"n1": RMSNorm(d), "mix": mixer, "n2": RMSNorm(d), "mlp": SwiGLU(d, 1024)}))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx, revoked_blocks=None):
        x = self.emb(idx)
        for blk in self.blocks:
            if isinstance(blk["mix"], RPEREnvelopeAttention):
                x = x + blk["mix"](blk["n1"](x), revoked_blocks=revoked_blocks)
            else:
                x = x + blk["mix"](blk["n1"](x))
            x = x + blk["mlp"](blk["n2"](x))
        return self.head(self.norm(x))


MARKER = 256
KEY_LO, KEY_HI = 257, 288
VAL_LO, VAL_HI = 289, 320


def make_batch(stream: np.ndarray, bsz: int, seq_len: int, rng: np.random.Generator, recall_prob: float = 0.40):
    xs, ws = [], []
    for _ in range(bsz):
        st = int(rng.integers(0, len(stream) - seq_len - 1))
        seq = stream[st:st + seq_len + 1].copy()
        w = np.ones(seq_len, dtype=np.float32)
        if rng.random() < recall_prob:
            k0, k1 = int(rng.integers(KEY_LO, KEY_HI)), int(rng.integers(KEY_LO, KEY_HI))
            v0, v1 = int(rng.integers(VAL_LO, VAL_HI)), int(rng.integers(VAL_LO, VAL_HI))
            # Uniformly randomized out-of-window position across [0, seq_len - 128 - 10]
            p = int(rng.integers(0, max(1, seq_len - 128 - 10)))
            seq[p:p + 5] = [MARKER, k0, k1, v0, v1]
            seq[-5:] = [MARKER, k0, k1, v0, v1]
            # Upweight the 2 recall target positions so all models with access learn the induction circuit!
            w[-2:] = 15.0
        xs.append(seq)
        ws.append(w)
    arr = torch.tensor(np.stack(xs), dtype=torch.long)
    wt = torch.tensor(np.stack(ws), dtype=torch.float32)
    return arr[:, :-1], arr[:, 1:], wt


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

            max_blk = (seq_len - 128 - 16) // 16
            bA, bB = rng.choice(max_blk, size=2, replace=False)
            pA, pB = int(bA) * 16 + 2, int(bB) * 16 + 2
            seq[pA:pA + 5] = [MARKER, kA0, kA1, vA0, vA1]
            seq[pB:pB + 5] = [MARKER, kB0, kB1, vB0, vB1]

            seqA = seq.copy()
            seqA[-4:] = [MARKER, kA0, kA1, vA0]
            xA = torch.tensor(np.array([seqA]), device=dev, dtype=torch.long)
            predA = int(torch.argmax(model(xA)[0, -2, :]).item())
            hits.append(predA == vA0)

            if test_revocation:
                predA_rev = int(torch.argmax(model(xA, revoked_blocks={int(bA)})[0, -2, :]).item())
                rev_leaks.append(predA_rev == vA0)
                seqB = seq.copy()
                seqB[-4:] = [MARKER, kB0, kB1, vB0]
                xB = torch.tensor(np.array([seqB]), device=dev, dtype=torch.long)
                predB_rev = int(torch.argmax(model(xB, revoked_blocks={int(bA)})[0, -2, :]).item())
                rev_locals.append(predB_rev == vB0)

    out = {"recall_acc": round(float(np.mean(hits)) * 100, 1)}
    if test_revocation:
        out["revoked_A_leak"] = round(float(np.mean(rev_leaks)) * 100, 1)
        out["unrevoked_B_locality"] = round(float(np.mean(rev_locals)) * 100, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", default="42,123,2026")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    tr_arr = np.frombuffer("\n".join(r["text"] for r in wt_tr if r["text"].strip()).encode("utf-8"), dtype=np.uint8).astype(np.int64)
    va_arr = np.frombuffer("\n".join(r["text"] for r in wt_va if r["text"].strip()).encode("utf-8"), dtype=np.uint8).astype(np.int64)
    V = 320
    print(f"Prepared lossless UTF-8 WikiText-2: train={len(tr_arr):,}, val={len(va_arr):,}, V={V}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    archs = ["transformer", "hybrid_3to1", "hybrid_3to1_sw", "rs_hybrid_4d"]
    all_res = {a: [] for a in archs}
    warmup = max(1, int(0.10 * args.steps))

    for arch in archs:
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            rng = np.random.default_rng(sd)
            model = SmallLM(V, arch, d=384, n_layers=8, n_heads=6).to(dev)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)

            def lr_fn(step):
                if step < warmup:
                    return (step + 1) / warmup
                prog = (step - warmup) / max(1, args.steps - warmup)
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
            ts = time.time()
            model.train()
            for step in range(args.steps):
                x, y, wt = make_batch(tr_arr, bsz=24, seq_len=256, rng=rng, recall_prob=0.40)
                x, y, wt = x.to(dev), y.to(dev), wt.to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    per_tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none")
                    loss = (per_tok * wt.reshape(-1)).sum() / wt.sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            val_losses_256, val_losses_512 = [], []
            with torch.no_grad():
                for i in range(64):
                    x = torch.tensor(np.array([va_arr[i * 256:(i + 1) * 256]]), device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(x[:, :-1])
                        val_losses_256.append(float(F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1)).item()))
                for i in range(32):
                    x = torch.tensor(np.array([va_arr[i * 512:(i + 1) * 512]]), device=dev)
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

    out_data = {"experiment": "Stage3_v2_PositiveControl_3Seed_4Arm", "steps": args.steps, "elapsed_s": round(time.time() - t0, 1), "summary": summary, "per_seed": all_res}
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n=== Stage 3 v2 Summary ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
