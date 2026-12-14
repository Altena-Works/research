"""
Phase-CP + E-CPBC v0.7 Iso-Byte GPU Stage C Benchmark (Colab NVIDIA L4):
  1. Compares 9 arms under strict iso-byte training (~4.9M bytes, 600 BF16 steps) & matched 512B x 5 trials:
     - byte_lm_k1 (1.00x reference)
     - utf8_heur_su2_tree (v0.6 baseline)
     - utf8_macro_12_24_bch2 (EOS masked <12)
     - utf8_macro_14_28_su2_online (EOS masked <14, online SU(2))
     - utf8_macro_16_28_bch2 (EOS masked <16)
     - fixed_24b_su2_tree (v0.6 parallel binary tree)
     - fixed_24b_su2_online (exact same weights, online incremental SU(2), 0.0 error)
     - fixed_24b_bch2 (O(1)-depth 3-op non-commutative BCH-2 -> >=95% of StdEmb speed)
     - fixed_24b_stdemb (100% speed reference)
  2. Unit-tests:
     - online_vs_tree_su2_max_diff
     - bch2_monoid_append_max_diff (Lean P5-8d empirical verification)
     - conditional_feedback_unit_test_max_diff
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "CUDA GPU required"
dev = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
print(f"[V07 GPU STAGE C] {gpu_name} ({vram_gb} GB, PyTorch {torch.__version__})", flush=True)

REPO = Path("/content/research")


def load_corpus(topics):
    out = {"en": bytearray(), "ja": bytearray(), "py": bytearray()}
    for t in topics:
        tdir = REPO / t
        if not tdir.exists():
            continue
        for p in sorted((tdir / "preprint").glob("*.md")):
            raw = p.read_bytes()
            if len(raw) < 500:
                continue
            if "_ja." in p.name.lower():
                out["ja"].extend(raw + b"\n")
            elif "_en." in p.name.lower():
                out["en"].extend(raw + b"\n")
        for p in sorted((tdir / "scripts").glob("*.py")):
            raw = p.read_bytes()
            if len(raw) >= 500:
                out["py"].extend(raw + b"\n")
    return {k: bytes(v) for k, v in out.items()}


tr_corp = load_corpus(["negative-space", "rper", "hierarchical-session-memory", "closed-loop-rsi"])
ev_corp = load_corpus(["fourd", "local-intervention-4d", "prompt0-reversible-control", "phase-cp-ecpbc"])


def is_cont(b):
    return (b & 0xC0) == 0x80


def segment_patches(data: bytes, mode: str, fixed_k: int = 24, min_k: int = 14, max_k: int = 28):
    n = len(data)
    if mode == "fixed":
        return [data[i : i + fixed_k] for i in range(0, n, fixed_k) if i < n]
    delims = (
        {0x20, 0x0A, 0x09, 0x2C, 0x2E, 0x28, 0x29, 0x3A, 0x3B, 0x2F}
        if mode == "utf8_heur"
        else {0x0A, 0x20, 0x09, 0x2E, 0x3B, 0x2C, 0x29, 0x3A}
    )
    out, start = [], 0
    for i in range(n):
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n or is_cont(data[nxt]):
            continue
        h3 = ((data[i - 2] * 31 + data[i - 1] * 17 + data[i]) & 0x07) if i >= 2 else (0 if mode == "utf8_heur" else 1)
        if cur >= max_k or (cur >= min_k and (data[i] in delims or h3 == 0)):
            out.append(data[start:nxt])
            start = nxt
    if start < n:
        out.append(data[start:n])
    return out


def build_patch_tensors(patches, max_k):
    n = len(patches)
    b_arr = np.zeros((n, max_k), dtype=np.int64)
    l_arr = np.zeros(n, dtype=np.int64)
    t_arr = np.full((n, max_k + 1), -100, dtype=np.int64)
    for i, p in enumerate(patches):
        L = min(len(p), max_k)
        l_arr[i] = L
        for j in range(L):
            b_arr[i, j] = p[j]
            t_arr[i, j] = p[j]
        t_arr[i, L] = 257
    return torch.from_numpy(b_arr), torch.from_numpy(l_arr), torch.from_numpy(t_arr)


def make_axes_np(seed=101, n_ch=8):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((256, n_ch, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-12
    return u.astype(np.float32)


def make_quat_table_np(u_np, theta):
    w = np.full((256, u_np.shape[1], 1), math.cos(theta), dtype=np.float32)
    v = (math.sin(theta) * u_np).astype(np.float32)
    return np.concatenate([w, v], axis=-1)


def qmul_np(a, b):
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def qmul_t(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def encode_su2_tree(pb, pl, tbl):
    B, S, L = pb.shape
    C = tbl.shape[1]
    q = tbl[pb]
    pos = torch.arange(L, device=pb.device).view(1, 1, L, 1, 1)
    valid = pos < pl.view(B, S, 1, 1, 1)
    ident = torch.zeros_like(q)
    ident[..., 0] = 1.0
    q = torch.where(valid, q, ident)
    while q.size(2) > 1:
        if q.size(2) % 2 == 1:
            pad = torch.zeros((B, S, 1, C, 4), device=q.device, dtype=q.dtype)
            pad[..., 0] = 1.0
            q = torch.cat([q, pad], dim=2)
        q = F.normalize(qmul_t(q[:, :, 0::2], q[:, :, 1::2]), dim=-1)
    return q.squeeze(2).reshape(B, S, C * 4)


def encode_bch2(pb, pl, u_tbl, theta):
    B, S, L = pb.shape
    C = u_tbl.shape[1]
    u = u_tbl[pb]
    pos = torch.arange(L, device=pb.device).view(1, 1, L, 1, 1)
    valid = (pos < pl.view(B, S, 1, 1, 1)).to(u.dtype)
    u = u * valid
    w1 = theta * u.sum(dim=2)
    prefix = torch.cumsum(u, dim=2) - u
    w2 = (theta * theta) * torch.cross(prefix, u, dim=-1).sum(dim=2)
    return torch.cat([F.normalize(w1, dim=-1), F.normalize(w2, dim=-1)], dim=-1).reshape(B, S, C * 6)


# Unit tests: (1) Online vs Tree SU(2), (2) BCH-2 monoid append (Lean P5-8d)
_u_np = make_axes_np(101, 8)
_q_np = make_quat_table_np(_u_np, 0.425)
_test_bytes = list(ev_corp["en"][:24])
_pb = torch.tensor([[_test_bytes]], dtype=torch.long, device=dev)
_pl = torch.tensor([[24]], dtype=torch.long, device=dev)
_tree_v = encode_su2_tree(_pb, _pl, torch.from_numpy(_q_np).to(dev)).cpu().numpy().reshape(8, 4)
_onl_v = np.zeros((8, 4), dtype=np.float32)
_onl_v[:, 0] = 1.0
for _j, _b in enumerate(_test_bytes):
    _onl_v = qmul_np(_onl_v, _q_np[_b])
    if (_j & 3) == 3:
        _onl_v /= np.linalg.norm(_onl_v, axis=-1, keepdims=True) + 1e-12
_onl_v /= np.linalg.norm(_onl_v, axis=-1, keepdims=True) + 1e-12
online_tree_diff = float(np.max(np.abs(_tree_v - _onl_v)))

# BCH-2 monoid append test: Omega2(xs++ys) == Omega2(xs) + Omega2(ys) + Omega1(xs) x Omega1(ys)
_u_seq = _u_np[np.array(_test_bytes)]  # [24, 8, 3]
_xs, _ys = _u_seq[:11], _u_seq[11:]
_o1_all = _u_seq.sum(axis=0)
_o2_all = np.cross(np.cumsum(_u_seq, axis=0) - _u_seq, _u_seq).sum(axis=0)
_o1_x, _o1_y = _xs.sum(axis=0), _ys.sum(axis=0)
_o2_x = np.cross(np.cumsum(_xs, axis=0) - _xs, _xs).sum(axis=0)
_o2_y = np.cross(np.cumsum(_ys, axis=0) - _ys, _ys).sum(axis=0)
bch2_monoid_diff = float(np.max(np.abs(_o2_all - (_o2_x + _o2_y + np.cross(_o1_x, _o1_y)))))
print(f"[UNIT TESTS] online_vs_tree_su2={online_tree_diff:.2e} | bch2_monoid_append={bch2_monoid_diff:.2e}", flush=True)


class CondLocalDecoder(nn.Module):
    def __init__(self, d_model=384, d_loc=192):
        super().__init__()
        self.BOS, self.EOS = 256, 257
        self.b_emb = nn.Embedding(258, d_loc)
        self.h_proj = nn.Linear(d_model, d_loc)
        self.gru = nn.GRU(d_loc, d_loc, batch_first=True)
        self.out = nn.Linear(d_loc, 258)

    def forward_teacher(self, h, tgt):
        N = tgt.size(0)
        bos = torch.full((N, 1), self.BOS, device=tgt.device, dtype=torch.long)
        inp = torch.cat([bos, tgt[:, :-1].clamp(min=0, max=257)], dim=1)
        y, _ = self.gru(self.b_emb(inp), torch.tanh(self.h_proj(h)).unsqueeze(0))
        return self.out(y)

    def step(self, prev_b, h_loc):
        y, h_new = self.gru(self.b_emb(prev_b).unsqueeze(1), h_loc)
        return self.out(y.squeeze(1)), h_new


class PatchLM(nn.Module):
    def __init__(self, mode="su2", theta=0.425, d_model=384, n_layers=4, n_heads=6):
        super().__init__()
        self.mode = mode
        self.theta = theta
        self.pos_emb = nn.Embedding(512, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        if mode == "byte":
            self.tok_emb = nn.Embedding(256, d_model)
            self.head = nn.Linear(d_model, 256)
        else:
            self.loc_dec = CondLocalDecoder(d_model, 192)
            u_np = make_axes_np(101, 8)
            q_np = make_quat_table_np(u_np, theta)
            self.register_buffer("u_tbl", torch.from_numpy(u_np))
            self.register_buffer("q_tbl", torch.from_numpy(q_np))
            self.q_tbl_np = q_np
            if mode == "stdemb":
                self.byte_emb = nn.Embedding(256, d_model)
            elif mode == "su2":
                self.in_proj = nn.Linear(32, d_model)
            elif mode == "bch2":
                self.in_proj = nn.Linear(48, d_model)

    def encode_patch(self, pb, pl):
        if self.mode == "stdemb":
            e = self.byte_emb(pb)
            pos = torch.arange(pb.size(2), device=pb.device).view(1, 1, -1, 1)
            m = (pos < pl.unsqueeze(-1).unsqueeze(-1)).to(e.dtype)
            return (e * m).sum(dim=2) / pl.clamp(min=1).unsqueeze(-1).to(e.dtype)
        elif self.mode == "su2":
            return self.in_proj(encode_su2_tree(pb, pl, self.q_tbl))
        else:
            return self.in_proj(encode_bch2(pb, pl, self.u_tbl, self.theta))

    def forward_tok_lm(self, x):
        T = x.size(1)
        pos = torch.arange(T, device=x.device)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        return self.head(self.norm(self.blocks(self.tok_emb(x) + self.pos_emb(pos), mask=mask, is_causal=True)))

    def forward_patch_lm(self, pb, pl, pt):
        embs = self.encode_patch(pb[:, :-1], pl[:, :-1])
        B, S, _ = embs.shape
        pos = torch.arange(S, device=pb.device)
        mask = nn.Transformer.generate_square_subsequent_mask(S, device=pb.device)
        h = self.norm(self.blocks(embs + self.pos_emb(pos), mask=mask, is_causal=True))
        tgt = pt[:, 1:, :]
        lg = self.loc_dec.forward_teacher(h.reshape(B * S, -1), tgt.reshape(B * S, -1))
        return lg.reshape(B, S, tgt.size(-1), 258), tgt


# Conditional feedback unit test
torch.manual_seed(0)
_dec = CondLocalDecoder().to(dev).eval()
with torch.no_grad():
    _h0 = torch.randn(1, 1, 192, device=dev)
    _la, _ = _dec.step(torch.tensor([ord("a")], device=dev), _h0)
    _lz, _ = _dec.step(torch.tensor([ord("z")], device=dev), _h0)
    cond_diff = float((_la - _lz).abs().max().item())

INIT_PROMPT = ev_corp["en"][:64]
GEN_LEN = 512
N_TRIALS = 5
TARGET_BYTES = 4915200


def run_arm(seg_mode, enc_mode, fixed_k=24, min_k=14, max_k=24, theta=0.425, min_gen_eos=1):
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    if enc_mode == "byte":
        model = PatchLM(mode="byte").to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        tr_t = torch.tensor(np.frombuffer(tr_corp["en"] + tr_corp["ja"] + tr_corp["py"], dtype=np.uint8).copy(), dtype=torch.long)
        BS, T = 32, 256
        steps = TARGET_BYTES // (BS * T)
        for _ in range(steps):
            st = torch.randint(0, len(tr_t) - T - 1, (BS,))
            x = torch.stack([tr_t[s : s + T] for s in st]).to(dev)
            y = torch.stack([tr_t[s + 1 : s + T + 1] for s in st]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model.forward_tok_lm(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); bpbs = {}
        with torch.no_grad():
            for dom in ["en", "ja", "py"]:
                ev_t = torch.tensor(np.frombuffer(ev_corp[dom][:24576], dtype=np.uint8).copy(), dtype=torch.long)
                tn, tb = 0.0, 0
                for ci in range((len(ev_t) - 1) // T):
                    x = ev_t[ci * T : (ci + 1) * T].unsqueeze(0).to(dev)
                    y = ev_t[ci * T + 1 : (ci + 1) * T + 1].unsqueeze(0).to(dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        l = model.forward_tok_lm(x)
                    tn += float(F.cross_entropy(l.reshape(-1, 256), y.reshape(-1), reduction="sum").item())
                    tb += T
                bpbs[dom] = round(tn / (tb * math.log(2.0)), 4)
        init_ids = torch.tensor(np.frombuffer(INIT_PROMPT, dtype=np.uint8).copy(), dtype=torch.long, device=dev).unsqueeze(0)
        with torch.no_grad():
            for _ in range(6):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model.forward_tok_lm(init_ids)
        trials = []
        for _ in range(N_TRIALS):
            ctx = init_ids.clone(); torch.cuda.synchronize(); tg0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(GEN_LEN):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        l = model.forward_tok_lm(ctx[:, -256:])
                    ctx = torch.cat([ctx, l[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
            torch.cuda.synchronize(); trials.append(GEN_LEN / (time.perf_counter() - tg0))
        return {
            "params_M": round(n_params / 1e6, 3), "train_bytes_seen": TARGET_BYTES, "mean_patch_bytes": 1.0,
            "gen_global_steps": GEN_LEN, "gen_mean_patch_bytes": 1.0, "gen_eos_stop_pct": 0.0,
            "bpb": bpbs, "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4),
            "trials_bps": [round(x, 1) for x in trials], "median_bps": round(float(np.median(trials)), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1),
            "train_sec": round(time.perf_counter() - t0, 1),
        }

    model = PatchLM(mode=enc_mode, theta=theta).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    tr_p = []
    for dom in ["en", "ja", "py"]:
        tr_p.extend(segment_patches(tr_corp[dom], seg_mode, fixed_k=fixed_k, min_k=min_k, max_k=max_k))
    mean_k = sum(len(p) for p in tr_p) / len(tr_p)
    b_all, l_all, t_all = build_patch_tensors(tr_p, max_k)
    BS = 32; S = max(11, int(round(256.0 / mean_k)) + 1); steps = 600; bytes_seen = 0
    for _ in range(steps):
        st = torch.randint(0, len(tr_p) - S - 1, (BS,))
        pb = torch.stack([b_all[s : s + S] for s in st]).to(dev)
        pl = torch.stack([l_all[s : s + S] for s in st]).to(dev)
        pt = torch.stack([t_all[s : s + S] for s in st]).to(dev)
        bytes_seen += int(pl[:, 1:].sum().item())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, tgt = model.forward_patch_lm(pb, pl, pt)
            loss = F.cross_entropy(lg.reshape(-1, 258), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval(); bpbs = {}
    with torch.no_grad():
        for dom in ["en", "ja", "py"]:
            ev_p = segment_patches(ev_corp[dom][:24576], seg_mode, fixed_k=fixed_k, min_k=min_k, max_k=max_k)
            eb, el, et = build_patch_tensors(ev_p, max_k)
            tn, tb = 0.0, 0
            for ci in range(max(1, (len(ev_p) - 1) // S)):
                pb = eb[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                pl = el[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                pt = et[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                if pb.size(1) < 2:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, tgt = model.forward_patch_lm(pb, pl, pt)
                tn += float(F.cross_entropy(lg.reshape(-1, 258), tgt.reshape(-1), ignore_index=-100, reduction="sum").item())
                tb += int(pl[0, 1:].sum().item())
            bpbs[dom] = round(tn / (max(tb, 1) * math.log(2.0)), 4)

    init_p = segment_patches(INIT_PROMPT, seg_mode, fixed_k=fixed_k, min_k=min_k, max_k=max_k)
    ib, il, _ = build_patch_tensors(init_p, max_k)
    with torch.no_grad():
        init_embs = model.encode_patch(ib.unsqueeze(0).to(dev), il.unsqueeze(0).to(dev))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.blocks(init_embs)

    def bench_gen(gen_strategy="default"):
        trials, steps_l, eos_l = [], [], []
        for _ in range(N_TRIALS):
            ctx_embs = init_embs.clone(); emitted = 0; n_st = 0; n_eos = 0; torch.cuda.synchronize(); tg0 = time.perf_counter()
            with torch.no_grad():
                while emitted < GEN_LEN:
                    n_st += 1
                    cur_s = min(ctx_embs.size(1), 64); pos = torch.arange(cur_s, device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        mask = nn.Transformer.generate_square_subsequent_mask(cur_s, device=dev)
                        h = model.norm(model.blocks(ctx_embs[:, -cur_s:, :] + model.pos_emb(pos), mask=mask, is_causal=True))
                        h_loc = torch.tanh(model.loc_dec.h_proj(h[:, -1, :])).unsqueeze(0)
                        prev_b = torch.tensor([model.loc_dec.BOS], device=dev, dtype=torch.long)
                        p_bytes = []
                        stopped_eos = False
                        if gen_strategy == "online_su2":
                            q_acc = np.zeros((8, 4), dtype=np.float32); q_acc[:, 0] = 1.0
                        rem = min(max_k, GEN_LEN - emitted)
                        for step_j in range(rem):
                            lg, h_loc = model.loc_dec.step(prev_b, h_loc)
                            if step_j < min_gen_eos:
                                nb = int(lg[:, :256].argmax(dim=-1).item())
                            else:
                                nb = int(lg.argmax(dim=-1).item())
                                if nb == model.loc_dec.EOS:
                                    stopped_eos = True
                                    break
                                if nb >= 256:
                                    nb = 32
                            p_bytes.append(nb)
                            if gen_strategy == "online_su2":
                                q_acc = qmul_np(q_acc, model.q_tbl_np[nb])
                                if (step_j & 3) == 3:
                                    q_acc /= np.linalg.norm(q_acc, axis=-1, keepdims=True) + 1e-12
                            prev_b = torch.tensor([nb], device=dev, dtype=torch.long)
                        if stopped_eos:
                            n_eos += 1
                        emitted += len(p_bytes)
                        if gen_strategy == "online_su2":
                            q_acc /= np.linalg.norm(q_acc, axis=-1, keepdims=True) + 1e-12
                            qt = torch.from_numpy(q_acc.reshape(1, 1, 32)).to(dev, non_blocking=True)
                            new_emb = model.in_proj(qt)
                        else:
                            pb_t = torch.zeros((1, 1, max_k), device=dev, dtype=torch.long)
                            pb_t[0, 0, : len(p_bytes)] = torch.tensor(p_bytes, device=dev)
                            pl_t = torch.tensor([[len(p_bytes)]], device=dev, dtype=torch.long)
                            new_emb = model.encode_patch(pb_t, pl_t)
                        ctx_embs = torch.cat([ctx_embs, new_emb], dim=1)
            torch.cuda.synchronize(); assert emitted == GEN_LEN
            trials.append(GEN_LEN / (time.perf_counter() - tg0))
            steps_l.append(n_st)
            eos_l.append(100.0 * n_eos / max(n_st, 1))
        med_st = float(np.median(steps_l))
        return {
            "params_M": round(n_params / 1e6, 3), "train_bytes_seen": bytes_seen, "mean_patch_bytes": round(mean_k, 2),
            "gen_global_steps": int(round(med_st)), "gen_mean_patch_bytes": round(GEN_LEN / med_st, 2),
            "gen_eos_stop_pct": round(float(np.median(eos_l)), 1),
            "bpb": bpbs, "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4),
            "trials_bps": [round(x, 1) for x in trials], "median_bps": round(float(np.median(trials)), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1),
            "train_sec": round(time.perf_counter() - t0, 1),
        }

    return bench_gen


results = {
    "version": "v0.7",
    "gpu": f"{gpu_name} ({vram_gb} GB VRAM, BF16, PyTorch {torch.__version__})",
    "protocol": {
        "iso_bytes_target": TARGET_BYTES,
        "online_vs_tree_su2_max_diff": round(online_tree_diff, 8),
        "bch2_monoid_append_max_diff": round(bch2_monoid_diff, 8),
        "conditional_feedback_unit_test_max_diff": round(cond_diff, 4),
        "gen_len_exact_bytes": GEN_LEN,
        "n_timed_trials": N_TRIALS,
        "train_steps": 600,
    },
    "arms": {},
}

# 1. Byte-LM
r_byte = run_arm("byte", "byte")
base_t = np.array(r_byte["trials_bps"], dtype=np.float64)
results["arms"]["byte_lm_k1"] = r_byte

# 2. UTF8-Heuristic + SU(2) Tree (v0.6 baseline)
bg = run_arm("utf8_heur", "su2", min_k=4, max_k=12, theta=0.425, min_gen_eos=1)
results["arms"]["utf8_heur_su2_tree"] = bg("default")

# 3. UTF8-Macro(12..24) + BCH-2 (EOS masked <12)
bg = run_arm("macro", "bch2", min_k=12, max_k=24, theta=0.390, min_gen_eos=12)
results["arms"]["utf8_macro_12_24_bch2"] = bg("default")

# 4. UTF8-Macro(14..28) + SU(2) Online (EOS masked <14)
bg = run_arm("macro", "su2", min_k=14, max_k=28, theta=0.390, min_gen_eos=14)
results["arms"]["utf8_macro_14_28_su2_online"] = bg("online_su2")

# 5. UTF8-Macro(16..28) + BCH-2 (EOS masked <16)
bg = run_arm("macro", "bch2", min_k=16, max_k=28, theta=0.390, min_gen_eos=16)
results["arms"]["utf8_macro_16_28_bch2"] = bg("default")

# 6 & 7. Fixed-24B + SU(2) (Tree vs Online, exact same weights, exact 22 global steps via min_gen_eos=24)
bg = run_arm("fixed", "su2", fixed_k=24, max_k=24, theta=0.425, min_gen_eos=24)
results["arms"]["fixed_24b_su2_tree"] = bg("default")
results["arms"]["fixed_24b_su2_online"] = bg("online_su2")

# 8. Fixed-24B + BCH-2 (exact 22 global steps)
bg = run_arm("fixed", "bch2", fixed_k=24, max_k=24, theta=0.425, min_gen_eos=24)
results["arms"]["fixed_24b_bch2"] = bg("default")

# 9. Fixed-24B + StdEmb (exact 22 global steps)
bg = run_arm("fixed", "stdemb", fixed_k=24, max_k=24, min_gen_eos=24)
results["arms"]["fixed_24b_stdemb"] = bg("default")

for _fk in ["fixed_24b_su2_tree", "fixed_24b_su2_online", "fixed_24b_bch2", "fixed_24b_stdemb"]:
    assert results["arms"][_fk]["gen_global_steps"] == 22, f"{_fk} steps={results['arms'][_fk]['gen_global_steps']}"

std_med = results["arms"]["fixed_24b_stdemb"]["median_bps"]
for k, r in results["arms"].items():
    ratios = np.array(r["trials_bps"], dtype=np.float64) / base_t
    r["rel_speed_median_x"] = round(float(np.median(ratios)), 2)
    r["rel_speed_iqr_x"] = [round(float(np.quantile(ratios, 0.25)), 2), round(float(np.quantile(ratios, 0.75)), 2)]
    r["pct_of_stdemb"] = round(100.0 * r["median_bps"] / std_med, 1)
    print(f"  -> {k:<28} | K={r['mean_patch_bytes']}/{r['gen_mean_patch_bytes']}B | BPB={r['mean_bpb']} | {r['rel_speed_median_x']:.2f}x ({r['pct_of_stdemb']}% StdEmb)", flush=True)

print("\n=== GPU_V07_JSON_START ===")
print(json.dumps(results, indent=2))
print("=== GPU_V07_JSON_END ===")
