"""
Phase-CP + E-CPBC v0.6 — Stage C Reproducible GPU Benchmark (NVIDIA L4, BF16):
  1. Strict Iso-Bytes training (~4.92M bytes seen across ALL 7 arms; exact train_bytes_seen logged).
  2. Associative Parallel Binary-Tree SU(2) Reduction (ceil(log2(L)) parallel steps, unit-tested
     against sequential product with max_diff < 1e-5).
  3. Includes UTF8-Heuristic + SU(2) + Cond-GRU (bridging Table 3 retrieval winner to Table 4)
     AND Fixed-24B + StdEmb + Cond-GRU control.
  4. Strictly matched 512-byte free generation, identical 64-byte prompt, 5 repeated timed trials.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    print(f"[GPU] {gpu_name} | VRAM={vram_gb} GB | PyTorch={torch.__version__}", flush=True)

    repo = Path(__file__).resolve().parent.parent.parent
    if not (repo / "negative-space").exists():
        repo = Path("/content/research")
        if not repo.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Altena-Works/research.git", str(repo)], check=True)
        else:
            subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

    cal_topics = ["negative-space", "rper", "hierarchical-session-memory", "closed-loop-rsi"]
    eval_topics = ["fourd", "local-intervention-4d", "prompt0-reversible-control", "phase-cp-ecpbc"]

    def load_corpus(topics: list[str]) -> dict[str, bytes]:
        out = {"en": bytearray(), "ja": bytearray(), "py": bytearray()}
        for t in topics:
            td = repo / t
            for p in sorted((td / "preprint").glob("*.md")):
                nl = p.name.lower()
                if "_ja." in nl:
                    out["ja"].extend(p.read_bytes() + b"\n")
                elif "_en." in nl:
                    out["en"].extend(p.read_bytes() + b"\n")
            for p in sorted((td / "scripts").glob("*.py")):
                out["py"].extend(p.read_bytes() + b"\n")
        return {k: bytes(v) for k, v in out.items()}

    tr_corp = load_corpus(cal_topics)
    ev_corp = load_corpus(eval_topics)

    bi = np.ones((256, 256), dtype=np.float64) * 0.05
    for k in ["en", "ja", "py"]:
        arr = np.frombuffer(tr_corp[k], dtype=np.uint8)
        np.add.at(bi, (arr[:-1], arr[1:]), 1.0)
    bi_p = bi / bi.sum(axis=1, keepdims=True)
    bi_bits = (-np.log2(np.clip(bi_p, 1e-9, 1.0))).astype(np.float32)

    delims = {0x20, 0x0A, 0x09, 0x2C, 0x2E, 0x28, 0x29, 0x3A, 0x3B, 0x2F}

    def segment_patches(data: bytes, mode: str, fixed_k: int = 5, budget_bits: float = 20.0, max_k: int = 16):
        n = len(data)
        patches = []
        if mode == "fixed":
            for i in range(0, n, fixed_k):
                patches.append(data[i : i + fixed_k])
        elif mode == "utf8_heuristic":
            start = 0
            for i in range(n):
                cur = i - start + 1
                nxt = i + 1
                if nxt >= n or (data[nxt] & 0xC0) == 0x80:
                    continue
                h3 = ((data[i - 2] * 31 + data[i - 1] * 17 + data[i]) & 0x07) if i >= 2 else 0
                if cur >= 12 or (cur >= 4 and (data[i] in delims or h3 == 0)):
                    patches.append(data[start:nxt])
                    start = nxt
            if start < n:
                patches.append(data[start:n])
        else:
            start, acc = 0, 0.0
            for i in range(n):
                acc += float(bi_bits[data[i - 1], data[i]]) if i > 0 else 4.0
                cur = i - start + 1
                nxt = i + 1
                if nxt >= n or (data[nxt] & 0xC0) == 0x80:
                    continue
                if cur >= max_k or (cur >= 3 and acc >= budget_bits):
                    patches.append(data[start:nxt])
                    start = nxt
                    acc = 0.0
            if start < n:
                patches.append(data[start:n])
        return patches

    rng = np.random.default_rng(42)
    axes = rng.standard_normal((256, 8, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-12
    th = 0.425
    q_tbl_np = np.concatenate([np.full((256, 8, 1), math.cos(th)), math.sin(th) * axes], axis=-1).astype(np.float32)
    q_tbl_gpu = torch.tensor(q_tbl_np, device=dev)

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

    def encode_patch_batch_su2_seq(byte_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, L = byte_ids.shape
        acc = torch.zeros((B, 8, 4), device=byte_ids.device, dtype=torch.float32)
        acc[:, :, 0] = 1.0
        for t in range(L):
            mask = (t < lengths).view(B, 1, 1)
            qb = q_tbl_gpu[byte_ids[:, t].clamp(0, 255)]
            acc = torch.where(mask, qmul_t(acc, qb), acc)
        return F.normalize(acc, dim=-1).reshape(B, 32)

    def encode_patch_batch_su2_tree(byte_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Associative Parallel Binary-Tree SU(2) Reduction in ceil(log2(L)) parallel steps."""
        B, L = byte_ids.shape
        p2 = 1 << (L - 1).bit_length()
        q = q_tbl_gpu[byte_ids.clamp(0, 255)]  # [B, L, 8, 4]
        valid = (torch.arange(L, device=byte_ids.device)[None, :] < lengths[:, None]).view(B, L, 1, 1)
        ident = torch.zeros((1, 1, 1, 4), device=byte_ids.device, dtype=torch.float32)
        ident[..., 0] = 1.0
        q = torch.where(valid, q, ident)
        if p2 > L:
            pad = ident.expand(B, p2 - L, 8, 4)
            q = torch.cat([q, pad], dim=1)
        while q.shape[1] > 1:
            q = qmul_t(q[:, 0::2], q[:, 1::2])
        return F.normalize(q[:, 0], dim=-1).reshape(B, 32)

    # Unit-test Parallel Binary-Tree vs Sequential SU(2) equivalence (< 1e-5)!
    _tb = torch.randint(0, 256, (16, 24), device=dev)
    _tl = torch.randint(1, 25, (16,), device=dev)
    tree_seq_diff = float((encode_patch_batch_su2_tree(_tb, _tl) - encode_patch_batch_su2_seq(_tb, _tl)).abs().max().item())
    assert tree_seq_diff < 1e-5, f"Tree vs Seq diff too large: {tree_seq_diff}"
    print(f"[TREE_SU2_UNIT_TEST PASS] max_diff(tree vs seq) = {tree_seq_diff:.2e}", flush=True)

    class TrueConditionalLocalDecoder(nn.Module):
        def __init__(self, d_model: int = 384, d_loc: int = 192, vocab: int = 258):
            super().__init__()
            self.BOS, self.EOS = 256, 257
            self.byte_emb = nn.Embedding(vocab, d_loc)
            self.h_proj = nn.Linear(d_model, d_loc)
            self.gru = nn.GRU(d_loc, d_loc, num_layers=1, batch_first=True)
            self.out = nn.Linear(d_loc, vocab)

        def forward_teacher(self, h_patch: torch.Tensor, target_bytes: torch.Tensor):
            N = target_bytes.shape[0]
            bos = torch.full((N, 1), self.BOS, device=target_bytes.device, dtype=torch.long)
            inp = torch.cat([bos, target_bytes[:, :-1].clamp(min=0, max=257)], dim=1)
            y, _ = self.gru(self.byte_emb(inp), torch.tanh(self.h_proj(h_patch)).unsqueeze(0))
            return self.out(y)

        @torch.no_grad()
        def step(self, prev_b: torch.Tensor, h_state: torch.Tensor):
            y, h_next = self.gru(self.byte_emb(prev_b).unsqueeze(1), h_state)
            return self.out(y.squeeze(1)), h_next

    torch.manual_seed(0)
    _dec = TrueConditionalLocalDecoder().to(dev).eval()
    _h0 = torch.randn(1, 1, 192, device=dev)
    _la, _ = _dec.step(torch.tensor([ord("a")], device=dev), _h0)
    _lb, _ = _dec.step(torch.tensor([ord("z")], device=dev), _h0)
    cond_diff = float((_la - _lb).abs().max().item())
    assert cond_diff > 0.1

    class PatchLM(nn.Module):
        def __init__(self, d_model: int = 384, n_layers: int = 4, n_heads: int = 6, use_patch: bool = True, use_su2: bool = True):
            super().__init__()
            self.use_patch, self.use_su2, self.d_model = use_patch, use_su2, d_model
            if use_patch:
                if use_su2:
                    self.su2_proj = nn.Linear(32, d_model)
                self.byte_mean_emb = nn.Embedding(256, d_model)
                self.loc_dec = TrueConditionalLocalDecoder(d_model, 192, 258)
            else:
                self.tok_emb = nn.Embedding(256, d_model)
                self.lm_head = nn.Linear(d_model, 256, bias=False)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.pos_emb = nn.Embedding(1024, d_model)

        def forward_tok_lm(self, ids: torch.Tensor):
            T = ids.shape[1]
            x = self.tok_emb(ids) + self.pos_emb(torch.arange(T, device=ids.device))
            mask = nn.Transformer.generate_square_subsequent_mask(T, device=ids.device)
            return self.lm_head(self.norm(self.blocks(x, mask=mask, is_causal=True)))

        def encode_patch_inputs(self, p_bytes: torch.Tensor, p_lens: torch.Tensor):
            B, S, L = p_bytes.shape
            flat_b, flat_l = p_bytes.reshape(B * S, L), p_lens.reshape(B * S)
            em = self.byte_mean_emb(flat_b.clamp(0, 255))
            msk = (torch.arange(L, device=p_bytes.device)[None, :] < flat_l[:, None]).unsqueeze(-1).float()
            mean_em = (em * msk).sum(dim=1) / flat_l.clamp(min=1).unsqueeze(-1).float()
            out = (self.su2_proj(encode_patch_batch_su2_tree(flat_b, flat_l)) + mean_em) if self.use_su2 else mean_em
            return out.reshape(B, S, self.d_model)

        def forward_patch_lm(self, p_bytes: torch.Tensor, p_lens: torch.Tensor, targets: torch.Tensor):
            B, S, _ = p_bytes.shape
            x = self.encode_patch_inputs(p_bytes, p_lens) + self.pos_emb(torch.arange(S, device=p_bytes.device))
            mask = nn.Transformer.generate_square_subsequent_mask(S, device=p_bytes.device)
            h = self.norm(self.blocks(x, mask=mask, is_causal=True))
            return self.loc_dec.forward_teacher(h[:, :-1, :].reshape(B * (S - 1), self.d_model), targets[:, 1:, :].reshape(B * (S - 1), targets.size(-1))), targets[:, 1:, :].reshape(B * (S - 1), targets.size(-1))

    def build_patch_tensors(patches, max_k: int):
        P = len(patches)
        b_ids = np.zeros((P, max_k), dtype=np.int64)
        lens = np.zeros(P, dtype=np.int64)
        tgts = np.full((P, max_k + 1), -100, dtype=np.int64)
        for i, p in enumerate(patches):
            L = min(len(p), max_k)
            arr = np.frombuffer(p[:L], dtype=np.uint8)
            b_ids[i, :L] = arr; lens[i] = L; tgts[i, :L] = arr; tgts[i, L] = 257
        return torch.tensor(b_ids), torch.tensor(lens), torch.tensor(tgts)

    INIT_PROMPT = ev_corp["en"][:64]
    GEN_LEN = 512
    N_TRIALS = 5
    TARGET_TRAIN_BYTES = 4_915_200  # Exact Iso-Bytes budget across ALL 7 arms (32 * 256 * 600)!

    def run_arm(name: str, mode: str, fixed_k: int, use_su2: bool = True):
        torch.manual_seed(42); torch.cuda.manual_seed_all(42); torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        if mode == "byte":
            model = PatchLM(use_patch=False).to(dev)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
            tr_t = torch.tensor(np.frombuffer(tr_corp["en"] + tr_corp["ja"] + tr_corp["py"], dtype=np.uint8).copy(), dtype=torch.long)
            BS, T = 32, 256
            steps = TARGET_TRAIN_BYTES // (BS * T)
            bytes_seen = 0
            for _ in range(steps):
                starts = torch.randint(0, len(tr_t) - T - 1, (BS,))
                x = torch.stack([tr_t[s : s + T] for s in starts]).to(dev)
                y = torch.stack([tr_t[s + 1 : s + T + 1] for s in starts]).to(dev)
                bytes_seen += BS * T
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model.forward_tok_lm(x).reshape(-1, 256), y.reshape(-1))
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval(); bpbs = {}
            with torch.no_grad():
                for dom in ["en", "ja", "py"]:
                    ev_t = torch.tensor(np.frombuffer(ev_corp[dom][:24576], dtype=np.uint8).copy(), dtype=torch.long)
                    tot_nats, tot_b = 0.0, 0
                    for ci in range((len(ev_t) - 1) // T):
                        x = ev_t[ci * T : (ci + 1) * T].unsqueeze(0).to(dev)
                        y = ev_t[ci * T + 1 : (ci + 1) * T + 1].unsqueeze(0).to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16): l = model.forward_tok_lm(x)
                        tot_nats += float(F.cross_entropy(l.reshape(-1, 256), y.reshape(-1), reduction="sum").item()); tot_b += T
                    bpbs[dom] = round(tot_nats / (tot_b * math.log(2.0)), 4)
            init_ids = torch.tensor(np.frombuffer(INIT_PROMPT, dtype=np.uint8).copy(), dtype=torch.long, device=dev).unsqueeze(0)
            with torch.no_grad():
                for _ in range(8):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16): _ = model.forward_tok_lm(init_ids)
            trial_bps = []
            for _ in range(N_TRIALS):
                ctx = init_ids.clone(); torch.cuda.synchronize(); tg0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(GEN_LEN):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16): l = model.forward_tok_lm(ctx[:, -256:])
                        ctx = torch.cat([ctx, l[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
                torch.cuda.synchronize(); trial_bps.append(GEN_LEN / (time.perf_counter() - tg0))
            return {
                "params_M": round(n_params / 1e6, 3), "mean_patch_bytes": 1.0, "gen_global_steps": GEN_LEN,
                "gen_mean_patch_bytes": 1.0, "gen_eos_stop_pct": 0.0, "train_steps": steps,
                "train_bytes_seen": bytes_seen, "bpb": bpbs, "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4),
                "emitted_bytes_exact": GEN_LEN, "trials_bps": [round(x, 1) for x in trial_bps],
                "median_bps": round(float(np.median(trial_bps)), 1),
                "iqr_bps": [round(float(np.quantile(trial_bps, 0.25)), 1), round(float(np.quantile(trial_bps, 0.75)), 1)],
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1), "train_sec": round(time.perf_counter() - t0, 1),
            }

        max_k = fixed_k if mode == "fixed" else (12 if mode == "utf8_heuristic" else 16)
        model = PatchLM(use_patch=True, use_su2=use_su2).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01)
        tr_patches = []
        for dom in ["en", "ja", "py"]:
            tr_patches.extend(segment_patches(tr_corp[dom], mode, fixed_k=fixed_k, budget_bits=20.0, max_k=max_k))
        mean_k = sum(len(p) for p in tr_patches) / len(tr_patches)
        b_all, l_all, t_all = build_patch_tensors(tr_patches, max_k)
        # Match ~256 raw bytes per sequence (S = max(10, round(256 / mean_k))) AND exact 600 steps -> Iso-Bytes (~4.92M B)!
        BS = 32
        S = max(10, int(round(256.0 / mean_k)))
        steps = 600
        bytes_seen = 0
        for _ in range(steps):
            starts = torch.randint(0, len(tr_patches) - S - 1, (BS,))
            pb = torch.stack([b_all[s : s + S] for s in starts]).to(dev)
            pl = torch.stack([l_all[s : s + S] for s in starts]).to(dev)
            pt = torch.stack([t_all[s : s + S] for s in starts]).to(dev)
            bytes_seen += int(pl[:, 1:].sum().item())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, tgt = model.forward_patch_lm(pb, pl, pt)
                loss = F.cross_entropy(logits.reshape(-1, 258), tgt.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); bpbs = {}
        with torch.no_grad():
            for dom in ["en", "ja", "py"]:
                ev_p = segment_patches(ev_corp[dom][:24576], mode, fixed_k=fixed_k, budget_bits=20.0, max_k=max_k)
                eb, el, et = build_patch_tensors(ev_p, max_k)
                tot_nats, tot_b = 0.0, 0
                for ci in range(max(1, (len(ev_p) - 1) // S)):
                    pb = eb[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                    pl = el[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                    pt = et[ci * S : (ci + 1) * S].unsqueeze(0).to(dev)
                    if pb.size(1) < 2: continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16): logits, tgt = model.forward_patch_lm(pb, pl, pt)
                    tot_nats += float(F.cross_entropy(logits.reshape(-1, 258), tgt.reshape(-1), ignore_index=-100, reduction="sum").item())
                    tot_b += int(pl[0, 1:].sum().item())
                bpbs[dom] = round(tot_nats / (max(tot_b, 1) * math.log(2.0)), 4)

        init_p = segment_patches(INIT_PROMPT, mode, fixed_k=fixed_k, budget_bits=20.0, max_k=max_k)
        ib, il, _ = build_patch_tensors(init_p, max_k)
        with torch.no_grad():
            init_embs = model.encode_patch_inputs(ib.unsqueeze(0).to(dev), il.unsqueeze(0).to(dev))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16): _ = model.blocks(init_embs)
        trial_bps, trial_steps, trial_eos_pct = [], [], []
        for _ in range(N_TRIALS):
            ctx_embs = init_embs.clone(); emitted = 0; n_steps = 0; n_eos_stops = 0; torch.cuda.synchronize(); tg0 = time.perf_counter()
            with torch.no_grad():
                while emitted < GEN_LEN:
                    n_steps += 1
                    cur_s = min(ctx_embs.size(1), 64); pos = torch.arange(cur_s, device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        mask = nn.Transformer.generate_square_subsequent_mask(cur_s, device=dev)
                        h = model.norm(model.blocks(ctx_embs[:, -cur_s:, :] + model.pos_emb(pos), mask=mask, is_causal=True))
                        h_loc = torch.tanh(model.loc_dec.h_proj(h[:, -1, :])).unsqueeze(0)
                        prev_b = torch.tensor([model.loc_dec.BOS], device=dev, dtype=torch.long)
                        p_bytes = []
                        stopped_by_eos = False
                        for _ in range(min(max_k, GEN_LEN - emitted)):
                            lg, h_loc = model.loc_dec.step(prev_b, h_loc)
                            nb = int(lg.argmax(dim=-1).item())
                            if nb == model.loc_dec.EOS:
                                if not p_bytes:
                                    nb = int(lg[:, :256].argmax(dim=-1).item())
                                    p_bytes.append(nb); prev_b = torch.tensor([nb], device=dev, dtype=torch.long); continue
                                stopped_by_eos = True
                                break
                            if nb >= 256: nb = 32
                            p_bytes.append(nb); prev_b = torch.tensor([nb], device=dev, dtype=torch.long)
                        if stopped_by_eos:
                            n_eos_stops += 1
                        emitted += len(p_bytes)
                        pb_t = torch.zeros((1, 1, max_k), device=dev, dtype=torch.long)
                        pb_t[0, 0, :len(p_bytes)] = torch.tensor(p_bytes, device=dev)
                        pl_t = torch.tensor([[len(p_bytes)]], device=dev, dtype=torch.long)
                        ctx_embs = torch.cat([ctx_embs, model.encode_patch_inputs(pb_t, pl_t)], dim=1)
            torch.cuda.synchronize(); assert emitted == GEN_LEN
            trial_bps.append(GEN_LEN / (time.perf_counter() - tg0))
            trial_steps.append(n_steps)
            trial_eos_pct.append(100.0 * n_eos_stops / max(n_steps, 1))
        med_steps = float(np.median(trial_steps))
        return {
            "params_M": round(n_params / 1e6, 3), "mean_patch_bytes": round(mean_k, 2),
            "gen_global_steps": int(round(med_steps)), "gen_mean_patch_bytes": round(GEN_LEN / med_steps, 2),
            "gen_eos_stop_pct": round(float(np.median(trial_eos_pct)), 1), "train_steps": steps,
            "seq_patches_S": S, "train_bytes_seen": bytes_seen, "bpb": bpbs,
            "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4), "emitted_bytes_exact": GEN_LEN,
            "trials_bps": [round(x, 1) for x in trial_bps], "median_bps": round(float(np.median(trial_bps)), 1),
            "iqr_bps": [round(float(np.quantile(trial_bps, 0.25)), 1), round(float(np.quantile(trial_bps, 0.75)), 1)],
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1), "train_sec": round(time.perf_counter() - t0, 1),
        }

    arms_cfg = [
        ("byte_lm_k1", "byte", 1, False),
        ("fixed_5b_su2_cond", "fixed", 5, True),
        ("utf8_heuristic_su2_cond", "utf8_heuristic", 12, True),
        ("causal_ecpbc_su2_cond", "ecpbc", 16, True),
        ("fixed_12b_su2_cond", "fixed", 12, True),
        ("fixed_24b_su2_cond", "fixed", 24, True),
        ("fixed_24b_stdemb_cond", "fixed", 24, False),
    ]
    results: dict = {
        "version": "v0.6",
        "gpu": f"{gpu_name} ({vram_gb} GB VRAM, BF16, PyTorch {torch.__version__})",
        "protocol": {
            "iso_bytes_target": TARGET_TRAIN_BYTES,
            "su2_reduction": "parallel_binary_tree_ceil_log2_L",
            "tree_vs_seq_max_diff": round(tree_seq_diff, 8),
            "gen_len_exact_bytes": GEN_LEN,
            "init_prompt_bytes": len(INIT_PROMPT),
            "n_timed_trials": N_TRIALS,
            "train_steps": 600,
        },
        "conditional_feedback_unit_test_max_diff": round(cond_diff, 4),
        "arms": {},
    }
    base_trials = None
    for aname, amode, ak, usu2 in arms_cfg:
        print(f"Running {aname}...", flush=True)
        r = run_arm(aname, amode, ak, use_su2=usu2)
        if aname == "byte_lm_k1":
            base_trials = np.array(r["trials_bps"], dtype=np.float64)
        ratios = np.array(r["trials_bps"], dtype=np.float64) / base_trials
        r["rel_speed_median_x"] = round(float(np.median(ratios)), 2)
        r["rel_speed_iqr_x"] = [round(float(np.quantile(ratios, 0.25)), 2), round(float(np.quantile(ratios, 0.75)), 2)]
        results["arms"][aname] = r
        print(
            f"  -> {aname}: bytes={r['train_bytes_seen']/1e6:.2f}M | TrainK={r['mean_patch_bytes']} GenK={r['gen_mean_patch_bytes']} (steps={r['gen_global_steps']}, eos={r['gen_eos_stop_pct']}%) | BPB={r['mean_bpb']} | "
            f"rel={r['rel_speed_median_x']}x (IQR {r['rel_speed_iqr_x']}) | median={r['median_bps']} B/s",
            flush=True,
        )

    print("\n=== GPU_V06_ISO_JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== GPU_V06_ISO_JSON_END ===")


if __name__ == "__main__":
    main()
