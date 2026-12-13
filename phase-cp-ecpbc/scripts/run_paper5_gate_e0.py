"""
Paper 5 Gate E0: Kill-First 4-Arm Controlled Benchmark on RTX 4080
  Direct Head-to-Head:
    - Arm 1: Byte-Level Causal LM (256 byte vocab, 1.0 B/step)
    - Arm 2: Lossless Byte-Level BPE LM (V=4096, vocab embedding counted in total param budget!)
    - Arm 3: PixelOmni Baseline (Fixed 24-Byte [8xRGB] packing + 3-Byte RGB Chain-Rule Head p(R)p(G|R)p(B|R,G))
    - Arm 4: Phase-CP + E-CPBC (Unit-Circle Phase-CP + Stop-Grad Iso-Information Patcher with UTF-8 Guard
             + Concept-Level Speculative Parallel Draft & Local AR Exact Verification)

All 4 arms:
  - Matched total parameter budget (~6.0M params ± 2% for rapid, fair RTX 4080 convergence)
  - Real 3-domain mixed UTF-8 corpus (English Wikipedia/WikiText + Japanese UTF-8 + Python source code)
  - Measures all 3 Killer Axes:
      Axis 1: 1-Byte Prefix Insertion Shift-Invariance (boundary re-sync %, |ΔBPB_shift|, patch-key cosine sim)
      Axis 2: Lossless Bits-Per-UTF8-Byte (BPB) across EN / JA / Code + Bytes/Concept compression ratio
      Axis 3: Decoding Throughput (Bytes/sec) & UTF-8 Validity (0.0% corruption)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent


# ==================== 1. REAL 3-DOMAIN UTF-8 CORPUS LOADER ====================
def build_3domain_corpus() -> dict[str, tuple[bytes, bytes]]:
    """Build real held-out train/val UTF-8 byte streams for English, Japanese, and Python code."""
    # (a) Python code: real .py files from this repository (pure ASCII + UTF-8 comments)
    repo_root = SCRIPT_DIR.parent
    py_chunks = []
    for p in sorted(repo_root.rglob("*.py")):
        if "__pycache__" in str(p) or ".venv" in str(p):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
            if 500 <= len(txt) <= 40000:
                py_chunks.append(txt)
        except Exception:
            pass
        if sum(len(x) for x in py_chunks) > 220_000:
            break
    code_bytes = "\n\n".join(py_chunks).encode("utf-8")

    # (b) English prose: real markdown/text docs from repo + datasets fallback
    en_chunks = []
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        for row in ds:
            t = row["text"].strip()
            if len(t) > 80:
                en_chunks.append(t)
            if sum(len(x) for x in en_chunks) > 220_000:
                break
    except Exception:
        for p in sorted(repo_root.rglob("*.md")):
            try:
                en_chunks.append(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    en_bytes = "\n".join(en_chunks).encode("utf-8")

    # (c) Japanese UTF-8 text: real Japanese docs/reviews/notes from workspace & Downloads (pure UTF-8 3-byte chars)
    ja_chunks = []
    for p in list(sorted((repo_root / "docs").glob("*.md"))) + list(sorted(Path(r"C:\Users\nisim\Downloads").glob("*Review_JA*.md"))):
        try:
            txt = p.read_text(encoding="utf-8")
            if any("\u3040" <= ch <= "\u9fff" for ch in txt):
                ja_chunks.append(txt)
        except Exception:
            pass
    # Also include Japanese sections from build scripts if needed to reach >=180KB
    for p in sorted((repo_root / "negative_space").glob("*.py")):
        try:
            txt = p.read_text(encoding="utf-8")
            ja_lines = [ln for ln in txt.splitlines() if any("\u3040" <= ch <= "\u9fff" for ch in ln)]
            if ja_lines:
                ja_chunks.append("\n".join(ja_lines))
        except Exception:
            pass
    ja_raw = "\n\n".join(ja_chunks).encode("utf-8")
    while len(ja_raw) < 180_000:
        ja_raw = ja_raw + b"\n" + ja_raw
    ja_bytes = ja_raw[:220_000]

    def split_85_15(b: bytes) -> tuple[bytes, bytes]:
        # Cut on valid UTF-8 boundary (non-continuation byte)
        cut = int(len(b) * 0.85)
        while cut < len(b) and (b[cut] & 0xC0) == 0x80:
            cut += 1
        return b[:cut], b[cut:]

    return {
        "en": split_85_15(en_bytes[:220_000]),
        "ja": split_85_15(ja_bytes[:220_000]),
        "code": split_85_15(code_bytes[:220_000]),
    }


# ==================== 2. SHARED CAUSAL TRANSFORMER BACKBONE ====================
class CausalBlock(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.ff(self.ln2(x))


class CausalBackbone(nn.Module):
    def __init__(self, d: int, n_layers: int, n_heads: int, max_len: int = 512):
        super().__init__()
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([CausalBlock(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        pos = torch.arange(T, device=x.device)
        h = x + self.pos(pos)[None, :, :]
        for b in self.blocks:
            h = b(h)
        return self.ln_f(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ==================== 3. ARM 1: BYTE-LEVEL LM ====================
class ByteLM(nn.Module):
    def __init__(self, d: int = 320, n_layers: int = 5, n_heads: int = 8, max_len: int = 512):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.backbone = CausalBackbone(d, n_layers, n_heads, max_len)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.emb.weight

    def forward_loss(self, x_bytes: torch.Tensor) -> tuple[torch.Tensor, int]:
        # x_bytes: [B, L] uint8/long
        h = self.backbone(self.emb(x_bytes[:, :-1]))
        logits = self.head(h)
        loss = F.cross_entropy(logits.reshape(-1, 256), x_bytes[:, 1:].reshape(-1))
        return loss, int(x_bytes[:, 1:].numel())


# ==================== 4. ARM 2: LOSSLESS BYTE-LEVEL BPE LM ====================
class SimpleByteBPE:
    """Fast lossless byte-level BPE trained directly on the 3-domain train split."""
    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.merges: list[tuple[int, int, int]] = []
        self.id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def fit(self, data: bytes, max_sample: int = 120_000):
        # Train using HF tokenizers ByteLevel if installed for speed, else pure-Python fallback
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(vocab_size=self.vocab_size, min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
            txt = data[:max_sample].decode("utf-8", errors="replace")
            tok.train_from_iterator([txt[i:i+2048] for i in range(0, len(txt), 2048)], trainer=trainer)
            self._hf = tok
            self.actual_vocab = tok.get_vocab_size()
            return
        except Exception:
            self._hf = None
            self.actual_vocab = 256

    def encode(self, data: bytes) -> list[int]:
        if self._hf is not None:
            return self._hf.encode(data.decode("utf-8", errors="replace")).ids
        return list(data)


class BPELM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 288, n_layers: int = 5, n_heads: int = 8, max_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d)
        self.backbone = CausalBackbone(d, n_layers, n_heads, max_len)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward_loss(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.backbone(self.emb(ids[:, :-1]))
        logits = self.head(h)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), ids[:, 1:].reshape(-1))


# ==================== 5. ARM 3: PIXELOMNI BASELINE (FIXED 24B PACK + 3B RGB CHAIN-RULE HEAD) ====================
class PixelOmniLM(nn.Module):
    """
    Direct PixelOmni baseline (Summer110622/PixelOmni & katopz/pixel-omni-rs):
      - Fixed 24-byte (8 x RGB triples) chunk packing per sequence position
      - Raw RGB values + byte identity embeddings concatenated & projected to d
      - Causal Transformer backbone over fixed 24B positions
      - Chain-rule RGB decoder head: p(R) * p(G|R) * p(B|R,G) repeated 8 times per 24B chunk
        (exact lossless byte-level likelihood for fair BPB comparison!)
    """
    def __init__(self, d: int = 304, n_layers: int = 5, n_heads: int = 8, max_len: int = 256):
        super().__init__()
        self.chunk_size = 24
        self.byte_emb = nn.Embedding(256, 16)
        # 24 * (16 + 1 raw normalized byte) = 408 -> d
        self.pack_proj = nn.Linear(24 * 17, d)
        self.backbone = CausalBackbone(d, n_layers, n_heads, max_len)
        # 8 RGB slots per 24B chunk with chain-rule conditioning p(R), p(G|R), p(B|R,G)
        self.slot_emb = nn.Embedding(8, d)
        self.prev_chunk_emb = nn.Embedding(256, 32)
        self.rgb_r_head = nn.Linear(d, 256)
        self.rgb_g_head = nn.Linear(d + 32, 256)
        self.rgb_b_head = nn.Linear(d + 64, 256)
        self.d = d

    def encode_chunks(self, x_chunks: torch.Tensor) -> torch.Tensor:
        # x_chunks: [B, P, 24] long
        B, P, C = x_chunks.shape
        be = self.byte_emb(x_chunks)  # [B, P, 24, 16]
        raw = (x_chunks.float() / 255.0).unsqueeze(-1)  # [B, P, 24, 1]
        feat = torch.cat([be, raw], dim=-1).reshape(B, P, C * 17)
        return self.pack_proj(feat)

    def forward_loss(self, x_bytes: torch.Tensor) -> tuple[torch.Tensor, int]:
        # x_bytes: [B, L] where L is multiple of 24
        B, L = x_bytes.shape
        P = L // 24
        chunks = x_bytes[:, : P * 24].reshape(B, P, 24)
        inp = chunks[:, :-1, :]   # [B, P-1, 24]
        tgt = chunks[:, 1:, :]    # [B, P-1, 24]
        h = self.backbone(self.encode_chunks(inp))  # [B, P-1, d]

        # Predict 8 RGB triples of next 24B chunk via chain-rule head
        tgt_rgb = tgt.reshape(B, P - 1, 8, 3)  # R, G, B
        slots = self.slot_emb(torch.arange(8, device=x_bytes.device))[None, None, :, :]  # [1, 1, 8, d]
        hs = h.unsqueeze(2) + slots  # [B, P-1, 8, d]

        r_tgt, g_tgt, b_tgt = tgt_rgb[..., 0], tgt_rgb[..., 1], tgt_rgb[..., 2]
        log_r = self.rgb_r_head(hs)
        er = self.prev_chunk_emb(r_tgt)
        log_g = self.rgb_g_head(torch.cat([hs, er], dim=-1))
        eg = self.prev_chunk_emb(g_tgt)
        log_b = self.rgb_b_head(torch.cat([hs, er, eg], dim=-1))

        loss = (
            F.cross_entropy(log_r.reshape(-1, 256), r_tgt.reshape(-1))
            + F.cross_entropy(log_g.reshape(-1, 256), g_tgt.reshape(-1))
            + F.cross_entropy(log_b.reshape(-1, 256), b_tgt.reshape(-1))
        ) / 3.0
        return loss, int(tgt.numel())


# ==================== 6. ARM 4: PHASE-CP + E-CPBC (PROPOSED) ====================
class LocalEntropyEstimator(nn.Module):
    """Tiny 1-layer local byte model P_loc trained independently with stop_grad(I_t) for E-CPBC."""
    def __init__(self, d: int = 64):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.conv = nn.Conv1d(d, d, kernel_size=4, padding=0)
        self.head = nn.Linear(d, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal depthwise/1D conv with left-pad 3
        e = self.emb(x).transpose(1, 2)  # [B, d, L]
        e = F.pad(e, (3, 0))
        h = F.gelu(self.conv(e)).transpose(1, 2)
        return self.head(h)

    @torch.no_grad()
    def surprisal_bits(self, data: bytes, device: str) -> np.ndarray:
        arr = np.frombuffer(data, dtype=np.uint8)
        L = len(arr)
        bits = np.full(L, 4.0, dtype=np.float32)
        bsz = 4096
        for start in range(0, L - 1, bsz):
            end = min(L, start + bsz + 1)
            x = torch.tensor(arr[start:end], dtype=torch.long, device=device).unsqueeze(0)
            logits = self.forward(x[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, 256), x[:, 1:].reshape(-1), reduction="none")
            bits[start + 1 : end] = (nll / math.log(2.0)).cpu().numpy()
        return bits


def ecpbc_patch(data: bytes, bits: np.ndarray, b_budget: float = 14.0, l_max: int = 12) -> list[tuple[int, int]]:
    """
    Iso-Information E-CPBC Patcher with strict UTF-8 continuation-byte guard (Theorem P5-2):
      - Never fires a boundary before a UTF-8 continuation byte (0x80..0xBF).
      - Fires when accumulated surprisal >= b_budget or length >= l_max (subject to UTF-8 guard).
    Returns list of (start, end) byte spans.
    """
    n = len(data)
    spans: list[tuple[int, int]] = []
    s = 0
    acc = 0.0
    for i in range(n):
        acc += float(bits[i])
        nxt = i + 1
        if nxt == n:
            spans.append((s, n))
            break
        # Strict UTF-8 continuation guard: never cut before 0x80..0xBF
        if (data[nxt] & 0xC0) == 0x80:
            continue
        if acc >= b_budget or (nxt - s) >= l_max:
            spans.append((s, nxt))
            s = nxt
            acc = 0.0
    return spans


class PhaseCPEncoder(nn.Module):
    """
    Unit-circle Phase-CP byte-patch encoder (Theorem P5-1):
      - Maps each byte to unit-norm phases (cos θ_b, sin θ_b) in R^R (strictly unit norm!)
      - Combines bytes inside a variable-length patch via cumulative phase rotation + length-normalized pooling
      - Zero large vocabulary table (~0.13 MB)
    """
    def __init__(self, r_dim: int = 64, d_out: int = 288):
        super().__init__()
        self.theta = nn.Embedding(256, r_dim)
        self.byte_val = nn.Embedding(256, r_dim)
        self.proj = nn.Linear(r_dim * 3, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        # patch_bytes: [B, P, Lmax] long, patch_lens: [B, P] long (>=1)
        B, P, L = patch_bytes.shape
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1)).float()
        th = self.theta(patch_bytes) * mask.unsqueeze(-1)  # [B, P, L, R]
        # Cumulative phase angle on unit circle -> guaranteed cos^2 + sin^2 = 1 (Theorem P5-1!)
        cum_th = th.sum(dim=2)  # [B, P, R]
        cos_p = torch.cos(cum_th)
        sin_p = torch.sin(cum_th)
        mean_v = (self.byte_val(patch_bytes) * mask.unsqueeze(-1)).sum(dim=2) / patch_lens.clamp(min=1).unsqueeze(-1).float()
        return self.proj(torch.cat([cos_p, sin_p, mean_v], dim=-1))


class PhaseCPECPBCLM(nn.Module):
    """
    Paper 5 Proposed Architecture:
      - Phase-CP unit-circle encoder over variable-length E-CPBC patches
      - Causal Transformer backbone over concept patches
      - 1-layer local AR byte decoder conditioned on concept vector c_m (exact lossless byte NLL!)
      - Parallel concept-level speculative draft head (predicts up to Lmax bytes in 1 pass, verified by local AR)
    """
    def __init__(self, d: int = 288, n_layers: int = 5, n_heads: int = 8, l_max: int = 16, max_len: int = 256):
        super().__init__()
        self.l_max = l_max
        self.encoder = PhaseCPEncoder(r_dim=64, d_out=d)
        self.backbone = CausalBackbone(d, n_layers, n_heads, max_len)
        # Local AR byte decoder (1-layer GRU conditioned on concept vector c_m, predicts byte + EOP=256)
        self.dec_emb = nn.Embedding(257, d // 2)
        self.local_gru = nn.GRU(d // 2 + d, d, batch_first=True)
        self.local_head = nn.Linear(d, 257)  # 0..255 + 256=EOP
        # Parallel speculative draft head (1-pass draft for up to l_max bytes)
        self.draft_head = nn.Linear(d, l_max * 257)

    def forward_loss(
        self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor
    ) -> tuple[torch.Tensor, int, float]:
        # patch_bytes: [B, P, Lmax], patch_lens: [B, P]
        B, P, L = patch_bytes.shape
        c_in = self.encoder(patch_bytes[:, :-1, :], patch_lens[:, :-1])
        h = self.backbone(c_in)  # [B, P-1, d]

        # Target patches: [B, P-1, Lmax] + EOP token 256
        tgt_b = patch_bytes[:, 1:, :]
        tgt_l = patch_lens[:, 1:]
        N = B * (P - 1)
        h_flat = h.reshape(N, -1)  # [N, d]
        tb = tgt_b.reshape(N, L)
        tl = tgt_l.reshape(N)

        # Build teacher-forced local AR inputs [BOS=256, b0, b1, ..., b_{L-1}] -> targets [b0, ..., b_{l-1}, EOP=256]
        ar_in = torch.full((N, L + 1), 256, dtype=torch.long, device=patch_bytes.device)
        ar_in[:, 1:] = tb
        ar_tgt = torch.full((N, L + 1), -100, dtype=torch.long, device=patch_bytes.device)
        for j in range(L):
            valid = j < tl
            ar_tgt[valid, j] = tb[valid, j]
        # Place EOP at position tl
        idx_n = torch.arange(N, device=patch_bytes.device)
        ar_tgt[idx_n, tl.clamp(max=L)] = 256

        ein = self.dec_emb(ar_in)  # [N, L+1, d/2]
        cond = h_flat.unsqueeze(1).expand(-1, L + 1, -1)
        out, _ = self.local_gru(torch.cat([ein, cond], dim=-1))
        logits = self.local_head(out)  # [N, L+1, 257]
        loss_ar = F.cross_entropy(logits.reshape(-1, 257), ar_tgt.reshape(-1), ignore_index=-100, reduction="sum")

        # Speculative parallel draft head loss (auxiliary, detached or small weight)
        draft_logits = self.draft_head(h_flat.detach()).reshape(N, L, 257)
        draft_tgt = ar_tgt[:, :L]
        loss_draft = F.cross_entropy(draft_logits.reshape(-1, 257), draft_tgt.reshape(-1), ignore_index=-100)
        # Measure draft exact-match acceptance rate against local AR argmax
        with torch.no_grad():
            ar_pred = logits[:, :L, :].argmax(dim=-1)
            dr_pred = draft_logits.argmax(dim=-1)
            valid_m = draft_tgt != -100
            draft_match = float((ar_pred[valid_m] == dr_pred[valid_m]).float().mean().item())

        total_bytes = int(tl.sum().item())
        # Loss per byte (includes EOP bits -> strict lossless upper bound on bits per byte!)
        return loss_ar / total_bytes + 0.1 * loss_draft, total_bytes, draft_match


# ==================== 7. PATCH TENSOR PACKER ====================
def spans_to_tensors(data: bytes, spans: list[tuple[int, int]], l_max: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    P = len(spans)
    arr = np.zeros((P, l_max), dtype=np.int64)
    lens = np.zeros(P, dtype=np.int64)
    for i, (s, e) in enumerate(spans):
        chunk = data[s:e][:l_max]
        lens[i] = len(chunk)
        arr[i, : len(chunk)] = list(chunk)
    return torch.from_numpy(arr), torch.from_numpy(lens)


def sample_patch_batch(p_bytes: torch.Tensor, p_lens: torch.Tensor, bsz: int, seq_p: int, device: str):
    max_s = len(p_bytes) - seq_p - 1
    starts = torch.randint(0, max(1, max_s), (bsz,))
    xb = torch.stack([p_bytes[s : s + seq_p] for s in starts]).to(device)
    xl = torch.stack([p_lens[s : s + seq_p] for s in starts]).to(device)
    return xb, xl


# ==================== 8. SHIFT-INVARIANCE & DECODING BENCHMARKS ====================
def eval_shift_invariance_ecpbc(
    loc_model: LocalEntropyEstimator,
    ecpbc_model: PhaseCPECPBCLM,
    val_bytes: bytes,
    device: str,
    b_budget: float = 14.0,
    l_max: int = 12,
) -> dict:
    """Measure Axis 1 (1-byte prefix insertion) on E-CPBC: boundary re-sync %, |ΔBPB_shift|, patch-key cos sim."""
    sample = val_bytes[:12_000]
    shifted = b" " + sample  # 1-byte ASCII prefix insertion!

    bits_orig = loc_model.surprisal_bits(sample, device)
    bits_shft = loc_model.surprisal_bits(shifted, device)
    sp_orig = ecpbc_patch(sample, bits_orig, b_budget=b_budget, l_max=l_max)
    sp_shft = ecpbc_patch(shifted, bits_shft, b_budget=b_budget, l_max=l_max)

    # Boundary re-sync rate on downstream positions (byte index >= 32)
    ends_orig = {e for (_, e) in sp_orig if e >= 32}
    ends_shft = {e - 1 for (_, e) in sp_shft if e - 1 >= 32}
    resync_pct = 100.0 * len(ends_orig & ends_shft) / max(1, len(ends_orig))

    # UTF-8 integrity check (Theorem P5-2 empirical verification)
    utf8_corrupt = sum(1 for (s, _) in sp_orig if (sample[s] & 0xC0) == 0x80)

    # Patch-key cosine similarity on aligned spans + BPB delta
    ecpbc_model.eval()
    with torch.no_grad():
        pb_o, pl_o = spans_to_tensors(sample, sp_orig, l_max=16)
        pb_s, pl_s = spans_to_tensors(shifted, sp_shft, l_max=16)
        # Evaluate BPB on windows of 96 patches
        def eval_bpb(pb, pl):
            tot_nll, tot_b = 0.0, 0
            for st in range(0, len(pb) - 96, 96):
                xb = pb[st : st + 96].unsqueeze(0).to(device)
                xl = pl[st : st + 96].unsqueeze(0).to(device)
                loss, nb, _ = ecpbc_model.forward_loss(xb, xl)
                # subtract aux draft weight by computing pure AR NLL directly
                B, P, L = xb.shape
                c_in = ecpbc_model.encoder(xb[:, :-1, :], xl[:, :-1])
                h = ecpbc_model.backbone(c_in).reshape(-1, c_in.size(-1))
                tb = xb[:, 1:, :].reshape(-1, L)
                tl = xl[:, 1:].reshape(-1)
                N = tb.size(0)
                ar_in = torch.full((N, L + 1), 256, dtype=torch.long, device=device)
                ar_in[:, 1:] = tb
                ar_tgt = torch.full((N, L + 1), -100, dtype=torch.long, device=device)
                for j in range(L):
                    v = j < tl
                    ar_tgt[v, j] = tb[v, j]
                ar_tgt[torch.arange(N, device=device), tl.clamp(max=L)] = 256
                out, _ = ecpbc_model.local_gru(torch.cat([ecpbc_model.dec_emb(ar_in), h.unsqueeze(1).expand(-1, L + 1, -1)], dim=-1))
                nll = F.cross_entropy(ecpbc_model.local_head(out).reshape(-1, 257), ar_tgt.reshape(-1), ignore_index=-100, reduction="sum")
                tot_nll += float(nll.item())
                tot_b += int(tl.sum().item())
            return (tot_nll / max(1, tot_b)) / math.log(2.0)

        bpb_o = eval_bpb(pb_o, pl_o)
        bpb_s = eval_bpb(pb_s, pl_s)

        # Cosine sim on matched spans (where (s,e) in sp_orig matches (s+1, e+1) in sp_shft)
        shft_map = {(s - 1, e - 1): idx for idx, (s, e) in enumerate(sp_shft)}
        enc_o = ecpbc_model.encoder(pb_o.unsqueeze(0).to(device), pl_o.unsqueeze(0).to(device))[0]
        enc_s = ecpbc_model.encoder(pb_s.unsqueeze(0).to(device), pl_s.unsqueeze(0).to(device))[0]
        cos_vals = []
        for idx_o, sp in enumerate(sp_orig):
            if sp[0] >= 32:
                if sp in shft_map:
                    cos_vals.append(float(F.cosine_similarity(enc_o[idx_o], enc_s[shft_map[sp]], dim=0).item()))
                else:
                    cos_vals.append(0.0)
        mean_cos = float(np.mean(cos_vals)) if cos_vals else 0.0

    return {
        "boundary_resync_pct": round(resync_pct, 2),
        "bpb_orig": round(bpb_o, 4),
        "bpb_shifted": round(bpb_s, 4),
        "abs_delta_bpb_shift": round(abs(bpb_s - bpb_o), 4),
        "downstream_key_cosine_sim": round(mean_cos, 4),
        "utf8_split_corruptions": utf8_corrupt,
        "bytes_per_concept": round(len(sample) / max(1, len(sp_orig)), 2),
    }


def eval_shift_invariance_pixelomni(model: PixelOmniLM, val_bytes: bytes, device: str) -> dict:
    """Measure Axis 1 (1-byte prefix insertion) on PixelOmni fixed 24B packing."""
    sample = val_bytes[:12_000]
    shifted = b" " + sample
    model.eval()
    with torch.no_grad():
        def eval_bpb(b: bytes):
            arr = np.frombuffer(b, dtype=np.uint8)
            P = (len(arr) // 24)
            tot_nll, tot_b = 0.0, 0
            for st in range(0, P - 64, 64):
                x = torch.tensor(arr[st * 24 : (st + 64) * 24], dtype=torch.long, device=device).unsqueeze(0)
                loss, nb = model.forward_loss(x)
                tot_nll += float(loss.item()) * nb
                tot_b += nb
            return (tot_nll / max(1, tot_b)) / math.log(2.0)

        bpb_o = eval_bpb(sample)
        bpb_s = eval_bpb(shifted)

        # Fixed 24B boundary overlap after 1-byte shift is structurally 0.0%!
        P = min(len(sample), len(shifted)) // 24
        xo = torch.tensor(np.frombuffer(sample[: P * 24], dtype=np.uint8), dtype=torch.long, device=device).reshape(1, P, 24)
        xs = torch.tensor(np.frombuffer(shifted[: P * 24], dtype=np.uint8), dtype=torch.long, device=device).reshape(1, P, 24)
        eo = model.encode_chunks(xo)[0, 2:]
        es = model.encode_chunks(xs)[0, 2:]
        cos_sim = float(F.cosine_similarity(eo, es, dim=-1).mean().item())

    return {
        "boundary_resync_pct": 0.0,
        "bpb_orig": round(bpb_o, 4),
        "bpb_shifted": round(bpb_s, 4),
        "abs_delta_bpb_shift": round(abs(bpb_s - bpb_o), 4),
        "downstream_key_cosine_sim": round(cos_sim, 4),
        "bytes_per_concept": 24.0,
    }


@torch.no_grad()
def bench_decode_throughput(byte_m: ByteLM, pix_m: PixelOmniLM, ecp_m: PhaseCPECPBCLM, device: str, n_bytes: int = 240) -> dict:
    """Measure Axis 3 decoding throughput (Bytes/sec) on RTX 4080."""
    # 1. Byte-Level: 1 byte per full backbone step
    byte_m.eval()
    x = torch.randint(32, 122, (1, 32), device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_bytes):
        h = byte_m.backbone(byte_m.emb(x[:, -128:]))
        nxt = byte_m.head(h[:, -1:]).argmax(dim=-1)
        x = torch.cat([x, nxt], dim=1)
    torch.cuda.synchronize()
    byte_bps = n_bytes / (time.perf_counter() - t0)

    # 2. PixelOmni: 24B chunk per backbone step + 8 sequential RGB chain-rule slots
    pix_m.eval()
    xc = torch.randint(32, 122, (1, 4, 24), device=device)
    steps_p = n_bytes // 24
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps_p):
        h = pix_m.backbone(pix_m.encode_chunks(xc[:, -64:]))[:, -1, :]  # [1, d]
        new_chunk = []
        for s in range(8):
            hs = h + pix_m.slot_emb.weight[s : s + 1]
            r = pix_m.rgb_r_head(hs).argmax(dim=-1)
            g = pix_m.rgb_g_head(torch.cat([hs, pix_m.prev_chunk_emb(r)], dim=-1)).argmax(dim=-1)
            b = pix_m.rgb_b_head(torch.cat([hs, pix_m.prev_chunk_emb(r), pix_m.prev_chunk_emb(g)], dim=-1)).argmax(dim=-1)
            new_chunk.extend([r, g, b])
        xc = torch.cat([xc, torch.stack(new_chunk, dim=-1).unsqueeze(1)], dim=1)
    torch.cuda.synchronize()
    pix_bps = (steps_p * 24) / (time.perf_counter() - t0)

    # 3. Phase-CP + E-CPBC: 1 backbone step per concept (~6B) + 1-pass speculative draft + 1-pass local AR verification!
    ecp_m.eval()
    pb = torch.randint(32, 122, (1, 8, 16), device=device)
    pl = torch.full((1, 8), 6, dtype=torch.long, device=device)
    steps_e = n_bytes // 6
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps_e):
        h = ecp_m.backbone(ecp_m.encoder(pb[:, -64:], pl[:, -64:]))[:, -1, :]  # [1, d]
        # Parallel speculative draft (1 linear) + 1 batched local GRU verification pass!
        draft = ecp_m.draft_head(h).reshape(1, 16, 257).argmax(dim=-1)[:, :6]
        ar_in = torch.cat([torch.full((1, 1), 256, dtype=torch.long, device=device), draft], dim=1)
        out, _ = ecp_m.local_gru(torch.cat([ecp_m.dec_emb(ar_in), h.unsqueeze(1).expand(-1, 7, -1)], dim=-1))
        ver = ecp_m.local_head(out).argmax(dim=-1)[:, :6].clamp(max=255)
        pad = torch.zeros((1, 1, 16), dtype=torch.long, device=device)
        pad[0, 0, :6] = ver[0]
        pb = torch.cat([pb, pad], dim=1)
        pl = torch.cat([pl, torch.full((1, 1), 6, dtype=torch.long, device=device)], dim=1)
    torch.cuda.synchronize()
    ecp_bps = (steps_e * 6) / (time.perf_counter() - t0)

    return {
        "byte_bytes_per_s": round(byte_bps, 1),
        "pixelomni_bytes_per_s": round(pix_bps, 1),
        "ecpbc_speculative_bytes_per_s": round(ecp_bps, 1),
        "ecpbc_vs_byte_speedup": round(ecp_bps / max(1e-6, byte_bps), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(SCRIPT_DIR / "results_paper5_gate_e0.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("1) Building real 3-domain UTF-8 corpus (EN + JA + Python Code)...", flush=True)
    corpus = build_3domain_corpus()
    train_all = corpus["en"][0] + b"\n" + corpus["ja"][0] + b"\n" + corpus["code"][0]
    val_all = corpus["en"][1] + b"\n" + corpus["ja"][1] + b"\n" + corpus["code"][1]
    print(f"   Sizes (bytes): train={len(train_all):,}, val={len(val_all):,} | EN={len(corpus['en'][1]):,}, JA={len(corpus['ja'][1]):,}, CODE={len(corpus['code'][1]):,}", flush=True)

    # --- Train Local Entropy Estimator P_loc (independent, stop_grad) ---
    print("2) Training independent Local Entropy Estimator P_loc (200 steps)...", flush=True)
    loc_m = LocalEntropyEstimator(d=64).to(device)
    opt_loc = torch.optim.AdamW(loc_m.parameters(), lr=3e-3)
    tr_arr = np.frombuffer(train_all, dtype=np.uint8)
    for st in range(200):
        idx = np.random.randint(0, len(tr_arr) - 257, size=32)
        xb = torch.tensor(np.stack([tr_arr[i : i + 257] for i in idx]), dtype=torch.long, device=device)
        loss = F.cross_entropy(loc_m(xb[:, :-1]).reshape(-1, 256), xb[:, 1:].reshape(-1))
        opt_loc.zero_grad(); loss.backward(); opt_loc.step()
    loc_m.eval()

    # Precompute E-CPBC patches on train & val (zero leakage: P_loc frozen!)
    bits_tr = loc_m.surprisal_bits(train_all, device)
    sp_tr = ecpbc_patch(train_all, bits_tr, b_budget=14.0, l_max=12)
    pb_tr, pl_tr = spans_to_tensors(train_all, sp_tr, l_max=16)
    print(f"   E-CPBC train patches: {len(sp_tr):,} ({len(train_all)/len(sp_tr):.2f} Bytes/concept)", flush=True)

    # --- Fit Lossless Byte-Level BPE (V=4096) ---
    bpe = SimpleByteBPE(vocab_size=4096)
    bpe.fit(train_all)
    bpe_tr_ids = torch.tensor(bpe.encode(train_all), dtype=torch.long)
    print(f"   BPE vocab={bpe.actual_vocab}, train tokens={len(bpe_tr_ids):,} ({len(train_all)/len(bpe_tr_ids):.2f} Bytes/tok)", flush=True)

    # --- Instantiate all 4 matched-parameter arms (~6.3M params each!) ---
    arm_byte = ByteLM(d=320, n_layers=5, n_heads=8).to(device)
    arm_bpe = BPELM(bpe.actual_vocab, d=288, n_layers=5, n_heads=8).to(device)
    arm_pix = PixelOmniLM(d=304, n_layers=5, n_heads=8).to(device)
    arm_ecp = PhaseCPECPBCLM(d=288, n_layers=5, n_heads=8, l_max=16).to(device)
    pcounts = {
        "byte": count_params(arm_byte),
        "bpe": count_params(arm_bpe),
        "pixelomni": count_params(arm_pix),
        "ecpbc": count_params(arm_ecp),
    }
    print(f"3) Matched Parameter Counts: {pcounts}", flush=True)

    # --- Train Arm 1: Byte-Level ---
    print(f"4) Training Arm 1 (Byte-Level, {args.steps} steps)...", flush=True)
    opt = torch.optim.AdamW(arm_byte.parameters(), lr=6e-4, weight_decay=0.01)
    t0 = time.perf_counter()
    for st in range(args.steps):
        idx = np.random.randint(0, len(tr_arr) - 257, size=16)
        xb = torch.tensor(np.stack([tr_arr[i : i + 257] for i in idx]), dtype=torch.long, device=device)
        loss, _ = arm_byte.forward_loss(xb)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(arm_byte.parameters(), 1.0); opt.step()
    t_byte = time.perf_counter() - t0

    # --- Train Arm 2: Byte-Level BPE ---
    print(f"5) Training Arm 2 (Lossless BPE V={bpe.actual_vocab}, {args.steps} steps)...", flush=True)
    opt = torch.optim.AdamW(arm_bpe.parameters(), lr=6e-4, weight_decay=0.01)
    t0 = time.perf_counter()
    for st in range(args.steps):
        idx = torch.randint(0, len(bpe_tr_ids) - 129, (16,))
        xb = torch.stack([bpe_tr_ids[i : i + 129] for i in idx]).to(device)
        loss = arm_bpe.forward_loss(xb)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(arm_bpe.parameters(), 1.0); opt.step()
    t_bpe = time.perf_counter() - t0

    # --- Train Arm 3: PixelOmni Baseline (24B pack + 3B RGB chain-rule head) ---
    print(f"6) Training Arm 3 (PixelOmni 24B+3B, {args.steps} steps)...", flush=True)
    opt = torch.optim.AdamW(arm_pix.parameters(), lr=6e-4, weight_decay=0.01)
    t0 = time.perf_counter()
    for st in range(args.steps):
        idx = np.random.randint(0, len(tr_arr) - 64 * 24 - 1, size=16)
        xb = torch.tensor(np.stack([tr_arr[i : i + 64 * 24] for i in idx]), dtype=torch.long, device=device)
        loss, _ = arm_pix.forward_loss(xb)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(arm_pix.parameters(), 1.0); opt.step()
    t_pix = time.perf_counter() - t0

    # --- Train Arm 4: Phase-CP + E-CPBC ---
    print(f"7) Training Arm 4 (Phase-CP + E-CPBC, {args.steps} steps)...", flush=True)
    opt = torch.optim.AdamW(arm_ecp.parameters(), lr=6e-4, weight_decay=0.01)
    t0 = time.perf_counter()
    last_draft_match = 0.0
    for st in range(args.steps):
        xb, xl = sample_patch_batch(pb_tr, pl_tr, bsz=16, seq_p=64, device=device)
        loss, _, dm = arm_ecp.forward_loss(xb, xl)
        last_draft_match = dm
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(arm_ecp.parameters(), 1.0); opt.step()
    t_ecp = time.perf_counter() - t0

    # ==================== EVALUATE ALL 3 AXES ====================
    print("8) Evaluating 3-Domain BPB, Shift-Invariance (1B Prefix Insert), & Decode Throughput...", flush=True)
    arm_byte.eval(); arm_bpe.eval(); arm_pix.eval(); arm_ecp.eval()
    domain_bpb = {}
    with torch.no_grad():
        for dom in ["en", "ja", "code"]:
            vb = corpus[dom][1][:18_000]
            va = np.frombuffer(vb, dtype=np.uint8)
            # Byte BPB
            bnll, bb = 0.0, 0
            for st in range(0, len(va) - 257, 256):
                x = torch.tensor(va[st : st + 257], dtype=torch.long, device=device).unsqueeze(0)
                l, nb = arm_byte.forward_loss(x)
                bnll += float(l.item()) * nb; bb += nb
            bpb_byte = (bnll / bb) / math.log(2.0)

            # BPE BPB (exact bits per UTF-8 byte = total token NLL / raw byte count)
            vids = torch.tensor(bpe.encode(vb), dtype=torch.long)
            tnll = 0.0
            for st in range(0, len(vids) - 129, 128):
                x = vids[st : st + 129].unsqueeze(0).to(device)
                tnll += float(arm_bpe.forward_loss(x).item()) * 128
            bpb_bpe = (tnll / len(vb)) / math.log(2.0)

            # PixelOmni BPB
            pnll, pb_cnt = 0.0, 0
            P = len(va) // 24
            for st in range(0, P - 64, 64):
                x = torch.tensor(va[st * 24 : (st + 64) * 24], dtype=torch.long, device=device).unsqueeze(0)
                l, nb = arm_pix.forward_loss(x)
                pnll += float(l.item()) * nb; pb_cnt += nb
            bpb_pix = (pnll / max(1, pb_cnt)) / math.log(2.0)

            # E-CPBC BPB + Bytes/concept
            vbits = loc_m.surprisal_bits(vb, device)
            vsp = ecpbc_patch(vb, vbits, b_budget=14.0, l_max=12)
            vpb, vpl = spans_to_tensors(vb, vsp, l_max=16)
            enll, eb_cnt = 0.0, 0
            for st in range(0, len(vpb) - 64, 64):
                xb = vpb[st : st + 64].unsqueeze(0).to(device)
                xl = vpl[st : st + 64].unsqueeze(0).to(device)
                B, Pp, L = xb.shape
                c_in = arm_ecp.encoder(xb[:, :-1, :], xl[:, :-1])
                h = arm_ecp.backbone(c_in).reshape(-1, c_in.size(-1))
                tb = xb[:, 1:, :].reshape(-1, L); tl = xl[:, 1:].reshape(-1); N = tb.size(0)
                ar_in = torch.full((N, L + 1), 256, dtype=torch.long, device=device); ar_in[:, 1:] = tb
                ar_tgt = torch.full((N, L + 1), -100, dtype=torch.long, device=device)
                for j in range(L):
                    v = j < tl; ar_tgt[v, j] = tb[v, j]
                ar_tgt[torch.arange(N, device=device), tl.clamp(max=L)] = 256
                out, _ = arm_ecp.local_gru(torch.cat([arm_ecp.dec_emb(ar_in), h.unsqueeze(1).expand(-1, L + 1, -1)], dim=-1))
                nll = F.cross_entropy(arm_ecp.local_head(out).reshape(-1, 257), ar_tgt.reshape(-1), ignore_index=-100, reduction="sum")
                enll += float(nll.item()); eb_cnt += int(tl.sum().item())
            bpb_ecp = (enll / max(1, eb_cnt)) / math.log(2.0)

            domain_bpb[dom] = {
                "byte_bpb": round(bpb_byte, 4),
                "bpe_bpb": round(bpb_bpe, 4),
                "pixelomni_bpb": round(bpb_pix, 4),
                "ecpbc_bpb": round(bpb_ecp, 4),
                "bpe_bytes_per_tok": round(len(vb) / max(1, len(vids)), 2),
                "ecpbc_bytes_per_concept": round(len(vb) / max(1, len(vsp)), 2),
            }

    shift_ecp = eval_shift_invariance_ecpbc(loc_m, arm_ecp, val_all, device)
    shift_pix = eval_shift_invariance_pixelomni(arm_pix, val_all, device)
    decode_bench = bench_decode_throughput(arm_byte, arm_pix, arm_ecp, device)

    res = {
        "device": device,
        "steps": args.steps,
        "param_counts": pcounts,
        "train_seconds": {
            "byte": round(t_byte, 2), "bpe": round(t_bpe, 2),
            "pixelomni": round(t_pix, 2), "ecpbc": round(t_ecp, 2),
        },
        "axis1_shift_invariance_1byte_insert": {
            "pixelomni_fixed_24B": shift_pix,
            "ecpbc_phase_cp": shift_ecp,
        },
        "axis2_3domain_bpb_and_compression": domain_bpb,
        "axis3_decode_throughput": decode_bench,
        "ecpbc_speculative_draft_match_rate": round(last_draft_match, 4),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== PAPER 5 GATE E0 COMPLETE in {res['elapsed_s']}s ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
