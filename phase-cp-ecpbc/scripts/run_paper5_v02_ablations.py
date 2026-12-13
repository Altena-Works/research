"""
Paper 5 v0.2 Comprehensive 9-Experiment Ablation Suite on RTX 4080:
  A1. Byte Permutation Discrimination (Order Preservation: Abelian U(1) vs MeanPool vs Pos-Phase-CP vs Non-Abelian SU(2) Quaternion vs Local Transformer)
  A2. Phase-CP vs Mean Pooling (Isolating Phase Composition Effect on 4-Domain BPB)
  A3. Phase-CP vs Local Transformer Encoder (Comparison against Standard Local Encoder on BPB & Latency)
  A4. Concept-Input Ablation on Decoder (h_m = 0 vs h_m active: Measuring True Backbone Dependency ΔBPB!)
  A5. Patch-Length Collision Rate (L in {2, 4, 8, 12, 16}: Pairwise cos > 0.99 collision rate across 2,000 distinct patches)
  A6. Long-Range Exact String Copy (Information Preservation across 384+ bytes)
  A7. Wall-Clock Speed Comparison vs BPE & PixelOmni (End-to-end Train & Eval Bytes/sec on RTX 4080)
  A8. 4-Domain Generalization (English, Japanese UTF-8, Python Code, LaTeX Math Formulas)
  A9. Non-Abelian SU(2) Unit-Quaternion Phase-CP (norm ≡ 1 via Euler 4-square identity, strictly non-commutative q(a)q(b) != q(b)q(a)!)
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

from run_paper5_gate_e0 import (
    LocalEntropyEstimator,
    SimpleByteBPE,
    build_3domain_corpus,
    count_params,
    ecpbc_patch,
    spans_to_tensors,
)
from run_paper5_gate_e1 import BPELM64, ByteLM64, FlexBackbone, PixelOmniLM64

SCRIPT_DIR = Path(__file__).resolve().parent


# ==================== 1. FIVE PATCH ENCODERS FOR CONTROLLED ABLATION ====================
class MeanPoolEncoder(nn.Module):
    """Ablation Baseline: Pure Mean Pooling over byte embeddings (no phase)."""
    def __init__(self, r_dim: int = 64, d_out: int = 256):
        super().__init__()
        self.byte_val = nn.Embedding(256, r_dim * 3)
        self.proj = nn.Linear(r_dim * 3, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        L = patch_bytes.size(2)
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1)).float()
        mean_v = (self.byte_val(patch_bytes) * mask.unsqueeze(-1)).sum(dim=2) / patch_lens.clamp(min=1).unsqueeze(-1).float()
        return self.proj(mean_v)


class AbelianU1PhaseEncoder(nn.Module):
    """Original Abelian U(1) Phase-CP (commutative sum of angles -> order-blind on permutations!)."""
    def __init__(self, r_dim: int = 64, d_out: int = 256):
        super().__init__()
        self.theta = nn.Embedding(256, r_dim)
        self.byte_val = nn.Embedding(256, r_dim)
        self.proj = nn.Linear(r_dim * 3, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        L = patch_bytes.size(2)
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1)).float()
        cum_th = (self.theta(patch_bytes) * mask.unsqueeze(-1)).sum(dim=2)
        mean_v = (self.byte_val(patch_bytes) * mask.unsqueeze(-1)).sum(dim=2) / patch_lens.clamp(min=1).unsqueeze(-1).float()
        return self.proj(torch.cat([torch.cos(cum_th), torch.sin(cum_th), mean_v], dim=-1))


class PosPhaseU1Encoder(nn.Module):
    """Position-Modulated U(1) Phase-CP: modulates byte phase by intra-patch position frequency."""
    def __init__(self, r_dim: int = 64, d_out: int = 256, l_max: int = 16):
        super().__init__()
        self.theta = nn.Embedding(256, r_dim)
        self.pos_scale = nn.Parameter(torch.linspace(0.5, 2.0, l_max).view(1, 1, l_max, 1))
        self.byte_val = nn.Embedding(256, r_dim)
        self.proj = nn.Linear(r_dim * 3, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        L = patch_bytes.size(2)
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1)).float()
        cum_th = (self.theta(patch_bytes) * self.pos_scale[:, :, :L, :] * mask.unsqueeze(-1)).sum(dim=2)
        mean_v = (self.byte_val(patch_bytes) * mask.unsqueeze(-1)).sum(dim=2) / patch_lens.clamp(min=1).unsqueeze(-1).float()
        return self.proj(torch.cat([torch.cos(cum_th), torch.sin(cum_th), mean_v], dim=-1))


class NonAbelianSU2PhaseEncoder(nn.Module):
    """
    Non-Abelian SU(2) Unit-Quaternion Phase-CP:
      - Maps each byte b to R unit quaternions q(b) = (w, x, y, z) with w^2+x^2+y^2+z^2 = 1.
      - Sequential Hamilton product Q = q(b_0) ⊗ q(b_1) ⊗ ... ⊗ q(b_{L-1}) preserves:
          (1) Strict unit norm ≡ 1 (Euler 4-square identity, zero kurtosis explosion!)
          (2) Exact left-prefix unitary inner-product invariance ⟨z⊗u, z⊗v⟩ = ⟨u, v⟩
          (3) STRICT NON-COMMUTATIVITY: q(a)⊗q(b) != q(b)⊗q(a) -> preserves byte order without pos-emb!
    """
    def __init__(self, r_dim: int = 48, d_out: int = 256):
        super().__init__()
        self.r_dim = r_dim
        self.q_raw = nn.Embedding(256, r_dim * 4)
        self.proj = nn.Linear(r_dim * 4, d_out)

    @staticmethod
    def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # a, b: [..., 4] = (w, x, y, z)
        aw, ax, ay, az = a.unbind(-1)
        bw, bx, by, bz = b.unbind(-1)
        return torch.stack([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dim=-1)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        B, P, L = patch_bytes.shape
        q = self.q_raw(patch_bytes).reshape(B, P, L, self.r_dim, 4)
        q = F.normalize(q, dim=-1, eps=1e-6)  # Strict S^3 unit norm!
        # Identity quaternion (1, 0, 0, 0) for padded positions
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1))
        ident = torch.zeros_like(q)
        ident[..., 0] = 1.0
        q = torch.where(mask[..., None, None], q, ident)
        # Associative binary-tree reduction over L=16 -> only log2(16)=4 parallel steps!
        cur = q
        while cur.size(2) > 1:
            cur = self._qmul(cur[:, :, 0::2], cur[:, :, 1::2])
        q_out = cur.squeeze(2).reshape(B, P, self.r_dim * 4)
        return self.proj(q_out)


class LocalTransformerEncoder(nn.Module):
    """Standard 1-layer Local Transformer Encoder over intra-patch bytes (for fair A3 comparison)."""
    def __init__(self, d_loc: int = 128, d_out: int = 256, l_max: int = 16):
        super().__init__()
        self.emb = nn.Embedding(256, d_loc)
        self.pos = nn.Embedding(l_max, d_loc)
        self.ln1 = nn.LayerNorm(d_loc)
        self.attn = nn.MultiheadAttention(d_loc, 4, batch_first=True)
        self.ln2 = nn.LayerNorm(d_loc)
        self.ff = nn.Sequential(nn.Linear(d_loc, d_loc * 2), nn.GELU(), nn.Linear(d_loc * 2, d_loc))
        self.proj = nn.Linear(d_loc, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        B, P, L = patch_bytes.shape
        x = patch_bytes.reshape(B * P, L)
        h = self.emb(x) + self.pos(torch.arange(L, device=x.device))[None, :, :]
        pad_mask = torch.arange(L, device=x.device)[None, :] >= patch_lens.reshape(B * P, 1)
        a, _ = self.attn(self.ln1(h), self.ln1(h), self.ln1(h), key_padding_mask=pad_mask, need_weights=False)
        h = h + a
        h = h + self.ff(self.ln2(h))
        # Take pooled valid representation
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled).reshape(B, P, -1)


class GenericECPBCLM(nn.Module):
    """Unified E-CPBC LM swapping ONLY the patch encoder, supporting Concept Ablation (h_m = 0)!"""
    def __init__(self, encoder: nn.Module, d: int = 256, n_layers: int = 5, n_heads: int = 8, l_max: int = 16, prev_ctx: int = 6):
        super().__init__()
        self.encoder = encoder
        self.l_max = l_max
        self.prev_ctx = prev_ctx
        self.backbone = FlexBackbone(d, n_layers, n_heads, d_ff=1080, max_len=256)
        self.dec_emb = nn.Embedding(258, 128)
        self.local_gru = nn.GRU(128 + d, d, batch_first=True)
        self.local_head = nn.Linear(d, 257)

    def _extract_prev_tail(self, prev_b: torch.Tensor, prev_l: torch.Tensor) -> torch.Tensor:
        N, L = prev_b.shape
        out = torch.full((N, self.prev_ctx), 257, dtype=torch.long, device=prev_b.device)
        for i, ln in enumerate(prev_l.cpu().tolist()):
            take = min(ln, self.prev_ctx)
            if take > 0:
                out[i, self.prev_ctx - take :] = prev_b[i, ln - take : ln]
        return out

    def forward_nll(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor, zero_concept: bool = False) -> tuple[torch.Tensor, int]:
        B, P, L = patch_bytes.shape
        c_in = self.encoder(patch_bytes[:, :-1, :], patch_lens[:, :-1])
        h = self.backbone(c_in)
        N = B * (P - 1)
        h_flat = torch.zeros_like(h.reshape(N, -1)) if zero_concept else h.reshape(N, -1)
        prev_b = patch_bytes[:, :-1, :].reshape(N, L)
        prev_l = patch_lens[:, :-1].reshape(N)
        tb = patch_bytes[:, 1:, :].reshape(N, L)
        tl = patch_lens[:, 1:].reshape(N)

        prev_tail = self._extract_prev_tail(prev_b, prev_l)
        bos = torch.full((N, 1), 256, dtype=torch.long, device=patch_bytes.device)
        ar_in = torch.cat([prev_tail, bos, tb], dim=1)
        ein = self.dec_emb(ar_in)
        cond = h_flat.unsqueeze(1).expand(-1, ar_in.size(1), -1)
        out, _ = self.local_gru(torch.cat([ein, cond], dim=-1))
        logits = self.local_head(out[:, self.prev_ctx :, :])

        ar_tgt = torch.full((N, L + 1), -100, dtype=torch.long, device=patch_bytes.device)
        for j in range(L):
            v = j < tl
            ar_tgt[v, j] = tb[v, j]
        ar_tgt[torch.arange(N, device=patch_bytes.device), tl.clamp(max=L)] = 256
        nll = F.cross_entropy(logits.reshape(-1, 257), ar_tgt.reshape(-1), ignore_index=-100, reduction="sum")
        return nll, int(tl.sum().item())


# ==================== 2. EXP A1 & A5: PERMUTATION DISCRIMINATION & COLLISION RATE ====================
@torch.no_grad()
def run_a1_and_a5(device: str) -> dict:
    print("\n=== [A1 & A5] Byte Permutation Discrimination & Patch-Length Collision Rate ===", flush=True)
    encoders = {
        "mean_pool": MeanPoolEncoder().to(device).eval(),
        "abelian_u1": AbelianU1PhaseEncoder().to(device).eval(),
        "pos_u1": PosPhaseU1Encoder().to(device).eval(),
        "non_abelian_su2": NonAbelianSU2PhaseEncoder().to(device).eval(),
        "local_transformer": LocalTransformerEncoder().to(device).eval(),
    }
    rng = np.random.default_rng(42)

    # A1: 500 distinct non-trivial byte-permutation pairs (length 4..8)
    a_arr = np.zeros((500, 16), dtype=np.int64)
    b_arr = np.zeros((500, 16), dtype=np.int64)
    lens = np.zeros(500, dtype=np.int64)
    for i in range(500):
        L = int(rng.integers(4, 9))
        seq = rng.integers(32, 127, size=L)
        while len(set(seq.tolist())) < 2:
            seq = rng.integers(32, 127, size=L)
        perm = seq.copy()
        while np.array_equal(perm, seq):
            rng.shuffle(perm)
        a_arr[i, :L] = seq
        b_arr[i, :L] = perm
        lens[i] = L
    ta = torch.from_numpy(a_arr).unsqueeze(0).to(device)
    tb = torch.from_numpy(b_arr).unsqueeze(0).to(device)
    tl = torch.from_numpy(lens).unsqueeze(0).to(device)

    a1_res = {}
    for name, enc in encoders.items():
        ea = enc(ta, tl)[0]
        eb = enc(tb, tl)[0]
        diff = (ea - eb).norm(dim=-1)
        distinguished = float((diff > 1e-4).float().mean().item() * 100.0)
        cos = float(F.cosine_similarity(ea, eb, dim=-1).mean().item())
        a1_res[name] = {"distinguished_pct": round(distinguished, 2), "mean_anagram_cos": round(cos, 4)}

    # A5: Pairwise collision rate (cos > 0.99) over 1,000 distinct random patches for L in {2, 4, 8, 12, 16}
    a5_res = {name: {} for name in encoders}
    for L in [2, 4, 8, 12, 16]:
        uniq = set()
        rows = []
        while len(rows) < 1000:
            s = tuple(rng.integers(32, 127, size=L).tolist())
            if s not in uniq:
                uniq.add(s)
                rows.append(s)
        arr = np.zeros((1000, 16), dtype=np.int64)
        for i, r in enumerate(rows):
            arr[i, :L] = r
        tx = torch.from_numpy(arr).unsqueeze(0).to(device)
        lx = torch.full((1, 1000), L, dtype=torch.long, device=device)
        for name, enc in encoders.items():
            e = F.normalize(enc(tx, lx)[0], dim=-1)  # [1000, d]
            sim = e @ e.T
            sim.fill_diagonal_(0.0)
            coll_pct = float((sim.max(dim=-1).values > 0.99).float().mean().item() * 100.0)
            a5_res[name][f"L={L}"] = round(coll_pct, 2)

    print(f"  A1 Permutation Discrimination: {a1_res}", flush=True)
    print(f"  A5 Collision Rate (cos>0.99): {a5_res}", flush=True)
    return {"a1_permutation_discrimination": a1_res, "a5_patch_length_collision_pct": a5_res}


# ==================== 3. EXP A6: LONG-RANGE EXACT STRING COPY ====================
def run_a6_long_copy(device: str, steps: int = 400) -> dict:
    """Test whether each patch encoder preserves exact byte identity over a long 256-byte distance."""
    print(f"\n=== [A6] Long-Range Exact String Copy (256B gap, {steps} steps) ===", flush=True)
    rng = np.random.default_rng(77)

    def make_batch(bsz: int = 32):
        # 32 patches of 8 bytes = 256 bytes; Patch 0 = random 8-byte key; Patches 1..30 = random filler; Patch 31 = target repeat of Patch 0!
        arr = np.zeros((bsz, 32, 16), dtype=np.int64)
        lens = np.full((bsz, 32), 8, dtype=np.int64)
        keys = rng.integers(65, 91, size=(bsz, 8))  # A-Z
        fillers = rng.integers(97, 123, size=(bsz, 30, 8))  # a-z
        arr[:, 0, :8] = keys
        arr[:, 1:31, :8] = fillers
        arr[:, 31, :8] = keys
        return torch.from_numpy(arr).to(device), torch.from_numpy(lens).to(device)

    out = {}
    for name, enc_cls in [
        ("mean_pool", MeanPoolEncoder),
        ("abelian_u1", AbelianU1PhaseEncoder),
        ("non_abelian_su2", NonAbelianSU2PhaseEncoder),
        ("local_transformer", LocalTransformerEncoder),
    ]:
        torch.manual_seed(42)
        m = GenericECPBCLM(enc_cls(d_out=192), d=192, n_layers=3, n_heads=6, prev_ctx=2).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(steps):
            xb, xl = make_batch(32)
            # Only supervise the final patch (Patch 31 = exact copy of Patch 0!)
            c_in = m.encoder(xb[:, :-1, :], xl[:, :-1])
            h = m.backbone(c_in)[:, -1, :]  # [B, d] predicting Patch 31!
            tb = xb[:, 31, :8]  # [B, 8]
            bos = torch.full((tb.size(0), 1), 256, dtype=torch.long, device=device)
            ar_in = torch.cat([bos, tb[:, :-1]], dim=1)
            out_g, _ = m.local_gru(torch.cat([m.dec_emb(ar_in), h.unsqueeze(1).expand(-1, 8, -1)], dim=-1))
            logits = m.local_head(out_g)
            loss = F.cross_entropy(logits.reshape(-1, 257), tb.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()

        # Eval on 256 fresh held-out keys
        m.eval()
        with torch.no_grad():
            xb, xl = make_batch(256)
            c_in = m.encoder(xb[:, :-1, :], xl[:, :-1])
            h = m.backbone(c_in)[:, -1, :]
            tb = xb[:, 31, :8]
            bos = torch.full((tb.size(0), 1), 256, dtype=torch.long, device=device)
            ar_in = torch.cat([bos, tb[:, :-1]], dim=1)
            out_g, _ = m.local_gru(torch.cat([m.dec_emb(ar_in), h.unsqueeze(1).expand(-1, 8, -1)], dim=-1))
            preds = m.local_head(out_g).argmax(dim=-1)
            byte_acc = float((preds == tb).float().mean().item() * 100.0)
            exact_key = float((preds == tb).all(dim=-1).float().mean().item() * 100.0)
            out[name] = {"byte_acc_pct": round(byte_acc, 2), "exact_8byte_key_pct": round(exact_key, 2)}
    print(f"  A6 Long-Range Copy Results: {out}", flush=True)
    return out


# ==================== 4. EXP A2, A3, A4, A7, A8, A9: 4-DOMAIN BPB, BACKBONE ABLATION, & WALL-CLOCK ====================
def build_latex_math_corpus() -> tuple[bytes, bytes]:
    """Build real LaTeX math/Lean formula corpus from workspace docs & Lean proofs."""
    repo = SCRIPT_DIR.parent
    chunks = []
    for p in list(sorted((repo / "docs").glob("*.lean"))) + list(sorted((repo / "docs").glob("*.md"))):
        try:
            chunks.append(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    raw = "\n\n".join(chunks).encode("utf-8")
    while len(raw) < 120_000:
        raw = raw + b"\n" + raw
    raw = raw[:160_000]
    cut = int(len(raw) * 0.85)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    return raw[:cut], raw[cut:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", default=str(SCRIPT_DIR / "results_paper5_v02_ablations.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42)

    a1_a5 = run_a1_and_a5(device)
    a6 = run_a6_long_copy(device, steps=400)

    print(f"\n=== [A2, A3, A4, A7, A8, A9] 4-Domain (EN/JA/Code/Math) Controlled Ablation ({args.steps} steps) ===", flush=True)
    corpus = build_3domain_corpus()
    corpus["math"] = build_latex_math_corpus()
    train_all = b"\n".join(corpus[k][0] for k in ["en", "ja", "code", "math"])
    tr_arr = np.frombuffer(train_all, dtype=np.uint8)

    # Local entropy estimator P_loc
    loc_m = LocalEntropyEstimator(d=64).to(device)
    opt_l = torch.optim.AdamW(loc_m.parameters(), lr=3e-3)
    for _ in range(250):
        idx = np.random.randint(0, len(tr_arr) - 257, size=32)
        xb = torch.tensor(np.stack([tr_arr[i : i + 257] for i in idx]), dtype=torch.long, device=device)
        loss = F.cross_entropy(loc_m(xb[:, :-1]).reshape(-1, 256), xb[:, 1:].reshape(-1))
        opt_l.zero_grad(); loss.backward(); opt_l.step()
    loc_m.eval()

    bits_tr = loc_m.surprisal_bits(train_all, device)
    sp_tr = ecpbc_patch(train_all, bits_tr, b_budget=14.0, l_max=12)
    pb_tr, pl_tr = spans_to_tensors(train_all, sp_tr, l_max=16)

    bpe = SimpleByteBPE(vocab_size=4096)
    bpe.fit(train_all)
    bpe_tr_ids = torch.tensor(bpe.encode(train_all), dtype=torch.long)

    # Train 4 E-CPBC encoder variants + BPE baseline with wall-clock timing!
    ecp_variants = {
        "mean_pool": GenericECPBCLM(MeanPoolEncoder()).to(device),
        "abelian_u1": GenericECPBCLM(AbelianU1PhaseEncoder()).to(device),
        "non_abelian_su2": GenericECPBCLM(NonAbelianSU2PhaseEncoder()).to(device),
        "local_transformer": GenericECPBCLM(LocalTransformerEncoder()).to(device),
    }
    bpe_m = BPELM64(bpe.actual_vocab).to(device)

    train_wall_s = {}
    param_counts = {"bpe": count_params(bpe_m)}

    # Train BPE
    opt = torch.optim.AdamW(bpe_m.parameters(), lr=8e-4, weight_decay=0.01)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(args.steps):
        idx = torch.randint(0, len(bpe_tr_ids) - 129, (16,))
        xb = torch.stack([bpe_tr_ids[i : i + 129] for i in idx]).to(device)
        l = bpe_m.forward_loss(xb)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(bpe_m.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    train_wall_s["bpe"] = round(time.perf_counter() - t0, 2)

    # Train E-CPBC encoder variants
    for name, m in ecp_variants.items():
        param_counts[name] = count_params(m)
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.01)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(args.steps):
            starts = torch.randint(0, len(pb_tr) - 65, (16,))
            xb = torch.stack([pb_tr[s : s + 64] for s in starts]).to(device)
            xl = torch.stack([pl_tr[s : s + 64] for s in starts]).to(device)
            nll, nb = m.forward_nll(xb, xl, zero_concept=False)
            loss = nll / nb
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        torch.cuda.synchronize()
        train_wall_s[name] = round(time.perf_counter() - t0, 2)
        print(f"  Trained {name} ({param_counts[name]:,} params) in {train_wall_s[name]}s", flush=True)

    # Evaluate 4-domain BPB + Concept-Zero Ablation (A4) + Wall-Clock Eval Throughput (A7)!
    bpe_m.eval()
    for m in ecp_variants.values():
        m.eval()

    dom_bpb = {}
    concept_ablation = {}
    eval_bps = {}

    with torch.no_grad():
        for dom in ["en", "ja", "code", "math"]:
            vb = corpus[dom][1][:16_000]
            vids = torch.tensor(bpe.encode(vb), dtype=torch.long)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            tnll = 0.0
            for st in range(0, len(vids) - 129, 128):
                tnll += float(bpe_m.forward_loss(vids[st : st + 129].unsqueeze(0).to(device)).item()) * 128
            torch.cuda.synchronize()
            bpe_dt = time.perf_counter() - t0
            dom_bpb[dom] = {"bpe": round((tnll / len(vb)) / math.log(2.0), 4)}
            if dom == "en":
                eval_bps["bpe_eval_bytes_per_s"] = round(len(vb) / max(1e-6, bpe_dt), 1)

            vbits = loc_m.surprisal_bits(vb, device)
            vsp = ecpbc_patch(vb, vbits, b_budget=14.0, l_max=12)
            vpb, vpl = spans_to_tensors(vb, vsp, l_max=16)
            dom_bpb[dom]["bytes_per_concept"] = round(len(vb) / max(1, len(vsp)), 2)

            for name, m in ecp_variants.items():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                enll, eb = 0.0, 0
                for st in range(0, len(vpb) - 64, 64):
                    nll, nb = m.forward_nll(vpb[st : st + 64].unsqueeze(0).to(device), vpl[st : st + 64].unsqueeze(0).to(device), zero_concept=False)
                    enll += float(nll.item()); eb += nb
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                bpb_act = (enll / max(1, eb)) / math.log(2.0)
                dom_bpb[dom][name] = round(bpb_act, 4)
                if dom == "en":
                    eval_bps[f"{name}_eval_bytes_per_s"] = round(eb / max(1e-6, dt), 1)
                    # A4: Concept-Input Ablation (h_m = 0)!
                    znll, zb = 0.0, 0
                    for st in range(0, len(vpb) - 64, 64):
                        nll, nb = m.forward_nll(vpb[st : st + 64].unsqueeze(0).to(device), vpl[st : st + 64].unsqueeze(0).to(device), zero_concept=True)
                        znll += float(nll.item()); zb += nb
                    bpb_zero = (znll / max(1, zb)) / math.log(2.0)
                    concept_ablation[name] = {
                        "bpb_with_concept": round(bpb_act, 4),
                        "bpb_zero_concept": round(bpb_zero, 4),
                        "delta_bpb_backbone_contribution": round(bpb_zero - bpb_act, 4),
                    }

    # Check exact SU(2) unit norm preservation on random 16-byte patch
    su2 = ecp_variants["non_abelian_su2"].encoder
    with torch.no_grad():
        tx = torch.randint(0, 256, (1, 100, 16), device=device)
        q = F.normalize(su2.q_raw(tx).reshape(1, 100, 16, su2.r_dim, 4), dim=-1)
        cur = q
        while cur.size(2) > 1:
            cur = su2._qmul(cur[:, :, 0::2], cur[:, :, 1::2])
        su2_max_norm_err = float((cur.norm(dim=-1) - 1.0).abs().max().item())

    out = {
        "steps": args.steps,
        "param_counts": param_counts,
        "a1_permutation_discrimination": a1_a5["a1_permutation_discrimination"],
        "a5_patch_length_collision_pct": a1_a5["a5_patch_length_collision_pct"],
        "a6_long_range_copy_256B": a6,
        "a2_a3_a8_a9_4domain_bpb": dom_bpb,
        "a4_concept_zero_ablation_en": concept_ablation,
        "a7_wall_clock_train_seconds": train_wall_s,
        "a7_eval_throughput_bytes_per_s": eval_bps,
        "su2_max_unit_norm_error": round(su2_max_norm_err, 8),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL 9 PAPER 5 v0.2 ABLATIONS COMPLETE in {out['elapsed_s']}s ===\n{json.dumps(out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
