"""
Paper 5 v0.2 Decisive 5-Minute Test: Hybrid Non-Abelian SU(2) + MeanPool Encoder
  Linear([MeanPool(e), SU(2)_prod(q)])
Tests whether orthogonal concatenation of smooth bag-of-bytes MeanPool + non-commutative SU(2) quaternion product
simultaneously achieves:
  - A1 Byte Permutation Discrimination = 100.0%
  - A5 Patch-Length Collision Rate (L=2..16) = 0.0%
  - A2/A3/A8 4-Domain BPB matching or beating Local Transformer & MeanPool!
  - A4 Concept-Zero Ablation ΔBPB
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

from run_paper5_gate_e0 import (
    LocalEntropyEstimator,
    build_3domain_corpus,
    count_params,
    ecpbc_patch,
    spans_to_tensors,
)
from run_paper5_v02_ablations import (
    GenericECPBCLM,
    NonAbelianSU2PhaseEncoder,
    build_latex_math_corpus,
)

SCRIPT_DIR = Path(__file__).resolve().parent


class HybridSU2MeanEncoder(nn.Module):
    """Orthogonal concatenation of smooth MeanPool + non-commutative SU(2) unit-quaternion product."""
    def __init__(self, r_dim: int = 32, d_out: int = 256):
        super().__init__()
        self.r_dim = r_dim
        self.q_raw = nn.Embedding(256, r_dim * 4)  # 128 dims (unit quaternions, norm ≡ 1)
        self.byte_val = nn.Embedding(256, 128)     # 128 dims (smooth bag-of-bytes)
        self.proj = nn.Linear(r_dim * 4 + 128, d_out)

    def forward(self, patch_bytes: torch.Tensor, patch_lens: torch.Tensor) -> torch.Tensor:
        B, P, L = patch_bytes.shape
        mask = (torch.arange(L, device=patch_bytes.device)[None, None, :] < patch_lens.unsqueeze(-1))
        # 1. Non-Abelian SU(2) unit-quaternion product (norm ≡ 1, strictly non-commutative!)
        q = F.normalize(self.q_raw(patch_bytes).reshape(B, P, L, self.r_dim, 4), dim=-1, eps=1e-6)
        ident = torch.zeros_like(q); ident[..., 0] = 1.0
        cur = torch.where(mask[..., None, None], q, ident)
        while cur.size(2) > 1:
            cur = NonAbelianSU2PhaseEncoder._qmul(cur[:, :, 0::2], cur[:, :, 1::2])
        q_feat = cur.squeeze(2).reshape(B, P, self.r_dim * 4)
        # 2. Smooth MeanPool residual
        m_feat = (self.byte_val(patch_bytes) * mask.float().unsqueeze(-1)).sum(dim=2) / patch_lens.clamp(min=1).unsqueeze(-1).float()
        return self.proj(torch.cat([q_feat, m_feat], dim=-1))


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42)

    # 1. A1 Permutation Discrimination & A5 Collision Rate
    enc = HybridSU2MeanEncoder().to(device).eval()
    rng = np.random.default_rng(42)
    a_arr, b_arr, lens = np.zeros((500, 16), np.int64), np.zeros((500, 16), np.int64), np.zeros(500, np.int64)
    for i in range(500):
        L = int(rng.integers(4, 9))
        seq = rng.integers(32, 127, size=L)
        while len(set(seq.tolist())) < 2:
            seq = rng.integers(32, 127, size=L)
        perm = seq.copy()
        while np.array_equal(perm, seq):
            rng.shuffle(perm)
        a_arr[i, :L], b_arr[i, :L], lens[i] = seq, perm, L
    with torch.no_grad():
        ea = enc(torch.from_numpy(a_arr).unsqueeze(0).to(device), torch.from_numpy(lens).unsqueeze(0).to(device))[0]
        eb = enc(torch.from_numpy(b_arr).unsqueeze(0).to(device), torch.from_numpy(lens).unsqueeze(0).to(device))[0]
        a1_dist = round(float(((ea - eb).norm(dim=-1) > 1e-4).float().mean().item() * 100.0), 2)
        a1_cos = round(float(F.cosine_similarity(ea, eb, dim=-1).mean().item()), 4)

        a5_coll = {}
        for L in [2, 4, 8, 12, 16]:
            uniq, rows = set(), []
            while len(rows) < 1000:
                s = tuple(rng.integers(32, 127, size=L).tolist())
                if s not in uniq:
                    uniq.add(s); rows.append(s)
            arr = np.zeros((1000, 16), np.int64)
            for i, r in enumerate(rows): arr[i, :L] = r
            e = F.normalize(enc(torch.from_numpy(arr).unsqueeze(0).to(device), torch.full((1, 1000), L, dtype=torch.long, device=device))[0], dim=-1)
            sim = e @ e.T; sim.fill_diagonal_(0.0)
            a5_coll[f"L={L}"] = round(float((sim.max(dim=-1).values > 0.99).float().mean().item() * 100.0), 2)

    # 2. 4-Domain Training (identical 1,200 steps & corpus to run_paper5_v02_ablations.py!)
    corpus = build_3domain_corpus()
    corpus["math"] = build_latex_math_corpus()
    train_all = b"\n".join(corpus[k][0] for k in ["en", "ja", "code", "math"])
    tr_arr = np.frombuffer(train_all, dtype=np.uint8)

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

    torch.manual_seed(42)
    m = GenericECPBCLM(HybridSU2MeanEncoder()).to(device)
    pcount = count_params(m)
    opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.01)
    torch.cuda.synchronize(); t_tr = time.perf_counter()
    for _ in range(1200):
        starts = torch.randint(0, len(pb_tr) - 65, (16,))
        xb = torch.stack([pb_tr[s : s + 64] for s in starts]).to(device)
        xl = torch.stack([pl_tr[s : s + 64] for s in starts]).to(device)
        nll, nb = m.forward_nll(xb, xl, zero_concept=False)
        loss = nll / nb
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t_tr, 2)

    m.eval()
    dom_bpb = {}
    concept_ab = {}
    with torch.no_grad():
        for dom in ["en", "ja", "code", "math"]:
            vb = corpus[dom][1][:16_000]
            vbits = loc_m.surprisal_bits(vb, device)
            vsp = ecpbc_patch(vb, vbits, b_budget=14.0, l_max=12)
            vpb, vpl = spans_to_tensors(vb, vsp, l_max=16)
            enll, eb = 0.0, 0
            for st in range(0, len(vpb) - 64, 64):
                nll, nb = m.forward_nll(vpb[st : st + 64].unsqueeze(0).to(device), vpl[st : st + 64].unsqueeze(0).to(device), zero_concept=False)
                enll += float(nll.item()); eb += nb
            bpb_act = (enll / max(1, eb)) / math.log(2.0)
            dom_bpb[dom] = round(bpb_act, 4)
            if dom == "en":
                znll, zb = 0.0, 0
                for st in range(0, len(vpb) - 64, 64):
                    nll, nb = m.forward_nll(vpb[st : st + 64].unsqueeze(0).to(device), vpl[st : st + 64].unsqueeze(0).to(device), zero_concept=True)
                    znll += float(nll.item()); zb += nb
                bpb_z = (znll / max(1, zb)) / math.log(2.0)
                concept_ab = {"bpb_with_concept": round(bpb_act, 4), "bpb_zero_concept": round(bpb_z, 4), "delta_bpb": round(bpb_z - bpb_act, 4)}

    res = {
        "param_count": pcount,
        "train_seconds_1200steps": train_s,
        "a1_permutation": {"distinguished_pct": a1_dist, "mean_anagram_cos": a1_cos},
        "a5_collision_pct": a5_coll,
        "a8_4domain_bpb": dom_bpb,
        "a4_concept_zero_en": concept_ab,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_p = SCRIPT_DIR / "results_paper5_hybrid_su2.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"=== HYBRID SU(2)+MEAN DONE in {res['elapsed_s']}s ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
