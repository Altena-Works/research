"""
Phase-CP + E-CPBC v0.5 Comprehensive CPU Benchmark:
  Addresses ALL Review Critiques A, C, D, and Section 5:
  1. Strict document-level disjoint calibration vs evaluation split (EN / JA UTF-8 / Python)
  2. Optimal angle formula theta*(L) = arccos(L^(-1/(2*(L-1)))) verification at L={5,16,48}
     + Fixed Multi-Angle Channel Bank comparison (preserving insertion prefix invariance)
  3. Explicit boundary-method separation (8 arms):
     Fixed-5B, Fixed-8B, Fixed-12B, Fixed-16B, Fixed-24B, CDC, UTF8-Heuristic,
     and Learned-Causal-ECPBC (causal byte bigram/trigram self-information trained strictly
     on disjoint calibration documents, with UTF-8 continuation guard)
  4. Large-scale 2,000-candidate multilingual retrieval (with hard near-duplicate distractors),
     reporting ALL 4 edit types (head_ins, mid_ins, mid_sub, pure mid_swap with b[i]!=b[i+1]),
     UTF-8-valid vs raw-byte edits, separate insertion vs equal-length boundary resync,
     and document-level paired bootstrap 95% CIs
  5. True bit-packed INT4 (uint8 nibbles = exact 16 B/key buffer) evaluated on real 2,000-candidate
     retrieval + exact total memory footprint (raw text + packed keys + scales + index IDs)
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
OUT_PATH = BASE_DIR / "results" / "results_v05_retrieval_and_int4.json"


# =============================================================================
# 1. Quaternion Algebra & True Bit-Packed INT4 (uint8 nibbles, exact 16 B/key)
# =============================================================================
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def make_quat_table(rng: np.random.Generator, n_ch: int, thetas: list[float]) -> np.ndarray:
    """Return [256, n_ch, 4] float32 unit quaternions with per-channel angle thetas[c]."""
    axes = rng.standard_normal((256, n_ch, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-12
    th = np.array(thetas, dtype=np.float64)[None, :, None]  # [1, C, 1]
    w = np.broadcast_to(np.cos(th), (256, n_ch, 1))
    v = np.sin(th) * axes
    q = np.concatenate([w, v], axis=-1).astype(np.float32)
    return q


def encode_span_quat(span: bytes, tbl: np.ndarray) -> np.ndarray:
    """Compose ordered quaternion product for span -> [n_ch, 4] float32."""
    n_ch = tbl.shape[1]
    acc = np.zeros((n_ch, 4), dtype=np.float32)
    acc[:, 0] = 1.0
    for idx, b in enumerate(span):
        acc = qmul(acc, tbl[b])
        if (idx & 3) == 3:
            acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
    acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
    return acc


def pack_int4_keys(keys_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    True bit-packing: [N, 8, 4] float32 in [-1, 1] -> [N, 16] uint8 (2 signed 4-bit nibbles/byte)
    plus global or per-key scale (since unit-norm coords lie in [-1, 1], fixed scale=1/7 uses 0 extra bytes/key!).
    """
    flat = keys_f32.reshape(keys_f32.shape[0], -1)  # [N, 32]
    # Signed INT4 range [-7, +7] mapped to unsigned nibble [0, 14] via +7
    q_int = np.clip(np.round(flat * 7.0), -7, 7).astype(np.int16) + 7  # [N, 32] in [0..14]
    hi = q_int[:, 0::2].astype(np.uint8)
    lo = q_int[:, 1::2].astype(np.uint8)
    packed = ((hi << 4) | lo).astype(np.uint8)  # [N, 16] exact 16 B/key!
    scale = np.array([1.0 / 7.0], dtype=np.float32)
    return packed, scale


def unpack_int4_keys(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Unpack [N, 16] uint8 nibbles -> [N, 32] float32 unit-normalized vectors."""
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 7
    lo = (packed & 0x0F).astype(np.int16) - 7
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = hi * float(scale[0])
    out[:, 1::2] = lo * float(scale[0])
    # Renormalize each 4D quaternion channel
    v = out.reshape(packed.shape[0], -1, 4)
    v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v.reshape(packed.shape[0], -1)


def pack_int8_keys(keys_f32: np.ndarray) -> np.ndarray:
    flat = keys_f32.reshape(keys_f32.shape[0], -1)
    return np.clip(np.round(flat * 127.0), -127, 127).astype(np.int8)


def unpack_int8_keys(packed: np.ndarray) -> np.ndarray:
    v = (packed.astype(np.float32) / 127.0).reshape(packed.shape[0], -1, 4)
    v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v.reshape(packed.shape[0], -1)


# =============================================================================
# 2. Disjoint Document Loading (Calibration Docs != Evaluation Docs)
# =============================================================================
def collect_disjoint_corpora() -> tuple[dict[str, list[bytes]], dict[str, list[bytes]]]:
    """
    Strictly split by source FILE (document-level disjointness):
      - Calibration docs: negative-space, rper, hierarchical-session-memory, closed-loop-rsi
      - Evaluation docs:  fourd, local-intervention-4d, prompt0-reversible-control, phase-cp-ecpbc
    """
    cal_topics = ["negative-space", "rper", "hierarchical-session-memory", "closed-loop-rsi"]
    eval_topics = ["fourd", "local-intervention-4d", "prompt0-reversible-control", "phase-cp-ecpbc"]

    def load_for(topics: list[str]) -> dict[str, list[bytes]]:
        docs: dict[str, list[bytes]] = {"en": [], "ja": [], "py": []}
        for t in topics:
            tdir = REPO_ROOT / t
            if not tdir.exists():
                continue
            for p in sorted((tdir / "preprint").glob("*.md")):
                raw = p.read_bytes()
                if len(raw) < 500:
                    continue
                name_l = p.name.lower()
                if "_ja." in name_l:
                    docs["ja"].append(raw)
                elif "_en." in name_l:
                    docs["en"].append(raw)
            for p in sorted((tdir / "scripts").glob("*.py")):
                raw = p.read_bytes()
                if len(raw) >= 500:
                    docs["py"].append(raw)
        return docs

    return load_for(cal_topics), load_for(eval_topics)


# =============================================================================
# 3. Genuine Causal Byte Self-Information Model (Trained ONLY on Calibration Docs)
# =============================================================================
class CausalByteEntropyModel:
    """
    Causal smoothed trigram/bigram byte model trained strictly on calibration documents.
    Outputs causal self-information h_t = -log2 P(b_t | b_{t-2}, b_{t-1}).
    """

    def __init__(self, cal_docs: list[bytes]) -> None:
        self.uni = np.ones(256, dtype=np.float64) * 0.5
        self.bi: dict[int, np.ndarray] = {}
        self.tri: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.tri_tot: dict[tuple[int, int], int] = defaultdict(int)
        for doc in cal_docs:
            n = len(doc)
            if n < 3:
                continue
            arr = np.frombuffer(doc, dtype=np.uint8)
            np.add.at(self.uni, arr, 1.0)
            for i in range(1, n):
                b0 = int(arr[i - 1])
                b1 = int(arr[i])
                if b0 not in self.bi:
                    self.bi[b0] = np.zeros(256, dtype=np.float64)
                self.bi[b0][b1] += 1.0
                if i >= 2:
                    key = (int(arr[i - 2]), b0)
                    self.tri[key][b1] += 1
                    self.tri_tot[key] += 1
        self.uni_p = self.uni / self.uni.sum()
        self.bi_p: dict[int, np.ndarray] = {}
        for b0, cnt in self.bi.items():
            tot = cnt.sum()
            self.bi_p[b0] = (cnt + 4.0 * self.uni_p) / (tot + 4.0)

    def self_info(self, data: bytes) -> np.ndarray:
        n = len(data)
        h = np.empty(n, dtype=np.float32)
        for i in range(n):
            b = data[i]
            if i == 0:
                p = float(self.uni_p[b])
            elif i == 1:
                bp = self.bi_p.get(data[0], self.uni_p)
                p = float(bp[b])
            else:
                b0, b1 = data[i - 2], data[i - 1]
                bp = self.bi_p.get(b1, self.uni_p)
                p_bi = float(bp[b])
                tot = self.tri_tot.get((b0, b1), 0)
                if tot > 0:
                    c = self.tri[(b0, b1)].get(b, 0)
                    p = (c + 2.0 * p_bi) / (tot + 2.0)
                else:
                    p = p_bi
            h[i] = -math.log2(max(p, 1e-9))
        return h


# =============================================================================
# 4. Eight Explicit Boundary Partitioners
# =============================================================================
def is_utf8_cont(b: int) -> bool:
    return (b & 0xC0) == 0x80


def boundaries_fixed(data: bytes, k: int) -> list[int]:
    n = len(data)
    b = [0]
    pos = k
    while pos < n:
        b.append(pos)
        pos += k
    if b[-1] != n:
        b.append(n)
    return b


def boundaries_cdc(data: bytes, min_len: int = 4, max_len: int = 12, mask: int = 0x07) -> list[int]:
    n = len(data)
    b = [0]
    start = 0
    h = 0
    for i in range(n):
        h = ((h << 1) ^ (data[i] * 2654435761)) & 0xFFFFFFFF
        cur = i - start + 1
        if cur >= max_len or (cur >= min_len and (h & mask) == 0):
            if i + 1 < n:
                b.append(i + 1)
                start = i + 1
                h = 0
    if b[-1] != n:
        b.append(n)
    return b


def boundaries_utf8_heuristic(data: bytes, min_len: int = 4, max_len: int = 12) -> list[int]:
    """Explicitly renamed from v0.4: UTF-8-guarded delimiter + 3-byte hash heuristic."""
    n = len(data)
    b = [0]
    start = 0
    delims = {0x20, 0x0A, 0x09, 0x2C, 0x2E, 0x28, 0x29, 0x3A, 0x3B, 0x2F}
    for i in range(n):
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n:
            break
        if is_utf8_cont(data[nxt]):
            continue
        h3 = 0
        if i >= 2:
            h3 = (data[i - 2] * 31 + data[i - 1] * 17 + data[i]) & 0x07
        if cur >= max_len or (cur >= min_len and (data[i] in delims or h3 == 0)):
            b.append(nxt)
            start = nxt
    if b[-1] != n:
        b.append(n)
    return b


def boundaries_causal_ecpbc(
    data: bytes, ent_model: CausalByteEntropyModel, budget_bits: float = 20.0, min_len: int = 3, max_len: int = 16
) -> list[int]:
    """Genuine causal self-information E-CPBC with UTF-8 continuation guard."""
    n = len(data)
    h = ent_model.self_info(data)
    b = [0]
    start = 0
    acc = 0.0
    for i in range(n):
        acc += float(h[i])
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n:
            break
        if is_utf8_cont(data[nxt]):
            continue
        if cur >= max_len or (cur >= min_len and acc >= budget_bits):
            b.append(nxt)
            start = nxt
            acc = 0.0
    if b[-1] != n:
        b.append(n)
    return b


# =============================================================================
# 5. Stage 1: Optimal Angle theta*(L) & Multi-Angle Bank Verification
# =============================================================================
def run_angle_calibration(rng: np.random.Generator) -> dict:
    """Verify theta*(L) = arccos(L^(-1/(2*(L-1)))) at L={5, 16, 48} + Multi-Angle Bank."""
    out = {}
    for L in [5, 16, 48]:
        th_star = math.acos(L ** (-1.0 / (2.0 * (L - 1.0))))
        grid = sorted(set([round(th_star, 4), 0.285, 0.425, 0.500, 0.613]))
        n_pairs = 2500
        seqs = rng.integers(0, 256, size=(n_pairs, L), dtype=np.uint8)
        seqs_sub = seqs.copy()
        pos = L // 2
        seqs_sub[:, pos] = (seqs_sub[:, pos].astype(np.int32) + rng.integers(1, 255, size=n_pairs)) % 256
        seqs_neg = np.roll(seqs, 1, axis=0)

        res_L = {"analytic_theta_star_rad": round(th_star, 5), "sweep": {}}
        for th in grid:
            tbl = make_quat_table(np.random.default_rng(100 + L), 8, [th] * 8)
            k0 = np.stack([encode_span_quat(bytes(s), tbl).reshape(-1) for s in seqs])
            ks = np.stack([encode_span_quat(bytes(s), tbl).reshape(-1) for s in seqs_sub])
            kn = np.stack([encode_span_quat(bytes(s), tbl).reshape(-1) for s in seqs_neg])
            k0 /= np.linalg.norm(k0, axis=-1, keepdims=True) + 1e-12
            ks /= np.linalg.norm(ks, axis=-1, keepdims=True) + 1e-12
            kn /= np.linalg.norm(kn, axis=-1, keepdims=True) + 1e-12
            sub_c = (k0 * ks).sum(axis=-1)
            neg_c = (k0 * kn).sum(axis=-1)
            thr = float(np.quantile(neg_c, 0.99))
            tpr = float((sub_c > thr).mean() * 100.0)
            res_L["sweep"][f"{th:.4f}"] = {
                "sub_cos": round(float(sub_c.mean()), 5),
                "neg_cos": round(float(neg_c.mean()), 5),
                "margin": round(float(sub_c.mean() - neg_c.mean()), 5),
                "tpr_at_1pct_fpr": round(tpr, 2),
            }

        # Fixed Multi-Angle Bank: 8 channels across [0.285, 0.35, 0.425, 0.425, 0.50, 0.50, 0.55, 0.613]
        bank_thetas = [0.285, 0.35, 0.425, 0.425, 0.50, 0.50, 0.55, 0.613]
        tbl_b = make_quat_table(np.random.default_rng(100 + L), 8, bank_thetas)
        k0 = np.stack([encode_span_quat(bytes(s), tbl_b).reshape(-1) for s in seqs])
        ks = np.stack([encode_span_quat(bytes(s), tbl_b).reshape(-1) for s in seqs_sub])
        kn = np.stack([encode_span_quat(bytes(s), tbl_b).reshape(-1) for s in seqs_neg])
        k0 /= np.linalg.norm(k0, axis=-1, keepdims=True) + 1e-12
        ks /= np.linalg.norm(ks, axis=-1, keepdims=True) + 1e-12
        kn /= np.linalg.norm(kn, axis=-1, keepdims=True) + 1e-12
        sub_c = (k0 * ks).sum(axis=-1)
        neg_c = (k0 * kn).sum(axis=-1)
        thr = float(np.quantile(neg_c, 0.99))
        res_L["multi_angle_bank"] = {
            "thetas": bank_thetas,
            "sub_cos": round(float(sub_c.mean()), 5),
            "neg_cos": round(float(neg_c.mean()), 5),
            "margin": round(float(sub_c.mean() - neg_c.mean()), 5),
            "tpr_at_1pct_fpr": round(float((sub_c > thr).mean() * 100.0), 2),
        }
        out[f"L={L}"] = res_L
    return out


# =============================================================================
# 6. Stage 2: 2,000-Candidate Multilingual Retrieval + True Bit-Packed INT4
# =============================================================================
def extract_utf8_clean_passages(docs: list[bytes], target_n: int, min_b: int = 48, max_b: int = 60) -> list[tuple[int, bytes]]:
    """
    Extract UTF-8-valid passages across ALL documents using a balanced per-doc quota
    (stride 28B within each doc to preserve hard near-duplicate distractors), topping up
    any remainder from longer documents so all evaluation documents contribute!
    """
    if not docs:
        return []
    per_doc_pools: list[list[bytes]] = []
    seen: set[bytes] = set()
    for raw in docs:
        pool: list[bytes] = []
        n = len(raw)
        pos = 0
        while pos + min_b < n:
            while pos < n and is_utf8_cont(raw[pos]):
                pos += 1
            end = min(pos + min_b, n)
            while end < n and is_utf8_cont(raw[end]):
                end += 1
            if min_b <= end - pos <= max_b:
                chunk = raw[pos:end]
                if chunk not in seen:
                    seen.add(chunk)
                    pool.append(chunk)
            pos += 28
        per_doc_pools.append(pool)

    out: list[tuple[int, bytes]] = []
    per_doc_cap = max(1, math.ceil(target_n / len(docs)))
    used_counts = [0] * len(docs)
    # Pass 1: balanced quota across every document
    for doc_id, pool in enumerate(per_doc_pools):
        take = min(per_doc_cap, len(pool), target_n - len(out))
        for j in range(take):
            out.append((doc_id, pool[j]))
        used_counts[doc_id] = take
        if len(out) >= target_n:
            break
    # Pass 2: round-robin remainder from longer documents if short docs hit EOF
    while len(out) < target_n:
        progressed = False
        for doc_id, pool in enumerate(per_doc_pools):
            if used_counts[doc_id] < len(pool) and len(out) < target_n:
                out.append((doc_id, pool[used_counts[doc_id]]))
                used_counts[doc_id] += 1
                progressed = True
        if not progressed:
            break
    return out


def apply_edit(span: bytes, edit_type: str, rng: np.random.Generator, utf8_valid: bool = True) -> tuple[bytes, int, int]:
    """
    Apply edit to span. Returns (edited_bytes, edit_pos, delta_len).
    - Pure swap strictly enforces b[i] != b[i+1] (Critique C).
    - UTF-8-valid edits insert/substitute ASCII byte at a UTF-8 char boundary (or swap distinct ASCII/char).
    """
    arr = bytearray(span)
    n = len(arr)
    if edit_type == "head_ins":
        ins_b = int(rng.integers(33, 126))
        arr.insert(0, ins_b)
        return bytes(arr), 0, 1
    elif edit_type == "mid_ins":
        pos = n // 2
        if utf8_valid:
            while pos < n and is_utf8_cont(arr[pos]):
                pos += 1
            if pos >= n:
                pos = 0
        ins_b = int(rng.integers(33, 126))
        arr.insert(pos, ins_b)
        return bytes(arr), pos, 1
    elif edit_type == "mid_sub":
        # Find valid single-byte ASCII position near middle if utf8_valid
        candidates = [i for i in range(n // 4, 3 * n // 4) if (not utf8_valid or arr[i] < 0x80)]
        pos = candidates[int(rng.integers(0, len(candidates)))] if candidates else n // 2
        old = arr[pos]
        new_b = 33 + ((old - 33 + int(rng.integers(1, 90))) % 93)
        if new_b == old:
            new_b = 33 if old != 33 else 34
        arr[pos] = new_b
        return bytes(arr), pos, 0
    elif edit_type == "mid_swap":
        # Pure adjacent swap: strictly enforce distinct bytes (and ASCII if utf8_valid)
        candidates = [
            i
            for i in range(n // 4, 3 * n // 4 - 1)
            if arr[i] != arr[i + 1] and (not utf8_valid or (arr[i] < 0x80 and arr[i + 1] < 0x80))
        ]
        if not candidates:
            # Fallback to any distinct adjacent bytes
            candidates = [i for i in range(n - 1) if arr[i] != arr[i + 1]]
        pos = candidates[int(rng.integers(0, len(candidates)))] if candidates else n // 2
        arr[pos], arr[pos + 1] = arr[pos + 1], arr[pos]
        return bytes(arr), pos, 0
    raise ValueError(edit_type)


def compute_resync_counts(orig_b: list[int], edit_b: list[int], edit_pos: int, delta_len: int) -> tuple[int, int]:
    """Return (hit, elig) counts for original intervals starting >= edit_pos + 12 after coordinate shift."""
    edit_set = {(edit_b[i], edit_b[i + 1]) for i in range(len(edit_b) - 1)}
    elig = 0
    hit = 0
    for i in range(len(orig_b) - 1):
        s, e = orig_b[i], orig_b[i + 1]
        if s >= edit_pos + 12:
            elig += 1
            if (s + delta_len, e + delta_len) in edit_set:
                hit += 1
    return hit, elig


def encode_passage_from_boundaries(data: bytes, bnds: list[int], tbl: np.ndarray) -> np.ndarray:
    """Mean of patch quaternion keys (normalized) -> [n_ch, 4] float32."""
    acc = np.zeros((tbl.shape[1], 4), dtype=np.float32)
    for i in range(len(bnds) - 1):
        acc += encode_span_quat(data[bnds[i] : bnds[i + 1]], tbl)
    acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
    return acc


def cluster_bootstrap_ci(diffs: np.ndarray, doc_ids: np.ndarray, n_boot: int = 5000, seed: int = 7) -> tuple[float, float, int]:
    """True document-cluster paired bootstrap 95% CI using ratio estimator sum(sums)/sum(counts)."""
    uniq_docs = np.unique(doc_ids)
    c_sums = np.array([diffs[doc_ids == d].sum() for d in uniq_docs], dtype=np.float64)
    c_cnts = np.array([(doc_ids == d).sum() for d in uniq_docs], dtype=np.float64)
    n_c = len(uniq_docs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    means = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    return round(float(np.quantile(means, 0.025)), 3), round(float(np.quantile(means, 0.975)), 3), int(n_c)


def main() -> None:
    t0 = time.perf_counter()
    cal_docs, eval_docs = collect_disjoint_corpora()
    all_cal = cal_docs["en"] + cal_docs["ja"] + cal_docs["py"]
    ent_model = CausalByteEntropyModel(all_cal)

    # 1. Angle calibration & Multi-Angle Bank
    angle_res = run_angle_calibration(np.random.default_rng(202605))

    # 2. Build 2,000-candidate multilingual evaluation index (670 EN, 665 JA, 665 Py) from DISJOINT eval docs
    p_en = extract_utf8_clean_passages(eval_docs["en"], 670)
    p_ja = extract_utf8_clean_passages(eval_docs["ja"], 665)
    p_py = extract_utf8_clean_passages(eval_docs["py"], 665)
    # Assign global doc IDs for document-level bootstrap
    passages: list[tuple[str, int, bytes]] = []
    for dom, plist, off in [("en", p_en, 0), ("ja", p_ja, 1000), ("py", p_py, 2000)]:
        for did, b in plist:
            passages.append((dom, off + did, b))
    N_INDEX = len(passages)
    raw_total_bytes = sum(len(p[2]) for p in passages)

    # Select 300 query passages stratified across EN/JA/Py (100 each) for fast, high-precision 2,000-candidate search
    rng_q = np.random.default_rng(42)
    q_indices = []
    for dom in ["en", "ja", "py"]:
        dom_idx = [i for i, p in enumerate(passages) if p[0] == dom]
        chosen = rng_q.choice(dom_idx, size=min(100, len(dom_idx)), replace=False)
        q_indices.extend(chosen.tolist())

    # Key tables:
    #   - small_0425: theta = 0.425 rad (calibrated optimal for L=16)
    #   - small_0500: theta = 0.500 rad (v0.4 default)
    #   - multi_bank: fixed multi-angle bank [0.285..0.613]
    tbl_0425 = make_quat_table(np.random.default_rng(501), 8, [0.425] * 8)
    tbl_0500 = make_quat_table(np.random.default_rng(502), 8, [0.500] * 8)
    tbl_bank = make_quat_table(np.random.default_rng(503), 8, [0.285, 0.35, 0.425, 0.425, 0.50, 0.50, 0.55, 0.613])

    boundary_fns = {
        "fixed_5b": lambda d: boundaries_fixed(d, 5),
        "fixed_8b": lambda d: boundaries_fixed(d, 8),
        "fixed_12b": lambda d: boundaries_fixed(d, 12),
        "fixed_16b": lambda d: boundaries_fixed(d, 16),
        "fixed_24b": lambda d: boundaries_fixed(d, 24),
        "cdc": lambda d: boundaries_cdc(d, 4, 12, 0x07),
        "utf8_heuristic": lambda d: boundaries_utf8_heuristic(d, 4, 12),
        "learned_causal_ecpbc": lambda d: boundaries_causal_ecpbc(d, ent_model, 18.0, 3, 16),
    }

    edits = ["head_ins", "mid_ins", "mid_sub", "mid_swap"]
    # Pre-generate edited queries (UTF-8-valid) so all arms are compared on IDENTICAL paired queries!
    paired_queries: list[tuple[int, str, int, str, bytes, int, int]] = []
    rng_ed = np.random.default_rng(2026)
    for qi in q_indices:
        dom, doc_id, orig_b = passages[qi]
        for et in edits:
            ed_b, ep, dl = apply_edit(orig_b, et, rng_ed, utf8_valid=True)
            paired_queries.append((qi, dom, doc_id, et, ed_b, ep, dl))

    # Pre-generate 256B continuous windows (100 EN, 100 JA, 100 Py) for unbiased downstream boundary resync
    # so even Fixed-24B has >= 8 eligible downstream intervals after edit_pos + 12!
    resync_windows: list[bytes] = []
    for dom in ["en", "ja", "py"]:
        for _, w in extract_utf8_clean_passages(eval_docs[dom], 100, min_b=256, max_b=272):
            resync_windows.append(w)
    resync_queries: list[tuple[bytes, str, bytes, int, int]] = []
    rng_rs = np.random.default_rng(2027)
    for w in resync_windows:
        for et in edits:
            ed_w, ep, dl = apply_edit(w, et, rng_rs, utf8_valid=True)
            resync_queries.append((w, et, ed_w, ep, dl))

    stage_b_results = {}
    per_arm_hits: dict[str, np.ndarray] = {}

    for bname, bfn in boundary_fns.items():
        # Compute boundaries on all N_INDEX passages
        all_bnds = [bfn(p[2]) for p in passages]
        total_patches = sum(len(b) - 1 for b in all_bnds)
        mean_k = raw_total_bytes / max(total_patches, 1)

        # Compute true storage accounting for bit-packed INT4 (16 B/key + 4B uint32 passage ID per patch)
        packed_key_bytes = total_patches * 16
        index_id_bytes = total_patches * 4
        scale_bytes = 4  # single global float32 scale = 1/7
        key_only_ratio = packed_key_bytes / raw_total_bytes
        total_with_raw_ratio = (raw_total_bytes + packed_key_bytes + index_id_bytes + scale_bytes) / raw_total_bytes

        # Micro-averaged boundary resync on 256B continuous windows (NEVER maps elig==0 to 1.0!)
        ins_hit, ins_elig = 0, 0
        eq_hit, eq_elig = 0, 0
        for orig_w, et, ed_w, ep, dl in resync_queries:
            ob = bfn(orig_w)
            rb = bfn(ed_w)
            h_cnt, e_cnt = compute_resync_counts(ob, rb, ep, dl)
            if et in ("head_ins", "mid_ins"):
                ins_hit += h_cnt
                ins_elig += e_cnt
            else:
                eq_hit += h_cnt
                eq_elig += e_cnt
        ins_pct = round(100.0 * ins_hit / max(ins_elig, 1), 2)
        eq_pct = round(100.0 * eq_hit / max(eq_elig, 1), 2)
        if bname.startswith("fixed_"):
            assert ins_pct == 0.0, f"Fixed boundary {bname} must have exact 0.0% insertion resync, got {ins_pct}%"

        arm_out = {
            "mean_patch_bytes": round(mean_k, 2),
            "total_patches_in_index": total_patches,
            "resync_insert_pct": ins_pct,
            "resync_eqlen_pct": eq_pct,
            "resync_window_bytes": 256,
            "resync_insert_elig_intervals": ins_elig,
            "storage_int4_16B_key_only_vs_raw_x": round(key_only_ratio, 2),
            "storage_total_incl_raw_and_ids_vs_raw_x": round(total_with_raw_ratio, 2),
            "keys": {},
        }

        # Evaluate 3 key configs: small_0425_fp32, small_0425_packed_int4, multi_bank_packed_int4
        key_configs = [
            ("small_0425_fp32", tbl_0425, "fp32"),
            ("small_0425_packed_int4", tbl_0425, "int4"),
            ("multi_bank_packed_int4", tbl_bank, "int4"),
        ]
        if bname in ("fixed_5b", "fixed_24b", "learned_causal_ecpbc"):
            key_configs.append(("small_0500_packed_int4", tbl_0500, "int4"))

        for kname, tbl, qmode in key_configs:
            # Encode EVERY individual patch key across all N_INDEX passages -> [total_patches, 8, 4]
            patch_keys_list = []
            passage_slices = []
            cursor = 0
            for i in range(N_INDEX):
                data_i = passages[i][2]
                bi = all_bnds[i]
                n_p = len(bi) - 1
                for j in range(n_p):
                    patch_keys_list.append(encode_span_quat(data_i[bi[j] : bi[j + 1]], tbl))
                passage_slices.append((cursor, cursor + n_p))
                cursor += n_p
            all_patch_f32 = np.stack(patch_keys_list, axis=0)  # [total_patches, 8, 4]
            assert all_patch_f32.shape[0] == total_patches

            if qmode == "int4":
                # True patch-level bit-packing: EXACT [total_patches, 16] uint8 physical buffer!
                packed_patches, sc = pack_int4_keys(all_patch_f32)
                assert packed_patches.shape == (total_patches, 16) and packed_patches.dtype == np.uint8
                assert packed_patches.nbytes == packed_key_bytes
                unpacked_patches = unpack_int4_keys(packed_patches, sc).reshape(total_patches, 8, 4)
            else:
                unpacked_patches = all_patch_f32

            # Aggregate unpacked patch keys per passage (identical physical buffer as storage accounting!)
            idx_mat = np.empty((N_INDEX, 32), dtype=np.float32)
            for i, (s_idx, e_idx) in enumerate(passage_slices):
                acc = unpacked_patches[s_idx:e_idx].sum(axis=0)
                acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
                idx_mat[i] = acc.reshape(-1)
            idx_mat /= np.linalg.norm(idx_mat, axis=-1, keepdims=True) + 1e-12

            hits_all = np.zeros(len(paired_queries), dtype=np.float64)
            by_edit: dict[str, list[float]] = {e: [] for e in edits}
            by_dom: dict[str, list[float]] = {"en": [], "ja": [], "py": []}

            for q_pos, (qi, dom, _, et, ed_b, _, _) in enumerate(paired_queries):
                qb = bfn(ed_b)
                qk = encode_passage_from_boundaries(ed_b, qb, tbl).reshape(-1)
                qk /= np.linalg.norm(qk) + 1e-12
                scores = idx_mat @ qk
                pred = int(np.argmax(scores))
                ok = 1.0 if pred == qi else 0.0
                hits_all[q_pos] = ok
                by_edit[et].append(ok)
                by_dom[dom].append(ok)

            per_arm_hits[f"{bname}::{kname}"] = hits_all
            arm_out["keys"][kname] = {
                "mean_top1_pct": round(float(hits_all.mean() * 100.0), 2),
                "head_ins_pct": round(float(np.mean(by_edit["head_ins"]) * 100.0), 2),
                "mid_ins_pct": round(float(np.mean(by_edit["mid_ins"]) * 100.0), 2),
                "mid_sub_pct": round(float(np.mean(by_edit["mid_sub"]) * 100.0), 2),
                "mid_swap_pct": round(float(np.mean(by_edit["mid_swap"]) * 100.0), 2),
                "en_pct": round(float(np.mean(by_dom["en"]) * 100.0), 2),
                "ja_pct": round(float(np.mean(by_dom["ja"]) * 100.0), 2),
                "py_pct": round(float(np.mean(by_dom["py"]) * 100.0), 2),
            }

        stage_b_results[bname] = arm_out

    # True document-cluster paired bootstrap 95% CIs (5,000 resamples over unique doc_ids)
    query_doc_ids = np.array([q[2] for q in paired_queries], dtype=np.int64)
    paired_cis = {}
    ref_key = "fixed_5b::small_0425_packed_int4"
    for cmp_key in [
        "learned_causal_ecpbc::small_0425_packed_int4",
        "utf8_heuristic::small_0425_packed_int4",
        "fixed_16b::small_0425_packed_int4",
        "fixed_24b::small_0425_packed_int4",
        "learned_causal_ecpbc::multi_bank_packed_int4",
    ]:
        diff_pp = (per_arm_hits[cmp_key] - per_arm_hits[ref_key]) * 100.0
        lo, hi, n_clusters = cluster_bootstrap_ci(diff_pp, query_doc_ids, n_boot=5000, seed=7)
        paired_cis[f"{cmp_key} - {ref_key}"] = {
            "mean_diff_pp": round(float(diff_pp.mean()), 3),
            "n_doc_clusters": n_clusters,
            "cluster_ci95_pp": [lo, hi],
        }

    # 3. Stage C True Conditional Byte-Feedback Unit Test (CPU verification)
    rng_c = np.random.default_rng(77)
    W_z = rng_c.standard_normal((64, 64)).astype(np.float32) * 0.1
    E_b = rng_c.standard_normal((256, 64)).astype(np.float32) * 0.3
    W_out = rng_c.standard_normal((64, 256)).astype(np.float32) * 0.1
    z0 = np.zeros(64, dtype=np.float32)
    c_patch = rng_c.standard_normal(64).astype(np.float32) * 0.2

    def cond_step(z: np.ndarray, prev_b: int) -> tuple[np.ndarray, np.ndarray]:
        z_next = np.tanh(z @ W_z + E_b[prev_b] + c_patch)
        logits = z_next @ W_out
        return z_next, logits

    _, l_a = cond_step(z0, ord("a"))
    _, l_b = cond_step(z0, ord("z"))
    max_cond_diff = float(np.max(np.abs(l_a - l_b)))
    assert max_cond_diff > 0.05, f"Conditional feedback test failed: {max_cond_diff}"

    res = {
        "version": "v0.5",
        "hardware": "CPU-Only (Zero Local GPU, NumPy) — Stage C GPU benchmarks in results_v05_gpu_stage_c.json",
        "corpus_disjointness": {
            "calibration_docs_count": {k: len(v) for k, v in cal_docs.items()},
            "evaluation_docs_count": {k: len(v) for k, v in eval_docs.items()},
            "index_passages_total": N_INDEX,
            "index_raw_bytes": raw_total_bytes,
            "queries_evaluated": len(paired_queries),
            "utf8_valid_edits": True,
            "pure_swap_distinct_bytes_enforced": True,
        },
        "angle_calibration_theta_star": angle_res,
        "stage_b_2000_candidate_retrieval_and_int4": stage_b_results,
        "paired_bootstrap_95ci": paired_cis,
        "conditional_feedback_unit_test": {
            "prev_byte_a_vs_z_max_logit_diff": round(max_cond_diff, 5),
            "passed": True,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
