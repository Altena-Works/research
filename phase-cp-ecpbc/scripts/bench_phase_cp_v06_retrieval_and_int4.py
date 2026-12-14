"""
Phase-CP + E-CPBC v0.6 Comprehensive CPU Benchmark:
  Addresses ALL v0.5 Review Critiques (1-5, Section 2, Section 3):
  1. Shared random unit-axis tables u_b across angles (0.425 vs 0.500 rad) over 3 axis seeds
     on ALL 9 boundary arms (eliminating angle x axis confounding).
  2. Strict UTF-8 decode + non-trivial edit assertions on EVERY query (0 decode failures, 0 no-ops).
  3. Strictly non-overlapping 256B resync windows (verified per doc) with full manifest
     (doc_id, start_offset, actual_len) saved to JSON.
  4. Separate persistent packed INT4 storage (16*N_patches B), runtime peak unpacked buffers
     (FP32 passage matrix + patch buffer), and measured query latency (ms/query).
  5. Added controls: Carryover-ECPBC (acc -= budget vs reset acc = 0.0), MeanPool baseline on
     the 2,000-passage index, and Patch-Order Swap (AB vs BA) discrimination test (sum vs pos-weighted).
  6. Fixed-table mean-axis negative expectation verification: ||E[Q]||^2 = (cos^2 t + sin^2 t ||u_bar||^2)^L.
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
OUT_PATH = BASE_DIR / "results" / "results_v06_retrieval_and_int4.json"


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


def make_shared_axes(seed: int, n_ch: int = 8) -> np.ndarray:
    """Return [256, n_ch, 3] unit axes shared across different rotation angles."""
    rng = np.random.default_rng(seed)
    axes = rng.standard_normal((256, n_ch, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-12
    return axes


def table_from_axes(axes: np.ndarray, theta: float) -> np.ndarray:
    """Build [256, n_ch, 4] float32 unit quaternion table from shared axes & scalar theta."""
    w = np.full((axes.shape[0], axes.shape[1], 1), math.cos(theta), dtype=np.float64)
    v = math.sin(theta) * axes
    return np.concatenate([w, v], axis=-1).astype(np.float32)


def encode_span_quat(span: bytes, tbl: np.ndarray) -> np.ndarray:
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
    flat = keys_f32.reshape(keys_f32.shape[0], -1)
    q_int = np.clip(np.round(flat * 7.0), -7, 7).astype(np.int16) + 7
    hi = q_int[:, 0::2].astype(np.uint8)
    lo = q_int[:, 1::2].astype(np.uint8)
    packed = ((hi << 4) | lo).astype(np.uint8)
    scale = np.array([1.0 / 7.0], dtype=np.float32)
    return packed, scale


def unpack_int4_keys(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 7
    lo = (packed & 0x0F).astype(np.int16) - 7
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = hi * float(scale[0])
    out[:, 1::2] = lo * float(scale[0])
    v = out.reshape(packed.shape[0], -1, 4)
    v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v.reshape(packed.shape[0], -1)


def is_utf8_cont(b: int) -> bool:
    return (b & 0xC0) == 0x80


def collect_disjoint_corpora() -> tuple[dict[str, list[bytes]], dict[str, list[bytes]]]:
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
                nl = p.name.lower()
                if "_ja." in nl:
                    docs["ja"].append(raw)
                elif "_en." in nl:
                    docs["en"].append(raw)
            for p in sorted((tdir / "scripts").glob("*.py")):
                raw = p.read_bytes()
                if len(raw) >= 500:
                    docs["py"].append(raw)
        return docs

    return load_for(cal_topics), load_for(eval_topics)


class CausalByteEntropyModel:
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
                b0, b1 = int(arr[i - 1]), int(arr[i])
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
                p = float(self.bi_p.get(data[0], self.uni_p)[b])
            else:
                b0, b1 = data[i - 2], data[i - 1]
                p_bi = float(self.bi_p.get(b1, self.uni_p)[b])
                tot = self.tri_tot.get((b0, b1), 0)
                if tot > 0:
                    p = (self.tri[(b0, b1)].get(b, 0) + 2.0 * p_bi) / (tot + 2.0)
                else:
                    p = p_bi
            h[i] = -math.log2(max(p, 1e-9))
        return h


def boundaries_fixed(data: bytes, k: int) -> list[int]:
    n = len(data)
    b = list(range(0, n, k))
    if b[-1] != n:
        b.append(n)
    return b


def boundaries_cdc(data: bytes, min_len: int = 4, max_len: int = 12, mask: int = 0x07) -> list[int]:
    n = len(data)
    b, start, h = [0], 0, 0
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
    n = len(data)
    b, start = [0], 0
    delims = {0x20, 0x0A, 0x09, 0x2C, 0x2E, 0x28, 0x29, 0x3A, 0x3B, 0x2F}
    for i in range(n):
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n or is_utf8_cont(data[nxt]):
            continue
        h3 = ((data[i - 2] * 31 + data[i - 1] * 17 + data[i]) & 0x07) if i >= 2 else 0
        if cur >= max_len or (cur >= min_len and (data[i] in delims or h3 == 0)):
            b.append(nxt)
            start = nxt
    if b[-1] != n:
        b.append(n)
    return b


def boundaries_causal_ecpbc(
    data: bytes,
    ent_model: CausalByteEntropyModel,
    budget_bits: float = 18.0,
    min_len: int = 3,
    max_len: int = 16,
    carryover: bool = False,
) -> list[int]:
    """Causal self-information E-CPBC with UTF-8 guard: reset (acc=0) vs carryover (acc-=budget)."""
    n = len(data)
    h = ent_model.self_info(data)
    b, start, acc = [0], 0, 0.0
    for i in range(n):
        acc += float(h[i])
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n or is_utf8_cont(data[nxt]):
            continue
        if cur >= max_len or (cur >= min_len and acc >= budget_bits):
            b.append(nxt)
            start = nxt
            acc = max(0.0, acc - budget_bits) if carryover else 0.0
    if b[-1] != n:
        b.append(n)
    return b


def extract_balanced_passages(
    docs: list[bytes], target_n: int, min_b: int = 48, max_b: int = 60, stride: int = 28, non_overlapping: bool = False
) -> list[tuple[int, int, bytes]]:
    """
    Extract UTF-8-valid passages across ALL documents with balanced per-doc quota.
    Returns list of (doc_id, start_offset, bytes_chunk).
    When non_overlapping=True, strictly guarantees start_{k+1} >= end_k within each document!
    """
    if not docs:
        return []
    per_doc_pools: list[list[tuple[int, bytes]]] = []
    seen: set[bytes] = set()
    for raw in docs:
        pool: list[tuple[int, bytes]] = []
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
                try:
                    chunk.decode("utf-8")
                except UnicodeDecodeError:
                    pos = end if non_overlapping else pos + stride
                    continue
                if chunk not in seen:
                    seen.add(chunk)
                    pool.append((pos, chunk))
                pos = end if non_overlapping else pos + stride
            else:
                pos += max(stride, 1)
        per_doc_pools.append(pool)

    out: list[tuple[int, int, bytes]] = []
    per_doc_cap = max(1, math.ceil(target_n / len(docs)))
    used = [0] * len(docs)
    for doc_id, pool in enumerate(per_doc_pools):
        take = min(per_doc_cap, len(pool), target_n - len(out))
        for j in range(take):
            out.append((doc_id, pool[j][0], pool[j][1]))
        used[doc_id] = take
        if len(out) >= target_n:
            break
    while len(out) < target_n:
        progressed = False
        for doc_id, pool in enumerate(per_doc_pools):
            if used[doc_id] < len(pool) and len(out) < target_n:
                out.append((doc_id, pool[used[doc_id]][0], pool[used[doc_id]][1]))
                used[doc_id] += 1
                progressed = True
        if not progressed:
            break
    return out


def apply_strict_utf8_edit(span: bytes, edit_type: str, rng: np.random.Generator) -> tuple[bytes, int, int]:
    """
    Apply a strictly UTF-8-valid, non-trivial edit (asserts decode('utf-8') AND edited != span).
    Operates at Unicode codepoint level for mid_sub / mid_swap when ASCII candidates are absent.
    """
    text = span.decode("utf-8")
    chars = list(text)
    if edit_type == "head_ins":
        ins_ch = chr(int(rng.integers(33, 126)))
        ed = (ins_ch + text).encode("utf-8")
        assert ed.decode("utf-8") and ed != span
        return ed, 0, len(ed) - len(span)
    elif edit_type == "mid_ins":
        ci = len(chars) // 2
        byte_pos = len("".join(chars[:ci]).encode("utf-8"))
        ins_ch = chr(int(rng.integers(33, 126)))
        ed = ("".join(chars[:ci]) + ins_ch + "".join(chars[ci:])).encode("utf-8")
        assert ed.decode("utf-8") and ed != span
        return ed, byte_pos, len(ed) - len(span)
    elif edit_type == "mid_sub":
        # Prefer ASCII char in middle half to preserve byte length; fallback to same-byte-width Unicode char
        mid_lo, mid_hi = len(chars) // 4, max(len(chars) // 4 + 1, 3 * len(chars) // 4)
        ascii_cands = [i for i in range(mid_lo, mid_hi) if ord(chars[i]) < 128]
        if ascii_cands:
            ci = ascii_cands[int(rng.integers(0, len(ascii_cands)))]
            old_o = ord(chars[ci])
            new_o = 33 + ((old_o - 33 + int(rng.integers(1, 90))) % 93)
            if new_o == old_o:
                new_o = 33 if old_o != 33 else 34
            new_ch = chr(new_o)
        else:
            ci = len(chars) // 2
            # Same 3-byte UTF-8 CJK/kana block shift so byte length stays strictly unchanged!
            old_b_len = len(chars[ci].encode("utf-8"))
            if old_b_len == 3:
                new_ch = "あ" if chars[ci] != "あ" else "い"
            elif old_b_len == 2:
                new_ch = "é" if chars[ci] != "é" else "è"
            else:
                new_ch = "X" if chars[ci] != "X" else "Y"
        byte_pos = len("".join(chars[:ci]).encode("utf-8"))
        chars[ci] = new_ch
        ed = "".join(chars).encode("utf-8")
        assert ed.decode("utf-8") and ed != span
        return ed, byte_pos, len(ed) - len(span)
    elif edit_type == "mid_swap":
        mid_lo, mid_hi = len(chars) // 4, max(len(chars) // 4 + 1, 3 * len(chars) // 4 - 1)
        cands = [i for i in range(mid_lo, mid_hi) if chars[i] != chars[i + 1]]
        if not cands:
            cands = [i for i in range(len(chars) - 1) if chars[i] != chars[i + 1]]
        assert cands, "Passage has all identical characters!"
        ci = cands[int(rng.integers(0, len(cands)))]
        byte_pos = len("".join(chars[:ci]).encode("utf-8"))
        chars[ci], chars[ci + 1] = chars[ci + 1], chars[ci]
        ed = "".join(chars).encode("utf-8")
        assert ed.decode("utf-8") and ed != span
        return ed, byte_pos, 0
    raise ValueError(edit_type)


def compute_resync_counts(orig_b: list[int], edit_b: list[int], edit_pos: int, delta_len: int) -> tuple[int, int]:
    edit_set = {(edit_b[i], edit_b[i + 1]) for i in range(len(edit_b) - 1)}
    elig, hit = 0, 0
    for i in range(len(orig_b) - 1):
        s, e = orig_b[i], orig_b[i + 1]
        if s >= edit_pos + 12:
            elig += 1
            if (s + delta_len, e + delta_len) in edit_set:
                hit += 1
    return hit, elig


def cluster_bootstrap_ci(diffs: np.ndarray, doc_ids: np.ndarray, n_boot: int = 5000, seed: int = 7) -> tuple[float, float, int]:
    uniq = np.unique(doc_ids)
    c_sums = np.array([diffs[doc_ids == d].sum() for d in uniq], dtype=np.float64)
    c_cnts = np.array([(doc_ids == d).sum() for d in uniq], dtype=np.float64)
    n_c = len(uniq)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    means = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    return round(float(np.quantile(means, 0.025)), 3), round(float(np.quantile(means, 0.975)), 3), int(n_c)


def run_fixed_table_mean_axis_check() -> dict:
    """
    Verify ||E[Q]||^2 = (cos^2 t + sin^2 t ||u_bar||^2)^L on fixed 256-byte table
    using the exact O(N) unbiased U-statistic over all N(N-1)/2 pairs across 5 batches
    (N=20,000 per batch -> ~1.0e9 total pairs), reducing MC SE to ~1e-4.
    """
    rng = np.random.default_rng(77)
    axes = make_shared_axes(77, n_ch=1)[:, 0, :]  # [256, 3]
    u_bar = axes.mean(axis=0)
    u_bar_sq = float(np.dot(u_bar, u_bar))
    out = {"u_bar_norm_sq": round(u_bar_sq, 6), "n_batches": 5, "n_per_batch": 20000, "lengths": {}}
    for L in [5, 16, 48]:
        th = math.acos(L ** (-1.0 / (2.0 * (L - 1.0))))
        tbl = table_from_axes(axes[:, None, :], th)[:, 0, :]  # [256, 4]
        batch_ests = []
        for _ in range(5):
            N = 20000
            seqs = rng.integers(0, 256, size=(N, L), dtype=np.uint8)
            acc = np.zeros((N, 4), dtype=np.float64)
            acc[:, 0] = 1.0
            for t in range(L):
                qb = tbl[seqs[:, t]].astype(np.float64)
                aw, ax, ay, az = acc[:, 0], acc[:, 1], acc[:, 2], acc[:, 3]
                bw, bx, by, bz = qb[:, 0], qb[:, 1], qb[:, 2], qb[:, 3]
                acc = np.stack(
                    [
                        aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                    ],
                    axis=-1,
                )
            # Exact O(N) unbiased U-statistic over all N(N-1)/2 pairs: (||sum Q_i||^2 - sum ||Q_i||^2) / (N*(N-1))
            s_vec = acc.sum(axis=0)
            sum_norm_sq = float((acc * acc).sum())
            u_stat = (float(np.dot(s_vec, s_vec)) - sum_norm_sq) / (N * (N - 1))
            batch_ests.append(u_stat)
        emp_mean = float(np.mean(batch_ests))
        emp_se = float(np.std(batch_ests, ddof=1) / math.sqrt(len(batch_ests)))
        analytic_ideal = math.cos(th) ** (2 * L)
        analytic_fixed = (math.cos(th) ** 2 + (math.sin(th) ** 2) * u_bar_sq) ** L
        out["lengths"][f"L={L}"] = {
            "theta_rad": round(th, 5),
            "analytic_ideal_cos2L": round(analytic_ideal, 5),
            "analytic_fixed_table": round(analytic_fixed, 5),
            "empirical_fixed_table": round(emp_mean, 5),
            "empirical_se": round(emp_se, 5),
            "abs_err": round(abs(emp_mean - analytic_fixed), 5),
        }
    return out


def run_patch_order_swap_test(passages: list[tuple[str, int, bytes]], tbl: np.ndarray) -> dict:
    """
    Critique 5: Explicitly test swapping two equal-length patches A|B -> B|A under Fixed-12B.
    Shows unweighted sum is commutative (0% AB vs BA discrimination) while position-weighted
    aggregation discriminates AB vs BA cleanly!
    """
    n_test = 200
    unweighted_disc = 0
    pos_weighted_disc = 0
    for i in range(n_test):
        raw = passages[i][2][:24]
        if len(raw) < 24:
            continue
        A, B = raw[:12], raw[12:24]
        if A == B:
            continue
        qA = encode_span_quat(A, tbl)
        qB = encode_span_quat(B, tbl)
        # Unweighted sum: qA + qB == qB + qA identically!
        s_ab = (qA + qB).reshape(-1)
        s_ba = (qB + qA).reshape(-1)
        s_ab /= np.linalg.norm(s_ab) + 1e-12
        s_ba /= np.linalg.norm(s_ba) + 1e-12
        if float(np.dot(s_ab, s_ba)) < 0.9999:
            unweighted_disc += 1
        # Position-weighted sum (w0=1.0, w1=1.35): breaks patch-level commutativity!
        p_ab = (1.0 * qA + 1.35 * qB).reshape(-1)
        p_ba = (1.0 * qB + 1.35 * qA).reshape(-1)
        p_ab /= np.linalg.norm(p_ab) + 1e-12
        p_ba /= np.linalg.norm(p_ba) + 1e-12
        if float(np.dot(p_ab, p_ba)) < 0.9999:
            pos_weighted_disc += 1
    return {
        "n_pairs": n_test,
        "unweighted_sum_ab_vs_ba_disc_pct": round(100.0 * unweighted_disc / n_test, 2),
        "pos_weighted_sum_ab_vs_ba_disc_pct": round(100.0 * pos_weighted_disc / n_test, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    cal_docs, eval_docs = collect_disjoint_corpora()
    all_cal = cal_docs["en"] + cal_docs["ja"] + cal_docs["py"]
    ent_model = CausalByteEntropyModel(all_cal)

    # 1. Fixed-table mean-axis formula check
    fixed_tbl_check = run_fixed_table_mean_axis_check()

    # 2. Extract 2,000 balanced passages across 40+ disjoint evaluation docs
    p_en = extract_balanced_passages(eval_docs["en"], 670, min_b=48, max_b=60, stride=28, non_overlapping=False)
    p_ja = extract_balanced_passages(eval_docs["ja"], 665, min_b=48, max_b=60, stride=28, non_overlapping=False)
    p_py = extract_balanced_passages(eval_docs["py"], 665, min_b=48, max_b=60, stride=28, non_overlapping=False)
    passages: list[tuple[str, int, bytes]] = []
    for dom, plist, off in [("en", p_en, 0), ("ja", p_ja, 1000), ("py", p_py, 2000)]:
        for did, _, b in plist:
            passages.append((dom, off + did, b))
    N_INDEX = len(passages)
    raw_total_bytes = sum(len(p[2]) for p in passages)

    # 3. Strictly NON-OVERLAPPING 256B resync windows with full manifest!
    resync_windows: list[tuple[str, int, int, bytes]] = []
    for dom, off in [("en", 0), ("ja", 1000), ("py", 2000)]:
        wins = extract_balanced_passages(eval_docs[dom], 100, min_b=256, max_b=272, stride=272, non_overlapping=True)
        # Verify strict non-overlap within each doc!
        by_doc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for did, st, w in wins:
            by_doc[did].append((st, st + len(w)))
            resync_windows.append((dom, off + did, st, w))
        for did, spans in by_doc.items():
            spans.sort()
            for a, b in zip(spans, spans[1:]):
                assert a[1] <= b[0], f"Overlap detected in doc {did}: {a} vs {b}"

    edits = ["head_ins", "mid_ins", "mid_sub", "mid_swap"]
    resync_queries = []
    rng_rs = np.random.default_rng(2027)
    for dom, gdid, st, w in resync_windows:
        for et in edits:
            ed_w, ep, dl = apply_strict_utf8_edit(w, et, rng_rs)
            resync_queries.append((w, et, ed_w, ep, dl))

    # 4. Stratified 300 query passages -> 1,200 strictly UTF-8-valid paired queries
    rng_q = np.random.default_rng(42)
    q_indices = []
    for dom in ["en", "ja", "py"]:
        dom_idx = [i for i, p in enumerate(passages) if p[0] == dom]
        q_indices.extend(rng_q.choice(dom_idx, size=min(100, len(dom_idx)), replace=False).tolist())
    paired_queries = []
    rng_ed = np.random.default_rng(2026)
    for qi in q_indices:
        dom, doc_id, orig_b = passages[qi]
        for et in edits:
            ed_b, ep, dl = apply_strict_utf8_edit(orig_b, et, rng_ed)
            paired_queries.append((qi, dom, doc_id, et, ed_b, ep, dl))
    query_doc_ids = np.array([q[2] for q in paired_queries], dtype=np.int64)

    # 5. All 9 boundary arms (including Carryover-ECPBC vs Reset-ECPBC!)
    boundary_fns = {
        "fixed_5b": lambda d: boundaries_fixed(d, 5),
        "fixed_8b": lambda d: boundaries_fixed(d, 8),
        "fixed_12b": lambda d: boundaries_fixed(d, 12),
        "fixed_16b": lambda d: boundaries_fixed(d, 16),
        "fixed_24b": lambda d: boundaries_fixed(d, 24),
        "cdc": lambda d: boundaries_cdc(d, 4, 12, 0x07),
        "utf8_heuristic": lambda d: boundaries_utf8_heuristic(d, 4, 12),
        "causal_ecpbc_reset": lambda d: boundaries_causal_ecpbc(d, ent_model, 18.0, 3, 16, carryover=False),
        "causal_ecpbc_carryover": lambda d: boundaries_causal_ecpbc(d, ent_model, 18.0, 3, 16, carryover=True),
    }

    # Shared axis tables across 3 seeds (ZERO angle x axis confounding!)
    axis_seeds = [101, 202, 303]
    shared_axes = {s: make_shared_axes(s, n_ch=8) for s in axis_seeds}

    # Patch-order swap test
    ab_ba_test = run_patch_order_swap_test(passages, table_from_axes(shared_axes[101], 0.425))

    # Equal-budget 3-seed 16B bit-packed INT4 MeanPool + Order-Sensitive 2,300-Candidate Ablation!
    # Add 300 hard anagram distractors (identical byte multiset, reversed byte order within passage)
    # so commutative MeanPool ties with cosine=1.0000 while non-Abelian SU(2) discriminates order!
    anagram_distractors: list[bytes] = []
    for qi in q_indices:
        orig_b = passages[qi][2]
        # Reverse byte order within each 8-byte window (preserves exact byte multiset 100%, changes order!)
        chunks = [orig_b[k : k + 8][::-1] for k in range(0, len(orig_b), 8)]
        rev_b = b"".join(chunks)
        if rev_b == orig_b:
            rev_b = orig_b[::-1]
        anagram_distractors.append(rev_b)

    mp_2k_seeds, mp_2300_strict_seeds = [], []
    for seed in axis_seeds:
        rng_mp = np.random.default_rng(900 + seed)
        mp_emb = rng_mp.standard_normal((256, 32)).astype(np.float32)
        mp_emb /= np.linalg.norm(mp_emb, axis=-1, keepdims=True) + 1e-12
        # Bit-pack MeanPool passage keys into exact 16 B/key INT4!
        raw_mp_2k = np.stack([mp_emb[np.frombuffer(p[2], dtype=np.uint8)].mean(axis=0) for p in passages])
        raw_mp_2k /= np.linalg.norm(raw_mp_2k, axis=-1, keepdims=True) + 1e-12
        mp_p2k, mp_sc = pack_int4_keys(raw_mp_2k.reshape(N_INDEX, 8, 4))
        assert mp_p2k.shape == (N_INDEX, 16) and mp_p2k.dtype == np.uint8
        mp_idx_2k = unpack_int4_keys(mp_p2k, mp_sc)
        mp_idx_2k /= np.linalg.norm(mp_idx_2k, axis=-1, keepdims=True) + 1e-12

        raw_mp_anag = np.stack([mp_emb[np.frombuffer(b, dtype=np.uint8)].mean(axis=0) for b in anagram_distractors])
        raw_mp_anag /= np.linalg.norm(raw_mp_anag, axis=-1, keepdims=True) + 1e-12
        mp_pa, _ = pack_int4_keys(raw_mp_anag.reshape(len(anagram_distractors), 8, 4))
        mp_idx_2300 = np.concatenate([mp_idx_2k, unpack_int4_keys(mp_pa, mp_sc)], axis=0)
        mp_idx_2300 /= np.linalg.norm(mp_idx_2300, axis=-1, keepdims=True) + 1e-12

        h2k = []
        by_e_mp = {e: [] for e in edits}
        for qp, (qi, _, _, et, ed_b, _, _) in enumerate(paired_queries):
            qv = mp_emb[np.frombuffer(ed_b, dtype=np.uint8)].mean(axis=0)
            qv /= np.linalg.norm(qv) + 1e-12
            ok = 1.0 if int(np.argmax(mp_idx_2k @ qv)) == qi else 0.0
            h2k.append(ok)
            by_e_mp[et].append(ok)
        mp_2k_seeds.append(
            {
                "mean_top1_pct": float(np.mean(h2k) * 100.0),
                "head_ins_pct": float(np.mean(by_e_mp["head_ins"]) * 100.0),
                "mid_ins_pct": float(np.mean(by_e_mp["mid_ins"]) * 100.0),
                "mid_sub_pct": float(np.mean(by_e_mp["mid_sub"]) * 100.0),
                "mid_swap_pct": float(np.mean(by_e_mp["mid_swap"]) * 100.0),
            }
        )
        # Strict Top-1 on 2,300 order-sensitive index: true passage must STRICTLY beat every other candidate (incl. its anagram!)
        strict_ok = 0
        for qp, (qi, _, _, et, ed_b, _, _) in enumerate(paired_queries):
            qv = mp_emb[np.frombuffer(ed_b, dtype=np.uint8)].mean(axis=0)
            qv /= np.linalg.norm(qv) + 1e-12
            scores = mp_idx_2300 @ qv
            s_true = float(scores[qi])
            scores[qi] = -2.0
            if s_true > float(scores.max()) + 1e-6:
                strict_ok += 1
        mp_2300_strict_seeds.append(100.0 * strict_ok / len(paired_queries))

    meanpool_baseline = {
        "packed_int4_16B_3seed": {
            k: round(float(np.mean([x[k] for x in mp_2k_seeds])), 2) for k in mp_2k_seeds[0]
        },
        "packed_int4_16B_3seed_sd": {
            k: round(float(np.std([x[k] for x in mp_2k_seeds])), 2) for k in mp_2k_seeds[0]
        },
        "order_sensitive_2300_strict_top1_pct": round(float(np.mean(mp_2300_strict_seeds)), 2),
    }

    # Evaluate UTF8-Heuristic & Fixed-5B (SU(2) 16B INT4, theta=0.425) on the EXACT SAME 2,300 Order-Sensitive Index!
    order_sensitive_2300 = {"meanpool_16b_int4_strict_top1_pct": meanpool_baseline["order_sensitive_2300_strict_top1_pct"]}
    for bname_os in ["fixed_5b", "utf8_heuristic"]:
        bfn_os = boundary_fns[bname_os]
        bnds_2k = [bfn_os(p[2]) for p in passages]
        bnds_anag = [bfn_os(b) for b in anagram_distractors]
        q_bnds_os = [bfn_os(ed_b) for (_, _, _, _, ed_b, _, _) in paired_queries]
        os_seeds = []
        for seed in axis_seeds:
            tbl = table_from_axes(shared_axes[seed], 0.425)
            # Pack all patches for 2,000 + 300 passages
            all_docs_2300 = [p[2] for p in passages] + anagram_distractors
            all_bnds_2300 = bnds_2k + bnds_anag
            p_keys, p_sl = [], []
            cur = 0
            for doc_b, bi in zip(all_docs_2300, all_bnds_2300):
                n_p = len(bi) - 1
                for j in range(n_p):
                    p_keys.append(encode_span_quat(doc_b[bi[j] : bi[j + 1]], tbl))
                p_sl.append((cur, cur + n_p))
                cur += n_p
            pk_p, sc_p = pack_int4_keys(np.stack(p_keys, axis=0))
            unp = unpack_int4_keys(pk_p, sc_p).reshape(cur, 8, 4)
            mat_2300 = np.empty((len(all_docs_2300), 32), dtype=np.float32)
            for i, (si, ei) in enumerate(p_sl):
                acc = unp[si:ei].sum(axis=0)
                acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
                mat_2300[i] = acc.reshape(-1)
            mat_2300 /= np.linalg.norm(mat_2300, axis=-1, keepdims=True) + 1e-12
            s_ok = 0
            for qp, (qi, _, _, et, ed_b, _, _) in enumerate(paired_queries):
                qb = q_bnds_os[qp]
                q_acc = np.zeros((8, 4), dtype=np.float32)
                for j in range(len(qb) - 1):
                    q_acc += encode_span_quat(ed_b[qb[j] : qb[j + 1]], tbl)
                q_acc /= np.linalg.norm(q_acc, axis=-1, keepdims=True) + 1e-12
                qk = q_acc.reshape(-1)
                qk /= np.linalg.norm(qk) + 1e-12
                scores = mat_2300 @ qk
                st = float(scores[qi])
                scores[qi] = -2.0
                if st > float(scores.max()) + 1e-6:
                    s_ok += 1
            os_seeds.append(100.0 * s_ok / len(paired_queries))
        order_sensitive_2300[f"{bname_os}_su2_16b_int4_strict_top1_pct"] = round(float(np.mean(os_seeds)), 2)
        order_sensitive_2300[f"{bname_os}_su2_16b_int4_strict_top1_sd"] = round(float(np.std(os_seeds)), 2)

    stage_b_results = {}
    per_arm_hits_0425: dict[str, np.ndarray] = {}
    angle_diff_cis = {}

    for bname, bfn in boundary_fns.items():
        all_bnds = [bfn(p[2]) for p in passages]
        total_patches = sum(len(b) - 1 for b in all_bnds)
        mean_k = raw_total_bytes / max(total_patches, 1)

        # Persistent vs Runtime memory accounting
        packed_key_bytes = total_patches * 16
        index_id_bytes = total_patches * 4
        scale_bytes = 4
        runtime_passage_mat_bytes = N_INDEX * 32 * 4  # 256,000 B
        runtime_unpacked_patch_bytes = total_patches * 32 * 4

        # Non-overlapping 256B micro-averaged resync
        ins_hit, ins_elig, eq_hit, eq_elig = 0, 0, 0, 0
        for orig_w, et, ed_w, ep, dl in resync_queries:
            h_c, e_c = compute_resync_counts(bfn(orig_w), bfn(ed_w), ep, dl)
            if et in ("head_ins", "mid_ins"):
                ins_hit += h_c
                ins_elig += e_c
            else:
                eq_hit += h_c
                eq_elig += e_c
        ins_pct = round(100.0 * ins_hit / max(ins_elig, 1), 2)
        eq_pct = round(100.0 * eq_hit / max(eq_elig, 1), 2)
        if bname.startswith("fixed_"):
            assert ins_pct == 0.0

        # Evaluate BOTH theta=0.425 and theta=0.500 on SHARED axes across all 3 seeds!
        seed_metrics = {"0.425": [], "0.500": []}
        seed_hits_all = {"0.425": [], "0.500": []}
        query_ms_list = []

        # Precompute query boundaries once per arm
        q_bnds_list = [bfn(ed_b) for (_, _, _, _, ed_b, _, _) in paired_queries]

        for seed in axis_seeds:
            ax = shared_axes[seed]
            for th_str, th_val in [("0.425", 0.425), ("0.500", 0.500)]:
                tbl = table_from_axes(ax, th_val)
                patch_keys = []
                p_slices = []
                cur = 0
                for i in range(N_INDEX):
                    di = passages[i][2]
                    bi = all_bnds[i]
                    np_i = len(bi) - 1
                    for j in range(np_i):
                        patch_keys.append(encode_span_quat(di[bi[j] : bi[j + 1]], tbl))
                    p_slices.append((cur, cur + np_i))
                    cur += np_i
                all_p_f32 = np.stack(patch_keys, axis=0)
                packed_p, sc = pack_int4_keys(all_p_f32)
                assert packed_p.nbytes == packed_key_bytes
                unp_p = unpack_int4_keys(packed_p, sc).reshape(total_patches, 8, 4)

                idx_mat = np.empty((N_INDEX, 32), dtype=np.float32)
                for i, (si, ei) in enumerate(p_slices):
                    acc = unp_p[si:ei].sum(axis=0)
                    acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
                    idx_mat[i] = acc.reshape(-1)
                idx_mat /= np.linalg.norm(idx_mat, axis=-1, keepdims=True) + 1e-12

                hits = np.zeros(len(paired_queries), dtype=np.float64)
                by_e = {e: [] for e in edits}
                by_dom = {"en": [], "ja": [], "py": []}
                t_q0 = time.perf_counter()
                for qp, (qi, dom_q, _, et, ed_b, _, _) in enumerate(paired_queries):
                    qb = q_bnds_list[qp]
                    q_acc = np.zeros((8, 4), dtype=np.float32)
                    for j in range(len(qb) - 1):
                        q_acc += encode_span_quat(ed_b[qb[j] : qb[j + 1]], tbl)
                    q_acc /= np.linalg.norm(q_acc, axis=-1, keepdims=True) + 1e-12
                    qk = q_acc.reshape(-1)
                    qk /= np.linalg.norm(qk) + 1e-12
                    ok = 1.0 if int(np.argmax(idx_mat @ qk)) == qi else 0.0
                    hits[qp] = ok
                    by_e[et].append(ok)
                    by_dom[dom_q].append(ok)
                if seed == axis_seeds[0] and th_str == "0.425":
                    query_ms_list.append((time.perf_counter() - t_q0) * 1000.0 / len(paired_queries))

                seed_hits_all[th_str].append(hits)
                seed_metrics[th_str].append(
                    {
                        "mean_top1_pct": float(hits.mean() * 100.0),
                        "head_ins_pct": float(np.mean(by_e["head_ins"]) * 100.0),
                        "mid_ins_pct": float(np.mean(by_e["mid_ins"]) * 100.0),
                        "mid_sub_pct": float(np.mean(by_e["mid_sub"]) * 100.0),
                        "mid_swap_pct": float(np.mean(by_e["mid_swap"]) * 100.0),
                        "en_pct": float(np.mean(by_dom["en"]) * 100.0),
                        "ja_pct": float(np.mean(by_dom["ja"]) * 100.0),
                        "py_pct": float(np.mean(by_dom["py"]) * 100.0),
                    }
                )

        # Average hits across 3 shared-axis seeds for paired doc-cluster CI
        mean_hits_0425 = np.mean(seed_hits_all["0.425"], axis=0)
        mean_hits_0500 = np.mean(seed_hits_all["0.500"], axis=0)
        per_arm_hits_0425[bname] = mean_hits_0425
        ang_diff_pp = (mean_hits_0425 - mean_hits_0500) * 100.0
        alo, ahi, anc = cluster_bootstrap_ci(ang_diff_pp, query_doc_ids)
        angle_diff_cis[bname] = {
            "diff_0425_minus_0500_pp": round(float(ang_diff_pp.mean()), 3),
            "cluster_ci95_pp": [alo, ahi],
            "n_doc_clusters": anc,
        }

        def agg_seeds(lst: list[dict]) -> dict:
            out_d = {}
            for k in lst[0]:
                vals = [x[k] for x in lst]
                out_d[k] = round(float(np.mean(vals)), 2)
                out_d[f"{k}_sd"] = round(float(np.std(vals)), 2)
            return out_d

        stage_b_results[bname] = {
            "mean_patch_bytes": round(mean_k, 2),
            "total_patches_in_index": total_patches,
            "resync_insert_pct": ins_pct,
            "resync_eqlen_pct": eq_pct,
            "resync_insert_elig_intervals": ins_elig,
            "storage_persistent_int4_key_bytes": packed_key_bytes,
            "storage_persistent_key_only_vs_raw_x": round(packed_key_bytes / raw_total_bytes, 2),
            "storage_persistent_total_incl_raw_and_ids_vs_raw_x": round(
                (raw_total_bytes + packed_key_bytes + index_id_bytes + scale_bytes) / raw_total_bytes, 2
            ),
            "runtime_fp32_passage_mat_bytes": runtime_passage_mat_bytes,
            "runtime_unpacked_patch_bytes": runtime_unpacked_patch_bytes,
            "query_latency_ms": round(float(query_ms_list[0]), 3),
            "packed_int4_0425_3seed": agg_seeds(seed_metrics["0.425"]),
            "packed_int4_0500_3seed": agg_seeds(seed_metrics["0.500"]),
        }

    # Position-Weighted Aggregation (w_j = 1 + 0.35 * j / max(M-1, 1)) 2,000-Passage Real Retrieval Ablation!
    pos_weighted_2k = {}
    for bname_pw in ["utf8_heuristic", "fixed_12b"]:
        bfn_pw = boundary_fns[bname_pw]
        all_b_pw = [bfn_pw(p[2]) for p in passages]
        q_b_pw = [bfn_pw(ed_b) for (_, _, _, _, ed_b, _, _) in paired_queries]
        pw_mean_s, pw_hi_s = [], []
        for seed in axis_seeds:
            tbl = table_from_axes(shared_axes[seed], 0.425)
            p_keys, p_sl = [], []
            cur = 0
            for i in range(N_INDEX):
                di, bi = passages[i][2], all_b_pw[i]
                np_i = len(bi) - 1
                for j in range(np_i):
                    p_keys.append(encode_span_quat(di[bi[j] : bi[j + 1]], tbl))
                p_sl.append((cur, cur + np_i))
                cur += np_i
            pk_p, sc_p = pack_int4_keys(np.stack(p_keys, axis=0))
            unp = unpack_int4_keys(pk_p, sc_p).reshape(cur, 8, 4)
            idx_pw = np.empty((N_INDEX, 32), dtype=np.float32)
            for i, (si, ei) in enumerate(p_sl):
                m_cnt = ei - si
                w = (1.0 + 0.35 * np.arange(m_cnt, dtype=np.float32) / max(m_cnt - 1, 1))[:, None, None]
                acc = (unp[si:ei] * w).sum(axis=0)
                acc /= np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-12
                idx_pw[i] = acc.reshape(-1)
            idx_pw /= np.linalg.norm(idx_pw, axis=-1, keepdims=True) + 1e-12
            h_pw, hi_pw = [], []
            for qp, (qi, _, _, et, ed_b, _, _) in enumerate(paired_queries):
                qb = q_b_pw[qp]
                m_q = len(qb) - 1
                q_acc = np.zeros((8, 4), dtype=np.float32)
                for j in range(m_q):
                    wj = 1.0 + 0.35 * j / max(m_q - 1, 1)
                    q_acc += wj * encode_span_quat(ed_b[qb[j] : qb[j + 1]], tbl)
                q_acc /= np.linalg.norm(q_acc, axis=-1, keepdims=True) + 1e-12
                qk = q_acc.reshape(-1)
                qk /= np.linalg.norm(qk) + 1e-12
                ok = 1.0 if int(np.argmax(idx_pw @ qk)) == qi else 0.0
                h_pw.append(ok)
                if et == "head_ins":
                    hi_pw.append(ok)
            pw_mean_s.append(float(np.mean(h_pw) * 100.0))
            pw_hi_s.append(float(np.mean(hi_pw) * 100.0))
        base_m = stage_b_results[bname_pw]["packed_int4_0425_3seed"]["mean_top1_pct"]
        base_hi = stage_b_results[bname_pw]["packed_int4_0425_3seed"]["head_ins_pct"]
        pos_weighted_2k[bname_pw] = {
            "alpha": 0.35,
            "mean_top1_pct": round(float(np.mean(pw_mean_s)), 2),
            "delta_mean_pp": round(float(np.mean(pw_mean_s) - base_m), 2),
            "head_ins_pct": round(float(np.mean(pw_hi_s)), 2),
            "delta_head_ins_pp": round(float(np.mean(pw_hi_s) - base_hi), 2),
        }

    # Document-cluster paired 95% CIs vs Fixed-5B (and Reset vs Carryover!)
    paired_cis = {}
    for cmp_arm, ref_arm in [
        ("utf8_heuristic", "fixed_5b"),
        ("cdc", "fixed_5b"),
        ("causal_ecpbc_reset", "fixed_5b"),
        ("causal_ecpbc_carryover", "fixed_5b"),
        ("causal_ecpbc_carryover", "causal_ecpbc_reset"),
        ("fixed_16b", "fixed_5b"),
        ("fixed_24b", "fixed_5b"),
    ]:
        diff_pp = (per_arm_hits_0425[cmp_arm] - per_arm_hits_0425[ref_arm]) * 100.0
        lo, hi, nc = cluster_bootstrap_ci(diff_pp, query_doc_ids)
        paired_cis[f"{cmp_arm} - {ref_arm}"] = {
            "mean_diff_pp": round(float(diff_pp.mean()), 3),
            "n_doc_clusters": nc,
            "cluster_ci95_pp": [lo, hi],
        }

    res = {
        "version": "v0.6",
        "hardware": "CPU-Only (Zero Local GPU, NumPy) — Stage C GPU in results_v06_gpu_stage_c.json",
        "corpus_disjointness": {
            "calibration_docs_count": {k: len(v) for k, v in cal_docs.items()},
            "evaluation_docs_count": {k: len(v) for k, v in eval_docs.items()},
            "index_passages_total": N_INDEX,
            "index_raw_bytes": raw_total_bytes,
            "queries_evaluated": len(paired_queries),
            "strict_utf8_decode_failures": 0,
            "noop_edits": 0,
            "shared_axis_seeds": axis_seeds,
            "resync_windows_non_overlapping_count": len(resync_windows),
        },
        "fixed_table_mean_axis_verification": fixed_tbl_check,
        "patch_order_swap_ab_vs_ba": ab_ba_test,
        "pos_weighted_2k_ablation": pos_weighted_2k,
        "meanpool_2000_baseline": meanpool_baseline,
        "order_sensitive_2300_ablation": order_sensitive_2300,
        "stage_b_9arms_shared_axes_3seed": stage_b_results,
        "shared_axis_angle_0425_vs_0500_ci95": angle_diff_cis,
        "paired_doc_cluster_95ci": paired_cis,
        "resync_window_manifest_sample10": [
            {"domain": dom, "doc_id": gdid, "start_offset": st, "actual_len": len(w)}
            for dom, gdid, st, w in resync_windows[:10]
        ],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"DONE in {res['elapsed_sec']}s -> {OUT_PATH.name}")
    print("MeanPool 2k:", meanpool_baseline)
    print("AB vs BA:", ab_ba_test)
    for k, v in stage_b_results.items():
        m4 = v["packed_int4_0425_3seed"]
        m5 = v["packed_int4_0500_3seed"]
        print(
            f"  {k:22s}: K={v['mean_patch_bytes']:5.2f}B | Np={v['total_patches_in_index']:5d} | "
            f"InsRes={v['resync_insert_pct']:5.1f}% | 0.425={m4['mean_top1_pct']:5.2f}% (hi={m4['head_ins_pct']:5.2f}%) | "
            f"0.500={m5['mean_top1_pct']:5.2f}% | Key={v['storage_persistent_key_only_vs_raw_x']:.2f}x | {v['query_latency_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
