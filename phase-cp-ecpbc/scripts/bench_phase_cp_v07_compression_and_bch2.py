"""
Phase-CP + E-CPBC v0.7 Comprehensive CPU Benchmark:
  1. S^3 3-Component + 1-Bit Sign Compression (16B -> 13B S^3-INT4 / 10B S^3-8ch-INT3, -37.5% storage).
  2. BCH-2 Non-Commutative Feature Map (O(1)-depth 3-op: sum, cumsum, cross; 12B / 15B / 24B INT4).
  3. UTF8-Macro Content-Defined Boundaries (12..24B, 14..28B, 16..28B) + non-overlapping 256B resync.
  4. Full 3-seed shared-axis evaluation (seeds 101, 202, 303) across 43 disjoint document clusters on:
     (A) 2,000 short passages (48-60B) + 2,300 anagram index + direct 300-pair strict anagram & intra-patch swap test
     (B) 1,200 realistic RPER 256B pages (240-264B) across all 43 evaluation clusters
  5. Paired 43-cluster 5,000-resample 95% CIs for key v0.7 comparisons.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))
import bench_phase_cp_v06_retrieval_and_int4 as v06

OUT_PATH = BASE_DIR / "results" / "results_v07_compression_and_bch2.json"
SEEDS = [101, 202, 303]


def boundaries_utf8_macro(data: bytes, min_len: int = 12, max_len: int = 24, hash_mask: int = 0x07) -> list[int]:
    n = len(data)
    b, start = [0], 0
    delims = {0x0A, 0x20, 0x09, 0x2E, 0x3B, 0x2C, 0x29, 0x3A}
    for i in range(n):
        cur = i - start + 1
        nxt = i + 1
        if nxt >= n or v06.is_utf8_cont(data[nxt]):
            continue
        h3 = ((data[i - 2] * 31 + data[i - 1] * 17 + data[i]) & hash_mask) if i >= 2 else 1
        if cur >= max_len or (cur >= min_len and (data[i] in delims or h3 == 0)):
            b.append(nxt)
            start = nxt
    if b[-1] != n:
        b.append(n)
    return b


def pack_s3_int4_13b(keys_f32: np.ndarray) -> np.ndarray:
    """[N, 8, 4] -> exact [N, 13] uint8 (24 INT4 imaginary nibbles = 12B + 1B w-signs)."""
    n = keys_f32.shape[0]
    w = keys_f32[:, :, 0]
    v = keys_f32[:, :, 1:4].reshape(n, 24)
    q = np.clip(np.round(v * 7.0), -7, 7).astype(np.int16) + 7
    v_bytes = (((q[:, 0::2].astype(np.uint8)) << 4) | q[:, 1::2].astype(np.uint8)).astype(np.uint8)
    sign_byte = np.zeros((n, 1), dtype=np.uint8)
    for c in range(8):
        sign_byte[:, 0] |= ((w[:, c] < 0.0).astype(np.uint8) << c)
    return np.concatenate([v_bytes, sign_byte], axis=1)


def unpack_s3_int4_13b(packed: np.ndarray) -> np.ndarray:
    n = packed.shape[0]
    v_bytes = packed[:, :12]
    sign_byte = packed[:, 12]
    hi = ((v_bytes >> 4) & 0x0F).astype(np.int16) - 7
    lo = (v_bytes & 0x0F).astype(np.int16) - 7
    v = np.empty((n, 24), dtype=np.float32)
    v[:, 0::2] = hi * (1.0 / 7.0)
    v[:, 1::2] = lo * (1.0 / 7.0)
    v = v.reshape(n, 8, 3)
    v_n2 = np.sum(v * v, axis=-1)
    v = v * np.where(v_n2 > 1.0, 1.0 / (np.sqrt(v_n2) + 1e-12), 1.0)[..., None]
    w_mag = np.sqrt(np.maximum(0.0, 1.0 - np.sum(v * v, axis=-1)))
    w_sign = np.empty((n, 8), dtype=np.float32)
    for c in range(8):
        w_sign[:, c] = np.where(((sign_byte >> c) & 1) == 1, -1.0, 1.0)
    out = np.concatenate([(w_sign * w_mag)[..., None], v], axis=-1)
    out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-12
    return out.reshape(n, 32)


def pack_s3_8ch_int3_10b(keys_f32: np.ndarray) -> np.ndarray:
    """[N, 8, 4] -> exact [N, 10] uint8 (24 INT3 values in [-3,+3] = 9B + 1B w-signs)."""
    n = keys_f32.shape[0]
    w = keys_f32[:, :, 0]
    v = keys_f32[:, :, 1:4].reshape(n, 24)
    q = np.clip(np.round(v * 3.0), -3, 3).astype(np.int16) + 3
    out_b = np.zeros((n, 10), dtype=np.uint8)
    for g in range(3):
        vals = q[:, g * 8 : (g + 1) * 8].astype(np.uint32)
        acc = np.zeros(n, dtype=np.uint32)
        for j in range(8):
            acc |= (vals[:, j] & 7) << (3 * j)
        out_b[:, g * 3 + 0] = (acc & 0xFF).astype(np.uint8)
        out_b[:, g * 3 + 1] = ((acc >> 8) & 0xFF).astype(np.uint8)
        out_b[:, g * 3 + 2] = ((acc >> 16) & 0xFF).astype(np.uint8)
    for c in range(8):
        out_b[:, 9] |= ((w[:, c] < 0.0).astype(np.uint8) << c)
    return out_b


def unpack_s3_8ch_int3_10b(packed: np.ndarray) -> np.ndarray:
    n = packed.shape[0]
    q = np.zeros((n, 24), dtype=np.float32)
    for g in range(3):
        acc = (
            packed[:, g * 3 + 0].astype(np.uint32)
            | (packed[:, g * 3 + 1].astype(np.uint32) << 8)
            | (packed[:, g * 3 + 2].astype(np.uint32) << 16)
        )
        for j in range(8):
            q[:, g * 8 + j] = (((acc >> (3 * j)) & 7).astype(np.int16) - 3) * (1.0 / 3.0)
    v = q.reshape(n, 8, 3)
    v_n2 = np.sum(v * v, axis=-1)
    v = v * np.where(v_n2 > 1.0, 1.0 / (np.sqrt(v_n2) + 1e-12), 1.0)[..., None]
    w_mag = np.sqrt(np.maximum(0.0, 1.0 - np.sum(v * v, axis=-1)))
    sign_byte = packed[:, 9]
    w_sign = np.empty((n, 8), dtype=np.float32)
    for c in range(8):
        w_sign[:, c] = np.where(((sign_byte >> c) & 1) == 1, -1.0, 1.0)
    out = np.concatenate([(w_sign * w_mag)[..., None], v], axis=-1)
    out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-12
    return out.reshape(n, 32)


def encode_span_bch2(span: bytes, u_tbl: np.ndarray, theta: float) -> np.ndarray:
    idx = np.frombuffer(span, dtype=np.uint8)
    u = u_tbl[idx]
    w1 = theta * u.sum(axis=0)
    prefix = np.cumsum(u, axis=0) - u
    w2 = (theta * theta) * np.cross(prefix, u).sum(axis=0)
    w1 /= np.linalg.norm(w1, axis=-1, keepdims=True) + 1e-12
    w2 /= np.linalg.norm(w2, axis=-1, keepdims=True) + 1e-12
    return np.concatenate([w1, w2], axis=-1).astype(np.float32)


def pack_bch2_int4(keys: np.ndarray) -> np.ndarray:
    flat = keys.reshape(keys.shape[0], -1)
    q = np.clip(np.round(flat * 7.0), -7, 7).astype(np.int16) + 7
    return (((q[:, 0::2].astype(np.uint8)) << 4) | q[:, 1::2].astype(np.uint8)).astype(np.uint8)


def unpack_bch2_int4(packed: np.ndarray, n_ch: int) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 7
    lo = (packed & 0x0F).astype(np.int16) - 7
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = hi * (1.0 / 7.0)
    out[:, 1::2] = lo * (1.0 / 7.0)
    v = out.reshape(packed.shape[0], n_ch, 2, 3)
    v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v.reshape(packed.shape[0], -1)


def measure_resync(windows: list[bytes], b_fn) -> dict:
    rng = np.random.default_rng(123)
    ins_hit = ins_elig = eq_hit = eq_elig = 0
    for w in windows:
        b_orig = set(b_fn(w))
        ed_i, pos_i, delta_i = v06.apply_strict_utf8_edit(w, "head_ins", rng)
        b_i = set(b_fn(ed_i))
        for b in b_orig:
            if b > pos_i + 24 and b < len(w):
                ins_elig += 1
                if (b + delta_i) in b_i:
                    ins_hit += 1
        ed_s, pos_s, _ = v06.apply_strict_utf8_edit(w, "mid_sub", rng)
        b_s = set(b_fn(ed_s))
        for b in b_orig:
            if b > pos_s + 24 and b < len(w):
                eq_elig += 1
                if b in b_s:
                    eq_hit += 1
    return {
        "resync_insert_pct": round(100.0 * ins_hit / max(ins_elig, 1), 1),
        "resync_eqlen_pct": round(100.0 * eq_hit / max(eq_elig, 1), 1),
    }


def eval_arm_3seed(
    passages: list[bytes],
    doc_ids: list[str],
    queries: list[tuple[int, str, str, bytes]],
    ana_dist: list[bytes] | None,
    ana_tgt: list[tuple[int, bytes]] | None,
    b_fn,
    enc_kind: str,  # "su2_16b", "su2_13b", "su2_10b", "bch2_12b", "bch2_15b", "meanpool_16b"
    theta: float,
    axes_by_seed: dict[int, np.ndarray],
) -> tuple[dict, np.ndarray]:
    patch_spans, p_ranges = [], []
    for p in passages:
        b = b_fn(p)
        s0 = len(patch_spans)
        for i in range(len(b) - 1):
            patch_spans.append(p[b[i] : b[i + 1]])
        p_ranges.append((s0, len(patch_spans)))
    raw_b = sum(len(p) for p in passages)
    n_p = len(patch_spans)
    mean_k = raw_b / max(n_p, 1)
    b_key_map = {"su2_16b": 16, "su2_13b": 13, "su2_10b": 10, "bch2_12b": 12, "bch2_15b": 15, "meanpool_16b": 16}
    b_key = b_key_map[enc_kind]

    seed_metrics = []
    per_query_hits = np.zeros((len(SEEDS), len(queries)), dtype=np.float64)

    for si, sd in enumerate(SEEDS):
        axes = axes_by_seed[sd]
        tbl = v06.table_from_axes(axes, theta)

        def encode_spans_batch(spans: list[bytes]) -> np.ndarray:
            if enc_kind.startswith("su2_"):
                kf = np.stack([v06.encode_span_quat(sp, tbl) for sp in spans], axis=0)
                if enc_kind == "su2_16b":
                    pk, sc = v06.pack_int4_keys(kf)
                    return v06.unpack_int4_keys(pk, sc)
                elif enc_kind == "su2_13b":
                    return unpack_s3_int4_13b(pack_s3_int4_13b(kf))
                else:
                    return unpack_s3_8ch_int3_10b(pack_s3_8ch_int3_10b(kf))
            elif enc_kind.startswith("bch2_"):
                n_ch = 4 if enc_kind == "bch2_12b" else 5
                u_sub = axes[:, :n_ch, :]
                kf = np.stack([encode_span_bch2(sp, u_sub, theta) for sp in spans], axis=0)
                return unpack_bch2_int4(pack_bch2_int4(kf), n_ch)
            else:
                # MeanPool 16B INT4 (passage-level 32-dim unordered byte mean)
                rng_mp = np.random.default_rng(sd + 999)
                emb = rng_mp.standard_normal((256, 32)).astype(np.float32)
                emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
                kf = np.stack([emb[np.frombuffer(sp, dtype=np.uint8)].mean(axis=0) for sp in spans], axis=0)
                kf /= np.linalg.norm(kf, axis=-1, keepdims=True) + 1e-12
                pk, sc = v06.pack_int4_keys(kf.reshape(len(spans), 8, 4))
                return v06.unpack_int4_keys(pk, sc)

        if enc_kind == "meanpool_16b":
            mat = encode_spans_batch(passages)
            q_vecs = encode_spans_batch([q[3] for q in queries])
        else:
            up = encode_spans_batch(patch_spans)
            mat = np.zeros((len(passages), up.shape[1]), dtype=np.float32)
            for idx, (s0, s1) in enumerate(p_ranges):
                vec = up[s0:s1].sum(axis=0)
                mat[idx] = vec / (np.linalg.norm(vec) + 1e-12)
            # Encode queries
            q_spans, q_ranges = [], []
            for _, _, _, qb in queries:
                b = b_fn(qb)
                s0 = len(q_spans)
                for i in range(len(b) - 1):
                    q_spans.append(qb[b[i] : b[i + 1]])
                q_ranges.append((s0, len(q_spans)))
            qup = encode_spans_batch(q_spans)
            q_vecs = np.zeros((len(queries), up.shape[1]), dtype=np.float32)
            for idx, (s0, s1) in enumerate(q_ranges):
                vec = qup[s0:s1].sum(axis=0)
                q_vecs[idx] = vec / (np.linalg.norm(vec) + 1e-12)

        scores = q_vecs @ mat.T
        preds = np.argmax(scores, axis=1)
        hits_e = {"head_ins": 0, "mid_ins": 0, "mid_sub": 0, "mid_swap": 0}
        tots_e = {"head_ins": 0, "mid_ins": 0, "mid_sub": 0, "mid_swap": 0}
        hits_d = {"en": 0, "ja": 0, "py": 0}
        tots_d = {"en": 0, "ja": 0, "py": 0}
        for qi, (gt_idx, dom, et, _) in enumerate(queries):
            ok = int(preds[qi] == gt_idx)
            per_query_hits[si, qi] = ok
            hits_e[et] += ok; tots_e[et] += 1
            hits_d[dom] += ok; tots_d[dom] += 1

        ana23_pct = ana_pair_pct = None
        if ana_dist is not None and ana_tgt is not None:
            if enc_kind == "meanpool_16b":
                dv = encode_spans_batch(ana_dist)
                tv = encode_spans_batch([x[1] for x in ana_tgt])
            else:
                ds, dr = [], []
                for d in ana_dist:
                    b = b_fn(d); s0 = len(ds)
                    for i in range(len(b) - 1): ds.append(d[b[i] : b[i + 1]])
                    dr.append((s0, len(ds)))
                dup = encode_spans_batch(ds)
                dv = np.zeros((len(ana_dist), mat.shape[1]), dtype=np.float32)
                for idx, (s0, s1) in enumerate(dr):
                    v = dup[s0:s1].sum(axis=0); dv[idx] = v / (np.linalg.norm(v) + 1e-12)
                ts, tr = [], []
                for _, t in ana_tgt:
                    b = b_fn(t); s0 = len(ts)
                    for i in range(len(b) - 1): ts.append(t[b[i] : b[i + 1]])
                    tr.append((s0, len(ts)))
                tup = encode_spans_batch(ts)
                tv = np.zeros((len(ana_tgt), mat.shape[1]), dtype=np.float32)
                for idx, (s0, s1) in enumerate(tr):
                    v = tup[s0:s1].sum(axis=0); tv[idx] = v / (np.linalg.norm(v) + 1e-12)
            # 1) 2,300-candidate EDITED-query strict Top-1 (1,200 edited queries vs 2,000 real + 300 anagram distractors)
            mat_ext = np.concatenate([mat, dv], axis=0)
            sc_ed = q_vecs @ mat_ext.T
            ah23 = 0
            for qi, (gt_idx, _, _, _) in enumerate(queries):
                row = sc_ed[qi]
                s_gt = float(row[gt_idx])
                best_other = float(max(np.max(row[:gt_idx]) if gt_idx > 0 else -2.0, np.max(row[gt_idx + 1 :]) if gt_idx + 1 < len(row) else -2.0))
                if s_gt > best_other + 1e-6:
                    ah23 += 1
            ana23_pct = 100.0 * ah23 / len(queries)
            # 2) Direct 300-pair clean-vs-anagram strict order discrimination
            sc_clean = tv @ mat_ext.T
            ah_pair = 0
            for j, (gt_idx, _) in enumerate(ana_tgt):
                if float(sc_clean[j, gt_idx]) > float(sc_clean[j, len(passages) + j]) + 1e-6:
                    ah_pair += 1
            ana_pair_pct = 100.0 * ah_pair / len(ana_tgt)

        seed_metrics.append({
            "head_ins": 100.0 * hits_e["head_ins"] / tots_e["head_ins"],
            "mid_ins": 100.0 * hits_e["mid_ins"] / tots_e["mid_ins"],
            "mid_sub": 100.0 * hits_e["mid_sub"] / tots_e["mid_sub"],
            "mid_swap": 100.0 * hits_e["mid_swap"] / tots_e["mid_swap"],
            "mean_top1": 100.0 * sum(hits_e.values()) / sum(tots_e.values()),
            "en": 100.0 * hits_d["en"] / tots_d["en"],
            "ja": 100.0 * hits_d["ja"] / tots_d["ja"],
            "py": 100.0 * hits_d["py"] / tots_d["py"],
            "ana23": ana23_pct,
            "ana_pair": ana_pair_pct,
        })

    def agg(k):
        vals = [m[k] for m in seed_metrics if m[k] is not None]
        if not vals: return None, None
        return round(float(np.mean(vals)), 2), round(float(np.std(vals, ddof=0)), 2)

    out = {
        "bytes_per_key": b_key,
        "mean_patch_bytes": round(mean_k, 2),
        "total_patches": n_p,
        "persist_key_vs_raw_x": round((n_p * b_key) / raw_b, 2) if enc_kind != "meanpool_16b" else round((len(passages) * 16) / raw_b, 2),
    }
    for k in ["head_ins", "mid_ins", "mid_sub", "mid_swap", "mean_top1", "en", "ja", "py", "ana23", "ana_pair"]:
        m, s = agg(k)
        if m is not None:
            out[f"{k}_pct"] = m
            out[f"{k}_sd"] = s
    return out, per_query_hits.mean(axis=0)


def paired_cluster_ci95(hits_a: np.ndarray, hits_b: np.ndarray, q_clusters: list[str], n_boot: int = 5000) -> dict:
    uniq = sorted(set(q_clusters))
    c_idx = {c: [] for c in uniq}
    for i, c in enumerate(q_clusters):
        c_idx[c].append(i)
    diffs = (hits_a - hits_b) * 100.0
    c_sums = np.array([diffs[c_idx[c]].sum() for c in uniq], dtype=np.float64)
    c_cnts = np.array([len(c_idx[c]) for c in uniq], dtype=np.float64)
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    return {
        "n_clusters": len(uniq),
        "mean_diff_pp": round(float(diffs.mean()), 2),
        "ci95_pp": [round(float(np.quantile(boot, 0.025)), 2), round(float(np.quantile(boot, 0.975)), 2)],
    }


def main() -> None:
    t0 = time.perf_counter()
    _, ev_docs = v06.collect_disjoint_corpora()
    axes_by_seed = {sd: v06.make_shared_axes(sd, n_ch=8) for sd in SEEDS}

    # Short 2,000 passages (48-60B)
    short_p, short_dom, short_cl = [], [], []
    for dom, n_t in [("en", 667), ("ja", 667), ("py", 666)]:
        for did, _, c in v06.extract_balanced_passages(ev_docs[dom], n_t, min_b=48, max_b=60, stride=28):
            short_p.append(c); short_dom.append(dom); short_cl.append(f"{dom}_{did}")
    rng = np.random.default_rng(42)
    q_idx = rng.choice(len(short_p), size=300, replace=False)
    short_q, short_q_cl = [], []
    for idx in q_idx:
        for et in ["head_ins", "mid_ins", "mid_sub", "mid_swap"]:
            ed, _, _ = v06.apply_strict_utf8_edit(short_p[int(idx)], et, rng)
            short_q.append((int(idx), short_dom[int(idx)], et, ed))
            short_q_cl.append(short_cl[int(idx)])
    ana_dist, ana_tgt = [], []
    for idx in q_idx:
        raw = short_p[int(idx)]
        chunks = [raw[j : j + 8] for j in range(0, len(raw), 8)]
        rev = b"".join(reversed(chunks))
        if rev == raw: rev = raw[8:] + raw[:8]
        ana_dist.append(rev); ana_tgt.append((int(idx), raw))

    # Realistic 256B RPER pages (1,200 pages across all 43 clusters)
    page_p, page_dom, page_cl = [], [], []
    for dom, n_t in [("en", 400), ("ja", 400), ("py", 400)]:
        for did, _, c in v06.extract_balanced_passages(ev_docs[dom], n_t, min_b=240, max_b=264, stride=128):
            page_p.append(c); page_dom.append(dom); page_cl.append(f"{dom}_{did}")
    rng_p = np.random.default_rng(77)
    pq_idx = rng_p.choice(len(page_p), size=200, replace=False)
    page_q, page_q_cl = [], []
    for idx in pq_idx:
        for et in ["head_ins", "mid_ins", "mid_sub", "mid_swap"]:
            ed, _, _ = v06.apply_strict_utf8_edit(page_p[int(idx)], et, rng_p)
            page_q.append((int(idx), page_dom[int(idx)], et, ed))
            page_q_cl.append(page_cl[int(idx)])

    # Non-overlapping 256B resync windows (300)
    resync_w = []
    for dom in ["en", "ja", "py"]:
        resync_w.extend([c for _, _, c in v06.extract_balanced_passages(ev_docs[dom], 100, min_b=240, max_b=264, stride=256, non_overlapping=True)])

    resync_map = {
        "utf8_heur": measure_resync(resync_w, lambda d: v06.boundaries_utf8_heuristic(d, 4, 12)),
        "utf8_macro_12_24": measure_resync(resync_w, lambda d: boundaries_utf8_macro(d, 12, 24)),
        "utf8_macro_14_28": measure_resync(resync_w, lambda d: boundaries_utf8_macro(d, 14, 28)),
        "utf8_macro_16_28": measure_resync(resync_w, lambda d: boundaries_utf8_macro(d, 16, 28)),
        "fixed_24b": measure_resync(resync_w, lambda d: v06.boundaries_fixed(d, 24)),
    }
    print("Resync:", resync_map, flush=True)

    arms = [
        ("utf8_heur_su2_16b", lambda d: v06.boundaries_utf8_heuristic(d, 4, 12), "su2_16b", 0.425),
        ("utf8_heur_su2_13b", lambda d: v06.boundaries_utf8_heuristic(d, 4, 12), "su2_13b", 0.425),
        ("utf8_heur_su2_10b", lambda d: v06.boundaries_utf8_heuristic(d, 4, 12), "su2_10b", 0.425),
        ("utf8_heur_bch2_12b", lambda d: v06.boundaries_utf8_heuristic(d, 4, 12), "bch2_12b", 0.425),
        ("utf8_heur_bch2_15b", lambda d: v06.boundaries_utf8_heuristic(d, 4, 12), "bch2_15b", 0.425),
        ("utf8_macro_12_24_su2_13b", lambda d: boundaries_utf8_macro(d, 12, 24), "su2_13b", 0.390),
        ("utf8_macro_12_24_su2_10b", lambda d: boundaries_utf8_macro(d, 12, 24), "su2_10b", 0.390),
        ("utf8_macro_12_24_bch2_12b", lambda d: boundaries_utf8_macro(d, 12, 24), "bch2_12b", 0.390),
        ("utf8_macro_14_28_su2_13b", lambda d: boundaries_utf8_macro(d, 14, 28), "su2_13b", 0.390),
        ("utf8_macro_14_28_bch2_12b", lambda d: boundaries_utf8_macro(d, 14, 28), "bch2_12b", 0.390),
        ("utf8_macro_16_28_bch2_12b", lambda d: boundaries_utf8_macro(d, 16, 28), "bch2_12b", 0.390),
        ("fixed_24b_su2_16b", lambda d: v06.boundaries_fixed(d, 24), "su2_16b", 0.425),
        ("fixed_24b_bch2_12b", lambda d: v06.boundaries_fixed(d, 24), "bch2_12b", 0.425),
        ("meanpool_16b", lambda d: v06.boundaries_fixed(d, 24), "meanpool_16b", 0.425),
    ]

    short_res, short_hits = {}, {}
    page_res, page_hits = {}, {}
    for nm, bfn, ek, th in arms:
        sr, sh = eval_arm_3seed(short_p, short_cl, short_q, ana_dist, ana_tgt, bfn, ek, th, axes_by_seed)
        pr, ph = eval_arm_3seed(page_p, page_cl, page_q, None, None, bfn, ek, th, axes_by_seed)
        short_res[nm] = sr; short_hits[nm] = sh
        page_res[nm] = pr; page_hits[nm] = ph
        print(f"  {nm:<28} | Short: {sr['persist_key_vs_raw_x']:.2f}x Top1={sr['mean_top1_pct']:.2f}% HeadI={sr['head_ins_pct']:.2f}% Ana23={sr['ana23_pct']:.2f}% Pair={sr['ana_pair_pct']:.2f}% | Page256: {pr['persist_key_vs_raw_x']:.2f}x Top1={pr['mean_top1_pct']:.2f}% HeadI={pr['head_ins_pct']:.2f}%", flush=True)

    cis_short = {
        "utf8_heur_10b - utf8_heur_16b": paired_cluster_ci95(short_hits["utf8_heur_su2_10b"], short_hits["utf8_heur_su2_16b"], short_q_cl),
        "utf8_heur_13b - utf8_heur_16b": paired_cluster_ci95(short_hits["utf8_heur_su2_13b"], short_hits["utf8_heur_su2_16b"], short_q_cl),
        "utf8_heur_bch2_15b - utf8_heur_16b": paired_cluster_ci95(short_hits["utf8_heur_bch2_15b"], short_hits["utf8_heur_su2_16b"], short_q_cl),
        "utf8_macro_12_24_su2_13b - fixed_24b_su2_16b": paired_cluster_ci95(short_hits["utf8_macro_12_24_su2_13b"], short_hits["fixed_24b_su2_16b"], short_q_cl),
        "fixed_24b_bch2_12b - fixed_24b_su2_16b": paired_cluster_ci95(short_hits["fixed_24b_bch2_12b"], short_hits["fixed_24b_su2_16b"], short_q_cl),
    }
    cis_page = {
        "utf8_macro_12_24_su2_10b - fixed_24b_su2_16b": paired_cluster_ci95(page_hits["utf8_macro_12_24_su2_10b"], page_hits["fixed_24b_su2_16b"], page_q_cl),
        "utf8_macro_12_24_bch2_12b - fixed_24b_su2_16b": paired_cluster_ci95(page_hits["utf8_macro_12_24_bch2_12b"], page_hits["fixed_24b_su2_16b"], page_q_cl),
    }

    payload = {
        "version": "v0.7",
        "seeds": SEEDS,
        "n_short_passages": len(short_p),
        "n_short_clusters": len(set(short_cl)),
        "n_page256": len(page_p),
        "n_page256_clusters": len(set(page_cl)),
        "resync_non_overlapping_300": resync_map,
        "short_2000_3seed": short_res,
        "page_256b_1200_3seed": page_res,
        "paired_cluster_ci95_short": cis_short,
        "paired_cluster_ci95_page256": cis_page,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_PATH} ({payload['runtime_sec']}s)")


if __name__ == "__main__":
    main()
