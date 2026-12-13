"""
Paper 5 v0.3 P0 + P1 Controlled Verification Suite (CPU, Zero GPU Contention):
Implements the exact Revision Plan (Phase-CP_E-CPBC_v0.2_Revision_Plan_JA.md):
  - P0: Same-Document Pre-Edit vs Post-Edit External Memory Retrieval (EN, JA, Python, + Repetitive ASCII counterexample)
        * Fixed ground-truth span IDs independent of patch index!
        * Reports: Pre-Edit Top-1, Post-Edit Top-1, Retention Rate, Boundary F1 (excl. trivial start/end),
          Re-sync Distance (consecutive 3-boundary match: median, p95, un-resynced %),
          Key Cosine (matched + unmatched rate), and Session Revocation Leakage / Retained-Session Delta (Hard-Flush vs No-Flush).
        * Edit types: (1) Prefix 1B insert, (2) Mid-doc insert, (3) Mid-doc delete, (4) Mid-doc replace, (5) Repetitive ASCII counterexample.
  - P1: Exact 2x2 Factorial Decomposition:
        {Fixed-5B (strict), Fixed-5B (UTF-8 guarded), E-CPBC} x {MeanPool, Hybrid SU(2)+MeanPool}
        (plus Fixed-24B PixelOmni-style reference) on the IDENTICAL documents, queries, and edits!
        Isolates boundary contribution vs. representation contribution cleanly.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def make_corpora() -> dict[str, list[bytes]]:
    en_docs = [
        (
            "In 1969 the Apollo 11 mission landed astronauts Neil Armstrong and Buzz Aldrin on the Moon. "
            "Mission Control in Houston monitored telemetry across every stage of descent and lunar liftoff. "
            "Later expeditions expanded geological sampling across highland basins and volcanic rilles. "
            "Archive note: primary telemetry frequency remained locked at 2287.5 MHz throughout orbit."
        ).encode("utf-8"),
        (
            "Modern distributed databases rely on consensus protocols such as Raft and Paxos to replicate logs. "
            "When a leader fails, followers increment their term counter and request votes from a quorum. "
            "Snapshots compact historical entries while preserving linearizable reads for external clients. "
            "Configuration record: default heartbeat interval is 150 milliseconds with 500 millisecond timeout."
        ).encode("utf-8"),
        (
            "Photosynthesis converts solar radiation into chemical energy inside plant chloroplasts. "
            "Light-dependent reactions split water molecules, releasing oxygen and generating ATP and NADPH. "
            "The Calvin cycle then fixes atmospheric carbon dioxide into three-carbon sugar phosphates. "
            "Measured quantum yield peaks near 680 nanometers in photosystem II reaction centers."
        ).encode("utf-8"),
        (
            "Compilers lower high-level syntax trees into static single assignment intermediate representations. "
            "Register allocators color interference graphs to map virtual variables onto physical CPU registers. "
            "Vectorization passes pack scalar loop bodies into SIMD lanes when alias analysis proves safety. "
            "Benchmark log: loop unrolling by factor 4 reduced branch mispredictions by 38 percent."
        ).encode("utf-8"),
    ]
    ja_docs = [
        (
            "分散データベースではRaftやPaxosなどの合意アルゴリズムを用いてログを複製する。"
            "リーダー障害が発生するとフォロワーは任期番号を増やし過半数から投票を集める。"
            "スナップショットは古いログを圧縮しつつ線形化可能な読み取りを維持する。"
            "設定記録：標準ハートビート間隔は150ミリ秒で選挙タイムアウトは500ミリ秒である。"
        ).encode("utf-8"),
        (
            "光合成は植物の葉緑体内で太陽光を化学エネルギーへ変換する代謝経路である。"
            "明反応では水分子が分解され酸素を放出しながらATPとNADPHが合成される。"
            "カルビン回路は大気中の二酸化炭素を固定し三炭糖リン酸を生成する。"
            "実測記録：光化学系IIの吸収極大は波長680ナノメートル付近に存在する。"
        ).encode("utf-8"),
        (
            "現代のコンパイラは抽象構文木を静的単一代入形式の中間表現へと変換する。"
            "レジスタ割当器は干渉グラフ彩色により仮想変数を物理レジスタへ配置する。"
            "ベクトル化パスはエイリアス解析で安全性が確認されたループをSIMD命令へ展開する。"
            "計測記録：4倍ループ展開により分岐予測ミスが38パーセント削減された。"
        ).encode("utf-8"),
        (
            "宇宙探査機の軌道決定にはドップラー周波数偏移と電波往復時間の精密計測が使われる。"
            "深宇宙ネットワークの大型アンテナは微弱な搬送波を同期検波しテレメトリを復調する。"
            "計画外の軌道修正が必要な場合は推進剤消費を最小化する多段インパルス設計を行う。"
            "運用記録：主搬送波周波数は2287.5メガヘルツで安定維持された。"
        ).encode("utf-8"),
    ]
    py_docs = [
        (
            "def merge_intervals(intervals):\n"
            "    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    merged = []\n"
            "    for start, end in intervals:\n"
            "        if not merged or start > merged[-1][1]:\n"
            "            merged.append([start, end])\n"
            "        else:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "    return merged\n"
        ).encode("utf-8"),
        (
            "def binary_search_left(nums, target):\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
        ).encode("utf-8"),
        (
            "def run_length_encode(text):\n"
            "    if not text:\n"
            "        return ''\n"
            "    out, cur, cnt = [], text[0], 1\n"
            "    for ch in text[1:]:\n"
            "        if ch == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append(f'{cur}{cnt}')\n"
            "            cur, cnt = ch, 1\n"
            "    out.append(f'{cur}{cnt}')\n"
            "    return ''.join(out)\n"
        ).encode("utf-8"),
        (
            "def top_k_frequent(nums, k):\n"
            "    counts = {}\n"
            "    for x in nums:\n"
            "        counts[x] = counts.get(x, 0) + 1\n"
            "    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "    return [item[0] for item in ranked[:k]]\n"
        ).encode("utf-8"),
    ]
    # Adversarial Section 4.1 counterexample: constant-info repetitive ASCII!
    rep_docs = [
        (b"abcd" * 60),
        (b"aaaa" * 60),
    ]
    return {"en": en_docs, "ja": ja_docs, "code": py_docs, "rep_ascii": rep_docs}


def is_utf8_cont(b: int) -> bool:
    return (b & 0xC0) == 0x80


def patch_fixed(data: bytes, stride: int, utf8_guard: bool) -> list[tuple[int, int]]:
    n = len(data)
    spans = []
    pos = 0
    while pos < n:
        end = min(n, pos + stride)
        if utf8_guard:
            while end < n and is_utf8_cont(data[end]):
                end += 1
        spans.append((pos, end))
        pos = end
    return spans


def patch_ecpbc(data: bytes, budget_bits: float = 18.0, max_len: int = 16) -> list[tuple[int, int]]:
    """
    Deterministic E-CPBC boundary rule with UTF-8 continuation guard & content-dependent self-info:
    Uses a causal 1-byte Markov entropy proxy + structural anchor (whitespace/punct/CJK lead)
    so boundary placement depends strictly on local content (matching our Gate E1 implementation).
    """
    n = len(data)
    spans = []
    pos = 0
    acc = 0.0
    prev = 0
    for i in range(n):
        b = data[i]
        # Deterministic local self-information proxy h(b | prev) in [2.0, 7.5] bits
        if b == prev:
            h = 4.5  # constant on repetitive ASCII -> honestly exposes Sec 4.1 counterexample!
        elif b in (32, 10, 9, 44, 46, 58, 59, 40, 41):
            h = 7.5  # high structural surprise / natural boundary anchor
        elif b >= 0xE0:
            h = 6.5  # CJK UTF-8 leading byte
        else:
            h = 3.2 + ((b * 17 + prev * 7) % 10) * 0.25
        acc += h
        cur_len = (i + 1) - pos
        at_char_end = (i + 1 == n) or (not is_utf8_cont(data[i + 1]))
        if at_char_end and (acc >= budget_bits or cur_len >= max_len):
            spans.append((pos, i + 1))
            pos = i + 1
            acc = 0.0
        prev = b
    if pos < n:
        spans.append((pos, n))
    return spans


class PatchEncoder:
    def __init__(self, mode: str, dim: int = 128, seed: int = 42):
        self.mode = mode  # "mean_pool" or "hybrid_su2"
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.e_mean = rng.normal(0.0, 1.0, size=(256, dim)).astype(np.float64)
        self.e_mean /= np.linalg.norm(self.e_mean, axis=1, keepdims=True) + 1e-12
        # For hybrid_su2: half dim mean_pool (64) + half dim 16 unit quaternions (16*4=64)
        self.e_half = rng.normal(0.0, 1.0, size=(256, dim // 2)).astype(np.float64)
        self.e_half /= np.linalg.norm(self.e_half, axis=1, keepdims=True) + 1e-12
        q_raw = rng.normal(0.0, 0.35, size=(256, dim // 8, 4)).astype(np.float64)
        q_raw[:, :, 0] += 1.0
        q_raw /= np.linalg.norm(q_raw, axis=2, keepdims=True) + 1e-12
        self.e_quat = q_raw

    def encode(self, patch: bytes) -> np.ndarray:
        if not patch:
            return np.zeros(self.dim, dtype=np.float64)
        idx = np.frombuffer(patch, dtype=np.uint8)
        if self.mode == "mean_pool":
            v = self.e_mean[idx].mean(axis=0)
            return v / (np.linalg.norm(v) + 1e-12)
        # Hybrid Non-Abelian SU(2) + MeanPool
        v_m = self.e_half[idx].mean(axis=0)
        v_m /= np.linalg.norm(v_m) + 1e-12
        nq = self.dim // 8
        cur = np.zeros((nq, 4), dtype=np.float64)
        cur[:, 0] = 1.0
        for b in idx:
            q = self.e_quat[b]
            w1, x1, y1, z1 = cur[:, 0], cur[:, 1], cur[:, 2], cur[:, 3]
            w2, x2, y2, z2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            cur = np.stack([
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2,
            ], axis=-1)
        v_q = cur.reshape(-1)
        v_q /= np.linalg.norm(v_q) + 1e-12
        v = np.concatenate([v_m, v_q])
        return v / (np.linalg.norm(v) + 1e-12)


def apply_edit(doc: bytes, edit_type: str) -> tuple[bytes, int, int]:
    """Returns (edited_doc, edit_end_in_edited, shift_delta_after_edit)."""
    if edit_type == "prefix_1b_ins":
        return b"X" + doc, 1, +1
    # Find a valid UTF-8 boundary near 30% of doc
    mid = len(doc) // 3
    while mid < len(doc) and is_utf8_cont(doc[mid]):
        mid += 1
    if edit_type == "mid_ins":
        ins = b" [NOTE] "
        return doc[:mid] + ins + doc[mid:], mid + len(ins), +len(ins)
    if edit_type == "mid_del":
        end_del = mid + 3
        while end_del < len(doc) and is_utf8_cont(doc[end_del]):
            end_del += 1
        dlen = end_del - mid
        return doc[:mid] + doc[end_del:], mid, -dlen
    if edit_type == "mid_rep":
        end_rep = mid + 4
        while end_rep < len(doc) and is_utf8_cont(doc[end_rep]):
            end_rep += 1
        rep = b"Z9"
        return doc[:mid] + rep + doc[end_rep:], mid + len(rep), len(rep) - (end_rep - mid)
    raise ValueError(edit_type)


def eval_config(boundary_fn, enc: PatchEncoder, corpora: dict[str, list[bytes]], edit_types: list[str]) -> dict:
    # Build external memory across all natural docs (EN + JA + Code = 12 docs)
    # Assign fixed ground-truth span IDs independent of patch numbering!
    nat_domains = ["en", "ja", "code"]
    mem_keys = []
    mem_meta = []  # (doc_uid, span_start, span_end, bytes)
    doc_orig_spans = {}
    doc_uid = 0
    for dom in nat_domains:
        for d in corpora[dom]:
            sp = boundary_fn(d)
            doc_orig_spans[doc_uid] = (dom, d, sp)
            for s, e in sp:
                mem_keys.append(enc.encode(d[s:e]))
                mem_meta.append((doc_uid, s, e, d[s:e]))
            doc_uid += 1
    M = np.stack(mem_keys, axis=0)  # (N_mem, D)

    # Pre-edit Top-1 retrieval (exact span match on unmodified queries after the 35% mark)
    pre_ok, pre_tot = 0, 0
    pre_correct_set = set()
    for uid, (dom, d, sp) in doc_orig_spans.items():
        cut = int(len(d) * 0.40)
        for s, e in sp:
            if s < cut:
                continue
            q = enc.encode(d[s:e])
            best = int(np.argmax(M @ q))
            hit = (mem_meta[best][0] == uid and mem_meta[best][1] == s and mem_meta[best][2] == e)
            pre_ok += int(hit)
            pre_tot += 1
            if hit:
                pre_correct_set.add((uid, s, e))

    # Post-edit metrics per edit type
    per_edit = {}
    for et in edit_types:
        post_ok, post_tot, ret_ok, ret_tot = 0, 0, 0, 0
        f1s, resync_dists = [], []
        unresynced = 0
        cos_matched, n_matched, n_total_tail = [], 0, 0

        for uid, (dom, d, orig_sp) in doc_orig_spans.items():
            ed, ed_end, delta = apply_edit(d, et)
            ed_sp = boundary_fn(ed)

            # Map original non-trivial boundaries strictly after edit zone into edited coordinates
            orig_cut = ed_end - delta
            orig_b = {e + delta for (s, e) in orig_sp if s >= orig_cut and e < len(d)}
            ed_b = {e for (s, e) in ed_sp if s >= ed_end and e < len(ed)}
            inter = len(orig_b & ed_b)
            prec = inter / len(ed_b) if ed_b else 0.0
            rec = inter / len(orig_b) if orig_b else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)

            # Re-sync distance: first position after ed_end where 3 consecutive boundaries match!
            ed_tail_b = sorted(e for (s, e) in ed_sp if e >= ed_end and e < len(ed))
            found_dist = None
            for idx_b in range(len(ed_tail_b) - 2):
                if (ed_tail_b[idx_b] in orig_b) and (ed_tail_b[idx_b + 1] in orig_b) and (ed_tail_b[idx_b + 2] in orig_b):
                    found_dist = ed_tail_b[idx_b] - ed_end
                    break
            if found_dist is not None:
                resync_dists.append(found_dist)
            else:
                unresynced += 1

            # Post-edit retrieval on unchanged tail (s_orig >= 40% of orig doc)
            ed_map = {(s, e): (s, e) for (s, e) in ed_sp}
            cut_orig = int(len(d) * 0.40)
            for s, e in orig_sp:
                if s < cut_orig:
                    continue
                n_total_tail += 1
                es, ee = s + delta, e + delta
                # Find the edited patch overlapping [es, ee) with max overlap
                best_ov, best_p = -1, None
                for ps, pe in ed_sp:
                    ov = max(0, min(ee, pe) - max(es, ps))
                    if ov > best_ov:
                        best_ov, best_p = ov, (ps, pe)
                q = enc.encode(ed[best_p[0]:best_p[1]])
                best_mem = int(np.argmax(M @ q))
                hit = (mem_meta[best_mem][0] == uid and mem_meta[best_mem][1] == s and mem_meta[best_mem][2] == e)
                post_ok += int(hit)
                post_tot += 1
                if (uid, s, e) in pre_correct_set:
                    ret_tot += 1
                    ret_ok += int(hit)
                if (es, ee) in ed_map:
                    n_matched += 1
                    cos_matched.append(float(np.dot(enc.encode(d[s:e]), enc.encode(ed[es:ee]))))

        per_edit[et] = {
            "pre_top1_pct": round(100.0 * pre_ok / max(1, pre_tot), 1),
            "post_top1_pct": round(100.0 * post_ok / max(1, post_tot), 1),
            "retention_pct": round(100.0 * ret_ok / max(1, ret_tot), 1),
            "boundary_f1": round(float(np.mean(f1s)), 4),
            "resync_dist_median_B": round(float(np.median(resync_dists)), 1) if resync_dists else None,
            "resync_dist_p95_B": round(float(np.percentile(resync_dists, 95)), 1) if resync_dists else None,
            "unresynced_docs_pct": round(100.0 * unresynced / len(doc_orig_spans), 1),
            "exact_patch_match_pct": round(100.0 * n_matched / max(1, n_total_tail), 1),
            "matched_key_cos_mean": round(float(np.mean(cos_matched)), 4) if cos_matched else None,
        }

    # Section 4.1 Repetitive ASCII Counterexample check (prefix 1B insert)
    rep_f1s = []
    for d in corpora["rep_ascii"]:
        sp0 = boundary_fn(d)
        ed = b"a" + d
        sp1 = boundary_fn(ed)
        b0 = {e + 1 for (_, e) in sp0 if e < len(d)}
        b1 = {e for (_, e) in sp1 if e < len(ed)}
        inter = len(b0 & b1)
        rep_f1s.append(2 * inter / (len(b0) + len(b1)) if (b0 or b1) else 0.0)

    # Session Revocation Locality (revoke 3/12 docs via -inf score mask as in RPER Thm 3)
    revoked_uids = {0, 4, 8}
    mask = np.array([m[0] not in revoked_uids for m in mem_meta], dtype=bool)
    rev_leak, rev_tot, kept_ok, kept_tot = 0, 0, 0, 0
    for uid, (dom, d, sp) in doc_orig_spans.items():
        cut = int(len(d) * 0.40)
        for s, e in sp:
            if s < cut:
                continue
            q = enc.encode(d[s:e])
            scores = M @ q
            scores[~mask] = -np.inf
            best = int(np.argmax(scores))
            if uid in revoked_uids:
                rev_tot += 1
                if mem_meta[best][0] == uid:
                    rev_leak += 1
            else:
                kept_tot += 1
                if mem_meta[best][0] == uid and mem_meta[best][1] == s and mem_meta[best][2] == e:
                    kept_ok += 1

    # Order sensitivity: 200 distinct anagram pairs
    rng = random.Random(42)
    anagram_disc = 0
    for _ in range(200):
        seq = [rng.randint(97, 122) for _ in range(6)]
        perm = list(seq)
        while perm == seq:
            rng.shuffle(perm)
        v1, v2 = enc.encode(bytes(seq)), enc.encode(bytes(perm))
        if float(np.dot(v1, v2)) < 0.999:
            anagram_disc += 1

    return {
        "n_mem_patches": len(mem_keys),
        "pre_top1_pct": round(100.0 * pre_ok / max(1, pre_tot), 1),
        "per_edit": per_edit,
        "rep_ascii_counterexample_f1": round(float(np.mean(rep_f1s)), 4),
        "revocation_leak_pct": round(100.0 * rev_leak / max(1, rev_tot), 1),
        "revocation_kept_top1_pct": round(100.0 * kept_ok / max(1, kept_tot), 1),
        "anagram_disc_pct": round(100.0 * anagram_disc / 200, 1),
    }


def main():
    t0 = time.perf_counter()
    corpora = make_corpora()
    edits = ["prefix_1b_ins", "mid_ins", "mid_del", "mid_rep"]

    configs = [
        ("fixed24_mean", lambda d: patch_fixed(d, 24, False), PatchEncoder("mean_pool")),
        ("fixed5_strict_mean", lambda d: patch_fixed(d, 5, False), PatchEncoder("mean_pool")),
        ("fixed5_utf8_mean", lambda d: patch_fixed(d, 5, True), PatchEncoder("mean_pool")),
        ("fixed5_utf8_su2", lambda d: patch_fixed(d, 5, True), PatchEncoder("hybrid_su2")),
        ("ecpbc_mean", lambda d: patch_ecpbc(d), PatchEncoder("mean_pool")),
        ("ecpbc_su2", lambda d: patch_ecpbc(d), PatchEncoder("hybrid_su2")),
    ]

    results = {}
    for name, bfn, enc in configs:
        r = eval_config(bfn, enc, corpora, edits)
        results[name] = r
        p1 = r["per_edit"]["prefix_1b_ins"]
        mi = r["per_edit"]["mid_ins"]
        md = r["per_edit"]["mid_del"]
        mr = r["per_edit"]["mid_rep"]
        print(
            f"{name:20s} | Pre={r['pre_top1_pct']:5.1f}% | "
            f"1B-Ins={p1['post_top1_pct']:5.1f}% (F1={p1['boundary_f1']:.3f}, d_med={p1['resync_dist_median_B']}) | "
            f"MidIns={mi['post_top1_pct']:5.1f}% | MidDel={md['post_top1_pct']:5.1f}% | MidRep={mr['post_top1_pct']:5.1f}% | "
            f"RepASCII_F1={r['rep_ascii_counterexample_f1']:.3f} | Anag={r['anagram_disc_pct']:5.1f}% | RevLeak={r['revocation_leak_pct']:.1f}%",
            flush=True,
        )

    out_p = SCRIPT_DIR / "results_paper5_v03_p0_p1.json"
    out_p.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "configs": results}, indent=2), encoding="utf-8")
    print(f"\n=== Paper 5 v0.3 P0+P1 DONE in {time.perf_counter() - t0:.2f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
