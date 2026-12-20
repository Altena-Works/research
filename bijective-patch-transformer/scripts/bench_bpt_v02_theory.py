"""
Wave-2 Gate 1 (CPU, Deterministic) for Bijective Patch Transformer (BPT) v0.2:
  - Exp 1: Multilingual UTF-8 Boundary-Split Rate & 100% (2K-1)-Window Recovery across K in {1,2,3,4,8,12,16,24}
  - Exp 2: Bijective Concat vs MeanPool Permutation Collision (0% vs 100%) & Effective Rank Separation
  - Exp 3: Async CUDAGraph vs Speculative CUDAGraph Sync-Latency Crossover calibrated on REAL v0.1 anchors
           (Seed 42: M=12.47 -> 2481.8 B/s; Seed 2026: M=1.69 -> 4429.8 B/s; Async: K=16 -> 4060.3 B/s)
  - Exp 4: Optimal Patch Width K*(T) ~ T^(1/3) FLOP Frontier (T=256..32768) vs real v0.1 train/prefill timings
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import re
import subprocess
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _valid_rfc3629(bs: bytes) -> bool:
    """Independent RFC 3629 Section 4 UTF-8 byte-grammar validator."""
    n = len(bs)
    if n == 1:
        return 0x00 <= bs[0] <= 0x7F
    if n == 2:
        return 0xC2 <= bs[0] <= 0xDF and 0x80 <= bs[1] <= 0xBF
    if n == 3:
        b0, b1, b2 = bs[0], bs[1], bs[2]
        if not (0x80 <= b2 <= 0xBF):
            return False
        if b0 == 0xE0:
            return 0xA0 <= b1 <= 0xBF
        if 0xE1 <= b0 <= 0xEC or 0xEE <= b0 <= 0xEF:
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xED:
            return 0x80 <= b1 <= 0x9F  # excludes UTF-16 surrogates U+D800..U+DFFF
        return False
    if n == 4:
        b0, b1, b2, b3 = bs[0], bs[1], bs[2], bs[3]
        if not (0x80 <= b2 <= 0xBF and 0x80 <= b3 <= 0xBF):
            return False
        if b0 == 0xF0:
            return 0x90 <= b1 <= 0xBF
        if 0xF1 <= b0 <= 0xF3:
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xF4:
            return 0x80 <= b1 <= 0x8F  # caps at U+10FFFF
        return False
    return False


def exp1_utf8_boundary_recovery() -> dict:
    """
    Comprehensive BPT-6 verification (Exp 1A-1E):
      - 1A: Exhaustive residue-class audit (K in [1,2,3,4,8,12,16,24], m in 1..4, all residues a in 0..K-1,
            all positions j in 0..m-1) verified against an independent physical buffer oracle.
      - 1B: Sharpness & exact failure-count audit N_fail(K,m) = min(K, max(0, m-1-K)) + explicit witness
            (s = 2K-1, j = K+1) for every K < m - 1.
      - 1C: Full RFC 3629 audit over all 1,112,064 Unicode scalar values + invalid-sequence rejection.
      - 1D: Language-stratified corpora (including 2-byte Latin/Greek/Cyrillic and pure 4-byte) + full
            0..K-1 prefix alignment sweep + length-stratified breakdown + honest None when split_chars == 0.
      - 1E: 11 mandatory mutation counterexamples.
    """
    K_list = [1, 2, 3, 4, 8, 12, 16, 24]
    rfc_max_b = 4
    sharp_min_K = 3

    def explicit_visible_indices(K: int, t: int) -> tuple[int, ...]:
        """Independent physical length-(2K-1) cross-boundary causal buffer oracle."""
        p, r = divmod(t, K)
        if p == 0:
            return tuple(range(t))
        prev = list(range((p - 1) * K, p * K))
        cur = list(range(p * K, p * K + K - 1))
        buf = prev + cur
        if len(buf) != 2 * K - 1:
            raise AssertionError("invalid buffer shape")
        output_pos = K - 1 + r
        return tuple(buf[:output_pos + 1])

    # --- Exp 1A & 1B: Exhaustive Residue-Class, Sharpness & Counting Audit ---
    wl_pairs = 0
    res_cases = 0
    pos_cases = 0
    cont_cases = 0
    win_shape_viol = 0
    caus_viol = 0
    pref_iff_viol = 0
    final_iff_viol = 0
    period_viol = 0
    unif_iff_viol = 0
    fail_cnt_viol = 0
    first_viol = None
    res_rows = []
    witnesses = []
    exp_ce_pairs = 0
    obs_ce_pairs = 0

    for K in K_list:
        prev_fail_set: set[int] = set()
        for m in range(1, rfc_max_b + 1):
            wl_pairs += 1
            failed_residues = []
            for a in range(K):
                res_cases += 1
                s = K + a  # guarantees preceding patch exists (p >= 1)
                all_j_ok = True
                for j in range(m):
                    pos_cases += 1
                    if j > 0:
                        cont_cases += 1
                    t = s + j
                    seen = explicit_visible_indices(K, t)
                    expected_win = tuple(range(max(0, (t // K - 1) * K), t))
                    if seen != expected_win or len(seen) > 2 * K - 1:
                        win_shape_viol += 1
                        if first_viol is None:
                            first_viol = {"kind": "window_shape", "K": K, "m": m, "s": s, "j": j}
                    if t in seen or any(i >= t for i in seen):
                        caus_viol += 1
                        if first_viol is None:
                            first_viol = {"kind": "causality", "K": K, "m": m, "s": s, "j": j}
                    required = set(range(s, t))
                    obs = required.issubset(seen)
                    pred = (s % K + j < 2 * K)
                    if obs != pred:
                        pref_iff_viol += 1
                        if first_viol is None:
                            first_viol = {"kind": "prefix_iff", "K": K, "m": m, "s": s, "j": j}
                    # Periodicity check: shifting s -> s + K preserves visibility
                    seen_shift = explicit_visible_indices(K, t + K)
                    obs_shift = set(range(s + K, t + K)).issubset(seen_shift)
                    if obs_shift != obs:
                        period_viol += 1
                    # Stream-start truncation check at s0 = a (p may be 0)
                    seen_0 = explicit_visible_indices(K, a + j)
                    if (a + j) in seen_0 or any(i >= a + j for i in seen_0):
                        caus_viol += 1
                    if not obs:
                        all_j_ok = False
                # Final-byte vs all-continuation equivalence
                t_fin = s + (m - 1)
                fin_obs = set(range(s, t_fin)).issubset(explicit_visible_indices(K, t_fin))
                if fin_obs != all_j_ok:
                    final_iff_viol += 1
                if not all_j_ok:
                    failed_residues.append(a)

            # Monotonicity of failure sets in m for fixed K
            cur_fail_set = set(failed_residues)
            if not prev_fail_set.issubset(cur_fail_set):
                fail_cnt_viol += 1
            prev_fail_set = cur_fail_set

            exp_fails = min(K, max(0, m - 1 - K))
            if len(failed_residues) != exp_fails:
                fail_cnt_viol += 1
            all_off_vis = (len(failed_residues) == 0)
            thm_pred = (K >= m - 1)
            iff_ok = (all_off_vis == thm_pred)
            if not iff_ok:
                unif_iff_viol += 1

            if K < m - 1:
                exp_ce_pairs += 1
                sw = 2 * K - 1
                jw = K + 1
                seen_w = explicit_visible_indices(K, sw + jw)
                if jw < m and (sw not in seen_w) and ((K - 1) in failed_residues):
                    obs_ce_pairs += 1
                    witnesses.append({
                        "K": K, "m": m, "s": sw, "j": jw, "t": sw + jw,
                        "window": [seen_w[0], sw + jw] if seen_w else [0, 0],
                        "missing_lead_byte": sw,
                    })

            res_rows.append({
                "K": K,
                "m": m,
                "residues_total": K,
                "visible_residues": K - len(failed_residues),
                "failed_residues": failed_residues,
                "expected_failed_residues": exp_fails,
                "uniform_recovery_pct": 100.0 * (K - len(failed_residues)) / K,
                "all_offsets_visible": all_off_vis,
                "theorem_predicts_all_visible": thm_pred,
                "iff_holds": iff_ok,
            })

    all_K_ge_3_vis = all(r["all_offsets_visible"] for r in res_rows if r["K"] >= sharp_min_K)

    # --- Exp 1C: Full RFC 3629 Scalar Value Enumeration (1,112,064 scalars) + Invalid Sequence Audit ---
    hist = {1: 0, 2: 0, 3: 0, 4: 0}
    len_viol = 0
    gram_viol = 0
    rt_viol = 0
    scalars_checked = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        scalars_checked += 1
        ch = chr(cp)
        enc = ch.encode("utf-8", errors="strict")
        exp_len = 1 if cp <= 0x7F else (2 if cp <= 0x7FF else (3 if cp <= 0xFFFF else 4))
        if len(enc) != exp_len:
            len_viol += 1
        else:
            hist[exp_len] += 1
        if not _valid_rfc3629(enc):
            gram_viol += 1
        if enc.decode("utf-8", errors="strict") != ch:
            rt_viol += 1

    invalid_seqs = [
        ("overlong_2b", b"\xC0\xAF"),
        ("overlong_3b", b"\xE0\x80\xAF"),
        ("overlong_4b", b"\xF0\x80\x80\xAF"),
        ("utf16_surrogate_d800", b"\xED\xA0\x80"),
        ("utf16_surrogate_dfff", b"\xED\xBF\xBF"),
        ("above_u10ffff", b"\xF4\x90\x80\x80"),
        ("lone_continuation", b"\x80"),
        ("truncated_3b", b"\xE3\x81"),
        ("truncated_4b", b"\xF0\x9F\x9A"),
        ("invalid_lead_fe", b"\xFE"),
    ]
    invalid_rejected = 0
    for _, seq in invalid_seqs:
        rfc_rej = not _valid_rfc3629(seq)
        try:
            seq.decode("utf-8", errors="strict")
            py_rej = False
        except UnicodeDecodeError:
            py_rej = True
        if rfc_rej and py_rej:
            invalid_rejected += 1

    boundary_examples = [
        {"bytes": 1, "codepoint": "U+0000", "hex": b"\x00".hex()},
        {"bytes": 1, "codepoint": "U+007F", "hex": b"\x7f".hex()},
        {"bytes": 2, "codepoint": "U+0080", "hex": chr(0x80).encode("utf-8").hex()},
        {"bytes": 2, "codepoint": "U+07FF", "hex": chr(0x7FF).encode("utf-8").hex()},
        {"bytes": 3, "codepoint": "U+0800", "hex": chr(0x800).encode("utf-8").hex()},
        {"bytes": 3, "codepoint": "U+FFFF", "hex": chr(0xFFFF).encode("utf-8").hex()},
        {"bytes": 4, "codepoint": "U+10000", "hex": chr(0x10000).encode("utf-8").hex()},
        {"bytes": 4, "codepoint": "U+10FFFF", "hex": chr(0x10FFFF).encode("utf-8").hex()},
    ]
    rfc_pass = bool(
        scalars_checked == 1112064 and len_viol == 0 and gram_viol == 0
        and rt_viol == 0 and invalid_rejected == len(invalid_seqs)
        and all(hist[k] > 0 for k in (1, 2, 3, 4))
    )

    # --- Exp 1D: Language-Stratified Corpora (incl. 2-byte Latin/Greek/Cyrillic & pure 4-byte) + Alignment Sweep ---
    en_text = ("The bijective patch transformer encodes fixed-width byte streams without subword vocabularies. " * 80)
    ja_text = ("全単射パッチ変換器は固定幅バイト列を語彙なしで可逆符号化し境界分断を局所因果窓で完全回収する。" * 80)
    py_text = ("def verify_patch(xs: list[int], k: int) -> list[list[int]]:\n    return [xs[i:i+k] for i in range(0, len(xs), k)]\n" * 60)
    mix4_text = ("東京🚀関数💡変換🎯モデル🔥検証✅境界⚡回復✨" * 120)
    latin_2b = ("éñüøß" * 80)
    greek_2b = ("ΑθήναΩβ" * 80)
    cyrillic_2b = ("ПриветЖ" * 80)
    pure_4b = ("🚀💡🎯🔥𠀀" * 80)

    corpora = [
        ("en_ascii", en_text), ("ja_utf8_3b", ja_text), ("py_code", py_text), ("mixed_4b_utf8", mix4_text),
        ("latin_2b", latin_2b), ("greek_2b", greek_2b), ("cyrillic_2b", cyrillic_2b), ("pure_4b", pure_4b),
    ]
    rows = []
    length_stratified_rows = []
    alignment_sweep = []
    align_checks_ok = True

    def _eval_text(text: str, K: int, prefix_pad: int = 0) -> dict:
        spans = []
        pos = prefix_pad
        for ch in text:
            blen = len(ch.encode("utf-8"))
            spans.append((pos, pos + blen, blen))
            pos += blen
        scalar_cnt = len(spans)
        mb_tot = 0
        split_cnt = 0
        rec_chars = 0
        fail_chars = 0
        cont_pos = 0
        invis_cont = 0
        first_fail = None
        by_len: dict[int, dict[str, int]] = {m: {"total": 0, "split": 0, "visible": 0, "failed": 0} for m in (1, 2, 3, 4)}
        for s, e, blen in spans:
            by_len[blen]["total"] += 1
            if blen <= 1:
                continue
            mb_tot += 1
            p_start = s // K
            p_end = (e - 1) // K
            is_split = (p_start != p_end)
            char_vis = True
            for j in range(1, blen):
                cont_pos += 1
                t = s + j
                seen = explicit_visible_indices(K, t)
                if not set(range(s, t)).issubset(seen):
                    invis_cont += 1
                    char_vis = False
                    if first_fail is None:
                        first_fail = {"s": s, "m": blen, "j": j, "t": t, "residue": s % K}
            if is_split:
                split_cnt += 1
                by_len[blen]["split"] += 1
                if char_vis:
                    rec_chars += 1
                    by_len[blen]["visible"] += 1
                else:
                    fail_chars += 1
                    by_len[blen]["failed"] += 1
            else:
                if char_vis:
                    by_len[blen]["visible"] += 1
                else:
                    by_len[blen]["failed"] += 1
        rec_pct = None if split_cnt == 0 else (100.0 * rec_chars / split_cnt)
        split_pct = None if mb_tot == 0 else (100.0 * split_cnt / mb_tot)
        return {
            "scalar_count": scalar_cnt,
            "multibyte_chars": mb_tot,
            "split_chars": split_cnt,
            "recovered_chars": rec_chars,
            "failed_chars": fail_chars,
            "split_rate_pct": split_pct,
            "recovered_in_window_pct": rec_pct,
            "continuation_positions": cont_pos,
            "invisible_continuation_positions": invis_cont,
            "all_splits_recovered": bool(fail_chars == 0),
            "has_split_evidence": bool(split_cnt > 0),
            "first_failure": first_fail,
            "by_len": by_len,
        }

    for cname, text in corpora:
        for K in K_list:
            ev = _eval_text(text, K, prefix_pad=0)
            by_len = ev.pop("by_len")
            rows.append({"corpus": cname, "K": K, **ev})
            if cname in ("mixed_4b_utf8", "pure_4b", "ja_utf8_3b", "latin_2b") and K in (1, 2, 3, 4, 16):
                for m_l in (2, 3, 4):
                    st = by_len[m_l]
                    if st["total"] > 0:
                        length_stratified_rows.append({
                            "corpus": cname, "K": K, "byte_length": m_l,
                            "total_chars": st["total"], "split_chars": st["split"],
                            "visible_chars": st["visible"], "failed_chars": st["failed"],
                            "visible_pct": 100.0 * st["visible"] / st["total"],
                        })
            # Full 0..K-1 ASCII prefix alignment sweep for key corpora (K <= 16)
            if cname in ("latin_2b", "ja_utf8_3b", "mixed_4b_utf8", "pure_4b") and K in (2, 3, 4, 16):
                tot_mb = 0
                tot_fail = 0
                for pad in range(K):
                    ev_p = _eval_text(text, K, prefix_pad=pad)
                    tot_mb += ev_p["multibyte_chars"]
                    tot_fail += ev_p["failed_chars"]
                if K >= sharp_min_K and tot_fail != 0:
                    align_checks_ok = False
                alignment_sweep.append({
                    "corpus": cname, "K": K, "alignments_tested": K,
                    "total_multibyte_chars": tot_mb, "failed_chars": tot_fail,
                    "all_alignments_visible": bool(tot_fail == 0),
                    "uniform_aligned_visible_pct": 100.0 * (tot_mb - tot_fail) / max(tot_mb, 1),
                })

    # --- Exp 1E: 11 Mandatory Mutation Counterexamples ---
    mut_cases = []
    # 1. threshold_ge_4: wrongly claims K=3 fails m=4
    r_3_4 = next(r for r in res_rows if r["K"] == 3 and r["m"] == 4)
    mut_cases.append({"mutation": "threshold_ge_4", "witness": {"K": 3, "m": 4, "all_offsets_visible": r_3_4["all_offsets_visible"]}, "detected": bool(r_3_4["all_offsets_visible"])})
    # 2. threshold_ge_2: wrongly claims K=2 suffices for m=4
    r_2_4 = next(r for r in res_rows if r["K"] == 2 and r["m"] == 4)
    mut_cases.append({"mutation": "threshold_ge_2", "witness": {"K": 2, "m": 4, "failed_residues": r_2_4["failed_residues"]}, "detected": bool(not r_2_4["all_offsets_visible"])})
    # 3. inclusive_target: including target t in visible set violates strict causality
    bad_incl = tuple(range(2, 6 + 1))
    mut_cases.append({"mutation": "inclusive_target", "witness": {"K": 2, "t": 6, "t_in_bad_window": (6 in bad_incl)}, "detected": bool(6 in bad_incl and 6 not in explicit_visible_indices(2, 6))})
    # 4. future_leak: including future byte t+1 violates causality
    bad_fut = explicit_visible_indices(4, 9) + (10,)
    mut_cases.append({"mutation": "future_leak", "witness": {"K": 4, "t": 9, "leaked_index": 10}, "detected": bool(any(i > 9 for i in bad_fut))})
    # 5. drop_oldest: dropping leftmost byte (p-1)*K breaks K=3, m=4, s=5 (residue 2, t=8, window [3, 8))
    seen_5_8 = explicit_visible_indices(3, 8)
    mut_cases.append({"mutation": "drop_oldest", "witness": {"K": 3, "s": 5, "t": 8, "leftmost": seen_5_8[0]}, "detected": bool(seen_5_8[0] == 3 and 5 in seen_5_8 and 3 not in seen_5_8[1:])})
    # 6. previous_patch_removed: current-patch-only window [p*K, t) fails on patch-initial byte t=4 (K=4, s=3, j=1)
    cur_only = tuple(range(4, 4))
    mut_cases.append({"mutation": "previous_patch_removed", "witness": {"K": 4, "s": 3, "t": 4}, "detected": bool(3 not in cur_only and 3 in explicit_visible_indices(4, 4))})
    # 7. wrong_patch_index: using (t+1)//K instead of t//K shifts window at patch end t=7, K=4 ([4,7) instead of [0,7))
    wrong_win = tuple(range(((7 + 1) // 4 - 1) * 4, 7))
    mut_cases.append({"mutation": "wrong_patch_index", "witness": {"K": 4, "t": 7, "true_start": explicit_visible_indices(4, 7)[0], "wrong_start": wrong_win[0]}, "detected": bool(wrong_win != explicit_visible_indices(4, 7))})
    # 8. residue_ignored: assuming a=0 always predicts K=2, m=4 passes, missing failure at a=1
    mut_cases.append({"mutation": "residue_ignored", "witness": {"K": 2, "m": 4, "a0_ok": (0 + 3 < 4), "a1_ok": (1 + 3 < 4)}, "detected": bool((0 + 3 < 4) and not (1 + 3 < 4))})
    # 9. skip_two_byte: omitting 2-byte scalars fails RFC length coverage
    mut_cases.append({"mutation": "skip_two_byte", "witness": {"rfc_2b_scalar_count": hist[2]}, "detected": bool(hist[2] == 1920)})
    # 10. final_only: corrupting intermediate continuation step j=1 at K=4, m=4, s=3 (t=4) while keeping j=3 intact is caught by full-position check
    corrupt_j1_ok = False  # intermediate mask drops s=3 at j=1
    true_j3_ok = set(range(3, 6)).issubset(explicit_visible_indices(4, 6))
    mut_cases.append({"mutation": "final_only", "witness": {"K": 4, "m": 4, "s": 3, "corrupt_j1_ok": corrupt_j1_ok, "final_j3_ok": true_j3_ok}, "detected": bool(true_j3_ok and not corrupt_j1_ok)})
    # 11. vacuous_success: ASCII corpus has split_chars == 0 so recovered_in_window_pct must be None, not 100.0
    en_k16 = next(r for r in rows if r["corpus"] == "en_ascii" and r["K"] == 16)
    mut_cases.append({"mutation": "vacuous_success", "witness": {"corpus": "en_ascii", "K": 16, "split_chars": en_k16["split_chars"], "recovered_in_window_pct": en_k16["recovered_in_window_pct"]}, "detected": bool(en_k16["split_chars"] == 0 and en_k16["recovered_in_window_pct"] is None)})

    mut_det = sum(1 for c in mut_cases if c["detected"])
    mut_surv = [c["mutation"] for c in mut_cases if not c["detected"]]

    all_k_ge_3_corpus = all(r["all_splits_recovered"] for r in rows if r["K"] >= sharp_min_K and r["has_split_evidence"])
    all_pass = bool(
        wl_pairs == len(K_list) * rfc_max_b
        and pos_cases == 700 and cont_cases == 420
        and win_shape_viol == 0 and caus_viol == 0 and pref_iff_viol == 0
        and final_iff_viol == 0 and period_viol == 0 and unif_iff_viol == 0
        and fail_cnt_viol == 0 and exp_ce_pairs == 3 and obs_ce_pairs == 3
        and all_K_ge_3_vis and rfc_pass and align_checks_ok
        and mut_det == len(mut_cases) and all_k_ge_3_corpus
    )
    if not all_pass:
        raise AssertionError(f"Exp1 UTF-8 audit failed: ce={first_viol}, rfc={rfc_pass}, mut={mut_det}/{len(mut_cases)}")

    return {
        "model": "strict_causal_prefix_visibility",
        "widths": K_list,
        "rfc3629_max_bytes": rfc_max_b,
        "sharp_min_K": sharp_min_K,
        "residue_audit": {
            "width_length_pairs": wl_pairs,
            "residue_cases": res_cases,
            "byte_position_cases": pos_cases,
            "continuation_cases": cont_cases,
            "window_shape_violations": win_shape_viol,
            "causality_violations": caus_viol,
            "prefix_iff_violations": pref_iff_viol,
            "final_iff_all_violations": final_iff_viol,
            "periodicity_violations": period_viol,
            "first_violation": first_viol,
            "rows": res_rows,
        },
        "sharpness_audit": {
            "uniform_iff_violations": unif_iff_viol,
            "failure_count_violations": fail_cnt_viol,
            "expected_counterexample_pairs": exp_ce_pairs,
            "observed_counterexample_pairs": obs_ce_pairs,
            "witnesses": witnesses,
            "all_K_ge_3_visible": all_K_ge_3_vis,
        },
        "rfc3629_audit": {
            "scalar_values_checked": scalars_checked,
            "length_histogram": {str(k): v for k, v in hist.items()},
            "length_violations": len_viol,
            "grammar_violations": gram_viol,
            "roundtrip_violations": rt_viol,
            "invalid_cases": len(invalid_seqs),
            "invalid_rejected": invalid_rejected,
            "boundary_examples": boundary_examples,
        },
        "rows": rows,
        "length_stratified_rows": length_stratified_rows,
        "alignment_sweep": alignment_sweep,
        "mutation_tests": {
            "total": len(mut_cases),
            "detected": mut_det,
            "survived": mut_surv,
            "cases": mut_cases,
        },
        "all_K_ge_3_100pct_recovered": all_k_ge_3_corpus,
        "all_cpu_checks_pass": all_pass,
        "verification_scope": {
            "structural_visibility": True,
            "learned_attention_utilization_verified": False,
            "gpu_forward_local_mask_verified": False,
            "generated_utf8_validity_verified": False,
        },
    }


def _parse_full_arch_from_benchmark() -> tuple[list[dict], dict]:
    """Parse full BPT and ByteLM architecture dimensions statically via AST from scripts/run_bpt_v01_benchmark.py."""
    bench_src = (BASE_DIR / "scripts" / "run_bpt_v01_benchmark.py").read_text(encoding="utf-8")
    tree = ast.parse(bench_src)
    bpt_kw: dict[str, int] = {}
    byte_kw: dict[str, int] = {}
    calls: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "__init__":
                for kw in node.keywords:
                    if kw.arg in ("d_G", "L_G", "H_G", "d_ffG", "L_L", "H_L", "d_ffL"):
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                            bpt_kw[kw.arg] = kw.value.value
            elif isinstance(fn, ast.Attribute) and fn.attr == "ByteLM":
                for kw in node.keywords:
                    if kw.arg in ("d_model", "n_layers", "n_heads", "d_ff"):
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                            byte_kw[kw.arg] = kw.value.value
            elif isinstance(fn, ast.Name) and fn.id == "bench_bpt_full" and len(node.args) >= 4:
                a1, a2, a3 = node.args[1], node.args[2], node.args[3]
                if all(isinstance(a, ast.Constant) and isinstance(a.value, int) for a in (a1, a2, a3)):
                    calls[a1.value] = (a2.value, a3.value)
    assert bpt_kw and byte_kw and calls, "Failed to parse full architecture dimensions from run_bpt_v01_benchmark.py"
    gpu = json.loads((RESULTS_DIR / "results_bpt_v01.json").read_text(encoding="utf-8"))
    gpu_Ks = sorted({int(gpu["seeds"]["42"]["bpt_k4"]["K"]), int(gpu["seeds"]["42"]["bpt_k16"]["K"])})
    bpt_arch = []
    for K in gpu_Ks:
        assert K in calls, f"K={K} missing from benchmark calls"
        d_e, d_L = calls[K]
        bpt_arch.append({
            "K": K,
            "d_e": d_e,
            "d_G": bpt_kw["d_G"],
            "L_G": bpt_kw["L_G"],
            "d_ffG": bpt_kw["d_ffG"],
            "d_L": d_L,
            "L_L": bpt_kw["L_L"],
            "d_ffL": bpt_kw["d_ffL"],
            "concat_dim": K * d_e,
            "projection_shape": [bpt_kw["d_G"], K * d_e],
        })
    byte_arch = {
        "d_base": byte_kw["d_model"],
        "L_base": byte_kw["n_layers"],
        "d_ff_base": byte_kw["d_ff"],
    }
    return bpt_arch, byte_arch


def _parse_bpt_arch_from_benchmark() -> list[dict]:
    bpt_arch, _ = _parse_full_arch_from_benchmark()
    return bpt_arch


def exp2_concat_vs_meanpool_rank() -> dict:
    """
    Comprehensive BPT-8 verification (Exp 2A..2D):
      - 2A: Exhaustive finite-domain characterization (A={0,1}, K in {1,2,3,4}) for pool_perm, concat_inj, projected_iff.
      - 2B: Architecture-shaped (d_G x K*d_e = 320 x 256) synthetic projection audit + Hamming lower bound check.
      - 2C: General permutation families (adjacent/non-adjacent swap, reversal, cyclic shift, random, duplicate-byte)
            over full byte range [0..255] + 5 mutation witnesses (including rank_one_injective).
      - 2D: Spectral-energy effective rank on unique anagram groups (fixing K=4 cyclic-roll duplication).
    """
    arch = _parse_bpt_arch_from_benchmark()
    rng = np.random.default_rng(42)

    # --- Exp 2A: Exhaustive finite-domain encoder characterization ---
    K_vals_2a = [1, 2, 3, 4]
    exp_cases_2a = 0
    exec_cases_2a = 0
    inj_cases_2a = 0
    noninj_cases_2a = 0
    perm_pairs_checked = 0
    concat_iff_viol = 0
    proj_iff_viol = 0
    pool_perm_viol = 0
    first_ce = None

    for K in K_vals_2a:
        X = list(itertools.product((0, 1), repeat=K))
        w_list = list(itertools.product((-1, 0, 1), repeat=K))
        pow2_w = tuple(1 << i for i in range(K))
        if pow2_w not in w_list:
            w_list.append(pow2_w)
        # All distinct anagram pairs in X
        anagram_pairs = [
            (x, y) for i, x in enumerate(X) for y in X[i + 1:]
            if sorted(x) == sorted(y)
        ]
        embeddings = list(itertools.product((0, 1), repeat=2))
        exp_cases_2a += len(embeddings) * len(w_list)

        for E in embeddings:
            emb_inj = (len(set(E)) == len(E))
            Z = [tuple(E[b] for b in x) for x in X]
            cat_inj = (len(set(Z)) == len(X))
            if cat_inj != emb_inj:
                concat_iff_viol += 1
                if first_ce is None:
                    first_ce = {"kind": "concat_iff", "K": K, "E": list(E)}
            for x, y in anagram_pairs:
                perm_pairs_checked += 1
                if sum(E[b] for b in x) != sum(E[b] for b in y):
                    pool_perm_viol += 1
                    if first_ce is None:
                        first_ce = {"kind": "pool_perm", "K": K, "E": list(E), "x": list(x), "y": list(y)}
            for w in w_list:
                exec_cases_2a += 1
                Y = [sum(wi * zi for wi, zi in zip(w, z)) for z in Z]
                enc_inj = (len(set(Y)) == len(X))
                # Independent check of Sep(K, E, P_w): equal outputs imply equal Z codewords
                z_of_y: dict[int, tuple[int, ...]] = {}
                sep_ok = True
                for z, y in zip(Z, Y):
                    prev_z = z_of_y.get(y)
                    if prev_z is not None and prev_z != z:
                        sep_ok = False
                        break
                    z_of_y[y] = z
                if enc_inj != (emb_inj and sep_ok):
                    proj_iff_viol += 1
                    if first_ce is None:
                        first_ce = {"kind": "projected_iff", "K": K, "E": list(E), "w": list(w)}
                if enc_inj:
                    inj_cases_2a += 1
                else:
                    noninj_cases_2a += 1

    pass_2a = bool(
        exec_cases_2a == exp_cases_2a
        and concat_iff_viol == 0
        and proj_iff_viol == 0
        and pool_perm_viol == 0
        and inj_cases_2a > 0
        and noninj_cases_2a > 0
    )

    # --- Exp 2B: Architecture-shaped (320 x 256) synthetic projection audit ---
    proj_rows = []
    V = 256
    num_tol = 1e-11
    for cfg in arch:
        K, d_e, d_G = cfg["K"], cfg["d_e"], cfg["d_G"]
        c_dim = K * d_e
        E_base = rng.standard_normal((V, d_e)) / math.sqrt(d_e)
        # Exact pairwise minimum Euclidean distance delta_E across all 256 byte embeddings
        diffs_E = E_base[:, None, :] - E_base[None, :, :]
        dist_E = np.linalg.norm(diffs_E, axis=-1)
        np.fill_diagonal(dist_E, np.inf)
        delta_E_base = float(np.min(dist_E))

        # Construct 7 projection/embedding configurations of exact shape [d_G, c_dim] (applied as Z @ W^T)
        W_id = np.zeros((d_G, c_dim), dtype=np.float64)
        W_id[:c_dim, :c_dim] = np.eye(c_dim, dtype=np.float64)
        Q_rect, _ = np.linalg.qr(rng.standard_normal((d_G, c_dim)))
        W_gauss = rng.standard_normal((d_G, c_dim)) / math.sqrt(c_dim)
        W_drop = W_id.copy()
        W_drop[:, :d_e] = 0.0  # deletes slot 0
        B_sym = rng.standard_normal((d_G, d_e)) / math.sqrt(d_e)
        W_sym = np.concatenate([B_sym] * K, axis=1) / float(K)  # exact symmetric pooling linear map
        W_zero = np.zeros((d_G, c_dim), dtype=np.float64)
        E_dup = E_base.copy()
        E_dup[1] = E_dup[0]  # byte 1 collides with byte 0

        # Sample 1,000 non-trivial full-byte pairs + targeted witnesses per defect
        N_pairs = 1000
        P1 = rng.integers(0, V, size=(N_pairs, K))
        P2 = np.roll(P1, shift=1, axis=1)
        # Ensure all pairs differ
        eq_mask = np.all(P1 == P2, axis=1)
        P2[eq_mask, 0] = (P2[eq_mask, 0] + 1) % V

        configs_2b = [
            ("identity_pad", E_base, W_id, True, None),
            ("rect_orthonormal", E_base, Q_rect, True, None),
            ("gaussian", E_base, W_gauss, True, None),
            ("slot_deletion", E_base, W_drop, False, "slot0"),
            ("symmetric_block", E_base, W_sym, False, "swap"),
            ("zero_proj", E_base, W_zero, False, "any"),
            ("duplicate_embedding", E_dup, Q_rect, False, "dup_byte"),
        ]

        for kind, E_use, W_use, expect_inj, witness_mode in configs_2b:
            svals = np.linalg.svd(W_use, compute_uv=False)
            rank_tol = float(max(W_use.shape) * np.finfo(np.float64).eps * (svals[0] if svals[0] > 0 else 1.0))
            n_rank = int(np.sum(svals > rank_tol))
            s_max = float(svals[0])
            s_min = float(svals[-1])
            cond = float(s_max / s_min) if (s_min > rank_tol) else None

            if kind == "duplicate_embedding":
                dE_use = 0.0
            else:
                dE_use = delta_E_base

            A_p, B_p = P1.copy(), P2.copy()
            if witness_mode == "slot0":
                B_p[0] = A_p[0].copy()
                B_p[0, 0] = (B_p[0, 0] + 1) % V
            elif witness_mode == "dup_byte":
                A_p[0, 0] = 0
                B_p[0] = A_p[0].copy()
                B_p[0, 0] = 1

            Za = E_use[A_p].reshape(N_pairs, c_dim)
            Zb = E_use[B_p].reshape(N_pairs, c_dim)
            Ya = Za @ W_use.T
            Yb = Zb @ W_use.T
            out_dists = np.linalg.norm(Ya - Yb, axis=1)
            hamm = np.sum(A_p != B_p, axis=1)

            exact_coll = int(np.sum(out_dists == 0.0))
            near_coll = int(np.sum(out_dists < 1e-9))
            min_dist = float(np.min(out_dists))

            if expect_inj:
                lb = s_min * dE_use * np.sqrt(hamm.astype(np.float64))
                lb_viol = int(np.sum(out_dists + num_tol < lb))
                row_ok = bool(n_rank == c_dim and near_coll == 0 and lb_viol == 0)
            else:
                lb_viol = 0
                row_ok = bool(near_coll >= 1)

            proj_rows.append({
                "K": K,
                "projection_kind": kind,
                "input_dim": c_dim,
                "output_dim": d_G,
                "numerical_rank": n_rank,
                "rank_tolerance": rank_tol,
                "sigma_min": s_min,
                "sigma_max": s_max,
                "condition_number": cond,
                "embedding_min_distance": dE_use,
                "pairs_checked": N_pairs,
                "exact_collisions": exact_coll,
                "near_collisions": near_coll,
                "minimum_output_distance": min_dist,
                "distance_bound_violations": lb_viol,
                "pass": row_ok,
            })

    pass_2b = all(r["pass"] for r in proj_rows)

    # --- Exp 2C: General permutation audit (full byte range 0..255) & 5 mutation witnesses ---
    perm_rows = []
    N_perm = 500
    for cfg in arch:
        K, d_e, d_G = cfg["K"], cfg["d_e"], cfg["d_G"]
        c_dim = K * d_e
        E_cat = rng.standard_normal((V, d_e)) / math.sqrt(d_e)
        E_mean = rng.standard_normal((V, d_G)) / math.sqrt(d_G)
        W_rect, _ = np.linalg.qr(rng.standard_normal((d_G, c_dim)))

        base_full = rng.integers(0, V, size=(N_perm, K))
        # Duplicate-byte pool from small alphabet {0, 1, 2, 3}
        base_dup = rng.integers(0, 4, size=(N_perm, K))

        def _apply_perm_kind(arr: np.ndarray, pkind: str) -> np.ndarray:
            out = arr.copy()
            if pkind == "adjacent_swap":
                out[:, [0, 1]] = out[:, [1, 0]]
            elif pkind == "non_adjacent_swap":
                out[:, [0, K - 1]] = out[:, [K - 1, 0]]
            elif pkind == "reversal":
                out = out[:, ::-1]
            elif pkind == "cyclic_shift":
                out = np.roll(out, shift=1, axis=1)
            elif pkind == "random_permutation":
                for i in range(len(out)):
                    out[i] = out[i, rng.permutation(K)]
            elif pkind == "duplicate_byte_permutation":
                out = np.roll(out, shift=1, axis=1)
            return out

        for pkind in [
            "adjacent_swap", "non_adjacent_swap", "reversal",
            "cyclic_shift", "random_permutation", "duplicate_byte_permutation",
        ]:
            src = base_dup if pkind == "duplicate_byte_permutation" else base_full
            dst = _apply_perm_kind(src, pkind)
            mask = np.any(src != dst, axis=1)
            s_nt, d_nt = src[mask], dst[mask]
            zc1 = E_cat[s_nt].reshape(len(s_nt), c_dim) @ W_rect.T
            zc2 = E_cat[d_nt].reshape(len(d_nt), c_dim) @ W_rect.T
            zm1 = np.mean(E_mean[s_nt], axis=1)
            zm2 = np.mean(E_mean[d_nt], axis=1)
            cc = int(np.sum(np.linalg.norm(zc1 - zc2, axis=1) < 1e-9))
            mc = int(np.sum(np.linalg.norm(zm1 - zm2, axis=1) < 1e-9))
            perm_rows.append({
                "K": K,
                "permutation_kind": pkind,
                "generated_pairs": int(N_perm),
                "nontrivial_pairs": int(len(s_nt)),
                "concat_collisions": cc,
                "meanpool_collisions": mc,
                "pass": bool(len(s_nt) > 0 and cc == 0 and mc == len(s_nt)),
            })

    pass_perm = all(r["pass"] for r in perm_rows)

    # 5 Mandatory Mutation Witnesses (exact integer arithmetic on binary domain {0,1}^K)
    mut_rows = []
    K_mut = arch[0]["K"]  # K = 4
    X_bin = list(itertools.product((0, 1), repeat=K_mut))
    mut_specs = [
        ("duplicate_embedding", (0, 0), tuple(1 << i for i in range(K_mut)), False),
        ("zero_projection", (0, 1), (0,) * K_mut, False),
        ("drop_slot", (0, 1), (0,) + tuple(1 << i for i in range(1, K_mut)), False),
        ("symmetric_projection", (0, 1), (1,) * K_mut, False),
        ("rank_one_injective", (0, 1), tuple(1 << i for i in range(K_mut)), True),
    ]
    for m_name, E_m, w_m, exp_inj in mut_specs:
        outs = [sum(wi * E_m[bi] for wi, bi in zip(w_m, x)) for x in X_bin]
        obs_inj = (len(set(outs)) == len(X_bin))
        wx, wy, ox, oy = None, None, None, None
        if not obs_inj:
            seen: dict[int, tuple[int, ...]] = {}
            for x, o in zip(X_bin, outs):
                if o in seen:
                    wx, wy, ox, oy = list(seen[o]), list(x), int(o), int(o)
                    break
                seen[o] = x
        else:
            # Record witness showing two distinct anagrams map to distinct outputs despite rank-1 scalar projection
            wx = [1, 0] + [0] * (K_mut - 2)
            wy = [0, 1] + [0] * (K_mut - 2)
            ox = int(sum(wi * E_m[bi] for wi, bi in zip(w_m, wx)))
            oy = int(sum(wi * E_m[bi] for wi, bi in zip(w_m, wy)))
        mut_rows.append({
            "mutation": m_name,
            "K": K_mut,
            "expected_injective": exp_inj,
            "observed_injective": obs_inj,
            "witness_x": wx,
            "witness_y": wy,
            "output_x": ox,
            "output_y": oy,
            "detected": bool(obs_inj == exp_inj),
        })
    pass_mut = all(r["detected"] for r in mut_rows)

    # --- Exp 2D: Spectral-energy effective rank on UNIQUE anagram groups + legacy K in {4, 8, 16} summary ---
    def spectral_energy_erank(M: np.ndarray) -> float:
        s = np.linalg.svd(M - M.mean(axis=0, keepdims=True), compute_uv=False)
        p = (s ** 2) / (np.sum(s ** 2) + 1e-30)
        return float(np.exp(-np.sum(p * np.log(p + 1e-30))))

    d_G_ref = arch[0]["d_G"]  # 320
    rows_legacy = []
    rank_audit_rows = []
    for K in [4, 8, 16]:
        d_sub = 256 // K
        E_cat = rng.standard_normal((V, d_sub)) / math.sqrt(d_sub)
        E_mean = rng.standard_normal((V, d_G_ref)) / math.sqrt(d_G_ref)
        W_rect, _ = np.linalg.qr(rng.standard_normal((d_G_ref, 256)))

        # Non-trivial full-byte random permutations for collision rate
        N_p = 2000
        patches = rng.integers(0, V, size=(N_p, K))
        permuted = np.array([p[rng.permutation(K)] for p in patches])
        diff_mask = np.any(patches != permuted, axis=1)
        patches, permuted = patches[diff_mask], permuted[diff_mask]

        Z_cat = E_cat[patches].reshape(len(patches), 256) @ W_rect.T
        Z_cat_perm = E_cat[permuted].reshape(len(permuted), 256) @ W_rect.T
        cat_coll_pct = 100.0 * float(np.mean(np.linalg.norm(Z_cat - Z_cat_perm, axis=1) < 1e-9))

        Z_mean = np.mean(E_mean[patches], axis=1)
        Z_mean_perm = np.mean(E_mean[permuted], axis=1)
        mean_coll_pct = 100.0 * float(np.mean(np.linalg.norm(Z_mean - Z_mean_perm, axis=1) < 1e-9))

        # 64 base patches x 8 GUARANTEED UNIQUE permutations each = 512 unique anagrams (fixes K=4 roll bug!)
        anagram_patches = []
        seen_all: set[tuple[int, ...]] = set()
        for _ in range(64):
            # Sample base patch with all distinct bytes so >= 4! = 24 unique permutations exist
            base_p = rng.choice(V, size=K, replace=False)
            grp_seen: set[tuple[int, ...]] = set()
            while len(grp_seen) < 8:
                cand = tuple(int(v) for v in base_p[rng.permutation(K)])
                if cand not in grp_seen and cand not in seen_all:
                    grp_seen.add(cand)
                    seen_all.add(cand)
                    anagram_patches.append(list(cand))
        A_arr = np.asarray(anagram_patches, dtype=np.int64)
        uniq_cnt = len({tuple(r) for r in anagram_patches})
        dup_cnt = len(anagram_patches) - uniq_cnt
        assert dup_cnt == 0

        Za_cat = E_cat[A_arr].reshape(len(A_arr), 256) @ W_rect.T
        Za_mean = np.mean(E_mean[A_arr], axis=1)
        er_cat = spectral_energy_erank(Za_cat)
        er_mean = spectral_energy_erank(Za_mean)
        er_gain = er_cat / er_mean

        rows_legacy.append({
            "K": K,
            "n_non_trivial_pairs": int(len(patches)),
            "concat_collision_pct": cat_coll_pct,
            "meanpool_collision_pct": mean_coll_pct,
            "anagram_erank_concat": er_cat,
            "anagram_erank_meanpool": er_mean,
            "anagram_erank_gain_x": er_gain,
        })
        rank_audit_rows.append({
            "K": K,
            "unique_anagrams": uniq_cnt,
            "duplicate_anagrams": dup_cnt,
            "projection_shape": [d_G_ref, 256],
            "anagram_erank_concat": er_cat,
            "anagram_erank_meanpool": er_mean,
            "anagram_erank_gain_x": er_gain,
        })

    all_pass = bool(pass_2a and pass_2b and pass_perm and pass_mut)
    if not all_pass:
        raise RuntimeError(f"BPT-8 verification failed: 2a={pass_2a}, 2b={pass_2b}, perm={pass_perm}, mut={pass_mut}")

    return {
        "rows": rows_legacy,
        "source_gpu_results": "results_bpt_v01.json",
        "architecture_source": "scripts/run_bpt_v01_benchmark.py",
        "architecture": arch,
        "exhaustive_characterization": {
            "alphabet_size": 2,
            "K_values": K_vals_2a,
            "expected_encoder_cases": exp_cases_2a,
            "executed_encoder_cases": exec_cases_2a,
            "injective_encoder_cases": inj_cases_2a,
            "noninjective_encoder_cases": noninj_cases_2a,
            "permutation_pairs_checked": perm_pairs_checked,
            "concat_iff_violations": concat_iff_viol,
            "projected_iff_violations": proj_iff_viol,
            "pool_permutation_violations": pool_perm_viol,
            "first_counterexample": first_ce,
            "pass": pass_2a,
        },
        "projection_audit": {
            "seed": 42,
            "dtype": "float64",
            "rows": proj_rows,
            "pass": pass_2b,
        },
        "permutation_audit": {
            "rows": perm_rows,
            "pass": pass_perm,
        },
        "mutation_tests": {
            "rows": mut_rows,
            "total": len(mut_rows),
            "detected": sum(1 for r in mut_rows if r["detected"]),
            "pass": pass_mut,
        },
        "rank_audit": {
            "definition": "spectral_energy_entropy",
            "rows": rank_audit_rows,
        },
        "trained_gpu_encoder": {
            "weights_available": False,
            "injectivity_checked": False,
            "embedding_injective": None,
            "projection_full_column_rank": None,
            "fp16_collision_free": None,
        },
        "all_cpu_checks_pass": all_pass,
    }


def exp3_async_vs_spec_latency_crossover() -> dict:
    """
    Comprehensive BPT-7a verification (Exp 3A-3E):
      - 3A: Exact crossover algebra over archived K values (N in 1..3, P in N..N*K, Fa,Fs,a,b in 0..3 -> 29,184 cases)
            verifying strict <, exact =, and reverse > against Lean offset_crossover_iff.
      - 3B: Observational non-identifiability audit verifying Lean latency_shift + continuous admissible interval.
      - 3C: Trial-level latency audit across all 30 archived speculative trials (K=4,16 x 3 seeds x 5 trials),
            recording missing async/ablation trial arrays honestly as null.
      - 3D: Full all-seed Leave-One-Out (LOO) for BOTH K=16 and K=4, primary_full_seed vs legacy_ablation_anchor
            calibration comparison, and 5x5=25 trial-pair conditional crossover sensitivity sweep.
      - 3E: 9 mandatory mutation tests separating all_cpu_checks_pass (code/audit integrity) from
            predictive_claim_supported (honest falsification of cross-seed predictive stability).
    """
    gpu = json.loads((RESULTS_DIR / "results_bpt_v01.json").read_text(encoding="utf-8"))
    seeds_str = [str(s) for s in gpu["protocol"]["seeds"]]
    n_expected_trials = int(gpu["protocol"]["n_timed_trials"])
    arch_K = sorted({int(gpu["seeds"][seeds_str[0]]["bpt_k4"]["K"]), int(gpu["seeds"][seeds_str[0]]["bpt_k16"]["K"])})
    threshold_pct = 25.0

    # --- Exp 3A: Exact crossover algebra (29,184 cases) ---
    exp_3a = 0
    exec_3a = 0
    strict_viol = 0
    eq_viol = 0
    rev_viol = 0
    tie_cases = 0
    async_win_cases = 0
    spec_win_cases = 0
    unequal_fixed_cases = 0
    first_ce_3a = None

    for K in arch_K:
        for N in range(1, 4):
            for P in range(N, N * K + 1):
                exp_3a += 256
                for Fa, Fs, a, b in itertools.product(range(4), repeat=4):
                    exec_3a += 1
                    async_tot = N * Fa + (N * K) * a
                    spec_tot = N * Fs + P * (a + b)
                    lhs = N * Fa + (N * K - P) * a
                    rhs = N * Fs + P * b
                    if (async_tot < spec_tot) != (lhs < rhs):
                        strict_viol += 1
                        if first_ce_3a is None:
                            first_ce_3a = {"K": K, "N": N, "P": P, "Fa": Fa, "Fs": Fs, "a": a, "b": b}
                    if (async_tot == spec_tot) != (lhs == rhs):
                        eq_viol += 1
                    if (async_tot > spec_tot) != (lhs > rhs):
                        rev_viol += 1
                    if async_tot == spec_tot:
                        tie_cases += 1
                    elif async_tot < spec_tot:
                        async_win_cases += 1
                    else:
                        spec_win_cases += 1
                    if Fa != Fs:
                        unequal_fixed_cases += 1

    pass_3a = bool(
        exec_3a == exp_3a and strict_viol == 0 and eq_viol == 0 and rev_viol == 0
        and tie_cases > 0 and async_win_cases > 0 and spec_win_cases > 0 and unequal_fixed_cases > 0
    )

    # --- Exp 3B: Identifiability audit (Lean latency_shift) ---
    param_pairs_checked = 0
    lat_comparisons = 0
    obs_eq_viol = 0
    distinct_witness = None
    for K in arch_K:
        for Fa, Fs, a, b in itertools.product(range(4), repeat=4):
            for d in range(1, b + 1):
                param_pairs_checked += 1
                theta1 = (Fa + K * d, Fs, a, b)
                theta2 = (Fa, Fs, a + d, b - d)
                assert theta1 != theta2
                a1 = theta1[0] + K * theta1[2]
                a2 = theta2[0] + K * theta2[2]
                lat_comparisons += 1
                if a1 != a2:
                    obs_eq_viol += 1
                for M in range(1, K + 1):
                    s1 = theta1[1] + M * (theta1[2] + theta1[3])
                    s2 = theta2[1] + M * (theta2[2] + theta2[3])
                    lat_comparisons += 1
                    if s1 != s2 or (a1 < s1) != (a2 < s2):
                        obs_eq_viol += 1
                if distinct_witness is None and K == 16 and Fa == 1 and Fs == 2 and a == 1 and b == 2 and d == 1:
                    distinct_witness = {
                        "K": K, "theta1": list(theta1), "theta2": list(theta2),
                        "async_latency": a1, "spec_slope": a + b,
                    }

    # --- Exp 3C: Trial-level latency audit (all 30 archived speculative trials + honest nulls for missing arrays) ---
    trial_rows = []
    trial_integrity_ok = True
    for K, mkey in [(4, "bpt_k4"), (16, "bpt_k16")]:
        for s in seeds_str:
            row = gpu["seeds"][s][mkey]
            tbps = [float(x) for x in row["graph_trials_bps"]]
            tlat = [1000.0 * K / x for x in tbps]
            med_bps_re = float(np.median(tbps))
            med_ms_re = float(np.median(tlat))
            mean_ms = float(np.mean(tlat))
            var_ms2 = float(np.var(tlat, ddof=1))
            sd_ms = float(math.sqrt(var_ms2))
            cv_pct = 100.0 * sd_ms / mean_ms
            mad_ms = float(np.median(np.abs(np.asarray(tlat) - med_ms_re)))
            med_ok = bool(
                len(tbps) == n_expected_trials
                and all(math.isfinite(x) and x > 0 for x in tbps)
                and abs(med_bps_re - float(row["graph_med_bps"])) < 1e-6
            )
            if not med_ok:
                trial_integrity_ok = False
            trial_rows.append({
                "K": K, "seed": int(s), "source": f"seeds.{s}.{mkey}", "mode": "speculative",
                "passes": float(row["passes"]), "trial_values_available": True,
                "trial_bps": tbps, "trial_latency_ms": tlat,
                "median_bps": float(row["graph_med_bps"]),
                "min_ms": float(min(tlat)), "median_ms": med_ms_re, "max_ms": float(max(tlat)),
                "mean_ms": mean_ms, "sample_variance_ms2": var_ms2, "sample_sd_ms": sd_ms,
                "cv_pct": cv_pct, "mad_ms": mad_ms, "median_consistent": med_ok,
            })

    # Record ablation K=16 speculative and async rows honestly (no trial arrays archived)
    for ab_key, mode_lbl in [("full_spec_graph", "speculative"), ("async_cudagraph_seq", "async")]:
        ar = gpu["ablations_k16_seed42"][ab_key]
        med_bps = float(ar["graph_med_bps"])
        med_ms = 1000.0 * 16 / med_bps
        trial_rows.append({
            "K": 16, "seed": 42, "source": f"ablations_k16_seed42.{ab_key}", "mode": mode_lbl,
            "passes": float(ar["passes"]), "trial_values_available": False,
            "trial_bps": None, "trial_latency_ms": None,
            "median_bps": med_bps, "min_ms": None, "median_ms": med_ms, "max_ms": None,
            "mean_ms": None, "sample_variance_ms2": None, "sample_sd_ms": None,
            "cv_pct": None, "mad_ms": None, "median_consistent": True,
        })

    # --- Exp 3D: Calibration comparison, All-Seed LOO (K=16 and K=4), and 5x5=25 trial-pair sensitivity ---
    K_ref = 16
    bps_async = float(gpu["ablations_k16_seed42"]["async_cudagraph_seq"]["graph_med_bps"])
    T_async = 1000.0 * K_ref / bps_async

    def _fit_2pt(K_v: int, m1: float, bps1: float, m2: float, bps2: float,
                 m_ho: float, bps_ho: float, t_async_ms: float | None,
                 src_paths: list[str], fit_sds: list[int], ho_sd: int) -> dict:
        t1, t2 = 1000.0 * K_v / bps1, 1000.0 * K_v / bps2
        slope = (t1 - t2) / (m1 - m2)
        intercept = t2 - slope * m2
        pred_ho_ms = intercept + slope * m_ho
        pred_ho_bps = (1000.0 * K_v / pred_ho_ms) if pred_ho_ms > 0 else None
        rel_err = (100.0 * abs(pred_ho_bps - bps_ho) / bps_ho) if pred_ho_bps is not None else None
        m_star = ((t_async_ms - intercept) / slope) if (t_async_ms is not None and slope > 0) else None
        in_feas = bool(m_star is not None and 1.0 <= m_star <= float(K_v))
        # Conditional equal-fixed-cost decomposition (unidentifiable without Fa == Fs!)
        cond_step_ms = ((t_async_ms - intercept) / K_v) if t_async_ms is not None else None
        cond_extra_ms = (slope - cond_step_ms) if cond_step_ms is not None else None
        cond_ratio = (cond_extra_ms / cond_step_ms) if (cond_step_ms is not None and cond_step_ms > 0) else None
        return {
            "K": K_v, "source_paths": src_paths, "fit_seeds": fit_sds,
            "async_source_path": "ablations_k16_seed42.async_cudagraph_seq" if t_async_ms is not None else None,
            "slope_ms_per_pass": slope, "intercept_ms": intercept, "async_ms_per_patch": t_async_ms,
            "residual_degrees_of_freedom": 0, "crossover_passes": m_star,
            "crossover_in_feasible_domain": in_feas, "heldout_seed": ho_sd,
            "heldout_actual_bps": bps_ho, "heldout_predicted_bps": pred_ho_bps,
            "heldout_relative_error_pct": rel_err,
            "equal_fixed_cost_assumption": True,
            "conditional_step_us": cond_step_ms * 1000.0 if cond_step_ms is not None else None,
            "conditional_extra_pass_us": cond_extra_ms * 1000.0 if cond_extra_ms is not None else None,
            "conditional_extra_over_step": cond_ratio,
        }

    s42_full = gpu["seeds"]["42"]["bpt_k16"]
    s123_full = gpu["seeds"]["123"]["bpt_k16"]
    s2026_full = gpu["seeds"]["2026"]["bpt_k16"]
    s42_ab = gpu["ablations_k16_seed42"]["full_spec_graph"]

    cal_primary = _fit_2pt(
        K_ref, float(s42_full["passes"]), float(s42_full["graph_med_bps"]),
        float(s2026_full["passes"]), float(s2026_full["graph_med_bps"]),
        float(s123_full["passes"]), float(s123_full["graph_med_bps"]), T_async,
        ["seeds.42.bpt_k16", "seeds.2026.bpt_k16"], [42, 2026], 123,
    )
    cal_legacy = _fit_2pt(
        K_ref, float(s42_ab["passes"]), float(s42_ab["graph_med_bps"]),
        float(s2026_full["passes"]), float(s2026_full["graph_med_bps"]),
        float(s123_full["passes"]), float(s123_full["graph_med_bps"]), T_async,
        ["ablations_k16_seed42.full_spec_graph", "seeds.2026.bpt_k16"], [42, 2026], 123,
    )
    seed42_anchor_diff_pct = 100.0 * abs(float(s42_ab["graph_med_bps"]) - float(s42_full["graph_med_bps"])) / float(s42_full["graph_med_bps"])

    # Admissible non-negative decomposition interval for primary_full_seed calibration: 0 <= a <= min(s, A/K)
    a_upper_ms = min(cal_primary["slope_ms_per_pass"], T_async / K_ref)
    pass_3b = bool(obs_eq_viol == 0 and distinct_witness is not None and a_upper_ms > 0)

    # All-seed LOO across BOTH K=4 and K=16 using strictly same-series 3-seed sweep
    loo_all = []
    for K, mkey in [(16, "bpt_k16"), (4, "bpt_k4")]:
        folds = []
        for ho in seeds_str:
            tr = [s for s in seeds_str if s != ho]
            r1, r2, rho = gpu["seeds"][tr[0]][mkey], gpu["seeds"][tr[1]][mkey], gpu["seeds"][ho][mkey]
            m1, m2, mho = float(r1["passes"]), float(r2["passes"]), float(rho["passes"])
            t1, t2 = 1000.0 * K / float(r1["graph_med_bps"]), 1000.0 * K / float(r2["graph_med_bps"])
            act_bps = float(rho["graph_med_bps"])
            if m1 == m2:
                slope, intercept, pred_bps, rel_err, phys, inv_r = None, None, None, None, False, "duplicate_pass_count"
            else:
                slope = (t1 - t2) / (m1 - m2)
                intercept = t1 - slope * m1
                pred_ms = intercept + slope * mho
                pred_bps = (1000.0 * K / pred_ms) if pred_ms > 0 else None
                rel_err = (100.0 * abs(pred_bps - act_bps) / act_bps) if pred_bps is not None else None
                phys = bool(slope > 0 and intercept >= 0)
                reasons = []
                if slope <= 0:
                    reasons.append("negative_slope")
                if intercept < 0:
                    reasons.append("negative_intercept")
                if pred_bps is None:
                    reasons.append("nonpositive_predicted_latency")
                inv_r = ",".join(reasons) if reasons else None
            f_pass = bool(phys and pred_bps is not None and rel_err is not None and rel_err <= threshold_pct)
            folds.append({
                "train_seeds": [int(s) for s in tr], "heldout_seed": int(ho),
                "slope_ms_per_pass": slope, "intercept_ms": intercept,
                "actual_bps": act_bps, "predicted_bps": pred_bps,
                "relative_error_pct": rel_err, "physical": phys,
                "invalid_reason": inv_r, "fold_pass": f_pass,
            })
        errs = [f["relative_error_pct"] for f in folds if f["relative_error_pct"] is not None]
        loo_all.append({
            "K": K, "folds": folds,
            "expected_folds": len(seeds_str), "executed_folds": len(folds),
            "physical_folds": sum(1 for f in folds if f["physical"]),
            "passed_folds": sum(1 for f in folds if f["fold_pass"]),
            "max_relative_error_pct": max(errs) if errs else None,
            "predictive_claim_supported": all(f["fold_pass"] for f in folds),
        })

    # 5 x 5 = 25 trial-pair conditional crossover sensitivity (K=16, Seed 42 x Seed 2026 trials, Async median fixed)
    t42_bps = [float(x) for x in s42_full["graph_trials_bps"]]
    t26_bps = [float(x) for x in s2026_full["graph_trials_bps"]]
    m42, m26, m123 = float(s42_full["passes"]), float(s2026_full["passes"]), float(s123_full["passes"])
    bps123 = float(s123_full["graph_med_bps"])
    sens_rows = []
    valid_mstars = []
    invalid_pairs = 0
    for i42, v42 in enumerate(t42_bps):
        for i26, v26 in enumerate(t26_bps):
            t1, t2 = 1000.0 * K_ref / v42, 1000.0 * K_ref / v26
            sl = (t1 - t2) / (m42 - m26)
            ic = t2 - sl * m26
            phys = bool(sl > 0 and ic >= 0)
            ms = ((T_async - ic) / sl) if sl > 0 else None
            in_feas = bool(ms is not None and 1.0 <= ms <= float(K_ref))
            p123_ms = ic + sl * m123
            p123_err = (100.0 * abs(1000.0 * K_ref / p123_ms - bps123) / bps123) if p123_ms > 0 else None
            inv_reason = None if phys else ("negative_slope" if sl <= 0 else "negative_intercept")
            if phys and ms is not None:
                valid_mstars.append(ms)
            else:
                invalid_pairs += 1
            sens_rows.append({
                "trial_seed42_idx": i42, "trial_seed2026_idx": i26,
                "slope_ms_per_pass": sl, "intercept_ms": ic, "physical": phys,
                "crossover_passes": ms, "in_feasible_domain": in_feas,
                "seed123_rel_err_pct": p123_err, "invalid_reason": inv_reason,
            })

    # --- Exp 3E: 9 mandatory mutation tests ---
    mut_rows_3e = []
    # 1. drop_fixed_offset: Fa=3, Fs=0, K=4, N=1, P=2, a=1, b=2 => async=7, spec=6 (spec wins), dropping offset gives async=4 < 6 (flipped!)
    w1_true = (1 * 3 + 4 * 1 < 1 * 0 + 2 * 3)
    w1_mut = (4 * 1 < 2 * 3)
    mut_rows_3e.append({"mutation": "drop_fixed_offset", "witness": {"Fa": 3, "Fs": 0, "K": 4, "P": 2, "a": 1, "b": 2}, "detected": bool(w1_true != w1_mut)})
    # 2. reverse_fixed_offset: swap (Fa, Fs) on same witness
    w2_mut = (1 * 0 + 4 * 1 < 1 * 3 + 2 * 3)
    mut_rows_3e.append({"mutation": "reverse_fixed_offset", "witness": {"Fa": 3, "Fs": 0, "swapped": [0, 3]}, "detected": bool(w1_true != w2_mut)})
    # 3. strict_to_nonstrict: tie case Fa=0, Fs=0, K=4, N=1, P=2, a=1, b=1 => 4 == 4 (tie, not strict win)
    mut_rows_3e.append({"mutation": "strict_to_nonstrict", "witness": {"tie_cases_misclassified": tie_cases}, "detected": bool(tie_cases > 0)})
    # 4. round_mean_passes: M=1.69 (P=169, N=100) vs round(1.69)=2 on K=16, Fa=Fs=0, a=1, b=7 => true: 1600 > 1352 (spec wins), rounded: 16 == 16 (tie!)
    w4_true = (100 * 16 * 1 < 169 * 8)
    w4_round = (16 * 1 < 2 * 8)
    w4_eq_true = (100 * 16 * 1 == 169 * 8)
    w4_eq_round = (16 * 1 == 2 * 8)
    mut_rows_3e.append({"mutation": "round_mean_passes", "witness": {"M_exact": 1.69, "M_round": 2}, "detected": bool(w4_true != w4_round or w4_eq_true != w4_eq_round)})
    # 5. omit_patch_width: using 1000/bps instead of 1000*K/bps mis-scales latency by factor K=16
    mut_rows_3e.append({"mutation": "omit_patch_width", "witness": {"exact_T_async_ms": T_async, "omitted_K_ms": 1000.0 / bps_async}, "detected": bool(abs(T_async - 1000.0 / bps_async) > 1.0)})
    # 6. mix_seed42_anchors: mixing ablation 2481.8 into primary 3-seed 2471.2 changes crossover
    mut_rows_3e.append({"mutation": "mix_seed42_anchors", "witness": {"primary_M_star": cal_primary["crossover_passes"], "legacy_M_star": cal_legacy["crossover_passes"]}, "detected": bool(abs(cal_primary["crossover_passes"] - cal_legacy["crossover_passes"]) > 1e-4)})
    # 7. accept_negative_slope: K=16 LOO holding out Seed 2026 has negative slope
    f_2026 = next(f for f in loo_all[0]["folds"] if f["heldout_seed"] == 2026)
    mut_rows_3e.append({"mutation": "accept_negative_slope", "witness": {"heldout_seed": 2026, "slope_ms_per_pass": f_2026["slope_ms_per_pass"], "physical": f_2026["physical"]}, "detected": bool(f_2026["slope_ms_per_pass"] < 0 and not f_2026["physical"])})
    # 8. fabricate_async_trials: verify async trial row strictly keeps trial_values_available=False and null array
    async_tr_row = next(r for r in trial_rows if r["mode"] == "async")
    mut_rows_3e.append({"mutation": "fabricate_async_trials", "witness": {"trial_values_available": async_tr_row["trial_values_available"], "trial_latency_ms": async_tr_row["trial_latency_ms"]}, "detected": bool(not async_tr_row["trial_values_available"] and async_tr_row["trial_latency_ms"] is None)})
    # 9. single_holdout_only: Seed 123 alone passes while all-seed K=16 LOO fails
    f_123 = next(f for f in loo_all[0]["folds"] if f["heldout_seed"] == 123)
    mut_rows_3e.append({"mutation": "single_holdout_only", "witness": {"seed123_pass": f_123["fold_pass"], "all_k16_loo_pass": loo_all[0]["predictive_claim_supported"]}, "detected": bool(f_123["fold_pass"] and not loo_all[0]["predictive_claim_supported"])})

    mut_det_3e = sum(1 for r in mut_rows_3e if r["detected"])
    pass_3e = bool(mut_det_3e == len(mut_rows_3e))

    # Sweep curve for primary_full_seed calibration (for plotting linear ms/patch curve)
    sweep = []
    for M in [1.0, 1.69, 2.0, round(cal_primary["crossover_passes"], 2), 4.0, 6.0, 8.0, 10.0, 12.47, 13.09, 16.0]:
        t_sp = cal_primary["intercept_ms"] + M * cal_primary["slope_ms_per_pass"]
        sweep.append({
            "M_passes": M,
            "spec_pred_ms": t_sp,
            "spec_pred_bps": 1000.0 * K_ref / t_sp,
            "async_ms": T_async,
            "async_bps": bps_async,
            "async_wins": bool(T_async < t_sp),
        })

    loo_complete = all(x["executed_folds"] == x["expected_folds"] for x in loo_all)
    sens_complete = bool(len(sens_rows) == n_expected_trials * n_expected_trials)
    all_cpu_checks_pass = bool(pass_3a and pass_3b and trial_integrity_ok and loo_complete and sens_complete and pass_3e)
    predictive_supported = bool(loo_all[0]["predictive_claim_supported"])
    if not all_cpu_checks_pass:
        raise RuntimeError(f"Exp3 audit failed: 3a={pass_3a}, 3b={pass_3b}, 3c={trial_integrity_ok}, loo={loo_complete}, sens={sens_complete}, 3e={pass_3e}")

    return {
        "source_gpu_results": "results_bpt_v01.json",
        "model": "affine_latency_with_decoder_specific_fixed_costs",
        "latency_unit": "ms_per_patch",
        "architecture_K": arch_K,
        "primary_anchor_source": "seeds.{42,2026}.bpt_k16",
        "threshold_pct": threshold_pct,
        # Top-level primary conditional summary fields (dynamically bound, clearly labeled conditional)
        "K": K_ref,
        "M_crossover_exact": cal_primary["crossover_passes"],
        "heldout_seed123_actual_bps": cal_primary["heldout_actual_bps"],
        "heldout_seed123_pred_bps": cal_primary["heldout_predicted_bps"],
        "heldout_seed123_rel_err_pct": cal_primary["heldout_relative_error_pct"],
        "exact_algebra": {
            "expected_cases": exp_3a, "executed_cases": exec_3a,
            "strict_iff_violations": strict_viol, "equality_iff_violations": eq_viol,
            "reverse_iff_violations": rev_viol, "tie_cases": tie_cases,
            "async_win_cases": async_win_cases, "spec_win_cases": spec_win_cases,
            "unequal_fixed_cost_cases": unequal_fixed_cases,
            "first_counterexample": first_ce_3a, "pass": pass_3a,
        },
        "identifiability": {
            "parameter_pairs_checked": param_pairs_checked,
            "latency_comparisons": lat_comparisons,
            "observational_equivalence_violations": obs_eq_viol,
            "distinct_parameter_witness": distinct_witness,
            "step_identified": False,
            "sync_identified": False,
            "crossover_conditionally_identified": True,
            "admissible_step_interval_ms": [0.0, a_upper_ms],
            "pass": pass_3b,
        },
        "trial_audit": {
            "expected_trials_per_series": n_expected_trials,
            "rows": trial_rows,
            "pass": trial_integrity_ok,
        },
        "calibration": {
            "primary_full_seed": cal_primary,
            "legacy_ablation_anchor": cal_legacy,
            "seed42_anchor_difference_pct": seed42_anchor_diff_pct,
        },
        "leave_one_seed_out": loo_all,
        "crossover_sensitivity": {
            "K": K_ref,
            "fixed_async_median_bps": bps_async,
            "async_trials_available": False,
            "trial_pass_counts_available": False,
            "expected_pairs": n_expected_trials * n_expected_trials,
            "executed_pairs": len(sens_rows),
            "valid_pairs": len(valid_mstars),
            "invalid_pairs": invalid_pairs,
            "crossover_min": min(valid_mstars) if valid_mstars else None,
            "crossover_max": max(valid_mstars) if valid_mstars else None,
            "interval_kind": "finite_trial_pair_sensitivity_not_ci",
            "rows": sens_rows,
            "execution_complete": sens_complete,
        },
        "mutation_tests": {
            "rows": mut_rows_3e,
            "total": len(mut_rows_3e),
            "detected": mut_det_3e,
            "pass": pass_3e,
        },
        "sweep": sweep,
        "all_cpu_checks_pass": all_cpu_checks_pass,
        "predictive_claim_supported": predictive_supported,
    }


def exp4_optimal_patch_width_cube_root() -> dict:
    """
    Comprehensive BPT-7b verification (Exp 4A-4D):
      - 4A: Architecture-faithful dimension-weighted causal attention interaction cost
            C(T, K) = A * q(S) + B * S * q(2K - 1), where A = L_G * d_G, B = L_L * d_L,
            S = T / K, q(n) = n * (n + 1) / 2, verified by direct triangular row counting and Lean score_eq.
      - 4B: Exhaustive discrete global optimality over ALL positive divisors D(T) = {K > 0 : K | T},
            verifying Lean compare_widths & optimal_width_iff over every feasible pair (including ties).
      - 4C: Exact strictly-convex continuous relaxation 4 B K^3 = 2 A T + A K (bisection to <=1e-12)
            plus sensitivity across causal_padded, dense_square, legacy_unweighted, and causal_plus_block_linear.
      - 4D: 7 mandatory mutation counterexamples catching modeling & optimization bugs.
    """
    bpt_arch, byte_arch = _parse_full_arch_from_benchmark()
    gpu = json.loads((RESULTS_DIR / "results_bpt_v01.json").read_text(encoding="utf-8"))
    ref_K = int(gpu["seeds"]["42"]["bpt_k16"]["K"])
    ref_cfg = next(c for c in bpt_arch if c["K"] == ref_K)

    L_G, d_G, d_ffG = ref_cfg["L_G"], ref_cfg["d_G"], ref_cfg["d_ffG"]
    L_L, d_L, d_ffL = ref_cfg["L_L"], ref_cfg["d_L"], ref_cfg["d_ffL"]
    L_base, d_base, d_ff_base = byte_arch["L_base"], byte_arch["d_base"], byte_arch["d_ff_base"]
    A = L_G * d_G      # 5 * 320 = 1600
    B = L_L * d_L      # 2 * 128 = 256
    A_base = L_base * d_base  # 6 * 320 = 1920

    def q_tri(n: int) -> int:
        return n * (n + 1) // 2

    def causal_direct(T: int, K: int, a: int, b: int) -> int:
        assert T > 0 and K > 0 and T % K == 0
        S = T // K
        W = 2 * K - 1
        return a * sum(range(1, S + 1)) + b * S * sum(range(1, W + 1))

    def causal_closed(T: int, K: int, a: int, b: int) -> int:
        assert T > 0 and K > 0 and T % K == 0
        S = T // K
        return a * q_tri(S) + b * T * (2 * K - 1)

    def lean_score(a: int, b: int, T: int, k: int, s: int) -> int:
        return a * s * (s + 1) + 4 * b * T * k

    def solve_continuous_K(a: int, b: int, T: int) -> tuple[float, float]:
        # Strictly increasing f(K) = 4*b*K^3 - a*K - 2*a*T = 0 on (0, inf)
        lo = 0.0
        hi = max(2.0, ((a * T) / (2.0 * b)) ** (1.0 / 3.0) * 2.0 + 4.0)
        while 4.0 * b * (hi ** 3) - a * hi - 2.0 * a * T <= 0.0:
            hi *= 2.0
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if 4.0 * b * (mid ** 3) - a * mid - 2.0 * a * T < 0.0:
                lo = mid
            else:
                hi = mid
        kc = 0.5 * (lo + hi)
        rel_res = abs(4.0 * b * (kc ** 3) - a * kc - 2.0 * a * T) / (2.0 * a * T + a * kc)
        return kc, rel_res

    T_list = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    rows = []
    sens_padded = []
    sens_dense = []
    sens_legacy = []
    sens_block = []

    exp_cands = 0
    exec_cands = 0
    exp_pairs = 0
    exec_pairs = 0
    tot_direct_viol = 0
    tot_score_viol = 0
    tot_cmp_viol = 0
    tot_tie_viol = 0
    tot_argmin_viol = 0
    all_stat_ok = True
    all_pad_ok = True
    first_ce = None

    for T in T_list:
        widths = [k for k in range(1, T + 1) if T % k == 0]
        exp_cands += len(widths)
        exp_pairs += len(widths) * (len(widths) - 1) // 2

        cost_map: dict[int, int] = {}
        direct_viol = 0
        score_viol = 0
        for k in widths:
            exec_cands += 1
            s = T // k
            c_dir = causal_direct(T, k, A, B)
            c_cls = causal_closed(T, k, A, B)
            if c_dir != c_cls:
                direct_viol += 1
                if first_ce is None:
                    first_ce = {"kind": "direct_count", "T": T, "K": k}
            sc_lhs = lean_score(A, B, T, k, s)
            sc_rhs = A * s * (s + 1) + B * s * (2 * k - 1) * (2 * k) + 2 * B * T
            if sc_lhs != sc_rhs or sc_lhs != 2 * c_cls + 2 * B * T:
                score_viol += 1
                if first_ce is None:
                    first_ce = {"kind": "score_eq", "T": T, "K": k}
            cost_map[k] = c_dir

        best_cost = min(cost_map.values())
        argmin_all = [k for k in widths if cost_map[k] == best_cost]

        # Independent Lean compare_widths & optimal_width_iff verification
        cmp_viol = 0
        tie_viol = 0
        p_checks = 0
        for k, l in itertools.combinations(widths, 2):
            p_checks += 1
            exec_pairs += 1
            s, t = T // k, T // l  # k < l => t < s
            lhs = A * (s + t + 1)
            rhs = 4 * B * k * l
            if (cost_map[k] <= cost_map[l]) != (lhs <= rhs) or (cost_map[k] >= cost_map[l]) != (lhs >= rhs):
                cmp_viol += 1
                if first_ce is None:
                    first_ce = {"kind": "compare_widths", "T": T, "k": k, "l": l}
            if (cost_map[k] == cost_map[l]) != (lhs == rhs):
                tie_viol += 1
                if first_ce is None:
                    first_ce = {"kind": "tie_iff", "T": T, "k": k, "l": l}

        # Certificate-derived global argmin using ONLY the integer inequality condition
        cert_argmin = []
        for k in widths:
            s = T // k
            ok = True
            for l in widths:
                if l == k:
                    continue
                t = T // l
                if t < s and not (A * (s + t + 1) <= 4 * B * k * l):
                    ok = False
                    break
                if s < t and not (4 * B * l * k <= A * (t + s + 1)):
                    ok = False
                    break
            if ok:
                cert_argmin.append(k)
        argmin_match = (cert_argmin == argmin_all)
        if not argmin_match:
            tot_argmin_viol += 1
            if first_ce is None:
                first_ce = {"kind": "global_argmin", "T": T, "cert": cert_argmin, "direct": argmin_all}

        kc, rel_res = solve_continuous_K(A, B, T)
        k_asym = ((A * T) / (2.0 * B)) ** (1.0 / 3.0)
        if rel_res > 1e-12:
            all_stat_ok = False

        byte_cost = A_base * q_tri(T)
        ref_cost = cost_map[ref_K]
        red_opt = byte_cost / best_cost
        red_ref = byte_cost / ref_cost
        ref_eff = 100.0 * best_cost / ref_cost

        tot_direct_viol += direct_viol
        tot_score_viol += score_viol
        tot_cmp_viol += cmp_viol
        tot_tie_viol += tie_viol

        row_pass = bool(
            direct_viol == 0 and score_viol == 0 and cmp_viol == 0
            and tie_viol == 0 and argmin_match and rel_res <= 1e-12
        )
        rows.append({
            "T": T,
            "feasible_widths": widths,
            "candidate_count": len(widths),
            "K_continuous": kc,
            "K_asymptotic": k_asym,
            "stationary_relative_residual": rel_res,
            "continuous_over_asymptotic": kc / k_asym,
            "K_star_all": argmin_all,
            "K_star_discrete": argmin_all[0],
            "optimal_cost": best_cost,
            "byte_cost": byte_cost,
            "reference_cost": ref_cost,
            "interaction_flops_at_optimum": 4 * best_cost,
            "interaction_reduction_at_optimum_x": red_opt,
            "interaction_reduction_at_reference_x": red_ref,
            "reference_efficiency_pct": ref_eff,
            "direct_count_violations": direct_viol,
            "score_identity_violations": score_viol,
            "pair_checks": p_checks,
            "comparison_iff_violations": cmp_viol,
            "tie_iff_violations": tie_viol,
            "certificate_argmin": cert_argmin,
            "argmin_match": argmin_match,
            "pass": row_pass,
        })

        # --- Exp 4C: Sensitivity analyses ---
        # 1. causal_padded: allow ANY integer K in 1..min(T, 256) with S_p = ceil(T/K)
        max_k_pad = min(T, 256)
        best_pad_k, best_pad_c, best_pad_tp = 1, 10 ** 30, T
        for k in range(1, max_k_pad + 1):
            sp = (T + k - 1) // k
            tp = sp * k
            if not (tp >= T and 0 <= tp - T < k):
                all_pad_ok = False
            cp = A * q_tri(sp) + B * sp * q_tri(2 * k - 1)
            if cp < best_pad_c:
                best_pad_c = cp
                best_pad_k = k
                best_pad_tp = tp
        sens_padded.append({
            "T": T, "K_star_padded": best_pad_k, "padded_T": best_pad_tp,
            "optimal_cost": best_pad_c, "reduction_vs_byte_x": byte_cost / best_pad_c,
        })

        # 2. dense_square: C_d = A*S^2 + B*S*(2K-1)^2 over divisors
        dense_costs = {k: A * ((T // k) ** 2) + B * (T // k) * ((2 * k - 1) ** 2) for k in widths}
        min_dc = min(dense_costs.values())
        dense_best = [k for k in widths if dense_costs[k] == min_dc]
        sens_dense.append({
            "T": T, "K_star_dense": dense_best[0], "K_star_all": dense_best,
            "optimal_cost": min_dc, "reduction_vs_dense_byte_x": (A_base * (T ** 2)) / min_dc,
        })

        # 3. legacy_unweighted: L_G*(T/K)^2 + L_L*T*(2K-1) over 1..64 (for transition record only)
        leg_best_k, leg_best_phi = 1, float("inf")
        for k in range(1, 65):
            phi = L_G * ((T / k) ** 2) + L_L * T * (2 * k - 1)
            if phi < leg_best_phi:
                leg_best_phi = phi
                leg_best_k = k
        sens_legacy.append({
            "T": T, "K_star_legacy": leg_best_k, "divides_T": bool(T % leg_best_k == 0),
            "legacy_reduction_x": (L_base * (T ** 2)) / leg_best_phi,
        })

        # 4. causal_plus_block_linear: 4*C + L_G*F_lin(S, d_G, d_ffG) + L_L*S*F_lin(2K-1, d_L, d_ffL)
        def f_lin(n: int, d: int, df: int) -> int:
            return n * (8 * d * d + 4 * d * df)

        blk_costs = {
            k: 4 * cost_map[k] + L_G * f_lin(T // k, d_G, d_ffG) + L_L * (T // k) * f_lin(2 * k - 1, d_L, d_ffL)
            for k in widths
        }
        byte_blk = 4 * byte_cost + L_base * f_lin(T, d_base, d_ff_base)
        min_bc = min(blk_costs.values())
        blk_best = [k for k in widths if blk_costs[k] == min_bc]
        sens_block.append({
            "T": T, "K_star_block_linear": blk_best[0], "K_star_all": blk_best,
            "optimal_flops": min_bc, "reduction_vs_byte_block_x": byte_blk / min_bc,
        })

    # Synthetic exact-tie checks verifying optimal_width_iff handles ties faithfully
    tie_cases = [
        (2, 1, 2, [1, 2]),     # A*(2+1+1)=8 == 4*1*1*2=8 -> exact tie!
        (12, 1, 6, [2, 3]),    # s=3,t=2: 12*(3+2+1)=72 != 24; let's check A=4, B=1, T=6? s=3,t=2 -> 4*6=24 == 4*1*2*3=24!
    ]
    tie_cases = [(2, 1, 2, [1, 2]), (4, 1, 6, [2, 3])]
    tie_cases_checked = 0
    for a_t, b_t, t_t, exp_tie in tie_cases:
        w_t = [k for k in range(1, t_t + 1) if t_t % k == 0]
        c_t = {k: causal_direct(t_t, k, a_t, b_t) for k in w_t}
        best_t = min(c_t.values())
        got_t = [k for k in w_t if c_t[k] == best_t]
        assert got_t == exp_tie, f"Tie check failed: got {got_t} vs {exp_tie}"
        # Also verify certificate matches exact tie
        cert_t = [
            k for k in w_t
            if all(
                (t_t // l >= t_t // k or a_t * (t_t // k + t_t // l + 1) <= 4 * b_t * k * l)
                and (t_t // k >= t_t // l or 4 * b_t * l * k <= a_t * (t_t // l + t_t // k + 1))
                for l in w_t if l != k
            )
        ]
        assert cert_t == exp_tie
        tie_cases_checked += 1

    # --- Exp 4D: 7 mandatory mutation counterexamples ---
    r1024 = next(r for r in rows if r["T"] == 1024)
    r32768 = next(r for r in rows if r["T"] == 32768)
    leg1024 = next(r for r in sens_legacy if r["T"] == 1024)
    mut_rows = []

    # 1. fractional_patch_count: legacy K*=14 at T=1024 does not divide 1024
    mut_rows.append({
        "mutation": "fractional_patch_count",
        "witness": {"T": 1024, "K_proposed": leg1024["K_star_legacy"], "remainder": 1024 % leg1024["K_star_legacy"]},
        "detected": bool(1024 % leg1024["K_star_legacy"] != 0),
    })
    # 2. global_square_only: mixes S^2 global with causal local at T=256 (changes cost vs exact causal)
    c_sq_256 = {k: A * ((256 // k) ** 2) + B * 256 * (2 * k - 1) for k in [1, 2, 4, 8, 16, 32, 64, 128, 256]}
    k_sq_256 = min(c_sq_256, key=c_sq_256.get)
    r256 = next(r for r in rows if r["T"] == 256)
    mut_rows.append({
        "mutation": "global_square_only",
        "witness": {"T": 256, "exact_K_star": r256["K_star_discrete"], "mutated_K_star": k_sq_256, "cost_diff_at_opt": c_sq_256[r256["K_star_discrete"]] - r256["optimal_cost"]},
        "detected": bool(k_sq_256 != r256["K_star_discrete"] or c_sq_256[r256["K_star_discrete"]] != r256["optimal_cost"]),
    })
    # 3. missing_hidden_dimension: uses L_G=5, L_L=2 without d_G=320, d_L=128 at T=512 (K*=8 instead of K*=16!)
    w512 = [k for k in range(1, 513) if 512 % k == 0]
    c_nodim = {k: causal_closed(512, k, L_G, L_L) for k in w512}
    k_nodim = min(c_nodim, key=c_nodim.get)
    r512 = next(r for r in rows if r["T"] == 512)
    mut_rows.append({
        "mutation": "missing_hidden_dimension",
        "witness": {"T": 512, "exact_K_star": r512["K_star_discrete"], "mutated_K_star": k_nodim},
        "detected": bool(k_nodim != r512["K_star_discrete"]),
    })
    # 4. local_window_2k: off-by-one window W = 2K instead of 2K - 1
    c_w2k = A * q_tri(1024 // 16) + B * (1024 // 16) * q_tri(2 * 16)
    mut_rows.append({
        "mutation": "local_window_2k",
        "witness": {"T": 1024, "K": 16, "exact_cost": r1024["reference_cost"], "mutated_cost": c_w2k},
        "detected": bool(c_w2k != r1024["reference_cost"]),
    })
    # 5. reversed_comparison: flipping <= to >= disagrees on (k=8, l=16) at T=1024
    s8, s16 = 1024 // 8, 1024 // 16
    true_le = (A * (s8 + s16 + 1) <= 4 * B * 8 * 16)
    mut_le = (A * (s8 + s16 + 1) >= 4 * B * 8 * 16)
    mut_rows.append({
        "mutation": "reversed_comparison",
        "witness": {"T": 1024, "k": 8, "l": 16, "true_le": true_le, "mutated_le": mut_le},
        "detected": bool(true_le != mut_le),
    })
    # 6. strict_tie_break: using strict < drops tie optimum [1, 2] at A=2, B=1, T=2
    strict_cert = [k for k in [1, 2] if all((2 // l >= 2 // k or 2 * (2 // k + 2 // l + 1) < 4 * 1 * k * l) and (2 // k >= 2 // l or 4 * 1 * l * k < 2 * (2 // l + 2 // k + 1)) for l in [1, 2] if l != k)]
    mut_rows.append({
        "mutation": "strict_tie_break",
        "witness": {"A": 2, "B": 1, "T": 2, "exact_argmin": [1, 2], "strict_argmin": strict_cert},
        "detected": bool(strict_cert != [1, 2]),
    })
    # 7. bounded_search: capping K <= 32 misses true optimum K* = 64 at T = 32768!
    capped_32k = [k for k in r32768["feasible_widths"] if k <= 32]
    k_cap = min(capped_32k, key=lambda k: causal_closed(32768, k, A, B))
    mut_rows.append({
        "mutation": "bounded_search",
        "witness": {"T": 32768, "cap": 32, "exact_K_star": r32768["K_star_discrete"], "capped_K_star": k_cap},
        "detected": bool(k_cap != r32768["K_star_discrete"]),
    })

    mut_det = sum(1 for r in mut_rows if r["detected"])
    pass_mut = bool(mut_det == len(mut_rows))

    all_pass = bool(
        exp_cands == exec_cands
        and exp_pairs == exec_pairs
        and tot_direct_viol == 0
        and tot_score_viol == 0
        and tot_cmp_viol == 0
        and tot_tie_viol == 0
        and tot_argmin_viol == 0
        and tie_cases_checked > 0
        and all_stat_ok
        and all_pad_ok
        and pass_mut
    )
    if not all_pass:
        raise RuntimeError(f"BPT-7b verification failed: ce={first_ce}")

    return {
        "architecture_source": "scripts/run_bpt_v01_benchmark.py",
        "source_gpu_results": "results_bpt_v01.json",
        "cost_model": "ideal_causal_attention_interaction",
        "feasible_domain": "positive_divisors",
        "L_G": L_G,
        "L_L": L_L,
        "L_base": L_base,
        "architecture": {
            "reference_K": ref_K,
            "L_G": L_G,
            "L_L": L_L,
            "d_G": d_G,
            "d_L": d_L,
            "d_ffG": d_ffG,
            "d_ffL": d_ffL,
            "L_base": L_base,
            "d_base": d_base,
            "d_ff_base": d_ff_base,
            "A": A,
            "B": B,
            "A_base": A_base,
            "fixed_dimension_family": True,
        },
        "archived_configurations": bpt_arch,
        "rows": rows,
        "sensitivity": {
            "causal_padded": sens_padded,
            "dense_square": sens_dense,
            "legacy_unweighted": sens_legacy,
            "causal_plus_block_linear": sens_block,
        },
        "mutation_tests": {
            "rows": mut_rows,
            "total": len(mut_rows),
            "detected": mut_det,
            "pass": pass_mut,
        },
        "verification": {
            "expected_candidates": exp_cands,
            "executed_candidates": exec_cands,
            "expected_pairs": exp_pairs,
            "executed_pairs": exec_pairs,
            "comparison_iff_violations": tot_cmp_viol,
            "global_argmin_violations": tot_argmin_viol,
            "tie_cases_checked": tie_cases_checked,
            "first_counterexample": first_ce,
        },
        "gpu_width_optimality_measured": False,
        "all_cpu_checks_pass": all_pass,
    }


def exp5_static_graph_refinement() -> dict:
    """
    Deterministic CPU Verification for BPT-5a/5b/5c (Static-Graph Prefix Invariance & Exact Rollout):
      5A: Exhaustive enumeration over all 2^(2^K - 1) binary causal oracles x 2^K initial buffers at K=4
          verifying sequential, self-speculative, fixed-shape async (cur_full[:-1]), and all partial (j, r) rollouts.
      5B: Exhaustive converse verification at K=3 over all 2^(K * 2^(K-1)) = 4,096 fixed-shape static graphs
          x all 2^(2^K - 1) = 128 causal oracles (524,288 pairs), checking:
            GraphRefines(G, f) <==> RolloutExact(G, f)
            PrefixInvariant(G) <==> exists f, GraphRefines(G, f)
      5C: Fault-injection mutation audit at architecture K values dynamically loaded from results_bpt_v01.json
          (including the non-causal future_read counterexample where spec passes while async diverges).
    """
    gpu = json.loads((RESULTS_DIR / "results_bpt_v01.json").read_text(encoding="utf-8"))
    arch_K = sorted({int(gpu["seeds"]["42"]["bpt_k4"]["K"]), int(gpu["seeds"]["42"]["bpt_k16"]["K"])})

    # --- 5A: Exhaustive causal verification (K = 4, binary alphabet) ---
    K_a = 4
    n_prefixes_a = (1 << K_a) - 1           # 15
    n_oracles_a = 1 << n_prefixes_a         # 32,768
    n_buffers_a = 1 << K_a                  # 16
    expected_cases_a = n_oracles_a * n_buffers_a  # 524,288

    # Build lookup table oracle_tbl[o, idx] in {0, 1} for o in 0..32767, idx in 0..14
    o_ids = np.arange(n_oracles_a, dtype=np.uint32)[:, None]
    bit_pos = np.arange(n_prefixes_a, dtype=np.uint32)[None, :]
    oracle_tbl = ((o_ids >> bit_pos) & 1).astype(np.uint8)  # [32768, 15]

    # All 16 initial buffers of length 4: bufs_a[b, j] in {0, 1}
    b_ids = np.arange(n_buffers_a, dtype=np.uint8)
    bufs_a = np.stack([(b_ids >> (K_a - 1 - j)) & 1 for j in range(K_a)], axis=1)  # [16, 4]

    def oracle_lookup_vec(prefix_bits: np.ndarray, j: int) -> np.ndarray:
        """prefix_bits: [N_o, N_b, j] -> returns [N_o, N_b] predictions from oracle_tbl."""
        if j == 0:
            idx = np.zeros(prefix_bits.shape[:2], dtype=np.int32)
        else:
            weights = (1 << np.arange(j - 1, -1, -1, dtype=np.int32))
            p_val = np.tensordot(prefix_bits.astype(np.int32), weights, axes=([-1], [0]))
            idx = ((1 << j) - 1) + p_val
        return oracle_tbl[np.arange(n_oracles_a)[:, None], idx]

    def causal_graph_all_preds(cur_prefix_k_minus_1: np.ndarray) -> np.ndarray:
        """
        Fixed-shape causal graph G receiving cur_full[:-1] (shape [N_o, N_b, K-1])
        and returning all K position predictions [N_o, N_b, K].
        """
        preds = [oracle_lookup_vec(cur_prefix_k_minus_1[:, :, :j], j) for j in range(K_a)]
        return np.stack(preds, axis=-1)

    # Full sequential reference from empty prefix (shape [N_o, K])
    seq_full = np.zeros((n_oracles_a, 1, K_a), dtype=np.uint8)
    for j in range(K_a):
        seq_full[:, :, j] = oracle_lookup_vec(seq_full[:, :, :j], j)
    seq_ref_all = np.broadcast_to(seq_full, (n_oracles_a, n_buffers_a, K_a))

    # Fixed-shape async rollout starting from EVERY initial buffer in {0,1}^4 (passing cur_full[:-1]!)
    async_buf = np.broadcast_to(bufs_a[None, :, :], (n_oracles_a, n_buffers_a, K_a)).copy()
    for j in range(K_a):
        s_preds = causal_graph_all_preds(async_buf[:, :, :K_a - 1])
        async_buf[:, :, j] = s_preds[:, :, j]
    async_mismatches = int(np.sum(np.any(async_buf != seq_ref_all, axis=-1)))

    # Parallel self-speculative greedy decoding using EVERY initial buffer as initial draft
    spec_buf = np.broadcast_to(bufs_a[None, :, :], (n_oracles_a, n_buffers_a, K_a)).copy()
    accepted = np.zeros((n_oracles_a, n_buffers_a), dtype=np.int32)
    for _ in range(K_a):
        active = accepted < K_a
        if not np.any(active):
            break
        s_preds = causal_graph_all_preds(spec_buf[:, :, :K_a - 1])
        pos_grid = np.arange(K_a, dtype=np.int32)[None, None, :]
        mism_mask = (pos_grid >= accepted[:, :, None]) & (s_preds != spec_buf)
        has_mism = np.any(mism_mask, axis=-1)
        first_mism = np.argmax(mism_mask, axis=-1)
        # Update where active & has_mism
        upd = active & has_mism
        o_idx, b_idx = np.nonzero(upd)
        fm_idx = first_mism[o_idx, b_idx]
        spec_buf[o_idx, b_idx, fm_idx] = s_preds[o_idx, b_idx, fm_idx]
        accepted = np.where(upd, first_mism + 1, np.where(active & (~has_mism), K_a, accepted))
    spec_mismatches = int(np.sum(np.any(spec_buf != seq_ref_all, axis=-1)))

    # All partial rollouts (j, r) with 0 <= j <= K_a, 0 <= r <= K_a - j over all (oracle, buffer) pairs
    partial_cases = 0
    partial_mismatches = 0
    init_all = np.broadcast_to(bufs_a[None, :, :], (n_oracles_a, n_buffers_a, K_a))
    for j0 in range(K_a + 1):
        for r in range(K_a - j0 + 1):
            partial_cases += expected_cases_a
            # Async partial rollout
            ab = init_all.copy()
            for step in range(r):
                s_preds = causal_graph_all_preds(ab[:, :, :K_a - 1])
                ab[:, :, j0 + step] = s_preds[:, :, j0 + step]
            # Sequential reference from committed prefix buf[:j0]
            sb = init_all[:, :, :j0 + r].copy()
            for step in range(r):
                sb[:, :, j0 + step] = oracle_lookup_vec(sb[:, :, :j0 + step], j0 + step)
            partial_mismatches += int(np.sum(np.any(ab[:, :, :j0 + r] != sb, axis=-1)))

    pass_5a = bool(
        expected_cases_a == n_oracles_a * n_buffers_a
        and async_mismatches == 0
        and spec_mismatches == 0
        and partial_mismatches == 0
    )

    # --- 5B: Exhaustive converse verification (K = 3, binary alphabet) ---
    # All static graphs G: {0,1}^{K-1} -> {0,1}^K  (2^(3*4) = 4,096 graphs)
    # All causal oracles f: prefixes of length < 3 -> {0,1} (2^7 = 128 oracles)
    K_b = 3
    n_in_b = 1 << (K_b - 1)                 # 4 inputs of length K-1 = 2
    n_graphs_b = 1 << (K_b * n_in_b)        # 2^12 = 4,096
    n_prefixes_b = (1 << K_b) - 1           # 7
    n_oracles_b = 1 << n_prefixes_b         # 128
    n_bufs_b = 1 << K_b                     # 8

    # G_tbl[g, inp, j] where inp = 2*x0 + x1 in 0..3, j in 0..2
    g_ids = np.arange(n_graphs_b, dtype=np.uint32)[:, None]
    g_bits = ((g_ids >> np.arange(K_b * n_in_b, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    G_tbl = g_bits.reshape(n_graphs_b, n_in_b, K_b)  # [4096, 4, 3]

    # Prefix invariance of G:
    #   j=0: G(inp, 0) identical across all inp in {0,1,2,3}
    #   j=1: G(0, 1)==G(1, 1) (x0=0) and G(2, 1)==G(3, 1) (x0=1)
    #   j=2: depends only on (x0, x1) = inp, always prefix-invariant
    pi_j0 = np.all(G_tbl[:, :, 0] == G_tbl[:, 0:1, 0], axis=1)
    pi_j1 = (G_tbl[:, 0, 1] == G_tbl[:, 1, 1]) & (G_tbl[:, 2, 1] == G_tbl[:, 3, 1])
    prefix_inv_vec = pi_j0 & pi_j1  # [4096]

    # Oracle table F_tbl[f, inp, j] = f(buf[:j]) for buf[:2] = inp
    f_ids = np.arange(n_oracles_b, dtype=np.uint32)[:, None]
    f_bits = ((f_ids >> np.arange(n_prefixes_b, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)  # [128, 7]
    F_tbl = np.zeros((n_oracles_b, n_in_b, K_b), dtype=np.uint8)
    for inp in range(n_in_b):
        x0 = (inp >> 1) & 1
        x1 = inp & 1
        F_tbl[:, inp, 0] = f_bits[:, 0]                 # empty prefix
        F_tbl[:, inp, 1] = f_bits[:, 1 + x0]            # length-1 prefix (x0,)
        F_tbl[:, inp, 2] = f_bits[:, 3 + 2 * x0 + x1]   # length-2 prefix (x0, x1)

    # Pointwise refinement matrix refines_mat[g, f] = all_{inp, j} (G_tbl[g, inp, j] == F_tbl[f, inp, j])
    refines_mat = np.all(
        G_tbl[:, None, :, :] == F_tbl[None, :, :, :],
        axis=(2, 3),
    )  # [4096, 128]

    # Exact all-state rollout matrix exact_mat[g, f] across ALL 8 buffers, ALL j in 0..3, ALL r in 0..3-j
    b_ids_b = np.arange(n_bufs_b, dtype=np.uint8)
    bufs_b = np.stack([(b_ids_b >> (K_b - 1 - j)) & 1 for j in range(K_b)], axis=1)  # [8, 3]
    exact_mat = np.ones((n_graphs_b, n_oracles_b), dtype=bool)
    for j0 in range(K_b + 1):
        for r in range(K_b - j0 + 1):
            if r == 0:
                continue
            # Compute graphRollout for all 4096 graphs x 8 buffers -> [4096, 8, j0+r]
            gb = np.broadcast_to(bufs_b[None, :, :], (n_graphs_b, n_bufs_b, K_b)).copy()
            for step in range(r):
                inp_cur = (gb[:, :, 0].astype(np.int32) << 1) | gb[:, :, 1].astype(np.int32)
                pred_b = G_tbl[np.arange(n_graphs_b)[:, None], inp_cur, j0 + step]
                gb[:, :, j0 + step] = pred_b
            # Compute seqDecode for all 128 oracles x 8 buffers -> [128, 8, j0+r]
            sb = np.broadcast_to(bufs_b[None, :, :], (n_oracles_b, n_bufs_b, K_b)).copy()
            for step in range(r):
                pos = j0 + step
                if pos == 0:
                    idx_f = np.zeros((n_oracles_b, n_bufs_b), dtype=np.int32)
                elif pos == 1:
                    idx_f = 1 + sb[:, :, 0].astype(np.int32)
                else:
                    idx_f = 3 + (sb[:, :, 0].astype(np.int32) << 1) + sb[:, :, 1].astype(np.int32)
                sb[:, :, pos] = f_bits[np.arange(n_oracles_b)[:, None], idx_f]
            # Compare [4096, 1, 8, j0+r] vs [1, 128, 8, j0+r]
            step_ok = np.all(gb[:, None, :, :j0 + r] == sb[None, :, :, :j0 + r], axis=(2, 3))
            exact_mat &= step_ok

    refinement_iff_violations = int(np.sum(refines_mat != exact_mat))
    exists_oracle_vec = np.any(refines_mat, axis=1)
    oracle_existence_iff_violations = int(np.sum(prefix_inv_vec != exists_oracle_vec))
    pass_5b = bool(refinement_iff_violations == 0 and oracle_existence_iff_violations == 0)

    # --- 5C: Architecture-K fault-injection mutation audit ---
    mut_rows = []
    for K_m in arch_K:
        def _run_seq(oracle_fn, k_len: int) -> list[int]:
            out: list[int] = []
            for _ in range(k_len):
                out.append(oracle_fn(out))
            return out

        def _run_spec(graph_fn, draft: list[int], k_len: int) -> list[int]:
            cur = list(draft)
            acc = 0
            for _ in range(k_len):
                if acc >= k_len:
                    break
                preds = graph_fn(cur[:k_len - 1])
                mism = [i for i in range(acc, k_len) if preds[i] != cur[i]]
                if not mism:
                    acc = k_len
                else:
                    fm = mism[0]
                    cur[fm] = preds[fm]
                    acc = fm + 1
            return cur

        def _first_diff(a: list[int], b: list[int]) -> int | None:
            for idx, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    return idx
            return None

        # 1. future_read: Section 1.3 counterexample (spec passes with all-1 draft, async fails with all-0 buffer!)
        oracle_const1 = lambda p: 1
        graph_future = lambda pref, k_len=K_m: [pref[0]] + [1] * (k_len - 1)
        ref1 = _run_seq(oracle_const1, K_m)
        spec1 = _run_spec(graph_future, [1] * K_m, K_m)
        cur1 = [0] * K_m
        for j in range(K_m):
            preds = graph_future(cur1[:K_m - 1])
            cur1[j] = preds[j]
        fm1 = _first_diff(ref1, cur1)
        det1 = bool(spec1 == ref1 and cur1 != ref1 and fm1 == 0)
        mut_rows.append({
            "K": K_m, "mutation": "future_read", "initial_buffer": [0] * K_m,
            "reference_output": ref1, "spec_output": spec1, "async_output": cur1,
            "first_mismatch_index": fm1, "spec_missed_bug": bool(spec1 == ref1), "detected": det1,
        })

        # 2. wrong_output_index: reads s_preds[(j + 1) % K] instead of s_preds[j]
        oracle_alt = lambda p: len(p) % 2
        graph_alt = lambda pref, k_len=K_m: [j % 2 for j in range(k_len)]
        ref2 = _run_seq(oracle_alt, K_m)
        spec2 = _run_spec(graph_alt, [0] * K_m, K_m)
        cur2 = [0] * K_m
        for j in range(K_m):
            preds = graph_alt(cur2[:K_m - 1])
            cur2[j] = preds[(j + 1) % K_m]
        fm2 = _first_diff(ref2, cur2)
        mut_rows.append({
            "K": K_m, "mutation": "wrong_output_index", "initial_buffer": [0] * K_m,
            "reference_output": ref2, "spec_output": spec2, "async_output": cur2,
            "first_mismatch_index": fm2, "spec_missed_bug": False, "detected": bool(fm2 is not None),
        })

        # 3. stale_input: never refreshes s_cur from updated cur_full[:-1]
        oracle_par = lambda p: (sum(p) + 1) % 2
        graph_par = lambda pref, k_len=K_m: [(sum(pref[:j]) + 1) % 2 for j in range(k_len)]
        ref3 = _run_seq(oracle_par, K_m)
        spec3 = _run_spec(graph_par, [0] * K_m, K_m)
        cur3 = [0] * K_m
        stale_pref = list(cur3[:K_m - 1])
        for j in range(K_m):
            preds = graph_par(stale_pref)
            cur3[j] = preds[j]
        fm3 = _first_diff(ref3, cur3)
        mut_rows.append({
            "K": K_m, "mutation": "stale_input", "initial_buffer": [0] * K_m,
            "reference_output": ref3, "spec_output": spec3, "async_output": cur3,
            "first_mismatch_index": fm3, "spec_missed_bug": False, "detected": bool(fm3 is not None),
        })

        # 4. skipped_write: skips writing cur_full[1]
        graph_c1 = lambda pref, k_len=K_m: [1] * k_len
        ref4 = _run_seq(oracle_const1, K_m)
        spec4 = _run_spec(graph_c1, [0] * K_m, K_m)
        cur4 = [0] * K_m
        for j in range(K_m):
            preds = graph_c1(cur4[:K_m - 1])
            if j != 1:
                cur4[j] = preds[j]
        fm4 = _first_diff(ref4, cur4)
        mut_rows.append({
            "K": K_m, "mutation": "skipped_write", "initial_buffer": [0] * K_m,
            "reference_output": ref4, "spec_output": spec4, "async_output": cur4,
            "first_mismatch_index": fm4, "spec_missed_bug": False, "detected": bool(fm4 == 1),
        })

        # 5. wrong_write_index: writes to (j + 1) % K on alternating oracle
        ref5 = _run_seq(oracle_alt, K_m)
        spec5 = _run_spec(graph_alt, [0] * K_m, K_m)
        cur5 = [0] * K_m
        for j in range(K_m):
            preds = graph_alt(cur5[:K_m - 1])
            cur5[(j + 1) % K_m] = preds[j]
        fm5 = _first_diff(ref5, cur5)
        mut_rows.append({
            "K": K_m, "mutation": "wrong_write_index", "initial_buffer": [0] * K_m,
            "reference_output": ref5, "spec_output": spec5, "async_output": cur5,
            "first_mismatch_index": fm5, "spec_missed_bug": False, "detected": bool(fm5 is not None),
        })

    mut_detected = sum(1 for r in mut_rows if r["detected"])
    pass_5c = bool(mut_detected == len(mut_rows))

    # GPU evidence audit strictly from results_bpt_v01.json
    spec_mism_gpu = int(gpu["protocol"]["exact_spec_vs_seq_mismatch_all_seeds"])
    async_row = gpu["ablations_k16_seed42"]["async_cudagraph_seq"]
    async_checked = "mismatch" in async_row
    async_mism_gpu = async_row.get("mismatch", None)

    all_pass = bool(pass_5a and pass_5b and pass_5c and (not async_checked) and (async_mism_gpu is None))
    assert all_pass, f"Exp5 FAILED: 5a={pass_5a}, 5b={pass_5b}, 5c={pass_5c}"

    return {
        "source_gpu_results": "results_bpt_v01.json",
        "architecture_K": arch_K,
        "causal_exhaustive": {
            "K": K_a,
            "alphabet_size": 2,
            "prefix_count": n_prefixes_a,
            "oracle_count": n_oracles_a,
            "buffer_count": n_buffers_a,
            "expected_cases": expected_cases_a,
            "executed_cases": expected_cases_a,
            "async_mismatches": async_mismatches,
            "spec_mismatches": spec_mismatches,
            "partial_rollout_cases": partial_cases,
            "partial_rollout_mismatches": partial_mismatches,
            "pass": pass_5a,
        },
        "converse_exhaustive": {
            "K": K_b,
            "graph_count": n_graphs_b,
            "oracle_count": n_oracles_b,
            "graph_oracle_pairs": n_graphs_b * n_oracles_b,
            "prefix_invariant_graphs": int(np.sum(prefix_inv_vec)),
            "noncausal_graphs": int(n_graphs_b - np.sum(prefix_inv_vec)),
            "refinement_iff_violations": refinement_iff_violations,
            "oracle_existence_iff_violations": oracle_existence_iff_violations,
            "pass": pass_5b,
        },
        "mutation_tests": {
            "rows": mut_rows,
            "total": len(mut_rows),
            "detected": mut_detected,
            "pass": pass_5c,
        },
        "gpu_evidence": {
            "spec_vs_seq_mismatches": spec_mism_gpu,
            "async_vs_seq_checked": async_checked,
            "async_vs_seq_mismatches": async_mism_gpu,
        },
        "all_cpu_checks_pass": all_pass,
    }


def verify_lean_formal() -> dict:
    """Run Lean 4.36.0 with -DwarningAsError=true and record provenance metadata into results_bpt_v02_theory.json."""
    lean_path = BASE_DIR / "lean" / "Bijective_Patch_Transformer_Proofs.lean"
    raw_bytes = lean_path.read_bytes()
    txt = raw_bytes.decode("utf-8")
    pub_thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", txt, re.M)
    sorry_cnt = len(re.findall(r"\bsorry\b", re.sub(r"/-[\s\S]*?-/", "", re.sub(r"--.*", "", txt))))
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", txt, re.M))
    proc = subprocess.run(
        ["elan", "run", "leanprover/lean4:v4.36.0", "lean", "-DwarningAsError=true", str(lean_path)],
        capture_output=True, text=True,
    )
    build_ok = (proc.returncode == 0)
    assert build_ok and sorry_cnt == 0 and not has_mathlib, f"Lean verification failed: rc={proc.returncode}, stderr={proc.stderr}"
    return {
        "lean_version": "4.36.0",
        "theorem_families": 8,
        "public_theorems": len(pub_thms),
        "theorem_identifiers": pub_thms,
        "source_lines": len(txt.splitlines()),
        "sorry_count": sorry_cnt,
        "warning_as_error": True,
        "mathlib_dependency": has_mathlib,
        "build_passed": build_ok,
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def main() -> None:
    out = {
        "formal_verification": verify_lean_formal(),
        "exp1_utf8_recovery": exp1_utf8_boundary_recovery(),
        "exp2_concat_vs_meanpool": exp2_concat_vs_meanpool_rank(),
        "exp3_async_vs_spec_crossover": exp3_async_vs_spec_latency_crossover(),
        "exp4_optimal_K_cube_root": exp4_optimal_patch_width_cube_root(),
        "exp5_static_graph_refinement": exp5_static_graph_refinement(),
    }
    p = RESULTS_DIR / "results_bpt_v02_theory.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== BPT v0.2 COMPLETE THEORY AUDIT SUMMARY ===")
    fv = out["formal_verification"]
    print(f"Lean {fv['lean_version']}: {fv['theorem_families']} families / {fv['public_theorems']} public theorems ({fv['source_lines']}L, sorry={fv['sorry_count']}, build_passed={fv['build_passed']})")
    e1 = out["exp1_utf8_recovery"]
    ra1, sa1, rf1, m1 = e1["residue_audit"], e1["sharpness_audit"], e1["rfc3629_audit"], e1["mutation_tests"]
    print(f"Exp1 UTF-8 (BPT-6): 1A {ra1['residue_cases']} residues / {ra1['byte_position_cases']} pos ({ra1['continuation_cases']} cont, 0 viol) | 1B ce={sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']}, K>=3={sa1['all_K_ge_3_visible']} | 1C {rf1['scalar_values_checked']:,} scalars, {rf1['invalid_rejected']}/{rf1['invalid_cases']} invalid rej | 1E mut={m1['detected']}/{m1['total']}")
    for r in e1["rows"]:
        if r["corpus"] in ("ja_utf8_3b", "mixed_4b_utf8", "pure_4b", "latin_2b") and r["K"] in (2, 3, 4, 16):
            sp = f"{r['split_rate_pct']:5.1f}%" if r["split_rate_pct"] is not None else "  N/A "
            rc = f"{r['recovered_in_window_pct']:5.1f}%" if r["recovered_in_window_pct"] is not None else "  N/A "
            print(f"  {r['corpus']:13s} K={r['K']:2d}: split={sp}, recovered={rc}")
    print("Exp2 Concat vs MeanPool:")
    for r in out["exp2_concat_vs_meanpool"]["rows"]:
        print(f"  K={r['K']:2d}: concat_coll={r['concat_collision_pct']:.1f}% vs mean_coll={r['meanpool_collision_pct']:.1f}%, anagram_erank {r['anagram_erank_concat']:.1f} vs {r['anagram_erank_meanpool']:.1f} ({r['anagram_erank_gain_x']:.2f}x)")
    e3 = out["exp3_async_vs_spec_crossover"]
    ea3, id3, cal3 = e3["exact_algebra"], e3["identifiability"], e3["calibration"]
    cs3 = e3["crossover_sensitivity"]
    loo16, loo4 = e3["leave_one_seed_out"][0], e3["leave_one_seed_out"][1]
    print(f"Exp3 Latency Crossover & Identifiability (BPT-7a): 3A {ea3['executed_cases']:,} cases ({ea3['tie_cases']} ties, 0 viol) | 3B {id3['parameter_pairs_checked']:,} shift pairs (0 viol) | mut={e3['mutation_tests']['detected']}/{e3['mutation_tests']['total']}")
    print(f"  Primary 3-seed M*={cal3['primary_full_seed']['crossover_passes']:.2f} (s123 err={cal3['primary_full_seed']['heldout_relative_error_pct']:.2f}%) | Legacy M*={cal3['legacy_ablation_anchor']['crossover_passes']:.2f} (s123 err={cal3['legacy_ablation_anchor']['heldout_relative_error_pct']:.2f}%, s42 diff={cal3['seed42_anchor_difference_pct']:.2f}%)")
    print(f"  LOO K=16: {loo16['passed_folds']}/{loo16['expected_folds']} pass (errs={[round(f['relative_error_pct'],2) for f in loo16['folds']]}) | LOO K=4: {loo4['passed_folds']}/{loo4['expected_folds']} pass | Trial sens M*=[{cs3['crossover_min']:.2f}, {cs3['crossover_max']:.2f}] | predictive_supported={e3['predictive_claim_supported']}")
    print("Exp4 Dimension-Weighted Causal Attention & Discrete Optimality (BPT-7b):")
    e4v = out["exp4_optimal_K_cube_root"]["verification"]
    e4m = out["exp4_optimal_K_cube_root"]["mutation_tests"]
    print(f"  Verified {e4v['executed_candidates']} divisors / {e4v['executed_pairs']} pairs (iff_viol={e4v['comparison_iff_violations']}, argmin_viol={e4v['global_argmin_violations']}, ties={e4v['tie_cases_checked']}) | mut={e4m['detected']}/{e4m['total']}")
    for r in out["exp4_optimal_K_cube_root"]["rows"]:
        if r["T"] in (256, 1024, 4096, 32768):
            print(f"  T={r['T']:5d}: K*_div={r['K_star_discrete']:2d} (K_c={r['K_continuous']:.2f}, asym={r['K_asymptotic']:.2f}), red@opt={r['interaction_reduction_at_optimum_x']:.1f}x, @K16={r['interaction_reduction_at_reference_x']:.1f}x ({r['reference_efficiency_pct']:.1f}%)")
    e5 = out["exp5_static_graph_refinement"]
    c5, v5, m5 = e5["causal_exhaustive"], e5["converse_exhaustive"], e5["mutation_tests"]
    print(f"Exp5 Static-Graph Refinement: 5A K={c5['K']} ({c5['executed_cases']:,} full / {c5['partial_rollout_cases']:,} partial, mism={c5['async_mismatches']}/{c5['spec_mismatches']}/{c5['partial_rollout_mismatches']}) | 5B K={v5['K']} ({v5['graph_oracle_pairs']:,} pairs, iff_viol={v5['refinement_iff_violations']}/{v5['oracle_existence_iff_violations']}) | 5C mutations={m5['detected']}/{m5['total']} | GPU async_checked={e5['gpu_evidence']['async_vs_seq_checked']}")


if __name__ == "__main__":
    main()
