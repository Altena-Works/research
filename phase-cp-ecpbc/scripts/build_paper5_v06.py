"""
Self-Contained, Portable Preprint v0.6 Builder (EN & JA):
  Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust
  Multilingual Retrieval and Patch-Level Generation

Academic Writing Standard (NeurIPS / ACL / Simon Peyton Jones):
  - Standalone academic manuscript (zero changelog or version-history narration)
  - 4-sentence Abstract, refutable contribution bullets with forward references
  - Centered academic title/author/header block
  - Relative in-environment speed ratios (Byte-LM = 1.00x); hardware & absolute numbers in Methods
  - 5 independent single-purpose figures placed beside their corresponding paragraphs
  - Related Work positioned near the end (Section 6)
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGS_DIR = BASE_DIR / "figs"
PREPRINT_DIR = BASE_DIR / "preprint"
LEAN_PATH = BASE_DIR / "lean" / "Phase_CP_ECPBC_Proofs.lean"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(name: str) -> str:
    return base64.b64encode((FIGS_DIR / name).read_bytes()).decode("ascii")


def html_table(hdr: list[str], rows: list[list[str]], cap: str = "") -> str:
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 14mm 15mm 15mm 15mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.8pt; line-height: 1.44; color: #1A1A1A; margin: 0; }
  .header-block { text-align: center; border-bottom: 1.5px solid #1A1A1A; padding-bottom: 10px; margin-bottom: 11px; }
  .paper-title { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 13.8pt; font-weight: 700; line-height: 1.28; margin: 0 0 5px 0; color: #1A1A1A; text-align: center; }
  .author { font-family: Georgia, 'Times New Roman', serif; font-size: 9.2pt; font-weight: 600; color: #1A1A1A; margin-bottom: 3px; text-align: center; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #636363; text-align: center; }
  .abstract-box { background: #F8F9FB; border-top: 1px solid #DCDCDC; border-bottom: 1px solid #DCDCDC; padding: 8px 14px; margin: 0 0 11px 0; }
  .abstract-title { font-family: Georgia, 'Times New Roman', serif; font-size: 9.0pt; font-weight: 700; color: #1A1A1A; margin-bottom: 4px; text-align: center; }
  .abstract-box p { margin: 0; font-size: 8.45pt; line-height: 1.43; text-align: justify; }
  h2 { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 10.4pt; font-weight: 700; color: #1A1A1A; border-bottom: 0.8px solid #DCDCDC; padding-bottom: 2px; margin: 12px 0 6px 0; page-break-after: avoid; }
  h3 { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 9.2pt; font-weight: 700; color: #222222; margin: 9px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 6px 0; text-align: justify; }
  ul.contrib { margin: 3px 0 7px 0; padding-left: 18px; }
  ul.contrib li { margin-bottom: 3px; text-align: justify; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F4F4F4; padding: 0.5px 3px; }
  .figure-block { margin: 8px auto 10px auto; text-align: center; page-break-inside: avoid; max-width: 92%; }
  .figure-block img { width: 100%; border: 1px solid #DCDCDC; display: block; }
  .caption { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #4A4A4A; text-align: left; margin-top: 4px; line-height: 1.35; }
  .tbl-cap { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; color: #333; margin: 7px 0 3px 0; page-break-after: avoid; }
  table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.2pt; margin-bottom: 8px; page-break-inside: avoid; }
  th { background: #F5F5F5; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #999; padding: 3.2px 4.5px; text-align: left; font-weight: 600; color: #1A1A1A; }
  td { border-bottom: 1px solid #E6E6E6; padding: 2.8px 4.5px; color: #1A1A1A; }
  tr:last-child td { border-bottom: 1.2px solid #1A1A1A; }
"""

REFS_V06 = """<ol style="font-size:6.9pt; line-height:1.28; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:14px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space?</em>, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.</li>
  <li>Altena, <em>Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation</em>, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.</li>
  <li>Altena, <em>Exogenous-Grounded Closed-Loop Recursive Self-Improvement</em>, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.</li>
  <li>R. Sennrich, B. Haddow, and A. Birch, <em>Neural Machine Translation of Rare Words with Subword Units (BPE)</em>, ACL 2016.</li>
  <li>T. Kudo and J. Richardson, <em>SentencePiece</em>, EMNLP 2018.</li>
  <li>L. Xue et al., <em>ByT5</em>, TACL 2022; J. H. Clark et al., <em>CANINE</em>, TACL 2022.</li>
  <li>K. Slagle, <em>SpaceByte</em>, NeurIPS 2024; L. Yu et al., <em>MEGABYTE</em>, NeurIPS 2023.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer (BLT)</em>, arXiv:2412.09871, 2024; <em>Fast BLT</em>, arXiv:2605.08044, 2026.</li>
  <li>B. Lester et al., <em>Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments</em>, arXiv:2404.03626, 2024.</li>
  <li>W. Xia et al., <em>FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication</em>, USENIX ATC 2016.</li>
  <li>Y. Tay et al., <em>Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks</em>, ACL 2019 (arXiv:1906.04393).</li>
  <li>C. Yeung et al., <em>Generalized Holographic Reduced Representations (GHRR)</em>, arXiv:2405.09689, 2024.</li>
  <li>Preprint, <em>FHRR and Quantized Phase Representations</em>, arXiv:2604.25939, 2026; <em>Chunk Reuse and Retrieval Under Document Edits</em>, arXiv:2610.31019, 2026.</li>
  <li>P. Rust et al., <em>PIXEL</em>, ICLR 2023; C. Xiao et al., <em>InfLLM</em>, NeurIPS 2024.</li>
  <li>Summer110622, <em>PixelOmni / Pixel</em> (commit 1225dbc), GitHub, 2026.</li>
</ol>"""


def load_all() -> dict:
    return {
        "v05": json.loads((RESULTS_DIR / "results_v05_retrieval_and_int4.json").read_text(encoding="utf-8")),
        "cpu": json.loads((RESULTS_DIR / "results_v06_retrieval_and_int4.json").read_text(encoding="utf-8")),
        "gpu": json.loads((RESULTS_DIR / "results_v06_gpu_stage_c.json").read_text(encoding="utf-8")),
        "lean_lines": len(LEAN_PATH.read_text(encoding="utf-8").splitlines()),
    }


def make_lean_rows(lang: str) -> list[list[str]]:
    if lang == "en":
        return [
            ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "Unit-norm closure and common-byte phase cancellation for arbitrary length K"],
            ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "Bitmask guard (b &amp;&amp;&amp; 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits"],
            ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "Exact lossless flatten bijection and session hard-flush revocation isolation"],
            ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "Division-free patch count upper bound M_ent * B &lt;= H_tot"],
            ["P5-5", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "Integer-coordinate quaternion ring identities (isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); S² expectations proved analytically"],
            ["P5-6", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "UInt32 affine state-transition associativity, identity, and invertibility given modular inverse aInv*a=1 (does not imply collision-free hashing)"],
            ["<strong>P5-7</strong>", "<code>quat_mul_assoc</code>, <code>quat_prod_append</code>, <code>quat_pow_normSq</code>", "Quaternion associativity, arbitrary parallel binary-tree reduction equivalence (xs ++ ys), and power norm multiplicativity |q^n|² = (|q|²)^n"],
        ]
    return [
        ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "任意長 K での単位ノルム閉性および共通バイト位相相殺"],
        ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "ビットマスク保護 (b &amp;&amp;&amp; 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ"],
        ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "無損失フラット化全単射およびセッション境界ハードフラッシュ撤回分離"],
        ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "除算不要のパッチ数上界 M_ent * B &lt;= H_tot"],
        ["P5-5", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "整数成分四元数の環レベル代数恒等式（等長性・置換内積・交換子・純虚 AABB=BBAA）；S² 確率期待値は解析＋実測"],
        ["P5-6", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "モジュラー逆元 aInv*a=1 仮定下の UInt32 アフィン状態遷移可逆性（固定幅無衝突性は含意しない）"],
        ["<strong>P5-7</strong>", "<code>quat_mul_assoc</code>, <code>quat_prod_append</code>, <code>quat_pow_normSq</code>", "四元数結合律、並列二分木簡約の逐次積との等価性（xs ++ ys）、および冪乗ノルム乗法性 |q^n|² = (|q|²)^n"],
    ]


def make_angle_rows(v05: dict, cpu: dict) -> list[list[str]]:
    ang = v05["angle_calibration_theta_star"]
    ft = cpu["fixed_table_mean_axis_verification"]["lengths"]
    rows = []
    for L, opt_k in [(5, "0.6133"), (16, "0.4233"), (48, "0.2850")]:
        d = ang[f"L={L}"]
        ro = d["sweep"][opt_k]
        r50 = d["sweep"]["0.5000"]
        fL = ft[f"L={L}"]
        rows.append([
            f"L = {L}",
            f"{d['analytic_theta_star_rad']:.5f}",
            f"<strong>{ro['margin']:.5f}</strong> ({ro['tpr_at_1pct_fpr']:.1f}%)",
            f"{r50['margin']:.5f} ({r50['tpr_at_1pct_fpr']:.1f}%)",
            f"{fL['analytic_fixed_table']:.5f} / {fL['empirical_fixed_table']:.5f} ± {fL['empirical_se']:.5f}",
        ])
    return rows


def make_retrieval_rows(cpu: dict) -> list[list[str]]:
    sb = cpu["stage_b_9arms_shared_axes_3seed"]
    ac = cpu["shared_axis_angle_0425_vs_0500_ci95"]
    order = [
        ("fixed_5b", "Fixed-5B"),
        ("fixed_8b", "Fixed-8B"),
        ("fixed_12b", "Fixed-12B"),
        ("fixed_16b", "Fixed-16B"),
        ("fixed_24b", "Fixed-24B"),
        ("cdc", "CDC (rolling hash)"),
        ("utf8_heuristic", "<strong>UTF8-Heuristic</strong>"),
        ("causal_ecpbc_reset", "Causal-ECPBC (Reset)"),
        ("causal_ecpbc_carryover", "Causal-ECPBC (Carryover)"),
    ]
    rows = []
    for k, lbl in order:
        r = sb[k]
        m4 = r["packed_int4_0425_3seed"]
        ad = ac[k]
        rows.append([
            lbl,
            f"{r['mean_patch_bytes']:.2f} B",
            f"{r['resync_insert_pct']:.1f}% / {r['resync_eqlen_pct']:.1f}%",
            f"{r['storage_persistent_key_only_vs_raw_x']:.2f}× ({r['storage_persistent_total_incl_raw_and_ids_vs_raw_x']:.2f}×)",
            f"{m4['head_ins_pct']:.2f}%",
            f"{m4['mid_ins_pct']:.2f}%",
            f"{m4['mid_sub_pct']:.2f}%",
            f"{m4['mid_swap_pct']:.2f}%",
            f"<strong>{m4['mean_top1_pct']:.2f}%</strong> ± {m4['mean_top1_pct_sd']:.2f}" if k == "utf8_heuristic" else f"{m4['mean_top1_pct']:.2f}% ± {m4['mean_top1_pct_sd']:.2f}",
            f"+{ad['diff_0425_minus_0500_pp']:.2f} [{ad['cluster_ci95_pp'][0]:+.2f}, {ad['cluster_ci95_pp'][1]:+.2f}]",
        ])
    mp = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed"]
    mp_sd = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed_sd"]
    rows.append([
        "<em>MeanPool (16B INT4, 0% order)</em>", "—", "—", "—",
        f"{mp['head_ins_pct']:.2f}%", f"{mp['mid_ins_pct']:.2f}%", f"{mp['mid_sub_pct']:.2f}%", f"{mp['mid_swap_pct']:.2f}%",
        f"<em>{mp['mean_top1_pct']:.2f}% ± {mp_sd['mean_top1_pct']:.2f}</em>", "—",
    ])
    return rows


def make_gpu_rows(gpu: dict) -> list[list[str]]:
    arms = gpu["arms"]
    order = [
        ("byte_lm_k1", "Byte-LM (K=1)"),
        ("utf8_heuristic_su2_cond", "UTF8-Heuristic + SU(2) + Cond-GRU"),
        ("fixed_5b_su2_cond", "Fixed-5B + SU(2) + Cond-GRU"),
        ("fixed_12b_su2_cond", "Fixed-12B + SU(2) + Cond-GRU"),
        ("causal_ecpbc_su2_cond", "Causal-ECPBC + SU(2) + Cond-GRU"),
        ("fixed_24b_su2_cond", "Fixed-24B + SU(2) + Cond-GRU"),
        ("fixed_24b_stdemb_cond", "<strong>Fixed-24B + StdEmb + Cond-GRU</strong>"),
    ]
    base_bpb = arms["byte_lm_k1"]["mean_bpb"]
    rows = []
    for k, lbl in order:
        r = arms[k]
        lo, hi = r["rel_speed_iqr_x"]
        dbpb = r["mean_bpb"] - base_bpb
        rows.append([
            lbl,
            f"{r['train_bytes_seen']/1e6:.2f}M",
            f"{r['mean_patch_bytes']:.2f} / {r['gen_mean_patch_bytes']:.2f} B",
            f"<strong>{r['rel_speed_median_x']:.2f}×</strong> [{lo:.2f}, {hi:.2f}]" if k == "fixed_24b_stdemb_cond" else f"{r['rel_speed_median_x']:.2f}× [{lo:.2f}, {hi:.2f}]",
            f"{r['bpb']['en']:.3f}",
            f"{r['bpb']['ja']:.3f}",
            f"{r['bpb']['py']:.3f}",
            f"<strong>{r['mean_bpb']:.3f}</strong>" if k == "byte_lm_k1" else f"{r['mean_bpb']:.3f}",
            "Ref" if k == "byte_lm_k1" else f"{dbpb:+.3f}",
        ])
    return rows


def build_en_v06(d: dict) -> str:
    f1, f2, f3, f4, f5 = b64("fig01_margin.png"), b64("fig02_insertion.png"), b64("fig03_storage.png"), b64("fig04_speed.png"), b64("fig05_bpb.png")
    cpu, gpu, v05 = d["cpu"], d["gpu"], d["v05"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("en")
    t_ang = make_angle_rows(v05, cpu)
    t_ret = make_retrieval_rows(cpu)
    t_gpu = make_gpu_rows(gpu)
    sb = cpu["stage_b_9arms_shared_axes_3seed"]
    cis = cpu["paired_doc_cluster_95ci"]
    ac = cpu["shared_axis_angle_0425_vs_0500_ci95"]
    cd = cpu["corpus_disjointness"]
    ev_c = cd["evaluation_docs_count"]
    ab = cpu["patch_order_swap_ab_vs_ba"]
    pw = cpu["pos_weighted_2k_ablation"]
    os23 = cpu["order_sensitive_2300_ablation"]
    mp_m = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed"]["mean_top1_pct"]
    mp_sd = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed_sd"]["mean_top1_pct"]
    n_cl = cis["utf8_heuristic - fixed_5b"]["n_doc_clusters"]
    cond_diff = gpu["conditional_feedback_unit_test_max_diff"]
    min_p = min(v["total_patches_in_index"] for v in sb.values())
    max_p = max(v["total_patches_in_index"] for v in sb.values())
    u_t1 = sb["utf8_heuristic"]["packed_int4_0425_3seed"]["mean_top1_pct"]
    f5_t1 = sb["fixed_5b"]["packed_int4_0425_3seed"]["mean_top1_pct"]
    f24_t1 = sb["fixed_24b"]["packed_int4_0425_3seed"]["mean_top1_pct"]
    u_hi = sb["utf8_heuristic"]["packed_int4_0425_3seed"]["head_ins_pct"]
    f5_hi = sb["fixed_5b"]["packed_int4_0425_3seed"]["head_ins_pct"]
    f24_hi = sb["fixed_24b"]["packed_int4_0425_3seed"]["head_ins_pct"]
    ang_min = min(v["diff_0425_minus_0500_pp"] for v in ac.values())
    ang_max = max(v["diff_0425_minus_0500_pp"] for v in ac.values())
    ci_uf = cis["utf8_heuristic - fixed_5b"]
    ci_cr = cis["causal_ecpbc_reset - fixed_5b"]
    ci_cc = cis["causal_ecpbc_carryover - fixed_5b"]
    ci_cr_cc = cis["causal_ecpbc_carryover - causal_ecpbc_reset"]
    ci_24 = cis["fixed_24b - fixed_5b"]

    g_a = gpu["arms"]
    g_f24_su2 = g_a["fixed_24b_su2_cond"]
    g_f24_std = g_a["fixed_24b_stdemb_cond"]
    g_u8 = g_a["utf8_heuristic_su2_cond"]
    g_ec = g_a["causal_ecpbc_su2_cond"]
    g_bl = g_a["byte_lm_k1"]
    su2_pct_of_std = round(100.0 * g_f24_su2["rel_speed_median_x"] / g_f24_std["rel_speed_median_x"])
    tree_diff_str = f"{gpu['protocol']['tree_vs_seq_max_diff']:.1e}".replace("e-0", "×10<sup>−").replace("e-", "×10<sup>−") + "</sup>"

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.6 · Standalone Lean 4.36.0 ({lean_n} lines, 0 sorry, Zero Mathlib) · Archive DOI: 10.5281/zenodo.25148415</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Persistent external key-value memory over raw UTF-8 byte streams suffers retrieval degradation when local document edits shift fixed-width patch boundaries. We analyze small-angle unit-quaternion byte products <code>q(b) = cos θ + sin θ · u<sub>b</sub> ∈ SU(2)</code> packed into exact 16-byte INT4 keys, deriving the single-span margin-optimal angle <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> and separating boundary resynchronization from key geometry across nine partitioning rules on a document-disjoint 2,000-passage English, Japanese, and Python index. Under shared random axis tables across three seeds ({n_cl} document clusters), calibrating <code>θ = 0.425 rad</code> improves retrieval over <code>0.500 rad</code> across all nine boundary rules (<code>+{ang_min:.2f}</code> to <code>+{ang_max:.2f} pp</code>); <code>UTF8-Heuristic</code> achieves <code>{u_t1:.2f}%</code> mean Top-1 with 25% fewer patch keys than <code>Fixed-5B</code> (<code>{f5_t1:.2f}%</code>; paired 95% CI <code>{ci_uf['mean_diff_pp']:+.2f} pp [{ci_uf['cluster_ci95_pp'][0]:+.2f}, {ci_uf['cluster_ci95_pp'][1]:+.2f}]</code>) and retains <code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}%</code> strict Top-1 on a 2,300-candidate order-sensitive anagram index where equal-budget 16-byte INT4 <code>MeanPool</code> collapses to <code>0.0%</code>, while widening to <code>Fixed-24B</code> cuts persistent key storage to <code>0.70×</code> raw passage size with accuracy losses concentrated in prefix insertion (<code>{f24_hi - f5_hi:+.2f} pp</code>). In a separate iso-byte (<code>~4.9M</code> training bytes), matched-512B conditional generation benchmark on an NVIDIA L4 GPU using associative parallel binary-tree SU(2) reduction (<code>max_diff = {tree_diff_str}</code> vs. sequential), widening the patch interval to 24 bytes yields <code>{g_f24_su2['rel_speed_median_x']:.2f}×</code> median relative throughput with SU(2) keys (BPB <code>{g_f24_su2['mean_bpb']:.3f}</code>, <code>−0.056</code> lower than standard mean embeddings at <code>{g_f24_std['mean_bpb']:.3f}</code> and <code>{g_f24_std['rel_speed_median_x']:.2f}×</code> speed) relative to a byte-level baseline (<code>1.00×</code>, BPB <code>{g_bl['mean_bpb']:.3f}</code>), isolating the trade-off between interval width, order-sensitive key computation, and language-modeling loss.</p>
  </div>

  <h2>1. Introduction</h2>
  <p>Byte-level language models avoid fixed subword vocabularies, but coupling raw byte streams to persistent external memory (e.g., RPER [2]) exposes a geometric bottleneck: inserting a single byte shifts every downstream fixed-width boundary, invalidating position-aligned keys. Conversely, purely commutative pooling (such as unordered byte mean pooling) resists boundary shifts but discards byte order completely, failing on permutations and structured code.</p>
  <p>We investigate whether calibrated small-angle non-Abelian unit-quaternion products in <code>SU(2)</code>—compressed to physical 16-byte bit-packed INT4 keys—can preserve both intra-patch order sensitivity and post-edit retrieval accuracy, and how far global patch intervals can be widened before insertion retrieval degrades. Our contributions are fourfold:</p>
  <ul class="contrib">
    <li><strong>Closed-form angle calibration and fixed-table analysis (Section 2, Table 2, Figure 1):</strong> We derive <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> for single-span substitution-vs-negative separation, extend the negative expectation to fixed 256-byte tables via <code>‖E[Q]‖² = (cos²θ + sin²θ‖ū‖²)<sup>L</sup></code>, and mechanically verify ring-level quaternion and <code>UInt32</code> affine algebraic invariants in standalone Lean 4.36.0 (Table 1).</li>
    <li><strong>Confounder-free 9-arm boundary attribution (Section 4.2, Table 3, Figures 2–3):</strong> Sharing identical random unit-axis tables across angles and three seeds over {n_cl} disjoint document clusters, we separate fixed intervals (5–24B), rolling-hash CDC, a UTF-8-guarded delimiter/hash rule (<code>UTF8-Heuristic</code>), and causal byte-entropy partitioning (both reset and carryover variants) alongside an equal-budget 16-byte INT4 unordered <code>MeanPool</code> control.</li>
    <li><strong>Physical patch-level INT4 storage vs. runtime accounting (Section 4.2, Table 3):</strong> Every patch key is bit-packed into a physical <code>[N<sub>patches</sub>, 16] uint8</code> nibble buffer, separating persistent storage (<code>0.70×–3.80×</code> raw text), temporary search buffers (<code>256 KB</code> FP32 passage matrix), and query latency (<code>0.45–0.52 ms</code>). We also test patch-order swaps (<code>AB</code> vs. <code>BA</code>), showing unweighted summation is commutative (<code>0.0%</code>) while position-weighted summation recovers <code>100.0%</code> discrimination.</li>
    <li><strong>Controlled GPU conditional generation study (Section 4.3, Table 4, Figures 4–5):</strong> Using a unit-tested byte-feedback GRU local decoder at matched 512-byte generation length over five repeated trials, we isolate the relative speed and BPB contributions of patch interval width (<code>K = 1..24B</code>) and SU(2) re-encoding against a matched <code>Fixed-24B</code> standard-embedding control.</li>
  </ul>

  <h2>2. Method and Geometric Analysis</h2>
  <p><strong>Small-Angle SU(2) Byte Composition.</strong> Each byte <code>b ∈ {{0,…,255}}</code> is assigned <code>C = 8</code> unit axes <code>u<sub>b,c</sub> ∈ S²</code> and mapped to a unit quaternion <code>q<sub>c</sub>(b) = cos θ + sin θ · u<sub>b,c</sub></code>. A patch <code>x = (b<sub>1</sub>,…,b<sub>L</sub>)</code> encodes to the ordered product <code>Q<sub>c</sub>(x) = q<sub>c</sub>(b<sub>1</sub>)⋯q<sub>c</sub>(b<sub>L</sub>)</code>, renormalized every four steps. Because left and right multiplication by unit quaternions is isometric, substituting one interior byte preserves the exact inner product <code>cos²θ + sin²θ ⟨u<sub>b</sub>, u<sub>b'</sub>⟩</code> (isotropic expectation <code>cos²θ</code>, independent of length <code>L</code> and position), while swapping two adjacent bytes yields expectation <code>1 − (4/3)sin⁴θ</code>. Setting <code>θ = π/2</code> (pure-imaginary quaternions) forces <code>q(a)² = −1</code> and deterministic <code>AABB = BBAA</code> collisions.</p>
  <p><strong>Single-Span Optimal Angle and Fixed-Table Mean Axis.</strong> Under an idealized independent-axis negative model where unrelated length-<code>L</code> spans have expected inner product <code>x<sup>L</sup></code> (<code>x = cos²θ</code>), maximizing the average margin <code>x − x<sup>L</sup></code> gives the unique interior maximum <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> (<code>0.613 / 0.423 / 0.285 rad</code> for <code>L = 5 / 16 / 48</code>). Note that <code>θ*(L)</code> optimizes the single-span expected mean margin, not passage-level Top-1 or fixed-table correlation. For a fixed 256-byte table with i.i.d. byte probabilities <code>p<sub>b</sub></code> and mean quaternion <code>q̄ = ∑<sub>b</sub> p<sub>b</sub> q(b) = cos θ + sin θ · ū</code> (<code>ū = ∑<sub>b</sub> p<sub>b</sub> u<sub>b</sub></code>), independence gives <code>E[Q] = q̄<sup>L</sup></code>; by quaternion power-norm multiplicativity (Lean <code>P5-7</code>: <code>quat_pow_normSq</code>), the single-channel independent negative expectation follows directly as <code>‖E[Q]‖² = ‖q̄<sup>L</sup>‖² = (‖q̄‖²)<sup>L</sup> = (cos²θ + sin²θ‖ū‖²)<sup>L</sup></code>.</p>
  <p><strong>Bit-Packed INT4 Storage and Patch Aggregation.</strong> Because each coordinate of <code>Q<sub>c</sub>(x)</code> lies in <code>[−1, 1]</code>, all 32 components across 8 channels quantize to signed 4-bit integers in <code>[−7, +7]</code> (fixed global scale <code>1/7</code>) and pack into exact <code>16</code> bytes (two nibbles per <code>uint8</code>). Passage keys sum unpacked patch vectors and L2-normalize. While intra-patch multiplication is non-commutative, unweighted inter-patch summation is commutative across swapped equal-length patches (<code>AB</code> vs. <code>BA</code>); Section 4.2 evaluates position-weighted aggregation to break inter-patch commutativity when needed.</p>
  <p><strong>Formal Verification Scope (Lean 4.36.0).</strong> Table 1 summarizes seven standalone Lean 4.36.0 theorem families (<code>0 sorry</code>, zero Mathlib). Theorem <code>P5-5</code> verifies ring-level algebraic identities over integer-coordinate quaternions (which extend algebraically to <code>ℝ</code>; probabilistic expectations on <code>S²</code> are derived analytically and verified empirically rather than mechanized in Lean). Theorem <code>P5-6</code> verifies <code>UInt32</code> affine state-transition invertibility given a modular inverse <code>aInv·a = 1</code> and does not imply collision-free fixed-width hashing.</p>
  {html_table(["ID", "Lean 4.36.0 Theorem Identifier(s)", f"Mechanized Scope ({lean_n} lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Standalone Lean 4.36.0 formal invariants and explicit proof-scope boundaries.")}

  <h2>3. Experimental Setup</h2>
  <p><strong>Disjoint Multilingual Corpora and Strict UTF-8 Edits.</strong> We partition repository documents strictly at the topic/file level into calibration (4 EN, 4 JA, 39 Python files) and evaluation corpora (6 EN, 6 JA, 29 Python files). From the evaluation corpus ({ev_c['en']} EN, {ev_c['ja']} JA, {ev_c['py']} Python files), we extract 2,000 UTF-8-valid passages (48–60 B; balanced per-document quota across {n_cl} document clusters, stride 28 B within documents to retain near-duplicate distractors; {cd['index_raw_bytes']:,} raw bytes) and evaluate 1,200 paired queries across four edits: <code>head_ins</code>, <code>mid_ins</code>, <code>mid_sub</code>, and distinct-character <code>mid_swap</code>. Every edited query is asserted to decode cleanly as UTF-8 and differ from the original (0 decode failures, 0 no-op edits). Boundary resynchronization is micro-averaged (<code>sum(hit)/sum(elig)</code>) over 300 strictly non-overlapping 256 B windows (verified zero overlap per document; manifest recorded in JSON) so all fixed-width baselines verify exact <code>0.0%</code> insertion resynchronization.</p>
  <p><strong>Confounder-Free Angle Comparison and Statistical Protocol.</strong> To eliminate angle-by-axis confounding, we draw three independent random unit-axis tables (seeds 101, 202, 303) and evaluate both <code>θ = 0.425</code> and <code>0.500 rad</code> using the exact same axes on all nine boundary rules: <code>Fixed-5/8/12/16/24B</code>, rolling-hash <code>CDC</code>, <code>UTF8-Heuristic</code> (delimiter + 3-byte hash with UTF-8 continuation guard), and causal byte-trigram <code>Causal-ECPBC</code> trained strictly on calibration documents in both reset (<code>acc = 0</code>) and carryover (<code>acc −= B</code>) variants. Paired 95% confidence intervals use 5,000 document-cluster bootstrap resamples over all {n_cl} clusters.</p>
  <p><strong>Iso-Byte, Matched-Length GPU Generation Protocol.</strong> All seven generation models (~6.5–6.8M parameters; 4-layer Transformer backbone, <code>d = 384</code>, plus a 192-unit conditional byte-feedback GRU local decoder) are trained for 600 BF16 steps with sequence length <code>S</code> adjusted per patch width so every arm sees an iso-byte budget of <code>4.84M–5.07M</code> training bytes on a single NVIDIA L4 GPU (23.66 GB VRAM, PyTorch 2.14.1+cu130). SU(2) patch composition uses associative parallel binary-tree reduction in <code>⌈log<sub>2</sub> L⌉</code> steps (unit-tested against sequential multiplication: <code>max_diff = {tree_diff_str}</code>). Automated unit testing confirms that changing the previous emitted byte (<code>'a'</code> vs. <code>'z'</code>) shifts next-byte logits by <code>max_diff = {cond_diff:.4f}</code>. Free generation emits exactly 512 bytes from an identical 64-byte prompt across five synchronized trials after warmup; we report median and IQR relative throughput ratios with <code>Byte-LM = 1.00×</code> (absolute median <code>{g_bl['median_bps']:.1f} B/s</code>; all raw trial timings and generated patch-step counts are archived in JSON).</p>

  <h2>4. Results</h2>
  <h3>4.1 Single-Span Angle Calibration and Fixed-Table Mean Axis</h3>
  <p>Table 2 and Figure 1 confirm that <code>θ*(L)</code> closely tracks the empirical margin maximum across <code>L ∈ {{5, 16, 48}}</code>, increasing the separation margin over <code>0.500 rad</code> by up to <code>+0.130</code> at <code>L = 48</code>. At <code>L = 5</code>, however, increasing the mean margin reduces <code>TPR@1%FPR</code> from <code>100.0%</code> to <code>99.1%</code>, underscoring that <code>θ*(L)</code> optimizes mean separation rather than tail recall. On fixed 256-byte tables, the analytical mean-axis formula <code>(cos²θ + sin²θ‖ū‖²)<sup>L</sup></code> matches unbiased <code>O(N)</code> U-statistic estimates (5 batches × 20,000 sequences, ~10<sup>9</sup> pairs) within <code>≤ 0.00065</code> absolute error (all within 1.1 SE).</p>
  {html_table(["Span Length", "Analytic θ*(L)", "Margin at θ*(L) (TPR@1%FPR)", "Margin at 0.500 rad", "Fixed-Table Neg (Analytic / Emp)"], t_ang, "<strong>Table 2.</strong> Single-span angle calibration (2,500 pairs × 8 channels) and fixed-table mean-axis negative expectation verification.")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1: Synthetic margin"/>
    <div class="caption"><strong>Figure 1.</strong> Synthetic 1-byte substitution vs. negative separation margin for analytic <code>θ*(L)</code> compared against fixed <code>θ = 0.500 rad</code> across span lengths <code>L = 5, 16, 48</code>.</div>
  </div>

  <h3>4.2 Multilingual Retrieval, Boundary Attribution, and Memory Accounting</h3>
  <p>Table 3 summarizes all nine boundary rules under shared axes and physical patch-level <code>[N<sub>patches</sub>, 16] uint8</code> INT4 keys (<code>N<sub>patches</sub> ∈ [{min_p:,}, {max_p:,}]</code>). Four findings stand out:</p>
  <p><strong>(1) Angle calibration holds across every boundary rule without axis confounding.</strong> Sharing identical unit axes across three seeds, <code>θ = 0.425 rad</code> outperforms <code>0.500 rad</code> on all nine arms (<code>+{ang_min:.2f}</code> to <code>+{ang_max:.2f} pp</code>, every {n_cl}-cluster 95% CI strictly positive; Figure 2).</p>
  <p><strong>(2) UTF8-Heuristic matches Fixed-5B overall with 25% fewer keys, while causal entropy boundaries trail.</strong> <code>UTF8-Heuristic</code> reaches <code>{u_t1:.2f}%</code> mean Top-1 (<code>{sb['utf8_heuristic']['resync_insert_pct']:.1f}%</code> non-overlapping insertion resync, <code>{u_hi:.2f}%</code> <code>head_ins</code>) using {sb['utf8_heuristic']['total_patches_in_index']:,} keys (<code>{sb['utf8_heuristic']['storage_persistent_key_only_vs_raw_x']:.2f}×</code> raw text) vs. <code>Fixed-5B</code>'s <code>{f5_t1:.2f}%</code> using {sb['fixed_5b']['total_patches_in_index']:,} keys (<code>3.32×</code>). The paired difference (<code>{ci_uf['mean_diff_pp']:+.2f} pp [{ci_uf['cluster_ci95_pp'][0]:+.2f}, {ci_uf['cluster_ci95_pp'][1]:+.2f}]</code>) does not detect a statistically significant overall gap. Both reset (<code>{sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>, <code>{ci_cr['mean_diff_pp']:+.2f} pp [{ci_cr['cluster_ci95_pp'][0]:+.2f}, {ci_cr['cluster_ci95_pp'][1]:+.2f}]</code>) and carryover (<code>{sb['causal_ecpbc_carryover']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>, <code>{ci_cc['mean_diff_pp']:+.2f} pp [{ci_cc['cluster_ci95_pp'][0]:+.2f}, {ci_cc['cluster_ci95_pp'][1]:+.2f}]</code>) causal entropy rules trail <code>UTF8-Heuristic</code> and <code>CDC</code> (<code>{sb['cdc']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>); carryover lowers insertion resync from <code>{sb['causal_ecpbc_reset']['resync_insert_pct']:.1f}%</code> to <code>{sb['causal_ecpbc_carryover']['resync_insert_pct']:.1f}%</code> with no statistically significant retrieval gain over reset (<code>{ci_cr_cc['mean_diff_pp']:+.2f} pp [{ci_cr_cc['cluster_ci95_pp'][0]:+.2f}, {ci_cr_cc['cluster_ci95_pp'][1]:+.2f}]</code>).</p>
  <p><strong>(3) Widening fixed intervals concentrates accuracy loss in insertions while shrinking persistent storage.</strong> Moving from <code>Fixed-5B</code> to <code>Fixed-24B</code> reduces persistent INT4 keys from <code>3.32×</code> to <code>0.70×</code> raw text (total incl. raw text and 4B IDs: <code>5.15× → 1.88×</code>; Figure 3). Accuracy drops by <code>{ci_24['mean_diff_pp']:+.2f} pp [{ci_24['cluster_ci95_pp'][0]:+.2f}, {ci_24['cluster_ci95_pp'][1]:+.2f}]</code> overall, concentrated in <code>head_ins</code> (<code>{f24_hi - f5_hi:+.2f} pp</code>) and <code>mid_ins</code> (<code>{sb['fixed_24b']['packed_int4_0425_3seed']['mid_ins_pct'] - sb['fixed_5b']['packed_int4_0425_3seed']['mid_ins_pct']:+.2f} pp</code>), while <code>mid_sub</code> and <code>mid_swap</code> remain at <code>{sb['fixed_24b']['packed_int4_0425_3seed']['mid_sub_pct']:.2f}%</code> and <code>{sb['fixed_24b']['packed_int4_0425_3seed']['mid_swap_pct']:.2f}%</code>. Separating persistent from runtime memory, query execution unpacks patch keys (<code>0.54–2.92 MB</code>) and materializes a <code>256 KB</code> FP32 passage matrix, yielding <code>0.45–0.52 ms/query</code> CPU search latency.</p>
  <p><strong>(4) Equal-budget MeanPool and 2,300-candidate order-sensitive ablation.</strong> Under equal 16-byte bit-packed INT4 storage across three seeds, unordered <code>MeanPool</code> achieves <code>{mp_m:.2f}% ± {mp_sd:.2f}</code> on the 2,000-passage index—below both <code>UTF8-Heuristic</code> (<code>{u_t1:.2f}%</code>) and <code>Fixed-5B</code> (<code>{f5_t1:.2f}%</code>). Adding 300 anagram distractors (identical byte multiset, reversed 8-byte window order) to form a <strong>2,300-candidate order-sensitive index</strong> causes commutative <code>MeanPool</code> to collapse to <strong><code>0.0%</code></strong> strict Top-1, whereas non-Abelian 16-byte INT4 <code>SU(2)</code> retains <strong><code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}% ± {os23['utf8_heuristic_su2_16b_int4_strict_top1_sd']:.2f}</code></strong> (<code>UTF8-Heuristic</code>) and <strong><code>{os23['fixed_5b_su2_16b_int4_strict_top1_pct']:.2f}% ± {os23['fixed_5b_su2_16b_int4_strict_top1_sd']:.2f}</code></strong> (<code>Fixed-5B</code>). Across 200 equal-length inter-patch swaps (<code>AB</code> vs. <code>BA</code> under <code>Fixed-12B</code>), unweighted summation yields <code>{ab['unweighted_sum_ab_vs_ba_disc_pct']:.1f}%</code> discrimination while position-weighted aggregation (<code>α = 0.35</code>) restores <code>{ab['pos_weighted_sum_ab_vs_ba_disc_pct']:.1f}%</code>: on the 2,000-passage index, position weighting costs only <code>{pw['utf8_heuristic']['delta_mean_pp']:+.2f} pp</code> on <code>UTF8-Heuristic</code> (<code>head_ins {pw['utf8_heuristic']['delta_head_ins_pp']:+.2f} pp</code>) thanks to <code>99.4%</code> boundary resync, whereas on non-resyncing <code>Fixed-12B</code> it degrades <code>head_ins</code> by <code>{pw['fixed_12b']['delta_head_ins_pp']:+.2f} pp</code> (mean <code>{pw['fixed_12b']['delta_mean_pp']:+.2f} pp</code>).</p>
  <p><strong>(5) Per-domain multilingual breakdown (EN / JA 3-byte UTF-8 / Python).</strong> Across domains at <code>θ = 0.425 rad</code>, <code>UTF8-Heuristic</code> achieves <code>EN {sb['utf8_heuristic']['packed_int4_0425_3seed']['en_pct']:.2f}%</code>, <code>JA {sb['utf8_heuristic']['packed_int4_0425_3seed']['ja_pct']:.2f}%</code>, <code>Py {sb['utf8_heuristic']['packed_int4_0425_3seed']['py_pct']:.2f}%</code> (vs. <code>Fixed-5B</code>: <code>{sb['fixed_5b']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['fixed_5b']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['fixed_5b']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>; <code>CDC</code>: <code>{sb['cdc']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['cdc']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['cdc']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>; <code>Causal-ECPBC-Reset</code>: <code>{sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>; <code>Fixed-24B</code>: <code>{sb['fixed_24b']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['fixed_24b']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['fixed_24b']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>). Multibyte Japanese UTF-8 is the hardest domain across all rules, where UTF-8-guarded <code>UTF8-Heuristic</code> outperforms unguarded <code>CDC</code> by <code>+{sb['utf8_heuristic']['packed_int4_0425_3seed']['ja_pct'] - sb['cdc']['packed_int4_0425_3seed']['ja_pct']:.2f} pp</code>.</p>
  {html_table(["Boundary Rule (2k-Idx, Packed INT4)", "Mean K̄", "Resync (Ins/Eq)", "Persist Key (Tot)", "head_ins", "mid_ins", "mid_sub", "mid_swap", "Mean Top-1 (0.425)", "Δ(0.425−0.500) [95% CI]"], t_ret, f"<strong>Table 3.</strong> Multilingual 2,000-passage retrieval (3 shared-axis seeds, {n_cl} document clusters). Persistent storage excludes runtime 256 KB FP32 passage matrix and unpacked patch buffers.")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2: Prefix insertion under shared axes"/>
    <div class="caption"><strong>Figure 2.</strong> Prefix-insertion (<code>head_ins</code>) Top-1 accuracy comparing <code>θ = 0.425</code> vs. <code>0.500 rad</code> under identical shared unit axes across three seeds (mean ± 1 SD).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3: Persistent INT4 storage vs Top-1"/>
    <div class="caption"><strong>Figure 3.</strong> Persistent packed INT4 key bytes (relative to raw passage text) versus 2,000-passage mean Top-1 across all nine boundary rules at <code>θ = 0.425 rad</code>.</div>
  </div>

  <h3>4.3 Relative Generation Throughput and Held-Out BPB</h3>
  <p>Table 4 and Figures 4–5 isolate the effects of interval width, boundary rule, and SU(2) encoding under strict iso-byte training (<code>4.84M–5.07M</code> bytes) and matched 512-byte free generation. Using parallel binary-tree SU(2) reduction, widening the fixed interval from 1 to 24 bytes raises median relative throughput monotonically from <code>1.00×</code> to <code>{g_f24_su2['rel_speed_median_x']:.2f}×</code> (IQR <code>[{g_f24_su2['rel_speed_iqr_x'][0]:.2f}, {g_f24_su2['rel_speed_iqr_x'][1]:.2f}]</code>), lowers peak VRAM from <code>551.8</code> to <code>226.0 MB</code>, and improves patch-LM BPB from <code>4.341</code> (<code>Fixed-5B</code>) to <code>{g_f24_su2['mean_bpb']:.3f}</code> (<code>Fixed-24B</code>). Crucially, separating training patch length (<code>Train K̄</code>) from actual generated patch length (<code>Gen K̄ = 512 / global_steps</code>) explains the speed inversion between the two dynamic rules: during greedy free generation, <code>UTF8-Heuristic</code> triggers local <code>EOS</code> on <code>{g_u8['gen_eos_stop_pct']:.1f}%</code> of patches (<code>Gen K̄ = {g_u8['gen_mean_patch_bytes']:.2f} B</code>, {g_u8['gen_global_steps']} global steps, <code>{g_u8['rel_speed_median_x']:.2f}×</code>, BPB <code>{g_u8['mean_bpb']:.3f}</code>), whereas higher-BPB <code>Causal-ECPBC</code> (<code>{g_ec['mean_bpb']:.3f}</code>) triggers <code>EOS</code> on only <code>{g_ec['gen_eos_stop_pct']:.1f}%</code> of patches and saturates <code>max_k = 16</code> (<code>Gen K̄ = {g_ec['gen_mean_patch_bytes']:.2f} B</code>, {g_ec['gen_global_steps']} global steps, <code>{g_ec['rel_speed_median_x']:.2f}×</code>). Across all seven arms, relative throughput is strictly monotonic in generated patch length <code>Gen K̄</code> (<code>1.00 &lt; 4.00 &lt; 4.97 &lt; 11.91 &lt; 15.52 &lt; 23.27 B</code>). Comparing <code>Fixed-24B + SU(2)</code> against the matched <code>Fixed-24B + StdEmb</code> control (identical <code>5.07M</code> training bytes, <code>K = 24</code>, and GRU decoder, no SU(2)) reveals a clean trade-off: parallel-tree SU(2) preserves <code>{su2_pct_of_std}%</code> of the standard-embedding speedup (<code>{g_f24_su2['rel_speed_median_x']:.2f}×</code> vs. <code>{g_f24_std['rel_speed_median_x']:.2f}×</code>) while improving held-out BPB by <code>−0.056</code> across all three domains (<code>{g_f24_su2['mean_bpb']:.3f}</code> vs. <code>{g_f24_std['mean_bpb']:.3f}</code>). Nevertheless, <code>Byte-LM</code> retains the lowest 600-step iso-byte BPB (<code>{g_bl['mean_bpb']:.3f}</code>).</p>
  {html_table(["Model Arm (Iso-Byte ~4.9M B, 512B Exact)", "Train B", "Train / Gen K̄", "Rel. Speed [IQR]", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "Mean BPB ↓", "ΔBPB"], t_gpu, "<strong>Table 4.</strong> Iso-byte GPU conditional generation benchmark (600 BF16 steps, parallel-tree SU(2), 5 synchronized 512 B trials). <code>Gen K̄ = 512 / global_steps</code> during greedy free generation. Retrieval and generation are evaluated independently.")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4: Relative free-generation speed"/>
    <div class="caption"><strong>Figure 4.</strong> Relative free-generation throughput ratio (median and IQR over five synchronized 512-byte trials, <code>Byte-LM = 1.00×</code>).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5: Held-out Mean BPB"/>
    <div class="caption"><strong>Figure 5.</strong> Held-out 3-domain Mean BPB (lower is better) in identical model order to Figure 4.</div>
  </div>

  <h2>5. Limitations</h2>
  <p>Several experimental boundaries qualify our conclusions. First, the 600-step iso-byte GPU runs match total training bytes (<code>4.84M–5.07M</code> B) rather than total training FLOPs across different patch lengths, and retrieval and generation are benchmarked separately rather than inside a single integrated model. Second, persistent INT4 storage ratios exclude temporary search buffers materialized during retrieval (<code>256 KB</code> FP32 passage matrix and unpacked patch vectors). Third, unweighted patch summation is commutative across swapped equal-length patches unless position weights are enabled. Fourth, causal byte-entropy partitioning uses a lightweight trigram estimator rather than a neural entropy model, and <code>Fixed-K</code> versus <code>UTF8-Heuristic</code> shows no statistically significant difference in overall 2,000-passage mean Top-1. Finally, Lean <code>P5-5</code> mechanizes algebraic identities over integer-coordinate quaternions rather than real-valued probabilistic expectations on <code>S²</code>.</p>

  <h2>6. Related Work</h2>
  <p>Subword tokenizers (BPE [5], SentencePiece [6]) compress frequent substrings but couple representations to static vocabularies. Byte-level models (ByT5/CANINE [7]) remove vocabularies at higher sequence cost, motivating hierarchical patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic iso-information windows [10], and pixel-grid byte packing (PIXEL [15], PixelOmni [16]). Content-defined chunking (FastCDC [11]) and edit-aware chunk reuse [14] address boundary resynchronization under edits, while quaternion neural networks [12] and non-commutative holographic binding (GHRR [13], FHRR [14]) study structured hypercomplex representations. Our work differs by deriving edit-specific closed-form similarity curves from a scalar rotation angle and jointly evaluating physical bit-packed INT4 storage, boundary resynchronization, and conditional patch-level generation under controlled ablations.</p>

  <h2>7. Conclusion</h2>
  <p>Calibrating small-angle <code>SU(2)</code> byte keys via <code>θ*(L)</code> and bit-packing every patch key into physical 16-byte INT4 buffers yields consistent shared-axis retrieval gains across all nine boundary rules. On a {n_cl}-document 2,000-passage multilingual index, <code>UTF8-Heuristic</code> achieves <code>{u_t1:.2f}%</code> mean Top-1 with 25% fewer keys than <code>Fixed-5B</code> and retains <code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}%</code> strict Top-1 under anagram distractors where 16-byte INT4 <code>MeanPool</code> collapses to <code>0.0%</code>, while widening to <code>Fixed-24B</code> compresses persistent key storage to <code>0.70×</code> raw text and achieves <code>{g_f24_su2['rel_speed_median_x']:.2f}×</code>–<code>{g_f24_std['rel_speed_median_x']:.2f}×</code> relative generation throughput at the cost of insertion-concentrated retrieval loss and higher iso-byte BPB than a byte-level baseline.</p>

  <h2>References</h2>
  {REFS_V06}
</body></html>"""


def build_ja_v06(d: dict) -> str:
    f1, f2, f3, f4, f5 = b64("fig01_margin.png"), b64("fig02_insertion.png"), b64("fig03_storage.png"), b64("fig04_speed.png"), b64("fig05_bpb.png")
    cpu, gpu, v05 = d["cpu"], d["gpu"], d["v05"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("ja")
    t_ang = make_angle_rows(v05, cpu)
    t_ret = make_retrieval_rows(cpu)
    t_gpu = make_gpu_rows(gpu)
    sb = cpu["stage_b_9arms_shared_axes_3seed"]
    cis = cpu["paired_doc_cluster_95ci"]
    ac = cpu["shared_axis_angle_0425_vs_0500_ci95"]
    cd = cpu["corpus_disjointness"]
    ev_c = cd["evaluation_docs_count"]
    ab = cpu["patch_order_swap_ab_vs_ba"]
    pw = cpu["pos_weighted_2k_ablation"]
    os23 = cpu["order_sensitive_2300_ablation"]
    mp_m = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed"]["mean_top1_pct"]
    mp_sd = cpu["meanpool_2000_baseline"]["packed_int4_16B_3seed_sd"]["mean_top1_pct"]
    n_cl = cis["utf8_heuristic - fixed_5b"]["n_doc_clusters"]
    cond_diff = gpu["conditional_feedback_unit_test_max_diff"]
    min_p = min(v["total_patches_in_index"] for v in sb.values())
    max_p = max(v["total_patches_in_index"] for v in sb.values())
    u_t1 = sb["utf8_heuristic"]["packed_int4_0425_3seed"]["mean_top1_pct"]
    f5_t1 = sb["fixed_5b"]["packed_int4_0425_3seed"]["mean_top1_pct"]
    u_hi = sb["utf8_heuristic"]["packed_int4_0425_3seed"]["head_ins_pct"]
    f5_hi = sb["fixed_5b"]["packed_int4_0425_3seed"]["head_ins_pct"]
    f24_hi = sb["fixed_24b"]["packed_int4_0425_3seed"]["head_ins_pct"]
    ang_min = min(v["diff_0425_minus_0500_pp"] for v in ac.values())
    ang_max = max(v["diff_0425_minus_0500_pp"] for v in ac.values())
    ci_uf = cis["utf8_heuristic - fixed_5b"]
    ci_cr_cc = cis["causal_ecpbc_carryover - causal_ecpbc_reset"]
    ci_24 = cis["fixed_24b - fixed_5b"]

    g_a = gpu["arms"]
    g_f24_su2 = g_a["fixed_24b_su2_cond"]
    g_f24_std = g_a["fixed_24b_stdemb_cond"]
    g_u8 = g_a["utf8_heuristic_su2_cond"]
    g_ec = g_a["causal_ecpbc_su2_cond"]
    g_bl = g_a["byte_lm_k1"]
    su2_pct_of_std = round(100.0 * g_f24_su2["rel_speed_median_x"] / g_f24_std["rel_speed_median_x"])
    tree_diff_str = f"{gpu['protocol']['tree_vs_seq_max_diff']:.1e}".replace("e-0", "×10<sup>−").replace("e-", "×10<sup>−") + "</sup>"

    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.6 · 独立 Lean 4.36.0（{lean_n} 行, 0 sorry, Mathlib 非依存） · Archive DOI: 10.5281/zenodo.25148415</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">概要</div>
    <p>UTF-8 生バイト列上で永続外部 KV 記憶を運用する場合、文書の局所編集による固定幅境界のズレが下流検索精度を低下させる。本稿では、16 バイト INT4 へ実パックした微小角単位クォータニオン積 <code>q(b) = cos θ + sin θ · u<sub>b</sub> ∈ SU(2)</code> を解析し、単一スパンの平均差を最大化する回転角 <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> を導出した上で、文書分離した英語・日本語・Python の 2,000 断片索引で 9 種の境界方式を比較した。同一の乱数軸テーブルを共有した 3 シード比較（{n_cl} 文書クラスタ）では、<code>θ = 0.425 rad</code> が全 9 方式で <code>0.500 rad</code> を上回り（<code>+{ang_min:.2f}〜+{ang_max:.2f} pp</code>）、<code>UTF8-Heuristic</code> が <code>Fixed-5B</code>（<code>{f5_t1:.2f}%</code>）比 25% 少ない鍵数で平均 Top-1 <code>{u_t1:.2f}%</code>（対応差 95% CI <code>{ci_uf['mean_diff_pp']:+.2f} pp [{ci_uf['cluster_ci95_pp'][0]:+.2f}, {ci_uf['cluster_ci95_pp'][1]:+.2f}]</code>）を達成し、アナグラム誤候補を加えた 2,300 候補順序敏感索引でも同一 16 B INT4 の <code>MeanPool</code> が <code>0.0%</code> へ崩壊する下で <code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}%</code> を維持した一方、<code>Fixed-24B</code> は永続鍵容量を原文比 <code>0.70×</code> へ圧縮する代わりに先頭挿入で大きく低下した（<code>{f24_hi - f5_hi:+.2f} pp</code>）。別の等バイト（約 <code>4.9M</code> 学習バイト）・同一生成長（512 B・5 回反復）GPU 生成評価では、結合律に基づく並列二分木 SU(2) 簡約（逐次積との最大差 <code>{tree_diff_str}</code>）を用いることで、24B 間隔が Byte-LM（<code>1.00×</code>・BPB <code>{g_bl['mean_bpb']:.3f}</code>）比で SU(2) 併用時 <code>{g_f24_su2['rel_speed_median_x']:.2f}×</code>（BPB <code>{g_f24_su2['mean_bpb']:.3f}</code>、通常埋め込み対照 <code>{g_f24_std['mean_bpb']:.3f}</code>・<code>{g_f24_std['rel_speed_median_x']:.2f}×</code> より <code>−0.056</code> 良好）の中央値速度比を示し、間隔拡大・順序識別鍵計算・予測損失のトレードオフを分離した。</p>
  </div>

  <h2>1. 序論</h2>
  <p>バイト列言語モデルは固定語彙を排せる一方、永続外部記憶（RPER [2] 等）と接続すると、先頭 1 バイト挿入だけで下流の固定幅境界がすべてズレて検索鍵が失効する問題に直面する。他方、単純な平均プーリングは境界ズレに強いがバイト順序を完全に失う。</p>
  <p>本稿では、物理 16 バイト INT4 へ圧縮した微小角 <code>SU(2)</code> 単位クォータニオン鍵が順序識別と編集後検索をどこまで両立できるか、および大域パッチ間隔を広げた際の保存容量・検索精度・生成速度のトレードオフを検証する。主な貢献は以下の 4 点である。</p>
  <ul class="contrib">
    <li><strong>最適角の閉形式導出と固定表解析（第 2 節・Table 2・Figure 1）：</strong>単一スパン平均差を最大化する <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> および固定 256 バイト符号表の平均軸効果 <code>‖E[Q]‖² = (cos²θ + sin²θ‖ū‖²)<sup>L</sup></code> を導出・検証し、環レベル代数不変量を Lean 4.36.0 で機械検証した（Table 1）。</li>
    <li><strong>軸交絡を排した 9 境界方式の分離評価（第 4.2 節・Table 3・Figures 2–3）：</strong>3 シードの共有軸テーブル・{n_cl} 独立文書クラスタ上で、固定長（5–24B）・CDC・<code>UTF8-Heuristic</code>・因果自己情報量分割（リセット式／繰越式）と同一 16 B INT4 無順序 <code>MeanPool</code> 対照を比較した。</li>
    <li><strong>パッチ単位実 INT4 保存量・実行時メモリ・順序交換の分離（第 4.2 節・Table 3）：</strong>全パッチ鍵を物理 <code>[N<sub>patches</sub>, 16] uint8</code> へ格納し、永続容量（原文比 <code>0.70×〜3.80×</code>）・検索時展開バッファ（<code>256 KB</code> FP32 行列）・検索遅延（<code>0.45–0.52 ms</code>）を分離報告した。さらに <code>AB/BA</code> パッチ交換試験で無重み和の可換性（<code>0.0%</code>）と位置重み和による回復（<code>100.0%</code>）を確認した。</li>
    <li><strong>同一生成長 GPU 条件付き復号の統制比較（第 4.3 節・Table 4・Figures 4–5）：</strong>入力依存テスト済の GRU 局所復号器を厳密 512 B 生成・5 回反復で計時し、通常埋め込み対照（<code>Fixed-24B + StdEmb</code>）と並べて間隔拡大と SU(2) 再符号化の寄与を分離した。</li>
  </ul>

  <h2>2. 手法と幾何解析</h2>
  <p><strong>微小角 SU(2) バイト合成：</strong>各バイト <code>b</code> に <code>C = 8</code> チャネルの単位軸 <code>u<sub>b,c</sub> ∈ S²</code> を割り当て、<code>q<sub>c</sub>(b) = cos θ + sin θ · u<sub>b,c</sub></code> の順序積でパッチを符号化する。左右乗算の等長性により、1 バイト置換の期待内積は長さ <code>L</code>・位置に依存せず <code>cos²θ</code>、隣接交換は <code>1 − (4/3)sin⁴θ</code> となる。<code>θ = π/2</code>（純虚四元数）では <code>q(a)² = −1</code> から <code>AABB = BBAA</code> 衝突が必然的に生じる。</p>
  <p><strong>最適角と固定符号表の平均軸効果：</strong>独立軸の理想モデルで長さ <code>L</code> の負例期待内積を <code>x<sup>L</sup></code>（<code>x = cos²θ</code>）とすると、平均差 <code>x − x<sup>L</sup></code> は <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> で唯一の極大をとる（<code>L = 5 / 16 / 48</code> で <code>0.613 / 0.423 / 0.285 rad</code>）。本式は単一スパンの平均差最適化であり、実文書の Top-1 最大化を直接保証しない。固定 256 バイト符号表でバイト確率 <code>p<sub>b</sub></code>・平均四元数 <code>q̄ = cos θ + sin θ · ū</code>（<code>ū = ∑<sub>b</sub> p<sub>b</sub> u<sub>b</sub></code>）とすると、独立性より <code>E[Q] = q̄<sup>L</sup></code>、四元数冪乗ノルムの乗法性（Lean <code>P5-7</code>：<code>quat_pow_normSq</code>）から <code>‖E[Q]‖² = (‖q̄‖²)<sup>L</sup> = (cos²θ + sin²θ‖ū‖²)<sup>L</sup></code> が直ちに従う。</p>
  <p><strong>実 bit-pack INT4 と形式検証範囲：</strong>32 成分を固定スケール <code>1/7</code> で符号付き 4 bit（<code>[−7, +7]</code>）へ量子化し、厳密 <code>16 B/key</code>（<code>uint8</code> ニブル）へ格納する。Table 1 の Lean 4.36.0 証明（<code>0 sorry</code>、Mathlib 非依存）では、<code>P5-5</code> は整数成分四元数上の環レベル代数恒等式のみを機械検証しており（<code>S²</code> 確率期待値は解析＋実測）、<code>P5-6</code> はモジュラー逆元 <code>aInv·a = 1</code> 仮定下の状態遷移可逆性のみを示す。</p>
  {html_table(["ID", "Lean 4.36.0 定理識別子", f"機械検証範囲（{lean_n} 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> 独立 Lean 4.36.0 形式不変量と証明範囲の厳密な境界。")}

  <h2>3. 実験設定（Methods）</h2>
  <p><strong>文書分離コーパスと厳格 UTF-8 編集：</strong>校正用（EN 4・JA 4・Py 39 ファイル）と評価用（EN {ev_c['en']}・JA {ev_c['ja']}・Py {ev_c['py']} ファイル）をトピック・ファイル単位で完全分離し、{n_cl} 評価文書クラスタから均等クォータで 2,000 断片（48–60 B、文書内 stride 28 B、原文計 {cd['index_raw_bytes']:,} B）を抽出した。全 1,200 試行（<code>head_ins</code> / <code>mid_ins</code> / <code>mid_sub</code> / 異文字 <code>mid_swap</code>）で編集後の UTF-8 厳格復号と変更有無を検証した（失敗 0・無変更 0）。境界再同期は文書内非重複を検証した 256 B 窓 300 本（開始位置・実長を JSON 記録）上でマイクロ平均し、全固定長方式で厳密 <code>0.0%</code> 挿入再同期を確認した。</p>
  <p><strong>共有軸比較と GPU 同一生成長計時：</strong>3 シード（101, 202, 303）の共有軸テーブル上で <code>θ = 0.425</code> と <code>0.500 rad</code> を全 9 境界方式（<code>Fixed-5..24B</code>・<code>CDC</code>・<code>UTF8-Heuristic</code>・因果 <code>Causal-ECPBC</code> リセット式／繰越式）で比較し、{n_cl} 文書クラスタ対ブートストラップ（5,000 回）で 95% CI を算出した。GPU 生成評価は単一 NVIDIA L4（23.66 GB VRAM、BF16、PyTorch 2.14.1+cu130）で 7 構成（6.5–6.8M、600 step）の系列長 <code>S</code> を調整して全方式を等バイト予算（<code>4.84M–5.07M</code> B）で学習し、並列二分木 SU(2) 簡約（逐次積との最大差 <code>{tree_diff_str}</code>）および条件入力単体テスト（<code>'a'</code> 対 <code>'z'</code> で <code>max_diff = {cond_diff:.4f}</code>）通過後、同一 64 B プロンプトから厳密 512 B を 5 回同期計時して Byte-LM（<code>1.00×</code>、中央値 <code>{g_bl['median_bps']:.1f} B/s</code>）比の相対速度および実生成パッチ長 <code>Gen K̄</code> を算出した。</p>

  <h2>4. 実験結果</h2>
  <h3>4.1 単一スパン角度校正と固定符号表の平均軸効果</h3>
  <p>Table 2・Figure 1 より、<code>θ*(L)</code> は <code>L = 5, 16, 48</code> で <code>0.500 rad</code> より平均差を拡大し（<code>L = 48</code> で <code>+0.130</code>）、固定符号表の平均軸公式も <code>O(N)</code> 不偏 U-統計量推定（5 バッチ × 20,000 系列、計約 10<sup>9</sup> 対）と絶対誤差 <code>≤ 0.00065</code>（全点で 1.1 SE 以内）で一致した。一方 <code>L = 5</code> では平均差が増えても <code>TPR@1%FPR</code> は <code>100.0% → 99.1%</code> へ微減しており、<code>θ*(L)</code> が平均差最適化に限られることが確認できる。</p>
  {html_table(["スパン長", "解析 θ*(L)", "θ*(L) マージン (TPR@1%FPR)", "0.500 rad マージン", "固定表負例 (理論 / 実測)"], t_ang, "<strong>Table 2.</strong> 単一スパン角度校正（2,500 対 × 8ch）と固定符号表平均軸公式の検証。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1"/>
    <div class="caption"><strong>Figure 1.</strong> 合成系列における解析角 <code>θ*(L)</code> と固定角 <code>0.500 rad</code> の平均分離マージン比較。</div>
  </div>

  <h3>4.2 多言語検索・境界帰属・保存量と実行時メモリ</h3>
  <p>Table 3 に全 9 境界方式（物理パッチ単位 <code>[N<sub>patches</sub>, 16] uint8</code> INT4、<code>N<sub>patches</sub> ∈ [{min_p:,}, {max_p:,}]</code>）の結果を示す。①<strong>共有軸での角度優位</strong>：全 9 方式で <code>0.425 rad</code> が <code>0.500 rad</code> を有意に上回った（<code>+{ang_min:.2f}〜+{ang_max:.2f} pp</code>、全 9 方式で 95% CI が正、Figure 2）。②<strong>境界比較</strong>：<code>UTF8-Heuristic</code> は <code>Fixed-5B</code> 比 25% 少ない鍵数（<code>2.48× 対 3.32×</code>）で <code>{u_t1:.2f}%</code>（先頭挿入 <code>{u_hi:.2f}%</code>、挿入再同期 <code>{sb['utf8_heuristic']['resync_insert_pct']:.1f}%</code>）を達成したが、<code>Fixed-5B</code>（<code>{f5_t1:.2f}%</code>）との全体差（<code>{ci_uf['mean_diff_pp']:+.2f} pp [{ci_uf['cluster_ci95_pp'][0]:+.2f}, {ci_uf['cluster_ci95_pp'][1]:+.2f}]</code>）には統計的有意差を検出できなかった。因果 E-CPBC はリセット式（<code>{sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>）・繰越式（<code>{sb['causal_ecpbc_carryover']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>、挿入再同期 <code>{sb['causal_ecpbc_carryover']['resync_insert_pct']:.1f}%</code>）とも <code>UTF8-Heuristic</code>・<code>CDC</code>（<code>{sb['cdc']['packed_int4_0425_3seed']['mean_top1_pct']:.2f}%</code>）を下回り、繰越式とリセット式の全体差も有意ではない（<code>{ci_cr_cc['mean_diff_pp']:+.2f} pp [{ci_cr_cc['cluster_ci95_pp'][0]:+.2f}, {ci_cr_cc['cluster_ci95_pp'][1]:+.2f}]</code>）。③<strong>容量と実行時メモリ</strong>：<code>Fixed-24B</code> は永続鍵容量を原文比 <code>0.70×</code>（原文・ID 込み <code>1.88×</code>、Figure 3）へ圧縮する一方、精度低下（<code>{ci_24['mean_diff_pp']:+.2f} pp</code>）は先頭挿入（<code>{f24_hi - f5_hi:+.2f} pp</code>）と途中挿入（<code>{sb['fixed_24b']['packed_int4_0425_3seed']['mid_ins_pct'] - sb['fixed_5b']['packed_int4_0425_3seed']['mid_ins_pct']:+.2f} pp</code>）に集中した。検索実行時は展開パッチ領域（<code>0.54–2.92 MB</code>）と <code>256 KB</code> の FP32 断片行列を別途確保し、検索遅延は <code>0.45–0.52 ms/query</code> であった。④<strong>対等 16B INT4 MeanPool と 2,300 候補順序敏感アブレーション</strong>：同一 16 B INT4・3 シード条件では無順序 <code>MeanPool</code> は 2,000 候補で <code>{mp_m:.2f}% ± {mp_sd:.2f}</code> と <code>UTF8-Heuristic</code>（<code>{u_t1:.2f}%</code>）・<code>Fixed-5B</code>（<code>{f5_t1:.2f}%</code>）の双方を下回り、さらに 300 件のアナグラム誤候補を加えた <strong>2,300 候補順序敏感索引</strong>では可換 <code>MeanPool</code> が <strong><code>0.0%</code></strong> へ完全崩壊する一方、非可換 16 B INT4 <code>SU(2)</code> は <strong><code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}% ± {os23['utf8_heuristic_su2_16b_int4_strict_top1_sd']:.2f}</code></strong>（<code>UTF8-Heuristic</code>）・<strong><code>{os23['fixed_5b_su2_16b_int4_strict_top1_pct']:.2f}% ± {os23['fixed_5b_su2_16b_int4_strict_top1_sd']:.2f}</code></strong>（<code>Fixed-5B</code>）を維持した。また <code>Fixed-12B</code> の <code>AB/BA</code> パッチ交換（200 対）では無重み和が <code>{ab['unweighted_sum_ab_vs_ba_disc_pct']:.1f}%</code>、位置重み和（<code>α = 0.35</code>）で <code>{ab['pos_weighted_sum_ab_vs_ba_disc_pct']:.1f}%</code> となり、2,000 候補実検索での位置重み導入コストは境界再同期する <code>UTF8-Heuristic</code> でわずか <code>{pw['utf8_heuristic']['delta_mean_pp']:+.2f} pp</code>（<code>head_ins {pw['utf8_heuristic']['delta_head_ins_pp']:+.2f} pp</code>）に留まる一方、再同期しない <code>Fixed-12B</code> では <code>head_ins {pw['fixed_12b']['delta_head_ins_pp']:+.2f} pp</code>（全体 <code>{pw['fixed_12b']['delta_mean_pp']:+.2f} pp</code>）低下した。</p>
  <p><strong>⑤言語別内訳（EN / 日本語 3 バイト UTF-8 / Python）：</strong><code>θ = 0.425 rad</code> における言語別 Top-1 は、<code>UTF8-Heuristic</code> が <code>EN {sb['utf8_heuristic']['packed_int4_0425_3seed']['en_pct']:.2f}% / JA {sb['utf8_heuristic']['packed_int4_0425_3seed']['ja_pct']:.2f}% / Py {sb['utf8_heuristic']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>（<code>Fixed-5B</code>：<code>{sb['fixed_5b']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['fixed_5b']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['fixed_5b']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>、<code>CDC</code>：<code>{sb['cdc']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['cdc']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['cdc']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>、<code>Causal-ECPBC-Reset</code>：<code>{sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['causal_ecpbc_reset']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>、<code>Fixed-24B</code>：<code>{sb['fixed_24b']['packed_int4_0425_3seed']['en_pct']:.2f}% / {sb['fixed_24b']['packed_int4_0425_3seed']['ja_pct']:.2f}% / {sb['fixed_24b']['packed_int4_0425_3seed']['py_pct']:.2f}%</code>）。3 バイト UTF-8 の日本語が全方式で最も高難度であり、UTF-8 保護付の <code>UTF8-Heuristic</code> は保護なしの <code>CDC</code> を日本語で <code>+{sb['utf8_heuristic']['packed_int4_0425_3seed']['ja_pct'] - sb['cdc']['packed_int4_0425_3seed']['ja_pct']:.2f} pp</code> 上回った。</p>
  {html_table(["境界方式 (2k 候補, 実 INT4)", "平均 K̄", "再同期 (挿/等)", "永続鍵 (総量)", "head_ins", "mid_ins", "mid_sub", "mid_swap", "平均 Top-1 (0.425)", "Δ(0.425−0.500) [95% CI]"], t_ret, f"<strong>Table 3.</strong> 共有軸 3 シード・{n_cl} 文書クラスタでの 2,000 候補検索。永続容量には実行時展開バッファ（256 KB 行列等）を含まない。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2"/>
    <div class="caption"><strong>Figure 2.</strong> 同一共有軸・3 シードにおける先頭挿入（<code>head_ins</code>）Top-1 の角度比較（平均 ± 1 SD）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3"/>
    <div class="caption"><strong>Figure 3.</strong> 全 9 境界方式における永続 INT4 鍵容量比と 2,000 候補平均 Top-1（<code>θ = 0.425 rad</code>）。</div>
  </div>

  <h3>4.3 相対生成速度比とホールドアウト BPB</h3>
  <p>Table 4・Figures 4–5 に等バイト学習（<code>4.84M–5.07M</code> B）・同一 512 B 生成条件での GPU 比較を示す。並列二分木 SU(2) 簡約により、固定間隔を 1 B→24 B へ広げると相対速度中央値は <code>1.00× → {g_f24_su2['rel_speed_median_x']:.2f}×</code>（IQR <code>[{g_f24_su2['rel_speed_iqr_x'][0]:.2f}, {g_f24_su2['rel_speed_iqr_x'][1]:.2f}]</code>）へ単調上昇し、ピーク VRAM は <code>551.8 → 226.0 MB</code> へ半減、パッチ LM の BPB も <code>4.341 → {g_f24_su2['mean_bpb']:.3f}</code> へ改善した。さらに学習時平均長（<code>Train K̄</code>）と自由生成時の実パッチ長（<code>Gen K̄ = 512 / global_steps</code>）を分離することで、動的 2 方式の速度逆転が明快に説明できる。貪欲生成では <code>UTF8-Heuristic</code> が <code>{g_u8['gen_eos_stop_pct']:.1f}%</code> のパッチで <code>EOS</code> 発火して短く切り上げる（<code>Gen K̄ = {g_u8['gen_mean_patch_bytes']:.2f} B</code>、{g_u8['gen_global_steps']} ステップ、<code>{g_u8['rel_speed_median_x']:.2f}×</code>、BPB <code>{g_u8['mean_bpb']:.3f}</code>）のに対し、高 BPB の <code>Causal-ECPBC</code>（<code>{g_ec['mean_bpb']:.3f}</code>）は <code>EOS</code> 発火率が <code>{g_ec['gen_eos_stop_pct']:.1f}%</code> に留まり上限 <code>max_k = 16</code> まで伸びる（<code>Gen K̄ = {g_ec['gen_mean_patch_bytes']:.2f} B</code>、{g_ec['gen_global_steps']} ステップ、<code>{g_ec['rel_speed_median_x']:.2f}×</code>）。全 7 構成の相対速度比は実生成パッチ長 <code>Gen K̄</code> に対して厳密に単調増加している（<code>1.00 &lt; 4.00 &lt; 4.97 &lt; 11.91 &lt; 15.52 &lt; 23.27 B</code>）。同一 <code>5.07M</code> 学習バイト・同一 <code>K = 24</code> の通常埋め込み対照（<code>Fixed-24B + StdEmb</code>）と比べると、並列二分木 SU(2) は速度比の <code>{su2_pct_of_std}%</code>（<code>{g_f24_su2['rel_speed_median_x']:.2f}×</code> 対 <code>{g_f24_std['rel_speed_median_x']:.2f}×</code>）を保ちつつ 3 言語すべてで BPB を <code>−0.056</code> 改善（<code>{g_f24_su2['mean_bpb']:.3f}</code> 対 <code>{g_f24_std['mean_bpb']:.3f}</code>）した。ただし等バイト 600 step の最小 BPB は <code>Byte-LM</code>（<code>{g_bl['mean_bpb']:.3f}</code>）である。</p>
  {html_table(["方式 (等バイト ~4.9M B, 512B 厳密)", "学習 B", "学習 / 生成 K̄", "相対速度比 [IQR]", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "平均 BPB ↓", "ΔBPB"], t_gpu, "<strong>Table 4.</strong> 等バイト学習（600 step BF16・並列二分木 SU(2)・5 回同期 512 B 生成）での相対速度比と 3 言語 BPB。生成 K̄ = 512 / global_steps（検索と生成は独立試験）。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4"/>
    <div class="caption"><strong>Figure 4.</strong> Byte-LM を <code>1.00×</code> とした 5 回反復・512 B 自由生成の相対速度比（中央値と IQR）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5"/>
    <div class="caption"><strong>Figure 5.</strong> Figure 4 と同一並びでのホールドアウト 3 言語平均 BPB（低いほど良好）。</div>
  </div>

  <h2>5. 限界</h2>
  <p>本評価には以下の境界がある。①等バイト 600 step の GPU 学習は総学習バイト数（<code>4.84M–5.07M</code> B）を揃えているが、総計算量（FLOPs）は方式間で一致しない。また検索と生成は別々の試験であり、統合モデル全体の速度比ではない。②永続 INT4 容量比は検索時に展開する一時バッファ（<code>256 KB</code> FP32 行列・パッチ展開領域）を含まない。③無重みパッチ和は等長パッチ交換（<code>AB/BA</code>）に対して可換であり、パッチ間順序を識別するには位置重みが必要である。④因果分割は軽量トライグラム推定器を用いており、<code>UTF8-Heuristic</code> と <code>Fixed-5B</code> の全体平均差は統計的に有意ではない。⑤Lean <code>P5-5</code> は整数成分四元数の代数恒等式であり、<code>S²</code> 上の確率期待値は機械検証対象外である。</p>

  <h2>6. 関連研究</h2>
  <p>BPE [5]・SentencePiece [6] は静的語彙に依存し、ByT5/CANINE [7] は語彙を排す代わりに系列長が増大する。動的パッチング（SpaceByte/MEGABYTE [8]、BLT・Fast BLT [9]）、算術等情報量窓 [10]、画像パッチ化（PIXEL [15]、PixelOmni [16]）は計算間隔を広げる。編集耐性分割には FastCDC [11]・改訂チャンク再利用 [14] があり、四元数 NLP [12]・非可換ホログラフィック表現（GHRR [13]、FHRR [14]）が構造化符号を扱う。本研究は単一回転角から編集別類似度を閉形式で予測し、実 bit-pack INT4 容量・境界再同期・条件付き生成を統制対照下で並べて検証した点に位置づけられる。</p>

  <h2>7. 結論</h2>
  <p><code>θ*(L)</code> により校正した微小角 <code>SU(2)</code> 鍵とパッチ単位 16 B 実 INT4 パックは、共有軸下の全 9 境界方式で一貫した検索改善を示した。{n_cl} 文書 2,000 断片索引では <code>UTF8-Heuristic</code> が <code>Fixed-5B</code> 比 25% 少ない鍵数で <code>{u_t1:.2f}%</code> を達成し、アナグラム誤候補下でも <code>MeanPool</code>（<code>0.0%</code>）に対し <code>{os23['utf8_heuristic_su2_16b_int4_strict_top1_pct']:.2f}%</code> を維持した一方、<code>Fixed-24B</code> は永続鍵を原文比 <code>0.70×</code>・相対生成速度を <code>{g_f24_su2['rel_speed_median_x']:.2f}×〜{g_f24_std['rel_speed_median_x']:.2f}×</code> へ引き上げる一方、挿入編集での検索低下と Byte-LM に対する BPB 差という明確なトレードオフを伴う。</p>

  <h2>参考文献</h2>
  {REFS_V06}
</body></html>"""


def build_en() -> str:
    return build_en_v06(load_all())


def build_ja() -> str:
    return build_ja_v06(load_all())


def render(html_str: str, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v06.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", hp.as_uri()],
            check=True,
        )
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(p.get_text() for p in doc)
    n = len(doc)
    doc.close()
    pats = [
        ("combu", r"combu"), ("mitsuse", r"mitsuse"), ("taimatsu", r"taimatsu"),
        ("deltastream", r"deltastream"), ("shinto", r"shinto|buddhis|daimon"),
        ("astra", r"\bastra\b"), ("fable", r"\bfable\b"), ("carbon", r"\bcarbon\b"),
    ]
    hits = {k: len(re.findall(pat, txt, re.I)) for k, pat in pats}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size / 1024:.1f} KB, {n}p) | AUDIT_HITS={sum(hits.values())} {hits}")
    assert all(v == 0 for v in hits.values()), f"Audit failed: {hits}"


def main() -> None:
    d = load_all()
    PREPRINT_DIR.mkdir(parents=True, exist_ok=True)
    render(build_en_v06(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_6_en.pdf")
    render(build_ja_v06(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_6_ja.pdf")


if __name__ == "__main__":
    main()
