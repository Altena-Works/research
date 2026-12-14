"""
Self-Contained, Portable Preprint v0.7 Builder (EN & JA):
  Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed
  Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction

Academic Writing Standard (NeurIPS / ACL / Simon Peyton Jones):
  - Standalone academic manuscript (zero changelog or version-history narration)
  - 4-sentence Abstract, refutable contribution bullets with forward references
  - Centered academic title/author/header block (identical CSS/typography)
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
  table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.1pt; margin-bottom: 8px; page-break-inside: avoid; }
  th { background: #F5F5F5; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #999; padding: 3.0px 4.2px; text-align: left; font-weight: 600; color: #1A1A1A; }
  td { border-bottom: 1px solid #E6E6E6; padding: 2.6px 4.2px; color: #1A1A1A; }
  tr:last-child td { border-bottom: 1.2px solid #1A1A1A; }
"""

REFS_V07 = """<ol style="font-size:6.9pt; line-height:1.28; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:14px;">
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
  <li>Y. Tay et al., <em>Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks</em>, ACL 2019.</li>
  <li>C. Yeung et al., <em>Generalized Holographic Reduced Representations (GHRR)</em>, arXiv:2405.09689, 2024.</li>
  <li>Preprint, <em>FHRR and Quantized Phase Representations</em>, arXiv:2604.25939, 2026; <em>Chunk Reuse and Retrieval Under Document Edits</em>, arXiv:2610.31019, 2026.</li>
  <li>P. Rust et al., <em>PIXEL</em>, ICLR 2023; C. Xiao et al., <em>InfLLM</em>, NeurIPS 2024.</li>
  <li>Summer110622, <em>PixelOmni / Pixel</em> (commit 1225dbc), GitHub, 2026.</li>
</ol>"""


def load_all() -> dict:
    return {
        "cpu": json.loads((RESULTS_DIR / "results_v07_compression_and_bch2.json").read_text(encoding="utf-8")),
        "gpu": json.loads((RESULTS_DIR / "results_v07_gpu_stage_c.json").read_text(encoding="utf-8")),
        "v06_cpu": json.loads((RESULTS_DIR / "results_v06_retrieval_and_int4.json").read_text(encoding="utf-8")),
        "lean_lines": len(LEAN_PATH.read_text(encoding="utf-8").splitlines()),
    }


def make_lean_rows(lang: str) -> list[list[str]]:
    if lang == "en":
        return [
            ["P5-1..4", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>, <code>utf8_continuation_guard_preserves_char_boundaries</code>, <code>hard_flush_lossless_bijection_and_revocation_isolation</code>, <code>iso_info_patch_count_upper_bound</code>", "Unit-norm closure, zero mid-character UTF-8 splits, lossless hard-flush revocation isolation, and division-free patch upper bound"],
            ["P5-5", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "Integer-coordinate quaternion ring identities (isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); S² expectations proved analytically"],
            ["P5-6", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_invertible_of_mul_inv</code>", "UInt32 affine state-transition associativity and invertibility given modular inverse aInv*a=1"],
            ["P5-7", "<code>quat_mul_assoc</code>, <code>quat_prod_append</code>, <code>quat_pow_normSq</code>", "Quaternion associativity, parallel binary-tree reduction equivalence (xs ++ ys), and power norm multiplicativity |q^n|² = (|q|²)^n"],
            ["<strong>P5-8</strong>", "<code>s3_normSq_recovery</code>, <code>bch2_cross_antisymm</code>, <code>bch2_swap_flips_omega2</code>, <code>bch2_omega2_append</code>", "S³ scalar-square recovery w² = R − (x²+y²+z²) for 3-component packing; BCH-2 swap sign-flip Ω₂(v,u) = −Ω₂(u,v) and exact associative monoid law Ω₂(xs++ys) = Ω₂(xs)+Ω₂(ys)+Ω₁(xs)×Ω₁(ys)"],
        ]
    return [
        ["P5-1..4", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>, <code>utf8_continuation_guard_preserves_char_boundaries</code>, <code>hard_flush_lossless_bijection_and_revocation_isolation</code>, <code>iso_info_patch_count_upper_bound</code>", "単位ノルム閉性、UTF-8 文字境界保護、セッション撤回分離、および除算不要パッチ数上界"],
        ["P5-5", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "整数成分四元数の環レベル代数恒等式（等長性・置換内積・交換子・純虚 AABB=BBAA）；S² 確率期待値は解析＋実測"],
        ["P5-6", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_invertible_of_mul_inv</code>", "モジュラー逆元仮定下の UInt32 アフィン状態遷移可逆性"],
        ["P5-7", "<code>quat_mul_assoc</code>, <code>quat_prod_append</code>, <code>quat_pow_normSq</code>", "四元数結合律、並列二分木簡約等価性（xs ++ ys）、および冪乗ノルム乗法性 |q^n|² = (|q|²)^n"],
        ["<strong>P5-8</strong>", "<code>s3_normSq_recovery</code>, <code>bch2_cross_antisymm</code>, <code>bch2_swap_flips_omega2</code>, <code>bch2_omega2_append</code>", "S³ 3 成分復元の w² = R − (x²+y²+z²) 恒等式、BCH-2 交換反転 Ω₂(v,u) = −Ω₂(u,v)、および結合モノイド則 Ω₂(xs++ys) = Ω₂(xs)+Ω₂(ys)+Ω₁(xs)×Ω₁(ys)"],
    ]


def make_retrieval_rows(cpu: dict) -> list[list[str]]:
    sh = cpu["short_2000_3seed"]
    pg = cpu["page_256b_1200_3seed"]
    rs = cpu["resync_non_overlapping_300"]
    order = [
        ("utf8_heur_su2_16b", "UTF8-Heur (4..12)", "SU(2) 16B INT4", rs["utf8_heur"]["resync_insert_pct"]),
        ("utf8_heur_su2_13b", "UTF8-Heur (4..12)", "SU(2) 13B S³-INT4", rs["utf8_heur"]["resync_insert_pct"]),
        ("utf8_heur_su2_10b", "<strong>UTF8-Heur (4..12)</strong>", "<strong>SU(2) 10B S³-INT3</strong>", rs["utf8_heur"]["resync_insert_pct"]),
        ("utf8_heur_bch2_12b", "UTF8-Heur (4..12)", "BCH-2 12B (4ch)", rs["utf8_heur"]["resync_insert_pct"]),
        ("utf8_heur_bch2_15b", "UTF8-Heur (4..12)", "BCH-2 15B (5ch)", rs["utf8_heur"]["resync_insert_pct"]),
        ("utf8_macro_12_24_su2_13b", "UTF8-Macro (12..24)", "SU(2) 13B S³-INT4", rs["utf8_macro_12_24"]["resync_insert_pct"]),
        ("utf8_macro_12_24_su2_10b", "UTF8-Macro (12..24)", "SU(2) 10B S³-INT3", rs["utf8_macro_12_24"]["resync_insert_pct"]),
        ("utf8_macro_12_24_bch2_12b", "<strong>UTF8-Macro (12..24)</strong>", "<strong>BCH-2 12B (4ch)</strong>", rs["utf8_macro_12_24"]["resync_insert_pct"]),
        ("utf8_macro_14_28_bch2_12b", "UTF8-Macro (14..28)", "BCH-2 12B (4ch)", rs["utf8_macro_14_28"]["resync_insert_pct"]),
        ("utf8_macro_16_28_bch2_12b", "<strong>UTF8-Macro (16..28)</strong>", "<strong>BCH-2 12B (4ch)</strong>", rs["utf8_macro_16_28"]["resync_insert_pct"]),
        ("fixed_24b_su2_16b", "Fixed-24B", "SU(2) 16B INT4", rs["fixed_24b"]["resync_insert_pct"]),
        ("fixed_24b_bch2_12b", "Fixed-24B", "BCH-2 12B (4ch)", rs["fixed_24b"]["resync_insert_pct"]),
        ("meanpool_16b", "<em>MeanPool (Control)</em>", "<em>16B INT4 (0% order)</em>", None),
    ]
    rows = []
    for k, b_lbl, e_lbl, res_ins in order:
        s = sh[k]
        p = pg[k]
        res_s = "—" if res_ins is None else f"{res_ins:.1f}%"
        rows.append([
            b_lbl,
            e_lbl,
            res_s,
            f"{s['persist_key_vs_raw_x']:.2f}× / {p['persist_key_vs_raw_x']:.2f}×",
            f"{s['head_ins_pct']:.2f}%",
            f"{s['mean_top1_pct']:.2f}% ± {s['mean_top1_sd']:.2f}",
            f"{s['ana23_pct']:.2f}% / {s['ana_pair_pct']:.1f}%",
            f"{p['head_ins_pct']:.2f}%",
            f"{p['mean_top1_pct']:.2f}%",
        ])
    return rows


def make_gpu_rows(gpu: dict) -> list[list[str]]:
    arms = gpu["arms"]
    order = [
        ("byte_lm_k1", "Byte-LM (K=1)"),
        ("utf8_heur_su2_tree", "UTF8-Heur + SU(2) Tree"),
        ("utf8_macro_12_24_bch2", "UTF8-Macro(12..24) + BCH-2"),
        ("utf8_macro_14_28_su2_online", "UTF8-Macro(14..28) + SU(2) Online"),
        ("utf8_macro_16_28_bch2", "<strong>UTF8-Macro(16..28) + BCH-2</strong>"),
        ("fixed_24b_su2_tree", "Fixed-24B + SU(2) Tree"),
        ("fixed_24b_su2_online", "Fixed-24B + SU(2) Online"),
        ("fixed_24b_bch2", "<strong>Fixed-24B + BCH-2 (O(1) 3-Op)</strong>"),
        ("fixed_24b_stdemb", "Fixed-24B + StdEmb (Control)"),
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
            f"<strong>{r['rel_speed_median_x']:.2f}×</strong> [{lo:.2f}, {hi:.2f}]" if k in ("fixed_24b_bch2", "utf8_macro_16_28_bch2") else f"{r['rel_speed_median_x']:.2f}× [{lo:.2f}, {hi:.2f}]",
            f"<strong>{r['pct_of_stdemb']:.1f}%</strong>" if k == "fixed_24b_bch2" else f"{r['pct_of_stdemb']:.1f}%",
            f"{r['bpb']['en']:.3f}",
            f"{r['bpb']['ja']:.3f}",
            f"{r['bpb']['py']:.3f}",
            f"<strong>{r['mean_bpb']:.3f}</strong>" if k in ("byte_lm_k1", "fixed_24b_bch2") else f"{r['mean_bpb']:.3f}",
            "Ref" if k == "byte_lm_k1" else f"{dbpb:+.3f}",
        ])
    return rows


def build_en_v07(d: dict) -> str:
    f1, f2, f3, f4, f5 = (
        b64("fig01_v07_compression.png"),
        b64("fig02_v07_head_ins.png"),
        b64("fig03_v07_anagram.png"),
        b64("fig04_v07_speed.png"),
        b64("fig05_v07_bpb.png"),
    )
    cpu, gpu, lean_n = d["cpu"], d["gpu"], d["lean_lines"]
    sh, pg, rs = cpu["short_2000_3seed"], cpu["page_256b_1200_3seed"], cpu["resync_non_overlapping_300"]
    n_cl = cpu["n_short_clusters"]
    n_pg = cpu["n_page256"]
    ga, gp = gpu["arms"], gpu["protocol"]
    mac_spd_x = ga["utf8_macro_16_28_bch2"]["rel_speed_median_x"] / ga["utf8_heur_su2_tree"]["rel_speed_median_x"]
    gap_red = round(100.0 * (ga["fixed_24b_bch2"]["pct_of_stdemb"] - ga["fixed_24b_su2_tree"]["pct_of_stdemb"]) / (100.0 - ga["fixed_24b_su2_tree"]["pct_of_stdemb"]))
    cis = cpu["paired_cluster_ci95_short"]
    ab12 = cpu["bch2_12b_component_ablation"]
    d_o1 = sh["fixed_24b_bch2_12b"]["mean_top1_pct"] - ab12["fixed_24b"]["omega1_8ch"]["short"]["mean_top1_pct"]
    d_o2 = sh["fixed_24b_bch2_12b"]["mean_top1_pct"] - ab12["fixed_24b"]["omega2_8ch"]["short"]["mean_top1_pct"]
    t_ab = [
        ["UTF8-Macro(12..24)", "Ω₁-only (8ch, 12B)", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['ana23_pct']:.2f}%", f"<strong>{ab12['utf8_macro_12_24']['omega1_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{ab12['utf8_macro_12_24']['omega1_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["UTF8-Macro(12..24)", "Ω₂-only (8ch, 12B)", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['ana23_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["UTF8-Macro(12..24)", "<strong>Full [Ω₁, Ω₂] (4ch, 12B)</strong>", f"{sh['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%", f"{sh['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%", f"{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%", f"<strong>{ab12['utf8_macro_12_24']['full_4ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "Ω₁-only (8ch, 12B)", f"{ab12['fixed_24b']['omega1_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['fixed_24b']['omega1_8ch']['short']['mean_top1_pct']:.2f}%", f"<strong>{ab12['fixed_24b']['omega1_8ch']['short']['ana23_pct']:.2f}%</strong>", f"<strong>{ab12['fixed_24b']['omega1_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{ab12['fixed_24b']['omega1_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "Ω₂-only (8ch, 12B)", f"{ab12['fixed_24b']['omega2_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['ana23_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%", f"{ab12['fixed_24b']['omega2_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "<strong>Full [Ω₁, Ω₂] (4ch, 12B)</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['head_ins_pct']:.2f}%</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['mean_top1_pct']:.2f}%</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['ana23_pct']:.2f}%</strong>", f"<strong>{ab12['fixed_24b']['full_4ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{pg['fixed_24b_bch2_12b']['mean_top1_pct']:.2f}%"],
    ]
    t_lean = make_lean_rows("en")
    t_ret = make_retrieval_rows(cpu)
    t_gpu = make_gpu_rows(gpu)

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.7 · Standalone Lean 4.36.0 ({lean_n} lines, 0 sorry, Zero Mathlib) · Archive DOI: 10.5281/zenodo.25148415</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Persistent external key-value indexing over raw UTF-8 byte streams faces a three-way tension between edit-resilient retrieval, persistent key storage overhead, and patch-level generation throughput. We resolve this tension through three algebraic and boundary mechanisms: (i) <code>S³</code> unit-sphere 3-component plus 1-bit sign compression that shrinks physical quaternion keys by <code>37.5%</code> (<code>16 B → 10 B/key</code>, <code>8ch × 3×INT3 + 1B sign</code>), (ii) stateless UTF-8-guarded macro-patching (<code>UTF8-Macro</code>, <code>12–28 B</code>) with structural minimum-length <code>EOS</code> masking during generation, and (iii) an <code>O(1)</code>-depth second-order Baker–Campbell–Hausdorff (<code>BCH-2</code>) non-commutative feature map (<code>Ω₁ = θ∑u<sub>t</sub></code>, <code>Ω₂ = θ²∑<sub>i&lt;j</sub>(u<sub>i</sub>×u<sub>j</sub>)</code>) mechanized alongside <code>SU(2)</code> identities in standalone Lean 4.36.0 (<code>P5-1..P5-8</code>, {lean_n} lines, 0 sorry). Across three shared-axis seeds and {n_cl} disjoint multilingual document clusters (EN, JA, Python), <code>S³</code> <code>10 B</code> packing cuts <code>UTF8-Heuristic</code> persistent storage from <code>{sh['utf8_heur_su2_16b']['persist_key_vs_raw_x']:.2f}×</code> to <code>{sh['utf8_heur_su2_10b']['persist_key_vs_raw_x']:.2f}×</code> raw text at virtually zero loss (<code>{sh['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code> vs. <code>{sh['utf8_heur_su2_16b']['mean_top1_pct']:.2f}%</code>, paired 95% CI <code>{cis['utf8_heur_10b - utf8_heur_16b']['mean_diff_pp']:+.2f} pp [{cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][0]:+.2f}, {cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][1]:+.2f}]</code>), while <code>UTF8-Macro(12..24) + BCH-2 (12 B/key)</code> achieves <code>{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code> insertion resynchronization, <code>{pg['utf8_macro_12_24_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code> sub-raw-size storage on {n_pg:,} 256 B pages with <code>{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code> Top-1 (<code>{pg['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%</code> <code>head_ins</code>), and <code>100.0%</code> pairwise anagram discrimination (edited 2,300-index: <code>{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%</code>) where <code>MeanPool</code> collapses to <code>0.0%</code>. In an iso-byte (<code>~4.9M</code> training bytes), matched-512B conditional generation benchmark on an NVIDIA L4 GPU, <code>Fixed-24B + BCH-2</code> reaches <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong> relative throughput—<strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong> of standard mean embeddings (<code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code>) at matched BPB (<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code> vs. <code>{ga['fixed_24b_stdemb']['mean_bpb']:.3f}</code>)—while <code>UTF8-Macro(16..28) + BCH-2</code> accelerates edit-resilient dynamic generation by <code>{mac_spd_x:.2f}×</code> over <code>UTF8-Heuristic</code> (<code>{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code> vs. <code>{ga['utf8_heur_su2_tree']['rel_speed_median_x']:.2f}×</code>) at <code>{pg['utf8_macro_16_28_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code> page storage and <code>{ga['utf8_macro_16_28_bch2']['mean_bpb']:.3f}</code> BPB.</p>
  </div>

  <h2>1. Introduction</h2>
  <p>Tokenizer-free byte-level language models eliminate static subword vocabularies, yet deploying persistent external key-value memory (e.g., RPER [2]) over raw UTF-8 streams exposes a structural three-way trade-off. Fine-grained content-defined boundaries (<code>UTF8-Heuristic</code>, <code>K̄ ≈ 6.5 B</code>) achieve <code>&gt;99%</code> insertion resynchronization and high post-edit retrieval, but emit <code>2.48×</code> raw text in persistent 16-byte keys and suffer slow free generation (<code>1.49×</code>) due to frequent local <code>EOS</code> stops. Conversely, wide fixed intervals (<code>Fixed-24B</code>) compress storage below raw text (<code>0.71×</code>) and accelerate generation, but exhibit <code>0.0%</code> insertion resynchronization and severe prefix-insertion retrieval loss; moreover, sequential or eager binary-tree <code>SU(2)</code> patch reduction incurs kernel-launch overhead that trails standard mean embeddings in GPU decoding speed.</p>
  <p>We resolve both bottlenecks—persistent key bloat and GPU dispatch overhead—without sacrificing non-Abelian byte-order sensitivity or edit resynchronization. Our contributions are fourfold:</p>
  <ul class="contrib">
    <li><strong>Lossless-geometry <code>S³</code> 3-component + sign-bit compression (Section 2, Table 2, Figure 1):</strong> Exploiting the unit-norm constraint <code>w² + ‖v‖² = 1</code> on <code>S³</code>, we drop the redundant scalar magnitude and pack <code>8ch × 3×INT4 + 1B sign</code> into <code>13 B/key</code> (<code>−18.8%</code>) and <code>8ch × 3×INT3 + 1B sign</code> into <code>10 B/key</code> (<code>−37.5%</code>), reducing <code>UTF8-Heuristic</code> storage from <code>2.48×</code> to <code>1.55×</code> with <code>−0.20 pp</code> mean Top-1 change and <code>0.00 pp</code> <code>head_ins</code> loss.</li>
    <li><strong><code>O(1)</code>-depth <code>BCH-2</code> non-commutative reduction and Lean 4.36.0 mechanization (Section 2, Table 1):</strong> We introduce a three-operation non-commutative byte feature map (<code>sum</code>, <code>cumsum</code>, <code>cross</code>) and mechanize both <code>S³</code> scalar recovery and the exact associative monoid law <code>Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)</code> in standalone Lean 4.36.0 (Theorem <code>P5-8</code>, {lean_n} lines, 0 sorry).</li>
    <li><strong>Dual-regime multilingual retrieval with <code>UTF8-Macro</code> (Section 4.1, Table 2, Figures 1–3):</strong> Across three shared-axis seeds and {n_cl} disjoint document clusters, we evaluate 13 boundary/encoding configurations on both 2,000 short passages (48–60 B + edited-query 2,300 anagram index) and {n_pg:,} realistic 256 B RPER pages, showing <code>UTF8-Macro</code> achieves <code>95.4–98.6%</code> insertion resync, <code>0.65–0.82×</code> sub-raw-size page storage, <code>98.5–99.6%</code> 256 B page Top-1, and <code>100.0%</code> pairwise anagram discrimination.</li>
    <li><strong>Near-embedding-speed GPU conditional generation (Section 4.2, Table 3, Figures 4–5):</strong> Under strict iso-byte training (<code>~4.9M</code> bytes) and matched 512 B five-trial generation on an NVIDIA L4 GPU, <code>Fixed-24B + BCH-2</code> achieves <code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code> (<strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong> of <code>StdEmb</code>) at matched BPB (<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code>), online incremental <code>SU(2)</code> improves exact quaternion generation from <code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}×</code> to <code>{ga['fixed_24b_su2_online']['rel_speed_median_x']:.2f}×</code> at <code>3.2×10<sup>−7</sup></code> equivalence, and <code>UTF8-Macro(16..28) + BCH-2</code> with minimum-length <code>EOS</code> masking reaches <code>{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code> (<code>{mac_spd_x:.2f}×</code> faster than <code>UTF8-Heuristic</code>).</li>
  </ul>

  <h2>2. Method: S³ Compression, UTF-8 Macro-Patching, and BCH-2 Monoid Reduction</h2>
  <p><strong>Small-Angle <code>SU(2)</code> Keys and <code>S³</code> 3-Component + Sign-Bit Packing.</strong> Each byte <code>b ∈ {{0,…,255}}</code> maps to <code>C = 8</code> unit quaternions <code>q<sub>c</sub>(b) = cos θ + sin θ · u<sub>b,c</sub> ∈ S³</code> with unit axes <code>u<sub>b,c</sub> ∈ S²</code> and single-span optimal angle <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> (<code>0.423 rad</code> at <code>L=16</code>, <code>0.391 rad</code> at <code>L=20</code>). Because every composed patch key <code>Q<sub>c</sub> = (w<sub>c</sub>, v<sub>c</sub>)</code> lies on the unit 3-sphere <code>S³</code>, its scalar magnitude is algebraically redundant: <code>|w<sub>c</sub>| = √(max(0, 1 − ‖v<sub>c</sub>‖²))</code> (Lean <code>P5-8a</code>: <code>s3_normSq_recovery</code>). Storing only the three imaginary coordinates <code>v<sub>c</sub> ∈ ℝ³</code> plus 1 sign bit for <code>sign(w<sub>c</sub>)</code> preserves full inner-product polarity (unlike projective <code>SO(3)</code>) while packing 8 channels into exact <strong><code>13 B/key</code></strong> (<code>24×INT4 = 12 B + 1 B signs</code>) or <strong><code>10 B/key</code></strong> (<code>24×INT3 in [−3,+3] = 9 B + 1 B signs</code>, <code>−37.5%</code> vs. 16 B).</p>
  <p><strong><code>O(1)</code>-Depth <code>BCH-2</code> Non-Commutative Feature Map.</strong> Eager binary-tree <code>SU(2)</code> reduction over a 24-byte patch executes <code>⌈log<sub>2</sub> 24⌉ = 5</code> sequential quaternion stages (~110 small kernel launches at <code>B = 1</code>), creating GPU dispatch overhead during free generation. Guided by the second-order Baker–Campbell–Hausdorff (Magnus) expansion of <code>exp(θU<sub>1</sub>)⋯exp(θU<sub>L</sub>)</code>, we define the <code>BCH-2</code> non-commutative patch descriptor over <code>C</code> channels using three parallel <code>O(1)</code>-depth operations: <code>Ω₁ = θ ∑<sub>t=1</sub><sup>L</sup> u<sub>t</sub></code> (first-order sum) and <code>Ω₂ = θ² ∑<sub>i&lt;j</sub> (u<sub>i</sub> × u<sub>j</sub>) = θ² ∑<sub>t=1</sub><sup>L</sup> (cumsum(u)<sub>t−1</sub> × u<sub>t</sub>)</code> (antisymmetric order-sensitive area), L2-normalized per channel and concatenated into <code>[Ω̂₁, Ω̂₂] ∈ ℝ<sup>6C</sup></code> (<code>12 B/key</code> at <code>C=4</code> INT4, <code>15 B/key</code> at <code>C=5</code> INT4). Because <code>Lθ &gt; π</code> at <code>L = 24</code> exceeds the Magnus convergence radius, we treat <code>BCH-2</code> strictly as an algebraic non-commutative feature map rather than an exact <code>SU(2)</code> Taylor approximation. Crucially, <code>(Ω₁, Ω₂)</code> forms an exact associative monoid under concatenation: <code>Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)</code> (Lean <code>P5-8d</code>; empirically verified to <code>{gp['bch2_monoid_append_max_diff']:.2e}</code>), while swapping any two bytes flips <code>Ω₂(v, u) = −Ω₂(u, v)</code> (Lean <code>P5-8c</code>).</p>
  <p><strong>Stateless <code>UTF8-Macro</code> Patching and Minimum-Length <code>EOS</code> Masking.</strong> Fixed-width intervals fail insertion resynchronization (<code>0.0%</code>) not because of patch length <code>L</code>, but because boundaries depend on global byte offset. <code>UTF8-Macro(min_len, max_len)</code> triggers a boundary at offset <code>i + 1</code> only when <code>data[i+1]</code> is not a UTF-8 continuation byte (<code>(b &amp; 0xC0) ≠ 0x80</code>, Lean <code>P5-2</code>) and either <code>cur ≥ max_len</code> or (<code>cur ≥ min_len</code> and <code>data[i] ∈ delims ∨ h<sub>3</sub>(b<sub>i−2..i</sub>) = 0</code>). Because the trigger is stateless, insertions resynchronize within one macro-patch (<code>95.4–98.6%</code>). During greedy conditional generation, structurally masking local <code>EOS</code> logits for <code>t &lt; min_len</code> prevents premature short-patch collapse and guarantees <code>Gen K̄ ≥ min_len</code>.</p>
  <p><strong>Online Incremental <code>SU(2)</code> Generation.</strong> For exact <code>SU(2)</code> decoding without changing trained weights, updating the <code>[8, 4]</code> quaternion accumulator incrementally per emitted byte eliminates tree-reduction kernel launches at patch completion (verified against parallel binary-tree reduction to <code>max_diff = {gp['online_vs_tree_su2_max_diff']:.2e}</code>).</p>
  {html_table(["ID", "Lean 4.36.0 Theorem Identifier(s)", f"Mechanized Scope ({lean_n} lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Standalone Lean 4.36.0 formal invariants, including Theorem P5-8 for S³ scalar recovery and the BCH-2 associative monoid law.")}

  <h2>3. Experimental Setup</h2>
  <p><strong>Disjoint Multilingual Dual-Regime Retrieval Protocol.</strong> Evaluation documents ({n_cl} disjoint document clusters across EN, JA, and Python) are strictly separated at the topic/file level from calibration/training corpora (4 EN, 4 JA, 39 Python files). We benchmark 13 boundary/encoding configurations across three shared random unit-axis tables (seeds 101, 202, 303) on two regimes: (a) <strong>2,000 short passages</strong> (48–60 B; 1,200 strict UTF-8 edits across <code>head_ins</code>, <code>mid_ins</code>, <code>mid_sub</code>, <code>mid_swap</code>, 0 decode failures, 0 no-ops) plus an <strong>edited-query 2,300-candidate strict anagram index</strong> (all 1,200 edited queries against 2,000 real passages + 300 reversed-8B-window byte-multiset distractors under strict <code>&gt;</code> tie-breaking) and direct 300-pair clean-vs-anagram discrimination; and (b) <strong>{n_pg:,} realistic 256 B RPER pages</strong> (240–264 B, 800 strict UTF-8 edits) across all {n_cl} clusters. Boundary resynchronization is micro-averaged over 300 strictly non-overlapping 256 B windows. Paired 95% CIs use 5,000 cluster-bootstrap resamples.</p>
  <p><strong>Iso-Byte, Matched-512B GPU Generation Protocol.</strong> All nine models (~7.5–7.8M parameters; 4-layer Transformer, <code>d = 384</code>, plus 192-unit conditional byte-feedback GRU local decoder; conditional logit sensitivity verified at <code>max_diff = {gp['conditional_feedback_unit_test_max_diff']:.4f}</code>) are trained for 600 BF16 steps under an iso-byte budget (<code>4.78M–5.07M</code> training bytes) on a single NVIDIA L4 GPU (22.03 GB VRAM, PyTorch 2.14.1+cu130). Free generation emits exactly 512 bytes from an identical 64 B prompt over five synchronized trials after warmup; we report median and IQR relative throughput ratios with <code>Byte-LM = 1.00×</code> (absolute median <code>{ga['byte_lm_k1']['median_bps']:.1f} B/s</code>) and percentage of the <code>Fixed-24B + StdEmb</code> control (<code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code>, <code>{ga['fixed_24b_stdemb']['median_bps']:.1f} B/s</code>).</p>

  <h2>4. Results</h2>
  <h3>4.1 Sub-Raw-Size Compression, Dual-Regime Retrieval, and Order Sensitivity</h3>
  <p>Table 2 and Figures 1–3 present 3-seed multilingual retrieval, persistent storage, and anagram discrimination across both passage regimes:</p>
  <p><strong>(1) <code>S³</code> <code>10 B</code> INT3 packing cuts persistent storage by <code>37.5%</code> at virtually zero accuracy cost.</strong> On <code>UTF8-Heuristic</code>, replacing <code>16 B</code> INT4 with <code>10 B</code> <code>S³</code> 8ch-INT3 reduces persistent key storage from <code>{sh['utf8_heur_su2_16b']['persist_key_vs_raw_x']:.2f}×</code> to <code>{sh['utf8_heur_su2_10b']['persist_key_vs_raw_x']:.2f}×</code> raw text (<code>{pg['utf8_heur_su2_16b']['persist_key_vs_raw_x']:.2f}× → {pg['utf8_heur_su2_10b']['persist_key_vs_raw_x']:.2f}×</code> on 256 B pages) while retaining <code>{sh['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code> mean Top-1 (paired 95% CI vs. 16 B: <code>{cis['utf8_heur_10b - utf8_heur_16b']['mean_diff_pp']:+.2f} pp [{cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][0]:+.2f}, {cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][1]:+.2f}]</code>), <code>{sh['utf8_heur_su2_10b']['head_ins_pct']:.2f}%</code> <code>head_ins</code>, and <code>{pg['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code> on 256 B pages (Figure 1).</p>
  <p><strong>(2) <code>UTF8-Macro</code> breaks below <code>1.0×</code> raw-text storage while preserving <code>{rs['utf8_macro_16_28']['resync_insert_pct']:.1f}–{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code> edit resynchronization.</strong> On realistic 256 B RPER pages, <code>UTF8-Macro(12..24) + BCH-2 (12 B/key)</code> achieves <strong><code>{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code></strong> Top-1 and <strong><code>{pg['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%</code></strong> <code>head_ins</code> at <strong><code>{pg['utf8_macro_12_24_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code></strong> raw text (<code>{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code> insertion resync); <code>UTF8-Macro(16..28) + BCH-2</code> compresses further to <strong><code>{pg['utf8_macro_16_28_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code></strong> raw text with <code>{pg['utf8_macro_16_28_bch2_12b']['mean_top1_pct']:.2f}%</code> Top-1 and <code>{rs['utf8_macro_16_28']['resync_insert_pct']:.1f}%</code> resync. On short 48–60 B passages—where a 15–20 B macro-patch spans a third of the passage—<code>UTF8-Macro(12..24) + BCH-2</code> still beats <code>Fixed-24B + SU(2)</code> by <code>{sh['utf8_macro_12_24_bch2_12b']['head_ins_pct'] - sh['fixed_24b_su2_16b']['head_ins_pct']:+.2f} pp</code> on <code>head_ins</code> (<code>{sh['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%</code> vs. <code>{sh['fixed_24b_su2_16b']['head_ins_pct']:.2f}%</code>; Figure 2), and <code>Fixed-24B + BCH-2 (12 B, {sh['fixed_24b_bch2_12b']['persist_key_vs_raw_x']:.2f}×)</code> improves over <code>Fixed-24B + SU(2) (16 B)</code> by <code>{cis['fixed_24b_bch2_12b - fixed_24b_su2_16b']['mean_diff_pp']:+.2f} pp [{cis['fixed_24b_bch2_12b - fixed_24b_su2_16b']['ci95_pp'][0]:+.2f}, {cis['fixed_24b_bch2_12b - fixed_24b_su2_16b']['ci95_pp'][1]:+.2f}]</code> because <code>Ω₁</code> preserves partial-patch byte overlap under boundary shifts.</p>
  <p><strong>(3) Both compressed <code>S³</code> <code>SU(2)</code> and <code>BCH-2</code> preserve edit-robust order sensitivity where <code>MeanPool</code> collapses.</strong> On the edited-query 2,300-candidate anagram index (simultaneously requiring edit resilience and byte-order discrimination), <code>UTF8-Heuristic</code> retains <strong><code>{sh['utf8_heur_su2_10b']['ana23_pct']:.2f}%</code></strong> (<code>10 B</code> <code>S³</code>) and <strong><code>{sh['utf8_heur_bch2_15b']['ana23_pct']:.2f}%</code></strong> (<code>15 B</code> <code>BCH-2</code>), <code>UTF8-Macro(12..24) + BCH-2</code> retains <strong><code>{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%</code></strong>, and every compressed <code>SU(2)</code>/<code>BCH-2</code> arm achieves <strong><code>100.0%</code></strong> direct 300-pair discrimination, whereas unordered <code>MeanPool (16 B INT4)</code> collapses to <strong><code>0.0% / 0.0%</code></strong> (Figure 3).</p>
  {html_table(["Boundary Rule", "Key Encoding", "Ins. Resync", "Persist (Short/256B)", "Short head_ins", "Short Mean Top-1", "Anagram (Ed-2.3k/Pair)", "256B head_ins", "256B Mean Top-1"], t_ret, f"<strong>Table 2.</strong> 3-seed shared-axis multilingual retrieval ({n_cl} disjoint document clusters) on 2,000 short passages (48–60 B) and {n_pg:,} realistic 256 B RPER pages.")}
  <p><strong>(4) Equal-12 B/key <code>BCH-2</code> component decomposition (Table 2b).</strong> Holding key storage strictly fixed at <code>12 B/key</code> across three seeds, <code>Ω₁-only</code> (commutative sum) collapses to <strong><code>0.0%</code></strong> on intra-patch byte reversal under both boundaries and to <code>15.53%</code> on <code>Fixed-24B</code> edited-query 2,300-anagram retrieval; <code>Ω₂-only</code> (antisymmetric cross-product area) restores <code>100.0%</code> intra-patch order sensitivity but trails on 256 B pages; combining <code>[Ω₁, Ω₂]</code> at the same <code>12 B/key</code> budget preserves <code>100.0%</code> intra-patch order discrimination and on <code>Fixed-24B</code> strictly dominates both single-term variants across all short-passage metrics (<code>{d_o1:+.2f} pp</code> Top-1 over <code>Ω₁-only</code>, <code>{d_o2:+.2f} pp</code> over <code>Ω₂-only</code>).</p>
  {html_table(["Boundary", "Equal-12 B/key Variant", "Short head_ins", "Short Top-1", "Ed-2.3k Ana.", "Intra-Patch Rev.", "256B Top-1"], t_ab, "<strong>Table 2b.</strong> Equal-12 B/key BCH-2 component ablation (3 shared-axis seeds): Ω₁ supplies shift tolerance while Ω₂ supplies non-commutative intra-patch order sensitivity.")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1: Storage compression vs Top-1"/>
    <div class="caption"><strong>Figure 1.</strong> Persistent key storage ratio (× raw text) versus 2,000-passage mean Top-1 across <code>S³</code> 10–13 B and <code>BCH-2</code> 12–15 B configurations.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2: Prefix insertion short vs 256B"/>
    <div class="caption"><strong>Figure 2.</strong> Prefix-insertion (<code>head_ins</code>) Top-1 comparing short 48–60 B passages against realistic 256 B RPER pages across boundary widths and encodings.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3: Anagram discrimination"/>
    <div class="caption"><strong>Figure 3.</strong> Strict order-sensitive anagram discrimination (edited-query 2,300-candidate strict Top-1 and 300-pair clean-vs-anagram): <code>MeanPool</code> collapses to <code>0.0%</code> while <code>S³</code> <code>10 B</code> and <code>BCH-2</code> <code>12 B</code> retain high simultaneous edit + order accuracy.</div>
  </div>

  <h3>4.2 Near-Embedding-Speed GPU Generation and Unified Dynamic Patching</h3>
  <p>Table 3 and Figures 4–5 isolate the throughput and BPB impact of <code>BCH-2</code>, online incremental <code>SU(2)</code>, and <code>UTF8-Macro</code> on NVIDIA L4:</p>
  <p><strong>(1) <code>Fixed-24B + BCH-2</code> reaches <code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code> of standard-embedding speed at matched 22 global steps and matched BPB.</strong> Enforcing identical <code>22</code> global steps (<code>Gen K̄ = 23.27 B</code>, <code>0.0%</code> early <code>EOS</code>) across all four <code>Fixed-24B</code> arms eliminates step-count confounding: replacing eager 5-stage binary-tree <code>SU(2)</code> (<code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}×</code>, <code>{ga['fixed_24b_su2_tree']['pct_of_stdemb']:.1f}%</code> of <code>StdEmb</code>) with <code>O(1)</code>-depth 3-op <code>BCH-2</code> raises median relative throughput to <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong> (IQR <code>[{ga['fixed_24b_bch2']['rel_speed_iqr_x'][0]:.2f}, {ga['fixed_24b_bch2']['rel_speed_iqr_x'][1]:.2f}]</code>) vs. <code>Fixed-24B + StdEmb</code>'s <code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code>—eliminating <code>{gap_red}%</code> of the speed gap while improving standalone BPB by <code>−0.173</code> over pure <code>SU(2)</code> (<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code> vs. <code>{ga['fixed_24b_su2_tree']['mean_bpb']:.3f}</code>; within <code>+0.013</code> of <code>StdEmb</code> <code>{ga['fixed_24b_stdemb']['mean_bpb']:.3f}</code>). For exact <code>SU(2)</code> weights, online incremental updates lift throughput from <code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}×</code> to <code>{ga['fixed_24b_su2_online']['rel_speed_median_x']:.2f}×</code> (<code>{ga['fixed_24b_su2_online']['pct_of_stdemb']:.1f}%</code> of <code>StdEmb</code>) with zero approximation error.</p>
  <p><strong>(2) <code>UTF8-Macro + BCH-2</code> bridges edit-resilient retrieval and fast dynamic generation.</strong> With structural minimum-length <code>EOS</code> masking, <code>UTF8-Macro(16..28) + BCH-2</code> increases <code>Gen K̄</code> from <code>4.00 B</code> (<code>UTF8-Heuristic</code>) to <code>16.00 B</code>, accelerating generation by <strong><code>{mac_spd_x:.2f}×</code></strong> (<code>{ga['utf8_heur_su2_tree']['rel_speed_median_x']:.2f}× → {ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code>, <code>{ga['utf8_macro_16_28_bch2']['pct_of_stdemb']:.1f}%</code> of <code>StdEmb</code>), lowering BPB by <code>−0.309</code> (<code>{ga['utf8_heur_su2_tree']['mean_bpb']:.3f} → {ga['utf8_macro_16_28_bch2']['mean_bpb']:.3f}</code>), and cutting peak VRAM from <code>624.5</code> (<code>Byte-LM</code>) to <code>278.1 MB</code>—while maintaining <code>{rs['utf8_macro_16_28']['resync_insert_pct']:.1f}%</code> insertion resynchronization and <code>0.65×</code> 256 B page storage.</p>
  {html_table(["Model Arm (Iso-Byte ~4.9M B, 512B Exact)", "Train B", "Train / Gen K̄", "Rel. Speed [IQR]", "% StdEmb", "EN BPB", "JA BPB", "Py BPB", "Mean BPB", "ΔBPB"], t_gpu, "<strong>Table 3.</strong> Iso-byte NVIDIA L4 conditional generation benchmark (600 BF16 steps, 5 synchronized 512 B trials). Retrieval and generation are evaluated independently.")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4: L4 relative speed"/>
    <div class="caption"><strong>Figure 4.</strong> Relative free-generation throughput ratio (median and IQR over five synchronized 512-byte trials, <code>Byte-LM = 1.00×</code>). Dashed line marks <code>95%</code> of <code>Fixed-24B + StdEmb</code>.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5: Held-out BPB"/>
    <div class="caption"><strong>Figure 5.</strong> Held-out 3-domain Mean BPB (lower is better) in identical model order to Figure 4.</div>
  </div>

  <h2>5. Limitations</h2>
  <p>Several experimental boundaries qualify these findings. First, iso-byte 600-step GPU runs match training bytes (<code>4.78M–5.07M</code> B) rather than total training FLOPs, and retrieval and generation are benchmarked separately rather than inside one jointly trained retrieval-augmented model; <code>Byte-LM</code> still retains the lowest 600-step BPB (<code>{ga['byte_lm_k1']['mean_bpb']:.3f}</code>). Second, <code>BCH-2</code> operates outside the strict Magnus convergence radius at <code>L = 24, θ = 0.425</code> and should be regarded as a provably non-commutative associative feature map (Lean <code>P5-8</code>) rather than an exact <code>O(θ³)</code> <code>SU(2)</code> approximation. Third, on short 48–60 B passages (2.5–3.5 macro-patches), <code>UTF8-Macro</code> incurs <code>~6 pp</code> lower <code>head_ins</code> than <code>UTF8-Heuristic</code> because a single prefix edit affects a larger fraction of the snippet; the full advantage of <code>UTF8-Macro</code> materializes at realistic 256 B page lengths. Fourth, persistent storage ratios exclude temporary unpacked search buffers. Finally, Lean <code>P5-5</code> and <code>P5-8</code> mechanize integer-ring algebraic identities rather than real-valued probabilistic expectations on <code>S²</code>.</p>

  <h2>6. Related Work</h2>
  <p>Subword tokenizers (BPE [5], SentencePiece [6]) compress frequent substrings but couple representations to static vocabularies and suffer boundary breakage under single-byte edits. Byte-level models (ByT5/CANINE [7]) remove vocabularies at high sequence cost, motivating hierarchical patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic equal-info windows [10], and visual pixel-grid byte packing (PIXEL [15], PixelOmni [16]). Content-defined chunking (FastCDC [11]) and edit-aware chunk reuse [14] address boundary resynchronization, while quaternion networks [12] and non-commutative holographic binding (GHRR [13], FHRR [14]) study hypercomplex representations. Unlike visual rendering pipelines (PIXEL) or neural entropy patchers (BLT), our framework requires zero fonts, zero vocabularies, and zero auxiliary entropy models while jointly delivering sub-raw-size physical bit-packed keys (<code>0.51–0.82×</code>), <code>95–99%</code> edit resynchronization, <code>100%</code> anagram discrimination, and <code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code> of standard-embedding GPU generation speed.</p>

  <h2>7. Conclusion</h2>
  <p>Combining <code>S³</code> 3-component + sign-bit packing (<code>10–13 B/key</code>), stateless <code>UTF8-Macro</code> boundaries with minimum-length <code>EOS</code> masking, and <code>O(1)</code>-depth <code>BCH-2</code> non-commutative reduction resolves both the persistent-storage and GPU-dispatch bottlenecks of tokenizer-free byte indexing. On {n_pg:,} realistic 256 B multilingual pages, <code>UTF8-Macro + BCH-2</code> compresses persistent keys to <code>{pg['utf8_macro_16_28_bch2_12b']['persist_key_vs_raw_x']:.2f}–{pg['utf8_macro_12_24_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code> raw text with <code>{pg['utf8_macro_16_28_bch2_12b']['mean_top1_pct']:.2f}–{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code> retrieval accuracy and <code>100.0%</code> pairwise/intra-patch order discrimination while accelerating dynamic generation to <code>{ga['utf8_macro_12_24_bch2']['rel_speed_median_x']:.2f}–{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code>; at matched 22-step fixed 24-byte intervals, <code>BCH-2</code> reaches <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong> (<strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong> of standard embeddings) at matched BPB (<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code>).</p>

  <h2>References</h2>
  {REFS_V07}
</body></html>"""


def build_ja_v07(d: dict) -> str:
    f1, f2, f3, f4, f5 = (
        b64("fig01_v07_compression.png"),
        b64("fig02_v07_head_ins.png"),
        b64("fig03_v07_anagram.png"),
        b64("fig04_v07_speed.png"),
        b64("fig05_v07_bpb.png"),
    )
    cpu, gpu, lean_n = d["cpu"], d["gpu"], d["lean_lines"]
    sh, pg, rs = cpu["short_2000_3seed"], cpu["page_256b_1200_3seed"], cpu["resync_non_overlapping_300"]
    n_cl = cpu["n_short_clusters"]
    n_pg = cpu["n_page256"]
    ga, gp = gpu["arms"], gpu["protocol"]
    mac_spd_x = ga["utf8_macro_16_28_bch2"]["rel_speed_median_x"] / ga["utf8_heur_su2_tree"]["rel_speed_median_x"]
    gap_red = round(100.0 * (ga["fixed_24b_bch2"]["pct_of_stdemb"] - ga["fixed_24b_su2_tree"]["pct_of_stdemb"]) / (100.0 - ga["fixed_24b_su2_tree"]["pct_of_stdemb"]))
    cis = cpu["paired_cluster_ci95_short"]
    ab12 = cpu["bch2_12b_component_ablation"]
    d_o1 = sh["fixed_24b_bch2_12b"]["mean_top1_pct"] - ab12["fixed_24b"]["omega1_8ch"]["short"]["mean_top1_pct"]
    d_o2 = sh["fixed_24b_bch2_12b"]["mean_top1_pct"] - ab12["fixed_24b"]["omega2_8ch"]["short"]["mean_top1_pct"]
    t_ab = [
        ["UTF8-Macro(12..24)", "Ω₁ 単体 (8ch, 12B)", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega1_8ch']['short']['ana23_pct']:.2f}%", f"<strong>{ab12['utf8_macro_12_24']['omega1_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{ab12['utf8_macro_12_24']['omega1_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["UTF8-Macro(12..24)", "Ω₂ 単体 (8ch, 12B)", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['ana23_pct']:.2f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%", f"{ab12['utf8_macro_12_24']['omega2_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["UTF8-Macro(12..24)", "<strong>Full [Ω₁, Ω₂] (4ch, 12B)</strong>", f"{sh['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%", f"{sh['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%", f"{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%", f"<strong>{ab12['utf8_macro_12_24']['full_4ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "Ω₁ 単体 (8ch, 12B)", f"{ab12['fixed_24b']['omega1_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['fixed_24b']['omega1_8ch']['short']['mean_top1_pct']:.2f}%", f"<strong>{ab12['fixed_24b']['omega1_8ch']['short']['ana23_pct']:.2f}%</strong>", f"<strong>{ab12['fixed_24b']['omega1_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{ab12['fixed_24b']['omega1_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "Ω₂ 単体 (8ch, 12B)", f"{ab12['fixed_24b']['omega2_8ch']['short']['head_ins_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['mean_top1_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['ana23_pct']:.2f}%", f"{ab12['fixed_24b']['omega2_8ch']['short']['intra_patch_rev_pair_pct']:.1f}%", f"{ab12['fixed_24b']['omega2_8ch']['page256']['mean_top1_pct']:.2f}%"],
        ["Fixed-24B", "<strong>Full [Ω₁, Ω₂] (4ch, 12B)</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['head_ins_pct']:.2f}%</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['mean_top1_pct']:.2f}%</strong>", f"<strong>{sh['fixed_24b_bch2_12b']['ana23_pct']:.2f}%</strong>", f"<strong>{ab12['fixed_24b']['full_4ch']['short']['intra_patch_rev_pair_pct']:.1f}%</strong>", f"{pg['fixed_24b_bch2_12b']['mean_top1_pct']:.2f}%"],
    ]
    t_lean = make_lean_rows("ja")
    t_ret = make_retrieval_rows(cpu)
    t_gpu = make_gpu_rows(gpu)

    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.7 · 独立 Lean 4.36.0（{lean_n} 行, 0 sorry, Mathlib 非依存） · Archive DOI: 10.5281/zenodo.25148415</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">概要</div>
    <p>生 UTF-8 バイト列上の永続外部 KV 索引は、編集耐性検索・永続鍵容量・パッチ生成速度の三者トレードオフに直面する。本稿では、(i) 単位 3 次元球面 <code>S³</code> の冗長 1 成分を削り符号 1 bit で復元する <code>3 成分＋符号ビット圧縮</code>（<code>16 B → 10 B/key</code>、<code>−37.5%</code>）、(ii) 生成時の最小長 <code>EOS</code> マスクを備えた状態非依存 <code>UTF8-Macro</code> 分割（<code>12–28 B</code>）、(iii) 3 並列 <code>O(1)</code> 深さ演算の 2 次 Baker–Campbell–Hausdorff（<code>BCH-2</code>）非可換特徴写像（<code>Ω₁ = θ∑u<sub>t</sub></code>, <code>Ω₂ = θ²∑<sub>i&lt;j</sub>(u<sub>i</sub>×u<sub>j</sub>)</code>）を導入し、独立 Lean 4.36.0（<code>P5-1..P5-8</code>、{lean_n} 行・0 sorry）で代数恒等式を機械検証した。3 シード共有軸・{n_cl} 独立文書クラスタ（EN/JA/Python）では、<code>S³</code> <code>10 B</code> パックが <code>UTF8-Heuristic</code> の永続容量を原文比 <code>2.48× → 1.55×</code> へ削減しつつ検索精度を維持し（<code>{sh['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code> 対 <code>{sh['utf8_heur_su2_16b']['mean_top1_pct']:.2f}%</code>、対応差 95% CI <code>{cis['utf8_heur_10b - utf8_heur_16b']['mean_diff_pp']:+.2f} pp [{cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][0]:+.2f}, {cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][1]:+.2f}]</code>）、<code>UTF8-Macro(12..24) + BCH-2 (12 B/key)</code> は {n_pg:,} 件の 256 B 実ページで挿入再同期 <code>{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code>・原文未満容量 <code>0.82×</code>・Top-1 <code>{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code>（<code>head_ins {pg['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%</code>）、さらに <code>MeanPool</code> が <code>0.0%</code> へ崩壊するアナグラム対比較で <code>100.0%</code>（編集後 2,300 候補 <code>{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%</code>）を達成した。単一 NVIDIA L4 の等バイト（約 <code>4.9M</code> B）・厳密 512 B 生成評価では、<code>Fixed-24B + BCH-2</code> が通常埋め込み対照（<code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code>）の <strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong> に迫る <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong> と同等 BPB（<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code> 対 <code>{ga['fixed_24b_stdemb']['mean_bpb']:.3f}</code>）を両立し、<code>UTF8-Macro(16..28) + BCH-2</code> は <code>UTF8-Heuristic</code>（<code>{ga['utf8_heur_su2_tree']['rel_speed_median_x']:.2f}×</code>）比 <code>{mac_spd_x:.2f}×</code> 高速な <code>{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code>（BPB <code>{ga['utf8_macro_16_28_bch2']['mean_bpb']:.3f}</code>、256 B ページ容量 <code>0.65×</code>）を実現した。</p>
  </div>

  <h2>1. 序論</h2>
  <p>トークナイザ不要のバイト列言語モデルは静的語彙を排せる一方、永続外部 KV 記憶（RPER [2] 等）と接続すると「編集耐性検索・永続鍵容量・GPU 生成速度」の三者対立が生じる。細かい内容依存分割（<code>UTF8-Heuristic</code>、<code>K̄ ≈ 6.5 B</code>）は高い挿入再同期（<code>&gt;99%</code>）を示す反面、永続鍵が原文の <code>2.48×</code> に膨張し、自由生成も <code>EOS</code> 頻発で <code>1.49×</code> に留まる。逆に広い固定幅（<code>Fixed-24B</code>）は省容量（<code>0.71×</code>）・高速だが挿入再同期が <code>0.0%</code> であり、さらに eager な二分木 <code>SU(2)</code> 簡約はカーネル起動遅延により通常埋め込みより遅くなる。</p>
  <p>本稿では非可換な順序識別性と編集再同期を保ったまま、永続鍵のさらなる圧縮と通常埋め込み並み（<code>≥95%</code>）の生成速度を両立する 4 つの貢献を示す。</p>
  <ul class="contrib">
    <li><strong><code>S³</code> 3 成分＋符号ビット圧縮（第 2 節・Table 2・Figure 1）：</strong>単位球面条件 <code>w² + ‖v‖² = 1</code> からスカラー成分の大きさを復元可能とし、<code>13 B</code>（8ch INT4）および <code>10 B</code>（8ch INT3、<code>−37.5%</code>）へ実パック。<code>UTF8-Heuristic</code> の容量を <code>2.48× → 1.55×</code> へ削減しつつ <code>head_ins</code> 劣化ゼロ（<code>96.89%</code>）を達成した。</li>
    <li><strong><code>O(1)</code> 深さ <code>BCH-2</code> 非可換簡約と Lean 4.36.0 形式検証（第 2 節・Table 1）：</strong>3 並列演算（<code>sum</code>・<code>cumsum</code>・<code>cross</code>）の <code>BCH-2</code> 特徴写像を定式化し、<code>S³</code> 復元恒等式・交換反転性・結合モノイド則 <code>Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)</code> を独立 Lean 4.36.0（定理 <code>P5-8</code>、{lean_n} 行・0 sorry）で機械検証した。</li>
    <li><strong><code>UTF8-Macro</code> による二領域多言語検索評価（第 4.1 節・Table 2・Figures 1–3）：</strong>3 シード共有軸・{n_cl} 独立文書クラスタ上で短断片 2,000 件（48–60 B＋編集後クエリ 2,300 アナグラム索引）と実ページ {n_pg:,} 件（256 B）を併測し、<code>UTF8-Macro</code> が挿入再同期 <code>95.4–98.6%</code>・原文未満容量 <code>0.65–0.82×</code>・256 B ページ Top-1 <code>98.5–99.6%</code>・対アナグラム識別 <code>100.0%</code> を達成することを示した。</li>
    <li><strong>通常埋め込み比 <code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code> の GPU 生成速度（第 4.2 節・Table 3・Figures 4–5）：</strong>単一 NVIDIA L4 の等バイト学習・厳密 512 B×5 回計時で、全 4 種の <code>Fixed-24B</code> 構成を厳密 <code>22</code> 大域ステップへ統一した比較により、<code>Fixed-24B + BCH-2</code> が <code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code>（<code>StdEmb</code> 比 <strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong>）・BPB <code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code> を達成。オンライン漸進 <code>SU(2)</code> も誤差 <code>3.2×10<sup>−7</sup></code> で <code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}× → {ga['fixed_24b_su2_online']['rel_speed_median_x']:.2f}×</code>（<code>{ga['fixed_24b_su2_online']['pct_of_stdemb']:.1f}%</code>）へ高速化し、最小長 <code>EOS</code> マスク付 <code>UTF8-Macro(16..28) + BCH-2</code> が <code>{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code>（<code>UTF8-Heuristic</code> 比 <code>{mac_spd_x:.2f}×</code>）を達成した。</li>
  </ul>

  <h2>2. 手法：S³ 圧縮・UTF-8 マクロ分割・BCH-2 モノイド簡約</h2>
  <p><strong><code>S³</code> 3 成分＋1 bit 符号圧縮：</strong>微小角単位四元数鍵 <code>Q<sub>c</sub> = (w<sub>c</sub>, v<sub>c</sub>) ∈ S³</code>（<code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code>）は単位ノルム制約より <code>|w<sub>c</sub>| = √(max(0, 1 − ‖v<sub>c</sub>‖²))</code> でスカラー絶対値が厳密復元できる（Lean <code>P5-8a</code>：<code>s3_normSq_recovery</code>）。虚部 3 成分 <code>v<sub>c</sub></code> と符号 1 bit のみを保存することで内積符号を完全保存したまま、8 チャネルを <strong><code>13 B/key</code></strong>（24×INT4 + 符号 1 B）または <strong><code>10 B/key</code></strong>（24×INT3 + 符号 1 B、従来比 <code>−37.5%</code>）へ実パックできる。</p>
  <p><strong><code>O(1)</code> 深さ <code>BCH-2</code> 非可換特徴写像：</strong>24 B パッチの eager 二分木 <code>SU(2)</code> 簡約は <code>B = 1</code> 生成時に約 110 回の極小カーネル起動を伴う。2 次 BCH/Magnus 展開に着想を得て、<code>Ω₁ = θ ∑<sub>t</sub> u<sub>t</sub></code> と反対称面積 <code>Ω₂ = θ² ∑<sub>i&lt;j</sub> (u<sub>i</sub> × u<sub>j</sub>) = θ² ∑<sub>t</sub> (cumsum(u)<sub>t−1</sub> × u<sub>t</sub>)</code> を 3 並列 <code>O(1)</code> 演算で計算し、チャネル別 L2 正規化して <code>[Ω̂₁, Ω̂₂] ∈ ℝ<sup>6C</sup></code>（<code>C=4</code> INT4 で <code>12 B/key</code>、<code>C=5</code> で <code>15 B/key</code>）とする。<code>L = 24</code> では <code>Lθ &gt; π</code> で Magnus 収束半径外となるため厳密 <code>SU(2)</code> 近似ではなく非可換特徴写像として位置づける。<code>(Ω₁, Ω₂)</code> は結合モノイド則 <code>Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)</code>（Lean <code>P5-8d</code>、実測誤差 <code>{gp['bch2_monoid_append_max_diff']:.2e}</code>）と交換反転性 <code>Ω₂(v, u) = −Ω₂(u, v)</code>（Lean <code>P5-8c</code>）を満たす。</p>
  <p><strong>状態非依存 <code>UTF8-Macro</code> と最小長 <code>EOS</code> マスク・オンライン <code>SU(2)</code>：</strong><code>UTF8-Macro(min_len, max_len)</code> は UTF-8 継続バイト保護（Lean <code>P5-2</code>）と局所 3 B ハッシュ＋区切り文字で <code>12–28 B</code> マクロ境界を切り、挿入後 1 パッチ以内で再同期する（<code>95.4–98.6%</code>）。貪欲生成時は <code>t &lt; min_len</code> の <code>EOS</code> を構造マスクして <code>Gen K̄ ≥ min_len</code> を保証する。また厳密 <code>SU(2)</code> 生成時は 1 バイト確定ごとに <code>[8, 4]</code> 積をオンライン漸進更新することでツリー起動遅延を排する（ツリー簡約との最大差 <code>{gp['online_vs_tree_su2_max_diff']:.2e}</code>）。</p>
  {html_table(["ID", "Lean 4.36.0 定理識別子", f"機械検証範囲（{lean_n} 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> 独立 Lean 4.36.0 形式不変量（S³ 復元と BCH-2 結合モノイド則 P5-8 を追加）。")}

  <h2>3. 実験設定（Methods）</h2>
  <p><strong>二領域多言語検索プロトコル：</strong>評価コーパス（{n_cl} 独立文書クラスタ、EN/JA/Py）を学習・校正コーパス（EN 4・JA 4・Py 39 ファイル）と厳格分離し、3 シード共有軸（101, 202, 303）上で 13 構成を (a) <strong>短断片 2,000 件</strong>（48–60 B、厳格 UTF-8 編集 1,200 試行、失敗 0・無変更 0）＋<strong>編集後クエリ 2,300 候補厳格アナグラム索引</strong>（編集後 1,200 クエリ対 2,000 実断片＋300 アナグラム誤候補、strict <code>&gt;</code> タイブレーク）＋300 対アナグラム直接識別、および (b) <strong>256 B RPER 実ページ {n_pg:,} 件</strong>（240–264 B、編集 800 試行）で評価した。再同期率は非重複 256 B 窓 300 本で計測し、95% CI は {n_cl} 文書クラスタ対ブートストラップ（5,000 回）で算出した。</p>
  <p><strong>等バイト・厳密 512 B GPU 生成計時：</strong>全 9 構成（約 7.5–7.8M パラメータ、4 層 Transformer <code>d = 384</code>＋条件付き GRU 局所復号器、入力依存テスト <code>max_diff = {gp['conditional_feedback_unit_test_max_diff']:.4f}</code>）を単一 NVIDIA L4（22.03 GB VRAM、BF16、PyTorch 2.14.1+cu130）で等バイト（<code>4.78M–5.07M</code> B、600 step）学習し、同一 64 B プロンプトから厳密 512 B を 5 回同期計時して Byte-LM（<code>1.00×</code>、中央値 <code>{ga['byte_lm_k1']['median_bps']:.1f} B/s</code>）比および <code>Fixed-24B + StdEmb</code>（<code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code>、<code>{ga['fixed_24b_stdemb']['median_bps']:.1f} B/s</code>）比を算出した。</p>

  <h2>4. 実験結果</h2>
  <h3>4.1 原文未満圧縮・二領域検索・順序識別</h3>
  <p>Table 2・Figures 1–3 に 3 シード共有軸での検索・容量・アナグラム識別結果を示す。</p>
  <p><strong>① <code>S³</code> <code>10 B</code> INT3 パックは精度をほぼ落とさず容量を <code>−37.5%</code> 削減する。</strong><code>UTF8-Heuristic</code> で <code>16 B</code> を <code>10 B</code>（8ch INT3 + 1 B 符号）へ置換すると、永続容量は <code>{sh['utf8_heur_su2_16b']['persist_key_vs_raw_x']:.2f}× → {sh['utf8_heur_su2_10b']['persist_key_vs_raw_x']:.2f}×</code>（256 B ページで <code>{pg['utf8_heur_su2_10b']['persist_key_vs_raw_x']:.2f}×</code>）へ縮小し、平均 Top-1 は <code>{sh['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code>（対 16 B 95% CI <code>{cis['utf8_heur_10b - utf8_heur_16b']['mean_diff_pp']:+.2f} pp [{cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][0]:+.2f}, {cis['utf8_heur_10b - utf8_heur_16b']['ci95_pp'][1]:+.2f}]</code>）、<code>head_ins</code> <code>{sh['utf8_heur_su2_10b']['head_ins_pct']:.2f}%</code>、256 B ページ <code>{pg['utf8_heur_su2_10b']['mean_top1_pct']:.2f}%</code> を維持した（Figure 1）。</p>
  <p><strong>② <code>UTF8-Macro</code> は <code>{rs['utf8_macro_16_28']['resync_insert_pct']:.1f}–{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code> 再同期を保ったまま原文未満容量（<code>0.65–0.82×</code>）を突破する。</strong>256 B 実ページでは <code>UTF8-Macro(12..24) + BCH-2 (12 B)</code> が原文比 <strong><code>{pg['utf8_macro_12_24_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code></strong> で Top-1 <strong><code>{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code></strong>・<code>head_ins</code> <strong><code>{pg['utf8_macro_12_24_bch2_12b']['head_ins_pct']:.2f}%</code></strong>（挿入再同期 <code>{rs['utf8_macro_12_24']['resync_insert_pct']:.1f}%</code>）、<code>UTF8-Macro(16..28) + BCH-2</code> が <strong><code>{pg['utf8_macro_16_28_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code></strong> で <code>{pg['utf8_macro_16_28_bch2_12b']['mean_top1_pct']:.2f}%</code> を達成した。短断片でも <code>UTF8-Macro(12..24) + BCH-2</code> は <code>Fixed-24B + SU(2)</code> を <code>head_ins</code> で <code>{sh['utf8_macro_12_24_bch2_12b']['head_ins_pct'] - sh['fixed_24b_su2_16b']['head_ins_pct']:+.2f} pp</code> 上回り（Figure 2）、<code>Fixed-24B + BCH-2 (12 B, {sh['fixed_24b_bch2_12b']['persist_key_vs_raw_x']:.2f}×)</code> も <code>Ω₁</code> の部分一致効果により <code>Fixed-24B + SU(2)</code> を <code>{cis['fixed_24b_bch2_12b - fixed_24b_su2_16b']['mean_diff_pp']:+.2f} pp</code> 上回った。</p>
  <p><strong>③ 圧縮 <code>S³</code> <code>SU(2)</code>・<code>BCH-2</code> は編集耐性と順序識別を同時達成する。</strong>編集後クエリ 2,300 候補厳格アナグラム索引では <code>UTF8-Heuristic</code> が <strong><code>{sh['utf8_heur_su2_10b']['ana23_pct']:.2f}%</code></strong>（<code>10 B</code> <code>S³</code>）・<strong><code>{sh['utf8_heur_bch2_15b']['ana23_pct']:.2f}%</code></strong>（<code>15 B</code> <code>BCH-2</code>）、<code>UTF8-Macro(12..24) + BCH-2</code> が <strong><code>{sh['utf8_macro_12_24_bch2_12b']['ana23_pct']:.2f}%</code></strong>、さらに全圧縮構成が 300 対直接識別 <strong><code>100.0%</code></strong> を維持する一方、可換 <code>MeanPool (16 B INT4)</code> は <strong><code>0.0% / 0.0%</code></strong> へ完全崩壊した（Figure 3）。</p>
  {html_table(["境界方式", "鍵符号化", "挿入再同期", "永続比 (短/256B)", "短 head_ins", "短 平均 Top-1", "アナグラム (編2.3k/対)", "256B head_ins", "256B 平均 Top-1"], t_ret, f"<strong>Table 2.</strong> 3 シード共有軸・{n_cl} 文書クラスタでの短断片 2,000 件および 256 B 実ページ {n_pg:,} 件の比較。")}
  <p><strong>④ 等 12 B/key 予算での <code>BCH-2</code> 成分分解（Table 2b）：</strong>鍵容量を厳密 <code>12 B/key</code> に揃えた 3 シード比較では、可換和 <code>Ω₁ 単体</code>は両境界のパッチ内バイト反転で <strong><code>0.0%</code></strong>（<code>Fixed-24B</code> 編集 2,300 候補でも <code>15.53%</code>）へ崩壊し、非可換外積 <code>Ω₂ 単体</code>は <code>100.0%</code> 識別を回復する一方 256 B ページで低下する。同一 <code>12 B/key</code> で結合した <code>Full [Ω₁, Ω₂]</code> はパッチ内反転 <code>100.0%</code> を保ちつつ、<code>Fixed-24B</code> の全短断片指標で双方を厳密に上回った（<code>Ω₁</code> 比 <code>{d_o1:+.2f} pp</code>、<code>Ω₂</code> 比 <code>{d_o2:+.2f} pp</code>）。</p>
  {html_table(["境界方式", "等 12 B/key 構成", "短 head_ins", "短 Top-1", "編 2.3k アナ", "パッチ内反転", "256B Top-1"], t_ab, "<strong>Table 2b.</strong> 等 12 B/key BCH-2 成分アブレーション（3 シード）：Ω₁ がシフト耐性、Ω₂ がパッチ内非可換順序識別を担う。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1"/>
    <div class="caption"><strong>Figure 1.</strong> <code>S³</code> 10–13 B および <code>BCH-2</code> 12–15 B 構成における永続鍵容量比と 2,000 短断片平均 Top-1。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2"/>
    <div class="caption"><strong>Figure 2.</strong> 短断片（48–60 B）と 256 B RPER 実ページにおける先頭挿入（<code>head_ins</code>）Top-1 の比較。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3"/>
    <div class="caption"><strong>Figure 3.</strong> 順序敏感アナグラム識別（編集後クエリ 2,300 候補厳格 Top-1 および 300 対直接比較）：<code>MeanPool</code> は <code>0.0%</code> へ崩壊。</div>
  </div>

  <h3>4.2 通常埋め込み並みの GPU 生成速度と統一動的パッチング</h3>
  <p>Table 3・Figures 4–5 に NVIDIA L4 上での等バイト生成速度・BPB を示す。</p>
  <p><strong>① 同一 22 大域ステップ下で <code>Fixed-24B + BCH-2</code> は通常埋め込みの <code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code> の速度と同等 BPB を達成した。</strong>全 4 種の <code>Fixed-24B</code> 構成を厳密 <code>22</code> ステップ（<code>Gen K̄ = 23.27 B</code>、早期 <code>EOS 0.0%</code>）に統一しステップ数交絡を排除した上で、eager 二分木 <code>SU(2)</code>（<code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}×</code>、<code>StdEmb</code> 比 <code>{ga['fixed_24b_su2_tree']['pct_of_stdemb']:.1f}%</code>）を <code>O(1)</code> 深さ 3 演算の <code>BCH-2</code> へ置換すると、相対速度中央値は <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong>（IQR <code>[{ga['fixed_24b_bch2']['rel_speed_iqr_x'][0]:.2f}, {ga['fixed_24b_bch2']['rel_speed_iqr_x'][1]:.2f}]</code>、対 <code>StdEmb</code> <code>{ga['fixed_24b_stdemb']['rel_speed_median_x']:.2f}×</code> の <strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong>）へ到達し、速度差の <code>{gap_red}%</code> を解消すると同時に純粋 <code>SU(2)</code> 単体より BPB を <code>−0.173</code> 改善した（<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code> 対 <code>{ga['fixed_24b_su2_tree']['mean_bpb']:.3f}</code>；<code>StdEmb {ga['fixed_24b_stdemb']['mean_bpb']:.3f}</code> と事実上同等）。厳密 <code>SU(2)</code> 重みのままでもオンライン漸進更新により <code>{ga['fixed_24b_su2_tree']['rel_speed_median_x']:.2f}× → {ga['fixed_24b_su2_online']['rel_speed_median_x']:.2f}×</code>（<code>{ga['fixed_24b_su2_online']['pct_of_stdemb']:.1f}%</code>）へ無誤差高速化した。</p>
  <p><strong>② <code>UTF8-Macro + BCH-2</code> は編集耐性検索と高速生成を橋渡しする。</strong>最小長 <code>EOS</code> マスクにより <code>UTF8-Macro(16..28) + BCH-2</code> は実生成長 <code>Gen K̄</code> を <code>4.00 B → 16.00 B</code> へ拡大し、<code>UTF8-Heuristic</code> 比 <strong><code>{mac_spd_x:.2f}×</code></strong> の生成高速化（<code>{ga['utf8_heur_su2_tree']['rel_speed_median_x']:.2f}× → {ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code>、<code>StdEmb</code> 比 <code>{ga['utf8_macro_16_28_bch2']['pct_of_stdemb']:.1f}%</code>）・BPB <code>−0.309</code> 改善（<code>{ga['utf8_heur_su2_tree']['mean_bpb']:.3f} → {ga['utf8_macro_16_28_bch2']['mean_bpb']:.3f}</code>）・VRAM 半減（<code>624.5 → 278.1 MB</code>）を、挿入再同期 <code>{rs['utf8_macro_16_28']['resync_insert_pct']:.1f}%</code>・256 B ページ容量 <code>0.65×</code> と両立した。</p>
  {html_table(["方式 (等バイト ~4.9M B, 512B 厳密)", "学習 B", "学習 / 生成 K̄", "相対速度比 [IQR]", "対 StdEmb", "EN BPB", "JA BPB", "Py BPB", "平均 BPB", "ΔBPB"], t_gpu, "<strong>Table 3.</strong> NVIDIA L4 等バイト条件付き生成ベンチマーク（600 step BF16・5 回同期 512 B 生成、検索と生成は独立評価）。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4"/>
    <div class="caption"><strong>Figure 4.</strong> Byte-LM = <code>1.00×</code> とした 5 回反復・512 B 自由生成の相対速度比（破線は <code>Fixed-24B + StdEmb</code> の <code>95%</code> ライン）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5"/>
    <div class="caption"><strong>Figure 5.</strong> Figure 4 と同一並びでのホールドアウト 3 言語平均 BPB（低いほど良好）。</div>
  </div>

  <h2>5. 限界</h2>
  <p>本評価には以下の境界がある。①等バイト 600 step 学習は総学習バイト数を揃えているが総 FLOPs は一致せず、検索と生成も独立評価である（最小 BPB は <code>Byte-LM</code> の <code>{ga['byte_lm_k1']['mean_bpb']:.3f}</code>）。②<code>BCH-2</code> は <code>L = 24, θ = 0.425</code> で厳密 Magnus 収束半径外となるため、<code>O(θ³)</code> 厳密 <code>SU(2)</code> 近似ではなく Lean <code>P5-8</code> で検証された非可換モノイド特徴写像として位置づける必要がある。③48–60 B の短断片では 1 マクロパッチが全体の約 1/3 を占めるため <code>UTF8-Macro</code> の <code>head_ins</code> は <code>UTF8-Heuristic</code> より約 <code>6 pp</code> 低く、本領は 256 B 以上の実ページ長で発揮される。④永続容量比には検索時の一時展開バッファを含まない。⑤Lean <code>P5-5/P5-8</code> は整数環代数恒等式であり、<code>S²</code> 上の確率期待値は機械検証対象外である。</p>

  <h2>6. 関連研究</h2>
  <p>BPE [5]・SentencePiece [6] は静的語彙に依存して編集で境界が崩れ、ByT5/CANINE [7] は系列長が膨張する。階層パッチング（SpaceByte/MEGABYTE [8]、BLT・Fast BLT [9]）、算術等情報量窓 [10]、文字画像パッチ化（PIXEL [15]、PixelOmni [16]）は生成効率を高めるが、フォント描画や別個の神経エントロピーモデルを要し、10–12 B の超圧縮非可換 KV 鍵や編集再同期は対象外である。FastCDC [11]・改訂チャンク再利用 [14] は再同期を扱い、四元数 NLP [12]・GHRR [13]・FHRR [14] は構造化符号を扱う。本研究はフォント・語彙・補助モデル不要で、原文未満容量（<code>0.51–0.82×</code>）・<code>95–99%</code> 編集再同期・<code>100%</code> アナグラム識別・通常埋め込み比 <code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code> の GPU 生成速度を単一枠組みで実証した点に独自性がある。</p>

  <h2>7. 結論</h2>
  <p><code>S³</code> 3 成分＋符号ビット圧縮（<code>10–13 B/key</code>）、最小長 <code>EOS</code> マスク付 <code>UTF8-Macro</code>、および <code>O(1)</code> 深さ <code>BCH-2</code> 非可換簡約の組み合わせにより、トークナイザレス外部索引の容量ボトルネックと GPU 生成遅延を同時に突破した。{n_pg:,} 件の 256 B 実ページでは <code>UTF8-Macro + BCH-2</code> が原文比 <code>{pg['utf8_macro_16_28_bch2_12b']['persist_key_vs_raw_x']:.2f}–{pg['utf8_macro_12_24_bch2_12b']['persist_key_vs_raw_x']:.2f}×</code> の永続容量・<code>{pg['utf8_macro_16_28_bch2_12b']['mean_top1_pct']:.2f}–{pg['utf8_macro_12_24_bch2_12b']['mean_top1_pct']:.2f}%</code> の検索精度・<code>100.0%</code> の対／パッチ内順序識別と <code>{ga['utf8_macro_12_24_bch2']['rel_speed_median_x']:.2f}–{ga['utf8_macro_16_28_bch2']['rel_speed_median_x']:.2f}×</code> の動的生成速度を両立し、同一 22 ステップの固定 24 B 間隔では <code>BCH-2</code> が通常埋め込みの <strong><code>{ga['fixed_24b_bch2']['pct_of_stdemb']:.1f}%</code></strong> に迫る <strong><code>{ga['fixed_24b_bch2']['rel_speed_median_x']:.2f}×</code></strong> と同等 BPB（<code>{ga['fixed_24b_bch2']['mean_bpb']:.3f}</code>）を達成した。</p>

  <h2>参考文献</h2>
  {REFS_V07}
</body></html>"""


def build_en() -> str:
    return build_en_v07(load_all())


def build_ja() -> str:
    return build_ja_v07(load_all())


def render(html_str: str, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v07.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run(
            [
                BROWSER, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--print-to-pdf={pdf_path}", "--print-to-pdf-no-header", hp.as_uri(),
            ],
            check=True, capture_output=True,
        )
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(p.get_text() for p in doc).lower()
    banned = ["combu", "mitsuse", "taimatsu", "deltastream", "shinto", "astra", "fable", "carbon"]
    hits = {w: len(re.findall(rf"\b{w}\b", txt)) for w in banned}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB, {len(doc)}p) | AUDIT_HITS={sum(hits.values())} {hits}")
    assert sum(hits.values()) == 0, f"Hygiene violation: {hits}"


def main() -> None:
    d = load_all()
    render(build_en_v07(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_7_en.pdf")
    render(build_ja_v07(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_7_ja.pdf")


if __name__ == "__main__":
    main()
