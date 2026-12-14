"""
Self-Contained, Portable Preprint v0.5 Builder (EN & JA):
  Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval,
  and Real GPU Conditional Local Decoding

Preserves consistent centered academic PDF typography (centered title/header block).
Addresses ALL v0.4 review items (A, B, C, D, Section 4 Lean scope, Section 5 theta*(L) &
multi-angle bank, Section 6 related work: Quaternion NLP, GHRR, Fast BLT).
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
FIG_V04 = FIGS_DIR / "fig5_v04_quat_geometry_and_retrieval.png"
FIG_V05 = FIGS_DIR / "fig6_v05_pareto_and_gpu_stage_c.png"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def html_table(hdr: list[str], rows: list[list[str]], cap: str = "") -> str:
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


# Consistent centered academic paper CSS (never break centered title/header formatting!)
CSS = """
  @page { size: A4; margin: 13mm 14mm 14mm 14mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.75pt; line-height: 1.43; color: #1A1A1A; margin: 0; }
  .header-block { text-align: center; border-bottom: 1.5px solid #1A1A1A; padding-bottom: 9px; margin-bottom: 10px; }
  .paper-title { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 13.8pt; font-weight: 700; line-height: 1.26; margin: 0 0 5px 0; color: #1A1A1A; text-align: center; }
  .subtitle { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; color: #4A7FD4; font-weight: 500; margin-bottom: 3px; text-align: center; }
  .author { font-family: Georgia, 'Times New Roman', serif; font-size: 9.2pt; font-weight: 600; color: #1A1A1A; margin-bottom: 2px; text-align: center; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #636363; text-align: center; }
  .abstract-box { background: #F7F9FC; border-left: 2.5px solid #4A7FD4; padding: 8px 11px; margin: 0 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.1pt; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px; color: #4A7FD4; margin-bottom: 3px; text-align: center; }
  .abstract-box p { margin: 0; font-size: 8.4pt; line-height: 1.41; }
  h2 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.0pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 2px; margin: 11px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.9pt; font-weight: 600; color: #2D2D2D; margin: 8px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 5.5px 0; text-align: justify; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F4F4F4; padding: 0.5px 3px; }
  .figure-block { margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }
  .figure-block img { width: 100%; border: 1px solid #DCDCDC; display: block; }
  .caption { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.6pt; color: #4A4A4A; text-align: left; margin-top: 3.5px; line-height: 1.34; }
  .tbl-cap { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #333; margin: 6px 0 3px 0; page-break-after: avoid; }
  table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.2pt; margin-bottom: 7px; page-break-inside: avoid; }
  th { background: #F5F5F5; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #999; padding: 3px 4.5px; text-align: left; font-weight: 600; color: #1A1A1A; }
  td { border-bottom: 1px solid #E6E6E6; padding: 2.8px 4.5px; color: #1A1A1A; }
  tr:last-child td { border-bottom: 1.2px solid #1A1A1A; }
  .note-box { background: #FAF7F2; border-left: 2.5px solid #E58343; padding: 7px 10px; margin: 7px 0; font-size: 8.2pt; line-height: 1.39; }
"""

REFS_V05 = """<ol style="font-size:6.9pt; line-height:1.28; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:14px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.8)</em>, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.</li>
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
        "v04": json.loads((RESULTS_DIR / "results_v04_geometry_and_retrieval.json").read_text(encoding="utf-8")),
        "v05_cpu": json.loads((RESULTS_DIR / "results_v05_retrieval_and_int4.json").read_text(encoding="utf-8")),
        "v05_gpu": json.loads((RESULTS_DIR / "results_v05_gpu_stage_c.json").read_text(encoding="utf-8")),
        "lean_lines": len(LEAN_PATH.read_text(encoding="utf-8").splitlines()),
    }


def make_lean_rows(lang: str) -> list[list[str]]:
    if lang == "en":
        return [
            ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "Brahmagupta-Fibonacci ring closure: unit norm = 1 for arbitrary length K &amp; common-byte cancellation"],
            ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "Bitmask guard (b &amp;&amp;&amp; 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits"],
            ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "Exact lossless flatten bijection &amp; session hard-flush preventing cross-session revocation leakage"],
            ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "Division-free bound M_ent * B &lt;= H_tot linking entropy reduction to compression gain"],
            ["<strong>P5-5</strong>", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "Integer-coordinate quaternion ring identities (left/right isometry, 1B-sub inner product, swap commutator, pure-imag AABB=BBAA); algebraic form extends to R (S² expectations proved analytically, not in Lean)"],
            ["<strong>P5-6</strong>", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "UInt32 affine state-transition associativity, identity, and invertibility given modular inverse aInv*a=1 (does not imply collision-free fixed-width hashing)"],
        ]
    return [
        ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "Brahmagupta-Fibonacci 環閉性：任意長 K で単位ノルム = 1・共通バイト位相相殺"],
        ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "ビットマスク保護 (b &amp;&amp;&amp; 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ"],
        ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "無損失フラット化全単射・セッション境界ハードフラッシュによる撤回汚染遮断"],
        ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "除算不要上界 M_ent * B &lt;= H_tot による情報量削減と圧縮率の直結"],
        ["<strong>P5-5</strong>", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "整数成分四元数の代数恒等式（左右等長性・1B 置換内積・交換子・純虚 AABB=BBAA）；実数体への代数拡張は妥当だが S² 確率期待値は解析＋実測（Lean 対象外）"],
        ["<strong>P5-6</strong>", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "UInt32 アフィン状態遷移の結合律・単位元・モジュラー逆元 aInv*a=1 下の可逆性（固定幅指紋の無衝突性は含意しない）"],
    ]


def make_angle_rows(v05_cpu: dict) -> list[list[str]]:
    ang = v05_cpu["angle_calibration_theta_star"]
    rows = []
    for L, opt_k in [(5, "0.6133"), (16, "0.4233"), (48, "0.2850")]:
        d = ang[f"L={L}"]
        ro = d["sweep"][opt_k]
        r50 = d["sweep"]["0.5000"]
        rb = d["multi_angle_bank"]
        rows.append([
            f"L = {L}",
            f"{d['analytic_theta_star_rad']:.4f} rad",
            f"<strong>{ro['margin']:+.5f}</strong> ({ro['tpr_at_1pct_fpr']:.1f}%)",
            f"{r50['margin']:+.5f} ({r50['tpr_at_1pct_fpr']:.1f}%)",
            f"{rb['margin']:+.5f} ({rb['tpr_at_1pct_fpr']:.1f}%)",
        ])
    return rows


def make_stage_b_v05_rows(v05_cpu: dict) -> list[list[str]]:
    sb = v05_cpu["stage_b_2000_candidate_retrieval_and_int4"]
    order = [
        ("fixed_5b", "Fixed-5B"),
        ("fixed_8b", "Fixed-8B"),
        ("fixed_12b", "Fixed-12B"),
        ("fixed_16b", "Fixed-16B"),
        ("fixed_24b", "Fixed-24B"),
        ("cdc", "CDC (rolling hash)"),
        ("utf8_heuristic", "<strong>UTF8-Heuristic</strong>"),
        ("learned_causal_ecpbc", "Learned-Causal-ECPBC"),
    ]
    rows = []
    for key, lbl in order:
        r = sb[key]
        k = r["keys"]["small_0425_packed_int4"]
        rows.append([
            lbl,
            f"{r['mean_patch_bytes']:.2f} B",
            f"{r['resync_insert_pct']:.1f}% / {r['resync_eqlen_pct']:.1f}%",
            f"{r['storage_int4_16B_key_only_vs_raw_x']:.2f}× ({r['storage_total_incl_raw_and_ids_vs_raw_x']:.2f}×)",
            f"{k['head_ins_pct']:.2f}%",
            f"{k['mid_ins_pct']:.2f}%",
            f"{k['mid_sub_pct']:.2f}%",
            f"{k['mid_swap_pct']:.2f}%",
            f"<strong>{k['mean_top1_pct']:.2f}%</strong>" if key == "utf8_heuristic" else f"{k['mean_top1_pct']:.2f}%",
        ])
    return rows


def make_stage_c_gpu_rows(v05_gpu: dict) -> list[list[str]]:
    arms = v05_gpu["arms"]
    order = [
        ("byte_lm_k1", "Byte-Level LM (K=1)"),
        ("fixed_5b_su2_cond", "Fixed-5B + SU(2) + Cond-GRU"),
        ("fixed_12b_su2_cond", "Fixed-12B + SU(2) + Cond-GRU"),
        ("fixed_24b_su2_cond", "<strong>Fixed-24B + SU(2) + Cond-GRU</strong>"),
        ("learned_causal_ecpbc_su2_cond", "Learned-Causal-ECPBC + SU(2) + Cond-GRU"),
    ]
    base_bps = arms["byte_lm_k1"]["free_gen_bytes_per_sec"]
    rows = []
    for k, lbl in order:
        r = arms[k]
        spd = r["free_gen_bytes_per_sec"] / base_bps
        rows.append([
            lbl,
            f"{r['params_M']:.2f}M",
            f"{r['mean_patch_bytes']:.2f} B",
            f"{r['bpb']['en']:.3f}",
            f"{r['bpb']['ja']:.3f}",
            f"{r['bpb']['py']:.3f}",
            f"{r['mean_bpb']:.3f}",
            f"<strong>{r['free_gen_bytes_per_sec']:.1f} B/s</strong> ({spd:.2f}×)" if k == "fixed_24b_su2_cond" else f"{r['free_gen_bytes_per_sec']:.1f} B/s ({spd:.2f}×)",
            f"{r['peak_vram_mb']:.1f} MB",
        ])
    return rows


def build_en_v05(d: dict) -> str:
    f6 = b64(FIG_V05)
    v05_cpu = d["v05_cpu"]
    v05_gpu = d["v05_gpu"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("en")
    t_ang = make_angle_rows(v05_cpu)
    t_b = make_stage_b_v05_rows(v05_cpu)
    t_c = make_stage_c_gpu_rows(v05_gpu)
    cis = v05_cpu["paired_bootstrap_95ci"]
    rper = v05_gpu["same_index_rper_1b_prefix_ins"]
    cond_gpu = v05_gpu["conditional_feedback_unit_test_max_diff"]
    sb = v05_cpu["stage_b_2000_candidate_retrieval_and_int4"]

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC (v0.5)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding</h1>
    <div class="author">Altena-Works Research</div>
    <div class="subtitle">Preprint v0.5 · Optimal Angle θ*(L), 2,000-Candidate Packed INT4 Pareto, Boundary Attribution &amp; NVIDIA L4 Free-Generation</div>
    <div class="meta">Preprint v0.5 (Archive Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (P5-1..P5-6, {lean_n} lines, 0 sorry, Zero Mathlib)</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>When persistent external KV memory operates directly on raw UTF-8 byte streams, local edits shift fixed-width boundaries and threaten downstream retrieval. In <strong>v0.5</strong>, we resolve every major methodological gap identified in v0.4 and directly test the central architectural hypothesis: <em>if calibrated small-angle SU(2) unit-quaternion keys survive boundary shifts, how far can we widen the global backbone interval K?</em> First, we derive and verify the length-optimal rotation angle <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code> (<code>0.613 / 0.423 / 0.285 rad</code> for <code>L=5/16/48</code>): calibrating <code>θ=0.425 rad</code> improves 2,000-candidate real multilingual retrieval over v0.4's <code>0.500 rad</code> by <strong>+1.92 to +5.33 pp</strong> overall (<strong>+5.00 to +10.34 pp</strong> on <code>head_ins</code>). Second, we strictly separate <strong>UTF8-Heuristic</strong> (v0.4's delimiter+hash rule, renamed) from genuine <strong>Learned-Causal-ECPBC</strong> (causal byte-trigram self-information trained on disjoint documents), <strong>CDC</strong>, and <strong>Fixed-5/8/12/16/24B</strong> on a document-disjoint, <strong>40-document-balanced 2,000-passage EN/JA/Python index</strong> with hard near-duplicate distractors, UTF-8-valid edits, pure distinct-byte swaps, and <strong>true patch-level bit-packed <code>[N<sub>patches</sub>, 16] uint8</code> nibble INT4 keys (exact 16 B/key)</strong>. Crucially, <code>Fixed-5B</code> (<strong>96.17%</strong>, <code>0.0%</code> insertion resync) and <code>UTF8-Heuristic</code> (<strong>96.00%</strong>, 256B-window insertion resync <code>99.20%</code>; 40-doc cluster 95% CI <code>−0.17 pp [−1.06, +0.70]</code>—statistically tied overall, with <code>UTF8-Heuristic</code> leading <code>head_ins</code> <code>96.00% vs. 93.33%</code> at <code>2.49× vs. 3.32×</code> key storage) both outperform <code>Learned-Causal-ECPBC</code> (<strong>92.00%</strong>, <code>87.82%</code> insertion resync; <code>−4.17 pp [−5.99, −2.67]</code>)—proving that v0.4's <code>99.57%</code> belonged to UTF-8-guarded heuristic chunking, not causal entropy accumulation. Third, widening <code>Fixed-K</code> from 5B to 24B cuts packed-INT4 key storage from <strong>3.32× to 0.70×</strong> raw text (total incl. raw+IDs <code>5.15× → 1.88×</code>) while trading off 2k-index Top-1 (<code>96.17% → 80.33%</code>). Fourth, on an <strong>NVIDIA L4 GPU</strong> (BF16, ~6.3–6.6M params), we train and benchmark a <strong>true conditional byte-feedback GRU local decoder</strong> (unit-tested: <code>max_logit_diff = {cond_gpu:.4f}</code>): widening <code>K</code> from 1B to 24B raises real end-to-end free-generation speed <strong>3.10×</strong> (<code>256.1 → 794.1 B/s</code>) and improves patch-LM BPB (<code>4.394 → 3.991</code>), while honestly trailing Byte-LM BPB (<code>3.684</code>) and remaining below the 5,000 B/s fused-kernel target in eager PyTorch.</p>
  </div>

  <h2>1. Related Work &amp; v0.5 Central Hypothesis</h2>
  <p>Prior work spans subword tokenizers (BPE [5], SentencePiece [6]), byte-level LMs (ByT5/CANINE [7]), dynamic patching (SpaceByte/MEGABYTE [8], BLT and Fast BLT [9]), arithmetic iso-information windows [10], content-defined chunking (FastCDC [11]), quaternion neural representations for NLP [12], generalized holographic reduced representations (GHRR [13]), quantized phase binding and edit-aware chunk reuse [14], and pixel/RGB byte packing (PIXEL [15], PixelOmni [16]). Our v0.5 central hypothesis asks: <em>given that calibrated small-angle SU(2) keys preserve similarity even across shifted boundaries, what is the exact Pareto trade-off between global interval K (5B..24B), packed-INT4 memory ratio, 2,000-candidate multilingual retrieval, and real GPU free-generation speed/BPB?</em></p>

  <h2>2. Exact SU(2) Geometry, Optimal Angle θ*(L) &amp; Lean 4.36.0 Scope</h2>
  <p>Mapping each byte <code>b</code> to <code>q(b) = cos θ + sin θ · u<sub>b</sub> ∈ SU(2)</code> yields exact 1-byte substitution expectation <code>cos²θ</code> and adjacent-swap expectation <code>1 − (4/3)sin⁴θ</code> (verified to 4 decimals in v0.4). Under an idealized independent-axis negative model where unrelated length-<code>L</code> spans have expected inner product <code>cos<sup>2L</sup>θ</code>, maximizing the separation margin <code>x − x<sup>L</sup></code> (<code>x = cos²θ</code>) yields the closed-form optimal angle <strong><code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code></strong> (<code>0.613 / 0.423 / 0.285 rad</code> for <code>L=5/16/48</code>; Table 1). Because changing <code>θ</code> per length would break prefix invariance under insertion, we also evaluate a <strong>Fixed Multi-Angle Bank</strong> (8 channels spanning <code>[0.285..0.613]</code>). In Table 2, we strictly bound what our standalone Lean 4.36.0 proofs cover: <strong>P5-5</strong> proves ring-level algebraic identities over integer-coordinate quaternions (which extend algebraically to <code>ℝ</code>, whereas isotropic <code>S²</code> expectations are proved analytically and verified empirically, not mechanized in Lean); <strong>P5-6</strong> proves <code>UInt32</code> affine state-transition invertibility given a modular inverse <code>aInv·a=1</code> (without implying collision-free fixed-width hashing).</p>
  {html_table(["Span Length L", "Analytic θ*(L)", "Margin at θ*(L) (TPR@1%FPR)", "Margin at θ=0.500 (v0.4)", "Fixed Multi-Angle Bank"], t_ang, "<strong>Table 1 (Angle Calibration).</strong> Verification of θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>) on 2,500 pairs × 8ch. At L=48, θ*(48)=0.285 rad increases margin by +0.130 over 0.500 rad.")}
  {html_table(["#", "Lean 4.36.0 Theorem (Phase_CP_ECPBC_Proofs.lean)", f"Verified Scope ({lean_n} lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 2.</strong> Standalone Lean 4.36.0 theorems with exact mathematical scope boundaries.")}

  <h2>3. Empirical Results: 2,000-Candidate Packed-INT4 Retrieval &amp; NVIDIA L4 Stage C</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f6}" alt="Figure 1: v0.5 Angle Calibration, 2k-Index Packed INT4 Pareto &amp; L4 GPU Stage C"/>
    <div class="caption"><strong>Figure 1.</strong> (01) Analytic <code>θ*(L)</code> margin gains and <code>θ=0.425</code> vs. <code>0.500 rad</code> packed-INT4 <code>head_ins</code> lift (<code>+5.0</code> to <code>+10.3 pp</code>); (02) Exact Pareto frontier of true bit-packed <code>16 B/key</code> INT4 storage ratio vs. 2,000-candidate real EN/JA/Python Top-1; (03) Real NVIDIA L4 GPU end-to-end free-generation throughput (<code>256.1 → 794.1 B/s</code>, <code>3.10×</code>) and held-out 3-domain BPB across intervals <code>K=1..24B</code>.</div>
  </div>

  <h3>3.1 Disjoint 2,000-Candidate Multilingual Retrieval &amp; True Bit-Packed INT4 (16 B/key)</h3>
  <p>We strictly split source documents into disjoint calibration (4 EN, 4 JA, 39 Py files) and evaluation corpora (6 EN, 6 JA, 29 Py files), extracting <strong>2,000 UTF-8-clean passages</strong> via balanced per-document quotas covering <strong>40 distinct evaluation documents</strong> (stride 28B within each document to include hard overlapping near-duplicate distractors; 96,351 raw bytes) and evaluating 1,200 paired UTF-8-valid queries across <strong>all 4 edit types</strong> (<code>head_ins</code>, <code>mid_ins</code>, <code>mid_sub</code>, pure distinct-byte <code>mid_swap</code>; Table 3; micro-averaged boundary resync measured on 300 disjoint 256B continuous windows so all Fixed-K arms verify exact <code>0.0%</code> insertion resync). Every individual patch key across all 2,000 passages is bit-packed directly into a physical <code>[N<sub>patches</sub>, 16] uint8</code> nibble buffer (<code>N<sub>patches</sub> ∈ [4230, 20000]</code>, verified <code>nbytes == 16 × N<sub>patches</sub></code> + 4B passage ID + single 4B global scale), unpacked on query, and aggregated per passage—guaranteeing 100% physical identity between Table 3's storage ratios and retrieval accuracy. Three key findings emerge: (1) <strong>Boundary attribution corrected</strong>: <code>Fixed-5B</code> (<strong>96.17%</strong>, <code>0.00 pp</code> INT4 loss) and <code>UTF8-Heuristic</code> (<strong>96.00%</strong>, <code>99.20%</code> insertion resync, <code>−0.08 pp</code> INT4 loss, leading <code>head_ins</code> at <code>96.00% vs. 93.33%</code> with <code>25%</code> fewer keys) are statistically tied overall (<code>−0.17 pp [−1.06, +0.70]</code>), whereas genuine <code>Learned-Causal-ECPBC</code> trails at <strong>92.00%</strong> (<code>87.82%</code> insertion resync; 40-doc cluster 95% CI <code>−4.17 pp [−5.99, −2.67]</code> vs. Fixed-5B) because reset-on-cut entropy accumulation amplifies local drift; (2) <strong>Calibrated <code>θ=0.425</code> beats <code>0.500 rad</code> everywhere</strong>: on Fixed-5B <code>96.17% vs. 94.25%</code> (<code>head_ins +7.00 pp</code>), on Fixed-24B <code>80.33% vs. 77.92%</code> (<code>head_ins +5.00 pp</code>), and on Causal-ECPBC <code>92.00% vs. 86.67%</code> (<code>head_ins +10.34 pp</code>); (3) <strong>Storage vs. retrieval Pareto</strong>: widening Fixed-K from 5B to 24B cuts INT4 key storage from <code>3.32×</code> down to <strong><code>0.70×</code> raw text</strong> (total incl. raw+IDs <code>5.15× → 1.88×</code>), at a <code>−15.83 pp [−19.08, −13.15]</code> retrieval trade-off.</p>
  {html_table(["Boundary Arm (2,000-Idx, Packed 16B INT4, θ=0.425)", "Mean K̄", "Resync (Ins / EqLen)", "INT4 Key (Total) / Raw", "head_ins", "mid_ins", "mid_sub", "mid_swap", "Mean Top-1"], t_b, "<strong>Table 3 (Stage B v0.5).</strong> Strictly separated boundary arms on 2,000 balanced EN/JA/Py passages across 40 disjoint evaluation documents using physical patch-level [N_patches, 16] uint8 INT4 keys. Document-cluster paired 95% CI (5,000 resamples, n_clusters=40) vs Fixed-5B: UTF8-Heur −0.17pp [−1.06, +0.70] (statistically tied), Causal-ECPBC −4.17pp [−5.99, −2.67], Fixed-16B −11.42pp [−13.71, −9.15], Fixed-24B −15.83pp [−19.08, −13.15].")}

  <h3>3.2 Real NVIDIA L4 GPU Stage C: True Conditional Local Decoder, Free-Gen &amp; Same-Index RPER</h3>
  <p>Replacing v0.4's mock CPU loop (whose analytical model was <code>t<sub>byte</sub> = (1000+12)/K̄ + 3.66 + 3 µs/B</code>), we implement a <strong>true conditional autoregressive GRU local decoder</strong> feeding each emitted byte <code>b<sub>t−1</sub></code> back into the next state (automated unit test PASS: changing <code>'a' → 'z'</code> shifts next-byte logits by <code>max_diff = {cond_gpu:.4f}</code> on L4 GPU) and train 5 matched ~6.3–6.6M-param models for 600 BF16 steps on the disjoint multilingual corpus (Table 4). Widening <code>K</code> monotonically improves real GPU free-generation speed (<code>256.1 → 507.7 → 699.6 → 794.1 B/s</code>, <strong>3.10×</strong>) and lowers patch-LM BPB (<code>4.394 → 4.090 → 3.991</code>), though Byte-LM still leads in 600-step BPB (<code>3.684</code>) and eager PyTorch <code>B=1</code> throughput remains far below the 5,000 B/s fused-kernel target. On a <strong>same-index 128-span RPER KV-memory test</strong> under 1B prefix insertion, <code>Learned-Causal-ECPBC + SU(2) INT4</code> and <code>Fixed-24B + SU(2) INT4</code> both achieve <code>100.0%</code> Top-1 (normalized key cosine <code>0.9969</code> vs. <code>0.8097</code>), vs. <code>Fixed-5B + SU(2) INT4</code> at <code>98.44%</code> (<code>0.9832</code>)—explicitly distinct from the harder 2,000-passage index in Table 3.</p>
  {html_table(["Model Arm (NVIDIA L4 BF16, 600 Steps)", "Params", "Mean K̄", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "Mean BPB ↓", "Real L4 Free-Gen", "Peak VRAM"], t_c, "<strong>Table 4 (Stage C GPU).</strong> Real end-to-end NVIDIA L4 GPU training, held-out 3-domain BPB, greedy free-generation throughput (256B for Byte-LM; ≥512B for patch arms), and peak VRAM.")}

  <h2>4. Explicit Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.5 Limitations:</strong> (1) Eager PyTorch <code>B=1</code> GPU free generation peaks at <code>794.1 B/s</code> (3.10× Byte-LM), well below <code>5,000 B/s</code>; CUDA Graphs or fused local-GRU kernels are required to close the launch-overhead gap. (2) At 6.3–6.6M scale / 600 steps, patch-LMs still trail Byte-LM in raw BPB (<code>3.991</code> vs. <code>3.684</code>), and small-scale BPE still leads (v0.3 Gate E1). (3) Genuine <code>Learned-Causal-ECPBC</code> underperforms <code>UTF8-Heuristic</code> and <code>Fixed-5B</code> on 40-document 2,000-passage retrieval (<code>92.00%</code> vs. <code>96.00% / 96.17%</code>) due to causal entropy drift. (4) Lean <code>P5-5</code> verifies ring-level algebraic identities over integer coordinates, not probabilistic <code>S²</code> expectations.
  </div>
  <p><strong>Conclusion:</strong> Calibrating small-angle SU(2) keys via <code>θ*(L)</code>, packing every patch key into physical <code>[N<sub>patches</sub>, 16] uint8</code> INT4 nibbles, and strictly separating heuristic vs. learned boundaries reveals a clean engineering Pareto frontier: <code>UTF8-Heuristic + Small-θ INT4</code> achieves <code>96.00%</code> Top-1 (<code>96.00%</code> <code>head_ins</code>, <code>99.20%</code> insertion resync) across 40 disjoint multilingual documents, while widening to <code>Fixed-24B</code> cuts key storage to <code>0.70×</code> raw text and delivers <code>3.10×</code> real NVIDIA L4 GPU free-generation speedup (<code>794.1 B/s</code>)—giving honest, reproducible bounds for tokenizer-free persistent-memory architectures.</p>

  <h2>References</h2>
  {REFS_V05}
</body></html>"""


def build_ja_v05(d: dict) -> str:
    f6 = b64(FIG_V05)
    v05_cpu = d["v05_cpu"]
    v05_gpu = d["v05_gpu"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("ja")
    t_ang = make_angle_rows(v05_cpu)
    t_b = make_stage_b_v05_rows(v05_cpu)
    t_c = make_stage_c_gpu_rows(v05_gpu)
    cond_gpu = v05_gpu["conditional_feedback_unit_test_max_diff"]

    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC (v0.5)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding</h1>
    <div class="author">Altena-Works Research</div>
    <div class="subtitle">プレプリント v0.5：最適角 θ*(L)・2,000 候補実 bit-pack INT4 パレート・境界帰属の厳密分離・NVIDIA L4 実自由生成</div>
    <div class="meta">Preprint v0.5 (Archive Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-6, {lean_n} 行, 0 sorry, Mathlib 非依存）</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>永続外部 KV 記憶を UTF-8 生バイト列上で直接運用すると、局所編集による固定境界ズレが下流検索を脅かす。本稿 <strong>v0.5</strong> は v0.4 査読の全指摘（A〜D・§4〜§6）を解消し、中心仮説<em>「校正済み微小角 SU(2) 鍵が境界ズレに耐えるなら、大域間隔 K をどこまで広げられるか」</em>を CPU＋NVIDIA L4 GPU で検証した。①長さ最適角 <code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code>（<code>L=5/16/48</code> で <code>0.613/0.423/0.285 rad</code>）を実証し、<code>θ=0.425 rad</code> が v0.4 の <code>0.500 rad</code> を 2,000 候補実検索で <strong>+1.92〜+5.33 pp</strong>（<code>head_ins</code> <strong>+5.00〜+10.34 pp</strong>）上回ることを示した。②文書完全分離・<strong>40 評価文書均等カバーの 2,000 候補 EN/JA/Python 索引</strong>（類似誤候補・UTF-8 妥当編集・純粋隣接入替・<strong>パッチ単位実 bit-pack <code>[N<sub>patches</sub>, 16] uint8</code> 16 B/key INT4</strong>）で、v0.4 のヒューリスティック境界を <strong><code>UTF8-Heuristic</code></strong> と明示改名し、真の因果自己情報量 <strong><code>Learned-Causal-ECPBC</code></strong>・<code>CDC</code>・<code>Fixed-5..24B</code> と分離比較した。結果、<code>Fixed-5B</code>（<strong>96.17%</strong>、挿入再同期 <code>0.0%</code>）と <code>UTF8-Heuristic</code>（<strong>96.00%</strong>、256B 窓挿入再同期 <code>99.20%</code>、40 文書クラスタ 95% CI <code>−0.17 pp [−1.06, +0.70]</code> で全体は統計的同等、<code>head_ins</code> は <code>96.00% 対 93.33%</code> で優位かつ鍵容量 25% 減）がいずれも <code>Learned-Causal-ECPBC</code>（<strong>92.00%</strong>、挿入再同期 <code>87.82%</code>）を上回り、v0.4 の高検索率は学習型分割ではなく UTF-8 保護ヒューリスティック境界の寄与であることを誠実に訂正した。③<code>Fixed-K</code> を 5B→24B へ広げると packed-INT4 鍵容量は原文比 <strong>3.32× → 0.70×</strong>（原文＋ID 込み <code>5.15× → 1.88×</code>）へ圧縮される一方、2k 検索 Top-1 は <code>96.17% → 80.33%</code> へ低下する。④<strong>NVIDIA L4 GPU</strong>（BF16、約 6.3–6.6M）上で直前バイトを次状態へ帰還する<strong>真の条件付き GRU 局所復号器</strong>（単体テスト <code>max_diff={cond_gpu:.4f}</code>）を学習・実測し、<code>K=1→24B</code> で実自由生成速度が <strong>3.10 倍</strong>（<code>256.1 → 794.1 B/s</code>）・パッチ LM BPB が <code>4.394 → 3.991</code> へ改善する一方、600 step の生 BPB では Byte-LM（<code>3.684</code>）が優位であり、eager PyTorch では 5,000 B/s に未達であることを明示報告する。</p>
  </div>

  <h2>1. 関連研究と v0.5 の中心仮説</h2>
  <p>関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・SpaceByte/MEGABYTE [8]・BLT および Fast BLT [9]・Equal-Info Windows [10]・FastCDC [11]・四元数 NLP [12]・GHRR [13]・FHRR 量子化位相および編集再利用 [14]・PIXEL/InfLLM [15]・PixelOmni [16] を整理する。v0.5 の中心仮説は、<em>「微小角 SU(2) 鍵が境界ズレ下でも検索性能を保つなら、大域間隔 K（5B〜24B）を広げたときの packed-INT4 容量・2,000 候補検索精度・NVIDIA L4 実自由生成速度／BPB の厳密なパレート境界はどこにあるか」</em>である。</p>

  <h2>2. 最適角 θ*(L) の閉形式導出と Lean 4.36.0 証明範囲の厳密化</h2>
  <p>独立軸理想モデルで長さ <code>L</code> の負例期待内積を <code>cos<sup>2L</sup>θ</code> と置くと、1B 置換との平均差 <code>x − x<sup>L</sup></code>（<code>x=cos²θ</code>）を最大化する角度は <strong><code>θ*(L) = arccos(L<sup>−1/[2(L−1)]</sup>)</code></strong> となる（<code>L=5/16/48</code> で <code>0.613/0.423/0.285 rad</code>、Table 1）。長さごとに角度を変えると挿入前後の共通部符号が壊れるため、固定 8 チャネルを複数角に配分した<strong>固定多角チャネルバンク</strong>（<code>[0.285..0.613]</code>）も対照評価した。Table 2 では Lean 4.36.0 の証明範囲を厳密化する：<strong>P5-5</strong> は整数成分四元数上の代数恒等式を機械検証しており（実数体への代数拡張は妥当だが <code>S²</code> 上の確率的期待値は解析＋実測）、<strong>P5-6</strong> はモジュラー逆元 <code>aInv·a=1</code> 仮定下の状態変換可逆性のみを示す（固定幅指紋の無衝突性は主張しない）。</p>
  {html_table(["スパン長 L", "解析最適角 θ*(L)", "θ*(L) マージン (TPR@1%FPR)", "θ=0.500 マージン (v0.4)", "固定多角バンク"], t_ang, "<strong>Table 1（角度校正）.</strong> θ*(L) の 2,500 対 × 8ch 検証。L=48 では θ*(48)=0.285 rad が 0.500 rad 比 +0.130 マージン増。")}
  {html_table(["#", "Lean 4.36.0 定理 (Phase_CP_ECPBC_Proofs.lean)", f"検証済み範囲（{lean_n} 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 2.</strong> Lean 4.36.0 6 定理群と数学的保証範囲の厳密な境界。")}

  <h2>3. 実測結果：2,000 候補実 INT4 検索 ＆ NVIDIA L4 Stage C</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f6}" alt="Figure 1: v0.5 角度校正・2k 候補実 INT4 パレート・L4 GPU 自由生成"/>
    <div class="caption"><strong>Figure 1.</strong> (01) 解析最適角 <code>θ*(L)</code> マージンと <code>θ=0.425</code> 対 <code>0.500 rad</code> の実 INT4 <code>head_ins</code> 改善（<code>+5.0〜+10.3 pp</code>）；(02) 実 bit-pack <code>16 B/key</code> INT4 容量比対 2,000 候補 EN/JA/Python Top-1 のパレート境界；(03) NVIDIA L4 GPU での実自由生成速度（<code>256.1 → 794.1 B/s</code>、<code>3.10×</code>）と 3 言語 BPB。</div>
  </div>

  <h3>3.1 文書分離 2,000 候補多言語検索 ＆ 実 bit-pack INT4（16 B/key）</h3>
  <p>校正文書（EN 4・JA 4・Py 39）と評価文書（EN 6・JA 6・Py 29）をファイル単位で完全分離し、<strong>40 評価文書を均等クォータでカバーする 2,000 件の UTF-8 妥当断片</strong>（原文 96,351 B）上で 1,200 試行（UTF-8 妥当編集・純粋隣接入替・<strong>全 4 種編集 <code>head_ins / mid_ins / mid_sub / mid_swap</code></strong>；マイクロ平均境界再同期は 256B 連続窓 300 本で計測し全 Fixed-K の厳密 <code>0.0%</code> 挿入再同期を確認）を実測した（Table 3）。全 2,000 断片の個別パッチ鍵をそのまま物理 <code>[N<sub>patches</sub>, 16] uint8</code> ニブル配列（<code>N<sub>patches</sub> ∈ [4230, 20000]</code>、<code>nbytes == 16 × N<sub>patches</sub></code>＋4B ID＋4B 共通スケール）へ bit-pack し、同一物理バッファから復元・集約して検索精度を計測した（容量比と検索劣化の物理一致を保証）。①<strong>境界帰属の訂正</strong>：<code>Fixed-5B</code>（<strong>96.17%</strong>、INT4 劣化 <code>0.00 pp</code>）と <code>UTF8-Heuristic</code>（<strong>96.00%</strong>、挿入再同期 <code>99.20%</code>、INT4 劣化 <code>−0.08 pp</code>、<code>head_ins 96.00% 対 93.33%</code>）は全体で統計的同等（<code>−0.17 pp [−1.06, +0.70]</code>）である一方、真の因果 <code>Learned-Causal-ECPBC</code> は <strong>92.00%</strong>（挿入再同期 <code>87.82%</code>、40 文書クラスタ 95% CI <code>−4.17 pp [−5.99, −2.67]</code>）へ低下した。②<strong><code>θ=0.425</code> が全条件で <code>0.500 rad</code> を凌駕</strong>：Fixed-5B で <code>96.17% 対 94.25%</code>（<code>head_ins +7.00 pp</code>）、Fixed-24B で <code>80.33% 対 77.92%</code>（<code>head_ins +5.00 pp</code>）、Causal-ECPBC で <code>92.00% 対 86.67%</code>（<code>head_ins +10.34 pp</code>）。③<strong>容量対検索パレート</strong>：Fixed-5B→24B で鍵容量は原文比 <strong><code>3.32× → 0.70×</code></strong>（原文＋ID 込み <code>5.15× → 1.88×</code>）へ圧縮され、検索精度は <code>−15.83 pp [−19.08, −13.15]</code> のトレードオフとなる。</p>
  {html_table(["境界方式 (2,000 候補, 実 INT4 16B, θ=0.425)", "平均 K̄", "再同期 (挿入 / 等長)", "INT4 鍵 (総容量) / 原文", "head_ins", "mid_ins", "mid_sub", "mid_swap", "平均 Top-1"], t_b, "<strong>Table 3（Stage B v0.5）.</strong> 40 評価文書均等カバー 2,000 候補での 8 境界方式比較（物理パッチ単位 [N_patches, 16] uint8 INT4）。文書クラスタ対 95% CI（5,000 回抽出・n_clusters=40、Fixed-5B 比）：UTF8-Heur −0.17pp [−1.06, +0.70]（全体は統計的同等）、Causal-ECPBC −4.17pp [−5.99, −2.67]、Fixed-16B −11.42pp [−13.71, −9.15]、Fixed-24B −15.83pp [−19.08, −13.15]。")}

  <h3>3.2 NVIDIA L4 GPU Stage C：真の条件付き局所復号・実自由生成・同一索引 RPER</h3>
  <p>v0.4 の CPU 模擬式（<code>t<sub>byte</sub>=(1000+12)/K̄+3.66+3 µs/B</code>）を置き換え、直前生成バイト <code>b<sub>t−1</sub></code> を次状態へ帰還する<strong>真の条件付き GRU 局所復号器</strong>（単体テスト PASS：<code>'a'→'z'</code> で次分布最大差 <code>{cond_gpu:.4f}</code>）を実装し、NVIDIA L4 GPU（BF16、600 step）で 5 構成（6.3–6.6M）を学習・実測した（Table 4）。<code>K=1→24B</code> で実自由生成速度は <strong>3.10 倍</strong>（<code>256.1 → 794.1 B/s</code>）、パッチ LM BPB も <code>4.394 → 3.991</code> へ改善したが、600 step 生 BPB では Byte-LM（<code>3.684</code>）が優位であり、eager PyTorch <code>B=1</code> では 5,000 B/s 目標に未達である。また<strong>同一 128 スパン RPER KV 索引</strong>での先頭 1B 挿入検索では <code>Learned-Causal-ECPBC + SU(2) INT4</code>・<code>Fixed-24B + SU(2) INT4</code> とも <code>100.0%</code>（正規化コサイン <code>0.9969 / 0.8097</code>）、<code>Fixed-5B</code> が <code>98.44%</code>（<code>0.9832</code>）となり、Table 3 の 2,000 候補検索とは難易度が異なることを明示分離した。</p>
  {html_table(["モデル構成 (NVIDIA L4 BF16, 600 Steps)", "パラメータ", "平均 K̄", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "平均 BPB ↓", "L4 実自由生成速度", "ピーク VRAM"], t_c, "<strong>Table 4（Stage C GPU）.</strong> NVIDIA L4 GPU 上の実学習・3 言語 BPB・実自由生成（Byte-LM 256B・パッチ系 ≥512B 生成）・ピーク VRAM。")}

  <h2>4. 明示的限界と結論</h2>
  <div class="note-box">
    <strong>v0.5 の明示的限界：</strong>(1) eager PyTorch <code>B=1</code> の L4 実自由生成は最大 <code>794.1 B/s</code>（Byte-LM 比 3.10 倍）であり、5,000 B/s 達成には CUDA Graph や融合局所 GRU カーネルが必須。(2) 6.3–6.6M・600 step ではパッチ LM の生 BPB（<code>3.991</code>）は Byte-LM（<code>3.684</code>）に及ばず、小規模 BPE の優位も残存。(3) 真の因果 <code>Learned-Causal-ECPBC</code> は 40 文書 2,000 候補検索で <code>UTF8-Heuristic</code>（<code>96.00%</code>）・<code>Fixed-5B</code>（<code>96.17%</code>）を下回る（<code>92.00%</code>）。(4) Lean <code>P5-5</code> は整数四元数上の代数恒等式であり、<code>S²</code> 確率期待値は解析＋実測。
  </div>
  <p><strong>結論：</strong>最適角 <code>θ*(L)</code> による校正、パッチ単位の物理 <code>[N<sub>patches</sub>, 16] uint8</code> INT4、および境界方式の厳密分離により、40 評価文書上の <code>UTF8-Heuristic + Small-θ INT4</code>（<code>96.00%</code> Top-1・<code>head_ins 96.00%</code>・挿入再同期 <code>99.20%</code>）と <code>Fixed-24B</code>（鍵容量原文比 <code>0.70×</code>・NVIDIA L4 実自由生成 <code>3.10×</code> 高速化 <code>794.1 B/s</code>）を結ぶ誠実かつ再現可能な設計パレート境界を確立した。</p>

  <h2>References</h2>
  {REFS_V05}
</body></html>"""


def build_en() -> str:
    return build_en_v05(load_all())


def build_ja() -> str:
    return build_ja_v05(load_all())


def render(html_str: str, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v05.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run(
            [
                BROWSER,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                hp.as_uri(),
            ],
            check=True,
        )
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(p.get_text() for p in doc)
    n = len(doc)
    doc.close()
    pats = [
        ("combu", r"combu"),
        ("mitsuse", r"mitsuse"),
        ("taimatsu", r"taimatsu"),
        ("deltastream", r"deltastream"),
        ("shinto", r"shinto|buddhis|daimon"),
        ("astra", r"\bastra\b"),
        ("fable", r"\bfable\b"),
        ("carbon", r"\bcarbon\b"),
    ]
    hits = {k: len(re.findall(pat, txt, re.I)) for k, pat in pats}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size / 1024:.1f} KB, {n}p) | AUDIT_HITS={sum(hits.values())} {hits}")
    assert all(v == 0 for v in hits.values()), f"Audit failed: {hits}"


def main() -> None:
    d = load_all()
    PREPRINT_DIR.mkdir(parents=True, exist_ok=True)
    render(build_en_v05(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_5_en.pdf")
    render(build_ja_v05(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_5_ja.pdf")


if __name__ == "__main__":
    main()
