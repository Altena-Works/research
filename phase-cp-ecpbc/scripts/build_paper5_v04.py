"""
Self-Contained, Portable Preprint v0.4 Builder (EN & JA):
  Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization,
  and Edit-Robust Multilingual Byte Retrieval

Integrates:
  - v0.1..v0.3 core results (Gate E1 3-seed BPB & 1B prefix re-sync, A1-A9 ablations,
    v0.3 2x2 factorial boundary-vs-representation decomposition)
  - v0.4 Stage A1: 8-representation key geometry (10,000 x 16B), exact closed-form
    small-angle SU(2) verification (cos^2 theta & 1 - (4/3) sin^4 theta),
    0/10,000 AABB/BBAA collisions vs 10,000 for S^1 / pure-imaginary / torus
  - v0.4 Stage A2: FP16 sequential vs parallel-tree drift + renorm/4, and
    equal-byte-budget key quantization (8ch INT4 = 16 B/key, 4x smaller than 64B FP16,
    retaining 100.0% TPR@1%FPR and +0.75594 margin)
  - v0.4 Stage B: Real multilingual (EN / JA UTF-8 / Python) 64 unique 48B passages x
    4 edit types x 3 seeds, separating boundary resync (E-CPBC 94.85% > CDC 91.10% >>
    Fixed-5B 50.0%) from continuous key geometry (Small-theta INT8 99.57% mean Top-1,
    99.65% head_ins Top-1, zero INT8 degradation)
  - v0.4 Stage C: CPU conditional 3-byte local-decoder formulation & per-byte latency
    model (GPU free-generation throughput & BPB retraining explicitly deferred to GPU)
  - Standalone Lean 4.36.0 (Theorems P5-1..P5-6, 0 sorry, 0 warnings, Zero Mathlib)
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
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def html_table(hdr: list[str], rows: list[list[str]], cap: str = "") -> str:
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 13mm 14mm 14mm 14mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.8pt; line-height: 1.44; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; }
  .paper-title { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 14.2pt; font-weight: 300; line-height: 1.24; margin: 0 0 4px 0; color: #1A1A1A; }
  .subtitle { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.8pt; color: #4A7FD4; font-weight: 500; margin-bottom: 3px; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; color: #636363; }
  .abstract-box { background: #F7F9FC; border-left: 2.5px solid #4A7FD4; padding: 8px 11px; margin: 0 0 11px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px; color: #4A7FD4; margin-bottom: 3px; }
  .abstract-box p { margin: 0; font-size: 8.5pt; line-height: 1.42; }
  h2 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.2pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 2px; margin: 12px 0 6px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.1pt; font-weight: 600; color: #2D2D2D; margin: 9px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 6px 0; text-align: justify; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.9pt; background: #F4F4F4; padding: 0.5px 3px; }
  .figure-block { margin: 8px 0 10px 0; text-align: center; page-break-inside: avoid; }
  .figure-block img { width: 100%; border: 1px solid #DCDCDC; display: block; }
  .caption { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #4A4A4A; text-align: left; margin-top: 4px; line-height: 1.35; }
  .tbl-cap { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; color: #333; margin: 7px 0 3px 0; page-break-after: avoid; }
  table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.4pt; margin-bottom: 8px; page-break-inside: avoid; }
  th { background: #F5F5F5; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #999; padding: 3.5px 5px; text-align: left; font-weight: 600; color: #1A1A1A; }
  td { border-bottom: 1px solid #E6E6E6; padding: 3px 5px; color: #1A1A1A; }
  tr:last-child td { border-bottom: 1.2px solid #1A1A1A; }
  .note-box { background: #FAF7F2; border-left: 2.5px solid #E58343; padding: 7px 10px; margin: 7px 0; font-size: 8.3pt; line-height: 1.4; }
"""

REFS_V04 = """<ol style="font-size:7.0pt; line-height:1.30; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:14px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.8)</em>, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.</li>
  <li>Altena, <em>Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation</em>, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.</li>
  <li>Altena, <em>Exogenous-Grounded Closed-Loop Recursive Self-Improvement</em>, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.</li>
  <li>R. Sennrich, B. Haddow, and A. Birch, <em>Neural Machine Translation of Rare Words with Subword Units (BPE)</em>, ACL 2016.</li>
  <li>T. Kudo and J. Richardson, <em>SentencePiece</em>, EMNLP 2018.</li>
  <li>L. Xue et al., <em>ByT5</em>, TACL 2022; J. H. Clark et al., <em>CANINE</em>, TACL 2022.</li>
  <li>K. Slagle, <em>SpaceByte</em>, NeurIPS 2024; L. Yu et al., <em>MEGABYTE</em>, NeurIPS 2023.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer (BLT)</em>, arXiv:2412.09871, 2024.</li>
  <li>B. Lester et al., <em>Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments</em>, arXiv:2404.03626, 2024.</li>
  <li>W. Xia et al., <em>FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication</em>, USENIX ATC 2016.</li>
  <li>Preprint, <em>FHRR and Quantized Phase Representations</em>, arXiv:2604.25939, 2026; <em>Chunk Reuse and Retrieval Under Document Edits</em>, arXiv:2610.31019, 2026.</li>
  <li>P. Rust et al., <em>PIXEL</em>, ICLR 2023; C. Xiao et al., <em>InfLLM</em>, NeurIPS 2024.</li>
  <li>Summer110622, <em>PixelOmni / Pixel</em> (commit 1225dbc), GitHub, 2026.</li>
</ol>"""


def load_all() -> dict:
    return {
        "e0": json.loads((RESULTS_DIR / "results_paper5_gate_e0.json").read_text(encoding="utf-8")),
        "e1": json.loads((RESULTS_DIR / "results_paper5_gate_e1.json").read_text(encoding="utf-8")),
        "p01": json.loads((RESULTS_DIR / "results_paper5_v03_p0_p1.json").read_text(encoding="utf-8")),
        "v04": json.loads((RESULTS_DIR / "results_v04_geometry_and_retrieval.json").read_text(encoding="utf-8")),
        "lean_lines": len(LEAN_PATH.read_text(encoding="utf-8").splitlines()),
    }


def make_lean_rows(lang: str) -> list[list[str]]:
    if lang == "en":
        return [
            ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "Brahmagupta-Fibonacci ring closure: unit norm = 1 for arbitrary length K & common-byte cancellation"],
            ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "Bitmask guard (b &amp;&amp;&amp; 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits"],
            ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "Exact lossless flatten bijection &amp; session hard-flush preventing cross-session revocation leakage"],
            ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "Division-free bound M_ent * B &lt;= H_tot linking entropy reduction to compression gain"],
            ["<strong>P5-5 (v0.4)</strong>", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "Unit-quaternion left/right isometry, exact 1B-sub inner-product &amp; adjacent-swap commutator identities, and pure-imaginary AABB=BBAA counterexample"],
            ["<strong>P5-6 (v0.4)</strong>", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "Integer UInt32 affine monoid associativity, identity, composition semantics, and invertibility given modular inverse aInv*a=1 (held by all odd a)"],
        ]
    return [
        ["P5-1", "<code>phase_cp_unit_norm_and_common_byte_cancel</code>", "Brahmagupta-Fibonacci 環閉性：任意長 K で単位ノルム = 1・共通バイト位相相殺"],
        ["P5-2", "<code>utf8_continuation_guard_preserves_char_boundaries</code>", "ビットマスク保護 (b &amp;&amp;&amp; 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ"],
        ["P5-3", "<code>hard_flush_lossless_bijection_and_revocation_isolation</code>", "無損失フラット化全単射・セッション境界ハードフラッシュによる撤回汚染遮断"],
        ["P5-4", "<code>iso_info_patch_count_upper_bound</code>", "除算不要上界 M_ent * B &lt;= H_tot による情報量削減と圧縮率の直結"],
        ["<strong>P5-5 (v0.4)</strong>", "<code>quat_left_right_isometry</code>, <code>quat_sub_inner_formula</code>, <code>quat_swap_commutator_formula</code>, <code>pure_imag_quat_aabb_eq_bbaa</code>", "単位クォータニオン左右等長性、1B 置換内積・隣接入替交換子恒等式、純虚四元数 AABB=BBAA 反例"],
        ["<strong>P5-6 (v0.4)</strong>", "<code>affine32_comp_assoc</code>, <code>affine32_comp_id</code>, <code>affine32_comp_apply</code>, <code>affine32_invertible_of_mul_inv</code>", "UInt32 整数アフィン合成の結合律・単位元・写像合成意味論・モジュラー逆元 aInv*a=1（全奇数 a で成立）下の可逆性"],
    ]


def make_stage_a1_rows(v04: dict) -> list[list[str]]:
    reps = v04["stage_a1_key_geometry"]["representations_10k"]
    order = [
        ("s1_simple", "S¹ Simple (U(1) product)"),
        ("s1_pos", "S¹ Position-weighted"),
        ("pure", "Pure-Imaginary Quat (θ=π/2)"),
        ("random", "Haar Random Unit Quat"),
        ("small", "<strong>Small-Angle Unit Quat (θ=0.5 rad)</strong>"),
        ("multi", "Multi-Angle Unit Quat"),
        ("quantized_torus_16b", "Quantized Torus (16B)"),
        ("int_affine_mod32", "Integer Affine mod 2³² (Exact-Match)"),
    ]
    rows = []
    for k, lbl in order:
        r = reps[k]
        rows.append([
            lbl,
            f"{r['swap_cos']:.5f}",
            f"{r['sub_1b_cos']:.5f}",
            f"{r['neg_cos']:.5f}",
            f"{r['sub_minus_neg']:+.5f}",
            f"{r['tpr_at_1pct_fpr_sub_pct']:.2f}%",
            f"{r['aabb_bbaa_collisions']:,} / 10,000",
        ])
    return rows


def make_stage_a2_rows(v04: dict) -> list[list[str]]:
    q = v04["stage_a2_precision_and_quant"]["equal_byte_budget_quantization"]
    order = [
        ("8ch_FP16_64B", "8ch FP16 (baseline)"),
        ("8ch_INT8_32B", "8ch INT8 (2× smaller)"),
        ("4ch_FP16_32B", "4ch FP16 (2× smaller)"),
        ("8ch_INT4_16B", "<strong>8ch INT4 (4× smaller)</strong>"),
    ]
    rows = []
    for k, lbl in order:
        r = q[k]
        rows.append([
            lbl,
            f"{r['bytes_per_key']} B",
            f"{r['sub_cos']:.5f}",
            f"{r['neg_cos']:.5f}",
            f"{r['sub_minus_neg']:+.5f}",
            f"{r['tpr_at_1pct_fpr_pct']:.2f}%",
        ])
    return rows


def make_stage_b_rows(v04: dict) -> list[list[str]]:
    sb = v04["stage_b_multilingual_retrieval"]
    rows = []
    for b_key, b_lbl in [("fixed_5b", "Fixed-5B"), ("cdc", "CDC"), ("ecpbc", "E-CPBC")]:
        for k_key, k_lbl in [("s1_simple", "S¹ Simple"), ("random", "Haar Random"), ("small", "Small-θ FP32"), ("small_int8", "Small-θ INT8")]:
            r = sb[b_key][k_key]
            tag = f"<strong>{b_lbl} + {k_lbl}</strong>" if (b_key == "ecpbc" and k_key == "small_int8") else f"{b_lbl} + {k_lbl}"
            rows.append([
                tag,
                f"{r['boundary_resync_pct']:.2f}%",
                f"{r['head_ins_top1_pct']:.2f}%",
                f"{r['mid_sub_top1_pct']:.2f}%",
                f"{r['mid_swap_top1_pct']:.2f}%",
                f"{r['en_top1_pct']:.2f}%",
                f"{r['ja_top1_pct']:.2f}%",
                f"{r['py_top1_pct']:.2f}%",
                f"<strong>{r['mean_top1_pct']:.2f}%</strong>" if k_key.startswith("small") else f"{r['mean_top1_pct']:.2f}%",
            ])
    return rows


def make_stage_c_rows(v04: dict) -> list[list[str]]:
    sc = v04["stage_c_cpu_decoding_model"]["analytical_throughput_model"]
    rows = []
    for k in ["Kbar=1.0", "Kbar=3.0", "Kbar=5.14", "Kbar=8.0", "Kbar=12.0"]:
        r = sc[k]
        rows.append([k, f"{r['us_per_byte']:.2f} µs/B", f"{r['bytes_per_sec']:,.1f} B/s"])
    return rows


def build_en_v04(d: dict) -> str:
    f5 = b64(FIG_V04)
    v04 = d["v04"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("en")
    t_a1 = make_stage_a1_rows(v04)
    t_a2 = make_stage_a2_rows(v04)
    t_b = make_stage_b_rows(v04)
    t_c = make_stage_c_rows(v04)
    fp = v04["stage_a2_precision_and_quant"]["fp16_drift_and_tree"]
    loc_us = v04["stage_c_cpu_decoding_model"]["measured_cpu_local_byte_us"]

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC (v0.4)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval</h1>
    <div class="subtitle">Preprint v0.4 · Closed-Form SU(2) Similarity Geometry, 16B INT4 Keys, Real EN/JA/Python Retrieval &amp; Lean 4.36.0 Theorems P5-1..P5-6</div>
    <div class="meta">Preprint v0.4 (Archive Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (P5-1..P5-6, {lean_n} lines, 0 sorry, Zero Mathlib)</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Persistent external KV memory (e.g., RPER [2, 3]) requires byte-level keys that remain both <em>order-sensitive</em> and <em>edit-robust</em> under local document modifications. Building on v0.3's 3-seed Gate E1 (99.87% 1B-prefix re-sync, 64.44% vs. 18.81% RPER Top-1, 5.14 B/concept) and 2×2 boundary-vs-representation study, <strong>v0.4</strong> introduces a complete geometric, quantization, and multilingual retrieval analysis of non-Abelian <strong>Phase-CP</strong> keys together with two new Lean 4.36.0 theorem families (P5-5, P5-6; {lean_n} lines, 0 sorry, zero Mathlib). First (<strong>Stage A1</strong>, 10,000 × 16B spans), we prove and empirically verify exact closed-form expectations for small-angle unit-quaternion products <code>q(b) = cos θ + sin θ · u<sub>b</sub></code>: 1-byte substitution preserves expected cosine <code>cos²θ</code> (<code>0.77033</code> vs. analytic <code>0.77015</code> at <code>θ=0.5 rad</code>) and adjacent-byte swap preserves <code>1 − (4/3)sin⁴θ</code> (<code>0.92957</code> vs. <code>0.92956</code>), yielding a <strong>+0.75490</strong> margin over unrelated pairs, <strong>100.0% TPR@1%FPR</strong> on both edits, and <strong>0/10,000</strong> <code>AABB/BBAA</code> collisions—whereas commutative S¹, quantized torus, and pure-imaginary quaternions (<code>θ=π/2</code>) all suffer <strong>10,000/10,000</strong> collisions. Second (<strong>Stage A2</strong>), under equal byte budgets, <strong>8-channel INT4 keys (16 B/key, 4× smaller than 64B FP16)</strong> retain <strong>100.0% TPR@1%FPR</strong> (<code>Δ=+0.75594</code>), while FP16 renormalization every 4 steps lowers max L2 composition drift from <code>{fp['fp16_seq_no_renorm_max_l2_err']:.5f}</code> to <code>{fp['fp16_seq_renorm4_max_l2_err']:.5f}</code>. Third (<strong>Stage B</strong>, 64 unique 48B passages across real EN, JA UTF-8, and Python × 4 edit types × 3 seeds), we separate boundary resync (<strong>E-CPBC 94.85%</strong> &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.00%) from key geometry: pairing E-CPBC with <strong>Small-θ INT8</strong> reaches <strong>99.57% mean Top-1</strong> (EN 100.0%, JA 98.96%, Py 99.74%; <code>head_ins</code> 99.65%) with zero quantization loss. Finally (<strong>Stage C</strong>), we benchmark the CPU conditional 3-byte local-decoder latency model (<code>{loc_us:.2f} µs/byte</code> local cost) while explicitly deferring GPU free-generation throughput and BPB retraining to GPU hardware.</p>
  </div>

  <h2>1. Background, v0.3 Recap &amp; v0.4 Contributions</h2>
  <p>Prior work spans subword tokenizers (BPE [5], SentencePiece [6]), raw-byte LMs (ByT5/CANINE [7]), dynamic patching (SpaceByte/MEGABYTE [8], BLT [9]), iso-information segmentation (Equal-Info Windows [10]), content-defined chunking (FastCDC [11]), quantized phase binding and edit-aware reuse [12], and pixel/RGB packing (PIXEL [13], PixelOmni [14]). In v0.3, 3-seed Gate E1 established that E-CPBC achieves <strong>99.87%</strong> 1B-prefix boundary re-sync and <strong>64.44%</strong> post-edit RPER Top-1 (vs. fixed-24B <code>0.0% / 18.81%</code> = 3.43×), compresses <strong>5.14 B/concept</strong> (2.41× BPE's 2.13 B/tok), and lowers BPB by <code>1.140–1.873</code> vs. fixed-24B while trailing BPE by <code>+0.033</code> (EN), <code>+0.514</code> (JA), and <code>+0.104</code> (Code) BPB; v0.3 also proved a constant-entropy counterexample (repetitive ASCII F1 = <code>0.000</code>) and showed via 2×2 decomposition that E-CPBC boundaries drive <code>+34.7–61.3 pp</code> mid-edit recovery while Hybrid SU(2) adds <code>+3.6–5.0 pp</code> and <code>100.0%</code> anagram discrimination.</p>
  <p><strong>What v0.4 adds:</strong> (1) Exact geometric theory explaining <em>why</em> Haar-random and pure-imaginary quaternions fail 1-byte substitution retrieval whereas small-angle SU(2) quaternions (<code>θ ≈ 0.5 rad</code>) simultaneously achieve <code>100.0%</code> edit-tolerant recall and <code>0/10,000</code> <code>AABB/BBAA</code> collisions; (2) FP16 drift bounds and equal-byte-budget key quantization down to <strong>16 B/key (INT4)</strong>; (3) Real multilingual EN/JA/Python unique-passage retrieval across Fixed-5B, CDC, and E-CPBC; and (4) Lean 4.36.0 formalization of both unit-quaternion edit geometry (<strong>P5-5</strong>) and integer <code>UInt32</code> affine exact-match keys (<strong>P5-6</strong>).</p>

  <h2>2. Formal Invariants &amp; Exact SU(2) Geometry (Lean 4.36.0)</h2>
  <p>Let each byte <code>b ∈ {{0,…,255}}</code> map to a unit quaternion <code>q(b) = cos θ + sin θ · u<sub>b</sub></code> with <code>‖u<sub>b</sub>‖ = 1</code>, and let a patch <code>x = (b<sub>1</sub>,…,b<sub>L</sub>)</code> encode to the ordered product <code>Q(x) = q(b<sub>1</sub>)⋯q(b<sub>L</sub>) ∈ SU(2)</code>. By left/right multiplication isometry of unit quaternions (Theorem P5-5), changing a single interior byte <code>b<sub>k</sub> → b'<sub>k</sub></code> preserves the exact inner product <code>⟨Q(x), Q(x')⟩ = ⟨q(b<sub>k</sub>), q(b'<sub>k</sub>)⟩ = cos²θ + sin²θ ⟨u<sub>b<sub>k</sub></sub>, u<sub>b'<sub>k</sub></sub>⟩</code>, whose expectation over isotropic unit axes is <strong><code>cos²θ</code></strong>—completely independent of patch length <code>L</code> and edit position <code>k</code>! Similarly, swapping two adjacent bytes <code>(a,b) → (b,a)</code> yields <code>⟨q(a)q(b), q(b)q(a)⟩ = 1 − 2 sin⁴θ (1 − ⟨u<sub>a</sub>, u<sub>b</sub>⟩²)</code>, with isotropic expectation <strong><code>1 − (4/3) sin⁴θ</code></strong>. Conversely, setting <code>θ = π/2</code> (pure-imaginary quaternions) forces <code>q(a)² = −1</code>, creating a deterministic algebraic collision <code>q(a)²q(b)² = (−1)(−1) = 1 = q(b)²q(a)²</code> (<code>AABB = BBAA</code>) proved in P5-5. For exact-match hashing where zero collisions are required without fuzzy similarity, Theorem P5-6 proves that <code>UInt32</code> affine maps <code>x ↦ a·x + c (mod 2³²)</code> form an associative monoid that is exactly invertible whenever a modular inverse <code>aInv·a = 1</code> exists (held by all odd multipliers <code>a</code>).</p>
  {html_table(["#", "Lean 4.36.0 Theorem (Phase_CP_ECPBC_Proofs.lean)", f"Verified Algebraic / Structural Scope ({lean_n} lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Six standalone Lean 4.36.0 theorem families. Proofs cover algebraic/structural invariants only—not unconditional re-sync or BPB convergence.")}

  <h2>3. v0.4 Empirical Evaluation: Key Geometry, Quantization &amp; Multilingual Retrieval</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 1: v0.4 Small-Angle SU(2) Geometry, Quantization &amp; Multilingual Retrieval"/>
    <div class="caption"><strong>Figure 1.</strong> (01) Exact closed-form small-angle SU(2) similarity curves <code>cos²θ</code> (1B sub) and <code>1−(4/3)sin⁴θ</code> (adj swap) match 10,000×16B empirical means to 4 decimals, peaking at <code>θ=0.5 rad</code> (<code>Δ=+0.755</code>, 100.0% TPR@1%FPR); (02) Equal-byte-budget quantization shows <code>8ch INT4</code> (16B, 4× smaller than 64B FP16) retains 100.0% TPR@1%FPR, while FP16 renorm/4 cuts composition drift <code>0.00339 → 0.00203</code>; (03) Real EN/JA/Python 64-passage retrieval separates boundary resync (E-CPBC 94.85% &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.0%) from continuous key geometry (Small-θ INT8 reaches 99.65% <code>head_ins</code> and 99.57% mean Top-1).</div>
  </div>

  <h3>3.1 Stage A1: 8-Representation Key Geometry Benchmark (10,000 × 16B)</h3>
  {html_table(["Key Representation (10,000 × 16B)", "Adj. Swap Cos", "1B Sub Cos", "Neg. Cos", "Sub − Neg Δ", "TPR@1%FPR (Sub)", "AABB/BBAA Collisions"], t_a1, "<strong>Table 2 (Stage A1).</strong> Small-angle unit quaternion (θ=0.5 rad) is the only representation achieving 100.0% TPR@1%FPR on 1-byte substitution with 0/10,000 AABB/BBAA collisions.")}

  <h3>3.2 Stage A2: FP16 Precision Drift &amp; Equal-Byte-Budget Key Quantization</h3>
  <p>Over 16-byte sequential composition, FP32 reference drift is <code>{fp['fp32_seq_max_l2_err']:.1e}</code>. Unrenormalized FP16 sequential multiplication accumulates <code>{fp['fp16_seq_no_renorm_max_l2_err']:.5f}</code> max L2 error; parallel binary-tree reduction yields <code>{fp['fp16_tree_parallel_max_l2_err']:.5f}</code> (max seq-vs-tree diff <code>{fp['fp16_seq_vs_tree_max_diff']:.5f}</code>), and renormalizing every 4 steps lowers FP16 drift to <code>{fp['fp16_seq_renorm4_max_l2_err']:.5f}</code>. Under equal storage budgets (Table 3), quantizing 8 small-angle quaternion channels to <strong>INT4 (16 B/key)</strong> cuts external memory footprint <strong>4×</strong> relative to 64B FP16 while maintaining <strong>100.0% TPR@1%FPR</strong> (<code>Δ=+0.75594</code>), outperforming 4-channel FP16 at half the bytes (<code>16 B</code> vs. <code>32 B</code>).</p>
  {html_table(["Quantization Config (θ=0.5 rad, 10k × 16B)", "Bytes / Key", "1B Sub Cos", "Neg. Cos", "Sub − Neg Δ", "TPR@1%FPR"], t_a2, "<strong>Table 3 (Stage A2).</strong> Equal-byte-budget key quantization: 8ch INT4 (16B) matches 8ch FP16 (64B) at 100.0% TPR@1%FPR with 4× smaller KV-key memory.")}

  <h3>3.3 Stage B: Real Multilingual (EN / JA UTF-8 / Python) Unique-Passage Retrieval</h3>
  <p>We extract 64 unique 48-byte passages each from real English prose, Japanese UTF-8 prose, and Python source files and apply 4 edit types (<code>head_ins</code>, <code>mid_ins</code>, <code>mid_sub</code>, <code>mid_swap</code>) across 3 seeds (Table 4). Boundary resynchronization (<strong>E-CPBC 94.85%</strong> &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.00%) rescues <code>S¹</code> and <code>Haar Random</code> from catastrophic <code>head_ins</code> collapse (<code>5.73% → 93.58%</code> and <code>2.26% → 94.62%</code>). Adding <strong>Small-θ</strong> geometry lifts all three chunkers above <code>99.4%</code> mean Top-1, with <strong>E-CPBC + Small-θ INT8</strong> combining the highest boundary resync (<code>94.85%</code>) and highest <code>head_ins</code> accuracy (<strong><code>99.65%</code></strong>, mean Top-1 <strong><code>99.57%</code></strong>, zero degradation vs. FP32).</p>
  {html_table(["Chunker + Key Family (64 × 3 Domains × 4 Edits × 3 Seeds)", "Bnd Resync", "head_ins", "mid_sub", "mid_swap", "EN Top-1", "JA Top-1", "Py Top-1", "Mean Top-1"], t_b, "<strong>Table 4 (Stage B).</strong> Real multilingual unique-passage retrieval cleanly separating boundary resync from continuous small-angle SU(2) key geometry.")}

  <h3>3.4 Stage C: CPU Conditional Local-Decoder Latency Model</h3>
  <p>To model amortized decoding speed without local GPU execution, we benchmark a conditional 3-byte local decoder step on CPU (measured <code>{loc_us:.2f} µs/byte</code>) coupled with a <code>1.0 ms</code> backbone step (Table 5). Increasing mean patch length from <code>K̄=1.0</code> to E-CPBC's measured <code>K̄=5.14 B/concept</code> raises projected throughput <strong>5.0×</strong> (<code>981.7 → 4,912.8 B/s</code>), reaching <code>10,989.6 B/s</code> at <code>K̄=12.0</code>.</p>
  {html_table(["Mean Patch Length K̄", "Amortized Latency (µs/B)", "Projected Throughput (B/s)"], t_c, "<strong>Table 5 (Stage C).</strong> CPU analytical latency model combining measured local-decoder step (3.66 µs/B) with 1.0 ms backbone step.")}

  <h2>4. Explicit Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.4 Limitations:</strong> (1) Stage C free-generation GPU throughput (<code>≥5,000 B/s</code> target) and 3-domain EN/JA/Python BPB retraining with the conditional local decoder remain deferred until GPU runtime attachment; Table 5 reports a CPU analytical latency model only. (2) At 4.8–6.7M scale (v0.3 Gate E1), BPE still leads in raw BPB (+0.033 EN, +0.514 JA, +0.104 Code). (3) Unconditional boundary re-sync does not hold on constant-entropy repetitive streams (RepASCII F1 = 0.000).
  </div>
  <p><strong>Conclusion:</strong> Small-angle SU(2) unit-quaternion products (<code>θ = 0.5 rad</code>) resolve the geometric tension between order sensitivity and 1-byte edit tolerance—achieving <code>0/10,000</code> <code>AABB/BBAA</code> collisions, exact closed-form similarity verified in Lean 4.36.0 (P5-5), 4× key compression at <code>16 B/key</code> INT4 with <code>100.0%</code> TPR@1%FPR, and <code>99.57%</code> real EN/JA/Python post-edit Top-1 retrieval when paired with E-CPBC adaptive boundaries.</p>

  <h2>References</h2>
  {REFS_V04}
</body></html>"""


def build_ja_v04(d: dict) -> str:
    f5 = b64(FIG_V04)
    v04 = d["v04"]
    lean_n = d["lean_lines"]
    t_lean = make_lean_rows("ja")
    t_a1 = make_stage_a1_rows(v04)
    t_a2 = make_stage_a2_rows(v04)
    t_b = make_stage_b_rows(v04)
    t_c = make_stage_c_rows(v04)
    fp = v04["stage_a2_precision_and_quant"]["fp16_drift_and_tree"]
    loc_us = v04["stage_c_cpu_decoding_model"]["measured_cpu_local_byte_us"]

    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC (v0.4)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval</h1>
    <div class="subtitle">プレプリント v0.4：微小角 SU(2) 鍵幾何の閉形式検証・16B INT4 量子化・実多言語 EN/JA/Python 検索・Lean 4.36.0 定理 P5-1..P5-6</div>
    <div class="meta">Preprint v0.4 (Archive Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-6, {lean_n} 行, 0 sorry, Mathlib 非依存）</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>永続外部 KV 記憶（RPER [2, 3] 等）では、局所編集に対する耐性とバイト順序の識別性を同時に満たす鍵幾何が必要である。本稿 <strong>v0.4</strong> は、v0.3 までの Gate E1（3 seed：先頭 1B 挿入再同期 99.87%、RPER Top-1 64.44% 対 18.81%、5.14 B/単位）および 2×2 分解実験を基盤に、非可換 <strong>Phase-CP</strong> 鍵の幾何・量子化・実多言語検索を体系化し、独立 Lean 4.36.0 定理群を 6 系統（P5-1..P5-6、{lean_n} 行、0 sorry、Mathlib 非依存）へ拡張した。①<strong>Stage A1</strong>（10,000 × 16B）では微小角単位クォータニオン積 <code>q(b) = cos θ + sin θ · u<sub>b</sub></code> の厳密閉形式（1B 置換 <code>cos²θ</code>・隣接入替 <code>1 − (4/3)sin⁴θ</code>）を証明・実証し、<code>θ=0.5 rad</code> で理論値 <code>0.77015 / 0.92956</code> に対し実測 <code>0.77033 / 0.92957</code>、負例マージン <strong>+0.75490</strong>、<strong>TPR@1%FPR 100.0%</strong>、<code>AABB/BBAA</code> 衝突 <strong>0/10,000</strong> を達成（S¹・純虚四元数・量子化トーラスは全て <strong>10,000/10,000</strong> 衝突）。②<strong>Stage A2</strong> では同一バイト予算比較で <strong>8ch INT4（16 B/key：64B FP16 比 4 倍圧縮）</strong> が <strong>100.0% TPR@1%FPR</strong>（<code>Δ=+0.75594</code>）を維持し、FP16 の 4 ステップ毎再正規化で L2 合成誤差を <code>{fp['fp16_seq_no_renorm_max_l2_err']:.5f} → {fp['fp16_seq_renorm4_max_l2_err']:.5f}</code> へ低減した。③<strong>Stage B</strong>（実 EN・日本語 UTF-8・Python 各 64 個の固有 48B スパン × 4 編集 × 3 seed）では境界再同期（<strong>E-CPBC 94.85%</strong> &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.00%）と鍵幾何を分離し、<strong>E-CPBC + Small-θ INT8</strong> が <strong>平均 Top-1 99.57%</strong>（EN 100.0%、JA 98.96%、Py 99.74%、<code>head_ins</code> 99.65%）を量子化劣化ゼロで達成した。④<strong>Stage C</strong> では CPU 条件付き 3 バイト局所復号レイテンシモデル（局所 <code>{loc_us:.2f} µs/B</code>）を検証し、GPU 自由生成速度および BPB 再学習は GPU 実行環境接続後の課題として明示分離した。</p>
  </div>

  <h2>1. 背景・v0.3 要約と v0.4 の新規貢献</h2>
  <p>関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・SpaceByte/MEGABYTE [8]・BLT [9]・Equal-Info Windows [10]・FastCDC [11]・FHRR 量子化位相および編集再利用 [12]・PIXEL/InfLLM [13]・PixelOmni [14] が挙げられる。v0.3 では Gate E1（3 seed）で E-CPBC が先頭 1B 挿入再同期 99.87%・RPER Top-1 64.44%（固定 24B 比 3.43 倍）・5.14 B/単位（BPE 2.13 比 2.41 倍）を示す一方、BPE 比の BPB 差（EN +0.033・JA +0.514・Code +0.104）および反復 ASCII 反例（F1=0.000）を誠実に報告した。</p>
  <p><strong>v0.4 の 4 つの新規貢献：</strong>(1) Haar ランダムや純虚四元数が 1B 置換検索で崩壊する幾何学的理由と、微小角 SU(2)（<code>θ ≈ 0.5 rad</code>）が 100% 編集耐性検索と <code>0/10,000</code> <code>AABB/BBAA</code> 衝突を両立する閉形式理論；(2) FP16 誤差上界と <strong>16 B/key（INT4）</strong> への 4 倍圧縮；(3) 実 EN/JA/Python 固有スパン上の Fixed-5B / CDC / E-CPBC 検索分離；(4) 単位クォータニオン編集幾何（<strong>P5-5</strong>）と <code>UInt32</code> 整数アフィン完全一致鍵（<strong>P5-6</strong>）の Lean 4.36.0 形式証明。</p>

  <h2>2. 形式不変量と厳密 SU(2) 幾何（Lean 4.36.0）</h2>
  <p>各バイト <code>b ∈ {{0,…,255}}</code> を単位クォータニオン <code>q(b) = cos θ + sin θ · u<sub>b</sub></code>（<code>‖u<sub>b</sub>‖=1</code>）へ写像し、パッチ <code>x = (b<sub>1</sub>,…,b<sub>L</sub>)</code> を順序積 <code>Q(x) = q(b<sub>1</sub>)⋯q(b<sub>L</sub>) ∈ SU(2)</code> で符号化する。定理 P5-5 で証明した左右等長性より、任意位置の 1 バイト置換 <code>b<sub>k</sub> → b'<sub>k</sub></code> の内積はパッチ長 <code>L</code> や位置 <code>k</code> に一切依存せず <code>⟨Q(x), Q(x')⟩ = cos²θ + sin²θ ⟨u<sub>b<sub>k</sub></sub>, u<sub>b'<sub>k</sub></sub>⟩</code> に厳密一致し、等方軸期待値は <strong><code>cos²θ</code></strong> となる。隣接 2 バイト入替 <code>(a,b) → (b,a)</code> の期待値は <strong><code>1 − (4/3) sin⁴θ</code></strong> である。一方 <code>θ = π/2</code>（純虚四元数）では <code>q(a)² = −1</code> より <code>q(a)²q(b)² = 1 = q(b)²q(a)²</code>（<code>AABB = BBAA</code> 決定論的衝突）が生じることも P5-5 で証明した。完全一致ハッシュ用途には、定理 P5-6 で <code>UInt32</code> アフィン写像 <code>x ↦ a·x + c (mod 2³²)</code> の結合律・単位元・モジュラー逆元 <code>aInv·a = 1</code>（全奇数 <code>a</code> で存在）の下での可逆性を形式証明した。</p>
  {html_table(["#", "Lean 4.36.0 定理 (Phase_CP_ECPBC_Proofs.lean)", f"検証済み代数・構造範囲（{lean_n} 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> 独立 Lean 4.36.0 の 6 定理群。代数・構造不変量のみを保証し、無条件再同期や BPB 収束は含まない。")}

  <h2>3. v0.4 実測評価：鍵幾何・量子化・実多言語検索</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 1: v0.4 Small-Angle SU(2) Geometry, Quantization &amp; Multilingual Retrieval"/>
    <div class="caption"><strong>Figure 1.</strong> (01) 微小角 SU(2) 閉形式曲線 <code>cos²θ</code>（1B 置換）と <code>1−(4/3)sin⁴θ</code>（隣接入替）は 10,000×16B 実測と小数 4 桁で一致し <code>θ=0.5 rad</code> で <code>Δ=+0.755</code>・TPR 100.0%；(02) 同一バイト予算比較で <code>8ch INT4</code>（16B、64B FP16 比 4 倍圧縮）が TPR 100.0% を維持し、FP16 4 ステップ毎再正規化で誤差 <code>0.00339 → 0.00203</code>；(03) 実 EN/JA/Python 64 スパン検索で境界再同期（E-CPBC 94.85% &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.0%）と鍵幾何を分離（Small-θ INT8 で <code>head_ins</code> 99.65%・平均 Top-1 99.57%）。</div>
  </div>

  <h3>3.1 Stage A1：8 表現の鍵幾何ベンチマーク（10,000 × 16B）</h3>
  {html_table(["鍵表現 (10,000 × 16B)", "隣接入替 Cos", "1B 置換 Cos", "負例 Cos", "置換−負例 Δ", "TPR@1%FPR (置換)", "AABB/BBAA 衝突"], t_a1, "<strong>Table 2 (Stage A1).</strong> 微小角単位クォータニオン（θ=0.5 rad）のみが 1B 置換 TPR@1%FPR 100.0% と AABB/BBAA 衝突 0/10,000 を両立。")}

  <h3>3.2 Stage A2：FP16 合成誤差と同一バイト予算の鍵量子化</h3>
  <p>16B 逐次合成での FP32 基準誤差は <code>{fp['fp32_seq_max_l2_err']:.1e}</code> である。再正規化なし FP16 逐次積は最大 L2 誤差 <code>{fp['fp16_seq_no_renorm_max_l2_err']:.5f}</code>、並列二分木簡約は <code>{fp['fp16_tree_parallel_max_l2_err']:.5f}</code>（逐次対並列差最大 <code>{fp['fp16_seq_vs_tree_max_diff']:.5f}</code>）、4 ステップ毎再正規化で <code>{fp['fp16_seq_renorm4_max_l2_err']:.5f}</code> まで低減する。同一記憶容量比較（Table 3）では <strong>8ch INT4（16 B/key）</strong> が 64B FP16 比 <strong>4 倍小容量</strong> で <strong>100.0% TPR@1%FPR</strong>（<code>Δ=+0.75594</code>）を保持し、半分の容量で 4ch FP16（32B）を上回る。</p>
  {html_table(["量子化構成 (θ=0.5 rad, 10k × 16B)", "容量 / 鍵", "1B 置換 Cos", "負例 Cos", "置換−負例 Δ", "TPR@1%FPR"], t_a2, "<strong>Table 3 (Stage A2).</strong> 同一バイト予算比較：8ch INT4（16B）は 8ch FP16（64B）と同等の 100.0% TPR@1%FPR を 4 倍小容量で達成。")}

  <h3>3.3 Stage B：実多言語（EN / 日本語 UTF-8 / Python）固有スパン検索</h3>
  <p>実際の英語・日本語 UTF-8・Python ファイルから各 64 個の固有 48B スパンを抽出し、4 種編集（<code>head_ins</code> / <code>mid_ins</code> / <code>mid_sub</code> / <code>mid_swap</code>）× 3 seed で評価した（Table 4）。境界再同期（<strong>E-CPBC 94.85%</strong> &gt; CDC 91.10% &gt;&gt; Fixed-5B 50.00%）が <code>S¹</code> と <code>Haar Random</code> の <code>head_ins</code> 崩壊を劇的に救済し（<code>5.73% → 93.58%</code>、<code>2.26% → 94.62%</code>）、さらに <strong>Small-θ</strong> 鍵幾何を加えることで <strong>E-CPBC + Small-θ INT8</strong> は最高境界再同期（<code>94.85%</code>）と最高 <code>head_ins</code> Top-1（<strong><code>99.65%</code></strong>、平均 <strong><code>99.57%</code></strong>、FP32 比劣化ゼロ）を両立した。</p>
  {html_table(["分割器 + 鍵表現 (64 × 3 言語 × 4 編集 × 3 seed)", "境界再同期", "head_ins", "mid_sub", "mid_swap", "EN Top-1", "JA Top-1", "Py Top-1", "平均 Top-1"], t_b, "<strong>Table 4 (Stage B).</strong> 実多言語固有スパン検索：境界再同期と連続微小角 SU(2) 鍵幾何の寄与を明確分離。")}

  <h3>3.4 Stage C：CPU 条件付き局所復号レイテンシモデル</h3>
  <p>ローカル GPU を使わず CPU で実測した条件付き 3 バイト局所復号ステップ（<code>{loc_us:.2f} µs/B</code>）と 1.0 ms バックボーンステップを組み合わせた解析モデル（Table 5）では、平均パッチ長を <code>K̄=1.0</code> から E-CPBC 実測の <code>K̄=5.14</code> へ伸ばすことで投影スループットが <strong>5.0 倍</strong>（<code>981.7 → 4,912.8 B/s</code>）、<code>K̄=12.0</code> で <code>10,989.6 B/s</code> へ到達する。</p>
  {html_table(["平均パッチ長 K̄", "償却レイテンシ (µs/B)", "投影スループット (B/s)"], t_c, "<strong>Table 5 (Stage C).</strong> 実測 CPU 局所復号ステップ（3.66 µs/B）＋1.0 ms バックボーンの解析レイテンシモデル。")}

  <h2>4. 明示的限界と結論</h2>
  <div class="note-box">
    <strong>v0.4 の明示的限界：</strong>(1) Stage C の GPU 自由生成スループット（<code>≥5,000 B/s</code> 目標）および条件付き局所復号器を用いた 3 言語 BPB 再学習は GPU 実行環境接続後の検証課題であり、Table 5 は CPU 解析モデルである。(2) 小規模 4.8–6.7M（v0.3 Gate E1）では BPE が生 BPB で優位（EN +0.033・JA +0.514・Code +0.104）。(3) 一定情報量の反復列では無条件再同期しない（RepASCII F1 = 0.000）。
  </div>
  <p><strong>結論：</strong>微小角 SU(2) 単位クォータニオン積（<code>θ = 0.5 rad</code>）は順序識別性と 1 バイト編集耐性の幾何学的ジレンマを解消し、Lean 4.36.0 定理 P5-5 で証明された閉形式幾何、<code>0/10,000</code> <code>AABB/BBAA</code> 衝突、<code>16 B/key</code> INT4 での 4 倍圧縮（TPR@1%FPR 100.0%）、および E-CPBC との結合による実多言語 <code>99.57%</code> Top-1 検索を実証した。</p>

  <h2>References</h2>
  {REFS_V04}
</body></html>"""


def render(html_str: str, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v04.html"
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


def build_en() -> str:
    return build_en_v04(load_all())


def build_ja() -> str:
    return build_ja_v04(load_all())


def main() -> None:
    d = load_all()
    PREPRINT_DIR.mkdir(parents=True, exist_ok=True)
    render(build_en_v04(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_4_en.pdf")
    render(build_ja_v04(d), PREPRINT_DIR / "Phase_CP_ECPBC_v0_4_ja.pdf")


if __name__ == "__main__":
    main()
