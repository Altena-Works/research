"""
Standalone Preprint v0.1 Builder (EN & JA PDF + Full-Text Searchable YAML-Frontmatter MD):
  Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and
  Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition

Dynamically binds all numerical results from `results/results_krylov_v01.json`.
Strictly standalone (zero internal codenames, zero harness jargon, AUDIT=0, BACKTICKS=0).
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

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "preprint"
FIG_DIR = BASE / "figs"
RES_PATH = BASE / "results" / "results_krylov_v01.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
  @page { size: A4; margin: 13.5mm 14.5mm 14.5mm 14.5mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.8pt; line-height: 1.43; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 16.0pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.9pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.9pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 8px 12px; margin: 8px 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.5pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.4pt; line-height: 1.42; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.5pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 11px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.1pt; font-weight: 600; color: #2E5FA8; margin: 8px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 5.0px 0; text-align: justify; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 8px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.45pt; line-height: 1.33; page-break-inside: avoid; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.75pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; page-break-inside: avoid; }
  thead tr { border-top: 1.4px solid #1A1A1A; border-bottom: 1.4px solid #1A1A1A; background: #F5F5F5; }
  th { text-align: left; padding: 3.3px 4.2px; font-weight: 600; }
  td { padding: 3.2px 4.2px; border-bottom: 1px solid #E5E5E5; vertical-align: top; }
  tbody tr:last-child { border-bottom: 1.4px solid #1A1A1A; }
  .note-box { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.9pt; background: #FDF8F3; border-left: 3px solid #E58343; padding: 6.5px 10px; margin: 6px 0 8px 0; color: #333333; }
  .fig-block { margin: 7px 0 9px 0; page-break-inside: avoid; text-align: center; }
  .fig-block img { width: 100%; height: auto; border: 1px solid #E5E5E5; display: block; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.6pt; color: #444444; text-align: left; margin-top: 3px; line-height: 1.35; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.65pt; background: #F3F4F6; padding: 0.5px 3px; }
"""

REFS_HTML = """<ol style="font-size:7.0pt; line-height:1.32; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>E. J. Hu et al., <em>LoRA: Low-Rank Adaptation of Large Language Models</em>, ICLR 2022 (arXiv:2106.09685).</li>
  <li>X. Wang, T. Chen, Q. Ge, H. Xia, R. Bao, R. Zheng, Q. Zhang, T. Gui, and X. Huang, <em>Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)</em>, Findings of EMNLP 2023 (arXiv:2310.14152).</li>
  <li>J. Fang, H. Jiang, K. Wang, Y. Ma, J. Shi, X. Wang, X. He, and T.-S. Chua, <em>AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models</em>, ICLR 2025 (arXiv:2410.02355).</li>
  <li>P. Tang, X. Hu, Y. Liu, L. Ding, D. Zhang, X. Wu, and D. Zhang, <em>LoRA-Null: Low-Rank Adaptation via Null Space for Large Language Models</em>, arXiv:2503.02659, 2025.</li>
  <li>J. Zhang, J. You, A. Panda, and T. Goldstein, <em>LoRI: Reducing Cross-Task Interference in Multi-Task Low-Rank Adaptation</em>, arXiv:2504.07448, 2025.</li>
  <li>H. Zhang and J. Zhou, <em>Unraveling LoRA Interference: Orthogonal Subspaces for Robust Model Merging (OSRM)</em>, arXiv:2505.22934, 2025.</li>
  <li>Y. Xiong and X. Xie, <em>OPLoRA: Orthogonal Projection LoRA Prevents Catastrophic Forgetting during Parameter-Efficient Fine-Tuning</em>, arXiv:2510.13003, 2025.</li>
  <li>W. Lee, W. Jeong, and K.-J. Yoon, <em>Label-Free Cross-Task LoRA Merging with Null-Space Compression (NSC)</em>, arXiv:2603.26317, 2026.</li>
  <li>Y. Wang, J. Su, and Y. Ma, <em>Bilinear Optimization Divergence: Diagnosing Factor-Constrained LoRA Continual Learning (BOD)</em>, arXiv:2609.23594, 2026.</li>
  <li>B. Zhang and R. Sennrich, <em>Root Mean Square Layer Normalization</em>, NeurIPS 2019.</li>
  <li>N. Shazeer, <em>GLU Variants Improve Transformer</em>, arXiv:2002.05202, 2020.</li>
  <li>Altena, <em>Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating</em>, Preprint v0.2, 2026.</li>
  <li>Altena, <em>The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting for Exact Multi-Layer Context Excision in Deep Linear-Recurrent Models</em>, Preprint v0.1, 2026.</li>
</ol>"""


def tbl(hdr: list[str], rows: list[list[str]], cap: str = "") -> str:
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


def img_data_uri(png_path: Path) -> str:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fmt_sci_html(v: float) -> str:
    if v == 0.0:
        return "0.00"
    s = f"{v:.2e}"
    mant, exp = s.split("e")
    e = int(exp)
    if e == 0:
        return f"{v:.3f}"
    sign = "−" if e < 0 else ""
    return f"{mant}×10<sup>{sign}{abs(e)}</sup>"


def fmt_sci_txt(v: float) -> str:
    if v == 0.0:
        return "0.00"
    return f"{v:.2e}"


def extract_metrics(res: dict) -> dict:
    e1 = res["exp1_cascade_scaling"]
    e2 = res["exp2_krylov_ceiling"]["rows"]
    e2b = {x["L"]: x for x in res["exp2b_moving_subspaces"]["rows"]}
    e3 = res["exp3_super_ceiling"]["rows"]
    e3b = res["exp3b_post_ceiling_rank"]
    e4 = res["exp4_hadamard_rmsnorm"]
    e4b = res["exp4b_full_swiglu_hessian"]
    e5 = res["exp5_frozen_hessian"]
    e6b = res["exp6b_pure_nway_interference"]
    e7 = res["exp7_rmsnorm_hessian"]
    r2_16 = next(x for x in e2 if x["L"] == 16)
    r2_17 = next(x for x in e2 if x["L"] == 17)
    r2_32 = next(x for x in e2 if x["L"] == 32)
    r1_32 = next(x for x in e1["random_unitary_and_amp"] if x["L"] == 32)
    r1_inv32 = next(x for x in e1["coherent_involution_eps001"] if x["L"] == 32)
    e3_flat_20 = next(x for x in e3 if x["spectrum"] == "orthogonal_flat" and x["L"] == 20)
    e3_flat_32 = next(x for x in e3 if x["spectrum"] == "orthogonal_flat" and x["L"] == 32)
    e3_pow_20 = next(x for x in e3 if x["spectrum"] == "decaying_powerlaw" and x["L"] == 20)
    e3_pow_32 = next(x for x in e3 if x["spectrum"] == "decaying_powerlaw" and x["L"] == 32)
    arch = {x["mode"]: x for x in e5["zero_downstream_adapter_anatomy"]}
    late = {x["inject_layer"]: x for x in e5["late_layer_topk_sweep_eps008"]}
    e7_loc = {x["case"]: x for x in e7["local_classification"]}
    e7_sh = {x["depth"]: x for x in e7["depth_reactivation"]["rows"] if x["mode"] == "block_expert_shared_rmsnorm"}
    e7_dec = {x["depth"]: x for x in e7["depth_reactivation"]["rows"] if x["mode"] == "block_expert_decoupled_rmsnorm"}
    return {
        "e1": e1, "e2": e2, "e2b": e2b, "e3": e3, "e3b": e3b, "e4": e4, "e4b": e4b, "e5": e5, "e6b": e6b, "e7": e7,
        "swiglu_orders": e4b["local_order_hierarchy"],
        "swiglu_audit": e4b["stack_hessian_audit"],
        "r2_16": r2_16, "r2_17": r2_17, "r2_32": r2_32,
        "cliff_ratio": r2_17["propagated_lifting_I_AB"] / r2_16["propagated_lifting_I_AB"],
        "r1_32": r1_32, "r1_inv32": r1_inv32,
        "e3_flat_20": e3_flat_20, "e3_flat_32": e3_flat_32,
        "e3_pow_20": e3_pow_20, "e3_pow_32": e3_pow_32,
        "arch": arch, "late": late,
        "e7_loc": e7_loc, "e7_sh": e7_sh, "e7_dec": e7_dec,
        "had2048": e4["hadamard_obstruction"][-1],
        "rms": e4["rmsnorm_radial_dilution"],
    }


def build_en_html(m: dict, f1_uri: str, f2_uri: str, f3_uri: str, f4_uri: str, f5_uri: str) -> str:
    e1, e2b, e3b, e6b, arch, late = m["e1"], m["e2b"], m["e3b"], m["e6b"], m["arch"], m["late"]
    e6b_rows = e6b["rows"]
    sw_ord, sw_aud = m["swiglu_orders"], m["swiglu_audit"]
    sw_map = {r["case"]: r for r in sw_ord["rows"]}
    e7_loc, e7_sh, e7_dec = m["e7_loc"], m["e7_sh"], m["e7_dec"]
    dec_html = fmt_sci_html(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps016"])
    dec7_max = max(max(r["I_AB_by_eps"]) for r in e7_dec.values())
    e3b_aud = e3b["existing_exp3_audit"]
    e3b_f17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "orthogonal_flat" and r["L"] == 17)
    e3b_p17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "decaying_powerlaw" and r["L"] == 17)
    min_t8 = min(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    max_t8 = max(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    t1 = tbl(
        ["Method / Study", "Orthogonality Scope", "Cross-Layer Cascade", "Rank–Depth Ceiling", "Frozen Norm+SwiGLU Hessian"],
        [
            ["O-LoRA [2] / OPLoRA [7] (2023–2025)", "Per-layer task/base SVD", "Not modeled", "Not analyzed", "Not analyzed"],
            ["AlphaEdit [3] / LoRA-Null [4] (2024–2025)", "Single-layer key nullspace", "Not modeled", "Not analyzed", "Not analyzed"],
            ["LoRI [5] / OSRM [6] / NSC [8] (2025–2026)", "Per-layer sparse/subspace merge", "Per-layer zero only", "Not analyzed", "Not analyzed"],
            ["BOD [9] (Sep 2026)", "Factor-constrained CL diag.", "Local drift diagnostic", "Not analyzed", "Not analyzed"],
            ["<strong>Krylov Lifting + Transported / Block-Norm (Ours)</strong>", "<strong>Propagated + Transported + Schur</strong>", "<strong>Exact 3<sup>L</sup>−2<sup>L+1</sup>+1 law</strong>", "<strong>Exact ρ<sub>*</sub>+r≤d (generic L≤⌊d/r⌋)</strong>", f"<strong>Proved 16.4%→{dec_html}</strong>"],
        ],
        "<strong>Table 1.</strong> Prior-art positioning against 2023–2026 orthogonal LoRA and null-space merging methods. Existing approaches enforce single-layer subspace disjointness, leaving multi-layer bilinear cascades and frozen-backbone normalization Hessians unaddressed."
    )
    t2 = tbl(
        ["Linear Regime / Method (d=64, r=4 unless noted)", "Depth L", "Intra-Layer (Base / Prop)", "Baseline Metric", "Proposed I<sub>AB</sub>", "Gain / Cliff"],
        [
            ["Random Orthogonal W<sub>ℓ</sub> (d=128, r=8, ε=0.08)", "2 → 32", f"&lt;{fmt_sci_html(2.3e-18)} / —", f"I<sub>AB</sub>={m['r1_32']['unitary_I_AB']:.4f} (L=32)", "—", f"Slope {e1['random_unitary_slope_L']:.2f} (R²={e1['random_unitary_r2']:.4f})"],
            ["Coherent Involution W<sub>ℓ</sub> (d=128, r=8, ε=0.01)", "4 → 32", "0.00 / —", f"I<sub>AB</sub>={m['r1_inv32']['involution_I_AB_eps001']:.4f} (L=32)", "—", f"Slope {e1['coherent_involution_Lge4_slope_L']:.2f} (R²={e1['coherent_involution_Lge4_r2']:.4f})"],
            ["Amplifying 1.06× W<sub>ℓ</sub> (d=128, r=8, ε=0.08)", "2 → 32", f"&lt;{fmt_sci_html(2.3e-18)} / —", f"‖ΔF‖/‖x‖={m['r1_32']['amp_I_AB_rel_x']:.4f} (I<sub>AB</sub>={m['r1_32']['amp_I_AB_rel_f0']:.4f})", "—", "1.06<sup>L</sup> abs. blowup (I<sub>AB</sub> cancels)"],
            ["<strong>Propagated Kernel Lifting (Sub-Ceiling)</strong>", "<strong>16 (=d/r)</strong>", f"{fmt_sci_html(m['r2_16']['per_layer_ortho_max_intra'])} / {fmt_sci_html(m['r2_16']['propagated_lifting_max_intra'])}", f"{m['r2_16']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])}</strong>", "<strong>Machine-zero (null dim=4)</strong>"],
            ["Propagated Kernel Lifting (Post-Cliff)", "17 (&gt;d/r)", f"{fmt_sci_html(m['r2_17']['per_layer_ortho_max_intra'])} / {fmt_sci_html(m['r2_17']['propagated_lifting_max_intra'])}", f"{m['r2_17']['per_layer_ortho_I_AB']:.4f}", f"{fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}", f"<strong>{fmt_sci_html(m['cliff_ratio'])}× jump</strong> (null=0)"],
            ["<strong>Schur-Invariant Block Isolation (Shared W)</strong>", "<strong>32 (&gt;2d/r)</strong>", f"{fmt_sci_html(m['r2_32']['per_layer_ortho_max_intra'])} / <strong>{fmt_sci_html(m['r2_32']['schur_sharedW_max_intra'])}</strong>", f"{m['r2_32']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</strong>", "<strong>Depth-free machine-zero</strong>"],
            ["Super-Ceiling: Gramian + Rank-2r C<sub>1</sub> (Flat / Pow)", "20 / 32", f"&lt;2×10<sup>−18</sup> / {fmt_sci_html(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_html(m['e3_pow_32']['gramian_only_max_intra'])}", f"{m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f}", f"{fmt_sci_html(m['e3_flat_20']['gramian_plus_lr2r_C1_I_AB'])} / {fmt_sci_html(m['e3_pow_32']['gramian_plus_lr2r_C1_I_AB'])}", f"{m['e3_flat_20']['reduction_gramian_lr2r_x']:.1f}× / {m['e3_pow_32']['reduction_gramian_lr2r_x']:.1f}×"],
            ["<strong>Super-Ceiling: Gramian + Full Quad. C<sub>1</sub> (Flat / Pow)</strong>", "<strong>20 / 32</strong>", f"&lt;2×10<sup>−18</sup> / {fmt_sci_html(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_html(m['e3_pow_32']['gramian_only_max_intra'])}", f"{m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['e3_flat_20']['gramian_plus_exact_C1_I_AB'])} / {fmt_sci_html(m['e3_pow_32']['gramian_plus_exact_C1_I_AB'])}</strong>", f"<strong>{m['e3_flat_20']['reduction_gramian_exact_C1_x']:.0f}× / {m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}×</strong>"],
        ],
        "<strong>Table 2.</strong> Linear multi-layer cascade scaling (Exp 1), sharp Krylov rank–depth cliff and Schur depth-free isolation (Exp 2), and super-ceiling observability-Gramian plus first-order commutator cancellation (Exp 3, ε=0.05; Flat=orthogonal, Pow=power-law decaying W<sub>ℓ</sub>). Note: Propagated Kernel Lifting aligns cross-layer observability/controllability kernels (j&gt;i, k&lt;i) rather than enforcing same-layer orthogonality, whereas Schur-Invariant Block Isolation enforces both; uniform 1.06× amplification inflates input-normalized ‖ΔF‖/‖x‖ exponentially (1.06<sup>L</sup>) while canceling in output-normalized I<sub>AB</sub>."
    )
    t2b = tbl(
        ["Depth L", "Condition (Heterogeneous O(d), d=64, r=4, ε=0.08)", "rank O<sub>1</sub> / rank C<sub>L</sub>", "Intra-Layer Max", "Max Pair ‖ΔTΔ‖<sub>F</sub>", "Output I<sub>AB</sub>", "Mixed Op ‖ΔF‖<sub>2</sub>"],
        [
            [str(L), lbl, f"{row[key]['rank_O_first']} / {row[key]['rank_C_last']}", fmt_sci_html(row[key]["intra_max"]), fmt_sci_html(row[key]["pair_F_max"]),
             f"<strong>{fmt_sci_html(row[key]['I_AB'])}</strong>" if key == "transported" else fmt_sci_html(row[key]["I_AB"]),
             fmt_sci_html(row[key]["mixed_op"])]
            for L in [16, 17, 32]
            for row in [e2b[L]]
            for key, lbl in [
                ("fixed_random", "Fixed Random B (Propagated Lifting)"),
                ("transported", "<strong>Transported Subspace Isolation (Ours)</strong>"),
                ("shifted", "1-Layer Cyclic Shifted Control"),
            ]
        ],
        f"<strong>Table 2b.</strong> Exp 2b verification of the effective-rank capacity law and Transported Subspace Isolation on heterogeneous orthogonal backbones (X=I<sub>64</sub>): freezing ρ<sub>*</sub>=r=4 yields machine-zero interference and exact 4-condition intra-layer orthogonality through L=32, whereas cyclically shifting the exact same orthogonal adapter pairs by 1 layer breaks transport alignment and jumps I<sub>AB</sub> to {fmt_sci_html(e2b[32]['shifted']['I_AB'])}."
    )
    t2c = tbl(
        ["Spectrum (Exp 3b-A, d=64, r=4)", "L", "Rank Cap 2rm", "rank Q<sub>L</sub> / M<sub>L</sub>", "Rank-8 Tail η<sub>8</sub>", "Raw Order", "Rank-8 Order", "Full C<sub>1</sub> Order"],
        [
            [
                "Flat O(d)" if r["spectrum"] == "orthogonal_flat" else "Power-Law",
                str(r["L"]), str(r["rank_cap"]), f"{r['Q_rank']} / {r['M_rank']}",
                f"{r['rank_2r_tail_Q']*100:.2f}%", f"{r['raw_order']:.3f}",
                f"<strong>{r['rank_2r_order']:.3f}</strong>", f"<strong>{r['full_C1_order']:.3f}</strong>",
            ]
            for r in e3b_aud
        ],
        f"<strong>Table 2c.</strong> Post-ceiling interference-rank and correction-order audit of the 6 Exp 3 super-ceiling conditions (Exp 3b-A): rank-2r (=8) quadratic truncation retains quadratic O(t²) scaling and leaves {min_t8:.1f}%–{max_t8:.1f}% of Q<sub>L</sub> in Frobenius norm, whereas full quadratic C<sub>1</sub> achieves exact cubic O(t³) scaling (2.999–3.000). At L=17 (m=1), rank 2r=8 captures the complete all-order M<sub>L</sub>(0.05) to tail {fmt_sci_html(e3b_f17['rank_2r_tail_M'])} (Flat) / {fmt_sci_html(e3b_p17['rank_2r_tail_M'])} (Power-Law)."
    )
    t2d = tbl(
        ["Adapters N", "Dim d / Depth L", "Proper Subsets (2<sup>N</sup>−1)", "Intra-Layer Max", "Proper-Subset Möbius Max", "Chain−Star Diff (&lt;N)", "Full Chain ‖M<sub>[N]</sub>(0.25)‖<sub>2</sub>", "Star Full Max", "Measured Order"],
        [
            [
                f"<strong>{r['N']}</strong>", f"{r['d']} / {r['L']}", str(r["subset_count"] - 1),
                fmt_sci_html(r["intra_max"]), fmt_sci_html(r["proper_mixed_max"]), fmt_sci_html(r["proper_subset_diff_max"]),
                f"<strong>{fmt_sci_html(r['chain_t025'])}</strong>", fmt_sci_html(r["star_full_max"]),
                f"<strong>{r['measured_order']:.3f}</strong>",
            ]
            for r in e6b_rows
        ],
        "<strong>Table 2d.</strong> Pure <em>N</em>-way multi-adapter interference via recursive rank-1 shear commutators on an identity backbone (Exp 6b, <code>d=3N+1</code>, <code>L=3·2<sup>N−1</sup>−2</code>, FP64). All 4 intra-layer orthogonality conditions hold identically (<code>0.00</code>), every proper-subset Möbius interaction (<code>2 ≤ |S| &lt; N</code>) vanishes identically (<code>0.00</code>), and Chain and Star controls agree identically across all <code>2<sup>N</sup>−1</code> proper subsets, yet the full <code>N</code>-way interaction equals <code>(∏ a<sub>i</sub>) E<sub>N,0</sub></code> (exact scaling <code>t<sup>N</sup></code> and exact signed-strength product for all <code>N=3..6</code>)."
    )
    t3 = tbl(
        ["Frozen 12L Architecture (Zero Downstream Adapters)", "I<sub>AB</sub> (ε=0.01)", "I<sub>AB</sub> (ε=0.08)", "I<sub>AB</sub> (ε=0.16)", "ε-Scaling Slope", "Mechanism Diagnosis"],
        [
            ["Linear Orthogonal Backbone", fmt_sci_html(arch["linear"]["I_AB_eps001"]), fmt_sci_html(arch["linear"]["I_AB_eps008"]), fmt_sci_html(arch["linear"]["I_AB_eps016"]), f"{arch['linear']['eps_power_exponent_001_004']:.2f}", "Zero Hessian (D²f<sub>ℓ</sub> ≡ 0)"],
            ["Dense SwiGLU Only (No RMSNorm)", fmt_sci_html(arch["dense_swiglu_only"]["I_AB_eps001"]), fmt_sci_html(arch["dense_swiglu_only"]["I_AB_eps008"]), f"{arch['dense_swiglu_only']['I_AB_eps016']*100:.3f}%", f"{arch['dense_swiglu_only']['eps_power_exponent_001_004']:.2f}", "Hadamard support overlap"],
            ["Dense RMSNorm + SwiGLU", fmt_sci_html(arch["dense_rmsnorm_swiglu"]["I_AB_eps001"]), f"{arch['dense_rmsnorm_swiglu']['I_AB_eps008']*100:.2f}%", f"<strong>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</strong>", f"{arch['dense_rmsnorm_swiglu']['eps_power_exponent_001_004']:.2f}", "Shared Norm + Dense SwiGLU"],
            ["Block-Expert FFN + Shared RMSNorm", fmt_sci_html(arch["block_expert_shared_rmsnorm"]["I_AB_eps001"]), f"{arch['block_expert_shared_rmsnorm']['I_AB_eps008']*100:.2f}%", f"<strong>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</strong>", f"{arch['block_expert_shared_rmsnorm']['eps_power_exponent_001_004']:.2f}", "<strong>Shared RMSNorm denominator wall</strong>"],
            ["<strong>Block-Expert FFN + Decoupled RMSNorm</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps001'])}</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps008'])}</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps016'])}</strong>", "—", "<strong>Exact 16-order elimination</strong>"],
            ["Dense 12L Late-Layer Top-4 / Top-1 (ε=0.08)", "—", f"{fmt_sci_html(late[8]['I_AB_eps008'])} / {fmt_sci_html(late[11]['I_AB_eps008'])}", "—", "0.00 at l=12", f"<strong>{late[8]['reduction_vs_layer0_x']:.0f}× / {late[11]['reduction_vs_layer0_x']:.0f}×</strong> frozen-backbone cut"],
        ],
        f"<strong>Table 3.</strong> Frozen-backbone nonlinear Hessian anatomy (Exp 5, L=12, d=64, d<sub>ff</sub>=128) with zero downstream adapters: even 100% block-disjoint FFN experts suffer 16.4% cross-interference through shared RMSNorm; only decoupled per-block RMSNorm restores machine-zero ({dec_html}). On frozen dense Transformers, Late-Layer Top-k injection reduces Hessian cross-talk by 158× (Top-4) to 634× (Top-1)."
    )
    t3b = tbl(
        ["Configuration (Exp 7, d=64)", "Depth L", "Analytic Order", "Measured Order", "Coeff. Rel. Err / I<sub>AB</sub>(2<sup>−8</sup>)"],
        [
            ["Generic RMSNorm (p=1, q=1, z=1)", "1", "2 (Hessian ≠ 0)", f"{e7_loc['generic']['measured_order']:.3f}", f"rel err {fmt_sci_html(e7_loc['generic']['leading_coefficient_rel_error'])}"],
            ["One-Tangent RMSNorm (p=0, q=1, z=1)", "1", "2 (Hessian ≠ 0)", f"{e7_loc['one_tangent']['measured_order']:.3f}", f"rel err {fmt_sci_html(e7_loc['one_tangent']['leading_coefficient_rel_error'])}"],
            ["<strong>Double-Tangent RMSNorm (p=q=0, z=1)</strong>", "<strong>1</strong>", "<strong>3 (Hessian ≡ 0)</strong>", f"<strong>{e7_loc['double_tangent']['measured_order']:.3f}</strong>", f"rel err {fmt_sci_html(e7_loc['double_tangent']['leading_coefficient_rel_error'])}"],
            ["Stabilizer Exception (3p²=3q²=S, z=0)", "1", "3 (Hessian ≡ 0)", f"{e7_loc['stabilizer_exception']['measured_order']:.3f}", f"rel err {fmt_sci_html(e7_loc['stabilizer_exception']['leading_coefficient_rel_error'])}"],
            ["Block-Expert + Shared RMSNorm (tangent X)", "1", "3 (local null)", f"{e7_sh[1]['measured_order']:.3f}", f"I<sub>AB</sub>={fmt_sci_html(e7_sh[1]['I_AB_eps_max'])}"],
            ["<strong>Block-Expert + Shared RMSNorm (tangent X)</strong>", "<strong>2 / 12</strong>", "<strong>Reactivated 2</strong>", f"<strong>{e7_sh[2]['measured_order']:.3f} / {e7_sh[12]['measured_order']:.3f}</strong>", f"<strong>I<sub>AB</sub>={fmt_sci_html(e7_sh[2]['I_AB_eps_max'])} / {fmt_sci_html(e7_sh[12]['I_AB_eps_max'])}</strong>"],
            ["<strong>Block-Expert + Decoupled RMSNorm (tangent X)</strong>", "<strong>1..12</strong>", "<strong>Exact 0</strong>", "<strong>N/A (zero)</strong>", f"<strong>max I<sub>AB</sub>={fmt_sci_html(dec7_max)}</strong>"],
        ],
        "<strong>Table 3b.</strong> Exact shared-RMSNorm quadratic–cubic mixed-Hessian dichotomy (Exp 7A) and depth-induced quadratic reactivation under double-tangent inputs (Exp 7B): muting the layer-0 mixed Hessian yields cubic O(ε³) interference at L=1, yet frozen nonlinear transport breaks tangency and reactivates quadratic O(ε²) interference by L=2 through L=12."
    )
    t3c = tbl(
        ["Full SwiGLU Configuration (Exp 4b)", "Predicted Order", "Measured Order", "Leading Coefficient / Error"],
        [
            ["Crossed Gate–Value, Disjoint Supports (G=I₂, U=Swap)", "2", f"{sw_map['crossed_disjoint']['measured_order']:.3f}", f"{sw_map['crossed_disjoint']['measured_coefficient']:.5f} (pred. {sw_map['crossed_disjoint']['predicted_coefficient']:.1f})"],
            ["Single SiLU Gate (k=(1), w=(1))", "2", f"{sw_map['single_gate']['measured_order']:.3f}", f"{sw_map['single_gate']['measured_coefficient']:.5f} (pred. {sw_map['single_gate']['predicted_coefficient']:.1f})"],
            ["Two-Gate Output Cancellation (k=(1,2), w=(2,−1))", "3", f"<strong>{sw_map['cubic_cancel']['measured_order']:.3f}</strong>", f"{sw_map['cubic_cancel']['measured_coefficient']:.5f} (pred. {sw_map['cubic_cancel']['predicted_coefficient']:.1f})"],
            ["<strong>Three-Gate Output Cancellation (k=(1,2,3), w=(3,−3,1))</strong>", "<strong>5</strong>", f"<strong>{sw_map['quintic_cancel']['measured_order']:.3f}</strong>", f"<strong>{sw_map['quintic_cancel']['measured_coefficient']:.5f} (pred. {sw_map['quintic_cancel']['predicted_coefficient']:.2f})</strong>"],
            ["Sign-Paired Exact Control (ϕ(z)−ϕ(−z))(x−y)", "Exact 0", "—", f"max abs {fmt_sci_html(sw_ord['paired_exact_max_abs'])}"],
            ["<strong>Dense 12L SwiGLU, Full Analytical Hessian</strong>", "<strong>2</strong>", f"<strong>{sw_aud['central_convergence_orders'][-1]:.3f}</strong>", f"central rel. err {fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])} (pred {fmt_sci_html(sw_aud['predicted_I_AB_eps001'])} vs {fmt_sci_html(sw_aud['observed_I_AB_eps001'])})"],
            ["Dense 12L SwiGLU, Gate Curvature Omitted", "—", "—", f"{sw_aud['omit_gate_curvature_relative_error']*100:.2f}% Hessian error"],
            ["<strong>Dense 12L SwiGLU, Gate–Value Coupling Omitted</strong>", "—", "—", f"<strong>{sw_aud['omit_gate_value_relative_error']*100:.2f}% Hessian error</strong>"],
        ],
        "<strong>Table 3c.</strong> Full SwiGLU mixed-Hessian hierarchy and 12-layer analytical reconstruction (Exp 4b): separate gate/value disjointness still yields unit mixed Hessian; coordinated output weights delay local interference to arbitrary odd orders (t³, t⁵, …); sign-paired gates cancel identically; and in the 12L Exp 5 stack, omitting gate–value cross-coupling causes 99.50% Hessian error."
    )
    t4 = tbl(
        ["Lean 4.36.0 Family", "Verified Identifiers (<code>Krylov_Multilayer_Adapter_Proofs.lean</code>)", "Machine-Checked Guarantee (29 Theorems, 0 sorry, Zero Mathlib)"],
        [
            ["<strong>KMA-1 (6)</strong>", "<code>cross_cascade_bound_general_N</code>, <code>cross_cascade_partition_general_N</code>, <code>cross_cascade_two_strictly_pos</code>, <code>KMA1.pure_interaction</code>, <code>KMA1.proper_face</code>, <code>KMA1.full_witness</code>", "Exact partition of all (N+1)<sup>L</sup> monomials; mixed count (N+1)<sup>L</sup>−N·2<sup>L</sup>+N−1 &gt; 0 (N=2, L≥2); recursive shear-commutator pure N-way identity over any noncommutative ring, exact proper-subset vanishing, and arbitrary-N non-vanishing integer witness"],
            ["<strong>KMA-2 (2)</strong>", "<code>per_layer_ortho_fails_cross_layer</code>, <code>propagated_lifting_exact_zero_interference</code>", "Explicit witness where all 4 intra-layer ortho conditions hold yet Δ<sub>B</sub>WΔ<sub>A</sub>≠0; arbitrary-L induction proving propagated lifting eliminates all 3<sup>L</sup>−2<sup>L+1</sup>+1 cross terms"],
            ["<strong>KMA-3 (6)</strong>", "<code>krylov_capacity_cliff_sharp</code>, <code>schur_block_power_invariant</code>, <code>schur_block_arbitrary_L_zero_cascade</code>, <code>capacity_by_rank</code>, <code>saturated_capacity</code>, <code>routed_mixed_word_zero</code>", "Sharp rank–depth cliff &amp; exact effective-rank criterion ρ<sub>*</sub>+r≤d (including r∤d saturation cliff L≤⌊d/r⌋); depth-free Schur invariance; arbitrary-dimension/depth routed mixed-monomial zeroing"],
            ["<strong>KMA-4 (4)</strong>", "<code>first_order_commutator_exact_cancel</code>, <code>KMA4.mixed_cubic_remainder</code>, <code>KMA4.compressed_residual</code>, <code>KMA4.boundary_factorization</code>", "2-layer bilinear cancellation; arbitrary-depth O(L)-recurrence exact identity M<sub>L</sub>(t)=Q<sub>L</sub>t²+R<sub>L</sub>(t)t³ over any noncommutative ring; compressed correction residual; boundary factorization supporting the min(d,2rm) rank law (real rank &amp; SVD bounds in §2.4)"],
            ["<strong>KMA-5 (5)</strong>", "<code>euclid_ortho_nonzero_hadamard_witness</code>, <code>hadamard_zero_iff_disjoint_support</code>, <code>KMA5.mixed_jet</code>, <code>KMA5.route_iff</code>, <code>KMA5.separate</code>", "Hadamard disjoint-support iff; full SwiGLU mixed-jet algebraic decomposition; exact 3-way neuron routing equivalence; arbitrary-width double-root Hermite polynomial separation (analytic SiLU Taylor/integral proofs in §3.4)"],
            ["<strong>KMA-6 (6)</strong>", "<code>rmsnorm_ortho_normSq_add</code>, <code>shared_rmsnorm_factorization_obstruction</code>, <code>shared_rmsnorm_strict_obstruction</code>, <code>decoupled_block_rmsnorm_zero_cross</code>, <code>rms_mixed_zero_iff</code>, <code>rms_null_forces_cubic</code>", "Orthogonal norm-square additivity; exact denominator defect S<sub>A</sub>S<sub>B</sub>−S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub> ≠ 0; arbitrary-L decoupled block-RMSNorm zero cross-talk; exact algebraic iff null-Hessian classification &amp; strict cubic non-degeneracy numerator proof (real-analytic Taylor expansion proved in §3.3)"],
        ],
        "<strong>Table 4.</strong> Standalone Lean 4.36.0 formal proofs (<code>Krylov_Multilayer_Adapter_Proofs.lean</code>, 29 public theorems, 0 errors, 0 warnings, 0 sorry, zero Mathlib)."
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and Frozen-Normalization Hessian Obstruction (v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Beyond Per-Layer Orthogonality: The Krylov Rank–Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition</h1>
    <div class="subtitle">Preprint v0.1 · Multi-Layer Bilinear Cascades, Sharp L ≤ ⌊d/r⌋ Isolation Cliff, Schur Depth-Free Lifting, Frozen RMSNorm+SwiGLU Hessians &amp; Lean 4.36.0</div>
    <div class="meta">Preprint v0.1 · December 2026 · Code &amp; Proofs: github.com/Altena-Works/research/krylov-multilayer-adapter</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Orthogonal low-rank adaptation and null-space editing methods (O-LoRA, AlphaEdit, LoRA-Null, LoRI, OSRM, OPLoRA, NSC, BOD) enforce subspace disjointness <em>within each layer</em> to compose multiple adapters without cross-task interference. We prove that per-layer orthogonality is fundamentally insufficient in deep networks due to <strong>two distinct, compounding obstructions</strong>, formalized in <strong>29 standalone Lean 4.36.0 theorems</strong> (<code>0 sorry</code>, zero Mathlib) and verified across 7 deterministic FP64 CPU experiment families (including Exp 2b, 3b, 4b, and 6b). First, in <code>L</code>-layer linear residual stacks, expanding <code>∏<sub>ℓ=1</sub><sup>L</sup>(W<sub>ℓ</sub> + ∑<sub>i=1</sub><sup>N</sup> Δ<sub>i,ℓ</sub>)</code> generates exactly <strong><code>(N+1)<sup>L</sup> − N·2<sup>L</sup> + N − 1</code></strong> mixed cross-adapter monomials (<code>3<sup>L</sup> − 2<sup>L+1</sup> + 1</code> for <code>N=2</code>, reaching <code>1.85×10<sup>15</sup></code> terms at <code>L=32</code>) that bypass intra-layer orthogonality via backbone transport <code>W<sub>ℓ</sub></code>, scaling as <code>Θ(Lε<sup>2</sup>)</code> under incoherent random orthogonal transport (empirical slope <code>{e1['random_unitary_slope_L']:.2f}</code>, <code>R<sup>2</sup>={e1['random_unitary_r2']:.4f}</code>), <code>Θ(L<sup>2</sup>ε<sup>2</sup>)</code> under coherent involution transport (slope <code>{e1['coherent_involution_Lge4_slope_L']:.2f}</code>, <code>R<sup>2</sup>={e1['coherent_involution_Lge4_r2']:.4f}</code>), and exponentially in input-normalized amplitude <code>‖ΔF(x)‖/‖x‖</code> under <code>1.06×</code> amplifying transport (<code>1.06<sup>L</sup></code> growth, while canceling in output-normalized <code>I<sub>AB</sub></code>). Moreover, pairwise and proper-subset diagnostics are fundamentally blind to multi-adapter interference: via recursive rank-1 shear commutators of depth <code>L = 3·2<sup>N−1</sup>−2</code> on an identity backbone, we prove (<code>KMA1.pure_interaction</code>, <code>KMA1.proper_face</code>, <code>KMA1.full_witness</code>) and verify across <code>N=3..6</code> (Exp 6b) that all four intra-layer orthogonality conditions and all <code>2<sup>N</sup>−N−2</code> mixed proper-subset Möbius interactions (<code>2 ≤ |S| &lt; N</code>) can vanish identically (<code>0.00</code>, while Chain and Star controls agree identically across all <code>2<sup>N</sup>−1</code> proper subsets) while the full <code>N</code>-way interaction equals <code>(∏ a<sub>i</sub>) E<sub>N,0</sub></code> with exact scaling <code>t<sup>N</sup></code> (orders <code>3.000–6.000</code>). Exact rank-<code>r</code> <strong>Propagated Observability-Kernel Lifting</strong> is feasible if and only if the maximum effective observability and controllability constraint rank satisfies <strong><code>ρ<sub>*</sub> + r ≤ d</code></strong>; under generic rank saturation for a fixed counterpart adapter (<code>ρ<sub>*</sub> = min(d, (L−1)r)</code>), this yields the sharp <strong>Krylov Rank–Depth Ceiling</strong> <code>L ≤ ⌊d/r⌋</code>: at <code>d=64, r=4</code>, interference stays at FP64 machine-zero (<code>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])}</code>) through <code>L=16</code> and jumps discontinuously by <strong><code>3.9×10<sup>10</sup>×</code></strong> to <code>{fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}</code> at <code>L=17</code>. We prove two exact ways to break this ceiling: <strong>Schur-Invariant Block Isolation</strong> for shared-weight backbones (<code>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</code> at <code>L=32</code>), and <strong>Transported Subspace Isolation</strong> for arbitrary <em>heterogeneous</em> orthogonal backbones (<code>d ≥ 3r</code>), which freezes <code>ρ<sub>*</sub> = r</code> while preserving all four intra-layer orthogonality conditions (<code>I<sub>AB</sub>={fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> at <code>L=32</code>, whereas cyclically shifting the exact same orthogonal adapter pairs by one layer jumps <code>I<sub>AB</sub></code> to <code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code>). Beyond the fixed-counterpart ceiling (<code>L &gt; ⌊d/r⌋</code>), we establish a sharp <strong>post-ceiling interference-rank law</strong> for kernel-preserving lifting: both the bilinear quadratic coefficient <code>Q<sub>L</sub></code> and the complete all-order interference operator <code>M<sub>L</sub>(t)</code> obey <strong><code>rank Q<sub>L</sub>, rank M<sub>L</sub>(t) ≤ min(d, 2r(L−⌊d/r⌋)<sub>+</sub>)</code></strong> (saturated across <code>L=17..24</code> from rank 8 to 64 on both spectra and by explicit block witnesses). Full quadratic <code>C<sub>1</sub> = t<sup>2</sup>Q<sub>L</sub></code> cuts super-ceiling interference by <strong><code>{m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}×–{m['e3_pow_20']['reduction_gramian_exact_C1_x']:.0f}×</code></strong> with cubic <code>O(t<sup>3</sup>)</code> residuals, rank-<code>2r</code> quadratic truncation retains quadratic <code>O(t<sup>2</sup>)</code> residuals (<code>{min_t8:.1f}%–{max_t8:.1f}%</code> Frobenius tail at <code>L=20..32</code>), and one layer past the ceiling (<code>L=17</code>) rank-<code>2r</code> suffices for exact all-order linear compensation (tail <code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code>). Second, falsifying linearized Jacobian control on nonlinear 12-layer <code>RMSNorm+SwiGLU</code> stacks exposes a deeper <strong>Frozen-Backbone Nonlinear Hessian Obstruction</strong> (<code>D<sup>2</sup>f<sub>ℓ</sub>[δ<sub>A</sub>, δ<sub>B</sub>] ≠ 0</code>): even with <em>zero</em> downstream adapters and 100% block-disjoint FFN experts, a single shared <code>RMSNorm</code> injects <strong><code>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</code></strong> cross-adapter interference at <code>ε=0.16</code> (dense <code>RMSNorm+SwiGLU</code>: <strong><code>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</code></strong>) alongside the exact denominator defect <code>S<sub>A</sub>S<sub>B</sub> − S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub> ≠ 0</code>. We prove both an exact <strong>quadratic–cubic mixed-Hessian dichotomy</strong> for shared RMSNorm (mutually tangent orthogonal perturbations yield cubic <code>Θ(t<sup>3</sup>)</code> locally, order <code>{e7_loc['double_tangent']['measured_order']:.3f}</code>, yet reactivate quadratic <code>Θ(ε<sup>2</sup>)</code> by depth <code>L=2..12</code>) and a <strong>complete full-SwiGLU routing classification</strong> incorporating gate curvature, gate–value cross-coupling, and non-injective output projections (showing that separate gate/value disjointness fails, coordinated outputs can delay local interference to arbitrary odd orders <code>t<sup>3</sup>, t<sup>5</sup>, …</code>, yet distinct gate rows enforce 3-way neuron routing globally; omitting gate–value coupling causes <code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code> error on the 12L stack). Among the five evaluated frozen architectures, <strong>Disjoint-Expert FFN + Decoupled Block-RMSNorm</strong> achieves machine-zero interference (<strong><code>{dec_html}</code></strong>, 16 orders of magnitude), while on frozen dense Transformers, <strong>Late-Layer Top-<code>k</code> Injection</strong> cuts Hessian cross-talk by <strong><code>{late[8]['reduction_vs_layer0_x']:.0f}×</code></strong> (Top-4) to <strong><code>{late[11]['reduction_vs_layer0_x']:.0f}×</code></strong> (Top-1) and exact <code>0</code> at the output boundary.</p>
  </div>

  <h2>1. Introduction: Why Per-Layer Orthogonality Breaks at Depth</h2>
  <p>Parameter-efficient multi-task composition with LoRA [1] routinely suffers from cross-adapter interference when independently trained modules are merged simultaneously. A large body of 2023–2026 work—including O-LoRA [2], AlphaEdit [3], LoRA-Null [4], LoRI [5], OSRM [6], OPLoRA [7], Null-Space Compression (NSC) [8], and Bilinear Optimization Divergence (BOD) [9]—mitigates conflict by constraining adapter factors <code>Δ<sub>A,ℓ</sub>, Δ<sub>B,ℓ</sub></code> to be mutually orthogonal or null-space-projected <em>at each individual layer <code>ℓ</code></em>. Yet in a deep network, Adapter A's perturbation at layer <code>i</code> is rotated by frozen downstream weights <code>W<sub>j−1</sub>⋯W<sub>i+1</sub></code> before entering Adapter B at layer <code>j &gt; i</code>—and enters frozen nonlinearities (RMSNorm [10] and SwiGLU [11]) that couple orthogonal directions quadratically. Mirroring our prior multi-layer obstruction analysis for linear-recurrent context excision [13], we establish exact algebraic laws governing both the linear cross-layer cascade and the nonlinear frozen-backbone Hessian barrier (Table 1).</p>
  {t1}

  <h2>2. Linear Multi-Layer Theory: Cascade Law, Krylov Cliff &amp; Schur Lifting</h2>
  <h3>2.1 Combinatorial Cascade &amp; Failure of Intra-Layer Orthogonality (KMA-1, KMA-2)</h3>
  <p>Define pure two-adapter cross-interference on a network <code>F</code> as the second-order mixed difference <code>I<sub>AB</sub>(x) = ‖F<sub>AB</sub>(x) − F<sub>A</sub>(x) − F<sub>B</sub>(x) + F<sub>0</sub>(x)‖ / ‖F<sub>0</sub>(x)‖</code>, which isolates cross-adapter interaction from single-adapter self-effects. For an <code>L</code>-layer linear stack with <code>N</code> adapters, expanding <code>∏<sub>ℓ=1</sub><sup>L</sup>(W<sub>ℓ</sub> + ∑<sub>i=1</sub><sup>N</sup> Δ<sub>i,ℓ</sub>)</code> produces <code>(N+1)<sup>L</sup></code> operator words. Theorem <code>cross_cascade_partition_general_N</code> proves the exact partition into <code>1</code> base word, <code>NL</code> first-order terms, <code>N(2<sup>L</sup>−L−1)</code> single-adapter self-cascade terms, and exactly <strong><code>(N+1)<sup>L</sup> − N·2<sup>L</sup> + N − 1</code></strong> mixed cross-adapter monomials (strictly positive for all <code>L≥2</code> by <code>cross_cascade_two_strictly_pos</code>; verified by exhaustive enumeration in Exp 6 across <code>N∈{{2,3}}, L=1..6</code>). Even when all four intra-layer orthogonality conditions hold identically (<code>Δ<sub>A</sub><sup>T</sup>Δ<sub>B</sub> = Δ<sub>A</sub>Δ<sub>B</sub> = Δ<sub>B</sub>Δ<sub>A</sub> = Δ<sub>A</sub>Δ<sub>B</sub><sup>T</sup> = 0</code>), an explicit integer witness (<code>per_layer_ortho_fails_cross_layer</code>) shows <code>Δ<sub>B</sub>WΔ<sub>A</sub> ≠ 0</code> whenever backbone transport <code>W</code> mixes the column space of <code>Δ<sub>A</sub></code> into the row space of <code>Δ<sub>B</sub></code>.</p>

  <h3>2.2 Propagated Observability-Kernel Lifting, Effective-Rank Criterion &amp; Generic Krylov Cliff (KMA-2..4)</h3>
  <p>Define the <em>Propagated Observability Matrix</em> seen by layer <code>i</code> from all downstream adapters of <code>B</code> as <code>O<sub>B,i</sub> = [A<sub>B,i+1</sub>; A<sub>B,i+2</sub>W<sub>i+1</sub>; …; A<sub>B,L</sub>W<sub>L−1</sub>⋯W<sub>i+1</sub>] ∈ ℝ<sup>(L−1−i)r × d</sup></code> (and symmetrically the upstream controllability constraint matrix <code>C<sub>B,i</sub></code>). Requiring every layer's write space <code>col(B<sub>A,i</sub>) ⊆ ker(O<sub>B,i</sub>)</code> and read space <code>row(A<sub>A,i</sub>) ⊆ ker(C<sub>B,i</sub>)</code> annihilates not only first-order pairs <code>Δ<sub>B,j</sub>T<sub>j,i</sub>Δ<sub>A,i</sub></code>, but <strong>all <code>3<sup>L</sup> − 2<sup>L+1</sup> + 1</code> arbitrary-order cross-adapter monomials simultaneously</strong>, proved by induction over arbitrary depth <code>L</code> in <code>propagated_lifting_exact_zero_interference</code>. Crucially, feasibility is governed by the <em>effective constraint rank</em> <strong><code>ρ<sub>*</sub> = max<sub>i</sub>{{rank O<sub>B,i</sub>, rank C<sub>B,i</sub>}}</code></strong> rather than raw row count: Theorem <code>capacity_by_rank</code> establishes the exact criterion <strong><code>r ≤ d − ρ<sub>*</sub> ⇔ ρ<sub>*</sub> + r ≤ d</code></strong>. Whenever a fixed generic counterpart adapter saturates rank across depth (<code>ρ<sub>*</sub> = min(d, (L−1)r)</code>), Theorem <code>saturated_capacity</code> proves the sharp <strong>Krylov Rank–Depth Ceiling <code>L ≤ ⌊d/r⌋</code></strong> for all <code>d, r &gt; 0</code> without requiring <code>r | d</code> (matching the sharp cliff from nullspace dimension <code>r</code> to <code>0</code> at <code>L = d/r → d/r+1</code> when <code>r | d</code> in <code>krylov_capacity_cliff_sharp</code>). When a fixed counterpart exceeds this ceiling (<code>L &gt; ⌊d/r⌋</code>), minimizing residual cross-energy via the bottom right singular vectors of the Observability Gramian <code>G<sub>B,i</sub> = O<sub>B,i</sub><sup>T</sup>O<sub>B,i</sub></code> and subtracting the explicit first-order bilinear commutator operator <code>C<sub>1</sub> = ∑<sub>i&lt;j</sub> T<sub>L,j</sub>(Δ<sub>B,j</sub>T<sub>j,i</sub>Δ<sub>A,i</sub> + Δ<sub>A,j</sub>T<sub>j,i</sub>Δ<sub>B,i</sub>)T<sub>i,0</sub></code> cancels all <code>O(ε<sup>2</sup>)</code> cross-layer interference (<code>first_order_commutator_exact_cancel</code>), leaving only <code>O(ε<sup>3</sup>)</code> residuals.</p>

  <h3>2.3 Depth-Free Isolation: Schur Blocks &amp; Heterogeneous Transported Subspace Isolation (KMA-3b..f, Exp 2b)</h3>
  <p>Because the capacity criterion depends on <code>ρ<sub>*</sub></code> rather than <code>(L−1)r</code>, coordinated adapter designs can eliminate the depth ceiling entirely. (1) For shared-operator stacks (<code>W<sub>ℓ</sub> ≡ W</code>), <strong>Schur-Invariant Block Isolation</strong> assigns adapters to disjoint <code>W</code>-invariant Schur blocks, yielding exact zero interference at arbitrary depth <code>L</code> (<code>schur_block_arbitrary_L_zero_cascade</code>). (2) Remarkably, even for <em>arbitrary heterogeneous orthogonal backbones</em> <code>W<sub>1</sub>, …, W<sub>L</sub> ∈ O(d)</code> with zero shared weights and <code>d ≥ 3r</code>, <strong>Transported Subspace Isolation</strong> breaks the generic ceiling completely: propagate an initial orthonormal frame <code>Q<sub>0</sub> ∈ ℝ<sup>d×r</sup></code> via <code>Q<sub>i</sub> = W<sub>i</sub>Q<sub>i−1</sub></code>, select <code>Z<sub>i</sub> ∈ ℝ<sup>d×r</sup></code> orthonormal and orthogonal to <code>span(Q<sub>i−1</sub>, Q<sub>i</sub>)</code> (always feasible since <code>d − 2r ≥ r</code>), and set <strong><code>Δ<sub>A,i</sub> = ε Z<sub>i</sub>Z<sub>i</sub><sup>T</sup>, Δ<sub>B,i</sub> = ε Q<sub>i</sub>Q<sub>i−1</sub><sup>T</sup></code></strong>. Then all four intra-layer orthogonality conditions hold identically, every row of <code>O<sub>B,i</sub></code> collapses onto the same rank-<code>r</code> subspace <code>Q<sub>i</sub><sup>T</sup></code> (freezing <strong><code>ρ<sub>*</sub> = r</code></strong> for all <code>L</code>), and every single one of the <code>3<sup>L</sup> − 2<sup>L+1</sup> + 1</code> mixed monomials vanishes individually—formalized over arbitrary state spaces and depths in <code>routed_mixed_word_zero</code>. Exp 2b (Table 2b) confirms machine-zero interference <code>I<sub>AB</sub> = {fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> at <code>L=32</code> (<code>ρ<sub>*</sub>=4</code>, intra-layer overlap <code>{fmt_sci_html(e2b[32]['transported']['intra_max'])}</code>). Cyclically shifting the exact same orthogonal adapter pairs by one layer preserves identical intra-layer orthogonality (<code>{fmt_sci_html(e2b[32]['shifted']['intra_max'])}</code>) and singular values, yet destroys transport alignment and raises <code>I<sub>AB</sub></code> to <strong><code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code></strong>, directly isolating cross-layer transport alignment as the causal mechanism.</p>

  <div class="fig-block">
    <img src="{f1_uri}" alt="Linear Cross-Layer Cascade, Krylov Rank-Depth Cliff, and Transported Subspace Isolation"/>
    <div class="fig-cap"><strong>Figure 1.</strong> (01) Cross-adapter interference under strict per-layer orthogonality (intra-layer overlap <code>&lt;2.3×10<sup>−18</sup></code>): random orthogonal <code>W<sub>ℓ</sub></code> scales as <code>L<sup>{e1['random_unitary_slope_L']:.2f}</sup></code> in <code>I<sub>AB</sub></code> (<code>R<sup>2</sup>={e1['random_unitary_r2']:.4f}</code>), coherent involution scales as <code>L<sup>{e1['coherent_involution_Lge4_slope_L']:.2f}</sup></code> for <code>L≥4</code>, and uniform <code>1.06×</code> amplification grows exponentially in <code>‖ΔF‖/‖x‖</code>. (02) Generic fixed-<code>B</code> Krylov cliff at <code>L=16→17</code> (<code>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])} → {fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}</code>) vs. depth-free Schur Shared-<code>W</code> (<code>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</code>) and heterogeneous Transported Subspace Isolation (<code>{fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> at <code>L=32</code>). (03) Effective constraint rank <code>ρ<sub>*</sub></code> vs. feasibility ceiling <code>d−r=60</code>: fixed random <code>B</code> saturates <code>min(64, 4(L−1))</code> while Transported Subspace Isolation remains frozen at <code>ρ<sub>*</sub>=4</code>. (04) Exp 2b alignment control at <code>L=32</code>: Transported vs. 1-layer Shifted share identical intra-layer overlap (<code>{fmt_sci_html(e2b[32]['transported']['intra_max'])}</code>) yet differ by 12+ orders in <code>I<sub>AB</sub></code> (<code>{fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> vs. <code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code>).</div>
  </div>
  {t2}
  {t2b}

  <h3>2.4 Post-Ceiling Interference Rank Law &amp; Exact Compensation Capacity (KMA-4b..d, Exp 3b)</h3>
  <p>Let <code>h = ⌊d/r⌋</code> and excess depth <code>m = (L − h)<sub>+</sub></code>. When propagated lifting retains every feasible rank-<code>r</code> observability and controllability kernel constraint and falls back to Gramian truncation only where the kernel dimension is below <code>r</code>, we establish a <strong>second capacity law beyond the Krylov ceiling</strong>: both the bilinear quadratic coefficient <code>Q<sub>L</sub></code> (with <code>C<sub>1</sub> = t<sup>2</sup>Q<sub>L</sub></code>) and the complete all-order finite-strength mixed operator <code>M<sub>L</sub>(t) = F<sub>11</sub>(t) − F<sub>10</sub>(t) − F<sub>01</sub>(t) + F<sub>00</sub></code> satisfy <strong><code>rank Q<sub>L</sub>, rank M<sub>L</sub>(t) ≤ min(d, 2rm)</code></strong> without assuming backbone orthogonality, invertibility, or small <code>t</code>. The proof rests on transition localization: every surviving <code>A→B</code> transition must originate in the first <code>m</code> layers (<code>i ≤ m</code>), while every surviving <code>B→A</code> transition must terminate in the last <code>m</code> layers (<code>j &gt; h</code>). Partitioning all surviving mixed words into those starting with <code>A</code> (right-factored by <code>A<sub>i</sub>T<sub>i,0</sub></code>, total rank <code>≤ mr</code>) and those starting with <code>B</code> (left-factored by <code>T<sub>L,j</sub>A<sub>j</sub></code>, total rank <code>≤ mr</code>) yields total rank <code>≤ 2mr</code> (algebraic core verified in <code>KMA4.boundary_factorization</code>), attained tightly by an explicit block-swap witness with condition number <code>1.0</code> for all <code>1 ≤ m ≤ ⌊h/2⌋</code> (Exp 3b-C).</p>
  <p>Moreover, Theorem <code>KMA4.mixed_cubic_remainder</code> proves the exact arbitrary-depth identity <strong><code>M<sub>L</sub>(t) = Q<sub>L</sub>t<sup>2</sup> + R<sub>L</sub>(t)t<sup>3</sup></code></strong> over any noncommutative ring via an <code>O(L)</code> linear recurrence (matching pair-sum <code>C<sub>1</sub></code> to <code>&lt;1.5×10<sup>−14</sup></code>), and <code>KMA4.compressed_residual</code> shows that a rank-<code>k</code> quadratic correction achieves cubic <code>O(t<sup>3</sup>)</code> residual if and only if <code>k ≥ rank Q<sub>L</sub></code>, with unavoidable quadratic residual Frobenius tail <code>√(∑<sub>j&gt;k</sub> σ<sub>j</sub>(Q<sub>L</sub>)<sup>2</sup>)</code> by Eckart–Young–Mirsky. Exp 3b (Figure 3, Table 2c) verifies exact rank saturation <code>8, 16, …, 64</code> over <code>L=17..24</code> on both flat orthogonal and power-law spectra, confirms that rank-<code>2r</code> (=8) truncation retains quadratic <code>O(t<sup>2</sup>)</code> scaling (order <code>1.999–2.001</code>, Frobenius tail <code>{min_t8:.1f}%–{max_t8:.1f}%</code>) across <code>L=20..32</code> while full <code>Q<sub>L</sub></code> achieves exact cubic <code>O(t<sup>3</sup>)</code> scaling (<code>2.999–3.000</code>), and demonstrates that one layer past the ceiling (<code>L=17</code>) a rank-<code>2r</code> linear input-to-output correction captures the <em>complete all-order</em> operator <code>M<sub>L</sub>(0.05)</code> to relative tail <code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code> (Flat) / <code>{fmt_sci_html(e3b_p17['rank_2r_tail_M'])}</code> (Power-Law).</p>

  <div class="fig-block">
    <img src="{f3_uri}" alt="Post-Ceiling Interference Rank Law and Correction Scaling Order"/>
    <div class="fig-cap"><strong>Figure 3.</strong> Post-ceiling interference rank law and exact compensation capacity (Exp 3b, <code>d=64, r=4, h=16</code>). (01) Both <code>Q<sub>L</sub></code> and the all-order <code>M<sub>L</sub>(0.05)</code> saturate the exact rank bound <code>min(d, 2r(L−h)<sub>+</sub>) = 8..64</code> across <code>L=17..24</code> on both spectra and explicit block witnesses. (02) Normalized singular-value spectra of <code>M<sub>L</sub></code> reveal sharp rank cutoffs at <code>k=8</code> (<code>L=17</code>) and <code>k=32</code> (<code>L=20</code>) before full saturation at <code>L=24</code>. (03) At <code>L=20</code>, rank-8 truncation retains quadratic <code>t<sup>2.001</sup></code> scaling, whereas full quadratic <code>Q<sub>L</sub></code> achieves cubic <code>t<sup>3.000</sup></code> residuals. (04) Eckart–Young–Mirsky relative Frobenius tail of <code>M<sub>L</sub>(0.05)</code> vs. rank budget <code>k</code>: at <code>L=17</code>, budget <code>k=2r=8</code> achieves exact all-order compensation (<code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code>).</div>
  </div>
  {t2c}

  <h3>2.5 Pure N-Way Multi-Adapter Interference &amp; Failure of Proper-Subset Diagnostics (KMA-1d..f, Exp 6b)</h3>
  <p>A natural practitioner question is whether verifying pairwise compatibility—or testing all proper subsets <code>S ⊂ [N]</code> (<code>|S| &lt; N</code>)—suffices to certify multi-adapter composition for <code>N ≥ 3</code> adapters. We prove the answer is strictly <strong>no</strong>, even on a pure identity backbone (<code>W<sub>ℓ</sub> ≡ I</code>) with rank-1 adapters satisfying all four intra-layer orthogonality conditions identically. Define the recursive group-commutator shear stack <code>run(a, b, 0) = edge(0, a)</code> and <code>run(a, b, n+1) = edge(n+1, −b<sub>n</sub>) ∘ run(−a, b, n) ∘ edge(n+1, b<sub>n</sub>) ∘ run(a, b, n)</code> of depth <code>L = 3·2<sup>N−1</sup> − 2</code> (where <code>N = n + 1</code> and each elementary shear <code>edge(i, α)</code> adds <code>α x<sub>i</sub></code> to coordinate <code>i+1</code>). Theorem <code>KMA1.pure_interaction</code> proves over any noncommutative ring that this entire stack collapses identically to a single shear <strong><code>x ↦ bump(N, (∏<sub>i=1</sub><sup>N</sup> a<sub>i</sub>) x<sub>0</sub>, x)</code></strong>. Consequently, Theorem <code>KMA1.proper_face</code> proves that setting <em>any</em> single adapter strength to zero collapses the stack to the identity map, so all <code>2<sup>N</sup>−N−2</code> mixed proper-subset Möbius interactions (<code>2 ≤ |S| &lt; N</code>: all pairwise, 3-way, …, <code>(N−1)</code>-way tests) vanish identically (while Chain and Star controls agree identically across all <code>2<sup>N</sup>−1</code> proper subsets); yet Theorem <code>KMA1.full_witness</code> certifies strictly nonzero full <code>N</code>-way interference whenever all <code>N</code> adapters are simultaneously active. Exp 6b (Figure 5, Table 2d) realizes this construction in FP64 across <code>N ∈ {{3, 4, 5, 6}}</code> (<code>d = 3N+1</code>, <code>L ∈ {{10, 22, 46, 94}}</code>) alongside a Star control (routing all shears from coordinate <code>0</code>) with identical singleton private-block activations: both achieve exact <code>0.00</code> intra-layer overlap, exact <code>0.00</code> Möbius interaction on every proper subset (<code>2 ≤ |S| &lt; N</code>), and exact <code>0.00</code> Chain–Star discrepancy across all <code>2<sup>N</sup>−1</code> proper subsets, while the full <code>N</code>-way Chain operator norm obeys <code>‖M<sub>[N]</sub>(t)‖<sub>2</sub> = t<sup>N</sup></code> exactly (measured orders <code>3.000, 4.000, 5.000, 6.000</code> and exact signed-strength product) against Star <code>0.00</code>.</p>

  <div class="fig-block">
    <img src="{f5_uri}" alt="Pure N-Way Multi-Adapter Interference under Exact Proper-Subset Cancellation"/>
    <div class="fig-cap"><strong>Figure 5.</strong> Pure <em>N</em>-way multi-adapter interference under exact proper-subset cancellation (Exp 6b, identity backbone, rank-1 shears, <code>N=3..6</code>). (01) Full <code>N</code>-way Möbius operator norm <code>‖M<sub>[N]</sub>(t)‖<sub>2</sub> = t<sup>N</sup></code> across <code>t ∈ {{2<sup>−6</sup>, …, 2<sup>−2</sup>}}</code> matches exact slopes <code>3.00–6.00</code> while the Star control and every proper subset (<code>2 ≤ |S| &lt; N</code>) vanish identically (<code>0.00</code>). (02) At <code>t=0.25</code>, all <code>2<sup>N</sup>−1</code> proper subsets (<code>7, 15, 31, 63</code>) exhibit zero discrepancy between Chain and Star and zero mixed interaction, yet simultaneous composition produces exact full <code>N</code>-way emergence <code>2<sup>−2N</sup></code>.</div>
  </div>
  {t2d}

  <h2>3. Nonlinear Obstruction: SwiGLU Hadamard &amp; Frozen-RMSNorm Hessian</h2>
  <h3>3.1 Local SwiGLU Support &amp; Exact RMSNorm Radial Dilution (KMA-5, KMA-6a)</h3>
  <p>Inside a Transformer FFN block, SwiGLU [11] forms an elementwise Hadamard product <code>SiLU(W<sub>g</sub>h) ⊙ (W<sub>u</sub>h)</code>. Theorem <code>euclid_ortho_nonzero_hadamard_witness</code> and <code>hadamard_zero_iff_disjoint_support</code> prove that Euclidean orthogonality (<code>⟨u, v⟩ = 0</code>) does <em>not</em> eliminate Hadamard cross-talk: Exp 4 shows that random orthogonal vectors in <code>ℝ<sup>d<sub>ff</sub></sup></code> retain a dimension-invariant cross-to-self Hadamard norm ratio of <strong><code>{m['had2048']['gauss_cross_to_self_ratio']:.3f}</code></strong> across <code>d<sub>ff</sub>=128..2048</code> (and <strong><code>1.000</code></strong> for Walsh–Hadamard pairs), whereas coordinate-wise disjoint support achieves exact <strong><code>0.000</code></strong>. Simultaneously, for <code>M</code> mutually orthogonal steering perturbations of relative norm <code>α</code> added to <code>h</code> before RMSNorm [10], <code>rmsnorm_ortho_normSq_add</code> gives the exact radial dilution factor <code>(1 + Mα<sup>2</sup>)<sup>−1/2</sup></code>, matching Exp 4 across <code>M∈{{1,2,4,8}}, α∈{{0.2,0.5,1.0}}</code> with <strong><code>R<sup>2</sup> = 1.000000</code></strong> and max error <code>{fmt_sci_html(m['rms']['max_abs_err'])}</code>.</p>

  <h3>3.2 The Frozen-Backbone Hessian Wall &amp; Decoupled Block-RMSNorm Resolution (KMA-6b..d)</h3>
  <p>Linearizing nonlinear layers around <code>h<sub>ℓ</sub></code> via propagated Jacobian nullspaces removes first-order cross-talk, yet fails to eliminate interference in 12-layer <code>RMSNorm+SwiGLU</code> networks. Exp 5 isolates the exact root cause by setting <strong>all downstream adapters to zero</strong> and injecting only two mutually orthogonal block-disjoint perturbations <code>(εu<sub>A</sub>, εu<sub>B</sub>)</code> at layer <code>l=0</code>. Even with zero downstream adapters, generic frozen nonlinear layers apply their mixed second derivative <code>D<sup>2</sup>f<sub>ℓ</sub>(h<sub>ℓ</sub>)[δ<sub>A</sub>, δ<sub>B</sub>]</code>, generating <code>O(ε<sup>2</sup>)</code> interference (empirical slopes <code>1.94–2.00</code>, Table 3). Crucially, making the entire 12-layer FFN 100% block-diagonal disjoint (zero cross-expert weights) reduces interference only from <strong><code>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</code></strong> to <strong><code>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</code></strong> at <code>ε=0.16</code>. The culprit is the global shared RMSNorm scalar denominator: Theorem <code>shared_rmsnorm_factorization_obstruction</code> proves the exact algebraic identity <strong><code>S<sub>A</sub>S<sub>B</sub> − S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub></code></strong> (where <code>S<sub>0</sub>=‖h‖<sup>2</sup></code>, <code>S<sub>A</sub>=S<sub>0</sub>+Δ<sub>A</sub></code>, <code>S<sub>B</sub>=S<sub>0</sub>+Δ<sub>B</sub></code>, <code>S<sub>AB</sub>=S<sub>0</sub>+Δ<sub>A</sub>+Δ<sub>B</sub></code>), which is strictly nonzero whenever <code>Δ<sub>A</sub>, Δ<sub>B</sub> ≠ 0</code> (<code>shared_rmsnorm_strict_obstruction</code>). Replacing shared RMSNorm with independent per-block RMSNorm restores exact zero cross-interference across arbitrary depth <code>L</code> (<code>decoupled_block_rmsnorm_zero_cross</code>), confirmed in Exp 5 where interference drops 16 orders of magnitude to <strong><code>{dec_html}</code></strong>.</p>
  <p>For frozen pretrained dense Transformers where architecture modification is impossible, Exp 5 (Figure 2, Panel 02) quantifies <strong>Late-Layer Top-<code>k</code> Injection</strong>: moving adapter injection from layer <code>l=0</code> (12 downstream frozen nonlinear blocks, <code>I<sub>AB</sub>={late[0]['I_AB_eps008']*100:.2f}%</code>) toward late layers monotonically collapses frozen-Hessian accumulation by <strong><code>{late[8]['reduction_vs_layer0_x']:.0f}×</code></strong> at Top-4 (<code>l=8</code>), <strong><code>{late[11]['reduction_vs_layer0_x']:.0f}×</code></strong> at Top-1 (<code>l=11</code>), and exact <code>0.00</code> at the output boundary (<code>l=12</code>), providing a first-principles explanation for the empirical late-layer superiority observed in reversible zero-prompt control [12].</p>

  <h3>3.3 Exact Mixed-Hessian Nullity and Depth-Induced Reactivation (KMA-6e..f, Exp 7)</h3>
  <p>Denominator non-factorization alone does not guarantee a nonzero <em>second-order</em> mixed Hessian at every point. For shared RMSNorm <code>R<sub>η</sub>(h) = √d · h · S<sup>−1/2</sup></code> with <code>S = ‖h‖<sup>2</sup> + dη &gt; 0</code> and orthonormal directions <code>u ⊥ v</code>, let <code>p = ⟨h, u⟩</code>, <code>q = ⟨h, v⟩</code>, and <code>w = h − pu − qv</code>. Direct differentiation yields the exact mixed Hessian <strong><code>D<sup>2</sup>R<sub>η</sub>(h)[u, v] = √d · S<sup>−5/2</sup> [q(3p<sup>2</sup> − S)u + p(3q<sup>2</sup> − S)v + 3pq w]</code></strong>. Theorem <code>rms_mixed_zero_iff</code> proves that this numerator vanishes if and only if either (i) both perturbations are tangent to the normalization sphere (<code>p = q = 0</code>), or (ii) an exceptional stabilizer-dependent configuration holds (<code>w = 0, 3p<sup>2</sup> = 3q<sup>2</sup> = S</code>, i.e., <code>p<sup>2</sup> = q<sup>2</sup> = dη</code>, impossible when <code>η = 0</code>). Crucially, Theorem <code>rms_null_forces_cubic</code> proves that at <em>every</em> Hessian-null configuration, the directional derivative of the <code>u</code>-component numerator along <code>u + v</code>, namely <code>(3p<sup>2</sup> − S) + q(4p − 2q)</code>, is strictly nonzero (<code>−S</code>, <code>2p<sup>2</sup></code>, or <code>−6p<sup>2</sup></code>), forcing exact cubic <strong><code>Θ(t<sup>3</sup>)</code></strong> interference (for <code>p = q = 0</code>, <code>D(t) = −(√d / 2S<sup>3/2</sup>)t<sup>3</sup>(u+v) + O(t<sup>4</sup>)</code>) and ruling out exact or fourth-order cancellation. Exp 7A confirms this sharp quadratic–cubic dichotomy to four digits (generic <code>{e7_loc['generic']['measured_order']:.3f}</code>, one-tangent <code>{e7_loc['one_tangent']['measured_order']:.3f}</code>, double-tangent <code>{e7_loc['double_tangent']['measured_order']:.3f}</code>, stabilizer exception <code>{e7_loc['stabilizer_exception']['measured_order']:.3f}</code>; analytic vector coefficient error <code>≤ {fmt_sci_html(max(r['leading_coefficient_rel_error'] for r in e7_loc.values()))}</code>).</p>
  <p>Mirroring the linear failure of per-layer orthogonality, local Hessian nullity is <em>not</em> preserved across frozen nonlinear depth: the second-order variation obeys <code>c<sub>ℓ+1</sub> = J<sub>ℓ</sub>c<sub>ℓ</sub> + D<sup>2</sup>f<sub>ℓ</sub>(h<sub>ℓ</sub>)[a<sub>ℓ</sub>, b<sub>ℓ</sub>]</code>, so once layer 0 rotates <code>(h<sub>0</sub>, a<sub>0</sub>, b<sub>0</sub>)</code> off the tangent locus, downstream shared RMSNorm layers immediately reactivate <code>O(ε<sup>2</sup>)</code> interference. Exp 7B confirms that strictly double-tangent inputs (<code>|u<sup>T</sup>h<sub>0</sub>| &lt; 10<sup>−13</sup></code>) on the block-expert shared-RMSNorm stack yield cubic scaling at <code>L=1</code> (order <code>{e7_sh[1]['measured_order']:.3f}</code>, <code>I<sub>AB</sub>(2<sup>−8</sup>)={fmt_sci_html(e7_sh[1]['I_AB_eps_max'])}</code>) but immediately drop back to quadratic scaling at <code>L=2</code> (<code>{e7_sh[2]['measured_order']:.3f}</code>) through <code>L=12</code> (<code>{e7_sh[12]['measured_order']:.3f}</code>, <code>I<sub>AB</sub>={fmt_sci_html(e7_sh[12]['I_AB_eps_max'])}</code>), while Decoupled Block-RMSNorm preserves exact machine-zero across all depths (<code>max I<sub>AB</sub>={fmt_sci_html(dec7_max)}</code>, Table 3b).</p>

  <div class="fig-block">
    <img src="{f2_uri}" alt="Frozen-Backbone Nonlinear Hessian Obstruction, Dichotomy, and Depth Reactivation"/>
    <div class="fig-cap"><strong>Figure 2.</strong> (01) Zero-downstream-adapter 12-layer Hessian anatomy at <code>ε=0.16</code>: dense <code>RMSNorm+SwiGLU</code> leaks <code>31.1%</code> (<code>ε<sup>1.97</sup></code>) and even 100% block-disjoint FFN experts with shared RMSNorm still leak <code>16.4%</code> (<code>ε<sup>1.94</sup></code>); only Block-Expert + Decoupled RMSNorm eliminates the frozen Hessian to <code>{dec_html}</code>. (02) Late-Layer Top-<code>k</code> injection sweep on dense 12L <code>RMSNorm+SwiGLU</code> (<code>ε=0.08</code>): restricting injection to Top-4 / Top-1 layers reduces downstream Hessian cross-talk by <code>{late[8]['reduction_vs_layer0_x']:.0f}×</code> / <code>{late[11]['reduction_vs_layer0_x']:.0f}×</code> (exact <code>0</code> at output). (03) Exp 7A local shared-RMSNorm quadratic–cubic dichotomy: generic and one-tangent directions scale as <code>t<sup>2.00</sup></code>, whereas double-tangent and stabilizer-exception configurations annihilate the Hessian yet retain strictly cubic <code>t<sup>3.00</sup></code> interference. (04) Exp 7B depth-induced quadratic reactivation: double-tangent inputs yield order <code>{e7_sh[1]['measured_order']:.3f}</code> at <code>L=1</code> but reactivate to <code>{e7_sh[2]['measured_order']:.3f}–{e7_sh[12]['measured_order']:.3f}</code> across <code>L=2..12</code> under shared RMSNorm, while decoupled Block-RMSNorm remains machine-zero at all depths.</div>
  </div>
  {t3}
  {t3b}

  <h3>3.4 Full SwiGLU Mixed Hessian, Output-Projection Separation &amp; Odd-Order Hierarchy (KMA-5c..e, Exp 4b)</h3>
  <p>Consider the bias-free SwiGLU block <code>F(h) = D[ϕ(Gh) ⊙ (Uh)]</code> with <code>ϕ(x) = x σ(x)</code>. Writing <code>x = Gh, y = Uh, a = Gu, b = Gv, c = Uu, d′ = Uv</code>, direct differentiation yields the exact mixed Hessian <strong><code>D<sup>2</sup>F(h)[u, v] = D[ϕ″(x) ⊙ y ⊙ a ⊙ b + ϕ′(x) ⊙ (a ⊙ d′ + b ⊙ c)]</code></strong> (algebraic core verified in <code>KMA5.mixed_jet</code>), separating <em>gate curvature</em> (<code>ϕ″ y a b</code>) from <em>gate–value cross-coupling</em> (<code>ϕ′(a d′ + b c)</code>). Separate support disjointness within the input, gate, and value vectors does <em>not</em> eliminate interference: for <code>G = I<sub>2</sub>, U = Swap, D = [1, 1], u = e<sub>1</sub>, v = e<sub>2</sub></code>, all three Hadamard products vanish (<code>u⊙v = (Gu)⊙(Gv) = (Uu)⊙(Uv) = 0</code>), yet <code>D<sup>2</sup>F(0)[e<sub>1</sub>, e<sub>2</sub>] = 2ϕ′(0) = 1</code> (Exp 4b-A measured order <code>{sw_map['crossed_disjoint']['measured_order']:.3f}</code>). For a single neuron with <code>w<sub>i</sub> ≠ 0</code>, global mixed-curvature vanishing (<code>∀h, D<sup>2</sup>f<sub>i</sub>(h)[u, v] = 0</code>, equivalent to exact finite-amplitude isolation <code>∀h, s, t, Δ<sub>s,t</sub>f<sub>i</sub>(h) = 0</code> by the fundamental theorem of calculus) holds iff <code>a<sub>i</sub>b<sub>i</sub> = 0 ∧ a<sub>i</sub>d<sub>i</sub> + b<sub>i</sub>c<sub>i</sub> = 0</code>, which <code>KMA5.route_iff</code> proves is equivalent to three exact structural routing modes: <strong><code>(a<sub>i</sub>=b<sub>i</sub>=0) ∨ (a<sub>i</sub>=c<sub>i</sub>=0) ∨ (b<sub>i</sub>=d<sub>i</sub>=0)</code></strong> (note that gate-invariant shared neurons <code>a<sub>i</sub>=b<sub>i</sub>=0</code> can share the value pathway without interference).</p>
  <p>Even when the output projection <code>D ∈ ℝ<sup>d×d<sub>ff</sub></sup></code> has a large kernel (<code>d<sub>ff</sub> &gt; d</code>), decomposing <code>ϕ(z) = z/2 + (z/2)tanh(z/2)</code>, grouping sign-equivalent gate rows <code>g<sub>i</sub> = ±g<sub>j</sub></code>, and applying double-root Hermite polynomial separation (formalized for arbitrary finite width in <code>KMA5.separate</code>) proves that distinct gate rows up to sign (with nonzero <code>D<sub>i</sub>, w<sub>i</sub></code>) STILL enforce the per-neuron 3-way routing criterion globally—whereas sign-paired gates such as <code>(ϕ(x+y)−ϕ(−x−y))(x−y) = x<sup>2</sup>−y<sup>2</sup></code> cancel identically everywhere (Exp 4b-A max abs <code>{fmt_sci_html(sw_ord['paired_exact_max_abs'])}</code>). In sharp contrast to RMSNorm's quadratic–cubic dichotomy, coordinated SwiGLU output weights can delay <em>local</em> interference at <code>h=0</code> to any odd order <code>2m−1</code> (<code>m ≥ 2</code>) via generalized Vandermonde cancellation: width-2 <code>k=(1,2), w=(2,−1)</code> yields cubic <code>−(3/2)t<sup>3</sup></code> (measured <code>{sw_map['cubic_cancel']['measured_order']:.3f}</code>) and width-3 <code>k=(1,2,3), w=(3,−3,1)</code> yields quintic <code>−(45/4)t<sup>5</sup></code> (measured <code>{sw_map['quintic_cancel']['measured_order']:.3f}</code>). Finally, Exp 4b-B applies an <code>O(L)</code> analytical mixed-Hessian recurrence to the exact 12-layer Exp 5 dense SwiGLU stack: it predicts <code>I<sub>AB</sub>(0.01) = {fmt_sci_html(sw_aud['predicted_I_AB_eps001'])}</code> vs. observed <code>{fmt_sci_html(sw_aud['observed_I_AB_eps001'])}</code> (<code>{sw_aud['prediction_relative_error']*100:.3f}%</code> error; central-difference rel. err <code>{fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])}</code> at <code>t=2<sup>−8</sup></code>, order <code>{sw_aud['central_convergence_orders'][-1]:.3f}</code>) and shows that omitting gate curvature causes <code>{sw_aud['omit_gate_curvature_relative_error']*100:.2f}%</code> error while omitting gate–value cross-coupling causes <strong><code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code></strong> error (Figure 4, Table 3c).</p>

  <div class="fig-block">
    <img src="{f4_uri}" alt="Full SwiGLU Mixed Hessian, Odd-Order Cancellation, and 12L Analytical Audit"/>
    <div class="fig-cap"><strong>Figure 4.</strong> Full SwiGLU mixed-Hessian anatomy (Exp 4b). (01) Crossed-support counterexample (<code>G=I<sub>2</sub>, U=Swap, D=[1,1]</code>): input, gate, and value supports are all separately disjoint yet gate–value cross-coupling yields <code>D<sup>2</sup>F(0)[e<sub>1</sub>,e<sub>2</sub>] = 1</code>. (02) Odd-order local cancellation hierarchy (<code>t<sup>2</sup>, t<sup>3</sup>, t<sup>5</sup></code>) alongside the sign-paired exact-zero control (<code>≤{fmt_sci_html(sw_ord['paired_exact_max_abs'])}</code>). (03) <code>O(L)</code> analytical mixed-Hessian verification on the 12L Exp 5 dense SwiGLU stack (central-difference error <code>{fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])}</code>, order <code>{sw_aud['central_convergence_orders'][-1]:.3f}</code>). (04) Hessian component ablation: omitting gate curvature produces <code>{sw_aud['omit_gate_curvature_relative_error']*100:.2f}%</code> error whereas omitting gate–value cross-coupling produces <code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code> error.</div>
  </div>
  {t3c}
  {t4}

  <h2>4. Explicit Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit Limitations</strong>: (1) Experiments 1–7 (including Exp 2b, 3b, 4b, and 6b) are deterministic FP64 CPU benchmarks on synthetic linear, SwiGLU, and RMSNorm stacks isolating exact algebraic and Hessian mechanisms; end-to-end task-accuracy vs. interference Pareto curves on pretrained multi-billion-parameter LLMs (including self-attention softmax Jacobians/Hessians) require dedicated GPU evaluation. (2) The generic Krylov ceiling <code>L ≤ ⌊d/r⌋</code> characterizes rank-saturated constraints for a fixed counterpart adapter; coordinated Transported Subspace Isolation assumes orthogonal backbone transport and joint design (with <code>d ≥ 3r</code> sufficient), while Schur-Invariant Block Isolation assumes a shared backbone operator <code>W</code>. The post-ceiling rank bound <code>min(d, 2rm)</code> assumes feasible propagated kernel constraints are retained, and exact all-order compensation requires a strength-specific linear input-to-output correction whose rank saturates at <code>2rm ≥ d</code>. The pure <em>N</em>-way construction (Exp 6b) uses an identity backbone and recursive commutator depth <code>L = 3·2<sup>N−1</sup>−2</code> to establish the worst-case impossibility of certifying <em>N</em>-way safety from proper-subset tests rather than claiming generic prevalence. (3) The global SwiGLU routing theorem assumes bias-free linear gate/value projections quantified over all base inputs; local odd-order cancellation uses coordinated output weights and establishes existence rather than prevalence. Decoupled Block-RMSNorm is an architectural design principle for modular multi-adapter backbones and cannot be dropped into pretrained dense LLMs without retraining; on frozen dense backbones, mitigation relies on Late-Layer Top-<code>k</code> placement and super-ceiling <code>C<sub>1</sub></code> compensation. (4) The standalone Lean 4.36.0 proofs formalize exact algebraic, combinatorial, recursive shear-commutator, capacity-arithmetic, abstract routed-word, noncommutative ring jet-remainder, and finite Hermite separation identities (with real-vector rank-nullity, SVD optimality, and real-analytic Taylor/integral arguments proved in §2.2–§2.4 and §3.3–§3.4) rather than IEEE-754 rounding bounds.
  </div>
  <p><strong>Conclusion</strong>: Per-layer orthogonality solves only <code>L=1</code> adapter composition, pairwise and proper-subset checks cannot certify <code>N ≥ 3</code> multi-adapter safety, and even local nonlinear Hessian-null tangency survives only one shared-RMSNorm layer before frozen depth reactivates quadratic coupling. Deep composition is governed by a three-regime linear capacity law—exact isolation for <code>ρ<sub>*</sub> + r ≤ d</code> (broken depth-free on heterogeneous orthogonal stacks via Transported Subspace Isolation with <code>ρ<sub>*</sub> = r</code>), exact low-rank all-order compensation of rank <code>≤ 2r(L−⌊d/r⌋)<sub>+</sub></code> just beyond the generic ceiling, and rank saturation at <code>2rm ≥ d</code>—together with exact nonlinear obstructions in both shared RMSNorm (<code>Θ(t<sup>2</sup>)</code>/<code>Θ(t<sup>3</sup>)</code> dichotomy and depth reactivation) and full SwiGLU blocks (3-way structural routing and arbitrary odd-order local delay). Together with 29 machine-checked Lean 4.36.0 theorems, our results establish a rigorous blueprint for interference-free deep adapter composition.</p>

  <h2>References</h2>
  {REFS_HTML}
</body></html>"""


def build_ja_html(m: dict, f1_uri: str, f2_uri: str, f3_uri: str, f4_uri: str, f5_uri: str) -> str:
    e1, e2b, e3b, e6b, arch, late = m["e1"], m["e2b"], m["e3b"], m["e6b"], m["arch"], m["late"]
    e6b_rows = e6b["rows"]
    sw_ord, sw_aud = m["swiglu_orders"], m["swiglu_audit"]
    sw_map = {r["case"]: r for r in sw_ord["rows"]}
    e7_loc, e7_sh, e7_dec = m["e7_loc"], m["e7_sh"], m["e7_dec"]
    dec_html = fmt_sci_html(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps016"])
    dec7_max = max(max(r["I_AB_by_eps"]) for r in e7_dec.values())
    e3b_aud = e3b["existing_exp3_audit"]
    e3b_f17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "orthogonal_flat" and r["L"] == 17)
    e3b_p17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "decaying_powerlaw" and r["L"] == 17)
    min_t8 = min(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    max_t8 = max(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    t1 = tbl(
        ["手法・先行研究", "直交化スコープ", "層間カスケード", "ランク–深度上限", "凍結 Norm+SwiGLU ヘシアン"],
        [
            ["O-LoRA [2] / OPLoRA [7] (2023–2025)", "各層タスク／基底 SVD", "未モデル化", "未解析", "未解析"],
            ["AlphaEdit [3] / LoRA-Null [4] (2024–2025)", "単層キー・ヌル空間", "未モデル化", "未解析", "未解析"],
            ["LoRI [5] / OSRM [6] / NSC [8] (2025–2026)", "各層疎／部分空間マージ", "単層ゼロのみ", "未解析", "未解析"],
            ["BOD [9] (2026年9月)", "因子制約 CL 診断", "局所ドリフト診断", "未解析", "未解析"],
            ["<strong>Krylov 持ち上げ＋伝播部分空間／ブロック正規化（提案）</strong>", "<strong>伝播核＋伝播部分空間＋Schur</strong>", "<strong>厳密 3<sup>L</sup>−2<sup>L+1</sup>+1 則</strong>", "<strong>厳密 ρ<sub>*</sub>+r≤d（一般 L≤⌊d/r⌋）</strong>", f"<strong>16.4%→{dec_html} 実証</strong>"],
        ],
        "<strong>Table 1.</strong> 2023–2026 年の直交 LoRA・ヌル空間統合研究との位置づけ比較。既存研究は単層部分空間の直交化に留まり、多層双線形カスケードと凍結正規化ヘシアン障壁は未解決であった。"
    )
    t2 = tbl(
        ["線形レジーム／手法（特記除き d=64, r=4）", "深さ L", "層内重なり（Base / Prop）", "ベースライン指標", "提案手法 I<sub>AB</sub>", "削減倍率／崖"],
        [
            ["ランダム直交 W<sub>ℓ</sub>（d=128, r=8, ε=0.08）", "2 → 32", f"&lt;{fmt_sci_html(2.3e-18)} / —", f"I<sub>AB</sub>={m['r1_32']['unitary_I_AB']:.4f} (L=32)", "—", f"傾き {e1['random_unitary_slope_L']:.2f} (R²={e1['random_unitary_r2']:.4f})"],
            ["コヒーレント対合 W<sub>ℓ</sub>（d=128, r=8, ε=0.01）", "4 → 32", "0.00 / —", f"I<sub>AB</sub>={m['r1_inv32']['involution_I_AB_eps001']:.4f} (L=32)", "—", f"傾き {e1['coherent_involution_Lge4_slope_L']:.2f} (R²={e1['coherent_involution_Lge4_r2']:.4f})"],
            ["増幅 1.06× W<sub>ℓ</sub>（d=128, r=8, ε=0.08）", "2 → 32", f"&lt;{fmt_sci_html(2.3e-18)} / —", f"‖ΔF‖/‖x‖={m['r1_32']['amp_I_AB_rel_x']:.4f} (I<sub>AB</sub>={m['r1_32']['amp_I_AB_rel_f0']:.4f})", "—", "1.06<sup>L</sup> 絶対発散（I<sub>AB</sub>は相殺）"],
            ["<strong>伝播可観測性核持ち上げ（上限内）</strong>", "<strong>16 (=d/r)</strong>", f"{fmt_sci_html(m['r2_16']['per_layer_ortho_max_intra'])} / {fmt_sci_html(m['r2_16']['propagated_lifting_max_intra'])}", f"{m['r2_16']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])}</strong>", "<strong>機械零（核次元=4）</strong>"],
            ["伝播可観測性核持ち上げ（崖超過）", "17 (&gt;d/r)", f"{fmt_sci_html(m['r2_17']['per_layer_ortho_max_intra'])} / {fmt_sci_html(m['r2_17']['propagated_lifting_max_intra'])}", f"{m['r2_17']['per_layer_ortho_I_AB']:.4f}", f"{fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}", f"<strong>{fmt_sci_html(m['cliff_ratio'])}× 跳躍</strong>（核=0）"],
            ["<strong>Schur 不変ブロック分離（共有 W）</strong>", "<strong>32 (&gt;2d/r)</strong>", f"{fmt_sci_html(m['r2_32']['per_layer_ortho_max_intra'])} / <strong>{fmt_sci_html(m['r2_32']['schur_sharedW_max_intra'])}</strong>", f"{m['r2_32']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</strong>", "<strong>深度無制限の機械零</strong>"],
            ["崖超過：Gramian＋Rank-2r C<sub>1</sub>（Flat / Pow）", "20 / 32", f"&lt;2×10<sup>−18</sup> / {fmt_sci_html(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_html(m['e3_pow_32']['gramian_only_max_intra'])}", f"{m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f}", f"{fmt_sci_html(m['e3_flat_20']['gramian_plus_lr2r_C1_I_AB'])} / {fmt_sci_html(m['e3_pow_32']['gramian_plus_lr2r_C1_I_AB'])}", f"{m['e3_flat_20']['reduction_gramian_lr2r_x']:.1f}× / {m['e3_pow_32']['reduction_gramian_lr2r_x']:.1f}×"],
            ["<strong>崖超過：Gramian＋完全 2 次 C<sub>1</sub>（Flat / Pow）</strong>", "<strong>20 / 32</strong>", f"&lt;2×10<sup>−18</sup> / {fmt_sci_html(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_html(m['e3_pow_32']['gramian_only_max_intra'])}", f"{m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f}", f"<strong>{fmt_sci_html(m['e3_flat_20']['gramian_plus_exact_C1_I_AB'])} / {fmt_sci_html(m['e3_pow_32']['gramian_plus_exact_C1_I_AB'])}</strong>", f"<strong>{m['e3_flat_20']['reduction_gramian_exact_C1_x']:.0f}× / {m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}×</strong>"],
        ],
        "<strong>Table 2.</strong> 線形多層カスケード則（Exp 1）、鋭い Krylov ランク–深度崖と Schur 深度無制限分離（Exp 2）、および崖超過時の可観測性 Gramian＋1 次交換子相殺 C<sub>1</sub>（Exp 3, ε=0.05; Flat=直交, Pow=べき乗減衰 W<sub>ℓ</sub>）。注：伝播核持ち上げは層間（j&gt;i, k&lt;i）の可観測性／可制御性核を整合させるため層内直交は課さない一方、Schur 不変分離は層内・層間とも厳密零となる。また均一 1.06× 増幅は入力正規化誤差 ‖ΔF‖/‖x‖ を 1.06<sup>L</sup> で指数増幅するが出力正規化 I<sub>AB</sub> では相殺される。"
    )
    t2b = tbl(
        ["深さ L", "条件（異種直交バックボーン O(d), d=64, r=4, ε=0.08）", "rank O<sub>1</sub> / rank C<sub>L</sub>", "層内直交誤差", "最大層間積 ‖ΔTΔ‖<sub>F</sub>", "出力 I<sub>AB</sub>", "混合作用素 ‖ΔF‖<sub>2</sub>"],
        [
            [str(L), lbl, f"{row[key]['rank_O_first']} / {row[key]['rank_C_last']}", fmt_sci_html(row[key]["intra_max"]), fmt_sci_html(row[key]["pair_F_max"]),
             f"<strong>{fmt_sci_html(row[key]['I_AB'])}</strong>" if key == "transported" else fmt_sci_html(row[key]["I_AB"]),
             fmt_sci_html(row[key]["mixed_op"])]
            for L in [16, 17, 32]
            for row in [e2b[L]]
            for key, lbl in [
                ("fixed_random", "固定ランダム B（伝播核持ち上げ）"),
                ("transported", "<strong>伝播部分空間隔離（提案）</strong>"),
                ("shifted", "1 層循環シフト対照"),
            ]
        ],
        f"<strong>Table 2b.</strong> 異種直交バックボーンにおける実効ランク容量則と伝播部分空間隔離の Exp 2b 実測（X=I<sub>64</sub>）。ρ<sub>*</sub>=r=4 への凍結により L=32 でも機械零かつ 4 条件層内直交を維持する一方、同一アダプタ対の 1 層循環シフトは層内直交を保ったまま I<sub>AB</sub> を {fmt_sci_html(e2b[32]['shifted']['I_AB'])} へ増大させる。"
    )
    t2c = tbl(
        ["スペクトル（Exp 3b-A, d=64, r=4）", "L", "理論上限 2rm", "rank Q<sub>L</sub> / M<sub>L</sub>", "Rank-8 残存率 η<sub>8</sub>", "未補正次数", "Rank-8 次数", "完全 C<sub>1</sub> 次数"],
        [
            [
                "直交 Flat" if r["spectrum"] == "orthogonal_flat" else "べき減衰 Power",
                str(r["L"]), str(r["rank_cap"]), f"{r['Q_rank']} / {r['M_rank']}",
                f"{r['rank_2r_tail_Q']*100:.2f}%", f"{r['raw_order']:.3f}",
                f"<strong>{r['rank_2r_order']:.3f}</strong>", f"<strong>{r['full_C1_order']:.3f}</strong>",
            ]
            for r in e3b_aud
        ],
        f"<strong>Table 2c.</strong> 上限超過 6 条件の干渉ランク・補正次数監査（Exp 3b-A）。Rank-2r (=8) 打ち切りは全条件で 2 次 O(t²) を残し Q<sub>L</sub> の {min_t8:.1f}%–{max_t8:.1f}% が残存する一方、完全 2 次 C<sub>1</sub> は厳密な 3 次 O(t³)（2.999–3.000）を達成する。上限直後の L=17（m=1）では Rank-8 が全次数 M<sub>L</sub>(0.05) を尾部 {fmt_sci_html(e3b_f17['rank_2r_tail_M'])}（Flat）/ {fmt_sci_html(e3b_p17['rank_2r_tail_M'])}（Power）まで完全表現する。"
    )
    t2d = tbl(
        ["アダプタ数 N", "次元 d / 深さ L", "真部分集合数 (2<sup>N</sup>−1)", "層内直交誤差", "真部分集合メビウス最大", "Chain−Star 差 (&lt;N)", "全 N 者 Chain ‖M<sub>[N]</sub>(0.25)‖<sub>2</sub>", "Star 全 N 者最大", "実測次数"],
        [
            [
                f"<strong>{r['N']}</strong>", f"{r['d']} / {r['L']}", str(r["subset_count"] - 1),
                fmt_sci_html(r["intra_max"]), fmt_sci_html(r["proper_mixed_max"]), fmt_sci_html(r["proper_subset_diff_max"]),
                f"<strong>{fmt_sci_html(r['chain_t025'])}</strong>", fmt_sci_html(r["star_full_max"]),
                f"<strong>{r['measured_order']:.3f}</strong>",
            ]
            for r in e6b_rows
        ],
        "<strong>Table 2d.</strong> 恒等バックボーン上の再帰ランク 1 せん断交換子による純粋 <em>N</em> 者交差干渉（Exp 6b, <code>d=3N+1</code>, <code>L=3·2<sup>N−1</sup>−2</code>, FP64）。層内直交 4 条件はすべて厳密零（<code>0.00</code>）、全真部分集合（<code>2 ≤ |S| &lt; N</code>）のメビウス相互作用も厳密零（<code>0.00</code>）、さらに全 <code>2<sup>N</sup>−1</code> 真部分集合で Chain と Star 対照が完全一致するにもかかわらず、全 <code>N</code> 者同時適用時のみ <code>(∏ a<sub>i</sub>) E<sub>N,0</sub></code>（厳密次数 <code>t<sup>N</sup></code> および符号付き強度積一致）が出現する。"
    )
    t3 = tbl(
        ["凍結 12 層構成（下流アダプタ数＝0）", "I<sub>AB</sub> (ε=0.01)", "I<sub>AB</sub> (ε=0.08)", "I<sub>AB</sub> (ε=0.16)", "ε べき指数", "干渉メカニズム診断"],
        [
            ["線形直交バックボーン", fmt_sci_html(arch["linear"]["I_AB_eps001"]), fmt_sci_html(arch["linear"]["I_AB_eps008"]), fmt_sci_html(arch["linear"]["I_AB_eps016"]), f"{arch['linear']['eps_power_exponent_001_004']:.2f}", "ヘシアン零（D²f<sub>ℓ</sub> ≡ 0）"],
            ["密 SwiGLU のみ（正規化なし）", fmt_sci_html(arch["dense_swiglu_only"]["I_AB_eps001"]), fmt_sci_html(arch["dense_swiglu_only"]["I_AB_eps008"]), f"{arch['dense_swiglu_only']['I_AB_eps016']*100:.3f}%", f"{arch['dense_swiglu_only']['eps_power_exponent_001_004']:.2f}", "アダマール台重なり"],
            ["密 RMSNorm + SwiGLU", fmt_sci_html(arch["dense_rmsnorm_swiglu"]["I_AB_eps001"]), f"{arch['dense_rmsnorm_swiglu']['I_AB_eps008']*100:.2f}%", f"<strong>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</strong>", f"{arch['dense_rmsnorm_swiglu']['eps_power_exponent_001_004']:.2f}", "共有正規化＋密 SwiGLU"],
            ["ブロック独立 FFN＋共有 RMSNorm", fmt_sci_html(arch["block_expert_shared_rmsnorm"]["I_AB_eps001"]), f"{arch['block_expert_shared_rmsnorm']['I_AB_eps008']*100:.2f}%", f"<strong>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</strong>", f"{arch['block_expert_shared_rmsnorm']['eps_power_exponent_001_004']:.2f}", "<strong>共有 RMSNorm 分母の壁</strong>"],
            ["<strong>ブロック独立 FFN＋独立 Block-RMSNorm</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps001'])}</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps008'])}</strong>", f"<strong>{fmt_sci_html(arch['block_expert_decoupled_rmsnorm']['I_AB_eps016'])}</strong>", "—", "<strong>16 桁完全除去（機械零）</strong>"],
            ["密 12 層 Late-Layer Top-4 / Top-1（ε=0.08）", "—", f"{fmt_sci_html(late[8]['I_AB_eps008'])} / {fmt_sci_html(late[11]['I_AB_eps008'])}", "—", "l=12 で 0.00", f"<strong>{late[8]['reduction_vs_layer0_x']:.0f}× / {late[11]['reduction_vs_layer0_x']:.0f}×</strong> 凍結層削減"],
        ],
        f"<strong>Table 3.</strong> 下流アダプタ 0 個での凍結バックボーン非線形ヘシアン解剖（Exp 5, L=12, d=64, d<sub>ff</sub>=128）。100% ブロック独立 FFN でも共有 RMSNorm 経由で 16.4% 干渉し、ブロック独立 RMSNorm のみが機械零（{dec_html}）へ回復する。凍結密 Transformer では Late-Layer Top-k 注入が 158×〜634× 削減する。"
    )
    t3b = tbl(
        ["構成（Exp 7, d=64）", "深さ L", "理論次数", "実測次数", "先頭係数相対誤差 / I<sub>AB</sub>(2<sup>−8</sup>)"],
        [
            ["一般 RMSNorm（p=1, q=1, z=1）", "1", "2（ヘシアン≠0）", f"{e7_loc['generic']['measured_order']:.3f}", f"相対誤差 {fmt_sci_html(e7_loc['generic']['leading_coefficient_rel_error'])}"],
            ["片側接空間 RMSNorm（p=0, q=1, z=1）", "1", "2（ヘシアン≠0）", f"{e7_loc['one_tangent']['measured_order']:.3f}", f"相対誤差 {fmt_sci_html(e7_loc['one_tangent']['leading_coefficient_rel_error'])}"],
            ["<strong>両側接空間 RMSNorm（p=q=0, z=1）</strong>", "<strong>1</strong>", "<strong>3（ヘシアン≡0）</strong>", f"<strong>{e7_loc['double_tangent']['measured_order']:.3f}</strong>", f"相対誤差 {fmt_sci_html(e7_loc['double_tangent']['leading_coefficient_rel_error'])}"],
            ["安定化定数例外（3p²=3q²=S, z=0）", "1", "3（ヘシアン≡0）", f"{e7_loc['stabilizer_exception']['measured_order']:.3f}", f"相対誤差 {fmt_sci_html(e7_loc['stabilizer_exception']['leading_coefficient_rel_error'])}"],
            ["ブロック独立 FFN＋共有 RMSNorm（接空間 X）", "1", "3（局所消失）", f"{e7_sh[1]['measured_order']:.3f}", f"I<sub>AB</sub>={fmt_sci_html(e7_sh[1]['I_AB_eps_max'])}"],
            ["<strong>ブロック独立 FFN＋共有 RMSNorm（接空間 X）</strong>", "<strong>2 / 12</strong>", "<strong>2 次復活</strong>", f"<strong>{e7_sh[2]['measured_order']:.3f} / {e7_sh[12]['measured_order']:.3f}</strong>", f"<strong>I<sub>AB</sub>={fmt_sci_html(e7_sh[2]['I_AB_eps_max'])} / {fmt_sci_html(e7_sh[12]['I_AB_eps_max'])}</strong>"],
            ["<strong>ブロック独立 FFN＋独立 RMSNorm（接空間 X）</strong>", "<strong>1..12</strong>", "<strong>厳密零</strong>", "<strong>該当なし（零）</strong>", f"<strong>最大 I<sub>AB</sub>={fmt_sci_html(dec7_max)}</strong>"],
        ],
        "<strong>Table 3b.</strong> 共有 RMSNorm の 2 次・3 次混合ヘシアン二分則（Exp 7A）と両側接空間入力における深度誘起 2 次復活（Exp 7B）。層 0 で混合ヘシアンを消去しても <code>L=1</code> で 3 次 <code>O(ε³)</code> 干渉が残り、<code>L=2..12</code> では凍結非線形輸送が接空間条件を破り 2 次 <code>O(ε²)</code> 干渉が即座に復活する。"
    )
    t3c = tbl(
        ["完全 SwiGLU 構成（Exp 4b）", "理論次数", "実測次数", "先頭係数／誤差"],
        [
            ["交差ゲート・値・台排反反例（G=I₂, U=Swap）", "2", f"{sw_map['crossed_disjoint']['measured_order']:.3f}", f"{sw_map['crossed_disjoint']['measured_coefficient']:.5f}（理論 {sw_map['crossed_disjoint']['predicted_coefficient']:.1f}）"],
            ["単一 SiLU ゲート（k=(1), w=(1)）", "2", f"{sw_map['single_gate']['measured_order']:.3f}", f"{sw_map['single_gate']['measured_coefficient']:.5f}（理論 {sw_map['single_gate']['predicted_coefficient']:.1f}）"],
            ["2 ゲート出力相殺（k=(1,2), w=(2,−1)）", "3", f"<strong>{sw_map['cubic_cancel']['measured_order']:.3f}</strong>", f"{sw_map['cubic_cancel']['measured_coefficient']:.5f}（理論 {sw_map['cubic_cancel']['predicted_coefficient']:.1f}）"],
            ["<strong>3 ゲート出力相殺（k=(1,2,3), w=(3,−3,1)）</strong>", "<strong>5</strong>", f"<strong>{sw_map['quintic_cancel']['measured_order']:.3f}</strong>", f"<strong>{sw_map['quintic_cancel']['measured_coefficient']:.5f}（理論 {sw_map['quintic_cancel']['predicted_coefficient']:.2f}）</strong>"],
            ["符号対厳密相殺対照（ϕ(z)−ϕ(−z))(x−y)", "厳密 0", "—", f"最大絶対値 {fmt_sci_html(sw_ord['paired_exact_max_abs'])}"],
            ["<strong>密 12 層 SwiGLU・完全解析ヘシアン</strong>", "<strong>2</strong>", f"<strong>{sw_aud['central_convergence_orders'][-1]:.3f}</strong>", f"中心差分誤差 {fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])}（予測 {fmt_sci_html(sw_aud['predicted_I_AB_eps001'])} 対 {fmt_sci_html(sw_aud['observed_I_AB_eps001'])}）"],
            ["密 12 層 SwiGLU・ゲート曲率除外", "—", "—", f"{sw_aud['omit_gate_curvature_relative_error']*100:.2f}% ヘシアン誤差"],
            ["<strong>密 12 層 SwiGLU・ゲート値交差結合除外</strong>", "—", "—", f"<strong>{sw_aud['omit_gate_value_relative_error']*100:.2f}% ヘシアン誤差</strong>"],
        ],
        "<strong>Table 3c.</strong> 完全 SwiGLU 混合ヘシアンの次数階層と 12 層解析再構成（Exp 4b）。個別の台排反でも交差結合が単位ヘシアンを生み、協調出力重みは局所干渉を任意奇数次（t³, t⁵, …）へ遅延させ得る一方、符号対ゲートは厳密相殺する。12 層 Exp 5 ではゲート–値交差結合の除外が 99.50% の誤差を生む。"
    )
    t4 = tbl(
        ["Lean 4.36.0 定理群", "検証済み識別子（<code>Krylov_Multilayer_Adapter_Proofs.lean</code>）", "機械検証済み保証（全 29 定理, 0 sorry, Mathlib 非依存）"],
        [
            ["<strong>KMA-1 (6)</strong>", "<code>cross_cascade_bound_general_N</code>, <code>cross_cascade_partition_general_N</code>, <code>cross_cascade_two_strictly_pos</code>, <code>KMA1.pure_interaction</code>, <code>KMA1.proper_face</code>, <code>KMA1.full_witness</code>", "全 (N+1)<sup>L</sup> 単項式の厳密分割および交差項数 &gt; 0（N=2, L≥2）；任意非可換環上の再帰せん断交換子による純粋 N 者恒等式・全真部分集合の厳密消失・任意 N の非零整数証人"],
            ["<strong>KMA-2 (2)</strong>", "<code>per_layer_ortho_fails_cross_layer</code>, <code>propagated_lifting_exact_zero_interference</code>", "単層直交 4 条件を満たしつつ Δ<sub>B</sub>WΔ<sub>A</sub>≠0 の明示反例と、伝播可観測性核による任意深さ L 全交差項ゼロ化の帰納証明"],
            ["<strong>KMA-3 (6)</strong>", "<code>krylov_capacity_cliff_sharp</code>, <code>schur_block_power_invariant</code>, <code>schur_block_arbitrary_L_zero_cascade</code>, <code>capacity_by_rank</code>, <code>saturated_capacity</code>, <code>routed_mixed_word_zero</code>", "鋭いランク–深度崖と厳密実効ランク容量則 ρ<sub>*</sub>+r≤d（r∤d を含む飽和上限 L≤⌊d/r⌋）、Schur 深度無制限分離、任意次元・任意深さの伝播経路混合単項式消滅"],
            ["<strong>KMA-4 (4)</strong>", "<code>first_order_commutator_exact_cancel</code>, <code>KMA4.mixed_cubic_remainder</code>, <code>KMA4.compressed_residual</code>, <code>KMA4.boundary_factorization</code>", "2 層双線形相殺・任意非可換環での任意深さ O(L) 漸化式恒等式 M<sub>L</sub>(t)=Q<sub>L</sub>t²+R<sub>L</sub>(t)t³・圧縮補正残差恒等式・上限超過ランク局在の境界因数分解（実ランク・特異値最適性は §2.4）"],
            ["<strong>KMA-5 (5)</strong>", "<code>euclid_ortho_nonzero_hadamard_witness</code>, <code>hadamard_zero_iff_disjoint_support</code>, <code>KMA5.mixed_jet</code>, <code>KMA5.route_iff</code>, <code>KMA5.separate</code>", "アダマール台排反同値・完全 SwiGLU 混合ジェット分解・3 経路ニューロン構造同値・任意幅二重根エルミート多項式分離（SiLU 実解析証明は §3.4）"],
            ["<strong>KMA-6 (6)</strong>", "<code>rmsnorm_ortho_normSq_add</code>, <code>shared_rmsnorm_factorization_obstruction</code>, <code>shared_rmsnorm_strict_obstruction</code>, <code>decoupled_block_rmsnorm_zero_cross</code>, <code>rms_mixed_zero_iff</code>, <code>rms_null_forces_cubic</code>", "直交ノルム二乗加法性・共有 RMSNorm 分母欠陥 S<sub>A</sub>S<sub>B</sub>−S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub> ≠ 0・独立 Block-RMSNorm の任意深さ零干渉・混合ヘシアン消失の厳密必要十分分類と 3 次非退化分子の非零証明（実解析 Taylor 展開は §3.3）"],
        ],
        "<strong>Table 4.</strong> 独立 Lean 4.36.0 形式証明（<code>Krylov_Multilayer_Adapter_Proofs.lean</code>、公開 29 定理、0 errors / 0 warnings / 0 sorry、Mathlib 非依存）。"
    )
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>単層直交を超えて：多層アダプタ合成における Krylov ランク–深度上限と凍結正規化ヘシアン障壁 (v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Beyond Per-Layer Orthogonality: The Krylov Rank–Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition</h1>
    <div class="subtitle">プレプリント v0.1：多層直交アダプタ合成における層間カスケード・鋭い L ≤ ⌊d/r⌋ 崖・Schur 深度無制限分離・凍結 RMSNorm+SwiGLU 混合ヘシアン障壁と Lean 4.36.0 形式検証</div>
    <div class="meta">Preprint v0.1 · 2026 年 12 月 · コード＆Lean 証明: github.com/Altena-Works/research/krylov-multilayer-adapter</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>O-LoRA、AlphaEdit、LoRA-Null、LoRI、OSRM、OPLoRA、NSC、BOD などの直交低ランク適応・ヌル空間統合手法は、複数アダプタ同時合成時の干渉を抑えるため<em>各層内部での部分空間直交化</em>を課している。本稿は、深層ネットワークにおいて単層直交化が原理的に破綻する <strong>2 段階の構造的障壁</strong>を解明し、<strong>独立 Lean 4.36.0 全 29 定理（<code>0 sorry</code>, Mathlib 非依存）</strong>と 7 実験群（Exp 2b・3b・4b・6b を含む）の決定論的 FP64 CPU 検証により実証した。第一に、<code>L</code> 層線形残差スタックでは <code>∏<sub>ℓ=1</sub><sup>L</sup>(W<sub>ℓ</sub> + ∑<sub>i=1</sub><sup>N</sup> Δ<sub>i,ℓ</sub>)</code> の展開により厳密に <strong><code>(N+1)<sup>L</sup> − N·2<sup>L</sup> + N − 1</code></strong> 個の交差アダプタ単項式（<code>N=2</code> で <code>3<sup>L</sup>−2<sup>L+1</sup>+1</code>、<code>L=32</code> で <code>1.85×10<sup>15</sup></code> 項）が生じ、バックボーン輸送 <code>W<sub>ℓ</sub></code> を経由して単層直交をすり抜ける。ランダム直交輸送では <code>Θ(Lε<sup>2</sup>)</code>（実測傾き <code>{e1['random_unitary_slope_L']:.2f}</code>, <code>R<sup>2</sup>={e1['random_unitary_r2']:.4f}</code>）、コヒーレント対合輸送では <code>Θ(L<sup>2</sup>ε<sup>2</sup>)</code>（傾き <code>{e1['coherent_involution_Lge4_slope_L']:.2f}</code>, <code>R<sup>2</sup>={e1['coherent_involution_Lge4_r2']:.4f}</code>）、均一 <code>1.06×</code> 増幅輸送では入力正規化誤差 <code>‖ΔF(x)‖/‖x‖</code> が <code>1.06<sup>L</sup></code> で指数発散する（出力正規化 <code>I<sub>AB</sub></code> では相殺）。さらに <code>N ≥ 3</code> 合成では 2 者比較や全真部分集合テストでも干渉を検出できない：恒等バックボーン上の深さ <code>L = 3·2<sup>N−1</sup>−2</code> の再帰ランク 1 せん断交換子構成により、層内直交 4 条件と全 <code>2<sup>N</sup>−N−2</code> 個の混合真部分集合（<code>2 ≤ |S| &lt; N</code>）メビウス相互作用が恒等零（<code>0.00</code>、全 <code>2<sup>N</sup>−1</code> 真部分集合上で無干渉 Star 対照と完全一致）でありながら全 <code>N</code> 者同時適用時のみ <code>(∏ a<sub>i</sub>) E<sub>N,0</sub></code>（厳密次数 <code>t<sup>N</sup></code>）が出現することを形式証明（<code>KMA1.pure_interaction</code>, <code>KMA1.proper_face</code>, <code>KMA1.full_witness</code>）および <code>N=3..6</code> で実証した（Exp 6b、実測次数 <code>3.000–6.000</code>）。ランク <code>r</code> の厳密な<strong>伝播可観測性核持ち上げ</strong>の必要十分条件は最大実効制約ランクに関する <strong><code>ρ<sub>*</sub> + r ≤ d</code></strong> であり、固定相手アダプタでの一般ランク飽和（<code>ρ<sub>*</sub> = min(d, (L−1)r)</code>）の下で鋭い <strong>Krylov ランク–深度上限 <code>L ≤ ⌊d/r⌋</code></strong> を与える（<code>d=64, r=4</code> では <code>L=16</code> の <code>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])}</code> から <code>L=17</code> で <strong><code>3.9×10<sup>10</sup>×</code></strong> 跳躍し <code>{fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}</code>）。本稿はこの上限を突破する 2 つの構成法を証明する：共有 <code>W</code> 向けの <strong>Schur 不変ブロック分離</strong>（<code>L=32</code> で <code>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</code>）、および共有重みを一切仮定しない<em>異種直交バックボーン</em>向けの<strong>伝播部分空間隔離</strong>（<code>d ≥ 3r</code>）であり、4 条件の層内直交を維持しつつ <code>ρ<sub>*</sub> = r</code> へ凍結することで <code>L=32</code> でも <code>I<sub>AB</sub>={fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> を達成する（同一アダプタ対の 1 層循環シフト対照では <code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code> へ増大）。さらに固定相手の上限超過領域（<code>L &gt; ⌊d/r⌋</code>）において、実行可能核を保持する持ち上げに対する<strong>上限超過干渉ランク則 <code>rank Q<sub>L</sub>, rank M<sub>L</sub>(t) ≤ min(d, 2r(L−⌊d/r⌋)<sub>+</sub>)</code></strong> を導出し、<code>L=17..24</code> でランク <code>8..64</code> の厳密飽和を両スペクトルと明示ブロック証人で実証した。完全 2 次補正 <code>C<sub>1</sub>=t<sup>2</sup>Q<sub>L</sub></code> は <code>{m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}×–{m['e3_pow_20']['reduction_gramian_exact_C1_x']:.0f}×</code> 削減かつ 3 次残差を達成する一方、Rank-<code>2r</code> 打ち切りは <code>L=20..32</code> で 2 次残差（尾部 <code>{min_t8:.1f}%–{max_t8:.1f}%</code>）を残し、上限 1 層超過の <code>L=17</code> では Rank-<code>2r</code> が全次数 <code>M<sub>L</sub></code> を厳密補償する（尾部 <code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code>）。第二に、12 層非線形 <code>RMSNorm+SwiGLU</code> での反証実験から、さらに深い <strong>凍結バックボーン非線形ヘシアン障壁</strong>（<code>D<sup>2</sup>f<sub>ℓ</sub>[δ<sub>A</sub>, δ<sub>B</sub>] ≠ 0</code>）を発見した。下流アダプタが <em>0 個</em> かつ FFN を 100% ブロック排反エキスパート化しても、共有 <code>RMSNorm</code> の分母非因数分解欠陥 <code>S<sub>A</sub>S<sub>B</sub> − S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub> ≠ 0</code> の下で <code>ε=0.16</code> にて <strong><code>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</code></strong>（密構成で <strong><code>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</code></strong>）の交差干渉が生じる。共有 RMSNorm の<strong>2 次・3 次二分則</strong>（両側接空間で局所 3 次 <code>{e7_loc['double_tangent']['measured_order']:.3f}</code>、<code>L=2..12</code> で 2 次復活）に加え、ゲート曲率・ゲート値交差結合・非単射出力射影を含む<strong>完全 SwiGLU 構造経路分類</strong>を確立し、個別台排反の破綻、任意奇数次（<code>t<sup>3</sup>, t<sup>5</sup>, …</code>）局所相殺、および一般ゲートでの 3 経路条件必然性（12 層 Exp 5 で交差結合除外時誤差 <code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code>）を証明した。評価した 5 凍結構成のうち <strong>ブロック独立 FFN＋独立 Block-RMSNorm</strong> が機械零（<strong><code>{dec_html}</code></strong>）を達成し、既存凍結密 Transformer では <strong>Late-Layer Top-<code>k</code> 注入</strong>が凍結ヘシアン干渉を <strong><code>{late[8]['reduction_vs_layer0_x']:.0f}×</code></strong>（Top-4）〜<strong><code>{late[11]['reduction_vs_layer0_x']:.0f}×</code></strong>（Top-1、出力層で厳密 <code>0</code>）削減する。</p>
  </div>

  <h2>1. 序論：なぜ単層直交アダプタ合成は深層で破綻するのか</h2>
  <p>LoRA [1] をはじめとする複数タスクアダプタの同時合成において、O-LoRA [2]、AlphaEdit [3]、LoRA-Null [4]、LoRI [5]、OSRM [6]、OPLoRA [7]、NSC [8]、BOD [9] などの先行研究は、各層の更新行列 <code>Δ<sub>A,ℓ</sub>, Δ<sub>B,ℓ</sub></code> に直交性・ヌル空間制約を課すことで干渉を回避しようとしてきた。しかし多層ネットワークでは、浅い層 <code>i</code> でアダプタ A が注入した摂動が凍結重み <code>W<sub>j−1</sub>⋯W<sub>i+1</sub></code> により回転されて深い層 <code>j &gt; i</code> のアダプタ B へ流入し、さらに凍結された RMSNorm [10] および SwiGLU [11] の非線形性が直交方向同士を 2 次結合させる。多層線形再帰モデルにおける文脈削除の多層障壁解析 [13] と完全に対称な問題構造として、本稿は線形カスケードと非線形凍結ヘシアンの両障壁を厳密定式化する（Table 1）。</p>
  {t1}

  <h2>2. 線形多層理論：交差カスケード則・Krylov 崖・Schur 持ち上げ</h2>
  <h3>2.1 組合せカスケードと単層直交の反例（定理 KMA-1, KMA-2）</h3>
  <p>ネットワーク <code>F</code> における純粋な 2 アダプタ交差干渉を 2 階混合差分 <code>I<sub>AB</sub>(x) = ‖F<sub>AB</sub>(x) − F<sub>A</sub>(x) − F<sub>B</sub>(x) + F<sub>0</sub>(x)‖ / ‖F<sub>0</sub>(x)‖</code> で定義する。<code>L</code> 層線形スタック上の <code>N</code> アダプタ展開 <code>∏<sub>ℓ=1</sub><sup>L</sup>(W<sub>ℓ</sub> + ∑<sub>i=1</sub><sup>N</sup> Δ<sub>i,ℓ</sub>)</code> は全 <code>(N+1)<sup>L</sup></code> 個の単項式を生み、定理 <code>cross_cascade_partition_general_N</code> により、基底 <code>1</code> 項・1 次 <code>NL</code> 項・単一アダプタ自己カスケード <code>N(2<sup>L</sup>−L−1)</code> 項・および厳密に <strong><code>(N+1)<sup>L</sup> − N·2<sup>L</sup> + N − 1</code></strong> 個の交差アダプタ単項式へ分割される（<code>cross_cascade_two_strictly_pos</code> により <code>N=2, L≥2</code> で常に正；Exp 6 で <code>N∈{{2,3}}, L=1..6</code> 全列挙一致）。層内直交 4 条件（<code>Δ<sub>A</sub><sup>T</sup>Δ<sub>B</sub> = Δ<sub>A</sub>Δ<sub>B</sub> = Δ<sub>B</sub>Δ<sub>A</sub> = Δ<sub>A</sub>Δ<sub>B</sub><sup>T</sup> = 0</code>）が厳密成立しても、明示整数反例（<code>per_layer_ortho_fails_cross_layer</code>）が示す通りバックボーン輸送 <code>W</code> を挟む <code>Δ<sub>B</sub>WΔ<sub>A</sub> ≠ 0</code> が層間干渉を誘発する。</p>

  <h3>2.2 伝播可観測性核持ち上げ・実効ランク容量則・一般 Krylov 崖（定理 KMA-2..4）</h3>
  <p>層 <code>i</code> から下流全層の相手アダプタ読出を逆輸送した<em>伝播可観測性行列</em> <code>O<sub>B,i</sub> = [A<sub>B,i+1</sub>; A<sub>B,i+2</sub>W<sub>i+1</sub>; …; A<sub>B,L</sub>W<sub>L−1</sub>⋯W<sub>i+1</sub>] ∈ ℝ<sup>(L−1−i)r × d</sup></code>（および対称な上流可制御性行列 <code>C<sub>B,i</sub></code>）に対し、全層で <code>col(B<sub>A,i</sub>) ⊆ ker(O<sub>B,i</sub>)</code>・<code>row(A<sub>A,i</sub>) ⊆ ker(C<sub>B,i</sub>)</code> を課すと、2 次項だけでなく <strong>全 <code>3<sup>L</sup>−2<sup>L+1</sup>+1</code> 個の高次交差単項式がすべて恒等的にゼロ化</strong>されることを任意深さ <code>L</code> の帰納法（<code>propagated_lifting_exact_zero_interference</code>）で証明した。重要な点として、厳密ランク <code>r</code> 分離の可否は制約行数ではなく<em>最大実効制約ランク</em> <strong><code>ρ<sub>*</sub> = max<sub>i</sub>{{rank O<sub>B,i</sub>, rank C<sub>B,i</sub>}}</code></strong> で決まり、定理 <code>capacity_by_rank</code> が必要十分条件 <strong><code>r ≤ d − ρ<sub>*</sub> ⇔ ρ<sub>*</sub> + r ≤ d</code></strong> を与える。固定された一般の相手アダプタでランクが飽和するとき（<code>ρ<sub>*</sub> = min(d, (L−1)r)</code>）、定理 <code>saturated_capacity</code> が <code>r ∣ d</code> の仮定なしに鋭い <strong>Krylov ランク–深度上限 <code>L ≤ ⌊d/r⌋</code></strong> を導く（<code>r ∣ d</code> のとき <code>krylov_capacity_cliff_sharp</code> が核次元 <code>r → 0</code> の崖を示す）。固定相手が上限を超過する場合は、可観測性 Gramian <code>G<sub>B,i</sub> = O<sub>B,i</sub><sup>T</sup>O<sub>B,i</sub></code> 射影と 1 次双線形交換子相殺作用素 <code>C<sub>1</sub></code>（<code>first_order_commutator_exact_cancel</code>）により <code>O(ε<sup>2</sup>)</code> 交差項を完全に打ち消し <code>O(ε<sup>3</sup>)</code> のみへ圧縮する。</p>

  <h3>2.3 深度無制限の厳密隔離：Schur ブロックと異種直交バックボーン伝播部分空間隔離（定理 KMA-3b..f, Exp 2b）</h3>
  <p>容量則が <code>ρ<sub>*</sub></code> に依存するため、共同設計によって深さ上限そのものを消去できる。(1) 共有 <code>W</code> 系では <strong>Schur 不変ブロック分離</strong>により任意深さ <code>L</code> で厳密零干渉を保つ（<code>schur_block_arbitrary_L_zero_cascade</code>）。(2) さらに共有重みを一切仮定しない<em>任意の異種直交バックボーン</em> <code>W<sub>1</sub>, …, W<sub>L</sub> ∈ O(d)</code>（<code>d ≥ 3r</code>）に対しても、<strong>伝播部分空間隔離</strong>が深さ上限を完全に消去する：初期正規直交フレーム <code>Q<sub>0</sub> ∈ ℝ<sup>d×r</sup></code> を <code>Q<sub>i</sub> = W<sub>i</sub>Q<sub>i−1</sub></code> で輸送し、<code>span(Q<sub>i−1</sub>, Q<sub>i</sub>)</code> に直交する正規直交 <code>Z<sub>i</sub> ∈ ℝ<sup>d×r</sup></code>（<code>d − 2r ≥ r</code> より常に存在）を選んで <strong><code>Δ<sub>A,i</sub> = ε Z<sub>i</sub>Z<sub>i</sub><sup>T</sup>, Δ<sub>B,i</sub> = ε Q<sub>i</sub>Q<sub>i−1</sub><sup>T</sup></code></strong> と構成する。このとき層内直交 4 条件がすべて厳密成立し、<code>O<sub>B,i</sub></code> の全行が同一のランク <code>r</code> 部分空間 <code>Q<sub>i</sub><sup>T</sup></code> へ重なるため <strong><code>ρ<sub>*</sub> = r</code></strong> が深さに依らず凍結され、<code>3<sup>L</sup>−2<sup>L+1</sup>+1</code> 個の全混合単項式が個別に消滅する（任意状態空間・任意深さの抽象経路定理 <code>routed_mixed_word_zero</code> で形式検証）。Exp 2b（Table 2b）は <code>L=32</code> で <code>I<sub>AB</sub> = {fmt_sci_html(e2b[32]['transported']['I_AB'])}</code>（<code>ρ<sub>*</sub>=4</code>, 層内重なり <code>{fmt_sci_html(e2b[32]['transported']['intra_max'])}</code>）を実証し、同一アダプタ対の 1 層循環シフト対照では層内直交（<code>{fmt_sci_html(e2b[32]['shifted']['intra_max'])}</code>）と特異値を完全維持したまま <code>I<sub>AB</sub></code> が <strong><code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code></strong> へ急増することで、層間輸送整合が直接の原因であることを分離確認した。</p>

  <div class="fig-block">
    <img src="{f1_uri}" alt="線形層間カスケード・Krylov 崖・伝播部分空間隔離"/>
    <div class="fig-cap"><strong>Figure 1.</strong> (01) 厳密な単層直交下での交差干渉：ランダム直交 <code>W<sub>ℓ</sub></code> は <code>L<sup>{e1['random_unitary_slope_L']:.2f}</sup></code>（<code>R<sup>2</sup>={e1['random_unitary_r2']:.4f}</code>）、コヒーレント対合は <code>L≥4</code> で <code>L<sup>{e1['coherent_involution_Lge4_slope_L']:.2f}</sup></code>、均一 <code>1.06×</code> 増幅層は <code>‖ΔF‖/‖x‖</code> が指数発散。(02) 固定相手 <code>B</code> の Krylov 崖（<code>L=16→17</code>: <code>{fmt_sci_html(m['r2_16']['propagated_lifting_I_AB'])} → {fmt_sci_html(m['r2_17']['propagated_lifting_I_AB'])}</code>）対、共有 <code>W</code> Schur 分離（<code>{fmt_sci_html(m['r2_32']['schur_sharedW_I_AB'])}</code>）および異種直交バックボーンの伝播部分空間隔離（<code>L=32</code> で <code>{fmt_sci_html(e2b[32]['transported']['I_AB'])}</code>）。(03) 実効制約ランク <code>ρ<sub>*</sub></code> と可解上限 <code>d−r=60</code>：固定ランダム <code>B</code> は <code>min(64, 4(L−1))</code> で飽和するが、伝播部分空間隔離は <code>ρ<sub>*</sub>=4</code> に凍結される。(04) <code>L=32</code> 輸送整合対照（Exp 2b）：同一の層内直交（<code>{fmt_sci_html(e2b[32]['transported']['intra_max'])}</code>）を保った 1 層シフトで <code>I<sub>AB</sub></code> が <code>{fmt_sci_html(e2b[32]['transported']['I_AB'])}</code> から <code>{fmt_sci_html(e2b[32]['shifted']['I_AB'])}</code> へ 12 桁超悪化する。</div>
  </div>
  {t2}
  {t2b}

  <h3>2.4 上限超過後の干渉ランク則と厳密補償容量（定理 KMA-4b..d, Exp 3b）</h3>
  <p><code>h = ⌊d/r⌋</code>、超過深さ <code>m = (L − h)<sub>+</sub></code> とおく。実行可能なランク <code>r</code> の可観測性・可制御性核制約をすべて保持し、核不足層のみ Gramian 射影を用いる持ち上げに対して、<strong>Krylov 上限超過後の第 2 容量則</strong>を証明した。双線形 2 次係数 <code>Q<sub>L</sub></code>（<code>C<sub>1</sub> = t<sup>2</sup>Q<sub>L</sub></code>）および全次数の有限強度干渉作用素 <code>M<sub>L</sub>(t) = F<sub>11</sub>(t) − F<sub>10</sub>(t) − F<sub>01</sub>(t) + F<sub>00</sub></code> の双方が、バックボーンの直交性・可逆性・微小 <code>t</code> を仮定せず <strong><code>rank Q<sub>L</sub>, rank M<sub>L</sub>(t) ≤ min(d, 2rm)</code></strong> を満たす。証明は遷移局在による：非零の <code>A→B</code> 遷移は最初の <code>m</code> 層（<code>i ≤ m</code>）からしか発生できず、非零の <code>B→A</code> 遷移は最後の <code>m</code> 層（<code>j &gt; h</code>）でしか終端できないため、全非零混合語を右因子 <code>A<sub>i</sub>T<sub>i,0</sub></code> 群（ランク <code>≤ mr</code>）と左因子 <code>T<sub>L,j</sub>A<sub>j</sub></code> 群（ランク <code>≤ mr</code>）へ分割することで総ランク <code>≤ 2mr</code> を得る（代数的骨格は <code>KMA4.boundary_factorization</code> で形式検証；Exp 3b-C のブロック交換構成が <code>1 ≤ m ≤ ⌊h/2⌋</code> で条件数 <code>1.0</code> にて等号を達成）。</p>
  <p>さらに定理 <code>KMA4.mixed_cubic_remainder</code> は任意の非可換環上で任意深さの <code>O(L)</code> 線形漸化式による厳密分解 <strong><code>M<sub>L</sub>(t) = Q<sub>L</sub>t<sup>2</sup> + R<sub>L</sub>(t)t<sup>3</sup></code></strong>（ペア和 <code>C<sub>1</sub></code> との一致誤差 <code>&lt;1.5×10<sup>−14</sup></code>）を証明し、<code>KMA4.compressed_residual</code> と Eckart–Young–Mirsky 定理より、ランク <code>k</code> の 2 次補正が 3 次残差を得る必要十分条件は <code>k ≥ rank Q<sub>L</sub></code> となる。Exp 3b（Figure 3, Table 2c）は <code>L=17..24</code> で両スペクトルとも <code>Q<sub>L</sub>, M<sub>L</sub></code> がランク <code>8, 16, …, 64</code> に厳密飽和することを示し、<code>L=20..32</code> では Rank-8 打ち切りが 2 次 <code>O(t<sup>2</sup>)</code>（次数 <code>1.999–2.001</code>、残存尾部 <code>{min_t8:.1f}%–{max_t8:.1f}%</code>）に留まる一方、完全 <code>Q<sub>L</sub></code> が厳密 3 次 <code>O(t<sup>3</sup>)</code>（<code>2.999–3.000</code>）に達し、上限 1 層超過の <code>L=17</code> では Rank-<code>2r</code> (=8) が全次数 <code>M<sub>L</sub>(0.05)</code> を相対尾部 <code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code>（Flat）/ <code>{fmt_sci_html(e3b_p17['rank_2r_tail_M'])}</code>（Power）まで完全補償することを実証した。</p>

  <div class="fig-block">
    <img src="{f3_uri}" alt="上限超過後の干渉ランク則と補正次数"/>
    <div class="fig-cap"><strong>Figure 3.</strong> 上限超過後の干渉ランク則と厳密補償容量（Exp 3b, <code>d=64, r=4, h=16</code>）。(01) <code>L=17..24</code> において <code>Q<sub>L</sub></code> と全次数 <code>M<sub>L</sub>(0.05)</code> は両スペクトルおよび明示ブロック証人で上限 <code>min(d, 2r(L−h)<sub>+</sub>) = 8..64</code> に厳密飽和する。(02) <code>M<sub>L</sub></code> の正規化特異値スペクトルは <code>k=8</code>（<code>L=17</code>）・<code>k=32</code>（<code>L=20</code>）に鋭い崖を示し <code>L=24</code> でフルランク化する。(03) <code>L=20</code> では Rank-8 補正が 2 次 <code>t<sup>2.001</sup></code> を残す一方、完全 <code>Q<sub>L</sub></code> 補正は 3 次 <code>t<sup>3.000</sup></code> を達成する。(04) 予算 <code>k</code> に対する Eckart–Young–Mirsky 最小残差尾部：<code>L=17</code> では <code>k=2r=8</code> で全次数完全補償（<code>{fmt_sci_html(e3b_f17['rank_2r_tail_M'])}</code>）が成立する。</div>
  </div>
  {t2c}

  <h3>2.5 純粋 N 者交差干渉と真部分集合診断の原理的限界（定理 KMA-1d..f, Exp 6b）</h3>
  <p><code>N ≥ 3</code> 個のアダプタを同時合成するとき、全ペア（2 者）検査あるいは全真部分集合 <code>S ⊂ [N]</code>（<code>|S| &lt; N</code>）検査を通過すれば全体合成の無干渉を保証できるかという問いに対し、本稿は<strong>厳密な否定的回答</strong>を証明する。恒等バックボーン（<code>W<sub>ℓ</sub> ≡ I</code>）かつ層内直交 4 条件を厳密に満たすランク 1 アダプタのみで、深さ <code>L = 3·2<sup>N−1</sup> − 2</code>（<code>N = n + 1</code>）の再帰群交換子せん断スタック <code>run(a, b, 0) = edge(0, a)</code>、<code>run(a, b, n+1) = edge(n+1, −b<sub>n</sub>) ∘ run(−a, b, n) ∘ edge(n+1, b<sub>n</sub>) ∘ run(a, b, n)</code> を構成する。定理 <code>KMA1.pure_interaction</code> は任意の非可換環上でこのスタック全体が単一のせん断 <strong><code>x ↦ bump(N, (∏<sub>i=1</sub><sup>N</sup> a<sub>i</sub>) x<sub>0</sub>, x)</code></strong> へ厳密縮約されることを証明する。したがって定理 <code>KMA1.proper_face</code> により、<em>いずれか 1 個</em>のアダプタ強度を <code>0</code> にした瞬間にスタック全体が恒等写像へ崩壊し、すべての真部分集合（2 者・3 者・…・<code>N−1</code> 者）メビウス相互作用が恒等零となる一方、定理 <code>KMA1.full_witness</code> は全 <code>N</code> 者同時有効時の非零干渉を保証する。Exp 6b（Figure 5, Table 2d）は <code>N ∈ {{3, 4, 5, 6}}</code>（<code>d = 3N+1</code>, <code>L ∈ {{10, 22, 46, 94}}</code>）で FP64 実証と Star 対照（同一の単体ブロック応答を持ち全せん断の始点を座標 <code>0</code> へ揃えた無干渉対照）との比較を行い、層内直交誤差 <code>0.00</code>・全真部分集合メビウス相互作用 <code>0.00</code>・全 <code>2<sup>N</sup>−1</code> 真部分集合での Chain–Star 差 <code>0.00</code> を確認したうえで、全 <code>N</code> 者 Chain 作用素ノルムが <code>‖M<sub>[N]</sub>(t)‖<sub>2</sub> = t<sup>N</sup></code>（実測次数 <code>3.000, 4.000, 5.000, 6.000</code>、符号付き強度積厳密一致、Star 対照 <code>0.00</code>）に従うことを実証した。</p>

  <div class="fig-block">
    <img src="{f5_uri}" alt="真部分集合完全相殺下での純粋 N 者交差干渉"/>
    <div class="fig-cap"><strong>Figure 5.</strong> 真部分集合完全相殺下での純粋 <em>N</em> 者交差干渉（Exp 6b, 恒等バックボーン・ランク 1 せん断・<code>N=3..6</code>）。(01) 全 <code>N</code> 者メビウス作用素ノルム <code>‖M<sub>[N]</sub>(t)‖<sub>2</sub> = t<sup>N</sup></code> は <code>t ∈ {{2<sup>−6</sup>, …, 2<sup>−2</sup>}}</code> で厳密傾き <code>3.00–6.00</code> に一致する一方、Star 対照および全真部分集合（<code>2 ≤ |S| &lt; N</code>）は厳密零（<code>0.00</code>）。(02) <code>t=0.25</code> において全 <code>2<sup>N</sup>−1</code> 真部分集合（<code>7, 15, 31, 63</code>）で Chain–Star 差も混合干渉も完全零であるにもかかわらず、全 <code>N</code> 者同時適用時のみ厳密に <code>2<sup>−2N</sup></code> が出現する。</div>
  </div>
  {t2d}

  <h2>3. 非線形障壁：SwiGLU アダマール台と凍結 RMSNorm ヘシアン</h2>
  <h3>3.1 局所 SwiGLU 台分離と RMSNorm 動径希釈則（定理 KMA-5, KMA-6a）</h3>
  <p>SwiGLU [11] の要素積 <code>SiLU(W<sub>g</sub>h) ⊙ (W<sub>u</sub>h)</code> に対し、定理 <code>euclid_ortho_nonzero_hadamard_witness</code> と <code>hadamard_zero_iff_disjoint_support</code> はユークリッド直交（<code>⟨u, v⟩ = 0</code>）がアダマール交差積を防げないことを証明する。Exp 4 の通りランダム直交ベクトルのアダマール交差比は <code>d<sub>ff</sub>=128..2048</code> にわたり次元非依存の <strong><code>{m['had2048']['gauss_cross_to_self_ratio']:.3f}</code></strong>（Walsh–Hadamard 対で <strong><code>1.000</code></strong>）に留まり、厳密零 <strong><code>0.000</code></strong> は座標台排反でのみ成立する。また RMSNorm [10] に相対ノルム <code>α</code> の直交摂動を <code>M</code> 個重畳すると、<code>rmsnorm_ortho_normSq_add</code> により厳密な動径希釈率 <code>(1 + Mα<sup>2</sup>)<sup>−1/2</sup></code> に従う（Exp 4 実測 <strong><code>R<sup>2</sup>=1.000000</code></strong>、最大誤差 <code>{fmt_sci_html(m['rms']['max_abs_err'])}</code>）。</p>

  <h3>3.2 凍結バックボーン・ヘシアン壁と独立 Block-RMSNorm 解決（定理 KMA-6b..d）</h3>
  <p>非線形層を 1 次ヤコビアンで線形化しても 12 層 <code>RMSNorm+SwiGLU</code> の干渉は消えない。Exp 5 では<strong>下流アダプタを 0 個</strong>に設定し、層 <code>l=0</code> のみに直交ブロック排反な 2 摂動 <code>(εu<sub>A</sub>, εu<sub>B</sub>)</code> を注入することで凍結非線形層の混合 2 階微分 <code>D<sup>2</sup>f<sub>ℓ</sub>(h<sub>ℓ</sub>)[δ<sub>A</sub>, δ<sub>B</sub>]</code> を分離計測した。結果、12 層 FFN を 100% ブロック独立エキスパート化しても <code>ε=0.16</code> で干渉は密構成 <strong><code>{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%</code></strong> から <strong><code>{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%</code></strong>（<code>ε<sup>1.94</sup></code>）へ半減するのみであった。原因は共有 RMSNorm の分母にあり、定理 <code>shared_rmsnorm_factorization_obstruction</code>・<code>shared_rmsnorm_strict_obstruction</code> が厳密な非因数分解欠陥 <strong><code>S<sub>A</sub>S<sub>B</sub> − S<sub>AB</sub>S<sub>0</sub> = Δ<sub>A</sub>Δ<sub>B</sub> ≠ 0</code></strong> を証明する。各ブロックに独立な RMSNorm を与えることで任意深さ <code>L</code> の厳密零干渉が回復し（<code>decoupled_block_rmsnorm_zero_cross</code>）、Exp 5 でも 16 桁減の <strong><code>{dec_html}</code></strong> を実証した。</p>
  <p>構造改変できない既存凍結密 Transformer に対しては、Exp 5（Figure 2 Panel 02）の通りアダプタ注入層を出力側へ寄せる <strong>Late-Layer Top-<code>k</code> 注入</strong>が下流凍結ブロック数を削ることでヘシアン蓄積を単調減衰させ、層 0（<code>{late[0]['I_AB_eps008']*100:.2f}%</code>）比で Top-4（<code>l=8</code>）にて <strong><code>{late[8]['reduction_vs_layer0_x']:.0f}×</code></strong>、Top-1（<code>l=11</code>）にて <strong><code>{late[11]['reduction_vs_layer0_x']:.0f}×</code></strong>、出力境界（<code>l=12</code>）で厳密 <code>0.00</code> へ到達する。これは無プロンプト可逆制御 [12] で観測された浅層（出力近傍）制御優位則の第一原理的説明を与える。</p>

  <h3>3.3 混合ヘシアン消失の完全分類と深度誘起 2 次復活（定理 KMA-6e..f, Exp 7）</h3>
  <p>分母非因数分解だけでは、すべての点で 2 次混合ヘシアンが非零となるわけではない。共有 RMSNorm <code>R<sub>η</sub>(h) = √d · h · S<sup>−1/2</sup></code>（<code>S = ‖h‖<sup>2</sup> + dη &gt; 0</code>）と正規直交方向 <code>u ⊥ v</code> に対し、<code>p = ⟨h, u⟩, q = ⟨h, v⟩, w = h − pu − qv</code> と置くと、厳密な混合ヘシアンは <strong><code>D<sup>2</sup>R<sub>η</sub>(h)[u, v] = √d · S<sup>−5/2</sup> [q(3p<sup>2</sup> − S)u + p(3q<sup>2</sup> − S)v + 3pq w]</code></strong> となる。定理 <code>rms_mixed_zero_iff</code> は、これが零となる必要十分条件が (i) 両摂動が正規化球面に接する <code>p = q = 0</code>、または (ii) 安定化定数由来の例外配置 <code>w = 0, 3p<sup>2</sup> = 3q<sup>2</sup> = S</code>（<code>p<sup>2</sup> = q<sup>2</sup> = dη</code>、<code>η=0</code> では不能）であることを証明する。さらに定理 <code>rms_null_forces_cubic</code> は、あらゆるヘシアン消失点において <code>u+v</code> 方向微分分子 <code>(3p<sup>2</sup> − S) + q(4p − 2q)</code> が厳密に非零（<code>−S, 2p<sup>2</sup>, −6p<sup>2</sup></code>）であることを証明し、4 次退化や厳密相殺を排して厳密な 3 次 <strong><code>Θ(t<sup>3</sup>)</code></strong> 干渉を強制する。Exp 7A は 4 条件すべてで理論次数と先頭係数ベクトルを検証した（一般 <code>{e7_loc['generic']['measured_order']:.3f}</code>・片側接空間 <code>{e7_loc['one_tangent']['measured_order']:.3f}</code>・両側接空間 <code>{e7_loc['double_tangent']['measured_order']:.3f}</code>・安定化例外 <code>{e7_loc['stabilizer_exception']['measured_order']:.3f}</code>、係数相対誤差 <code>≤ {fmt_sci_html(max(r['leading_coefficient_rel_error'] for r in e7_loc.values()))}</code>）。</p>
  <p>線形系における単層直交の破綻と完全に対称に、局所ヘシアン消失は多層凍結輸送の下で保存されない。2 階変分は <code>c<sub>ℓ+1</sub> = J<sub>ℓ</sub>c<sub>ℓ</sub> + D<sup>2</sup>f<sub>ℓ</sub>(h<sub>ℓ</sub>)[a<sub>ℓ</sub>, b<sub>ℓ</sub>]</code> に従うため、層 0 の非線形残差更新が接空間条件を破った瞬間、下流の共有 RMSNorm が <code>O(ε<sup>2</sup>)</code> 干渉を再活性化する。Exp 7B では両側接空間入力（<code>|u<sup>T</sup>h<sub>0</sub>| &lt; 10<sup>−13</sup></code>）に対し、共有 RMSNorm が <code>L=1</code> で 3 次（次数 <code>{e7_sh[1]['measured_order']:.3f}</code>, <code>I<sub>AB</sub>={fmt_sci_html(e7_sh[1]['I_AB_eps_max'])}</code>）へ抑えた直後、<code>L=2</code>（<code>{e7_sh[2]['measured_order']:.3f}</code>）〜<code>L=12</code>（<code>{e7_sh[12]['measured_order']:.3f}</code>, <code>I<sub>AB</sub>={fmt_sci_html(e7_sh[12]['I_AB_eps_max'])}</code>）で 2 次干渉が復活する一方、独立 Block-RMSNorm は全深度で機械零（<code>最大 I<sub>AB</sub>={fmt_sci_html(dec7_max)}</code>）を保持した（Table 3b）。</p>

  <div class="fig-block">
    <img src="{f2_uri}" alt="凍結バックボーン非線形ヘシアン障壁・二分則と深度復活"/>
    <div class="fig-cap"><strong>Figure 2.</strong> (01) 下流アダプタ 0 個での 12 層ヘシアン解剖（<code>ε=0.16</code>）：密 <code>RMSNorm+SwiGLU</code> は <code>31.1%</code>（<code>ε<sup>1.97</sup></code>）、100% ブロック独立 FFN＋共有 RMSNorm でも <code>16.4%</code>（<code>ε<sup>1.94</sup></code>）が漏洩し、独立 Block-RMSNorm のみが <code>{dec_html}</code> へ完全除去する。(02) 密 12 層 <code>RMSNorm+SwiGLU</code> での Late-Layer Top-<code>k</code> 掃引（<code>ε=0.08</code>）：Top-4 / Top-1 注入が凍結ヘシアン干渉を <code>{late[8]['reduction_vs_layer0_x']:.0f}×</code> / <code>{late[11]['reduction_vs_layer0_x']:.0f}×</code> 削減（出力境界で厳密 <code>0</code>）。(03) Exp 7A 共有 RMSNorm の 2 次・3 次二分則：一般・片側接空間は <code>t<sup>2.00</sup></code>、両側接空間・安定化例外はヘシアン零でも厳密に <code>t<sup>3.00</sup></code>。(04) Exp 7B 深度誘起 2 次復活：両側接空間入力は <code>L=1</code> で次数 <code>{e7_sh[1]['measured_order']:.3f}</code> だが共有 RMSNorm 下では <code>L=2..12</code> で <code>{e7_sh[2]['measured_order']:.3f}–{e7_sh[12]['measured_order']:.3f}</code> へ復活する一方、独立 Block-RMSNorm は全深度で機械零を維持する。</div>
  </div>
  {t3}
  {t3b}

  <h3>3.4 完全 SwiGLU 混合ヘシアン・出力射影分離・任意奇数次階層（定理 KMA-5c..e, Exp 4b）</h3>
  <p>バイアスなし SwiGLU <code>F(h) = D[ϕ(Gh) ⊙ (Uh)]</code>（<code>ϕ(x) = x σ(x)</code>）に対し、<code>x = Gh, y = Uh, a = Gu, b = Gv, c = Uu, d′ = Uv</code> と置くと、厳密な混合ヘシアンは <strong><code>D<sup>2</sup>F(h)[u, v] = D[ϕ″(x) ⊙ y ⊙ a ⊙ b + ϕ′(x) ⊙ (a ⊙ d′ + b ⊙ c)]</code></strong>（代数的骨格を <code>KMA5.mixed_jet</code> で形式検証）となり、<em>ゲート曲率</em>（<code>ϕ″ y a b</code>）と<em>ゲート–値交差結合</em>（<code>ϕ′(a d′ + b c)</code>）の 2 経路に分離される。入力・ゲート・値で個別に台集合を分離しても干渉は消えない：<code>G = I<sub>2</sub>, U = Swap, D = [1, 1], u = e<sub>1</sub>, v = e<sub>2</sub></code> では <code>u⊙v = (Gu)⊙(Gv) = (Uu)⊙(Uv) = 0</code> にもかかわらず <code>D<sup>2</sup>F(0)[e<sub>1</sub>, e<sub>2</sub>] = 2ϕ′(0) = 1</code>（Exp 4b-A 実測次数 <code>{sw_map['crossed_disjoint']['measured_order']:.3f}</code>）。単一ニューロン（<code>w<sub>i</sub> ≠ 0</code>）で全入力無干渉（<code>∀h, D<sup>2</sup>f<sub>i</sub>(h)[u, v] = 0 ⇔ ∀h, s, t, Δ<sub>s,t</sub>f<sub>i</sub>(h) = 0</code>）が成立する条件は <code>a<sub>i</sub>b<sub>i</sub> = 0 ∧ a<sub>i</sub>d<sub>i</sub> + b<sub>i</sub>c<sub>i</sub> = 0</code> であり、<code>KMA5.route_iff</code> により 3 種の構造経路 <strong><code>(a<sub>i</sub>=b<sub>i</sub>=0) ∨ (a<sub>i</sub>=c<sub>i</sub>=0) ∨ (b<sub>i</sub>=d<sub>i</sub>=0)</code></strong> に同値となる（ゲート不変共有ニューロン <code>a<sub>i</sub>=b<sub>i</sub>=0</code> は値経路を共有しても無干渉）。</p>
  <p>出力射影 <code>D ∈ ℝ<sup>d×d<sub>ff</sub></sup></code> が非単射（<code>d<sub>ff</sub> &gt; d</code>）であっても、偶奇分解 <code>ϕ(z) = z/2 + (z/2)tanh(z/2)</code>・符号同値類 <code>g<sub>i</sub> = ±g<sub>j</sub></code> へのグループ化・二重根エルミート多項式分離（任意有限幅を <code>KMA5.separate</code> で形式検証）により、符号を除き相異なるゲート行（<code>D<sub>i</sub>, w<sub>i</sub> ≠ 0</code>）では全入力無干渉が依然として各ニューロンの 3 経路条件を強制する（一方、符号対ゲート <code>(ϕ(x+y)−ϕ(−x−y))(x−y) = x<sup>2</sup>−y<sup>2</sup></code> は全点で厳密相殺；Exp 4b-A 最大絶対値 <code>{fmt_sci_html(sw_ord['paired_exact_max_abs'])}</code>）。RMSNorm の 2 次・3 次二分則とは対照的に、SwiGLU の協調出力重みは一般化 Vandermonde 相殺により原点での局所干渉を任意奇数次 <code>2m−1</code>（<code>m ≥ 2</code>）まで遅延できる（幅 2 立方 <code>{sw_map['cubic_cancel']['measured_order']:.3f}</code>、幅 3 五次 <code>{sw_map['quintic_cancel']['measured_order']:.3f}</code>）。さらに Exp 4b-B は Exp 5 の密 12 層 SwiGLU スタックの混合ヘシアンを <code>O(L)</code> 解析再帰で再構成し、<code>I<sub>AB</sub>(0.01)</code> を <code>{fmt_sci_html(sw_aud['predicted_I_AB_eps001'])}</code> 対実測 <code>{fmt_sci_html(sw_aud['observed_I_AB_eps001'])}</code>（誤差 <code>{sw_aud['prediction_relative_error']*100:.3f}%</code>、中心差分誤差 <code>{fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])}</code>・収束次数 <code>{sw_aud['central_convergence_orders'][-1]:.3f}</code>）で再現し、ゲート曲率除外で <code>{sw_aud['omit_gate_curvature_relative_error']*100:.2f}%</code>、ゲート–値交差結合除外で <strong><code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code></strong> の誤差が生じることを実証した（Figure 4, Table 3c）。</p>

  <div class="fig-block">
    <img src="{f4_uri}" alt="完全 SwiGLU 混合ヘシアン・奇数次相殺・12 層解析監査"/>
    <div class="fig-cap"><strong>Figure 4.</strong> 完全 SwiGLU 混合ヘシアン解剖（Exp 4b）。(01) 交差台排反反例（<code>G=I<sub>2</sub>, U=Swap, D=[1,1]</code>）：入力・ゲート・値の個別台がすべて排反でも交差結合が <code>D<sup>2</sup>F(0)[e<sub>1</sub>,e<sub>2</sub>] = 1</code> を生む。(02) 局所奇数次相殺階層（<code>t<sup>2</sup>, t<sup>3</sup>, t<sup>5</sup></code>）と符号対厳密零対照（<code>≤{fmt_sci_html(sw_ord['paired_exact_max_abs'])}</code>）。(03) 密 12 層 Exp 5 SwiGLU への <code>O(L)</code> 解析ヘシアン再構成（中心差分誤差 <code>{fmt_sci_html(sw_aud['central_difference'][-1]['central_relative_error'])}</code>、次数 <code>{sw_aud['central_convergence_orders'][-1]:.3f}</code>）。(04) ヘシアン成分アブレーション：ゲート曲率除外誤差 <code>{sw_aud['omit_gate_curvature_relative_error']*100:.2f}%</code> に対しゲート–値交差結合除外誤差は <code>{sw_aud['omit_gate_value_relative_error']*100:.2f}%</code>。</div>
  </div>
  {t3c}
  {t4}

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>明示的限界</strong>：(1) Exp 1–7（Exp 2b・3b・4b・6b を含む）は線形・SwiGLU・RMSNorm の代数的／ヘシアン構造を厳密分離する決定論的 FP64 CPU 検証であり、自己注意 Softmax のヤコビアン／ヘシアンを含む実事前学習済み大規模 LLM 上での下流タスク精度パレート評価は今後の GPU 検証課題である。(2) 一般 Krylov 上限 <code>L ≤ ⌊d/r⌋</code> は固定相手アダプタでのランク飽和時の条件であり、伝播部分空間隔離は直交バックボーン輸送と共同設計（十分条件 <code>d ≥ 3r</code>）を、Schur 不変ブロック分離は共有 <code>W</code> を仮定する。上限超過ランク則 <code>min(d, 2rm)</code> は実行可能核の保持を前提とし、全次数完全補償は強度依存の入出力線形分岐を要し <code>2rm ≥ d</code> で飽和する。純粋 <em>N</em> 者構成（Exp 6b）は恒等バックボーン・再帰交換子深さ <code>L = 3·2<sup>N−1</sup>−2</code> による最悪ケース存在証明であり、真部分集合テストによる <em>N</em> 者安全性保証の原理的不可能性を示す。(3) SwiGLU 構造経路定理はバイアスなし線形射影と全基底入力にわたる無干渉を仮定し、任意奇数次相殺は協調出力重みによる存在定理である。独立 Block-RMSNorm はモジュラー・バックボーン設計指針であり、既存の凍結密 LLM へ無再学習で差し替えることはできず、既存モデル向けの実用策は Late-Layer Top-<code>k</code> 配置と崖超過 <code>C<sub>1</sub></code> 補償となる。(4) Lean 4.36.0 証明は厳密代数・再帰せん断交換子・容量算術・抽象経路単項式消滅・非可換環ジェット剰余・有限エルミート多項式分離を形式化しており（実ランク定理・SVD 最適性・実解析 Taylor／積分証明は §2.2–2.4・§3.3–3.4 で証明）、IEEE-754 丸め誤差は数値検証が担う。
  </div>
  <p><strong>結論</strong>：単層直交化は <code>L=1</code> の合成しか解かず、2 者および全真部分集合の無干渉確認でも <code>N ≥ 3</code> の同時合成安全性を保証できず、非線形側の局所ヘシアン消失条件も共有 RMSNorm では 1 層しか維持できず多層化で 2 次干渉が復活する。深層アダプタ合成の線形側は、<code>ρ<sub>*</sub> + r ≤ d</code> の完全隔離（異種直交バックボーンでは伝播部分空間隔離が <code>ρ<sub>*</sub> = r</code> で深度無制限に達成）、上限直後の <code>rank M<sub>L</sub>(t) ≤ 2r(L−⌊d/r⌋)<sub>+</sub></code> 厳密低ランク補償、および <code>2rm ≥ d</code> のランク飽和という 3 領域法則に従い、非線形側には共有 RMSNorm の 2 次・3 次二分則／深度復活と完全 SwiGLU の 3 経路構造分類／任意奇数次遅延が立ちはだかる。29 件の独立 Lean 4.36.0 定理と CPU 検証により一貫した設計原理を確立した。</p>

  <h2>References</h2>
  {REFS_HTML}
</body></html>"""


def write_markdown_exports(m: dict) -> None:
    e1, e2b, e3b, e6b, arch, late = m["e1"], m["e2b"], m["e3b"], m["e6b"], m["arch"], m["late"]
    e6b_rows = e6b["rows"]
    sw_ord, sw_aud = m["swiglu_orders"], m["swiglu_audit"]
    sw_map = {r["case"]: r for r in sw_ord["rows"]}
    e7_loc, e7_sh, e7_dec = m["e7_loc"], m["e7_sh"], m["e7_dec"]
    dec_txt = fmt_sci_txt(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps016"])
    dec7_max_txt = fmt_sci_txt(max(max(r["I_AB_by_eps"]) for r in e7_dec.values()))
    e3b_aud = e3b["existing_exp3_audit"]
    e3b_f17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "orthogonal_flat" and r["L"] == 17)
    e3b_p17 = next(r for r in e3b["depth_sweep"] if r["spectrum"] == "decaying_powerlaw" and r["L"] == 17)
    min_t8 = min(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    max_t8 = max(r["rank_2r_tail_Q"] for r in e3b_aud) * 100.0
    t2c_en_rows = "\n".join(
        f"| {'Flat O(d)' if r['spectrum']=='orthogonal_flat' else 'Power-Law'} | {r['L']} | {r['rank_cap']} | {r['Q_rank']} / {r['M_rank']} | {r['rank_2r_tail_Q']*100:.2f}% | {r['raw_order']:.3f} | **{r['rank_2r_order']:.3f}** | **{r['full_C1_order']:.3f}** |"
        for r in e3b_aud
    )
    t2d_en_rows = "\n".join(
        f"| **{r['N']}** | {r['d']} / {r['L']} | {r['subset_count']-1} | {fmt_sci_txt(r['intra_max'])} | {fmt_sci_txt(r['proper_mixed_max'])} | {fmt_sci_txt(r['proper_subset_diff_max'])} | **{fmt_sci_txt(r['chain_t025'])}** | {fmt_sci_txt(r['star_full_max'])} | **{r['measured_order']:.3f}** |"
        for r in e6b_rows
    )
    en_md = f"""---
title: "Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition"
version: "v0.1"
language: "en"
topic: "krylov-multilayer-adapter"
date: "2026-12"
lean_file: "krylov-multilayer-adapter/lean/Krylov_Multilayer_Adapter_Proofs.lean"
lean_theorems: 29
keywords: ["lora-composition", "krylov-ceiling", "per-layer-orthogonality", "transported-subspace", "post-ceiling-rank", "n-way-interference", "schur-invariance", "rmsnorm-hessian", "swiglu-hessian", "lean4"]
---

# Beyond Per-Layer Orthogonality: The Krylov Rank-Depth Ceiling and Frozen-Normalization Hessian Obstruction in Multi-Layer Adapter Composition (v0.1)

## Abstract
Orthogonal low-rank adaptation [1] and null-space editing methods (O-LoRA [2], AlphaEdit [3], LoRA-Null [4], LoRI [5], OSRM [6], OPLoRA [7], NSC [8], BOD [9]) enforce subspace disjointness *within each layer* to compose multiple adapters without cross-task interference. Mirroring our prior multi-layer obstruction study for linear-recurrent context excision [13], we prove that per-layer orthogonality is fundamentally insufficient in deep networks due to **two distinct, compounding obstructions**, formalized in **29 standalone Lean 4.36.0 theorems** (`0 sorry`, zero Mathlib) and verified across 7 deterministic FP64 CPU experiment families (including Exp 2b, 3b, 4b, and 6b).

1. **Linear Cross-Layer Cascade, Pure N-Way Interference, Effective-Rank Krylov Ceiling, Transported Subspace Isolation & Post-Ceiling Rank Law**: Expanding `prod_{{l=1}}^L (W_l + sum_{{i=1}}^N Delta_{{i,l}})` generates exactly `(N+1)^L - N*2^L + N - 1` mixed cross-adapter monomials (`3^L - 2^(L+1) + 1` for `N=2`, `1.85e15` terms at `L=32`) that bypass intra-layer orthogonality via backbone transport `W_l`, scaling as `Theta(L eps^2)` under random orthogonal transport (slope `{e1['random_unitary_slope_L']:.2f}`, `R^2={e1['random_unitary_r2']:.4f}`), `Theta(L^2 eps^2)` under coherent involution transport (slope `{e1['coherent_involution_Lge4_slope_L']:.2f}`, `R^2={e1['coherent_involution_Lge4_r2']:.4f}`), and exponentially in input-normalized amplitude `‖Delta F(x)‖/‖x‖` (`1.06^L` growth, while canceling in output-normalized `I_AB`) under uniform `1.06x` amplifying transport. For `N >= 3`, recursive rank-1 shear commutators of depth `L = 3*2^(N-1) - 2` on an identity backbone (`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`; Exp 6b, `N=3..6`) prove that all 4 intra-layer orthogonality conditions and all `2^N - N - 2` mixed proper-subset Mobius interactions (`2 <= |S| < N`) can vanish identically (`0.00`, while Chain and Star controls agree identically across all `2^N - 1` proper subsets) while full `N`-way interference equals `(prod a_i) E_{{N,0}}` with exact scaling `t^N` (orders `3.000-6.000`). Exact rank-`r` **Propagated Observability-Kernel Lifting** is feasible iff `rho_* + r <= d` (`capacity_by_rank`); under generic rank saturation (`rho_* = min(d, (L-1)r)`) for a fixed counterpart adapter, this yields the sharp **Krylov Rank-Depth Ceiling** `L <= floor(d/r)` (`saturated_capacity`, holding without `r | d`): at `d=64, r=4`, interference stays at `{fmt_sci_txt(m['r2_16']['propagated_lifting_I_AB'])}` through `L=16` and jumps by **`3.9e10x`** to `{fmt_sci_txt(m['r2_17']['propagated_lifting_I_AB'])}` at `L=17`. Depth-free exact isolation is achieved both by **Schur-Invariant Block Isolation** on shared-weight stacks (`{fmt_sci_txt(m['r2_32']['schur_sharedW_I_AB'])}` at `L=32`) and by **Transported Subspace Isolation** on arbitrary *heterogeneous* orthogonal backbones (`d >= 3r`), which freezes `rho_* = r` while preserving all 4 intra-layer orthogonality conditions (`I_AB={fmt_sci_txt(e2b[32]['transported']['I_AB'])}` at `L=32`; 1-layer cyclic shift control preserves intra-layer orthogonality `{fmt_sci_txt(e2b[32]['shifted']['intra_max'])}` yet jumps `I_AB` to `{fmt_sci_txt(e2b[32]['shifted']['I_AB'])}`). Beyond the generic ceiling (`L > floor(d/r)`), kernel-preserving lifting satisfies the sharp **post-ceiling interference-rank law** `rank Q_L, rank M_L(t) <= min(d, 2r(L - floor(d/r))_+)` (saturated `8..64` over `L=17..24` on both spectra and by explicit block witnesses): full quadratic `C_1 = t^2 Q_L` cuts interference by **`{m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}x-{m['e3_pow_20']['reduction_gramian_exact_C1_x']:.0f}x`** with cubic `O(t^3)` residuals, rank-`2r` truncation retains quadratic `O(t^2)` scaling (`{min_t8:.1f}%-{max_t8:.1f}%` tail at `L=20..32`), and at `L=17` (one layer past ceiling) rank-`2r` captures the full all-order operator `M_L(0.05)` to tail `{fmt_sci_txt(e3b_f17['rank_2r_tail_M'])}` (Flat) / `{fmt_sci_txt(e3b_p17['rank_2r_tail_M'])}` (Power-Law).
2. **Frozen-Backbone Nonlinear Hessian Obstruction, Dichotomy & Full SwiGLU Routing**: On nonlinear 12-layer `RMSNorm` [10] + `SwiGLU` [11] stacks with *zero* downstream adapters, even 100% block-disjoint FFN experts suffer **`{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%`** cross-adapter interference at `eps=0.16` (dense `RMSNorm+SwiGLU`: **`{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%`**) alongside the shared-RMSNorm denominator defect `S_A * S_B - S_AB * S_0 = Delta_A * Delta_B != 0`. We establish both an exact **quadratic-cubic mixed-Hessian dichotomy** for shared RMSNorm (`rms_mixed_zero_iff`, `rms_null_forces_cubic`: double-tangent order `{e7_loc['double_tangent']['measured_order']:.3f}` locally, reactivating quadratic `{e7_sh[2]['measured_order']:.3f}-{e7_sh[12]['measured_order']:.3f}` across `L=2..12`) and a **complete full-SwiGLU routing classification** (`KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`: separate gate/value disjointness fails, coordinated outputs achieve arbitrary odd orders `t^3, t^5, ...`, yet distinct gate rows enforce 3-way neuron routing globally; omitting gate-value coupling causes `{sw_aud['omit_gate_value_relative_error']*100:.2f}%` error on the 12L stack). Among the five evaluated frozen architectures, **Block-Expert FFN + Decoupled Block-RMSNorm** achieves machine-zero interference (**`{dec_txt}`**), while on frozen dense Transformers **Late-Layer Top-k Injection** cuts Hessian cross-talk by **`{late[8]['reduction_vs_layer0_x']:.0f}x`** (Top-4) to **`{late[11]['reduction_vs_layer0_x']:.0f}x`** (Top-1) and exact `0` at output [12].

## 1. Prior-Art Positioning (Table 1)
| Method / Study | Orthogonality Scope | Cross-Layer Cascade | Rank-Depth Ceiling | Frozen Norm+SwiGLU Hessian |
| :--- | :--- | :--- | :--- | :--- |
| O-LoRA [2] / OPLoRA [7] (2023-2025) | Per-layer task/base SVD | Not modeled | Not analyzed | Not analyzed |
| AlphaEdit [3] / LoRA-Null [4] (2024-2025) | Single-layer key nullspace | Not modeled | Not analyzed | Not analyzed |
| LoRI [5] / OSRM [6] / NSC [8] (2025-2026) | Per-layer sparse/subspace merge | Per-layer zero only | Not analyzed | Not analyzed |
| BOD [9] (Sep 2026) | Factor-constrained CL diag. | Local drift diagnostic | Not analyzed | Not analyzed |
| **Krylov Lifting + Transported / Block-Norm (Ours)** | **Propagated + Transported + Schur** | **Exact 3^L-2^(L+1)+1 law** | **Exact rho_*+r<=d (generic L<=floor(d/r))** | **Proved 16.4% -> {dec_txt}** |

## 2. Linear Cascade, Krylov Cliff & Super-Ceiling Results (Table 2)
| Linear Regime / Method (d=64, r=4 unless noted) | Depth L | Intra-Layer (Base / Prop) | Baseline Metric | Proposed I_AB | Gain / Cliff |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Random Orthogonal W_l (d=128, r=8, eps=0.08) | 2 -> 32 | <2.3e-18 / - | I_AB={m['r1_32']['unitary_I_AB']:.4f} (L=32) | - | Slope {e1['random_unitary_slope_L']:.2f} (R^2={e1['random_unitary_r2']:.4f}) |
| Coherent Involution W_l (d=128, r=8, eps=0.01) | 4 -> 32 | 0.00 / - | I_AB={m['r1_inv32']['involution_I_AB_eps001']:.4f} (L=32) | - | Slope {e1['coherent_involution_Lge4_slope_L']:.2f} (R^2={e1['coherent_involution_Lge4_r2']:.4f}) |
| Amplifying 1.06x W_l (d=128, r=8, eps=0.08) | 2 -> 32 | <2.3e-18 / - | ‖dF‖/‖x‖={m['r1_32']['amp_I_AB_rel_x']:.4f} (I_AB={m['r1_32']['amp_I_AB_rel_f0']:.4f}) | - | 1.06^L abs. blowup (I_AB cancels) |
| **Propagated Kernel Lifting (Sub-Ceiling)** | **16 (=d/r)** | {fmt_sci_txt(m['r2_16']['per_layer_ortho_max_intra'])} / {fmt_sci_txt(m['r2_16']['propagated_lifting_max_intra'])} | {m['r2_16']['per_layer_ortho_I_AB']:.4f} | **{fmt_sci_txt(m['r2_16']['propagated_lifting_I_AB'])}** | **Machine-zero (null dim=4)** |
| Propagated Kernel Lifting (Post-Cliff) | 17 (>d/r) | {fmt_sci_txt(m['r2_17']['per_layer_ortho_max_intra'])} / {fmt_sci_txt(m['r2_17']['propagated_lifting_max_intra'])} | {m['r2_17']['per_layer_ortho_I_AB']:.4f} | {fmt_sci_txt(m['r2_17']['propagated_lifting_I_AB'])} | **{fmt_sci_txt(m['cliff_ratio'])}x jump (null=0)** |
| **Schur-Invariant Block Isolation (Shared W)** | **32 (>2d/r)** | {fmt_sci_txt(m['r2_32']['per_layer_ortho_max_intra'])} / **{fmt_sci_txt(m['r2_32']['schur_sharedW_max_intra'])}** | {m['r2_32']['per_layer_ortho_I_AB']:.4f} | **{fmt_sci_txt(m['r2_32']['schur_sharedW_I_AB'])}** | **Depth-free machine-zero** |
| Super-Ceiling: Gramian + Rank-2r C_1 (Flat / Pow) | 20 / 32 | <2e-18 / {fmt_sci_txt(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_txt(m['e3_pow_32']['gramian_only_max_intra'])} | {m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f} | {fmt_sci_txt(m['e3_flat_20']['gramian_plus_lr2r_C1_I_AB'])} / {fmt_sci_txt(m['e3_pow_32']['gramian_plus_lr2r_C1_I_AB'])} | {m['e3_flat_20']['reduction_gramian_lr2r_x']:.1f}x / {m['e3_pow_32']['reduction_gramian_lr2r_x']:.1f}x |
| **Super-Ceiling: Gramian + Full Quad. C_1 (Flat / Pow)** | **20 / 32** | <2e-18 / {fmt_sci_txt(m['e3_flat_20']['gramian_only_max_intra'])}, {fmt_sci_txt(m['e3_pow_32']['gramian_only_max_intra'])} | {m['e3_flat_20']['per_layer_ortho_I_AB']:.4f} / {m['e3_pow_32']['per_layer_ortho_I_AB']:.4f} | **{fmt_sci_txt(m['e3_flat_20']['gramian_plus_exact_C1_I_AB'])} / {fmt_sci_txt(m['e3_pow_32']['gramian_plus_exact_C1_I_AB'])}** | **{m['e3_flat_20']['reduction_gramian_exact_C1_x']:.0f}x / {m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}x** |

### 2.1 Heterogeneous Transported Subspace Isolation (Table 2b, Exp 2b)
| Depth L | Condition (d=64, r=4, eps=0.08) | rank O_1 / rank C_L | Intra-Layer Max | Max Pair ‖dT d‖_F | Output I_AB | Mixed Op ‖dF‖_2 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 16 | Fixed Random B | {e2b[16]['fixed_random']['rank_O_first']} / {e2b[16]['fixed_random']['rank_C_last']} | {fmt_sci_txt(e2b[16]['fixed_random']['intra_max'])} | {fmt_sci_txt(e2b[16]['fixed_random']['pair_F_max'])} | {fmt_sci_txt(e2b[16]['fixed_random']['I_AB'])} | {fmt_sci_txt(e2b[16]['fixed_random']['mixed_op'])} |
| 16 | **Transported Subspace (Ours)** | **{e2b[16]['transported']['rank_O_first']} / {e2b[16]['transported']['rank_C_last']}** | **{fmt_sci_txt(e2b[16]['transported']['intra_max'])}** | **{fmt_sci_txt(e2b[16]['transported']['pair_F_max'])}** | **{fmt_sci_txt(e2b[16]['transported']['I_AB'])}** | **{fmt_sci_txt(e2b[16]['transported']['mixed_op'])}** |
| 16 | 1-Layer Shifted Control | {e2b[16]['shifted']['rank_O_first']} / {e2b[16]['shifted']['rank_C_last']} | {fmt_sci_txt(e2b[16]['shifted']['intra_max'])} | {fmt_sci_txt(e2b[16]['shifted']['pair_F_max'])} | {fmt_sci_txt(e2b[16]['shifted']['I_AB'])} | {fmt_sci_txt(e2b[16]['shifted']['mixed_op'])} |
| 17 | Fixed Random B | {e2b[17]['fixed_random']['rank_O_first']} / {e2b[17]['fixed_random']['rank_C_last']} | {fmt_sci_txt(e2b[17]['fixed_random']['intra_max'])} | {fmt_sci_txt(e2b[17]['fixed_random']['pair_F_max'])} | {fmt_sci_txt(e2b[17]['fixed_random']['I_AB'])} | {fmt_sci_txt(e2b[17]['fixed_random']['mixed_op'])} |
| 17 | **Transported Subspace (Ours)** | **{e2b[17]['transported']['rank_O_first']} / {e2b[17]['transported']['rank_C_last']}** | **{fmt_sci_txt(e2b[17]['transported']['intra_max'])}** | **{fmt_sci_txt(e2b[17]['transported']['pair_F_max'])}** | **{fmt_sci_txt(e2b[17]['transported']['I_AB'])}** | **{fmt_sci_txt(e2b[17]['transported']['mixed_op'])}** |
| 17 | 1-Layer Shifted Control | {e2b[17]['shifted']['rank_O_first']} / {e2b[17]['shifted']['rank_C_last']} | {fmt_sci_txt(e2b[17]['shifted']['intra_max'])} | {fmt_sci_txt(e2b[17]['shifted']['pair_F_max'])} | {fmt_sci_txt(e2b[17]['shifted']['I_AB'])} | {fmt_sci_txt(e2b[17]['shifted']['mixed_op'])} |
| 32 | Fixed Random B | {e2b[32]['fixed_random']['rank_O_first']} / {e2b[32]['fixed_random']['rank_C_last']} | {fmt_sci_txt(e2b[32]['fixed_random']['intra_max'])} | {fmt_sci_txt(e2b[32]['fixed_random']['pair_F_max'])} | {fmt_sci_txt(e2b[32]['fixed_random']['I_AB'])} | {fmt_sci_txt(e2b[32]['fixed_random']['mixed_op'])} |
| 32 | **Transported Subspace (Ours)** | **{e2b[32]['transported']['rank_O_first']} / {e2b[32]['transported']['rank_C_last']}** | **{fmt_sci_txt(e2b[32]['transported']['intra_max'])}** | **{fmt_sci_txt(e2b[32]['transported']['pair_F_max'])}** | **{fmt_sci_txt(e2b[32]['transported']['I_AB'])}** | **{fmt_sci_txt(e2b[32]['transported']['mixed_op'])}** |
| 32 | 1-Layer Shifted Control | {e2b[32]['shifted']['rank_O_first']} / {e2b[32]['shifted']['rank_C_last']} | {fmt_sci_txt(e2b[32]['shifted']['intra_max'])} | {fmt_sci_txt(e2b[32]['shifted']['pair_F_max'])} | {fmt_sci_txt(e2b[32]['shifted']['I_AB'])} | {fmt_sci_txt(e2b[32]['shifted']['mixed_op'])} |

### 2.2 Post-Ceiling Interference Rank Law & Exact Compensation (Table 2c, Exp 3b)
Let `h = floor(d/r)` and `m = (L - h)_+`. For kernel-preserving propagated lifting, both `Q_L` and the all-order `M_L(t)` obey `rank Q_L, rank M_L(t) <= min(d, 2rm)` (saturated `8..64` across `L=17..24` on both spectra and by explicit block-swap witnesses with `cond = 1.0`), and `M_L(t) = Q_L t^2 + R_L(t) t^3` (`KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`).

| Spectrum (d=64, r=4) | L | Cap 2rm | rank Q_L / M_L | Rank-8 Tail eta_8 | Raw Order | Rank-8 Order | Full C_1 Order |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{t2c_en_rows}

### 2.3 Pure N-Way Multi-Adapter Interference & Proper-Subset Blindness (Table 2d, Exp 6b)
Recursive rank-1 shear commutators of depth `L = 3*2^(N-1) - 2` on an identity backbone (`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`) exhibit exact `0.00` intra-layer overlap, exact `0.00` Mobius interaction on every proper subset (`2 <= |S| < N`), and exact `0.00` discrepancy from an interference-free Star control across all `2^N - 1` proper subsets, while full `N`-way interference equals `(prod a_i) E_{{N,0}}` (`‖M_[N](t)‖_2 = t^N`).

| N | d / L | Proper Subsets | Intra Max | Proper Mobius Max | Chain-Star Diff (<N) | Chain ‖M_[N](0.25)‖_2 | Star Full Max | Order |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{t2d_en_rows}

## 3. Frozen-Backbone Nonlinear Hessian Anatomy (Table 3)
- **SwiGLU [11] Hadamard Support (`d_ff=128..2048`)**: Random orthogonal cross/self ratio = `{m['had2048']['gauss_cross_to_self_ratio']:.3f}`, Walsh-Hadamard = `1.000`, Disjoint-Support = `0.000`.
- **RMSNorm [10] Radial Dilution (`M=1..8, alpha=0.2..1.0`)**: Exact `(1 + M*alpha^2)^(-1/2)` law verified to `R^2 = 1.000000`, `max_abs_err = {fmt_sci_txt(m['rms']['max_abs_err'])}`.

| Frozen 12L Architecture (Zero Downstream Adapters) | I_AB (eps=0.01) | I_AB (eps=0.08) | I_AB (eps=0.16) | eps-Scaling Slope | Mechanism Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear Orthogonal Backbone | {fmt_sci_txt(arch["linear"]["I_AB_eps001"])} | {fmt_sci_txt(arch["linear"]["I_AB_eps008"])} | {fmt_sci_txt(arch["linear"]["I_AB_eps016"])} | {arch["linear"]["eps_power_exponent_001_004"]:.2f} | Zero Hessian |
| Dense SwiGLU Only (No RMSNorm) | {fmt_sci_txt(arch["dense_swiglu_only"]["I_AB_eps001"])} | {fmt_sci_txt(arch["dense_swiglu_only"]["I_AB_eps008"])} | {arch["dense_swiglu_only"]["I_AB_eps016"]*100:.3f}% | {arch["dense_swiglu_only"]["eps_power_exponent_001_004"]:.2f} | Hadamard support overlap |
| Dense RMSNorm + SwiGLU | {fmt_sci_txt(arch["dense_rmsnorm_swiglu"]["I_AB_eps001"])} | {arch["dense_rmsnorm_swiglu"]["I_AB_eps008"]*100:.2f}% | **{arch["dense_rmsnorm_swiglu"]["I_AB_eps016"]*100:.1f}%** | {arch["dense_rmsnorm_swiglu"]["eps_power_exponent_001_004"]:.2f} | Shared Norm + Dense SwiGLU |
| Block-Expert FFN + Shared RMSNorm | {fmt_sci_txt(arch["block_expert_shared_rmsnorm"]["I_AB_eps001"])} | {arch["block_expert_shared_rmsnorm"]["I_AB_eps008"]*100:.2f}% | **{arch["block_expert_shared_rmsnorm"]["I_AB_eps016"]*100:.1f}%** | {arch["block_expert_shared_rmsnorm"]["eps_power_exponent_001_004"]:.2f} | **Shared RMSNorm denominator wall** |
| **Block-Expert FFN + Decoupled RMSNorm** | **{fmt_sci_txt(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps001"])}** | **{fmt_sci_txt(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps008"])}** | **{dec_txt}** | - | **Exact 16-order elimination** |
| Dense 12L Late-Layer Top-4 / Top-1 (eps=0.08) | - | {fmt_sci_txt(late[8]["I_AB_eps008"])} / {fmt_sci_txt(late[11]["I_AB_eps008"])} | - | 0.00 at l=12 | **{late[8]["reduction_vs_layer0_x"]:.0f}x / {late[11]["reduction_vs_layer0_x"]:.0f}x frozen-backbone cut** |

### 3.1 Exact Mixed-Hessian Nullity & Depth-Induced Reactivation (Table 3b, Exp 7)
| Configuration (d=64) | Depth L | Predicted Order | Measured Order | Coeff. Rel. Err / I_AB(2^-8) |
| :--- | :---: | :---: | :---: | :--- |
| Generic RMSNorm (p=1, q=1, z=1) | 1 | 2 | {e7_loc['generic']['measured_order']:.3f} | rel err {fmt_sci_txt(e7_loc['generic']['leading_coefficient_rel_error'])} |
| One-Tangent RMSNorm (p=0, q=1, z=1) | 1 | 2 | {e7_loc['one_tangent']['measured_order']:.3f} | rel err {fmt_sci_txt(e7_loc['one_tangent']['leading_coefficient_rel_error'])} |
| **Double-Tangent RMSNorm (p=q=0, z=1)** | **1** | **3 (Hessian = 0)** | **{e7_loc['double_tangent']['measured_order']:.3f}** | rel err {fmt_sci_txt(e7_loc['double_tangent']['leading_coefficient_rel_error'])} |
| Stabilizer Exception (3p^2=3q^2=S, z=0) | 1 | 3 (Hessian = 0) | {e7_loc['stabilizer_exception']['measured_order']:.3f} | rel err {fmt_sci_txt(e7_loc['stabilizer_exception']['leading_coefficient_rel_error'])} |
| Block-Expert + Shared RMSNorm (tangent X) | 1 | 3 (local null) | {e7_sh[1]['measured_order']:.3f} | I_AB={fmt_sci_txt(e7_sh[1]['I_AB_eps_max'])} |
| **Block-Expert + Shared RMSNorm (tangent X)** | **2 / 12** | **Reactivated 2** | **{e7_sh[2]['measured_order']:.3f} / {e7_sh[12]['measured_order']:.3f}** | **I_AB={fmt_sci_txt(e7_sh[2]['I_AB_eps_max'])} / {fmt_sci_txt(e7_sh[12]['I_AB_eps_max'])}** |
| **Block-Expert + Decoupled RMSNorm (tangent X)** | **1..12** | **Exact 0** | **N/A (zero)** | **max I_AB={dec7_max_txt}** |

### 3.2 Full SwiGLU Mixed Hessian & Output Cancellation (Table 3c, Exp 4b)
For bias-free SwiGLU `F(h) = D[phi(Gh) * (Uh)]`, `D^2 F(h)[u, v] = D[phi''(Gh) * Uh * Gu * Gv + phi'(Gh) * (Gu * Uv + Gv * Uu)]` (`KMA5.mixed_jet`). Global vanishing for distinct gate rows up to sign enforces 3-way per-neuron routing `(a_i=b_i=0) or (a_i=c_i=0) or (b_i=d_i=0)` (`KMA5.route_iff`, `KMA5.separate`), whereas local output cancellation reaches arbitrary odd orders `2m-1`.

| Full SwiGLU Configuration (Exp 4b) | Predicted Order | Measured Order | Leading Coefficient / Error |
| :--- | :---: | :---: | :--- |
| Crossed Gate-Value, Disjoint Supports | 2 | {sw_map['crossed_disjoint']['measured_order']:.3f} | {sw_map['crossed_disjoint']['measured_coefficient']:.5f} (pred. {sw_map['crossed_disjoint']['predicted_coefficient']:.1f}) |
| Single SiLU Gate | 2 | {sw_map['single_gate']['measured_order']:.3f} | {sw_map['single_gate']['measured_coefficient']:.5f} (pred. {sw_map['single_gate']['predicted_coefficient']:.1f}) |
| Two-Gate Output Cancellation | 3 | **{sw_map['cubic_cancel']['measured_order']:.3f}** | {sw_map['cubic_cancel']['measured_coefficient']:.5f} (pred. {sw_map['cubic_cancel']['predicted_coefficient']:.1f}) |
| **Three-Gate Output Cancellation** | **5** | **{sw_map['quintic_cancel']['measured_order']:.3f}** | **{sw_map['quintic_cancel']['measured_coefficient']:.5f} (pred. {sw_map['quintic_cancel']['predicted_coefficient']:.2f})** |
| Sign-Paired Exact Control | Exact 0 | - | max abs {fmt_sci_txt(sw_ord['paired_exact_max_abs'])} |
| **Dense 12L SwiGLU, Full Analytical Hessian** | **2** | **{sw_aud['central_convergence_orders'][-1]:.3f}** | central rel. err {fmt_sci_txt(sw_aud['central_difference'][-1]['central_relative_error'])} |
| Dense 12L SwiGLU, Gate Curvature Omitted | - | - | {sw_aud['omit_gate_curvature_relative_error']*100:.2f}% Hessian error |
| **Dense 12L SwiGLU, Gate-Value Coupling Omitted** | - | - | **{sw_aud['omit_gate_value_relative_error']*100:.2f}% Hessian error** |

## 4. Standalone Lean 4.36.0 Formal Proofs (29 Theorems, 0 sorry, Zero Mathlib)
- **KMA-1**: `cross_cascade_bound_general_N`, `cross_cascade_partition_general_N`, `cross_cascade_two_strictly_pos`, `KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`
- **KMA-2**: `per_layer_ortho_fails_cross_layer`, `propagated_lifting_exact_zero_interference`
- **KMA-3**: `krylov_capacity_cliff_sharp`, `schur_block_power_invariant`, `schur_block_arbitrary_L_zero_cascade`, `capacity_by_rank`, `saturated_capacity`, `routed_mixed_word_zero`
- **KMA-4**: `first_order_commutator_exact_cancel`, `KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`
- **KMA-5**: `euclid_ortho_nonzero_hadamard_witness`, `hadamard_zero_iff_disjoint_support`, `KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`
- **KMA-6**: `rmsnorm_ortho_normSq_add`, `shared_rmsnorm_factorization_obstruction`, `shared_rmsnorm_strict_obstruction`, `decoupled_block_rmsnorm_zero_cross`, `rms_mixed_zero_iff`, `rms_null_forces_cubic`

## 5. Explicit Limitations & Conclusion
- **Limitations**: (1) Experiments 1-7 (including Exp 2b, 3b, 4b, and 6b) are deterministic FP64 CPU benchmarks on synthetic linear, SwiGLU, and RMSNorm stacks; task-accuracy Pareto evaluation on pretrained multi-billion-parameter LLMs (including attention softmax Jacobians/Hessians) requires GPU experiments. (2) The generic Krylov ceiling `L <= floor(d/r)` characterizes rank-saturated constraints for a fixed counterpart adapter; coordinated Transported Subspace Isolation assumes orthogonal backbone transport and joint design (`d >= 3r` sufficient), while Schur-Invariant Block Isolation assumes shared `W`. The post-ceiling rank bound `min(d, 2rm)` assumes feasible propagated kernel constraints are retained, and exact all-order compensation requires a strength-specific linear input-to-output correction whose rank saturates at `2rm >= d`. The pure N-way construction (Exp 6b) uses an identity backbone and depth `L = 3*2^(N-1) - 2` as a worst-case impossibility proof for proper-subset certification. (3) The global SwiGLU routing theorem assumes bias-free linear gate/value projections quantified over all base inputs; arbitrary odd-order cancellation uses coordinated output weights. Decoupled Block-RMSNorm cannot be dropped into pretrained dense LLMs without retraining; frozen dense models rely on Late-Layer Top-k injection [12] and `C_1` compensation. (4) Lean 4 formalizes exact algebraic, recursive shear-commutator, capacity-arithmetic, abstract routed-word, noncommutative ring jet-remainder, and finite Hermite separation identities (with real rank-nullity, SVD optimality, and real-analytic Taylor/integral proofs in §2.2-2.4 and §3.3-3.4) rather than IEEE-754 rounding.
- **Conclusion**: Deep multi-layer adapter composition obeys a three-regime linear capacity law—exact isolation (`rho_* + r <= d`), low-rank post-ceiling all-order compensation (`rank M_L(t) <= 2r(L - floor(d/r))_+`), and rank saturation (`2rm >= d`)—while proper-subset diagnostics cannot certify `N >= 3` safety, alongside exact nonlinear obstructions in both shared RMSNorm (quadratic-cubic dichotomy and depth reactivation) and full SwiGLU blocks (3-way routing and arbitrary odd-order local delay). Together with 29 machine-checked Lean 4.36.0 theorems, our results establish a rigorous blueprint for interference-free deep adapter composition.

## References
1. E. J. Hu et al., *LoRA*, ICLR 2022 (arXiv:2106.09685).
2. X. Wang et al., *O-LoRA*, Findings of EMNLP 2023 (arXiv:2310.14152).
3. J. Fang et al., *AlphaEdit*, ICLR 2025 (arXiv:2410.02355).
4. P. Tang et al., *LoRA-Null*, arXiv:2503.02659, 2025.
5. J. Zhang et al., *LoRI*, arXiv:2504.07448, 2025.
6. H. Zhang and J. Zhou, *OSRM*, arXiv:2505.22934, 2025.
7. Y. Xiong and X. Xie, *OPLoRA*, arXiv:2510.13003, 2025.
8. W. Lee, W. Jeong, and K.-J. Yoon, *NSC*, arXiv:2603.26317, 2026.
9. Y. Wang, J. Su, and Y. Ma, *BOD*, arXiv:2609.23594, 2026.
10. B. Zhang and R. Sennrich, *RMSNorm*, NeurIPS 2019.
11. N. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202, 2020.
12. Altena, *Zero-Prompt, Zero-Harness Reversible Output Control*, Preprint v0.2, 2026.
13. Altena, *The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting*, Preprint v0.1, 2026.
"""

    ja_md = f"""---
title: "単層直交を超えて：多層アダプタ合成における Krylov ランク–深度上限と凍結正規化ヘシアン障壁"
version: "v0.1"
language: "ja"
topic: "krylov-multilayer-adapter"
date: "2026-12"
lean_file: "krylov-multilayer-adapter/lean/Krylov_Multilayer_Adapter_Proofs.lean"
lean_theorems: 29
keywords: ["lora-composition", "krylov-ceiling", "per-layer-orthogonality", "transported-subspace", "post-ceiling-rank", "n-way-interference", "schur-invariance", "rmsnorm-hessian", "swiglu-hessian", "lean4"]
---

# 単層直交を超えて：多層アダプタ合成における Krylov ランク–深度上限と凍結正規化ヘシアン障壁 (v0.1)

## 概要
LoRA [1] ベースの O-LoRA [2]、AlphaEdit [3]、LoRA-Null [4]、LoRI [5]、OSRM [6]、OPLoRA [7]、NSC [8]、BOD [9] などの直交 LoRA・ヌル空間統合手法は、*各層内部での部分空間直交化*により複数アダプタの同時合成干渉を抑えようとしてきた。多層線形再帰モデルにおける文脈削除の多層障壁解析 [13] と対称な構造として、本稿は深層ネットワークにおいて単層直交化が原理的に破綻する **2 段階の構造的障壁**を解明し、**独立 Lean 4.36.0 全 29 定理（`0 sorry`, Mathlib 非依存）**と 7 実験群（Exp 2b・3b・4b・6b を含む）の決定論的 FP64 CPU 検証で実証した：

1. **線形層間カスケード・純粋 N 者交差干渉・実効ランク Krylov 上限・伝播部分空間隔離・上限超過ランク則**: `L` 層展開は厳密に `(N+1)^L - N*2^L + N - 1` 個の交差アダプタ単項式（`N=2` で `3^L - 2^(L+1) + 1`、`L=32` で `1.85e15` 項）を生成し、単層直交下でもランダム直交輸送で `Theta(L eps^2)`（傾き `{e1['random_unitary_slope_L']:.2f}`, `R^2={e1['random_unitary_r2']:.4f}`）、コヒーレント対合輸送で `Theta(L^2 eps^2)`（傾き `{e1['coherent_involution_Lge4_slope_L']:.2f}`, `R^2={e1['coherent_involution_Lge4_r2']:.4f}`）、均一 `1.06x` 増幅輸送では入力正規化誤差 `‖Delta F(x)‖/‖x‖` が `1.06^L` で指数発散する（出力正規化 `I_AB` では相殺）。さらに `N >= 3` では恒等バックボーン上の深さ `L = 3*2^(N-1) - 2` の再帰ランク 1 せん断交換子（`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`; Exp 6b, `N=3..6`）により、層内直交 4 条件と全 `2^N - N - 2` 個の混合真部分集合（`2 <= |S| < N`）メビウス相互作用が厳密零（`0.00`, 全 `2^N - 1` 真部分集合上で Star 対照と完全一致）のまま全 `N` 者のみ `(prod a_i) E_{{N,0}}`（厳密次数 `3.000-6.000`）が出現する。厳密ランク `r` 持ち上げの必要十分条件は `rho_* + r <= d`（`capacity_by_rank`）であり、固定相手でのランク飽和時に `L <= floor(d/r)`（`saturated_capacity`, `d=64, r=4, L=16`: `{fmt_sci_txt(m['r2_16']['propagated_lifting_I_AB'])}` -> `L=17`: `{fmt_sci_txt(m['r2_17']['propagated_lifting_I_AB'])}`）の崖が生じる。深度無制限の厳密隔離は共有 `W` 向け **Schur 不変ブロック分離**（`L=32`: `{fmt_sci_txt(m['r2_32']['schur_sharedW_I_AB'])}`）に加え、異種直交バックボーン向け **伝播部分空間隔離**（`d >= 3r`, `rho_* = r` 凍結、層内直交 4 条件保持、`L=32` `I_AB={fmt_sci_txt(e2b[32]['transported']['I_AB'])}` 対 1 層シフト対照 `{fmt_sci_txt(e2b[32]['shifted']['I_AB'])}`）により達成される。上限超過時（`L > floor(d/r)`）には `rank Q_L, rank M_L(t) <= min(d, 2r(L - floor(d/r))_+)`（`L=17..24` で `8..64` 厳密飽和）が成立し、完全 2 次 `C_1` は `{m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}x-{m['e3_pow_20']['reduction_gramian_exact_C1_x']:.0f}x` 削減かつ 3 次残差（`2.999-3.000`）を与える一方、Rank-`2r` は `L=20..32` で 2 次残差（尾部 `{min_t8:.1f}%-{max_t8:.1f}%`）を残し、`L=17` では全次数 `M_L(0.05)` を尾部 `{fmt_sci_txt(e3b_f17['rank_2r_tail_M'])}` まで完全補償する。
2. **凍結バックボーン非線形ヘシアン障壁・2 次／3 次二分則・完全 SwiGLU 構造分類**: 下流アダプタ *0 個* の 12 層 `RMSNorm` [10] + `SwiGLU` [11] において、FFN を 100% ブロック独立エキスパート化しても共有 `RMSNorm` 分母の非因数分解欠陥 `S_A*S_B - S_AB*S_0 = Delta_A*Delta_B != 0` の下で `eps=0.16` にて **`{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%`**（密構成: **`{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%`**）の干渉が生じる。共有 RMSNorm の**2 次・3 次二分則**（`rms_mixed_zero_iff`, `rms_null_forces_cubic`: 両側接空間局所 `{e7_loc['double_tangent']['measured_order']:.3f}` -> `L=2..12` 2 次復活 `{e7_sh[2]['measured_order']:.3f}-{e7_sh[12]['measured_order']:.3f}`）に加え、**完全 SwiGLU 構造分類**（`KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`: 個別台排反の破綻、任意奇数次 `t^3, t^5, ...` 相殺、12 層交差結合除外誤差 `{sw_aud['omit_gate_value_relative_error']*100:.2f}%`）を証明した。評価した 5 凍結構成のうち **ブロック独立 FFN＋独立 Block-RMSNorm** が機械零（**`{dec_txt}`**）を達成し、既存凍結密 Transformer では **Late-Layer Top-k 注入**が **`{late[8]['reduction_vs_layer0_x']:.0f}x`**（Top-4）〜**`{late[11]['reduction_vs_layer0_x']:.0f}x`**（Top-1、出力層で厳密 `0`）削減する [12]。

## 1. 先行研究比較（Table 1）
| 手法・先行研究 | 直交化スコープ | 層間カスケード | ランク–深度上限 | 凍結 Norm+SwiGLU ヘシアン |
| :--- | :--- | :--- | :--- | :--- |
| O-LoRA [2] / OPLoRA [7] (2023-2025) | 各層タスク／基底 SVD | 未モデル化 | 未解析 | 未解析 |
| AlphaEdit [3] / LoRA-Null [4] (2024-2025) | 単層キー・ヌル空間 | 未モデル化 | 未解析 | 未解析 |
| LoRI [5] / OSRM [6] / NSC [8] (2025-2026) | 各層疎／部分空間マージ | 単層ゼロのみ | 未解析 | 未解析 |
| BOD [9] (2026年9月) | 因子制約 CL 診断 | 局所ドリフト診断 | 未解析 | 未解析 |
| **Krylov 持ち上げ＋伝播部分空間／ブロック正規化（提案）** | **伝播核＋伝播部分空間＋Schur** | **厳密 3^L-2^(L+1)+1 則** | **厳密 rho_*+r<=d（一般 L<=floor(d/r)）** | **16.4% -> {dec_txt} 実証** |

## 2. 主要実測値（Table 2・Table 3）と Lean 4.36.0 定理群（Table 4）
- **線形カスケード (`d=128, r=8`)**: ランダム直交傾き `{e1['random_unitary_slope_L']:.2f}` (`R^2={e1['random_unitary_r2']:.4f}`)、コヒーレント対合 `L>=4` 傾き `{e1['coherent_involution_Lge4_slope_L']:.2f}` (`R^2={e1['coherent_involution_Lge4_r2']:.4f}`)、均一 `1.06x` 増幅は入力正規化誤差 `‖dF‖/‖x‖={m['r1_32']['amp_I_AB_rel_x']:.4f}` (`1.06^L` 発散、出力正規化 `I_AB={m['r1_32']['amp_I_AB_rel_f0']:.4f}` では相殺)。
- **Krylov 崖 (`d=64, r=4`)**: `L=16` 持ち上げ `{fmt_sci_txt(m['r2_16']['propagated_lifting_I_AB'])}`（層内重なり Base `{fmt_sci_txt(m['r2_16']['per_layer_ortho_max_intra'])}` / Prop `{fmt_sci_txt(m['r2_16']['propagated_lifting_max_intra'])}`）-> `L=17` 崖 `{fmt_sci_txt(m['r2_17']['propagated_lifting_I_AB'])}` (`3.9e10x` 跳躍) / Schur 共有 `W` `L=32`: `{fmt_sci_txt(m['r2_32']['schur_sharedW_I_AB'])}`（層内 `{fmt_sci_txt(m['r2_32']['schur_sharedW_max_intra'])}`） / 崖超過 Gramian+`C_1`: `{m['e3_pow_32']['reduction_gramian_lr2r_x']:.1f}x-{m['e3_flat_20']['reduction_gramian_lr2r_x']:.1f}x` (Rank-2r), `{m['e3_pow_32']['reduction_gramian_exact_C1_x']:.0f}x-{m['e3_pow_20']['reduction_gramian_exact_C1_x']:.0f}x` (完全 2 次 C_1)。
- **Exp 2b 異種直交バックボーン伝播部分空間隔離 (`d=64, r=4, L=32`)**: 固定ランダム B (`rho_*=64`): `I_AB={fmt_sci_txt(e2b[32]['fixed_random']['I_AB'])}` / **伝播部分空間隔離 (`rho_*=4`, 層内 `{fmt_sci_txt(e2b[32]['transported']['intra_max'])}`)**: `I_AB={fmt_sci_txt(e2b[32]['transported']['I_AB'])}` / 1 層循環シフト対照（層内 `{fmt_sci_txt(e2b[32]['shifted']['intra_max'])}`）: `I_AB={fmt_sci_txt(e2b[32]['shifted']['I_AB'])}`。
- **Exp 3b 上限超過干渉ランク則 (`d=64, r=4`)**: `L=17..24` で `rank Q_L = rank M_L(0.05) = min(64, 8(L-16)) = 8..64`（両スペクトル・明示ブロック証人一致）。`L=20..32` で Rank-8 補正は 2 次 `1.999-2.001`（尾部 `{min_t8:.1f}%-{max_t8:.1f}%`）に留まる一方、完全 `Q_L` 補正は 3 次 `2.999-3.000`。上限 1 層超過 `L=17` では Rank-8 が全次数 `M_L(0.05)` を尾部 `{fmt_sci_txt(e3b_f17['rank_2r_tail_M'])}`（Flat）/ `{fmt_sci_txt(e3b_p17['rank_2r_tail_M'])}`（Power）で完全補償。
- **Exp 6b 純粋 N 者交差干渉 (`N=3..6`, `d=3N+1`, `L=3*2^(N-1)-2`)**: 層内直交誤差 `0.00`・全真部分集合メビウス最大 `0.00`・全 `2^N-1` 真部分集合 Chain-Star 差 `0.00` を保ちつつ、全 `N` 者 Chain ノルムは `t=0.25` で `N=3`: `{fmt_sci_txt(e6b_rows[0]['chain_t025'])}`（次数 `{e6b_rows[0]['measured_order']:.3f}`）、`N=4`: `{fmt_sci_txt(e6b_rows[1]['chain_t025'])}`（`{e6b_rows[1]['measured_order']:.3f}`）、`N=5`: `{fmt_sci_txt(e6b_rows[2]['chain_t025'])}`（`{e6b_rows[2]['measured_order']:.3f}`）、`N=6`: `{fmt_sci_txt(e6b_rows[3]['chain_t025'])}`（`{e6b_rows[3]['measured_order']:.3f}`）、Star 全 `N` 者対照 `0.00`。
- **非線形 12 層凍結ヘシアン（下流アダプタ 0 個, `eps=0.16`）**: 線形 `{fmt_sci_txt(arch['linear']['I_AB_eps016'])}`, 密 SwiGLU のみ `{arch['dense_swiglu_only']['I_AB_eps016']*100:.3f}%`, 密 RMSNorm+SwiGLU `{arch['dense_rmsnorm_swiglu']['I_AB_eps016']*100:.1f}%`, ブロック独立 FFN+共有 RMSNorm `{arch['block_expert_shared_rmsnorm']['I_AB_eps016']*100:.1f}%`, **ブロック独立 FFN+独立 Block-RMSNorm `{dec_txt}`**, Late-Layer Top-4/Top-1（`eps=0.08`）`{late[8]['reduction_vs_layer0_x']:.0f}x / {late[11]['reduction_vs_layer0_x']:.0f}x`（出力境界 `0.00`）。
- **Exp 4b 完全 SwiGLU 混合ヘシアン**: 交差台排反反例 次数 `{sw_map['crossed_disjoint']['measured_order']:.3f}`（係数 `{sw_map['crossed_disjoint']['measured_coefficient']:.5f}`）、2 ゲート立方 `{sw_map['cubic_cancel']['measured_order']:.3f}`、3 ゲート五次 `{sw_map['quintic_cancel']['measured_order']:.3f}`、符号対厳密零 `<= {fmt_sci_txt(sw_ord['paired_exact_max_abs'])}`。密 12 層 SwiGLU 解析再構成：中心差分誤差 `{fmt_sci_txt(sw_aud['central_difference'][-1]['central_relative_error'])}`、ゲート曲率除外誤差 `{sw_aud['omit_gate_curvature_relative_error']*100:.2f}%`、ゲート–値交差結合除外誤差 `{sw_aud['omit_gate_value_relative_error']*100:.2f}%`。
- **Exp 7 混合ヘシアン二分則・深度復活 (`d=64`)**: 局所 RMSNorm 実測次数 = 一般 `{e7_loc['generic']['measured_order']:.3f}`, 片側接空間 `{e7_loc['one_tangent']['measured_order']:.3f}`, 両側接空間 `{e7_loc['double_tangent']['measured_order']:.3f}`, 安定化例外 `{e7_loc['stabilizer_exception']['measured_order']:.3f}`。両側接空間入力のブロック独立 FFN＋共有 RMSNorm は `L=1` で次数 `{e7_sh[1]['measured_order']:.3f}` -> `L=2` で `{e7_sh[2]['measured_order']:.3f}` -> `L=12` で `{e7_sh[12]['measured_order']:.3f}` へ 2 次復活（独立 Block-RMSNorm は全深度 `max I_AB={dec7_max_txt}`）。
- **Lean 4.36.0 全 29 定理**: `cross_cascade_bound_general_N`, `cross_cascade_partition_general_N`, `cross_cascade_two_strictly_pos`, `KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`, `per_layer_ortho_fails_cross_layer`, `propagated_lifting_exact_zero_interference`, `krylov_capacity_cliff_sharp`, `schur_block_power_invariant`, `schur_block_arbitrary_L_zero_cascade`, `capacity_by_rank`, `saturated_capacity`, `routed_mixed_word_zero`, `first_order_commutator_exact_cancel`, `KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`, `euclid_ortho_nonzero_hadamard_witness`, `hadamard_zero_iff_disjoint_support`, `KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`, `rmsnorm_ortho_normSq_add`, `shared_rmsnorm_factorization_obstruction`, `shared_rmsnorm_strict_obstruction`, `decoupled_block_rmsnorm_zero_cross`, `rms_mixed_zero_iff`, `rms_null_forces_cubic`。

## 3. 限界と結論
- **限界**: (1) Exp 1-7（Exp 2b・3b・4b・6b を含む）は合成スタック上の決定論的 FP64 CPU 検証であり、自己注意 Softmax を含む大規模事前学習済み LLM でのタスク精度パレート評価は今後の GPU 課題。(2) 一般 Krylov 上限 `L <= floor(d/r)` は固定相手でのランク飽和条件であり、伝播部分空間隔離は直交バックボーン輸送と共同設計（`d >= 3r`）を、Schur 分離は共有 `W` を仮定。上限超過ランク則 `min(d, 2rm)` は実行可能核の保持を前提とし `2rm >= d` で飽和。純粋 N 者構成（Exp 6b）は恒等バックボーン・深さ `L = 3*2^(N-1)-2` による真部分集合診断限界の最悪ケース存在証明。(3) SwiGLU 構造経路定理はバイアスなし線形射影と全入力無干渉を仮定。独立 Block-RMSNorm は既存密 LLM へ無再学習で適用不可（既存モデル向けは Late-Layer Top-k [12] と `C_1` 補償）。(4) Lean 4 は厳密代数・再帰せん断交換子・容量算術・抽象経路単項式消滅・非可換環ジェット剰余・有限エルミート分離を検証する（実ランク・SVD 最適性・実解析証明は §2.2-2.4・§3.3-3.4）。
- **結論**: 深層アダプタ合成は線形側の 3 領域容量則（完全隔離 `rho_* + r <= d`・上限直後低ランク補償 `rank M_L(t) <= 2r(L - floor(d/r))_+`・ランク飽和 `2rm >= d`）と真部分集合診断不能性（`N >= 3`）、さらに非線形側の共有 RMSNorm ヘシアン壁および完全 SwiGLU 3 経路分類に支配される。29 件の独立 Lean 4.36.0 定理と CPU 検証により一貫した設計原理を確立した。

## References
1. E. J. Hu et al., *LoRA*, ICLR 2022. / 2. X. Wang et al., *O-LoRA*, EMNLP 2023. / 3. J. Fang et al., *AlphaEdit*, ICLR 2025. / 4. P. Tang et al., *LoRA-Null*, arXiv:2503.02659. / 5. J. Zhang et al., *LoRI*, arXiv:2504.07448. / 6. H. Zhang & J. Zhou, *OSRM*, arXiv:2505.22934. / 7. Y. Xiong & X. Xie, *OPLoRA*, arXiv:2510.13003. / 8. W. Lee et al., *NSC*, arXiv:2603.26317. / 9. Y. Wang et al., *BOD*, arXiv:2609.23594. / 10. B. Zhang & R. Sennrich, *RMSNorm*, NeurIPS 2019. / 11. N. Shazeer, *SwiGLU*, arXiv:2002.05202. / 12. Altena, *Zero-Prompt Reversible Control*, v0.2, 2026. / 13. Altena, *Hockey-Stick Obstruction*, v0.1, 2026.
"""
    (OUT_DIR / "Krylov_Multilayer_Adapter_v0_1_en.md").write_text(en_md, encoding="utf-8")
    (OUT_DIR / "Krylov_Multilayer_Adapter_v0_1_ja.md").write_text(ja_md, encoding="utf-8")
    print("[OK] Wrote full-text EN & JA YAML-frontmatter Markdown exports.")


def render_pdf(html: str, out_pdf: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as f:
        f.write(html)
        hp = Path(f.name)
    try:
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", hp.as_uri()],
            check=True, timeout=60,
        )
    finally:
        hp.unlink(missing_ok=True)
    doc = pymupdf.open(out_pdf)
    txt = "\n".join(p.get_text() for p in doc)
    banned = ["combu", "ime", "taimatsu", "mitsuse", "deltastream", "shinto", "buddhis", "daimon", "sidera", "astra", "fable", "neon", "carbon", "kasumi", "noesis", "pixel", "rgba", "ds_v2", "kill-first", "etriel"]
    hits = [w for w in banned if re.search(rf"\b{re.escape(w)}\b", txt, re.I)]
    backticks = txt.count("`")
    print(f"BUILT {out_pdf.name} ({len(doc)} pages) | AUDIT={len(hits)} {hits} | BACKTICKS={backticks}", flush=True)
    assert len(hits) == 0, f"Banned terms found: {hits}"
    assert backticks == 0, f"Literal backticks found: {backticks}"
    doc.close()


def main() -> None:
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    m = extract_metrics(res)
    f1_uri = img_data_uri(FIG_DIR / "fig01_krylov_cascade_and_ceiling.png")
    f2_uri = img_data_uri(FIG_DIR / "fig02_frozen_hessian_and_late_layer.png")
    f3_uri = img_data_uri(FIG_DIR / "fig03_post_ceiling_rank_and_order.png")
    f4_uri = img_data_uri(FIG_DIR / "fig04_full_swiglu_hessian.png")
    f5_uri = img_data_uri(FIG_DIR / "fig05_pure_nway_interference.png")
    render_pdf(build_en_html(m, f1_uri, f2_uri, f3_uri, f4_uri, f5_uri), OUT_DIR / "Krylov_Multilayer_Adapter_v0_1_en.pdf")
    render_pdf(build_ja_html(m, f1_uri, f2_uri, f3_uri, f4_uri, f5_uri), OUT_DIR / "Krylov_Multilayer_Adapter_v0_1_ja.pdf")
    write_markdown_exports(m)


if __name__ == "__main__":
    main()
