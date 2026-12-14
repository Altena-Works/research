"""
Generate Figure 5 for Phase-CP + E-CPBC v0.4:
  Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and
  Real Multilingual Retrieval (EN / JA / Python).

Design rules:
  - Pure white base (#FFFFFF), crisp 0px corners (rx="0")
  - Monochrome-first with surgical low-saturation accents
  - Light-weight main title (font-weight="300")
  - Pure typographic KPI strip (no card chrome)
  - Numbered panels (01, 02, 03) with short right-aligned category tags
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent
RES_PATH = BASE_DIR / "results" / "results_v04_geometry_and_retrieval.json"
FIGS_DIR = BASE_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
SVG_PATH = FIGS_DIR / "fig5_v04_quat_geometry_and_retrieval.svg"
PNG_PATH = FIGS_DIR / "fig5_v04_quat_geometry_and_retrieval.png"


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    th = data["stage_a1_key_geometry"]["theta_analytic_verification"]
    q_data = data["stage_a2_precision_and_quant"]["equal_byte_budget_quantization"]
    fp_data = data["stage_a2_precision_and_quant"]["fp16_drift_and_tree"]
    st_b = data["stage_b_multilingual_retrieval"]

    W, H = 1140, 440
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, Helvetica, sans-serif">'
    )
    parts.append(
        """<defs>
  <style>
    text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1A1A1A; }
    .title { font-family: 'Segoe UI Light', 'Helvetica Neue Light', 'Segoe UI', Arial, sans-serif; font-size: 16.8px; font-weight: 300; letter-spacing: -0.2px; }
    .kpi-val { font-size: 15px; font-weight: 600; fill: #1A1A1A; }
    .kpi-lbl { font-size: 9.2px; fill: #636363; }
    .p-num { font-size: 11px; font-weight: 600; fill: #4A7FD4; }
    .p-title { font-size: 11.5px; font-weight: 600; fill: #1A1A1A; }
    .p-tag { font-size: 8.8px; font-weight: 500; fill: #636363; letter-spacing: 0.4px; }
    .ax { font-size: 9px; fill: #636363; }
    .lbl { font-size: 9.2px; fill: #1A1A1A; }
    .val { font-size: 8.8px; font-weight: 600; fill: #1A1A1A; }
    .muted { font-size: 8.5px; fill: #636363; }
    .foot { font-size: 8.5px; fill: #636363; }
  </style>
</defs>"""
    )

    # Pure white background
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')

    # Header: light-weight title + pure typographic KPI strip (no card chrome)
    parts.append(
        '<text x="24" y="34" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Phase-CP v0.4: Small-Angle SU(2) Geometry, INT4 Keys &amp; Multilingual Retrieval</text>'
    )
    # Top-right typographic KPIs separated by hairline rules (aligned cleanly inside x=1116)
    kpis = [
        (718, "100.0%", "TPR@1%FPR (16B INT4)"),
        (862, "0 / 10k", "AABB/BBAA Collisions"),
        (1002, "99.57%", "EN/JA/Py Top-1"),
    ]
    for idx, (kx, kv, kl) in enumerate(kpis):
        if idx > 0:
            parts.append(
                f'<line x1="{kx - 14}" y1="15" x2="{kx - 14}" y2="41" stroke="#DCDCDC" stroke-width="1"/>'
            )
        parts.append(f'<text x="{kx}" y="28" class="kpi-val">{kv}</text>')
        parts.append(f'<text x="{kx}" y="40" class="kpi-lbl">{kl}</text>')

    parts.append('<line x1="24" y1="52" x2="1116" y2="52" stroke="#DCDCDC" stroke-width="1"/>')

    # Three equal-height panels: [24..372], [388..736], [752..1116]
    panels = [
        (24, 348, "01", "Small-Angle SU(2) Analytic Curve", "STAGE A1 · 10K × 16B"),
        (388, 348, "02", "Equal-Byte-Budget Quantization", "STAGE A2 · MEMORY"),
        (752, 364, "03", "Real EN / JA / Py Retrieval", "STAGE B · 4 EDITS"),
    ]
    py_top, py_h = 64, 348
    for px, pw, pnum, ptitle, ptag in panels:
        parts.append(
            f'<rect x="{px}" y="{py_top}" width="{pw}" height="{py_h}" rx="0" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>'
        )
        parts.append(
            f'<rect x="{px}" y="{py_top}" width="{pw}" height="28" rx="0" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>'
        )
        parts.append(f'<text x="{px + 10}" y="{py_top + 18}" class="p-num">{pnum}</text>')
        parts.append(f'<text x="{px + 30}" y="{py_top + 18}" class="p-title">{ptitle}</text>')
        parts.append(
            f'<text x="{px + pw - 10}" y="{py_top + 17.5}" text-anchor="end" class="p-tag">{ptag}</text>'
        )

    # =========================================================================
    # PANEL 01: Analytic vs Empirical cosine vs theta (0.1 .. 1.4 rad)
    # =========================================================================
    x0, y0, pw0, ph0 = 66, 114, 286, 224
    # Grid lines y in [-0.3, 1.05] -> ticks -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
    ymin, ymax = -0.32, 1.06
    xmin, xmax = 0.04, 1.50

    def sx1(v: float) -> float:
        return x0 + (v - xmin) / (xmax - xmin) * pw0

    def sy1(v: float) -> float:
        return y0 + (ymax - v) / (ymax - ymin) * ph0

    for yt in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = sy1(yt)
        stroke = "#C8C8C8" if abs(yt) < 1e-9 else "#EFEFEF"
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw0}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt:.1f}</text>')

    for xt in [0.1, 0.25, 0.5, 0.75, 1.0, 1.4]:
        xx = sx1(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0 + ph0}" x2="{xx:.1f}" y2="{y0 + ph0 + 4}" stroke="#999999" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y0 + ph0 + 15}" text-anchor="middle" class="ax">{xt:g}</text>')

    # Axes frame
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw0}" height="{ph0}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    parts.append(f'<text x="{x0 + pw0 / 2:.1f}" y="{y0 + ph0 + 30}" text-anchor="middle" class="ax">Rotation angle θ (rad)</text>')
    parts.append(
        f'<text x="{x0 - 30}" y="{y0 + ph0 / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 {x0 - 30} {y0 + ph0 / 2:.1f})">Cosine similarity</text>'
    )

    # Optimal theta = 0.5 vertical band
    x_opt = sx1(0.5)
    parts.append(
        f'<rect x="{x_opt - 10:.1f}" y="{y0}" width="20" height="{ph0}" rx="0" fill="#EDF3FB" opacity="0.85"/>'
    )
    parts.append(
        f'<line x1="{x_opt:.1f}" y1="{y0}" x2="{x_opt:.1f}" y2="{y0 + ph0}" stroke="#4A7FD4" stroke-width="1" stroke-dasharray="3,2"/>'
    )

    # Smooth analytic curves: cos^2(t) and 1 - 4/3 sin^4(t)
    pts_sub = []
    pts_swap = []
    for i in range(70):
        t = 0.08 + i * (1.35 / 69)
        pts_sub.append(f"{sx1(t):.1f},{sy1(math.cos(t) ** 2):.1f}")
        pts_swap.append(f"{sx1(t):.1f},{sy1(1.0 - (4.0 / 3.0) * (math.sin(t) ** 4)):.1f}")
    parts.append(f'<polyline fill="none" stroke="#4A7FD4" stroke-width="1.8" points="{" ".join(pts_sub)}"/>')
    parts.append(f'<polyline fill="none" stroke="#4C9675" stroke-width="1.8" points="{" ".join(pts_swap)}"/>')

    # Empirical negative polyline
    thetas = ["0.1", "0.25", "0.5", "0.75", "1.0", "1.4"]
    pts_neg = [f"{sx1(float(t)):.1f},{sy1(th[t]['neg_empirical']):.1f}" for t in thetas]
    parts.append(f'<polyline fill="none" stroke="#9A9A9A" stroke-width="1.4" stroke-dasharray="4,3" points="{" ".join(pts_neg)}"/>')

    # Empirical markers (squares for rx=0 aesthetic)
    for t in thetas:
        ft = float(t)
        d = th[t]
        cx = sx1(ft)
        for val, col in [
            (d["swap_empirical"], "#4C9675"),
            (d["sub_empirical"], "#4A7FD4"),
            (d["neg_empirical"], "#636363"),
        ]:
            cy = sy1(val)
            parts.append(f'<rect x="{cx - 3:.1f}" y="{cy - 3:.1f}" width="6" height="6" rx="0" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>')

    # Margin callout at theta=0.5 placed cleanly in empty lower-left quadrant (no curve overlap)
    y_sub5 = sy1(th["0.5"]["sub_empirical"])
    y_neg5 = sy1(th["0.5"]["neg_empirical"])
    parts.append(f'<line x1="{x_opt + 9:.1f}" y1="{y_sub5:.1f}" x2="{x_opt + 9:.1f}" y2="{y_neg5:.1f}" stroke="#1A1A1A" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x_opt + 6:.1f}" y1="{y_sub5:.1f}" x2="{x_opt + 12:.1f}" y2="{y_sub5:.1f}" stroke="#1A1A1A" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x_opt + 6:.1f}" y1="{y_neg5:.1f}" x2="{x_opt + 12:.1f}" y2="{y_neg5:.1f}" stroke="#1A1A1A" stroke-width="1.2"/>')
    # Clean callout in open lower-left area (y around -0.10..-0.24)
    cx_box = sx1(0.08)
    cy_box = sy1(-0.10)
    parts.append(f'<text x="{cx_box:.1f}" y="{cy_box:.1f}" class="val">θ=0.5: Δ = +0.755</text>')
    parts.append(f'<text x="{cx_box:.1f}" y="{cy_box + 12:.1f}" class="muted">100.0% TPR@1%FPR</text>')

    # Legend inside Panel 01 bottom (wide spacing, zero collision)
    ly1 = y0 + ph0 + 46
    leg1 = [
        (36, "#4C9675", "Swap: 1−(4/3)sin⁴θ"),
        (170, "#4A7FD4", "1B Sub: cos²θ"),
        (274, "#636363", "Neg. Pair"),
    ]
    for lx, lcol, ltxt in leg1:
        parts.append(f'<rect x="{lx}" y="{ly1 - 7}" width="7" height="7" rx="0" fill="{lcol}"/>')
        parts.append(f'<text x="{lx + 10}" y="{ly1}" class="muted" style="font-size:8.2px;">{ltxt}</text>')

    # =========================================================================
    # PANEL 02: Equal-Byte-Budget Key Quantization + FP16 Drift
    # =========================================================================
    px2 = 388
    # Top sub-block: Horizontal bars for Bytes/Key & Margin (4 configs)
    q_rows = [
        ("8ch FP16", 64, q_data["8ch_FP16_64B"]["sub_minus_neg"], q_data["8ch_FP16_64B"]["tpr_at_1pct_fpr_pct"], "#8E8E8E"),
        ("8ch INT8", 32, q_data["8ch_INT8_32B"]["sub_minus_neg"], q_data["8ch_INT8_32B"]["tpr_at_1pct_fpr_pct"], "#4C9675"),
        ("4ch FP16", 32, q_data["4ch_FP16_32B"]["sub_minus_neg"], q_data["4ch_FP16_32B"]["tpr_at_1pct_fpr_pct"], "#A6A6A6"),
        ("8ch INT4", 16, q_data["8ch_INT4_16B"]["sub_minus_neg"], q_data["8ch_INT4_16B"]["tpr_at_1pct_fpr_pct"], "#4A7FD4"),
    ]
    parts.append(f'<text x="{px2 + 14}" y="112" class="lbl" font-weight="600">Key Storage vs. Separation Margin (θ = 0.5 rad)</text>')
    parts.append(f'<text x="{px2 + 14}" y="125" class="muted">Width = Bytes/Key (smaller is better)  |  Right = Δ &amp; TPR@1%FPR</text>')

    bx_start = px2 + 78
    max_bw = 132
    for i, (name, bpk, margin, tpr, col) in enumerate(q_rows):
        ry = 140 + i * 36
        bw = (bpk / 64.0) * max_bw
        # Row highlight for 8ch INT4
        if name == "8ch INT4":
            parts.append(f'<rect x="{px2 + 10}" y="{ry - 6}" width="328" height="30" rx="0" fill="#EDF3FB"/>')
        parts.append(f'<text x="{px2 + 72}" y="{ry + 12}" text-anchor="end" class="lbl" font-weight="{"600" if name == "8ch INT4" else "400"}">{name}</text>')
        parts.append(f'<rect x="{bx_start}" y="{ry + 1}" width="{bw:.1f}" height="15" rx="0" fill="{col}"/>')
        parts.append(f'<text x="{bx_start + bw + 5:.1f}" y="{ry + 12}" class="val">{bpk}B</text>')
        parts.append(
            f'<text x="{px2 + 332}" y="{ry + 12}" text-anchor="end" class="val">Δ={margin:.3f} · {tpr:.2f}%</text>'
        )

    # Divider inside Panel 02
    parts.append(f'<line x1="{px2 + 14}" y1="292" x2="{px2 + 334}" y2="292" stroke="#DCDCDC" stroke-width="1"/>')
    parts.append(f'<text x="{px2 + 14}" y="310" class="lbl" font-weight="600">FP16 / Parallel Tree Max L2 Drift (16B Composition)</text>')

    drift_rows = [
        ("FP16 Seq (no renorm)", fp_data["fp16_seq_no_renorm_max_l2_err"], "#A6A6A6"),
        ("FP16 Parallel Tree", fp_data["fp16_tree_parallel_max_l2_err"], "#E58343"),
        ("FP16 Seq (renorm /4)", fp_data["fp16_seq_renorm4_max_l2_err"], "#4C9675"),
        ("FP32 Seq (reference)", fp_data["fp32_seq_max_l2_err"], "#4A7FD4"),
    ]
    dx_start = px2 + 128
    max_dw = 148
    for i, (dname, dval, dcol) in enumerate(drift_rows):
        ry = 322 + i * 21
        dw = max(2.5, (dval / 0.0036) * max_dw)
        parts.append(f'<text x="{px2 + 122}" y="{ry + 10}" text-anchor="end" class="muted">{dname}</text>')
        parts.append(f'<rect x="{dx_start}" y="{ry + 1}" width="{dw:.1f}" height="10" rx="0" fill="{dcol}"/>')
        lbl_val = f"{dval:.1e}" if dval < 1e-4 else f"{dval:.5f}"
        parts.append(f'<text x="{dx_start + dw + 5:.1f}" y="{ry + 10}" class="val">{lbl_val}</text>')

    # =========================================================================
    # PANEL 03: Stage B Real EN/JA/Py Retrieval (head_ins Top-1 & Mean Top-1)
    # =========================================================================
    x3, y3, pw3, ph3 = 804, 114, 296, 206

    def sy3(pct: float) -> float:
        return y3 + (105.0 - pct) / 105.0 * ph3

    for yt in [0, 20, 40, 60, 80, 100]:
        yy = sy3(yt)
        parts.append(f'<line x1="{x3}" y1="{yy:.1f}" x2="{x3 + pw3}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        parts.append(f'<text x="{x3 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}%</text>')

    parts.append(f'<rect x="{x3}" y="{y3}" width="{pw3}" height="{ph3}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    parts.append(
        f'<text x="{x3 - 38}" y="{y3 + ph3 / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 {x3 - 38} {y3 + ph3 / 2:.1f})">head_ins Top-1 (%)</text>'
    )

    groups = [
        ("Fixed-5B", "fixed_5b", st_b["fixed_5b"]["s1_simple"]["boundary_resync_pct"]),
        ("CDC", "cdc", st_b["cdc"]["s1_simple"]["boundary_resync_pct"]),
        ("E-CPBC", "ecpbc", st_b["ecpbc"]["s1_simple"]["boundary_resync_pct"]),
    ]
    keys = [
        ("s1_simple", "#B0B0B0", "S¹"),
        ("random", "#7E6BC4", "Haar"),
        ("small_int8", "#4A7FD4", "Small-θ INT8"),
    ]
    gw = pw3 / 3.0
    bw3 = 22
    gap3 = 5

    for gi, (glabel, gkey, resync) in enumerate(groups):
        gx_center = x3 + gi * gw + gw / 2.0
        total_w = len(keys) * bw3 + (len(keys) - 1) * gap3
        gx0 = gx_center - total_w / 2.0
        for ki, (kname, kcol, _) in enumerate(keys):
            val = st_b[gkey][kname]["head_ins_top1_pct"]
            bx = gx0 + ki * (bw3 + gap3)
            by = sy3(val)
            bh = (y3 + ph3) - by
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw3}" height="{bh:.1f}" rx="0" fill="{kcol}"/>')
            vstr = f"{val:.1f}" if val < 99.5 else f"{val:.1f}"
            parts.append(f'<text x="{bx + bw3 / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val" style="font-size:8px;">{vstr}</text>')

        # X-axis group label + boundary resync sublabel + mean Top-1
        parts.append(f'<text x="{gx_center:.1f}" y="{y3 + ph3 + 15}" text-anchor="middle" class="lbl" font-weight="600">{glabel}</text>')
        parts.append(f'<text x="{gx_center:.1f}" y="{y3 + ph3 + 27}" text-anchor="middle" class="muted">Resync {resync:.1f}%</text>')
        m_top1 = st_b[gkey]["small_int8"]["mean_top1_pct"]
        parts.append(f'<text x="{gx_center:.1f}" y="{y3 + ph3 + 38}" text-anchor="middle" class="muted" style="fill:#4A7FD4;">Mean {m_top1:.2f}%</text>')

    # Legend for Panel 03 at bottom
    ly3 = y3 + ph3 + 60
    leg3 = [
        (782, "#B0B0B0", "S¹ Simple"),
        (868, "#7E6BC4", "Haar Random"),
        (968, "#4A7FD4", "Small-θ INT8 (32B)"),
    ]
    for lx, lcol, ltxt in leg3:
        parts.append(f'<rect x="{lx}" y="{ly3 - 7}" width="8" height="8" rx="0" fill="{lcol}"/>')
        parts.append(f'<text x="{lx + 11}" y="{ly3}" class="muted">{ltxt}</text>')

    # Bottom minimal source line
    parts.append(
        '<text x="24" y="428" class="foot">CPU-only reproducible benchmark (results_v04_geometry_and_retrieval.json): 10,000 × 16B pairs (A1/A2) and 64 unique 48B EN/JA/Py passages × 4 edits × 3 seeds (B).</text>'
    )

    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")

    # Render 2x PNG via PyMuPDF
    doc = fitz.open(str(SVG_PATH))
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    pix.save(str(PNG_PATH))
    doc.close()
    print(f"Wrote {SVG_PATH.name} and {PNG_PATH.name} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
