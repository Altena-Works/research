"""
Generate Figure 6 for Phase-CP + E-CPBC v0.5:
  (01) Calibrated theta*(L) = arccos(L^(-1/(2*(L-1)))) & 0.425 vs 0.500 rad gain
  (02) 2,000-Candidate Real Retrieval (Packed 16B INT4) vs Key Storage Ratio
  (03) Real NVIDIA L4 GPU Stage C: Free-Generation Throughput vs Held-Out BPB

Design rules:
  - Pure white base (#FFFFFF), crisp 0px corners (rx="0")
  - Monochrome-first with surgical low-saturation accents
  - Light-weight sans-serif title (Segoe UI Light, font-weight="300")
  - Pure typographic KPI strip (no card chrome)
  - Numbered panels (01, 02, 03) with short right-aligned category tags
"""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
RES_CPU = BASE_DIR / "results" / "results_v05_retrieval_and_int4.json"
RES_GPU = BASE_DIR / "results" / "results_v05_gpu_stage_c.json"
FIGS_DIR = BASE_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
SVG_PATH = FIGS_DIR / "fig6_v05_pareto_and_gpu_stage_c.svg"
PNG_PATH = FIGS_DIR / "fig6_v05_pareto_and_gpu_stage_c.png"


def main() -> None:
    cpu = json.loads(RES_CPU.read_text(encoding="utf-8"))
    gpu = json.loads(RES_GPU.read_text(encoding="utf-8"))
    st_b = cpu["stage_b_2000_candidate_retrieval_and_int4"]
    ang = cpu["angle_calibration_theta_star"]
    arms = gpu["arms"]

    W, H = 1140, 444
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, Helvetica, sans-serif">'
    )
    parts.append(
        """<defs>
  <style>
    text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1A1A1A; }
    .title { font-family: 'Segoe UI Light', 'Segoe UI', Arial, sans-serif; font-size: 16.5px; font-weight: 300; letter-spacing: -0.2px; }
    .kpi-val { font-size: 14.5px; font-weight: 600; fill: #1A1A1A; }
    .kpi-lbl { font-size: 9.0px; fill: #636363; }
    .p-num { font-size: 11px; font-weight: 600; fill: #4A7FD4; }
    .p-title { font-size: 11.2px; font-weight: 600; fill: #1A1A1A; }
    .p-tag { font-size: 8.6px; font-weight: 500; fill: #636363; letter-spacing: 0.3px; }
    .ax { font-size: 8.8px; fill: #636363; }
    .lbl { font-size: 9.0px; fill: #1A1A1A; }
    .val { font-size: 8.5px; font-weight: 600; fill: #1A1A1A; }
    .muted { font-size: 8.2px; fill: #636363; }
    .foot { font-size: 8.3px; fill: #636363; }
  </style>
</defs>"""
    )

    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')

    # Header: light-weight title + pure typographic KPI strip
    parts.append(
        '<text x="24" y="34" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Phase-CP v0.5: Angle Calibration, 2k-Index Packed INT4 Pareto &amp; L4 GPU Free-Gen</text>'
    )
    kpis = [
        (716, "96.17%", "2k-Idx Packed INT4"),
        (856, "794.1 B/s", "L4 Free-Gen (3.10×)"),
        (996, "+10.3 pp", "θ=0.425 vs 0.500"),
    ]
    for idx, (kx, kv, kl) in enumerate(kpis):
        if idx > 0:
            parts.append(f'<line x1="{kx - 14}" y1="15" x2="{kx - 14}" y2="41" stroke="#DCDCDC" stroke-width="1"/>')
        parts.append(f'<text x="{kx}" y="28" class="kpi-val">{kv}</text>')
        parts.append(f'<text x="{kx}" y="40" class="kpi-lbl">{kl}</text>')

    parts.append('<line x1="24" y1="52" x2="1116" y2="52" stroke="#DCDCDC" stroke-width="1"/>')

    panels = [
        (24, 348, "01", "Calibrated θ*(L) Margin & Gain", "ANGLE · L=5/16/48"),
        (388, 356, "02", "2,000-Idx Retrieval vs Storage", "PACKED 16B INT4"),
        (760, 356, "03", "Real L4 GPU Free-Gen vs BPB", "STAGE C · BF16"),
    ]
    py_top, py_h = 64, 352
    for px, pw, pnum, ptitle, ptag in panels:
        parts.append(f'<rect x="{px}" y="{py_top}" width="{pw}" height="{py_h}" rx="0" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>')
        parts.append(f'<rect x="{px}" y="{py_top}" width="{pw}" height="28" rx="0" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>')
        parts.append(f'<text x="{px + 10}" y="{py_top + 18}" class="p-num">{pnum}</text>')
        parts.append(f'<text x="{px + 29}" y="{py_top + 18}" class="p-title">{ptitle}</text>')
        parts.append(f'<text x="{px + pw - 10}" y="{py_top + 17.5}" text-anchor="end" class="p-tag">{ptag}</text>')

    # =========================================================================
    # PANEL 01: Angle margin at L=5, 16, 48 + 0.425 vs 0.500 head_ins comparison
    # =========================================================================
    px1 = 24
    parts.append(f'<text x="{px1 + 14}" y="110" class="lbl" font-weight="600">Analytic θ*(L) Margin vs. Fixed θ=0.500 rad</text>')
    ang_rows = [
        ("L=5  (θ*=0.613)", ang["L=5"]["sweep"]["0.6133"]["margin"], ang["L=5"]["sweep"]["0.5000"]["margin"]),
        ("L=16 (θ*=0.423)", ang["L=16"]["sweep"]["0.4233"]["margin"], ang["L=16"]["sweep"]["0.5000"]["margin"]),
        ("L=48 (θ*=0.285)", ang["L=48"]["sweep"]["0.2850"]["margin"], ang["L=48"]["sweep"]["0.5000"]["margin"]),
    ]
    bx1 = px1 + 114
    max_w1 = 172
    for i, (albl, m_opt, m_50) in enumerate(ang_rows):
        ry = 124 + i * 38
        parts.append(f'<text x="{px1 + 108}" y="{ry + 12}" text-anchor="end" class="muted">{albl}</text>')
        w_opt = (m_opt / 0.95) * max_w1
        w_50 = (m_50 / 0.95) * max_w1
        parts.append(f'<rect x="{bx1}" y="{ry}" width="{w_opt:.1f}" height="10" rx="0" fill="#4A7FD4"/>')
        parts.append(f'<text x="{bx1 + w_opt + 5:.1f}" y="{ry + 9}" class="val">{m_opt:.3f}</text>')
        parts.append(f'<rect x="{bx1}" y="{ry + 12}" width="{w_50:.1f}" height="10" rx="0" fill="#B8B8B8"/>')
        parts.append(f'<text x="{bx1 + w_50 + 5:.1f}" y="{ry + 21}" class="muted">{m_50:.3f}</text>')

    parts.append(f'<line x1="{px1 + 14}" y1="244" x2="{px1 + 334}" y2="244" stroke="#DCDCDC" stroke-width="1"/>')
    parts.append(f'<text x="{px1 + 14}" y="262" class="lbl" font-weight="600">2k-Idx Packed INT4 head_ins: 0.425 vs 0.500</text>')
    hi_rows = [
        ("Fixed-5B", st_b["fixed_5b"]["keys"]["small_0425_packed_int4"]["head_ins_pct"], st_b["fixed_5b"]["keys"]["small_0500_packed_int4"]["head_ins_pct"]),
        ("Causal-ECPBC", st_b["learned_causal_ecpbc"]["keys"]["small_0425_packed_int4"]["head_ins_pct"], st_b["learned_causal_ecpbc"]["keys"]["small_0500_packed_int4"]["head_ins_pct"]),
        ("Fixed-24B", st_b["fixed_24b"]["keys"]["small_0425_packed_int4"]["head_ins_pct"], st_b["fixed_24b"]["keys"]["small_0500_packed_int4"]["head_ins_pct"]),
    ]
    for i, (hlbl, v425, v500) in enumerate(hi_rows):
        ry = 274 + i * 36
        parts.append(f'<text x="{px1 + 92}" y="{ry + 12}" text-anchor="end" class="muted">{hlbl}</text>')
        w4 = (v425 / 100.0) * 180
        w5 = (v500 / 100.0) * 180
        parts.append(f'<rect x="{px1 + 98}" y="{ry}" width="{w4:.1f}" height="10" rx="0" fill="#4C9675"/>')
        parts.append(f'<text x="{px1 + 98 + w4 + 5:.1f}" y="{ry + 9}" class="val">{v425:.1f}%</text>')
        parts.append(f'<rect x="{px1 + 98}" y="{ry + 12}" width="{w5:.1f}" height="10" rx="0" fill="#B8B8B8"/>')
        parts.append(f'<text x="{px1 + 98 + w5 + 5:.1f}" y="{ry + 21}" class="muted">{v500:.1f}%</text>')

    # Legend Panel 01 bottom
    parts.append(f'<rect x="{px1 + 16}" y="393" width="7" height="7" rx="0" fill="#4A7FD4"/>')
    parts.append(f'<text x="{px1 + 26}" y="400" class="muted">θ*(L) / 0.425</text>')
    parts.append(f'<rect x="{px1 + 112}" y="393" width="7" height="7" rx="0" fill="#4C9675"/>')
    parts.append(f'<text x="{px1 + 122}" y="400" class="muted">0.425 INT4</text>')
    parts.append(f'<rect x="{px1 + 196}" y="393" width="7" height="7" rx="0" fill="#B8B8B8"/>')
    parts.append(f'<text x="{px1 + 206}" y="400" class="muted">v0.4 θ=0.500</text>')

    # =========================================================================
    # PANEL 02: Scatter/Pareto of Key Storage Ratio (x) vs 2,000-Idx Packed INT4 Mean Top-1 (y)
    # =========================================================================
    x2, y2, pw2, ph2 = 438, 112, 286, 224
    xmin2, xmax2 = 0.4, 3.65
    ymin2, ymax2 = 78.0, 100.5

    def sx2(v: float) -> float:
        return x2 + (v - xmin2) / (xmax2 - xmin2) * pw2

    def sy2(v: float) -> float:
        return y2 + (ymax2 - v) / (ymax2 - ymin2) * ph2

    for yt in [80, 85, 90, 95, 100]:
        yy = sy2(yt)
        parts.append(f'<line x1="{x2}" y1="{yy:.1f}" x2="{x2 + pw2}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        parts.append(f'<text x="{x2 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}%</text>')
    for xt in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        xx = sx2(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{y2}" x2="{xx:.1f}" y2="{y2 + ph2}" stroke="#F4F4F4" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y2 + ph2 + 14}" text-anchor="middle" class="ax">{xt:g}×</text>')

    parts.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    parts.append(f'<text x="{x2 + pw2 / 2:.1f}" y="{y2 + ph2 + 29}" text-anchor="middle" class="ax">Packed 16B INT4 Key Bytes / Raw Text (smaller = better)</text>')
    parts.append(f'<text x="{x2 - 36}" y="{y2 + ph2 / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 {x2 - 36} {y2 + ph2 / 2:.1f})">2k-Idx Mean Top-1 (%)</text>')

    # Fixed-K curve (24B -> 16B -> 12B -> 8B -> 5B)
    fixed_seq = ["fixed_24b", "fixed_16b", "fixed_12b", "fixed_8b", "fixed_5b"]
    f_pts = []
    for fk in fixed_seq:
        r = st_b[fk]
        f_pts.append(f"{sx2(r['storage_int4_16B_key_only_vs_raw_x']):.1f},{sy2(r['keys']['small_0425_packed_int4']['mean_top1_pct']):.1f}")
    parts.append(f'<polyline fill="none" stroke="#8E8E8E" stroke-width="1.5" stroke-dasharray="4,2" points="{" ".join(f_pts)}"/>')

    pts_cfg = [
        ("fixed_24b", "F-24B", "#636363", 8, 4),
        ("fixed_16b", "F-16B", "#636363", -34, -8),
        ("fixed_12b", "F-12B", "#636363", 8, 4),
        ("fixed_8b", "F-8B", "#636363", 8, 12),
        ("fixed_5b", "F-5B", "#636363", -14, -10),
        ("cdc", "CDC", "#E58343", 8, -4),
        ("utf8_heuristic", "UTF8-Heur (96.0%)", "#4A7FD4", -96, -10),
        ("learned_causal_ecpbc", "Causal-ECPBC", "#7E6BC4", -66, 14),
    ]
    for k, lbl, col, dx, dy in pts_cfg:
        r = st_b[k]
        cx = sx2(r["storage_int4_16B_key_only_vs_raw_x"])
        cy = sy2(r["keys"]["small_0425_packed_int4"]["mean_top1_pct"])
        sz = 8 if k == "utf8_heuristic" else 6.5
        parts.append(f'<rect x="{cx - sz / 2:.1f}" y="{cy - sz / 2:.1f}" width="{sz}" height="{sz}" rx="0" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
        parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" class="val" style="font-size:8.0px; fill:{col};">{lbl}</text>')

    parts.append('<text x="402" y="400" class="muted">Bit-packed uint8 nibbles (16 B/key); F-24B = 0.70× raw.</text>')

    # =========================================================================
    # PANEL 03: Real NVIDIA L4 GPU Stage C — Free-Gen Throughput (bars) + BPB labels
    # =========================================================================
    x3, y3, pw3, ph3 = 810, 112, 290, 212
    ymax3 = 900.0

    def sy3(v: float) -> float:
        return y3 + (ymax3 - v) / ymax3 * ph3

    for yt in [0, 200, 400, 600, 800]:
        yy = sy3(yt)
        parts.append(f'<line x1="{x3}" y1="{yy:.1f}" x2="{x3 + pw3}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        parts.append(f'<text x="{x3 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}</text>')

    parts.append(f'<rect x="{x3}" y="{y3}" width="{pw3}" height="{ph3}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    parts.append(f'<text x="{x3 - 38}" y="{y3 + ph3 / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 {x3 - 38} {y3 + ph3 / 2:.1f})">L4 Free-Gen (B/s)</text>')

    g_arms = [
        ("Byte\nK=1", "byte_lm_k1", "#9A9A9A"),
        ("Causal\nECPBC", "learned_causal_ecpbc_su2_cond", "#7E6BC4"),
        ("Fixed\n5B", "fixed_5b_su2_cond", "#4C9675"),
        ("Fixed\n12B", "fixed_12b_su2_cond", "#E58343"),
        ("Fixed\n24B", "fixed_24b_su2_cond", "#4A7FD4"),
    ]
    slot = pw3 / len(g_arms)
    bw3 = 34
    for i, (glbl, gkey, gcol) in enumerate(g_arms):
        r = arms[gkey]
        bps = r["free_gen_bytes_per_sec"]
        bpb = r["mean_bpb"]
        cx = x3 + i * slot + slot / 2.0
        by = sy3(bps)
        bh = (y3 + ph3) - by
        parts.append(f'<rect x="{cx - bw3 / 2:.1f}" y="{by:.1f}" width="{bw3}" height="{bh:.1f}" rx="0" fill="{gcol}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 14:.1f}" text-anchor="middle" class="val">{bps:.0f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="muted" style="font-size:7.6px;">BPB {bpb:.2f}</text>')
        l1, l2 = glbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{y3 + ph3 + 14}" text-anchor="middle" class="lbl" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y3 + ph3 + 25}" text-anchor="middle" class="muted">{l2}</text>')

    parts.append('<text x="774" y="384" class="muted">Cond-GRU test PASS (Δ=0.674); eager PyTorch B=1</text>')
    parts.append('<text x="774" y="397" class="muted">hits 794.1 B/s (3.10×), below 5,000 B/s fused target.</text>')

    parts.append(
        '<text x="24" y="432" class="foot">Reproducible artifacts: results_v05_retrieval_and_int4.json (disjoint 2,000-passage EN/JA/Py index) &amp; results_v05_gpu_stage_c.json (NVIDIA L4 BF16, 6.3–6.6M params).</text>'
    )
    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")

    doc = pymupdf.open(str(SVG_PATH))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    pix.save(str(PNG_PATH))
    doc.close()
    print(f"Wrote {SVG_PATH.name} and {PNG_PATH.name} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
