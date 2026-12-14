"""
Generate 5 Independent, Single-Purpose Publication Figures for Phase-CP & E-CPBC v0.6:
  - fig01_margin.{svg,png}    : Analytic theta*(L) vs fixed theta=0.500 synthetic margin
  - fig02_insertion.{svg,png} : Shared-axis 3-seed prefix-insertion Top-1 (0.425 vs 0.500 rad)
  - fig03_storage.{svg,png}   : Persistent INT4 key storage vs 2,000-passage Top-1 (no false frontier line)
  - fig04_speed.{svg,png}     : Matched-512B 5-trial relative free-generation speed ratio (Byte-LM = 1.00x)
  - fig05_bpb.{svg,png}       : Held-out 3-domain Mean BPB in identical arm order as Figure 4

Design rules:
  - Pure white #FFFFFF base, crisp rx="0" corners, monochrome-first with muted accents
  - Light-weight sans-serif title (Segoe UI Light, font-weight="300"), NO dashboard KPI banners
  - Each figure answers ONE question cleanly and sits beside its corresponding section
"""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
RES_V05 = BASE_DIR / "results" / "results_v05_retrieval_and_int4.json"
RES_CPU = BASE_DIR / "results" / "results_v06_retrieval_and_int4.json"
RES_GPU = BASE_DIR / "results" / "results_v06_gpu_stage_c.json"
FIGS_DIR = BASE_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

STYLE = """<defs>
  <style>
    text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1A1A1A; }
    .title { font-family: 'Segoe UI Light', 'Segoe UI', Arial, sans-serif; font-size: 14.5px; font-weight: 300; }
    .ax { font-size: 9.2px; fill: #636363; }
    .lbl { font-size: 9.4px; fill: #1A1A1A; }
    .val { font-size: 8.8px; font-weight: 600; fill: #1A1A1A; }
    .muted { font-size: 8.6px; fill: #636363; }
  </style>
</defs>"""


def save_svg_png(stem: str, svg_str: str) -> None:
    sp = FIGS_DIR / f"{stem}.svg"
    pp = FIGS_DIR / f"{stem}.png"
    sp.write_text(svg_str, encoding="utf-8")
    doc = pymupdf.open(str(sp))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    pix.save(str(pp))
    doc.close()
    print(f"[OK] {sp.name} + {pp.name} ({pix.width}x{pix.height})")


def make_fig01_margin(v05: dict) -> None:
    ang = v05["angle_calibration_theta_star"]
    W, H = 640, 260
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">', STYLE]
    p.append(f'<rect width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')
    p.append('<text x="20" y="26" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Synthetic Separation Margin: Analytic θ*(L) vs. Fixed θ = 0.500 rad</text>')
    p.append('<line x1="20" y1="36" x2="620" y2="36" stroke="#DCDCDC" stroke-width="1"/>')

    rows = [
        ("L = 5  (θ* = 0.613 rad)", ang["L=5"]["sweep"]["0.6133"]["margin"], ang["L=5"]["sweep"]["0.5000"]["margin"]),
        ("L = 16 (θ* = 0.423 rad)", ang["L=16"]["sweep"]["0.4233"]["margin"], ang["L=16"]["sweep"]["0.5000"]["margin"]),
        ("L = 48 (θ* = 0.285 rad)", ang["L=48"]["sweep"]["0.2850"]["margin"], ang["L=48"]["sweep"]["0.5000"]["margin"]),
    ]
    x0, bw_max = 175, 380
    for i, (lbl, m_opt, m_50) in enumerate(rows):
        y = 62 + i * 54
        p.append(f'<text x="{x0 - 10}" y="{y + 18}" text-anchor="end" class="lbl">{lbl}</text>')
        w1 = (m_opt / 1.0) * bw_max
        w2 = (m_50 / 1.0) * bw_max
        p.append(f'<rect x="{x0}" y="{y}" width="{w1:.1f}" height="15" rx="0" fill="#4A7FD4"/>')
        p.append(f'<text x="{x0 + w1 + 6:.1f}" y="{y + 11.5}" class="val">{m_opt:.4f}</text>')
        p.append(f'<rect x="{x0}" y="{y + 18}" width="{w2:.1f}" height="15" rx="0" fill="#B8B8B8"/>')
        p.append(f'<text x="{x0 + w2 + 6:.1f}" y="{y + 29.5}" class="muted">{m_50:.4f}</text>')

    p.append('<rect x="175" y="232" width="9" height="9" rx="0" fill="#4A7FD4"/><text x="189" y="240" class="muted">Analytic θ*(L)</text>')
    p.append('<rect x="295" y="232" width="9" height="9" rx="0" fill="#B8B8B8"/><text x="309" y="240" class="muted">Fixed θ = 0.500 rad</text>')
    p.append("</svg>")
    save_svg_png("fig01_margin", "\n".join(p))


def make_fig02_insertion(cpu: dict) -> None:
    sb = cpu["stage_b_9arms_shared_axes_3seed"]
    W, H = 680, 290
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">', STYLE]
    p.append(f'<rect width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')
    p.append('<text x="20" y="26" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Prefix-Insertion Top-1 under Shared Axes (3 Seeds, Packed INT4)</text>')
    p.append('<line x1="20" y1="36" x2="660" y2="36" stroke="#DCDCDC" stroke-width="1"/>')

    x0, y0, pw, ph = 62, 54, 588, 178
    def sy(v: float) -> float:
        return y0 + (106.0 - v) / 71.0 * ph

    for yt in [40, 60, 80, 100]:
        yy = sy(yt)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p.append(f'<text x="{x0 - 8}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}%</text>')
    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    p.append(f'<text x="18" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 18 {y0 + ph / 2:.1f})">head_ins Top-1 (%)</text>')

    arms = [
        ("UTF8-Heur", "utf8_heuristic"),
        ("CDC", "cdc"),
        ("Fixed-5B", "fixed_5b"),
        ("ECPBC-Car", "causal_ecpbc_carryover"),
        ("ECPBC-Res", "causal_ecpbc_reset"),
        ("Fixed-12B", "fixed_12b"),
        ("Fixed-24B", "fixed_24b"),
    ]
    slot = pw / len(arms)
    bw = 22
    for i, (lbl, k) in enumerate(arms):
        cx = x0 + i * slot + slot / 2.0
        m4 = sb[k]["packed_int4_0425_3seed"]
        m5 = sb[k]["packed_int4_0500_3seed"]
        for off, val, sd, col in [(-bw - 2, m4["head_ins_pct"], m4["head_ins_pct_sd"], "#4A7FD4"), (2, m5["head_ins_pct"], m5["head_ins_pct_sd"], "#B8B8B8")]:
            bx = cx + off
            by = sy(val)
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{y0 + ph - by:.1f}" rx="0" fill="{col}"/>')
            y_top = by
            if sd > 0.05:
                y_hi, y_lo = sy(min(100.0, val + sd)), sy(max(36.0, val - sd))
                y_top = y_hi
                mx = bx + bw / 2.0
                p.append(f'<line x1="{mx:.1f}" y1="{y_hi:.1f}" x2="{mx:.1f}" y2="{y_lo:.1f}" stroke="#1A1A1A" stroke-width="1"/>')
                p.append(f'<line x1="{mx - 3:.1f}" y1="{y_hi:.1f}" x2="{mx + 3:.1f}" y2="{y_hi:.1f}" stroke="#1A1A1A" stroke-width="1"/>')
                p.append(f'<line x1="{mx - 3:.1f}" y1="{y_lo:.1f}" x2="{mx + 3:.1f}" y2="{y_lo:.1f}" stroke="#1A1A1A" stroke-width="1"/>')
            p.append(f'<text x="{bx + bw / 2:.1f}" y="{y_top - 4:.1f}" text-anchor="middle" class="val" style="font-size:7.6px;">{val:.1f}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" class="lbl" style="font-size:8.6px;">{lbl}</text>')

    p.append('<rect x="62" y="266" width="9" height="9" rx="0" fill="#4A7FD4"/><text x="76" y="274" class="muted">θ = 0.425 rad (mean ± 1 SD across 3 shared-axis seeds)</text>')
    p.append('<rect x="382" y="266" width="9" height="9" rx="0" fill="#B8B8B8"/><text x="396" y="274" class="muted">θ = 0.500 rad (identical axes)</text>')
    p.append("</svg>")
    save_svg_png("fig02_insertion", "\n".join(p))


def make_fig03_storage(cpu: dict) -> None:
    sb = cpu["stage_b_9arms_shared_axes_3seed"]
    W, H = 640, 290
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">', STYLE]
    p.append(f'<rect width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')
    p.append('<text x="20" y="26" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Persistent Packed INT4 Key Storage vs. 2,000-Passage Mean Top-1</text>')
    p.append('<line x1="20" y1="36" x2="620" y2="36" stroke="#DCDCDC" stroke-width="1"/>')

    x0, y0, pw, ph = 64, 52, 540, 182
    xmin, xmax, ymin, ymax = 0.4, 4.15, 78.0, 99.0
    def sx(v: float) -> float: return x0 + (v - xmin) / (xmax - xmin) * pw
    def sy(v: float) -> float: return y0 + (ymax - v) / (ymax - ymin) * ph

    for yt in [80, 85, 90, 95]:
        yy = sy(yt)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p.append(f'<text x="{x0 - 8}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}%</text>')
    for xt in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        xx = sx(xt)
        p.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0 + ph}" stroke="#F4F4F4" stroke-width="1"/>')
        p.append(f'<text x="{xx:.1f}" y="{y0 + ph + 14}" text-anchor="middle" class="ax">{xt:g}×</text>')
    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    p.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 30}" text-anchor="middle" class="ax">Persistent Packed INT4 Key Bytes / Raw Text (excluding temporary search buffers)</text>')
    p.append(f'<text x="18" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 18 {y0 + ph / 2:.1f})">Mean Top-1 (%)</text>')

    # Pure scatter (NO line connecting discrete Fixed-K points!) — labels auto-derived from JSON
    pts = [
        ("fixed_24b", "Fixed-24B", "#636363", 8, 3),
        ("fixed_16b", "Fixed-16B", "#636363", 8, 3),
        ("fixed_12b", "Fixed-12B", "#636363", 8, 3),
        ("fixed_8b", "Fixed-8B", "#636363", 8, 9),
        ("fixed_5b", "Fixed-5B", "#636363", 8, 3),
        ("cdc", "CDC", "#E58343", -72, -8),
        ("utf8_heuristic", "UTF8-Heuristic", "#4A7FD4", -18, -10),
        ("causal_ecpbc_reset", "ECPBC-Reset", "#7E6BC4", -98, 12),
        ("causal_ecpbc_carryover", "ECPBC-Carry", "#4C9675", -104, -8),
    ]
    for k, name_lbl, col, dx, dy in pts:
        r = sb[k]
        val_t1 = r["packed_int4_0425_3seed"]["mean_top1_pct"]
        lbl = f"{name_lbl} ({val_t1:.1f}%)"
        cx = sx(r["storage_persistent_key_only_vs_raw_x"])
        cy = sy(val_t1)
        sz = 8.5 if k == "utf8_heuristic" else 7.0
        p.append(f'<rect x="{cx - sz / 2:.1f}" y="{cy - sz / 2:.1f}" width="{sz}" height="{sz}" rx="0" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
        p.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" class="val" style="font-size:8.2px; fill:{col};">{lbl}</text>')
    p.append("</svg>")
    save_svg_png("fig03_storage", "\n".join(p))


def make_fig04_speed(gpu: dict) -> None:
    arms = gpu["arms"]
    W, H = 640, 275
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">', STYLE]
    p.append(f'<rect width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')
    p.append('<text x="20" y="26" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Relative Free-Generation Speed Ratio (512B Exact, 5 Trials, Byte-LM = 1.00×)</text>')
    p.append('<line x1="20" y1="36" x2="620" y2="36" stroke="#DCDCDC" stroke-width="1"/>')

    x0, y0, pw, ph = 62, 54, 548, 166
    ymax = 4.4
    def sy(v: float) -> float: return y0 + (ymax - v) / ymax * ph

    for yt in [0, 1, 2, 3, 4]:
        yy = sy(yt)
        col_g = "#CCCCCC" if yt == 1 else "#EFEFEF"
        dash = ' stroke-dasharray="3,2"' if yt == 1 else ""
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="1"{dash}/>')
        p.append(f'<text x="{x0 - 8}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt}.0×</text>')
    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    p.append(f'<text x="18" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 18 {y0 + ph / 2:.1f})">Speed Ratio (× Byte-LM)</text>')

    order = [
        ("byte_lm_k1", "Byte-LM\n(K=1)", "#9A9A9A"),
        ("utf8_heuristic_su2_cond", "UTF8-Heur\nSU(2)", "#5C8A6D"),
        ("fixed_5b_su2_cond", "Fixed-5B\nSU(2)", "#4C9675"),
        ("fixed_12b_su2_cond", "Fixed-12B\nSU(2)", "#E58343"),
        ("causal_ecpbc_su2_cond", "ECPBC\nSU(2)", "#7E6BC4"),
        ("fixed_24b_su2_cond", "Fixed-24B\nSU(2)", "#4A7FD4"),
        ("fixed_24b_stdemb_cond", "Fixed-24B\nStdEmb", "#2F5B9E"),
    ]
    slot = pw / len(order)
    bw = 36
    for i, (k, lbl, col) in enumerate(order):
        r = arms[k]
        med = r["rel_speed_median_x"]
        lo, hi = r["rel_speed_iqr_x"]
        cx = x0 + i * slot + slot / 2.0
        by = sy(med)
        p.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw}" height="{y0 + ph - by:.1f}" rx="0" fill="{col}"/>')
        if hi > lo:
            p.append(f'<line x1="{cx:.1f}" y1="{sy(hi):.1f}" x2="{cx:.1f}" y2="{sy(lo):.1f}" stroke="#1A1A1A" stroke-width="1.3"/>')
            p.append(f'<line x1="{cx - 4:.1f}" y1="{sy(hi):.1f}" x2="{cx + 4:.1f}" y2="{sy(hi):.1f}" stroke="#1A1A1A" stroke-width="1.3"/>')
            p.append(f'<line x1="{cx - 4:.1f}" y1="{sy(lo):.1f}" x2="{cx + 4:.1f}" y2="{sy(lo):.1f}" stroke="#1A1A1A" stroke-width="1.3"/>')
        p.append(f'<text x="{cx:.1f}" y="{sy(hi) - 5:.1f}" text-anchor="middle" class="val">{med:.2f}×</text>')
        l1, l2 = lbl.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" class="lbl" font-weight="600">{l1}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y0 + ph + 27}" text-anchor="middle" class="muted">{l2}</text>')
    p.append("</svg>")
    save_svg_png("fig04_speed", "\n".join(p))


def make_fig05_bpb(gpu: dict) -> None:
    arms = gpu["arms"]
    W, H = 640, 275
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">', STYLE]
    p.append(f'<rect width="{W}" height="{H}" rx="0" fill="#FFFFFF"/>')
    p.append('<text x="20" y="26" class="title" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300">Held-Out 3-Domain Mean BPB (Lower is Better; Identical Arm Order)</text>')
    p.append('<line x1="20" y1="36" x2="620" y2="36" stroke="#DCDCDC" stroke-width="1"/>')

    x0, y0, pw, ph = 62, 54, 548, 166
    ymin, ymax = 3.0, 5.15
    def sy(v: float) -> float: return y0 + (ymax - v) / (ymax - ymin) * ph

    for yt in [3.0, 3.5, 4.0, 4.5, 5.0]:
        yy = sy(yt)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p.append(f'<text x="{x0 - 8}" y="{yy + 3:.1f}" text-anchor="end" class="ax">{yt:.1f}</text>')
    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="0" fill="none" stroke="#B8B8B8" stroke-width="1"/>')
    p.append(f'<text x="18" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="ax" transform="rotate(-90 18 {y0 + ph / 2:.1f})">Mean BPB ↓</text>')

    order = [
        ("byte_lm_k1", "Byte-LM\n(K=1)", "#9A9A9A"),
        ("utf8_heuristic_su2_cond", "UTF8-Heur\nSU(2)", "#5C8A6D"),
        ("fixed_5b_su2_cond", "Fixed-5B\nSU(2)", "#4C9675"),
        ("fixed_12b_su2_cond", "Fixed-12B\nSU(2)", "#E58343"),
        ("causal_ecpbc_su2_cond", "ECPBC\nSU(2)", "#7E6BC4"),
        ("fixed_24b_su2_cond", "Fixed-24B\nSU(2)", "#4A7FD4"),
        ("fixed_24b_stdemb_cond", "Fixed-24B\nStdEmb", "#2F5B9E"),
    ]
    slot = pw / len(order)
    bw = 36
    for i, (k, lbl, col) in enumerate(order):
        val = arms[k]["mean_bpb"]
        cx = x0 + i * slot + slot / 2.0
        by = sy(val)
        p.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw}" height="{y0 + ph - by:.1f}" rx="0" fill="{col}"/>')
        p.append(f'<text x="{cx:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.3f}</text>')
        l1, l2 = lbl.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" class="lbl" font-weight="600">{l1}</text>')
        p.append(f'<text x="{cx:.1f}" y="{y0 + ph + 27}" text-anchor="middle" class="muted">{l2}</text>')
    p.append("</svg>")
    save_svg_png("fig05_bpb", "\n".join(p))


def main() -> None:
    v05 = json.loads(RES_V05.read_text(encoding="utf-8"))
    cpu = json.loads(RES_CPU.read_text(encoding="utf-8"))
    gpu = json.loads(RES_GPU.read_text(encoding="utf-8"))
    make_fig01_margin(v05)
    make_fig02_insertion(cpu)
    make_fig03_storage(cpu)
    make_fig04_speed(gpu)
    make_fig05_bpb(gpu)


if __name__ == "__main__":
    main()
