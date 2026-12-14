"""
Generate 5 standalone white-base (rx="0") SVG + 2x PNG figures for Phase-CP + E-CPBC v0.7.
Strictly follows Technical Diagram & Chart Design Guidelines:
  - Pure #FFFFFF background, crisp 0px corners (rx="0")
  - Monochrome-first (#1A1A1A / #636363 / #DCDCDC / #F5F5F5) with surgical low-saturation accents
  - Light-weight main titles (font-weight="300"), zero redundant subtitles
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RES_CPU = BASE / "results" / "results_v07_compression_and_bch2.json"
RES_GPU = BASE / "results" / "results_v07_gpu_stage_c.json"
FIG_DIR = BASE / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = "Segoe UI, Inter, Arial, sans-serif"

BLUE = "#4A7FD4"
ORANGE = "#E58343"
SAGE = "#4C9675"
VIOLET = "#7E6BC4"
DARK = "#1A1A1A"
MUTED = "#636363"
GRID = "#E6E6E6"
BORDER = "#DCDCDC"
NEUTRAL_FILL = "#BDBDBD"


def svg_to_png(svg_path: Path, png_path: Path, w: int, h: int) -> None:
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{margin:0;padding:0;box-sizing:border-box}}html,body{{width:{w}px;height:{h}px;background:#fff;overflow:hidden}}
    </style></head><body>{svg_path.read_text(encoding='utf-8')}</body></html>"""
    tmp = FIG_DIR / f"_tmp_{svg_path.stem}.html"
    tmp.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            EDGE_EXE, "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--window-size={w},{h}", "--force-device-scale-factor=2",
            f"--screenshot={png_path}", tmp.as_uri(),
        ],
        check=True, capture_output=True,
    )
    tmp.unlink(missing_ok=True)
    print(f"[OK] {svg_path.name} + {png_path.name} ({w}x{h})")


def make_fig01_compression(cpu: dict) -> None:
    w, h = 1280, 560
    sh = cpu["short_2000_3seed"]
    # (label, data_dict, color, text_x_data, text_y_data, anchor)
    pts = [
        ("Fixed-24B BCH2-12B", sh["fixed_24b_bch2_12b"], SAGE, 0.45, 95.0, "start"),
        ("Macro(16..28) BCH2-12B", sh["utf8_macro_16_28_bch2_12b"], VIOLET, 0.45, 91.0, "start"),
        ("Macro(12..24) SU(2)-10B", sh["utf8_macro_12_24_su2_10b"], ORANGE, 0.84, 91.7, "start"),
        ("Macro(12..24) BCH2-12B", sh["utf8_macro_12_24_bch2_12b"], VIOLET, 1.05, 94.8, "start"),
        ("Macro(12..24) SU(2)-13B", sh["utf8_macro_12_24_su2_13b"], ORANGE, 1.12, 93.2, "start"),
        ("Fixed-24B SU(2)-16B", sh["fixed_24b_su2_16b"], NEUTRAL_FILL, 0.80, 87.1, "start"),
        ("UTF8-Heur SU(2)-10B (INT3)", sh["utf8_heur_su2_10b"], BLUE, 1.50, 98.1, "middle"),
        ("UTF8-Heur BCH2-12B", sh["utf8_heur_bch2_12b"], SAGE, 1.86, 95.3, "middle"),
        ("UTF8-Heur SU(2)-13B", sh["utf8_heur_su2_13b"], BLUE, 2.12, 94.0, "middle"),
        ("UTF8-Heur BCH2-15B", sh["utf8_heur_bch2_15b"], SAGE, 2.33, 98.3, "middle"),
        ("UTF8-Heur SU(2)-16B", sh["utf8_heur_su2_16b"], NEUTRAL_FILL, 2.62, 95.7, "end"),
    ]
    x0, y0, pw, ph = 95, 78, 1120, 410
    xmin, xmax, ymin, ymax = 0.40, 2.68, 85.0, 99.5
    sx = lambda x: x0 + (x - xmin) / (xmax - xmin) * pw
    sy = lambda y: y0 + ph - (y - ymin) / (ymax - ymin) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="{x0}" y="44" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">01  Persistent Storage Compression (S³ 10–13 B &amp; BCH-2 12 B) vs. 2,000-Passage Top-1</text>',
        f'<text x="{x0+pw}" y="44" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">3-SEED SHARED AXES · SHORT 48–60 B</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>',
    ]
    x1 = sx(1.0)
    lines.append(f'<line x1="{x1:.1f}" y1="{y0}" x2="{x1:.1f}" y2="{y0+ph}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{x1+6:.1f}" y="{y0+18}" font-family="{FONT}" font-size="11" fill="{ORANGE}">1.00× raw text</text>')
    for yv in [86, 88, 90, 92, 94, 96, 98]:
        yy = sy(yv)
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">{yv}%</text>')
    for xv in [0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{MUTED}">{xv:.1f}×</text>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-family="{FONT}" font-size="13" fill="{DARK}">Persistent Key Storage Ratio (× Raw Passage Bytes, Lower is Smaller)</text>')
    lines.append(f'<text x="24" y="{y0+ph/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="13" fill="{DARK}" transform="rotate(-90 24 {y0+ph/2:.1f})">Mean Top-1 Accuracy (%)</text>')

    for lbl, r, col, lx, ly, anc in pts:
        cx, cy = sx(r["persist_key_vs_raw_x"]), sy(r["mean_top1_pct"])
        tx, ty = sx(lx), sy(ly)
        lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#C8C8C8" stroke-width="0.9"/>')
        lines.append(f'<rect x="{cx-5:.1f}" y="{cy-5:.1f}" width="10" height="10" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty-3:.1f}" text-anchor="{anc}" font-family="{FONT}" font-size="10.8" fill="{DARK}">{lbl} ({r["persist_key_vs_raw_x"]:.2f}×, {r["mean_top1_pct"]:.1f}%)</text>')
    lines.append("</svg>")
    p = FIG_DIR / "fig01_v07_compression.svg"
    p.write_text("\n".join(lines), encoding="utf-8")
    svg_to_png(p, FIG_DIR / "fig01_v07_compression.png", w, h)


def make_fig02_head_ins(cpu: dict) -> None:
    w, h = 1280, 540
    sh = cpu["short_2000_3seed"]
    pg = cpu["page_256b_1200_3seed"]
    items = [
        ("UTF8-Heur\nSU(2)-10B", sh["utf8_heur_su2_10b"]["head_ins_pct"], pg["utf8_heur_su2_10b"]["head_ins_pct"]),
        ("UTF8-Heur\nBCH2-15B", sh["utf8_heur_bch2_15b"]["head_ins_pct"], pg["utf8_heur_bch2_15b"]["head_ins_pct"]),
        ("Macro(12..24)\nSU(2)-10B", sh["utf8_macro_12_24_su2_10b"]["head_ins_pct"], pg["utf8_macro_12_24_su2_10b"]["head_ins_pct"]),
        ("Macro(12..24)\nBCH2-12B", sh["utf8_macro_12_24_bch2_12b"]["head_ins_pct"], pg["utf8_macro_12_24_bch2_12b"]["head_ins_pct"]),
        ("Macro(16..28)\nBCH2-12B", sh["utf8_macro_16_28_bch2_12b"]["head_ins_pct"], pg["utf8_macro_16_28_bch2_12b"]["head_ins_pct"]),
        ("Fixed-24B\nBCH2-12B", sh["fixed_24b_bch2_12b"]["head_ins_pct"], pg["fixed_24b_bch2_12b"]["head_ins_pct"]),
        ("Fixed-24B\nSU(2)-16B", sh["fixed_24b_su2_16b"]["head_ins_pct"], pg["fixed_24b_su2_16b"]["head_ins_pct"]),
    ]
    x0, y0, pw, ph = 90, 78, 1130, 380
    ymin, ymax = 55.0, 104.0
    sy = lambda y: y0 + ph - (y - ymin) / (ymax - ymin) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="{x0}" y="44" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">02  Prefix-Insertion (head_ins) Top-1: Short 48–60 B vs. 256 B RPER Pages</text>',
        f'<rect x="{x0+pw-280}" y="28" width="12" height="12" fill="{BLUE}" rx="0"/><text x="{x0+pw-262}" y="39" font-family="{FONT}" font-size="12" fill="{DARK}">Short 48–60 B</text>',
        f'<rect x="{x0+pw-150}" y="28" width="12" height="12" fill="{SAGE}" rx="0"/><text x="{x0+pw-132}" y="39" font-family="{FONT}" font-size="12" fill="{DARK}">256 B RPER Page</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>',
    ]
    for yv in [60, 70, 80, 90, 100]:
        yy = sy(yv)
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">{yv}%</text>')

    gw = pw / len(items)
    bw = 46
    for i, (lbl, v_s, v_p) in enumerate(items):
        gx = x0 + i * gw + gw / 2
        y_s, y_p = sy(v_s), sy(v_p)
        lines.append(f'<rect x="{gx-bw-4:.1f}" y="{y_s:.1f}" width="{bw}" height="{y0+ph-y_s:.1f}" fill="{BLUE}" rx="0"/>')
        lines.append(f'<text x="{gx-bw/2-4:.1f}" y="{y_s-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{v_s:.1f}%</text>')
        lines.append(f'<rect x="{gx+4:.1f}" y="{y_p:.1f}" width="{bw}" height="{y0+ph-y_p:.1f}" fill="{SAGE}" rx="0"/>')
        lines.append(f'<text x="{gx+bw/2+4:.1f}" y="{y_p-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{v_p:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{DARK}">{l1}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{y0+ph+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">{l2}</text>')
    lines.append("</svg>")
    p = FIG_DIR / "fig02_v07_head_ins.svg"
    p.write_text("\n".join(lines), encoding="utf-8")
    svg_to_png(p, FIG_DIR / "fig02_v07_head_ins.png", w, h)


def make_fig03_anagram(cpu: dict) -> None:
    w, h = 1280, 460
    sh = cpu["short_2000_3seed"]
    items = [
        ("MeanPool\n(16B INT4)", sh["meanpool_16b"]["ana23_pct"], sh["meanpool_16b"]["ana_pair_pct"], ORANGE),
        ("UTF8-Heur\nSU(2)-10B", sh["utf8_heur_su2_10b"]["ana23_pct"], sh["utf8_heur_su2_10b"]["ana_pair_pct"], BLUE),
        ("Macro(12..24)\nSU(2)-10B", sh["utf8_macro_12_24_su2_10b"]["ana23_pct"], sh["utf8_macro_12_24_su2_10b"]["ana_pair_pct"], BLUE),
        ("Macro(12..24)\nBCH2-12B", sh["utf8_macro_12_24_bch2_12b"]["ana23_pct"], sh["utf8_macro_12_24_bch2_12b"]["ana_pair_pct"], SAGE),
        ("Macro(16..28)\nBCH2-12B", sh["utf8_macro_16_28_bch2_12b"]["ana23_pct"], sh["utf8_macro_16_28_bch2_12b"]["ana_pair_pct"], SAGE),
        ("Fixed-24B\nBCH2-12B", sh["fixed_24b_bch2_12b"]["ana23_pct"], sh["fixed_24b_bch2_12b"]["ana_pair_pct"], VIOLET),
    ]
    x0, y0, pw, ph = 90, 78, 1130, 300
    sy = lambda y: y0 + ph - (y / 110.0) * ph
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="{x0}" y="44" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">03  Order-Sensitive Anagram Discrimination (2,300-Index &amp; Direct Pairwise)</text>',
        f'<text x="{x0+pw}" y="44" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">LEFT BAR: 2,300 STRICT TOP-1 · RIGHT BAR: 300-PAIR</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>',
    ]
    for yv in [0, 25, 50, 75, 100]:
        yy = sy(yv)
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">{yv}%</text>')
    gw = pw / len(items)
    bw = 48
    for i, (lbl, v23, vp, col) in enumerate(items):
        gx = x0 + i * gw + gw / 2
        y23, yp = sy(v23), sy(vp)
        lines.append(f'<rect x="{gx-bw-4:.1f}" y="{y23:.1f}" width="{bw}" height="{max(2.0, y0+ph-y23):.1f}" fill="{col}" rx="0"/>')
        lines.append(f'<text x="{gx-bw/2-4:.1f}" y="{y23-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{v23:.1f}%</text>')
        lines.append(f'<rect x="{gx+4:.1f}" y="{yp:.1f}" width="{bw}" height="{max(2.0, y0+ph-yp):.1f}" fill="{col}" fill-opacity="0.45" stroke="{col}" stroke-width="1" rx="0"/>')
        lines.append(f'<text x="{gx+bw/2+4:.1f}" y="{yp-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{vp:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{DARK}">{l1}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{y0+ph+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">{l2}</text>')
    lines.append("</svg>")
    p = FIG_DIR / "fig03_v07_anagram.svg"
    p.write_text("\n".join(lines), encoding="utf-8")
    svg_to_png(p, FIG_DIR / "fig03_v07_anagram.png", w, h)


GPU_ORDER = [
    ("byte_lm_k1", "Byte-LM (K=1)", NEUTRAL_FILL),
    ("utf8_heur_su2_tree", "UTF8-Heur + SU(2) Tree", NEUTRAL_FILL),
    ("utf8_macro_12_24_bch2", "UTF8-Macro(12..24) + BCH-2", SAGE),
    ("utf8_macro_14_28_su2_online", "UTF8-Macro(14..28) + SU(2) Online", BLUE),
    ("utf8_macro_16_28_bch2", "UTF8-Macro(16..28) + BCH-2", SAGE),
    ("fixed_24b_su2_tree", "Fixed-24B + SU(2) Tree", NEUTRAL_FILL),
    ("fixed_24b_su2_online", "Fixed-24B + SU(2) Online", BLUE),
    ("fixed_24b_bch2", "Fixed-24B + BCH-2 (95.8% StdEmb)", ORANGE),
    ("fixed_24b_stdemb", "Fixed-24B + StdEmb (Control)", DARK),
]


def make_fig04_speed(gpu: dict) -> None:
    w, h = 1280, 560
    arms = gpu["arms"]
    x0, y0, pw, ph = 310, 74, 880, 430
    xmax = 4.9
    sx = lambda v: x0 + (v / xmax) * pw
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="42" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">04  Iso-Byte NVIDIA L4 Relative Free-Generation Speed (512 B Exact, 5 Trials)</text>',
        f'<text x="{x0+pw}" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">BYTE-LM = 1.00× ({arms["byte_lm_k1"]["median_bps"]:.1f} B/s)</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>',
    ]
    for xv in [0.0, 1.0, 2.0, 3.0, 4.0]:
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{MUTED}">{xv:.1f}×</text>')
    # 95% of StdEmb reference line
    x95 = sx(0.95 * arms["fixed_24b_stdemb"]["rel_speed_median_x"])
    lines.append(f'<line x1="{x95:.1f}" y1="{y0}" x2="{x95:.1f}" y2="{y0+ph}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{x95-6:.1f}" y="{y0+16}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{ORANGE}">95% StdEmb</text>')

    rh = ph / len(GPU_ORDER)
    bh = 28
    for i, (k, lbl, col) in enumerate(GPU_ORDER):
        r = arms[k]
        val = r["rel_speed_median_x"]
        lo, hi = r["rel_speed_iqr_x"]
        cy = y0 + i * rh + rh / 2
        lines.append(f'<text x="{x0-12}" y="{cy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{DARK}">{lbl}</text>')
        lines.append(f'<rect x="{x0}" y="{cy-bh/2:.1f}" width="{sx(val)-x0:.1f}" height="{bh}" fill="{col}" rx="0"/>')
        lines.append(f'<line x1="{sx(lo):.1f}" y1="{cy:.1f}" x2="{sx(hi):.1f}" y2="{cy:.1f}" stroke="{DARK}" stroke-width="1.5"/>')
        lines.append(f'<text x="{sx(hi)+8:.1f}" y="{cy+4:.1f}" font-family="{FONT}" font-size="12" fill="{DARK}">{val:.2f}× ({r["pct_of_stdemb"]:.1f}%)</text>')
    lines.append("</svg>")
    p = FIG_DIR / "fig04_v07_speed.svg"
    p.write_text("\n".join(lines), encoding="utf-8")
    svg_to_png(p, FIG_DIR / "fig04_v07_speed.png", w, h)


def make_fig05_bpb(gpu: dict) -> None:
    w, h = 1280, 560
    arms = gpu["arms"]
    x0, y0, pw, ph = 310, 74, 880, 430
    xmin, xmax = 3.4, 4.55
    sx = lambda v: x0 + (v - xmin) / (xmax - xmin) * pw
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="42" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">05  Held-Out 3-Domain Mean BPB (Iso-Byte ~4.9M B, Lower is Better)</text>',
        f'<text x="{x0+pw}" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">EN · JA · PYTHON · IDENTICAL ARM ORDER TO FIG. 4</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>',
    ]
    for xv in [3.5, 3.7, 3.9, 4.1, 4.3, 4.5]:
        xx = sx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y0+ph+22}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{MUTED}">{xv:.1f}</text>')

    rh = ph / len(GPU_ORDER)
    bh = 28
    for i, (k, lbl, col) in enumerate(GPU_ORDER):
        r = arms[k]
        val = r["mean_bpb"]
        cy = y0 + i * rh + rh / 2
        lines.append(f'<text x="{x0-12}" y="{cy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{DARK}">{lbl}</text>')
        lines.append(f'<rect x="{x0}" y="{cy-bh/2:.1f}" width="{sx(val)-x0:.1f}" height="{bh}" fill="{col}" rx="0"/>')
        lines.append(f'<text x="{sx(val)+8:.1f}" y="{cy+4:.1f}" font-family="{FONT}" font-size="12" fill="{DARK}">{val:.3f}</text>')
    lines.append("</svg>")
    p = FIG_DIR / "fig05_v07_bpb.svg"
    p.write_text("\n".join(lines), encoding="utf-8")
    svg_to_png(p, FIG_DIR / "fig05_v07_bpb.png", w, h)


def main() -> None:
    cpu = json.loads(RES_CPU.read_text(encoding="utf-8"))
    gpu = json.loads(RES_GPU.read_text(encoding="utf-8"))
    make_fig01_compression(cpu)
    make_fig02_head_ins(cpu)
    make_fig03_anagram(cpu)
    make_fig04_speed(gpu)
    make_fig05_bpb(gpu)


if __name__ == "__main__":
    main()
