"""
Generate 2 standalone white-base (rx="0") SVG + 2x PNG figures for:
  The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting for Exact
  Multi-Layer Context Excision in Deep Linear-Recurrent Models (v0.1).
Strictly follows Technical Diagram & Chart Design Guidelines:
  - Pure #FFFFFF background, crisp 0px corners (rx="0")
  - Monochrome-first (#1A1A1A / #636363 / #DCDCDC / #F5F5F5) with surgical low-saturation accents
  - Pure typographic KPI strips (no card chrome), light-weight main titles (font-weight="300")
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RES_G1 = BASE / "results" / "results_erlang_excision_gate1.json"
RES_G2 = BASE / "results" / "results_3regime_phase_transition.json"
RES_HS = BASE / "results" / "results_hockey_stick_and_scaling.json"
RES_ARB = BASE / "results" / "results_arbitrary_span_excision.json"
RES_MIX = BASE / "results" / "results_mixed_source_and_wavefront.json"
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


def fmt_sci_sup(val: float) -> str:
    s = f"{val:.2e}"
    m, e = s.split("e")
    ei = int(e)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(ei).translate(sup_map)}"


def make_fig01_erlang_and_hockey(g1: dict, hs: dict) -> None:
    w, h = 1280, 520
    emp_peaks = g1["exp1_and_exp2_deep_deltanet"]["pure_erlang_peaks_emp"]
    th_peaks = g1["exp1_and_exp2_deep_deltanet"]["pure_erlang_peaks_theory"]
    r2_peak = g1["exp1_and_exp2_deep_deltanet"]["r2_pure_erlang_peak"]
    curves = hs["hockey_stick_exact"]["curves"]
    hs_err = hs["hockey_stick_exact"]["max_abs_hockey_stick_err"]
    ht12 = next(r for r in hs["hockey_stick_exact"]["halving_table"] if r["L"] == 12)
    h12_s960_tok = ht12["finite_S960_h50_tokens"]
    h12_s960_pct = ht12["finite_S960_h50_pct"]

    ax1, ay1, aw1, ah1 = 80, 120, 510, 320
    ax2, ay2, aw2, ah2 = 710, 120, 510, 320

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="46" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">Erlang-ℓ Wavefront Peak Law &amp; The Hockey-Stick Truncated-Replay Wall</text>',
        f'<text x="1240" y="42" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Nonlinear Peak r² <tspan font-weight="600" fill="{BLUE}">{r2_peak:.4f}</tspan>  |  Formula Err <tspan font-weight="600" fill="{SAGE}">{fmt_sci_sup(hs_err)}</tspan>  |  L=12, S=960: <tspan font-weight="600" fill="{ORANGE}">{h12_s960_tok}/960 ({h12_s960_pct:.2f}%)</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{ax1}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  0-Based Wavefront Peak Δt*(ℓ) Across Layers ℓ=2..12 (γ=0.94)</text>',
        f'<text x="{ax1+aw1}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">ERLANG-ℓ MODE</text>',
        f'<text x="{ax2}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Surviving Error E<tspan baseline-shift="sub" font-size="9.5">ℓ</tspan>(H,S)/E<tspan baseline-shift="sub" font-size="9.5">ℓ</tspan>(0,S) vs. Replay Fraction H/S</text>',
        f'<text x="{ax2+aw2}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">HOCKEY-STICK WALL</text>',
    ]

    # --- Panel A: Empirical vs Theory wavefront peak across layers 2..12 ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_max_a = 180.0
    for yv in [0, 45, 90, 135, 180]:
        yy = ay1 + ah1 - (yv / y_max_a) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{yv}</text>')

    layers = list(range(2, 13))
    def px1(i: int) -> float:
        return ax1 + 25 + i * ((aw1 - 50) / (len(layers) - 1))
    def py1(v: float) -> float:
        return ay1 + ah1 - (v / y_max_a) * ah1

    # Theory dashed line
    parts.append(f'<polyline points="{" ".join(f"{px1(i):.1f},{py1(v):.1f}" for i, v in enumerate(th_peaks))}" fill="none" stroke="{MUTED}" stroke-width="1.8" stroke-dasharray="5,4"/>')
    # Empirical solid blue line
    parts.append(f'<polyline points="{" ".join(f"{px1(i):.1f},{py1(v):.1f}" for i, v in enumerate(emp_peaks))}" fill="none" stroke="{BLUE}" stroke-width="2.3"/>')
    for i, (l, ev) in enumerate(zip(layers, emp_peaks)):
        parts.append(f'<rect x="{px1(i)-3.5:.1f}" y="{py1(ev)-3.5:.1f}" width="7" height="7" fill="{BLUE}" rx="0"/>')
        if l in (2, 4, 6, 8, 10, 12):
            parts.append(f'<text x="{px1(i):.1f}" y="{ay1+ah1+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">ℓ={l}</text>')

    parts.append(f'<line x1="{ax1+14}" y1="{ay1+18}" x2="{ax1+36}" y2="{ay1+18}" stroke="{BLUE}" stroke-width="2.3"/>')
    parts.append(f'<text x="{ax1+44}" y="{ay1+22}" font-family="{FONT}" font-size="10.5" fill="{DARK}">Nonlinear 12-Layer SSM Peak (identity del., r²={r2_peak:.4f})</text>')
    parts.append(f'<line x1="{ax1+14}" y1="{ay1+36}" x2="{ax1+36}" y2="{ay1+36}" stroke="{MUTED}" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{ax1+44}" y="{ay1+40}" font-family="{FONT}" font-size="10.5" fill="{DARK}">Discrete Erlang-ℓ Mode ⌊(ℓ−1)·γ/(1−γ)⌋</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Network Layer Depth ℓ</text>')
    parts.append(f'<text x="26" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 26 {ay1+ah1/2:.1f})">Wavefront Peak Offset Δt*(ℓ) (tokens)</text>')

    # --- Panel B: Hockey-Stick survival fraction E_l(H,S)/E_l(0,S) vs H/S ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for yv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = ay2 + ah2 - yv * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{int(yv*100)}%</text>')
    for xv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = ax2 + xv * aw2
        parts.append(f'<line x1="{xx:.1f}" y1="{ay2}" x2="{xx:.1f}" y2="{ay2+ah2}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay2+ah2+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{int(xv*100)}%</text>')

    # 50% halving horizontal guide
    y_half = ay2 + ah2 - 0.5 * ah2
    parts.append(f'<line x1="{ax2}" y1="{y_half:.1f}" x2="{ax2+aw2}" y2="{y_half:.1f}" stroke="{DARK}" stroke-width="1" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax2+10}" y="{y_half-6:.1f}" font-family="{FONT}" font-size="10" fill="{MUTED}">50% Error Halving Threshold</text>')

    series_hs = [
        (f"L=2 (asymp. halves {curves['L2']['asymptotic_halving_fraction_pct']:.1f}%)", "L2", MUTED, "5,4"),
        (f"L=4 (asymp. halves {curves['L4']['asymptotic_halving_fraction_pct']:.1f}%)", "L4", BLUE, "none"),
        (f"L=8 (asymp. halves {curves['L8']['asymptotic_halving_fraction_pct']:.1f}%)", "L8", VIOLET, "none"),
        (f"L=12 (asymp. halves {curves['L12']['asymptotic_halving_fraction_pct']:.1f}%)", "L12", ORANGE, "none"),
    ]
    for label, key, col, dash in series_hs:
        rows = curves[key]["rows"]
        pts = " ".join(f"{ax2 + r['H_over_S']*aw2:.1f},{ay2 + ah2 - r['emp_survival']*ah2:.1f}" for r in rows)
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        for r in rows:
            parts.append(f'<rect x="{ax2 + r["H_over_S"]*aw2 - 3:.1f}" y="{ay2 + ah2 - r["emp_survival"]*ah2 - 3:.1f}" width="6" height="6" fill="{col}" rx="0"/>')

    # Legend bottom-left inside Panel B
    for idx, (label, _, col, dash) in enumerate(series_hs):
        ly = ay2 + ah2 - 80 + idx * 18
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{ax2+14}" y1="{ly}" x2="{ax2+36}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        parts.append(f'<text x="{ax2+44}" y="{ly+4}" font-family="{FONT}" font-size="10.5" fill="{DARK}">{label}</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Truncated Prefix-Replay Fraction H / S (%)</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig01_v01_erlang_and_hockey_stick.svg"
    png_path = FIG_DIR / "fig01_v01_erlang_and_hockey_stick.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig02_3regime_and_lifting(g2: dict, arb: dict) -> None:
    w, h = 1280, 520
    r3 = g2["regime3_slow"]["rows"]
    r2 = g2["regime2_mid"]["rows"]
    bt = {b["label"]: b for b in g2["block_triangular_all_regimes"]}
    timing_rows = [r for r in arb["part_d_complexity_and_runtime"]["rows"] if r["W"] == 4]
    t16k = next(r for r in timing_rows if r["T"] == 16384)

    ax1, ay1, aw1, ah1 = 80, 120, 510, 320
    ax2, ay2, aw2, ah2 = 710, 120, 510, 320

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="46" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">Multi-Layer Forcing Residuals vs. Arbitrary-Span Block-Triangular Lifting</text>',
        f'<text x="1240" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">Regime III PME <tspan font-weight="600" fill="{ORANGE}">{fmt_sci_sup(r3[0]["max_err"])}</tspan>  |  Block-Tri (γ=1) <tspan font-weight="600" fill="{SAGE}">≤{fmt_sci_sup(bt["orthogonal_reflection_diag"]["max_err"])}</tspan>  |  16K CPU <tspan font-weight="600" fill="{BLUE}">{t16k["wallclock_speedup_x"]:.1f}×</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{ax1}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  L=12 Residual Across Regimes (Lift: Unaligned [129, 193))</text>',
        f'<text x="{ax1+aw1}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">MAX SCALED ERR</text>',
        f'<text x="{ax2}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Measured CPU Latency (ms, 31-Rep Median, W=4, D=48)</text>',
        f'<text x="{ax2+aw2}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">WALL-CLOCK SPEEDUP</text>',
    ]

    # --- Panel A: Log10 max error bar comparison across 5 cases ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    log_min, log_max = -16.0, 0.0
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    for lv in [-16, -12, -8, -4, 0]:
        yy = ay1 + ah1 - ((lv - log_min) / (log_max - log_min)) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lbl = f"10{str(lv).translate(sup_map)}"
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{lbl}</text>')

    bars_a = [
        ("PME H=0\n(γ=0.985)", r2[0]["max_err"], BLUE, f"{r2[0]['max_err']:.2e}"),
        ("PME H=0\n(γ=0.999)", r3[0]["max_err"], ORANGE, f"{r3[0]['max_err']:.2e}"),
        ("80% Replay\n(γ=0.999)", r3[-1]["max_err"], VIOLET, f"{r3[-1]['max_err']:.2e}"),
        ("Lift Orth.\n(γ=1, β=2)", bt["orthogonal_reflection_diag"]["max_err"], SAGE, f"{bt['orthogonal_reflection_diag']['max_err']:.2e}"),
        ("Lift Sing.\n(γ=1, β=1)", bt["singular_projector_diag"]["max_err"], SAGE, f"{bt['singular_projector_diag']['max_err']:.2e}"),
    ]
    bw = 54
    for i, (lbl, val, col, vtxt) in enumerate(bars_a):
        gx = ax1 + 54 + i * 100
        lv = max(log_min + 0.3, math.log10(max(val, 1e-16)))
        y_top = ay1 + ah1 - ((lv - log_min) / (log_max - log_min)) * ah1
        base_y = ay1 + ah1
        parts.append(f'<rect x="{gx - bw/2:.1f}" y="{y_top:.1f}" width="{bw}" height="{base_y - y_top:.1f}" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        parts.append(f'<text x="{gx:.1f}" y="{y_top - 7:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{col}">{vtxt}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{gx:.1f}" y="{ay1+ah1+16}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="{DARK}">{l1}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay1+ah1+29}" text-anchor="middle" font-family="{FONT}" font-size="9.3" fill="{MUTED}">{l2}</text>')

    y_eps = ay1 + ah1 - ((-13.0 - log_min) / (log_max - log_min)) * ah1
    parts.append(f'<line x1="{ax1}" y1="{y_eps:.1f}" x2="{ax1+aw1}" y2="{y_eps:.1f}" stroke="{SAGE}" stroke-width="1.1" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax1+aw1-10}" y="{y_eps-16:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{SAGE}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">FP64 Rounding Scale (&lt;10⁻¹³)</text>')

    parts.append(f'<text x="22" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 22 {ay1+ah1/2:.1f})">Max 12-Layer Scaled Counterfactual Residual</text>')

    # --- Panel B: Measured CPU wall-clock latency (log10 ms) vs T ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    lmin_b, lmax_b = -0.8, 1.8  # ~0.16 ms to 63 ms
    for lv, lbl in [(-0.5, "0.3ms"), (0.0, "1ms"), (0.5, "3ms"), (1.0, "10ms"), (1.5, "30ms")]:
        yy = ay2 + ah2 - ((lv - lmin_b) / (lmax_b - lmin_b)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{lbl}</text>')

    n_s = len(timing_rows)
    def px2(i: int) -> float:
        return ax2 + 40 + i * ((aw2 - 80) / (n_s - 1))
    def py2(ms: float) -> float:
        lv = max(lmin_b, min(lmax_b, math.log10(max(ms, 0.1))))
        return ay2 + ah2 - ((lv - lmin_b) / (lmax_b - lmin_b)) * ah2

    pts_rep = " ".join(f"{px2(i):.1f},{py2(r['replay_median_ms']):.1f}" for i, r in enumerate(timing_rows))
    pts_qry = " ".join(f"{px2(i):.1f},{py2(r['query_median_ms']):.1f}" for i, r in enumerate(timing_rows))
    parts.append(f'<polyline points="{pts_rep}" fill="none" stroke="{ORANGE}" stroke-width="2.2"/>')
    parts.append(f'<polyline points="{pts_qry}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>')

    for i, r in enumerate(timing_rows):
        parts.append(f'<rect x="{px2(i)-3.5:.1f}" y="{py2(r["replay_median_ms"])-3.5:.1f}" width="7" height="7" fill="{ORANGE}" rx="0"/>')
        parts.append(f'<rect x="{px2(i)-3.5:.1f}" y="{py2(r["query_median_ms"])-3.5:.1f}" width="7" height="7" fill="{BLUE}" rx="0"/>')
        t_lbl = f"{r['T']//1024}K" if r["T"] >= 1024 else str(r["T"])
        parts.append(f'<text x="{px2(i):.1f}" y="{ay2+ah2+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{t_lbl}</text>')
        if r["T"] in (1024, 4096, 16384):
            parts.append(f'<text x="{px2(i):.1f}" y="{py2(r["query_median_ms"])-12:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="600" fill="{BLUE}">{r["wallclock_speedup_x"]:.1f}×</text>')

    parts.append(f'<rect x="{ax2+8}" y="{ay2+6}" width="335" height="44" fill="#FFFFFF" fill-opacity="0.92" stroke="{BORDER}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<line x1="{ax2+14}" y1="{ay2+18}" x2="{ax2+36}" y2="{ay2+18}" stroke="{ORANGE}" stroke-width="2.2"/>')
    parts.append(f'<text x="{ax2+44}" y="{ay2+22}" font-family="{FONT}" font-size="10.2" fill="{DARK}">Sequential Suffix Replay (cached leaves, O(T) steps)</text>')
    parts.append(f'<line x1="{ax2+14}" y1="{ay2+36}" x2="{ax2+36}" y2="{ay2+36}" stroke="{BLUE}" stroke-width="2.4"/>')
    parts.append(f'<text x="{ax2+44}" y="{ay2+40}" font-family="{FONT}" font-size="10.2" fill="{DARK}">Immutable SegTree Query O(W + log T) comps (8–14)</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Total Context Length T (Unaligned Span [129, 193))</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig02_v01_3regime_and_lifting.svg"
    png_path = FIG_DIR / "fig02_v01_3regime_and_lifting.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig03_mixed_source_envelope(mix: dict) -> None:
    w, h = 1280, 520
    env = mix["fig03_L12_S960_envelope"]
    wf = mix["part_c_rational_wavefront"]
    mb = mix["part_b_mixed_source"]
    H_grid = env["H_grid"]
    S = env["S"]
    src = env["source_curves"]
    bal = env["balanced_weight_mixture"]

    ax1, ay1, aw1, ah1 = 80, 120, 510, 320
    ax2, ay2, aw2, ah2 = 710, 120, 510, 320

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="46" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">Mixed-Source Removal Envelope (L=12, S=960) &amp; Exact Rational Wavefront Modes</text>',
        f'<text x="1240" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">Mixed Int Sweep <tspan font-weight="600" fill="{SAGE}">{mb["total_cases_checked"]:,} (0 err)</tspan>  |  Halving Range <tspan font-weight="600" fill="{ORANGE}">[480, 902]</tspan>  |  Modes <tspan font-weight="600" fill="{BLUE}">{wf["total_configs_checked"]} exact</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{ax1}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  Sourcewise Removal Curves &amp; Envelope (L=12, S=960)</text>',
        f'<text x="{ax1+aw1}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">MIXED-SOURCE ENVELOPE</text>',
        f'<text x="{ax2}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Exact Rightmost Discrete Erlang Mode u*(q, γ) = ⌊qa/(b−a)⌋</text>',
        f'<text x="{ax2+aw2}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">RATIONAL MODE LAW</text>',
    ]

    # --- Panel A: 11 sourcewise removal curves + shaded envelope + balanced mixture ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for yv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = ay1 + ah1 - yv * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{int(yv*100)}%</text>')
    for hv in [0, 240, 480, 720, 960]:
        xx = ax1 + (hv / S) * aw1
        parts.append(f'<line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1+ah1}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay1+ah1+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">{hv}</text>')

    def pxa(hv: float) -> float:
        return ax1 + (hv / S) * aw1
    def pya(rv: float) -> float:
        return ay1 + ah1 - rv * ah1

    # Shaded envelope polygon between j=11 (upper H/S) and j=1 (lower Hockey-Stick)
    top_pts = [f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(H_grid, src["j11"]["removal_vals"])]
    bot_pts = [f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(reversed(H_grid), reversed(src["j1"]["removal_vals"]))]
    parts.append(f'<polygon points="{" ".join(top_pts + bot_pts)}" fill="#EDF3FB" fill-opacity="0.55" stroke="none"/>')

    # Intermediate source curves j=2..10
    for j in range(2, 11):
        pts = " ".join(f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(H_grid, src[f"j{j}"]["removal_vals"]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#C8CDD4" stroke-width="1.0"/>')

    # 50% halving horizontal line
    y_half = pya(0.5)
    parts.append(f'<line x1="{ax1}" y1="{y_half:.1f}" x2="{ax1+aw1}" y2="{y_half:.1f}" stroke="{DARK}" stroke-width="1" stroke-dasharray="4,4"/>')

    # Upper bound j=11 (H/S), Balanced mixture (w_j = 1/11), Lower bound j=1 (isolated Layer 1)
    pts_j11 = " ".join(f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(H_grid, src["j11"]["removal_vals"]))
    pts_bal = " ".join(f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(H_grid, bal["removal_vals"]))
    pts_j1 = " ".join(f"{pxa(hv):.1f},{pya(rv):.1f}" for hv, rv in zip(H_grid, src["j1"]["removal_vals"]))
    parts.append(f'<polyline points="{pts_j11}" fill="none" stroke="{MUTED}" stroke-width="2.0" stroke-dasharray="5,4"/>')
    parts.append(f'<polyline points="{pts_bal}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    parts.append(f'<polyline points="{pts_j1}" fill="none" stroke="{ORANGE}" stroke-width="2.4"/>')

    # Halving markers at 480, 844, 902 (place H=902 in empty bottom-right below orange curve)
    for hv, col, lbl, dx, dy, anch in [
        (480, MUTED, "480", -8, -10, "end"),
        (bal["h50_tokens"], BLUE, str(bal["h50_tokens"]), -8, -10, "end"),
        (902, ORANGE, "902", 0, 0, "custom_902"),
    ]:
        xx = pxa(hv)
        parts.append(f'<line x1="{xx:.1f}" y1="{y_half:.1f}" x2="{xx:.1f}" y2="{ay1+ah1}" stroke="{col}" stroke-width="1.0" stroke-dasharray="3,3"/>')
        parts.append(f'<rect x="{xx-3.5:.1f}" y="{y_half-3.5:.1f}" width="7" height="7" fill="{col}" rx="0"/>')
        if anch == "custom_902":
            lx9, ly9 = ax1 + aw1 - 6, ay1 + ah1 - 16
            parts.append(f'<text x="{lx9:.1f}" y="{ly9:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="600" fill="{col}" paint-order="stroke" stroke="#FFFFFF" stroke-width="4">H={lbl}</text>')
        else:
            parts.append(f'<text x="{xx+dx:.1f}" y="{y_half+dy:.1f}" text-anchor="{anch}" font-family="{FONT}" font-size="10" font-weight="600" fill="{col}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">H={lbl}</text>')

    # Legend top-left inside Panel A
    leg_a = [
        ("Upper Bound j=11: H/S (halves at 480)", MUTED, "5,4"),
        (f'Balanced Mixture w<tspan baseline-shift="sub" font-size="7.5">j</tspan>=1/11 (halves at {bal["h50_tokens"]})', BLUE, "none"),
        ("Lower Bound j=1: Hockey-Stick (halves at 902)", ORANGE, "none"),
        ("Intermediate sources j=2..10", "#B0B6BE", "none"),
    ]
    for idx, (lbl, col, dash) in enumerate(leg_a):
        ly = ay1 + 18 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{ax1+12}" y1="{ly}" x2="{ax1+34}" y2="{ly}" stroke="{col}" stroke-width="2.0"{da}/>')
        parts.append(f'<text x="{ax1+42}" y="{ly+4}" font-family="{FONT}" font-size="10.0" fill="{DARK}">{lbl}</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Replay Horizon H (tokens out of S = 960)</text>')
    parts.append(f'<text x="24" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 24 {ay1+ah1/2:.1f})">Normalized Removal Fraction R<tspan baseline-shift="sub" font-size="8.5">12</tspan>(H, 960)</text>')

    # --- Panel B: Exact integer rightmost modes u*(q, gamma) across q=1..11 (log10(u* + 1)) ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    lmin_b, lmax_b = 0.0, 4.3  # log10(mode + 1) from 1 to ~20000
    for lv, lbl in [(0.0, "0"), (1.0, "10"), (2.0, "100"), (3.0, "1K"), (4.0, "10K")]:
        yy = ay2 + ah2 - ((lv - lmin_b) / (lmax_b - lmin_b)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{lbl}</text>')

    # Horizontal guide at S-1 = 959 (finite suffix horizon)
    y_s960 = ay2 + ah2 - ((math.log10(960.0) - lmin_b) / (lmax_b - lmin_b)) * ah2
    parts.append(f'<line x1="{ax2}" y1="{y_s960:.1f}" x2="{ax2+aw2}" y2="{y_s960:.1f}" stroke="{DARK}" stroke-width="1" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax2+aw2-10}" y="{y_s960-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" fill="{MUTED}">Finite Suffix Boundary S−1 = 959</text>')

    qs = list(range(1, 12))
    def pxb(q_idx: int) -> float:
        return ax2 + 26 + q_idx * ((aw2 - 52) / (len(qs) - 1))
    def pyb(mode_val: int) -> float:
        lv = max(lmin_b, min(lmax_b, math.log10(mode_val + 1.0)))
        return ay2 + ah2 - ((lv - lmin_b) / (lmax_b - lmin_b)) * ah2

    by_g: dict[str, list[dict]] = {}
    for row in wf["rows"]:
        by_g.setdefault(row["gamma_str"], []).append(row)

    g_series = [
        ("999/1000", "γ=0.999 (q=11: tie 10,988–10,989)", ORANGE, "none"),
        ("197/200", "γ=0.985 (q=11: 722)", VIOLET, "none"),
        ("47/50", "γ=0.940 (q=11: 172)", BLUE, "none"),
        ("9/10", "γ=0.900 (q=11: tie 98–99)", SAGE, "none"),
        ("1/2", "γ=0.500 (q=11: tie 10–11)", MUTED, "5,4"),
    ]
    for gkey, lbl, col, dash in g_series:
        grows = sorted(by_g[gkey], key=lambda r: r["q"])
        pts = " ".join(f"{pxb(i):.1f},{pyb(r['rightmost_mode']):.1f}" for i, r in enumerate(grows))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for i, r in enumerate(grows):
            parts.append(f'<rect x="{pxb(i)-3:.1f}" y="{pyb(r["rightmost_mode"])-3:.1f}" width="6" height="6" fill="{col}" rx="0"/>')

    for i, qv in enumerate(qs):
        if qv in (1, 3, 5, 7, 9, 11):
            parts.append(f'<text x="{pxb(i):.1f}" y="{ay2+ah2+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">q={qv}</text>')

    # Compact 2-column legend cleanly in the open bottom-right space below γ=0.500 (q>=4)
    leg_b = [
        (0, 0, g_series[0]),
        (0, 1, g_series[1]),
        (0, 2, g_series[2]),
        (1, 0, g_series[3]),
        (1, 1, g_series[4]),
    ]
    for col_i, row_i, (_, lbl, col, dash) in leg_b:
        lx = ax2 + (165 if col_i == 0 else 355)
        ly = ay2 + ah2 - 42 + row_i * 15
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+16}" y2="{ly}" stroke="{col}" stroke-width="2.0"{da}/>')
        parts.append(f'<text x="{lx+21}" y="{ly+3.2}" font-family="{FONT}" font-size="8.7" fill="{DARK}">{lbl}</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Effective Source Depth q = ℓ − j</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig03_v01_mixed_source_envelope.svg"
    png_path = FIG_DIR / "fig03_v01_mixed_source_envelope.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def main() -> None:
    g1 = json.loads(RES_G1.read_text(encoding="utf-8"))
    g2 = json.loads(RES_G2.read_text(encoding="utf-8"))
    hs = json.loads(RES_HS.read_text(encoding="utf-8"))
    arb = json.loads(RES_ARB.read_text(encoding="utf-8"))
    mix = json.loads(RES_MIX.read_text(encoding="utf-8"))
    make_fig01_erlang_and_hockey(g1, hs)
    make_fig02_3regime_and_lifting(g2, arb)
    make_fig03_mixed_source_envelope(mix)


if __name__ == "__main__":
    main()
