"""
Generate standalone white-base (rx="0") SVG + 2x PNG Figure 5 for BPT v0.2 (2x2 grid):
  (01) Async CUDAGraph vs Speculative CUDAGraph Sync-Latency Crossover (dynamically bound to JSON)
  (02) Optimal Patch Width K*(T) ~ T^(1/3) & Attention Pair Reduction
  (03) Static-Graph Causality & Exact Rollout Refinement (Lean BPT-5a/5b/5c + Exp 5 Audit)
  (04) Projected Concat Patch-Encoder Injectivity (Lean BPT-8a/8b/8c + Exp 2A-2D Audit)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RES_PATH = BASE / "results" / "results_bpt_v02_theory.json"
V01_PATH = BASE / "results" / "results_bpt_v01.json"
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


def main() -> None:
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    v01 = json.loads(V01_PATH.read_text(encoding="utf-8"))
    e1_obj = res["exp1_utf8_recovery"]
    if not e1_obj["all_cpu_checks_pass"]:
        raise ValueError("Unverified UTF-8 audit")
    e2 = res["exp2_concat_vs_meanpool"]
    e3 = res["exp3_async_vs_spec_crossover"]
    e4_obj = res["exp4_optimal_K_cube_root"]
    e4 = e4_obj["rows"]
    e4_pad = e4_obj["sensitivity"]["causal_padded"]
    e4_arch = e4_obj["architecture"]
    e4_ver = e4_obj["verification"]
    e5 = res["exp5_static_graph_refinement"]

    c16 = next(r for r in e2["rows"] if r["K"] == 16)
    t1024 = next(r for r in e4 if r["T"] == 1024)
    utf8_min_k = e1_obj["sharp_min_K"]
    utf8_unif_ok = e1_obj["sharpness_audit"]["all_K_ge_3_visible"]

    cal_p = e3["calibration"]["primary_full_seed"]
    cs3 = e3["crossover_sensitivity"]
    loo16 = next(x for x in e3["leave_one_seed_out"] if x["K"] == 16)
    loo4 = next(x for x in e3["leave_one_seed_out"] if x["K"] == 4)
    tr_k16 = {r["seed"]: r for r in e3["trial_audit"]["rows"] if r["K"] == 16 and r["source"].startswith("seeds.")}
    t_async_ms = float(cal_p["async_ms_per_patch"])

    w, h = 1280, 1005
    ax1, ay1, aw1, ah1 = 80, 112, 510, 290
    ax2, ay2, aw2, ah2 = 710, 112, 510, 290
    ax3, ay3, aw3, ah3 = 80, 492, 510, 248
    ax4, ay4, aw4, ah4 = 710, 492, 510, 248
    ax5, ay5, aw5, ah5 = 80, 788, 1140, 192

    utf8_hdr = "100% uniform" if utf8_unif_ok else "FAIL"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="42" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">BPT v0.2: Formal Theory &amp; Verification Suite (BPT-5 through BPT-8)</text>',
        f'<text x="1240" y="38" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">Cond. M* <tspan font-weight="600" fill="{BLUE}">{cal_p["crossover_passes"]:.2f}</tspan> [{cs3["crossover_min"]:.2f}–{cs3["crossover_max"]:.2f}]  |  K=16 LOO <tspan font-weight="600" fill="{ORANGE}">{loo16["passed_folds"]}/{loo16["expected_folds"]}</tspan>  |  RFC 3629 K≥{utf8_min_k} <tspan font-weight="600" fill="{SAGE}">{utf8_hdr}</tspan></text>',
        f'<line x1="40" y1="58" x2="1240" y2="58" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{ax1}" y="92" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  Latency Crossover &amp; Cross-Seed Sensitivity (ms / patch)</text>',
        f'<text x="{ax1+aw1}" y="92" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">BPT-7a AUDIT</text>',
        f'<text x="{ax2}" y="92" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Causal Attention · Continuous &amp; Discrete Optima</text>',
        f'<text x="{ax2+aw2}" y="92" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">BPT-7b OPTIMALITY</text>',
        f'<text x="{ax3}" y="474" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">03  Static-Graph Causality &amp; Exact Rollout (BPT-5a/b/c)</text>',
        f'<text x="{ax3+aw3}" y="474" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">IFF REFINEMENT</text>',
        f'<text x="{ax4}" y="474" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">04  Projected Patch-Encoder Injectivity (BPT-8a/b/c)</text>',
        f'<text x="{ax4+aw4}" y="474" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">ENCODER INJECTIVITY</text>',
        f'<text x="{ax5}" y="770" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">05  Exact Causal UTF-8 Prefix Visibility &amp; Sharpness Witness (BPT-6, RFC 3629)</text>',
        f'<text x="{ax5+aw5}" y="770" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">SHARP K ≥ m−1</text>',
    ]

    # --- Panel 01: Patch Latency (ms / patch) vs Passes M in [1, 16] + Trial Whiskers & LOO Strip ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_max_a = 9.0
    for yv in [0, 2, 4, 6, 8]:
        yy = ay1 + ah1 - (yv / y_max_a) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{yv} ms</text>')

    def px1(m: float) -> float:
        return ax1 + 26 + ((m - 1.0) / 15.0) * (aw1 - 52)
    def py1(ms: float) -> float:
        return ay1 + ah1 - (min(max(ms, 0.0), y_max_a) / y_max_a) * ah1

    # Shaded trial-pair sensitivity band for conditional M* in [min, max]
    x_lo, x_hi = px1(cs3["crossover_min"]), px1(cs3["crossover_max"])
    parts.append(f'<rect x="{x_lo:.1f}" y="{ay1}" width="{x_hi-x_lo:.1f}" height="{ah1}" fill="#EDF3FB" opacity="0.85" rx="0"/>')

    # Async archived median horizontal line
    y_async = py1(t_async_ms)
    parts.append(f'<line x1="{ax1}" y1="{y_async:.1f}" x2="{ax1+aw1}" y2="{y_async:.1f}" stroke="{BLUE}" stroke-width="2.1"/>')
    parts.append(f'<text x="{ax1+aw1-8}" y="{y_async-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{BLUE}">Async median (s42): {t_async_ms:.2f} ms/patch ({cs3["fixed_async_median_bps"]:,.0f} B/s)</text>')

    # Primary 3-seed affine fit line (Seed 42 + Seed 2026)
    x_s0, y_s0 = px1(1.0), py1(cal_p["intercept_ms"] + 1.0 * cal_p["slope_ms_per_pass"])
    x_s1, y_s1 = px1(16.0), py1(cal_p["intercept_ms"] + 16.0 * cal_p["slope_ms_per_pass"])
    parts.append(f'<line x1="{x_s0:.1f}" y1="{y_s0:.1f}" x2="{x_s1:.1f}" y2="{y_s1:.1f}" stroke="{ORANGE}" stroke-width="2.1"/>')

    # Conditional crossover vertical dashed line
    x_cr = px1(cal_p["crossover_passes"])
    parts.append(f'<line x1="{x_cr:.1f}" y1="{ay1}" x2="{x_cr:.1f}" y2="{ay1+ah1}" stroke="{DARK}" stroke-width="1.1" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_hi+6:.1f}" y="{ay1+ah1-10:.1f}" font-family="{FONT}" font-size="9.4" fill="{DARK}">Cond. M*={cal_p["crossover_passes"]:.2f} (trial sens: {cs3["crossover_min"]:.2f}–{cs3["crossover_max"]:.2f})</text>')

    # Speculative trial min-max whiskers + median squares for Seeds 2026, 42, 123
    seed_specs = [
        (2026, "s2026 (fit)", DARK, -8, -18, "start"),
        (42, "s42 (fit)", DARK, -8, -14, "end"),
        (123, f"s123 (LOO {cal_p['heldout_relative_error_pct']:.2f}%)", SAGE, 10, 24, "end"),
    ]
    for sd, lbl, col, dx, dy, anch in seed_specs:
        tr = tr_k16[sd]
        cx = px1(tr["passes"])
        y_min, y_med, y_max_t = py1(tr["min_ms"]), py1(tr["median_ms"]), py1(tr["max_ms"])
        parts.append(f'<line x1="{cx:.1f}" y1="{y_max_t:.1f}" x2="{cx:.1f}" y2="{y_min:.1f}" stroke="{col}" stroke-width="1.3"/>')
        parts.append(f'<line x1="{cx-4:.1f}" y1="{y_max_t:.1f}" x2="{cx+4:.1f}" y2="{y_max_t:.1f}" stroke="{col}" stroke-width="1.2"/>')
        parts.append(f'<line x1="{cx-4:.1f}" y1="{y_min:.1f}" x2="{cx+4:.1f}" y2="{y_min:.1f}" stroke="{col}" stroke-width="1.2"/>')
        parts.append(f'<rect x="{cx-4.2:.1f}" y="{y_med-4.2:.1f}" width="8.4" height="8.4" fill="{col}" stroke="#FFFFFF" stroke-width="1" rx="0"/>')
        parts.append(f'<text x="{cx+dx:.1f}" y="{y_med+dy:.1f}" text-anchor="{anch}" font-family="{FONT}" font-size="9.4" font-weight="600" fill="{col}">{lbl}</text>')

    # Compact LOO sensitivity inset box (top-left open space in Panel 01)
    f16 = {f["heldout_seed"]: f for f in loo16["folds"]}
    f4 = {f["heldout_seed"]: f for f in loo4["folds"]}
    bx1, by1 = ax1 + 10, ay1 + 10
    parts.append(f'<rect x="{bx1}" y="{by1}" width="295" height="66" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx1+8}" y="{by1+16}" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{DARK}">All-Seed LOO Error  (s42  |  s123  |  s2026)</text>')
    parts.append(f'<text x="{bx1+8}" y="{by1+32}" font-family="{FONT}" font-size="9.1" fill="{DARK}">K=16: <tspan fill="{SAGE}" font-weight="600">{f16[42]["relative_error_pct"]:.2f}%</tspan> | <tspan fill="{SAGE}" font-weight="600">{f16[123]["relative_error_pct"]:.2f}%</tspan> | <tspan fill="{ORANGE}" font-weight="600">{f16[2026]["relative_error_pct"]:.2f}% (neg slope)</tspan></text>')
    parts.append(f'<text x="{bx1+8}" y="{by1+47}" font-family="{FONT}" font-size="9.1" fill="{DARK}">K=4:  <tspan fill="{ORANGE}" font-weight="600">{f4[42]["relative_error_pct"]:.2f}%*</tspan> | <tspan fill="{ORANGE}" font-weight="600">{f4[123]["relative_error_pct"]:.2f}%*</tspan> | <tspan fill="{ORANGE}" font-weight="600">{f4[2026]["relative_error_pct"]:.2f}%</tspan> (0/3 pass)</text>')
    parts.append(f'<text x="{bx1+8}" y="{by1+60}" font-family="{FONT}" font-size="8.4" fill="{MUTED}">*non-physical fit; τ<tspan baseline-shift="sub" font-size="72%">step</tspan>/τ<tspan baseline-shift="sub" font-size="72%">sync</tspan> non-identifiable (BPT-7a.2)</text>')

    for mv in [1, 4, 8, 12, 16]:
        parts.append(f'<text x="{px1(mv):.1f}" y="{ay1+ah1+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">M={mv}</text>')
    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Mean Verification Passes per 16-Byte Patch (M)</text>')
    parts.append(f'<text x="22" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}" transform="rotate(-90 22 {ay1+ah1/2:.1f})">Patch Latency (ms / patch ↓)</text>')

    # --- Panel 02: Continuous K_c(T), Asymptote, Exact-Divisor Optima & Padded Optima ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    max_val_b = max(
        max(r["K_star_discrete"] for r in e4),
        max(r["K_continuous"] for r in e4),
        max(r["K_star_padded"] for r in e4_pad),
    )
    y_max_b = float(int((max_val_b + 16) // 16) * 16)  # dynamically 80.0 when max is 64 (strict headroom)
    y_ticks_b = [int(i * y_max_b / 5) for i in range(6)]
    for yv in y_ticks_b:
        yy = ay2 + ah2 - (yv / y_max_b) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{yv}</text>')

    n_t = len(e4)
    def px2(i: int) -> float:
        return ax2 + 32 + i * ((aw2 - 64) / (n_t - 1))
    def py2(kv: float) -> float:
        return ay2 + ah2 - (kv / y_max_b) * ah2

    # Reference K=16 horizontal line
    ref_k = e4_arch["reference_K"]
    y_kref = py2(float(ref_k))
    parts.append(f'<line x1="{ax2}" y1="{y_kref:.1f}" x2="{ax2+aw2}" y2="{y_kref:.1f}" stroke="{SAGE}" stroke-width="1.3" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax2+aw2-8}" y="{y_kref+13:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{SAGE}">Ref K={ref_k} ({t1024["reference_efficiency_pct"]:.0f}% opt at T=1K, {t1024["interaction_reduction_at_reference_x"]:.0f}×)</text>')

    # Asymptotic (AT / 2B)^(1/3) dashed blue + exact continuous K_c(T) solid blue
    pts_asym = " ".join(f"{px2(i):.1f},{py2(r['K_asymptotic']):.1f}" for i, r in enumerate(e4))
    pts_cont = " ".join(f"{px2(i):.1f},{py2(r['K_continuous']):.1f}" for i, r in enumerate(e4))
    parts.append(f'<polyline points="{pts_asym}" fill="none" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="3,3" opacity="0.7"/>')
    parts.append(f'<polyline points="{pts_cont}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')

    # Padded optima (hollow gray circles) & Exact-divisor global discrete optima (solid black squares)
    for i, (r, rp) in enumerate(zip(e4, e4_pad)):
        cx = px2(i)
        cyp = py2(rp["K_star_padded"])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cyp:.1f}" r="4.0" fill="#FFFFFF" stroke="{MUTED}" stroke-width="1.3"/>')
        cy = py2(r["K_star_discrete"])
        parts.append(f'<rect x="{cx-3.8:.1f}" y="{cy-3.8:.1f}" width="7.6" height="7.6" fill="{DARK}" rx="0"/>')
        t_lbl = f"{r['T']//1024}K" if r["T"] >= 1024 else str(r["T"])
        parts.append(f'<text x="{cx:.1f}" y="{ay2+ah2+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">{t_lbl}</text>')
        if r["T"] in (256, 1024, 4096, 32768):
            ox = -12 if r["T"] == 32768 else 0
            oy = -11 if r["T"] != 256 else 18
            parts.append(f'<text x="{cx+ox:.1f}" y="{cy+oy:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{DARK}">K*={r["K_star_discrete"]} ({r["interaction_reduction_at_optimum_x"]:.0f}×)</text>')

    # Compact legend & certificate strip top-left of Panel 02 (open whitespace)
    lx2, ly2 = ax2 + 12, ay2 + 12
    parts.append(f'<rect x="{lx2}" y="{ly2}" width="256" height="74" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<line x1="{lx2+10}" y1="{ly2+15}" x2="{lx2+28}" y2="{ly2+15}" stroke="{BLUE}" stroke-width="2.2"/>')
    parts.append(f'<text x="{lx2+34}" y="{ly2+19}" font-family="{FONT}" font-size="9.3" fill="{DARK}">Continuous K<tspan baseline-shift="sub" font-size="72%">c</tspan>(T)  (dashed: (AT/2B)<tspan baseline-shift="super" font-size="72%">1/3</tspan>)</text>')
    parts.append(f'<rect x="{lx2+15}" y="{ly2+28}" width="7.6" height="7.6" fill="{DARK}" rx="0"/>')
    parts.append(f'<text x="{lx2+34}" y="{ly2+36}" font-family="{FONT}" font-size="9.3" fill="{DARK}">Exact-divisor global optimum (K | T)</text>')
    parts.append(f'<circle cx="{lx2+19}" cy="{ly2+49}" r="3.8" fill="#FFFFFF" stroke="{MUTED}" stroke-width="1.3"/>')
    parts.append(f'<text x="{lx2+34}" y="{ly2+53}" font-family="{FONT}" font-size="9.3" fill="{MUTED}">Padded optimum (S<tspan baseline-shift="sub" font-size="72%">p</tspan> = ⌈T/K⌉)</text>')
    parts.append(f'<text x="{lx2+10}" y="{ly2+68}" font-family="{FONT}" font-size="9.0" font-weight="600" fill="{SAGE}">Audit: {e4_ver["executed_pairs"]} pairs, {e4_ver["comparison_iff_violations"]} iff viol. (A={e4_arch["A"]}, B={e4_arch["B"]})</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Context Length T (Bytes, Fixed Dim: L<tspan baseline-shift="sub" font-size="72%">G</tspan>·d<tspan baseline-shift="sub" font-size="72%">G</tspan>={e4_arch["A"]}, L<tspan baseline-shift="sub" font-size="72%">L</tspan>·d<tspan baseline-shift="sub" font-size="72%">L</tspan>={e4_arch["B"]})</text>')
    parts.append(f'<text x="652" y="{ay2+ah2/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}" transform="rotate(-90 652 {ay2+ah2/2:.1f})">Patch Width K (Bytes)</text>')

    # --- Panel 03: Static-Graph Causality & Exact Rollout (BPT-5a/5b/5c) ---
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    sx3, sy3 = ax3 + 16, ay3 + 22
    bw3 = 159
    parts.append(f'<rect x="{sx3}" y="{sy3}" width="{bw3}" height="34" fill="#F5F5F5" stroke="{DARK}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{sx3+bw3/2:.1f}" y="{sy3+14}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">Previous Patch P_t</text>')
    parts.append(f'<text x="{sx3+bw3/2:.1f}" y="{sy3+27}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{MUTED}">K fixed context bytes</text>')

    parts.append(f'<rect x="{sx3+bw3}" y="{sy3}" width="{bw3}" height="34" fill="#EDF3FB" stroke="{BLUE}" stroke-width="1.2" rx="0"/>')
    parts.append(f'<text x="{sx3+bw3*1.5:.1f}" y="{sy3+14}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{BLUE}">Committed x<tspan baseline-shift="sub" font-size="72%">0</tspan>…x<tspan baseline-shift="sub" font-size="72%">j−1</tspan></text>')
    parts.append(f'<text x="{sx3+bw3*1.5:.1f}" y="{sy3+27}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{DARK}">Causal prefix (len j)</text>')

    parts.append(f'<rect x="{sx3+bw3*2}" y="{sy3}" width="{bw3}" height="34" fill="#FDF1E8" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="4,3" rx="0"/>')
    parts.append(f'<text x="{sx3+bw3*2.5:.1f}" y="{sy3+14}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{ORANGE}">Uncommitted (?)</text>')
    parts.append(f'<text x="{sx3+bw3*2.5:.1f}" y="{sy3+27}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{MUTED}">Ignored by causal G(x)_j</text>')

    parts.append(f'<rect x="{sx3}" y="{sy3+44}" width="{bw3*3}" height="26" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{sx3+bw3*1.5:.1f}" y="{sy3+61}" text-anchor="middle" font-family="{FONT}" font-size="9.7" font-weight="600" fill="{DARK}">PrefixInvariant(G) ⇔ ∃f, GraphRefines(G,f) ⇔ ∃f, RolloutExact(G,f)</text>')

    c5, v5, m5, ge5 = e5["causal_exhaustive"], e5["converse_exhaustive"], e5["mutation_tests"], e5["gpu_evidence"]
    rows3 = [
        (f"5A Causal Exhaustive (K={c5['K']})", f"{c5['executed_cases']:,} full / {c5['partial_rollout_cases']:,} partial", "0 mism.", SAGE),
        (f"5B Converse iff (K={v5['K']})", f"{v5['graph_oracle_pairs']:,} pairs ({v5['noncausal_graphs']:,} non-causal)", f"{v5['refinement_iff_violations']}/{v5['oracle_existence_iff_violations']} viol.", SAGE),
        (f"5C Fault Injection (K={','.join(map(str, e5['architecture_K']))})", "future_read (spec misses!), stale, write", f"{m5['detected']}/{m5['total']} caught", BLUE),
        ("Archived GPU Scope", f"Spec vs Seq: mism={ge5['spec_vs_seq_mismatches']} | Async GPU diff", "Unrecorded" if not ge5["async_vs_seq_checked"] else "Checked", ORANGE),
    ]
    for idx, (k_t, d_t, r_t, col) in enumerate(rows3):
        yy = sy3 + 96 + idx * 33
        parts.append(f'<line x1="{sx3}" y1="{yy-12}" x2="{sx3+bw3*3}" y2="{yy-12}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{sx3}" y="{yy+2}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">{k_t}</text>')
        parts.append(f'<text x="{sx3}" y="{yy+14}" font-family="{FONT}" font-size="8.9" fill="{MUTED}">{d_t}</text>')
        parts.append(f'<text x="{sx3+bw3*3}" y="{yy+8}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="600" fill="{col}">{r_t}</text>')

    # --- Panel 04: Projected Patch-Encoder Injectivity (BPT-8a/8b/8c) ---
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    sx4, sy4 = ax4 + 16, ay4 + 22
    w4 = 477
    # Schematic comparing MeanPool collision vs Concat + Projection separation
    parts.append(f'<rect x="{sx4}" y="{sy4}" width="232" height="34" fill="#FDF1E8" stroke="{ORANGE}" stroke-width="1.1" rx="0"/>')
    parts.append(f'<text x="{sx4+116}" y="{sy4+14}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{ORANGE}">MeanPool: [a,b,…] ~ [b,a,…]</text>')
    parts.append(f'<text x="{sx4+116}" y="{sy4+27}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{DARK}">100% permutation collision (pool_perm)</text>')

    parts.append(f'<rect x="{sx4+245}" y="{sy4}" width="232" height="34" fill="#EDF3FB" stroke="{BLUE}" stroke-width="1.1" rx="0"/>')
    parts.append(f'<text x="{sx4+361}" y="{sy4+14}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{BLUE}">Concat+Proj: F_K = P ∘ C_E</text>')
    parts.append(f'<text x="{sx4+361}" y="{sy4+27}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{DARK}">‖ΔF‖ ≥ σ_min(W) δ_E √d_H(x,y)</text>')

    parts.append(f'<rect x="{sx4}" y="{sy4+44}" width="{w4}" height="26" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{sx4+w4/2:.1f}" y="{sy4+61}" text-anchor="middle" font-family="{FONT}" font-size="9.7" font-weight="600" fill="{DARK}">Inj_K(P ∘ C_E)  ⇔  Inj(E)  ∧  Sep_K(E, P)   [projected_iff]</text>')

    ex2 = e2["exhaustive_characterization"]
    pr2 = e2["projection_audit"]
    mt2 = e2["mutation_tests"]
    ra2 = e2["rank_audit"]["rows"]
    rk4 = next(r for r in ra2 if r["K"] == 4)
    rk16 = next(r for r in ra2 if r["K"] == 16)
    lb_viol_total = sum(r["distance_bound_violations"] for r in pr2["rows"])
    tr_gpu = e2["trained_gpu_encoder"]

    rows4 = [
        (f"2A Finite Exhaustive (K={ex2['K_values'][0]}..{ex2['K_values'][-1]})", f"{ex2['executed_encoder_cases']} encoders, {ex2['permutation_pairs_checked']} perm pairs", f"{ex2['projected_iff_violations']}/{ex2['pool_permutation_violations']} viol.", SAGE),
        (f"2B Arch-Shaped 320×256 Synthetic", f"{len(pr2['rows'])} configs (K=4,16); {mt2['detected']}/{mt2['total']} mutations (incl. rank-1)", f"{lb_viol_total} lb viol.", BLUE),
        ("2D Unique-Anagram Spectral eRank", f"K=4: {rk4['anagram_erank_gain_x']:.2f}× | K=16: {rk16['anagram_erank_concat']:.1f} vs {rk16['anagram_erank_meanpool']:.1f}", f"{rk16['anagram_erank_gain_x']:.2f}× gain", BLUE),
        ("Archived Trained GPU Weights", "Synthetic projection audit only; trained weights", "Not certified" if not tr_gpu["injectivity_checked"] else "Certified", ORANGE),
    ]
    for idx, (k_t, d_t, r_t, col) in enumerate(rows4):
        yy = sy4 + 96 + idx * 33
        parts.append(f'<line x1="{sx4}" y1="{yy-12}" x2="{sx4+w4}" y2="{yy-12}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{sx4}" y="{yy+2}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">{k_t}</text>')
        parts.append(f'<text x="{sx4}" y="{yy+14}" font-family="{FONT}" font-size="8.9" fill="{MUTED}">{d_t}</text>')
        parts.append(f'<text x="{sx4+w4}" y="{yy+8}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="600" fill="{col}">{r_t}</text>')

    # --- Panel 05: Exact Causal UTF-8 Prefix Visibility (Left: Heatmap, Center: K=2 m=4 Witness, Right: Theorem + Audit) ---
    parts.append(f'<rect x="{ax5}" y="{ay5}" width="{aw5}" height="{ah5}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    s5_sep1 = ax5 + 340
    s5_sep2 = ax5 + 735
    parts.append(f'<line x1="{s5_sep1}" y1="{ay5+12}" x2="{s5_sep1}" y2="{ay5+ah5-12}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<line x1="{s5_sep2}" y1="{ay5+12}" x2="{s5_sep2}" y2="{ay5+ah5-12}" stroke="{BORDER}" stroke-width="1"/>')

    # Left: Uniform Residue Visibility Heatmap (from residue_audit.rows)
    hm_x, hm_y = ax5 + 18, ay5 + 24
    parts.append(f'<text x="{hm_x}" y="{hm_y}" font-family="{FONT}" font-size="10" font-weight="600" fill="{DARK}">Uniform Residue Prefix Visibility (%)</text>')
    hm_ks = [1, 2, 3, 4, 8, 16]
    res_map = {(r["K"], r["m"]): r["uniform_recovery_pct"] for r in e1_obj["residue_audit"]["rows"]}
    cw, ch = 62, 22
    gx0, gy0 = hm_x + 48, hm_y + 24
    for mi, m in enumerate([1, 2, 3, 4]):
        parts.append(f'<text x="{gx0 + mi*cw + cw/2:.1f}" y="{gy0 - 7}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{MUTED}">{m}B</text>')
    for ki, k_v in enumerate(hm_ks):
        ry = gy0 + ki * ch
        parts.append(f'<text x="{gx0 - 8}" y="{ry + 15}" text-anchor="end" font-family="{FONT}" font-size="9.4" font-weight="600" fill="{DARK}">K={k_v}</text>')
        for mi, m in enumerate([1, 2, 3, 4]):
            pct = res_map[(k_v, m)]
            if pct >= 100.0:
                fill_c, txt_c = "#EEF6F2", SAGE
            elif pct > 0.0:
                fill_c, txt_c = "#FDF1E8", ORANGE
            else:
                fill_c, txt_c = "#F5ECEC", "#B84A39"
            cx = gx0 + mi * cw
            parts.append(f'<rect x="{cx}" y="{ry}" width="{cw-2}" height="{ch-2}" fill="{fill_c}" stroke="{BORDER}" stroke-width="0.8" rx="0"/>')
            parts.append(f'<text x="{cx + (cw-2)/2:.1f}" y="{ry + 14.5}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{txt_c}">{pct:.0f}%</text>')

    # Center: Constructive K=2, m=4 Witness (s=3, j=3, t=6, window=[4, 6), missing lead A at idx 3)
    wx0, wy0 = s5_sep1 + 20, ay5 + 24
    parts.append(f'<text x="{wx0}" y="{wy0}" font-family="{FONT}" font-size="10" font-weight="600" fill="{DARK}">Sharpness Witness (K=2, m=4, s=3, j=3, t=6)</text>')
    bw_c = 42
    by_c = wy0 + 26
    cells_w = [
        ("0", "·", "#F5F5F5", MUTED, BORDER),
        ("1", "·", "#F5F5F5", MUTED, BORDER),
        ("2", "·", "#F5F5F5", MUTED, BORDER),
        ("3", "A (miss)", "#FDF1E8", ORANGE, ORANGE),
        ("4", "B (vis)", "#EDF3FB", BLUE, BLUE),
        ("5", "C (vis)", "#EDF3FB", BLUE, BLUE),
        ("6", "D (tgt)", "#EEF6F2", SAGE, SAGE),
        ("7", "?", "#FFFFFF", MUTED, BORDER),
    ]
    for ci, (idx_s, sym, fcol, tcol, bcol) in enumerate(cells_w):
        xx = wx0 + ci * (bw_c + 2)
        parts.append(f'<text x="{xx + bw_c/2:.1f}" y="{by_c - 6}" text-anchor="middle" font-family="{FONT}" font-size="8.6" fill="{MUTED}">{idx_s}</text>')
        parts.append(f'<rect x="{xx}" y="{by_c}" width="{bw_c}" height="34" fill="{fcol}" stroke="{bcol}" stroke-width="1.1" rx="0"/>')
        parts.append(f'<text x="{xx + bw_c/2:.1f}" y="{by_c + 20}" text-anchor="middle" font-family="{FONT}" font-size="8.4" font-weight="600" fill="{tcol}">{sym}</text>')
        if ci in (1, 3, 5):
            parts.append(f'<line x1="{xx + bw_c + 1}" y1="{by_c - 4}" x2="{xx + bw_c + 1}" y2="{by_c + 38}" stroke="{DARK}" stroke-width="1.2" stroke-dasharray="2,2"/>')
    # Bracket for window [4, 6)
    x_w4 = wx0 + 4 * (bw_c + 2)
    x_w6 = wx0 + 6 * (bw_c + 2) - 2
    parts.append(f'<line x1="{x_w4}" y1="{by_c + 44}" x2="{x_w6}" y2="{by_c + 44}" stroke="{BLUE}" stroke-width="1.5"/>')
    parts.append(f'<text x="{(x_w4+x_w6)/2:.1f}" y="{by_c + 58}" text-anchor="middle" font-family="{FONT}" font-size="8.9" font-weight="600" fill="{BLUE}">W_2(6) = [4, 6)</text>')
    parts.append(f'<text x="{wx0}" y="{by_c + 82}" font-family="{FONT}" font-size="8.9" fill="{DARK}">Lead byte <tspan fill="{ORANGE}" font-weight="600">A (idx 3)</tspan> drops out of local window <tspan fill="{BLUE}" font-weight="600">[4, 6)</tspan> at t=6;</text>')
    parts.append(f'<text x="{wx0}" y="{by_c + 96}" font-family="{FONT}" font-size="8.9" fill="{MUTED}">target D (idx 6) &amp; future ? (idx 7) strictly excluded (BPT-6a).</text>')
    parts.append(f'<text x="{wx0}" y="{by_c + 114}" font-family="{FONT}" font-size="8.8" font-weight="600" fill="{SAGE}">For K ≥ 3: worst residue (K−1)+(m−1) ≤ 2K−1 &lt; 2K (0 misses).</text>')

    # Right: Quantified iff Theorem + Exp 1A-1E Audit Totals
    rx5, ry5 = s5_sep2 + 18, ay5 + 24
    ra1, sa1, rf1, m1 = e1_obj["residue_audit"], e1_obj["sharpness_audit"], e1_obj["rfc3629_audit"], e1_obj["mutation_tests"]
    parts.append(f'<text x="{rx5}" y="{ry5}" font-family="{FONT}" font-size="10" font-weight="600" fill="{DARK}">Lean BPT-6 Characterization &amp; Exp 1A–1E Audit</text>')
    parts.append(f'<rect x="{rx5}" y="{ry5+10}" width="370" height="32" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{rx5+185}" y="{ry5+24}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{DARK}">(∀s, ∀j&lt;m: Visible(K,s,j)) ⇔ K ≥ m−1</text>')
    parts.append(f'<text x="{rx5+185}" y="{ry5+37}" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="600" fill="{BLUE}">RFC 3629 (1≤m≤4): Uniform Visibility ⇔ K ≥ {utf8_min_k}</text>')

    rows5 = [
        ("1A Residue Oracle", f"{ra1['residue_cases']} residues / {ra1['byte_position_cases']} pos ({ra1['continuation_cases']} cont)", f"{ra1['prefix_iff_violations']}/{ra1['causality_violations']} viol.", SAGE),
        ("1B Sharpness &amp; Count", f"N_fail = min(K, max(0, m−1−K)); K&lt;m−1 witnesses", f"{sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']} caught", SAGE),
        ("1C RFC 3629 Scalars", f"{rf1['scalar_values_checked']:,} scalars (1–4B); invalid rejected", f"{rf1['invalid_rejected']}/{rf1['invalid_cases']} rej.", BLUE),
        ("1D/E Corpora &amp; Mut", f"8 corpora + alignment sweep; fault mutations", f"{m1['detected']}/{m1['total']} mut", BLUE),
    ]
    for idx, (k_t, d_t, r_t, col) in enumerate(rows5):
        yy = ry5 + 62 + idx * 28
        parts.append(f'<line x1="{rx5}" y1="{yy-10}" x2="{rx5+370}" y2="{yy-10}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{rx5}" y="{yy+2}" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{DARK}">{k_t}</text>')
        parts.append(f'<text x="{rx5}" y="{yy+13}" font-family="{FONT}" font-size="8.4" fill="{MUTED}">{d_t}</text>')
        parts.append(f'<text x="{rx5+370}" y="{yy+7}" text-anchor="end" font-family="{FONT}" font-size="9.3" font-weight="600" fill="{col}">{r_t}</text>')

    parts.append("</svg>")

    svg_path = FIG_DIR / "fig05_bpt_v02_crossover_and_scaling.svg"
    png_path = FIG_DIR / "fig05_bpt_v02_crossover_and_scaling.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


if __name__ == "__main__":
    main()
