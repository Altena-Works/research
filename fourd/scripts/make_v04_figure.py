"""
Generate standalone white-base (rx="0") 2x2 4-panel SVG + 2x PNG Figure 6 for FourD v0.4:
  (01) 64-Layer StateFlow Lyapunov Stability (v0.3 2^L amp / 4^L energy blowup vs v0.4 Givens & Convex)
  (02) Honest Gauge-Manifold G=4 Reconstruction Accuracy Boundary (D=512, R=16/32 across rho=0..0.95)
  (03) Complex-WY-Spec 4-Token Acceptance Rate Sweep & Exact Breakeven p*=0.5468
  (04) Prime-Log vs. RoPE Geometric Pure-Phase Associative Recall SNR Scaling (H=8..128, K=64)
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RES_PATH = BASE / "results" / "results_v04_theory_and_audit.json"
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
    s_rows = res["exp1_stateflow_64L"]["rows"]
    max_drift = res["exp1_stateflow_64L"]["max_unitary_energy_drift_64L"]
    g_rows = [r for r in res["exp2_gauge_manifold_audit"]["rows"] if r["D"] == 512 and r["R"] in (16, 32)]
    e3 = res["exp3_spec_and_phase_snr"]
    sw_rows = e3["acceptance_sweep"]
    dep_rows = {r["process"]: r for r in e3["dependence_counterexamples"]}
    ov_rows = {round(r["overhead_us"]): r for r in e3["overhead_sensitivity"]}
    snr_rows = e3["phase_snr_scaling"]
    p_star = e3["p_breakeven"]
    d_ceil = e3["d_overhead_ceiling_us"]
    snr_128_rope = next(r["snr_gain_vs_canonical_rope_x"] for r in snr_rows if r["H"] == 128)
    snr_128_ctrl = next(r["snr_gain_vs_matched_geom_x"] for r in snr_rows if r["H"] == 128)

    w, h = 1280, 860
    ax1, ay1, aw1, ah1 = 80, 114, 510, 290
    ax2, ay2, aw2, ah2 = 710, 114, 510, 290
    ax3, ay3, aw3, ah3 = 80, 502, 510, 286
    ax4, ay4, aw4, ah4 = 710, 502, 510, 286

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="44" font-family="{FONT}" font-size="19.5" font-weight="300" fill="{DARK}">FourD v0.4: StateFlow Stability, Gauge-Manifold, Speculative &amp; Phase SNR</text>',
        f'<text x="1240" y="40" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">Unitary 64L <tspan font-weight="600" fill="{SAGE}">{max_drift:.2e}</tspan>  |  G=4 <tspan font-weight="600" fill="{BLUE}">ρ≥0.85</tspan>  |  p*(d=0) <tspan font-weight="600" fill="{ORANGE}">{p_star:.4f}</tspan>  |  H=128 RoPE <tspan font-weight="600" fill="{DARK}">{snr_128_rope:.2f}×</tspan> (Ctrl {snr_128_ctrl:.2f}×)</text>',
        f'<line x1="40" y1="60" x2="1240" y2="60" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: 64-Layer StateFlow Energy ---
    parts.append(f'<text x="{ax1}" y="{ay1-16}" font-family="{FONT}" font-size="12.8" font-weight="600" fill="{DARK}">01  StateFlow Energy Trajectory (L=1..64, 4<tspan baseline-shift="super" font-size="9">L</tspan> vs. O(1))</text>')
    parts.append(f'<text x="{ax1+aw1}" y="{ay1-16}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">LYAPUNOV BOUND</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_min_a, y_max_a = -4.0, 42.0
    sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    for yv in [0, 10, 20, 30, 40]:
        yy = ay1 + ah1 - ((yv - y_min_a) / (y_max_a - y_min_a)) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lbl = "10⁰ (1)" if yv == 0 else f"10{str(yv).translate(sup_map)}"
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{lbl}</text>')

    def px1(L_val: int) -> float:
        return ax1 + 24 + ((L_val - 1) / 63.0) * (aw1 - 48)
    def py1(lv: float) -> float:
        v = max(y_min_a, min(y_max_a, lv))
        return ay1 + ah1 - ((v - y_min_a) / (y_max_a - y_min_a)) * ah1

    parts.append(f'<line x1="{ax1}" y1="{py1(0.0):.1f}" x2="{ax1+aw1}" y2="{py1(0.0):.1f}" stroke="{DARK}" stroke-width="1" stroke-dasharray="4,4"/>')
    series_a = [
        ('v0.3 Duplicated-input 4<tspan baseline-shift="super" font-size="7.2">L</tspan> envelope', [r["v03_coherent_log10"] for r in s_rows], ORANGE, "none"),
        ('v0.3 Shift-register Fibonacci (F<tspan baseline-shift="sub" font-size="7.2">L+2</tspan>²)', [r["v03_fib_log10"] for r in s_rows], VIOLET, "5,4"),
        ("v0.4 Exact Unitary Givens (|w|²+|g|²=1)", [math.log10(r["v04_unitary_energy"]) for r in s_rows], SAGE, "none"),
        ("v0.4 Scalar Convex (2(|w|²+|g|²)≤1)", [math.log10(r["v04_convex_energy"]) for r in s_rows], BLUE, "none"),
    ]
    for label, vals, col, dash in series_a:
        pts = " ".join(f"{px1(r['L']):.1f},{py1(v):.1f}" for r, v in zip(s_rows, vals))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for r, v in zip(s_rows, vals):
            parts.append(f'<rect x="{px1(r["L"])-3:.1f}" y="{py1(v)-3:.1f}" width="6" height="6" fill="{col}" rx="0"/>')
    for L_lbl in [1, 16, 32, 48, 64]:
        parts.append(f'<text x="{px1(L_lbl):.1f}" y="{ay1+ah1+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">L={L_lbl}</text>')
    for idx, (label, _, col, dash) in enumerate(series_a):
        ly = ay1 + 17 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{ax1+12}" y1="{ly}" x2="{ax1+34}" y2="{ly}" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{ax1+42}" y="{ly+4}" font-family="{FONT}" font-size="9.8" fill="{DARK}">{label}</text>')
    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Layer Depth L</text>')

    # --- Panel 02: Honest Gauge-Manifold G=4 Audit ---
    parts.append(f'<text x="{ax2}" y="{ay2-16}" font-family="{FONT}" font-size="12.8" font-weight="600" fill="{DARK}">02  Gauge-Manifold G=4 Error vs. Correlation ρ (D=512)</text>')
    parts.append(f'<text x="{ax2+aw2}" y="{ay2-16}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">SYNTHETIC RANK AUDIT</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_max_b = 0.42
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4]:
        yy = ay2 + ah2 - (yv / y_max_b) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{int(yv*100)}%</text>')
    y_15 = ay2 + ah2 - (0.15 / y_max_b) * ah2
    parts.append(f'<line x1="{ax2}" y1="{y_15:.1f}" x2="{ax2+aw2}" y2="{y_15:.1f}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax2+aw2-10}" y="{y_15-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{ORANGE}">15% Frobenius Fidelity Threshold</text>')
    rhos = [0.0, 0.60, 0.85, 0.95]
    bw = 38
    for i, rho in enumerate(rhos):
        r16 = next(x for x in g_rows if x["rho_interlayer"] == rho and x["R"] == 16)
        r32 = next(x for x in g_rows if x["rho_interlayer"] == rho and x["R"] == 32)
        gx = ax2 + 72 + i * 122
        y16 = ay2 + ah2 - (r16["mean_rel_frob_err"] / y_max_b) * ah2
        y32 = ay2 + ah2 - (r32["mean_rel_frob_err"] / y_max_b) * ah2
        base_y = ay2 + ah2
        col16 = BLUE if r16["passes_15pct_frob_gate"] else "#D0D5DD"
        col32 = SAGE if r32["passes_15pct_frob_gate"] else "#B0B7C3"
        parts.append(f'<rect x="{gx - bw - 3:.1f}" y="{y16:.1f}" width="{bw}" height="{base_y - y16:.1f}" fill="{col16}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        parts.append(f'<rect x="{gx + 3:.1f}" y="{y32:.1f}" width="{bw}" height="{base_y - y32:.1f}" fill="{col32}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        if abs(r16["mean_rel_frob_err"] - 0.15) < 0.02:
            parts.append(f'<text x="{gx - bw/2 - 3:.1f}" y="{y16+14:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.3" font-weight="600" fill="#FFFFFF">{100*r16["mean_rel_frob_err"]:.1f}%</text>')
        else:
            parts.append(f'<text x="{gx - bw/2 - 3:.1f}" y="{y16-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.3" fill="{DARK}">{100*r16["mean_rel_frob_err"]:.1f}%</text>')
        parts.append(f'<text x="{gx + bw/2 + 3:.1f}" y="{y32-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.3" fill="{DARK}">{100*r32["mean_rel_frob_err"]:.1f}%</text>')
        status = "PASS" if r16["passes_15pct_frob_gate"] else "FAIL"
        st_col = SAGE if r16["passes_15pct_frob_gate"] else ORANGE
        parts.append(f'<text x="{gx:.1f}" y="{ay2+ah2+16}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">ρ={rho:.2f}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay2+ah2+29}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{st_col}">{status}</text>')
    parts.append(f'<rect x="{ax2+aw2-222}" y="{ay2+12}" width="10" height="10" fill="{BLUE}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{ax2+aw2-206}" y="{ay2+20.5}" font-family="{FONT}" font-size="9.6" fill="{DARK}">R=16 (3.20× comp., gray=fail)</text>')
    parts.append(f'<rect x="{ax2+aw2-222}" y="{ay2+28}" width="10" height="10" fill="{SAGE}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{ax2+aw2-206}" y="{ay2+36.5}" font-family="{FONT}" font-size="9.6" fill="{DARK}">R=32 (2.67× comp., gray=fail)</text>')
    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+44}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Synthetic Mixing Parameter ρ (G=4 Group-Mean + SVD)</text>')

    # --- Panel 03: Complex-WY-Spec Acceptance Sweep ---
    parts.append(f'<text x="{ax3}" y="{ay3-16}" font-family="{FONT}" font-size="12.8" font-weight="600" fill="{DARK}">03  Complex-WY-Spec Speedup &amp; Prefix Breakeven</text>')
    parts.append(f'<text x="{ax3+aw3}" y="{ay3-16}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">PREFIX BREAKEVEN</text>')
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_min_c, y_max_c = 0.65, 2.15
    for yv in [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
        yy = ay3 + ah3 - ((yv - y_min_c) / (y_max_c - y_min_c)) * ah3
        parts.append(f'<line x1="{ax3}" y1="{yy:.1f}" x2="{ax3+aw3}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax3-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{yv:.2f}×</text>')

    def px3(p: float) -> float:
        return ax3 + 26 + ((p - 0.50) / 0.50) * (aw3 - 52)
    def py3(sp: float) -> float:
        return ay3 + ah3 - ((sp - y_min_c) / (y_max_c - y_min_c)) * ah3

    y_1x = py3(1.0)
    parts.append(f'<line x1="{ax3}" y1="{y_1x:.1f}" x2="{ax3+aw3}" y2="{y_1x:.1f}" stroke="{DARK}" stroke-width="1.1" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax3+aw3-10}" y="{y_1x-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.2" fill="{MUTED}">1.00× Sequential Parity</text>')
    x_ps = px3(p_star)
    parts.append(f'<line x1="{x_ps:.1f}" y1="{ay3}" x2="{x_ps:.1f}" y2="{ay3+ah3}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{x_ps+6:.1f}" y="{ay3+18}" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{ORANGE}">p*(d=0) = {p_star:.4f}</text>')

    pts3 = " ".join(f"{px3(r['p_acc']):.1f},{py3(r['effective_speedup_x']):.1f}" for r in sw_rows)
    parts.append(f'<polyline points="{pts3}" fill="none" stroke="{BLUE}" stroke-width="2.3"/>')
    for r in sw_rows:
        cx, cy = px3(r["p_acc"]), py3(r["effective_speedup_x"])
        col = BLUE if r["beats_sequential"] else ORANGE
        parts.append(f'<rect x="{cx-3.5:.1f}" y="{cy-3.5:.1f}" width="7" height="7" fill="{col}" stroke="#FFFFFF" stroke-width="0.8" rx="0"/>')
    # Dependence counterexamples at marginal p=0.50 (d=0), placed cleanly to the right of x_ps with leader lines
    dep_corr = dep_rows["perfectly_correlated"]
    dep_alt = dep_rows["alternating_random_phase"]
    cx50 = px3(0.50)
    cy_corr, cy_alt = py3(dep_corr["effective_speedup_x"]), py3(dep_alt["effective_speedup_x"])
    lbl_x = x_ps + 8.0
    parts.append(f'<line x1="{cx50:.1f}" y1="{cy_corr:.1f}" x2="{cx50:.1f}" y2="{cy_alt:.1f}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="2,2"/>')
    parts.append(f'<line x1="{cx50+4:.1f}" y1="{cy_corr:.1f}" x2="{lbl_x-3:.1f}" y2="{cy_corr:.1f}" stroke="{SAGE}" stroke-width="0.9" stroke-dasharray="2,2"/>')
    parts.append(f'<rect x="{cx50-4:.1f}" y="{cy_corr-4:.1f}" width="8" height="8" fill="{SAGE}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{lbl_x:.1f}" y="{cy_corr+3:.1f}" font-family="{FONT}" font-size="9.0" font-weight="600" fill="{SAGE}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">Corr. {dep_corr["effective_speedup_x"]:.2f}×</text>')
    parts.append(f'<line x1="{cx50+4:.1f}" y1="{cy_alt:.1f}" x2="{lbl_x-3:.1f}" y2="{cy_alt:.1f}" stroke="{VIOLET}" stroke-width="0.9" stroke-dasharray="2,2"/>')
    parts.append(f'<rect x="{cx50-4:.1f}" y="{cy_alt-4:.1f}" width="8" height="8" fill="{VIOLET}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{lbl_x:.1f}" y="{cy_alt+3:.1f}" font-family="{FONT}" font-size="9.0" font-weight="600" fill="{VIOLET}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">Alt. {dep_alt["effective_speedup_x"]:.2f}×</text>')
    # Annotate key points on homogeneous curve cleanly
    r50 = next(x for x in sw_rows if abs(x["p_acc"] - 0.5) < 1e-9)
    cy50 = py3(r50["effective_speedup_x"])
    parts.append(f'<line x1="{cx50+4:.1f}" y1="{cy50:.1f}" x2="{lbl_x-3:.1f}" y2="{cy50:.1f}" stroke="{MUTED}" stroke-width="0.9" stroke-dasharray="2,2"/>')
    parts.append(f'<text x="{lbl_x:.1f}" y="{cy50+3:.1f}" font-family="{FONT}" font-size="9.0" font-weight="600" fill="{DARK}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">Indep. {r50["effective_speedup_x"]:.2f}×</text>')
    for p_ann, dx, dy, anch in [(0.7, -8, -10, "end"), (0.85, -8, -10, "end"), (1.0, -8, -10, "end")]:
        r = next(x for x in sw_rows if abs(x["p_acc"] - p_ann) < 1e-9)
        cx, cy = px3(r["p_acc"]), py3(r["effective_speedup_x"])
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anch}" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{DARK}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">{r["effective_speedup_x"]:.2f}×</text>')
    # Clean overhead-sensitivity inset in bottom-right whitespace
    obx, oby, obw, obh = ax3 + aw3 - 232, ay3 + ah3 - 66, 222, 56
    parts.append(f'<rect x="{obx}" y="{oby}" width="{obw}" height="{obh}" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{obx+9}" y="{oby+16}" font-family="{FONT}" font-size="9.3" font-weight="600" fill="{DARK}">Draft Overhead Sensitivity d (µs)</text>')
    parts.append(f'<text x="{obx+9}" y="{oby+32}" font-family="{FONT}" font-size="8.9" fill="{MUTED}">d=20: p*={ov_rows[20]["p_breakeven"]:.4f}  |  d=50: p*={ov_rows[50]["p_breakeven"]:.4f}</text>')
    parts.append(f'<text x="{obx+9}" y="{oby+47}" font-family="{FONT}" font-size="8.9" fill="{ORANGE}">d=100: {ov_rows[100]["p_breakeven"]:.4f}  |  d≥{d_ceil:.2f}: no gain</text>')
    for pv in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        parts.append(f'<text x="{px3(pv):.1f}" y="{ay3+ah3+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">{pv:.1f}</text>')
    parts.append(f'<text x="{ax3+aw3/2:.1f}" y="{ay3+ah3+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Marginal / Homogeneous Acceptance p (Rust CPU Verify = {e3["spec_4tok_us"]:.2f} µs)</text>')

    # --- Panel 04: Distribution-Correct Pure-Phase SNR Ratios H=8..128 (vs. Canonical RoPE & Matched Control) ---
    parts.append(f'<text x="{ax4}" y="{ay4-16}" font-family="{FONT}" font-size="12.8" font-weight="600" fill="{DARK}">04  Pure-Phase SNR Ratios: Canonical RoPE vs. Matched Control</text>')
    parts.append(f'<text x="{ax4+aw4}" y="{ay4-16}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{MUTED}">TRIANGULAR LAG</text>')
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_max_d = 7.5
    for yv in [0, 1, 2, 3, 4, 5, 6, 7]:
        yy = ay4 + ah4 - (yv / y_max_d) * ah4
        parts.append(f'<line x1="{ax4}" y1="{yy:.1f}" x2="{ax4+aw4}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax4-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{yv}×</text>')
    y_base1 = ay4 + ah4 - (1.0 / y_max_d) * ah4
    parts.append(f'<line x1="{ax4}" y1="{y_base1:.1f}" x2="{ax4+aw4}" y2="{y_base1:.1f}" stroke="{DARK}" stroke-width="1.1" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax4+aw4-10}" y="{y_base1-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.2" fill="{MUTED}">1.00× Parity</text>')

    xs4 = [ax4 + 54 + i * 100 for i in range(len(snr_rows))]
    def py4(val: float) -> float:
        return ay4 + ah4 - (val / y_max_d) * ah4

    pts_rope = " ".join(f"{gx:.1f},{py4(r['snr_gain_vs_canonical_rope_x']):.1f}" for gx, r in zip(xs4, snr_rows))
    pts_ctrl = " ".join(f"{gx:.1f},{py4(r['snr_gain_vs_matched_geom_x']):.1f}" for gx, r in zip(xs4, snr_rows))
    parts.append(f'<polyline points="{pts_rope}" fill="none" stroke="{BLUE}" stroke-width="2.3"/>')
    parts.append(f'<polyline points="{pts_ctrl}" fill="none" stroke="{ORANGE}" stroke-width="2.3" stroke-dasharray="5,3"/>')

    for gx, r in zip(xs4, snr_rows):
        yr = py4(r["snr_gain_vs_canonical_rope_x"])
        yc = py4(r["snr_gain_vs_matched_geom_x"])
        parts.append(f'<rect x="{gx-3.5:.1f}" y="{yr-3.5:.1f}" width="7" height="7" fill="{BLUE}" stroke="#FFFFFF" stroke-width="0.8" rx="0"/>')
        parts.append(f'<text x="{gx:.1f}" y="{yr-9:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{BLUE}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">{r["snr_gain_vs_canonical_rope_x"]:.2f}×</text>')
        parts.append(f'<rect x="{gx-3.5:.1f}" y="{yc-3.5:.1f}" width="7" height="7" fill="{ORANGE}" stroke="#FFFFFF" stroke-width="0.8" rx="0"/>')
        parts.append(f'<text x="{gx:.1f}" y="{yc+15:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.1" font-weight="600" fill="{ORANGE}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">{r["snr_gain_vs_matched_geom_x"]:.3f}×</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay4+ah4+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">H={r["H"]}</text>')

    # Clean legend box inside Panel 04 top-left open space
    bx, by, bw_box, bh_box = ax4 + 14, ay4 + 14, 274, 52
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw_box}" height="{bh_box}" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<line x1="{bx+10}" y1="{by+17}" x2="{bx+30}" y2="{by+17}" stroke="{BLUE}" stroke-width="2.3"/>')
    parts.append(f'<text x="{bx+38}" y="{by+20.5}" font-family="{FONT}" font-size="9.4" fill="{DARK}">Prime-Log / Canonical RoPE (1.80× → {snr_128_rope:.2f}×)</text>')
    parts.append(f'<line x1="{bx+10}" y1="{by+36}" x2="{bx+30}" y2="{by+36}" stroke="{ORANGE}" stroke-width="2.3" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{bx+38}" y="{by+39.5}" font-family="{FONT}" font-size="9.4" fill="{DARK}">Prime-Log / Matched Geom. (0.994× → {snr_128_ctrl:.3f}×)</text>')
    parts.append(f'<text x="{ax4+aw4/2:.1f}" y="{ay4+ah4+38}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">Complex Phase Heads H (T=512, K=64; Triangular Pairwise Lags)</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig6_fourd_v04_lyapunov_and_gauge_audit.svg"
    png_path = FIG_DIR / "fig6_fourd_v04_lyapunov_and_gauge_audit.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


if __name__ == "__main__":
    main()
