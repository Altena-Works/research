"""
Generate 2 standalone white-base (rx="0") SVG + 2x PNG figures for:
  Prompt-0, Harness-0 Reversible Output Control v0.2.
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
RES_PATH = BASE / "results" / "results_v02_theory_gate.json"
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
LIGHT_BG = "#F5F5F5"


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


def make_fig01_woodbury_and_kl(res: dict) -> None:
    w, h = 1280, 520
    sweep = [r for r in res["exp1_woodbury_minimax"]["sweep"] if isinstance(r["lambda"], (int, float))]
    hard = [r for r in res["exp1_woodbury_minimax"]["sweep"] if not isinstance(r["lambda"], (int, float))][0]
    kl_rows = res["exp2_quadratic_kl_synergy"]["real_table1_checks"]

    # Panel A (left): x = OOD top-r reduction (log10), y = Dialogue retention (%)
    ax1, ay1, aw1, ah1 = 80, 120, 510, 320
    # Panel B (right): grouped bar chart on log scale (or normalized ratio) for 3 corpora
    ax2, ay2, aw2, ah2 = 710, 120, 510, 320

    # Dynamic KPI values from JSON
    viol = res["exp1_woodbury_minimax"]["max_minimax_violation"]
    py_ratio = kl_rows[1]["ratio_actual_over_indep"]
    min_r = min(r["ratio_actual_over_indep"] for r in kl_rows)
    max_r = max(r["ratio_actual_over_indep"] for r in kl_rows)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        # Main Title (light weight 300) + Pure Typographic KPI Strip
        f'<text x="40" y="46" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">Woodbury Spectral Bound &amp; Quadratic Fisher–KL Interaction</text>',
        f'<text x="1240" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">Bound Violation <tspan font-weight="600" fill="{DARK}">{viol:.1f}</tspan>  |  Python Ratio <tspan font-weight="600" fill="{BLUE}">{py_ratio:.3f}×</tspan>  |  3-Corpus Band <tspan font-weight="600" fill="{DARK}">{min_r:.2f}×–{max_r:.2f}×</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
        # Panel headers (01 / 02 + right-aligned category tag)
        f'<text x="{ax1}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  Woodbury Soft Ridge (Two-Spike Synthetic Spectrum, D=2048)</text>',
        f'<text x="{ax1+aw1}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">SPECTRAL CAP 1/(4λ)</text>',
        f'<text x="{ax2}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Empirical ΔNLL vs. Multiplicative Baseline (Qwen2.5-3B)</text>',
        f'<text x="{ax2+aw2}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">INTERACTION RATIO</text>',
    ]

    # --- Panel A: x = log10(ood_topr_reduction_x) in [1.0, 2.2], y = dialogue retention [0, 100] ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for yv in [0, 20, 40, 60, 80, 100]:
        yy = ay1 + ah1 - (yv / 100.0) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{yv}%</text>')

    # X axis: lambda values plotted as categorical log-spaced indices (0..6 for lam=0.25..16, plus 7 for Hard inf)
    pts_all = sweep + [hard]
    n_pts = len(pts_all)
    def px_a(i: int) -> float:
        return ax1 + 35 + i * ((aw1 - 70) / (n_pts - 1))
    def py_a(pct: float) -> float:
        return ay1 + ah1 - (pct / 100.0) * ah1

    # Draw polyline for finite lambdas
    poly = " ".join(f"{px_a(i):.1f},{py_a(p['dialogue_energy_retained_pct']):.1f}" for i, p in enumerate(sweep))
    parts.append(f'<polyline points="{poly}" fill="none" stroke="{DARK}" stroke-width="2"/>')
    # Dashed drop to hard nullspace projection
    parts.append(
        f'<line x1="{px_a(len(sweep)-1):.1f}" y1="{py_a(sweep[-1]["dialogue_energy_retained_pct"]):.1f}" '
        f'x2="{px_a(len(sweep)):.1f}" y2="{py_a(hard["dialogue_energy_retained_pct"]):.1f}" '
        f'stroke="{ORANGE}" stroke-width="1.6" stroke-dasharray="5,4"/>'
    )

    for i, p in enumerate(pts_all):
        cx = px_a(i)
        cy = py_a(p["dialogue_energy_retained_pct"])
        lam = p["lambda"]
        is_opt = (lam == 2.0)
        is_hard = not isinstance(lam, (int, float))
        col = BLUE if is_opt else (ORANGE if is_hard else DARK)
        sz = 6 if (is_opt or is_hard) else 4
        parts.append(f'<rect x="{cx-sz:.1f}" y="{cy-sz:.1f}" width="{2*sz}" height="{2*sz}" fill="{col}" stroke="#FFFFFF" stroke-width="1" rx="0"/>')
        lbl = "∞ (Hard)" if is_hard else f"λ={lam:g}"
        parts.append(f'<text x="{cx:.1f}" y="{ay1+ah1+20}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK if (is_opt or is_hard) else MUTED}">{lbl}</text>')
        if is_opt:
            parts.append(f'<text x="{cx+10:.1f}" y="{cy-14:.1f}" font-family="{FONT}" font-size="11" font-weight="600" fill="{BLUE}">λ={lam:g}: {p["dialogue_energy_retained_pct"]:.1f}% dlg</text>')
            parts.append(f'<text x="{cx+10:.1f}" y="{cy-1:.1f}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{p["ood_topr_reduction_x"]:.1f}× synth. trace, cap {p["minimax_bound_1_over_4lam"]:.3f}</text>')
        elif is_hard:
            parts.append(f'<text x="{cx-10:.1f}" y="{cy-12:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="600" fill="{ORANGE}">Hard Proj: {p["dialogue_energy_retained_pct"]:.1f}%</text>')
            parts.append(f'<text x="{cx-10:.1f}" y="{cy+1:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="{MUTED}">erases shared subspace</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Woodbury Ridge Weight λ (vs. Hard Null-Space Projection λ→∞)</text>')
    parts.append(f'<text x="26" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 26 {ay1+ah1/2:.1f})">Dialogue Subspace Energy Retained (%)</text>')

    # --- Panel B: Predicted (Indep) vs Actual ΔNLL on log10 scale for 3 corpora ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    # Log10 scale from -4.3 to -2.15 for clean headroom above Unseen Sci Prose bar
    log_min, log_max = -4.3, -2.15
    def py_b(val: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val, 1e-6))))
        return ay2 + ah2 - ((lv - log_min) / (log_max - log_min)) * ah2

    for exp_v, lbl in [(-4.0, "10⁻⁴"), (-3.5, "3×10⁻⁴"), (-3.0, "10⁻³"), (-2.5, "3×10⁻³")]:
        yy = ay2 + ah2 - ((exp_v - log_min) / (log_max - log_min)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{lbl}</text>')

    labels_b = ["WikiText-2", "Unseen Python", "Unseen Sci Prose"]
    bar_w = 46
    for i, (row, name) in enumerate(zip(kl_rows, labels_b)):
        gx = ax2 + 85 + i * 165
        y_pred = py_b(row["pred_multiplicative_indep"])
        y_act = py_b(row["delta_nll_PG_actual"])
        base_y = ay2 + ah2
        # Predicted bar (neutral gray)
        parts.append(f'<rect x="{gx - bar_w - 4:.1f}" y="{y_pred:.1f}" width="{bar_w}" height="{base_y - y_pred:.1f}" fill="#D0D5DD" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        # Actual bar (muted blue across all 3 corpora; avoids unsupported causal sign attribution)
        act_col = BLUE
        parts.append(f'<rect x="{gx + 4:.1f}" y="{y_act:.1f}" width="{bar_w}" height="{base_y - y_act:.1f}" fill="{act_col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        # Ratio annotation above bars
        top_y = min(y_pred, y_act) - 10
        parts.append(f'<text x="{gx:.1f}" y="{top_y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="{act_col}" paint-order="stroke" stroke="#FFFFFF" stroke-width="3">{row["ratio_actual_over_indep"]:.3f}×</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay2+ah2+20}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{DARK}">{name}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay2+ah2+35}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="{MUTED}">({row["total_reduction_x"]:.0f}× ΔNLL red.)</text>')

    # Legend inside Panel B top-left
    lx, ly = ax2 + 16, ay2 + 16
    parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" fill="#D0D5DD" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{lx+18}" y="{ly+10}" font-family="{FONT}" font-size="10.5" fill="{DARK}">Multiplicative Baseline (ΔNLL<tspan baseline-shift="sub" font-size="8">P</tspan>·ΔNLL<tspan baseline-shift="sub" font-size="8">g</tspan> / ΔNLL<tspan baseline-shift="sub" font-size="8">raw</tspan>)</text>')
    parts.append(f'<rect x="{lx}" y="{ly+20}" width="12" height="12" fill="{BLUE}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
    parts.append(f'<text x="{lx+18}" y="{ly+30}" font-family="{FONT}" font-size="10.5" fill="{DARK}">Measured Full M1 ΔNLL (Qwen2.5-3B)</text>')

    parts.append(f'<text x="{ax2-54}" y="{ay2+ah2/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 {ax2-54} {ay2+ah2/2:.1f})">OOD Log-PPL Drift ΔNLL (log scale)</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig01_v02_woodbury_and_kl.svg"
    png_path = FIG_DIR / "fig01_v02_woodbury_and_kl.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig02_multimodule_and_ibp(res: dict) -> None:
    w, h = 1280, 520
    coll_rows = [r for r in res["exp3_multimodule_collision"]["rows"] if r["rho"] in (0.0, 0.25)]
    ibp_rows = res["exp4_ibp_gate_certificate"]["rows"]

    ax1, ay1, aw1, ah1 = 80, 120, 510, 320
    ax2, ay2, aw2, ah2 = 710, 120, 510, 320

    m16_cut = next(r["max_norm_reduction_x"] for r in coll_rows if r["M"] == 16 and r["rho"] == 0.25)
    l1_ratio = res["exp4_ibp_gate_certificate"]["l1_over_l2_ratio"]
    sqrt_d = res["exp4_ibp_gate_certificate"]["enclosing_l2_coeff_sqrtD"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="46" font-family="{FONT}" font-size="22" font-weight="300" fill="{DARK}">Null-Slot Multi-Module Collision Scaling &amp; Gate Safety Certificates</text>',
        f'<text x="1240" y="42" text-anchor="end" font-family="{FONT}" font-size="12" fill="{MUTED}">M=16 Sample-Max Cut (ρ=0.25) <tspan font-weight="600" fill="{BLUE}">{m16_cut:.2f}×</tspan>  |  Envelope <tspan font-weight="600" fill="{SAGE}">100%</tspan>  |  ‖w‖₁={l1_ratio:.2f} ≤ √D={sqrt_d:.2f}</text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{ax1}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">01  Multi-Module Sample-Max Norm (2,000 trials/cell)</text>',
        f'<text x="{ax1+aw1}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">NULL-SLOT SIMPLEX</text>',
        f'<text x="{ax2}" y="98" font-family="{FONT}" font-size="13" font-weight="600" fill="{DARK}">02  Gate Certificates: ℓ<tspan baseline-shift="sub" font-size="9.5">∞</tspan> Box IBP vs. ℓ₂ Ball Lipschitz (D=2048)</text>',
        f'<text x="{ax2+aw2}" y="98" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">BUDGET GEOMETRY</text>',
    ]

    # --- Panel A: M=2,4,8,16 max norm ---
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    y_max_a = 2.0
    for yv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        yy = ay1 + ah1 - (yv / y_max_a) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{yv:.1f}</text>')

    Ms = [2, 4, 8, 16]
    def px1(i: int) -> float:
        return ax1 + 55 + i * ((aw1 - 110) / (len(Ms) - 1))
    def py1(v: float) -> float:
        return ay1 + ah1 - (v / y_max_a) * ah1

    # Unit cap dashed line at y=1.0
    y_cap = py1(1.0)
    parts.append(f'<line x1="{ax1}" y1="{y_cap:.1f}" x2="{ax1+aw1}" y2="{y_cap:.1f}" stroke="{SAGE}" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{ax1+aw1-8}" y="{y_cap-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="{SAGE}">Null-Slot Universal Cap (‖Δ‖₂ ≤ 1.0)</text>')

    series_a = [
        ("Independent Sigmoid (ρ=0.25)", 0.25, "indep_max_norm", ORANGE, "none"),
        ("Independent Sigmoid (ρ=0.0)", 0.0, "indep_max_norm", MUTED, "5,4"),
        ("Null-Slot Simplex (ρ=0.25)", 0.25, "simplex_max_norm", BLUE, "none"),
        ("Null-Slot Simplex (ρ=0.0)", 0.0, "simplex_max_norm", SAGE, "5,4"),
    ]
    for label, rho, key, col, dash in series_a:
        vals = [next(r[key] for r in coll_rows if r["M"] == m and r["rho"] == rho) for m in Ms]
        pts = " ".join(f"{px1(i):.1f},{py1(v):.1f}" for i, v in enumerate(vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        for i, v in enumerate(vals):
            parts.append(f'<rect x="{px1(i)-3.5:.1f}" y="{py1(v)-3.5:.1f}" width="7" height="7" fill="{col}" rx="0"/>')

    for i, m in enumerate(Ms):
        parts.append(f'<text x="{px1(i):.1f}" y="{ay1+ah1+20}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{DARK}">M={m}</text>')

    # Legend Panel A
    for idx, (label, _, _, col, dash) in enumerate(series_a):
        ly = ay1 + 18 + idx * 18
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{ax1+14}" y1="{ly}" x2="{ax1+36}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        parts.append(f'<text x="{ax1+44}" y="{ly+4}" font-family="{FONT}" font-size="10.5" fill="{DARK}">{label}</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Number of Concurrent Modules M</text>')
    parts.append(f'<text x="26" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 26 {ay1+ah1/2:.1f})">Sample-Max OOD Norm ‖Σ gₘ vₘ‖₂</text>')

    # --- Panel B: IBP L_inf vs L_2 vs MC Random across eps ---
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = ay2 + ah2 - yv * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{yv:.1f}</text>')

    n_e = len(ibp_rows)
    def px2(i: int) -> float:
        return ax2 + 40 + i * ((aw2 - 80) / (n_e - 1))
    def py2(v: float) -> float:
        return ay2 + ah2 - v * ah2

    series_b = [
        ('ℓ<tspan baseline-shift="sub" font-size="8">∞</tspan> Box IBP (B<tspan baseline-shift="sub" font-size="8">∞</tspan>(ε), exact adv. witness)', "ibp_linf_bound", ORANGE, "none"),
        ('ℓ<tspan baseline-shift="sub" font-size="8">∞</tspan> Box Random MC Max (10⁴ samples)', "mc_random_linf_max", MUTED, "5,4"),
        ('ℓ₂ Ball Lipschitz (B<tspan baseline-shift="sub" font-size="8">2</tspan>(ε), ‖w‖₂ = 1)', "l2_lipschitz_bound", BLUE, "none"),
    ]
    for label, key, col, dash in series_b:
        vals = [r[key] for r in ibp_rows]
        pts = " ".join(f"{px2(i):.1f},{py2(v):.1f}" for i, v in enumerate(vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        for i, v in enumerate(vals):
            parts.append(f'<rect x="{px2(i)-3.5:.1f}" y="{py2(v)-3.5:.1f}" width="7" height="7" fill="{col}" rx="0"/>')

    for i, r in enumerate(ibp_rows):
        parts.append(f'<text x="{px2(i):.1f}" y="{ay2+ah2+20}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{DARK}">{r["eps"]:g}</text>')

    for idx, (label, _, col, dash) in enumerate(series_b):
        ly = ay2 + 18 + idx * 18
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{ax2+14}" y1="{ly}" x2="{ax2+36}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        parts.append(f'<text x="{ax2+44}" y="{ly+4}" font-family="{FONT}" font-size="10.5" fill="{DARK}">{label}</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+44}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Perturbation Radius ε (RMSNorm Activation Space, D=2048)</text>')
    parts.append(f'<text x="{ax2-50}" y="{ay2+ah2/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{MUTED}" transform="rotate(-90 {ax2-50} {ay2+ah2/2:.1f})">Certified Upper Bound ḡ<tspan baseline-shift="sub" font-size="8.5">c</tspan></text>')

    parts.append("</svg>")

    svg_path = FIG_DIR / "fig02_v02_multimodule_and_ibp.svg"
    png_path = FIG_DIR / "fig02_v02_multimodule_and_ibp.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def main() -> None:
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    make_fig01_woodbury_and_kl(res)
    make_fig02_multimodule_and_ibp(res)


if __name__ == "__main__":
    main()
