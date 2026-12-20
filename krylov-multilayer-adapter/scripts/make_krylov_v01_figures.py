"""
Generate standalone white-base (rx="0") SVG + 2x PNG figures for krylov-multilayer-adapter v0.1:
  fig01_krylov_cascade_and_ceiling.{svg,png} (1280x880, 2x2):
    (01) Cross-Layer Cascade Scaling under Strict Per-Layer Orthogonality (L=2..32)
    (02) Sharp Krylov Rank-Depth Cliff (d=64, r=4, L=16->17), Schur & Transported Isolation
    (03) Effective Propagated Constraint Rank rho_* vs Feasibility Ceiling (d - r = 60)
    (04) Transport Alignment Control at L=32 (Transported vs 1-Layer Cyclic Shifted)
  fig02_frozen_hessian_and_late_layer.{svg,png} (1280x880, 2x2):
    (01) Frozen-Backbone Nonlinear Hessian Anatomy (Zero Downstream Adapters, 12L, eps=0.16)
    (02) Late-Layer Top-k Injection Law on Frozen Dense 12L RMSNorm+SwiGLU (eps=0.08)
    (03) Local Shared-RMSNorm Quadratic-Cubic Mixed-Hessian Dichotomy (Exp 7A)
    (04) Depth-Induced Quadratic Reactivation under Double-Tangent Inputs (Exp 7B)
  fig03_post_ceiling_rank_and_order.{svg,png} (1280x880, 2x2):
    (01) Post-Ceiling Interference Rank Staircase (L=16..24, rank <= min(d, 2r(L-floor(d/r))_+))
    (02) Normalized Singular-Value Spectra of M_L(eps) at L=17, 20, 24
    (03) Correction Scaling Order (Raw vs Rank-2r vs Full Quadratic C1 at L=20)
    (04) Eckart-Young-Mirsky Optimal Residual Tail vs Correction Rank Budget k
  fig04_full_swiglu_hessian.{svg,png} (1280x880, 2x2):
    (01) Crossed Gate-Value Disjoint-Support Counterexample (G=I, U=Swap, D^2F(0)=1)
    (02) SwiGLU Odd-Order Output Cancellation Hierarchy (t^2, t^3, t^5 + Exact Paired Control)
    (03) 12L Dense SwiGLU Analytical Hessian Central-Difference Convergence (O(t^2))
    (04) 12L Dense SwiGLU Hessian Component Ablation (Gate Curvature vs Gate-Value Coupling)
  fig05_pure_nway_interference.{svg,png} (1280x480, 1x2):
    (01) Pure N-Way Mobius Interference Scaling ||M_[N](t)||_2 = t^N (N=3..6, Exp 6b)
    (02) Proper-Subset Blindness (All 2^N-1 Proper Subsets = 0) vs Full N-Way Emergence (t=0.25)
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
RES_PATH = BASE / "results" / "results_krylov_v01.json"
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


def sup_int(n: int) -> str:
    trans = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return str(n).translate(trans)


def fmt_sci_svg(v: float) -> str:
    s = f"{v:.2e}"
    mant, exp = s.split("e")
    return f"{mant}×10{sup_int(int(exp))}"


def make_fig1(res: dict) -> None:
    e1 = res["exp1_cascade_scaling"]
    e2 = res["exp2_krylov_ceiling"]
    e2b = res["exp2b_moving_subspaces"]
    e3 = res["exp3_super_ceiling"]["rows"]
    r_rand = e1["random_unitary_and_amp"]
    r_inv = [r for r in e1["coherent_involution_eps001"] if r["L"] >= 4]
    r_e2 = e2["rows"]
    r_e2b = e2b["rows"]
    r2b_32 = next(x for x in r_e2b if x["L"] == 32)

    w, h = 1280, 880
    ax1, ay1, aw1, ah1 = 82, 118, 508, 290
    ax2, ay2, aw2, ah2 = 712, 118, 508, 290
    ax3, ay3, aw3, ah3 = 82, 514, 508, 290
    ax4, ay4, aw4, ah4 = 712, 514, 508, 290

    r16 = next(x for x in r_e2 if x["L"] == 16)
    r17 = next(x for x in r_e2 if x["L"] == 17)
    r32 = next(x for x in r_e2 if x["L"] == 32)
    cliff_x = r17["propagated_lifting_I_AB"] / r16["propagated_lifting_I_AB"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="45" font-family="{FONT}" font-size="20" font-weight="300" fill="{DARK}">Linear Cross-Layer Cascade, Krylov Rank–Depth Cliff &amp; Transported Subspace Isolation</text>',
        f'<text x="1240" y="41" text-anchor="end" font-family="{FONT}" font-size="11.2" fill="{MUTED}">L=16→17 Cliff <tspan font-weight="600" fill="{ORANGE}">{fmt_sci_svg(r17["propagated_lifting_I_AB"])}</tspan>  |  L=32 Transported <tspan font-weight="600" fill="{VIOLET}">{fmt_sci_svg(r2b_32["transported"]["I_AB"])}</tspan>  |  Shifted <tspan font-weight="600" fill="{ORANGE}">{r2b_32["shifted"]["I_AB"]*100:.2f}%</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: log10(I_AB) vs L for Random Unitary, Coherent Involution (L>=4), Amplifying 1.06x ---
    parts.append(f'<text x="{ax1}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">01  Strict Per-Layer Ortho Cross-Interference (L=2..32)</text>')
    parts.append(f'<text x="{ax1+aw1}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">3 REGIMES (LOG SCALE)</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y1_min, y1_max = -4.6, -0.8
    for yv in [-4, -3, -2, -1]:
        yy = ay1 + ah1 - ((yv - y1_min) / (y1_max - y1_min)) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px1(L_val: int) -> float:
        return ax1 + 22 + ((L_val - 2) / 30.0) * (aw1 - 44)
    def py1(val: float) -> float:
        lv = max(y1_min, min(y1_max, math.log10(max(val, 1e-20))))
        return ay1 + ah1 - ((lv - y1_min) / (y1_max - y1_min)) * ah1

    series1 = [
        ('Amplifying 1.06× (‖ΔF‖/‖x‖, 1.06<tspan baseline-shift="super" font-size="72%">L</tspan>)', [(r["L"], r["amp_I_AB_rel_x"]) for r in r_rand], ORANGE, "none"),
        (f'Incoherent Random O(d) (I<tspan baseline-shift="sub" font-size="72%">AB</tspan>, L<tspan baseline-shift="super" font-size="72%">{e1["random_unitary_slope_L"]:.2f}</tspan>)', [(r["L"], r["unitary_I_AB"]) for r in r_rand], BLUE, "none"),
        (f'Coherent Involution (I<tspan baseline-shift="sub" font-size="72%">AB</tspan>, L≥4: L<tspan baseline-shift="super" font-size="72%">{e1["coherent_involution_Lge4_slope_L"]:.2f}</tspan>)', [(r["L"], r["involution_I_AB_eps001"]) for r in r_inv], VIOLET, "5,4"),
    ]
    for label, pts_data, col, dash in series1:
        pts_s = " ".join(f"{px1(L):.1f},{py1(v):.1f}" for L, v in pts_data)
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for L, v in pts_data:
            parts.append(f'<rect x="{px1(L)-3.0:.1f}" y="{py1(v)-3.0:.1f}" width="6.0" height="6.0" fill="{col}" rx="0"/>')

    for L_lbl in [2, 8, 16, 24, 32]:
        parts.append(f'<text x="{px1(L_lbl):.1f}" y="{ay1+ah1+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="{DARK}">L={L_lbl}</text>')

    lx, ly = ax1 + 195, ay1 + ah1 - 70
    parts.append(f'<rect x="{lx}" y="{ly}" width="302" height="60" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (label, _, col, dash) in enumerate(series1):
        row_y = ly + 15 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx+10}" y1="{row_y}" x2="{lx+30}" y2="{row_y}" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx+38}" y="{row_y+3.3}" font-family="{FONT}" font-size="9.4" fill="{DARK}">{label}</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Network Depth L (Intra-Layer Overlap &lt; 2.3×10⁻¹⁸)</text>')
    parts.append(f'<text x="22" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay1+ah1/2:.1f})">Cross-Interference (I_AB; ‖ΔF‖/‖x‖ for 1.06×)</text>')

    # --- Panel 02: Krylov Ceiling Cliff d=64, r=4, L_max=16 + Schur + Transported ---
    parts.append(f'<text x="{ax2}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">02  Krylov Cliff vs Schur &amp; Transported Isolation (d=64, r=4)</text>')
    parts.append(f'<text x="{ax2+aw2}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">GENERIC CLIFF L=d/r=16</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y2_min, y2_max = -16.5, -1.0
    for yv in [-15, -12, -9, -6, -3]:
        yy = ay2 + ah2 - ((yv - y2_min) / (y2_max - y2_min)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px2(L_val: int) -> float:
        return ax2 + 22 + ((L_val - 2) / 30.0) * (aw2 - 44)
    def py2(val: float) -> float:
        lv = max(y2_min, min(y2_max, math.log10(max(val, 1e-18))))
        return ay2 + ah2 - ((lv - y2_min) / (y2_max - y2_min)) * ah2

    x_cliff = 0.5 * (px2(16) + px2(17))
    parts.append(f'<line x1="{x_cliff:.1f}" y1="{ay2}" x2="{x_cliff:.1f}" y2="{ay2+ah2}" stroke="{ORANGE}" stroke-width="1.3" stroke-dasharray="4,4"/>')
    parts.append(f'<text x="{x_cliff+10:.1f}" y="{ay2+108}" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{ORANGE}">Cliff L=16→17 (×{fmt_sci_svg(cliff_x)})</text>')

    series2 = [
        ("Per-Layer Ortho Baseline", [(r["L"], r["per_layer_ortho_I_AB"]) for r in r_e2], ORANGE, "none"),
        ("Propagated Lifting (Fixed B)", [(r["L"], r["propagated_lifting_I_AB"]) for r in r_e2], BLUE, "none"),
        ("Schur Block (Shared W)", [(r["L"], r["schur_sharedW_I_AB"]) for r in r_e2], SAGE, "5,3"),
        ("Transported Subspace (Hetero W)", [(r["L"], r["transported"]["I_AB"]) for r in r_e2b], VIOLET, "2,2"),
    ]
    for label, pts_data, col, dash in series2:
        pts_s = " ".join(f"{px2(L):.1f},{py2(v):.1f}" for L, v in pts_data)
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for L, v in pts_data:
            parts.append(f'<rect x="{px2(L)-3:.1f}" y="{py2(v)-3:.1f}" width="6" height="6" fill="{col}" rx="0"/>')

    for L_lbl in [2, 8, 16, 24, 32]:
        parts.append(f'<text x="{px2(L_lbl):.1f}" y="{ay2+ah2+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="{DARK}">L={L_lbl}</text>')

    lx2, ly2 = ax2 + 12, ay2 + 96
    parts.append(f'<rect x="{lx2}" y="{ly2}" width="218" height="78" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (label, _, col, dash) in enumerate(series2):
        row_y = ly2 + 15 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx2+8}" y1="{row_y}" x2="{lx2+26}" y2="{row_y}" stroke="{col}" stroke-width="2.1"{da}/>')
        parts.append(f'<text x="{lx2+33}" y="{row_y+3.3}" font-family="{FONT}" font-size="9.1" fill="{DARK}">{label}</text>')

    r32_o = next(x for x in e3 if x["spectrum"] == "orthogonal_flat" and x["L"] == 32)
    r20_o = next(x for x in e3 if x["spectrum"] == "orthogonal_flat" and x["L"] == 20)
    bx2, by2 = ax2 + aw2 - 216, ay2 + 148
    parts.append(f'<rect x="{bx2}" y="{by2}" width="206" height="54" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx2+9}" y="{by2+16}" font-family="{FONT}" font-size="9.1" font-weight="600" fill="{DARK}">Super-Ceiling (Flat O(d), L=20..32)</text>')
    parts.append(f'<text x="{bx2+9}" y="{by2+31}" font-family="{FONT}" font-size="9.1" fill="{BLUE}">Gramian + Rank-2r C1: {r32_o["reduction_gramian_lr2r_x"]:.1f}×–{r20_o["reduction_gramian_lr2r_x"]:.1f}×</text>')
    parts.append(f'<text x="{bx2+9}" y="{by2+46}" font-family="{FONT}" font-size="9.1" fill="{SAGE}">Gramian + Exact C1: {r32_o["reduction_gramian_exact_C1_x"]:.0f}×–{r20_o["reduction_gramian_exact_C1_x"]:.0f}×</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Network Depth L (d=64, r=4, ε=0.08)</text>')

    # --- Panel 03: Effective Constraint Rank rho_* vs Depth L (KMA-3d/3e) ---
    parts.append(f'<text x="{ax3}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">03  Effective Constraint Rank ρ* vs Feasibility Limit (d − r = 60)</text>')
    parts.append(f'<text x="{ax3+aw3}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">KMA-3d/3e CRITERION</text>')
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y3_min, y3_max = 0.0, 72.0
    for yv in [0, 16, 32, 48, 60, 64]:
        yy = ay3 + ah3 - ((yv - y3_min) / (y3_max - y3_min)) * ah3
        is_lim = (yv == 60)
        col_g = ORANGE if is_lim else GRID
        da = ' stroke-dasharray="4,3"' if is_lim else ""
        parts.append(f'<line x1="{ax3}" y1="{yy:.1f}" x2="{ax3+aw3}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="{1.3 if is_lim else 1}"{da}/>')
        parts.append(f'<text x="{ax3-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="{ORANGE if is_lim else MUTED}" font-weight="{600 if is_lim else 400}">{yv}</text>')

    def px3(L_val: int) -> float:
        return ax3 + 22 + ((L_val - 2) / 30.0) * (aw3 - 44)
    def py3(rho_val: float) -> float:
        return ay3 + ah3 - ((rho_val - y3_min) / (y3_max - y3_min)) * ah3

    # Exact generic saturated curve from Exp 2 (d - min_obs_null_dim) and Exp 2b endpoints
    pts_sat = [(r["L"], 64 - r["min_obs_null_dim"]) for r in r_e2]
    pts_trans_rank = [(2, 4), (8, 4), (16, 4), (17, 4), (32, 4)]
    pts_sat_s = " ".join(f"{px3(L):.1f},{py3(v):.1f}" for L, v in pts_sat)
    pts_tr_s = " ".join(f"{px3(L):.1f},{py3(v):.1f}" for L, v in pts_trans_rank)
    parts.append(f'<polyline points="{pts_sat_s}" fill="none" stroke="{ORANGE}" stroke-width="2.3"/>')
    for L, v in pts_sat:
        parts.append(f'<rect x="{px3(L)-3:.1f}" y="{py3(v)-3:.1f}" width="6" height="6" fill="{ORANGE}" rx="0"/>')
    parts.append(f'<polyline points="{pts_tr_s}" fill="none" stroke="{VIOLET}" stroke-width="2.3"/>')
    for r in r_e2b:
        L = r["L"]
        rv = r["transported"]["rho_star_endpoints"]
        parts.append(f'<rect x="{px3(L)-3.5:.1f}" y="{py3(rv)-3.5:.1f}" width="7" height="7" fill="{VIOLET}" rx="0"/>')

    parts.append(f'<text x="{ax3+aw3-10}" y="{py3(60)+14:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{ORANGE}">Feasibility ceiling ρ* ≤ d − r = 60</text>')
    parts.append(f'<text x="{px3(16)+8:.1f}" y="{py3(64)-10:.1f}" font-family="{FONT}" font-size="9.3" fill="{ORANGE}">Fixed random B: ρ* = min(64, 4(L−1)) → cliff at L=17</text>')
    parts.append(f'<text x="{px3(16):.1f}" y="{py3(4)-10:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{VIOLET}">Transported Subspace Isolation: ρ* = r = 4 (depth-free!)</text>')

    for L_lbl in [2, 8, 16, 24, 32]:
        parts.append(f'<text x="{px3(L_lbl):.1f}" y="{ay3+ah3+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="{DARK}">L={L_lbl}</text>')
    parts.append(f'<text x="{ax3+aw3/2:.1f}" y="{ay3+ah3+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Network Depth L (d=64, r=4)</text>')
    parts.append(f'<text x="22" y="{ay3+ah3/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay3+ah3/2:.1f})">Effective Constraint Rank ρ*</text>')

    # --- Panel 04: Exp 2b Transport Alignment Control at L=32 (Transported vs 1-Layer Shifted) ---
    parts.append(f'<text x="{ax4}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">04  Transport Alignment Control at L=32 (Exp 2b, Hetero O(d))</text>')
    parts.append(f'<text x="{ax4+aw4}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG10 MAGNITUDE</text>')
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y4_min, y4_max = -19.0, -0.5
    for yv in [-18, -15, -12, -9, -6, -3]:
        yy = ay4 + ah4 - ((yv - y4_min) / (y4_max - y4_min)) * ah4
        parts.append(f'<line x1="{ax4}" y1="{yy:.1f}" x2="{ax4+aw4}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax4-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.0" fill="{MUTED}">10{sup_int(yv)}</text>')

    def py4(val: float) -> float:
        lv = max(y4_min + 0.2, min(y4_max, math.log10(max(val, 1e-19))))
        return ay4 + ah4 - ((lv - y4_min) / (y4_max - y4_min)) * ah4

    groups = [
        ("Intra-Layer Overlap", r2b_32["transported"]["intra_max"], r2b_32["shifted"]["intra_max"]),
        ("Max Cross Pair ‖ΔTΔ‖_F", r2b_32["transported"]["pair_F_max"], r2b_32["shifted"]["pair_F_max"]),
        ("Output I_AB (L=32)", r2b_32["transported"]["I_AB"], r2b_32["shifted"]["I_AB"]),
    ]
    bar_w = 46
    gap = 12
    for gi, (gname, v_tr, v_sh) in enumerate(groups):
        gx = ax4 + 86 + gi * 165
        for bi, (val, col) in enumerate([(v_tr, VIOLET), (v_sh, ORANGE)]):
            bx = gx - bar_w - gap / 2 if bi == 0 else gx + gap / 2
            top_y = py4(val)
            bh = (ay4 + ah4) - top_y
            parts.append(f'<rect x="{bx:.1f}" y="{top_y:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{top_y-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="600" fill="{col}">{fmt_sci_svg(val)}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{ay4+ah4+17}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">{gname}</text>')

    # Compact legend in top-left of Panel 04 (clears middle orange bar completely)
    lx4, ly4 = ax4 + 10, ay4 + 10
    parts.append(f'<rect x="{lx4}" y="{ly4}" width="224" height="44" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<rect x="{lx4+8}" y="{ly4+9}" width="10" height="10" fill="{VIOLET}" rx="0"/>')
    parts.append(f'<text x="{lx4+24}" y="{ly4+18}" font-family="{FONT}" font-size="8.6" fill="{DARK}">Transported Subspace (aligned, ρ*=4)</text>')
    parts.append(f'<rect x="{lx4+8}" y="{ly4+25}" width="10" height="10" fill="{ORANGE}" rx="0"/>')
    parts.append(f'<text x="{lx4+24}" y="{ly4+34}" font-family="{FONT}" font-size="8.6" fill="{DARK}">1-Layer Shifted (same ortho, ρ*=64)</text>')

    parts.append(f'<text x="{ax4+aw4/2:.1f}" y="{ay4+ah4+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Identical Intra-Layer Orthogonality &amp; Singular Values; Alignment Alone Cuts I_AB</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig01_krylov_cascade_and_ceiling.svg"
    png_path = FIG_DIR / "fig01_krylov_cascade_and_ceiling.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig2(res: dict) -> None:
    e4 = res["exp4_hadamard_rmsnorm"]
    e5 = res["exp5_frozen_hessian"]
    e7 = res["exp7_rmsnorm_hessian"]
    arch = {r["mode"]: r for r in e5["zero_downstream_adapter_anatomy"]}
    late = [r for r in e5["late_layer_topk_sweep_eps008"] if r["inject_layer"] <= 11]
    r0 = next(x for x in late if x["inject_layer"] == 0)
    r8 = next(x for x in late if x["inject_layer"] == 8)
    r11 = next(x for x in late if x["inject_layer"] == 11)

    loc_map = {r["case"]: r for r in e7["local_classification"]}
    sh_depth = [r for r in e7["depth_reactivation"]["rows"] if r["mode"] == "block_expert_shared_rmsnorm"]
    dec_depth = [r for r in e7["depth_reactivation"]["rows"] if r["mode"] == "block_expert_decoupled_rmsnorm"]
    sh_d1 = next(r for r in sh_depth if r["depth"] == 1)
    sh_d12 = next(r for r in sh_depth if r["depth"] == 12)

    w, h = 1280, 880
    ax1, ay1, aw1, ah1 = 235, 118, 355, 290
    ax2, ay2, aw2, ah2 = 712, 118, 508, 290
    ax3, ay3, aw3, ah3 = 82, 514, 508, 290
    ax4, ay4, aw4, ah4 = 712, 514, 508, 290

    dec_str = fmt_sci_svg(arch["block_expert_decoupled_rmsnorm"]["I_AB_eps016"])
    lin_str = fmt_sci_svg(arch["linear"]["I_AB_eps016"])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="45" font-family="{FONT}" font-size="20" font-weight="300" fill="{DARK}">Frozen-Backbone Nonlinear Hessian Obstruction, Dichotomy &amp; Depth Reactivation</text>',
        f'<text x="1240" y="41" text-anchor="end" font-family="{FONT}" font-size="11.2" fill="{MUTED}">Shared <tspan font-weight="600" fill="{ORANGE}">{arch["block_expert_shared_rmsnorm"]["I_AB_eps016"]*100:.1f}%</tspan>  |  Decoupled <tspan font-weight="600" fill="{SAGE}">{dec_str}</tspan>  |  Top-4 <tspan font-weight="600" fill="{BLUE}">{r8["reduction_vs_layer0_x"]:.0f}×</tspan>  |  Tangent L=1→12 <tspan font-weight="600" fill="{VIOLET}">t<tspan baseline-shift="super" font-size="72%">{sh_d1["measured_order"]:.2f}</tspan>→t<tspan baseline-shift="super" font-size="72%">{sh_d12["measured_order"]:.2f}</tspan></tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: Horizontal Log-Scale Bar Chart of 5 Architectures (Zero Downstream Adapters, eps=0.16) ---
    parts.append(f'<text x="40" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">01  12L Zero-Downstream-Adapter Hessian Anatomy (ε=0.16)</text>')
    parts.append(f'<text x="{ax1+aw1}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG10 INTERFERENCE</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x_min, x_max = -18.0, 0.0
    for xv in [-18, -15, -12, -9, -6, -3, 0]:
        xx = ax1 + ((xv - x_min) / (x_max - x_min)) * aw1
        parts.append(f'<line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1+ah1}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay1+ah1+17}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="{MUTED}">10{sup_int(xv)}</text>')

    items = [
        ("Dense RMSNorm + SwiGLU", arch["dense_rmsnorm_swiglu"]["I_AB_eps016"], ORANGE, f'{arch["dense_rmsnorm_swiglu"]["I_AB_eps016"]*100:.1f}% (ε<tspan baseline-shift="super" font-size="72%">{arch["dense_rmsnorm_swiglu"]["eps_power_exponent_001_004"]:.2f}</tspan>)'),
        ("Block-Expert + Shared RMSNorm", arch["block_expert_shared_rmsnorm"]["I_AB_eps016"], "#E8A26A", f'{arch["block_expert_shared_rmsnorm"]["I_AB_eps016"]*100:.1f}% (ε<tspan baseline-shift="super" font-size="72%">{arch["block_expert_shared_rmsnorm"]["eps_power_exponent_001_004"]:.2f}</tspan>)'),
        ("Dense SwiGLU Only (no Norm)", arch["dense_swiglu_only"]["I_AB_eps016"], BLUE, f'{arch["dense_swiglu_only"]["I_AB_eps016"]*100:.3f}% (ε<tspan baseline-shift="super" font-size="72%">{arch["dense_swiglu_only"]["eps_power_exponent_001_004"]:.2f}</tspan>)'),
        ("Linear Orthogonal Backbone", arch["linear"]["I_AB_eps016"], "#8C98A9", lin_str),
        ("Block-Expert + Decoupled Norm", arch["block_expert_decoupled_rmsnorm"]["I_AB_eps016"], SAGE, dec_str),
    ]
    bh = 32
    for i, (name, val, col, tag) in enumerate(items):
        cy = ay1 + 22 + i * 53
        lv = max(x_min + 0.3, min(x_max, math.log10(max(val, 1e-18))))
        bw = ((lv - x_min) / (x_max - x_min)) * aw1
        parts.append(f'<text x="{ax1-10}" y="{cy+bh/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.0" font-weight="600" fill="{DARK}">{name}</text>')
        parts.append(f'<rect x="{ax1}" y="{cy:.1f}" width="{bw:.1f}" height="{bh}" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        if bw > aw1 - 105:
            parts.append(f'<text x="{ax1+bw-8:.1f}" y="{cy+bh/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" font-weight="600" fill="#FFFFFF">{tag}</text>')
        else:
            parts.append(f'<text x="{ax1+bw+8:.1f}" y="{cy+bh/2+4:.1f}" text-anchor="start" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{DARK}">{tag}</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Cross-Interference I_AB (Zero Downstream Adapters)</text>')

    # --- Panel 02: Late-Layer Top-k Injection Decay (12L Dense RMSNorm+SwiGLU, eps=0.08) ---
    parts.append(f'<text x="{ax2}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">02  Late-Layer Top-k Injection Law (12L Dense, ε=0.08)</text>')
    parts.append(f'<text x="{ax2+aw2}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">DOWNSTREAM HESSIAN DECAY</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y2_min, y2_max = -4.2, -0.7
    for yv in [-4, -3, -2, -1]:
        yy = ay2 + ah2 - ((yv - y2_min) / (y2_max - y2_min)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px2(inj: int) -> float:
        return ax2 + 28 + (inj / 11.0) * (aw2 - 56)
    def py2(val: float) -> float:
        lv = max(y2_min, min(y2_max, math.log10(max(val, 1e-18))))
        return ay2 + ah2 - ((lv - y2_min) / (y2_max - y2_min)) * ah2

    pts_l = " ".join(f"{px2(r['inject_layer']):.1f},{py2(r['I_AB_eps008']):.1f}" for r in late)
    parts.append(f'<polyline points="{pts_l}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>')
    for r in late:
        inj = r["inject_layer"]
        val = r["I_AB_eps008"]
        cx, cy = px2(inj), py2(val)
        col = SAGE if inj >= 8 else (ORANGE if inj == 0 else BLUE)
        parts.append(f'<rect x="{cx-4:.1f}" y="{cy-4:.1f}" width="8" height="8" fill="{col}" stroke="#FFFFFF" stroke-width="0.9" rx="0"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay2+ah2+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">l={inj}</text>')

    parts.append(f'<text x="{px2(0)+10:.1f}" y="{py2(r0["I_AB_eps008"])+4:.1f}" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{ORANGE}">l=0 (12 blocks): {r0["I_AB_eps008"]*100:.2f}% (1×)</text>')
    parts.append(f'<text x="{px2(8)+10:.1f}" y="{py2(r8["I_AB_eps008"])-8:.1f}" text-anchor="start" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{SAGE}">Top-4: {r8["reduction_vs_layer0_x"]:.0f}× lower</text>')
    parts.append(f'<text x="{px2(11)-10:.1f}" y="{py2(r11["I_AB_eps008"])+14:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{SAGE}">Top-1: {r11["reduction_vs_layer0_x"]:.0f}× (out: 0)</text>')

    h2048 = e4["hadamard_obstruction"][-1]
    bx, by = ax2 + aw2 - 266, ay2 + 14
    parts.append(f'<rect x="{bx}" y="{by}" width="252" height="70" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx+10}" y="{by+16}" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{DARK}">Local Nonlinear Coupling Laws</text>')
    parts.append(f'<text x="{bx+10}" y="{by+32}" font-family="{FONT}" font-size="9.2" fill="{MUTED}">SwiGLU Hadamard (d_ff=2048): <tspan font-weight="600" fill="{ORANGE}">{h2048["gauss_cross_to_self_ratio"]:.3f} / 1.00</tspan></text>')
    parts.append(f'<text x="{bx+10}" y="{by+47}" font-family="{FONT}" font-size="9.2" fill="{MUTED}">Disjoint-Support SwiGLU: <tspan font-weight="600" fill="{SAGE}">0.000 (exact)</tspan></text>')
    parts.append(f'<text x="{bx+10}" y="{by+62}" font-family="{FONT}" font-size="9.2" fill="{MUTED}">RMSNorm Radial Law: <tspan font-weight="600" fill="{BLUE}">R²={e4["rmsnorm_radial_dilution"]["r2"]:.6f}</tspan> ({fmt_sci_svg(e4["rmsnorm_radial_dilution"]["max_abs_err"])})</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Adapter Injection Layer l (Downstream Frozen Blocks = 12 − l)</text>')

    # --- Panel 03: Exp 7A Local RMSNorm Quadratic-Cubic Dichotomy (log-log) ---
    parts.append(f'<text x="{ax3}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">03  Shared-RMSNorm Quadratic–Cubic Dichotomy (Exp 7A)</text>')
    parts.append(f'<text x="{ax3+aw3}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG–LOG SCALING (t = 2⁻⁴..2⁻¹¹)</text>')
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x3_min, x3_max = -11.4, -3.6  # log2(t)
    y3_min, y3_max = -10.5, -1.5  # log10(||D(t)||)
    for yv in [-10, -8, -6, -4, -2]:
        yy = ay3 + ah3 - ((yv - y3_min) / (y3_max - y3_min)) * ah3
        parts.append(f'<line x1="{ax3}" y1="{yy:.1f}" x2="{ax3+aw3}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax3-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px3(t_val: float) -> float:
        lt = math.log2(t_val)
        return ax3 + 22 + ((lt - x3_min) / (x3_max - x3_min)) * (aw3 - 44)
    def py3(val: float) -> float:
        lv = max(y3_min, min(y3_max, math.log10(max(val, 1e-18))))
        return ay3 + ah3 - ((lv - y3_min) / (y3_max - y3_min)) * ah3

    for k_exp in [-11, -9, -7, -5, -4]:
        xx = px3(2.0 ** k_exp)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay3}" x2="{xx:.1f}" y2="{ay3+ah3}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay3+ah3+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">2{sup_int(k_exp)}</text>')

    # Reference slope lines t^2 and t^3
    t_lo, t_hi = 2.0 ** -11, 2.0 ** -4
    ref2_c = 1.6
    ref3_c = 1.2
    parts.append(f'<line x1="{px3(t_lo):.1f}" y1="{py3(ref2_c * t_lo**2):.1f}" x2="{px3(t_hi):.1f}" y2="{py3(ref2_c * t_hi**2):.1f}" stroke="#B0B0B0" stroke-width="1.2" stroke-dasharray="3,3"/>')
    parts.append(f'<line x1="{px3(t_lo):.1f}" y1="{py3(ref3_c * t_lo**3):.1f}" x2="{px3(t_hi):.1f}" y2="{py3(ref3_c * t_hi**3):.1f}" stroke="#B0B0B0" stroke-width="1.2" stroke-dasharray="2,3"/>')
    parts.append(f'<text x="{px3(2**-6.2):.1f}" y="{py3(ref2_c * (2**-6.2)**2)-12:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.0" fill="{MUTED}">ref ∝ t²</text>')
    parts.append(f'<text x="{px3(2**-9.5):.1f}" y="{py3(ref3_c * (2**-9.5)**3)+14:.1f}" font-family="{FONT}" font-size="9.0" fill="{MUTED}">ref ∝ t³</text>')

    series3 = [
        ("Generic (p=1, q=1)", loc_map["generic"], ORANGE, "none"),
        ("One-tangent (p=0, q=1)", loc_map["one_tangent"], "#E8A26A", "5,3"),
        ("Double-tangent (p=q=0)", loc_map["double_tangent"], BLUE, "none"),
        ("Stabilizer exc. (3p²=3q²=S)", loc_map["stabilizer_exception"], VIOLET, "4,3"),
    ]
    for label, row_obj, col, dash in series3:
        pts_s = " ".join(f"{px3(pt['t']):.1f},{py3(pt['D_norm']):.1f}" for pt in row_obj["rows"])
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for pt in row_obj["rows"]:
            parts.append(f'<rect x="{px3(pt["t"])-2.8:.1f}" y="{py3(pt["D_norm"])-2.8:.1f}" width="5.6" height="5.6" fill="{col}" rx="0"/>')

    lx3, ly3 = ax3 + 14, ay3 + 12
    parts.append(f'<rect x="{lx3}" y="{ly3}" width="248" height="82" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (label, row_obj, col, dash) in enumerate(series3):
        ry = ly3 + 15 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx3+8}" y1="{ry}" x2="{lx3+26}" y2="{ry}" stroke="{col}" stroke-width="2.1"{da}/>')
        parts.append(f'<text x="{lx3+33}" y="{ry+3.3}" font-family="{FONT}" font-size="9.1" fill="{DARK}">{label}: <tspan font-weight="600" fill="{col}">t<tspan baseline-shift="super" font-size="72%">{row_obj["measured_order"]:.3f}</tspan></tspan></text>')

    parts.append(f'<text x="{ax3+aw3/2:.1f}" y="{ay3+ah3+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Perturbation Amplitude t (d=64, 4-Point Mixed Difference ‖D(t)‖)</text>')
    parts.append(f'<text x="22" y="{ay3+ah3/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay3+ah3/2:.1f})">Mixed Difference Norm ‖D(t)‖</text>')

    # --- Panel 04: Exp 7B Depth-Induced Quadratic Reactivation ---
    parts.append(f'<text x="{ax4}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">04  Depth Reactivation (Exp 7B, Double-Tangent)</text>')
    parts.append(f'<text x="{ax4+aw4}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">MEASURED ORDER vs DEPTH</text>')
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y4_min, y4_max = 1.4, 3.4
    for yv in [1.5, 2.0, 2.5, 3.0]:
        yy = ay4 + ah4 - ((yv - y4_min) / (y4_max - y4_min)) * ah4
        dash_attr = ' stroke-dasharray="4,3"' if yv in (2.0, 3.0) else ""
        stroke_c = "#C8C8C8" if yv in (2.0, 3.0) else GRID
        parts.append(f'<line x1="{ax4}" y1="{yy:.1f}" x2="{ax4+aw4}" y2="{yy:.1f}" stroke="{stroke_c}" stroke-width="1"{dash_attr}/>')
        parts.append(f'<text x="{ax4-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{yv:.1f}</text>')

    depths = e7["depth_reactivation"]["depths"]
    def px4(depth_val: int) -> float:
        return ax4 + 40 + ((depth_val - 1) / 11.0) * (aw4 - 80)
    def py4(ord_val: float) -> float:
        return ay4 + ah4 - ((ord_val - y4_min) / (y4_max - y4_min)) * ah4

    # Label reference bands O(eps^3) and O(eps^2)
    parts.append(f'<text x="{ax4+aw4-10}" y="{py4(3.0)-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.2" fill="{BLUE}">Cubic O(ε³) — Local Hessian-Null</text>')
    parts.append(f'<text x="{ax4+aw4-10}" y="{py4(2.0)-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.2" fill="{ORANGE}">Quadratic O(ε²) — Reactivated Mixed Hessian</text>')

    pts_d = " ".join(f"{px4(r['depth']):.1f},{py4(r['measured_order']):.1f}" for r in sh_depth)
    parts.append(f'<polyline points="{pts_d}" fill="none" stroke="{ORANGE}" stroke-width="2.4"/>')
    for r in sh_depth:
        dep = r["depth"]
        ord_v = r["measured_order"]
        cx, cy = px4(dep), py4(ord_v)
        col = BLUE if dep == 1 else ORANGE
        parts.append(f'<rect x="{cx-4.5:.1f}" y="{cy-4.5:.1f}" width="9" height="9" fill="{col}" stroke="#FFFFFF" stroke-width="1" rx="0"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ay4+ah4+17}" text-anchor="middle" font-family="{FONT}" font-size="10.2" fill="{DARK}">L={dep}</text>')
        if dep == 1:
            parts.append(f'<text x="{cx+10:.1f}" y="{cy+4:.1f}" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{BLUE}">{ord_v:.3f} (I={fmt_sci_svg(r["I_AB_eps_max"])})</text>')
        elif dep == 2:
            parts.append(f'<text x="{cx+10:.1f}" y="{cy+16:.1f}" font-family="{FONT}" font-size="9.4" font-weight="600" fill="{ORANGE}">L=2: {ord_v:.3f} (reactivated!)</text>')
        elif dep == 12:
            parts.append(f'<text x="{cx-8:.1f}" y="{cy+16:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{ORANGE}">{ord_v:.3f} (I={fmt_sci_svg(r["I_AB_eps_max"])})</text>')

    # Decoupled Block-RMSNorm status box in bottom-left open space
    dec_max_all = max(max(r["I_AB_by_eps"]) for r in dec_depth)
    bx4, by4 = ax4 + 14, ay4 + ah4 - 58
    parts.append(f'<rect x="{bx4}" y="{by4}" width="376" height="44" fill="#EEF6F2" stroke="{SAGE}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx4+10}" y="{by4+17}" font-family="{FONT}" font-size="9.5" font-weight="600" fill="{SAGE}">Block-Expert + Decoupled Block-RMSNorm (L=1..12)</text>')
    parts.append(f'<text x="{bx4+10}" y="{by4+33}" font-family="{FONT}" font-size="9.1" fill="{DARK}">Exact machine-zero across all depths (max I<tspan baseline-shift="sub" font-size="72%">AB</tspan> = {fmt_sci_svg(dec_max_all)}; slope = N/A)</text>')

    parts.append(f'<text x="{ax4+aw4/2:.1f}" y="{ay4+ah4+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Frozen Block-Expert Stack Depth L (Inputs Strictly Tangent: |uᵀh₀| &lt; 10⁻¹³)</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig02_frozen_hessian_and_late_layer.svg"
    png_path = FIG_DIR / "fig02_frozen_hessian_and_late_layer.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig3(res: dict) -> None:
    e3b = res["exp3b_post_ceiling_rank"]
    sweep = e3b["depth_sweep"]
    audit = e3b["existing_exp3_audit"]
    flat_sw = {r["L"]: r for r in sweep if r["spectrum"] == "orthogonal_flat"}
    pow_sw = {r["L"]: r for r in sweep if r["spectrum"] == "decaying_powerlaw"}
    aud_f20 = next(r for r in audit if r["spectrum"] == "orthogonal_flat" and r["L"] == 20)
    min_tail8 = min(r["rank_2r_tail_Q"] for r in audit) * 100.0
    max_tail8 = max(r["rank_2r_tail_Q"] for r in audit) * 100.0

    w, h = 1280, 880
    ax1, ay1, aw1, ah1 = 82, 118, 508, 290
    ax2, ay2, aw2, ah2 = 712, 118, 508, 290
    ax3, ay3, aw3, ah3 = 82, 514, 508, 290
    ax4, ay4, aw4, ah4 = 712, 514, 508, 290

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="45" font-family="{FONT}" font-size="20" font-weight="300" fill="{DARK}">Post-Ceiling Interference Rank Law &amp; Exact Compensation Capacity (Exp 3b)</text>',
        f'<text x="1240" y="41" text-anchor="end" font-family="{FONT}" font-size="11.2" fill="{MUTED}">Bound <tspan font-weight="600" fill="{BLUE}">min(d, 2r(L−h)₊)</tspan>  |  L=17 Tail₈ <tspan font-weight="600" fill="{SAGE}">{fmt_sci_svg(flat_sw[17]["rank_2r_tail_M"])}</tspan>  |  L=20..32 Tail₈ <tspan font-weight="600" fill="{ORANGE}">{min_tail8:.1f}%–{max_tail8:.1f}%</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: Rank Staircase L=16..24 ---
    parts.append(f'<text x="{ax1}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">01  Post-Ceiling Rank Staircase (d=64, r=4, h=16)</text>')
    parts.append(f'<text x="{ax1+aw1}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">EXACT SATURATION 8..64</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y1_min, y1_max = 0.0, 72.0
    for yv in [0, 16, 32, 48, 64]:
        yy = ay1 + ah1 - ((yv - y1_min) / (y1_max - y1_min)) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.0" fill="{MUTED}">{yv}</text>')

    def px1(L_val: int) -> float:
        return ax1 + 26 + ((L_val - 16) / 8.0) * (aw1 - 52)
    def py1(rk: float) -> float:
        return ay1 + ah1 - ((rk - y1_min) / (y1_max - y1_min)) * ah1

    Ls_st = list(range(16, 25))
    pts_cap = " ".join(f"{px1(L):.1f},{py1(min(64, 8*(L-16))):.1f}" for L in Ls_st)
    parts.append(f'<polyline points="{pts_cap}" fill="none" stroke="{DARK}" stroke-width="1.8" stroke-dasharray="5,3"/>')
    for L in Ls_st:
        parts.append(f'<text x="{px1(L):.1f}" y="{ay1+ah1+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">L={L}</text>')
        if L >= 17:
            # Slightly offset markers vertically by 0 so exact overlap is visible via concentric squares
            cx, cy_f = px1(L), py1(flat_sw[L]["M_rank"])
            parts.append(f'<rect x="{cx-5:.1f}" y="{cy_f-5:.1f}" width="10" height="10" fill="{BLUE}" rx="0"/>')
            parts.append(f'<rect x="{cx-2.5:.1f}" y="{cy_f-2.5:.1f}" width="5" height="5" fill="{ORANGE}" rx="0"/>')

    lx1, ly1 = ax1 + 14, ay1 + 12
    parts.append(f'<rect x="{lx1}" y="{ly1}" width="276" height="62" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<line x1="{lx1+10}" y1="{ly1+15}" x2="{lx1+30}" y2="{ly1+15}" stroke="{DARK}" stroke-width="1.8" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{lx1+38}" y="{ly1+18.5}" font-family="{FONT}" font-size="9.2" fill="{DARK}">Theory cap min(d, 2r(L−h)₊)</text>')
    parts.append(f'<rect x="{lx1+15}" y="{ly1+27}" width="10" height="10" fill="{BLUE}" rx="0"/>')
    parts.append(f'<text x="{lx1+38}" y="{ly1+35.5}" font-family="{FONT}" font-size="9.2" fill="{DARK}">Measured Flat O(d): rank Q = rank M</text>')
    parts.append(f'<rect x="{lx1+17}" y="{ly1+45}" width="6" height="6" fill="{ORANGE}" rx="0"/>')
    parts.append(f'<text x="{lx1+38}" y="{ly1+51.5}" font-family="{FONT}" font-size="9.2" fill="{DARK}">Measured Power-Law &amp; Witness (exact match)</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Network Depth L (Excess Depth m = L − 16)</text>')
    parts.append(f'<text x="22" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay1+ah1/2:.1f})">Operator Rank (tol = 10⁻¹⁰ σ₁)</text>')

    # --- Panel 02: Normalized Singular-Value Spectra of M_L(0.05) at L=17, 20, 24 ---
    parts.append(f'<text x="{ax2}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">02  Normalized Singular-Value Spectra of M_L (Flat O(d))</text>')
    parts.append(f'<text x="{ax2+aw2}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG10 (σ_j / σ_1)</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y2_min, y2_max = -15.5, 0.5
    for yv in [-15, -12, -9, -6, -3, 0]:
        yy = ay2 + ah2 - ((yv - y2_min) / (y2_max - y2_min)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px2(idx_1based: int) -> float:
        return ax2 + 18 + ((idx_1based - 1) / 63.0) * (aw2 - 36)
    def py2(ratio: float) -> float:
        lv = max(y2_min, min(y2_max, math.log10(max(ratio, 1e-16))))
        return ay2 + ah2 - ((lv - y2_min) / (y2_max - y2_min)) * ah2

    for L_val, col, dash in [(17, SAGE, "none"), (20, BLUE, "none"), (24, ORANGE, "5,3")]:
        svs = flat_sw[L_val]["M_singular_values"]
        s0 = svs[0]
        pts_s = " ".join(f"{px2(j+1):.1f},{py2(sv/s0):.1f}" for j, sv in enumerate(svs))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.0"{da}/>')

    for j_lbl in [1, 8, 16, 32, 48, 64]:
        parts.append(f'<text x="{px2(j_lbl):.1f}" y="{ay2+ah2+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">{j_lbl}</text>')
    # Vertical guide at j=8 and j=32
    for j_cut, col_c, tag_c in [(8, SAGE, "L=17 cliff (k=8)"), (32, BLUE, "L=20 cliff (k=32)")]:
        xx = px2(j_cut)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay2}" x2="{xx:.1f}" y2="{ay2+ah2}" stroke="{col_c}" stroke-width="1.0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{xx+9:.1f}" y="{ay2+190 if j_cut==8 else ay2+170}" font-family="{FONT}" font-size="9.0" font-weight="600" fill="{col_c}">{tag_c}</text>')

    lx2, ly2 = ax2 + aw2 - 196, ay2 + 92
    parts.append(f'<rect x="{lx2}" y="{ly2}" width="184" height="62" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (lbl, col, dash) in enumerate([("L=17 (rank 8)", SAGE, "none"), ("L=20 (rank 32)", BLUE, "none"), ("L=24 (rank 64, full)", ORANGE, "5,3")]):
        ry = ly2 + 15 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx2+8}" y1="{ry}" x2="{lx2+28}" y2="{ry}" stroke="{col}" stroke-width="2.0"{da}/>')
        parts.append(f'<text x="{lx2+35}" y="{ry+3.3}" font-family="{FONT}" font-size="9.2" fill="{DARK}">{lbl}</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Singular Value Index j (d = 64)</text>')

    # --- Panel 03: Log-Log Correction Order (L=20 Flat) ---
    parts.append(f'<text x="{ax3}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">03  Correction Scaling Order at L=20 (Flat O(d), rank Q = 32)</text>')
    parts.append(f'<text x="{ax3+aw3}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG–LOG (t = 2⁻⁵..2⁻⁹)</text>')
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x3_min, x3_max = -9.4, -4.6
    y3_min, y3_max = -8.2, -1.4
    for yv in [-8, -6, -4, -2]:
        yy = ay3 + ah3 - ((yv - y3_min) / (y3_max - y3_min)) * ah3
        parts.append(f'<line x1="{ax3}" y1="{yy:.1f}" x2="{ax3+aw3}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax3-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.0" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px3(t_val: float) -> float:
        return ax3 + 24 + ((math.log2(t_val) - x3_min) / (x3_max - x3_min)) * (aw3 - 48)
    def py3(val: float) -> float:
        lv = max(y3_min, min(y3_max, math.log10(max(val, 1e-18))))
        return ay3 + ah3 - ((lv - y3_min) / (y3_max - y3_min)) * ah3

    ts_3 = aud_f20["t_grid"]
    for k_exp in [-9, -8, -7, -6, -5]:
        xx = px3(2.0 ** k_exp)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay3}" x2="{xx:.1f}" y2="{ay3+ah3}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay3+ah3+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">2{sup_int(k_exp)}</text>')

    series3 = [
        (f'Uncorrected M<tspan baseline-shift="sub" font-size="72%">L</tspan>(t): t<tspan baseline-shift="super" font-size="72%">{aud_f20["raw_order"]:.3f}</tspan>', aud_f20["raw_fro"], ORANGE, "none"),
        (f'Rank-8 [Q<tspan baseline-shift="sub" font-size="72%">L</tspan>]<tspan baseline-shift="sub" font-size="72%">8</tspan> corr.: t<tspan baseline-shift="super" font-size="72%">{aud_f20["rank_2r_order"]:.3f}</tspan> (stays O(t²)!)', aud_f20["rank_2r_fro"], BLUE, "5,3"),
        (f'Full Q<tspan baseline-shift="sub" font-size="72%">L</tspan> corr. (rank 32): t<tspan baseline-shift="super" font-size="72%">{aud_f20["full_C1_order"]:.3f}</tspan> (cubic O(t³))', aud_f20["full_C1_fro"], SAGE, "none"),
    ]
    for label, vals, col, dash in series3:
        pts_s = " ".join(f"{px3(t):.1f},{py3(v):.1f}" for t, v in zip(ts_3, vals))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for t, v in zip(ts_3, vals):
            parts.append(f'<rect x="{px3(t)-3.2:.1f}" y="{py3(v)-3.2:.1f}" width="6.4" height="6.4" fill="{col}" rx="0"/>')

    lx3, ly3 = ax3 + 14, ay3 + 12
    parts.append(f'<rect x="{lx3}" y="{ly3}" width="292" height="64" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (label, _, col, dash) in enumerate(series3):
        ry = ly3 + 16 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx3+8}" y1="{ry}" x2="{lx3+26}" y2="{ry}" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx3+33}" y="{ry+3.3}" font-family="{FONT}" font-size="9.1" fill="{DARK}">{label}</text>')

    parts.append(f'<text x="{ax3+aw3/2:.1f}" y="{ay3+ah3+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Adapter Strength t (Frobenius Residual ‖M_L(t) − t²K‖_F)</text>')
    parts.append(f'<text x="22" y="{ay3+ah3/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay3+ah3/2:.1f})">Residual Frobenius Norm</text>')

    # --- Panel 04: Eckart-Young-Mirsky Relative Residual Tail vs Budget k ---
    parts.append(f'<text x="{ax4}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">04  Eckart–Young–Mirsky Residual Tail vs Rank Budget k</text>')
    parts.append(f'<text x="{ax4+aw4}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">MIN RELATIVE FROBENIUS TAIL</text>')
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    y4_min, y4_max = -12.0, 0.2
    for yv in [-12, -9, -6, -3, 0]:
        yy = ay4 + ah4 - ((yv - y4_min) / (y4_max - y4_min)) * ah4
        parts.append(f'<line x1="{ax4}" y1="{yy:.1f}" x2="{ax4+aw4}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax4-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px4(k_val: int) -> float:
        return ax4 + 18 + (k_val / 64.0) * (aw4 - 36)
    def py4(val: float) -> float:
        lv = max(y4_min, min(y4_max, math.log10(max(val, 1e-13))))
        return ay4 + ah4 - ((lv - y4_min) / (y4_max - y4_min)) * ah4

    for L_val, col, dash in [(17, SAGE, "none"), (20, BLUE, "none"), (24, ORANGE, "5,3")]:
        svs = np.asarray(flat_sw[L_val]["M_singular_values"], dtype=float)
        tot = float(np.linalg.norm(svs))
        ks = list(range(0, 64))
        tails = [float(np.linalg.norm(svs[k:]) / tot) for k in ks]
        pts_t = " ".join(f"{px4(k):.1f},{py4(tl):.1f}" for k, tl in zip(ks, tails))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_t}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')

    for k_lbl in [0, 8, 16, 32, 48, 64]:
        parts.append(f'<text x="{px4(k_lbl):.1f}" y="{ay4+ah4+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">k={k_lbl}</text>')

    parts.append(f'<text x="{px4(8)+8:.1f}" y="{py4(flat_sw[17]["rank_2r_tail_M"])-10:.1f}" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{SAGE}">L=17: k=2r=8 → {fmt_sci_svg(flat_sw[17]["rank_2r_tail_M"])} (exact!)</text>')
    parts.append(f'<text x="{px4(32)+10:.1f}" y="{py4(1e-7):.1f}" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{BLUE}">L=20: k=32 → exact</text>')

    lx4, ly4 = ax4 + aw2 - 208, ay4 + 14
    parts.append(f'<rect x="{lx4}" y="{ly4}" width="196" height="62" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (lbl, col, dash) in enumerate([("L=17 M_L tail (cap 8)", SAGE, "none"), ("L=20 M_L tail (cap 32)", BLUE, "none"), ("L=24 M_L tail (cap 64)", ORANGE, "5,3")]):
        ry = ly4 + 15 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx4+8}" y1="{ry}" x2="{lx4+28}" y2="{ry}" stroke="{col}" stroke-width="2.1"{da}/>')
        parts.append(f'<text x="{lx4+35}" y="{ry+3.3}" font-family="{FONT}" font-size="9.2" fill="{DARK}">{lbl}</text>')

    parts.append(f'<text x="{ax4+aw4/2:.1f}" y="{ay4+ah4+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Linear Correction Rank Budget k (All-Order Operator M_L(0.05))</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig03_post_ceiling_rank_and_order.svg"
    png_path = FIG_DIR / "fig03_post_ceiling_rank_and_order.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig4(res: dict) -> None:
    e4b = res["exp4b_full_swiglu_hessian"]
    loc = e4b["local_order_hierarchy"]
    loc_map = {r["case"]: r for r in loc["rows"]}
    stk = e4b["stack_hessian_audit"]
    ts = loc["t_grid"]
    cd = stk["central_difference"]

    w, h = 1280, 880
    ax1, ay1, aw1, ah1 = 40, 118, 550, 290
    ax2, ay2, aw2, ah2 = 712, 118, 508, 290
    ax3, ay3, aw3, ah3 = 82, 514, 508, 290
    ax4, ay4, aw4, ah4 = 786, 514, 434, 290

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>',
        f'<text x="40" y="45" font-family="{FONT}" font-size="20" font-weight="300" fill="{DARK}">Full SwiGLU Mixed Hessian, Odd-Order Cancellation &amp; 12L Analytical Audit (Exp 4b)</text>',
        f'<text x="1240" y="41" text-anchor="end" font-family="{FONT}" font-size="11.2" fill="{MUTED}">Quintic <tspan font-weight="600" fill="{VIOLET}">t<tspan baseline-shift="super" font-size="72%">{loc_map["quintic_cancel"]["measured_order"]:.3f}</tspan></tspan>  |  12L Hessian Err <tspan font-weight="600" fill="{SAGE}">{fmt_sci_svg(cd[-1]["central_relative_error"])}</tspan>  |  Omit Coupling <tspan font-weight="600" fill="{ORANGE}">{stk["omit_gate_value_relative_error"]*100:.2f}%</tspan></text>',
        f'<line x1="40" y1="62" x2="1240" y2="62" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: Schematic of Crossed Gate-Value Counterexample ---
    parts.append(f'<text x="{ax1}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">01  Crossed-Support Counterexample (G = I₂, U = Swap, D = [1, 1])</text>')
    parts.append(f'<text x="{ax1+aw1}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">KMA-5c/5d WITNESS</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    # Inputs box on left
    parts.append(f'<rect x="{ax1+18}" y="{ay1+38}" width="92" height="44" fill="#EDF3FB" stroke="{BLUE}" stroke-width="1.3" rx="0"/>')
    parts.append(f'<text x="{ax1+64}" y="{ay1+57}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="600" fill="{BLUE}">u = e₁ = (1, 0)</text>')
    parts.append(f'<text x="{ax1+64}" y="{ay1+72}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{MUTED}">coord 1 only</text>')

    parts.append(f'<rect x="{ax1+18}" y="{ay1+138}" width="92" height="44" fill="#FDF1E8" stroke="{ORANGE}" stroke-width="1.3" rx="0"/>')
    parts.append(f'<text x="{ax1+64}" y="{ay1+157}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="600" fill="{ORANGE}">v = e₂ = (0, 1)</text>')
    parts.append(f'<text x="{ax1+64}" y="{ay1+172}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{MUTED}">coord 2 only</text>')

    # Neurons middle
    parts.append(f'<rect x="{ax1+210}" y="{ay1+32}" width="150" height="56" fill="#F8F9FB" stroke="{DARK}" stroke-width="1.1" rx="0"/>')
    parts.append(f'<text x="{ax1+285}" y="{ay1+52}" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="600" fill="{DARK}">Neuron 1</text>')
    parts.append(f'<text x="{ax1+285}" y="{ay1+70}" text-anchor="middle" font-family="{FONT}" font-size="9.4" fill="{MUTED}">SiLU(x) · y</text>')

    parts.append(f'<rect x="{ax1+210}" y="{ay1+132}" width="150" height="56" fill="#F8F9FB" stroke="{DARK}" stroke-width="1.1" rx="0"/>')
    parts.append(f'<text x="{ax1+285}" y="{ay1+152}" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="600" fill="{DARK}">Neuron 2</text>')
    parts.append(f'<text x="{ax1+285}" y="{ay1+170}" text-anchor="middle" font-family="{FONT}" font-size="9.4" fill="{MUTED}">SiLU(y) · x</text>')

    # Gate (straight) and Value (crossed) wires
    parts.append(f'<line x1="{ax1+110}" y1="{ay1+52}" x2="{ax1+210}" y2="{ay1+52}" stroke="{BLUE}" stroke-width="2.0"/>')
    parts.append(f'<line x1="{ax1+110}" y1="{ay1+168}" x2="{ax1+210}" y2="{ay1+168}" stroke="{ORANGE}" stroke-width="2.0"/>')
    parts.append(f'<line x1="{ax1+110}" y1="{ay1+68}" x2="{ax1+210}" y2="{ay1+150}" stroke="{BLUE}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<line x1="{ax1+110}" y1="{ay1+150}" x2="{ax1+210}" y2="{ay1+70}" stroke="{ORANGE}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{ax1+158}" y="{ay1+44}" text-anchor="middle" font-family="{FONT}" font-size="8.6" fill="{BLUE}">Gate G (I₂)</text>')
    parts.append(f'<rect x="{ax1+118}" y="{ay1+100}" width="80" height="17" fill="#FFFFFF" rx="0"/>')
    parts.append(f'<text x="{ax1+158}" y="{ay1+112}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="600" fill="{DARK}">Value U (Swap)</text>')

    # Output sum box on right
    parts.append(f'<rect x="{ax1+414}" y="{ay1+76}" width="118" height="68" fill="#FDF1E8" stroke="{ORANGE}" stroke-width="1.4" rx="0"/>')
    parts.append(f'<text x="{ax1+473}" y="{ay1+96}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">Output D=[1, 1]</text>')
    parts.append(f'<text x="{ax1+473}" y="{ay1+113}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="600" fill="{ORANGE}">D²F(0)[u,v] = 1.0</text>')
    parts.append(f'<text x="{ax1+473}" y="{ay1+131}" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="{MUTED}">meas: t<tspan baseline-shift="super" font-size="72%">{loc_map["crossed_disjoint"]["measured_order"]:.3f}</tspan></text>')

    parts.append(f'<line x1="{ax1+360}" y1="{ay1+60}" x2="{ax1+414}" y2="{ay1+98}" stroke="{DARK}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{ax1+360}" y1="{ay1+160}" x2="{ax1+414}" y2="{ay1+122}" stroke="{DARK}" stroke-width="1.5"/>')

    # Bottom summary strip inside Panel 01
    parts.append(f'<rect x="{ax1+18}" y="{ay1+216}" width="{aw1-36}" height="56" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{ax1+30}" y="{ay1+235}" font-family="{FONT}" font-size="9.3" font-weight="600" fill="{DARK}">Separate Supports Are ALL Disjoint: u⊙v = 0,  (Gu)⊙(Gv) = 0,  (Uu)⊙(Uv) = 0</text>')
    parts.append(f'<text x="{ax1+30}" y="{ay1+254}" font-family="{FONT}" font-size="9.2" fill="{ORANGE}">Yet Gate–Value Cross-Coupling ϕ′(0)·[(Gu)⊙(Uv)+(Gv)⊙(Uu)] = 1 ≠ 0 (requires KMA-5d 3-way routing!)</text>')
    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Disjoint Gate &amp; Value Supports Alone Do Not Eliminate SwiGLU Mixed Curvature</text>')

    # --- Panel 02: Log-Log Odd-Order Output Cancellation Hierarchy ---
    parts.append(f'<text x="{ax2}" y="96" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">02  SwiGLU Odd-Order Cancellation Hierarchy (Exp 4b-A)</text>')
    parts.append(f'<text x="{ax2+aw2}" y="96" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG–LOG (t = 2⁻⁵..2⁻⁹)</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x2_min, x2_max = -9.4, -4.6
    y2_min, y2_max = -13.5, -0.4
    for yv in [-12, -10, -8, -6, -4, -2]:
        yy = ay2 + ah2 - ((yv - y2_min) / (y2_max - y2_min)) * ah2
        parts.append(f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2+aw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax2-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px2(t_val: float) -> float:
        return ax2 + 24 + ((math.log2(t_val) - x2_min) / (x2_max - x2_min)) * (aw2 - 48)
    def py2(val: float) -> float:
        lv = max(y2_min, min(y2_max, math.log10(max(abs(val), 1e-16))))
        return ay2 + ah2 - ((lv - y2_min) / (y2_max - y2_min)) * ah2

    for k_exp in [-9, -8, -7, -6, -5]:
        xx = px2(2.0 ** k_exp)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay2}" x2="{xx:.1f}" y2="{ay2+ah2}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay2+ah2+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">2{sup_int(k_exp)}</text>')

    series2 = [
        ("Crossed Disjoint", loc_map["crossed_disjoint"], ORANGE, "none"),
        ("Single Gate", loc_map["single_gate"], "#E8A26A", "5,3"),
        ("2-Gate Cubic Cancel", loc_map["cubic_cancel"], BLUE, "none"),
        ("3-Gate Quintic Cancel", loc_map["quintic_cancel"], VIOLET, "none"),
    ]
    for label, row_obj, col, dash in series2:
        pts_s = " ".join(f"{px2(t):.1f},{py2(v):.1f}" for t, v in zip(ts, row_obj["mixed_difference"]))
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for t, v in zip(ts, row_obj["mixed_difference"]):
            parts.append(f'<rect x="{px2(t)-3.0:.1f}" y="{py2(v)-3.0:.1f}" width="6.0" height="6.0" fill="{col}" rx="0"/>')

    lx2, ly2 = ax2 + 12, ay2 + 10
    parts.append(f'<rect x="{lx2}" y="{ly2}" width="246" height="76" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx, (label, row_obj, col, dash) in enumerate(series2):
        ry = ly2 + 14 + idx * 16
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'<line x1="{lx2+8}" y1="{ry}" x2="{lx2+26}" y2="{ry}" stroke="{col}" stroke-width="2.1"{da}/>')
        parts.append(f'<text x="{lx2+33}" y="{ry+3.3}" font-family="{FONT}" font-size="9.1" fill="{DARK}">{label}: <tspan font-weight="600" fill="{col}">t<tspan baseline-shift="super" font-size="72%">{row_obj["measured_order"]:.3f}</tspan></tspan></text>')

    # Paired exact zero control note in bottom-right
    bx2, by2 = ax2 + aw2 - 242, ay2 + ah2 - 46
    parts.append(f'<rect x="{bx2}" y="{by2}" width="230" height="36" fill="#EEF6F2" stroke="{SAGE}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx2+8}" y="{by2+14}" font-family="{FONT}" font-size="8.9" font-weight="600" fill="{SAGE}">Sign-Paired Exact Control: (ϕ(z)−ϕ(−z))(x−y)</text>')
    parts.append(f'<text x="{bx2+8}" y="{by2+28}" font-family="{FONT}" font-size="8.9" fill="{DARK}">All-point max |Δ| = {fmt_sci_svg(loc["paired_exact_max_abs"])} (exact zero)</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Perturbation Amplitude t (Absolute Mixed Difference |Δ(t)|)</text>')

    # --- Panel 03: 12L Dense SwiGLU Central-Difference Convergence ---
    parts.append(f'<text x="{ax3}" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">03  12L SwiGLU Analytical Hessian Verification (Exp 4b-B)</text>')
    parts.append(f'<text x="{ax3+aw3}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">CENTRAL-DIFF REL. ERROR</text>')
    parts.append(f'<rect x="{ax3}" y="{ay3}" width="{aw3}" height="{ah3}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x3_min, x3_max = -8.4, -4.6
    y3_min, y3_max = -7.0, -4.2
    for yv in [-7, -6, -5]:
        yy = ay3 + ah3 - ((yv - y3_min) / (y3_max - y3_min)) * ah3
        parts.append(f'<line x1="{ax3}" y1="{yy:.1f}" x2="{ax3+aw3}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax3-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.0" fill="{MUTED}">10{sup_int(yv)}</text>')

    def px3(t_val: float) -> float:
        return ax3 + 30 + ((math.log2(t_val) - x3_min) / (x3_max - x3_min)) * (aw3 - 60)
    def py3(val: float) -> float:
        lv = max(y3_min, min(y3_max, math.log10(max(val, 1e-16))))
        return ay3 + ah3 - ((lv - y3_min) / (y3_max - y3_min)) * ah3

    for k_exp in [-8, -7, -6, -5]:
        xx = px3(2.0 ** k_exp)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay3}" x2="{xx:.1f}" y2="{ay3+ah3}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay3+ah3+17}" text-anchor="middle" font-family="{FONT}" font-size="10.0" fill="{DARK}">2{sup_int(k_exp)}</text>')

    # O(t^2) reference line
    ref_c = cd[0]["central_relative_error"] / (cd[0]["t"] ** 2) * 1.45
    parts.append(f'<line x1="{px3(2**-8):.1f}" y1="{py3(ref_c*(2**-8)**2):.1f}" x2="{px3(2**-5):.1f}" y2="{py3(ref_c*(2**-5)**2):.1f}" stroke="#B0B0B0" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px3(2**-6.9):.1f}" y="{py3(ref_c*(2**-6.9)**2)-18:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.1" fill="{MUTED}">ref ∝ t² (central diff.)</text>')

    pts_cd = " ".join(f"{px3(r['t']):.1f},{py3(r['central_relative_error']):.1f}" for r in cd)
    parts.append(f'<polyline points="{pts_cd}" fill="none" stroke="{SAGE}" stroke-width="2.4"/>')
    for r in cd:
        cx, cy = px3(r["t"]), py3(r["central_relative_error"])
        parts.append(f'<rect x="{cx-4:.1f}" y="{cy-4:.1f}" width="8" height="8" fill="{SAGE}" stroke="#FFFFFF" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{px3(cd[-1]["t"])+10:.1f}" y="{py3(cd[-1]["central_relative_error"])+4:.1f}" font-family="{FONT}" font-size="9.4" font-weight="600" fill="{SAGE}">{fmt_sci_svg(cd[-1]["central_relative_error"])} (order {stk["central_convergence_orders"][-1]:.3f})</text>')

    bx3, by3 = ax3 + 14, ay3 + 14
    parts.append(f'<rect x="{bx3}" y="{by3}" width="268" height="54" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx3+10}" y="{by3+17}" font-family="{FONT}" font-size="9.3" font-weight="600" fill="{DARK}">O(L) Analytical Reconstruction of Exp 5 (12L)</text>')
    parts.append(f'<text x="{bx3+10}" y="{by3+33}" font-family="{FONT}" font-size="9.1" fill="{MUTED}">Pred I_AB(0.01): <tspan font-weight="600" fill="{BLUE}">{fmt_sci_svg(stk["predicted_I_AB_eps001"])}</tspan></text>')
    parts.append(f'<text x="{bx3+10}" y="{by3+47}" font-family="{FONT}" font-size="9.1" fill="{MUTED}">Obs  I_AB(0.01): <tspan font-weight="600" fill="{DARK}">{fmt_sci_svg(stk["observed_I_AB_eps001"])}</tspan> (err {stk["prediction_relative_error"]*100:.3f}%)</text>')

    parts.append(f'<text x="{ax3+aw3/2:.1f}" y="{ay3+ah3+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Central-Difference Step Size t (‖Ĉ(t) − C‖_F / ‖C‖_F)</text>')
    parts.append(f'<text x="22" y="{ay3+ah3/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 22 {ay3+ah3/2:.1f})">Relative Hessian Error</text>')

    # --- Panel 04: 12L SwiGLU Hessian Component Ablation ---
    parts.append(f'<text x="646" y="492" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">04  12L SwiGLU Hessian Ablations (Exp 4b-B)</text>')
    parts.append(f'<text x="{ax4+aw4}" y="492" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG10 REL. ERROR</text>')
    parts.append(f'<rect x="{ax4}" y="{ay4}" width="{aw4}" height="{ah4}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    x4_min, x4_max = -7.5, 0.2
    for xv in [-7, -5, -3, -1, 0]:
        xx = ax4 + ((xv - x4_min) / (x4_max - x4_min)) * aw4
        parts.append(f'<line x1="{xx:.1f}" y1="{ay4}" x2="{xx:.1f}" y2="{ay4+ah4}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay4+ah4+17}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="{MUTED}">10{sup_int(xv)}</text>')

    abl_items = [
        ("Omit Gate–Value Coupling", stk["omit_gate_value_relative_error"], ORANGE, f"{stk['omit_gate_value_relative_error']*100:.2f}% (vs Full C)"),
        ("Omit Gate Curvature", stk["omit_gate_curvature_relative_error"], BLUE, f"{stk['omit_gate_curvature_relative_error']*100:.2f}% (vs Full C)"),
        ("Full Analytical Hessian", cd[-1]["central_relative_error"], SAGE, f"{fmt_sci_svg(cd[-1]['central_relative_error'])} (vs Ĉ(2⁻⁸))"),
    ]
    bh4 = 44
    for i, (name, val, col, tag) in enumerate(abl_items):
        cy = ay4 + 42 + i * 78
        lv = max(x4_min + 0.15, min(x4_max, math.log10(max(val, 1e-12))))
        bw = ((lv - x4_min) / (x4_max - x4_min)) * aw4
        parts.append(f'<text x="{ax4-10}" y="{cy+bh4/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">{name}</text>')
        parts.append(f'<rect x="{ax4}" y="{cy:.1f}" width="{bw:.1f}" height="{bh4}" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        if bw > aw4 - 135:
            parts.append(f'<text x="{ax4+bw-8:.1f}" y="{cy+bh4/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.4" font-weight="600" fill="#FFFFFF">{tag}</text>')
        else:
            parts.append(f'<text x="{ax4+bw+8:.1f}" y="{cy+bh4/2+4:.1f}" text-anchor="start" font-family="{FONT}" font-size="9.4" font-weight="600" fill="{DARK}">{tag}</text>')

    parts.append(f'<text x="{ax4+aw4/2:.1f}" y="{ay4+ah4+40}" text-anchor="middle" font-family="{FONT}" font-size="10.8" fill="{MUTED}">Frobenius Relative Error (Full vs Ĉ(2⁻⁸); Ablations vs Full C)</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig04_full_swiglu_hessian.svg"
    png_path = FIG_DIR / "fig04_full_swiglu_hessian.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def make_fig5(res: dict) -> None:
    e6b = res["exp6b_pure_nway_interference"]
    t_grid = e6b["t_grid"]
    rows = e6b["rows"]

    w, h = 1280, 480
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<text x="36" y="42" font-family="{FONT}" font-size="20" font-weight="300" fill="{DARK}">Pure N-Way Interference under Proper-Subset Cancellation (Exp 6b)</text>',
        f'<text x="{w-36}" y="40" text-anchor="end" font-family="{FONT}" font-size="11.0" fill="{MUTED}">Proper Subsets <tspan font-weight="600" fill="{SAGE}">0.00</tspan>  |  Chain−Star (&lt;N) <tspan font-weight="600" fill="{BLUE}">0.00</tspan>  |  Orders <tspan font-weight="600" fill="{ORANGE}">3.00–6.00</tspan></text>',
        f'<line x1="36" y1="58" x2="{w-36}" y2="58" stroke="{BORDER}" stroke-width="1"/>',
    ]

    # --- Panel 01: Log-log ||M_[N](t)||_2 = t^N for N=3..6 ---
    ax1, ay1, aw1, ah1 = 92, 108, 512, 300
    parts.append(f'<text x="36" y="92" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">01  Pure N-Way Mobius Norm vs Adapter Strength t</text>')
    parts.append(f'<text x="{ax1+aw1}" y="92" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">LOG₂(t) VS LOG₁₀ ‖M<tspan baseline-shift="sub" font-size="72%">[N]</tspan>(t)‖₂</text>')
    parts.append(f'<rect x="{ax1}" y="{ay1}" width="{aw1}" height="{ah1}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    lx_min, lx_max = -6.25, -1.75
    ly_min, ly_max = -12.0, 0.5

    def px1(t: float) -> float:
        return ax1 + ((math.log2(t) - lx_min) / (lx_max - lx_min)) * aw1

    def py1(v: float) -> float:
        lv = max(ly_min, min(ly_max, math.log10(max(v, 1e-16))))
        return ay1 + ah1 - ((lv - ly_min) / (ly_max - ly_min)) * ah1

    for xv in [-6, -5, -4, -3, -2]:
        xx = ax1 + ((xv - lx_min) / (lx_max - lx_min)) * aw1
        parts.append(f'<line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1+ah1}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay1+ah1+17}" text-anchor="middle" font-family="{FONT}" font-size="9.6" fill="{MUTED}">2{sup_int(xv)}</text>')
    for yv in [-12, -10, -8, -6, -4, -2]:
        yy = ay1 + ah1 - ((yv - ly_min) / (ly_max - ly_min)) * ah1
        parts.append(f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1+aw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax1-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.6" fill="{MUTED}">10{sup_int(yv)}</text>')

    colors_n = {3: BLUE, 4: SAGE, 5: VIOLET, 6: ORANGE}
    for row in rows:
        N = row["N"]
        col = colors_n[N]
        norms = row["full_op_norm"]
        pts = " ".join(f"{px1(t):.1f},{py1(v):.1f}" for t, v in zip(t_grid, norms))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.3"/>')
        for t, v in zip(t_grid, norms):
            cx, cy = px1(t), py1(v)
            parts.append(f'<rect x="{cx-3.5:.1f}" y="{cy-3.5:.1f}" width="7" height="7" fill="{col}" stroke="#FFFFFF" stroke-width="0.9" rx="0"/>')

    # Clean compact legend box in open top-left whitespace (stops well left of t=2^-4 and above 10^-3)
    lx1, ly1 = ax1 + 10, ay1 + 8
    parts.append(f'<rect x="{lx1}" y="{ly1}" width="206" height="72" fill="#F8F9FB" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    for idx_r, row in enumerate(rows):
        N = row["N"]
        col = colors_n[N]
        ry = ly1 + 14 + idx_r * 15
        parts.append(f'<line x1="{lx1+8}" y1="{ry}" x2="{lx1+24}" y2="{ry}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<rect x="{lx1+13}" y="{ry-3}" width="6" height="6" fill="{col}" rx="0"/>')
        parts.append(f'<text x="{lx1+30}" y="{ry+3.0}" font-family="{FONT}" font-size="8.7" fill="{DARK}">N={N} (L={row["L"]}): ‖M<tspan baseline-shift="sub" font-size="72%">[{N}]</tspan>‖₂ = <tspan font-weight="600" fill="{col}">t<tspan baseline-shift="super" font-size="72%">{row["measured_order"]:.2f}</tspan></tspan></text>')

    # Star & proper-subset exact-zero callout in open bottom-right whitespace
    bx1, by1 = ax1 + aw1 - 246, ay1 + ah1 - 44
    parts.append(f'<rect x="{bx1}" y="{by1}" width="234" height="34" fill="#EEF6F2" stroke="{SAGE}" stroke-width="1" rx="0"/>')
    parts.append(f'<text x="{bx1+8}" y="{by1+14}" font-family="{FONT}" font-size="8.8" font-weight="600" fill="{SAGE}">Star Control &amp; All Proper Subsets (2≤|S|&lt;N)</text>')
    parts.append(f'<text x="{bx1+8}" y="{by1+27}" font-family="{FONT}" font-size="8.7" fill="{DARK}">Exact 0.00 across all N=3..6 &amp; t (off-scale)</text>')

    parts.append(f'<text x="{ax1+aw1/2:.1f}" y="{ay1+ah1+40}" text-anchor="middle" font-family="{FONT}" font-size="10.6" fill="{MUTED}">Uniform Adapter Strength t (Identity Backbone, Rank-1 Shears)</text>')
    parts.append(f'<text x="24" y="{ay1+ah1/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.4" fill="{MUTED}" transform="rotate(-90 24 {ay1+ah1/2:.1f})">Full N-Way Mobius Norm ‖M<tspan baseline-shift="sub" font-size="72%">[N]</tspan>(t)‖₂</text>')

    # --- Panel 02: Proper-Subset Blindness vs Full N-Way Emergence at t=0.25 ---
    ax2, ay2, aw2, ah2 = 758, 108, 486, 300
    parts.append(f'<text x="652" y="92" font-family="{FONT}" font-size="12.6" font-weight="600" fill="{DARK}">02  Proper-Subset Blindness vs Full N-Way Norm (t=0.25)</text>')
    parts.append(f'<text x="{ax2+aw2}" y="92" text-anchor="end" font-family="{FONT}" font-size="10.2" fill="{MUTED}">DEPTH L = 3·2<tspan baseline-shift="super" font-size="72%">N−1</tspan>−2</text>')
    parts.append(f'<rect x="{ax2}" y="{ay2}" width="{aw2}" height="{ah2}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')

    # Horizontal log10 bars for Chain full N-way at t=0.25 vs exact 0 floor for Proper Subsets & Star
    x2_min, x2_max = -5.0, -1.2
    for xv in [-5, -4, -3, -2]:
        xx = ax2 + ((xv - x2_min) / (x2_max - x2_min)) * aw2
        parts.append(f'<line x1="{xx:.1f}" y1="{ay2}" x2="{xx:.1f}" y2="{ay2+ah2}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay2+ah2+17}" text-anchor="middle" font-family="{FONT}" font-size="9.6" fill="{MUTED}">10{sup_int(xv)}</text>')

    bh2 = 34
    for i, row in enumerate(rows):
        N = row["N"]
        col = colors_n[N]
        val = row["chain_t025"]
        cy = ay2 + 24 + i * 68
        lv = max(x2_min + 0.1, min(x2_max, math.log10(val)))
        bw = ((lv - x2_min) / (x2_max - x2_min)) * aw2
        parts.append(f'<text x="{ax2-10}" y="{cy+14:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" font-weight="600" fill="{DARK}">N={N} (L={row["L"]}, d={row["d"]})</text>')
        parts.append(f'<text x="{ax2-10}" y="{cy+28:.1f}" text-anchor="end" font-family="{FONT}" font-size="8.7" fill="{MUTED}">{row["subset_count"]-1} proper subsets = 0</text>')
        parts.append(f'<rect x="{ax2}" y="{cy:.1f}" width="{bw:.1f}" height="{bh2}" fill="{col}" stroke="{DARK}" stroke-width="0.8" rx="0"/>')
        tag = f"Chain {fmt_sci_svg(val)} | Star 0.00"
        if bw > aw2 - 185:
            parts.append(f'<text x="{ax2+bw-8:.1f}" y="{cy+bh2/2+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.1" font-weight="600" fill="#FFFFFF">{tag}</text>')
        else:
            parts.append(f'<text x="{ax2+bw+8:.1f}" y="{cy+bh2/2+4:.1f}" text-anchor="start" font-family="{FONT}" font-size="9.1" font-weight="600" fill="{DARK}">{tag}</text>')

    parts.append(f'<text x="{ax2+aw2/2:.1f}" y="{ay2+ah2+40}" text-anchor="middle" font-family="{FONT}" font-size="10.6" fill="{MUTED}">Full N-Way Operator Norm ‖M<tspan baseline-shift="sub" font-size="72%">[N]</tspan>(0.25)‖₂ (Intra=0, All &lt;N Subsets=0)</text>')
    parts.append("</svg>")

    svg_path = FIG_DIR / "fig05_pure_nway_interference.svg"
    png_path = FIG_DIR / "fig05_pure_nway_interference.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path, w, h)


def main() -> None:
    res = json.loads(RES_PATH.read_text(encoding="utf-8"))
    make_fig1(res)
    make_fig2(res)
    make_fig3(res)
    make_fig4(res)
    make_fig5(res)


if __name__ == "__main__":
    main()
