"""Generate publication-grade SVG + 2x PNG figures for Local Intervention 4D v0.2."""
import pathlib
import pymupdf as fitz

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FONT = "'Segoe UI', 'Noto Sans JP', Arial, sans-serif"

def render(name: str, svg: str):
    sp = OUT_DIR / f"{name}.svg"
    pp = OUT_DIR / f"{name}.png"
    sp.write_text(svg, encoding="utf-8")
    doc = fitz.open(str(sp))
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(pp))
    doc.close()
    print(f"[OK] {sp.name} + {pp.name} ({pix.width}x{pix.height})")

def make_fig1():
    # Primary 4 Comparisons (Bonferroni 99.375% CIs) + 2x2 Transfer vs Recall
    # Panel 01: Accuracy Diff (pp) with 99.375% CI error bars (horizontal forest plot, x from -5 to +22 pp)
    rows = [
        ("L vs H1 (No-Tool)",       18.77, 17.51, 19.72, "#4A7FD4", "+18.77 pp [17.5, 19.7] | 0.70x"),
        ("A vs A_all (Abstain)",     9.67,  7.49, 11.68, "#4C9675", "+9.67 pp [7.5, 11.7] | 1.15x"),
        ("L vs J (2-Gate vs 4-Cls)", 2.95,  1.92,  3.88, "#E58343", "+2.95 pp [1.9, 3.9] | 1.11x"),
        ("L vs G1 (Local vs ExpU)",  1.58,  0.09,  3.35, "#7E6BC4", "+1.58 pp [0.1, 3.4] | 0.97x"),
        ("L_tool vs H2 (With-Tool)",-0.39, -1.28,  0.05, "#9A9A9A", "-0.39 pp [-1.3, 0.1] | 0.52x"),
    ]
    def sx(pp): return 235 + (pp + 5.0) / 27.0 * 320.0
    zero_x = sx(0.0)
    p1 = [f'<line x1="{zero_x:.1f}" y1="110" x2="{zero_x:.1f}" y2="355" stroke="#1A1A1A" stroke-width="1" stroke-dasharray="3,2"/>']
    for v in [-5, 0, 5, 10, 15, 20]:
        x = sx(v)
        p1.append(f'<line x1="{x:.1f}" y1="110" x2="{x:.1f}" y2="355" stroke="#F0F0F0" stroke-width="1"/>')
        p1.append(f'<text x="{x:.1f}" y="372" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#636363">{v:+d} pp</text>')

    for idx, (lbl, pt, lo, hi, col, txt) in enumerate(rows):
        y = 136 + idx * 46
        p1.append(f'<text x="36" y="{y+4}" font-family="{FONT}" font-size="10.5" font-weight="{"600" if idx==0 else "400"}" fill="#1A1A1A">{lbl}</text>')
        xlo, xhi, xpt = sx(lo), sx(hi), sx(pt)
        p1.append(f'<line x1="{xlo:.1f}" y1="{y}" x2="{xhi:.1f}" y2="{y}" stroke="{col}" stroke-width="2.2"/>')
        p1.append(f'<line x1="{xlo:.1f}" y1="{y-5}" x2="{xlo:.1f}" y2="{y+5}" stroke="{col}" stroke-width="1.5"/>')
        p1.append(f'<line x1="{xhi:.1f}" y1="{y-5}" x2="{xhi:.1f}" y2="{y+5}" stroke="{col}" stroke-width="1.5"/>')
        p1.append(f'<rect x="{xpt-4:.1f}" y="{y-4}" width="8" height="8" fill="{col}"/>')
        p1.append(f'<text x="235" y="{y+20}" font-family="{FONT}" font-size="9" fill="#636363">{txt}</text>')

    # Panel 02: 2x2 Transfer vs Recall (4 bars: 41.90, 55.60, 74.35, 75.00) + Always-On 11 (75.08 @ 1.90x)
    bars2 = [
        ("Init / No Memo", 41.90, "#B8B8B8", "41.90% (1.00x)"),
        ("Init + Memo",    55.60, "#8A8A8A", "55.60% (+13.7 recall)"),
        ("L / No Memo",    74.35, "#4A7FD4", "74.35% (+32.5 transfer)"),
        ("L + Memo",       75.00, "#4C9675", "75.00% (+0.65 memo)"),
        ("Always-On 11",   75.08, "#DCDCDC", "75.08% (1.90x cost)"),
    ]
    p2 = []
    for idx, (lbl, val, col, txt) in enumerate(bars2):
        by = 128 + idx * 46
        bw = (val / 90.0) * 200.0
        p2.append(f'<text x="612" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p2.append(f'<rect x="718" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p2.append(f'<text x="{718+bw+7:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{txt}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" viewBox="0 0 1080 420">
  <rect width="1080" height="420" fill="#FFFFFF"/>
  <text x="36" y="40" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">E2/E3 Pre-Registered Evaluation (64 Clusters, 28,800 Problems)</text>
  <line x1="36" y1="56" x2="1044" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <text x="680" y="32" font-family="{FONT}" font-size="10" fill="#636363">L vs H1</text>
  <text x="680" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">+18.8 pp / 0.70x</text>
  <line x1="802" y1="20" x2="802" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="816" y="32" font-family="{FONT}" font-size="10" fill="#636363">TRANSFER</text>
  <text x="816" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">+32.23 pp</text>
  <line x1="910" y1="20" x2="910" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="924" y="32" font-family="{FONT}" font-size="10" fill="#636363">REVOKED LEAK</text>
  <text x="924" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#1A1A1A">0 / 28,800</text>

  <text x="36" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Primary Comparisons (Bonferroni 99.375% CIs)</text>
  <text x="560" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">50k BOOTSTRAP</text>
  {"".join(p1)}

  <line x1="585" y1="72" x2="585" y2="388" stroke="#DCDCDC" stroke-width="1"/>

  <text x="612" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="632" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">2x2 Transfer vs. Recall (K=32 Secondary)</text>
  <text x="1044" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">14,400 TEST</text>
  {"".join(p2)}
  <text x="612" y="376" font-family="{FONT}" font-size="9.5" fill="#636363">Revocation replay: 0.0 coeff/behavior diff vs. clean retrain (8.19 ms mean rebuild).</text>
</svg>'''
    render("fig1_e2_e3_bonferroni_and_transfer", svg)

def make_fig2():
    # Panel 01: Frozen O(1)-State M0-FourD Backbone (K=64 / 28,800) Accuracy & Relative Cost vs Baselines (incl. G2!)
    bars_l = [
        ("L (Local 2-Gate)",   86.92, "#4A7FD4", "86.92% | 0.74x H1, 0.83x G2"),
        ("G2 (Soft-Branch)",   87.77, "#7E6BC4", "87.77% | 1.20x L cost"),
        ("G1 (Exp-Util Grad)", 87.38, "#9A8AD4", "87.38% | 1.20x L cost"),
        ("H1 (No-Tool)",       63.79, "#E58343", "63.79% (-23.14 pp vs L)"),
        ("Init / No Memo",     41.78, "#B8B8B8", "41.78% (+45.15 pp transfer)"),
    ]
    p1 = []
    for idx, (lbl, val, col, txt) in enumerate(bars_l):
        by = 126 + idx * 48
        bw = (val / 100.0) * 195.0
        p1.append(f'<text x="36" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx==0 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p1.append(f'<rect x="168" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p1.append(f'<text x="{168+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx==0 else "400"}" fill="#1A1A1A">{txt}</text>')

    # Panel 02: Closed-Loop 4-Turn Feedback (Input_n + Output_{n-1} -> Output_n, K=64 x 50 = 3,200 chains / 12,800 turns)
    # x: Turn 1..4 mapped to [648, 728, 808, 888] leaving 156px clean right-hand label column [898..1044]!
    def tx(t): return 648.0 + (t - 1) * 80.0
    def ty(pct): return 350.0 - (pct / 100.0) * 220.0

    p2 = []
    for pct in [0, 25, 50, 75, 100]:
        y = ty(pct)
        p2.append(f'<line x1="638" y1="{y:.1f}" x2="892" y2="{y:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p2.append(f'<text x="631" y="{y+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9" fill="#636363">{pct}%</text>')
    for t in [1, 2, 3, 4]:
        x = tx(t)
        p2.append(f'<line x1="{x:.1f}" y1="125" x2="{x:.1f}" y2="350" stroke="#F5F5F5" stroke-width="1"/>')
        p2.append(f'<text x="{x:.1f}" y="368" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#636363">Turn {t}</text>')

    series = [
        ("G2 (6.21x)", [99.38, 99.38, 99.38, 99.38], "#7E6BC4", "4,3", 1.8, 126.0),
        ("G1 (6.20x)", [97.09, 97.09, 97.09, 97.09], "#A89CD6", "2,2", 1.5, 144.0),
        ("L  (5.18x)", [94.78, 94.78, 94.78, 94.78], "#4A7FD4", "",    2.6, 162.0),
        ("H1 (6.72x)", [99.31, 26.41, 26.41,  7.53], "#E58343", "",    2.2, 333.0),
        ("Init (4.0x)",[25.72,  0.00,  0.00,  0.00], "#B0B0B0", "3,3", 1.6, 353.0),
    ]
    for lbl, vals, col, dash, sw, lbl_y in series:
        pts = " ".join(f"{tx(i+1):.1f},{ty(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        p2.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for i, v in enumerate(vals):
            p2.append(f'<rect x="{tx(i+1)-3:.1f}" y="{ty(v)-3:.1f}" width="6" height="6" fill="{col}"/>')
        # Stepped leader from Turn-4 marker (888, end_y) to clean right-hand label column (902, lbl_y)
        end_y = ty(vals[-1])
        p2.append(f'<polyline points="{tx(4)+4:.1f},{end_y:.1f} {tx(4)+10:.1f},{lbl_y-3:.1f} {tx(4)+14:.1f},{lbl_y-3:.1f}" fill="none" stroke="{col}" stroke-width="0.9"/>')
        fw = "600" if lbl.startswith("L ") else "400"
        p2.append(f'<text x="{tx(4)+18:.1f}" y="{lbl_y:.1f}" text-anchor="start" font-family="{FONT}" font-size="9" font-weight="{fw}" fill="{col}">{lbl}: {vals[-1]:.1f}%</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" viewBox="0 0 1080 420">
  <rect width="1080" height="420" fill="#FFFFFF"/>
  <text x="36" y="40" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">Unified O(1)-State FourD Backbone &amp; Closed-Loop Multi-Turn Feedback</text>
  <line x1="36" y1="56" x2="1044" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <text x="650" y="32" font-family="{FONT}" font-size="10" fill="#636363">FOURD TRANSFER</text>
  <text x="650" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">+45.15 pp</text>
  <line x1="752" y1="20" x2="752" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="766" y="32" font-family="{FONT}" font-size="10" fill="#636363">T4 CLOSED-LOOP</text>
  <text x="766" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">94.8% vs 7.5%</text>
  <line x1="888" y1="20" x2="888" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="902" y="32" font-family="{FONT}" font-size="10" fill="#636363">L vs G2 COST</text>
  <text x="902" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#1A1A1A">0.83x (-17%)</text>

  <text x="36" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Frozen O(1)-State M0-FourD (K=64, 28,800)</text>
  <text x="565" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">241.7K PRIME-LOG SSM</text>
  {"".join(p1)}
  <text x="36" y="376" font-family="{FONT}" font-size="9.5" fill="#636363">Revocation replay (K=64): 0.0 coeff/behavior diff (2.83 ms rebuild); 0 / 28,800 revoked leaks.</text>

  <line x1="585" y1="72" x2="585" y2="388" stroke="#DCDCDC" stroke-width="1"/>

  <text x="612" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="632" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Closed-Loop 4-Turn Survival (3,200 Chains)</text>
  <text x="1044" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">12,800 LIVE TURNS</text>
  {"".join(p2)}
  <text x="612" y="392" font-family="{FONT}" font-size="9" fill="#636363">L vs H1 at T4: +87.25 pp [+79.3, +92.8] at 0.767x cost; L vs G2: -17.0% cost Pareto frontier.</text>
</svg>'''
    render("fig2_fourd_backbone_and_closed_loop", svg)

def make_fig3():
    # Panel 01: Internal Placement Value (L in-pass vs H_ext(h) external round-trip, 28,800 items, 0 mismatches)
    bars1 = [
        ("L In-Pass p50",       0.9, "#4A7FD4", "0.9 us  | 0.0 re-input tok"),
        ("L In-Pass p95",       1.0, "#4A7FD4", "1.0 us  | 41.6x faster p95"),
        ("H_ext(h) p50",       36.3, "#9A9A9A", "36.3 us | JSON + re-encode"),
        ("H_ext(h) p95",       41.6, "#E58343", "41.6 us | 31.93 re-input tok"),
    ]
    p1 = []
    for idx, (lbl, us, col, txt) in enumerate(bars1):
        by = 128 + idx * 52
        bw = max(6.0, (us / 45.0) * 195.0)
        p1.append(f'<text x="36" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p1.append(f'<rect x="148" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p1.append(f'<text x="{148+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{txt}</text>')
    p1.append(f'<text x="36" y="362" font-family="{FONT}" font-size="9.2" fill="#636363">Exact decision parity: 0 / 28,800 mismatches between L and H_ext(h) across K=64 clusters.</text>')

    # Panel 02: Operationalized Philosophical Controls (K=64 / 28,800 trials)
    bars2 = [
        ("Frankfurt Override",  100.00, "#4C9675", "100.0% compliance (0.0% leak)"),
        ("Persona A Adapted",    82.81, "#4A7FD4", "82.81% accuracy on User A"),
        ("Naive Shared -> B",    82.89, "#E58343", "82.89% misapply on User B"),
        ("Scoped Bank -> B",      0.00, "#4C9675", "0.00% misapply (exact iso)"),
        ("James Bounded",       100.00, "#7E6BC4", "100.0% finite termination"),
    ]
    p2 = []
    for idx, (lbl, pct, col, txt) in enumerate(bars2):
        by = 124 + idx * 46
        bw = max(3.0, (pct / 100.0) * 165.0)
        p2.append(f'<text x="612" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx in (0,3) else "400"}" fill="#1A1A1A">{lbl}</text>')
        p2.append(f'<rect x="738" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p2.append(f'<text x="{738+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx in (0,3) else "400"}" fill="#1A1A1A">{txt}</text>')
    p2.append(f'<text x="612" y="368" font-family="{FONT}" font-size="9.2" fill="#636363">Verified in Lean 4.36.0 Thm 6 (explicit_override_dominates_habit, cross_persona_isolation_exact).</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="405" viewBox="0 0 1080 405">
  <rect width="1080" height="405" fill="#FFFFFF"/>
  <text x="36" y="40" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">Internal Placement (L vs. H_ext) &amp; Second-Order / Persona Controls</text>
  <line x1="36" y1="56" x2="1044" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <text x="665" y="32" font-family="{FONT}" font-size="10" fill="#636363">p95 DISPATCH</text>
  <text x="665" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">41.6x Faster</text>
  <line x1="768" y1="20" x2="768" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="782" y="32" font-family="{FONT}" font-size="10" fill="#636363">OVERRIDE</text>
  <text x="782" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">100.0% / 0% Leak</text>
  <line x1="908" y1="20" x2="908" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="922" y="32" font-family="{FONT}" font-size="10" fill="#636363">CROSS-PERSONA</text>
  <text x="922" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#1A1A1A">0.00% Misapply</text>

  <text x="36" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">In-Pass L vs. External H_ext(h) Latency</text>
  <text x="560" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">0 / 28,800 MISMATCH</text>
  {"".join(p1)}

  <line x1="585" y1="72" x2="585" y2="380" stroke="#DCDCDC" stroke-width="1"/>

  <text x="612" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="632" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Second-Order Override &amp; Persona Isolation</text>
  <text x="1044" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">K=64 / 28,800</text>
  {"".join(p2)}
</svg>'''
    render("fig3_v03_internal_placement_and_persona", svg)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
