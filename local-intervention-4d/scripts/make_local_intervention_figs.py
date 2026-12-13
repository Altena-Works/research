"""Generate publication-grade SVG + 2x PNG figures for Local Intervention 4D v0.1."""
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

if __name__ == "__main__":
    make_fig1()
