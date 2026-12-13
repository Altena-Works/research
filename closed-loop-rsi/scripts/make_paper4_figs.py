"""
Generate 2x PNG technical figures for Paper 4 v0.1:
  - fig1_closedloop_rsi_arch.png: Exogenous-Grounded Closed-Loop RSI + Monotone Safety-Ladder Rollback
  - fig2_paper4_3arm_results.png: 3-Arm x 3-Cycle Empirical Comparison (Gate %, Blind %, OOD PPL Collapse vs Defense)
Strictly obeys design rules:
  - Pure white #FFFFFF background, sharp 0px corners (rx="0")
  - Monochrome-first + surgical muted accents, light-weight main title, pure typographic KPI strip
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import pymupdf

OUT_DIR = Path(r"D:\works\projects\research\llm\combu\combu-dev\docs\figures_paper4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def render_svg_to_png2x(svg: str, stem: str, w: int, h: int) -> Path:
    svg_p = OUT_DIR / f"{stem}.svg"
    html_p = OUT_DIR / f"{stem}.html"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    svg_p.write_text(svg, encoding="utf-8")
    html = (
        f'<!doctype html><html><head><meta charset="utf-8"/><style>'
        f'@page {{ size: {w}px {h}px; margin: 0; }}'
        f'html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; background: #FFFFFF; overflow: hidden; }}'
        f'</style></head><body>{svg}</body></html>'
    )
    html_p.write_text(html, encoding="utf-8")
    subprocess.run(
        [EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_p}", html_p.as_uri()],
        check=True,
    )
    doc = pymupdf.open(pdf_p)
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(png_p))
    doc.close()
    print(f"Rendered {png_p.name} ({pix.width}x{pix.height})")
    return png_p


def make_fig1():
    w, h = 1100, 400
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="42" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="20" fill="#1A1A1A">Closed-Loop Exogenous RSI &amp; Safety-Ladder Rollback</text>
  <!-- Typographic KPI strip -->
  <text x="720" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">BLIND GAIN</text>
  <text x="720" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4A7FD4">+15.0 pp (p=.031)</text>
  <line x1="855" y1="22" x2="855" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="870" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">OOD DRIFT</text>
  <text x="870" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4C9675">+0.15 vs +1.03</text>
  <line x1="988" y1="22" x2="988" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="1002" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">DETACH</text>
  <text x="1002" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#1A1A1A">0.0000</text>
  <line x1="28" y1="64" x2="1072" y2="64" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: Closed-Loop Feedback Cycle -->
  <rect x="28" y="82" width="540" height="296" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">01  Closed-Loop Feedback: Input_n + Output_(n−1) → Output_n</text>
  <text x="552" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">EXOGENOUS GROUNDING</text>
  <line x1="44" y1="116" x2="552" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <rect x="44" y="134" width="152" height="72" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="56" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Frozen P_0 + ΔW_k</text>
  <text x="56" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">Input_n + Output_(n−1)</text>
  <text x="56" y="188" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">Iterative repair (T ≤ 3)</text>

  <line x1="196" y1="170" x2="226" y2="170" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="222,166 228,170 222,174" fill="#1A1A1A"/>

  <rect x="228" y="134" width="152" height="72" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="240" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Exogenous Verifier</text>
  <text x="240" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Hidden unit-test suite</text>
  <text x="240" y="188" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">Non-manipulable (P4-4)</text>

  <line x1="380" y1="170" x2="408" y2="170" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="404,166 410,170 404,174" fill="#1A1A1A"/>

  <rect x="410" y="134" width="142" height="72" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="422" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Verified Buffer</text>
  <text x="422" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Only PASS traces</text>
  <text x="422" y="188" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">23 → 35 → 38 / 60</text>

  <!-- Feedback arrow below -->
  <line x1="304" y1="206" x2="304" y2="236" stroke="#E58343" stroke-width="1.2" stroke-dasharray="4,2"/>
  <line x1="304" y1="236" x2="120" y2="236" stroke="#E58343" stroke-width="1.2" stroke-dasharray="4,2"/>
  <line x1="120" y1="236" x2="120" y2="210" stroke="#E58343" stroke-width="1.2" stroke-dasharray="4,2"/>
  <polygon points="116,214 124,214 120,206" fill="#E58343"/>
  <text x="212" y="252" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">FAIL: error trace fed back into next turn</text>

  <!-- Bottom distillation box -->
  <rect x="44" y="272" width="508" height="86" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="58" y="294" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Modular Bounded Distillation (Candidate ΔW_(k+1))</text>
  <text x="58" y="314" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Base weights θ_0 stay 100% frozen; rank-bounded adapter trained only on verified buffer.</text>
  <text x="58" y="333" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Detaching ΔW_k restores frozen P_0 bit-exactly (max logit diff = 0.00000000, Thm P4-5).</text>

  <!-- Panel 02: Monotone Safety-Ladder Rollback -->
  <rect x="590" y="82" width="482" height="296" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="606" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">02  Monotone Safety-Ladder &amp; Live Rollback</text>
  <text x="1056" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">LEAN P4-1..P4-5</text>
  <line x1="606" y1="116" x2="1056" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <rect x="606" y="134" width="450" height="72" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="620" y="155" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Acceptance Predicate  Accept(k+1) ⟺</text>
  <text x="620" y="174" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Gate(k+1) ≥ Gate(k)   AND   OOD_PPL(k+1) ≤ PPL_0 + τ_max</text>
  <text x="620" y="192" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">Theorem P4-1 &amp; P4-2: Guarantees monotone non-regression &amp; bounded OOD drift</text>

  <!-- Cycle progression ladder -->
  <rect x="606" y="224" width="136" height="64" fill="#EEF6F2" stroke="#4C9675" stroke-width="1" rx="0"/>
  <text x="618" y="244" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Cycle 1: COMMIT</text>
  <text x="618" y="261" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Gate: 35% → 55%</text>
  <text x="618" y="276" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">PPL: 11.12 (+0.06)</text>

  <line x1="742" y1="256" x2="760" y2="256" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="756,252 762,256 756,260" fill="#1A1A1A"/>

  <rect x="762" y="224" width="136" height="64" fill="#EEF6F2" stroke="#4C9675" stroke-width="1" rx="0"/>
  <text x="774" y="244" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Cycle 2: COMMIT</text>
  <text x="774" y="261" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Gate: 55% → 60%</text>
  <text x="774" y="276" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">PPL: 11.21 (+0.15)</text>

  <line x1="898" y1="256" x2="916" y2="256" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="912,252 918,256 912,260" fill="#1A1A1A"/>

  <rect x="918" y="224" width="138" height="64" fill="#F1EEF9" stroke="#7E6BC4" stroke-width="1.2" rx="0"/>
  <text x="930" y="244" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#7E6BC4">Cycle 3: ROLLBACK</text>
  <text x="930" y="261" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Gate held: 60.0%</text>
  <text x="930" y="276" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#7E6BC4">PPL held: 11.21</text>

  <rect x="606" y="304" width="450" height="54" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="620" y="325" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Live Rollback Proof-of-Concept</text>
  <text x="620" y="343" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">Cycle 3 automatically reverted overfitted update, capping OOD drift at +0.151 PPL</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig1_closedloop_rsi_arch", w, h)


def make_fig2():
    w, h = 1100, 380
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="40" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="21" fill="#1A1A1A">Three-Arm × Three-Cycle RSI Evaluation on Frozen Qwen2.5-3B-Instruct</text>
  <line x1="28" y1="54" x2="1072" y2="54" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: Gate Trajectory across Cycles 0..3 -->
  <rect x="28" y="70" width="334" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="42" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">01  Gate Accuracy (n=20)</text>
  <text x="348" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">CYCLES 0–3</text>
  <line x1="42" y1="102" x2="348" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <!-- Plot area: x=72..330, y=135(70%)..290(30%) -> scale 3.875 px per % -->
  <line x1="72" y1="290" x2="334" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="72" y1="135" x2="72" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="66" y="139" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">70%</text>
  <text x="66" y="216" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">50%</text>
  <text x="66" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">30%</text>
  <line x1="72" y1="212.5" x2="334" y2="212.5" stroke="#EFEFEF" stroke-width="1"/>
  <!-- X ticks: k=0 (82), k=1 (164), k=2 (246), k=3 (324) -->
  <text x="82" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k=0</text>
  <text x="164" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k=1</text>
  <text x="246" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k=2</text>
  <text x="324" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k=3</text>
  <!-- Arm 1 (Unverified): 35, 40, 35, 40 -> y: 270.6, 251.2, 270.6, 251.2 -->
  <polyline points="82,270.6 164,251.2 246,270.6 324,251.2" fill="none" stroke="#E58343" stroke-width="2" stroke-dasharray="4,2"/>
  <rect x="321" y="248.2" width="6" height="6" fill="#E58343" rx="0"/>
  <text x="320" y="242" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#E58343">Unverif 40%</text>
  <!-- Arm 2 (STaR): 35, 50, 50, 50 -> y: 270.6, 212.5, 212.5, 212.5 -->
  <polyline points="82,270.6 164,212.5 246,212.5 324,212.5" fill="none" stroke="#636363" stroke-width="2"/>
  <rect x="321" y="209.5" width="6" height="6" fill="#636363" rx="0"/>
  <text x="320" y="204" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">STaR 50%</text>
  <!-- Arm 3 (Closed-Loop RSI): 35, 55, 60, 60 -> y: 270.6, 193.1, 173.7, 173.7 -->
  <polyline points="82,270.6 164,193.1 246,173.7 324,173.7" fill="none" stroke="#4A7FD4" stroke-width="2.4"/>
  <rect x="161" y="190.1" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="243" y="170.7" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="321" y="170.7" width="6" height="6" fill="#7E6BC4" rx="0"/>
  <text x="320" y="164" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#4A7FD4">Closed-Loop 60% (RB)</text>

  <!-- Panel 02: Held-Out Blind Accuracy (n=40) -->
  <rect x="382" y="70" width="334" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="396" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">02  Blind Test Accuracy (n=40)</text>
  <text x="702" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">HELD-OUT EVAL</text>
  <line x1="396" y1="102" x2="702" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="420" y1="290" x2="694" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="420" y1="130" x2="420" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="414" y="135" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">80%</text>
  <text x="414" y="213" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">40%</text>
  <text x="414" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">0%</text>
  <line x1="420" y1="210" x2="694" y2="210" stroke="#EFEFEF" stroke-width="1"/>
  <!-- Scale: 2 px per % (0..80% -> 160 px) -->
  <!-- Base 42.5% -> h=85, y=205 -->
  <rect x="436" y="205" width="46" height="85" fill="#BDBDBD" rx="0"/>
  <text x="459" y="198" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">42.5%</text>
  <text x="459" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Base</text>
  <text x="459" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">k=0</text>
  <!-- Unverified 45.0% -> h=90, y=200 -->
  <rect x="502" y="200" width="46" height="90" fill="#E58343" rx="0"/>
  <text x="525" y="193" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">45.0%</text>
  <text x="525" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Unverif.</text>
  <text x="525" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">p=1.00</text>
  <!-- STaR 57.5% -> h=115, y=175 -->
  <rect x="568" y="175" width="46" height="115" fill="#636363" rx="0"/>
  <text x="591" y="168" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#333333">57.5%</text>
  <text x="591" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">STaR</text>
  <text x="591" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">373 calls</text>
  <!-- Closed-Loop 57.5% -> h=115, y=175 -->
  <rect x="634" y="175" width="46" height="115" fill="#4A7FD4" rx="0"/>
  <text x="657" y="168" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#4A7FD4">57.5%</text>
  <text x="657" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#1A1A1A">CL-RSI</text>
  <text x="657" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#4A7FD4">357 calls</text>

  <!-- Panel 03: OOD Perplexity Drift (+ΔPPL, Lower is Better) -->
  <rect x="736" y="70" width="336" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="750" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">03  OOD Perplexity Drift (↓ Better)</text>
  <text x="1058" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">BASE = 11.06</text>
  <line x1="750" y1="102" x2="1058" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="782" y1="290" x2="1050" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="782" y1="130" x2="782" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="776" y="135" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">+1.2</text>
  <text x="776" y="213" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">+0.6</text>
  <text x="776" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">0.0</text>
  <line x1="782" y1="210" x2="1050" y2="210" stroke="#EFEFEF" stroke-width="1"/>
  <!-- Scale: 160 px / 1.2 = 133.33 px per unit -->
  <!-- Unverified +1.026 -> h=136.8, y=153.2 -->
  <rect x="808" y="153" width="54" height="137" fill="#E58343" rx="0"/>
  <text x="835" y="145" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#E58343">+1.026</text>
  <text x="835" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Unverified</text>
  <text x="835" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#E58343">Collapse</text>
  <!-- STaR +0.353 -> h=47.1, y=242.9 -->
  <rect x="894" y="243" width="54" height="47" fill="#636363" rx="0"/>
  <text x="921" y="235" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#333333">+0.353</text>
  <text x="921" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Open STaR</text>
  <text x="921" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">No RB</text>
  <!-- CL-RSI +0.151 -> h=20.1, y=269.9 -->
  <rect x="980" y="270" width="54" height="20" fill="#4C9675" rx="0"/>
  <text x="1007" y="262" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#4C9675">+0.151</text>
  <text x="1007" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#1A1A1A">CL-RSI</text>
  <text x="1007" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#4C9675">C3 Rollback</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig2_paper4_3arm_results", w, h)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
