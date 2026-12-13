"""
Generate 2x PNG technical figures for Paper 5 v0.1:
  - fig1_phasecp_ecpbc_arch.png: Phase-CP Unit-Circle Encoding + E-CPBC Iso-Information Patcher + Cross-Boundary Decoder
  - fig2_paper5_gate_e1_results.png: 3-Seed Gate E1 Results (3-Domain BPB, Compression, & 1-Byte Shifted 3D RPER Recall)
Strictly obeys design rules:
  - Pure white #FFFFFF background, sharp 0px corners (rx="0")
  - Monochrome-first + surgical muted accents, light-weight main title, pure typographic KPI strip
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import pymupdf

OUT_DIR = Path(r"D:\works\projects\research\llm\combu\combu-dev\docs\figures_paper5")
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
    w, h = 1100, 390
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="42" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="20" fill="#1A1A1A">Phase-CP &amp; E-CPBC: Shift-Invariant Tokenizer-Free Representation</text>
  <!-- KPI strip -->
  <text x="720" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">1B RESYNC</text>
  <text x="720" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4A7FD4">99.87%</text>
  <line x1="825" y1="22" x2="825" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="840" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">RPER SHIFT</text>
  <text x="840" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4C9675">64.4% (3.4×)</text>
  <line x1="965" y1="22" x2="965" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="980" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">UTF-8 SPLIT</text>
  <text x="980" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#1A1A1A">0 (0.0%)</text>
  <line x1="28" y1="64" x2="1072" y2="64" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: E-CPBC + Phase-CP Pipeline -->
  <rect x="28" y="82" width="600" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">01  Iso-Information E-CPBC Patching &amp; Phase-CP Encoding</text>
  <text x="612" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">LEAN P5-1..P5-4</text>
  <line x1="44" y1="116" x2="612" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <rect x="44" y="134" width="166" height="74" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="56" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Raw UTF-8 Stream</text>
  <text x="56" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">Local P_loc (stop_grad)</text>
  <text x="56" y="189" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">Surprisal I_t (bits)</text>

  <line x1="210" y1="171" x2="234" y2="171" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="230,167 236,171 230,175" fill="#1A1A1A"/>

  <rect x="236" y="134" width="176" height="74" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="248" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">E-CPBC Patcher</text>
  <text x="248" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Σ I_t ≥ B_bits (M·B ≤ H)</text>
  <text x="248" y="189" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">0x80–0xBF guard + Flush</text>

  <line x1="412" y1="171" x2="436" y2="171" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="432,167 438,171 432,175" fill="#1A1A1A"/>

  <rect x="438" y="134" width="174" height="74" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="450" y="154" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Phase-CP Encoder</text>
  <text x="450" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Unit-circle (cos θ, sin θ)</text>
  <text x="450" y="189" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">Norm ≡ 1 (no vocab table)</text>

  <rect x="44" y="226" width="568" height="124" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="58" y="248" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Cross-Boundary Local Byte Decoder + Speculative Draft</text>
  <text x="58" y="268" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">1. Concept backbone processes 4.5–5.9 Bytes/step (2.3–2.6× fewer steps than BPE).</text>
  <text x="58" y="287" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">2. Local 1-layer GRU receives previous patch tail bytes (W_prev=6) + concept vector h_m,</text>
  <text x="58" y="305" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">   eliminating the Blind First-Byte Tax (−1.51 to −1.87 BPB vs PixelOmni).</text>
  <text x="58" y="324" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#4A7FD4">3. Parallel speculative draft verified by local AR runs 4.22× faster than Byte-Level.</text>

  <!-- Panel 02: Why Shift-Invariance Matters for 4D RPER -->
  <rect x="648" y="82" width="424" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="664" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">02  4D RPER Coupling: 1-Byte Shift Test</text>
  <text x="1056" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">FIXED VS ADAPTIVE</text>
  <line x1="664" y1="116" x2="1056" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <rect x="664" y="134" width="392" height="96" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="678" y="155" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Fixed 24-Byte Packing (PixelOmni)</text>
  <text x="678" y="175" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Insert 1 prefix byte → ALL downstream 24B frames shift.</text>
  <text x="678" y="194" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#E58343">Boundary Re-Sync: 0.0%  |  Key Cos: 0.65</text>
  <text x="678" y="213" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#E58343">3D RPER Top-1 Recall collapses to 18.8%</text>

  <rect x="664" y="246" width="392" height="104" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="678" y="267" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Adaptive E-CPBC + Phase-CP (Proposed)</text>
  <text x="678" y="287" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Entropy boundaries re-lock within 1–2 patches.</text>
  <text x="678" y="306" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#4C9675">Boundary Re-Sync: 99.87%  |  Key Cos: 0.9983</text>
  <text x="678" y="325" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#4C9675">3D RPER Top-1 Recall preserved at 64.4% (3.43×)</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig1_phasecp_ecpbc_arch", w, h)


def make_fig2():
    w, h = 1100, 380
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="40" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="20" fill="#1A1A1A">Gate E1 (3 Seeds × 2,000 Steps): 3-Domain BPB, Compression &amp; 1B Shift Recall</text>
  <line x1="28" y1="54" x2="1072" y2="54" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: 3-Domain Lossless BPB (Lower is Better) -->
  <rect x="28" y="70" width="464" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="42" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">01  3-Domain Lossless BPB (↓ Lower is Better)</text>
  <text x="478" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">3 SEEDS (6.4–6.7M)</text>
  <line x1="42" y1="102" x2="478" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <!-- Legend -->
  <rect x="48" y="110" width="9" height="9" fill="#E58343" rx="0"/><text x="61" y="118" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#333">PixelOmni</text>
  <rect x="132" y="110" width="9" height="9" fill="#BDBDBD" rx="0"/><text x="145" y="118" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#333">Byte</text>
  <rect x="190" y="110" width="9" height="9" fill="#636363" rx="0"/><text x="203" y="118" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#333">BPE (4k)</text>
  <rect x="270" y="110" width="9" height="9" fill="#4A7FD4" rx="0"/><text x="283" y="118" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9" fill="#4A7FD4">Phase-CP+E-CPBC</text>

  <!-- Axes: y=135(5.0 BPB)..295(0.0 BPB) -> 32 px per BPB -->
  <line x1="64" y1="295" x2="474" y2="295" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="64" y1="135" x2="64" y2="295" stroke="#DCDCDC" stroke-width="1"/>
  <text x="58" y="139" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">5.0</text>
  <text x="58" y="218" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">2.5</text>
  <text x="58" y="298" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">0.0</text>
  <line x1="64" y1="215" x2="474" y2="215" stroke="#EFEFEF" stroke-width="1"/>

  <!-- EN: Pix 4.09 (h=131), Byte 2.71 (h=87), BPE 2.55 (h=82), ECPBC 2.58 (h=83) -->
  <rect x="80" y="164" width="22" height="131" fill="#E58343" rx="0"/>
  <rect x="105" y="208" width="22" height="87" fill="#BDBDBD" rx="0"/>
  <rect x="130" y="213" width="22" height="82" fill="#636363" rx="0"/>
  <rect x="155" y="212" width="22" height="83" fill="#4A7FD4" rx="0"/>
  <text x="91" y="158" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#E58343">4.09</text>
  <text x="166" y="206" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="8.5" fill="#4A7FD4">2.58</text>
  <text x="128" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#1A1A1A">English</text>
  <text x="128" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#4A7FD4">5.00 B/concept</text>

  <!-- JA: Pix 4.13 (h=132), Byte 2.55 (h=82), BPE 1.74 (h=56), ECPBC 2.25 (h=72) -->
  <rect x="218" y="163" width="22" height="132" fill="#E58343" rx="0"/>
  <rect x="243" y="213" width="22" height="82" fill="#BDBDBD" rx="0"/>
  <rect x="268" y="239" width="22" height="56" fill="#636363" rx="0"/>
  <rect x="293" y="223" width="22" height="72" fill="#4A7FD4" rx="0"/>
  <text x="229" y="157" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#E58343">4.13</text>
  <text x="304" y="217" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="8.5" fill="#4A7FD4">2.25</text>
  <text x="266" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#1A1A1A">Japanese UTF-8</text>
  <text x="266" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#4A7FD4">5.89 B/concept</text>

  <!-- CODE: Pix 4.41 (h=141), Byte 3.21 (h=103), BPE 3.16 (h=101), ECPBC 3.27 (h=105) -->
  <rect x="356" y="154" width="22" height="141" fill="#E58343" rx="0"/>
  <rect x="381" y="192" width="22" height="103" fill="#BDBDBD" rx="0"/>
  <rect x="406" y="194" width="22" height="101" fill="#636363" rx="0"/>
  <rect x="431" y="190" width="22" height="105" fill="#4A7FD4" rx="0"/>
  <text x="367" y="148" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#E58343">4.41</text>
  <text x="442" y="184" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="8.5" fill="#4A7FD4">3.27</text>
  <text x="404" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#1A1A1A">Python Code</text>
  <text x="404" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#4A7FD4">4.53 B/concept</text>

  <!-- Panel 02: 1-Byte Prefix Shift & 3D RPER Recall -->
  <rect x="510" y="70" width="276" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="524" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">02  1-Byte Shift &amp; RPER Recall</text>
  <line x1="524" y1="102" x2="772" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="548" y1="295" x2="768" y2="295" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="548" y1="135" x2="548" y2="295" stroke="#DCDCDC" stroke-width="1"/>
  <text x="542" y="139" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">100%</text>
  <text x="542" y="218" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">50%</text>
  <text x="542" y="298" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">0%</text>
  <!-- Group 1: Boundary Resync (0.0 vs 99.87) -->
  <rect x="572" y="293" width="28" height="2" fill="#E58343" rx="0"/>
  <rect x="604" y="135" width="28" height="160" fill="#4A7FD4" rx="0"/>
  <text x="586" y="286" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#E58343">0%</text>
  <text x="618" y="128" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#4A7FD4">99.9%</text>
  <text x="602" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333">Boundary</text>
  <text x="602" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#636363">Re-Sync</text>
  <!-- Group 2: 3D RPER Top-1 Recall (18.8 vs 64.4) — consistent #4A7FD4 for E-CPBC! -->
  <rect x="676" y="265" width="28" height="30" fill="#E58343" rx="0"/>
  <rect x="708" y="192" width="28" height="103" fill="#4A7FD4" rx="0"/>
  <text x="690" y="258" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#E58343">18.8%</text>
  <text x="722" y="185" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#4A7FD4">64.4%</text>
  <text x="706" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333">3D RPER</text>
  <text x="706" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#4A7FD4">Top-1 (3.4×)</text>

  <!-- Panel 03: Compression vs Sequence Length -->
  <rect x="804" y="70" width="268" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="818" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">03  Bytes / Step (↑ Compress)</text>
  <line x1="818" y1="102" x2="1058" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="842" y1="295" x2="1054" y2="295" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="842" y1="135" x2="842" y2="295" stroke="#DCDCDC" stroke-width="1"/>
  <text x="836" y="139" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">6.0</text>
  <text x="836" y="218" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">3.0</text>
  <text x="836" y="298" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">0.0</text>
  <!-- Scale: 160/6 = 26.67 px per byte -->
  <!-- Byte 1.0 -> 27px -->
  <rect x="862" y="268" width="44" height="27" fill="#BDBDBD" rx="0"/>
  <text x="884" y="261" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">1.00</text>
  <text x="884" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333">Byte</text>
  <!-- BPE 2.13 avg -> 57px -->
  <rect x="926" y="238" width="44" height="57" fill="#636363" rx="0"/>
  <text x="948" y="231" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333">2.13</text>
  <text x="948" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333">BPE 4k</text>
  <!-- E-CPBC 5.14 avg (5.00/5.89/4.53) -> 137px -->
  <rect x="990" y="158" width="44" height="137" fill="#4A7FD4" rx="0"/>
  <text x="1012" y="151" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#4A7FD4">5.14</text>
  <text x="1012" y="313" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#1A1A1A">E-CPBC</text>
  <text x="1012" y="326" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="8.5" fill="#4A7FD4">2.4× vs BPE</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig2_paper5_gate_e1_results", w, h)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
