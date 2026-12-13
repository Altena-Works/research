"""
Generate 2 additional intuitive technical diagrams (2x PNG) for Paper 5 (Phase-CP + E-CPBC):
  - fig3_shift_invariance_visual.png: Byte-level visual comparison of 1-byte prefix insertion
    (Fixed 24B PixelOmni phase collapse vs E-CPBC iso-information re-sync & UTF-8 guard)
  - fig4_phasecp_unit_circle_and_decoder.png: Phase-CP unit-circle geometry (Theorem P5-1)
    & Cross-Boundary Local Byte Decoder + Concept-Level Speculative Draft
Strictly obeys design rules:
  - Pure white #FFFFFF background, sharp 0px corners (rx="0")
  - Monochrome-first + surgical muted accents, light-weight titles, zero filler prose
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


def make_fig3():
    w, h = 1100, 460
    # Draw byte-stream comparison: Fixed 24B vs E-CPBC Adaptive under 1-byte prefix insertion
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="40" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="20" fill="#1A1A1A">1-Byte Prefix Insertion: Fixed-Frame Phase Collapse vs. E-CPBC Re-Synchronization</text>
  <line x1="28" y1="54" x2="1072" y2="54" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel (a): Fixed 24B Packing (PixelOmni) -->
  <rect x="28" y="70" width="1044" height="174" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="94" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">01  Fixed-Width Byte Packing (PixelOmni: 24B RGB×8)</text>
  <text x="1056" y="94" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#E58343">RE-SYNC: 0.0%  ·  RPER RECALL: 18.8%</text>
  <line x1="44" y1="104" x2="1056" y2="104" stroke="#E5E5E5" stroke-width="1"/>

  <!-- Original stream -->
  <text x="44" y="132" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Original</text>
  <rect x="120" y="114" width="290" height="30" fill="#F5F5F5" stroke="#1A1A1A" stroke-width="1" rx="0"/>
  <text x="265" y="133" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">Frame 0: [def solve(x): return x]</text>
  <rect x="414" y="114" width="290" height="30" fill="#F5F5F5" stroke="#1A1A1A" stroke-width="1" rx="0"/>
  <text x="559" y="133" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">Frame 1: [ * 2 + 1 # 日本語UTF8]</text>
  <rect x="708" y="114" width="290" height="30" fill="#F5F5F5" stroke="#1A1A1A" stroke-width="1" rx="0"/>
  <text x="853" y="133" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">Frame 2: [ 検証データ: 42.0 ... ]</text>

  <!-- Shifted stream (+1 byte 0x20) -->
  <text x="44" y="184" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#E58343">+1 Byte</text>
  <rect x="120" y="166" width="26" height="30" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="133" y="185" text-anchor="middle" font-family="Consolas, monospace" font-weight="700" font-size="10" fill="#E58343">␠</text>
  <rect x="148" y="166" width="262" height="30" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="279" y="185" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="#E58343">Frame 0' (shifted −1B: ...return)</text>
  <rect x="414" y="166" width="290" height="30" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="559" y="185" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="#E58343">Frame 1' (shifted −1B: x * 2 + 1...)</text>
  <rect x="708" y="166" width="290" height="30" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="853" y="185" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="#E58343">Frame 2' (mid-UTF8 cut + shifted!)</text>

  <!-- Misalignment X marks -->
  <line x1="410" y1="146" x2="410" y2="164" stroke="#E58343" stroke-width="1.2" stroke-dasharray="2,2"/>
  <line x1="704" y1="146" x2="704" y2="164" stroke="#E58343" stroke-width="1.2" stroke-dasharray="2,2"/>
  <text x="559" y="224" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#E58343">Every downstream 24B frame shifts by 1 byte → Key Cosine drops to 0.65 → 3D RPER lookup fails</text>

  <!-- Panel (b): Adaptive E-CPBC + Phase-CP -->
  <rect x="28" y="260" width="1044" height="178" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="284" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">02  Adaptive Iso-Information E-CPBC + UTF-8 Continuation Guard (Proposed)</text>
  <text x="1056" y="284" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#4C9675">RE-SYNC: 99.87%  ·  KEY COS: 0.9983  ·  RPER: 64.4%</text>
  <line x1="44" y1="294" x2="1056" y2="294" stroke="#E5E5E5" stroke-width="1"/>

  <!-- Original adaptive patches -->
  <text x="44" y="322" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Original</text>
  <rect x="120" y="304" width="136" height="30" fill="#F5F5F5" stroke="#1A1A1A" stroke-width="1" rx="0"/>
  <text x="188" y="323" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">P0: [def solve]</text>
  <rect x="260" y="304" width="150" height="30" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="335" y="323" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">P1: [(x): return]</text>
  <rect x="414" y="304" width="166" height="30" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="497" y="323" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">P2: [ x * 2 + 1 ]</text>
  <rect x="584" y="304" width="206" height="30" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="687" y="323" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">P3: [# 日本語UTF8]</text>
  <rect x="794" y="304" width="204" height="30" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="896" y="323" text-anchor="middle" font-family="Consolas, monospace" font-size="10.5" fill="#1A1A1A">P4: [ 検証データ: 42]</text>

  <!-- Shifted adaptive patches: absorbs 1B in P0', then EXACT lock from P1 onward! -->
  <text x="44" y="376" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#4C9675">+1 Byte</text>
  <rect x="120" y="358" width="136" height="30" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="188" y="377" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="#E58343">P0': [␠def solve]</text>
  <rect x="260" y="358" width="150" height="30" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.4" rx="0"/>
  <text x="335" y="377" text-anchor="middle" font-family="Consolas, monospace" font-weight="600" font-size="10.5" fill="#1A1A1A">P1: [(x): return]</text>
  <rect x="414" y="358" width="166" height="30" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.4" rx="0"/>
  <text x="497" y="377" text-anchor="middle" font-family="Consolas, monospace" font-weight="600" font-size="10.5" fill="#1A1A1A">P2: [ x * 2 + 1 ]</text>
  <rect x="584" y="358" width="206" height="30" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.4" rx="0"/>
  <text x="687" y="377" text-anchor="middle" font-family="Consolas, monospace" font-weight="600" font-size="10.5" fill="#1A1A1A">P3: [# 日本語UTF8]</text>
  <rect x="794" y="358" width="204" height="30" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.4" rx="0"/>
  <text x="896" y="377" text-anchor="middle" font-family="Consolas, monospace" font-weight="600" font-size="10.5" fill="#1A1A1A">P4: [ 検証データ: 42]</text>

  <!-- Exact sync vertical lines -->
  <line x1="258" y1="336" x2="258" y2="356" stroke="#4C9675" stroke-width="1.6"/>
  <line x1="412" y1="336" x2="412" y2="356" stroke="#4C9675" stroke-width="1.6"/>
  <line x1="582" y1="336" x2="582" y2="356" stroke="#4C9675" stroke-width="1.6"/>
  <line x1="792" y1="336" x2="792" y2="356" stroke="#4C9675" stroke-width="1.6"/>
  <text x="188" y="416" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">Absorbs 1B shift</text>
  <text x="630" y="416" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#4C9675">Exact boundary re-lock from P1 onward · 0x80–0xBF guard prevents mid-UTF8 cuts (0 corruptions)</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig3_shift_invariance_visual", w, h)


def make_fig4():
    w, h = 1100, 420
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="40" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="20" fill="#1A1A1A">Unit-Circle Phase-CP Geometry &amp; Cross-Boundary Speculative Byte Decoding</text>
  <line x1="28" y1="54" x2="1072" y2="54" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: Unit Circle Geometry (Theorem P5-1) -->
  <rect x="28" y="70" width="490" height="328" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="94" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">01  Phase-CP Unit-Circle Ring (Theorem P5-1)</text>
  <text x="502" y="94" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">ZERO VOCAB TABLE</text>
  <line x1="44" y1="104" x2="502" y2="104" stroke="#E5E5E5" stroke-width="1"/>

  <!-- Unit circle centered at (185, 224), r=86 -->
  <line x1="80" y1="224" x2="290" y2="224" stroke="#DCDCDC" stroke-width="1"/>
  <line x1="185" y1="122" x2="185" y2="326" stroke="#DCDCDC" stroke-width="1"/>
  <circle cx="185" cy="224" r="86" fill="none" stroke="#1A1A1A" stroke-width="1.2"/>
  <text x="278" y="218" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">cos θ</text>
  <text x="191" y="132" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">sin θ</text>

  <!-- Vector b1 (30 deg): x=185+74.5=259.5, y=224-43=181 -->
  <line x1="185" y1="224" x2="259.5" y2="181" stroke="#636363" stroke-width="1.5"/>
  <rect x="256.5" y="178" width="6" height="6" fill="#636363" rx="0"/>
  <text x="268" y="180" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">b₁ (θ₁)</text>

  <!-- Vector b1⊗b2 (80 deg): x=185+14.9=200, y=224-84.7=139 -->
  <line x1="185" y1="224" x2="200" y2="139" stroke="#4A7FD4" stroke-width="1.8"/>
  <rect x="197" y="136" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <text x="210" y="142" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">b₁⊗b₂</text>

  <!-- Vector b1⊗b2⊗b3 (145 deg): x=185-70.4=114.6, y=224-49.3=174.7 -->
  <line x1="185" y1="224" x2="114.6" y2="174.7" stroke="#4C9675" stroke-width="2.2"/>
  <rect x="111.6" y="171.7" width="6" height="6" fill="#4C9675" rx="0"/>
  <text x="64" y="170" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#4C9675">b₁⊗b₂⊗b₃</text>

  <!-- Properties box on right side of Panel 01 -->
  <rect x="314" y="128" width="188" height="196" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="326" y="150" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Algebraic Invariants</text>
  <text x="326" y="172" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">1. Strict Unit Norm:</text>
  <text x="326" y="188" font-family="Consolas, monospace" font-size="9.5" fill="#4A7FD4">c² + s² = 1  (∀ len K)</text>
  <text x="326" y="210" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">2. Prefix Cancellation:</text>
  <text x="326" y="226" font-family="Consolas, monospace" font-size="9.5" fill="#4C9675">⟨z⊗u, z⊗v⟩ = ⟨u, v⟩</text>
  <text x="326" y="248" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">3. Memory Footprint:</text>
  <text x="326" y="264" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">256 × R phases (~0.13 MB)</text>
  <text x="326" y="280" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">vs. 4k–128k BPE vocab</text>
  <text x="326" y="308" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#1A1A1A">Lean P5-1: 0 axioms</text>

  <text x="273" y="368" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">Arbitrary-length variable patches fold on S¹ without kurtosis explosion</text>

  <!-- Panel 02: Cross-Boundary Local Byte Decoder + Speculative Verification -->
  <rect x="538" y="70" width="534" height="328" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="554" y="94" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">02  Cross-Boundary Local Decoder &amp; Speculative Draft</text>
  <text x="1056" y="94" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">4.22× VS BYTE</text>
  <line x1="554" y1="104" x2="1056" y2="104" stroke="#E5E5E5" stroke-width="1"/>

  <!-- Two inputs -->
  <rect x="554" y="122" width="232" height="58" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="566" y="142" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Prev Patch Tail (W_prev = 6B)</text>
  <text x="566" y="160" font-family="Consolas, monospace" font-size="9.5" fill="#E58343">[t−6, t−5, ..., t−1] → fixes 1st-byte tax</text>

  <rect x="812" y="122" width="244" height="58" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="824" y="142" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Concept Vector h_m (Backbone)</text>
  <text x="824" y="160" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">1 backbone step / 5.14 UTF-8 bytes</text>

  <!-- Arrows down -->
  <line x1="670" y1="180" x2="670" y2="210" stroke="#1A1A1A" stroke-width="1.2"/>
  <line x1="934" y1="180" x2="934" y2="210" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="666,206 674,206 670,214" fill="#1A1A1A"/>
  <polygon points="930,206 938,206 934,214" fill="#1A1A1A"/>

  <!-- Parallel Draft + Local AR Verification -->
  <rect x="554" y="216" width="232" height="72" fill="#F1EEF9" stroke="#7E6BC4" stroke-width="1.2" rx="0"/>
  <text x="566" y="237" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Parallel Speculative Draft</text>
  <text x="566" y="255" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">1-pass linear emits up to L_max</text>
  <text x="566" y="272" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#7E6BC4">bytes + EOP token in parallel</text>

  <line x1="786" y1="252" x2="810" y2="252" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="806,248 812,252 806,256" fill="#1A1A1A"/>

  <rect x="812" y="216" width="244" height="72" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="824" y="237" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">1-Layer Local AR Verifier</text>
  <text x="824" y="255" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">Batched GRU verifies all draft bytes</text>
  <text x="824" y="272" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">Strict UTF-8 mask → 0.0% corruption</text>

  <!-- Result bar -->
  <rect x="554" y="306" width="502" height="74" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="568" y="328" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Measured Impact of Cross-Boundary Context (Gate E0 → Gate E1)</text>
  <text x="568" y="348" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333">English BPB: 4.19 → 2.58 (matches BPE 2.55 at 2.34× compression)</text>
  <text x="568" y="366" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">Japanese BPB: 3.78 → 2.25 (−1.87 BPB vs PixelOmni 4.13) · 5.89 B/concept</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig4_phasecp_unit_circle_and_decoder", w, h)


if __name__ == "__main__":
    make_fig3()
    make_fig4()
