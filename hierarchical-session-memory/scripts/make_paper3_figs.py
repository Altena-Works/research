"""
Generate 2x PNG technical figures for Paper 3 v0.1:
  - fig1_2d_photon_hierarchy.png: 2D PHOTON Session-Hierarchical RPER + 2-Bit Belief Revision + Simplex Personality Boundary
  - fig2_paper3_gates.png: Empirical Gates 3A (100% vs 0%), 3B (2-Bit Revision & β Boundary), and 3C (Honest Kill-First Expressivity Wall)
Strictly obeys design rules:
  - Pure white #FFFFFF background, sharp 0px corners (rx="0")
  - Monochrome-first (#FFFFFF / #F5F5F5, #DCDCDC 1px borders, #1A1A1A / #636363 ink) + surgical muted accents
  - Light-weight main titles (Segoe UI Light, weight 300), pure typographic KPI strip, zero filler prose
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import pymupdf

OUT_DIR = Path(r"D:\works\projects\research\llm\combu\combu-dev\docs\figures_paper3")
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
    w, h = 1100, 440
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <!-- Header -->
  <text x="28" y="42" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="22" fill="#1A1A1A">Hierarchical 2D PHOTON-RPER &amp; 2-Bit Non-Monotonic Belief Revision</text>
  <!-- Typographic KPI strip -->
  <text x="720" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">GATE 3A (25 SESS)</text>
  <text x="720" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4A7FD4">100.0%</text>
  <line x1="835" y1="22" x2="835" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="850" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">GATE 3B REVERT</text>
  <text x="850" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#4C9675">100.0%</text>
  <line x1="965" y1="22" x2="965" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="980" y="34" font-family="'Segoe UI', Arial, sans-serif" font-size="11" fill="#636363">DETACH DIFF</text>
  <text x="980" y="50" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="14" fill="#1A1A1A">0.0000</text>
  <line x1="28" y1="64" x2="1072" y2="64" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: 2D PHOTON Session-Hierarchical Routing -->
  <rect x="28" y="82" width="510" height="332" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="44" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">01  Two-Stage 2D PHOTON Session Union</text>
  <text x="522" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">ZERO TRAINING</text>
  <line x1="44" y1="116" x2="522" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <!-- Stage 1 -->
  <rect x="44" y="132" width="210" height="72" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="56" y="152" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">L2 Session Centroids (S=25)</text>
  <text x="56" y="170" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Top-1 session s* = argmax⟨q, c_s⟩</text>
  <text x="56" y="187" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#4A7FD4">Select k₁ = 12 pages inside s*</text>

  <!-- Stage 2 -->
  <rect x="312" y="132" width="210" height="72" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="324" y="152" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Global Flat Fallback</text>
  <text x="324" y="170" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Top-k₂ = 4 across all sessions</text>
  <text x="324" y="187" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">Non-2D affinity bias: −2.0</text>

  <!-- Arrows down to Union -->
  <line x1="149" y1="204" x2="149" y2="236" stroke="#1A1A1A" stroke-width="1.2"/>
  <line x1="417" y1="204" x2="417" y2="236" stroke="#1A1A1A" stroke-width="1.2"/>
  <line x1="149" y1="236" x2="417" y2="236" stroke="#1A1A1A" stroke-width="1.2"/>
  <line x1="283" y1="236" x2="283" y2="254" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="278,250 288,250 283,258" fill="#1A1A1A"/>

  <!-- Union Joint Softmax Box -->
  <rect x="44" y="260" width="478" height="66" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="58" y="281" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12" fill="#1A1A1A">Joint-Softmax Union Retrieval  P_sel = P_2D(k₁) ∪ P_flat(k₂)</text>
  <text x="58" y="300" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Logit(p) = qᵀk_p / √d_k + b_2D(p) − β·1[superseded(p)] − ∞·1[revoked(p)]</text>
  <text x="58" y="316" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4A7FD4">Preserves frozen Qwen2.5-3B KV-head alignment (17,173 tok → 100.0%)</text>

  <!-- Bottom note -->
  <rect x="44" y="342" width="478" height="54" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="58" y="363" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#1A1A1A">Theorem P3-1 (Recall Dominance) &amp; P3-3 (MVCC CAS Commit)</text>
  <text x="58" y="381" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">Union never reduces candidate support; CAS epoch prevents zombie resurrection</text>

  <!-- Panel 02: 2-Bit Non-Monotonic Belief Revision & Gate 3C -->
  <rect x="562" y="82" width="510" height="332" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="578" y="106" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="13" fill="#1A1A1A">02  2-Bit Belief Revision &amp; Bounded Consolidation</text>
  <text x="1056" y="106" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#636363">LEAN P3-1..P3-4</text>
  <line x1="578" y1="116" x2="1056" y2="116" stroke="#E5E5E5" stroke-width="1"/>

  <!-- 3 State Boxes -->
  <rect x="578" y="132" width="148" height="72" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="590" y="152" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">00 : ACTIVE</text>
  <text x="590" y="170" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Logit penalty: 0</text>
  <text x="590" y="187" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#4C9675">Normal recall</text>

  <rect x="742" y="132" width="150" height="72" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="754" y="152" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">01 : SUPERSEDED</text>
  <text x="754" y="170" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Logit penalty: −β</text>
  <text x="754" y="187" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#E58343">Reversible on S10 undo</text>

  <rect x="908" y="132" width="148" height="72" fill="#F5F5F5" stroke="#1A1A1A" stroke-width="1.2" rx="0"/>
  <text x="920" y="152" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">10 : REVOKED</text>
  <text x="920" y="170" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Logit penalty: −∞</text>
  <text x="920" y="187" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">GDPR shred / 0% leak</text>

  <!-- Transition arrows -->
  <line x1="726" y1="162" x2="740" y2="162" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="736,158 742,162 736,166" fill="#1A1A1A"/>
  <line x1="742" y1="176" x2="728" y2="176" stroke="#4C9675" stroke-width="1.2" stroke-dasharray="3,2"/>
  <polygon points="732,172 726,176 732,180" fill="#4C9675"/>
  <line x1="892" y1="168" x2="906" y2="168" stroke="#1A1A1A" stroke-width="1.2"/>
  <polygon points="902,164 908,168 902,172" fill="#1A1A1A"/>

  <!-- Belief revision flow -->
  <rect x="578" y="220" width="478" height="72" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="592" y="240" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Non-Monotonic Revision Cycle (Gate 3B)</text>
  <text x="592" y="259" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">S01 PostgreSQL (00) → S10 SQLite supersedes S01 (01, −β=−6.0) → 100% SQLite</text>
  <text x="592" y="277" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">S30 revokes S10 (10, −∞) → S01 auto-restored (00) → 100% PostgreSQL, 0% leak</text>

  <!-- Simplex Personality Box -->
  <rect x="578" y="308" width="478" height="88" fill="#F1EEF9" stroke="#7E6BC4" stroke-width="1.2" rx="0"/>
  <text x="592" y="329" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#1A1A1A">Final-Layer Simplex Identity  W_id = W_0 + Σ a_c g_c ΔW_c  (Σ a_c g_c ≤ 1)</text>
  <text x="592" y="348" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#333333">Theorem P3-2: Exact 0.0 detach diff &amp; convex norm bound (no inter-layer coupling)</text>
  <text x="592" y="366" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#7E6BC4">Gate 3C Kill-First Finding: Non-degradation PASS (OOD +0.33, GSM8K 53.3%→63.3%),</text>
  <text x="592" y="382" font-family="'Segoe UI', Arial, sans-serif" font-size="10.5" fill="#7E6BC4">but 0-prompt style induction = 0.0% / 20.0% → Final-layer expressivity wall identified</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig1_2d_photon_hierarchy", w, h)


def make_fig2():
    w, h = 1100, 380
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
  <text x="28" y="40" font-family="'Segoe UI Light', Arial, sans-serif" font-weight="300" font-size="21" fill="#1A1A1A">Empirical Gates 3A–3C on Frozen Qwen2.5-3B-Instruct (RTX 4080)</text>
  <line x1="28" y1="54" x2="1072" y2="54" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 01: Gate 3A -->
  <rect x="28" y="70" width="334" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="42" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">01  Gate 3A: 25-Session Recall</text>
  <text x="348" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">17,173 TOK (n=12)</text>
  <line x1="42" y1="102" x2="348" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <!-- Axes -->
  <line x1="66" y1="290" x2="338" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="66" y1="130" x2="66" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="60" y="135" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">100%</text>
  <text x="60" y="213" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">50%</text>
  <text x="60" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">0%</text>
  <line x1="66" y1="210" x2="338" y2="210" stroke="#EFEFEF" stroke-width="1"/>
  <line x1="66" y1="130" x2="338" y2="130" stroke="#EFEFEF" stroke-width="1"/>
  <!-- Bars: 0%, 0%, 100% -->
  <rect x="88" y="288" width="54" height="2" fill="#BDBDBD" rx="0"/>
  <text x="115" y="280" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#636363">0.0%</text>
  <text x="115" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Window</text>
  <text x="115" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">512</text>

  <rect x="174" y="288" width="54" height="2" fill="#BDBDBD" rx="0"/>
  <text x="201" y="280" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11" fill="#636363">0.0%</text>
  <text x="201" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#333333">Flat RPER</text>
  <text x="201" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k=8</text>

  <rect x="260" y="130" width="54" height="160" fill="#4A7FD4" rx="0"/>
  <text x="287" y="122" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="11.5" fill="#4A7FD4">100.0%</text>
  <text x="287" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10" fill="#1A1A1A">2D Union</text>
  <text x="287" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">k1=12∪k2=4</text>

  <!-- Panel 02: Gate 3B -->
  <rect x="382" y="70" width="334" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="396" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">02  Gate 3B: 2-Bit Revision</text>
  <text x="702" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#636363">n=6 TRIALS</text>
  <line x1="396" y1="102" x2="702" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="420" y1="290" x2="694" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="420" y1="130" x2="420" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="414" y="135" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">100%</text>
  <text x="414" y="213" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">50%</text>
  <text x="414" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">0%</text>
  <line x1="420" y1="210" x2="694" y2="210" stroke="#EFEFEF" stroke-width="1"/>
  <line x1="420" y1="130" x2="694" y2="130" stroke="#EFEFEF" stroke-width="1"/>
  <!-- 4 bars: S10 100%, S30 100%, FP(β=6) 0%, Leak 0% -->
  <rect x="434" y="130" width="46" height="160" fill="#4C9675" rx="0"/>
  <text x="457" y="122" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#4C9675">100%</text>
  <text x="457" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">S10</text>
  <text x="457" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">Supersede</text>

  <rect x="500" y="130" width="46" height="160" fill="#4C9675" rx="0"/>
  <text x="523" y="122" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#4C9675">100%</text>
  <text x="523" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">S30</text>
  <text x="523" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">Revert</text>

  <rect x="566" y="288" width="46" height="2" fill="#E58343" rx="0"/>
  <text x="589" y="280" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#E58343">0.0%</text>
  <text x="589" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">FP Rescue</text>
  <text x="589" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">(β=6 JS)</text>

  <rect x="632" y="288" width="46" height="2" fill="#1A1A1A" rx="0"/>
  <text x="655" y="280" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="10.5" fill="#1A1A1A">0.0%</text>
  <text x="655" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Revoked</text>
  <text x="655" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#636363">Leak</text>

  <!-- Panel 03: Gate 3C Kill-First -->
  <rect x="736" y="70" width="336" height="286" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="750" y="92" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="12.5" fill="#1A1A1A">03  Gate 3C: Final-Layer Boundary</text>
  <text x="1058" y="92" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="10" fill="#7E6BC4">KILL-FIRST</text>
  <line x1="750" y1="102" x2="1058" y2="102" stroke="#E5E5E5" stroke-width="1"/>
  <line x1="774" y1="290" x2="1050" y2="290" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="774" y1="130" x2="774" y2="290" stroke="#DCDCDC" stroke-width="1"/>
  <text x="768" y="135" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">100%</text>
  <text x="768" y="213" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">50%</text>
  <text x="768" y="293" text-anchor="end" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">0%</text>
  <line x1="774" y1="210" x2="1050" y2="210" stroke="#EFEFEF" stroke-width="1"/>
  <line x1="774" y1="130" x2="1050" y2="130" stroke="#EFEFEF" stroke-width="1"/>
  <!-- Grouped bars: GSM8K (53.3 -> 63.3) vs Style1 (0 -> 0) vs Style2 (20 -> 20) -->
  <rect x="790" y="205" width="24" height="85" fill="#BDBDBD" rx="0"/>
  <rect x="818" y="189" width="24" height="101" fill="#4C9675" rx="0"/>
  <text x="802" y="198" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">53%</text>
  <text x="830" y="182" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#4C9675">63%</text>
  <text x="816" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">GSM8K</text>
  <text x="816" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#4C9675">Non-Degrad.</text>

  <rect x="886" y="288" width="24" height="2" fill="#BDBDBD" rx="0"/>
  <rect x="914" y="288" width="24" height="2" fill="#E58343" rx="0"/>
  <text x="912" y="280" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#E58343">0% → 0%</text>
  <text x="912" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Style 1</text>
  <text x="912" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#E58343">0-Prompt Fail</text>

  <rect x="980" y="258" width="24" height="32" fill="#BDBDBD" rx="0"/>
  <rect x="1008" y="258" width="24" height="32" fill="#7E6BC4" rx="0"/>
  <text x="1006" y="250" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-weight="600" font-size="9.5" fill="#7E6BC4">20% → 20%</text>
  <text x="1006" y="308" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#333333">Style 2</text>
  <text x="1006" y="321" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="9" fill="#7E6BC4">Unchanged</text>

  <!-- Legend inside Panel 03 -->
  <rect x="786" y="114" width="10" height="10" fill="#BDBDBD" rx="0"/>
  <text x="802" y="123" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">Base</text>
  <rect x="844" y="114" width="10" height="10" fill="#4C9675" rx="0"/>
  <text x="860" y="123" font-family="'Segoe UI', Arial, sans-serif" font-size="9.5" fill="#636363">Active ΔW (Detach diff = 0.0)</text>
</svg>"""
    return render_svg_to_png2x(svg, "fig2_paper3_gates", w, h)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
