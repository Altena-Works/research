"""Generate publication-grade SVG + 2x PNG figures for FourD v0.1.
Design: Pure white #FFFFFF, sharp 0px corners (rx=0), monochrome-first with surgical low-saturation accents,
light-weight main titles (font-weight=300), pure typographic KPI strips (no card chrome), zero filler prose.
"""
import json, math, os, pathlib
import pymupdf as fitz

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "'Segoe UI', 'Noto Sans JP', Arial, sans-serif"

def render_svg_and_png(name: str, svg: str):
    svg_path = OUT_DIR / f"{name}.svg"
    png_path = OUT_DIR / f"{name}.png"
    svg_path.write_text(svg, encoding="utf-8")
    doc = fitz.open(str(svg_path))
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(png_path))
    doc.close()
    print(f"[OK] {svg_path.name} + {png_path.name} ({pix.width}x{pix.height})")

def make_fig1():
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="470" viewBox="0 0 1080 470">
  <rect width="1080" height="470" fill="#FFFFFF"/>
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A1A1A"/>
    </marker>
    <marker id="arr_blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4A7FD4"/>
    </marker>
  </defs>

  <!-- Title & Pure Typographic KPI Strip -->
  <text x="36" y="44" font-family="{FONT}" font-size="22" font-weight="300" fill="#1A1A1A">FourD Unified Architecture</text>
  <line x1="36" y1="62" x2="1044" y2="62" stroke="#DCDCDC" stroke-width="1"/>

  <text x="615" y="34" font-family="{FONT}" font-size="11" font-weight="400" fill="#636363">PARAMS</text>
  <text x="615" y="51" font-family="{FONT}" font-size="14" font-weight="600" fill="#1A1A1A">58.5M (&lt; TF)</text>
  <line x1="715" y1="22" x2="715" y2="54" stroke="#DCDCDC" stroke-width="1"/>
  <text x="730" y="34" font-family="{FONT}" font-size="11" font-weight="400" fill="#636363">O(1) STATE</text>
  <text x="730" y="51" font-family="{FONT}" font-size="14" font-weight="600" fill="#4A7FD4">160 KB/layer</text>
  <line x1="835" y1="22" x2="835" y2="54" stroke="#DCDCDC" stroke-width="1"/>
  <text x="850" y="34" font-family="{FONT}" font-size="11" font-weight="400" fill="#636363">128k MEMORY</text>
  <text x="850" y="51" font-family="{FONT}" font-size="14" font-weight="600" fill="#4C9675">324 us (80.2x)</text>
  <line x1="960" y1="22" x2="960" y2="54" stroke="#DCDCDC" stroke-width="1"/>
  <text x="975" y="34" font-family="{FONT}" font-size="11" font-weight="400" fill="#636363">DETACH</text>
  <text x="975" y="51" font-family="{FONT}" font-size="14" font-weight="600" fill="#1A1A1A">0.00e+00</text>

  <!-- 01 E-CPBC Byte Encoder -->
  <rect x="36" y="92" width="218" height="248" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>
  <text x="50" y="114" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="68" y="114" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1A1A1A">E-CPBC Encoder</text>
  <text x="242" y="114" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">ZERO BPE</text>
  <line x1="50" y1="124" x2="242" y2="124" stroke="#DCDCDC" stroke-width="1"/>

  <rect x="52" y="140" width="186" height="44" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="145" y="159" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Raw UTF-8 Byte Stream</text>
  <text x="145" y="175" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">Content-defined 3-8 B patches</text>

  <line x1="145" y1="184" x2="145" y2="206" stroke="#1A1A1A" stroke-width="1.2" marker-end="url(#arr)"/>

  <rect x="52" y="210" width="186" height="58" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1"/>
  <text x="145" y="230" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Hybrid SU(2) + MeanPool</text>
  <text x="145" y="246" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#4A7FD4">Non-Abelian Unit Quaternions</text>
  <text x="145" y="260" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">5.70 GB/s (sm_89) | 98.3% resync</text>

  <rect x="52" y="284" width="186" height="40" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="145" y="302" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#1A1A1A">Exact Byte-Order Preservation</text>
  <text x="145" y="316" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">Norm err 3.58e-7 | 0 vocab softmax</text>

  <!-- Arrow 01 -> 02 -->
  <line x1="254" y1="238" x2="282" y2="238" stroke="#1A1A1A" stroke-width="1.4" marker-end="url(#arr)"/>

  <!-- 02 O(1) Prime-Log Complex SSM Backbone -->
  <rect x="286" y="92" width="268" height="248" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>
  <text x="300" y="114" font-family="{FONT}" font-size="11" font-weight="600" fill="#E58343">02</text>
  <text x="320" y="114" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Prime-Log Complex SSM</text>
  <text x="542" y="114" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">O(1) STATE</text>
  <line x1="300" y1="124" x2="542" y2="124" stroke="#DCDCDC" stroke-width="1"/>

  <rect x="302" y="140" width="236" height="62" fill="#FDF1E8" stroke="#E58343" stroke-width="1"/>
  <text x="420" y="160" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Sub-Nyquist Complex Rotation</text>
  <text x="420" y="177" text-anchor="middle" font-family="{FONT}" font-size="8.8" fill="#1A1A1A">S_t = gamma * exp(i * 0.15 ln p_h) S_{{t-1}} + k_t v_t^T</text>
  <text x="420" y="193" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">51.9x Resonance Gap | Unconditional (FTA+GS)</text>

  <rect x="302" y="216" width="236" height="46" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="420" y="235" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">3:1 Hybrid Interleave (8 SSM + 3 Attn)</text>
  <text x="420" y="251" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">8.1-9.5 us/layer | 2.09e-8 FP64 parity</text>

  <rect x="302" y="276" width="236" height="48" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="420" y="295" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Zero-KV Growth Across 4x+ Context</text>
  <text x="420" y="311" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">160 KB/layer (1.25 MB total for 8 layers)</text>

  <!-- Arrow 02 -> 03 -->
  <line x1="554" y1="238" x2="582" y2="238" stroke="#1A1A1A" stroke-width="1.4" marker-end="url(#arr)"/>

  <!-- 03 2D-RPER Sparse Global Memory -->
  <rect x="586" y="92" width="222" height="248" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>
  <text x="600" y="114" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">03</text>
  <text x="618" y="114" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1A1A1A">2D-RPER Memory</text>
  <text x="796" y="114" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">128k O(1)</text>
  <line x1="600" y1="124" x2="796" y2="124" stroke="#DCDCDC" stroke-width="1"/>

  <rect x="602" y="140" width="190" height="58" fill="#EEF6F2" stroke="#4C9675" stroke-width="1"/>
  <text x="697" y="160" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Min/Max Block Envelopes</text>
  <text x="697" y="176" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#4C9675">2-Bit Provenance: Active/Sup/Rev</text>
  <text x="697" y="191" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">Revoked = -inf (0% leak)</text>

  <rect x="602" y="212" width="190" height="52" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="697" y="232" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Fixed 1,056-Token Budget</text>
  <text x="697" y="248" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">Sink(32) + Loc(512) + Top16x32</text>

  <rect x="602" y="278" width="190" height="46" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="697" y="297" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">108.4x Faster @ 128k</text>
  <text x="697" y="313" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">244.8 us vs 26,532.3 us Full</text>

  <!-- Arrow 03 -> 04 -->
  <line x1="808" y1="238" x2="836" y2="238" stroke="#1A1A1A" stroke-width="1.4" marker-end="url(#arr)"/>

  <!-- 04 Prompt-0 Reversible Control & Byte Decoder -->
  <rect x="840" y="92" width="204" height="248" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1"/>
  <text x="854" y="114" font-family="{FONT}" font-size="11" font-weight="600" fill="#7E6BC4">04</text>
  <text x="872" y="114" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1A1A1A">Prompt-0 Gate</text>
  <text x="1032" y="114" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">DETACHABLE</text>
  <line x1="854" y1="124" x2="1032" y2="124" stroke="#DCDCDC" stroke-width="1"/>

  <rect x="856" y="140" width="172" height="58" fill="#F1EEF9" stroke="#7E6BC4" stroke-width="1"/>
  <text x="942" y="160" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Nullspace Gated LoRA</text>
  <text x="942" y="176" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#7E6BC4">8 KB Latched Internal Gate</text>
  <text x="942" y="191" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">36L Detach = 0.00000000</text>

  <rect x="856" y="212" width="172" height="52" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="942" y="232" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Local Byte Decoder</text>
  <text x="942" y="248" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">257-way UTF-8 Output Head</text>

  <rect x="856" y="278" width="172" height="46" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>
  <text x="942" y="297" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Pure-Rust + CUDA sm_89</text>
  <text x="942" y="313" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#636363">Zero Python | 86.8 tok/s (3B)</text>

  <!-- Bottom Formal Verification Strip -->
  <rect x="36" y="362" width="1008" height="76" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" stroke-dasharray="4,3"/>
  <text x="52" y="384" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">LEAN 4.36.0 MACHINE-CHECKED INVARIANTS (FourD_Unified_Proofs.lean — 0 sorry, 0 custom axioms, zero Mathlib)</text>
  <line x1="52" y1="394" x2="1028" y2="394" stroke="#EEEEEE" stroke-width="1"/>
  <text x="52" y="416" font-family="{FONT}" font-size="9.6" fill="#1A1A1A"><tspan font-weight="600" fill="#4A7FD4">Thm 1:</tspan> primePowerProd_eq_imp_exps_eq</text>
  <text x="292" y="416" font-family="{FONT}" font-size="9.6" fill="#1A1A1A"><tspan font-weight="600" fill="#E58343">Thm 2:</tspan> complex_ssm_recurrent_eq_parallel</text>
  <text x="566" y="416" font-family="{FONT}" font-size="9.6" fill="#1A1A1A"><tspan font-weight="600" fill="#4C9675">Thm 3:</tspan> rper_coord_envelope_sound &amp; zero_leak</text>
  <text x="822" y="416" font-family="{FONT}" font-size="9.6" fill="#1A1A1A"><tspan font-weight="600" fill="#7E6BC4">Thm 4:</tspan> nullspace_lora_exact_detach_*</text>
</svg>'''
    render_svg_and_png("fig1_fourd_architecture", svg)

def make_fig3():
    # Log-scale latency sweep (4k to 128k) + E2E sequence-mixing/memory path speedup
    ctx = [4096, 8192, 16384, 32768, 65536, 131072]
    labels = ["4k", "8k", "16k", "32k", "64k", "128k"]
    full_us = [669.1, 1214.2, 2351.7, 4814.5, 10732.8, 26532.3]
    rper_us = [264.2, 218.2, 228.0, 224.8, 229.3, 244.8]
    e2e_us = [324.0]  # 8L SSM (68.7) + 128k 2D-RPER (255.3)

    # Left panel: x in [90, 560], y in [105, 365] (log10(us) from 2.0 (100 us) to 4.6 (40,000 us))
    def sx(i): return 115 + i * 82
    def sy(val):
        lv = math.log10(val)
        return 365 - (lv - 2.0) / (4.6 - 2.0) * 255

    pts_full = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(full_us))
    pts_rper = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(rper_us))

    grid_lines = []
    for v, lab in [(100, "100 us"), (300, "300 us"), (1000, "1 ms"), (3000, "3 ms"), (10000, "10 ms"), (30000, "30 ms")]:
        y = sy(v)
        grid_lines.append(f'<line x1="90" y1="{y:.1f}" x2="555" y2="{y:.1f}" stroke="#EEEEEE" stroke-width="1"/>')
        grid_lines.append(f'<text x="82" y="{y+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">{lab}</text>')

    x_ticks = []
    for i, lab in enumerate(labels):
        x = sx(i)
        x_ticks.append(f'<text x="{x:.1f}" y="384" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#1A1A1A">{lab}</text>')

    dots_full = []
    dots_rper = []
    for i in range(len(ctx)):
        x = sx(i)
        yf, yr = sy(full_us[i]), sy(rper_us[i])
        dots_full.append(f'<rect x="{x-3.5:.1f}" y="{yf-3.5:.1f}" width="7" height="7" fill="#636363"/>')
        dots_rper.append(f'<rect x="{x-3.5:.1f}" y="{yr-3.5:.1f}" width="7" height="7" fill="#4A7FD4"/>')

    # Right panel: E2E 128k Breakdown Bars (horizontal bars)
    bars = [
        ("Full Attn (128k)", 26532.3, "#9A9A9A", "26,532 us (1.0x)"),
        ("FourD E2E Mix+Mem", 324.0, "#4A7FD4", "324.0 us (81.9x)"),
        ("  2D-RPER (128k)", 255.3, "#4C9675", "255.3 us (103.9x)"),
        ("  8L Prime-Log SSM", 68.7, "#E58343", "68.7 us (1.25 MB)"),
        ("  E-CPBC SU(2) Enc", 6.7, "#7E6BC4", "6.7 us (5.70 GB/s)"),
    ]
    bar_svg = []
    for idx, (lbl, us, col, txt) in enumerate(bars):
        by = 132 + idx * 46
        # log width mapping [1..30000] -> [20..240]
        bw = max(14.0, (math.log10(max(1.0, us)) / math.log10(30000.0)) * 230.0)
        bar_svg.append(f'<text x="615" y="{by+14}" font-family="{FONT}" font-size="10.5" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        bar_svg.append(f'<rect x="748" y="{by}" width="{bw:.1f}" height="20" fill="{col}"/>')
        bar_svg.append(f'<text x="{748+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{txt}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="430" viewBox="0 0 1080 430">
  <rect width="1080" height="430" fill="#FFFFFF"/>
  <text x="36" y="42" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">Pure-Rust + CUDA sm_89 Memory Latency (RTX 4080)</text>
  <line x1="36" y1="58" x2="1044" y2="58" stroke="#DCDCDC" stroke-width="1"/>

  <text x="730" y="34" font-family="{FONT}" font-size="10" fill="#636363">128k RPER</text>
  <text x="730" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">108.4x</text>
  <line x1="798" y1="22" x2="798" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="812" y="34" font-family="{FONT}" font-size="10" fill="#636363">E2E MIX+MEM</text>
  <text x="812" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">81.9x</text>
  <line x1="905" y1="22" x2="905" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="920" y="34" font-family="{FONT}" font-size="10" fill="#636363">36L 3B DETACH</text>
  <text x="920" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#1A1A1A">0.00000000</text>

  <!-- Panel 01 -->
  <text x="36" y="86" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="86" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Context Scaling Sweep (4k - 128k, Log Scale)</text>
  <text x="555" y="86" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">SINGLE-BATCH DECODE</text>
  {"".join(grid_lines)}
  <line x1="90" y1="105" x2="90" y2="365" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="90" y1="365" x2="555" y2="365" stroke="#1A1A1A" stroke-width="1"/>
  <polyline points="{pts_full}" fill="none" stroke="#636363" stroke-width="2" stroke-dasharray="5,3"/>
  <polyline points="{pts_rper}" fill="none" stroke="#4A7FD4" stroke-width="2.5"/>
  {"".join(dots_full)}
  {"".join(dots_rper)}
  {"".join(x_ticks)}
  <!-- Legend -->
  <rect x="115" y="114" width="12" height="2" fill="#636363"/>
  <text x="133" y="119" font-family="{FONT}" font-size="10.5" fill="#636363">Full Attention O(T)</text>
  <rect x="265" y="114" width="12" height="3" fill="#4A7FD4"/>
  <text x="283" y="119" font-family="{FONT}" font-size="10.5" font-weight="600" fill="#4A7FD4">FourD 2D-RPER O(1) (218-264 us flat)</text>
  <text x="525" y="{sy(26532.3)-10:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="600" fill="#636363">26.5 ms</text>
  <text x="525" y="{sy(244.8)-10:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" font-weight="600" fill="#4A7FD4">244.8 us (108.4x)</text>

  <!-- Vertical Divider -->
  <line x1="585" y1="74" x2="585" y2="395" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 02 -->
  <text x="615" y="86" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="635" y="86" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">128k E2E Component Breakdown (Log Bar)</text>
  <text x="1044" y="86" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">FFN GEMMS EXCLUDED</text>
  {"".join(bar_svg)}
  <text x="615" y="384" font-family="{FONT}" font-size="9.5" fill="#636363">Scope: Sequence-mixing + memory kernels only (8L SSM + 128k 2D-RPER vs 128k Full Attn).</text>
</svg>'''
    render_svg_and_png("fig3_fourd_cuda_speedup", svg)

def make_fig2():
    # Panel 01: 3-Seed BPB Comparison (Iso-Bytes EN 1x, EN 4x, Iso-Clock 90s EN 4x)
    # Panel 02: Frequency Ablation & Low-Order Diophantine Resonance Gap (51.9x)
    groups = [
        ("Iso-Bytes EN 1x", 2.3580, 0.0373, 2.3317, 2.0335, 0.0063),
        ("Iso-Bytes EN 4x", 2.3627, 0.0347, 2.3211, 2.0288, 0.0065),
        ("Iso-Clock 90s 4x", 2.3523, 0.0375, 2.3211, 2.2169, 0.0056),
    ]
    # y in [1.90, 2.50] -> [355, 115]
    def sy(v): return 355 - (v - 1.90) / (2.50 - 1.90) * 240

    grid = []
    for v in [1.90, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50]:
        y = sy(v)
        grid.append(f'<line x1="82" y1="{y:.1f}" x2="555" y2="{y:.1f}" stroke="#EEEEEE" stroke-width="1"/>')
        grid.append(f'<text x="74" y="{y+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">{v:.2f}</text>')

    bars_p1 = []
    for gi, (lbl, tfm, tfs, tf16, fdm, fds) in enumerate(groups):
        gx = 112 + gi * 150
        # TF-4k bar
        y1 = sy(tfm)
        bars_p1.append(f'<rect x="{gx}" y="{y1:.1f}" width="32" height="{355-y1:.1f}" fill="#B8B8B8"/>')
        # error bar TF-4k
        ye1, ye2 = sy(tfm + tfs), sy(tfm - tfs)
        bars_p1.append(f'<line x1="{gx+16}" y1="{ye1:.1f}" x2="{gx+16}" y2="{ye2:.1f}" stroke="#1A1A1A" stroke-width="1.2"/>')
        bars_p1.append(f'<text x="{gx+16}" y="{ye1-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" fill="#636363">{tfm:.2f}</text>')
        # TF-16k bar
        y2 = sy(tf16)
        bars_p1.append(f'<rect x="{gx+36}" y="{y2:.1f}" width="32" height="{355-y2:.1f}" fill="#7A7A7A"/>')
        bars_p1.append(f'<text x="{gx+52}" y="{y2-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" fill="#636363">{tf16:.2f}</text>')
        # FourD bar
        y3 = sy(fdm)
        bars_p1.append(f'<rect x="{gx+72}" y="{y3:.1f}" width="32" height="{355-y3:.1f}" fill="#4A7FD4"/>')
        fe1, fe2 = sy(fdm + fds), sy(fdm - fds)
        bars_p1.append(f'<line x1="{gx+88}" y1="{fe1:.1f}" x2="{gx+88}" y2="{fe2:.1f}" stroke="#1A1A1A" stroke-width="1.2"/>')
        bars_p1.append(f'<text x="{gx+88}" y="{fe1-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="600" fill="#4A7FD4">{fdm:.2f}</text>')
        bars_p1.append(f'<text x="{gx+52}" y="375" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#1A1A1A">{lbl}</text>')

    # Panel 02: FP32 Low-Order Diophantine Resonance Gap + 58.5M Frequency Ablation (EN 4x)
    gaps = [
        ("Geometric (10000^-h/H)", 0.000129, "#9A9A9A", "0.000129 rad (1.0x)"),
        ("Raw Prime-Log (ln p_h)", 0.006530, "#E58343", "0.006530 rad (50.8x)"),
        ("Sub-Nyq Prime (0.15 ln p)", 0.006668, "#4A7FD4", "0.006668 rad (51.9x)"),
    ]
    p2_svg = []
    for idx, (lbl, val, col, txt) in enumerate(gaps):
        by = 132 + idx * 40
        bw = max(6.0, (val / 0.0070) * 195.0)
        p2_svg.append(f'<text x="615" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p2_svg.append(f'<rect x="772" y="{by}" width="{bw:.1f}" height="18" fill="{col}"/>')
        p2_svg.append(f'<text x="{772+bw+6:.1f}" y="{by+13}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{txt}</text>')

    # Lower half of Panel 02: Unseen Python OOD (showing TF-16k collapse vs FourD)
    py_bars = [
        ("TF+BPE-16k (67.0M)", 7.7839, "#D96B52", "7.78 BPB (OOD collapse)"),
        ("TF+BPE-4k (59.2M, 3s)", 6.2957, "#9A9A9A", "6.30 +/- 0.36 BPB"),
        ("FourD SubNyq (58.5M, 3s)", 6.2187, "#4A7FD4", "6.22 +/- 0.29 BPB"),
    ]
    for idx, (lbl, val, col, txt) in enumerate(py_bars):
        by = 282 + idx * 32
        bw = (val / 8.5) * 185.0
        p2_svg.append(f'<text x="615" y="{by+13}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p2_svg.append(f'<rect x="772" y="{by}" width="{bw:.1f}" height="16" fill="{col}"/>')
        p2_svg.append(f'<text x="{772+bw+6:.1f}" y="{by+12}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx==2 else "400"}" fill="#1A1A1A">{txt}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="430" viewBox="0 0 1080 430">
  <rect width="1080" height="430" fill="#FFFFFF"/>
  <text x="36" y="42" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">3-Seed BPB &amp; Prime-Log Resonance Separation (Colab L4)</text>
  <line x1="36" y1="58" x2="1044" y2="58" stroke="#DCDCDC" stroke-width="1"/>

  <text x="720" y="34" font-family="{FONT}" font-size="10" fill="#636363">DELTA EN 4x</text>
  <text x="720" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">-0.334 BPB</text>
  <line x1="812" y1="22" x2="812" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="826" y="34" font-family="{FONT}" font-size="10" fill="#636363">ISO-CLOCK 4x</text>
  <text x="826" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">-0.135 BPB</text>
  <line x1="922" y1="22" x2="922" y2="52" stroke="#DCDCDC" stroke-width="1"/>
  <text x="936" y="34" font-family="{FONT}" font-size="10" fill="#636363">RESONANCE GAP</text>
  <text x="936" y="49" font-family="{FONT}" font-size="13" font-weight="600" fill="#E58343">51.9x</text>

  <!-- Panel 01 -->
  <text x="36" y="86" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="86" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">3-Seed Validation BPB (Lower is Better)</text>
  <text x="555" y="86" text-anchor="end" font-family="{FONT}" font-size="10" fill="#636363">SEEDS 42, 123, 777</text>
  {"".join(grid)}
  <line x1="82" y1="115" x2="82" y2="355" stroke="#1A1A1A" stroke-width="1"/>
  <line x1="82" y1="355" x2="555" y2="355" stroke="#1A1A1A" stroke-width="1"/>
  {"".join(bars_p1)}
  <!-- Legend -->
  <rect x="92" y="394" width="12" height="10" fill="#B8B8B8"/>
  <text x="109" y="403" font-family="{FONT}" font-size="10" fill="#636363">TF+BPE-4k (59.2M)</text>
  <rect x="225" y="394" width="12" height="10" fill="#7A7A7A"/>
  <text x="242" y="403" font-family="{FONT}" font-size="10" fill="#636363">TF+BPE-16k (67.0M)</text>
  <rect x="368" y="394" width="12" height="10" fill="#4A7FD4"/>
  <text x="385" y="403" font-family="{FONT}" font-size="10" font-weight="600" fill="#4A7FD4">FourD SubNyq-Prime (58.5M)</text>

  <line x1="585" y1="74" x2="585" y2="405" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Panel 02 -->
  <text x="615" y="86" font-family="{FONT}" font-size="11" font-weight="600" fill="#E58343">02</text>
  <text x="635" y="86" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">FP32 Low-Order Resonance Gap (||n||_1 &lt;= 3)</text>
  <line x1="615" y1="248" x2="1044" y2="248" stroke="#EEEEEE" stroke-width="1"/>
  <text x="615" y="268" font-family="{FONT}" font-size="11" font-weight="600" fill="#1A1A1A">Zero-Shot Unseen Python OOD (Lower is Better)</text>
  {"".join(p2_svg)}
</svg>'''
    render_svg_and_png("fig2_fourd_3seed_and_resonance", svg)

def make_fig4():
    # Panel 01: Complex Phase Associative Recall (K=64 @ 4k, K=128 @ 16k) & H=8..64 FP32 Resonance Gap
    # Left grouped bars: Top-1 Recall (%) for RoPE Geometric vs Sub-Nyquist Prime-Log vs Uniform Linear
    groups = [
        ("K=64 (T=4k, H=16)",   6.25, 56.25, 60.94),
        ("K=128 (T=16k, H=32)", 0.78, 43.75, 45.31),
    ]
    def sy(pct): return 285.0 - (pct / 70.0) * 165.0
    p1 = []
    for pct in [0, 20, 40, 60]:
        y = sy(pct)
        p1.append(f'<line x1="78" y1="{y:.1f}" x2="555" y2="{y:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p1.append(f'<text x="71" y="{y+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9" fill="#636363">{pct}%</text>')
    p1.append('<line x1="78" y1="115" x2="78" y2="285" stroke="#1A1A1A" stroke-width="1"/>')
    p1.append('<line x1="78" y1="285" x2="555" y2="285" stroke="#1A1A1A" stroke-width="1"/>')

    for gi, (lbl, r_v, p_v, l_v) in enumerate(groups):
        gx = 128 + gi * 220
        for bi, (val, col, fw) in enumerate([(r_v, "#B8B8B8", "400"), (p_v, "#4A7FD4", "600"), (l_v, "#E58343", "400")]):
            bx = gx + bi * 46
            by = sy(val)
            bh = max(2.0, 285.0 - by)
            p1.append(f'<rect x="{bx}" y="{by:.1f}" width="36" height="{bh:.1f}" fill="{col}"/>')
            p1.append(f'<text x="{bx+18}" y="{by-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="{fw}" fill="{col if bi==1 else "#444444"}">{val:.1f}%</text>')
        p1.append(f'<text x="{gx+64}" y="303" text-anchor="middle" font-family="{FONT}" font-size="10" fill="#1A1A1A">{lbl}</text>')

    # Legend + Worst-case resonance table strip inside lower Panel 01
    p1.append('<rect x="84" y="318" width="10" height="8" fill="#B8B8B8"/>')
    p1.append(f'<text x="99" y="326" font-family="{FONT}" font-size="9" fill="#636363">RoPE Geom (gap=0.0)</text>')
    p1.append('<rect x="220" y="318" width="10" height="8" fill="#4A7FD4"/>')
    p1.append(f'<text x="235" y="326" font-family="{FONT}" font-size="9" font-weight="600" fill="#4A7FD4">Sub-Nyq Prime (&gt;0 all H)</text>')
    p1.append('<rect x="380" y="318" width="10" height="8" fill="#E58343"/>')
    p1.append(f'<text x="395" y="326" font-family="{FONT}" font-size="9" fill="#636363">Linear (max coh=1.00)</text>')
    p1.append(f'<text x="36" y="356" font-family="{FONT}" font-size="9.2" fill="#444444">FP32 Diophantine gap (order &lt;= 4): Prime-Log = 0.0167 (H=8), 0.0063 (H=16), 0.0024 (H=32), 0.0011 rad (H=64).</text>')
    p1.append(f'<text x="36" y="372" font-family="{FONT}" font-size="9.2" fill="#636363">RoPE Geometric hits 0.0000 rad at all H; Uniform Linear hits exact 1.0000 aliasing coherence (gap=0 at H=8, 64).</text>')

    # Panel 02: 5-Domain Multilingual E-CPBC 1-Byte Mid-Document Edit Resync (0 Vocab, 4.3-5.5 KB docs)
    domains = [
        ("Japanese (UTF-8)", 100.00, "#4A7FD4", "100.00% | 8.02 B/patch"),
        ("Rust Code",        100.00, "#4C9675", "100.00% | 8.33 B/patch"),
        ("English Prose",     99.78, "#4A7FD4", "99.78%  | 8.21 B/patch"),
        ("Python Code",       99.78, "#4C9675", "99.78%  | 7.38 B/patch"),
        ("LaTeX Math",        99.62, "#7E6BC4", "99.62%  | 7.19 B/patch"),
    ]
    p2 = []
    for idx, (lbl, pct, col, txt) in enumerate(domains):
        by = 124 + idx * 46
        # Scale [95..100%] -> [20..195px] cleanly marked as 95-100% zoom, or [0..100%] full bar! Use 0..100% honest bar!
        bw = (pct / 100.0) * 185.0
        p2.append(f'<text x="615" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{lbl}</text>')
        p2.append(f'<rect x="726" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p2.append(f'<text x="{726+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx<2 else "400"}" fill="#1A1A1A">{txt}</text>')
    p2.append(f'<text x="615" y="368" font-family="{FONT}" font-size="9.2" fill="#636363">Zero-vocab E-CPBC: 99.84% mean resync across 5 scripts after 1-byte insertion at 25%.</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="415" viewBox="0 0 1080 415">
  <rect width="1080" height="415" fill="#FFFFFF"/>
  <text x="36" y="40" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">Prime-Log Resonance Scaling (H=8..64) &amp; Multilingual Edit Resync</text>
  <line x1="36" y1="56" x2="1044" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <text x="655" y="32" font-family="{FONT}" font-size="10" fill="#636363">128-KEY vs ROPE</text>
  <text x="655" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">56.1x Recall</text>
  <line x1="762" y1="20" x2="762" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="776" y="32" font-family="{FONT}" font-size="10" fill="#636363">H=64 FP32 GAP</text>
  <text x="776" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#E58343">0.00106 rad</text>
  <line x1="884" y1="20" x2="884" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="898" y="32" font-family="{FONT}" font-size="10" fill="#636363">5-LANG RESYNC</text>
  <text x="898" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">99.84% Mean</text>

  <text x="36" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Complex Phase Associative Recall (Top-1 %)</text>
  <text x="555" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">PURE PHASE SEPARATION</text>
  {"".join(p1)}

  <line x1="585" y1="72" x2="585" y2="386" stroke="#DCDCDC" stroke-width="1"/>

  <text x="615" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="635" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Multilingual E-CPBC Edit Resync (0..100%)</text>
  <text x="1044" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">ZERO VOCAB</text>
  {"".join(p2)}
</svg>'''
    render_svg_and_png("fig4_fourd_v02_multilingual_and_scaling", svg)

def make_fig5():
    # Panel 01: Lossless Complex-WY-Spec (4-tok, 0.0 FP64 diff) + Gauge-Manifold G=4 (3.16x compression)
    bars1 = [
        ("Seq 4-Tok SSM",        363.84, "#9A9A9A", "363.8 us (1.00x)"),
        ("Complex-WY-Spec 4T",   182.77, "#4A7FD4", "182.8 us (1.99x | 0.0 diff)"),
        ("Dense 16L Weights",     16.00, "#9A9A9A", "16.00 MB (1.404 ms/step)"),
        ("Gauge-Manifold G=4",     5.06, "#4C9675", "5.06 MB (3.16x comp | 1.476 ms)"),
    ]
    p1 = []
    for idx, (lbl, val, col, txt) in enumerate(bars1):
        by = 124 + idx * 54 + (14 if idx >= 2 else 0)
        denom = 400.0 if idx < 2 else 18.0
        bw = max(12.0, (val / denom) * 180.0)
        p1.append(f'<text x="36" y="{by+14}" font-family="{FONT}" font-size="10" font-weight="{"600" if idx in (1,3) else "400"}" fill="#1A1A1A">{lbl}</text>')
        p1.append(f'<rect x="164" y="{by}" width="{bw:.1f}" height="20" fill="{col}" stroke="#CCCCCC" stroke-width="0.5"/>')
        p1.append(f'<text x="{164+bw+8:.1f}" y="{by+14}" font-family="{FONT}" font-size="9.5" font-weight="{"600" if idx in (1,3) else "400"}" fill="#1A1A1A">{txt}</text>')
    p1.append('<line x1="36" y1="234" x2="555" y2="234" stroke="#EEEEEE" stroke-width="1"/>')
    p1.append(f'<text x="36" y="372" font-family="{FONT}" font-size="9.2" fill="#636363">Pure-Rust CPU (rustc -O, zero GPU): 0 argmax mismatches, 4.0x weight-read amortization.</text>')

    # Panel 02: Strictly O(1) Prime-Log Complex SSM Step Latency Across 1k -> 128k (0 B state growth!)
    ctxs = ["1k", "4k", "16k", "64k", "128k"]
    vals = [1.777, 1.763, 1.767, 1.772, 1.769]
    def tx(i): return 668.0 + i * 84.0
    def ty(us): return 325.0 - (us / 2.5) * 190.0
    p2 = []
    for v in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        y = ty(v)
        p2.append(f'<line x1="652" y1="{y:.1f}" x2="1028" y2="{y:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        p2.append(f'<text x="644" y="{y+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9" fill="#636363">{v:.1f} us</text>')
    p2.append('<line x1="652" y1="130" x2="652" y2="325" stroke="#1A1A1A" stroke-width="1"/>')
    p2.append('<line x1="652" y1="325" x2="1028" y2="325" stroke="#1A1A1A" stroke-width="1"/>')
    pts = " ".join(f"{tx(i):.1f},{ty(v):.1f}" for i, v in enumerate(vals))
    p2.append(f'<polyline points="{pts}" fill="none" stroke="#4A7FD4" stroke-width="2.5"/>')
    for i, (lab, v) in enumerate(zip(ctxs, vals)):
        x, y = tx(i), ty(v)
        p2.append(f'<rect x="{x-3.5:.1f}" y="{y-3.5:.1f}" width="7" height="7" fill="#4A7FD4"/>')
        p2.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9" font-weight="600" fill="#4A7FD4">{v:.3f}</text>')
        p2.append(f'<text x="{x:.1f}" y="344" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#1A1A1A">{lab}</text>')
    p2.append(f'<text x="615" y="372" font-family="{FONT}" font-size="9.2" fill="#636363">O(1) state = 128 KB/layer (0 B growth from 1k to 128k); Lean Thm 6 StateFlow bounded.</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="405" viewBox="0 0 1080 405">
  <rect width="1080" height="405" fill="#FFFFFF"/>
  <text x="36" y="40" font-family="{FONT}" font-size="18.5" font-weight="300" fill="#1A1A1A">Pure-Rust CPU: Complex-WY-Spec, Gauge-Manifold &amp; O(1) 128k Scaling</text>
  <line x1="36" y1="56" x2="1044" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <text x="665" y="32" font-family="{FONT}" font-size="10" fill="#636363">WY-SPEC 4T</text>
  <text x="665" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4A7FD4">1.99x / 0.0 Diff</text>
  <line x1="782" y1="20" x2="782" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="796" y="32" font-family="{FONT}" font-size="10" fill="#636363">GAUGE G=4</text>
  <text x="796" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#4C9675">3.16x Comp</text>
  <line x1="900" y1="20" x2="900" y2="50" stroke="#DCDCDC" stroke-width="1"/>
  <text x="914" y="32" font-family="{FONT}" font-size="10" fill="#636363">1k-&gt;128k STATE</text>
  <text x="914" y="48" font-family="{FONT}" font-size="13" font-weight="600" fill="#1A1A1A">+0 B Flat</text>

  <text x="36" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="56" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">4-Token Spec Verification &amp; G=4 Weights</text>
  <text x="555" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">PURE-RUST CPU</text>
  {"".join(p1)}

  <line x1="585" y1="72" x2="585" y2="380" stroke="#DCDCDC" stroke-width="1"/>

  <text x="615" y="84" font-family="{FONT}" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="635" y="84" font-family="{FONT}" font-size="12" font-weight="600" fill="#1A1A1A">Prime-Log O(1) Step Latency (1k - 128k)</text>
  <text x="1044" y="84" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="#636363">ZERO KV GROWTH</text>
  {"".join(p2)}
</svg>'''
    render_svg_and_png("fig5_fourd_v03_spec_and_gauge_manifold", svg)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
