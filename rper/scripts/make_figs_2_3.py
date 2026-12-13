"""Generate Figure 2 (Scaling, 128k Crossover & Multi-Model PPL) and Figure 3 (1-Bit Revocation & From-Scratch 3-Seed BPC) as pure SVG + 2x PNG."""
from pathlib import Path
import pymupdf

OUT_DIR = Path(r"D:\works\projects\research\llm\combu\combu-dev\docs\figures_paper2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================== FIGURE 2: SCALING, 128K CROSSOVER & MULTI-MODEL PPL ====================
FIG2_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 470" width="1200" height="470" font-family="Segoe UI, Noto Sans JP, Arial, sans-serif">
  <rect x="0" y="0" width="1200" height="470" fill="#FFFFFF" rx="0"/>

  <!-- Header -->
  <text x="36" y="42" font-size="21" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300" fill="#1A1A1A">Sub-Quadratic Scaling, 128k Crossover &amp; Training-Free PPL Recovery</text>
  <line x1="36" y1="56" x2="1164" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <!-- KPI Strip -->
  <text x="770" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">128K SPEEDUP</text>
  <text x="770" y="47" font-size="14" font-weight="600" fill="#4A7FD4">39.2×</text>
  <line x1="872" y1="18" x2="872" y2="50" stroke="#E5E5E5" stroke-width="1"/>
  <text x="886" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">VRAM GROWTH (2K→128K)</text>
  <text x="886" y="47" font-size="14" font-weight="600" fill="#1A1A1A">+47.2 MB (1/53)</text>
  <line x1="1044" y1="18" x2="1044" y2="50" stroke="#E5E5E5" stroke-width="1"/>
  <text x="1058" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">128K S-NIAH</text>
  <text x="1058" y="47" font-size="14" font-weight="600" fill="#4C9675">100.0%</text>

  <!-- ==================== PANEL 01: PEAK GPU VRAM (2k -> 128k) ==================== -->
  <rect x="36" y="76" width="360" height="366" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="50" y="98" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="70" y="98" font-size="12" font-weight="600" fill="#1A1A1A">Peak GPU VRAM (Qwen3.5-0.8B)</text>
  <text x="382" y="98" font-size="9.5" fill="#636363" text-anchor="end">MB · LOWER BETTER</text>

  <!-- Axes Panel 01: x in [92..366] (7 ticks: 2k,4k,8k,16k,32k,64k,128k), y in [380..140] (1500..4600 MB) -->
  <!-- Gridlines: 2000, 3000, 4000 MB -> y = 380 - (v-1500)/3100 * 240 -->
  <line x1="92" y1="341.3" x2="366" y2="341.3" stroke="#EFEFEF" stroke-width="1"/>
  <text x="86" y="344" font-size="9.5" fill="#636363" text-anchor="end">2,000</text>
  <line x1="92" y1="263.9" x2="366" y2="263.9" stroke="#EFEFEF" stroke-width="1"/>
  <text x="86" y="267" font-size="9.5" fill="#636363" text-anchor="end">3,000</text>
  <line x1="92" y1="186.5" x2="366" y2="186.5" stroke="#EFEFEF" stroke-width="1"/>
  <text x="86" y="189" font-size="9.5" fill="#636363" text-anchor="end">4,000</text>
  <line x1="92" y1="380" x2="366" y2="380" stroke="#999999" stroke-width="1"/>
  <line x1="92" y1="135" x2="92" y2="380" stroke="#999999" stroke-width="1"/>

  <!-- X labels (dx = 45.67): 92, 137.7, 183.3, 229, 274.7, 320.3, 366 -->
  <text x="92" y="396" font-size="9" fill="#636363" text-anchor="middle">2k</text>
  <text x="137.7" y="396" font-size="9" fill="#636363" text-anchor="middle">4k</text>
  <text x="183.3" y="396" font-size="9" fill="#636363" text-anchor="middle">8k</text>
  <text x="229" y="396" font-size="9" fill="#636363" text-anchor="middle">16k</text>
  <text x="274.7" y="396" font-size="9" fill="#636363" text-anchor="middle">32k</text>
  <text x="320.3" y="396" font-size="9" fill="#636363" text-anchor="middle">64k</text>
  <text x="366" y="396" font-size="9" fill="#636363" text-anchor="middle">128k</text>
  <text x="229" y="416" font-size="10" fill="#636363" text-anchor="middle">Sequence Length T (tokens)</text>

  <!-- Full Attention VRAM: 1974.4(343.3), 1997.9(341.5), 2044.9(337.8), 2140.9(330.4), 2406.6(309.8), 3094.6(256.5), 4470.6(150.0) -->
  <polyline points="92,343.3 137.7,341.5 183.3,337.8 229,330.4 274.7,309.8 320.3,256.5 366,150.0" fill="none" stroke="#8C8C8C" stroke-width="2" stroke-dasharray="5,3"/>
  <rect x="89" y="340.3" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="134.7" y="338.5" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="180.3" y="334.8" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="226" y="327.4" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="271.7" y="306.8" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="317.3" y="253.5" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="363" y="147.0" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <text x="358" y="143" font-size="9.5" font-weight="600" fill="#636363" text-anchor="end">Full: 4,471 MB</text>

  <!-- RPER v2.1 VRAM: 1967.7(343.8), 1968.4(343.7), 1969.9(343.6), 1972.9(343.4), 1978.9(342.9), 1990.9(342.0), 2014.9(340.1) -->
  <polyline points="92,343.8 137.7,343.7 183.3,343.6 229,343.4 274.7,342.9 320.3,342.0 366,340.1" fill="none" stroke="#4A7FD4" stroke-width="2.4"/>
  <rect x="89" y="340.8" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="134.7" y="340.7" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="180.3" y="340.6" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="226" y="340.4" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="271.7" y="339.9" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="317.3" y="339.0" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <rect x="363" y="337.1" width="6" height="6" fill="#4A7FD4" rx="0"/>
  <text x="360" y="328" font-size="9.5" font-weight="600" fill="#4A7FD4" text-anchor="end">RPER: 2,015 MB (O(1))</text>

  <!-- Legend Panel 01 -->
  <line x1="104" y1="122" x2="124" y2="122" stroke="#4A7FD4" stroke-width="2.4"/>
  <text x="130" y="125" font-size="9.5" fill="#1A1A1A">RPER v2.1 (W=512, k=4)</text>
  <line x1="250" y1="122" x2="270" y2="122" stroke="#8C8C8C" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="276" y="125" font-size="9.5" fill="#636363">Full Attention</text>

  <!-- ==================== PANEL 02: THROUGHPUT CROSSOVER (2k -> 128k) ==================== -->
  <rect x="420" y="76" width="360" height="366" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="434" y="98" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="454" y="98" font-size="12" font-weight="600" fill="#1A1A1A">Throughput Crossover (tok/s)</text>
  <text x="766" y="98" font-size="9.5" fill="#636363" text-anchor="end">HIGHER BETTER</text>

  <!-- Axes Panel 02: x in [476..750], y in [380..140] (0..10000 tok/s -> y = 380 - v/10000 * 240) -->
  <line x1="476" y1="332" x2="750" y2="332" stroke="#EFEFEF" stroke-width="1"/>
  <text x="470" y="335" font-size="9.5" fill="#636363" text-anchor="end">2,000</text>
  <line x1="476" y1="284" x2="750" y2="284" stroke="#EFEFEF" stroke-width="1"/>
  <text x="470" y="287" font-size="9.5" fill="#636363" text-anchor="end">4,000</text>
  <line x1="476" y1="236" x2="750" y2="236" stroke="#EFEFEF" stroke-width="1"/>
  <text x="470" y="239" font-size="9.5" fill="#636363" text-anchor="end">6,000</text>
  <line x1="476" y1="188" x2="750" y2="188" stroke="#EFEFEF" stroke-width="1"/>
  <text x="470" y="191" font-size="9.5" fill="#636363" text-anchor="end">8,000</text>
  <line x1="476" y1="380" x2="750" y2="380" stroke="#999999" stroke-width="1"/>
  <line x1="476" y1="135" x2="476" y2="380" stroke="#999999" stroke-width="1"/>

  <text x="476" y="396" font-size="9" fill="#636363" text-anchor="middle">2k</text>
  <text x="521.7" y="396" font-size="9" fill="#636363" text-anchor="middle">4k</text>
  <text x="567.3" y="396" font-size="9" fill="#636363" text-anchor="middle">8k</text>
  <text x="613" y="396" font-size="9" fill="#636363" text-anchor="middle">16k</text>
  <text x="658.7" y="396" font-size="9" fill="#636363" text-anchor="middle">32k</text>
  <text x="704.3" y="396" font-size="9" fill="#636363" text-anchor="middle">64k</text>
  <text x="750" y="396" font-size="9" fill="#636363" text-anchor="middle">128k</text>
  <text x="613" y="416" font-size="10" fill="#636363" text-anchor="middle">Sequence Length T (tokens)</text>

  <!-- Vertical crossover guide at 64k -->
  <line x1="704.3" y1="138" x2="704.3" y2="380" stroke="#4C9675" stroke-width="1" stroke-dasharray="3,3"/>
  <text x="700" y="148" font-size="9" font-weight="600" fill="#4C9675" text-anchor="end">64k crossover</text>

  <!-- Full Attention tok/s: 4318(276.4), 6389(226.7), 7590(197.8), 8830(168.1), 8602(173.6), 6990(212.2), 158(376.2) -->
  <polyline points="476,276.4 521.7,226.7 567.3,197.8 613,168.1 658.7,173.6 704.3,212.2 750,376.2" fill="none" stroke="#8C8C8C" stroke-width="2" stroke-dasharray="5,3"/>
  <rect x="473" y="273.4" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="518.7" y="223.7" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="564.3" y="194.8" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="610" y="165.1" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="655.7" y="170.6" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="701.3" y="209.2" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <rect x="747" y="373.2" width="6" height="6" fill="#8C8C8C" rx="0"/>
  <text x="742" y="368" font-size="9.5" font-weight="600" fill="#636363" text-anchor="end">Full: 158 tok/s</text>

  <!-- RPER tok/s: 3651(292.4), 5198(255.2), 6317(228.4), 6937(213.5), 7339(203.9), 7062(210.5), 6204(231.1) -->
  <polyline points="476,292.4 521.7,255.2 567.3,228.4 613,213.5 658.7,203.9 704.3,210.5 750,231.1" fill="none" stroke="#4C9675" stroke-width="2.4"/>
  <rect x="473" y="289.4" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="518.7" y="252.2" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="564.3" y="225.4" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="610" y="210.5" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="655.7" y="200.9" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="701.3" y="207.5" width="6" height="6" fill="#4C9675" rx="0"/>
  <rect x="747" y="228.1" width="6" height="6" fill="#4C9675" rx="0"/>
  <text x="762" y="196" font-size="9.5" font-weight="600" fill="#4C9675" text-anchor="end">RPER: 6,204</text>
  <line x1="750" y1="226" x2="750" y2="200" stroke="#4C9675" stroke-width="0.8" stroke-dasharray="2,2"/>

  <!-- Legend Panel 02 -->
  <line x1="488" y1="122" x2="508" y2="122" stroke="#4C9675" stroke-width="2.4"/>
  <text x="514" y="125" font-size="9.5" fill="#1A1A1A">RPER v2.1</text>
  <line x1="590" y1="122" x2="610" y2="122" stroke="#8C8C8C" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="616" y="125" font-size="9.5" fill="#636363">Full Attention</text>

  <!-- ==================== PANEL 03: ZERO-TRAINING T=1536 PPL RECOVERY (3 MODELS) ==================== -->
  <rect x="804" y="76" width="360" height="366" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="818" y="98" font-size="11" font-weight="600" fill="#E58343">03</text>
  <text x="838" y="98" font-size="12" font-weight="600" fill="#1A1A1A">Zero-Train T=1536 WikiText-2 PPL</text>
  <text x="1150" y="98" font-size="9.5" fill="#636363" text-anchor="end">LOWER BETTER</text>

  <!-- Axes Panel 03: x in [854..1146], y in [380..140] (0..45 PPL -> y = 380 - v/45 * 240) -->
  <line x1="854" y1="326.7" x2="1146" y2="326.7" stroke="#EFEFEF" stroke-width="1"/>
  <text x="848" y="330" font-size="9.5" fill="#636363" text-anchor="end">10</text>
  <line x1="854" y1="273.3" x2="1146" y2="273.3" stroke="#EFEFEF" stroke-width="1"/>
  <text x="848" y="276" font-size="9.5" fill="#636363" text-anchor="end">20</text>
  <line x1="854" y1="220.0" x2="1146" y2="220.0" stroke="#EFEFEF" stroke-width="1"/>
  <text x="848" y="223" font-size="9.5" fill="#636363" text-anchor="end">30</text>
  <line x1="854" y1="166.7" x2="1146" y2="166.7" stroke="#EFEFEF" stroke-width="1"/>
  <text x="848" y="170" font-size="9.5" fill="#636363" text-anchor="end">40</text>
  <line x1="854" y1="380" x2="1146" y2="380" stroke="#999999" stroke-width="1"/>
  <line x1="854" y1="135" x2="854" y2="380" stroke="#999999" stroke-width="1"/>

  <!-- Group 1: Qwen3.5-0.8B (W512=26.40, RPER=21.30, Full=20.01) center x=906 -->
  <rect x="874" y="239.2" width="20" height="140.8" fill="#DCDCDC" rx="0"/>
  <text x="884" y="234" font-size="8.5" fill="#636363" text-anchor="middle">26.4</text>
  <rect x="896" y="266.4" width="20" height="113.6" fill="#4A7FD4" rx="0"/>
  <text x="906" y="261" font-size="8.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">21.3</text>
  <rect x="918" y="273.3" width="20" height="106.7" fill="#4A4A4A" rx="0"/>
  <text x="928" y="268" font-size="8.5" fill="#4A4A4A" text-anchor="middle">20.0</text>
  <text x="906" y="396" font-size="9" font-weight="600" fill="#1A1A1A" text-anchor="middle">Qwen3.5-0.8B</text>
  <text x="906" y="408" font-size="8.5" fill="#636363" text-anchor="middle">(Hybrid)</text>

  <!-- Group 2: Qwen2.5-3B (W512=41.21, RPER=10.00, Full=9.56) center x=1002 -->
  <rect x="970" y="160.2" width="20" height="219.8" fill="#DCDCDC" rx="0"/>
  <text x="980" y="155" font-size="8.5" fill="#636363" text-anchor="middle">41.2</text>
  <rect x="992" y="326.7" width="20" height="53.3" fill="#4A7FD4" rx="0"/>
  <text x="1002" y="321" font-size="8.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">10.0</text>
  <rect x="1014" y="329.0" width="20" height="51.0" fill="#4A4A4A" rx="0"/>
  <text x="1024" y="324" font-size="8.5" fill="#4A4A4A" text-anchor="middle">9.6</text>
  <text x="1002" y="396" font-size="9" font-weight="600" fill="#1A1A1A" text-anchor="middle">Qwen2.5-3B</text>
  <text x="1002" y="408" font-size="8.5" fill="#636363" text-anchor="middle">(Pure Transf.)</text>

  <!-- Group 3: Qwen3.5-4B (W512=14.58, RPER=12.28, Full=11.74) center x=1098 -->
  <rect x="1066" y="302.2" width="20" height="77.8" fill="#DCDCDC" rx="0"/>
  <text x="1076" y="297" font-size="8.5" fill="#636363" text-anchor="middle">14.6</text>
  <rect x="1088" y="314.5" width="20" height="65.5" fill="#4A7FD4" rx="0"/>
  <text x="1098" y="309" font-size="8.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">12.3</text>
  <rect x="1110" y="317.4" width="20" height="62.6" fill="#4A4A4A" rx="0"/>
  <text x="1120" y="312" font-size="8.5" fill="#4A4A4A" text-anchor="middle">11.7</text>
  <text x="1098" y="396" font-size="9" font-weight="600" fill="#1A1A1A" text-anchor="middle">Qwen3.5-4B</text>
  <text x="1098" y="408" font-size="8.5" fill="#636363" text-anchor="middle">(Hybrid 4B)</text>

  <!-- Legend Panel 03 -->
  <rect x="868" y="117" width="10" height="10" fill="#DCDCDC" rx="0"/>
  <text x="883" y="126" font-size="9.5" fill="#636363">Window-512</text>
  <rect x="958" y="117" width="10" height="10" fill="#4A7FD4" rx="0"/>
  <text x="973" y="126" font-size="9.5" fill="#1A1A1A">RPER v2.1</text>
  <rect x="1044" y="117" width="10" height="10" fill="#4A4A4A" rx="0"/>
  <text x="1059" y="126" font-size="9.5" fill="#636363">Full Attn</text>
</svg>
"""

# ==================== FIGURE 3: 1-BIT REVOCATION & FROM-SCRATCH 3-SEED BPC ====================
FIG3_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 440" width="1200" height="440" font-family="Segoe UI, Noto Sans JP, Arial, sans-serif">
  <rect x="0" y="0" width="1200" height="440" fill="#FFFFFF" rx="0"/>

  <!-- Header -->
  <text x="36" y="42" font-size="21" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300" fill="#1A1A1A">Exact 1-Bit Memory Revocation &amp; From-Scratch 3-Seed Non-Degradation</text>
  <line x1="36" y1="56" x2="1164" y2="56" stroke="#DCDCDC" stroke-width="1"/>

  <!-- KPI Strip -->
  <text x="790" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">REVOKED LEAK</text>
  <text x="790" y="47" font-size="14" font-weight="600" fill="#7E6BC4">0.0% (0/10)</text>
  <line x1="896" y1="18" x2="896" y2="50" stroke="#E5E5E5" stroke-width="1"/>
  <text x="910" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">LOCALITY / RESTORE</text>
  <text x="910" y="47" font-size="14" font-weight="600" fill="#4C9675">100.0% / 100.0%</text>
  <line x1="1044" y1="18" x2="1044" y2="50" stroke="#E5E5E5" stroke-width="1"/>
  <text x="1058" y="30" font-size="9.5" font-weight="600" fill="#636363" letter-spacing="0.5">ΔBPC512 VS TRANSF.</text>
  <text x="1058" y="47" font-size="14" font-weight="600" fill="#4A7FD4">-0.2141</text>

  <!-- ==================== PANEL 01: 1-BIT INTERNAL REVOCATION (N=1 PASS, T=4k) ==================== -->
  <rect x="36" y="76" width="548" height="336" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="50" y="98" font-size="11" font-weight="600" fill="#7E6BC4">01</text>
  <text x="70" y="98" font-size="12" font-weight="600" fill="#1A1A1A">Single-Pass 1-Bit Block Revocation (Qwen3.5-0.8B, T=4k, n=10)</text>
  <text x="570" y="98" font-size="9.5" fill="#636363" text-anchor="end">RECALL %</text>

  <!-- Horizontal bar chart: y rows at 142, 192, 242, 292, 342; x in [210..530] (0..100% -> w = pct * 3.2) -->
  <line x1="210" y1="120" x2="210" y2="375" stroke="#999999" stroke-width="1"/>
  <line x1="370" y1="120" x2="370" y2="375" stroke="#EFEFEF" stroke-width="1"/>
  <line x1="530" y1="120" x2="530" y2="375" stroke="#EFEFEF" stroke-width="1"/>
  <text x="210" y="392" font-size="9" fill="#636363" text-anchor="middle">0%</text>
  <text x="370" y="392" font-size="9" fill="#636363" text-anchor="middle">50%</text>
  <text x="530" y="392" font-size="9" fill="#636363" text-anchor="middle">100%</text>

  <!-- Row 1: Active Fact A -->
  <text x="200" y="150" font-size="10.5" fill="#1A1A1A" text-anchor="end">Active Fact A (baseline)</text>
  <rect x="210" y="134" width="320" height="24" fill="#4A7FD4" rx="0"/>
  <text x="536" y="150" font-size="10.5" font-weight="600" fill="#1A1A1A">100%</text>

  <!-- Row 2: Active Fact B -->
  <text x="200" y="200" font-size="10.5" fill="#1A1A1A" text-anchor="end">Active Fact B (baseline)</text>
  <rect x="210" y="184" width="320" height="24" fill="#4A7FD4" rx="0"/>
  <text x="536" y="200" font-size="10.5" font-weight="600" fill="#1A1A1A">100%</text>

  <!-- Row 3: Revoked Fact A Leakage -->
  <text x="200" y="250" font-size="10.5" font-weight="600" fill="#7E6BC4" text-anchor="end">Revoked A Leakage (↓)</text>
  <rect x="210" y="234" width="4" height="24" fill="#7E6BC4" rx="0"/>
  <text x="222" y="250" font-size="10.5" font-weight="600" fill="#7E6BC4">0.0% (0/10 — exact zero leak)</text>

  <!-- Row 4: Unrevoked Fact B Locality -->
  <text x="200" y="300" font-size="10.5" font-weight="600" fill="#4C9675" text-anchor="end">Unrevoked B Locality (↑)</text>
  <rect x="210" y="284" width="320" height="24" fill="#4C9675" rx="0"/>
  <text x="536" y="300" font-size="10.5" font-weight="600" fill="#4C9675">100%</text>

  <!-- Row 5: Restored Fact A -->
  <text x="200" y="350" font-size="10.5" fill="#1A1A1A" text-anchor="end">Restored Fact A (unmask)</text>
  <rect x="210" y="334" width="320" height="24" fill="#4A4A4A" rx="0"/>
  <text x="536" y="350" font-size="10.5" font-weight="600" fill="#1A1A1A">100%</text>

  <!-- ==================== PANEL 02: FROM-SCRATCH 3-SEED 4-ARM BPC (15.49M PARAMS) ==================== -->
  <rect x="616" y="76" width="548" height="336" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="630" y="98" font-size="11" font-weight="600" fill="#4A7FD4">02</text>
  <text x="650" y="98" font-size="12" font-weight="600" fill="#1A1A1A">From-Scratch 3-Seed 4-Arm BPC (15.49M, 10% Warmup)</text>
  <text x="1150" y="98" font-size="9.5" fill="#636363" text-anchor="end">BPC · LOWER BETTER</text>

  <!-- Axes Panel 02: y in [356..140] (2.10..2.60 BPC -> y = 356 - (v-2.10)/0.50 * 216) -->
  <line x1="674" y1="312.8" x2="1142" y2="312.8" stroke="#EFEFEF" stroke-width="1"/>
  <text x="668" y="316" font-size="9.5" fill="#636363" text-anchor="end">2.20</text>
  <line x1="674" y1="269.6" x2="1142" y2="269.6" stroke="#EFEFEF" stroke-width="1"/>
  <text x="668" y="273" font-size="9.5" fill="#636363" text-anchor="end">2.30</text>
  <line x1="674" y1="226.4" x2="1142" y2="226.4" stroke="#EFEFEF" stroke-width="1"/>
  <text x="668" y="230" font-size="9.5" fill="#636363" text-anchor="end">2.40</text>
  <line x1="674" y1="183.2" x2="1142" y2="183.2" stroke="#EFEFEF" stroke-width="1"/>
  <text x="668" y="186" font-size="9.5" fill="#636363" text-anchor="end">2.50</text>
  <line x1="674" y1="356" x2="1142" y2="356" stroke="#999999" stroke-width="1"/>
  <line x1="674" y1="138" x2="674" y2="356" stroke="#999999" stroke-width="1"/>

  <!-- 4 Arms: Transformer (2.4485, 2.4837), Hybrid 3:1 (2.2799, 2.2755), Hybrid SW (2.2728, 2.2643), RPER Hybrid (2.2764, 2.2696) -->
  <!-- Centers: 734, 850, 966, 1082 -->
  <!-- Transformer -->
  <rect x="702" y="205.4" width="28" height="150.6" fill="#DCDCDC" rx="0"/>
  <text x="716" y="199" font-size="8.5" fill="#636363" text-anchor="middle">2.449</text>
  <rect x="734" y="190.2" width="28" height="165.8" fill="#8C8C8C" rx="0"/>
  <text x="748" y="184" font-size="8.5" fill="#4A4A4A" text-anchor="middle">2.484</text>
  <text x="732" y="374" font-size="9.5" font-weight="600" fill="#1A1A1A" text-anchor="middle">Transformer</text>
  <text x="732" y="387" font-size="8.5" fill="#636363" text-anchor="middle">(15.47M)</text>

  <!-- Hybrid 3:1 -->
  <rect x="818" y="278.3" width="28" height="77.7" fill="#DCDCDC" rx="0"/>
  <text x="832" y="272" font-size="8.5" fill="#636363" text-anchor="middle">2.280</text>
  <rect x="850" y="280.2" width="28" height="75.8" fill="#8C8C8C" rx="0"/>
  <text x="864" y="274" font-size="8.5" fill="#4A4A4A" text-anchor="middle">2.276</text>
  <text x="848" y="374" font-size="9.5" font-weight="600" fill="#1A1A1A" text-anchor="middle">Hybrid 3:1</text>
  <text x="848" y="387" font-size="8.5" fill="#636363" text-anchor="middle">(Full Attn)</text>

  <!-- Hybrid 3:1 SW -->
  <rect x="934" y="281.4" width="28" height="74.6" fill="#DCDCDC" rx="0"/>
  <text x="948" y="275" font-size="8.5" fill="#636363" text-anchor="middle">2.273</text>
  <rect x="966" y="285.0" width="28" height="71.0" fill="#8C8C8C" rx="0"/>
  <text x="980" y="279" font-size="8.5" fill="#4A4A4A" text-anchor="middle">2.264</text>
  <text x="964" y="374" font-size="9.5" font-weight="600" fill="#1A1A1A" text-anchor="middle">Hybrid SW</text>
  <text x="964" y="387" font-size="8.5" fill="#636363" text-anchor="middle">(Equal Mem)</text>

  <!-- RPER Hybrid (0 extra params!) -->
  <rect x="1050" y="279.8" width="28" height="76.2" fill="#9BBCEF" rx="0"/>
  <text x="1064" y="273" font-size="8.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">2.276</text>
  <rect x="1082" y="282.7" width="28" height="73.3" fill="#4A7FD4" rx="0"/>
  <text x="1096" y="276" font-size="8.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">2.270</text>
  <text x="1080" y="374" font-size="9.5" font-weight="600" fill="#4A7FD4" text-anchor="middle">RPER Hybrid</text>
  <text x="1080" y="387" font-size="8.5" fill="#4A7FD4" text-anchor="middle">(+0 Params)</text>

  <!-- Legend Panel 02 -->
  <rect x="854" y="118" width="10" height="10" fill="#DCDCDC" rx="0"/>
  <text x="869" y="127" font-size="9.5" fill="#636363">BPC256 (in-dist)</text>
  <rect x="974" y="118" width="10" height="10" fill="#8C8C8C" rx="0"/>
  <text x="989" y="127" font-size="9.5" fill="#636363">BPC512 (2× extrap)</text>
</svg>
"""

for name, svg in [("fig2_scaling_and_crossover", FIG2_SVG), ("fig3_revocation_and_from_scratch", FIG3_SVG)]:
    sp = OUT_DIR / f"{name}.svg"
    pp = OUT_DIR / f"{name}.png"
    sp.write_text(svg, encoding="utf-8")
    doc = pymupdf.open(str(sp))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    pix.save(str(pp))
    print(f"Rendered {pp} ({pix.width}x{pix.height})")
