"""Generate Figure 1 (RPER-4D Architecture Diagram) as pure SVG + 2x PNG via PyMuPDF."""
from pathlib import Path
import fitz

OUT_DIR = Path(r"D:\works\projects\research\llm\combu\combu-dev\docs\figures_paper2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 660" width="1200" height="660" font-family="Segoe UI, Noto Sans JP, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4A4A4A"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4A7FD4"/>
    </marker>
    <marker id="arr-sage" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#4C9675"/>
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7E6BC4"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#E58343"/>
    </marker>
  </defs>

  <!-- Pure White Background -->
  <rect x="0" y="0" width="1200" height="660" fill="#FFFFFF" rx="0"/>

  <!-- Header Title (Light Weight) -->
  <text x="36" y="46" font-size="22" font-family="Segoe UI Light, Segoe UI, Arial, sans-serif" font-weight="300" fill="#1A1A1A">RPER-4D: Revocable Paged-Exact Residual Architecture</text>
  <line x1="36" y1="62" x2="1164" y2="62" stroke="#DCDCDC" stroke-width="1"/>

  <!-- Pure Typographic KPI Strip (Top-Right, Verified Stage 1 Zero-Train Numbers) -->
  <text x="720" y="34" font-size="10" font-weight="600" fill="#636363" letter-spacing="0.6">S-NIAH (8K)</text>
  <text x="720" y="51" font-size="15" font-weight="600" fill="#1A1A1A">100.0%</text>
  <line x1="818" y1="22" x2="818" y2="54" stroke="#E5E5E5" stroke-width="1"/>

  <text x="832" y="34" font-size="10" font-weight="600" fill="#636363" letter-spacing="0.6">REVOCATION LEAK</text>
  <text x="832" y="51" font-size="15" font-weight="600" fill="#1A1A1A">0.0%</text>
  <line x1="958" y1="22" x2="958" y2="54" stroke="#E5E5E5" stroke-width="1"/>

  <text x="972" y="34" font-size="10" font-weight="600" fill="#636363" letter-spacing="0.6">GPU VRAM (2K→16K)</text>
  <text x="972" y="51" font-size="15" font-weight="600" fill="#1A1A1A">+5.3 MB</text>
  <line x1="1102" y1="22" x2="1102" y2="54" stroke="#E5E5E5" stroke-width="1"/>

  <text x="1116" y="34" font-size="10" font-weight="600" fill="#636363" letter-spacing="0.6">TRAIN</text>
  <text x="1116" y="51" font-size="15" font-weight="600" fill="#4A7FD4">0 steps</text>

  <!-- ==================== SECTION 01: O(1) GPU WORKING CORE ==================== -->
  <rect x="36" y="84" width="350" height="390" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" stroke-dasharray="4,3" rx="0"/>
  <text x="50" y="106" font-size="11" font-weight="600" fill="#4A7FD4">01</text>
  <text x="72" y="106" font-size="12" font-weight="600" fill="#1A1A1A">O(1) GPU Working Backbone</text>
  <text x="372" y="106" font-size="10" fill="#636363" text-anchor="end">FROZEN BASE</text>

  <!-- Input Stream -->
  <rect x="56" y="124" width="310" height="44" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="211" y="143" font-size="12" font-weight="600" fill="#1A1A1A" text-anchor="middle">Streaming Token Chunks x[t : t+C]</text>
  <text x="211" y="159" font-size="10" fill="#636363" text-anchor="middle">Original RoPE positions preserved (exact 1.0x logit scale)</text>

  <!-- GDN Recurrent Layers -->
  <rect x="56" y="192" width="310" height="62" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="70" y="213" font-size="11" font-weight="600" fill="#1A1A1A">18× Linear Recurrent Layers (GDN)</text>
  <text x="70" y="230" font-size="10" fill="#636363">Fixed-size O(1) recurrent state per layer</text>
  <text x="70" y="244" font-size="10" fill="#636363">Zero KV cache growth across arbitrary length T</text>

  <!-- Windowed Attention + Pinned Block 0 -->
  <rect x="56" y="278" width="310" height="92" fill="#EDF3FB" stroke="#4A7FD4" stroke-width="1.2" rx="0"/>
  <text x="70" y="299" font-size="11" font-weight="600" fill="#1A1A1A">6× Windowed Attention Layers (W = 512)</text>
  <text x="70" y="316" font-size="10" fill="#333333">• Local causal KV window capped at W tokens</text>
  <text x="70" y="332" font-size="10" fill="#333333">• Pinned Block 0 (B = 32 Attention Sinks)</text>
  <text x="70" y="348" font-size="10" fill="#4A7FD4" font-weight="600">• Exact identity for T ≤ W (Theorem 2: ΔPPL = 0.0000)</text>

  <!-- Output Head -->
  <rect x="56" y="396" width="310" height="58" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="211" y="418" font-size="12" font-weight="600" fill="#1A1A1A" text-anchor="middle">Joint-Softmax Residual Output</text>
  <text x="211" y="435" font-size="10" fill="#636363" text-anchor="middle">softmax([Q·K_local || Q·K_retrieved]) · [V_local || V_retrieved]</text>

  <!-- Vertical arrows in Section 01 -->
  <line x1="211" y1="168" x2="211" y2="192" stroke="#4A4A4A" stroke-width="1.2" marker-end="url(#arr)"/>
  <line x1="211" y1="254" x2="211" y2="278" stroke="#4A4A4A" stroke-width="1.2" marker-end="url(#arr)"/>
  <line x1="211" y1="370" x2="211" y2="396" stroke="#4A4A4A" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- ==================== SECTION 02: PAGED EXACT MEMORY & ROUTER ==================== -->
  <rect x="414" y="84" width="376" height="390" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" stroke-dasharray="4,3" rx="0"/>
  <text x="428" y="106" font-size="11" font-weight="600" fill="#4C9675">02</text>
  <text x="450" y="106" font-size="12" font-weight="600" fill="#1A1A1A">Paged-Exact Archive &amp; Envelope Router</text>
  <text x="776" y="106" font-size="10" fill="#636363" text-anchor="end">TIER-2 CPU RAM</text>

  <!-- CPU Pinned Archive -->
  <rect x="434" y="124" width="336" height="82" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="448" y="145" font-size="11" font-weight="600" fill="#1A1A1A">CPU Pinned Exact RoPE KV Archive (B = 32/block)</text>
  <text x="448" y="162" font-size="10" fill="#636363">Evicted blocks archived losslessly off-GPU (pinned host RAM)</text>
  <text x="448" y="178" font-size="10" fill="#636363">Strict causality: eligible iff (b+1)·B ≤ t − W + 1 (Theorem 5)</text>
  <text x="448" y="194" font-size="10" fill="#636363">Non-blocking PCIe DMA fetch of Top-k (k = 4, 128 tokens)</text>

  <!-- GPU Min/Max Key Envelope -->
  <rect x="434" y="230" width="336" height="96" fill="#EEF6F2" stroke="#4C9675" stroke-width="1.2" rx="0"/>
  <text x="448" y="251" font-size="11" font-weight="600" fill="#1A1A1A">GPU Min/Max Key Envelope Index (k_min, k_max)</text>
  <text x="448" y="269" font-size="10" fill="#333333">Exact upper bound (Theorem 1 — zero needle dilution):</text>
  <text x="448" y="287" font-size="9.5" font-family="Consolas, monospace" fill="#1A1A1A">score(q,b) = Σ max(q_d·k_min[b,d], q_d·k_max[b,d])</text>
  <text x="448" y="305" font-size="10" fill="#4C9675" font-weight="600">Only ~2 KB/block on GPU (~1 MB at T = 16k tokens)</text>
  <text x="448" y="319" font-size="10" fill="#636363">Per-head max aggregation → Top-k block selection</text>

  <!-- 1-Bit Reversible Block Mask -->
  <rect x="434" y="352" width="336" height="102" fill="#F1EEF9" stroke="#7E6BC4" stroke-width="1.2" rx="0"/>
  <text x="448" y="373" font-size="11" font-weight="600" fill="#1A1A1A">1-Bit Reversible Block Mask (RevocationState)</text>
  <text x="448" y="391" font-size="10" fill="#333333">Active(b) ⇔ (b ∈ D_add) ∧ (b ∉ D_revoke)</text>
  <text x="448" y="408" font-size="10" fill="#333333">• Revoked block: routing score ← −∞ (Theorem 3: 0.0% leak)</text>
  <text x="448" y="424" font-size="10" fill="#333333">• Locality: unrevoked blocks untouched (100.0% recall)</text>
  <text x="448" y="440" font-size="10" fill="#7E6BC4" font-weight="600">• Single-pass N=1 internal revocation (no rejection overhead)</text>

  <!-- Arrows between Section 01 and 02 -->
  <!-- Evict from Window to CPU Archive -->
  <path d="M 366 300 L 398 300 L 398 165 L 434 165" fill="none" stroke="#4A4A4A" stroke-width="1.2" marker-end="url(#arr)"/>
  <text x="394" y="226" font-size="9" fill="#636363" text-anchor="end" transform="rotate(-90 394 226)">Evict cold blocks</text>

  <!-- Archive -> Envelope -->
  <line x1="602" y1="206" x2="602" y2="230" stroke="#4C9675" stroke-width="1.2" marker-end="url(#arr-sage)"/>
  <!-- Mask -> Envelope -->
  <line x1="602" y1="352" x2="602" y2="326" stroke="#7E6BC4" stroke-width="1.2" marker-end="url(#arr-violet)"/>
  <!-- Retrieved Top-k -> Joint Softmax -->
  <path d="M 434 285 L 406 285 L 406 425 L 366 425" fill="none" stroke="#4C9675" stroke-width="1.4" marker-end="url(#arr-sage)"/>

  <!-- ==================== SECTION 03: REVERSIBLE SELF-IMPROVEMENT ==================== -->
  <rect x="818" y="84" width="346" height="390" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1" stroke-dasharray="4,3" rx="0"/>
  <text x="832" y="106" font-size="11" font-weight="600" fill="#E58343">03</text>
  <text x="854" y="106" font-size="12" font-weight="600" fill="#1A1A1A">Reversible Self-Improvement</text>
  <text x="1150" y="106" font-size="10" fill="#636363" text-anchor="end">MODULAR ΔW</text>

  <!-- Verified-STaR Rollout -->
  <rect x="838" y="124" width="306" height="82" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="852" y="145" font-size="11" font-weight="600" fill="#1A1A1A">Verified-STaR Deliberation (K-Sample)</text>
  <text x="852" y="162" font-size="10" fill="#636363">Generate K candidate reasoning traces per task</text>
  <text x="852" y="178" font-size="10" fill="#636363">Deterministic verifier filters exact-match traces only</text>
  <text x="852" y="194" font-size="10" fill="#636363">Zero ground-truth human CoT required</text>

  <!-- Stabilized Low-Rank Crystallization -->
  <rect x="838" y="230" width="306" height="106" fill="#FDF1E8" stroke="#E58343" stroke-width="1.2" rx="0"/>
  <text x="852" y="251" font-size="11" font-weight="600" fill="#1A1A1A">Detached Low-Rank Module (ΔW_0)</text>
  <text x="852" y="269" font-size="10" fill="#333333">W_eff(x) = W_0(x) + α · Π_stab(B A) x</text>
  <text x="852" y="286" font-size="10" fill="#333333">• Zero-init B = 0 → exact base identity (Theorem 4)</text>
  <text x="852" y="302" font-size="10" fill="#333333">• Frobenius-clipped ΔW prevents OOD drift</text>
  <text x="852" y="318" font-size="10" fill="#E58343" font-weight="600">• Detach (α = 0) → bit-exact base restoration</text>

  <!-- Paper 1 Output Exclusion Boundary -->
  <rect x="838" y="360" width="306" height="94" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="852" y="381" font-size="11" font-weight="600" fill="#1A1A1A">Paper 1 Output-Exclusion Boundary</text>
  <text x="852" y="398" font-size="10" fill="#636363">Subtractive gate: Pr[y ∈ B] ≤ N · P_0(B)</text>
  <text x="852" y="414" font-size="10" fill="#636363">Handles behavioral prohibitions (Z_I ≤ 1)</text>
  <text x="852" y="430" font-size="10" fill="#636363">RPER resolves Paper 1's memory-entanglement limit</text>

  <!-- Arrows inside Section 03 -->
  <line x1="991" y1="206" x2="991" y2="230" stroke="#E58343" stroke-width="1.2" marker-end="url(#arr-orange)"/>
  <line x1="991" y1="336" x2="991" y2="360" stroke="#4A4A4A" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- Optional attach/detach feedback arrow from Section 03 to Section 01 -->
  <path d="M 838 283 L 804 283 L 804 494 L 211 494 L 211 454" fill="none" stroke="#E58343" stroke-width="1.2" stroke-dasharray="5,3" marker-end="url(#arr-orange)"/>
  <text x="515" y="510" font-size="10" fill="#E58343" font-weight="600" text-anchor="middle">Optional Reversible Attach (α = 1) / Bit-Exact Detach (α = 0) onto Frozen Backbone</text>

  <!-- ==================== BOTTOM SUMMARY STRIP (4 AXES / LEAN 4) ==================== -->
  <line x1="36" y1="532" x2="1164" y2="532" stroke="#DCDCDC" stroke-width="1"/>
  <rect x="36" y="546" width="272" height="90" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="48" y="566" font-size="10" font-weight="600" fill="#4A7FD4">AXIS X · WORKING STATE</text>
  <text x="48" y="584" font-size="11" font-weight="600" fill="#1A1A1A">O(1) GDN + Window W=512</text>
  <text x="48" y="601" font-size="10" fill="#636363">Constant GPU KV footprint</text>
  <text x="48" y="617" font-size="10" fill="#636363">Lean Thm 2: T ≤ W identity</text>

  <rect x="322" y="546" width="272" height="90" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="334" y="566" font-size="10" font-weight="600" fill="#4C9675">AXIS Y · EXACT ARCHIVE</text>
  <text x="334" y="584" font-size="11" font-weight="600" fill="#1A1A1A">CPU Paged RoPE + Envelope</text>
  <text x="334" y="601" font-size="10" fill="#636363">Exact upper-bound routing</text>
  <text x="334" y="617" font-size="10" fill="#636363">Lean Thm 1 &amp; 5: sound &amp; causal</text>

  <rect x="608" y="546" width="272" height="90" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="620" y="566" font-size="10" font-weight="600" fill="#7E6BC4">AXIS Z · REVOCABILITY</text>
  <text x="620" y="584" font-size="11" font-weight="600" fill="#1A1A1A">1-Bit Block Mask (N=1 Pass)</text>
  <text x="620" y="601" font-size="10" fill="#636363">0.0% leak · 100.0% locality</text>
  <text x="620" y="617" font-size="10" fill="#636363">Lean Thm 3: zero-leak &amp; restore</text>

  <rect x="894" y="546" width="270" height="90" fill="#F5F5F5" stroke="#DCDCDC" stroke-width="1" rx="0"/>
  <text x="906" y="566" font-size="10" font-weight="600" fill="#E58343">AXIS W · SELF-IMPROVEMENT</text>
  <text x="906" y="584" font-size="11" font-weight="600" fill="#1A1A1A">Detached Verified-STaR ΔW</text>
  <text x="906" y="601" font-size="10" fill="#636363">Bit-exact detach to frozen base</text>
  <text x="906" y="617" font-size="10" fill="#636363">Lean Thm 4: zero-init &amp; revoke</text>
</svg>
"""

svg_path = OUT_DIR / "fig1_rper_4d_architecture.svg"
png_path = OUT_DIR / "fig1_rper_4d_architecture.png"
svg_path.write_text(SVG, encoding="utf-8")

doc = fitz.open(str(svg_path))
page = doc[0]
pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
pix.save(str(png_path))
print(f"Rendered {png_path} ({pix.width}x{pix.height})")
