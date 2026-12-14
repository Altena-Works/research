"""
Standalone Preprint v0.3 Builder (EN & JA):
  FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log
  Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

v0.3 additions over v0.2:
  - Pure-Rust CPU-only Lossless Complex-WY-Spec (4-token self-draft verification):
    bit-exact 0.000e0 FP64 diff, 0 argmax mismatches, 4.0x weight-read amortization,
    1.99x Pure-Rust CPU speedup (363.84 us -> 182.77 us)
  - Pure-Rust CPU-only Gauge-Manifold (G=4 shared weights across 16 layers):
    3.16x weight compression (16.00 MB -> 5.06 MB) + strictly flat O(1) Prime-Log SSM
    step latency (1.777 -> 1.769 us across 1k..128k, 0 B state growth)
  - Y-Axis storage trade-off table (RPER Offloaded K/V vs. Source-Text-Only Recompute)
  - Standalone Lean 4.36.0 Theorem 6 (complex_add_normSq_le_two_sum,
    complex_stateflow_damped_bound) — 6 theorem families, 0 sorry, zero Mathlib
  - Figure 5 (Complex-WY-Spec, Gauge-Manifold & O(1) 128k CPU Scaling)
"""
from __future__ import annotations

import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "preprint"
FIG_DIR = ROOT / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
  @page { size: A4; margin: 12.5mm 13.5mm 13.5mm 13.5mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.65pt; line-height: 1.42; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 7px; margin-bottom: 9px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 15.5pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.8pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.7pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 7.5px 11px; margin: 7px 0 9px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 3.5px; }
  .abstract-box p { margin: 0; font-size: 8.25pt; line-height: 1.41; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.2pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 2.5px; margin: 9px 0 4.5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.9pt; font-weight: 600; color: #2E5FA8; margin: 6.5px 0 3px 0; page-break-after: avoid; }
  p { margin: 0 0 4.8px 0; text-align: justify; }
  table { width: 100%; border-collapse: collapse; margin: 3.5px 0 7.5px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.4pt; line-height: 1.32; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 3.8px 5px; border-top: 1.2px solid #1A1A1A; border-bottom: 1.2px solid #1A1A1A; }
  td { padding: 3.5px 5px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.6pt; color: #333333; margin: 4.5px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 5.5px 0 7.5px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.45pt; color: #444444; text-align: left; margin-top: 2.5px; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.7pt; background: #F5F5F5; padding: 0.5px 3px; }
  .refs { font-size: 7.5pt; line-height: 1.33; }
  .refs p { margin-bottom: 2.5px; text-align: left; }
"""


def img_data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")


def render_pdf(html_body: str, out_pdf: Path) -> None:
    full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full_html)
        html_path = tf.name
    try:
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", Path(html_path).as_uri()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    finally:
        os.unlink(html_path)


def audit_pdf(pdf_path: Path) -> tuple[int, int]:
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(pg.get_text("text") for pg in doc)
    pages = len(doc)
    doc.close()
    forbidden = [r"\bcombu\b", r"\bime\b", r"\btaimatsu\b", r"\bmitsuse\b", r"\bdeltastream\b",
                 r"\bastra\b", r"\bfable\b", r"\bcarbon\b", r"\bshinto\b", r"\bbuddhis", r"\bdaimon\b",
                 r"5-paper series", r"five-paper"]
    return pages, sum(len(re.findall(p, txt, re.I)) for p in forbidden)


def build_en() -> str:
    return """
<div class="header-block">
  <h1 class="paper-title">FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control</h1>
  <div class="subtitle">Preprint v0.3 &middot; Pure-Rust + CUDA sm_89 Engine, Lossless Complex-WY-Spec, Gauge-Manifold G=4, H=8&ndash;64 Resonance &amp; Lean 4.36.0 (6 Theorems)</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>We present <b>FourD (v0.3)</b>, a unified tokenizer-free, <i>O</i>(1)-state post-Transformer combining <b>(i)</b> E-CPBC + Hybrid Non-Abelian SU(2) byte patching (zero BPE), <b>(ii)</b> Sub-Nyquist Prime-Log complex recurrence (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>, unconditionally non-resonant mod 2&pi; via unique prime factorization and Gelfond&ndash;Schneider), <b>(iii)</b> 2D-RPER paged global retrieval with 2-bit provenance, and <b>(iv)</b> Prompt-0 latched nullspace-LoRA control with bit-exact detach. In 3-seed from-scratch training on WikiText-2 (equal dropout 0.15, equal 899 B/sample), <b>58.537M FourD</b> beats both <b>59.162M TF+BPE-4k</b> and <b>67.027M TF+BPE-16k</b> on Iso-Bytes (<b>&minus;0.3245 / &minus;0.3339 BPB</b> EN 1&times;/4&times;) and Iso-Clock 90s (<b>&minus;0.1262 / &minus;0.1353 BPB</b>), avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB). Across <i>H</i>&isin;{8,16,32,64}, Prime-Log keeps strictly positive FP32/FP64 Diophantine gaps (0.0167&rarr;0.00106 rad), yielding <b>9.0&times; (K=64)</b> and <b>56.1&times; (K=128)</b> higher pure-phase recall than RoPE Geometric, and <b>99.84%</b> mean 5-script E-CPBC edit resync. <b>New in v0.3 (Pure-Rust CPU-only, zero GPU):</b> (a) lossless 4-token <b>Complex-WY-Spec</b> self-draft verification achieves <b>0.000e0 FP64 max diff</b> (0 argmax mismatches), <b>4.0&times; weight-read amortization</b>, and <b>1.99&times; CPU speedup</b> (363.84&rarr;182.77 &mu;s); (b) <b>Gauge-Manifold (<i>G</i>=4)</b> across 16 layers achieves <b>3.16&times; weight compression</b> (16.00&rarr;5.06 MB) with strictly constant <i>O</i>(1) Prime-Log step latency (1.777&rarr;1.769 &mu;s across 1k&ndash;128k, <b>0 B</b> state growth); (c) explicit Y-axis storage trade-off analysis (RPER K/V offload vs. source-text recompute); and (d) standalone Lean 4.36.0 proofs expand to <b>6 theorem families</b> (adding strictly causal inter-layer <code>StateFlow</code> energy bounds, <code>0 sorry</code>, zero Mathlib), alongside RTX 4080 Pure-Rust + CUDA <code>sm_89</code> kernels at <b>324.0 &mu;s/step</b> (80.2&times; mix+mem speedup at 128k, FFN GEMMs excluded).</p>
</div>

<h2>1. Unified Architecture &amp; Machine-Checked Guarantees (Lean 4.36.0)</h2>
<p>FourD unifies E-CPBC Hybrid SU(2) byte encoding, <i>O</i>(1) Sub-Nyquist Prime-Log Complex SSM (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>), 2D-RPER 2-bit-provenance paged memory, and Prompt-0 reversible control. Companion work (<code>local-intervention-4d v0.3</code>) confirms that a frozen <i>O</i>(1)-state Prime-Log FourD backbone natively supports counterfactual local gating (+23.14 pp vs. reflection harness at 0.743&times; cost; 94.78% vs. 7.53% 4-turn closed-loop survival; 0.00% cross-persona misapplication). Six theorem families are machine-checked in <code>FourD_Unified_Proofs.lean</code> (standalone Lean 4.36.0, zero Mathlib, <code>0 sorry</code>, 0 warnings; discrete <code>Nat</code>/<code>Int</code> algebraic scope):</p>

<div class="tbl-cap"><b>Table 1.</b> Formal theorems verified in <code>FourD_Unified_Proofs.lean</code> (v0.3, 6 theorem families, 0 sorry).</div>
<table>
  <tr><th>ID</th><th>Lean Identifier</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over <code>Nat</code> (algebraic core of Q-linear independence of {&alpha; ln <i>p<sub>h</sub></i>}).</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>|<i>wz</i>|<sup>2</sup>=|<i>w</i>|<sup>2</sup>|<i>z</i>|<sup>2</sup>, damped contraction (|<i>w</i>|<sup>2</sup>&le;1), and exact equivalence between <i>O</i>(1) recurrence and power-series expansion &sum; <i>a<sup>k</sup>u<sub>k</sub></i>.</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation, and identically zero weight for revoked blocks (<code>prov=2</code>).</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td>Bit-exact base recovery when <code>active=false</code> or <code>gate=0</code>, plus exact zero projection onto protected subspace <i>U<sub>r</sub></i>.</td></tr>
  <tr><td>Thm 5</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>Exact sequence-length invariance of FourD's <i>O</i>(1) recurrent state <i>S</i> (excluding lightweight <i>O</i>(<i>T</i>/<i>B</i>) RPER metadata) and strict dominance over <i>O</i>(<i>T</i>) KV caches.</td></tr>
  <tr><td>Thm 6 (v0.3)</td><td><code>complex_add_normSq_le_two_sum</code>, <code>complex_stateflow_damped_bound</code></td><td>Strictly causal 1-pass inter-layer <code>StateFlow</code> transport <i>S&#771;</i> = <i>w S</i><sub>curr</sub> + <i>g S</i><sub>prev</sub> (|<i>w</i>|<sup>2</sup>, |<i>g</i>|<sup>2</sup> &le; 1) obeys |<i>S&#771;</i>|<sup>2</sup> &le; 2|<i>S</i><sub>curr</sub>|<sup>2</sup> + 2|<i>S</i><sub>prev</sub>|<sup>2</sup> unconditionally.</td></tr>
</table>

<h2>2. 3-Seed Training (Colab L4), Resonance Scaling &amp; 5-Script Resync</h2>
<div class="tbl-cap"><b>Table 2.</b> Controlled 3-seed WikiText-2 comparison (mean &plusmn; std, BPB, lower is better; *TF+BPE-16k finished 1,000 steps in 87.9s &le; 90s, so Iso-Bytes and Iso-Clock 90s coincide).</div>
<table>
  <tr><th>Model</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s 1&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>Delta vs. TF+BPE-4k (mean)</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770 (parity)</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<p>Across <i>H</i>&isin;{8,16,32,64}, Prime-Log maintains strictly positive FP32/FP64 Diophantine gaps (<code>0.016684 &rarr; 0.006251 &rarr; 0.002381 &rarr; 0.001064 rad</code>), achieving <b>56.25% (9.0&times;)</b> / <b>43.75% (56.1&times;)</b> Top-1 pure-phase recall vs. RoPE Geometric (6.25% / 0.78%; Uniform Linear slightly edges average recall at 60.94%/45.31% while suffering exact <b>1.0000</b> worst-case aliasing coherence). Zero-vocab E-CPBC achieves <b>99.84% mean 1-byte mid-edit resync</b> across 5 scripts (Japanese UTF-8 <b>100.00%</b>, Rust <b>100.00%</b>, English 99.78%, Python 99.78%, LaTeX Math 99.62%).</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>Figure 1.</b> Left: Pure-phase complex associative recall (<i>K</i>=64@4k, <i>K</i>=128@16k) and <i>H</i>=8..64 FP32 Diophantine gap. Right: Zero-vocab E-CPBC 5-script 1-byte mid-edit resync (99.62%&ndash;100.00%).</div>
</div>

<h2>3. Pure-Rust CPU Efficiency: Complex-WY-Spec, Gauge-Manifold &amp; Y-Axis Trade-Off (v0.3)</h2>
<p>Compiled with <code>rustc -O</code> (zero external crates, zero GPU, <code>bench_fourd_v03_cpu.rs</code>): (1) <b>Lossless Complex-WY-Spec (4-Token Verification)</b> amortizes each weight-matrix row read across 4 draft tokens inside the <i>O</i>(1) Prime-Log recurrence without KV truncation, achieving <b><code>0.000e0</code> FP64 max diff</b>, <b>0 argmax mismatches</b>, <b>4.0&times; weight-read amortization</b>, and <b>1.99&times; CPU speedup</b> (363.84 &mu;s &rarr; 182.77 &mu;s). (2) <b>Gauge-Manifold (<i>G</i>=4 shared bases across 16 layers, <i>D</i>=512, <i>R</i>=16)</b> compresses weights <b>3.16&times;</b> (16.00 MB &rarr; 5.06 MB) at near-parity step latency (1.476 ms vs. 1.404 ms, +5.1% low-rank compute overhead when 16 MB still fits in L3; on larger models exceeding L3, 3.16&times; compression directly reduces DRAM bandwidth), while the <i>O</i>(1) Prime-Log SSM step stays strictly flat across 1k&ndash;128k (<code>1.777, 1.763, 1.767, 1.772, 1.769 &mu;s</code>; <b>0 B</b> state growth).</p>

<div class="fig-box">
  <img src="__F5__" alt="Pure-Rust Complex-WY-Spec, Gauge-Manifold and O(1) 128k Scaling"/>
  <div class="fig-cap"><b>Figure 2.</b> Pure-Rust CPU (<code>rustc -O</code>, zero GPU): Left: 4-token lossless <code>Complex-WY-Spec</code> (1.99&times; speedup, 0.0 FP64 diff) &amp; <code>Gauge-Manifold G=4</code> (3.16&times; weight compression). Right: Strictly flat <i>O</i>(1) Prime-Log SSM step latency across 1k&ndash;128k (0 B state growth).</div>
</div>

<div class="tbl-cap"><b>Table 3.</b> Y-Axis long-context storage trade-off at <i>T</i>=128k (RPER Offloaded K/V vs. Source-Text-Only Recompute) &amp; RTX 4080 Pure-Rust + CUDA <code>sm_89</code> reference (mix+mem path only; shared FFN GEMMs excluded).</div>
<table>
  <tr><th>Subsystem / Design Choice</th><th>Memory / Bandwidth Profile</th><th>Revocation / Parity &amp; Measured Latency</th></tr>
  <tr><td><b>Y-Axis Option A: RPER Offloaded K/V</b></td><td>~4.0 GB pinned Host RAM + ~8.0 MB GPU envelopes (128k)</td><td><i>O</i>(1) 2-bit mask (<code>&minus;&infin;</code>), 0 recompute; <b>244.8 &mu;s</b> @ 128k (108.4&times; vs. Full Attn)</td></tr>
  <tr><td><b>Y-Axis Option B: Source-Text Recompute</b></td><td>~0.5 MB raw UTF-8 text (0 Host KV RAM)</td><td><i>O</i>(<i>M</i>) prefill per retrieved doc; trivial text deletion (best for ultra-low-RAM edge)</td></tr>
  <tr class="hl"><td><b>RTX 4080 Unified E2E Mix+Mem Path</b></td><td>160.0 KB/layer <i>O</i>(1) SSM + 1,056-tok 2D-RPER</td><td><b>324.0 &mu;s/step</b> (80.2&times; vs. 25,987 &mu;s ref); 36L detach <b>0.00000000</b>; E-CPBC <b>5.70 GB/s</b></td></tr>
</table>

<h2>4. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> (1) From-scratch GPU training is currently validated at 58.5M on 10.94 MB WikiText-2; multi-billion multilingual pretraining and <i>O</i>(log <i>n<sub>c</sub></i>) parallel complex scan training speedup remain next-stage GPU work. (2) Pure-Rust <code>Gauge-Manifold G=4</code> at <i>D</i>=512 (16 MB dense) fits inside desktop L3 cache, so its immediate measured win is 3.16&times; weight compression (+5.1% step time); L3 bandwidth speedups manifest at larger widths exceeding cache capacity. (3) The 80.2&times;/108.4&times; RTX 4080 speedups isolate sequence-mixing and memory kernels (excluding shared FFN GEMMs). Together, FourD v0.3 unifies superior 3-seed sample/clock efficiency, <i>H</i>=8..64 non-resonance, 99.84% 5-script edit resync, lossless 0.0-diff <code>Complex-WY-Spec</code>, 3.16&times; <code>Gauge-Manifold</code> compression, and 6 machine-checked Lean 4.36.0 theorem families.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. &nbsp; [2] T. Dao and A. Gu, <i>Mamba-2</i>, ICML 2024. &nbsp; [3] S. Yang et al., <i>Gated Delta Networks</i>, ICLR 2025. &nbsp; [4] A. Pagnoni et al., <i>Byte Latent Transformer</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest</i>, ICML 2024. &nbsp; [6] G. Xiao et al., <i>StreamingLLM</i>, ICLR 2024. &nbsp; [7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 1966. &nbsp; [8] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def build_ja() -> str:
    return """
<div class="header-block">
  <h1 class="paper-title">FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer</h1>
  <div class="subtitle">プレプリント v0.3 &middot; Pure-Rust + CUDA sm_89・無損失 Complex-WY-Spec・Gauge-Manifold G=4・H=8&ndash;64 共鳴 ＆ Lean 4.36.0（6 定理群）</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>トークナイザ不要・<i>O</i>(1) 状態ポスト Transformer <b>FourD（v0.3）</b>を提示する。FourD は (i) E-CPBC + 非可換 SU(2) バイトパッチ符号化、(ii) Sub-Nyquist 素数対数複素再帰（&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>、無条件 mod 2&pi; 非共鳴）、(iii) 2-bit 出所管理付き 2D-RPER 疎検索、(iv) Prompt-0 可逆制御を統合する。WikiText-2 全量 3-seed 学習で <b>58.537M FourD</b> は <b>59.162M TF+BPE-4k</b>・<b>67.027M TF+BPE-16k</b> を Iso-Bytes（<b>&minus;0.3245 / &minus;0.3339 BPB</b>）および Iso-Clock 90 秒（<b>&minus;0.1262 / &minus;0.1353 BPB</b>）で圧倒し、<i>H</i>=8..64 共鳴スケーリング（RoPE 比 <b>9.0&times;/56.1&times;</b> 純位相想起）・5 言語 E-CPBC 編集再同期（平均 <b>99.84%</b>）を実証した。<b>v0.3 新規拡張（Pure-Rust CPU 単体・GPU 不使用）：</b>(a) 無損失 4 トークン自己ドラフト検証 <b>Complex-WY-Spec</b> で <b>FP64 誤差 0.000e0</b>（argmax 不一致 0）・重み読込み <b>4.0&times; 償却</b>・CPU <b>1.99&times; 高速化</b>（363.84&rarr;182.77 &mu;s）、(b) 16 層 <b>Gauge-Manifold（<i>G</i>=4）</b>で <b>3.16&times; 重み圧縮</b>（16.00&rarr;5.06 MB）と 1k&ndash;128k 厳密平坦 <i>O</i>(1) 遅延（1.777&rarr;1.769 &mu;s・状態増分 <b>0 B</b>）、(c) Y 軸記憶の RPER K/V オフロード対原文再計算トレードオフ整理、および (d) Lean 4.36.0 <b>6 定理群</b>（厳密因果層間 <code>StateFlow</code> エネルギー有界性を追加・<code>0 sorry</code>・Mathlib ゼロ）を検証した。</p>
</div>

<h2>1. 統合アーキテクチャ ＆ Lean 4.36.0 形式検証（6 定理群・0 sorry）</h2>
<p>姉妹研究（<code>local-intervention-4d v0.3</code>）において、凍結 <i>O</i>(1) 状態 Prime-Log FourD 基盤上で反実仮想局所ゲート（対 H1 +23.14 pp・0.743&times; 費用、閉ループ 4 ターン 94.78% vs 7.53%、Cross-Persona 誤適用 0.00%）がネイティブ動作することも実証済である。全 6 定理群は離散 <code>Nat</code>/<code>Int</code> モデル上でスタンドアロン Lean 4.36.0 検証済：</p>
<div class="tbl-cap"><b>表 1.</b> <code>FourD_Unified_Proofs.lean</code>（v0.3）の機械検証済み 6 定理群（0 sorry・0 警告・Mathlib ゼロ）。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>任意有限リストの互いに素な素数べき積の一意性（{&alpha; ln <i>p<sub>h</sub></i>} の <b>Q</b>-線形独立性の代数的核心）。</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>ノルム乗法性、減衰縮小性（|<i>w</i>|<sup>2</sup>&le;1）、<i>O</i>(1) 単ステップ再帰とべき級数展開の代数同値性。</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（<code>prov=2</code>）の寄与恒等ゼロ。</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td><code>active=false</code> / <code>gate=0</code> での厳密復帰、および保護部分空間 <i>U<sub>r</sub></i> への射影ゼロ。</td></tr>
  <tr><td>Thm 5</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>FourD の <i>O</i>(1) 再帰状態量 <i>S</i>（軽量 <i>O</i>(<i>T</i>/<i>B</i>) RPER メタデータ別計上）の系列長不変性と KV 優位。</td></tr>
  <tr><td>Thm 6 (v0.3)</td><td><code>complex_add_normSq_le_two_sum</code>, <code>complex_stateflow_damped_bound</code></td><td>厳密因果 1 パス層間 <code>StateFlow</code> 輸送 <i>S&#771;</i>=<i>wS</i><sub>curr</sub>+<i>gS</i><sub>prev</sub>（|<i>w</i>|<sup>2</sup>,|<i>g</i>|<sup>2</sup>&le;1）の無条件エネルギー有界性 |<i>S&#771;</i>|<sup>2</sup>&le;2|<i>S</i><sub>curr</sub>|<sup>2</sup>+2|<i>S</i><sub>prev</sub>|<sup>2</sup>。</td></tr>
</table>

<h2>2. 3-Seed 学習比較・共鳴スケーリング・5 言語編集再同期</h2>
<div class="tbl-cap"><b>表 2.</b> WikiText-2 全量 3-Seed 厳密比較（平均 &plusmn; 標準偏差、BPB；*TF+BPE-16k は 87.9 秒 &le; 90 秒完了のため Iso-Bytes と Iso-Clock 90s が一致）。</div>
<table>
  <tr><th>モデル</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s 1&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>TF+BPE-4k 比（平均差）</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770（分散内互角）</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<p><i>H</i>=8..64 で Prime-Log は正の FP32/FP64 ギャップ（0.016684&rarr;0.001064 rad）を維持し純位相連想想起で RoPE 比 <b>9.0&times;/56.1&times;</b>（一様線形は平均僅差上回るが最悪干渉 1.0000 崩壊）。語彙ゼロ E-CPBC の 5 言語 1 バイト途中挿入再同期率は平均 <b>99.84%</b>（日本語・Rust 100.00%）。</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>図 1.</b> 左：純位相複素連想想起と <i>H</i>=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC 5 言語 1 バイト途中挿入再同期率（99.62%&ndash;100.00%）。</div>
</div>

<h2>3. Pure-Rust CPU 効率：Complex-WY-Spec・Gauge-Manifold・Y 軸記憶対比（v0.3）</h2>
<p>Pure-Rust CPU 単体（<code>rustc -O</code>・外部クレート・GPU ゼロ、<code>bench_fourd_v03_cpu.rs</code>）：(1) <b>無損失 Complex-WY-Spec（4 トークン検証）</b>は 1 回の重み読込みで 4 ドラフトを <i>O</i>(1) 複素再帰へ一括通し、<b><code>0.000e0</code> FP64 誤差</b>・argmax 不一致 <b>0</b>・重み読込み <b>4.0&times; 償却</b>・CPU <b>1.99&times; 高速化</b>（363.84&rarr;182.77 &mu;s）を実証。(2) <b>Gauge-Manifold（16 層・<i>G</i>=4・<i>D</i>=512・<i>R</i>=16）</b>は重みを <b>3.16&times; 圧縮</b>（16.00&rarr;5.06 MB；16 MB が L3 内に収まる本幅では計算比 1.476 vs 1.404 ms [+5.1%] で、L3 超過規模で帯域高速化へ直結）しつつ、Prime-Log <i>O</i>(1) 状態ステップは 1k&ndash;128k で厳密平坦（<code>1.777&rarr;1.769 &mu;s</code>・状態増分 <b>0 B</b>）を維持した。</p>

<div class="fig-box">
  <img src="__F5__" alt="Pure-Rust Complex-WY-Spec, Gauge-Manifold and O(1) 128k Scaling"/>
  <div class="fig-cap"><b>図 2.</b> Pure-Rust CPU 実測：左＝無損失 4 トークン <code>Complex-WY-Spec</code>（1.99&times;・0.0 誤差）と <code>Gauge-Manifold G=4</code>（3.16&times; 圧縮）。右＝1k&ndash;128k で厳密平坦な <i>O</i>(1) 複素 SSM 遅延（状態増分 0 B）。</div>
</div>

<div class="tbl-cap"><b>表 3.</b> 128k 文脈での Y 軸記憶設計トレードオフ（RPER K/V オフロード対原文再計算）および RTX 4080 Pure-Rust + CUDA <code>sm_89</code> 参照値（系列混合・記憶パス単体、共通 FFN GEMM 除外）。</div>
<table>
  <tr><th>サブシステム／設計選択</th><th>メモリ・帯域プロファイル</th><th>撤回・パリティ・実測遅延</th></tr>
  <tr><td><b>Y 軸案 A：RPER K/V オフロード</b></td><td>Host RAM ~4.0 GB + GPU 包絡線 ~8.0 MB（128k）</td><td><i>O</i>(1) 2-bit 遮断（<code>&minus;&infin;</code>）・再計算 0；<b>244.8 &mu;s</b>@128k（Full Attn 比 108.4&times;）</td></tr>
  <tr><td><b>Y 軸案 B：原文のみ保持・再計算</b></td><td>生 UTF-8 原文 ~0.5 MB（Host KV RAM ゼロ）</td><td>検索文書毎 <i>O</i>(<i>M</i>) 再計算；原文削除のみで即時撤回（超省メモリ端末向け）</td></tr>
  <tr class="hl"><td><b>RTX 4080 統合 E2E 混合＋記憶パス</b></td><td>160.0 KB/層 <i>O</i>(1) SSM + 1,056-tok 2D-RPER</td><td><b>324.0 &mu;s/step</b>（25,987 &mu;s 基準比 80.2&times;）；36 層脱着 <b>0.00000000</b>；E-CPBC <b>5.70 GB/s</b></td></tr>
</table>

<h2>4. 誠実な限界と結論</h2>
<p><b>限界：</b>(1) GPU ゼロから学習は 58.5M・10.94 MB 規模であり、数十億規模多言語学習および <i>O</i>(log <i>n<sub>c</sub></i>) 並列複素スキャンによる訓練壁時計逆転は次回 GPU 工程の課題である。(2) <i>D</i>=512 の <code>Gauge-Manifold G=4</code> は密重み 16 MB が L3 内に収まるため主利点は 3.16&times; 圧縮（+5.1% 計算時間）であり、L3 超過幅で帯域高速化が顕在化する。(3) 80.2&times;/108.4&times; は系列混合・記憶パス単体の計測である。以上により FourD v0.3 は 3-seed 優位、<i>H</i>=8..64 非共鳴、5 言語 99.84% 再同期、無損失 0.0 誤差 <code>Complex-WY-Spec</code>、3.16&times; <code>Gauge-Manifold</code> 圧縮、および Lean 4.36.0 6 定理群を統合実証した。</p>

<h2>参考文献</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. &nbsp; [2] T. Dao and A. Gu, <i>Mamba-2</i>, ICML 2024. &nbsp; [3] S. Yang et al., <i>Gated Delta Networks</i>, ICLR 2025. &nbsp; [4] A. Pagnoni et al., <i>Byte Latent Transformer</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest</i>, ICML 2024. &nbsp; [6] G. Xiao et al., <i>StreamingLLM</i>, ICLR 2024. &nbsp; [7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 1966. &nbsp; [8] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def main() -> None:
    en_pdf = OUT_DIR / "FourD_v0_3_EN.pdf"
    ja_pdf = OUT_DIR / "FourD_v0_3_JA.pdf"
    reps = {
        "__F4__": img_data_uri("fig4_fourd_v02_multilingual_and_scaling.png"),
        "__F5__": img_data_uri("fig5_fourd_v03_spec_and_gauge_manifold.png"),
    }
    en_html, ja_html = build_en(), build_ja()
    for k, v in reps.items():
        en_html = en_html.replace(k, v)
        ja_html = ja_html.replace(k, v)
    render_pdf(en_html, en_pdf)
    render_pdf(ja_html, ja_pdf)
    p_en, h_en = audit_pdf(en_pdf)
    p_ja, h_ja = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {p_en} pages | AUDIT_HITS={h_en}")
    print(f"[JA] {ja_pdf.name}: {p_ja} pages | AUDIT_HITS={h_ja}")
    assert h_en == 0 and h_ja == 0, "Forbidden term detected in PDF!"


if __name__ == "__main__":
    main()
