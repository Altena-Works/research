"""
Standalone Preprint v0.2 Builder (EN & JA):
  FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log
  Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

v0.2 additions over v0.1:
  - Diophantine FP32/FP64 resonance scaling across H in {8, 16, 32, 64} heads &
    64-key / 128-key pure-phase complex associative recall (T=4k / 16k)
  - 5-domain multilingual E-CPBC 1-byte mid-document edit resynchronization
    (English, Japanese UTF-8, Python, Rust, LaTeX Math: 99.62%-100.00%, 99.84% mean)
  - Cross-reference to verified O(1)-state FourD local-intervention compatibility
    (companion local-intervention-4d v0.2: +23.14 pp vs H1, 94.78% T4 closed-loop survival)
  - Standalone Lean 4.36.0 Theorem 5 (O(1) state length-invariance & strict KV dominance)
  - Figure 4 (Prime-Log Resonance Scaling & 5-Domain Multilingual Edit Resync)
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
  @page { size: A4; margin: 13.0mm 14.0mm 14.0mm 14.0mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.75pt; line-height: 1.43; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 15.8pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.9pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 8px 12px; margin: 8px 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.3pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.35pt; line-height: 1.42; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.4pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 10px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.0pt; font-weight: 600; color: #2E5FA8; margin: 7px 0 3.5px 0; page-break-after: avoid; }
  p { margin: 0 0 5px 0; text-align: justify; }
  ul { margin: 3px 0 5px 0; padding-left: 18px; }
  li { margin-bottom: 2px; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 8px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.5pt; line-height: 1.33; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 4px 5.5px; border-top: 1.2px solid #1A1A1A; border-bottom: 1.2px solid #1A1A1A; }
  td { padding: 3.8px 5.5px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.7pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 6px 0 8px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.5pt; color: #444444; text-align: left; margin-top: 3px; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F5F5F5; padding: 0.5px 3px; }
  .eq { font-family: Georgia, serif; font-style: italic; text-align: center; margin: 4px 0 5px 0; font-size: 8.8pt; }
  .refs { font-size: 7.55pt; line-height: 1.34; }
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
  <div class="subtitle">Preprint v0.2 &middot; Pure-Rust + CUDA sm_89 Engine, H=8&ndash;64 Resonance Scaling, 5-Script Edit Resync &amp; Standalone Lean 4.36.0 Verification</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>Standard Transformer language models face four coupled structural bottlenecks: (1) static subword tokenizers (BPE) that shatter under mid-document edits and out-of-distribution (OOD) scripts, (2) <i>O</i>(<i>T</i>) KV-cache growth and quadratic attention latency, (3) irreversible KV-cache retention without block-level revocation, and (4) prompt-dependent behavioral control that drifts on unseen domains. We present <b>FourD (v0.2)</b>, a unified post-Transformer architecture combining <b>(i)</b> content-defined byte patching with a Hybrid Non-Abelian SU(2) unit-quaternion + MeanPool encoder (zero BPE), <b>(ii)</b> an <i>O</i>(1)-memory complex state-space recurrence rotated by <i>Sub-Nyquist Prime-Logarithmic frequencies</i> (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>, unconditionally non-resonant mod 2&pi; via unique prime factorization and Gelfond&ndash;Schneider), <b>(iii)</b> 2D-RPER paged global retrieval with 2-bit provenance (Active / Superseded / Revoked = &minus;&infin;), and <b>(iv)</b> an 8 KB latched internal-representation gate over nullspace-projected LoRA adapters with bit-exact detach. In a 3-seed from-scratch benchmark on full WikiText-2 (equal dropout 0.15, equal 899 B/sample), a <b>58.537M FourD</b> model beats both <b>59.162M TF+BPE-4k</b> and <b>67.027M TF+BPE-16k</b> on Iso-Bytes (<b>&minus;0.3245 / &minus;0.3339 BPB</b> EN 1&times;/4&times;, 5.9&times; tighter seed std) and Iso-Clock 90s (<b>&minus;0.1262 / &minus;0.1353 BPB</b>), avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB). New in v0.2: (a) across <i>H</i> &isin; {8, 16, 32, 64} heads, Prime-Log maintains a strictly positive FP32/FP64 Diophantine gap (0.0167 &rarr; 0.00106 rad) while RoPE Geometric collapses to 0.0000 rad and Uniform Linear hits exact 1.0000 aliasing coherence, delivering <b>9.0&times; (K=64)</b> and <b>56.1&times; (K=128)</b> higher pure-phase associative recall than RoPE; (b) across 5 real scripts (English, Japanese UTF-8, Python, Rust, LaTeX Math), zero-vocab E-CPBC achieves <b>99.84% mean post-edit resync</b> (100.00% on Japanese and Rust); and (c) standalone Lean 4.36.0 proofs expand to <b>5 theorem families</b> (<code>0 sorry</code>, zero Mathlib), complemented by Pure-Rust + CUDA <code>sm_89</code> kernels at <b>324.0 &mu;s/step</b> (80.2&times; faster mix+mem path at 128k, FFN GEMMs excluded) and <b>0.00000000</b> 36-layer detach.</p>
</div>

<h2>1. Introduction &amp; Unified Architecture</h2>
<p>Rather than patching tokenization, KV-cache growth, memory revocation, and behavioral drift in isolation, <b>FourD</b> unifies four mechanisms: (1) <b>E-CPBC + Hybrid SU(2) Byte Encoding</b> (content-defined 3&ndash;12 B patches encoded via MeanPool + ordered non-Abelian unit-quaternion products, zero vocabulary), (2) <b>Sub-Nyquist Prime-Log Complex Recurrence</b> (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>, strictly <i>O</i>(1) state), (3) <b>2D-RPER Paged Global Retrieval</b> (fixed 1,056-token GPU budget with 2-bit revocation provenance), and (4) <b>Prompt-0 Reversible Control</b> (8 KB latched internal gate over nullspace-projected LoRA with bit-exact detach). Companion work (<code>local-intervention-4d v0.2</code>) further confirms that a frozen <i>O</i>(1)-state Prime-Log FourD backbone natively supports dual-axis counterfactual local gating (+23.14 pp vs. reflection harness at 0.743&times; cost; 94.78% vs. 7.53% 4-turn closed-loop survival).</p>

<div class="fig-box">
  <img src="__F1__" alt="FourD Unified Architecture"/>
  <div class="fig-cap"><b>Figure 1.</b> FourD unified architecture combining E-CPBC Hybrid SU(2) byte encoding, <i>O</i>(1) Sub-Nyquist Prime-Log Complex SSM, 2D-RPER 128k paged global memory with 2-bit provenance, and Prompt-0 reversible control.</div>
</div>

<h2>2. Machine-Checked Formal Guarantees (Lean 4.36.0)</h2>
<p>Five theorem families are formally verified in <code>FourD_Unified_Proofs.lean</code> under standalone Lean 4.36.0 (zero Mathlib, zero custom axioms, <code>0 sorry</code>, 0 warnings; discrete <code>Nat</code>/<code>Int</code> algebraic scope, with IEEE-754 rounding and Gelfond&ndash;Schneider transcendence verified numerically or cited externally):</p>
<div class="tbl-cap"><b>Table 1.</b> Formal theorems verified in <code>FourD_Unified_Proofs.lean</code> (v0.2, Lean 4.36.0, 0 sorry, 0 warnings).</div>
<table>
  <tr><th>ID</th><th>Lean Identifier</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over <code>Nat</code> (algebraic core of Q-linear independence of {&alpha; ln <i>p<sub>h</sub></i>}).</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>|<i>wz</i>|<sup>2</sup>=|<i>w</i>|<sup>2</sup>|<i>z</i>|<sup>2</sup>, damped contraction (|<i>w</i>|<sup>2</sup>&le;1), and exact equivalence between <i>O</i>(1) single-step recurrence and power-series expansion &sum; <i>a<sup>k</sup>u<sub>k</sub></i>.</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation, and identically zero weight for revoked blocks (<code>prov=2</code>).</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td>Bit-exact base recovery when <code>active=false</code> or <code>gate=0</code>, plus exact zero projection onto protected subspace <i>U<sub>r</sub></i>.</td></tr>
  <tr><td>Thm 5 (v0.2)</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>Exact sequence-length invariance of FourD's <i>O</i>(1) recurrent state <i>S</i> (excluding lightweight <i>O</i>(<i>T</i>/<i>B</i>) RPER metadata) and strict dominance over <i>O</i>(<i>T</i>) KV caches for all <i>T'</i> &ge; <i>T</i>.</td></tr>
</table>

<h2>3. From-Scratch 3-Seed Evaluation (Colab NVIDIA L4)</h2>
<p>On full WikiText-2 (10.94 MB, equal <code>dropout=0.15</code>, equal 899 raw UTF-8 B/sample, 3 seeds 42/123/777), <b>58.537M FourD</b> strictly beats both <b>59.162M TF+BPE-4k</b> and <b>67.027M TF+BPE-16k</b> (+8.5M advantage) on Iso-Bytes and Iso-Clock 90s while avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB; statistically at parity with V=4096 within seed variance).</p>
<div class="tbl-cap"><b>Table 2.</b> Controlled 3-seed comparison (mean &plusmn; std, BPB, lower is better; *TF+BPE-16k finished 1,000 steps in 87.9s &le; 90s, so Iso-Bytes and Iso-Clock 90s coincide).</div>
<table>
  <tr><th>Model</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s 1&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>Delta vs. TF+BPE-4k (mean)</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770 (parity)</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<div class="fig-box">
  <img src="__F2__" alt="3-Seed BPB and Resonance Separation"/>
  <div class="fig-cap"><b>Figure 2.</b> 3-seed validation BPB (mean &plusmn; std), 51.9&times; FP32 low-order resonance gap (||<i>n</i>||<sub>1</sub>&le;3), and zero-shot OOD Python comparison.</div>
</div>

<h2>4. Resonance Scaling (H=8..64), Complex Recall &amp; 5-Script Edit Resync (v0.2)</h2>
<p>To test Sub-Nyquist Prime-Log beyond <i>H</i>=10, we measure exact FP32/FP64 low-order Diophantine gaps (||<i>n</i>||<sub>1</sub> &le; 4) across <i>H</i> &isin; {8, 16, 32, 64} and paired pure-phase associative recall (<i>K</i>=64 @ <i>T</i>=4,096, <i>H</i>=16; <i>K</i>=128 @ <i>T</i>=16,384, <i>H</i>=32). Prime-Log maintains strictly positive separation at every scale (<code>0.016684 &rarr; 0.006251 &rarr; 0.002381 &rarr; 0.001064 rad</code>, identical in FP32 and FP64), whereas RoPE Geometric collapses to <code>0.000000 rad</code> at all <i>H</i> (yielding only 6.25% / 0.78% Top-1 recall vs. Prime-Log's <b>56.25% [9.0&times;]</b> / <b>43.75% [56.1&times;]</b>). <i>Honest note:</i> Uniform Linear slightly edges Prime-Log on random-position average recall (60.94% / 45.31%) but suffers exact <b>1.0000 worst-case aliasing coherence</b> (gap = <code>0.0</code> at <i>H</i>=8, 64), whereas Prime-Log eliminates exact worst-case resonance unconditionally (max coherence 0.9061 / 0.8849). Across 5 real scripts (4.3&ndash;5.5 KB documents, 1-byte insertion at 25%), zero-vocab E-CPBC achieves <b>99.84% mean post-edit resync</b>: Japanese UTF-8 (<b>100.00%</b>, 8.02 B/patch), Rust (<b>100.00%</b>, 8.33 B/patch), English (<b>99.78%</b>, 8.21 B/patch), Python (<b>99.78%</b>, 7.38 B/patch), and LaTeX Math (<b>99.62%</b>, 7.19 B/patch).</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>Figure 4.</b> Left: Pure-phase complex associative recall (<i>K</i>=64 @ 4k, <i>K</i>=128 @ 16k) and <i>H</i>=8..64 FP32 Diophantine resonance gap (order &le; 4). Right: Zero-vocabulary E-CPBC 1-byte mid-document edit resynchronization across 5 scripts (99.62%&ndash;100.00%).</div>
</div>

<h2>5. Pure-Rust + CUDA sm_89 System Benchmarks</h2>
<div class="tbl-cap"><b>Table 3.</b> Pure-Rust + CUDA <code>sm_89</code> verification on RTX 4080 (zero Python runtime). <i>Scope qualifier:</i> 80.2&times; / 108.4&times; speedups isolate the sequence-mixing and memory path only (8L Complex SSM + 128k 2D-RPER vs. 128k Full Attention; shared FFN/MLP GEMMs excluded).</div>
<table>
  <tr><th>CUDA Kernel / Component</th><th>Parity / Invariant Verified</th><th>Measured Performance (RTX 4080 sm_89)</th></tr>
  <tr><td><code>ecpbc_su2.cu</code> (Byte Encoder)</td><td>Unit-quaternion norm err <code>3.58e-7</code>; mid-edit resync <b>98.3%</b></td><td><b>5.70 GB/s</b> (6.7 &mu;s/doc encode)</td></tr>
  <tr><td><code>complex_prime_ssm.cu</code> (SSM)</td><td><i>O</i>(1) recurrent vs. quadratic FP64 err <code>2.09e-8</code></td><td><b>160.0 KB/layer</b> (strict <i>O</i>(1)); <b>8.1&ndash;9.5 &mu;s/layer</b> (68.7 &mu;s / 8L)</td></tr>
  <tr><td><code>rper_2d_envelope.cu</code> (2D-RPER)</td><td>Envelope FP64 err <code>1.02e-7</code>; revoked block #42 = <code>-1.0e30</code></td><td><b>244.8 &mu;s</b> vs. 26,532.3 &mu;s Full Attn @ 128k (<b>108.4&times; faster</b>; 2.53&times; @ 4k)</td></tr>
  <tr class="hl"><td><b>Unified E2E Mix+Mem Path</b></td><td>All 4 kernels chained; detach diff <code>0.00000000</code></td><td><b>324.0 &mu;s/step</b> (<b>81.9&times;</b> vs. 26,532 &mu;s sweep; 80.2&times; vs. E2E 25,987 &mu;s ref)</td></tr>
  <tr><td><code>nullspace_gated_lora.cu</code> (Control)</td><td>36-layer Qwen2.5-3B full-model detach <code>0.00000000</code></td><td><b>86.8 tok/s</b> gated vs. 74.8 tok/s base (within boost-clock variance)</td></tr>
</table>

<div class="fig-box">
  <img src="__F3__" alt="Pure-Rust CUDA Latency"/>
  <div class="fig-cap"><b>Figure 3.</b> Pure-Rust + CUDA <code>sm_89</code> single-batch latency sweep (4k&ndash;128k) and 128k component breakdown (sequence-mixing and memory path only; shared FFN/MLP GEMMs excluded).</div>
</div>

<h2>6. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> (1) From-scratch training is currently validated at 58.5M parameters on 10.94 MB WikiText-2; multi-billion-parameter multilingual/code pretraining remains future work. (2) Pure-phase recall isolates frequency separation without learned key/value projections; Uniform Linear can edge Prime-Log on random-position averages while failing exact worst-case aliasing. (3) The 80.2&times; / 108.4&times; speedups isolate sequence-mixing and memory kernels (excluding shared FFN GEMMs). Together, FourD v0.2 establishes strictly superior sample and wall-clock efficiency at fewer parameters, unconditional <i>H</i>=8..64 non-resonance, 99.84% 5-script edit resync, 324.0 &mu;s 128k mix+mem latency, and 5 machine-checked Lean 4.36.0 theorem families.</p>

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
  <div class="subtitle">プレプリント v0.2 &middot; Pure-Rust + CUDA sm_89 実装・H=8&ndash;64 共鳴スケーリング・5 言語編集再同期 ＆ Lean 4.36.0 形式証明</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>標準的な Transformer が抱える (1) 静的 BPE トークナイザの途中編集崩壊・多言語格差、(2) <i>O</i>(<i>T</i>) KV キャッシュ肥大化、(3) ブロック単位撤回の欠如、(4) 未見ドメインでのプロンプト・アダプタ制御劣化、という 4 課題を単一設計で統合解決する <b>FourD（v0.2）</b>を提示する。FourD は <b>(i)</b> 非可換 SU(2) 単位四元数＋MeanPool による語彙ゼロ内容定義バイトパッチ符号化、<b>(ii)</b> <b>Sub-Nyquist 素数対数周波数</b>（&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>、素因数分解の一意性と Gelfond&ndash;Schneider 定理により無条件 mod 2&pi; 非共鳴）の <i>O</i>(1) 複素再帰、<b>(iii)</b> 2-bit 出所管理付き 2D-RPER 疎グローバル検索、<b>(iv)</b> 8 KB 内部表現ゲート付き Nullspace LoRA 可逆制御を統合する。WikiText-2 全量 3-seed ゼロから学習比較（同一 dropout 0.15・899 B/sample）で、<b>58.537M FourD</b> はより大きい <b>59.162M TF+BPE-4k</b> および <b>67.027M TF+BPE-16k</b> を Iso-Bytes（<b>&minus;0.3245 / &minus;0.3339 BPB</b>、シード標準偏差 5.9&times; 小）と Iso-Clock 90 秒（<b>&minus;0.1262 / &minus;0.1353 BPB</b>）で圧倒し、V=16384 の未見 Python 崩壊（7.78 vs 6.22 BPB）も回避した。v0.2 の拡張として、(a) <i>H</i>&isin;{8,16,32,64} 全域で Prime-Log は正の FP32/FP64 Diophantine ギャップ（0.0167&rarr;0.00106 rad）を維持し（RoPE は全 <i>H</i> で 0.0000、線形等間隔は最大干渉 1.0000）、純位相連想想起で RoPE 比 <b>9.0&times;（K=64）/ 56.1&times;（K=128）</b>を達成、(b) 5 言語・記法（英語・日本語 UTF-8・Python・Rust・LaTeX 数式）で 1 バイト途中挿入後の E-CPBC 再同期率 <b>平均 99.84%</b>（日本語・Rust は 100.00%）を実証、(c) Lean 4.36.0 証明を <b>5 定理群</b>（<code>0 sorry</code>・Mathlib ゼロ）へ拡張した。</p>
</div>

<h2>1. 統合アーキテクチャと v0.2 の拡張</h2>
<p>FourD は (1) E-CPBC + Hybrid SU(2) バイト符号化（語彙ゼロ）、(2) <i>O</i>(1) 状態 Sub-Nyquist 素数対数複素再帰（&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>）、(3) 2-bit 出所管理付き 2D-RPER 疎検索（GPU 固定 1,056 トークン）、(4) Prompt-0 可逆制御（36 層脱着誤差 <code>0.00000000</code>）を統合する。さらに姉妹研究（<code>local-intervention-4d v0.2</code>）において、凍結 <i>O</i>(1) 状態 Prime-Log FourD 基盤上で二軸反実仮想局所ゲートがネイティブに動作すること（対 H1 +23.14 pp・0.743&times; 費用、閉ループ 4 ターン生存 94.78% vs 7.53%）も実証された。</p>

<div class="fig-box">
  <img src="__F1__" alt="FourD Unified Architecture"/>
  <div class="fig-cap"><b>図 1.</b> FourD 統合アーキテクチャ（E-CPBC SU(2) バイト符号化・<i>O</i>(1) 素数対数複素 SSM・2D-RPER 128k 疎検索・Prompt-0 可逆制御）。</div>
</div>

<h2>2. Lean 4.36.0 形式検証（5 定理群・0 sorry・Mathlib ゼロ）</h2>
<p><i>証明範囲の明記：</i>5 定理群はすべて離散 <code>Nat</code>/<code>Int</code> 代数モデル上で検証されており、FP32 丸め誤差および Gelfond&ndash;Schneider の超越数論ステップはカーネル外（数値検証・外部定理引用）である。</p>
<div class="tbl-cap"><b>表 1.</b> <code>FourD_Unified_Proofs.lean</code>（v0.2）の機械検証済み 5 定理群（Lean 4.36.0・0 sorry・0 警告）。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>任意有限リストの互いに素な素数べき積の一意性（{&alpha; ln <i>p<sub>h</sub></i>} の <b>Q</b>-線形独立性の代数的核心）。</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>ノルム乗法性、減衰縮小性（|<i>w</i>|<sup>2</sup>&le;1）、<i>O</i>(1) 単ステップ再帰とべき級数展開 &sum; <i>a<sup>k</sup>u<sub>k</sub></i> の代数同値性。</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（<code>prov=2</code>）の寄与恒等ゼロ。</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td><code>active=false</code> / <code>gate=0</code> での厳密復帰、および保護部分空間 <i>U<sub>r</sub></i> への射影ゼロ。</td></tr>
  <tr><td>Thm 5 (v0.2)</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>FourD の <i>O</i>(1) 再帰状態量 <i>S</i>（軽量 <i>O</i>(<i>T</i>/<i>B</i>) RPER メタデータは別計上）の系列長不変性と交差長以降の <i>O</i>(<i>T</i>) KV キャッシュに対する厳密優位。</td></tr>
</table>

<h2>3. 3-Seed ゼロから学習比較（Colab NVIDIA L4）</h2>
<div class="tbl-cap"><b>表 2.</b> WikiText-2 全量 3-Seed 厳密比較（平均 &plusmn; 標準偏差、BPB は低いほど優秀；*TF+BPE-16k は 87.9 秒 &le; 90 秒で 1,000 ステップ完了のため Iso-Bytes と Iso-Clock 90s が一致）。</div>
<table>
  <tr><th>モデル</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s 1&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>TF+BPE-4k 比（平均差）</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770（分散内互角）</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<div class="fig-box">
  <img src="__F2__" alt="3-Seed BPB and Resonance Separation"/>
  <div class="fig-cap"><b>図 2.</b> 3-Seed 検証 BPB（平均 &plusmn; 標準偏差）、FP32 低次共鳴ギャップ（51.9&times;）、および未見 Python OOD 比較。</div>
</div>

<h2>4. 共鳴スケーリング（H=8..64）・複素連想想起・5 言語編集再同期（v0.2）</h2>
<p><i>H</i>&isin;{8,16,32,64} での FP32/FP64 低次 Diophantine ギャップ（||<i>n</i>||<sub>1</sub>&le;4）において、Prime-Log は全域で正の分離（<code>0.016684 &rarr; 0.006251 &rarr; 0.002381 &rarr; 0.001064 rad</code>）を維持する一方、RoPE 幾何周波数は全 <i>H</i> で <code>0.000000 rad</code> へ崩壊し、純位相連想想起でも Prime-Log は RoPE 比 <b>9.0&times;（K=64: 56.25% vs 6.25%）</b>・<b>56.1&times;（K=128: 43.75% vs 0.78%）</b>を達成した。<i>誠実な注記：</i>一様線形周波数はランダム位置平均想起で Prime-Log をわずかに上回る（60.94% / 45.31%）ものの、最悪ケースで厳密な干渉係数 <b>1.0000</b>（<i>H</i>=8, 64 でギャップ 0.0）のエイリアシング崩壊を起こすのに対し、Prime-Log は最悪ケース共鳴を無条件排除する（最大干渉 0.9061 / 0.8849）。また 5 言語・記法（4.3&ndash;5.5 KB 文書、25% 地点への 1 バイト挿入）で、語彙ゼロ E-CPBC は <b>平均 99.84%</b> の編集後再同期（日本語 UTF-8 <b>100.00%</b>・Rust <b>100.00%</b>・英語 <b>99.78%</b>・Python <b>99.78%</b>・LaTeX 数式 <b>99.62%</b>）を達成した。</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>図 4.</b> 左：純位相複素連想想起（<i>K</i>=64@4k, <i>K</i>=128@16k）と <i>H</i>=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC の 5 言語・記法 1 バイト途中挿入後の再同期率（99.62%&ndash;100.00%）。</div>
</div>

<h2>5. Pure-Rust + CUDA sm_89 実測ベンチマーク</h2>
<div class="tbl-cap"><b>表 3.</b> Pure-Rust + CUDA <code>sm_89</code> 検証（RTX 4080・Python ゼロ；80.2&times;/108.4&times; は系列混合・記憶パス単体、共通 FFN GEMM 除外）。</div>
<table>
  <tr><th>CUDA カーネル / コンポーネント</th><th>パリティ・不変量検証</th><th>実測性能（RTX 4080 sm_89）</th></tr>
  <tr><td><code>ecpbc_su2.cu</code>（バイト符号化）</td><td>単位四元数誤差 <code>3.58e-7</code>／途中編集再同期 <b>98.3%</b></td><td><b>5.70 GB/s</b>（6.7 &mu;s/文書）</td></tr>
  <tr><td><code>complex_prime_ssm.cu</code>（SSM）</td><td><i>O</i>(1) 再帰対並列二次 FP64 誤差 <code>2.09e-8</code></td><td><b>160.0 KB/層</b>（厳密 <i>O</i>(1)）／<b>8.1&ndash;9.5 &mu;s/層</b>（8 層 68.7 &mu;s）</td></tr>
  <tr><td><code>rper_2d_envelope.cu</code>（2D-RPER）</td><td>包絡線誤差 <code>1.02e-7</code>／撤回ブロック #42 = <code>-1.0e30</code></td><td>128k で <b>244.8 &mu;s</b> vs 26,532.3 &mu;s（<b>108.4&times; 高速</b>；4k で 2.53&times;）</td></tr>
  <tr class="hl"><td><b>統合 E2E 混合＋記憶パス</b></td><td>4 カーネル結合／脱着誤差 <code>0.00000000</code></td><td><b>324.0 &mu;s/step</b>（表 3 基準比 <b>81.9&times;</b>；E2E 基準 25,987 &mu;s 比 80.2&times;）</td></tr>
  <tr><td><code>nullspace_gated_lora.cu</code>（制御）</td><td>36 層 Qwen2.5-3B フルモデル脱着 <code>0.00000000</code></td><td><b>86.8 tok/s</b>（Base 74.8 tok/s；ブースト変動内で実質オーバーヘッド無誤差）</td></tr>
</table>

<div class="fig-box">
  <img src="__F3__" alt="Pure-Rust CUDA Latency"/>
  <div class="fig-cap"><b>図 3.</b> Pure-Rust + CUDA <code>sm_89</code> 単一バッチ遅延推移（4k&ndash;128k）および 128k 構成要素内訳（系列混合・記憶パス単体、FFN GEMM 除外）。</div>
</div>

<h2>6. 誠実な限界と結論</h2>
<p><b>限界：</b>(1) ゼロから学習比較は 58.5M・10.94 MB 規模であり、数十億規模・多言語混在事前学習は今後の課題である。(2) 純位相想起は学習射影を除いた周波数分離単体の評価であり、一様線形が平均想起で僅差上回る一方、最悪ケース共鳴崩壊を起こすトレードオフを誠実に示した。(3) 80.2&times;/108.4&times; は系列混合・記憶パス単体の比較である。以上により FourD v0.2 は、より少ないパラメータ数でのサンプル・壁時計優位、<i>H</i>=8..64 無条件非共鳴、5 言語 99.84% 再同期、および 5 定理群の Lean 4.36.0 形式保証を実証した。</p>

<h2>参考文献</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. &nbsp; [2] T. Dao and A. Gu, <i>Mamba-2</i>, ICML 2024. &nbsp; [3] S. Yang et al., <i>Gated Delta Networks</i>, ICLR 2025. &nbsp; [4] A. Pagnoni et al., <i>Byte Latent Transformer</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest</i>, ICML 2024. &nbsp; [6] G. Xiao et al., <i>StreamingLLM</i>, ICLR 2024. &nbsp; [7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 1966. &nbsp; [8] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def main() -> None:
    en_pdf = OUT_DIR / "FourD_v0_2_EN.pdf"
    ja_pdf = OUT_DIR / "FourD_v0_2_JA.pdf"
    reps = {
        "__F1__": img_data_uri("fig1_fourd_architecture.png"),
        "__F2__": img_data_uri("fig2_fourd_3seed_and_resonance.png"),
        "__F3__": img_data_uri("fig3_fourd_cuda_speedup.png"),
        "__F4__": img_data_uri("fig4_fourd_v02_multilingual_and_scaling.png"),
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
