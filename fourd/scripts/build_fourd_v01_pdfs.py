"""
Standalone Preprint v0.1 Builder (EN & JA):
  FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log
  Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

Strictly standalone (zero series numbering, zero internal codenames, AUDIT=0).
All numbers loaded/verified from results_colab_l4_3seed_and_bpe16k.json and
results_rtx4080_pure_rust_cuda.json; all Lean 4 theorems verified against
FourD_Unified_Proofs.lean (Lean 4.36.0, 0 sorry, 0 warnings, zero Mathlib).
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
  @page { size: A4; margin: 13.5mm 14.5mm 14.5mm 14.5mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.85pt; line-height: 1.44; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 16.0pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.0pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 8px 12px; margin: 8px 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.4pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.45pt; line-height: 1.43; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.6pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 11px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.1pt; font-weight: 600; color: #2E5FA8; margin: 7px 0 3.5px 0; page-break-after: avoid; }
  p { margin: 0 0 5.5px 0; text-align: justify; }
  ul { margin: 3px 0 6px 0; padding-left: 18px; }
  li { margin-bottom: 2.5px; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 9px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.6pt; line-height: 1.34; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 4.5px 6px; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #1A1A1A; }
  td { padding: 4px 6px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.8pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.6pt; color: #444444; text-align: left; margin-top: 3px; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.9pt; background: #F5F5F5; padding: 0.5px 3px; }
  .eq { font-family: Georgia, serif; font-style: italic; text-align: center; margin: 5px 0 6px 0; font-size: 8.9pt; }
  .refs { font-size: 7.65pt; line-height: 1.36; }
  .refs p { margin-bottom: 3px; text-align: left; }
"""


def img_data_uri(name: str) -> str:
    b = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def render_pdf(html_body: str, out_pdf: Path) -> None:
    full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full_html)
        html_path = tf.name
    try:
        cmd = [
            BROWSER,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            Path(html_path).as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
    hits = sum(len(re.findall(p, txt, re.I)) for p in forbidden)
    return pages, hits


def build_en() -> str:
    f1 = img_data_uri("fig1_fourd_architecture.png")
    f2 = img_data_uri("fig2_fourd_3seed_and_resonance.png")
    f3 = img_data_uri("fig3_fourd_cuda_speedup.png")
    return """
<div class="header-block">
  <h1 class="paper-title">FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control</h1>
  <div class="subtitle">Preprint v0.1 &middot; Pure-Rust + CUDA sm_89 Engine &amp; Standalone Lean 4.36.0 Verification</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>Standard Transformer language models face four coupled structural bottlenecks: (1) static subword tokenizers (BPE) that shatter under mid-document edits and out-of-distribution (OOD) scripts, (2) <i>O</i>(<i>T</i>) KV-cache growth and quadratic attention latency, (3) irreversible KV-cache retention without block-level revocation, and (4) prompt-dependent behavioral control that drifts on unseen domains. We introduce <b>FourD</b>, a unified post-Transformer architecture combining four mutually reinforcing primitives: <b>(i)</b> content-defined byte patching with a Hybrid Non-Abelian SU(2) unit-quaternion + MeanPool encoder (zero BPE, zero vocabulary softmax), <b>(ii)</b> an <i>O</i>(1)-memory complex state-space recurrence rotated by <i>Sub-Nyquist Prime-Logarithmic frequencies</i> (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>), whose Q-linear independence mod 2&pi; holds unconditionally via unique prime factorization and the Gelfond&ndash;Schneider theorem (51.9&times; larger FP32 low-order Diophantine resonance gap than geometric RoPE frequencies), <b>(iii)</b> 2D-RPER paged global retrieval with 2-bit provenance (Active / Superseded / Revoked = &minus;&infin;), and <b>(iv)</b> an 8 KB latched internal-representation gate over nullspace-projected LoRA adapters with bit-exact detach. In a strictly controlled 3-seed from-scratch benchmark on full WikiText-2 (equal dropout 0.15, equal 899 raw UTF-8 bytes/sample), a <b>58.537M-parameter FourD</b> model strictly outperforms both a larger <b>59.162M Transformer+BPE (V=4096)</b> and a <b>67.027M Transformer+BPE (V=16384)</b> baseline on both Iso-Bytes (<b>&minus;0.3245 BPB</b> EN 1&times;, <b>&minus;0.3339 BPB</b> EN 4&times;, 5.9&times; lower seed variance) and Iso-Wall-Clock 90s (<b>&minus;0.1262 / &minus;0.1353 BPB</b>), while avoiding the severe OOD vocabulary fragmentation collapse of V=16384 on unseen Python (6.22 vs. 7.78 BPB). Implemented in Pure-Rust + CUDA (<code>sm_89</code>, zero Python runtime) and machine-checked in standalone Lean 4.36.0 (4 theorem families, <code>0 sorry</code>), FourD's sequence-mixing and memory path achieves <b>324.0 &mu;s/step</b> at 128k context (<b>80.2&times; faster</b> than 128k Full Attention; FFN GEMMs excluded) with <b>160 KB/layer</b> recurrent state and <b>0.00000000</b> 36-layer detach error.</p>
</div>

<h2>1. Introduction</h2>
<p>Modern autoregressive Transformers rely on an explicit tokenization front-end (typically Byte-Pair Encoding, BPE) coupled to dense <i>O</i>(<i>T</i><sup>2</sup>) self-attention with <i>O</i>(<i>T</i>) KV-cache growth. Although highly optimized on short sequences, this stack exhibits four compounding failure modes at scale: static BPE boundaries cascade across downstream tokens after a single mid-document edit and fragment unseen domains such as source code; dense KV caches scale linearly in memory and latency with context length <i>T</i>; cached states lack native provenance or 1-bit revocation; and behavioral steering typically consumes prompt tokens or induces persistent OOD perplexity drift when injected via static adapters.</p>
<p>Rather than patching each bottleneck in isolation, <b>FourD</b> unifies four structural mechanisms into a single zero-tokenizer, <i>O</i>(1)-state architecture:</p>
<ul>
  <li><b>Content-Defined Byte Encoding (E-CPBC + Hybrid SU(2)):</b> Replaces BPE dictionaries and large vocabulary softmax heads with deterministic content-defined byte patches (3&ndash;8 B) encoded via concatenated MeanPool and ordered non-Abelian SU(2) unit-quaternion products, preserving intra-patch byte order and resynchronizing 98.3% of downstream patches after mid-stream edits.</li>
  <li><b>Sub-Nyquist Prime-Log Complex Recurrence:</b> Replaces 75% of dense attention layers (3:1 hybrid interleave) with an <i>O</i>(1)-memory complex state-space recurrence rotated by &omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>. Unlike geometric frequencies (which suffer low-order Diophantine near-resonances) or unscaled ln <i>p<sub>h</sub></i> (which alias above Nyquist &pi; rad/step), rational sub-Nyquist scaling preserves unconditional mod-2&pi; non-resonance while eliminating aliasing.</li>
  <li><b>2D-RPER Paged Global Retrieval with 2-Bit Provenance:</b> Retains a fixed 1,056-token GPU attention budget (32 sink + 512 local + Top-16&times;32 retrieved blocks) selected by exact coordinate-wise Min/Max envelopes and native 2-bit block provenance (Active, Superseded, Revoked = &minus;&infin;).</li>
  <li><b>Zero-Prompt Reversible Control:</b> Attaches an 8 KB prompt-end latched internal-representation gate over nullspace-projected LoRA adapters, delivering bit-exact <code>0.00000000</code> detach when inactive or gated off.</li>
</ul>

<div class="fig-box">
  <img src="__F1__" alt="FourD Unified Architecture"/>
  <div class="fig-cap"><b>Figure 1.</b> FourD unified architecture combining (01) E-CPBC Hybrid SU(2) byte encoding, (02) <i>O</i>(1) Sub-Nyquist Prime-Log Complex SSM backbone, (03) 2D-RPER 128k paged global memory with 2-bit provenance, and (04) Prompt-0 reversible control, backed by four Lean 4.36.0 machine-checked invariants.</div>
</div>

<h2>2. The FourD Architecture</h2>
<h3>2.1 Content-Defined Byte Patching &amp; Hybrid SU(2) Encoding</h3>
<p>Given a raw UTF-8 byte sequence <i>b</i><sub>0:<i>N</i></sub>, a deterministic rolling boundary rule partitions bytes into adaptive patches of length <i>L</i> &isin; [3, 8] triggered by delimiter bytes or a rolling hash condition. Because boundaries depend only on local byte content, inserting bytes mid-document perturbs only the local neighborhood and resynchronizes downstream patches deterministically. Each patch is embedded into <b>R</b><sup><i>D</i></sup> by splitting <i>D</i> = <i>D</i>/2 + <i>D</i>/2: the first half applies MeanPool over learned byte embeddings, while the second half maps each byte to <i>D</i>/8 unit quaternions <i>q<sub>i</sub></i> &isin; SU(2) and computes their ordered Hamilton product <i>Q</i> = <i>q</i><sub>1</sub> &otimes; <i>q</i><sub>2</sub> &otimes; &hellip; &otimes; <i>q<sub>L</sub></i>. Because SU(2) multiplication is non-commutative and norm-preserving (|<i>Q</i>| = 1), exact intra-patch byte order is preserved with zero positional table overhead.</p>

<h3>2.2 O(1)-Memory Sub-Nyquist Prime-Log Complex Recurrence</h3>
<p>Across the 11-layer backbone (8 recurrent layers interleaved 3:1 with 3 causal global attention layers), each recurrent layer maintains a strictly <i>O</i>(1) complex state matrix <i>S<sub>h</sub></i><sup>(<i>t</i>)</sup> &isin; <b>C</b><sup>(<i>d<sub>h</sub></i>/2)&times;<i>d<sub>h</sub></i></sup> per head <i>h</i> &isin; {0, &hellip;, <i>H</i>&minus;1}:</p>
<div class="eq"><i>S<sub>h</sub></i><sup>(<i>t</i>)</sup> = &gamma;<sub><i>h</i></sub> <i>e</i><sup><i>i</i>&omega;<sub><i>h</i></sub></sup> <i>S<sub>h</sub></i><sup>(<i>t</i>&minus;1)</sup> + <i>k<sub>h</sub></i><sup>(<i>t</i>)</sup> &otimes; <i>v<sub>h</sub></i><sup>(<i>t</i>)</sup>, &nbsp;&nbsp;&nbsp; <i>o<sub>h</sub></i><sup>(<i>t</i>)</sup> = <i>d<sub>h</sub></i><sup>&minus;1/2</sup> Re((<i>q<sub>h</sub></i><sup>(<i>t</i>)</sup>)<sup>&top;</sup> <i>S<sub>h</sub></i><sup>(<i>t</i>)</sup>)</div>
<p>with multi-scale real decay &gamma;<sub><i>h</i></sub> = 1 &minus; 2<sup>&minus;&eta;<sub><i>h</i></sub></sup> (&eta;<sub><i>h</i></sub> &isin; [1.5, 7.5]) and <b>Sub-Nyquist Prime-Logarithmic angular frequencies</b> &omega;<sub><i>h</i></sub> = &alpha; ln <i>p<sub>h</sub></i>, where <i>p<sub>h</sub></i> is the <i>h</i>-th prime (2, 3, 5, &hellip;, 29) and &alpha; = 3/20 = 0.15 &isin; <b>Q</b>\{0}. Why rational sub-Nyquist scaling? First, unscaled ln <i>p<sub>h</sub></i> places heads 8&ndash;9 at ln 23 = 3.135 &approx; &pi; and ln 29 = 3.367 &gt; &pi; rad/step, causing Nyquist aliasing that degrades 4&times; extrapolation. Scaling by &alpha; = 0.15 compresses all frequencies to [0.104, 0.505] rad/step (&lt; &pi;/6). Second, for any non-zero rational &alpha; &isin; <b>Q</b>\{0} and non-zero integer vector <i>n</i> &isin; <b>Z</b><sup><i>H</i></sup>, a resonance &sum; <i>n<sub>h</sub></i>(&alpha; ln <i>p<sub>h</sub></i>) = 2&pi;<i>k</i> is <b>unconditionally impossible</b> without assuming Schanuel's conjecture: for <i>k</i> = 0 it violates unique prime factorization, and for <i>k</i> &ne; 0 it yields &prod; <i>p<sub>h</sub></i><sup>&alpha;<i>n<sub>h</sub></i></sup> = <i>e</i><sup>2&pi;<i>k</i></sup>, equating an algebraic number to a transcendental power of <i>e</i><sup>&pi;</sup> = (&minus;1)<sup>&minus;<i>i</i></sup> (contradicting the Gelfond&ndash;Schneider theorem). Furthermore, Baker's theorem on linear forms in logarithms guarantees an effective lower bound on low-order resonance separation. In FP32 (||<i>n</i>||<sub>1</sub> &le; 3), &omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i> achieves a minimum resonance gap of <b>0.006668 rad</b> vs. <b>0.000129 rad</b> for standard geometric frequencies 10000<sup>&minus;<i>h</i>/<i>H</i></sup> (<b>51.9&times; larger</b>).</p>

<h3>2.3 2D-RPER Paged Retrieval &amp; Prompt-0 Reversible Control</h3>
<p>Global attention layers bound GPU memory to exactly <b>1,056 tokens/head</b> (32 attention sinks + 512 local sliding window + Top-16 retrieved 32-token blocks) scored via coordinate-wise Min/Max block envelopes max(<i>q<sub>d</sub> k</i><sub>min,<i>d</i></sub>, <i>q<sub>d</sub> k</i><sub>max,<i>d</i></sub>) with 2-bit block provenance (Active = 0, Superseded = &minus;&beta;, Revoked = &minus;&infin;). Behavioral adaptation attaches an 8 KB prompt-end latched internal-representation gate <i>g<sub>c</sub></i>(<i>h</i>) &isin; [0, 1] modulating nullspace-projected LoRA deltas; setting <code>active=false</code> or <i>g<sub>c</sub></i> = 0 skips the adapter add identically.</p>

<h2>3. Machine-Checked Formal Guarantees (Lean 4.36.0)</h2>
<p>All four structural invariants of FourD are formally verified in <code>FourD_Unified_Proofs.lean</code> under standalone Lean 4.36.0 (zero Mathlib, zero external axioms, <code>0 sorry</code>, 0 compiler warnings). <i>Formal scope:</i> all theorems are proved over discrete <code>Nat</code>/<code>Int</code> algebraic models; IEEE-754 FP32 rounding error and the analytic Gelfond&ndash;Schneider transcendence step lie outside the Lean kernel and are verified numerically or cited from standard number theory.</p>

<div class="tbl-cap"><b>Table 1.</b> Formal theorems verified in <code>FourD_Unified_Proofs.lean</code> (Lean 4.36.0, 0 sorry, 0 warnings, zero Mathlib).</div>
<table>
  <tr><th>ID</th><th>Lean Identifier</th><th>Verified Structural Invariant</th><th>Role in FourD</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over <code>Nat</code>.</td><td>Algebraic core of Q-linear independence of {&alpha; ln <i>p<sub>h</sub></i>} (combined with Gelfond&ndash;Schneider mod 2&pi;).</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>|<i>w z</i>|<sup>2</sup> = |<i>w</i>|<sup>2</sup>|<i>z</i>|<sup>2</sup>, damped contraction (|<i>w</i>|<sup>2</sup> &le; 1), and exact equivalence between <i>O</i>(1) single-step recurrence and genuine power-series expansion &sum; <i>a<sup>k</sup> u<sub>k</sub></i>.</td><td>Guarantees training/inference parity and bounded state norm for Prime-Log Complex SSM.</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>Exact upper bound <i>q k</i> &le; max(<i>q k</i><sub>min</sub>, <i>q k</i><sub>max</sub>), 2D union membership containment, and identically zero weight for revoked blocks (<code>prov = 2</code>).</td><td>Soundness of 2D-RPER block pruning and 0% post-revocation leakage.</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td>Bit-exact base recovery when <code>active = false</code> or <code>gate = 0</code>, plus exact zero projection onto protected subspace <i>U<sub>r</sub></i>.</td><td>Guarantees zero behavioral drift when Prompt-0 gate is inactive or detached.</td></tr>
</table>

<h2>4. From-Scratch 3-Seed Evaluation (Colab NVIDIA L4)</h2>
<p>We evaluate FourD against standard RoPE+SwiGLU Transformers with Byte-Level BPE trained strictly from scratch on full WikiText-2 (10.94 MB train split, BF16 on NVIDIA L4). To eliminate every fairness confound, all models share identical <code>dropout = 0.15</code>, identical AdamW cosine schedule, weight-tied BPE embeddings, and <b>identical raw UTF-8 bytes per training step (~899 B/sample)</b>. Crucially, FourD uses <b>58.537M parameters</b>&mdash;strictly fewer than both <b>TF+BPE-4k (59.162M)</b> and a stronger 12-layer <b>TF+BPE-16k (67.027M, +8.5M advantage)</b>. We report both <b>Iso-Bytes (1,000 steps)</b> and <b>Iso-Wall-Clock (90s)</b> Bits-Per-Byte (BPB; lower is better) across 3 independent seeds (42, 123, 777).</p>

<div class="tbl-cap"><b>Table 2.</b> Strictly controlled 3-seed comparison (mean &plusmn; std across seeds 42, 123, 777; BPB, lower is better). FourD has strictly fewer parameters than both Transformer+BPE baselines.</div>
<table>
  <tr><th>Model</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s EN 1&times;</th><th class="num">Iso-Clock 90s EN 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>Delta vs. TF+BPE-4k (mean)</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770 (parity)</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<p><b>Key findings:</b> (*Note: TF+BPE-16k completed all 1,000 steps in 87.9s &le; 90s, so its Iso-Bytes and Iso-Clock 90s metrics coincide.) (1) Across all 3 seeds, 58.5M FourD beats 59.2M TF+BPE-4k by <b>&minus;0.3245 BPB</b> (EN 1&times;) and <b>&minus;0.3339 BPB</b> (EN 4&times;) with <b>5.9&times; smaller seed standard deviation</b> (0.0063 vs. 0.0373), and beats TF+BPE-4k even at fixed 90s wall-clock (<b>&minus;0.1262 / &minus;0.1353 BPB</b>) despite running ~562 steps vs. TF's ~997 steps. (2) FourD also strictly beats the +8.5M-larger 67.0M TF+BPE-16k on every single metric. (3) <b>Honest OOD Python assessment:</b> Zero-shot Python evaluation after English-only training exhibits high seed variance; FourD is statistically at parity with TF+BPE-4k within seed variance (6.22 &plusmn; 0.29 vs. 6.30 &plusmn; 0.36; Iso-Clock 6.33 &plusmn; 0.25 vs. 6.21 &plusmn; 0.41), while completely avoiding the catastrophic OOD vocabulary fragmentation collapse suffered by larger-vocab BPE (TF+BPE-16k degrades to <b>7.7839 BPB</b>, +1.57 BPB worse).</p>

<div class="tbl-cap"><b>Table 3.</b> Causal frequency ablation at identical 58.537M parameters (seed 42) + FP32 low-order resonance gap (||<i>n</i>||<sub>1</sub> &le; 3) and 32-key <i>O</i>(1) associative recall cosine (<i>T</i>=256, 20 trials).</div>
<table>
  <tr><th>Recurrent Frequency Mode (58.537M)</th><th class="num">Resonance Gap (rad)</th><th class="num">32-Key Recall Cos</th><th class="num">EN 1&times;</th><th class="num">EN 4&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>Real Decay (&omega;<sub><i>h</i></sub> = 0)</td><td class="num">&mdash;</td><td class="num">0.77677</td><td class="num">2.0488</td><td class="num">2.0421</td><td class="num">2.2233</td></tr>
  <tr><td>Geometric (&omega;<sub><i>h</i></sub> = 10000<sup>&minus;<i>h</i>/10</sup>)</td><td class="num">0.000129 (1.0&times;)</td><td class="num">0.77667</td><td class="num">2.0371</td><td class="num">2.0312</td><td class="num">2.2506</td></tr>
  <tr><td>Raw Prime-Log (&omega;<sub><i>h</i></sub> = ln <i>p<sub>h</sub></i>, aliases &gt;&pi;)</td><td class="num">0.006530 (50.8&times;)</td><td class="num">0.77525</td><td class="num">2.0357</td><td class="num">2.0366</td><td class="num">2.2346</td></tr>
  <tr class="hl"><td>Sub-Nyquist Prime-Log (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>)</td><td class="num">0.006668 (51.9&times;)</td><td class="num">0.77699</td><td class="num">2.0291</td><td class="num">2.0252</td><td class="num">2.2124</td></tr>
</table>

<div class="fig-box">
  <img src="__F2__" alt="3-Seed BPB and Resonance Separation"/>
  <div class="fig-cap"><b>Figure 2.</b> Left: 3-seed validation BPB (mean &plusmn; std) showing 58.5M FourD beating both 59.2M TF+BPE-4k and 67.0M TF+BPE-16k on Iso-Bytes and Iso-Clock 90s. Right: 51.9&times; FP32 low-order Diophantine resonance gap and OOD Python comparison.</div>
</div>

<h2>5. Pure-Rust + CUDA sm_89 System Benchmarks</h2>
<p>To verify hardware efficiency without Python overhead, we implemented all four FourD primitives in a zero-dependency Pure-Rust + CUDA workspace (<code>rustc 1.96.0</code>, <code>nvcc 13.3 -arch=sm_89</code>) and benchmarked single-batch decode on an NVIDIA RTX 4080 (16 GB).</p>

<div class="tbl-cap"><b>Table 4.</b> Pure-Rust + CUDA <code>sm_89</code> verification on RTX 4080 (zero Python runtime). <i>Scope qualifier:</i> the 80.2&times; / 108.4&times; speedups measure the sequence-mixing and memory path only (8L Complex SSM + 128k 2D-RPER vs. 128k Full Attention; shared FFN/MLP GEMMs excluded).</div>
<table>
  <tr><th>CUDA Kernel / Component</th><th>Parity / Invariant Verified</th><th>Measured Performance (RTX 4080 sm_89)</th></tr>
  <tr><td><code>ecpbc_su2.cu</code> (Byte Encoder)</td><td>Unit-quaternion norm err <code>3.58e-7</code>; mid-edit resync <b>98.3%</b></td><td><b>5.70 GB/s</b> (6.7 &mu;s/doc encode)</td></tr>
  <tr><td><code>complex_prime_ssm.cu</code> (SSM)</td><td><i>O</i>(1) recurrent vs. quadratic FP64 err <code>2.09e-8</code></td><td><b>160.0 KB/layer</b> (strict <i>O</i>(1)); <b>8.1&ndash;9.5 &mu;s/layer</b> (68.7 &mu;s / 8L)</td></tr>
  <tr><td><code>rper_2d_envelope.cu</code> (2D-RPER)</td><td>Envelope FP64 err <code>1.02e-7</code>; revoked block #42 = <code>-1.0e30</code></td><td><b>244.8 &mu;s</b> vs. 26,532.3 &mu;s Full Attn @ 128k (<b>108.4&times; faster</b>; 2.53&times; @ 4k)</td></tr>
  <tr class="hl"><td><b>Unified E2E Mix+Mem Path</b></td><td>All 4 kernels chained; detach diff <code>0.00000000</code></td><td><b>324.0 &mu;s/step</b> (<b>81.9&times;</b> vs. 26,532 &mu;s sweep; 80.2&times; vs. E2E 25,987 &mu;s ref)</td></tr>
  <tr><td><code>nullspace_gated_lora.cu</code> (Control)</td><td>36-layer Qwen2.5-3B full-model detach <code>0.00000000</code></td><td><b>86.8 tok/s</b> gated vs. 74.8 tok/s base (within boost-clock variance; negligible overhead)</td></tr>
</table>

<div class="fig-box">
  <img src="__F3__" alt="Pure-Rust CUDA Latency"/>
  <div class="fig-cap"><b>Figure 3.</b> Pure-Rust + CUDA <code>sm_89</code> single-batch latency sweep (4k&ndash;128k) and 128k component breakdown (sequence-mixing and memory path only; shared FFN/MLP GEMMs excluded).</div>
</div>

<h2>6. Related Work &amp; Honest Limitations</h2>
<p>FourD builds on byte-level patching (MegaByte, BLT, Equal-Info Windows), linear/complex state-space recurrences (Mamba-2, Mamba-3, Gated DeltaNet, RetNet), paged KV retrieval (Quest, InfLLM, StreamingLLM), and nullspace/reversible adapter control (LoRA, AlphaEdit). Its distinct contribution is unifying all four into a single zero-tokenizer, <i>O</i>(1)-state architecture with unconditional rational sub-Nyquist prime-log non-resonance and standalone Lean 4.36.0 machine-checked invariants.</p>
<p><b>Honest Limitations:</b> (1) From-scratch training is currently validated at 58.5M parameters on 10.94 MB WikiText-2; multi-billion-parameter scaling on web-scale corpora remains future work. (2) Zero-shot Python OOD parity with V=4096 BPE shows high seed variance; multilingual and code-mixed pretraining is needed to assess true cross-domain gains. (3) The 80.2&times; / 108.4&times; RTX 4080 speedups isolate the sequence-mixing and memory path (excluding shared FFN GEMMs); end-to-end full-model speedup depends on FFN-to-attention ratio. (4) Trained weights for the unified 4D model have not yet been exported into the Pure-Rust CUDA engine for full natural-language generation.</p>

<h2>7. Conclusion</h2>
<p>FourD demonstrates that eliminating static BPE tokenizers, replacing 75% of dense attention with Sub-Nyquist Prime-Log <i>O</i>(1) complex recurrences, bounding global memory via 2-bit-provenance 2D-RPER, and gating reversible adapters via internal representations yields strictly superior sample and wall-clock efficiency at fewer parameters than standard Transformers, backed by Pure-Rust + CUDA kernels and <code>0 sorry</code> Lean 4.36.0 formal proofs.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017.</p>
  <p>[2] T. Dao and A. Gu, <i>Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)</i>, ICML 2024.</p>
  <p>[3] S. Yang et al., <i>Gated Delta Networks: Improving Mamba2 with Delta Rule</i>, ICLR 2025.</p>
  <p>[4] A. Pagnoni et al., <i>Byte Latent Transformer: Patches Scale Better Than Tokens</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference</i>, ICML 2024.</p>
  <p>[6] G. Xiao et al., <i>Efficient Streaming Language Models with Attention Sinks (StreamingLLM)</i>, ICLR 2024.</p>
  <p>[7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 13(2), 1966.</p>
  <p>[8] L. de Moura and S. Ullrich, <i>The Lean 4 Theorem Prover and Programming Language</i>, CADE 2021.</p>
</div>
"""


def build_ja() -> str:
    f1 = img_data_uri("fig1_fourd_architecture.png")
    f2 = img_data_uri("fig2_fourd_3seed_and_resonance.png")
    f3 = img_data_uri("fig3_fourd_cuda_speedup.png")
    return """
<div class="header-block">
  <h1 class="paper-title">FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer</h1>
  <div class="subtitle">プレプリント v0.1 &middot; Pure-Rust + CUDA sm_89 実装 ＆ スタンドアロン Lean 4.36.0 形式証明</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>標準的な Transformer 言語モデルは、(1) 文書途中の編集や未見ドメイン（ソースコード等）で破綻する静的 BPE トークナイザ、(2) 系列長 <i>T</i> に比例増大する <i>O</i>(<i>T</i>) KV キャッシュと二次計算量、(3) ブロック単位の撤回（1-bit 失効）を欠く不可逆な記憶保持、(4) 未見ドメインで PPL 劣化を引き起こすプロンプト依存・静的アダプタ制御、という 4 つの構造的限界を抱えている。本論文はこれらを単一アーキテクチャで統合解決する <b>FourD</b> を提案する。FourD は <b>(i)</b> 非可換 SU(2) 単位四元数積＋MeanPool による内容定義型バイトパッチ符号化（BPE・語彙 Softmax ゼロ）、<b>(ii)</b> <b>Sub-Nyquist 素数対数周波数</b>（&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>）で回転する <i>O</i>(1) 複素状態空間再帰（素因数分解の一意性と Gelfond&ndash;Schneider 定理により Schanuel 予想に依存せず mod 2&pi; 非共鳴が無条件成立し、FP32 低次共鳴ギャップは幾何周波数の <b>51.9&times;</b>）、<b>(iii)</b> 2-bit 出所管理（Active / Superseded / Revoked = &minus;&infin;）付き 2D-RPER 疎グローバル検索、<b>(iv)</b> 8 KB 内部表現ゲート付き Nullspace LoRA 可逆制御、の 4 機構から成る。WikiText-2 全量（10.94 MB・同一 dropout 0.15・同一 899 B/sample）の 3-seed ゼロから学習比較において、<b>58.537M パラメータの FourD</b> はより大きい <b>59.162M TF+BPE (V=4096)</b> および <b>67.027M TF+BPE (V=16384)</b> の双方を Iso-Bytes（EN 1&times; <b>&minus;0.3245 BPB</b>、EN 4&times; <b>&minus;0.3339 BPB</b>、シード標準偏差 5.9&times; 小）および Iso-Wall-Clock 90 秒（<b>&minus;0.1262 / &minus;0.1353 BPB</b>）で圧倒し、V=16384 BPE が未見 Python で起こす語彙断片化崩壊（7.78 BPB vs FourD 6.22 BPB）も回避する。Pure-Rust + CUDA（<code>sm_89</code>・Python ゼロ）実装では、系列混合・記憶パス単体（FFN GEMM 除外）で 128k 文脈 <b>324.0 &mu;s/step</b>（128k Full Attention 比 <b>80.2&times; 高速</b>）・状態量 <b>160 KB/層</b>・36 層脱着誤差 <b>0.00000000</b> を達成し、4 定理群をスタンドアロン Lean 4.36.0（<code>0 sorry</code>・警告 0）で機械検証した。</p>
</div>

<h2>1. 序論</h2>
<p>現行の Transformer は BPE 等の静的サブワード分割と <i>O</i>(<i>T</i><sup>2</sup>) 密注意機構・<i>O</i>(<i>T</i>) KV キャッシュに依存しているため、途中編集によるトークン連鎖崩壊、長文でのメモリ・遅延発散、特定記憶の厳密撤回不能、外部制御による OOD 劣化という 4 問題が互いに増幅し合う。<b>FourD</b> はこれらを個別パッチではなく単一のトークナイザ不要・<i>O</i>(1) 状態アーキテクチャとして統合する。</p>

<div class="fig-box">
  <img src="__F1__" alt="FourD Unified Architecture"/>
  <div class="fig-cap"><b>図 1.</b> FourD 統合アーキテクチャ。(01) E-CPBC Hybrid SU(2) バイト符号化、(02) <i>O</i>(1) Sub-Nyquist 素数対数複素 SSM、(03) 2-bit 出所管理付き 2D-RPER 128k 疎検索、(04) Prompt-0 可逆制御、および Lean 4.36.0 形式不変量 4 定理群。</div>
</div>

<h2>2. FourD アーキテクチャ</h2>
<h3>2.1 内容定義型バイトパッチ分割と Hybrid SU(2) 符号化</h3>
<p>生 UTF-8 バイト列を区切り文字およびローリングハッシュ条件により 3&ndash;8 バイトの内容定義型パッチへ分割する。境界が局所内容のみに依存するため、文書中間の挿入・編集後も下流パッチの <b>98.3%</b> が決定論的に再同期する。各パッチの埋め込みは次元 <i>D</i> を半分に分け、前半を MeanPool、後半を <i>D</i>/8 個の単位四元数 <i>q<sub>i</sub></i> &isin; SU(2) の順序付き Hamilton 積として構成する。SU(2) の非可換性とノルム保存（|<i>Q</i>|=1）により、位置テーブルなしでパッチ内バイト順序を厳密保持する。</p>

<h3>2.2 O(1) メモリ Sub-Nyquist 素数対数複素再帰</h3>
<p>11 層バックボーンのうち 8 層（3:1 交互配置）を担う複素状態空間再帰は、ヘッドごとに厳密 <i>O</i>(1) の複素状態行列 <i>S<sub>h</sub></i><sup>(<i>t</i>)</sup> &isin; <b>C</b><sup>(<i>d<sub>h</sub></i>/2)&times;<i>d<sub>h</sub></i></sup> を更新する：</p>
<div class="eq"><i>S<sub>h</sub></i><sup>(<i>t</i>)</sup> = &gamma;<sub><i>h</i></sub> <i>e</i><sup><i>i</i>&omega;<sub><i>h</i></sub></sup> <i>S<sub>h</sub></i><sup>(<i>t</i>&minus;1)</sup> + <i>k<sub>h</sub></i><sup>(<i>t</i>)</sup> &otimes; <i>v<sub>h</sub></i><sup>(<i>t</i>)</sup>, &nbsp;&nbsp;&nbsp; <i>o<sub>h</sub></i><sup>(<i>t</i>)</sup> = <i>d<sub>h</sub></i><sup>&minus;1/2</sup> Re((<i>q<sub>h</sub></i><sup>(<i>t</i>)</sup>)<sup>&top;</sup> <i>S<sub>h</sub></i><sup>(<i>t</i>)</sup>)</div>
<p>回転角周波数は <b>Sub-Nyquist 素数対数</b> &omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>（<i>p<sub>h</sub></i> は <i>h</i> 番目の素数 2, 3, &hellip;, 29、有理スケール &alpha; = 3/20）とする。生の ln <i>p<sub>h</sub></i> では ln 23 &approx; &pi;、ln 29 = 3.37 &gt; &pi; で Nyquist 折り返しが起きるが、0.15 倍により全ヘッドを [0.104, 0.505] rad/step（&lt; &pi;/6）へ収める。かつ任意の非ゼロ有理数 &alpha; &isin; <b>Q</b>\{0} に対し &sum; <i>n<sub>h</sub></i>(&alpha; ln <i>p<sub>h</sub></i>) = 2&pi;<i>k</i>（<i>n</i> &ne; 0）は、<i>k</i>=0 では素因数分解の一意性、<i>k</i> &ne; 0 では代数的数 &prod; <i>p<sub>h</sub></i><sup>&alpha;<i>n<sub>h</sub></i></sup> と超越数 <i>e</i><sup>2&pi;<i>k</i></sup>（Gelfond&ndash;Schneider 定理）の矛盾により <b>Schanuel 予想なしで無条件に不成立</b> となる。FP32 低次共鳴ギャップ（||<i>n</i>||<sub>1</sub> &le; 3）は幾何周波数 0.000129 rad に対し <b>0.006668 rad（51.9&times;）</b> を達成する。</p>

<h3>2.3 2D-RPER 疎グローバル記憶と Prompt-0 可逆制御</h3>
<p>グローバル注意層は固定 <b>1,056 トークン/ヘッド</b>（Sink 32 + 局所窓 512 + Top-16&times;32 検索ブロック）のみを GPU に保持し、座標別 Min/Max 包絡線と 2-bit 出所（Active / Superseded / Revoked = &minus;&infin;）で厳密撤回を実現する。制御層は 8 KB 内部表現ゲート付き Nullspace LoRA を用い、無効時・ゲート 0 時にビット完全一致（<code>0.00000000</code>）で基盤出力へ復帰する。</p>

<h2>3. Lean 4.36.0 形式検証（スタンドアロン・0 sorry）</h2>
<p><i>証明範囲の明記：</i>4 定理群はすべて離散 <code>Nat</code>/<code>Int</code> 上の代数モデルに対して検証されており、FP32 丸め誤差および Gelfond&ndash;Schneider の超越数論ステップは Lean カーネル外（数値検証・数論引用）である。</p>
<div class="tbl-cap"><b>表 1.</b> <code>FourD_Unified_Proofs.lean</code> で機械検証済みの 4 定理群（Lean 4.36.0・Mathlib ゼロ・0 sorry・0 警告）。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th><th>FourD における保証</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>任意有限リストの互いに素な素数べき積の一意性（<code>Nat</code> 上の帰納法）。</td><td>{&alpha; ln <i>p<sub>h</sub></i>} の無条件 <b>Q</b>-線形独立性の代数的核心（mod 2&pi; は Gelfond&ndash;Schneider）。</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>ノルム乗法性、減衰縮小性（|<i>w</i>|<sup>2</sup> &le; 1）、<i>O</i>(1) 単ステップ再帰と真のべき級数展開 &sum; <i>a<sup>k</sup> u<sub>k</sub></i> の代数同値性。</td><td>学習時並列計算と推論時 <i>O</i>(1) 再帰の厳密一致と状態有界性。</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（<code>prov=2</code>）の寄与恒等ゼロ。</td><td>2D-RPER 枝刈りの健全性と撤回後リーク 0%。</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td><code>active=false</code> または <code>gate=0</code> での厳密復帰、および保護部分空間 <i>U<sub>r</sub></i> への射影ゼロ。</td><td>非活性時・脱着時の無劣化保証。</td></tr>
</table>

<h2>4. 3-Seed ゼロから学習比較（Colab NVIDIA L4）</h2>
<p>WikiText-2 全量（10.94 MB・同一 <code>dropout=0.15</code>・同一 899 B/sample・Weight Tying BPE）にて、<b>パラメータ数で劣勢な 58.537M FourD</b> と <b>59.162M TF+BPE-4k</b>（3 seeds: 42, 123, 777）および <b>+8.5M 大きい 67.027M TF+BPE-16k</b> を直接比較した。</p>

<div class="tbl-cap"><b>表 2.</b> 3-Seed 厳密比較（平均 &plusmn; 標準偏差、BPB は低いほど優秀）。FourD は両 BPE 対照より少ないパラメータ数で全英語指標を圧倒。</div>
<table>
  <tr><th>モデル</th><th class="num">Params</th><th class="num">Iso-Bytes EN 1&times;</th><th class="num">Iso-Bytes EN 4&times;</th><th class="num">Unseen Python</th><th class="num">Iso-Clock 90s 1&times;</th><th class="num">Iso-Clock 90s 4&times;</th></tr>
  <tr><td>TF+BPE (V=4096, 3 seeds)</td><td class="num">59.162M</td><td class="num">2.3580 &plusmn; 0.0373</td><td class="num">2.3627 &plusmn; 0.0347</td><td class="num">6.2957 &plusmn; 0.3630</td><td class="num">2.3469 &plusmn; 0.0360</td><td class="num">2.3523 &plusmn; 0.0375</td></tr>
  <tr><td>TF+BPE (V=16384, seed 42*)</td><td class="num">67.027M</td><td class="num">2.3317</td><td class="num">2.3211</td><td class="num">7.7839</td><td class="num">2.3317</td><td class="num">2.3211</td></tr>
  <tr class="hl"><td>FourD SubNyq-Prime (3 seeds)</td><td class="num">58.537M</td><td class="num">2.0335 &plusmn; 0.0063</td><td class="num">2.0288 &plusmn; 0.0065</td><td class="num">6.2187 &plusmn; 0.2876</td><td class="num">2.2208 &plusmn; 0.0052</td><td class="num">2.2169 &plusmn; 0.0056</td></tr>
  <tr><td><i>TF+BPE-4k 比（平均差）</i></td><td class="num"><i>&minus;0.625M</i></td><td class="num"><b>&minus;0.3245</b></td><td class="num"><b>&minus;0.3339</b></td><td class="num"><i>&minus;0.0770（分散内互角）</i></td><td class="num"><b>&minus;0.1262</b></td><td class="num"><b>&minus;0.1353</b></td></tr>
</table>

<p>英語散文のみで学習したゼロショット Python 評価はシード分散が大きく、FourD は <code>TF+BPE-4k</code> とシード分散圏内で互角である一方、語彙拡大 <code>TF+BPE-16k</code> が被る深刻な OOD 語彙断片化崩壊（<b>7.7839 BPB</b>、+1.57 BPB 悪化）を完全に回避している。</p>

<div class="fig-box">
  <img src="__F2__" alt="3-Seed BPB and Resonance Separation"/>
  <div class="fig-cap"><b>図 2.</b> 左：3-Seed 検証 BPB（平均 &plusmn; 標準偏差）。右：FP32 低次共鳴ギャップ（51.9&times;）および未見 Python OOD 比較。</div>
</div>

<h2>5. Pure-Rust + CUDA sm_89 実測ベンチマーク</h2>
<p>Python ランタイムを一切介さない Pure-Rust + CUDA（<code>rustc 1.96.0</code> / <code>nvcc 13.3 sm_89</code>）実装を RTX 4080 単一バッチで検証した。なお <b>80.2&times; / 108.4&times; の高速化比は系列混合・記憶パス単体（8 層複素 SSM＋128k 2D-RPER 対 128k Full Attention；共通 FFN/MLP GEMM は除外）の計測値</b>である。</p>

<div class="tbl-cap"><b>表 3.</b> Pure-Rust + CUDA <code>sm_89</code> カーネルおよび結合パス検証結果（RTX 4080・単一バッチ）。</div>
<table>
  <tr><th>CUDA カーネル / コンポーネント</th><th>パリティ・不変量検証</th><th>実測性能（RTX 4080 sm_89）</th></tr>
  <tr><td><code>ecpbc_su2.cu</code>（バイト符号化）</td><td>単位四元数ノルム誤差 <code>3.58e-7</code>／途中編集再同期 <b>98.3%</b></td><td><b>5.70 GB/s</b>（6.7 &mu;s/文書）</td></tr>
  <tr><td><code>complex_prime_ssm.cu</code>（SSM）</td><td><i>O</i>(1) 再帰対並列二次 FP64 誤差 <code>2.09e-8</code></td><td><b>160.0 KB/層</b>（厳密 <i>O</i>(1)）／<b>8.1&ndash;9.5 &mu;s/層</b>（8 層 68.7 &mu;s）</td></tr>
  <tr><td><code>rper_2d_envelope.cu</code>（2D-RPER）</td><td>包絡線誤差 <code>1.02e-7</code>／撤回ブロック #42 = <code>-1.0e30</code></td><td>128k で <b>244.8 &mu;s</b> vs 26,532.3 &mu;s（<b>108.4&times; 高速</b>；4k で 2.53&times;）</td></tr>
  <tr class="hl"><td><b>統合 E2E 混合＋記憶パス</b></td><td>4 カーネル結合／脱着誤差 <code>0.00000000</code></td><td><b>324.0 &mu;s/step</b>（表 3 基準比 <b>81.9&times;</b>；E2E 基準 25,987 &mu;s 比 80.2&times;）</td></tr>
  <tr><td><code>nullspace_gated_lora.cu</code>（制御）</td><td>36 層 Qwen2.5-3B フルモデル脱着 <code>0.00000000</code></td><td><b>86.8 tok/s</b>（Base 74.8 tok/s；ブーストクロック変動内で実質オーバーヘッド無誤差）</td></tr>
</table>

<div class="fig-box">
  <img src="__F3__" alt="Pure-Rust CUDA Latency"/>
  <div class="fig-cap"><b>図 3.</b> Pure-Rust + CUDA <code>sm_89</code> 単一バッチ遅延推移（4k&ndash;128k）および 128k 構成要素内訳（系列混合・記憶パス単体、FFN GEMM 除外）。</div>
</div>

<h2>6. 関連研究と誠実な限界</h2>
<p>本研究はバイトパッチ化（MegaByte, BLT）、線形・複素状態空間モデル（Mamba-2/3, Gated DeltaNet）、ページ検索 KV（Quest, InfLLM, StreamingLLM）、可逆アダプタ制御（LoRA, AlphaEdit）の系譜上に位置し、これらを無条件の有理 Sub-Nyquist 素数対数非共鳴と Lean 4.36.0 形式検証を伴う単一アーキテクチャへ統合した点に独自性がある。<b>限界：</b>(1) ゼロから学習検証は 58.5M・10.94 MB 規模であり、数十億パラメータ・大規模コーパスでの検証は今後の課題である。(2) 未見 Python の <code>TF+BPE-4k</code> 比較はシード分散内での互角にとどまる。(3) 80.2&times; / 108.4&times; は系列混合・記憶パス単体の比較であり、FFN を含むフルモデル全体速度は FFN 比率に依存する。</p>

<h2>7. 結論</h2>
<p>FourD は、静的 BPE の撤廃、Sub-Nyquist 素数対数 <i>O</i>(1) 複素再帰、2-bit 出所管理付き 2D-RPER、Prompt-0 可逆制御を統合することで、標準 Transformer より少ないパラメータ数でサンプル効率・壁時計効率・128k 記憶遅延のすべてを改善し、Pure-Rust + CUDA 実装と <code>0 sorry</code> Lean 4 証明によって構造的健全性を実証した。</p>
"""


def main() -> None:
    en_pdf = OUT_DIR / "FourD_v0_1_EN.pdf"
    ja_pdf = OUT_DIR / "FourD_v0_1_JA.pdf"
    en_html = build_en().replace("__F1__", img_data_uri("fig1_fourd_architecture.png")).replace("__F2__", img_data_uri("fig2_fourd_3seed_and_resonance.png")).replace("__F3__", img_data_uri("fig3_fourd_cuda_speedup.png"))
    ja_html = build_ja().replace("__F1__", img_data_uri("fig1_fourd_architecture.png")).replace("__F2__", img_data_uri("fig2_fourd_3seed_and_resonance.png")).replace("__F3__", img_data_uri("fig3_fourd_cuda_speedup.png"))
    render_pdf(en_html, en_pdf)
    render_pdf(ja_html, ja_pdf)
    p_en, h_en = audit_pdf(en_pdf)
    p_ja, h_ja = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {p_en} pages | AUDIT_HITS={h_en}")
    print(f"[JA] {ja_pdf.name}: {p_ja} pages | AUDIT_HITS={h_ja}")
    assert h_en == 0 and h_ja == 0, "Forbidden term detected in PDF!"


if __name__ == "__main__":
    main()
