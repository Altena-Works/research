"""
Standalone Preprint v0.4 Builder (EN & JA):
  FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log
  Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

v0.4 additions over v0.3:
  - Theorem 7 (Lean 4.36.0, 33 public theorems across 7 families, 0 sorry, zero Mathlib):
      * Arbitrary-depth L Lyapunov stability for 2-channel Unitary Givens StateFlow
        (|w|^2 + |g|^2 <= 1, eliminating v0.3 Theorem 6b's 2^L worst-case blowup;
        64-layer FP64 energy drift 3.77e-15 vs. 10^26.9 / 10^38.5 blowup)
      * Arbitrary-depth L contraction for 1-channel scalar convex StateFlow
        (2(|w|^2 + |g|^2) <= 1, monotonic contraction to 0.236 at L=64)
      * Exact Gauge-Manifold compression criterion (2*G*R < (G-1)*D) & Complex-WY-Spec breakeven
  - Honest Gauge-Manifold G=4 reconstruction & logit-KL boundary audit (D in {256, 512, 1024}):
      * Uncorrelated layers (rho<=0.60) fail the <=15% rel-Frob gate (36.26% / 22.93% at D=512, R=16)
      * High-correlation layers (rho>=0.85) pass cleanly (14.04% err, KL=0.0100 at rho=0.85;
        8.11% err, KL=0.0033 at rho=0.95) -> co-training / high-rho deployment boundary
  - Complex-WY-Spec exact breakeven acceptance p*=0.5468 (calibrated to v0.3 Pure-Rust CPU
    363.84 -> 182.77 us) and Prime-Log vs. RoPE pure-phase SNR scaling (1.42x..9.41x across H=8..128)
  - Figure 6 (fig6_fourd_v04_lyapunov_and_gauge_audit.png)
  - Full-text YAML-frontmatter Markdown exports (FourD_v0_4_EN.md & FourD_v0_4_JA.md)
  - Automatic archival of v0.1 / v0.2 / v0.3 into fourd/preprint/archive/
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "preprint"
ARCHIVE_DIR = OUT_DIR / "archive"
FIG_DIR = ROOT / "figs"
RES_DIR = ROOT / "results"
LEAN_PATH = ROOT / "lean" / "FourD_Unified_Proofs.lean"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
  @page { size: A4; margin: 12.0mm 13.0mm 13.0mm 13.0mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.45pt; line-height: 1.40; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 6.5px; margin-bottom: 8px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 15.0pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.5pt; color: #4A7FD4; font-weight: 600; margin: 0 0 3.5px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.5pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 7px 10.5px; margin: 6.5px 0 8px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 3px; }
  .abstract-box p { margin: 0; font-size: 8.1pt; line-height: 1.39; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.0pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 2px; margin: 8.5px 0 4px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.7pt; font-weight: 600; color: #2E5FA8; margin: 6px 0 2.5px 0; page-break-after: avoid; }
  p { margin: 0 0 4.5px 0; text-align: justify; }
  table { width: 100%; border-collapse: collapse; margin: 3px 0 7px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.2pt; line-height: 1.30; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 3.4px 4.6px; border-top: 1.2px solid #1A1A1A; border-bottom: 1.2px solid #1A1A1A; }
  td { padding: 3.1px 4.6px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  tr.fail td { background: #FDF3EC; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.45pt; color: #333333; margin: 4px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 5px 0 7px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; display: block; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.3pt; color: #444444; text-align: left; margin-top: 2.5px; line-height: 1.34; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.5pt; background: #F5F5F5; padding: 0.4px 2.5px; }
  .refs { font-size: 7.3pt; line-height: 1.32; }
  .refs p { margin-bottom: 2.2px; text-align: left; }
"""


def img_data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")


def load_v04() -> dict:
    d = json.loads((RES_DIR / "results_v04_theory_and_audit.json").read_text(encoding="utf-8"))
    lean_txt = LEAN_PATH.read_text(encoding="utf-8")
    thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", lean_txt, re.M)
    d["lean_theorems"] = thms
    d["lean_count"] = len(thms)
    d["lean_lines"] = len(lean_txt.splitlines())
    return d


def archive_old_versions() -> list[str]:
    moved: list[str] = []
    for pat in ("FourD_v0_1_*", "FourD_v0_2_*", "FourD_v0_3_*"):
        for p in sorted(OUT_DIR.glob(pat)):
            if p.is_file():
                dst = ARCHIVE_DIR / p.name
                if dst.exists():
                    dst.unlink()
                shutil.move(str(p), str(dst))
                moved.append(p.name)
    return moved


def render_pdf(html_body: str, out_pdf: Path) -> None:
    full_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full_html)
        html_path = tf.name
    try:
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={out_pdf}", Path(html_path).as_uri()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    finally:
        os.unlink(html_path)


def audit_pdf(pdf_path: Path) -> tuple[int, int, int]:
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(pg.get_text("text") for pg in doc)
    pages = len(doc)
    doc.close()
    forbidden = [
        r"\bcombu\b", r"\bime\b", r"\btaimatsu\b", r"\bmitsuse\b", r"\bdeltastream\b",
        r"\bds_v2\b", r"\brgba\b", r"\bastra\b", r"\bfable\b", r"\bcarbon\b", r"\bneon\b",
        r"\betriel\b", r"kill-first", r"\bshinto\b", r"\bbuddhis", r"\bdaimon\b",
        r"5-paper series", r"five-paper",
    ]
    hits = sum(len(re.findall(p, txt, re.I)) for p in forbidden)
    backticks = txt.count("`")
    return pages, hits, backticks


def _lookup_gauge(rows: list[dict], D: int, rho: float, R: int) -> dict:
    for r in rows:
        if r["D"] == D and abs(r["rho_interlayer"] - rho) < 1e-9 and r["R"] == R:
            return r
    raise KeyError((D, rho, R))


def _lookup_L(rows: list[dict], L: int) -> dict:
    for r in rows:
        if r["L"] == L:
            return r
    raise KeyError(L)


def build_en(d: dict) -> str:
    e1 = d["exp1_stateflow_64L"]
    e2 = d["exp2_gauge_manifold_audit"]["rows"]
    e3 = d["exp3_spec_and_phase_snr"]
    r16, r32, r64 = _lookup_L(e1["rows"], 16), _lookup_L(e1["rows"], 32), _lookup_L(e1["rows"], 64)
    rw = e1["exact_rational_witnesses"]
    max_rat_fp_dev = max(v["max_fp64_vs_exact_channel_dev"] for v in rw.values())
    sc_ce = e1["scalar_nonmono_counterexample"]
    g512_00_16 = _lookup_gauge(e2, 512, 0.0, 16)
    g512_60_16 = _lookup_gauge(e2, 512, 0.6, 16)
    g512_85_16 = _lookup_gauge(e2, 512, 0.85, 16)
    g512_95_16 = _lookup_gauge(e2, 512, 0.95, 16)
    g512_85_32 = _lookup_gauge(e2, 512, 0.85, 32)
    g1024_85_16 = _lookup_gauge(e2, 1024, 0.85, 16)
    p_star = e3["p_breakeven"]
    d_ceil = e3["d_overhead_ceiling_us"]
    dep = {r["process"]: r for r in e3["dependence_counterexamples"]}
    ov = {round(r["overhead_us"]): r for r in e3["overhead_sensitivity"]}
    snr = {r["H"]: r for r in e3["phase_snr_scaling"]}
    sw = {r["p_acc"]: r for r in e3["acceptance_sweep"]}

    return f"""
<div class="header-block">
  <h1 class="paper-title">FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control</h1>
  <div class="subtitle">Preprint v0.4 &middot; Arbitrary-Depth Givens StateFlow, Gauge-Manifold Accuracy Boundary, Complex-WY-Spec Prefix Law &amp; Lean 4.36.0 (7 Families / {d['lean_count']} Theorems)</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>We present <b>FourD (v0.4)</b>, a unified tokenizer-free, <i>O</i>(1)-state post-Transformer combining <b>(i)</b> E-CPBC + Hybrid Non-Abelian SU(2) byte patching (zero BPE), <b>(ii)</b> Sub-Nyquist Prime-Log complex recurrence (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>, unconditionally non-resonant mod 2&pi; via unique prime factorization and Gelfond&ndash;Schneider), <b>(iii)</b> 2D-RPER paged global retrieval with 2-bit provenance, and <b>(iv)</b> Prompt-0 latched nullspace-LoRA control with zero-drift detach. In 3-seed WikiText-2 training (equal dropout 0.15, equal 899 B/sample), <b>58.537M FourD</b> beats both <b>59.162M TF+BPE-4k</b> and <b>67.027M TF+BPE-16k</b> on Iso-Bytes (<b>&minus;0.3245 / &minus;0.3339 BPB</b> EN 1&times;/4&times;) and Iso-Clock 90s (<b>&minus;0.1262 / &minus;0.1353 BPB</b>), avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB), while Pure-Rust + CUDA <code>sm_89</code> kernels run at <b>324.0 &mu;s/step</b> (80.2&times; mix+mem speedup at 128k, FFN GEMMs excluded) and Pure-Rust CPU lossless 4-token <b>Complex-WY-Spec</b> delivers <b>0.000e0 FP64 diff</b> and <b>1.99&times; speedup</b> (363.84&rarr;182.77 &mu;s). <b>New in v0.4 (closing deep-network stability and compression-boundary gaps):</b> (a) We identify and resolve multi-layer blowup in v0.3's single-step Cauchy&ndash;Schwarz StateFlow bound (shift-register Fibonacci <i>F</i><sub>66</sub><sup>2</sup>=<b>10<sup>{r64['v03_fib_log10']:.2f}</sup></b> and duplicated-input 4<sup>64</sup>=<b>10<sup>{r64['v03_coherent_log10']:.2f}</sup></b> envelope at <i>L</i>=64) by mechanizing arbitrary-depth <i>L</i> StateFlow over <b>rational complex gains</b> via denominator-cleared integer arithmetic in Lean 4.36.0 (<b>7 theorem families, {d['lean_count']} public theorems, 0 sorry</b>, zero Mathlib): <b>2-channel Givens StateFlow</b> (exact unitary at |<i>W</i>|<sup>2</sup>+|<i>G</i>|<sup>2</sup>=<i>q</i><sup>2</sup>, 64L FP64 drift <b>{e1['max_unitary_energy_drift_64L']:.2e}</b>; contractive scaled-unitary for &le;<i>q</i><sup>2</sup>) and <b>scalar convex-contracting StateFlow</b> (2(|<i>W</i>|<sup>2</sup>+|<i>G</i>|<sup>2</sup>)&le;<i>q</i><sup>2</sup>; current-channel energy <b>{r64['v04_convex_energy']:.3f}</b> and non-increasing max-register envelope <i>M</i><sub>64</sub>=<b>{r64['v04_convex_max_reg_env']:.3f}</b> at <i>L</i>=64); (b) a synthetic power-law-spectrum <b>Gauge-Manifold <i>G</i>=4</b> audit (group-mean base + truncated-SVD residuals across <i>D</i>&isin;{{256,512,1024}}) shows that at <i>D</i>=512, <i>R</i>=16 the sampled groups fail the &le;15% Frobenius gate at mixing <i>&rho;</i>&isin;{{0.00, 0.60}} (<b>{g512_00_16['mean_rel_frob_err']*100:.2f}%</b> / <b>{g512_60_16['mean_rel_frob_err']*100:.2f}%</b>) and pass at <i>&rho;</i>&isin;{{0.85, 0.95}} (<b>{g512_85_16['mean_rel_frob_err']*100:.2f}%</b>, norm-KL=<b>{g512_85_16['mean_logit_kl']:.4f}</b>; <b>{g512_95_16['mean_rel_frob_err']*100:.2f}%</b>, norm-KL=<b>{g512_95_16['mean_logit_kl']:.4f}</b>); and (c) we mechanize the general 4-output conditional-prefix law <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> (homogeneous zero-overhead specialization: <b><code>p*(d=0) = {p_star:.4f}</code></b>, overhead ceiling <b><code>d &ge; {d_ceil:.2f} &mu;s</code></b>, plus exact dependence counterexamples at <i>p</i>=0.50 spanning {dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;&ndash;{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times;) and run a distribution-correct (triangular pairwise lag, <i>T</i>=512, <i>K</i>=64) pure-phase SNR audit showing <b>{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;&rarr;{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> Prime-Log gain over canonical RoPE while an endpoint-matched geometric control outperforms Prime-Log across the grid (<b>{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;&rarr;{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</b>).</p>
</div>

<h2>1. Unified Architecture &amp; Machine-Checked Guarantees (Lean 4.36.0)</h2>
<p>FourD unifies E-CPBC Hybrid SU(2) byte encoding, <i>O</i>(1) Sub-Nyquist Prime-Log Complex SSM (&omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i>), 2D-RPER 2-bit-provenance paged memory, and Prompt-0 reversible control. Companion work (<code>local-intervention-4d v0.3</code>) confirms that a frozen <i>O</i>(1)-state Prime-Log FourD backbone natively supports counterfactual local gating (+23.14 pp vs. reflection harness at 0.743&times; cost; 94.78% vs. 7.53% 4-turn closed-loop survival; 0.00% cross-persona misapplication).</p>
<p><b>Resolving v0.3's Deep-Layer StateFlow Gap over Rational Complex Gains (Theorem 7).</b> In v0.3, Theorem 6 proved a single-step Cauchy&ndash;Schwarz energy inequality |<i>w S</i><sub>curr</sub> + <i>g S</i><sub>prev</sub>|<sup>2</sup> &le; 2|<i>S</i><sub>curr</sub>|<sup>2</sup> + 2|<i>S</i><sub>prev</sub>|<sup>2</sup> under |<i>w</i>|<sup>2</sup>, |<i>g</i>|<sup>2</sup> &le; 1. Composed across <i>L</i> layers, the actual shift register attains Fibonacci energy <i>F</i><sub><i>L</i>+2</sub><sup>2</sup> (10<sup>{r64['v03_fib_log10']:.2f}</sup> at <i>L</i>=64), while the loose duplicated-input envelope grows as 4<sup><i>L</i></sup> (10<sup>{r64['v03_coherent_log10']:.2f}</sup> at <i>L</i>=64). Because unscaled Gaussian integers (|<i>w</i>|<sup>2</sup>,|<i>g</i>|<sup>2</sup>&isin;<b>N</b>) would restrict |<i>w</i>|<sup>2</sup>+|<i>g</i>|<sup>2</sup>&le;1 to trivial zero/unit gains, FourD v0.4 mechanizes arbitrary-depth StateFlow over <b>rational complex gains</b> <i>w<sub>&ell;</sub></i>=<i>W<sub>&ell;</sub></i>/<i>q<sub>&ell;</sub></i>, <i>g<sub>&ell;</sub></i>=<i>G<sub>&ell;</sub></i>/<i>q<sub>&ell;</sub></i> (<i>q<sub>&ell;</sub></i>&ge;1, cumulative denominator <i>P<sub>L</sub></i>=&prod;<i>q<sub>&ell;</sub></i>) by clearing positive layerwise denominators: <b>(1) 2-Channel Givens StateFlow</b> obeys the exact product identity |<i>A<sub>L</sub></i>|<sup>2</sup>+|<i>B<sub>L</sub></i>|<sup>2</sup> = (&prod;(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>))(|<i>A</i><sub>0</sub>|<sup>2</sup>+|<i>B</i><sub>0</sub>|<sup>2</sup>) (strictly <i>unitary</i> when |<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>=<i>q<sub>&ell;</sub></i><sup>2</sup>; <i>contractive scaled-unitary</i> when &le;<i>q<sub>&ell;</sub></i><sup>2</sup>) for arbitrary finite stacks including nontrivial fractional mixing; and <b>(2) Scalar Convex-Contracting StateFlow</b> (<i>A</i>',<i>B</i>')=(<i>W<sub>&ell;</sub>A</i>+<i>G<sub>&ell;</sub>B</i>, <i>q<sub>&ell;</sub>A</i>) under 2(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>)&le;<i>q<sub>&ell;</sub></i><sup>2</sup> proves |<i>A<sub>L</sub></i>|<sup>2</sup>, |<i>B<sub>L</sub></i>|<sup>2</sup> &le; <i>P<sub>L</sub></i><sup>2</sup><i>E</i> (bounding the max-register envelope <i>M<sub>&ell;</sub></i>=max(|<i>s<sub>&ell;</sub></i>|<sup>2</sup>,|<i>s</i><sub>&ell;&minus;1</sub>|<sup>2</sup>)). Extension to arbitrary real-complex gains follows by continuity outside the standalone Lean formalization, while FP64 rounding drift is evaluated empirically in Section 4. All <b>7 theorem families ({d['lean_count']} public theorems, {d['lean_lines']} lines)</b> compile cleanly in standalone Lean 4.36.0 (zero Mathlib, <code>0 sorry</code>, 0 warnings):</p>

<div class="tbl-cap"><b>Table 1.</b> Formal theorem families verified in <code>FourD_Unified_Proofs.lean</code> (v0.4, 7 families, {d['lean_count']} public theorems, 0 sorry).</div>
<table>
  <tr><th>Family</th><th>Key Lean Identifiers</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over <code>Nat</code> (algebraic core of Q-linear independence of {{&alpha; ln <i>p<sub>h</sub></i>}}).</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>|<i>wz</i>|<sup>2</sup>=|<i>w</i>|<sup>2</sup>|<i>z</i>|<sup>2</sup>, damped contraction (|<i>w</i>|<sup>2</sup>&le;1), and exact equivalence between <i>O</i>(1) recurrence and power-series expansion &sum; <i>a<sup>k</sup>u<sub>k</sub></i>.</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation, and identically zero weight for revoked blocks (<code>prov=2</code>).</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td>Exact integer-model detach for inactive or zero gates, and preservation of assumed orthogonality under scalar gating for each protected basis vector.</td></tr>
  <tr><td>Thm 5</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>Exact sequence-length invariance of FourD's <i>O</i>(1) recurrent state <i>S</i> (excluding lightweight <i>O</i>(<i>T</i>/<i>B</i>) RPER metadata) and strict dominance over <i>O</i>(<i>T</i>) KV caches.</td></tr>
  <tr><td>Thm 6</td><td><code>complex_add_normSq_le_two_sum</code>, <code>complex_stateflow_damped_bound</code></td><td>Single-step Cauchy&ndash;Schwarz energy bound |<i>wS</i><sub>curr</sub>+<i>gS</i><sub>prev</sub>|<sup>2</sup>&le;2|<i>S</i><sub>curr</sub>|<sup>2</sup>+2|<i>S</i><sub>prev</sub>|<sup>2</sup> under |<i>w</i>|<sup>2</sup>,|<i>g</i>|<sup>2</sup>&le;1 (superseded at depth <i>L</i> by Thm 7).</td></tr>
  <tr class="hl"><td>Thm 7 (v0.4)</td><td><code>complex_givens_scaled_energy_product</code>, <code>complex_givens_scaled_L_layer_lyapunov</code>, <code>complex_givens_scaled_L_layer_unitary_eq</code>, <code>complex_stateflow_scaled_convex_L_layer</code>, <code>gauge_manifold_compression_criterion</code>, <code>committedLen4_eq_prefix_sum</code>, <code>complex_wy_spec_overhead_ceiling</code></td><td>Denominator-cleared rational arbitrary-depth <i>L</i> Givens product/unitary-equality/Lyapunov bounds (|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>&le;<i>q<sub>&ell;</sub></i><sup>2</sup>) and scalar max-register envelope bound (2(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>)&le;<i>q<sub>&ell;</sub></i><sup>2</sup>) admitting nontrivial fractional mixing; Gauge-Manifold compression iff 2<i>GR</i>&lt;(<i>G</i>&minus;1)<i>D</i>; conditional-prefix identity <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> and overhead ceiling <i>t</i><sub>ver</sub>+<i>d</i>&ge;4<i>t</i><sub>seq</sub>.</td></tr>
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

<p>Across <i>H</i>&isin;{{8,16,32,64}}, Prime-Log maintains strictly positive FP32/FP64 Diophantine gaps (<code>0.016684 &rarr; 0.006251 &rarr; 0.002381 &rarr; 0.001064 rad</code>), achieving <b>56.25% (9.0&times;)</b> / <b>43.75% (56.1&times;)</b> Top-1 pure-phase recall vs. RoPE Geometric (6.25% / 0.78%; Uniform Linear edges average recall at 60.94%/45.31% while suffering exact <b>1.0000</b> worst-case aliasing coherence). Zero-vocab E-CPBC achieves <b>99.84% mean 1-byte mid-edit resync</b> across 5 scripts (Japanese UTF-8 <b>100.00%</b>, Rust <b>100.00%</b>, English 99.78%, Python 99.78%, LaTeX Math 99.62%).</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>Figure 1.</b> Left: Pure-phase complex associative recall (<i>K</i>=64@4k, <i>K</i>=128@16k) and <i>H</i>=8..64 FP32 Diophantine gap. Right: Zero-vocab E-CPBC 5-script 1-byte mid-edit resync (99.62%&ndash;100.00%).</div>
</div>

<h2>3. Pure-Rust CPU &amp; CUDA Efficiency: Complex-WY-Spec, Gauge-Manifold &amp; Y-Axis Trade-Off</h2>
<p>Compiled with <code>rustc -O</code> (zero external crates, zero GPU, <code>bench_fourd_v03_cpu.rs</code>): (1) <b>Lossless Complex-WY-Spec (4-Token Verification)</b> amortizes each weight-matrix row read across 4 draft tokens inside the <i>O</i>(1) Prime-Log recurrence without KV truncation, achieving <b><code>0.000e0</code> FP64 max diff</b>, <b>0 argmax mismatches</b>, <b>4.0&times; weight-read amortization</b>, and <b>1.99&times; CPU speedup</b> (363.84 &mu;s &rarr; 182.77 &mu;s). (2) <b>Gauge-Manifold (<i>G</i>=4 shared bases across 16 layers, <i>D</i>=512, <i>R</i>=16)</b> compresses full-module weights <b>3.16&times;</b> (16.00 MB &rarr; 5.06 MB; pure matrix ratio <i>GD</i><sup>2</sup>/(<i>D</i><sup>2</sup>+2<i>GDR</i>) = <b>3.20&times;</b>) at near-parity step latency (1.476 vs. 1.404 ms, +5.1% low-rank compute when 16 MB fits in L3), while the <i>O</i>(1) Prime-Log SSM step remains flat across 1k&ndash;128k (<code>1.777 &rarr; 1.769 &mu;s</code>; <b>0 B</b> state growth).</p>

<div class="fig-box">
  <img src="__F5__" alt="Pure-Rust Complex-WY-Spec, Gauge-Manifold and O(1) 128k Scaling"/>
  <div class="fig-cap"><b>Figure 2.</b> Pure-Rust CPU (<code>rustc -O</code>, zero GPU): Left: 4-token lossless <code>Complex-WY-Spec</code> (1.99&times; speedup, 0.0 FP64 diff) &amp; <code>Gauge-Manifold G=4</code> (3.16&times; weight compression). Right: Strictly flat <i>O</i>(1) Prime-Log SSM step latency across 1k&ndash;128k (0 B state growth).</div>
</div>

<div class="tbl-cap"><b>Table 3.</b> Y-Axis long-context storage trade-off at <i>T</i>=128k (RPER Offloaded K/V vs. Source-Text Recompute) &amp; RTX 4080 Pure-Rust + CUDA <code>sm_89</code> reference (mix+mem path only; shared FFN GEMMs excluded).</div>
<table>
  <tr><th>Subsystem / Design Choice</th><th>Memory / Bandwidth Profile</th><th>Revocation / Parity &amp; Measured Latency</th></tr>
  <tr><td><b>Y-Axis Option A: RPER Offloaded K/V</b></td><td>~4.0 GB pinned Host RAM + ~8.0 MB GPU envelopes (128k)</td><td><i>O</i>(1) 2-bit mask (<code>&minus;&infin;</code>), 0 recompute; <b>244.8 &mu;s</b> @ 128k (108.4&times; vs. Full Attn)</td></tr>
  <tr><td><b>Y-Axis Option B: Source-Text Recompute</b></td><td>~0.5 MB raw UTF-8 text (0 Host KV RAM)</td><td><i>O</i>(<i>M</i>) prefill per retrieved doc; trivial text deletion (best for ultra-low-RAM edge)</td></tr>
  <tr class="hl"><td><b>RTX 4080 Unified E2E Mix+Mem Path</b></td><td>160.0 KB/layer <i>O</i>(1) SSM + 1,056-tok 2D-RPER</td><td><b>324.0 &mu;s/step</b> (80.2&times; vs. 25,987 &mu;s ref); 36L detach <b>0.00000000</b>; E-CPBC <b>5.70 GB/s</b></td></tr>
</table>

<h2>4. Deep-Layer Lyapunov Stability, Honest Gauge-Manifold Audit &amp; Speculative Crossover (v0.4)</h2>
<p>Three quantitative CPU verification suites (<code>bench_fourd_v04_cpu.py</code>, <code>results_v04_theory_and_audit.json</code>) establish the exact operating boundaries of FourD v0.4's inter-layer transport, weight sharing, speculative decoding, and phase scaling (Table 4, Figure 3):</p>
<p><b>(1) 64-Layer StateFlow Energy Stability &amp; Exact Rational Witnesses.</b> Under v0.3's Theorem 6 condition (|<i>w</i>|,|<i>g</i>|&le;1), 64 layers reach <i>F</i><sub>66</sub><sup>2</sup>=<b>10<sup>{r64['v03_fib_log10']:.2f}</sup></b> in the shift-register Fibonacci recurrence (attained by unit gains), while the loose duplicated-input 4<sup><i>L</i></sup> envelope reaches 4<sup>64</sup>=<b>10<sup>{r64['v03_coherent_log10']:.2f}</sup></b> (unattainable by the shift register for <i>L</i>&ge;2). Under v0.4 Theorem 7l&ndash;7o, 6 exact arbitrary-precision integer-arithmetic 64-layer witnesses&mdash;covering nontrivial rational mixing (3,4<i>i</i>,<i>q</i>=5), contractive (4+2<i>i</i>,2<i>i</i>,<i>q</i>=5, exact 24/25), scalar boundary/strict (<i>q</i>=10), and heterogeneous stacks alternating <i>q</i>&isin;{{5,10,13}}&mdash;verify <b>0 integer residual</b>, <b>0 bound violations</b>, and max normalized FP64 channel deviation <b>{max_rat_fp_dev:.2e}</b>. On the continuous-angle FP64 benchmark, exact unitary Givens preserves unit energy (<b>1.000000</b>, max drift <b>{e1['max_unitary_energy_drift_64L']:.2e}</b>), contractive Givens (0.96) tracks 0.96<sup><i>L</i></sup> to <b>{r64['v04_damped_energy']:.4f}</b> (max dev <b>{e1['max_damped_dev_from_096_pow_L']:.2e}</b>), and scalar convex StateFlow keeps the max-register envelope <i>M<sub>&ell;</sub></i> non-increasing (max increase <b>{e1['max_scalar_reg_env_increase_64L']:.1e}</b>; current-channel energy reaches <b>{r64['v04_convex_energy']:.3f}</b> at depth 64 while the non-increasing max-register envelope reaches <b>{r64['v04_convex_max_reg_env']:.3f}</b>, whereas individual channel energy can rise, e.g. <i>w</i>=<i>g</i>=1/2, <i>s</i><sub>0</sub>=1, <i>s</i><sub>&minus;1</sub>=&minus;1 jumps {sc_ce['e1']:.1f}&rarr;{sc_ce['e2']:.2f} while <i>M<sub>&ell;</sub></i>&le;1).</p>
<p><b>(2) Synthetic Gauge-Manifold <i>G</i>=4 Reconstruction &amp; Variance-Normalized KL Audit.</b> Previous v0.3 measured <i>G</i>=4 weight compression without auditing reconstruction fidelity. Using a group-mean base with truncated-SVD residuals on synthetic 4-layer groups (<i>W<sub>g</sub></i>=&radic;<i>&rho;</i><i>S</i>+&radic;(1&minus;<i>&rho;</i>)&Delta;<sub><i>g</i></sub>, power-law singular spectra, paired across <i>&rho;</i>&isin;{{0.00, 0.60, 0.85, 0.95}}, <i>D</i>&isin;{{256, 512, 1024}}, <i>R</i>&isin;{{8, 16, 32, 64}}; 48 rows verified against exact &radic;(1&minus;<i>&rho;</i>) singular-value-tail homogeneity to &lt;10<sup>&minus;10</sup>), realized mean pairwise Frobenius cosines match <i>&rho;</i> closely at <i>D</i>=512 (<b>{g512_00_16['realized_mean_pairwise_cos']:.4f}</b>, <b>{g512_60_16['realized_mean_pairwise_cos']:.4f}</b>, <b>{g512_85_16['realized_mean_pairwise_cos']:.4f}</b>, <b>{g512_95_16['realized_mean_pairwise_cos']:.4f}</b>). At <i>D</i>=512, <i>R</i>=16 (3.20&times; matrix compression), the sampled synthetic groups fail the &le;15% mean Frobenius criterion at <i>&rho;</i>&isin;{{0.00, 0.60}} (<b>{g512_00_16['mean_rel_frob_err']*100:.2f}%</b> / <b>{g512_60_16['mean_rel_frob_err']*100:.2f}%</b>; variance-normalized synthetic output KL <b>{g512_00_16['mean_logit_kl']:.4f}</b> / <b>{g512_60_16['mean_logit_kl']:.4f}</b>) and pass at <i>&rho;</i>&isin;{{0.85, 0.95}} (<b>{g512_85_16['mean_rel_frob_err']*100:.2f}%</b> [range {g512_85_16['min_rel_frob_err']*100:.2f}&ndash;{g512_85_16['max_rel_frob_err']*100:.2f}%], cos=<b>{g512_85_16['mean_output_cos']:.4f}</b>, norm-KL=<b>{g512_85_16['mean_logit_kl']:.4f}</b>; <i>&rho;</i>=0.95: <b>{g512_95_16['mean_rel_frob_err']*100:.2f}%</b>, norm-KL=<b>{g512_95_16['mean_logit_kl']:.4f}</b>), with <i>D</i>=1024, <i>R</i>=16 at <i>&rho;</i>=0.85 passing at <b>{g1024_85_16['mean_rel_frob_err']*100:.2f}%</b> (3.56&times;) and <i>D</i>=512, <i>R</i>=32 at <b>{g512_85_32['mean_rel_frob_err']*100:.2f}%</b> (2.67&times;). Because the crossover depends on residual spectrum, rank, and sharing estimator, Gauge-Manifold is scoped as a shared-basis parameterization for high-similarity layer groups rather than a universal post-hoc compressor.</p>
<p><b>(3) Complex-WY-Spec Prefix Law, Dependence Counterexamples, Overhead Ceiling &amp; Phase SNR (<i>H</i>=8..128).</b> Under a 4-output block (1 guaranteed token + 3 conditional draft positions with <i>q<sub>j</sub></i>=Pr(<i>A<sub>j</sub></i>|<i>A</i><sub>1</sub>,&hellip;,<i>A</i><sub><i>j</i>&minus;1</sub>)), Theorem 7h proves exact indicator decomposition <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> without assuming independence; Theorem 7i recovers 1+<i>p</i>+<i>p</i><sup>2</sup>+<i>p</i><sup>3</sup> in the homogeneous special case <i>q</i><sub>1</sub>=<i>q</i><sub>2</sub>=<i>q</i><sub>3</sub>=<i>p</i>. Calibrated to v0.3's Pure-Rust CPU verification-only boundary (<i>t</i><sub>seq,4</sub>={e3['seq_4tok_us']:.2f} &mu;s, <i>t</i><sub>ver,4</sub>={e3['spec_4tok_us']:.2f} &mu;s, explicit per-block drafting overhead <i>d</i> &mu;s), solving 1+<i>p</i>+<i>p</i><sup>2</sup>+<i>p</i><sup>3</sup>=4(<i>t</i><sub>ver,4</sub>+<i>d</i>)/<i>t</i><sub>seq,4</sub> yields zero-overhead breakeven <b><code>p*(d=0) = {p_star:.4f}</code></b> (residual {e3['p_breakeven_residual']:.1e}), rising to <b>{ov[20]['p_breakeven']:.4f}</b> (<i>d</i>=20 &mu;s), <b>{ov[50]['p_breakeven']:.4f}</b> (<i>d</i>=50 &mu;s), and <b>{ov[100]['p_breakeven']:.4f}</b> (<i>d</i>=100 &mu;s), with Theorem 7k proving zero strict speedup for <b><code>d &ge; {d_ceil:.2f} &mu;s</code></b> even at <i>p</i>=1. Crucially, marginal acceptance <i>p</i>=0.50 alone is non-identifiable: at <i>d</i>=0, independent (<i>q<sub>j</sub></i>=0.5, <i>E</i>[<i>m</i>]=1.875, <b>{dep['independent']['effective_speedup_x']:.2f}&times;</b>), perfectly correlated (<i>q</i><sub>1</sub>=0.5, <i>q</i><sub>2</sub>=<i>q</i><sub>3</sub>=1, <i>E</i>[<i>m</i>]=2.500, <b>{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times;</b>), and alternating random-phase (<i>q</i><sub>1</sub>=0.5, <i>q</i><sub>2</sub>=0, <i>E</i>[<i>m</i>]=1.500, <b>{dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;</b>) processes reverse the parity verdict at identical marginal <i>p</i>. Under homogeneous acceptance (<i>d</i>=0), <i>p</i>=0.60, 0.80, 0.90, 1.00 achieve <b>{sw[0.6]['effective_speedup_x']:.2f}&times;</b>, <b>{sw[0.8]['effective_speedup_x']:.2f}&times;</b>, <b>{sw[0.9]['effective_speedup_x']:.2f}&times;</b>, and <b>{sw[1.0]['effective_speedup_x']:.2f}&times;</b> lossless speedup. For <i>K</i>=64 distinct uniformly sampled positions among <i>T</i>=512 and independent zero-mean unit-power payloads, exact triangular-lag-weighted interference (Pr(|<i>t<sub>i</sub></i>&minus;<i>t<sub>j</sub></i>|=&delta;)=2(<i>T</i>&minus;&delta;)/(<i>T</i>(<i>T</i>&minus;1)), cross-checked against the frequency-domain Parseval identity to max error <b>{e3['phase_max_parseval_err']:.2e}</b>) yields Prime-Log SNR gains of <b>{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b>, <b>{snr[16]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b>, <b>{snr[32]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b>, <b>{snr[64]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b>, and <b>{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> over canonical RoPE Geometric across <i>H</i>=8..128 (at <i>H</i>=128, SNR {snr[128]['snr_k64_prime']:.3f} vs. {snr[128]['snr_k64_rope']:.3f}). Crucially, an endpoint-matched geometric control (&omega;<sub><i>h</i></sub><sup><i>G</i></sup> spanning [&omega;<sub>min</sub><sup><i>P</i></sup>, &omega;<sub>max</sub><sup><i>P</i></sup>]) outperforms Prime-Log throughout this grid (Prime-Log/control: <b>{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[16]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[32]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[64]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</b>; <i>H</i>=128 SNR {snr[128]['snr_k64_matched']:.3f}), demonstrating sensitivity to frequency allocation: exact algebraic non-resonance alone does not imply superior finite-context ensemble SNR.</p>

<div class="tbl-cap"><b>Table 4.</b> FourD v0.4 boundary audits: synthetic group-mean + SVD Gauge-Manifold <i>G</i>=4 accuracy &amp; variance-normalized synthetic output KL (<i>D</i>=512, <i>R</i>=16/32; <i>D</i>=1024, <i>R</i>=16) and triangular-lag pure-phase SNR ratios (<i>T</i>=512, <i>K</i>=64).</div>
<table>
  <tr><th>Gauge-Manifold Setting (<i>G</i>=4)</th><th class="num">Comp.</th><th class="num">Rel. Frob</th><th class="num">Cos</th><th class="num">Norm-KL</th><th>Gate</th><th>Phase SNR (<i>H</i>)</th><th class="num">vs. RoPE</th><th class="num">vs. Matched</th></tr>
  <tr class="fail"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.00 (uncorr.)</td><td class="num">3.20&times;</td><td class="num">{g512_00_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_00_16['mean_output_cos']:.4f}</td><td class="num">{g512_00_16['mean_logit_kl']:.4f}</td><td><b>FAIL</b></td><td><i>H</i>=8</td><td class="num">{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="fail"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.60 (moderate)</td><td class="num">3.20&times;</td><td class="num">{g512_60_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_60_16['mean_output_cos']:.4f}</td><td class="num">{g512_60_16['mean_logit_kl']:.4f}</td><td><b>FAIL</b></td><td><i>H</i>=16</td><td class="num">{snr[16]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[16]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="hl"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.85 (boundary)</td><td class="num">3.20&times;</td><td class="num">{g512_85_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_85_16['mean_output_cos']:.4f}</td><td class="num">{g512_85_16['mean_logit_kl']:.4f}</td><td><b>PASS</b></td><td><i>H</i>=32</td><td class="num">{snr[32]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[32]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="hl"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.95 (high-<i>&rho;</i>)</td><td class="num">3.20&times;</td><td class="num">{g512_95_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_95_16['mean_output_cos']:.4f}</td><td class="num">{g512_95_16['mean_logit_kl']:.4f}</td><td><b>PASS</b></td><td><i>H</i>=64</td><td class="num">{snr[64]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[64]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr><td><i>D</i>=512, <i>R</i>=32 / <i>D</i>=1024, <i>R</i>=16 (<i>&rho;</i>=0.85)</td><td class="num">2.67&times;/3.56&times;</td><td class="num">{g512_85_32['mean_rel_frob_err']*100:.2f}%/{g1024_85_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_85_32['mean_output_cos']:.4f}/{g1024_85_16['mean_output_cos']:.4f}</td><td class="num">{g512_85_32['mean_logit_kl']:.4f}/{g1024_85_16['mean_logit_kl']:.4f}</td><td><b>PASS</b></td><td><i>H</i>=128</td><td class="num"><b>{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b></td><td class="num">{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
</table>

<div class="fig-box">
  <img src="__F6__" alt="FourD v0.4 Lyapunov Stability, Gauge-Manifold Audit, Complex-WY-Spec Breakeven and SNR Scaling"/>
  <div class="fig-cap"><b>Figure 3 (v0.4).</b> (01) 64-layer StateFlow energy: v0.3 shift-register Fibonacci (<i>F</i><sub>66</sub><sup>2</sup>=10<sup>{r64['v03_fib_log10']:.1f}</sup>) and duplicated-input 4<sup><i>L</i></sup> envelope (10<sup>{r64['v03_coherent_log10']:.1f}</sup>) vs. v0.4 exact unitary Givens (1.000, drift {e1['max_unitary_energy_drift_64L']:.2e}) and scalar convex (current-channel {r64['v04_convex_energy']:.3f}, max-register envelope {r64['v04_convex_max_reg_env']:.3f}). (02) Synthetic group-mean + SVD Gauge-Manifold <i>G</i>=4 grid (<i>D</i>=512): sampled groups fail &le;15% gate at <i>&rho;</i>&isin;{{0.00,0.60}} and pass at <i>&rho;</i>&isin;{{0.85,0.95}}. (03) Complex-WY-Spec homogeneous speedup with zero-overhead breakeven <code>p*(d=0)={p_star:.4f}</code>, dependence counterexamples at <i>p</i>=0.50 ({dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;/&thinsp;{dep['independent']['effective_speedup_x']:.2f}&times;/&thinsp;{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times;), and drafting overhead ceiling <code>d&ge;{d_ceil:.2f} &mu;s</code>. (04) Triangular-lag pure-phase SNR ratios (<i>T</i>=512, <i>K</i>=64): Prime-Log gains {snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;&rarr;{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times; over canonical RoPE, while endpoint-matched geometric control outperforms Prime-Log ({snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;&rarr;{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;).</div>
</div>

<h2>5. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> (1) From-scratch GPU training remains validated at 58.5M on 10.94 MB WikiText-2; multi-billion multilingual pretraining and <i>O</i>(log <i>n<sub>c</sub></i>) parallel complex scan training speedup remain GPU-stage work. (2) Pure-Rust <code>Gauge-Manifold G=4</code> at <i>D</i>=512 fits in L3 cache (+5.1% step time), and our v0.4 synthetic group-mean + SVD audit shows that on the sampled power-law grid, <i>&rho;</i>&isin;{{0.00, 0.60}} fails the &le;15% gate while <i>&rho;</i>&isin;{{0.85, 0.95}} passes (exact crossover depends on residual spectrum, rank, and estimator; real-checkpoint validation remains GPU-stage work). (3) The 80.2&times;/108.4&times; RTX 4080 speedups isolate sequence-mixing and memory kernels (excluding shared FFN GEMMs), and <code>Complex-WY-Spec</code> accelerates end-to-end decoding only when expected prefix length <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> exceeds 4(<i>t</i><sub>ver,4</sub>+<i>d</i>)/<i>t</i><sub>seq,4</sub> (<code>p*(d=0)={p_star:.4f}</code> under homogeneous zero-overhead assumptions; strictly infeasible for <code>d&ge;{d_ceil:.2f} &mu;s</code>). Together, FourD v0.4 delivers an audited, arbitrary-depth Lyapunov-stable, tokenizer-free <i>O</i>(1)-state architecture backed by 7 Lean 4.36.0 theorem families ({d['lean_count']} theorems, <code>0 sorry</code>).</p>

<h2>References</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. &nbsp; [2] T. Dao and A. Gu, <i>Mamba-2</i>, ICML 2024. &nbsp; [3] S. Yang et al., <i>Gated Delta Networks</i>, ICLR 2025. &nbsp; [4] A. Pagnoni et al., <i>Byte Latent Transformer</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest</i>, ICML 2024. &nbsp; [6] G. Xiao et al., <i>StreamingLLM</i>, ICLR 2024. &nbsp; [7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 1966. &nbsp; [8] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def build_ja(d: dict) -> str:
    e1 = d["exp1_stateflow_64L"]
    e2 = d["exp2_gauge_manifold_audit"]["rows"]
    e3 = d["exp3_spec_and_phase_snr"]
    r16, r32, r64 = _lookup_L(e1["rows"], 16), _lookup_L(e1["rows"], 32), _lookup_L(e1["rows"], 64)
    rw = e1["exact_rational_witnesses"]
    max_rat_fp_dev = max(v["max_fp64_vs_exact_channel_dev"] for v in rw.values())
    sc_ce = e1["scalar_nonmono_counterexample"]
    g512_00_16 = _lookup_gauge(e2, 512, 0.0, 16)
    g512_60_16 = _lookup_gauge(e2, 512, 0.6, 16)
    g512_85_16 = _lookup_gauge(e2, 512, 0.85, 16)
    g512_95_16 = _lookup_gauge(e2, 512, 0.95, 16)
    g512_85_32 = _lookup_gauge(e2, 512, 0.85, 32)
    g1024_85_16 = _lookup_gauge(e2, 1024, 0.85, 16)
    p_star = e3["p_breakeven"]
    d_ceil = e3["d_overhead_ceiling_us"]
    dep = {r["process"]: r for r in e3["dependence_counterexamples"]}
    ov = {round(r["overhead_us"]): r for r in e3["overhead_sensitivity"]}
    snr = {r["H"]: r for r in e3["phase_snr_scaling"]}
    sw = {r["p_acc"]: r for r in e3["acceptance_sweep"]}

    return f"""
<div class="header-block">
  <h1 class="paper-title">FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer</h1>
  <div class="subtitle">プレプリント v0.4 &middot; 任意深さ Givens StateFlow・Gauge-Manifold 精度境界・Complex-WY-Spec 接頭辞法則 ＆ Lean 4.36.0（7 定理群・{d['lean_count']} 定理）</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/fourd</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>トークナイザ不要・<i>O</i>(1) 状態ポスト Transformer <b>FourD（v0.4）</b>を提示する。FourD は (i) E-CPBC + 非可換 SU(2) バイトパッチ符号化、(ii) Sub-Nyquist 素数対数複素再帰（&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>、無条件 mod 2&pi; 非共鳴）、(iii) 2-bit 出所管理付き 2D-RPER 疎検索、(iv) Prompt-0 可逆制御を統合する。WikiText-2 全量 3-seed 学習で <b>58.537M FourD</b> は <b>59.162M TF+BPE-4k</b>・<b>67.027M TF+BPE-16k</b> を Iso-Bytes（<b>&minus;0.3245 / &minus;0.3339 BPB</b>）および Iso-Clock 90 秒（<b>&minus;0.1262 / &minus;0.1353 BPB</b>）で圧倒し、Pure-Rust + CUDA <code>sm_89</code> で <b>324.0 &mu;s/step</b>（128k 混合＋記憶パス 80.2&times;）、Pure-Rust CPU 無損失 4 トークン <b>Complex-WY-Spec</b> で <b>FP64 誤差 0.000e0</b>・<b>1.99&times; 高速化</b>（363.84&rarr;182.77 &mu;s）を達成した。<b>v0.4 新規拡張（深層安定性と圧縮精度境界の完全閉包）：</b>(a) v0.3 定理 6 の多層累積発散（シフトレジスタ Fibonacci <i>F</i><sub>66</sub><sup>2</sup>=<b>10<sup>{r64['v03_fib_log10']:.2f}</sup></b>・入力重複 4<sup>64</sup>=<b>10<sup>{r64['v03_coherent_log10']:.2f}</sup></b> 上界）を解消し、正の層別分母 <i>q<sub>&ell;</sub></i> を通分した<b>有理複素ゲイン任意深さ <i>L</i> StateFlow</b>を独立 Lean 4.36.0（<b>7 定理群・全 {d['lean_count']} 公開定理・0 sorry</b>・Mathlib ゼロ）で機械証明した：<b>2 チャネル Givens</b>（|<i>W</i>|<sup>2</sup>+|<i>G</i>|<sup>2</sup>=<i>q</i><sup>2</sup> で厳密ユニタリ・64 層 FP64 ドリフト <b>{e1['max_unitary_energy_drift_64L']:.2e}</b>；&le;<i>q</i><sup>2</sup> で縮小スケール・ユニタリ）および<b>スカラー凸縮小</b>（2(|<i>W</i>|<sup>2</sup>+|<i>G</i>|<sup>2</sup>)&le;<i>q</i><sup>2</sup>、64 層で現チャネルエネルギー <b>{r64['v04_convex_energy']:.3f}</b>・非増加最大レジスタ包絡線 <i>M</i><sub>64</sub>=<b>{r64['v04_convex_max_reg_env']:.3f}</b>）；(b) <b>Gauge-Manifold <i>G</i>=4</b>（群平均基底＋打切り SVD 残差）の合成冪乗則スペクトル監査（<i>D</i>&isin;{{256,512,1024}}）により、<i>D</i>=512, <i>R</i>=16 の標本群は混合係数 <i>&rho;</i>&isin;{{0.00, 0.60}} で 15% 基準に<b>不合格</b>（<b>{g512_00_16['mean_rel_frob_err']*100:.2f}%</b> / <b>{g512_60_16['mean_rel_frob_err']*100:.2f}%</b>）、<i>&rho;</i>&isin;{{0.85, 0.95}} で<b>合格</b>（<b>{g512_85_16['mean_rel_frob_err']*100:.2f}%</b>・正規化 KL=<b>{g512_85_16['mean_logit_kl']:.4f}</b>；<b>{g512_95_16['mean_rel_frob_err']*100:.2f}%</b>・正規化 KL=<b>{g512_95_16['mean_logit_kl']:.4f}</b>）となる境界を実証した；(c) <b>Complex-WY-Spec</b> の一般条件付き接頭辞法則 <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> とオーバヘッド上限を Lean 証明し（均質・無負荷特化 <b><code>p*(d=0) = {p_star:.4f}</code></b>、上限 <b><code>d &ge; {d_ceil:.2f} &mu;s</code></b>、同一周辺採択率 <i>p</i>=0.50 で {dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;&ndash;{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times; へ逆転する依存反例を実証）、三角ラグ分布による純位相 SNR 監査（<i>T</i>=512, <i>K</i>=64）で標準 RoPE 対比 <b>{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;&rarr;{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> の利得を確認する一方、端点一致幾何対照群が Prime-Log を上回る（<b>{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;&rarr;{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</b>）周波数配分依存性を明らかにした。</p>
</div>

<h2>1. 統合アーキテクチャ ＆ Lean 4.36.0 形式検証（7 定理群・{d['lean_count']} 定理・0 sorry）</h2>
<p>姉妹研究（<code>local-intervention-4d v0.3</code>）で凍結 <i>O</i>(1) 状態 Prime-Log FourD 基盤上の反実仮想局所ゲート（対反射ハーネス +23.14 pp・0.743&times; 費用、閉ループ 4 ターン 94.78% vs 7.53%、Cross-Persona 誤適用 0.00%）が実証済である。<b>v0.4 における有理複素ゲイン任意深さ StateFlow 安定化（定理 7）：</b>v0.3 定理 6 の単ステップ評価は <i>L</i> 層累積でシフトレジスタ Fibonacci <i>F</i><sub>66</sub><sup>2</sup>=10<sup>{r64['v03_fib_log10']:.2f}</sup> および入力重複 4<sup>64</sup>=10<sup>{r64['v03_coherent_log10']:.2f}</sup> 上界へ発散する。無通分ガウス整数（|<i>w</i>|<sup>2</sup>,|<i>g</i>|<sup>2</sup>&isin;<b>N</b>）では非自明な分数混合が排除されるため、v0.4 では正の層別分母 <i>q<sub>&ell;</sub></i>&ge;1（累積積 <i>P<sub>L</sub></i>=&prod;<i>q<sub>&ell;</sub></i>）を通分した<b>有理複素ゲイン</b> <i>w<sub>&ell;</sub></i>=<i>W<sub>&ell;</sub></i>/<i>q<sub>&ell;</sub></i>, <i>g<sub>&ell;</sub></i>=<i>G<sub>&ell;</sub></i>/<i>q<sub>&ell;</sub></i> 上で任意有限層スタックを機械証明した：(1) <b>2 チャネル Givens</b> は正確な積恒等式 |<i>A<sub>L</sub></i>|<sup>2</sup>+|<i>B<sub>L</sub></i>|<sup>2</sup>=(&prod;(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>))(|<i>A</i><sub>0</sub>|<sup>2</sup>+|<i>B</i><sub>0</sub>|<sup>2</sup>) を満たし（=<i>q<sub>&ell;</sub></i><sup>2</sup> で厳密ユニタリ、&le;<i>q<sub>&ell;</sub></i><sup>2</sup> で縮小スケール・ユニタリ）、(2) <b>スカラー凸縮小</b> (<i>A</i>',<i>B</i>')=(<i>W<sub>&ell;</sub>A</i>+<i>G<sub>&ell;</sub>B</i>, <i>q<sub>&ell;</sub>A</i>) は 2(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>)&le;<i>q<sub>&ell;</sub></i><sup>2</sup> の下で最大レジスタ包絡線 |<i>A<sub>L</sub></i>|<sup>2</sup>,|<i>B<sub>L</sub></i>|<sup>2</sup>&le;<i>P<sub>L</sub></i><sup>2</sup><i>E</i> を保持する（実複素ゲイン一般への拡張は連続性による形式証明外の帰結、FP64 丸め安定性は第 4 節で実証）。全 <b>7 定理群（{d['lean_count']} 公開定理・{d['lean_lines']} 行）</b>は独立 Lean 4.36.0 検証済（Mathlib ゼロ・<code>0 sorry</code>・0 警告）：</p>

<div class="tbl-cap"><b>表 1.</b> <code>FourD_Unified_Proofs.lean</code>（v0.4）の機械検証済み 7 定理群（全 {d['lean_count']} 公開定理・0 sorry・0 警告）。</div>
<table>
  <tr><th>定理群</th><th>主要 Lean 識別子</th><th>証明済み構造不変量</th></tr>
  <tr><td>Thm 1</td><td><code>primePowerProd_eq_imp_exps_eq</code></td><td>任意有限リストの互いに素な素数べき積の一意性（{{&alpha; ln <i>p<sub>h</sub></i>}} の <b>Q</b>-線形独立性の代数的核心）。</td></tr>
  <tr><td>Thm 2</td><td><code>complex_mul_normSq</code>, <code>complex_damped_contraction</code>, <code>complex_ssm_recurrent_eq_parallel</code></td><td>ノルム乗法性、減衰縮小性（|<i>w</i>|<sup>2</sup>&le;1）、<i>O</i>(1) 単ステップ再帰とべき級数展開の代数同値性。</td></tr>
  <tr><td>Thm 3</td><td><code>rper_coord_envelope_sound</code>, <code>rper_union_mem</code>, <code>rper_revocation_zero_leak</code></td><td>座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（<code>prov=2</code>）の寄与恒等ゼロ。</td></tr>
  <tr><td>Thm 4</td><td><code>nullspace_lora_exact_detach_*</code>, <code>nullspace_orthogonality_zero_proj</code></td><td>非活性またはゼロゲート時の整数モデル厳密復帰、および各保護基底ベクトルに対する仮定直交性のスカラーゲート下保存。</td></tr>
  <tr><td>Thm 5</td><td><code>o1_state_footprint_invariant</code>, <code>o1_state_strictly_below_kv_from_threshold</code></td><td>FourD の <i>O</i>(1) 再帰状態量 <i>S</i>（軽量 <i>O</i>(<i>T</i>/<i>B</i>) RPER メタデータ別計上）の系列長不変性と KV 優位。</td></tr>
  <tr><td>Thm 6</td><td><code>complex_add_normSq_le_two_sum</code>, <code>complex_stateflow_damped_bound</code></td><td>単ステップ Cauchy&ndash;Schwarz 評価 |<i>wS</i><sub>curr</sub>+<i>gS</i><sub>prev</sub>|<sup>2</sup>&le;2|<i>S</i><sub>curr</sub>|<sup>2</sup>+2|<i>S</i><sub>prev</sub>|<sup>2</sup>（任意深さ <i>L</i> の安定性は Thm 7 で刷新）。</td></tr>
  <tr class="hl"><td>Thm 7 (v0.4)</td><td><code>complex_givens_scaled_energy_product</code>, <code>complex_givens_scaled_L_layer_lyapunov</code>, <code>complex_givens_scaled_L_layer_unitary_eq</code>, <code>complex_stateflow_scaled_convex_L_layer</code>, <code>gauge_manifold_compression_criterion</code>, <code>committedLen4_eq_prefix_sum</code>, <code>complex_wy_spec_overhead_ceiling</code></td><td>通分有理複素ゲインによる任意深さ <i>L</i> の 2ch Givens 積恒等式・ユニタリ保存・縮小安定性（|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>&le;<i>q<sub>&ell;</sub></i><sup>2</sup>）とスカラー最大レジスタ包絡線有界性（2(|<i>W<sub>&ell;</sub></i>|<sup>2</sup>+|<i>G<sub>&ell;</sub></i>|<sup>2</sup>)&le;<i>q<sub>&ell;</sub></i><sup>2</sup>）；Gauge-Manifold 厳密圧縮条件 2<i>GR</i>&lt;(<i>G</i>&minus;1)<i>D</i>；一般条件付き接頭辞法則 <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> とオーバヘッド上限 <i>t</i><sub>ver</sub>+<i>d</i>&ge;4<i>t</i><sub>seq</sub>。</td></tr>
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

<p><i>H</i>=8..64 で Prime-Log は正の FP32/FP64 ギャップ（0.016684&rarr;0.001064 rad）を維持し純位相連想想起で RoPE 比 <b>9.0&times;/56.1&times;</b>（一様線形は最悪干渉 1.0000 崩壊）。語彙ゼロ E-CPBC の 5 言語 1 バイト途中挿入再同期率は平均 <b>99.84%</b>（日本語・Rust 100.00%）。</p>

<div class="fig-box">
  <img src="__F4__" alt="Resonance Scaling and Multilingual Edit Resync"/>
  <div class="fig-cap"><b>図 1.</b> 左：純位相複素連想想起と <i>H</i>=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC 5 言語 1 バイト途中挿入再同期率（99.62%&ndash;100.00%）。</div>
</div>

<h2>3. Pure-Rust CPU・CUDA 効率：Complex-WY-Spec・Gauge-Manifold・Y 軸記憶対比</h2>
<p>Pure-Rust CPU 単体（<code>rustc -O</code>・外部クレート・GPU ゼロ、<code>bench_fourd_v03_cpu.rs</code>）：(1) <b>無損失 Complex-WY-Spec（4 トークン検証）</b>は <b><code>0.000e0</code> FP64 誤差</b>・argmax 不一致 <b>0</b>・重み読込み <b>4.0&times; 償却</b>・CPU <b>1.99&times; 高速化</b>（363.84&rarr;182.77 &mu;s）を実証。(2) <b>Gauge-Manifold（16 層・<i>G</i>=4・<i>D</i>=512・<i>R</i>=16）</b>はモジュール全体で <b>3.16&times; 圧縮</b>（16.00&rarr;5.06 MB；純行列比 <b>3.20&times;</b>；16 MB が L3 内のため計算比 +5.1%）、Prime-Log <i>O</i>(1) ステップは 1k&ndash;128k で厳密平坦（<code>1.777&rarr;1.769 &mu;s</code>・状態増分 <b>0 B</b>）。</p>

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

<h2>4. 深層リアプノフ安定性・Gauge-Manifold 精度境界監査・投機損益分岐（v0.4）</h2>
<p>CPU 検証スイート（<code>bench_fourd_v04_cpu.py</code>, <code>results_v04_theory_and_audit.json</code>）により、v0.4 の動作境界を定量特定した（表 4・図 3）：</p>
<p><b>(1) 64 層 StateFlow エネルギー安定性 ＆ 厳密整数有理証人：</b>v0.3 定理 6（|<i>w</i>|,|<i>g</i>|&le;1）ではシフトレジスタ Fibonacci が <i>F</i><sub>66</sub><sup>2</sup>=<b>10<sup>{r64['v03_fib_log10']:.2f}</sup></b> に到達し、入力重複 4<sup><i>L</i></sup> 上界は 4<sup>64</sup>=<b>10<sup>{r64['v03_coherent_log10']:.2f}</sup></b>（<i>L</i>&ge;2 ではシフトレジスタ非到達）へ発散する。v0.4 定理 7l&ndash;7o に対応する 6 種の厳密多倍長整数 64 層証人（非自明分数混合 (3,4<i>i</i>,<i>q</i>=5)、縮小 (4+2<i>i</i>,2<i>i</i>,<i>q</i>=5, 厳密 24/25)、スカラー境界・狭義 <i>q</i>=10、異種分母 <i>q</i>&isin;{{5,10,13}} 交互スタック）は全層で<b>整数残差 0</b>・<b>上界違反 0</b>・正規化 FP64 最大乖離 <b>{max_rat_fp_dev:.2e}</b> を達成した。連続角 FP64 試験でも厳密ユニタリ Givens は <b>1.000000</b>（最大ドリフト <b>{e1['max_unitary_energy_drift_64L']:.2e}</b>）、縮小 Givens（0.96）は <b>{r64['v04_damped_energy']:.4f}</b>（0.96<sup><i>L</i></sup> との差 <b>{e1['max_damped_dev_from_096_pow_L']:.2e}</b>）、スカラー凸縮小は最大レジスタ包絡線 <i>M<sub>&ell;</sub></i> 非増加（最大増分 <b>{e1['max_scalar_reg_env_increase_64L']:.1e}</b>；64 層で現チャネルエネルギーは <b>{r64['v04_convex_energy']:.3f}</b>・非増加最大レジスタ包絡線は <b>{r64['v04_convex_max_reg_env']:.3f}</b> に達する一方、単チャネル自体は <i>w</i>=<i>g</i>=1/2, <i>s</i><sub>0</sub>=1, <i>s</i><sub>&minus;1</sub>=&minus;1 で {sc_ce['e1']:.1f}&rarr;{sc_ce['e2']:.2f} へ増加し得るが <i>M<sub>&ell;</sub></i>&le;1 を維持）を検証した。</p>
<p><b>(2) 合成 Gauge-Manifold <i>G</i>=4 の復元精度・分散正規化出力 KL 監査：</b>群平均基底＋打切り SVD 残差を冪乗則特異値スペクトル合成 4 層群（<i>W<sub>g</sub></i>=&radic;<i>&rho;</i><i>S</i>+&radic;(1&minus;<i>&rho;</i>)&Delta;<sub><i>g</i></sub>、<i>D</i>&isin;{{256,512,1024}}・<i>R</i>&isin;{{8,16,32,64}} の全 48 行で &radic;(1&minus;<i>&rho;</i>) 特異値裾野則と &lt;10<sup>&minus;10</sup> 一致）に適用した結果、<i>D</i>=512 における実現平均対コサインは <b>{g512_00_16['realized_mean_pairwise_cos']:.4f}</b> / <b>{g512_60_16['realized_mean_pairwise_cos']:.4f}</b> / <b>{g512_85_16['realized_mean_pairwise_cos']:.4f}</b> / <b>{g512_95_16['realized_mean_pairwise_cos']:.4f}</b> であった。<i>D</i>=512, <i>R</i>=16（行列 3.20&times; 圧縮）では標本合成群は <i>&rho;</i>&isin;{{0.00, 0.60}} で 15% 基準に<b>不合格</b>（<b>{g512_00_16['mean_rel_frob_err']*100:.2f}%</b> / <b>{g512_60_16['mean_rel_frob_err']*100:.2f}%</b>、分散正規化合成出力 KL <b>{g512_00_16['mean_logit_kl']:.4f}</b> / <b>{g512_60_16['mean_logit_kl']:.4f}</b>）、<i>&rho;</i>&isin;{{0.85, 0.95}} で<b>合格</b>（<b>{g512_85_16['mean_rel_frob_err']*100:.2f}%</b> [範囲 {g512_85_16['min_rel_frob_err']*100:.2f}&ndash;{g512_85_16['max_rel_frob_err']*100:.2f}%]・cos=<b>{g512_85_16['mean_output_cos']:.4f}</b>・正規化 KL=<b>{g512_85_16['mean_logit_kl']:.4f}</b>；<i>&rho;</i>=0.95 で <b>{g512_95_16['mean_rel_frob_err']*100:.2f}%</b>・正規化 KL=<b>{g512_95_16['mean_logit_kl']:.4f}</b>）となり、<i>D</i>=1024, <i>R</i>=16（<i>&rho;</i>=0.85）も <b>{g1024_85_16['mean_rel_frob_err']*100:.2f}%</b>（3.56&times;）、<i>R</i>=32 も <b>{g512_85_32['mean_rel_frob_err']*100:.2f}%</b>（2.67&times;）で合格した。交差点は残差スペクトル・ランク・推定法に依存するため、Gauge-Manifold は高類似層群向け共有基底パラメータ化として位置づける。</p>
<p><b>(3) Complex-WY-Spec 条件付き接頭辞法則・依存反例・オーバヘッド上限と位相 SNR（<i>H</i>=8..128）：</b>4 出力ブロック（1 保証トークン＋3 条件付きドラフト位置、<i>q<sub>j</sub></i>=Pr(<i>A<sub>j</sub></i>|<i>A</i><sub>1</sub>,&hellip;,<i>A</i><sub><i>j</i>&minus;1</sub>)）において、定理 7h は独立仮定なしで <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub> を証明し、定理 7i が均質特化 <i>q</i><sub>1</sub>=<i>q</i><sub>2</sub>=<i>q</i><sub>3</sub>=<i>p</i> で等比級数 1+<i>p</i>+<i>p</i><sup>2</sup>+<i>p</i><sup>3</sup> を回収する。v0.3 Pure-Rust CPU 検証境界（<i>t</i><sub>seq,4</sub>={e3['seq_4tok_us']:.2f} &mu;s、<i>t</i><sub>ver,4</sub>={e3['spec_4tok_us']:.2f} &mu;s、ドラフト負荷 <i>d</i> &mu;s）に対し、無負荷損益分岐は <b><code>p*(d=0) = {p_star:.4f}</code></b>（残差 {e3['p_breakeven_residual']:.1e}）であり、<i>d</i>=20/50/100 &mu;s で <b>{ov[20]['p_breakeven']:.4f}</b> / <b>{ov[50]['p_breakeven']:.4f}</b> / <b>{ov[100]['p_breakeven']:.4f}</b> へ上昇し、定理 7k により <b><code>d &ge; {d_ceil:.2f} &mu;s</code></b> では <i>p</i>=1 でも高速化不能である。また同一周辺採択率 <i>p</i>=0.50（<i>d</i>=0）でも、独立（<i>E</i>[<i>m</i>]=1.875・<b>{dep['independent']['effective_speedup_x']:.2f}&times;</b>）・完全相関（<i>E</i>[<i>m</i>]=2.500・<b>{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times;</b>）・交互位相（<i>E</i>[<i>m</i>]=1.500・<b>{dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;</b>）で高速化可否が逆転するため、周辺採択率単独では損益分岐を識別できない。均質・無負荷条件では <i>p</i>=0.60, 0.80, 0.90, 1.00 が <b>{sw[0.6]['effective_speedup_x']:.2f}&times;</b>, <b>{sw[0.8]['effective_speedup_x']:.2f}&times;</b>, <b>{sw[0.9]['effective_speedup_x']:.2f}&times;</b>, <b>{sw[1.0]['effective_speedup_x']:.2f}&times;</b> を達成する。<i>T</i>=512 から一様非復元抽出した <i>K</i>=64 個の独立零平均・単位電力ペイロードに対する三角ラグ重み干渉（Pr(|<i>t<sub>i</sub></i>&minus;<i>t<sub>j</sub></i>|=&delta;)=2(<i>T</i>&minus;&delta;)/(<i>T</i>(<i>T</i>&minus;1))、周波数領域 Parseval 恒等式との最大誤差 <b>{e3['phase_max_parseval_err']:.2e}</b>）では、Prime-Log は標準 RoPE に対し <i>H</i>=8..128 で <b>{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> &rarr; <b>{snr[16]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> &rarr; <b>{snr[32]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> &rarr; <b>{snr[64]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> &rarr; <b>{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b> の SNR 利得を示す（<i>H</i>=128 で {snr[128]['snr_k64_prime']:.3f} vs {snr[128]['snr_k64_rope']:.3f}）。一方、周波数端点を一致させた幾何対照群（&omega;<sub><i>h</i></sub><sup><i>G</i></sup>&isin;[&omega;<sub>min</sub><sup><i>P</i></sup>,&omega;<sub>max</sub><sup><i>P</i></sup>]）は全格子で Prime-Log を上回り（Prime-Log/対照比 <b>{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[16]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[32]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[64]['snr_gain_vs_matched_geom_x']:.3f}&times;</b> &rarr; <b>{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</b>；<i>H</i>=128 で {snr[128]['snr_k64_matched']:.3f}）、厳密な代数的非共鳴のみでは有限文脈 SNR 優位を含意せず周波数帯域配分が本質的に寄与することを示した。</p>

<div class="tbl-cap"><b>表 4.</b> FourD v0.4 境界監査：合成群平均＋SVD Gauge-Manifold <i>G</i>=4 の精度・分散正規化合成出力 KL（<i>D</i>=512, <i>R</i>=16/32; <i>D</i>=1024, <i>R</i>=16）および三角ラグ純位相 SNR 比（<i>T</i>=512, <i>K</i>=64）。</div>
<table>
  <tr><th>Gauge-Manifold 条件（<i>G</i>=4）</th><th class="num">圧縮</th><th class="num">Frob 誤差</th><th class="num">Cos</th><th class="num">正規化 KL</th><th>判定</th><th>位相 SNR</th><th class="num">対 RoPE</th><th class="num">対一致幾何</th></tr>
  <tr class="fail"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.00（無相関）</td><td class="num">3.20&times;</td><td class="num">{g512_00_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_00_16['mean_output_cos']:.4f}</td><td class="num">{g512_00_16['mean_logit_kl']:.4f}</td><td><b>不合格</b></td><td><i>H</i>=8</td><td class="num">{snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="fail"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.60（中相関）</td><td class="num">3.20&times;</td><td class="num">{g512_60_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_60_16['mean_output_cos']:.4f}</td><td class="num">{g512_60_16['mean_logit_kl']:.4f}</td><td><b>不合格</b></td><td><i>H</i>=16</td><td class="num">{snr[16]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[16]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="hl"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.85（境界）</td><td class="num">3.20&times;</td><td class="num">{g512_85_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_85_16['mean_output_cos']:.4f}</td><td class="num">{g512_85_16['mean_logit_kl']:.4f}</td><td><b>合格</b></td><td><i>H</i>=32</td><td class="num">{snr[32]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[32]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr class="hl"><td><i>D</i>=512, <i>R</i>=16, <i>&rho;</i>=0.95（高相関）</td><td class="num">3.20&times;</td><td class="num">{g512_95_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_95_16['mean_output_cos']:.4f}</td><td class="num">{g512_95_16['mean_logit_kl']:.4f}</td><td><b>合格</b></td><td><i>H</i>=64</td><td class="num">{snr[64]['snr_gain_vs_canonical_rope_x']:.2f}&times;</td><td class="num">{snr[64]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
  <tr><td><i>D</i>=512, <i>R</i>=32 / <i>D</i>=1024, <i>R</i>=16（<i>&rho;</i>=0.85）</td><td class="num">2.67&times;/3.56&times;</td><td class="num">{g512_85_32['mean_rel_frob_err']*100:.2f}%/{g1024_85_16['mean_rel_frob_err']*100:.2f}%</td><td class="num">{g512_85_32['mean_output_cos']:.4f}/{g1024_85_16['mean_output_cos']:.4f}</td><td class="num">{g512_85_32['mean_logit_kl']:.4f}/{g1024_85_16['mean_logit_kl']:.4f}</td><td><b>合格</b></td><td><i>H</i>=128</td><td class="num"><b>{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times;</b></td><td class="num">{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;</td></tr>
</table>

<div class="fig-box">
  <img src="__F6__" alt="FourD v0.4 Lyapunov Stability, Gauge-Manifold Audit, Complex-WY-Spec Breakeven and SNR Scaling"/>
  <div class="fig-cap"><b>図 3（v0.4）.</b> (01) 64 層 StateFlow エネルギー推移：v0.3 シフトレジスタ Fibonacci（<i>F</i><sub>66</sub><sup>2</sup>=10<sup>{r64['v03_fib_log10']:.1f}</sup>）と入力重複 4<sup><i>L</i></sup> 上界（10<sup>{r64['v03_coherent_log10']:.1f}</sup>）に対し、v0.4 厳密ユニタリ Givens は 1.000 平坦（ドリフト {e1['max_unitary_energy_drift_64L']:.2e}）、スカラー凸は現チャネル {r64['v04_convex_energy']:.3f}・非増加最大レジスタ包絡線 {r64['v04_convex_max_reg_env']:.3f}。(02) 合成群平均＋SVD Gauge-Manifold <i>G</i>=4（<i>D</i>=512）：標本群は <i>&rho;</i>&isin;{{0.00,0.60}} 不合格、<i>&rho;</i>&isin;{{0.85,0.95}} 合格。(03) Complex-WY-Spec 均質スイープ（無負荷 <code>p*(d=0)={p_star:.4f}</code>）、<i>p</i>=0.50 依存反例（{dep['alternating_random_phase']['effective_speedup_x']:.2f}&times;/&thinsp;{dep['independent']['effective_speedup_x']:.2f}&times;/&thinsp;{dep['perfectly_correlated']['effective_speedup_x']:.2f}&times;）、およびドラフト負荷上限 <code>d&ge;{d_ceil:.2f} &mu;s</code>。(04) 三角ラグ純位相 SNR 比（<i>T</i>=512, <i>K</i>=64）：標準 RoPE 比 {snr[8]['snr_gain_vs_canonical_rope_x']:.2f}&times;&rarr;{snr[128]['snr_gain_vs_canonical_rope_x']:.2f}&times; に対し、端点一致幾何対照群では {snr[8]['snr_gain_vs_matched_geom_x']:.3f}&times;&rarr;{snr[128]['snr_gain_vs_matched_geom_x']:.3f}&times;。</div>
</div>

<h2>5. 誠実な限界と結論</h2>
<p><b>限界：</b>(1) GPU ゼロから学習は 58.5M・10.94 MB 規模であり、数十億規模多言語学習と <i>O</i>(log <i>n<sub>c</sub></i>) 並列複素スキャン高速化は次回 GPU 工程の課題である。(2) <i>D</i>=512 の <code>Gauge-Manifold G=4</code> は密重み 16 MB が L3 内に収まるため主利点は圧縮（+5.1% 計算時間）であり、v0.4 合成群平均＋SVD 監査では標本冪乗則グリッド上 <i>&rho;</i>&isin;{{0.00,0.60}} が不合格・<i>&rho;</i>&isin;{{0.85,0.95}} が合格となった（厳密な交差点は残差スペクトル・ランク・推定法に依存し、実学習チェックポイント検証は次回 GPU 工程の課題）。(3) 80.2&times;/108.4&times; は系列混合・記憶パス単体の計測であり、<code>Complex-WY-Spec</code> の実効高速化は期待接頭辞長 <i>E</i>[<i>m</i>]=1+<i>q</i><sub>1</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub>+<i>q</i><sub>1</sub><i>q</i><sub>2</sub><i>q</i><sub>3</sub>&gt;4(<i>t</i><sub>ver,4</sub>+<i>d</i>)/<i>t</i><sub>seq,4</sub> で成立する（均質・無負荷特化 <code>p*(d=0)={p_star:.4f}</code>、<code>d&ge;{d_ceil:.2f} &mu;s</code> で高速化不能）。以上により FourD v0.4 は任意深さリアプノフ安定性・圧縮適用境界・投機損益分岐・<i>H</i>=8..128 位相 SNR スケーリングおよび Lean 4.36.0 7 定理群（{d['lean_count']} 定理・<code>0 sorry</code>）を統合実証した。</p>

<h2>参考文献</h2>
<div class="refs">
  <p>[1] A. Vaswani et al., <i>Attention Is All You Need</i>, NeurIPS 2017. &nbsp; [2] T. Dao and A. Gu, <i>Mamba-2</i>, ICML 2024. &nbsp; [3] S. Yang et al., <i>Gated Delta Networks</i>, ICLR 2025. &nbsp; [4] A. Pagnoni et al., <i>Byte Latent Transformer</i>, arXiv:2412.09871, 2024.</p>
  <p>[5] J. Tang et al., <i>Quest</i>, ICML 2024. &nbsp; [6] G. Xiao et al., <i>StreamingLLM</i>, ICLR 2024. &nbsp; [7] A. Baker, <i>Linear Forms in the Logarithms of Algebraic Numbers</i>, Mathematika 1966. &nbsp; [8] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def _html_to_clean_md(html_body: str) -> str:
    """Convert structured manuscript HTML into clean full-text Markdown (no raw tags, no stubs)."""
    s = html_body
    s = re.sub(r"<div class=\"fig-box\">\s*<img[^>]*/>\s*<div class=\"fig-cap\">(.*?)</div>\s*</div>",
               r"\n\1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"header-block\">(.*?)</div>\s*", r"\1\n\n", s, flags=re.S)
    s = re.sub(r"<h1[^>]*>(.*?)</h1>", r"# \1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"subtitle\">(.*?)</div>", r"\n\1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"meta\">(.*?)</div>", r"\n\1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"abstract-box\">\s*<div class=\"abstract-title\">(.*?)</div>\s*<p>(.*?)</p>\s*</div>",
               r"## \1\n\n\2\n\n", s, flags=re.S)
    s = re.sub(r"<h2>(.*?)</h2>", r"\n## \1\n\n", s, flags=re.S)
    s = re.sub(r"<h3>(.*?)</h3>", r"\n### \1\n\n", s, flags=re.S)
    s = re.sub(r"<div class=\"tbl-cap\">(.*?)</div>", r"\n\1\n\n", s, flags=re.S)

    def _conv_table(m: re.Match) -> str:
        tbl = m.group(0)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, flags=re.S)
        lines = []
        for idx, row in enumerate(rows):
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S)
            cleaned = [re.sub(r"\s+", " ", c).strip().replace("|", r"\|") for c in cells]
            lines.append("| " + " | ".join(cleaned) + " |")
            if idx == 0:
                lines.append("| " + " | ".join(["---"] * len(cleaned)) + " |")
        return "\n" + "\n".join(lines) + "\n\n"

    s = re.sub(r"<table>.*?</table>", _conv_table, s, flags=re.S)
    s = re.sub(r"<div class=\"refs\">(.*?)</div>", r"\1\n", s, flags=re.S)
    s = re.sub(r"<p>(.*?)</p>", r"\1\n\n", s, flags=re.S)
    s = re.sub(r"<code>(.*?)</code>", r"`\1`", s, flags=re.S)
    s = re.sub(r"<b>(.*?)</b>", r"**\1**", s, flags=re.S)
    s = re.sub(r"<i>(.*?)</i>", r"*\1*", s, flags=re.S)
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s, flags=re.S)
    s = re.sub(r"<sub>(.*?)</sub>", r"_\1", s, flags=re.S)
    # Strip any remaining HTML tags BEFORE decoding &lt;/&gt; so mathematical inequalities are preserved!
    s = re.sub(r"<[^>]+>", "", s)
    entities = {
        "&middot;": "·", "&ndash;": "–", "&mdash;": "—", "&minus;": "−", "&times;": "×",
        "&plusmn;": "±", "&le;": "≤", "&ge;": "≥", "&lt;": "<", "&gt;": ">", "&amp;": "&",
        "&nbsp;": " ", "&thinsp;": " ", "&hellip;": "…", "&radic;": "√", "&prod;": "∏", "&Delta;": "Δ", "&delta;": "δ", "&ell;": "ℓ", "&omega;": "ω", "&pi;": "π", "&alpha;": "α", "&rho;": "ρ",
        "&mu;": "μ", "&rarr;": "→", "&isin;": "∈", "&sum;": "∑", "&infin;": "∞",
        "&#771;": "\u0303", "&#772;": "\u0304",
    }
    for k, v in entities.items():
        s = s.replace(k, v)
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def write_markdown(html_body: str, md_path: Path, lang: str, pdf_name: str, thms: list[str]) -> None:
    title = (
        "FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control"
        if lang == "en"
        else "FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer"
    )
    fm = (
        "---\n"
        f'title: "{title}"\n'
        'topic: "fourd"\n'
        'version: "v0.4"\n'
        f'lang: "{lang}"\n'
        f'pdf: "{pdf_name}"\n'
        'lean: "../lean/FourD_Unified_Proofs.lean"\n'
        f'lean_theorems: [{", ".join(thms)}]\n'
        "keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, unitary-givens, lyapunov-stability, complex-wy-spec, gauge-manifold, stateflow, 2d-rper, cuda, rust, lean4]\n"
        "---\n\n"
    )
    md_path.write_text(fm + _html_to_clean_md(html_body), encoding="utf-8")


def main() -> None:
    d = load_v04()
    moved = archive_old_versions()
    if moved:
        print(f"[ARCHIVE] Moved {len(moved)} old files -> {ARCHIVE_DIR.name}/: {', '.join(moved)}")
    en_pdf = OUT_DIR / "FourD_v0_4_EN.pdf"
    ja_pdf = OUT_DIR / "FourD_v0_4_JA.pdf"
    en_md = OUT_DIR / "FourD_v0_4_EN.md"
    ja_md = OUT_DIR / "FourD_v0_4_JA.md"

    reps = {
        "__F4__": img_data_uri("fig4_fourd_v02_multilingual_and_scaling.png"),
        "__F5__": img_data_uri("fig5_fourd_v03_spec_and_gauge_manifold.png"),
        "__F6__": img_data_uri("fig6_fourd_v04_lyapunov_and_gauge_audit.png"),
    }
    en_html_raw, ja_html_raw = build_en(d), build_ja(d)
    write_markdown(en_html_raw, en_md, "en", en_pdf.name, d["lean_theorems"])
    write_markdown(ja_html_raw, ja_md, "ja", ja_pdf.name, d["lean_theorems"])

    en_html, ja_html = en_html_raw, ja_html_raw
    for k, v in reps.items():
        en_html = en_html.replace(k, v)
        ja_html = ja_html.replace(k, v)

    render_pdf(en_html, en_pdf)
    render_pdf(ja_html, ja_pdf)
    p_en, h_en, b_en = audit_pdf(en_pdf)
    p_ja, h_ja, b_ja = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {p_en}p | AUDIT={h_en} | BACKTICKS={b_en} | MD={len(en_md.read_text(encoding='utf-8').splitlines())}L")
    print(f"[JA] {ja_pdf.name}: {p_ja}p | AUDIT={h_ja} | BACKTICKS={b_ja} | MD={len(ja_md.read_text(encoding='utf-8').splitlines())}L")
    assert h_en == 0 and h_ja == 0, f"Forbidden term detected! EN={h_en} JA={h_ja}"
    assert b_en == 0 and b_ja == 0, f"Literal backtick detected in PDF! EN={b_en} JA={b_ja}"


if __name__ == "__main__":
    main()
