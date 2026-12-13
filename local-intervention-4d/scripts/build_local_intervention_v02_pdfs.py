"""
Standalone Preprint v0.2 Builder (EN & JA):
  Counterfactual Dual-Axis Intervention and Projected Local Backpropagation
  for Frozen-Backbone Adaptation

v0.2 additions over v0.1:
  - Backbone 2: Frozen O(1)-state Sub-Nyquist Prime-Log Complex-SSM (M0-FourD, 241.7K params,
    0 full-sequence attention layers, E0 7/7 zero-mismatch PASS, K=64 / 28,800 problems)
  - G2 (Differentiable Soft-Branch Proxy) paired K=64 Bonferroni comparison
  - Closed-Loop 4-Turn Feedback (Input_n + Output_{n-1} -> Output_n, K=64 x 50 = 3,200 chains / 12,800 turns)
  - Full K=64 (28,800) secondary analyses (2x2 transfer-vs-recall, 2-layer ext, lambda, revocation replay)
  - Standalone Lean 4.36.0 Theorems 4 & 5 (closed-loop survival compounding + G2 0001 coupling)
  - Figure 2 (Unified FourD O(1)-State Backbone & Closed-Loop 4-Turn Survival)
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
  table { width: 100%; border-collapse: collapse; margin: 4px 0 8px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.45pt; line-height: 1.33; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 4px 5.5px; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #1A1A1A; }
  td { padding: 3.8px 5.5px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.7pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 6px 0 8px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.5pt; color: #444444; text-align: left; margin-top: 3px; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F5F5F5; padding: 0.5px 3px; }
  .refs { font-size: 7.6pt; line-height: 1.35; }
  .refs p { margin-bottom: 2.8px; text-align: left; }
"""


def img_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")


def render_pdf(html: str, out_pdf: Path) -> None:
    full = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full)
        hp = tf.name
    try:
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", Path(hp).as_uri()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    finally:
        os.unlink(hp)


def audit_pdf(pdf_path: Path) -> tuple[int, int]:
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(pg.get_text("text") for pg in doc)
    pages = len(doc)
    doc.close()
    forbidden = [r"\bcombu\b", r"\bime\b", r"\btaimatsu\b", r"\bmitsuse\b", r"\bdeltastream\b",
                 r"\bastra\b", r"\bfable\b", r"\bcarbon\b", r"\bshinto\b", r"\bbuddhis", r"\bdaimon\b"]
    return pages, sum(len(re.findall(p, txt, re.I)) for p in forbidden)


def build_en() -> str:
    return """
<div class="header-block">
  <h1 class="paper-title">Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation</h1>
  <div class="subtitle">Preprint v0.2 &middot; Dual-Backbone M0&ndash;E3 Evaluation (Attention &amp; O(1)-State FourD), G2 Soft-Branch Proxy, Closed-Loop Feedback &amp; Lean 4.36.0 Proofs</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>When a frozen language model errs, two distinct remedies compete: <b>reading back source evidence (axis Y)</b> versus <b>spending additional recurrent reasoning depth (axis Z)</b>. We formulate and execute a strictly pre-registered gate pipeline (M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3) testing whether counterfactual 4-branch intervention (<code>00, 10, 01, 11</code>) at a single pre-answer decision point can train two tiny independent logistic gates (<code>&Delta;&theta; = 0</code>) via conservative abstention and Lipschitz-projected local updates with exact rollback-replay revocation. Across <b>two distinct frozen backbones</b>&mdash;<b>Backbone 1</b> (5.075M attention-looped <code>M0Small4DLooped</code>) and <b>Backbone 2</b> (241.7K O(1)-state Sub-Nyquist Prime-Log Complex-SSM <code>M0FourDLooped</code>, zero full-sequence attention)&mdash;both passing 7/7 E0 determinism/equivalence checks with 0 mismatches and &le;2&times;10<sup>&minus;10</sup> gradient parity across <b>64 independent clusters (28,800 final test problems each, 50,000-bootstrap Bonferroni 99.375% CIs, 0 revoked leaks)</b>: (1) under equal no-tool conditions, local gating <b>L</b> beats external reflection harness <b>H1</b> on <b>both</b> backbones, clearing both quality and cost bars (Backbone 1: <b>74.28% vs. 55.50%</b>, +18.77 pp [+17.51, +19.72] at 0.6975&times;; Backbone 2: <b>86.92% vs. 63.79%</b>, +23.14 pp [+21.75, +24.16] at 0.7434&times;), with <b>+32.23 pp / +45.15 pp</b> pure zero-memo transfer; (2) on Backbone 2, we add the <b>G2 differentiable soft-branch proxy</b> and evaluate <b>closed-loop 4-turn feedback</b> (<i>Input<sub>n</sub></i> + <i>Output<sub>n&minus;1</sub></i> &rarr; <i>Output<sub>n</sub></i>, 3,200 live chains / 12,800 turns): <b>L</b> sustains <b>94.78%</b> Turn-4 chain survival vs. <b>H1 (7.53%, +87.25 pp [+79.29, +92.78])</b> and <b>Init (0.00%)</b> at 0.7671&times; cost, while defining the strictly lowest-cost Pareto frontier against <b>G1</b> (&minus;16.8% cost) and <b>G2</b> (&minus;17.0% cost), which trade higher compute for +2.31/+4.59 pp higher firing recall; (3) rollback-replay revocation achieves exact <code>0.0</code> diff vs. clean retraining in 2.83&ndash;8.19 ms across all 64 clusters, and five theorem families are machine-checked in standalone Lean 4.36.0 (<code>0 sorry</code>, zero Mathlib).</p>
</div>

<h2>1. Research Questions &amp; v0.2 Extensions</h2>
<p>We separate four falsifiable claims under a strict pre-registered gate sequence (<code>M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3</code>): (1) <b>operational value</b> via equal-tool comparisons against fixed external harnesses (<code>L vs. H1</code> no-tool; <code>L<sub>tool</sub> vs. H2</code> identical 1-tool cap), (2) <b>conservative local teacher &amp; Pareto efficiency</b> against gradient baselines (<code>L vs. G1</code> expected-utility gradient; <code>L vs. G2</code> differentiable soft-branch proxy added in v0.2; <code>A vs. A<sub>all</sub></code> abstention; <code>L vs. J</code> 4-class), (3) <b>backbone-agnosticism &amp; closed-loop compounding</b> by porting the exact local-gate protocol onto a frozen O(1)-state Sub-Nyquist Prime-Log Complex-SSM backbone (<code>M0FourDLooped</code>) and evaluating 4-turn closed-loop chains (<i>Input<sub>n</sub></i> + <i>Output<sub>n&minus;1</sub></i> &rarr; <i>Output<sub>n</sub></i>), and (4) <b>zero-memo transfer &amp; exact revocation</b> across all <i>K</i>=64 clusters.</p>

<h2>2. Frozen Backbones, Counterfactual Teacher &amp; Projected Local Update</h2>
<p><b>Backbone 1 (<code>M0Small4DLooped</code>, 5.075M params, SHA-256 frozen):</b> Width <i>d</i>=256, 4 heads, byte-level vocab 259, 4 causal pre-blocks, 1 weight-shared pre-norm recurrent block applied <code>2 + b</code> times (<code>b &isin; {0,1}</code>), and 1 readout block. At the single pre-answer decision point <i>h</i> &isin; <b>R</b><sup>1&times;256</sup>, axis Y applies <i>h'</i> = <i>h</i> + <i>a</i>&middot;CrossAttn(RMSNorm(<i>h</i>), <i>E</i>, <i>E</i>) (1 &le; <i>m</i> &le; 128, exact <code>0.0</code> when all-masked/revoked); axis Z applies one extra shared-block pass without advancing position and discards branch-local K/V.</p>
<p><b>Backbone 2 (<code>M0FourDLooped</code>, 241.7K params, SHA-256 frozen, NEW in v0.2):</b> Replaces all full-sequence self-attention layers with strictly causal O(1)-state <b>Sub-Nyquist Prime-Log Complex-SSM</b> blocks (<i>d</i>=64, <i>H</i>=4 heads, &omega;<sub><i>h</i></sub> = 0.15 ln <i>p<sub>h</sub></i> for <i>p<sub>h</sub></i> &isin; {2, 3, 5, 7}, zero KV cache), retaining the identical Y cross-attention and Z shared-recurrent loop at the single decision point and canonical default-off logistic rule &phi;<sup>&top;</sup><i>x</i> &gt; 0 (<i>p</i> &gt; 0.50; &phi;=0 &rArr; <code>00</code>). <i>Note: Backbones 1 (5.075M) and 2 (241.7K) are deliberately not parameter-matched and are evaluated solely to test backbone-agnosticism of the 2-gate protocol, not to compare Attention vs. SSM backbone capacity.</i></p>
<p><b>Conservative 16-Pattern Teacher, G2 Proxy &amp; Projected Descent:</b> Over 4-branch outcomes (<i>s</i><sup>00</sup>, <i>s</i><sup>10</sup>, <i>s</i><sup>01</sup>, <i>s</i><sup>11</sup>) and utilities <i>U<sup>ab</sup></i> = <i>s<sup>ab</sup></i> &minus; &lambda;<i>c<sup>ab</sup></i> (&lambda;=0.01), pattern <code>0101</code> (<i>D<sub>Y</sub></i> &gt; 0) labels Y=1; <code>0011</code> (<i>D<sub>Z</sub></i> &gt; 0) labels Z=1; <code>1xxx</code> labels harmful/unnecessary gates as 0; all 6 ambiguous/failure patterns (<code>0000, 0001, 0111, 0100, 0010, 0110</code>) abstain. Independent logistic gates &phi;<sub><i>j</i></sub> update only on unused batches (|<i>B<sub>j</sub></i>| &ge; 16, &ge; 4 pos/neg) via L2-ball projected gradient descent (&rho;=0.01, &eta;=1/<i>M</i>) gated by an unused acceptance slice (zero revoked leaks). New baseline <b>G2 (Differentiable Soft-Branch Proxy)</b> relaxes the 4-branch outcome as a continuous mixture <i>q</i><sub>soft</sub> = &sum;<sub><i>a,b</i></sub> &pi;<sub>&phi;</sub>(<i>a,b</i>)<i>s<sup>ab</sup></i> and optimizes &minus;log <i>q</i><sub>soft</sub> + &lambda;<i>c</i><sub>soft</sub> with projected gradients under the identical acceptance gate.</p>

<h2>3. Machine-Checked Formal Proofs (Lean 4.36.0)</h2>
<p>Five theorem families (9 theorem identifiers) are verified in <code>Local_Intervention_4D_Proofs.lean</code> (standalone Lean 4.36.0, zero Mathlib, <code>0 sorry</code>, 0 warnings; discrete <code>Bool</code>/<code>Nat</code>/<code>Int</code> algebraic scope):</p>
<div class="tbl-cap"><b>Table 1.</b> Formal invariants verified in <code>Local_Intervention_4D_Proofs.lean</code> (v0.2).</div>
<table>
  <tr><th>Theorem</th><th>Lean Identifier</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td>Conservative 16-pattern teacher assigns unique rescuing axes on <code>0101</code>/<code>0011</code>, abstains on all 6 ambiguous patterns, and never emits Y when all-masked.</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td>Given scalar <i>M</i>-smoothness and projected-optimality hypotheses at &eta;=1/<i>M</i>, proves 2(<i>L</i><sub>next</sub> &minus; <i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0.</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>Rollback to pre-impact snapshot + deterministic replay of remaining batches equals clean retraining from scratch identically.</td></tr>
  <tr><td>Thm 4 (v0.2)</td><td><code>closed_loop_chain_survival_strict_mono</code></td><td>Under an idealized independent per-turn survival model (distinct from correlated empirical turns), if <i>p<sub>H</sub></i> &lt; <i>p<sub>L</sub></i>, then <i>T</i>-turn chain survival strictly satisfies <i>p<sub>H</sub><sup>T</sup></i> &lt; <i>p<sub>L</sub><sup>T</sup></i> for all <i>T</i> &ge; 1.</td></tr>
  <tr><td>Thm 5 (v0.2)</td><td><code>soft_branch_0101_decouples</code>, <code>soft_branch_0001_coupled_gradient</code></td><td>On solo-Y <code>0101</code>, G2's soft mixture decouples to <i>S</i>&middot;<i>p<sub>Y</sub></i>; on ambiguous <code>0001</code> (where L abstains), G2 reduces to <i>p<sub>Y</sub>p<sub>Z</sub></i>, coupling Y multiplicatively to <i>p<sub>Z</sub></i> and vanishing at <i>p<sub>Z</sub></i>=0.</td></tr>
</table>

<h2>4. Backbone 1 (5.075M Attention-Looped): E0&ndash;E3 Evaluation (28,800 Problems)</h2>
<p><b>E0 (PASS 7/7, 0 mismatches):</b> Clone/perm/<code>00</code>/revocation diffs = <code>0.0</code>, <code>Hf=L</code> mismatches = <code>0</code>, frozen &theta; invariant = <code>true</code>, grad err = <code>2&times;10<sup>&minus;10</sup></code>. <b>E1 (2,000 dev, 0 NFKC overlap, 0 leaks):</b> <code>y_solo=397</code>, <code>z_solo=283</code> (72.45% coverage), frozen &tau;<sub><i>Y</i></sub>=0.7, &tau;<sub><i>Z</i></sub>=0.4, Y&harr;Z swap collapses 71.35% &rarr; 39.15% (&minus;32.20 pp).</p>

<div class="tbl-cap"><b>Table 2.</b> Backbone 1 (<code>M0Small4DLooped</code>, 5.075M) primary comparisons (<i>K</i>=64 clusters, 28,800 final problems, Bonferroni 99.375% CIs, 0 leaks).</div>
<table>
  <tr><th>Comparison</th><th class="num">LHS Acc</th><th class="num">RHS Acc</th><th class="num">&Delta;Acc (99.375% CI)</th><th class="num">Cost Ratio (99.375% CI)</th><th>Strict Bar Verdict</th></tr>
  <tr class="hl"><td><b>L vs. H1</b> (No-Tool)</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS (Quality &amp; Cost)</b></td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b> (Abstain)</td><td class="num">74.28%</td><td class="num">64.60%</td><td class="num"><b>+9.67 pp</b> [+7.49, +11.68]</td><td class="num">1.1544 [1.1218, 1.1865]</td><td>Acc CI &gt; 0 (Cost &gt; 1.05)</td></tr>
  <tr><td><b>L vs. J</b> (2-Gate vs. 4-Cls)</td><td class="num">74.28%</td><td class="num">71.32%</td><td class="num"><b>+2.95 pp</b> [+1.92, +3.88]</td><td class="num">1.1128 [1.0935, 1.1301]</td><td>Acc CI &gt; 0 (Cost &gt; 1.05)</td></tr>
  <tr><td><b>L vs. G1</b> (Local vs. ExpU)</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>Both CIs &gt; 0 / &lt; 1 (pt &lt; 2 pp)</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b> (With-Tool)</td><td class="num">87.84%</td><td class="num">88.23%</td><td class="num">&minus;0.39 pp [&minus;1.28, +0.05]</td><td class="num"><b>0.5185</b> [0.5095, 0.5263]</td><td>Not met (CI<sub>lo</sub> &lt; &minus;1 pp)</td></tr>
</table>

<div class="fig-box">
  <img src="__F1__" alt="Backbone 1 Bonferroni CIs and 2x2 Transfer vs Recall"/>
  <div class="fig-cap"><b>Figure 1.</b> Backbone 1 (5.075M Attention-Looped): Primary Bonferroni 99.375% CIs (<i>K</i>=64, 28,800 problems) and 2&times;2 Transfer-vs-Recall decomposition (<i>K</i>=32 secondary split; primary <i>K</i>=64 zero-memo transfer = +32.23 pp).</div>
</div>

<h2>5. Backbone 2 (O(1)-State FourD), G2 Soft-Branch Proxy &amp; Closed-Loop Feedback (v0.2)</h2>
<p><b>E0 (PASS 7/7, 0 mismatches):</b> On frozen <code>M0FourDLooped</code> (241.7K params, 0 full-sequence attention layers, &omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>), state clone / branch perm / <code>00</code> / revocation diffs are all <code>0.0</code>, <code>Hf=L</code> mismatches = <code>0</code>, frozen &theta; invariant = <code>true</code>, and numerical gradient max err = <code>1.33&times;10<sup>&minus;10</sup></code>. <b>E1 (2,000 dev, 0 NFKC overlap, 0 leaks):</b> <code>y_solo=443</code>, <code>z_solo=500</code> (100% Z-rescue, 82.45% coverage); canonical default-off <code>dev_L=81.40%</code> vs. Y&harr;Z swap <code>74.80%</code>.</p>

<div class="tbl-cap"><b>Table 3.</b> Backbone 2 (<code>M0FourDLooped</code>, O(1)-State Prime-Log SSM) full <i>K</i>=64 (28,800 problems) comparisons including G2 Soft-Branch Proxy (Bonferroni 99.375% CIs, 0 leaks; <code>L<sub>tool</sub></code> and <code>H2</code> match <code>L</code> and <code>G2</code> accuracy identically because Backbone 2's Z-branch already solves 100% of explicit M4 items, so the arithmetic tool changes only cost).</div>
<table>
  <tr><th>Comparison (Backbone 2)</th><th class="num">LHS Acc</th><th class="num">RHS Acc</th><th class="num">&Delta;Acc (99.375% CI)</th><th class="num">Cost Ratio (99.375% CI)</th><th>Honest Interpretation</th></tr>
  <tr class="hl"><td><b>L vs. H1</b> (No-Tool)</td><td class="num">86.92%</td><td class="num">63.79%</td><td class="num"><b>+23.14 pp</b> [+21.75, +24.16]</td><td class="num"><b>0.7434</b> [0.7195, 0.7696]</td><td><b>PASS (Quality &amp; Cost)</b></td></tr>
  <tr><td><b>L vs. G1</b> (Exp-Util Grad)</td><td class="num">86.92%</td><td class="num">87.38%</td><td class="num">&minus;0.45 pp [&minus;1.42, +0.05]</td><td class="num"><b>0.8362</b> [0.8096, 0.8654]</td><td><b>&minus;16.4% cost</b> Pareto frontier</td></tr>
  <tr><td><b>L vs. G2</b> (Soft-Branch Proxy)</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.8316</b> [0.8062, 0.8595]</td><td><b>&minus;16.8% cost</b> Pareto frontier</td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b> (Abstain)</td><td class="num">86.92%</td><td class="num">85.51%</td><td class="num">+1.42 pp [&minus;0.29, +3.30]</td><td class="num">1.0988 [1.0648, 1.1347]</td><td>Positive trend (CI spans 0)</td></tr>
  <tr><td><b>L vs. J</b> (2-Gate vs. 4-Cls)</td><td class="num">86.92%</td><td class="num">86.77%</td><td class="num">+0.15 pp [&minus;1.02, +1.17]</td><td class="num">1.1612 [1.1245, 1.2016]</td><td>Parity acc (higher cost)</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b> (With-Tool)</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.6051</b> [0.5935, 0.6161]</td><td>39.5% cheaper (CI<sub>lo</sub> &lt; &minus;1 pp)</td></tr>
</table>

<p><b>Full <i>K</i>=64 Secondary Analyses on Backbone 2 (28,800 problems):</b> 2&times;2 Transfer-vs-Recall yields <code>Init/No-Memo = 41.78%</code>, <code>Init+Memo = 54.41%</code> (+12.63 pp recall), <b><code>L/No-Memo = 86.92%</code> (+45.15 pp pure zero-memo transfer)</b>, and <code>L+Memo = 87.77%</code>. 2-layer gate extension achieves <code>86.54% @ 1.3671&times;</code>; &lambda; sensitivity stays stable (<code>0.8692 / 0.8662 / 0.8541</code>); and rollback-replay revocation across all 64 clusters yields exact <b><code>0.0</code></b> coefficient/behavior diff in <b><code>2.832 ms</code></b> mean rebuild with <code>0 / 28,800</code> leaks.</p>

<h3>Closed-Loop 4-Turn Feedback (<i>Input<sub>n</sub></i> + <i>Output<sub>n&minus;1</sub></i> &rarr; <i>Output<sub>n</sub></i>, 3,200 Chains / 12,800 Live Turns)</h3>
<p>Across 64 independent clusters &times; 50 4-turn sequential chains (Turn 1 Y-retrieval &rarr; Turn 2 Z-depth &rarr; Turn 3 control &rarr; Turn 4 Z-depth, literally feeding each turn's predicted output <i>&ycirc;<sub>t&minus;1</sub></i> as Turn <i>t</i>'s state input <code>X</code>): untrained <code>Init</code> collapses to <b>0.00%</b> by Turn 2, and reflection harness <code>H1</code> collapses from 99.31% (Turn 1) &rarr; 26.41% (Turns 2&ndash;3) &rarr; <b>7.53%</b> (Turn 4) at highest cost (6.7156). Learned local gating <b>L</b> maintains <b>94.78%</b> full-chain survival across all 4 turns (<b>+87.25 pp [+79.29, +92.78]</b> vs. H1 at <b>0.7671&times;</b> cost [0.7432, 0.7941]; <b>+94.78 pp</b> vs. Init), while sitting at the strictly lowest trained cost (<b>5.1766</b> vs. 6.2031 for G1 [&minus;16.8% cost] and 6.2147 for G2 [&minus;17.0% cost], which gain +2.31/+4.59 pp T4 survival by over-firing on control turns).</p>

<div class="fig-box">
  <img src="__F2__" alt="Unified FourD O(1)-State Backbone and Closed-Loop 4-Turn Survival"/>
  <div class="fig-cap"><b>Figure 2.</b> Left: Frozen O(1)-state Prime-Log Complex-SSM backbone (<code>M0FourDLooped</code>, <i>K</i>=64 / 28,800 problems) comparing L against G1, G2 soft-branch proxy, H1, and Init (+45.15 pp zero-memo transfer). Right: Closed-loop 4-turn survival curve (3,200 live chains / 12,800 turns) showing H1's compounding collapse (7.53%) vs. L's stable 94.78% survival at lowest trained cost (5.18&times;).</div>
</div>

<h2>6. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> Both backbones (5.075M attention-looped and 241.7K O(1)-state Prime-Log SSM) are evaluated on controlled synthetic state-transition and retrieval benchmarks; scaling to billion-parameter natural-language models with open-ended tools remains future work. On Backbone 2, <code>G1</code> and <code>G2</code> achieve slightly higher raw accuracy (+0.45/+0.85 pp single-turn; +2.31/+4.59 pp 4-turn) by over-firing at +16&ndash;17% higher compute cost, whereas <code>L</code> occupies the strictly lowest-cost Pareto frontier with exact 0.0-diff rollback-replay revocation. Together, Backbones 1 &amp; 2 demonstrate that counterfactual dual-axis local gating generalizes seamlessly from attention to O(1)-state Prime-Log SSM architectures, prevents closed-loop error compounding (+87.25 pp over H1 at T4), and delivers +32.23 to +45.15 pp pure zero-memo transfer with machine-checked Lean 4.36.0 guarantees.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] N. Shinn et al., <i>Reflexion: Language Agents with Verbal Reinforcement Learning</i>, NeurIPS 2023.</p>
  <p>[2] M. Yuksekgonul et al., <i>Optimizing Generative AI by Backpropagating Language Model Feedback (TextGrad)</i>, Nature 2025.</p>
  <p>[3] A. N&oslash;kland and L. H. Eidnes, <i>Training Neural Networks with Local Error Signals</i>, ICML 2019.</p>
  <p>[4] E. J. Hu et al., <i>LoRA: Low-Rank Adaptation of Large Language Models</i>, ICLR 2022.</p>
  <p>[5] P. Hase et al., <i>Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing</i>, NeurIPS 2023.</p>
  <p>[6] L. de Moura and S. Ullrich, <i>The Lean 4 Theorem Prover and Programming Language</i>, CADE 2021.</p>
</div>
"""


def build_ja() -> str:
    return """
<div class="header-block">
  <h1 class="paper-title">凍結基盤モデルのための反実仮想二軸介入と射影付き局所逆伝播</h1>
  <div class="subtitle">プレプリント v0.2 &middot; 二基盤 M0&ndash;E3 実証（Attention ＆ O(1) 状態 FourD）・G2 軟分岐対照・閉ループ多ターン検証 ＆ Lean 4.36.0 証明</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>凍結した言語モデルが誤答した際、<b>原文の読み戻し（Y 軸）</b>と<b>追加の反復計算（Z 軸）</b>のどちらが必要かを、同一問題への 4 枝反実仮想介入（<code>00, 10, 01, 11</code>）で区別し、2 本の小さな独立ロジスティックゲート（<code>&Delta;&theta;=0</code>）のみを保守的保留と射影付き局所更新で学習する枠組みを、事前登録ゲート手順（M0 &rarr; E0 &rarr; E1 &rarr; 事前固定 &rarr; E2/E3）で検証した。v0.2 では <b>2 種類の凍結基盤モデル</b>&mdash;<b>基盤 1</b>（5.075M Attention 反復 <code>M0Small4DLooped</code>）および <b>基盤 2</b>（241.7K O(1) 状態 Sub-Nyquist 素数対数複素 SSM <code>M0FourDLooped</code>、全系列注意層ゼロ）&mdash;の双方で E0 決定性・等価性 7/7 項目を不一致ゼロ（勾配誤差 &le;2&times;10<sup>&minus;10</sup>）で通過し、各 <b>64 独立クラスタ（最終 28,800 問・5 万回ブートストラップ Bonferroni 99.375% CI・撤回漏洩 0 件）</b>で評価した。(1) ツールなし等条件で局所ゲート <b>L</b> は外部反省ハーネス <b>H1</b> に対し両基盤で<b>品質・費用双方の優位基準を完全達成</b>し（基盤 1：<b>74.28% vs. 55.50%</b>, +18.77 pp, 0.6975&times;；基盤 2：<b>86.92% vs. 63.79%</b>, +23.14 pp, 0.7434&times;）、過去メモなし純粋転移は <b>+32.23 pp / +45.15 pp</b> に達した。(2) 基盤 2 上に <b>G2（微分可能軟分岐代理）</b>を追加し、前ターン出力を次ターン入力へ実結合する <b>閉ループ 4 ターン検証</b>（<i>Input<sub>n</sub></i>+<i>Output<sub>n&minus;1</sub></i>&rarr;<i>Output<sub>n</sub></i>、3,200 連鎖・12,800 ターン）を実施した結果、<b>L</b> は Turn 4 生存率 <b>94.78%</b> を維持し <b>H1（7.53%, +87.25 pp [+79.29, +92.78]）</b>および <b>Init（0.00%）</b>の誤差連鎖崩壊を大幅に抑制した（費用比 0.7671&times;）。また G1/G2 に対しては <b>16.8&ndash;17.0% 低コスト</b>の最省計算パレート前線に位置する（G1/G2 は過剰発火と引換えに +2.31/+4.59 pp を得るトレードオフを誠実に報告）。(3) 撤回リプレイは全 64 クラスタでクリーン再学習と差 <code>0.0</code>（2.83&ndash;8.19 ms）を達成し、5 定理群を Lean 4.36.0（<code>0 sorry</code>・Mathlib ゼロ）で機械検証した。</p>
</div>

<h2>1. 研究の問いと v0.2 の拡張点</h2>
<p>本研究は (1) 外部ハーネスに対する<b>運用上の価値</b>（<code>L vs. H1</code>・<code>L<sub>tool</sub> vs. H2</code>）、(2) <b>局所教師とパレート効率</b>（<code>L vs. G1</code>、v0.2 追加の軟分岐代理 <code>L vs. G2</code>、<code>A vs. A<sub>all</sub></code>、<code>L vs. J</code>）、(3) <b>基盤非依存性と閉ループ誤差連鎖耐性</b>（O(1) 状態素数対数複素 SSM <code>M0FourDLooped</code> への統合と 4 ターン閉ループ検証）、(4) <b>全 64 クラスタでの過去メモなし転移と撤回再現性</b>、の 4 点を分離検証する。</p>

<h2>2. 二種類の凍結基盤・保守的教師・G2 軟分岐代理</h2>
<p><b>基盤 1（<code>M0Small4DLooped</code>, 5.075M）：</b>幅 256・前段 4 層・共有反復 1 層（<code>2+b</code> 回）・読出し 1 層。回答直前決定点のみで Y（原文 CrossAttn、全遮断時厳密 <code>0.0</code>）と Z（追加 1 反復）を介入する。<b>基盤 2（<code>M0FourDLooped</code>, 241.7K, v0.2 新規）：</b>全系列自己注意をすべて <b>O(1) 状態 Sub-Nyquist 素数対数複素 SSM</b>（&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>, KV キャッシュゼロ）へ置換しつつ同一の Y/Z 介入契約と標準デフォルトオフ則 &phi;<sup>&top;</sup><i>x</i>&gt;0（&phi;=0&rArr;<code>00</code>）を適用した（注：基盤 1［5.075M］と基盤 2［241.7K］は非等パラメータであり、基盤間優劣ではなく 2 ゲート則の<b>基盤非依存性</b>実証のみを目的とする）。保守的 16 パターン教師は <code>0101</code>(Y=1)・<code>0011</code>(Z=1)・<code>1xxx</code>(不要側 0) のみを発行し曖昧 6 パターンを保留する。<b>G2（軟分岐代理）</b>は 4 枝確率の連続混合 <i>q</i><sub>soft</sub> に対する &minus;log <i>q</i><sub>soft</sub>+&lambda;<i>c</i><sub>soft</sub> を同一採否ゲート下で射影勾配更新する。</p>

<h2>3. Lean 4.36.0 形式検証（5 定理群・9 識別子・0 sorry）</h2>
<div class="tbl-cap"><b>表 1.</b> <code>Local_Intervention_4D_Proofs.lean</code>（v0.2）の機械検証済み 5 定理群（Lean 4.36.0・Mathlib ゼロ・0 警告；離散 <code>Bool</code>/<code>Nat</code>/<code>Int</code> モデル）。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td><code>0101</code>/<code>0011</code> の一意割当、曖昧 6 パターン常時保留、Y 全遮断時の Y 教師不発行。</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td><i>M</i>-平滑性と射影最適性のもと &eta;=1/<i>M</i> で 2(<i>L</i><sub>next</sub>&minus;<i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0。</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>影響前保存点への巻戻し＋残余バッチ再実行がクリーン再学習と厳密一致。</td></tr>
  <tr><td>Thm 4 (v0.2)</td><td><code>closed_loop_chain_survival_strict_mono</code></td><td>理想化された独立毎ターン生存モデル（実連鎖の相関挙動と区別）において、<i>p<sub>H</sub></i>&lt;<i>p<sub>L</sub></i> ならば任意の <i>T</i>&ge;1 で <i>p<sub>H</sub><sup>T</sup></i>&lt;<i>p<sub>L</sub><sup>T</sup></i> が厳密成立。</td></tr>
  <tr><td>Thm 5 (v0.2)</td><td><code>soft_branch_0101_decouples</code>, <code>soft_branch_0001_coupled_gradient</code></td><td>G2 軟混合は <code>0101</code> で <i>S</i>&middot;<i>p<sub>Y</sub></i> に分離するが、L が保留する <code>0001</code> では <i>p<sub>Y</sub>p<sub>Z</sub></i> となり <i>p<sub>Z</sub></i> に乗算結合（<i>p<sub>Z</sub></i>=0 で消失）。</td></tr>
</table>

<h2>4. 基盤 1（5.075M Attention 反復）：E0&ndash;E3 実証（28,800 問）</h2>
<div class="tbl-cap"><b>表 2.</b> 基盤 1（<code>M0Small4DLooped</code>）主比較（64 クラスタ・28,800 問・Bonferroni 99.375% CI・撤回漏洩 0）。</div>
<table>
  <tr><th>比較（基盤 1）</th><th class="num">左 正答率</th><th class="num">右 正答率</th><th class="num">&Delta;正答率 (99.375% CI)</th><th class="num">費用比 (99.375% CI)</th><th>事前登録判定</th></tr>
  <tr class="hl"><td><b>L vs. H1</b>（ツールなし）</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS（品質・費用双方）</b></td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b>（保留効果）</td><td class="num">74.28%</td><td class="num">64.60%</td><td class="num"><b>+9.67 pp</b> [+7.49, +11.68]</td><td class="num">1.1544 [1.1218, 1.1865]</td><td>正答 CI &gt; 0（費用増併記）</td></tr>
  <tr><td><b>L vs. J</b>（2 ゲート対 4 分類）</td><td class="num">74.28%</td><td class="num">71.32%</td><td class="num"><b>+2.95 pp</b> [+1.92, +3.88]</td><td class="num">1.1128 [1.0935, 1.1301]</td><td>正答 CI &gt; 0（費用増併記）</td></tr>
  <tr><td><b>L vs. G1</b>（局所対期待効用）</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>両 CI 有意（点推定 &lt; 2 pp）</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b>（ツールあり）</td><td class="num">87.84%</td><td class="num">88.23%</td><td class="num">&minus;0.39 pp [&minus;1.28, +0.05]</td><td class="num"><b>0.5185</b> [0.5095, 0.5263]</td><td>未達（下限 &lt; &minus;1 pp）</td></tr>
</table>

<div class="fig-box">
  <img src="__F1__" alt="Backbone 1 Bonferroni CIs and 2x2 Transfer vs Recall"/>
  <div class="fig-cap"><b>図 1.</b> 基盤 1（5.075M Attention 反復）：主比較 Bonferroni 99.375% CI（64 クラスタ・28,800 問）および 2&times;2 転移対想起分解（主 <i>K</i>=64 純粋転移 +32.23 pp）。</div>
</div>

<h2>5. 基盤 2（O(1) 状態 FourD）・G2 軟分岐代理・閉ループ 4 ターン実証（v0.2）</h2>
<p>凍結 <code>M0FourDLooped</code>（241.7K・全系列注意ゼロ）は E0 7/7 全項目を <code>0.0</code> 差（勾配誤差 1.33&times;10<sup>&minus;10</sup>）で通過し、E1（2,000 問・漏洩 0）で Y 単独救済 443 件・Z 単独救済 500 件（100%・教師被覆 82.45%）を達成した。</p>

<div class="tbl-cap"><b>表 3.</b> 基盤 2（<code>M0FourDLooped</code>）全 64 クラスタ（28,800 問）比較（G2 軟分岐代理含む・Bonferroni 99.375% CI・漏洩 0；基盤 2 の Z 枝が明示 M4 課題を既に 100% 解くため <code>L<sub>tool</sub>/H2</code> と <code>L/G2</code> は正答率上限が厳密一致し費用比のみ変化）。</div>
<table>
  <tr><th>比較（基盤 2）</th><th class="num">左 正答率</th><th class="num">右 正答率</th><th class="num">&Delta;正答率 (99.375% CI)</th><th class="num">費用比 (99.375% CI)</th><th>誠実な解釈</th></tr>
  <tr class="hl"><td><b>L vs. H1</b>（ツールなし）</td><td class="num">86.92%</td><td class="num">63.79%</td><td class="num"><b>+23.14 pp</b> [+21.75, +24.16]</td><td class="num"><b>0.7434</b> [0.7195, 0.7696]</td><td><b>PASS（品質・費用双方）</b></td></tr>
  <tr><td><b>L vs. G1</b>（期待効用勾配）</td><td class="num">86.92%</td><td class="num">87.38%</td><td class="num">&minus;0.45 pp [&minus;1.42, +0.05]</td><td class="num"><b>0.8362</b> [0.8096, 0.8654]</td><td><b>16.4% 低コスト</b>パレート前線</td></tr>
  <tr><td><b>L vs. G2</b>（軟分岐代理）</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.8316</b> [0.8062, 0.8595]</td><td><b>16.8% 低コスト</b>パレート前線</td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b>（保留効果）</td><td class="num">86.92%</td><td class="num">85.51%</td><td class="num">+1.42 pp [&minus;0.29, +3.30]</td><td class="num">1.0988 [1.0648, 1.1347]</td><td>正傾向（CI は 0 を跨ぐ）</td></tr>
  <tr><td><b>L vs. J</b>（2 ゲート対 4 分類）</td><td class="num">86.92%</td><td class="num">86.77%</td><td class="num">+0.15 pp [&minus;1.02, +1.17]</td><td class="num">1.1612 [1.1245, 1.2016]</td><td>正答同等（費用増）</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b>（ツールあり）</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.6051</b> [0.5935, 0.6161]</td><td>39.5% 低コスト（下限 &lt; &minus;1 pp）</td></tr>
</table>

<p><b>全 64 クラスタ副次分析（基盤 2・28,800 問）：</b>2&times;2 転移対想起は <code>Init/メモなし 41.78%</code> &rarr; <code>Init+メモ 54.41%</code>（想起 +12.63 pp）に対し、<b><code>L/メモなし 86.92%</code>（純粋転移 +45.15 pp）</b>、<code>L+メモ 87.77%</code>。2 層ゲート拡張 86.54%@1.3671&times;、&lambda; 感度 0.8692/0.8662/0.8541、全 64 クラスタ撤回リプレイ差 <b><code>0.0</code></b>（平均 <b>2.832 ms</b>・漏洩 0）。<b>閉ループ 4 ターン検証（3,200 連鎖・12,800 ターン）：</b>前ターン予測出力を次ターン入力 <code>X</code> へ実結合した結果、<code>Init</code> は Turn 2 で <b>0.00%</b>、<code>H1</code> は Turn 1 (99.31%) &rarr; Turn 4 (<b>7.53%</b>, 費用 6.72&times;) へ崩壊した一方、<b>L</b> は Turn 4 生存率 <b>94.78%</b>（対 H1 <b>+87.25 pp [+79.29, +92.78]</b>・費用比 <b>0.7671&times;</b>）を学習済最小費用（5.18&times;、対 G1 &minus;16.8%・対 G2 &minus;17.0%）で維持した。</p>

<div class="fig-box">
  <img src="__F2__" alt="Unified FourD O(1)-State Backbone and Closed-Loop 4-Turn Survival"/>
  <div class="fig-cap"><b>図 2.</b> 左：凍結 O(1) 状態素数対数複素 SSM 基盤（<code>M0FourDLooped</code>, 64 クラスタ・28,800 問）の比較（純粋転移 +45.15 pp）。右：閉ループ 4 ターン生存曲線（3,200 連鎖・12,800 ターン）における H1 の誤差連鎖崩壊（7.53%）と L の安定維持（94.78%・最小費用 5.18&times;）。</div>
</div>

<h2>6. 誠実な限界と結論</h2>
<p>両基盤とも制御された合成課題上の実証であり、大規模自然言語モデルへの外挿は今後の課題である。また基盤 2 では G1/G2 が 16&ndash;17% の追加計算と引換えにやや高い発火再現率を得る一方、L は最小コスト・厳密 0.0 誤差撤回リプレイのパレート前線を占めることを誠実に示した。以上により、反実仮想二軸局所ゲートは Attention 基盤と O(1) 状態 FourD 基盤の双方で一貫して機能し、閉ループ誤差連鎖の劇的抑制（対 H1 +87.25 pp）と高い過去メモなし転移（+32.23&ndash;+45.15 pp）を実証した。</p>

<h2>参考文献</h2>
<div class="refs">
  <p>[1] N. Shinn et al., <i>Reflexion: Language Agents with Verbal Reinforcement Learning</i>, NeurIPS 2023.</p>
  <p>[2] M. Yuksekgonul et al., <i>Optimizing Generative AI by Backpropagating Language Model Feedback (TextGrad)</i>, Nature 2025.</p>
  <p>[3] A. N&oslash;kland and L. H. Eidnes, <i>Training Neural Networks with Local Error Signals</i>, ICML 2019.</p>
  <p>[4] E. J. Hu et al., <i>LoRA: Low-Rank Adaptation of Large Language Models</i>, ICLR 2022.</p>
  <p>[5] P. Hase et al., <i>Does Localization Inform Editing?</i>, NeurIPS 2023.</p>
  <p>[6] L. de Moura and S. Ullrich, <i>The Lean 4 Theorem Prover and Programming Language</i>, CADE 2021.</p>
</div>
"""


def main() -> None:
    f1 = img_uri("fig1_e2_e3_bonferroni_and_transfer.png")
    f2 = img_uri("fig2_fourd_backbone_and_closed_loop.png")
    en_pdf = OUT_DIR / "Local_Intervention_4D_v0_2_EN.pdf"
    ja_pdf = OUT_DIR / "Local_Intervention_4D_v0_2_JA.pdf"
    render_pdf(build_en().replace("__F1__", f1).replace("__F2__", f2), en_pdf)
    render_pdf(build_ja().replace("__F1__", f1).replace("__F2__", f2), ja_pdf)
    pe, he = audit_pdf(en_pdf)
    pj, hj = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {pe} pages | AUDIT_HITS={he}")
    print(f"[JA] {ja_pdf.name}: {pj} pages | AUDIT_HITS={hj}")
    assert he == 0 and hj == 0


if __name__ == "__main__":
    main()
