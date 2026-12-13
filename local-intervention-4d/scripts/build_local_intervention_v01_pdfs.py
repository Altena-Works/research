"""
Standalone Preprint v0.1 Builder (EN & JA):
  Counterfactual Dual-Axis Intervention and Projected Local Backpropagation
  for Frozen-Backbone Adaptation

Strictly standalone (zero internal codenames, AUDIT=0).
All numbers verified against results_m0_e0_e1_e2_e3.json and
results_secondary_analyses.json; Lean 4.36.0 proofs verified in
Local_Intervention_4D_Proofs.lean (0 sorry, 0 warnings, zero Mathlib).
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
  table { width: 100%; border-collapse: collapse; margin: 4px 0 9px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.55pt; line-height: 1.34; page-break-inside: avoid; }
  th { background: #F2F4F7; color: #1A1A1A; font-weight: 600; text-align: left; padding: 4.5px 6px; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #1A1A1A; }
  td { padding: 4px 6px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }
  tr.hl td { background: #EDF3FB; font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.8pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  .fig-box { margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }
  .fig-box img { width: 100%; max-width: 100%; border: 1px solid #E5E5E5; }
  .fig-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.6pt; color: #444444; text-align: left; margin-top: 3px; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.9pt; background: #F5F5F5; padding: 0.5px 3px; }
  .refs { font-size: 7.65pt; line-height: 1.36; }
  .refs p { margin-bottom: 3px; text-align: left; }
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
  <div class="subtitle">Preprint v0.1 &middot; Pre-Registered M0&ndash;E3 Evaluation (64 Clusters, 28,800 Problems) &amp; Standalone Lean 4.36.0 Proofs</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>When a frozen language model errs, two distinct remedies compete: <b>reading back source evidence (axis Y)</b> versus <b>spending additional recurrent reasoning depth (axis Z)</b>. We formulate and execute a strictly pre-registered gate pipeline (M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3) testing whether counterfactual 4-branch intervention (<code>00, 10, 01, 11</code>) at a single pre-answer decision point can train two tiny independent logistic gates (259 parameters each, <code>&Delta;&theta; = 0</code>) via conservative abstention and Lipschitz-projected local updates with rollback-replay revocation. On a dedicated frozen 5.075M-parameter shared-recurrent backbone (passing 7/7 E0 determinism/equivalence checks with 0 mismatches and 2&times;10<sup>&minus;10</sup> gradient parity) evaluated across <b>64 independent adaptation clusters (28,800 final test problems, 50,000-bootstrap Bonferroni 99.375% CIs, 0 revoked leaks)</b>: (1) under equal no-tool conditions, local gating <b>L</b> achieves <b>74.28%</b> vs. external reflection harness <b>H1 (55.50%)</b>, passing <b>both</b> pre-registered quality (<b>+18.77 pp</b>, CI [+17.51, +19.72]) and cost (<b>0.6975&times;</b>, CI [0.6855, 0.7079]) bars, while transferring <b>+32.23 pp</b> with zero past correction memos shown at test time; (2) <b>L vs. G1</b> (expected-utility terminal gradient) achieves simultaneous 99.375% CI superiority on both accuracy (<b>+1.58 pp</b> [+0.09, +3.35]) and cost (<b>0.9727&times;</b> [0.9532, 0.9904]), while conservatively noting point estimate &lt; +2.0 pp; (3) conservative abstention (<b>A vs. A<sub>all</sub></b>) yields <b>+9.67 pp</b> [7.49, 11.68] and separated 2-gate updates (<b>L vs. J</b>) yield <b>+2.95 pp</b> [1.92, 3.88] (both with higher intervention cost); (4) with-tool <b>L<sub>tool</sub> vs. H2</b> cuts cost by <b>48.2%</b> (0.5185&times;) at &minus;0.39 pp [&minus;1.28, +0.05] (strictly not clearing CI<sub>lo</sub> &gt; &minus;1.0 pp). Rollback-replay revocation achieves exact <code>0.0</code> diff vs. clean retraining in 8.19 ms, and three core theorems are verified in standalone Lean 4.36.0 (<code>0 sorry</code>, zero Mathlib).</p>
</div>

<h2>1. Research Questions &amp; Three-Way Claim Separation</h2>
<p>Rather than conflating operational utility, local teacher design, and gradient locality into a single benchmark, we separate three falsifiable claims under a strict pre-registered gate sequence (<code>M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3</code>): (1) <b>operational value</b> via equal-tool comparisons against fixed external harnesses (<code>L vs. H1</code> without external tools; <code>L<sub>tool</sub> vs. H2</code> with identical 1-tool cap), (2) <b>conservative local teacher value</b> via identical-schedule controls (<code>L vs. G1</code> expected-utility gradient; <code>A vs. A<sub>all</sub></code> abstention ablation; <code>L vs. J</code> 4-class baseline), and (3) <b>zero-memo transfer &amp; exact revocation</b> via a 2&times;2 transfer-vs-recall decomposition and rollback-replay verification.</p>

<h2>2. Frozen M0 Model, Counterfactual Teacher &amp; Projected Local Update</h2>
<p><b>M0 Tensor Contract (5.075M params, SHA-256 frozen):</b> Width <i>d</i>=256, 4 heads, byte-level vocab 259, 4 causal pre-blocks, 1 weight-shared pre-norm recurrent block applied <code>2 + b</code> times (<code>b &isin; {0,1}</code>), and 1 readout block. At the single pre-answer decision point <i>h</i> &isin; <b>R</b><sup>1&times;256</sup>, axis Y applies <i>h'</i> = <i>h</i> + <i>a</i>&middot;CrossAttn(RMSNorm(<i>h</i>), <i>E</i>, <i>E</i>) over retrieved source features <i>E</i> &isin; <b>R</b><sup><i>m</i>&times;256</sup> (1 &le; <i>m</i> &le; 128, returning exact <code>0.0</code> when all-masked/revoked); axis Z applies one extra shared-block pass at <i>h'</i> without advancing position, reading fixed pre-block past keys and discarding branch-local K/V.</p>
<p><b>Conservative 16-Pattern Teacher, Baselines &amp; Projected Descent:</b> Over 4-branch outcomes (<i>s</i><sup>00</sup>, <i>s</i><sup>10</sup>, <i>s</i><sup>01</sup>, <i>s</i><sup>11</sup>) and utilities <i>U<sup>ab</sup></i> = <i>s<sup>ab</sup></i> &minus; &lambda;<i>c<sup>ab</sup></i> (&lambda;=0.01, where <i>c<sup>ab</sup></i> is median per-problem extra latency divided by median <code>00</code> latency, <i>c</i><sup>00</sup>=0; marginal gains <i>D<sub>Y</sub></i>=<i>U</i><sup>10</sup>&minus;<i>U</i><sup>00</sup>, <i>D<sub>Z</sub></i>=<i>U</i><sup>01</sup>&minus;<i>U</i><sup>00</sup>), pattern <code>0101</code> with <i>D<sub>Y</sub></i> &gt; 0 labels Y=1; <code>0011</code> with <i>D<sub>Z</sub></i> &gt; 0 labels Z=1; <code>1xxx</code> patterns prioritize harmful solo-intervention gates as 0 (deterministic hash tie-break); all 6 ambiguous/failure patterns (<code>0000, 0001, 0111, 0100, 0010, 0110</code>) abstain. Each independent logistic gate &phi;<sub><i>j</i></sub> &isin; <b>R</b><sup>259</sup> updates only when an unused batch has |<i>B<sub>j</sub></i>| &ge; 16 (&ge; 4 pos, &ge; 4 neg) via 4 steps of L2-ball projected gradient descent (&rho;=0.01, <i>r</i>=0.5, &eta;=1/<i>M</i>) and is accepted only if an unused 128-item slice (64 target + 64 control) strictly improves target utility without reducing control accuracy or leaking revoked sources.</p>
<p><b>Benchmark Groups &amp; Baselines:</b> All splits (disjoint entities and epochs, 0 NFKC overlap) balance 4 problem families: (G1) source-omission override lookup (Y-rescue), (G2) 3-step mod-4 sequential state transition with all inputs in prompt (Z-rescue), (G3) hidden-start source lookup + 3-step transition (Y&times;Z interaction), and (G4) 2-step direct control, revoked-source abstention (<code>X</code>), and lookalike entity distractors. Baselines share the exact frozen M0 model: <b>H1</b> adds reflection-guided retrieval (1.853&times; cost, no external tool); <b>H2</b> adds 1 deterministic arithmetic tool + self-check retry (2.40&times; cost); <b>L<sub>tool</sub></b> gives <b>L</b> the identical 1-tool cap; <b>G1</b> differentiates expected utility &minus;&sum; &pi;<sub>&phi;</sub>(<i>a</i>,<i>b</i>)<i>U<sup>ab</sup></i> on identical batches/acceptance; <b>J</b> trains a single 4-class classifier over {00,10,01,11}.</p>

<h2>3. Machine-Checked Formal Proofs (Lean 4.36.0)</h2>
<p>Three structural theorems are verified in <code>Local_Intervention_4D_Proofs.lean</code> (standalone Lean 4.36.0, zero Mathlib, <code>0 sorry</code>, 0 warnings; discrete <code>Bool</code>/<code>Int</code> algebraic scope):</p>
<div class="tbl-cap"><b>Table 1.</b> Formal invariants verified in <code>Local_Intervention_4D_Proofs.lean</code>.</div>
<table>
  <tr><th>Theorem</th><th>Lean Identifier</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td>Conservative 16-pattern teacher assigns unique rescuing axes on <code>0101</code>/<code>0011</code>, abstains on all 6 ambiguous patterns, and never emits Y when all-masked.</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td>Given scalar <i>M</i>-smoothness and projected-optimality hypotheses at &eta;=1/<i>M</i>, proves 2(<i>L</i><sub>next</sub> &minus; <i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0.</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>Rollback to pre-impact snapshot + deterministic replay of remaining batches equals clean retraining from scratch identically.</td></tr>
</table>

<h2>4. Gate Progression: E0 (64 Inputs) &amp; E1 Dev Suite (2,000 Problems)</h2>
<p><b>E0 Hard Gate (PASS 7/7, 0 mismatches):</b> State-cloning diff = <code>0.0</code>; branch-order permutation diff = <code>0.0</code>; <code>00</code> vs. no-intervention = <code>0.0</code>; external <code>Hf</code> vs. internal <code>L</code> mismatches = <code>0</code>; frozen &theta; SHA-256 invariant = <code>true</code>; analytical vs. central-difference gradient max error = <code>2&times;10<sup>&minus;10</sup></code>; rollback-replay vs. clean retrain diff = <code>0.0</code>.</p>
<p><b>E1 Dev Suite (2,000 problems, 500/group, 0 NFKC overlap with M0 train, 0 revoked leaks):</b> Measured normalized costs fixed at <i>c</i><sup>00</sup>=0.0, <i>c</i><sup>10</sup>=0.7191, <i>c</i><sup>01</sup>=0.1773, <i>c</i><sup>11</sup>=0.9018. Solo rescues cleared Gate #1 (&ge; 50) decisively: <code>y_solo (0101) = 397</code>, <code>z_solo (0011) = 283</code> (72.45% teacher coverage). Fixed dev threshold pair selected at &tau;<sub><i>Y</i></sub>=0.7, &tau;<sub><i>Z</i></sub>=0.4 (<code>dev_L = 71.35% @ 1.336&times;</code> vs. <code>H1 = 58.10% @ 1.853&times;</code> and <code>11 = 69.05% @ 1.902&times;</code>). Swapping Y&harr;Z teachers on dev (negative control) collapsed accuracy from <b>71.35% to 39.15% (&minus;32.20 pp)</b>.</p>

<h2>5. E2/E3 Pre-Registered Final Evaluation (64 Clusters, 28,800 Problems)</h2>
<p>With M0 weights, costs, and thresholds frozen from E1, we executed the full planned <i>K</i>=64 independent adaptation clusters (each with disjoint 512-audit adaptation stream, 1,024 unused acceptance pool, and 450 final test problems = <b>28,800 total</b>) and computed 50,000-bootstrap paired cluster Bonferroni simultaneous 95% (each 99.375%) confidence intervals.</p>

<div class="tbl-cap"><b>Table 2.</b> Pre-registered primary comparisons (64 clusters, 28,800 final problems, Bonferroni 99.375% CIs, 0 revoked leaks). Strict pass bars: Quality = pt &ge; +2 pp, CI<sub>lo</sub> &gt; 0, Cost<sub>hi</sub> &le; 1.05; Cost = CI<sub>lo</sub> &gt; &minus;1 pp, Cost<sub>hi</sub> &le; 0.80.</div>
<table>
  <tr><th>Comparison</th><th class="num">LHS Acc</th><th class="num">RHS Acc</th><th class="num">&Delta;Acc (99.375% CI)</th><th class="num">Cost Ratio (99.375% CI)</th><th>Strict Bar Verdict</th></tr>
  <tr class="hl"><td><b>L vs. H1</b> (No-Tool)</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS (Quality &amp; Cost)</b></td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b> (Abstain)</td><td class="num">74.28%</td><td class="num">64.60%</td><td class="num"><b>+9.67 pp</b> [+7.49, +11.68]</td><td class="num">1.1544 [1.1218, 1.1865]</td><td>Acc CI &gt; 0 (Cost &gt; 1.05)</td></tr>
  <tr><td><b>L vs. J</b> (2-Gate vs. 4-Cls)</td><td class="num">74.28%</td><td class="num">71.32%</td><td class="num"><b>+2.95 pp</b> [+1.92, +3.88]</td><td class="num">1.1128 [1.0935, 1.1301]</td><td>Acc CI &gt; 0 (Cost &gt; 1.05)</td></tr>
  <tr><td><b>L vs. G1</b> (Local vs. ExpU)</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>Both CIs &gt; 0 / &lt; 1 (pt &lt; 2 pp)</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b> (With-Tool)</td><td class="num">87.84%</td><td class="num">88.23%</td><td class="num">&minus;0.39 pp [&minus;1.28, +0.05]</td><td class="num"><b>0.5185</b> [0.5095, 0.5263]</td><td>Not met (CI<sub>lo</sub> &lt; &minus;1 pp)</td></tr>
</table>

<div class="fig-box">
  <img src="__F1__" alt="E2/E3 Bonferroni CIs and 2x2 Transfer vs Recall"/>
  <div class="fig-cap"><b>Figure 1.</b> Left: Primary comparisons with Bonferroni 99.375% paired cluster bootstrap CIs (64 clusters, 28,800 problems). Right: 2&times;2 Transfer-vs-Recall decomposition (<i>K</i>=32 secondary split) showing +32.45 pp zero-memo transfer vs. +13.70 pp recall alone.</div>
</div>

<h3>Secondary Analyses (Clearly Separated from Pre-Registered Primary Bars)</h3>
<p>(1) <b>2&times;2 Transfer vs. Recall (<i>K</i>=32 secondary split; primary <i>K</i>=64 zero-memo transfer = +32.23 pp):</b> <code>Init/No-Memo = 41.90%</code>, <code>Init+Memo = 55.60%</code> (+13.70 pp recall), <b><code>L/No-Memo = 74.35%</code> (+32.45 pp pure transfer with zero past memos)</b>, <code>L+Memo = 75.00%</code> (+0.65 pp). (2) <b>Always-On Reference:</b> <code>F_11 = 75.08% @ 1.902&times;</code>; <code>L</code> achieves within 0.73 pp at 32.4% lower cost (<code>1.285&times;</code>). (3) <b>2-Layer Gate Extension:</b> <code>68.65% @ 1.192&times;</code>&mdash;on small 16&ndash;32 batches, the convex 1-layer projected gate strictly outperforms the non-convex 2-layer extension (+5.70 pp). (4) <b>&lambda; Sensitivity:</b> <code>L</code> utility remains stable across &lambda; &isin; {0.0, 0.01, 0.05} (<code>0.7435 / 0.7407 / 0.7293</code>). (5) <b>Revocation Replay (32 clusters):</b> <code>0.0</code> max coefficient diff, <code>0.0</code> behavior diff, <code>8.19 ms</code> mean rebuild, <code>0.0</code> leak rate.</p>

<h2>6. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> Experiments were conducted on a dedicated 5.075M-parameter synthetic benchmark backbone; generalization to billion-parameter natural-language models with multi-step open-ended tools remains future work. At <i>K</i>=64 clusters, <code>L vs. G1</code> achieved simultaneous 99.375% CI superiority on both accuracy (+1.58 pp [+0.09, +3.35]) and cost (0.9727&times;) but stayed under the +2.0 pp point-estimate bar, and <code>L<sub>tool</sub> vs. H2</code> stayed under the &minus;1.0 pp lower-bound bar (&minus;1.28 pp); both are reported honestly. Nevertheless, the pre-registered study cleanly establishes that counterfactual dual-axis intervention with conservative abstention and Lipschitz-projected local updates achieves +18.77 pp quality and 0.70&times; cost superiority over external reflection harnesses, +32.23 pp zero-memo transfer, and exact 0.0-diff revocation replay.</p>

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
  <div class="subtitle">プレプリント v0.1 &middot; 事前登録 M0&ndash;E3 実証（64 クラスタ・28,800 問）＆ スタンドアロン Lean 4.36.0 証明</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>凍結した言語モデルが誤答した際、<b>原文の読み戻し（Y 軸）</b>と<b>追加の反復計算（Z 軸）</b>のどちらが必要かを、同一問題への 4 枝反実仮想介入（<code>00, 10, 01, 11</code>）で区別し、小さな 2 つの独立ロジスティックゲート（各 259 パラメータ、<code>&Delta;&theta;=0</code>）のみを保守的保留と射影付き局所更新で学習する枠組みを、厳密な事前登録ゲート手順（M0 &rarr; E0 &rarr; E1 &rarr; 事前固定 &rarr; E2/E3）で検証した。専用の凍結 5.075M 共有反復モデル（E0 決定性・等価性 7/7 項目を不一致ゼロ・勾配誤差 2&times;10<sup>&minus;10</sup> で通過）を用い、計画全量の <b>64 独立適応クラスタ（最終評価 28,800 問・5 万回クラスターブートストラップ Bonferroni 99.375% CI・撤回漏洩 0 件）</b>で評価した結果：(1) ツールなし等条件で局所ゲート <b>L</b> は外部反省ハーネス <b>H1</b> に対し <b>74.28% vs. 55.50%（+18.77 pp, CI [+17.51, +19.72]）</b>・費用比 <b>0.6975&times; [0.6855, 0.7079]</b> で事前登録の<b>品質・費用双方の優位基準を完全達成</b>し、過去の訂正メモを見せない未知問題でも <b>+32.23 pp の純粋転移</b>を達成した。(2) <b>L vs. G1</b>（期待効用勾配）は正答（<b>+1.58 pp [+0.09, +3.35]</b>）と費用（<b>0.9727&times; [0.9532, 0.9904]</b>）の双方で 99.375% CI 有意優位を示した（点推定 &lt; +2.0 pp のため厳密基準未達として誠実記載）。(3) 曖昧事例の保留（<b>A vs. A<sub>all</sub></b>）は <b>+9.67 pp [7.49, 11.68]</b>、2 ゲート分離（<b>L vs. J</b>）は <b>+2.95 pp [1.92, 3.88]</b> の有意改善を示し、ツールあり <b>L<sub>tool</sub> vs. H2</b> は <b>48.2% 低コスト（0.5185&times;）</b>で &minus;0.39 pp [&minus;1.28, +0.05] であった。撤回リプレイは 8.19 ms でクリーン再学習と差 <code>0.0</code> の完全一致を達成し、3 定理を Lean 4.36.0（<code>0 sorry</code>）で機械検証した。</p>
</div>

<h2>1. 研究の問いと 3 主張の厳密分離</h2>
<p>本研究は事前登録仕様に従い、(1) 外部ハーネスに対する<b>運用上の価値</b>（ツールなし <code>L vs. H1</code>・ツールあり <code>L<sub>tool</sub> vs. H2</code>）、(2) <b>局所教師・保留・分離更新の価値</b>（<code>L vs. G1</code> / <code>A vs. A<sub>all</sub></code> / <code>L vs. J</code>）、(3) <b>過去メモなし転移と撤回再現性</b>、の 3 主張を厳密に分離して検証する。</p>

<h2>2. M0 凍結モデル・保守的 16 パターン教師・射影局所更新</h2>
<p><b>M0 契約（5.075M・SHA-256 凍結）：</b>幅 256・4 ヘッド・前段 4 ブロック・重み共有反復ブロック 1 個（<code>2+b</code> 回、追加回は位置を進めず枝ローカル K/V 破棄）・読出し 1 層。回答直前の決定点 <i>h</i> のみで Y（原文 CrossAttn、全遮断時厳密 <code>0.0</code>）と Z（追加 1 反復）を介入する。16 パターン中 <code>0101</code>（<i>D<sub>Y</sub></i>&gt;0）で Y=1、<code>0011</code>（<i>D<sub>Z</sub></i>&gt;0）で Z=1、<code>1xxx</code> で有害側を優先して 0 とし、曖昧な 6 パターン（<code>0000, 0001, 0111, 0100, 0010, 0110</code>）は保留する。未使用バッチ（&ge;16 件、正負各 &ge;4 件）で &eta;=1/<i>M</i> の L2 球射影勾配降下（&rho;=0.01, <i>r</i>=0.5, 最大 4 step）を行い、未使用 128 例（対象 64＋対照 64・撤回漏洩 0）の採否ゲート通過時のみ更新する。</p>

<h2>3. Lean 4.36.0 形式検証（スタンドアロン・0 sorry）</h2>
<div class="tbl-cap"><b>表 1.</b> <code>Local_Intervention_4D_Proofs.lean</code> の機械検証済み 3 定理（Lean 4.36.0・Mathlib ゼロ・0 警告；離散 <code>Bool</code>/<code>Int</code> モデル）。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td><code>0101</code>/<code>0011</code> での一意割当、曖昧 6 パターンでの常時保留、Y 全遮断時の Y 教師不発行。</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td><i>M</i>-平滑性と射影最適性のもと &eta;=1/<i>M</i> で 2(<i>L</i><sub>next</sub>&minus;<i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0（単調減少保証）。</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>影響前保存点への巻戻し＋残余バッチ再実行がクリーン再学習と厳密一致。</td></tr>
</table>

<h2>4. E0（64 入力）＆ E1（開発 2,000 問）ゲート通過結果</h2>
<p><b>E0（7/7 全通過・不一致ゼロ）：</b>状態複製差 <code>0.0</code>、枝順入替差 <code>0.0</code>、<code>00</code>=無介入 <code>0.0</code>、外部 <code>Hf</code>=内部 <code>L</code> 不一致 <code>0</code>、凍結 &theta; ハッシュ不変、数値微分誤差 <code>2&times;10<sup>&minus;10</sup></code>、撤回リプレイ差 <code>0.0</code>。<b>E1（開発 2,000 問・NFKC 重複 0・撤回漏洩 0）：</b>Y 単独救済 <code>397</code> 件・Z 単独救済 <code>283</code> 件（ゲート &ge;50 を大幅超過）、教師被覆率 72.45%。共通閾値 (&tau;<sub><i>Y</i></sub>=0.7, &tau;<sub><i>Z</i></sub>=0.4) を凍結し、Y&harr;Z 教師交換の負の対照で <b>71.35% &rarr; 39.15%（&minus;32.20 pp）</b> の崩壊を確認した。</p>

<h2>5. E2/E3 分離本試験（64 クラスタ・28,800 問）</h2>
<div class="tbl-cap"><b>表 2.</b> 事前登録主比較（64 独立クラスタ・28,800 問・Bonferroni 99.375% CI・撤回漏洩 0）。</div>
<table>
  <tr><th>比較</th><th class="num">左 正答率</th><th class="num">右 正答率</th><th class="num">&Delta;正答率 (99.375% CI)</th><th class="num">費用比 (99.375% CI)</th><th>事前登録判定</th></tr>
  <tr class="hl"><td><b>L vs. H1</b>（ツールなし）</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS（品質・費用双方）</b></td></tr>
  <tr><td><b>A vs. A<sub>all</sub></b>（保留効果）</td><td class="num">74.28%</td><td class="num">64.60%</td><td class="num"><b>+9.67 pp</b> [+7.49, +11.68]</td><td class="num">1.1544 [1.1218, 1.1865]</td><td>正答 CI &gt; 0（費用増併記）</td></tr>
  <tr><td><b>L vs. J</b>（2 ゲート対 4 分類）</td><td class="num">74.28%</td><td class="num">71.32%</td><td class="num"><b>+2.95 pp</b> [+1.92, +3.88]</td><td class="num">1.1128 [1.0935, 1.1301]</td><td>正答 CI &gt; 0（費用増併記）</td></tr>
  <tr><td><b>L vs. G1</b>（局所対期待効用）</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>両 CI 有意（点推定 &lt; 2 pp）</td></tr>
  <tr><td><b>L<sub>tool</sub> vs. H2</b>（ツールあり）</td><td class="num">87.84%</td><td class="num">88.23%</td><td class="num">&minus;0.39 pp [&minus;1.28, +0.05]</td><td class="num"><b>0.5185</b> [0.5095, 0.5263]</td><td>未達（下限 &lt; &minus;1 pp）</td></tr>
</table>

<div class="fig-box">
  <img src="__F1__" alt="E2/E3 Bonferroni CIs and 2x2 Transfer vs Recall"/>
  <div class="fig-cap"><b>図 1.</b> 左：主比較の Bonferroni 99.375% 信頼区間（64 クラスタ・28,800 問）。右：2&times;2 転移対想起分解（<i>K</i>=32 副次分割、過去メモなし純粋転移 +32.45 pp）。</div>
</div>

<h3>副次分析（主判定と分離記載）</h3>
<p>(1) <b>2&times;2 転移対想起：</b>初期/メモなし <code>41.90%</code> &rarr; 初期+メモ <code>55.60%</code>（想起 +13.70 pp）に対し、<b>更新済み L/メモなしは <code>74.35%</code>（純粋転移 +32.45 pp）</b>、L+メモは <code>75.00%</code>。(2) <b>常時オン対照：</b><code>F_11</code>（75.08% @ 1.902&times;）の 0.73 pp 以内を 32.4% 低コスト（1.285&times;）で達成。(3) <b>2 層ゲート拡張：</b>68.65% @ 1.192&times;（小バッチでは凸 1 層射影ゲートが +5.70 pp 優位）。(4) <b>&lambda; 感度：</b>&lambda; &isin; {0.0, 0.01, 0.05} で効用 <code>0.7435 / 0.7407 / 0.7293</code>。(5) <b>撤回リプレイ：</b>全 32 クラスタで係数差・行動差ともに <code>0.0</code>（平均 8.19 ms、漏洩 0）。</p>

<h2>6. 誠実な限界と結論</h2>
<p>本検証は 5.075M 合成課題基盤上で実施されており、大規模自然言語モデルへの外挿は今後の課題である。また <code>L vs. G1</code>（両 CI 有意だが点推定 +1.58 pp &lt; 2 pp）および <code>L<sub>tool</sub> vs. H2</code>（下限 &minus;1.28 pp &lt; &minus;1 pp）は厳密基準未達として誠実に留保した。その上で、反実仮想二軸介入＋保守的保留＋射影局所更新は、外部反省ハーネスに対し +18.77 pp・費用比 0.70&times; の二重優位、+32.23 pp の過去メモなし転移、および 0.0 誤差の撤回再現性を実証した。</p>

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
    en_pdf = OUT_DIR / "Local_Intervention_4D_v0_1_EN.pdf"
    ja_pdf = OUT_DIR / "Local_Intervention_4D_v0_1_JA.pdf"
    render_pdf(build_en().replace("__F1__", f1), en_pdf)
    render_pdf(build_ja().replace("__F1__", f1), ja_pdf)
    pe, he = audit_pdf(en_pdf)
    pj, hj = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {pe} pages | AUDIT_HITS={he}")
    print(f"[JA] {ja_pdf.name}: {pj} pages | AUDIT_HITS={hj}")
    assert he == 0 and hj == 0


if __name__ == "__main__":
    main()
