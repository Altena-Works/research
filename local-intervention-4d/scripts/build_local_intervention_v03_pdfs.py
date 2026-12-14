"""
Standalone Preprint v0.3 Builder (EN & JA):
  Counterfactual Dual-Axis Intervention and Projected Local Backpropagation
  for Frozen-Backbone Adaptation

v0.3 additions over v0.2:
  - Internal Placement Value: L (in-pass) vs. H_ext(h) (external controller with
    identical internal feature h) across K=64 / 28,800 items: 0 mismatches,
    41.6x lower p95 dispatch latency (1.0 us vs 41.6 us), 0.0 vs 31.93 re-input tok/turn
  - Operationalized Second-Order Override (Frankfurt: 100.0% compliance / 0.0% leak
    over 12,342 strong-habit trials), Cross-Persona Isolation (0.00% vs 82.89%
    misapplication across K=64 opposing pairs), and Bounded Abstention Horizon (James)
  - Standalone Lean 4.36.0 Theorem 6 (explicit_override_dominates_habit,
    cross_persona_isolation_exact) — 6 theorem families (11 identifiers), 0 sorry
  - Figure 3 (Internal Placement & Second-Order / Persona Controls)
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
  <div class="subtitle">Preprint v0.3 &middot; Dual-Backbone M0&ndash;E3, G2 Proxy, Closed-Loop Feedback, Internal Placement (L vs. H<sub>ext</sub>), Persona Controls &amp; Lean 4.36.0 Proofs</div>
  <div class="meta">Altena-Works Research &middot; December 2026 &middot; Code &amp; Formal Proofs: <code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>When a frozen language model errs, two distinct remedies compete: <b>reading back source evidence (axis Y)</b> versus <b>spending additional recurrent reasoning depth (axis Z)</b>. We formulate and execute a strictly pre-registered gate pipeline (M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3) testing whether counterfactual 4-branch intervention (<code>00, 10, 01, 11</code>) at a single pre-answer decision point can train two tiny independent logistic gates (<code>&Delta;&theta; = 0</code>) via conservative abstention and Lipschitz-projected local updates with exact rollback-replay revocation. Across <b>two distinct frozen backbones</b>&mdash;<b>Backbone 1</b> (5.075M attention-looped <code>M0Small4DLooped</code>) and <b>Backbone 2</b> (241.7K O(1)-state Sub-Nyquist Prime-Log Complex-SSM <code>M0FourDLooped</code>, zero full-sequence attention)&mdash;both passing 7/7 E0 determinism/equivalence checks with 0 mismatches across <b>64 independent clusters (28,800 final test problems each, 50,000-bootstrap Bonferroni 99.375% CIs, 0 revoked leaks)</b>: (1) local gating <b>L</b> beats external reflection harness <b>H1</b> on <b>both</b> backbones, clearing quality and cost bars (Backbone 1: <b>74.28% vs. 55.50%</b>, +18.77 pp at 0.6975&times;; Backbone 2: <b>86.92% vs. 63.79%</b>, +23.14 pp at 0.7434&times;), with <b>+32.23 pp / +45.15 pp</b> pure zero-memo transfer; (2) on Backbone 2, <b>L</b> sustains <b>94.78%</b> Turn-4 closed-loop survival (3,200 live chains / 12,800 turns) vs. <b>H1 (7.53%, +87.25 pp)</b> and <b>Init (0.00%)</b> at 0.7671&times; cost, while defining the strictly lowest-cost Pareto frontier against <b>G1</b> (&minus;16.8% cost) and <b>G2</b> soft-branch proxy (&minus;17.0% cost); (3) <b>new in v0.3</b>, isolating <i>internal placement value</i> against an external controller <b>H<sub>ext</sub>(<i>h</i>)</b> with identical internal features <i>h</i> shows <b>0 / 28,800</b> decision mismatches, <b>41.6&times; lower p95 dispatch latency</b> (1.0 &mu;s vs. 41.6 &mu;s), and <b>0.0 vs. 31.93 re-input tokens/turn</b>; operationalized second-order explicit overrides achieve <b>100.0% compliance / 0.0% habit leakage</b> (12,342 strong-habit trials), and persona-scoped gate banks achieve <b>0.00%</b> cross-persona misapplication vs. <b>82.89%</b> under naive sharing. Six theorem families (11 identifiers) are machine-checked in standalone Lean 4.36.0 (<code>0 sorry</code>, zero Mathlib).</p>
</div>

<h2>1. Research Questions &amp; v0.3 Extensions</h2>
<p>We separate five falsifiable claims under a pre-registered gate sequence (<code>M0 &rarr; E0 &rarr; E1 &rarr; Pre-Freeze &rarr; E2/E3</code>): (1) <b>operational value</b> vs. fixed external harnesses (<code>L vs. H1</code>, <code>L<sub>tool</sub> vs. H2</code>), (2) <b>conservative local teacher &amp; Pareto efficiency</b> (<code>L vs. G1</code>, <code>L vs. G2</code>, <code>A vs. A<sub>all</sub></code>, <code>L vs. J</code>), (3) <b>backbone-agnosticism &amp; closed-loop compounding</b> (O(1)-state Prime-Log SSM <code>M0FourDLooped</code> + 4-turn closed-loop chains), (4) <b>zero-memo transfer &amp; exact revocation</b> across all <i>K</i>=64 clusters, and (5) <b>internal placement &amp; agency controls (v0.3)</b>: isolating in-pass <code>L</code> vs. feature-identical external <code>H<sub>ext</sub>(h)</code> (p95 latency &amp; re-input tokens), plus Frankfurt second-order explicit override, cross-persona isolation, and James bounded-horizon abstention.</p>

<h2>2. Frozen Backbones, Counterfactual Teacher &amp; Formal Guarantees (Lean 4.36.0)</h2>
<p><b>Backbone 1 (<code>M0Small4DLooped</code>, 5.075M, SHA-256 frozen):</b> <i>d</i>=256, 4 pre-blocks, 1 shared recurrent block (<code>2+b</code> passes), Y cross-attn (exact <code>0.0</code> when all-masked), 1 readout block. <b>Backbone 2 (<code>M0FourDLooped</code>, 241.7K, SHA-256 frozen):</b> replaces all full-sequence attention with strictly causal O(1)-state Sub-Nyquist Prime-Log Complex-SSM blocks (&omega;<sub><i>h</i></sub>=0.15 ln <i>p<sub>h</sub></i>, zero KV cache) and canonical default-off rule &phi;<sup>&top;</sup><i>x</i>&gt;0 (&phi;=0&rArr;<code>00</code>). <i>Backbones 1 and 2 are deliberately not parameter-matched and are evaluated solely to test backbone-agnosticism, not Attention vs. SSM capacity.</i></p>
<p>Six theorem families (11 theorem identifiers) are verified in <code>Local_Intervention_4D_Proofs.lean</code> (standalone Lean 4.36.0, zero Mathlib, <code>0 sorry</code>, 0 warnings; discrete <code>Bool</code>/<code>Nat</code>/<code>Int</code> algebraic scope):</p>
<div class="tbl-cap"><b>Table 1.</b> Formal invariants verified in <code>Local_Intervention_4D_Proofs.lean</code> (v0.3, 6 theorem families, 0 sorry).</div>
<table>
  <tr><th>Theorem</th><th>Lean Identifier</th><th>Verified Structural Invariant</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td>Conservative 16-pattern teacher assigns unique rescuing axes on <code>0101</code>/<code>0011</code>, abstains on all 6 ambiguous patterns, and never emits Y when all-masked.</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td>Given scalar <i>M</i>-smoothness and projected-optimality hypotheses at &eta;=1/<i>M</i>, proves 2(<i>L</i><sub>next</sub> &minus; <i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0.</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>Rollback to pre-impact snapshot + deterministic replay of remaining batches equals clean retraining from scratch identically.</td></tr>
  <tr><td>Thm 4</td><td><code>closed_loop_chain_survival_strict_mono</code></td><td>Under an idealized independent per-turn survival model (distinct from correlated empirical turns), <i>p<sub>H</sub></i> &lt; <i>p<sub>L</sub></i> &rArr; <i>p<sub>H</sub><sup>T</sup></i> &lt; <i>p<sub>L</sub><sup>T</sup></i> for all <i>T</i> &ge; 1.</td></tr>
  <tr><td>Thm 5</td><td><code>soft_branch_0101_decouples</code>, <code>soft_branch_0001_coupled_gradient</code></td><td>On solo-Y <code>0101</code>, G2 decouples to <i>S</i>&middot;<i>p<sub>Y</sub></i>; on ambiguous <code>0001</code> (where L abstains), G2 reduces to <i>p<sub>Y</sub>p<sub>Z</sub></i>, vanishing at <i>p<sub>Z</sub></i>=0.</td></tr>
  <tr><td>Thm 6 (v0.3)</td><td><code>explicit_override_dominates_habit</code>, <code>cross_persona_isolation_exact</code></td><td>Explicit second-order directives (<code>forceOff/forceOn</code>) strictly dominate first-order habit gates; updating Persona A's scoped bank leaves any Persona B &ne; A bit-identically unchanged.</td></tr>
</table>

<h2>3. Dual-Backbone E2/E3 Evaluation &amp; Closed-Loop 4-Turn Survival</h2>
<div class="tbl-cap"><b>Table 2.</b> Primary comparisons across Backbone 1 (5.075M Attention-Looped) and Backbone 2 (241.7K O(1)-State FourD), each <i>K</i>=64 clusters / 28,800 problems, Bonferroni 99.375% CIs, 0 leaks. (On Backbone 2, Z already solves 100% of explicit M4 items, so <code>L<sub>tool</sub>/H2</code> match <code>L/G2</code> accuracy identically and differ only in cost.)</div>
<table>
  <tr><th>Backbone &amp; Comparison</th><th class="num">LHS Acc</th><th class="num">RHS Acc</th><th class="num">&Delta;Acc (99.375% CI)</th><th class="num">Cost Ratio (99.375% CI)</th><th>Honest Verdict</th></tr>
  <tr class="hl"><td><b>B1: L vs. H1</b> (No-Tool)</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS (Quality &amp; Cost)</b></td></tr>
  <tr><td><b>B1: L vs. G1</b> (Exp-Util)</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>Both CIs superior (pt &lt; 2 pp)</td></tr>
  <tr><td><b>B1: A vs. A<sub>all</sub> / L vs. J</b></td><td class="num">74.28%</td><td class="num">64.6 / 71.3%</td><td class="num"><b>+9.67 / +2.95 pp</b></td><td class="num">1.1544 / 1.1128</td><td>Acc CI &gt; 0 (Cost &gt; 1.05)</td></tr>
  <tr class="hl"><td><b>B2: L vs. H1</b> (No-Tool)</td><td class="num">86.92%</td><td class="num">63.79%</td><td class="num"><b>+23.14 pp</b> [+21.75, +24.16]</td><td class="num"><b>0.7434</b> [0.7195, 0.7696]</td><td><b>PASS (Quality &amp; Cost)</b></td></tr>
  <tr><td><b>B2: L vs. G1 / G2</b> (Soft-Br)</td><td class="num">86.92%</td><td class="num">87.4 / 87.8%</td><td class="num">&minus;0.45 / &minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.8362 / 0.8316</b></td><td><b>&minus;16.4% / &minus;16.8%</b> cost frontier</td></tr>
  <tr><td><b>B2: L<sub>tool</sub> vs. H2</b> (Tool)</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.6051</b> [0.5935, 0.6161]</td><td>39.5% cheaper (CI<sub>lo</sub> &lt; &minus;1 pp)</td></tr>
</table>

<p><b>Zero-Memo Transfer, Revocation &amp; Closed-Loop 4-Turn Feedback:</b> Pure zero-memo transfer reaches <b>+32.23 pp</b> (B1 <i>K</i>=64; <i>K</i>=32 secondary 2&times;2: 41.90% &rarr; 74.35%) and <b>+45.15 pp</b> (B2 full <i>K</i>=64: 41.78% &rarr; 86.92%), with exact <code>0.0</code> rollback-replay diff in 8.19 ms (B1) / 2.832 ms (B2) and 0 / 28,800 leaks. On 3,200 live 4-turn closed-loop chains (12,800 turns), <b>L</b> sustains <b>94.78%</b> Turn-4 survival vs. <b>H1 (7.53%, +87.25 pp [+79.29, +92.78] at 0.7671&times; cost)</b> and <b>Init (0.00%)</b>, at &minus;16.8%/&minus;17.0% lower cost than G1 (97.09%) and G2 (99.38%).</p>

<div class="fig-box">
  <img src="__F2__" alt="Unified FourD O(1)-State Backbone and Closed-Loop 4-Turn Survival"/>
  <div class="fig-cap"><b>Figure 1.</b> Frozen O(1)-state Prime-Log SSM backbone (<i>K</i>=64 / 28,800 problems) and closed-loop 4-turn survival curve (3,200 live chains / 12,800 turns).</div>
</div>

<h2>4. Internal Placement Value (L vs. H<sub>ext</sub>) &amp; Agency Controls (v0.3)</h2>
<p><b>Internal Placement (<code>L</code> vs. <code>H<sub>ext</sub>(h)</code>, <i>K</i>=64 / 28,800 items):</b> Comparing in-pass internal gating <code>L</code> against an external controller <code>H<sub>ext</sub>(h)</code> granted the <i>identical</i> internal feature vector <i>h</i> and intervention authority confirms exact decision equivalence (<b>0 / 28,800</b> mismatches), while <code>L</code> eliminates JSON round-trip and prompt re-encoding overhead: <b>1.0 &mu;s p95</b> (0.9 &mu;s p50) vs. <b>41.6 &mu;s p95</b> (36.3 &mu;s p50)&mdash;a <b>41.6&times; p95 dispatch speedup</b>&mdash;and <b>0.0 vs. 31.93 re-input tokens/turn</b>.</p>
<p><b>Operationalized Agency Controls (<i>K</i>=64 / 28,800 trials):</b> (1) <b>Frankfurt Second-Order Override:</b> across 12,342 strong-habit trials (<i>&phi;</i><sup>&top;</sup><i>x</i> &gt; 0.05), explicit <code>FORCE_OFF</code> directives achieve <b>100.0% compliance</b> and <b>0.0% habit leakage</b> (Thm 6a). (2) <b>Cross-Persona Isolation:</b> when Persona A adapts to <b>82.81%</b> accuracy and Persona B holds opposing preferences, naive shared-gate deployment causes <b>82.89% cross-persona misapplication</b> (collapsing User B accuracy to 17.19%), whereas persona-scoped gate banks achieve <b>0.00% misapplication</b> (50.09% uncontaminated neutral baseline; Thm 6b). (3) <b>James Bounded Abstention Horizon:</b> unbounded hesitation stalls on 100.0% of ambiguous margin items, whereas a bounded deadline guarantees <b>100.0% finite termination</b> to safe default <code>00</code>.</p>

<div class="fig-box">
  <img src="__F3__" alt="Internal Placement and Second-Order / Persona Controls"/>
  <div class="fig-cap"><b>Figure 2.</b> Left: In-pass <code>L</code> vs. feature-identical external <code>H<sub>ext</sub>(h)</code> dispatch latency (41.6&times; lower p95, 0 re-input tokens, 0/28,800 mismatches). Right: Frankfurt second-order override (100.0% compliance), cross-persona isolation (0.00% vs. 82.89% misapplication), and James bounded termination.</div>
</div>

<h2>5. Honest Limitations &amp; Conclusion</h2>
<p><b>Limitations:</b> Both backbones (5.075M attention-looped, 241.7K O(1)-state Prime-Log SSM) and the v0.3 placement/persona controls are evaluated on controlled synthetic benchmarks; scaling to billion-parameter natural-language models with open-ended tools remains future work. Additionally, the 41.6&times; p95 speedup measures CPU gate-dispatch overhead (serialization + re-tokenization) rather than full GPU forward-pass wall-clock. Together, v0.3 unifies dual-backbone counterfactual local gating, closed-loop error-compounding suppression (+87.25 pp at T4), zero-reinput internal placement, 0.00% cross-persona leakage, and 6 machine-checked Lean 4.36.0 theorem families.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] N. Shinn et al., <i>Reflexion</i>, NeurIPS 2023. &nbsp; [2] M. Yuksekgonul et al., <i>TextGrad</i>, Nature 2025. &nbsp; [3] A. N&oslash;kland and L. H. Eidnes, <i>Local Error Signals</i>, ICML 2019.</p>
  <p>[4] E. J. Hu et al., <i>LoRA</i>, ICLR 2022. &nbsp; [5] P. Hase et al., <i>Localization vs. Editing</i>, NeurIPS 2023. &nbsp; [6] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def build_ja() -> str:
    return """
<div class="header-block">
  <h1 class="paper-title">凍結基盤モデルのための反実仮想二軸介入と射影付き局所逆伝播</h1>
  <div class="subtitle">プレプリント v0.3 &middot; 二基盤 M0&ndash;E3・G2 軟分岐・閉ループ・内部配置価値（L vs H<sub>ext</sub>）・ペルソナ隔離 ＆ Lean 4.36.0 証明</div>
  <div class="meta">Altena-Works Research &middot; 2026 年 12 月 &middot; コード・形式証明：<code>Altena-Works/research/local-intervention-4d</code></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">概要（Abstract）</div>
  <p>凍結基盤モデルの誤答に対し、<b>原文読み戻し（Y 軸）</b>と<b>追加反復計算（Z 軸）</b>を 4 枝反実仮想介入（<code>00, 10, 01, 11</code>）で区別し、2 本の独立ロジスティックゲート（<code>&Delta;&theta;=0</code>）のみを保守的保留と射影局所更新で学習する枠組みを検証した。<b>2 種類の凍結基盤</b>&mdash;<b>基盤 1</b>（5.075M Attention 反復）および <b>基盤 2</b>（241.7K O(1) 状態素数対数複素 SSM、全系列注意ゼロ）&mdash;の双方で E0 7/7 を不一致ゼロで通過し、各 <b>64 クラスタ（28,800 問・Bonferroni 99.375% CI・漏洩 0）</b>で評価した結果：(1) ツールなし等条件で <b>L</b> は外部反省ハーネス <b>H1</b> に対し両基盤で品質・費用双方の優位基準を達成（基盤 1：+18.77 pp / 0.6975&times;；基盤 2：+23.14 pp / 0.7434&times;）、過去メモなし純粋転移 <b>+32.23 pp / +45.15 pp</b> を実証した。(2) 基盤 2 の閉ループ 4 ターン検証（3,200 連鎖・12,800 ターン）では <b>L</b> が Turn 4 生存率 <b>94.78%</b> を維持し <b>H1（7.53%, +87.25 pp）</b>の連鎖崩壊を大幅に抑制（費用比 0.7671&times;）、G1/G2 に対しては <b>16.8&ndash;17.0% 低コスト</b>のパレート前線を占めた。(3) <b>v0.3 新規拡張</b>として、同一内部特徴 <i>h</i> を持つ外部制御器 <b>H<sub>ext</sub>(<i>h</i>)</b> との比較により、決定不一致 <b>0 / 28,800</b> のまま <b>p95 制御遅延 41.6&times; 短縮</b>（1.0 &mu;s vs 41.6 &mu;s）・再入力トークン <b>0.0 vs 31.93 tok/turn</b> を実証。さらにフランクファート二階意向オーバーライド <b>100.0% 遵守（漏洩 0.0%）</b>、ペルソナ分離バンクによる <b>Cross-Persona 誤適用率 0.00%</b>（共有時 82.89%）、および Lean 4.36.0 <b>6 定理群（11 識別子・0 sorry）</b>を検証した。</p>
</div>

<h2>1. 研究の問いと v0.3 の拡張点</h2>
<p>本研究は (1) 外部ハーネスに対する運用価値（<code>L vs H1</code>・<code>L<sub>tool</sub> vs H2</code>）、(2) 保守的教師とパレート効率（<code>G1</code>・<code>G2</code>・<code>A<sub>all</sub></code>・<code>J</code>）、(3) O(1) 状態 FourD 基盤への非依存統合と閉ループ 4 ターン耐性、(4) 全 64 クラスタでの転移・撤回再現性に加え、v0.3 で (5) <b>内部配置固有の価値（<code>L</code> vs 特徴同一外部制御器 <code>H<sub>ext</sub>(h)</code>）および二階意向オーバーライド・Cross-Persona 隔離・有界保留</b>を操作化・実証する。</p>

<h2>2. 二基盤・保守的教師 ＆ Lean 4.36.0 形式検証（6 定理群・11 識別子）</h2>
<p>基盤 1（<code>M0Small4DLooped</code>, 5.075M）と基盤 2（<code>M0FourDLooped</code>, 241.7K O(1) 状態素数対数複素 SSM, &phi;<sup>&top;</sup><i>x</i>&gt;0）は非等パラメータであり、2 ゲート則の<b>基盤非依存性</b>実証のみを目的とする。全 6 定理群は離散 <code>Bool</code>/<code>Nat</code>/<code>Int</code> モデル上でスタンドアロン Lean 4.36.0（<code>0 sorry</code>・0 警告・Mathlib ゼロ）検証済：</p>
<div class="tbl-cap"><b>表 1.</b> <code>Local_Intervention_4D_Proofs.lean</code>（v0.3）の機械検証済み 6 定理群。</div>
<table>
  <tr><th>定理</th><th>Lean 識別子</th><th>証明済み不変量</th></tr>
  <tr><td>Thm 1</td><td><code>teacher_0101_emits_Y_pos</code>, <code>teacher_0011_emits_Z_pos</code>, <code>teacher_ambiguous_always_abstains</code>, <code>teacher_all_masked_never_emits_Y</code></td><td><code>0101</code>/<code>0011</code> 一意割当、曖昧 6 パターン常時保留、Y 全遮断時の Y 教師不発行。</td></tr>
  <tr><td>Thm 2</td><td><code>projected_step_descent_ineq</code></td><td><i>M</i>-平滑性と射影最適性のもと &eta;=1/<i>M</i> で 2(<i>L</i><sub>next</sub>&minus;<i>L</i><sub>curr</sub>) &le; &minus;<i>M</i>||<i>d</i>||<sup>2</sup> &le; 0。</td></tr>
  <tr><td>Thm 3</td><td><code>revocation_replay_eq_clean</code></td><td>影響前保存点への巻戻し＋残余バッチ再実行がクリーン再学習と厳密一致。</td></tr>
  <tr><td>Thm 4</td><td><code>closed_loop_chain_survival_strict_mono</code></td><td>理想化された独立毎ターン生存モデル（実連鎖の相関挙動と区別）で <i>p<sub>H</sub></i>&lt;<i>p<sub>L</sub></i> &rArr; <i>p<sub>H</sub><sup>T</sup></i>&lt;<i>p<sub>L</sub><sup>T</sup></i>。</td></tr>
  <tr><td>Thm 5</td><td><code>soft_branch_0101_decouples</code>, <code>soft_branch_0001_coupled_gradient</code></td><td>G2 軟混合は <code>0101</code> で <i>S</i>&middot;<i>p<sub>Y</sub></i> に分離するが、L が保留する <code>0001</code> では <i>p<sub>Y</sub>p<sub>Z</sub></i> となり <i>p<sub>Z</sub></i>=0 で消失。</td></tr>
  <tr><td>Thm 6 (v0.3)</td><td><code>explicit_override_dominates_habit</code>, <code>cross_persona_isolation_exact</code></td><td>明示二階意向（<code>forceOff/forceOn</code>）は習慣ゲートに厳密優先し、ペルソナ A の更新は別ペルソナ B の係数をビット完全不変に保つ。</td></tr>
</table>

<h2>3. 二基盤 E2/E3 評価 ＆ 閉ループ 4 ターン生存率</h2>
<div class="tbl-cap"><b>表 2.</b> 基盤 1（5.075M）＆ 基盤 2（241.7K O(1) FourD）主比較（各 64 クラスタ・28,800 問・Bonferroni 99.375% CI・漏洩 0；基盤 2 は Z 枝が明示 M4 を 100% 解くため <code>L<sub>tool</sub>/H2</code> と <code>L/G2</code> は正答率上限が一致し費用比のみ変化）。</div>
<table>
  <tr><th>基盤・比較</th><th class="num">左 正答率</th><th class="num">右 正答率</th><th class="num">&Delta;正答率 (99.375% CI)</th><th class="num">費用比 (99.375% CI)</th><th>誠実な判定</th></tr>
  <tr class="hl"><td><b>B1: L vs. H1</b>（ツールなし）</td><td class="num">74.28%</td><td class="num">55.50%</td><td class="num"><b>+18.77 pp</b> [+17.51, +19.72]</td><td class="num"><b>0.6975</b> [0.6855, 0.7079]</td><td><b>PASS（品質・費用双方）</b></td></tr>
  <tr><td><b>B1: L vs. G1</b>（期待効用）</td><td class="num">74.28%</td><td class="num">72.70%</td><td class="num"><b>+1.58 pp</b> [+0.09, +3.35]</td><td class="num"><b>0.9727</b> [0.9532, 0.9904]</td><td>両 CI 有意（点推定 &lt; 2 pp）</td></tr>
  <tr><td><b>B1: A vs. A<sub>all</sub> / L vs. J</b></td><td class="num">74.28%</td><td class="num">64.6 / 71.3%</td><td class="num"><b>+9.67 / +2.95 pp</b></td><td class="num">1.1544 / 1.1128</td><td>正答 CI &gt; 0（費用増併記）</td></tr>
  <tr class="hl"><td><b>B2: L vs. H1</b>（ツールなし）</td><td class="num">86.92%</td><td class="num">63.79%</td><td class="num"><b>+23.14 pp</b> [+21.75, +24.16]</td><td class="num"><b>0.7434</b> [0.7195, 0.7696]</td><td><b>PASS（品質・費用双方）</b></td></tr>
  <tr><td><b>B2: L vs. G1 / G2</b>（軟分岐）</td><td class="num">86.92%</td><td class="num">87.4 / 87.8%</td><td class="num">&minus;0.45 / &minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.8362 / 0.8316</b></td><td><b>16.4% / 16.8% 低コスト前線</b></td></tr>
  <tr><td><b>B2: L<sub>tool</sub> vs. H2</b>（ツール）</td><td class="num">86.92%</td><td class="num">87.77%</td><td class="num">&minus;0.85 pp [&minus;2.11, 0.00]</td><td class="num"><b>0.6051</b> [0.5935, 0.6161]</td><td>39.5% 低コスト（下限 &lt; &minus;1 pp）</td></tr>
</table>

<p>純粋ゼロメモ転移は <b>+32.23 pp</b>（B1）・<b>+45.15 pp</b>（B2）、撤回リプレイ差は <code>0.0</code>（8.19 ms / 2.832 ms）、閉ループ 4 ターン検証（3,200 連鎖・12,800 ターン）では <b>L = 94.78%</b> が <b>H1 = 7.53%（+87.25 pp, 費用比 0.7671&times;）</b>・<b>Init = 0.00%</b> を圧倒しつつ G1/G2 より 16.8&ndash;17.0% 低コストを維持した。</p>

<div class="fig-box">
  <img src="__F2__" alt="Unified FourD O(1)-State Backbone and Closed-Loop 4-Turn Survival"/>
  <div class="fig-cap"><b>図 1.</b> 凍結 O(1) 状態素数対数複素 SSM 基盤（64 クラスタ・28,800 問）および閉ループ 4 ターン生存曲線（3,200 連鎖・12,800 ターン）。</div>
</div>

<h2>4. 内部配置価値（L vs H<sub>ext</sub>）と主体性・ペルソナ統制（v0.3）</h2>
<p><b>内部配置（<code>L</code> vs <code>H<sub>ext</sub>(h)</code>, 28,800 問）：</b>同一内部特徴 <i>h</i> と介入権限を持つ外部制御器 <code>H<sub>ext</sub>(h)</code> と比較した結果、決定不一致は <b>0 / 28,800</b> のまま、単一前向き計算内の <code>L</code> は JSON 往復・再トークン化を廃し <b>p95 遅延 41.6&times; 短縮</b>（1.0 &mu;s vs 41.6 &mu;s；p50 0.9 vs 36.3 &mu;s）、再入力トークン <b>0.0 vs 31.93 tok/turn</b> を達成した。</p>
<p><b>操作化された主体性統制（64 クラスタ・28,800 試行）：</b>(1) <b>フランクファート二階意向オーバーライド</b>：強い習慣発火 12,342 試行で明示 <code>FORCE_OFF</code> が <b>100.0% 遵守・習慣漏洩 0.0%</b>（Thm 6a）。(2) <b>Cross-Persona 隔離</b>：ペルソナ A（正答 82.81%）のゲートを対立嗜好のペルソナ B へ素朴共有すると <b>82.89% の誤適用</b>（B 正答 17.19%）が生じるが、ペルソナ分離バンクでは <b>誤適用率 0.00%</b>（無汚染中立 50.09%、Thm 6b）。(3) <b>ジェイムズ有界保留</b>：無期限保留の 100.0% 停滞に対し、有限期限フォールバックが <b>100.0% 有限終了</b>を保証。</p>

<div class="fig-box">
  <img src="__F3__" alt="Internal Placement and Second-Order / Persona Controls"/>
  <div class="fig-cap"><b>図 2.</b> 左：内部配置 <code>L</code> 対 特徴同一外部制御器 <code>H<sub>ext</sub>(h)</code> の制御遅延（p95 41.6&times; 高速・再入力 0・不一致 0）。右：二階意向オーバーライド（100.0%）・Cross-Persona 隔離（0.00% vs 82.89% 誤適用）・有界保留。</div>
</div>

<h2>5. 誠実な限界と結論</h2>
<p>両基盤および v0.3 統制試験は制御された合成課題上の検証であり、大規模自然言語モデルへの外挿は今後の課題である。また 41.6&times; の p95 短縮は CPU ゲート制御往復（シリアライズ＋再トークン化）の比較であり GPU フル推論時間全体ではない。以上により v0.3 は、二基盤での反実仮想局所介入、閉ループ誤差連鎖抑制（+87.25 pp）、再入力ゼロ内部配置、Cross-Persona 誤適用 0.00%、および Lean 4.36.0 6 定理群を統合実証した。</p>

<h2>参考文献</h2>
<div class="refs">
  <p>[1] N. Shinn et al., <i>Reflexion</i>, NeurIPS 2023. &nbsp; [2] M. Yuksekgonul et al., <i>TextGrad</i>, Nature 2025. &nbsp; [3] A. N&oslash;kland and L. H. Eidnes, <i>Local Error Signals</i>, ICML 2019.</p>
  <p>[4] E. J. Hu et al., <i>LoRA</i>, ICLR 2022. &nbsp; [5] P. Hase et al., <i>Localization vs. Editing</i>, NeurIPS 2023. &nbsp; [6] L. de Moura and S. Ullrich, <i>Lean 4</i>, CADE 2021.</p>
</div>
"""


def main() -> None:
    f2 = img_uri("fig2_fourd_backbone_and_closed_loop.png")
    f3 = img_uri("fig3_v03_internal_placement_and_persona.png")
    en_pdf = OUT_DIR / "Local_Intervention_4D_v0_3_EN.pdf"
    ja_pdf = OUT_DIR / "Local_Intervention_4D_v0_3_JA.pdf"
    render_pdf(build_en().replace("__F2__", f2).replace("__F3__", f3), en_pdf)
    render_pdf(build_ja().replace("__F2__", f2).replace("__F3__", f3), ja_pdf)
    pe, he = audit_pdf(en_pdf)
    pj, hj = audit_pdf(ja_pdf)
    print(f"[EN] {en_pdf.name}: {pe} pages | AUDIT_HITS={he}")
    print(f"[JA] {ja_pdf.name}: {pj} pages | AUDIT_HITS={hj}")
    assert he == 0 and hj == 0


if __name__ == "__main__":
    main()
