"""
Paper 4 Preprint v0.1 Builder (EN & JA):
  Exogenous-Grounded Closed-Loop Recursive Self-Improvement:
  Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback

Incorporates:
  - 3-Arm x 3-Cycle Controlled Protocol on Frozen Qwen2.5-3B-Instruct (Train=60, Gate=20, Blind=40)
  - Arm 1 (Unverified Collapse Control): Blind 42.5%->45.0% (p=1.0), OOD PPL +1.026 collapse
  - Arm 2 (Open-Loop STaR, Equal Budget): Blind 57.5% (+15.0 pp, McNemar b=6, c=0, p=0.03125), OOD +0.353, 373 calls
  - Arm 3 (Closed-Loop Verified RSI + Monotone Rollback): Blind 57.5% (+15.0 pp, p=0.03125, CI [42.2%, 71.5%]),
    fewer calls (357 vs 373), higher verified buffer (38/60 vs 34/60), 2.34x lower OOD drift (+0.151 vs +0.353),
    live Cycle-3 rollback triggered (rolled_back=True), bit-exact 0.0 detach diff
  - Standalone Lean 4.36.0 Theorems P4-1..P4-5 (Paper4_ClosedLoop_RSI_Proofs.lean, 403 lines, 0 sorry, zero Mathlib)
  - Strictly zero internal codenames.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPT_DIR.parent / "docs"
FIG1 = DOCS_DIR / "figures_paper4" / "fig1_closedloop_rsi_arch.png"
FIG2 = DOCS_DIR / "figures_paper4" / "fig2_paper4_3arm_results.png"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def html_table(hdr, rows, cap=""):
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 14mm 15mm 15mm 15mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 9.0pt; line-height: 1.46; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 9px; margin-bottom: 11px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 17.5pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.5pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 9px 13px; margin: 9px 0 11px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.6pt; line-height: 1.45; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 11.2pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 13px 0 6px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.5pt; font-weight: 600; color: #2E5FA8; margin: 9px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 6px 0; text-align: justify; }
  ul, ol { margin: 3px 0 6px 0; padding-left: 18px; }
  li { margin-bottom: 3px; }
  .eq-block { font-family: 'Cambria Math', 'Times New Roman', serif; font-size: 9.1pt; background: #FAFAFA; border: 1px solid #E2E2E2; padding: 6px 10px; margin: 6px 0 8px 0; text-align: center; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 10px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.8pt; line-height: 1.36; page-break-inside: avoid; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.95pt; color: #333333; margin: 6px 0 2.5px 0; page-break-after: avoid; }
  thead tr { border-top: 1.4px solid #1A1A1A; border-bottom: 1.4px solid #1A1A1A; background: #F5F5F5; }
  th { text-align: left; padding: 4px 5px; font-weight: 600; }
  td { padding: 3.8px 5px; border-bottom: 1px solid #E5E5E5; vertical-align: top; }
  tbody tr:last-child { border-bottom: 1.4px solid #1A1A1A; }
  .figure-block { margin: 8px 0 10px 0; page-break-inside: avoid; text-align: center; }
  .figure-block img { width: 100%; display: block; }
  .caption { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.95pt; color: #555555; margin-top: 4px; text-align: left; line-height: 1.38; }
  .note-box { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.1pt; background: #FDF8F3; border-left: 3px solid #E58343; padding: 7px 11px; margin: 7px 0 9px 0; color: #333333; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 8.0pt; background: #F3F4F6; padding: 0.5px 3px; }
"""

REFS = """<ol style="font-size:7.3pt; line-height:1.35; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.6)</em>, Zenodo, DOI: 10.5281/zenodo.25142868, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Preprint v0.2, 2026.</li>
  <li>Altena, <em>Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Expressivity Boundary of Final-Layer Personality Consolidation</em>, Preprint v0.1, 2026.</li>
  <li>E. Zelikman et al., <em>STaR: Bootstrapping Reasoning With Reasoning</em>, NeurIPS 2022.</li>
  <li>I. Shumailov et al., <em>AI Models Collapse When Trained on Recursively Generated Data</em>, Nature, 2024.</li>
  <li>B. Stroebl, S. Kapoor, and A. Narayanan, <em>The Limits of Inference Scaling Through Resampling</em>, arXiv:2411.17501, 2024/2026.</li>
  <li>A. Kumar et al., <em>Training Language Models to Self-Correct via Reinforcement Learning (SCoRe)</em>, ICLR 2025.</li>
  <li>J. Y. Huang et al., <em>Do LLMs Benefit From Their Own Words?</em>, COLM 2026 (arXiv:2602.24287).</li>
</ol>"""


def load_data():
    return json.loads((SCRIPT_DIR / "results_paper4_gate4a_4b.json").read_text(encoding="utf-8"))


def build_tables(d):
    a1 = d["arms"]["arm1_unverified_collapse"]
    a2 = d["arms"]["arm2_openloop_star_N3"]
    a3 = d["arms"]["arm4_closedloop_rsi_T3"]
    t_main = [
        ["Frozen Base (k=0)", "—", "35.0%", "42.5% [28.5%, 57.8%]", "—", "11.0637 (0.000)", "0", "—"],
        ["Arm 1: Unverified Collapse Control", "60/60", "40.0%", f"{a1['final_blind_pct']:.1f}%", f"b=2, c=1, p={a1['mcnemar_vs_base']['exact_p']:.2f}", f"{a1['final_ood_ppl']:.4f} (+1.026)", "0", "0.0"],
        ["Arm 2: Open-Loop STaR (N=3)", "34/60", "50.0%", f"{a2['final_blind_pct']:.1f}% [42.2%, 71.5%]", f"b=6, c=0, p={a2['mcnemar_vs_base']['exact_p']:.5f}", f"{a2['final_ood_ppl']:.4f} (+0.353)", str(a2["total_verifier_calls"]), "0.0"],
        ["Arm 3: Closed-Loop Verified RSI (T=3)", "38/60", "60.0% (RB C3)", f"{a3['final_blind_pct']:.1f}% [42.2%, 71.5%]", f"b=6, c=0, p={a3['mcnemar_vs_base']['exact_p']:.5f}", f"{a3['final_ood_ppl']:.4f} (+0.151)", str(a3["total_verifier_calls"]), "0.0"],
    ]
    t_lean = [
        ["Theorem P4-1", "monotone_safety_ladder_nonregression", "Accepted commit step guarantees non-decreasing gated objective J(k+1) ≥ J(k)"],
        ["Theorem P4-2", "ood_drift_bounded_under_rollback", "Rollback operator caps OOD perplexity drift within τ_max across arbitrary cycles"],
        ["Theorem P4-3", "exogenous_verifier_zero_fp_purity", "Under f=0 exogenous verifier, verified buffer contains zero unverified synthetic contamination"],
        ["Theorem P4-4", "non_vacuous_no_manipulation_bound", "Two-variable non-vacuous bound preventing reward-hacking gain when verifier is exogenous"],
        ["Theorem P4-5", "modular_rsi_exact_detach", "Detaching ΔW_k restores frozen base P_0 with exact 0.0 logit deviation"],
    ]
    return t_main, t_lean


def build_en_html(d):
    fig1_b64, fig2_b64 = b64(FIG1), b64(FIG2)
    t_main, t_lean = build_tables(d)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Exogenous-Grounded Closed-Loop RSI (Paper 4 v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback</h1>
    <div class="subtitle">Series Paper 4 (v0.1 Preprint) · Frozen Qwen2.5-3B-Instruct · 3-Arm × 3-Cycle Controlled Protocol</div>
    <div class="meta">Preprint v0.1 · Companion to Papers 1–3 · Standalone Lean 4.36.0 (Theorems P4-1..P4-5, 403 lines, 0 sorry)</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Recursive self-improvement (RSI) promises continual capability growth from a model's own generated experience, yet unverified self-training rapidly induces model collapse and out-of-distribution (OOD) degradation. We formulate an <strong>Exogenous-Grounded Closed-Loop RSI</strong> protocol—mirroring human error-feedback consolidation (<code>Input_n + Output_(n−1) → Output_n</code>)—protected by a <strong>Monotone Safety-Ladder Rollback</strong> operator and modular rank-bounded adaptation over a 100% frozen backbone, with five structural safety invariants machine-checked in standalone Lean 4.36.0 (<code>Paper4_ClosedLoop_RSI_Proofs.lean</code>, 403 lines, 0 sorry, zero Mathlib). Across a controlled 3-arm × 3-cycle experiment on 120 parameterized algorithmic Python tasks (<code>Train=60, Gate=20, Blind=40</code>, frozen <code>Qwen2.5-3B-Instruct</code>): (1) <strong>Unverified Self-Training (Arm 1)</strong> produces zero significant blind gain (<code>42.5% → 45.0%</code>, McNemar <code>p=1.0</code>) while degrading OOD perplexity by <strong>+1.026 PPL</strong> (<code>11.06 → 12.09</code>); (2) both exogenous-verified arms achieve a statistically significant <strong>+15.0 pp blind Pass@1 gain</strong> (<code>42.5% → 57.5%</code>, Wilson 95% CI <code>[42.2%, 71.5%]</code>, exact McNemar <code>6-0, p=0.03125</code>); and (3) <strong>Closed-Loop Verified RSI (Arm 3)</strong> matches Open-Loop STaR (Arm 2) on held-out blind accuracy (<code>57.5% vs. 57.5%</code>) while achieving a <strong>Pareto efficiency &amp; safety advantage</strong>: fewer verifier calls (<code>357 vs. 373</code>), higher verified training acquisition (<code>38/60 vs. 34/60</code>), <strong>2.34× lower OOD perplexity drift</strong> (<code>+0.151 vs. +0.353 PPL</code>), a live automatic <strong>Cycle-3 rollback</strong> preventing regression, and <strong>0.00000000 bit-exact detach</strong>. We honestly report that differentiating blind Pass@1 beyond STaR requires harder zero-open-loop tasks and fusing verified repair traces into external 3D RPER memory in v0.2.</p>
  </div>

  <h2>1. Introduction: Breaking the Self-Training Collapse Wall</h2>
  <p>Training language models on their own unverified outputs causes progressive distribution degeneration [5]. Open-loop rejection-sampled self-training (STaR [4]) mitigates collapse by filtering outputs through a verifier, but treats each attempt independently—failing whenever the base model's single-turn prior P<sub>0</sub>(A) is too small for finite-N sampling (Paper 1 [1], Lemma 2). In contrast, human learning operates as a closed feedback loop <code>Input_n + Output_(n−1) → Output_n</code>: exogenous error signals inject new information I(X<sub>n</sub>; Y* | Y<sub>n−1</sub>) &gt; 0 to repair failed trajectories before consolidation.</p>
  <p>To prevent iterative consolidation from eroding general language capabilities, we couple closed-loop exogenous verification with a <strong>Monotone Safety-Ladder Rollback</strong> over modular adapters attached to a strictly frozen base model P<sub>0</sub>.</p>

  <h2>2. Architecture &amp; Formal Safety Invariants (Lean 4.36.0 Theorems P4-1..P4-5)</h2>
  <p>Figure 1 illustrates the closed-loop cycle. At cycle k, the model attempts each training task with up to T=3 feedback turns: failing executions return the exogenous hidden-test error trace into the next prompt. Only verified-passing solutions enter the distillation buffer to train a candidate modular adapter ΔW<sub>k+1</sub> while base weights θ<sub>0</sub> remain 100% frozen. Before committing ΔW<sub>k+1</sub>, the Safety-Ladder evaluates gated task accuracy and OOD perplexity: any regression or OOD violation triggers an automatic rollback to ΔW<sub>k</sub>.</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Closed-Loop RSI and Monotone Safety-Ladder"/>
    <div class="caption"><strong>Figure 1.</strong> (01) Exogenous-grounded closed-loop feedback cycle with frozen P<sub>0</sub> and bit-exact modular distillation; (02) Monotone Safety-Ladder Rollback showing live Cycle-3 rollback protecting OOD PPL at +0.151.</div>
  </div>
  {html_table(["#", "Lean 4.36.0 Theorem (Paper4_ClosedLoop_RSI_Proofs.lean)", "Verified Structural / Algebraic Scope (403 lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Structural safety invariants verified in standalone Lean 4.36.0. Proofs govern the gated objective and rollback operator only, not unseen blind generalization.")}

  <h2>3. Empirical Evaluation: Three-Arm × Three-Cycle Controlled Protocol</h2>
  <p>We evaluate three matched arms over 3 cycles on 120 parameterized algorithmic Python problems (<code>Train=60, Gate=20, Blind=40</code>) using frozen <code>Qwen2.5-3B-Instruct</code> on a single RTX 4080 (Table 2, Figure 2). All arms share identical base weights, optimizer hyperparameters, and held-out blind evaluation.</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Three-Arm Empirical Comparison"/>
    <div class="caption"><strong>Figure 2.</strong> (01) Gate accuracy trajectory across Cycles 0–3 (showing Cycle-3 rollback on CL-RSI); (02) Held-out Blind Pass@1 (n=40); (03) OOD perplexity drift (+ΔPPL, lower is better).</div>
  </div>
  {html_table(["Arm (Qwen2.5-3B-Instruct, 3 Cycles)", "Verified Buf", "Final Gate (n=20)", "Final Blind (n=40, 95% CI)", "McNemar vs Base", "Final OOD PPL (Δ)", "Calls", "Detach"], t_main, "<strong>Table 2.</strong> Controlled 3-arm comparison. Closed-Loop RSI matches STaR on n=40 blind Pass@1 while cutting OOD drift by 2.34× and firing live Cycle-3 rollback.")}
  <ul>
    <li><strong>Necessity of Exogenous Grounding</strong>: Arm 1 (unverified self-training) yields no significant blind improvement (<code>42.5% → 45.0%</code>, <code>p=1.0</code>) while suffering <strong>+1.026 OOD PPL collapse</strong>. Both verified arms achieve <strong>+15.0 pp blind Pass@1</strong> (<code>42.5% → 57.5%</code>, McNemar <code>6-0, p=0.03125</code>).</li>
    <li><strong>Pareto Efficiency, OOD Defense &amp; Live Rollback</strong>: Arm 3 (Closed-Loop RSI) acquires more verified training solutions (<code>38/60 vs. 34/60</code>) with fewer verifier calls (<code>357 vs. 373</code>), reaches <code>60.0%</code> Gate (<code>+10.0 pp</code> over STaR; note small <code>n=20</code> gate), automatically triggers <strong>Cycle-3 rollback</strong> (<code>rolled_back=True</code>), and holds OOD drift to <strong>+0.151 PPL</strong> (<code>2.34×</code> lower than STaR's <code>+0.353</code> and <code>6.8×</code> lower than Arm 1's <code>+1.026</code>).</li>
    <li><strong>Honest Blind-Tie Diagnosis &amp; v0.2 4D Roadmap</strong>: On <code>n=40</code> blind tasks, Arm 3 ties Arm 2 (<code>57.5% vs. 57.5%</code>, <code>0.0 pp</code> diff). Because STaR already solved 34/60 easy/medium tasks, closed-loop feedback added only 4 net tasks and discarded repair traces during distillation. In v0.2, we target harder tasks where open-loop Pass@3 ≈ 0%, apply dual distillation of repair traces, and store verified repair episodes in 3D RPER memory (Papers 2–3) for blind-time analogical recall.</li>
  </ul>

  <h2>4. Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.1 Scope &amp; Limitations</strong>: (1) Small split sizes (<code>Train=60, Gate=20, Blind=40</code>); Arm 3 vs. Arm 2 blind difference is <code>0.0 pp</code> (non-significant), and Gate <code>+10 pp</code> (2/20 tasks) is not claimed as blind superiority. (2) Single backbone (<code>Qwen2.5-3B-Instruct</code>) over 3 cycles; scaling to K=5–10 cycles and multi-family models is scheduled for v0.2. (3) Gate 4A–4B tests deterministic f=0 code verification; open-ended dialogue manipulation resistance (Theorem P4-4) and RPER error quarantine (Paper 2) are slated for full 4D integration in v0.2. (4) Lean Theorems P4-1..P4-5 guarantee operator safety invariants only, not blind generalization.
  </div>
  <p><strong>Conclusion</strong>: Exogenous verification is empirically indispensable to prevent OOD model collapse during iterative self-training, and combining closed-loop feedback with a monotone safety-ladder rollback delivers a clean Pareto gain in verifier efficiency and OOD stability with live rollback protection and bit-exact module detachment.</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def build_ja_html(d):
    fig1_b64, fig2_b64 = b64(FIG1), b64(FIG2)
    t_main, t_lean = build_tables(d)
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>外界検証つき閉ループ自己改良と単調安全ロールバック (Paper 4 v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback</h1>
    <div class="subtitle">シリーズ第 4 論文（v0.1 プレプリント）：外界検証つき閉ループ自己改良と単調安全ロールバックによるモデル崩壊防御</div>
    <div class="meta">Preprint v0.1 · 凍結 Qwen2.5-3B-Instruct · Paper 1–3 続編 · 独立 Lean 4.36.0（Theorems P4-1..P4-5, 403 行, 0 sorry）</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>言語モデルの反復的自己改良（RSI）は自律的な能力向上を目指す一方、検証なしの自己生成データ学習は急速なモデル崩壊と分布外（OOD）劣化を引き起こす。本稿では、人間の誤り修正過程（<code>Input_n + Output_(n−1) → Output_n</code>）を定式化した<strong>外界検証つき閉ループ RSI</strong> と <strong>単調安全ロールバック（Safety Ladder）</strong> を 100% 凍結バックボーン上のモジュラー適応として構築し、5 件の構造安全定理を独立 Lean 4.36.0（<code>Paper4_ClosedLoop_RSI_Proofs.lean</code>, 403 行, 0 sorry, Mathlib 非依存）で機械検証した。120 問のアルゴリズム課題（<code>Train=60, Gate=20, Blind=40</code>, <code>Qwen2.5-3B-Instruct</code>）での 3 アーム × 3 サイクル統制実験の結果、(1) <strong>無検証自己学習（Arm 1）</strong>は盲検精度を有意改善できない（<code>42.5% → 45.0%</code>, McNemar <code>p=1.0</code>）まま <strong>+1.026 OOD PPL 崩壊</strong>を起こしたのに対し、(2) 外界検証つき 2 アームは盲検 Pass@1 を <strong>+15.0 pp</strong>（<code>42.5% → 57.5%</code>, Wilson 95% CI <code>[42.2%, 71.5%]</code>, McNemar <code>6-0, p=0.03125</code>）有意改善し、(3) <strong>閉ループ RSI（Arm 3）</strong>は同予算 Open-Loop STaR（Arm 2）と同点の盲検到達点（<code>57.5% vs 57.5%</code>）を、<strong>より少ない検証回数（357 vs 373）・より高い検証済み獲得数（38/60 vs 34/60）・2.34 倍低い OOD 劣化（+0.151 vs +0.353 PPL）</strong>で達成し、<strong>Cycle 3 での実ロールバック自動発火</strong>と <strong>0.0 ビット厳密脱着</strong>を実証した。盲検精度自体で STaR を引き離すための難問帯拡充と 3D RPER 修復エピソード統合は v0.2 課題として明示する。</p>
  </div>

  <h2>1. 序論：自己学習崩壊の壁と閉ループ外界検証</h2>
  <p>無検証の自己生成データによる反復学習はモデル崩壊を引き起こす [5]。Open-Loop の STaR [4] は検証フィルタで崩壊を抑えるが各試行が独立であり、基盤モデルの単発受理率が低い難問では有限 N 容量壁（Paper 1 [1]）に突き当たる。本稿は外界エラー信号を次ターンへ還流する閉ループ <code>Input_n + Output_(n−1) → Output_n</code> と単調安全ロールバックを統合し、崩壊しない自己改良の最小実証を行う。</p>

  <h2>2. アーキテクチャと Lean 4.36.0 構造安全定理（P4-1..P4-5）</h2>
  <p>Figure 1 に閉ループと安全ロールバックの構成を示す。各サイクル k で最大 T=3 ターンのエラー還流修復を行い、隠れテスト通過例のみでモジュラーアダプタ ΔW<sub>k+1</sub> を蒸留する。コミット前に関門精度と OOD PPL を検査し、退行や閾値超過があれば自動的に ΔW<sub>k</sub> へロールバックする。</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Closed-Loop RSI"/>
    <div class="caption"><strong>Figure 1.</strong> (01) 外界検証つき閉ループ修復と凍結基盤上のモジュラー蒸留、(02) 単調安全ロールバック（Cycle 3 で実発火し OOD 劣化を +0.151 PPL に抑制）。</div>
  </div>
  {html_table(["#", "Lean 4.36.0 定理 (Paper4_ClosedLoop_RSI_Proofs.lean)", "検証済み構造安全範囲（403 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> Lean 4.36.0 構造安全定理。関門目的とロールバック演算子の不変量のみを保証し、未見盲検汎化は実測で評価する。")}

  <h2>3. 実測評価（3 アーム × 3 サイクル統制実験）</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Three-Arm Results"/>
    <div class="caption"><strong>Figure 2.</strong> (01) サイクル別 Gate 精度（n=20）、(02) 盲検 Pass@1（n=40）、(03) OOD PPL 劣化幅（低いほど安全）。</div>
  </div>
  {html_table(["アーム (Qwen2.5-3B-Instruct, 3 サイクル)", "検証済Buf", "最終Gate (n=20)", "最終Blind (n=40, 95% CI)", "McNemar vs Base", "最終OOD PPL (Δ)", "検証回数", "脱着差分"], t_main, "<strong>Table 2.</strong> 3 アーム統制比較。閉ループ RSI は STaR と同等の盲検精度を 2.34 倍低い OOD 劣化と少ない検証回数で達成。")}
  <ul>
    <li><strong>外界検証の必然性</strong>：無検証 Arm 1 は盲検無改善（<code>p=1.0</code>）のまま OOD PPL が <strong>+1.026 崩壊</strong>。検証つき 2 アームはいずれも盲検 <strong>+15.0 pp（p=0.03125）</strong> を達成。</li>
    <li><strong>パレート優位と実ロールバック発火</strong>：Arm 3 は STaR と同点の盲検精度（<code>57.5%</code>）を、少ない検証回数（<code>357 vs 373</code>）・高いバッファ獲得（<code>38/60 vs 34/60</code>）・<strong>2.34 倍低い OOD 劣化（+0.151 vs +0.353）</strong>で達成し、Cycle 3 の実ロールバックが過学習更新を自動防御した。</li>
    <li><strong>盲検同点の誠実分析と v0.2 の 4D 統合</strong>：<code>n=40</code> 盲検では Arm 2 との差は <code>0.0 pp</code>。v0.2 では開ループ Pass@3≈0% の難問帯拡充と、修復エピソードの二重蒸留＋3D RPER（Paper 2/3）蓄積による盲検類推検索で 4D 統合を完結させる。</li>
  </ul>

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>v0.1 の明示的限界</strong>：(1) 小標本（Train=60, Gate=20, Blind=40）であり Arm 2 対 Arm 3 の盲検差は 0.0 pp（Gate +10 pp は盲検優位として主張しない）。(2) 単一モデル（Qwen2.5-3B-Instruct）・3 サイクルであり、多系列・5〜10 サイクルは v0.2 課題。(3) 本実証は f=0 決定的コード検証領域であり、開放対話の操作耐性（P4-4）と RPER 誤記憶隔離の結合は v0.2 で完結する。(4) Lean 証明は演算子の構造不変量のみを保証する。
  </div>
  <p><strong>結論</strong>：反復的自己改良におけるモデル崩壊の防御には外界検証が不可欠であり、閉ループ誤差還流と単調安全ロールバックの組み合わせは、少ない検証コストと 2.34 倍低い OOD 劣化で安全な自己改良を実現する。</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def render(html_str: str, pdf_path: Path):
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p4_v01.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", hp.as_uri()], check=True)
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(p.get_text() for p in doc)
    n = len(doc)
    doc.close()
    hits = {k: len(re.findall(pat, txt, re.I)) for k, pat in [("combu", r"combu"), ("mitsuse", r"mitsuse"), ("taimatsu", r"taimatsu"), ("deltastream", r"deltastream"), ("shinto", r"shinto|buddhis|daimon"), ("astra", r"\bastra\b"), ("fable", r"\bfable\b"), ("carbon", r"\bcarbon\b")]}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB, {n}p) | AUDIT={hits}")
    assert all(v == 0 for v in hits.values()), f"Audit failed: {hits}"


def main():
    d = load_data()
    render(build_en_html(d), DOCS_DIR / "Paper4_ClosedLoop_RSI_v0_1_en.pdf")
    render(build_ja_html(d), DOCS_DIR / "Paper4_ClosedLoop_RSI_v0_1.pdf")


if __name__ == "__main__":
    main()
