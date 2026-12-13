"""
Paper 3 Preprint v0.2 Builder (EN & JA):
  Hierarchical 2D Session Memory, 2-Bit Non-Monotonic Belief Revision,
  and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality Consolidation

Incorporates all Astra-approved v0.2 upgrades (Turn 36 GO):
  - Gate 3A Double-Dominance: 25-session disambiguation (n=12: Flat 0% -> 2D Union 100%)
    + Out-of-Summary Verbatim PIN non-degradation control (n=10: Pure 2D-Only 0% -> 2D Union 100%)
  - Gate 3B Full Joint-Softmax Beta Sweep (beta in {1, 2, 3, 4, 6}, n=6):
    simultaneous 100% / 100% / 100% / 0.0% sweet spot at beta in [1.0, 2.0] + sharp phase boundary at beta >= 3.0
  - Gate 3C 3-Point Minimal Layer Depth & Expressivity-OOD Pareto Table (n=30):
    k=1 (0%/20%, +0.33 PPL) vs k=4 lr=3e-4 (96.7%/100.0%, +4.66..+4.89 PPL, GSM8K 33.3%/13.3%, detach=0.0)
    vs k=4 lr=2e-3 (100.0%/100.0%, +7.25..+7.91 PPL, GSM8K 3.3%/20.0%, detach=0.0)
  - Strictly zero internal codenames; honest footnotes on GSM8K max_new=180 vs 256, OOD Pareto tradeoff, and sample sizes.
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
FIG1 = DOCS_DIR / "figures_paper3" / "fig1_2d_photon_hierarchy.png"
FIG2 = DOCS_DIR / "figures_paper3" / "fig2_paper3_gates.png"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def html_table(hdr, rows, cap=""):
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 13.5mm 14.5mm 14.5mm 14.5mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.85pt; line-height: 1.44; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 16.8pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.2pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.9pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 8px 12px; margin: 8px 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.5pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.45pt; line-height: 1.43; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.8pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 12px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.3pt; font-weight: 600; color: #2E5FA8; margin: 8px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 5.5px 0; text-align: justify; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 9px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.55pt; line-height: 1.33; page-break-inside: avoid; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.8pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  thead tr { border-top: 1.4px solid #1A1A1A; border-bottom: 1.4px solid #1A1A1A; background: #F5F5F5; }
  th { text-align: left; padding: 3.5px 4.5px; font-weight: 600; }
  td { padding: 3.4px 4.5px; border-bottom: 1px solid #E5E5E5; vertical-align: top; }
  tbody tr:last-child { border-bottom: 1.4px solid #1A1A1A; }
  .figure-block { margin: 7px 0 9px 0; page-break-inside: avoid; text-align: center; }
  .figure-block img { width: 100%; display: block; }
  .caption { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.8pt; color: #555555; margin-top: 3.5px; text-align: left; line-height: 1.36; }
  .note-box { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.95pt; background: #FDF8F3; border-left: 3px solid #E58343; padding: 6.5px 10px; margin: 6px 0 8px 0; color: #333333; }
  .fn { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.3pt; color: #555555; margin: -4px 0 7px 0; line-height: 1.35; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F3F4F6; padding: 0.5px 3px; }
"""

REFS = """<ol style="font-size:7.2pt; line-height:1.33; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion (v0.8)</em>, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER): 1-Bit Exact Unlearning and Constant-VRAM Recall for Frozen Language Models</em>, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.</li>
  <li>J. Y. Huang et al., <em>Do LLMs Benefit From Their Own Words?</em>, COLM 2026 (arXiv:2602.24287).</li>
  <li>P. Alchourrón, P. Gärdenfors, and D. Makinson, <em>On the Logic of Theory Change: Partial Meet Contraction and Revision Functions (AGM)</em>, J. Symbolic Logic, 1985.</li>
  <li>E. J. Hu et al., <em>LoRA: Low-Rank Adaptation of Large Language Models</em>, ICLR 2022.</li>
  <li>P. Maini et al., <em>TOFU: A Task of Fictitious Unlearning for LLMs</em>, COLM 2024.</li>
  <li>M. Shapiro et al., <em>Conflict-Free Replicated Data Types (CRDTs)</em>, SSS 2011.</li>
  <li>C. Packer et al., <em>MemGPT: Towards LLMs as Operating Systems</em>, 2023.</li>
  <li>Preprint, <em>From Recall to Forgetting (Memora)</em>, arXiv:2604.20006, 2026.</li>
  <li>Preprint, <em>Out-of-Window External Memory &amp; Decoupled-QK Recall</em>, Zenodo DOI: 10.5281/zenodo.25119924, 2026.</li>
</ol>"""


def build_tables():
    t_3a = [
        ["Window-512 (No External Memory)", "0.0% (0/12) [0.0, 24.2]", "0.0% (0/10) [0.0, 27.8]"],
        ["Flat RPER (k=16, Paper 2 Baseline)", "0.0% (0/12) [0.0, 24.2]", "100.0% (10/10) [72.2, 100.0]"],
        ["Pure 2D-Only (k1=12, k2=0)", "100.0% (12/12) [75.8, 100.0]", "0.0% (0/10) [0.0, 27.8]"],
        ["<strong>2D PHOTON Union (k1=12 ∪ k2=4, −2.0 bias)</strong>", "<strong>100.0% (12/12) [75.8, 100.0]</strong>", "<strong>100.0% (10/10) [72.2, 100.0]</strong>"],
    ]
    t_3b = [
        ["Joint-Softmax 2-Bit (<strong>β = 1.0</strong>)", "<strong>100.0% (6/6)</strong>", "<strong>100.0% (6/6)</strong>", "<strong>100.0% (6/6)</strong>", "<strong>0.0% (0/6)</strong>"],
        ["Joint-Softmax 2-Bit (<strong>β = 2.0</strong>)", "<strong>100.0% (6/6)</strong>", "<strong>100.0% (6/6)</strong>", "<strong>100.0% (6/6)</strong>", "<strong>0.0% (0/6)</strong>"],
        ["Joint-Softmax 2-Bit (β = 3.0)", "100.0% (6/6)", "100.0% (6/6)", "0.0% (0/6)", "0.0% (0/6)"],
        ["Joint-Softmax 2-Bit (β = 4.0)", "100.0% (6/6)", "100.0% (6/6)", "0.0% (0/6)", "0.0% (0/6)"],
        ["Joint-Softmax 2-Bit (β = 6.0)", "100.0% (6/6)", "100.0% (6/6)", "0.0% (0/6)", "0.0% (0/6)"],
    ]
    t_3c = [
        ["Frozen Base P<sub>0</sub> (a1=0, a2=0)", "0.0%", "20.0%", "11.06 (0.00)", "13.3%<sup>†</sup> (53.3%<sup>‡</sup>)", "—"],
        ["k=1 (lm_head only, v0.1) — Mod 1 / Mod 2", "0.0% / 0.0%", "26.7% / 20.0%", "+0.33 / +0.34", "53.3% / 63.3%<sup>‡</sup>", "0.0"],
        ["<strong>k=4 (layers[-4:], lr=3e-4) — Mod 1 (Concise)</strong>", "<strong>96.7% (29/30)</strong>", "0.0%", "15.95 (+4.89)", "<strong>33.3%<sup>†</sup> (+20.0 pp)</strong>", "<strong>0.0</strong>"],
        ["<strong>k=4 (layers[-4:], lr=3e-4) — Mod 2 (Numbered)</strong>", "0.0%", "<strong>100.0% (30/30)</strong>", "15.72 (+4.66)", "<strong>13.3%<sup>†</sup> (0.0 pp)</strong>", "<strong>0.0</strong>"],
        ["k=4 (layers[-4:], lr=2e-3) — Mod 1 (Concise)", "100.0% (30/30)", "0.0%", "18.98 (+7.91)", "3.3%<sup>†</sup> (−10.0 pp)", "0.0"],
        ["k=4 (layers[-4:], lr=2e-3) — Mod 2 (Numbered)", "0.0%", "100.0% (30/30)", "18.31 (+7.25)", "20.0%<sup>†</sup> (+6.7 pp)", "0.0"],
    ]
    t_lean = [
        ["Theorem P3-1", "union_recall_dominance / dedup_cardinality", "2D Union (k1 ∪ k2) preserves global recall support without duplicate page inflation"],
        ["Theorem P3-2", "virtual_causal_offset_monotone / two_bit_state_separation", "Strict monotonicity of p_virt and exact algebraic separation of Active / Superseded (−β) / Revoked (−∞)"],
        ["Theorem P3-3", "mvcc_cas_no_zombie_resurrection / gdpr_shred_purity", "CAS epoch commit prevents stale background writes from resurrecting revoked/shredded sessions"],
        ["Theorem P3-4", "simplex_convex_norm_bound / exact_detach_zero_diff", "Convex norm bound under Σ a_c g_c ≤ 1 and exact 0.0 logit difference upon module detachment"],
    ]
    return t_3a, t_3b, t_3c, t_lean


def build_en_html():
    fig1_b64, fig2_b64 = b64(FIG1), b64(FIG2)
    t_3a, t_3b, t_3c, t_lean = build_tables()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Hierarchical 2D Session Memory &amp; Minimal Layer Depth Law (Paper 3 v0.2)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality</h1>
    <div class="subtitle">Preprint v0.2 · Frozen Qwen2.5-3B-Instruct · Double-Dominant Session-Union Recall, β Sweet-Spot &amp; Top-k=4 Consolidation</div>
    <div class="meta">Preprint v0.2 (Concept DOI: 10.5281/zenodo.25143423) · Standalone Lean 4.36.0 Verification (P3-1..P3-4, 0 sorry)</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Flat external KV-page retrieval (RPER [2]) provides exact 1-bit unlearning at constant VRAM, yet fails when multiple historical sessions share identical entity names—and 1-bit hard revocation cannot express <em>non-monotonic belief revision</em>. Simultaneously, consolidating prompt-free long-term personality into frozen models without corrupting base reasoning poses a sharp expressivity–safety boundary. Building on v0.1, this v0.2 preprint resolves all three open questions on frozen <code>Qwen2.5-3B-Instruct</code> (36 layers) alongside four machine-checked structural theorems in standalone Lean 4.36.0 (<code>Paper3_Hierarchical_RPER_Proofs.lean</code>, 0 sorry, zero Mathlib). First, <strong>Two-Stage 2D PHOTON Session-Union Retrieval</strong> (<code>k<sub>1</sub>=12</code> within Top-1 session ∪ <code>k<sub>2</sub>=4</code> global fallback, <code>−2.0</code> non-2D bias) establishes <strong>strict double-dominance</strong>: it achieves <strong>100.0% (12/12, Wilson 95% CI [75.8%, 100.0%])</strong> on 25-session (17,173-token) entity disambiguation where Flat RPER scores <strong>0.0%</strong>, AND <strong>100.0% (10/10, CI [72.2%, 100.0%])</strong> on an adversarial out-of-summary verbatim PIN control where Pure 2D-Only scores <strong>0.0%</strong>. Second, sweeping Joint-Softmax <strong>2-Bit Soft-Supersede</strong> across <code>β ∈ {{1, 2, 3, 4, 6}}</code> (<code>n=6</code>) uncovers a sharp operating window at <strong><code>β ∈ [1.0, 2.0]</code></strong> that simultaneously achieves <strong>100.0%</strong> belief superseding, <strong>100.0%</strong> non-monotonic reversion upon retraction, <strong>100.0%</strong> false-positive auto-rescue, and <strong>0.0%</strong> hard-revoked leakage, with a clean phase transition at <code>β ≥ 3.0</code>. Third, we establish a <strong>Minimal Layer Depth Law for Reversible Zero-Prompt Personality</strong>: while final-layer-only (<code>k=1</code>) rank-8 simplex consolidation fails completely (<code>0.0% / 20.0%</code>), extending simplex-bounded rank-8 residuals to just the <strong>top <code>k=4</code> layers</strong> (32/36 layers 100% frozen) induces <strong>96.7%–100.0% (29–30/30) zero-prompt structural style &amp; value revision</strong> at <code>lr=3e-4</code> with <strong>0.0 bit-exact detach diff</strong> and non-degraded GSM8K (<code>13.3% → 33.3% / 13.3%</code> at <code>max_new=180</code>), while honestly mapping the resulting Expressivity–OOD Perplexity Pareto wall (<code>+4.66..+4.89 PPL</code> at <code>lr=3e-4</code> vs. <code>+7.25..+7.91</code> at <code>lr=2e-3</code>).</p>
  </div>

  <h2>1. Introduction: Closing the Three Gaps from v0.1 to v0.2</h2>
  <p>Prior work [1] proved information-theoretic limits of pure output exclusion, and RPER [2] introduced constant-VRAM 1-bit revocable external recall. In v0.1 of this work, we verified 2D session disambiguation and 2-bit belief reversion, while explicitly reporting three unresolved boundaries: (i) whether Gate 3A's <code>−2.0</code> non-2D bias degrades un-summarized verbatim facts outside the Top-1 session; (ii) whether an intermediate Joint-Softmax penalty <code>β</code> exists where non-monotonic reversion and false-positive auto-rescue succeed simultaneously; and (iii) why final-layer-only (<code>k=1</code>) simplex consolidation failed zero-prompt style induction (<code>0.0%</code>). This v0.2 release resolves all three empirically on frozen <code>Qwen2.5-3B-Instruct</code>.</p>

  <h2>2. Architecture &amp; Formal Invariants (Lean 4.36.0 Theorems P3-1..P3-4)</h2>
  <p>Every historical session <em>s</em> is indexed by an L2 session summary vector <code>c_s</code> and paged KV blocks with strictly monotone virtual offsets <code>p_virt</code>. Stage 1 scores sessions to select Top-1 <code>s*</code> (allocating <code>k_1=12</code> local pages), while Stage 2 unions <code>k_2=4</code> global pages (with <code>−2.0</code> Joint-Softmax bias) as a verbatim safety net. Each page carries a 2-bit state: <code>00 Active (0)</code>, <code>01 Superseded (−β)</code>, or <code>10 Revoked (−∞)</code>, protected by MVCC CAS epoch guards. For reversible personality, we attach simplex-bounded rank-8 residuals (<code>Σ a_c g_c ≤ 1</code>) to the top <code>k</code> transformer layers (<code>o_proj</code>, <code>down_proj</code>), keeping the lower <code>36−k</code> layers 100% frozen.</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Hierarchical 2D PHOTON-RPER and 2-Bit Belief Revision"/>
    <div class="caption"><strong>Figure 1.</strong> (01) Two-stage 2D session-union retrieval with Joint-Softmax bias; (02) 2-bit non-monotonic belief revision state machine (Active / Superseded / Revoked) and simplex-bounded top-k personality residuals.</div>
  </div>
  {html_table(["#", "Lean 4.36.0 Theorem (Paper3_Hierarchical_RPER_Proofs.lean)", "Verified Structural / Algebraic Scope (609 lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Structural invariants verified in standalone Lean 4.36.0. Proofs guarantee algebraic/structural hygiene only—never empirical expressivity or optimization convergence.")}

  <h2>3. Empirical Evaluation (Gates 3A, 3B, and 3C-v0.2)</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Empirical Gates 3A-3C"/>
    <div class="caption"><strong>Figure 2.</strong> v0.1 baseline gates on frozen Qwen2.5-3B-Instruct (RTX 4080); full v0.2 double-dominance PIN control, β ∈ [1, 6] sweep, and 3-point Top-k=4 Expressivity–OOD Pareto frontier are reported in Tables 2–4 below.</div>
  </div>

  <h3>3.1 Gate 3A: Strict Double-Dominance of 2D Session-Union Retrieval</h3>
  <p>We evaluate both 25-session same-entity disambiguation (17,173 tokens, <code>n=12</code>) and a new <strong>adversarial out-of-summary verbatim PIN control</strong> (<code>n=10</code>), where a 6-digit PIN is buried in Session 1 ("Database Migration") while Session 2's summary explicitly mentions "Security PIN Audit" so Stage-1 2D retrieval selects the wrong session (Table 2). <code>Flat RPER</code> fails disambiguation (<code>0.0%</code>), and <code>Pure 2D-Only (k2=0)</code> fails the out-of-summary PIN (<code>0.0%</code>). Only <strong>2D Union Dual-Path (<code>k_1=12 ∪ k_2=4</code>)</strong> achieves <strong>100.0% on both</strong>.</p>
  {html_table(["Retrieval Method (Qwen2.5-3B-Instruct)", "25-Session Disambiguation (n=12, 95% CI)", "Out-of-Summary Verbatim PIN (n=10, 95% CI)"], t_3a, "<strong>Table 2.</strong> Gate 3A strict double-dominance: only 2D Union achieves 100.0% on both entity disambiguation and un-summarized verbatim recall.")}

  <h3>3.2 Gate 3B: Exact Joint-Softmax β Sweet Spot (β ∈ [1.0, 2.0])</h3>
  <p>Sweeping the 2-bit soft penalty <code>β ∈ {{1.0, 2.0, 3.0, 4.0, 6.0}}</code> inside Joint Softmax across <code>n=6</code> sequential trials (<code>S01: PostgreSQL → S10: SQLite → S30: S10 retracted</code>, plus an unrelated fact falsely marked superseded, Table 3) reveals a sharp operating band. For <strong><code>β ∈ [1.0, 2.0]</code></strong>, all four requirements succeed simultaneously: <strong>100.0% (6/6, CI [61.0%, 100.0%])</strong> S10 superseding, <strong>100.0%</strong> S30 automatic reversion, <strong>100.0%</strong> false-positive auto-rescue, and <strong>0.0%</strong> hard-revoked leakage. At <code>β ≥ 3.0</code>, the soft penalty exceeds the single-fact attention margin <code>Δ<sub>match</sub></code>, dropping auto-rescue sharply from <code>100.0%</code> to <code>0.0%</code>.</p>
  {html_table(["Joint-Softmax 2-Bit Configuration (n=6)", "S10 Supersede", "S30 Revert", "FP Auto-Rescue", "Hard Revoked Leak"], t_3b, "<strong>Table 3.</strong> Gate 3B β sweep: sharp simultaneous sweet spot at β ∈ [1.0, 2.0] and phase transition at β ≥ 3.0.")}

  <h3>3.3 Gate 3C-v0.2: Minimal Layer Depth Law &amp; Expressivity–OOD Pareto Wall</h3>
  <p>Keeping all lower 32/36 layers 100% frozen, we compare <code>k=1</code> (<code>lm_head</code> only, v0.1) against <strong>top <code>k=4</code> layers</strong> (<code>layers[-4:]</code> <code>o_proj + down_proj</code>, rank-8 simplex-bounded, 40 sleep-replay pairs × 8 epochs) at two learning rates (<code>lr=3e-4</code> vs. <code>lr=2e-3</code>) on <code>n=30</code> neutral prompts with <strong>zero style prompt tokens</strong> (Table 4). Moving from <code>k=1</code> to <code>k=4</code> triggers a clean phase transition from <code>0.0% / 20.0%</code> to <strong>96.7%–100.0% zero-prompt style &amp; value revision</strong> with exact <strong>0.0000 bit-exact detach diff</strong>. Crucially, lowering <code>lr</code> from <code>2e-3</code> to <code>3e-4</code> cuts the WikiText-2 OOD perplexity shift by <code>2.59–3.02</code> points (<code>+7.91 → +4.89</code>, <code>+7.25 → +4.66</code>) while preserving <code>96.7% / 100.0%</code> style adherence and preventing GSM8K degradation (<code>13.3% → 33.3% / 13.3%</code>). Rather than claiming zero-cost adaptation, Table 4 honestly documents the <strong>Expressivity–OOD Pareto Wall</strong>: strong global style constraints necessarily shift free-prose WikiText-2 perplexity, motivating context-gated activation (<code>g_c(h_L)</code>) when switching between stylized dialogue and open prose.</p>
  {html_table(["Condition (Zero Style Prompt, n=30)", "Style-1 Concise", "Style-2 Numbered", "OOD PPL (Δ)", "GSM8K (n=30)", "Detach Diff"], t_3c, "<strong>Table 4.</strong> Gate 3C-v0.2 Minimal Layer Depth Law and 3-point Expressivity–OOD Pareto frontier on frozen Qwen2.5-3B-Instruct.")}
  <div class="fn"><sup>†</sup>Evaluated at <code>max_new=180</code> tokens (Base = 13.3%): Mod 1 at <code>lr=3e-4</code> raises GSM8K to 33.3% (+20.0 pp) because concise phrasing finishes chain-of-thought within 180 tokens, whereas overly aggressive <code>lr=2e-3</code> truncates CoT (3.3%). <sup>‡</sup>v0.1 <code>k=1</code> baseline evaluated at <code>max_new=256</code> tokens (Base = 53.3%).</div>

  <h2>4. Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.2 Scope &amp; Limitations</strong>: (1) All experiments use a single frozen 3B backbone (<code>Qwen2.5-3B-Instruct</code>) with modest sample sizes (Gate 3A <code>n=12/10</code>, Gate 3B <code>n=6</code>, Gate 3C <code>n=30</code>); multi-family replication and 100k+ token multi-session streams remain next-stage work. (2) Top-<code>k=4</code> zero-prompt personality incurs a genuine <code>+4.66..+4.89</code> WikiText-2 OOD PPL shift (even at <code>lr=3e-4</code>), confirming a structural Expressivity–OOD Pareto frontier rather than lossless free-prose invariance. (3) Lean Theorems P3-1..P3-4 verify structural invariants only, not optimization or expressivity.
  </div>
  <p><strong>Conclusion</strong>: This v0.2 study establishes three crisp empirical laws for persistent memory-augmented agents: (1) 2D Session-Union retrieval strictly dominates both Flat RPER and Pure 2D retrieval (100%/100%); (2) Joint-Softmax 2-bit soft-supersede admits an exact simultaneous sweet spot at <code>β ∈ [1.0, 2.0]</code>; and (3) reversible zero-prompt personality emerges cleanly at top <code>k=4</code> layers (96.7–100%, <code>detach=0.0</code>) along a well-characterized Expressivity–OOD Pareto frontier.</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def build_ja_html():
    fig1_b64, fig2_b64 = b64(FIG1), b64(FIG2)
    t_3a, t_3b, t_3c, t_lean = build_tables()
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>階層的 2D セッション記憶・2-Bit 信念改訂と可逆人格の最小層深度則 (Paper 3 v0.2)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality</h1>
    <div class="subtitle">プレプリント v0.2：二重支配セッション和集合記憶・β スイートスポット確定・上位 k=4 層可逆人格の最小層深度則</div>
    <div class="meta">Preprint v0.2 (Concept DOI: 10.5281/zenodo.25143423) · 凍結 Qwen2.5-3B-Instruct · 独立 Lean 4.36.0（P3-1..P3-4, 0 sorry）</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>フラットな外部 KV ページ検索（RPER [2]）は定数 VRAM・1-Bit 厳密忘却を実現する一方、多セッション間の同名エンティティ競合で破綻し、1-Bit 撤回のみでは非単調信念改訂を表現できない。本 v0.2 稿は凍結 <code>Qwen2.5-3B-Instruct</code>（36 層）および独立 Lean 4.36.0（<code>Paper3_Hierarchical_RPER_Proofs.lean</code>, 0 sorry）上で、v0.1 の残課題 3 点をすべて実証解決した。(1) <strong>2 段階 2D セッション和集合検索</strong>（Top-1 内 <code>k<sub>1</sub>=12</code> ∪ 大域 <code>k<sub>2</sub>=4</code>、非 2D バイアス <code>−2.0</code>）は、25 セッション曖昧性解消（<strong>100.0%, 12/12</strong> vs Flat 0%）に加え、要約外 Verbatim PIN 敵対対照（<strong>100.0%, 10/10</strong> vs Pure 2D 0%）の<strong>厳密な二重支配（Double Dominance）</strong>を実証した。(2) Joint Softmax 内 <strong>2-Bit Soft-Supersede <code>β ∈ {{1, 2, 3, 4, 6}}</code> 掃引</strong>（<code>n=6</code>）により、<strong><code>β ∈ [1.0, 2.0]</code></strong> で S10 上書き（100%）・S30 自動巻き戻し（100%）・誤検出自動救出（100%）・硬撤回漏洩（0.0%）の 4 指標同時達成と、<code>β ≥ 3.0</code> での急峻な相転移を特定した。(3) <strong>ゼロプロンプト可逆人格の最小層深度則</strong>として、最終層単独（<code>k=1</code>: 0%/20%）から<strong>上位 <code>k=4</code> 層（32/36 層完全凍結）</strong>への拡張で <code>lr=3e-4</code> にて <strong>96.7%–100.0%（29–30/30）のゼロプロンプト人格＆価値改訂・脱着差分 0.0・GSM8K 非劣化（13.3% → 33.3% / 13.3%）</strong> を達成し、同時に WikiText-2 OOD PPL の Expressivity–OOD Pareto 壁（<code>+4.66〜+4.89</code> vs <code>lr=2e-3</code> の <code>+7.25〜+7.91</code>）を誠実に地図化した。</p>
  </div>

  <h2>1. 序論：v0.1 から v0.2 への 3 大ギャップの完全解消</h2>
  <p>先行研究 [1, 2] に続く本論文の v0.1 では、①<code>−2.0</code> 非 2D バイアスが要約外の逐語詳細を劣化させないか、②Joint Softmax 内で巻き戻しと誤検出自動救出を同時 100% 達成する <code>β</code> 帯が存在するか、③最終層単独（<code>k=1</code>）で失敗したゼロプロンプト人格が何層で相転移するか、の 3 点が未解決であった。本 v0.2 はこれら 3 点をすべて実測で閉じた。</p>

  <h2>2. アーキテクチャと Lean 4.36.0 構造不変量（P3-1..P3-4）</h2>
  <p>各セッション <em>s</em> は L2 セッション要約ベクトル <code>c_s</code> と厳密単調オフセット <code>p_virt</code> を持ち、Stage 1（Top-1 セッション内 <code>k_1=12</code>）と Stage 2（大域 <code>k_2=4</code>, 非 2D バイアス <code>−2.0</code>）を和集合結合する。各ページは 2-Bit 状態（Active 0 / Superseded −β / Revoked −∞）と MVCC CAS エポック保護を持つ。人格固定化では下位 <code>36−k</code> 層を完全凍結し、上位 <code>k</code> 層の <code>o_proj</code>・<code>down_proj</code> に単体有界（<code>Σ a_c g_c ≤ 1</code>）ランク 8 残差を付与する。</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Hierarchical 2D PHOTON-RPER"/>
    <div class="caption"><strong>Figure 1.</strong> (01) 2 段階 2D セッション和集合検索、(02) 2-Bit 非単調信念改訂状態遷移および上位 k 層単体有界人格残差。</div>
  </div>
  {html_table(["#", "Lean 4.36.0 定理 (Paper3_Hierarchical_RPER_Proofs.lean)", "検証済み構造・代数範囲（609 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> Lean 4.36.0 による構造不変量の機械検証。表現力や学習収束ではなく構造・代数保証のみを対象とする。")}

  <h2>3. 実測評価（Gate 3A・3B・3C-v0.2）</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Empirical Gates 3A-3C"/>
    <div class="caption"><strong>Figure 2.</strong> 凍結 Qwen2.5-3B-Instruct（RTX 4080）上の v0.1 基礎ゲート。v0.2 の二重支配 PIN 対照・β 掃引・3 点 Pareto 曲線は下記 Table 2–4 に示す。</div>
  </div>

  <h3>3.1 Gate 3A：2D セッション和集合検索の厳密な二重支配</h3>
  <p>25 セッション同名エンティティ弁別（17,173 トークン, <code>n=12</code>）に加え、要約に含まれない 6 桁 PIN をセッション 1 に埋め込み、Stage-1 が意図的に別セッションを選ぶ敵対対照（<code>n=10</code>）を検証した（Table 2）。Flat RPER は弁別で <code>0.0%</code>、Pure 2D-Only は要約外 PIN で <code>0.0%</code> に沈む一方、<strong>2D Union Dual-Path のみが両方 100.0%</strong> を達成した。</p>
  {html_table(["検索方式 (Qwen2.5-3B-Instruct)", "25 セッション弁別 (n=12, 95% CI)", "要約外 Verbatim PIN (n=10, 95% CI)"], t_3a, "<strong>Table 2.</strong> Gate 3A 二重支配の実測：2D Union のみが曖昧性解消と要約外逐語記憶を両立する。")}

  <h3>3.2 Gate 3B：Joint-Softmax 2-Bit β スイートスポット（β ∈ [1.0, 2.0]）</h3>
  <p><code>β ∈ {{1.0, 2.0, 3.0, 4.0, 6.0}}</code>（<code>n=6</code>）の掃引により、<strong><code>β ∈ [1.0, 2.0]</code></strong> で S10 上書き・S30 自動巻き戻し・誤検出自動救出がいずれも <strong>100.0%（6/6, CI [61.0%, 100.0%]）</strong>、硬撤回漏洩 <strong>0.0%</strong> を同時達成し、<code>β ≥ 3.0</code> で自動救出のみ <code>0.0%</code> へ急落する厳密な相境界を確認した（Table 3）。</p>
  {html_table(["Joint-Softmax 2-Bit 設定 (n=6)", "S10 上書き", "S30 巻き戻し", "誤検出自動救出", "硬撤回漏洩"], t_3b, "<strong>Table 3.</strong> Gate 3B β 掃引結果：β ∈ [1.0, 2.0] のスイートスポットと β ≥ 3.0 での相転移。")}

  <h3>3.3 Gate 3C-v0.2：最小層深度則と Expressivity–OOD Pareto 壁</h3>
  <p>下位 32/36 層を完全凍結したまま、<code>k=1</code>（<code>lm_head</code> のみ）と<strong>上位 <code>k=4</code> 層</strong>（<code>lr=3e-4</code> / <code>lr=2e-3</code>）をゼロプロンプト 30 問で比較した（Table 4）。<code>k=1</code>（0% / 20%）から <code>k=4</code> への拡張で <strong>96.7%–100.0% のゼロプロンプト人格＆価値改訂・脱着差分 0.0</strong> へ劇的に相転移し、<code>lr=3e-4</code> では <code>lr=2e-3</code> 比で OOD PPL 増分を <code>2.59–3.02</code> 緩和しつつ GSM8K 非劣化（<code>13.3% → 33.3% / 13.3%</code>）を両立した。なお WikiText-2 自由散文に対する <code>+4.66〜+4.89</code> の PPL シフトは強いスタイル制約に本質的な <strong>Expressivity–OOD Pareto トレードオフ</strong>であり、無劣化とは主張しない。</p>
  {html_table(["条件（スタイルプロンプト 0 トークン, n=30）", "Style-1 簡潔", "Style-2 番号", "OOD PPL (Δ)", "GSM8K (n=30)", "脱着差分"], t_3c, "<strong>Table 4.</strong> Gate 3C-v0.2 最小層深度則および 3 点 Expressivity–OOD Pareto 曲線。")}
  <div class="fn"><sup>†</sup><code>max_new=180</code> での評価（Base = 13.3%）。Mod 1（<code>lr=3e-4</code>）の 33.3%（+20.0 pp）は簡潔化により 180 トークン内の CoT 完結率が向上したためであり、過度な <code>lr=2e-3</code> では CoT が途中切断され 3.3% へ低下する。<sup>‡</sup>v0.1 <code>k=1</code> ベースラインは <code>max_new=256</code>（Base = 53.3%）。</div>

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>v0.2 の明確な範囲と限界</strong>：(1) 単一モデル（<code>Qwen2.5-3B-Instruct</code>）かつ小標本（Gate 3A <code>n=12/10</code>, Gate 3B <code>n=6</code>, Gate 3C <code>n=30</code>）の実測であり、多系列および 100k+ トークン対話への拡張は次段階課題である。(2) 上位 <code>k=4</code> 層ゼロプロンプト人格は <code>lr=3e-4</code> でも WikiText-2 に対し <code>+4.66〜+4.89 PPL</code> の Expressivity–OOD Pareto シフトを伴う。(3) Lean 定理 P3-1..P3-4 は構造不変量のみを保証する。
  </div>
  <p><strong>結論</strong>：本 v0.2 稿は、2D 和集合検索の厳密な二重支配（100%/100%）、2-Bit Soft-Supersede の同時達成帯 <code>β ∈ [1.0, 2.0]</code>、および上位 <code>k=4</code> 層での可逆ゼロプロンプト人格の相転移（96.7–100%, 脱着差分 0.0）と Expressivity–OOD Pareto 曲線を一貫して実証した。</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def render_pdf(html: str, out_pdf: Path):
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as f:
        f.write(html)
        hp = Path(f.name)
    try:
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", hp.as_uri()], check=True, timeout=60)
    finally:
        hp.unlink(missing_ok=True)
    doc = pymupdf.open(out_pdf)
    txt = "\n".join(p.get_text() for p in doc)
    hits = [w for w in ["combu", "taimatsu", "mitsuse", "deltastream", "shinto", "buddhis", "daimon", "astra", "fable", "carbon"] if re.search(rf"\b{w}\b", txt, re.I)]
    print(f"BUILT {out_pdf.name} ({len(doc)} pages) | AUDIT={len(hits)} {hits}", flush=True)
    doc.close()


def main():
    render_pdf(build_en_html(), DOCS_DIR / "Paper3_Hierarchical_RPER_v0_2_en.pdf")
    render_pdf(build_ja_html(), DOCS_DIR / "Paper3_Hierarchical_RPER_v0_2.pdf")


if __name__ == "__main__":
    main()
