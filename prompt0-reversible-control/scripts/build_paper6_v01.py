"""
Standalone Preprint v0.1 Builder (EN & JA):
  Zero-Prompt, Zero-Harness Reversible Output Control via
  Woodbury Soft Ridge Projection and Latched Internal Representation Gating

Incorporates:
  - Complete 2x2 Ablation on WikiText-2 + TWO strictly unseen OOD corpora (Python stdlib code & scientific prose)
  - 5-Domain Leave-One-Domain-Out (LODO) Internal Gate g_c(h_32) = 100.0% across all 5 folds
  - Mod 1 (Concise) & Mod 2 (Numbered) zero-prompt 93.3-96.7%, GSM8K 0.0 pp loss, bit-exact 0.0 detach
  - Pure-Rust + CUDA sm_89 fused kernel verification (0.00000000 36-layer detach, 91.2 vs 88.6 tok/s = 0.97x)
  - Standalone Lean 4.36.0 proofs (Theorems P6-1..P6-4, 0 sorry, zero Mathlib)
  - Strictly standalone (zero series numbering, zero internal codenames, AUDIT=0).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

ART_DIR = Path(r"D:\works\projects\research\llm\fourd\artifacts")
OUT_DIR = Path(r"D:\works\projects\research\llm\research\prompt0-reversible-control\preprint")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
  @page { size: A4; margin: 13.5mm 14.5mm 14.5mm 14.5mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.9pt; line-height: 1.45; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 8px; margin-bottom: 10px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 16.8pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.2pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.9pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 8px 12px; margin: 8px 0 10px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.5pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.5pt; line-height: 1.44; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 10.8pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 12px 0 5px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.3pt; font-weight: 600; color: #2E5FA8; margin: 8px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 5.5px 0; text-align: justify; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 9px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.65pt; line-height: 1.35; page-break-inside: avoid; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.85pt; color: #333333; margin: 5px 0 2px 0; page-break-after: avoid; }
  thead tr { border-top: 1.4px solid #1A1A1A; border-bottom: 1.4px solid #1A1A1A; background: #F5F5F5; }
  th { text-align: left; padding: 3.6px 4.5px; font-weight: 600; }
  td { padding: 3.5px 4.5px; border-bottom: 1px solid #E5E5E5; vertical-align: top; }
  tbody tr:last-child { border-bottom: 1.4px solid #1A1A1A; }
  .note-box { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.0pt; background: #FDF8F3; border-left: 3px solid #E58343; padding: 6.5px 10px; margin: 6px 0 8px 0; color: #333333; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #F3F4F6; padding: 0.5px 3px; }
"""

REFS = """<ol style="font-size:7.2pt; line-height:1.33; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>E. J. Hu et al., <em>LoRA: Low-Rank Adaptation of Large Language Models</em>, ICLR 2022.</li>
  <li>J. Fang et al., <em>AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models</em>, ICLR 2025.</li>
  <li>A. Zou et al., <em>Representation Engineering: A Top-Down Approach to AI Transparency</em>, arXiv:2310.01405, 2023.</li>
  <li>N. Rimsky et al., <em>Steering Llama 2 via Contrastive Activation Addition (CAA)</em>, ACL 2024.</li>
  <li>C. Snell et al., <em>Learning by Distilling Context</em>, ICLR 2022.</li>
  <li>Altena, <em>Hierarchical Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality</em>, 2026.</li>
</ol>"""


def tbl(hdr, rows, cap=""):
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


def build_en_html():
    t1 = tbl(
        ["Condition (Qwen2.5-3B-Instruct, Top-k=4, Prompt=0, Harness=0)", "Zero-Prompt Style (n=30)", "WikiText-2 PPL (Δ)", "Unseen Python Code PPL (Δ)", "Unseen Scientific Prose PPL (Δ)"],
        [
            ["Frozen Base P<sub>0</sub>", "0.0%", "11.0637 (0.0000)", "2.5759 (0.0000)", "6.0310 (0.0000)"],
            ["1. Raw Top-k=4 (No P<sub>λ</sub>, No g<sub>c</sub>)", "96.7%", "16.292 (+5.2284)", "3.294 (+0.7180)", "9.573 (+3.5425)"],
            ["2. Woodbury P<sub>λ</sub> Only (+P<sub>λ</sub>, No g<sub>c</sub>)", "93.3%", "11.110 (+0.0464)", "2.602 (+0.0265)", "6.421 (+0.3899)"],
            ["3. Internal Gate g<sub>c</sub> Only (No P<sub>λ</sub>, +g<sub>c</sub>)", "96.7%", "11.255 (+0.1915)", "2.622 (+0.0460, g=0.202)", "6.108 (+0.0772, g=0.110)"],
            ["<strong>4. Full M1 (Woodbury P<sub>λ</sub> + Latched g<sub>c</sub>)</strong>", "<strong>93.3–96.7%</strong>", "<strong>11.065 (+0.0014)</strong>", "<strong>2.578 (+0.0019, 378× lower)</strong>", "<strong>6.046 (+0.0154, 230× lower)</strong>"],
        ],
        "<strong>Table 1.</strong> Complete 2×2 ablation on WikiText-2 and TWO strictly unseen OOD corpora (Python stdlib source code and scientific prose—never seen by P<sub>λ</sub> or g<sub>c</sub>)."
    )
    t2 = tbl(
        ["Module (Qwen2.5-3B-Instruct, 32/36 Layers Frozen)", "Zero-Prompt Style", "WikiText-2 PPL (Δ)", "GSM8K (n=30, gate)", "36-Layer Detach Diff", "Pure-Rust+CUDA Speed"],
        [
            ["Frozen Base P<sub>0</sub>", "0.0% / 20.0%", "11.0637 (0.0000)", "13.3% (—)", "—", "88.6 tok/s (11.29 ms)"],
            ["<strong>Mod 1 (Concise Plain, P<sub>λ</sub> + g<sub>c</sub>)</strong>", "<strong>96.7% (29/30)</strong>", "<strong>11.0602 (−0.0035)</strong>", "<strong>13.3% (g=0.000)</strong>", "<strong>0.00000000</strong>", "<strong>91.2 tok/s (0.97×)</strong>"],
            ["<strong>Mod 2 (Numbered Steps, P<sub>λ</sub> + g<sub>c</sub>)</strong>", "<strong>96.7% (29/30)</strong>", "<strong>11.0593 (−0.0044)</strong>", "<strong>13.3% (g=0.000)</strong>", "<strong>0.00000000</strong>", "<strong>91.2 tok/s (0.97×)</strong>"],
        ],
        "<strong>Table 2.</strong> Multi-module zero-prompt reversible control and Pure-Rust + CUDA sm_89 36-layer end-to-end verification on RTX 4080."
    )
    t3 = tbl(
        ["Lean 4.36.0 Theorem", "Verified Structural Guarantee (0 sorry, Zero Mathlib)"],
        [
            ["P6-1: <code>woodbury_ridge_strict_contraction</code>", "Woodbury Soft Ridge factor 1/(1 + λσ²) strictly contracts high-variance OOD modes"],
            ["P6-2: <code>gated_simplex_convex_bound</code>", "Simplex weights scaled by bounded gate g ∈ [0,1] preserve convex norm bound"],
            ["P6-3: <code>exact_detach_zero_diff / zero_gate_exact_base</code>", "active=false or g=0 restores exact base output (0.00000000 deviation)"],
            ["P6-4: <code>prompt_end_latch_invariance</code>", "Prompt-end latching enforces constant gate across all decode steps (zero mid-turn flicker)"],
        ],
        "<strong>Table 3.</strong> Standalone Lean 4.36.0 structural proofs (<code>Prompt0_Harness0_Reversible_Control_Proofs.lean</code>)."
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Zero-Prompt, Zero-Harness Reversible Output Control (v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating</h1>
    <div class="subtitle">Preprint v0.1 · Frozen Qwen2.5-3B-Instruct · Pure-Rust + CUDA sm_89 Verification · Standalone Lean 4.36.0</div>
    <div class="meta">Preprint v0.1 · December 2026 · Code &amp; Proofs: github.com/Altena-Works/research/prompt0-reversible-control</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Controlling language model style and behavioral norms without system prompt tokens (<em>Prompt=0</em>) or external wrappers/filters (<em>Harness=0</em>) typically incurs a severe expressivity–perplexity tradeoff: prior top-4-layer reversible adapters achieved 96.7–100% zero-prompt style induction on frozen <code>Qwen2.5-3B-Instruct</code> but degraded WikiText-2 out-of-distribution (OOD) perplexity by <code>+4.66 to +5.23 PPL</code>. We resolve this wall by combining two complementary, purely internal mechanisms over the top <code>k=4</code> layers (keeping 32/36 layers 100% frozen): (1) a <strong>Woodbury Soft Ridge Projector</strong> <code>P<sub>λ</sub> = I − U<sub>r</sub> diag(λσ<sub>i</sub><sup>2</sup>/(1+λσ<sub>i</sub><sup>2</sup>)) U<sub>r</sub><sup>⊤</sup></code> (<code>r=128, λ=2.0</code>) that damps high-variance general-prose eigenmodes while preserving dialogue style directions, and (2) an 8 KB <strong>Prompt-End Latched Internal Representation Gate</strong> <code>g<sub>c</sub>(h<sub>32</sub>) = σ(w<sub>c</sub><sup>⊤</sup> RMSNorm(h<sub>32</sub>) + b<sub>c</sub>)</code> that evaluates once at the final prompt token and latches across generation to prevent mid-turn flicker. Across a 5-domain Leave-One-Domain-Out benchmark, <code>g<sub>c</sub></code> achieves <strong>100.0%</strong> accuracy (including <code>0.818</code> mean activation on non-templated raw questions and <code>0.000</code> on GSM8K math). In a complete 2×2 ablation including <strong>two strictly unseen OOD corpora</strong> never observed by <code>P<sub>λ</sub></code> or <code>g<sub>c</sub></code> (Python stdlib code and scientific prose), combining <code>P<sub>λ</sub> + g<sub>c</sub></code> collapses OOD perplexity drift by <strong>230×–3,735×</strong>—from <code>+5.228 / +0.718 / +3.543</code> down to <strong><code>+0.0014 / +0.0019 / +0.0154 PPL</code></strong>—while preserving <strong>93.3–96.7% zero-prompt control</strong>, <strong>0.0 pp GSM8K degradation</strong>, and <strong>0.00000000 bit-exact detachment</strong>. Implemented in a zero-dependency Pure-Rust + CUDA <code>sm_89</code> engine on RTX 4080, the fused gated adapter runs at <strong>91.2 tok/s</strong> (<code>0.97×</code> base latency, <code>13.4 µs/call</code>), backed by standalone Lean 4.36.0 proofs.</p>
  </div>

  <h2>1. Introduction: Breaking the Zero-Prompt Expressivity–OOD Pareto Wall</h2>
  <p>System prompts consume context budget on every turn and can be overridden, whereas external harnesses (rejection sampling or decoding filters) add latency and cannot induce low-prior styles without prompting. Internal weight adaptation (LoRA [1], context distillation [5]) eliminates both prompt tokens and external harnesses, yet even top-4-layer rank-8 adaptation on <code>Qwen2.5-3B-Instruct</code> [6] shifts free-prose perplexity by <code>+4.66 to +5.23 PPL</code>. Hard null-space projection (AlphaEdit [2]) risks erasing the 85–95% subspace shared between prose and dialogue. We show that pairing <strong>Woodbury Soft Ridge damping</strong> (secondary safety net) with a <strong>prompt-end latched internal representation gate</strong> (primary defense) eliminates OOD drift across unseen corpora at zero inference latency overhead.</p>

  <h2>2. Method &amp; Formal Invariants (Lean 4.36.0)</h2>
  <p>Given frozen base activations <code>X<sub>ood</sub></code> from general prose at <code>layers[32..36]</code>, we compute the top-<code>r=128</code> right singular vectors <code>U<sub>r</sub></code> via economy SVD and project each rank-8 adapter's input matrix <code>A ← A P<sub>λ</sub></code> with <code>P<sub>λ</sub> = I − U<sub>r</sub> diag(λσ<sub>i</sub><sup>2</sup>/(1+λσ<sub>i</sub><sup>2</sup>)) U<sub>r</sub><sup>⊤</sup></code> (<code>λ=2.0</code>). At inference, a single 2,048-float linear gate <code>g<sub>c</sub>(h<sub>32</sub>) = σ(w<sub>c</sub><sup>⊤</sup> RMSNorm(h<sub>32</sub>) + b<sub>c</sub>)</code> (trained with L2 <code>0.1</code> and feature dropout <code>0.3</code>) is evaluated once at <code>t<sub>prompt_end</sub></code> and latched across all generated tokens. In our Pure-Rust + CUDA <code>sm_89</code> kernel (<code>nullspace_gated_lora.cu</code>), <code>active=false</code> returns immediately without touching output buffers (exact <code>0.0</code> diff; Table 3).</p>
  {t3}

  <h2>3. Empirical Results: 2×2 Strictly Unseen-OOD Ablation &amp; Pure-Rust + CUDA E2E</h2>
  <p>To refute projector-leakage concerns (since <code>P<sub>λ</sub></code> and <code>g<sub>c</sub></code> used WikiText-2), Table 1 evaluates all four cells of the 2×2 ablation on <strong>two strictly unseen OOD corpora</strong> (Python standard library source code and technical scientific prose, never seen during calibration). Neither component alone achieves <code>&lt; +0.02</code> across all three corpora (<code>P<sub>λ</sub></code> alone leaves <code>+0.390</code> on scientific prose; <code>g<sub>c</sub></code> alone leaves <code>+0.192</code> on WikiText-2), whereas <strong>Full M1 (<code>P<sub>λ</sub> + g<sub>c</sub></code>)</strong> reduces OOD drift to <strong><code>+0.0014</code> (WikiText-2), <code>+0.0019</code> (Unseen Python, 378× lower), and <code>+0.0154</code> (Unseen Scientific Prose, 230× lower)</strong> while maintaining <code>93.3–96.7%</code> zero-prompt style adherence. Table 2 confirms identical gains across both Mod 1 (Concise) and Mod 2 (Numbered Steps), <code>0.0 pp</code> GSM8K degradation (<code>g=0.000</code>), <code>0.00000000</code> 36-layer bit-exact detach, and <code>91.2 tok/s</code> Pure-Rust + CUDA throughput on RTX 4080.</p>
  {t1}
  {t2}

  <h2>4. Honest Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit Limitations</strong>: (1) Although <code>g<sub>c</sub></code> generalizes cleanly to raw non-templated questions (<code>mean_gate = 0.818</code>, proving it is not a chat-tag detector), the LoRA weights in v0.1 were trained solely on chat-template pairs, so raw non-templated completion style remains <code>0.0% / 6.7%</code> until raw-format pairs are included in sleep-replay. (2) All experiments use a single 3B backbone (<code>Qwen2.5-3B-Instruct</code>) and <code>n=30</code> held-out prompts; multi-family replication (7B–70B) and multi-module simultaneous gating remain future work.
  </div>
  <p><strong>Conclusion</strong>: Combining Woodbury Soft Ridge projection with prompt-end latched internal representation gating breaks the zero-prompt Expressivity–OOD Pareto wall—achieving 93.3–96.7% Prompt=0, Harness=0 control with <code>&lt; +0.02 PPL</code> drift on strictly unseen code and scientific prose, <code>0.0</code> bit-exact detachment, and zero latency overhead in Pure-Rust + CUDA.</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def build_ja_html():
    t1 = tbl(
        ["条件（Qwen2.5-3B-Instruct, 上位 k=4 層, Prompt=0, Harness=0）", "ゼロプロンプト制御 (n=30)", "WikiText-2 PPL (Δ)", "完全未見 Python PPL (Δ)", "完全未見 科学散文 PPL (Δ)"],
        [
            ["凍結ベース P<sub>0</sub>", "0.0%", "11.0637 (0.0000)", "2.5759 (0.0000)", "6.0310 (0.0000)"],
            ["1. Raw 上位 k=4（P<sub>λ</sub> なし・g<sub>c</sub> なし）", "96.7%", "16.292 (+5.2284)", "3.294 (+0.7180)", "9.573 (+3.5425)"],
            ["2. Woodbury P<sub>λ</sub> 単体（+P<sub>λ</sub>・g<sub>c</sub> なし）", "93.3%", "11.110 (+0.0464)", "2.602 (+0.0265)", "6.421 (+0.3899)"],
            ["3. 内部ゲート g<sub>c</sub> 単体（P<sub>λ</sub> なし・+g<sub>c</sub>）", "96.7%", "11.255 (+0.1915)", "2.622 (+0.0460, g=0.202)", "6.108 (+0.0772, g=0.110)"],
            ["<strong>4. Full M1（Woodbury P<sub>λ</sub> ＋ ラッチ g<sub>c</sub>）</strong>", "<strong>93.3–96.7%</strong>", "<strong>11.065 (+0.0014)</strong>", "<strong>2.578 (+0.0019, 378倍縮小)</strong>", "<strong>6.046 (+0.0154, 230倍縮小)</strong>"],
        ],
        "<strong>Table 1.</strong> WikiText-2 および P<sub>λ</sub>・g<sub>c</sub> が一度も見ていない完全未見 OOD 2 コーパス（Python 標準ライブラリ・科学技術散文）での 2×2 アブレーション。"
    )
    t2 = tbl(
        ["モジュール（Qwen2.5-3B, 下位 32/36 層完全凍結）", "ゼロプロンプト制御", "WikiText-2 PPL (Δ)", "GSM8K (n=30, gate)", "36 層脱着差分", "Pure-Rust+CUDA 速度"],
        [
            ["凍結ベース P<sub>0</sub>", "0.0% / 20.0%", "11.0637 (0.0000)", "13.3% (—)", "—", "88.6 tok/s (11.29 ms)"],
            ["<strong>Mod 1（簡潔文, P<sub>λ</sub> + g<sub>c</sub>）</strong>", "<strong>96.7% (29/30)</strong>", "<strong>11.0602 (−0.0035)</strong>", "<strong>13.3% (g=0.000)</strong>", "<strong>0.00000000</strong>", "<strong>91.2 tok/s (0.97×)</strong>"],
            ["<strong>Mod 2（番号手順, P<sub>λ</sub> + g<sub>c</sub>）</strong>", "<strong>96.7% (29/30)</strong>", "<strong>11.0593 (−0.0044)</strong>", "<strong>13.3% (g=0.000)</strong>", "<strong>0.00000000</strong>", "<strong>91.2 tok/s (0.97×)</strong>"],
        ],
        "<strong>Table 2.</strong> 2 モジュールでのゼロプロンプト可逆制御および RTX 4080 Pure-Rust + CUDA sm_89 36 層 E2E 実測。"
    )
    t3 = tbl(
        ["Lean 4.36.0 定理", "検証済み構造保証（0 sorry, Mathlib 非依存）"],
        [
            ["P6-1: <code>woodbury_ridge_strict_contraction</code>", "Woodbury 軟 Ridge 係数 1/(1+λσ²) による高分散 OOD モードの厳密収縮"],
            ["P6-2: <code>gated_simplex_convex_bound</code>", "有界ゲート g ∈ [0,1] 乗算下での単体ノルム上界保存"],
            ["P6-3: <code>exact_detach_zero_diff / zero_gate_exact_base</code>", "active=false または g=0 でベース出力と厳密一致（差分 0.00000000）"],
            ["P6-4: <code>prompt_end_latch_invariance</code>", "プロンプト終端ラッチによる生成全ステップのゲート不変性（フリッカー排除）"],
        ],
        "<strong>Table 3.</strong> 独立 Lean 4.36.0 構造証明（<code>Prompt0_Harness0_Reversible_Control_Proofs.lean</code>）。"
    )
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>プロンプト 0・ハーネス 0 可逆出力制御 (v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating</h1>
    <div class="subtitle">プレプリント v0.1：Woodbury 軟 Ridge 射影とラッチ内部表現ゲートによるプロンプト 0・ハーネス 0・OOD 無劣化の可逆出力制御</div>
    <div class="meta">Preprint v0.1 · 2026 年 12 月 · コード＆Lean 証明: github.com/Altena-Works/research/prompt0-reversible-control</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>システムプロンプト（<em>Prompt=0</em>）も外部ハーネス（<em>Harness=0</em>）も一切用いず、モデル内部のみで出力スタイルを制御しようとすると、先行研究の上位 4 層可逆アダプタでも WikiText-2 分布外（OOD）パープレキシティが <code>+4.66〜+5.23 PPL</code> 悪化する壁が存在した。本稿では下位 32/36 層を完全凍結したまま、①高分散な一般散文固有モードのみを軟減衰する <strong>Woodbury 軟 Ridge 射影 <code>P<sub>λ</sub></code></strong>（<code>r=128, λ=2.0</code>）と、②プロンプト終端の凍結隠れ状態 <code>h<sub>32</sub></code> で 1 回だけ評価してターン全体にラッチ固定する 8 KB の<strong>内部表現ゲート <code>g<sub>c</sub>(h<sub>32</sub>)</code></strong> を統合する。5 ドメイン Leave-One-Domain-Out 検証で <code>g<sub>c</sub></code> は <strong>100.0%</strong>（非テンプレート素の質問でも <code>0.818</code>、GSM8K 算数で <code>0.000</code>）を達成。さらに <code>P<sub>λ</sub></code>・<code>g<sub>c</sub></code> の双方が一度も見ていない<strong>完全未見 OOD 2 コーパス（Python 標準ライブラリコード・科学技術散文）</strong>を含む 2×2 アブレーションで、OOD 劣化を <code>+5.228 / +0.718 / +3.543</code> から <strong><code>+0.0014 / +0.0019 / +0.0154 PPL</code>（230〜3,735 倍縮小）</strong>へ圧縮しつつ、<strong>ゼロプロンプト制御 93.3–96.7%・GSM8K 劣化 0.0 pp・脱着差分 0.00000000</strong> を両立した。Pure-Rust + CUDA <code>sm_89</code> 融合カーネルでの 36 層 E2E 推論は <strong>91.2 tok/s</strong>（ベース比 <code>0.97×</code>）で遅延増加ゼロを実証し、4 定理を独立 Lean 4.36.0 で形式検証した。</p>
  </div>

  <h2>1. 序論：プロンプト 0・ハーネス 0 制御の Expressivity–OOD 壁の突破</h2>
  <p>システムプロンプトは毎ターン文脈長を消費し、外部ハーネスは推論遅延と容量限界を招く。一方、上位 4 層 LoRA による直接内在化 [6] は 96.7–100% のゼロプロンプト制御を達成する反面、自由散文 PPL を +5.23 悪化させた。本稿は Woodbury 軟 Ridge 射影（副安全網）とプロンプト終端ラッチ内部ゲート（主防御）の相補統合により、未見コーパス上の OOD 劣化を実質ゼロへ抑え込む。</p>

  <h2>2. 手法と Lean 4.36.0 構造証明</h2>
  <p>一般散文活性化 <code>X<sub>ood</sub></code> の上位 <code>r=128</code> 右特異空間 <code>U<sub>r</sub></code> から <code>A ← A P<sub>λ</sub></code> で軟射影し、推論時は <code>h<sub>32</sub></code> 上の 2,048 要素線形ゲート <code>g<sub>c</sub></code> をプロンプト終端で 1 回評価して生成全ステップへラッチする。Pure-Rust + CUDA <code>sm_89</code> 融合カーネル（<code>nullspace_gated_lora.cu</code>）では <code>active=false</code> で出力バッファへ一切触れず厳密差分 <code>0.0</code> を保証する（Table 3）。</p>
  {t3}

  <h2>3. 実測結果：完全未見 OOD 2×2 アブレーション＆Pure-Rust + CUDA 36 層 E2E</h2>
  <p>「WikiText-2 で <code>P<sub>λ</sub></code> と <code>g<sub>c</sub></code> を作ったので WikiText-2 は分布内では？」という反論を完全に封鎖するため、Table 1 では双方とも一度も見ていない Python 標準ライブラリと科学技術散文で 2×2 分解を行った。<code>P<sub>λ</sub></code> 単体（科学散文 +0.390）も <code>g<sub>c</sub></code> 単体（WikiText-2 +0.192）も単独では不十分だが、<strong>両者の統合（Full M1）のみが全 3 コーパスで <code>&lt; +0.02 PPL</code>（+0.0014 / +0.0019 / +0.0154）</strong>を達成した。Table 2 の通り Mod 1/2 とも 96.7% 制御・GSM8K 非劣化・Pure-Rust+CUDA 91.2 tok/s（0.97×）を確認した。</p>
  {t1}
  {t2}

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>明示的限界</strong>：(1) 内部ゲート <code>g<sub>c</sub></code> は非テンプレート素の質問でも <code>0.818</code> と高く発火するが、v0.1 の LoRA 本体はチャット形式のみで学習したため、素の形式でのスタイル出力は 0.0%/6.7% に留まる（素形式ペアを混ぜた再学習が次課題）。(2) 単一 3B モデル・<code>n=30</code> での実証であり、7B–70B 規模や複数モジュール同時ゲーティングは今後の課題。
  </div>
  <p><strong>結論</strong>：Woodbury 軟 Ridge 射影とラッチ内部表現ゲートの統合により、プロンプト 0・ハーネス 0 で 93.3–96.7% の可逆出力制御と完全未見 OOD 劣化 <code>&lt; +0.02 PPL</code>・脱着差分 <code>0.0</code>・Pure-Rust + CUDA 遅延増加ゼロを同時達成した。</p>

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
    assert len(hits) == 0, f"Banned codenames found: {hits}"
    doc.close()


def main():
    render_pdf(build_en_html(), OUT_DIR / "Prompt0_Reversible_Control_v0_1_en.pdf")
    render_pdf(build_ja_html(), OUT_DIR / "Prompt0_Reversible_Control_v0_1_ja.pdf")


if __name__ == "__main__":
    main()
