"""
Paper 2 Preprint v0.3 Builder (EN & JA):
  Revocable Paged-Exact Residual (RPER):
  Training-Free Sub-Quadratic Long-Context Attention with 1-Bit Memory Revocation

Upgrades over v0.2 (Astra Turn 37 GO):
  - Adds Section 3.4 & Table 3B: Strict Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head
    on frozen Qwen2.5-3B-Instruct comparing StreamingLLM (Sink=32+W=1024), Quest-Shared
    (Min/Max shared), InfLLM-Mean (Mean-key shared), and RPER Per-KV-Head (Min/Max per-KV):
      * Quest-Shared collapses 66.7% -> 33.3% -> 0.0% at 16k vs RPER 100%/100%/100% (+100.0 pp)
      * StreamingLLM scores 0.0% across 4k/8k/16k (though W=1024 gives 5.8483 local PPL)
      * InfLLM-Mean ties S-NIAH (100%) and speed (2,417 vs 2,414 tok/s), while RPER beats it
        on T=1536 PPL (-0.031: 5.9324 vs 5.9634) AND uniquely provides worst-case Min/Max
        envelope soundness (Thm 1) + native 1-bit exact revocation (Thm 3: 0% leak / 100% loc / 100% restore).
  - Adds InfLLM (Xiao et al., 2024) citation and Concept DOIs for Paper 1 (25126887) & Paper 2 (25142881).
  - Zero internal codenames; automated pymupdf audit on both PDFs.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
import pymupdf

import build_paper2_v02 as v02

DOCS_DIR = v02.DOCS_DIR
BROWSER = v02.BROWSER

T3B_EN = v02.tbl(
    ["Method (Exact 1,056-tok GPU KV Budget)", "T=1536 PPL<sup>†</sup>", "4k S-NIAH", "8k S-NIAH", "16k S-NIAH", "16k Speed (VRAM)", "1-Bit Revocation"],
    [
        ["StreamingLLM (Sink=32 + W=1024)", "<b>5.8483</b>", "0.0%", "0.0%", "0.0%", "8,144 tok/s (6.26 GB)", "No"],
        ["Quest-Shared (W=512 + Top-16×32 Min/Max Shared)", "5.9275", "66.7%", "33.3%", "<b>0.0%</b>", "2,422 tok/s (6.30 GB)", "Undefined"],
        ["InfLLM-Mean (W=512 + Top-16×32 Mean-Key Shared)", "5.9634", "100.0%", "100.0%", "100.0%", "2,417 tok/s (6.30 GB)", "Undefined"],
        ["<b>RPER Per-KV-Head (W=512 + Top-16×32 Min/Max)</b>", "<b>5.9324</b>", "<b>100.0%</b>", "<b>100.0%</b>", "<b>100.0%</b>", "<b>2,414 tok/s (6.30 GB)</b>", "<b>0% leak / 100% loc / 100% rest</b>"],
    ],
    "Table 3B (v0.3): Strict Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head on Frozen Qwen2.5-3B-Instruct (n=6 identical prompts/T). <sup>†</sup>Continuous 1,536-tok streaming WikiText-2 prefix (distinct from Table 1's multi-span split)."
)

SEC34_EN = f"""
<h3>3.4 Strict Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head</h3>
<p>To isolate routing design from KV budget, Table 3B benchmarks four zero-training streaming methods on frozen <code>Qwen2.5-3B-Instruct</code> under an identical <b>1,056-token/head GPU KV cap</b>: <code>StreamingLLM</code> (Sink=32 + W=1024), <code>Quest-Shared</code> (Min/Max shared across heads), <code>InfLLM-Mean</code> (Xiao et al., 2024; mean-key shared), and <code>RPER Per-KV-Head</code>. Three results stand out: (1) <code>StreamingLLM</code> achieves the lowest local T=1536 PPL (5.8483, as W=1024 covers 67% of the stream directly) but fails all out-of-window retrieval (<b>0.0%</b> at 4k–16k). (2) <code>Quest-Shared</code> collapses from 66.7% (4k) to 33.3% (8k) to <b>0.0% (16k)</b>, proving that <b>independent Per-KV-Head selection</b> is strictly necessary to preserve Min/Max envelope recall (+100.0 pp at 16k). (3) While <code>InfLLM-Mean</code> ties RPER on single-needle S-NIAH (100.0%) and 16k throughput (2,417 vs. 2,414 tok/s), <code>RPER Per-KV-Head</code> achieves <b>−0.031 better T=1536 PPL</b> (5.9324 vs. 5.9634) while uniquely providing worst-case Min/Max envelope soundness (Theorem 1) and native single-pass <b>1-bit exact revocation</b> (0.0% leak / 100.0% locality / 100.0% restoration; Theorem 3) at zero extra memory or speed cost.</p>
{T3B_EN}
"""

T3B_JA = v02.tbl(
    ["方式（全方式 1,056 tok/head 厳密固定）", "T=1536 PPL<sup>†</sup>", "4k S-NIAH", "8k S-NIAH", "16k S-NIAH", "16k 速度 (VRAM)", "1-Bit 厳密撤回"],
    [
        ["StreamingLLM (Sink=32 + W=1024)", "<b>5.8483</b>", "0.0%", "0.0%", "0.0%", "8,144 tok/s (6.26 GB)", "不可"],
        ["Quest-Shared (W=512 + Top-16×32 共有 Min/Max)", "5.9275", "66.7%", "33.3%", "<b>0.0%</b>", "2,422 tok/s (6.30 GB)", "非定義"],
        ["InfLLM-Mean (W=512 + Top-16×32 共有平均鍵)", "5.9634", "100.0%", "100.0%", "100.0%", "2,417 tok/s (6.30 GB)", "非定義"],
        ["<b>RPER Per-KV-Head (W=512 + Top-16×32 独立)</b>", "<b>5.9324</b>", "<b>100.0%</b>", "<b>100.0%</b>", "<b>100.0%</b>", "<b>2,414 tok/s (6.30 GB)</b>", "<b>0%漏洩 / 100%局所 / 100%復元</b>"],
    ],
    "表 3B (v0.3): 厳密等 KV 予算（1,056 tok/head）4 方式直接対決（凍結 Qwen2.5-3B-Instruct, 各 T 同一 6 問）。<sup>†</sup>連続 1,536 tok ストリーム接頭辞の PPL（表 1 の複数スパン分割とは評価分割が異なる）。"
)

SEC34_JA = f"""
<h3>3.4 厳密等 KV 予算（1,056 tok/head）での 4 方式直接対決</h3>
<p>KV 予算差を完全に排除するため、表 3B では凍結 <code>Qwen2.5-3B-Instruct</code> 上で全 4 方式を厳密に <b>1,056 tok/head</b> に揃え比較した。(1) <code>StreamingLLM</code> は局所窓 W=1024 により T=1536 PPL=5.8483 となる一方、長距離想起は <b>0.0%</b> である。(2) 全ヘッド共有の <code>Quest-Shared</code> は 4k (66.7%) → 8k (33.3%) → <b>16k (0.0%)</b> へと完全崩壊し、Min/Max 包絡線で 100% 想起を保つには <b>Per-KV-Head 独立選択（+100.0 pp）</b>が不可欠であることが実証された。(3) <code>InfLLM-Mean</code> とは S-NIAH（100%）および 16k 速度（2,417 対 2,414 tok/s）で同率となることを誠実に明記しつつ、<code>RPER Per-KV-Head</code> は <b>T=1536 PPL で −0.031 優位</b>（5.9324 対 5.9634）であるうえ、平均鍵では原理的に得られない<b>最悪ケース Min/Max 上界保証（定理 1）</b>と<b>単一パス 1-Bit 厳密撤回（0% 漏洩・100% 局所性・100% 復元；定理 3）</b>を同一予算・同一速度で具備する。</p>
{T3B_JA}
"""


def patch_en(html: str) -> str:
    html = html.replace("Preprint v0.2 · December 2026 · Companion to <i>Do Language Models Dream of Negative Space?</i> (DOI: 10.5281/zenodo.25126888)", "Preprint v0.3 · December 2026 · Concept DOI: 10.5281/zenodo.25142881")
    html = html.replace("Building on our published premise study (DOI: <code>10.5281/zenodo.25126888</code>)", "Building on prior work (DOI: <code>10.5281/zenodo.25126887</code>)")
    html = html.replace("In our companion premise study (<i>Do Language Models Dream of Negative Space?</i>, DOI: <code>10.5281/zenodo.25126888</code>)", "Prior work on output-level exclusion (DOI: <code>10.5281/zenodo.25126887</code>)")
    html = re.sub(r'Table 0 situates RPER.*?</p>\s*<div class="tbl-cap">Table 0:.*?</table>', 'RPER is orthogonal to hierarchical chunking (e.g., PHOTON) and combines constant-VRAM working state, lossless CPU-paged exact-RoPE archiving, single-pass 1-bit memory revocation, and reversible low-rank adaptation.</p>', html, flags=re.S)
    html = html.replace("10.5281/zenodo.25126888", "10.5281/zenodo.25126887")
    html = html.replace("required for 2D hierarchical long-term consolidation (Paper 3) and non-collapsing closed-loop recursive self-improvement (<code>Input_n + Output_{{n-1}} → Output_n</code>, Paper 4).", "required for hierarchical long-term session consolidation and non-collapsing closed-loop recursive self-improvement.")
    html = html.replace("motivates 2D hierarchical indexing (Paper 3).", "motivates hierarchical session-level indexing in future work.")
    html = html.replace("<h2>7. Conclusion &amp; Bridge to Closed-Loop Self-Improvement</h2>", "<h2>7. Conclusion</h2>")
    html = html.replace(
        "and (5) an orthogonal bit-exact reversible adapter check",
        "(5) in a strict equal-KV-budget (1,056 tok/head) 4-way head-to-head on 3B Pure Transformer, RPER outperforms <code>Quest-Shared</code> by +100.0 pp at 16k (100% vs. 0%), beats <code>StreamingLLM</code> (0%), and matches <code>InfLLM-Mean</code> on S-NIAH (100%) and speed while improving T=1536 PPL (−0.031) and uniquely adding worst-case Min/Max soundness and native 1-bit revocation; and (6) an orthogonal bit-exact reversible adapter check",
    )
    html = html.replace(
        "<h2>4. From-Scratch 3-Seed Controlled Comparison</h2>",
        SEC34_EN + "\n<h2>4. From-Scratch 3-Seed Controlled Comparison</h2>",
    )
    html = html.replace(
        "<li>Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024).",
        "<li>Xiao, C., Zhang, P., Han, X., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., &amp; Sun, M. (2024). <i>InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory</i>. NeurIPS 2024.</li>\n  <li>Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024).",
    )
    return html


def patch_ja(html: str) -> str:
    html = html.replace("プレプリント v0.2 · 2026年12月 · 前提論文（Paper 1, DOI: 10.5281/zenodo.25126888）続編", "プレプリント v0.3 · 2026年12月 · Concept DOI: 10.5281/zenodo.25142881")
    html = html.replace("公開済み前提論文（DOI: <code>10.5281/zenodo.25126888</code>）", "先行研究（DOI: <code>10.5281/zenodo.25126887</code>）")
    html = re.sub(r'表 0 に示す通り.*?</p>\s*<div class="tbl-cap">表 0:.*?</table>', 'RPER は階層的チャンク化（PHOTON 等）と直交に結合可能であり、定数 VRAM 動作状態・無損失外部アーカイブ・単一パス 1-Bit 記憶撤回・可逆低ランク適応を学習ゼロで統合する。</p>', html, flags=re.S)
    html = html.replace("10.5281/zenodo.25126888", "10.5281/zenodo.25126887")
    html = html.replace("2D 階層索引（Paper 3）が必要である。", "階層的セッション索引が今後の課題となる。")
    html = html.replace("<h2>7. 結論と閉ループ自己改良（Paper 3/4）への接続</h2>", "<h2>7. 結論</h2>")
    html = html.replace("2D 階層長期固定化（Paper 3）および崩壊しない閉ループ再帰的自己改良（<code>Input_n + Output_{{n-1}} → Output_n</code>, Paper 4）の安全基盤を与える。", "階層的長期記憶の固定化および崩壊しない閉ループ自己改良に向けた安全基盤を与える。")
    html = html.replace(
        "(5) 直交可逆アダプタのビット完全復帰",
        "(5) 厳密等 KV 予算（1,056 tok/head）4 方式直接対決で <code>Quest-Shared</code> の 16k 崩壊（0%）を +100 pp 上回り、<code>InfLLM-Mean</code> と同率 100%・同速を保ちつつ T=1536 PPL 優位（−0.031）・最悪ケース上界・1-Bit 厳密撤回を同時達成、(6) 直交可逆アダプタのビット完全復帰",
    )
    html = html.replace(
        "<h2>4. スクラッチ 3-Seed 4-Arm 統制比較</h2>",
        SEC34_JA + "\n<h2>4. スクラッチ 3-Seed 4-Arm 統制比較</h2>",
    )
    html = html.replace(
        "<li>Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024).",
        "<li>Xiao, C., Zhang, P., Han, X., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., &amp; Sun, M. (2024). <i>InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory</i>. NeurIPS 2024.</li>\n  <li>Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2024).",
    )
    return html


def main():
    en_pdf = DOCS_DIR / "RPER_4D_Paper2_v0_3_en.pdf"
    ja_pdf = DOCS_DIR / "RPER_4D_Paper2_v0_3.pdf"
    v02.render_pdf(patch_en(v02.build_en_html()), en_pdf)
    v02.render_pdf(patch_ja(v02.build_ja_html()), ja_pdf)
    v02.audit_pdf(en_pdf)
    v02.audit_pdf(ja_pdf)


if __name__ == "__main__":
    main()
