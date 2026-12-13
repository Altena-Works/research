"""
Paper 5 Preprint v0.2 Builder (EN & JA):
  Phase-CP & E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free
  Character Compression for Persistent Multi-Dimensional Language Models

v0.2 Upgrades (Astra Turn 34 GO):
  - Dedicated §2 Related Work with primary-source verified references (Sennrich 2016 BPE,
    Kudo 2018 SentencePiece, Xue 2022 ByT5, Clark 2022 CANINE, Slagle 2024 SpaceByte,
    Xiao 2024 InfLLM, Pagnoni 2024 BLT, Yu 2023 MEGABYTE, Rust 2023 PIXEL, PixelOmni).
  - Full 9-Experiment Ablation Suite (A1-A9) + Hybrid Non-Abelian SU(2) + MeanPool breakthrough:
      * A1 Byte Permutation Discrimination: MeanPool/U(1) 0.0% -> SU(2) & Hybrid SU(2)+Mean 100.0%
      * A5 Patch-Length Collision Rate (L=2..16): 0.0% ONLY for SU(2) & Hybrid SU(2)+Mean (vs 8.2% at L=2)
      * A4 Concept-Zero Backbone Ablation: +2.00 to +2.72 BPB degradation proves true backbone reliance
      * A2/A3/A7/A8 4-Domain (EN/JA/Code/Math) BPB & Wall-Clock: Hybrid SU(2)+Mean fastest (38.14s) and #1 on Code (3.4473 BPB),
        honestly contrasting Local Transformer's slight 0.06-0.09 BPB edge on EN/JA/Math
      * A6 Long-Range 256B Copy (0.0% at 400 steps across all encoders -> motivates 3D RPER coupling)
  - All 4 Visual-QA-PASSED 2x PNG figures (color-unified). Zero internal codenames.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

from build_paper5_v01 import (
    BROWSER,
    CSS,
    DOCS_DIR,
    FIG1,
    FIG2,
    FIG3,
    FIG4,
    SCRIPT_DIR,
    b64,
    build_tables,
    html_table,
    load_data,
)

REFS_V02 = """<ol style="font-size:7.2pt; line-height:1.34; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.8)</em>, Zenodo, DOI: 10.5281/zenodo.25149552, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Preprint v0.2, 2026.</li>
  <li>Altena, <em>Hierarchical 2D Session Memory, 2-Bit Belief Revision, and Consolidation</em>, Preprint v0.1, 2026.</li>
  <li>Altena, <em>Exogenous-Grounded Closed-Loop Recursive Self-Improvement</em>, Preprint v0.1, 2026.</li>
  <li>R. Sennrich, B. Haddow, and A. Birch, <em>Neural Machine Translation of Rare Words with Subword Units (BPE)</em>, ACL 2016 (arXiv:1508.07909).</li>
  <li>T. Kudo and J. Richardson, <em>SentencePiece: A Simple and Language Independent Subword Tokenizer</em>, EMNLP 2018 (arXiv:1808.06226).</li>
  <li>L. Xue et al., <em>ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models</em>, TACL 2022 (arXiv:2105.13626).</li>
  <li>J. H. Clark et al., <em>CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation</em>, TACL 2022 (arXiv:2103.06874).</li>
  <li>K. Slagle, <em>SpaceByte: Towards Deleting Tokenization from Large Language Modeling</em>, NeurIPS 2024 (arXiv:2404.14408).</li>
  <li>L. Yu et al., <em>MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers</em>, NeurIPS 2023.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer: Patches Scale Better Than Tokens (BLT)</em>, 2024.</li>
  <li>P. Rust et al., <em>Language Modelling with Pixels (PIXEL)</em>, ICLR 2023.</li>
  <li>C. Xiao et al., <em>InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory</em>, NeurIPS 2024 (arXiv:2402.04617).</li>
  <li>Summer110622, <em>PixelOmni / Pixel: Tokenizer-Free UTF-8 Packing &amp; RGB Chain-Rule Decoding</em>, GitHub, 2026; katopz, <em>pixel-omni-rs</em>, 2026.</li>
</ol>"""


def load_v02():
    e0, e1 = load_data()
    ab = json.loads((SCRIPT_DIR / "results_paper5_v02_ablations.json").read_text(encoding="utf-8"))
    hyb = json.loads((SCRIPT_DIR / "results_paper5_hybrid_su2.json").read_text(encoding="utf-8"))
    return e0, e1, ab, hyb


def build_ablation_table(ab, hyb):
    d = ab["a2_a3_a8_a9_4domain_bpb"]
    a1 = ab["a1_permutation_discrimination"]
    a5 = ab["a5_patch_length_collision_pct"]
    a4 = ab["a4_concept_zero_ablation_en"]
    tw = ab["a7_wall_clock_train_seconds"]
    rows = [
        ["Byte-BPE Baseline (V=4096, 6.40M)", "N/A", "N/A", f"{d['en']['bpe']:.3f}", f"{d['ja']['bpe']:.3f}", f"{d['code']['bpe']:.3f}", f"{d['math']['bpe']:.3f}", "—", f"{tw['bpe']}s"],
        ["Mean Pooling (4.85M)", f"{a1['mean_pool']['distinguished_pct']:.0f}% (1.00)", f"{a5['mean_pool']['L=2']:.1f}%", f"{d['en']['mean_pool']:.3f}", f"{d['ja']['mean_pool']:.3f}", f"{d['code']['mean_pool']:.3f}", f"{d['math']['mean_pool']:.3f}", f"+{a4['mean_pool']['delta_bpb_backbone_contribution']:.2f}", f"{tw['mean_pool']}s"],
        ["Abelian U(1) Phase-CP (4.83M)", f"{a1['abelian_u1']['distinguished_pct']:.0f}% (1.00)", f"{a5['abelian_u1']['L=2']:.1f}%", f"{d['en']['abelian_u1']:.3f}", f"{d['ja']['abelian_u1']:.3f}", f"{d['code']['abelian_u1']:.3f}", f"{d['math']['abelian_u1']:.3f}", f"+{a4['abelian_u1']['delta_bpb_backbone_contribution']:.2f}", f"{tw['abelian_u1']}s"],
        ["Pure Non-Abelian SU(2) (4.85M)", f"{a1['non_abelian_su2']['distinguished_pct']:.0f}% (0.11)", f"{a5['non_abelian_su2']['L=2']:.1f}%", f"{d['en']['non_abelian_su2']:.3f}", f"{d['ja']['non_abelian_su2']:.3f}", f"{d['code']['non_abelian_su2']:.3f}", f"{d['math']['non_abelian_su2']:.3f}", f"+{a4['non_abelian_su2']['delta_bpb_backbone_contribution']:.2f}", f"{tw['non_abelian_su2']}s"],
        ["Hybrid SU(2) + MeanPool (4.88M)", f"{hyb['a1_permutation']['distinguished_pct']:.0f}% (0.48)", f"{hyb['a5_collision_pct']['L=2']:.1f}%", f"{hyb['a8_4domain_bpb']['en']:.3f}", f"{hyb['a8_4domain_bpb']['ja']:.3f}", f"{hyb['a8_4domain_bpb']['code']:.3f}", f"{hyb['a8_4domain_bpb']['math']:.3f}", f"+{hyb['a4_concept_zero_en']['delta_bpb']:.2f}", f"{hyb['train_seconds_1200steps']}s"],
        ["Local 1-L Transformer (4.95M)", f"{a1['local_transformer']['distinguished_pct']:.0f}% (0.997)", f"{a5['local_transformer']['L=2']:.1f}%", f"{d['en']['local_transformer']:.3f}", f"{d['ja']['local_transformer']:.3f}", f"{d['code']['local_transformer']:.3f}", f"{d['math']['local_transformer']:.3f}", f"+{a4['local_transformer']['delta_bpb_backbone_contribution']:.2f}", f"{tw['local_transformer']}s"],
    ]
    return rows


def build_en_v02(e0, e1, ab, hyb):
    f1, f2, f3, f4 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    t_ab = build_ablation_table(ab, hyb)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC (Paper 5 v0.2)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP &amp; E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free Character Compression for Persistent External-Memory Language Models</h1>
    <div class="subtitle">Preprint v0.2 · 9-Experiment Ablation Suite &amp; Non-Abelian SU(2)+MeanPool Encoder · Lean 4.36.0</div>
    <div class="meta">Preprint v0.2 (Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (Theorems P5-1..P5-4, 500 lines, 0 sorry, Zero Mathlib)</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Subword tokenizers (BPE/SentencePiece) impose large vocabulary tables and multilingual fragmentation, pixel-rendered LMs incur visual redundancy, and fixed-width byte packing (<code>PixelOmni</code>, 24B RGB×8) suffers total phase-shift collapse under 1-byte insertion, breaking persistent external memory (RPER [2, 3]). We present <strong>Phase-CP + E-CPBC</strong>, combining (1) iso-information entropy patching (<strong>E-CPBC</strong>) with a strict UTF-8 continuation guard and session hard-flush, (2) unit-norm phase encoding—upgraded in v0.2 from commutative U(1) to <strong>Hybrid Non-Abelian SU(2) Unit-Quaternion + MeanPool</strong>—and (3) a cross-boundary local byte decoder, backed by four standalone Lean 4.36.0 theorems (500 lines, 0 sorry). Across 3-seed Gate E1 (EN/JA/Code), E-CPBC preserves <strong>99.87% boundary re-sync</strong>, <strong>0.9983 key cosine</strong>, <strong>0 UTF-8 mid-character splits</strong>, and <strong>64.44% 3D RPER Top-1 recall</strong> under 1-byte prefix insertion vs. <code>PixelOmni</code>'s <strong>0.0% / 0.65 / 18.81% (3.43×)</strong>, outperforming <code>PixelOmni</code> by <strong>−1.14 to −1.87 BPB</strong> while matching BPE on English at <strong>2.34× higher compression</strong>. Our new <strong>9-experiment ablation suite (v0.2, 4 domains: EN/JA/Code/Math)</strong> isolates what drives performance: (a) commutative U(1) and MeanPool fail 0.0% on byte permutations and collide 8.2% at L=2, whereas <strong>Hybrid SU(2)+MeanPool</strong> achieves <strong>100.0% permutation discrimination</strong>, <strong>0.0% collisions across L=2..16</strong>, the <strong>fastest E-CPBC training (38.1s)</strong>, and <strong>#1 E-CPBC Code BPB (3.447)</strong>; (b) zeroing the backbone concept vector h<sub>m</sub> degrades BPB by <strong>+2.00 to +2.72 BPB</strong>, proving genuine backbone reliance; and (c) Local Transformer retains a 0.06–0.09 BPB edge on prose/math while colliding 8.2% at L=2 and running 14% slower.</p>
  </div>

  <h2>1. Introduction &amp; Related Work</h2>
  <p>Eliminating subword tokenization [5, 6] without incurring raw byte 1× compute overhead [7, 8] or pixel-rendering redundancy [12] is central to persistent multilingual agents. Prior tokenizer-free architectures include whitespace-anchored patching (<strong>SpaceByte</strong> [9]), fixed multiscale byte patching (<strong>MEGABYTE</strong> [10]), entropy-patched hash n-grams (<strong>BLT</strong> [11]), and fixed 24-byte RGB×8 packing with 3-byte chain-rule decoding (<strong>PixelOmni</strong> [14]). However, fixed-frame packing exhibits <strong>0% shift invariance</strong>: inserting one prefix byte shifts every downstream frame, collapsing external KV-memory lookup (<strong>InfLLM</strong> [13] and 3D RPER [2, 3]). E-CPBC solves this via adaptive iso-information boundaries with a strict UTF-8 guard, while v0.2 upgrades commutative U(1) phase encoding to a non-commutative <strong>Hybrid SU(2) Unit-Quaternion + MeanPool</strong> encoder preserving exact unit norm (Euler four-square extension of Theorem P5-1; measured max norm error <code>8.9×10<sup>−7</sup></code>).</p>

  <h2>2. Architecture &amp; Formal Invariants (Lean 4.36.0 Theorems P5-1..P5-4)</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1: Architecture"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC iso-information patching, Phase-CP encoding, and cross-boundary local decoding; (02) Why 1-byte shift invariance is structurally required for 3D RPER key retrieval.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 2: Shift Invariance"/>
    <div class="caption"><strong>Figure 2.</strong> Byte-stream view of 1-byte prefix insertion: fixed 24B frames collapse (0.0% re-sync), whereas E-CPBC absorbs the 1B shift in Patch 0' and re-locks identically from Patch 1 onward (99.87% re-sync, 0 UTF-8 splits).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 3: Unit Circle and Decoder"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Unit-circle Phase-CP geometry (Theorem P5-1, extended to non-commutative SU(2) quaternions in v0.2); (02) Cross-boundary local decoder and speculative parallel verification.</div>
  </div>
  {html_table(["#", "Lean 4.36.0 Theorem (Paper5_PhaseCP_ECPBC_Proofs.lean)", "Verified Algebraic / Structural Scope (500 lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Structural invariants verified in standalone Lean 4.36.0 (algebraic/structural hygiene only, not BPB convergence).")}

  <h2>3. Gate E1 (3-Seed Benchmark) &amp; v0.2 9-Experiment Ablation Suite</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 4: Gate E1 Results"/>
    <div class="caption"><strong>Figure 4.</strong> 3-seed Gate E1 results (color-unified across panels): (01) 3-domain lossless BPB; (02) 1-byte shift boundary re-sync &amp; 3D RPER Top-1 recall; (03) Bytes per backbone step compression.</div>
  </div>
  {html_table(["Model Arm (Gate E1, 3 Seeds × 2,000 Steps)", "Params", "English BPB ↓", "Japanese BPB ↓", "Code BPB ↓", "Compression", "Decode Speed (E0)"], t_bpb, "<strong>Table 2.</strong> Gate E1 3-seed lossless BPB, compression, and Gate E0 decode throughput (+4.1% E-CPBC parameter gap disclosed).")}
  {html_table(["1-Byte Prefix Insertion Shift Test (3 Seeds)", "Boundary Re-Sync", "Key Cosine Sim", "External RPER Top-1 Recall", "Memory Compatibility"], t_shift, "<strong>Table 3.</strong> 1-byte prefix insertion destroys PixelOmni's RPER keys (18.8%), while E-CPBC preserves 99.87% re-sync and 64.44% Top-1 recall (3.43×).")}

  <h3>3.1 Comprehensive 9-Experiment Ablation Suite (A1–A9, 4 Domains: EN / JA / Code / Math)</h3>
  <p>To isolate the exact contribution of phase encoding vs. E-CPBC patching and verify order preservation, we ran nine controlled ablations (Table 4; 1,200 steps on 4 domains including LaTeX/Lean formulas, compression 4.31–5.66 B/concept): (1) <strong>A1/A5 (Order &amp; Collisions)</strong>: both MeanPool and Abelian U(1) score <strong>0.0%</strong> on 500 anagram pairs and collide <strong>8.2%</strong> at L=2, whereas <strong>Non-Abelian SU(2)</strong> and <strong>Hybrid SU(2)+MeanPool</strong> achieve <strong>100.0% permutation discrimination</strong> and <strong>0.0% collisions across all L ∈ {{2,4,8,12,16}}</strong>. (2) <strong>A4 (Backbone Concept Ablation)</strong>: zeroing h<sub>m</sub> degrades EN BPB by <strong>+2.00 to +2.72 BPB</strong>, refuting local-GRU memorization. (3) <strong>A2/A3/A7/A9 (Encoder Pareto Tradeoff)</strong>: Hybrid SU(2)+MeanPool trains fastest among all E-CPBC encoders (<strong>38.14s</strong> vs. Local Transformer 43.52s) and ranks <strong>#1 on order-sensitive Python Code (3.447 BPB)</strong>, whereas Local Transformer retains a slight 0.06–0.09 BPB advantage on EN/JA/Math at 14% slower speed and 8.2% L=2 collisions. (4) <strong>A6 (Long-Range 256B Copy)</strong>: at 400 steps on a 3-layer 192d model, all four encoders score 0.0% exact 8-byte key copy (3.1–6.8% byte acc), confirming that long-range verbatim recall belongs to external RPER memory [2, 3].</p>
  {html_table(["Encoder Ablation (1,200 Steps, 4 Domains)", "A1 Perm (Cos)", "A5 L=2 Coll", "EN ↓", "JA ↓", "Code ↓", "Math ↓", "A4 ΔBPB(h=0)", "A7 Train"], t_ab, "<strong>Table 4.</strong> v0.2 9-experiment ablation suite (A1–A9). Hybrid SU(2)+MeanPool achieves 100% order discrimination, 0.0% collisions, fastest E-CPBC training (38.1s), and #1 Code BPB.")}

  <h2>4. Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.2 Limitations</strong>: (1) Wall-clock training/eval still trails BPE (38.1s vs. 20.1s; 51.6 vs. 131.9 KB/s) due to sequential local GRU decoding; fused CUDA kernels and higher speculative draft match (currently 36.8%) are needed for wall-clock parity. (2) BPE remains ahead in raw BPB on JA/Code/Math at 4.8–6.4M scale. (3) Gate E1 E-CPBC has +4.1% more parameters than the 6.40M baselines. (4) Scaling to 50M+ and coupling closed-loop RSI entropy reduction [4] directly to Theorem P5-4 remain future work.
  </div>
  <p><strong>Conclusion</strong>: E-CPBC adaptive patching delivers 99.87% 1-byte shift re-synchronization and 3.43× higher 3D RPER recall than fixed-frame PixelOmni, while upgrading commutative U(1) to <strong>Hybrid Non-Abelian SU(2)+MeanPool</strong> resolves byte-permutation blindness (0% → 100%) and L=2 collisions (8.2% → 0.0%) at the fastest E-CPBC training speed.</p>

  <h2>References</h2>
  {REFS_V02}
</body></html>"""


def build_ja_v02(e0, e1, ab, hyb):
    f1, f2, f3, f4 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    t_ab = build_ablation_table(ab, hyb)
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC (Paper 5 v0.2)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP &amp; E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free Character Compression for Persistent External-Memory Language Models</h1>
    <div class="subtitle">プレプリント v0.2：9 実験アブレーションと非可換 SU(2)+MeanPool によるシフト不変・高圧縮文字表現</div>
    <div class="meta">Preprint v0.2 (Concept DOI: 10.5281/zenodo.25148415) · 3-Seed Gate E1 ＋ 9 実験アブレーション · 独立 Lean 4.36.0（P5-1..P5-4, 500 行, 0 sorry）</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>従来のサブワード BPE/SentencePiece は巨大語彙表と多言語断片化を招き、ピクセル言語モデルは視覚冗長性が高く、固定 24 バイトパッキング（<code>PixelOmni</code>）は先頭 1 バイト挿入で全フレームがズレて外部記憶（RPER [2, 3]）を破壊する。本稿では、①UTF-8 継続バイト保護つき等情報量パッチャー（<strong>E-CPBC</strong>）、②単位ノルム位相符号化（v0.2 で可換 U(1) から <strong>非可換 Hybrid SU(2) 単位クォータニオン＋MeanPool</strong> へ拡張）、③境界跨ぎローカル復号器を統合し、4 定理を独立 Lean 4.36.0（500 行, 0 sorry）で機械検証した。Gate E1（3 seed）では 1 バイト挿入下で <strong>境界再同期 99.87%・鍵コサイン 0.9983・UTF-8 破損 0・3D RPER Top-1 想起 64.44%</strong>（<code>PixelOmni</code> 18.81% 比 <strong>3.43 倍</strong>）を達成し、全 3 ドメインで <code>PixelOmni</code> を −1.14〜−1.87 BPB 上回り、英語で BPE と実質同等かつ 2.34 倍高圧縮を示した。さらに v0.2 の <strong>全 9 実験アブレーション（EN/JA/Code/Math 4 ドメイン）</strong>により、(a) 可換 U(1)・MeanPool は順列識別 0.0%・L=2 衝突 8.2% だが、<strong>Hybrid SU(2)+MeanPool</strong> は <strong>順列識別 100.0%・全パッチ長衝突 0.0%・E-CPBC 最速学習（38.1s）・Python コード 1 位（3.447 BPB）</strong>を達成、(b) Concept 遮断（h<sub>m</sub>=0）で +2.00〜+2.72 BPB 悪化し Backbone 依存を実証、(c) EN/JA/Math の純粋 BPB では Local Transformer が 0.06–0.09 BPB 優位（ただし 14% 遅く L=2 で 8.2% 衝突）という誠実な棲み分けを確立した。</p>
  </div>

  <h2>1. 序論・関連研究</h2>
  <p>サブワード分割 [5, 6] や生バイト 1× 計算コスト [7, 8]、ピクセル冗長性 [12] を排する先行研究として SpaceByte [9]・MEGABYTE [10]・BLT [11]・PixelOmni [14] があるが、固定幅パッキングは先頭 1B 挿入で全境界がズレるため InfLLM [13] や 3D RPER [2, 3] と衝突する。本稿は E-CPBC で 99.87% 再同期を実現し、v0.2 で非可換 <strong>Hybrid SU(2)+MeanPool</strong>（オイラー四平方恒等式による単位ノルム誤差 <code>8.9×10<sup>−7</sup></code>）へ拡張して順序消失を解決した。</p>

  <h2>2. アーキテクチャと Lean 4.36.0 構造定理（P5-1..P5-4）</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC 等情報量パッチング・Phase-CP 符号化・境界跨ぎ復号、(02) 1 バイトシフト下の 3D RPER 鍵安定性対比。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 2"/>
    <div class="caption"><strong>Figure 2.</strong> 先頭 1 バイト挿入時のバイト列対比：固定 24B は全面ズレ（0.0%）、E-CPBC は Patch 1 以降で厳密再同期（99.87%、UTF-8 破損 0）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 3"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Phase-CP 単位円環幾何（v0.2 で非可換 SU(2) へ拡張）、(02) 境界跨ぎローカル復号と投機検証。</div>
  </div>
  {html_table(["#", "Lean 4.36.0 定理 (Paper5_PhaseCP_ECPBC_Proofs.lean)", "検証済み構造・代数範囲（500 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> Lean 4.36.0 構造定理（学習 BPB 収束ではなく代数・構造不変量のみを保証）。")}

  <h2>3. Gate E1（3-Seed 実測）＆ v0.2 全 9 実験アブレーション</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 4"/>
    <div class="caption"><strong>Figure 4.</strong> Gate E1（3 seed, 全パネル色統一）：(01) 3 ドメイン BPB、(02) 1B シフト再同期＆RPER 想起、(03) 圧縮バイト数。</div>
  </div>
  {html_table(["手法 (Gate E1, 3 Seed × 2,000 Steps)", "パラメータ", "英語 BPB ↓", "日本語 BPB ↓", "コード BPB ↓", "圧縮率", "復号速度 (E0)"], t_bpb, "<strong>Table 2.</strong> Gate E1 3-seed 無損失 BPB・圧縮率・Gate E0 復号速度。")}
  {html_table(["先頭 1 バイト挿入シフト試験 (3 Seed)", "境界再同期率", "鍵コサイン類似度", "外部 RPER Top-1 想起", "外部記憶整合判定"], t_shift, "<strong>Table 3.</strong> 1 バイトシフト下の外部 RPER 想起：PixelOmni 18.8% vs E-CPBC 64.44%（3.43 倍）。")}

  <h3>3.1 全 9 実験アブレーション（A1–A9, 英語・日本語・コード・数式 4 ドメイン）</h3>
  <p>Table 4 に 9 実験の結果を示す。(1) <strong>A1/A5</strong>：MeanPool と可換 U(1) は 500 アナグラム識別 0.0%・L=2 衝突 8.2% だったが、<strong>Hybrid SU(2)+MeanPool</strong> は <strong>順列識別 100.0%・全長さ衝突 0.0%</strong> を達成。(2) <strong>A4（Concept 遮断）</strong>：h<sub>m</sub>=0 で +2.00〜+2.72 BPB 悪化し Backbone 依存を実証。(3) <strong>A2/A3/A7/A9</strong>：Hybrid SU(2)+MeanPool は E-CPBC 最速（38.14s）かつ <strong>コード 1 位（3.447 BPB）</strong>。EN/JA/Math は Local Transformer が 0.06–0.09 BPB 上回る（ただし 14% 遅く L=2 衝突 8.2%）。(4) <strong>A6（256B コピー）</strong>：400 steps 小規模では全手法 0.0% であり、長距離逐語保持は外部 RPER 記憶 [2, 3] の領分であることを確認した。</p>
  {html_table(["エンコーダ比較 (1,200 Steps, 4 ドメイン)", "A1 順列 (Cos)", "A5 L=2 衝突", "EN ↓", "JA ↓", "Code ↓", "Math ↓", "A4 ΔBPB", "A7 学習"], t_ab, "<strong>Table 4.</strong> v0.2 全 9 実験アブレーション（A1–A9）。Hybrid SU(2)+MeanPool が順列識別 100%・衝突 0%・最速 38.1s・Code 1 位を達成。")}

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>v0.2 の明示的限界</strong>：(1) ローカル GRU の逐次展開により実時間速度では BPE（20.1s / 131.9 KB/s）に 1.9–2.6 倍遅れる。(2) JA/Code/Math の BPB は小規模 4.8–6.4M では BPE 優位。(3) 50M+ 規模および閉ループ自己改良 [4] との結合（Theorem P5-4）は今後の課題。
  </div>
  <p><strong>結論</strong>：E-CPBC 適応パッチングと <strong>Hybrid 非可換 SU(2)+MeanPool</strong> の統合により、シフト再同期 99.87%・3D RPER 想起 3.43 倍・順列識別 100%・衝突 0.0% を語彙表ゼロで両立した。</p>

  <h2>References</h2>
  {REFS_V02}
</body></html>"""


def render(html_str: str, pdf_path: Path):
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v02.html"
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
    e0, e1, ab, hyb = load_v02()
    render(build_en_v02(e0, e1, ab, hyb), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_2_en.pdf")
    render(build_ja_v02(e0, e1, ab, hyb), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_2.pdf")


if __name__ == "__main__":
    main()
