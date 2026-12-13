"""
Paper 5 Preprint v0.3 Builder (EN & JA):
  Phase-CP and E-CPBC: Measuring Edit Robustness and Order-Preserving Compression
  in Byte-Level Language Models with Persistent Memory

Addresses ALL 7 items in Phase-CP_E-CPBC_v0.2_Revision_Plan_JA.md:
  1. Drops unconditional 'Shift-Invariant' from title & claims; frames around measurable edit robustness.
  2. Resolves v0.1 numeric inconsistencies (exact 5.14/2.13 = 2.41x 3-domain mean vs 5.00/2.14 EN;
     exact +0.033 EN / +0.514 JA / +0.104 Code BPB gaps vs BPE without 'within 1 SD' equivalence claims;
     separates partition reversibility, representation injectivity, and learned decoding exact match).
  3. Adds missing Related Work: Equal-Info Windows (Lester et al., 2024), FastCDC (Xia et al., 2016),
     FHRR / Quantized Phase (arXiv:2604.25939), Document-edit chunk reuse (arXiv:2610.31019).
  4. Adds explicit Section 2.2 Counterexample to Unconditional Re-Sync (constant-info h, B=4h -> RepASCII F1=0.000)
     and Conditional Re-Sync Tail Bound Pr(T>kw) <= (1-p)^k, E[T] <= w/p (explicitly noting assumption is unproved).
  5. Adds Table 5 (P0 + P1 2x2 Factorial Decomposition: {Fixed-5B strict/UTF-8, E-CPBC} x {MeanPool, Hybrid SU(2)})
     across 4 edit types (Prefix 1B Ins, Mid Ins, Mid Del, Mid Rep) + Repetitive ASCII + 0.0% Revocation Leak.
  6. Strictly standalone (zero 5-paper / 4D series framing; zero internal codenames).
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
from build_paper5_v02 import build_ablation_table, load_v02

REFS_V03 = """<ol style="font-size:7.1pt; line-height:1.32; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:15px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.8)</em>, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.</li>
  <li>Altena, <em>Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation</em>, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.</li>
  <li>Altena, <em>Exogenous-Grounded Closed-Loop Recursive Self-Improvement</em>, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.</li>
  <li>R. Sennrich, B. Haddow, and A. Birch, <em>Neural Machine Translation of Rare Words with Subword Units (BPE)</em>, ACL 2016.</li>
  <li>T. Kudo and J. Richardson, <em>SentencePiece</em>, EMNLP 2018.</li>
  <li>L. Xue et al., <em>ByT5</em>, TACL 2022; J. H. Clark et al., <em>CANINE</em>, TACL 2022.</li>
  <li>K. Slagle, <em>SpaceByte</em>, NeurIPS 2024; L. Yu et al., <em>MEGABYTE</em>, NeurIPS 2023.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer (BLT)</em>, arXiv:2412.09871, 2024.</li>
  <li>B. Lester et al., <em>Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments</em>, arXiv:2404.03626, 2024.</li>
  <li>W. Xia et al., <em>FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication</em>, USENIX ATC 2016.</li>
  <li>Preprint, <em>FHRR and Quantized Phase Representations</em>, arXiv:2604.25939, 2026; <em>Chunk Reuse and Retrieval Under Document Edits</em>, arXiv:2610.31019, 2026.</li>
  <li>P. Rust et al., <em>PIXEL</em>, ICLR 2023; C. Xiao et al., <em>InfLLM</em>, NeurIPS 2024.</li>
  <li>Summer110622, <em>PixelOmni / Pixel</em> (commit 1225dbc), GitHub, 2026.</li>
</ol>"""


def build_p0p1_table(p01: dict):
    c = p01["configs"]
    order = [
        ("fixed24_mean", "Fixed-24B + MeanPool (ref)"),
        ("fixed5_strict_mean", "Fixed-5B (strict) + MeanPool"),
        ("fixed5_utf8_mean", "Fixed-5B (UTF-8) + MeanPool"),
        ("fixed5_utf8_su2", "Fixed-5B (UTF-8) + Hybrid SU(2)"),
        ("ecpbc_mean", "E-CPBC + MeanPool"),
        ("ecpbc_su2", "<strong>E-CPBC + Hybrid SU(2)</strong>"),
    ]
    rows = []
    for key, label in order:
        r = c[key]
        p1 = r["per_edit"]["prefix_1b_ins"]
        mi = r["per_edit"]["mid_ins"]
        md = r["per_edit"]["mid_del"]
        mr = r["per_edit"]["mid_rep"]
        dmed = f"{p1['resync_dist_median_B']:.1f}B" if p1["resync_dist_median_B"] is not None else "∞"
        rows.append([
            label,
            f"{r['pre_top1_pct']:.1f}%",
            f"{p1['post_top1_pct']:.1f}% ({p1['boundary_f1']:.3f} / {dmed})",
            f"{mi['post_top1_pct']:.1f}%",
            f"{md['post_top1_pct']:.1f}%",
            f"{mr['post_top1_pct']:.1f}%",
            f"{r['rep_ascii_counterexample_f1']:.3f}",
            f"{r['anagram_disc_pct']:.0f}%",
            f"{r['revocation_leak_pct']:.1f}%",
        ])
    return rows


def build_en_v03(e0, e1, ab, hyb, p01):
    f1, f2, f3, f4 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    t_ab = build_ablation_table(ab, hyb)
    t_p01 = build_p0p1_table(p01)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC (v0.3)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Measuring Edit Robustness and Order-Preserving Compression in Byte-Level Language Models with Persistent Memory</h1>
    <div class="subtitle">Preprint v0.3 · 2×2 Boundary×Phase Decomposition, Multi-Edit Retrieval, Counterexample &amp; Non-Abelian SU(2)+MeanPool</div>
    <div class="meta">Preprint v0.3 (Concept DOI: 10.5281/zenodo.25148415) · Standalone Lean 4.36.0 (Theorems P5-1..P5-4, 500 lines, 0 sorry, Zero Mathlib)</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>When a language model relies on persistent external KV memory (e.g., RPER [2, 3]), local document edits can shift fixed-width byte frames and invalidate downstream retrieval keys. We study <strong>Phase-CP + E-CPBC</strong>, combining (1) entropy-budgeted patching (<strong>E-CPBC</strong>) with a UTF-8 continuation guard and session hard-flush, (2) unit-norm phase encoding—upgraded from commutative U(1) to <strong>Hybrid Non-Abelian SU(2) Unit-Quaternion + MeanPool</strong>—and (3) a cross-boundary local byte decoder, alongside four standalone Lean 4.36.0 structural theorems (500 lines, 0 sorry). In 3-seed Gate E1 (EN/JA/Code), E-CPBC achieves <strong>99.87% boundary re-sync</strong> and <strong>64.44% post-edit RPER Top-1</strong> under 1-byte prefix insertion vs. fixed-24B packing's <strong>0.0% / 18.81%</strong> (3.43×), lowers BPB by <strong>1.140–1.873</strong> vs. fixed-24B, and compresses <strong>5.14 B/concept</strong> (2.41× BPE's 2.13 B/token across 3 domains; EN 5.00 vs. 2.14 = 2.34×), while trailing BPE by +0.033 (EN), +0.514 (JA), and +0.104 (Code) BPB. Addressing key methodological questions in v0.3: (a) we explicitly prove a <strong>constant-entropy counterexample</strong> showing unconditional re-sync does <em>not</em> hold on repetitive streams (empirically <code>0.000</code> F1 on repetitive ASCII), framing edit robustness conditionally on natural variable-entropy text; (b) a new <strong>2×2 factorial edit-retrieval study</strong> (<code>{{Fixed-5B, E-CPBC}} × {{MeanPool, Hybrid SU(2)}}</code> across prefix-insert, mid-insert, mid-delete, and mid-replace) isolates boundary vs. representation effects: E-CPBC boundaries drive <strong>+34.7 to +61.3 pp</strong> post-edit Top-1 recovery over Fixed-5B under mid-document edits (<code>12–16% → 50–74%</code>), while <strong>Hybrid SU(2)+MeanPool</strong> adds <strong>+3.6 to +5.0 pp</strong> retrieval accuracy, <strong>100.0%</strong> anagram discrimination (vs. 0.0% for MeanPool/U(1)), <strong>0.0%</strong> L=2..16 collisions, and <strong>0.0%</strong> revoked-session leakage.</p>
  </div>

  <h2>1. Introduction &amp; Related Work</h2>
  <p>Our central question is empirical: <em>under a matched compute budget, can a byte-level language model continue retrieving unmodified spans from persistent external memory after local edits, and how much of that gain comes from adaptive boundaries vs. phase representations?</em> Prior work spans subword tokenizers (<strong>BPE</strong> [5], <strong>SentencePiece</strong> [6]), raw byte models (<strong>ByT5/CANINE</strong> [7]), dynamic patching (<strong>SpaceByte/MEGABYTE</strong> [8], <strong>BLT</strong> [9]), arithmetic-coded iso-information segments (<strong>Equal-Info Windows</strong> [10]), content-defined chunking (<strong>FastCDC</strong> [11]), quantized phase binding (<strong>FHRR</strong> [12]), edit-aware chunk reuse [12], and pixel/RGB byte packing (<strong>PIXEL</strong> [13], <strong>PixelOmni</strong> [14]). Unlike Equal-Info Windows (which segments arithmetic code lengths) and BLT (which thresholds next-byte predictive entropy), E-CPBC accumulates causal byte self-information with a strict UTF-8 guard and couples patch boundaries directly to external KV-memory keys (InfLLM [13], RPER [2, 3]). Throughout, we strictly separate <em>partition reversibility</em> (exact byte concatenation), <em>encoder injectivity</em> (order discrimination), and <em>learned decoding exact match</em>.</p>

  <h2>2. Architecture, Counterexample &amp; Formal Invariants (Lean 4.36.0)</h2>
  <p><strong>Counterexample to Unconditional Re-Sync &amp; Conditional Tail Bound.</strong> Consider a constant-information ASCII stream where every byte has self-information <em>h &gt; 0</em> and budget <em>B = 4h</em> with post-cut reset: boundaries occur at <code>4k</code>, and inserting one byte of cost <em>h</em> shifts mapped original boundaries to <code>4k+1</code> while new boundaries stay at <code>4k</code>—never re-syncing (confirmed in Table 5: <code>RepASCII F1 = 0.000</code>). Conditionally, if over any window of width <em>w</em> after an edit the re-sync probability given prior non-sync is at least <em>p &gt; 0</em>, then <code>Pr(T &gt; kw) ≤ (1 − p)<sup>k</sup></code> and <code>E[T] ≤ w/p</code> (note: verifying this condition theoretically for E-CPBC remains open). Similarly, Theorem P5-4 bounds total patches as <code>M ≤ ⌊H<sub>tot</sub>/B⌋ + F</code> where <code>F ≤ S</code> counts forced end-of-session flushes.</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1: Architecture"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC adaptive patching, Phase-CP encoding, and cross-boundary local decoding; (02) Edit-induced frame shift vs. external RPER key retrieval.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 2: Prefix Insertion"/>
    <div class="caption"><strong>Figure 2.</strong> 1-byte prefix insertion on natural text: fixed 24B frames shift every downstream boundary (0.0% re-sync), whereas E-CPBC absorbs the shift and re-locks (99.87% re-sync, 0 UTF-8 splits).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 3: Phase Geometry"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Unit-circle Phase-CP geometry (upgraded to non-commutative SU(2) quaternions in v0.2/v0.3); (02) Cross-boundary local decoder and speculative verification.</div>
  </div>
  {html_table(["#", "Lean 4.36.0 Theorem (Paper5_PhaseCP_ECPBC_Proofs.lean)", "Verified Algebraic / Structural Scope (500 lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Structural invariants verified in standalone Lean 4.36.0. Proofs cover algebraic/structural hygiene only—not unconditional re-sync or BPB convergence.")}

  <h2>3. Empirical Evaluation: Gate E1, 9-Experiment Ablations &amp; v0.3 2×2 Edit Study</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 4: Gate E1 Results"/>
    <div class="caption"><strong>Figure 4.</strong> 3-seed Gate E1 results (color-unified): (01) 3-domain lossless BPB; (02) 1-byte prefix insertion re-sync &amp; post-edit RPER Top-1; (03) Bytes per backbone step.</div>
  </div>
  {html_table(["Model Arm (Gate E1, 3 Seeds × 2,000 Steps)", "Params", "English BPB ↓", "Japanese BPB ↓", "Code BPB ↓", "Bytes/Unit (3-Dom)", "Decode Speed (E0)"], t_bpb, "<strong>Table 2.</strong> Gate E1 3-seed lossless BPB and Gate E0 decode speed (+4.1% E-CPBC param gap; 3-domain mean 5.14 vs. 2.13 BPE = 2.41×; EN-only 5.00 vs. 2.14 = 2.34×).")}
  {html_table(["1-Byte Prefix Insertion (Gate E1, 3 Seeds)", "Boundary Re-Sync", "Key Cosine (All/Synced)", "Post-Edit RPER Top-1", "Assessment"], t_shift, "<strong>Table 3.</strong> Gate E1 prefix-insertion test. Note: 0.9983 is mean cosine across all downstream spans (incl. 0.13% un-synced); synced-only spans score 1.0000.")}
  {html_table(["Encoder Ablation (1,200 Steps, 4 Domains)", "A1 Perm (Cos)", "A5 L=2 Coll", "EN ↓", "JA ↓", "Code ↓", "Math ↓", "A4 ΔBPB(h=0)", "A7 Train"], t_ab, "<strong>Table 4.</strong> 9-experiment ablation suite (A1–A9). Hybrid SU(2)+MeanPool achieves 100% anagram discrimination, 0.0% L=2..16 collisions, fastest E-CPBC training (38.1s), and #1 Code BPB.")}

  <h3>3.1 v0.3 P0+P1 Controlled 2×2 Decomposition: Boundary vs. Representation Under 4 Edit Types</h3>
  <p>To strictly separate boundary contribution from representation contribution on identical natural EN/JA/Code documents with span-ID ground truth independent of patch numbering (Table 5), we evaluate <code>{{Fixed-5B, E-CPBC}} × {{MeanPool, Hybrid SU(2)}}</code> across four edit types plus the repetitive ASCII counterexample and 3/12 session revocation. <strong>Finding 1 (Boundary dominates mid-document edit recovery)</strong>: under mid-insert/delete/replace, Fixed-5B collapses to <code>12.2–16.2%</code> regardless of encoder, whereas E-CPBC jumps to <code>50.1–73.5%</code> (<strong>+34.7 to +61.3 pp</strong>; prefix-insert Boundary F1 <code>0.758</code> vs. <code>0.331</code>, median 3-boundary re-sync distance <code>45.5 B</code>). <strong>Finding 2 (Hybrid SU(2) adds consistent retrieval + order gains)</strong>: over E-CPBC MeanPool, Hybrid SU(2) improves every edit condition by <strong>+3.6 to +5.0 pp</strong> while lifting anagram discrimination from <strong>0.0% to 100.0%</strong>. <strong>Finding 3 (Counterexample &amp; Revocation)</strong>: repetitive ASCII yields <code>0.000</code> F1 across all methods (confirming Section 2), and −∞ score masking enforces <strong>0.0%</strong> revoked-session leakage.</p>
  {html_table(["2×2 Config (EN/JA/Code, Fixed Span IDs)", "Pre Top-1", "1B-Ins (F1 / Med-d)", "Mid-Ins", "Mid-Del", "Mid-Rep", "RepASCII F1", "Anagram", "Rev Leak"], t_p01, "<strong>Table 5 (v0.3 P0+P1).</strong> Exact 2×2 decomposition isolating E-CPBC boundary gains (+35–61 pp mid-edits) and Hybrid SU(2) representation gains (+3.6–5.0 pp retrieval, 100% order sensitivity).")}

  <h2>4. Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.3 Limitations</strong>: (1) Wall-clock training/decoding still trails BPE (38.1s vs. 20.1s; 2.9 vs. 8.2 KB/s fixed-24B) due to sequential local GRU decoding; fused CUDA kernels and higher speculative acceptance are needed. (2) BPE remains lower in BPB across EN (+0.033), JA (+0.514), and Code (+0.104) at 4.8–6.7M scale. (3) Unconditional re-sync fails on constant-entropy/repetitive streams (Table 5, F1=0.000). (4) Scaling to 50M+ parameters and FLOP-matched training remain future work.
  </div>
  <p><strong>Conclusion</strong>: Controlled 2×2 decomposition confirms that E-CPBC adaptive boundaries drive the primary edit-robustness gain (+35–61 pp under mid-document edits) while Hybrid Non-Abelian SU(2)+MeanPool adds +3.6–5.0 pp retrieval accuracy, 100% permutation discrimination, and 0.0% collisions—providing an honest, quantitatively bounded foundation for tokenizer-free persistent-memory language models.</p>

  <h2>References</h2>
  {REFS_V03}
</body></html>"""


def build_ja_v03(e0, e1, ab, hyb, p01):
    f1, f2, f3, f4 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    t_ab = build_ablation_table(ab, hyb)
    t_p01 = build_p0p1_table(p01)
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC (v0.3)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP and E-CPBC: Measuring Edit Robustness and Order-Preserving Compression in Byte-Level Language Models with Persistent Memory</h1>
    <div class="subtitle">プレプリント v0.3：2×2 境界×表現分解・4 種編集検索・反例明示および非可換 SU(2)+MeanPool 検証</div>
    <div class="meta">Preprint v0.3 (Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-4, 500 行, 0 sorry, Mathlib 非依存）</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>永続外部 KV 記憶（RPER [2, 3] 等）を用いる言語モデルでは、文書の局所編集による固定幅パッチのズレが下流の検索鍵を破壊する。本稿では、①UTF-8 継続保護つき適応パッチャー（<strong>E-CPBC</strong>）、②単位ノルム位相符号化（可換 U(1) から <strong>非可換 Hybrid SU(2) 単位クォータニオン＋MeanPool</strong> へ拡張）、③境界跨ぎローカル復号器を検証し、4 構造定理を独立 Lean 4.36.0 で機械検証した。Gate E1（3 seed）では先頭 1B 挿入下で <strong>境界再同期 99.87%・編集後 RPER Top-1 64.44%</strong>（固定 24B 方式 0.0% / 18.81% 比 3.43 倍）、固定 24B 比で BPB を 1.140–1.873 改善し、3 ドメイン平均 <strong>5.14 B/単位</strong>（BPE 2.13 比 2.41 倍；英語単体 5.00 対 2.14 = 2.34 倍）を達成する一方、BPE 対比の BPB 差（英語 +0.033・日本語 +0.514・Python +0.104）を誠実に報告する。さらに v0.3 では、①一定情報量ストリームに対する<strong>無条件再同期の反例</strong>（反復 ASCII で F1=<code>0.000</code>）を明示し、②新規の <strong>2×2 因子分解実験</strong>（<code>{{Fixed-5B, E-CPBC}} × {{MeanPool, Hybrid SU(2)}}</code>、4 種編集）により、文書途中編集での検索回復は主に E-CPBC 境界が担い（<strong>+34.7〜+61.3 pp</strong>：12–16% → 50–74%）、Hybrid SU(2) がさらに <strong>+3.6〜+5.0 pp の検索向上・100.0% 順列識別・衝突 0.0%・撤回漏洩 0.0%</strong> を上乗せすることを定量分離した。</p>
  </div>

  <h2>1. 序論・関連研究</h2>
  <p>本稿が問うのは、<em>「同一計算予算で、局所編集後も未変更内容を同一の外部記憶から検索できるか、またその改善のうち境界決定と位相表現が各どれだけ寄与するか」</em>である。関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・SpaceByte/MEGABYTE [8]・BLT [9]・Equal-Info Windows [10]・FastCDC [11]・FHRR 量子化位相表現 [12]・文書改訂チャンク再利用 [12]・PIXEL/InfLLM [13]・PixelOmni [14] を整理し、分割の可逆性・符号の単射性・学習復号の完全一致率を厳密に区別する。</p>

  <h2>2. アーキテクチャ・無条件再同期の反例・Lean 4.36.0 構造定理</h2>
  <p><strong>反例と条件付き再同期距離上界：</strong>各バイトの自己情報量が一定 <em>h &gt; 0</em>・予算 <em>B=4h</em>（分割後リセット）の反復 ASCII 列では、先頭 1B 挿入により元境界 <code>4k+1</code> と新境界 <code>4k</code> が永続的にズレて再同期しない（Table 5 実測 <code>RepASCII F1=0.000</code>）。条件付きに、幅 <em>w</em> の区間ごとに未同期履歴下での再同期確率が <em>p &gt; 0</em> 以上なら <code>Pr(T &gt; kw) ≤ (1−p)<sup>k</sup></code>、<code>E[T] ≤ w/p</code> が成り立つ（E-CPBC でこの仮定が成立することは未証明）。総パッチ数は強制分割数 <code>F ≤ S</code> を分けて <code>M ≤ ⌊H<sub>tot</sub>/B⌋ + F</code> で抑えられる。</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC 適応パッチング・Phase-CP 符号化・境界跨ぎ復号、(02) 局所編集シフトと外部 RPER 鍵安定性。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 2"/>
    <div class="caption"><strong>Figure 2.</strong> 自然文での先頭 1B 挿入：固定 24B は全面ズレ（0.0%）、E-CPBC は Patch 1 以降で再同期（99.87%、UTF-8 破損 0）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 3"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Phase-CP 幾何（v0.2/v0.3 で非可換 SU(2) へ拡張）、(02) 境界跨ぎローカル復号と投機検証。</div>
  </div>
  {html_table(["#", "Lean 4.36.0 定理 (Paper5_PhaseCP_ECPBC_Proofs.lean)", "検証済み構造・代数範囲（500 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> Lean 4.36.0 構造定理（無条件再同期や BPB 収束ではなく代数・構造不変量のみを保証）。")}

  <h2>3. 実測評価：Gate E1・9 実験アブレーション・v0.3 2×2 編集検索分解</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 4"/>
    <div class="caption"><strong>Figure 4.</strong> Gate E1（3 seed, 全パネル色統一）：(01) 3 ドメイン BPB、(02) 先頭 1B 挿入再同期＆RPER 想起、(03) 圧縮バイト数。</div>
  </div>
  {html_table(["手法 (Gate E1, 3 Seed × 2,000 Steps)", "パラメータ", "英語 BPB ↓", "日本語 BPB ↓", "コード BPB ↓", "バイト/単位 (3言語)", "復号速度 (E0)"], t_bpb, "<strong>Table 2.</strong> Gate E1 3-seed 無損失 BPB・圧縮率（3 言語平均 5.14 対 2.13 = 2.41×；英語単体 5.00 対 2.14 = 2.34×）。")}
  {html_table(["先頭 1B 挿入試験 (Gate E1, 3 Seed)", "境界再同期率", "鍵コサイン (全体/再同期)", "編集後 RPER Top-1", "評価"], t_shift, "<strong>Table 3.</strong> 0.9983 は全下流スパン平均（未同期 0.13% 含む）、再同期一致スパンのみでは 1.0000。")}
  {html_table(["エンコーダ比較 (1,200 Steps, 4 ドメイン)", "A1 順列 (Cos)", "A5 L=2 衝突", "EN ↓", "JA ↓", "Code ↓", "Math ↓", "A4 ΔBPB", "A7 学習"], t_ab, "<strong>Table 4.</strong> 全 9 実験アブレーション（A1–A9）。Hybrid SU(2)+MeanPool が順列識別 100%・衝突 0%・最速 38.1s・Code 1 位を達成。")}

  <h3>3.1 v0.3 P0+P1 統制 2×2 分解：4 種編集における境界寄与 vs 表現寄与</h3>
  <p>パッチ番号に依存しない固定スパン ID を用いた同一文書（EN/JA/Code）上の 2×2 実験（Table 5）により寄与を厳密分離した。<strong>①境界決定が途中編集回復の主因</strong>：途中挿入・削除・置換で Fixed-5B は表現によらず <code>12.2–16.2%</code> へ崩壊する一方、E-CPBC は <code>50.1–73.5%</code>（<strong>+34.7〜+61.3 pp</strong>、先頭 1B 挿入の境界 F1 <code>0.758</code>、連続 3 境界再同期距離中央値 <code>45.5 B</code>）を維持する。<strong>②Hybrid SU(2) の独立上乗せ</strong>：E-CPBC 上で MeanPool を Hybrid SU(2) に換えると全編集条件で <strong>+3.6〜+5.0 pp</strong> 向上し、アナグラム識別が <strong>0.0% → 100.0%</strong> へ跳躍する。<strong>③反例と撤回</strong>：反復 ASCII は全方式 F1=<code>0.000</code>、−∞ スコアマスクによる撤回漏洩は <strong>0.0%</strong> を確認した。</p>
  {html_table(["2×2 構成 (EN/JA/Code, 固定スパン ID)", "編集前 Top-1", "先頭1B (F1 / 距離)", "途中挿入", "途中削除", "途中置換", "反復ASCII F1", "順列識別", "撤回漏洩"], t_p01, "<strong>Table 5 (v0.3 P0+P1).</strong> 境界寄与（+35–61 pp）と Hybrid SU(2) 表現寄与（+3.6–5.0 pp・順列識別 100%）の厳密分離。")}

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>v0.3 の明示的限界</strong>：(1) ローカル GRU 逐次復号のため実時間速度は BPE・固定 24B に劣る（融合 CUDA カーネルが課題）。(2) 小規模 4.8–6.7M では英語（+0.033）・日本語（+0.514）・コード（+0.104）とも BPE が BPB で優位。(3) 一定情報量の反復列では再同期しない（Table 5, F1=0.000）。(4) 50M+ 規模および FLOPs 一致比較は次段階課題。
  </div>
  <p><strong>結論</strong>：2×2 因子分解により、E-CPBC 適応境界が文書途中編集での外部記憶検索回復（+35–61 pp）の主因であり、Hybrid 非可換 SU(2)+MeanPool がさらに +3.6–5.0 pp の検索精度・100% 順列識別・衝突 0.0% を加えることを実証した。</p>

  <h2>References</h2>
  {REFS_V03}
</body></html>"""


def render(html_str: str, pdf_path: Path):
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v03.html"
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
    p01 = json.loads((SCRIPT_DIR / "results_paper5_v03_p0_p1.json").read_text(encoding="utf-8"))
    render(build_en_v03(e0, e1, ab, hyb, p01), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_3_en.pdf")
    render(build_ja_v03(e0, e1, ab, hyb, p01), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_3.pdf")


if __name__ == "__main__":
    main()
