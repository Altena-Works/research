---
title: "Phase-CP and E-CPBC: Measuring Edit Robustness and Order- Preserving Compression in Byte-Level Language Models with Persistent Memory"
topic: "phase-cp-ecpbc"
version: "v0.3"
lang: "ja"
pdf: "Phase_CP_ECPBC_v0_3_ja.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, edit-resync, byte-patching, lean4]
---

# Phase-CP and E-CPBC: Measuring Edit Robustness and Order- Preserving Compression in Byte-Level Language Models with Persistent Memory

プレプリント v0.3：2×2 境界×表現分解・4 種編集検索・反例明示および非可換 SU(2)+MeanPool 検証

Preprint v0.3 (Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-4, 500 行, 0 sorry, Mathlib 非依存）

ABSTRACT

永続外部 KV 記憶（RPER [2, 3] 等）を用いる言語モデルでは、文書の局所編集による固定幅パッチのズレが下流の検索鍵を破 壊する。本稿では、①UTF-8 継続保護つき適応パッチャー（E-CPBC）、②単位ノルム位相符号化（可換 U(1) から 非可換 Hybrid SU(2) 単位クォータニオン＋MeanPool へ拡張）、③境界跨ぎローカル復号器を検証し、4 構造定理を独立 Lean 4.36.0 で機械検証した。Gate E1（3 seed）では先頭 1B 挿入下で 境界再同期 99.87%・編集後 RPER Top-1 64.44%（固定 24B 方式 0.0% / 18.81% 比 3.43 倍）、固定 24B 比で BPB を 1.140–1.873 改善し、3 ドメイン平均 5.14 B/単位（BPE 2.13 比 2.41 倍；英語単体 5.00 対 2.14 = 2.34 倍）を達成する一方、BPE 対比の BPB 差（英語 +0.033・日本語 +0.514・Python +0.104）を誠実に報告する。さらに v0.3 では、①一定情報量ストリームに対する無条件再同期の反例（反復 ASCII で F1= 0.000 ）を明示し、②新規の 2×2 因子分解実験（{Fixed-5B, E-CPBC} × {MeanPool, Hybrid SU(2)} 、4 種編集）によ り、文書途中編集での検索回復は主に E-CPBC 境界が担い（+34.7〜+61.3 pp：12–16% → 50–74%）、Hybrid SU(2) がさらに +3.6〜+5.0 pp の検索向上・100.0% 順列識別・衝突 0.0%・撤回漏洩 0.0% を上乗せすることを定量分離した。

## 1. 序論・関連研究

本稿が問うのは、「同一計算予算で、局所編集後も未変更内容を同一の外部記憶から検索できるか、またその改善のうち境界決 定と位相表現が各どれだけ寄与するか」である。関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・ SpaceByte/MEGABYTE [8]・BLT [9]・Equal-Info Windows [10]・FastCDC [11]・FHRR 量子化位相表現 [12]・文書改訂チャン ク再利用 [12]・PIXEL/InfLLM [13]・PixelOmni [14] を整理し、分割の可逆性・符号の単射性・学習復号の完全一致率を厳密に

区別する。

## 2. アーキテクチャ・無条件再同期の反例・Lean 4.36.0 構造定理

反例と条件付き再同期距離上界：各バイトの自己情報量が一定 h > 0・予算 B=4h（分割後リセット）の反復 ASCII 列では、先

頭 1B 挿入により元境界 4k+1 と新境界 4k が永続的にズレて再同期しない（Table 5 実測 RepASCII F1=0.000 ）。条件付きに、

幅 w の区間ごとに未同期履歴下での再同期確率が p > 0 以上なら Pr(T > kw) ≤ (1−p)k 、E[T] ≤ w/p が成り立つ（E-CPBC で この仮定が成立することは未証明）。総パッチ数は強制分割数 F ≤ S を分けて M ≤ ⌊Htot/B⌋ + F で抑えられる。

Figure 1. (01) E-CPBC 適応パッチング・Phase-CP 符号化・境界跨ぎ復号、(02) 局所編集シフトと外部 RPER 鍵安定性。

| なら | Pr(T > kw) ≤ (1−p)k |  |  | 、 | E[T] ≤ w/p |  |
| --- | --- | --- | --- | --- | --- | --- |
| F ≤ S |  | を分けて | M ≤ ⌊H /B⌋ + F tot |  |  | で抑え |

Figure 2. 自然文での先頭 1B 挿入：固定 24B は全面ズレ（0.0%）、E-CPBC は Patch 1 以降で再同期（99.87%、UTF-8 破損 0）。

Figure 3. (01) Phase-CP 幾何（v0.2/v0.3 で非可換 SU(2) へ拡張）、(02) 境界跨ぎローカル復号と投機検証。

Table 1. Lean 4.36.0 構造定理（無条件再同期や BPB 収束ではなく代数・構造不変量のみを保証）。

# Lean 4.36.0 定理 (Paper5_PhaseCP_ECPBC_Proofs.lean) 検証済み構造・代数範囲（500 行, 0 sorry, Mathlib 非依存）

Theorem P5-1

phase_cp_unit_norm_and_common_byte_cancel Brahmagupta–Fibonacci ring closure: unit norm ≡ 1 for arbitrary length K & common-byte phase cancellation

Theorem P5-2

utf8_continuation_guard_preserves_char_boundaries Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF- 8 splits across all patches

Theorem P5-3

hard_flush_lossless_bijection_and_revocation_isolation Exact lossless flatten bijection & session hard-flush preventing cross- session revocation contamination

Theorem P5-4

iso_info_patch_count_upper_bound Division-free bound M_ent · B ≤ H_tot linking RSI entropy reduction directly to compression gain

## 3. 実測評価：Gate E1・9 実験アブレーション・v0.3 2×2 編集検索分解

Figure 4. Gate E1（3 seed, 全パネル色統一）：(01) 3 ドメイン BPB、(02) 先頭 1B 挿入再同期＆RPER 想起、(03) 圧縮バイト数。

Table 2. Gate E1 3-seed 無損失 BPB・圧縮率（3 言語平均 5.14 対 2.13 = 2.41×；英語単体 5.00 対 2.14 = 2.34×）。

手法 (Gate E1, 3 Seed × 2,000 Steps) パラメータ 英語 BPB ↓ 日本語 BPB ↓ コード BPB ↓ バイト/単位 (3言語) 復号速度 (E0)

Byte-Level LM 6.41M 2.709 ± 0.011 2.553 ± 0.044 3.207 ± 0.057 1.00 B/step 691 B/s (1.0×)

Lossless Byte-BPE (V=4096) 6.40M 2.551 ± 0.058 1.740 ± 0.060 3.164 ± 0.033 2.13 B/tok — (vocab-bound)

PixelOmni (Fixed 24B + 3B RGB) 6.41M 4.091 ± 0.011 4.127 ± 0.041 4.408 ± 0.012 24.0 B/chunk 8241 B/s (11.9×)

Phase-CP + E-CPBC (Proposed) 6.67M (+4.1%) 2.584 ± 0.018 2.254 ± 0.034 3.268 ± 0.005 5.14 B/concept 2917 B/s (4.22×)

Table 3. 0.9983 は全下流スパン平均（未同期 0.13% 含む）、再同期一致スパンのみでは 1.0000。

先頭 1B 挿入試験 (Gate E1, 3 Seed) 境界再同期率 鍵コサイン (全体/再同期) 編集後 RPER Top-1 評価

PixelOmni (Fixed 24B Packing) 0.00% ± 0.00% 0.65 ± 0.01 18.81% ± 3.44% Phase collapse on 1B insert

Phase-CP + E-CPBC (Proposed) 99.87% ± 0.00% 1.0000 ± 0.0000 64.44% ± 0.11% 3.43× RPER recall, 0 UTF-8 splits

Table 4. 全 9 実験アブレーション（A1–A9）。Hybrid SU(2)+MeanPool が順列識別 100%・衝突 0%・最速 38.1s・Code 1 位を達成。

エンコーダ比較 (1,200 Steps, 4 ドメイン) A1 順列 (Cos) A5 L=2 衝突 EN ↓ JA ↓ Code ↓ Math ↓ A4 ΔBPB A7 学習

Byte-BPE Baseline (V=4096, 6.40M) N/A N/A 2.793 2.436 3.381 2.375 — 20.12s

Mean Pooling (4.85M) 0% (1.00) 8.2% 2.870 2.762 3.454 2.534 +2.02 62.92s

Abelian U(1) Phase-CP (4.83M) 0% (1.00) 8.2% 2.900 2.807 3.469 2.556 +2.00 43.09s

Pure Non-Abelian SU(2) (4.85M) 100% (0.11) 0.0% 3.089 2.893 3.598 2.696 +2.72 49.42s

Hybrid SU(2) + MeanPool (4.88M) 100% (0.48) 0.0% 2.949 2.800 3.447 2.528 +2.12 38.14s

Local 1-L Transformer (4.95M) 100% (0.997) 8.2% 2.865 2.740 3.467 2.439 +2.49 43.52s

### 3.1 v0.3 P0+P1 統制 2×2 分解：4 種編集における境界寄与 vs 表現寄与

パッチ番号に依存しない固定スパン ID を用いた同一文書（EN/JA/Code）上の 2×2 実験（Table 5）により寄与を厳密分離し

た。①境界決定が途中編集回復の主因：途中挿入・削除・置換で Fixed-5B は表現によらず 12.2–16.2% へ崩壊する一方、E- CPBC は 50.1–73.5% （+34.7〜+61.3 pp、先頭 1B 挿入の境界 F1 0.758 、連続 3 境界再同期距離中央値 45.5 B ）を維持す

る。②Hybrid SU(2) の独立上乗せ：E-CPBC 上で MeanPool を Hybrid SU(2) に換えると全編集条件で +3.6〜+5.0 pp 向上 し、アナグラム識別が 0.0% → 100.0% へ跳躍する。③反例と撤回：反復 ASCII は全方式 F1= 0.000 、−∞ スコアマスクによ

る撤回漏洩は 0.0% を確認した。

Table 5 (v0.3 P0+P1). 境界寄与（+35–61 pp）と Hybrid SU(2) 表現寄与（+3.6–5.0 pp・順列識別 100%）の厳密分離。

2×2 構成 (EN/JA/Code, 固定スパン ID)

編集前 Top- 1 先頭1B (F1 / 距離) 途中挿 入

途中削 除

途中置 換

反復ASCII F1

順列識 別 撤回漏洩

Fixed-24B + MeanPool (ref) 98.1% 98.1% (0.000 / ∞) 61.7% 94.4% 94.4% 0.000 0% 0.0%

Fixed-5B (strict) + MeanPool 88.0% 50.8% (0.000 / ∞) 17.6% 16.7% 32.7% 0.000 0% 0.0%

Fixed-5B (UTF-8) + MeanPool 86.3% 58.9% (0.331 / 6.0B) 16.2% 15.4% 16.2% 0.000 0% 0.0%

Fixed-5B (UTF-8) + Hybrid SU(2) 87.6% 68.6% (0.331 / 6.0B) 12.2% 13.9% 12.2% 0.000 100% 0.0%

E-CPBC + MeanPool 81.1% 71.4% (0.758 / 45.5B) 69.0% 50.1% 51.2% 0.000 0% 0.0%

E-CPBC + Hybrid SU(2) 84.6% 75.0% (0.758 / 45.5B) 73.5% 54.2% 56.2% 0.000 100% 0.0%

## 4. 限界と結論

v0.3 の明示的限界：(1) ローカル GRU 逐次復号のため実時間速度は BPE・固定 24B に劣る（融合 CUDA カーネルが課題）。(2) 小規模 4.8–6.7M では英語（+0.033）・日本語（+0.514）・コード（+0.104）とも BPE が BPB で優位。(3) 一定情報量の反復列では再同期しない（Table 5, F1=0.000）。(4) 50M+ 規模および FLOPs 一致比較は次段階課題。

結論：2×2 因子分解により、E-CPBC 適応境界が文書途中編集での外部記憶検索回復（+35–61 pp）の主因であり、Hybrid 非

可換 SU(2)+MeanPool がさらに +3.6–5.0 pp の検索精度・100% 順列識別・衝突 0.0% を加えることを実証した。

## References

8. K. Slagle, SpaceByte, NeurIPS 2024; L. Yu et al., MEGABYTE, NeurIPS 2023.

1. Altena, Do Language Models Dream of Negative Space? (v0.8), Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.

9. A. Pagnoni et al., Byte Latent Transformer (BLT), arXiv:2412.09871, 2024.

2. Altena, Revocable Persistent External Recall (RPER), Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.

10. B. Lester et al., Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments, arXiv:2404.03626, 2024.

3. Altena, Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.

11. W. Xia et al., FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication, USENIX ATC 2016.

4. Altena, Exogenous-Grounded Closed-Loop Recursive Self-Improvement, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.

12. Preprint, FHRR and Quantized Phase Representations, arXiv:2604.25939, 2026; Chunk Reuse and Retrieval Under Document Edits, arXiv:2610.31019, 2026.

5. R. Sennrich, B. Haddow, and A. Birch, Neural Machine Translation of Rare Words with Subword Units (BPE), ACL 2016.

13. P. Rust et al., PIXEL, ICLR 2023; C. Xiao et al., InfLLM, NeurIPS 2024.

6. T. Kudo and J. Richardson, SentencePiece, EMNLP 2018.

14. Summer110622, PixelOmni / Pixel (commit 1225dbc), GitHub, 2026.

7. L. Xue et al., ByT5, TACL 2022; J. H. Clark et al., CANINE, TACL 2022.
