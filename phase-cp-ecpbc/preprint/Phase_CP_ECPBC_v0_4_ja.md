---
title: "Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval"
topic: "phase-cp-ecpbc"
version: "v0.4"
lang: "ja"
pdf: "Phase_CP_ECPBC_v0_4_ja.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, small-angle, int4-quantization, edit-resync, byte-patching, lean4]
---

Phase-CP ＆ E-CPBC (v0.4)
# Phase-CP and E-CPBC: Small-Angle SU(2) Key Geometry, Equal-Byte-Budget Quantization, and Edit-Robust Multilingual Byte Retrieval

プレプリント v0.4：微小角 SU(2) 鍵幾何の閉形式検証・16B INT4 量子化・実多言語 EN/JA/Python 検索・Lean 4.36.0 定理 P5-1..P5-6

Preprint v0.4 (Archive Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-6, 690 行, 0 sorry, Mathlib 非依存）

## Abstract

永続外部 KV 記憶（RPER [2, 3] 等）では、局所編集に対する耐性とバイト順序の識別性を同時に満たす鍵幾何が必要である。本稿 **v0.4** は、v0.3 までの Gate E1（3 seed：先頭 1B 挿入再同期 99.87%、RPER Top-1 64.44% 対 18.81%、5.14 B/単位）および 2×2 分解実験を基盤に、非可換 **Phase-CP** 鍵の幾何・量子化・実多言語検索を体系化し、独立 Lean 4.36.0 定理群を 6 系統（P5-1..P5-6、690 行、0 sorry、Mathlib 非依存）へ拡張した。①**Stage A1**（10,000 × 16B）では微小角単位クォータニオン積 `q(b) = cos θ + sin θ · u_b` の厳密閉形式（1B 置換 `cos²θ`・隣接入替 `1 − (4/3)sin⁴θ`）を証明・実証し、`θ=0.5 rad` で理論値 `0.77015 / 0.92956` に対し実測 `0.77033 / 0.92957`、負例マージン **+0.75490**、**TPR@1%FPR 100.0%**、`AABB/BBAA` 衝突 **0/10,000** を達成（S¹・純虚四元数・量子化トーラスは全て **10,000/10,000** 衝突）。②**Stage A2** では同一バイト予算比較で **8ch INT4（16 B/key：64B FP16 比 4 倍圧縮）** が **100.0% TPR@1%FPR**（`Δ=+0.75594`）を維持し、FP16 の 4 ステップ毎再正規化で L2 合成誤差を `0.00339 → 0.00203` へ低減した。③**Stage B**（実 EN・日本語 UTF-8・Python 各 64 個の固有 48B スパン × 4 編集 × 3 seed）では境界再同期（**E-CPBC 94.85%** > CDC 91.10% >> Fixed-5B 50.00%）と鍵幾何を分離し、**E-CPBC + Small-θ INT8** が **平均 Top-1 99.57%**（EN 100.0%、JA 98.96%、Py 99.74%、`head_ins` 99.65%）を量子化劣化ゼロで達成した。④**Stage C** では CPU 条件付き 3 バイト局所復号レイテンシモデル（局所 `3.66 µs/B`）を検証し、GPU 自由生成速度および BPB 再学習は GPU 実行環境接続後の課題として明示分離した。

## 1. 背景・v0.3 要約と v0.4 の新規貢献


関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・SpaceByte/MEGABYTE [8]・BLT [9]・Equal-Info Windows [10]・FastCDC [11]・FHRR 量子化位相および編集再利用 [12]・PIXEL/InfLLM [13]・PixelOmni [14] が挙げられる。v0.3 では Gate E1（3 seed）で E-CPBC が先頭 1B 挿入再同期 99.87%・RPER Top-1 64.44%（固定 24B 比 3.43 倍）・5.14 B/単位（BPE 2.13 比 2.41 倍）を示す一方、BPE 比の BPB 差（EN +0.033・JA +0.514・Code +0.104）および反復 ASCII 反例（F1=0.000）を誠実に報告した。

**v0.4 の 4 つの新規貢献：**(1) Haar ランダムや純虚四元数が 1B 置換検索で崩壊する幾何学的理由と、微小角 SU(2)（`θ ≈ 0.5 rad`）が 100% 編集耐性検索と `0/10,000` `AABB/BBAA` 衝突を両立する閉形式理論；(2) FP16 誤差上界と **16 B/key（INT4）** への 4 倍圧縮；(3) 実 EN/JA/Python 固有スパン上の Fixed-5B / CDC / E-CPBC 検索分離；(4) 単位クォータニオン編集幾何（**P5-5**）と `UInt32` 整数アフィン完全一致鍵（**P5-6**）の Lean 4.36.0 形式証明。

## 2. 形式不変量と厳密 SU(2) 幾何（Lean 4.36.0）


各バイト `b ∈ {0,…,255}` を単位クォータニオン `q(b) = cos θ + sin θ · u_b`（`‖u_b‖=1`）へ写像し、パッチ `x = (b_1,…,b_L)` を順序積 `Q(x) = q(b_1)⋯q(b_L) ∈ SU(2)` で符号化する。定理 P5-5 で証明した左右等長性より、任意位置の 1 バイト置換 `b_k → b'_k` の内積はパッチ長 `L` や位置 `k` に一切依存せず `⟨Q(x), Q(x')⟩ = cos²θ + sin²θ ⟨u_b_k, u_b'_k⟩` に厳密一致し、等方軸期待値は **`cos²θ`** となる。隣接 2 バイト入替 `(a,b) → (b,a)` の期待値は **`1 − (4/3) sin⁴θ`** である。一方 `θ = π/2`（純虚四元数）では `q(a)² = −1` より `q(a)²q(b)² = 1 = q(b)²q(a)²`（`AABB = BBAA` 決定論的衝突）が生じることも P5-5 で証明した。完全一致ハッシュ用途には、定理 P5-6 で `UInt32` アフィン写像 `x ↦ a·x + c (mod 2³²)` の結合律・単位元・モジュラー逆元 `aInv·a = 1`（全奇数 `a` で存在）の下での可逆性を形式証明した。
**Table 1.** 独立 Lean 4.36.0 の 6 定理群。代数・構造不変量のみを保証し、無条件再同期や BPB 収束は含まない。

| # | Lean 4.36.0 定理 (Phase_CP_ECPBC_Proofs.lean) | 検証済み代数・構造範囲（690 行, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | Brahmagupta-Fibonacci 環閉性：任意長 K で単位ノルム = 1・共通バイト位相相殺 |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | ビットマスク保護 (b &&& 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | 無損失フラット化全単射・セッション境界ハードフラッシュによる撤回汚染遮断 |
| P5-4 | `iso_info_patch_count_upper_bound` | 除算不要上界 M_ent * B <= H_tot による情報量削減と圧縮率の直結 |
| **P5-5 (v0.4)** | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | 単位クォータニオン左右等長性、1B 置換内積・隣接入替交換子恒等式、純虚四元数 AABB=BBAA 反例 |
| **P5-6 (v0.4)** | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | UInt32 整数アフィン合成の結合律・単位元・写像合成意味論・モジュラー逆元 aInv*a=1（全奇数 a で成立）下の可逆性 |



## 3. v0.4 実測評価：鍵幾何・量子化・実多言語検索

> *[Figure: Figure 1: v0.4 Small-Angle SU(2) Geometry, Quantization & Multilingual Retrieval]*
 **Figure 1.** (01) 微小角 SU(2) 閉形式曲線 `cos²θ`（1B 置換）と `1−(4/3)sin⁴θ`（隣接入替）は 10,000×16B 実測と小数 4 桁で一致し `θ=0.5 rad` で `Δ=+0.755`・TPR 100.0%；(02) 同一バイト予算比較で `8ch INT4`（16B、64B FP16 比 4 倍圧縮）が TPR 100.0% を維持し、FP16 4 ステップ毎再正規化で誤差 `0.00339 → 0.00203`；(03) 実 EN/JA/Python 64 スパン検索で境界再同期（E-CPBC 94.85% > CDC 91.10% >> Fixed-5B 50.0%）と鍵幾何を分離（Small-θ INT8 で `head_ins` 99.65%・平均 Top-1 99.57%）。

### 3.1 Stage A1：8 表現の鍵幾何ベンチマーク（10,000 × 16B）

**Table 2 (Stage A1).** 微小角単位クォータニオン（θ=0.5 rad）のみが 1B 置換 TPR@1%FPR 100.0% と AABB/BBAA 衝突 0/10,000 を両立。

| 鍵表現 (10,000 × 16B) | 隣接入替 Cos | 1B 置換 Cos | 負例 Cos | 置換−負例 Δ | TPR@1%FPR (置換) | AABB/BBAA 衝突 |
| --- | --- | --- | --- | --- | --- | --- |
| S¹ Simple (U(1) product) | 1.00000 | 0.00154 | -0.00055 | +0.00209 | 1.10% | 10,000 / 10,000 |
| S¹ Position-weighted | -0.00084 | 0.00181 | 0.00229 | -0.00048 | 1.03% | 0 / 10,000 |
| Pure-Imaginary Quat (θ=π/2) | -0.33314 | 0.00076 | 0.00109 | -0.00032 | 2.20% | 10,000 / 10,000 |
| Haar Random Unit Quat | 0.22635 | 0.00035 | -0.00027 | +0.00061 | 1.23% | 0 / 10,000 |
| **Small-Angle Unit Quat (θ=0.5 rad)** | 0.92957 | 0.77033 | 0.01543 | +0.75490 | 100.00% | 0 / 10,000 |
| Multi-Angle Unit Quat | 0.57919 | 0.57414 | 0.23584 | +0.33830 | 49.41% | 0 / 10,000 |
| Quantized Torus (16B) | 1.00000 | 0.00122 | -0.00081 | +0.00203 | 0.94% | 10,000 / 10,000 |
| Integer Affine mod 2³² (Exact-Match) | 0.00000 | 0.00000 | 0.00000 | +0.00000 | 0.00% | 0 / 10,000 |



### 3.2 Stage A2：FP16 合成誤差と同一バイト予算の鍵量子化


16B 逐次合成での FP32 基準誤差は `4.0e-07` である。再正規化なし FP16 逐次積は最大 L2 誤差 `0.00339`、並列二分木簡約は `0.00308`（逐次対並列差最大 `0.00321`）、4 ステップ毎再正規化で `0.00203` まで低減する。同一記憶容量比較（Table 3）では **8ch INT4（16 B/key）** が 64B FP16 比 **4 倍小容量** で **100.0% TPR@1%FPR**（`Δ=+0.75594`）を保持し、半分の容量で 4ch FP16（32B）を上回る。
**Table 3 (Stage A2).** 同一バイト予算比較：8ch INT4（16B）は 8ch FP16（64B）と同等の 100.0% TPR@1%FPR を 4 倍小容量で達成。

| 量子化構成 (θ=0.5 rad, 10k × 16B) | 容量 / 鍵 | 1B 置換 Cos | 負例 Cos | 置換−負例 Δ | TPR@1%FPR |
| --- | --- | --- | --- | --- | --- |
| 8ch FP16 (baseline) | 64 B | 0.77072 | 0.01038 | +0.76035 | 100.00% |
| 8ch INT8 (2× smaller) | 32 B | 0.77072 | 0.01037 | +0.76035 | 100.00% |
| 4ch FP16 (2× smaller) | 32 B | 0.76999 | 0.01577 | +0.75422 | 99.98% |
| **8ch INT4 (4× smaller)** | 16 B | 0.76646 | 0.01052 | +0.75594 | 100.00% |



### 3.3 Stage B：実多言語（EN / 日本語 UTF-8 / Python）固有スパン検索


実際の英語・日本語 UTF-8・Python ファイルから各 64 個の固有 48B スパンを抽出し、4 種編集（`head_ins` / `mid_ins` / `mid_sub` / `mid_swap`）× 3 seed で評価した（Table 4）。境界再同期（**E-CPBC 94.85%** > CDC 91.10% >> Fixed-5B 50.00%）が `S¹` と `Haar Random` の `head_ins` 崩壊を劇的に救済し（`5.73% → 93.58%`、`2.26% → 94.62%`）、さらに **Small-θ** 鍵幾何を加えることで **E-CPBC + Small-θ INT8** は最高境界再同期（`94.85%`）と最高 `head_ins` Top-1（**`99.65%`**、平均 **`99.57%`**、FP32 比劣化ゼロ）を両立した。
**Table 4 (Stage B).** 実多言語固有スパン検索：境界再同期と連続微小角 SU(2) 鍵幾何の寄与を明確分離。

| 分割器 + 鍵表現 (64 × 3 言語 × 4 編集 × 3 seed) | 境界再同期 | head_ins | mid_sub | mid_swap | EN Top-1 | JA Top-1 | Py Top-1 | 平均 Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B + S¹ Simple | 50.00% | 5.73% | 100.00% | 99.48% | 66.28% | 64.32% | 64.97% | 65.19% |
| Fixed-5B + Haar Random | 50.00% | 2.26% | 100.00% | 99.65% | 62.63% | 61.98% | 63.28% | 62.63% |
| Fixed-5B + Small-θ FP32 | 50.00% | 99.13% | 100.00% | 100.00% | 100.00% | 100.00% | 99.09% | **99.70%** |
| Fixed-5B + Small-θ INT8 | 50.00% | 99.13% | 100.00% | 100.00% | 100.00% | 100.00% | 99.09% | **99.70%** |
| CDC + S¹ Simple | 91.10% | 95.14% | 93.75% | 94.27% | 95.18% | 94.53% | 93.23% | 94.31% |
| CDC + Haar Random | 91.10% | 93.75% | 94.27% | 93.92% | 94.27% | 92.84% | 93.62% | 93.58% |
| CDC + Small-θ FP32 | 91.10% | 99.48% | 99.13% | 99.83% | 99.87% | 99.48% | 99.09% | **99.48%** |
| CDC + Small-θ INT8 | 91.10% | 99.48% | 99.13% | 99.83% | 99.87% | 99.48% | 99.09% | **99.48%** |
| E-CPBC + S¹ Simple | 94.85% | 93.58% | 97.74% | 94.97% | 98.44% | 94.01% | 94.01% | 95.49% |
| E-CPBC + Haar Random | 94.85% | 94.62% | 97.22% | 95.83% | 98.70% | 94.40% | 94.79% | 95.96% |
| E-CPBC + Small-θ FP32 | 94.85% | 99.65% | 99.31% | 99.65% | 100.00% | 98.96% | 99.74% | **99.57%** |
| **E-CPBC + Small-θ INT8** | 94.85% | 99.65% | 99.31% | 99.65% | 100.00% | 98.96% | 99.74% | **99.57%** |



### 3.4 Stage C：CPU 条件付き局所復号レイテンシモデル


ローカル GPU を使わず CPU で実測した条件付き 3 バイト局所復号ステップ（`3.66 µs/B`）と 1.0 ms バックボーンステップを組み合わせた解析モデル（Table 5）では、平均パッチ長を `K̄=1.0` から E-CPBC 実測の `K̄=5.14` へ伸ばすことで投影スループットが **5.0 倍**（`981.7 → 4,912.8 B/s`）、`K̄=12.0` で `10,989.6 B/s` へ到達する。
**Table 5 (Stage C).** 実測 CPU 局所復号ステップ（3.66 µs/B）＋1.0 ms バックボーンの解析レイテンシモデル。

| 平均パッチ長 K̄ | 償却レイテンシ (µs/B) | 投影スループット (B/s) |
| --- | --- | --- |
| Kbar=1.0 | 1018.66 µs/B | 981.7 B/s |
| Kbar=3.0 | 343.99 µs/B | 2,907.0 B/s |
| Kbar=5.14 | 203.55 µs/B | 4,912.8 B/s |
| Kbar=8.0 | 133.16 µs/B | 7,509.7 B/s |
| Kbar=12.0 | 90.99 µs/B | 10,989.6 B/s |



## 4. 明示的限界と結論
  **v0.4 の明示的限界：**(1) Stage C の GPU 自由生成スループット（`≥5,000 B/s` 目標）および条件付き局所復号器を用いた 3 言語 BPB 再学習は GPU 実行環境接続後の検証課題であり、Table 5 は CPU 解析モデルである。(2) 小規模 4.8–6.7M（v0.3 Gate E1）では BPE が生 BPB で優位（EN +0.033・JA +0.514・Code +0.104）。(3) 一定情報量の反復列では無条件再同期しない（RepASCII F1 = 0.000）。

**結論：**微小角 SU(2) 単位クォータニオン積（`θ = 0.5 rad`）は順序識別性と 1 バイト編集耐性の幾何学的ジレンマを解消し、Lean 4.36.0 定理 P5-5 で証明された閉形式幾何、`0/10,000` `AABB/BBAA` 衝突、`16 B/key` INT4 での 4 倍圧縮（TPR@1%FPR 100.0%）、および E-CPBC との結合による実多言語 `99.57%` Top-1 検索を実証した。

## References

- Altena, *Do Language Models Dream of Negative Space? (v0.8)*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
- Altena, *Revocable Persistent External Recall (RPER)*, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation*, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.
- Altena, *Exogenous-Grounded Closed-Loop Recursive Self-Improvement*, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.
- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5*, TACL 2022; J. H. Clark et al., *CANINE*, TACL 2022.
- K. Slagle, *SpaceByte*, NeurIPS 2024; L. Yu et al., *MEGABYTE*, NeurIPS 2023.
- A. Pagnoni et al., *Byte Latent Transformer (BLT)*, arXiv:2412.09871, 2024.
- B. Lester et al., *Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments*, arXiv:2404.03626, 2024.
- W. Xia et al., *FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication*, USENIX ATC 2016.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
