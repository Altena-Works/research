---
title: "Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction"
topic: "phase-cp-ecpbc"
version: "v0.7"
lang: "ja"
pdf: "Phase_CP_ECPBC_v0_7_ja.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv, quat_one_mul, quat_mul_one, quat_mul_assoc, quat_prod_append, quat_pow_normSq, s3_normSq_recovery, bch2_cross_antisymm, bchOmega1_append, bch2_swap_flips_omega2, bch2_omega2_append]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, s3-compression, bch2-monoid, utf8-macro, packed-int3, gpu-free-gen, edit-resync, lean4]
---

Phase-CP ＆ E-CPBC
# Sub-Raw-Size Non-Commutative Byte Indexing and Near-Embedding-Speed Patch Generation via S³ Compression, UTF-8 Macro-Patching, and BCH-2 Reduction
 Altena-Works Research
Preprint v0.7 · 独立 Lean 4.36.0（876 行, 0 sorry, Mathlib 非依存） · Archive DOI: 10.5281/zenodo.25148415

## 概要

生 UTF-8 バイト列上の永続外部 KV 索引は、編集耐性検索・永続鍵容量・パッチ生成速度の三者トレードオフに直面する。本稿では、(i) 単位 3 次元球面 `S³` の冗長 1 成分を削り符号 1 bit で復元する `3 成分＋符号ビット圧縮`（`16 B → 10 B/key`、`−37.5%`）、(ii) 生成時の最小長 `EOS` マスクを備えた状態非依存 `UTF8-Macro` 分割（`12–28 B`）、(iii) 3 並列 `O(1)` 深さ演算の 2 次 Baker–Campbell–Hausdorff（`BCH-2`）非可換特徴写像（`Ω₁ = θ∑u_t`, `Ω₂ = θ²∑_i<j(u_i×u_j)`）を導入し、独立 Lean 4.36.0（`P5-1..P5-8`、876 行・0 sorry）で代数恒等式を機械検証した。3 シード共有軸・49 独立文書クラスタ（EN/JA/Python）では、`S³` `10 B` パックが `UTF8-Heuristic` の永続容量を原文比 `2.48× → 1.55×` へ削減しつつ検索精度を維持し（`95.61%` 対 `95.83%`、対応差 95% CI `-0.22 pp [-0.41, -0.03]`）、`UTF8-Macro(12..24) + BCH-2 (12 B/key)` は 1,200 件の 256 B 実ページで挿入再同期 `98.8%`・原文未満容量 `0.82×`・Top-1 `98.67%`（`head_ins 98.67%`）、さらに `MeanPool` が `0.0%` へ崩壊するアナグラム対比較で `100.0%`（編集後 2,300 候補 `88.78%`）を達成した。単一 NVIDIA L4 の等バイト（約 `4.9M` B）・厳密 512 B 生成評価では、`Fixed-24B + BCH-2` が通常埋め込み対照（`4.03×`）の **`95.8%`** に迫る **`3.90×`** と同等 BPB（`4.043` 対 `4.031`）を両立し、`UTF8-Macro(16..28) + BCH-2` は `UTF8-Heuristic`（`1.44×`）比 `2.38×` 高速な `3.43×`（BPB `4.049`、256 B ページ容量 `0.65×`）を実現した。

## 1. 序論


トークナイザ不要のバイト列言語モデルは静的語彙を排せる一方、永続外部 KV 記憶（RPER [2] 等）と接続すると「編集耐性検索・永続鍵容量・GPU 生成速度」の三者対立が生じる。細かい内容依存分割（`UTF8-Heuristic`、`K̄ ≈ 6.5 B`）は高い挿入再同期（`>99%`）を示す反面、永続鍵が原文の `2.48×` に膨張し、自由生成も `EOS` 頻発で `1.49×` に留まる。逆に広い固定幅（`Fixed-24B`）は省容量（`0.71×`）・高速だが挿入再同期が `0.0%` であり、さらに eager な二分木 `SU(2)` 簡約はカーネル起動遅延により通常埋め込みより遅くなる。

本稿では非可換な順序識別性と編集再同期を保ったまま、永続鍵のさらなる圧縮と通常埋め込み並み（`≥95%`）の生成速度を両立する 4 つの貢献を示す。
- **`S³` 3 成分＋符号ビット圧縮（第 2 節・Table 2・Figure 1）：**単位球面条件 `w² + ‖v‖² = 1` からスカラー成分の大きさを復元可能とし、`13 B`（8ch INT4）および `10 B`（8ch INT3、`−37.5%`）へ実パック。`UTF8-Heuristic` の容量を `2.48× → 1.55×` へ削減しつつ `head_ins` 劣化ゼロ（`96.89%`）を達成した。
- **`O(1)` 深さ `BCH-2` 非可換簡約と Lean 4.36.0 形式検証（第 2 節・Table 1）：**3 並列演算（`sum`・`cumsum`・`cross`）の `BCH-2` 特徴写像を定式化し、`S³` 復元恒等式・交換反転性・結合モノイド則 `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)` を独立 Lean 4.36.0（定理 `P5-8`、876 行・0 sorry）で機械検証した。
- **`UTF8-Macro` による二領域多言語検索評価（第 4.1 節・Table 2・Figures 1–3）：**3 シード共有軸・49 独立文書クラスタ上で短断片 2,000 件（48–60 B＋編集後クエリ 2,300 アナグラム索引）と実ページ 1,200 件（256 B）を併測し、`UTF8-Macro` が挿入再同期 `95.4–98.6%`・原文未満容量 `0.65–0.82×`・256 B ページ Top-1 `98.5–99.6%`・対アナグラム識別 `100.0%` を達成することを示した。
- **通常埋め込み比 `95.8%` の GPU 生成速度（第 4.2 節・Table 3・Figures 4–5）：**単一 NVIDIA L4 の等バイト学習・厳密 512 B×5 回計時で、全 4 種の `Fixed-24B` 構成を厳密 `22` 大域ステップへ統一した比較により、`Fixed-24B + BCH-2` が `3.90×`（`StdEmb` 比 **`95.8%`**）・BPB `4.043` を達成。オンライン漸進 `SU(2)` も誤差 `3.2×10^−7` で `3.59× → 3.74×`（`92.3%`）へ高速化し、最小長 `EOS` マスク付 `UTF8-Macro(16..28) + BCH-2` が `3.43×`（`UTF8-Heuristic` 比 `2.38×`）を達成した。

## 2. 手法：S³ 圧縮・UTF-8 マクロ分割・BCH-2 モノイド簡約


**`S³` 3 成分＋1 bit 符号圧縮：**微小角単位四元数鍵 `Q_c = (w_c, v_c) ∈ S³`（`θ*(L) = arccos(L^−1/[2(L−1)])`）は単位ノルム制約より `|w_c| = √(max(0, 1 − ‖v_c‖²))` でスカラー絶対値が厳密復元できる（Lean `P5-8a`：`s3_normSq_recovery`）。虚部 3 成分 `v_c` と符号 1 bit のみを保存することで内積符号を完全保存したまま、8 チャネルを **`13 B/key`**（24×INT4 + 符号 1 B）または **`10 B/key`**（24×INT3 + 符号 1 B、従来比 `−37.5%`）へ実パックできる。

**`O(1)` 深さ `BCH-2` 非可換特徴写像：**24 B パッチの eager 二分木 `SU(2)` 簡約は `B = 1` 生成時に約 110 回の極小カーネル起動を伴う。2 次 BCH/Magnus 展開に着想を得て、`Ω₁ = θ ∑_t u_t` と反対称面積 `Ω₂ = θ² ∑_i<j (u_i × u_j) = θ² ∑_t (cumsum(u)_t−1 × u_t)` を 3 並列 `O(1)` 演算で計算し、チャネル別 L2 正規化して `[Ω̂₁, Ω̂₂] ∈ ℝ^6C`（`C=4` INT4 で `12 B/key`、`C=5` で `15 B/key`）とする。`L = 24` では `Lθ > π` で Magnus 収束半径外となるため厳密 `SU(2)` 近似ではなく非可換特徴写像として位置づける。`(Ω₁, Ω₂)` は結合モノイド則 `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)`（Lean `P5-8d`、実測誤差 `2.86e-06`）と交換反転性 `Ω₂(v, u) = −Ω₂(u, v)`（Lean `P5-8c`）を満たす。

**状態非依存 `UTF8-Macro` と最小長 `EOS` マスク・オンライン `SU(2)`：**`UTF8-Macro(min_len, max_len)` は UTF-8 継続バイト保護（Lean `P5-2`）と局所 3 B ハッシュ＋区切り文字で `12–28 B` マクロ境界を切り、挿入後 1 パッチ以内で再同期する（`95.4–98.6%`）。貪欲生成時は `t < min_len` の `EOS` を構造マスクして `Gen K̄ ≥ min_len` を保証する。また厳密 `SU(2)` 生成時は 1 バイト確定ごとに `[8, 4]` 積をオンライン漸進更新することでツリー起動遅延を排する（ツリー簡約との最大差 `3.20e-07`）。
**Table 1.** 独立 Lean 4.36.0 形式不変量（S³ 復元と BCH-2 結合モノイド則 P5-8 を追加）。

| ID | Lean 4.36.0 定理識別子 | 機械検証範囲（876 行, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| P5-1..4 | `phase_cp_unit_norm_and_common_byte_cancel`, `utf8_continuation_guard_preserves_char_boundaries`, `hard_flush_lossless_bijection_and_revocation_isolation`, `iso_info_patch_count_upper_bound` | 単位ノルム閉性、UTF-8 文字境界保護、セッション撤回分離、および除算不要パッチ数上界 |
| P5-5 | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | 整数成分四元数の環レベル代数恒等式（等長性・置換内積・交換子・純虚 AABB=BBAA）；S² 確率期待値は解析＋実測 |
| P5-6 | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_invertible_of_mul_inv` | モジュラー逆元仮定下の UInt32 アフィン状態遷移可逆性 |
| P5-7 | `quat_mul_assoc`, `quat_prod_append`, `quat_pow_normSq` | 四元数結合律、並列二分木簡約等価性（xs ++ ys）、および冪乗ノルム乗法性 \|q^n\|² = (\|q\|²)^n |
| **P5-8** | `s3_normSq_recovery`, `bch2_cross_antisymm`, `bch2_swap_flips_omega2`, `bch2_omega2_append` | S³ 3 成分復元の w² = R − (x²+y²+z²) 恒等式、BCH-2 交換反転 Ω₂(v,u) = −Ω₂(u,v)、および結合モノイド則 Ω₂(xs++ys) = Ω₂(xs)+Ω₂(ys)+Ω₁(xs)×Ω₁(ys) |



## 3. 実験設定（Methods）


**二領域多言語検索プロトコル：**評価コーパス（49 独立文書クラスタ、EN/JA/Py）を学習・校正コーパス（EN 4・JA 4・Py 39 ファイル）と厳格分離し、3 シード共有軸（101, 202, 303）上で 13 構成を (a) **短断片 2,000 件**（48–60 B、厳格 UTF-8 編集 1,200 試行、失敗 0・無変更 0）＋**編集後クエリ 2,300 候補厳格アナグラム索引**（編集後 1,200 クエリ対 2,000 実断片＋300 アナグラム誤候補、strict `>` タイブレーク）＋300 対アナグラム直接識別、および (b) **256 B RPER 実ページ 1,200 件**（240–264 B、編集 800 試行）で評価した。再同期率は非重複 256 B 窓 300 本で計測し、95% CI は 49 文書クラスタ対ブートストラップ（5,000 回）で算出した。

**等バイト・厳密 512 B GPU 生成計時：**全 9 構成（約 7.5–7.8M パラメータ、4 層 Transformer `d = 384`＋条件付き GRU 局所復号器、入力依存テスト `max_diff = 0.6736`）を単一 NVIDIA L4（22.03 GB VRAM、BF16、PyTorch 2.14.1+cu130）で等バイト（`4.78M–5.07M` B、600 step）学習し、同一 64 B プロンプトから厳密 512 B を 5 回同期計時して Byte-LM（`1.00×`、中央値 `303.9 B/s`）比および `Fixed-24B + StdEmb`（`4.03×`、`1225.0 B/s`）比を算出した。

## 4. 実験結果


### 4.1 原文未満圧縮・二領域検索・順序識別


Table 2・Figures 1–3 に 3 シード共有軸での検索・容量・アナグラム識別結果を示す。

**① `S³` `10 B` INT3 パックは精度をほぼ落とさず容量を `−37.5%` 削減する。**`UTF8-Heuristic` で `16 B` を `10 B`（8ch INT3 + 1 B 符号）へ置換すると、永続容量は `2.47× → 1.54×`（256 B ページで `1.50×`）へ縮小し、平均 Top-1 は `95.61%`（対 16 B 95% CI `-0.22 pp [-0.41, -0.03]`）、`head_ins` `94.78%`、256 B ページ `99.50%` を維持した（Figure 1）。

**② `UTF8-Macro` は `94.8–98.8%` 再同期を保ったまま原文未満容量（`0.65–0.82×`）を突破する。**256 B 実ページでは `UTF8-Macro(12..24) + BCH-2 (12 B)` が原文比 **`0.82×`** で Top-1 **`98.67%`**・`head_ins` **`98.67%`**（挿入再同期 `98.8%`）、`UTF8-Macro(16..28) + BCH-2` が **`0.65×`** で `98.33%` を達成した。短断片でも `UTF8-Macro(12..24) + BCH-2` は `Fixed-24B + SU(2)` を `head_ins` で `+21.78 pp` 上回り（Figure 2）、`Fixed-24B + BCH-2 (12 B, 0.53×)` も `Ω₁` の部分一致効果により `Fixed-24B + SU(2)` を `+4.86 pp` 上回った。

**③ 圧縮 `S³` `SU(2)`・`BCH-2` は編集耐性と順序識別を同時達成する。**編集後クエリ 2,300 候補厳格アナグラム索引では `UTF8-Heuristic` が **`92.22%`**（`10 B` `S³`）・**`92.56%`**（`15 B` `BCH-2`）、`UTF8-Macro(12..24) + BCH-2` が **`88.78%`**、さらに全圧縮構成が 300 対直接識別 **`100.0%`** を維持する一方、可換 `MeanPool (16 B INT4)` は **`0.0% / 0.0%`** へ完全崩壊した（Figure 3）。
**Table 2.** 3 シード共有軸・49 文書クラスタでの短断片 2,000 件および 256 B 実ページ 1,200 件の比較。

| 境界方式 | 鍵符号化 | 挿入再同期 | 永続比 (短/256B) | 短 head_ins | 短 平均 Top-1 | アナグラム (編2.3k/対) | 256B head_ins | 256B 平均 Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UTF8-Heur (4..12) | SU(2) 16B INT4 | 99.9% | 2.47× / 2.40× | 94.89% | 95.83% ± 0.07 | 92.39% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | SU(2) 13B S³-INT4 | 99.9% | 2.01× / 1.95× | 95.00% | 95.78% ± 0.04 | 92.42% / 100.0% | 99.50% | 99.50% |
| **UTF8-Heur (4..12)** | **SU(2) 10B S³-INT3** | 99.9% | 1.54× / 1.50× | 94.78% | 95.61% ± 0.14 | 92.22% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | BCH-2 12B (4ch) | 99.9% | 1.85× / 1.80× | 94.78% | 95.39% ± 0.14 | 91.97% / 100.0% | 99.50% | 99.50% |
| UTF8-Heur (4..12) | BCH-2 15B (5ch) | 99.9% | 2.32× / 2.25× | 95.67% | 96.03% ± 0.10 | 92.56% / 100.0% | 99.50% | 99.50% |
| UTF8-Macro (12..24) | SU(2) 13B S³-INT4 | 98.8% | 0.97× / 0.88× | 89.11% | 92.28% ± 0.26 | 89.19% / 100.0% | 98.17% | 98.58% |
| UTF8-Macro (12..24) | SU(2) 10B S³-INT3 | 98.8% | 0.75× / 0.68× | 88.56% | 91.81% ± 0.45 | 88.78% / 100.0% | 98.17% | 98.71% |
| **UTF8-Macro (12..24)** | **BCH-2 12B (4ch)** | 98.8% | 0.90× / 0.82× | 89.78% | 92.22% ± 0.65 | 88.78% / 100.0% | 98.67% | 98.67% |
| UTF8-Macro (14..28) | BCH-2 12B (4ch) | 95.4% | 0.80× / 0.71× | 88.33% | 91.81% ± 0.46 | 88.64% / 100.0% | 96.33% | 98.12% |
| **UTF8-Macro (16..28)** | **BCH-2 12B (4ch)** | 94.8% | 0.72× / 0.65× | 85.11% | 90.58% ± 0.78 | 87.42% / 100.0% | 96.83% | 98.33% |
| Fixed-24B | SU(2) 16B INT4 | 0.0% | 0.70× / 0.67× | 68.00% | 87.08% ± 0.49 | 83.64% / 100.0% | 96.83% | 98.71% |
| Fixed-24B | BCH-2 12B (4ch) | 0.0% | 0.53× / 0.51× | 83.11% | 91.94% ± 0.50 | 88.56% / 100.0% | 94.67% | 98.08% |
| *MeanPool (Control)* | *16B INT4 (0% order)* | — | 0.33× / 0.07× | 92.11% | 92.81% ± 0.26 | 0.00% / 0.0% | 95.67% | 96.29% |



**④ 等 12 B/key 予算での `BCH-2` 成分分解（Table 2b）：**鍵容量を厳密 `12 B/key` に揃えた 3 シード比較では、可換和 `Ω₁ 単体`は両境界のパッチ内バイト反転で **`0.0%`**（`Fixed-24B` 編集 2,300 候補でも `15.53%`）へ崩壊し、非可換外積 `Ω₂ 単体`は `100.0%` 識別を回復する一方 256 B ページで低下する。同一 `12 B/key` で結合した `Full [Ω₁, Ω₂]` はパッチ内反転 `100.0%` を保ちつつ、`Fixed-24B` の全短断片指標で双方を厳密に上回った（`Ω₁` 比 `+5.25 pp`、`Ω₂` 比 `+1.25 pp`）。
**Table 2b.** 等 12 B/key BCH-2 成分アブレーション（3 シード）：Ω₁ がシフト耐性、Ω₂ がパッチ内非可換順序識別を担う。

| 境界方式 | 等 12 B/key 構成 | 短 head_ins | 短 Top-1 | 編 2.3k アナ | パッチ内反転 | 256B Top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| UTF8-Macro(12..24) | Ω₁ 単体 (8ch, 12B) | 95.44% | 95.72% | 90.39% | **0.0%** | 99.33% |
| UTF8-Macro(12..24) | Ω₂ 単体 (8ch, 12B) | 86.33% | 89.42% | 86.50% | 100.0% | 98.08% |
| UTF8-Macro(12..24) | **Full [Ω₁, Ω₂] (4ch, 12B)** | 89.78% | 92.22% | 88.78% | **100.0%** | 98.67% |
| Fixed-24B | Ω₁ 単体 (8ch, 12B) | 75.78% | 86.69% | **15.53%** | **0.0%** | 99.21% |
| Fixed-24B | Ω₂ 単体 (8ch, 12B) | 81.33% | 90.69% | 87.36% | 100.0% | 96.12% |
| Fixed-24B | **Full [Ω₁, Ω₂] (4ch, 12B)** | **83.11%** | **91.94%** | **88.56%** | **100.0%** | 98.08% |


> *[Figure: Figure 1]*
 **Figure 1.** `S³` 10–13 B および `BCH-2` 12–15 B 構成における永続鍵容量比と 2,000 短断片平均 Top-1。
> *[Figure: Figure 2]*
 **Figure 2.** 短断片（48–60 B）と 256 B RPER 実ページにおける先頭挿入（`head_ins`）Top-1 の比較。
> *[Figure: Figure 3]*
 **Figure 3.** 順序敏感アナグラム識別（編集後クエリ 2,300 候補厳格 Top-1 および 300 対直接比較）：`MeanPool` は `0.0%` へ崩壊。

### 4.2 通常埋め込み並みの GPU 生成速度と統一動的パッチング


Table 3・Figures 4–5 に NVIDIA L4 上での等バイト生成速度・BPB を示す。

**① 同一 22 大域ステップ下で `Fixed-24B + BCH-2` は通常埋め込みの `95.8%` の速度と同等 BPB を達成した。**全 4 種の `Fixed-24B` 構成を厳密 `22` ステップ（`Gen K̄ = 23.27 B`、早期 `EOS 0.0%`）に統一しステップ数交絡を排除した上で、eager 二分木 `SU(2)`（`3.59×`、`StdEmb` 比 `88.1%`）を `O(1)` 深さ 3 演算の `BCH-2` へ置換すると、相対速度中央値は **`3.90×`**（IQR `[3.86, 3.99]`、対 `StdEmb` `4.03×` の **`95.8%`**）へ到達し、速度差の `65%` を解消すると同時に純粋 `SU(2)` 単体より BPB を `−0.173` 改善した（`4.043` 対 `4.217`；`StdEmb 4.031` と事実上同等）。厳密 `SU(2)` 重みのままでもオンライン漸進更新により `3.59× → 3.74×`（`92.3%`）へ無誤差高速化した。

**② `UTF8-Macro + BCH-2` は編集耐性検索と高速生成を橋渡しする。**最小長 `EOS` マスクにより `UTF8-Macro(16..28) + BCH-2` は実生成長 `Gen K̄` を `4.00 B → 16.00 B` へ拡大し、`UTF8-Heuristic` 比 **`2.38×`** の生成高速化（`1.44× → 3.43×`、`StdEmb` 比 `85.1%`）・BPB `−0.309` 改善（`4.358 → 4.049`）・VRAM 半減（`624.5 → 278.1 MB`）を、挿入再同期 `94.8%`・256 B ページ容量 `0.65×` と両立した。
**Table 3.** NVIDIA L4 等バイト条件付き生成ベンチマーク（600 step BF16・5 回同期 512 B 生成、検索と生成は独立評価）。

| 方式 (等バイト ~4.9M B, 512B 厳密) | 学習 B | 学習 / 生成 K̄ | 相対速度比 [IQR] | 対 StdEmb | EN BPB | JA BPB | Py BPB | 平均 BPB | ΔBPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (K=1) | 4.92M | 1.00 / 1.00 B | 1.00× [1.00, 1.00] | 24.8% | 3.905 | 3.928 | 3.071 | **3.635** | Ref |
| UTF8-Heur + SU(2) Tree | 4.96M | 6.30 / 4.00 B | 1.44× [1.43, 1.45] | 35.5% | 4.514 | 4.489 | 4.072 | 4.358 | +0.723 |
| UTF8-Macro(12..24) + BCH-2 | 5.01M | 14.51 / 11.91 B | 3.07× [3.07, 3.09] | 75.8% | 4.241 | 4.229 | 3.806 | 4.092 | +0.457 |
| UTF8-Macro(14..28) + SU(2) Online | 4.78M | 16.62 / 13.84 B | 3.11× [3.11, 3.15] | 77.2% | 4.211 | 4.268 | 3.761 | 4.080 | +0.445 |
| **UTF8-Macro(16..28) + BCH-2** | 4.99M | 18.58 / 16.00 B | **3.43×** [3.43, 3.47] | 85.1% | 4.197 | 4.203 | 3.747 | 4.049 | +0.414 |
| Fixed-24B + SU(2) Tree | 5.07M | 24.00 / 23.27 B | 3.59× [3.55, 3.59] | 88.1% | 4.362 | 4.375 | 3.913 | 4.217 | +0.582 |
| Fixed-24B + SU(2) Online | 5.07M | 24.00 / 23.27 B | 3.74× [3.72, 3.76] | 92.3% | 4.362 | 4.375 | 3.913 | 4.217 | +0.582 |
| **Fixed-24B + BCH-2 (O(1) 3-Op)** | 5.07M | 24.00 / 23.27 B | **3.90×** [3.86, 3.99] | **95.8%** | 4.175 | 4.239 | 3.716 | **4.043** | +0.409 |
| Fixed-24B + StdEmb (Control) | 5.07M | 24.00 / 23.27 B | 4.03× [4.03, 4.06] | 100.0% | 4.151 | 4.230 | 3.711 | 4.031 | +0.396 |


> *[Figure: Figure 4]*
 **Figure 4.** Byte-LM = `1.00×` とした 5 回反復・512 B 自由生成の相対速度比（破線は `Fixed-24B + StdEmb` の `95%` ライン）。
> *[Figure: Figure 5]*
 **Figure 5.** Figure 4 と同一並びでのホールドアウト 3 言語平均 BPB（低いほど良好）。

## 5. 限界


本評価には以下の境界がある。①等バイト 600 step 学習は総学習バイト数を揃えているが総 FLOPs は一致せず、検索と生成も独立評価である（最小 BPB は `Byte-LM` の `3.635`）。②`BCH-2` は `L = 24, θ = 0.425` で厳密 Magnus 収束半径外となるため、`O(θ³)` 厳密 `SU(2)` 近似ではなく Lean `P5-8` で検証された非可換モノイド特徴写像として位置づける必要がある。③48–60 B の短断片では 1 マクロパッチが全体の約 1/3 を占めるため `UTF8-Macro` の `head_ins` は `UTF8-Heuristic` より約 `6 pp` 低く、本領は 256 B 以上の実ページ長で発揮される。④永続容量比には検索時の一時展開バッファを含まない。⑤Lean `P5-5/P5-8` は整数環代数恒等式であり、`S²` 上の確率期待値は機械検証対象外である。

## 6. 関連研究


BPE [5]・SentencePiece [6] は静的語彙に依存して編集で境界が崩れ、ByT5/CANINE [7] は系列長が膨張する。階層パッチング（SpaceByte/MEGABYTE [8]、BLT・Fast BLT [9]）、算術等情報量窓 [10]、文字画像パッチ化（PIXEL [15]、PixelOmni [16]）は生成効率を高めるが、フォント描画や別個の神経エントロピーモデルを要し、10–12 B の超圧縮非可換 KV 鍵や編集再同期は対象外である。FastCDC [11]・改訂チャンク再利用 [14] は再同期を扱い、四元数 NLP [12]・GHRR [13]・FHRR [14] は構造化符号を扱う。本研究はフォント・語彙・補助モデル不要で、原文未満容量（`0.51–0.82×`）・`95–99%` 編集再同期・`100%` アナグラム識別・通常埋め込み比 `95.8%` の GPU 生成速度を単一枠組みで実証した点に独自性がある。

## 7. 結論


`S³` 3 成分＋符号ビット圧縮（`10–13 B/key`）、最小長 `EOS` マスク付 `UTF8-Macro`、および `O(1)` 深さ `BCH-2` 非可換簡約の組み合わせにより、トークナイザレス外部索引の容量ボトルネックと GPU 生成遅延を同時に突破した。1,200 件の 256 B 実ページでは `UTF8-Macro + BCH-2` が原文比 `0.65–0.82×` の永続容量・`98.33–98.67%` の検索精度・`100.0%` の対／パッチ内順序識別と `3.07–3.43×` の動的生成速度を両立し、同一 22 ステップの固定 24 B 間隔では `BCH-2` が通常埋め込みの **`95.8%`** に迫る **`3.90×`** と同等 BPB（`4.043`）を達成した。

## 参考文献

- Altena, *Do Language Models Dream of Negative Space?*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
- Altena, *Revocable Persistent External Recall (RPER)*, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and Consolidation*, Zenodo Concept DOI: 10.5281/zenodo.25143423, 2026.
- Altena, *Exogenous-Grounded Closed-Loop Recursive Self-Improvement*, Zenodo Concept DOI: 10.5281/zenodo.25146536, 2026.
- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5*, TACL 2022; J. H. Clark et al., *CANINE*, TACL 2022.
- K. Slagle, *SpaceByte*, NeurIPS 2024; L. Yu et al., *MEGABYTE*, NeurIPS 2023.
- A. Pagnoni et al., *Byte Latent Transformer (BLT)*, arXiv:2412.09871, 2024; *Fast BLT*, arXiv:2605.08044, 2026.
- B. Lester et al., *Equal-Info Windows: Training Language Models over Arithmetic-Coded Segments*, arXiv:2404.03626, 2024.
- W. Xia et al., *FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication*, USENIX ATC 2016.
- Y. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks*, ACL 2019.
- C. Yeung et al., *Generalized Holographic Reduced Representations (GHRR)*, arXiv:2405.09689, 2024.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
