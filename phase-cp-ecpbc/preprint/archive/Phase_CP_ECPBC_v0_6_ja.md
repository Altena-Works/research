---
title: "Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation"
topic: "phase-cp-ecpbc"
version: "v0.6"
lang: "ja"
pdf: "Phase_CP_ECPBC_v0_6_ja.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv, quat_one_mul, quat_mul_one, quat_mul_assoc, quat_prod_append, quat_pow_normSq]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, theta-star, packed-int4, shared-axes, gpu-free-gen, edit-resync, lean4]
---

Phase-CP ＆ E-CPBC
# Small-Angle SU(2) Byte Keys and Bit-Packed INT4 Indexing for Edit-Robust Multilingual Retrieval and Patch-Level Generation
 Altena-Works Research
Preprint v0.6 · 独立 Lean 4.36.0（754 行, 0 sorry, Mathlib 非依存） · Archive DOI: 10.5281/zenodo.25148415

## 概要

UTF-8 生バイト列上で永続外部 KV 記憶を運用する場合、文書の局所編集による固定幅境界のズレが下流検索精度を低下させる。本稿では、16 バイト INT4 へ実パックした微小角単位クォータニオン積 `q(b) = cos θ + sin θ · u_b ∈ SU(2)` を解析し、単一スパンの平均差を最大化する回転角 `θ*(L) = arccos(L^−1/[2(L−1)])` を導出した上で、文書分離した英語・日本語・Python の 2,000 断片索引で 9 種の境界方式を比較した。同一の乱数軸テーブルを共有した 3 シード比較（43 文書クラスタ）では、`θ = 0.425 rad` が全 9 方式で `0.500 rad` を上回り（`+1.11〜+5.25 pp`）、`UTF8-Heuristic` が `Fixed-5B`（`95.58%`）比 25% 少ない鍵数で平均 Top-1 `95.94%`（対応差 95% CI `+0.36 pp [-0.49, +1.42]`）を達成し、アナグラム誤候補を加えた 2,300 候補順序敏感索引でも同一 16 B INT4 の `MeanPool` が `0.0%` へ崩壊する下で `93.17%` を維持した一方、`Fixed-24B` は永続鍵容量を原文比 `0.70×` へ圧縮する代わりに先頭挿入で大きく低下した（`-37.22 pp`）。別の等バイト（約 `4.9M` 学習バイト）・同一生成長（512 B・5 回反復）GPU 生成評価では、結合律に基づく並列二分木 SU(2) 簡約（逐次積との最大差 `3.0×10^−7`）を用いることで、24B 間隔が Byte-LM（`1.00×`・BPB `3.663`）比で SU(2) 併用時 `3.45×`（BPB `4.039`、通常埋め込み対照 `4.095`・`3.93×` より `−0.056` 良好）の中央値速度比を示し、間隔拡大・順序識別鍵計算・予測損失のトレードオフを分離した。

## 1. 序論


バイト列言語モデルは固定語彙を排せる一方、永続外部記憶（RPER [2] 等）と接続すると、先頭 1 バイト挿入だけで下流の固定幅境界がすべてズレて検索鍵が失効する問題に直面する。他方、単純な平均プーリングは境界ズレに強いがバイト順序を完全に失う。

本稿では、物理 16 バイト INT4 へ圧縮した微小角 `SU(2)` 単位クォータニオン鍵が順序識別と編集後検索をどこまで両立できるか、および大域パッチ間隔を広げた際の保存容量・検索精度・生成速度のトレードオフを検証する。主な貢献は以下の 4 点である。
- **最適角の閉形式導出と固定表解析（第 2 節・Table 2・Figure 1）：**単一スパン平均差を最大化する `θ*(L) = arccos(L^−1/[2(L−1)])` および固定 256 バイト符号表の平均軸効果 `‖E[Q]‖² = (cos²θ + sin²θ‖ū‖²)^L` を導出・検証し、環レベル代数不変量を Lean 4.36.0 で機械検証した（Table 1）。
- **軸交絡を排した 9 境界方式の分離評価（第 4.2 節・Table 3・Figures 2–3）：**3 シードの共有軸テーブル・43 独立文書クラスタ上で、固定長（5–24B）・CDC・`UTF8-Heuristic`・因果自己情報量分割（リセット式／繰越式）と同一 16 B INT4 無順序 `MeanPool` 対照を比較した。
- **パッチ単位実 INT4 保存量・実行時メモリ・順序交換の分離（第 4.2 節・Table 3）：**全パッチ鍵を物理 `[N_patches, 16] uint8` へ格納し、永続容量（原文比 `0.70×〜3.80×`）・検索時展開バッファ（`256 KB` FP32 行列）・検索遅延（`0.45–0.52 ms`）を分離報告した。さらに `AB/BA` パッチ交換試験で無重み和の可換性（`0.0%`）と位置重み和による回復（`100.0%`）を確認した。
- **同一生成長 GPU 条件付き復号の統制比較（第 4.3 節・Table 4・Figures 4–5）：**入力依存テスト済の GRU 局所復号器を厳密 512 B 生成・5 回反復で計時し、通常埋め込み対照（`Fixed-24B + StdEmb`）と並べて間隔拡大と SU(2) 再符号化の寄与を分離した。

## 2. 手法と幾何解析


**微小角 SU(2) バイト合成：**各バイト `b` に `C = 8` チャネルの単位軸 `u_b,c ∈ S²` を割り当て、`q_c(b) = cos θ + sin θ · u_b,c` の順序積でパッチを符号化する。左右乗算の等長性により、1 バイト置換の期待内積は長さ `L`・位置に依存せず `cos²θ`、隣接交換は `1 − (4/3)sin⁴θ` となる。`θ = π/2`（純虚四元数）では `q(a)² = −1` から `AABB = BBAA` 衝突が必然的に生じる。

**最適角と固定符号表の平均軸効果：**独立軸の理想モデルで長さ `L` の負例期待内積を `x^L`（`x = cos²θ`）とすると、平均差 `x − x^L` は `θ*(L) = arccos(L^−1/[2(L−1)])` で唯一の極大をとる（`L = 5 / 16 / 48` で `0.613 / 0.423 / 0.285 rad`）。本式は単一スパンの平均差最適化であり、実文書の Top-1 最大化を直接保証しない。固定 256 バイト符号表でバイト確率 `p_b`・平均四元数 `q̄ = cos θ + sin θ · ū`（`ū = ∑_b p_b u_b`）とすると、独立性より `E[Q] = q̄^L`、四元数冪乗ノルムの乗法性（Lean `P5-7`：`quat_pow_normSq`）から `‖E[Q]‖² = (‖q̄‖²)^L = (cos²θ + sin²θ‖ū‖²)^L` が直ちに従う。

**実 bit-pack INT4 と形式検証範囲：**32 成分を固定スケール `1/7` で符号付き 4 bit（`[−7, +7]`）へ量子化し、厳密 `16 B/key`（`uint8` ニブル）へ格納する。Table 1 の Lean 4.36.0 証明（`0 sorry`、Mathlib 非依存）では、`P5-5` は整数成分四元数上の環レベル代数恒等式のみを機械検証しており（`S²` 確率期待値は解析＋実測）、`P5-6` はモジュラー逆元 `aInv·a = 1` 仮定下の状態遷移可逆性のみを示す。
**Table 1.** 独立 Lean 4.36.0 形式不変量と証明範囲の厳密な境界。

| ID | Lean 4.36.0 定理識別子 | 機械検証範囲（754 行, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | 任意長 K での単位ノルム閉性および共通バイト位相相殺 |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | ビットマスク保護 (b &&& 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | 無損失フラット化全単射およびセッション境界ハードフラッシュ撤回分離 |
| P5-4 | `iso_info_patch_count_upper_bound` | 除算不要のパッチ数上界 M_ent * B <= H_tot |
| P5-5 | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | 整数成分四元数の環レベル代数恒等式（等長性・置換内積・交換子・純虚 AABB=BBAA）；S² 確率期待値は解析＋実測 |
| P5-6 | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | モジュラー逆元 aInv*a=1 仮定下の UInt32 アフィン状態遷移可逆性（固定幅無衝突性は含意しない） |
| **P5-7** | `quat_mul_assoc`, `quat_prod_append`, `quat_pow_normSq` | 四元数結合律、並列二分木簡約の逐次積との等価性（xs ++ ys）、および冪乗ノルム乗法性 \|q^n\|² = (\|q\|²)^n |



## 3. 実験設定（Methods）


**文書分離コーパスと厳格 UTF-8 編集：**校正用（EN 4・JA 4・Py 39 ファイル）と評価用（EN 6・JA 6・Py 33 ファイル）をトピック・ファイル単位で完全分離し、43 評価文書クラスタから均等クォータで 2,000 断片（48–60 B、文書内 stride 28 B、原文計 96,349 B）を抽出した。全 1,200 試行（`head_ins` / `mid_ins` / `mid_sub` / 異文字 `mid_swap`）で編集後の UTF-8 厳格復号と変更有無を検証した（失敗 0・無変更 0）。境界再同期は文書内非重複を検証した 256 B 窓 300 本（開始位置・実長を JSON 記録）上でマイクロ平均し、全固定長方式で厳密 `0.0%` 挿入再同期を確認した。

**共有軸比較と GPU 同一生成長計時：**3 シード（101, 202, 303）の共有軸テーブル上で `θ = 0.425` と `0.500 rad` を全 9 境界方式（`Fixed-5..24B`・`CDC`・`UTF8-Heuristic`・因果 `Causal-ECPBC` リセット式／繰越式）で比較し、43 文書クラスタ対ブートストラップ（5,000 回）で 95% CI を算出した。GPU 生成評価は単一 NVIDIA L4（23.66 GB VRAM、BF16、PyTorch 2.14.1+cu130）で 7 構成（6.5–6.8M、600 step）の系列長 `S` を調整して全方式を等バイト予算（`4.84M–5.07M` B）で学習し、並列二分木 SU(2) 簡約（逐次積との最大差 `3.0×10^−7`）および条件入力単体テスト（`'a'` 対 `'z'` で `max_diff = 0.6736`）通過後、同一 64 B プロンプトから厳密 512 B を 5 回同期計時して Byte-LM（`1.00×`、中央値 `304.5 B/s`）比の相対速度および実生成パッチ長 `Gen K̄` を算出した。

## 4. 実験結果


### 4.1 単一スパン角度校正と固定符号表の平均軸効果


Table 2・Figure 1 より、`θ*(L)` は `L = 5, 16, 48` で `0.500 rad` より平均差を拡大し（`L = 48` で `+0.130`）、固定符号表の平均軸公式も `O(N)` 不偏 U-統計量推定（5 バッチ × 20,000 系列、計約 10^9 対）と絶対誤差 `≤ 0.00065`（全点で 1.1 SE 以内）で一致した。一方 `L = 5` では平均差が増えても `TPR@1%FPR` は `100.0% → 99.1%` へ微減しており、`θ*(L)` が平均差最適化に限られることが確認できる。
**Table 2.** 単一スパン角度校正（2,500 対 × 8ch）と固定符号表平均軸公式の検証。

| スパン長 | 解析 θ*(L) | θ*(L) マージン (TPR@1%FPR) | 0.500 rad マージン | 固定表負例 (理論 / 実測) |
| --- | --- | --- | --- | --- |
| L = 5 | 0.61328 | **0.52836** (99.1%) | 0.49280 (100.0%) | 0.13631 / 0.13687 ± 0.00079 |
| L = 16 | 0.42334 | **0.77613** (100.0%) | 0.75055 (100.0%) | 0.05327 / 0.05391 ± 0.00063 |
| L = 48 | 0.28503 | **0.89619** (100.0%) | 0.76618 (100.0%) | 0.01980 / 0.01985 ± 0.00036 |


> *[Figure: Figure 1]*
 **Figure 1.** 合成系列における解析角 `θ*(L)` と固定角 `0.500 rad` の平均分離マージン比較。

### 4.2 多言語検索・境界帰属・保存量と実行時メモリ


Table 3 に全 9 境界方式（物理パッチ単位 `[N_patches, 16] uint8` INT4、`N_patches ∈ [4,228, 22,856]`）の結果を示す。①**共有軸での角度優位**：全 9 方式で `0.425 rad` が `0.500 rad` を有意に上回った（`+1.11〜+5.25 pp`、全 9 方式で 95% CI が正、Figure 2）。②**境界比較**：`UTF8-Heuristic` は `Fixed-5B` 比 25% 少ない鍵数（`2.48× 対 3.32×`）で `95.94%`（先頭挿入 `96.00%`、挿入再同期 `99.4%`）を達成したが、`Fixed-5B`（`95.58%`）との全体差（`+0.36 pp [-0.49, +1.42]`）には統計的有意差を検出できなかった。因果 E-CPBC はリセット式（`91.33%`）・繰越式（`92.00%`、挿入再同期 `49.8%`）とも `UTF8-Heuristic`・`CDC`（`94.14%`）を下回り、繰越式とリセット式の全体差も有意ではない（`+0.67 pp [-1.04, +2.26]`）。③**容量と実行時メモリ**：`Fixed-24B` は永続鍵容量を原文比 `0.70×`（原文・ID 込み `1.88×`、Figure 3）へ圧縮する一方、精度低下（`-16.44 pp`）は先頭挿入（`-37.22 pp`）と途中挿入（`-28.12 pp`）に集中した。検索実行時は展開パッチ領域（`0.54–2.92 MB`）と `256 KB` の FP32 断片行列を別途確保し、検索遅延は `0.45–0.52 ms/query` であった。④**対等 16B INT4 MeanPool と 2,300 候補順序敏感アブレーション**：同一 16 B INT4・3 シード条件では無順序 `MeanPool` は 2,000 候補で `95.47% ± 0.44` と `UTF8-Heuristic`（`95.94%`）・`Fixed-5B`（`95.58%`）の双方を下回り、さらに 300 件のアナグラム誤候補を加えた **2,300 候補順序敏感索引**では可換 `MeanPool` が **`0.0%`** へ完全崩壊する一方、非可換 16 B INT4 `SU(2)` は **`93.17% ± 0.24`**（`UTF8-Heuristic`）・**`92.61% ± 0.24`**（`Fixed-5B`）を維持した。また `Fixed-12B` の `AB/BA` パッチ交換（200 対）では無重み和が `0.0%`、位置重み和（`α = 0.35`）で `100.0%` となり、2,000 候補実検索での位置重み導入コストは境界再同期する `UTF8-Heuristic` でわずか `-0.25 pp`（`head_ins +0.11 pp`）に留まる一方、再同期しない `Fixed-12B` では `head_ins -7.78 pp`（全体 `-4.53 pp`）低下した。

**⑤言語別内訳（EN / 日本語 3 バイト UTF-8 / Python）：**`θ = 0.425 rad` における言語別 Top-1 は、`UTF8-Heuristic` が `EN 99.08% / JA 89.00% / Py 99.75%`（`Fixed-5B`：`97.83% / 90.17% / 98.75%`、`CDC`：`96.33% / 88.42% / 97.67%`、`Causal-ECPBC-Reset`：`93.67% / 85.58% / 94.75%`、`Fixed-24B`：`79.58% / 78.83% / 79.00%`）。3 バイト UTF-8 の日本語が全方式で最も高難度であり、UTF-8 保護付の `UTF8-Heuristic` は保護なしの `CDC` を日本語で `+0.58 pp` 上回った。
**Table 3.** 共有軸 3 シード・43 文書クラスタでの 2,000 候補検索。永続容量には実行時展開バッファ（256 KB 行列等）を含まない。

| 境界方式 (2k 候補, 実 INT4) | 平均 K̄ | 再同期 (挿/等) | 永続鍵 (総量) | head_ins | mid_ins | mid_sub | mid_swap | 平均 Top-1 (0.425) | Δ(0.425−0.500) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B | 4.82 B | 0.0% / 100.0% | 3.32× (5.15×) | 91.78% | 96.56% | 97.00% | 97.00% | 95.58% ± 0.18 | +2.22 [+1.75, +2.74] |
| Fixed-8B | 7.88 B | 0.0% / 100.0% | 2.03× (3.54×) | 79.22% | 93.67% | 97.00% | 96.89% | 91.69% ± 0.68 | +5.22 [+4.17, +6.30] |
| Fixed-12B | 11.71 B | 0.0% / 100.0% | 1.37× (2.71×) | 69.89% | 86.78% | 97.00% | 97.00% | 87.67% ± 0.24 | +2.56 [+1.64, +3.56] |
| Fixed-16B | 15.47 B | 0.0% / 100.0% | 1.03× (2.29×) | 69.11% | 80.33% | 97.00% | 97.00% | 85.86% ± 0.35 | +5.19 [+3.90, +6.47] |
| Fixed-24B | 22.79 B | 0.0% / 100.0% | 0.70× (1.88×) | 54.56% | 68.44% | 96.78% | 96.78% | 79.14% ± 1.88 | +4.53 [+3.65, +5.45] |
| CDC (rolling hash) | 7.80 B | 97.3% / 98.1% | 2.05× (3.56×) | 93.78% | 94.11% | 94.67% | 94.00% | 94.14% ± 0.21 | +1.44 [+0.96, +1.95] |
| **UTF8-Heuristic** | 6.46 B | 99.4% / 99.4% | 2.48× (4.10×) | 96.00% | 95.56% | 96.00% | 96.22% | **95.94%** ± 0.22 | +1.11 [+0.65, +1.57] |
| Causal-ECPBC (Reset) | 5.14 B | 88.0% / 85.3% | 3.11× (4.89×) | 84.78% | 93.33% | 92.89% | 94.33% | 91.33% ± 0.49 | +5.25 [+4.54, +6.17] |
| Causal-ECPBC (Carryover) | 4.22 B | 49.8% / 42.8% | 3.80× (5.74×) | 89.78% | 93.00% | 91.78% | 93.44% | 92.00% ± 0.36 | +4.36 [+3.38, +5.52] |
| *MeanPool (16B INT4, 0% order)* | — | — | — | 95.67% | 95.67% | 94.56% | 96.00% | *95.47% ± 0.44* | — |


> *[Figure: Figure 2]*
 **Figure 2.** 同一共有軸・3 シードにおける先頭挿入（`head_ins`）Top-1 の角度比較（平均 ± 1 SD）。
> *[Figure: Figure 3]*
 **Figure 3.** 全 9 境界方式における永続 INT4 鍵容量比と 2,000 候補平均 Top-1（`θ = 0.425 rad`）。

### 4.3 相対生成速度比とホールドアウト BPB


Table 4・Figures 4–5 に等バイト学習（`4.84M–5.07M` B）・同一 512 B 生成条件での GPU 比較を示す。並列二分木 SU(2) 簡約により、固定間隔を 1 B→24 B へ広げると相対速度中央値は `1.00× → 3.45×`（IQR `[3.41, 3.51]`）へ単調上昇し、ピーク VRAM は `551.8 → 226.0 MB` へ半減、パッチ LM の BPB も `4.341 → 4.039` へ改善した。さらに学習時平均長（`Train K̄`）と自由生成時の実パッチ長（`Gen K̄ = 512 / global_steps`）を分離することで、動的 2 方式の速度逆転が明快に説明できる。貪欲生成では `UTF8-Heuristic` が `99.2%` のパッチで `EOS` 発火して短く切り上げる（`Gen K̄ = 4.00 B`、128 ステップ、`1.43×`、BPB `4.224`）のに対し、高 BPB の `Causal-ECPBC`（`4.628`）は `EOS` 発火率が `3.0%` に留まり上限 `max_k = 16` まで伸びる（`Gen K̄ = 15.52 B`、33 ステップ、`3.15×`）。全 7 構成の相対速度比は実生成パッチ長 `Gen K̄` に対して厳密に単調増加している（`1.00 < 4.00 < 4.97 < 11.91 < 15.52 < 23.27 B`）。同一 `5.07M` 学習バイト・同一 `K = 24` の通常埋め込み対照（`Fixed-24B + StdEmb`）と比べると、並列二分木 SU(2) は速度比の `88%`（`3.45×` 対 `3.93×`）を保ちつつ 3 言語すべてで BPB を `−0.056` 改善（`4.039` 対 `4.095`）した。ただし等バイト 600 step の最小 BPB は `Byte-LM`（`3.663`）である。
**Table 4.** 等バイト学習（600 step BF16・並列二分木 SU(2)・5 回同期 512 B 生成）での相対速度比と 3 言語 BPB。生成 K̄ = 512 / global_steps（検索と生成は独立試験）。

| 方式 (等バイト ~4.9M B, 512B 厳密) | 学習 B | 学習 / 生成 K̄ | 相対速度比 [IQR] | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | 平均 BPB ↓ | ΔBPB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (K=1) | 4.92M | 1.00 / 1.00 B | 1.00× [1.00, 1.00] | 3.949 | 3.933 | 3.106 | **3.663** | Ref |
| UTF8-Heuristic + SU(2) + Cond-GRU | 4.96M | 6.15 / 4.00 B | 1.43× [1.42, 1.48] | 4.364 | 4.404 | 3.905 | 4.224 | +0.561 |
| Fixed-5B + SU(2) + Cond-GRU | 4.90M | 5.00 / 4.97 B | 1.88× [1.88, 1.89] | 4.471 | 4.532 | 4.020 | 4.341 | +0.678 |
| Fixed-12B + SU(2) + Cond-GRU | 4.84M | 12.00 / 11.91 B | 2.81× [2.81, 2.82] | 4.296 | 4.401 | 3.873 | 4.190 | +0.527 |
| Causal-ECPBC + SU(2) + Cond-GRU | 4.86M | 5.63 / 15.52 B | 3.15× [3.14, 3.25] | 4.871 | 4.564 | 4.450 | 4.628 | +0.965 |
| Fixed-24B + SU(2) + Cond-GRU | 5.07M | 24.00 / 23.27 B | 3.45× [3.41, 3.51] | 4.163 | 4.258 | 3.695 | 4.039 | +0.376 |
| **Fixed-24B + StdEmb + Cond-GRU** | 5.07M | 24.00 / 23.27 B | **3.93×** [3.92, 4.00] | 4.214 | 4.314 | 3.756 | 4.095 | +0.432 |


> *[Figure: Figure 4]*
 **Figure 4.** Byte-LM を `1.00×` とした 5 回反復・512 B 自由生成の相対速度比（中央値と IQR）。
> *[Figure: Figure 5]*
 **Figure 5.** Figure 4 と同一並びでのホールドアウト 3 言語平均 BPB（低いほど良好）。

## 5. 限界


本評価には以下の境界がある。①等バイト 600 step の GPU 学習は総学習バイト数（`4.84M–5.07M` B）を揃えているが、総計算量（FLOPs）は方式間で一致しない。また検索と生成は別々の試験であり、統合モデル全体の速度比ではない。②永続 INT4 容量比は検索時に展開する一時バッファ（`256 KB` FP32 行列・パッチ展開領域）を含まない。③無重みパッチ和は等長パッチ交換（`AB/BA`）に対して可換であり、パッチ間順序を識別するには位置重みが必要である。④因果分割は軽量トライグラム推定器を用いており、`UTF8-Heuristic` と `Fixed-5B` の全体平均差は統計的に有意ではない。⑤Lean `P5-5` は整数成分四元数の代数恒等式であり、`S²` 上の確率期待値は機械検証対象外である。

## 6. 関連研究


BPE [5]・SentencePiece [6] は静的語彙に依存し、ByT5/CANINE [7] は語彙を排す代わりに系列長が増大する。動的パッチング（SpaceByte/MEGABYTE [8]、BLT・Fast BLT [9]）、算術等情報量窓 [10]、画像パッチ化（PIXEL [15]、PixelOmni [16]）は計算間隔を広げる。編集耐性分割には FastCDC [11]・改訂チャンク再利用 [14] があり、四元数 NLP [12]・非可換ホログラフィック表現（GHRR [13]、FHRR [14]）が構造化符号を扱う。本研究は単一回転角から編集別類似度を閉形式で予測し、実 bit-pack INT4 容量・境界再同期・条件付き生成を統制対照下で並べて検証した点に位置づけられる。

## 7. 結論


`θ*(L)` により校正した微小角 `SU(2)` 鍵とパッチ単位 16 B 実 INT4 パックは、共有軸下の全 9 境界方式で一貫した検索改善を示した。43 文書 2,000 断片索引では `UTF8-Heuristic` が `Fixed-5B` 比 25% 少ない鍵数で `95.94%` を達成し、アナグラム誤候補下でも `MeanPool`（`0.0%`）に対し `93.17%` を維持した一方、`Fixed-24B` は永続鍵を原文比 `0.70×`・相対生成速度を `3.45×〜3.93×` へ引き上げる一方、挿入編集での検索低下と Byte-LM に対する BPB 差という明確なトレードオフを伴う。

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
- Y. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks*, ACL 2019 (arXiv:1906.04393).
- C. Yeung et al., *Generalized Holographic Reduced Representations (GHRR)*, arXiv:2405.09689, 2024.
- Preprint, *FHRR and Quantized Phase Representations*, arXiv:2604.25939, 2026; *Chunk Reuse and Retrieval Under Document Edits*, arXiv:2610.31019, 2026.
- P. Rust et al., *PIXEL*, ICLR 2023; C. Xiao et al., *InfLLM*, NeurIPS 2024.
- Summer110622, *PixelOmni / Pixel* (commit 1225dbc), GitHub, 2026.
