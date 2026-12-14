---
title: "Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding"
topic: "phase-cp-ecpbc"
version: "v0.5"
lang: "ja"
pdf: "Phase_CP_ECPBC_v0_5_ja.pdf"
lean: "../lean/Phase_CP_ECPBC_Proofs.lean"
lean_theorems: [normSq_phaseOne, phaseInner_phaseMul_left, normSq_phaseMul, phase_cp_unit_norm_and_common_byte_cancel, startsWithLeadingByte_append, patchLoop_preserves_char_boundaries, utf8_continuation_guard_preserves_char_boundaries, patchLoop_flatten, ecpbcPatch_flatten, hard_flush_lossless_bijection_and_revocation_isolation, sumInfo_append, iso_info_patch_count_upper_bound, quat_mul_normSq, quat_mul_sub_left, quat_mul_sub_right, quat_left_right_isometry, quat_sub_inner_formula, quat_swap_commutator_formula, pure_imag_quat_aabb_eq_bbaa, affine32_comp_assoc, affine32_comp_id, affine32_comp_apply, affine32_invertible_of_mul_inv]
keywords: [phase-cp, ecpbc, tokenizer-free, su2-quaternion, theta-star, packed-int4, gpu-free-gen, edit-resync, lean4]
---

Phase-CP ＆ E-CPBC (v0.5)
# Phase-CP and E-CPBC: Calibrated Small-Angle SU(2) Key Geometry, Bit-Packed INT4 Retrieval, and Real GPU Conditional Local Decoding
 Altena-Works Research
プレプリント v0.5：最適角 θ*(L)・2,000 候補実 bit-pack INT4 パレート・境界帰属の厳密分離・NVIDIA L4 実自由生成

Preprint v0.5 (Archive Concept DOI: 10.5281/zenodo.25148415) · 独立 Lean 4.36.0（P5-1..P5-6, 690 行, 0 sorry, Mathlib 非依存）

## Abstract

永続外部 KV 記憶を UTF-8 生バイト列上で直接運用すると、局所編集による固定境界ズレが下流検索を脅かす。本稿 **v0.5** は v0.4 査読の全指摘（A〜D・§4〜§6）を解消し、中心仮説*「校正済み微小角 SU(2) 鍵が境界ズレに耐えるなら、大域間隔 K をどこまで広げられるか」*を CPU＋NVIDIA L4 GPU で検証した。①長さ最適角 `θ*(L) = arccos(L^−1/[2(L−1)])`（`L=5/16/48` で `0.613/0.423/0.285 rad`）を実証し、`θ=0.425 rad` が v0.4 の `0.500 rad` を 2,000 候補実検索で **+1.92〜+5.33 pp**（`head_ins` **+5.00〜+10.34 pp**）上回ることを示した。②文書完全分離・**40 評価文書均等カバーの 2,000 候補 EN/JA/Python 索引**（類似誤候補・UTF-8 妥当編集・純粋隣接入替・**パッチ単位実 bit-pack `[N_patches, 16] uint8` 16 B/key INT4**）で、v0.4 のヒューリスティック境界を **`UTF8-Heuristic`** と明示改名し、真の因果自己情報量 **`Learned-Causal-ECPBC`**・`CDC`・`Fixed-5..24B` と分離比較した。結果、`Fixed-5B`（**96.17%**、挿入再同期 `0.0%`）と `UTF8-Heuristic`（**96.00%**、256B 窓挿入再同期 `99.20%`、40 文書クラスタ 95% CI `−0.17 pp [−1.06, +0.70]` で全体は統計的同等、`head_ins` は `96.00% 対 93.33%` で優位かつ鍵容量 25% 減）がいずれも `Learned-Causal-ECPBC`（**92.00%**、挿入再同期 `87.82%`）を上回り、v0.4 の高検索率は学習型分割ではなく UTF-8 保護ヒューリスティック境界の寄与であることを誠実に訂正した。③`Fixed-K` を 5B→24B へ広げると packed-INT4 鍵容量は原文比 **3.32× → 0.70×**（原文＋ID 込み `5.15× → 1.88×`）へ圧縮される一方、2k 検索 Top-1 は `96.17% → 80.33%` へ低下する。④**NVIDIA L4 GPU**（BF16、約 6.3–6.6M）上で直前バイトを次状態へ帰還する**真の条件付き GRU 局所復号器**（単体テスト `max_diff=0.6736`）を学習・実測し、`K=1→24B` で実自由生成速度が **3.10 倍**（`256.1 → 794.1 B/s`）・パッチ LM BPB が `4.394 → 3.991` へ改善する一方、600 step の生 BPB では Byte-LM（`3.684`）が優位であり、eager PyTorch では 5,000 B/s に未達であることを明示報告する。

## 1. 関連研究と v0.5 の中心仮説


関連研究として BPE [5]・SentencePiece [6]・ByT5/CANINE [7]・SpaceByte/MEGABYTE [8]・BLT および Fast BLT [9]・Equal-Info Windows [10]・FastCDC [11]・四元数 NLP [12]・GHRR [13]・FHRR 量子化位相および編集再利用 [14]・PIXEL/InfLLM [15]・PixelOmni [16] を整理する。v0.5 の中心仮説は、*「微小角 SU(2) 鍵が境界ズレ下でも検索性能を保つなら、大域間隔 K（5B〜24B）を広げたときの packed-INT4 容量・2,000 候補検索精度・NVIDIA L4 実自由生成速度／BPB の厳密なパレート境界はどこにあるか」*である。

## 2. 最適角 θ*(L) の閉形式導出と Lean 4.36.0 証明範囲の厳密化


独立軸理想モデルで長さ `L` の負例期待内積を `cos^2Lθ` と置くと、1B 置換との平均差 `x − x^L`（`x=cos²θ`）を最大化する角度は **`θ*(L) = arccos(L^−1/[2(L−1)])`** となる（`L=5/16/48` で `0.613/0.423/0.285 rad`、Table 1）。長さごとに角度を変えると挿入前後の共通部符号が壊れるため、固定 8 チャネルを複数角に配分した**固定多角チャネルバンク**（`[0.285..0.613]`）も対照評価した。Table 2 では Lean 4.36.0 の証明範囲を厳密化する：**P5-5** は整数成分四元数上の代数恒等式を機械検証しており（実数体への代数拡張は妥当だが `S²` 上の確率的期待値は解析＋実測）、**P5-6** はモジュラー逆元 `aInv·a=1` 仮定下の状態変換可逆性のみを示す（固定幅指紋の無衝突性は主張しない）。
**Table 1（角度校正）.** θ*(L) の 2,500 対 × 8ch 検証。L=48 では θ*(48)=0.285 rad が 0.500 rad 比 +0.130 マージン増。

| スパン長 L | 解析最適角 θ*(L) | θ*(L) マージン (TPR@1%FPR) | θ=0.500 マージン (v0.4) | 固定多角バンク |
| --- | --- | --- | --- | --- |
| L = 5 | 0.6133 rad | **+0.52836** (99.1%) | +0.49280 (100.0%) | +0.43619 (99.8%) |
| L = 16 | 0.4233 rad | **+0.77613** (100.0%) | +0.75055 (100.0%) | +0.72653 (100.0%) |
| L = 48 | 0.2850 rad | **+0.89619** (100.0%) | +0.76618 (100.0%) | +0.78720 (100.0%) |


**Table 2.** Lean 4.36.0 6 定理群と数学的保証範囲の厳密な境界。

| # | Lean 4.36.0 定理 (Phase_CP_ECPBC_Proofs.lean) | 検証済み範囲（690 行, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| P5-1 | `phase_cp_unit_norm_and_common_byte_cancel` | Brahmagupta-Fibonacci 環閉性：任意長 K で単位ノルム = 1・共通バイト位相相殺 |
| P5-2 | `utf8_continuation_guard_preserves_char_boundaries` | ビットマスク保護 (b &&& 0xC0) == 0x80 による UTF-8 文字境界破損ゼロ |
| P5-3 | `hard_flush_lossless_bijection_and_revocation_isolation` | 無損失フラット化全単射・セッション境界ハードフラッシュによる撤回汚染遮断 |
| P5-4 | `iso_info_patch_count_upper_bound` | 除算不要上界 M_ent * B <= H_tot による情報量削減と圧縮率の直結 |
| **P5-5** | `quat_left_right_isometry`, `quat_sub_inner_formula`, `quat_swap_commutator_formula`, `pure_imag_quat_aabb_eq_bbaa` | 整数成分四元数の代数恒等式（左右等長性・1B 置換内積・交換子・純虚 AABB=BBAA）；実数体への代数拡張は妥当だが S² 確率期待値は解析＋実測（Lean 対象外） |
| **P5-6** | `affine32_comp_assoc`, `affine32_comp_id`, `affine32_comp_apply`, `affine32_invertible_of_mul_inv` | UInt32 アフィン状態遷移の結合律・単位元・モジュラー逆元 aInv*a=1 下の可逆性（固定幅指紋の無衝突性は含意しない） |



## 3. 実測結果：2,000 候補実 INT4 検索 ＆ NVIDIA L4 Stage C

> *[Figure: Figure 1: v0.5 角度校正・2k 候補実 INT4 パレート・L4 GPU 自由生成]*
 **Figure 1.** (01) 解析最適角 `θ*(L)` マージンと `θ=0.425` 対 `0.500 rad` の実 INT4 `head_ins` 改善（`+5.0〜+10.3 pp`）；(02) 実 bit-pack `16 B/key` INT4 容量比対 2,000 候補 EN/JA/Python Top-1 のパレート境界；(03) NVIDIA L4 GPU での実自由生成速度（`256.1 → 794.1 B/s`、`3.10×`）と 3 言語 BPB。

### 3.1 文書分離 2,000 候補多言語検索 ＆ 実 bit-pack INT4（16 B/key）


校正文書（EN 4・JA 4・Py 39）と評価文書（EN 6・JA 6・Py 29）をファイル単位で完全分離し、**40 評価文書を均等クォータでカバーする 2,000 件の UTF-8 妥当断片**（原文 96,351 B）上で 1,200 試行（UTF-8 妥当編集・純粋隣接入替・**全 4 種編集 `head_ins / mid_ins / mid_sub / mid_swap`**；マイクロ平均境界再同期は 256B 連続窓 300 本で計測し全 Fixed-K の厳密 `0.0%` 挿入再同期を確認）を実測した（Table 3）。全 2,000 断片の個別パッチ鍵をそのまま物理 `[N_patches, 16] uint8` ニブル配列（`N_patches ∈ [4230, 20000]`、`nbytes == 16 × N_patches`＋4B ID＋4B 共通スケール）へ bit-pack し、同一物理バッファから復元・集約して検索精度を計測した（容量比と検索劣化の物理一致を保証）。①**境界帰属の訂正**：`Fixed-5B`（**96.17%**、INT4 劣化 `0.00 pp`）と `UTF8-Heuristic`（**96.00%**、挿入再同期 `99.20%`、INT4 劣化 `−0.08 pp`、`head_ins 96.00% 対 93.33%`）は全体で統計的同等（`−0.17 pp [−1.06, +0.70]`）である一方、真の因果 `Learned-Causal-ECPBC` は **92.00%**（挿入再同期 `87.82%`、40 文書クラスタ 95% CI `−4.17 pp [−5.99, −2.67]`）へ低下した。②**`θ=0.425` が全条件で `0.500 rad` を凌駕**：Fixed-5B で `96.17% 対 94.25%`（`head_ins +7.00 pp`）、Fixed-24B で `80.33% 対 77.92%`（`head_ins +5.00 pp`）、Causal-ECPBC で `92.00% 対 86.67%`（`head_ins +10.34 pp`）。③**容量対検索パレート**：Fixed-5B→24B で鍵容量は原文比 **`3.32× → 0.70×`**（原文＋ID 込み `5.15× → 1.88×`）へ圧縮され、検索精度は `−15.83 pp [−19.08, −13.15]` のトレードオフとなる。
**Table 3（Stage B v0.5）.** 40 評価文書均等カバー 2,000 候補での 8 境界方式比較（物理パッチ単位 [N_patches, 16] uint8 INT4）。文書クラスタ対 95% CI（5,000 回抽出・n_clusters=40、Fixed-5B 比）：UTF8-Heur −0.17pp [−1.06, +0.70]（全体は統計的同等）、Causal-ECPBC −4.17pp [−5.99, −2.67]、Fixed-16B −11.42pp [−13.71, −9.15]、Fixed-24B −15.83pp [−19.08, −13.15]。

| 境界方式 (2,000 候補, 実 INT4 16B, θ=0.425) | 平均 K̄ | 再同期 (挿入 / 等長) | INT4 鍵 (総容量) / 原文 | head_ins | mid_ins | mid_sub | mid_swap | 平均 Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-5B | 4.82 B | 0.0% / 100.0% | 3.32× (5.15×) | 93.33% | 97.00% | 97.00% | 97.33% | 96.17% |
| Fixed-8B | 7.88 B | 0.0% / 100.0% | 2.03× (3.54×) | 82.33% | 93.00% | 97.00% | 97.33% | 92.42% |
| Fixed-12B | 11.71 B | 0.0% / 100.0% | 1.37× (2.71×) | 71.67% | 88.33% | 96.33% | 97.33% | 88.42% |
| Fixed-16B | 15.47 B | 0.0% / 100.0% | 1.03× (2.29×) | 66.00% | 78.67% | 97.00% | 97.33% | 84.75% |
| Fixed-24B | 22.79 B | 0.0% / 100.0% | 0.70× (1.88×) | 53.33% | 74.00% | 97.00% | 97.00% | 80.33% |
| CDC (rolling hash) | 7.80 B | 97.5% / 98.0% | 2.05× (3.56×) | 94.33% | 94.00% | 93.67% | 96.67% | 94.67% |
| **UTF8-Heuristic** | 6.44 B | 99.2% / 99.4% | 2.49× (4.11×) | 96.00% | 95.67% | 96.00% | 96.33% | **96.00%** |
| Learned-Causal-ECPBC | 5.15 B | 87.8% / 83.5% | 3.11× (4.89×) | 87.67% | 93.33% | 92.67% | 94.33% | 92.00% |



### 3.2 NVIDIA L4 GPU Stage C：真の条件付き局所復号・実自由生成・同一索引 RPER


v0.4 の CPU 模擬式（`t_byte=(1000+12)/K̄+3.66+3 µs/B`）を置き換え、直前生成バイト `b_t−1` を次状態へ帰還する**真の条件付き GRU 局所復号器**（単体テスト PASS：`'a'→'z'` で次分布最大差 `0.6736`）を実装し、NVIDIA L4 GPU（BF16、600 step）で 5 構成（6.3–6.6M）を学習・実測した（Table 4）。`K=1→24B` で実自由生成速度は **3.10 倍**（`256.1 → 794.1 B/s`）、パッチ LM BPB も `4.394 → 3.991` へ改善したが、600 step 生 BPB では Byte-LM（`3.684`）が優位であり、eager PyTorch `B=1` では 5,000 B/s 目標に未達である。また**同一 128 スパン RPER KV 索引**での先頭 1B 挿入検索では `Learned-Causal-ECPBC + SU(2) INT4`・`Fixed-24B + SU(2) INT4` とも `100.0%`（正規化コサイン `0.9969 / 0.8097`）、`Fixed-5B` が `98.44%`（`0.9832`）となり、Table 3 の 2,000 候補検索とは難易度が異なることを明示分離した。
**Table 4（Stage C GPU）.** NVIDIA L4 GPU 上の実学習・3 言語 BPB・実自由生成（Byte-LM 256B・パッチ系 ≥512B 生成）・ピーク VRAM。

| モデル構成 (NVIDIA L4 BF16, 600 Steps) | パラメータ | 平均 K̄ | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | 平均 BPB ↓ | L4 実自由生成速度 | ピーク VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-Level LM (K=1) | 6.31M | 1.00 B | 3.960 | 3.950 | 3.142 | 3.684 | 256.1 B/s (1.00×) | 554.4 MB |
| Fixed-5B + SU(2) + Cond-GRU | 6.62M | 5.00 B | 4.527 | 4.580 | 4.077 | 4.394 | 507.7 B/s (1.98×) | 291.7 MB |
| Fixed-12B + SU(2) + Cond-GRU | 6.62M | 12.00 B | 4.207 | 4.309 | 3.753 | 4.090 | 699.6 B/s (2.73×) | 362.5 MB |
| **Fixed-24B + SU(2) + Cond-GRU** | 6.62M | 24.00 B | 4.119 | 4.255 | 3.600 | 3.991 | **794.1 B/s** (3.10×) | 484.1 MB |
| Learned-Causal-ECPBC + SU(2) + Cond-GRU | 6.62M | 5.63 B | 4.835 | 4.585 | 4.385 | 4.601 | 394.8 B/s (1.54×) | 404.5 MB |



## 4. 明示的限界と結論
  **v0.5 の明示的限界：**(1) eager PyTorch `B=1` の L4 実自由生成は最大 `794.1 B/s`（Byte-LM 比 3.10 倍）であり、5,000 B/s 達成には CUDA Graph や融合局所 GRU カーネルが必須。(2) 6.3–6.6M・600 step ではパッチ LM の生 BPB（`3.991`）は Byte-LM（`3.684`）に及ばず、小規模 BPE の優位も残存。(3) 真の因果 `Learned-Causal-ECPBC` は 40 文書 2,000 候補検索で `UTF8-Heuristic`（`96.00%`）・`Fixed-5B`（`96.17%`）を下回る（`92.00%`）。(4) Lean `P5-5` は整数四元数上の代数恒等式であり、`S²` 確率期待値は解析＋実測。

**結論：**最適角 `θ*(L)` による校正、パッチ単位の物理 `[N_patches, 16] uint8` INT4、および境界方式の厳密分離により、40 評価文書上の `UTF8-Heuristic + Small-θ INT4`（`96.00%` Top-1・`head_ins 96.00%`・挿入再同期 `99.20%`）と `Fixed-24B`（鍵容量原文比 `0.70×`・NVIDIA L4 実自由生成 `3.10×` 高速化 `794.1 B/s`）を結ぶ誠実かつ再現可能な設計パレート境界を確立した。

## References

- Altena, *Do Language Models Dream of Negative Space? (v0.8)*, Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026.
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
