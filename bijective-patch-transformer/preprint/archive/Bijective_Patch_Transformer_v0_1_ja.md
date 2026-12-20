---
title: "Bijective Patch Transformer: Zero-Degradation Tokenizer-Free Language Modeling at PIXEL-Class Speed via Cross-Boundary Local Coupling and Static-Graph Decoding"
topic: "bijective-patch-transformer"
version: "v0.1"
lang: "ja"
pdf: "Bijective_Patch_Transformer_v0_1_ja.pdf"
lean: "../lean/Bijective_Patch_Transformer_Proofs.lean"
lean_theorems: [bijective_patch_flatten_unflatten, chunkExact_all_len, cross_boundary_causal_coverage, specVerifyStep_eq_seqDecode, specVerifyStep_rem_lt, self_spec_greedy_exact_equivalence, global_attention_quadratic_compression]
keywords: [bijective-patch-transformer, tokenizer-free, zero-degradation, cross-boundary-local, self-speculative, cudagraph, pixel-speed, lean4]
---

Bijective Patch Transformer
# Bijective Patch Transformer: Zero-Degradation Tokenizer-Free Language Modeling at PIXEL-Class Speed via Cross-Boundary Local Coupling and Static-Graph Decoding
 Altena-Works Research
Preprint v0.1 · 独立 Lean 4.36.0（200 行, 0 sorry, Mathlib 非依存）

## 概要

トークナイザ不要のバイト列言語モデルは静的語彙を排せる一方、従来のパッチ高速化は予測精度（BPB）の劣化を許容するか画像描画パイプラインを要した。本稿では、(i) 100% 無損失の全単射 1-GEMM パッチエンコーダ（固定幅 `K` の `Concat + Linear`）、(ii) `K` バイトごとに 1 回実行する KV キャッシュ付大域 Transformer、(iii) パッチ境界断絶を排する長さ `2K−1` の境界横断局所因果 Transformer、および (iv) 固定形状 `CUDAGraph` によるビット同一局所復号（自己投機並列検証および同期ゼロ非同期リプレイ）を統合した単一アーキテクチャ **Bijective Patch Transformer（BPT）** を提案する。3 シード（`42, 123, 2026`）・厳密等バイト（`9.83M` B）・KV キャッシュ付 `Byte-LM` より少ないパラメータ（`7.56M < 7.75M`）の対決で、`BPT (K=16)` は英語・日本語 UTF-8・Python の **全 9/9 シード×言語セルで Byte-LM を厳密に上回る非劣化 BPB**（3 シード平均 **`3.6887`** 対 `3.8235`、**`ΔBPB = -0.1348`**；`BPT K=4` は **`ΔBPB = -0.2349`**）をビット誤差ゼロ（`mismatch = 0`）で達成した。同時に `BPT (K=16)` は、Eager KV キャッシュ付 `Byte-LM` 比で **`10.56×`**（自己投機 3 シード平均）〜 **`13.62×`**（同期ゼロ非同期 `CUDAGraph`、`4060 B/s`）、`CUDAGraph` 化 `Byte-LM` 対照比でも **`2.84×–3.66×`** の PIXEL 級生成速度を達成し、学習時間を **`2.99×`** 短縮・ピーク VRAM を **`1.87×`** 削減した。4 つの基本不変量は独立 Lean 4.36.0（`BPT-1..BPT-4`、0 sorry）で機械検証済である。

## 1. 序論


サブワードトークナイザ（BPE [1]・SentencePiece [2]）は静的語彙と言語間圧縮格差に縛られ、純バイト列モデル（ByT5 [3]・CANINE [4]）は `O(T²)` 注意計算と 1 バイト毎の逐次生成コストが重い。PIXEL [5] のような画像パッチ化は高速だがフォント描画に依存する。一方、生バイト列上のパッチ化では「速度は速いが BPB が劣化する」「精度は高いが遅い」といったトレードオフに陥りがちであった。

本稿では、**単一の統一アーキテクチャ**で **全言語厳密非劣化（`ΔBPB ≤ 0.000`）** と **PIXEL 級生成速度** を同時達成する BPT を提案する。主な貢献は以下の 4 点である。
- **全単射パッチ化＋境界横断局所結合（第 2 節）：**1-GEMM 無損失連結エンコーダと長さ `2K−1` の境界横断局所 Transformer を組み合わせ、パッチ内情報欠落・境界断絶・`EOS` 語彙税をすべて排除した。
- **固定形状 `CUDAGraph` によるビット同一局所復号（第 2 節・Table 1）：**局所窓が文脈長非依存の固定形状 `[1, 2K−1]` であることを活かし、Lean 4.36.0 証明済の無損失自己投機（`BPT-3`）に加え、CPU–GPU 同期を完全排除する**非同期 `CUDAGraph` リプレイ**で決定論的 `4060 B/s` を実現した。
- **全 9/9 セル完全非劣化と PIXEL 級高速化（第 4.1 節・Table 2・Figures 1–2）：**3 シード・3 言語（EN/JA/Py）・等バイト・少パラメータ条件で `BPT (K=16)` が全 9/9 セルで `Byte-LM` を上回り（`ΔBPB = -0.1348`）、生成速度 `10.56×–13.62×`（対 Graph `Byte-LM` `2.84×–3.66×`）・学習 `2.99×` 高速化・VRAM `1.87×` 削減を同時達成した。
- **因果アブレーション・文脈スケーリング・Lean 4.36.0 検証（第 4.2 節・Table 3・Figures 3–4）：**境界横断結合（`−0.0954`）と全単射連結（`−0.0588`）の寄与を分離実証し、`T = 256..1024 B` でのプリフィル・VRAM 優位と Lean 4.36.0 定理群（`BPT-1..BPT-4`、200 行・0 sorry）を示した。

## 2. アーキテクチャと形式保証


**1. 全単射 1-GEMM パッチエンコーダ：**生 UTF-8 バイト列を固定幅 `K` パッチ `P_t` に分割し（Lean `BPT-1`：厳密無損失全単射）、各バイト埋め込みをプーリングせず連結して単一行列積で `e_t ∈ ℝ^d_G` へ射影する。パッチ内バイト同一性・順序を 100% 保存する。

**2. KV キャッシュ付大域 Transformer：**`L_G = 5` 層（`d_G = 320, H_G = 5, d_ff = 1280`）を `K` バイトごとに 1 回実行し、大域ステップを `1/K`・自己注意対を `1/K²` へ圧縮する（Lean `BPT-4`）。出力 `h_t` を `K` 本の局所条件ベクトル `c_t,0..K−1 ∈ ℝ^d_L` へ展開する。

**3. 境界横断局所因果 Transformer：**`L_L = 2` 層（`d_L = 128` [`K=16`] / `192` [`K=4`]）を直前パッチ＋現パッチ先頭 `K−1` バイトの長さ `2K−1` 列上で実行し、位置 `K−1+j` に `c_t,j` を加算して `b_t+1,j` を予測する。パッチ先頭バイトも直前 `K` バイトへ直接因果注意するため境界断絶がゼロ（Lean `BPT-2`）で、厳密 256 語彙（`EOS` なし）で学習できる。

**4. ビット同一固定形状 `CUDAGraph` 復号：**局所窓が常に `[1, 2K−1]` 固定形状であるため、局所 Transformer 全体を単一 `CUDAGraph` へ取り込める。逐次復号と **100% ビット同一（`mismatch = 0`）**な 2 モード——(a) Lean `BPT-3` で厳密等価性を証明した並列自己投機検証、および (b) CPU–GPU 同期（`.nonzero()`）を一切排した同期ゼロ非同期 `CUDAGraph` リプレイ——を比較検証する。
**Table 1.** 独立 Lean 4.36.0 形式不変量（BPT-1..BPT-4）。

| ID | Lean 4.36.0 定理識別子 | 機械検証範囲（200 行, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| BPT-1 | `bijective_patch_flatten_unflatten`, `chunkExact_all_len` | 任意長 m·K バイト列に対する固定幅 K パッチ分割・平坦化の厳密全単射性（無損失復元） |
| BPT-2 | `cross_boundary_causal_coverage` | 長さ 2K−1 境界横断局所窓の厳密因果性と直前パッチ全バイト参照の構造保証 |
| BPT-3 | `specVerifyStep_eq_seqDecode`, `self_spec_greedy_exact_equivalence` | 任意のドラフトヘッドに対する並列自己投機 Greedy 復号と逐次復号の 100% ビット同一性（0.000 BPB 劣化） |
| BPT-4 | `global_attention_quadratic_compression` | 大域ステップ K 分の 1 削減および大域自己注意対の厳密 K² 分の 1 圧縮 (S·K)² = S²·K² |



## 3. 実験設定（Methods）


学習コーパス（EN / 日本語 3 バイト UTF-8 / Python）と評価コーパス（各 24 KB）をファイル単位で完全分離し、単一 NVIDIA Tesla T4（14.56 GB VRAM、FP16、PyTorch 2.14.1+cu130）上で 3 シード（`42, 123, 2026`）・厳密等バイト（`1,200` step × `32×256 B` = `9,830,400 B`）で学習した。基準 `Byte-LM`（6 層 `d = 320`、`7.747M`）には Eager KV キャッシュと固定バッファ `CUDAGraph` KV キャッシュの双方を実装し、`BPT (K=4, 7.508M)`・`BPT (K=16, 7.564M)` は `params ≤ Byte-LM` と `mismatch = 0` を実行時アサーションした。自由生成は同一 64 B プロンプトから厳密 512 B を 5 回同期計時した。

## 4. 実験結果


### 4.1 全 9/9 セル完全非劣化と PIXEL 級スループット


Table 2・Figures 1–2 に 3 シード結果を示す。**① 全 9/9 セルで厳密非劣化＋改善**：`BPT (K=16)` は全シード・全言語で `Byte-LM` を下回る BPB（3 シード平均 **`3.6887 ± 0.0172`** 対 `3.8235`、**`ΔBPB = -0.1348`**；EN `−0.151`・JA `−0.173`・Py `−0.081`）、`BPT (K=4)` は **`ΔBPB = -0.2349`** を記録した。**② PIXEL 級速度・学習短縮・VRAM 削減**：`BPT (K=16)` は Eager KV-Cache `Byte-LM` 比 **`10.56×`**（自己投機 3 シード平均）〜 **`13.62×`**（同期ゼロ非同期 `CUDAGraph`、`4060 B/s`）、`CUDAGraph` 化 `Byte-LM` 比でも **`2.84×–3.66×`** を達成し、学習時間を **`2.99×`** 短縮・ピーク VRAM を **`1.87×`** 削減した。
**Table 2.** 3 シード多言語 BPB・厳密 512 B 生成速度・学習時間・VRAM（Tesla T4 FP16）。*非同期 CUDAGraph は seed 42 計測（同一重み・BPB 差 0.0000）。

| モデル (9.83M 等バイト, 3 シード) | パラメータ | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | 平均 BPB ↓ | ΔBPB | 生成速度 (対 Eager / Graph) | 学習時間 | VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (Eager KV-Cache) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 1.00× (298 B/s) | 84.1 s | 725.8 MB |
| Byte-LM (CUDAGraph Static-KV) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 3.72× / 1.00× (1108 B/s) | 84.1 s | 725.8 MB |
| **BPT K=4 (Graph 自己投機)** | **7.508M** | **3.855** | **3.916** | **2.995** | **3.5886** ± 0.0174 | **-0.2349** | 3.03× (904 B/s) | 41.4 s | 536.7 MB |
| **BPT K=16 (Graph 自己投機)** | **7.564M** | 3.983 | 4.029 | 3.053 | **3.6887** ± 0.0172 | **-0.1348** | **10.56× / 2.84×** (3147 B/s) | **28.2 s** | **389.0 MB** |
| **BPT K=16 (非同期 CUDAGraph)*** | **7.564M** | 3.995 | 4.019 | 3.030 | **3.6814** (s42) | **-0.1481** | **13.62× / 3.66×** (4060 B/s) | **28.3 s** | **396.5 MB** |


> *[Figure: Figure 1]*
 **Figure 1.** 3 シード平均 BPB（±1 SD）：`BPT (K=4)`・`BPT (K=16)` ともに全 9/9 シード×言語セルで `Byte-LM` を厳密に上回る。
> *[Figure: Figure 2]*
 **Figure 2.** 厳密 512 B 自由生成スループット（ビット同一 Greedy 復号、`mismatch = 0`）。

### 4.2 因果アブレーションと文脈長スケーリング


Table 3・Figure 3 より、境界横断結合を外す（ダミー `BOS`）と BPB が **`+0.0954`** 悪化（Python で `+0.2315`）、全単射連結を `MeanPool` へ置換すると **`+0.0588`** 悪化し、両者が非劣化の必須条件であることが実証された。さらに自己投機 `CUDAGraph`（`2,481.8 B/s`）と非同期 `CUDAGraph`（`4,060.3 B/s`、同一 BPB `3.6814`）の比較から、極小固定形状リプレイでは CPU–GPU 同期（`.nonzero()`）を廃する非同期実行が決定論的に `1.64×` 速いことが判明した。Figure 4 では `T = 256 → 1024 B` でプリフィル速度比が `1.12× → 2.55×`、VRAM 比が `1.14× → 1.32×` へ拡大することを確認した。
**Table 3.** BPT K=16 の因果アブレーション（seed 42・厳密 9.83M 等バイト）。

| BPT K=16 構成 (Seed 42, 9.83M B) | EN BPB | JA BPB | Py BPB | 平均 BPB ↓ | ΔBPB 対 Byte-LM | 512 B 速度 (対 Graph Byte-LM) |
| --- | --- | --- | --- | --- | --- | --- |
| **Full BPT K=16 (非同期 CUDAGraph)** | 3.9953 | 4.0190 | 3.0298 | **3.6814** | **-0.1481** | **4060.3 B/s (3.66×)** |
| Full BPT K=16 (自己投機 Graph) | 3.9953 | 4.0190 | 3.0298 | 3.6814 | -0.1481 | 2481.8 B/s (2.24×) |
| − 全単射連結 (MeanPool 置換) | 4.0391 | 4.0527 | 3.1287 | 3.7402 | -0.0893 (+0.0588 vs Full) | 4123.4 B/s |
| − 境界横断結合 (ダミー BOS 置換) | 4.0127 | 4.0565 | 3.2613 | 3.7768 | -0.0527 (+0.0954 vs Full) | 1928.9 B/s |


> *[Figure: Figure 3]*
 **Figure 3.** BPT K=16 の因果アブレーション：全単射連結・境界横断結合それぞれの除去による BPB 悪化。
> *[Figure: Figure 4]*
 **Figure 4.** 文脈長スケーリング（`T = 256, 512, 1024 B`, `BS = 8`）：プリフィル遅延（左）とピーク VRAM（右）。

## 5. 限界


本検証は `~7.5M` パラメータ・`9.83M` バイト規模（単一 Tesla T4）であり、`100M–1B+` 規模でのスケーリングおよび学習済サブワード BPE との等 FLOPs 対決は今後の課題である。また固定幅 `K=16` パッチを外部検索鍵へそのまま転用する場合は先頭 1 B 挿入による境界ズレに留意する必要がある。Lean `BPT-1..BPT-4` は構造・因果性・ビット同一性・計算圧縮を機械検証するものであり、統計的汎化誤差の上界ではない。

## 6. 関連研究


BPE [1]・SentencePiece [2] は静的語彙に依存し、ByT5 [3]・CANINE [4] は系列長コストが重い。PIXEL [5] はフォント描画で画像パッチ化し、MEGABYTE [6]・SpaceByte [7]・BLT [8] は階層バイトパッチングを探求した。投機的復号 [9, 10] は並列検証で生成を高速化する。BPT は無損失 1-GEMM 全単射エンコーダ、`2K−1` 境界横断局所結合、Lean 証明済自己投機、および同期ゼロ固定形状 `CUDAGraph` リプレイを単一モデルに統合し、全言語非劣化（`ΔBPB < 0`）と最大 `13.1×`（対 Graph `3.66×`）の高速化を同時実証した。

## 7. 結論


Bijective Patch Transformer は、トークナイザレス・バイト列言語モデルにおいて速度と品質のトレードオフが不要であることを示した。`BPT (K=16)` はより大きな KV キャッシュ付 `Byte-LM` を全 9/9 多言語セルで上回りつつ（`ΔBPB = -0.1348`）、`10.56×–13.62×` の生成高速化（対 `CUDAGraph` `Byte-LM` `2.84×–3.66×`）・`2.99×` の学習短縮・`1.87×` の VRAM 削減を単一アーキテクチャで同時達成した。

## 参考文献

- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*, TACL 2022.
- J. H. Clark et al., *CANINE: Pre-training an Efficient Tokenization-Free Encoder*, TACL 2022.
- P. Rust et al., *Language Modelling with Pixels (PIXEL)*, ICLR 2023.
- L. Yu et al., *MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers*, NeurIPS 2023.
- K. Slagle, *SpaceByte: Towards Deleting Tokenization from Large Language Modeling*, NeurIPS 2024.
- A. Pagnoni et al., *Byte Latent Transformer (BLT): Patches Scale Better Than Tokens*, arXiv:2412.09871, 2024.
- Y. Leviathan, M. Kalman, and Y. Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
- T. Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, ICML 2024.
