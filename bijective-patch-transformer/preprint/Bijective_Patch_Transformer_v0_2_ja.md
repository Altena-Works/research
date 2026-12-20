---
title: "Bijective Patch Transformer：境界横断因果結合と固定形状グラフ復号によるトークナイザ不要バイト列言語モデリング"
topic: "bijective-patch-transformer"
version: "v0.2"
lang: "ja"
pdf: "Bijective_Patch_Transformer_v0_2_ja.pdf"
lean: "../lean/Bijective_Patch_Transformer_Proofs.lean"
lean_theorems: [bijective_patch_flatten_unflatten, chunkExact_all_len, cross_boundary_causal_coverage, specVerifyStep_eq_seqDecode, specVerifyStep_rem_lt, self_spec_greedy_exact_equivalence, global_attention_quadratic_compression, async_static_graph_exact_equivalence, graph_refines_prefix_invariant, graph_refines_iff_rollout_exact, prefix_invariant_iff_exists_oracle, utf8_split_window_full_recovery, local_window_exact, local_window_size, local_buffer_visible_iff, utf8_prefix_visible_iff, utf8_all_visible_iff, utf8_final_iff_all, utf8_all_prefix_recovery, utf8_sharp_counterexample, utf8_uniform_iff, utf8_rfc3629_recovery, utf8_rfc3629_uniform_iff, async_vs_spec_crossover_iff, offset_crossover_iff, latency_shift, bpt_global_le_local_cube_law, score_eq, compare_widths, optimal_width_iff, meanpool_swap_collision, concat_pair_injective, pool_perm, concat_inj, projected_iff]
keywords: [bijective-patch-transformer, tokenizer-free, cross-boundary-causal, static-graph-refinement, self-speculative, async-cudagraph, utf8-rfc3629, discrete-optimality, lean4]
---

# Bijective Patch Transformer：境界横断因果結合と固定形状グラフ復号によるトークナイザ不要バイト列言語モデリング

    
Altena-Works Research

    
Preprint v0.2 · 独立 Lean 4.36.0（817 行, 8 定理群・35 公開定理, 0 sorry, Mathlib 非依存）

  

  ## 概要

トークナイザ不要のバイト列言語モデルは静的語彙を排せる一方、従来のパッチ高速化は予測精度（BPB）の劣化を許容するか画像描画パイプラインを要した。本稿では、(i) 可逆な固定幅バイト分割に順序保存連結と単一学習可能線形射影を組み合わせたパッチエンコーダ（バイト埋め込みの単射性かつ到達可能連結符号の分離を単射性の必要十分条件として証明）、(ii) `K` バイトごとに 1 回実行する KV キャッシュ付大域 Transformer、(iii) パッチ境界断絶を排する固定長 `2K−1` バッファ上の境界横断局所因果 Transformer、および (iv) 因果的接頭不変性と逐次予測オラクル整合のもとで厳密 Greedy 出力同値性が証明可能な固定形状 `CUDAGraph` 局所復号（自己投機並列検証・同期ゼロ非同期リプレイ）を統合した単一アーキテクチャ **Bijective Patch Transformer（BPT, v0.2）** を提案する。3 シード（`42, 123, 2026`）・同一学習バイト予算（`9.83M` B）・KV キャッシュ付 `Byte-LM` より少ないパラメータ（`7.56M < 7.75M`）の対決で、`BPT (K=16)` は英語・日本語 UTF-8・Python の **全 9/9 シード×言語セルで Byte-LM を厳密に上回る BPB**（3 シード平均 **`3.6887`** 対 `3.8235`、**`ΔBPB = -0.1348`**；`BPT K=4` は **`ΔBPB = -0.2349`**）を達成しつつ、Eager KV-Cache 比 **`10.56×`**（自己投機 3 シード平均；GPU 上で逐次復号と直接比較し `mismatch = 0`）〜 **`13.12×`**（同期ゼロ非同期 `CUDAGraph`、Seed 42 `4060 B/s`；アルゴリズム同値性は Lean の必要十分条件と CPU 全列挙監査で検証済、保存済 GPU ログでの直接比較は未記録）、`CUDAGraph` 化 `Byte-LM` 比 **`2.84×–3.66×`** の高速生成と記録ベンチマーク総時間 **`2.99×`** 短縮・ピーク VRAM **`1.87×`** 削減を実現した。**v0.2 形式・CPU 監査：**独立 Lean 4.36.0（**8 定理群・全 35 公開定理・0 sorry**）と 5 つの決定論的 CPU 監査スイートにより、(a) 未確定バッファを含む固定長グラフ洗練の必要十分条件（`BPT-5`；`524,288` 全件／`7,864,320` 部分ロールアウト・逆方向 `524,288` 対で違反 `0`、故障 `10/10`）、(b) 任意 `m` バイト符号の全継続バイトにおける厳密因果接頭可視性（全アラインメント一様可視 ⇔ `K ≥ m−1`、RFC 3629 全 1〜4 バイト UTF-8 で **`K ≥ 3`** が必要十分；`BPT-6`、`700` 位置・全 `1,112,064` スカラ・違反 `0`・故障 `11/11`）、(c) 復号器別固定費差を含む一般化遅延交差条件・観測非識別性・交差シード感度（`BPT-7a`；`29,184` 件比較・条件付 `M* = 2.93`・`K=16` LOO `2/3`）および次元重み付き因果注意の離散最適性（`BPT-7b`；`K_c(T) ~ (AT/2B)^1/3`・`596` 対・違反 `0`）、(d) 任意長射影 `Concat` 単射性対 `MeanPool` 置換不変性（`BPT-8`；`492` 符号器・違反 `0`・合成固有アナグラム eRank **`3.79×`** [`K=16`]、保存済 GPU 重みは未認証）を確立した。

  
## 1. 序論

  サブワードトークナイザ（BPE [1]・SentencePiece [2]）は静的語彙と言語間圧縮格差に縛られ、純バイト列モデル（ByT5 [3]・CANINE [4]）は `O(T²)` 注意計算と 1 バイト毎の逐次生成コストが重い。画像グリッド型パッチ化 [5] は高い固定パッチ処理速度を持つがフォント描画に依存する。一方、生バイト列上のパッチ化では速度と予測精度（BPB）の妥協に陥りがちであった。

  本稿では、**単一の統一アーキテクチャ**で全評価言語・全シードにおける **BPB 改善** と **`K=16` での大幅な生成高速化** を同時達成する BPT を提案する。主な貢献は以下の 5 点である。

  
- **可逆パッチ化＋境界横断因果結合（第 2 節）：**固定幅バイト分割と単一 GEMM 射影連結エンコーダ（`BPT-8` で単射性を特徴付け）を長さ `2K−1` の境界横断局所因果 Transformer と統合し、境界断絶と `EOS` 語彙税を排除した。
- **固定形状局所復号と厳密洗練特徴付け（第 2 節・Table 1）：**局所窓が文脈長非依存の固定形状 `[1, 2K−1]` であることを活かし、並列自己投機（`BPT-3`）の厳密同値性に加え、未確定領域を含む固定長バッファに対する非同期リプレイの**必要十分洗練条件** `PrefixInvariant(G) ⇔ ∃f, GraphRefines(G, f) ⇔ ∃f, RolloutExact(G, f)` を Lean 証明した（`BPT-5`）。
- **全 9/9 セル BPB 改善と K=16 生成高速化（第 4.1 節・Table 2・Figures 1–2）：**3 シード・3 言語（EN/JA/Py）・等学習バイト・少パラメータ条件で `BPT (K=16)` が全 9/9 セルで `Byte-LM` を上回り（`ΔBPB = -0.1348`）、生成速度 `10.56×–13.12×`（対 Graph `Byte-LM` `2.84×–3.66×`）・記録総時間 `2.99×` 短縮・ピーク VRAM `1.87×` 削減を達成した（一方 `BPT K=4` は最高 BPB `ΔBPB = -0.2349` を対 Graph 比 `0.82×` で実現）。
- **構成アブレーションと文脈スケーリング（第 4.2 節・Table 3・Figures 3–4）：**境界横断結合除去（`+0.0954`）と射影連結→`MeanPool` 置換（`+0.0588`）の BPB 変化を定量化し、`T = 256..1024 B` でのプリフィル・VRAM 優位を示した。
- **形式システム理論・多言語監査の完備（v0.2・第 4.3 節・Table 4・Figure 5）：**Lean 4.36.0（`BPT-1..BPT-8`、全 35 公開定理）と 5 つの CPU 監査スイートにより、固定形状グラフ洗練（`524,288` 全件・`524,288` 逆方向対）、UTF-8 厳密因果接頭可視性 `K ≥ m−1`・RFC 3629 系 `K ≥ 3`（`700` 位置・全 `1,112,064` スカラ）、任意長射影単射性（`492` 符号器）、遅延交差・非識別性・交差シード感度（`29,184` 件比較・条件付 `M* = 2.93`・`K=16` LOO `2/3`）、および次元重み付き因果注意の離散最適性（`596` 対・違反 `0`）を確立した。

  
## 2. アーキテクチャと形式保証

  **1. 可逆バイト分割と射影 Concat エンコーダの単射性特徴付け：**本稿における「全単射性（bijectivity）」とは、可逆な固定幅パッチ分割および単射エンコーダにおける離散パッチ集合と表現空間内の像との一対一対応を指す。生 UTF-8 バイト列を固定幅 `K` パッチ `P_t` に分割し（Lean `BPT-1`：厳密無損失復元）、順序連結 `C_E(P_t) ∈ ℝ^K·d_e` を単一行列積 `F_K,t(P_t) = W_inC_E(P_t) + p^glob_t ∈ ℝ^d_G`（実寸法 `K·d_e = 256 ≤ d_G = 320`）へ写す。Lean `BPT-8` は任意長に対して、(i) 可換・結合的集約（厳密算術上の和／`MeanPool`）の全置換不変性（`pool_perm`）、(ii) 単射埋め込み下の任意長順序連結単射性（`concat_inj`）、および (iii) 任意 `K ≥ 1` に対する複合エンコーダ単射性の必要十分条件 `Inj_K(P ∘ C_E) ⇔ Inj(E) ∧ Sep_K(E, P)`（`projected_iff`）を機械証明した。線形射影 `P(z)=Wz+b` では `ker(W) ∩ (Z_K(E) − Z_K(E)) = {0}` と同値であり（全列ランクは十分条件だが有限集合上では必要条件ではない）、全列ランク時には最小バイト間隔 `δ_E` を用いて `‖F(x) − F(y)‖_2 ≥ σ_min(W)δ_E√d_H(x,y)` が成立する。

  **2. KV キャッシュ付大域 Transformer：**`L_G = 5` 層（`d_G = 320, H_G = 5, d_ff = 1280`）を `K` バイトごとに 1 回実行し、大域ステップを `1/K`・正方系列長二次項を厳密に `1/K²` へ圧縮する（Lean `BPT-4`；因果三角ペア `q(n)=n(n+1)/2` では厳密比 `q(T)/q(S)=K(T+1)/(S+1)`）。出力 `h_t` を `K` 本の局所条件ベクトル `c_t,0..K−1 ∈ ℝ^d_L` へ展開する。

  **3. 境界横断局所因果 Transformer と UTF-8 厳密接頭可視性：**`L_L = 2` 層（`d_L = 128` [`K=16`] / `192` [`K=4`]）を固定長 `2K−1` バッファ `[b_t,0, …, b_t,K−1, b_t+1,0, …, b_t+1,K−2]` 上で実行し、位置 `K−1+r` で `b_t+1,r` を予測する。絶対位置 `t = pK + r`（`p ≥ 1, 0 ≤ r < K`）の予測時、直前パッチが存在する条件下で直接参照可能な絶対位置集合は半開区間 `W_K(t) = [(p−1)K, t)`（可視入力長 `K + r ≤ 2K − 1`）であり、予測対象 `t` と未来バイトは厳密に除外される（Lean `BPT-2, BPT-6`：`local_window_exact`・`local_window_size`・`local_buffer_visible_iff`）。任意 `m` バイト符号（開始 `s`・継続位置 `j < m`）に対し、Lean `BPT-6` は個別剰余同値 `[s, s+j) ⊆ W_K(s+j) ⇔ (s mod K) + j < 2K`（`utf8_prefix_visible_iff`）、全継続バイト同値（`utf8_all_visible_iff`・`utf8_final_iff_all`）、`K < m−1` での構成的反例 `s = 2K−1, j = K+1`（`utf8_sharp_counterexample`）、一様必要十分 `K ≥ m−1`（`utf8_uniform_iff`）、および RFC 3629 [12] 全 1〜4 バイト符号に対する一様必要十分 **`K ≥ 3`**（`utf8_rfc3629_uniform_iff`；失敗剰余数 `N_fail(K,m) = min(K, max(0, m−1−K))`）を証明した。

  **4. 固定形状局所復号・厳密洗練条件・遅延非識別性：**局所バッファが常に `[1, 2K−1]` 固定形状であるため単一 `CUDAGraph` へ取り込める。復号位置 `j` において捕捉グラフは確定済み接頭（`< j`）と未確定接尾（`≥ j`）の双方を含む固定長バッファ `x_<K−1` を受け取るため、厳密 Greedy 同値には各点洗練条件 `G(x_<K−1)_j = f(x_<j)` が必要である。独立 Lean 4.36.0 により、並列自己投機検証（`BPT-3`）と非同期ロールアウトの**必要十分洗練条件**（`BPT-5`：`graph_refines_iff_rollout_exact`・`prefix_invariant_iff_exists_oracle`）を証明した。さらに復号器別固定費 `F_A, F_S`・基本リプレイ費 `a`・追加検証費 `b` の下で `N` パッチ・総パス `P ≤ NK` に対し、Lean `BPT-7a`（`offset_crossover_iff`）は非同期優位（および同率）の厳密条件 `NF_A + (NK−P)a < (=) NF_S + Pb` を証明し、`latency_shift` は異なる分解 `(F_A+Kd, F_S, a, b)` と `(F_A, F_S, a+d, b−d)` が全パス数 `M` で観測同値となること（端から端までの計測のみでは同期成分を一意識別できないこと）を示した。

  
**Table 1.** 独立 Lean 4.36.0 形式不変量（BPT v0.2、8 定理群・全 35 公開定理）。

| ID | Lean 4.36.0 定理識別子 | 機械検証範囲（817 行, 8 定理群・35 公開定理, 0 sorry, Mathlib 非依存） |
| --- | --- | --- |
| BPT-1 | `bijective_patch_flatten_unflatten`, `chunkExact_all_len` | 任意長 m·K バイト列に対する固定幅 K パッチ分割・平坦化の厳密可逆性（無損失復元） |
| BPT-2 | `cross_boundary_causal_coverage` | 長さ 2K−1 境界横断バッファの出力添字・厳密因果性・直前パッチ全バイト被覆 |
| BPT-3 | `specVerifyStep_eq_seqDecode`, `specVerifyStep_rem_lt`, `self_spec_greedy_exact_equivalence` | 決定論的逐次オラクルに対する並列自己投機 Greedy 復号の厳密出力一致 |
| BPT-4 | `global_attention_quadratic_compression` | 大域ステップ K 分の 1 削減および正方系列長二次項の厳密 K² 圧縮 (S·K)² = S²·K² |
| **BPT-5 (v0.2)** | `async_static_graph_exact_equivalence`, `graph_refines_prefix_invariant`, `graph_refines_iff_rollout_exact`, `prefix_invariant_iff_exists_oracle` | 未確定バッファを含む固定長グラフの必要十分特徴付け：PrefixInvariant(G) ⇔ ∃f, GraphRefines(G,f) ⇔ ∃f, 全途中状態 RolloutExact(G,f) |
| **BPT-6a–6d (v0.2)** | `utf8_split_window_full_recovery`, `local_window_exact`, `local_window_size`, `local_buffer_visible_iff`, `utf8_prefix_visible_iff`, `utf8_all_visible_iff`, `utf8_final_iff_all`, `utf8_all_prefix_recovery`, `utf8_sharp_counterexample`, `utf8_uniform_iff`, `utf8_rfc3629_recovery`, `utf8_rfc3629_uniform_iff` | 厳密半開因果区間 [(p−1)K, t)・物理バッファ添字同値・個別剰余／全継続バイト可視性 (s mod K)+j < 2K・構成的反例・一様必要十分 K ≥ m−1・RFC 3629 一様系 K ≥ 3 |
| **BPT-7a (v0.2)** | `async_vs_spec_crossover_iff`, `offset_crossover_iff`, `latency_shift` | 復号器別固定費差・平均パス数の有理数表現・厳密同率を含む一般化遅延交差条件と、異なる加法遅延分解の観測非識別可能性 |
| **BPT-7b (v0.2)** | `bpt_global_le_local_cube_law`, `score_eq`, `compare_widths`, `optimal_width_iff` | 次元重み付き因果注意スコアの整数等価性・2 幅比較 A(s+t+1) ≤ 4Bkl・完全パッチ制約下の大域離散最適性必要十分条件 |
| **BPT-8 (v0.2)** | `meanpool_swap_collision`, `concat_pair_injective`, `pool_perm`, `concat_inj`, `projected_iff` | 任意長対称集約の置換不変性（pool_perm）・任意長順序連結単射性（concat_inj）・射影エンコーダ単射性の必要十分条件 Inj_K(P∘C_E) ⇔ Inj(E) ∧ Sep_K(E,P) |

  
## 3. 実験設定（Methods）

  学習コーパス（EN / 日本語 3 バイト UTF-8 / Python）と評価コーパス（各 24 KB）をファイル単位で完全分離し、単一 Tesla T4 (14.56 GB VRAM, FP16, PyTorch 2.14.1+cu130) 上で 3 シード（`42, 123, 2026`）・同一学習バイト予算（`1,200` step × `32×256 B` = `9,830,400 B`）で学習した。基準 `Byte-LM`（`6` 層 `d = 320`、`7.747M`）には Eager KV キャッシュと固定バッファ `CUDAGraph` KV キャッシュの双方を実装し、`BPT (K=4, 7.508M)`・`BPT (K=16, 7.564M)` は `params ≤ Byte-LM` をアサーションした。評価は等長 `256` B 予測ブロックを用いるが、アーキテクチャ固有の接頭長差（`Byte-LM` は `[1,257)`、`BPT` は `[K,K+256)`）により、モデル間の厳密な対象バイト位置一致は保存済プロトコルでは固定されていない。また保存済 `train_sec` は初期化・学習・評価・グラフ捕捉・計時生成を含むベンチマーク総経過時間であり、`peak_vram_mb` は `1024²` 除算による `MiB` 単位の計測最大割当メモリである。保存済 GPU ログでは自己投機復号に対し全 3 シードで 8 パッチ接頭の逐次一致検査（`mismatch = 0`）を実施した一方、非同期リプレイは Seed 42 アブレーションで独立計時され直接 GPU 比較ログは未記録であるため、Lean `BPT-5` と CPU 全列挙監査により条件付き検証した。自由生成は同一 64 B プロンプトから厳密 `512` B を `5` 回同期計時した。v0.2 では 5 つの決定論的 CPU 監査スイート（`bench_bpt_v02_theory.py`, `results_bpt_v02_theory.json`）を実行した。

  
## 4. 実験結果

  
### 4.1 全 9/9 セル BPB 改善と K=16 生成スループット

  Table 2・Figures 1–2 に 3 シード結果と復号検証範囲を示す。**① 全 9/9 セルで BPB 改善**：保存済プロトコル下・少パラメータ・等学習バイト条件で、`BPT (K=16)` は全シード・全言語で `Byte-LM` を下回る BPB（3 シード平均 **`3.6887 ± 0.0172`** 対 `3.8235`、**`ΔBPB = -0.1348`**；EN `-0.151`・JA `-0.173`・Py `-0.081`）、`BPT (K=4)` は最良 BPB **`ΔBPB = -0.2349`** を記録した。**② 生成速度・記録総時間・ピーク VRAM**：`BPT (K=16)` は Eager KV-Cache `Byte-LM` 比 **`10.56×`**（自己投機 3 シード平均）〜 **`13.12×`**（同期ゼロ非同期 `CUDAGraph`、Seed 42 アブレーション計測 `4060 B/s`；パッチ当たり固定 `K` 回リプレイを実行、3 シード平均 Eager 比 `13.62×`）、`CUDAGraph` 化 `Byte-LM` 比でも **`2.84×–3.66×`** を達成した（一方 `BPT K=4` は品質優先で対 Graph 比 `0.82×`）。さらに 3 シード系列の記録ベンチマーク総時間は **`2.99×`** 短縮、ピーク割当 VRAM は **`1.87×`** 削減された。

  
**Table 2.** 3 シード多言語 BPB・厳密 512 B 生成速度・記録ベンチマーク総時間・ピーク割当 VRAM（MiB）・復号検証範囲（Tesla T4 (14.56 GB VRAM, FP16, PyTorch 2.14.1+cu130)）。*非同期 CUDAGraph は Seed 42 アブレーション計測（同一シード・同一報告評価 BPB だが重み一致および独立総時間は未記録；速度比は Seed 42 Eager 309.5 B/s・Seed 42 CUDAGraph 1108.3 B/s 基準；非同期対逐次の直接 GPU 比較は未記録）。

| モデル (9.83M 学習バイト, 3 シード) | パラメータ | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | 平均 BPB ↓ | ΔBPB | 生成速度 (対 Eager / Graph) | 計測総時間 | VRAM | 復号検証範囲 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (Eager KV-Cache) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 1.00× (298 B/s) | 84.1 s | 725.8 MiB | 基準 |
| Byte-LM (CUDAGraph Static-KV) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 3.72× / 1.00× (1108 B/s) | 84.1 s | 725.8 MiB | Static-KV 基準 |
| **BPT K=4 (Graph 自己投機)** | **7.508M** | **3.855** | **3.916** | **2.995** | **3.5886** ± 0.0174 | **-0.2349** | 3.03× / 0.82× (904 B/s) | 41.4 s | 536.7 MiB | GPU 接頭検証 (mism=0) |
| **BPT K=16 (Graph 自己投機)** | **7.564M** | 3.983 | 4.029 | 3.053 | **3.6887** ± 0.0172 | **-0.1348** | **10.56× / 2.84×** (3147 B/s) | **28.2 s** | **389.0 MiB** | GPU 接頭検証 (mism=0) |
| **BPT K=16 (非同期 CUDAGraph)*** | **7.564M** | 3.995 | 4.019 | 3.030 | **3.6814** (s42) | **-0.1481** | **13.12× / 3.66×** (4060 B/s) | N/A | **396.5 MiB** | Lean BPT-5b＋CPU 監査（GPU 比較未記録） |

  
**Figure 1.** 3 シード平均 BPB（±1 SD）：`BPT (K=4)`・`BPT (K=16)` ともに全 9/9 シード×言語セルで `Byte-LM` を上回る。

  
**Figure 2.** 厳密 512 B 自由生成スループットと復号検証範囲。自己投機復号は全 3 シードで GPU 逐次比較済（`mismatch = 0`）；非同期リプレイは Lean `BPT-5` と CPU 全列挙監査により条件付き同値性を検証。

  
### 4.2 構成アブレーションと文脈長スケーリング

  Table 3・Figure 3 より、境界横断結合を外す（ダミー `BOS`）と BPB が **`+0.0954`** 悪化（Python で `+0.2315`）、射影 `Concat` を `MeanPool` へ置換すると **`+0.0588`** 悪化した。後者は対称集約による置換情報喪失と整合するが、保存済アブレーションでは埋め込み次元（`d_e=16 → 320`）と射影構成も同時に変わるため、単射性単独の寄与のみを分離するものではない。Figure 4 では `T = 256 → 1024 B` でプリフィル速度比が `1.12× → 2.55×`、VRAM 比が `1.14× → 1.32×` へ拡大することを確認した。

  
**Table 3.** BPT K=16 の構成アブレーション（Seed 42 独立アブレーション計測・9.83M 学習バイト；自己投機 2481.8 B/s は 3 シード系列 2471.2 B/s と 0.43% 差）。

| BPT K=16 構成 (Seed 42, 9.83M B) | EN BPB | JA BPB | Py BPB | 平均 BPB ↓ | ΔBPB 対 Byte-LM | 512 B 速度 (対 Graph Byte-LM) |
| --- | --- | --- | --- | --- | --- | --- |
| **Full BPT K=16 (非同期 CUDAGraph)** | 3.9953 | 4.0190 | 3.0298 | **3.6814** | **-0.1481** | **4060.3 B/s (3.66×)** |
| Full BPT K=16 (自己投機 Graph) | 3.9953 | 4.0190 | 3.0298 | 3.6814 | -0.1481 | 2481.8 B/s (2.24×) |
| Projected Concat → MeanPool | 4.0391 | 4.0527 | 3.1287 | 3.7402 | -0.0893 (+0.0588 vs Full) | 4123.4 B/s |
| − 境界横断結合 (ダミー BOS 置換) | 4.0127 | 4.0565 | 3.2613 | 3.7768 | -0.0527 (+0.0954 vs Full) | 1928.9 B/s |

  
**Figure 3.** BPT K=16 の構成アブレーション：射影連結→MeanPool 置換（`+0.0588`）および境界横断結合除去（`+0.0954`）による BPB 悪化。

  
**Figure 4.** 文脈長スケーリング（`T = 256, 512, 1024 B`, `BS = 8`）：プリフィル遅延（左）とピーク割当 VRAM（MiB、右）。

  
### 4.3 形式理論と決定論的 CPU 監査（v0.2）

  Table 4・Figure 5 に Lean `BPT-5..BPT-8` に対応する 5 つの決定論的 CPU 監査スイートを要約する。

  **(1) UTF-8 厳密因果接頭可視性（`BPT-6`）：**Exp 1A–1B は `K ∈ {1, 2, 3, 4, 8, 12, 16, 24}`・RFC 3629 全長 `m ∈ {1,2,3,4}` の全開始剰余と全バイト位置（`280` 剰余・`700` 位置・継続 `420` 位置）を独立物理バッファオラクルで全列挙し、剰余条件 `(s mod K)+j < 2K` および半開因果区間との違反 **`0/0`**、閾値未満全 `3/3` 反例証人（`(1,3),(1,4),(2,4)`；`K=2, m=4` では 2 剰余中 1 剰余が `j=3` で先頭バイト脱落し一様可視率 `50.0%`）、および `K ≥ 3` での全一様 `100.0%` を再確認した。Exp 1C は全 `1,112,064` Unicode スカラ値（違反 `0`）と不正列 `10/10` 棄却を検証し、Exp 1D–1E は `K=2` の `mixed_4b_utf8`（3B `100%`・4B `75%`・混在 `95.45%`）や `pure_4b` 全アラインメント掃引（`50%`）を含む 8 コーパス（2 バイト Latin/Greek/Cyrillic 追加）と `11/11` 故障注入を完遂した。

  **(2) 射影パッチエンコーダ単射性と置換分離（`BPT-8`）：***(2a) 有限全列挙：*`K ∈ {1, 2, 3, 4}` の全 `492` 整数符号器・`136` アナグラム置換対で `concat_inj`・`projected_iff`・`pool_perm` すべて違反 `0`。*(2b) 実寸法 `320×256` 合成射影・故障監査：*全 `14` 構成でハミング距離下界違反 `0`、全 6 種一般置換（0..255 全バイト）で衝突 `0.0%` 対 `100.0%`、`5/5` 故障証人（rank-1 単射反例含む）を再現。*(2c) 固有アナグラム多様性：*重複ゼロ `512` 固有アナグラム上のスペクトルエネルギー有効ランク（`p_i = σ_i²/∑σ_j²`）は `320×256` 直交射影下で **`3.07×`**（`K=4`）・**`3.58×`**（`K=8`）・**`3.79×`**（`K=16`：`192.3` 対 `50.7`）。

  **(3) 遅延交差・非識別性・交差シード感度監査（`BPT-7a`）：**アフィン遅延モデル `T_S(M) = F_S + sM`（`ms/patch`）と保存済非同期中央値 `A = 3.941 ms` のもとで、同一 3 シード系列（Seed 42・2026、残差自由度 0）での校正は条件付 **`M* = 2.93`**・未知 Seed 123 誤差 **`5.16%`**（旧混在校正 `M* = 2.94`・`4.74%`、Seed 42 差 `0.43%`）を与える。しかし `K=16` 全 3 シード LOO 誤差は `5.27%`・`5.16%`・**`62.25%`**（Seed 2026 除外時は負の傾き `-286.86 µs/pass`、合格 `2/3`）、`K=4` LOO 合格は `0/3`（誤差 `23.50%`・`72.58%`・`27.53%`）であった。全 `25` 試行対の条件付交差感度範囲は **`1.17–3.28`**（信頼区間ではない）。Exp 3A–3E は `29,184` 件比較（同率 `986`・違反 `0`）・`768` シフト対（違反 `0`）・`9/9` 故障検出を検証した。

  **(4) 次元重み付き因果注意と完全パッチ大域離散最適性（`BPT-7b`）：**基準構成（`K=16`）の実次元重み `A = L_Gd_G = 1600`・`B = L_Ld_L = 256` による理想因果注意相互作用コスト `C(T, K) = A·q(S) + B·S·q(2K−1)` の連続緩和は厳密凸であり `4BK_c³ = 2AT + AK_c` より漸近 3 乗根則 **`K_c(T) ~ (AT/2B)^1/3`** に従う。Lean `BPT-7b` は完全パッチ幅 `sk = tℓ = T`（`k < ℓ`）に対し **`C(T, k) ≤ C(T, ℓ) ⇔ A(s+t+1) ≤ 4Bkℓ`** を証明し、Exp 4A–4D は全 `100` 約数・`596` 対で違反 `0/0`・同率検証 `2` 件・故障 `7/7` を確認した。固定次元下の最適幅は `T=256 → K*=8`（`34.6×`）・**`T=1024 → K*=16`**（**`88.0×`**；基準 `K=16` が `T=512, 1024, 2048` で大域最適）・`T=4096 → K*=32`（`203.2×`）・`T=32768 → K*=64`（**`808.2×`**）であり、ブロック内線形演算を加えた総 FLOPs 感度分析では全 `T` で `K=64` へシフトする。

  **(5) 固定形状グラフ洗練の完全性検証と故障注入監査（`BPT-5`）：**Exp 5 は `K=4` の全 `32,768` 因果オラクル × `16` 初期バッファ（全 `524,288`／部分 `7,864,320` 件）で不一致 **`0`**、`K=3` 全 `524,288` グラフ・オラクル対で同値違反 `0/0`、実モデル幅故障注入 **`10/10`** 検出を確認した。

  
**Table 4.** v0.2 決定論的 CPU 検証スイート要約（`results_bpt_v02_theory.json`、Lean 4.36.0 定理 BPT-5..BPT-8 全 35 定理対応）。

| v0.2 理論・CPU 監査スイート | 主要検証計測値 | 閾値・感度結果 | 機構的含意 |
| --- | --- | --- | --- |
| UTF-8 剰余・鋭さ監査（Exp 1A–1B：BPT-6） | 280 剰余・700 位置（継続 420、違反 0/0） | 反例証人 3/3（K<m−1）；K≥3 で全一様 100% | Lean 証明済の (s mod K)+j < 2K および鋭い閾値 K ≥ m−1 を独立バッファオラクルで再確認 |
| RFC 3629 全符号・層別コーパス（Exp 1C–1E） | 全 1,112,064 スカラ（違反 0）、不正列 10/10 棄却 | K=2：混在 95.45%（3B 100%・4B 75%）・pure_4b 掃引 50% \| 故障 11/11 | コーパス依存回収率と一様閾値 K ≥ 3（1〜4B 全符号長）を明確に分離 |
| 射影 Concat 単射性（Exp 2A–2D：BPT-8） | 2A: 492 符号器・136 置換対（違反 0/0）\| 2B: 14 種 320×256（下界違反 0） | 2C: 5/5 故障（rank-1 含む）\| 2D 固有 eRank: 3.07× / 3.58× / 3.79× | K=16 固有アナグラム eRank 192.3 対 50.7（合成射影；学習済 GPU 重みは未認証） |
| 遅延交差・非識別性・交差シード感度（Exp 3A–3E：BPT-7a） | 3A: 29,184 件（同率 986・違反 0）\| 3B: 768 対 \| 3E: 9/9 故障 | 条件付 M*=2.93（試行感度 1.17–3.28）\| LOO K=16: 2/3, K=4: 0/3 | 厳密条件付基準・τ_step/τ_sync 非識別・交差シード予測安定性は未確立（s2026 LOO 62.25%） |
| 因果注意・離散最適パッチ幅（Exp 4A–4D：BPT-7b） | 100 約数・596 対（違反 0/0）\| 故障 7/7 | T=256→K*=8（34.6×）\| T=1K→K*=16（88.0×）\| T=4K→K*=32 \| T=32K→K*=64（808.2×） | 固定次元 A=1600, B=256：K_c ~ (AT/2B)^(1/3)；基準 K=16 は T=1K で大域最適（100%） |
| 固定形状グラフ洗練完全性（Exp 5A–5C：BPT-5） | 5A K=4: 全 524,288 / 部分 7,864,320（不一致 0） | 5B K=3: 524,288 対（同値違反 0/0）\| 5C: 10/10 故障検出 | GraphRefines ⇔ RolloutExact を全列挙検証し、自己投機検証をすり抜ける future_read 反例を捕捉 |

  
**Figure 5（v0.2）.** 01：`K=16` パッチ遅延（`ms/patch`）対平均パス数 `M`（5 試行ひげ・同一 3 シード線形校正、条件付 `M* = 2.93`・25 対感度 `1.17–3.28`、`K=16, 4` LOO 誤差）。02：次元重み付き因果注意連続最適解 `K_c(T) ~ (AT/2B)^1/3`・完全パッチ最適幅・パディング最適幅（`596` 対・違反 `0`）。03：固定形状バッファ因果図と Exp 5（`BPT-5`）。04：射影 `Concat` 対 `MeanPool` 分離図と Exp 2（`BPT-8`）。05：一様 UTF-8 剰余可視率ヒートマップ・`K=2, m=4` 反例証人・Exp 1A–1E RFC 3629 監査（`BPT-6`）。

  
## 5. 限界

  本 GPU 検証は `~7.5M` パラメータ・`9.83M` 学習バイト規模（単一 Tesla T4）であり、`100M–1B+` 規模スケーリングおよび学習済サブワード BPE との等 FLOPs 対決は今後の課題である。評価は等長 `256` B 予測ブロックだがアーキテクチャ依存の接頭長差があり、保存済 `train_sec` は学習単体ではなくベンチマーク総経過時間を計測する。また `BPT-7b` は固定次元下の理想因果注意相互作用コスト最小化であり、端から端までの速度は線形射影・FFN・メモリ帯域・実装・再実行回数・同期にも依存する。`BPT-7a` 校正は単一の非同期中央値と端から端までの計測に基づくため分解は非識別（`latency_shift`）であり Seed 2026 への強い感度を示す。`BPT-6` が保証するのは有効な単一 Unicode スカラ値の直接局所接頭可視性であり、学習済 Attention の利用・GPU `forward_local` マスク実装・書記素クラスタ・生成 UTF-8 妥当性・大域経路での情報消失有無までは保証しない。Lean `BPT-1..BPT-8` は厳密離散不変量であり統計的汎化上界や FP16 ビット一致ではなく、保存済 `v0.1` ログには非同期リプレイの直接 GPU 出力比較および学習済重みの単射性認証は未記録である。

  
## 6. 関連研究

  BPE [1]・SentencePiece [2] は静的語彙に依存し、ByT5 [3]・CANINE [4] は系列長コストが重い。画像パッチ言語モデリング [5] はフォント描画で固定グリッド化し、MEGABYTE [6]・SpaceByte [7]・BLT [8] は階層バイトパッチングを探求した。投機的復号 [9, 10] は並列検証で生成を高速化し、Lean 4 [11] は独立形式検証を可能にし、RFC 3629 [12] は UTF-8 符号長を規定する。BPT は可逆パッチ分割と射影連結（`BPT-8`）、長さ `2K−1` 境界横断因果結合と UTF-8 接頭可視性（`BPT-2, BPT-6`）、Lean 証明済の自己投機および固定形状グラフ洗練（`BPT-3, BPT-5`）、さらに条件付遅延交差・非識別性解析と離散因果注意最適性理論（`BPT-7a, BPT-7b`）を単一モデルへ統合した。

  
## 7. 結論

  Bijective Patch Transformer（v0.2）は、保存済 3 シード多言語プロトコルおよび 8 つの独立 Lean 4.36.0 定理群（全 35 公開定理・`0 sorry`）の双方から、構造的保証を持つ単一のトークナイザレス・バイト列アーキテクチャが全 9/9 シード×言語セルの BPB 改善（`BPT K=16: ΔBPB = -0.1348`・`BPT K=4: ΔBPB = -0.2349`）と `K=16` での `10.56×–13.12×`（対 Graph `Byte-LM` `2.84×–3.66×`）の高速生成を、より少ないパラメータ（`7.56M < 7.75M`）と `1.87×` のピーク VRAM 削減で同時達成し得ることを示した。

  
## 参考文献

  
1. R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
2. T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
3. L. Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*, TACL 2022.
4. J. H. Clark et al., *CANINE: Pre-training an Efficient Tokenization-Free Encoder*, TACL 2022.
5. P. Rust et al., *Language Modelling with Pixels*, ICLR 2023.
6. L. Yu et al., *MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers*, NeurIPS 2023.
7. K. Slagle, *SpaceByte: Towards Deleting Tokenization from Large Language Modeling*, NeurIPS 2024.
8. A. Pagnoni et al., *Byte Latent Transformer (BLT): Patches Scale Better Than Tokens*, arXiv:2412.09871, 2024.
9. Y. Leviathan, M. Kalman, and Y. Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
10. T. Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, ICML 2024.
11. L. de Moura and S. Ullrich, *The Lean 4 Theorem Prover and Programming Language*, CADE 2021.
12. F. Yergeau, *UTF-8, a transformation format of ISO 10646*, IETF RFC 3629, 2003.
