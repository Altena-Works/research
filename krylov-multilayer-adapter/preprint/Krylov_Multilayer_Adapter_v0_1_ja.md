---
title: "単層直交を超えて：多層アダプタ合成における Krylov ランク–深度上限と凍結正規化ヘシアン障壁"
version: "v0.1"
language: "ja"
topic: "krylov-multilayer-adapter"
date: "2026-12"
lean_file: "krylov-multilayer-adapter/lean/Krylov_Multilayer_Adapter_Proofs.lean"
lean_theorems: 29
keywords: ["lora-composition", "krylov-ceiling", "per-layer-orthogonality", "transported-subspace", "post-ceiling-rank", "n-way-interference", "schur-invariance", "rmsnorm-hessian", "swiglu-hessian", "lean4"]
---

# 単層直交を超えて：多層アダプタ合成における Krylov ランク–深度上限と凍結正規化ヘシアン障壁 (v0.1)

## 概要
LoRA [1] ベースの O-LoRA [2]、AlphaEdit [3]、LoRA-Null [4]、LoRI [5]、OSRM [6]、OPLoRA [7]、NSC [8]、BOD [9] などの直交 LoRA・ヌル空間統合手法は、*各層内部での部分空間直交化*により複数アダプタの同時合成干渉を抑えようとしてきた。多層線形再帰モデルにおける文脈削除の多層障壁解析 [13] と対称な構造として、本稿は深層ネットワークにおいて単層直交化が原理的に破綻する **2 段階の構造的障壁**を解明し、**独立 Lean 4.36.0 全 29 定理（`0 sorry`, Mathlib 非依存）**と 7 実験群（Exp 2b・3b・4b・6b を含む）の決定論的 FP64 CPU 検証で実証した：

1. **線形層間カスケード・純粋 N 者交差干渉・実効ランク Krylov 上限・伝播部分空間隔離・上限超過ランク則**: `L` 層展開は厳密に `(N+1)^L - N*2^L + N - 1` 個の交差アダプタ単項式（`N=2` で `3^L - 2^(L+1) + 1`、`L=32` で `1.85e15` 項）を生成し、単層直交下でもランダム直交輸送で `Theta(L eps^2)`（傾き `1.08`, `R^2=0.9994`）、コヒーレント対合輸送で `Theta(L^2 eps^2)`（傾き `2.29`, `R^2=0.9979`）、均一 `1.06x` 増幅輸送では入力正規化誤差 `‖Delta F(x)‖/‖x‖` が `1.06^L` で指数発散する（出力正規化 `I_AB` では相殺）。さらに `N >= 3` では恒等バックボーン上の深さ `L = 3*2^(N-1) - 2` の再帰ランク 1 せん断交換子（`KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`; Exp 6b, `N=3..6`）により、層内直交 4 条件と全 `2^N - N - 2` 個の混合真部分集合（`2 <= |S| < N`）メビウス相互作用が厳密零（`0.00`, 全 `2^N - 1` 真部分集合上で Star 対照と完全一致）のまま全 `N` 者のみ `(prod a_i) E_{N,0}`（厳密次数 `3.000-6.000`）が出現する。厳密ランク `r` 持ち上げの必要十分条件は `rho_* + r <= d`（`capacity_by_rank`）であり、固定相手でのランク飽和時に `L <= floor(d/r)`（`saturated_capacity`, `d=64, r=4, L=16`: `2.14e-15` -> `L=17`: `8.40e-05`）の崖が生じる。深度無制限の厳密隔離は共有 `W` 向け **Schur 不変ブロック分離**（`L=32`: `3.11e-15`）に加え、異種直交バックボーン向け **伝播部分空間隔離**（`d >= 3r`, `rho_* = r` 凍結、層内直交 4 条件保持、`L=32` `I_AB=4.88e-15` 対 1 層シフト対照 `1.21e-02`）により達成される。上限超過時（`L > floor(d/r)`）には `rank Q_L, rank M_L(t) <= min(d, 2r(L - floor(d/r))_+)`（`L=17..24` で `8..64` 厳密飽和）が成立し、完全 2 次 `C_1` は `77x-456x` 削減かつ 3 次残差（`2.999-3.000`）を与える一方、Rank-`2r` は `L=20..32` で 2 次残差（尾部 `39.6%-55.3%`）を残し、`L=17` では全次数 `M_L(0.05)` を尾部 `3.94e-11` まで完全補償する。
2. **凍結バックボーン非線形ヘシアン障壁・2 次／3 次二分則・完全 SwiGLU 構造分類**: 下流アダプタ *0 個* の 12 層 `RMSNorm` [10] + `SwiGLU` [11] において、FFN を 100% ブロック独立エキスパート化しても共有 `RMSNorm` 分母の非因数分解欠陥 `S_A*S_B - S_AB*S_0 = Delta_A*Delta_B != 0` の下で `eps=0.16` にて **`16.4%`**（密構成: **`31.1%`**）の干渉が生じる。共有 RMSNorm の**2 次・3 次二分則**（`rms_mixed_zero_iff`, `rms_null_forces_cubic`: 両側接空間局所 `3.000` -> `L=2..12` 2 次復活 `2.000-1.999`）に加え、**完全 SwiGLU 構造分類**（`KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`: 個別台排反の破綻、任意奇数次 `t^3, t^5, ...` 相殺、12 層交差結合除外誤差 `99.50%`）を証明した。評価した 5 凍結構成のうち **ブロック独立 FFN＋独立 Block-RMSNorm** が機械零（**`1.70e-17`**）を達成し、既存凍結密 Transformer では **Late-Layer Top-k 注入**が **`158x`**（Top-4）〜**`634x`**（Top-1、出力層で厳密 `0`）削減する [12]。

## 1. 先行研究比較（Table 1）
| 手法・先行研究 | 直交化スコープ | 層間カスケード | ランク–深度上限 | 凍結 Norm+SwiGLU ヘシアン |
| :--- | :--- | :--- | :--- | :--- |
| O-LoRA [2] / OPLoRA [7] (2023-2025) | 各層タスク／基底 SVD | 未モデル化 | 未解析 | 未解析 |
| AlphaEdit [3] / LoRA-Null [4] (2024-2025) | 単層キー・ヌル空間 | 未モデル化 | 未解析 | 未解析 |
| LoRI [5] / OSRM [6] / NSC [8] (2025-2026) | 各層疎／部分空間マージ | 単層ゼロのみ | 未解析 | 未解析 |
| BOD [9] (2026年9月) | 因子制約 CL 診断 | 局所ドリフト診断 | 未解析 | 未解析 |
| **Krylov 持ち上げ＋伝播部分空間／ブロック正規化（提案）** | **伝播核＋伝播部分空間＋Schur** | **厳密 3^L-2^(L+1)+1 則** | **厳密 rho_*+r<=d（一般 L<=floor(d/r)）** | **16.4% -> 1.70e-17 実証** |

## 2. 主要実測値（Table 2・Table 3）と Lean 4.36.0 定理群（Table 4）
- **線形カスケード (`d=128, r=8`)**: ランダム直交傾き `1.08` (`R^2=0.9994`)、コヒーレント対合 `L>=4` 傾き `2.29` (`R^2=0.9979`)、均一 `1.06x` 増幅は入力正規化誤差 `‖dF‖/‖x‖=0.0727` (`1.06^L` 発散、出力正規化 `I_AB=0.0113` では相殺)。
- **Krylov 崖 (`d=64, r=4`)**: `L=16` 持ち上げ `2.14e-15`（層内重なり Base `1.96e-18` / Prop `3.87e-03`）-> `L=17` 崖 `8.40e-05` (`3.9e10x` 跳躍) / Schur 共有 `W` `L=32`: `3.11e-15`（層内 `3.77e-18`） / 崖超過 Gramian+`C_1`: `5.9x-39.4x` (Rank-2r), `77x-456x` (完全 2 次 C_1)。
- **Exp 2b 異種直交バックボーン伝播部分空間隔離 (`d=64, r=4, L=32`)**: 固定ランダム B (`rho_*=64`): `I_AB=3.04e-03` / **伝播部分空間隔離 (`rho_*=4`, 層内 `1.79e-18`)**: `I_AB=4.88e-15` / 1 層循環シフト対照（層内 `1.79e-18`）: `I_AB=1.21e-02`。
- **Exp 3b 上限超過干渉ランク則 (`d=64, r=4`)**: `L=17..24` で `rank Q_L = rank M_L(0.05) = min(64, 8(L-16)) = 8..64`（両スペクトル・明示ブロック証人一致）。`L=20..32` で Rank-8 補正は 2 次 `1.999-2.001`（尾部 `39.6%-55.3%`）に留まる一方、完全 `Q_L` 補正は 3 次 `2.999-3.000`。上限 1 層超過 `L=17` では Rank-8 が全次数 `M_L(0.05)` を尾部 `3.94e-11`（Flat）/ `2.36e-11`（Power）で完全補償。
- **Exp 6b 純粋 N 者交差干渉 (`N=3..6`, `d=3N+1`, `L=3*2^(N-1)-2`)**: 層内直交誤差 `0.00`・全真部分集合メビウス最大 `0.00`・全 `2^N-1` 真部分集合 Chain-Star 差 `0.00` を保ちつつ、全 `N` 者 Chain ノルムは `t=0.25` で `N=3`: `1.56e-02`（次数 `3.000`）、`N=4`: `3.91e-03`（`4.000`）、`N=5`: `9.77e-04`（`5.000`）、`N=6`: `2.44e-04`（`6.000`）、Star 全 `N` 者対照 `0.00`。
- **非線形 12 層凍結ヘシアン（下流アダプタ 0 個, `eps=0.16`）**: 線形 `1.83e-15`, 密 SwiGLU のみ `0.165%`, 密 RMSNorm+SwiGLU `31.1%`, ブロック独立 FFN+共有 RMSNorm `16.4%`, **ブロック独立 FFN+独立 Block-RMSNorm `1.70e-17`**, Late-Layer Top-4/Top-1（`eps=0.08`）`158x / 634x`（出力境界 `0.00`）。
- **Exp 4b 完全 SwiGLU 混合ヘシアン**: 交差台排反反例 次数 `2.001`（係数 `1.00098`）、2 ゲート立方 `3.000`、3 ゲート五次 `5.000`、符号対厳密零 `<= 5.55e-17`。密 12 層 SwiGLU 解析再構成：中心差分誤差 `3.28e-07`、ゲート曲率除外誤差 `9.71%`、ゲート–値交差結合除外誤差 `99.50%`。
- **Exp 7 混合ヘシアン二分則・深度復活 (`d=64`)**: 局所 RMSNorm 実測次数 = 一般 `1.999`, 片側接空間 `2.000`, 両側接空間 `3.000`, 安定化例外 `2.998`。両側接空間入力のブロック独立 FFN＋共有 RMSNorm は `L=1` で次数 `3.000` -> `L=2` で `2.000` -> `L=12` で `1.999` へ 2 次復活（独立 Block-RMSNorm は全深度 `max I_AB=2.80e-21`）。
- **Lean 4.36.0 全 29 定理**: `cross_cascade_bound_general_N`, `cross_cascade_partition_general_N`, `cross_cascade_two_strictly_pos`, `KMA1.pure_interaction`, `KMA1.proper_face`, `KMA1.full_witness`, `per_layer_ortho_fails_cross_layer`, `propagated_lifting_exact_zero_interference`, `krylov_capacity_cliff_sharp`, `schur_block_power_invariant`, `schur_block_arbitrary_L_zero_cascade`, `capacity_by_rank`, `saturated_capacity`, `routed_mixed_word_zero`, `first_order_commutator_exact_cancel`, `KMA4.mixed_cubic_remainder`, `KMA4.compressed_residual`, `KMA4.boundary_factorization`, `euclid_ortho_nonzero_hadamard_witness`, `hadamard_zero_iff_disjoint_support`, `KMA5.mixed_jet`, `KMA5.route_iff`, `KMA5.separate`, `rmsnorm_ortho_normSq_add`, `shared_rmsnorm_factorization_obstruction`, `shared_rmsnorm_strict_obstruction`, `decoupled_block_rmsnorm_zero_cross`, `rms_mixed_zero_iff`, `rms_null_forces_cubic`。

## 3. 限界と結論
- **限界**: (1) Exp 1-7（Exp 2b・3b・4b・6b を含む）は合成スタック上の決定論的 FP64 CPU 検証であり、自己注意 Softmax を含む大規模事前学習済み LLM でのタスク精度パレート評価は今後の GPU 課題。(2) 一般 Krylov 上限 `L <= floor(d/r)` は固定相手でのランク飽和条件であり、伝播部分空間隔離は直交バックボーン輸送と共同設計（`d >= 3r`）を、Schur 分離は共有 `W` を仮定。上限超過ランク則 `min(d, 2rm)` は実行可能核の保持を前提とし `2rm >= d` で飽和。純粋 N 者構成（Exp 6b）は恒等バックボーン・深さ `L = 3*2^(N-1)-2` による真部分集合診断限界の最悪ケース存在証明。(3) SwiGLU 構造経路定理はバイアスなし線形射影と全入力無干渉を仮定。独立 Block-RMSNorm は既存密 LLM へ無再学習で適用不可（既存モデル向けは Late-Layer Top-k [12] と `C_1` 補償）。(4) Lean 4 は厳密代数・再帰せん断交換子・容量算術・抽象経路単項式消滅・非可換環ジェット剰余・有限エルミート分離を検証する（実ランク・SVD 最適性・実解析証明は §2.2-2.4・§3.3-3.4）。
- **結論**: 深層アダプタ合成は線形側の 3 領域容量則（完全隔離 `rho_* + r <= d`・上限直後低ランク補償 `rank M_L(t) <= 2r(L - floor(d/r))_+`・ランク飽和 `2rm >= d`）と真部分集合診断不能性（`N >= 3`）、さらに非線形側の共有 RMSNorm ヘシアン壁および完全 SwiGLU 3 経路分類に支配される。29 件の独立 Lean 4.36.0 定理と CPU 検証により一貫した設計原理を確立した。

## References
1. E. J. Hu et al., *LoRA*, ICLR 2022. / 2. X. Wang et al., *O-LoRA*, EMNLP 2023. / 3. J. Fang et al., *AlphaEdit*, ICLR 2025. / 4. P. Tang et al., *LoRA-Null*, arXiv:2503.02659. / 5. J. Zhang et al., *LoRI*, arXiv:2504.07448. / 6. H. Zhang & J. Zhou, *OSRM*, arXiv:2505.22934. / 7. Y. Xiong & X. Xie, *OPLoRA*, arXiv:2510.13003. / 8. W. Lee et al., *NSC*, arXiv:2603.26317. / 9. Y. Wang et al., *BOD*, arXiv:2609.23594. / 10. B. Zhang & R. Sennrich, *RMSNorm*, NeurIPS 2019. / 11. N. Shazeer, *SwiGLU*, arXiv:2002.05202. / 12. Altena, *Zero-Prompt Reversible Control*, v0.2, 2026. / 13. Altena, *Hockey-Stick Obstruction*, v0.1, 2026.
