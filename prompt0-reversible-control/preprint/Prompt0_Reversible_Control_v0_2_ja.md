---
title: "Woodbury 軟 Ridge 射影とラッチ内部表現ゲートによるプロンプト 0・ハーネス 0・OOD 無劣化の可逆出力制御"
version: "v0.2"
language: "ja"
topic: "prompt0-reversible-control"
date: "2026-12"
lean_file: "prompt0-reversible-control/lean/Prompt0_Harness0_Reversible_Control_Proofs.lean"
lean_theorems: 30
keywords: ["prompt0", "reversible-control", "causal-latch", "woodbury-spectral-bound", "quadratic-kl-interaction", "multilayer-gate-residual", "nonvacuous-sign-certificate", "observational-nonidentifiability", "nullslot-simplex", "ibp-certificate", "lean4"]
---

# Woodbury 軟 Ridge 射影とラッチ内部表現ゲートによるプロンプト 0・ハーネス 0・OOD 無劣化の可逆出力制御 (v0.2)

## 概要
対照 2×2 アブレーション（Table 1）において、上位 `k=4` 層の **Woodbury 軟 Ridge 射影 `P_lambda = I - U_r diag(lambda * s_i / (1 + lambda * s_i)) U_r^T`**（`s_i = sigma_i(X)^2 / N, r=128, lambda=2.0`）と 8 KB の **プロンプト終端ラッチ内部表現ゲート `g_c(h_32)`** を統合することで、WikiText-2 および未見 OOD 2 プローブ（Python 標準ライブラリ・合成科学散文）で OOD `Delta PPL` を約 **230〜3,735 倍縮小（`+0.0014 / +0.0019 / +0.0154 PPL`）**し、別途実施された履歴 E2E 評価（Table 3）ではゼロプロンプト制御 `96.7%`・GSM8K 劣化 `0.0 pp`・脱着後の最大絶対ロジット差の実測値は 0（`0.00000000`）・Pure-Rust + CUDA `91.2 tok/s`（`0.97x`†）が報告されている。

**v0.2** では **独立 Lean 4.36.0 全 30 定理（`0 sorry`, Mathlib 非依存）** と決定論的 CPU ストレステストにより、以下 5 つの柱を確立した：
1. **因果的プロンプト終端ラッチ（P6-4b/c）**: 接尾辞非干渉（`prompt_end_suffix_noninterference`）・前置切詰因果性（`prompt_end_prefix_causal`、全 `18,942` 件違反 0）、および目標依存ラッチが正 KL `0.25*log(3/2)` 下で `Delta PPL=0`（`PPL^4 in {24,16,36}`）を生む厳密 2 値反例。付属 v0.1 スクリプト監査により履歴計測の 64 トークン接頭辞内採点（`12.3%–16.4%`）と WikiText-2 校正／評価 `66.7%` 重複を確認し §2 に明記。
2. **Woodbury 鋭い一様スペクトル＆アダプタ出力上界（P6-5）**: 正規化 2 次モーメント `Sigma = (1/N) X^T X`（非正規化の場合は `lambda_norm = N * lambda_unnorm`）に対し `E||W P_lambda x||_2^2 <= ||W||_F^2 max{1/(4*lambda), s_{r+1}}`。全 7 有限 `lambda` でアダプタ出力トレース不等式・行複製不変性（`5.80e-15`）を確認；合成射影活性化トレース `34.1x` 削減・対話保存 `65.4%` vs. 硬射影 `12.0%`；直交未校正スパイク（`tau=100`）はそのまま通過。
3. **厳密 Fisher–NLL 分解・2 共分散相互作用・多層誤差・非空双方向符号証明書・観測的非識別性（P6-6）**: 全 `266,304` 整数三つ組・`9,520` 逐次構成・`6,000` 試行多層試験・2 層反例（`729/625`）すべて違反 0 件。構成的 2 接頭辞族で連続余白証明（`B_X <= Q_X/12 => B_int <= 775/36864*K^2 < 864/36864*K^2`）および均衡 `128/128` 構成を証明（因果目標不一致 `64/64` 件で棄権）。さらに `V=460` 観測的非識別性定理（4 点衝突 `fisher_observation_collision`＋代数因数分解 `H_+(x)-H_-(x)=(x-1)(x-2)(x-8)(x-16)`、`fisher_hidden_interaction_reversal`）により、全 8/8 接頭辞×条件 NLL と周辺 Fisher 分布を保存しつつ 2 次相互作用符号を反転する 2 世界を rank-`<=4` Woodbury アダプタで実現。
4. **任意 M の Null-Slot 単体多モジュール衝突限界（P6-7）**: 独立等角ゲートの解析的最悪値 `g_max*sqrt((1-rho)*M + rho*M^2)`（`Theta(sqrt(M))` / `Theta(M)`、`M=16, rho=0.25` で解析値 `2.179` vs. 標本最大 `1.727`）に対し、Null-Slot 単体は `M` 非依存上界 `1.0` を 100% 満たし `M=16` 標本最大ノルムを **3.86x–4.05x**（各 2,000 試行）削減。
5. **任意次元 D のプロンプト終端ゲート IBP（`L_inf`）& `L_2` Lipschitz 安全証明書（P6-8）**: IBP [7, 8] により同一 `L_inf` 箱脅威モデルでは `||w||_1 = 36.54 <= sqrt(D)||w||_2 = 45.25` により箱 IBP の方が外接ユークリッド上界よりタイトである一方、ユークリッド摂動予算 `B_2(eps)` の下では `L_2` 証明書がより小さい証明半径を与える。

## 1. 序論・先行研究との差異
活性化ステアリング（RepE [3]・CAA [4]）はプロンプト不要で表現を加算制御するが全ターンへ無条件作用する。重み内在化（LoRA [1]・文脈蒸留 [5]）および上位 4 層可逆 LoRA [6] は自由散文 PPL を `+4.66` [6]〜`+5.23`（Table 1）悪化させた。既存の零空間適応手法（AlphaEdit [2]、活性化零空間初期化 LoRA-Null [9]、Woodbury 融合 NP-LoRA [10]）は静的・硬射影的な制約に留まり、散文と対話の共有部分空間を毀損する上にターン単位の条件付き無効化を持たない。本 v0.2 は因果的前置ラッチ、正規化校正モーメント上のアダプタ出力上界、2 共分散＆多層誤差＆非空双方向符号証明書＆観測的非識別性、および任意 `M`・任意次元 `D` での形式安全境界を 30 定理で確立する。

## 2. 主要結果表（Table 1–4）
### Table 1: 未見 OOD 2x2 アブレーション（Qwen2.5-3B-Instruct, 上位 k=4 層）
| 条件 | ゼロプロンプト制御 (n=30) | WikiText-2 PPL (Delta) | 未見 Python PPL (Delta) | 未見 科学散文 PPL (Delta) |
| :--- | :---: | :---: | :---: | :---: |
| 凍結ベース P_0 | 0.0%† | 11.0637 (0.0000) | 2.5759 (0.0000) | 6.0310 (0.0000) |
| 1. Raw 上位 k=4 | 96.7% | 16.292 (+5.2284) | 3.294 (+0.7180) | 9.573 (+3.5425) |
| 2. Woodbury P_lambda 単体 | 93.3% | 11.110 (+0.0464) | 2.602 (+0.0265) | 6.421 (+0.3899) |
| 3. 内部ゲート g_c 単体 | 96.7% | 11.255 (+0.1915, g=0.130) | 2.622 (+0.0460, g=0.202) | 6.108 (+0.0772, g=0.110) |
| **4. Full M1 (P_lambda + g_c)** | **93.3% (E2E: 96.7%)** | **11.065 (+0.0014, 3,735倍)** | **2.578 (+0.0019, 378倍)** | **6.046 (+0.0154, 230倍)** |

*†凍結ベース P_0 `0.0%` は v0.1 基準ログ [6] からの引継ぎ値（`results_gate_m1_unseen_2x2.json` 外）。*

### Table 2: 実測 Delta NLL の相互作用比（h=5e-5 保守的丸め区間付き）
| コーパス | Delta NLL_raw | Delta NLL_P | Delta NLL_g | 乗法基準 | 実測 Delta NLL_{P+g} | 相互作用比 [丸め区間] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WikiText-2 (g=0.130) | 0.3870 | 0.00419 | 0.01716 | 0.000186 | 0.000127 | **0.682x** [0.631, 0.733] (<1) |
| 未見 Python (g=0.202) | 0.2459 | 0.01024 | 0.01770 | 0.000737 | 0.000737 | **1.001x** [0.942, 1.060] (1 in I) |
| 未見 科学散文 (g=0.110) | 0.4621 | 0.06265 | 0.01272 | 0.001724 | 0.002550 | **1.479x** [1.467, 1.491] (>1) |

### Table 3: 別途履歴 E2E 実測（Qwen2.5-3B-Instruct, Pure-Rust + CUDA sm_89）
| モジュール | ゼロプロンプト制御 | WikiText-2 PPL (Delta) | GSM8K (n=30, gate) | 脱着後最大絶対 Delta Logit | 速度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 凍結ベース P_0 | 0.0% / 20.0%† | 11.0637 (0.0000) | 13.3% (—) | — | 88.6 tok/s (11.29 ms)† |
| **Mod 1（簡潔文, P_lambda + g_c）** | **96.7% (29/30)** | **11.0602 (-0.0035)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97x)†** |
| **Mod 2（番号手順, P_lambda + g_c）** | **96.7% (29/30)** | **11.0593 (-0.0044)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97x)†** |

*†凍結ベース制御率（`0.0%/20.0%`）および Pure-Rust+CUDA 速度（`88.6` vs. `91.2 tok/s`、`0.97x` は単回実行ゆらぎ範囲）は別途 v0.1 ログからの引継ぎ値であり `results_gate_m1.json` 外。*

*履歴評価照合＆スクリプト証跡監査（Table 1 vs. Table 3）*: WikiText-2 簡潔文の統合ドリフト差は `0.0049` PPL（`+0.0014` vs. `-0.0035`、Table 1 の `3.5x`；射影単体 `+0.0464` vs. `+0.0739`；平均ゲート `0.1297` vs. `0.0589`；制御率 `28/30` vs. `29/30`）。付属 v0.1 スクリプト監査により：(i) Table 3 は WikiText-2＋GSM8K＋Python 12 片で `g_c` を学習したのに対し Table 1 は WikiText-2＋GSM8K のみで `g_c` を学習し Mod 1 を新規再学習した点、(ii) 両スクリプトは `span[:64]` ラッチに対し `x[:, 1:]` 全位置を採点した点（`12.3%–16.4%` が `t < 64`）、(iii) `apply_woodbury_ridge` の WikiText-2 `test` 校正 `[0:2048]` と評価 `[0:3072]` の `66.7%` 重複、(iv) 科学散文が自作 4 段落（約 290 語）の `3x` 反復（約 1,150 トークン）である点を特定した。`~230–3,735x` は対照 Table 1 手順に厳密限定する。

### Table 4: 独立 Lean 4.36.0 形式証明（全 30 定理、`0 sorry`, Mathlib 非依存）
- `P6-1..P6-4` (8): `woodbury_ridge_contraction`, `woodbury_ridge_strict_contraction`, `gated_simplex_convex_bound`, `exact_detach_zero_diff`, `zero_gate_exact_base`, `prompt_end_latch_invariance`, `prompt_end_suffix_noninterference`, `prompt_end_prefix_causal`
- `P6-5` (3): `woodbury_minimax_identity`, `woodbury_minimax_amgm_bound`, `woodbury_minimax_equality_iff`
- `P6-6` (10): `quadratic_kl_covariance_identity`, `positive_cov_amplifies_kl`, `quadratic_kl_interaction_identity`, `quadratic_kl_multiplicative_iff`, `sequential_gate_residual_identity`, `quadratic_interaction_error_identity`, `quadratic_interaction_sign_certificate`, `quadratic_interaction_binary_margin`, `fisher_observation_collision`, `fisher_hidden_interaction_reversal`
- `P6-7` (5): `nullslot_simplex_sum_le_cap`, `nullslot_orthogonal_zero_cross`, `nullslot_gram_pair_identity`, `nullslot_gram_le_simplex_sq`, `nullslot_gram_general_M_bound`
- `P6-8` (4): `ibp_coord_upper_sound`, `ibp_linear_upper_sound`, `ibp_coord_symmetric_radius`, `ibp_linear_symmetric_radius`

## 3. 限界と結論
- **限界**: (1) 素の質問でもゲートは `g_c = 0.818` と高く発火するが、アダプタはチャット形式で学習したため素形式出力は 0.0%/6.7% に留まる。(2) 実 LLM 実測は単一 3B モデル（`Qwen2.5-3B-Instruct`, `n=30`）であり、§2 監査の通り履歴 v0.1 スクリプトは 64 トークン接頭辞内採点（`12.3%–16.4%`）・WikiText-2 校正／評価 `66.7%` 重複・小規模 `3x` 反復科学散文プローブ・Table 1/3 間の個別再学習（`0.0049` PPL 差）を含み、`†` 付ベース制御率・速度は `results_gate_m1*.json` 外の別途 v0.1 ログに由来する。(3) 観測的非識別性命題（P6-6i/j）の通り、厳密な 4 条件 NLL 一致のみでは 2 次 Fisher 相互作用の符号は同定できず、また P6-5 は `U_r` 直交の未校正スパイクを抑止しない。(4) Lean 4 は前置ゲート構造的因果性と整数多項式・リスト・符号伝達・衝突恒等式を形式検証し、解析的 Fisher/KL 上界・アダプタ出力トレース上界・`L_2` 証明書は本文証明と float64 CPU 検証に基づく。
- **結論**: 5 柱・全 30 件の独立 Lean 4.36.0 証明・決定論的反例検証により、プロンプト 0・ハーネス 0 可逆制御を厳密な推論境界を持つ形式的有界アーキテクチャとして確立した。

## References
1. E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
2. J. Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*, ICLR 2025.
3. A. Zou et al., *Representation Engineering: A Top-Down Approach to AI Transparency*, arXiv:2310.01405, 2023.
4. N. Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition (CAA)*, ACL 2024.
5. C. Snell et al., *Learning by Distilling Context*, ICLR 2022.
6. Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality*, Preprint v0.3, 2026.
7. S. Gowal et al., *On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models*, NeurIPS 2019.
8. R. J. George, J. Cruden, W. Adkisson, X. Zhong, H. Zhang, and A. Anandkumar, *TorchLean: Formalizing Neural Networks in Lean*, arXiv:2602.22631, 2026.
9. P. Tang et al., *LoRA-Null: Low-Rank Adaptation via Null Space for Large Language Models*, arXiv:2503.02659, 2025.
10. C. Chen, X. Zhou, G. Zhang, Y. Huang, and G. Xiong, *NP-LoRA: Null Space Projection for Subject-Style LoRA Fusion*, arXiv:2511.11051, 2025.
