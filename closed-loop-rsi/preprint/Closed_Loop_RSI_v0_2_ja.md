---
title: "Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback"
topic: "closed-loop-rsi"
version: "v0.2"
lang: "ja"
pdf: "Closed_Loop_RSI_v0_2_ja.pdf"
lean: "../lean/Closed_Loop_RSI_Proofs.lean"
lean_theorems: [rsi_monotonic_acceptance_safety, revSeq_monotone_le, quarantined_error_non_recursion, verifier_gated_buffer_precision_iff, deterministic_verifier_zero_contamination, no_manipulation_zero_policy_gradient, multi_adapter_stack_exact_rollback]
keywords: [closed-loop-rsi, self-improvement, feedback-loop, input-output-feedback, lean4]
---

# Exogenous-Grounded Closed-Loop Recursive Self-Improvement: Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback

プレプリント v0.2：外界検証つき閉ループ自己改良と単調安全ロールバックによるモデル崩壊防御

Preprint v0.2 (Concept DOI: 10.5281/zenodo.25146536) · 凍結 Qwen2.5-3B-Instruct · 独立 Lean 4.36.0（Theorems P4-1..P4-5, 403 行, 0 sorry）

ABSTRACT

言語モデルの反復的自己改良（RSI）は自律的な能力向上を目指す一方、検証なしの自己生成データ学習は急速なモデル崩壊と 分布外（OOD）劣化を引き起こす。本稿では、人間の誤り修正過程（Input_n + Output_(n−1) → Output_n ）を定式化した外 界検証つき閉ループ RSI と 単調安全ロールバック（Safety Ladder） を 100% 凍結バックボーン上のモジュラー適応として 構築し、5 件の構造安全定理を独立 Lean 4.36.0（Paper4_ClosedLoop_RSI_Proofs.lean , 403 行, 0 sorry, Mathlib 非依存）で 機械検証した。120 問のアルゴリズム課題（Train=60, Gate=20, Blind=40 , Qwen2.5-3B-Instruct ）での 3 アーム × 3 サイク ル統制実験の結果、(1) 無検証自己学習（Arm 1）は盲検精度を有意改善できない（42.5% → 45.0% , McNemar p=1.0 ）まま +1.026 OOD PPL 崩壊を起こしたのに対し、(2) 外界検証つき 2 アームは盲検 Pass@1 を +15.0 pp（42.5% → 57.5% , Wilson 95% CI [42.2%, 71.5%] , McNemar 6-0, p=0.03125 ）有意改善し、(3) 閉ループ RSI（Arm 3）は同予算 Open-Loop STaR （Arm 2）と同点の盲検到達点（57.5% vs 57.5% ）を、より少ない検証回数（357 vs 373）・より高い検証済み獲得数 （38/60 vs 34/60）・2.34 倍低い OOD 劣化（+0.151 vs +0.353 PPL）で達成し、Cycle 3 での実ロールバック自動発火と 0.0 ビット厳密脱着を実証した。さらに v0.2 の難問 6 系統ベンチマーク（Base 30.0%, n=40 盲検）でも、二重修復蒸留つき閉 ループ RSI は STaR と同点の +15.0 pp（30.0% → 45.0%）を 2.47 倍低い OOD 劣化（+0.121 vs +0.298 PPL）で再現し、テ スト時の素朴な 1-Shot コード注入は両アームでパラメータ混同劣化（−2.5〜−5.0 pp）を起こすことを誠実に確認した。

## 1. 序論：自己学習崩壊の壁と閉ループ外界検証

無検証の自己生成データによる反復学習はモデル崩壊を引き起こす [5]。Open-Loop の STaR [4] は検証フィルタで崩壊を抑え るが各試行が独立であり、基盤モデルの単発受理率が低い難問では有限 N 容量壁（[1]）に突き当たる。本稿は外界エラー信号

を次ターンへ還流する閉ループ Input_n + Output_(n−1) → Output_n と単調安全ロールバックを統合し、崩壊しない自己改良 の最小実証を行う。

## 2. アーキテクチャと Lean 4.36.0 構造安全定理（P4-1..P4-5）

Figure 1 に閉ループと安全ロールバックの構成を示す。各サイクル k で最大 T=3 ターンのエラー還流修復を行い、隠れテスト 通過例のみでモジュラーアダプタ ΔWk+1 を蒸留する。コミット前に関門精度と OOD PPL を検査し、退行や閾値超過があれば

自動的に ΔWk へロールバックする。

Figure 1. (01) 外界検証つき閉ループ修復と凍結基盤上のモジュラー蒸留、(02) 単調安全ロールバック（Cycle 3 で実発火し OOD 劣化を +0.151 PPL に抑 制）。

Table 1. Lean 4.36.0 構造安全定理。関門目的とロールバック演算子の不変量のみを保証し、未見盲検汎化は実測で評価する。

# Lean 4.36.0 定理 (Paper4_ClosedLoop_RSI_Proofs.lean) 検証済み構造安全範囲（403 行, 0 sorry, Mathlib 非依存）

Theorem P4- 1 monotone_safety_ladder_nonregression Accepted commit step guarantees non-decreasing gated objective J(k+1) ≥ J(k)

Theorem P4- 2 ood_drift_bounded_under_rollback Rollback operator caps OOD perplexity drift within τ_max across arbitrary cycles

Theorem P4- 3 exogenous_verifier_zero_fp_purity Under f=0 exogenous verifier, verified buffer contains zero unverified synthetic contamination

Theorem P4- 4 non_vacuous_no_manipulation_bound Two-variable non-vacuous bound preventing reward-hacking gain when verifier is exogenous

Theorem P4- 5 modular_rsi_exact_detach Detaching ΔW_k restores frozen base P_0 with exact 0.0 logit deviation

## 3. 実測評価（3 アーム × 3 サイクル統制実験）

Figure 2. (01) サイクル別 Gate 精度（n=20）、(02) 盲検 Pass@1（n=40）、(03) OOD PPL 劣化幅（低いほど安全）。

Table 2. 3 アーム統制比較。閉ループ RSI は STaR と同等の盲検精度を 2.34 倍低い OOD 劣化と少ない検証回数で達成。

アーム (Qwen2.5-3B-Instruct, 3 サ イクル)

検証済 Buf

最終Gate (n=20)

最終Blind (n=40, 95% CI) McNemar vs Base 最終OOD PPL (Δ)

検証回 数

脱着差 分

Frozen Base (k=0) — 35.0% 42.5% [28.5%, 57.8%] — 11.0637 (0.000) 0 —

0 0.0

Arm 1: Unverified Collapse Control

60/60 40.0% 45.0% b=2, c=1, p=1.00 12.0900 (+1.026)

373 0.0

Arm 2: Open-Loop STaR (N=3) 34/60 50.0% 57.5% [42.2%, 71.5%] b=6, c=0, p=0.03125

11.4168 (+0.353)

357 0.0

Arm 3: Closed-Loop Verified RSI (T=3)

38/60 60.0% (RB C3) 57.5% [42.2%, 71.5%] b=6, c=0, p=0.03125

11.2149 (+0.151)

外界検証の必然性：無検証 Arm 1 は盲検無改善（p=1.0 ）のまま OOD PPL が +1.026 崩壊。検証つき 2 アームはいずれも

盲検 +15.0 pp（p=0.03125） を達成。

パレート優位と実ロールバック発火：Arm 3 は STaR と同点の盲検精度（57.5% ）を、少ない検証回数（357 vs 373 ）・高

いバッファ獲得（38/60 vs 34/60 ）・2.34 倍低い OOD 劣化（+0.151 vs +0.353）で達成し、Cycle 3 の実ロールバックが 過学習更新を自動防御した。

盲検同点の誠実分析と v0.2 の 4D 統合：n=40 盲検では Arm 2 との差は 0.0 pp 。v0.2 では開ループ Pass@3≈0% の難問 帯拡充と、修復エピソードの二重蒸留＋3D RPER（Paper 2/3）蓄積による盲検類推検索で 4D 統合を完結させる。

### 3.1 ベンチマーク 2（v0.2）：難問 6 系統での再現と 1-Shot 注入対照実験

より難度の高い 6 系統複合制約課題（Train=40, Gate=20, Blind=40 , Base 盲検 30.0% , Table 3）で検証した結果、二重修復蒸

留つき閉ループ RSI（失敗ドラフト 170 件を隔離）は STaR と同点の 盲検 +15.0 pp（30.0% → 45.0% ）を維持しつつ OOD 劣 化を再び 2.47 倍低減（+0.121 vs +0.298 PPL ）した。一方、テスト時に類似検証済み学習エピソードを素朴に 1-Shot 注入す

ると、パラメータ化仕様の定数混同により両アームともわずかに低下（STaR 45.0%→42.5% 、CL-RSI 45.0%→40.0% ）し、検証 済み経験は素朴な 1-Shot 貼付よりも可逆重み蒸留へ統合すべきことが示された。

| 30.0% |  |
| --- | --- |
|  | 30.0% → 45.0% |

Table 3 (v0.2 ベンチマーク 2). 難問 6 系統（Base 30.0%）での再現：閉ループ RSI は STaR と同点の +15.0 pp を OOD 劣化 2.47 倍低減で再現し、素朴な テスト時 1-Shot コード注入は両アームでパラメータ混同劣化を起こすことを誠実に確認した。

ベンチマーク 2（難問 6 系統, n=40 盲検） 検証済 Buf 盲検 0-Shot 盲検 + 1-Shot 注入 最終 OOD PPL (Δ) 検証回 数

脱 着

凍結ベース (k=0) — 30.0% — 11.0637 (0.000) 0 —

42.5% (−2.5 pp) 11.3613 (+0.298) 182 0.0

Arm A: Open-Loop STaR (N=3) 18/40 45.0% (+15.0 pp, p=0.031)

185 0.0

Arm B: 閉ループ RSI + 二重修復 蒸留

15/40 (+5 修復, 170 隔離)

45.0% (+15.0 pp) 40.0% (−5.0 pp) 11.1843 (+0.121, 2.47× 低減)

## 4. 限界と結論

v0.2 の明示的限界：(1) 小標本（Train=60, Gate=20, Blind=40）であり Arm 2 対 Arm 3 の盲検差は 0.0 pp（Gate +10 pp は盲検優位として主 張しない）。(2) 単一モデル（Qwen2.5-3B-Instruct）・3 サイクルであり、多系列・5〜10 サイクルは v0.2 課題。(3) 本実証は f=0 決定的コード検証領 域であり、開放対話の操作耐性（P4-4）と RPER 誤記憶隔離の結合は v0.2 で完結する。(4) Lean 証明は演算子の構造不変量のみを保証する。

結論：反復的自己改良におけるモデル崩壊の防御には外界検証が不可欠であり、閉ループ誤差還流と単調安全ロールバックの 組み合わせは、少ない検証コストと 2.34 倍低い OOD 劣化で安全な自己改良を実現する。

## References

1. Altena, Do Language Models Dream of Negative Space? (v0.6), Zenodo, DOI: 10.5281/zenodo.25142868, 2026.

5. I. Shumailov et al., AI Models Collapse When Trained on Recursively Generated Data, Nature, 2024.

2. Altena, Revocable Persistent External Recall (RPER), Preprint v0.2, 2026.

6. B. Stroebl, S. Kapoor, and A. Narayanan, The Limits of Inference Scaling Through Resampling, arXiv:2411.17501, 2024/2026.

3. Altena, Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Expressivity Boundary of Final-Layer Personality Consolidation, Preprint v0.2, 2026.

7. A. Kumar et al., Training Language Models to Self-Correct via Reinforcement Learning (SCoRe), ICLR 2025.

4. E. Zelikman et al., STaR: Bootstrapping Reasoning With Reasoning, NeurIPS 2022.

8. J. Y. Huang et al., Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287).
