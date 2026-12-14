---
title: "Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating"
topic: "prompt0-reversible-control"
version: "v0.1"
lang: "ja"
pdf: "Prompt0_Reversible_Control_v0_1_ja.pdf"
lean: "../lean/Prompt0_Harness0_Reversible_Control_Proofs.lean"
lean_theorems: [woodbury_ridge_contraction, woodbury_ridge_strict_contraction, gated_simplex_convex_bound, exact_detach_zero_diff, zero_gate_exact_base, prompt_end_latch_invariance]
keywords: [prompt0, reversible-control, nullspace-lora, woodbury, latched-gate, detach, lean4]
---

プロンプト 0・ハーネス 0 可逆出力制御 (v0.1)
# Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating

プレプリント v0.1：Woodbury 軟 Ridge 射影とラッチ内部表現ゲートによるプロンプト 0・ハーネス 0・OOD 無劣化の可逆出力制御

Preprint v0.1 · 2026 年 12 月 · コード＆Lean 証明: github.com/Altena-Works/research/prompt0-reversible-control

## Abstract

システムプロンプト（*Prompt=0*）も外部ハーネス（*Harness=0*）も一切用いず、モデル内部のみで出力スタイルを制御しようとすると、先行研究の上位 4 層可逆アダプタでも WikiText-2 分布外（OOD）パープレキシティが `+4.66〜+5.23 PPL` 悪化する壁が存在した。本稿では下位 32/36 層を完全凍結したまま、①高分散な一般散文固有モードのみを軟減衰する **Woodbury 軟 Ridge 射影 `P_λ`**（`r=128, λ=2.0`）と、②プロンプト終端の凍結隠れ状態 `h_32` で 1 回だけ評価してターン全体にラッチ固定する 8 KB の**内部表現ゲート `g_c(h_32)`** を統合する。5 ドメイン Leave-One-Domain-Out 検証で `g_c` は **100.0%**（非テンプレート素の質問でも `0.818`、GSM8K 算数で `0.000`）を達成。さらに `P_λ`・`g_c` の双方が一度も見ていない**完全未見 OOD 2 コーパス（Python 標準ライブラリコード・科学技術散文）**を含む 2×2 アブレーションで、OOD 劣化を `+5.228 / +0.718 / +3.543` から **`+0.0014 / +0.0019 / +0.0154 PPL`（230〜3,735 倍縮小）**へ圧縮しつつ、**ゼロプロンプト制御 93.3–96.7%・GSM8K 劣化 0.0 pp・脱着差分 0.00000000** を両立した。Pure-Rust + CUDA `sm_89` 融合カーネルでの 36 層 E2E 推論は **91.2 tok/s**（ベース比 `0.97×`）で遅延増加ゼロを実証し、4 定理を独立 Lean 4.36.0 で形式検証した。

## 1. 序論：プロンプト 0・ハーネス 0 制御の Expressivity–OOD 壁の突破


システムプロンプトは毎ターン文脈長を消費し、外部ハーネスは推論遅延と容量限界を招く。一方、上位 4 層 LoRA による直接内在化 [6] は 96.7–100% のゼロプロンプト制御を達成する反面、自由散文 PPL を +5.23 悪化させた。本稿は Woodbury 軟 Ridge 射影（副安全網）とプロンプト終端ラッチ内部ゲート（主防御）の相補統合により、未見コーパス上の OOD 劣化を実質ゼロへ抑え込む。

## 2. 手法と Lean 4.36.0 構造証明


一般散文活性化 `X_ood` の上位 `r=128` 右特異空間 `U_r` から `A ← A P_λ` で軟射影し、推論時は `h_32` 上の 2,048 要素線形ゲート `g_c` をプロンプト終端で 1 回評価して生成全ステップへラッチする。Pure-Rust + CUDA `sm_89` 融合カーネル（`nullspace_gated_lora.cu`）では `active=false` で出力バッファへ一切触れず厳密差分 `0.0` を保証する（Table 3）。
**Table 3.** 独立 Lean 4.36.0 構造証明（`Prompt0_Harness0_Reversible_Control_Proofs.lean`）。

| Lean 4.36.0 定理 | 検証済み構造保証（0 sorry, Mathlib 非依存） |
| --- | --- |
| P6-1: `woodbury_ridge_strict_contraction` | Woodbury 軟 Ridge 係数 1/(1+λσ²) による高分散 OOD モードの厳密収縮 |
| P6-2: `gated_simplex_convex_bound` | 有界ゲート g ∈ [0,1] 乗算下での単体ノルム上界保存 |
| P6-3: `exact_detach_zero_diff / zero_gate_exact_base` | active=false または g=0 でベース出力と厳密一致（差分 0.00000000） |
| P6-4: `prompt_end_latch_invariance` | プロンプト終端ラッチによる生成全ステップのゲート不変性（フリッカー排除） |



## 3. 実測結果：完全未見 OOD 2×2 アブレーション＆Pure-Rust + CUDA 36 層 E2E


「WikiText-2 で `P_λ` と `g_c` を作ったので WikiText-2 は分布内では？」という反論を完全に封鎖するため、Table 1 では双方とも一度も見ていない Python 標準ライブラリと科学技術散文で 2×2 分解を行った。`P_λ` 単体（科学散文 +0.390）も `g_c` 単体（WikiText-2 +0.192）も単独では不十分だが、**両者の統合（Full M1）のみが全 3 コーパスで `< +0.02 PPL`（+0.0014 / +0.0019 / +0.0154）**を達成した。Table 2 の通り Mod 1/2 とも 96.7% 制御・GSM8K 非劣化・Pure-Rust+CUDA 91.2 tok/s（0.97×）を確認した。
**Table 1.** WikiText-2 および P_λ・g_c が一度も見ていない完全未見 OOD 2 コーパス（Python 標準ライブラリ・科学技術散文）での 2×2 アブレーション。

| 条件（Qwen2.5-3B-Instruct, 上位 k=4 層, Prompt=0, Harness=0） | ゼロプロンプト制御 (n=30) | WikiText-2 PPL (Δ) | 完全未見 Python PPL (Δ) | 完全未見 科学散文 PPL (Δ) |
| --- | --- | --- | --- | --- |
| 凍結ベース P_0 | 0.0% | 11.0637 (0.0000) | 2.5759 (0.0000) | 6.0310 (0.0000) |
| 1. Raw 上位 k=4（P_λ なし・g_c なし） | 96.7% | 16.292 (+5.2284) | 3.294 (+0.7180) | 9.573 (+3.5425) |
| 2. Woodbury P_λ 単体（+P_λ・g_c なし） | 93.3% | 11.110 (+0.0464) | 2.602 (+0.0265) | 6.421 (+0.3899) |
| 3. 内部ゲート g_c 単体（P_λ なし・+g_c） | 96.7% | 11.255 (+0.1915) | 2.622 (+0.0460, g=0.202) | 6.108 (+0.0772, g=0.110) |
| **4. Full M1（Woodbury P_λ ＋ ラッチ g_c）** | **93.3–96.7%** | **11.065 (+0.0014)** | **2.578 (+0.0019, 378倍縮小)** | **6.046 (+0.0154, 230倍縮小)** |


**Table 2.** 2 モジュールでのゼロプロンプト可逆制御および RTX 4080 Pure-Rust + CUDA sm_89 36 層 E2E 実測。

| モジュール（Qwen2.5-3B, 下位 32/36 層完全凍結） | ゼロプロンプト制御 | WikiText-2 PPL (Δ) | GSM8K (n=30, gate) | 36 層脱着差分 | Pure-Rust+CUDA 速度 |
| --- | --- | --- | --- | --- | --- |
| 凍結ベース P_0 | 0.0% / 20.0% | 11.0637 (0.0000) | 13.3% (—) | — | 88.6 tok/s (11.29 ms) |
| **Mod 1（簡潔文, P_λ + g_c）** | **96.7% (29/30)** | **11.0602 (−0.0035)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97×)** |
| **Mod 2（番号手順, P_λ + g_c）** | **96.7% (29/30)** | **11.0593 (−0.0044)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97×)** |



## 4. 限界と結論
  **明示的限界**：(1) 内部ゲート `g_c` は非テンプレート素の質問でも `0.818` と高く発火するが、v0.1 の LoRA 本体はチャット形式のみで学習したため、素の形式でのスタイル出力は 0.0%/6.7% に留まる（素形式ペアを混ぜた再学習が次課題）。(2) 単一 3B モデル・`n=30` での実証であり、7B–70B 規模や複数モジュール同時ゲーティングは今後の課題。

**結論**：Woodbury 軟 Ridge 射影とラッチ内部表現ゲートの統合により、プロンプト 0・ハーネス 0 で 93.3–96.7% の可逆出力制御と完全未見 OOD 劣化 `< +0.02 PPL`・脱着差分 `0.0`・Pure-Rust + CUDA 遅延増加ゼロを同時達成した。

## References

- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- J. Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*, ICLR 2025.
- A. Zou et al., *Representation Engineering: A Top-Down Approach to AI Transparency*, arXiv:2310.01405, 2023.
- N. Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition (CAA)*, ACL 2024.
- C. Snell et al., *Learning by Distilling Context*, ICLR 2022.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality*, 2026.
