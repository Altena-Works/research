---
title: "Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality"
topic: "hierarchical-session-memory"
version: "v0.3"
lang: "ja"
pdf: "Hierarchical_Session_Memory_v0_3_ja.pdf"
lean: "../lean/Hierarchical_Session_Memory_Proofs.lean"
lean_theorems: [mem_dedup, dedup_nodup, dedup_no_double_count, coord_envelope_le, minmax_envelope_sound, union_dual_path_soundness_and_revocation, virtual_causal_offset_causality_and_offset, causal_cone_isolation_and_purification, norm_zero_le_zero, totalPerturbation_norm_le_weighted, revokeModuleAt_eq_removeModuleAt, simplex_personality_uniform_bound_and_revocation]
keywords: [hierarchical-session-memory, 2d-memory, lossless-history, retrieval, lean4]
---

# Hierarchical 2D Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality

プレプリント v0.3：二重支配セッション和集合記憶・β スイートスポット確定・上位 k=4 層可逆人格の最小層深度則

Preprint v0.3 (Concept DOI: 10.5281/zenodo.25143423) · 凍結 Qwen2.5-3B-Instruct · 独立 Lean 4.36.0（P3-1..P3-4, 0 sorry）

ABSTRACT

フラットな外部 KV ページ検索（RPER [2]）は定数 VRAM・1-Bit 厳密忘却を実現する一方、多セッション間の同名エンティティ 競合で破綻し、1-Bit 撤回のみでは非単調信念改訂を表現できない。本 v0.3 稿は凍結 Qwen2.5-3B-Instruct （36 層）および独立

Lean 4.36.0（Paper3_Hierarchical_RPER_Proofs.lean , 0 sorry）上で、v0.1 の残課題 3 点をすべて実証解決した。(1) 2 段階 2D

セッション和集合検索（Top-1 内 k1=12 ∪ 大域 k2=4 、非 2D バイアス −2.0 ）は、25 セッション曖昧性解消（100.0%, 12/12 vs

Flat 0%）に加え、要約外 Verbatim PIN 敵対対照（100.0%, 10/10 vs Pure 2D 0%）の厳密な二重支配（Double Dominance） を実証した。(2) Joint Softmax 内 2-Bit Soft-Supersede β ∈ {1, 2, 3, 4, 6} 掃引（n=6 ）により、β ∈ [1.0, 2.0] で S10

上書き（100%）・S30 自動巻き戻し（100%）・誤検出自動救出（100%）・硬撤回漏洩（0.0%）の 4 指標同時達成と、β ≥ 3.0 で

の急峻な相転移を特定した。(3) ゼロプロンプト可逆人格の最小層深度則として、最終層単独（k=1 : 0%/20%）から上位 k=4 層

（32/36 層完全凍結）への拡張で lr=3e-4 にて 96.7%–100.0%（29–30/30）のゼロプロンプト人格＆価値改訂・脱着差分

0.0・GSM8K 非劣化（13.3% → 33.3% / 13.3%） を達成し、同時に WikiText-2 OOD PPL の Expressivity–OOD Pareto 壁 （+4.66〜+4.89 vs lr=2e-3 の +7.25〜+7.91 ）を誠実に地図化した。

## 1. 序論：v0.1 から v0.3 への 3 大ギャップの完全解消

先行研究 [1, 2] に続く本論文の v0.1 では、①−2.0 非 2D バイアスが要約外の逐語詳細を劣化させないか、②Joint Softmax 内で巻 き戻しと誤検出自動救出を同時 100% 達成する β 帯が存在するか、③最終層単独（k=1 ）で失敗したゼロプロンプト人格が何層 で相転移するか、の 3 点が未解決であった。本 v0.3 はこれら 3 点をすべて実測で閉じた。

## 2. アーキテクチャと Lean 4.36.0 構造不変量（P3-1..P3-4）

各セッション s は L2 セッション要約ベクトル c_s と厳密単調オフセット p_virt を持ち、Stage 1（Top-1 セッション内 k_1=12 ） と Stage 2（大域 k_2=4 , 非 2D バイアス −2.0 ）を和集合結合する。各ページは 2-Bit 状態（Active 0 / Superseded −β / Revoked −∞）と MVCC CAS エポック保護を持つ。人格固定化では下位 36−k 層を完全凍結し、上位 k 層の o_proj ・down_proj に単体有 界（Σ a_c g_c ≤ 1 ）ランク 8 残差を付与する。

Figure 1. (01) 2 段階 2D セッション和集合検索、(02) 2-Bit 非単調信念改訂状態遷移および上位 k 層単体有界人格残差。

| トル | c s _ |
| --- | --- |
| −2.0 | ）を |

Table 1. Lean 4.36.0 による構造不変量の機械検証。表現力や学習収束ではなく構造・代数保証のみを対象とする。

# Lean 4.36.0 定理 (Paper3_Hierarchical_RPER_Proofs.lean) 検証済み構造・代数範囲（609 行, 0 sorry, Mathlib 非依存）

Theorem P3-1

union_recall_dominance / dedup_cardinality 2D Union (k1 ∪ k2) preserves global recall support without duplicate page inflation

Theorem P3-2

virtual_causal_offset_monotone / two_bit_state_separation

Strict monotonicity of p_virt and exact algebraic separation of Active / Superseded (−β) / Revoked (−∞)

Theorem P3-3

mvcc_cas_no_zombie_resurrection / gdpr_shred_purity

CAS epoch commit prevents stale background writes from resurrecting revoked/shredded sessions

Theorem P3-4

simplex_convex_norm_bound / exact_detach_zero_diff

Convex norm bound under Σ a_c g_c ≤ 1 and exact 0.0 logit difference upon module detachment

## 3. 実測評価（Gate 3A・3B・3C-v0.3）

Figure 2. 凍結 Qwen2.5-3B-Instruct（RTX 4080）上の v0.1 基礎ゲート。v0.3 の二重支配 PIN 対照・β 掃引・3 点 Pareto 曲線は下記 Table 2–4 に示す。

### 3.1 Gate 3A：2D セッション和集合検索の厳密な二重支配

25 セッション同名エンティティ弁別（17,173 トークン, n=12 ）に加え、要約に含まれない 6 桁 PIN をセッション 1 に埋め込み、 Stage-1 が意図的に別セッションを選ぶ敵対対照（n=10 ）を検証した（Table 2）。Flat RPER は弁別で 0.0% 、Pure 2D-Only は要 約外 PIN で 0.0% に沈む一方、2D Union Dual-Path のみが両方 100.0% を達成した。 理論的にも、この 0%→100% の跳躍は 3 点共有結合 (Query, Session, Fact) の幾何的障壁に対応する：OpenAI (2026) [11]（Theorem 1.1・Corollary 1.2）の平面テンソ ル容量下界によれば、3 点共有インデックスを 2 点間カット（Flat 検索）で近似する限り、ユークリッド近似誤差下でも不可避な 3/2 容量障壁が残るため、セッション頂点の明示的因子分解が不可欠となる。

Table 2. Gate 3A 二重支配の実測：2D Union のみが曖昧性解消と要約外逐語記憶を両立する。

検索方式 (Qwen2.5-3B-Instruct) 25 セッション弁別 (n=12, 95% CI) 要約外 Verbatim PIN (n=10, 95% CI)

Window-512 (No External Memory) 0.0% (0/12) [0.0, 24.2] 0.0% (0/10) [0.0, 27.8]

Flat RPER (k=16, Paper 2 Baseline) 0.0% (0/12) [0.0, 24.2] 100.0% (10/10) [72.2, 100.0]

Pure 2D-Only (k1=12, k2=0) 100.0% (12/12) [75.8, 100.0] 0.0% (0/10) [0.0, 27.8]

2D PHOTON Union (k1=12 ∪ k2=4, −2.0 bias) 100.0% (12/12) [75.8, 100.0] 100.0% (10/10) [72.2, 100.0]

### 3.2 Gate 3B：Joint-Softmax 2-Bit β スイートスポット（β ∈ [1.0, 2.0]）

β ∈ {1.0, 2.0, 3.0, 4.0, 6.0} （n=6 ）の掃引により、β ∈ [1.0, 2.0] で S10 上書き・S30 自動巻き戻し・誤検出自動救出が いずれも 100.0%（6/6, CI [61.0%, 100.0%]）、硬撤回漏洩 0.0% を同時達成し、β ≥ 3.0 で自動救出のみ 0.0% へ急落する厳 密な相境界を確認した（Table 3）。

Table 3. Gate 3B β 掃引結果：β ∈ [1.0, 2.0] のスイートスポットと β ≥ 3.0 での相転移。

Joint-Softmax 2-Bit 設定 (n=6) S10 上書き S30 巻き戻し 誤検出自動救出 硬撤回漏洩

Joint-Softmax 2-Bit (β = 1.0) 100.0% (6/6) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 2.0) 100.0% (6/6) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 3.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 4.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

Joint-Softmax 2-Bit (β = 6.0) 100.0% (6/6) 100.0% (6/6) 0.0% (0/6) 0.0% (0/6)

| クン, | n=12 |
| --- | --- |
| n=10 | ）を |

### 3.3 Gate 3C-v0.3：最小層深度則と Expressivity–OOD Pareto 壁

下位 32/36 層を完全凍結したまま、k=1 （lm_head のみ）と上位 k=4 層（lr=3e-4 / lr=2e-3 ）をゼロプロンプト 30 問で比較 した（Table 4）。k=1 （0% / 20%）から k=4 への拡張で 96.7%–100.0% のゼロプロンプト人格＆価値改訂・脱着差分 0.0 へ劇 的に相転移し、lr=3e-4 では lr=2e-3 比で OOD PPL 増分を 2.59–3.02 緩和しつつ GSM8K 非劣化（13.3% → 33.3% / 13.3% ） を両立した。なお WikiText-2 自由散文に対する +4.66〜+4.89 の PPL シフトは強いスタイル制約に本質的な Expressivity– OOD Pareto トレードオフであり、無劣化とは主張しない。

Table 4. Gate 3C-v0.3 最小層深度則および 3 点 Expressivity–OOD Pareto 曲線。

条件（スタイルプロンプト 0 トークン, n=30） Style-1 簡潔 Style-2 番号 OOD PPL (Δ) GSM8K (n=30) 脱着差分

Frozen Base P0 (a1=0, a2=0) 0.0% 20.0% 11.06 (0.00) 13.3%† (53.3%‡) —

k=1 (lm_head only, v0.1) — Mod 1 / Mod 2 0.0% / 0.0% 26.7% / 20.0% +0.33 / +0.34 53.3% / 63.3%‡ 0.0

k=4 (layers[-4:], lr=3e-4) — Mod 1 (Concise) 96.7% (29/30) 0.0% 15.95 (+4.89) 33.3%† (+20.0 pp) 0.0

k=4 (layers[-4:], lr=3e-4) — Mod 2 (Numbered) 0.0% 100.0% (30/30) 15.72 (+4.66) 13.3%† (0.0 pp) 0.0

k=4 (layers[-4:], lr=2e-3) — Mod 1 (Concise) 100.0% (30/30) 0.0% 18.98 (+7.91) 3.3%† (−10.0 pp) 0.0

k=4 (layers[-4:], lr=2e-3) — Mod 2 (Numbered) 0.0% 100.0% (30/30) 18.31 (+7.25) 20.0%† (+6.7 pp) 0.0

† max_new=180 での評価（Base = 13.3%）。Mod 1（lr=3e-4 ）の 33.3%（+20.0 pp）は簡潔化により 180 トークン内の CoT 完結率が向上したためであり、過度な

lr=2e-3 では CoT が途中切断され 3.3% へ低下する。‡v0.1 k=1 ベースラインは max_new=256 （Base = 53.3%）。

## 4. 限界と結論

v0.3 の明確な範囲と限界：(1) 単一モデル（Qwen2.5-3B-Instruct ）かつ小標本（Gate 3A n=12/10 , Gate 3B n=6 , Gate 3C n=30 ）の実測で

あり、多系列および 100k+ トークン対話への拡張は次段階課題である。(2) 上位 k=4 層ゼロプロンプト人格は lr=3e-4 でも WikiText-2 に対し +4.66〜

+4.89 PPL の Expressivity–OOD Pareto シフトを伴う。(3) Lean 定理 P3-1..P3-4 は構造不変量のみを保証する。

結論：本 v0.3 稿は、2D 和集合検索の厳密な二重支配（100%/100%）、2-Bit Soft-Supersede の同時達成帯 β ∈ [1.0, 2.0] 、お よび上位 k=4 層での可逆ゼロプロンプト人格の相転移（96.7–100%, 脱着差分 0.0）と Expressivity–OOD Pareto 曲線を一貫して 実証した。

## References

1. Altena, Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion (v0.8), Zenodo Concept DOI: 10.5281/zenodo.25126887, 2026. 2. Altena, Revocable Persistent External Recall (RPER): 1-Bit Exact Unlearning and Constant-VRAM Recall for Frozen Language Models, Zenodo Concept DOI: 10.5281/zenodo.25142881, 2026. 3. J. Y. Huang et al., Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287). 4. P. Alchourrón, P. Gärdenfors, and D. Makinson, On the Logic of Theory Change: Partial Meet Contraction and Revision Functions (AGM), J. Symbolic Logic, 1985.

5. E. J. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022. 6. P. Maini et al., TOFU: A Task of Fictitious Unlearning for LLMs, COLM 2024. 7. M. Shapiro et al., Conflict-Free Replicated Data Types (CRDTs), SSS 2011. 8. C. Packer et al., MemGPT: Towards LLMs as Operating Systems, 2023. 9. Preprint, From Recall to Forgetting (Memora), arXiv:2604.20006, 2026. 10. Preprint, Out-of-Window External Memory & Decoupled-QK Recall, Zenodo DOI: 10.5281/zenodo.25119924, 2026. 11. OpenAI, Arithmetic tensor geometry, OpenAI Math Release preprint (OAI:Arithmetic-tensor-geometry-December-11-2026), Dec. 2026.

| k=1 |  |
| --- | --- |
|  | k=4 |

| n=12/10 |  | n=6 |
| --- | --- | --- |
|  | lr=3e-4 |  |
