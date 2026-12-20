---
title: "FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer"
topic: "fourd"
version: "v0.3"
lang: "ja"
pdf: "FourD_v0_3_JA.pdf"
lean: "../lean/FourD_Unified_Proofs.lean"
lean_theorems: [prime_factor_eq_of_coprime, primePowerProd_eq_imp_exps_eq, complex_normSq_nonneg, complex_mul_normSq, complex_unit_rotation_isometry, complex_damped_contraction, complex_add_comm, complex_mul_zero, complex_one_mul, complex_mul_assoc, complex_mul_add_left, ssmParallelAux_shift, complex_ssm_recurrent_eq_parallel, rper_coord_envelope_sound, rper_union_mem, rper_revocation_zero_leak, nullspace_lora_exact_detach_inactive, nullspace_lora_exact_detach_zero_gate, dotInt_scale_right, nullspace_orthogonality_zero_proj, o1_state_footprint_invariant, o1_state_strictly_below_kv_from_threshold, complex_add_normSq_le_two_sum, complex_stateflow_damped_bound]
keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, complex-wy-spec, gauge-manifold, stateflow, 2d-rper, cuda, rust, lean4]
---

# FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer

プレプリント v0.3 · Pure-Rust + CUDA sm_89・無損失 Complex-WY-Spec・Gauge-Manifold G=4・H=8–64 共鳴 ＆ Lean 4.36.0（6 定理群）

Altena-Works Research · 2026 年 12 月 · コード・形式証明：`Altena-Works/research/fourd`

## 概要（Abstract）

トークナイザ不要・*O*(1) 状態ポスト Transformer **FourD（v0.3）**を提示する。FourD は (i) E-CPBC + 非可換 SU(2) バイトパッチ符号化、(ii) Sub-Nyquist 素数対数複素再帰（ω_*h*=0.15 ln *p_h*、無条件 mod 2π 非共鳴）、(iii) 2-bit 出所管理付き 2D-RPER 疎検索、(iv) Prompt-0 可逆制御を統合する。WikiText-2 全量 3-seed 学習で **58.537M FourD** は **59.162M TF+BPE-4k**・**67.027M TF+BPE-16k** を Iso-Bytes（**−0.3245 / −0.3339 BPB**）および Iso-Clock 90 秒（**−0.1262 / −0.1353 BPB**）で圧倒し、*H*=8..64 共鳴スケーリング（RoPE 比 **9.0×/56.1×** 純位相想起）・5 言語 E-CPBC 編集再同期（平均 **99.84%**）を実証した。**v0.3 新規拡張（Pure-Rust CPU 単体・GPU 不使用）：**(a) 無損失 4 トークン自己ドラフト検証 **Complex-WY-Spec** で **FP64 誤差 0.000e0**（argmax 不一致 0）・重み読込み **4.0× 償却**・CPU **1.99× 高速化**（363.84→182.77 μs）、(b) 16 層 **Gauge-Manifold（*G*=4）**で **3.16× 重み圧縮**（16.00→5.06 MB）と 1k–128k 厳密平坦 *O*(1) 遅延（1.777→1.769 μs・状態増分 **0 B**）、(c) Y 軸記憶の RPER K/V オフロード対原文再計算トレードオフ整理、および (d) Lean 4.36.0 **6 定理群**（厳密因果層間 `StateFlow` エネルギー有界性を追加・`0 sorry`・Mathlib ゼロ）を検証した。

## 1. 統合アーキテクチャ ＆ Lean 4.36.0 形式検証（6 定理群・0 sorry）


姉妹研究（`local-intervention-4d v0.3`）において、凍結 *O*(1) 状態 Prime-Log FourD 基盤上で反実仮想局所ゲート（対 H1 +23.14 pp・0.743× 費用、閉ループ 4 ターン 94.78% vs 7.53%、Cross-Persona 誤適用 0.00%）がネイティブ動作することも実証済である。全 6 定理群は離散 `Nat`/`Int` モデル上でスタンドアロン Lean 4.36.0 検証済：
**表 1.** `FourD_Unified_Proofs.lean`（v0.3）の機械検証済み 6 定理群（0 sorry・0 警告・Mathlib ゼロ）。


| 定理 | Lean 識別子 | 証明済み不変量 |
| --- | --- | --- |
| Thm 1 | `primePowerProd_eq_imp_exps_eq` | 任意有限リストの互いに素な素数べき積の一意性（{α ln *p_h*} の **Q**-線形独立性の代数的核心）。 |
| Thm 2 | `complex_mul_normSq`, `complex_damped_contraction`, `complex_ssm_recurrent_eq_parallel` | ノルム乗法性、減衰縮小性（\|*w*\|^2≤1）、*O*(1) 単ステップ再帰とべき級数展開の代数同値性。 |
| Thm 3 | `rper_coord_envelope_sound`, `rper_union_mem`, `rper_revocation_zero_leak` | 座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（`prov=2`）の寄与恒等ゼロ。 |
| Thm 4 | `nullspace_lora_exact_detach_*`, `nullspace_orthogonality_zero_proj` | `active=false` / `gate=0` での厳密復帰、および保護部分空間 *U_r* への射影ゼロ。 |
| Thm 5 | `o1_state_footprint_invariant`, `o1_state_strictly_below_kv_from_threshold` | FourD の *O*(1) 再帰状態量 *S*（軽量 *O*(*T*/*B*) RPER メタデータ別計上）の系列長不変性と KV 優位。 |
| Thm 6 (v0.3) | `complex_add_normSq_le_two_sum`, `complex_stateflow_damped_bound` | 厳密因果 1 パス層間 `StateFlow` 輸送 *S̃*=*wS*_curr+*gS*_prev（\|*w*\|^2,\|*g*\|^2≤1）の無条件エネルギー有界性 \|*S̃*\|^2≤2\|*S*_curr\|^2+2\|*S*_prev\|^2。 |



## 2. 3-Seed 学習比較・共鳴スケーリング・5 言語編集再同期

**表 2.** WikiText-2 全量 3-Seed 厳密比較（平均 ± 標準偏差、BPB；*TF+BPE-16k は 87.9 秒 ≤ 90 秒完了のため Iso-Bytes と Iso-Clock 90s が一致）。


| モデル | Params | Iso-Bytes EN 1× | Iso-Bytes EN 4× | Unseen Python | Iso-Clock 90s 1× | Iso-Clock 90s 4× |
| --- | --- | --- | --- | --- | --- | --- |
| TF+BPE (V=4096, 3 seeds) | 59.162M | 2.3580 ± 0.0373 | 2.3627 ± 0.0347 | 6.2957 ± 0.3630 | 2.3469 ± 0.0360 | 2.3523 ± 0.0375 |
| TF+BPE (V=16384, seed 42*) | 67.027M | 2.3317 | 2.3211 | 7.7839 | 2.3317 | 2.3211 |
| FourD SubNyq-Prime (3 seeds) | 58.537M | 2.0335 ± 0.0063 | 2.0288 ± 0.0065 | 6.2187 ± 0.2876 | 2.2208 ± 0.0052 | 2.2169 ± 0.0056 |
| *TF+BPE-4k 比（平均差）* | *−0.625M* | **−0.3245** | **−0.3339** | *−0.0770（分散内互角）* | **−0.1262** | **−0.1353** |



*H*=8..64 で Prime-Log は正の FP32/FP64 ギャップ（0.016684→0.001064 rad）を維持し純位相連想想起で RoPE 比 **9.0×/56.1×**（一様線形は平均僅差上回るが最悪干渉 1.0000 崩壊）。語彙ゼロ E-CPBC の 5 言語 1 バイト途中挿入再同期率は平均 **99.84%**（日本語・Rust 100.00%）。
**図 1.** 左：純位相複素連想想起と *H*=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC 5 言語 1 バイト途中挿入再同期率（99.62%–100.00%）。


## 3. Pure-Rust CPU 効率：Complex-WY-Spec・Gauge-Manifold・Y 軸記憶対比（v0.3）


Pure-Rust CPU 単体（`rustc -O`・外部クレート・GPU ゼロ、`bench_fourd_v03_cpu.rs`）：(1) **無損失 Complex-WY-Spec（4 トークン検証）**は 1 回の重み読込みで 4 ドラフトを *O*(1) 複素再帰へ一括通し、**`0.000e0` FP64 誤差**・argmax 不一致 **0**・重み読込み **4.0× 償却**・CPU **1.99× 高速化**（363.84→182.77 μs）を実証。(2) **Gauge-Manifold（16 層・*G*=4・*D*=512・*R*=16）**は重みを **3.16× 圧縮**（16.00→5.06 MB；16 MB が L3 内に収まる本幅では計算比 1.476 vs 1.404 ms [+5.1%] で、L3 超過規模で帯域高速化へ直結）しつつ、Prime-Log *O*(1) 状態ステップは 1k–128k で厳密平坦（`1.777→1.769 μs`・状態増分 **0 B**）を維持した。
**図 2.** Pure-Rust CPU 実測：左＝無損失 4 トークン `Complex-WY-Spec`（1.99×・0.0 誤差）と `Gauge-Manifold G=4`（3.16× 圧縮）。右＝1k–128k で厳密平坦な *O*(1) 複素 SSM 遅延（状態増分 0 B）。

**表 3.** 128k 文脈での Y 軸記憶設計トレードオフ（RPER K/V オフロード対原文再計算）および RTX 4080 Pure-Rust + CUDA `sm_89` 参照値（系列混合・記憶パス単体、共通 FFN GEMM 除外）。


| サブシステム／設計選択 | メモリ・帯域プロファイル | 撤回・パリティ・実測遅延 |
| --- | --- | --- |
| **Y 軸案 A：RPER K/V オフロード** | Host RAM ~4.0 GB + GPU 包絡線 ~8.0 MB（128k） | *O*(1) 2-bit 遮断（`−∞`）・再計算 0；**244.8 μs**@128k（Full Attn 比 108.4×） |
| **Y 軸案 B：原文のみ保持・再計算** | 生 UTF-8 原文 ~0.5 MB（Host KV RAM ゼロ） | 検索文書毎 *O*(*M*) 再計算；原文削除のみで即時撤回（超省メモリ端末向け） |
| **RTX 4080 統合 E2E 混合＋記憶パス** | 160.0 KB/層 *O*(1) SSM + 1,056-tok 2D-RPER | **324.0 μs/step**（25,987 μs 基準比 80.2×）；36 層脱着 **0.00000000**；E-CPBC **5.70 GB/s** |



## 4. 誠実な限界と結論


**限界：**(1) GPU ゼロから学習は 58.5M・10.94 MB 規模であり、数十億規模多言語学習および *O*(log *n_c*) 並列複素スキャンによる訓練壁時計逆転は次回 GPU 工程の課題である。(2) *D*=512 の `Gauge-Manifold G=4` は密重み 16 MB が L3 内に収まるため主利点は 3.16× 圧縮（+5.1% 計算時間）であり、L3 超過幅で帯域高速化が顕在化する。(3) 80.2×/108.4× は系列混合・記憶パス単体の計測である。以上により FourD v0.3 は 3-seed 優位、*H*=8..64 非共鳴、5 言語 99.84% 再同期、無損失 0.0 誤差 `Complex-WY-Spec`、3.16× `Gauge-Manifold` 圧縮、および Lean 4.36.0 6 定理群を統合実証した。

## 参考文献


[1] A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.   [2] T. Dao and A. Gu, *Mamba-2*, ICML 2024.   [3] S. Yang et al., *Gated Delta Networks*, ICLR 2025.   [4] A. Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871, 2024.

[5] J. Tang et al., *Quest*, ICML 2024.   [6] G. Xiao et al., *StreamingLLM*, ICLR 2024.   [7] A. Baker, *Linear Forms in the Logarithms of Algebraic Numbers*, Mathematika 1966.   [8] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
