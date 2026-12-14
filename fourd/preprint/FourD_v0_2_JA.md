---
title: "FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer"
topic: "fourd"
version: "v0.2"
lang: "ja"
pdf: "FourD_v0_2_JA.pdf"
lean: "../lean/FourD_Unified_Proofs.lean"
lean_theorems: [prime_factor_eq_of_coprime, primePowerProd_eq_imp_exps_eq, complex_normSq_nonneg, complex_mul_normSq, complex_unit_rotation_isometry, complex_damped_contraction, complex_add_comm, complex_mul_zero, complex_one_mul, complex_mul_assoc, complex_mul_add_left, ssmParallelAux_shift]
keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, 2d-rper, cuda, rust, lean4]
---

# FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer

プレプリント v0.2 · Pure-Rust + CUDA sm_89 実装・H=8–64 共鳴スケーリング・5 言語編集再同期 ＆ Lean 4.36.0 形式証明

Altena-Works Research · 2026 年 12 月 · コード・形式証明：`Altena-Works/research/fourd`

## 概要（Abstract）

標準的な Transformer が抱える (1) 静的 BPE トークナイザの途中編集崩壊・多言語格差、(2) *O*(*T*) KV キャッシュ肥大化、(3) ブロック単位撤回の欠如、(4) 未見ドメインでのプロンプト・アダプタ制御劣化、という 4 課題を単一設計で統合解決する **FourD（v0.2）**を提示する。FourD は **(i)** 非可換 SU(2) 単位四元数＋MeanPool による語彙ゼロ内容定義バイトパッチ符号化、**(ii)** **Sub-Nyquist 素数対数周波数**（ω_*h*=0.15 ln *p_h*、素因数分解の一意性と Gelfond–Schneider 定理により無条件 mod 2π 非共鳴）の *O*(1) 複素再帰、**(iii)** 2-bit 出所管理付き 2D-RPER 疎グローバル検索、**(iv)** 8 KB 内部表現ゲート付き Nullspace LoRA 可逆制御を統合する。WikiText-2 全量 3-seed ゼロから学習比較（同一 dropout 0.15・899 B/sample）で、**58.537M FourD** はより大きい **59.162M TF+BPE-4k** および **67.027M TF+BPE-16k** を Iso-Bytes（**−0.3245 / −0.3339 BPB**、シード標準偏差 5.9× 小）と Iso-Clock 90 秒（**−0.1262 / −0.1353 BPB**）で圧倒し、V=16384 の未見 Python 崩壊（7.78 vs 6.22 BPB）も回避した。v0.2 の拡張として、(a) *H*∈{8,16,32,64} 全域で Prime-Log は正の FP32/FP64 Diophantine ギャップ（0.0167→0.00106 rad）を維持し（RoPE は全 *H* で 0.0000、線形等間隔は最大干渉 1.0000）、純位相連想想起で RoPE 比 **9.0×（K=64）/ 56.1×（K=128）**を達成、(b) 5 言語・記法（英語・日本語 UTF-8・Python・Rust・LaTeX 数式）で 1 バイト途中挿入後の E-CPBC 再同期率 **平均 99.84%**（日本語・Rust は 100.00%）を実証、(c) Lean 4.36.0 証明を **5 定理群**（`0 sorry`・Mathlib ゼロ）へ拡張した。

## 1. 統合アーキテクチャと v0.2 の拡張


FourD は (1) E-CPBC + Hybrid SU(2) バイト符号化（語彙ゼロ）、(2) *O*(1) 状態 Sub-Nyquist 素数対数複素再帰（ω_*h*=0.15 ln *p_h*）、(3) 2-bit 出所管理付き 2D-RPER 疎検索（GPU 固定 1,056 トークン）、(4) Prompt-0 可逆制御（36 層脱着誤差 `0.00000000`）を統合する。さらに姉妹研究（`local-intervention-4d v0.2`）において、凍結 *O*(1) 状態 Prime-Log FourD 基盤上で二軸反実仮想局所ゲートがネイティブに動作すること（対 H1 +23.14 pp・0.743× 費用、閉ループ 4 ターン生存 94.78% vs 7.53%）も実証された。
**図 1.** FourD 統合アーキテクチャ（E-CPBC SU(2) バイト符号化・*O*(1) 素数対数複素 SSM・2D-RPER 128k 疎検索・Prompt-0 可逆制御）。


## 2. Lean 4.36.0 形式検証（5 定理群・0 sorry・Mathlib ゼロ）


*証明範囲の明記：*5 定理群はすべて離散 `Nat`/`Int` 代数モデル上で検証されており、FP32 丸め誤差および Gelfond–Schneider の超越数論ステップはカーネル外（数値検証・外部定理引用）である。
**表 1.** `FourD_Unified_Proofs.lean`（v0.2）の機械検証済み 5 定理群（Lean 4.36.0・0 sorry・0 警告）。


| 定理 | Lean 識別子 | 証明済み不変量 |
| --- | --- | --- |
| Thm 1 | `primePowerProd_eq_imp_exps_eq` | 任意有限リストの互いに素な素数べき積の一意性（{α ln *p_h*} の **Q**-線形独立性の代数的核心）。 |
| Thm 2 | `complex_mul_normSq`, `complex_damped_contraction`, `complex_ssm_recurrent_eq_parallel` | ノルム乗法性、減衰縮小性（\|*w*\|^2≤1）、*O*(1) 単ステップ再帰とべき級数展開 ∑ *a^ku_k* の代数同値性。 |
| Thm 3 | `rper_coord_envelope_sound`, `rper_union_mem`, `rper_revocation_zero_leak` | 座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（`prov=2`）の寄与恒等ゼロ。 |
| Thm 4 | `nullspace_lora_exact_detach_*`, `nullspace_orthogonality_zero_proj` | `active=false` / `gate=0` での厳密復帰、および保護部分空間 *U_r* への射影ゼロ。 |
| Thm 5 (v0.2) | `o1_state_footprint_invariant`, `o1_state_strictly_below_kv_from_threshold` | FourD の *O*(1) 再帰状態量 *S*（軽量 *O*(*T*/*B*) RPER メタデータは別計上）の系列長不変性と交差長以降の *O*(*T*) KV キャッシュに対する厳密優位。 |



## 3. 3-Seed ゼロから学習比較（Colab NVIDIA L4）

**表 2.** WikiText-2 全量 3-Seed 厳密比較（平均 ± 標準偏差、BPB は低いほど優秀；*TF+BPE-16k は 87.9 秒 ≤ 90 秒で 1,000 ステップ完了のため Iso-Bytes と Iso-Clock 90s が一致）。


| モデル | Params | Iso-Bytes EN 1× | Iso-Bytes EN 4× | Unseen Python | Iso-Clock 90s 1× | Iso-Clock 90s 4× |
| --- | --- | --- | --- | --- | --- | --- |
| TF+BPE (V=4096, 3 seeds) | 59.162M | 2.3580 ± 0.0373 | 2.3627 ± 0.0347 | 6.2957 ± 0.3630 | 2.3469 ± 0.0360 | 2.3523 ± 0.0375 |
| TF+BPE (V=16384, seed 42*) | 67.027M | 2.3317 | 2.3211 | 7.7839 | 2.3317 | 2.3211 |
| FourD SubNyq-Prime (3 seeds) | 58.537M | 2.0335 ± 0.0063 | 2.0288 ± 0.0065 | 6.2187 ± 0.2876 | 2.2208 ± 0.0052 | 2.2169 ± 0.0056 |
| *TF+BPE-4k 比（平均差）* | *−0.625M* | **−0.3245** | **−0.3339** | *−0.0770（分散内互角）* | **−0.1262** | **−0.1353** |


**図 2.** 3-Seed 検証 BPB（平均 ± 標準偏差）、FP32 低次共鳴ギャップ（51.9×）、および未見 Python OOD 比較。


## 4. 共鳴スケーリング（H=8..64）・複素連想想起・5 言語編集再同期（v0.2）


*H*∈{8,16,32,64} での FP32/FP64 低次 Diophantine ギャップ（||*n*||_1≤4）において、Prime-Log は全域で正の分離（`0.016684 → 0.006251 → 0.002381 → 0.001064 rad`）を維持する一方、RoPE 幾何周波数は全 *H* で `0.000000 rad` へ崩壊し、純位相連想想起でも Prime-Log は RoPE 比 **9.0×（K=64: 56.25% vs 6.25%）**・**56.1×（K=128: 43.75% vs 0.78%）**を達成した。*誠実な注記：*一様線形周波数はランダム位置平均想起で Prime-Log をわずかに上回る（60.94% / 45.31%）ものの、最悪ケースで厳密な干渉係数 **1.0000**（*H*=8, 64 でギャップ 0.0）のエイリアシング崩壊を起こすのに対し、Prime-Log は最悪ケース共鳴を無条件排除する（最大干渉 0.9061 / 0.8849）。また 5 言語・記法（4.3–5.5 KB 文書、25% 地点への 1 バイト挿入）で、語彙ゼロ E-CPBC は **平均 99.84%** の編集後再同期（日本語 UTF-8 **100.00%**・Rust **100.00%**・英語 **99.78%**・Python **99.78%**・LaTeX 数式 **99.62%**）を達成した。
**図 4.** 左：純位相複素連想想起（*K*=64@4k, *K*=128@16k）と *H*=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC の 5 言語・記法 1 バイト途中挿入後の再同期率（99.62%–100.00%）。


## 5. Pure-Rust + CUDA sm_89 実測ベンチマーク

**表 3.** Pure-Rust + CUDA `sm_89` 検証（RTX 4080・Python ゼロ；80.2×/108.4× は系列混合・記憶パス単体、共通 FFN GEMM 除外）。


| CUDA カーネル / コンポーネント | パリティ・不変量検証 | 実測性能（RTX 4080 sm_89） |
| --- | --- | --- |
| `ecpbc_su2.cu`（バイト符号化） | 単位四元数誤差 `3.58e-7`／途中編集再同期 **98.3%** | **5.70 GB/s**（6.7 μs/文書） |
| `complex_prime_ssm.cu`（SSM） | *O*(1) 再帰対並列二次 FP64 誤差 `2.09e-8` | **160.0 KB/層**（厳密 *O*(1)）／**8.1–9.5 μs/層**（8 層 68.7 μs） |
| `rper_2d_envelope.cu`（2D-RPER） | 包絡線誤差 `1.02e-7`／撤回ブロック #42 = `-1.0e30` | 128k で **244.8 μs** vs 26,532.3 μs（**108.4× 高速**；4k で 2.53×） |
| **統合 E2E 混合＋記憶パス** | 4 カーネル結合／脱着誤差 `0.00000000` | **324.0 μs/step**（表 3 基準比 **81.9×**；E2E 基準 25,987 μs 比 80.2×） |
| `nullspace_gated_lora.cu`（制御） | 36 層 Qwen2.5-3B フルモデル脱着 `0.00000000` | **86.8 tok/s**（Base 74.8 tok/s；ブースト変動内で実質オーバーヘッド無誤差） |


**図 3.** Pure-Rust + CUDA `sm_89` 単一バッチ遅延推移（4k–128k）および 128k 構成要素内訳（系列混合・記憶パス単体、FFN GEMM 除外）。


## 6. 誠実な限界と結論


**限界：**(1) ゼロから学習比較は 58.5M・10.94 MB 規模であり、数十億規模・多言語混在事前学習は今後の課題である。(2) 純位相想起は学習射影を除いた周波数分離単体の評価であり、一様線形が平均想起で僅差上回る一方、最悪ケース共鳴崩壊を起こすトレードオフを誠実に示した。(3) 80.2×/108.4× は系列混合・記憶パス単体の比較である。以上により FourD v0.2 は、より少ないパラメータ数でのサンプル・壁時計優位、*H*=8..64 無条件非共鳴、5 言語 99.84% 再同期、および 5 定理群の Lean 4.36.0 形式保証を実証した。

## 参考文献


[1] A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.   [2] T. Dao and A. Gu, *Mamba-2*, ICML 2024.   [3] S. Yang et al., *Gated Delta Networks*, ICLR 2025.   [4] A. Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871, 2024.

[5] J. Tang et al., *Quest*, ICML 2024.   [6] G. Xiao et al., *StreamingLLM*, ICLR 2024.   [7] A. Baker, *Linear Forms in the Logarithms of Algebraic Numbers*, Mathematika 1966.   [8] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
