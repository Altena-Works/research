---
title: "FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer"
topic: "fourd"
version: "v0.4"
lang: "ja"
pdf: "FourD_v0_4_JA.pdf"
lean: "../lean/FourD_Unified_Proofs.lean"
lean_theorems: [mul_left_cancel_pos, prime_factor_eq_of_coprime, primePowerProd_eq_imp_exps_eq, int_sq_nonneg, complex_normSq_nonneg, complex_mul_normSq, complex_unit_rotation_isometry, complex_damped_contraction, complex_add_comm, complex_mul_zero, complex_one_mul, complex_mul_assoc, complex_mul_add_left, ssmParallelAux_shift, complex_ssm_recurrent_eq_parallel, rper_coord_envelope_sound, rper_union_mem, rper_revocation_zero_leak, nullspace_lora_exact_detach_inactive, nullspace_lora_exact_detach_zero_gate, dotInt_scale_right, nullspace_orthogonality_zero_proj, o1_state_footprint_invariant, o1_state_strictly_below_kv_from_threshold, complex_add_normSq_le_two_sum, complex_stateflow_damped_bound, complex_givens_unitary_identity, complex_givens_step_nonexpansive, complex_givens_L_layer_lyapunov, complex_stateflow_convex_bound, complex_stateflow_convex_L_layer, gauge_manifold_compression_criterion, complex_wy_spec_breakeven_iff, committedLen4_eq_prefix_sum, specPrefixAccepted4_homogeneous, complex_wy_spec_overhead_breakeven_iff, complex_wy_spec_overhead_ceiling, complex_givens_scaled_energy_product, complex_givens_scaled_L_layer_lyapunov, complex_givens_scaled_L_layer_unitary_eq, complex_stateflow_scaled_convex_L_layer]
keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, unitary-givens, lyapunov-stability, complex-wy-spec, gauge-manifold, stateflow, 2d-rper, cuda, rust, lean4]
---

# FourD：Sub-Nyquist 素数対数複素再帰・2D ページ検索・Prompt-0 可逆制御を統合したトークナイザ不要 O(1) 状態ポスト Transformer

  
プレプリント v0.4 · 任意深さ Givens StateFlow・Gauge-Manifold 精度境界・Complex-WY-Spec 接頭辞法則 ＆ Lean 4.36.0（7 定理群・41 定理）

Altena-Works Research · 2026 年 12 月 · コード・形式証明：`Altena-Works/research/fourd`

## 概要（Abstract）

トークナイザ不要・*O*(1) 状態ポスト Transformer **FourD（v0.4）**を提示する。FourD は (i) E-CPBC + 非可換 SU(2) バイトパッチ符号化、(ii) Sub-Nyquist 素数対数複素再帰（ω_*h*=0.15 ln *p_h*、無条件 mod 2π 非共鳴）、(iii) 2-bit 出所管理付き 2D-RPER 疎検索、(iv) Prompt-0 可逆制御を統合する。WikiText-2 全量 3-seed 学習で **58.537M FourD** は **59.162M TF+BPE-4k**・**67.027M TF+BPE-16k** を Iso-Bytes（**−0.3245 / −0.3339 BPB**）および Iso-Clock 90 秒（**−0.1262 / −0.1353 BPB**）で圧倒し、Pure-Rust + CUDA `sm_89` で **324.0 μs/step**（128k 混合＋記憶パス 80.2×）、Pure-Rust CPU 無損失 4 トークン **Complex-WY-Spec** で **FP64 誤差 0.000e0**・**1.99× 高速化**（363.84→182.77 μs）を達成した。**v0.4 新規拡張（深層安定性と圧縮精度境界の完全閉包）：**(a) v0.3 定理 6 の多層累積発散（シフトレジスタ Fibonacci *F*_66^2=**10^26.89**・入力重複 4^64=**10^38.53** 上界）を解消し、正の層別分母 *q_ℓ* を通分した**有理複素ゲイン任意深さ *L* StateFlow**を独立 Lean 4.36.0（**7 定理群・全 41 公開定理・0 sorry**・Mathlib ゼロ）で機械証明した：**2 チャネル Givens**（|*W*|^2+|*G*|^2=*q*^2 で厳密ユニタリ・64 層 FP64 ドリフト **3.77e-15**；≤*q*^2 で縮小スケール・ユニタリ）および**スカラー凸縮小**（2(|*W*|^2+|*G*|^2)≤*q*^2、64 層で現チャネルエネルギー **0.236**・非増加最大レジスタ包絡線 *M*_64=**0.241**）；(b) **Gauge-Manifold *G*=4**（群平均基底＋打切り SVD 残差）の合成冪乗則スペクトル監査（*D*∈{256,512,1024}）により、*D*=512, *R*=16 の標本群は混合係数 *ρ*∈{0.00, 0.60} で 15% 基準に**不合格**（**36.26%** / **22.93%**）、*ρ*∈{0.85, 0.95} で**合格**（**14.04%**・正規化 KL=**0.0100**；**8.11%**・正規化 KL=**0.0033**）となる境界を実証した；(c) **Complex-WY-Spec** の一般条件付き接頭辞法則 *E*[*m*]=1+*q*_1+*q*_1*q*_2+*q*_1*q*_2*q*_3 とオーバヘッド上限を Lean 証明し（均質・無負荷特化 **`p*(d=0) = 0.5468`**、上限 **`d ≥ 181.07 μs`**、同一周辺採択率 *p*=0.50 で 0.75×–1.24× へ逆転する依存反例を実証）、三角ラグ分布による純位相 SNR 監査（*T*=512, *K*=64）で標準 RoPE 対比 **1.80×→6.65×** の利得を確認する一方、端点一致幾何対照群が Prime-Log を上回る（**0.994×→0.563×**）周波数配分依存性を明らかにした。

## 1. 統合アーキテクチャ ＆ Lean 4.36.0 形式検証（7 定理群・41 定理・0 sorry）

姉妹研究（`local-intervention-4d v0.3`）で凍結 *O*(1) 状態 Prime-Log FourD 基盤上の反実仮想局所ゲート（対反射ハーネス +23.14 pp・0.743× 費用、閉ループ 4 ターン 94.78% vs 7.53%、Cross-Persona 誤適用 0.00%）が実証済である。**v0.4 における有理複素ゲイン任意深さ StateFlow 安定化（定理 7）：**v0.3 定理 6 の単ステップ評価は *L* 層累積でシフトレジスタ Fibonacci *F*_66^2=10^26.89 および入力重複 4^64=10^38.53 上界へ発散する。無通分ガウス整数（|*w*|^2,|*g*|^2∈**N**）では非自明な分数混合が排除されるため、v0.4 では正の層別分母 *q_ℓ*≥1（累積積 *P_L*=∏*q_ℓ*）を通分した**有理複素ゲイン** *w_ℓ*=*W_ℓ*/*q_ℓ*, *g_ℓ*=*G_ℓ*/*q_ℓ* 上で任意有限層スタックを機械証明した：(1) **2 チャネル Givens** は正確な積恒等式 |*A_L*|^2+|*B_L*|^2=(∏(|*W_ℓ*|^2+|*G_ℓ*|^2))(|*A*_0|^2+|*B*_0|^2) を満たし（=*q_ℓ*^2 で厳密ユニタリ、≤*q_ℓ*^2 で縮小スケール・ユニタリ）、(2) **スカラー凸縮小** (*A*',*B*')=(*W_ℓA*+*G_ℓB*, *q_ℓA*) は 2(|*W_ℓ*|^2+|*G_ℓ*|^2)≤*q_ℓ*^2 の下で最大レジスタ包絡線 |*A_L*|^2,|*B_L*|^2≤*P_L*^2*E* を保持する（実複素ゲイン一般への拡張は連続性による形式証明外の帰結、FP64 丸め安定性は第 4 節で実証）。全 **7 定理群（41 公開定理・828 行）**は独立 Lean 4.36.0 検証済（Mathlib ゼロ・`0 sorry`・0 警告）：

**表 1.** `FourD_Unified_Proofs.lean`（v0.4）の機械検証済み 7 定理群（全 41 公開定理・0 sorry・0 警告）。

| 定理群 | 主要 Lean 識別子 | 証明済み構造不変量 |
| --- | --- | --- |
| Thm 1 | `primePowerProd_eq_imp_exps_eq` | 任意有限リストの互いに素な素数べき積の一意性（{α ln *p_h*} の **Q**-線形独立性の代数的核心）。 |
| Thm 2 | `complex_mul_normSq`, `complex_damped_contraction`, `complex_ssm_recurrent_eq_parallel` | ノルム乗法性、減衰縮小性（\|*w*\|^2≤1）、*O*(1) 単ステップ再帰とべき級数展開の代数同値性。 |
| Thm 3 | `rper_coord_envelope_sound`, `rper_union_mem`, `rper_revocation_zero_leak` | 座標別 Min/Max 上界健全性、2D 和集合包含保存、撤回ブロック（`prov=2`）の寄与恒等ゼロ。 |
| Thm 4 | `nullspace_lora_exact_detach_*`, `nullspace_orthogonality_zero_proj` | 非活性またはゼロゲート時の整数モデル厳密復帰、および各保護基底ベクトルに対する仮定直交性のスカラーゲート下保存。 |
| Thm 5 | `o1_state_footprint_invariant`, `o1_state_strictly_below_kv_from_threshold` | FourD の *O*(1) 再帰状態量 *S*（軽量 *O*(*T*/*B*) RPER メタデータ別計上）の系列長不変性と KV 優位。 |
| Thm 6 | `complex_add_normSq_le_two_sum`, `complex_stateflow_damped_bound` | 単ステップ Cauchy–Schwarz 評価 \|*wS*_curr+*gS*_prev\|^2≤2\|*S*_curr\|^2+2\|*S*_prev\|^2（任意深さ *L* の安定性は Thm 7 で刷新）。 |
| Thm 7 (v0.4) | `complex_givens_scaled_energy_product`, `complex_givens_scaled_L_layer_lyapunov`, `complex_givens_scaled_L_layer_unitary_eq`, `complex_stateflow_scaled_convex_L_layer`, `gauge_manifold_compression_criterion`, `committedLen4_eq_prefix_sum`, `complex_wy_spec_overhead_ceiling` | 通分有理複素ゲインによる任意深さ *L* の 2ch Givens 積恒等式・ユニタリ保存・縮小安定性（\|*W_ℓ*\|^2+\|*G_ℓ*\|^2≤*q_ℓ*^2）とスカラー最大レジスタ包絡線有界性（2(\|*W_ℓ*\|^2+\|*G_ℓ*\|^2)≤*q_ℓ*^2）；Gauge-Manifold 厳密圧縮条件 2*GR*<(*G*−1)*D*；一般条件付き接頭辞法則 *E*[*m*]=1+*q*_1+*q*_1*q*_2+*q*_1*q*_2*q*_3 とオーバヘッド上限 *t*_ver+*d*≥4*t*_seq。 |

## 2. 3-Seed 学習比較・共鳴スケーリング・5 言語編集再同期

**表 2.** WikiText-2 全量 3-Seed 厳密比較（平均 ± 標準偏差、BPB；*TF+BPE-16k は 87.9 秒 ≤ 90 秒完了のため Iso-Bytes と Iso-Clock 90s が一致）。

| モデル | Params | Iso-Bytes EN 1× | Iso-Bytes EN 4× | Unseen Python | Iso-Clock 90s 1× | Iso-Clock 90s 4× |
| --- | --- | --- | --- | --- | --- | --- |
| TF+BPE (V=4096, 3 seeds) | 59.162M | 2.3580 ± 0.0373 | 2.3627 ± 0.0347 | 6.2957 ± 0.3630 | 2.3469 ± 0.0360 | 2.3523 ± 0.0375 |
| TF+BPE (V=16384, seed 42*) | 67.027M | 2.3317 | 2.3211 | 7.7839 | 2.3317 | 2.3211 |
| FourD SubNyq-Prime (3 seeds) | 58.537M | 2.0335 ± 0.0063 | 2.0288 ± 0.0065 | 6.2187 ± 0.2876 | 2.2208 ± 0.0052 | 2.2169 ± 0.0056 |
| *TF+BPE-4k 比（平均差）* | *−0.625M* | **−0.3245** | **−0.3339** | *−0.0770（分散内互角）* | **−0.1262** | **−0.1353** |

*H*=8..64 で Prime-Log は正の FP32/FP64 ギャップ（0.016684→0.001064 rad）を維持し純位相連想想起で RoPE 比 **9.0×/56.1×**（一様線形は最悪干渉 1.0000 崩壊）。語彙ゼロ E-CPBC の 5 言語 1 バイト途中挿入再同期率は平均 **99.84%**（日本語・Rust 100.00%）。

**図 1.** 左：純位相複素連想想起と *H*=8..64 FP32 共鳴ギャップ。右：語彙ゼロ E-CPBC 5 言語 1 バイト途中挿入再同期率（99.62%–100.00%）。

## 3. Pure-Rust CPU・CUDA 効率：Complex-WY-Spec・Gauge-Manifold・Y 軸記憶対比

Pure-Rust CPU 単体（`rustc -O`・外部クレート・GPU ゼロ、`bench_fourd_v03_cpu.rs`）：(1) **無損失 Complex-WY-Spec（4 トークン検証）**は **`0.000e0` FP64 誤差**・argmax 不一致 **0**・重み読込み **4.0× 償却**・CPU **1.99× 高速化**（363.84→182.77 μs）を実証。(2) **Gauge-Manifold（16 層・*G*=4・*D*=512・*R*=16）**はモジュール全体で **3.16× 圧縮**（16.00→5.06 MB；純行列比 **3.20×**；16 MB が L3 内のため計算比 +5.1%）、Prime-Log *O*(1) ステップは 1k–128k で厳密平坦（`1.777→1.769 μs`・状態増分 **0 B**）。

**図 2.** Pure-Rust CPU 実測：左＝無損失 4 トークン `Complex-WY-Spec`（1.99×・0.0 誤差）と `Gauge-Manifold G=4`（3.16× 圧縮）。右＝1k–128k で厳密平坦な *O*(1) 複素 SSM 遅延（状態増分 0 B）。

**表 3.** 128k 文脈での Y 軸記憶設計トレードオフ（RPER K/V オフロード対原文再計算）および RTX 4080 Pure-Rust + CUDA `sm_89` 参照値（系列混合・記憶パス単体、共通 FFN GEMM 除外）。

| サブシステム／設計選択 | メモリ・帯域プロファイル | 撤回・パリティ・実測遅延 |
| --- | --- | --- |
| **Y 軸案 A：RPER K/V オフロード** | Host RAM ~4.0 GB + GPU 包絡線 ~8.0 MB（128k） | *O*(1) 2-bit 遮断（`−∞`）・再計算 0；**244.8 μs**@128k（Full Attn 比 108.4×） |
| **Y 軸案 B：原文のみ保持・再計算** | 生 UTF-8 原文 ~0.5 MB（Host KV RAM ゼロ） | 検索文書毎 *O*(*M*) 再計算；原文削除のみで即時撤回（超省メモリ端末向け） |
| **RTX 4080 統合 E2E 混合＋記憶パス** | 160.0 KB/層 *O*(1) SSM + 1,056-tok 2D-RPER | **324.0 μs/step**（25,987 μs 基準比 80.2×）；36 層脱着 **0.00000000**；E-CPBC **5.70 GB/s** |

## 4. 深層リアプノフ安定性・Gauge-Manifold 精度境界監査・投機損益分岐（v0.4）

CPU 検証スイート（`bench_fourd_v04_cpu.py`, `results_v04_theory_and_audit.json`）により、v0.4 の動作境界を定量特定した（表 4・図 3）：

**(1) 64 層 StateFlow エネルギー安定性 ＆ 厳密整数有理証人：**v0.3 定理 6（|*w*|,|*g*|≤1）ではシフトレジスタ Fibonacci が *F*_66^2=**10^26.89** に到達し、入力重複 4^*L* 上界は 4^64=**10^38.53**（*L*≥2 ではシフトレジスタ非到達）へ発散する。v0.4 定理 7l–7o に対応する 6 種の厳密多倍長整数 64 層証人（非自明分数混合 (3,4*i*,*q*=5)、縮小 (4+2*i*,2*i*,*q*=5, 厳密 24/25)、スカラー境界・狭義 *q*=10、異種分母 *q*∈{5,10,13} 交互スタック）は全層で**整数残差 0**・**上界違反 0**・正規化 FP64 最大乖離 **1.82e-15** を達成した。連続角 FP64 試験でも厳密ユニタリ Givens は **1.000000**（最大ドリフト **3.77e-15**）、縮小 Givens（0.96）は **0.0733**（0.96^*L* との差 **2.05e-15**）、スカラー凸縮小は最大レジスタ包絡線 *M_ℓ* 非増加（最大増分 **0.0e+00**；64 層で現チャネルエネルギーは **0.236**・非増加最大レジスタ包絡線は **0.241** に達する一方、単チャネル自体は *w*=*g*=1/2, *s*_0=1, *s*_−1=−1 で 0.0→0.25 へ増加し得るが *M_ℓ*≤1 を維持）を検証した。

**(2) 合成 Gauge-Manifold *G*=4 の復元精度・分散正規化出力 KL 監査：**群平均基底＋打切り SVD 残差を冪乗則特異値スペクトル合成 4 層群（*W_g*=√*ρ**S*+√(1−*ρ*)Δ_*g*、*D*∈{256,512,1024}・*R*∈{8,16,32,64} の全 48 行で √(1−*ρ*) 特異値裾野則と <10^−10 一致）に適用した結果、*D*=512 における実現平均対コサインは **0.0002** / **0.6002** / **0.8501** / **0.9500** であった。*D*=512, *R*=16（行列 3.20× 圧縮）では標本合成群は *ρ*∈{0.00, 0.60} で 15% 基準に**不合格**（**36.26%** / **22.93%**、分散正規化合成出力 KL **0.0700** / **0.0271**）、*ρ*∈{0.85, 0.95} で**合格**（**14.04%** [範囲 14.03–14.06%]・cos=**0.9895**・正規化 KL=**0.0100**；*ρ*=0.95 で **8.11%**・正規化 KL=**0.0033**）となり、*D*=1024, *R*=16（*ρ*=0.85）も **14.32%**（3.56×）、*R*=32 も **10.81%**（2.67×）で合格した。交差点は残差スペクトル・ランク・推定法に依存するため、Gauge-Manifold は高類似層群向け共有基底パラメータ化として位置づける。

**(3) Complex-WY-Spec 条件付き接頭辞法則・依存反例・オーバヘッド上限と位相 SNR（*H*=8..128）：**4 出力ブロック（1 保証トークン＋3 条件付きドラフト位置、*q_j*=Pr(*A_j*|*A*_1,…,*A*_*j*−1)）において、定理 7h は独立仮定なしで *E*[*m*]=1+*q*_1+*q*_1*q*_2+*q*_1*q*_2*q*_3 を証明し、定理 7i が均質特化 *q*_1=*q*_2=*q*_3=*p* で等比級数 1+*p*+*p*^2+*p*^3 を回収する。v0.3 Pure-Rust CPU 検証境界（*t*_seq,4=363.84 μs、*t*_ver,4=182.77 μs、ドラフト負荷 *d* μs）に対し、無負荷損益分岐は **`p*(d=0) = 0.5468`**（残差 4.4e-16）であり、*d*=20/50/100 μs で **0.6160** / **0.7067** / **0.8338** へ上昇し、定理 7k により **`d ≥ 181.07 μs`** では *p*=1 でも高速化不能である。また同一周辺採択率 *p*=0.50（*d*=0）でも、独立（*E*[*m*]=1.875・**0.93×**）・完全相関（*E*[*m*]=2.500・**1.24×**）・交互位相（*E*[*m*]=1.500・**0.75×**）で高速化可否が逆転するため、周辺採択率単独では損益分岐を識別できない。均質・無負荷条件では *p*=0.60, 0.80, 0.90, 1.00 が **1.08×**, **1.47×**, **1.71×**, **1.99×** を達成する。*T*=512 から一様非復元抽出した *K*=64 個の独立零平均・単位電力ペイロードに対する三角ラグ重み干渉（Pr(|*t_i*−*t_j*|=δ)=2(*T*−δ)/(*T*(*T*−1))、周波数領域 Parseval 恒等式との最大誤差 **4.16e-17**）では、Prime-Log は標準 RoPE に対し *H*=8..128 で **1.80×** → **3.32×** → **4.92×** → **6.14×** → **6.65×** の SNR 利得を示す（*H*=128 で 0.485 vs 0.073）。一方、周波数端点を一致させた幾何対照群（ω_*h*^*G*∈[ω_min^*P*,ω_max^*P*]）は全格子で Prime-Log を上回り（Prime-Log/対照比 **0.994×** → **0.961×** → **0.773×** → **0.648×** → **0.563×**；*H*=128 で 0.860）、厳密な代数的非共鳴のみでは有限文脈 SNR 優位を含意せず周波数帯域配分が本質的に寄与することを示した。

**表 4.** FourD v0.4 境界監査：合成群平均＋SVD Gauge-Manifold *G*=4 の精度・分散正規化合成出力 KL（*D*=512, *R*=16/32; *D*=1024, *R*=16）および三角ラグ純位相 SNR 比（*T*=512, *K*=64）。

| Gauge-Manifold 条件（*G*=4） | 圧縮 | Frob 誤差 | Cos | 正規化 KL | 判定 | 位相 SNR | 対 RoPE | 対一致幾何 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *D*=512, *R*=16, *ρ*=0.00（無相関） | 3.20× | 36.26% | 0.8915 | 0.0700 | **不合格** | *H*=8 | 1.80× | 0.994× |
| *D*=512, *R*=16, *ρ*=0.60（中相関） | 3.20× | 22.93% | 0.9704 | 0.0271 | **不合格** | *H*=16 | 3.32× | 0.961× |
| *D*=512, *R*=16, *ρ*=0.85（境界） | 3.20× | 14.04% | 0.9895 | 0.0100 | **合格** | *H*=32 | 4.92× | 0.773× |
| *D*=512, *R*=16, *ρ*=0.95（高相関） | 3.20× | 8.11% | 0.9965 | 0.0033 | **合格** | *H*=64 | 6.14× | 0.648× |
| *D*=512, *R*=32 / *D*=1024, *R*=16（*ρ*=0.85） | 2.67×/3.56× | 10.81%/14.32% | 0.9937/0.9897 | 0.0060/0.0098 | **合格** | *H*=128 | **6.65×** | 0.563× |

**図 3（v0.4）.** (01) 64 層 StateFlow エネルギー推移：v0.3 シフトレジスタ Fibonacci（*F*_66^2=10^26.9）と入力重複 4^*L* 上界（10^38.5）に対し、v0.4 厳密ユニタリ Givens は 1.000 平坦（ドリフト 3.77e-15）、スカラー凸は現チャネル 0.236・非増加最大レジスタ包絡線 0.241。(02) 合成群平均＋SVD Gauge-Manifold *G*=4（*D*=512）：標本群は *ρ*∈{0.00,0.60} 不合格、*ρ*∈{0.85,0.95} 合格。(03) Complex-WY-Spec 均質スイープ（無負荷 `p*(d=0)=0.5468`）、*p*=0.50 依存反例（0.75×/ 0.93×/ 1.24×）、およびドラフト負荷上限 `d≥181.07 μs`。(04) 三角ラグ純位相 SNR 比（*T*=512, *K*=64）：標準 RoPE 比 1.80×→6.65× に対し、端点一致幾何対照群では 0.994×→0.563×。

## 5. 誠実な限界と結論

**限界：**(1) GPU ゼロから学習は 58.5M・10.94 MB 規模であり、数十億規模多言語学習と *O*(log *n_c*) 並列複素スキャン高速化は次回 GPU 工程の課題である。(2) *D*=512 の `Gauge-Manifold G=4` は密重み 16 MB が L3 内に収まるため主利点は圧縮（+5.1% 計算時間）であり、v0.4 合成群平均＋SVD 監査では標本冪乗則グリッド上 *ρ*∈{0.00,0.60} が不合格・*ρ*∈{0.85,0.95} が合格となった（厳密な交差点は残差スペクトル・ランク・推定法に依存し、実学習チェックポイント検証は次回 GPU 工程の課題）。(3) 80.2×/108.4× は系列混合・記憶パス単体の計測であり、`Complex-WY-Spec` の実効高速化は期待接頭辞長 *E*[*m*]=1+*q*_1+*q*_1*q*_2+*q*_1*q*_2*q*_3>4(*t*_ver,4+*d*)/*t*_seq,4 で成立する（均質・無負荷特化 `p*(d=0)=0.5468`、`d≥181.07 μs` で高速化不能）。以上により FourD v0.4 は任意深さリアプノフ安定性・圧縮適用境界・投機損益分岐・*H*=8..128 位相 SNR スケーリングおよび Lean 4.36.0 7 定理群（41 定理・`0 sorry`）を統合実証した。

## 参考文献

  [1] A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.   [2] T. Dao and A. Gu, *Mamba-2*, ICML 2024.   [3] S. Yang et al., *Gated Delta Networks*, ICLR 2025.   [4] A. Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871, 2024.

  [5] J. Tang et al., *Quest*, ICML 2024.   [6] G. Xiao et al., *StreamingLLM*, ICLR 2024.   [7] A. Baker, *Linear Forms in the Logarithms of Algebraic Numbers*, Mathematika 1966.   [8] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
