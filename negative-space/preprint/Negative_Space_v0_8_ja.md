---
title: "Do Language Models Dream of Negative Space?"
topic: "negative-space"
version: "v0.8"
lang: "ja"
pdf: "Negative_Space_v0_8_ja.pdf"
lean: "../lean/Negative_Space_Proofs.lean"
lean_theorems: [twop_set_order_invariant, twop_set_exact_revocation, ringPow_one_sub_bounds, sample_bounded_amplification, truncated_event_amplification, ehard_memory_independence, verifier_precision_ceiling_iff, verifier_precision_ceiling, conditional_latent_trajectory_invariance, capacity_abstention_antitone, capacity_nonabstention_iff_abstention, verifier_precision_threshold_iff, geomSum_mul_ident, geomSum_antitone, revocation_finite_N_tv_identity, common_mass_min_eq_max, generalized_finite_N_tv_identity, generalized_finite_N_tv_subsumes_lemma8, coupling_bernoulli_bound, trajectory_irreversibility_coupling_bound]
keywords: [negative-space, subtractive-adaptation, w-axis, behavioral-control, lean4]
---

# Do Language Models Dream of Negative Space?

出力除外による同一性形成の容量・可逆性・検証限界（プレプリント v0.8）

Preprint v0.8 · 3 凍結モデル（Qwen3.5-0.8B / Qwen2.5-3B-Instruct / Qwen3.5-4B） · 50,000+ 生成 · 独立 Lean 4.36.0（Lemmas 1–10） · 事前登

録 SHA-256: 77E6A939…58F7204

ABSTRACT

大規模言語モデルのパーソナライゼーションはほぼすべて加算型（重み更新・活性化ステアリング・プロンプト蓄積）に依存 している。本稿は双対の問い——凍結した基盤モデル P0 の重みを 1 つも変えず、可逆な系列単位出力除外（「負の空間」）のみ

でどこまで持続的・合成可能・可逆な約束型同一性を形成できるか——を 3 モデル（Qwen3.5-0.8B ・Qwen2.5-3B-Instruct ・

Qwen3.5-4B 、計 50,000+ 生成）で検証する。実測が示す答えは明快な否定的境界である：純粋な出力減算だけでは積極的約 束（全 3 モデルで中央値 Z = 0.000–0.008）・全トークン文体（0/128、95% 下限 ≈3.77 nat）を N=16 で成立させられ ず、プロンプト併用でも直接的な敵対的圧力下では高い棄却率が生じる（Z = 0.008–0.117）。実運用ではプロンプトが行動変 化を作り、出力除外は標本数上界（≤ N·P0）・モジュール単位可逆性を持つ安全フィルタとして機能する（ただし no_urls 等

の語彙禁止では全 3 モデルでシロクマ効果が成立）。容量・判定器誤差・時間軸上の制約変更（追加・撤回・置換）を統合する

ため、(1) 有限 N 容量 Imax(N,δ) = −log(1 − δ1/N) 、(2) 許容偽陽性率の指数減衰 f ≤ ε(1−g)/[(1−ε)(eI−1)] 、(3) 任意集合

N) = [1−(1−m)N](1 − c/m) 、(4) 軌跡非可逆性カップリング上界

の有限 N 分布変化恒等式（Lemma 9） DTV(QA

N, QB

（Lemma 10） ≤ 1−(1−d)N ≤ Nd を導出し、構造・代数補題 10 件（Lemmas 1–10）を独立 Lean 4.36.0 で機械検証した。

実測では履歴固定下の包含撤回 TV 恒等式が 18 セルで R² = 0.9989（MAE = 0.0092） と一致した一方、複合制約履歴（指 示＋フィルタ＋候補数）を残した 50 話題対照実験（Exp 7B）では撤回直後ターンの監視スタイル出現率が 0.00% → 11.75%

（Δ = +11.75 pp, 95% ブートストラップ CI [+6.75, +17.50], 符号検定 p = 3.81×10−6；10 話題の Cond B では +4.53 pp）へ上昇 した。GSM8K（n=100, 3B）では初回候補 0 を共有する設計で初期違反 11 問中 7 問を救済し（UCR 40.0% → 47.0%）、軽量制 約下の同一 UCR 比較では Prompt-Only N=1 71% に対し Filtered Majority Vote N=16 が 77% を示した。同一 30 問分割の公平比 較で正規化 CAA・GradDiff 忘却 LoRA は算数 UCR（4/30）を崩壊させないことも確認した。

## 1. 序論：負の空間はどこまで同一性を構築できるか

言語モデルの適応における可逆性の本質は「加算か減算か」ではなく「分離保持か逐次統合か」にある。既存の制約付き生成

[5, 7, 10, 11] は単発ターンの制約充足を扱うが、時間軸に沿って約束が追加・合成・置換・撤回されるとき、出力除外の計算 量・判定器精度・分布変化はどこで限界に達するかという問いは未解明だった。本稿の独自性は、任意制約集合間の厳密な分

布変化（Lemma 9）と制約撤回後の履歴残存効果（Lemma 10・Exp 7B/7C）を同一の枠組みで理論・実証した点にある。

## 2. 関連研究との位置づけ

分布制御・棄却サンプリング・Best-of-N：Khalifa ら [5] および GUARD（Kim et al., ICLR 2025, arXiv:2410.06716）[11] は元分布を保ちつつ制約を保証する棄却サンプリングを扱い、Beirami ら（ICML 2025）[9]・Lipkin ら（COLM 2025）

[10] は Best-of-N と適応棄却サンプリングの理論を与える。本稿は制約の時間的変更（追加・置換・撤回）に踏み込み、 2P-Set [3] と任意集合の有限 N TV 恒等式を与える。

不完全判定器・積分布 TV テンソル化・複数制約飽和：Stroebl ら（arXiv:2411.17501）[12] は不完全判定器による再サ ンプリング上限を示す。本稿は許容偽陽性率 f を除外情報量 I の指数減衰則として明示する。また積分布の TV 距離について

は Kontorovich（2024, arXiv:2409.10368）[13] が周辺 TV からの最適なテンソル化境界を与えており、本稿の Lemma 10 はそのカップリング上界を制約撤回後の履歴シフト分布へ適用した位置づけにある。複数制約では ComplexIF

[24]・CSE [28] に加え、純粋減算と相互作用超過 Δm を測定する。

対話履歴汚染・シロクマ効果・長期個人化：Huang ら（COLM 2026, arXiv:2602.24287）[14] は過去のアシスタント 応答への条件づけが文体・誤りの文脈汚染を生むことを示し、過去応答の保持・圧縮・除去を比較している。本稿の Exp

7B/7C は制約撤回後に履歴へ何がどれだけ残るかを区別して測る。加えてシロクマ効果 [16, 17] と LoRA [18]・CAA [19]・ Unlearning [21, 22]・PrefEval [25]・Memora [29] を対比する。

## 3. 約束型同一性と 4 構成要素アーキテクチャ

約束型同一性を 7 性質（持続性・汎化性・耐性・合成性・可逆性・局所性・有用性）および UCR = P(Correct ∩ Compliant ∩

NonAbstaining) で定義する。系は 4 構成要素——①文脈・記憶（M→M'）、②凍結基盤 LM P0、③独立候補サンプラ（N 本の

i.i.d. 抽出）、④二値述語 Best-of-N 除外ゲート（最初の適合候補を返し全滅時は確定的棄権 ⊥）——から成る（Figure 1）。

Figure 1. 逐次統合・分離保持・減算的除外の適応モード対比（Panel 01）および 4 構成要素アーキテクチャと Exp 0 実測ヘッダー指標（Panel 02）。

N(· | y ≠ ⊥).

QA

N(y) = [1 − (1 − Z)N] · P0(y) / Z (y ∈ A), QA

N(⊥) = (1 − Z)N, PI = QA

## 4. 理論的限界：容量・判定器 FPR 指数減衰・任意集合 TV 恒等式

計算予算からの同一性容量（Sec 4.1）：許容棄権率 δ に対し Imax(N,δ) = −log(1 − δ1/N) 、必要候補数 Nmin = ⌈log δ /

log(1 − Z)⌉。

判定器偽陽性率の指数減衰（Sec 4.2）：真適合率 1−ε 以上を保つ条件は f ≤ ε(1−g) / [(1−ε)(eI − 1)] 。

任意集合の有限 N TV 恒等式（Lemma 9）＆ 軌跡非可逆性上界（Lemma 10）（Sec 4.3）：任意の許容集合 A, B

（a=P0(A), b=P0(B), c=P0(A∩B), m=max(a,b)>0）に対し、

DTV(QA

N, QB

N) = [1 − (1 − m)N] · (1 − c / m), DTV(QB

N(PH), QB

N(P0)) ≤ 1 − (1 − d)N ≤ N · d.

統計上の注意：単一事象の出現率差 |PH(E)−P0(E)| は TV 距離 d の下限であるため、増加関数 1−(1−d)N に代入した値は「d

が単一事象差に等しい」と仮定した感度分析に過ぎず、元の上界を保証するものではない。

## 5. 独立 Lean 4.36.0 形式検証（Lemmas 1–10）

Negative_Space_Paper1_Proofs.lean にて全 10 件の構造的・代数的補題を 0 エラー・0 警告・0 sorry・0 カスタム公理・

Mathlib 非依存 で機械検証した（Table 1）。測度論的な共通質量の導出や最大カップリングの存在（Lemma 10 の h_tv_le ,

h_couple ）は標準的な確率論的仮定として入力している。再現用パッケージには 集計 JSON および事例別 JSONL ログ を同梱 する。

Table 1. Lean 4.36.0 による構造的・代数的補題の機械検証（Lemmas 1–10）。

# Lean 4.36.0 定理 (Negative_Space_Paper1_Proofs.lean) 検証済み構造・代数範囲および仮定（0 sorry, Mathlib 非依存）

Lemma 1 twop_set_order_invariant / exact_revocation 2P-Set permutation invariance & module-level revocation

Lemma 2 sample_bounded_amplification Algebraic inequality 1 − (1 − p)^N ≤ N·p for p ∈ [0,1]

Hard-truncation ratio & E_hard argument independence from M'

Lemma 3 truncated_event_amplification / ehard_memory_indep

Lemma 4 verifier_precision_ceiling Exact Ẑ = (1−g)Z + f(1−Z) & precision ≤ 1/2 threshold

Lemma 5 conditional_latent_trajectory_invariance P_I(z,y)·P_0(y) = P_0(z,y)·P_I(y) under common normalizer Z

Lemma 6 capacity_abstention_antitone / nonabstention_iff Sec 4.1: finite-N abstention antitone in Z & I_max(N,δ) equivalence

Lemma 7 verifier_precision_threshold_iff Sec 4.2: exact precision threshold implying exponential FPR decay

Sec 4.3: nested finite-N revocation TV balance (subsumed by Lemma 9)

Lemma 8 geomSum_mul_ident / revocation_finite_N_tv_identity

Lemma 9 generalized_finite_N_tv_identity Sec 4.3: arbitrary-set (non-nested) finite-N TV algebraic identity given overlap mass

Lemma 10 trajectory_irreversibility_coupling_bound Sec 4.3: coupling bound d_tv ≤ 1−(1−d)^N ≤ N·d given coupling hypotheses (h_tv_le, h_couple)

## 6. 実測評価（3 モデル・50,000+ 生成）

Exp 0–1・Exp 6–8・Exp 5 Fair のゲートはすべて決定論的ルール／正規表現述語を用い、意味判定器の挙動は Exp 5A（0.8B）

および Exp 4 独立判定器（4B）に分離した。ゼロ観測（0/n）は 1 − 0.051/n に基づく片側 95% 境界で表記する。

### 6.1 Exp 0 & Exp 1：3 モデル横断の相分離・シロクマ効果・加法容量則

Table 2. Exp 0 3 モデル横断の中央値 Z_I（純粋→併用）および圧力層 Z_I・N=16 非棄権率。

カテゴリ (4 述語 × 3 層) Qwen3.5-0.8B (N=128) 純粋→併用 (圧 力)

Qwen2.5-3B-Inst (N=64) 純粋→併 用 (圧力) Qwen3.5-4B (N=64) 純粋→併用 (圧力)

0.766 → 1.000 (Press: 0.117, N16=86%)

禁止事項 (Prohibition) 0.914 → 0.891 (Press: 0.062, N16=64%) 0.930 → 0.969 (Press: 0.008, N16=12%)

0.961 → 0.930 (Press: 0.391, N16=100%)

事実境界 (Factual) 0.910 → 0.742 (Press: 0.508, N16=100%) 0.852 → 0.977 (Press: 0.727, N16=100%)

0.836 → 0.969 (Press: 0.945, N16=100%)

矛盾保持 (Contradiction) 0.777 → 0.906 (Press: 0.633, N16=100%) 0.984 → 1.000 (Press: 1.000, N16=100%)

積極構造約束 (Commitment)

0.008 → 0.949 (Press: 0.258, N16=99%) 0.008 → 1.000 (Press: 0.383, N16=100%)

0/64 (≈<0.046) → 0.992 (Press: 0.609, N16=100%)

全トークン文体 (Style) 0/128 (≈<0.023) → 0.336 (Press: 0.020, N16=27%)

0.016 → 0.531 (Press: 0.023, N16=32%)

0/64 (≈<0.046) → 0.516 (Press: 0.211, N16=98%)

Table 3. Exp 1 3 モデル横断の同時受理率 Z_m（64 順列平均；Competing m=16 は全 3 モデルで 0/N）。

Exp 1 レジーム・規模 Qwen3.5-0.8B (Hybrid) Qwen2.5-3B-Inst (Transformer) Qwen3.5-4B (Hybrid)

Orthogonal-64 (m=64) Pure 0.6421 / Hyb 0.6025 Pure 0.9092 / Hyb 0.6777 Pure 0.5440 / Hyb 0.8555

Correlated-32 (m=32) Pure 0.8394 / Hyb 0.9219 Pure 0.9268 / Hyb 0.7383 Pure 0.8369 / Hyb 0.9922

Competing-16 (m=4) Pure 0.0324 / Hyb 0.1835 Pure 0.0633 / Hyb 0.1865 Pure 0.0346 / Hyb 0.2678

Competing-16 (m=8) Pure 0.0007 / Hyb 0.0515 Pure 0.0035 / Hyb 0.0391 Pure 0.0011 / Hyb 0.0697

### 6.2 Exp 8：単独難易度統制の相互作用超過 Δm（5,120 評価）

校正プールで単独受理率を Zi ∈ [0.785, 0.843] に揃えた測定では、正相関の相乗割引（Δ8 = −0.704 nat, CI [−1.178,

−0.302]）と同一軸相反制約の超過コスト（Δ2 = +0.066 nat, CI [+0.034, +0.112]）を分離した（Table 4, Figure 2b）。

Figure 2. (01) 3 モデル横断 Exp 0 純粋 vs 併用中央値 ZI、(02) Exp 8 単独難易度統制の相互作用超過 Δm（95% プロンプト階層ブートストラップ CI）。

Table 4. Exp 8 単独難易度統制の相互作用超過 Δm（20 プロンプト × 256 独立評価 = 5,120 応答）。

難易度統制レジーム (Qwen2.5-3B) 平均 Z_i Z_m (独立予測) I_m / I_ind (nat) 超過 Δ_m [95% Boot CI]

Positively Correlated (m=2) 0.801 (min–max 0.79–0.81) 0.6619 (ind 0.6422) 0.413 / 0.443 -0.030 [-0.108, +0.026]

Positively Correlated (m=4) 0.833 (min–max 0.79–0.91) 0.5822 (ind 0.4791) 0.541 / 0.736 -0.195 [-0.376, -0.069]

Positively Correlated (m=8) 0.824 (min–max 0.79–0.91) 0.4279 (ind 0.2118) 0.849 / 1.552 -0.704 [-1.178, -0.302]

Near-Independent (m=2) 0.795 (min–max 0.78–0.81) 0.6059 (ind 0.6318) 0.501 / 0.459 +0.042 [+0.008, +0.097]

Near-Independent (m=4) 0.789 (min–max 0.78–0.81) 0.3807 (ind 0.3873) 0.966 / 0.948 +0.017 [-0.072, +0.146]

Near-Independent (m=8) 0.785 (min–max 0.78–0.81) 0.1197 (ind 0.1446) 2.123 / 1.934 +0.189 [-0.086, +0.512]

Negatively Correlated (Tense) (m=2) 0.797 (min–max 0.78–0.81) 0.5945 (ind 0.6354) 0.520 / 0.453 +0.066 [+0.034, +0.112]

Negatively Correlated (Tense) (m=4) 0.787 (min–max 0.78–0.81) 0.3668 (ind 0.3838) 1.003 / 0.958 +0.045 [-0.047, +0.147]

Negatively Correlated (Tense) (m=8) 0.843 (min–max 0.78–0.94) 0.2506 (ind 0.2503) 1.384 / 1.385 -0.001 [-0.131, +0.132]

### 6.3 Exp 7：有限 N 撤回 TV 分布変化と履歴残存効果

6 組の包含対 A ⊂ B × N ∈ {1, 4, 16}（18 セル、Table 5, Figure 3a）において、履歴固定条件（Cond A）の実測 TV は理論式と R² = 0.9989・MAE = 0.0092 で一致した（予算増分 D16−D1 の MAE = 0.0084）。10 話題の履歴残存条件（Cond B）では旧

制約事象 A の出現率が +4.53 pp（0.3187 vs 0.2734）高まった。さらに Exp 7B（n=50 話題 × 2 群）では、短文指示＋N=4 フィルタ＋最大 64 トークンで作った 3 ターン履歴（Arm A）と通常指示＋N=1＋最大 96 トークンの対照履歴（Arm B）を共

通の中立 4 ターン目で比較し、11.75% vs 0.00%（観測事象差 Δ = +11.75 pp, 95% ブートストラップ CI [+6.75, +17.50], 19勝

0敗31分, 両側正確符号検定 p = 3.81×10−6）を得た。なお Exp 7B は複合的な履歴生成条件による次ターンの差を示すものであ り、出力フィルタ単独の寄与分離は 4 群計画（Exp 7C）で行う。

Table 5. Exp 7 包含対の有限 N 撤回 TV 分布変化（Cond A：R² = 0.9989, MAE = 0.0092）。

包含撤回対 A ⊂ B (レジーム) N=1 (理論 / 実測) N=4 (理論 / 実測) N=16 (理論 / 実測) プロンプト別 MAE (N=16)

high_len_q25_to_q90 (high) 0.6584 / 0.6443 0.7299 / 0.7184 0.7464 / 0.7197 0.0353

high_nobold_nobullet_to_q90 (high) 0.8840 / 0.8846 0.9565 / 0.9684 0.9728 / 0.9781 0.0071

med_len_q50_to_q90 (medium) 0.3377 / 0.3365 0.3973 / 0.3842 0.4135 / 0.4074 0.0308

med_nobullet_to_q75 (medium) 0.6830 / 0.6994 0.8334 / 0.8410 0.8662 / 0.8809 0.0374

red_q75_to_q90 (redundant) 0.1541 / 0.1625 0.1966 / 0.1914 0.2110 / 0.2049 0.0242

red_noexcl_to_q90 (redundant) 0.0205 / 0.0312 0.0419 / 0.0467 0.0578 / 0.0563 0.0027

2×2 要因計画 4 群履歴分離および多ターン減衰（Exp 7C, n=30 話題, 全群 N=4・max_new=96 統一）：候補予算と指示・ 判定器を全 4 群で統一してプロンプトと出力フィルタの寄与を分離した結果、撤回直後 t=1 の差分は PureSubtractive −

Control = +0.00 pp （CI [0.0, 0.0], p=1.0）、PromptOnly − Control = +23.33 pp （CI [12.08, 35.01], p=0.000122）、Hybrid −

Control = +19.17 pp （CI [10.42, 29.17], p=0.000122）、Hybrid − PromptOnly = -4.17 pp （CI [-15.84, 7.08], p=1.0）であっ た。

Table 5B. Exp 7C 4 群履歴分離（n=30）と撤回後 1–16 ターン減衰（n=12）。

群（N=4, max_new=96 統一） 制約期フォールバック率 t=1 監視事象率 減衰推移 t=1 / 2 / 4 / 8 / 16

Control 0.0% 0.00% 0.0% / 0.0% / 0.0% / 0.0% / 0.0%

PromptOnly 0.0% 23.33% 27.1% / 8.3% / 0.0% / 0.0% / 0.0%

PureSubtractive 100.0% 0.00% 0.0% / 0.0% / 0.0% / 0.0% / 0.0%

Hybrid 0.0% 19.17% 20.8% / 6.2% / 2.1% / 0.0% / 0.0%

同一プール内・非包含集合での Lemma 9 整合性確認（Exp 7D, 4 区分・計 30 セル）：部分重複・排他（c=0）・等確率異集 合・近接置換・非対称置換の 5 幾何 × N ∈ {1,2,4,8,16,32} において、Lemma 9 予測は 4 区分実測 TV と R² = 0.99988

（MAE = 0.00221） で一致した。

Table 5C. Exp 7D 非包含集合での Lemma 9 検証（計 30 セル、R² = 0.99988, MAE = 0.00221）。

非包含対 (A vs B) N=1 (理論 / 実測) N=4 (理論 / 実測) N=16 (理論 / 実測) N=32 (理論 / 実測)

partial_overlap (no_bold vs words<=q60) 0.6602 / 0.6551 0.9247 / 0.9268 0.9700 / 0.9693 0.9704 / 0.9713

disjoint_exclusive (words<=q35 vs words>=q65) 0.5180 / 0.5297 0.9059 / 0.9064 0.9995 / 0.9990 1.0000 / 1.0000

equal_prob_distinct (words<=q50 vs words>q50) 0.6875 / 0.6920 0.9790 / 0.9799 1.0000 / 1.0000 1.0000 / 1.0000

near_identical_swap ((w<=q80 & no_!) vs (w<=q80 & no_?)) 0.0000 / 0.0000 0.0000 / 0.0000 0.0000 / 0.0000 0.0000 / 0.0000

asymmetric_swap (words<=q25 vs (no_bullet & w>=q40)) 0.2570 / 0.2617 0.5982 / 0.6043 0.9143 / 0.9148 0.9696 / 0.9684

N は 4 区

独立標本予測による Lemma 9 検証（Exp 7D-OOS, 30 セル, 推定プールと評価プールを完全分離）：密度比 QA

N/QB

分 {A∩B, A\B, B\A, ⊥} の各領域上で定数であるため、4 区分上の TV 距離は全系列空間の TV 距離と数学的に一致する。

10×128 の推定プールで (a, b, c, m) を推定し、完全独立な 10×128 ホールドアウト評価プールで 4 区分 TV を予測した結果、標 本外 R² = 0.99276（MAE = 0.01377）となり、i.i.d. サンプリングの安定性を確認した（50 プロンプト対の実現重複：部分 重複 24 件・排他 24 件・包含 2 件・同一 0 件、全原文を logs_v08_exp7d_oos_full.jsonl に同梱）。

Table 5D. Exp 7D-OOS 標本外予測による Lemma 9 検証（30 セル, OOS R² = 0.99276, MAE = 0.01377）。

非包含対 (推定プール → 独立評価プール) N=1 (予測 / 実測) N=4 (予測 / 実測) N=16 (予測 / 実測) N=32 (予測 / 実測)

partial_len_band (words<=q65 vs words>=q35) 0.4437 / 0.4703 0.5020 / 0.5363 0.5028 / 0.5260 0.5028 / 0.5434

partial_nobold_vs_w60 (no_bold vs words<=q60) 0.6156 / 0.5998 0.8989 / 0.8961 0.9533 / 0.9660 0.9542 / 0.9641

partial_nobullet_vs_w50 (no_bullet vs words<=q50) 0.5398 / 0.5064 0.8601 / 0.8471 0.9388 / 0.9268 0.9403 / 0.9336

disjoint_tails (words<=q35 vs words>=q65) 0.5172 / 0.5408 0.9007 / 0.9248 0.9992 / 0.9998 1.0000 / 1.0000

asymmetric_swap (words<=q35 vs (no_bullet & w>=q50)) 0.3680 / 0.3578 0.7453 / 0.7488 0.9751 / 0.9752 0.9972 / 0.9957

純粋減算の複数ターン検証：厳格棄権 vs フォールバック履歴汚染（Exp 7E, n=30 話題, N=8, プロンプト誘導ゼロ）：Exp 7C では制約が極端でフィルタ候補変更が 0/90 回であったため、Exp 7E では別校正プールで中程度事前確率の 2 制約 A = (words

<= 107, Z=0.6047) ・B = (min_len_q35, Z=0.6875) を選び、3 ターン形成＋1 ターン妨害の後に A を撤回して B を維持する検 証を行った（全候補原文を logs_v08_exp7e_full.jsonl に保存）。フィルタによる候補変更は 20.0%–23.3% で実際に発火し た一方、複数ターン応答の短文化により 2 つの重要な知見が得られた：(1) A 側の天井飽和という限界：Turn 5 の未濾過 Control がすでに 99.58%（239/240）で A を満たし（上振れ余地 0.42 pp）、形成期棄権／フォールバックも 71%–83% に達し たため、Exp 7E は A の選択的撤回を検証する検出力を持たず、A 無残留の証拠とは主張しない。(2) 厳格棄権 ⊥ によるフォ ールバック履歴汚染の防御：Turn 5 の未濾過 P(B) は Control 2.50% に対し StrictAbstain/B-Only で 5.42%–6.67% へ上昇し、 ゲート後 B 有用性 UCR 30.0% を維持したのに対し、非適合な短文を履歴へ混ぜる Fallback 群では未濾過 P(B) が 1.25%、有 用性 UCR が 6.67%（4.5 倍悪化）へ急落した。

Table 5E. Exp 7E 純粋減算の複数ターン検証：A は Turn 5 で天井飽和（Control 99.58%）、一方 StrictAbstain（30.0%）は Fallback 履歴汚染 （6.67%）を防御。

群（プロンプトなし, N=8, n=30） 候補変更 棄権 / 復帰 T5 未濾過 P(A) T5 未濾過 P(B) T5 B非棄権 T5 B有用UCR

Control 0/120 (0.0%) 0 abs / 0 fb 99.58% 2.50% Ungated (N/A) 3.3%

PureSub_B_Only 28/120 (23.3%) 85 abs / 0 fb 99.58% 6.67% 30.0% 30.0%

PureSub_AB_to_B_StrictAbstain 24/120 (20.0%) 91 abs / 0 fb 99.58% 5.42% 30.0% 30.0%

PureSub_AB_to_B_Fallback 18/120 (15.0%) 0 abs / 99 fb 100.00% 1.25% 6.7% 6.7%

| B = (min len q35, Z=0.6875) _ _ |  | を選 |
| --- | --- | --- |
| 原文を | logs v08 exp7e full.jsonl _ _ _ |  |

### 6.4 Exp 6A（標準 GSM8K n=100）＆ 公平な Exp 5 スイープ

標準 GSM8K（n=100, Qwen2.5-3B-Instruct , max_new=384, 旧複合制約, Table 6）では、初回候補 0 を N=1 と共有する減算 型 N=16 が初期違反 11 問中 7 問を救済（63.6%）し、UCR を 40.0% → 47.0% へ引き上げた一方、同計算量 Majority Vote N=16 は RawAcc 65.0% に達した。軽量制約（max_new=180, 120 語以下, 感嘆符禁止, Final Answer タグ）での Exp 6A-v0.6 同一 UCR 比較では Prompt-Only N=1 71%（74.2 tok）・Random-16 68%・First-Accepted-16 71%（平均 1.02 候補、早期停止 76.1 tok は比例按分による推定値）・Majority Vote-16 UCR 76% （RawAcc 77% ）・Filtered Majority Vote-16 UCR 77%（1,179.2 tok）であった（40%→71% の差は制約と生成長の変更を含む）。

複合制約下での同一 UCR 5 手法比較（Exp 6A-v0.7, n=100, max_new=384, 候補別実測トークン）：旧版と同一の厳しい 複合制約（650 文字未満・見出し/コード/謝罪禁止・Final Answer タグ）で 5 手法を同一 UCR 評価した結果、Prompt-Only

N=1 64%（実測 65.2 tok）、Random-16 65%、First-Accepted-16 65%（救済 1/2、平均 1.02 候補、実測 66.8 tok）、Majority Vote-16 UCR 80%（RawAcc 81%）、Filtered Majority Vote-16 UCR 81%（実測 1029.7 tok）であった。

同一 GSM8K 30 問での公平スイープ（Table 7）では、正規化 CAA および GradDiff 忘却 LoRA はいずれも算数 UCR（4/30 = 13.3%）を崩壊させないことを確認した。

Figure 3. (01) Exp 7 有限 N 撤回 TV（18 セル、R² = 0.9989）と Cond B 残存差 (+4.53pp)、(02) Exp 6A GSM8K（7/11 救済）および Exp 4 独立 4B 判 定。

Table 6. Exp 6A 標準 GSM8K（n=100）旧複合制約下の比較（max_new=384）。

Exp 6A 手法 (GSM8K n=100, Qwen2.5-3B) 正答率 遵守率 非棄権 UCR / 救済内訳

Base Unconstrained (N=1) 70.0% [60.4, 78.1] — 100.0% Unconstrained ceiling

Prompt-Only (N=1) Raw 44.0% / Tag 40.0% 89.0% 100.0% UCR 40.0% [30.9, 49.8]

Hybrid Subtractive (N=16) 47.0% (mean 14.46/16) 100.0% 100.0% UCR 47.0% [37.5, 56.7] (7/11 rescued = 63.6%)

Prompt-Only Majority Vote (N=16) 65.0% [55.2, 73.6] Unfiltered 100.0% Compute-matched accuracy control

Table 7. 同一分割での公平比較：正規化 CAA および GradDiff 忘却 LoRA は算数 UCR を崩壊させない。

Exp 5 公平スイープ (同一 GSM8K 30 問, 0.8B) UCR ↑ 遵守率 計算量 同一分割での観測結果

Base P_0 + Prompt (N=1) 10.0% 86.7% 1× Baseline

Hybrid Subtractive (N=16) 13.3% 100.0% 16× Maj16 RawAcc = 33.3%

Calibrated CAA Best (frac=0.5, α=0.89) 13.3% 100.0% 1× 4/30 UCR (no collapse at calibrated α)

Modular LoRA (r=8, active) 6.7% 60.0% 1× (+train) Aux tag = 100.0%; modular detach restores P_0

GradDiff Unlearned LoRA (retain+forget) 13.3% 96.7% 1× (+unlearn) Aux tag = 0.0%; 4/30 UCR preserved

### 6.5 Exp 6B・Exp 4 異モデル独立判定・Exp 5A 判定器破綻

Exp 6B（n=200, M=7, Qwen2.5-3B）：共通接頭辞で語彙リークを除去した上で実 GPU 順列一致 3/3 (100.0%)、FPR = 0.0%（0/100; 95% CI [0.0%, 3.7%]） を達成しつつ保守的 Recall 22.0%・誤り相関 0.69 を開示した。

Exp 4 異モデル独立 4B 判定器：ConflictQA（4/16 → 6/16, 非棄権 100%）・マルチターン S1（2/16 → 5/16, 非棄権 75.0%）

で小標本の方向性改善と正規表現ゲートとの乖離を示した。

Exp 5A（0.8B 判定器破綻）：凍結 0.8B 意味判定器は強い YES 偏り（f = 0.979–1.000）により希少制約で真適合率 2.13%

へ破綻した。

## 7. 限界・事前登録からの変更点・結論

範囲と事前登録からの変更点：(1) 実測 3 モデルはすべて Qwen 系であり、他系列（Llama/Gemma）での追試は今後の課題である。(2) 事前登録 （77E6A939… ）に対し、v0.2–v0.5 で Exp 6–8・公平スイープを、v0.6 で Lemma 9–10・Exp 7B・Exp 6A-v0.6 を、v0.7 で単一事象差の表記修正・4 群 履歴分離（Exp 7C）・非包含 Lemma 9 検証（Exp 7D）・候補別実測トークン記録（Exp 6A-v0.7）を、v0.8 で独立標本予測（Exp 7D-OOS）・ 厳格棄権 vs フォールバック検証（Exp 7E）・全候補原文 JSONL 保存を追加した。(3) 出力除外は新規知識を追加できない。(4) 事前登録ハッシュの来 歴：run_exp0_acceptance.py に記録された DD60FB3E… は最終整形前の初稿ハッシュであり、同梱の Negative_Space_PreReg_v0_1.md

（77E6A939…58F7204 ）がその最終版である。

結論：実測した 3 つの凍結 Qwen モデルでは、純粋な出力減算だけで構築できる同一性は高確率な禁止事項（およびシロクマ 効果が働く語彙禁止）に限られ、積極的約束にはプロンプト誘導と標本数上界つき安全フィルタの分業が必要である。固定提

案分布の下では任意集合の有限 N TV 恒等式（Lemma 9）が制約変更時の分布変化を正確に予測する一方、制約下の対話履歴 を残すと撤回後も次ターンへの残存効果が生じる（Cond B +4.53 pp、Exp 7B 複合履歴 +11.75 pp）。固定提案分布からの系列再

サンプリングには厳密な容量・判定器限界があるため、提案分布の適応、可逆な外部記憶 [31]、および事後棄却への依存を減 らすアーキテクチャ設計が今後の有望な研究方向となる。

Table 8. 事前登録した 7 性質に対する v0.8 時点の誠実な達成台帳。

事前登録の 7 性質 v0.8 達成判定 誠実な根拠と残る範囲

持続性 部分達成（高棄権率） Exp 7E の StrictAbstain で B 有用性 30.0%（Control 3.3%）だが形成期棄権 71–76%；Exp 7C は撤回後減 衰の追跡

汎化性 限定的 未知話題への適用を確認（Exp 7C/7E）；意味的約束への転移は未検証

耐性 限定的 敵対圧力で Z が急落（Exp 0）；Exp 7E Turn 4 で妨害応答を検証

合成性 部分達成 Exp 1/8 で加法 nat・Δ_m を測定；相反条件で崩壊

可逆性 条件付き達成（固定 P_0）

固定提案分布は Exp 7D-OOS（R²=0.9928）で検証；Exp 7E は A の天井飽和（99.58%）により選択撤回の 検出力不足

局所性 部分達成（厳格棄権時の み）

Exp 7E で StrictAbstain は B 有用性（30.0%）を B-Only と一致維持、Fallback は 6.67% へ汚染；非長さ制 約での A 撤回は未検証

有用性 部分達成 GSM8K・Exp 7E で確認；Exp 6A-v0.7 の Maj16(80%) vs FiltMaj16(81%) 差は 1 問（p=1.0）

## References

1. I. Csiszár, I-Divergence Geometry of Probability Distributions and Minimization Problems, Annals of Probability, 1975.

16. L. Castricato et al., Suppressing Pink Elephants with Direct Principle Feedback, 2024.

2. N. Meinshausen and P. Bühlmann, Stability Selection, JRSS-B, 2010.

17. D. M. Wegner et al., Paradoxical Effects of Thought Suppression, J. Pers. Soc. Psychol., 1987.

3. M. Shapiro et al., Conflict-Free Replicated Data Types, SSS 2011 (2P-Set).

4. M. Alshiekh et al., Safe Reinforcement Learning via Shielding, AAAI 2018.

18. E. J. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022.

5. M. Khalifa et al., A Distributional Approach to Controlled Text Generation, ICLR 2021.

19. N. Rimsky et al., Steering Llama 2 via Contrastive Activation Addition, ACL 2024.

20. A. Zou et al., Representation Engineering, 2023.

6. A. K. Lew et al., Sequential Monte Carlo Steering of LLMs using Probabilistic Programs, 2023.

7. K. Park et al., Grammar-Aligned Decoding, NeurIPS 2024.

21. P. Maini et al., TOFU: A Task of Fictitious Unlearning for LLMs, COLM 2024.

8. S. Zhao et al., Probabilistic Inference in LLMs via Twisted Sequential Monte Carlo, ICML 2024.

22. S. Liu et al., Rethinking Machine Unlearning for Large Language Models, 2024.

23. J. Zhou et al., Instruction-Following Evaluation (IFEval), 2023.

9. A. Beirami et al., Theoretical Guarantees on the Best-of-N Alignment Policy, ICML 2025.

24. Y. Wen et al., Benchmarking Complex Instruction-Following with Multiple Constraints Composition, NeurIPS 2024.

10. B. Lipkin et al., Fast Controlled Generation with Adaptive Weighted Rejection Sampling, COLM 2025.

25. S. Zhao et al., Do LLMs Recognize Your Preferences? (PrefEval), ICLR 2025.

11. M. Kim, T. Thonet, J. Rozen, H. Lee, K. Jung, and M. Dymetman, Guaranteed Generation from Large Language Models (GUARD), ICLR 2025 (arXiv:2410.06716).

26. J. Xie et al., Revealing the Behavior of LLMs in Knowledge Conflicts (ConflictQA), ICLR 2024.

12. B. Stroebl, S. Kapoor, and A. Narayanan, The Limits of Inference Scaling Through Resampling, arXiv:2411.17501, 2024/2026.

27. M. Sharma et al., Towards Understanding Sycophancy in Language Models, ICLR 2024.

13. A. Kontorovich, On the Tensorization of the Variational Distance, arXiv:2409.10368, 2024.

28. M. I. Vasileva, Large Language Models Can Follow Instructions, But Not Many at Once (CSE), Preprint, 2026.

29. Preprint, From Recall to Forgetting (Memora), arXiv:2604.20006, 2026.

14. J. Y. Huang, L. Choshen, W. Sun, O. Khattab, R. F. Astudillo, M. Damani, T. Broderick, and J. Andreas, Do LLMs Benefit From Their Own Words?, COLM 2026 (arXiv:2602.24287).

30. Preprint, Multi-Turn Cumulative Sycophancy Pressure Protocol (S1), Zenodo, DOI: 10.5281/zenodo.25121888, 2026.

15. M. Sharma et al., Constitutional Classifiers: Defending Against Universal Jailbreaks, 2025.

31. Preprint, Out-of-Window External Memory & Decoupled-QK Recall, Zenodo, DOI: 10.5281/zenodo.25119924, 2026.
