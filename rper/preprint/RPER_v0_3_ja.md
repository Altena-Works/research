---
title: "Revocable Paged-Exact Residual (RPER)"
topic: "rper"
version: "v0.3"
lang: "ja"
pdf: "RPER_v0_3_ja.pdf"
lean: "../lean/RPER_Proofs.lean"
lean_theorems: [coord_envelope_le, minmax_envelope_sound, minmax_envelope_block_upper_bound, no_valid_archive_within_window, rper_exact_non_degradation_within_window, revocation_zero_leakage, revocation_locality, revocation_exact_restoration, stabilized_lora_zero_init_B_identity, stabilized_lora_zero_init_alpha_identity, stabilized_lora_exact_revocation, rper_archive_strict_causality, rper_valid_archive_block_strict_causality]
keywords: [rper, 2d-paged-retrieval, envelope-pruning, kv-cache, provenance, revocation, lean4]
---

# Revocable Paged-Exact Residual (RPER)

学習不要な準二乗長文脈アテンションと 1-Bit 可逆記憶撤回の実証および形式検証

プレプリント v0.3 · 2026年12月 · Concept DOI: 10.5281/zenodo.25142881 · Lean 4.36.0 形式証明付属

要旨 (ABSTRACT)

標準的な Transformer は計算量の二乗増大と KV キャッシュ VRAM の線形増大に制約される一方、スライディング窓や固定状態 モデルは窓外の逐語的想起を失い、過去の事実を内部状態へ不可逆的に絡ませる。先行研究（DOI: 10.5281/zenodo.25126887 ） で示した「出力除外のみでは内部記憶の履歴絡み合いを解消できない」という限界を突破するため、本稿ではハイブリッドおよび 純粋 Transformer の双方・複数モデル系列へ学習ゼロで適用可能な Revocable Paged-Exact Residual (RPER) を提案する。 RPER は GPU KV キャッシュを O(1)（ローカル窓 W=512＋Pinned Block 0）へ固定し、元 RoPE 適用済みの冷 KV ブロック （B=32）をピン留めホスト RAM へ無損失アーカイブしつつ、GPU 上の軽量な Min/Max Key Envelope 上界と Per-KV-Head 独 立選択 により Joint Softmax 統合し、撤回ブロックのスコアを −∞ にマスクする単一パス（N=1）の 1-Bit 内部記憶撤回を実現す る。Qwen・Llama 両系列の凍結 4 バックボーン（Qwen3.5-0.8B , Qwen2.5-3B-Instruct , Qwen3.5-4B , SmolLM2-135M ）におい て、(1) 全 4 モデルで T=512 厳密非劣化（ΔPPL = +0.0000）および T=1536 WikiText-2 PPL の大幅回復（Llama 系 SmolLM2-

135M で −74.36、36 層 Pure Transformer 3B で −31.21、Hybrid 0.8B で −5.10、4B で −2.30）、(2) 2k→128k（64 倍長）で GPU 増わずか +47.2 MB（Full 比 1/53）かつ 128k で 39.2 倍高速（深度 5%–92% 掃引 n=10 平均 34.7 倍高速・S-NIAH 70.0%）、(3) 36 層 Pure Transformer（Per-KV-Head k=16）で 4k/8k/16k 全点 S-NIAH 100.0%・自然 Wikipedia 長文 QA (4k, n=12) 100.0%・撤回漏洩 0.0%・局所性 100.0%・完全復元 100.0%、(4) スクラッチ 3-seed 追加パラメータ 0 での非劣化 （Transformer 比 −0.214 BPC）、(5) 厳密等 KV 予算（1,056 tok/head）4 方式直接対決で Quest-Shared の 16k 崩壊（0%）を +100 pp 上回り、InfLLM-Mean と同率 100%・同速を保ちつつ T=1536 PPL 優位（−0.031）・最悪ケース上界・1-Bit 厳密撤回を同 時達成、(6) 直交可逆アダプタのビット完全復帰（max|logit_diff|=0.0 ）を実証し、5 定理を Lean 4.36.0 で形式証明した。

## 1. 背景とアーキテクチャ位置づけ

単一 GPU 上での長文脈運用は、計算量・VRAM 増大、窓外想起の喪失、可逆な記憶制御の欠如という三律背反に直面する。先行 研究（DOI: 10.5281/zenodo.25126887 ）は、出力層の減算フィルタのみでは内部状態の履歴絡み合いを除去できず、制約情報量に 対して棄却コストが指数増大することを示した。

本稿はこのボトルネックをアテンション層内部から解決する RPER を提案する。RPER は階層的チャンク化（PHOTON 等）と直 交に結合可能であり、定数 VRAM 動作状態・無損失外部アーカイブ・単一パス 1-Bit 記憶撤回・可逆低ランク適応を学習ゼロで統 合する。

図 1. RPER アーキテクチャ全体像。Panel 01 は GPU KV 状態を O(1) へ固定。Panel 02 は元 RoPE 冷 KV をホスト RAM へ退避し、Min/Max Key Envelope （定理 1）と 1-Bit 可逆ブロックマスク（定理 3）で Joint Softmax 統合。Panel 03 は直交するビット完全可逆アダプタ（定理 4）を示す。

## 2. アーキテクチャと Lean 4.36.0 形式保証

### 2.1 元 RoPE 保持 Joint Softmax と Per-KV-Head Envelope ルーティング

ローカル窓 W=512・ブロック長 B=32 とし、冷 KV ブロックをピン留め CPU RAM へ退避しつつ Block 0（Attention Sinks）を GPU 常駐させる。GPU 側にはブロックごとの座標別包絡線 (kmin,b, kmax,b)（約 2 KB/ブロック）のみを保持し、ブロック内最大

内積の厳密上界を 2 回の標準行列積で計算する：

score(qt, b) = Σd max(qt,d · kmin,b,d, qt,d · kmax,b,d) = ⟨ReLU(qt), kmax,b⟩ + ⟨−ReLU(−qt), kmin,b⟩

KV ヘッド単位の独立 Top-k 選択（Per-KV-Head ルーティング）により多ヘッド間の干渉を防ぎ、取得したブロックをローカ ル窓・Block 0 と単一 Joint Softmax で統合することで、バックボーン本来の 1.0× ロジット尺度を学習ゼロで保存する。

### 2.2 単一パス 1-Bit 可逆ブロックマスクと 5 定理の形式証明

可逆状態 RevocationState = (added, revoked) により撤回ブロックのスコアを Top-k 前に −∞ へ固定する（restoreBlock を省 略すれば単調 2P-Set）。独立 Lean 4.36.0 ファイル RPER_4D_Proofs.lean （535 行、Mathlib 不使用、0 sorry 、0 custom

axioms ）にて表 5 の 5 定理を機械検証した。

表 5: 独立 Lean 4.36.0 形式構造証明（`RPER_4D_Proofs.lean`, 535 行, 終了コード 0）。

Lean 4.36.0 定理（`RPER4D`） 証明済み構造保証（`0 sorry`, `0 custom axioms`, Mathlib 不 使用） 実測対応

128k & 36層 16k で S-

Thm 1: `minmax_envelope_block_upper_bound` 任意の LinearOrderedCommRing 上で ∀k∈B, ⟨q,k⟩ ≤ Σ_d

max(q_d·k_min[d], q_d·k_max[d])

NIAH 100%

Thm 2: `rper_exact_non_degradation_within_window` T ≤ W ではアーカイブ集合が空となり Joint Softmax ≡ ローカル窓ア テンション

全 4 モデルで ΔPPL = +0.0000

Thm 3:

1-bit `RevocationState`：撤回寄与 = 0・非撤回不変・マスク解

0.0% 漏洩・100% 局所性・

`revocation_{zero_leakage,locality,exact_restoration}`

除で厳密復元

100% 復元

Thm 4: `stabilized_lora_{zero_init_*,exact_revocation}` ゼロ初期化（B=0 または α=0）およびデタッチ（`active=false`） で W_eff(x)=W_0(x)

max|logit_diff| = 0.00000000

Thm 5: `rper_valid_archive_block_strict_causality` 参照可能な全アーカイブブロック内トークン j が厳密因果性 j < t を

満たす 未来リーク完全ゼロ

## 3. 実験評価

全 GPU 実験は単一の NVIDIA RTX 4080（16 GB VRAM, bfloat16 ）上で実行した。

### 3.1 他系列横断（Qwen＋Llama）ゼロ学習非劣化と PPL 回復

表 1 の通り、Qwen 系列 3 モデルに加え Llama アーキテクチャの SmolLM2-135M （30 層純 Transformer）でも T=512 の劣化は厳 密に Δ = +0.0000。T=1536 では SmolLM2-135M で −74.36 PPL（92.15 → 17.79、Full 17.45 に肉薄）、36 層 Qwen2.5-3B で −31.21 PPL を学習ゼロで回復しつつ、VRAM 増加を 24×〜36× 削減した。

表 1: ゼロ学習・他系列横断（Qwen＋Llama）WikiText-2 PPL 回復および GPU VRAM 増加量（学習 0 step）。

モデル（系列・アーキテクチャ） T=512 W512

T=512 RPER

Δ (T=512)

T=1536 W512 T=1536 RPER T=1536 Full VRAM 増 (RPER / Full)

Qwen3.5-0.8B (Qwen · 3:1 Hybrid, 6 Attn) 23.5743 23.5743 +0.0000 26.4019 21.2976 (-5.10) 20.0072 +5.2 / +166.5 MB (32×, 2k→16k)

Qwen2.5-3B-Instruct (Qwen · Pure

TF, 36 Attn) 11.1793 11.1793 +0.0000 41.2128 10.0015

(-31.21) 9.5621 +15.7 / +516.4 MB (33×,

2k→16k)

Qwen3.5-4B (Qwen · 3:1 Hybrid, 8 Attn) 12.3743 12.3743 +0.0000 14.5805 12.2780 (-2.30) 11.7387 +14.0 / +510.6 MB (36×, 2k→16k)

SmolLM2-135M (Llama · Pure TF,

30 Attn) 22.2327 22.2327 +0.0000 92.1518 17.7948

(-74.36) 17.4506 +5.8 / +139.3 MB (24×,

2k→8k)

### 3.2 2k → 128k 直接比較・39.2 倍逆転・深度掃引 n=10 統計確証

表 2・図 2 の通り、凍結 Qwen3.5-0.8B で 2k→128k（64 倍長）の GPU VRAM 増はわずか +47.2 MB（Full +2,496 MB の 1/53）。64k で速度逆転し、128k で 39.2 倍高速（6,204 vs 158 tok/s）を達成した。さらに 128k 全体（深度 5%〜92%）を掃引 した n=10 検証でも Peak VRAM は 2,014.9 MB 完全一定、平均 5,494.4 tok/s（34.7 倍高速）・S-NIAH 70.0%（Window-512 は 0.0%）を確認した。

| （ | restoreBlock |  |  | を省 |
| --- | --- | --- | --- | --- |
| 0 sorry |  | 、 | 0 custom |  |

表 2: 凍結 Qwen3.5-0.8B 上での 2k→128k 直接比較および深度掃引 n=10 統計確認（RTX 4080, 学習 0 step）。*Stage 1 n=12；†Stage 1 は Full 未計測。

系列長 T RPER S-NIAH W512 S-NIAH Full S-NIAH RPER Peak VRAM Full Peak VRAM RPER tok/s Full tok/s 速度比

2,048 100.0%* 0.0% —† 1,967.7 MB 1,974.4 MB 3,651.3 4,318.4 0.85×

4,096 100.0% 0.0% 100.0% 1,968.4 MB 1,997.9 MB 5,198.3 6,389.4 0.81×

8,192 100.0% 0.0% 100.0% 1,969.9 MB 2,044.9 MB 6,316.5 7,589.5 0.83×

16,384 100.0% 0.0% 100.0% 1,972.9 MB 2,140.9 MB 6,937.2 8,829.8 0.79×

32,768 100.0% 0.0% 100.0% 1,978.9 MB 2,406.6 MB 7,338.7 8,602.0 0.85×

65,536 75.0% 0.0% 100.0% 1,990.9 MB 3,094.6 MB 7,062.3 6,990.4 1.01×

131,072 (固定深度) 100.0% (n=2) 0.0% 100.0% 2,014.9 MB (+47.2) 4,470.6 MB (+2,496) 6,204.4 158.2 39.2×

131,072 (深度 5–92%) 70.0% (n=10) 0.0% — 2,014.9 MB (一定) 4,470.6 MB 5,494.4 158.2 34.7×

図 2. (01) Qwen3.5-0.8B の 2k→128k Peak GPU VRAM 推移（+47.2 MB 対 +2,496 MB）。(02) 64k での速度逆転と 128k での 39.2× 高速化。(03) 凍

結 3 バックボーンでのゼロ学習 T=1536 WikiText-2 PPL 回復（Llama 系は表 1）。

### 3.3 Per-KV-Head k=16 突破・自然 Wikipedia 長文 QA・1-Bit 記憶撤回

表 3 の通り、36 層純 Transformer（Qwen2.5-3B-Instruct ）では Shared-Head で 8k–16k が 0.0% だったのに対し、Per-KV- Head k=16 とすることで 4k・8k・16k 全点で S-NIAH 100.0%、さらに T=4k 1-Bit 撤回でも 有効 100.0%・撤回漏洩 0.0%・ 非撤回局所性 100.0%・完全復元 100.0% を達成した。さらに合成ディストラクタではない 自然 Wikipedia 長文 QA（T=4k, n=12 実記事）でも、RPER は Qwen3.5-0.8B ・Qwen2.5-3B の双方で 100.0%（Window-512 は 0.0%、Full Attention 100.0% と 完全一致）を記録した。

表 3: Shared-Head 対 Per-KV-Head・k 予算アブレーション、自然 Wikipedia 長文 QA（T=4k, n=12; Full Attn=100.0%）、および単一パス 1-Bit 記憶 撤回（T=4k）。

モデル ルーティング方式・予算 k 4k S- NIAH

8k S- NIAH

16k S- NIAH

自然 Wiki QA (4k, n=12)

撤回 A 漏 洩

非撤回 B 局所 性 復元 A

Qwen3.5-0.8B Shared-Head (k=4)* 100.0% 100.0% 100.0% 100.0% (W512: 0%) 0.0% 100.0% 100.0%

Qwen3.5-4B Shared-Head (k=4, n=6) 0.0% 0.0% 0.0% — 0.0% 16.7% 0.0%

Qwen3.5-4B Per-KV-Head (k=8, n=6) 66.7% 66.7% 100.0% — 0.0% 100.0% 50.0% (相対 100%)

Qwen2.5-3B (Pure)

Shared-Head (k=8, n=6) 33.3% 0.0% 0.0% — 0.0% 100.0% 66.7%

Qwen2.5-3B (Pure)

Per-KV-Head (k=8, n=6) 100.0% 50.0% 50.0% — 0.0% 100.0% 83.3% (相対 100%)

Qwen2.5-3B (Pure)

Per-KV-Head (k=16, n=6) 100.0% 100.0% 100.0% 100.0% (W512: 0%) 0.0% 100.0% 100.0%

図 3. (01) Qwen3.5-0.8B （T=4k, n=10）での単一パス 1-Bit 撤回（漏洩 0.0%・局所性 100.0%・復元 100.0%）。(02) スクラッチ 3-Seed 4-Arm BPC 比

較（15.49M, 統一 10% warmup, 追加パラメータ 0）。

### 3.4 厳密等 KV 予算（1,056 tok/head）での 4 方式直接対決

KV 予算差を完全に排除するため、表 3B では凍結 Qwen2.5-3B-Instruct 上で全 4 方式を厳密に 1,056 tok/head に揃え比較し た。(1) StreamingLLM は局所窓 W=1024 により T=1536 PPL=5.8483 となる一方、長距離想起は 0.0% である。(2) 全ヘッド共有 の Quest-Shared は 4k (66.7%) → 8k (33.3%) → 16k (0.0%) へと完全崩壊し、Min/Max 包絡線で 100% 想起を保つには Per- KV-Head 独立選択（+100.0 pp）が不可欠であることが実証された。(3) InfLLM-Mean とは S-NIAH（100%）および 16k 速度 （2,417 対 2,414 tok/s）で同率となることを誠実に明記しつつ、RPER Per-KV-Head は T=1536 PPL で −0.031 優位（5.9324 対 5.9634）であるうえ、平均鍵では原理的に得られない最悪ケース Min/Max 上界保証（定理 1）と単一パス 1-Bit 厳密撤回（0% 漏洩・100% 局所性・100% 復元；定理 3）を同一予算・同一速度で具備する。

表 3B (v0.3): 厳密等 KV 予算（1,056 tok/head）4 方式直接対決（凍結 Qwen2.5-3B-Instruct, 各 T 同一 6 問）。†連続 1,536 tok ストリーム接頭辞 の PPL（表 1 の複数スパン分割とは評価分割が異なる）。

T=1536

方式（全方式 1,056 tok/head 厳密固定）

4k S- NIAH

8k S- NIAH

16k S- NIAH 16k 速度 (VRAM) 1-Bit 厳密撤回

PPL†

StreamingLLM (Sink=32 + W=1024) 5.8483 0.0% 0.0% 0.0% 8,144 tok/s (6.26 GB) 不可

Quest-Shared (W=512 + Top-16×32 共有 Min/Max) 5.9275 66.7% 33.3% 0.0% 2,422 tok/s (6.30 GB) 非定義

InfLLM-Mean (W=512 + Top-16×32 共有平 均鍵) 5.9634 100.0% 100.0% 100.0% 2,417 tok/s (6.30 GB) 非定義

RPER Per-KV-Head (W=512 + Top-16×32 独立) 5.9324 100.0% 100.0% 100.0% 2,414 tok/s (6.30 GB)

0%漏洩 / 100%局所 / 100%復元

## 4. スクラッチ 3-Seed 4-Arm 統制比較

Lossless UTF-8 WikiText-2 上の 15.49M パラメータ 4 構成（3 seed・統一 10% warmup・1,000 steps）において、RPER Hybrid （Hybrid 3:1 比 追加パラメータ +0）は BPC256 = 2.2764 ± 0.0535 / BPC512 = 2.2696 ± 0.0529 を達成し、全 3 seed で純 Transformer を −0.2141 BPC512 上回り、Full Attention 3:1 Hybrid（2.2755）に対しても非劣化を確認した（表 4・図 3 Panel 02）。

表 4: Stage 3 スクラッチ 3-Seed（42, 123, 2026）4-Arm 統制比較（Lossless UTF-8 WikiText-2, 1,000 steps）。

アーキテクチャ (15.49M, 統一 10% Warmup) 総パラメータ 追加パラメータ BPC256 (3-Seed 平均 ±SD)

BPC512 (2×外挿 平均 ±SD) 対 Transformer

Transformer (Full RoPE Attn) 15,465,856 — 2.4485 ± 0.0284 2.4837 ± 0.0274 ベースライン

Hybrid 3:1 (Full Attn) 15,488,932 +0.15% 2.2799 ± 0.0648 2.2755 ± 0.0631 -0.2082 BPC512

Hybrid 3:1 SW (等メモリ W=128) 15,488,932 +0.15% 2.2728 ± 0.0558 2.2643 ± 0.0559 -0.2194 BPC512

RPER Hybrid (W=128 + Envelope) 15,488,932 Hybrid 比 +0.00% 2.2764 ± 0.0535 2.2696 ± 0.0529 -0.2141 BPC512

| 。(1) | StreamingLLM |  |
| --- | --- | --- |
| Quest-Shared |  | は 4 |

| れた。(3) | InfLLM-Mean |  |
| --- | --- | --- |
| RPER Per-KV-Head |  | は T |

## 5. 直交するビット完全可逆アダプタ検証（Stage 2）

Qwen2.5-3B-Instruct へゼロ初期化・Frobenius クリップ付きランク 8 LoRA（定理 4）を装着し Verified-STaR（Zelikman et al., 2022; 76/80 検証済みトレース）で蒸留した結果、GSM8K テスト 50 問は 62.0% → 64.0%（Pass@8=88.0%, 正確 McNemar b=6, c=5, p=1.0 — 有意差未満と誠実記載）、OOD PPL 変化 +0.0523 に留まった。LoRA 有効下でも RPER の T=4k 1-Bit 撤回は 0.0% 漏洩を維持し（Fact A 75.0%; n=4 質問形式での Fact B 0.0% は表 3 の完了形式 100.0% と対比）、デタッチにより

max|logit_diff| = 0.00000000 でビット完全復帰した。

## 6. 関連研究と誠実な限界（Honest Limitations）

関連研究： Min/Max Key Envelope は Quest（Tang et al., 2024）および Attention Sinks（Xiao et al., 2024）に立脚し、非可逆 KV 破棄（H2O）や圧縮状態（Infini-attention, Titans）と異なり無損失ページ・1-Bit 撤回・Lean 4 形式保証を統合する。特に MES- MoE（Zenodo:25129971, 2026）はスクラッチ学習による異種 $O(1)$ 動作記憶（NoPE スロット＋Householder 反射テンソル 積、Rust+CUDA で 128k 83k tok/s）の直交分業を実現しており、「高速圧縮動作記憶（MES-MoE）対 学習不要の無損失・可逆エ ピソード記憶（RPER）」として完全に相補的である（GDN/Mamba-2 基盤: Yang et al., 2024; Dao & Gu, 2024）。

誠実な限界： (1) 128k 中間深度と平坦 O(T/B) 索引： k=4 の 128k 深度掃引 n=10 は 70.0%（中間深度で 3 失点）であり、超長文では 階層的セッション索引が今後の課題となる。(2) スクラッチ窓外想起： Stage 3 の 1,000 step byte-level では全 4 アームで T=512 合成 想起が未収束（0–3%）。(3) カーネル実装： GDN 層は Windows PyTorch フォールバックであり、融合 Triton/CUDA 包絡線カーネル は今後の課題。(4) Stage 2 検出力： 推論有意向上ではなく直交性・ビット完全可逆性の実証（McNemar p=1.0）。

## 7. 結論

本稿は RPER により、Qwen・Llama 両系列の凍結 4 バックボーンを学習ゼロで O(1) GPU KV・128k 対応（39.2× 高速化・自然 Wikipedia 長文 QA 100%・36 層純 Transformer 16k 100%・1-Bit 撤回 0.0% 漏洩）へ拡張できることを実測と Lean 4.36.0 証明で示した。単一パス 1-Bit 誤記憶隔離（定理 3）とビット完全ロールバック（定理 4）は、2D 階層長期固定化（Paper 3）およ び崩壊しない閉ループ再帰的自己改良（Input_n + Output_{n-1} → Output_n , Paper 4）の安全基盤を与える。

## 参考文献

1. Tang, J., Zhao, Y., Zhu, K., Xiao, G., Kasikci, B., & Han, S. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. ICML 2024.

2. Xiao, C., Zhang, P., Han, X., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., & Sun, M. (2024). InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory. NeurIPS 2024.

3. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. ICLR 2024.

4. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule. arXiv:2412.06464.

5. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2). ICML 2024.

6. Zhang, Z., et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 2023.

7. Munkhdalai, T., Faruqui, M., & Gopal, S. (2024). Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention. arXiv:2404.07143.

8. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to Memorize at Test Time. arXiv:2501.00663.

9. Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022). STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022.

10. MES-MoE Authors (2026). MES-MoE: Orthogonal Division of Labor Between Episodic Slot Banks and Householder Tensor-Product States in Constant-Memory Language Models. Zenodo:25129971.

11. 前提論文 (2026). Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion. Zenodo, DOI: 10.5281/zenodo.25126887.
