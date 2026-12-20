---
title: "深層線形再帰モデルにおける多層厳密文脈削除のホッケースティック障害とブロック下三角モノイド持ち上げ"
version: "v0.1"
language: "ja"
topic: "erlang-multilayer-excision"
date: "2026-12"
lean_file: "erlang-multilayer-excision/lean/Erlang_Multilayer_Excision_Proofs.lean"
lean_theorems: 48
keywords: ["state-space-models", "context-excision", "hockey-stick-obstruction", "mixed-source-envelope", "erlang-wavefront", "block-triangular-monoid", "padded-segment-tree", "lean4"]
---

# 深層線形再帰モデルにおける多層厳密文脈削除のホッケースティック障害とブロック下三角モノイド持ち上げ (v0.1)

## 概要
Mamba-2 や Gated DeltaNet などの線形再帰モデルにおいて、最新の Prefix-Monoid Excision（PME）[1] は単層の厳密文脈削除を `O(log T)` で実現したものの、多層積上げ時には上層に `~1e-1` の**多層強制残差**が残る。本稿は **独立 Lean 4.36.0 全 48 定理（`0 sorry`, Mathlib 非依存）** と決定論的 CPU 検証により以下 3 点を確立した：
1. **一般初期残差分解と有理離散 Erlang 最頻値**: 均一減衰スカラー線形カスケードにおいて、削除に伴う強制残差を削除境界の発生層 `j`（有効深さ `q=l-j`）に応じた離散 Erlang 成分の重ね合わせとして厳密分解し、最頻値 `u_q* = floor(q*gamma/(1-gamma))` と同率条件を証明した（全 `77` 有理構成で誤差ゼロ）。
2. **有限長ホッケースティック則と鋭い混合源包絡**: 有限長 `S=T-r` 接尾辞において、ホッケースティック則 `R_l(H,S) = C(H+l-2,l-1)/C(S+l-2,l-1)`（厳密端点 `R(0,S)=0`, `R(S,S)=1`）は第 1 層単独残差源で厳密成立し、非負境界残差の任意の重ね合わせに対して除去率の達成可能な最小値を与える（`R_l(H,S) <= R_l^mix(H,S) <= H/S`；有理厳密全 `497,344` 例で誤差ゼロ；有限反例 `(3,2,1,(1,1)) -> 2/5` vs 単一源 `1/3`）。12 層・`S=960` の半減再実行長範囲は `[480, 902]`（最悪 **902/960 = 93.96%**、等終端重み `844`、漸近極限 `93.89%`）。非線形 12 層 Gated-DeltaNet でも定性的に類似した残存が観測され、`gamma=0.999` では `80.0%` 再実行後も Layer-12 相対誤差 `5.31e-02`（全層最大 `5.31e-02`）が残る。
3. **認証済み実行可能パディング木による任意区間持ち上げ**: 容量 `N=2^ceil(log2 T)` の単位元パディング済み不変セグメント木上で接頭辞 `[0, l)`・境界 `B=min(W-1,T-r)` 葉・**パディング接尾辞 `[r+B, N)`** を合成する実行可能クエリ `exciseTree` について、厳密一致と高々 `2*ceil(log2 T)+B+1` 合成の両方を同一 Lean 定義上で証明した（反例 `T=255, [63,65), W=1` では非パディング終点 `T` が `18 > 17` 合成となる一方、パディング終点 `N` は `12 <= 17`）。整数厳密 **2,862,208 区間クエリ**＋**52,352 任意区間削除（誤差 0）**・Lean–Python 実行トレース一致・12 層 FP64 全 **1,920 クエリ（46,080 層検査、最大スケール残差 `2.07e-14`）**を通過し、単一スレッド CPU 実測 `T=16,384` で **55.5x**（`0.731 ms` vs. `40.59 ms`、FLOP 比 `23.79x`、`588 MiB`）を達成した。

## 1. 先行研究比較（Table 1）
| 手法・先行研究 | クエリ計算量 | 深層 L 層厳密性 (gamma -> 1) | 特異 det(A_t)=0 | 強制残差理論 |
| :--- | :---: | :---: | :---: | :--- |
| Subtract or Replay? [2] (2026年7月) | O(T) 再実行 | O(T) 全再実行でのみ厳密 | 可 | 結合減算の破綻 |
| Prefix-Monoid Excision [1] (2026年12月) | 単層 O(b log_b T) | 不可（上層 ~1e-1 残差） | 可 | 経験的監査のみ |
| 打ち切り接尾辞再実行 (H < S) | O(H + log T) | **最悪ホッケースティック包絡（非負カスケード）** | 可 | **厳密証明（E1–E2）** |
| **ブロック下三角持ち上げ（提案）** | **<=2*ceil(log2 T)+B+1 合成（パディング）** | **代数的厳密（46K 検査最大 2.07e-14）** | **可（beta=1 検証済）** | **Erlang-l＋混合包絡＋持ち上げ** |

## 2. 認証済み不変木定理・実測結果（Table 2）と Lean 4.36.0 定理群（Table 3）
- **物理カスケード–再実行ブリッジ (`scaledCascade_source_superposition`, `scaledReplay_tail_exact`, `scaledReplay_sourcewise_exact`, `scaledReplay_mixture_envelope`)**: `delta_j(0)=d_j`, `delta_1(n+1)=gamma*delta_1(n)`, `delta_j(n+1)=gamma*delta_j(n)+delta_{j-1}(n+1)` の厳密解 `delta_l(n)=gamma^n*sum d_j C(n+l-j-1,l-j)`（状態応答深さ `q=l-j` 対流入強制深さ `k=l-j-1`）から、接尾辞再実行 `e_l(H)=0`（`d_l` 消滅）, `e_l(n+1)=gamma*e_l(n)+delta_{l-1}(n+1)` が `E_l(H,S)=gamma^S*(A_l(S)-A_l(H))` へ帰着し、共通減衰 `gamma^S` が正規化除去率から厳密相殺される（有理厳密 `825,360` 再実行例・対象層不変性 120 件・9 必須検証・2 陰性対照で誤差 0）。
- **認証済み不変木削除定理 (`paddedTree_excision_exact`, `paddedTree_excision_cost`)**: `T >= 1, W >= 1, h = ceil(log2 T), N = 2^h, 0 <= l <= r <= T` に対し、未使用葉 `[T, N)` を恒等写像でパディングした不変木上のクエリ `exciseTree`（キャッシュ済み `[0,l)` ＋境界 `B` 葉＋**パディング済み `[r+B, N)`**）は任意の初期状態・任意層数 `L` で厳密一致し、高々 `2h+B+1` 回の非自明合成で完了する。Lean は同一の実行可能クエリ定義上で反事実一致と順序付き合成回数を形式認証し、対数時間行列クエリ計算量は NumPy 実装で実体化・独立検証された事前計算アフィン節点要約を仮定する。対角ブロック一般行列式は `det(gamma*(I - beta*k k^T)) = gamma^d*(1 - beta*||k||_2^2)`（非零鍵の単位正規化 `||k||_2=1`、零鍵時は `A=gamma*I`）。
- **残差定義**: 行列状態 DeltaNet `eps_Delta,l = ||S_hat_l - S_cf_l||_F / (||S_cf_l||_F + 1e-15)`、持ち上げベクトル状態 `eps_lift,l = ||z_hat_l - z_cf_l||_2 / max(1, ||z_cf_l||_2)`。
- **DeltaNet (`L=12`, 単一シード観測)**: `gamma=0.94` 単純 PME `max=5.95e-16`；`gamma=0.985` 53.3% 再実行 `L12=1.51e-04`；`gamma=0.999` 単純 PME `max=1.25e-01`・80.0% 再実行 `L12=5.31e-02`（全層最大 `5.31e-02`）。
- **不変パディング木持ち上げ (`L=12, W=4`, 非整列 `[129,193)`, `10` 合成)**: `gamma=0.999, beta=0.8 -> max=1.43e-15`；直交鏡映対角 `gamma=1.0, beta=2.0 -> max=8.58e-15`；特異直交射影 `gamma=1.0, beta=1.0 -> max=1.14e-15`（冪等性 `<= 3.87e-16`）。
- **CPU 実測レイテンシ（単一スレッド, 31 回中央値, `W=4, D=48`, 非整列 `[129,193)`、境界 FLOP 整合）**: `T=256`: `1.11x`（FLOP 比 `0.17x`, `9.19 MiB`）、`T=1024`: `3.62x`（FLOP 比 `1.71x`, `36.75 MiB`）、`T=4096`: `14.6x`（FLOP 比 `6.69x`）、`T=16,384`: **`55.5x`**（`0.731 ms` vs `40.59 ms`、FLOP 比 `23.79x`、`588 MiB`）。
- **非線形深さ–ピーク相関（分離報告）**: 恒等遷移削除の非残差 12 層 SiLU SSM（`gamma=0.94`, 0 始まりピーク vs 整数モード）で `r^2 = 0.9677`。
- **Lean 4.36.0 全 48 定理（自動集計）**: E1 (1): `pow_decay_cancellation`; E2 (24): `choose_zero_right`, `choose_succ_succ`, `cascadeCoeff_eq_binom`, `hockey_stick_identity`, `hockey_stick_prefix_exact`, `choose_mono_left`, `hockey_stick_tail_exact`, `hockey_stick_endpoint_zero`, `hockey_stick_endpoint_full`, `hockey_stick_removal_lower_bound`, `hockey_stick_removal_upper_bound`, `hockey_stick_halving_necessary`, `cascade_source_superposition`, `cascade_mixed_tail_exact`, `hockey_stick_depth_antitone`, `hockey_stick_mixture_lower_bound`, `hockey_stick_mixture_upper_bound`, `hockey_stick_mixture_extremizers`, `erlang_mode_ratio_iff`, `erlang_rightmost_mode`, `scaledCascade_source_superposition`, `scaledReplay_tail_exact`, `scaledReplay_sourcewise_exact`, `scaledReplay_mixture_envelope`; E3 (23): `blockTri2_mul_assoc`, `blockTri2_id_mul`, `blockTri2_mul_id`, `affineTri2_comp_assoc`, `affineTri2_comp_id_left`, `affineTri2_comp_id_right`, `affineTri2_eval_comp`, `affineTri2_excision_exact_eq_counterfactual`, `local_window_boundary_isolation`, `lowerCausal_id`, `lowerCausal_comp`, `rollout_append`, `localStem_suffix_shift`, `arbitrarySpan_excision_exact`, `canonicalCover_composition_bound`, `paddedTree_node_correct`, `orderedFold_composition_count`, `paddedTree_query_cover_count`, `paddedTree_query_exact`, `paddedTree_suffix_identity`, `paddedTree_lowerCausal`, `paddedTree_excision_exact`, `paddedTree_excision_cost`.

## 3. 限界と結論
- **限界**: (1) 既存非線形 LLM への無再学習差し替えは不可であり 1B+ LM 表現力検証は今後の GPU 課題。(2) 密行列 `D=Ld` セグメント木は `O(TD^3)` 構築・`O(TD^2)` 記憶・`O((B+log T)D^3)` クエリを要し、ブロック二重対角葉の積は一般に下三角を埋めるため帯行列圧縮には別途の閉包構造が要る。(3) 混合源包絡は均一 `gamma` カスケードの非負残差を仮定し、符号付き残差では相殺により正規化除去率が未定義となり得る。非線形 DeltaNet は単一シード観測。(4) Lean 4 は厳密写像上の実行可能木アルゴリズムを検証し、NumPy 実装と IEEE-754 丸めは経験的回帰で検証する。
- **結論**: 一般初期残差分解・有理離散 Erlang 最頻値・鋭い混合源包絡・認証済み実行可能パディング木削除定理を全 48 定理・`2,862,208` 全区間クエリ＋`497,344` 混合源＋`52,352` 任意区間整数検証・`T=16K` 実測 `55.5x` 高速化とともに確立した。

## References
1. A. Shuravin, *Prefix-Monoid Excision*, alphaXiv, Dec. 2026. / 2. V. Ramesh, *Subtract or Replay?*, arXiv:2607.27539, Jul. 2026. / 3. T. Dao & A. Gu, *Mamba-2*, ICML 2024. / 4. S. Yang et al., *Gated Delta Networks*, ICLR 2025. / 5. A. Hatamizadeh et al., *Gated DeltaNet-2*, arXiv:2605.22791, 2026. / 6. X. Zhang et al., *KDA+*, arXiv:2611.34051, 2026. / 7. G. E. Blelloch, *Prefix Sums*, CMU-CS-90-190, 1990. / 8. Altena, *RPER*, Preprint v0.3, 2026.
