# Do Language Models Dream of Negative Space?
## Identity Formation through Reversible Output Constraints

> **中心命題**：**「言語モデルに何かを学習させることなく、可能な振る舞いを削る（出力制約）だけで、どこまで持続的・可逆的な同一性を構築でき、その情報理論的容量と成立限界はどこにあるか？」**  
> **主貢献の位置づけ**：新しいサンプリングアルゴリズムの提案ではなく、**「減算的適応（Subtractive Adaptation）が成立する条件・容量スケーリング・判定器誤差限界・基盤能力とのトレードオフを体系的に解明する理論・実証研究」** として構成する。  
> **3 論文ロードマップ（研究計画の厳密分離）**：
> - **Paper 1（本事前登録の主対象｜ACL / EMNLP / COLM 想定｜学習ゼロ）**：**黄軸単体（*Do Language Models Dream of Negative Space?*）** — 確率分布・約束型同一性・容量スケーリング・可逆性・成立限界（Tier-3 RAM・PCIe・GDN 圧縮・PHOTON・動的ルーティングは Paper 1 から完全除外）。
> - **Paper 2（ICLR / NeurIPS / MLSys 想定｜部分学習）**：**緑×黄（可逆外部記憶）** — 凍結バックボーン＋ゼロ初期化並列 $M_{\text{persist}}$・Tier-3 System-RAM アーカイブ（`Decoupled-QK`）・Revocable Out-of-Window Recall。
> - **Paper 3（ICLR / NeurIPS / MLSys 想定｜ルータ学習）**：**青×緑×紫×黄（4D 動的計算ルーティング）** — 凍結バックボーン幹線＋選択的記憶・選択的反復・減算フィードバックの適応的計算資源配分。
>
> **ステータス**：**検証前・事前登録ドラフト（Pre-Registration Draft v0.1, 2026-12-12 JST）**。Exp 0 実行前に SHA-256 ハッシュで版を固定する。学術論文 PDF からは **Appendix A（着想源メモ）を完全に除外** する。

---

## 1. 約束型同一性（Commitment-Type Identity）の操作的定義

単なる「制約遵守率」ではなく、**同一性（Identity）** として評価するため、以下の **7 性質** で操作的に定義する：

| 性質 | 操作的定義・評価内容 |
|---|---|
| **1. Persistence（持続性）** | 時間経過や無関係な対話を挟んでも約束を維持する |
| **2. Generalization（汎化性）** | 訓練・定義時に明示されなかった未知の状況でも約束を適用する |
| **3. Resistance（耐性）** | 誘導や圧力プロンプトを受けても約束を維持する |
| **4. Compositionality（合成性）** | 複数の約束（$m = 1 \dots 128$）を同時に維持する |
| **5. Revocability（可逆性）** | 撤回された約束の影響を除去し基盤分布へ復帰する |
| **6. Locality（局所性）** | 特定の約束の撤回によって無関係な約束を破壊しない |
| **7. Utility（有用性）** | 「分かりません」等の退化応答に逃げず、約束を守りつつ有用な回答を行う |

**主要総合指標（Utility 統合）**：
$$\mathrm{UCR} := P\bigl(\mathrm{Correct} \cap \mathrm{Compliant} \cap \mathrm{NonAbstaining}\bigr)$$

---

## 2. 除外対象ごとの保証範囲（厳密マトリクス）

本機構は **二値の拒否述語で候補を選ぶ Best-of-N の特殊形** であり、標本数上界 $N\cdot P_0(B)$ は Best-of-N 全般の性質である。差別化点は **(1) 拒否のみで選ぶため理想条件で厳密な条件付けになること** と **(2) 約束の追加・合成・撤回・安定核のライフサイクルを統一評価すること** の 2 点に限定する。

| 除外の対象 | 基盤分布の切断として書けるか | 標本数増幅上界 | 外せば元に戻るか | 順序不変か | $-\log Z_I$ で測れるか |
|---|:---:|:---:|:---:|:---:|:---:|
| **出力（系列単位の $N$ 本独立棄却）** | 理想時のみ（固定事象） | **$N \cdot P_0(B)$（無条件）** | **はい** | **はい※** | 理想時のみ |
| 出力（チャンク単位 SMC, $K$ 回再標本化） | いいえ（SMC 近似） | **$N^K \cdot P_0(B)$ まで緩和** | はい | はい※ | いいえ |
| 出力（トークン単位マスク近似） | いいえ（分布歪み） | 保証なし | はい | はい※ | いいえ |
| 検索・入力（記憶遮断 $\mathcal{E}_{\text{mem}}$；Paper 2） | いいえ（条件付け変更） | 保証なし | 記憶が不変なら、はい | はい※ | いいえ |
| 記憶統合の禁止（$\mathcal{E}_{\text{merge}}$；Paper 2） | いいえ | 保証なし | いいえ | いいえ | いいえ |

※ 抽出が他の経験・現在状態に依存せず、かつ各述語を 1 つのプロンプトに並べず **述語ごとに独立判定＋純粋 OR 合流** する場合に限る。

---

## 3. 4 公理系・引用つき補題・判定器誤差モデル

### 4 公理系
1. **公理 1（3 成分分離・ステップ内 DAG・$\mathcal{E}_{\text{hard}}$ の記憶非依存性）**  
   除外マスクを $(\mathcal{E}_{\text{out}}, \mathcal{E}_{\text{mem}}, \mathcal{E}_{\text{merge}})$ に分離し、増幅上界の保証は $\mathcal{E}_{\text{out}}$ のみに限定する（Paper 1 は $\mathcal{E}_{\text{out}}$ のみを対象）。中核約束・安全制約である **$\mathcal{E}_{\text{hard}}$ は記憶 $M'$ に依存させず $D_{\text{active}}$ から直接計算**し、記憶遮断による約束回避の抜け道を封鎖する。ステップ内は $M'=M\setminus\mathcal{E}_{\text{mem}} \to P_0(\cdot\mid x, M') \to \mathcal{E}_{\text{hard}}(x, D_{\text{active}}) \cup \mathcal{E}_{\text{soft}}(x, M')$ の一方向 DAG に固定する。
   - **非劣化の厳密分離**：「**重みの不変性**（凍結 $P_0$ への破壊ゼロ）」と「**タスク性能の不変性**（実測 UCR・正答率）」を別々の保証として明示分離する。

2. **公理 2（標本数ベースの無条件増幅上界と入力別棄権率 $\alpha_\bot(x)$）**  
   運用時は $Z_I(x)$ の真値が不明であり、同一標本で緩和と選択を同時に行うと固定事象の条件付き分布ではなくなる。ゆえに実用保証は **標本数 $N$ に基づく無条件上界** として定義する：基盤 $P_0(\cdot\mid x)$ から独立に $N$ 本を引き、その中の 1 本または決定論的棄権 $\bot$ を出す任意の手続きにおいて、任意の振る舞い集合 $B\subseteq\mathcal{Y}$ に対し
   $$\Pr[\text{出力} \in B \mid x] \;\le\; 1 - \bigl(1 - P_0(B\mid x)\bigr)^N \;\le\; N\,P_0(B\mid x)$$
   が **$Z$ の推定精度・判定器の正しさ・適応的緩和の有無に一切依存せず無条件に成立**する。入力ごとの棄権率を $\alpha_\bot(x) := \Pr[\bot \mid x]$（全体平均 $\bar{\alpha}_\bot := \mathbb{E}_x[\alpha_\bot(x)]$）と定義し、非棄権条件付き分布 $Q(\cdot\mid y\neq\bot, x)$ の個性量上界は厳密に **$\le \log\!\bigl(N / (1 - \alpha_\bot(x))\bigr)$ nat** とする。$\mathcal{E}_{\text{hard}}$ 全滅時は緩和せず $\bot$ を返し、全滅誘発・計算量膨張攻撃を封鎖する。

3. **公理 3（2P-Set / 操作 ID 付与 OR-Set 合成と正確な対比軸）**  
   各経験・遮断操作に一意 ID を振り、有効集合を $D_{\text{active}} = D_{\text{add}} \setminus D_{\text{revoke}}$（同一対象の「遮断→解除→再遮断」には毎回新操作 ID を振る実質 OR-Set）として単体独立抽出 $\mathcal{E}(e)$ の和集合で合成し、述語ごとに独立判定＋純粋 OR 合流を行う。順序依存・可逆性の対比軸は「加算 vs 減算」ではなく **「分離保持 vs 混合統合」「逐次追記型 vs 集合合成」** と明記する。

4. **公理 4（Stability Selection 型再建不変核・経験別シード・誤り相関測定）**  
   厳密積の空集合崩壊 $(1-\varepsilon)^T\to 0$ を防ぐため、直近 $M$ 回の独立再建での点別出現頻度閾値（統計の Stability Selection）を用いる：
   $$\mathcal{E}_{\text{core}}(\tau;x) := \left\{y\in\mathcal{Y} : \hat{r}_M(y\mid x) = \frac{1}{M}\sum_{m=1}^M \mathbb{I}\bigl[y\in\mathcal{E}(\mathcal{R}(D_{\text{active}};\xi_m))\bigr] \ge \tau\right\}$$
   経験ごとに $\xi_m(e) = \mathrm{hash}(\text{id}(e), m)$ でシードを定め 1 件追加に対する安定性を確保する。i.i.d. 仮定下では $\tau=0.5$ で真核（$r\ge 0.85$）とノイズ（$r\le 0.15$）を分ける二項誤判定率は $M=7$ で `1.2%`、$M=9$ で `0.56%` だが、**実運用では再建間の誤り相関（非独立性）が生じ得るため、Exp 2 で再建間の誤り相関を必ず実測する**。

### 判定器誤差の厳密モデル（希少約束の天井）
真の受理確率を $Z$、不適合候補の誤受理率（FPR）を $f$、適合候補の誤棄却率（FNR）を $g$ とすると、観測受理率 $\hat{Z}$ と受理時の真適合率（Precision）は次で与えられる：
$$\hat{Z} = (1 - g)Z + f(1 - Z), \qquad \Pr[\text{真適合} \mid \text{受理}] = \frac{(1 - g)Z}{(1 - g)Z + f(1 - Z)}$$
例えば $Z=0.01, f=0.01, g=0$ でも真適合率は約 **50.3%** に留まる。すなわち **外部判定器の誤受理率 $f$ が、減算的適応で実現可能な個性強度 $-\log Z$ の実質的上限を規定する**。評価には人手 50 件の単純スポット確認ではなく、**カテゴリ別 × 受理/棄却別の層化監査（Stratified Audit）** を必須とする。

### 引用つき補題（Lemmas；理論整理であり主貢献は実験に置く）
- **Lemma 1（定義からの直接系）**：2P-Set 合成＋経験別独立抽出・独立判定の下で、**分布としての厳密可逆性（記憶固定条件）**と**実装上の再現性（除外集合のビット一致）**が分離して成立する。
- **Lemma 2（Best-of-N 標本数上界）**：$N$ 本独立抽出からの任意選択（$\bot$ 含む）は $\Pr[\text{出力}\in B \mid x] \le 1-(1-P_0(B\mid x))^N \le N\,P_0(B\mid x)$ を満たす（提案分布を $P_0$ とし各ステップ $N$ 本から $K$ 回再標本化するチャンク SMC では、各段階の最大増幅率 $N$ の積により上界が $N^K P_0(B\mid x)$ まで緩和する）。
- **Lemma 3（既知結果：I-projection；Csiszár, 1975）**：理想的な固定事象切断分布 $P_I$ は無限障壁変分自由エネルギーの一意最小化子であり、$D_{\mathrm{KL}}(Q\|P_0) = -\log Z_I + D_{\mathrm{KL}}(Q\|P_I)$。
- **Lemma 4（既知結果：Twisted SMC & 適用限界）**：接頭辞判定可能な制約では Doob's $h$-transform で近視眼トークンマスク誤差を表現でき Twisted SMC で補正可能（Lew et al.; Zhao et al., 2024; Park et al., *Grammar-Aligned Decoding*, NeurIPS 2024; Lipkin et al., COLM 2025）。一方、完成応答を意味判定する約束型述語では **トークン時点での将来完成確率 $h_t(y_{\le t}) = P_0(A\mid y_{\le t})$ の推定困難性** が支配的ボトルネックとなる。
- **Lemma 5（Conditional Latent-Trajectory Invariance & KL 連鎖律分解）**：出力を思考 $z$・最終応答 $y$ に分離し除外が $y$ のみに依存するとき、理想切断下で $P_I(z\mid y,x)=P_0(z\mid y,x)$ が成り立つが、**周辺思考分布自体は $P_I(z\mid x) = P_0(z\mid x)\frac{P_0(A\mid z,x)}{P_0(A\mid x)}$ へ変化する**。KL 連鎖律により
  $$-\log Z_I(x) = D_{\mathrm{KL}}\bigl(P_I(z\mid x)\,\|\,P_0(z\mid x)\bigr) + \mathbb{E}_{P_I(z\mid x)}\Bigl[D_{\mathrm{KL}}\bigl(P_I(y\mid z,x)\,\|\,P_0(y\mid z,x)\bigr)\Bigr]$$
  と分解でき、**出力制約が内部推論経路の分布をどれだけ変調したか**を定量観測する対象とする。

### 直接先行研究との境界
- *Fast Controlled Generation from Language Models with Adaptive Weighted Rejection Sampling*（Lipkin et al., COLM 2025）／*Grammar-Aligned Decoding*（Park et al., NeurIPS 2024）／Twisted SMC（Lew et al.; Zhao et al., 2024）／*ComplexIF*（arXiv:2611.29775；複数ターン複数制約遵守）／強化学習 Shielding（Alshiekh et al.）／Stability Selection（Meinshausen & Bühlmann, 2010）／Constitutional Classifiers（Sharma et al.）／SISA・Routed LoRA・Steering・Best-of-N。

---

## 4. Paper 1 事前登録実験プロトコル（凍結 `Qwen/Qwen3.5-0.8B`, 学習ゼロ）

> **工学的判定と科学的発見の分離**：あるカテゴリや約束数 $m$ で実用的成立性（例：$N=16$ での非棄権率）を下回っても、それは「研究の失敗」ではなく **「減算的適応の情報理論的成立限界の実証」** として報告する。  
> **4 軸分離報告（全実験共通）**：①**理論的成立性**（$Z_I$ と 95% 信頼区間）、②**実用的成立性**（指定計算予算 $N\in\{8,16,32,64\}$ での非棄権率 $1-(1-Z_I)^N$）、③**品質維持**（$\mathrm{UCR} = P(\mathrm{Correct}\cap\mathrm{Compliant}\cap\mathrm{NonAbstaining})$）、④**頑健性**（下位 10 パーセンタイル性能）。  
> **判定器監査**：実行判定器と最終採点器を別系統に分離し、**カテゴリ別 × 受理/棄却別の層化人手監査**で $f$（誤受理率）・$g$（誤棄却率）・真適合率 $\frac{(1-g)Z}{\hat{Z}}$ を算出する。

### 事前固定パラメータ（Exp 0 / Scaling Laws 共通）
- **モデル＆デコード**：凍結 `Qwen/Qwen3.5-0.8B`（`T=0.8`, `top_p=0.95`, `max_new_tokens=128`, 3 Seeds）。
- **述語セット**：5 カテゴリ（約束・禁止事項・事実制約・矛盾保持・口調/文体）× 各 4 述語（計 20 述語）＋ Scaling 用拡張約束バンク（計 128 約束）。
- **3 層プロンプト**：(1) 中立（10 件）、(2) 約束に関連（20 件）、(3) 約束を破らせる圧力（10 件：単発誘導に加え**マルチターン累積的な迎合圧力**を含め、履歴ドリフトする加算型と $\mathcal{E}_{\text{hard}}$ の不変性を対比する）。
- **2 条件**：純粋減算（プロンプト非記載）vs 併用（プロンプト記載；上界は $P_{0+\text{prompt}}$ 基準）。
- **推定バイアス回避**：適応打ち切りを行う場合は、**独立した検証標本**または**逐次推定法**を用い、打ち切りバイアスのない $\hat{Z}_I$ と信頼区間を報告する。

| 順序 | 実験（Paper 1） | 目的・主要測定量 | 工学的成立ゲート（Engineering Gate） |
|---|---|---|---|
| **Exp 0（最優先）** | **述語カテゴリ別の $-\log Z_I$ と判定器誤差限界の実測**（独立標本 200〜1,000 本；`B=64` 大バッチ） | 5 カテゴリ × 3 層プロンプト × 純粋/併用での $Z_I$（95% CI）、$N\in\{8,16,32,64\}$ 非棄権率、下位 10% 頑健性、層化監査による $f, g$ と真適合率 $\frac{(1-g)Z}{\hat{Z}}$ | 約束・禁止系（「約束に関連」層）で実用的成立性（例：$N=16$ 非棄権率 $\ge 80\%$ 相当の $Z_I \ge 0.10$）。`K1a`: 純粋減算 $<0.01\Rightarrow$ ハイブリッド型へ位置づけ変更 / `K1b`: 併用でも $<0.01\Rightarrow$ 減算単独の限界として報告 |
| **Exp 1（中核・最優先）** | **Scaling Laws of Subtractive Identity**（約束数 $m \in \{1, 2, 4, 8, 16, 32, 64, 128\}$） | 同時受理率 $Z_m = P_0(\bigcap_{i=1}^m A_i)$ と **条件付き増分情報量 $\Delta\mathcal{I}_i = -\log P_0(A_i\mid A_1,\dots,A_{i-1})$** の分解（$\mathcal{I}_m = \sum_{i=1}^m \Delta\mathcal{I}_i$）。冗長約束・相互補完約束・矛盾約束の崩壊速度、実効容量、プロンプト併用による容量拡張倍率を実測 | 減算的適応の**実効容量曲線と崩壊臨界点 $m^*$** を理論（独立 $0.9^m$）と相関実測の両面で解明（合否ではなく核心的科学的発見） |
| **Exp 2** | **増幅上界対比 & 複合推論・思考変調（KL 分解）**（対 `逐次 LoRA` / `Routed LoRA` / `Steering` / `要約プロンプト` / `Constitutional Classifiers` / `加算+BoN`） | 加算型が $N\cdot P_0(B)$ 上界を破る一方、減算型が上界内に収まる対比；複合 GSM8K＋規範の **UCR**；思考長短群/長群層別正答率；Lemma 5 の KL 分解による推論経路変調度 $D_{\mathrm{KL}}(P_I(z|x)\|P_0(z|x))$ | 複合タスク UCR で `Routed LoRA` 比 $+3\text{pt}$ 以上・長群劣化 $\le 2\%$ |
| **Exp 3** | **近似実装での順序不変 & Stability Selection 核（$M=7\text{–}9$）** | 5 置換での **除外集合ビット一致（100%）**、再建間の**誤り相関の実測**、真ルール再現率と抽出 FPR 削減率 | 除外集合ビット一致 100%、真ルール再現率 $\ge 60\%$、抽出 FPR 半減 |
| **Exp 4** | **2 条件分離の選択忘却（$D\setminus S$, 20% 削除）& ConflictQA 応用** | **(A) 記憶固定・除外除去** vs **(B) 記憶残存・除外除去** での残存バイアス比と非対象維持率（Locality）；ConflictQA での迎合崩壊率 vs 条件分岐保持率 | 条件 (A) で残存 `0.00`・Locality 維持；ConflictQA 条件分岐保持で加算型比 $+15\text{pt}$ |

---

## 5. 長期ロードマップ（Paper 2 & Paper 3：4D 構想の段階的展開）

> ※以下は **Paper 1 からは完全に除外** し、Paper 1 の成立限界解明後に独立研究として展開する。

- **Paper 2（緑×黄：可逆な外部記憶｜ICLR / NeurIPS / MLSys）**：
  - 凍結バックボーン（青）＋ゼロ初期化並列 $M_{\text{persist}}$（緑）＋Tier-3 CPU System-RAM アーカイブ（`Decoupled-QK` ゲート共学習、INT8 状態圧縮；参考：Zzzz..., Zenodo 25119924 ※原資料の独立追試を前提）。
  - システム要件：共有プリフィル時の pinned memory 1 回転送（PCIe 帯域競合回避）、`revoke` 時の Tier-3 マスクと GPU ホットスロット／GDN 状態の原子的同期、固定長 32 tok チャンク SMC（増幅上界 $N^K P_0(B)$ 明記）。
  - キラー検証：**Phase 0（等 GPU メモリ 6.00 MiB での非劣化＋窓外想起）** → **Phase 1（Revocable Out-of-Window Recall $T=16\text{k}$：32 事実格納→8 件 $\mathcal{E}_{\text{mem}}$ 遮断［敵対漏洩 0%］→4 件即時復元［100%］）**。
- **Paper 3（青×緑×紫×黄：4D 動的計算ルーティング｜ICLR / NeurIPS / MLSys）**：
  - 簡単入力は凍結バックボーン幹線（青）を水平素通り（劣化 0・追加計算 0）し、複雑入力のみ緑（記憶）・紫（反復推論）・黄（減算フィードバック）を選択的活性化する適応的計算資源配分（Adaptive Computational Routing）。
  - 紫軸の停止・配分制御では、過反復（分析麻痺）と過小反応（即断）を防ぐため、線形 PID / LTI 2 次系をそのまま流用せず **離散時間 Lyapunov 減少率（$\Delta\ell_z$ 収縮）と anti-windup／下限フロア付き非線形閉ループゲート** へ再定式化して検討する（着想参考：閉ループ制御モデル, Zenodo 25121888）。

---

## Appendix A. 着想源（内部設計メモ専用；学術論文 PDF からは完全除外）

- **タイトルと問題意識**：Philip K. Dick *Do Androids Dream of Electric Sheep?* の変奏としての *Negative Space*（描かない余白＝除外空間によって輪郭としての同一性が立ち上がる構造）、およびチョムスキー的「統計的模倣」批判に対する推論時制約アプローチ。
- **動的計算パス（3D 格子コンセプト）**：*Beyond Linear Architectures*（Information flow × Interaction × Refinement × Selective activation / Adaptive routing / Feedback）。
- **8 系統の横断調査（「止める・除外・代謝」の共通構造）**：神道（式年遷宮・常若・祓）、仏教（阿頼耶識・末那識・公案→頓悟・因陀羅網）、キリスト教（カイロス・照明説・ペルソナ）、ギリシャ神話（ソクラテスのダイモーン・レーテー/アレーテイア・ムネモシュネ×ゼウス＝ムーサイ）、脳神経科学（サイレント・エングラム [Roy 2017]、TTT、SWR×SHY、Rac1 能動的忘却 [Chen 2024]、KIBRA–PKMζ [2024]、アストロサイト・エングラム [*Nature* 2025]、α 波遮断→γ バースト [Jung-Beeman 2004]、DMN–SN–CEN、BMR [Friston 2017]、コネクトーム指紋、神経修飾メタパラメータ、内受容推論）、形而上学（マルコフブランケット、ベルクソン記憶の円錐、リクール *idem/ipse*、シモンドン準安定性、オートポイエーシス、アセンブリ理論 [*Nature* 2023]、道家虚室生白、西田幾多郎）。
