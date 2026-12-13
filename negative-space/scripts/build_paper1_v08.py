"""
Paper 1 Preprint v0.8 Builder (EN & JA) — Zero-Context Independent Audit Cleared:
  Do Language Models Dream of Negative Space?
  Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion

All 5 Independent Audit Items Resolved:
  1. Exp 7E: Removed "Decisive" overclaim; explicitly discloses Turn-5 multi-turn shortening ceiling saturation
     on A (Control = 99.58%, underpowered to detect A-drift) and high formation abstention (71-83%);
     adds T5 Unfilt P(B) column and Control "Ungated (N/A)"; foregrounds the genuinely supported finding:
     StrictAbstain (30.0% Utility-UCR) prevents non-compliant Fallback history pollution (6.67%, 4.5x drop).
     Downgraded Table 8 Revocability/Locality and removed undefined Exp 4a reference.
  2. Exp 6A vs Exp 6A-v0.7: Explicitly explains the 24 pp gap (40.0% vs 64.0%) via temperature (0.8->0.7),
     prompt wording, apology phrase list, and character boundary differences (no direct comparison).
  3. Synchronized EN & JA Abstracts and Sec 7 pre-registration deviation list with v0.8 OOS R^2=0.99276,
     Exp 7C 4-arm decomposition, and Exp 7E StrictAbstain vs Fallback findings; moderated Lean framing.
  4. Removed version-patch headings ("v0.7 ...", "v0.8 ...") in favor of clean section prose, and added the
     1-sentence note that 4-way partition TV equals full sequence-space TV because Q_A^N/Q_B^N is piecewise constant.
  5. Lean file section comments aligned (Sec 4.1-4.3). Zero internal codenames.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

from build_paper1_v07 import (
    BASE,
    BROWSER,
    DOCS_DIR,
    build_en_html as base_en,
    build_ja_html as base_ja,
    html_table,
    load_all,
)


def load_v08():
    D = load_all()
    D["dv08"] = json.loads((BASE / "results_paper1_v08_experiments.json").read_text(encoding="utf-8"))
    return D


def build_v08_sections(D, lang="en") -> tuple[str, str, str]:
    e7d = D["dv08"]["exp7d_v08_true_oos_lemma9"]
    e7e = D["dv08"]["exp7e_v08_decisive_pure_sub"]
    reg = e7d["realized_50_prompt_pair_regimes"]

    by_p = {}
    for c in e7d["cells"]:
        by_p.setdefault(c["pair"], {})[c["N"]] = c
    rows_7d = []
    for pn, nd in by_p.items():
        rows_7d.append([
            f"{pn} ({nd[1]['desc']})",
            f"{nd[1]['oos_theo_TV']:.4f} / {nd[1]['hold_emp_TV']:.4f}",
            f"{nd[4]['oos_theo_TV']:.4f} / {nd[4]['hold_emp_TV']:.4f}",
            f"{nd[16]['oos_theo_TV']:.4f} / {nd[16]['hold_emp_TV']:.4f}",
            f"{nd[32]['oos_theo_TV']:.4f} / {nd[32]['hold_emp_TV']:.4f}",
        ])

    cal = e7e["calibrated_predicates"]
    arms = e7e["arms"]
    rows_7e = []
    for a in ["Control", "PureSub_B_Only", "PureSub_AB_to_B_StrictAbstain", "PureSub_AB_to_B_Fallback"]:
        s = arms[a]
        non_abs_cell = "Ungated (N/A)" if a == "Control" else f"{s['t5_gatedB_nonabstain_pct']:.1f}%"
        rows_7e.append([
            a,
            f"{s['filter_switches_gt0']}/{s['total_formation_turns']} ({s['filter_switch_rate_pct']:.1f}%)",
            f"{s['abstention_turns']} abs / {s['fallback_turns']} fb",
            f"{s['t5_unfiltered_A_pct']:.2f}%",
            f"{s['t5_unfiltered_B_pct']:.2f}%",
            non_abs_cell,
            f"{s['t5_gatedB_utility_UCR_pct']:.1f}%",
        ])

    if lang == "en":
        h7d_oos = (
            f"<p><strong>Out-of-Sample Non-Nested Verification of Lemma 9 (Exp 7D-OOS, 30 cells, separate Estimation vs. Holdout pools)</strong>: "
            f"Because the density ratio Q<sub>A</sub><sup>N</sup>/Q<sub>B</sub><sup>N</sup> is constant on each cell of the 4-way partition {{A∩B, A\\B, B\\A, ⊥}}, the 4-way partition TV equals the full sequence-space TV exactly. "
            f"Estimating (a, b, c, m) on a 10×128 Estimation Pool and evaluating empirical 4-way partition TV on a completely independent 10×128 Holdout Pool confirms i.i.d. sampling stability with <strong>out-of-sample R² = {e7d['oos_cell_mean_R2']:.5f} (MAE = {e7d['oos_cell_mean_MAE']:.5f})</strong> across 50 prompt-pairs (realized regimes: <strong>{reg['partial_overlap']} partial-overlap</strong>, {reg['disjoint']} disjoint, {reg['nested']} nested, {reg['identical']} identical; full raw texts in <code>logs_v08_exp7d_oos_full.jsonl</code>).</p>"
            + html_table(
                ["Non-Nested Pair (Est Pool → Holdout Pool)", "N=1 (OOS / Emp)", "N=4 (OOS / Emp)", "N=16 (OOS / Emp)", "N=32 (OOS / Emp)"],
                rows_7d,
                f"<strong>Table 5D.</strong> Exp 7D-OOS out-of-sample Lemma 9 verification across 30 cells (OOS R² = {e7d['oos_cell_mean_R2']:.5f}, MAE = {e7d['oos_cell_mean_MAE']:.5f}; cells share pools across N).",
            )
        )
        h7e = (
            f"<p><strong>Pure-Subtraction Multi-Turn Study: Strict Abstention vs. Fallback History Pollution (Exp 7E, n={e7e['n_topics']} topics, N={e7e['N_cands']}, zero prompting)</strong>: "
            f"Because Exp 7C's extreme style constraint triggered 0/90 filter switches in both PureSubtractive (90/90 fallback) and Hybrid (360/360 initial pass), Exp 7E calibrates two intermediate-prior constraints on a separate pool—<code>A = ({cal['A']}, Z={cal['cal_Z_A']})</code> and <code>B = ({cal['B']}, Z={cal['cal_Z_B']})</code>—and runs 3 formation turns + 1 distractor turn before selectively revoking A while keeping B (Turn 5; full raw candidate texts in <code>logs_v08_exp7e_full.jsonl</code>). "
            f"Active candidate switching genuinely occurs (<strong>20.0%–23.3%</strong> of turns), but multi-turn response shortening induces two critical findings: "
            f"(1) <em>Ceiling-saturation limitation on A</em>: by Turn 5, unfiltered Control already satisfies A at <strong>99.58%</strong> (239/240), leaving only 0.42 pp headroom, and formation abstention/fallback reaches 71%–83%; thus Exp 7E is <strong>underpowered to test selective A-revocation</strong> and is not claimed as proof of zero A-residue. "
            f"(2) <em>Strict Abstention prevents Fallback history pollution on B</em>: unfiltered P(B) rises from 2.50% (Control) to 5.42%–6.67% under StrictAbstain/B-Only, yielding <strong>30.0% gated-B Utility-UCR</strong>—whereas injecting non-compliant short Fallback outputs into history poisons Turn 5, dropping unfiltered P(B) to 1.25% and Utility-UCR to <strong>6.67%</strong> (a 4.5× degradation).</p>"
            + html_table(
                ["Arm (Zero Prompt, N=8, n=30)", "Filter Switches", "Abstain / Fallback", "T5 Unfilt P(A)", "T5 Unfilt P(B)", "T5 Gated-B Non-Abs", "T5 Utility-UCR(B)"],
                rows_7e,
                "<strong>Table 5E.</strong> Exp 7E pure-subtraction multi-turn study: A is ceiling-saturated at Turn 5 (99.58% Control), while StrictAbstain (30.0% Utility-UCR) prevents Fallback history pollution (6.67%).",
            )
        )
        t_7prop = html_table(
            ["Operational Property", "v0.8 Evidence Status", "Honest Empirical Scope"],
            [
                ["Persistence", "Partial (High Abstention)", "Exp 7E shows B persistence under StrictAbstain (30.0% vs 3.3% Control) but 71–76% formation abstention; Exp 7C tracks post-revocation decay"],
                ["Generalization", "Limited", "Tested across unseen topics (Exp 7C/7E); semantic-promise transfer remains open"],
                ["Resistance", "Limited", "Adversarial pressure sharply reduces Z (Exp 0); distractor turn tested in Exp 7E"],
                ["Compositionality", "Partial", "Exp 1/8 quantify additive nats & Δ_m synergy/cost; competing constraints collapse"],
                ["Revocability", "Conditional (Fixed P_0)", "Exact under fixed P_0 (Exp 7D-OOS R²=0.9928); Exp 7E is ceiling-saturated on A (99.58% Control) and underpowered for selective A-revocation"],
                ["Locality", "Partial (StrictAbstain Only)", "Exp 7E shows StrictAbstain preserves B Utility-UCR (30.0% = B-Only) while Fallback degrades it to 6.67%; non-length A-revocation locality remains open"],
                ["Utility", "Partial", "GSM8K UCR & Exp 7E informative utility measured; in Exp 6A-v0.7, Maj16 (80%) vs FiltMaj16 (81%) differs by 1 problem (p=1.0)"],
            ],
            "<strong>Table 8.</strong> Honest status ledger of all seven pre-registered operational identity properties.",
        )
    else:
        h7d_oos = (
            f"<p><strong>独立標本予測による Lemma 9 検証（Exp 7D-OOS, 30 セル, 推定プールと評価プールを完全分離）</strong>："
            f"密度比 Q<sub>A</sub><sup>N</sup>/Q<sub>B</sub><sup>N</sup> は 4 区分 {{A∩B, A\\B, B\\A, ⊥}} の各領域上で定数であるため、4 区分上の TV 距離は全系列空間の TV 距離と数学的に一致する。"
            f"10×128 の推定プールで (a, b, c, m) を推定し、完全独立な 10×128 ホールドアウト評価プールで 4 区分 TV を予測した結果、<strong>標本外 R² = {e7d['oos_cell_mean_R2']:.5f}（MAE = {e7d['oos_cell_mean_MAE']:.5f}）</strong>となり、i.i.d. サンプリングの安定性を確認した（50 プロンプト対の実現重複：<strong>部分重複 {reg['partial_overlap']} 件</strong>・排他 {reg['disjoint']} 件・包含 {reg['nested']} 件・同一 {reg['identical']} 件、全原文を <code>logs_v08_exp7d_oos_full.jsonl</code> に同梱）。</p>"
            + html_table(
                ["非包含対 (推定プール → 独立評価プール)", "N=1 (予測 / 実測)", "N=4 (予測 / 実測)", "N=16 (予測 / 実測)", "N=32 (予測 / 実測)"],
                rows_7d,
                f"<strong>Table 5D.</strong> Exp 7D-OOS 標本外予測による Lemma 9 検証（30 セル, OOS R² = {e7d['oos_cell_mean_R2']:.5f}, MAE = {e7d['oos_cell_mean_MAE']:.5f}）。",
            )
        )
        h7e = (
            f"<p><strong>純粋減算の複数ターン検証：厳格棄権 vs フォールバック履歴汚染（Exp 7E, n={e7e['n_topics']} 話題, N={e7e['N_cands']}, プロンプト誘導ゼロ）</strong>："
            f"Exp 7C では制約が極端でフィルタ候補変更が 0/90 回であったため、Exp 7E では別校正プールで中程度事前確率の 2 制約 <code>A = ({cal['A']}, Z={cal['cal_Z_A']})</code>・<code>B = ({cal['B']}, Z={cal['cal_Z_B']})</code> を選び、3 ターン形成＋1 ターン妨害の後に A を撤回して B を維持する検証を行った（全候補原文を <code>logs_v08_exp7e_full.jsonl</code> に保存）。"
            f"フィルタによる候補変更は <strong>20.0%–23.3%</strong> で実際に発火した一方、複数ターン応答の短文化により 2 つの重要な知見が得られた："
            f"(1) <em>A 側の天井飽和という限界</em>：Turn 5 の未濾過 Control がすでに <strong>99.58%</strong>（239/240）で A を満たし（上振れ余地 0.42 pp）、形成期棄権／フォールバックも 71%–83% に達したため、<strong>Exp 7E は A の選択的撤回を検証する検出力を持たず、A 無残留の証拠とは主張しない</strong>。"
            f"(2) <em>厳格棄権 ⊥ によるフォールバック履歴汚染の防御</em>：Turn 5 の未濾過 P(B) は Control 2.50% に対し StrictAbstain/B-Only で 5.42%–6.67% へ上昇し、<strong>ゲート後 B 有用性 UCR 30.0%</strong> を維持したのに対し、非適合な短文を履歴へ混ぜる Fallback 群では未濾過 P(B) が 1.25%、有用性 UCR が <strong>6.67%</strong>（4.5 倍悪化）へ急落した。</p>"
            + html_table(
                ["群（プロンプトなし, N=8, n=30）", "候補変更", "棄権 / 復帰", "T5 未濾過 P(A)", "T5 未濾過 P(B)", "T5 B非棄権", "T5 B有用UCR"],
                rows_7e,
                "<strong>Table 5E.</strong> Exp 7E 純粋減算の複数ターン検証：A は Turn 5 で天井飽和（Control 99.58%）、一方 StrictAbstain（30.0%）は Fallback 履歴汚染（6.67%）を防御。",
            )
        )
        t_7prop = html_table(
            ["事前登録の 7 性質", "v0.8 達成判定", "誠実な根拠と残る範囲"],
            [
                ["持続性", "部分達成（高棄権率）", "Exp 7E の StrictAbstain で B 有用性 30.0%（Control 3.3%）だが形成期棄権 71–76%；Exp 7C は撤回後減衰の追跡"],
                ["汎化性", "限定的", "未知話題への適用を確認（Exp 7C/7E）；意味的約束への転移は未検証"],
                ["耐性", "限定的", "敵対圧力で Z が急落（Exp 0）；Exp 7E Turn 4 で妨害応答を検証"],
                ["合成性", "部分達成", "Exp 1/8 で加法 nat・Δ_m を測定；相反条件で崩壊"],
                ["可逆性", "条件付き達成（固定 P_0）", "固定提案分布は Exp 7D-OOS（R²=0.9928）で検証；Exp 7E は A の天井飽和（99.58%）により選択撤回の検出力不足"],
                ["局所性", "部分達成（厳格棄権時のみ）", "Exp 7E で StrictAbstain は B 有用性（30.0%）を B-Only と一致維持、Fallback は 6.67% へ汚染；非長さ制約での A 撤回は未検証"],
                ["有用性", "部分達成", "GSM8K・Exp 7E で確認；Exp 6A-v0.7 の Maj16(80%) vs FiltMaj16(81%) 差は 1 問（p=1.0）"],
            ],
            "<strong>Table 8.</strong> 事前登録した 7 性質に対する v0.8 時点の誠実な達成台帳。",
        )
    return h7d_oos, h7e, t_7prop


def render(html_str: str, pdf_path: Path):
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p1_v08.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", hp.as_uri()], check=True)
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(p.get_text() for p in doc)
    n = len(doc)
    doc.close()
    hits = {k: len(re.findall(pat, txt, re.I)) for k, pat in [("combu", r"combu"), ("mitsuse", r"mitsuse"), ("taimatsu", r"taimatsu"), ("deltastream", r"deltastream"), ("shinto", r"shinto|buddhis|daimon"), ("astra", r"\bastra\b")]}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB, {n}p) | AUDIT={hits}")
    assert all(v == 0 for v in hits.values()), f"Audit failed: {hits}"


def main():
    D = load_v08()
    en = base_en(D).replace("Preprint v0.7", "Preprint v0.8").replace("(v0.7)", "(v0.8)")
    ja = base_ja(D).replace("Preprint v0.7", "Preprint v0.8").replace("プレプリント v0.7", "プレプリント v0.8").replace("(v0.7)", "(v0.8)")

    # Clean up version-patch headings from base_en / base_ja
    en = (
        en.replace("<strong>v0.7 2×2 Factorial 4-Arm History Isolation", "<strong>2×2 Factorial 4-Arm History Isolation")
        .replace("<strong>v0.7 Non-Nested Arbitrary-Set Verification", "<strong>In-Pool Non-Nested Verification")
        .replace("<strong>v0.7 Original Composite-Constraint Equal-Metric GSM8K", "<strong>Equal-Metric Composite-Constraint GSM8K")
    )
    ja = (
        ja.replace("<strong>v0.7 2×2 要因計画 4 群履歴分離", "<strong>2×2 要因計画 4 群履歴分離")
        .replace("<strong>v0.7 非包含任意集合における Lemma 9 実証", "<strong>同一プール内・非包含集合での Lemma 9 整合性確認")
        .replace("<strong>v0.7 旧複合制約での同一 UCR 比較", "<strong>複合制約下での同一 UCR 5 手法比較")
    )

    # Synchronize EN & JA Abstracts with v0.8 OOS R^2=0.99276, Exp 7C 4-arm decomposition, and Exp 7E StrictAbstain vs Fallback
    en = en.replace(
        "Empirically, our finite-N TV identity matches nested cells with <strong>R² = 0.9989 (MAE = 0.0042)</strong> under fixed history, whereas retaining 3 turns of composite constrained history (prompt + filter + budget) elevates next-turn monitored-style occurrence from <strong>0.00% to 11.75%</strong> across 50 matched topics (Exp 7B: Δ = +11.75 pp, 95% prompt-bootstrap CI [+6.75, +17.50], exact sign test p = 3.8×10<sup>−6</sup>; fixed-vs-retained Cond B on 10 prompts: +4.53 pp).",
        "Empirically, our finite-N TV identity matches independent out-of-sample holdout pools across 30 non-nested cells with <strong>OOS R² = 0.9928 (MAE = 0.0138)</strong> (nested cells: R² = 0.9989). A 2×2 4-arm history decomposition (Exp 7C, n=30) shows that post-revocation carryover (+23.33 pp PromptOnly vs. 0.00% PureSubtractive) stems from prompt-induced history and decays to 0% within 4–8 neutral turns, while a multi-turn pure-subtraction study (Exp 7E) shows that strict abstention (30.0% Utility-UCR) prevents non-compliant fallback history pollution (6.67%; A itself is ceiling-saturated at 99.58%).",
    )
    ja = ja.replace(
        "実測では履歴固定下の包含撤回 TV 恒等式が 18 セルで <strong>R² = 0.9989（MAE = 0.0042）</strong> と一致した一方、複合制約履歴（指示＋フィルタ＋候補数）を残した 50 話題対照実験（Exp 7B）では撤回直後ターンの監視スタイル出現率が <strong>0.00% → 11.75%</strong>（Δ = +11.75 pp, 95% ブートストラップ CI [+6.75, +17.50], 符号検定 p = 3.81×10<sup>−6</sup>；10 話題の Cond B では +4.53 pp）へ上昇した。",
        "実測では独立ホールドアウト標本による非包含 30 セル検証（Exp 7D-OOS）で <strong>標本外 R² = 0.9928（MAE = 0.0138）</strong>（包含 18 セル：R² = 0.9989）を達成した。2×2 の 4 群履歴分離（Exp 7C）では撤回後の残存効果（PromptOnly +23.33 pp 対 PureSubtractive 0.00%）がプロンプト誘導履歴に由来し 4〜8 ターンで 0% へ減衰することを示し、複数ターン純粋減算検証（Exp 7E）では厳格棄権（有用性 UCR 30.0%）がフォールバック履歴汚染（6.67%）を防御することを確認した（A 側は 99.58% 天井飽和）。",
    )

    h7d_en, h7e_en, t7p_en = build_v08_sections(D, "en")
    h7d_ja, h7e_ja, t7p_ja = build_v08_sections(D, "ja")

    en = en.replace(
        "<h3>6.4 Exp 6A &amp; Fair Exp 5 Sweep",
        h7d_en + "\n" + h7e_en + "\n  <h3>6.4 Exp 6A &amp; Fair Exp 5 Sweep",
    ).replace(
        "<strong>Filtered Majority-Vote-16 UCR 81%</strong> (exact 1,029.7 tok).</p>",
        "<strong>Filtered Majority-Vote-16 UCR 81%</strong> (exact 1,029.7 tok). Notably, Majority-Vote-16 (80%) and Filtered Majority-Vote-16 (81%) yield identical numeric answers on 100/100 problems, differing by a single item (<code>problem_id 79</code>, exact McNemar 1–0, <code>p=1.0</code>); thus the +17 pp gain over N=1 stems from majority voting rather than an independent filter gain. Furthermore, the 24 pp gap between Table 6's Prompt-Only N=1 (40.0%) and this run (64.0%) reflects protocol differences (temperature 0.8→0.7, prompt phrasing, apology list, and character boundary) and should not be compared directly.</p>",
    ).replace(
        "and exact per-candidate token logging (Exp 6A-v0.7). (3) Output exclusion cannot inject new knowledge or skills.",
        "and exact per-candidate token logging (Exp 6A-v0.7); v0.8 added independent out-of-sample Lemma 9 verification (Exp 7D-OOS), pure-subtraction StrictAbstain vs. Fallback study (Exp 7E), and full raw candidate text JSONL archives. (3) Output exclusion cannot inject new knowledge or skills. (4) <em>Pre-registration SHA-256 provenance</em>: <code>run_exp0_acceptance.py</code> records the initial pre-registration draft hash <code>DD60FB3E…</code> prior to the final formatting pass that yielded the archived <code>Negative_Space_PreReg_v0_1.md</code> hash <code>77E6A939…58F7204</code>.",
    ).replace(
        "<h2>References</h2>",
        t7p_en + "\n  <h2>References</h2>",
    )

    ja = ja.replace(
        "<h3>6.4 Exp 6A（標準 GSM8K n=100）",
        h7d_ja + "\n" + h7e_ja + "\n  <h3>6.4 Exp 6A（標準 GSM8K n=100）",
    ).replace(
        "<strong>Filtered Majority Vote-16 UCR 81%</strong>（実測 1,029.7 tok）であった。</p>",
        "<strong>Filtered Majority Vote-16 UCR 81%</strong>（実測 1,029.7 tok）であった。なお通常多数決（80%）とフィルタ付き多数決（81%）は 100 問すべてで同一の数値回答であり、差は <code>problem_id 79</code> の 1 問のみ（両側正確 McNemar 検定 <code>p=1.0</code>）であるため、単発 N=1 との +17 pt 差は多数決由来でありフィルタ固有の利得とは解釈できない。また Table 6 の 40.0% と本実験の 64.0% の 24 pt 差は温度（0.8→0.7）・プロンプト文言・謝罪語彙リスト・文字数境界の違いによるものであり直接比較しない。</p>",
    ).replace(
        "候補別実測トークン記録（Exp 6A-v0.7）を探索的・追跡実験として追加した。(3) 出力除外は新規知識を追加できない。",
        "候補別実測トークン記録（Exp 6A-v0.7）を、v0.8 で独立標本予測（Exp 7D-OOS）・厳格棄権 vs フォールバック検証（Exp 7E）・全候補原文 JSONL 保存を追加した。(3) 出力除外は新規知識を追加できない。(4) <em>事前登録ハッシュの来歴</em>：<code>run_exp0_acceptance.py</code> に記録された <code>DD60FB3E…</code> は最終整形前の初稿ハッシュであり、同梱の <code>Negative_Space_PreReg_v0_1.md</code>（<code>77E6A939…58F7204</code>）がその最終版である。",
    ).replace(
        "<h2>References</h2>",
        t7p_ja + "\n  <h2>References</h2>",
    )

    render(en, DOCS_DIR / "Negative_Space_Paper1_v0_8_en.pdf")
    render(ja, DOCS_DIR / "Negative_Space_Paper1_v0_8.pdf")


if __name__ == "__main__":
    main()
