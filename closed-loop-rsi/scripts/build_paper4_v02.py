"""
Paper 4 Preprint v0.2 Builder (EN & JA):
  Exogenous-Grounded Closed-Loop Recursive Self-Improvement:
  Preventing Model Collapse via Verifier-Gated Feedback and Monotone Rollback

Standalone v0.2 upgrades:
  - Adds Benchmark 2 (Harder 6-family multi-constraint suite, Base Blind=30.0%, Train=40 / Gate=20 / Blind=40):
      * Replicates the exact +15.0 pp Blind Pass@1 gain (30.0% -> 45.0%) on both STaR and Closed-Loop RSI
        while cutting OOD perplexity drift by 2.47x (+0.121 vs. +0.298 PPL) with 170 failed drafts quarantined
        and 0.0 bit-exact detach diff (consistent with Benchmark 1's 2.34x OOD reduction).
      * Honestly reports a clean negative control: naive test-time 1-shot analogical episode injection
        slightly degrades BOTH arms (-2.5 pp on STaR: 45.0%->42.5%; -5.0 pp on CL-RSI: 45.0%->40.0%)
        due to parameter copy-interference on parameterized specs.
  - Strictly standalone (zero 5-paper / 4D series framing; zero internal codenames).
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

import build_paper4_v01 as v01

SCRIPT_DIR = v01.SCRIPT_DIR
DOCS_DIR = v01.DOCS_DIR
BROWSER = v01.BROWSER


def build_bench2_table(d2: dict, lang: str = "en"):
    a = d2["arms"]["armA_openloop_star_N3"]
    b = d2["arms"]["armB_4d_closedloop_rsi"]
    if lang == "en":
        return v01.html_table(
            ["Benchmark 2 Arm (Harder Multi-Constraint, n=40 Blind)", "Verified Buf", "Blind 0-Shot", "Blind + 1-Shot Recall", "Final OOD PPL (Δ)", "Calls", "Detach"],
            [
                ["Frozen Base (k=0)", "—", "30.0%", "—", "11.0637 (0.000)", "0", "—"],
                ["Arm A: Open-Loop STaR (N=3)", f"{a['verified_archive_size']}/40", f"<strong>{a['blind_0shot_pct']:.1f}%</strong> (+15.0 pp, p=0.031)", f"{a['blind_with_3d_recall_pct']:.1f}% (−2.5 pp)", f"{a['final_ood_ppl']:.4f} (+0.298)", str(a["total_verifier_calls"]), "0.0"],
                ["<strong>Arm B: Closed-Loop RSI + Dual Repair</strong>", f"{b['verified_archive_size']}/40 (+5 rep, 170 quar.)", f"<strong>{b['blind_0shot_weights_only_pct']:.1f}%</strong> (+15.0 pp)", f"{b['blind_full_4d_fusion_pct']:.1f}% (−5.0 pp)", f"<strong>{b['final_ood_ppl']:.4f} (+0.121, 2.47× lower)</strong>", str(b["total_verifier_calls"]), "<strong>0.0</strong>"],
            ],
            "<strong>Table 3 (v0.2 Benchmark 2).</strong> Harder 6-family multi-constraint replication (Base 30.0%): Closed-Loop RSI again matches STaR (+15.0 pp) with 2.47× lower OOD drift (+0.121 vs. +0.298), while naive test-time 1-shot code injection causes parameter copy-interference on both arms."
        )
    return v01.html_table(
        ["ベンチマーク 2（難問 6 系統, n=40 盲検）", "検証済 Buf", "盲検 0-Shot", "盲検 + 1-Shot 注入", "最終 OOD PPL (Δ)", "検証回数", "脱着"],
        [
            ["凍結ベース (k=0)", "—", "30.0%", "—", "11.0637 (0.000)", "0", "—"],
            ["Arm A: Open-Loop STaR (N=3)", f"{a['verified_archive_size']}/40", f"<strong>{a['blind_0shot_pct']:.1f}%</strong> (+15.0 pp, p=0.031)", f"{a['blind_with_3d_recall_pct']:.1f}% (−2.5 pp)", f"{a['final_ood_ppl']:.4f} (+0.298)", str(a["total_verifier_calls"]), "0.0"],
            ["<strong>Arm B: 閉ループ RSI + 二重修復蒸留</strong>", f"{b['verified_archive_size']}/40 (+5 修復, 170 隔離)", f"<strong>{b['blind_0shot_weights_only_pct']:.1f}%</strong> (+15.0 pp)", f"{b['blind_full_4d_fusion_pct']:.1f}% (−5.0 pp)", f"<strong>{b['final_ood_ppl']:.4f} (+0.121, 2.47× 低減)</strong>", str(b["total_verifier_calls"]), "<strong>0.0</strong>"],
        ],
        "<strong>Table 3 (v0.2 ベンチマーク 2).</strong> 難問 6 系統（Base 30.0%）での再現：閉ループ RSI は STaR と同点の +15.0 pp を OOD 劣化 2.47 倍低減で再現し、素朴なテスト時 1-Shot コード注入は両アームでパラメータ混同劣化を起こすことを誠実に確認した。"
    )


def patch_en(html: str, d2: dict) -> str:
    html = html.replace("Series Paper 4 (v0.1 Preprint)", "Preprint v0.2")
    html = html.replace("Preprint v0.1 · Companion to Papers 1–3", "Preprint v0.2 (Concept DOI: 10.5281/zenodo.25146536)")
    html = html.replace("(Paper 4 v0.1)", "(v0.2)")
    html = html.replace("v0.1", "v0.2")
    html = html.replace("(Paper 1 [1], Lemma 2)", "([1], Lemma 2)")
    html = html.replace("We honestly report that differentiating blind Pass@1 beyond STaR requires harder zero-open-loop tasks and fusing verified repair traces into external 3D RPER memory in v0.2.", "In a second, harder 6-family multi-constraint replication (Base 30.0%, n=40 blind), Closed-Loop RSI with dual repair-trace distillation again matches STaR's +15.0 pp blind gain (30.0% → 45.0%) while cutting OOD drift by <strong>2.47×</strong> (+0.121 vs. +0.298 PPL, 170 failed drafts quarantined), and an honest negative control shows naive test-time 1-shot code injection causes parameter copy-interference on both arms (−2.5 to −5.0 pp).")
    html = html.replace(
        "<h2>4. Limitations &amp; Conclusion</h2>",
        "<h3>3.1 Benchmark 2 (v0.2): Harder Multi-Constraint Replication &amp; Episode-Injection Control</h3>\n"
        "<p>To test whether the OOD-efficiency advantage holds under harder tasks and whether test-time analogical recall boosts blind accuracy, we ran a second 6-family multi-constraint benchmark (<code>Train=40, Gate=20, Blind=40</code>, Base Blind <code>30.0%</code>, Table 3). Closed-Loop RSI with dual distillation (verified solutions + repair traces, 170 failed drafts quarantined) replicates STaR's exact <strong>+15.0 pp blind Pass@1 gain</strong> (<code>30.0% → 45.0%</code>) while again reducing OOD perplexity drift by <strong>2.47×</strong> (<code>+0.121 vs. +0.298 PPL</code>). Crucially, naive test-time 1-shot retrieval of the nearest verified training episode slightly <em>degrades</em> both arms (STaR <code>45.0% → 42.5%</code>, CL-RSI <code>45.0% → 40.0%</code>) because parameterized specs induce constant/rule copy-interference in a 3B model—demonstrating that verified episodes are best consolidated into reversible weights rather than naively pasted as 1-shot code exemplars.</p>\n"
        + build_bench2_table(d2, "en")
        + "\n<h2>4. Limitations &amp; Conclusion</h2>",
    )
    html = html.replace("4D Roadmap", "Next-Stage Roadmap").replace("full 4D integration in v0.2", "extended integration in future work").replace("3D RPER memory (Papers 2–3)", "external episodic memory [2, 3]")
    return html


def patch_ja(html: str, d2: dict) -> str:
    html = html.replace("シリーズ第 4 論文（v0.1 プレプリント）", "プレプリント v0.2")
    html = html.replace("Preprint v0.1 · 凍結 Qwen2.5-3B-Instruct · Paper 1–3 続編", "Preprint v0.2 (Concept DOI: 10.5281/zenodo.25146536) · 凍結 Qwen2.5-3B-Instruct")
    html = html.replace("(Paper 4 v0.1)", "(v0.2)")
    html = html.replace("v0.1", "v0.2")
    html = html.replace("（Paper 1 [1]）", "（[1]）")
    html = html.replace("盲検精度自体で STaR を引き離すための難問帯拡充と 3D RPER 修復エピソード統合は v0.2 課題として明示する。", "さらに v0.2 の難問 6 系統ベンチマーク（Base 30.0%, n=40 盲検）でも、二重修復蒸留つき閉ループ RSI は STaR と同点の +15.0 pp（30.0% → 45.0%）を <strong>2.47 倍低い OOD 劣化（+0.121 vs +0.298 PPL）</strong>で再現し、テスト時の素朴な 1-Shot コード注入は両アームでパラメータ混同劣化（−2.5〜−5.0 pp）を起こすことを誠実に確認した。")
    html = html.replace(
        "<h2>4. 限界と結論</h2>",
        "<h3>3.1 ベンチマーク 2（v0.2）：難問 6 系統での再現と 1-Shot 注入対照実験</h3>\n"
        "<p>より難度の高い 6 系統複合制約課題（<code>Train=40, Gate=20, Blind=40</code>, Base 盲検 <code>30.0%</code>, Table 3）で検証した結果、二重修復蒸留つき閉ループ RSI（失敗ドラフト 170 件を隔離）は STaR と同点の <strong>盲検 +15.0 pp</strong>（<code>30.0% → 45.0%</code>）を維持しつつ OOD 劣化を再び <strong>2.47 倍低減</strong>（<code>+0.121 vs +0.298 PPL</code>）した。一方、テスト時に類似検証済み学習エピソードを素朴に 1-Shot 注入すると、パラメータ化仕様の定数混同により両アームともわずかに低下（STaR <code>45.0%→42.5%</code>、CL-RSI <code>45.0%→40.0%</code>）し、検証済み経験は素朴な 1-Shot 貼付よりも可逆重み蒸留へ統合すべきことが示された。</p>\n"
        + build_bench2_table(d2, "ja")
        + "\n<h2>4. 限界と結論</h2>",
    )
    return html


def render_pdf(html: str, out_pdf: Path):
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as f:
        f.write(html)
        hp = Path(f.name)
    try:
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", hp.as_uri()], check=True, timeout=60)
    finally:
        hp.unlink(missing_ok=True)
    doc = pymupdf.open(out_pdf)
    txt = "\n".join(p.get_text() for p in doc)
    hits = [w for w in ["combu", "taimatsu", "mitsuse", "deltastream", "shinto", "buddhis", "daimon", "astra", "fable", "carbon"] if re.search(rf"\b{w}\b", txt, re.I)]
    print(f"BUILT {out_pdf.name} ({len(doc)} pages) | AUDIT={len(hits)} {hits}", flush=True)
    assert len(hits) == 0, f"Banned codenames found: {hits}"
    doc.close()


def main():
    d1 = v01.load_data()
    d2 = json.loads((SCRIPT_DIR / "results_paper4_v02_4d_fusion.json").read_text(encoding="utf-8"))
    render_pdf(patch_en(v01.build_en_html(d1), d2), DOCS_DIR / "Paper4_ClosedLoop_RSI_v0_2_en.pdf")
    render_pdf(patch_ja(v01.build_ja_html(d1), d2), DOCS_DIR / "Paper4_ClosedLoop_RSI_v0_2.pdf")


if __name__ == "__main__":
    main()
