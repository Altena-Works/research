"""Verify key TBCR v0.1 preprint metrics directly from committed summary JSONs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def main() -> None:
    # 1. Frontier gpt-6.2-sol unified 0.5k + widened sweep
    sol = load("locomo-gpt62-sol/tbcr_gpt62_sol_all1986.json")
    assert abs(sol["overall"]["tbcr_score"] - 0.6815) < 1e-4, sol["overall"]
    assert sol["overall"]["tbcr_input_tokens"] == 1025125
    sweep = load("locomo-gpt62-sol/tbcr_gpt62_sol_budget_sweep.json")
    assert "tiers" in sweep and len(sweep["tiers"]) >= 1

    # 2. Local Inkling-2-Mini-Ora 2.6bpw (7 methods, all 1,986 questions)
    v3 = load("locomo-inkling/tbcr_v3_all1986.json")
    full_ink = load("locomo-inkling/summary.json")["arms"]["full"]
    assert abs(v3["all_1986"]["score"] - 40.51) < 0.02
    assert abs(full_ink["score"] - 37.44) < 0.02

    # 3. Local Qwen3.6-35B-A3B + MemT-1.0-Nano + LLM judge
    qt = load("locomo-qwen36/tbcr_qwen36_all1986.json")
    qf = load("locomo-qwen36/full_qwen36_all1986.json")
    qm = load("locomo-qwen36/memt_nano_local_all1986.json")
    qj = load("locomo-qwen36/llm_judge_all1986.json")
    assert abs(qt["all_1986"]["score"] - 59.63) < 0.02
    assert abs(qf["all_1986"]["score"] - 56.05) < 0.02
    assert abs(qm["all_1986"]["score"] - 27.41) < 0.02
    assert abs(qj["all_1986"]["tbcr_all"] - 63.04) < 0.02
    assert abs(qj["all_1986"]["full_all"] - 61.58) < 0.02

    # 4. LongMemEval-S (500q, Qwen3.6-35B-A3B-UD-IQ3_S)
    lme = load("locomo-qwen36/longmemeval_s_tbcr_qwen36.json")
    assert abs(lme["llm_judge_acc"] - 43.00) < 0.02
    assert abs(lme["avg_input_tokens"] - 711.3) < 0.2

    # 5. WikiBigEdit T1 (N=10,000 facts, n=100 eval)
    wbe_q = load("locomo-qwen36/wikibigedit_qwen36_n10000.json")
    wbe_s = load("locomo-gpt62-sol/wikibigedit_gpt62_sol_n10000.json")
    wbe_e = load("wikibigedit-t1/tbcr_n10000_softid.json")
    assert wbe_q["update_em"] == 100.0 and wbe_q["loc_keep_em"] == 91.0
    assert wbe_s["metrics"]["update"]["em"] == 99.0 and wbe_s["loc_keep_em"] == 85.0
    assert abs(wbe_e["avg_tbcr_input_tokens"] - 134.4) < 0.2

    # 6. Preprint files and figures exist
    for rel in (
        "preprint/TBCR_v0_1_en.pdf",
        "preprint/TBCR_v0_1_ja.pdf",
        "preprint/TBCR_v0_1_en.md",
        "preprint/TBCR_v0_1_ja.md",
        "core/tbcr_core.py",
    ):
        assert (ROOT / rel).is_file(), f"Missing {rel}"
    figs = sorted((ROOT / "figs").glob("fig-*.png"))
    assert len(figs) == 8, f"Expected 8 figures, found {len(figs)}"

    print(
        "[PASS] TBCR v0.1 artifact verification complete: "
        f"gpt-6.2-sol 0.5k={sol['overall']['tbcr_score']:.4f}, "
        f"Inkling={v3['all_1986']['score']:.2f}% vs {full_ink['score']:.2f}%, "
        f"Qwen3.6={qt['all_1986']['score']:.2f}% (Judge {qj['all_1986']['tbcr_all']:.2f}%), "
        f"LME-S={lme['llm_judge_acc']:.2f}%, "
        f"WBE Qwen3.6 Upd={wbe_q['update_em']:.1f}%/Loc={wbe_q['loc_keep_em']:.1f}%, "
        f"figs={len(figs)}."
    )


if __name__ == "__main__":
    main()
