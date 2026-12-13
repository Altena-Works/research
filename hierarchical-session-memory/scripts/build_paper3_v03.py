"""
Paper 3 Preprint v0.3 Builder (EN & JA):
  Standalone upgrade over v0.2:
  - Adds surgical 1-2 sentence theoretical remark + formal citation to OpenAI (Dec 2026)
    'Arithmetic tensor geometry' (Theorem 1.1 & Corollary 1.2) explaining why 2-way pairwise
    cuts (Flat RPER) miss 3-way shared-index bindings (Query, Session, Fact) under Euclidean/low-rank approximation.
  - Strictly standalone (zero 5-paper / 4D series framing; zero internal codenames).
"""
from __future__ import annotations

import build_paper3_v02 as v02

DOCS_DIR = v02.DOCS_DIR

ATG_NOTE_EN = (
    " From a theoretical standpoint, this 0% → 100% jump reflects a structural multi-way obstruction: "
    "under the planar tensor-capacity lower bound of OpenAI (2026) [11] (Theorem 1.1 &amp; Corollary 1.2), "
    "approximating a 3-way shared-index binding such as <code>(Query, Session, Fact)</code> via 2-point pairwise cuts "
    "incurs an irreducible 3/2 wire-capacity overhead that persists under Euclidean approximation, motivating explicit "
    "session-vertex factorization."
)

ATG_NOTE_JA = (
    " 理論的にも、この 0%→100% の跳躍は 3 点共有結合 <code>(Query, Session, Fact)</code> の幾何的障壁に対応する："
    "OpenAI (2026) [11]（Theorem 1.1・Corollary 1.2）の平面テンソル容量下界によれば、3 点共有インデックスを 2 点間カット（Flat 検索）で"
    "近似する限り、ユークリッド近似誤差下でも不可避な 3/2 容量障壁が残るため、セッション頂点の明示的因子分解が不可欠となる。"
)

ATG_REF = (
    "  <li>OpenAI, <em>Arithmetic tensor geometry</em>, OpenAI Math Release preprint "
    "(OAI:Arithmetic-tensor-geometry-December-11-2026), Dec. 2026.</li>\n</ol>"
)


def patch_en(html: str) -> str:
    html = html.replace("v0.2", "v0.3")
    html = html.replace(
        "Only <strong>2D Union Dual-Path (<code>k_1=12 ∪ k_2=4</code>)</strong> achieves <strong>100.0% on both</strong>.</p>",
        "Only <strong>2D Union Dual-Path (<code>k_1=12 ∪ k_2=4</code>)</strong> achieves <strong>100.0% on both</strong>." + ATG_NOTE_EN + "</p>",
    )
    html = html.replace("</ol>", ATG_REF, 1)
    return html


def patch_ja(html: str) -> str:
    html = html.replace("v0.2", "v0.3")
    html = html.replace(
        "<strong>2D Union Dual-Path のみが両方 100.0%</strong> を達成した。</p>",
        "<strong>2D Union Dual-Path のみが両方 100.0%</strong> を達成した。" + ATG_NOTE_JA + "</p>",
    )
    html = html.replace("</ol>", ATG_REF, 1)
    return html


def main():
    v02.render_pdf(patch_en(v02.build_en_html()), DOCS_DIR / "Paper3_Hierarchical_RPER_v0_3_en.pdf")
    v02.render_pdf(patch_ja(v02.build_ja_html()), DOCS_DIR / "Paper3_Hierarchical_RPER_v0_3.pdf")


if __name__ == "__main__":
    main()
