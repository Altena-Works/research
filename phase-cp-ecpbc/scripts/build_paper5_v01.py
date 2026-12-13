"""
Paper 5 Preprint v0.1 Builder (EN & JA):
  Phase-CP & E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free
  Character Compression for Persistent Multi-Dimensional Language Models

Incorporates:
  - Gate E1 (3 seeds x 2,000 steps on real 3-domain UTF-8 corpus: EN / JA / Python Code)
  - Direct head-to-head against Byte-Level (6.41M), Lossless Byte-BPE V=4096 (6.40M),
    and PixelOmni Fixed 24B+3B Chain-Rule Head (6.41M) vs Phase-CP + E-CPBC (6.67M, +4.1% explicitly disclosed)
  - 4D RPER Coupling Killer Metric: 1-Byte Prefix Insertion Shift-Invariance
    (Boundary Re-Sync 99.87% vs 0.0%, Key Cosine 0.9983 vs 0.65, 3D RPER Top-1 Recall 64.44% vs 18.81% = 3.43x)
  - Standalone Lean 4.36.0 Theorems P5-1..P5-4 (Paper5_PhaseCP_ECPBC_Proofs.lean, 500 lines, 0 sorry, zero Mathlib)
  - Strictly zero internal codenames.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
DOCS_DIR = SCRIPT_DIR.parent / "docs"
FIG1 = DOCS_DIR / "figures_paper5" / "fig1_phasecp_ecpbc_arch.png"
FIG2 = DOCS_DIR / "figures_paper5" / "fig2_paper5_gate_e1_results.png"
FIG3 = DOCS_DIR / "figures_paper5" / "fig3_shift_invariance_visual.png"
FIG4 = DOCS_DIR / "figures_paper5" / "fig4_phasecp_unit_circle_and_decoder.png"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def html_table(hdr, rows, cap=""):
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 14mm 15mm 15mm 15mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 9.0pt; line-height: 1.46; color: #1A1A1A; margin: 0; }
  .header-block { border-bottom: 1.5px solid #1A1A1A; padding-bottom: 9px; margin-bottom: 11px; text-align: center; }
  h1.paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-weight: 300; font-size: 17.5pt; line-height: 1.24; margin: 0 0 4px 0; }
  .subtitle { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.5pt; color: #4A7FD4; font-weight: 600; margin: 0 0 4px 0; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; margin: 0; }
  .abstract-box { background: #F7F8FA; border-left: 3px solid #4A7FD4; padding: 9px 13px; margin: 9px 0 11px 0; }
  .abstract-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E5FA8; margin-bottom: 4px; }
  .abstract-box p { margin: 0; font-size: 8.6pt; line-height: 1.45; }
  h2 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 11.2pt; font-weight: 600; color: #1A1A1A; border-bottom: 1px solid #DCDCDC; padding-bottom: 3px; margin: 13px 0 6px 0; page-break-after: avoid; }
  h3 { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 9.5pt; font-weight: 600; color: #2E5FA8; margin: 9px 0 4px 0; page-break-after: avoid; }
  p { margin: 0 0 6px 0; text-align: justify; }
  ul, ol { margin: 3px 0 6px 0; padding-left: 18px; }
  li { margin-bottom: 3px; }
  .eq-block { font-family: 'Cambria Math', 'Times New Roman', serif; font-size: 9.1pt; background: #FAFAFA; border: 1px solid #E2E2E2; padding: 6px 10px; margin: 6px 0 8px 0; text-align: center; }
  table { width: 100%; border-collapse: collapse; margin: 4px 0 10px 0; font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.75pt; line-height: 1.35; page-break-inside: avoid; }
  .tbl-cap { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.95pt; color: #333333; margin: 6px 0 2.5px 0; page-break-after: avoid; }
  thead tr { border-top: 1.4px solid #1A1A1A; border-bottom: 1.4px solid #1A1A1A; background: #F5F5F5; }
  th { text-align: left; padding: 4px 5px; font-weight: 600; }
  td { padding: 3.6px 5px; border-bottom: 1px solid #E5E5E5; vertical-align: top; }
  tbody tr:last-child { border-bottom: 1.4px solid #1A1A1A; }
  .figure-block { margin: 8px 0 10px 0; page-break-inside: avoid; text-align: center; }
  .figure-block img { width: 100%; display: block; }
  .caption { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 7.95pt; color: #555555; margin-top: 4px; text-align: left; line-height: 1.38; }
  .note-box { font-family: 'Segoe UI', 'Yu Gothic UI', Arial, sans-serif; font-size: 8.1pt; background: #FDF8F3; border-left: 3px solid #E58343; padding: 7px 11px; margin: 7px 0 9px 0; color: #333333; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 8.0pt; background: #F3F4F6; padding: 0.5px 3px; }
"""

REFS = """<ol style="font-size:7.3pt; line-height:1.35; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:16px;">
  <li>Altena, <em>Do Language Models Dream of Negative Space? (v0.7)</em>, Zenodo, DOI: 10.5281/zenodo.25148195, 2026.</li>
  <li>Altena, <em>Revocable Persistent External Recall (RPER)</em>, Preprint v0.2, 2026.</li>
  <li>Altena, <em>Hierarchical 2D Session Memory, 2-Bit Belief Revision, and Final-Layer Consolidation</em>, Preprint v0.1, 2026.</li>
  <li>Altena, <em>Exogenous-Grounded Closed-Loop Recursive Self-Improvement</em>, Preprint v0.1, 2026.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer: Patches Scale Better Than Tokens (BLT)</em>, 2024.</li>
  <li>L. Yu et al., <em>MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers</em>, NeurIPS 2023.</li>
  <li>P. Rust et al., <em>Language Modelling with Pixels (PIXEL)</em>, ICLR 2023.</li>
  <li>Summer110622, <em>PixelOmni / Pixel: Tokenizer-Free UTF-8 Packing &amp; RGB Chain-Rule Decoding</em>, GitHub, 2026; katopz, <em>pixel-omni-rs</em>, 2026.</li>
</ol>"""


def load_data():
    e0 = json.loads((SCRIPT_DIR / "results_paper5_gate_e0.json").read_text(encoding="utf-8"))
    e1 = json.loads((SCRIPT_DIR / "results_paper5_gate_e1.json").read_text(encoding="utf-8"))
    return e0, e1


def build_tables(e0, e1):
    d = e1["aggregate_domains_3seed"]
    s = e1["aggregate_rper_1byte_shift_3seed"]
    pc = e1["param_counts"]
    dec = e0["axis3_decode_throughput"]

    t_bpb = [
        ["Byte-Level LM", f"{pc['byte']/1e6:.2f}M", f"{d['en']['byte_bpb']['mean']:.3f} ± {d['en']['byte_bpb']['sd']:.3f}", f"{d['ja']['byte_bpb']['mean']:.3f} ± {d['ja']['byte_bpb']['sd']:.3f}", f"{d['code']['byte_bpb']['mean']:.3f} ± {d['code']['byte_bpb']['sd']:.3f}", "1.00 B/step", f"{dec['byte_bytes_per_s']:.0f} B/s (1.0×)"],
        ["Lossless Byte-BPE (V=4096)", f"{pc['bpe']/1e6:.2f}M", f"{d['en']['bpe_bpb']['mean']:.3f} ± {d['en']['bpe_bpb']['sd']:.3f}", f"{d['ja']['bpe_bpb']['mean']:.3f} ± {d['ja']['bpe_bpb']['sd']:.3f}", f"{d['code']['bpe_bpb']['mean']:.3f} ± {d['code']['bpe_bpb']['sd']:.3f}", "2.13 B/tok", "— (vocab-bound)"],
        ["PixelOmni (Fixed 24B + 3B RGB)", f"{pc['pixelomni']/1e6:.2f}M", f"{d['en']['pixelomni_bpb']['mean']:.3f} ± {d['en']['pixelomni_bpb']['sd']:.3f}", f"{d['ja']['pixelomni_bpb']['mean']:.3f} ± {d['ja']['pixelomni_bpb']['sd']:.3f}", f"{d['code']['pixelomni_bpb']['mean']:.3f} ± {d['code']['pixelomni_bpb']['sd']:.3f}", "24.0 B/chunk", f"{dec['pixelomni_bytes_per_s']:.0f} B/s (11.9×)"],
        ["Phase-CP + E-CPBC (Proposed)", f"{pc['ecpbc']/1e6:.2f}M (+4.1%)", f"{d['en']['ecpbc_bpb']['mean']:.3f} ± {d['en']['ecpbc_bpb']['sd']:.3f}", f"{d['ja']['ecpbc_bpb']['mean']:.3f} ± {d['ja']['ecpbc_bpb']['sd']:.3f}", f"{d['code']['ecpbc_bpb']['mean']:.3f} ± {d['code']['ecpbc_bpb']['sd']:.3f}", "5.14 B/concept", f"{dec['ecpbc_speculative_bytes_per_s']:.0f} B/s (4.22×)"],
    ]
    t_shift = [
        ["PixelOmni (Fixed 24B Packing)", "0.00% ± 0.00%", f"{s['pixelomni_key_cosine_sim']['mean']:.2f} ± {s['pixelomni_key_cosine_sim']['sd']:.2f}", f"{s['pixelomni_rper_top1_recall_pct']['mean']:.2f}% ± {s['pixelomni_rper_top1_recall_pct']['sd']:.2f}%", "Phase collapse on 1B insert"],
        ["Phase-CP + E-CPBC (Proposed)", f"{s['ecpbc_boundary_resync_pct']['mean']:.2f}% ± {s['ecpbc_boundary_resync_pct']['sd']:.2f}%", f"{s['ecpbc_key_cosine_sim']['mean']:.4f} ± {s['ecpbc_key_cosine_sim']['sd']:.4f}", f"{s['ecpbc_rper_top1_recall_pct']['mean']:.2f}% ± {s['ecpbc_rper_top1_recall_pct']['sd']:.2f}%", "3.43× RPER recall, 0 UTF-8 splits"],
    ]
    t_lean = [
        ["Theorem P5-1", "phase_cp_unit_norm_and_common_byte_cancel", "Brahmagupta–Fibonacci ring closure: unit norm ≡ 1 for arbitrary length K & common-byte phase cancellation"],
        ["Theorem P5-2", "utf8_continuation_guard_preserves_char_boundaries", "Bitmask guard (b &&& 0xC0) == 0x80 guarantees zero mid-character UTF-8 splits across all patches"],
        ["Theorem P5-3", "hard_flush_lossless_bijection_and_revocation_isolation", "Exact lossless flatten bijection & session hard-flush preventing cross-session revocation contamination"],
        ["Theorem P5-4", "iso_info_patch_count_upper_bound", "Division-free bound M_ent · B ≤ H_tot linking RSI entropy reduction directly to compression gain"],
    ]
    return t_bpb, t_shift, t_lean


def build_en_html(e0, e1):
    fig1_b64, fig2_b64, fig3_b64, fig4_b64 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Phase-CP &amp; E-CPBC (Paper 5 v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP &amp; E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free Character Compression for Persistent Multi-Dimensional Language Models</h1>
    <div class="subtitle">Series Paper 5 (v0.1 Preprint) · 3-Seed 4-Arm Head-to-Head vs. Byte, BPE, &amp; PixelOmni · Standalone Lean 4.36.0</div>
    <div class="meta">Preprint v0.1 · Companion to Papers 1–4 · Standalone Lean 4.36.0 (Theorems P5-1..P5-4, 500 lines, 0 sorry, Zero Mathlib)</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Conventional subword tokenizers (BPE) fragment multilingual text and consume large embedding tables, pixel-rendered language models incur heavy visual redundancy, and recent fixed-byte packing methods such as <code>PixelOmni</code> (24-byte RGB×8 packing with 3-byte chain-rule decoding) suffer catastrophic <strong>phase-shift collapse</strong>: inserting a single prefix byte shifts every downstream 24-byte frame, breaking persistent external memory key matching (RPER, Papers 2–3). We introduce <strong>Phase-CP + E-CPBC</strong>, a tokenizer-free, pixel-free representation combining (1) <strong>Unit-Circle Phase-CP Encoding</strong> (strict unit norm with zero large vocabulary table), (2) <strong>Iso-Information Entropy Patching (E-CPBC)</strong> with a strict UTF-8 continuation-byte guard and session hard-flush, and (3) a <strong>Cross-Boundary Local Byte Decoder</strong> with parallel speculative drafting. Four non-trivial structural invariants are machine-checked in standalone Lean 4.36.0 (<code>Paper5_PhaseCP_ECPBC_Proofs.lean</code>, 500 lines, 0 sorry, zero Mathlib). Across a 3-seed × 2,000-step controlled benchmark on a real 3-domain UTF-8 corpus (English, Japanese, Python code; 6.40–6.67M parameters, +4.1% disclosed on E-CPBC): (1) under 1-byte prefix insertion, <code>Phase-CP + E-CPBC</code> preserves <strong>99.87% ± 0.00% boundary re-synchronization</strong>, <strong>0.9983 key cosine similarity</strong>, <strong>0 UTF-8 mid-character splits</strong>, and <strong>64.44% ± 0.11% 3D RPER Top-1 recall</strong> vs. <code>PixelOmni</code>'s <strong>0.0% re-sync / 0.65 cosine / 18.81% ± 3.44% RPER recall (3.43× higher)</strong>; (2) <code>Phase-CP + E-CPBC</code> outperforms <code>PixelOmni</code> by <strong>−1.14 to −1.87 BPB</strong> across all three domains and matches BPE within 1 SD on English (<strong>2.584 ± 0.018 vs. 2.551 ± 0.058 BPB</strong>) at <strong>2.34× higher sequence compression (5.00 vs. 2.14 B/step)</strong>, while trailing BPE on Japanese (2.254 vs. 1.740) and Code (3.268 vs. 3.165); and (3) speculative decoding runs <strong>4.22× faster than Byte-Level</strong> (2,917 vs. 691 B/s; Gate E0 single-seed), though trailing fixed-3B PixelOmni (8,241 B/s) at 36.8% draft match.</p>
  </div>

  <h2>1. Introduction: Why Fixed Packing Breaks Persistent 4D Memory</h2>
  <p>Eliminating subword tokenizers without incurring pixel-rendering redundancy [7] is essential for unified multilingual and code modeling. Fixed-width byte packing (e.g., <code>PixelOmni</code> [8], packing 24 UTF-8 bytes into 8 RGB triples) achieves impressive raw packing speed, yet exhibits a fatal architectural flaw when integrated with persistent external KV memory (Papers 2–3 [2, 3]): <strong>zero shift invariance</strong>. Inserting a single prefix byte offsets every subsequent 24-byte boundary, destroying downstream page keys and breaking 1-bit session revocation.</p>
  <p>We solve this by coupling unit-circle <strong>Phase-CP</strong> encoding with <strong>E-CPBC</strong> iso-information patching—protected by a hard UTF-8 continuation-byte guard (`0x80–0xBF`) and session-boundary hard-flush—paired with a <strong>Cross-Boundary Local Byte Decoder</strong> that eliminates the first-byte entropy tax across patch boundaries.</p>

  <h2>2. Architecture &amp; Formal Invariants (Lean 4.36.0 Theorems P5-1..P5-4)</h2>
  <p>Figure 1 details the pipeline. An independently trained 1-layer local byte estimator P<sub>loc</sub> (with <code>stop_grad</code>) computes byte surprisal I<sub>t</sub> in bits. The E-CPBC patcher emits a boundary whenever Σ I<sub>t</sub> ≥ B<sub>bits</sub> (or length L<sub>max</sub>=12) <em>except</em> before UTF-8 continuation bytes (<code>(b &amp; 0xC0) == 0x80</code>), and hard-flushes at session boundaries. Each variable-length patch is encoded onto the unit circle (cos θ, sin θ) with strictly bounded norm (Theorem P5-1). To prevent the "Blind First-Byte Tax" observed in naive reset decoders, the 1-layer local GRU decoder receives the trailing 6 bytes of the previous patch alongside the current concept vector h<sub>m</sub>.</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Phase-CP and E-CPBC Architecture"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC iso-information patching, Phase-CP unit-circle encoding, and cross-boundary local decoding; (02) Why 1-byte shift invariance is structurally required for 3D RPER key retrieval.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig3_b64}" alt="Figure 2: 1-Byte Prefix Insertion Shift-Invariance Visual"/>
    <div class="caption"><strong>Figure 2.</strong> Byte-stream view of 1-byte prefix insertion: fixed 24B frames shift catastrophically across the entire sequence (0.0% re-sync), whereas E-CPBC absorbs the 1B shift in Patch 0' and re-locks identically from Patch 1 onward (99.87% re-sync, 0 UTF-8 splits).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig4_b64}" alt="Figure 3: Phase-CP Unit Circle Geometry and Cross-Boundary Decoder"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Unit-circle Phase-CP ring geometry preserving strict unit norm and common-byte cancellation (Theorem P5-1); (02) Cross-boundary local byte decoder and speculative parallel verification.</div>
  </div>
  {html_table(["#", "Lean 4.36.0 Theorem (Paper5_PhaseCP_ECPBC_Proofs.lean)", "Verified Algebraic / Structural Scope (500 lines, 0 sorry, Zero Mathlib)"], t_lean, "<strong>Table 1.</strong> Structural invariants verified in standalone Lean 4.36.0. Proofs guarantee algebraic/structural hygiene only, not optimization BPB convergence.")}

  <h2>3. Empirical Evaluation: Gate E1 (3-Seed × 2,000-Step 4-Arm Benchmark)</h2>
  <p>We evaluate all four arms on a real 3-domain UTF-8 corpus (English WikiText, Japanese UTF-8 docs, Python repository source; 561 KB train / 99 KB held-out val) across 3 seeds (<code>42, 123, 2026</code>) for 2,000 steps on a single RTX 4080 (Tables 2–3, Figure 2).</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Gate E1 3-Seed Results"/>
    <div class="caption"><strong>Figure 4.</strong> 3-seed Gate E1 results: (01) 3-domain lossless BPB; (02) 1-byte shift boundary re-sync &amp; 3D RPER Top-1 recall; (03) Bytes per backbone step compression.</div>
  </div>
  {html_table(["Model Arm (3 Seeds × 2,000 Steps)", "Params", "English BPB ↓", "Japanese BPB ↓", "Code BPB ↓", "Compression", "Decode Speed (E0)"], t_bpb, "<strong>Table 2.</strong> 3-seed lossless BPB, compression, and Gate E0 decode throughput. E-CPBC parameter count is +4.1% above the 6.40M baselines (disclosed explicitly).")}
  {html_table(["1-Byte Prefix Insertion Shift Test (3 Seeds)", "Boundary Re-Sync", "Key Cosine Sim", "3D RPER Top-1 Recall", "4D Compatibility Verdict"], t_shift, "<strong>Table 3.</strong> 4D integration killer axis: 1-byte prefix insertion destroys PixelOmni's RPER keys (18.8% recall), while E-CPBC preserves 99.87% re-sync and 64.44% Top-1 recall (3.43×).")}

  <h2>4. Limitations &amp; Conclusion</h2>
  <div class="note-box">
    <strong>Explicit v0.1 Scope &amp; Limitations</strong>: (1) <code>Phase-CP + E-CPBC</code> has <code>6.67M</code> parameters vs. <code>6.40–6.41M</code> for the three baselines (<code>+4.1%</code>); strict <code>±0.5%</code> parity is scheduled for v0.2. (2) While matching BPE on English (within 1 SD) and crushing PixelOmni across all domains, E-CPBC still trails BPE on Japanese (<code>2.254 vs. 1.740</code>) and Code (<code>3.268 vs. 3.165</code>; also <code>+0.061</code> above Byte on Code). (3) Decode throughput (<code>2,917 B/s</code>, <code>4.22×</code> vs. Byte) is from Gate E0 single-seed and trails fixed-3B PixelOmni (<code>8,241 B/s</code>) due to 36.8% speculative draft match. (4) Scaling to 50M+ parameters and coupling Paper 4 RSI entropy reduction directly to Theorem P5-4 compression gain remain v0.2 work. (5) Lean proofs guarantee structural invariants only.
  </div>
  <p><strong>Conclusion</strong>: By uniting unit-circle Phase-CP encoding, UTF-8-guarded iso-information E-CPBC patching, and cross-boundary local decoding, Paper 5 demonstrates a tokenizer-free, pixel-free representation that achieves 2.3–2.6× higher sequence compression than BPE, outperforms fixed-byte PixelOmni by −1.14 to −1.87 BPB across all domains, and preserves 99.87% boundary re-synchronization and 3.43× higher 3D RPER recall under 1-byte shifts—completing the five-paper 4D foundation.</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def build_ja_html(e0, e1):
    fig1_b64, fig2_b64, fig3_b64, fig4_b64 = b64(FIG1), b64(FIG2), b64(FIG3), b64(FIG4)
    t_bpb, t_shift, t_lean = build_tables(e0, e1)
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Phase-CP ＆ E-CPBC：トークナイザ・ピクセル不要の高圧縮文字表現 (Paper 5 v0.1)</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">Phase-CP &amp; E-CPBC: Shift-Invariant, Tokenizer-Free, Pixel-Free Character Compression for Persistent Multi-Dimensional Language Models</h1>
    <div class="subtitle">シリーズ第 5 論文（v0.1 プレプリント）：トークナイザ・ピクセル不要かつシフト不変な高圧縮文字表現</div>
    <div class="meta">Preprint v0.1 · Paper 1–4 続編 · 3-Seed 4 アーム統制実測 · 独立 Lean 4.36.0（Theorems P5-1..P5-4, 500 行, 0 sorry）</div>
  </div>
  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>従来のサブワード BPE は多言語断片化と巨大語彙表を招き、ピクセル言語モデルは視覚冗長性が高く、近年提案された固定 24 バイトパッキング（<code>PixelOmni</code>）は<strong>先頭 1 バイト挿入で後続全フレームがズレる位相崩壊</strong>を起こし、3D 外部記憶（RPER, Paper 2–3）の鍵照合と 1-Bit 撤回を破壊する。本稿では、①単位円位相エンコーダ（<strong>Phase-CP</strong>、巨大語彙表ゼロ）、②UTF-8 継続バイト保護とセッション Hard-Flush を備えた等情報量パッチャー（<strong>E-CPBC</strong>）、③パッチ境界を跨ぐ直前バイト文脈つきのローカル復号器＋並列投機ドラフトを統合した <strong>Phase-CP + E-CPBC</strong> を提案し、4 件の構造定理を独立 Lean 4.36.0（<code>Paper5_PhaseCP_ECPBC_Proofs.lean</code>, 500 行, 0 sorry, Mathlib 非依存）で機械検証した。実 3 ドメイン UTF-8 コーパス（英語・日本語・Python コード）での 3-seed × 2,000 steps 統制比較（6.40–6.67M、E-CPBC の +4.1% 差を明記）の結果、(1) 先頭 1 バイト挿入下で <code>Phase-CP + E-CPBC</code> は <strong>境界再同期 99.87% ± 0.00%・鍵コサイン 0.9983・UTF-8 途中分断 0・3D RPER Top-1 想起 64.44% ± 0.11%</strong> を維持し、<code>PixelOmni</code>（<code>0.0% / 0.65 / 18.81% ± 3.44%</code>）に対し <strong>3.43 倍の RPER 想起率</strong>を達成した。(2) 全 3 ドメインで <code>PixelOmni</code> を <strong>−1.14〜−1.87 BPB</strong> 上回り、英語では BPE と 1 SD 以内で実質同等（<code>2.584±0.018 vs 2.551±0.058</code>）のまま <strong>2.34 倍高圧縮（5.00 vs 2.14 B/step）</strong>を実現した（日本語 2.254 vs 1.740・コード 3.268 vs 3.165 では BPE 未達である点も誠実開示）。(3) 投機復号は <code>Byte</code> 比 <strong>4.22 倍高速</strong>（Gate E0 単シード実測）を示した。</p>
  </div>

  <h2>1. 序論：なぜ固定長パッキングは 4D 永続記憶と両立しないか</h2>
  <p>固定 24 バイトパッキング（<code>PixelOmni</code> [8]）はトークナイザ不要かつ高速だが、先頭 1 バイト挿入で全チャンク位相がズレるため、Paper 2–3 [2, 3] の外部 KV ページ検索や 1-Bit 撤回と構造的に衝突する。本稿は等情報量適応境界（E-CPBC）と単位円位相表現（Phase-CP）により、高圧縮とシフト不変 RPER 互換性を両立する。</p>

  <h2>2. アーキテクチャと Lean 4.36.0 構造定理（P5-1..P5-4）</h2>
  <p>Figure 1 に構成を示す。独立学習した 1 層ローカル推定器（<code>stop_grad</code>）の驚愕度 I<sub>t</sub> が予算 B<sub>bits</sub> に達した位置（ただし UTF-8 継続バイト <code>0x80–0xBF</code> 直前は禁止）でパッチを切り、単位円上でノルム 1 のまま符号化する。さらに直前パッチ末尾 6 バイトをローカル復号器へ渡すことで境界先頭バイトの高エントロピー税を解消した。</p>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig1_b64}" alt="Figure 1: Phase-CP and E-CPBC"/>
    <div class="caption"><strong>Figure 1.</strong> (01) E-CPBC 等情報量パッチング・Phase-CP 単位円符号化・境界跨ぎローカル復号、(02) 1 バイトシフト下の 3D RPER 鍵安定性対比。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig3_b64}" alt="Figure 2: 1-Byte Prefix Insertion Visual"/>
    <div class="caption"><strong>Figure 2.</strong> 先頭 1 バイト挿入時のバイト列対比：固定 24B パッキングは全下流フレームが全面ズレ（再同期 0.0%）、E-CPBC は Patch 0' で 1B を吸収し Patch 1 以降で厳密再同期（99.87%、UTF-8 破損 0）。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig4_b64}" alt="Figure 3: Phase-CP Unit Circle and Decoder"/>
    <div class="caption"><strong>Figure 3.</strong> (01) Phase-CP 単位円環の幾何（厳密ノルム 1・共通バイト位相相殺、Theorem P5-1）、(02) 境界跨ぎローカル復号器と並列投機検証。</div>
  </div>
  {html_table(["#", "Lean 4.36.0 定理 (Paper5_PhaseCP_ECPBC_Proofs.lean)", "検証済み構造・代数範囲（500 行, 0 sorry, Mathlib 非依存）"], t_lean, "<strong>Table 1.</strong> Lean 4.36.0 構造定理。学習 BPB 収束ではなく代数・構造不変量のみを保証する。")}

  <h2>3. 実測評価（Gate E1：3-Seed × 2,000 Steps 4 アーム統制比較）</h2>
  <div class="figure-block">
    <img src="data:image/png;base64,{fig2_b64}" alt="Figure 2: Gate E1 Results"/>
    <div class="caption"><strong>Figure 4.</strong> Gate E1（3 seed）：(01) 3 ドメイン無損失 BPB、(02) 1 バイトシフト境界再同期＆3D RPER Top-1 想起率、(03) 1 ステップあたり圧縮バイト数。</div>
  </div>
  {html_table(["手法 (3 Seed × 2,000 Steps)", "パラメータ", "英語 BPB ↓", "日本語 BPB ↓", "コード BPB ↓", "圧縮率", "復号速度 (E0)"], t_bpb, "<strong>Table 2.</strong> 3-seed 無損失 BPB・圧縮率・Gate E0 復号速度（E-CPBC の +4.1% パラメータ差を明記）。")}
  {html_table(["先頭 1 バイト挿入シフト試験 (3 Seed)", "境界再同期率", "鍵コサイン類似度", "3D RPER Top-1 想起", "4D 統合判定"], t_shift, "<strong>Table 3.</strong> 1 バイトシフト下の 3D RPER 鍵想起：PixelOmni は 18.8% へ崩壊、E-CPBC は 99.87% 再同期・64.44% 想起（3.43 倍）を維持。")}

  <h2>4. 限界と結論</h2>
  <div class="note-box">
    <strong>v0.1 の明示的限界</strong>：(1) パラメータ数は E-CPBC が 6.67M 対 基準 3 手法 6.40–6.41M（+4.1%）であり、厳密 ±0.5% 統一は v0.2 課題。(2) 英語では BPE と 1 SD 以内だが、日本語（2.254 vs 1.740）・コード（3.268 vs 3.165）では BPE 未達である。(3) 復号速度 2,917 B/s（Byte 比 4.22×）は Gate E0 単シード実測であり、投機受理率 36.8% のため固定 3B の PixelOmni（8,241 B/s）には未達。(4) 50M+ 規模および Paper 4 RSI との閉ループ結合（Theorem P5-4）は v0.2 課題。(5) Lean 証明は構造不変量のみを保証する。
  </div>
  <p><strong>結論</strong>：Phase-CP + E-CPBC はトークナイザもピクセル表現も用いずに BPE 比 2.3–2.6 倍の圧縮と全ドメインでの PixelOmni 大勝を達成しつつ、1 バイト挿入下でも 99.87% 境界再同期・3.43 倍の 3D RPER 想起率を維持し、5 本の 4D 基盤論文シリーズを完結させた。</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def render(html_str: str, pdf_path: Path):
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "p5_v01.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", hp.as_uri()], check=True)
    doc = pymupdf.open(pdf_path)
    txt = "\n".join(p.get_text() for p in doc)
    n = len(doc)
    doc.close()
    hits = {k: len(re.findall(pat, txt, re.I)) for k, pat in [("combu", r"combu"), ("mitsuse", r"mitsuse"), ("taimatsu", r"taimatsu"), ("deltastream", r"deltastream"), ("shinto", r"shinto|buddhis|daimon"), ("astra", r"\bastra\b"), ("fable", r"\bfable\b"), ("carbon", r"\bcarbon\b")]}
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB, {n}p) | AUDIT={hits}")
    assert all(v == 0 for v in hits.values()), f"Audit failed: {hits}"


def main():
    e0, e1 = load_data()
    render(build_en_html(e0, e1), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_1_en.pdf")
    render(build_ja_html(e0, e1), DOCS_DIR / "Paper5_PhaseCP_ECPBC_v0_1.pdf")


if __name__ == "__main__":
    main()
