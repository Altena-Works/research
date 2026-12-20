"""
Self-Contained Preprint v0.2 Builder (EN & JA) + Dynamic README Generator:
  Bijective Patch Transformer: Tokenizer-Free Byte Language Modeling
  with Cross-Boundary Causal Coupling and Static-Graph Decoding

Every empirical metric, audit count, and formal verification figure is bound dynamically
to results/results_bpt_v01.json and results/results_bpt_v02_theory.json.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGS_DIR = BASE_DIR / "figs"
PREPRINT_DIR = BASE_DIR / "preprint"
ARCHIVE_DIR = PREPRINT_DIR / "archive"
PREPRINT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
LEAN_PATH = BASE_DIR / "lean" / "Bijective_Patch_Transformer_Proofs.lean"
BROWSER = os.environ.get("EDGE_PATH", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

EN_TITLE = "Bijective Patch Transformer: Tokenizer-Free Byte Language Modeling with Cross-Boundary Causal Coupling and Static-Graph Decoding"
JA_TITLE = "Bijective Patch Transformer：境界横断因果結合と固定形状グラフ復号によるトークナイザ不要バイト列言語モデリング"


def b64(name: str) -> str:
    return base64.b64encode((FIGS_DIR / name).read_bytes()).decode("ascii")


def html_table(hdr: list[str], rows: list[list[str]], cap: str = "") -> str:
    c = f'<div class="tbl-cap">{cap}</div>' if cap else ""
    ths = "".join(f"<th>{h}</th>" for h in hdr)
    trs = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"{c}<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


CSS = """
  @page { size: A4; margin: 13mm 14mm 14mm 14mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.0pt; color: #636363; } }
  body { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 8.6pt; line-height: 1.42; color: #1A1A1A; margin: 0; }
  .header-block { text-align: center; border-bottom: 1.5px solid #1A1A1A; padding-bottom: 9px; margin-bottom: 10px; }
  .paper-title { font-family: 'Segoe UI Light', 'Yu Gothic UI Light', Arial, sans-serif; font-size: 14.2pt; font-weight: 300; line-height: 1.26; margin: 0 0 5px 0; color: #1A1A1A; text-align: center; }
  .author { font-family: Georgia, 'Times New Roman', serif; font-size: 9.0pt; font-weight: 600; color: #1A1A1A; margin-bottom: 3px; text-align: center; }
  .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.6pt; color: #636363; text-align: center; }
  .abstract-box { background: #F8F9FB; border-top: 1px solid #DCDCDC; border-bottom: 1px solid #DCDCDC; padding: 7.5px 13px; margin: 0 0 10px 0; }
  .abstract-title { font-family: Georgia, 'Times New Roman', serif; font-size: 8.8pt; font-weight: 700; color: #1A1A1A; margin-bottom: 3.5px; text-align: center; }
  .abstract-box p { margin: 0; font-size: 8.3pt; line-height: 1.41; text-align: justify; }
  h2 { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 10.2pt; font-weight: 700; color: #1A1A1A; border-bottom: 0.8px solid #DCDCDC; padding-bottom: 2px; margin: 11px 0 5.5px 0; page-break-after: avoid; }
  h3 { font-family: Georgia, 'Times New Roman', 'Yu Mincho', serif; font-size: 9.0pt; font-weight: 700; color: #222222; margin: 8px 0 3.5px 0; page-break-after: avoid; }
  p { margin: 0 0 5.5px 0; text-align: justify; }
  ul.contrib { margin: 3px 0 6.5px 0; padding-left: 18px; }
  ul.contrib li { margin-bottom: 2.8px; text-align: justify; }
  code { font-family: Consolas, 'Courier New', monospace; font-size: 7.5pt; background: #F4F4F4; padding: 0.4px 2.6px; }
  .figure-block { margin: 7px auto 9px auto; text-align: center; page-break-inside: avoid; max-width: 94%; }
  .figure-block img { width: 100%; border: 1px solid #DCDCDC; display: block; }
  .caption { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.55pt; color: #4A4A4A; text-align: left; margin-top: 3.5px; line-height: 1.34; }
  .tbl-cap { font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.65pt; color: #333; margin: 6px 0 2.5px 0; page-break-after: avoid; }
  table { width: 100%; border-collapse: collapse; font-family: 'Segoe UI', Arial, sans-serif; font-size: 6.95pt; margin-bottom: 7.5px; page-break-inside: avoid; }
  th { background: #F5F5F5; border-top: 1.2px solid #1A1A1A; border-bottom: 1px solid #999; padding: 2.6px 3.6px; text-align: left; font-weight: 600; color: #1A1A1A; }
  td { border-bottom: 1px solid #E6E6E6; padding: 2.3px 3.6px; color: #1A1A1A; }
  tr:last-child td { border-bottom: 1.2px solid #1A1A1A; }
"""

REFS = """<ol style="font-size:6.85pt; line-height:1.27; color:#333; padding-left:16px; margin:4px 0 0 0; column-count:2; column-gap:14px;">
  <li>R. Sennrich, B. Haddow, and A. Birch, <em>Neural Machine Translation of Rare Words with Subword Units (BPE)</em>, ACL 2016.</li>
  <li>T. Kudo and J. Richardson, <em>SentencePiece</em>, EMNLP 2018.</li>
  <li>L. Xue et al., <em>ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models</em>, TACL 2022.</li>
  <li>J. H. Clark et al., <em>CANINE: Pre-training an Efficient Tokenization-Free Encoder</em>, TACL 2022.</li>
  <li>P. Rust et al., <em>Language Modelling with Pixels</em>, ICLR 2023.</li>
  <li>L. Yu et al., <em>MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers</em>, NeurIPS 2023.</li>
  <li>K. Slagle, <em>SpaceByte: Towards Deleting Tokenization from Large Language Modeling</em>, NeurIPS 2024.</li>
  <li>A. Pagnoni et al., <em>Byte Latent Transformer (BLT): Patches Scale Better Than Tokens</em>, arXiv:2412.09871, 2024.</li>
  <li>Y. Leviathan, M. Kalman, and Y. Matias, <em>Fast Inference from Transformers via Speculative Decoding</em>, ICML 2023.</li>
  <li>T. Cai et al., <em>Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads</em>, ICML 2024.</li>
  <li>L. de Moura and S. Ullrich, <em>The Lean 4 Theorem Prover and Programming Language</em>, CADE 2021.</li>
  <li>F. Yergeau, <em>UTF-8, a transformation format of ISO 10646</em>, IETF RFC 3629, 2003.</li>
</ol>"""


def load_all() -> dict:
    d = json.loads((RESULTS_DIR / "results_bpt_v01.json").read_text(encoding="utf-8"))
    d["v02"] = json.loads((RESULTS_DIR / "results_bpt_v02_theory.json").read_text(encoding="utf-8"))
    fv = d["v02"]["formal_verification"]
    lean_txt = LEAN_PATH.read_text(encoding="utf-8")
    src_thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", lean_txt, re.M)
    assert fv["build_passed"] and fv["sorry_count"] == 0 and not fv["mathlib_dependency"]
    assert src_thms == fv["theorem_identifiers"], "Lean source and formal_verification JSON out of sync; rerun bench_bpt_v02_theory.py"
    d["lean_lines"] = fv["source_lines"]
    d["lean_theorems"] = fv["theorem_identifiers"]
    d["lean_count"] = fv["public_theorems"]
    d["lean_families"] = fv["theorem_families"]
    return d


def archive_old_versions() -> list[str]:
    moved: list[str] = []
    for p in sorted(PREPRINT_DIR.glob("Bijective_Patch_Transformer_v0_1_*")):
        if p.is_file():
            dst = ARCHIVE_DIR / p.name
            if dst.exists():
                dst.unlink()
            shutil.move(str(p), str(dst))
            moved.append(p.name)
    return moved


def agg_3seed(d: dict) -> dict:
    sds = [d["seeds"][str(s)] for s in d["protocol"]["seeds"]]
    out = {}
    for mk in ["byte_lm", "bpt_k4", "bpt_k16"]:
        en = [s[mk]["bpb"]["en"] for s in sds]
        ja = [s[mk]["bpb"]["ja"] for s in sds]
        py = [s[mk]["bpb"]["py"] for s in sds]
        mn = [s[mk]["mean_bpb"] for s in sds]
        tr = [s[mk]["train_sec"] for s in sds]
        vr = [s[mk]["peak_vram_mb"] for s in sds]
        sp = [s[mk]["graph_med_bps"] for s in sds]
        out[mk] = {
            "params_M": sds[0][mk]["params_M"],
            "en": float(np.mean(en)), "ja": float(np.mean(ja)), "py": float(np.mean(py)),
            "mean": float(np.mean(mn)), "sd": float(np.std(mn, ddof=0)),
            "elapsed_sec": float(np.mean(tr)), "vram": float(np.mean(vr)),
            "graph_bps": float(np.mean(sp)),
        }
        if mk == "byte_lm":
            out[mk]["eager_bps"] = float(np.mean([s[mk]["eager_med_bps"] for s in sds]))
    return out


def make_lean_rows(lang: str) -> list[list[str]]:
    if lang == "en":
        return [
            ["BPT-1", "<code>bijective_patch_flatten_unflatten</code>, <code>chunkExact_all_len</code>", "Reversible lossless fixed-width K-byte chunking and flattening for complete-patch stream length m·K"],
            ["BPT-2", "<code>cross_boundary_causal_coverage</code>", "Output indexing, strict causality, and full previous-patch coverage of the length-(2K−1) cross-boundary buffer"],
            ["BPT-3", "<code>specVerifyStep_eq_seqDecode</code>, <code>specVerifyStep_rem_lt</code>, <code>self_spec_greedy_exact_equivalence</code>", "Exact greedy equivalence of parallel self-speculative verification relative to any deterministic sequential oracle"],
            ["BPT-4", "<code>global_attention_quadratic_compression</code>", "Exact K-fold global step reduction and K² compression of the square sequence-length term (S·K)² = S²·K²"],
            ["<strong>BPT-5 (v0.2)</strong>", "<code>async_static_graph_exact_equivalence</code>, <code>graph_refines_prefix_invariant</code>, <code>graph_refines_iff_rollout_exact</code>, <code>prefix_invariant_iff_exists_oracle</code>", "Necessary and sufficient characterization over full uncommitted buffers: PrefixInvariant(G) ⇔ ∃f, GraphRefines(G,f) ⇔ ∃f, all-state RolloutExact(G,f)"],
            ["<strong>BPT-6a–6d (v0.2)</strong>", "<code>utf8_split_window_full_recovery</code>, <code>local_window_exact</code>, <code>local_window_size</code>, <code>local_buffer_visible_iff</code>, <code>utf8_prefix_visible_iff</code>, <code>utf8_all_visible_iff</code>, <code>utf8_final_iff_all</code>, <code>utf8_all_prefix_recovery</code>, <code>utf8_sharp_counterexample</code>, <code>utf8_uniform_iff</code>, <code>utf8_rfc3629_recovery</code>, <code>utf8_rfc3629_uniform_iff</code>", "Exact half-open causal window [(p−1)K, t), physical buffer iff, per-offset/all-continuation iff (s mod K)+j &lt; 2K, constructive K&lt;m−1 witness, uniform iff K ≥ m−1, and RFC 3629 uniform iff K ≥ 3"],
            ["<strong>BPT-7a (v0.2)</strong>", "<code>async_vs_spec_crossover_iff</code>, <code>offset_crossover_iff</code>, <code>latency_shift</code>", "Generalized decoder-offset latency crossover (including rational mean passes and exact ties) and observational non-identifiability of distinct additive latency decompositions"],
            ["<strong>BPT-7b (v0.2)</strong>", "<code>bpt_global_le_local_cube_law</code>, <code>score_eq</code>, <code>compare_widths</code>, <code>optimal_width_iff</code>", "Exact integer representation of dimension-weighted causal attention cost, iff pairwise width comparison A(s+t+1) ≤ 4Bkl, and global discrete optimality over complete-patch widths"],
            ["<strong>BPT-8 (v0.2)</strong>", "<code>meanpool_swap_collision</code>, <code>concat_pair_injective</code>, <code>pool_perm</code>, <code>concat_inj</code>, <code>projected_iff</code>", "Arbitrary-length symmetric pooling permutation invariance (pool_perm), ordered Concat injectivity (concat_inj), and iff projected-encoder injectivity Inj_K(P∘C_E) ⇔ Inj(E) ∧ Sep_K(E,P)"],
        ]
    return [
        ["BPT-1", "<code>bijective_patch_flatten_unflatten</code>, <code>chunkExact_all_len</code>", "任意長 m·K バイト列に対する固定幅 K パッチ分割・平坦化の厳密可逆性（無損失復元）"],
        ["BPT-2", "<code>cross_boundary_causal_coverage</code>", "長さ 2K−1 境界横断バッファの出力添字・厳密因果性・直前パッチ全バイト被覆"],
        ["BPT-3", "<code>specVerifyStep_eq_seqDecode</code>, <code>specVerifyStep_rem_lt</code>, <code>self_spec_greedy_exact_equivalence</code>", "決定論的逐次オラクルに対する並列自己投機 Greedy 復号の厳密出力一致"],
        ["BPT-4", "<code>global_attention_quadratic_compression</code>", "大域ステップ K 分の 1 削減および正方系列長二次項の厳密 K² 圧縮 (S·K)² = S²·K²"],
        ["<strong>BPT-5 (v0.2)</strong>", "<code>async_static_graph_exact_equivalence</code>, <code>graph_refines_prefix_invariant</code>, <code>graph_refines_iff_rollout_exact</code>, <code>prefix_invariant_iff_exists_oracle</code>", "未確定バッファを含む固定長グラフの必要十分特徴付け：PrefixInvariant(G) ⇔ ∃f, GraphRefines(G,f) ⇔ ∃f, 全途中状態 RolloutExact(G,f)"],
        ["<strong>BPT-6a–6d (v0.2)</strong>", "<code>utf8_split_window_full_recovery</code>, <code>local_window_exact</code>, <code>local_window_size</code>, <code>local_buffer_visible_iff</code>, <code>utf8_prefix_visible_iff</code>, <code>utf8_all_visible_iff</code>, <code>utf8_final_iff_all</code>, <code>utf8_all_prefix_recovery</code>, <code>utf8_sharp_counterexample</code>, <code>utf8_uniform_iff</code>, <code>utf8_rfc3629_recovery</code>, <code>utf8_rfc3629_uniform_iff</code>", "厳密半開因果区間 [(p−1)K, t)・物理バッファ添字同値・個別剰余／全継続バイト可視性 (s mod K)+j &lt; 2K・構成的反例・一様必要十分 K ≥ m−1・RFC 3629 一様系 K ≥ 3"],
        ["<strong>BPT-7a (v0.2)</strong>", "<code>async_vs_spec_crossover_iff</code>, <code>offset_crossover_iff</code>, <code>latency_shift</code>", "復号器別固定費差・平均パス数の有理数表現・厳密同率を含む一般化遅延交差条件と、異なる加法遅延分解の観測非識別可能性"],
        ["<strong>BPT-7b (v0.2)</strong>", "<code>bpt_global_le_local_cube_law</code>, <code>score_eq</code>, <code>compare_widths</code>, <code>optimal_width_iff</code>", "次元重み付き因果注意スコアの整数等価性・2 幅比較 A(s+t+1) ≤ 4Bkl・完全パッチ制約下の大域離散最適性必要十分条件"],
        ["<strong>BPT-8 (v0.2)</strong>", "<code>meanpool_swap_collision</code>, <code>concat_pair_injective</code>, <code>pool_perm</code>, <code>concat_inj</code>, <code>projected_iff</code>", "任意長対称集約の置換不変性（pool_perm）・任意長順序連結単射性（concat_inj）・射影エンコーダ単射性の必要十分条件 Inj_K(P∘C_E) ⇔ Inj(E) ∧ Sep_K(E,P)"],
    ]


def _lookup_utf8(rows: list[dict], corpus: str, K: int) -> dict:
    return next(r for r in rows if r["corpus"] == corpus and r["K"] == K)


def _lookup_K(rows: list[dict], K: int) -> dict:
    return next(r for r in rows if r["K"] == K)


def _lookup_T(rows: list[dict], T: int) -> dict:
    return next(r for r in rows if r["T"] == T)


def _extract_common(d: dict) -> dict:
    ag = agg_3seed(d)
    ab = d["ablations_k16_seed42"]
    sc = d["context_scaling_bs8"]
    v2 = d["v02"]
    e1 = v2["exp1_utf8_recovery"]
    e2 = v2["exp2_concat_vs_meanpool"]
    e3 = v2["exp3_async_vs_spec_crossover"]
    e4 = v2["exp4_optimal_K_cube_root"]
    e5 = v2["exp5_static_graph_refinement"]

    ra1, sa1, rf1, m1 = e1["residue_audit"], e1["sharpness_audit"], e1["rfc3629_audit"], e1["mutation_tests"]
    u_rows = e1["rows"]
    u4_k2 = _lookup_utf8(u_rows, "mixed_4b_utf8", 2)
    u4_k3 = _lookup_utf8(u_rows, "mixed_4b_utf8", 3)
    u4_k16 = _lookup_utf8(u_rows, "mixed_4b_utf8", 16)
    uja_k16 = _lookup_utf8(u_rows, "ja_utf8_3b", 16)
    m4_s3 = next(r for r in e1["length_stratified_rows"] if r["corpus"] == "mixed_4b_utf8" and r["K"] == 2 and r["byte_length"] == 3)
    m4_s4 = next(r for r in e1["length_stratified_rows"] if r["corpus"] == "mixed_4b_utf8" and r["K"] == 2 and r["byte_length"] == 4)
    p4_al2 = next(r for r in e1["alignment_sweep"] if r["corpus"] == "pure_4b" and r["K"] == 2)

    c_rows = e2["rows"]
    c4, c8, c16 = _lookup_K(c_rows, 4), _lookup_K(c_rows, 8), _lookup_K(c_rows, 16)
    ex2, pr2, mt2 = e2["exhaustive_characterization"], e2["projection_audit"], e2["mutation_tests"]

    ea3, id3, cal3, cs3, mt3 = e3["exact_algebra"], e3["identifiability"], e3["calibration"], e3["crossover_sensitivity"], e3["mutation_tests"]
    cal3_p, cal3_l = cal3["primary_full_seed"], cal3["legacy_ablation_anchor"]
    loo16 = next(x for x in e3["leave_one_seed_out"] if x["K"] == 16)
    loo4 = next(x for x in e3["leave_one_seed_out"] if x["K"] == 4)
    f16_map = {f["heldout_seed"]: f for f in loo16["folds"]}
    f4_map = {f["heldout_seed"]: f for f in loo4["folds"]}

    k_rows = e4["rows"]
    t256, t1024, t4096, t32768 = _lookup_T(k_rows, 256), _lookup_T(k_rows, 1024), _lookup_T(k_rows, 4096), _lookup_T(k_rows, 32768)
    e4_arch, e4_ver, e4_mut = e4["architecture"], e4["verification"], e4["mutation_tests"]
    e4_pad = e4["sensitivity"]["causal_padded"]
    e4_blk = e4["sensitivity"]["causal_plus_block_linear"]

    c5, v5, m5, ge5 = e5["causal_exhaustive"], e5["converse_exhaustive"], e5["mutation_tests"], e5["gpu_evidence"]

    b_e, b_g = ag["byte_lm"]["eager_bps"], ag["byte_lm"]["graph_bps"]
    k4_g = ag["bpt_k4"]["graph_bps"]
    k16_s = ag["bpt_k16"]["graph_bps"]
    k16_a = ab["async_cudagraph_seq"]["graph_med_bps"]
    k16_a_eager_x = ab["async_cudagraph_seq"]["vs_eager_byte_x"]
    k16_a_graph_x = ab["async_cudagraph_seq"]["vs_graph_byte_x"]
    elap_ratio = ag["byte_lm"]["elapsed_sec"] / ag["bpt_k16"]["elapsed_sec"]
    vr_red = ag["byte_lm"]["vram"] / ag["bpt_k16"]["vram"]
    delta_pool = ab["no_bijective_meanpool"]["mean_bpb"] - ab["full_spec_graph"]["mean_bpb"]
    delta_cb = ab["no_cross_boundary"]["mean_bpb"] - ab["full_spec_graph"]["mean_bpb"]

    return locals()


def build_en(d: dict) -> str:
    f1, f2, f3, f4, f5 = (
        b64("fig01_bpt_bpb.png"), b64("fig02_bpt_speed.png"),
        b64("fig03_bpt_ablation.png"), b64("fig04_bpt_scaling.png"),
        b64("fig05_bpt_v02_crossover_and_scaling.png"),
    )
    c = _extract_common(d)
    ag, ab, sc = c["ag"], c["ab"], c["sc"]
    e1, ra1, sa1, rf1, m1 = c["e1"], c["ra1"], c["sa1"], c["rf1"], c["m1"]
    u4_k2, u4_k3, u4_k16, uja_k16, m4_s3, m4_s4, p4_al2 = c["u4_k2"], c["u4_k3"], c["u4_k16"], c["uja_k16"], c["m4_s3"], c["m4_s4"], c["p4_al2"]
    c4, c8, c16, ex2, pr2, mt2 = c["c4"], c["c8"], c["c16"], c["ex2"], c["pr2"], c["mt2"]
    ea3, id3, cal3, cs3, mt3, cal3_p, cal3_l = c["ea3"], c["id3"], c["cal3"], c["cs3"], c["mt3"], c["cal3_p"], c["cal3_l"]
    loo16, loo4, f16_map, f4_map = c["loo16"], c["loo4"], c["f16_map"], c["f4_map"]
    t256, t1024, t4096, t32768 = c["t256"], c["t1024"], c["t4096"], c["t32768"]
    e4_arch, e4_ver, e4_mut, e4_pad, e4_blk = c["e4_arch"], c["e4_ver"], c["e4_mut"], c["e4_pad"], c["e4_blk"]
    e5, c5, v5, m5, ge5 = c["e5"], c["c5"], c["v5"], c["m5"], c["ge5"]
    b_e, b_g, k4_g, k16_s, k16_a = c["b_e"], c["b_g"], c["k4_g"], c["k16_s"], c["k16_a"]
    k16_a_eager_x, k16_a_graph_x, elap_ratio, vr_red = c["k16_a_eager_x"], c["k16_a_graph_x"], c["elap_ratio"], c["vr_red"]
    delta_pool, delta_cb = c["delta_pool"], c["delta_cb"]
    proto = d["protocol"]

    t_main = [
        ["Byte-LM (Eager KV-Cache)", f"{ag['byte_lm']['params_M']:.3f}M", f"{ag['byte_lm']['en']:.3f}", f"{ag['byte_lm']['ja']:.3f}", f"{ag['byte_lm']['py']:.3f}", f"{ag['byte_lm']['mean']:.4f} ± {ag['byte_lm']['sd']:.4f}", "Ref", f"1.00× ({b_e:.0f} B/s)", f"{ag['byte_lm']['elapsed_sec']:.1f} s", f"{ag['byte_lm']['vram']:.1f} MiB", "Reference"],
        ["Byte-LM (CUDAGraph Static-KV)", f"{ag['byte_lm']['params_M']:.3f}M", f"{ag['byte_lm']['en']:.3f}", f"{ag['byte_lm']['ja']:.3f}", f"{ag['byte_lm']['py']:.3f}", f"{ag['byte_lm']['mean']:.4f} ± {ag['byte_lm']['sd']:.4f}", "Ref", f"{b_g/b_e:.2f}× / 1.00× ({b_g:.0f} B/s)", f"{ag['byte_lm']['elapsed_sec']:.1f} s", f"{ag['byte_lm']['vram']:.1f} MiB", "Static-KV baseline"],
        ["<strong>BPT K=4 (Graph Speculative)</strong>", f"<strong>{ag['bpt_k4']['params_M']:.3f}M</strong>", f"<strong>{ag['bpt_k4']['en']:.3f}</strong>", f"<strong>{ag['bpt_k4']['ja']:.3f}</strong>", f"<strong>{ag['bpt_k4']['py']:.3f}</strong>", f"<strong>{ag['bpt_k4']['mean']:.4f}</strong> ± {ag['bpt_k4']['sd']:.4f}", f"<strong>{ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</strong>", f"{k4_g/b_e:.2f}× / {k4_g/b_g:.2f}× ({k4_g:.0f} B/s)", f"{ag['bpt_k4']['elapsed_sec']:.1f} s", f"{ag['bpt_k4']['vram']:.1f} MiB", f"GPU prefix check (mism={ge5['spec_vs_seq_mismatches']})"],
        ["<strong>BPT K=16 (Graph Speculative)</strong>", f"<strong>{ag['bpt_k16']['params_M']:.3f}M</strong>", f"{ag['bpt_k16']['en']:.3f}", f"{ag['bpt_k16']['ja']:.3f}", f"{ag['bpt_k16']['py']:.3f}", f"<strong>{ag['bpt_k16']['mean']:.4f}</strong> ± {ag['bpt_k16']['sd']:.4f}", f"<strong>{ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</strong>", f"<strong>{k16_s/b_e:.2f}× / {k16_s/b_g:.2f}×</strong> ({k16_s:.0f} B/s)", f"<strong>{ag['bpt_k16']['elapsed_sec']:.1f} s</strong>", f"<strong>{ag['bpt_k16']['vram']:.1f} MiB</strong>", f"GPU prefix check (mism={ge5['spec_vs_seq_mismatches']})"],
        ["<strong>BPT K=16 (Async CUDAGraph)*</strong>", f"<strong>{ag['bpt_k16']['params_M']:.3f}M</strong>", f"{ab['async_cudagraph_seq']['bpb']['en']:.3f}", f"{ab['async_cudagraph_seq']['bpb']['ja']:.3f}", f"{ab['async_cudagraph_seq']['bpb']['py']:.3f}", f"<strong>{ab['async_cudagraph_seq']['mean_bpb']:.4f}</strong> (s42)", f"<strong>{ab['async_cudagraph_seq']['delta_bpb']:+.4f}</strong>", f"<strong>{k16_a_eager_x:.2f}× / {k16_a_graph_x:.2f}×</strong> ({k16_a:.0f} B/s)", "N/A", f"<strong>{ab['async_cudagraph_seq']['peak_vram_mb']:.1f} MiB</strong>", "Lean BPT-5b + CPU audit (GPU check unrecorded)"],
    ]
    t_ab = [
        ["<strong>Full BPT K=16 (Async CUDAGraph)</strong>", f"{ab['async_cudagraph_seq']['bpb']['en']:.4f}", f"{ab['async_cudagraph_seq']['bpb']['ja']:.4f}", f"{ab['async_cudagraph_seq']['bpb']['py']:.4f}", f"<strong>{ab['async_cudagraph_seq']['mean_bpb']:.4f}</strong>", f"<strong>{ab['async_cudagraph_seq']['delta_bpb']:+.4f}</strong>", f"<strong>{ab['async_cudagraph_seq']['graph_med_bps']:.1f} B/s ({ab['async_cudagraph_seq']['vs_graph_byte_x']:.2f}×)</strong>"],
        ["Full BPT K=16 (Speculative Graph)", f"{ab['full_spec_graph']['bpb']['en']:.4f}", f"{ab['full_spec_graph']['bpb']['ja']:.4f}", f"{ab['full_spec_graph']['bpb']['py']:.4f}", f"{ab['full_spec_graph']['mean_bpb']:.4f}", f"{ab['full_spec_graph']['delta_bpb']:+.4f}", f"{ab['full_spec_graph']['graph_med_bps']:.1f} B/s ({ab['full_spec_graph']['vs_graph_byte_x']:.2f}×)"],
        ["Projected Concat → MeanPool", f"{ab['no_bijective_meanpool']['bpb']['en']:.4f}", f"{ab['no_bijective_meanpool']['bpb']['ja']:.4f}", f"{ab['no_bijective_meanpool']['bpb']['py']:.4f}", f"{ab['no_bijective_meanpool']['mean_bpb']:.4f}", f"{ab['no_bijective_meanpool']['delta_bpb']:+.4f} ({delta_pool:+.4f} vs Full)", f"{ab['no_bijective_meanpool']['graph_med_bps']:.1f} B/s"],
        ["− Cross-Boundary (Dummy BOS)", f"{ab['no_cross_boundary']['bpb']['en']:.4f}", f"{ab['no_cross_boundary']['bpb']['ja']:.4f}", f"{ab['no_cross_boundary']['bpb']['py']:.4f}", f"{ab['no_cross_boundary']['mean_bpb']:.4f}", f"{ab['no_cross_boundary']['delta_bpb']:+.4f} ({delta_cb:+.4f} vs Full)", f"{ab['no_cross_boundary']['graph_med_bps']:.1f} B/s"],
    ]
    t_v02 = [
        ["UTF-8 Residue &amp; Sharpness (Exp 1A–1B: BPT-6)", f"{ra1['residue_cases']} residues / {ra1['byte_position_cases']} pos ({ra1['continuation_cases']} cont, 0/0 viol.)", f"Witnesses: {sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']} (K&lt;m−1); K≥{e1['sharp_min_K']}: 100% uniform", "Independently confirms formally proved iff (s mod K)+j &lt; 2K and sharp threshold K ≥ m−1"],
        ["RFC 3629 Scalar &amp; Corpus Audit (Exp 1C–1E)", f"{rf1['scalar_values_checked']:,} scalars (0 viol.), {rf1['invalid_rejected']}/{rf1['invalid_cases']} invalid rej.", f"K=2: mixed {u4_k2['recovered_in_window_pct']:.2f}% (3B {m4_s3['visible_pct']:.0f}%, 4B {m4_s4['visible_pct']:.0f}%); pure_4b align {p4_al2['uniform_aligned_visible_pct']:.0f}% | {m1['detected']}/{m1['total']} mut", "Separates corpus-dependent recovery from uniform threshold K ≥ 3 across all 1–4B codewords"],
        ["Projected Concat Injectivity (Exp 2A–2D: BPT-8)", f"2A: {ex2['executed_encoder_cases']} enc / {ex2['permutation_pairs_checked']} perm (0/0 viol.) | 2B: {len(pr2['rows'])} 320×256 cfgs (0 lb viol.)", f"2C: {mt2['detected']}/{mt2['total']} mutations (incl. rank-1) | 2D unique eRank: {c4['anagram_erank_gain_x']:.2f}× / {c8['anagram_erank_gain_x']:.2f}× / {c16['anagram_erank_gain_x']:.2f}×", f"K=16 unique-anagram spectral eRank {c16['anagram_erank_concat']:.1f} vs. {c16['anagram_erank_meanpool']:.1f} (synthetic; trained GPU weights uncertified)"],
        ["Latency Crossover &amp; Identifiability (Exp 3A–3E: BPT-7a)", f"3A: {ea3['executed_cases']:,} cases ({ea3['tie_cases']} ties, 0 viol.) | 3B: {id3['parameter_pairs_checked']} shift pairs | 3E: {mt3['detected']}/{mt3['total']} mut", f"Cond. M*={cal3_p['crossover_passes']:.2f} (trial sens: {cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}) | LOO K=16: {loo16['passed_folds']}/{loo16['expected_folds']}, K=4: {loo4['passed_folds']}/{loo4['expected_folds']}", f"Exact conditional criterion; τ_step/τ_sync non-identifiable; cross-seed predictive stability unestablished (s2026 LOO {f16_map[2026]['relative_error_pct']:.2f}%)"],
        ["Causal Attention &amp; Discrete Optimality (Exp 4A–4D: BPT-7b)", f"{e4_ver['executed_candidates']} divisors / {e4_ver['executed_pairs']} pairs (0/0 viol.) | {e4_mut['detected']}/{e4_mut['total']} mut", f"T=256→K*={t256['K_star_discrete']} ({t256['interaction_reduction_at_optimum_x']:.1f}×) | T=1K→K*={t1024['K_star_discrete']} ({t1024['interaction_reduction_at_optimum_x']:.1f}×) | T=4K→K*={t4096['K_star_discrete']} | T=32K→K*={t32768['K_star_discrete']} ({t32768['interaction_reduction_at_optimum_x']:.1f}×)", f"Fixed dim A={e4_arch['A']}, B={e4_arch['B']}: K_c ~ (AT/2B)^(1/3); ref K={e4_arch['reference_K']} is globally optimal at T=1K ({t1024['reference_efficiency_pct']:.0f}% opt)"],
        ["Static-Graph Refinement (Exp 5A–5C: BPT-5)", f"5A K={c5['K']}: {c5['executed_cases']:,} full / {c5['partial_rollout_cases']:,} partial (0 mism)", f"5B K={v5['K']}: {v5['graph_oracle_pairs']:,} pairs (0/0 iff viol.) | 5C: {m5['detected']}/{m5['total']} faults", "Verifies GraphRefines ⇔ RolloutExact and exposes future_read counterexample missed by spec-only checks"],
    ]

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>Bijective Patch Transformer v0.2</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">{EN_TITLE}</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.2 · Standalone Lean 4.36.0 ({d['lean_lines']} lines, {d['lean_families']} Theorem Families / {d['lean_count']} Public Theorems, 0 sorry, Zero Mathlib)</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Abstract</div>
    <p>Tokenizer-free byte-level language models eliminate static subword vocabularies, yet existing patch-level accelerations typically trade language-modeling quality for speed or require visual rendering pipelines. We introduce the <strong>Bijective Patch Transformer (BPT, v0.2)</strong>, a single unified tokenizer-free architecture combining (i) reversible fixed-width byte patching with order-preserving concatenation and a single learned linear projection (<code>Concat + Linear</code> over fixed width <code>K</code>, proven injective iff the byte embedding is injective and the projection separates reachable concatenated representations), (ii) a global KV-cached Transformer executing once per <code>K</code> bytes, (iii) a cross-boundary causal local Transformer spanning the fixed length-<code>(2K−1)</code> buffer to eliminate patch-boundary discontinuities, and (iv) fixed-shape local <code>CUDAGraph</code> decoding (self-speculative parallel verification and sync-free asynchronous replay) with provable greedy sequence equivalence under causal prefix invariance and agreement with the sequential prediction oracle. Across three seeds (<code>{', '.join(map(str, proto['seeds']))}</code>) under equal training byte budgets (<code>{proto['iso_bytes_target']/1e6:.2f}M</code> bytes) and strictly fewer parameters than a KV-cached <code>Byte-LM</code> baseline (<code>{ag['bpt_k16']['params_M']:.2f}M &lt; {ag['byte_lm']['params_M']:.2f}M</code>), <code>BPT (K=16)</code> achieves <strong>strictly lower held-out BPB on all 9/9 seed × domain cells</strong> (English, 3-byte UTF-8 Japanese, Python; 3-seed mean <strong><code>{ag['bpt_k16']['mean']:.4f}</code></strong> vs. <code>{ag['byte_lm']['mean']:.4f}</code>, <strong><code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>; <code>BPT K=4</code> reaches <strong><code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>), while delivering <strong><code>{k16_s/b_e:.2f}×</code></strong> (speculative, 3-seed mean; directly checked against sequential greedy decoding on GPU with <code>mismatch = {ge5['spec_vs_seq_mismatches']}</code>) to <strong><code>{k16_a_eager_x:.2f}×</code></strong> (sync-free async <code>CUDAGraph</code>, Seed 42, <code>{k16_a:.0f} B/s</code>; algorithmic equivalence established conditionally in Lean and audited exhaustively on CPU, while direct GPU async-vs-seq comparison was unrecorded in the archived run) generation throughput over eager KV-cached <code>Byte-LM</code>—and <strong><code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code></strong> over <code>CUDAGraph</code> static-KV <code>Byte-LM</code>—alongside a <strong><code>{elap_ratio:.2f}×</code></strong> lower recorded end-to-end benchmark elapsed time and <strong><code>{vr_red:.2f}×</code></strong> lower peak allocated VRAM. <strong>Formal &amp; CPU Verification (v0.2):</strong> standalone Lean 4.36.0 (<strong>{d['lean_families']} families, {d['lean_count']} public theorems, 0 sorry</strong>) plus five deterministic CPU audit suites establish: (a) necessary-and-sufficient static-graph refinement over uncommitted buffers (<code>BPT-5</code>; <code>{c5['executed_cases']:,}</code> full / <code>{c5['partial_rollout_cases']:,}</code> partial causal rollouts, <code>{v5['graph_oracle_pairs']:,}</code> converse pairs, <code>0</code> violations, <code>{m5['detected']}/{m5['total']}</code> faults); (b) exact causal local prefix visibility for every continuation byte of an <code>m</code>-byte codeword—uniformly across all alignments iff <code>K ≥ m − 1</code>, hence <strong><code>K ≥ {e1['sharp_min_K']}</code></strong> is necessary and sufficient across all RFC 3629 UTF-8 codeword lengths (<code>BPT-6</code>; <code>{ra1['byte_position_cases']}</code> positions / <code>{rf1['scalar_values_checked']:,}</code> scalars, <code>0</code> violations, <code>{m1['detected']}/{m1['total']}</code> mutations); (c) generalized decoder-offset latency crossover &amp; formal non-identifiability of latency decompositions (<code>BPT-7a</code>; <code>{ea3['executed_cases']:,}</code> comparisons, conditional <code>M* = {cal3_p['crossover_passes']:.2f}</code>, LOO <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code> at <code>K=16</code>) plus dimension-weighted causal attention discrete optimality (<code>BPT-7b</code>; <code>K<sub>c</sub>(T) ~ (AT/2B)<sup>1/3</sup></code>, <code>{e4_ver['executed_pairs']}</code> divisor pairs, <code>0</code> violations); and (d) arbitrary-length projected patch-encoder injectivity vs. symmetric pooling invariance (<code>BPT-8</code>; <code>{ex2['executed_encoder_cases']}</code> finite encoders, <code>0</code> violations, <strong><code>{c16['anagram_erank_gain_x']:.2f}×</code></strong> synthetic unique-anagram eRank at <code>K=16</code>; archived GPU weights uncertified).</p>
  </div>

  <h2>1. Introduction</h2>
  <p>Subword tokenizers (BPE [1], SentencePiece [2]) compress sequence length at the cost of static vocabularies, language-dependent compression gaps, and brittle edit boundaries. Pure byte-level models (ByT5 [3], CANINE [4]) remove vocabularies completely, but pay an <code>O(T²)</code> attention and <code>O(T)</code> autoregressive step cost per raw byte. Visual-grid patching approaches [5] achieve high fixed-patch throughput, yet depend on font rendering pipelines and cannot operate natively on raw UTF-8 byte streams without visual reconstruction.</p>
  <p>A recurring failure mode in native byte patching is accepting a Pareto compromise—either compressing patches through lossy projections that degrade bits-per-byte (BPB) relative to a byte-level Transformer, or emitting variable-length boundaries that forfeit deterministic GPU throughput. We ask whether a <strong>single unified tokenizer-free architecture</strong> can simultaneously achieve <strong>lower held-out BPB across all tested languages and seeds</strong> and <strong>multi-fold generation speedup</strong> against a fair, KV-cached byte-level baseline with equal or fewer parameters. Our contributions are fivefold:</p>
  <ul class="contrib">
    <li><strong>Bijective Patch Transformer with Cross-Boundary Causal Coupling (Section 2):</strong> We pair reversible fixed-width byte patching and a single-GEMM projected concatenation encoder (characterizing exact injectivity in <code>BPT-8</code>) with a length-<code>(2K−1)</code> cross-boundary local causal Transformer, eliminating inter-patch boundary discontinuities and <code>EOS</code> vocabulary overhead.</li>
    <li><strong>Fixed-Shape Local Decoding and Exact Refinement (Section 2, Table 1):</strong> Because the local window has strictly static shape <code>[1, 2K−1]</code> independent of global context length, it captures into a single <code>CUDAGraph</code>. Standalone Lean 4.36.0 proves exact greedy equivalence for parallel self-speculative decoding (<code>BPT-3</code>) and establishes the <strong>necessary and sufficient refinement characterization</strong> <code>PrefixInvariant(G) ⇔ ∃f, GraphRefines(G, f) ⇔ ∃f, RolloutExact(G, f)</code> for fixed-shape asynchronous replay over uncommitted buffers (<code>BPT-5</code>).</li>
    <li><strong>Unanimous 9/9 Seed × Domain BPB Improvement and K=16 Generation Speedup (Section 4.1, Table 2, Figures 1–2):</strong> Across three seeds and three scripts (EN, JA, Python) at equal training bytes (<code>{proto['iso_bytes_target']/1e6:.2f}M B</code>) and fewer parameters (<code>{ag['bpt_k16']['params_M']:.2f}M &lt; {ag['byte_lm']['params_M']:.2f}M</code>), <code>BPT (K=16)</code> beats KV-cached <code>Byte-LM</code> on all 9/9 cells (<code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code>) while delivering <code>{k16_s/b_e:.2f}×–{k16_a_eager_x:.2f}×</code> generation speedup vs. eager KV-cached <code>Byte-LM</code> (<code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code> vs. <code>CUDAGraph</code> static-KV <code>Byte-LM</code>), <code>{elap_ratio:.2f}×</code> lower recorded benchmark elapsed time, and <code>{vr_red:.2f}×</code> lower peak allocated VRAM (whereas <code>BPT K=4</code> maximizes BPB gain at <code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code> at <code>{k4_g/b_g:.2f}×</code> of Graph <code>Byte-LM</code> speed).</li>
    <li><strong>Controlled Ablations and Context Scaling (Section 4.2, Table 3, Figures 3–4):</strong> Seed-42 ablations quantify BPB degradation under removal of cross-boundary coupling (<code>{delta_cb:+.4f}</code>) and replacement of projected concatenation with <code>MeanPool</code> (<code>{delta_pool:+.4f}</code>), while context scaling (<code>T = 256..1024 B</code>) confirms widening prefill and VRAM advantages.</li>
    <li><strong>Complete Formal Systems &amp; Multilingual Theory (v0.2, Section 4.3, Table 4, Figure 5):</strong> Lean 4.36.0 (<code>BPT-1..BPT-8</code>, {d['lean_count']} public theorems) plus five deterministic CPU audits establish static-graph refinement completeness (<code>{c5['executed_cases']:,}</code> causal / <code>{v5['graph_oracle_pairs']:,}</code> converse cases), exact causal UTF-8 prefix visibility iff <code>K ≥ m − 1</code> and RFC 3629 iff <code>K ≥ {e1['sharp_min_K']}</code> (<code>{ra1['byte_position_cases']}</code> positions, <code>{rf1['scalar_values_checked']:,}</code> scalars), arbitrary-length projected-encoder injectivity (<code>{ex2['executed_encoder_cases']}</code> finite encoders, <code>320×256</code> synthetic audits), generalized latency crossover with formal non-identifiability and cross-seed sensitivity (<code>{ea3['executed_cases']:,}</code> comparisons, conditional <code>M* = {cal3_p['crossover_passes']:.2f}</code>, LOO <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code> at <code>K=16</code>), and dimension-weighted causal attention discrete optimality (<code>{e4_ver['executed_pairs']}</code> divisor pairs, <code>0</code> violations).</li>
  </ul>

  <h2>2. Architecture and Formal Guarantees</h2>
  <p><strong>1. Reversible Byte Patching and Injectivity of the Projected Concat Encoder.</strong> Throughout this paper, <em>bijectivity</em> refers to exact reversible fixed-width patch construction and, for an injective encoder, the bijection between discrete byte patches and their image in representation space. Given a raw UTF-8 byte stream partitioned into fixed-width patches <code>P<sub>t</sub> = (b<sub>t,0</sub>, …, b<sub>t,K−1</sub>) ∈ {{0,…,255}}<sup>K</sup></code> (Lean <code>BPT-1</code>: exact lossless round-trip <code>flattenPatches (chunkExact K m xs) = xs</code>), each byte embeds to <code>E(b<sub>t,j</sub>) ∈ ℝ<sup>d<sub>e</sub></sup></code>, concatenates in order as <code>C<sub>E</sub>(P<sub>t</sub>) = [E(b<sub>t,0</sub>) ‖ ⋯ ‖ E(b<sub>t,K−1</sub>)] ∈ ℝ<sup>K·d<sub>e</sub></sup></code>, and maps via a single learned projection <code>F<sub>K,t</sub>(P<sub>t</sub>) = P(C<sub>E</sub>(P<sub>t</sub>)) = W<sub>in</sub> C<sub>E</sub>(P<sub>t</sub>) + p<sup>glob</sup><sub>t</sub> ∈ ℝ<sup>d<sub>G</sub></sup></code> (architecture dimensions: <code>K·d<sub>e</sub> = 256 ≤ d<sub>G</sub> = 320</code> for both <code>K=4, d<sub>e</sub>=64</code> and <code>K=16, d<sub>e</sub>=16</code>). Lean <code>BPT-8</code> mechanizes three arbitrary-length laws: (i) any associative, commutative aggregation (exact sum/<code>MeanPool</code>) collapses every byte permutation <code>x ~<sub>perm</sub> y</code> (<code>pool_perm</code>); (ii) ordered concatenation <code>C<sub>E</sub></code> is injective for arbitrary width <code>K</code> whenever <code>E</code> is injective (<code>concat_inj</code>); and (iii) for all <code>K ≥ 1</code>, the composite encoder <code>F<sub>K</sub> = P ∘ C<sub>E</sub></code> is injective <strong>if and only if</strong> <code>E</code> is injective and <code>P</code> separates all distinct reachable codewords <code>Z<sub>K</sub>(E)</code> (<code>projected_iff</code>). For a fixed-position affine map <code>P(z) = Wz + b</code>, separation reduces to <code>ker(W) ∩ (Z<sub>K</sub>(E) − Z<sub>K</sub>(E)) = {{0}}</code> (so full column rank is sufficient, though not necessary on a finite domain); moreover, under full column rank with minimum byte-embedding spacing <code>δ<sub>E</sub> = min<sub>a≠b</sub> ‖E(a) − E(b)‖<sub>2</sub></code>, distinct patches satisfy <code>‖F(x) − F(y)‖<sub>2</sub> ≥ σ<sub>min</sub>(W) · δ<sub>E</sub> · √d<sub>H</sub>(x, y)</code> in Hamming distance <code>d<sub>H</sub></code>.</p>
  <p><strong>2. Global KV-Cached Backbone.</strong> An <code>L<sub>G</sub> = {e4_arch['L_G']}</code>-layer causal Transformer (<code>d<sub>G</sub> = {e4_arch['d_G']}, H<sub>G</sub> = 5, d<sub>ff</sub> = {e4_arch['d_ffG']}</code>) processes patch embeddings once every <code>K</code> bytes, reducing global steps by exact factor <code>K</code> and square sequence-length terms by <code>K²</code> (Lean <code>BPT-4</code>; for causal triangular pairs <code>q(n)=n(n+1)/2</code>, the exact compression ratio is <code>q(T)/q(S) = K(T+1)/(S+1)</code>). Each global state <code>h<sub>t</sub></code> projects to <code>K</code> position-specific conditioning vectors <code>[c<sub>t,0</sub>, …, c<sub>t,K−1</sub>] = Reshape(W<sub>split</sub>(h<sub>t</sub>)) ∈ ℝ<sup>K×d<sub>L</sub></sup></code>.</p>
  <p><strong>3. Cross-Boundary Local Causal Transformer and Sharp UTF-8 Prefix Visibility.</strong> To predict patch <code>P<sub>t+1</sub></code> without boundary discontinuities, an <code>L<sub>L</sub> = {e4_arch['L_L']}</code>-layer causal Transformer (<code>d<sub>L</sub> = {e4_arch['d_L']}</code> for <code>K=16</code>, <code>192</code> for <code>K=4</code>) operates over the fixed length-<code>(2K−1)</code> byte buffer <code>[b<sub>t,0</sub>, …, b<sub>t,K−1</sub>, b<sub>t+1,0</sub>, …, b<sub>t+1,K−2</sub>]</code>, adding <code>c<sub>t,j</sub></code> at position <code>K − 1 + j</code> whose output predicts <code>b<sub>t+1,j</sub></code>. Formally, for a target byte at absolute position <code>t = pK + r</code> (<code>p ≥ 1, 0 ≤ r &lt; K</code>), the local output at buffer index <code>K − 1 + r</code> has direct causal access to the half-open interval <code>W<sub>K</sub>(t) = [(p − 1)K, t)</code> of visible length <code>K + r ≤ 2K − 1</code>, strictly excluding the target byte <code>t</code> and all future bytes (Lean <code>BPT-2</code> and <code>BPT-6</code>: <code>local_window_exact</code>, <code>local_window_size</code>, <code>local_buffer_visible_iff</code>). For any <code>m</code>-byte codeword starting at <code>s</code> and continuation step <code>0 ≤ j &lt; m</code>, Lean <code>BPT-6</code> proves exact per-offset visibility <code>[s, s+j) ⊆ W<sub>K</sub>(s+j) ⇔ (s mod K) + j &lt; 2K</code> (<code>utf8_prefix_visible_iff</code>), all-continuation equivalence <code>Utf8AllVisible(K, m, s) ⇔ (s mod K) + (m − 1) &lt; 2K</code> (<code>utf8_all_visible_iff</code>, <code>utf8_final_iff_all</code>), a constructive worst-case failure witness at <code>s = 2K − 1, j = K + 1</code> whenever <code>K &lt; m − 1</code> (<code>utf8_sharp_counterexample</code>), uniform sharpness <code>(∀s, Utf8AllVisible(K, m, s)) ⇔ K ≥ m − 1</code> (<code>utf8_uniform_iff</code>), and the RFC 3629 [12] corollary that uniform visibility across all 1..4-byte UTF-8 codeword lengths holds <strong>iff <code>K ≥ 3</code></strong> (<code>utf8_rfc3629_uniform_iff</code>), with exact failing residue count <code>N<sub>fail</sub>(K, m) = min(K, max(0, m − 1 − K))</code>.</p>
  <p><strong>4. Fixed-Shape Local Decoding, Exact Refinement, and Latency Identifiability.</strong> Because the local buffer has strictly fixed shape <code>[1, 2K−1]</code> regardless of sequence length, the entire local Transformer captures into a single <code>torch.cuda.CUDAGraph</code>. At step <code>j</code>, the captured graph receives a fixed-length working buffer <code>x<sub>&lt;K−1</sub></code> containing <em>both</em> committed prefix bytes (<code>&lt; j</code>) and uncommitted suffix slots (<code>≥ j</code>). Exact greedy equivalence therefore requires pointwise refinement <code>G(x<sub>&lt;K−1</sub>)<sub>j</sub> = f(x<sub>&lt;j</sub>)</code>: invariance to every modification of uncommitted suffix bytes plus agreement with the sequential greedy oracle <code>f</code> on the committed prefix. Standalone Lean 4.36.0 proves: (a) <em>Self-Speculative Parallel Verification</em> (<code>BPT-3</code>: <code>self_spec_greedy_exact_equivalence</code>), and (b) <em>Sync-Free Asynchronous Static-Graph Replay</em> (<code>BPT-5</code>: <code>graph_refines_iff_rollout_exact</code> and <code>prefix_invariant_iff_exists_oracle</code>), showing that pointwise refinement is <strong>necessary and sufficient</strong> for exact rollout from every admissible intermediate buffer state under fixed conditioning and deterministic discrete greedy semantics. Let <code>F<sub>A</sub></code> and <code>F<sub>S</sub></code> denote decoder-specific amortized fixed costs, <code>a</code> the assumed common replay cost, and <code>b</code> the incremental speculative verification cost. For <code>N</code> patches requiring <code>P ≤ NK</code> speculative passes (mean <code>M = P/N</code>), Lean <code>BPT-7a</code> (<code>offset_crossover_iff</code>) proves asynchronous decoding is strictly faster (or tied) iff <code>NF<sub>A</sub> + (NK − P)a &lt; (=) NF<sub>S</sub> + Pb</code>, while <code>latency_shift</code> proves that distinct decompositions <code>(F<sub>A</sub>+Kd, F<sub>S</sub>, a, b)</code> and <code>(F<sub>A</sub>, F<sub>S</sub>, a+d, b−d)</code> yield identical observations for every pass count <code>M</code>—establishing that end-to-end timings alone cannot uniquely identify the synchronization component.</p>
  {html_table(["ID", "Lean 4.36.0 Theorem Identifier(s)", f"Mechanized Scope ({d['lean_lines']} lines, {d['lean_families']} families / {d['lean_count']} theorems, 0 sorry, Zero Mathlib)"], make_lean_rows("en"), f"<strong>Table 1.</strong> Standalone Lean 4.36.0 formal invariants for Bijective Patch Transformer (BPT v0.2, {d['lean_families']} families, {d['lean_count']} public theorems).")}

  <h2>3. Experimental Setup</h2>
  <p><strong>Disjoint Multilingual Corpora &amp; Parameter/Byte Protocol.</strong> Training corpora (EN, 3-byte UTF-8 JA, Python) are strictly file-disjoint from held-out evaluation corpora (24 KB per domain). All GPU models train for exactly <code>{proto['train_steps']:,}</code> FP16 steps (<code>BS = {proto['batch_size']}</code>, <code>{proto['pred_bytes_per_seq']}</code> predicted bytes/sequence → equal training byte budget <code>{proto['iso_bytes_target']:,}</code> bytes) on a single {d['gpu']} across three seeds (<code>{', '.join(map(str, proto['seeds']))}</code>). The baseline <code>Byte-LM</code> is an <code>{e4_arch['L_base']}</code>-layer untied Transformer (<code>d = {e4_arch['d_base']}, H = 5, d<sub>ff</sub> = {e4_arch['d_ff_base']}</code>, <code>{ag['byte_lm']['params_M']:.3f}M</code> parameters) evaluated with <em>both</em> eager KV-caching and a fair <code>CUDAGraph</code> static-buffer KV-cache. Both <code>BPT (K=4)</code> (<code>{ag['bpt_k4']['params_M']:.3f}M</code>) and <code>BPT (K=16)</code> (<code>{ag['bpt_k16']['params_M']:.3f}M</code>) are asserted to use <strong>fewer parameters</strong> than <code>Byte-LM</code>. Evaluation uses equal-sized <code>{proto['pred_bytes_per_seq']}</code>-byte prediction blocks with architecture-dependent prefix lengths (<code>[1, 257)</code> for <code>Byte-LM</code> vs. <code>[K, K+256)</code> for <code>BPT</code>); exact target-byte and context alignment across architectures was not established in the archived benchmark. Recorded <code>train_sec</code> in the archived JSON wraps the entire benchmark invocation (model initialization, training, BPB evaluation, graph capture, warmup, and timed generation) and is therefore reported as <em>recorded end-to-end benchmark elapsed time</em>; peak memory divides by <code>1024²</code> and is reported in <code>MiB</code>. In the archived GPU benchmark, speculative graph decoding was directly verified against sequential decoding over an 8-patch prefix across all three seeds (<code>mismatch = {ge5['spec_vs_seq_mismatches']}</code>); asynchronous static-graph replay was benchmarked in the Seed-42 ablation sweep without a separate GPU sequential-comparison log, so its equivalence is verified via Lean <code>BPT-5</code> and exhaustive CPU audit. Free generation emits exactly <code>{proto['gen_len_exact_bytes']}</code> bytes from an identical 64-byte prompt over <code>{proto['n_timed_trials']}</code> synchronized trials after warmup. In v0.2, five deterministic CPU verification suites (<code>bench_bpt_v02_theory.py</code>, <code>results_bpt_v02_theory.json</code>) audit UTF-8 causal visibility, projected-encoder injectivity, latency crossover/identifiability, discrete causal-attention optimality, and static-graph refinement completeness.</p>

  <h2>4. Results</h2>
  <h3>4.1 Unanimous 9/9 BPB Improvement and K=16 Generation Throughput</h3>
  <p>Table 2 and Figures 1–2 summarize 3-seed multilingual BPB, generation throughput, recorded end-to-end benchmark elapsed time, peak allocated VRAM, and decode verification scope:</p>
  <p><strong>(1) Lower held-out BPB across all 9/9 seed × domain cells.</strong> Under the archived benchmark protocol with fewer parameters and equal training bytes, <code>BPT (K=16)</code> improves held-out BPB over <code>Byte-LM</code> on every seed and every domain: 3-seed mean <strong><code>{ag['bpt_k16']['mean']:.4f} ± {ag['bpt_k16']['sd']:.4f}</code></strong> vs. <code>{ag['byte_lm']['mean']:.4f} ± {ag['byte_lm']['sd']:.4f}</code> (<strong><code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>; EN <code>{ag['bpt_k16']['en']-ag['byte_lm']['en']:+.3f}</code>, JA <code>{ag['bpt_k16']['ja']-ag['byte_lm']['ja']:+.3f}</code>, Python <code>{ag['bpt_k16']['py']-ag['byte_lm']['py']:+.3f}</code>). At finer granularity, <code>BPT (K=4)</code> achieves the lowest BPB at <strong><code>{ag['bpt_k4']['mean']:.4f}</code></strong> (<strong><code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>).</p>
  <p><strong>(2) Generation speed, benchmark elapsed time, and VRAM reduction.</strong> Against eager KV-cached <code>Byte-LM</code> (3-seed mean <code>{b_e:.1f} B/s</code>; Seed 42 <code>{d['seeds']['42']['byte_lm']['eager_med_bps']:.1f} B/s</code>), <code>BPT (K=16)</code> achieves <strong><code>{k16_s/b_e:.2f}×</code></strong> (3-seed mean speculative graph, <code>{k16_s:.0f} B/s</code>) and <strong><code>{k16_a_eager_x:.2f}×</code></strong> (<code>{k16_a:.0f} B/s</code> vs. Seed-42 eager; <code>{k16_a/b_e:.2f}×</code> vs. 3-seed mean eager) via sync-free asynchronous <code>CUDAGraph</code> replay (which executes a fixed number <code>K</code> of local graph replays per patch; its archived throughput was measured in the Seed-42 ablation sweep). Against fair <code>CUDAGraph</code> static-KV <code>Byte-LM</code> (<code>{b_g:.1f} B/s</code>), <code>BPT (K=16)</code> wins by <strong><code>{k16_s/b_g:.2f}×</code></strong> (speculative) to <strong><code>{k16_a_graph_x:.2f}×</code></strong> (async graph), whereas <code>BPT (K=4)</code> prioritizes quality at <code>{k4_g/b_g:.2f}×</code> of Graph <code>Byte-LM</code> speed (<code>{k4_g:.0f} B/s</code>). Across the 3-seed sweep, <code>BPT (K=16)</code> also exhibits <strong><code>{elap_ratio:.2f}×</code></strong> lower recorded end-to-end benchmark elapsed time (<code>{ag['byte_lm']['elapsed_sec']:.1f} s → {ag['bpt_k16']['elapsed_sec']:.1f} s</code>) and <strong><code>{vr_red:.2f}×</code></strong> lower peak allocated VRAM (<code>{ag['byte_lm']['vram']:.1f} → {ag['bpt_k16']['vram']:.1f} MiB</code>).</p>
  {html_table(["Model (9.83M Train Bytes, 3 Seeds)", "Params", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "Mean BPB ↓", "ΔBPB", "Gen Speed (vs Eager / Graph)", "Bench Elapsed", "Peak VRAM", "Decode Verification"], t_main, f"<strong>Table 2.</strong> 3-seed multilingual BPB, exact 512 B generation throughput, recorded end-to-end benchmark elapsed time, peak allocated VRAM (MiB), and decode verification scope on {d['gpu']}. *Async CUDAGraph measured in the Seed-42 ablation sweep (same seed and identical reported evaluation BPB; weight identity and separate elapsed time were not independently logged; speed ratios vs. Seed-42 eager {d['seeds']['42']['byte_lm']['eager_med_bps']:.1f} B/s and Seed-42 CUDAGraph {d['seeds']['42']['byte_lm']['graph_med_bps']:.1f} B/s; direct GPU async-vs-seq output diff was unrecorded).")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1: 3-seed multilingual BPB"/>
    <div class="caption"><strong>Figure 1.</strong> Held-out BPB (mean ± 1 SD across 3 seeds) on English, Japanese UTF-8, Python, and 3-domain mean: both <code>BPT (K=4)</code> and <code>BPT (K=16)</code> outperform <code>Byte-LM</code> on all 9/9 seed × domain cells under the archived benchmark protocol.</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2: 512B generation throughput and decode verification scope"/>
    <div class="caption"><strong>Figure 2.</strong> Exact 512-byte free-generation throughput and decode verification scope comparing eager and <code>CUDAGraph</code> static-KV <code>Byte-LM</code> against <code>BPT (K=4)</code> and <code>BPT (K=16)</code>. Speculative decoding was directly checked on GPU (<code>mismatch = {ge5['spec_vs_seq_mismatches']}</code> across all 3 seeds); async replay equivalence is verified conditionally by Lean <code>BPT-5</code> and exhaustive CPU audit.</div>
  </div>

  <h3>4.2 Architecture Ablations and Context-Length Scaling</h3>
  <p>Table 3 and Figure 3 report architecture ablations of <code>BPT (K=16)</code> on Seed 42. Removing cross-boundary local coupling (<code>− Cross-Boundary</code>, dummy <code>BOS</code>) degrades BPB by <strong><code>{delta_cb:+.4f}</code></strong> (<code>{ab['full_spec_graph']['mean_bpb']:.4f} → {ab['no_cross_boundary']['mean_bpb']:.4f}</code>, worst on Python <code>{ab['no_cross_boundary']['bpb']['py']-ab['full_spec_graph']['bpb']['py']:+.4f}</code>). Replacing the projected <code>Concat</code> encoder with <code>MeanPool</code> increases held-out BPB by <strong><code>{delta_pool:+.4f}</code></strong> (<code>{ab['full_spec_graph']['mean_bpb']:.4f} → {ab['no_bijective_meanpool']['mean_bpb']:.4f}</code>); this observation is consistent with the permutation information discarded by symmetric pooling, though the archived ablation simultaneously changes embedding width (<code>d<sub>e</sub>=16 → 320</code>) and removes the linear projection, so it does not independently isolate embedding dimensionality, projection parameterization, and injectivity. Figure 4 confirms that as context scales from <code>256 B</code> to <code>1024 B</code> (<code>BS = 8</code>), <code>BPT (K=16)</code> widens its prefill speedup from <code>{sc['256']['prefill_speedup_x']:.2f}×</code> to <strong><code>{sc['1024']['prefill_speedup_x']:.2f}×</code></strong> and VRAM advantage from <code>{sc['256']['vram_ratio_x']:.2f}×</code> to <strong><code>{sc['1024']['vram_ratio_x']:.2f}×</code></strong>.</p>
  {html_table(["BPT K=16 Variant (Seed 42, 9.83M B)", "EN BPB", "JA BPB", "Py BPB", "Mean BPB ↓", "ΔBPB vs Byte-LM", "512 B Speed (vs Graph Byte-LM)"], t_ab, f"<strong>Table 3.</strong> Architecture ablation on BPT K=16 (Seed 42 isolated ablation sweep, 9.83M training bytes; Speculative {ab['full_spec_graph']['graph_med_bps']:.1f} B/s differs from the 3-seed sweep {d['seeds']['42']['bpt_k16']['graph_med_bps']:.1f} B/s by {cal3['seed42_anchor_difference_pct']:.2f}%).")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3: Architecture ablation"/>
    <div class="caption"><strong>Figure 3.</strong> Architecture ablation of <code>BPT (K=16)</code> showing BPB increase when replacing projected concatenation with <code>MeanPool</code> (<code>{delta_pool:+.4f}</code>) or removing cross-boundary local coupling (<code>{delta_cb:+.4f}</code>).</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4: Context scaling"/>
    <div class="caption"><strong>Figure 4.</strong> Context-length scaling (<code>T = 256, 512, 1024 B</code>, <code>BS = 8</code>): prefill latency (left) and peak allocated VRAM in MiB (right) of <code>Byte-LM</code> vs. <code>BPT (K=16)</code>.</div>
  </div>

  <h3>4.3 Formal Theory &amp; Deterministic CPU Audits (v0.2)</h3>
  <p>Table 4 and Figure 5 summarize all five deterministic CPU audit suites backing Lean <code>BPT-5..BPT-8</code>:</p>
  <p><strong>(1) Sharp causal prefix visibility for UTF-8 (<code>BPT-6</code>).</strong> Exp 1A–1B independently enumerate every starting residue <code>a ∈ {{0,…,K−1}}</code> and every byte position <code>j &lt; m</code> across <code>K ∈ {{{', '.join(map(str, e1['widths']))}}}</code> and RFC 3629 lengths <code>m ∈ {{1,2,3,4}}</code> (<code>{ra1['residue_cases']}</code> residue cases, <code>{ra1['byte_position_cases']}</code> byte positions, <code>{ra1['continuation_cases']}</code> continuation positions). The explicit physical buffer oracle agrees with the residue criterion <code>(s mod K) + j &lt; 2K</code> and strict half-open causality with <strong><code>{ra1['prefix_iff_violations']}/{ra1['causality_violations']}</code></strong> violations, confirming all <code>{sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']}</code> sub-threshold failure witnesses (<code>(1,3), (1,4), (2,4)</code>; at <code>K=2, m=4</code>, 1 of 2 residues drops the leading byte at <code>j=3</code>, giving <code>50.0%</code> uniform visibility) and <code>100.0%</code> uniform visibility for all <code>K ≥ {e1['sharp_min_K']}</code>. Exp 1C verifies all <code>{rf1['scalar_values_checked']:,}</code> Unicode scalar values (1–4 bytes, <code>0</code> grammar/round-trip violations) and rejects <code>{rf1['invalid_rejected']}/{rf1['invalid_cases']}</code> invalid byte sequences. Exp 1D–1E separate corpus-dependent recovery from the uniform threshold: on <code>mixed_4b_utf8</code> at <code>K=2</code>, 3-byte characters are <code>{m4_s3['visible_pct']:.0f}%</code> visible (<code>{m4_s3['visible_chars']}/{m4_s3['total_chars']}</code>), 4-byte characters are <code>{m4_s4['visible_pct']:.0f}%</code> visible (<code>{m4_s4['visible_chars']}/{m4_s4['total_chars']}</code>), and the combined corpus recovers <code>{u4_k2['recovered_in_window_pct']:.2f}%</code> (<code>{u4_k2['failed_chars']}</code> failures), while full prefix-alignment sweeps on <code>pure_4b</code> at <code>K=2</code> yield exactly <code>{p4_al2['uniform_aligned_visible_pct']:.0f}%</code> (and <code>100.0%</code> for every <code>K ≥ 3</code> across all 8 corpora including 2-byte Latin/Greek/Cyrillic); all <code>{m1['detected']}/{m1['total']}</code> mutation counterexamples are detected.</p>
  <p><strong>(2) Projected patch-encoder injectivity &amp; permutation separation (<code>BPT-8</code>).</strong> <em>(2a) Finite characterization:</em> Exhaustive enumeration over <code>K ∈ {{1, 2, 3, 4}}</code> (<code>{ex2['executed_encoder_cases']}</code> integer encoders, <code>{ex2['permutation_pairs_checked']}</code> anagram pairs) confirms <code>0</code> violations of <code>concat_inj</code>, <code>projected_iff</code>, and <code>pool_perm</code> (with both injective [<code>{ex2['injective_encoder_cases']}</code>] and colliding [<code>{ex2['noninjective_encoder_cases']}</code>] cases). <em>(2b) Architecture-shaped synthetic projection &amp; mutation audit:</em> Using BPT dimensions parsed statically from the benchmark (<code>320×256</code> for <code>K=4, d<sub>e</sub>=64</code> and <code>K=16, d<sub>e</sub>=16</code>), all <code>{len(pr2['rows'])}</code> synthetic configurations reproduce expected injectivity with <code>0</code> violations of <code>‖F(x)−F(y)‖<sub>2</sub> ≥ σ<sub>min</sub>(W)δ<sub>E</sub>√d<sub>H</sub>(x,y)</code>; six general permutation families over full bytes <code>[0..255]</code> show <code>0.0%</code> vs. <code>100.0%</code> collisions, and <code>{mt2['detected']}/{mt2['total']}</code> mutation witnesses pass (including a rank-1 injective binary weighted sum proving full column rank is sufficient rather than necessary). <em>(2c) Unique-anagram representation diversity:</em> Spectral-energy effective rank <code>exp(−∑p<sub>i</sub> log p<sub>i</sub>)</code> with <code>p<sub>i</sub> = σ<sub>i</sub>²/∑σ<sub>j</sub>²</code> over <code>512</code> guaranteed-unique anagrams under <code>320×256</code> orthonormal projection yields <strong><code>{c4['anagram_erank_gain_x']:.2f}×</code></strong> (<code>K=4</code>), <strong><code>{c8['anagram_erank_gain_x']:.2f}×</code></strong> (<code>K=8</code>), and <strong><code>{c16['anagram_erank_gain_x']:.2f}×</code></strong> (<code>K=16</code>: <code>{c16['anagram_erank_concat']:.1f}</code> vs. <code>{c16['anagram_erank_meanpool']:.1f}</code>).</p>
  <p><strong>(3) Latency crossover, identifiability, and cross-seed sensitivity (<code>BPT-7a</code>).</strong> Under the affine speculative model <code>T<sub>S</sub>(M) = F<sub>S</sub> + sM</code> (<code>ms/patch</code>), the archived asynchronous median <code>A = {cal3_p['async_ms_per_patch']:.3f} ms</code> yields a conditional crossover <code>M* = (A − F<sub>S</sub>)/s</code> whenever <code>s &gt; 0</code>. Calibrating on the same-series 3-seed sweep (Seeds 42 and 2026, zero residual degrees of freedom) gives <strong><code>M* = {cal3_p['crossover_passes']:.2f}</code></strong> and a held-out Seed-123 throughput error of <strong><code>{cal3_p['heldout_relative_error_pct']:.2f}%</code></strong> (<code>{cal3_p['heldout_predicted_bps']:.1f}</code> vs. <code>{cal3_p['heldout_actual_bps']:.1f} B/s</code>); the legacy ablation-anchor fit gives <code>M* = {cal3_l['crossover_passes']:.2f}</code> and <code>{cal3_l['heldout_relative_error_pct']:.2f}%</code> (Seed-42 anchor difference <code>{cal3['seed42_anchor_difference_pct']:.2f}%</code>). Across all three leave-one-seed-out (LOO) folds at <code>K=16</code>, relative throughput errors are <code>{f16_map[42]['relative_error_pct']:.2f}%</code> (Seed 42), <code>{f16_map[123]['relative_error_pct']:.2f}%</code> (Seed 123), and <strong><code>{f16_map[2026]['relative_error_pct']:.2f}%</code></strong> (Seed 2026, where excluding the lone low-pass observation yields a non-physical negative slope <code>{f16_map[2026]['slope_ms_per_pass']*1000:.2f} µs/pass</code>; <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code> pass). At <code>K=4</code>, <code>{loo4['passed_folds']}/{loo4['expected_folds']}</code> LOO folds pass both physical admissibility and the 25% error threshold (<code>{f4_map[42]['relative_error_pct']:.2f}%</code>, <code>{f4_map[123]['relative_error_pct']:.2f}%</code>, <code>{f4_map[2026]['relative_error_pct']:.2f}%</code>; no <code>K=4</code> async median was recorded). Exhaustive pairing of all <code>{cs3['executed_pairs']}</code> archived speculative timing trials at Seeds 42 and 2026 with the async median fixed gives a finite-trial conditional crossover sensitivity range of <strong><code>{cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}</code></strong> passes (not a confidence interval). Exp 3A–3E verify <code>{ea3['executed_cases']:,}</code> exact crossover algebra cases (<code>{ea3['tie_cases']}</code> ties, <code>0</code> violations), <code>{id3['parameter_pairs_checked']}</code> observational-equivalence shift pairs (<code>0</code> violations), and <code>{mt3['detected']}/{mt3['total']}</code> mutations—establishing an exact conditional criterion while honestly falsifying cross-seed predictive stability on the archived 3-seed data.</p>
  <p><strong>(4) Dimension-weighted causal attention and exact discrete patch-width optimality (<code>BPT-7b</code>).</strong> For <code>T</code> predicted bytes, <code>S = T/K</code> complete patches (<code>K | T</code>), and local window <code>W = 2K − 1</code>, define <code>A = L<sub>G</sub>d<sub>G</sub> = {e4_arch['A']}</code>, <code>B = L<sub>L</sub>d<sub>L</sub> = {e4_arch['B']}</code> (reference <code>K={e4_arch['reference_K']}</code> profile), and <code>q(n) = n(n+1)/2</code>. The ideal causal attention-interaction cost is <code>C(T, K) = A·q(S) + B·S·q(2K−1) = (A/2)(T²/K² + T/K) + BT(2K−1)</code> (<code>4C</code> interaction FLOPs vs. <code>C<sub>byte</sub>(T) = {e4_arch['A_base']}·q(T)</code>). Its strictly convex continuous relaxation satisfies <code>4BK<sub>c</sub>³ = 2AT + AK<sub>c</sub></code>, yielding <strong><code>K<sub>c</sub>(T) ~ (AT / 2B)<sup>1/3</sup></code></strong>. For complete-patch widths <code>sk = tℓ = T</code> (<code>k &lt; ℓ</code>), Lean <code>BPT-7b</code> proves <strong><code>C(T, k) ≤ C(T, ℓ) ⇔ A(s+t+1) ≤ 4Bkℓ</code></strong>, certifying global discrete optimality over all positive divisors including ties. Exp 4A–4D verify all <code>{e4_ver['executed_candidates']}</code> divisors and <code>{e4_ver['executed_pairs']}</code> pairs across <code>T = 256..32768</code> with <strong><code>{e4_ver['comparison_iff_violations']}</code></strong> iff violations, <code>{e4_ver['global_argmin_violations']}</code> argmin violations, <code>{e4_ver['tie_cases_checked']}</code> tie checks, and <code>{e4_mut['detected']}/{e4_mut['total']}</code> mutations. Feasible discrete optima grow as <code>T=256 → K*={t256['K_star_discrete']}</code> (<code>{t256['interaction_reduction_at_optimum_x']:.1f}×</code>), <strong><code>T=1024 → K*={t1024['K_star_discrete']}</code></strong> (<strong><code>{t1024['interaction_reduction_at_optimum_x']:.1f}×</code></strong>; reference <code>K={e4_arch['reference_K']}</code> is globally optimal at <code>T=512, 1024, 2048</code>), <code>T=4096 → K*={t4096['K_star_discrete']}</code> (<code>{t4096['interaction_reduction_at_optimum_x']:.1f}×</code>), and <code>T=32768 → K*={t32768['K_star_discrete']}</code> (<strong><code>{t32768['interaction_reduction_at_optimum_x']:.1f}×</code></strong>). Sensitivity audits show padded patching agrees at <code>T=1024</code> (<code>K*<sub>pad</sub>={next(r['K_star_padded'] for r in e4_pad if r['T']==1024)}</code>), whereas adding block-linear QKV/FFN FLOPs shifts the total-FLOP minimizer to <code>K={e4_blk[0]['K_star_block_linear']}</code> across all tested <code>T</code>.</p>
  <p><strong>(5) Static-graph refinement completeness &amp; fault injection (<code>BPT-5</code>).</strong> Exp 5 tests all <code>{c5['oracle_count']:,}</code> binary causal oracles × <code>{c5['buffer_count']}</code> initial buffers at <code>K={c5['K']}</code> (<code>{c5['executed_cases']:,}</code> full rollouts and <code>{c5['partial_rollout_cases']:,}</code> intermediate <code>(j, r)</code> states) with <strong><code>0</code></strong> mismatches across sequential, speculative, and fixed-shape asynchronous replay. Converse testing over all <code>{v5['graph_count']:,}</code> static graphs × <code>{v5['oracle_count']}</code> oracles at <code>K={v5['K']}</code> (<code>{v5['graph_oracle_pairs']:,}</code> pairs, including <code>{v5['noncausal_graphs']:,}</code> non-causal graphs) confirms <code>0</code> violations of <code>GraphRefines ⇔ RolloutExact</code> and <code>PrefixInvariant ⇔ ∃f, GraphRefines</code>, and architecture-width fault injection detects all <strong><code>{m5['detected']}/{m5['total']}</code></strong> bugs including the <code>future_read</code> counterexample.</p>
  {html_table(["v0.2 Theory &amp; CPU Audit Suite", "Primary Verification Measurement", "Threshold / Sensitivity Result", "Mechanistic Implication"], t_v02, f"<strong>Table 4.</strong> Summary of v0.2 deterministic CPU verification suites (<code>results_bpt_v02_theory.json</code>) matching Lean 4.36.0 Theorems BPT-5..BPT-8 ({d['lean_count']} public theorems).")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5: Complete v0.2 formal theory and CPU verification suite"/>
    <div class="caption"><strong>Figure 5 (v0.2).</strong> 01: Patch latency (<code>ms/patch</code>) vs. mean passes <code>M</code> with 5-trial min–max whiskers, primary 3-seed fit (conditional <code>M* = {cal3_p['crossover_passes']:.2f}</code>, 25-pair sensitivity <code>{cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}</code>), and all-seed LOO errors (<code>K=16, 4</code>). 02: Dimension-weighted causal attention continuous optimum <code>K<sub>c</sub>(T) ~ (AT/2B)<sup>1/3</sup></code> (<code>A={e4_arch['A']}, B={e4_arch['B']}</code>), exact-divisor optima (<code>K*={t256['K_star_discrete']}..{t32768['K_star_discrete']}</code>), and padded optima (<code>{e4_ver['executed_pairs']}</code> pairs, <code>0</code> viol.). 03: Static-graph working buffer causality and Exp 5 audit (<code>BPT-5</code>). 04: Projected Concat vs. MeanPool separation and Exp 2 audit (<code>BPT-8</code>). 05: Uniform UTF-8 residue visibility heatmap, constructive <code>K=2, m=4</code> witness (<code>s=3, j=3, t=6</code>), and Exp 1A–1E RFC 3629 audit (<code>BPT-6</code>).</div>
  </div>

  <h2>5. Limitations</h2>
  <p>Our empirical GPU evaluation is conducted at <code>~7.5M</code> parameters and <code>{proto['iso_bytes_target']/1e6:.2f}M</code> training bytes on a single Tesla T4 GPU; scaling behavior at <code>100M–1B+</code> parameters and direct iso-FLOP comparisons against learned subword BPE models remain for future GPU work. Evaluation uses equal-sized <code>{proto['pred_bytes_per_seq']}</code>-byte prediction blocks with architecture-dependent prefix lengths, so exact target-byte and context alignment across architectures was not established in the archived benchmark, and archived <code>train_sec</code> timings measure end-to-end benchmark elapsed time rather than isolated training loops. Second, fixed-width <code>K=16</code> patching is shift-sensitive under single-byte prefix edits if deployed directly as an external retrieval index; moreover, <code>BPT-7b</code> minimizes ideal dimension-weighted causal attention-interaction cost under fixed dimensions, whereas end-to-end throughput also depends on linear projections, FFN layers, memory traffic, kernel implementation, graph replay counts, and synchronization. Third, <code>BPT-7a</code> calibration rests on end-to-end timings with a single archived asynchronous median (without per-trial async timings or separated component profiling), so the decomposition is non-identifiable without extra assumptions (<code>latency_shift</code>) and cross-seed LOO reveals sensitivity to Seed 2026. Fourth, <code>BPT-6</code> guarantees direct local prefix visibility for valid single Unicode scalar values—not learned attention utilization, GPU <code>forward_local</code> mask certification, multi-scalar grapheme clusters, or generated UTF-8 validity—nor does local-window invisibility imply global-pathway loss. Finally, Lean <code>BPT-1..BPT-8</code> mechanize exact discrete invariants rather than statistical generalization bounds or FP16 floating-point bit-identity; direct GPU async-vs-seq output comparison and trained-weight injectivity certificates were not logged in the archived <code>v0.1</code> benchmark.</p>

  <h2>6. Related Work</h2>
  <p>Subword models (BPE [1], SentencePiece [2]) rely on static vocabularies, whereas pure byte models (ByT5 [3], CANINE [4]) incur heavy sequence cost. Visual-patch language modeling [5] packs text into fixed visual grids via font rendering; MEGABYTE [6], SpaceByte [7], and BLT [8] introduce hierarchical byte patching with global and local Transformers. Speculative decoding [9, 10] accelerates autoregressive generation via draft-and-verify, Lean 4 [11] enables standalone machine-checked proofs, and RFC 3629 [12] specifies UTF-8 codeword bounds. BPT unifies reversible patching with projected concatenation (<code>BPT-8</code>), length-<code>(2K−1)</code> cross-boundary causal coupling with sharp UTF-8 prefix visibility (<code>BPT-2, BPT-6</code>), Lean-verified self-speculation and fixed-shape static-graph refinement (<code>BPT-3, BPT-5</code>), and conditional latency-crossover / discrete causal-attention optimality analysis (<code>BPT-7a, BPT-7b</code>) in one compact architecture.</p>

  <h2>7. Conclusion</h2>
  <p>The Bijective Patch Transformer (v0.2) demonstrates—under the archived 3-seed multilingual protocol and via {d['lean_families']} machine-checked Lean 4.36.0 theorem families ({d['lean_count']} public theorems, <code>0 sorry</code>)—that a single structurally grounded tokenizer-free byte architecture can simultaneously deliver lower held-out BPB on all 9/9 seed × domain cells (<code>BPT K=16: ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code>; <code>BPT K=4: ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code>) and <code>{k16_s/b_e:.2f}×–{k16_a_eager_x:.2f}×</code> eager / <code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code> graph-fair generation speedup at <code>K=16</code> with fewer parameters (<code>{ag['bpt_k16']['params_M']:.2f}M &lt; {ag['byte_lm']['params_M']:.2f}M</code>) and <code>{vr_red:.2f}×</code> lower peak allocated VRAM.</p>

  <h2>References</h2>
  {REFS}
</body></html>"""


def build_ja(d: dict) -> str:
    f1, f2, f3, f4, f5 = (
        b64("fig01_bpt_bpb.png"), b64("fig02_bpt_speed.png"),
        b64("fig03_bpt_ablation.png"), b64("fig04_bpt_scaling.png"),
        b64("fig05_bpt_v02_crossover_and_scaling.png"),
    )
    c = _extract_common(d)
    ag, ab, sc = c["ag"], c["ab"], c["sc"]
    e1, ra1, sa1, rf1, m1 = c["e1"], c["ra1"], c["sa1"], c["rf1"], c["m1"]
    u4_k2, u4_k3, u4_k16, uja_k16, m4_s3, m4_s4, p4_al2 = c["u4_k2"], c["u4_k3"], c["u4_k16"], c["uja_k16"], c["m4_s3"], c["m4_s4"], c["p4_al2"]
    c4, c8, c16, ex2, pr2, mt2 = c["c4"], c["c8"], c["c16"], c["ex2"], c["pr2"], c["mt2"]
    ea3, id3, cal3, cs3, mt3, cal3_p, cal3_l = c["ea3"], c["id3"], c["cal3"], c["cs3"], c["mt3"], c["cal3_p"], c["cal3_l"]
    loo16, loo4, f16_map, f4_map = c["loo16"], c["loo4"], c["f16_map"], c["f4_map"]
    t256, t1024, t4096, t32768 = c["t256"], c["t1024"], c["t4096"], c["t32768"]
    e4_arch, e4_ver, e4_mut, e4_pad, e4_blk = c["e4_arch"], c["e4_ver"], c["e4_mut"], c["e4_pad"], c["e4_blk"]
    e5, c5, v5, m5, ge5 = c["e5"], c["c5"], c["v5"], c["m5"], c["ge5"]
    b_e, b_g, k4_g, k16_s, k16_a = c["b_e"], c["b_g"], c["k4_g"], c["k16_s"], c["k16_a"]
    k16_a_eager_x, k16_a_graph_x, elap_ratio, vr_red = c["k16_a_eager_x"], c["k16_a_graph_x"], c["elap_ratio"], c["vr_red"]
    delta_pool, delta_cb = c["delta_pool"], c["delta_cb"]
    proto = d["protocol"]

    t_main = [
        ["Byte-LM (Eager KV-Cache)", f"{ag['byte_lm']['params_M']:.3f}M", f"{ag['byte_lm']['en']:.3f}", f"{ag['byte_lm']['ja']:.3f}", f"{ag['byte_lm']['py']:.3f}", f"{ag['byte_lm']['mean']:.4f} ± {ag['byte_lm']['sd']:.4f}", "Ref", f"1.00× ({b_e:.0f} B/s)", f"{ag['byte_lm']['elapsed_sec']:.1f} s", f"{ag['byte_lm']['vram']:.1f} MiB", "基準"],
        ["Byte-LM (CUDAGraph Static-KV)", f"{ag['byte_lm']['params_M']:.3f}M", f"{ag['byte_lm']['en']:.3f}", f"{ag['byte_lm']['ja']:.3f}", f"{ag['byte_lm']['py']:.3f}", f"{ag['byte_lm']['mean']:.4f} ± {ag['byte_lm']['sd']:.4f}", "Ref", f"{b_g/b_e:.2f}× / 1.00× ({b_g:.0f} B/s)", f"{ag['byte_lm']['elapsed_sec']:.1f} s", f"{ag['byte_lm']['vram']:.1f} MiB", "Static-KV 基準"],
        ["<strong>BPT K=4 (Graph 自己投機)</strong>", f"<strong>{ag['bpt_k4']['params_M']:.3f}M</strong>", f"<strong>{ag['bpt_k4']['en']:.3f}</strong>", f"<strong>{ag['bpt_k4']['ja']:.3f}</strong>", f"<strong>{ag['bpt_k4']['py']:.3f}</strong>", f"<strong>{ag['bpt_k4']['mean']:.4f}</strong> ± {ag['bpt_k4']['sd']:.4f}", f"<strong>{ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</strong>", f"{k4_g/b_e:.2f}× / {k4_g/b_g:.2f}× ({k4_g:.0f} B/s)", f"{ag['bpt_k4']['elapsed_sec']:.1f} s", f"{ag['bpt_k4']['vram']:.1f} MiB", f"GPU 接頭検証 (mism={ge5['spec_vs_seq_mismatches']})"],
        ["<strong>BPT K=16 (Graph 自己投機)</strong>", f"<strong>{ag['bpt_k16']['params_M']:.3f}M</strong>", f"{ag['bpt_k16']['en']:.3f}", f"{ag['bpt_k16']['ja']:.3f}", f"{ag['bpt_k16']['py']:.3f}", f"<strong>{ag['bpt_k16']['mean']:.4f}</strong> ± {ag['bpt_k16']['sd']:.4f}", f"<strong>{ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</strong>", f"<strong>{k16_s/b_e:.2f}× / {k16_s/b_g:.2f}×</strong> ({k16_s:.0f} B/s)", f"<strong>{ag['bpt_k16']['elapsed_sec']:.1f} s</strong>", f"<strong>{ag['bpt_k16']['vram']:.1f} MiB</strong>", f"GPU 接頭検証 (mism={ge5['spec_vs_seq_mismatches']})"],
        ["<strong>BPT K=16 (非同期 CUDAGraph)*</strong>", f"<strong>{ag['bpt_k16']['params_M']:.3f}M</strong>", f"{ab['async_cudagraph_seq']['bpb']['en']:.3f}", f"{ab['async_cudagraph_seq']['bpb']['ja']:.3f}", f"{ab['async_cudagraph_seq']['bpb']['py']:.3f}", f"<strong>{ab['async_cudagraph_seq']['mean_bpb']:.4f}</strong> (s42)", f"<strong>{ab['async_cudagraph_seq']['delta_bpb']:+.4f}</strong>", f"<strong>{k16_a_eager_x:.2f}× / {k16_a_graph_x:.2f}×</strong> ({k16_a:.0f} B/s)", "N/A", f"<strong>{ab['async_cudagraph_seq']['peak_vram_mb']:.1f} MiB</strong>", "Lean BPT-5b＋CPU 監査（GPU 比較未記録）"],
    ]
    t_ab = [
        ["<strong>Full BPT K=16 (非同期 CUDAGraph)</strong>", f"{ab['async_cudagraph_seq']['bpb']['en']:.4f}", f"{ab['async_cudagraph_seq']['bpb']['ja']:.4f}", f"{ab['async_cudagraph_seq']['bpb']['py']:.4f}", f"<strong>{ab['async_cudagraph_seq']['mean_bpb']:.4f}</strong>", f"<strong>{ab['async_cudagraph_seq']['delta_bpb']:+.4f}</strong>", f"<strong>{ab['async_cudagraph_seq']['graph_med_bps']:.1f} B/s ({ab['async_cudagraph_seq']['vs_graph_byte_x']:.2f}×)</strong>"],
        ["Full BPT K=16 (自己投機 Graph)", f"{ab['full_spec_graph']['bpb']['en']:.4f}", f"{ab['full_spec_graph']['bpb']['ja']:.4f}", f"{ab['full_spec_graph']['bpb']['py']:.4f}", f"{ab['full_spec_graph']['mean_bpb']:.4f}", f"{ab['full_spec_graph']['delta_bpb']:+.4f}", f"{ab['full_spec_graph']['graph_med_bps']:.1f} B/s ({ab['full_spec_graph']['vs_graph_byte_x']:.2f}×)"],
        ["Projected Concat → MeanPool", f"{ab['no_bijective_meanpool']['bpb']['en']:.4f}", f"{ab['no_bijective_meanpool']['bpb']['ja']:.4f}", f"{ab['no_bijective_meanpool']['bpb']['py']:.4f}", f"{ab['no_bijective_meanpool']['mean_bpb']:.4f}", f"{ab['no_bijective_meanpool']['delta_bpb']:+.4f} ({delta_pool:+.4f} vs Full)", f"{ab['no_bijective_meanpool']['graph_med_bps']:.1f} B/s"],
        ["− 境界横断結合 (ダミー BOS 置換)", f"{ab['no_cross_boundary']['bpb']['en']:.4f}", f"{ab['no_cross_boundary']['bpb']['ja']:.4f}", f"{ab['no_cross_boundary']['bpb']['py']:.4f}", f"{ab['no_cross_boundary']['mean_bpb']:.4f}", f"{ab['no_cross_boundary']['delta_bpb']:+.4f} ({delta_cb:+.4f} vs Full)", f"{ab['no_cross_boundary']['graph_med_bps']:.1f} B/s"],
    ]
    t_v02 = [
        ["UTF-8 剰余・鋭さ監査（Exp 1A–1B：BPT-6）", f"{ra1['residue_cases']} 剰余・{ra1['byte_position_cases']} 位置（継続 {ra1['continuation_cases']}、違反 0/0）", f"反例証人 {sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']}（K&lt;m−1）；K≥{e1['sharp_min_K']} で全一様 100%", "Lean 証明済の (s mod K)+j &lt; 2K および鋭い閾値 K ≥ m−1 を独立バッファオラクルで再確認"],
        ["RFC 3629 全符号・層別コーパス（Exp 1C–1E）", f"全 {rf1['scalar_values_checked']:,} スカラ（違反 0）、不正列 {rf1['invalid_rejected']}/{rf1['invalid_cases']} 棄却", f"K=2：混在 {u4_k2['recovered_in_window_pct']:.2f}%（3B {m4_s3['visible_pct']:.0f}%・4B {m4_s4['visible_pct']:.0f}%）・pure_4b 掃引 {p4_al2['uniform_aligned_visible_pct']:.0f}% | 故障 {m1['detected']}/{m1['total']}", "コーパス依存回収率と一様閾値 K ≥ 3（1〜4B 全符号長）を明確に分離"],
        ["射影 Concat 単射性（Exp 2A–2D：BPT-8）", f"2A: {ex2['executed_encoder_cases']} 符号器・{ex2['permutation_pairs_checked']} 置換対（違反 0/0）| 2B: {len(pr2['rows'])} 種 320×256（下界違反 0）", f"2C: {mt2['detected']}/{mt2['total']} 故障（rank-1 含む）| 2D 固有 eRank: {c4['anagram_erank_gain_x']:.2f}× / {c8['anagram_erank_gain_x']:.2f}× / {c16['anagram_erank_gain_x']:.2f}×", f"K=16 固有アナグラム eRank {c16['anagram_erank_concat']:.1f} 対 {c16['anagram_erank_meanpool']:.1f}（合成射影；学習済 GPU 重みは未認証）"],
        ["遅延交差・非識別性・交差シード感度（Exp 3A–3E：BPT-7a）", f"3A: {ea3['executed_cases']:,} 件（同率 {ea3['tie_cases']}・違反 0）| 3B: {id3['parameter_pairs_checked']} 対 | 3E: {mt3['detected']}/{mt3['total']} 故障", f"条件付 M*={cal3_p['crossover_passes']:.2f}（試行感度 {cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}）| LOO K=16: {loo16['passed_folds']}/{loo16['expected_folds']}, K=4: {loo4['passed_folds']}/{loo4['expected_folds']}", f"厳密条件付基準・τ_step/τ_sync 非識別・交差シード予測安定性は未確立（s2026 LOO {f16_map[2026]['relative_error_pct']:.2f}%）"],
        ["因果注意・離散最適パッチ幅（Exp 4A–4D：BPT-7b）", f"{e4_ver['executed_candidates']} 約数・{e4_ver['executed_pairs']} 対（違反 0/0）| 故障 {e4_mut['detected']}/{e4_mut['total']}", f"T=256→K*={t256['K_star_discrete']}（{t256['interaction_reduction_at_optimum_x']:.1f}×）| T=1K→K*={t1024['K_star_discrete']}（{t1024['interaction_reduction_at_optimum_x']:.1f}×）| T=4K→K*={t4096['K_star_discrete']} | T=32K→K*={t32768['K_star_discrete']}（{t32768['interaction_reduction_at_optimum_x']:.1f}×）", f"固定次元 A={e4_arch['A']}, B={e4_arch['B']}：K_c ~ (AT/2B)^(1/3)；基準 K={e4_arch['reference_K']} は T=1K で大域最適（{t1024['reference_efficiency_pct']:.0f}%）"],
        ["固定形状グラフ洗練完全性（Exp 5A–5C：BPT-5）", f"5A K={c5['K']}: 全 {c5['executed_cases']:,} / 部分 {c5['partial_rollout_cases']:,}（不一致 0）", f"5B K={v5['K']}: {v5['graph_oracle_pairs']:,} 対（同値違反 0/0）| 5C: {m5['detected']}/{m5['total']} 故障検出", "GraphRefines ⇔ RolloutExact を全列挙検証し、自己投機検証をすり抜ける future_read 反例を捕捉"],
    ]

    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"/><title>Bijective Patch Transformer v0.2</title><style>{CSS}</style></head><body>
  <div class="header-block">
    <h1 class="paper-title">{JA_TITLE}</h1>
    <div class="author">Altena-Works Research</div>
    <div class="meta">Preprint v0.2 · 独立 Lean 4.36.0（{d['lean_lines']} 行, {d['lean_families']} 定理群・{d['lean_count']} 公開定理, 0 sorry, Mathlib 非依存）</div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">概要</div>
    <p>トークナイザ不要のバイト列言語モデルは静的語彙を排せる一方、従来のパッチ高速化は予測精度（BPB）の劣化を許容するか画像描画パイプラインを要した。本稿では、(i) 可逆な固定幅バイト分割に順序保存連結と単一学習可能線形射影を組み合わせたパッチエンコーダ（バイト埋め込みの単射性かつ到達可能連結符号の分離を単射性の必要十分条件として証明）、(ii) <code>K</code> バイトごとに 1 回実行する KV キャッシュ付大域 Transformer、(iii) パッチ境界断絶を排する固定長 <code>2K−1</code> バッファ上の境界横断局所因果 Transformer、および (iv) 因果的接頭不変性と逐次予測オラクル整合のもとで厳密 Greedy 出力同値性が証明可能な固定形状 <code>CUDAGraph</code> 局所復号（自己投機並列検証・同期ゼロ非同期リプレイ）を統合した単一アーキテクチャ <strong>Bijective Patch Transformer（BPT, v0.2）</strong> を提案する。3 シード（<code>{', '.join(map(str, proto['seeds']))}</code>）・同一学習バイト予算（<code>{proto['iso_bytes_target']/1e6:.2f}M</code> B）・KV キャッシュ付 <code>Byte-LM</code> より少ないパラメータ（<code>{ag['bpt_k16']['params_M']:.2f}M &lt; {ag['byte_lm']['params_M']:.2f}M</code>）の対決で、<code>BPT (K=16)</code> は英語・日本語 UTF-8・Python の <strong>全 9/9 シード×言語セルで Byte-LM を厳密に上回る BPB</strong>（3 シード平均 <strong><code>{ag['bpt_k16']['mean']:.4f}</code></strong> 対 <code>{ag['byte_lm']['mean']:.4f}</code>、<strong><code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>；<code>BPT K=4</code> は <strong><code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>）を達成しつつ、Eager KV-Cache 比 <strong><code>{k16_s/b_e:.2f}×</code></strong>（自己投機 3 シード平均；GPU 上で逐次復号と直接比較し <code>mismatch = {ge5['spec_vs_seq_mismatches']}</code>）〜 <strong><code>{k16_a_eager_x:.2f}×</code></strong>（同期ゼロ非同期 <code>CUDAGraph</code>、Seed 42 <code>{k16_a:.0f} B/s</code>；アルゴリズム同値性は Lean の必要十分条件と CPU 全列挙監査で検証済、保存済 GPU ログでの直接比較は未記録）、<code>CUDAGraph</code> 化 <code>Byte-LM</code> 比 <strong><code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code></strong> の高速生成と記録ベンチマーク総時間 <strong><code>{elap_ratio:.2f}×</code></strong> 短縮・ピーク VRAM <strong><code>{vr_red:.2f}×</code></strong> 削減を実現した。<strong>v0.2 形式・CPU 監査：</strong>独立 Lean 4.36.0（<strong>{d['lean_families']} 定理群・全 {d['lean_count']} 公開定理・0 sorry</strong>）と 5 つの決定論的 CPU 監査スイートにより、(a) 未確定バッファを含む固定長グラフ洗練の必要十分条件（<code>BPT-5</code>；<code>{c5['executed_cases']:,}</code> 全件／<code>{c5['partial_rollout_cases']:,}</code> 部分ロールアウト・逆方向 <code>{v5['graph_oracle_pairs']:,}</code> 対で違反 <code>0</code>、故障 <code>{m5['detected']}/{m5['total']}</code>）、(b) 任意 <code>m</code> バイト符号の全継続バイトにおける厳密因果接頭可視性（全アラインメント一様可視 ⇔ <code>K ≥ m−1</code>、RFC 3629 全 1〜4 バイト UTF-8 で <strong><code>K ≥ {e1['sharp_min_K']}</code></strong> が必要十分；<code>BPT-6</code>、<code>{ra1['byte_position_cases']}</code> 位置・全 <code>{rf1['scalar_values_checked']:,}</code> スカラ・違反 <code>0</code>・故障 <code>{m1['detected']}/{m1['total']}</code>）、(c) 復号器別固定費差を含む一般化遅延交差条件・観測非識別性・交差シード感度（<code>BPT-7a</code>；<code>{ea3['executed_cases']:,}</code> 件比較・条件付 <code>M* = {cal3_p['crossover_passes']:.2f}</code>・<code>K=16</code> LOO <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code>）および次元重み付き因果注意の離散最適性（<code>BPT-7b</code>；<code>K<sub>c</sub>(T) ~ (AT/2B)<sup>1/3</sup></code>・<code>{e4_ver['executed_pairs']}</code> 対・違反 <code>0</code>）、(d) 任意長射影 <code>Concat</code> 単射性対 <code>MeanPool</code> 置換不変性（<code>BPT-8</code>；<code>{ex2['executed_encoder_cases']}</code> 符号器・違反 <code>0</code>・合成固有アナグラム eRank <strong><code>{c16['anagram_erank_gain_x']:.2f}×</code></strong> [<code>K=16</code>]、保存済 GPU 重みは未認証）を確立した。</p>
  </div>

  <h2>1. 序論</h2>
  <p>サブワードトークナイザ（BPE [1]・SentencePiece [2]）は静的語彙と言語間圧縮格差に縛られ、純バイト列モデル（ByT5 [3]・CANINE [4]）は <code>O(T²)</code> 注意計算と 1 バイト毎の逐次生成コストが重い。画像グリッド型パッチ化 [5] は高い固定パッチ処理速度を持つがフォント描画に依存する。一方、生バイト列上のパッチ化では速度と予測精度（BPB）の妥協に陥りがちであった。</p>
  <p>本稿では、<strong>単一の統一アーキテクチャ</strong>で全評価言語・全シードにおける <strong>BPB 改善</strong> と <strong><code>K=16</code> での大幅な生成高速化</strong> を同時達成する BPT を提案する。主な貢献は以下の 5 点である。</p>
  <ul class="contrib">
    <li><strong>可逆パッチ化＋境界横断因果結合（第 2 節）：</strong>固定幅バイト分割と単一 GEMM 射影連結エンコーダ（<code>BPT-8</code> で単射性を特徴付け）を長さ <code>2K−1</code> の境界横断局所因果 Transformer と統合し、境界断絶と <code>EOS</code> 語彙税を排除した。</li>
    <li><strong>固定形状局所復号と厳密洗練特徴付け（第 2 節・Table 1）：</strong>局所窓が文脈長非依存の固定形状 <code>[1, 2K−1]</code> であることを活かし、並列自己投機（<code>BPT-3</code>）の厳密同値性に加え、未確定領域を含む固定長バッファに対する非同期リプレイの<strong>必要十分洗練条件</strong> <code>PrefixInvariant(G) ⇔ ∃f, GraphRefines(G, f) ⇔ ∃f, RolloutExact(G, f)</code> を Lean 証明した（<code>BPT-5</code>）。</li>
    <li><strong>全 9/9 セル BPB 改善と K=16 生成高速化（第 4.1 節・Table 2・Figures 1–2）：</strong>3 シード・3 言語（EN/JA/Py）・等学習バイト・少パラメータ条件で <code>BPT (K=16)</code> が全 9/9 セルで <code>Byte-LM</code> を上回り（<code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code>）、生成速度 <code>{k16_s/b_e:.2f}×–{k16_a_eager_x:.2f}×</code>（対 Graph <code>Byte-LM</code> <code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code>）・記録総時間 <code>{elap_ratio:.2f}×</code> 短縮・ピーク VRAM <code>{vr_red:.2f}×</code> 削減を達成した（一方 <code>BPT K=4</code> は最高 BPB <code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code> を対 Graph 比 <code>{k4_g/b_g:.2f}×</code> で実現）。</li>
    <li><strong>構成アブレーションと文脈スケーリング（第 4.2 節・Table 3・Figures 3–4）：</strong>境界横断結合除去（<code>{delta_cb:+.4f}</code>）と射影連結→<code>MeanPool</code> 置換（<code>{delta_pool:+.4f}</code>）の BPB 変化を定量化し、<code>T = 256..1024 B</code> でのプリフィル・VRAM 優位を示した。</li>
    <li><strong>形式システム理論・多言語監査の完備（v0.2・第 4.3 節・Table 4・Figure 5）：</strong>Lean 4.36.0（<code>BPT-1..BPT-8</code>、全 {d['lean_count']} 公開定理）と 5 つの CPU 監査スイートにより、固定形状グラフ洗練（<code>{c5['executed_cases']:,}</code> 全件・<code>{v5['graph_oracle_pairs']:,}</code> 逆方向対）、UTF-8 厳密因果接頭可視性 <code>K ≥ m−1</code>・RFC 3629 系 <code>K ≥ {e1['sharp_min_K']}</code>（<code>{ra1['byte_position_cases']}</code> 位置・全 <code>{rf1['scalar_values_checked']:,}</code> スカラ）、任意長射影単射性（<code>{ex2['executed_encoder_cases']}</code> 符号器）、遅延交差・非識別性・交差シード感度（<code>{ea3['executed_cases']:,}</code> 件比較・条件付 <code>M* = {cal3_p['crossover_passes']:.2f}</code>・<code>K=16</code> LOO <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code>）、および次元重み付き因果注意の離散最適性（<code>{e4_ver['executed_pairs']}</code> 対・違反 <code>0</code>）を確立した。</li>
  </ul>

  <h2>2. アーキテクチャと形式保証</h2>
  <p><strong>1. 可逆バイト分割と射影 Concat エンコーダの単射性特徴付け：</strong>本稿における「全単射性（bijectivity）」とは、可逆な固定幅パッチ分割および単射エンコーダにおける離散パッチ集合と表現空間内の像との一対一対応を指す。生 UTF-8 バイト列を固定幅 <code>K</code> パッチ <code>P<sub>t</sub></code> に分割し（Lean <code>BPT-1</code>：厳密無損失復元）、順序連結 <code>C<sub>E</sub>(P<sub>t</sub>) ∈ ℝ<sup>K·d<sub>e</sub></sup></code> を単一行列積 <code>F<sub>K,t</sub>(P<sub>t</sub>) = W<sub>in</sub>C<sub>E</sub>(P<sub>t</sub>) + p<sup>glob</sup><sub>t</sub> ∈ ℝ<sup>d<sub>G</sub></sup></code>（実寸法 <code>K·d<sub>e</sub> = 256 ≤ d<sub>G</sub> = 320</code>）へ写す。Lean <code>BPT-8</code> は任意長に対して、(i) 可換・結合的集約（厳密算術上の和／<code>MeanPool</code>）の全置換不変性（<code>pool_perm</code>）、(ii) 単射埋め込み下の任意長順序連結単射性（<code>concat_inj</code>）、および (iii) 任意 <code>K ≥ 1</code> に対する複合エンコーダ単射性の必要十分条件 <code>Inj<sub>K</sub>(P ∘ C<sub>E</sub>) ⇔ Inj(E) ∧ Sep<sub>K</sub>(E, P)</code>（<code>projected_iff</code>）を機械証明した。線形射影 <code>P(z)=Wz+b</code> では <code>ker(W) ∩ (Z<sub>K</sub>(E) − Z<sub>K</sub>(E)) = {{0}}</code> と同値であり（全列ランクは十分条件だが有限集合上では必要条件ではない）、全列ランク時には最小バイト間隔 <code>δ<sub>E</sub></code> を用いて <code>‖F(x) − F(y)‖<sub>2</sub> ≥ σ<sub>min</sub>(W)δ<sub>E</sub>√d<sub>H</sub>(x,y)</code> が成立する。</p>
  <p><strong>2. KV キャッシュ付大域 Transformer：</strong><code>L<sub>G</sub> = {e4_arch['L_G']}</code> 層（<code>d<sub>G</sub> = {e4_arch['d_G']}, H<sub>G</sub> = 5, d<sub>ff</sub> = {e4_arch['d_ffG']}</code>）を <code>K</code> バイトごとに 1 回実行し、大域ステップを <code>1/K</code>・正方系列長二次項を厳密に <code>1/K²</code> へ圧縮する（Lean <code>BPT-4</code>；因果三角ペア <code>q(n)=n(n+1)/2</code> では厳密比 <code>q(T)/q(S)=K(T+1)/(S+1)</code>）。出力 <code>h<sub>t</sub></code> を <code>K</code> 本の局所条件ベクトル <code>c<sub>t,0..K−1</sub> ∈ ℝ<sup>d<sub>L</sub></sup></code> へ展開する。</p>
  <p><strong>3. 境界横断局所因果 Transformer と UTF-8 厳密接頭可視性：</strong><code>L<sub>L</sub> = {e4_arch['L_L']}</code> 層（<code>d<sub>L</sub> = {e4_arch['d_L']}</code> [<code>K=16</code>] / <code>192</code> [<code>K=4</code>]）を固定長 <code>2K−1</code> バッファ <code>[b<sub>t,0</sub>, …, b<sub>t,K−1</sub>, b<sub>t+1,0</sub>, …, b<sub>t+1,K−2</sub>]</code> 上で実行し、位置 <code>K−1+r</code> で <code>b<sub>t+1,r</sub></code> を予測する。絶対位置 <code>t = pK + r</code>（<code>p ≥ 1, 0 ≤ r &lt; K</code>）の予測時、直前パッチが存在する条件下で直接参照可能な絶対位置集合は半開区間 <code>W<sub>K</sub>(t) = [(p−1)K, t)</code>（可視入力長 <code>K + r ≤ 2K − 1</code>）であり、予測対象 <code>t</code> と未来バイトは厳密に除外される（Lean <code>BPT-2, BPT-6</code>：<code>local_window_exact</code>・<code>local_window_size</code>・<code>local_buffer_visible_iff</code>）。任意 <code>m</code> バイト符号（開始 <code>s</code>・継続位置 <code>j &lt; m</code>）に対し、Lean <code>BPT-6</code> は個別剰余同値 <code>[s, s+j) ⊆ W<sub>K</sub>(s+j) ⇔ (s mod K) + j &lt; 2K</code>（<code>utf8_prefix_visible_iff</code>）、全継続バイト同値（<code>utf8_all_visible_iff</code>・<code>utf8_final_iff_all</code>）、<code>K &lt; m−1</code> での構成的反例 <code>s = 2K−1, j = K+1</code>（<code>utf8_sharp_counterexample</code>）、一様必要十分 <code>K ≥ m−1</code>（<code>utf8_uniform_iff</code>）、および RFC 3629 [12] 全 1〜4 バイト符号に対する一様必要十分 <strong><code>K ≥ 3</code></strong>（<code>utf8_rfc3629_uniform_iff</code>；失敗剰余数 <code>N<sub>fail</sub>(K,m) = min(K, max(0, m−1−K))</code>）を証明した。</p>
  <p><strong>4. 固定形状局所復号・厳密洗練条件・遅延非識別性：</strong>局所バッファが常に <code>[1, 2K−1]</code> 固定形状であるため単一 <code>CUDAGraph</code> へ取り込める。復号位置 <code>j</code> において捕捉グラフは確定済み接頭（<code>&lt; j</code>）と未確定接尾（<code>≥ j</code>）の双方を含む固定長バッファ <code>x<sub>&lt;K−1</sub></code> を受け取るため、厳密 Greedy 同値には各点洗練条件 <code>G(x<sub>&lt;K−1</sub>)<sub>j</sub> = f(x<sub>&lt;j</sub>)</code> が必要である。独立 Lean 4.36.0 により、並列自己投機検証（<code>BPT-3</code>）と非同期ロールアウトの<strong>必要十分洗練条件</strong>（<code>BPT-5</code>：<code>graph_refines_iff_rollout_exact</code>・<code>prefix_invariant_iff_exists_oracle</code>）を証明した。さらに復号器別固定費 <code>F<sub>A</sub>, F<sub>S</sub></code>・基本リプレイ費 <code>a</code>・追加検証費 <code>b</code> の下で <code>N</code> パッチ・総パス <code>P ≤ NK</code> に対し、Lean <code>BPT-7a</code>（<code>offset_crossover_iff</code>）は非同期優位（および同率）の厳密条件 <code>NF<sub>A</sub> + (NK−P)a &lt; (=) NF<sub>S</sub> + Pb</code> を証明し、<code>latency_shift</code> は異なる分解 <code>(F<sub>A</sub>+Kd, F<sub>S</sub>, a, b)</code> と <code>(F<sub>A</sub>, F<sub>S</sub>, a+d, b−d)</code> が全パス数 <code>M</code> で観測同値となること（端から端までの計測のみでは同期成分を一意識別できないこと）を示した。</p>
  {html_table(["ID", "Lean 4.36.0 定理識別子", f"機械検証範囲（{d['lean_lines']} 行, {d['lean_families']} 定理群・{d['lean_count']} 公開定理, 0 sorry, Mathlib 非依存）"], make_lean_rows("ja"), f"<strong>Table 1.</strong> 独立 Lean 4.36.0 形式不変量（BPT v0.2、{d['lean_families']} 定理群・全 {d['lean_count']} 公開定理）。")}

  <h2>3. 実験設定（Methods）</h2>
  <p>学習コーパス（EN / 日本語 3 バイト UTF-8 / Python）と評価コーパス（各 24 KB）をファイル単位で完全分離し、単一 {d['gpu']} 上で 3 シード（<code>{', '.join(map(str, proto['seeds']))}</code>）・同一学習バイト予算（<code>{proto['train_steps']:,}</code> step × <code>{proto['batch_size']}×{proto['pred_bytes_per_seq']} B</code> = <code>{proto['iso_bytes_target']:,} B</code>）で学習した。基準 <code>Byte-LM</code>（<code>{e4_arch['L_base']}</code> 層 <code>d = {e4_arch['d_base']}</code>、<code>{ag['byte_lm']['params_M']:.3f}M</code>）には Eager KV キャッシュと固定バッファ <code>CUDAGraph</code> KV キャッシュの双方を実装し、<code>BPT (K=4, {ag['bpt_k4']['params_M']:.3f}M)</code>・<code>BPT (K=16, {ag['bpt_k16']['params_M']:.3f}M)</code> は <code>params ≤ Byte-LM</code> をアサーションした。評価は等長 <code>{proto['pred_bytes_per_seq']}</code> B 予測ブロックを用いるが、アーキテクチャ固有の接頭長差（<code>Byte-LM</code> は <code>[1,257)</code>、<code>BPT</code> は <code>[K,K+256)</code>）により、モデル間の厳密な対象バイト位置一致は保存済プロトコルでは固定されていない。また保存済 <code>train_sec</code> は初期化・学習・評価・グラフ捕捉・計時生成を含むベンチマーク総経過時間であり、<code>peak_vram_mb</code> は <code>1024²</code> 除算による <code>MiB</code> 単位の計測最大割当メモリである。保存済 GPU ログでは自己投機復号に対し全 3 シードで 8 パッチ接頭の逐次一致検査（<code>mismatch = {ge5['spec_vs_seq_mismatches']}</code>）を実施した一方、非同期リプレイは Seed 42 アブレーションで独立計時され直接 GPU 比較ログは未記録であるため、Lean <code>BPT-5</code> と CPU 全列挙監査により条件付き検証した。自由生成は同一 64 B プロンプトから厳密 <code>{proto['gen_len_exact_bytes']}</code> B を <code>{proto['n_timed_trials']}</code> 回同期計時した。v0.2 では 5 つの決定論的 CPU 監査スイート（<code>bench_bpt_v02_theory.py</code>, <code>results_bpt_v02_theory.json</code>）を実行した。</p>

  <h2>4. 実験結果</h2>
  <h3>4.1 全 9/9 セル BPB 改善と K=16 生成スループット</h3>
  <p>Table 2・Figures 1–2 に 3 シード結果と復号検証範囲を示す。<strong>① 全 9/9 セルで BPB 改善</strong>：保存済プロトコル下・少パラメータ・等学習バイト条件で、<code>BPT (K=16)</code> は全シード・全言語で <code>Byte-LM</code> を下回る BPB（3 シード平均 <strong><code>{ag['bpt_k16']['mean']:.4f} ± {ag['bpt_k16']['sd']:.4f}</code></strong> 対 <code>{ag['byte_lm']['mean']:.4f}</code>、<strong><code>ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong>；EN <code>{ag['bpt_k16']['en']-ag['byte_lm']['en']:+.3f}</code>・JA <code>{ag['bpt_k16']['ja']-ag['byte_lm']['ja']:+.3f}</code>・Py <code>{ag['bpt_k16']['py']-ag['byte_lm']['py']:+.3f}</code>）、<code>BPT (K=4)</code> は最良 BPB <strong><code>ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code></strong> を記録した。<strong>② 生成速度・記録総時間・ピーク VRAM</strong>：<code>BPT (K=16)</code> は Eager KV-Cache <code>Byte-LM</code> 比 <strong><code>{k16_s/b_e:.2f}×</code></strong>（自己投機 3 シード平均）〜 <strong><code>{k16_a_eager_x:.2f}×</code></strong>（同期ゼロ非同期 <code>CUDAGraph</code>、Seed 42 アブレーション計測 <code>{k16_a:.0f} B/s</code>；パッチ当たり固定 <code>K</code> 回リプレイを実行、3 シード平均 Eager 比 <code>{k16_a/b_e:.2f}×</code>）、<code>CUDAGraph</code> 化 <code>Byte-LM</code> 比でも <strong><code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code></strong> を達成した（一方 <code>BPT K=4</code> は品質優先で対 Graph 比 <code>{k4_g/b_g:.2f}×</code>）。さらに 3 シード系列の記録ベンチマーク総時間は <strong><code>{elap_ratio:.2f}×</code></strong> 短縮、ピーク割当 VRAM は <strong><code>{vr_red:.2f}×</code></strong> 削減された。</p>
  {html_table(["モデル (9.83M 学習バイト, 3 シード)", "パラメータ", "EN BPB ↓", "JA BPB ↓", "Py BPB ↓", "平均 BPB ↓", "ΔBPB", "生成速度 (対 Eager / Graph)", "計測総時間", "VRAM", "復号検証範囲"], t_main, f"<strong>Table 2.</strong> 3 シード多言語 BPB・厳密 512 B 生成速度・記録ベンチマーク総時間・ピーク割当 VRAM（MiB）・復号検証範囲（{d['gpu']}）。*非同期 CUDAGraph は Seed 42 アブレーション計測（同一シード・同一報告評価 BPB だが重み一致および独立総時間は未記録；速度比は Seed 42 Eager {d['seeds']['42']['byte_lm']['eager_med_bps']:.1f} B/s・Seed 42 CUDAGraph {d['seeds']['42']['byte_lm']['graph_med_bps']:.1f} B/s 基準；非同期対逐次の直接 GPU 比較は未記録）。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f1}" alt="Figure 1"/>
    <div class="caption"><strong>Figure 1.</strong> 3 シード平均 BPB（±1 SD）：<code>BPT (K=4)</code>・<code>BPT (K=16)</code> ともに全 9/9 シード×言語セルで <code>Byte-LM</code> を上回る。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f2}" alt="Figure 2"/>
    <div class="caption"><strong>Figure 2.</strong> 厳密 512 B 自由生成スループットと復号検証範囲。自己投機復号は全 3 シードで GPU 逐次比較済（<code>mismatch = {ge5['spec_vs_seq_mismatches']}</code>）；非同期リプレイは Lean <code>BPT-5</code> と CPU 全列挙監査により条件付き同値性を検証。</div>
  </div>

  <h3>4.2 構成アブレーションと文脈長スケーリング</h3>
  <p>Table 3・Figure 3 より、境界横断結合を外す（ダミー <code>BOS</code>）と BPB が <strong><code>{delta_cb:+.4f}</code></strong> 悪化（Python で <code>{ab['no_cross_boundary']['bpb']['py']-ab['full_spec_graph']['bpb']['py']:+.4f}</code>）、射影 <code>Concat</code> を <code>MeanPool</code> へ置換すると <strong><code>{delta_pool:+.4f}</code></strong> 悪化した。後者は対称集約による置換情報喪失と整合するが、保存済アブレーションでは埋め込み次元（<code>d<sub>e</sub>=16 → 320</code>）と射影構成も同時に変わるため、単射性単独の寄与のみを分離するものではない。Figure 4 では <code>T = 256 → 1024 B</code> でプリフィル速度比が <code>{sc['256']['prefill_speedup_x']:.2f}× → {sc['1024']['prefill_speedup_x']:.2f}×</code>、VRAM 比が <code>{sc['256']['vram_ratio_x']:.2f}× → {sc['1024']['vram_ratio_x']:.2f}×</code> へ拡大することを確認した。</p>
  {html_table(["BPT K=16 構成 (Seed 42, 9.83M B)", "EN BPB", "JA BPB", "Py BPB", "平均 BPB ↓", "ΔBPB 対 Byte-LM", "512 B 速度 (対 Graph Byte-LM)"], t_ab, f"<strong>Table 3.</strong> BPT K=16 の構成アブレーション（Seed 42 独立アブレーション計測・9.83M 学習バイト；自己投機 {ab['full_spec_graph']['graph_med_bps']:.1f} B/s は 3 シード系列 {d['seeds']['42']['bpt_k16']['graph_med_bps']:.1f} B/s と {cal3['seed42_anchor_difference_pct']:.2f}% 差）。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f3}" alt="Figure 3"/>
    <div class="caption"><strong>Figure 3.</strong> BPT K=16 の構成アブレーション：射影連結→MeanPool 置換（<code>{delta_pool:+.4f}</code>）および境界横断結合除去（<code>{delta_cb:+.4f}</code>）による BPB 悪化。</div>
  </div>
  <div class="figure-block">
    <img src="data:image/png;base64,{f4}" alt="Figure 4"/>
    <div class="caption"><strong>Figure 4.</strong> 文脈長スケーリング（<code>T = 256, 512, 1024 B</code>, <code>BS = 8</code>）：プリフィル遅延（左）とピーク割当 VRAM（MiB、右）。</div>
  </div>

  <h3>4.3 形式理論と決定論的 CPU 監査（v0.2）</h3>
  <p>Table 4・Figure 5 に Lean <code>BPT-5..BPT-8</code> に対応する 5 つの決定論的 CPU 監査スイートを要約する。</p>
  <p><strong>(1) UTF-8 厳密因果接頭可視性（<code>BPT-6</code>）：</strong>Exp 1A–1B は <code>K ∈ {{{', '.join(map(str, e1['widths']))}}}</code>・RFC 3629 全長 <code>m ∈ {{1,2,3,4}}</code> の全開始剰余と全バイト位置（<code>{ra1['residue_cases']}</code> 剰余・<code>{ra1['byte_position_cases']}</code> 位置・継続 <code>{ra1['continuation_cases']}</code> 位置）を独立物理バッファオラクルで全列挙し、剰余条件 <code>(s mod K)+j &lt; 2K</code> および半開因果区間との違反 <strong><code>{ra1['prefix_iff_violations']}/{ra1['causality_violations']}</code></strong>、閾値未満全 <code>{sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']}</code> 反例証人（<code>(1,3),(1,4),(2,4)</code>；<code>K=2, m=4</code> では 2 剰余中 1 剰余が <code>j=3</code> で先頭バイト脱落し一様可視率 <code>50.0%</code>）、および <code>K ≥ {e1['sharp_min_K']}</code> での全一様 <code>100.0%</code> を再確認した。Exp 1C は全 <code>{rf1['scalar_values_checked']:,}</code> Unicode スカラ値（違反 <code>0</code>）と不正列 <code>{rf1['invalid_rejected']}/{rf1['invalid_cases']}</code> 棄却を検証し、Exp 1D–1E は <code>K=2</code> の <code>mixed_4b_utf8</code>（3B <code>{m4_s3['visible_pct']:.0f}%</code>・4B <code>{m4_s4['visible_pct']:.0f}%</code>・混在 <code>{u4_k2['recovered_in_window_pct']:.2f}%</code>）や <code>pure_4b</code> 全アラインメント掃引（<code>{p4_al2['uniform_aligned_visible_pct']:.0f}%</code>）を含む 8 コーパス（2 バイト Latin/Greek/Cyrillic 追加）と <code>{m1['detected']}/{m1['total']}</code> 故障注入を完遂した。</p>
  <p><strong>(2) 射影パッチエンコーダ単射性と置換分離（<code>BPT-8</code>）：</strong><em>(2a) 有限全列挙：</em><code>K ∈ {{1, 2, 3, 4}}</code> の全 <code>{ex2['executed_encoder_cases']}</code> 整数符号器・<code>{ex2['permutation_pairs_checked']}</code> アナグラム置換対で <code>concat_inj</code>・<code>projected_iff</code>・<code>pool_perm</code> すべて違反 <code>0</code>。<em>(2b) 実寸法 <code>320×256</code> 合成射影・故障監査：</em>全 <code>{len(pr2['rows'])}</code> 構成でハミング距離下界違反 <code>0</code>、全 6 種一般置換（0..255 全バイト）で衝突 <code>0.0%</code> 対 <code>100.0%</code>、<code>{mt2['detected']}/{mt2['total']}</code> 故障証人（rank-1 単射反例含む）を再現。<em>(2c) 固有アナグラム多様性：</em>重複ゼロ <code>512</code> 固有アナグラム上のスペクトルエネルギー有効ランク（<code>p<sub>i</sub> = σ<sub>i</sub>²/∑σ<sub>j</sub>²</code>）は <code>320×256</code> 直交射影下で <strong><code>{c4['anagram_erank_gain_x']:.2f}×</code></strong>（<code>K=4</code>）・<strong><code>{c8['anagram_erank_gain_x']:.2f}×</code></strong>（<code>K=8</code>）・<strong><code>{c16['anagram_erank_gain_x']:.2f}×</code></strong>（<code>K=16</code>：<code>{c16['anagram_erank_concat']:.1f}</code> 対 <code>{c16['anagram_erank_meanpool']:.1f}</code>）。</p>
  <p><strong>(3) 遅延交差・非識別性・交差シード感度監査（<code>BPT-7a</code>）：</strong>アフィン遅延モデル <code>T<sub>S</sub>(M) = F<sub>S</sub> + sM</code>（<code>ms/patch</code>）と保存済非同期中央値 <code>A = {cal3_p['async_ms_per_patch']:.3f} ms</code> のもとで、同一 3 シード系列（Seed 42・2026、残差自由度 0）での校正は条件付 <strong><code>M* = {cal3_p['crossover_passes']:.2f}</code></strong>・未知 Seed 123 誤差 <strong><code>{cal3_p['heldout_relative_error_pct']:.2f}%</code></strong>（旧混在校正 <code>M* = {cal3_l['crossover_passes']:.2f}</code>・<code>{cal3_l['heldout_relative_error_pct']:.2f}%</code>、Seed 42 差 <code>{cal3['seed42_anchor_difference_pct']:.2f}%</code>）を与える。しかし <code>K=16</code> 全 3 シード LOO 誤差は <code>{f16_map[42]['relative_error_pct']:.2f}%</code>・<code>{f16_map[123]['relative_error_pct']:.2f}%</code>・<strong><code>{f16_map[2026]['relative_error_pct']:.2f}%</code></strong>（Seed 2026 除外時は負の傾き <code>{f16_map[2026]['slope_ms_per_pass']*1000:.2f} µs/pass</code>、合格 <code>{loo16['passed_folds']}/{loo16['expected_folds']}</code>）、<code>K=4</code> LOO 合格は <code>{loo4['passed_folds']}/{loo4['expected_folds']}</code>（誤差 <code>{f4_map[42]['relative_error_pct']:.2f}%</code>・<code>{f4_map[123]['relative_error_pct']:.2f}%</code>・<code>{f4_map[2026]['relative_error_pct']:.2f}%</code>）であった。全 <code>{cs3['executed_pairs']}</code> 試行対の条件付交差感度範囲は <strong><code>{cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}</code></strong>（信頼区間ではない）。Exp 3A–3E は <code>{ea3['executed_cases']:,}</code> 件比較（同率 <code>{ea3['tie_cases']}</code>・違反 <code>0</code>）・<code>{id3['parameter_pairs_checked']}</code> シフト対（違反 <code>0</code>）・<code>{mt3['detected']}/{mt3['total']}</code> 故障検出を検証した。</p>
  <p><strong>(4) 次元重み付き因果注意と完全パッチ大域離散最適性（<code>BPT-7b</code>）：</strong>基準構成（<code>K={e4_arch['reference_K']}</code>）の実次元重み <code>A = L<sub>G</sub>d<sub>G</sub> = {e4_arch['A']}</code>・<code>B = L<sub>L</sub>d<sub>L</sub> = {e4_arch['B']}</code> による理想因果注意相互作用コスト <code>C(T, K) = A·q(S) + B·S·q(2K−1)</code> の連続緩和は厳密凸であり <code>4BK<sub>c</sub>³ = 2AT + AK<sub>c</sub></code> より漸近 3 乗根則 <strong><code>K<sub>c</sub>(T) ~ (AT/2B)<sup>1/3</sup></code></strong> に従う。Lean <code>BPT-7b</code> は完全パッチ幅 <code>sk = tℓ = T</code>（<code>k &lt; ℓ</code>）に対し <strong><code>C(T, k) ≤ C(T, ℓ) ⇔ A(s+t+1) ≤ 4Bkℓ</code></strong> を証明し、Exp 4A–4D は全 <code>{e4_ver['executed_candidates']}</code> 約数・<code>{e4_ver['executed_pairs']}</code> 対で違反 <code>0/0</code>・同率検証 <code>{e4_ver['tie_cases_checked']}</code> 件・故障 <code>{e4_mut['detected']}/{e4_mut['total']}</code> を確認した。固定次元下の最適幅は <code>T=256 → K*={t256['K_star_discrete']}</code>（<code>{t256['interaction_reduction_at_optimum_x']:.1f}×</code>）・<strong><code>T=1024 → K*={t1024['K_star_discrete']}</code></strong>（<strong><code>{t1024['interaction_reduction_at_optimum_x']:.1f}×</code></strong>；基準 <code>K={e4_arch['reference_K']}</code> が <code>T=512, 1024, 2048</code> で大域最適）・<code>T=4096 → K*={t4096['K_star_discrete']}</code>（<code>{t4096['interaction_reduction_at_optimum_x']:.1f}×</code>）・<code>T=32768 → K*={t32768['K_star_discrete']}</code>（<strong><code>{t32768['interaction_reduction_at_optimum_x']:.1f}×</code></strong>）であり、ブロック内線形演算を加えた総 FLOPs 感度分析では全 <code>T</code> で <code>K={e4_blk[0]['K_star_block_linear']}</code> へシフトする。</p>
  <p><strong>(5) 固定形状グラフ洗練の完全性検証と故障注入監査（<code>BPT-5</code>）：</strong>Exp 5 は <code>K={c5['K']}</code> の全 <code>{c5['oracle_count']:,}</code> 因果オラクル × <code>{c5['buffer_count']}</code> 初期バッファ（全 <code>{c5['executed_cases']:,}</code>／部分 <code>{c5['partial_rollout_cases']:,}</code> 件）で不一致 <strong><code>0</code></strong>、<code>K={v5['K']}</code> 全 <code>{v5['graph_oracle_pairs']:,}</code> グラフ・オラクル対で同値違反 <code>0/0</code>、実モデル幅故障注入 <strong><code>{m5['detected']}/{m5['total']}</code></strong> 検出を確認した。</p>
  {html_table(["v0.2 理論・CPU 監査スイート", "主要検証計測値", "閾値・感度結果", "機構的含意"], t_v02, f"<strong>Table 4.</strong> v0.2 決定論的 CPU 検証スイート要約（<code>results_bpt_v02_theory.json</code>、Lean 4.36.0 定理 BPT-5..BPT-8 全 {d['lean_count']} 定理対応）。")}
  <div class="figure-block">
    <img src="data:image/png;base64,{f5}" alt="Figure 5"/>
    <div class="caption"><strong>Figure 5（v0.2）.</strong> 01：<code>K=16</code> パッチ遅延（<code>ms/patch</code>）対平均パス数 <code>M</code>（5 試行ひげ・同一 3 シード線形校正、条件付 <code>M* = {cal3_p['crossover_passes']:.2f}</code>・25 対感度 <code>{cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}</code>、<code>K=16, 4</code> LOO 誤差）。02：次元重み付き因果注意連続最適解 <code>K<sub>c</sub>(T) ~ (AT/2B)<sup>1/3</sup></code>・完全パッチ最適幅・パディング最適幅（<code>{e4_ver['executed_pairs']}</code> 対・違反 <code>0</code>）。03：固定形状バッファ因果図と Exp 5（<code>BPT-5</code>）。04：射影 <code>Concat</code> 対 <code>MeanPool</code> 分離図と Exp 2（<code>BPT-8</code>）。05：一様 UTF-8 剰余可視率ヒートマップ・<code>K=2, m=4</code> 反例証人・Exp 1A–1E RFC 3629 監査（<code>BPT-6</code>）。</div>
  </div>

  <h2>5. 限界</h2>
  <p>本 GPU 検証は <code>~7.5M</code> パラメータ・<code>{proto['iso_bytes_target']/1e6:.2f}M</code> 学習バイト規模（単一 Tesla T4）であり、<code>100M–1B+</code> 規模スケーリングおよび学習済サブワード BPE との等 FLOPs 対決は今後の課題である。評価は等長 <code>{proto['pred_bytes_per_seq']}</code> B 予測ブロックだがアーキテクチャ依存の接頭長差があり、保存済 <code>train_sec</code> は学習単体ではなくベンチマーク総経過時間を計測する。また <code>BPT-7b</code> は固定次元下の理想因果注意相互作用コスト最小化であり、端から端までの速度は線形射影・FFN・メモリ帯域・実装・再実行回数・同期にも依存する。<code>BPT-7a</code> 校正は単一の非同期中央値と端から端までの計測に基づくため分解は非識別（<code>latency_shift</code>）であり Seed 2026 への強い感度を示す。<code>BPT-6</code> が保証するのは有効な単一 Unicode スカラ値の直接局所接頭可視性であり、学習済 Attention の利用・GPU <code>forward_local</code> マスク実装・書記素クラスタ・生成 UTF-8 妥当性・大域経路での情報消失有無までは保証しない。Lean <code>BPT-1..BPT-8</code> は厳密離散不変量であり統計的汎化上界や FP16 ビット一致ではなく、保存済 <code>v0.1</code> ログには非同期リプレイの直接 GPU 出力比較および学習済重みの単射性認証は未記録である。</p>

  <h2>6. 関連研究</h2>
  <p>BPE [1]・SentencePiece [2] は静的語彙に依存し、ByT5 [3]・CANINE [4] は系列長コストが重い。画像パッチ言語モデリング [5] はフォント描画で固定グリッド化し、MEGABYTE [6]・SpaceByte [7]・BLT [8] は階層バイトパッチングを探求した。投機的復号 [9, 10] は並列検証で生成を高速化し、Lean 4 [11] は独立形式検証を可能にし、RFC 3629 [12] は UTF-8 符号長を規定する。BPT は可逆パッチ分割と射影連結（<code>BPT-8</code>）、長さ <code>2K−1</code> 境界横断因果結合と UTF-8 接頭可視性（<code>BPT-2, BPT-6</code>）、Lean 証明済の自己投機および固定形状グラフ洗練（<code>BPT-3, BPT-5</code>）、さらに条件付遅延交差・非識別性解析と離散因果注意最適性理論（<code>BPT-7a, BPT-7b</code>）を単一モデルへ統合した。</p>

  <h2>7. 結論</h2>
  <p>Bijective Patch Transformer（v0.2）は、保存済 3 シード多言語プロトコルおよび {d['lean_families']} つの独立 Lean 4.36.0 定理群（全 {d['lean_count']} 公開定理・<code>0 sorry</code>）の双方から、構造的保証を持つ単一のトークナイザレス・バイト列アーキテクチャが全 9/9 シード×言語セルの BPB 改善（<code>BPT K=16: ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}</code>・<code>BPT K=4: ΔBPB = {ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}</code>）と <code>K=16</code> での <code>{k16_s/b_e:.2f}×–{k16_a_eager_x:.2f}×</code>（対 Graph <code>Byte-LM</code> <code>{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×</code>）の高速生成を、より少ないパラメータ（<code>{ag['bpt_k16']['params_M']:.2f}M &lt; {ag['byte_lm']['params_M']:.2f}M</code>）と <code>{vr_red:.2f}×</code> のピーク VRAM 削減で同時達成し得ることを示した。</p>

  <h2>参考文献</h2>
  {REFS}
</body></html>"""


def write_readme(d: dict) -> None:
    c = _extract_common(d)
    ag, ab = c["ag"], c["ab"]
    e1, ra1, sa1, rf1, m1 = c["e1"], c["ra1"], c["sa1"], c["rf1"], c["m1"]
    c4, c8, c16, ex2, pr2, mt2 = c["c4"], c["c8"], c["c16"], c["ex2"], c["pr2"], c["mt2"]
    ea3, id3, cal3_p, cs3, mt3, loo16, loo4 = c["ea3"], c["id3"], c["cal3_p"], c["cs3"], c["mt3"], c["loo16"], c["loo4"]
    t256, t1024, t4096, t32768 = c["t256"], c["t1024"], c["t4096"], c["t32768"]
    e4_arch, e4_ver, e4_mut = c["e4_arch"], c["e4_ver"], c["e4_mut"]
    c5, v5, m5, ge5 = c["c5"], c["v5"], c["m5"], c["ge5"]
    b_e, b_g, k4_g, k16_s, k16_a = c["b_e"], c["b_g"], c["k4_g"], c["k16_s"], c["k16_a"]
    k16_a_eager_x, k16_a_graph_x, elap_ratio, vr_red = c["k16_a_eager_x"], c["k16_a_graph_x"], c["elap_ratio"], c["vr_red"]

    txt = f"""# {EN_TITLE} (`v0.2`)

Tokenizer-free byte-level language modeling achieving **strictly lower held-out BPB across all 9/9 seed × domain cells (`ΔBPB = {ag['bpt_k16']['mean']-ag['byte_lm']['mean']:+.4f}` at `K=16`; `{ag['bpt_k4']['mean']-ag['byte_lm']['mean']:+.4f}` at `K=4`)** AND **`{k16_s/b_e:.2f}×–{k16_a_eager_x:.2f}×` generation throughput over eager KV-cached `Byte-LM` (`{k16_s/b_g:.2f}×–{k16_a_graph_x:.2f}×` over `CUDAGraph` static-KV `Byte-LM`) at `K=16`** inside a **single unified architecture** with fewer parameters (`{ag['bpt_k16']['params_M']:.2f}M < {ag['byte_lm']['params_M']:.2f}M`), `{elap_ratio:.2f}×` lower recorded end-to-end benchmark elapsed time, and `{vr_red:.2f}×` lower peak allocated VRAM (`MiB`)—backed by **{d['lean_families']} machine-checked Lean 4.36.0 theorem families ({d['lean_count']} public theorems, `0 sorry`, `0 warnings`, zero Mathlib)** and five deterministic CPU audit suites.

## Key `v0.2` Formal Guarantees & Deterministic CPU Audits
- **Static-Graph Refinement Equivalence (`BPT-5`, Exp 5A–5C):** Necessary-and-sufficient characterization over full uncommitted working buffers (`PrefixInvariant(G) ⇔ ∃f, GraphRefines(G, f) ⇔ ∃f, RolloutExact(G, f)`). Verified over `{c5['executed_cases']:,}` full / `{c5['partial_rollout_cases']:,}` partial causal rollouts (`K={c5['K']}`), `{v5['graph_oracle_pairs']:,}` converse pairs (`K={v5['K']}`, `0/0` violations), and `{m5['detected']}/{m5['total']}` fault injections. *Verification scope:* speculative decoding was directly checked on GPU across all 3 seeds (`mismatch = {ge5['spec_vs_seq_mismatches']}`); direct GPU async-vs-seq output comparison was unrecorded in the archived `v0.1` run.
- **Sharp Causal UTF-8 Prefix Visibility (`BPT-6`, Exp 1A–1E):** Exact half-open local causal window `[(p−1)K, t)`, per-offset/all-continuation iff `(s mod K) + j < 2K`, constructive `K < m − 1` witness, uniform iff `K ≥ m − 1`, and RFC 3629 uniform iff **`K ≥ {e1['sharp_min_K']}`**. Independently confirmed over `{ra1['residue_cases']}` residues / `{ra1['byte_position_cases']}` positions (`0` violations), `{sa1['observed_counterexample_pairs']}/{sa1['expected_counterexample_pairs']}` witnesses, all `{rf1['scalar_values_checked']:,}` Unicode scalar values (`{rf1['invalid_rejected']}/{rf1['invalid_cases']}` invalid rejected), 8 stratified corpora + alignment sweeps, and `{m1['detected']}/{m1['total']}` mutations.
- **Generalized Latency Crossover, Non-Identifiability & Cross-Seed Sensitivity (`BPT-7a`, Exp 3A–3E):** Formalizes decoder-specific fixed costs + rational mean passes (`offset_crossover_iff`; `{ea3['executed_cases']:,}` comparisons, `{ea3['tie_cases']}` ties, `0` violations) and proves observational non-identifiability of `(τ_step, τ_sync)` from end-to-end timings alone (`latency_shift`; `{id3['parameter_pairs_checked']}` shift pairs). Primary 3-seed calibration yields conditional `M* = {cal3_p['crossover_passes']:.2f}` (`25`-pair finite-trial sensitivity `{cs3['crossover_min']:.2f}–{cs3['crossover_max']:.2f}`), while all-seed LOO passes `{loo16['passed_folds']}/{loo16['expected_folds']}` at `K=16` (Seed 2026 held-out yields negative slope) and `{loo4['passed_folds']}/{loo4['expected_folds']}` at `K=4`, honestly establishing limited cross-seed predictive stability (`{mt3['detected']}/{mt3['total']}` mutations).
- **Dimension-Weighted Causal Attention & Global Discrete Optimality (`BPT-7b`, Exp 4A–4D):** Exact integer pairwise comparison `C(T,k) ≤ C(T,ℓ) ⇔ A(s+t+1) ≤ 4Bkℓ` (`A = L_G d_G = {e4_arch['A']}`, `B = L_L d_L = {e4_arch['B']}`) and global discrete optimality over all positive divisors `K | T` (`{e4_ver['executed_candidates']}` divisors / `{e4_ver['executed_pairs']}` pairs, `0/0` violations, `{e4_ver['tie_cases_checked']}` exact tie checks, `{e4_mut['detected']}/{e4_mut['total']}` mutations), alongside continuous strictly convex `K_c(T) ~ (AT/2B)^(1/3)`. Feasible optima: `T=256 → K*={t256['K_star_discrete']}` (`{t256['interaction_reduction_at_optimum_x']:.1f}×`), **`T=1024 → K*={t1024['K_star_discrete']}`** (`{t1024['interaction_reduction_at_optimum_x']:.1f}×`, reference `K=16` is globally optimal at `T=512, 1024, 2048`), `T=4096 → K*={t4096['K_star_discrete']}` (`{t4096['interaction_reduction_at_optimum_x']:.1f}×`), `T=32768 → K*={t32768['K_star_discrete']}` (`{t32768['interaction_reduction_at_optimum_x']:.1f}×`).
- **Projected Concat Encoder Injectivity (`BPT-8`, Exp 2A–2D):** Arbitrary-length permutation invariance of symmetric pooling (`pool_perm`), ordered Concat injectivity (`concat_inj`), and iff projected-encoder injectivity `Inj_K(P ∘ C_E) ⇔ Inj(E) ∧ Sep_K(E, P)` (`projected_iff`). Audited across `{ex2['executed_encoder_cases']}` exhaustive finite encoders (`0` violations), `{len(pr2['rows'])}` architecture-shaped `320×256` synthetic projections (`0` Hamming lower-bound violations), `{mt2['detected']}/{mt2['total']}` mutations (including rank-1 injective witness), and `512` guaranteed-unique anagrams (`{c4['anagram_erank_gain_x']:.2f}×` / `{c8['anagram_erank_gain_x']:.2f}×` / `{c16['anagram_erank_gain_x']:.2f}×` spectral-energy eRank gain; archived trained GPU weights not independently certified; Table 3's `{ab['no_bijective_meanpool']['mean_bpb']-ab['full_spec_graph']['mean_bpb']:+.4f}` BPB increase under `MeanPool` is consistent with permutation loss).

## Artifacts
- **Latest Preprints (`v0.2`)**:
  - English: [`preprint/Bijective_Patch_Transformer_v0_2_en.pdf`](preprint/Bijective_Patch_Transformer_v0_2_en.pdf) · [`preprint/Bijective_Patch_Transformer_v0_2_en.md`](preprint/Bijective_Patch_Transformer_v0_2_en.md)
  - Japanese: [`preprint/Bijective_Patch_Transformer_v0_2_ja.pdf`](preprint/Bijective_Patch_Transformer_v0_2_ja.pdf) · [`preprint/Bijective_Patch_Transformer_v0_2_ja.md`](preprint/Bijective_Patch_Transformer_v0_2_ja.md)
  - Archived superseded version: `preprint/archive/` (`v0.1`)
- **`lean/`**: Standalone Lean 4.36.0 formal proofs (`Bijective_Patch_Transformer_Proofs.lean`, Theorems `BPT-1..BPT-8`, **{d['lean_count']} public theorems**, `{d['lean_lines']}` lines, `0 sorry`, `0 warnings`, zero Mathlib)
- **`figs/`**: 5 standalone SVG + 2× PNG figures (`fig01_bpt_bpb`..`fig05_bpt_v02_crossover_and_scaling`)
- **`scripts/`**: Reproducible benchmark, figure, and preprint build scripts (`bench_bpt_v02_theory.py`, `make_bpt_v01_figures.py`, `make_bpt_v02_figure.py`, `build_bpt_v02.py`)
- **`results/`**: Exact 3-seed + ablation + context-scaling JSON (`results_bpt_v01.json`) and `v0.2` theory/audit + Lean provenance JSON (`results_bpt_v02_theory.json`)
"""
    (BASE_DIR / "README.md").write_text(txt, encoding="utf-8")
    print(f"[README] Updated README.md ({len(txt.splitlines())}L, {d['lean_count']} theorems)")


def _html_to_clean_md(html_doc: str) -> str:
    m = re.search(r"<body>(.*)</body>", html_doc, flags=re.S)
    s = m.group(1) if m else html_doc
    s = re.sub(r"<div class=\"figure-block\">\s*<img[^>]*/>\s*<div class=\"caption\">(.*?)</div>\s*</div>",
               r"\n\1\n\n", s, flags=re.S)
    s = re.sub(r"<div class=\"header-block\">(.*?)</div>", r"\1\n\n", s, flags=re.S)
    s = re.sub(r"<h1[^>]*>(.*?)</h1>", r"# \1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"author\">(.*?)</div>", r"\n\1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"meta\">(.*?)</div>", r"\n\1\n", s, flags=re.S)
    s = re.sub(r"<div class=\"abstract-box\">\s*<div class=\"abstract-title\">(.*?)</div>\s*<p>(.*?)</p>\s*</div>",
               r"## \1\n\n\2\n\n", s, flags=re.S)
    s = re.sub(r"<h2>(.*?)</h2>", r"\n## \1\n\n", s, flags=re.S)
    s = re.sub(r"<h3>(.*?)</h3>", r"\n### \1\n\n", s, flags=re.S)
    s = re.sub(r"<div class=\"tbl-cap\">(.*?)</div>", r"\n\1\n\n", s, flags=re.S)

    def _conv_table(mm: re.Match) -> str:
        tbl = mm.group(0)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, flags=re.S)
        lines = []
        for idx, row in enumerate(rows):
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S)
            cleaned = [re.sub(r"\s+", " ", c).strip().replace("|", r"\|") for c in cells]
            lines.append("| " + " | ".join(cleaned) + " |")
            if idx == 0:
                lines.append("| " + " | ".join(["---"] * len(cleaned)) + " |")
        return "\n" + "\n".join(lines) + "\n\n"

    s = re.sub(r"<table>.*?</table>", _conv_table, s, flags=re.S)
    s = re.sub(r"<ul[^>]*>(.*?)</ul>", lambda mm: "\n" + "".join(
        "- " + re.sub(r"\s+", " ", li).strip() + "\n"
        for li in re.findall(r"<li>(.*?)</li>", mm.group(1), flags=re.S)
    ) + "\n", s, flags=re.S)
    s = re.sub(r"<ol[^>]*>(.*?)</ol>", lambda mm: "\n" + "".join(
        f"{i}. " + re.sub(r"\s+", " ", li).strip() + "\n"
        for i, li in enumerate(re.findall(r"<li>(.*?)</li>", mm.group(1), flags=re.S), 1)
    ) + "\n", s, flags=re.S)
    s = re.sub(r"<p>(.*?)</p>", r"\1\n\n", s, flags=re.S)
    s = re.sub(r"<code>(.*?)</code>", r"`\1`", s, flags=re.S)
    s = re.sub(r"<strong>(.*?)</strong>", r"**\1**", s, flags=re.S)
    s = re.sub(r"<em>(.*?)</em>", r"*\1*", s, flags=re.S)
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s, flags=re.S)
    s = re.sub(r"<sub>(.*?)</sub>", r"_\1", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    entities = {"&lt;": "<", "&gt;": ">", "&amp;": "&", "&nbsp;": " ", "&middot;": "·"}
    for k, v in entities.items():
        s = s.replace(k, v)
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    return s


def write_markdown(html_doc: str, md_path: Path, lang: str, pdf_name: str, thms: list[str]) -> None:
    title = EN_TITLE if lang == "en" else JA_TITLE
    fm = (
        "---\n"
        f'title: "{title}"\n'
        'topic: "bijective-patch-transformer"\n'
        'version: "v0.2"\n'
        f'lang: "{lang}"\n'
        f'pdf: "{pdf_name}"\n'
        'lean: "../lean/Bijective_Patch_Transformer_Proofs.lean"\n'
        f'lean_theorems: [{", ".join(thms)}]\n'
        "keywords: [bijective-patch-transformer, tokenizer-free, cross-boundary-causal, static-graph-refinement, self-speculative, async-cudagraph, utf8-rfc3629, discrete-optimality, lean4]\n"
        "---\n\n"
    )
    body = _html_to_clean_md(html_doc)
    assert not re.search(r"\{[a-zA-Z_][a-zA-Z0-9_'\[\].]*:", body), "Unexpanded f-string template detected in Markdown!"
    md_path.write_text(fm + body, encoding="utf-8")


def render(html_str: str, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "bpt_v02.html"
        hp.write_text(html_str, encoding="utf-8")
        subprocess.run(
            [BROWSER, "--headless=new", "--disable-gpu", "--no-sandbox",
             f"--print-to-pdf={pdf_path}", "--print-to-pdf-no-header", hp.as_uri()],
            check=True, capture_output=True,
        )
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(p.get_text() for p in doc)
    txt_l = txt.lower()
    banned = [
        "combu", "ime", "mitsuse", "taimatsu", "deltastream", "ds_v2", "rgba", "sidera",
        "shinto", "astra", "fable", "carbon", "neon", "etriel", "kill-first", "pixel-class",
    ]
    hits = {w: len(re.findall(rf"\b{re.escape(w)}\b", txt_l)) for w in banned}
    bad_markers = re.findall(r"\b(?:TODO|TBD|NaN)\b|\?\?\?", txt)
    unexpanded = re.findall(r"\{[a-zA-Z_][a-zA-Z0-9_'\[\].]*:", txt)
    bt = txt.count("`")
    print(f"PDF: {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB, {len(doc)}p) | AUDIT_HITS={sum(hits.values())} | BACKTICKS={bt} | UNEXPANDED={len(unexpanded)} | BAD_MARKERS={len(bad_markers)}")
    assert sum(hits.values()) == 0, f"Hygiene violation: {hits}"
    assert bt == 0, f"Literal backtick detected in PDF: {bt}"
    assert len(unexpanded) == 0, f"Unexpanded template in PDF: {unexpanded}"
    assert len(bad_markers) == 0, f"Bad markers in PDF: {bad_markers}"


def main() -> None:
    d = load_all()
    moved = archive_old_versions()
    if moved:
        print(f"[ARCHIVE] Moved {len(moved)} old files -> {ARCHIVE_DIR.name}/: {', '.join(moved)}")
    en_html = build_en(d)
    ja_html = build_ja(d)
    en_pdf = PREPRINT_DIR / "Bijective_Patch_Transformer_v0_2_en.pdf"
    ja_pdf = PREPRINT_DIR / "Bijective_Patch_Transformer_v0_2_ja.pdf"
    en_md = PREPRINT_DIR / "Bijective_Patch_Transformer_v0_2_en.md"
    ja_md = PREPRINT_DIR / "Bijective_Patch_Transformer_v0_2_ja.md"

    write_markdown(en_html, en_md, "en", en_pdf.name, d["lean_theorems"])
    write_markdown(ja_html, ja_md, "ja", ja_pdf.name, d["lean_theorems"])
    render(en_html, en_pdf)
    render(ja_html, ja_pdf)
    write_readme(d)
    print(f"[MD] EN={len(en_md.read_text(encoding='utf-8').splitlines())}L | JA={len(ja_md.read_text(encoding='utf-8').splitlines())}L")


if __name__ == "__main__":
    main()
