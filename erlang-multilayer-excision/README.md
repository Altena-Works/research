# The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting (`v0.1`)

Standalone preprint (**English & Japanese PDFs + full-text YAML-frontmatter Markdown**), **48 standalone Lean 4.36.0 formal proofs** (`0 sorry`, `0 warnings` with `-DwarningAsError=true`, zero Mathlib), 3 white-base figures, and deterministic CPU verification scripts analyzing multi-layer context excision in deep linear-recurrent and state-space models.

## Contents
- `preprint/`: `Erlang_Multilayer_Excision_v0_1_{en,ja}.{pdf,md}`.
- `lean/Erlang_Multilayer_Excision_Proofs.lean`: 48 standalone Lean 4.36.0 theorems (`E1` (1) decay cancellation; `E2` (24) single-source & general initial-residual superposition, decay-bearing physical cascade & stitched-replay bridge, exact finite-horizon `S`-token Hockey-Stick endpoints & non-asymptotic bounds, depth antitonicity, sharp mixed-source envelope `[C(H+l-2,l-1)/C(S+l-2,l-1), H/S]` with extremizers, exact rational Erlang modes & tie conditions; `E3` (23) concrete 2-block semidirect monoid + arbitrary-`L` lower-causal preservation, suffix-shift invariance, 3-product arbitrary-span excision identity, and end-to-end executable padded-tree excision correctness & `<= 2h+B+1` composition cost).
- `figs/`: White-base (`rx="0"`) SVG + 2x PNG figures (`fig01_v01_erlang_and_hockey_stick`, `fig02_v01_3regime_and_lifting`, `fig03_v01_mixed_source_envelope`).
- `results/`: `results_physical_replay_bridge.json`, `results_padded_tree_semantics.json`, `results_mixed_source_and_wavefront.json`, `results_arbitrary_span_excision.json`, `results_3regime_phase_transition.json`, `results_hockey_stick_and_scaling.json`, `results_erlang_excision_gate1.json`.
- `scripts/`: `verify_physical_replay_bridge.py`, `verify_padded_tree_semantics.py`, `verify_mixed_source_obstruction.py`, `verify_arbitrary_span_excision.py`, `bench_erlang_excision_gate1.py`, `bench_erlang_excision_gate2.py`, `bench_hockey_stick_exact.py`, `make_v01_figures.py`, `build_erlang_v01.py`.

## Verify Lean 4.36.0 Proofs
```bash
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true lean/Erlang_Multilayer_Excision_Proofs.lean
```
