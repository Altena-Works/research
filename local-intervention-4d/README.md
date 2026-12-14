# Local Intervention 4D (`v0.3`)

**Title:** *Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation*

## Dual-Backbone Pre-Registered Evaluation Summary (M0 → E0 → E1 → E2/E3)

### Backbone 1 — `M0Small4DLooped` (5.075M Attention-Looped, Colab NVIDIA L4)
- **E0 Hard Gate (64 inputs):** **7/7 PASS (0 mismatches)** — clone/perm/`00`/revocation `0.0`, `Hf=L` `0`, frozen `theta` invariant, grad err `2e-10`.
- **E1 Dev Suite (2,000 problems):** `0` NFKC overlap, `0` revoked leaks, `y_solo=397`, `z_solo=283`, Y↔Z swap collapses `71.35% → 39.15% (-32.20 pp)`.
- **E2/E3 Final (`K=64` clusters, `28,800` problems, 50,000-bootstrap Bonferroni `99.375%` CIs):**
  - **`L vs. H1` (No-Tool):** **`+18.77 pp` `[+17.51, +19.72]`**, cost **`0.6975×` `[0.6855, 0.7079]`** (**PASS Quality & Cost**)
  - **`L vs. G1`:** **`+1.58 pp` `[+0.09, +3.35]`**, cost **`0.9727×` `[0.9532, 0.9904]`** (both CIs superior; pt `< +2.0 pp` noted)
  - **`A vs. A_all`:** **`+9.67 pp` `[+7.49, +11.68]`** (`1.1544×`); **`L vs. J`:** **`+2.95 pp` `[+1.92, +3.88]`** (`1.1128×`)
  - **`L_tool vs. H2`:** `-0.39 pp [-1.28, +0.05]` at **`0.5185×`** (`CI_lo < -1.0 pp` noted)
  - **Transfer & Revocation:** **`+32.23 pp`** zero-memo transfer (`K=64`), **`0 / 28,800`** leaks, **`0.0`** replay diff (`8.19 ms`).

### Backbone 2 — `M0FourDLooped` (241.7K O(1)-State Sub-Nyquist Prime-Log Complex-SSM, `v0.2` NEW)
- **E0 Hard Gate (64 inputs):** **7/7 PASS (0 mismatches)** — clone/perm/`00`/revocation `0.0`, `Hf=L` `0`, frozen `theta` invariant, grad err `1.33e-10`.
- **E1 Dev Suite (2,000 problems):** `0` NFKC overlap, `0` leaks, `y_solo=443`, `z_solo=500` (100% Z-rescue, `82.45%` coverage).
- **E2/E3 Final (`K=64` clusters, `28,800` problems, incl. `G2` Soft-Branch Proxy & full `K=64` secondary):**
  - **`L vs. H1` (No-Tool):** **`+23.14 pp` `[+21.75, +24.16]`**, cost **`0.7434×` `[0.7195, 0.7696]`** (**PASS Quality & Cost**)
  - **`L vs. G1` / `L vs. G2` (Soft-Branch Proxy):** `-0.45 pp [-1.42, +0.05]` at **`0.8362×`** (`-16.4%` cost) / `-0.85 pp [-2.11, 0.00]` at **`0.8316×`** (`-16.8%` cost) — strictly lowest-cost Pareto frontier.
  - **Full `K=64` 2×2 Transfer & Revocation:** **`+45.15 pp`** pure zero-memo transfer (`41.78% → 86.92%`), **`0 / 28,800`** leaks, **`0.0`** revocation replay diff (`2.832 ms` across all 64 clusters).
- **Closed-Loop 4-Turn Feedback ($Input_n + Output_{n-1} \to Output_n$, `3,200` chains / `12,800` live turns):**
  - Turn-4 chain survival: **`L = 94.78%` (`5.18×`)** vs. **`H1 = 7.53%` (`6.72×`, `+87.25 pp [+79.29, +92.78]` at `0.7671×` cost)** vs. **`Init = 0.00%` (`4.00×`)**; **`L`** cuts cost by **`16.8% / 17.0%`** vs. `G1` (`97.09% @ 6.20×`) / `G2` (`99.38% @ 6.21×`).
- **Internal Placement (`L` vs. `H_ext(h)`) & Agency Controls (`v0.3` NEW, `K=64 / 28,800` trials):**
  - **Internal Placement (`L` vs. feature-identical external `H_ext(h)`):** `0 / 28,800` decision mismatches, **`41.6×` lower p95 dispatch latency** (`1.0 µs` vs `41.6 µs`), **`0.0` vs `31.93` re-input tokens/turn**.
  - **Frankfurt Second-Order Override (`12,342` strong-habit trials):** **`100.0%`** explicit override compliance, **`0.0%`** habit leakage.
  - **Cross-Persona Isolation (`64` opposing persona pairs):** **`0.00%`** misapplication with persona-scoped banks vs **`82.89%`** under naive shared gates; **James Bounded Abstention:** **`100.0%`** finite termination.
- **Standalone Lean 4.36.0 (`lean/Local_Intervention_4D_Proofs.lean`):** 6 theorem families (11 identifiers), `0 sorry`, `0 warnings`, zero Mathlib.
