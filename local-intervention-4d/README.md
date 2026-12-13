# Local Intervention 4D (`v0.1`)

**Title:** *Counterfactual Dual-Axis Intervention and Projected Local Backpropagation for Frozen-Backbone Adaptation*

## Pre-Registered Evaluation Summary (M0 → E0 → E1 → E2/E3)
- **M0 Frozen Backbone:** Dedicated 5.075M shared-recurrent model (`d=256`, 4 heads, 4 pre-blocks, 1 shared block run `2+b` times, Y cross-attn with all-masked `0.0`, 1 readout block; SHA-256 frozen on Colab NVIDIA L4).
- **E0 Hard Gate (64 inputs):** **7/7 PASS (0 mismatches)** — state cloning `0.0`, branch permutation `0.0`, `00`=no-intervention `0.0`, `Hf=L` `0` mismatches, frozen `theta` invariant, numerical grad err `2e-10`, revocation replay diff `0.0`.
- **E1 Dev Suite (2,000 problems):** `0` NFKC overlap, `0` revoked leaks, `y_solo=397`, `z_solo=283`, Y↔Z swapped-teacher negative control collapses `71.35% → 39.15% (-32.20 pp)`.
- **E2/E3 Final Evaluation (64 independent clusters, 28,800 test problems, 50,000-bootstrap Bonferroni 99.375% CIs):**
  - **`L vs. H1` (No-Tool):** **`+18.77 pp` `[+17.51, +19.72]`**, cost ratio **`0.6975` `[0.6855, 0.7079]`** (**PASS Quality & Cost**)
  - **`L vs. G1` (Local vs. Expected-Utility Grad):** **`+1.58 pp` `[+0.09, +3.35]`**, cost ratio **`0.9727` `[0.9532, 0.9904]`** (both 99.375% CIs strictly better; pt `< +2.0 pp` honestly noted)
  - **`A vs. A_all` (Conservative Abstention):** **`+9.67 pp` `[+7.49, +11.68]`** (cost ratio `1.1544`)
  - **`L vs. J` (2-Gate vs. 4-Class):** **`+2.95 pp` `[+1.92, +3.88]`** (cost ratio `1.1128`)
  - **`L_tool vs. H2` (With-Tool):** `-0.39 pp [-1.28, +0.05]` at **`0.5185×`** cost (`48.2%` cheaper; `CI_lo < -1.0 pp` honestly noted)
  - **2×2 Transfer vs. Recall:** **`+32.23 pp`** zero-memo transfer (`K=64`); **`0 / 28,800`** revoked leaks; **`0.0`** revocation replay coeff/behavior diff (`8.19 ms`).
- **Standalone Lean 4.36.0 (`lean/Local_Intervention_4D_Proofs.lean`):** 3 theorem families, `0 sorry`, `0 warnings`, zero Mathlib.
