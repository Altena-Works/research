---
title: "Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating"
topic: "prompt0-reversible-control"
version: "v0.1"
lang: "en"
pdf: "Prompt0_Reversible_Control_v0_1_en.pdf"
lean: "../lean/Prompt0_Harness0_Reversible_Control_Proofs.lean"
lean_theorems: [woodbury_ridge_contraction, woodbury_ridge_strict_contraction, gated_simplex_convex_bound, exact_detach_zero_diff, zero_gate_exact_base, prompt_end_latch_invariance]
keywords: [prompt0, reversible-control, nullspace-lora, woodbury, latched-gate, detach, lean4]
---

Zero-Prompt, Zero-Harness Reversible Output Control (v0.1)
# Zero-Prompt, Zero-Harness Reversible Output Control via Woodbury Soft Ridge Projection and Latched Internal Representation Gating

Preprint v0.1 · Frozen Qwen2.5-3B-Instruct · Pure-Rust + CUDA sm_89 Verification · Standalone Lean 4.36.0

Preprint v0.1 · December 2026 · Code & Proofs: github.com/Altena-Works/research/prompt0-reversible-control

## Abstract

Controlling language model style and behavioral norms without system prompt tokens (*Prompt=0*) or external wrappers/filters (*Harness=0*) typically incurs a severe expressivity–perplexity tradeoff: prior top-4-layer reversible adapters achieved 96.7–100% zero-prompt style induction on frozen `Qwen2.5-3B-Instruct` but degraded WikiText-2 out-of-distribution (OOD) perplexity by `+4.66 to +5.23 PPL`. We resolve this wall by combining two complementary, purely internal mechanisms over the top `k=4` layers (keeping 32/36 layers 100% frozen): (1) a **Woodbury Soft Ridge Projector** `P_λ = I − U_r diag(λσ_i^2/(1+λσ_i^2)) U_r^⊤` (`r=128, λ=2.0`) that damps high-variance general-prose eigenmodes while preserving dialogue style directions, and (2) an 8 KB **Prompt-End Latched Internal Representation Gate** `g_c(h_32) = σ(w_c^⊤ RMSNorm(h_32) + b_c)` that evaluates once at the final prompt token and latches across generation to prevent mid-turn flicker. Across a 5-domain Leave-One-Domain-Out benchmark, `g_c` achieves **100.0%** accuracy (including `0.818` mean activation on non-templated raw questions and `0.000` on GSM8K math). In a complete 2×2 ablation including **two strictly unseen OOD corpora** never observed by `P_λ` or `g_c` (Python stdlib code and scientific prose), combining `P_λ + g_c` collapses OOD perplexity drift by **230×–3,735×**—from `+5.228 / +0.718 / +3.543` down to **`+0.0014 / +0.0019 / +0.0154 PPL`**—while preserving **93.3–96.7% zero-prompt control**, **0.0 pp GSM8K degradation**, and **0.00000000 bit-exact detachment**. Implemented in a zero-dependency Pure-Rust + CUDA `sm_89` engine on RTX 4080, the fused gated adapter runs at **91.2 tok/s** (`0.97×` base latency, `13.4 µs/call`), backed by standalone Lean 4.36.0 proofs.

## 1. Introduction: Breaking the Zero-Prompt Expressivity–OOD Pareto Wall


System prompts consume context budget on every turn and can be overridden, whereas external harnesses (rejection sampling or decoding filters) add latency and cannot induce low-prior styles without prompting. Internal weight adaptation (LoRA [1], context distillation [5]) eliminates both prompt tokens and external harnesses, yet even top-4-layer rank-8 adaptation on `Qwen2.5-3B-Instruct` [6] shifts free-prose perplexity by `+4.66 to +5.23 PPL`. Hard null-space projection (AlphaEdit [2]) risks erasing the 85–95% subspace shared between prose and dialogue. We show that pairing **Woodbury Soft Ridge damping** (secondary safety net) with a **prompt-end latched internal representation gate** (primary defense) eliminates OOD drift across unseen corpora at zero inference latency overhead.

## 2. Method & Formal Invariants (Lean 4.36.0)


Given frozen base activations `X_ood` from general prose at `layers[32..36]`, we compute the top-`r=128` right singular vectors `U_r` via economy SVD and project each rank-8 adapter's input matrix `A ← A P_λ` with `P_λ = I − U_r diag(λσ_i^2/(1+λσ_i^2)) U_r^⊤` (`λ=2.0`). At inference, a single 2,048-float linear gate `g_c(h_32) = σ(w_c^⊤ RMSNorm(h_32) + b_c)` (trained with L2 `0.1` and feature dropout `0.3`) is evaluated once at `t_prompt_end` and latched across all generated tokens. In our Pure-Rust + CUDA `sm_89` kernel (`nullspace_gated_lora.cu`), `active=false` returns immediately without touching output buffers (exact `0.0` diff; Table 3).
**Table 3.** Standalone Lean 4.36.0 structural proofs (`Prompt0_Harness0_Reversible_Control_Proofs.lean`).

| Lean 4.36.0 Theorem | Verified Structural Guarantee (0 sorry, Zero Mathlib) |
| --- | --- |
| P6-1: `woodbury_ridge_strict_contraction` | Woodbury Soft Ridge factor 1/(1 + λσ²) strictly contracts high-variance OOD modes |
| P6-2: `gated_simplex_convex_bound` | Simplex weights scaled by bounded gate g ∈ [0,1] preserve convex norm bound |
| P6-3: `exact_detach_zero_diff / zero_gate_exact_base` | active=false or g=0 restores exact base output (0.00000000 deviation) |
| P6-4: `prompt_end_latch_invariance` | Prompt-end latching enforces constant gate across all decode steps (zero mid-turn flicker) |



## 3. Empirical Results: 2×2 Strictly Unseen-OOD Ablation & Pure-Rust + CUDA E2E


To refute projector-leakage concerns (since `P_λ` and `g_c` used WikiText-2), Table 1 evaluates all four cells of the 2×2 ablation on **two strictly unseen OOD corpora** (Python standard library source code and technical scientific prose, never seen during calibration). Neither component alone achieves `< +0.02` across all three corpora (`P_λ` alone leaves `+0.390` on scientific prose; `g_c` alone leaves `+0.192` on WikiText-2), whereas **Full M1 (`P_λ + g_c`)** reduces OOD drift to **`+0.0014` (WikiText-2), `+0.0019` (Unseen Python, 378× lower), and `+0.0154` (Unseen Scientific Prose, 230× lower)** while maintaining `93.3–96.7%` zero-prompt style adherence. Table 2 confirms identical gains across both Mod 1 (Concise) and Mod 2 (Numbered Steps), `0.0 pp` GSM8K degradation (`g=0.000`), `0.00000000` 36-layer bit-exact detach, and `91.2 tok/s` Pure-Rust + CUDA throughput on RTX 4080.
**Table 1.** Complete 2×2 ablation on WikiText-2 and TWO strictly unseen OOD corpora (Python stdlib source code and scientific prose—never seen by P_λ or g_c).

| Condition (Qwen2.5-3B-Instruct, Top-k=4, Prompt=0, Harness=0) | Zero-Prompt Style (n=30) | WikiText-2 PPL (Δ) | Unseen Python Code PPL (Δ) | Unseen Scientific Prose PPL (Δ) |
| --- | --- | --- | --- | --- |
| Frozen Base P_0 | 0.0% | 11.0637 (0.0000) | 2.5759 (0.0000) | 6.0310 (0.0000) |
| 1. Raw Top-k=4 (No P_λ, No g_c) | 96.7% | 16.292 (+5.2284) | 3.294 (+0.7180) | 9.573 (+3.5425) |
| 2. Woodbury P_λ Only (+P_λ, No g_c) | 93.3% | 11.110 (+0.0464) | 2.602 (+0.0265) | 6.421 (+0.3899) |
| 3. Internal Gate g_c Only (No P_λ, +g_c) | 96.7% | 11.255 (+0.1915) | 2.622 (+0.0460, g=0.202) | 6.108 (+0.0772, g=0.110) |
| **4. Full M1 (Woodbury P_λ + Latched g_c)** | **93.3–96.7%** | **11.065 (+0.0014)** | **2.578 (+0.0019, 378× lower)** | **6.046 (+0.0154, 230× lower)** |


**Table 2.** Multi-module zero-prompt reversible control and Pure-Rust + CUDA sm_89 36-layer end-to-end verification on RTX 4080.

| Module (Qwen2.5-3B-Instruct, 32/36 Layers Frozen) | Zero-Prompt Style | WikiText-2 PPL (Δ) | GSM8K (n=30, gate) | 36-Layer Detach Diff | Pure-Rust+CUDA Speed |
| --- | --- | --- | --- | --- | --- |
| Frozen Base P_0 | 0.0% / 20.0% | 11.0637 (0.0000) | 13.3% (—) | — | 88.6 tok/s (11.29 ms) |
| **Mod 1 (Concise Plain, P_λ + g_c)** | **96.7% (29/30)** | **11.0602 (−0.0035)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97×)** |
| **Mod 2 (Numbered Steps, P_λ + g_c)** | **96.7% (29/30)** | **11.0593 (−0.0044)** | **13.3% (g=0.000)** | **0.00000000** | **91.2 tok/s (0.97×)** |



## 4. Honest Limitations & Conclusion
  **Explicit Limitations**: (1) Although `g_c` generalizes cleanly to raw non-templated questions (`mean_gate = 0.818`, proving it is not a chat-tag detector), the LoRA weights in v0.1 were trained solely on chat-template pairs, so raw non-templated completion style remains `0.0% / 6.7%` until raw-format pairs are included in sleep-replay. (2) All experiments use a single 3B backbone (`Qwen2.5-3B-Instruct`) and `n=30` held-out prompts; multi-family replication (7B–70B) and multi-module simultaneous gating remain future work.

**Conclusion**: Combining Woodbury Soft Ridge projection with prompt-end latched internal representation gating breaks the zero-prompt Expressivity–OOD Pareto wall—achieving 93.3–96.7% Prompt=0, Harness=0 control with `< +0.02 PPL` drift on strictly unseen code and scientific prose, `0.0` bit-exact detachment, and zero latency overhead in Pure-Rust + CUDA.

## References

- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- J. Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*, ICLR 2025.
- A. Zou et al., *Representation Engineering: A Top-Down Approach to AI Transparency*, arXiv:2310.01405, 2023.
- N. Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition (CAA)*, ACL 2024.
- C. Snell et al., *Learning by Distilling Context*, ICLR 2022.
- Altena, *Hierarchical Session Memory, 2-Bit Belief Revision, and the Minimal Layer Depth Law for Reversible Zero-Prompt Personality*, 2026.
