---
title: "Revocable Paged-Exact Residual (RPER)"
topic: "rper"
version: "v0.3"
lang: "en"
pdf: "RPER_v0_3_en.pdf"
lean: "../lean/RPER_Proofs.lean"
lean_theorems: [coord_envelope_le, minmax_envelope_sound, minmax_envelope_block_upper_bound, no_valid_archive_within_window, rper_exact_non_degradation_within_window, revocation_zero_leakage, revocation_locality, revocation_exact_restoration, stabilized_lora_zero_init_B_identity, stabilized_lora_zero_init_alpha_identity, stabilized_lora_exact_revocation, rper_archive_strict_causality, rper_valid_archive_block_strict_causality]
keywords: [rper, 2d-paged-retrieval, envelope-pruning, kv-cache, provenance, revocation, lean4]
---

# Revocable Paged-Exact Residual (RPER)

Training-Free Sub-Quadratic Long-Context Attention with 1-Bit Memory Revocation

Preprint v0.3 · December 2026 · Concept DOI: 10.5281/zenodo.25142881 · Standalone Lean 4.36.0 Proofs

ABSTRACT

Standard Transformers suffer from quadratic attention latency and linear KV-cache VRAM growth, while sliding-window and recurrent models lose out-of-window exact recall and entangle past facts irreversibly inside fixed states. Building on prior work (DOI: 10.5281/zenodo.25126887 ) showing that output-level exclusion alone cannot undo memory entanglement, we introduce Revocable Paged-Exact Residual (RPER), a training-free architectural wrapper applicable to both 3:1 linear-recurrent hybrids and pure Transformers across model families. RPER caps GPU KV cache to O(1) (local window W=512 + Pinned Block 0 attention sinks), archives cold pre-RoPE-applied KV blocks (B=32) to pinned host RAM, routes Top-k blocks per KV head via an exact GPU Min/Max Key Envelope upper bound integrated through a Joint Softmax, and enforces single-pass (N=1) 1-bit internal memory revocation by masking revoked block scores to −∞. Across four frozen backbones spanning both Qwen and Llama families ( Qwen3.5-0.8B , Qwen2.5-3B-Instruct , Qwen3.5-4B , SmolLM2-135M ), RPER achieves: (1) exact zero-training non-degradation at T=512 (ΔPPL = +0.0000) and massive T=1536 WikiText-2 PPL recovery (−74.36 on Llama-architecture SmolLM2-135M , −31.21 on 36-layer Pure Transformer 3B, −5.10 on Hybrid 0.8B, −2.30 on Hybrid 4B); (2) O(1) GPU KV-cache scaling (+47.2 MB total GPU growth including O(T/B) envelope metadata across 64× length 2k→128k vs. +2,496 MB for Full Attention, a 53× reduction) with a 64k throughput crossover reaching 39.2× speedup at T=131,072 (34.7× mean across an n=10 depth sweep, 70.0% S-NIAH across 5%–92% depth); (3) 100.0% S-NIAH at 4k/8k/16k, 100.0% natural Wikipedia prose QA (T=4k, n=12), and 0.0% leak / 100.0% locality / 100.0% restoration on 36-layer Pure Transformer (Per-KV-Head k=16); (4) zero-extra-parameter from-scratch 3-seed non-degradation (−0.214 BPC vs. Transformer); (5) in a strict equal-KV-budget (1,056 tok/head) 4-way head- to-head on 3B Pure Transformer, RPER outperforms Quest-Shared by +100.0 pp at 16k (100% vs. 0%), beats StreamingLLM (0%), and matches InfLLM-Mean on S-NIAH (100%) and speed while improving T=1536 PPL (−0.031) and uniquely adding worst- case Min/Max soundness and native 1-bit revocation; and (6) an orthogonal bit-exact reversible adapter check ( max|logit_diff|=0.0 ). All five structural invariants are machine-checked in Lean 4.36.0 with zero sorry and zero Mathlib dependencies.

## 1. Introduction & Architectural Positioning

Deploying long-context language models on single-GPU hardware faces a three-way tension between (i) asymptotic memory and compute cost, (ii) exact long-range recall, and (iii) reversible memory control. Prior work on output-level exclusion (DOI: 10.5281/zenodo.25126887 ), we proved that output-level subtractive filtering cannot remove history entanglement once facts enter internal model state, and that rejection-sampling cost scales exponentially with constraint information.

This paper resolves that bottleneck directly inside the attention mechanism via Revocable Paged-Exact Residual (RPER). RPER wraps existing attention layers across both 3:1 Gated DeltaNet hybrids and pure Transformers (Qwen and Llama families) with zero training steps. RPER is orthogonal to hierarchical chunking (e.g., PHOTON) and combines constant-VRAM working state, lossless CPU-paged exact-RoPE archiving, single-pass 1-bit memory revocation, and reversible low-rank adaptation.

Figure 1. Overview of the Revocable Paged-Exact Residual (RPER) architecture. Panel 01 caps GPU KV state to O(1) (local window W=512 + Pinned Block 0 sinks). Panel 02 offloads cold exact-RoPE KV blocks to pinned host RAM, routes Top-k blocks via a GPU Min/Max Key Envelope (Theorem 1), and applies a 1-bit reversible block mask (Theorem 3) in a single pass. Panel 03 illustrates optional orthogonal bit-exact reversible low-rank modules (Theorem 4).

## 2. Architecture & Formal Guarantees

### 2.1 Joint-Softmax Paged Attention with Original RoPE & Per-KV-Head Envelope Routing

Consider any causal attention layer with local window W=512 and archive block size B=32. Completed blocks of exact pre-RoPE- applied (Kb, Vb) are archived off-GPU into pinned CPU host memory, while Block 0 remains permanently pinned on GPU as

attention sinks (Xiao et al., 2024). On GPU, each archived block stores only its per-KV-head extrema (kmin,b, kmax,b) ∈ ℝHkv×d (~2

KB/block). For query qt, we compute the exact coordinate-wise upper bound on maxj∈b ⟨qt, kj⟩ via two matrix products:

score(qt, b) = Σd max(qt,d · kmin,b,d, qt,d · kmax,b,d) = ⟨ReLU(qt), kmax,b⟩ + ⟨−ReLU(−qt), kmin,b⟩

Selecting Top-k blocks independently per KV head prevents high-norm non-retrieval heads from evicting retrieval-head targets in multi-head backbones. Fetched blocks are fused with the local window and Pinned Block 0 via a single Joint Softmax, preserving native 1.0× logit scale and intra-block induction offsets with zero learned parameters.

### 2.2 Single-Pass 1-Bit Reversible Block Mask & Lean 4.36.0 Verification

Each archived block b carries a 1-bit predicate active(b) ⇔ (b ∈ added) ∧ (b ∉ revoked) in RevocationState . Revoking block b masks its routing score to −∞ before Top-k selection, guaranteeing zero attention mass in N=1 pass without affecting unrevoked blocks or weights (omitting restoreBlock yields a monotonic 2P-Set). All five core invariants are machine-checked in standalone Lean 4.36.0 ( RPER_4D_Proofs.lean , 535 lines, zero Mathlib, zero sorry , zero custom axioms; Table 5).

Table 5: Standalone Lean 4.36.0 Formal Structural Guarantees (`RPER_4D_Proofs.lean`, 535 lines, exit code 0).

Lean 4.36.0 Theorem (`RPER4D`) Formal Property Proven (`0 sorry`, `0 custom axioms`, Zero Mathlib) Empirical Witness

Thm 1: `minmax_envelope_block_upper_bound` ∀ k ∈ B, ⟨q, k⟩ ≤ Σ_d max(q_d·k_min[d], q_d·k_max[d]) over any LinearOrderedCommRing

100% S-NIAH up to 128k & 16k Pure TF

Thm 2: `rper_exact_non_degradation_within_window` For T ≤ W, valid archive set is empty and Joint Softmax ≡ Local Window Attention

ΔPPL = +0.0000 on all 4 models

Thm 3: `revocation_{zero_leakage,locality,exact_restoration}`

1-bit `RevocationState`: revoked weight = 0, unrevoked invariant, unmasking restores exact state

0.0% leak, 100.0% locality, 100% restore

Thm 4: `stabilized_lora_{zero_init_*,exact_revocation}` Zero-init (B=0 or α=0) and detach (`active=false`) yield W_eff(x) = W_0(x)

max|logit_diff| = 0.00000000

Thm 5: `rper_valid_archive_block_strict_causality` Every token j in any eligible archived block b satisfies strict causality j < t Zero future leakage

## 3. Empirical Evaluation

All GPU experiments ran on a single NVIDIA RTX 4080 (16 GB VRAM, bfloat16 , greedy decoding).

### 3.1 Cross-Family Training-Free Non-Degradation & PPL Recovery (Qwen + Llama)

Table 1 evaluates WikiText-2 test perplexity across four frozen backbones spanning both Qwen (Hybrid 0.8B, Pure Transformer 3B, Hybrid 4B) and Llama ( SmolLM2-135M , 30-layer Pure Transformer) architectures. At T=512, RPER matches the local-window baseline with exact ΔPPL = +0.0000 across all four models (Theorem 2). At T=1536, RPER recovers virtually the entire truncation loss — notably −74.36 PPL on Llama-architecture SmolLM2-135M (92.15 → 17.79 vs. Full 17.45) and −31.21 PPL on 36- layer Qwen2.5-3B-Instruct (41.21 → 10.00 vs. Full 9.56) — while slashing VRAM growth by 24×–36×.

Table 1: Training-Free Cross-Family WikiText-2 PPL Recovery & GPU VRAM Growth across 4 Frozen Backbones (Qwen + Llama families, 0 steps).

Model (Family & Architecture) T=512 W512

T=512 RPER

Δ (T=512)

T=1536 W512 T=1536 RPER T=1536 Full VRAM Δ (RPER / Full)

Qwen3.5-0.8B (Qwen · 3:1 Hybrid, 6 Attn) 23.5743 23.5743 +0.0000 26.4019 21.2976 (-5.10) 20.0072 +5.2 / +166.5 MB (32×, 2k→16k)

Qwen2.5-3B-Instruct (Qwen · Pure TF, 36 Attn) 11.1793 11.1793 +0.0000 41.2128 10.0015 (-31.21) 9.5621 +15.7 / +516.4 MB (33×, 2k→16k)

Qwen3.5-4B (Qwen · 3:1 Hybrid, 8 Attn) 12.3743 12.3743 +0.0000 14.5805 12.2780 (-2.30) 11.7387 +14.0 / +510.6 MB (36×, 2k→16k)

SmolLM2-135M (Llama · Pure TF, 30 Attn) 22.2327 22.2327 +0.0000 92.1518 17.7948 (-74.36) 17.4506 +5.8 / +139.3 MB (24×, 2k→8k)

### 3.2 Head-to-Head 2k → 128k Scaling, 39.2× Crossover & Depth-Swept n=10 Confirmation

Table 2 and Figure 2 compare RPER v2.1 against Full Attention and Window-512 on frozen Qwen3.5-0.8B from 2k to 128k tokens. Across 64× sequence growth, RPER's GPU VRAM increases by only +47.2 MB vs. +2,496.2 MB for Full Attention (53× reduction). RPER crosses over Full Attention at 64k and reaches 39.2× speedup at 128k (6,204.4 vs. 158.2 tok/s; 100.0% S- NIAH at fixed depth). Across an expanded n=10 depth sweep spanning 5%–92% of the 128k stream, RPER maintains flat 2,014.9 MB peak VRAM, 5,494.4 tok/s mean throughput (34.7× speedup), and 70.0% S-NIAH (vs. 0.0% for Window-512).

Table 2: Head-to-Head Scaling & 128k Crossover on Frozen Qwen3.5-0.8B (RTX 4080, 0 training steps). *Stage 1 n=12; †Full Attn not run in Stage 1; bottom row sweeps 10 needle depths (5%–92%).

Length T RPER S- NIAH

W512 S- NIAH

Full S- NIAH RPER Peak VRAM Full Peak VRAM RPER tok/s

Full tok/s Speedup

2,048 100.0%* 0.0% —† 1,967.7 MB 1,974.4 MB 3,651.3 4,318.4 0.85×

4,096 100.0% 0.0% 100.0% 1,968.4 MB 1,997.9 MB 5,198.3 6,389.4 0.81×

8,192 100.0% 0.0% 100.0% 1,969.9 MB 2,044.9 MB 6,316.5 7,589.5 0.83×

16,384 100.0% 0.0% 100.0% 1,972.9 MB 2,140.9 MB 6,937.2 8,829.8 0.79×

32,768 100.0% 0.0% 100.0% 1,978.9 MB 2,406.6 MB 7,338.7 8,602.0 0.85×

65,536 75.0% 0.0% 100.0% 1,990.9 MB 3,094.6 MB 7,062.3 6,990.4 1.01×

131,072 (fixed) 100.0% (n=2) 0.0% 100.0% 2,014.9 MB (+47.2)

4,470.6 MB (+2,496) 6,204.4 158.2 39.2×

131,072 (depth 5–

70.0%

92%)

(n=10) 0.0% — 2,014.9 MB (flat) 4,470.6 MB 5,494.4 158.2 34.7×

Figure 2. (01) Peak GPU VRAM from T=2k to T=128k on Qwen3.5-0.8B (+47.2 MB vs. +2,496 MB). (02) Throughput crossover at 64k reaching

39.2× at 128k. (03) Zero-training T=1536 WikiText-2 PPL recovery across Qwen backbones (extended to Llama-architecture SmolLM2-135M in Table 1).

### 3.3 Per-KV-Head k-Budget Scaling, Natural Wikipedia Prose QA & 1-Bit Revocation

Table 3 resolves the multi-head bottleneck on 36-layer Pure Transformer ( Qwen2.5-3B-Instruct ): whereas Shared-Head routing collapses to 0.0% at 8k–16k, Per-KV-Head routing lifts 4k to 100.0% at k=8 and achieves 100.0% S-NIAH across 4k, 8k, AND 16k plus 100.0% active / 0.0% revoked leak / 100.0% unrevoked locality / 100.0% exact restoration at k=16 (with VRAM growth still capped at +13.9 MB across 4k→16k). Beyond synthetic distractors, on T=4k natural Wikipedia prose long- document QA (n=12 real WikiText-2 articles), RPER achieves 100.0% accuracy on BOTH Qwen3.5-0.8B and Qwen2.5-3B-

Instruct — matching Full Attention (100.0%) where Window-512 scores 0.0%.

Table 3: Shared-Head vs. Per-KV-Head Routing & k-Budget Ablation, Natural Wikipedia Long-Document QA (T=4k, n=12; Full Attn = 100.0%), and Single-Pass 1-Bit Revocation (T=4k). *0.8B Stage 1/1B.

Model Routing Mode & Budget k

4k S- NIAH

8k S- NIAH

16k S- NIAH

Natural Wiki QA (4k, n=12)

Revoked A Leak

Unrevoked B Loc. Restored A

Qwen3.5-0.8B Shared-Head (k=4)* 100.0% 100.0% 100.0% 100.0% (W512: 0%) 0.0% 100.0% 100.0%

Qwen3.5-4B Shared-Head (k=4, n=6) 0.0% 0.0% 0.0% — 0.0% 16.7% 0.0%

Qwen3.5-4B Per-KV-Head (k=8, n=6) 66.7% 66.7% 100.0% — 0.0% 100.0% 50.0% (rel 100%)

Qwen2.5-3B (Pure)

Shared-Head (k=8, n=6) 33.3% 0.0% 0.0% — 0.0% 100.0% 66.7%

Qwen2.5-3B (Pure)

Per-KV-Head (k=8, n=6) 100.0% 50.0% 50.0% — 0.0% 100.0% 83.3% (rel 100%)

Qwen2.5-3B (Pure)

Per-KV-Head (k=16, n=6) 100.0% 100.0% 100.0% 100.0% (W512: 0%) 0.0% 100.0% 100.0%

Figure 3. (01) Single-pass 1-bit internal revocation on Qwen3.5-0.8B (T=4k, n=10): 0.0% leak, 100.0% locality, 100.0% exact restoration. (02)

From-scratch 3-seed 4-arm BPC comparison (15.49M params, uniform 10% warmup, +0 extra parameters for RPER Hybrid).

### 3.4 Strict Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head

To isolate routing design from KV budget, Table 3B benchmarks four zero-training streaming methods on frozen Qwen2.5-3B-

Instruct under an identical 1,056-token/head GPU KV cap: StreamingLLM (Sink=32 + W=1024), Quest-Shared (Min/Max shared across heads), InfLLM-Mean (Xiao et al., 2024; mean-key shared), and RPER Per-KV-Head . Three results stand out: (1)

StreamingLLM achieves the lowest local T=1536 PPL (5.8483, as W=1024 covers 67% of the stream directly) but fails all out-of- window retrieval (0.0% at 4k–16k). (2) Quest-Shared collapses from 66.7% (4k) to 33.3% (8k) to 0.0% (16k), proving that independent Per-KV-Head selection is strictly necessary to preserve Min/Max envelope recall (+100.0 pp at 16k). (3) While

InfLLM-Mean ties RPER on single-needle S-NIAH (100.0%) and 16k throughput (2,417 vs. 2,414 tok/s), RPER Per-KV-Head achieves −0.031 better T=1536 PPL (5.9324 vs. 5.9634) while uniquely providing worst-case Min/Max envelope soundness (Theorem 1) and native single-pass 1-bit exact revocation (0.0% leak / 100.0% locality / 100.0% restoration; Theorem 3) at zero extra memory or speed cost.

Table 3B (v0.3): Strict Equal-KV-Budget (1,056 tok/head) 4-Way Head-to-Head on Frozen Qwen2.5-3B-Instruct (n=6 identical prompts/T).

†Continuous 1,536-tok streaming WikiText-2 prefix (distinct from Table 1's multi-span split).

T=1536

Method (Exact 1,056-tok GPU KV Budget)

4k S- NIAH

8k S- NIAH

16k S- NIAH 16k Speed (VRAM) 1-Bit Revocation

PPL†

StreamingLLM (Sink=32 + W=1024) 5.8483 0.0% 0.0% 0.0% 8,144 tok/s (6.26 GB) No

Quest-Shared (W=512 + Top-16×32 Min/Max Shared) 5.9275 66.7% 33.3% 0.0% 2,422 tok/s (6.30 GB) Undefined

InfLLM-Mean (W=512 + Top-16×32 Mean- Key Shared) 5.9634 100.0% 100.0% 100.0% 2,417 tok/s (6.30 GB) Undefined

RPER Per-KV-Head (W=512 + Top-16×32 Min/Max) 5.9324 100.0% 100.0% 100.0% 2,414 tok/s (6.30 GB)

0% leak / 100% loc / 100% rest

| StreamingLLM |  |
| --- | --- |
|  | RPER Per-KV-Head |

## 4. From-Scratch 3-Seed Controlled Comparison

Across 3 random seeds (42, 123, 2026; 15.49M params, 1,000 steps, uniform 10% linear warmup on lossless UTF-8 WikiText-2), RPER Hybrid (+0 extra parameters vs. Hybrid 3:1) achieves 2.2764 ± 0.0535 BPC256 and 2.2696 ± 0.0529 BPC512, beating Pure Transformer by −0.2141 BPC512 on every seed and matching/slightly beating Full-Attention 3:1 Hybrid (2.2755; Table 4, Figure 3 Panel 02).

Table 4: Stage 3 From-Scratch 3-Seed (42, 123, 2026) 4-Arm Controlled Comparison on Lossless UTF-8 WikiText-2 (1,000 steps).

Architecture (15.49M, 10% Warmup) Params Extra Params BPC256 (3-Seed Mean ± SD)

BPC512 (2× Extrap. Mean ± SD) vs. Transformer

Transformer (Full RoPE Attn) 15,465,856 — 2.4485 ± 0.0284 2.4837 ± 0.0274 Baseline

Hybrid 3:1 (Full Attn) 15,488,932 +0.15% 2.2799 ± 0.0648 2.2755 ± 0.0631 -0.2082 BPC512

Hybrid 3:1 SW (Equal Memory W=128) 15,488,932 +0.15% 2.2728 ± 0.0558 2.2643 ± 0.0559 -0.2194 BPC512

RPER Hybrid (W=128 + Envelope) 15,488,932 +0.00% vs Hybrid 2.2764 ± 0.0535 2.2696 ± 0.0529 -0.2141 BPC512

## 5. Orthogonal Reversible Modular Adaptation (Stage 2)

Attaching a detached, Frobenius-stabilized zero-init rank-8 LoRA (Theorem 4) trained via Verified-STaR (Zelikman et al., 2022; 76/80 verified GSM8K traces) to Qwen2.5-3B-Instruct yields 62.0% → 64.0% on GSM8K test (n=50; Pass@8 = 88.0%; exact McNemar b=6, c=5, p=1.0 — non-significant at 80 train problems) with OOD WikiText-2 PPL Δ = +0.0523. With the adapter active, RPER's T=4k 1-bit revocation retains 0.0% revoked-fact leakage (75.0% active Fact A; note that unrevoked Fact B scored 0.0% under the verbose n=4 Q&A prompt vs. 100.0% in Table 3's completion protocol), and setting active=False restores base logits to bit-exact equality ( max|logit_diff| = 0.00000000 ).

## 6. Related Work & Honest Limitations

Related Work. RPER's Min/Max Key Envelope builds on Quest (Tang et al., 2024) and Attention Sinks (Xiao et al., 2024). Unlike lossy KV eviction (H2O, Zhang et al., 2023) or compressive states (Infini-attention, Munkhdalai et al., 2024; Titans, Behrouz et al., 2025), RPER retains lossless host-RAM pages for Joint-Softmax retrieval with 1-bit revocation and Lean 4 proofs. Particularly complementary is MES-MoE (Zenodo:25129971, 2026), which resolves destructive interference inside from-scratch O(1) working memory via heterogeneous NoPE slot banks and orthogonal Householder tensor-product experts (83k tok/s at 128k in custom Rust+CUDA): whereas MES-MoE optimizes fast compressed working memory from scratch, RPER provides training-free lossless episodic archiving and 1-bit revocation on frozen backbones (including GDN/Mamba-2 hybrids; Yang et al., 2024; Dao & Gu, 2024).

Honest Limitations: (1) 128k Mid-Depth Recall & Flat O(T/B) Indexing: In our n=10 128k depth sweep at k=4, S-NIAH is 70.0% (3 mid-depth misses), confirming that flat O(T/B) envelope scanning saturates at ultra-long horizons and motivates hierarchical session- level indexing in future work. (2) From-Scratch Out-of-Window Recall: Stage 3's 1,000-step byte-level run left T=512 synthetic recall unconverged (0–3%) across all four arms including Full Transformer. (3) Kernel Implementation: Windows PyTorch fallback kernels were used for GDN layers; fused Triton/CUDA envelope kernels remain engineering future work. (4) Stage 2 Statistical Power: Stage 2 demonstrates bit-exact orthogonality rather than significant reasoning gains (McNemar p=1.0).

## 7. Conclusion

We presented Revocable Paged-Exact Residual (RPER), upgrading four frozen Qwen and Llama backbones with zero training into O(1)-GPU-KV, 128k-capable architectures achieving 39.2× speedup at 128k, 100.0% natural Wikipedia long-doc QA, 100.0% 4k–16k S-NIAH on a 36-layer Pure Transformer, and 0.0%-leakage 1-bit revocation, backed by Lean 4.36.0 proofs. Together, single-pass 1-bit error quarantine (Theorem 3) and bit-exact adapter rollback (Theorem 4) establish the structural safety foundation required for 2D hierarchical long-term consolidation (Paper 3) and non-collapsing closed-loop recursive self- improvement ( Input_n + Output_{n-1} → Output_n , Paper 4).

## References

1. Tang, J., Zhao, Y., Zhu, K., Xiao, G., Kasikci, B., & Han, S. (2024). Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. ICML 2024.

2. Xiao, C., Zhang, P., Han, X., Xiao, G., Lin, Y., Zhang, Z., Liu, Z., & Sun, M. (2024). InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory. NeurIPS 2024.

3. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. ICLR 2024.

4. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule. arXiv:2412.06464.

5. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2). ICML 2024.

6. Zhang, Z., et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 2023.

7. Munkhdalai, T., Faruqui, M., & Gopal, S. (2024). Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention. arXiv:2404.07143.

8. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to Memorize at Test Time. arXiv:2501.00663.

9. Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022). STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022.

10. MES-MoE Authors (2026). MES-MoE: Orthogonal Division of Labor Between Episodic Slot Banks and Householder Tensor-Product States in Constant-Memory Language Models. Zenodo:25129971.

11. Companion Premise Paper (2026). Do Language Models Dream of Negative Space? Capacity, Reversibility, and Verification Limits of Identity Formation through Output Exclusion. Zenodo, DOI: 10.5281/zenodo.25126887.
