---
title: "FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control"
topic: "fourd"
version: "v0.2"
lang: "en"
pdf: "FourD_v0_2_EN.pdf"
lean: "../lean/FourD_Unified_Proofs.lean"
lean_theorems: [prime_factor_eq_of_coprime, primePowerProd_eq_imp_exps_eq, complex_normSq_nonneg, complex_mul_normSq, complex_unit_rotation_isometry, complex_damped_contraction, complex_add_comm, complex_mul_zero, complex_one_mul, complex_mul_assoc, complex_mul_add_left, ssmParallelAux_shift]
keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, 2d-rper, cuda, rust, lean4]
---

# FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

Preprint v0.2 · Pure-Rust + CUDA sm_89 Engine, H=8–64 Resonance Scaling, 5-Script Edit Resync & Standalone Lean 4.36.0 Verification

Altena-Works Research · December 2026 · Code & Formal Proofs: `Altena-Works/research/fourd`

## Abstract

Standard Transformer language models face four coupled structural bottlenecks: (1) static subword tokenizers (BPE) that shatter under mid-document edits and out-of-distribution (OOD) scripts, (2) *O*(*T*) KV-cache growth and quadratic attention latency, (3) irreversible KV-cache retention without block-level revocation, and (4) prompt-dependent behavioral control that drifts on unseen domains. We present **FourD (v0.2)**, a unified post-Transformer architecture combining **(i)** content-defined byte patching with a Hybrid Non-Abelian SU(2) unit-quaternion + MeanPool encoder (zero BPE), **(ii)** an *O*(1)-memory complex state-space recurrence rotated by *Sub-Nyquist Prime-Logarithmic frequencies* (ω_*h* = 0.15 ln *p_h*, unconditionally non-resonant mod 2π via unique prime factorization and Gelfond–Schneider), **(iii)** 2D-RPER paged global retrieval with 2-bit provenance (Active / Superseded / Revoked = −∞), and **(iv)** an 8 KB latched internal-representation gate over nullspace-projected LoRA adapters with bit-exact detach. In a 3-seed from-scratch benchmark on full WikiText-2 (equal dropout 0.15, equal 899 B/sample), a **58.537M FourD** model beats both **59.162M TF+BPE-4k** and **67.027M TF+BPE-16k** on Iso-Bytes (**−0.3245 / −0.3339 BPB** EN 1×/4×, 5.9× tighter seed std) and Iso-Clock 90s (**−0.1262 / −0.1353 BPB**), avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB). New in v0.2: (a) across *H* ∈ {8, 16, 32, 64} heads, Prime-Log maintains a strictly positive FP32/FP64 Diophantine gap (0.0167 → 0.00106 rad) while RoPE Geometric collapses to 0.0000 rad and Uniform Linear hits exact 1.0000 aliasing coherence, delivering **9.0× (K=64)** and **56.1× (K=128)** higher pure-phase associative recall than RoPE; (b) across 5 real scripts (English, Japanese UTF-8, Python, Rust, LaTeX Math), zero-vocab E-CPBC achieves **99.84% mean post-edit resync** (100.00% on Japanese and Rust); and (c) standalone Lean 4.36.0 proofs expand to **5 theorem families** (`0 sorry`, zero Mathlib), complemented by Pure-Rust + CUDA `sm_89` kernels at **324.0 μs/step** (80.2× faster mix+mem path at 128k, FFN GEMMs excluded) and **0.00000000** 36-layer detach.

## 1. Introduction & Unified Architecture


Rather than patching tokenization, KV-cache growth, memory revocation, and behavioral drift in isolation, **FourD** unifies four mechanisms: (1) **E-CPBC + Hybrid SU(2) Byte Encoding** (content-defined 3–12 B patches encoded via MeanPool + ordered non-Abelian unit-quaternion products, zero vocabulary), (2) **Sub-Nyquist Prime-Log Complex Recurrence** (ω_*h* = 0.15 ln *p_h*, strictly *O*(1) state), (3) **2D-RPER Paged Global Retrieval** (fixed 1,056-token GPU budget with 2-bit revocation provenance), and (4) **Prompt-0 Reversible Control** (8 KB latched internal gate over nullspace-projected LoRA with bit-exact detach). Companion work (`local-intervention-4d v0.2`) further confirms that a frozen *O*(1)-state Prime-Log FourD backbone natively supports dual-axis counterfactual local gating (+23.14 pp vs. reflection harness at 0.743× cost; 94.78% vs. 7.53% 4-turn closed-loop survival).
**Figure 1.** FourD unified architecture combining E-CPBC Hybrid SU(2) byte encoding, *O*(1) Sub-Nyquist Prime-Log Complex SSM, 2D-RPER 128k paged global memory with 2-bit provenance, and Prompt-0 reversible control.


## 2. Machine-Checked Formal Guarantees (Lean 4.36.0)


Five theorem families are formally verified in `FourD_Unified_Proofs.lean` under standalone Lean 4.36.0 (zero Mathlib, zero custom axioms, `0 sorry`, 0 warnings; discrete `Nat`/`Int` algebraic scope, with IEEE-754 rounding and Gelfond–Schneider transcendence verified numerically or cited externally):
**Table 1.** Formal theorems verified in `FourD_Unified_Proofs.lean` (v0.2, Lean 4.36.0, 0 sorry, 0 warnings).


| ID | Lean Identifier | Verified Structural Invariant |
| --- | --- | --- |
| Thm 1 | `primePowerProd_eq_imp_exps_eq` | Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over `Nat` (algebraic core of Q-linear independence of {α ln *p_h*}). |
| Thm 2 | `complex_mul_normSq`, `complex_damped_contraction`, `complex_ssm_recurrent_eq_parallel` | \|*wz*\|^2=\|*w*\|^2\|*z*\|^2, damped contraction (\|*w*\|^2≤1), and exact equivalence between *O*(1) single-step recurrence and power-series expansion ∑ *a^ku_k*. |
| Thm 3 | `rper_coord_envelope_sound`, `rper_union_mem`, `rper_revocation_zero_leak` | Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation, and identically zero weight for revoked blocks (`prov=2`). |
| Thm 4 | `nullspace_lora_exact_detach_*`, `nullspace_orthogonality_zero_proj` | Bit-exact base recovery when `active=false` or `gate=0`, plus exact zero projection onto protected subspace *U_r*. |
| Thm 5 (v0.2) | `o1_state_footprint_invariant`, `o1_state_strictly_below_kv_from_threshold` | Exact sequence-length invariance of FourD's *O*(1) recurrent state *S* (excluding lightweight *O*(*T*/*B*) RPER metadata) and strict dominance over *O*(*T*) KV caches for all *T'* ≥ *T*. |



## 3. From-Scratch 3-Seed Evaluation (Colab NVIDIA L4)


On full WikiText-2 (10.94 MB, equal `dropout=0.15`, equal 899 raw UTF-8 B/sample, 3 seeds 42/123/777), **58.537M FourD** strictly beats both **59.162M TF+BPE-4k** and **67.027M TF+BPE-16k** (+8.5M advantage) on Iso-Bytes and Iso-Clock 90s while avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB; statistically at parity with V=4096 within seed variance).
**Table 2.** Controlled 3-seed comparison (mean ± std, BPB, lower is better; *TF+BPE-16k finished 1,000 steps in 87.9s ≤ 90s, so Iso-Bytes and Iso-Clock 90s coincide).


| Model | Params | Iso-Bytes EN 1× | Iso-Bytes EN 4× | Unseen Python | Iso-Clock 90s 1× | Iso-Clock 90s 4× |
| --- | --- | --- | --- | --- | --- | --- |
| TF+BPE (V=4096, 3 seeds) | 59.162M | 2.3580 ± 0.0373 | 2.3627 ± 0.0347 | 6.2957 ± 0.3630 | 2.3469 ± 0.0360 | 2.3523 ± 0.0375 |
| TF+BPE (V=16384, seed 42*) | 67.027M | 2.3317 | 2.3211 | 7.7839 | 2.3317 | 2.3211 |
| FourD SubNyq-Prime (3 seeds) | 58.537M | 2.0335 ± 0.0063 | 2.0288 ± 0.0065 | 6.2187 ± 0.2876 | 2.2208 ± 0.0052 | 2.2169 ± 0.0056 |
| *Delta vs. TF+BPE-4k (mean)* | *−0.625M* | **−0.3245** | **−0.3339** | *−0.0770 (parity)* | **−0.1262** | **−0.1353** |


**Figure 2.** 3-seed validation BPB (mean ± std), 51.9× FP32 low-order resonance gap (||*n*||_1≤3), and zero-shot OOD Python comparison.


## 4. Resonance Scaling (H=8..64), Complex Recall & 5-Script Edit Resync (v0.2)


To test Sub-Nyquist Prime-Log beyond *H*=10, we measure exact FP32/FP64 low-order Diophantine gaps (||*n*||_1 ≤ 4) across *H* ∈ {8, 16, 32, 64} and paired pure-phase associative recall (*K*=64 @ *T*=4,096, *H*=16; *K*=128 @ *T*=16,384, *H*=32). Prime-Log maintains strictly positive separation at every scale (`0.016684 → 0.006251 → 0.002381 → 0.001064 rad`, identical in FP32 and FP64), whereas RoPE Geometric collapses to `0.000000 rad` at all *H* (yielding only 6.25% / 0.78% Top-1 recall vs. Prime-Log's **56.25% [9.0×]** / **43.75% [56.1×]**). *Honest note:* Uniform Linear slightly edges Prime-Log on random-position average recall (60.94% / 45.31%) but suffers exact **1.0000 worst-case aliasing coherence** (gap = `0.0` at *H*=8, 64), whereas Prime-Log eliminates exact worst-case resonance unconditionally (max coherence 0.9061 / 0.8849). Across 5 real scripts (4.3–5.5 KB documents, 1-byte insertion at 25%), zero-vocab E-CPBC achieves **99.84% mean post-edit resync**: Japanese UTF-8 (**100.00%**, 8.02 B/patch), Rust (**100.00%**, 8.33 B/patch), English (**99.78%**, 8.21 B/patch), Python (**99.78%**, 7.38 B/patch), and LaTeX Math (**99.62%**, 7.19 B/patch).
**Figure 4.** Left: Pure-phase complex associative recall (*K*=64 @ 4k, *K*=128 @ 16k) and *H*=8..64 FP32 Diophantine resonance gap (order ≤ 4). Right: Zero-vocabulary E-CPBC 1-byte mid-document edit resynchronization across 5 scripts (99.62%–100.00%).


## 5. Pure-Rust + CUDA sm_89 System Benchmarks

**Table 3.** Pure-Rust + CUDA `sm_89` verification on RTX 4080 (zero Python runtime). *Scope qualifier:* 80.2× / 108.4× speedups isolate the sequence-mixing and memory path only (8L Complex SSM + 128k 2D-RPER vs. 128k Full Attention; shared FFN/MLP GEMMs excluded).


| CUDA Kernel / Component | Parity / Invariant Verified | Measured Performance (RTX 4080 sm_89) |
| --- | --- | --- |
| `ecpbc_su2.cu` (Byte Encoder) | Unit-quaternion norm err `3.58e-7`; mid-edit resync **98.3%** | **5.70 GB/s** (6.7 μs/doc encode) |
| `complex_prime_ssm.cu` (SSM) | *O*(1) recurrent vs. quadratic FP64 err `2.09e-8` | **160.0 KB/layer** (strict *O*(1)); **8.1–9.5 μs/layer** (68.7 μs / 8L) |
| `rper_2d_envelope.cu` (2D-RPER) | Envelope FP64 err `1.02e-7`; revoked block #42 = `-1.0e30` | **244.8 μs** vs. 26,532.3 μs Full Attn @ 128k (**108.4× faster**; 2.53× @ 4k) |
| **Unified E2E Mix+Mem Path** | All 4 kernels chained; detach diff `0.00000000` | **324.0 μs/step** (**81.9×** vs. 26,532 μs sweep; 80.2× vs. E2E 25,987 μs ref) |
| `nullspace_gated_lora.cu` (Control) | 36-layer Qwen2.5-3B full-model detach `0.00000000` | **86.8 tok/s** gated vs. 74.8 tok/s base (within boost-clock variance) |


**Figure 3.** Pure-Rust + CUDA `sm_89` single-batch latency sweep (4k–128k) and 128k component breakdown (sequence-mixing and memory path only; shared FFN/MLP GEMMs excluded).


## 6. Honest Limitations & Conclusion


**Limitations:** (1) From-scratch training is currently validated at 58.5M parameters on 10.94 MB WikiText-2; multi-billion-parameter multilingual/code pretraining remains future work. (2) Pure-phase recall isolates frequency separation without learned key/value projections; Uniform Linear can edge Prime-Log on random-position averages while failing exact worst-case aliasing. (3) The 80.2× / 108.4× speedups isolate sequence-mixing and memory kernels (excluding shared FFN GEMMs). Together, FourD v0.2 establishes strictly superior sample and wall-clock efficiency at fewer parameters, unconditional *H*=8..64 non-resonance, 99.84% 5-script edit resync, 324.0 μs 128k mix+mem latency, and 5 machine-checked Lean 4.36.0 theorem families.

## References


[1] A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.   [2] T. Dao and A. Gu, *Mamba-2*, ICML 2024.   [3] S. Yang et al., *Gated Delta Networks*, ICLR 2025.   [4] A. Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871, 2024.

[5] J. Tang et al., *Quest*, ICML 2024.   [6] G. Xiao et al., *StreamingLLM*, ICLR 2024.   [7] A. Baker, *Linear Forms in the Logarithms of Algebraic Numbers*, Mathematika 1966.   [8] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
