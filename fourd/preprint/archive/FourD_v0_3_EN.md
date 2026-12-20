---
title: "FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control"
topic: "fourd"
version: "v0.3"
lang: "en"
pdf: "FourD_v0_3_EN.pdf"
lean: "../lean/FourD_Unified_Proofs.lean"
lean_theorems: [prime_factor_eq_of_coprime, primePowerProd_eq_imp_exps_eq, complex_normSq_nonneg, complex_mul_normSq, complex_unit_rotation_isometry, complex_damped_contraction, complex_add_comm, complex_mul_zero, complex_one_mul, complex_mul_assoc, complex_mul_add_left, ssmParallelAux_shift, complex_ssm_recurrent_eq_parallel, rper_coord_envelope_sound, rper_union_mem, rper_revocation_zero_leak, nullspace_lora_exact_detach_inactive, nullspace_lora_exact_detach_zero_gate, dotInt_scale_right, nullspace_orthogonality_zero_proj, o1_state_footprint_invariant, o1_state_strictly_below_kv_from_threshold, complex_add_normSq_le_two_sum, complex_stateflow_damped_bound]
keywords: [fourd, tokenizer-free, o1-state, prime-log, complex-ssm, complex-wy-spec, gauge-manifold, stateflow, 2d-rper, cuda, rust, lean4]
---

# FourD: A Tokenizer-Free, O(1)-State Post-Transformer with Sub-Nyquist Prime-Log Complex Recurrence, 2D Paged Retrieval, and Zero-Prompt Reversible Control

Preprint v0.3 · Pure-Rust + CUDA sm_89 Engine, Lossless Complex-WY-Spec, Gauge-Manifold G=4, H=8–64 Resonance & Lean 4.36.0 (6 Theorems)

Altena-Works Research · December 2026 · Code & Formal Proofs: `Altena-Works/research/fourd`

## Abstract

We present **FourD (v0.3)**, a unified tokenizer-free, *O*(1)-state post-Transformer combining **(i)** E-CPBC + Hybrid Non-Abelian SU(2) byte patching (zero BPE), **(ii)** Sub-Nyquist Prime-Log complex recurrence (ω_*h* = 0.15 ln *p_h*, unconditionally non-resonant mod 2π via unique prime factorization and Gelfond–Schneider), **(iii)** 2D-RPER paged global retrieval with 2-bit provenance, and **(iv)** Prompt-0 latched nullspace-LoRA control with bit-exact detach. In 3-seed from-scratch training on WikiText-2 (equal dropout 0.15, equal 899 B/sample), **58.537M FourD** beats both **59.162M TF+BPE-4k** and **67.027M TF+BPE-16k** on Iso-Bytes (**−0.3245 / −0.3339 BPB** EN 1×/4×) and Iso-Clock 90s (**−0.1262 / −0.1353 BPB**), avoiding V=16384's OOD Python collapse (6.22 vs. 7.78 BPB). Across *H*∈{8,16,32,64}, Prime-Log keeps strictly positive FP32/FP64 Diophantine gaps (0.0167→0.00106 rad), yielding **9.0× (K=64)** and **56.1× (K=128)** higher pure-phase recall than RoPE Geometric, and **99.84%** mean 5-script E-CPBC edit resync. **New in v0.3 (Pure-Rust CPU-only, zero GPU):** (a) lossless 4-token **Complex-WY-Spec** self-draft verification achieves **0.000e0 FP64 max diff** (0 argmax mismatches), **4.0× weight-read amortization**, and **1.99× CPU speedup** (363.84→182.77 μs); (b) **Gauge-Manifold (*G*=4)** across 16 layers achieves **3.16× weight compression** (16.00→5.06 MB) with strictly constant *O*(1) Prime-Log step latency (1.777→1.769 μs across 1k–128k, **0 B** state growth); (c) explicit Y-axis storage trade-off analysis (RPER K/V offload vs. source-text recompute); and (d) standalone Lean 4.36.0 proofs expand to **6 theorem families** (adding strictly causal inter-layer `StateFlow` energy bounds, `0 sorry`, zero Mathlib), alongside RTX 4080 Pure-Rust + CUDA `sm_89` kernels at **324.0 μs/step** (80.2× mix+mem speedup at 128k, FFN GEMMs excluded).

## 1. Unified Architecture & Machine-Checked Guarantees (Lean 4.36.0)


FourD unifies E-CPBC Hybrid SU(2) byte encoding, *O*(1) Sub-Nyquist Prime-Log Complex SSM (ω_*h* = 0.15 ln *p_h*), 2D-RPER 2-bit-provenance paged memory, and Prompt-0 reversible control. Companion work (`local-intervention-4d v0.3`) confirms that a frozen *O*(1)-state Prime-Log FourD backbone natively supports counterfactual local gating (+23.14 pp vs. reflection harness at 0.743× cost; 94.78% vs. 7.53% 4-turn closed-loop survival; 0.00% cross-persona misapplication). Six theorem families are machine-checked in `FourD_Unified_Proofs.lean` (standalone Lean 4.36.0, zero Mathlib, `0 sorry`, 0 warnings; discrete `Nat`/`Int` algebraic scope):
**Table 1.** Formal theorems verified in `FourD_Unified_Proofs.lean` (v0.3, 6 theorem families, 0 sorry).


| ID | Lean Identifier | Verified Structural Invariant |
| --- | --- | --- |
| Thm 1 | `primePowerProd_eq_imp_exps_eq` | Arbitrary finite-list multiplicative independence of pairwise-coprime prime powers over `Nat` (algebraic core of Q-linear independence of {α ln *p_h*}). |
| Thm 2 | `complex_mul_normSq`, `complex_damped_contraction`, `complex_ssm_recurrent_eq_parallel` | \|*wz*\|^2=\|*w*\|^2\|*z*\|^2, damped contraction (\|*w*\|^2≤1), and exact equivalence between *O*(1) recurrence and power-series expansion ∑ *a^ku_k*. |
| Thm 3 | `rper_coord_envelope_sound`, `rper_union_mem`, `rper_revocation_zero_leak` | Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation, and identically zero weight for revoked blocks (`prov=2`). |
| Thm 4 | `nullspace_lora_exact_detach_*`, `nullspace_orthogonality_zero_proj` | Bit-exact base recovery when `active=false` or `gate=0`, plus exact zero projection onto protected subspace *U_r*. |
| Thm 5 | `o1_state_footprint_invariant`, `o1_state_strictly_below_kv_from_threshold` | Exact sequence-length invariance of FourD's *O*(1) recurrent state *S* (excluding lightweight *O*(*T*/*B*) RPER metadata) and strict dominance over *O*(*T*) KV caches. |
| Thm 6 (v0.3) | `complex_add_normSq_le_two_sum`, `complex_stateflow_damped_bound` | Strictly causal 1-pass inter-layer `StateFlow` transport *S̃* = *w S*_curr + *g S*_prev (\|*w*\|^2, \|*g*\|^2 ≤ 1) obeys \|*S̃*\|^2 ≤ 2\|*S*_curr\|^2 + 2\|*S*_prev\|^2 unconditionally. |



## 2. 3-Seed Training (Colab L4), Resonance Scaling & 5-Script Resync

**Table 2.** Controlled 3-seed WikiText-2 comparison (mean ± std, BPB, lower is better; *TF+BPE-16k finished 1,000 steps in 87.9s ≤ 90s, so Iso-Bytes and Iso-Clock 90s coincide).


| Model | Params | Iso-Bytes EN 1× | Iso-Bytes EN 4× | Unseen Python | Iso-Clock 90s 1× | Iso-Clock 90s 4× |
| --- | --- | --- | --- | --- | --- | --- |
| TF+BPE (V=4096, 3 seeds) | 59.162M | 2.3580 ± 0.0373 | 2.3627 ± 0.0347 | 6.2957 ± 0.3630 | 2.3469 ± 0.0360 | 2.3523 ± 0.0375 |
| TF+BPE (V=16384, seed 42*) | 67.027M | 2.3317 | 2.3211 | 7.7839 | 2.3317 | 2.3211 |
| FourD SubNyq-Prime (3 seeds) | 58.537M | 2.0335 ± 0.0063 | 2.0288 ± 0.0065 | 6.2187 ± 0.2876 | 2.2208 ± 0.0052 | 2.2169 ± 0.0056 |
| *Delta vs. TF+BPE-4k (mean)* | *−0.625M* | **−0.3245** | **−0.3339** | *−0.0770 (parity)* | **−0.1262** | **−0.1353** |



Across *H*∈{8,16,32,64}, Prime-Log maintains strictly positive FP32/FP64 Diophantine gaps (`0.016684 → 0.006251 → 0.002381 → 0.001064 rad`), achieving **56.25% (9.0×)** / **43.75% (56.1×)** Top-1 pure-phase recall vs. RoPE Geometric (6.25% / 0.78%; Uniform Linear slightly edges average recall at 60.94%/45.31% while suffering exact **1.0000** worst-case aliasing coherence). Zero-vocab E-CPBC achieves **99.84% mean 1-byte mid-edit resync** across 5 scripts (Japanese UTF-8 **100.00%**, Rust **100.00%**, English 99.78%, Python 99.78%, LaTeX Math 99.62%).
**Figure 1.** Left: Pure-phase complex associative recall (*K*=64@4k, *K*=128@16k) and *H*=8..64 FP32 Diophantine gap. Right: Zero-vocab E-CPBC 5-script 1-byte mid-edit resync (99.62%–100.00%).


## 3. Pure-Rust CPU Efficiency: Complex-WY-Spec, Gauge-Manifold & Y-Axis Trade-Off (v0.3)


Compiled with `rustc -O` (zero external crates, zero GPU, `bench_fourd_v03_cpu.rs`): (1) **Lossless Complex-WY-Spec (4-Token Verification)** amortizes each weight-matrix row read across 4 draft tokens inside the *O*(1) Prime-Log recurrence without KV truncation, achieving **`0.000e0` FP64 max diff**, **0 argmax mismatches**, **4.0× weight-read amortization**, and **1.99× CPU speedup** (363.84 μs → 182.77 μs). (2) **Gauge-Manifold (*G*=4 shared bases across 16 layers, *D*=512, *R*=16)** compresses weights **3.16×** (16.00 MB → 5.06 MB) at near-parity step latency (1.476 ms vs. 1.404 ms, +5.1% low-rank compute overhead when 16 MB still fits in L3; on larger models exceeding L3, 3.16× compression directly reduces DRAM bandwidth), while the *O*(1) Prime-Log SSM step stays strictly flat across 1k–128k (`1.777, 1.763, 1.767, 1.772, 1.769 μs`; **0 B** state growth).
**Figure 2.** Pure-Rust CPU (`rustc -O`, zero GPU): Left: 4-token lossless `Complex-WY-Spec` (1.99× speedup, 0.0 FP64 diff) & `Gauge-Manifold G=4` (3.16× weight compression). Right: Strictly flat *O*(1) Prime-Log SSM step latency across 1k–128k (0 B state growth).

**Table 3.** Y-Axis long-context storage trade-off at *T*=128k (RPER Offloaded K/V vs. Source-Text-Only Recompute) & RTX 4080 Pure-Rust + CUDA `sm_89` reference (mix+mem path only; shared FFN GEMMs excluded).


| Subsystem / Design Choice | Memory / Bandwidth Profile | Revocation / Parity & Measured Latency |
| --- | --- | --- |
| **Y-Axis Option A: RPER Offloaded K/V** | ~4.0 GB pinned Host RAM + ~8.0 MB GPU envelopes (128k) | *O*(1) 2-bit mask (`−∞`), 0 recompute; **244.8 μs** @ 128k (108.4× vs. Full Attn) |
| **Y-Axis Option B: Source-Text Recompute** | ~0.5 MB raw UTF-8 text (0 Host KV RAM) | *O*(*M*) prefill per retrieved doc; trivial text deletion (best for ultra-low-RAM edge) |
| **RTX 4080 Unified E2E Mix+Mem Path** | 160.0 KB/layer *O*(1) SSM + 1,056-tok 2D-RPER | **324.0 μs/step** (80.2× vs. 25,987 μs ref); 36L detach **0.00000000**; E-CPBC **5.70 GB/s** |



## 4. Honest Limitations & Conclusion


**Limitations:** (1) From-scratch GPU training is currently validated at 58.5M on 10.94 MB WikiText-2; multi-billion multilingual pretraining and *O*(log *n_c*) parallel complex scan training speedup remain next-stage GPU work. (2) Pure-Rust `Gauge-Manifold G=4` at *D*=512 (16 MB dense) fits inside desktop L3 cache, so its immediate measured win is 3.16× weight compression (+5.1% step time); L3 bandwidth speedups manifest at larger widths exceeding cache capacity. (3) The 80.2×/108.4× RTX 4080 speedups isolate sequence-mixing and memory kernels (excluding shared FFN GEMMs). Together, FourD v0.3 unifies superior 3-seed sample/clock efficiency, *H*=8..64 non-resonance, 99.84% 5-script edit resync, lossless 0.0-diff `Complex-WY-Spec`, 3.16× `Gauge-Manifold` compression, and 6 machine-checked Lean 4.36.0 theorem families.

## References


[1] A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.   [2] T. Dao and A. Gu, *Mamba-2*, ICML 2024.   [3] S. Yang et al., *Gated Delta Networks*, ICLR 2025.   [4] A. Pagnoni et al., *Byte Latent Transformer*, arXiv:2412.09871, 2024.

[5] J. Tang et al., *Quest*, ICML 2024.   [6] G. Xiao et al., *StreamingLLM*, ICLR 2024.   [7] A. Baker, *Linear Forms in the Logarithms of Algebraic Numbers*, Mathematika 1966.   [8] L. de Moura and S. Ullrich, *Lean 4*, CADE 2021.
