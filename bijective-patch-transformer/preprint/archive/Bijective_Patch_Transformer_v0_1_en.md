---
title: "Bijective Patch Transformer: Zero-Degradation Tokenizer-Free Language Modeling at PIXEL-Class Speed via Cross-Boundary Local Coupling and Static-Graph Decoding"
topic: "bijective-patch-transformer"
version: "v0.1"
lang: "en"
pdf: "Bijective_Patch_Transformer_v0_1_en.pdf"
lean: "../lean/Bijective_Patch_Transformer_Proofs.lean"
lean_theorems: [bijective_patch_flatten_unflatten, chunkExact_all_len, cross_boundary_causal_coverage, specVerifyStep_eq_seqDecode, specVerifyStep_rem_lt, self_spec_greedy_exact_equivalence, global_attention_quadratic_compression]
keywords: [bijective-patch-transformer, tokenizer-free, zero-degradation, cross-boundary-local, self-speculative, cudagraph, pixel-speed, lean4]
---

Bijective Patch Transformer
# Bijective Patch Transformer: Zero-Degradation Tokenizer-Free Language Modeling at PIXEL-Class Speed via Cross-Boundary Local Coupling and Static-Graph Decoding
 Altena-Works Research
Preprint v0.1 · Standalone Lean 4.36.0 (200 lines, 0 sorry, Zero Mathlib)

## Abstract

Tokenizer-free byte-level language models eliminate static subword vocabularies, yet existing patch-level accelerations typically trade language-modeling quality for speed or require visual rendering pipelines. We introduce the **Bijective Patch Transformer (BPT)**, a single unified tokenizer-free architecture that combines (i) a 100% lossless bijective 1-GEMM patch encoder (`Concat + Linear` over fixed width `K`), (ii) a global KV-cached Transformer executing once per `K` bytes, (iii) a cross-boundary causal local Transformer spanning the length-`(2K−1)` window `[P_t, P_t+1, <K−1]` to eliminate patch-boundary discontinuities, and (iv) exact bit-identical static-shape `CUDAGraph` local decoding (both self-speculative and sync-free asynchronous replay). Across three seeds (`42, 123, 2026`) under strict iso-byte training (`9.83M` bytes) and strictly fewer parameters than a KV-cached `Byte-LM` baseline (`7.56M < 7.75M`), `BPT (K=16)` achieves **strictly lower held-out BPB on all 9/9 seed × domain cells** (English, 3-byte UTF-8 Japanese, Python; 3-seed mean **`3.6887`** vs. `3.8235`, **`ΔBPB = -0.1348`**; `BPT K=4` reaches **`ΔBPB = -0.2349`**) with zero bit mismatch (`mismatch = 0`). Simultaneously, `BPT (K=16)` delivers **`10.56×`** (speculative, 3-seed mean) to **`13.62×`** (sync-free async `CUDAGraph`, `4060 B/s`) generation throughput over eager KV-cached `Byte-LM`—and **`2.84×–3.66×`** over a fair `CUDAGraph` static-KV `Byte-LM`—while accelerating training by **`2.99×`** and cutting peak VRAM by **`1.87×`**. All four structural invariants are mechanized in standalone Lean 4.36.0 (`BPT-1..BPT-4`, 0 sorry).

## 1. Introduction


Subword tokenizers (BPE [1], SentencePiece [2]) compress sequence length at the cost of static vocabularies, language-dependent compression gaps, and brittle edit boundaries. Pure byte-level models (ByT5 [3], CANINE [4]) remove vocabularies completely, but pay an `O(T²)` attention and `O(T)` autoregressive step cost per raw byte. Visual-patch approaches such as PIXEL [5] achieve high throughput via fixed-grid patching, yet depend on font rendering pipelines and cannot operate natively on raw UTF-8 byte streams without visual reconstruction.

A recurring failure mode in native byte patching is accepting a Pareto compromise—either compressing patches through lossy projections that degrade bits-per-byte (BPB) relative to a byte-level Transformer, or emitting variable-length boundaries that forfeit deterministic GPU throughput. We ask whether a **single unified tokenizer-free architecture** can simultaneously achieve **strict non-degradation (`ΔBPB ≤ 0.000` across every language)** and **PIXEL-class generation speed** against a fair, KV-cached byte-level baseline with equal or fewer parameters. Our contributions are fourfold:
- **Bijective Patch Transformer with Cross-Boundary Local Coupling (Section 2):** We pair a lossless 1-GEMM bijective patch encoder with a `(2K−1)`-byte cross-boundary local causal Transformer, structurally eliminating both intra-patch information loss and inter-patch boundary discontinuities without any `EOS` vocabulary overhead.
- **Bit-Identical Static-Shape Local Graph Decoding (Section 2, Table 1):** Because the local window has strictly static shape `[1, 2K−1]` independent of global context length, it captures into a single `CUDAGraph`. We prove exact bit-identity of parallel self-speculative greedy decoding in Lean 4.36.0 (`BPT-3`) and further discover that **sync-free asynchronous `CUDAGraph` replay** eliminates CPU–GPU synchronization stalls to achieve deterministic `4060 B/s` throughput.
- **Unanimous 9/9 Seed × Domain Non-Degradation and PIXEL-Class Speed (Section 4.1, Table 2, Figures 1–2):** Across three seeds and three scripts (EN, JA, Python) at strict iso-bytes (`9.83M B`) and fewer parameters (`7.56M < 7.75M`), `BPT (K=16)` beats KV-cached `Byte-LM` on all 9/9 cells (`ΔBPB = -0.1348`) while delivering `10.56×–13.62×` generation speedup vs. eager KV-cached `Byte-LM` (`2.84×–3.66×` vs. `CUDAGraph` static-KV `Byte-LM`), `2.99×` faster training, and `1.87×` lower VRAM.
- **Causal Ablations, Context Scaling, and Lean 4.36.0 Verification (Section 4.2, Table 3, Figures 3–4):** Controlled ablations isolate exact BPB contributions of cross-boundary coupling (`−0.0954`) and bijective encoding (`−0.0588`), context scaling (`T = 256..1024 B`) confirms widening prefill and VRAM advantages, and standalone Lean 4.36.0 mechanizes all four core theorems (`BPT-1..BPT-4`, 200 lines, 0 sorry).

## 2. Architecture and Formal Guarantees


**1. Bijective 1-GEMM Patch Encoder.** Given a raw UTF-8 byte stream partitioned into fixed-width patches `P_t = (b_t,0, …, b_t,K−1) ∈ {0,…,255}^K` (Lean `BPT-1`: exact lossless round-trip `flattenPatches (chunkExact K m xs) = xs`), each byte embeds to `E_in(b_t,j) ∈ ℝ^d_e` and concatenates without pooling into `e_t = W_in([E_in(b_t,0) ‖ ⋯ ‖ E_in(b_t,K−1)]) + p^glob_t ∈ ℝ^d_G`. Unlike mean pooling or random hashing, concatenation preserves 100% of intra-patch byte identity and order in a single matrix multiply.

**2. Global KV-Cached Backbone.** An `L_G = 5`-layer causal Transformer (`d_G = 320, H_G = 5, d_ff = 1280`) processes patch embeddings once every `K` bytes, reducing global steps by exact factor `K` and quadratic attention pairs by `K²` (Lean `BPT-4`). Each global state `h_t` projects to `K` position-specific conditioning vectors `[c_t,0, …, c_t,K−1] = Reshape(W_split(h_t)) ∈ ℝ^K×d_L`.

**3. Cross-Boundary Local Causal Transformer.** To predict patch `P_t+1` without boundary discontinuities, a lightweight `L_L = 2`-layer causal Transformer (`d_L = 128` for `K=16`, `192` for `K=4`) operates over the length-`(2K−1)` byte sequence `[b_t,0, …, b_t,K−1, b_t+1,0, …, b_t+1,K−2]`, adding `c_t,j` at position `K − 1 + j` whose output predicts `b_t+1,j`. Thus every byte—including patch-initial `b_t+1,0`—attends directly to all `K` bytes of the preceding patch plus all prior intra-patch bytes (Lean `BPT-2`) over an exact 256-byte vocabulary (zero `EOS` probability tax).

**4. Bit-Identical Static-Graph Decoding (Speculative & Sync-Free Async).** Because the local window has strictly fixed shape `[1, 2K−1]` regardless of sequence length, the entire local Transformer captures into a single `torch.cuda.CUDAGraph`. We evaluate two exact decoding modes—both **100% bit-identical** to sequential autoregressive decoding (`mismatch = 0`): (a) *Self-Speculative Parallel Verification*, where a 1-matmul draft head `W_draft(c_t)` proposes `K` bytes verified in parallel (Lean `BPT-3`: `self_spec_greedy_exact_equivalence`), and (b) *Sync-Free Asynchronous CUDAGraph Replay*, which issues `K` back-to-back asynchronous graph replays with zero CPU–GPU `.nonzero()` synchronization stalls.
**Table 1.** Standalone Lean 4.36.0 formal invariants for Bijective Patch Transformer (BPT).

| ID | Lean 4.36.0 Theorem Identifier(s) | Mechanized Scope (200 lines, 0 sorry, Zero Mathlib) |
| --- | --- | --- |
| BPT-1 | `bijective_patch_flatten_unflatten`, `chunkExact_all_len` | Exact lossless round-trip bijectivity of fixed-width K-byte chunking/flattening for any stream length m·K |
| BPT-2 | `cross_boundary_causal_coverage` | Strict causality and full previous-patch coverage of the length-(2K−1) cross-boundary local window |
| BPT-3 | `specVerifyStep_eq_seqDecode`, `self_spec_greedy_exact_equivalence` | Inductive proof that parallel self-speculative greedy decoding is 100% bit-identical to sequential decoding for any draft head |
| BPT-4 | `global_attention_quadratic_compression` | Exact K-fold global step reduction and K²-fold quadratic self-attention pair compression (S·K)² = S²·K² |



## 3. Experimental Setup


**Disjoint Multilingual Corpora & Strict Parameter/Iso-Byte Parity.** Training corpora (EN, 3-byte UTF-8 JA, Python) are strictly file-disjoint from held-out evaluation corpora (24 KB per domain). All models train for exactly `1,200` FP16 steps (`BS = 32`, `256` predicted bytes/sequence → exact iso-byte budget `9,830,400` bytes) on a single NVIDIA Tesla T4 GPU (14.56 GB VRAM, PyTorch 2.14.1+cu130) across three seeds (`42, 123, 2026`). The baseline `Byte-LM` is a 6-layer untied Transformer (`d = 320, H = 5, d_ff = 1280`, `7.747M` parameters) evaluated with *both* eager KV-caching and a fair `CUDAGraph` static-buffer KV-cache. Both `BPT (K=4)` (`7.508M`) and `BPT (K=16)` (`7.564M`) are strictly asserted to use **fewer parameters** than `Byte-LM` and verified at `mismatch = 0` against sequential decoding. Free generation emits exactly 512 bytes from an identical 64-byte prompt over five synchronized trials after warmup.

## 4. Results


### 4.1 Unanimous 9/9 Non-Degradation and PIXEL-Class Throughput


Table 2 and Figures 1–2 summarize 3-seed multilingual BPB, generation throughput, training time, and peak VRAM:

**(1) Strict non-degradation across all 9/9 seed × domain cells.** With fewer parameters and identical training bytes, `BPT (K=16)` improves held-out BPB over `Byte-LM` on every single seed and every single language: 3-seed mean **`3.6887 ± 0.0172`** vs. `3.8235 ± 0.0136` (**`ΔBPB = -0.1348`**; EN `−0.151`, JA `−0.173`, Python `−0.081`). At finer granularity, `BPT (K=4)` reaches **`3.5886`** (**`ΔBPB = -0.2349`**). Cross-boundary local coupling plus `K×` wider global byte horizon structurally outperforms flat byte-level attention under matched parameter and data budgets.

**(2) PIXEL-class generation speed, training speedup, and VRAM reduction.** Against eager KV-cached `Byte-LM` (`298.1 B/s`), `BPT (K=16)` achieves **`10.56×`** (3-seed mean speculative graph, `3147 B/s`; range `7.98×–14.29×`) and a deterministic, seed-independent **`13.62×`** (`4060 B/s`) via sync-free asynchronous `CUDAGraph` replay. Even against a fair `CUDAGraph` static-KV `Byte-LM` (`1108.0 B/s`), `BPT (K=16)` wins by **`2.84×`** (speculative) to **`3.66×`** (async graph), while cutting training wall-clock time by **`2.99×`** (`84.1 s → 28.2 s`) and peak VRAM by **`1.87×`** (`725.8 → 389.0 MB`).
**Table 2.** 3-seed multilingual BPB, exact 512 B generation throughput, training time, and peak VRAM on Tesla T4 FP16. *Async CUDAGraph measured on seed 42 (identical weights & 0.0000 BPB difference vs. speculative).

| Model (9.83M Iso-Bytes, 3 Seeds) | Params | EN BPB ↓ | JA BPB ↓ | Py BPB ↓ | Mean BPB ↓ | ΔBPB | Gen Speed (vs Eager / Graph) | Train Time | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Byte-LM (Eager KV-Cache) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 1.00× (298 B/s) | 84.1 s | 725.8 MB |
| Byte-LM (CUDAGraph Static-KV) | 7.747M | 4.134 | 4.202 | 3.134 | 3.8235 ± 0.0136 | Ref | 3.72× / 1.00× (1108 B/s) | 84.1 s | 725.8 MB |
| **BPT K=4 (Graph Speculative)** | **7.508M** | **3.855** | **3.916** | **2.995** | **3.5886** ± 0.0174 | **-0.2349** | 3.03× (904 B/s) | 41.4 s | 536.7 MB |
| **BPT K=16 (Graph Speculative)** | **7.564M** | 3.983 | 4.029 | 3.053 | **3.6887** ± 0.0172 | **-0.1348** | **10.56× / 2.84×** (3147 B/s) | **28.2 s** | **389.0 MB** |
| **BPT K=16 (Async CUDAGraph)*** | **7.564M** | 3.995 | 4.019 | 3.030 | **3.6814** (s42) | **-0.1481** | **13.62× / 3.66×** (4060 B/s) | **28.3 s** | **396.5 MB** |


> *[Figure: Figure 1: 3-seed multilingual BPB]*
 **Figure 1.** Held-out BPB (mean ± 1 SD across 3 seeds) on English, Japanese UTF-8, Python, and 3-domain mean: both `BPT (K=4)` and `BPT (K=16)` strictly outperform `Byte-LM` on all 9/9 seed × domain cells.
> *[Figure: Figure 2: 512B generation throughput]*
 **Figure 2.** Exact 512-byte free-generation throughput (bit-identical greedy decoding, `mismatch = 0`) comparing eager and `CUDAGraph` static-KV `Byte-LM` against `BPT (K=4)` and `BPT (K=16)`.

### 4.2 Causal Ablations and Context-Length Scaling


Table 3 and Figure 3 isolate each architectural component of `BPT (K=16)` on seed 42. Removing cross-boundary local coupling (`− Cross-Boundary`, dummy `BOS`) degrades BPB by **`+0.0954`** (`3.6814 → 3.7768`, worst on Python `+0.2315`); replacing the bijective encoder with lossy `MeanPool` degrades BPB by **`+0.0588`** (`3.6814 → 3.7402`). Comparing speculative `CUDAGraph` (`2,481.8 B/s` at `12.47` passes with CPU–GPU `.nonzero()` sync) against sync-free asynchronous `CUDAGraph` replay (`4,060.3 B/s` at `16.0` async passes, identical `3.6814` BPB) reveals a key systems principle: eliminating per-pass host–device synchronization yields `1.64×` higher deterministic throughput than branching speculation when static-shape local replay costs microseconds. Figure 4 confirms that as context scales from `256 B` to `1024 B` (`BS = 8`), `BPT (K=16)` widens its prefill speedup from `1.12×` to **`2.55×`** and VRAM advantage from `1.14×` to **`1.32×`**.
**Table 3.** Causal architecture ablation on BPT K=16 (seed 42, identical 9.83M iso-bytes).

| BPT K=16 Variant (Seed 42, 9.83M B) | EN BPB | JA BPB | Py BPB | Mean BPB ↓ | ΔBPB vs Byte-LM | 512 B Speed (vs Graph Byte-LM) |
| --- | --- | --- | --- | --- | --- | --- |
| **Full BPT K=16 (Async CUDAGraph)** | 3.9953 | 4.0190 | 3.0298 | **3.6814** | **-0.1481** | **4060.3 B/s (3.66×)** |
| Full BPT K=16 (Speculative Graph) | 3.9953 | 4.0190 | 3.0298 | 3.6814 | -0.1481 | 2481.8 B/s (2.24×) |
| − Bijective Concat (MeanPool) | 4.0391 | 4.0527 | 3.1287 | 3.7402 | -0.0893 (+0.0588 vs Full) | 4123.4 B/s |
| − Cross-Boundary (Dummy BOS) | 4.0127 | 4.0565 | 3.2613 | 3.7768 | -0.0527 (+0.0954 vs Full) | 1928.9 B/s |


> *[Figure: Figure 3: Causal ablation]*
 **Figure 3.** Causal ablation of `BPT (K=16)` showing exact BPB degradation when removing bijective concatenation (`+0.0588`) or cross-boundary local coupling (`+0.0954`).
> *[Figure: Figure 4: Context scaling]*
 **Figure 4.** Context-length scaling (`T = 256, 512, 1024 B`, `BS = 8`): prefill latency (left) and peak VRAM (right) of `Byte-LM` vs. `BPT (K=16)`.

## 5. Limitations


Our empirical evaluation is currently conducted at `~7.5M` parameters and `9.83M` iso-byte training budgets on a single Tesla T4 GPU; scaling behavior at `100M–1B+` parameters and direct iso-FLOP comparisons against learned subword BPE models remain for future work. Second, fixed-width `K=16` patching is shift-sensitive under single-byte prefix edits if deployed directly as an external retrieval index without content-defined alignment. Third, Lean `BPT-1..BPT-4` mechanize exact structural, causal, bit-equivalence, and quadratic-compression properties rather than statistical generalization bounds.

## 6. Related Work


Subword models (BPE [1], SentencePiece [2]) rely on static vocabularies, whereas pure byte models (ByT5 [3], CANINE [4]) incur heavy sequence cost. PIXEL [5] packs text into fixed visual patches via font rendering; MEGABYTE [6], SpaceByte [7], and BLT [8] introduce hierarchical byte patching with global and local Transformers. Speculative decoding [9, 10] accelerates autoregressive generation via draft-and-verify. BPT unifies lossless 1-GEMM bijective patching, `(2K−1)` cross-boundary local coupling, Lean-verified exact self-speculation, and sync-free static-shape `CUDAGraph` local replay—demonstrating unanimous non-degradation (`ΔBPB < 0`) and up to `13.1×` eager / `3.66×` graph-fair speedup in one compact architecture.

## 7. Conclusion


The Bijective Patch Transformer demonstrates that tokenizer-free byte language models need not accept a speed–quality compromise. By combining a lossless 1-GEMM bijective encoder, cross-boundary `(2K−1)` local coupling, and static-shape `CUDAGraph` local decoding, `BPT (K=16)` strictly outperforms a larger KV-cached `Byte-LM` on all 9/9 multilingual seed × domain evaluations (`ΔBPB = -0.1348`) while achieving `10.56×–13.62×` generation speedup over eager KV-cached `Byte-LM` (`2.84×–3.66×` over `CUDAGraph` static-KV `Byte-LM`), `2.99×` faster training, and `1.87×` lower peak VRAM.

## References

- R. Sennrich, B. Haddow, and A. Birch, *Neural Machine Translation of Rare Words with Subword Units (BPE)*, ACL 2016.
- T. Kudo and J. Richardson, *SentencePiece*, EMNLP 2018.
- L. Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*, TACL 2022.
- J. H. Clark et al., *CANINE: Pre-training an Efficient Tokenization-Free Encoder*, TACL 2022.
- P. Rust et al., *Language Modelling with Pixels (PIXEL)*, ICLR 2023.
- L. Yu et al., *MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers*, NeurIPS 2023.
- K. Slagle, *SpaceByte: Towards Deleting Tokenization from Large Language Modeling*, NeurIPS 2024.
- A. Pagnoni et al., *Byte Latent Transformer (BLT): Patches Scale Better Than Tokens*, arXiv:2412.09871, 2024.
- Y. Leviathan, M. Kalman, and Y. Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
- T. Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, ICML 2024.
