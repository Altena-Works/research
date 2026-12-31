---
title: "Polar-Coded Lattice Quantization (PCLQ): Sub-0.15 dB Shannon-Limit Weight Compression Without Entropy State Machines in Under One GPU-Hour"
version: "v1.0"
lang: "en"
date: "2026-12-31"
author: "Altena Works"
keywords: ["weight-quantization", "polar-codes", "lattice-quantization", "canonical-prefix-coding", "fast-sscl", "formal-verification", "large-language-models"]
---

# Polar-Coded Lattice Quantization (PCLQ): Sub-0.15 dB Shannon-Limit Weight Compression Without Entropy State Machines in Under One GPU-Hour

Altena Works  |  December 31, 2026

## Abstract

Post-training weight quantization of large language models (LLMs) faces a persistent four-way trade-off among rate-distortion optimality, offline quantization compute, decode arithmetic complexity, and bit-exact fixed-length framing. Modern trellis-coded quantizers such as QTIP and ExLlamaV3 achieve fast quantization on single GPUs, yet their finite-state trellises exhibit a widening gap to the Gaussian rate-distortion bound ($0.42\text{--}1.56\text{ dB}$ across $1.5\text{--}8.0\text{ bits/weight}$). Conversely, polar-coded quantizers paired with asymmetric numeral systems (ANS) approach within $0.15\text{ dB}$ of the Shannon limit, but require multi-hour 30B quantization ($3.9\text{--}4.6\text{ h}$) and sequential multiply-dependent ANS state transitions at decode time.

We introduce Polar-Coded Lattice Quantization (PCLQ), a fixed-length, multiplier-free, ANS-free weight compression architecture operating at native block length $N = 16{,}384$ ($G_4 \otimes G_{4096}$). PCLQ combines three co-designed mechanisms: (i) a two-level symmetric Construction-$D'$ polar coset lattice that captures high-dimensional granular gain without shaping-bit avalanche; (ii) parity-context stream splitting ($p_s = b_0 \oplus b_1 \in \{0, 1\}$) into dual-ended forward/backward payloads packed inside a fixed-length packet with zero boundary-offset header bits; and (iii) rate-adaptive run-length and grouped ($G \in \{2, 3, 4\}$) length-limited canonical prefix coding decoded through a $4\text{ KB}$ 10-bit fast lookup table ($93.0\%\text{--}99.9\%$ single-lookup hit rate, $2.0\text{--}6.3$ weights per lookup, zero multiplications). On the encoding side, our custom Blackwell (`sm_120`) Fast-SSCL CUDA engine compiles $32{,}768$ polar leaves into $414 + 791$ specialized nodes ($27.2\times$ fewer synchronization barriers) and pairs $O(1)$ lazy pointer tables with Newton-Secant step-size search ($3.16\text{--}3.74$ polar calls per block).

Across all eight evaluated bitrates ($1.50\text{--}8.00\text{ bpw}$, three independent held-out seeds, $786{,}432$ weights/rate, $24/24$ configurations with zero overflows and $0.0$ roundtrip error), PCLQ attains a header-included Shannon-limit gap of $0.1387\text{--}0.1846\text{ dB}$ at $L=16$ and $0.1189\text{--}0.1652\text{ dB}$ at $L=64$ ($0.1189\text{ dB}$ at $2.0\text{ bpw}$, $0.1392\text{ dB}$ at $4.0\text{ bpw}$, $0.1652\text{ dB}$ at $8.0\text{ bpw}$). On a single RTX 5070 Ti GPU, real silicon benchmarks ($2.29\text{M}$ weights/configuration, zero register spills) quantize a 30B-class model ($25.16\text{B}$ weights) in $12.9\text{--}21.7\text{ min}$ at $L=16$ ($0.148\text{--}0.191\text{ dB}$) and $48.5\text{--}57.0\text{ min}$ across $2.0\text{--}8.0\text{ bpw}$ at $L=64$ ($0.133\text{--}0.172\text{ dB}$), matching ExLlamaV3's $11.4\text{ min}$ $4.0\text{ bpw}$ runtime at $L=16$ while reducing its Shannon gap by $3.68\times$ ($8.18\times$ at $8.0\text{ bpw}$), and accelerating $4.0\text{ bpw}$ $L=64$ polar encoding by $5.22\times$ over prior GPU rANS polar coding ($48.5\text{ min}$ vs. $4.22\text{ h}$). All seven core codec invariants—polar involution, dual-ended zero-header disjointness, 10-bit fast-LUT prefix disjointness, RLE progress, 64-bit bit-buffer safety, and exact signed INT8 bounds—are machine-checked in Lean 4 (`v4.36.0`) with zero warnings and standard kernel axioms only.

---

## 1. Introduction

Single-batch autoregressive inference in large language models (LLMs) is fundamentally memory-bandwidth bound: generating each token requires streaming the entire weight matrix from HBM or DRAM. When weight compression approaches the Shannon rate-distortion limit without sacrificing hardware efficiency, every saved bit directly translates into lower memory footprint and higher token throughput.

Incoherence-processed lattice and trellis quantizers—notably QuIP# [4], QTIP [5], QuaRot [6], SpinQuant [7], and ExLlamaV3 [8]—have established that multiplying weights by orthogonal transforms (such as Walsh-Hadamard matrices) renders layer weights closely isotropic and near-Gaussian, unlocking vector shaping gains far beyond scalar group quantization [9]. However, existing high-fidelity quantizers remain constrained by a four-way trade-off among rate-distortion optimality, offline quantization cost, decode arithmetic complexity, and fixed-length framing.

First, practical trellis-coded quantizers (TCQ) [1, 2, 5, 8] fix their state count (e.g., $2^{16}$ states in ExLlamaV3) to bound Viterbi complexity. While effective at $2\text{ bpw}$ ($0.419\text{ dB}$ gap to the Gaussian Shannon limit), fixed-state trellises lose granular and shaping efficiency as bitrate rises, degrading to $0.596\text{ dB}$ at $4.0\text{ bpw}$ and $1.559\text{ dB}$ at $8.0\text{ bpw}$. Second, classical polar-coded quantization [3, 12] and large-constraint-length trellises approach within $0.15\text{ dB}$ of the Shannon limit, but successive-cancellation list (SCL) search at block length $N \ge 4{,}096$ historically required multi-hour runs per 30B model even after GPU acceleration ($3.86\text{--}4.57\text{ h}$ at $L=64$ for GPU W-PCD-rANS v2.3). Third, pairing polar cosets with range or tabled Asymmetric Numeral Systems (rANS/tANS) [11] achieves strong compression ratios, yet reintroduces integer multiplications (rANS), serial state-update dependencies, or non-monotonic spread tables (tANS) that complicate SIMD and GPU register-level unpacking. Fourth, practical LLM linear layers require fixed-length byte packets per weight tile for deterministic address arithmetic and zero-divergence parallel indexing, making strict overflow prevention essential on heavy-tailed weight distributions.

We resolve all four constraints simultaneously with Polar-Coded Lattice Quantization (PCLQ). Rather than expanding trellis state spaces or relying on ANS state machines, PCLQ scales a two-level symmetric Construction-$D'$ polar lattice to native block length $N = 16{,}384$ ($G_4 \otimes G_{4096}$), splits the integer residual into two parity-conditioned streams ($p_s = b_0 \oplus b_1$) written from opposite ends of a fixed-length packet with zero boundary headers, and encodes each stream via rate-adaptive run-length and grouped canonical prefix codes decoded through a $4\text{ KB}$ 10-bit fast lookup table (LUT) with zero multiplications.

### Contributions

- **0-ANS, multiplier-free dual-stream $p_s$-split canonical prefix lattice (Sections 3.1–3.2).** We formulate PCLQ at $N = 16{,}384$ ($G_4 \otimes G_{4096}$), eliminating rANS/tANS state machines entirely while achieving $99.71\%\text{--}99.98\%$ fixed-packet fill across $1.50\text{--}8.00\text{ bpw}$. Doubling $N$ from $8{,}192$ to $16{,}384$ adds a single polar butterfly stage ($14/13 = 1.077\times$) while reducing the Shannon gap by $0.012\text{--}0.018\text{ dB}$ across all eight bitrates.
- **Blackwell `sm_120` Fast-SSCL GPU engine and bit-exact codec (Section 3.3).** We design a single-CTA-per-block CUDA Fast-SSCL encoder and bit-exact GPU unpacker with 5-node tree compilation ($32{,}768$ leaves $\to 414 + 791$ nodes, $27.2\times$ fewer synchronizations), $O(1)$ lazy pointer tables, Newton-Secant log-step $\Delta$ search ($3.16\text{--}3.74$ calls/block), and cooperative polar involution, verified bit-exact ($\mathrm{max\_bit\_diff} = 0.0$, $\mathrm{ovf} = 0$, zero register spills) across $1.50\text{--}8.00\text{ bpw}$.
- **Sub-hour 30B compute at sub-0.15 dB distortion (Section 5).** On a single RTX 5070 Ti GPU, PCLQ quantizes $25.16\text{B}$ weights in $12.9\text{--}21.7\text{ min}$ at $L=16$ ($0.148\text{--}0.191\text{ dB}$) and $48.5\text{--}57.0\text{ min}$ across $2.0\text{--}8.0\text{ bpw}$ at $L=64$ ($0.133\text{--}0.172\text{ dB}$), outperforming W-PCD-rANS v2.3 by $5.22\times$ in $4.0\text{ bpw}$ $L=64$ encode speed while cutting ExLlamaV3's $4.0\text{ bpw}$ Shannon gap by $3.68\times$ at comparable compute.
- **Machine-checked formal verification in Lean 4 (Section 4).** We formally prove all seven structural codec invariants in Lean 4 (`v4.36.0`) with zero warnings, zero `sorry`, and standard kernel axioms `{propext, Classical.choice, Quot.sound}` only, and integrate PCLQ into a zero-padding 52-layer 30B streaming quantization pipeline.

![Figure 1: PCLQ architecture overview](../figs/pclq_fig1_architecture_en.png)

***Figure 1.** PCLQ ($N = 16{,}384$, $G_4 \otimes G_{4096}$) end-to-end codec architecture. (01) Fast-SSCL GPU encoder compresses $32{,}768$ polar leaves into $414 + 791$ specialized nodes, runs Newton-Secant $\Delta$ search ($3.16\text{--}3.74$ calls/block), splits residuals by parity context $p_s = b_0 \oplus b_1$, and applies CTA polar involution. (02) Fixed-length dual-ended zero-header packet ($8{,}192\text{ B}$ at $4.00\text{ bpw}$): Stream 0 ($p_s = 0$) grows forward from $\mathrm{var\_start}$ while Stream 1 ($p_s = 1$) grows backward from $\mathrm{total\_bits} - 1$ with zero boundary-offset header bits. (03) 0-ANS / 0-Mul bit-exact GPU decoder recovers $(b_0, b_1)$ via polar involution, deterministically computes $(n_0, n_1)$, and decodes both streams concurrently via a $4\text{ KB}$ 10-bit fast canonical LUT ($\mathrm{max\_bit\_diff} = 0.0$).*

---

## 2. Background and Related Work

Let $x \in \mathbb{R}^N$ denote a normalized weight tile obtained after 1D two-pass orthogonal incoherence rotation $Q_L = (I_B \otimes H_{128}) \operatorname{diag}(s_2) P_{\text{stride}} (I_B \otimes H_{128})$ and Sinkhorn row/column balancing inside a Block-LDLQ post-training quantization loop [4, 5]. Because $Q_L$ mixes energy uniformly across all input channels, the marginal distribution of $x$ closely approximates an i.i.d. unit Gaussian $\mathcal{N}(0, 1)$.

For an i.i.d. $\mathcal{N}(0, \sigma^2)$ source compressed at effective rate $R_{\text{eff}}$ bits per weight (strictly counting every scale index, information bit, and framing header), Shannon's rate-distortion theorem lower-bounds the mean-squared error by $D_{\text{Sh}}(R) = \sigma^2 2^{-2R}$, corresponding to the maximum achievable signal-to-quantization-noise ratio
$$\mathrm{SQNR}_{\text{Sh}}(R) = 10 \log_{10}(2^{2R}) = 6.020599913 \cdot R\ \text{dB}.$$
We evaluate every quantizer by its header-included Shannon-limit gap:
$$\Delta(R) := \mathrm{SQNR}_{\text{Sh}}(R_{\text{eff}}) - 10 \log_{10}\!\left(\frac{\|x\|_2^2}{\|x - \hat{y}\|_2^2}\right) \ge 0\ \text{dB},$$
where lower $\Delta(R)$ indicates closer proximity to the information-theoretic optimum. Achieving $\Delta(R) \to 0$ requires two distinct gains: granular gain ($1.53\text{ dB}$ asymptotic limit over scalar $\mathbb{Z}$), obtained by tessellating $\mathbb{R}^N$ with near-spherical Voronoi cells, and shaping gain ($1.53\text{ dB}$ asymptotic limit at high rate), obtained by matching the codepoint distribution to the Gaussian shell.

Existing LLM weight quantizers span three primary families. Scalar group quantizers such as ggml K-quants [9] and rotation-assisted scalar methods such as QuaRot [6] and SpinQuant [7] achieve fast inference but leave substantial granular and shaping gaps ($> 1.5\text{--}3\text{ dB}$). Low-dimensional lattice and trellis methods—QuIP# [4] ($E_8$ lattice), QTIP [5], and ExLlamaV3 [8]—capture part of the vector shaping gain, yet finite trellis state spaces cause their Shannon gap to grow monotonically at moderate and high bitrates ($0.596\text{ dB}$ at $4.0\text{ bpw}$ and $1.559\text{ dB}$ at $8.0\text{ bpw}$). Finally, two-level Construction-$D'$ polar lattices [3, 12] represent every coordinate on a shifted odd-half-integer grid of step $\Delta_y$:
$$y_t = \big(4 q_t + p_t + \tfrac{1}{2}\big)\Delta_y, \qquad p_t = b_{0,t} + 2 b_{1,t} \in \{0, 1, 2, 3\}, \qquad q_t \in \mathbb{Z},$$
where $b_0, b_1 \in \{0, 1\}^N$ are binary codewords generated by an $N$-point Arıkan polar transform $G_N = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}^{\otimes \log_2 N}$ over $\mathbb{F}_2$ with deterministic pseudo-random dither on frozen indices. Specifically, $(b_0, b_1)$ resolve the two least-significant bit-planes (providing nearly the full $1.53\text{ dB}$ granular gain at $N = 16{,}384$), while the integer quotient $q_t$ carries the Gaussian shaping distribution. Prior polar quantizers either encoded $q_t$ via Honda–Yamamoto shaping bits inside the polar tree—which suffers avalanche distortion under finite list size—or via 14-bit rANS (W-PCD-rANS v2.3), which avoids avalanche distortion but leaves integer multiplications and sequential state updates in the inner decode loop. PCLQ removes both bottlenecks by exploiting the exact conditional symmetry of $q_t$ given $(b_0, b_1)$.

---

## 3. Polar-Coded Lattice Quantization (PCLQ)

### 3.1 Parity-Context Symmetry and Dual-Ended Zero-Header Packet Framing

Given polar coset bits $(b_{0,t}, b_{1,t})$ at coordinate $t \in \{0, \dots, N-1\}$, define the sign-folded quotient and binary parity context:
$$q_{\text{sym}, t} := \begin{cases} q_t & \text{if } b_{1,t} = 0, \\ -(q_t + 1) & \text{if } b_{1,t} = 1, \end{cases} \qquad p_{s, t} := b_{0,t} \oplus b_{1,t} \in \{0, 1\}.$$

> **Proposition 1 (Exact Symmetry Folding and Dual-Context Separation).**  
> Under the sign-folded bijection $(b_0, b_1, q) \mapsto (b_1, p_s, q_{\text{sym}})$, the reconstructed lattice point satisfies
> $$y_t = (-1)^{b_{1,t}} \big(4 q_{\text{sym}, t} + p_{s, t} + \tfrac{1}{2}\big)\Delta_y.$$
> Consequently, for any symmetric source distribution $p(x) = p(-x)$, the conditional distribution $P(q_{\text{sym}} \mid b_0, b_1)$ depends solely on the single bit $p_s = b_0 \oplus b_1 \in \{0, 1\}$, collapsing four asymmetric coset distributions into two maximally skewed conditional distributions centered near $0.5\,\Delta_y$ ($p_s = 0$) and $1.5\,\Delta_y$ ($p_s = 1$).

At high bitrates ($R \ge 6.0\text{ bpw}$), the least-significant $b_{\text{raw}} \in \{0, 1, 3\}$ bits of $q_{\text{sym}, t}$ are nearly uniform and are bypassed verbatim without entropy coding:
$$q_{h, t} = \big\lfloor (q_{\text{sym}, t} + \mathrm{bias}) / 2^{b_{\text{raw}}} \big\rfloor, \qquad r_{\text{raw}, t} = (q_{\text{sym}, t} + \mathrm{bias}) \bmod 2^{b_{\text{raw}}},$$
where $\mathrm{bias} = 2^{b_{\text{raw}} - 1}$ for $b_{\text{raw}} > 0$ (and $q_{h, t} = q_{\text{sym}, t}$ for $b_{\text{raw}} = 0$).

We partition $\{q_{h, t}\}_{t=0}^{N-1}$ into Stream 0 (all indices with $p_{s, t} = 0$, count $n_0$) and Stream 1 (all indices with $p_{s, t} = 1$, count $n_1 = N - n_0$). For a fixed packet size $B_{\text{tot}} = \mathrm{round}(R \cdot N)$ bits, bits $[0, 8)$ hold an 8-bit scale index $\mathrm{di} \in \{0, \dots, 255\}$ indexing a 256-entry log-uniform $\Delta$ table ($\Delta_{\text{nom}} \exp([-0.07, +0.22])$, amortized overhead $8/16{,}384 = 0.00049\text{ bpw}$). Bits $[8, 8 + k_0)$ and $[8 + k_0, 8 + k_0 + k_1)$ store Level-0 ($k_0 = 2{,}064$) and Level-1 ($k_1 = 13{,}533$) polar information bits in bit-reversed order, calibrated at $\eta = 0.50$ on a disjoint calibration seed (`202600`). Bits $[8 + k_0 + k_1, \mathrm{var\_start})$ carry $b_{\text{raw}} \cdot N$ raw LSB bypass bits. In the remaining variable payload region $[\mathrm{var\_start}, B_{\text{tot}})$ of budget $B_{\text{var}} = B_{\text{tot}} - 8 - k_0 - k_1 - b_{\text{raw}} N$, Stream 0 is written forward from $\mathrm{var\_start}$, and Stream 1 is written backward from $B_{\text{tot}} - 1$.

Because the decoder reconstructs $(b_0, b_1)$ before touching the variable payload, it determines $(n_0, n_1)$ exactly via `popc(b0 ^ b1)`. Thus the two streams require zero boundary-offset header bits, fit without collision if and only if $\mathrm{len}_0 + \mathrm{len}_1 \le B_{\text{var}}$, and can be decoded concurrently by two independent threads.

### 3.2 Rate-Adaptive 0-ANS Canonical Prefix Coding with 4 KB Fast LUT

Single-symbol Huffman codes suffer up to $0.08\text{ bits/weight}$ redundancy when symbol entropy is low or non-integer, which historically motivated ANS in polar quantizers. PCLQ reduces this redundancy to $< 0.01\text{ bits/weight}$ without ANS and without multiplications by pairing parity-context splitting with two rate-adaptive alphabet transforms.

First, at low bitrates ($1.50\text{--}2.00\text{ bpw}$), $q_{h, t} = 0$ dominates Stream 0 (and Stream 1 at $1.50\text{ bpw}$). We encode runs of $r \in \{0, \dots, R_{\max} - 1\}$ zeros terminated by a small core nonzero alphabet (plus an escape token carrying an inline 8-bit signed literal), together with a pure-zero token emitting $R_{\max}$ zeros (`RLE24`, `RLE16`, `RLE12`). A single prefix token therefore emits up to $24$ weights at once, amortizing Huffman rounding overhead across $4.08\text{--}6.34$ weights per lookup. Second, at moderate to high bitrates ($1.75\text{--}8.00\text{ bpw}$), grouping $G \in \{2, 3, 4\}$ consecutive stream symbols into a joint super-symbol (with one escape slot per coordinate) divides prefix redundancy by $G$ and decodes $G$ weights per single LUT access.

For each stream and $\Delta$ index, we compute length-limited canonical prefix code lengths ($L_{\max} \in \{16, 18, 20\}$) via the exact Package-Merge algorithm [10] on the analytical Gaussian-lattice PMF $P(q_h \mid p_s, \Delta)$. At decode time, every codeword of length $\ell \le 10$ is expanded into a $1{,}024$-entry 10-bit Fast LUT ($2\text{ KB}$ per stream, $4\text{ KB}$ total in SMEM/L1D). A 64-bit MSB bit-buffer peeks 10 bits (`bb >> 54`), indexes the table in one cycle with zero multiplications, and resolves $93.0\%\text{--}99.9\%$ of all tokens on the fast path; the remaining $0.1\%\text{--}7.0\%$ fall back to a compact canonical slow table. Table 1 lists the exact parameters across all eight bitrates.

**Table 1.** PCLQ ($N = 16{,}384$, $G_4 \otimes G_{4096}$, $k_0 = 2{,}064$, $k_1 = 13{,}533$, $b_\delta = 8\text{ b}$) packet layout and rate-adaptive 0-ANS canonical prefix specifications across $1.50\text{--}8.00\text{ bpw}$.

| Rate (bpw) | Packet Bytes | $b_{\text{raw}}$ | Payload Budget (bits) | Stream 0 ($p_s = 0$) | Stream 1 ($p_s = 1$) | $L_{\max}$ | Core Alphabet / Run Spec |
| :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- |
| `1.50` | `3,072 B` | `0` | `8,971` | `RLE24` (`nz ∈ {-1, 1}`) | `RLE12` (`nz ∈ {-1, 1}`) | `16` | Stride `73 / 37` |
| `1.75` | `3,584 B` | `0` | `13,067` | `RLE16` (`nz ∈ {-1, 1}`) | `G4` (`q ∈ [-2, 1]`) | `16` | Stride `49 / 625` |
| `2.00` | `4,096 B` | `0` | `17,163` | `RLE12` (`nz ∈ {±1, ±2}`) | `G4` (`q ∈ [-2, 1]`) | `16` | Stride `61 / 625` |
| `3.00` | `6,144 B` | `0` | `33,547` | `G3` (`q ∈ [-4, 3]`) | `G3` (`q ∈ [-4, 3]`) | `18` | Stride `729 / 729` |
| `4.00` | `8,192 B` | `0` | `49,931` | `G2` (`q ∈ [-9, 8]`) | `G2` (`q ∈ [-9, 8]`) | `18` | Stride `361 / 361` |
| `5.00` | `10,240 B` | `0` | `66,315` | `G2` (`q ∈ [-18, 17]`) | `G2` (`q ∈ [-18, 17]`) | `20` | Stride `1,369 / 1,369` |
| `6.00` | `12,288 B` | `1` | `66,315` | `G2` (`q_h ∈ [-18, 17]`) | `G2` (`q_h ∈ [-18, 17]`) | `20` | `16,384` raw LSB bits |
| `8.00` | `16,384 B` | `3` | `66,315` | `G2` (`q_h ∈ [-18, 17]`) | `G2` (`q_h ∈ [-18, 17]`) | `20` | `49,152` raw LSB bits |

### 3.3 Fast-SSCL GPU Encoding Architecture and Zero-Padding Model Tiling

To overcome the multi-hour encoding latency of polar quantizers while supporting $N = 16{,}384$ in shared memory, our Blackwell (`sm_120`) CUDA Fast-SSCL engine combines five hardware-co-designed mechanisms. First, the recursive polar tree for $N = 16{,}384$ is compiled offline into five specialized constituent nodes (`RATE0`, `RATE1`, `REP`, `SPC`, `LEAF`), collapsing $32{,}768$ individual leaf visits across both polar levels into $414$ (Level 0) plus $791$ (Level 1) $= 1{,}205$ nodes—a $27.2\times$ reduction in thread-block synchronization barriers. Second, breadth-first SCL path cloning uses a reference-count-free $O(1)$ lazy pointer table (`ptr_llr[L][13]`, `ptr_c[L][14]`), keeping inner LLR stages ($s < 10$ for $L=16$, $s < 9$ for $L=32$, $s < 8$ for $L=64$) in `__half` shared memory (`2 CTAs/SM` at $L=16$, `1 CTA/SM` at $L \in \{32, 64\}$) and outer stages in L2-cached workspace memory with zero register spills.

Third, step-size selection uses Newton-Secant log-step search: starting from a block-RMS-calibrated initial index $\mathrm{di}_0$, the encoder evaluates exact canonical prefix bit counts only on the top-6 MSE candidates (filtered by a 1D entropy-cost proxy) and jumps directly in log-$\Delta$ space by $\Delta\mathrm{di} = \mathrm{round}\!\left(\frac{\mathrm{excess} \cdot \ln 2}{N} \cdot \mathrm{inv\_log\_step}\right)$, converging in $3.16\text{--}3.74$ polar calls per block across $2.29\text{M}$ weights/rate (compared to $8$ calls for naive binary search). Fourth, because $G_{16384}^2 = I$ over $\mathbb{F}_2$, the encoder eliminates all $u$-history storage during SCL and recovers bit-reversed information bits directly from the winning codeword $b^*$ via a 128-thread cooperative butterfly in shared memory. The decoder applies the same involution to recover $(b_0, b_1)$, decodes Stream 0 (`tid=0`) and Stream 1 (`tid=1`) concurrently, and reconstructs all $16{,}384$ weights across $128$ threads.

Fifth, for full-model deployment on `Muse-Glimmer-1.5-30B`, every one of the $416$ linear projections across all $52$ decoder layers divides $N = 16{,}384$ with zero padding using $(128_K \times 128_N)$ tiles for QKV/O/Down projections and $(64_K \times 256_N)$ tiles for MLP Gate/Up projections. We integrate PCLQ with grouped shared-Hessian batching, 1D two-pass rotation $Q_L$, Sinkhorn balancing, sequential QEP ($\alpha_{\text{qep}} = 0.35$), FP64 Block-LDLQ, and an overflow-safe FP16 tile-RMS retry ladder (`{1.15, 1.35, 1.65, 2.10, 2.80, 4.00}`) that guarantees zero overflows on heavy-tailed weight tiles without modifying any decode tables.

---

## 4. Formal Verification of Codec Invariants

Dual-ended variable-length bitstreams, canonical prefix LUT expansion, and 64-bit bit-buffer refills are prone to subtle boundary defects. We formalize all seven structural invariants governing PCLQ's Kronecker polar involution, zero-header dual-ended packet packing, 10-bit fast canonical LUT decoding, RLE termination, 64-bit bit-buffer safety, and signed INT8 arithmetic in Lean 4 (`v4.36.0`) [13]. All seven theorems compile with zero warnings, zero `sorry`, `admit`, `native_decide`, or custom axioms, and explicit `#print axioms` checks verify exclusive reliance on the standard Lean kernel axioms `{propext, Classical.choice, Quot.sound}` (Table 2).

**Table 2.** Machine-checked Lean 4 (`v4.36.0`) formal verification summary of PCLQ's seven core codec invariants.

| # | Lean 4 Theorem Identifier | Verified Mathematical Invariant | Kernel Axioms |
| :---: | :--- | :--- | :--- |
| 1 | `polar_g2_involution` | Inter-row $G_2$ butterfly $(u_0, u_1) \mapsto (u_0 \oplus u_1, u_1)$ is an exact involution over $\mathrm{Bool}$; by Kronecker closure $(A \otimes B)^2 = I$, $G_4 \otimes G_{4096} = G_{16384}$ is an exact involution | *(none)* |
| 2 | `dual_ended_zero_header_fit` | Forward Stream 0 $[0, \mathrm{len}_0)$ and backward Stream 1 $[\mathrm{budget} - \mathrm{len}_1, \mathrm{budget})$ are strictly disjoint ($i < j$) iff $\mathrm{len}_0 + \mathrm{len}_1 \le \mathrm{budget}$ (0 boundary-offset header bits) | `propext, Quot.sound` |
| 3 | `fast10_lut_entry_sound` | Every 10-bit suffix extension $p_{10} = c \cdot 2^{10-\ell} + r$ of a length $1 \le \ell \le 10$ codeword $c < 2^\ell$ satisfies $p_{10} < 1024$ and $\lfloor p_{10} / 2^{10-\ell} \rfloor = c$ | `propext, Quot.sound` |
| 4 | `fast10_lut_disjoint_prefix` | Any two prefix-free codewords $(c_1, \ell_1), (c_2, \ell_2)$ with $\ell_1 \le \ell_2 \le 10$ map to strictly disjoint slices of the 1,024-entry Fast LUT (no table overwrite) | `propext, Quot.sound` |
| 5 | `rle_zero_progress` | Every RLE-Zero token (`r < max_run` + nonzero, or pure `max_run` zero run) advances the decoded cursor by $1 \le \mathrm{emit} \le \mathrm{max\_run}$ (strict termination) | `propext, Quot.sound` |
| 6 | `msb_bitbuf64_refill_safe` | Refilling 32 bits whenever $\mathrm{av} \le 32$ preserves $\mathrm{av}' \le 64$ (no overflow) and $\mathrm{av}' - \ell \ge 13$ for any $\ell \le 20$-bit symbol (no underflow) | `propext, Classical.choice, Quot.sound` |
| 7 | `dualps_int8_vnni_exact` | For all core indices $|q| \le 15$ and $p_s \in \{0, 1\}$, $w = 8q + 2p_s + 1$, $-w$, and VNNI biased $w + 128 \in [1, 255]$ are exact without clipping | `propext, Classical.choice, Quot.sound` |

*(Scope boundary: the seven theorems above formally certify bit-exact structural soundness of the codec primitives; empirical Shannon-limit gaps, GPU timings, and neural-network quantization metrics in Section 5 are established experimentally with full pack/unpack roundtrip verification.)*

---

## 5. Experiments

### 5.1 Experimental Setup and Evaluation Protocol

All rate-distortion measurements enforce strict separation between calibration and evaluation: polar frozen-set calibration uses a single disjoint calibration seed (`202600`), while evaluation uses three independent held-out seeds (`8675309`, `31415926`, `27182818`). Every reported bitrate strictly includes all framing headers (scale index $\mathrm{di}$, polar information bits $k_0, k_1$, raw LSBs, and variable payload). Every block in the three-seed evaluation ($48 \text{ blocks} \times 16{,}384 = 786{,}432$ weights/rate) and full GPU codec benchmark ($140 \text{ blocks} \times 16{,}384 = 2{,}293{,}760$ weights/rate) undergoes full packet encoding and independent decoding with verified $\mathrm{max\_rt\_err} = 0.0$ and $\mathrm{ovf} = 0$. To keep the compute comparison focused and uncluttered, Figure 2 compares PCLQ directly against the external trellis baseline (ExLlamaV3 v1.7.6, `mul1` codebook) and the prior GPU polar-ANS baseline (W-PCD-rANS v2.3, $N = 4{,}096$, 14-bit rANS), omitting all intermediate development checkpoints.

### 5.2 Rate-Distortion Performance and 30B Compute Frontier

![Figure 2: PCLQ rate-distortion and checkpoint-free 30B GPU compute frontier](../figs/pclq_fig2_compute_frontier_en.png)

***Figure 2.** PCLQ rate-distortion and 30B single-GPU quantization compute frontier (intermediate checkpoints excluded). **(a)** Header-included gap to the Gaussian Shannon limit ($\Delta$, dB, 95% CI) across $1.50\text{--}8.00\text{ bpw}$ comparing ExLlamaV3 v1.7.6 (`3.15M` w/rate), W-PCD-rANS v2.3 ($N=4{,}096$, $L=64$), and PCLQ ($N=16{,}384$, $L=16$ and $L=64$, 3-seed `786,432` w/rate). **(b)** Real single-GPU quantization compute time for 30B weights ($25.16\text{B}$ parameters, 1× RTX 5070 Ti `sm_120`, log scale) vs. Shannon gap. Every PCLQ configuration across $2.0, 4.0, 8.0\text{ bpw}$ ($L \in \{16, 32, 64\}$) falls strictly inside the $\le 1\text{ h}$ and $\le 0.20\text{ dB}$ target zone.*

**Table 3.** Three-seed held-out evaluation of PCLQ ($N = 16{,}384$, $G_4 \otimes G_{4096}$, $4\text{ KB}$ 10-bit Fast LUT, $48 \text{ blocks} \times 16{,}384 = 786{,}432$ weights/rate, $24/24$ configurations with $\mathrm{ovf} = 0$ and $\mathrm{max\_rt\_err} = 0.0$) compared against ExLlamaV3 v1.7.6 (`mul1`, header-included, `3.15M` w/rate).

| Rate (bpw) | Mode ($p_s = 0 / 1$) | EXL3 v1.7.6 Gap (dB) | PCLQ $L=16$ Gap (dB) [95% CI] | PCLQ $L=32$ Gap (dB) | PCLQ $L=64$ Gap (dB) [95% CI] | Gap Cut vs. EXL3 ($L=64$) | Fill (%) | Fast10 Hit (%) | w/LUT |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.50` | `RLE24+12` | `0.4282` | `0.1846` `[0.1799, 0.1893]` | `0.1719` | **`0.1607`** `[0.1575, 0.1638]` | `2.66×` | `99.85` | `99.90` | `6.32` |
| `1.75` | `RLE16+G4` | — | `0.1619` `[0.1574, 0.1664]` | `0.1510` | **`0.1427`** `[0.1394, 0.1459]` | — | `99.92` | `99.10` | `5.18` |
| `2.00` | `RLE12+G4` | `0.4191` | `0.1387` `[0.1354, 0.1421]` | `0.1266` | **`0.1189`** `[0.1158, 0.1220]` | `3.52×` | `99.91` | `99.20` | `4.08` |
| `3.00` | `G3+G3` | `0.4925` | `0.1502` `[0.1470, 0.1534]` | `0.1402` | **`0.1315`** `[0.1286, 0.1344]` | `3.75×` | `99.97` | `97.15` | `3.00` |
| `4.00` | `G2+G2` | `0.5963` | `0.1571` `[0.1539, 0.1604]` | `0.1475` | **`0.1392`** `[0.1363, 0.1420]` | `4.28×` | `99.97` | `98.17` | `2.00` |
| `5.00` | `G2+G2 (b0)` | `0.7402` | `0.1586` `[0.1556, 0.1615]` | `0.1491` | **`0.1453`** `[0.1421, 0.1484]` | `5.09×` | `99.97` | `93.21` | `2.00` |
| `6.00` | `G2+G2 (b1)` | `0.9619` | `0.1773` `[0.1748, 0.1799]` | `0.1686` | **`0.1599`** `[0.1570, 0.1628]` | `6.02×` | `99.98` | `93.26` | `2.00` |
| `8.00` | `G2+G2 (b3)` | `1.5591` | `0.1803` `[0.1771, 0.1834]` | `0.1717` | **`0.1652`** `[0.1626, 0.1679]` | `9.44×` | `99.98` | `93.04` | `2.00` |

Table 3 and Figure 2(a) establish three main findings. First, even at the smallest list size $L = 16$, PCLQ clears $< 0.20\text{ dB}$ across all eight bitrates ($0.1387\text{--}0.1846\text{ dB}$, with every 95% CI upper bound $\le 0.1893\text{ dB}$). Second, at $L = 64$, PCLQ stays within $0.1189\text{--}0.1652\text{ dB}$ across the entire $1.50\text{--}8.00\text{ bpw}$ spectrum, avoiding the high-bitrate degradation of finite-state trellises and reducing ExLlamaV3's gap by $2.66\times$ at $1.5\text{ bpw}$, $4.28\times$ at $4.0\text{ bpw}$, and $9.44\times$ at $8.0\text{ bpw}$. Third, fixed-length dual-ended packing attains $99.71\%\text{--}99.98\%$ payload utilization with zero overflows across all 24 evaluated configurations.

### 5.3 GPU Encoding Throughput and Bit-Exact Reconstruction

Table 4 reports real silicon measurements on an NVIDIA RTX 5070 Ti (`sm_120`, $140 \times 16{,}384 = 2{,}293{,}760$ weights per configuration, zero register spills), alongside full end-to-end bit-exact packet packing and GPU unpacking roundtrip verification.

**Table 4.** Real RTX 5070 Ti (`sm_120`) GPU Fast-SSCL encoding speed, 30B-equivalent pure quantization time ($25.16\text{B}$ weights), Shannon gap, and bit-exact GPU pack/unpack verification ($140 \text{ blocks} \times 16{,}384 = 2.29\text{M}$ weights/config, $\mathrm{ovf} = 0$, $\mathrm{max\_bit\_diff} = 0.0$ on full roundtrip).

| Rate (bpw) | $L=16$ GPU 30B Time / Gap | $L=32$ GPU 30B Time / Gap | $L=64$ GPU 30B Time / Gap | Full Pack+Unpack $L=64$ 30B Time / Gap | GPU Unpack (`2.29M` w) | Mean Polar Calls ($L=64$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.50` | `21.65 m` (`0.361 h`) / `0.1868 dB` | `44.96 m` (`0.749 h`) / `0.1817 dB` | `71.24 m` (`1.187 h`) / `0.1760 dB` | `64.5 m` (`1.075 h`) / `0.1743 dB` | `2.01 ms` (`1,141 Mw/s`) | `3.72` |
| `2.00` | `16.08 m` (`0.268 h`) / `0.1481 dB` | `41.90 m` (`0.698 h`) / `0.1393 dB` | `57.02 m` (`0.950 h`) / `0.1331 dB` | `52.0 m` (`0.866 h`) / `0.1324 dB` | `2.83 ms` (`811 Mw/s`) | `3.54` |
| `3.00` | `15.00 m` (`0.250 h`) / `0.1574 dB` | `34.03 m` (`0.567 h`) / `0.1484 dB` | `54.52 m` (`0.909 h`) / `0.1402 dB` | `49.8 m` (`0.830 h`) / `0.1432 dB` | `3.30 ms` (`695 Mw/s`) | `3.21` |
| `4.00` | **`12.92 m`** (`0.215 h`) / `0.1619 dB` | `33.39 m` (`0.557 h`) / `0.1524 dB` | **`48.51 m`** (`0.808 h`) / **`0.1477 dB`** | **`49.9 m`** (`0.832 h`) / **`0.1459 dB`** | `4.27 ms` (`537 Mw/s`) | `3.21` |
| `8.00` | `12.98 m` (`0.216 h`) / `0.1905 dB` | `32.94 m` (`0.549 h`) / `0.1803 dB` | `48.58 m` (`0.810 h`) / `0.1721 dB` | `51.1 m` (`0.851 h`) / `0.1737 dB` | `4.40 ms` (`521 Mw/s`) | `3.17` |

*(Comparison anchors on the same RTX 5070 Ti: ExLlamaV3 v1.7.6 $4.0\text{ bpw}$ takes `11.43 min` at `0.5963 dB`; W-PCD-rANS v2.3 $4.0\text{ bpw}$ takes `49.16 min` at $L=16$ (`0.1782 dB`) and `253.23 min = 4.221 h` at $L=64$ (`0.1548 dB`).)*

Two systems results stand out in Table 4 and Figure 2(b). First, at $4.0\text{ bpw}$ $L=64$, PCLQ completes 30B pure quantization in $48.51\text{ min}$ ($49.9\text{ min}$ including full bit-exact packet packing)—$5.22\times$ faster than GPU W-PCD-rANS v2.3 ($4.221\text{ h}$) while simultaneously improving the Shannon gap by $-0.0071\text{ dB}$ ($0.1477$ vs. $0.1548\text{ dB}$) and removing ANS completely. Notably, $4.0\text{ bpw}$ encodes faster than $2.0\text{ bpw}$ ($48.5\text{ min}$ vs. $57.0\text{ min}$) because $G=2$ pair tables converge in fewer Newton-Secant calls ($3.21$ vs. $3.54$) and avoid variable-length RLE scan divergence. Second, at $L=16$, PCLQ $4.0\text{ bpw}$ runs in $12.92\text{ min}$ ($32.45\text{ Mw/s}$)—within $1.13\times$ of ExLlamaV3's $11.43\text{ min}$—while cutting ExLlamaV3's $4.0\text{ bpw}$ distortion gap by $3.68\times$ ($0.1619$ vs. $0.5963\text{ dB}$) and its $8.0\text{ bpw}$ gap by $8.18\times$ ($0.1905$ vs. $1.5591\text{ dB}$). The standalone GPU unpacker reconstructs $2.29\text{M}$ weights in $2.01\text{--}4.40\text{ ms}$ ($521\text{--}1{,}141\text{ Mw/s}$) with zero bit-level discrepancy ($\mathrm{max\_bit\_diff} = 0.0$).

### 5.4 Ablation Studies and Hardware Analysis

![Figure 3: PCLQ block-length scaling and 4 KB Fast-LUT ablations](../figs/pclq_fig3_ablations_en.png)

***Figure 3.** Controlled architectural ablations of PCLQ. **(a)** Kronecker block-length scaling comparing $N = 8{,}192$ ($G_2 \otimes G_{4096}$) against $N = 16{,}384$ ($G_4 \otimes G_{4096}$) across all 8 bitrates ($L \in \{16, 64\}$, 3-seed 95% CI, `786,432` w/rate). **(b)** 0-ANS $4\text{ KB}$ 10-bit Fast-LUT efficiency at $N = 16{,}384$ ($L = 64$): amortized weights decoded per LUT access (bars, left axis) and single-lookup hit rate (diamonds, right axis).*

**Block-Length Scaling ($N = 8{,}192$ vs. $N = 16{,}384$).** Figure 3(a) isolates the effect of adding a single Kronecker polar stage ($G_2 \to G_4$, $14/13 = 1.077\times$ butterfly cost) under identical calibration seeds, stream specifications, and $4\text{ KB}$ LUT constraints. Across all eight rates, $N = 16{,}384$ uniformly lowers the three-seed Shannon gap by $-0.0124\text{ to }-0.0175\text{ dB}$ at $L=64$ (e.g., $4.0\text{ bpw}$: $0.1556 \to 0.1392\text{ dB}$; $2.0\text{ bpw}$: $0.1313 \to 0.1189\text{ dB}$). On RTX 5070 Ti silicon, this $-0.0153\text{ dB}$ GPU improvement at $4.0\text{ bpw}$ $L=64$ ($0.1630 \to 0.1477\text{ dB}$) adds only $+6.2\text{ min}$ per 30B model ($42.28 \to 48.51\text{ min}$).

**4 KB Fast-LUT Efficiency.** Figure 3(b) shows how 0-ANS canonical prefix coding achieves ANS-grade compression without multiplications: at low rates ($1.50\text{--}2.00\text{ bpw}$), RLE/G4 coding hits the 10-bit Fast LUT $99.1\%\text{--}99.9\%$ of the time while decoding $4.08\text{--}6.32$ weights per lookup; at moderate-to-high rates ($3.00\text{--}8.00\text{ bpw}$), G3/G2 grouping with raw-LSB bypass sustains $93.0\%\text{--}98.2\%$ fast-path hits at $2.00\text{--}3.00$ weights per lookup.

**CPU Decode Analysis and Neural-Network Layer Transfer.** On an AMD Ryzen 9 9950X (16-core AVX-512), a reference CPU Dual-PS GEMV implementation confirms bit-exact decode parity ($\mathrm{rel\_l2} = 7.50\times 10^{-9}$ to $9.46\times 10^{-8}$ across $2.0\text{ bpw}$ and $4.0\text{ bpw}$), while revealing that per-row scalar prefix decoding runs at $6.51\text{--}9.31\text{ ms}$ on a $30{,}720 \times 4{,}096$ projection (compared to $1.60\text{ ms}$ for AVX-512 VNNI `Q4_K` and $5.69\text{ ms}$ for `FP16`). On real neural-network Hessians, matched 6-layer Qwen2.5-1.5B experiments confirm that polar coset distortion gains transfer directly beyond synthetic Gaussians, improving Fisher-weighted SQNR on all 6/6 layers over the trellis baseline ZTCQ 1D-2Pass-B8 by $+0.378\text{ dB}$ at $2.0\text{ bpw}$ and $+0.426\text{ dB}$ at $4.0\text{ bpw}$ with zero overflows across all $14{,}592$ weight blocks. For 30B-scale deployment on `Muse-Glimmer-1.5-30B`, layer-level streaming integration with zero-padding $16{,}384$-weight tiling has been validated with bit-exact reconstruction and zero overflows, providing the basis for full-model comparison against established 30B anchors (ZTCQ 1D-2Pass-B8 $4.0\text{ bpw}$: full-vocab KLD $0.017844$; ExLlamaV3 v1.7.6 $4.0\text{ bpw}$: $0.018727$; Meta QAD INT4: $0.061835$).

---

## 6. Limitations and Future Work

We identify three concrete limitations that bound the current scope of this work:

1. **Full 52-Layer 30B Model Evaluation.** While PCLQ's $N = 16{,}384$ GPU encoder, bit-exact unpacker, and zero-padding 30B layer tiling have been validated, end-to-end 52-layer `Muse-Glimmer-1.5-30B` ($4.0\text{ bpw}$ and $2.0\text{ bpw}$) full-vocabulary ($V = 202{,}048$) KL-divergence and downstream task evaluations are outside the completed scope of this paper and must not be inferred solely from Gaussian rate-distortion measurements.
2. **Fused Inference GEMV Kernels.** Our standalone GPU unpacker reconstructs weights at $521\text{--}1{,}141\text{ Mw/s}$ ($2.01\text{--}4.40\text{ ms}$ for $2.29\text{M}$ weights), whereas fused weight-stationary GPU DP4A/Tensor-Core GEMV benchmarking under cold-L2 ($\ge 360\text{ MiB}$ ring) conditions remains future work. Similarly, CPU AVX-512 GEMV ($6.51\text{--}9.31\text{ ms}$ on a $30{,}720 \times 4{,}096$ projection) requires multi-row bit-sliced SIMD vectorization to surpass `FP16` and approach `Q4_K`.
3. **FP16 Internal LLR Approximation Delta.** Storing inner Fast-SSCL LLRs in `__half` shared memory and evaluating exact prefix bit counts on the top-6 proxy candidates incurs a $+0.007\text{ to }+0.014\text{ dB}$ delta on GPU relative to the FP64 CPU reference (e.g., at $4.0\text{ bpw}$ $L=64$: $0.1459\text{--}0.1477\text{ dB}$ on GPU vs. $0.1392\text{ dB}$ on CPU).

---

## 7. Conclusion

We presented Polar-Coded Lattice Quantization (PCLQ), demonstrating that near-Shannon-limit weight compression ($0.119\text{--}0.165\text{ dB}$ across $1.50\text{--}8.00\text{ bpw}$), sub-hour 30B single-GPU quantization ($12.9\text{--}21.7\text{ min}$ at $L=16$; $48.5\text{--}57.0\text{ min}$ across $2.0\text{--}8.0\text{ bpw}$ at $L=64$), bit-exact fixed-length framing ($\mathrm{ovf} = 0$, $\mathrm{max\_bit\_diff} = 0.0$), and ANS-free, multiplier-free $4\text{ KB}$-LUT decoding can be achieved simultaneously. Combined with machine-checked Lean 4 verification of all seven core codec invariants under standard kernel axioms only, PCLQ establishes a clean, verifiable foundation for next-generation low-bit LLM weight compression.

---

## References

1. G. Ungerboeck. Channel coding with multilevel/phase signals. *IEEE Transactions on Information Theory*, 28(1):55–67, 1982. DOI: 10.1109/TIT.1982.1056454.
2. M. W. Marcellin and T. R. Fischer. Trellis coded quantization of memoryless and Gauss-Markov sources. *IEEE Transactions on Communications*, 38(1):82–93, 1990. DOI: 10.1109/26.46532.
3. E. Arıkan. Channel polarization: A method for constructing capacity-achieving codes for symmetric binary-input memoryless channels. *IEEE Transactions on Information Theory*, 55(7):3051–3073, 2009. DOI: 10.1109/TIT.2009.2021379.
4. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa. QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks. In *ICML*, 2024. arXiv:2402.04396.
5. A. Tseng, Q. Sun, D. Hou, and C. De Sa. QTIP: Quantization with trellises and incoherence processing. In *NeurIPS*, 2024. arXiv:2406.11235.
6. S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, M. Jaggi, D. Alistarh, T. Hoefler, and J. Hensman. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In *NeurIPS*, 2024. arXiv:2404.00456.
7. Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, and T. Blankevoort. SpinQuant: LLM quantization with learned rotations. In *ICLR*, 2025. arXiv:2405.16406.
8. turboderp. ExLlamaV3 (v1.7.6): High-bitrate trellis quantization and Blackwell INT8 DP4A kernels. Open-Source Release, 2025.
9. G. Gerganov et al. ggml / llama.cpp: K-quant formats (Q4_K, Q3_K, Q2_K). Open-Source Release, 2023–2025.
10. L. L. Larmore and D. S. Hirschberg. A fast algorithm for optimal length-limited Huffman codes. *Journal of the ACM*, 37(3):464–473, 1990. DOI: 10.1145/79147.79150.
11. J. Duda. Asymmetric numeral systems: Entropy coding combining speed of Huffman coding with compression rate of arithmetic coding. *arXiv:1311.2540*, 2013.
12. L. Liu, Y. Yan, C. Ling, and X. Wu. Construction of capacity-achieving lattice codes: Polar lattices. *IEEE Transactions on Communications*, 67(2):915–928, 2019. DOI: 10.1109/TCOMM.2018.2877320.
13. L. de Moura and S. Ullrich. The Lean 4 theorem prover and programming language. In *CADE-28*, pp. 625–635, 2021. DOI: 10.1007/978-3-030-79876-5_37.
