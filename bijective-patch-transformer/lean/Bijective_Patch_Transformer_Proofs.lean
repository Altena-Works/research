/-!
# Bijective Patch Transformer (BPT): Standalone Lean 4.36.0 Formal Proofs
Zero Mathlib dependencies · Zero `sorry` · Exact algebraic & algorithmic guarantees.

Eight theorem families (35 theorems total, v0.2):
1. **BPT-1 (`bijective_patch_flatten_unflatten`, `chunkExact_all_len`)**: Exact bijectivity.
2. **BPT-2 (`cross_boundary_causal_coverage`)**: Strict causality and (2K-1) local coverage.
3. **BPT-3 (`specVerifyStep_eq_seqDecode`, `specVerifyStep_rem_lt`, `self_spec_greedy_exact_equivalence`)**:
   Bit-identical parallel self-speculative greedy decoding.
4. **BPT-4 (`global_attention_quadratic_compression`)**: Exact K^2 compression of the square sequence-length term.
5. **BPT-5 (`async_static_graph_exact_equivalence`, `graph_refines_prefix_invariant`, `graph_refines_iff_rollout_exact`, `prefix_invariant_iff_exists_oracle`)**:
   Static-graph prefix invariance, necessary-and-sufficient refinement for all-state greedy rollout exactness, and causal oracle characterization.
6. **BPT-6 (`utf8_split_window_full_recovery`, `local_window_exact`, `local_window_size`, `local_buffer_visible_iff`, `utf8_prefix_visible_iff`, `utf8_all_visible_iff`, `utf8_final_iff_all`, `utf8_all_prefix_recovery`, `utf8_sharp_counterexample`, `utf8_uniform_iff`, `utf8_rfc3629_recovery`, `utf8_rfc3629_uniform_iff`)**:
   Exact half-open causal window indexing, per-offset/all-continuation prefix visibility iff, constructive worst-case sharpness counterexample, uniform threshold `K >= m - 1`, and RFC 3629 `K >= 3` iff corollary.
7. **BPT-7 (`async_vs_spec_crossover_iff`, `offset_crossover_iff`, `latency_shift`, `bpt_global_le_local_cube_law`, `score_eq`, `compare_widths`, `optimal_width_iff`)**:
   Generalized decoder-offset latency crossover (including rational mean passes and exact ties), observational non-identifiability of latency decompositions, and exact discrete global optimality of dimension-weighted causal attention patch widths.
8. **BPT-8 (`meanpool_swap_collision`, `concat_pair_injective`, `pool_perm`, `concat_inj`, `projected_iff`)**:
   Arbitrary-length permutation invariance of symmetric pooling, ordered concatenation injectivity, and necessary-and-sufficient projected encoder injectivity.
-/

namespace BijectivePatchTransformer

/-! ## Theorem BPT-1: Bijective Fixed-Width K-Byte Patching (Lossless Round-Trip) -/
section TheoremBPT1

/-- Split a list into fixed-width chunks of size `K` (given `m` chunks). -/
def chunkExact {α : Type} (K : Nat) : Nat → List α → List (List α)
  | 0, _ => []
  | m + 1, xs => xs.take K :: chunkExact K m (xs.drop K)

/-- Flatten a list of patches back into a raw byte stream. -/
def flattenPatches {α : Type} : List (List α) → List α
  | [] => []
  | p :: ps => p ++ flattenPatches ps

/-- Theorem BPT-1a (Exact Lossless Flattening):
    For any byte stream `xs` of length `m * K`, chunking into `m` patches of width `K`
    and flattening recovers `xs` identically (zero byte loss, zero vocabulary). -/
theorem bijective_patch_flatten_unflatten {α : Type} (K m : Nat) (xs : List α)
    (h : xs.length = m * K) :
    flattenPatches (chunkExact K m xs) = xs := by
  induction m generalizing xs with
  | zero =>
    simp only [Nat.zero_mul] at h
    cases xs with
    | nil => rfl
    | cons _ _ => simp at h
  | succ k ih =>
    have h_len : (xs.drop K).length = k * K := by
      simp only [List.length_drop, h, Nat.succ_mul]
      omega
    simp only [chunkExact, flattenPatches]
    rw [ih (xs.drop K) h_len]
    exact List.take_append_drop K xs

/-- Theorem BPT-1b (Uniform Patch Width):
    Every patch emitted by `chunkExact K m xs` has exact length `K`. -/
theorem chunkExact_all_len {α : Type} (K m : Nat) (xs : List α)
    (h : xs.length = m * K) :
    ∀ p ∈ chunkExact K m xs, p.length = K := by
  induction m generalizing xs with
  | zero =>
    intro p hp; simp [chunkExact] at hp
  | succ k ih =>
    intro p hp
    simp only [chunkExact, List.mem_cons] at hp
    rcases hp with rfl | hrest
    · simp only [List.length_take, h, Nat.succ_mul]
      omega
    · have h_len : (xs.drop K).length = k * K := by
        simp only [List.length_drop, h, Nat.succ_mul]
        omega
      exact ih (xs.drop K) h_len p hrest

end TheoremBPT1

/-! ## Theorem BPT-2: Cross-Boundary Local Window Strict Causality & Coverage -/
section TheoremBPT2

/-- Local window length `2K - 1` covers previous patch `[0..K-1]` and current prefix `[K..2K-2]`. -/
theorem cross_boundary_causal_coverage (K j : Nat) (hK : K ≥ 1) (hj : j < K) :
    let pos := (K - 1) + j
    pos < 2 * K - 1 ∧
    pos + 1 = K + j ∧
    ∀ prev_idx : Nat, prev_idx < K → prev_idx ≤ pos := by
  refine ⟨?_, ?_, ?_⟩
  · omega
  · omega
  · intro prev_idx hp; omega

end TheoremBPT2

/-! ## Theorem BPT-3: Exact Bit-Identical Self-Speculative Parallel Greedy Decoding -/
section TheoremBPT3

/-- Abstract autoregressive step oracle `nextByte prefix` returning the exact greedy next byte. -/
def seqDecode (nextByte : List Nat → Nat) : Nat → List Nat → List Nat
  | 0, acc => acc
  | n + 1, acc => seqDecode nextByte n (acc ++ [nextByte acc])

/-- One verification pass of parallel self-speculative decoding:
    Given accepted prefix `acc` and a proposed draft suffix `draft`, returns the longest
    verified prefix plus the first corrected byte (guaranteed to advance by ≥ 1 byte). -/
def specVerifyStep (nextByte : List Nat → Nat) : List Nat → List Nat → List Nat × List Nat
  | acc, [] => (acc, [])
  | acc, d :: ds =>
    let pred := nextByte acc
    if pred == d then
      specVerifyStep nextByte (acc ++ [d]) ds
    else
      (acc ++ [pred], ds)

/-- Key Lemma: A single parallel verification pass `specVerifyStep` consumes `m ≤ draft.length`
    bytes and produces the EXACT prefix of `seqDecode nextByte draft.length acc`! -/
theorem specVerifyStep_eq_seqDecode (nextByte : List Nat → Nat) (acc draft : List Nat) :
    let res := specVerifyStep nextByte acc draft
    res.1.length + res.2.length = acc.length + draft.length ∧
    seqDecode nextByte res.2.length res.1 = seqDecode nextByte draft.length acc := by
  induction draft generalizing acc with
  | nil =>
    simp [specVerifyStep, seqDecode]
  | cons d ds ih =>
    simp only [specVerifyStep]
    by_cases h : (nextByte acc == d) = true
    · simp only [h, ↓reduceIte]
      have h_eq : nextByte acc = d := beq_iff_eq.mp h
      have ih_spec := ih (acc ++ [d])
      refine ⟨?_, ?_⟩
      · have hlen := ih_spec.1
        simp only [List.length_append, List.length_cons, List.length_nil] at hlen ⊢
        omega
      · have hseq := ih_spec.2
        simp only [seqDecode, List.length_cons, h_eq]
        exact hseq
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      refine ⟨?_, ?_⟩
      · simp only [List.length_append, List.length_cons, List.length_nil]
        omega
      · simp only [seqDecode, List.length_cons]

/-- Full multi-pass self-speculative loop with fuel `k` (terminates in `≤ draft.length` passes). -/
def specDecodeLoop (nextByte : List Nat → Nat) : Nat → List Nat → List Nat → List Nat
  | 0, acc, _ => acc
  | _ + 1, acc, [] => acc
  | fuel + 1, acc, d :: ds =>
    let res := specVerifyStep nextByte acc (d :: ds)
    specDecodeLoop nextByte fuel res.1 res.2

/-- Strict decrease of remaining draft length on non-empty input. -/
theorem specVerifyStep_rem_lt (nextByte : List Nat → Nat) (acc : List Nat) (d : Nat) (ds : List Nat) :
    (specVerifyStep nextByte acc (d :: ds)).2.length ≤ ds.length := by
  induction ds generalizing acc d with
  | nil =>
    rw [specVerifyStep]
    by_cases h : (nextByte acc == d) = true <;> simp [h, specVerifyStep]
  | cons d2 ds2 ih =>
    rw [specVerifyStep]
    by_cases h : (nextByte acc == d) = true
    · simp only [h, ↓reduceIte]
      have hle := ih (acc ++ [d]) d2
      simp only [List.length_cons]
      omega
    · simp [h]

/-- Theorem BPT-3 (Exact Lossless Self-Speculative Equivalence):
    For ANY draft sequence `draft` of length `K` and fuel `≥ K`, parallel draft-and-verify
    decoding produces the **100% bit-identical** byte sequence as sequential autoregressive
    decoding (`0.000` BPB degradation). -/
theorem self_spec_greedy_exact_equivalence (nextByte : List Nat → Nat) (fuel : Nat)
    (acc draft : List Nat) (hfuel : draft.length ≤ fuel) :
    specDecodeLoop nextByte fuel acc draft = seqDecode nextByte draft.length acc := by
  induction fuel generalizing acc draft with
  | zero =>
    cases draft with
    | nil => simp [specDecodeLoop, seqDecode]
    | cons _ _ => simp at hfuel
  | succ f ih =>
    cases draft with
    | nil => simp [specDecodeLoop, seqDecode]
    | cons d ds =>
      simp only [specDecodeLoop]
      have hstep := specVerifyStep_eq_seqDecode nextByte acc (d :: ds)
      have hrem := specVerifyStep_rem_lt nextByte acc d ds
      have hrem_f : (specVerifyStep nextByte acc (d :: ds)).2.length ≤ f := by
        simp only [List.length_cons] at hfuel
        omega
      rw [ih (specVerifyStep nextByte acc (d :: ds)).1 (specVerifyStep nextByte acc (d :: ds)).2 hrem_f]
      exact hstep.2

end TheoremBPT3

/-! ## Theorem BPT-4: Exact Global Step & Quadratic Self-Attention Compression -/
section TheoremBPT4

/-- Theorem BPT-4 (Quadratic Global Attention Compression):
    For byte sequence length `T = S * K`, global step count drops by exact factor `K`
    and global attention pairs `S^2` satisfy `S^2 * K^2 = T^2` (exact `K^2`-fold reduction). -/
theorem global_attention_quadratic_compression (S K : Nat) :
    (S * K) * (S * K) = (S * S) * (K * K) := by
  grind

end TheoremBPT4

/-! ## Theorem BPT-5 (v0.2): Sync-Free Async Static-Window Rollout Bit-Equivalence -/
section TheoremBPT5

/-- Sync-free static-window in-place step: given an abstract static buffer `buf` whose active
    causal prefix has length `pLen` and total allocated length `>= pLen + rem`, an async
    static-graph rollout advances `buf` by writing `nextByte (buf.take pLen)` at slot `pLen`
    for `rem` unrolled steps with zero host-device control-flow branches. -/
def writeAt (idx val : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs =>
      match idx with
      | 0 => val :: xs
      | k + 1 => x :: writeAt k val xs

private theorem take_writeAt_append (val : Nat) :
    ∀ (idx : Nat) (buf : List Nat), idx < buf.length →
      (writeAt idx val buf).take (idx + 1) = buf.take idx ++ [val]
  | 0, x :: xs, _ => by simp [writeAt]
  | k + 1, x :: xs, hlt => by
      simp only [List.length_cons] at hlt
      have ih := take_writeAt_append val k xs (by omega)
      simp only [writeAt, List.take_succ_cons, List.cons_append, ih]
  | _, [], hlt => by simp at hlt

private theorem writeAt_length (val : Nat) :
    ∀ (idx : Nat) (buf : List Nat), (writeAt idx val buf).length = buf.length
  | 0, [] => rfl
  | 0, _ :: _ => rfl
  | k + 1, [] => rfl
  | k + 1, _ :: xs => by
      simp only [writeAt, List.length_cons, writeAt_length val k xs]

/-- Unrolled `rem`-step Sync-Free Async Static-Graph rollout over a fixed-size buffer. -/
def asyncStaticLoop (nextByte : List Nat → Nat) : Nat → Nat → List Nat → List Nat
  | 0, _, buf => buf
  | rem + 1, pLen, buf =>
      let b := nextByte (buf.take pLen)
      asyncStaticLoop nextByte rem (pLen + 1) (writeAt pLen b buf)

/-- Theorem BPT-5 (Exact Bit-Identity of Sync-Free Async Static-Graph Rollout):
    For any static buffer of allocated length `>= pLen + rem`, running `rem` unrolled
    branchless in-place CUDAGraph steps produces a prefix 100% bit-identical to
    `seqDecode nextByte rem (buf.take pLen)` (0.000 BPB loss). -/
theorem async_static_graph_exact_equivalence (nextByte : List Nat → Nat) :
    ∀ (rem pLen : Nat) (buf : List Nat), pLen + rem ≤ buf.length →
      (asyncStaticLoop nextByte rem pLen buf).take (pLen + rem) =
        seqDecode nextByte rem (buf.take pLen)
  | 0, pLen, buf, _ => by simp [asyncStaticLoop, seqDecode]
  | rem + 1, pLen, buf, hcap => by
      simp only [asyncStaticLoop, seqDecode]
      have hlt : pLen < buf.length := by omega
      have hlen : (writeAt pLen (nextByte (buf.take pLen)) buf).length = buf.length :=
        writeAt_length _ pLen buf
      have hcap' : (pLen + 1) + rem ≤ (writeAt pLen (nextByte (buf.take pLen)) buf).length := by
        omega
      have ih := async_static_graph_exact_equivalence nextByte rem (pLen + 1)
        (writeAt pLen (nextByte (buf.take pLen)) buf) hcap'
      have hidx : pLen + (rem + 1) = (pLen + 1) + rem := by omega
      rw [hidx, ih, take_writeAt_append _ pLen buf hlt]

/-- Fixed-shape static graph receiving the length-`(K - 1)` working prefix `buf.take (K - 1)`
    (which contains both committed prefix bytes `< j` and uncommitted suffix bytes `>= j`)
    and returning the greedy byte prediction at slot `j`. -/
abbrev StaticGraph := List Nat → Nat → Nat

/-- Prediction of a fixed-shape static graph `G` at position `j` from a full length-`K` buffer. -/
def graphPred (G : StaticGraph) (K : Nat) (buf : List Nat) (j : Nat) : Nat :=
  G (buf.take (K - 1)) j

/-- Prefix invariance (causal non-interference): modifying any uncommitted suffix byte `>= j`
    leaves `graphPred G K buf j` unchanged. -/
def PrefixInvariant (G : StaticGraph) (K : Nat) : Prop :=
  ∀ (x y : List Nat) (j : Nat),
    x.length = K →
    y.length = K →
    j < K →
    x.take j = y.take j →
    graphPred G K x j = graphPred G K y j

/-- Pointwise refinement: at every slot `j < K` and every length-`K` buffer `x`,
    the fixed-shape static graph agrees with the sequential greedy oracle `f` on `x.take j`. -/
def GraphRefines (G : StaticGraph) (f : List Nat → Nat) (K : Nat) : Prop :=
  ∀ (x : List Nat) (j : Nat),
    x.length = K →
    j < K →
    graphPred G K x j = f (x.take j)

/-- Actual fixed-shape asynchronous rollout passing `buf.take (K - 1)` (including uncommitted
    suffix slots) to the captured static graph `G` at each step `j` and writing `buf[j]`. -/
def graphRollout (G : StaticGraph) (K : Nat) : Nat → Nat → List Nat → List Nat
  | 0, _, buf => buf
  | n + 1, j, buf =>
      let b := graphPred G K buf j
      graphRollout G K n (j + 1) (writeAt j b buf)

/-- All-state rollout exactness: from every length-`K` intermediate buffer `buf`, starting slot `j`,
    and admissible step count `r` (`j + r <= K`), `graphRollout` matches `seqDecode f r`. -/
def RolloutExact (G : StaticGraph) (f : List Nat → Nat) (K : Nat) : Prop :=
  ∀ (buf : List Nat) (j r : Nat),
    buf.length = K →
    j + r ≤ K →
    (graphRollout G K r j buf).take (j + r) = seqDecode f r (buf.take j)

/-- Theorem BPT-5a (Refinement Implies Uncommitted-Suffix Invariance):
    Any static graph refining a prefix oracle `f` is invariant to all modifications of uncommitted
    suffix slots `>= j`. -/
theorem graph_refines_prefix_invariant (G : StaticGraph) (f : List Nat → Nat) (K : Nat)
    (href : GraphRefines G f K) :
    PrefixInvariant G K := by
  intro x y j hx hy hj htake
  rw [href x j hx hj, href y j hy hj, htake]

private theorem graphRollout_exact_of_refines (G : StaticGraph) (f : List Nat → Nat) (K : Nat)
    (href : GraphRefines G f K) :
    ∀ (r j : Nat) (buf : List Nat), buf.length = K → j + r ≤ K →
      (graphRollout G K r j buf).take (j + r) = seqDecode f r (buf.take j)
  | 0, j, buf, _, _ => by simp [graphRollout, seqDecode]
  | r + 1, j, buf, hlen, hcap => by
      simp only [graphRollout, seqDecode]
      have hjK : j < K := by omega
      have hlt : j < buf.length := by omega
      have hb : graphPred G K buf j = f (buf.take j) := href buf j hlen hjK
      have hlen' : (writeAt j (graphPred G K buf j) buf).length = K := by
        rw [writeAt_length, hlen]
      have hcap' : (j + 1) + r ≤ K := by omega
      have ih := graphRollout_exact_of_refines G f K href r (j + 1)
        (writeAt j (graphPred G K buf j) buf) hlen' hcap'
      have hidx : j + (r + 1) = (j + 1) + r := by omega
      rw [hidx, ih, take_writeAt_append _ j buf hlt, hb]

/-- Theorem BPT-5b (Necessary and Sufficient Condition for Exact Static-Graph Rollout):
    Pointwise refinement `GraphRefines G f K` is BOTH necessary and sufficient for
    `graphRollout G K` to agree with sequential greedy decoding `seqDecode f` from every
    admissible intermediate buffer state `(buf, j, r)`. -/
theorem graph_refines_iff_rollout_exact (G : StaticGraph) (f : List Nat → Nat) (K : Nat) :
    GraphRefines G f K ↔ RolloutExact G f K := by
  constructor
  · intro href buf j r hlen hcap
    exact graphRollout_exact_of_refines G f K href r j buf hlen hcap
  · intro hexact x j hx hj
    have h1 := hexact x j 1 hx (by omega)
    simp only [graphRollout, seqDecode] at h1
    have hlt : j < x.length := by omega
    rw [take_writeAt_append _ j x hlt] at h1
    have hcons : [graphPred G K x j] = [f (x.take j)] := List.append_cancel_left h1
    exact (List.cons.inj hcons).1

/-- Theorem BPT-5c (Causal Oracle Characterization of Prefix-Invariant Static Graphs):
    A fixed-shape static graph `G` is invariant to uncommitted suffix bytes iff there exists
    a prefix-only sequential greedy oracle `f` that `G` refines (and hence exactly rolls out). -/
theorem prefix_invariant_iff_exists_oracle (G : StaticGraph) (K : Nat) :
    PrefixInvariant G K ↔ ∃ f : List Nat → Nat, GraphRefines G f K := by
  constructor
  · intro hpi
    refine ⟨fun p => graphPred G K (p ++ List.replicate (K - p.length) 0) p.length, ?_⟩
    intro x j hx hj
    let p := x.take j
    have hp_len : p.length = j := by
      simp only [p, List.length_take]
      omega
    let y := p ++ List.replicate (K - p.length) 0
    have hy_len : y.length = K := by
      simp only [y, List.length_append, List.length_replicate, hp_len]
      omega
    have htake : x.take j = y.take j := by
      have hyl : y.take p.length = p := List.take_left' rfl
      rw [hp_len] at hyl
      exact hyl.symm
    have hinv := hpi x y j hx hy_len hj htake
    simpa only [p, y, hp_len] using hinv
  · rintro ⟨f, hf⟩
    exact graph_refines_prefix_invariant G f K hf

end TheoremBPT5

/-! ## Theorem BPT-6 (v0.2): Sharp Multi-Byte UTF-8 Cross-Boundary Full Recovery -/
section TheoremBPT6

/-- Theorem BPT-6 (Sharp UTF-8 Cross-Boundary Recovery Criterion):
    For any multi-byte character of byte length `m >= 1` spanning `[s, s + m - 1]` whose final
    byte lies in patch `pEnd = (s + m - 1) / K`, whenever `K >= m - 1` (in particular `K >= 3`
    for ALL valid 1..4-byte UTF-8 characters), the character's leading byte `s` lies inside
    the `(2K - 1)` cross-boundary local causal window `[(pEnd - 1) * K, s + m - 1]`. -/
theorem utf8_split_window_full_recovery (K m s : Nat) (_hK : 1 ≤ K) (hm : 1 ≤ m)
    (hsharp : m - 1 ≤ K) :
    let pEnd := (s + m - 1) / K
    (pEnd - 1) * K ≤ s := by
  dsimp only
  have hdiv : ((s + m - 1) / K) * K ≤ s + m - 1 := Nat.div_mul_le_self (s + m - 1) K
  cases hp : (s + m - 1) / K with
  | zero => simp
  | succ p =>
      rw [hp] at hdiv
      simp only [Nat.add_sub_cancel]
      rw [Nat.succ_mul] at hdiv
      omega

/-- Left endpoint `L_K(t) = (t / K - 1) * K` (truncated at `0` for patch `0`) of the
    half-open local causal window `[L_K(t), t)` predicting byte at absolute position `t`. -/
def localStart (K t : Nat) : Nat :=
  (t / K - 1) * K

/-- Direct local causal byte visibility: absolute byte index `i` lies inside `[L_K(t), t)`
    (strictly excluding the predicted target byte `t` and all future bytes `> t`). -/
def LocalVisible (K t i : Nat) : Prop :=
  localStart K t ≤ i ∧ i < t

/-- All preceding bytes `[s, s + j)` of a codeword starting at `s` are directly visible
    inside the local causal window when predicting byte `s + j`. -/
def Utf8PrefixVisible (K s j : Nat) : Prop :=
  ∀ i : Nat, s ≤ i → i < s + j → LocalVisible K (s + j) i

/-- Every byte position `j < m` of an `m`-byte codeword starting at `s` directly sees all
    preceding bytes of the same codeword inside its local causal window. -/
def Utf8AllVisible (K m s : Nat) : Prop :=
  ∀ j : Nat, j < m → Utf8PrefixVisible K s j

/-- Uniform codeword prefix visibility across ALL starting alignments `s : Nat`. -/
def Utf8Uniform (K m : Nat) : Prop :=
  ∀ s : Nat, Utf8AllVisible K m s

private theorem div_patch_pos (K p r : Nat) (hK : 0 < K) (hr : r < K) :
    (p * K + r) / K = p := by
  have h1 : (p * K + r) / K = (r + p * K) / K := by rw [Nat.add_comm]
  rw [h1, Nat.add_mul_div_right r p hK, Nat.div_eq_of_lt hr, Nat.zero_add]

/-- Theorem BPT-6-win1 (Exact Half-Open Local Causal Window):
    For any target byte `t = p * K + r` (`p >= 1`, `r < K`), the directly visible absolute
    indices are precisely the half-open interval `[(p - 1) * K, p * K + r)`. -/
theorem local_window_exact (K p r i : Nat) (hK : 0 < K) (_hp : 0 < p) (hr : r < K) :
    LocalVisible K (p * K + r) i ↔ (p - 1) * K ≤ i ∧ i < p * K + r := by
  unfold LocalVisible localStart
  rw [div_patch_pos K p r hK hr]

/-- Theorem BPT-6-win2 (Exact Local Window Visibility Length):
    For any target byte `t = p * K + r` (`p >= 1`, `r < K`), the visible input count is
    exactly `K + r <= 2K - 1` (bounded by the fixed `[1, 2K - 1]` buffer length). -/
theorem local_window_size (K p r : Nat) (hK : 0 < K) (hp : 0 < p) (hr : r < K) :
    p * K + r - localStart K (p * K + r) = K + r ∧ K + r ≤ 2 * K - 1 := by
  unfold localStart
  rw [div_patch_pos K p r hK hr]
  have hsub : p * K = (p - 1) * K + K := by
    have hp1 : p = (p - 1) + 1 := by omega
    calc p * K = ((p - 1) + 1) * K := by rw [← hp1]
      _ = (p - 1) * K + 1 * K := Nat.add_mul (p - 1) 1 K
      _ = (p - 1) * K + K := by rw [Nat.one_mul]
  constructor <;> omega

/-- Theorem BPT-6-win3 (Physical Buffer Index Correspondence Connecting BPT-2 and BPT-6):
    In the physical length-`(2K - 1)` cross-boundary buffer `[(p - 1) * K + u | u < 2K - 1]`,
    slot `u` is causally visible when predicting `p * K + r` iff `u <= K - 1 + r`. -/
theorem local_buffer_visible_iff (K p r u : Nat)
    (hK : 0 < K) (hp : 0 < p) (hr : r < K) (_hu : u < 2 * K - 1) :
    LocalVisible K (p * K + r) ((p - 1) * K + u) ↔ u ≤ K - 1 + r := by
  rw [local_window_exact K p r ((p - 1) * K + u) hK hp hr]
  have hsub : p * K = (p - 1) * K + K := by
    have hp1 : p = (p - 1) + 1 := by omega
    calc p * K = ((p - 1) + 1) * K := by rw [← hp1]
      _ = (p - 1) * K + 1 * K := Nat.add_mul (p - 1) 1 K
      _ = (p - 1) * K + K := by rw [Nat.one_mul]
  omega

/-- Theorem BPT-6a (Exact Per-Offset Residue Criterion):
    For any patch width `K > 0`, starting offset `s`, and intra-codeword step `j`, all
    preceding bytes `[s, s + j)` lie inside the strict causal local window of `s + j`
    iff `s % K + j < 2 * K`. -/
theorem utf8_prefix_visible_iff (K s j : Nat) (hK : 0 < K) :
    Utf8PrefixVisible K s j ↔ s % K + j < 2 * K := by
  have ha : s % K < K := Nat.mod_lt s hK
  cases j with
  | zero =>
    constructor
    · intro _; omega
    · intro _ i h1 h2; omega
  | succ j' =>
    have hq_eq : (s / K) * K + s % K = s := by
      have hm := Nat.div_add_mod s K
      rw [Nat.mul_comm] at hm
      exact hm
    have hdiv_iff : (s + (j' + 1)) / K ≤ s / K + 1 ↔ s % K + (j' + 1) < 2 * K := by
      have hlt : (s + (j' + 1)) / K < s / K + 2 ↔ s + (j' + 1) < (s / K + 2) * K :=
        Nat.div_lt_iff_lt_mul hK
      have hmul : (s / K + 2) * K = (s / K) * K + 2 * K := Nat.add_mul (s / K) 2 K
      omega
    constructor
    · intro hvis
      have hls : localStart K (s + (j' + 1)) ≤ s := (hvis s (Nat.le_refl s) (by omega)).1
      unfold localStart at hls
      have hple : (s + (j' + 1)) / K ≤ s / K + 1 := by
        by_cases hle : (s + (j' + 1)) / K ≤ s / K + 1
        · exact hle
        · have hge : s / K + 1 ≤ (s + (j' + 1)) / K - 1 := by omega
          have hmul_le : (s / K + 1) * K ≤ ((s + (j' + 1)) / K - 1) * K :=
            Nat.mul_le_mul_right K hge
          have hmul_exp : (s / K + 1) * K = (s / K) * K + K := by
            rw [Nat.add_mul, Nat.one_mul]
          omega
      exact hdiv_iff.mp hple
    · intro hmod i hsi hilt
      have hple : (s + (j' + 1)) / K ≤ s / K + 1 := hdiv_iff.mpr hmod
      have hsub_le : (s + (j' + 1)) / K - 1 ≤ s / K := Nat.sub_le_of_le_add hple
      have hmul_le : ((s + (j' + 1)) / K - 1) * K ≤ (s / K) * K :=
        Nat.mul_le_mul_right K hsub_le
      unfold LocalVisible localStart
      omega

/-- Theorem BPT-6b (All-Continuation-Byte Visibility Equivalence):
    Every continuation byte of an `m`-byte codeword starting at `s` directly sees all preceding
    bytes of the codeword iff `(s % K) + (m - 1) < 2 * K`. -/
theorem utf8_all_visible_iff (K m s : Nat) (hK : 0 < K) (hm : 0 < m) :
    Utf8AllVisible K m s ↔ s % K + (m - 1) < 2 * K := by
  constructor
  · intro hall
    exact (utf8_prefix_visible_iff K s (m - 1) hK).mp (hall (m - 1) (by omega))
  · intro hbound j hj
    apply (utf8_prefix_visible_iff K s j hK).mpr
    omega

/-- Theorem BPT-6b2 (Final-Byte Visibility Implies All-Byte Visibility):
    Because `(s % K) + j` is monotone in `j`, full codeword prefix visibility across all
    continuation steps is equivalent to prefix visibility at the final byte `m - 1`. -/
theorem utf8_final_iff_all (K m s : Nat) (hK : 0 < K) (hm : 0 < m) :
    Utf8AllVisible K m s ↔ Utf8PrefixVisible K s (m - 1) := by
  rw [utf8_all_visible_iff K m s hK hm, utf8_prefix_visible_iff K s (m - 1) hK]

/-- Theorem BPT-6c1 (Sufficiency of `K >= m - 1` for All Continuation Bytes):
    Whenever `m - 1 <= K`, every continuation step of any `m`-byte codeword at any alignment `s`
    has direct causal access to all preceding bytes of that codeword. -/
theorem utf8_all_prefix_recovery (K m s : Nat) (hK : 0 < K) (hm : 0 < m) (hsharp : m - 1 ≤ K) :
    Utf8AllVisible K m s := by
  apply (utf8_all_visible_iff K m s hK hm).mpr
  have ha : s % K < K := Nat.mod_lt s hK
  omega

/-- Theorem BPT-6c2 (Constructive Sharpness Counterexample for `K < m - 1`):
    Whenever `K < m - 1`, starting at `s = 2 * K - 1` (residue `K - 1`, with a full preceding
    patch) fails at continuation step `j = K + 1 < m`, where the leading byte drops out of
    the local causal window `[2K, 3K)`. -/
theorem utf8_sharp_counterexample (K m : Nat) (hK : 0 < K) (hsmall : K < m - 1) :
    K + 1 < m ∧
    ¬ Utf8PrefixVisible K (2 * K - 1) (K + 1) ∧
    ¬ Utf8AllVisible K m (2 * K - 1) := by
  have hmod : (2 * K - 1) % K = K - 1 := by
    have hsplit : 2 * K - 1 = (K - 1) + 1 * K := by omega
    rw [hsplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
  have hfail_step : ¬ Utf8PrefixVisible K (2 * K - 1) (K + 1) := by
    rw [utf8_prefix_visible_iff K (2 * K - 1) (K + 1) hK, hmod]
    omega
  refine ⟨by omega, hfail_step, ?_⟩
  intro hall
  exact hfail_step (hall (K + 1) (by omega))

/-- Theorem BPT-6c3 (Uniform Sharp Threshold Characterization):
    Direct local causal prefix visibility holds for ALL alignments `s` and ALL continuation
    steps `j < m` of an `m`-byte codeword iff `m - 1 <= K`. -/
theorem utf8_uniform_iff (K m : Nat) (hK : 0 < K) (hm : 0 < m) :
    Utf8Uniform K m ↔ m - 1 ≤ K := by
  constructor
  · intro hunif
    by_cases hle : m - 1 ≤ K
    · exact hle
    · have hsmall : K < m - 1 := by omega
      exact False.elim ((utf8_sharp_counterexample K m hK hsmall).2.2 (hunif (2 * K - 1)))
  · intro hsharp s
    exact utf8_all_prefix_recovery K m s hK hm hsharp

/-- Theorem BPT-6d1 (RFC 3629 Sufficiency for `K >= 3`):
    For every valid RFC 3629 UTF-8 codeword length `1 <= m <= 4` and every alignment `s`,
    `K >= 3` guarantees direct causal visibility of all preceding bytes of the codeword. -/
theorem utf8_rfc3629_recovery (K m s : Nat) (hK : 3 ≤ K) (hm : 1 ≤ m) (hmax : m ≤ 4) :
    Utf8AllVisible K m s :=
  utf8_all_prefix_recovery K m s (by omega) (by omega) (by omega)

/-- Theorem BPT-6d2 (RFC 3629 Sharp Uniform Necessary-and-Sufficient Threshold):
    Direct local causal prefix visibility holds uniformly across all RFC 3629 UTF-8 codeword
    lengths `m in {1, 2, 3, 4}` and all alignments iff `3 <= K`. -/
theorem utf8_rfc3629_uniform_iff (K : Nat) (hK : 0 < K) :
    (∀ m : Nat, 1 ≤ m → m ≤ 4 → Utf8Uniform K m) ↔ 3 ≤ K := by
  constructor
  · intro hall
    have h4 := (utf8_uniform_iff K 4 hK (by omega)).mp (hall 4 (by omega) (by omega))
    omega
  · intro hK3 m hm1 hm4 s
    exact utf8_rfc3629_recovery K m s hK3 hm1 hm4

end TheoremBPT6

/-! ## Theorem BPT-7 (v0.2): Async vs. Speculative Sync-Latency Crossover & K^3 Scaling -/
section TheoremBPT7

/-- Theorem BPT-7a (Exact Async-vs-Speculative Latency Crossover Inequality):
    For patch width `K`, speculative pass count `M <= K`, per-step graph latency `tStep`,
    and host-device sync overhead `tSync`, branchless Async CUDAGraph strictly beats
    Speculative CUDAGraph iff `(K - M) * tStep < M * tSync`. -/
theorem async_vs_spec_crossover_iff (Tfix K M tStep tSync : Nat) (hMK : M ≤ K) :
    Tfix + K * tStep < Tfix + M * (tStep + tSync) ↔ (K - M) * tStep < M * tSync := by
  have h1 : K * tStep = M * tStep + (K - M) * tStep := by
    have hs : K = M + (K - M) := by omega
    calc K * tStep
        = (M + (K - M)) * tStep := by rw [← hs]
      _ = M * tStep + (K - M) * tStep := Nat.add_mul M (K - M) tStep
  have h2 : M * (tStep + tSync) = M * tStep + M * tSync := Nat.mul_add M tStep tSync
  rw [h1, h2]
  omega

/-- Theorem BPT-7a.1 (Generalized Latency Crossover with Decoder-Specific Fixed Costs & Rational Mean Passes):
    For `N` patches requiring `P <= N * K` aggregate speculative passes (mean `M = P / N`),
    decoder-specific fixed costs `(Fa, Fs)`, assumed common replay cost `a`, and incremental
    speculative pass cost `b`, asynchronous replay is strictly faster (or tied) iff
    `N * Fa + (N * K - P) * a < (=) N * Fs + P * b`. -/
theorem offset_crossover_iff (Fa Fs K N P a b : Nat) (h : P ≤ N * K) :
    (N * Fa + (N * K) * a < N * Fs + P * (a + b) ↔
      N * Fa + (N * K - P) * a < N * Fs + P * b) ∧
    (N * Fa + (N * K) * a = N * Fs + P * (a + b) ↔
      N * Fa + (N * K - P) * a = N * Fs + P * b) := by
  have e : (N * K) * a = P * a + (N * K - P) * a := by
    rw [← Nat.add_mul, Nat.add_sub_of_le h]
  rw [e, Nat.mul_add]
  omega

/-- Theorem BPT-7a.2 (Observational Non-Identifiability of Additive Latency Decompositions):
    For any shift `d <= b`, the two distinct decompositions `(Fa + K*d, Fs, a, b)` and
    `(Fa, Fs, a + d, b - d)` produce identical asynchronous latency AND identical speculative
    latency at EVERY pass count `M`, proving end-to-end timings alone cannot separate `a` and `b`
    without an extra equality assumption on `(Fa, Fs)`. -/
theorem latency_shift (Fa Fs K a b d : Nat) (h : d ≤ b) :
    Fa + K * d + K * a = Fa + K * (a + d) ∧
    ∀ M : Nat, Fs + M * (a + b) = Fs + M * ((a + d) + (b - d)) := by
  constructor
  · rw [Nat.mul_add]
    omega
  · intro M
    rw [show a + d + (b - d) = a + b by omega]

/-- Theorem BPT-7b (Optimal Patch Width Scaling Cube Law, Cleared Denominator):
    For layer-weighted attention pair cost `Phi(T, K) = cG * (T/K)^2 + cL * T * (2K - 1)` at
    `T = S * K`, the optimality derivative condition `dPhi/dK >= 0` reduces to
    `cG * (T/K)^2 <= cL * T * K`, which holds iff `cG * S <= cL * K^2` (i.e., `cG * T <= cL * K^3`,
    giving optimal patch width `K*(T) = (cG * T / cL)^(1/3)`). -/
theorem bpt_global_le_local_cube_law (cG cL S K : Nat) (hS : 0 < S) (_hK : 0 < K) :
    cG * (S * S) ≤ cL * (S * K) * K ↔ cG * S ≤ cL * (K * K) := by
  have h1 : cG * (S * S) = (cG * S) * S := by rw [Nat.mul_assoc]
  have h2 : cL * (S * K) * K = (cL * (K * K)) * S := by
    calc cL * (S * K) * K
        = cL * ((S * K) * K) := Nat.mul_assoc cL (S * K) K
      _ = cL * (S * (K * K)) := by rw [Nat.mul_assoc S K K]
      _ = cL * ((K * K) * S) := by rw [Nat.mul_comm S (K * K)]
      _ = (cL * (K * K)) * S := by rw [← Nat.mul_assoc]
  rw [h1, h2]
  constructor
  · exact fun h => Nat.le_of_mul_le_mul_right h hS
  · exact fun h => Nat.mul_le_mul_right S h

/-- Cleared-denominator integer score `R(T, k, s) = 2*C(T, k) + 2*B*T = A*s*(s+1) + 4*B*T*k`
    for ideal dimension-weighted causal attention cost `C(T, k) = A*q(s) + B*s*q(2k - 1)`
    with `A = L_G * d_G`, `B = L_L * d_L`, and `s * k = T`. Preserves exact order over fixed `T`. -/
def score (A B T k s : Nat) : Nat :=
  A * s * (s + 1) + 4 * B * T * k

/-- Theorem BPT-7b.1 (Exact Integer Representation of Dimension-Weighted Causal Attention Cost):
    For any complete-patch factorization `s * k = T` with `k > 0`, `score A B T k s` equals
    `2 * (A * q(s) + B * s * q(2k - 1)) + 2 * B * T` with zero division or subtraction. -/
theorem score_eq (A B T k s : Nat) (hk : s * k = T) (h : 0 < k) :
    score A B T k s = A * s * (s + 1) + B * s * (2 * k - 1) * ((2 * k - 1) + 1) + 2 * B * T := by
  have hw : 2 * k - 1 + 1 = 2 * k := by omega
  unfold score
  rw [← hk, hw]
  generalize 2 * k - 1 = w at *
  grind

/-- Theorem BPT-7b.2 (Exact Pairwise Comparison of Feasible Complete-Patch Widths):
    For any two complete-patch widths `s * k = t * l = T` with `t < s` (equivalently `k < l`),
    `C(T, k) <= C(T, l)` iff `A * (s + t + 1) <= 4 * B * k * l` (and dually for `>=`, hence `=`). -/
theorem compare_widths (A B T k l s t : Nat)
    (hk : s * k = T) (hl : t * l = T) (h : t < s) :
    (score A B T k s ≤ score A B T l t ↔ A * (s + t + 1) ≤ 4 * B * k * l) ∧
    (score A B T l t ≤ score A B T k s ↔ 4 * B * k * l ≤ A * (s + t + 1)) := by
  let d := s - t
  have hd : 0 < d := by unfold d; omega
  have hs : s = t + d := by unfold d; omega
  have he : score A B T k s + d * (4 * B * k * l) = score A B T l t + d * (A * (s + t + 1)) := by
    unfold score
    rw [hs] at hk ⊢
    grind
  constructor <;> constructor
  · intro hc
    apply Nat.le_of_mul_le_mul_left _ hd
    omega
  · intro ha
    have hm := Nat.mul_le_mul_left d ha
    omega
  · intro hc
    apply Nat.le_of_mul_le_mul_left _ hd
    omega
  · intro ha
    have hm := Nat.mul_le_mul_left d ha
    omega

/-- Theorem BPT-7b.3 (Necessary and Sufficient Global Discrete Optimality Certificate):
    A complete-patch width `k` (`s * k = T`, `T > 0`) globally minimizes ideal dimension-weighted
    causal attention cost over ALL positive divisors of `T` (including ties) iff it satisfies
    the exact integer inequality against every smaller and larger feasible divisor. -/
theorem optimal_width_iff (A B T k s : Nat) (hp : 0 < T) (hk : s * k = T) :
    (∀ l t, t * l = T → score A B T k s ≤ score A B T l t) ↔
    (∀ l t, t * l = T →
      (t < s → A * (s + t + 1) ≤ 4 * B * k * l) ∧
      (s < t → 4 * B * l * k ≤ A * (t + s + 1))) := by
  constructor
  · intro h l t hl
    exact ⟨
      fun ht => (compare_widths A B T k l s t hk hl ht).1.mp (h l t hl),
      fun ht => (compare_widths A B T l k t s hl hk ht).2.mp (h l t hl)⟩
  · intro h l t hl
    by_cases h1 : t < s
    · exact (compare_widths A B T k l s t hk hl h1).1.mpr ((h l t hl).1 h1)
    by_cases h2 : s < t
    · exact (compare_widths A B T l k t s hl hk h2).2.mpr ((h l t hl).2 h2)
    have he : t = s := by omega
    subst t
    have hs : 0 < s := Nat.pos_of_mul_pos_right (hk.symm ▸ hp : 0 < s * k)
    have heq := Nat.eq_of_mul_eq_mul_left hs (hl.trans hk.symm)
    rw [heq]
    exact Nat.le_refl _

end TheoremBPT7

/-! ## Theorem BPT-8 (v0.2): Bijective Concat vs. Symmetric MeanPool Separation -/
section TheoremBPT8

/-- Theorem BPT-8a (Symmetric Pooling Permutation Collision):
    Any additive/mean pooling operator maps `[u, v]` and `[v, u]` to identical sums,
    causing 100% collision on distinct byte permutations (`u != v`). -/
theorem meanpool_swap_collision (u v : Int) : u + v = v + u := Int.add_comm u v

/-- Theorem BPT-8b-pair (Two-Slot Positional Concatenation Injectivity, special case):
    Positional concatenation `[u, v]` is strictly injective: equal outputs imply
    identical byte identities at every slot (zero permutation collisions). -/
theorem concat_pair_injective (u1 v1 u2 v2 : Nat) :
    [u1, v1] = [u2, v2] ↔ u1 = u2 ∧ v1 = v2 := by
  simp

/-- Injectivity of a patch encoder `f` restricted to fixed-width patches of length `K`. -/
def InjK {A C : Type} (K : Nat) (f : List A → C) : Prop :=
  ∀ x y : List A, x.length = K → y.length = K → f x = f y → x = y

/-- Reachable concatenated embedding codewords `Z_K(E) = { x.map E | x.length = K }`. -/
def Code {A B : Type} (K : Nat) (E : A → B) (z : List B) : Prop :=
  ∃ x : List A, x.length = K ∧ x.map E = z

/-- Projection `P` separates all distinct reachable concatenated embedding codewords in `Z_K(E)`. -/
def Sep {A B C : Type} (K : Nat) (E : A → B) (P : List B → C) : Prop :=
  ∀ u v : List B, Code K E u → Code K E v → P u = P v → u = v

/-- Theorem BPT-8a (Arbitrary-Length Permutation Invariance of Symmetric Pooling):
    For any associative, commutative aggregation operator `op` (e.g., exact sum / mean over
    fixed width `K`), any permutation `x.Perm y` yields identical aggregated outputs. -/
theorem pool_perm {A B : Type} (E : A → B) (op : B → B → B) (z : B)
    (hc : ∀ a b, op a b = op b a)
    (ha : ∀ a b c, op (op a b) c = op a (op b c))
    {x y : List A} (h : x.Perm y) :
    (x.map E).foldr op z = (y.map E).foldr op z := by
  induction h with
  | nil => rfl
  | cons a _ ih =>
    simp only [List.map_cons, List.foldr_cons, ih]
  | swap a b t =>
    simp only [List.map_cons, List.foldr_cons]
    rw [← ha, hc (E b) (E a), ha]
  | trans _ _ ih ij => exact ih.trans ij

/-- Theorem BPT-8b (Arbitrary-Length Ordered Concatenation Injectivity):
    Whenever the per-byte embedding `E` is injective, ordered concatenation `x.map E` is
    strictly injective on patches of arbitrary width `K`. -/
theorem concat_inj {A B : Type} (E : A → B)
    (h : ∀ a b, E a = E b → a = b)
    (x y : List A) (he : x.map E = y.map E) :
    x = y := by
  induction x generalizing y with
  | nil => cases y <;> simp_all
  | cons a xs ih =>
    cases y with
    | nil => simp at he
    | cons b ys =>
      simp only [List.map_cons, List.cons.injEq] at he
      rw [h a b he.1, ih ys he.2]

/-- Theorem BPT-8c (Necessary and Sufficient Projected Patch-Encoder Injectivity):
    For any patch width `K >= 1`, the composite encoder `P ∘ C_E` is injective on length-`K`
    patches iff the byte embedding `E` is injective AND the projection `P` separates all
    distinct reachable concatenated codewords `Z_K(E)`. -/
theorem projected_iff {A B C : Type} (K : Nat) (hk : 0 < K)
    (E : A → B) (P : List B → C) :
    InjK K (fun x => P (x.map E)) ↔
      (∀ a b, E a = E b → a = b) ∧ Sep K E P := by
  constructor
  · intro h
    constructor
    · intro a b he
      let t := List.replicate (K - 1) a
      have ht : (a :: t).length = K := by
        simp only [t, List.length_cons, List.length_replicate]
        omega
      have ht' : (b :: t).length = K := by
        simp only [t, List.length_cons, List.length_replicate]
        omega
      exact (List.cons.inj (h (a :: t) (b :: t) ht ht' (by simp [he]))).1
    · rintro u v ⟨x, hx, rfl⟩ ⟨y, hy, rfl⟩ hp
      rw [h x y hx hy hp]
  · rintro ⟨he, hs⟩ x y hx hy hp
    exact concat_inj E he x y (hs _ _ ⟨x, hx, rfl⟩ ⟨y, hy, rfl⟩ hp)

end TheoremBPT8

end BijectivePatchTransformer
