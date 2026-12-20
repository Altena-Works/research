/-
  FourD: Unified Post-Transformer Formal Verification
  ===================================================
  Standalone Lean 4.36.0 (Zero Mathlib, 0 sorry, 0 custom axioms).

  Seven core theorem families (41 public theorem declarations) matching FourD v0.4 1:1:
    Theorem 1 (primePowerProd_eq_imp_exps_eq):
      Arbitrary finite-list multiplicative independence of pairwise-coprime primes over Nat
      (algebraic core of Q-linear independence of {alpha * ln(p_h)} for any alpha in Q\{0};
       combined with Gelfond-Schneider for mod 2*pi non-resonance).
    Theorem 2 (complex_mul_normSq, complex_unit_rotation_isometry,
               complex_damped_contraction, complex_ssm_recurrent_eq_parallel):
      Exact norm multiplicativity |w*z|^2 = |w|^2 * |z|^2, unit-circle rotation isometry,
      damped contraction (0 <= |w|^2 <= 1 -> |w*z|^2 <= |z|^2), and exact algebraic
      equivalence between O(1) single-step recurrence and genuine power-series expansion
      sum_{k} a^k * u_k.
    Theorem 3 (rper_coord_envelope_sound, rper_union_mem, rper_revocation_zero_leak):
      Coordinate-wise Min/Max envelope upper bound, 2D union membership preservation,
      and 2-bit revocation zero-leak identity.
    Theorem 4 (nullspace_lora_exact_detach_inactive, nullspace_lora_exact_detach_zero_gate,
               nullspace_orthogonality_zero_proj):
      Exact integer-model detach when active = false or gate = 0, and preservation of
      assumed orthogonality under scalar gating for each supplied protected basis vector.
    Theorem 5 (o1_state_footprint_invariant, o1_state_strictly_below_kv_from_threshold):
      Exact sequence-length invariance of FourD's O(1) recurrent state footprint and
      strict dominance over O(T) KV caches for all T' >= T past the crossover threshold.
    Theorem 6 (complex_add_normSq_le_two_sum, complex_stateflow_damped_bound):
      Single-step strictly causal 1-pass inter-layer StateFlow Cauchy-Schwarz energy bound
      (|a+b|^2 <= 2|a|^2 + 2|b|^2) under |w|^2, |g|^2 <= 1 (resolving L-layer blowup in Thm 7).
    Theorem 7 (v0.4: complex_givens_unitary_identity, complex_givens_step_nonexpansive,
               complex_givens_L_layer_lyapunov, complex_stateflow_convex_bound,
               complex_stateflow_convex_L_layer, gauge_manifold_compression_criterion,
               complex_wy_spec_breakeven_iff, committedLen4_eq_prefix_sum,
               specPrefixAccepted4_homogeneous, complex_wy_spec_overhead_breakeven_iff,
               complex_wy_spec_overhead_ceiling, complex_givens_scaled_energy_product,
               complex_givens_scaled_L_layer_lyapunov, complex_givens_scaled_L_layer_unitary_eq,
               complex_stateflow_scaled_convex_L_layer):
      Arbitrary-depth L Lyapunov stability for 2-channel Givens StateFlow (exact unitary at
      |w|^2 + |g|^2 = q^2; contractive scaled-unitary for |w|^2 + |g|^2 <= q^2) and scalar
      convex-contracting StateFlow (2(|w|^2 + |g|^2) <= q^2) over arbitrary rational complex
      gains via denominator-cleared integer arithmetic, exact Gauge-Manifold compression
      iff 2*G*R < (G-1)*D, and Complex-WY-Spec conditional-prefix / overhead breakeven laws.
-/

namespace FourD

/-! ============================================================================
    Theorem 1: Arbitrary Finite-List Prime-Power Non-Resonance
    ============================================================================ -/

/-- Product of prime powers `∏ (p_i ^ e_i)` over an arbitrary finite list of `(p, e)` pairs. -/
def primePowerProd : List (Nat × Nat) → Nat
  | [] => 1
  | (p, e) :: rest => (p ^ e) * primePowerProd rest

/-- Every head prime `p` is `≥ 2` and does not divide the product of its tail. -/
def CoprimeChain : List (Nat × Nat) → Prop
  | [] => True
  | (p, _) :: rest => p ≥ 2 ∧ ¬ (p ∣ primePowerProd rest) ∧ CoprimeChain rest

theorem mul_left_cancel_pos {a b c : Nat} (ha : a > 0) (h : a * b = a * c) : b = c :=
  Nat.eq_of_mul_eq_mul_left ha h

theorem prime_factor_eq_of_coprime
    {p a b m1 m2 : Nat}
    (hp : p ≥ 2)
    (hnd1 : ¬ (p ∣ m1))
    (hnd2 : ¬ (p ∣ m2))
    (heq : p ^ a * m1 = p ^ b * m2) :
    a = b ∧ m1 = m2 := by
  have hp_pos : p > 0 := Nat.lt_of_lt_of_le (by decide) hp
  induction a generalizing b with
  | zero =>
    cases b with
    | zero =>
      simp [Nat.pow_zero] at heq
      exact ⟨rfl, heq⟩
    | succ b' =>
      simp [Nat.pow_zero, Nat.pow_succ] at heq
      have hdvd : p ∣ m1 := by
        refine ⟨p ^ b' * m2, ?_⟩
        rw [heq]
        rw [Nat.mul_assoc, Nat.mul_comm p (p ^ b' * m2)]
        rw [Nat.mul_assoc, Nat.mul_comm m2 p, ← Nat.mul_assoc]
      exact absurd hdvd hnd1
  | succ a' ih =>
    cases b with
    | zero =>
      simp [Nat.pow_zero, Nat.pow_succ] at heq
      have hdvd : p ∣ m2 := by
        refine ⟨p ^ a' * m1, ?_⟩
        rw [← heq]
        rw [Nat.mul_assoc, Nat.mul_comm p (p ^ a' * m1)]
        rw [Nat.mul_assoc, Nat.mul_comm m1 p, ← Nat.mul_assoc]
      exact absurd hdvd hnd2
    | succ b' =>
      have h1 : p * (p ^ a' * m1) = p * (p ^ b' * m2) := by
        calc
          p * (p ^ a' * m1) = (p ^ a' * p) * m1 := by
            rw [← Nat.mul_assoc, Nat.mul_comm p (p ^ a')]
          _ = p ^ (a' + 1) * m1 := by rw [Nat.pow_succ]
          _ = p ^ (b' + 1) * m2 := heq
          _ = (p ^ b' * p) * m2 := by rw [Nat.pow_succ]
          _ = p * (p ^ b' * m2) := by
            rw [← Nat.mul_assoc, Nat.mul_comm (p ^ b') p]
      have h2 : p ^ a' * m1 = p ^ b' * m2 := mul_left_cancel_pos hp_pos h1
      have ⟨hab, hm⟩ := ih h2
      exact ⟨congrArg Nat.succ hab, hm⟩

/-- Theorem 1 (Arbitrary Finite-List Prime-Power Non-Resonance):
    For any finite list of primes `ps` with equal-length exponent lists `es1`, `es2`,
    if both prime-power chains are coprime to their tails and yield the same product,
    then `es1 = es2` elementwise. -/
theorem primePowerProd_eq_imp_exps_eq :
    ∀ (ps es1 es2 : List Nat),
      ps.length = es1.length →
      ps.length = es2.length →
      CoprimeChain (ps.zip es1) →
      CoprimeChain (ps.zip es2) →
      primePowerProd (ps.zip es1) = primePowerProd (ps.zip es2) →
      es1 = es2
  | [], [], [], _, _, _, _, _ => rfl
  | p :: ps', e1 :: es1', e2 :: es2', hlen1, hlen2, hc1, hc2, heq => by
    simp only [List.zip_cons_cons, CoprimeChain, primePowerProd] at hc1 hc2 heq
    have ⟨hp, hnd1, hrest1⟩ := hc1
    have ⟨_, hnd2, hrest2⟩ := hc2
    have ⟨he, hprod⟩ := prime_factor_eq_of_coprime hp hnd1 hnd2 heq
    have hlen1' : ps'.length = es1'.length := Nat.succ.inj hlen1
    have hlen2' : ps'.length = es2'.length := Nat.succ.inj hlen2
    have htail := primePowerProd_eq_imp_exps_eq ps' es1' es2' hlen1' hlen2' hrest1 hrest2 hprod
    rw [he, htail]


/-! ============================================================================
    Theorem 2: Complex SSM Norm Contraction & Genuine Power-Series Equivalence
    ============================================================================ -/

structure Complex2 where
  re : Int
  im : Int
deriving DecidableEq

def Complex2.normSq (z : Complex2) : Int :=
  z.re * z.re + z.im * z.im

def Complex2.mul (a b : Complex2) : Complex2 :=
  ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

def Complex2.add (a b : Complex2) : Complex2 :=
  ⟨a.re + b.re, a.im + b.im⟩

def Complex2.zero : Complex2 := ⟨0, 0⟩
def Complex2.one  : Complex2 := ⟨1, 0⟩

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hm : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    have heq : (-x) * (-x) = x * x := by grind
    omega

theorem complex_normSq_nonneg (z : Complex2) : 0 ≤ z.normSq := by
  unfold Complex2.normSq
  have h1 : 0 ≤ z.re * z.re := int_sq_nonneg z.re
  have h2 : 0 ≤ z.im * z.im := int_sq_nonneg z.im
  omega

/-- Theorem 2a (Exact Norm Multiplicativity): `|w * z|^2 = |w|^2 * |z|^2`. -/
theorem complex_mul_normSq (w z : Complex2) :
    (Complex2.mul w z).normSq = w.normSq * z.normSq := by
  unfold Complex2.mul Complex2.normSq
  simp only
  grind

/-- Theorem 2b (Unit-Circle Rotation Isometry): `|w|^2 = 1 → |w * z|^2 = |z|^2`. -/
theorem complex_unit_rotation_isometry (w z : Complex2) (hw : w.normSq = 1) :
    (Complex2.mul w z).normSq = z.normSq := by
  rw [complex_mul_normSq, hw, Int.one_mul]

/-- Theorem 2c (Damped Complex Contraction): `|w|^2 ≤ 1 → |w * z|^2 ≤ |z|^2`. -/
theorem complex_damped_contraction (w z : Complex2) (hw : w.normSq ≤ 1) :
    (Complex2.mul w z).normSq ≤ z.normSq := by
  rw [complex_mul_normSq]
  have hz : 0 ≤ z.normSq := complex_normSq_nonneg z
  have h := Int.mul_le_mul_of_nonneg_right hw hz
  simpa [Int.one_mul] using h

theorem complex_add_comm (x y : Complex2) : Complex2.add x y = Complex2.add y x := by
  cases x; cases y; unfold Complex2.add; simp [Int.add_comm]

theorem complex_mul_zero (a : Complex2) : Complex2.mul a Complex2.zero = Complex2.zero := by
  cases a; unfold Complex2.mul Complex2.zero; simp

theorem complex_one_mul (z : Complex2) : Complex2.mul Complex2.one z = z := by
  cases z; unfold Complex2.mul Complex2.one; simp

theorem complex_mul_assoc (a b c : Complex2) :
    Complex2.mul (Complex2.mul a b) c = Complex2.mul a (Complex2.mul b c) := by
  cases a; cases b; cases c
  unfold Complex2.mul
  simp only [Complex2.mk.injEq]
  constructor <;> grind

theorem complex_mul_add_left (a x y : Complex2) :
    Complex2.mul a (Complex2.add x y) = Complex2.add (Complex2.mul a x) (Complex2.mul a y) := by
  cases a; cases x; cases y
  unfold Complex2.mul Complex2.add
  simp only [Complex2.mk.injEq]
  constructor <;> grind

/-- Complex power `a^k`. -/
def complexPow (a : Complex2) : Nat → Complex2
  | 0 => Complex2.one
  | n + 1 => Complex2.mul a (complexPow a n)

/-- Single-step O(1) complex SSM recurrence (head = newest input `u_0`, tail = older inputs `u_1, u_2, ...`):
    `S_t = a * S_{t-1} + u_0`. -/
def ssmRecurrent (a : Complex2) : List Complex2 → Complex2
  | [] => Complex2.zero
  | u :: rest => Complex2.add (Complex2.mul a (ssmRecurrent a rest)) u

/-- Genuine parallel power-series expansion: `∑_{i=0}^{n-1} a^(k+i) * u_i`. -/
def ssmParallelAux (k : Nat) (a : Complex2) : List Complex2 → Complex2
  | [] => Complex2.zero
  | u :: rest => Complex2.add (Complex2.mul (complexPow a k) u) (ssmParallelAux (k + 1) a rest)

def ssmParallel (a : Complex2) (xs : List Complex2) : Complex2 :=
  ssmParallelAux 0 a xs

theorem ssmParallelAux_shift (k : Nat) (a : Complex2) (xs : List Complex2) :
    Complex2.mul a (ssmParallelAux k a xs) = ssmParallelAux (k + 1) a xs := by
  induction xs generalizing k with
  | nil =>
    unfold ssmParallelAux
    exact complex_mul_zero a
  | cons u rest ih =>
    unfold ssmParallelAux
    rw [complex_mul_add_left, ih (k + 1), ← complex_mul_assoc]
    rfl

/-- Theorem 2d (Exact O(1) Recurrent = Genuine Parallel Power-Series Expansion):
    `ssmRecurrent a xs = ∑_{k} a^k * u_k` identically for every finite sequence `xs`. -/
theorem complex_ssm_recurrent_eq_parallel (a : Complex2) (xs : List Complex2) :
    ssmRecurrent a xs = ssmParallel a xs := by
  unfold ssmParallel
  induction xs with
  | nil => rfl
  | cons u rest ih =>
    unfold ssmRecurrent ssmParallelAux
    rw [ih, ssmParallelAux_shift 0 a rest, complex_add_comm]
    simp [complexPow, complex_one_mul]


/-! ============================================================================
    Theorem 3: 2D-RPER Envelope Soundness, 2D Union Containment & Zero-Leak
    ============================================================================ -/

def envCoord (q kmin kmax : Int) : Int :=
  if q * kmin ≥ q * kmax then q * kmin else q * kmax

/-- Theorem 3a (Coordinate Envelope Soundness): `kmin ≤ k ≤ kmax → q*k ≤ max(q*kmin, q*kmax)`. -/
theorem rper_coord_envelope_sound (q k kmin kmax : Int)
    (hlo : kmin ≤ k) (hhi : k ≤ kmax) :
    q * k ≤ envCoord q kmin kmax := by
  unfold envCoord
  by_cases hq : 0 ≤ q
  · have h1 : q * k ≤ q * kmax := Int.mul_le_mul_of_nonneg_left hhi hq
    split
    · next hcmp => exact Int.le_trans h1 hcmp
    · exact h1
  · have hneg : 0 ≤ -q := by omega
    have h1 : q * k ≤ q * kmin := by
      have hm := Int.mul_le_mul_of_nonneg_left hlo hneg
      have l1 : (-q) * kmin = -(q * kmin) := Int.neg_mul q kmin
      have l2 : (-q) * k = -(q * k) := Int.neg_mul q k
      rw [l1, l2] at hm
      omega
    split
    · exact h1
    · next hcmp =>
      have hlt : q * kmin ≤ q * kmax := by omega
      exact Int.le_trans h1 hlt

/-- Deduplicated 2D retrieval union `localSet ∪ retrievedSet`. -/
def union2D (loc ret : List Nat) : List Nat :=
  loc ++ ret.filter (fun id => !loc.contains id)

/-- Theorem 3b (2D Union Containment): Every block ID in `loc` or `ret` is preserved in `union2D`. -/
theorem rper_union_mem (loc ret : List Nat) (x : Nat) :
    x ∈ union2D loc ret ↔ x ∈ loc ∨ x ∈ ret := by
  unfold union2D
  simp only [List.mem_append, List.mem_filter, Bool.not_eq_true']
  constructor
  · intro h
    cases h with
    | inl hl => exact Or.inl hl
    | inr hr => exact Or.inr hr.1
  · intro h
    cases h with
    | inl hl => exact Or.inl hl
    | inr hr =>
      by_cases hloc : loc.contains x = true
      · exact Or.inl (List.elem_iff.mp hloc)
      · exact Or.inr ⟨hr, Bool.eq_false_iff.mpr hloc⟩

def provenanceWeight (prov : Nat) (rawWeight : Int) : Int :=
  if prov == 2 then 0 else rawWeight

/-- Theorem 3c (2-Bit Revocation Zero-Leak): Revoked blocks (`prov = 2`) contribute identically `0`. -/
theorem rper_revocation_zero_leak (rawWeight v : Int) :
    provenanceWeight 2 rawWeight * v = 0 := by
  simp [provenanceWeight]


/-! ============================================================================
    Theorem 4: Prompt-0 Nullspace Gated LoRA Integer-Model Detach & Orthogonality
    ============================================================================ -/

def gatedLoraOut (active : Bool) (gate : Int) (base delta : Int) : Int :=
  if active then base + gate * delta else base

/-- Theorem 4a (Exact Integer-Model Detach when `active = false`): -/
theorem nullspace_lora_exact_detach_inactive (gate base delta : Int) :
    gatedLoraOut false gate base delta = base := rfl

/-- Theorem 4b (Exact Integer-Model Zero-Drift when `gate = 0`): -/
theorem nullspace_lora_exact_detach_zero_gate (active : Bool) (base delta : Int) :
    gatedLoraOut active 0 base delta = base := by
  cases active <;> simp [gatedLoraOut]

/-- Dot product over finite integer coordinate lists (truncated to min length). -/
def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotInt as bs

/-- Theorem 4c (Nullspace Orthogonality Preservation): If adapter update `delta` is assumed
    orthogonal (`dotInt u d = 0`) to a supplied protected basis vector `u`, then any scalar-gated
    update `gate * delta` preserves identically zero dot product with `u`. -/
theorem dotInt_scale_right (g : Int) : ∀ (u d : List Int),
    dotInt u (d.map (fun x => g * x)) = g * dotInt u d
  | [], _ => by simp [dotInt]
  | _ :: _, [] => by simp [dotInt]
  | a :: as, b :: bs => by
    simp only [List.map_cons, dotInt]
    rw [dotInt_scale_right g as bs]
    grind

theorem nullspace_orthogonality_zero_proj (g : Int) (u d : List Int) (horth : dotInt u d = 0) :
    dotInt u (d.map (fun x => g * x)) = 0 := by
  rw [dotInt_scale_right, horth, Int.mul_zero]


/-! ============================================================================
    Theorem 5: O(1) State Memory Length-Invariance & Strict KV Dominance
    ============================================================================ -/

/-- Constant O(1) per-layer state footprint (independent of sequence length `T`). -/
def o1StateBytes (statePerLayer : Nat) (_T : Nat) : Nat := statePerLayer

/-- Linear O(T) Transformer KV-cache footprint per layer (`kvPerTok * T`). -/
def kvCacheBytes (kvPerTok : Nat) (T : Nat) : Nat := kvPerTok * T

/-- Theorem 5a (Exact O(1) Length Invariance): For any two sequence lengths `T1, T2`,
    FourD's recurrent state footprint is identically unchanged. -/
theorem o1_state_footprint_invariant (S T1 T2 : Nat) :
    o1StateBytes S T1 = o1StateBytes S T2 := rfl

/-- Theorem 5b (Strict Asymptotic KV Dominance): Once `S < kvPerTok * T`,
    FourD's O(1) state footprint remains strictly smaller than the KV cache
    for every sequence length `T' ≥ T`. -/
theorem o1_state_strictly_below_kv_from_threshold
    (S kvPerTok T T' : Nat)
    (hcross : S < kvCacheBytes kvPerTok T)
    (hle : T ≤ T') :
    o1StateBytes S T' < kvCacheBytes kvPerTok T' := by
  unfold o1StateBytes kvCacheBytes at *
  have hmono : kvPerTok * T ≤ kvPerTok * T' := Nat.mul_le_mul_left kvPerTok hle
  exact Nat.lt_of_lt_of_le hcross hmono


/-! ============================================================================
    Theorem 6: Strictly Causal Inter-Layer Complex StateFlow Energy Bound
    ============================================================================ -/

/-- Theorem 6a (Complex Parallelogram / Cauchy-Schwarz Energy Bound):
    For any two complex state vectors `a, b : Complex2`,
    `|a + b|^2 ≤ 2 * |a|^2 + 2 * |b|^2`. -/
theorem complex_add_normSq_le_two_sum (a b : Complex2) :
    (Complex2.add a b).normSq ≤ 2 * a.normSq + 2 * b.normSq := by
  unfold Complex2.add Complex2.normSq
  simp only
  have h1 : 0 ≤ (a.re - b.re) * (a.re - b.re) := int_sq_nonneg (a.re - b.re)
  have h2 : 0 ≤ (a.im - b.im) * (a.im - b.im) := int_sq_nonneg (a.im - b.im)
  have heq : (2 * (a.re * a.re + a.im * a.im) + 2 * (b.re * b.re + b.im * b.im))
             - ((a.re + b.re) * (a.re + b.re) + (a.im + b.im) * (a.im + b.im))
             = (a.re - b.re) * (a.re - b.re) + (a.im - b.im) * (a.im - b.im) := by
    grind
  omega

/-- Theorem 6b (Strictly Causal 1-Pass Complex StateFlow Damped Bound):
    For inter-layer transport `S_tilde = w * S_curr + g * S_prev` with damped recurrence
    `|w|^2 ≤ 1` and bounded transport gain `|g|^2 ≤ 1`,
    `|S_tilde|^2 ≤ 2 * |S_curr|^2 + 2 * |S_prev|^2` (exact 1-step energy bound). -/
theorem complex_stateflow_damped_bound
    (w g sCurr sPrev : Complex2)
    (hw : w.normSq ≤ 1)
    (hg : g.normSq ≤ 1) :
    (Complex2.add (Complex2.mul w sCurr) (Complex2.mul g sPrev)).normSq ≤
      2 * sCurr.normSq + 2 * sPrev.normSq := by
  have htri := complex_add_normSq_le_two_sum (Complex2.mul w sCurr) (Complex2.mul g sPrev)
  have hc1 := complex_damped_contraction w sCurr hw
  have hc2 := complex_damped_contraction g sPrev hg
  omega


/-! ============================================================================
    Theorem 7 (v0.4): Arbitrary-Depth L Lyapunov Stability (2-Channel Unitary
    Givens StateFlow & Scalar Convex StateFlow), Gauge-Manifold Compression,
    and Complex-WY-Spec Breakeven
    ============================================================================ -/

/-- Complex conjugate and subtraction for 2-channel Givens unitary transport. -/
def Complex2.conj (z : Complex2) : Complex2 := ⟨z.re, -z.im⟩
def Complex2.sub (a b : Complex2) : Complex2 := ⟨a.re - b.re, a.im - b.im⟩

/-- Theorem 7a (Exact 2-Channel Complex Givens / Unitary Conservation Identity):
    For any complex gains `w, g` and 2-channel states `a, b`,
      |w*a + g*b|^2 + |conj(g)*a - conj(w)*b|^2 = (|w|^2 + |g|^2) * (|a|^2 + |b|^2). -/
theorem complex_givens_unitary_identity (w g a b : Complex2) :
    (Complex2.add (Complex2.mul w a) (Complex2.mul g b)).normSq +
    (Complex2.sub (Complex2.mul g.conj a) (Complex2.mul w.conj b)).normSq =
      (w.normSq + g.normSq) * (a.normSq + b.normSq) := by
  unfold Complex2.add Complex2.sub Complex2.mul Complex2.conj Complex2.normSq
  simp only
  grind

/-- Theorem 7b (Single-Step Contractive Scaled-Unitary Givens Non-Expansiveness):
    Whenever `|w|^2 + |g|^2 <= Q` (exact unitary when `|w|^2 + |g|^2 = Q`, strictly contractive
    scaled-unitary when `< Q`), total 2-channel energy is bounded by `Q * (|a|^2 + |b|^2)`
    with ZERO factor-of-2 growth. -/
theorem complex_givens_step_nonexpansive (w g a b : Complex2) (Q : Int)
    (hunit : w.normSq + g.normSq ≤ Q) :
    (Complex2.add (Complex2.mul w a) (Complex2.mul g b)).normSq +
    (Complex2.sub (Complex2.mul g.conj a) (Complex2.mul w.conj b)).normSq ≤
      Q * (a.normSq + b.normSq) := by
  rw [complex_givens_unitary_identity w g a b]
  have hab : 0 ≤ a.normSq + b.normSq := by
    have ha := complex_normSq_nonneg a
    have hb := complex_normSq_nonneg b
    omega
  exact Int.mul_le_mul_of_nonneg_right hunit hab

/-- L-layer sequential stack of 2-channel Givens StateFlow updates. -/
def givensStack : List (Complex2 × Complex2) → Complex2 × Complex2 → Complex2 × Complex2
  | [], st => st
  | (w, g) :: rest, (a, b) =>
      let a' := Complex2.add (Complex2.mul w a) (Complex2.mul g b)
      let b' := Complex2.sub (Complex2.mul g.conj a) (Complex2.mul w.conj b)
      givensStack rest (a', b')

inductive AllGivensBounded : List (Complex2 × Complex2) → Prop where
  | nil : AllGivensBounded []
  | cons {w g : Complex2} {rest : List (Complex2 × Complex2)} :
      w.normSq + g.normSq ≤ 1 → AllGivensBounded rest → AllGivensBounded ((w, g) :: rest)

/-- Theorem 7c (Arbitrary-Depth L Lyapunov Stability of 2-Channel Contractive Scaled-Unitary StateFlow):
    Across ANY number of layers L with `|w_l|^2 + |g_l|^2 <= 1` (unitary on equality,
    contractive scaled-unitary on strict inequality), total 2-channel energy after L layers
    never exceeds initial energy `|a_0|^2 + |b_0|^2` (completely eliminating Theorem 6b's
    2^L amplitude / 4^L energy worst-case blowup). -/
theorem complex_givens_L_layer_lyapunov :
    ∀ (layers : List (Complex2 × Complex2)) (a b : Complex2),
      AllGivensBounded layers →
      (givensStack layers (a, b)).1.normSq + (givensStack layers (a, b)).2.normSq ≤
        a.normSq + b.normSq
  | [], a, b, .nil => by simp [givensStack]
  | (w, g) :: rest, a, b, .cons hwg hrest => by
      simp only [givensStack]
      have hstep := complex_givens_step_nonexpansive w g a b 1 hwg
      rw [Int.one_mul] at hstep
      have ih := complex_givens_L_layer_lyapunov rest
        (Complex2.add (Complex2.mul w a) (Complex2.mul g b))
        (Complex2.sub (Complex2.mul g.conj a) (Complex2.mul w.conj b))
        hrest
      omega

/-- Theorem 7d (Scalar Convex-Contracting StateFlow Bound, Scaled by Q):
    If `2 * (|w|^2 + |g|^2) <= Q` and both `|a|^2, |b|^2 <= E`,
    then `|w*a + g*b|^2 <= Q * E` (eliminating exponential drift in 1-channel transport). -/
theorem complex_stateflow_convex_bound (w g a b : Complex2) (Q E : Int)
    (hE : 0 ≤ E) (ha : a.normSq ≤ E) (hb : b.normSq ≤ E)
    (hconv : 2 * (w.normSq + g.normSq) ≤ Q) :
    (Complex2.add (Complex2.mul w a) (Complex2.mul g b)).normSq ≤ Q * E := by
  have htri := complex_add_normSq_le_two_sum (Complex2.mul w a) (Complex2.mul g b)
  rw [complex_mul_normSq w a, complex_mul_normSq g b] at htri
  have hw0 := complex_normSq_nonneg w
  have hg0 := complex_normSq_nonneg g
  have h1 : w.normSq * a.normSq ≤ w.normSq * E := Int.mul_le_mul_of_nonneg_left ha hw0
  have h2 : g.normSq * b.normSq ≤ g.normSq * E := Int.mul_le_mul_of_nonneg_left hb hg0
  have hsum : 2 * (w.normSq * a.normSq) + 2 * (g.normSq * b.normSq) ≤
      2 * (w.normSq + g.normSq) * E := by
    have hexp : 2 * (w.normSq + g.normSq) * E = 2 * (w.normSq * E) + 2 * (g.normSq * E) := by
      grind
    omega
  have hq : 2 * (w.normSq + g.normSq) * E ≤ Q * E :=
    Int.mul_le_mul_of_nonneg_right hconv hE
  omega

/-- L-layer scalar StateFlow shift register (sCurr, sPrev) -> (w*sCurr + g*sPrev, sCurr). -/
def scalarStateFlowStack : List (Complex2 × Complex2) → Complex2 × Complex2 → Complex2 × Complex2
  | [], st => st
  | (w, g) :: rest, (sCurr, sPrev) =>
      scalarStateFlowStack rest (Complex2.add (Complex2.mul w sCurr) (Complex2.mul g sPrev), sCurr)

inductive AllConvexBounded : List (Complex2 × Complex2) → Prop where
  | nil : AllConvexBounded []
  | cons {w g : Complex2} {rest : List (Complex2 × Complex2)} :
      2 * (w.normSq + g.normSq) ≤ 1 → AllConvexBounded rest → AllConvexBounded ((w, g) :: rest)

/-- Theorem 7e (Arbitrary-Depth L Stability of Scalar Convex-Contracting StateFlow):
    If `2 * (|w_l|^2 + |g_l|^2) <= 1` at every layer, both output channel energies
    remain <= E across ALL L layers. -/
theorem complex_stateflow_convex_L_layer :
    ∀ (layers : List (Complex2 × Complex2)) (sCurr sPrev : Complex2) (E : Int),
      0 ≤ E → sCurr.normSq ≤ E → sPrev.normSq ≤ E → AllConvexBounded layers →
      (scalarStateFlowStack layers (sCurr, sPrev)).1.normSq ≤ E ∧
      (scalarStateFlowStack layers (sCurr, sPrev)).2.normSq ≤ E
  | [], _, _, _, _, ha, hb, .nil => ⟨ha, hb⟩
  | (w, g) :: rest, sCurr, sPrev, E, hE, ha, hb, .cons hwg hrest => by
      simp only [scalarStateFlowStack]
      have hstep := complex_stateflow_convex_bound w g sCurr sPrev 1 E hE ha hb hwg
      rw [Int.one_mul] at hstep
      exact complex_stateflow_convex_L_layer rest
        (Complex2.add (Complex2.mul w sCurr) (Complex2.mul g sPrev)) sCurr E hE hstep ha hrest

/-- Theorem 7f (Gauge-Manifold G-Layer Parameter Compression Criterion):
    For G >= 1 layers of dimension D > 0 sharing 1 base matrix + rank-R adapters (2*D*R each),
    Gauge-Manifold strictly compresses weights iff `2 * G * R < (G - 1) * D`. -/
theorem gauge_manifold_compression_criterion (G D R : Nat) (hG : 1 ≤ G) (hD : 0 < D) :
    D * D + 2 * G * D * R < G * (D * D) ↔ 2 * G * R < (G - 1) * D := by
  have h1 : G * (D * D) = D * D + (G - 1) * D * D := by
    have hsplit : G = 1 + (G - 1) := by omega
    calc G * (D * D)
        = (1 + (G - 1)) * (D * D) := by rw [← hsplit]
      _ = 1 * (D * D) + (G - 1) * (D * D) := Nat.add_mul 1 (G - 1) (D * D)
      _ = D * D + (G - 1) * D * D := by rw [Nat.one_mul, ← Nat.mul_assoc]
  have h2 : 2 * G * D * R = (2 * G * R) * D := by
    calc 2 * G * D * R
        = (2 * G) * (D * R) := Nat.mul_assoc (2 * G) D R
      _ = (2 * G) * (R * D) := by rw [Nat.mul_comm D R]
      _ = (2 * G * R) * D := by rw [← Nat.mul_assoc]
  rw [h1, h2]
  constructor
  · intro h
    have hlt : (2 * G * R) * D < ((G - 1) * D) * D := by omega
    exact Nat.lt_of_mul_lt_mul_right hlt
  · intro h
    have hlt : (2 * G * R) * D < ((G - 1) * D) * D := Nat.mul_lt_mul_of_pos_right h hD
    omega

/-- 4-token Complex-WY-Spec expected accepted-token numerator `q^3 * (1 + r + r^2 + r^3)`
    for rational acceptance probability `r = p / q` (`p < q`). -/
def specAccepted4Num (p q : Nat) : Nat :=
  q * q * q + q * q * p + q * p * p + p * p * p

private theorem specAccepted4_geom_identity (p q : Nat) (hpq : p < q) :
    specAccepted4Num p q * (q - p) = q * q * q * q - p * p * p * p := by
  have hd : p + (q - p) = q := Nat.add_sub_of_le (Nat.le_of_lt hpq)
  have hadd : specAccepted4Num p q * (q - p) + p * p * p * p = q * q * q * q := by
    unfold specAccepted4Num
    rw [← hd]
    grind
  exact Nat.eq_sub_of_add_eq hadd

/-- Theorem 7g (Complex-WY-Spec 4-Token Geometric-Series Breakeven Equivalence):
    For rational draft acceptance probability `p / q` (`p < q`), 4-token verification latency
    `tVer`, and sequential 1-token latency `tSeq`, speculative verification strictly beats
    sequential decoding (`tVer / E[m(p/q)] < tSeq`) iff
    `tVer * q^3 * (q - p) < (q^4 - p^4) * tSeq`. -/
theorem complex_wy_spec_breakeven_iff (tVer tSeq p q : Nat) (hpq : p < q) :
    tVer * (q * q * q) < specAccepted4Num p q * tSeq ↔
      tVer * (q * q * q) * (q - p) < (q * q * q * q - p * p * p * p) * tSeq := by
  have hpos : 0 < q - p := Nat.sub_pos_of_lt hpq
  have hgeom := specAccepted4_geom_identity p q hpq
  have hrhs : (q * q * q * q - p * p * p * p) * tSeq =
      (specAccepted4Num p q * tSeq) * (q - p) := by
    calc (q * q * q * q - p * p * p * p) * tSeq
        = (specAccepted4Num p q * (q - p)) * tSeq := by rw [← hgeom]
      _ = specAccepted4Num p q * ((q - p) * tSeq) := Nat.mul_assoc _ _ _
      _ = specAccepted4Num p q * (tSeq * (q - p)) := by rw [Nat.mul_comm (q - p) tSeq]
      _ = (specAccepted4Num p q * tSeq) * (q - p) := by rw [← Nat.mul_assoc]
  rw [hrhs]
  constructor
  · exact fun h => Nat.mul_lt_mul_of_pos_right h hpos
  · exact fun h => Nat.lt_of_mul_lt_mul_right h

/-- Committed token length for a 4-output Complex-WY-Spec block given 3 conditional draft outcomes. -/
def committedLen4 (a1 a2 a3 : Bool) : Nat :=
  if a1 then (if a2 then (if a3 then 4 else 3) else 2) else 1

/-- Theorem 7h (Exact Prefix-Indicator Decomposition of Committed Length):
    For every boolean draft-acceptance outcome `(a1, a2, a3)`, committed length equals
    `1 + 1[a1] + 1[a1 ∧ a2] + 1[a1 ∧ a2 ∧ a3]`, yielding `E[m] = 1 + q1 + q1*q2 + q1*q2*q3`
    by linearity of expectation without assuming independence. -/
theorem committedLen4_eq_prefix_sum (a1 a2 a3 : Bool) :
    committedLen4 a1 a2 a3 =
      1 + (if a1 then 1 else 0) + (if a1 && a2 then 1 else 0) + (if a1 && a2 && a3 then 1 else 0) := by
  cases a1 <;> cases a2 <;> cases a3 <;> rfl

/-- General conditional-prefix expected-length numerator `q^3 * (1 + r1 + r1*r2 + r1*r2*r3)`
    for rational conditional probabilities `r_j = q_j / q`. -/
def specPrefixAccepted4Num (q1 q2 q3 q : Nat) : Nat :=
  q * q * q + q1 * (q * q) + (q1 * q2) * q + q1 * q2 * q3

/-- Theorem 7i (Homogeneous Specialization):
    Substituting `q1 = q2 = q3 = p` into the general conditional-prefix numerator
    recovers the exact geometric-series numerator `specAccepted4Num p q`. -/
theorem specPrefixAccepted4_homogeneous (p q : Nat) :
    specPrefixAccepted4Num p p p q = specAccepted4Num p q := by
  unfold specPrefixAccepted4Num specAccepted4Num
  grind

/-- Theorem 7j (Overhead-Aware Complex-WY-Spec Breakeven Equivalence):
    With explicit per-block drafting/control overhead `d`, the cleared-denominator
    4-token breakeven inequality shifts `tVer` to `tVer + d`. -/
theorem complex_wy_spec_overhead_breakeven_iff (tVer d tSeq p q : Nat) (hpq : p < q) :
    (tVer + d) * (q * q * q) < specAccepted4Num p q * tSeq ↔
      (tVer + d) * (q * q * q) * (q - p) < (q * q * q * q - p * p * p * p) * tSeq :=
  complex_wy_spec_breakeven_iff (tVer + d) tSeq p q hpq

/-- Theorem 7k (Overhead Impossibility Ceiling for Arbitrary Dependent Acceptance):
    Whenever total block cost `tVer + d >= 4 * tSeq`, no acceptance process with
    conditional rates `q1, q2, q3 <= q` can strictly accelerate over sequential decoding. -/
theorem complex_wy_spec_overhead_ceiling
    (tVer d tSeq q1 q2 q3 q : Nat)
    (hq1 : q1 ≤ q) (hq2 : q2 ≤ q) (hq3 : q3 ≤ q)
    (hover : 4 * tSeq ≤ tVer + d) :
    specPrefixAccepted4Num q1 q2 q3 q * tSeq ≤ (tVer + d) * (q * q * q) := by
  have h1 : q1 * (q * q) ≤ q * (q * q) := Nat.mul_le_mul_right (q * q) hq1
  have h12 : q1 * q2 ≤ q * q := Nat.mul_le_mul hq1 hq2
  have h2 : (q1 * q2) * q ≤ (q * q) * q := Nat.mul_le_mul_right q h12
  have h3 : q1 * q2 * q3 ≤ q * q * q := Nat.mul_le_mul h12 hq3
  have hnum : specPrefixAccepted4Num q1 q2 q3 q ≤ 4 * (q * q * q) := by
    unfold specPrefixAccepted4Num
    have hq_assoc : q * (q * q) = q * q * q := (Nat.mul_assoc q q q).symm
    rw [hq_assoc] at h1
    omega
  have hmul1 : specPrefixAccepted4Num q1 q2 q3 q * tSeq ≤ (4 * (q * q * q)) * tSeq :=
    Nat.mul_le_mul_right tSeq hnum
  have hcomm : (4 * (q * q * q)) * tSeq = (4 * tSeq) * (q * q * q) := by
    calc (4 * (q * q * q)) * tSeq
        = 4 * ((q * q * q) * tSeq) := Nat.mul_assoc 4 (q * q * q) tSeq
      _ = 4 * (tSeq * (q * q * q)) := by rw [Nat.mul_comm (q * q * q) tSeq]
      _ = (4 * tSeq) * (q * q * q) := (Nat.mul_assoc 4 tSeq (q * q * q)).symm
  have hmul2 : (4 * tSeq) * (q * q * q) ≤ (tVer + d) * (q * q * q) :=
    Nat.mul_le_mul_right (q * q * q) hover
  rw [hcomm] at hmul1
  exact Nat.le_trans hmul1 hmul2

/-! --- Rational Complex Arbitrary-Depth StateFlow (Denominator-Cleared Integer Arithmetic) --- -/

/-- A single StateFlow layer with rational complex gains `w / q` and `g / q` (`q > 0`). -/
structure ScaledLayer where
  w : Complex2
  g : Complex2
  q : Int
  hq : 0 < q

/-- Cumulative denominator product `P_L = ∏ q_l`. -/
def denomProd : List ScaledLayer → Int
  | [] => 1
  | l :: ls => l.q * denomProd ls

/-- Cumulative unnormalized gain-energy product `∏ (|W_l|^2 + |G_l|^2)`. -/
def gainEnergyProd : List ScaledLayer → Int
  | [] => 1
  | l :: ls => (l.w.normSq + l.g.normSq) * gainEnergyProd ls

/-- Unnormalized L-layer 2-channel Givens stack; physical states are `(A_L / P_L, B_L / P_L)`. -/
def scaledGivensStack (ls : List ScaledLayer) (st : Complex2 × Complex2) : Complex2 × Complex2 :=
  givensStack (ls.map (fun l => (l.w, l.g))) st

/-- Integer scalar multiplication on `Complex2`. -/
def Complex2.scale (q : Int) (a : Complex2) : Complex2 :=
  ⟨q * a.re, q * a.im⟩

/-- Unnormalized L-layer scalar shift-register stack preserving `a_L = A_L / P_L, b_L = B_L / P_L`:
    `(A', B') = (W_l * A + G_l * B, q_l * A)`. -/
def scaledScalarStack : List ScaledLayer → Complex2 × Complex2 → Complex2 × Complex2
  | [], st => st
  | l :: ls, (a, b) =>
      scaledScalarStack ls
        (Complex2.add (Complex2.mul l.w a) (Complex2.mul l.g b), Complex2.scale l.q a)

private theorem complex_scale_normSq (q : Int) (a : Complex2) :
    (Complex2.scale q a).normSq = (q * q) * a.normSq := by
  unfold Complex2.scale Complex2.normSq
  simp only
  grind

private theorem gainEnergyProd_nonneg : ∀ (ls : List ScaledLayer), 0 ≤ gainEnergyProd ls
  | [] => by simp [gainEnergyProd]
  | l :: rest => by
      simp only [gainEnergyProd]
      have h1 : 0 ≤ l.w.normSq + l.g.normSq := by
        have hw := complex_normSq_nonneg l.w
        have hg := complex_normSq_nonneg l.g
        omega
      exact Int.mul_nonneg h1 (gainEnergyProd_nonneg rest)

private theorem gainEnergyProd_le_denomProd_sq :
    ∀ (ls : List ScaledLayer),
      (∀ l ∈ ls, l.w.normSq + l.g.normSq ≤ l.q * l.q) →
      gainEnergyProd ls ≤ denomProd ls * denomProd ls
  | [], _ => by simp [gainEnergyProd, denomProd]
  | l :: rest, h => by
      simp only [gainEnergyProd, denomProd]
      have hl : l.w.normSq + l.g.normSq ≤ l.q * l.q := h l (by simp)
      have hrest : gainEnergyProd rest ≤ denomProd rest * denomProd rest :=
        gainEnergyProd_le_denomProd_sq rest (fun x hx => h x (by simp [hx]))
      have hgn : 0 ≤ gainEnergyProd rest := gainEnergyProd_nonneg rest
      have hqq : 0 ≤ l.q * l.q := int_sq_nonneg l.q
      have hstep1 : (l.w.normSq + l.g.normSq) * gainEnergyProd rest ≤
          (l.q * l.q) * gainEnergyProd rest :=
        Int.mul_le_mul_of_nonneg_right hl hgn
      have hstep2 : (l.q * l.q) * gainEnergyProd rest ≤
          (l.q * l.q) * (denomProd rest * denomProd rest) :=
        Int.mul_le_mul_of_nonneg_left hrest hqq
      have heq : (l.q * l.q) * (denomProd rest * denomProd rest) =
          (l.q * denomProd rest) * (l.q * denomProd rest) := by grind
      omega

private theorem gainEnergyProd_eq_denomProd_sq :
    ∀ (ls : List ScaledLayer),
      (∀ l ∈ ls, l.w.normSq + l.g.normSq = l.q * l.q) →
      gainEnergyProd ls = denomProd ls * denomProd ls
  | [], _ => by simp [gainEnergyProd, denomProd]
  | l :: rest, h => by
      simp only [gainEnergyProd, denomProd]
      have hl : l.w.normSq + l.g.normSq = l.q * l.q := h l (by simp)
      have hrest : gainEnergyProd rest = denomProd rest * denomProd rest :=
        gainEnergyProd_eq_denomProd_sq rest (fun x hx => h x (by simp [hx]))
      rw [hl, hrest]
      grind

/-- Theorem 7l (Exact Arbitrary-Depth Givens Scaled Energy Product):
    For ANY finite stack of rational-complex Givens layers,
    `|A_L|^2 + |B_L|^2 = (∏ (|W_l|^2 + |G_l|^2)) * (|A_0|^2 + |B_0|^2)`. -/
theorem complex_givens_scaled_energy_product :
    ∀ (ls : List ScaledLayer) (a b : Complex2),
      (scaledGivensStack ls (a, b)).1.normSq + (scaledGivensStack ls (a, b)).2.normSq =
        gainEnergyProd ls * (a.normSq + b.normSq)
  | [], a, b => by simp [scaledGivensStack, givensStack, gainEnergyProd]
  | l :: rest, a, b => by
      simp only [scaledGivensStack, List.map_cons, givensStack, gainEnergyProd]
      have ih := complex_givens_scaled_energy_product rest
        (Complex2.add (Complex2.mul l.w a) (Complex2.mul l.g b))
        (Complex2.sub (Complex2.mul l.g.conj a) (Complex2.mul l.w.conj b))
      simp only [scaledGivensStack] at ih
      rw [ih, complex_givens_unitary_identity l.w l.g a b]
      grind

/-- Theorem 7m (Arbitrary-Depth Contractive Scaled-Unitary Givens Lyapunov Bound):
    For any finite stack with rational gains satisfying `|W_l|^2 + |G_l|^2 ≤ q_l^2`,
    `|A_L|^2 + |B_L|^2 ≤ P_L^2 * (|A_0|^2 + |B_0|^2)` (normalized energy never increases). -/
theorem complex_givens_scaled_L_layer_lyapunov
    (ls : List ScaledLayer) (a b : Complex2)
    (h : ∀ l ∈ ls, l.w.normSq + l.g.normSq ≤ l.q * l.q) :
    (scaledGivensStack ls (a, b)).1.normSq + (scaledGivensStack ls (a, b)).2.normSq ≤
      (denomProd ls * denomProd ls) * (a.normSq + b.normSq) := by
  rw [complex_givens_scaled_energy_product ls a b]
  have hab : 0 ≤ a.normSq + b.normSq := by
    have ha := complex_normSq_nonneg a
    have hb := complex_normSq_nonneg b
    omega
  exact Int.mul_le_mul_of_nonneg_right (gainEnergyProd_le_denomProd_sq ls h) hab

/-- Theorem 7n (Arbitrary-Depth Exact Unitary Givens Conservation Corollary):
    When every rational layer satisfies unitary equality `|W_l|^2 + |G_l|^2 = q_l^2`,
    normalized 2-channel energy is conserved identically:
    `|A_L|^2 + |B_L|^2 = P_L^2 * (|A_0|^2 + |B_0|^2)`. -/
theorem complex_givens_scaled_L_layer_unitary_eq
    (ls : List ScaledLayer) (a b : Complex2)
    (h : ∀ l ∈ ls, l.w.normSq + l.g.normSq = l.q * l.q) :
    (scaledGivensStack ls (a, b)).1.normSq + (scaledGivensStack ls (a, b)).2.normSq =
      (denomProd ls * denomProd ls) * (a.normSq + b.normSq) := by
  rw [complex_givens_scaled_energy_product ls a b, gainEnergyProd_eq_denomProd_sq ls h]

/-- Theorem 7o (Arbitrary-Depth Scaled Scalar Convex-Contracting StateFlow Bound):
    For any finite stack of nontrivial rational scalar layers satisfying
    `2 * (|W_l|^2 + |G_l|^2) ≤ q_l^2`, both denominator-cleared shift-register channels
    satisfy `|A_L|^2 ≤ P_L^2 * E` and `|B_L|^2 ≤ P_L^2 * E` (max-register envelope invariant). -/
theorem complex_stateflow_scaled_convex_L_layer :
    ∀ (ls : List ScaledLayer) (a b : Complex2) (E : Int),
      0 ≤ E → a.normSq ≤ E → b.normSq ≤ E →
      (∀ l ∈ ls, 2 * (l.w.normSq + l.g.normSq) ≤ l.q * l.q) →
      (scaledScalarStack ls (a, b)).1.normSq ≤ (denomProd ls * denomProd ls) * E ∧
      (scaledScalarStack ls (a, b)).2.normSq ≤ (denomProd ls * denomProd ls) * E
  | [], _, _, _, _, ha, hb, _ => by
      simp [scaledScalarStack, denomProd]
      exact ⟨ha, hb⟩
  | l :: rest, a, b, E, hE, ha, hb, h => by
      simp only [scaledScalarStack, denomProd]
      have hqq : 0 ≤ l.q * l.q := int_sq_nonneg l.q
      have hE' : 0 ≤ (l.q * l.q) * E := Int.mul_nonneg hqq hE
      have ha' : (Complex2.add (Complex2.mul l.w a) (Complex2.mul l.g b)).normSq ≤ (l.q * l.q) * E :=
        complex_stateflow_convex_bound l.w l.g a b (l.q * l.q) E hE ha hb (h l (by simp))
      have hb' : (Complex2.scale l.q a).normSq ≤ (l.q * l.q) * E := by
        rw [complex_scale_normSq l.q a]
        exact Int.mul_le_mul_of_nonneg_left ha hqq
      have ih := complex_stateflow_scaled_convex_L_layer rest
        (Complex2.add (Complex2.mul l.w a) (Complex2.mul l.g b))
        (Complex2.scale l.q a)
        ((l.q * l.q) * E) hE' ha' hb' (fun x hx => h x (by simp [hx]))
      have heq : (denomProd rest * denomProd rest) * ((l.q * l.q) * E) =
          (l.q * denomProd rest) * (l.q * denomProd rest) * E := by grind
      rw [heq] at ih
      exact ih

/-- Concrete Lean-verified nontrivial rational mixing witnesses (nonzero W and G). -/
example : let l : ScaledLayer := ⟨⟨3, 0⟩, ⟨0, 4⟩, 5, by omega⟩; l.w.normSq + l.g.normSq = l.q * l.q := by decide
example : let l : ScaledLayer := ⟨⟨4, 2⟩, ⟨0, 2⟩, 5, by omega⟩; l.w.normSq + l.g.normSq ≤ l.q * l.q := by decide
example : let l : ScaledLayer := ⟨⟨3, 4⟩, ⟨4, -3⟩, 10, by omega⟩; 2 * (l.w.normSq + l.g.normSq) ≤ l.q * l.q := by decide
example : let l : ScaledLayer := ⟨⟨3, 3⟩, ⟨4, -2⟩, 10, by omega⟩; 2 * (l.w.normSq + l.g.normSq) ≤ l.q * l.q := by decide

end FourD
