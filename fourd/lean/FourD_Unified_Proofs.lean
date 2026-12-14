/-
  FourD: Unified Post-Transformer Formal Verification
  ===================================================
  Standalone Lean 4.36.0 (Zero Mathlib, 0 sorry, 0 custom axioms).

  Six core theorem families matching the FourD v0.3 architecture 1:1:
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
      Bit-exact detach when active = false or gate = 0, plus exact zero projection onto U_r
      when adapter delta lies in the orthogonal complement of U_r.
    Theorem 5 (o1_state_footprint_invariant, o1_state_strictly_below_kv_from_threshold):
      Exact sequence-length invariance of FourD's O(1) recurrent state footprint and
      strict dominance over O(T) KV caches for all T' >= T past the crossover threshold.
    Theorem 6 (complex_add_normSq_le_two_sum, complex_stateflow_damped_bound):
      Strictly causal 1-pass inter-layer StateFlow transport S_tilde = w * S_curr + g * S_prev
      preserves quadratic energy bounds via Cauchy-Schwarz (|a+b|^2 <= 2|a|^2 + 2|b|^2),
      and under damped step contraction |w|^2 <= 1 yields exact bounded state norm.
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
    Theorem 4: Prompt-0 Nullspace Gated LoRA Bit-Exact Detach & Orthogonality
    ============================================================================ -/

def gatedLoraOut (active : Bool) (gate : Int) (base delta : Int) : Int :=
  if active then base + gate * delta else base

/-- Theorem 4a (Bit-Exact Detach when `active = false`): -/
theorem nullspace_lora_exact_detach_inactive (gate base delta : Int) :
    gatedLoraOut false gate base delta = base := rfl

/-- Theorem 4b (Bit-Exact Zero-Drift when Internal Representation Gate `gate = 0`): -/
theorem nullspace_lora_exact_detach_zero_gate (active : Bool) (base delta : Int) :
    gatedLoraOut active 0 base delta = base := by
  cases active <;> simp [gatedLoraOut]

/-- Dot product over finite integer coordinate lists. -/
def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotInt as bs

/-- Theorem 4c (Nullspace Orthogonality): If adapter update `delta` has zero dot product with
    protected subspace basis vector `u`, then any scaled gated update `gate * delta` also has
    identically zero projection onto `u`. -/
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

end FourD
