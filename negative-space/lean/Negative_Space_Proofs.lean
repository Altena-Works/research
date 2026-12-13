/-
  Do Language Models Dream of Negative Space? — Paper 1 Formal Verification
  =========================================================================
  Standalone Lean 4.36.0 formalization (zero Mathlib, 0 sorry, 0 custom axioms).
  Verifies strictly the 10 structural & probability-algebra lemmas of Subtractive
  Adaptation (Lemmas 1–10); makes zero claims about training dynamics or task quality.

    Lemma 1  : 2P-Set order-invariance & exact module-level revocation
    Lemma 2  : Best-of-N unconditional sample-bounded amplification 1 - (1 - p)^N ≤ N·p
    Lemma 3  : Fixed-event truncation amplification & E_hard memory-masking independence
    Lemma 4  : Verifier-error precision ceiling (exact 50% threshold at (1-g)Z ≤ f(1-Z))
    Lemma 5  : Conditional latent-trajectory invariance P_I(z, y)·P_0(y) = P_0(z, y)·P_I(y)
    Lemma 6  : Finite-N non-abstention capacity monotonicity & abstention equivalence
    Lemma 7  : Exact verifier precision-threshold equivalence at arbitrary margin ε
    Lemma 8  : Exact finite-N revocation TV identity (division-free)
    Lemma 9  : Generalized finite-N TV identity for arbitrary constraint sets (subsumes Lemma 8)
    Lemma 10 : History-induced trajectory irreversibility coupling bound
-/

universe u v

namespace NegativeSpacePaper1

/-! ============================================================================
    Prelude: Minimal Unified Commutative & Linearly Ordered Ring Foundation
    ============================================================================ -/

class CommRing (R : Type u) extends Add R, Mul R, Neg R, Zero R, One R where
  add_assoc    : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm     : ∀ a b : R, a + b = b + a
  zero_add     : ∀ a : R, 0 + a = a
  add_left_neg : ∀ a : R, -a + a = 0
  mul_assoc    : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm     : ∀ a b : R, a * b = b * a
  one_mul      : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c

instance [CommRing R] : Sub R where
  sub a b := a + (-b)

namespace CommRing

variable {R : Type u} [CommRing R]

def two : R := (1 : R) + 1

def natMul : Nat → R → R
  | 0, _     => 0
  | n + 1, x => natMul n x + x

def ringPow : R → Nat → R
  | _, 0     => 1
  | x, n + 1 => x * ringPow x n

theorem sub_eq_add_neg (a b : R) : a - b = a + (-b) := rfl

theorem add_zero (a : R) : a + 0 = a := by
  rw [add_comm, zero_add]

theorem add_right_neg (a : R) : a + (-a) = 0 := by
  rw [add_comm, add_left_neg]

theorem mul_one (a : R) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 := congrArg (-a + ·) h
  rw [← add_assoc, ← add_assoc, add_left_neg, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [← left_distrib, add_zero, add_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [add_right_neg, h]

theorem neg_neg (a : R) : -(-a) = a :=
  neg_eq_of_add_eq_zero (add_left_neg a)

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero
  calc
    (a + b) + (-a + -b) = (a + -a) + (b + -b) := by
      rw [add_assoc, ← add_assoc b (-a), add_comm b (-a), add_assoc (-a) b, ← add_assoc]
    _ = 0 + 0 := by rw [add_right_neg, add_right_neg]
    _ = 0 := add_zero 0

theorem sub_self (a : R) : a - a = 0 :=
  add_right_neg a

theorem right_distrib_sub (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, sub_eq_add_neg]

theorem two_mul (a : R) : two * a = a + a := by
  rw [two, right_distrib, one_mul]

end CommRing

class LinearOrderedCommRing (R : Type u) extends CommRing R, LE R, LT R where
  le_refl          : ∀ a : R, a ≤ a
  le_trans         : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_total         : ∀ a b : R, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : R, a < b ↔ a ≤ b ∧ ¬(b ≤ a)
  add_le_add_left  : ∀ {a b : R}, a ≤ b → ∀ c : R, c + a ≤ c + b
  mul_nonneg       : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos          : ∀ {a b : R}, 0 < a → 0 < b → 0 < a * b
  zero_lt_one      : (0 : R) < 1

/-- Consistency witness: `Int` satisfies `LinearOrderedCommRing`. -/
instance : LinearOrderedCommRing Int where
  add_assoc        := Int.add_assoc
  add_comm         := Int.add_comm
  zero_add         := Int.zero_add
  add_left_neg     := Int.add_left_neg
  mul_assoc        := Int.mul_assoc
  mul_comm         := Int.mul_comm
  one_mul          := Int.one_mul
  left_distrib     := Int.mul_add
  le_refl          := Int.le_refl
  le_trans         := fun h1 h2 => Int.le_trans h1 h2
  le_total         := Int.le_total
  lt_iff_le_not_le := fun _ _ => by omega
  add_le_add_left  := fun h c => by omega
  mul_nonneg       := fun ha hb => Int.mul_nonneg ha hb
  mul_pos          := fun ha hb => Int.mul_pos ha hb
  zero_lt_one      := by omega

namespace LinearOrderedCommRing

open CommRing

variable {R : Type u} [LinearOrderedCommRing R]

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b :=
  ((lt_iff_le_not_le a b).mp h).1

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right hab c) (add_le_add_left hcd b)

theorem add_le_add_left_iff {a b c : R} : c + a ≤ c + b ↔ a ≤ b := by
  constructor
  · intro h
    have h1 := add_le_add_left h (-c)
    rw [← add_assoc, ← add_assoc, add_left_neg, zero_add, zero_add] at h1
    exact h1
  · intro h
    exact add_le_add_left h c

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := add_le_add_right h (-a)
  rw [add_right_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right h a
  rw [zero_add, sub_eq_add_neg, add_assoc, add_left_neg, add_zero] at h1
  exact h1

theorem mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  apply le_of_sub_nonneg
  rw [← right_distrib_sub]
  exact mul_nonneg (sub_nonneg_of_le hab) hc

theorem mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) :
    c * a ≤ c * b := by
  rw [mul_comm c a, mul_comm c b]
  exact mul_le_mul_of_nonneg_right hab hc

theorem one_sub_le_one {p : R} (hp : 0 ≤ p) : (1 : R) - p ≤ 1 := by
  apply le_of_sub_nonneg
  have h : (1 : R) - (1 - p) = p := by
    rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, ← add_assoc, add_right_neg, zero_add]
  rw [h]
  exact hp

end LinearOrderedCommRing

/-! ============================================================================
    LEMMA 1: 2P-Set Order-Invariance & Exact Module-Level Revocation
    ============================================================================ -/

section Lemma1

variable {Id : Type u} {Y : Type v}

/-- Active experience membership in a 2P-Set `D_active = D_add \ D_revoke`. -/
def activeMem (d_add d_rev : List Id) (e : Id) : Prop :=
  e ∈ d_add ∧ e ∉ d_rev

/-- Union exclusion predicate over active 2P-Set experiences (pure OR aggregation). -/
def unionExcluded (pred : Id → Y → Prop) (d_add d_rev : List Id) (y : Y) : Prop :=
  ∃ e : Id, activeMem d_add d_rev e ∧ pred e y

/-- Lemma 1(a) (Order-Invariance): Any permutation or reordering of `D_add` and `D_revoke`
    preserving membership induces the exact same exclusion set for every output `y`. -/
theorem twop_set_order_invariant
    (pred : Id → Y → Prop) (d_add₁ d_add₂ d_rev₁ d_rev₂ : List Id)
    (h_add : ∀ e : Id, e ∈ d_add₁ ↔ e ∈ d_add₂)
    (h_rev : ∀ e : Id, e ∈ d_rev₁ ↔ e ∈ d_rev₂)
    (y : Y) :
    unionExcluded pred d_add₁ d_rev₁ y ↔ unionExcluded pred d_add₂ d_rev₂ y := by
  constructor
  · intro ⟨e, ⟨ha, hr⟩, hp⟩
    exact ⟨e, ⟨(h_add e).mp ha, fun h => hr ((h_rev e).mpr h)⟩, hp⟩
  · intro ⟨e, ⟨ha, hr⟩, hp⟩
    exact ⟨e, ⟨(h_add e).mpr ha, fun h => hr ((h_rev e).mp h)⟩, hp⟩

/-- Lemma 1(b) (Exact Module-Level Revocation): Adding a fresh commitment ID `e0`
    and subsequently revoking `e0` restores the exact original exclusion set. -/
theorem twop_set_exact_revocation
    (pred : Id → Y → Prop) (d_add d_rev : List Id) (e0 : Id)
    (h_fresh : e0 ∉ d_add) (y : Y) :
    unionExcluded pred (e0 :: d_add) (e0 :: d_rev) y ↔ unionExcluded pred d_add d_rev y := by
  constructor
  · intro ⟨e, ⟨ha, hr⟩, hp⟩
    cases ha with
    | head => exact False.elim (hr (List.Mem.head d_rev))
    | tail _ ha' =>
      exact ⟨e, ⟨ha', fun hr' => hr (List.Mem.tail e0 hr')⟩, hp⟩
  · intro ⟨e, ⟨ha, hr⟩, hp⟩
    refine ⟨e, ⟨List.Mem.tail e0 ha, ?_⟩, hp⟩
    intro hmem
    cases hmem with
    | head => exact h_fresh ha
    | tail _ hr' => exact hr hr'

end Lemma1

/-! ============================================================================
    LEMMA 2: Unconditional Best-of-N Sample-Bounded Amplification
    ============================================================================ -/

section Lemma2

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

theorem ringPow_one_sub_bounds {p : R} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (N : Nat) :
    0 ≤ ringPow (1 - p) N ∧ ringPow (1 - p) N ≤ 1 := by
  induction N with
  | zero =>
    exact ⟨le_of_lt zero_lt_one, le_refl 1⟩
  | succ n ih =>
    simp only [ringPow]
    have h1mp0 : 0 ≤ 1 - p := sub_nonneg_of_le hp1
    have h1mp1 : 1 - p ≤ 1 := one_sub_le_one hp0
    refine ⟨mul_nonneg h1mp0 ih.1, ?_⟩
    have h1 := mul_le_mul_of_nonneg_right h1mp1 ih.1
    rw [one_mul] at h1
    exact le_trans h1 ih.2

/-- Lemma 2 (Sample-Bounded Unconditional Amplification):
    For any base event probability `0 ≤ p ≤ 1` and sample budget `N : Nat`,
      `1 - (1 - p)^N ≤ N · p`,
    bounding the probability of emitting any rare event `B` under arbitrary
    selection from `N` i.i.d. base draws (independent of verifier accuracy). -/
theorem sample_bounded_amplification {p : R} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (N : Nat) :
    1 - ringPow (1 - p) N ≤ natMul N p := by
  induction N with
  | zero =>
    simp only [ringPow, natMul]
    rw [sub_self]
    exact le_refl 0
  | succ n ih =>
    simp only [ringPow, natMul]
    let q := ringPow (1 - p) n
    have hid : 1 - (1 - p) * q = (1 - q) + p * q := by
      rw [right_distrib_sub, one_mul, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg,
          ← add_assoc, ← sub_eq_add_neg]
    rw [hid]
    have hq_le1 : q ≤ 1 := (ringPow_one_sub_bounds hp0 hp1 n).2
    have hpq : p * q ≤ p := by
      have h := mul_le_mul_of_nonneg_left hq_le1 hp0
      rw [mul_one] at h
      exact h
    exact add_le_add ih hpq

end Lemma2

/-! ============================================================================
    LEMMA 3: Fixed-Event Truncation Amplification & E_hard Memory Independence
    ============================================================================ -/

section Lemma3

open CommRing LinearOrderedCommRing

/-- Lemma 3(a) (Division-Free Truncation Bound):
    For fixed-event conditioning `P_I(B) · Z = P_0(B ∩ A)` where
    `P_0(B ∩ A) + P_0(B \ A) = P_0(B)` and `0 ≤ P_0(B \ A)`,
      `P_I(B) · Z ≤ P_0(B)`. -/
theorem truncated_event_amplification {R : Type u} [LinearOrderedCommRing R]
    (P_I_B Z P_0_BA P_0_BnotA P_0_B : R)
    (h_cond : P_I_B * Z = P_0_BA)
    (h_part : P_0_BA + P_0_BnotA = P_0_B)
    (h_nonneg : 0 ≤ P_0_BnotA) :
    P_I_B * Z ≤ P_0_B := by
  rw [h_cond, ← h_part]
  have h := add_le_add_left h_nonneg P_0_BA
  rw [add_zero] at h
  exact h

/-- Combined DAG output exclusion: `E_hard(x, D_active)` is memory-independent,
    while `E_soft(x, M')` may depend on the masked memory state `M'`. -/
def dagExcluded {X Mem Id Y : Type u}
    (E_hard : X → List Id → List Id → Y → Prop)
    (E_soft : X → Mem → Y → Prop)
    (x : X) (d_add d_rev : List Id) (m : Mem) (y : Y) : Prop :=
  E_hard x d_add d_rev y ∨ E_soft x m y

/-- Lemma 3(b) (`E_hard` Memory-Masking Independence):
    Masking or mutating memory `m₁ ↦ m₂` can never disable a hard commitment veto. -/
theorem ehard_memory_independence {X Mem Id Y : Type u}
    (E_hard : X → List Id → List Id → Y → Prop)
    (E_soft : X → Mem → Y → Prop)
    (x : X) (d_add d_rev : List Id) (m₁ m₂ : Mem) (y : Y)
    (hhard : E_hard x d_add d_rev y) :
    dagExcluded E_hard E_soft x d_add d_rev m₁ y ∧
    dagExcluded E_hard E_soft x d_add d_rev m₂ y :=
  ⟨Or.inl hhard, Or.inl hhard⟩

end Lemma3

/-! ============================================================================
    LEMMA 4: Verifier-Error Precision Ceiling (Exact 50% Boundary)
    ============================================================================ -/

section Lemma4

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Observed acceptance probability under verifier false-accept rate `f`
    and false-reject rate `g`: `Ẑ = (1 - g)·Z + f·(1 - Z)`. -/
def obsAccept (Z f g : R) : R :=
  (1 - g) * Z + f * (1 - Z)

/-- Lemma 4(a) (Exact 50% Verifier Precision Boundary):
    In division-free product form, true compliance upon acceptance is at most `1/2`
    (`2 · (1 - g)Z ≤ Ẑ`) if and only if `(1 - g)Z ≤ f(1 - Z)`. -/
theorem verifier_precision_ceiling_iff (Z f g : R) :
    two * ((1 - g) * Z) ≤ obsAccept Z f g ↔ (1 - g) * Z ≤ f * (1 - Z) := by
  unfold obsAccept
  rw [two_mul]
  exact add_le_add_left_iff

/-- Lemma 4(b) (Rare-Commitment Ceiling Corollary):
    Whenever `0 ≤ Z`, `0 ≤ g`, and `Z ≤ f·(1 - Z)`, verifier false accepts
    force true compliance precision to at most `50%` (`2·(1 - g)Z ≤ Ẑ`). -/
theorem verifier_precision_ceiling (Z f g : R)
    (hZ0 : 0 ≤ Z) (hg0 : 0 ≤ g) (hrare : Z ≤ f * (1 - Z)) :
    two * ((1 - g) * Z) ≤ obsAccept Z f g := by
  rw [verifier_precision_ceiling_iff]
  have h1 : (1 - g) * Z ≤ 1 * Z := mul_le_mul_of_nonneg_right (one_sub_le_one hg0) hZ0
  rw [one_mul] at h1
  exact le_trans h1 hrare

end Lemma4

/-! ============================================================================
    LEMMA 5: Conditional Latent-Trajectory Invariance
    ============================================================================ -/

section Lemma5

open CommRing

/-- Lemma 5 (Conditional Latent-Trajectory Invariance):
    When output exclusion depends solely on the final response `y` (not on the
    internal reasoning trace `z`), both `P_I(z, y)` and `P_I(y)` share the exact
    same normalization factor `Z`, so for every accepted `y`:
      `P_I(z, y) · P_0(y) = P_0(z, y) · P_I(y)` (i.e. `P_I(z | y) = P_0(z | y)`). -/
theorem conditional_latent_trajectory_invariance {R : Type u} [CommRing R]
    (P_I_zy P_0_zy P_I_y P_0_y Z : R)
    (h_joint : P_I_zy * Z = P_0_zy)
    (h_marg  : P_I_y  * Z = P_0_y) :
    P_I_zy * P_0_y = P_0_zy * P_I_y := by
  calc
    P_I_zy * P_0_y = P_I_zy * (P_I_y * Z) := by rw [← h_marg]
    _              = (P_I_zy * Z) * P_I_y := by rw [mul_comm P_I_y Z, ← mul_assoc]
    _              = P_0_zy * P_I_y       := by rw [h_joint]

end Lemma5

/-! ============================================================================
    LEMMA 6: Finite-N Non-Abstention Capacity Monotonicity (Sec 4.1)
    ============================================================================ -/

section Lemma6

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Lemma 6(a) (Abstention Antitonicity):
    For `0 ≤ Z₁ ≤ Z₂ ≤ 1` and any finite sample budget `N : Nat`,
      `(1 - Z₂)^N ≤ (1 - Z₁)^N`. -/
theorem capacity_abstention_antitone {Z₁ Z₂ : R}
    (h0 : 0 ≤ Z₁) (hle : Z₁ ≤ Z₂) (h1 : Z₂ ≤ 1) (N : Nat) :
    ringPow (1 - Z₂) N ≤ ringPow (1 - Z₁) N := by
  have h1m2_0 : 0 ≤ 1 - Z₂ := sub_nonneg_of_le h1
  have h1m1_0 : 0 ≤ 1 - Z₁ := sub_nonneg_of_le (le_trans hle h1)
  have h1m_le : 1 - Z₂ ≤ 1 - Z₁ := by
    apply le_of_sub_nonneg
    have hdiff : (1 - Z₁) - (1 - Z₂) = Z₂ - Z₁ := by
      rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg]
      rw [add_comm (1 : R) (-Z₁), add_assoc, ← add_assoc (1 : R) (-1), add_right_neg, zero_add]
      rw [add_comm (-Z₁) Z₂, sub_eq_add_neg]
    rw [hdiff]
    exact sub_nonneg_of_le hle
  have h0_Z₂ : 0 ≤ Z₂ := le_trans h0 hle
  induction N with
  | zero => exact le_refl 1
  | succ n ih =>
    simp only [ringPow]
    have hp2_0 : 0 ≤ ringPow (1 - Z₂) n := (ringPow_one_sub_bounds h0_Z₂ h1 n).1
    have hstep1 : (1 - Z₂) * ringPow (1 - Z₂) n ≤ (1 - Z₁) * ringPow (1 - Z₂) n :=
      mul_le_mul_of_nonneg_right h1m_le hp2_0
    have hstep2 : (1 - Z₁) * ringPow (1 - Z₂) n ≤ (1 - Z₁) * ringPow (1 - Z₁) n :=
      mul_le_mul_of_nonneg_left ih h1m1_0
    exact le_trans hstep1 hstep2

/-- Lemma 6(b) (Non-Abstention vs Abstention Threshold Equivalence):
    `1 - δ ≤ 1 - (1 - Z)^N ↔ (1 - Z)^N ≤ δ`. -/
theorem capacity_nonabstention_iff_abstention {Z δ : R} (N : Nat) :
    1 - δ ≤ 1 - ringPow (1 - Z) N ↔ ringPow (1 - Z) N ≤ δ := by
  let a := ringPow (1 - Z) N
  change 1 - δ ≤ 1 - a ↔ a ≤ δ
  rw [sub_eq_add_neg, sub_eq_add_neg, add_le_add_left_iff]
  constructor
  · intro h
    have h1 := add_le_add_right (add_le_add_left h δ) a
    rw [add_right_neg, zero_add, add_assoc δ (-a) a, add_left_neg, add_zero] at h1
    exact h1
  · intro h
    have h1 := add_le_add_left (add_le_add_right h (-δ)) (-a)
    rw [add_right_neg, add_zero, ← add_assoc, add_left_neg, zero_add] at h1
    exact h1

end Lemma6

/-! ============================================================================
    LEMMA 7: Exact Verifier Precision-Threshold Equivalence (Sec 4.2)
    ============================================================================ -/

section Lemma7

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Lemma 7 (Exact Verifier Precision-Threshold Equivalence):
    In division-free form, achieving precision at least `1 - ε` upon acceptance
    (`(1 - ε)·Ẑ ≤ (1 - g)·Z`) is algebraically equivalent to
      `(1 - ε)·f·(1 - Z) ≤ ε·(1 - g)·Z`. -/
theorem verifier_precision_threshold_iff (Z f g ε : R) :
    (1 - ε) * obsAccept Z f g ≤ (1 - g) * Z ↔
      (1 - ε) * f * (1 - Z) ≤ ε * (1 - g) * Z := by
  unfold obsAccept
  have hlhs :
      (1 - ε) * ((1 - g) * Z + f * (1 - Z)) =
        (1 - ε) * ((1 - g) * Z) + (1 - ε) * f * (1 - Z) := by
    rw [left_distrib, mul_assoc (1 - ε) f (1 - Z)]
  have hrhs :
      (1 - g) * Z = (1 - ε) * ((1 - g) * Z) + ε * (1 - g) * Z := by
    rw [mul_assoc ε (1 - g) Z, ← right_distrib]
    have h1e : (1 - ε) + ε = 1 := by
      rw [sub_eq_add_neg, add_assoc, add_left_neg, add_zero]
    rw [h1e, one_mul]
  rw [hlhs]
  have h_iff :
      (1 - ε) * ((1 - g) * Z) + (1 - ε) * f * (1 - Z) ≤
        (1 - ε) * ((1 - g) * Z) + ε * (1 - g) * Z ↔
      (1 - ε) * f * (1 - Z) ≤ ε * (1 - g) * Z := add_le_add_left_iff
  rwa [← hrhs] at h_iff

end Lemma7

/-! ============================================================================
    LEMMA 8: Exact Finite-N Revocation TV Identity, Division-Free (Sec 4.3)
    ============================================================================ -/

section Lemma8

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Finite geometric sum `∑_{k=0}^{N-1} x^k`. -/
def geomSum : Nat → R → R
  | 0, _     => 0
  | n + 1, x => geomSum n x + ringPow x n

/-- Telescoping identity: `z · ∑_{k=0}^{N-1} (1 - z)^k = 1 - (1 - z)^N`. -/
theorem geomSum_mul_ident (z : R) (N : Nat) :
    z * geomSum N (1 - z) = 1 - ringPow (1 - z) N := by
  induction N with
  | zero =>
    simp only [geomSum, ringPow]
    rw [mul_zero, sub_self]
  | succ n ih =>
    simp only [geomSum, ringPow]
    rw [left_distrib, ih]
    let q := ringPow (1 - z) n
    change (1 - q) + z * q = 1 - (1 - z) * q
    rw [right_distrib_sub, one_mul, sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg,
        neg_add, neg_neg, ← add_assoc]

/-- Antitonicity of the finite geometric sum: for `0 ≤ zA ≤ zB ≤ 1`,
      `geomSum N (1 - zB) ≤ geomSum N (1 - zA)`. -/
theorem geomSum_antitone {zA zB : R}
    (h0 : 0 ≤ zA) (hle : zA ≤ zB) (h1 : zB ≤ 1) (N : Nat) :
    geomSum N (1 - zB) ≤ geomSum N (1 - zA) := by
  induction N with
  | zero => exact le_refl 0
  | succ n ih =>
    simp only [geomSum]
    exact add_le_add ih (capacity_abstention_antitone h0 hle h1 n)

/-- Lemma 8 (Exact Finite-N Revocation TV Identity, Division-Free):
    Establishes both the exact decomposition of `geomSum N (1 - zB) · (zB - zA)`
    into geometric-sum difference and abstention-gap terms, and its `zB`-scaled
    identity `(1 - (1 - zB)^N) · (zB - zA)`. -/
theorem revocation_finite_N_tv_identity {zA zB : R} (N : Nat) :
    geomSum N (1 - zB) * (zB - zA) =
      (geomSum N (1 - zA) - geomSum N (1 - zB)) * zA +
        (ringPow (1 - zA) N - ringPow (1 - zB) N) ∧
    zB * (geomSum N (1 - zB) * (zB - zA)) =
      (1 - ringPow (1 - zB) N) * (zB - zA) := by
  have hA : zA * geomSum N (1 - zA) = 1 - ringPow (1 - zA) N := geomSum_mul_ident zA N
  have hB : zB * geomSum N (1 - zB) = 1 - ringPow (1 - zB) N := geomSum_mul_ident zB N
  constructor
  · let gA := geomSum N (1 - zA)
    let gB := geomSum N (1 - zB)
    let rA := ringPow (1 - zA) N
    let rB := ringPow (1 - zB) N
    have hA' : gA * zA = 1 - rA := by rw [mul_comm]; exact hA
    have hB' : gB * zB = 1 - rB := by rw [mul_comm]; exact hB
    change gB * (zB - zA) = (gA - gB) * zA + (rA - rB)
    have hlhs : gB * (zB - zA) = (1 - rB) + -(gB * zA) := by
      rw [sub_eq_add_neg, left_distrib, mul_neg, hB']
    have hrhs : (gA - gB) * zA + (rA - rB) = (1 - rB) + -(gB * zA) := by
      rw [right_distrib_sub, hA']
      rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg]
      calc
        ((1 + -rA) + -(gB * zA)) + (rA + -rB)
            = ((1 + -rA) + (rA + -rB)) + -(gB * zA) := by
              rw [add_assoc (1 + -rA), add_comm (-(gB * zA)) (rA + -rB), ← add_assoc]
        _ = (1 + ((-rA + rA) + -rB)) + -(gB * zA) := by
              rw [add_assoc 1 (-rA) (rA + -rB), ← add_assoc (-rA) rA (-rB)]
        _ = (1 + -rB) + -(gB * zA) := by
              rw [add_left_neg, zero_add]
    rw [hlhs, hrhs]
  · rw [← mul_assoc, hB]

end Lemma8

/-! ============================================================================
    LEMMA 9: Generalized Finite-N TV Identity for Arbitrary Constraint Sets
    ============================================================================ -/

section Lemma9

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Order maximum in a decidable linearly ordered commutative ring. -/
def ringMax [DecidableRel (· ≤ · : R → R → Prop)] (a b : R) : R :=
  if a ≤ b then b else a

/-- Order minimum in a decidable linearly ordered commutative ring. -/
def ringMin [DecidableRel (· ≤ · : R → R → Prop)] (a b : R) : R :=
  if a ≤ b then a else b

/-- Common probability mass of finite-`N` best-of-`N` distributions `Q_A^N` and `Q_B^N`
    with intersection mass `c = P_0(A ∩ B)` and `m = max(P_0(A), P_0(B))`:
      `commonMass(c, m, N) = c · h_N(m) + (1 - m)^N`. -/
def commonMass (c m : R) (N : Nat) : R :=
  c * geomSum N (1 - m) + ringPow (1 - m) N

/-- Finite-`N` total variation distance `D_TV(Q_A^N, Q_B^N) = 1 - commonMass(c, m, N)`. -/
def generalizedFiniteNTV (c m : R) (N : Nat) : R :=
  1 - commonMass c m N

/-- Lemma 9(a) (Common-Mass Min/Max Reduction):
    For arbitrary acceptance probabilities `0 ≤ a, b ≤ 1` (without assuming `A ⊆ B`)
    and antisymmetric order `≤`,
      `c · min(h_N(a), h_N(b)) + (1 - max(a, b))^N = c · h_N(max(a, b)) + (1 - max(a, b))^N`. -/
theorem common_mass_min_eq_max
    [DecidableRel (· ≤ · : R → R → Prop)]
    (h_antisymm : ∀ x y : R, x ≤ y → y ≤ x → x = y)
    {a b : R} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 ≤ b) (hb1 : b ≤ 1)
    (c : R) (N : Nat) :
    c * ringMin (geomSum N (1 - a)) (geomSum N (1 - b)) + ringPow (1 - ringMax a b) N =
      commonMass c (ringMax a b) N := by
  unfold commonMass ringMin ringMax
  by_cases hab : a ≤ b
  · simp only [hab, ↓reduceIte]
    have hge : geomSum N (1 - b) ≤ geomSum N (1 - a) :=
      geomSum_antitone ha0 hab hb1 N
    by_cases hle : geomSum N (1 - a) ≤ geomSum N (1 - b)
    · simp only [hle, ↓reduceIte]
      rw [h_antisymm _ _ hle hge]
    · simp only [hle, ↓reduceIte]
  · simp only [hab, ↓reduceIte]
    have hba : b ≤ a := by
      rcases le_total a b with h | h
      · exact absurd h hab
      · exact h
    have hle : geomSum N (1 - a) ≤ geomSum N (1 - b) :=
      geomSum_antitone hb0 hba ha1 N
    simp only [hle, ↓reduceIte]

/-- Lemma 9(b) (Generalized Finite-N TV Identity, Division-Free):
    For any `c, m : R` and `N : Nat`,
      (1) `D_TV(Q_A^N, Q_B^N) = 1 - (c · h_N(m) + (1 - m)^N) = (m - c) · h_N(m)`
      (2) `m · D_TV(Q_A^N, Q_B^N) = (1 - (1 - m)^N) · (m - c)`. -/
theorem generalized_finite_N_tv_identity (c m : R) (N : Nat) :
    generalizedFiniteNTV c m N = (m - c) * geomSum N (1 - m) ∧
    m * generalizedFiniteNTV c m N = (1 - ringPow (1 - m) N) * (m - c) := by
  have hm : m * geomSum N (1 - m) = 1 - ringPow (1 - m) N := geomSum_mul_ident m N
  have h1 : generalizedFiniteNTV c m N = (m - c) * geomSum N (1 - m) := by
    unfold generalizedFiniteNTV commonMass
    let g := geomSum N (1 - m)
    let r := ringPow (1 - m) N
    change 1 - (c * g + r) = (m - c) * g
    have hlhs : 1 - (c * g + r) = (1 - r) - c * g := by
      rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg, neg_add]
      rw [add_comm (-(c * g)) (-r), ← add_assoc]
    rw [hlhs, ← hm, right_distrib_sub]
  refine ⟨h1, ?_⟩
  rw [h1, mul_comm (m - c) (geomSum N (1 - m)), ← mul_assoc, hm]

/-- Lemma 9(c) (Exact Subsumption of Lemma 8 when `A ⊆ B`):
    When `A ⊆ B` (so `c = a`, `a ≤ b`, and `m = max(a, b) = b`),
    `generalizedFiniteNTV a (ringMax a b) N` specializes identically to Lemma 8's
    revocation TV identity `geomSum N (1 - b) * (b - a)` and its `b`-scaled form. -/
theorem generalized_finite_N_tv_subsumes_lemma8
    [DecidableRel (· ≤ · : R → R → Prop)]
    {a b : R} (hab : a ≤ b) (N : Nat) :
    generalizedFiniteNTV a (ringMax a b) N =
      (geomSum N (1 - a) - geomSum N (1 - b)) * a +
        (ringPow (1 - a) N - ringPow (1 - b) N) ∧
    b * generalizedFiniteNTV a (ringMax a b) N =
      (1 - ringPow (1 - b) N) * (b - a) := by
  have hmax : ringMax a b = b := by
    unfold ringMax
    simp [hab]
  rw [hmax]
  have hgen := generalized_finite_N_tv_identity a b N
  have hlem8 := revocation_finite_N_tv_identity (zA := a) (zB := b) N
  constructor
  · rw [hgen.1, mul_comm (b - a) (geomSum N (1 - b)), hlem8.1]
  · exact hgen.2

end Lemma9

/-! ============================================================================
    LEMMA 10: History-Induced Trajectory Irreversibility Coupling Bound
    ============================================================================ -/

section Lemma10

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Lemma 10(a) (Direct Bernoulli Coupling Bound):
    For any single-draw total variation drift `0 ≤ d ≤ 1` and sample budget `N : Nat`,
      `1 - (1 - d)^N ≤ N · d`. -/
theorem coupling_bernoulli_bound {d : R} (hd0 : 0 ≤ d) (hd1 : d ≤ 1) (N : Nat) :
    1 - ringPow (1 - d) N ≤ natMul N d :=
  sample_bounded_amplification hd0 hd1 N

/-- Lemma 10(b) (Trajectory Irreversibility Coupling Bound on Coupled `N`-Draw Model):
    Under a maximal i.i.d. coupling of `N` draws from `(P_H, P_0)` with single-draw
    mismatch probability `d = D_TV(P_H, P_0) ∈ [0, 1]`, if the output selection functional
    `Q_B^N` agrees whenever all `N` coupled draws match (so
    `D_TV(Q_B^N(P_H), Q_B^N(P_0)) ≤ p_mismatch` and `p_mismatch + (1 - d)^N ≤ 1`), then
      `D_TV(Q_B^N(P_H), Q_B^N(P_0)) ≤ 1 - (1 - d)^N ≤ N · d`. -/
theorem trajectory_irreversibility_coupling_bound
    {d d_tv p_mismatch : R} (N : Nat)
    (hd0 : 0 ≤ d) (hd1 : d ≤ 1)
    (h_tv_le : d_tv ≤ p_mismatch)
    (h_couple : p_mismatch + ringPow (1 - d) N ≤ 1) :
    d_tv ≤ 1 - ringPow (1 - d) N ∧
    1 - ringPow (1 - d) N ≤ natMul N d ∧
    d_tv ≤ natMul N d := by
  have hp_le : p_mismatch ≤ 1 - ringPow (1 - d) N := by
    have h1 := add_le_add_right h_couple (-ringPow (1 - d) N)
    rw [add_assoc, add_right_neg, add_zero, ← sub_eq_add_neg] at h1
    exact h1
  have h_dtv_1 : d_tv ≤ 1 - ringPow (1 - d) N := le_trans h_tv_le hp_le
  have h_bern : 1 - ringPow (1 - d) N ≤ natMul N d := coupling_bernoulli_bound hd0 hd1 N
  exact ⟨h_dtv_1, h_bern, le_trans h_dtv_1 h_bern⟩

end Lemma10

end NegativeSpacePaper1
