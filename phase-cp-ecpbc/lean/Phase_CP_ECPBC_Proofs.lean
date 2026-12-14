/-
  Paper 5: Phase-CP & Entropy-Guided Character-Preserving Byte Chunking (E-CPBC)
  ===============================================================================
  Standalone Lean 4.36.0 formalization (zero Mathlib, 0 gaps, 0 custom axioms).
  Machine-checks the 6 core structural theorem families of Phase-CP / E-CPBC (v0.4):

    Theorem P5-1 : Unit-Norm Closure & Common-Byte Phase Cancellation (`Phase-CP`)
    Theorem P5-2 : UTF-8 Continuation Guard Preserves Character Boundaries (`E-CPBC`)
    Theorem P5-3 : Hard-Flush Lossless Byte Bijection & Revocation Isolation
    Theorem P5-4 : Iso-Information Patch Count Upper Bound (Division-Free)
    Theorem P5-5 : Unit-Quaternion Left/Right Context Isometry, Substitution/Swap
                   Identities & Pure-Imaginary AABB=BBAA Counterexample (v0.4)
    Theorem P5-6 : Integer Affine Fingerprint Associativity, Identity & Odd
                   Coefficient Mod-2^k Invertibility (v0.4)
-/

universe u

namespace Paper5PhaseCP

/-! ============================================================================
    Prelude: Minimal Self-Contained Commutative Ring Foundation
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

/-- Consistency witness: `Int` satisfies `CommRing`. -/
instance : CommRing Int where
  add_assoc    := Int.add_assoc
  add_comm     := Int.add_comm
  zero_add     := Int.zero_add
  add_left_neg := Int.add_left_neg
  mul_assoc    := Int.mul_assoc
  mul_comm     := Int.mul_comm
  one_mul      := Int.one_mul
  left_distrib := Int.mul_add

namespace CommRing

variable {R : Type u} [CommRing R]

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

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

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

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem left_distrib_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, left_distrib, mul_neg, sub_eq_add_neg]

theorem right_distrib_sub (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, sub_eq_add_neg]

end CommRing

/-! ============================================================================
    THEOREM P5-1: Phase-CP Unit-Norm Closure & Common-Byte Phase Cancellation
    ============================================================================ -/

section TheoremP5_1

open CommRing

variable {R : Type u} [CommRing R]

/-- 2D phase phasor `(c, s)` representing a point on the unit circle `c² + s² = 1`. -/
structure PhaseVec (R : Type u) where
  c : R
  s : R

/-- Complex rotation product `(c1, s1) ⊗ (c2, s2) = (c1·c2 - s1·s2, c1·s2 + s1·c2)`. -/
def phaseMul (u v : PhaseVec R) : PhaseVec R :=
  ⟨u.c * v.c - u.s * v.s, u.c * v.s + u.s * v.c⟩

/-- Identity phasor `(1, 0)`. -/
def phaseOne : PhaseVec R := ⟨1, 0⟩

/-- Squared Euclidean norm `c² + s²`. -/
def normSq (u : PhaseVec R) : R :=
  u.c * u.c + u.s * u.s

/-- Real inner product `c1·c2 + s1·s2`. -/
def phaseInner (u v : PhaseVec R) : R :=
  u.c * v.c + u.s * v.s

/-- Arbitrary-length n-gram phase product fold `z_1 ⊗ z_2 ⊗ ... ⊗ z_K`. -/
def foldPhase : List (PhaseVec R) → PhaseVec R
  | []      => phaseOne
  | x :: xs => phaseMul x (foldPhase xs)

theorem normSq_phaseOne : normSq (phaseOne (R := R)) = 1 := by
  unfold normSq phaseOne
  rw [mul_one, mul_zero, add_zero]

/-- Key algebraic identity: `inner (z ⊗ u) (z ⊗ v) = normSq z · inner u v`. -/
theorem phaseInner_phaseMul_left (z u v : PhaseVec R) :
    phaseInner (phaseMul z u) (phaseMul z v) = normSq z * phaseInner u v := by
  unfold phaseInner phaseMul normSq
  -- Expand LHS: (zc*uc - zs*us)*(zc*vc - zs*vs) + (zc*us + zs*uc)*(zc*vs + zs*vc)
  have h1 : (z.c * u.c - z.s * u.s) * (z.c * v.c - z.s * v.s) =
      (z.c * z.c) * (u.c * v.c) + (z.s * z.s) * (u.s * v.s) +
      (-((z.c * z.s) * (u.c * v.s)) + -((z.c * z.s) * (u.s * v.c))) := by
    rw [right_distrib_sub, left_distrib_sub, left_distrib_sub]
    rw [sub_eq_add_neg, sub_eq_add_neg, sub_eq_add_neg]
    rw [show -((z.s * u.s) * (z.c * v.c) + -((z.s * u.s) * (z.s * v.s))) =
        -((z.s * u.s) * (z.c * v.c)) + (z.s * u.s) * (z.s * v.s) by
      apply neg_eq_of_add_eq_zero
      rw [add_assoc, ← add_assoc (-((z.s * u.s) * (z.s * v.s))), add_comm (-((z.s * u.s) * (z.s * v.s))),
          add_assoc, add_left_neg, add_zero, add_right_neg]]
    have e1 : (z.c * u.c) * (z.c * v.c) = (z.c * z.c) * (u.c * v.c) := by
      rw [mul_assoc, ← mul_assoc u.c z.c v.c, mul_comm u.c z.c, mul_assoc z.c u.c v.c, ← mul_assoc]
    have e2 : (z.c * u.c) * (z.s * v.s) = (z.c * z.s) * (u.c * v.s) := by
      rw [mul_assoc, ← mul_assoc u.c z.s v.s, mul_comm u.c z.s, mul_assoc z.s u.c v.s, ← mul_assoc]
    have e3 : (z.s * u.s) * (z.c * v.c) = (z.c * z.s) * (u.s * v.c) := by
      rw [mul_assoc, ← mul_assoc u.s z.c v.c, mul_comm u.s z.c, mul_assoc z.c u.s v.c, ← mul_assoc,
          mul_comm z.s z.c]
    have e4 : (z.s * u.s) * (z.s * v.s) = (z.s * z.s) * (u.s * v.s) := by
      rw [mul_assoc, ← mul_assoc u.s z.s v.s, mul_comm u.s z.s, mul_assoc z.s u.s v.s, ← mul_assoc]
    rw [e1, e2, e3, e4]
    let A := (z.c * z.c) * (u.c * v.c)
    let B := (z.s * z.s) * (u.s * v.s)
    let C := (z.c * z.s) * (u.c * v.s)
    let D := (z.c * z.s) * (u.s * v.c)
    change (A + -C) + (-D + B) = (A + B) + (-C + -D)
    calc
      (A + -C) + (-D + B) = A + (-C + (-D + B)) := add_assoc A (-C) (-D + B)
      _ = A + ((-C + -D) + B) := by rw [add_assoc (-C) (-D) B]
      _ = A + (B + (-C + -D)) := by rw [add_comm (-C + -D) B]
      _ = (A + B) + (-C + -D) := (add_assoc A B (-C + -D)).symm
  have h2 : (z.c * u.s + z.s * u.c) * (z.c * v.s + z.s * v.c) =
      (z.c * z.c) * (u.s * v.s) + (z.s * z.s) * (u.c * v.c) +
      ((z.c * z.s) * (u.c * v.s) + (z.c * z.s) * (u.s * v.c)) := by
    rw [right_distrib, left_distrib, left_distrib]
    have e1 : (z.c * u.s) * (z.c * v.s) = (z.c * z.c) * (u.s * v.s) := by
      rw [mul_assoc, ← mul_assoc u.s z.c v.s, mul_comm u.s z.c, mul_assoc z.c u.s v.s, ← mul_assoc]
    have e2 : (z.c * u.s) * (z.s * v.c) = (z.c * z.s) * (u.s * v.c) := by
      rw [mul_assoc, ← mul_assoc u.s z.s v.c, mul_comm u.s z.s, mul_assoc z.s u.s v.c, ← mul_assoc]
    have e3 : (z.s * u.c) * (z.c * v.s) = (z.c * z.s) * (u.c * v.s) := by
      rw [mul_assoc, ← mul_assoc u.c z.c v.s, mul_comm u.c z.c, mul_assoc z.c u.c v.s, ← mul_assoc,
          mul_comm z.s z.c]
    have e4 : (z.s * u.c) * (z.s * v.c) = (z.s * z.s) * (u.c * v.c) := by
      rw [mul_assoc, ← mul_assoc u.c z.s v.c, mul_comm u.c z.s, mul_assoc z.s u.c v.c, ← mul_assoc]
    rw [e1, e2, e3, e4]
    let A := (z.c * z.c) * (u.s * v.s)
    let B := (z.s * z.s) * (u.c * v.c)
    let C := (z.c * z.s) * (u.c * v.s)
    let D := (z.c * z.s) * (u.s * v.c)
    change (A + D) + (C + B) = (A + B) + (C + D)
    calc
      (A + D) + (C + B) = A + (D + (C + B)) := add_assoc A D (C + B)
      _ = A + (D + (B + C)) := by rw [add_comm C B]
      _ = A + ((D + B) + C) := by rw [add_assoc D B C]
      _ = A + ((B + D) + C) := by rw [add_comm D B]
      _ = A + (B + (D + C)) := by rw [add_assoc B D C]
      _ = (A + B) + (C + D) := by rw [← add_assoc A B (D + C), add_comm D C]
  rw [h1, h2]
  let P1 := (z.c * z.c) * (u.c * v.c)
  let P2 := (z.s * z.s) * (u.s * v.s)
  let P3 := (z.c * z.c) * (u.s * v.s)
  let P4 := (z.s * z.s) * (u.c * v.c)
  let C := (z.c * z.s) * (u.c * v.s)
  let D := (z.c * z.s) * (u.s * v.c)
  have hcancel : (-C + -D) + (C + D) = 0 := by
    calc
      (-C + -D) + (C + D) = (-C + C) + (-D + D) := by
        rw [add_assoc (-C) (-D) (C + D), ← add_assoc (-D) C D, add_comm (-D) C,
            add_assoc C (-D) D, ← add_assoc (-C) C (-D + D)]
      _ = 0 + 0 := by rw [add_left_neg, add_left_neg]
      _ = 0 := add_zero 0
  have hcomb : ((P1 + P2) + (-C + -D)) + ((P3 + P4) + (C + D)) = (P1 + P3) + (P4 + P2) := by
    calc
      ((P1 + P2) + (-C + -D)) + ((P3 + P4) + (C + D))
          = ((P1 + P2) + (P3 + P4)) + ((-C + -D) + (C + D)) := by
            rw [add_assoc (P1 + P2), ← add_assoc (-C + -D) (P3 + P4),
                add_comm (-C + -D) (P3 + P4), add_assoc (P3 + P4), ← add_assoc (P1 + P2)]
      _ = (P1 + P2) + (P3 + P4) := by rw [hcancel, add_zero]
      _ = (P1 + P3) + (P4 + P2) := by
            rw [add_assoc P1 P2 (P3 + P4), ← add_assoc P2 P3 P4, add_comm P2 P3,
                add_assoc P3 P2 P4, add_comm P2 P4, ← add_assoc P1 P3 (P4 + P2)]
  change ((P1 + P2) + (-C + -D)) + ((P3 + P4) + (C + D)) = _
  rw [hcomb]
  have hrhs : (z.c * z.c + z.s * z.s) * (u.c * v.c + u.s * v.s) = (P1 + P3) + (P4 + P2) := by
    rw [right_distrib, left_distrib, left_distrib]
  rw [hrhs]

/-- Brahmagupta–Fibonacci multiplicativity: `normSq (u ⊗ v) = normSq u · normSq v`. -/
theorem normSq_phaseMul (u v : PhaseVec R) :
    normSq (phaseMul u v) = normSq u * normSq v := by
  exact phaseInner_phaseMul_left u v v

/-- Theorem P5-1 (Phase-CP Unit-Norm Closure & Common-Byte Phase Cancellation):
    (a) Any product or arbitrary-length fold of unit-norm phasors stays strictly unit-norm
        (`normSq = 1`), preventing kurtosis explosion for any n-gram length `K`.
    (b) Left-multiplying two phasors by a common unit-norm byte phasor `z` preserves their
        inner product identically: `phaseInner (z ⊗ u) (z ⊗ v) = phaseInner u v`. -/
theorem phase_cp_unit_norm_and_common_byte_cancel
    (xs : List (PhaseVec R)) (z u v : PhaseVec R)
    (hxs : ∀ x : PhaseVec R, x ∈ xs → normSq x = 1)
    (hz : normSq z = 1) :
    normSq (foldPhase xs) = 1 ∧
    phaseInner (phaseMul z u) (phaseMul z v) = phaseInner u v := by
  constructor
  · induction xs with
    | nil => exact normSq_phaseOne
    | cons x rest ih =>
      simp only [foldPhase]
      rw [normSq_phaseMul, hxs x (List.Mem.head rest),
          ih (fun y hy => hxs y (List.Mem.tail x hy)), mul_one]
  · rw [phaseInner_phaseMul_left, hz, one_mul]

end TheoremP5_1

/-! ============================================================================
    THEOREM P5-2: UTF-8 Continuation Guard Preserves Character Boundaries
    ============================================================================ -/

section TheoremP5_2

/-- UTF-8 continuation byte predicate (`0x80..0xBF`, top two bits `10`). -/
def isContinuation (b : UInt8) : Bool :=
  (b &&& 0xC0) == 0x80

/-- A patch is valid iff it is non-empty and starts with a non-continuation leading byte. -/
def StartsWithLeadingByte : List UInt8 → Prop
  | []     => False
  | b :: _ => isContinuation b = false

/-- E-CPBC patcher loop: never emits a patch boundary immediately before a continuation byte. -/
def patchLoop (wantFlush : List UInt8 → UInt8 → Bool)
    (acc : List UInt8) : List UInt8 → List (List UInt8)
  | [] => if acc.isEmpty then [] else [acc.reverse]
  | b :: bs =>
    if !acc.isEmpty && !isContinuation b && wantFlush acc b then
      acc.reverse :: patchLoop wantFlush [b] bs
    else
      patchLoop wantFlush (b :: acc) bs

/-- Top-level E-CPBC byte-stream patcher. -/
def ecpbcPatch (wantFlush : List UInt8 → UInt8 → Bool) (bs : List UInt8) : List (List UInt8) :=
  patchLoop wantFlush [] bs

theorem startsWithLeadingByte_append {p q : List UInt8} (hp : StartsWithLeadingByte p) :
    StartsWithLeadingByte (p ++ q) := by
  cases p with
  | nil => exact False.elim hp
  | cons b rest => exact hp

theorem patchLoop_preserves_char_boundaries
    (wantFlush : List UInt8 → UInt8 → Bool)
    (bs acc : List UInt8)
    (h_acc : acc = [] ∨ StartsWithLeadingByte acc.reverse)
    (h_start : acc = [] → match bs with | [] => True | b :: _ => isContinuation b = false) :
    ∀ p : List UInt8, p ∈ patchLoop wantFlush acc bs → StartsWithLeadingByte p := by
  induction bs generalizing acc with
  | nil =>
    intro p hp
    unfold patchLoop at hp
    cases acc with
    | nil => simp at hp
    | cons a as =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.mem_singleton] at hp
      subst hp
      rcases h_acc with h_nil | h_ok
      · cases h_nil
      · exact h_ok
  | cons b rest ih =>
    intro p hp
    unfold patchLoop at hp
    cases hcut : (!acc.isEmpty && !isContinuation b && wantFlush acc b)
    · simp only [hcut, Bool.false_eq_true, ↓reduceIte] at hp
      have h_acc' : (b :: acc) = [] ∨ StartsWithLeadingByte (b :: acc).reverse := by
        right
        cases acc with
        | nil =>
          have hb : isContinuation b = false := h_start rfl
          exact hb
        | cons a as =>
          rcases h_acc with h_nil | h_ok
          · cases h_nil
          · rw [List.reverse_cons]
            exact startsWithLeadingByte_append h_ok
      exact ih (b :: acc) h_acc' (fun h => by cases h) p hp
    · simp only [hcut, ↓reduceIte, List.mem_cons] at hp
      have h_ne : acc ≠ [] := by
        intro hnil
        rw [hnil] at hcut
        simp at hcut
      have h_lead : isContinuation b = false := by
        cases hcb : isContinuation b
        · rfl
        · rw [hcb] at hcut
          simp at hcut
      rcases hp with rfl | hp_rest
      · rcases h_acc with h_nil | h_ok
        · exact absurd h_nil h_ne
        · exact h_ok
      · refine ih [b] (Or.inr h_lead) (fun h => by cases h) p hp_rest

/-- Theorem P5-2 (UTF-8 Continuation Guard Preserves Character Boundaries):
    For any input byte stream starting at a valid UTF-8 leading byte (and any boundary
    trigger oracle `wantFlush`), every emitted patch is non-empty and begins with a
    non-continuation leading byte (zero mid-character UTF-8 splits). -/
theorem utf8_continuation_guard_preserves_char_boundaries
    (wantFlush : List UInt8 → UInt8 → Bool) (bs : List UInt8)
    (h_valid_start : match bs with | [] => True | b :: _ => isContinuation b = false) :
    ∀ p : List UInt8, p ∈ ecpbcPatch wantFlush bs → StartsWithLeadingByte p :=
  patchLoop_preserves_char_boundaries wantFlush bs [] (Or.inl rfl) (fun _ => h_valid_start)

end TheoremP5_2

/-! ============================================================================
    THEOREM P5-3: Hard-Flush Lossless Bijection & Revocation Isolation
    ============================================================================ -/

section TheoremP5_3

theorem patchLoop_flatten (wantFlush : List UInt8 → UInt8 → Bool) (bs acc : List UInt8) :
    (patchLoop wantFlush acc bs).flatten = acc.reverse ++ bs := by
  induction bs generalizing acc with
  | nil =>
    unfold patchLoop
    cases acc with
    | nil => simp
    | cons a as => simp
  | cons b rest ih =>
    unfold patchLoop
    cases hcut : (!acc.isEmpty && !isContinuation b && wantFlush acc b)
    · simp only [Bool.false_eq_true, ↓reduceIte, ih (b :: acc), List.reverse_cons,
                 List.append_assoc, List.singleton_append]
    · simp only [↓reduceIte, List.flatten_cons, ih [b], List.reverse_singleton,
                 List.singleton_append]

/-- Exact lossless byte reconstruction: `List.flatten (ecpbcPatch wantFlush bs) = bs`. -/
theorem ecpbcPatch_flatten (wantFlush : List UInt8 → UInt8 → Bool) (bs : List UInt8) :
    (ecpbcPatch wantFlush bs).flatten = bs := by
  unfold ecpbcPatch
  rw [patchLoop_flatten, List.reverse_nil, List.nil_append]

/-- Session-boundary hard-flush patcher: each session `(sid, bs)` is flushed independently
    and tagged with its provenance session ID `sid`. -/
def packSessions {Sid : Type u} (wantFlush : List UInt8 → UInt8 → Bool)
    (sessions : List (Sid × List UInt8)) : List (Sid × List UInt8) :=
  sessions.flatMap (fun sb => (ecpbcPatch wantFlush sb.2).map (fun p => (sb.1, p)))

/-- Theorem P5-3 (Hard-Flush Lossless Bijection & Revocation Isolation):
    (a) `ecpbcPatch` is a lossless byte bijection (`flatten (ecpbcPatch bs) = bs`, hence injective).
    (b) Session-boundary hard-flush is strictly compositional across sessions:
          `packSessions (s1 ++ s2) = packSessions s1 ++ packSessions s2`.
    (c) Revoking session `s_rev` removes every patch tagged `s_rev` with zero cross-session
        byte contamination, and flattening the surviving patches reproduces the exact
        byte concatenation of all non-revoked sessions. -/
theorem hard_flush_lossless_bijection_and_revocation_isolation
    {Sid : Type u} [DecidableEq Sid]
    (wantFlush : List UInt8 → UInt8 → Bool)
    (bs₁ bs₂ : List UInt8)
    (s₁ s₂ : List (Sid × List UInt8))
    (s_rev : Sid) :
    ((ecpbcPatch wantFlush bs₁).flatten = bs₁) ∧
    (ecpbcPatch wantFlush bs₁ = ecpbcPatch wantFlush bs₂ → bs₁ = bs₂) ∧
    (packSessions wantFlush (s₁ ++ s₂) =
      packSessions wantFlush s₁ ++ packSessions wantFlush s₂) ∧
    (∀ entry : Sid × List UInt8,
      entry ∈ (packSessions wantFlush s₁).filter (fun e => decide (e.1 ≠ s_rev)) →
      entry.1 ≠ s_rev) ∧
    (((packSessions wantFlush s₁).filter (fun e => decide (e.1 ≠ s_rev))).map Prod.snd).flatten =
      ((s₁.filter (fun e => decide (e.1 ≠ s_rev))).map Prod.snd).flatten := by
  refine ⟨ecpbcPatch_flatten wantFlush bs₁, ?_, ?_, ?_, ?_⟩
  · intro heq
    have h1 := ecpbcPatch_flatten wantFlush bs₁
    have h2 := ecpbcPatch_flatten wantFlush bs₂
    rw [heq] at h1
    exact h1.symm.trans h2
  · unfold packSessions
    exact List.flatMap_append
  · intro entry hmem
    have hf := List.mem_filter.mp hmem
    exact of_decide_eq_true hf.2
  · induction s₁ with
    | nil => rfl
    | cons sb rest ih =>
      unfold packSessions at ih ⊢
      simp only [List.flatMap_cons, List.filter_append, List.map_append, List.flatten_append]
      rw [ih]
      by_cases hneq : sb.1 ≠ s_rev
      · have hfilt :
            ((ecpbcPatch wantFlush sb.2).map (fun p => (sb.1, p))).filter
              (fun e => decide (e.1 ≠ s_rev)) =
            (ecpbcPatch wantFlush sb.2).map (fun p => (sb.1, p)) := by
          rw [List.filter_eq_self]
          intro e he
          rw [List.mem_map] at he
          rcases he with ⟨p, _, rfl⟩
          simp [hneq]
        rw [hfilt, List.map_map]
        have hcomp : (Prod.snd ∘ fun p : List UInt8 => (sb.1, p)) = id := rfl
        rw [hcomp, List.map_id, ecpbcPatch_flatten]
        simp [hneq]
      · have hfilt :
            ((ecpbcPatch wantFlush sb.2).map (fun p => (sb.1, p))).filter
              (fun e => decide (e.1 ≠ s_rev)) = [] := by
          rw [List.filter_eq_nil_iff]
          intro e he
          rw [List.mem_map] at he
          rcases he with ⟨p, _, rfl⟩
          simp [hneq]
        rw [hfilt]
        simp [hneq]

end TheoremP5_3

/-! ============================================================================
    THEOREM P5-4: Iso-Information Patch Count Upper Bound (Division-Free)
    ============================================================================ -/

section TheoremP5_4

/-- Sum of discrete information units (e.g., quantized bits/nats) in a sequence. -/
def sumInfo : List Nat → Nat
  | []      => 0
  | x :: xs => x + sumInfo xs

theorem sumInfo_append (xs ys : List Nat) :
    sumInfo (xs ++ ys) = sumInfo xs + sumInfo ys := by
  induction xs with
  | nil => simp [sumInfo]
  | cons x rest ih =>
    simp only [List.cons_append, sumInfo, ih]
    omega

/-- Number of entropy-triggered patches whose accumulated information meets or exceeds `B`. -/
def entropyPatchCount (B : Nat) (patches : List (List Nat)) : Nat :=
  (patches.filter (fun p => decide (B ≤ sumInfo p))).length

/-- Theorem P5-4 (Iso-Information Patch Count Upper Bound, Division-Free):
    For any information threshold `B : Nat` and any patch partition `patches` of an
    information stream `xs = List.flatten patches`, the count `M_ent` of entropy-triggered
    patches (each consuming at least `B` units of information) satisfies:
      `M_ent * B ≤ sumInfo (List.flatten patches)`.
    Consequently, lower total stream entropy directly tightens the patch count upper bound. -/
theorem iso_info_patch_count_upper_bound (B : Nat) (patches : List (List Nat)) :
    entropyPatchCount B patches * B ≤ sumInfo patches.flatten := by
  induction patches with
  | nil => simp [entropyPatchCount, sumInfo]
  | cons p ps ih =>
    unfold entropyPatchCount at ih ⊢
    simp only [List.filter_cons, List.flatten_cons, sumInfo_append]
    by_cases hB : B ≤ sumInfo p
    · simp only [hB, decide_true, ↓reduceIte, List.length_cons, Nat.succ_mul]
      omega
    · simp only [hB, decide_false, Bool.false_eq_true, ↓reduceIte]
      omega

end TheoremP5_4


/-! ============================================================================
    THEOREM P5-5: Unit-Quaternion Isometry, Substitution/Swap Identities &
                  Pure-Imaginary AABB = BBAA Counterexample (v0.4)
    ============================================================================ -/

section TheoremP5_5

/-- Quaternion over exact integers `(w, x, y, z)`. -/
structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
deriving DecidableEq

def Quat.one : Quat := ⟨1, 0, 0, 0⟩
def Quat.negOne : Quat := ⟨-1, 0, 0, 0⟩

def Quat.mul (a b : Quat) : Quat :=
  ⟨ a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w ⟩

def Quat.sub (a b : Quat) : Quat :=
  ⟨a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z⟩

def Quat.normSq (q : Quat) : Int :=
  q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z

def Quat.dot (a b : Quat) : Int :=
  a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z

/-- Euler's four-square identity: `|a * b|^2 = |a|^2 * |b|^2`. -/
theorem quat_mul_normSq (a b : Quat) :
    (Quat.mul a b).normSq = a.normSq * b.normSq := by
  unfold Quat.mul Quat.normSq
  simp only
  grind

/-- Left/right distributivity of quaternion product over subtraction. -/
theorem quat_mul_sub_left (p x y : Quat) :
    Quat.sub (Quat.mul p x) (Quat.mul p y) = Quat.mul p (Quat.sub x y) := by
  cases p; cases x; cases y
  unfold Quat.mul Quat.sub
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

theorem quat_mul_sub_right (x y r : Quat) :
    Quat.sub (Quat.mul x r) (Quat.mul y r) = Quat.mul (Quat.sub x y) r := by
  cases x; cases y; cases r
  unfold Quat.mul Quat.sub
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Theorem P5-5a (Left/Right Common-Context Isometry):
    For unit-norm context quaternions `|p|^2 = 1` and `|r|^2 = 1`,
    `|p * x * r - p * y * r|^2 = |x - y|^2` identically. -/
theorem quat_left_right_isometry (p x y r : Quat)
    (hp : p.normSq = 1) (hr : r.normSq = 1) :
    (Quat.sub (Quat.mul (Quat.mul p x) r) (Quat.mul (Quat.mul p y) r)).normSq =
      (Quat.sub x y).normSq := by
  rw [quat_mul_sub_right, quat_mul_sub_left, quat_mul_normSq, quat_mul_normSq, hp, hr]
  grind

/-- Scaled small-angle quaternion `q(c, s, u) = (c, s*ux, s*uy, s*uz)`. -/
def smallAngleQuat (c s ux uy uz : Int) : Quat :=
  ⟨c, s * ux, s * uy, s * uz⟩

/-- Theorem P5-5b (1-Byte Substitution Inner-Product Identity):
    `⟨q(c, s, u), q(c, s, v)⟩ = c^2 + s^2 * (u · v)`. -/
theorem quat_sub_inner_formula (c s ux uy uz vx vy vz : Int) :
    Quat.dot (smallAngleQuat c s ux uy uz) (smallAngleQuat c s vx vy vz) =
      c * c + s * s * (ux * vx + uy * vy + uz * vz) := by
  unfold Quat.dot smallAngleQuat
  simp only
  grind

/-- Theorem P5-5c (Adjacent Transposition Commutator Identity):
    `q_u * q_v - q_v * q_u = (0, 2*s^2*(u × v))` identically. -/
theorem quat_swap_commutator_formula (c s ux uy uz vx vy vz : Int) :
    Quat.sub
      (Quat.mul (smallAngleQuat c s ux uy uz) (smallAngleQuat c s vx vy vz))
      (Quat.mul (smallAngleQuat c s vx vy vz) (smallAngleQuat c s ux uy uz)) =
    ⟨ 0,
      2 * s * s * (uy * vz - uz * vy),
      2 * s * s * (uz * vx - ux * vz),
      2 * s * s * (ux * vy - uy * vx) ⟩ := by
  unfold Quat.sub Quat.mul smallAngleQuat
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Theorem P5-5d (Pure-Imaginary Quaternion `AABB = BBAA` Counterexample):
    For any two unit pure-imaginary quaternions `qA = (0, ax, ay, az)` and `qB = (0, bx, by, bz)`
    with `normSq = 1`, `qA^2 = -1`, `qB^2 = -1`, and `qA*qA*qB*qB = qB*qB*qA*qA = 1`. -/
theorem pure_imag_quat_aabb_eq_bbaa (ax ay az bx by_ bz : Int)
    (hA : ax * ax + ay * ay + az * az = 1)
    (hB : bx * bx + by_ * by_ + bz * bz = 1) :
    let qA : Quat := ⟨0, ax, ay, az⟩
    let qB : Quat := ⟨0, bx, by_, bz⟩
    Quat.mul (Quat.mul qA qA) (Quat.mul qB qB) = Quat.one ∧
    Quat.mul (Quat.mul qB qB) (Quat.mul qA qA) = Quat.one := by
  intro qA qB
  have hAA : Quat.mul qA qA = Quat.negOne := by
    unfold Quat.mul Quat.negOne
    dsimp only [qA]
    simp only [Quat.mk.injEq]
    refine ⟨by omega, by grind, by grind, by grind⟩
  have hBB : Quat.mul qB qB = Quat.negOne := by
    unfold Quat.mul Quat.negOne
    dsimp only [qB]
    simp only [Quat.mk.injEq]
    refine ⟨by omega, by grind, by grind, by grind⟩
  rw [hAA, hBB]
  exact ⟨rfl, rfl⟩

end TheoremP5_5


/-! ============================================================================
    THEOREM P5-6: Integer Affine Fingerprint Associativity, Identity &
                  Odd-Coefficient Invertibility (v0.4)
    ============================================================================ -/

section TheoremP5_6

/-- Integer affine map `f(h) = a * h + c` over `UInt32` (exact arithmetic mod `2^32`). -/
structure Affine32 where
  a : UInt32
  c : UInt32
deriving DecidableEq

def Affine32.id : Affine32 := ⟨1, 0⟩

/-- Function composition `F_Y ∘ F_X`: `(A_Y * A_X, A_Y * C_X + C_Y) (mod 2^32)`. -/
def Affine32.comp (fY fX : Affine32) : Affine32 :=
  ⟨fY.a * fX.a, fY.a * fX.c + fY.c⟩

def Affine32.apply (f : Affine32) (h : UInt32) : UInt32 :=
  f.a * h + f.c

/-- Theorem P5-6a (Associativity of Affine Fingerprint Composition):
    `(fZ ∘ fY) ∘ fX = fZ ∘ (fY ∘ fX)` identically in `UInt32`, enabling parallel tree reduction. -/
theorem affine32_comp_assoc (fZ fY fX : Affine32) :
    Affine32.comp (Affine32.comp fZ fY) fX = Affine32.comp fZ (Affine32.comp fY fX) := by
  cases fZ; cases fY; cases fX
  unfold Affine32.comp
  simp only [Affine32.mk.injEq]
  constructor
  · exact UInt32.mul_assoc _ _ _
  · rw [UInt32.mul_add, UInt32.mul_assoc, UInt32.add_assoc]

/-- Theorem P5-6b (Empty-Sequence Identity Laws): -/
theorem affine32_comp_id (f : Affine32) :
    Affine32.comp Affine32.id f = f ∧ Affine32.comp f Affine32.id = f := by
  cases f
  unfold Affine32.comp Affine32.id
  simp only [Affine32.mk.injEq]
  constructor
  · exact ⟨UInt32.one_mul _, by rw [UInt32.one_mul, UInt32.add_zero]⟩
  · exact ⟨UInt32.mul_one _, by rw [UInt32.mul_zero, UInt32.zero_add]⟩

/-- Theorem P5-6c (Exact Composition Semantics): `(fY ∘ fX)(h) = fY(fX(h))`. -/
theorem affine32_comp_apply (fY fX : Affine32) (h : UInt32) :
    (Affine32.comp fY fX).apply h = fY.apply (fX.apply h) := by
  unfold Affine32.comp Affine32.apply
  simp only
  rw [UInt32.mul_add, UInt32.mul_assoc, UInt32.add_assoc]

/-- Theorem P5-6d (Exact Invertibility Given Modular Inverse `aInv * a = 1`):
    Any affine map whose multiplier has a modular inverse `aInv` (guaranteed for every odd `a`
    in `Z / 2^32 Z`) is bijectively inverted by `fInv = (aInv, -(aInv * c))`. -/
theorem affine32_invertible_of_mul_inv (f : Affine32) (aInv : UInt32)
    (hinv : aInv * f.a = 1) (h : UInt32) :
    let fInv : Affine32 := ⟨aInv, 0 - aInv * f.c⟩
    fInv.apply (f.apply h) = h := by
  intro fInv
  rw [← affine32_comp_apply]
  unfold Affine32.comp Affine32.apply
  dsimp only [fInv]
  rw [hinv, UInt32.one_mul, UInt32.add_comm (aInv * f.c) (0 - aInv * f.c),
      UInt32.sub_add_cancel, UInt32.add_zero]

end TheoremP5_6

/-! ============================================================================
    THEOREM P5-7: Quaternion Associativity, Parallel Binary-Tree Reduction
                  Equivalence & Power Norm Multiplicativity (v0.6)
    ============================================================================ -/

section TheoremP5_7

/-- Left identity: `1 * q = q`. -/
theorem quat_one_mul (q : Quat) : Quat.mul Quat.one q = q := by
  cases q
  unfold Quat.mul Quat.one
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Right identity: `q * 1 = q`. -/
theorem quat_mul_one (q : Quat) : Quat.mul q Quat.one = q := by
  cases q
  unfold Quat.mul Quat.one
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Theorem P5-7a (Quaternion Associativity): `(a * b) * c = a * (b * c)`. -/
theorem quat_mul_assoc (a b c : Quat) :
    Quat.mul (Quat.mul a b) c = Quat.mul a (Quat.mul b c) := by
  cases a; cases b; cases c
  unfold Quat.mul
  simp only [Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Ordered quaternion product of a byte-patch list. -/
def quatProd : List Quat → Quat
  | [] => Quat.one
  | x :: xs => Quat.mul x (quatProd xs)

/-- Theorem P5-7b (Parallel Binary-Tree Reduction Equivalence):
    Any associative binary-tree split `xs ++ ys` evaluates to the exact same
    quaternion product as sequential composition. -/
theorem quat_prod_append (xs ys : List Quat) :
    quatProd (xs ++ ys) = Quat.mul (quatProd xs) (quatProd ys) := by
  induction xs with
  | nil =>
    simp [quatProd, quat_one_mul]
  | cons x rest ih =>
    simp only [List.cons_append, quatProd, ih, quat_mul_assoc]

/-- Exact integer-exponent quaternion power `q^n`. -/
def quatPow (q : Quat) : Nat → Quat
  | 0 => Quat.one
  | n + 1 => Quat.mul q (quatPow q n)

/-- Theorem P5-7c (Power Norm Multiplicativity):
    `|q^n|^2 = (|q|^2)^n`, the exact ring-level backbone of the fixed-table
    mean-axis expectation `‖q̄^L‖² = (cos²θ + sin²θ ‖ū‖²)^L`. -/
theorem quat_pow_normSq (q : Quat) (n : Nat) :
    (quatPow q n).normSq = q.normSq ^ n := by
  induction n with
  | zero =>
    unfold quatPow Quat.one Quat.normSq
    simp [Int.pow_zero]
  | succ k ih =>
    simp only [quatPow, quat_mul_normSq, ih, Int.pow_succ, Int.mul_comm]

end TheoremP5_7

/-!
## Theorem P5-8: S³ 3-Component Sign-Bit Recovery & BCH-2 Non-Commutative Monoid Law

Mechanizes two algebraic foundations introduced in v0.7:
1. `s3_normSq_recovery`: From `q.normSq = R`, the scalar component satisfies
   `q.w^2 = R - (q.x^2 + q.y^2 + q.z^2)`, justifying lossless 3-component + 1-bit sign
   compression of unit quaternions on S³ (16 B → 13 B INT4 / 10 B INT3).
2. `bch2_cross_antisymm` & `bch2_swap_flips_omega2` & `bch2_omega2_append`:
   The 2nd-order BCH feature `(Ω₁, Ω₂)` with `Ω₁ = ∑ u_i`, `Ω₂ = ∑_{i<j} (u_i × u_j)`
   is order-sensitive (`Ω₂(v, u) = -Ω₂(u, v)` while `Ω₁(v, u) = Ω₁(u, v)`) and obeys
   the exact associative monoid composition `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)`.
-/
section TheoremP5_8

/-- Theorem P5-8a (S³ Scalar-Square Recovery): `q.w^2` is uniquely determined by
    the norm squared `R` and the three imaginary coordinates `(q.x, q.y, q.z)`. -/
theorem s3_normSq_recovery (q : Quat) (R : Int) (h : q.normSq = R) :
    q.w * q.w = R - (q.x * q.x + q.y * q.y + q.z * q.z) := by
  cases q
  unfold Quat.normSq at h
  grind

/-- 3D integer vector for ring-level BCH-2 cross-product identities. -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

def Vec3.zero : Vec3 := ⟨0, 0, 0⟩

def Vec3.add (a b : Vec3) : Vec3 := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩

def Vec3.neg (a : Vec3) : Vec3 := ⟨-a.x, -a.y, -a.z⟩

def Vec3.cross (a b : Vec3) : Vec3 :=
  ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x⟩

/-- Theorem P5-8b (Cross-Product Antisymmetry): `u × v = -(v × u)`. -/
theorem bch2_cross_antisymm (u v : Vec3) :
    Vec3.cross u v = Vec3.neg (Vec3.cross v u) := by
  cases u; cases v
  unfold Vec3.cross Vec3.neg
  simp only [Vec3.mk.injEq]
  refine ⟨by grind, by grind, by grind⟩

/-- First-order sum `Ω₁(xs) = ∑ u_i`. -/
def bchOmega1 : List Vec3 → Vec3
  | [] => Vec3.zero
  | u :: rest => Vec3.add u (bchOmega1 rest)

/-- Second-order antisymmetric area `Ω₂(xs) = ∑_{i<j} (u_i × u_j)`. -/
def bchOmega2 : List Vec3 → Vec3
  | [] => Vec3.zero
  | u :: rest => Vec3.add (Vec3.cross u (bchOmega1 rest)) (bchOmega2 rest)

theorem vec3_add_zero (a : Vec3) : Vec3.add a Vec3.zero = a := by
  cases a; unfold Vec3.add Vec3.zero; simp

theorem vec3_zero_add (a : Vec3) : Vec3.add Vec3.zero a = a := by
  cases a; unfold Vec3.add Vec3.zero; simp

theorem vec3_add_assoc (a b c : Vec3) :
    Vec3.add (Vec3.add a b) c = Vec3.add a (Vec3.add b c) := by
  cases a; cases b; cases c; unfold Vec3.add; simp only [Vec3.mk.injEq]; refine ⟨by grind, by grind, by grind⟩

theorem vec3_cross_zero_right (a : Vec3) : Vec3.cross a Vec3.zero = Vec3.zero := by
  cases a; unfold Vec3.cross Vec3.zero; simp

theorem vec3_cross_zero_left (a : Vec3) : Vec3.cross Vec3.zero a = Vec3.zero := by
  cases a; unfold Vec3.cross Vec3.zero; simp

theorem vec3_cross_add_right (a b c : Vec3) :
    Vec3.cross a (Vec3.add b c) = Vec3.add (Vec3.cross a b) (Vec3.cross a c) := by
  cases a; cases b; cases c; unfold Vec3.cross Vec3.add; simp only [Vec3.mk.injEq]; refine ⟨by grind, by grind, by grind⟩

theorem vec3_cross_add_left (a b c : Vec3) :
    Vec3.cross (Vec3.add a b) c = Vec3.add (Vec3.cross a c) (Vec3.cross b c) := by
  cases a; cases b; cases c; unfold Vec3.cross Vec3.add; simp only [Vec3.mk.injEq]; refine ⟨by grind, by grind, by grind⟩

theorem bchOmega1_append (xs ys : List Vec3) :
    bchOmega1 (xs ++ ys) = Vec3.add (bchOmega1 xs) (bchOmega1 ys) := by
  induction xs with
  | nil => simp [bchOmega1, vec3_zero_add]
  | cons u rest ih => simp only [List.cons_append, bchOmega1, ih, vec3_add_assoc]

/-- Theorem P5-8c (BCH-2 Swap Order Sensitivity):
    Swapping a two-byte span `[u, v]` to `[v, u]` leaves `Ω₁` invariant while strictly
    negating `Ω₂`, breaking bag-of-bytes commutativity. -/
theorem bch2_swap_flips_omega2 (u v : Vec3) :
    bchOmega1 [u, v] = bchOmega1 [v, u] ∧
    bchOmega2 [v, u] = Vec3.neg (bchOmega2 [u, v]) := by
  cases u; cases v
  simp only [bchOmega1, bchOmega2, Vec3.add, Vec3.cross, Vec3.neg, Vec3.zero, Vec3.mk.injEq]
  refine ⟨⟨by grind, by grind, by grind⟩, ⟨by grind, by grind, by grind⟩⟩

/-- Theorem P5-8d (BCH-2 Associative Monoid Composition):
    `Ω₂(xs ++ ys) = Ω₂(xs) + Ω₂(ys) + Ω₁(xs) × Ω₁(ys)`, enabling O(1)-depth parallel
    reduction and exact O(1)-per-byte online streaming updates. -/
theorem bch2_omega2_append (xs ys : List Vec3) :
    bchOmega2 (xs ++ ys) =
      Vec3.add (Vec3.add (bchOmega2 xs) (bchOmega2 ys))
               (Vec3.cross (bchOmega1 xs) (bchOmega1 ys)) := by
  induction xs with
  | nil =>
    simp [bchOmega1, bchOmega2, vec3_zero_add, vec3_add_zero, vec3_cross_zero_left]
  | cons u rest ih =>
    simp only [List.cons_append, bchOmega2, bchOmega1, bchOmega1_append, ih,
      vec3_cross_add_right, vec3_cross_add_left]
    -- Rearrange Vec3 additions componentwise
    generalize Vec3.cross u (bchOmega1 rest) = a
    generalize Vec3.cross u (bchOmega1 ys) = b
    generalize bchOmega2 rest = c
    generalize bchOmega2 ys = d
    generalize Vec3.cross (bchOmega1 rest) (bchOmega1 ys) = e
    cases a; cases b; cases c; cases d; cases e
    unfold Vec3.add
    simp only [Vec3.mk.injEq]
    refine ⟨by grind, by grind, by grind⟩

end TheoremP5_8

end Paper5PhaseCP
