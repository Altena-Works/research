/-
  Paper 3: Hierarchical Two-Stage Paged-Exact Residual Architecture — Formal Verification
  =======================================================================================
  Standalone Lean 4.36.0 formalization (zero Mathlib, 0 gaps, 0 custom axioms).
  Machine-checks the 4 core structural theorems:

    Theorem P3-1 : Union Dual-Path Soundness, Deduplication & Shared 1-Bit Revocation
    Theorem P3-2 : Virtual Causal Offset Strict Causality & Intra-Block Relative Offset
    Theorem P3-3 : Session Causal-Cone Isolation & Exact Sleep-Replay Purification
    Theorem P3-4 : Simplex-Constrained Personality Uniform Bound & Provenance Revocation
-/

universe u v w

namespace Paper3RPER

/-! ============================================================================
    Prelude: Minimal Self-Contained Ordered Ring, Module & Seminorm Foundation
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

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem right_distrib_sub (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, sub_eq_add_neg]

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

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right hab c) (add_le_add_left hcd b)

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := add_le_add_right h (-a)
  rw [add_right_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right h a
  rw [zero_add, sub_eq_add_neg, add_assoc, add_left_neg, add_zero] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := sub_nonneg_of_le h
  rw [sub_eq_add_neg, zero_add] at h1
  exact h1

theorem le_of_neg_le_neg {a b : R} (h : -b ≤ -a) : a ≤ b := by
  have h1 := add_le_add_right (add_le_add_left h b) a
  rw [add_right_neg, zero_add, add_assoc b (-a) a, add_left_neg, add_zero] at h1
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

theorem mul_le_mul_of_nonpos_left {a b c : R} (hab : a ≤ b) (hc : c ≤ 0) :
    c * b ≤ c * a := by
  apply le_of_neg_le_neg
  rw [← neg_mul, ← neg_mul]
  exact mul_le_mul_of_nonneg_left hab (neg_nonneg_of_nonpos hc)

def ringMax [DecidableRel (· ≤ · : R → R → Prop)] (a b : R) : R :=
  if a ≤ b then b else a

theorem le_ringMax_left [DecidableRel (· ≤ · : R → R → Prop)] (a b : R) :
    a ≤ ringMax a b := by
  unfold ringMax
  split
  · assumption
  · exact le_refl a

theorem le_ringMax_right [DecidableRel (· ≤ · : R → R → Prop)] (a b : R) :
    b ≤ ringMax a b := by
  unfold ringMax
  split
  · exact le_refl b
  · rename_i hnot
    rcases le_total a b with h | h
    · exact absurd h hnot
    · exact h

end LinearOrderedCommRing

class RModule (R : Type u) [CommRing R] (M : Type v) extends Add M, Zero M where
  smul      : R → M → M
  add_assoc : ∀ x y z : M, (x + y) + z = x + (y + z)
  add_comm  : ∀ x y : M, x + y = y + x
  zero_add  : ∀ x : M, 0 + x = x
  smul_add  : ∀ (a : R) (x y : M), smul a (x + y) = smul a x + smul a y
  add_smul  : ∀ (a b : R) (x : M), smul (a + b) x = smul a x + smul b x
  mul_smul  : ∀ (a b : R) (x : M), smul (a * b) x = smul a (smul b x)
  one_smul  : ∀ x : M, smul 1 x = x
  zero_smul : ∀ x : M, smul 0 x = 0

infixr:73 " • " => RModule.smul

/-- Consistency witness: `Int` as an `Int`-module. -/
instance : RModule Int Int where
  smul      := fun a x => a * x
  add_assoc := Int.add_assoc
  add_comm  := Int.add_comm
  zero_add  := Int.zero_add
  smul_add  := Int.mul_add
  add_smul  := Int.add_mul
  mul_smul  := Int.mul_assoc
  one_smul  := Int.one_mul
  zero_smul := Int.zero_mul

/-- Minimal 3-law abstract `Seminorm` over a linearly ordered commutative ring. -/
class Seminorm (R : outParam (Type u)) [LinearOrderedCommRing R] (V : Type v) [RModule R V] where
  norm             : V → R
  norm_nonneg      : ∀ x : V, 0 ≤ norm x
  norm_add_le      : ∀ x y : V, norm (x + y) ≤ norm x + norm y
  norm_smul_nonneg : ∀ (c : R) (x : V), 0 ≤ c → norm (c • x) = c * norm x

/-- Consistency witness: `Int` with `|x| = Int.natAbs x` satisfies `Seminorm`. -/
instance : Seminorm Int Int where
  norm := fun x => (Int.natAbs x : Int)
  norm_nonneg := fun x => Int.natCast_nonneg (Int.natAbs x)
  norm_add_le := fun x y => by
    have h := Int.natAbs_add_le x y
    omega
  norm_smul_nonneg := fun c x hc => by
    change (Int.natAbs (c * x) : Int) = c * (Int.natAbs x : Int)
    rw [Int.natAbs_mul, Int.natCast_mul]
    have hc_eq : (Int.natAbs c : Int) = c := Int.natAbs_of_nonneg hc
    rw [hc_eq]

/-! ============================================================================
    THEOREM P3-1: Union Dual-Path Soundness, Deduplication & 1-Bit Revocation
    ============================================================================ -/

section TheoremP3_1

open CommRing LinearOrderedCommRing

/-- Duplicate-free list predicate. -/
inductive NoDup {α : Type u} : List α → Prop where
  | nil  : NoDup []
  | cons {a : α} {l : List α} : a ∉ l → NoDup l → NoDup (a :: l)

/-- Deterministic deduplication preserving membership without double-counting. -/
def dedup {α : Type u} [DecidableEq α] : List α → List α
  | []      => []
  | a :: as =>
    let rest := dedup as
    if a ∈ rest then rest else a :: rest

theorem mem_dedup {α : Type u} [DecidableEq α] (l : List α) (x : α) :
    x ∈ dedup l ↔ x ∈ l := by
  induction l with
  | nil => simp [dedup]
  | cons a as ih =>
    simp only [dedup]
    by_cases ha : a ∈ dedup as
    · simp only [ha, ↓reduceIte, ih, List.mem_cons]
      constructor
      · intro hx; exact Or.inr hx
      · intro hx
        rcases hx with rfl | hx
        · exact ih.mp ha
        · exact hx
    · simp only [ha, ↓reduceIte, List.mem_cons, ih]

theorem dedup_nodup {α : Type u} [DecidableEq α] (l : List α) :
    NoDup (dedup l) := by
  induction l with
  | nil => exact NoDup.nil
  | cons a as ih =>
    simp only [dedup]
    by_cases ha : a ∈ dedup as
    · simp only [ha, ↓reduceIte]
      exact ih
    · simp only [ha, ↓reduceIte]
      exact NoDup.cons ha ih

/-- Shared 1-bit 2P-Set revocation state for hierarchical and global paths. -/
structure RevocationState (Id : Type u) where
  added   : List Id
  revoked : List Id

def isActive {Id : Type u} [DecidableEq Id] (st : RevocationState Id) (b : Id) : Bool :=
  decide (b ∈ st.added) && !decide (b ∈ st.revoked)

def gatedWeight {Id : Type u} [DecidableEq Id] {R : Type v} [Zero R]
    (st : RevocationState Id) (w : Id → R) (b : Id) : R :=
  if isActive st b then w b else 0

/-- Union dual-path block selection (`k1 ∪ k2`) with shared 1-bit revocation filter
    and deterministic deduplication before Joint Softmax normalization. -/
def unionDualPath {Id : Type u} [DecidableEq Id]
    (st : RevocationState Id) (k1 k2 : List Id) : List Id :=
  dedup (k1.filter (isActive st) ++ k2.filter (isActive st))

/-- Theorem P3-1(a) (Deduplication — No Joint Softmax Double-Counting):
    The union dual-path candidate list `k1 ∪ k2` contains no duplicate block IDs,
    so no block is ever double-counted in the Joint Softmax denominator. -/
theorem dedup_no_double_count {Id : Type u} [DecidableEq Id]
    (st : RevocationState Id) (k1 k2 : List Id) :
    NoDup (unionDualPath st k1 k2) :=
  dedup_nodup _

section EnvelopeHelpers

variable {R : Type u} [LinearOrderedCommRing R] [DecidableRel (· ≤ · : R → R → Prop)]

def sumFin : (d : Nat) → (Fin d → R) → R
  | 0, _     => 0
  | d + 1, f => sumFin d (fun i => f i.castSucc) + f (Fin.last d)

def dotVec {d : Nat} (q k : Fin d → R) : R :=
  sumFin d (fun i => q i * k i)

def envelopeScore {d : Nat} (q k_min k_max : Fin d → R) : R :=
  sumFin d (fun i => ringMax (q i * k_min i) (q i * k_max i))

theorem coord_envelope_le {q k k_min k_max : R}
    (h_lo : k_min ≤ k) (h_hi : k ≤ k_max) :
    q * k ≤ ringMax (q * k_min) (q * k_max) := by
  rcases le_total 0 q with hpos | hneg
  · exact le_trans (mul_le_mul_of_nonneg_left h_hi hpos) (le_ringMax_right _ _)
  · exact le_trans (mul_le_mul_of_nonpos_left h_lo hneg) (le_ringMax_left _ _)

theorem minmax_envelope_sound {d : Nat} (q k k_min k_max : Fin d → R)
    (h_bounds : ∀ i : Fin d, k_min i ≤ k i ∧ k i ≤ k_max i) :
    dotVec q k ≤ envelopeScore q k_min k_max := by
  induction d with
  | zero => exact le_refl 0
  | succ n ih =>
    unfold dotVec envelopeScore
    simp only [sumFin]
    have h_init := ih
      (fun i => q i.castSucc) (fun i => k i.castSucc)
      (fun i => k_min i.castSucc) (fun i => k_max i.castSucc)
      (fun i => h_bounds i.castSucc)
    have h_last := coord_envelope_le
      (q := q (Fin.last n))
      (h_bounds (Fin.last n)).1 (h_bounds (Fin.last n)).2
    exact add_le_add h_init h_last

/-- Theorem P3-1(b) (Union Dual-Path Soundness, Zero-Leakage & Flat Envelope Preservation):
    Under the deduplicated union budget `k1 ∪ k2` with shared 1-bit revocation bitmap:
      (1) No block is double-counted (`NoDup (unionDualPath st k1 k2)`).
      (2) Any revoked block `b ∈ st.revoked` is excluded from both `k1` and `k2`
          and contributes strictly `0` weight.
      (3) Every active block in the global `k2` path is retained in the union, and
          every key `k` in that block obeys the flat Min/Max Key Envelope upper bound. -/
theorem union_dual_path_soundness_and_revocation
    {Id : Type v} [DecidableEq Id] {d : Nat}
    (st : RevocationState Id) (k1 k2 : List Id)
    (w : Id → R)
    (q : Fin d → R)
    (blockKeys : Id → List (Fin d → R))
    (k_min k_max : Id → Fin d → R)
    (h_env : ∀ b : Id, ∀ k : Fin d → R, k ∈ blockKeys b →
      ∀ i : Fin d, k_min b i ≤ k i ∧ k i ≤ k_max b i) :
    NoDup (unionDualPath st k1 k2) ∧
    (∀ b : Id, b ∈ st.revoked → b ∉ unionDualPath st k1 k2 ∧ gatedWeight st w b = 0) ∧
    (∀ b : Id, b ∈ k2 → isActive st b = true →
      b ∈ unionDualPath st k1 k2 ∧
      ∀ k : Fin d → R, k ∈ blockKeys b → dotVec q k ≤ envelopeScore q (k_min b) (k_max b)) := by
  refine ⟨dedup_no_double_count st k1 k2, ?_, ?_⟩
  · intro b hrev
    have hact : isActive st b = false := by
      unfold isActive
      simp [hrev]
    constructor
    · intro hmem
      unfold unionDualPath at hmem
      rw [mem_dedup, List.mem_append, List.mem_filter, List.mem_filter] at hmem
      rcases hmem with ⟨_, htrue⟩ | ⟨_, htrue⟩
      · rw [hact] at htrue; exact Bool.noConfusion htrue
      · rw [hact] at htrue; exact Bool.noConfusion htrue
    · unfold gatedWeight
      simp [hact]
  · intro b hbk2 hact
    constructor
    · unfold unionDualPath
      rw [mem_dedup, List.mem_append]
      exact Or.inr (List.mem_filter.mpr ⟨hbk2, hact⟩)
    · intro k hk
      exact minmax_envelope_sound q k (k_min b) (k_max b) (h_env b k hk)

end EnvelopeHelpers

end TheoremP3_1

/-! ============================================================================
    THEOREM P3-2: Virtual Causal Offset Causality & Intra-Block Relative Offset
    ============================================================================ -/

section TheoremP3_2

/-- Virtual causal position assigned to an archived token at original offset `p`
    within block size `B`, relative to current query time `t` and local window `W`:
      `p_virt(t, W, B, p) = t - W - (B - p % B)`. -/
def p_virt (t W B p : Nat) : Nat :=
  t - W - (B - p % B)

/-- Theorem P3-2 (Virtual Causal Offset Strict Causality & Intra-Block Offset Preservation):
    Whenever `B > 0` and `t ≥ W + B`:
      (1) For every `p : Nat`, `p_virt t W B p < t - W` (strictly prior to the local window).
      (2) For every `p : Nat` with `p % B + 1 < B` (adjacent tokens in the same block),
          `p_virt t W B (p + 1) = p_virt t W B p + 1` (exact relative RoPE offset preserved). -/
theorem virtual_causal_offset_causality_and_offset
    (t W B : Nat) (hB : B > 0) (ht : t ≥ W + B) :
    (∀ p : Nat, p_virt t W B p < t - W) ∧
    (∀ p : Nat, p % B + 1 < B → p_virt t W B (p + 1) = p_virt t W B p + 1) := by
  constructor
  · intro p
    unfold p_virt
    have hmod : p % B < B := Nat.mod_lt p hB
    omega
  · intro p h_same
    unfold p_virt
    have hmod_succ : (p + 1) % B = p % B + 1 := by
      have hdiv : p = B * (p / B) + p % B := (Nat.div_add_mod p B).symm
      have hp1 : p + 1 = B * (p / B) + (p % B + 1) := by omega
      rw [hp1, Nat.mul_add_mod, Nat.mod_eq_of_lt h_same]
    rw [hmod_succ]
    omega

end TheoremP3_2

/-! ============================================================================
    THEOREM P3-3: Session Causal-Cone Isolation & Exact Sleep-Replay Purification
    ============================================================================ -/

section TheoremP3_3

variable {Sid : Type u} [DecidableEq Sid] {Utt : Type v} [DecidableEq Utt] {SessionKV : Type w}

/-- Session-independent archive encoding: each session `s` is encoded strictly from
    its own raw utterance log `raw s`, never referencing any other session `s' ≠ s`. -/
def encodeArchive (encodeSession : List Utt → SessionKV)
    (raw : Sid → Option (List Utt)) (s : Sid) : Option SessionKV :=
  (raw s).map encodeSession

/-- Zero-recompute session-level shredding: removes session `s_del` from the KV store. -/
def shredSession (store : Sid → Option SessionKV) (s_del : Sid) (s : Sid) : Option SessionKV :=
  if s = s_del then none else store s

/-- Removes all occurrences of revoked utterance `u_del` from a raw session log. -/
def purifyLog (log : List Utt) (u_del : Utt) : List Utt :=
  log.filter (fun u => decide (u ≠ u_del))

/-- Sleep-replay purification: re-encodes only the target session `s_target` from its
    purified raw-byte log, leaving every other session untouched without recomputation. -/
def sleepReplayPurify (encodeSession : List Utt → SessionKV)
    (raw : Sid → Option (List Utt)) (s_target : Sid) (u_del : Utt) (s : Sid) : Option SessionKV :=
  if s = s_target then
    (raw s).map (fun l => encodeSession (purifyLog l u_del))
  else
    (raw s).map encodeSession

/-- Counterfactual raw archive where `u_del` was never spoken in session `s_target`. -/
def counterfactualRaw (raw : Sid → Option (List Utt))
    (s_target : Sid) (u_del : Utt) (s : Sid) : Option (List Utt) :=
  if s = s_target then (raw s).map (fun l => purifyLog l u_del) else raw s

/-- Theorem P3-3 (Causal-Cone Isolation & Exact Sleep-Replay Purification):
    Under session-independent encoding:
      (1) Session shredding `shredSession` removes `s_del` (`= none`) and leaves every
          other session `s ≠ s_del` bit-identical with zero recomputation.
      (2) Sleep-replay purification of utterance `u_del` in `s_target` produces an archive
          identical for every session `s` to encoding the counterfactual raw log in which
          `u_del` was never spoken. -/
theorem causal_cone_isolation_and_purification
    (encodeSession : List Utt → SessionKV)
    (raw : Sid → Option (List Utt))
    (s_del s_target : Sid) (u_del : Utt) :
    shredSession (encodeArchive encodeSession raw) s_del s_del = none ∧
    (∀ s : Sid, s ≠ s_del →
      shredSession (encodeArchive encodeSession raw) s_del s =
        encodeArchive encodeSession raw s) ∧
    (∀ s : Sid,
      sleepReplayPurify encodeSession raw s_target u_del s =
        encodeArchive encodeSession (counterfactualRaw raw s_target u_del) s) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold shredSession
    simp
  · intro s hne
    unfold shredSession
    simp [hne]
  · intro s
    unfold sleepReplayPurify encodeArchive counterfactualRaw
    by_cases hs : s = s_target
    · simp only [hs, ↓reduceIte]
      cases raw s_target with
      | none   => rfl
      | some l => rfl
    · simp only [hs, ↓reduceIte]

end TheoremP3_3

/-! ============================================================================
    THEOREM P3-4: Simplex-Constrained Personality Uniform Bound & Revocation
    ============================================================================ -/

section TheoremP3_4

open CommRing LinearOrderedCommRing RModule Seminorm

variable {R : Type u} [LinearOrderedCommRing R] {V : Type v} [RModule R V] [Seminorm R V]

/-- A final-layer reversible personality adapter module `(ΔW_c, a_c, g_c)`. -/
structure PersonalityModule (R : Type u) (V : Type v) where
  deltaW : V → V
  active : R
  gate   : R

/-- Sum of effective simplex routing weights `∑_c a_c · g_c`. -/
def sumModuleWeights : List (PersonalityModule R V) → R
  | []      => 0
  | m :: ms => m.active * m.gate + sumModuleWeights ms

/-- Total final-layer logit perturbation `∑_c (a_c · g_c) • ΔW_c(h)`. -/
def totalPerturbation : List (PersonalityModule R V) → V → V
  | [], _      => 0
  | m :: ms, h => (m.active * m.gate) • (m.deltaW h) + totalPerturbation ms h

/-- Provenance revocation of module at index `idx` by setting `active := 0`. -/
def revokeModuleAt : Nat → List (PersonalityModule R V) → List (PersonalityModule R V)
  | _, []          => []
  | 0, m :: ms     => { m with active := 0 } :: ms
  | k + 1, m :: ms => m :: revokeModuleAt k ms

/-- Counterfactual module list in which module `idx` was never added. -/
def removeModuleAt : Nat → List (PersonalityModule R V) → List (PersonalityModule R V)
  | _, []          => []
  | 0, _ :: ms     => ms
  | k + 1, m :: ms => m :: removeModuleAt k ms

theorem norm_zero_le_zero : norm (R := R) (0 : V) = 0 := by
  have h := norm_smul_nonneg (R := R) (0 : R) (0 : V) (le_refl 0)
  rw [zero_smul, zero_mul] at h
  exact h

/-- Helper: seminorm of `totalPerturbation` is bounded by `(∑ a_c g_c) · (ρ · ‖h‖)`. -/
theorem totalPerturbation_norm_le_weighted
    (mods : List (PersonalityModule R V)) (h : V) (ρ : R)
    (h_nonneg : ∀ m : PersonalityModule R V, m ∈ mods → 0 ≤ m.active * m.gate)
    (h_op : ∀ m : PersonalityModule R V, m ∈ mods → norm (m.deltaW h) ≤ ρ * norm h) :
    norm (totalPerturbation mods h) ≤ sumModuleWeights mods * (ρ * norm h) := by
  induction mods with
  | nil =>
    simp only [totalPerturbation, sumModuleWeights]
    rw [norm_zero_le_zero, zero_mul]
    exact le_refl 0
  | cons m ms ih =>
    simp only [totalPerturbation, sumModuleWeights]
    have hm_nn : 0 ≤ m.active * m.gate := h_nonneg m (List.Mem.head ms)
    have hm_op : norm (m.deltaW h) ≤ ρ * norm h := h_op m (List.Mem.head ms)
    have hms_ih : norm (totalPerturbation ms h) ≤ sumModuleWeights ms * (ρ * norm h) :=
      ih (fun x hx => h_nonneg x (List.Mem.tail m hx))
         (fun x hx => h_op x (List.Mem.tail m hx))
    have htri := norm_add_le ((m.active * m.gate) • m.deltaW h) (totalPerturbation ms h)
    rw [norm_smul_nonneg (m.active * m.gate) (m.deltaW h) hm_nn] at htri
    have hhead : (m.active * m.gate) * norm (m.deltaW h) ≤ (m.active * m.gate) * (ρ * norm h) :=
      mul_le_mul_of_nonneg_left hm_op hm_nn
    have hsum := add_le_add hhead hms_ih
    rw [← right_distrib] at hsum
    exact le_trans htri hsum

omit [Seminorm R V] in
/-- Helper: setting provenance gate `a_c := 0` at index `idx` equals removing module `idx`. -/
theorem revokeModuleAt_eq_removeModuleAt
    (mods : List (PersonalityModule R V)) (h : V) (idx : Nat) :
    totalPerturbation (revokeModuleAt idx mods) h =
      totalPerturbation (removeModuleAt idx mods) h := by
  induction mods generalizing idx with
  | nil => cases idx <;> rfl
  | cons m ms ih =>
    cases idx with
    | zero =>
      simp only [revokeModuleAt, removeModuleAt, totalPerturbation]
      rw [zero_mul, zero_smul, RModule.zero_add]
    | succ k =>
      simp only [revokeModuleAt, removeModuleAt, totalPerturbation]
      rw [ih k]

/-- Theorem P3-4 (Simplex-Constrained Personality Uniform Bound & Provenance Revocation):
    For any number `M` of final-layer personality modules satisfying `0 ≤ a_c · g_c`,
    simplex budget `∑ a_c · g_c ≤ 1`, and operator bound `‖ΔW_c h‖ ≤ ρ · ‖h‖` (`ρ ≥ 0`):
      (1) Total logit perturbation is uniformly bounded independently of `M`:
            `‖∑ (a_c g_c) • ΔW_c h‖ ≤ ρ · ‖h‖`.
      (2) Setting provenance gate `a_c := 0` yields a perturbation identical to never
          having added module `c` (`totalPerturbation (revokeModuleAt idx mods) h =
          totalPerturbation (removeModuleAt idx mods) h`). -/
theorem simplex_personality_uniform_bound_and_revocation
    (mods : List (PersonalityModule R V)) (h : V) (ρ : R)
    (hρ : 0 ≤ ρ)
    (h_nonneg : ∀ m : PersonalityModule R V, m ∈ mods → 0 ≤ m.active * m.gate)
    (h_simplex : sumModuleWeights mods ≤ 1)
    (h_op : ∀ m : PersonalityModule R V, m ∈ mods → norm (m.deltaW h) ≤ ρ * norm h) :
    norm (totalPerturbation mods h) ≤ ρ * norm h ∧
    (∀ idx : Nat, totalPerturbation (revokeModuleAt idx mods) h =
      totalPerturbation (removeModuleAt idx mods) h) := by
  constructor
  · have h_w := totalPerturbation_norm_le_weighted mods h ρ h_nonneg h_op
    have h_rh_nn : 0 ≤ ρ * norm h := mul_nonneg hρ (norm_nonneg h)
    have h_s1 : sumModuleWeights mods * (ρ * norm h) ≤ 1 * (ρ * norm h) :=
      mul_le_mul_of_nonneg_right h_simplex h_rh_nn
    rw [one_mul] at h_s1
    exact le_trans h_w h_s1
  · intro idx
    exact revokeModuleAt_eq_removeModuleAt mods h idx

end TheoremP3_4

end Paper3RPER
