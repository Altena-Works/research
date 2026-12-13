/-
  RPER-4D: Revocable Paged-Exact Residual Architecture — Formal Verification
  ==========================================================================
  Standalone Lean 4.36.0 formalization (zero Mathlib, 0 gaps, 0 custom axioms).
  Machine-checks the 5 core structural theorems of RPER-4D:

    Theorem 1 : Min/Max Key Envelope Soundness (coordinate, vector, and block upper bounds)
    Theorem 2 : Exact Non-Degradation for T ≤ W (empty archive & exact local-window identity)
    Theorem 3 : 2P-Set 1-Bit Internal Revocation (zero-leakage, locality, exact restoration)
    Theorem 4 : Exact Modular Self-Improvement Revocation & Zero-Init Identity
    Theorem 5 : Strict Archived-Block Causality (zero future leakage)
-/

universe u v

namespace RPER4D

/-! ============================================================================
    Prelude: Minimal Self-Contained Ordered Ring & Module Foundation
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

/-- Order maximum over any decidable linearly ordered commutative ring. -/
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

/-- A module over a commutative ring `R`. -/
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

namespace RModule

variable {R : Type u} [CommRing R] {M : Type v} [RModule R M]

theorem add_zero (x : M) : x + 0 = x := by
  rw [add_comm, zero_add]

theorem smul_zero (a : R) : a • (0 : M) = 0 := by
  rw [← zero_smul (R := R) (0 : M), ← mul_smul, CommRing.mul_zero, zero_smul]

end RModule

/-! ============================================================================
    THEOREM 1: Min/Max Key Envelope Soundness
    ============================================================================ -/

section Theorem1

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R] [DecidableRel (· ≤ · : R → R → Prop)]

/-- Finite sum over `Fin d`. -/
def sumFin : (d : Nat) → (Fin d → R) → R
  | 0, _     => 0
  | d + 1, f => sumFin d (fun i => f i.castSucc) + f (Fin.last d)

/-- Exact dot product `⟨q, k⟩ = ∑_{i=0}^{d-1} q_i · k_i`. -/
def dotVec {d : Nat} (q k : Fin d → R) : R :=
  sumFin d (fun i => q i * k i)

/-- Min/Max Key Envelope upper-bound score:
    `env(q; k_min, k_max) = ∑_{i=0}^{d-1} max(q_i · k_{min,i}, q_i · k_{max,i})`. -/
def envelopeScore {d : Nat} (q k_min k_max : Fin d → R) : R :=
  sumFin d (fun i => ringMax (q i * k_min i) (q i * k_max i))

/-- Theorem 1(a) (Coordinate-wise Min/Max Envelope Bound):
    For any query coordinate `q` and any key coordinate `k ∈ [k_min, k_max]`,
      `q · k ≤ max(q · k_min, q · k_max)`. -/
theorem coord_envelope_le {q k k_min k_max : R}
    (h_lo : k_min ≤ k) (h_hi : k ≤ k_max) :
    q * k ≤ ringMax (q * k_min) (q * k_max) := by
  rcases le_total 0 q with hpos | hneg
  · exact le_trans (mul_le_mul_of_nonneg_left h_hi hpos) (le_ringMax_right _ _)
  · exact le_trans (mul_le_mul_of_nonpos_left h_lo hneg) (le_ringMax_left _ _)

/-- Theorem 1(b) (Vector Dot-Product Envelope Soundness):
    For any `d`-dimensional query `q` and key `k` bounded coordinate-wise by
    `k_min ≤ k ≤ k_max`,
      `⟨q, k⟩ ≤ ∑_i max(q_i · k_{min,i}, q_i · k_{max,i})`. -/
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

/-- Theorem 1(c) (Archived Block Upper Bound):
    For every key `k` belonging to an archived page/block `block` whose coordinate
    extrema satisfy `k_min ≤ k ≤ k_max`, the exact dot product `⟨q, k⟩` is upper-bounded
    by the page's Min/Max Envelope score `envelopeScore q k_min k_max`. -/
theorem minmax_envelope_block_upper_bound {d : Nat}
    (q k_min k_max : Fin d → R) (block : List (Fin d → R))
    (h_env : ∀ k : Fin d → R, k ∈ block → ∀ i : Fin d, k_min i ≤ k i ∧ k i ≤ k_max i) :
    ∀ k : Fin d → R, k ∈ block → dotVec q k ≤ envelopeScore q k_min k_max :=
  fun k hk => minmax_envelope_sound q k k_min k_max (h_env k hk)

end Theorem1

/-! ============================================================================
    THEOREM 2: Exact Non-Degradation for T ≤ W
    ============================================================================ -/

section Theorem2

open CommRing RModule

/-- Number of completed archived blocks strictly prior to the local sliding window
    of length `W` at token position `t` with block size `B`.
    When `t < W`, no tokens have been evicted from the local window (`count = 0`). -/
def archiveBlockCount (t W B : Nat) : Nat :=
  if t < W then 0 else (t + 1 - W) / B

/-- Index list of valid archived blocks visible at token position `t`. -/
def validArchiveBlocks (t W B : Nat) : List Nat :=
  List.range (archiveBlockCount t W B)

/-- Theorem 2(a) (Empty Archive Within Local Window):
    Whenever sequence length `T ≤ W`, for every token position `t < T`
    the set of archived blocks is strictly empty (`[]`). -/
theorem no_valid_archive_within_window (t T W B : Nat)
    (ht : t < T) (hTW : T ≤ W) :
    validArchiveBlocks t W B = [] := by
  have hlt : t < W := Nat.lt_of_lt_of_le ht hTW
  unfold validArchiveBlocks archiveBlockCount
  simp [hlt]

/-- Sum of scalar weights over a list of archived blocks. -/
def sumWeights {R : Type u} [CommRing R] (w : Nat → R) : List Nat → R
  | []      => 0
  | b :: bs => w b + sumWeights w bs

/-- Weighted value sum over a list of archived blocks. -/
def sumWeightedValues {R : Type u} [CommRing R] {V : Type v} [RModule R V]
    (w : Nat → R) (val : Nat → V) : List Nat → V
  | []      => 0
  | b :: bs => (w b) • (val b) + sumWeightedValues w val bs

/-- Joint softmax normalizer `Z_joint = Z_local + ∑_{b ∈ arch} w_b`. -/
def jointNormalizer {R : Type u} [CommRing R]
    (Z_local : R) (w : Nat → R) (arch : List Nat) : R :=
  Z_local + sumWeights w arch

/-- Joint softmax numerator `N_joint = N_local + ∑_{b ∈ arch} w_b · v_b`. -/
def jointNumerator {R : Type u} [CommRing R] {V : Type v} [RModule R V]
    (N_local : V) (w : Nat → R) (val : Nat → V) (arch : List Nat) : V :=
  N_local + sumWeightedValues w val arch

/-- Theorem 2(b) (Exact Non-Degradation Within Window `T ≤ W`):
    When `t < T ≤ W`, both the joint normalizer and joint weighted value numerator
    equal the base model's local sliding-window attention normalizer and numerator
    identically (`Z_joint = Z_local` and `N_joint = N_local`), guaranteeing exact
    zero degradation on in-window sequences. -/
theorem rper_exact_non_degradation_within_window
    {R : Type u} [CommRing R] {V : Type v} [RModule R V]
    (t T W B : Nat) (ht : t < T) (hTW : T ≤ W)
    (Z_local : R) (N_local : V) (w : Nat → R) (val : Nat → V) :
    jointNormalizer Z_local w (validArchiveBlocks t W B) = Z_local ∧
    jointNumerator N_local w val (validArchiveBlocks t W B) = N_local := by
  rw [no_valid_archive_within_window t T W B ht hTW]
  exact ⟨CommRing.add_zero Z_local, RModule.add_zero N_local⟩

end Theorem2

/-! ============================================================================
    THEOREM 3: 2P-Set 1-Bit Internal Revocation
               (Zero-Leakage, Locality & Exact Restoration)
    ============================================================================ -/

section Theorem3

/-- Two-Phase Set (2P-Set) revocation state tracking added and revoked block IDs. -/
structure RevocationState (Id : Type u) where
  added   : List Id
  revoked : List Id

variable {Id : Type u} [DecidableEq Id]

/-- 1-bit active mask: `true` iff `b ∈ added ∧ b ∉ revoked`. -/
def isActive (st : RevocationState Id) (b : Id) : Bool :=
  decide (b ∈ st.added) && !decide (b ∈ st.revoked)

/-- Masked unnormalized attention weight for block `b` (0 when inactive). -/
def gatedWeight {R : Type v} [Zero R]
    (st : RevocationState Id) (rawWeight : Id → R) (b : Id) : R :=
  if isActive st b then rawWeight b else 0

/-- Filtered candidate list retaining only active (non-revoked) blocks. -/
def activeBlocks (st : RevocationState Id) (cands : List Id) : List Id :=
  cands.filter (isActive st)

/-- Revoke block `b` by inserting it into `revoked`. -/
def revokeBlock (st : RevocationState Id) (b : Id) : RevocationState Id :=
  { st with revoked := b :: st.revoked }

/-- Restore (un-revoke) block `b` by removing all occurrences of `b` from `revoked`. -/
def restoreBlock (st : RevocationState Id) (b : Id) : RevocationState Id :=
  { st with revoked := st.revoked.filter (fun x => decide (x ≠ b)) }

/-- Theorem 3(a) (Zero-Leakage):
    Any revoked block (`b ∈ st.revoked`) has `isActive = false`, contributes
    strictly `0` attention weight, and is excluded from `activeBlocks`. -/
theorem revocation_zero_leakage {R : Type v} [Zero R]
    (st : RevocationState Id) (rawWeight : Id → R) (cands : List Id) (b : Id)
    (hrev : b ∈ st.revoked) :
    isActive st b = false ∧
    gatedWeight st rawWeight b = 0 ∧
    b ∉ activeBlocks st cands := by
  have hact : isActive st b = false := by
    unfold isActive
    simp [hrev]
  refine ⟨hact, ?_, ?_⟩
  · unfold gatedWeight
    simp [hact]
  · unfold activeBlocks
    intro hmem
    have hfilt := List.mem_filter.mp hmem
    rw [hact] at hfilt
    exact Bool.noConfusion hfilt.2

/-- Theorem 3(b) (Locality):
    Revoking block `b₁` leaves the active status and gated attention contribution
    of every distinct block `b₂ ≠ b₁` strictly invariant. -/
theorem revocation_locality {R : Type v} [Zero R]
    (st : RevocationState Id) (rawWeight : Id → R) (b₁ b₂ : Id)
    (hne : b₁ ≠ b₂) :
    isActive (revokeBlock st b₁) b₂ = isActive st b₂ ∧
    gatedWeight (revokeBlock st b₁) rawWeight b₂ = gatedWeight st rawWeight b₂ := by
  have hmem : b₂ ∈ (revokeBlock st b₁).revoked ↔ b₂ ∈ st.revoked := by
    unfold revokeBlock
    simp [Ne.symm hne]
  have hact : isActive (revokeBlock st b₁) b₂ = isActive st b₂ := by
    unfold isActive revokeBlock
    simp [Ne.symm hne]
  refine ⟨hact, ?_⟩
  unfold gatedWeight
  rw [hact]

/-- Theorem 3(c) (Exact Restoration):
    Revoking a previously unrevoked block `b` (`b ∉ st.revoked`) and subsequently
    restoring `b` recovers the exact original active mask for every block ID `x`
    and the exact original filtered candidate list `activeBlocks`. -/
theorem revocation_exact_restoration
    (st : RevocationState Id) (cands : List Id) (b : Id)
    (hnotrev : b ∉ st.revoked) :
    (∀ x : Id, isActive (restoreBlock (revokeBlock st b) b) x = isActive st x) ∧
    activeBlocks (restoreBlock (revokeBlock st b) b) cands = activeBlocks st cands := by
  have hpoint : ∀ x : Id, isActive (restoreBlock (revokeBlock st b) b) x = isActive st x := by
    intro x
    unfold isActive restoreBlock revokeBlock
    by_cases hxb : x = b
    · subst hxb
      simp [hnotrev]
    · simp [hxb]
  refine ⟨hpoint, ?_⟩
  unfold activeBlocks
  have hfun : isActive (restoreBlock (revokeBlock st b) b) = isActive st :=
    funext hpoint
  rw [hfun]

end Theorem3

/-! ============================================================================
    THEOREM 4: Exact Modular Self-Improvement Revocation & Zero-Init Identity
    ============================================================================ -/

section Theorem4

open CommRing RModule

variable {R : Type u} [CommRing R] {U : Type v} {V : Type v} [RModule R V]

/-- Modular residual adapter output:
    `W_eff(x) = W_0(x) + (if active then α else 0) • B(A(x))`. -/
def modularAdapter (W₀ : V → V) (B_map : U → V) (A_map : V → U)
    (active : Bool) (α : R) (x : V) : V :=
  W₀ x + (if active then α else 0) • B_map (A_map x)

/-- Theorem 4(a) (Zero-Init Identity via `B = 0`):
    Under zero-initialization of the output projection (`∀ u, B(u) = 0`),
    the adapted operator equals the base model `W₀(x)` identically. -/
theorem stabilized_lora_zero_init_B_identity
    (W₀ : V → V) (B_map : U → V) (A_map : V → U)
    (active : Bool) (α : R) (x : V)
    (hB0 : ∀ u : U, B_map u = 0) :
    modularAdapter W₀ B_map A_map active α x = W₀ x := by
  unfold modularAdapter
  rw [hB0 (A_map x), smul_zero, RModule.add_zero]

/-- Theorem 4(b) (Zero-Init Identity via `α = 0`):
    When the adapter scale `α = 0`, `W_eff(x) = W₀(x)` identically. -/
theorem stabilized_lora_zero_init_alpha_identity
    (W₀ : V → V) (B_map : U → V) (A_map : V → U)
    (active : Bool) (x : V) :
    modularAdapter W₀ B_map A_map active (0 : R) x = W₀ x := by
  unfold modularAdapter
  cases active <;> simp [zero_smul, RModule.add_zero]

/-- Theorem 4(c) (Exact Modular Revocation):
    Setting the module enable flag `active = false` restores the exact base
    operator `W_eff(x) = W₀(x)` with zero residual drift. -/
theorem stabilized_lora_exact_revocation
    (W₀ : V → V) (B_map : U → V) (A_map : V → U)
    (α : R) (x : V) :
    modularAdapter W₀ B_map A_map false α x = W₀ x := by
  unfold modularAdapter
  simp [zero_smul, RModule.add_zero]

end Theorem4

/-! ============================================================================
    THEOREM 5: Strict Archived-Block Causality (Zero Future Leakage)
    ============================================================================ -/

section Theorem5

/-- Token position `j` lies inside archived block `b` of block size `B`. -/
def inArchivedBlock (B b j : Nat) : Prop :=
  b * B ≤ j ∧ j < (b + 1) * B

/-- Theorem 5(a) (Direct Archived-Block Strict Causality):
    For any archived block `b` with block size `B > 0` whose end boundary satisfies
    `(b + 1) * B ≤ t`, every token position `j ∈ [b·B, (b+1)·B)` satisfies
    strictly `j < t` (zero future leakage). -/
theorem rper_archive_strict_causality
    (B b j t : Nat)
    (hend : (b + 1) * B ≤ t)
    (hj : inArchivedBlock B b j) :
    j < t :=
  Nat.lt_of_lt_of_le hj.2 hend

/-- Theorem 5(b) (Window-Evicted Archived-Block Strict Causality):
    For local window size `W ≥ 1`, block size `B ≥ 1`, and any block
    `b ∈ validArchiveBlocks t W B`, every token position `j ∈ [b·B, (b+1)·B)`
    satisfies `(b + 1) * B ≤ t + 1 - W ≤ t` and hence strictly `j < t`. -/
theorem rper_valid_archive_block_strict_causality
    (t W B b j : Nat) (hW : W ≥ 1)
    (hb : b ∈ validArchiveBlocks t W B)
    (hj : inArchivedBlock B b j) :
    (b + 1) * B ≤ t ∧ j < t := by
  unfold validArchiveBlocks archiveBlockCount at hb
  rw [List.mem_range] at hb
  split at hb
  · omega
  · rename_i hnotlt
    have hbp1 : b + 1 ≤ (t + 1 - W) / B := hb
    have hmul1 : (b + 1) * B ≤ ((t + 1 - W) / B) * B :=
      Nat.mul_le_mul_right B hbp1
    have hmul2 : ((t + 1 - W) / B) * B ≤ t + 1 - W :=
      Nat.div_mul_le_self (t + 1 - W) B
    have hle_t : (b + 1) * B ≤ t := by
      have h1 : (b + 1) * B ≤ t + 1 - W := Nat.le_trans hmul1 hmul2
      omega
    exact ⟨hle_t, rper_archive_strict_causality B b j t hle_t hj⟩

end Theorem5

end RPER4D
