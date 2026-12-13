/-
  Paper 4: Closed-Loop Non-Collapsing Reversible Recursive Self-Improvement — Formal Verification
  ===============================================================================================
  Standalone Lean 4.36.0 formalization (zero Mathlib, 0 gaps, 0 custom axioms).
  Machine-checks the 5 core structural theorems of Closed-Loop Reversible RSI:

    Theorem P4-1 : Monotonic Acceptance Safety & OOD Invariant (Nat induction)
    Theorem P4-2 : Quarantined Error Non-Recursion under Monotone 2P-Set Revocation
    Theorem P4-3 : Verifier-Gated Buffer Precision Threshold Equivalence & Zero Contamination
    Theorem P4-4 : Stop-Grad World-Model Decoupling (Zero Policy Manipulation Sensitivity)
    Theorem P4-5 : Multi-Adapter Stack Exact Subset Rollback (List induction)
-/

universe u v w

namespace Paper4RSI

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

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem sub_self (a : R) : a - a = 0 :=
  add_right_neg a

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

theorem add_le_add_right_iff {a b c : R} : a + c ≤ b + c ↔ a ≤ b := by
  constructor
  · intro h
    have h1 := add_le_add_right h (-c)
    rw [add_assoc, add_assoc, add_right_neg, add_zero, add_zero] at h1
    exact h1
  · intro h
    exact add_le_add_right h c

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

/-! ============================================================================
    THEOREM P4-1: Monotonic Acceptance Safety & OOD Invariant
    ============================================================================ -/

section TheoremP4_1

open LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R] [DecidableRel (· ≤ · : R → R → Prop)]
variable {State : Type v}

/-- One acceptance/rollback RSI transition `T`: accepts `propose k s` iff
    holdout metric `J` does not decrease and OOD degradation stays within `eps_ood`. -/
def rsiStep (J ood : State → R) (eps_ood : R) (propose : Nat → State → State)
    (k : Nat) (s : State) : State :=
  let cand := propose k s
  if J s ≤ J cand ∧ ood cand ≤ eps_ood then cand else s

/-- Multi-cycle RSI state trajectory `Σ_k`. -/
def rsiTraj (J ood : State → R) (eps_ood : R) (propose : Nat → State → State)
    (s0 : State) : Nat → State
  | 0     => s0
  | k + 1 => rsiStep J ood eps_ood propose k (rsiTraj J ood eps_ood propose s0 k)

/-- Theorem P4-1 (Monotonic Acceptance Safety):
    Under the acceptance/rollback transition `rsiStep`, if the initial state `s0`
    satisfies `ood s0 ≤ eps_ood`, then for ALL cycles `k : Nat`:
      (1) `J (Σ_k) ≤ J (Σ_{k+1})` (per-cycle monotonic improvement / non-regression)
      (2) `J (Σ_0) ≤ J (Σ_k)` (global cumulative non-regression)
      (3) `ood (Σ_k) ≤ eps_ood` (global OOD degradation ceiling invariant). -/
theorem rsi_monotonic_acceptance_safety
    (J ood : State → R) (eps_ood : R) (propose : Nat → State → State) (s0 : State)
    (h0_ood : ood s0 ≤ eps_ood) :
    (∀ k : Nat, J (rsiTraj J ood eps_ood propose s0 k) ≤
                J (rsiTraj J ood eps_ood propose s0 (k + 1))) ∧
    (∀ k : Nat, J s0 ≤ J (rsiTraj J ood eps_ood propose s0 k)) ∧
    (∀ k : Nat, ood (rsiTraj J ood eps_ood propose s0 k) ≤ eps_ood) := by
  have h_step : ∀ k : Nat,
      J (rsiTraj J ood eps_ood propose s0 k) ≤
        J (rsiTraj J ood eps_ood propose s0 (k + 1)) := by
    intro k
    simp only [rsiTraj, rsiStep]
    split
    · rename_i hcond
      exact hcond.1
    · exact le_refl _
  have h_cum : ∀ k : Nat, J s0 ≤ J (rsiTraj J ood eps_ood propose s0 k) := by
    intro k
    induction k with
    | zero => exact le_refl _
    | succ n ih => exact le_trans ih (h_step n)
  have h_ood : ∀ k : Nat, ood (rsiTraj J ood eps_ood propose s0 k) ≤ eps_ood := by
    intro k
    induction k with
    | zero => exact h0_ood
    | succ n ih =>
      simp only [rsiTraj, rsiStep]
      split
      · rename_i hcond
        exact hcond.2
      · exact ih
  exact ⟨h_step, h_cum, h_ood⟩

end TheoremP4_1

/-! ============================================================================
    THEOREM P4-2: Quarantined Error Non-Recursion under Monotone 2P-Set
    ============================================================================ -/

section TheoremP4_2

variable {Id : Type u} [DecidableEq Id] {R : Type v} [Zero R]

/-- 1-bit active mask and gated attention weight for archived error/memory block `b`. -/
def isActiveBlock (added revoked : List Id) (b : Id) : Bool :=
  decide (b ∈ added) && !decide (b ∈ revoked)

def gatedAttentionWeight (added revoked : List Id) (w : Id → R) (b : Id) : R :=
  if isActiveBlock added revoked b then w b else 0

omit [DecidableEq Id] in
/-- Helper: step-wise monotonicity `revSeq k ⊆ revSeq (k+1)` lifts to all `k' ≥ k`. -/
theorem revSeq_monotone_le
    (revSeq : Nat → List Id)
    (h_mono : ∀ k : Nat, ∀ x : Id, x ∈ revSeq k → x ∈ revSeq (k + 1))
    {k k' : Nat} (hle : k ≤ k') {b : Id} (hb : b ∈ revSeq k) :
    b ∈ revSeq k' := by
  induction k' with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    exact hb
  | succ n ih =>
    by_cases hkn : k ≤ n
    · exact h_mono n b (ih hkn)
    · have hkeq : k = n + 1 := by omega
      subst hkeq
      exact hb

/-- Theorem P4-2 (Quarantined Error Non-Recursion):
    Under any monotone 2P-Set revocation sequence `D_revoke,k ⊆ D_revoke,k+1`,
    once an erroneous block `b` is quarantined at cycle `k` (`b ∈ revSeq k`),
    its attention weight contribution is identically `0` at every future cycle `k' ≥ k`. -/
theorem quarantined_error_non_recursion
    (revSeq : Nat → List Id)
    (h_mono : ∀ k : Nat, ∀ x : Id, x ∈ revSeq k → x ∈ revSeq (k + 1))
    (w : Id → R) (b : Id) (k : Nat) (hb : b ∈ revSeq k) :
    ∀ (k' : Nat), k ≤ k' → ∀ (added : List Id),
      b ∈ revSeq k' ∧ gatedAttentionWeight added (revSeq k') w b = 0 := by
  intro k' hle added
  have hmem : b ∈ revSeq k' := revSeq_monotone_le revSeq h_mono hle hb
  refine ⟨hmem, ?_⟩
  unfold gatedAttentionWeight isActiveBlock
  simp [hmem]

end TheoremP4_2

/-! ============================================================================
    THEOREM P4-3: Verifier-Gated Buffer Precision Threshold & Zero Contamination
    ============================================================================ -/

section TheoremP4_3

open CommRing LinearOrderedCommRing

variable {R : Type u} [LinearOrderedCommRing R]

/-- Theorem P4-3(a) (Division-Free Verifier-Gated Buffer Precision Equivalence):
    In product form without division, keeping false-positive buffer contamination
    at most `ε` (`f·(1-p) ≤ ε·((1-g)·p + f·(1-p))`) is algebraically equivalent to
      `f·(1-p)·(1-ε) ≤ ε·(1-g)·p`. -/
theorem verifier_gated_buffer_precision_iff (p f g ε : R) :
    f * (1 - p) ≤ ε * ((1 - g) * p + f * (1 - p)) ↔
      f * (1 - p) * (1 - ε) ≤ ε * (1 - g) * p := by
  let X := f * (1 - p)
  have hlhs : X = X * (1 - ε) + ε * X := by
    rw [mul_comm ε X, ← left_distrib]
    have h1e : (1 - ε) + ε = 1 := by
      rw [sub_eq_add_neg, add_assoc, add_left_neg, add_zero]
    rw [h1e, mul_one]
  have hrhs : ε * ((1 - g) * p + X) = ε * (1 - g) * p + ε * X := by
    rw [left_distrib, mul_assoc ε (1 - g) p]
  change X ≤ ε * ((1 - g) * p + X) ↔ X * (1 - ε) ≤ ε * (1 - g) * p
  rw [hrhs]
  have h_iff : X * (1 - ε) + ε * X ≤ ε * (1 - g) * p + ε * X ↔
      X * (1 - ε) ≤ ε * (1 - g) * p := add_le_add_right_iff
  rwa [← hlhs] at h_iff

/-- Theorem P4-3(b) (Deterministic Verifier Zero Contamination Corollary):
    When a deterministic verifier has zero false accepts (`f = 0`), buffer
    contamination is identically `0` (`f · (1 - p) = 0`). -/
theorem deterministic_verifier_zero_contamination (p f : R) (hf : f = 0) :
    f * (1 - p) = 0 := by
  rw [hf, zero_mul]

end TheoremP4_3

/-! ============================================================================
    THEOREM P4-4: Stop-Grad World-Model Decoupling (Non-Vacuous 2-Variable Form)
    ============================================================================ -/

section TheoremP4_4

open CommRing

variable {R : Type u} [CommRing R]
variable {Θw : Type v} {Θπ : Type v} {Env : Type w}

/-- Coupled 2-variable world-model objective `F_coupled(θ_w, θ_π) = L_w(θ_w, env(θ_π))`,
    where `θ_π` can influence the environment state (e.g., environment entropy `H_env`). -/
def coupledWorldObj (L_w : Θw → Env → R) (env : Θπ → Env)
    (θ_w : Θw) (θ_π : Θπ) : R :=
  L_w θ_w (env θ_π)

/-- Stop-grad decoupled objective `F_sg(θ_w, θ_π; env_frozen) = L_w(θ_w, stop_grad(env_0))`:
    detaches environment state from `θ_π` while preserving full dependence on `θ_w`. -/
def stopGradWorldObj (L_w : Θw → Env → R) (env_frozen : Env)
    (θ_w : Θw) (_θ_π : Θπ) : R :=
  L_w θ_w env_frozen

/-- Abstract coupled gradient model `∇_coupled = ∇_w + sg_mask · ∇_manip(ΔH_env)`. -/
def maskedTotalGrad (grad_w grad_manip sg_mask : R) : R :=
  grad_w + sg_mask * grad_manip

/-- Theorem P4-4 (No-Manipulation Zero Policy Gradient — Non-Vacuous 2-Variable Form):
    Comparing `F_coupled(θ_w, θ_π)` and `F_sg(θ_w, θ_π; env(θ_π))`:
      (1) World-model sensitivity along `θ_w` is preserved identically:
            `F_sg(θ_w', θ_π) - F_sg(θ_w, θ_π) = F_coupled(θ_w', θ_π) - F_coupled(θ_w, θ_π)`.
      (2) Policy-side environment-manipulation sensitivity along `θ_π` is identically `0`
          for ANY policy perturbation `θ_π ↦ θ_π'` (even when `env θ_π' ≠ env θ_π`):
            `F_sg(θ_w, θ_π') - F_sg(θ_w, θ_π) = 0`.
      (3) In the gradient decomposition `∇_w + sg_mask · ∇_manip`, setting `sg_mask = 0`
          preserves `∇_w` exactly and zeroes `sg_mask · ∇_manip`. -/
theorem no_manipulation_zero_policy_gradient
    (L_w : Θw → Env → R) (env : Θπ → Env)
    (θ_w θ_w' : Θw) (θ_π θ_π' : Θπ) (env_frozen : Env)
    (grad_w grad_manip : R) :
    (stopGradWorldObj L_w (env θ_π) θ_w' θ_π - stopGradWorldObj L_w (env θ_π) θ_w θ_π =
      coupledWorldObj L_w env θ_w' θ_π - coupledWorldObj L_w env θ_w θ_π) ∧
    (stopGradWorldObj L_w env_frozen θ_w θ_π' - stopGradWorldObj L_w env_frozen θ_w θ_π = 0) ∧
    (maskedTotalGrad grad_w grad_manip (0 : R) = grad_w ∧ (0 : R) * grad_manip = 0) := by
  refine ⟨rfl, ?_, ?_⟩
  · unfold stopGradWorldObj
    exact sub_self (L_w θ_w env_frozen)
  · unfold maskedTotalGrad
    rw [zero_mul, add_zero]
    exact ⟨rfl, rfl⟩

end TheoremP4_4

/-! ============================================================================
    THEOREM P4-5: Multi-Adapter Stack Exact Subset Rollback
    ============================================================================ -/

section TheoremP4_5

open CommRing RModule

variable {Id : Type u} {R : Type v} [CommRing R] {V : Type w} [RModule R V]

/-- A reversible modular adapter entry in the multi-adapter stack. -/
structure Adapter (Id : Type u) (R : Type v) (V : Type w) where
  id     : Id
  apply  : V → V
  scale  : R
  active : Bool

/-- Sum of active adapter residual contributions `∑ (if a.active then a.scale else 0) • a.apply x`. -/
def sumAdapters : List (Adapter Id R V) → V → V
  | [], _      => 0
  | a :: as, x => (if a.active then a.scale else 0) • a.apply x + sumAdapters as x

/-- Full multi-adapter stack output `base(x) + sumAdapters(adapters, x)`. -/
def stackOutput (base : V → V) (adapters : List (Adapter Id R V)) (x : V) : V :=
  base x + sumAdapters adapters x

/-- Deactivate every adapter whose ID belongs to subset `S` (`active := false`). -/
def deactivateSubset (S : Id → Bool) : List (Adapter Id R V) → List (Adapter Id R V)
  | []      => []
  | a :: as =>
    (if S a.id then { a with active := false } else a) :: deactivateSubset S as

/-- Counterfactual adapter stack with every adapter in subset `S` removed from the list. -/
def removeSubset (S : Id → Bool) : List (Adapter Id R V) → List (Adapter Id R V)
  | []      => []
  | a :: as =>
    if S a.id then removeSubset S as else a :: removeSubset S as

/-- Theorem P4-5 (Multi-Adapter Stack Exact Subset Rollback):
    By induction on `adapters : List (Adapter Id R V)`, deactivating any arbitrary
    subset `S` of adapters (`active := false`) yields an output strictly identical
    to removing `S` from the adapter list altogether. -/
theorem multi_adapter_stack_exact_rollback
    (base : V → V) (adapters : List (Adapter Id R V)) (S : Id → Bool) (x : V) :
    stackOutput base (deactivateSubset S adapters) x =
      stackOutput base (removeSubset S adapters) x := by
  unfold stackOutput
  congr 1
  induction adapters with
  | nil => rfl
  | cons a as ih =>
    simp only [deactivateSubset, removeSubset]
    cases hS : S a.id
    · simp only [Bool.false_eq_true, ↓reduceIte, sumAdapters]
      rw [ih]
    · simp only [↓reduceIte, sumAdapters, Bool.false_eq_true, zero_smul, RModule.zero_add]
      exact ih

end TheoremP4_5

end Paper4RSI
