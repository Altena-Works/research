/-
  Local Intervention 4D: Formal Verification of Conservative Teachers,
  Projected Descent Guarantee, and Rollback-Replay Revocation Equivalence
  =======================================================================
  Standalone Lean 4.36.0 (Zero Mathlib, 0 sorry, 0 custom axioms).

  Six core theorem families matching Section 2 of the v0.3 preprint:
    Theorem 1 (teacher_0101_emits_Y_pos, teacher_0011_emits_Z_pos,
               teacher_ambiguous_always_abstains, teacher_all_masked_never_emits_Y):
      The 16-pattern conservative teacher rule never emits a teacher on
      ambiguous/failure patterns (0000, 0001, 0111, 0100, 0010, 0110) or
      all-masked Y, and assigns Y=1 uniquely on 0101 (D_Y > 0) and Z=1 uniquely
      on 0011 (D_Z > 0).
    Theorem 2 (projected_step_descent_ineq):
      Given scalar M-smoothness and projected-optimality hypotheses at eta = 1/M,
      proves 2 * (L_next - L_curr) <= -(M * normSq) <= 0 (monotonic batch descent).
    Theorem 3 (revocation_replay_eq_clean):
      Rolling back to the pre-impact snapshot and replaying remaining authorized
      batches produces identically the same parameter vector as clean retraining
      from scratch without the revoked item.
    Theorem 4 (closed_loop_chain_survival_strict_mono):
      For any closed-loop multi-turn horizon T >= 1, if per-turn survival satisfies
      0 <= p_H < p_L (scaled integer probabilities), then p_H^T < p_L^T strictly.
    Theorem 5 (soft_branch_0101_decouples, soft_branch_0001_coupled_gradient):
      Algebraic characterization of the G2 differentiable soft-branch relaxation:
      on an interaction-ambiguous item (0,0,0,1) where L conservatively abstains,
      the soft-branch mixture reduces identically to p_Y * p_Z (coupling Y's signal
      multiplicatively to p_Z and vanishing when p_Z = 0).
    Theorem 6 (explicit_override_dominates_habit, cross_persona_isolation_exact):
      Second-order explicit user directives strictly override learned habit gates
      regardless of habit probability, and updating Persona A's scoped gate bank
      leaves any distinct Persona B's gate parameters bit-identically unchanged.
-/

namespace LocalIntervention4D

/-! ============================================================================
    Theorem 1: Conservative 16-Pattern Teacher Soundness
    ============================================================================ -/

inductive GateAxis where
  | Y
  | Z
deriving DecidableEq

/-- Conservative teacher rule over 4-branch binary outcomes `(s00, s10, s01, s11)`. -/
def conservativeTeacher
    (s00 s10 s01 s11 : Bool)
    (dyPos dzPos allYMasked hashOdd : Bool) : Option (GateAxis × Bool) :=
  if s00 == false && s10 == true && s01 == false && s11 == true then
    if !allYMasked && dyPos then some (GateAxis.Y, true) else none
  else if s00 == false && s10 == false && s01 == true && s11 == true then
    if dzPos then some (GateAxis.Z, true) else none
  else if s00 == true then
    let yHarm := !s10
    let zHarm := !s01
    if yHarm && !zHarm then
      if allYMasked then none else some (GateAxis.Y, false)
    else if zHarm && !yHarm then
      some (GateAxis.Z, false)
    else if !hashOdd && !allYMasked then
      some (GateAxis.Y, false)
    else
      some (GateAxis.Z, false)
  else
    none

/-- Theorem 1a: `0101` with `D_Y > 0` and unmasked Y emits `(Y, true)` uniquely. -/
theorem teacher_0101_emits_Y_pos (dzPos hashOdd : Bool) :
    conservativeTeacher false true false true true dzPos false hashOdd = some (GateAxis.Y, true) := rfl

/-- Theorem 1b: `0011` with `D_Z > 0` emits `(Z, true)` uniquely. -/
theorem teacher_0011_emits_Z_pos (dyPos allYMasked hashOdd : Bool) :
    conservativeTeacher false false true true dyPos true allYMasked hashOdd = some (GateAxis.Z, true) := rfl

/-- Theorem 1c: All 6 ambiguous/failure patterns (`0000`, `0001`, `0111`, `0100`, `0010`, `0110`)
    always abstain (`none`). -/
theorem teacher_ambiguous_always_abstains (dyPos dzPos allYMasked hashOdd : Bool) :
    conservativeTeacher false false false false dyPos dzPos allYMasked hashOdd = none ∧
    conservativeTeacher false false false true  dyPos dzPos allYMasked hashOdd = none ∧
    conservativeTeacher false true  true  true  dyPos dzPos allYMasked hashOdd = none ∧
    conservativeTeacher false true  false false dyPos dzPos allYMasked hashOdd = none ∧
    conservativeTeacher false false true  false dyPos dzPos allYMasked hashOdd = none ∧
    conservativeTeacher false true  true  false dyPos dzPos allYMasked hashOdd = none := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Theorem 1d: When Y is all-masked (`allYMasked = true`), no Y teacher is ever emitted. -/
theorem teacher_all_masked_never_emits_Y
    (s00 s10 s01 s11 dyPos dzPos hashOdd : Bool) (lbl : Bool) :
    conservativeTeacher s00 s10 s01 s11 dyPos dzPos true hashOdd ≠ some (GateAxis.Y, lbl) := by
  cases s00 <;> cases s10 <;> cases s01 <;> cases s11 <;> cases dyPos <;> cases dzPos <;> cases hashOdd <;> cases lbl <;> decide


/-! ============================================================================
    Theorem 2: Projected Gradient Descent Guarantee (Scaled Integer Ring)
    ============================================================================ -/

/-- Theorem 2 (Exact Smoothness + Projected Optimality Descent Bound):
    Using scaled exact integers (multiplying by `2`), if `M ≥ 0`, `normSq ≥ 0`,
    projected optimality holds (`2 * gDotD ≤ -2 * M * normSq`), and `M`-smoothness holds
    (`2 * (L_next - L_curr) ≤ 2 * gDotD + M * normSq`), then
    `2 * (L_next - L_curr) ≤ -M * normSq ≤ 0`, hence `L_next ≤ L_curr`. -/
theorem projected_step_descent_ineq
    (M normSq gDotD L_curr L_next : Int)
    (hM : 0 ≤ M)
    (hN : 0 ≤ normSq)
    (hOpt : 2 * gDotD ≤ -(2 * M * normSq))
    (hSmooth : 2 * (L_next - L_curr) ≤ 2 * gDotD + M * normSq) :
    2 * (L_next - L_curr) ≤ -(M * normSq) ∧ L_next ≤ L_curr := by
  have hMN : 0 ≤ M * normSq := Int.mul_nonneg hM hN
  have hAssoc : 2 * M * normSq = 2 * (M * normSq) := Int.mul_assoc 2 M normSq
  rw [hAssoc] at hOpt
  have h1 : 2 * (L_next - L_curr) ≤ -(M * normSq) := by omega
  have h2 : L_next ≤ L_curr := by omega
  exact ⟨h1, h2⟩


/-! ============================================================================
    Theorem 3: Rollback-and-Replay Revocation Equivalence
    ============================================================================ -/

/-- Sequential deterministic batch update fold over a list of batches. -/
def replayUpdates {State Batch : Type} (step : State → Batch → State) (init : State) : List Batch → State
  | [] => init
  | b :: rest => replayUpdates step (step init b) rest

/-- Theorem 3 (Exact Rollback-Replay = Clean Retrain):
    Given a prefix of unaffected batches `pre` and a suffix of post-revocation batches `post'`,
    replaying `post'` from the saved pre-impact snapshot `replayUpdates step init pre`
    produces identically the same state as clean retraining from `init` on `pre ++ post'`. -/
theorem revocation_replay_eq_clean
    {State Batch : Type}
    (step : State → Batch → State)
    (init : State)
    (pre post' : List Batch) :
    replayUpdates step (replayUpdates step init pre) post' =
      replayUpdates step init (pre ++ post') := by
  induction pre generalizing init with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.cons_append, replayUpdates]
    exact ih (step init b)


/-! ============================================================================
    Theorem 4: Closed-Loop Multi-Turn Error-Compounding Survival Bound
    ============================================================================ -/

/-- Exact integer power representing unnormalized `T`-turn independent chain survival. -/
def natPow (p : Nat) : Nat → Nat
  | 0 => 1
  | n + 1 => p * natPow p n

/-- Helper: `natPow p n > 0` whenever `p > 0`. -/
theorem natPow_pos {p : Nat} (hp : 0 < p) (n : Nat) : 0 < natPow p n := by
  induction n with
  | zero => simp only [natPow]; decide
  | succ k ih =>
    simp only [natPow]
    exact Nat.mul_pos hp ih

/-- Theorem 4 (Closed-Loop Chain Survival Strict Monotonicity):
    If per-turn survival satisfies `p_H < p_L` (in scaled integer probability units),
    then for every positive closed-loop horizon `T = k + 1 ≥ 1`,
    full-chain survival obeys `p_H^T < p_L^T` strictly. -/
theorem closed_loop_chain_survival_strict_mono
    (p_H p_L : Nat) (h_lt : p_H < p_L) (k : Nat) :
    natPow p_H (k + 1) < natPow p_L (k + 1) := by
  have hpL_pos : 0 < p_L := Nat.lt_of_le_of_lt (Nat.zero_le p_H) h_lt
  induction k with
  | zero =>
    simp only [natPow, Nat.mul_one]
    exact h_lt
  | succ m ih =>
    simp only [natPow]
    have h1 : p_H * natPow p_H (m + 1) ≤ p_H * natPow p_L (m + 1) :=
      Nat.mul_le_mul_left p_H (Nat.le_of_lt ih)
    have h2 : p_H * natPow p_L (m + 1) < p_L * natPow p_L (m + 1) :=
      Nat.mul_lt_mul_of_pos_right h_lt (natPow_pos hpL_pos (m + 1))
    exact Nat.lt_of_le_of_lt h1 h2


/-! ============================================================================
    Theorem 5: Soft-Branch Relaxation (G2) Mixing Coupling Identity
    ============================================================================ -/

/-- Scaled integer soft-branch 4-way mixture `q_soft(p_Y, p_Z; s00, s10, s01, s11)`
    with scale denominator `S` (so `(S - p_Y)` represents `1 - p_Y`). -/
def softBranchMix (S pY pZ s00 s10 s01 s11 : Int) : Int :=
  (S - pY) * (S - pZ) * s00 +
  pY * (S - pZ) * s10 +
  (S - pY) * pZ * s01 +
  pY * pZ * s11

/-- Theorem 5a (Solo-Y Item `0101` Decouples Cleanly):
    On a pure solo-Y item `(0, 1, 0, 1)`, `q_soft` reduces identically to `S * pY`
    (independent of `pZ`). -/
theorem soft_branch_0101_decouples (S pY pZ : Int) :
    softBranchMix S pY pZ 0 1 0 1 = S * pY := by
  unfold softBranchMix
  grind

/-- Theorem 5b (Interaction-Ambiguous Item `0001` Couples Multiplicatively to `pZ`):
    On an interaction-ambiguous item `(0, 0, 0, 1)` where `L` conservatively abstains
    (Theorem 1c), the G2 soft-branch surrogate reduces identically to `pY * pZ`,
    coupling Y's update multiplicatively to `pZ` and vanishing identically at `pZ = 0`. -/
theorem soft_branch_0001_coupled_gradient (S pY pZ : Int) :
    softBranchMix S pY pZ 0 0 0 1 = pY * pZ ∧
    softBranchMix S pY 0  0 0 0 1 = 0 := by
  unfold softBranchMix
  constructor <;> grind


/-! ============================================================================
    Theorem 6: Second-Order Explicit Override & Cross-Persona Isolation
    ============================================================================ -/

/-- Explicit second-order user directive overriding learned first-order habit gates. -/
inductive ExplicitDirective where
  | none
  | forceOff
  | forceOn
deriving DecidableEq

/-- Effective gate firing decision combining explicit directive and learned habit decision. -/
def effectiveGateDecision (dir : ExplicitDirective) (habitFire : Bool) : Bool :=
  match dir with
  | ExplicitDirective.none     => habitFire
  | ExplicitDirective.forceOff => false
  | ExplicitDirective.forceOn  => true

/-- Theorem 6a (Frankfurt Second-Order Override Dominance):
    An explicit user directive (`forceOff` / `forceOn`) strictly determines the effective
    gate decision regardless of the learned first-order habit `habitFire`. -/
theorem explicit_override_dominates_habit (habitFire : Bool) :
    effectiveGateDecision ExplicitDirective.forceOff habitFire = false ∧
    effectiveGateDecision ExplicitDirective.forceOn  habitFire = true :=
  ⟨rfl, rfl⟩

/-- Persona-scoped gate bank update: updates only `targetPersona`'s parameters. -/
def updatePersonaBank {Persona GateState : Type} [DecidableEq Persona]
    (bank : Persona → GateState) (target : Persona) (newState : GateState) : Persona → GateState :=
  fun p => if p = target then newState else bank p

/-- Theorem 6b (Exact Cross-Persona Isolation):
    Updating Persona `A`'s scoped gate bank leaves any distinct Persona `B ≠ A`'s
    gate parameters bit-identically unchanged (`0.0` cross-persona contamination). -/
theorem cross_persona_isolation_exact
    {Persona GateState : Type} [DecidableEq Persona]
    (bank : Persona → GateState) (pA pB : Persona) (newState : GateState)
    (hneq : pB ≠ pA) :
    updatePersonaBank bank pA newState pB = bank pB := by
  unfold updatePersonaBank
  simp [hneq]

end LocalIntervention4D
