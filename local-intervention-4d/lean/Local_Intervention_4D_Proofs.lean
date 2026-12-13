/-
  Local Intervention 4D: Formal Verification of Conservative Teachers,
  Projected Descent Guarantee, and Rollback-Replay Revocation Equivalence
  =======================================================================
  Standalone Lean 4.36.0 (Zero Mathlib, 0 sorry, 0 custom axioms).

  Three core theorem families matching Section 2 of the preprint:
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
-/

namespace LocalIntervention4D

/-! ============================================================================
    Theorem 1: Conservative 16-Pattern Teacher Soundness
    ============================================================================ -/

inductive GateAxis where
  | Y
  | Z
deriving DecidableEq

/-- §3 conservative teacher rule over 4-branch binary outcomes `(s00, s10, s01, s11)`. -/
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

end LocalIntervention4D
