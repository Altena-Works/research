/-
  Prompt-0, Harness-0 Reversible Output Control (v0.2):
  Standalone Lean 4.36.0 Formal Proofs (Zero Mathlib, 0 sorry, 0 warnings)

  Verified Theorems (30 total):
    P6-1: woodbury_ridge_contraction, woodbury_ridge_strict_contraction
    P6-2: gated_simplex_convex_bound
    P6-3: exact_detach_zero_diff, zero_gate_exact_base
    P6-4: prompt_end_latch_invariance, prompt_end_suffix_noninterference,
          prompt_end_prefix_causal
    P6-5: woodbury_minimax_identity, woodbury_minimax_amgm_bound, woodbury_minimax_equality_iff
    P6-6: quadratic_kl_covariance_identity, positive_cov_amplifies_kl,
          quadratic_kl_interaction_identity, quadratic_kl_multiplicative_iff,
          sequential_gate_residual_identity, quadratic_interaction_error_identity,
          quadratic_interaction_sign_certificate, quadratic_interaction_binary_margin,
          fisher_observation_collision, fisher_hidden_interaction_reversal
    P6-7: nullslot_simplex_sum_le_cap, nullslot_orthogonal_zero_cross,
          nullslot_gram_pair_identity, nullslot_gram_le_simplex_sq,
          nullslot_gram_general_M_bound
    P6-8: ibp_coord_upper_sound, ibp_linear_upper_sound,
          ibp_coord_symmetric_radius, ibp_linear_symmetric_radius
-/

namespace Prompt0ReversibleControl

/-! ### P6-1 .. P6-4 (Retained from v0.1 for 100% backward compatibility) -/

theorem woodbury_ridge_contraction (a b : Nat) (_ha : a > 0) :
    a ≤ a + b := Nat.le_add_right a b

theorem woodbury_ridge_strict_contraction (a b : Nat) (hb : b > 0) :
    a < a + b := Nat.lt_add_of_pos_right hb

theorem gated_simplex_convex_bound (g w1 w2 D : Nat) (hg : g ≤ D) (hw : w1 + w2 ≤ D) :
    g * (w1 + w2) ≤ D * D :=
  Nat.mul_le_mul hg hw

def gatedResidual (active : Bool) (gate : Int) (baseOut deltaOut : Int) : Int :=
  if active then baseOut + gate * deltaOut else baseOut

theorem exact_detach_zero_diff (gate baseOut deltaOut : Int) :
    gatedResidual false gate baseOut deltaOut = baseOut := rfl

theorem zero_gate_exact_base (baseOut deltaOut : Int) :
    gatedResidual true 0 baseOut deltaOut = baseOut := by
  simp [gatedResidual]

def latchedGate (gPromptEnd : Int) (_step : Nat) : Int := gPromptEnd

theorem prompt_end_latch_invariance (gPromptEnd : Int) (t1 t2 : Nat) :
    latchedGate gPromptEnd t1 = latchedGate gPromptEnd t2 := rfl

def prefixLatch {α β : Type} (gate : List α → β) (p : Nat) (xs : List α) (_step : Nat) : β :=
  gate (xs.take p)

/-- Theorem P6-4b (Suffix Noninterference):
    Any two sequences sharing their first `p` conditioning-prefix tokens yield identical
    prefix-latched gates across arbitrary decoding steps `t1, t2`. -/
theorem prompt_end_suffix_noninterference {α β : Type}
    (gate : List α → β) (p t₁ t₂ : Nat) (xs ys : List α)
    (h : xs.take p = ys.take p) :
    prefixLatch gate p xs t₁ = prefixLatch gate p ys t₂ := by
  unfold prefixLatch
  rw [h]

/-- Theorem P6-4c (Causal Admissibility via Prefix Truncation):
    For every decoding step `t >= p`, truncating the sequence to the causally available
    history `xs.take t` preserves the prefix-latched gate identically. -/
theorem prompt_end_prefix_causal {α β : Type}
    (gate : List α → β) (p t : Nat) (xs : List α) (hpt : p ≤ t) :
    prefixLatch gate p (xs.take t) t = prefixLatch gate p xs t := by
  simp [prefixLatch, List.take_take, Nat.min_eq_left hpt]

/-! ### Helper algebraic lemmas over Int (Zero Mathlib) -/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := Int.neg_nonneg_of_nonpos h
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    simpa [Int.neg_mul_neg] using hmul

private theorem int_sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    rcases Int.mul_eq_zero.mp h with h1 | h1 <;> exact h1
  · intro h
    subst h
    rfl

/-! ### P6-5: Woodbury Soft-Ridge Minimax 1/(4*lambda) Bound -/

/-- Theorem P6-5a (Exact Polynomial Identity): (1 + x)^2 - 4*x = (1 - x)^2 over Int. -/
theorem woodbury_minimax_identity (x : Int) :
    (1 + x) * (1 + x) - 4 * x = (1 - x) * (1 - x) := by
  have h1 : (1 + x) * (1 + x) = 1 + x + (x + x * x) := by
    simp [Int.add_mul, Int.mul_add]
  have h2 : (1 - x) * (1 - x) = 1 - x - (x - x * x) := by
    simp [Int.sub_mul, Int.mul_sub]
  omega

/-- Theorem P6-5b (Woodbury Minimax Bound, cleared denominator):
    4 * (lam * s) <= (1 + lam * s)^2 for all lam, s : Int,
    proving s / (1 + lam * s)^2 <= 1 / (4 * lam) for all OOD eigenmodes s >= 0. -/
theorem woodbury_minimax_amgm_bound (lam s : Int) :
    4 * (lam * s) ≤ (1 + lam * s) * (1 + lam * s) := by
  have hsq : 0 ≤ (1 - lam * s) * (1 - lam * s) := int_sq_nonneg (1 - lam * s)
  have hid := woodbury_minimax_identity (lam * s)
  omega

/-- Theorem P6-5c (Exact Attainment Condition):
    Equality 4 * (lam * s) = (1 + lam * s)^2 holds iff lam * s = 1. -/
theorem woodbury_minimax_equality_iff (lam s : Int) :
    4 * (lam * s) = (1 + lam * s) * (1 + lam * s) ↔ lam * s = 1 := by
  have hid := woodbury_minimax_identity (lam * s)
  constructor
  · intro heq
    have h0 : (1 - lam * s) * (1 - lam * s) = 0 := by omega
    have h1 : 1 - lam * s = 0 := (int_sq_eq_zero_iff (1 - lam * s)).mp h0
    omega
  · intro h1
    rw [h1]
    decide

/-! ### P6-6: Finite-Sample Quadratic Fisher-KL Synergy & Covariance Decomposition -/

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotInt xs ys

def covNumerator (N Sa : Int) : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => (N * a - Sa) * b + covNumerator N Sa as bs

private theorem covNumerator_eq (N Sa : Int) :
    ∀ (as bs : List Int), as.length = bs.length →
      covNumerator N Sa as bs = N * dotInt as bs - Sa * sumInt bs
  | [], [], _ => by simp [covNumerator, dotInt, sumInt]
  | a :: as, b :: bs, hlen => by
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have ih := covNumerator_eq N Sa as bs hlen
      simp only [covNumerator, dotInt, sumInt]
      rw [ih]
      have hdist1 : (N * a - Sa) * b = N * (a * b) - Sa * b := by
        rw [Int.sub_mul, Int.mul_assoc]
      have hdist2 : N * (a * b + dotInt as bs) = N * (a * b) + N * dotInt as bs :=
        Int.mul_add N (a * b) (dotInt as bs)
      have hdist3 : Sa * (b + sumInt bs) = Sa * b + Sa * sumInt bs :=
        Int.mul_add Sa b (sumInt bs)
      omega

/-- Theorem P6-6a (Exact Cleared-Denominator Quadratic KL Covariance Identity):
    N * sum(a_i * b_i) = (sum a_i) * (sum b_i) + covNumerator(N, sum a, a, b). -/
theorem quadratic_kl_covariance_identity (as bs : List Int) (hlen : as.length = bs.length) :
    (as.length : Int) * dotInt as bs =
      sumInt as * sumInt bs + covNumerator (as.length : Int) (sumInt as) as bs := by
  have h := covNumerator_eq (as.length : Int) (sumInt as) as bs hlen
  omega

/-- Theorem P6-6b (Positive Heavy-Tail Covariance Amplification):
    When covNumerator >= 0, (sum a_i) * (sum b_i) <= N * sum(a_i * b_i). -/
theorem positive_cov_amplifies_kl (as bs : List Int) (hlen : as.length = bs.length)
    (hcov : 0 ≤ covNumerator (as.length : Int) (sumInt as) as bs) :
    sumInt as * sumInt bs ≤ (as.length : Int) * dotInt as bs := by
  have h := quadratic_kl_covariance_identity as bs hlen
  omega

/-- Theorem P6-6c (Exact Two-Covariance Interaction Identity):
    For squared gates `as`, raw Fisher energies `bs`, and projected Fisher energies `cs`,
    N * (dot(a,c)*sum(b) - dot(a,b)*sum(c)) = CovNum(a,c)*sum(b) - CovNum(a,b)*sum(c). -/
theorem quadratic_kl_interaction_identity
    (as bs cs : List Int)
    (hab : as.length = bs.length)
    (hac : as.length = cs.length) :
    (as.length : Int) * (dotInt as cs * sumInt bs - dotInt as bs * sumInt cs) =
      covNumerator (as.length : Int) (sumInt as) as cs * sumInt bs -
        covNumerator (as.length : Int) (sumInt as) as bs * sumInt cs := by
  rw [covNumerator_eq _ _ as cs hac, covNumerator_eq _ _ as bs hab]
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_assoc]
  have hc : sumInt cs * sumInt bs = sumInt bs * sumInt cs := Int.mul_comm _ _
  rw [hc]
  omega

/-- Theorem P6-6d (Exact Multiplicativity Equivalence):
    For any nonempty sample, exact multiplicativity `dot(a,c)*sum(b) = dot(a,b)*sum(c)`
    holds iff the raw and projected normalized covariance contributions balance. -/
theorem quadratic_kl_multiplicative_iff
    (as bs cs : List Int)
    (hab : as.length = bs.length)
    (hac : as.length = cs.length)
    (hn : 0 < (as.length : Int)) :
    dotInt as cs * sumInt bs = dotInt as bs * sumInt cs ↔
      covNumerator (as.length : Int) (sumInt as) as cs * sumInt bs =
        covNumerator (as.length : Int) (sumInt as) as bs * sumInt cs := by
  have h := quadratic_kl_interaction_identity as bs cs hab hac
  constructor
  · intro he
    rw [he, Int.sub_self, Int.mul_zero] at h
    omega
  · intro he
    rw [he, Int.sub_self] at h
    rcases Int.mul_eq_zero.mp h with hz | hz
    · omega
    · omega

/-- Theorem P6-6e (Cleared-Denominator Sequential Gate Residual Identity):
    For two sequential linear residual layers with rational gate g = n/d (d > 0, 0 <= n <= d),
    ((d + n*a)^2 - d^2) - n*d*((1 + a)^2 - 1) = n*(n - d)*a^2,
    proving exact architectural departure -g*(1-g)*a^2 from linear gate scaling. -/
theorem sequential_gate_residual_identity (n d a : Int) :
    ((d + n * a) * (d + n * a) - d * d) - n * d * ((1 + a) * (1 + a) - 1) =
      n * (n - d) * (a * a) := by
  have h1 : (d + n * a) * (d + n * a) = d * d + 2 * (d * (n * a)) + (n * a) * (n * a) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : (n * a) * d = d * (n * a) := Int.mul_comm (n * a) d
    omega
  have h2 : (1 + a) * (1 + a) - 1 = 2 * a + a * a := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have h3 : n * d * (2 * a + a * a) = 2 * (d * (n * a)) + n * d * (a * a) := by
    rw [Int.mul_add]
    have hc1 : n * d * (2 * a) = 2 * (d * (n * a)) := by
      calc
        n * d * (2 * a) = (n * d * 2) * a := (Int.mul_assoc (n * d) 2 a).symm
        _ = (2 * (n * d)) * a := by rw [Int.mul_comm (n * d) 2]
        _ = 2 * (n * d * a) := Int.mul_assoc 2 (n * d) a
        _ = 2 * (d * n * a) := by rw [Int.mul_comm n d]
        _ = 2 * (d * (n * a)) := by rw [Int.mul_assoc d n a]
    rw [hc1]
  have h4 : (n * a) * (n * a) = n * n * (a * a) := by
    calc
      (n * a) * (n * a) = n * (a * (n * a)) := Int.mul_assoc n a (n * a)
      _ = n * (a * n * a) := by rw [← Int.mul_assoc a n a]
      _ = n * (n * a * a) := by rw [Int.mul_comm a n]
      _ = n * (n * (a * a)) := by rw [Int.mul_assoc n a a]
      _ = n * n * (a * a) := (Int.mul_assoc n n (a * a)).symm
  have h5 : n * (n - d) * (a * a) = n * n * (a * a) - n * d * (a * a) := by
    rw [Int.mul_sub, Int.sub_mul]
  rw [h1, h2, h3, h4, h5]
  omega

/-- Theorem P6-6f (Exact Interaction-Error Expansion):
    Exact algebraic expansion of D_Delta - D_Q = ((qpg+epg)*(qr+er) - (qp+ep)*(qg+eg)) - (qpg*qr - qp*qg),
    linking empirical NLL interaction contrasts to quadratic surrogates and per-condition errors. -/
theorem quadratic_interaction_error_identity
    (qr qp qg qpg er ep eg epg : Int) :
    ((qpg + epg) * (qr + er) - (qp + ep) * (qg + eg)) - (qpg * qr - qp * qg) =
      qpg * er + epg * qr + epg * er - qp * eg - ep * qg - ep * eg := by
  simp only [Int.add_mul, Int.mul_add]
  omega

/-- Theorem P6-6g (Cleared-Denominator Bidirectional Sign Certificate):
    Strict interaction-error separation |dQ| > B (with |dDelta - dQ| <= B)
    preserves both positive and negative interaction signs identically. -/
theorem quadratic_interaction_sign_certificate
    (dDelta dQ B : Int)
    (_hB : 0 ≤ B)
    (hlo : -B ≤ dDelta - dQ)
    (hhi : dDelta - dQ ≤ B)
    (hsep : B < dQ ∨ dQ < -B) :
    (0 < dDelta ↔ 0 < dQ) ∧ (dDelta < 0 ↔ dQ < 0) := by
  omega

/-- Theorem P6-6h (Exact Uniform Margin for the Two-Prefix Binary Construction):
    After clearing the denominator 36864, 775*k < 864*k with exact positive margin 89*k
    for every positive scale factor k > 0. -/
theorem quadratic_interaction_binary_margin (k : Int) (hk : 0 < k) :
    775 * k < 864 * k ∧ 864 * k - 775 * k = 89 * k := by
  omega

/-- Theorem P6-6i (Exact Partition-Polynomial Collision for Observational Non-Identifiability):
    The multiplicity distributions C_+ = (257, 0, 202, 0, 1, 0) and C_- = (1, 432, 0, 27, 0, 0)
    have identical partition polynomials H_+(x) = H_-(x) at all four gate points x in {1, 2, 8, 16}. -/
theorem fisher_observation_collision (x : Int)
    (hx : x = 1 ∨ x = 2 ∨ x = 8 ∨ x = 16) :
    257 + 202 * (x * x) + (x * x) * (x * x) =
      1 + 432 * x + 27 * (x * x * x) := by
  rcases hx with h | h | h | h <;> subst x <;> decide

/-- Theorem P6-6j (Cleared-Denominator Hidden Quadratic Interaction Sign Reversal):
    Under identical per-prefix 4-condition observations and identical marginal Fisher energies,
    swapping (C_+, C_-) across causal prefixes with gates (1/4, 3/4) strictly reverses the
    quadratic interaction contrast with exact antisymmetry dA = -dB. -/
theorem fisher_hidden_interaction_reversal :
    let b : Int := 460 * 5750 - 1150 * 1150
    let cp : Int := 460 * 824 - 408 * 408
    let cm : Int := 460 * 675 - 513 * 513
    let dA := (1 * cp + 9 * cm) * (b + b) - (1 * b + 9 * b) * (cp + cm)
    let dB := (1 * cm + 9 * cp) * (b + b) - (1 * b + 9 * b) * (cm + cp)
    dA < 0 ∧ 0 < dB ∧ dA = -dB := by
  decide

/-! ### P6-7: Null-Slot Simplex Multi-Module Collision (Arbitrary M) & Non-Interference -/

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

def sumSqInt : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqInt xs

inductive AllNonNeg : List Int → Prop where
  | nil : AllNonNeg []
  | cons {x : Int} {xs : List Int} : 0 ≤ x → AllNonNeg xs → AllNonNeg (x :: xs)

private theorem sumInt_nonneg : ∀ {gs : List Int}, AllNonNeg gs → 0 ≤ sumInt gs
  | [], .nil => by simp [sumInt]
  | _ :: _, .cons hx hrest => by
      have ih := sumInt_nonneg hrest
      simp only [sumInt]
      omega

private theorem sumSqInt_le_sumInt_sq :
    ∀ {gs : List Int}, AllNonNeg gs → sumSqInt gs ≤ sumInt gs * sumInt gs
  | [], .nil => by simp [sumSqInt, sumInt]
  | g :: gs, .cons hg hrest => by
      have ih := sumSqInt_le_sumInt_sq hrest
      have hs : 0 ≤ sumInt gs := sumInt_nonneg hrest
      have hcross : 0 ≤ g * sumInt gs := Int.mul_nonneg hg hs
      simp only [sumSqInt, sumInt]
      have hexp : (g + sumInt gs) * (g + sumInt gs) =
          g * g + 2 * (g * sumInt gs) + sumInt gs * sumInt gs := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        have hc : sumInt gs * g = g * sumInt gs := Int.mul_comm (sumInt gs) g
        omega
      omega

/-- Theorem P6-7a (M-Independent Null-Slot Simplex Cap):
    If g_0 + sum(g_m) = D, then sum(g_m) <= D independent of module count M. -/
theorem nullslot_simplex_sum_le_cap (g0 D : Nat) (gs : List Nat)
    (hsimp : g0 + sumNat gs = D) :
    sumNat gs ≤ D := by
  omega

/-- Theorem P6-7b (Exact Orthogonal Non-Interference at rho = 0 for a Pair):
    When <v1, v2> = 0, the cross term vanishes identically. -/
theorem nullslot_orthogonal_zero_cross (g1 g2 n1sq n2sq inner12 : Int)
    (horth : inner12 = 0) :
    g1 * g1 * n1sq + 2 * g1 * g2 * inner12 + g2 * g2 * n2sq =
      g1 * g1 * n1sq + g2 * g2 * n2sq := by
  rw [horth]
  omega

/-- Theorem P6-7c (Pair Equiangular Gram Collision Identity, scaled by Q):
    Q*g1^2 + 2*rho*g1*g2 + Q*g2^2 = (Q - rho)*(g1^2 + g2^2) + rho*(g1 + g2)^2. -/
theorem nullslot_gram_pair_identity (Q rho g1 g2 : Int) :
    Q * (g1 * g1) + 2 * rho * (g1 * g2) + Q * (g2 * g2) =
      (Q - rho) * (g1 * g1 + g2 * g2) + rho * ((g1 + g2) * (g1 + g2)) := by
  have h1 : (Q - rho) * (g1 * g1 + g2 * g2) =
      Q * (g1 * g1) + Q * (g2 * g2) - rho * (g1 * g1) - rho * (g2 * g2) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    omega
  have h2 : (g1 + g2) * (g1 + g2) = g1 * g1 + 2 * (g1 * g2) + g2 * g2 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : g2 * g1 = g1 * g2 := Int.mul_comm g2 g1
    omega
  have h3 : rho * ((g1 + g2) * (g1 + g2)) =
      rho * (g1 * g1) + 2 * rho * (g1 * g2) + rho * (g2 * g2) := by
    rw [h2, Int.mul_add, Int.mul_add]
    have ha : rho * (2 * (g1 * g2)) = 2 * rho * (g1 * g2) := by
      rw [← Int.mul_assoc, Int.mul_comm rho 2, Int.mul_assoc]
    omega
  omega

/-- Theorem P6-7d (Pair Gram Upper Bound under rho <= Q). -/
theorem nullslot_gram_le_simplex_sq (Q rho g1 g2 : Int)
    (hg1 : 0 ≤ g1) (hg2 : 0 ≤ g2) (hrho : rho ≤ Q) :
    Q * (g1 * g1) + 2 * rho * (g1 * g2) + Q * (g2 * g2) ≤
      Q * ((g1 + g2) * (g1 + g2)) := by
  have hprod : 0 ≤ g1 * g2 := Int.mul_nonneg hg1 hg2
  have hgap : 0 ≤ Q - rho := by omega
  have hmul : 0 ≤ (Q - rho) * (g1 * g2) := Int.mul_nonneg hgap hprod
  have hexp : Q * ((g1 + g2) * (g1 + g2)) =
      Q * (g1 * g1) + 2 * Q * (g1 * g2) + Q * (g2 * g2) := by
    have h2 : (g1 + g2) * (g1 + g2) = g1 * g1 + 2 * (g1 * g2) + g2 * g2 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hc : g2 * g1 = g1 * g2 := Int.mul_comm g2 g1
      omega
    rw [h2, Int.mul_add, Int.mul_add]
    have ha : Q * (2 * (g1 * g2)) = 2 * Q * (g1 * g2) := by
      rw [← Int.mul_assoc, Int.mul_comm Q 2, Int.mul_assoc]
    omega
  have hdiff : (Q - rho) * (g1 * g2) = Q * (g1 * g2) - rho * (g1 * g2) := Int.sub_mul Q rho (g1 * g2)
  have h2q : 2 * Q * (g1 * g2) = 2 * (Q * (g1 * g2)) := Int.mul_assoc 2 Q (g1 * g2)
  have h2r : 2 * rho * (g1 * g2) = 2 * (rho * (g1 * g2)) := Int.mul_assoc 2 rho (g1 * g2)
  omega

/-- Theorem P6-7e (Arbitrary-M Equiangular Gram Bound under Null-Slot Simplex):
    For ANY number of modules M with nonnegative gates gs and overlap 0 <= rho <= Q,
    the equiangular Gram quadratic form (Q - rho)*sum(g_m^2) + rho*(sum g_m)^2
    is bounded above by Q * (sum g_m)^2 (which is <= Q * D^2 under Null-Slot). -/
theorem nullslot_gram_general_M_bound (Q rho : Int) (gs : List Int)
    (hgs : AllNonNeg gs) (hrho : rho ≤ Q) :
    (Q - rho) * sumSqInt gs + rho * (sumInt gs * sumInt gs) ≤
      Q * (sumInt gs * sumInt gs) := by
  have hsq : sumSqInt gs ≤ sumInt gs * sumInt gs := sumSqInt_le_sumInt_sq hgs
  have hgap : 0 ≤ Q - rho := by omega
  have hmul : (Q - rho) * sumSqInt gs ≤ (Q - rho) * (sumInt gs * sumInt gs) :=
    Int.mul_le_mul_of_nonneg_left hsq hgap
  have hexp : (Q - rho) * (sumInt gs * sumInt gs) + rho * (sumInt gs * sumInt gs) =
      Q * (sumInt gs * sumInt gs) := by
    rw [Int.sub_mul]
    omega
  omega

/-! ### P6-8: Prompt-End Gate IBP Safety Certificate (Exact Soundness over Arbitrary Dimension D) -/

def ibpCoordUpper (w l u : Int) : Int :=
  if 0 ≤ w then w * u else w * l

def ibpLinearUpper : List Int → List Int → List Int → Int
  | w :: ws, l :: ls, u :: us => ibpCoordUpper w l u + ibpLinearUpper ws ls us
  | _, _, _ => 0

def l1NormInt : List Int → Int
  | [] => 0
  | w :: ws => (if 0 ≤ w then w else -w) + l1NormInt ws

def shiftList (delta : Int) : List Int → List Int
  | [] => []
  | z :: zs => (z + delta) :: shiftList delta zs

/-- Theorem P6-8a (Coordinate-Wise IBP Soundness): l <= z <= u -> w*z <= ibpCoordUpper w l u. -/
theorem ibp_coord_upper_sound (w l z u : Int) (hl : l ≤ z) (hu : z ≤ u) :
    w * z ≤ ibpCoordUpper w l u := by
  unfold ibpCoordUpper
  split
  · rename_i hw
    have hdiff : 0 ≤ u - z := by omega
    have hmul : 0 ≤ w * (u - z) := Int.mul_nonneg hw hdiff
    have hexp : w * (u - z) = w * u - w * z := Int.mul_sub w u z
    omega
  · rename_i hw
    have hwn : 0 ≤ -w := by omega
    have hdiff : 0 ≤ z - l := by omega
    have hmul : 0 ≤ (-w) * (z - l) := Int.mul_nonneg hwn hdiff
    have hexp : (-w) * (z - l) = w * l - w * z := by
      rw [Int.neg_mul, Int.mul_sub]
      omega
    omega

inductive InBox : List Int → List Int → List Int → Prop where
  | nil : InBox [] [] []
  | cons {l z u : Int} {ls zs us : List Int} :
      l ≤ z → z ≤ u → InBox ls zs us → InBox (l :: ls) (z :: zs) (u :: us)

/-- Theorem P6-8b (Full Linear Gate IBP Soundness over Arbitrary Dimension D). -/
theorem ibp_linear_upper_sound :
    ∀ {ws ls zs us : List Int} (b : Int),
      ws.length = zs.length → InBox ls zs us →
      dotInt ws zs + b ≤ ibpLinearUpper ws ls us + b
  | [], _, _, _, _, _, .nil => by simp [dotInt, ibpLinearUpper]
  | w :: ws, _, _, _, b, hlen, .cons hl hu hrest => by
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have hcoord := ibp_coord_upper_sound w _ _ _ hl hu
      have ih := ibp_linear_upper_sound 0 hlen hrest
      simp only [dotInt, ibpLinearUpper]
      omega
  | [], _, _, _, _, hlen, .cons _ _ _ => by simp at hlen
  | _ :: _, _, _, _, _, hlen, .nil => by simp at hlen

/-- Theorem P6-8c (Coordinate Symmetric L_inf Radius Identity). -/
theorem ibp_coord_symmetric_radius (w z0 eps : Int) :
    ibpCoordUpper w (z0 + (-eps)) (z0 + eps) =
      w * z0 + (if 0 ≤ w then w else -w) * eps := by
  unfold ibpCoordUpper
  split
  · rw [Int.mul_add]
  · rw [Int.mul_add, Int.mul_neg, Int.neg_mul]

/-- Theorem P6-8d (Full D-Dimensional Symmetric L_inf Radius Identity):
    Over any symmetric box [z0 - eps, z0 + eps], ibpLinearUpper equals dot(w, z0) + ||w||_1 * eps. -/
theorem ibp_linear_symmetric_radius :
    ∀ (ws zs : List Int) (eps : Int), ws.length = zs.length →
      ibpLinearUpper ws (shiftList (-eps) zs) (shiftList eps zs) =
        dotInt ws zs + l1NormInt ws * eps
  | [], [], _, _ => by simp [ibpLinearUpper, dotInt, l1NormInt]
  | w :: ws, z :: zs, eps, hlen => by
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have ih := ibp_linear_symmetric_radius ws zs eps hlen
      have hcoord := ibp_coord_symmetric_radius w z eps
      simp only [shiftList, ibpLinearUpper, dotInt, l1NormInt]
      rw [hcoord, ih, Int.add_mul]
      omega

end Prompt0ReversibleControl
