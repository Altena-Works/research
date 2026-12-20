/-
  The Hockey-Stick Obstruction and Block-Triangular Monoid Lifting
  for Exact Multi-Layer Context Excision in Deep Linear-Recurrent Models (v0.1):
  Standalone Lean 4.36.0 Formal Proofs (Zero Mathlib, 0 sorry, 0 warnings)

  Verified Theorems (48 total):
    E1 (Decay Cancellation along Suffix):
      1. pow_decay_cancellation
    E2 (Cascade Recurrence, Physical-Replay Bridge, Exact Finite-Horizon Hockey-Stick, Mixed-Source Envelope & Wavefront Mode):
      2. choose_zero_right
      3. choose_succ_succ
      4. cascadeCoeff_eq_binom
      5. hockey_stick_identity
      6. hockey_stick_prefix_exact
      7. choose_mono_left
      8. hockey_stick_tail_exact
      9. hockey_stick_endpoint_zero
     10. hockey_stick_endpoint_full
     11. hockey_stick_removal_lower_bound
     12. hockey_stick_removal_upper_bound
     13. hockey_stick_halving_necessary
     14. cascade_source_superposition
     15. cascade_mixed_tail_exact
     16. hockey_stick_depth_antitone
     17. hockey_stick_mixture_lower_bound
     18. hockey_stick_mixture_upper_bound
     19. hockey_stick_mixture_extremizers
     20. erlang_mode_ratio_iff
     21. erlang_rightmost_mode
     22. scaledCascade_source_superposition
     23. scaledReplay_tail_exact
     24. scaledReplay_sourcewise_exact
     25. scaledReplay_mixture_envelope
    E3 (Block Lower-Triangular Multi-Layer Semidirect Monoid & Certified Executable Padded-Tree Excision):
     26. blockTri2_mul_assoc
     27. blockTri2_id_mul
     28. blockTri2_mul_id
     29. affineTri2_comp_assoc
     30. affineTri2_comp_id_left
     31. affineTri2_comp_id_right
     32. affineTri2_eval_comp
     33. affineTri2_excision_exact_eq_counterfactual
     34. local_window_boundary_isolation
     35. lowerCausal_id
     36. lowerCausal_comp
     37. rollout_append
     38. localStem_suffix_shift
     39. arbitrarySpan_excision_exact
     40. canonicalCover_composition_bound
     41. paddedTree_node_correct
     42. paddedTree_query_exact
     43. paddedTree_query_cover_count
     44. paddedTree_suffix_identity
     45. paddedTree_lowerCausal
     46. orderedFold_composition_count
     47. paddedTree_excision_exact
     48. paddedTree_excision_cost
-/

namespace ErlangMultilayerExcision

/-! ### E1: Exact Decay Cancellation along the Suffix (gamma^u * gamma^(S - u) = gamma^S) -/

def intPow (g : Int) : Nat → Int
  | 0 => 1
  | n + 1 => g * intPow g n

private theorem intPow_add (g : Int) : ∀ (a b : Nat), intPow g (a + b) = intPow g a * intPow g b
  | 0, b => by simp [intPow]
  | a + 1, b => by
      have h1 : (a + 1) + b = (a + b) + 1 := by omega
      rw [h1]
      simp only [intPow, intPow_add g a b, Int.mul_assoc]

/-- Theorem E1 (Exact Decay Cancellation Law):
    For any decay factor g and step u <= S, forcing decay g^u times tail propagation g^(S - u)
    equals g^S identically—independent of the replay step u. -/
theorem pow_decay_cancellation (g : Int) (u S : Nat) (hu : u ≤ S) :
    intPow g u * intPow g (S - u) = intPow g S := by
  rw [← intPow_add g u (S - u)]
  have hsum : u + (S - u) = S := by omega
  rw [hsum]

/-! ### E2: Cascade Recurrence, Exact Finite-Horizon Hockey-Stick Identity & Non-Asymptotic Bounds -/

def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem choose_zero_right (n : Nat) : binom n 0 = 1 := by
  cases n <;> rfl

theorem choose_succ_succ (n k : Nat) : binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl

private theorem binom_eq_zero_of_lt : ∀ (n m : Nat), n < m → binom n m = 0
  | 0, 0, h => by omega
  | 0, _ + 1, _ => rfl
  | n + 1, 0, h => by omega
  | n + 1, m + 1, h => by
      simp only [binom]
      have h1 : binom n m = 0 := binom_eq_zero_of_lt n m (by omega)
      have h2 : binom n (m + 1) = 0 := binom_eq_zero_of_lt n (m + 1) (by omega)
      omega

private theorem binom_self : ∀ k : Nat, binom k k = 1
  | 0 => rfl
  | k + 1 => by
      simp only [binom, binom_self k, binom_eq_zero_of_lt k (k + 1) (by omega)]

/-- Direct recurrence for the decay-stripped forcing coefficient at depth (d + 1) and step u:
    cascadeCoeff 0 u = 1 (Layer 1 impulse),
    cascadeCoeff (d + 1) 0 = 1,
    cascadeCoeff (d + 1) (u + 1) = cascadeCoeff (d + 1) u + cascadeCoeff d (u + 1). -/
def cascadeCoeff : Nat → Nat → Nat
  | 0, _ => 1
  | _ + 1, 0 => 1
  | d + 1, u + 1 => cascadeCoeff (d + 1) u + cascadeCoeff d (u + 1)

/-- Theorem E2-0 (Recurrence-to-Pascal Identity):
    The multi-layer cascade recurrence equals binom(u + d, d) exactly for all depths d and steps u. -/
theorem cascadeCoeff_eq_binom : ∀ (d u : Nat), cascadeCoeff d u = binom (u + d) d
  | 0, u => by
      simp [cascadeCoeff, choose_zero_right]
  | d + 1, 0 => by
      simp [cascadeCoeff, binom_self]
  | d + 1, u + 1 => by
      simp only [cascadeCoeff, cascadeCoeff_eq_binom (d + 1) u, cascadeCoeff_eq_binom d (u + 1)]
      have h1 : u + 1 + (d + 1) = (u + d + 1) + 1 := by omega
      have h2 : u + (d + 1) = u + d + 1 := by omega
      have h3 : u + 1 + d = u + d + 1 := by omega
      rw [h1, h2, h3, choose_succ_succ (u + d + 1) d]
      omega

/-- Inclusive sum Sum_{u=0}^{H} binom(u + k, k). -/
def pascalSum (k : Nat) : Nat → Nat
  | 0 => binom k k
  | h + 1 => pascalSum k h + binom (h + 1 + k) k

/-- Theorem E2a (Inclusive Hockey-Stick Identity):
    For all H, k : Nat, Sum_{u=0}^{H} binom(u + k, k) = binom(H + k + 1, k + 1). -/
theorem hockey_stick_identity (k : Nat) :
    ∀ H : Nat, pascalSum k H = binom (H + k + 1) (k + 1)
  | 0 => by
      simp only [pascalSum, Nat.zero_add, binom_self k]
      rw [binom_self (k + 1)]
  | h + 1 => by
      simp only [pascalSum, hockey_stick_identity k h]
      have hidx : h + 1 + k + 1 = (h + k + 1) + 1 := by omega
      have hidx2 : h + 1 + k = h + k + 1 := by omega
      rw [hidx, hidx2, choose_succ_succ (h + k + 1) k]
      omega

/-- Exact count-indexed prefix sum over the first n suffix tokens:
    prefixPascalSum k n = Sum_{u=0}^{n-1} binom(u + k, k) (equals 0 when n = 0). -/
def prefixPascalSum (k : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixPascalSum k n + binom (n + k) k

/-- Theorem E2b (Count-Indexed Exact Hockey-Stick Identity):
    For ALL n, k : Nat (including n = 0), Sum_{u=0}^{n-1} binom(u + k, k) = binom(n + k, k + 1). -/
theorem hockey_stick_prefix_exact (k : Nat) :
    ∀ n : Nat, prefixPascalSum k n = binom (n + k) (k + 1)
  | 0 => by
      simp only [prefixPascalSum, Nat.zero_add]
      exact (binom_eq_zero_of_lt k (k + 1) (by omega)).symm
  | n + 1 => by
      simp only [prefixPascalSum, hockey_stick_prefix_exact k n]
      have hidx : n + 1 + k = (n + k) + 1 := by omega
      rw [hidx, choose_succ_succ (n + k) k]
      omega

theorem choose_mono_left (k : Nat) : ∀ {a b : Nat}, a ≤ b → binom a k ≤ binom b k := by
  intro a b hab
  induction b with
  | zero =>
      have ha : a = 0 := by omega
      subst ha; exact Nat.le_refl _
  | succ b' ih =>
      by_cases h : a ≤ b'
      · have h1 := ih h
        cases k with
        | zero => simp [choose_zero_right]
        | succ k' =>
            simp only [binom]
            omega
      · have ha : a = b' + 1 := by omega
        subst ha; exact Nat.le_refl _

/-- Exact count-indexed surviving forcing tail over an S-token suffix {0, ..., S-1}
    after cleanly replaying the first H tokens {0, ..., H-1}:
    suffixTailSum k H S = Sum_{u=H}^{S-1} binom(u + k, k). -/
def suffixTailSum (k H : Nat) : Nat → Nat
  | 0 => 0
  | s + 1 =>
      if H ≤ s then suffixTailSum k H s + binom (s + k) k else 0

private theorem prefixPascalSum_split (k H : Nat) :
    ∀ S : Nat, H ≤ S → prefixPascalSum k S = prefixPascalSum k H + suffixTailSum k H S := by
  intro S hHS
  induction S with
  | zero =>
      have hH : H = 0 := by omega
      subst hH; simp [suffixTailSum]
  | succ s ih =>
      by_cases h : H ≤ s
      · have ihs := ih h
        simp [prefixPascalSum, suffixTailSum, h]
        omega
      · have hEq : H = s + 1 := by omega
        subst hEq
        have hnot : ¬(s + 1 ≤ s) := by omega
        simp [suffixTailSum, hnot]

/-- Theorem E2c (Exact Finite-Horizon Hockey-Stick Tail Survival Identity):
    For an S-token suffix {0, ..., S-1}, replay horizon 0 <= H <= S, and depth parameter k = l - 2,
    the surviving forcing tail satisfies
      suffixTailSum k H S + binom(H + k, k + 1) = binom(S + k, k + 1). -/
theorem hockey_stick_tail_exact (k H S : Nat) (hHS : H ≤ S) :
    suffixTailSum k H S + binom (H + k) (k + 1) = binom (S + k) (k + 1) := by
  have hsplit := prefixPascalSum_split k H S hHS
  rw [hockey_stick_prefix_exact k S, hockey_stick_prefix_exact k H] at hsplit
  omega

/-- Theorem E2d (Zero-Replay Endpoint): Replaying H = 0 tokens leaves 100% of forcing error. -/
theorem hockey_stick_endpoint_zero (k S : Nat) :
    suffixTailSum k 0 S = binom (S + k) (k + 1) := by
  have h := hockey_stick_tail_exact k 0 S (Nat.zero_le S)
  have hz : binom (0 + k) (k + 1) = 0 := by
    rw [Nat.zero_add]
    exact binom_eq_zero_of_lt k (k + 1) (by omega)
  omega

/-- Theorem E2e (Full-Replay Endpoint): Replaying all H = S suffix tokens eliminates 100% of forcing error. -/
theorem hockey_stick_endpoint_full (k S : Nat) :
    suffixTailSum k S S = 0 := by
  have h := hockey_stick_tail_exact k S S (Nat.le_refl S)
  omega

/-! #### Non-Asymptotic Two-Sided Finite-Horizon Bounds via Rising Factorials -/

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

private theorem fact_pos : ∀ n : Nat, 0 < fact n
  | 0 => by simp [fact]
  | n + 1 => Nat.mul_pos (Nat.succ_pos n) (fact_pos n)

/-- Rising factorial risingFact n m = prod_{j=0}^{m-1} (n + j). -/
def risingFact (n : Nat) : Nat → Nat
  | 0 => 1
  | m + 1 => risingFact n m * (n + m)

private theorem risingFact_zero_eq_zero : ∀ m : Nat, risingFact 0 (m + 1) = 0
  | 0 => by simp [risingFact]
  | m + 1 => by
      change risingFact 0 (m + 1) * (0 + (m + 1)) = 0
      rw [risingFact_zero_eq_zero m, Nat.zero_mul]

private theorem risingFact_succ_base (n : Nat) :
    ∀ m : Nat, (n + m) * risingFact n m = n * risingFact (n + 1) m
  | 0 => by simp [risingFact]
  | m + 1 => by
      have ih := risingFact_succ_base n m
      simp only [risingFact]
      calc (n + (m + 1)) * (risingFact n m * (n + m))
          = (n + (m + 1)) * ((n + m) * risingFact n m) := by rw [Nat.mul_comm (risingFact n m)]
        _ = (n + (m + 1)) * (n * risingFact (n + 1) m) := by rw [ih]
        _ = n * (risingFact (n + 1) m * (n + 1 + m)) := by
            have heq : n + (m + 1) = n + 1 + m := by omega
            rw [heq, Nat.mul_left_comm, Nat.mul_comm (n + 1 + m)]

private theorem fact_mul_binom_eq_risingFact :
    ∀ (m n : Nat), fact m * binom (n + m - 1) m = risingFact n m
  | 0, n => by
      simp [fact, choose_zero_right, risingFact]
  | m + 1, 0 => by
      have hsub : 0 + (m + 1) - 1 = m := by omega
      rw [hsub, binom_eq_zero_of_lt m (m + 1) (by omega), Nat.mul_zero, risingFact_zero_eq_zero]
  | m + 1, n + 1 => by
      have hidx : (n + 1) + (m + 1) - 1 = (n + m) + 1 := by omega
      rw [hidx, choose_succ_succ (n + m) m]
      have h1 := fact_mul_binom_eq_risingFact m (n + 1)
      have h1_idx : (n + 1) + m - 1 = n + m := by omega
      rw [h1_idx] at h1
      have h2 := fact_mul_binom_eq_risingFact (m + 1) n
      have h2_idx : n + (m + 1) - 1 = n + m := by omega
      rw [h2_idx] at h2
      have hshift := risingFact_succ_base n m
      calc fact (m + 1) * (binom (n + m) m + binom (n + m) (m + 1))
          = (m + 1) * (fact m * binom (n + m) m) + fact (m + 1) * binom (n + m) (m + 1) := by
              simp only [fact, Nat.mul_add, Nat.mul_assoc]
        _ = (m + 1) * risingFact (n + 1) m + risingFact n (m + 1) := by
              rw [h1, h2]
        _ = (m + 1) * risingFact (n + 1) m + (n + m) * risingFact n m := by
              simp only [risingFact, Nat.mul_comm (risingFact n m)]
        _ = (m + 1) * risingFact (n + 1) m + n * risingFact (n + 1) m := by
              rw [hshift]
        _ = risingFact (n + 1) m * (n + 1 + m) := by
              rw [← Nat.add_mul, Nat.mul_comm]
              have heq : m + 1 + n = n + 1 + m := by omega
              rw [heq]
        _ = risingFact (n + 1) (m + 1) := rfl

private theorem risingFact_lower_bound (H S : Nat) (hHS : H ≤ S) :
    ∀ m : Nat, H ^ m * risingFact S m ≤ S ^ m * risingFact H m
  | 0 => by simp [risingFact]
  | m + 1 => by
      have ih := risingFact_lower_bound H S hHS m
      have hstep : H * (S + m) ≤ S * (H + m) := by
        rw [Nat.mul_add, Nat.mul_add, Nat.mul_comm H S]
        exact Nat.add_le_add_left (Nat.mul_le_mul_right m hHS) (S * H)
      have hmul := Nat.mul_le_mul ih hstep
      have hL : (H ^ m * risingFact S m) * (H * (S + m)) = H ^ (m + 1) * risingFact S (m + 1) := by
        simp only [Nat.pow_succ, risingFact]
        ac_rfl
      have hR : (S ^ m * risingFact H m) * (S * (H + m)) = S ^ (m + 1) * risingFact H (m + 1) := by
        simp only [Nat.pow_succ, risingFact]
        ac_rfl
      rw [hL, hR] at hmul
      exact hmul

private theorem risingFact_upper_bound_aux (H S K : Nat) (hHS : H ≤ S) :
    ∀ m : Nat, m ≤ K + 1 → (S + K) ^ m * risingFact H m ≤ (H + K) ^ m * risingFact S m
  | 0, _ => by simp [risingFact]
  | m + 1, hm => by
      have ih := risingFact_upper_bound_aux H S K hHS m (by omega)
      have hstep : (S + K) * (H + m) ≤ (H + K) * (S + m) := by
        have hdiff : S * m + K * H ≤ H * m + K * S := by
          have h1 : H * m + (S - H) * m = S * m := by
            rw [← Nat.add_mul, Nat.add_sub_cancel' hHS]
          have h2 : K * H + K * (S - H) = K * S := by
            rw [← Nat.mul_add, Nat.add_sub_cancel' hHS]
          have h3 : (S - H) * m ≤ (S - H) * K := Nat.mul_le_mul_left (S - H) (by omega)
          have h4 : (S - H) * K = K * (S - H) := Nat.mul_comm (S - H) K
          omega
        calc (S + K) * (H + m)
            = S * H + (S * m + K * H) + K * m := by
                rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
                omega
          _ ≤ S * H + (H * m + K * S) + K * m := by omega
          _ = (H + K) * (S + m) := by
                rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm H S]
                omega
      have hmul := Nat.mul_le_mul ih hstep
      have hL : ((S + K) ^ m * risingFact H m) * ((S + K) * (H + m)) =
          (S + K) ^ (m + 1) * risingFact H (m + 1) := by
        simp only [Nat.pow_succ, risingFact]
        ac_rfl
      have hR : ((H + K) ^ m * risingFact S m) * ((H + K) * (S + m)) =
          (H + K) ^ (m + 1) * risingFact S (m + 1) := by
        simp only [Nat.pow_succ, risingFact]
        ac_rfl
      rw [hL, hR] at hmul
      exact hmul

/-- Theorem E2f (Non-Asymptotic Removal Lower Bound):
    For all 0 <= H <= S and k = l - 2, (H/S)^(l-1) <= binom(H+k, k+1) / binom(S+k, k+1)
    in denominator-cleared Nat form. -/
theorem hockey_stick_removal_lower_bound (k H S : Nat) (hHS : H ≤ S) :
    H ^ (k + 1) * binom (S + k) (k + 1) ≤ S ^ (k + 1) * binom (H + k) (k + 1) := by
  have hbase := risingFact_lower_bound H S hHS (k + 1)
  have hS := fact_mul_binom_eq_risingFact (k + 1) S
  have hH := fact_mul_binom_eq_risingFact (k + 1) H
  have hS_idx : S + (k + 1) - 1 = S + k := by omega
  have hH_idx : H + (k + 1) - 1 = H + k := by omega
  rw [hS_idx] at hS
  rw [hH_idx] at hH
  rw [← hS, ← hH] at hbase
  have hmul : fact (k + 1) * (H ^ (k + 1) * binom (S + k) (k + 1)) ≤
      fact (k + 1) * (S ^ (k + 1) * binom (H + k) (k + 1)) := by
    have hL : fact (k + 1) * (H ^ (k + 1) * binom (S + k) (k + 1)) =
        H ^ (k + 1) * (fact (k + 1) * binom (S + k) (k + 1)) := by ac_rfl
    have hR : fact (k + 1) * (S ^ (k + 1) * binom (H + k) (k + 1)) =
        S ^ (k + 1) * (fact (k + 1) * binom (H + k) (k + 1)) := by ac_rfl
    rw [hL, hR]
    exact hbase
  exact Nat.le_of_mul_le_mul_left hmul (fact_pos (k + 1))

/-- Theorem E2g (Non-Asymptotic Removal Upper Bound / Survival Impossibility Lower Bound):
    For all 0 <= H <= S and k = l - 2, binom(H+k, k+1) / binom(S+k, k+1) <= ((H+k)/(S+k))^(k+1),
    proving the exact finite-horizon survival floor 1 - ((H+l-2)/(S+l-2))^(l-1). -/
theorem hockey_stick_removal_upper_bound (k H S : Nat) (hHS : H ≤ S) :
    (S + k) ^ (k + 1) * binom (H + k) (k + 1) ≤ (H + k) ^ (k + 1) * binom (S + k) (k + 1) := by
  have hbase := risingFact_upper_bound_aux H S k hHS (k + 1) (Nat.le_refl (k + 1))
  have hS := fact_mul_binom_eq_risingFact (k + 1) S
  have hH := fact_mul_binom_eq_risingFact (k + 1) H
  have hS_idx : S + (k + 1) - 1 = S + k := by omega
  have hH_idx : H + (k + 1) - 1 = H + k := by omega
  rw [hS_idx] at hS
  rw [hH_idx] at hH
  rw [← hS, ← hH] at hbase
  have hmul : fact (k + 1) * ((S + k) ^ (k + 1) * binom (H + k) (k + 1)) ≤
      fact (k + 1) * ((H + k) ^ (k + 1) * binom (S + k) (k + 1)) := by
    have hL : fact (k + 1) * ((S + k) ^ (k + 1) * binom (H + k) (k + 1)) =
        (S + k) ^ (k + 1) * (fact (k + 1) * binom (H + k) (k + 1)) := by ac_rfl
    have hR : fact (k + 1) * ((H + k) ^ (k + 1) * binom (S + k) (k + 1)) =
        (H + k) ^ (k + 1) * (fact (k + 1) * binom (S + k) (k + 1)) := by ac_rfl
    rw [hL, hR]
    exact hbase
  exact Nat.le_of_mul_le_mul_left hmul (fact_pos (k + 1))

private theorem binom_pos_of_le (k : Nat) : ∀ {S : Nat}, 1 ≤ S → 0 < binom (S + k) (k + 1) := by
  intro S hS
  have h1 : 1 = binom (1 + k) (k + 1) := by
    have heq : 1 + k = k + 1 := by omega
    rw [heq, binom_self]
  have h2 : binom (1 + k) (k + 1) ≤ binom (S + k) (k + 1) :=
    choose_mono_left (k + 1) (by omega)
  omega

/-- Theorem E2h (Exact Finite-Horizon Error-Halving Necessary Condition):
    For any suffix length S >= 1 and depth parameter k = l - 2, if replaying H <= S tokens
    removes at least half of the forcing error (2 * binom(H+k, k+1) >= binom(S+k, k+1)),
    then necessarily 2 * (H + k)^(k+1) >= (S + k)^(k+1). -/
theorem hockey_stick_halving_necessary (k H S : Nat) (hS : 1 ≤ S) (hHS : H ≤ S)
    (hhalf : binom (S + k) (k + 1) ≤ 2 * binom (H + k) (k + 1)) :
    (S + k) ^ (k + 1) ≤ 2 * (H + k) ^ (k + 1) := by
  have hub := hockey_stick_removal_upper_bound k H S hHS
  have hpos := binom_pos_of_le k hS
  have h1 : binom (S + k) (k + 1) * (S + k) ^ (k + 1) ≤
      2 * ((S + k) ^ (k + 1) * binom (H + k) (k + 1)) := by
    have hmul := Nat.mul_le_mul_right ((S + k) ^ (k + 1)) hhalf
    have hR : 2 * binom (H + k) (k + 1) * (S + k) ^ (k + 1) =
        2 * ((S + k) ^ (k + 1) * binom (H + k) (k + 1)) := by ac_rfl
    rw [hR] at hmul
    exact hmul
  have h2 : 2 * ((S + k) ^ (k + 1) * binom (H + k) (k + 1)) ≤
      binom (S + k) (k + 1) * (2 * (H + k) ^ (k + 1)) := by
    have hmul := Nat.mul_le_mul_left 2 hub
    have hR : 2 * ((H + k) ^ (k + 1) * binom (S + k) (k + 1)) =
        binom (S + k) (k + 1) * (2 * (H + k) ^ (k + 1)) := by ac_rfl
    rw [hR] at hmul
    exact hmul
  exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 h2) hpos

/-! #### General Initial-Residual Decomposition, Mixed-Source Envelope & Exact Rational Wavefront Mode -/

/-- Decay-stripped homogeneous cascade recurrence with arbitrary signed boundary discrepancies `d`:
    layer 0 (1-indexed Layer 1): `c_0(u) = d 0`,
    layer l+1 at u=0: `c_{l+1}(0) = d (l+1) + c_l(0)`,
    layer l+1 at u+1: `c_{l+1}(u+1) = c_{l+1}(u) + c_l(u+1)`. -/
def mixedCascade (d : Nat → Int) : Nat → Nat → Int
  | 0, _ => d 0
  | l + 1, 0 => d (l + 1) + mixedCascade d l 0
  | l + 1, u + 1 => mixedCascade d (l + 1) u + mixedCascade d l (u + 1)

/-- Closed-form superposition of discrete Erlang-Pascal kernels over upstream sources `0..m`
    for target layer `l` at suffix step `u`. -/
def sourceSuperposition (d : Nat → Int) (l u : Nat) : Nat → Int
  | 0 => (binom (u + l) l : Int) * d 0
  | m + 1 =>
      sourceSuperposition d l u m +
      (binom (u + (l - (m + 1))) (l - (m + 1)) : Int) * d (m + 1)

private theorem sourceSuperposition_zero_step (d : Nat → Int) (l : Nat) :
    ∀ m : Nat, m ≤ l → sourceSuperposition d (l + 1) 0 m = sourceSuperposition d l 0 m
  | 0, _ => by
      simp [sourceSuperposition, binom_self]
  | m + 1, hm => by
      simp only [sourceSuperposition, sourceSuperposition_zero_step d l m (by omega),
                 Nat.zero_add, binom_self]

private theorem sourceSuperposition_pascal_step (d : Nat → Int) (l u : Nat) :
    ∀ m : Nat, m ≤ l →
      sourceSuperposition d (l + 1) (u + 1) m =
        sourceSuperposition d (l + 1) u m + sourceSuperposition d l (u + 1) m
  | 0, _ => by
      simp only [sourceSuperposition]
      have h1 : u + 1 + (l + 1) = (u + l + 1) + 1 := by omega
      have h2 : u + (l + 1) = u + l + 1 := by omega
      have h3 : u + 1 + l = u + l + 1 := by omega
      rw [h1, h2, h3, choose_succ_succ (u + l + 1) l]
      push_cast
      rw [Int.add_mul]
      omega
  | m + 1, hm => by
      simp only [sourceSuperposition, sourceSuperposition_pascal_step d l u m (by omega)]
      have hq : l + 1 - (m + 1) = (l - (m + 1)) + 1 := by omega
      rw [hq]
      have h1 : u + 1 + (l - (m + 1) + 1) = (u + (l - (m + 1)) + 1) + 1 := by omega
      have h2 : u + (l - (m + 1) + 1) = u + (l - (m + 1)) + 1 := by omega
      have h3 : u + 1 + (l - (m + 1)) = u + (l - (m + 1)) + 1 := by omega
      rw [h1, h2, h3, choose_succ_succ (u + (l - (m + 1)) + 1) (l - (m + 1))]
      push_cast
      rw [Int.add_mul]
      omega

/-- Theorem E2i (General Initial-Residual Superposition):
    For any signed boundary discrepancies `d`, layer `l`, and suffix step `u`,
    the decay-stripped homogeneous cascade equals `sum_{j=0}^{l} binom(u + l - j, l - j) * d j`. -/
theorem cascade_source_superposition (d : Nat → Int) :
    ∀ (l u : Nat), mixedCascade d l u = sourceSuperposition d l u l
  | 0, u => by
      simp [mixedCascade, sourceSuperposition, choose_zero_right]
  | l + 1, 0 => by
      simp only [mixedCascade, cascade_source_superposition d l 0, sourceSuperposition,
                 Nat.sub_self, Nat.zero_add, binom_self]
      rw [sourceSuperposition_zero_step d l l (Nat.le_refl l)]
      omega
  | l + 1, u + 1 => by
      simp only [mixedCascade, cascade_source_superposition d (l + 1) u,
                 cascade_source_superposition d l (u + 1)]
      have hL : sourceSuperposition d (l + 1) (u + 1) (l + 1) =
          sourceSuperposition d (l + 1) (u + 1) l + d (l + 1) := by
        simp [sourceSuperposition, Nat.sub_self, choose_zero_right]
      have hR1 : sourceSuperposition d (l + 1) u (l + 1) =
          sourceSuperposition d (l + 1) u l + d (l + 1) := by
        simp [sourceSuperposition, Nat.sub_self, choose_zero_right]
      rw [hL, hR1, sourceSuperposition_pascal_step d l u l (Nat.le_refl l)]
      omega

/-- Decay-stripped stitched terminal forcing tail over `u in {H, ..., S-1}` driven by upstream layer `l`. -/
def mixedTailSum (d : Nat → Int) (l H : Nat) : Nat → Int
  | 0 => 0
  | s + 1 => if H ≤ s then mixedTailSum d l H s + mixedCascade d l s else 0

/-- Closed-form sum of sourcewise binomial tails over upstream sources `0..m`. -/
def sourcewiseTailSum (d : Nat → Int) (l H S : Nat) : Nat → Int
  | 0 => ((binom (S + l) (l + 1) : Int) - (binom (H + l) (l + 1) : Int)) * d 0
  | m + 1 =>
      sourcewiseTailSum d l H S m +
      ((binom (S + (l - (m + 1))) (l - (m + 1) + 1) : Int) -
       (binom (H + (l - (m + 1))) (l - (m + 1) + 1) : Int)) * d (m + 1)

private theorem sourcewiseTailSum_zero_eq (d : Nat → Int) (l S : Nat) :
    ∀ m : Nat, sourcewiseTailSum d l S S m = 0
  | 0 => by simp [sourcewiseTailSum]
  | m + 1 => by simp [sourcewiseTailSum, sourcewiseTailSum_zero_eq d l S m]

private theorem sourcewiseTailSum_succ_S (d : Nat → Int) (l H s : Nat) :
    ∀ m : Nat,
      sourcewiseTailSum d l H (s + 1) m =
        sourcewiseTailSum d l H s m + sourceSuperposition d l s m
  | 0 => by
      simp only [sourcewiseTailSum, sourceSuperposition]
      have h1 : s + 1 + l = (s + l) + 1 := by omega
      rw [h1, choose_succ_succ (s + l) l]
      push_cast
      rw [Int.sub_mul, Int.add_mul, Int.sub_mul]
      omega
  | m + 1 => by
      simp only [sourcewiseTailSum, sourceSuperposition, sourcewiseTailSum_succ_S d l H s m]
      have h1 : s + 1 + (l - (m + 1)) = (s + (l - (m + 1))) + 1 := by omega
      rw [h1, choose_succ_succ (s + (l - (m + 1))) (l - (m + 1))]
      push_cast
      rw [Int.sub_mul, Int.add_mul, Int.sub_mul]
      omega

/-- Theorem E2j (Exact Mixed-Source Stitched Terminal Tail):
    For any signed upstream discrepancies `d` and `H ≤ S`, the stitched terminal forcing coefficient
    equals the sum of sourcewise Hockey-Stick binomial tails. -/
theorem cascade_mixed_tail_exact (d : Nat → Int) (l H : Nat) :
    ∀ S : Nat, H ≤ S → mixedTailSum d l H S = sourcewiseTailSum d l H S l
  | 0, hHS => by
      have hH : H = 0 := by omega
      subst hH
      simp [mixedTailSum, sourcewiseTailSum_zero_eq]
  | s + 1, hHS => by
      by_cases h : H ≤ s
      · simp only [mixedTailSum, h, ↓reduceIte, cascade_mixed_tail_exact d l H s h,
                   cascade_source_superposition d l s, sourcewiseTailSum_succ_S d l H s l]
      · have hEq : H = s + 1 := by omega
        subst hEq
        have hnot : ¬(s + 1 ≤ s) := by omega
        simp [mixedTailSum, hnot, sourcewiseTailSum_zero_eq]

/-- Theorem E2k (Depth Antitonicity of Hockey-Stick Removal Fraction):
    For `H ≤ S` and any depth parameter `k`, the removal fraction decreases with effective depth:
    `C_{k+2}(H)/C_{k+2}(S) ≤ C_{k+1}(H)/C_{k+1}(S)` in cross-multiplied Nat form. -/
theorem hockey_stick_depth_antitone (k H S : Nat) (hHS : H ≤ S) :
    binom (H + k + 1) (k + 2) * binom (S + k) (k + 1) ≤
      binom (H + k) (k + 1) * binom (S + k + 1) (k + 2) := by
  have hH2 := fact_mul_binom_eq_risingFact (k + 2) H
  have hS2 := fact_mul_binom_eq_risingFact (k + 2) S
  have hH1 := fact_mul_binom_eq_risingFact (k + 1) H
  have hS1 := fact_mul_binom_eq_risingFact (k + 1) S
  have iH2 : H + (k + 2) - 1 = H + k + 1 := by omega
  have iS2 : S + (k + 2) - 1 = S + k + 1 := by omega
  have iH1 : H + (k + 1) - 1 = H + k := by omega
  have iS1 : S + (k + 1) - 1 = S + k := by omega
  rw [iH2] at hH2; rw [iS2] at hS2; rw [iH1] at hH1; rw [iS1] at hS1
  have hrf : risingFact H (k + 2) * risingFact S (k + 1) ≤
      risingFact H (k + 1) * risingFact S (k + 2) := by
    change risingFact H (k + 1) * (H + (k + 1)) * risingFact S (k + 1) ≤
      risingFact H (k + 1) * (risingFact S (k + 1) * (S + (k + 1)))
    have hL : risingFact H (k + 1) * (H + (k + 1)) * risingFact S (k + 1) =
        (risingFact H (k + 1) * risingFact S (k + 1)) * (H + (k + 1)) := by ac_rfl
    have hR : risingFact H (k + 1) * (risingFact S (k + 1) * (S + (k + 1))) =
        (risingFact H (k + 1) * risingFact S (k + 1)) * (S + (k + 1)) := by ac_rfl
    rw [hL, hR]
    exact Nat.mul_le_mul_left _ (by omega)
  rw [← hH2, ← hS1, ← hH1, ← hS2] at hrf
  have hpos : 0 < fact (k + 2) * fact (k + 1) := Nat.mul_pos (fact_pos (k + 2)) (fact_pos (k + 1))
  have hmul : (fact (k + 2) * fact (k + 1)) * (binom (H + k + 1) (k + 2) * binom (S + k) (k + 1)) ≤
      (fact (k + 2) * fact (k + 1)) * (binom (H + k) (k + 1) * binom (S + k + 1) (k + 2)) := by
    have hL : (fact (k + 2) * fact (k + 1)) * (binom (H + k + 1) (k + 2) * binom (S + k) (k + 1)) =
        fact (k + 2) * binom (H + k + 1) (k + 2) * (fact (k + 1) * binom (S + k) (k + 1)) := by ac_rfl
    have hR : (fact (k + 2) * fact (k + 1)) * (binom (H + k) (k + 1) * binom (S + k + 1) (k + 2)) =
        fact (k + 1) * binom (H + k) (k + 1) * (fact (k + 2) * binom (S + k + 1) (k + 2)) := by ac_rfl
    rw [hL, hR]
    exact hrf
  exact Nat.le_of_mul_le_mul_left hmul hpos

private theorem hockey_stick_depth_antitone_le (H S : Nat) (hHS : H ≤ S) (hS : 1 ≤ S) :
    ∀ {k1 k2 : Nat}, k1 ≤ k2 →
      binom (H + k2) (k2 + 1) * binom (S + k1) (k1 + 1) ≤
        binom (H + k1) (k1 + 1) * binom (S + k2) (k2 + 1) := by
  intro k1 k2 hle
  induction k2 with
  | zero =>
      have hk1 : k1 = 0 := by omega
      subst hk1; exact Nat.le_refl _
  | succ k2' ih =>
      by_cases h : k1 ≤ k2'
      · have h1 := ih h
        have h2 := hockey_stick_depth_antitone k2' H S hHS
        have hpos := binom_pos_of_le k2' hS
        have hcomb : binom (S + k2') (k2' + 1) * (binom (H + (k2' + 1)) (k2' + 2) * binom (S + k1) (k1 + 1)) ≤
            binom (S + k2') (k2' + 1) * (binom (H + k1) (k1 + 1) * binom (S + (k2' + 1)) (k2' + 2)) := by
          have m1 := Nat.mul_le_mul_right (binom (S + k1) (k1 + 1)) h2
          have m2 := Nat.mul_le_mul_right (binom (S + k2' + 1) (k2' + 2)) h1
          have eqL : binom (S + k2') (k2' + 1) * (binom (H + (k2' + 1)) (k2' + 2) * binom (S + k1) (k1 + 1)) =
              binom (H + k2' + 1) (k2' + 2) * binom (S + k2') (k2' + 1) * binom (S + k1) (k1 + 1) := by
            have : H + (k2' + 1) = H + k2' + 1 := by omega
            rw [this]; ac_rfl
          have eqMid : binom (H + k2') (k2' + 1) * binom (S + k2' + 1) (k2' + 2) * binom (S + k1) (k1 + 1) =
              binom (H + k2') (k2' + 1) * binom (S + k1) (k1 + 1) * binom (S + k2' + 1) (k2' + 2) := by ac_rfl
          have eqR : binom (S + k2') (k2' + 1) * (binom (H + k1) (k1 + 1) * binom (S + (k2' + 1)) (k2' + 2)) =
              binom (H + k1) (k1 + 1) * binom (S + k2') (k2' + 1) * binom (S + k2' + 1) (k2' + 2) := by
            have : S + (k2' + 1) = S + k2' + 1 := by omega
            rw [this]; ac_rfl
          rw [eqL, eqR]
          exact Nat.le_trans m1 (eqMid ▸ m2)
        exact Nat.le_of_mul_le_mul_left hcomb hpos
      · have hk1 : k1 = k2' + 1 := by omega
        subst hk1; exact Nat.le_refl _

/-- Nonnegative mixture removed-forcing sum over upstream sources `0..m`:
    `sum_{j=0}^{m} d j * binom(H + (l - j), (l - j) + 1)`.
    At `H = S`, this gives the total initial terminal forcing denominator. -/
def mixedRemovedNat (d : Nat → Nat) (l H : Nat) : Nat → Nat
  | 0 => d 0 * binom (H + l) (l + 1)
  | m + 1 => mixedRemovedNat d l H m + d (m + 1) * binom (H + (l - (m + 1))) (l - (m + 1) + 1)

private theorem hockey_stick_mixture_lower_aux (d : Nat → Nat) (l H S : Nat) (hHS : H ≤ S) (hS : 1 ≤ S) :
    ∀ m : Nat, m ≤ l →
      binom (H + l) (l + 1) * mixedRemovedNat d l S m ≤
        mixedRemovedNat d l H m * binom (S + l) (l + 1)
  | 0, _ => by
      simp only [mixedRemovedNat]
      have heq : binom (H + l) (l + 1) * (d 0 * binom (S + l) (l + 1)) =
          d 0 * binom (H + l) (l + 1) * binom (S + l) (l + 1) := by ac_rfl
      rw [heq]
      exact Nat.le_refl _
  | m + 1, hm => by
      have ih := hockey_stick_mixture_lower_aux d l H S hHS hS m (by omega)
      have hterm := hockey_stick_depth_antitone_le H S hHS hS (k1 := l - (m + 1)) (k2 := l) (by omega)
      have hterm_d := Nat.mul_le_mul_left (d (m + 1)) hterm
      simp only [mixedRemovedNat, Nat.mul_add, Nat.add_mul]
      have h1 : binom (H + l) (l + 1) * (d (m + 1) * binom (S + (l - (m + 1))) (l - (m + 1) + 1)) =
          d (m + 1) * (binom (H + l) (l + 1) * binom (S + (l - (m + 1))) (l - (m + 1) + 1)) := by ac_rfl
      have h2 : d (m + 1) * binom (H + (l - (m + 1))) (l - (m + 1) + 1) * binom (S + l) (l + 1) =
          d (m + 1) * (binom (H + (l - (m + 1))) (l - (m + 1) + 1) * binom (S + l) (l + 1)) := by ac_rfl
      rw [h1, h2]
      exact Nat.add_le_add ih hterm_d

/-- Theorem E2l (Sharp Mixed-Source Lower Bound):
    For any nonnegative upstream discrepancies `d`, `H ≤ S`, `1 ≤ S`, the deepest single-source
    Hockey-Stick fraction bounds every mixture from below:
    `binom(H+l, l+1) / binom(S+l, l+1) ≤ R^{mix}(H, S)` (cross-multiplied in Nat). -/
theorem hockey_stick_mixture_lower_bound (d : Nat → Nat) (l H S : Nat) (hHS : H ≤ S) (hS : 1 ≤ S) :
    binom (H + l) (l + 1) * mixedRemovedNat d l S l ≤
      mixedRemovedNat d l H l * binom (S + l) (l + 1) :=
  hockey_stick_mixture_lower_aux d l H S hHS hS l (Nat.le_refl l)

private theorem binom_one_right : ∀ n : Nat, binom n 1 = n
  | 0 => rfl
  | n + 1 => by
      simp only [binom, choose_zero_right, binom_one_right n]
      omega

private theorem hockey_stick_mixture_upper_aux (d : Nat → Nat) (l H S : Nat) (hHS : H ≤ S) (hS : 1 ≤ S) :
    ∀ m : Nat, m ≤ l →
      S * mixedRemovedNat d l H m ≤ H * mixedRemovedNat d l S m
  | 0, _ => by
      have hterm := hockey_stick_depth_antitone_le H S hHS hS (k1 := 0) (k2 := l) (Nat.zero_le l)
      simp only [Nat.add_zero, Nat.zero_add, binom_one_right] at hterm
      simp only [mixedRemovedNat]
      have h1 : S * (d 0 * binom (H + l) (l + 1)) = d 0 * (binom (H + l) (l + 1) * S) := by ac_rfl
      have h2 : H * (d 0 * binom (S + l) (l + 1)) = d 0 * (H * binom (S + l) (l + 1)) := by ac_rfl
      rw [h1, h2]
      exact Nat.mul_le_mul_left (d 0) hterm
  | m + 1, hm => by
      have ih := hockey_stick_mixture_upper_aux d l H S hHS hS m (by omega)
      have hterm := hockey_stick_depth_antitone_le H S hHS hS (k1 := 0) (k2 := l - (m + 1)) (Nat.zero_le _)
      simp only [Nat.add_zero, Nat.zero_add, binom_one_right] at hterm
      simp only [mixedRemovedNat, Nat.mul_add]
      have h1 : S * (d (m + 1) * binom (H + (l - (m + 1))) (l - (m + 1) + 1)) =
          d (m + 1) * (binom (H + (l - (m + 1))) (l - (m + 1) + 1) * S) := by ac_rfl
      have h2 : H * (d (m + 1) * binom (S + (l - (m + 1))) (l - (m + 1) + 1)) =
          d (m + 1) * (H * binom (S + (l - (m + 1))) (l - (m + 1) + 1)) := by ac_rfl
      rw [h1, h2]
      exact Nat.add_le_add ih (Nat.mul_le_mul_left (d (m + 1)) hterm)

/-- Theorem E2m (Sharp Mixed-Source Upper Bound):
    For any nonnegative upstream discrepancies `d`, `H ≤ S`, `1 ≤ S`, every mixture removal
    fraction is bounded above by `H / S` (cross-multiplied in Nat). -/
theorem hockey_stick_mixture_upper_bound (d : Nat → Nat) (l H S : Nat) (hHS : H ≤ S) (hS : 1 ≤ S) :
    S * mixedRemovedNat d l H l ≤ H * mixedRemovedNat d l S l :=
  hockey_stick_mixture_upper_aux d l H S hHS hS l (Nat.le_refl l)

/-- Isolated Layer-1 boundary source (`j = 0`) and isolated immediately-preceding-layer source (`j = l`). -/
def isoFirst (c : Nat) (j : Nat) : Nat := if j = 0 then c else 0
def isoLast (l c : Nat) (j : Nat) : Nat := if j = l then c else 0

private theorem mixedRemovedNat_isoFirst_aux (c l H : Nat) :
    ∀ m : Nat, mixedRemovedNat (isoFirst c) l H m = c * binom (H + l) (l + 1)
  | 0 => by simp [mixedRemovedNat, isoFirst]
  | m + 1 => by
      simp [mixedRemovedNat, mixedRemovedNat_isoFirst_aux c l H m, isoFirst]

private theorem mixedRemovedNat_isoLast_zero (l c H : Nat) :
    ∀ m : Nat, m < l → mixedRemovedNat (isoLast l c) l H m = 0
  | 0, hlt => by
      have hne : (0 : Nat) ≠ l := by omega
      simp [mixedRemovedNat, isoLast, hne]
  | m + 1, hlt => by
      have hne : m + 1 ≠ l := by omega
      simp [mixedRemovedNat, mixedRemovedNat_isoLast_zero l c H m (by omega), isoLast, hne]

/-- Theorem E2n (Sharpness / Extremizers of Mixed-Source Envelope):
    Isolated Layer-1 forcing attains `c * binom(H+l, l+1)` (lower bound) while isolated
    immediately-preceding-layer forcing attains `c * H` (upper bound `H/S`). -/
theorem hockey_stick_mixture_extremizers (c l H : Nat) :
    mixedRemovedNat (isoFirst c) l H l = c * binom (H + l) (l + 1) ∧
    mixedRemovedNat (isoLast l c) l H l = c * H := by
  constructor
  · exact mixedRemovedNat_isoFirst_aux c l H l
  · cases l with
    | zero =>
        simp [mixedRemovedNat, isoLast, binom_one_right]
    | succ l' =>
        simp [mixedRemovedNat, mixedRemovedNat_isoLast_zero (l' + 1) c H l' (by omega),
              isoLast, Nat.sub_self, binom_one_right]

/-! #### Exact Rational Discrete Erlang-l Wavefront Mode & Tie Characterization -/

/-- Integer-scaled discrete Erlang kernel `b^M * K_q(u) = binom(u+q, q) * a^u * b^(M-u)`
    for rational decay `gamma = a / b` (`0 < a < b`) and `u ≤ M`. -/
def erlangKernelScaled (q a b M u : Nat) : Nat :=
  binom (u + q) q * a ^ u * b ^ (M - u)

private theorem binom_absorb_succ (q u : Nat) :
    (u + 1) * binom (u + 1 + q) q = (u + 1 + q) * binom (u + q) q := by
  have h1 := fact_mul_binom_eq_risingFact q (u + 2)
  have h2 := fact_mul_binom_eq_risingFact q (u + 1)
  have hshift := risingFact_succ_base (u + 1) q
  have hL : fact q * ((u + 1) * binom (u + 1 + q) q) =
      fact q * ((u + 1 + q) * binom (u + q) q) := by
    cases q with
    | zero => simp [fact, choose_zero_right]
    | succ q' =>
        have i1 : u + 2 + (q' + 1) - 1 = u + 1 + (q' + 1) := by omega
        have i2 : u + 1 + (q' + 1) - 1 = u + (q' + 1) := by omega
        rw [i1] at h1; rw [i2] at h2
        have eq1 : fact (q' + 1) * ((u + 1) * binom (u + 1 + (q' + 1)) (q' + 1)) =
            (u + 1) * (fact (q' + 1) * binom (u + 1 + (q' + 1)) (q' + 1)) := by ac_rfl
        have eq2 : fact (q' + 1) * ((u + 1 + (q' + 1)) * binom (u + (q' + 1)) (q' + 1)) =
            (u + 1 + (q' + 1)) * (fact (q' + 1) * binom (u + (q' + 1)) (q' + 1)) := by ac_rfl
        rw [eq1, eq2, h1, h2]
        have hu2 : u + 2 = (u + 1) + 1 := by omega
        rw [hu2]
        exact hshift.symm
  exact Nat.eq_of_mul_eq_mul_left (fact_pos q) hL

private theorem erlang_step_factor_eq (q a b M u : Nat) (hu : u + 1 ≤ M) :
    (u + 1) * erlangKernelScaled q a b M u =
      ((u + 1) * b) * (binom (u + q) q * a ^ u * b ^ (M - (u + 1))) ∧
    (u + 1) * erlangKernelScaled q a b M (u + 1) =
      ((u + 1 + q) * a) * (binom (u + q) q * a ^ u * b ^ (M - (u + 1))) := by
  have hsub : M - u = (M - (u + 1)) + 1 := by omega
  constructor
  · simp only [erlangKernelScaled, hsub, Nat.pow_succ]
    ac_rfl
  · simp only [erlangKernelScaled, Nat.pow_succ]
    have habs := binom_absorb_succ q u
    calc (u + 1) * (binom (u + 1 + q) q * (a ^ u * a) * b ^ (M - (u + 1)))
        = ((u + 1) * binom (u + 1 + q) q) * (a ^ u * a * b ^ (M - (u + 1))) := by ac_rfl
      _ = ((u + 1 + q) * binom (u + q) q) * (a ^ u * a * b ^ (M - (u + 1))) := by rw [habs]
      _ = ((u + 1 + q) * a) * (binom (u + q) q * a ^ u * b ^ (M - (u + 1))) := by ac_rfl

private theorem erlang_factor_pos (q a b M u : Nat) (ha : 0 < a) (hb : 0 < b) :
    0 < binom (u + q) q * a ^ u * b ^ (M - u) := by
  have hbin : 0 < binom (u + q) q := by
    have h1 : 1 = binom q q := (binom_self q).symm
    have h2 : binom q q ≤ binom (u + q) q := choose_mono_left q (by omega)
    omega
  exact Nat.mul_pos (Nat.mul_pos hbin (Nat.pow_pos ha)) (Nat.pow_pos hb)

/-- Theorem E2o (Exact Discrete Erlang Wavefront Step Growth Criterion):
    For rational decay `gamma = a / b` (`0 < a < b`) and `u + 1 ≤ M`,
    `K_q(u) ≤ K_q(u + 1) ↔ (u + 1) * (b - a) ≤ q * a`. -/
theorem erlang_mode_ratio_iff (q a b M u : Nat) (ha : 0 < a) (hab : a < b) (hu : u + 1 ≤ M) :
    erlangKernelScaled q a b M u ≤ erlangKernelScaled q a b M (u + 1) ↔
      (u + 1) * (b - a) ≤ q * a := by
  have ⟨hL, hR⟩ := erlang_step_factor_eq q a b M u hu
  have hposF : 0 < binom (u + q) q * a ^ u * b ^ (M - (u + 1)) :=
    Nat.mul_pos (Nat.mul_pos (by
      have h1 : 1 = binom q q := (binom_self q).symm
      have h2 : binom q q ≤ binom (u + q) q := choose_mono_left q (by omega)
      omega) (Nat.pow_pos ha)) (Nat.pow_pos (by omega : 0 < b))
  have harith : (u + 1) * b ≤ (u + 1 + q) * a ↔ (u + 1) * (b - a) ≤ q * a := by
    have hba : (u + 1) * a + (u + 1) * (b - a) = (u + 1) * b := by
      rw [← Nat.mul_add, Nat.add_sub_cancel' (by omega)]
    have hqa : (u + 1 + q) * a = (u + 1) * a + q * a := Nat.add_mul (u + 1) q a
    omega
  constructor
  · intro hle
    have h1 : (u + 1) * erlangKernelScaled q a b M u ≤
        (u + 1) * erlangKernelScaled q a b M (u + 1) := Nat.mul_le_mul_left (u + 1) hle
    rw [hL, hR] at h1
    exact harith.mp (Nat.le_of_mul_le_mul_right h1 hposF)
  · intro hcond
    have h1 : (u + 1) * b ≤ (u + 1 + q) * a := harith.mpr hcond
    have h2 := Nat.mul_le_mul_right (binom (u + q) q * a ^ u * b ^ (M - (u + 1))) h1
    rw [← hL, ← hR] at h2
    exact Nat.le_of_mul_le_mul_left h2 (Nat.succ_pos u)

private theorem erlang_mode_eq_iff (q a b M u : Nat) (ha : 0 < a) (hab : a < b) (hu : u + 1 ≤ M) :
    erlangKernelScaled q a b M u = erlangKernelScaled q a b M (u + 1) ↔
      (u + 1) * (b - a) = q * a := by
  have ⟨hL, hR⟩ := erlang_step_factor_eq q a b M u hu
  have hposF : 0 < binom (u + q) q * a ^ u * b ^ (M - (u + 1)) :=
    Nat.mul_pos (Nat.mul_pos (by
      have h1 : 1 = binom q q := (binom_self q).symm
      have h2 : binom q q ≤ binom (u + q) q := choose_mono_left q (by omega)
      omega) (Nat.pow_pos ha)) (Nat.pow_pos (by omega : 0 < b))
  have harith : (u + 1) * b = (u + 1 + q) * a ↔ (u + 1) * (b - a) = q * a := by
    have hba : (u + 1) * a + (u + 1) * (b - a) = (u + 1) * b := by
      rw [← Nat.mul_add, Nat.add_sub_cancel' (by omega)]
    have hqa : (u + 1 + q) * a = (u + 1) * a + q * a := Nat.add_mul (u + 1) q a
    omega
  constructor
  · intro heq
    have h1 : (u + 1) * erlangKernelScaled q a b M u =
        (u + 1) * erlangKernelScaled q a b M (u + 1) := by rw [heq]
    rw [hL, hR] at h1
    exact harith.mp (Nat.eq_of_mul_eq_mul_right hposF h1)
  · intro hcond
    have h1 : (u + 1) * b = (u + 1 + q) * a := harith.mpr hcond
    have h2 : (u + 1) * erlangKernelScaled q a b M u =
        (u + 1) * erlangKernelScaled q a b M (u + 1) := by
      rw [hL, hR, h1]
    exact Nat.eq_of_mul_eq_mul_left (Nat.succ_pos u) h2

/-- Theorem E2p (Exact Rightmost Discrete Erlang Mode & Tie Characterization):
    For rational decay `gamma = a / b` (`0 < a < b`), let `u* = (q * a) / (b - a)`.
    Then `u*` is the rightmost mode (`K_q` is non-decreasing up to `u*` and strictly decreases at
    `u* + 1`), and when `0 < u*`, `u* - 1` ties `u*` if and only if `(b - a)` divides `q * a`. -/
theorem erlang_rightmost_mode (q a b M : Nat) (ha : 0 < a) (hab : a < b)
    (hM : (q * a) / (b - a) + 1 ≤ M) :
    let uStar := (q * a) / (b - a)
    (∀ u : Nat, u < uStar → erlangKernelScaled q a b M u ≤ erlangKernelScaled q a b M (u + 1)) ∧
    (erlangKernelScaled q a b M (uStar + 1) < erlangKernelScaled q a b M uStar) ∧
    (0 < uStar →
      (erlangKernelScaled q a b M (uStar - 1) = erlangKernelScaled q a b M uStar ↔
        (q * a) % (b - a) = 0)) := by
  intro uStar
  have hba_pos : 0 < b - a := by omega
  have hdiv_mod : (b - a) * uStar + (q * a) % (b - a) = q * a := Nat.div_add_mod (q * a) (b - a)
  have hmod_lt : (q * a) % (b - a) < b - a := Nat.mod_lt (q * a) hba_pos
  refine ⟨?_, ?_, ?_⟩
  · intro u hu
    rw [erlang_mode_ratio_iff q a b M u ha hab (by omega)]
    have hle : u + 1 ≤ uStar := by omega
    have h1 : (u + 1) * (b - a) ≤ uStar * (b - a) := Nat.mul_le_mul_right (b - a) hle
    have h2 : uStar * (b - a) = (b - a) * uStar := Nat.mul_comm uStar (b - a)
    omega
  · have hnot : ¬(erlangKernelScaled q a b M uStar ≤ erlangKernelScaled q a b M (uStar + 1)) := by
      rw [erlang_mode_ratio_iff q a b M uStar ha hab hM]
      have h1 : (uStar + 1) * (b - a) = (b - a) * uStar + (b - a) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
      omega
    omega
  · intro hpos
    have hpred : (uStar - 1) + 1 = uStar := by omega
    have heq := erlang_mode_eq_iff q a b M (uStar - 1) ha hab (by omega)
    rw [hpred] at heq
    rw [heq]
    have hcomm : uStar * (b - a) = (b - a) * uStar := Nat.mul_comm uStar (b - a)
    omega

/-! #### End-to-End Physical-Decay Cascade & Truncated Replay Bridge -/

/-- Independently recursive decay-bearing physical cascade numerator `D_hat(l, n) = b^n * delta_{l+1}(n)`
    for rational decay `gamma = a / b` and signed boundary discrepancies `d`:
      `D_hat(l, 0) = d l`,
      `D_hat(0, n + 1) = a * D_hat(0, n)`,
      `D_hat(l + 1, n + 1) = a * D_hat(l + 1, n) + D_hat(l, n + 1)`. -/
def scaledCascade (a : Int) (d : Nat → Int) : Nat → Nat → Int
  | l, 0 => d l
  | 0, n + 1 => a * scaledCascade a d 0 n
  | l + 1, n + 1 => a * scaledCascade a d (l + 1) n + scaledCascade a d l (n + 1)

/-- Theorem E2q (Physical Cascade to Normalized Pascal Superposition):
    For every decay numerator `a`, signed boundary sources `d`, zero-based layer `l`,
    and zero-based suffix offset `u` (`n = u + 1`),
    `scaledCascade a d l (u + 1) = a^(u + 1) * mixedCascade d l u`. -/
theorem scaledCascade_source_superposition (a : Int) (d : Nat → Int) :
    ∀ (l u : Nat), scaledCascade a d l (u + 1) = intPow a (u + 1) * mixedCascade d l u
  | 0, 0 => by
      simp [scaledCascade, intPow, mixedCascade]
  | 0, u + 1 => by
      simp only [scaledCascade, scaledCascade_source_superposition a d 0 u, mixedCascade]
      simp only [intPow, Int.mul_assoc]
  | l + 1, 0 => by
      simp only [scaledCascade, scaledCascade_source_superposition a d l 0, mixedCascade]
      simp only [intPow, Int.mul_one, Int.mul_add]
  | l + 1, u + 1 => by
      simp only [scaledCascade, scaledCascade_source_superposition a d (l + 1) u,
                 scaledCascade_source_superposition a d l (u + 1), mixedCascade]
      have hpow : a * (intPow a (u + 1) * mixedCascade d (l + 1) u) =
          intPow a (u + 2) * mixedCascade d (l + 1) u := by
        simp only [intPow, Int.mul_assoc]
      rw [hpow, ← Int.mul_add]

/-- Independently recursive stitched terminal-error numerator `E_hat(l, H, S) = b^S * e_{l+2}(S)`
    for target layer `l + 2` driven by incoming upstream layer `l` (`l = ell - 2`):
      `E_hat(l, H, n) = 0` for `n <= H`,
      `E_hat(l, H, n + 1) = a * E_hat(l, H, n) + scaledCascade a d l (n + 1)` for `H <= n`. -/
def scaledReplay (a : Int) (d : Nat → Int) (l H : Nat) : Nat → Int
  | 0 => 0
  | n + 1 => if H ≤ n then a * scaledReplay a d l H n + scaledCascade a d l (n + 1) else 0

/-- Theorem E2r (Physical Stitched Replay to Normalized Tail Sum):
    For all `H <= S`, `scaledReplay a d l H S = a^S * mixedTailSum d l H S`. -/
theorem scaledReplay_tail_exact (a : Int) (d : Nat → Int) (l H : Nat) :
    ∀ S : Nat, H ≤ S → scaledReplay a d l H S = intPow a S * mixedTailSum d l H S
  | 0, hHS => by
      have hH : H = 0 := by omega
      subst hH
      simp [scaledReplay, mixedTailSum]
  | s + 1, hHS => by
      by_cases h : H ≤ s
      · simp only [scaledReplay, mixedTailSum, h, ↓reduceIte,
                   scaledReplay_tail_exact a d l H s h,
                   scaledCascade_source_superposition a d l s]
        have h1 : a * (intPow a s * mixedTailSum d l H s) =
            intPow a (s + 1) * mixedTailSum d l H s := by
          simp only [intPow, Int.mul_assoc]
        rw [h1, ← Int.mul_add]
      · have hEq : H = s + 1 := by omega
        subst hEq
        have hnot : ¬(s + 1 ≤ s) := by omega
        simp [scaledReplay, mixedTailSum, hnot]

/-- Theorem E2s (Physical Replay to Explicit Sourcewise Binomial Difference):
    For arbitrary signed boundary discrepancies `d` and `H <= S`, the physical stitched
    terminal-error numerator equals `a^S * sourcewiseTailSum d l H S l`, explicitly
    showing that target-layer boundary error `d_{l+1}` is absent and `a^S` factors out. -/
theorem scaledReplay_sourcewise_exact (a : Int) (d : Nat → Int) (l H S : Nat) (hHS : H ≤ S) :
    scaledReplay a d l H S = intPow a S * sourcewiseTailSum d l H S l := by
  rw [scaledReplay_tail_exact a d l H S hHS, cascade_mixed_tail_exact d l H S hHS]

private theorem intPow_nonneg_of_pos (a : Int) (ha : 0 ≤ a) : ∀ n : Nat, 0 ≤ intPow a n
  | 0 => by simp [intPow]
  | n + 1 => Int.mul_nonneg ha (intPow_nonneg_of_pos a ha n)

private theorem sourcewiseTailSum_zero_eq_mixedRemoved (d : Nat → Nat) (l S : Nat) :
    ∀ m : Nat, sourcewiseTailSum (fun j => (d j : Int)) l 0 S m =
      (mixedRemovedNat d l S m : Int)
  | 0 => by
      have hz : binom (0 + l) (l + 1) = 0 := by
        rw [Nat.zero_add]; exact binom_eq_zero_of_lt l (l + 1) (by omega)
      simp only [sourcewiseTailSum, mixedRemovedNat, hz]
      push_cast
      rw [Int.sub_zero, Int.mul_comm]
  | m + 1 => by
      have hz : binom (0 + (l - (m + 1))) (l - (m + 1) + 1) = 0 := by
        rw [Nat.zero_add]; exact binom_eq_zero_of_lt (l - (m + 1)) (l - (m + 1) + 1) (by omega)
      simp only [sourcewiseTailSum, mixedRemovedNat, sourcewiseTailSum_zero_eq_mixedRemoved d l S m, hz]
      push_cast
      rw [Int.sub_zero, Int.mul_comm]

private theorem sourcewiseTailSum_sub_eq_mixedRemoved (d : Nat → Nat) (l H S : Nat) :
    ∀ m : Nat,
      sourcewiseTailSum (fun j => (d j : Int)) l 0 S m -
        sourcewiseTailSum (fun j => (d j : Int)) l H S m =
      (mixedRemovedNat d l H m : Int)
  | 0 => by
      have hz : binom (0 + l) (l + 1) = 0 := by
        rw [Nat.zero_add]; exact binom_eq_zero_of_lt l (l + 1) (by omega)
      simp only [sourcewiseTailSum, mixedRemovedNat, hz]
      push_cast
      rw [Int.sub_zero, Int.sub_mul, Int.mul_comm (d 0 : Int)]
      omega
  | m + 1 => by
      have hz : binom (0 + (l - (m + 1))) (l - (m + 1) + 1) = 0 := by
        rw [Nat.zero_add]; exact binom_eq_zero_of_lt (l - (m + 1)) (l - (m + 1) + 1) (by omega)
      have ih := sourcewiseTailSum_sub_eq_mixedRemoved d l H S m
      simp only [sourcewiseTailSum, mixedRemovedNat, hz]
      push_cast
      rw [Int.sub_zero, Int.sub_mul, Int.mul_comm (d (m + 1) : Int)]
      omega

/-- Theorem E2t (End-to-End Physical Replay Sharp Mixture Envelope):
    For any nonnegative decay numerator `0 ≤ a`, nonnegative upstream sources `d : Nat → Nat`,
    `1 ≤ S`, and `H ≤ S`, letting `baseline := scaledReplay a d_int l 0 S` and
    `removed := baseline - scaledReplay a d_int l H S`, the physical replay numerator satisfies
    both sharp mixed-source envelope inequalities in cross-multiplied Int form (decay `a^S`
    cancels identically):
      `C(H+l, l+1) * baseline ≤ removed * C(S+l, l+1)`  and  `S * removed ≤ H * baseline`. -/
theorem scaledReplay_mixture_envelope (a : Int) (ha : 0 ≤ a) (d : Nat → Nat)
    (l H S : Nat) (hS : 1 ≤ S) (hHS : H ≤ S) :
    let dInt := fun j => (d j : Int)
    let baseline := scaledReplay a dInt l 0 S
    let removed := baseline - scaledReplay a dInt l H S
    ((binom (H + l) (l + 1) : Int) * baseline ≤ removed * (binom (S + l) (l + 1) : Int)) ∧
    ((S : Int) * removed ≤ (H : Int) * baseline) := by
  intro dInt baseline removed
  have hbase : baseline = intPow a S * (mixedRemovedNat d l S l : Int) := by
    dsimp only [baseline]
    rw [scaledReplay_sourcewise_exact a dInt l 0 S (Nat.zero_le S),
        sourcewiseTailSum_zero_eq_mixedRemoved d l S l]
  have hrem : removed = intPow a S * (mixedRemovedNat d l H l : Int) := by
    dsimp only [removed, baseline]
    rw [scaledReplay_sourcewise_exact a dInt l 0 S (Nat.zero_le S),
        scaledReplay_sourcewise_exact a dInt l H S hHS,
        ← Int.mul_sub, sourcewiseTailSum_sub_eq_mixedRemoved d l H S l]
  have hpow_nn : 0 ≤ intPow a S := intPow_nonneg_of_pos a ha S
  have hlow_nat := hockey_stick_mixture_lower_bound d l H S hHS hS
  have hup_nat := hockey_stick_mixture_upper_bound d l H S hHS hS
  have hlow_int : (binom (H + l) (l + 1) : Int) * (mixedRemovedNat d l S l : Int) ≤
      (mixedRemovedNat d l H l : Int) * (binom (S + l) (l + 1) : Int) := by
    exact_mod_cast hlow_nat
  have hup_int : (S : Int) * (mixedRemovedNat d l H l : Int) ≤
      (H : Int) * (mixedRemovedNat d l S l : Int) := by
    exact_mod_cast hup_nat
  rw [hbase, hrem]
  constructor
  · have hm := Int.mul_le_mul_of_nonneg_left hlow_int hpow_nn
    have hL : intPow a S * ((binom (H + l) (l + 1) : Int) * (mixedRemovedNat d l S l : Int)) =
        (binom (H + l) (l + 1) : Int) * (intPow a S * (mixedRemovedNat d l S l : Int)) := by
      rw [← Int.mul_assoc, Int.mul_comm (intPow a S) (binom (H + l) (l + 1) : Int), Int.mul_assoc]
    have hR : intPow a S * ((mixedRemovedNat d l H l : Int) * (binom (S + l) (l + 1) : Int)) =
        intPow a S * (mixedRemovedNat d l H l : Int) * (binom (S + l) (l + 1) : Int) := by
      rw [Int.mul_assoc]
    rw [hL, hR] at hm
    exact hm
  · have hm := Int.mul_le_mul_of_nonneg_left hup_int hpow_nn
    have hL : intPow a S * ((S : Int) * (mixedRemovedNat d l H l : Int)) =
        (S : Int) * (intPow a S * (mixedRemovedNat d l H l : Int)) := by
      rw [← Int.mul_assoc, Int.mul_comm (intPow a S) (S : Int), Int.mul_assoc]
    have hR : intPow a S * ((H : Int) * (mixedRemovedNat d l S l : Int)) =
        (H : Int) * (intPow a S * (mixedRemovedNat d l S l : Int)) := by
      rw [← Int.mul_assoc, Int.mul_comm (intPow a S) (H : Int), Int.mul_assoc]
    rw [hL, hR] at hm
    exact hm

/-! ### E3: Block Lower-Triangular Multi-Layer Semidirect Monoid & Exact Excision -/

/-- 2x2 Block Lower-Triangular Operator [[a, 0], [c, d]] over Int
    (models inductive 2-block partition of any L x L block lower-triangular cross-layer stack). -/
structure BlockTri2 where
  a : Int
  c : Int
  d : Int
  deriving DecidableEq

def BlockTri2.id : BlockTri2 := ⟨1, 0, 1⟩

def BlockTri2.mul (m2 m1 : BlockTri2) : BlockTri2 :=
  ⟨m2.a * m1.a, m2.c * m1.a + m2.d * m1.c, m2.d * m1.d⟩

def BlockTri2.act (m : BlockTri2) (v : Int × Int) : Int × Int :=
  (m.a * v.1, m.c * v.1 + m.d * v.2)

/-- Theorem E3-1: Block lower-triangular multiplication is strictly associative. -/
theorem blockTri2_mul_assoc (m3 m2 m1 : BlockTri2) :
    BlockTri2.mul (BlockTri2.mul m3 m2) m1 = BlockTri2.mul m3 (BlockTri2.mul m2 m1) := by
  cases m3 with | mk a3 c3 d3 =>
  cases m2 with | mk a2 c2 d2 =>
  cases m1 with | mk a1 c1 d1 =>
  simp only [BlockTri2.mul, BlockTri2.mk.injEq]
  refine ⟨Int.mul_assoc a3 a2 a1, ?_, Int.mul_assoc d3 d2 d1⟩
  rw [Int.add_mul, Int.mul_add, Int.mul_assoc c3 a2 a1, Int.mul_assoc d3 c2 a1, Int.mul_assoc d3 d2 c1]
  omega

theorem blockTri2_id_mul (m : BlockTri2) : BlockTri2.mul BlockTri2.id m = m := by
  cases m; simp [BlockTri2.mul, BlockTri2.id]

theorem blockTri2_mul_id (m : BlockTri2) : BlockTri2.mul m BlockTri2.id = m := by
  cases m; simp [BlockTri2.mul, BlockTri2.id]

private theorem blockTri2_act_id (v : Int × Int) : BlockTri2.act BlockTri2.id v = v := by
  cases v; simp [BlockTri2.act, BlockTri2.id]

private theorem blockTri2_act_add (m : BlockTri2) (u v : Int × Int) :
    BlockTri2.act m (u.1 + v.1, u.2 + v.2) =
      ((BlockTri2.act m u).1 + (BlockTri2.act m v).1,
       (BlockTri2.act m u).2 + (BlockTri2.act m v).2) := by
  cases m with | mk a c d =>
  cases u with | mk u1 u2 =>
  cases v with | mk v1 v2 =>
  simp only [BlockTri2.act, Prod.mk.injEq]
  constructor
  · exact Int.mul_add a u1 v1
  · rw [Int.mul_add c u1 v1, Int.mul_add d u2 v2]
    omega

private theorem blockTri2_act_mul (m2 m1 : BlockTri2) (v : Int × Int) :
    BlockTri2.act (BlockTri2.mul m2 m1) v = BlockTri2.act m2 (BlockTri2.act m1 v) := by
  cases m2 with | mk a2 c2 d2 =>
  cases m1 with | mk a1 c1 d1 =>
  cases v with | mk v1 v2 =>
  simp only [BlockTri2.mul, BlockTri2.act, Prod.mk.injEq]
  constructor
  · exact Int.mul_assoc a2 a1 v1
  · rw [Int.add_mul, Int.mul_add, Int.mul_assoc c2 a1 v1, Int.mul_assoc d2 c1 v1, Int.mul_assoc d2 d1 v2]
    omega

/-- Lifted Multi-Layer Affine Semidirect Monoid Element (M, b). -/
structure AffineTri2 where
  m : BlockTri2
  b : Int × Int
  deriving DecidableEq

def AffineTri2.id : AffineTri2 := ⟨BlockTri2.id, (0, 0)⟩

/-- Semidirect monoid composition: apply p1 THEN p2. -/
def AffineTri2.comp (p2 p1 : AffineTri2) : AffineTri2 :=
  let mb := BlockTri2.act p2.m p1.b
  ⟨BlockTri2.mul p2.m p1.m, (mb.1 + p2.b.1, mb.2 + p2.b.2)⟩

def AffineTri2.eval (p : AffineTri2) (z : Int × Int) : Int × Int :=
  let mz := BlockTri2.act p.m z
  (mz.1 + p.b.1, mz.2 + p.b.2)

/-- Theorem E3-2 (Lifted Multi-Layer Monoid Associativity):
    Enables balanced O(log T) segment-tree composition across coupled layers simultaneously. -/
theorem affineTri2_comp_assoc (p3 p2 p1 : AffineTri2) :
    AffineTri2.comp (AffineTri2.comp p3 p2) p1 =
      AffineTri2.comp p3 (AffineTri2.comp p2 p1) := by
  cases p3 with | mk m3 b3 =>
  cases p2 with | mk m2 b2 =>
  cases p1 with | mk m1 b1 =>
  simp only [AffineTri2.comp, AffineTri2.mk.injEq]
  refine ⟨blockTri2_mul_assoc m3 m2 m1, ?_⟩
  rw [blockTri2_act_mul m3 m2 b1, blockTri2_act_add m3 (BlockTri2.act m2 b1) b2]
  simp only [Prod.mk.injEq]
  constructor <;> omega

theorem affineTri2_comp_id_left (p : AffineTri2) :
    AffineTri2.comp AffineTri2.id p = p := by
  cases p with | mk m b =>
  cases b with | mk b1 b2 =>
  simp only [AffineTri2.comp, AffineTri2.id, blockTri2_id_mul, blockTri2_act_id, Int.add_zero]

theorem affineTri2_comp_id_right (p : AffineTri2) :
    AffineTri2.comp p AffineTri2.id = p := by
  cases p with | mk m b =>
  cases m with | mk a c d =>
  cases b with | mk b1 b2 =>
  simp only [AffineTri2.comp, AffineTri2.id, BlockTri2.mul, BlockTri2.id, BlockTri2.act,
             Int.mul_zero, Int.add_zero, Int.zero_add, Int.mul_one]

/-- Theorem E3-3 (Monoid Action Homomorphism):
    Evaluating the composed monoid element equals sequential multi-layer rollout. -/
theorem affineTri2_eval_comp (p2 p1 : AffineTri2) (z : Int × Int) :
    AffineTri2.eval (AffineTri2.comp p2 p1) z = AffineTri2.eval p2 (AffineTri2.eval p1 z) := by
  cases p2 with | mk m2 b2 =>
  cases p1 with | mk m1 b1 =>
  simp only [AffineTri2.comp, AffineTri2.eval]
  rw [blockTri2_act_mul m2 m1 z, blockTri2_act_add m2 (BlockTri2.act m1 z) b1]
  simp only [Prod.mk.injEq]
  constructor <;> omega

/-- Sequential fold of a list of lifted multi-layer monoid elements. -/
def foldAffine : List AffineTri2 → AffineTri2
  | [] => AffineTri2.id
  | p :: ps => AffineTri2.comp (foldAffine ps) p

private theorem foldAffine_append :
    ∀ (xs ys : List AffineTri2),
      foldAffine (xs ++ ys) = AffineTri2.comp (foldAffine ys) (foldAffine xs)
  | [], ys => by simp [foldAffine, affineTri2_comp_id_right]
  | x :: xs, ys => by
      simp only [List.cons_append, foldAffine, foldAffine_append xs ys]
      exact affineTri2_comp_assoc (foldAffine ys) (foldAffine xs) x

private theorem foldAffine_replicate_id :
    ∀ n : Nat, foldAffine (List.replicate n AffineTri2.id) = AffineTri2.id
  | 0 => rfl
  | n + 1 => by
      simp only [List.replicate_succ, foldAffine, foldAffine_replicate_id n, affineTri2_comp_id_left]

/-- Theorem E3-4 (Exact Zero-Residual Multi-Layer Excision):
    Replacing any span of length n inside the lifted L-layer block-triangular monoid
    with identity elements (I, 0) equals the exact counterfactual rollout with the span deleted. -/
theorem affineTri2_excision_exact_eq_counterfactual
    (pref suf : List AffineTri2) (n : Nat) :
    foldAffine (pref ++ List.replicate n AffineTri2.id ++ suf) = foldAffine (pref ++ suf) := by
  rw [foldAffine_append, foldAffine_append, foldAffine_replicate_id, affineTri2_comp_id_left,
      foldAffine_append]

/-- Theorem E3-5 (Local-Window Boundary Isolation):
    For causal local stem width W >= 1 and excised span [l, r), every suffix position
    t >= r + (W - 1) has its causal receptive field [t - (W - 1), t] strictly >= r,
    so at most W - 1 boundary leaves require local re-evaluation during excision. -/
theorem local_window_boundary_isolation (W r t : Nat) (_hW : 1 ≤ W) (ht : r + (W - 1) ≤ t) :
    r ≤ t - (W - 1) := by
  omega

/-! #### Dimension-Independent Arbitrary-L Lower-Triangular Causality & Arbitrary-Span Excision -/

/-- Semantic lower-triangular causality on an arbitrary L-layer state space `Fin L → V`:
    layer i of `f x` depends exclusively on layers `j ≤ i` of `x`. -/
def LowerCausal {L : Nat} {V : Type} (f : (Fin L → V) → (Fin L → V)) : Prop :=
  ∀ (i : Fin L) (x y : Fin L → V), (∀ j : Fin L, j.val ≤ i.val → x j = y j) → f x i = f y i

/-- Theorem E3-6: Identity preserves lower-triangular causality for arbitrary L. -/
theorem lowerCausal_id {L : Nat} {V : Type} : LowerCausal (fun x : Fin L → V => x) := by
  intro i x y hxy
  exact hxy i (Nat.le_refl i.val)

/-- Theorem E3-7: Lower-triangular causal operators are closed under composition for arbitrary L. -/
theorem lowerCausal_comp {L : Nat} {V : Type} {g f : (Fin L → V) → (Fin L → V)}
    (hg : LowerCausal g) (hf : LowerCausal f) : LowerCausal (fun x => g (f x)) := by
  intro i x y hxy
  apply hg i (f x) (f y)
  intro j hji
  apply hf j x y
  intro k hkj
  exact hxy k (Nat.le_trans hkj hji)

/-- Chronological sequential rollout of a list of state transitions. -/
def rollout {S : Type} : List (S → S) → S → S
  | [], z => z
  | f :: fs, z => rollout fs (f z)

/-- Theorem E3-8 (Rollout Concatenation Homomorphism):
    Sequential rollout over concatenated operator lists equals staged rollout. -/
theorem rollout_append {S : Type} :
    ∀ (xs ys : List (S → S)) (z : S), rollout (xs ++ ys) z = rollout ys (rollout xs z)
  | [], _, _ => rfl
  | _ :: xs, ys, _ => rollout_append xs ys _

/-- Counterfactual sequence obtained by deleting span `[l, r)` from `seq`. -/
def compactSeq {X : Type} (seq : Nat → X) (l r : Nat) (i : Nat) : X :=
  if i < l then seq i else seq (i + (r - l))

/-- Causal width-W local window ending at position t, with left padding `pad`. -/
def causalWindow {X : Type} (pad : X) (seq : Nat → X) (W t : Nat) (w : Fin W) : X :=
  if w.val ≤ t then seq (t - w.val) else pad

private theorem localStem_prefix_eq {X : Type} (pad : X) (seq : Nat → X) (W l r t : Nat)
    (ht : t < l) :
    causalWindow pad (compactSeq seq l r) W t = causalWindow pad seq W t := by
  funext w
  simp only [causalWindow, compactSeq]
  split
  · have hlt : t - w.val < l := by omega
    simp [hlt]
  · rfl

/-- Theorem E3-9 (Local-Stem Suffix Shift Invariance):
    For causal width W >= 1 and excised span [l, r), every suffix offset j >= W - 1 has identical
    causal width-W windows in the compacted sequence at l + j and original sequence at r + j. -/
theorem localStem_suffix_shift {X : Type} (pad : X) (seq : Nat → X) (W l r j : Nat)
    (hlr : l ≤ r) (hj : W - 1 ≤ j) :
    causalWindow pad (compactSeq seq l r) W (l + j) = causalWindow pad seq W (r + j) := by
  funext w
  simp only [causalWindow, compactSeq]
  have hw : w.val ≤ j := by omega
  have h1 : w.val ≤ l + j := by omega
  have h2 : w.val ≤ r + j := by omega
  simp only [h1, h2, ↓reduceIte]
  have hnotlt : ¬(l + j - w.val < l) := by omega
  simp only [hnotlt, ↓reduceIte]
  have hidx : l + j - w.val + (r - l) = r + j - w.val := by omega
  rw [hidx]

/-- Chronological list of `n` step operators starting at index `a`. -/
def rangeSteps {S : Type} (stepOf : Nat → S → S) : Nat → Nat → List (S → S)
  | _, 0 => []
  | a, n + 1 => stepOf a :: rangeSteps stepOf (a + 1) n

private theorem rangeSteps_add {S : Type} (stepOf : Nat → S → S) (a m : Nat) :
    ∀ n : Nat, rangeSteps stepOf a (m + n) = rangeSteps stepOf a m ++ rangeSteps stepOf (a + m) n := by
  induction m generalizing a with
  | zero =>
      intro n
      simp [rangeSteps]
  | succ m ih =>
      intro n
      have h1 : m + 1 + n = (m + n) + 1 := by omega
      have h2 : a + (m + 1) = a + 1 + m := by omega
      rw [h1, rangeSteps, ih (a + 1) n, h2]
      rfl

private theorem rangeSteps_congr {S : Type} (f g : Nat → S → S) :
    ∀ (n a b : Nat), (∀ k : Nat, k < n → f (a + k) = g (b + k)) →
      rangeSteps f a n = rangeSteps g b n
  | 0, _, _, _ => rfl
  | n + 1, a, b, hfg => by
      simp only [rangeSteps]
      have h0 : f a = g b := by
        have := hfg 0 (Nat.zero_lt_succ n)
        simpa using this
      rw [h0]
      congr 1
      apply rangeSteps_congr f g n (a + 1) (b + 1)
      intro k hk
      have := hfg (k + 1) (by omega)
      have ha : a + (k + 1) = a + 1 + k := by omega
      have hb : b + (k + 1) = b + 1 + k := by omega
      rw [ha, hb] at this
      exact this

/-- Theorem E3-10 (Arbitrary-Span Exact Multi-Layer Excision):
    For any state space S (e.g., `Fin L → V` for arbitrary depth L), any initial state `z0`,
    any causal stem width W >= 1, and any valid span `0 ≤ l ≤ r ≤ T` (aligned or unaligned,
    including empty, full, prefix, suffix, and `T - r < W - 1`), the full counterfactual rollout
    on `X' = X[0..l) ++ X[r..T)` equals the 3-product composition:
      `P_X(r + B, T) ∘ P_{X'}(l, l + B) ∘ P_X(0, l)` with `B = min(W - 1, T - r)`. -/
theorem arbitrarySpan_excision_exact {X S : Type} (pad : X) (seq : Nat → X)
    (W : Nat) (stepFromWindow : (Fin W → X) → (S → S))
    (T l r : Nat) (hlr : l ≤ r) (hrT : r ≤ T) (z0 : S) :
    let origStep := fun t => stepFromWindow (causalWindow pad seq W t)
    let cfStep := fun t => stepFromWindow (causalWindow pad (compactSeq seq l r) W t)
    let B := Nat.min (W - 1) (T - r)
    rollout (rangeSteps cfStep 0 (T - (r - l))) z0 =
      rollout (rangeSteps origStep (r + B) (T - (r + B)))
        (rollout (rangeSteps cfStep l B)
          (rollout (rangeSteps origStep 0 l) z0)) := by
  intro origStep cfStep B
  have hB_le_suf : B ≤ T - r := Nat.min_le_right (W - 1) (T - r)
  have hlen : T - (r - l) = l + (B + (T - (r + B))) := by omega
  rw [hlen, rangeSteps_add cfStep 0 l (B + (T - (r + B))),
      rangeSteps_add cfStep (0 + l) B (T - (r + B))]
  simp only [Nat.zero_add]
  rw [rollout_append, rollout_append]
  have hpref : rangeSteps cfStep 0 l = rangeSteps origStep 0 l := by
    apply rangeSteps_congr cfStep origStep l 0 0
    intro k hk
    simp only [Nat.zero_add, cfStep, origStep]
    rw [localStem_prefix_eq pad seq W l r k hk]
  have hsuf : rangeSteps cfStep (l + B) (T - (r + B)) =
      rangeSteps origStep (r + B) (T - (r + B)) := by
    apply rangeSteps_congr cfStep origStep (T - (r + B)) (l + B) (r + B)
    intro k hk
    have hB_eq : B = W - 1 := by
      by_cases hmin : W - 1 ≤ T - r
      · exact Nat.min_eq_left hmin
      · have hB_tr : B = T - r := Nat.min_eq_right (by omega)
        omega
    have hB : W - 1 ≤ B + k := by omega
    have h1 : l + B + k = l + (B + k) := by omega
    have h2 : r + B + k = r + (B + k) := by omega
    simp only [cfStep, origStep, h1, h2]
    rw [localStem_suffix_shift pad seq W l r (B + k) hlr hB]
  rw [hpref, hsuf]

/-! #### Iterative Bottom-Up Segment-Tree Canonical Cover Complexity Bound -/

/-- Exact node count visited by the iterative bottom-up segment-tree query on `[lo, hi)`
    for `fuel` levels (matches the executable query loop). -/
def coverNodes : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | fuel + 1, lo, hi =>
      if lo < hi then
        let addL := if lo % 2 = 1 then 1 else 0
        let addR := if hi % 2 = 1 then 1 else 0
        addL + addR + coverNodes fuel ((lo + addL) / 2) ((hi - addR) / 2)
      else 0

private theorem prefixCover_bound :
    ∀ (h l : Nat), l ≤ 2 ^ h → coverNodes (h + 1) (2 ^ h) (2 ^ h + l) ≤ h + 1
  | 0, l, hl => by
      have hcases : l = 0 ∨ l = 1 := by omega
      rcases hcases with rfl | rfl <;> decide
  | h + 1, l, hl => by
      have hpow : 2 ^ (h + 1) = 2 * 2 ^ h := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [coverNodes]
      by_cases hlt : 2 ^ (h + 1) < 2 ^ (h + 1) + l
      · have hnotoddL : ¬(2 ^ (h + 1) % 2 = 1) := by omega
        simp only [hlt, hnotoddL, ↓reduceIte, Nat.add_zero, Nat.zero_add]
        have hlo : 2 ^ (h + 1) / 2 = 2 ^ h := by omega
        rw [hlo]
        by_cases hodd : (2 ^ (h + 1) + l) % 2 = 1
        · simp only [hodd, ↓reduceIte]
          have hhi : (2 ^ (h + 1) + l - 1) / 2 = 2 ^ h + l / 2 := by omega
          rw [hhi]
          have ih := prefixCover_bound h (l / 2) (by omega)
          omega
        · simp only [hodd, ↓reduceIte, Nat.sub_zero, Nat.zero_add]
          have hhi : (2 ^ (h + 1) + l) / 2 = 2 ^ h + l / 2 := by omega
          rw [hhi]
          have ih := prefixCover_bound h (l / 2) (by omega)
          omega
      · simp only [hlt, ↓reduceIte]
        omega

private theorem suffixCover_bound :
    ∀ (h a : Nat), a ≤ 2 ^ h → coverNodes (h + 1) (2 ^ h + a) (2 ^ (h + 1)) ≤ h + 1
  | 0, a, ha => by
      have hcases : a = 0 ∨ a = 1 := by omega
      rcases hcases with rfl | rfl <;> decide
  | h + 1, a, ha => by
      have hpow1 : 2 ^ (h + 1) = 2 * 2 ^ h := by
        rw [Nat.pow_succ, Nat.mul_comm]
      have hpow2 : 2 ^ (h + 2) = 2 * 2 ^ (h + 1) := by
        rw [Nat.pow_succ, Nat.mul_comm]
      rw [coverNodes]
      by_cases hlt : 2 ^ (h + 1) + a < 2 ^ (h + 2)
      · have hnotoddR : ¬(2 ^ (h + 2) % 2 = 1) := by omega
        simp only [hlt, hnotoddR, ↓reduceIte, Nat.sub_zero, Nat.add_zero]
        have hhi : 2 ^ (h + 2) / 2 = 2 ^ (h + 1) := by omega
        rw [hhi]
        by_cases hodd : (2 ^ (h + 1) + a) % 2 = 1
        · simp only [hodd, ↓reduceIte]
          have hlo : (2 ^ (h + 1) + a + 1) / 2 = 2 ^ h + (a + 1) / 2 := by omega
          rw [hlo]
          have ih := suffixCover_bound h ((a + 1) / 2) (by omega)
          omega
        · simp only [hodd, ↓reduceIte, Nat.add_zero, Nat.zero_add]
          have hlo : (2 ^ (h + 1) + a) / 2 = 2 ^ h + a / 2 := by omega
          rw [hlo]
          have ih := suffixCover_bound h (a / 2) (by omega)
          omega
      · simp only [hlt, ↓reduceIte]
        omega

/-- Theorem E3-11 (Canonical Cover O(W + log T) Composition Bound):
    For padded tree height h (N = 2^h >= T), any prefix `[0, l)`, any identity-padded suffix `[a, N)`,
    and B = min(W - 1, T - r) regenerated boundary leaves, folding the `c_pref + B + c_suf`
    canonical cover nodes and boundary leaves requires at most `2 * h + B + 1` nontrivial
    affine compositions (since `total_nodes - 1 <= 2 * h + B + 1`). -/
theorem canonicalCover_composition_bound (h l a B : Nat) (hl : l ≤ 2 ^ h) (ha : a ≤ 2 ^ h) :
    (coverNodes (h + 1) (2 ^ h) (2 ^ h + l) + B + coverNodes (h + 1) (2 ^ h + a) (2 ^ (h + 1))) - 1 ≤
      2 * h + B + 1 := by
  have hp := prefixCover_bound h l hl
  have hs := suffixCover_bound h a ha
  omega

/-! #### Certified Executable Immutable Padded Segment-Tree Query & End-to-End Excision -/

/-- Identity-padded leaf sequence of capacity `2^h >= T`: leaves `< T` hold `origStep i`,
    unused leaves `>= T` hold `id`. -/
def paddedLeaf {S : Type} (T : Nat) (origStep : Nat → (S → S)) (i : Nat) : S → S :=
  if i < T then origStep i else id

/-- Cached binary segment-tree node at height `k` above leaves and 0-based level index `i`:
    `segNode leaf 0 i = leaf i`,
    `segNode leaf (k + 1) i = segNode leaf k (2*i + 1) ∘ segNode leaf k (2*i)`. -/
def segNode {S : Type} (leaf : Nat → (S → S)) : Nat → Nat → (S → S)
  | 0, i => leaf i
  | k + 1, i => fun z => segNode leaf k (2 * i + 1) (segNode leaf k (2 * i) z)

/-- Heap-addressed cached node at level `k` (`0 <= k <= h`) and heap index `p`. -/
def heapNode {S : Type} (leaf : Nat → (S → S)) (h k p : Nat) : S → S :=
  segNode leaf k (p - 2 ^ (h - k))

/-- Executable order-preserving bottom-up segment-tree canonical cover retrieval.
    Matches the exact `lo, hi` heap loop of `coverNodes` and preserves chronological
    left-to-right order (`leftItem ++ inner ++ rightItem`). -/
def queryNodesAux {S : Type} (leaf : Nat → (S → S)) (h : Nat) :
    Nat → Nat → Nat → Nat → List (S → S)
  | 0, _, _, _ => []
  | fuel + 1, k, lo, hi =>
      if lo < hi then
        let leftItem := if lo % 2 = 1 then [heapNode leaf h k lo] else []
        let rightItem := if hi % 2 = 1 then [heapNode leaf h k (hi - 1)] else []
        let lo' := (lo + if lo % 2 = 1 then 1 else 0) / 2
        let hi' := (hi - if hi % 2 = 1 then 1 else 0) / 2
        leftItem ++ queryNodesAux leaf h fuel (k + 1) lo' hi' ++ rightItem
      else []

/-- Result of an executable chronological fold, pairing the composed map with exact
    nontrivial composition count (identity/empty elided). -/
structure FoldResult (S : Type) where
  product : S → S
  compositions : Nat

/-- Executable chronological fold of a list of transformations with zero-cost empty/singleton cases. -/
def orderedFold {S : Type} : List (S → S) → FoldResult S
  | [] => ⟨id, 0⟩
  | [f] => ⟨f, 0⟩
  | f :: fs =>
      let r := orderedFold fs
      ⟨fun z => r.product (f z), r.compositions + 1⟩

/-- Theorem E3-12 (Padded Tree Node Correctness):
    Every cached node at height `k` and index `i` equals the chronological sequential rollout
    over its leaf interval `[i * 2^k, (i + 1) * 2^k)` for every initial state `z`. -/
theorem paddedTree_node_correct {S : Type} (leaf : Nat → (S → S)) :
    ∀ (k i : Nat) (z : S),
      segNode leaf k i z = rollout (rangeSteps leaf (i * 2 ^ k) (2 ^ k)) z
  | 0, i, z => by
      simp [segNode, rangeSteps, rollout]
  | k + 1, i, z => by
      simp only [segNode]
      rw [paddedTree_node_correct leaf k (2 * i) z,
          paddedTree_node_correct leaf k (2 * i + 1)]
      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
        rw [Nat.pow_succ]; omega
      have hL : i * 2 ^ (k + 1) = (2 * i) * 2 ^ k := by
        rw [Nat.pow_succ]; ac_rfl
      rw [hL, hpow, rangeSteps_add leaf (2 * i * 2 ^ k) (2 ^ k) (2 ^ k), rollout_append]
      have hR' : 2 * i * 2 ^ k + 2 ^ k = (2 * i + 1) * 2 ^ k := by
        rw [Nat.add_mul, Nat.one_mul]
      rw [hR']

/-- Theorem E3-13 (Ordered Fold Composition Count):
    Combining `n` selected factors via `orderedFold` performs exactly `n - 1` nontrivial
    compositions (under truncated natural subtraction; 0 for empty or singleton). -/
theorem orderedFold_composition_count {S : Type} :
    ∀ (fs : List (S → S)), (orderedFold fs).compositions = fs.length - 1
  | [] => rfl
  | [_] => rfl
  | _ :: g :: gs => by
      have ih := orderedFold_composition_count (g :: gs)
      simp only [orderedFold, List.length_cons] at ih ⊢
      omega

private theorem orderedFold_product_eq_rollout {S : Type} :
    ∀ (fs : List (S → S)) (z : S), (orderedFold fs).product z = rollout fs z
  | [], _ => rfl
  | [_], _ => rfl
  | f :: g :: gs, z => by
      simp only [orderedFold, rollout]
      exact orderedFold_product_eq_rollout (g :: gs) (f z)

/-- Theorem E3-14 (Exact Cover-Node Count Correspondence):
    The executable retrieval `queryNodesAux` selects the exact number of cached nodes
    counted by `coverNodes`. -/
theorem paddedTree_query_cover_count {S : Type} (leaf : Nat → (S → S)) (h : Nat) :
    ∀ (fuel k lo hi : Nat),
      (queryNodesAux leaf h fuel k lo hi).length = coverNodes fuel lo hi
  | 0, _, _, _ => rfl
  | fuel + 1, k, lo, hi => by
      rw [queryNodesAux, coverNodes]
      by_cases hlt : lo < hi
      · simp only [hlt, ↓reduceIte, List.length_append]
        rw [paddedTree_query_cover_count leaf h fuel (k + 1)]
        by_cases hL : lo % 2 = 1 <;> by_cases hR : hi % 2 = 1 <;> simp [hL, hR] <;> omega
      · simp [hlt]

private theorem rollout_pair_level {S : Type} (leaf : Nat → (S → S)) (k : Nat) :
    ∀ (n a : Nat) (z : S),
      rollout (rangeSteps (segNode leaf (k + 1)) a n) z =
        rollout (rangeSteps (segNode leaf k) (2 * a) (2 * n)) z
  | 0, _, _ => rfl
  | n + 1, a, z => by
      have h2n : 2 * (n + 1) = 2 + 2 * n := by omega
      have h2a : 2 * a + 2 = 2 * (a + 1) := by omega
      rw [rangeSteps, rollout, h2n, rangeSteps_add (segNode leaf k) (2 * a) 2 (2 * n),
          rollout_append, h2a]
      simp only [rangeSteps, rollout, segNode]
      exact rollout_pair_level leaf k n (a + 1) _

private theorem queryNodesAux_level_exact {S : Type} (leaf : Nat → (S → S)) (h : Nat) :
    ∀ (fuel k lo hi : Nat) (z : S),
      k ≤ h → k + fuel = h + 1 →
      2 ^ (h - k) ≤ lo → lo ≤ hi → hi ≤ 2 ^ (h - k + 1) →
      rollout (queryNodesAux leaf h fuel k lo hi) z =
        rollout (rangeSteps (segNode leaf k) (lo - 2 ^ (h - k)) (hi - lo)) z
  | 0, k, _, _, _, hk, hkf, _, _, _ => by
      omega
  | fuel + 1, k, lo, hi, z, hk, hkf, hlo_ge, hlo_le, hhi_le => by
      rw [queryNodesAux]
      by_cases hlt : lo < hi
      · simp only [hlt, ↓reduceIte]
        rw [rollout_append, rollout_append]
        by_cases hk_eq : k = h
        · subst hk_eq
          have hfuel0 : fuel = 0 := by omega
          subst hfuel0
          have hpow0 : 2 ^ (k - k) = 1 := by simp
          have hpow1 : 2 ^ (k - k + 1) = 2 := by simp
          have hlo1 : lo = 1 := by omega
          have hhi2 : hi = 2 := by omega
          subst hlo1; subst hhi2
          simp [queryNodesAux, heapNode, rangeSteps, rollout]
        · have hk_lt : k < h := by omega
          have hhk : h - k = (h - (k + 1)) + 1 := by omega
          have hpow_hk : 2 ^ (h - k) = 2 * 2 ^ (h - (k + 1)) := by
            rw [hhk, Nat.pow_succ, Nat.mul_comm]
          have hpow_hk1 : 2 ^ (h - k + 1) = 2 * 2 ^ (h - (k + 1) + 1) := by
            have : h - k + 1 = (h - (k + 1) + 1) + 1 := by omega
            rw [this, Nat.pow_succ, Nat.mul_comm]
          have hlo'_lo : 2 ^ (h - (k + 1)) ≤ (lo + if lo % 2 = 1 then 1 else 0) / 2 := by
            by_cases hL : lo % 2 = 1 <;> simp [hL] <;> omega
          have hlo'_hi : (lo + if lo % 2 = 1 then 1 else 0) / 2 ≤
              (hi - if hi % 2 = 1 then 1 else 0) / 2 := by
            by_cases hL : lo % 2 = 1 <;> by_cases hR : hi % 2 = 1 <;> simp [hL, hR] <;> omega
          have hhi'_le : (hi - if hi % 2 = 1 then 1 else 0) / 2 ≤ 2 ^ (h - (k + 1) + 1) := by
            by_cases hR : hi % 2 = 1 <;> simp [hR] <;> omega
          have ih := queryNodesAux_level_exact leaf h fuel (k + 1)
            ((lo + if lo % 2 = 1 then 1 else 0) / 2)
            ((hi - if hi % 2 = 1 then 1 else 0) / 2)
            (rollout (if lo % 2 = 1 then [heapNode leaf h k lo] else []) z)
            (by omega) (by omega) hlo'_lo hlo'_hi hhi'_le
          rw [ih, rollout_pair_level leaf k]
          let addL := if lo % 2 = 1 then 1 else 0
          let addR := if hi % 2 = 1 then 1 else 0
          have hstart : 2 * ((lo + addL) / 2 - 2 ^ (h - (k + 1))) = (lo - 2 ^ (h - k)) + addL := by
            dsimp only [addL]; by_cases hL : lo % 2 = 1 <;> simp [hL] <;> omega
          have hmidlen : 2 * ((hi - addR) / 2 - (lo + addL) / 2) = (hi - lo) - addL - addR := by
            dsimp only [addL, addR]; by_cases hL : lo % 2 = 1 <;> by_cases hR : hi % 2 = 1 <;> simp [hL, hR] <;> omega
          have htot : hi - lo = addL + (((hi - lo) - addL - addR) + addR) := by
            dsimp only [addL, addR]; by_cases hL : lo % 2 = 1 <;> by_cases hR : hi % 2 = 1 <;> simp [hL, hR] <;> omega
          change rollout (if hi % 2 = 1 then [heapNode leaf h k (hi - 1)] else [])
              (rollout (rangeSteps (segNode leaf k) (2 * ((lo + addL) / 2 - 2 ^ (h - (k + 1))))
                (2 * ((hi - addR) / 2 - (lo + addL) / 2)))
                (rollout (if lo % 2 = 1 then [heapNode leaf h k lo] else []) z)) = _
          rw [hstart, hmidlen]
          have hsplit_rhs :
              rollout (rangeSteps (segNode leaf k) (lo - 2 ^ (h - k)) (hi - lo)) z =
                rollout (rangeSteps (segNode leaf k) ((lo - 2 ^ (h - k)) + addL + ((hi - lo) - addL - addR)) addR)
                  (rollout (rangeSteps (segNode leaf k) ((lo - 2 ^ (h - k)) + addL) ((hi - lo) - addL - addR))
                    (rollout (rangeSteps (segNode leaf k) (lo - 2 ^ (h - k)) addL) z)) := by
            have h1 := congrArg (fun n => rollout (rangeSteps (segNode leaf k) (lo - 2 ^ (h - k)) n) z) htot
            rw [rangeSteps_add (segNode leaf k) (lo - 2 ^ (h - k)) addL _,
                rangeSteps_add (segNode leaf k) ((lo - 2 ^ (h - k)) + addL) ((hi - lo) - addL - addR) addR,
                rollout_append, rollout_append] at h1
            exact h1
          rw [hsplit_rhs]
          have hleft_eq :
              rollout (if lo % 2 = 1 then [heapNode leaf h k lo] else []) z =
                rollout (rangeSteps (segNode leaf k) (lo - 2 ^ (h - k)) addL) z := by
            by_cases hL : lo % 2 = 1
            · simp [addL, hL, heapNode, rangeSteps, rollout]
            · simp [addL, hL, rangeSteps, rollout]
          rw [hleft_eq]
          have hright_idx : (lo - 2 ^ (h - k)) + addL + ((hi - lo) - addL - addR) =
              hi - addR - 2 ^ (h - k) := by
            dsimp only [addL, addR]; by_cases hL : lo % 2 = 1 <;> by_cases hR : hi % 2 = 1 <;> simp [hL, hR] <;> omega
          rw [hright_idx]
          by_cases hR : hi % 2 = 1
          · have hR1 : addR = 1 := by simp [addR, hR]
            simp only [hR, ↓reduceIte, hR1, heapNode, rangeSteps, rollout]
          · have hR0 : addR = 0 := by simp [addR, hR]
            simp [hR, hR0, rangeSteps, rollout]
      · have heq : hi - lo = 0 := by omega
        simp [hlt, heq, rangeSteps, rollout]

/-- Theorem E3-15 (Executable Padded-Tree Range Query Exactness):
    For any height `h`, any leaf map `leaf`, any valid half-open range `0 ≤ a ≤ b ≤ 2^h`,
    and every initial state `z`, the executable bottom-up tree query equals the exact
    chronological sequential rollout over `[a, b)`. -/
theorem paddedTree_query_exact {S : Type} (leaf : Nat → (S → S)) (h a b : Nat)
    (hab : a ≤ b) (hb : b ≤ 2 ^ h) (z : S) :
    rollout (queryNodesAux leaf h (h + 1) 0 (2 ^ h + a) (2 ^ h + b)) z =
      rollout (rangeSteps leaf a (b - a)) z := by
  have hpow1 : 2 ^ (h - 0 + 1) = 2 ^ h + 2 ^ h := by
    simp only [Nat.sub_zero, Nat.pow_succ]; omega
  have hres := queryNodesAux_level_exact leaf h (h + 1) 0 (2 ^ h + a) (2 ^ h + b) z
    (Nat.zero_le h) (by omega) (by omega) (by omega) (by omega)
  have h1 : 2 ^ h + a - 2 ^ (h - 0) = a := by simp
  have h2 : 2 ^ h + b - (2 ^ h + a) = b - a := by omega
  rw [h1, h2] at hres
  have hseg0 : segNode leaf 0 = leaf := rfl
  rw [hseg0] at hres
  exact hres

private theorem rollout_rangeSteps_id {S : Type} (leaf : Nat → (S → S)) :
    ∀ (n a : Nat) (z : S), (∀ k, k < n → leaf (a + k) = id) →
      rollout (rangeSteps leaf a n) z = z
  | 0, _, _, _ => rfl
  | n + 1, a, z, hid => by
      simp only [rangeSteps, rollout]
      have h0 : leaf a = id := by simpa using hid 0 (Nat.zero_lt_succ n)
      rw [h0]
      apply rollout_rangeSteps_id leaf n (a + 1) z
      intro k hk
      have := hid (k + 1) (by omega)
      have hidx : a + (k + 1) = a + 1 + k := by omega
      rw [hidx] at this
      exact this

/-- Theorem E3-16 (Identity-Padded Suffix Equivalence):
    Querying the padded suffix `[a, 2^h)` on a capacity-`2^h` tree padded with `id` on `[T, 2^h)`
    evaluates identically to the original sequential rollout on `[a, T)` for all `a ≤ T ≤ 2^h`
    and every initial state `z`. -/
theorem paddedTree_suffix_identity {S : Type} (origStep : Nat → (S → S)) (h T a : Nat)
    (haT : a ≤ T) (hT : T ≤ 2 ^ h) (z : S) :
    rollout (queryNodesAux (paddedLeaf T origStep) h (h + 1) 0 (2 ^ h + a) (2 ^ (h + 1))) z =
      rollout (rangeSteps origStep a (T - a)) z := by
  have hpow : 2 ^ (h + 1) = 2 ^ h + 2 ^ h := by rw [Nat.pow_succ]; omega
  rw [hpow, paddedTree_query_exact (paddedLeaf T origStep) h a (2 ^ h) (by omega) (Nat.le_refl _) z]
  have hlen : 2 ^ h - a = (T - a) + (2 ^ h - T) := by omega
  rw [hlen, rangeSteps_add (paddedLeaf T origStep) a (T - a) (2 ^ h - T), rollout_append]
  have hpre : rangeSteps (paddedLeaf T origStep) a (T - a) = rangeSteps origStep a (T - a) := by
    apply rangeSteps_congr (paddedLeaf T origStep) origStep (T - a) a a
    intro k hk
    have hlt : a + k < T := by omega
    simp [paddedLeaf, hlt]
  rw [hpre]
  apply rollout_rangeSteps_id (paddedLeaf T origStep) (2 ^ h - T) (a + (T - a))
  intro k _
  have hge : ¬(a + (T - a) + k < T) := by omega
  simp [paddedLeaf, hge]

private theorem rollout_lowerCausal {L : Nat} {V : Type} :
    ∀ (fs : List ((Fin L → V) → (Fin L → V))),
      (∀ f ∈ fs, LowerCausal f) → LowerCausal (fun z => rollout fs z)
  | [], _ => lowerCausal_id
  | f :: fs, hall => by
      have hf : LowerCausal f := hall f (List.mem_cons_self ..)
      have hfs : LowerCausal (fun z => rollout fs z) :=
        rollout_lowerCausal fs (fun g hg => hall g (List.mem_cons_of_mem f hg))
      change LowerCausal (fun z => rollout fs (f z))
      exact lowerCausal_comp hfs hf

private theorem segNode_lowerCausal {L : Nat} {V : Type}
    (leaf : Nat → ((Fin L → V) → (Fin L → V))) (hleaf : ∀ t, LowerCausal (leaf t)) :
    ∀ (k i : Nat), LowerCausal (segNode leaf k i)
  | 0, i => hleaf i
  | k + 1, i => by
      change LowerCausal (fun z => segNode leaf k (2 * i + 1) (segNode leaf k (2 * i) z))
      exact lowerCausal_comp (segNode_lowerCausal leaf hleaf k (2 * i + 1))
                             (segNode_lowerCausal leaf hleaf k (2 * i))

private theorem queryNodesAux_mem_lowerCausal {L : Nat} {V : Type}
    (leaf : Nat → ((Fin L → V) → (Fin L → V))) (hleaf : ∀ t, LowerCausal (leaf t)) (h : Nat) :
    ∀ (fuel k lo hi : Nat) (f : (Fin L → V) → (Fin L → V)),
      f ∈ queryNodesAux leaf h fuel k lo hi → LowerCausal f
  | 0, _, _, _, _, hmem => by simp [queryNodesAux] at hmem
  | fuel + 1, k, lo, hi, f, hmem => by
      rw [queryNodesAux] at hmem
      split at hmem
      · simp only [List.mem_append] at hmem
        rcases hmem with (hL | hM) | hR
        · split at hL
          · simp only [List.mem_singleton] at hL; subst hL; exact segNode_lowerCausal leaf hleaf k _
          · simp at hL
        · exact queryNodesAux_mem_lowerCausal leaf hleaf h fuel (k + 1) _ _ f hM
        · split at hR
          · simp only [List.mem_singleton] at hR; subst hR; exact segNode_lowerCausal leaf hleaf k _
          · simp at hR
      · simp at hmem

/-- Theorem E3-17 (Arbitrary-L Lower-Causal Preservation Through Tree Construction & Query):
    If every leaf operator is lower-causal on `Fin L → V`, then every cached tree node and
    every executable tree query result is lower-causal for arbitrary depth L. -/
theorem paddedTree_lowerCausal {L : Nat} {V : Type}
    (leaf : Nat → ((Fin L → V) → (Fin L → V))) (hleaf : ∀ t, LowerCausal (leaf t)) (h : Nat) :
    (∀ k i, LowerCausal (segNode leaf k i)) ∧
    (∀ a b, a ≤ b → b ≤ 2 ^ h →
      LowerCausal (orderedFold (queryNodesAux leaf h (h + 1) 0 (2 ^ h + a) (2 ^ h + b))).product) := by
  refine ⟨segNode_lowerCausal leaf hleaf, ?_⟩
  intro a b _ _
  have hroll : LowerCausal (fun z => rollout (queryNodesAux leaf h (h + 1) 0 (2 ^ h + a) (2 ^ h + b)) z) :=
    rollout_lowerCausal _ (fun f hf => queryNodesAux_mem_lowerCausal leaf hleaf h (h + 1) 0 _ _ f hf)
  intro i x y hxy
  rw [orderedFold_product_eq_rollout, orderedFold_product_eq_rollout]
  exact hroll i x y hxy

/-- Shared executable immutable padded segment-tree arbitrary-span excision query:
    combines cached prefix `[0, l)`, `B = min(W - 1, T - r)` reconstructed boundary leaves,
    and cached identity-padded suffix `[r + B, 2^h)` via `orderedFold`. -/
def exciseTree {X S : Type} (pad : X) (seq : Nat → X) (W : Nat)
    (stepFromWindow : (Fin W → X) → (S → S)) (h T l r : Nat) : FoldResult S :=
  let origStep := fun t => stepFromWindow (causalWindow pad seq W t)
  let cfStep := fun t => stepFromWindow (causalWindow pad (compactSeq seq l r) W t)
  let leaf := paddedLeaf T origStep
  let B := Nat.min (W - 1) (T - r)
  let prefFactors := queryNodesAux leaf h (h + 1) 0 (2 ^ h) (2 ^ h + l)
  let boundaryFactors := rangeSteps cfStep l B
  let sufFactors :=
    if r + B < T then queryNodesAux leaf h (h + 1) 0 (2 ^ h + (r + B)) (2 ^ (h + 1)) else []
  orderedFold (prefFactors ++ boundaryFactors ++ sufFactors)

/-- Theorem E3-18 (End-to-End Certified Executable Padded-Tree Excision):
    For any state space `S` (including arbitrary-depth `Fin L → V`), any initial state `z0`,
    any tree height `h` with `T ≤ 2^h`, any causal width `W`, and any valid span `0 ≤ l ≤ r ≤ T`,
    the executable `exciseTree` product equals the compacted counterfactual rollout on `X'`. -/
theorem paddedTree_excision_exact {X S : Type} (pad : X) (seq : Nat → X) (W : Nat)
    (stepFromWindow : (Fin W → X) → (S → S)) (h T l r : Nat)
    (hlr : l ≤ r) (hrT : r ≤ T) (hT : T ≤ 2 ^ h) (z0 : S) :
    let cfStep := fun t => stepFromWindow (causalWindow pad (compactSeq seq l r) W t)
    (exciseTree pad seq W stepFromWindow h T l r).product z0 =
      rollout (rangeSteps cfStep 0 (T - (r - l))) z0 := by
  intro cfStep
  dsimp only [exciseTree]
  let origStep := fun t => stepFromWindow (causalWindow pad seq W t)
  let leaf := paddedLeaf T origStep
  let B := Nat.min (W - 1) (T - r)
  have hB_le : B ≤ T - r := Nat.min_le_right (W - 1) (T - r)
  change (orderedFold (queryNodesAux leaf h (h + 1) 0 (2 ^ h) (2 ^ h + l) ++
      rangeSteps cfStep l B ++
      (if r + B < T then queryNodesAux leaf h (h + 1) 0 (2 ^ h + (r + B)) (2 ^ (h + 1)) else []))).product z0 = _
  rw [orderedFold_product_eq_rollout, rollout_append, rollout_append]
  -- 1. Prefix query equals origStep [0, l)
  have hpref_q := paddedTree_query_exact leaf h 0 l (Nat.zero_le l) (by omega) z0
  simp only [Nat.add_zero, Nat.sub_zero] at hpref_q
  have hpref_orig : rangeSteps leaf 0 l = rangeSteps origStep 0 l := by
    apply rangeSteps_congr leaf origStep l 0 0
    intro k hk
    have hlt : k < T := by omega
    simp [leaf, paddedLeaf, hlt]
  rw [hpref_q, hpref_orig]
  -- 2. Padded suffix query equals origStep [r + B, T)
  have hsuf_eq :
      rollout (if r + B < T then queryNodesAux leaf h (h + 1) 0 (2 ^ h + (r + B)) (2 ^ (h + 1)) else [])
        (rollout (rangeSteps cfStep l B) (rollout (rangeSteps origStep 0 l) z0)) =
      rollout (rangeSteps origStep (r + B) (T - (r + B)))
        (rollout (rangeSteps cfStep l B) (rollout (rangeSteps origStep 0 l) z0)) := by
    by_cases hlt : r + B < T
    · simp only [hlt, ↓reduceIte]
      exact paddedTree_suffix_identity origStep h T (r + B) (by omega) hT _
    · have hzero : T - (r + B) = 0 := by omega
      simp [hlt, hzero, rangeSteps, rollout]
  rw [hsuf_eq]
  exact (arbitrarySpan_excision_exact pad seq W stepFromWindow T l r hlr hrT z0).symm

private theorem rangeSteps_length {S : Type} (stepOf : Nat → S → S) :
    ∀ (a n : Nat), (rangeSteps stepOf a n).length = n
  | _, 0 => rfl
  | a, n + 1 => by simp [rangeSteps, rangeSteps_length stepOf (a + 1) n]

/-- Theorem E3-19 (End-to-End Certified Executable Composition Bound):
    The exact same executable query `exciseTree` performs at most `2 * h + min(W - 1, T - r) + 1`
    nontrivial affine compositions for all `0 ≤ l ≤ r ≤ T ≤ 2^h`. -/
theorem paddedTree_excision_cost {X S : Type} (pad : X) (seq : Nat → X) (W : Nat)
    (stepFromWindow : (Fin W → X) → (S → S)) (h T l r : Nat)
    (hlr : l ≤ r) (hrT : r ≤ T) (hT : T ≤ 2 ^ h) :
    (exciseTree pad seq W stepFromWindow h T l r).compositions ≤
      2 * h + Nat.min (W - 1) (T - r) + 1 := by
  dsimp only [exciseTree]
  let origStep := fun t => stepFromWindow (causalWindow pad seq W t)
  let cfStep := fun t => stepFromWindow (causalWindow pad (compactSeq seq l r) W t)
  let leaf := paddedLeaf T origStep
  let B := Nat.min (W - 1) (T - r)
  have hB_le : B ≤ T - r := Nat.min_le_right (W - 1) (T - r)
  change (orderedFold (queryNodesAux leaf h (h + 1) 0 (2 ^ h) (2 ^ h + l) ++
      rangeSteps cfStep l B ++
      (if r + B < T then queryNodesAux leaf h (h + 1) 0 (2 ^ h + (r + B)) (2 ^ (h + 1)) else []))).compositions ≤
    2 * h + B + 1
  rw [orderedFold_composition_count, List.length_append, List.length_append,
      paddedTree_query_cover_count leaf h (h + 1) 0 (2 ^ h) (2 ^ h + l),
      rangeSteps_length cfStep l B]
  have hbound := canonicalCover_composition_bound h l (r + B) B (by omega) (by omega)
  by_cases hlt : r + B < T
  · simp only [hlt, ↓reduceIte, paddedTree_query_cover_count]
    exact hbound
  · simp only [hlt, ↓reduceIte, List.length_nil, Nat.add_zero]
    omega

end ErlangMultilayerExcision
