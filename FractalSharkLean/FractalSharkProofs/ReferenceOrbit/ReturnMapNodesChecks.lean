module

import FractalSharkProofs.ReferenceOrbit.ReturnMapNodes
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapNodes

open InterpolatedReturnMap
open scoped Classical

-- The center and eight distinct nonzero observations can buy 72 bits
-- of analytic suppression given eight bits per normalized distance.
example (R : ℝ) (s : Finset ℂ) (t : ℂ) (m : s.card = 9)
    (pos : 0 < R) (near : ∀ i ∈ s, 2*‖t-i‖ * 2^8 ≤ R) :
    (∏ i ∈ s, (2*‖t-i‖/R)) ≤ 1 / (2:ℝ)^72 := by
  have h := gained_bits (fun _ => 8) pos near
  rw [show (∑ _i ∈ s, (8:ℕ)) = 72 by simp [m]] at h
  exact h

-- If each normalized gap buys at most eight bits, eight nonzero nodes
-- and the base cannot certify strictly more than 72 bits of reduction.
example (R M : ℝ) (s : Finset ℂ) (t : ℂ) (m : s.card ≤ 9)
    (pos : 0 < R) (nn : 0 ≤ M) (gap : ∀ i ∈ s, R ≤ 2*‖t-i‖ * 2^8) :
    M / (2:ℝ)^72 ≤ M * ∏ i ∈ s, (2*‖t-i‖/R) := by
  apply le_of_not_gt
  intro fits
  exact (Nat.lt_irrefl 72) (order_ceiling (k := 8) pos nn m gap fits)

-- Opposite return states collide at the squared input. They are not
-- two independent observations for purposes of the degree count.
example (x : ℂ) : ‖x*x-(-x)*(-x)‖ = 0 := by rw [square_gap]; simp

-- A two-node example where measurement error at zero is amplified.
example : 1000 < ‖weight {(0:ℂ),1} 0 1002‖ := by
  rw [crowded_pair (by norm_num : (0:ℂ) ≠ 1)]
  norm_num [show (1002:ℂ)-1 = 1001 by norm_num]

-- 32 normalized steps per complex factor product. A 48-label fit
-- exceeds the smallest block. A longer block can cover the same work.
example : 16_384 < 32 * (48 + 48 * (48+2)) ∧ 32 * (48 + 48 * (48+2)) ≤ 131_072 := by
  norm_num

-- The base at zero is not an extra correction. The larger table
-- has 128 nonzero nodes, 129 remainder factors and 16,768 products.
example : 32 * (64 + 64 * (64+2)) = 137_216 ∧
    32 * (65 + 65 * (65+2)) = 141_440 ∧
    32 * (128 + 128 * (128+2)) = 536_576 := by norm_num

-- Adding 64 distinct inputs with 8 bits each cuts the previous
-- analytic charge by 512 bits. No large powers need to be evaluated.
example (R M A x y : ℝ) (s u : Finset ℂ) (t : ℂ) (m : u.card = 64)
    (pos : 0 < R) (fresh : Disjoint s u) (near : ∀ i ∈ u, 2*‖t-i‖ * 2^8 ≤ R)
    (previous : M * (∏ i ∈ s, (2*‖t-i‖/R)) = A) (nn : 0 ≤ A)
    (cost : y-x < A - A / (2:ℝ)^512) :
    y + M * (∏ i ∈ s ∪ u, (2*‖t-i‖/R)) < x + A := by
  apply extension_saving (fun _ => 8) pos fresh near previous nn
  simpa only [Finset.sum_const, smul_eq_mul, m] using cost

-- The split is a property of a measured prefix, not a universal
-- property of a deep zoom. Even an unbounded candidate store alone
-- cannot rescue this case under the stated work rule.
example (visits cap p : ℕ) (split : p ≤ 70_899 ∨ visits ≤ 63) :
    ¬ ∃ n : ℕ, 64 < n ∧ n ≤ visits ∧ n ≤ cap ∧ 32 * (n + n * (n+2)) ≤ p := by
  rw [larger_order_iff]
  omega

-- A 65th label in a sufficiently long span crosses both boundaries.
example : ∃ n : ℕ, 64 < n ∧ n ≤ 65 ∧ n ≤ 128 ∧ 32 * (n + n * (n+2)) ≤ 141_440 := by
  rw [larger_order_iff]
  decide

#print axioms larger_order_iff
#print axioms extension_saving
#print axioms radial_remainder
#print axioms at_node
#print axioms square_gap
#print axioms squared_cluster
#print axioms deep_exchange
#print axioms gained_bits
#print axioms required_gain
#print axioms order_ceiling
#print axioms shared_products
#print axioms span_necessary
#print axioms uniform_bits
#print axioms weight_norm
#print axioms condition_bound
#print axioms data_bound
#print axioms uniform_data
#print axioms conditioned_endpoint
#print axioms added_budget
#print axioms candidate_count
#print axioms better_remainder
#print axioms crowded_pair
#print axioms observation

end FractalSharkProofs.ReferenceOrbit.ReturnMapNodes
