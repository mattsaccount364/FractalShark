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

-- Opposite return states collide at the squared input. They are not
-- two independent observations for purposes of the degree count.
example (x : ℂ) : ‖x*x-(-x)*(-x)‖ = 0 := by rw [square_gap]; simp

-- A two-node example where measurement error at zero is amplified.
example : 1000 < ‖weight {(0:ℂ),1} 0 1002‖ := by
  rw [crowded_pair (by norm_num : (0:ℂ) ≠ 1)]
  norm_num [show (1002:ℂ)-1 = 1001 by norm_num]

#print axioms radial_remainder
#print axioms at_node
#print axioms square_gap
#print axioms squared_cluster
#print axioms gained_bits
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
