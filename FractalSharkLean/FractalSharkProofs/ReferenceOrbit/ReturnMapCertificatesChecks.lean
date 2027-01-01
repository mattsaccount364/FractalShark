module

import FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates

open scoped Classical

-- Two different slots cannot both pass with the same stored square.
example (node den : ℕ → ℂ) (gap error : ℕ → ℝ) (same : node 0 = node 1)
    (checks : ∀ i ∈ ({0,1} : Finset ℕ), i ≠ 0 →
      2*gap i ≤ ‖den i‖ ∧ error i < gap i ∧
      ‖(∏ j ∈ ({0,1} : Finset ℕ).erase i, (node i-node j))-den i‖ ≤ error i) :
    False := by
  have h := distinct 0 node den gap error checks
  have bad : (0:ℕ) = 1 := h (by simp) (by simp) same
  exact Nat.zero_ne_one bad

-- Neither component needs to approximate the full complex norm tightly.
example {z : ℂ} (h : 1/16 ≤ |z.im|) : 2*(1/32) ≤ ‖z‖ :=
  component_lower (abs_nonneg z.re) h (by norm_num)

#print axioms measured_gate
#print axioms prefix_upper
#print axioms component_lower
#print axioms distinct_scaled
#print axioms distinct
#print axioms shared_term
#print axioms checked_shared_term
#print axioms Correction.bound
#print axioms Remainder.bound
#print axioms Evaluation.separate
#print axioms evaluated

end FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
