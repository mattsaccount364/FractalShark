module

import FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
import Mathlib.Tactic.NormNum

/-! Executable and algebraic regression checks for the return shortcuts. -/
namespace FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap

-- Identical stored orbit values do not justify copying the incoming slope.
example : 2 * (1/4 : ℚ) * 8 = 4 := by norm_num

-- The strict gap test can reject a disk centered exactly at a midpoint.
example (r : ℝ) (h : 0 ≤ r) : ¬ r < (1 + (1/2 : ℝ)) - (1 + 1/2) := by
  simpa only [sub_self, not_lt] using h

-- A double node makes the fitting determinant zero.
example (t : ℂ) : t*t*(t-t) = 0 := by simp

-- The first successful prefix accounts for z1 through z_(3p).
example : 3*16045 + 53*(16045-1) + 53 = 898520 := by decide

-- The early handoff covers more than the arithmetic remainder.
example : 58*8571 + 51888 = 549006 := by decide
example : 549006 % 8571 = 462 := by decide
example : publish .existing 42 true true false true = some ⟨42,false⟩ := by rfl
example : publish .recovered 42 false true false true = none := by rfl
example : publish .proposed 42 true true true true = none := by rfl

#print axioms rebase
#print axioms displacement
#print axioms enclose_step
#print axioms advance
#print axioms step_noise
#print axioms pair_noise
#print axioms coefficient_bounds
#print axioms prefix_enclosure
#print axioms closed_block
#print axioms polynomial_part
#print axioms interpolation
#print axioms weight_bound
#print axioms interpolation_bound
#print axioms slope_bound
#print axioms horner_grid
#print axioms node_error
#print axioms square_disk
#print axioms endpoint_error
#print axioms same_exit
#print axioms lost_digit
#print axioms no_word_predictor
#print axioms replay
#print axioms moving_horner
#print axioms block_partials
#print axioms block_slope
#print axioms entry_derivative
#print axioms correction_bound
#print axioms certified_root
#print axioms consume_append
#print axioms pipeline_eq
#print axioms integer_root
#print axioms shifted_jet
#print axioms shifted_block
#print axioms coefficient_product
#print axioms truncation
#print axioms term_slope
#print axioms shifted_tail_step
#print axioms tail_run
#print axioms block_and_tail
#print axioms repeated_shift
#print axioms complete_shift
#print axioms slope_veto
#print axioms agreement_needs_check
#print axioms fresh_on_failure
#print axioms publication_gate
#print axioms published_root

end FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
