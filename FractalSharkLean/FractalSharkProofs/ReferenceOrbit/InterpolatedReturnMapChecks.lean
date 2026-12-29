module

import FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap

-- A quadratic after the first two steps fits in the weighted disk
-- without expanding the monomials or enumerating all possible inputs.
example (c : ℂ) (R : ℝ) :
    Weighted R (fun t => (c+t)*(c+t)+c) ((‖c‖+R)*(‖c‖+R)+‖c‖) :=
  .add (.mul (.add (.const c) .input) (.add (.const c) .input)) (.const c)

-- Neither a purely imaginary denominator nor nonzero uncertainty
-- changes the quotient test. An interval reaching zero fails its premise.
example (n d x y q : ℂ) (a b c : ℝ) (sep : 1/2 ≤ ‖d‖)
    (num : ‖n-x‖ ≤ a) (den : ‖d-y‖ ≤ b) (check : ‖x-y*q‖ ≤ c) :
    ‖q-n/d‖ ≤ (c+(a+b*‖q‖))/(1/2) :=
  quotient (by norm_num) sep num den check

example : proposed 141785 17726 false = (141785, []) := rejected _ _
example : 8 * (2 * 1024) ≤ (17726 : ℕ) := by decide
example (extra : ℕ) (h : extra < 14000) :
    142274 + 2048 + extra < 142274 + 17726 :=
  gpu_saving (skipped := 17726) (ordinary := 142274) (cut := 2048)
    (extra := extra) le_rfl (by decide) (by omega)

#print axioms Weighted.at_point
#print axioms Weighted.divide
#print axioms weights_one
#print axioms centered
#print axioms peel
#print axioms remainder
#print axioms squared_input
#print axioms first_step
#print axioms Disk.advance
#print axioms Disk.ordinate
#print axioms Disk.resume
#print axioms enclosed_product
#print axioms enclosed_difference
#print axioms Product.bound
#print axioms residual_bound
#print axioms denominator
#print axioms quotient
#print axioms checked_term
#print axioms term
#print axioms centered_zero
#print axioms Accumulate.bound
#print axioms endpoint_error
#print axioms Reserved.shift
#print axioms upper
#print axioms Reserved.magnitude
#print axioms Published.bound
#print axioms endpoint
#print axioms commit
#print axioms capture_layout
#print axioms rejected
#print axioms committed_indices
#print axioms cut_cost
#print axioms charged_cuts
#print axioms gpu_saving

end FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
