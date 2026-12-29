module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridJet

open FeatureEndpoint

-- A nonzero slope cannot make up for coincident observed values.
example : ¬ IsUnit (variableAt 0) := by rw [unit_iff]; simp [variableAt]

example (c : ℂ) : run c (exactJet c 11) [0,7,3] = exactJet c 24 :=
  run_exact c [0,7,3] 11

example : (exactJet (-1) 1).q ≠ (exactJet (-1) 3).q := by
  rw [curvature_matters.2.2.1,curvature_matters.2.2.2]
  norm_num

#print axioms same
#print axioms nilpotent
#print axioms reciprocal_mul
#print axioms unit_iff
#print axioms add_data
#print axioms mul_data
#print axioms sub_data
#print axioms sub_value
#print axioms step_eq
#print axioms square_data
#print axioms response_zero
#print axioms response_exact
#print axioms run_exact
#print axioms whole_derivatives
#print axioms rebase
#print axioms fixed_shift
#print axioms at_return
#print axioms curvature_matters

end FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
