module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm

open FeatureEndpoint NewtonHybridJet

example : size 1 ((variableAt 0)^2) = 1 := by
  rw [critical 1 (show (variableAt 0).z = 0 from rfl)]
  simp [variableAt]

-- Equal values with unequal slopes are *not* valid distinct nodes.
example : ¬ ∃ b, Separator 1 (variableAt 0 - scalar 0) b := by
  rw [separation_iff (by norm_num)]
  simp [variableAt, scalar]

example (r : ℝ) (h : 0 ≤ r) : Separator r (scalar 2) 2 := by
  apply diagonal h (by norm_num)
  change 2 + size r (scalar 2 - scalar 2) ≤ ‖(2 : ℂ)‖
  simp

#print axioms nonneg
#print axioms zero
#print axioms on_scalar
#print axioms one
#print axioms parameter
#print axioms opposite
#print axioms value
#print axioms slope
#print axioms curvature
#print axioms triangle
#print axioms sub
#print axioms symm
#print axioms via
#print axioms add_error
#print axioms product
#print axioms scaling
#print axioms square
#print axioms critical
#print axioms square_error
#print axioms diagonal
#print axioms precondition
#print axioms Separator.residual
#print axioms Separator.observed
#print axioms from_components
#print axioms components
#print axioms separation_iff

end FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
