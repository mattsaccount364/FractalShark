module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm

example (r R : ℝ) (x y : Jet) : factor r R x [y,x] = 0 := by simp [factor]

-- A moving target and a moving interpolation node.
example (a b : ℂ) (ne : a ≠ b) (u v t : Jet) :
    interpolate [scalar a,variableAt b] (fun s => u+v*s) t = u+v*t :=
  linear _ _ _ _ _ ne

#print axioms Weighted.at_point
#print axioms Weighted.divide
#print axioms from_samples
#print axioms peel
#print axioms factor_nonneg
#print axioms remainder
#print axioms translate
#print axioms centered
#print axioms geometric
#print axioms linear

end FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
