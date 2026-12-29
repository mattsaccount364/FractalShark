module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection

open FeatureEndpoint NewtonHybridJet

example (u : ℂ) : halleyDefect (variableAt u) u = 0 := by
  dsimp [halleyDefect,denominator,variableAt]
  ring

-- Nonzero d alone does not permit Halley.
example : denominator (⟨1,1,2⟩ : Jet) = 0 := by norm_num [denominator]

example (x : Jet) (u : ℂ) : halleyDefect x u =
    x.q*u*newtonDefect x u - 2*x.d*model x u := cancellation x u

#print axioms local_model
#print axioms first_order
#print axioms cancellation
#print axioms second_order
#print axioms lower
#print axioms cleared
#print axioms newton
#print axioms halley
#print axioms quadratic
#print axioms cubic
#print axioms halley_allocation

end FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection
