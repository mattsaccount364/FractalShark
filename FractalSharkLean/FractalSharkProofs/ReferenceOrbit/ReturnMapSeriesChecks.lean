module

import FractalSharkProofs.ReferenceOrbit.ReturnMapSeries
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapSeries

example (c t : ℂ) : (coeff c 1).cubic = 0 ∧
    follow c (c+t) 1 = (partials (coeff c 1) t).quad := by
  simp [coeff,partials,follow]
  ring

#print axioms follow_orbit
#print axioms shift
#print axioms base
#print axioms expansion
#print axioms coefficient_step
#print axioms evaluate
#print axioms trained
#print axioms step_ok
#print axioms continued

end FractalSharkProofs.ReferenceOrbit.ReturnMapSeries
