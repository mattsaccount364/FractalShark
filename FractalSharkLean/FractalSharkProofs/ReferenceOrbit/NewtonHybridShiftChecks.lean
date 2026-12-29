module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridShift

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm

-- The period-two critical polynomial is quadratic. The bound
-- does not invent a nonzero tail even for a large shift.
example (a : ℂ) (R : ℝ) : Tail a R (fun _ => 0) 2 := by
  refine ⟨fun _ _ => le_rfl,fun i hi => ?_⟩
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl | rfl <;>
    simp [spill,exactJet,exactDerivative,exactSecond,secondUpdate,orbit]

example (t : Jet) : predict (variableAt 0) t = t := by
  unfold predict
  have z : scalar 0 = (0:Jet) := rfl
  have o : scalar 1 = (1:Jet) := rfl
  simp [variableAt,z,o]

#print axioms predicted
#print axioms translate_error
#print axioms predict_size
#print axioms defect
#print axioms cube
#print axioms defect_bound
#print axioms Tail.error
#print axioms Tail.transfer
#print axioms Tail.save
#print axioms Tail.residual
#print axioms spill_bound
#print axioms of_observations

end FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
