module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace

-- Two period-two passages calibrate the archived pair. The other
-- thousand returns of this multiple have a zero-error witness.
example : Walk 1 (-1) 0 (archive (-1) 2) 2004 (exactJet (-1) 4) 0 4 2000 :=
  at_center (k := 1) (by norm_num) GPU.Period.period_two.2.1 1000

-- The center is *not* primitive for that larger index.
example : ¬ GPU.Period.LeastPeriod (-1) 2004 := by
  intro h
  exact h.2.2 2 (by decide) (by decide) GPU.Period.period_two.2.1

example : size 1 ((exactJet (-1) 4)^2 - (exactJet (-1) 2)^2) = 0 := by
  rw [squared_shift (k := 1) GPU.Period.period_two.2.1]
  simp

#print axioms single
#print axioms renew
#print axioms advance
#print axioms zero_transport
#print axioms hit
#print axioms slope_shift
#print axioms squared_shift
#print axioms calibrated
#print axioms at_center
#print axioms primitive_guard

end FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat
