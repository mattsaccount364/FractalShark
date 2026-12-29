module

import FractalSharkProofs.ReferenceOrbit.ReturnMapBall
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapBall

open GPU.Research.IntegerScan

-- Both components are floored. The negative product tests the
-- direction of signed right shift.
example : ((Ball.mk ⟨-3,0⟩ 0).times ⟨2⟩ ⟨⟨3,0⟩,0⟩).mid.x = -3 := by decide
example : (origin.sq ⟨64⟩).rad = 2 := by decide

#print axioms origin_ok
#print axioms identity_ok
#print axioms plus_ok
#print axioms upper_ok
#print axioms quantized
#print axioms charged
#print axioms times_ok
#print axioms sq_ok
#print axioms components
#print axioms scaled_value
#print axioms component_error

end FractalSharkProofs.ReferenceOrbit.ReturnMapBall
