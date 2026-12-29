module

import FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed

open SampleConversion

-- The counterexample can wait precisely the number of updates in
-- the View 32 suffix, without claiming to model that parameter.
example :
    (∀ i < 8865, convert .hdr64 (2 + delta (perturb 8865) i) = some 2) ∧
    convert .hdr64 (2 + delta (perturb 8865) 8865) = some (2+spacing) :=
  ⟨fun _ h => identical_before h,different_at _⟩

-- The signed, unrestricted-exponent spacing at 2 is 2^-51.
example : target = 3 / 2^53 := by norm_num [target,spacing]

#print axioms critical
#print axioms same_map
#print axioms bracket
#print axioms upper_cell
#print axioms terminal_scale
#print axioms identical_before
#print axioms different_at
#print axioms arbitrary_delay

end FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed
