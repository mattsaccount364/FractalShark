module

import FractalSharkProofs.ReferenceOrbit.ReturnMapWord
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapWord

-- At this scale the gap at 1 is 256. Exclude both the midpoint
-- and any binade crossing, even if a proposed integer would agree.
example : cell ⟨60⟩ (2^60+200) 3 = some (2^60+256) := by decide
example : cell ⟨60⟩ (-(2^60+200)) 3 = some (-(2^60+256)) := by decide
example : cell ⟨60⟩ (2^60+128) 0 = none := by decide
example : cell ⟨60⟩ (2^60+130) 2 = none := by decide
example : cell ⟨60⟩ (2^60) 1 = none := by decide

#print axioms rounded_grid
#print axioms nearest
#print axioms on_grid
#print axioms sound
#print axioms pair_sound
#print axioms read_injective
#print axioms compare

end FractalSharkProofs.ReferenceOrbit.ReturnMapWord
