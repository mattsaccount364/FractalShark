module

import FractalSharkProofs.ReferenceOrbit.ReturnMapAnchors
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapAnchors

-- A suffix that was computed but never consumed is ineligible.
example (v : ℂ) (score : ℤ) (i : ℕ) :
    read 1024 5 i ⟨5,score,v⟩ = none := by
  unfold read
  split
  · dsimp at *
    omega
  rfl

-- An equal estimate in the same binade does not replace the anchor.
example (v w : ℂ) :
    choose ⟨11,-1024,v⟩ ⟨13,-1024,w⟩ = ⟨11,-1024,v⟩ :=
  keeps_first rfl

example : 64*(25360/2) = (811520:ℕ) := by decide

#print axioms max_exponent
#print axioms keeps_first
#print axioms selected
#print axioms factor_two
#print axioms unique_anchor
#print axioms read_iff
#print axioms pair_iff
#print axioms wide_width

end FractalSharkProofs.ReferenceOrbit.ReturnMapAnchors
