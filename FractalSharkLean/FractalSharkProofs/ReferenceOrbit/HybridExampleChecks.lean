module

import FractalSharkProofs.ReferenceOrbit.HybridExample
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.HybridExample

-- No margin or target-count hypotheses. The fifth candidate escapes.
example : pixel hierarchical (by decide) (1/2-hierarchical.word 1) 7 = (4,true) := by
  rw [centered hierarchical rfl]
  norm_num [LAv3.outcome,ScalarRebase.direct,orbit,Complex.normSq_apply]

example : certified.word 1 ≠ hierarchical.word 1 := by
  intro h
  have e := adjacent.2.2.1
  rw [h,sub_self] at e
  norm_num at e

#print axioms certified
#print axioms hierarchical

#print axioms high_word
#print axioms strict
#print axioms converted
#print axioms upper
#print axioms raised
#print axioms adjacent
#print axioms centered
#print axioms same_count
#print axioms opposite_decisions
#print axioms raster

end FractalSharkProofs.ReferenceOrbit.HybridExample
