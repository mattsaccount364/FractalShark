module

import FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon

private def amp : Stage := ⟨1,4,0,by norm_num,le_rfl⟩
private noncomputable def zeroGain : Stage := ⟨1,0,1/8,le_rfl,by norm_num⟩

-- Each stage alone would accept this error. The second amplification
-- makes a matching checkpoint insufficient for the combined horizon.
example : Admits [amp] (1/8) 1 ∧ ¬ Admits [amp,amp] (1/8) 1 := by
  norm_num [Admits,amp,Stage.push]

example : ¬ ∃ r, 0 ≤ r ∧ Admits [amp,zeroGain] r (1/8) := by
  rw [possible_iff]
  norm_num [backward,Stage.pull,amp,zeroGain]

example : Admits [amp,zeroGain] (1/8) (1/4) := by
  rw [← budget_iff _ (by norm_num)]
  norm_num [backward,Stage.pull,amp,zeroGain]

#print axioms Stage.nonneg
#print axioms Stage.monotone
#print axioms Stage.admit
#print axioms budget_iff
#print axioms forward_append
#print axioms backward_append
#print axioms forward_nonneg
#print axioms forward_mono
#print axioms admitted_end
#print axioms possible_iff
#print axioms affine
#print axioms endpoint_iff
#print axioms future_bits
#print axioms Passage.complete
#print axioms ordinary
#print axioms ordinary_passage
#print axioms map_passage
#print axioms summarized
#print axioms summary_iff
#print axioms two_sided
#print axioms relative_obstruction
#print axioms relative_identity

end FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
