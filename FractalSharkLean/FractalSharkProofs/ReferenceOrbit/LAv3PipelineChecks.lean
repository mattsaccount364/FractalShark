module

import FractalSharkProofs.ReferenceOrbit.LAv3Execute
import FractalSharkProofs.ReferenceOrbit.LAv3PeriodTwo
import FractalSharkProofs.ReferenceOrbit.LAv3Mantissa
import FractalSharkProofs.ReferenceOrbit.LAv3ScreenCost
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open FastTail ScalarRebase

-- Nonzero displacement in the last admissible delta bin. A two-bit
-- gap is deliberately left on the original path.
example : Screen (-1) (1/8) 0 := by
  refine ⟨?_,by decide,.inr ⟨-3,?_,by decide⟩⟩ <;>
    norm_num [Bin,LAv2Handoff.chebyshev]

example : ¬ Screen (-1) (1/4) 0 := by
  intro h
  rcases h.2.2 with zero | ⟨e,he,gap⟩
  · norm_num at zero
  · have hi := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
      (show e+1 ≤ -2 by omega)
    have ht := he.2.trans_le hi
    norm_num [LAv2Handoff.chebyshev] at ht

-- Frozen scenario checks, in warp rounds. Hit counts remain conditional
-- on a displacement window. The estimates are not hardware measurements.
example : saves 2697750 1273910 8 64 ∧ saves 62699979 59149006 8 64 ∧
    ¬saves 144 0 8 64 ∧ saves 4000000 2719872 8 12 := by
  unfold saves
  decide +kernel

example : 2697750*8/64+1 = 337219 ∧ 4000000*8/12+1 = 2666667 := by decide +kernel

#print axioms Pipeline.Recipe.generated
#print axioms Pipeline.fuel
#print axioms Pipeline.gpu_count
#print axioms Pipeline.traverse
#print axioms Pipeline.from_reference
#print axioms PeriodTwo.published_pair
#print axioms PeriodTwo.all_updates
#print axioms FastTail.safe
#print axioms FastTail.identical
#print axioms FastTail.unanimous
#print axioms FastTail.target_iff
#print axioms FastTail.uniform
#print axioms Scalar.align_fma
#print axioms Scalar.two_products
#print axioms Scalar.normal_window
#print axioms Scalar.change_scale
#print axioms Scalar.ties
#print axioms Scalar.fused_witness

end FractalSharkProofs.ReferenceOrbit.LAv3
