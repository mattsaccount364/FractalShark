module

import FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy

open HierarchicalReturnMap HierarchicalReturnMap.Predictor

-- The two conversion paths have the same relative bound at a given precision.
example : unit .hdr32 = (2:ℝ)^(-23:ℤ) ∧ unit .float32 = unit .hdr32 := by
  norm_num [unit, digits, SampleConversion.Format.narrows]
example : unit .hdr64 = (2:ℝ)^(-52:ℤ) ∧ unit .float64 = unit .hdr64 := by
  norm_num [unit, digits, SampleConversion.Format.narrows]

-- At equality the strict budget fails even when the parameter has many more bits.
example : ¬ noise 811520 320000 < (2:ℝ)^(-(319988:ℤ)) := by
  rw [noise_lt_iff]
  omega

-- Every subsequent reduction together spends less than one part in 2^24
-- of the linear allowance once the first 2^23 − 1 steps have completed.
example (n : ℕ) :
    ∑ i ∈ Finset.range n, charge (8388607+i+1) < 1/(2*(2:ℝ)^23) :=
  tail_budget _ _ _ (by decide)

-- A historical word that rounds to zero cannot certify a tiny nonzero coordinate.
example {y : ℝ} (ok : Component .float32 1 y 0) : y = 0 := ok.sign.1.mp rfl

#print axioms covers_iff
#print axioms noise_factor
#print axioms noise_iff
#print axioms noise_lt_iff
#print axioms narrow_charge
#print axioms unspent_positive
#print axioms spend
#print axioms charge_sum
#print axioms half_budget
#print axioms tail_budget
#print axioms debit_bounds
#print axioms debit_full
#print axioms interval_bill
#print axioms interval_budget
#print axioms Component.weaken
#print axioms checked_component
#print axioms window_shift
#print axioms matched
#print axioms shifted
#print axioms reserved_component
#print axioms components
#print axioms unit_range
#print axioms Component.relative
#print axioms Component.sign
#print axioms pair_relative
#print axioms published_relative
#print axioms comparison
#print axioms next_word

end FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy
