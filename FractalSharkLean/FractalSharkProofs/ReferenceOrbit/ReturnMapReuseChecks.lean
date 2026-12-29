module

import FractalSharkProofs.ReferenceOrbit.ReturnMapReuse
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapReuse

-- A favorable and an unfavorable instance of the same slope.
example : ∃ e : ℝ, 0 ≤ e ∧ carry 256 (1/2048) (1/4096) e ≤ e := by
  rw [invariant_iff (by norm_num) (by norm_num)]
  norm_num
example : ¬ ∃ e : ℝ, 0 ≤ e ∧ carry 256 (1/512) (1/4096) e ≤ e := by
  rw [invariant_iff (by norm_num) (by norm_num)]
  norm_num

-- A positive input contraction alone does not pay for arbitrarily
-- noisy observations. The independent error can exhaust the available room.
example : ¬ ∃ e : ℝ, 0 ≤ e ∧ carry 256 (1/2048) (1/256) e ≤ e := by
  rw [invariant_iff (by norm_num) (by norm_num)]
  norm_num

example (gpu extra : ℕ) (charge : extra ≤ 12*512)
    (account : gpu ≤ 70899 + 12*(2*1024) + extra) :
    6*gpu ≤ (12+1)*70899 :=
  factor_saving (batch := 1024) (overhead := 512) (by decide) (by decide) charge account

#print axioms carry_mono
#print axioms square_balance
#print axioms invariant_iff
#print axioms finite_chain
#print axioms entry_bound
#print axioms sustained
#print axioms gpu_work
#print axioms factor_saving

end FractalSharkProofs.ReferenceOrbit.ReturnMapReuse
