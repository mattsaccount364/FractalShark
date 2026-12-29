module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm ReturnMapSeries

-- Sixteen reliable bits in the entrance ratio buy sixty-four bits in
-- the analytic remainder, independently of the number of rows.
example {r R : ℝ} {c : ℂ} {i k : ℕ} (hr : 0 < r) (hR : 0 < R)
    (input : size r ((exactJet c i)^2) ≤ R*(1/2^16))
    (budget : mass r R (coeff (variableAt c) k)
      (tail (variableAt c) ((exactJet c i)^2) k) ≤ 1) :
    size r (exactJet c (i+(k+1)) -
      (partials (coeff (variableAt c) k) ((exactJet c i)^2)).cubic) ≤ 1/2^64 := by
  exact (skip hr.le hR.le input budget).trans_eq (by norm_num)

#print axioms mass_nonneg
#print axioms mass_step
#print axioms advance
#print axioms initial
#print axioms fourth_power
#print axioms skip

end FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant
