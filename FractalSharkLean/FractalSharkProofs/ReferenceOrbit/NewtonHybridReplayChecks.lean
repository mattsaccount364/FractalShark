module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay

open FeatureEndpoint NewtonHybridJet ReturnMapSeries ReturnMapBall
open GPU.Research.IntegerScan (G)

-- A turn of length one has no quadratic or cubic term. Even the
-- lowest order must include differentiation of the moving input.
example (c : ℂ) (i n : ℕ) :
    (forecast c 0 i n).linear = exactJet c (i+(1+n)) := by
  simp only [forecast,coeff,partials,one_mul]
  rw [add_comm,← step_eq,← exactJet_succ,follow_exact,Nat.add_assoc]

-- No analytic derivatives are given as premises for the real prefix.
example : Complete (fun c => forecast c 8860 17726 8865) :=
  forecast_derivatives _ _ _

-- At a zero denominator a comparison cannot return a certificate.
example (g : G) (a b : Box) (z q : ℂ) (j k : ℤ)
    (ha : a.contains g ⟨z,0,q⟩) (hb : b.contains g (variableAt 0)) :
    compareStep g (newton a) (newton b) ≠ some (j,k) := by
  intro ok
  exact (comparison_ok (newton_ok ha) (newton_ok hb) ok).1 rfl

#print axioms add_ok
#print axioms mul_ok
#print axioms pow_ok
#print axioms fit_ok
#print axioms estimate_ok
#print axioms continue_ok
#print axioms follow_exact
#print axioms base_exact
#print axioms sample_ok
#print axioms newton_ok
#print axioms halley_ok
#print axioms cross_ok
#print axioms comparison_ok
#print axioms Faithful.add
#print axioms Faithful.mul
#print axioms Faithful.sq
#print axioms Faithful.twice
#print axioms moving
#print axioms Faithful.more
#print axioms coefficients
#print axioms forecast_derivatives

end FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
