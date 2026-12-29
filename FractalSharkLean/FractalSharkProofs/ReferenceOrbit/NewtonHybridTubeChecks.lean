module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTube

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm

example (c : ℂ) (r R : ℝ) (hr : 0 ≤ r) (hR : 0 ≤ R) (k : ℕ) :
    Tube r R c 0 (fun i => exactJet c (i+1)) (exactRadius r R c) k :=
  exact_tube hr hR c k

example (r : ℝ) (h : ℕ → Jet) (m : ℕ → ℝ) (k : ℕ) :
    transport r h m 0 0 k = 0 := by
  induction k with
  | zero => simp [transport]
  | succ k ih => simp [transport,ih]

-- A nearby parameter injects its difference even at zero entrance error.
example (h : ℕ → Jet) (m : ℕ → ℝ) : transport 1 h m 2 0 0 = 2 := by simp [transport]

#print axioms parameter_change
#print axioms Tube.weighted
#print axioms Tube.bounded
#print axioms Tube.magnitude
#print axioms Tube.move
#print axioms Tube.observation
#print axioms enter
#print axioms Tube.excludes
#print axioms exact_tube

end FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
