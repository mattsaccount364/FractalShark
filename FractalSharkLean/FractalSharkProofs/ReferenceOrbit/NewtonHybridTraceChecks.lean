module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace

open FeatureEndpoint NewtonHybridJet

example (a : ℂ) (r : ℝ) : Walk r a 0 [] 0 0 0 0 0 :=
  .beginAt (by intro m hm; cases hm) (.inl ⟨rfl,rfl,rfl⟩)

-- A positive resume needs a checkpoint from *this* parameter.
example (a b : ℂ) (x : Jet) (e : ℝ)
    (h : (⟨a,3,x,e⟩ : Mark) ∈ [⟨b,3,x,e⟩]) : a = b := by
  simp at h
  exact h

example (r : ℝ) (a : ℂ) (m : List Mark) (z : Jet) (e : ℝ)
    (h : Walk r a 7 m 101 z e 11 83) : 101 = 7 + 11 + 83 := h.count

#print axioms Good.save
#print axioms Good.forget
#print axioms Good.reduce
#print axioms Jump.certify
#print axioms one_step
#print axioms Walk.sound
#print axioms Walk.count
#print axioms Walk.retry
#print axioms Walk.next_parameter
#print axioms Walk.derivatives

end FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
