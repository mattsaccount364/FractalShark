module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
import Mathlib.Tactic.NormNum
import FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace
open NewtonHybridShift NewtonHybridRepeat

-- The trial is displaced by 1/16 from the center. The proof starts
-- from two recurrence steps, without supplying the root or a zero.
example :
    ∃ root, ‖(-15/16:ℂ)-root‖ ≤ 1/8 ∧ GPU.Period.LeastPeriod root 2 ∧
      (∀ b, ‖b-(-15/16:ℂ)‖ ≤ 1/8 → orbit b 2 = 0 → b = root) := by
  let a : ℂ := -15/16
  have fresh : Walk (1/4) a 0 [] 0 (exactJet a 0) 0 0 0 :=
    .beginAt (by intro m hm; cases hm) (.inl ⟨rfl,rfl,rfl⟩)
  have path := advance fresh 2
  have tail : Tail a (1/4) (fun _ => 0) 2 := by
    refine ⟨fun _ _ => le_rfl,fun i hi => ?_⟩
    have h : i = 0 ∨ i = 1 := by omega
    rcases h with rfl | rfl <;>
      simp [spill,exactJet,exactDerivative,exactSecond,secondUpdate,orbit]
  have z : (exactJet a 2).z = -15/256 := by norm_num [exactJet,orbit,a]
  have d : (exactJet a 2).d = -7/8 := by norm_num [exactJet,exactDerivative,orbit,a]
  have q : (exactJet a 2).q = 2 := by
    norm_num [exactJet,exactSecond,secondUpdate,exactDerivative,orbit,a]
  refine isolate (r := 1/8) (V := 1/4) path tail
    (by decide) (by norm_num) (by norm_num) (by norm_num) ?_ ?_ ?_ ?_
  · rw [spread,q]
    norm_num
  · rw [d,norm_div,norm_neg]
    norm_num
  · rw [d,z,norm_div,norm_div,norm_neg,norm_neg]
    norm_num
  · intro b inside j hj lt _
    have h : j = 1 := by omega
    subst j
    simp only [orbit,zero_pow (by decide : (2:ℕ) ≠ 0),zero_add]
    intro bad
    rw [bad,zero_sub,norm_neg,norm_div,norm_neg] at inside
    norm_num at inside

#print axioms slope_bound
#print axioms exclude
#print axioms contraction
#print axioms isolate_disk
#print axioms isolate

end FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
