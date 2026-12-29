module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
import Mathlib.Tactic.NormNum
import FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace
open NewtonHybridRepeat NewtonHybridShift NewtonHybridCorrection

example : gain [.newton,.halley,.newton] = 12 := by decide

private theorem two_steps (a : ℂ) (R : ℝ) :
    Walk R a 0 [] 2 (exactJet a 2) 0 2 0 := by
  have fresh : Walk R a 0 [] 0 (exactJet a 0) 0 0 0 :=
    .beginAt (by intro m hm; cases hm) (.inl ⟨rfl,rfl,rfl⟩)
  exact advance fresh 2

private theorem quadratic_tail (a : ℂ) (R : ℝ) : Tail a R (fun _ => 0) 2 := by
  refine ⟨fun _ _ => le_rfl,fun i hi => ?_⟩
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl | rfl <;>
    simp [spill,exactJet,exactDerivative,exactSecond,secondUpdate,orbit]

-- End to end at off-center dyadics. Neither delivered step is an
-- exact quotient. The final claim does not name or assume the root.
example :
    ∃ root, GPU.Period.LeastPeriod root 2 ∧ ‖(-15/16:ℂ)-root‖ ≤ 1/8 ∧
      (∀ y, ‖y-(-15/16:ℂ)‖ ≤ 1/8 → orbit y 2 = 0 → y = root) ∧
      ‖(-16777217/16777216:ℂ)-root‖ ≤ 1/8192 := by
  let a : ℂ := -15/16
  let b : ℂ := -257/256
  let c : ℂ := -16777217/16777216
  have R₀ : radius (1/2) 2 = 1/8 := by norm_num [radius]
  have R₁ : radius (1/2) (2*Method.newton.order) = 1/32 := by norm_num [radius,Method.order]
  have R₂ : radius (1/2) (2*Method.newton.order*Method.halley.order) = 1/8192 := by
    norm_num [radius,Method.order]
  have slope : (exactJet a 2).d = -7/8 := by norm_num [exactJet,exactDerivative,orbit,a]
  have curvature (z : ℂ) : (exactJet z 2).q = 2 := by
    norm_num [exactJet,exactSecond,secondUpdate,exactDerivative,orbit]
  have step₁ : Nonempty (Step 2 .newton a b (1/8) (1/32)) := by
    refine ⟨{
      book := [], start := 0, direct := 2, skipped := 0, x := exactJet a 2,
      error := 0, path := two_steps a _, B := fun _ => 0, tail := quadratic_tail a _,
      margin := 7/8, positive := by norm_num, safe := ?_, check := ?_ }⟩
    · rw [Method.divisor,slope,norm_div,norm_neg]
      norm_num
    · have slip : newtonDefect (exactJet a 2) (a-b) = 1/2048 := by
        norm_num [newtonDefect,exactJet,exactDerivative,orbit,a,b]
      rw [Method.defect,slip,Method.allowance,first,curvature,norm_div]
      norm_num
  have step₂ : Nonempty (Step 2 .halley b c (1/32) (1/8192)) := by
    refine ⟨{
      book := [], start := 0, direct := 2, skipped := 0, x := exactJet b 2,
      error := 0, path := two_steps b _, B := fun _ => 0, tail := quadratic_tail b _,
      margin := 2, positive := by norm_num, safe := ?_, check := ?_ }⟩
    · have den : denominator (exactJet b 2) = 66307/32768 := by
        rw [denominator,curvature]
        norm_num [exactJet,exactDerivative,orbit,b]
      rw [Method.divisor,den,norm_div]
      norm_num
    · have slip : halleyDefect (exactJet b 2) (b-c) = 771/549755813888 := by
        rw [halleyDefect,denominator,curvature]
        norm_num [exactJet,exactDerivative,orbit,b,c]
      rw [Method.defect,slip,Method.allowance,second,first,curvature,norm_div]
      norm_num
  rw [← R₀,← R₁] at step₁
  rw [← R₁,← R₂] at step₂
  obtain ⟨h₁⟩ := step₁
  obtain ⟨h₂⟩ := step₂
  have run : Run 2 (1/2) a 2 [.newton,.halley] c :=
    .accept h₁ (.accept h₂ (.done c _))
  have target : radius (1/2) (2*gain [.newton,.halley]) = 1/8192 := by
    norm_num [radius,gain,Method.order]
  rw [← R₀,← target]
  refine verified (r := 1/8) (V := 1/4) (two_steps a (1/4)) (quadratic_tail a _)
    (by decide) (by norm_num) (by norm_num) ?_ ?_ ?_ ?_ ?_ run
  · rw [R₀]; norm_num
  · rw [NewtonHybridIsolation.spread,curvature,R₀]; norm_num
  · rw [slope,norm_div,norm_neg]; norm_num
  · rw [slope,R₀,show (exactJet a 2).z = -15/256 by norm_num [exactJet,orbit,a],
      norm_div,norm_div,norm_neg,norm_neg]
    norm_num
  · intro z h j hj lt _
    have h₁' : j = 1 := by omega
    subst j
    simp only [orbit,zero_pow (by decide : (2:ℕ) ≠ 0),zero_add]
    intro bad
    rw [bad,zero_sub,norm_neg,norm_div,norm_neg,R₀] at h
    norm_num at h

#print axioms Step.advance
#print axioms sufficient
#print axioms Run.accuracy
#print axioms verified

end FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
