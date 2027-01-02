module

import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRates
import FractalSharkProofs.VariablePrecision.Sharp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-! Exercise both certificates with the period-two polynomial,
including a nonzero curvature radius and a dyadic stored coordinate. -/

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRates
noncomputable section

open FeatureEndpoint NewtonHybridSolve NewtonHybridCorrection NewtonHybridShift
open NewtonHierarchicalPath NewtonHierarchicalTransport NewtonHierarchicalSolver
open FractalSharkProofs.VariablePrecision

private theorem direct (a : ℂ) (p : ℕ) : Path a 0 p p 0 (exactJet a p) Radii.zero := by
  induction p with
  | zero => exact fresh a
  | succ p prev =>
    let y := exactJet a p
    let u : Radii := ⟨‖y.z‖, ‖y.d‖, ‖y.q‖⟩
    rw [exactJet_succ]
    exact .step prev (u := u) ⟨le_rfl, le_rfl, le_rfl⟩ (Radii.refl _)
      (by simp [propagate, Radii.zero, Radii.Dom])

-- The period-one endpoint is the identity. Every dyadic starting
-- scale admits an abstract checked quotient with a fixed linear
-- error factor. No claim is made about the output of a native divide.
example (n : ℕ) (unit : ℝ) :
    let r := dyadic n
    let y := r/1048576
    let jet := exactJet (r : ℂ) 1
    Path (r : ℂ) 0 1 1 0 jet Radii.zero ∧
      ∃ w : NewtonHierarchicalCorrection.Delivered .newton (↑r) (↑y) jet Radii.zero y,
        r/4 ≤ ‖w.step‖ ∧ y < max unit (r/4/65536) ∧ y/r = 1/1048576 := by
  let r := dyadic n
  let y := r/1048576
  let jet := exactJet (r : ℂ) 1
  have hr : 0 < r := dyadic_pos n
  have hy : 0 < y := by unfold y; positivity
  have pos : 0 < margin .newton jet Radii.zero := by
    norm_num [margin, Method.divisor, bottom, jet, exactJet, exactDerivative, Radii.zero, orbit]
  have paid : ‖((↑r : ℂ)-↑y)-(↑(r-y) : ℂ)‖ +
      cost .newton jet Radii.zero ↑(r-y) / margin .newton jet Radii.zero ≤ y := by
    simp [margin, cost, top, bottom, Method.divisor, NewtonHierarchicalCorrection.numerator,
      jet, exactJet, exactDerivative, Radii.zero, orbit, Complex.ofReal_sub, Complex.norm_real,
      Real.norm_eq_abs, abs_of_pos hy]
  obtain ⟨_, power, _, ratio⟩ := Newton.relative_allowance r unit hr
  refine ⟨direct _ _, checked pos paid, ?_, ?_, ratio⟩
  · change r/4 ≤ ‖(↑(r-y) : ℂ)‖
    rw [Complex.norm_real]
    exact power
  · exact lt_of_lt_of_le (by linarith only [dyadic_pos n]) (le_max_right _ _)

-- Approach -1 from the side with slope magnitude above one. Then
-- retaining half the leading power leaves a slope margin of 1/2.
private def a : ℂ := -1025/1024
private def x : Jet := ⟨1025/1048576, -513/512, 511/256⟩
private def e : Radii := ⟨0, 0, 1/256⟩

private theorem input : Path a 0 2 2 0 x e := by
  apply Path.convert (direct a 2) (enc := e)
  · norm_num [Radii.Holds, e, x, exactJet, exactDerivative, exactSecond, secondUpdate,
      orbit, a, norm_div]
  · simp [Radii.Dom, Radii.merge, Radii.zero]

private theorem tail : Tail a (1/1024) (fun _ => 0) 2 := by
  refine ⟨fun _ _ => le_rfl, fun i hi => ?_⟩
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl | rfl <;>
    simp [spill, exactJet, exactDerivative, exactSecond, secondUpdate, orbit]

private theorem start : ‖a - (-1)‖ ≤ 1/4*dyadic 8 := by
  norm_num [a, dyadic, norm_div]

private theorem root : orbit (-1) 2 = 0 := by norm_num [orbit]

private theorem zero_cost (n : ℕ) : AtBits 0 0 n := ⟨le_rfl, le_rfl, by simp⟩

-- Check the small-ratio screen separately from divisor separation.
-- Both trial step lengths have the same lower power 2⁻¹².
example : 2*(1/2 : ℝ) ≤ ‖x.d‖ ∧ e.d < 1/2 ∧
    (‖x.z‖+e.z)*(‖x.q‖+e.q) < (1/2)^2/64 ∧
    2*(1/4096 : ℝ) ≤ ‖a - (-1048577/1048576)‖ ∧
    2*(1/4096 : ℝ) ≤ ‖a - (-1073741825/1073741824)‖ := by
  norm_num [a, x, e, norm_div]

-- The observed curvature is immaterial to a Newton certificate.
example : ‖(-1048577/1048576 : ℂ) - (-1)‖ ≤ 1/4*dyadic 16 := by
  let b : ℂ := -1048577/1048576
  have pos : 0 < margin .newton x e := by
    norm_num [margin, Method.divisor, bottom, x, e, norm_div]
  have paid : ‖(a-b)-(a-b)‖ + cost .newton x e (a-b) / margin .newton x e < 1/4096/65536 := by
    norm_num [cost, margin, top, bottom, NewtonHierarchicalCorrection.numerator, Method.divisor,
      a, b, x, e, norm_div]
  let w := checked pos paid.le
  refine newton input w tail root (by norm_num : (0 : ℝ) ≤ 1/4)
    (by norm_num [dyadic] : 1/4*dyadic 8 ≤ 1/1024) (by decide : 16 ≤ 2*8)
    (z₀ := 0) (d₀ := 0) (j := 1/32) (s := 0) ?_ ?_ ?_ ?_ ?_ start
  · exact zero_cost _
  · exact zero_cost _
  · constructor <;> norm_num [w, checked, x, b, a, dyadic, norm_div]
  · simpa [w, checked, b] using zero_cost 16
  · norm_num [exactJet, exactDerivative, exactSecond, secondUpdate, orbit, w, checked, margin,
      Method.divisor, bottom, x, e, norm_div]

-- Halley uses the same path. The curvature enclosure is tight, the
-- central division residual is nonzero and the stored step is dyadic.
example : ‖(-1073741825/1073741824 : ℂ) - (-1)‖ ≤ 1/4*dyadic 24 := by
  let b : ℂ := -1073741825/1073741824
  have pos : 0 < margin .halley x e := by
    norm_num [margin, Method.divisor, denominator, bottom, x, e, norm_div]
  have paid : ‖(a-b)-(a-b)‖ + cost .halley x e (a-b) / margin .halley x e < 1/4096/65536 := by
    norm_num [cost, margin, top, bottom, NewtonHierarchicalCorrection.numerator,
      Method.divisor, denominator, a, b, x, e, norm_div]
  let w := checked pos paid.le
  refine halley input w tail root (by norm_num : (0 : ℝ) ≤ 1/4)
    (by norm_num [dyadic] : 1/4*dyadic 8 ≤ 1/1024) (by decide : 24 ≤ curvatureTarget 8 8)
    (z₀ := 0) (d₀ := 0) (q₀ := 1) (j := 1/8) (s := 0) ?_ ?_ ?_ ?_ ?_ ?_ start
  · exact zero_cost _
  · exact zero_cost _
  · constructor <;> norm_num [e, dyadic]
  · constructor <;> norm_num [w, checked, denominator, x, b, a, dyadic, norm_div]
  · simpa [w, checked, b] using zero_cost 24
  · norm_num [Halley.bound, w, checked, margin, Method.divisor, denominator, bottom, x, e, norm_div]

#print axioms remainder
#print axioms linear
#print axioms stored
#print axioms center
-- At the end of a long solve a value-only fit can appear attractive
-- even when its 10820-bit relative slope is insufficient.
example : mixedBits 74392 58863 = 15529 := by decide
example : mixedBits 86960 86960 = 128 := by decide
#print axioms mixed_minimum
#print axioms mixed_slope
#print axioms newton
#print axioms halley

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRates
