module

import FractalSharkProofs.VariablePrecision.Sharp
import FractalSharkProofs.VariablePrecision.Curvature
import FractalSharkProofs.VariablePrecision.Schedule
import FractalSharkProofs.VariablePrecision.FixedCurvature
import FractalSharkProofs.VariablePrecision.Stability
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace FractalSharkProofs.VariablePrecision
open scoped Topology

-- Equality in a nontrivial sharp test is accepted. Shrinking the target
-- breaks the guarantee even on real data. Every error channel is active.
example (𝕂 : Type*) [RCLike 𝕂] (T : ℝ) :
    (∀ w : Newton.Sample 𝕂 (1/4) 2 2 (1/64) (1/4) (1/64) (1/32),
      ‖w.after-w.root‖ ≤ T) ↔ 27/224 ≤ T := by
  rw [Newton.target_iff 𝕂 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  constructor <;> intro h <;> linarith

-- Clipping a Newton step from 80 to 100 bits costs 20 slope bits.
-- For a Halley step from 80 to 180, curvature also needs 20 bits.
example : min (2*80) 100 - 80 = 20 ∧ curvatureTarget 80 20 = 180 ∧
    curvatureTarget 80 80 = 240 ∧ ¬181 ≤ curvatureTarget 80 20 := by decide

-- The exact allowable curvature error at a requested outgoing radius.
example {η : ℝ} (he : 0 ≤ η) (hm : η ≤ 1) :
    (∀ w ε : ℂ, ‖w‖ ≤ 1/4 → ‖ε‖ ≤ η → ‖Quadratic.advance w ε‖ ≤ 1/32) ↔
    η ≤ 2/9 := by
  rw [Quadratic.robust_iff (by norm_num) he (by norm_num) (by linarith)]
  norm_num

-- A nonvanishing curvature error can destroy convergence altogether.
-- For z²-1 the original points here are (3+4i)/5 and (3-4i)/5.
example :
    let x := Quadratic.path 1 (-1) (Quadratic.axis (1/2))
      (Quadratic.alternating (fun _ => 3/4))
    x 0 = (3+4*Complex.I)/5 ∧ x 1 = (3-4*Complex.I)/5 := by
  have e : (1/2 : ℝ)^2 + 2*(1/2)*(3/4) = 1 := by norm_num
  have plus := Quadratic.axis_ne_one (1/2)
  have minus : -Quadratic.axis (1/2) ≠ 1 := by
    intro h
    have t := congrArg Complex.re h
    simp [Quadratic.axis] at t
  dsimp only [Quadratic.path]
  rw [Quadratic.boundary e 0, Quadratic.boundary e 1]
  norm_num [Quadratic.alternating, Quadratic.point]
  have den := sub_ne_zero.mpr (Ne.symm minus)
  rw [sub_neg_eq_add] at den
  rw [div_eq_iff (sub_ne_zero.mpr (Ne.symm plus)), div_eq_iff den]
  unfold Quadratic.axis
  push_cast
  constructor <;> ring_nf <;> rw [Complex.I_sq] <;> ring

example :
    let ε := Quadratic.alternating (fun _ => 3/4)
    let w := Quadratic.axis (1/2)
    Quadratic.Valid 1 1 (-1) w ε ∧
      ¬Filter.Tendsto (Quadratic.path 1 (-1) w ε) Filter.atTop (𝓝 1) :=
  Quadratic.boundary_cycle (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)

-- Every fixed number of curvature bits admits a real deficit that
-- gives quadratic convergence and violates every cubic bound.
example (b : ℕ) :
    let x := FixedCurvature.run (dyadic b) (1/2)
    Filter.Tendsto x Filter.atTop (𝓝 0) ∧
      ∀ K : ℝ, ∀ᶠ k in Filter.atTop, K*(x k)^3 < x (k+1) :=
  (FixedCurvature.rate (dyadic_pos b)
    ((dyadic_anti (Nat.zero_le b)).trans (by norm_num [dyadic]))
    (by norm_num) (by norm_num)).2

#print axioms linear_error
#print axioms quadratic_error

#print axioms Trial.forward
#print axioms Newton.forward
#print axioms Newton.Sample.separated
#print axioms Newton.Sample.accuracy
#print axioms Newton.defect_gap

#print axioms Newton.attained
#print axioms Newton.target_iff
#print axioms Newton.uniform_iff
#print axioms Newton.fixed_slope
#print axioms Newton.relative_allowance
#print axioms Newton.allowance_not_quadratic

#print axioms Halley.cancellation
#print axioms Halley.perturb
#print axioms Halley.forward
#print axioms Halley.accuracy

#print axioms dyadic_pos
#print axioms dyadic_anti
#print axioms dyadic_add
#print axioms AtBits.radius
#print axioms AtBits.weaken
#print axioms AtBits.plus
#print axioms AtBits.times
#print axioms AtBits.power
#print axioms AtBits.weight
#print axioms AtBits.divide
#print axioms AtBits.fits
#print axioms newton_budget
#print axioms halley_budget
#print axioms curvature_iff

#print axioms Gain.newton
#print axioms Gain.halley
#print axioms chain
#print axioms converges
#print axioms quadratic_iff

#print axioms Quadratic.radius_iff
#print axioms Quadratic.Safe.margin
#print axioms Quadratic.Safe.small
#print axioms Quadratic.denominator
#print axioms Quadratic.advance_bound
#print axioms Quadratic.phi_nonneg
#print axioms Quadratic.target_iff
#print axioms Quadratic.factor_nonneg
#print axioms Quadratic.factor_lt
#print axioms Quadratic.phi_eq
#print axioms Quadratic.phi_contract
#print axioms Quadratic.norm_axis
#print axioms Quadratic.axis_ne_one
#print axioms Quadratic.advance_neg
#print axioms Quadratic.axis_step
#print axioms Quadratic.robust_iff

#print axioms Quadratic.derivatives
#print axioms Quadratic.point_diff
#print axioms Quadratic.point_ne
#print axioms Quadratic.coord_point
#print axioms Quadratic.point_coord
#print axioms Quadratic.step
#print axioms Quadratic.conjugacy

#print axioms Quadratic.Envelope.invariant
#print axioms Quadratic.Envelope.margin
#print axioms Quadratic.Envelope.comparison
#print axioms Quadratic.Envelope.geometric
#print axioms Quadratic.Envelope.converges
#print axioms Quadratic.alternating_norm
#print axioms Quadratic.alternating_orbit
#print axioms Quadratic.Envelope.attained
#print axioms Quadratic.boundary

#print axioms Quadratic.valid
#print axioms Quadratic.Envelope.valid
#print axioms Quadratic.Envelope.path_converges
#print axioms Quadratic.boundary_cycle
#print axioms Quadratic.guaranteed_iff

#print axioms dyadic_target
#print axioms Quadratic.positive_cast
#print axioms Quadratic.positive_bounds
#print axioms Quadratic.within_one_bit

#print axioms FixedCurvature.data
#print axioms FixedCurvature.step
#print axioms FixedCurvature.bounds
#print axioms FixedCurvature.rate

end FractalSharkProofs.VariablePrecision
