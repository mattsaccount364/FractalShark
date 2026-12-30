module

public import FractalSharkProofs.VariablePrecision.Taylor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A forward-error budget for the displacement that was actually
stored. All errors are absolute. A scalar specialization of the
perturbed-Newton estimate (Tisseur, 2001, §2.2) keeps the division
residual separate, allowing arbitrary arithmetic at each iteration. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision
noncomputable section

variable {𝕂 : Type*} [RCLike 𝕂] {a x y v z d N H : 𝕂}
  {R L m A B J S U h : ℝ}

/-- The trial displacement v solves H v = N up to J in numerator
units. The final subtraction and all copies together cost S in
coordinate units. No correctly rounded division is required. -/
structure Trial (x y N H v : 𝕂) (J S : ℝ) : Prop where
  residual : ‖N - H*v‖ ≤ J
  stored : ‖(x-y)-v‖ ≤ S

/-- Comparing the trial with the displacement to a fixed root a
avoids charging coordinate rounding a second time inside the quotient. -/
theorem Trial.forward (step : Trial x y N H v J S)
    (pos : 0 < h) (sep : h ≤ ‖H‖) (model : ‖H*(x-a)-N‖ ≤ U) :
    ‖y-a‖ ≤ S + (U+J)/h := by
  have hv : ‖(x-a)-v‖ ≤ (U+J)/h := by
    rw [le_div_iff₀ pos, mul_comm]
    refine (mul_le_mul_of_nonneg_right sep (norm_nonneg _)).trans ?_
    rw [← norm_mul, mul_sub]
    exact (norm_sub_le_norm_sub_add_norm_sub _ N _).trans (add_le_add model step.residual)
  rw [show y-a = ((x-a)-v) - ((x-y)-v) by ring, add_comm S]
  exact (norm_sub_le _ _).trans (add_le_add hv step.stored)

namespace Newton

/-- This is the radius guaranteed uniformly for independent errors.
The slope hypothesis B < m is required whenever this is used. -/
def bound (R L m A B J S : ℝ) : ℝ :=
  S + (L/2 * R^2 + B*R + A + J)/(m-B)

/-- The algebraic part can also use a remainder obtained from a
polynomial recurrence and a measured lower bound on the computed slope. -/
theorem forward {f₀ d₀ : 𝕂} (near : ‖x-a‖ ≤ R)
    (rem : ‖d₀*(x-a)-f₀‖ ≤ U) (value : ‖z-f₀‖ ≤ A) (slope : ‖d-d₀‖ ≤ B)
    (step : Trial x y z d v J S) (pos : 0 < h) (sep : h ≤ ‖d‖) :
    ‖y-a‖ ≤ S + (U + B*R + A + J)/h := by
  apply step.forward pos sep
  rw [show d*(x-a)-z = (d₀*(x-a)-f₀ + (d-d₀)*(x-a)) - (z-f₀) by ring]
  refine (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add rem ?_)) value)
  rw [norm_mul]
  exact mul_le_mul slope near (norm_nonneg _) ((norm_nonneg _).trans slope)

/-- A single admissible experiment at any scale. Only the derivative
at the current point needs a lower bound. The entire segment to the
specified root needs the variation estimate. -/
structure Sample (𝕂 : Type*) [RCLike 𝕂] (R L m A B J S : ℝ) where
  f : 𝕂 → 𝕂
  derivative : 𝕂 → 𝕂
  domain : Set 𝕂
  root : 𝕂
  before : 𝕂
  after : 𝕂
  value : 𝕂
  slope : 𝕂
  trial : 𝕂
  convex : Convex ℝ domain
  start : before ∈ domain
  finish : root ∈ domain
  zero : f root = 0
  near : ‖before-root‖ ≤ R
  diff : DerivativeOn f derivative domain
  lip : Variation derivative domain L
  margin : m ≤ ‖derivative before‖
  functionError : ‖value - f before‖ ≤ A
  derivativeError : ‖slope - derivative before‖ ≤ B
  update : Trial before after value slope trial J S

theorem Sample.separated (w : Sample 𝕂 R L m A B J S) :
    m-B ≤ ‖w.slope‖ := by
  have loss := norm_sub_norm_le (w.derivative w.before) w.slope
  rw [norm_sub_rev] at loss
  linarith only [loss, w.derivativeError, w.margin]

theorem Sample.accuracy (w : Sample 𝕂 R L m A B J S) (hl : 0 ≤ L) (safe : B < m) :
    ‖w.after-w.root‖ ≤ bound R L m A B J S := by
  have t := linear_error w.convex w.start w.finish w.diff w.lip
  rw [w.zero, zero_sub, ← neg_sub w.before w.root, mul_neg, sub_neg_eq_add,
    neg_add_eq_sub, norm_neg] at t
  exact forward w.near (t.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) w.near 2) (by positivity)))
    w.functionError w.derivativeError w.update (sub_pos.mpr safe) w.separated

/-- A two-sided statement about one realized trial, independent of
whether its separate error enclosures are pessimistic or correlated.
The step error and the new root error differ by at most the exact
Newton remainder. Thus either quadratic bound implies the other. -/
theorem defect_gap {f₀ d₀ : 𝕂} (pos : 0 < m) (sep : m ≤ ‖d₀‖)
    (rem : ‖d₀*(x-a)-f₀‖ ≤ U) (y : 𝕂) :
    |‖y-a‖ - ‖(x-y)-f₀/d₀‖| ≤ U/m := by
  have nz := norm_pos_iff.mp (pos.trans_le sep)
  rw [← norm_neg ((x-y)-f₀/d₀)]
  refine (abs_norm_sub_norm_le _ _).trans ?_
  rw [show y-a - -((x-y)-f₀/d₀) = (d₀*(x-a)-f₀)/d₀ by field_simp; ring, norm_div]
  exact div_le_div₀ ((norm_nonneg _).trans rem) rem pos sep

end Newton
end
end FractalSharkProofs.VariablePrecision
