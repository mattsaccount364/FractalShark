module

public import FractalSharkProofs.VariablePrecision.Newton
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A componentwise certificate for a stored Halley step. The
denominator is formed from the *observed* data. Any rounding in
forming or dividing the two products is charged by the trial residual. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Halley
noncomputable section

variable {𝕂 : Type*} [RCLike 𝕂] {x a y z d q v u : 𝕂}
  {R M A B C J S h D Q E : ℝ}

def divisor (z d q : 𝕂) := 2*d^2 - z*q

def model (z d q u : 𝕂) := z - d*u + q*u^2/2

/-- The quadratic term cancels at the desired displacement u, leaving
a cubic term and the residual of the observed Taylor model. -/
theorem cancellation (z d q u : 𝕂) :
    divisor z d q * u - 2*z*d = q^2*u^3/2 - (2*d + q*u)*model z d q u := by
  unfold divisor model
  ring

/-- Only an error in the second derivative earns two factors of
the input radius. All channel bounds are in absolute units. -/
theorem perturb {z₀ d₀ q₀ : 𝕂} (near : ‖u‖ ≤ R)
    (rem : ‖model z₀ d₀ q₀ u‖ ≤ E)
    (value : ‖z-z₀‖ ≤ A) (slope : ‖d-d₀‖ ≤ B) (curve : ‖q-q₀‖ ≤ C) :
    ‖model z d q u‖ ≤ A + B*R + C*R^2/2 + E := by
  have hb := (norm_nonneg _).trans slope
  have hc := (norm_nonneg _).trans curve
  rw [show model z d q u = ((z-z₀) - (d-d₀)*u + (q-q₀)*u^2/2) +
      model z₀ d₀ q₀ u by unfold model; ring]
  refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans
    (add_le_add ((norm_sub_le _ _).trans (add_le_add value ?_)) ?_)) rem)
  · rw [norm_mul]
    exact mul_le_mul slope near (norm_nonneg _) hb
  · rw [norm_div, norm_mul, norm_pow, RCLike.norm_ofNat]
    exact div_le_div_of_nonneg_right (mul_le_mul curve
      (pow_le_pow_left₀ (norm_nonneg _) near 2) (sq_nonneg _) hc) (by norm_num)

/-- D and Q are upper bounds on the observed slope and curvature,
while h is a positive lower bound on the observed Halley divisor. -/
def bound (R D Q E J S h : ℝ) : ℝ :=
  S + (Q^2*R^3/2 + (2*D + Q*R)*E + J)/h

theorem forward (near : ‖x-a‖ ≤ R) (fit : ‖model z d q (x-a)‖ ≤ E)
    (step : Trial x y (2*z*d) (divisor z d q) v J S)
    (pos : 0 < h) (sep : h ≤ ‖divisor z d q‖) (hd : ‖d‖ ≤ D) (hq : ‖q‖ ≤ Q) :
    ‖y-a‖ ≤ bound R D Q E J S h := by
  have hr := (norm_nonneg _).trans near
  have hQ := (norm_nonneg _).trans hq
  have hD := (norm_nonneg _).trans hd
  apply step.forward pos sep
  rw [cancellation]
  refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_div, norm_mul, norm_pow, norm_pow, RCLike.norm_ofNat]
    gcongr
  · rw [norm_mul]
    refine mul_le_mul ((norm_add_le _ _).trans ?_) fit (norm_nonneg _) (by positivity)
    rw [norm_mul, norm_mul, RCLike.norm_ofNat]
    gcongr

/-- A Lipschitz bound on the second derivative over the whole segment
is sufficient. The curvature at the current iterate alone is not. -/
theorem accuracy {s : Set 𝕂} {f f₁ f₂ : 𝕂 → 𝕂}
    (hs : Convex ℝ s) (hx : x ∈ s) (ha : a ∈ s) (zero : f a = 0) (near : ‖x-a‖ ≤ R)
    (first : DerivativeOn f f₁ s) (second : DerivativeOn f₁ f₂ s)
    (hm : 0 ≤ M) (lip : Variation f₂ s M)
    (value : ‖z-f x‖ ≤ A) (slope : ‖d-f₁ x‖ ≤ B) (curve : ‖q-f₂ x‖ ≤ C)
    (step : Trial x y (2*z*d) (divisor z d q) v J S)
    (pos : 0 < h) (sep : h ≤ ‖divisor z d q‖) (hd : ‖d‖ ≤ D) (hq : ‖q‖ ≤ Q) :
    ‖y-a‖ ≤ bound R D Q (A + B*R + C*R^2/2 + M/6*R^3) J S h := by
  have t := quadratic_error hs hx ha first second lip
  rw [zero, show 0 - f x - f₁ x * (a-x) - f₂ x * (a-x)^2/2 =
    -model (f x) (f₁ x) (f₂ x) (x-a) by unfold model; ring, norm_neg, norm_sub_rev a x] at t
  have rem := t.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) near 3) (show 0 ≤ M/6 by positivity))
  exact forward near (perturb near rem value slope curve) step pos sep hd hq

end
end FractalSharkProofs.VariablePrecision.Halley
