module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! From the accepted, possibly mixed-precision path to a bound on the
actual next parameter. The proof works with cleared residuals evaluated
after rounding and uses a common Taylor remainder for Newton and Halley.
It applies to every root in the supplied disk. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace NewtonHybridShift

/-- The sign of u follows the subtraction in a Newton update. -/
def model (x : Jet) (u : ℂ) : ℂ := x.z - x.d*u + x.q*u^2/2

def newtonDefect (x : Jet) (u : ℂ) : ℂ := x.d*u - x.z

def denominator (x : Jet) : ℂ := 2*x.d^2-x.z*x.q

def halleyDefect (x : Jet) (u : ℂ) : ℂ := denominator x * u - 2*x.d*x.z

def first (x : Jet) (R δ : ℝ) : ℝ := δ + ‖x.q‖*R^2/2

def second (x : Jet) (R δ : ℝ) : ℝ := ‖x.q‖*R*first x R δ + 2*‖x.d‖*δ

variable {r R e δ : ℝ} {u a root next : ℂ} {x : Jet} {B : ℕ → ℝ} {s : ℕ}

/-- Account for the endpoint enclosure once, with the true weights,
instead of charging the full error separately to all three components. -/
theorem local_model (w : Tail a R B s) (source : size R (x-exactJet a s) ≤ e)
    (zeroAt : orbit root s = 0) (near : ‖a-root‖ ≤ R) :
    ‖model x (a-root)‖ ≤ e + B s * R^3 := by
  have fit : ‖root-a‖ + 0 ≤ R := by rw [add_zero,norm_sub_rev]; exact near
  have moved := w.transfer le_rfl fit source (predict x (variableAt (root-a)))
  rw [sub_self,zero,zero_add,add_zero,norm_sub_rev root a] at moved
  have v := (value le_rfl _).trans moved
  rw [sub_value,predicted] at v
  change ‖x.z+x.d*(root-a)+x.q*(root-a)^2/2-orbit root s‖ ≤ _ at v
  rw [zeroAt,sub_zero,show root-a = -(a-root) by ring,mul_neg,neg_sq,← sub_eq_add_neg] at v
  exact v.trans (add_le_add_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) near 3) (w.nonnegative s le_rfl)) _)

theorem first_order (near : ‖u‖ ≤ R) (fit : ‖model x u‖ ≤ δ) :
    ‖newtonDefect x u‖ ≤ first x R δ := by
  rw [show newtonDefect x u = x.q*u^2/2 - model x u by unfold model newtonDefect; ring]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_div,norm_mul,norm_pow,Complex.norm_ofNat,add_comm]
  exact add_le_add fit (div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) near 2) (norm_nonneg _))
    (by norm_num))

/-- The quadratic term cancels in the cleared Halley residual. No
assumption about how a quotient was computed appears in the identity. -/
theorem cancellation (x : Jet) (u : ℂ) :
    halleyDefect x u = x.q*u*newtonDefect x u - 2*x.d*model x u := by
  unfold model newtonDefect halleyDefect denominator
  ring

theorem second_order (near : ‖u‖ ≤ R) (fit : ‖model x u‖ ≤ δ) :
    ‖halleyDefect x u‖ ≤ second x R δ := by
  rw [cancellation]
  refine (norm_sub_le _ _).trans ?_
  simp only [norm_mul,Complex.norm_ofNat]
  have above := (norm_nonneg _).trans near
  exact add_le_add (mul_le_mul (mul_le_mul_of_nonneg_left near (norm_nonneg _))
    (first_order near fit) (norm_nonneg _) (by positivity))
    (mul_le_mul_of_nonneg_left fit (by positivity))

theorem lower (x : Jet) : 2*‖x.d‖^2-‖x.z‖*‖x.q‖ ≤ ‖denominator x‖ := by
  have h := norm_sub_norm_le ((2:ℂ)*x.d^2) (x.z*x.q)
  rw [norm_mul,Complex.norm_ofNat,norm_pow,norm_mul] at h
  exact h

theorem cleared {p q : ℂ} {U : ℝ} (sep : 0 < r) (safe : r ≤ ‖p‖)
    (h : ‖p*(a-root)-q‖ ≤ U) :
    ‖next-root‖ ≤ (‖p*(a-next)-q‖ + U) / r := by
  have b := norm_sub_le (p*(a-root)-q) (p*(a-next)-q)
  rw [sub_sub_sub_cancel_right,← mul_sub,sub_sub_sub_cancel_left,norm_mul] at b
  rw [le_div_iff₀ sep,mul_comm]
  exact (mul_le_mul_of_nonneg_right safe (norm_nonneg _)).trans
    (b.trans ((add_le_add_left h _).trans_eq (add_comm _ _)))

variable {book : List Mark} {start d l : ℕ}

theorem newton (path : Walk R a start book s x e d l) (w : Tail a R B s)
    (zeroAt : orbit root s = 0) (near : ‖a-root‖ ≤ R)
    (pos : 0 < r) (sep : r ≤ ‖x.d‖) (next : ℂ) :
    ‖next-root‖ ≤ (‖newtonDefect x (a-next)‖ + first x R (e+B s*R^3)) / r :=
  cleared (p := x.d) (q := x.z) pos sep (first_order near (local_model w
    (path.sound ((norm_nonneg _).trans near)).2 zeroAt near))

theorem halley (path : Walk R a start book s x e d l) (w : Tail a R B s)
    (zeroAt : orbit root s = 0) (near : ‖a-root‖ ≤ R)
    (pos : 0 < r) (sep : r ≤ ‖denominator x‖) (next : ℂ) :
    ‖next-root‖ ≤ (‖halleyDefect x (a-next)‖ + second x R (e+B s*R^3)) / r :=
  cleared (p := denominator x) (q := 2*x.d*x.z) pos sep (second_order near (local_model w
    (path.sound ((norm_nonneg _).trans near)).2 zeroAt near))

/-- A posteriori second-order bound for a rounded Newton step. -/
theorem quadratic (path : Walk R a start book s x e d l) (w : Tail a R B s)
    (zeroAt : orbit root s = 0) (near : ‖a-root‖ ≤ R)
    (pos : 0 < r) (sep : r ≤ ‖x.d‖)
    {F L : ℝ} (precision : e ≤ F*R^2)
    (delivered : ‖newtonDefect x (a-next)‖ ≤ L*R^2) :
    ‖next-root‖ ≤ ((L + F + B s*R + ‖x.q‖/2)/r)*R^2 := by
  refine (newton path w zeroAt near pos sep next).trans ?_
  rw [div_mul_eq_mul_div]
  apply div_le_div_of_nonneg_right _ pos.le
  unfold first
  linarith only [delivered,precision]

/-- A posteriori third-order bound for a rounded Halley step. Its
constant stays bounded when the computed derivatives and the tail
majorant are bounded and the denominator stays separated from zero. -/
theorem cubic (path : Walk R a start book s x e d l) (w : Tail a R B s)
    (zeroAt : orbit root s = 0) (near : ‖a-root‖ ≤ R)
    (pos : 0 < r) (sep : r ≤ ‖denominator x‖)
    {F L : ℝ} (precision : e ≤ F*R^3)
    (delivered : ‖halleyDefect x (a-next)‖ ≤ L*R^3) :
    ‖next-root‖ ≤ ((L + ‖x.q‖*((F+B s)*R + ‖x.q‖/2) + 2*‖x.d‖*(F+B s))/r)*R^3 := by
  have hR := (norm_nonneg _).trans near
  refine (halley path w zeroAt near pos sep next).trans ?_
  rw [div_mul_eq_mul_div]
  apply div_le_div_of_nonneg_right _ pos.le
  unfold second first
  have gain : 0 ≤ ‖x.q‖*R + 2*‖x.d‖ := by positivity
  linarith only [delivered,mul_le_mul_of_nonneg_left precision gain]

/-- Explicit budget for component errors after an accepted hybrid
endpoint. Precision counts are absolute in the current coordinates. -/
theorem halley_allocation (path : Walk R a start book s x e d l) (hR : 0 < R)
    {F : ℝ} (precision : e ≤ F*R^3) :
    ‖x.z - orbit a s‖ ≤ F*R^3 ∧ ‖x.d - exactDerivative a s‖ ≤ F*R^2 ∧
      ‖x.q - exactSecond a s‖ ≤ 2*F*R := by
  obtain ⟨f,d',q⟩ := components hR ((path.sound hR.le).2.trans precision)
  rw [show F*R^3/R = F*R^2 by field_simp] at d'
  rw [show 2*(F*R^3)/R^2 = 2*F*R by field_simp] at q
  exact ⟨f,d',q⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection
