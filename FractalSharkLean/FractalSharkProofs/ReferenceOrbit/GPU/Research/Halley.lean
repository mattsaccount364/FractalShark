module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.LinearCombination

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Halley

open FractalSharkProofs.DirectPrecision.ReturnMap

/-! Only local hypotheses are needed. In particular a slope bound is on
secants to the isolated root, not just on the magnitude of a derivative.
Use the *actual* displacement x-y in the residual, including rounding. -/

noncomputable def model (f d h s : ℂ) := f - d*s + h*s^2/2

theorem guarded {η : ℂ} {q : ℝ} (b : ‖η‖ ≤ q) (small : q < 1) :
    1-q ≤ ‖1-η‖ ∧ 1-η ≠ 0 := by
  have h : 1-q ≤ ‖1-η‖ := by
    have := norm_sub_norm_le (1:ℂ) η
    rw [norm_one] at this
    linarith
  exact ⟨h, norm_pos_iff.mp (by linarith)⟩

/-- Cleared Halley step. The remaining quadratic-model residual is cubic
when the normalized curvature η shrinks linearly with the current error. -/
theorem cubic_identity (f d h s η : ℂ) (step : d*s*(1-η) = f)
    (curv : h*s*(1-η) = 2*d*η) :
    model f d h s * (1-η)^2 = f*η^2 := by
  unfold model
  linear_combination (2*η-1)*step + (s*(1-η)/2)*curv

theorem sensitivity (n a b : ℂ) (ha : 1-a ≠ 0) (hb : 1-b ≠ 0) :
    ‖n/(1-a)-n/(1-b)‖ = ‖n‖*‖a-b‖ / (‖1-a‖*‖1-b‖) := by
  rw [div_sub_div _ _ ha hb, show n*(1-b)-(1-a)*n = n*(a-b) by ring,
      norm_div,norm_mul,norm_mul]

theorem perturb (f d h F D H s : ℂ) :
    ‖model F D H s - model f d h s‖ ≤
      ‖F-f‖ + ‖D-d‖*‖s‖ + ‖H-h‖*‖s‖^2/2 := by
  have id : model F D H s - model f d h s =
      ((F-f)-(D-d)*s) + (H-h)*s^2/2 := by unfold model; ring
  rw [id]
  refine (norm_add_le _ _).trans (add_le_add (norm_sub_le _ _) le_rfl |>.trans ?_)
  simp [norm_pow]

/-- Generic local error bound. K can be supplied by an isolating secant
enclosure. The Taylor remainder may be obtained without differentiation
from the exact polynomial recurrence below. -/
theorem enclose (F : ℂ → ℂ) (x root d h f₀ d₀ h₀ s : ℂ) (K M : ℝ)
    (hk : 0 ≤ K) (inv : ‖(x-s)-root‖ ≤ K*‖F (x-s)‖)
    (rem : ‖F (x-s)-model (F x) d h s‖ ≤ M*‖s‖^3) :
    ‖(x-s)-root‖ ≤ K*(‖model f₀ d₀ h₀ s‖ +
      (‖F x-f₀‖ + ‖d-d₀‖*‖s‖ + ‖h-h₀‖*‖s‖^2/2) + M*‖s‖^3) := by
  refine inv.trans (mul_le_mul_of_nonneg_left ?_ hk)
  have a := norm_sub_norm_le (F (x-s)) (model (F x) d h s)
  have b := norm_sub_norm_le (model (F x) d h s) (model f₀ d₀ h₀ s)
  linarith only [a,b,rem,perturb f₀ d₀ h₀ (F x) d h s]

/-- Budget in normalized coordinates. The error powers explain the
asymmetric bit allocations. The solve defect includes rounding. -/
theorem mixed {e A B C u v w r : ℝ} {s f d h : ℂ}
    (hs : ‖s‖ ≤ A*e) (hf : ‖f‖ ≤ u) (hd : ‖d‖ ≤ v) (hh : ‖h‖ ≤ w)
    (hm : 0 ≤ B) (defect : r ≤ C*e^3) :
    r + (‖f‖+‖d‖*‖s‖+‖h‖*‖s‖^2/2) + B*‖s‖^3 ≤
      (C+B*A^3)*e^3 + u + v*A*e + w*A^2*e^2/2 := by
  have hv := mul_le_mul hd hs (norm_nonneg _) ((norm_nonneg _).trans hd)
  have hw := mul_le_mul hh (pow_le_pow_left₀ (norm_nonneg _) hs 2)
    (sq_nonneg _) ((norm_nonneg _).trans hh)
  have hb := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hs 3) hm
  linarith only [defect,hf,hv,hw,hb]

/-- Coefficients of the exact return map at any complex center. The last
coordinate is a divided remainder, well-defined even at increment zero. -/
structure Jet where
  z : ℂ
  d : ℂ
  half : ℂ
  tail : ℂ

noncomputable def quad (j : Jet) (u : ℂ) := j.z+j.d*u+j.half*u^2

noncomputable def advance (x u : ℂ) (j : Jet) : Jet :=
  ⟨j.z^2+x,2*j.z*j.d+1,j.d^2+2*j.z*j.half,
   (2*quad j u + j.tail*u^3)*j.tail + 2*j.d*j.half + u*j.half^2⟩

noncomputable def jet (x u : ℂ) : ℕ → Jet
  | 0 => ⟨0,0,0,0⟩
  | p+1 => advance x u (jet x u p)

theorem expansion (x u : ℂ) (p : ℕ) :
    orbit (x+u) p = quad (jet x u p) u + (jet x u p).tail*u^3 := by
  induction p with
  | zero => simp [jet,quad,orbit]
  | succ p ih =>
    rw [orbit,ih,jet]
    dsimp only [advance,quad]
    ring

theorem coefficients (x u : ℂ) (p : ℕ) :
    (jet x u p).z = orbit x p ∧ (jet x u p).d = Disk.secant x x p ∧
    (jet x u p).half = (jet x 0 p).half := by
  induction p generalizing u with
  | zero => simp [jet,orbit,Disk.secant]
  | succ p ih =>
    simp only [jet,advance,orbit,Disk.secant,(ih u).1,(ih u).2.1,(ih u).2.2,
      (ih 0).1,(ih 0).2.1, two_mul, true_and]

theorem third (x : ℂ) (p : ℕ) :
    let j := jet x 0 p
    6*(jet x 0 (p+1)).tail = 2*(3*j.d*(2*j.half)+j.z*(6*j.tail)) := by
  dsimp [jet,advance,quad]
  ring

theorem return_remainder (x s : ℂ) (p : ℕ) :
    ‖orbit (x-s) p - model (orbit x p) (Disk.secant x x p)
      (2*(jet x 0 p).half) s‖ = ‖(jet x (-s) p).tail‖*‖s‖^3 := by
  have a := coefficients x (-s) p
  rw [sub_eq_add_neg x s,expansion,quad,a.1,a.2.1,a.2.2,model]
  rw [show ∀ u v w t : ℂ, u+v*(-s)+w*(-s)^2+t*(-s)^3 -
    (u-v*s+2*w*s^2/2) = t*(-s)^3 by intros; ring, norm_mul,norm_pow,norm_neg]

/-- A posteriori inverse bound using the same disk as Disk.pair_sound. -/
theorem inverse {x root d : ℂ} {p : ℕ} {t : ℝ}
    (zero : orbit root p = 0) (slope : ‖Disk.secant x root p - d‖ ≤ t)
    (sep : t < ‖d‖) : ‖x-root‖ ≤ (‖d‖-t)⁻¹ * ‖orbit x p‖ := by
  have low : ‖d‖-t ≤ ‖Disk.secant x root p‖ := by
    rw [norm_sub_rev] at slope
    linarith only [slope,norm_sub_norm_le d (Disk.secant x root p)]
  have eq := Disk.factor x root p
  rw [zero,sub_zero] at eq
  rw [eq,norm_mul,← div_eq_inv_mul, le_div_iff₀ (by linarith : 0 < ‖d‖-t)]
  exact mul_le_mul_of_nonneg_left low (norm_nonneg _)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Halley
