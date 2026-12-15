module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Solver
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.StepBound

open Halley

/-! Close the gap between the cleared Halley equations and the mixed
bound. Constants are uniform over one isolating region. The model remains
valid for a stale derivative provided its new error budget is supplied. -/

theorem equations {f d h : ℂ} (hd : d ≠ 0) (nz : 2*d^2-f*h ≠ 0) :
    let s := 2*f*d/(2*d^2-f*h)
    let η := f*h/(2*d^2)
    d*s*(1-η) = f ∧ h*s*(1-η) = 2*d*η := by
  let s := 2*f*d/(2*d^2-f*h)
  let η := f*h/(2*d^2)
  have hs : s*(2*d^2-f*h) = 2*f*d := div_mul_cancel₀ _ nz
  have he : η*(2*d^2) = f*h := div_mul_cancel₀ _ (by exact mul_ne_zero (by norm_num) (pow_ne_zero _ hd))
  change d*s*(1-η) = f ∧ h*s*(1-η) = 2*d*η
  constructor
  · apply mul_left_cancel₀ (show (2:ℂ)*d ≠ 0 by exact mul_ne_zero (by norm_num) hd)
    linear_combination hs - s*he
  · apply mul_left_cancel₀ (show (2:ℂ)*d^2 ≠ 0 by exact mul_ne_zero (by norm_num) (pow_ne_zero _ hd))
    linear_combination h*hs - (h*s+2*d)*he

-- Bound the step and defect simultaneously without assuming an exact
-- second derivative. The guarded ratio may refer to clipped inputs.
theorem cubic {f d h s η : ℂ} {e A B : ℝ}
    (step : d*s*(1-η) = f) (curv : h*s*(1-η) = 2*d*η)
    (safe : ‖η‖ ≤ 1/2) (ratio : ‖η‖ ≤ B*e)
    (small : ‖f‖ ≤ A*e) (slope : 1 ≤ ‖d‖) :
    ‖s‖ ≤ 2*A*e ∧ ‖model f d h s‖ ≤ (4*A*B^2)*e^3 := by
  have low := (guarded safe (by norm_num)).1
  have mul := congrArg norm step
  rw [norm_mul,norm_mul] at mul
  have a := mul_le_mul_of_nonneg_right slope (norm_nonneg s)
  have b := mul_le_mul a low (by norm_num) (by positivity)
  have c := congrArg norm (cubic_identity f d h s η step curv)
  rw [norm_mul,norm_mul,norm_pow,norm_pow] at c
  have u := mul_le_mul small (pow_le_pow_left₀ (norm_nonneg _) ratio 2)
    (sq_nonneg _) ((norm_nonneg _).trans small)
  have v := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) low 2)
    (norm_nonneg (model f d h s))
  constructor
  · linarith only [a,b,mul,small]
  · linarith only [c,u,v]

/-- End-to-end local statement for the actual rounded point x-s.
A cleared solve can use cubic above. Any rounding or inexact division
is paid for explicitly by the model-defect premise. -/
theorem local_step (F : ℂ → ℂ) (x root D H f d h s : ℂ)
    {K M A C u v w rounding : ℝ}
    (hk : 0 ≤ K) (hm : 0 ≤ M)
    (inverseBound : ‖(x-s)-root‖ ≤ K*‖F (x-s)‖)
    (taylor : ‖F (x-s)-model (F x) D H s‖ ≤ M*‖s‖^3)
    (size : ‖s‖ ≤ A*‖x-root‖) (hf : ‖F x-f‖ ≤ u) (hd : ‖D-d‖ ≤ v)
    (hh : ‖H-h‖ ≤ w) (solve : ‖model f d h s‖ ≤ C*‖x-root‖^3+rounding) :
    ‖(x-s)-root‖ ≤ K*((C+M*A^3)*‖x-root‖^3 + u + v*A*‖x-root‖ +
      w*A^2*‖x-root‖^2/2 + rounding) := by
  refine (enclose F x root D H f d h s K M hk inverseBound taylor).trans ?_
  apply mul_le_mul_of_nonneg_left _ hk
  have h' := mixed size hf hd hh hm (sub_le_iff_le_add.mpr solve)
  linarith only [h']

/-- The ball enclosing H at the next iterate includes errors in both
inputs D and z. Rounding injected by the second derivative is separate. -/
theorem curvature (z Z d D h H next : ℂ) :
    ‖next - 2*(D^2+Z*H)‖ ≤
      2*(‖d+D‖*‖d-D‖ + ‖z‖*‖h-H‖ + ‖z-Z‖*‖H‖) +
      ‖Attribution.second z d h next‖ := by
  let a := (d+D)*(d-D)
  let b := z*(h-H)
  let c := (z-Z)*H
  have eq : next - 2*(D^2+Z*H) =
      2*(a+b+c)+Attribution.second z d h next := by
    unfold a b c Attribution.second
    ring
  have est := (norm_add_le (a+b) c).trans (add_le_add_left (norm_add_le a b) _)
  rw [eq]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  simp only [a,b,c,norm_mul] at est
  norm_num
  linarith only [est]

-- Transparent bit-loss contract. The five summands cover local
-- truncation, evaluation, first and second derivatives and solve rounding.
-- The bound of eight permits three additional guard bits.
theorem guard_bits {a b c d r : ℚ} {goal : ℕ}
    (ha : a ≤ Solver.unit (goal+3)) (hb : b ≤ Solver.unit (goal+3))
    (hc : c ≤ Solver.unit (goal+3)) (hd : d ≤ Solver.unit (goal+3))
    (hr : r ≤ Solver.unit (goal+3)) :
    a+b+c+d+r ≤ Solver.unit goal := by
  have u : Solver.unit (goal+3) = Solver.unit goal / 8 := by
    rw [Solver.unit,Solver.unit,pow_add,div_div]
    norm_num
  have pos : 0 < Solver.unit goal := by unfold Solver.unit; positivity
  linarith

/-- Conditional Householder ceiling. A fourth or fifth order experiment
needs its own correction proof, but an ideal pass that is already over
this limit cannot win the geometric-price comparison. -/
theorem ideal_ceiling {q r newton higher : ℚ} (hn : q < 1) (hr : r < 1)
    (tooMuch : newton*(1-r) ≤ higher*(1-q)) :
    ¬ higher/(1-r) < newton/(1-q) := by
  rw [Solver.threshold q r newton higher hn hr]
  exact not_lt.mpr tooMuch

end FractalSharkProofs.ReferenceOrbit.GPU.Research.StepBound
