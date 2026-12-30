module

public import FractalSharkProofs.VariablePrecision.Quadratic
public import FractalSharkProofs.VariablePrecision.Halley
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Conjugacy for any nondegenerate complex quadratic with distinct
roots α, β. The coordinate w measures displacement from α relative
to displacement from β. All poles of both coordinate maps and of
the original Halley step are excluded explicitly. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Quadratic
noncomputable section

def value (c α β x : ℂ) := c*(x-α)*(x-β)
def slope (c α β x : ℂ) := c*((x-α)+(x-β))

theorem derivatives (c α β x : ℂ) :
    HasDerivAt (value c α β) (slope c α β x) x ∧
    HasDerivAt (slope c α β) (2*c) x := by
  have a := (hasDerivAt_id' x).sub_const α
  have b := (hasDerivAt_id' x).sub_const β
  constructor
  · convert ((a.const_mul c).fun_mul b) using 1
    · rfl
    unfold slope
    ring
  · convert (a.fun_add b).const_mul c using 1
    · rfl
    ring

def coord (α β x : ℂ) := (x-α)/(x-β)

def point (α β w : ℂ) := (α-w*β)/(1-w)

def Step (c α β x y ε : ℂ) : Prop :=
  let z := value c α β x
  let d := slope c α β x
  let H := Halley.divisor z d ((1-ε)*(2*c))
  H ≠ 0 ∧ y = x - 2*z*d/H

variable {c α β x y w ε : ℂ}

theorem point_diff (hw : w ≠ 1) :
    point α β w - β = (α-β)/(1-w) := by
  have h := sub_ne_zero.mpr (Ne.symm hw)
  rw [point]
  field_simp
  ring

theorem point_ne (roots : α ≠ β) (hw : w ≠ 1) : point α β w ≠ β :=
  sub_ne_zero.mp ((point_diff hw).symm ▸
    div_ne_zero (sub_ne_zero.mpr roots) (sub_ne_zero.mpr (Ne.symm hw)) :
    point α β w - β ≠ 0)

theorem coord_point (roots : α ≠ β) (hw : w ≠ 1) : coord α β (point α β w) = w := by
  rw [coord, div_eq_iff (sub_ne_zero.mpr (point_ne roots hw)), point]
  have h := sub_ne_zero.mpr (Ne.symm hw)
  field_simp
  ring

theorem point_coord (roots : α ≠ β) (hx : x ≠ β) : point α β (coord α β x) = x := by
  have nz : 1 - coord α β x ≠ 0 := by
    rw [sub_ne_zero, ne_comm, coord, ne_eq, div_eq_iff (sub_ne_zero.mpr hx), one_mul]
    exact fun eq => roots (sub_right_inj.mp eq)
  rw [point, div_eq_iff nz, coord]
  have h := sub_ne_zero.mpr hx
  field_simp
  ring

/-- The rational model has a pole at 1+εw=0. In addition a finite
next point requires the new coordinate to be different from one.
Together these conditions force the computed Halley divisor to be nonzero. -/
theorem step (lead : c ≠ 0) (roots : α ≠ β) (hw : w ≠ 1)
    (margin : 1+ε*w ≠ 0) (next : advance w ε ≠ 1) :
    Step c α β (point α β w) (point α β (advance w ε)) ε := by
  let t := point α β w - β
  let P := 1+(1+ε)*w+w^2
  have ht : t ≠ 0 := sub_ne_zero.mpr (point_ne roots hw)
  have h : point α β w - α = w*t :=
    (div_eq_iff ht).mp (coord_point roots hw)
  have id : (1-w)*P = (1+ε*w) - w^2*(w+ε) := by unfold P; ring
  have hp : P ≠ 0 := by
    intro eq
    rw [eq, mul_zero, eq_comm, sub_eq_zero] at id
    exact next (by rw [advance, div_eq_iff margin, one_mul, id])
  have H : Halley.divisor (value c α β (point α β w)) (slope c α β (point α β w))
      ((1-ε)*(2*c)) = 2*c^2*t^2*P := by
    unfold Halley.divisor value slope
    rw [h]
    change 2*(c*(w*t+t))^2 - c*(w*t)*t*((1-ε)*(2*c)) = _
    unfold P
    ring
  have nonzero : 2*c^2*t^2*P ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero two_ne_zero (pow_ne_zero 2 lead))
      (pow_ne_zero 2 ht)) hp
  have out : point α β (advance w ε) - β = t*(1+ε*w)/P := by
    rw [point_diff next, show t = (α-β)/(1-w) from point_diff hw]
    have a : 1-w ≠ 0 := sub_ne_zero.mpr (Ne.symm hw)
    have b : 1-advance w ε ≠ 0 := sub_ne_zero.mpr (Ne.symm next)
    rw [div_eq_iff b, advance, one_sub_div margin, ← id]
    field_simp [show 1+w*ε ≠ 0 by rw [mul_comm w ε]; exact margin]
  dsimp only [Step]
  rw [H]
  refine ⟨nonzero, ?_⟩
  apply sub_left_injective (b := β)
  change point α β (advance w ε) - β = _ - β
  rw [out, sub_right_comm, value, slope, h]
  change t*(1+ε*w)/P = t - 2*(c*(w*t)*t)*(c*(w*t+t))/(2*c^2*t^2*P)
  field_simp
  unfold P
  ring

/-- Recovery of the next root ratio for an arbitrary starting point. -/
theorem conjugacy (lead : c ≠ 0) (roots : α ≠ β) (hx : x ≠ β)
    (margin : 1+ε*coord α β x ≠ 0) (next : advance (coord α β x) ε ≠ 1)
    (taken : Step c α β x y ε) :
    y ≠ β ∧ coord α β y = advance (coord α β x) ε := by
  have hw : coord α β x ≠ 1 := by
    rw [coord, ne_eq, div_eq_iff (sub_ne_zero.mpr hx), one_mul]
    exact fun eq => roots (sub_right_inj.mp eq)
  have canonical := step lead roots hw margin next
  rw [point_coord roots hx] at canonical
  rw [taken.2.trans canonical.2.symm]
  exact ⟨point_ne roots next, coord_point roots next⟩

end
end FractalSharkProofs.VariablePrecision.Quadratic
