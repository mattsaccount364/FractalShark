module

public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.AffineMap
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Remainders for scalar Newton and Halley iteration. Restricting a
real or complex function to the real segment between the iterate and
the root retains the factors 1/2 and 1/6, including for complex data. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision

variable {𝕂 : Type*} [RCLike 𝕂] {s : Set 𝕂} {x y : 𝕂}
  {f d q : 𝕂 → 𝕂} {L : ℝ}

/-- The derivative field is supplied explicitly so that a recurrence
computing it can be connected by a pointwise differentiation theorem. -/
def DerivativeOn (f d : 𝕂 → 𝕂) (s : Set 𝕂) : Prop :=
  ∀ z ∈ s, HasDerivAt f (d z) z

def Variation (d : 𝕂 → 𝕂) (s : Set 𝕂) (L : ℝ) : Prop :=
  ∀ a ∈ s, ∀ b ∈ s, ‖d a - d b‖ ≤ L * ‖a - b‖

/-- Compare the norm along the segment to a real scalar majorant.
Only derivatives of the function, never of its norm at zero, are used. -/
private theorem segment_bound (hs : Convex ℝ s) (hx : x ∈ s) (hy : y ∈ s)
    (hd : DerivativeOn f d s) {B B' : ℝ → ℝ} (zero : B 0 = 0)
    (diff : ∀ t, HasDerivAt B (B' t) t)
    (bound : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖d (AffineMap.lineMap x y t)‖ * ‖y-x‖ ≤ B' t) :
    ‖f y - f x‖ ≤ B 1 := by
  let line := (AffineMap.lineMap x y : ℝ → 𝕂)
  let g := fun t => f (line t) - f x
  have inside : Set.MapsTo line (Set.Icc 0 1) s := hs.mapsTo_lineMap hx hy
  have dg (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      HasDerivAt g (d (line t) * (y-x)) t := by
    have h := HasDerivAt.comp t (hd _ (inside ht))
      (show HasDerivAt line (y-x) t from AffineMap.hasDerivAt_lineMap)
    exact h.sub_const (f x)
  have h := image_norm_le_of_norm_deriv_right_le_deriv_boundary
    (f := g) (a := 0) (b := 1) (f' := fun t => d (line t) * (y-x))
    (fun t ht => (dg t ht).continuousAt.continuousWithinAt)
    (fun t ht => (dg t (Set.Ico_subset_Icc_self ht)).hasDerivWithinAt)
    (by simp [g, line, zero]) diff
    (fun t ht => by rw [norm_mul]; exact bound t (Set.Ico_subset_Icc_self ht))
  simpa [g, line] using h (show (1 : ℝ) ∈ Set.Icc 0 1 from ⟨zero_le_one, le_rfl⟩)

private theorem line_distance {t : ℝ} (ht : 0 ≤ t) :
    ‖AffineMap.lineMap x y t - x‖ = t * ‖y-x‖ := by
  rw [AffineMap.lineMap_apply_module', add_sub_cancel_right, norm_smul,
    Real.norm_eq_abs, abs_of_nonneg ht]

/-- First-order Taylor error under a Lipschitz derivative. -/
theorem linear_error (hs : Convex ℝ s) (hx : x ∈ s) (hy : y ∈ s)
    (hd : DerivativeOn f d s) (lip : Variation d s L) :
    ‖f y - f x - d x * (y-x)‖ ≤ L / 2 * ‖y-x‖^2 := by
  let g := fun z => f z - d x * (z-x)
  have dg : DerivativeOn g (fun z => d z - d x) s := by
    intro z hz
    simpa [g] using (hd z hz).fun_sub (((hasDerivAt_id' z).sub_const x).const_mul (d x))
  let C := L / 2 * ‖y-x‖^2
  have h : ‖g y - g x‖ ≤ C * (1 : ℝ)^2 := by
    refine segment_bound hs hx hy dg (B := fun t => C*t^2)
      (B' := fun t => C*(2*t)) (by simp) ?_ ?_
    · intro t
      simpa using ((hasDerivAt_id' t).fun_pow 2).const_mul C
    · intro t ht
      have h := lip _ (hs.mapsTo_lineMap hx hy ht) x hx
      rw [line_distance ht.1] at h
      exact (mul_le_mul_of_nonneg_right h (norm_nonneg _)).trans_eq (by unfold C; ring)
  simpa [g, C, sub_right_comm (f y) (d x * (y-x))] using h

/-- A Lipschitz second derivative suffices for the cubic remainder.
Apply the previous estimate to the derivative on each subsegment. -/
theorem quadratic_error (hs : Convex ℝ s) (hx : x ∈ s) (hy : y ∈ s)
    (hd : DerivativeOn f d s) (hq : DerivativeOn d q s) (lip : Variation q s L) :
    ‖f y - f x - d x * (y-x) - q x * (y-x)^2 / 2‖ ≤ L / 6 * ‖y-x‖^3 := by
  let g := fun z => f z - f x - d x * (z-x) - q x * (z-x)^2 / 2
  have dg : DerivativeOn g (fun z => d z - d x - q x * (z-x)) s := by
    intro z hz
    have dz := (hasDerivAt_id' z).sub_const x
    have h := (((hd z hz).sub_const (f x)).fun_sub (dz.const_mul (d x))).fun_sub
      (((dz.fun_pow 2).const_mul (q x)).div_const 2)
    convert h using 1
    push_cast
    ring
  let C := L / 6 * ‖y-x‖^3
  have h : ‖g y - g x‖ ≤ C * (1 : ℝ)^3 := by
    refine segment_bound hs hx hy dg (B := fun t => C*t^3)
      (B' := fun t => C*(3*t^2)) (by simp) ?_ ?_
    · intro t
      simpa using ((hasDerivAt_id' t).fun_pow 3).const_mul C
    · intro t ht
      have h := linear_error hs hx (hs.mapsTo_lineMap hx hy ht) hq lip
      rw [line_distance ht.1] at h
      exact (mul_le_mul_of_nonneg_right h (norm_nonneg _)).trans_eq (by unfold C; ring)
  simpa [g, C] using h

end FractalSharkProofs.VariablePrecision
