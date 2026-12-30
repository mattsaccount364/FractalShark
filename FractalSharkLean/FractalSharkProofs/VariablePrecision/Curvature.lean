module

public import FractalSharkProofs.VariablePrecision.Budget
public import FractalSharkProofs.VariablePrecision.QuadraticStep
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The curvature allocation is sharp up to a constant even for a
positive real deficit in the second derivative. For a fixed b it is
the term with exponent 2n+b that eventually dominates. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision

theorem dyadic_target (n b : ℕ) :
    dyadic (curvatureTarget n b) = dyadic n ^ 2 * max (dyadic n) (dyadic b) := by
  rw [curvatureTarget, dyadic_add, two_mul, dyadic_add, sq]
  rcases le_total n b with h | h
  · rw [min_eq_left h, max_eq_left (dyadic_anti h)]
  · rw [min_eq_right h, max_eq_right (dyadic_anti h)]

namespace Quadratic
noncomputable section

/-- For positive inputs and an underestimated curvature the real map
has a plus sign in the denominator. There is no phase cancellation. -/
def positive (r e : ℝ) := r^2*(r+e)/(1+e*r)

theorem positive_cast (r e : ℝ) : advance ↑r ↑e = ↑(positive r e) := by
  unfold advance positive
  push_cast
  rfl

theorem positive_bounds {r e : ℝ} (hr : 0 ≤ r) (sr : r ≤ 1) (he : 0 ≤ e) (se : e ≤ 1) :
    r^2*max r e ≤ positive r e ∧ positive r e ≤ 2*(r^2*max r e) ∧ positive r e ≤ r^2 := by
  have den : 0 < 1+e*r := by positivity
  have h : max r e * (1+e*r) ≤ r+e := by
    rcases le_total r e with le | le
    · rw [max_eq_right le]
      nlinarith only [mul_nonneg hr (sub_nonneg.mpr ((mul_le_of_le_one_left he se).trans se))]
    · rw [max_eq_left le]
      nlinarith only [mul_nonneg he (sub_nonneg.mpr ((mul_le_of_le_one_left hr sr).trans sr))]
  unfold positive
  refine ⟨(le_div_iff₀ den).mpr ?_, (div_le_iff₀ den).mpr ?_, (div_le_iff₀ den).mpr ?_⟩
  · rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left h (sq_nonneg _)
  · have hsum : r+e ≤ 2*max r e := by linarith [le_max_left r e, le_max_right r e]
    calc
      _ ≤ r^2*(2*max r e) := mul_le_mul_of_nonneg_left hsum (sq_nonneg _)
      _ = 2*(r^2*max r e) := by ring
      _ ≤ _ := le_mul_of_one_le_right (by positivity) (by nlinarith)
  · apply mul_le_mul_of_nonneg_left _ (sq_nonneg r)
    nlinarith [mul_nonneg (sub_nonneg.mpr sr) (sub_nonneg.mpr se)]

/-- A genuine step on any quadratic with two distinct roots. In
root-ratio coordinates the requested exponent is attained within one
bit. For e=1 the observed curvature vanishes and the step is Newton's. -/
theorem within_one_bit {c α β : ℂ} (lead : c ≠ 0) (roots : α ≠ β)
    {n : ℕ} (hn : 0 < n) (b : ℕ) :
    let w : ℂ := ↑(dyadic n)
    let ε : ℂ := ↑(dyadic b)
    let u := advance w ε
    Step c α β (point α β w) (point α β u) ε ∧
    dyadic (curvatureTarget n b) ≤ ‖u‖ ∧ ‖u‖ ≤ 2*dyadic (curvatureTarget n b) := by
  dsimp only
  have hr := dyadic_pos n
  have he := dyadic_pos b
  have sr : dyadic n < 1 := (dyadic_anti hn).trans_lt (by norm_num [dyadic])
  have se : dyadic b ≤ 1 := (dyadic_anti (Nat.zero_le b)).trans (by norm_num [dyadic])
  obtain ⟨lo, hi, small⟩ := positive_bounds hr.le sr.le he.le se
  have hw : (↑(dyadic n) : ℂ) ≠ 1 := by exact_mod_cast sr.ne
  have margin : 1 + (↑(dyadic b) : ℂ)*↑(dyadic n) ≠ 0 := by
    exact_mod_cast (show 1 + dyadic b * dyadic n ≠ 0 by positivity)
  have hnext : positive (dyadic n) (dyadic b) < 1 :=
    small.trans_lt (by nlinarith)
  have hnz : advance ↑(dyadic n) ↑(dyadic b) ≠ 1 := by
    rw [positive_cast]
    exact_mod_cast hnext.ne
  refine ⟨step lead roots hw margin hnz, ?_⟩
  rw [dyadic_target, positive_cast, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (by unfold positive; positivity)]
  exact ⟨lo, hi⟩

end
end Quadratic
end FractalSharkProofs.VariablePrecision
