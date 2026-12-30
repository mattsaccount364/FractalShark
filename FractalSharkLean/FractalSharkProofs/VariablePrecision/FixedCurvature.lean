module

public import FractalSharkProofs.VariablePrecision.Halley
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A convergent counterexample in the original real coordinate.
For f(x)=x(x+1) use the fixed curvature 2(1-e) and otherwise exact
arithmetic. Every positive relative deficit e ≤ 1 loses cubic order,
including a deficit as small as any fixed positive dyadic unit. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.FixedCurvature
noncomputable section
open scoped Topology

def f (x : ℝ) := x*(x+1)
def d (x : ℝ) := 2*x+1
def q (e : ℝ) := (1-e)*2

theorem data (x : ℝ) : f 0 = 0 ∧ HasDerivAt f (d x) x ∧ HasDerivAt d 2 x := by
  have id := hasDerivAt_id' x
  refine ⟨by simp [f], ?_, ?_⟩
  · convert id.fun_mul (id.add_const 1) using 1
    · rfl
    unfold d
    ring
  · convert (id.const_mul 2).add_const 1 using 1
    · rfl
    ring

def next (e x : ℝ) :=
  x^2*((1+e)*x+e)/(1+(3+e)*x+(3+e)*x^2)

def run (e x : ℝ) : ℕ → ℝ
  | 0 => x
  | k+1 => next e (run e x k)

variable {e x : ℝ}

/-- This is the ordinary Halley quotient with the single perturbed
input q. The denominator is positive even at e=1. -/
theorem step (he : 0 < e) (hx : 0 < x) :
    0 < Halley.divisor (f x) (d x) (q e) ∧
    next e x = x - 2*f x*d x / Halley.divisor (f x) (d x) (q e) := by
  rw [show Halley.divisor (f x) (d x) (q e) = 2*(1+(3+e)*x+(3+e)*x^2) by
    unfold Halley.divisor f d q
    ring]
  refine ⟨by positivity, ?_⟩
  unfold next f d
  field_simp
  ring

theorem bounds (he : 0 < e) (se : e ≤ 1) (hx : 0 < x) (sx : x ≤ 1) :
    0 < next e x ∧ e/9 * x^2 ≤ next e x ∧ next e x ≤ x^2 := by
  have den : 0 < 1+(3+e)*x+(3+e)*x^2 := by positivity
  have above : 1+(3+e)*x+(3+e)*x^2 ≤ 9 := by
    have small : x^2 ≤ 1 := by nlinarith
    linarith [mul_le_of_le_one_right (show 0 ≤ 3+e by positivity) sx,
      mul_le_of_le_one_right (show 0 ≤ 3+e by positivity) small]
  unfold next
  refine ⟨by positivity, (le_div_iff₀ den).mpr ?_, (div_le_iff₀ den).mpr ?_⟩
  · calc
      _ ≤ e/9*x^2*9 := mul_le_mul_of_nonneg_left above (by positivity)
      _ = x^2*e := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (by positivity)) (sq_nonneg _)
  · apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
    linarith [show 0 ≤ (3+e)*x^2 by positivity]

/-- The true errors stay positive, converge quadratically and
eventually violate every candidate cubic bound. -/
theorem rate (he : 0 < e) (se : e ≤ 1) (hx : 0 < x) (sx : x < 1) :
    (∀ k, 0 < run e x k ∧ e/9 * (run e x k)^2 ≤ run e x (k+1) ∧
      run e x (k+1) ≤ (run e x k)^2) ∧
    Filter.Tendsto (run e x) Filter.atTop (𝓝 0) ∧
    ∀ K : ℝ, ∀ᶠ k in Filter.atTop, K*(run e x k)^3 < run e x (k+1) := by
  have valid (k : ℕ) : 0 < run e x k ∧ run e x k ≤ x := by
    induction k with
    | zero => exact ⟨hx, le_rfl⟩
    | succ k prev =>
      have small := prev.2.trans sx.le
      have b := bounds he se prev.1 small
      rw [run]
      exact ⟨b.1, b.2.2.trans ((by rw [sq]; exact mul_le_of_le_one_left prev.1.le small :
        (run e x k)^2 ≤ run e x k).trans prev.2)⟩
  have both (k : ℕ) := (bounds he se (valid k).1 ((valid k).2.trans sx.le)).2
  have geo (k : ℕ) : run e x k ≤ x^k*x := by
    induction k with
    | zero => simp [run]
    | succ k prev =>
      rw [pow_succ', mul_assoc]
      apply (both k).2.trans
      rw [sq]
      exact mul_le_mul (valid k).2 prev (valid k).1.le hx.le
  have lim : Filter.Tendsto (run e x) Filter.atTop (𝓝 0) :=
    squeeze_zero (fun k => (valid k).1.le) geo
      (by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hx.le sx).mul_const x)
  refine ⟨fun k => ⟨(valid k).1, (both k).1, (both k).2⟩, lim, fun K => ?_⟩
  have vanish : Filter.Tendsto (fun k => K * run e x k) Filter.atTop (𝓝 0) := by
    simpa using lim.const_mul K
  filter_upwards [vanish.eventually (gt_mem_nhds (show 0 < e/9 by positivity))] with k small
  rw [show K*(run e x k)^3 = (K*run e x k)*(run e x k)^2 by ring]
  exact (mul_lt_mul_of_pos_right small (pow_pos (valid k).1 2)).trans_le (both k).1

end
end FractalSharkProofs.VariablePrecision.FixedCurvature
