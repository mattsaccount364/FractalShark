module

public import FractalSharkProofs.VariablePrecision.Budget
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-! An iteration may change its arithmetic, its target and its method.
Each transition must refer to the same root and the two stored values.
A quadratic or cubic schedule bounds a sequence of certified radii.
A separate result below concerns the actual errors of a sequence. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision

open scoped Topology

variable {𝕂 : Type*} [RCLike 𝕂] {root x y v z d q z₀ d₀ q₀ : 𝕂}
  {n t : ℕ} {ρ L M h D Q A B C J S a b c j s : ℝ}

/-- The incoming radius is an implication hypothesis. It is supplied
once at the start, then proved after every accepted step. -/
def Gain (root x y : 𝕂) (ρ : ℝ) (n t : ℕ) : Prop :=
  ‖x-root‖ ≤ ρ*dyadic n → ‖y-root‖ ≤ ρ*dyadic t

theorem Gain.newton (hr : 0 ≤ ρ) (hl : 0 ≤ L) (pos : 0 < h) (sep : h ≤ ‖d‖)
    (rem : ‖d₀*(x-root)-z₀‖ ≤ L/2*‖x-root‖^2)
    (vz : ‖z-z₀‖ ≤ A) (vd : ‖d-d₀‖ ≤ B) (step : Trial x y z d v J S)
    (order : t ≤ 2*n) (value : AtBits A a t) (slope : AtBits B b (t-n))
    (division : AtBits J j t) (storage : AtBits S s t)
    (scale : s + (L/2*ρ^2 + b*ρ + a + j)/h ≤ ρ) : Gain root x y ρ n t := by
  intro near
  have tail := rem.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) near 2)
    (show 0 ≤ L/2 by positivity))
  exact (Newton.forward near tail vz vd step pos sep).trans
    (newton_budget hr hl pos order value slope division storage scale)

/-- Set t to any target satisfying the three allocated precisions.
In particular one may cap it by the requested output precision and
by curvatureTarget n k when only k curvature bits are available. -/
theorem Gain.halley (hr : 0 ≤ ρ) (hm : 0 ≤ M)
    (pos : 0 < h) (sep : h ≤ ‖Halley.divisor z d q‖) (hd : ‖d‖ ≤ D) (hq : ‖q‖ ≤ Q)
    (rem : ‖Halley.model z₀ d₀ q₀ (x-root)‖ ≤ M/6*‖x-root‖^3)
    (vz : ‖z-z₀‖ ≤ A) (vd : ‖d-d₀‖ ≤ B) (vq : ‖q-q₀‖ ≤ C)
    (step : Trial x y (2*z*d) (Halley.divisor z d q) v J S)
    (order : t ≤ 3*n) (value : AtBits A a t) (slope : AtBits B b (t-n))
    (curve : AtBits C c (t-2*n)) (division : AtBits J j t) (storage : AtBits S s t)
    (scale : Halley.bound ρ D Q (a + b*ρ + c*ρ^2/2 + M/6*ρ^3) j s h ≤ ρ) :
    Gain root x y ρ n t := by
  intro near
  have tail := rem.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) near 3)
    (show 0 ≤ M/6 by positivity))
  exact (Halley.forward near (Halley.perturb near tail vz vd vq) step pos sep hd hq).trans
    (halley_budget hr hm pos ((norm_nonneg _).trans hd) ((norm_nonneg _).trans hq)
      order value slope curve division storage scale)

/-- This version is for a finite, possibly clipped schedule. Nothing
is assumed about discarded trials or any later arithmetic. -/
theorem chain {p : ℕ → 𝕂} {bits : ℕ → ℕ} (last : ℕ)
    (start : ‖p 0-root‖ ≤ ρ*dyadic (bits 0))
    (steps : ∀ i < last, Gain root (p i) (p (i+1)) ρ (bits i) (bits (i+1))) :
    ‖p last-root‖ ≤ ρ*dyadic (bits last) := by
  induction last with
  | zero => exact start
  | succ i ih => exact steps i (Nat.lt_succ_self i) (ih fun j hj => steps j (by omega))

/-- An unbounded schedule of successful certificates gives convergence
to the specified root. No conclusion about finding such a schedule or
converging past a fixed storage floor is needed. -/
theorem converges {p : ℕ → 𝕂} {bits : ℕ → ℕ}
    (start : ‖p 0-root‖ ≤ ρ*dyadic (bits 0))
    (steps : ∀ i, Gain root (p i) (p (i+1)) ρ (bits i) (bits (i+1)))
    (growth : Filter.Tendsto bits Filter.atTop Filter.atTop) :
    Filter.Tendsto p Filter.atTop (𝓝 root) := by
  have vanish : Filter.Tendsto dyadic Filter.atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  exact squeeze_zero (fun _ => norm_nonneg _) (fun i => chain i start (fun j _ => steps j))
    (by simpa using (vanish.comp growth).const_mul ρ)

/-- A finite-constant form of the inexact Newton order criterion.
Here the defect measures the displacement after storage. It permits
cancellation between channel errors. This equivalence concerns the
quadratic inequality, separately from existence of a convergent run. -/
theorem quadratic_iff {domain : Set 𝕂} {f f₁ : 𝕂 → 𝕂} {p : ℕ → 𝕂}
    (convex : Convex ℝ domain) (ha : root ∈ domain) (zero : f root = 0)
    (diff : DerivativeOn f f₁ domain) (hl : 0 ≤ L) (lip : Variation f₁ domain L)
    (inside : ∀ k, p k ∈ domain) (pos : 0 < h) (sep : ∀ k, h ≤ ‖f₁ (p k)‖) :
    (∃ K : ℝ, 0 ≤ K ∧ ∀ k, ‖p (k+1)-root‖ ≤ K*‖p k-root‖^2) ↔
    (∃ K : ℝ, 0 ≤ K ∧ ∀ k,
      ‖(p k-p (k+1)) - f (p k)/f₁ (p k)‖ ≤ K*‖p k-root‖^2) := by
  have gap (k : ℕ) := by
    have t := linear_error convex (inside k) ha diff lip
    rw [zero, zero_sub, ← neg_sub (p k) root, mul_neg, sub_neg_eq_add,
      neg_add_eq_sub, norm_neg] at t
    exact abs_le.mp (Newton.defect_gap pos (sep k) t (p (k+1)))
  constructor
  · rintro ⟨K, hk, bound⟩
    refine ⟨K+L/2/h, by positivity, fun k => ?_⟩
    rw [add_mul, div_mul_eq_mul_div]
    linarith only [bound k, (gap k).1]
  · rintro ⟨K, hk, bound⟩
    refine ⟨K+L/2/h, by positivity, fun k => ?_⟩
    rw [add_mul, div_mul_eq_mul_div]
    linarith only [bound k, (gap k).2]

end FractalSharkProofs.VariablePrecision
