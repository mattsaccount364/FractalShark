module

public import FractalSharkProofs.VariablePrecision.Newton
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact worst-case error for independent absolute perturbations.
All losses can point in the same direction, even on a real quadratic.
The examples concern admissible observations and do not assert that
any particular floating-point instruction realizes the adversary. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Newton
noncomputable section

variable {R L m A B J S T : ℝ}

/-- The polynomial has slope m at R and slope m + L R at the zero.
Its Taylor remainder, slope underestimate, value overestimate, division
residual and storage error all contribute with the same sign. -/
theorem attained (𝕂 : Type*) [RCLike 𝕂] (hr : 0 ≤ R) (hl : 0 ≤ L)
    (ha : 0 ≤ A) (hb : 0 ≤ B) (hj : 0 ≤ J) (hs : 0 ≤ S) (safe : B < m) :
    ∃ w : Sample 𝕂 R L m A B J S, ‖w.after - w.root‖ = bound R L m A B J S := by
  let f := fun t : 𝕂 => (m : 𝕂)*t + (L : 𝕂)/2*t*(2*(R : 𝕂)-t)
  let d := fun t : 𝕂 => (m : 𝕂) + (L : 𝕂)*((R : 𝕂)-t)
  let excess := (L/2*R^2 + B*R + A + J)/(m-B)
  have hm := hb.trans safe.le
  have hp := sub_pos.mpr safe
  have pay : (m-B)*excess = L/2*R^2 + B*R + A + J :=
    mul_div_cancel₀ _ hp.ne'
  have update : Trial (R : 𝕂) (-(↑(S+excess) : 𝕂)) (f R + A)
      (↑(m-B) : 𝕂) (↑(R+excess) : 𝕂) J S := by
    constructor
    · have charge := congrArg (fun t : ℝ => (t : 𝕂)) pay
      push_cast at charge
      rw [show f R + (A : 𝕂) - ↑(m-B) * ↑(R+excess) = -(J : 𝕂) by
        unfold f
        push_cast
        rw [mul_add ((m : 𝕂)-↑B), charge]
        ring, norm_neg, RCLike.norm_ofReal, abs_of_nonneg hj]
    · rw [show (R : 𝕂) - -↑(S+excess) - ↑(R+excess) = ↑S by push_cast; ring,
        RCLike.norm_ofReal, abs_of_nonneg hs]
  have diff : DerivativeOn f d Set.univ := by
    intro t _
    have ht := hasDerivAt_id' t
    have h := (ht.const_mul (m : 𝕂)).fun_add
      ((ht.const_mul ((L : 𝕂)/2)).fun_mul (ht.const_sub (2*(R : 𝕂))))
    convert h using 1
    unfold d
    ring
  have lip : Variation d Set.univ L := by
    intro a _ b _
    rw [show d a - d b = (L : 𝕂)*(b-a) by unfold d; ring, norm_mul,
      RCLike.norm_ofReal, abs_of_nonneg hl, norm_sub_rev]
  have atR : d R = (m : 𝕂) := by simp [d]
  refine ⟨{
    f := f, derivative := d, domain := Set.univ, root := 0,
    before := R, after := -(↑(S+excess) : 𝕂), value := f R + A,
    slope := ↑(m-B), trial := ↑(R+excess), convex := convex_univ,
    start := Set.mem_univ _, finish := Set.mem_univ _, zero := by simp [f],
    near := by rw [sub_zero, RCLike.norm_ofReal, abs_of_nonneg hr],
    diff := diff, lip := lip, margin := by rw [atR, RCLike.norm_ofReal, abs_of_nonneg hm],
    functionError := by rw [add_sub_cancel_left, RCLike.norm_ofReal, abs_of_nonneg ha],
    derivativeError := ?_, update := update }, ?_⟩
  · rw [atR, RCLike.ofReal_sub, sub_right_comm, sub_self, zero_sub, norm_neg,
      RCLike.norm_ofReal, abs_of_nonneg hb]
  · have he : 0 ≤ excess := by unfold excess; positivity
    change ‖-(↑(S+excess) : 𝕂) - 0‖ = S + excess
    rw [sub_zero, norm_neg, RCLike.norm_ofReal, abs_of_nonneg (add_nonneg hs he)]

/-- An exact test for a uniform guarantee. A failed test concerns
the class of problems, not the outcome of an individual trial. -/
theorem target_iff (𝕂 : Type*) [RCLike 𝕂] (hr : 0 ≤ R) (hl : 0 ≤ L)
    (ha : 0 ≤ A) (hb : 0 ≤ B) (hj : 0 ≤ J) (hs : 0 ≤ S) (safe : B < m) :
    (∀ w : Sample 𝕂 R L m A B J S, ‖w.after-w.root‖ ≤ T) ↔
      L/2*R^2 + B*R + A + J ≤ (T-S)*(m-B) := by
  rw [← div_le_iff₀ (sub_pos.mpr safe), le_sub_iff_add_le', ← bound]
  constructor
  · intro all
    obtain ⟨w, equality⟩ := attained 𝕂 hr hl ha hb hj hs safe
    exact equality ▸ all w
  · exact fun budget w => (w.accuracy hl safe).trans budget

/-- Across any collection of positive radii with a common divisor
margin, a uniform quadratic guarantee is equivalent to the four
separate orders. Constants may change in the two directions. This
quantifies over all admissible data at each radius, so no cancellation
between particular observed errors is assumed. -/
theorem uniform_iff (𝕂 : Type*) [RCLike 𝕂] {ι : Type*}
    {r a b j s : ι → ℝ} {g : ℝ} (hl : 0 ≤ L) (hg : 0 < g) (hm : 0 < m)
    (hr : ∀ i, 0 < r i) (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i)
    (hj : ∀ i, 0 ≤ j i) (hs : ∀ i, 0 ≤ s i) (margin : ∀ i, g ≤ m-b i) :
    (∃ K : ℝ, 0 ≤ K ∧ ∀ i, ∀ w : Sample 𝕂 (r i) L m (a i) (b i) (j i) (s i),
      ‖w.after-w.root‖ ≤ K*(r i)^2) ↔
    (∃ C : ℝ, 0 ≤ C ∧ ∀ i, a i ≤ C*(r i)^2 ∧ b i ≤ C*r i ∧
      j i ≤ C*(r i)^2 ∧ s i ≤ C*(r i)^2) := by
  have safe (i : ι) := sub_pos.mp (hg.trans_le (margin i))
  constructor
  · rintro ⟨K, hk, all⟩
    refine ⟨K + K*m, by positivity, fun i => ?_⟩
    have pay := (target_iff 𝕂 (hr i).le hl (ha i) (hb i) (hj i) (hs i) (safe i)).mp (all i)
    have tail := mul_nonneg (show 0 ≤ L/2 by positivity) (sq_nonneg (r i))
    have slope := mul_nonneg (hb i) (hr i).le
    have nonneg := add_nonneg (add_nonneg (add_nonneg tail slope) (ha i)) (hj i)
    have storage := nonneg_of_mul_nonneg_left (nonneg.trans pay) (sub_pos.mpr (safe i))
    have total := pay.trans (mul_le_mul (sub_le_self _ (hs i)) (sub_le_self _ (hb i))
      (sub_pos.mpr (safe i)).le (mul_nonneg hk (sq_nonneg _)))
    have extra := mul_nonneg hk (sq_nonneg (r i))
    have more := mul_nonneg extra hm.le
    refine ⟨?_, (mul_le_mul_iff_left₀ (hr i)).mp ?_, ?_, ?_⟩ <;>
      linarith only [total, storage, tail, slope, ha i, hj i, extra, more]
  · rintro ⟨C, hc, channels⟩
    refine ⟨C+(L/2+3*C)/g, by positivity, fun i => ?_⟩
    apply (target_iff 𝕂 (hr i).le hl (ha i) (hb i) (hj i) (hs i) (safe i)).mpr
    obtain ⟨value, slope, division, storage⟩ := channels i
    calc
      _ ≤ (L/2+3*C)*(r i)^2 := by
        linarith only [value, mul_le_mul_of_nonneg_right slope (hr i).le, division]
      _ = ((L/2+3*C)/g*(r i)^2)*g := by field_simp
      _ ≤ _ := by
        have fit : (L/2+3*C)/g*(r i)^2 ≤ (C+(L/2+3*C)/g)*(r i)^2-s i := by
          rw [le_sub_iff_add_le, add_mul, add_comm]
          exact add_le_add storage le_rfl
        exact mul_le_mul fit (margin i) hg.le
          ((show 0 ≤ (L/2+3*C)/g*(r i)^2 by positivity).trans fit)

/-- With insufficient slope precision even a linear function can
retain only a constant fraction of the old error at every step.
The quotient and coordinate subtraction here are both exact. -/
theorem fixed_slope (x b : ℝ) (hx : 0 < x) (hb : 0 < b) :
    Trial x (x*b/(1+b)) x (1+b) (x/(1+b)) 0 0 ∧
    x*b/(1+b) / x = b/(1+b) := by
  have pos : 0 < 1+b := by positivity
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · rw [mul_div_cancel₀ _ pos.ne', sub_self, norm_zero]
  · rw [show x - x*b/(1+b) - x/(1+b) = 0 by field_simp; ring, norm_zero]
  · field_simp

/-- The relative allowance can pass with a fixed linear contraction
factor. At a positive dyadic x, the lower step power x/4 is conservative
and 1/2 is a safe lower divisor for the identity function. -/
theorem relative_allowance (x unit : ℝ) (hx : 0 < x) :
    let y := x/1048576
    let v := x-y
    Trial x y x 1 v y 0 ∧ x/4 ≤ ‖v‖ ∧
      ‖(x-y)-v‖ + ‖x-1*v‖/(1/2) < max unit (x/4/65536) ∧
      y/x = 1/1048576 := by
  dsimp only
  have hy : 0 < x/1048576 := by positivity
  have hv : 0 ≤ x - x/1048576 := by linarith
  rw [one_mul, sub_sub_cancel, sub_self, norm_zero, Real.norm_eq_abs, abs_of_nonneg hv,
    Real.norm_eq_abs, abs_of_pos hy]
  refine ⟨⟨?_, ?_⟩, by linarith, lt_of_lt_of_le ?_ (le_max_right _ _), ?_⟩
  · rw [one_mul, sub_sub_cancel, Real.norm_eq_abs, abs_of_pos hy]
  · rw [sub_self, norm_zero]
  · linarith
  · field_simp

/-- Failure arbitrarily close to the root, for any quadratic constant
and even if the absolute floor is zero. -/
theorem allowance_not_quadratic (unit K δ : ℝ) (hk : 0 ≤ K) (hd : 0 < δ) :
    ∃ x : ℝ, 0 < x ∧ x < δ ∧
      let y := x/1048576
      let v := x-y
      Trial x y x 1 v y 0 ∧ x/4 ≤ ‖v‖ ∧
        ‖(x-y)-v‖ + ‖x-1*v‖/(1/2) < max unit (x/4/65536) ∧ K*x^2 < y := by
  let x := min (δ/2) (1/(1048576*(K+1)))
  have pos : 0 < x := by unfold x; positivity
  have small : x*(1048576*(K+1)) ≤ 1 :=
    (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  obtain ⟨trial, power, paid, _⟩ := relative_allowance x unit pos
  refine ⟨x, pos, (min_le_left _ _).trans_lt (by linarith), trial, power, paid, ?_⟩
  have bound : K*x < 1/1048576 := by linarith
  linarith only [mul_lt_mul_of_pos_right bound pos]

end
end FractalSharkProofs.VariablePrecision.Newton
