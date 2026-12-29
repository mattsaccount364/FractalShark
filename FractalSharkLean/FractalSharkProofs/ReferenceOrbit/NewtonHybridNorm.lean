module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Research arithmetic for a mixed-precision return. Weight by the
size of a parameter correction. The same scalar then budgets a function,
its slope times the correction, and half its curvature times the square
of the correction. Neither the observations nor the denominators of a
divided difference need to have exact machine representations. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
noncomputable section

open FeatureEndpoint NewtonHybridJet

/-- ℓ¹ of the Taylor coefficients on scale r. All values of r used as
a norm are positive. Zero is useful for a value-only specialization. -/
def size (r : ℝ) (x : Jet) : ℝ := ‖x.z‖ + r * ‖x.d‖ + r^2 / 2 * ‖x.q‖

variable {r e : ℝ} {x y z : Jet}

theorem nonneg (hr : 0 ≤ r) (x : Jet) : 0 ≤ size r x := by
  unfold size
  positivity

@[simp] theorem zero (r : ℝ) : size r 0 = 0 := by
  change size r Jet.zero = 0
  simp [size, Jet.zero]

@[simp] theorem on_scalar (r : ℝ) (c : ℂ) : size r (scalar c) = ‖c‖ := by
  simp [size,scalar]

@[simp] theorem one (r : ℝ) : size r 1 = 1 := by
  change size r (scalar 1) = 1
  simp

@[simp] theorem parameter (r : ℝ) (c : ℂ) : size r (variableAt c) = ‖c‖ + r := by
  simp [size,variableAt]

@[simp] theorem opposite (r : ℝ) (x : Jet) : size r (-x) = size r x := by
  change size r (neg x) = _
  simp [size,neg]

theorem value (hr : 0 ≤ r) (x : Jet) : ‖x.z‖ ≤ size r x :=
  (le_add_of_nonneg_right (mul_nonneg hr (norm_nonneg x.d))).trans
    (le_add_of_nonneg_right (by positivity))

theorem slope (hr : 0 < r) (h : size r x ≤ e) : ‖x.d‖ ≤ e/r := by
  rw [le_div_iff₀ hr,mul_comm]
  exact le_trans (le_trans (le_add_of_nonneg_left (norm_nonneg x.z))
    (le_add_of_nonneg_right (by positivity))) h

theorem curvature (hr : 0 < r) (h : size r x ≤ e) : ‖x.q‖ ≤ 2*e/r^2 := by
  rw [le_div_iff₀ (sq_pos_of_pos hr)]
  unfold size at h
  linarith only [h, norm_nonneg x.z, mul_nonneg hr.le (norm_nonneg x.d)]

theorem triangle (hr : 0 ≤ r) (x y : Jet) :
    size r (x+y) ≤ size r x + size r y := by
  rw [add_data]
  dsimp [size,plus]
  linarith only [norm_add_le x.z y.z, mul_le_mul_of_nonneg_left (norm_add_le x.d y.d) hr,
    mul_le_mul_of_nonneg_left (norm_add_le x.q y.q) (show 0 ≤ r^2/2 by positivity)]

theorem sub (hr : 0 ≤ r) (x y : Jet) : size r (x-y) ≤ size r x + size r y := by
  rw [sub_eq_add_neg]
  exact (triangle hr x (-y)).trans (by rw [opposite])

theorem symm (r : ℝ) (x y : Jet) : size r (x-y) = size r (y-x) := by
  rw [← neg_sub,opposite]

theorem via (hr : 0 ≤ r) (x y z : Jet) : size r (x-z) ≤ size r (x-y) + size r (y-z) := by
  simpa only [sub_add_sub_cancel] using triangle hr (x-y) (y-z)

theorem add_error (hr : 0 ≤ r) (x y : Jet) : size r x ≤ size r y + size r (x-y) := by
  simpa using via hr x y 0 |>.trans (add_comm _ _).le

/-- The unused degree-three and degree-four terms are nonnegative. -/
theorem product (hr : 0 ≤ r) (x y : Jet) :
    size r (x*y) ≤ size r x * size r y := by
  have d := norm_add_le (x.d*y.z) (x.z*y.d)
  have q := (norm_add_le (x.q*y.z+2*x.d*y.d) (x.z*y.q)).trans
    (add_le_add_left (norm_add_le _ _) _)
  simp only [norm_mul,Complex.norm_ofNat] at d q
  rw [mul_data]
  dsimp [size,times]
  rw [norm_mul x.z y.z]
  have extra : 0 ≤ r^3/2 * (‖x.d‖*‖y.q‖+‖x.q‖*‖y.d‖) + r^4/4 * ‖x.q‖*‖y.q‖ := by
    positivity
  linarith only [extra, mul_le_mul_of_nonneg_left d hr,
    mul_le_mul_of_nonneg_left q (show 0 ≤ r^2/2 by positivity)]

theorem scaling (r : ℝ) (a : ℂ) (x : Jet) : size r (scalar a*x) = ‖a‖*size r x := by
  rw [mul_data]
  simp [size,scalar,times]
  ring

theorem square (hr : 0 ≤ r) (x : Jet) : size r (x^2) ≤ size r x ^ 2 := by
  simpa only [pow_two] using product hr x x

/-- At a perfect critical return only the slope survives squared in
the jet budget. Decreasing r permits reuse near a high-sensitivity root. -/
theorem critical (r : ℝ) (h : x.z = 0) : size r (x^2) = (r * ‖x.d‖)^2 := by
  obtain ⟨hz,hd,hq⟩ := at_return h
  simp [size,hz,hd,hq,norm_pow]
  ring

theorem square_error (hr : 0 ≤ r) (h : size r (x-y) ≤ e) :
    size r (x^2-y^2) ≤ (2*size r x + e)*e := by
  have he := (nonneg hr _).trans h
  have upper := (add_error hr y x).trans (add_le_add_right ((symm r y x).le.trans h) _)
  rw [sq_sub_sq]
  refine (product hr _ _).trans (mul_le_mul ?_ h (nonneg hr _) (by
    have := nonneg hr x
    positivity))
  exact (triangle hr _ _).trans (by linarith only [upper])

/-- A certified lower bound on multiplication by d. Keeping the
constant-term check explicit also covers the value-only case r = 0. -/
structure Separator (r : ℝ) (d : Jet) (b : ℝ) : Prop where
  positive : 0 < b
  regular : d.z ≠ 0
  gain : ∀ u, b * size r u ≤ size r (d*u)

variable {d p : Jet} {b : ℝ}

/-- A scalar diagonal bound, cheap when the slope and curvature
terms of the denominator are small. -/
theorem diagonal (hr : 0 ≤ r) (hb : 0 < b)
    (margin : b + size r (d-scalar d.z) ≤ ‖d.z‖) : Separator r d b := by
  have hn := nonneg hr (d-scalar d.z)
  refine ⟨hb,norm_pos_iff.mp (by linarith),fun u => ?_⟩
  have h := sub hr (d*u) ((d-scalar d.z)*u)
  rw [show d*u - (d-scalar d.z)*u = scalar d.z*u by ring, scaling] at h
  linarith only [h, product hr (d-scalar d.z) u,
    mul_le_mul_of_nonneg_right margin (nonneg hr u)]

/-- An approximate inverse is sufficient, even when the diagonal
test is inconclusive. Only its product residual needs checking. -/
theorem precondition (hr : 0 ≤ r) (hb : 0 < b)
    (defect : size r (1-p*d) < 1)
    (margin : b * size r p ≤ 1-size r (1-p*d)) : Separator r d b := by
  refine ⟨hb,?_,fun u => ?_⟩
  · intro bad
    have h := (value hr _).trans_lt defect
    rw [sub_value,mul_data] at h
    change ‖(1 : ℂ) - p.z*d.z‖ < 1 at h
    simp [bad] at h
  · have h := triangle hr (p*(d*u)) ((1-p*d)*u)
    rw [show p*(d*u)+(1-p*d)*u = u by ring] at h
    have hp : 0 < size r p := by
      have h₀ := add_error hr 1 (p*d)
      rw [one] at h₀
      by_contra! h'
      linarith only [h₀,defect,product hr p d,
        mul_nonpos_of_nonpos_of_nonneg h' (nonneg hr d)]
    apply le_of_mul_le_mul_left _ hp
    linarith only [mul_le_mul_of_nonneg_right margin (nonneg hr u), h,
      product hr p (d*u), product hr (1-p*d) u]

/-- A checked division is independent of the method used to obtain
the candidate quotient. -/
theorem Separator.residual (h : Separator r d b) (n u : Jet) :
    size r (u-n*reciprocal d) ≤ size r (d*u-n) / b := by
  rw [le_div_iff₀ h.positive,mul_comm]
  have j := h.gain (u-n*reciprocal d)
  rwa [mul_sub, mul_left_comm d n, reciprocal_mul h.regular,mul_one] at j

/-- The observation budget for the numerator goes through division
only after the arithmetic residual has been added. -/
theorem Separator.observed (h : Separator r d b) (hr : 0 ≤ r)
    {n m : Jet} (hm : size r (m-n) ≤ e) (u : Jet) :
    size r (u-n*reciprocal d) ≤ (size r (d*u-m)+e)/b :=
  (h.residual n u).trans (div_le_div_of_nonneg_right
    ((via hr (d*u) m n).trans (add_le_add_right hm _)) h.positive.le)

/-- Bridge to the existing CPU endpoint certificate. Each of its
three component bounds already covers the complex Euclidean norm. -/
def charge (r : ℝ) (a : Budget) : ℝ :=
  a.stateError + r*a.firstError + r^2/2*a.secondError

theorem from_components (hr : 0 ≤ r) {a : Budget} (h : a.Encloses x y) :
    size r (x-y) ≤ charge r a := by
  obtain ⟨h₀,h₁,h₂⟩ := h
  rw [sub_data]
  dsimp [size,plus,neg,charge]
  simp only [← sub_eq_add_neg]
  exact add_le_add (add_le_add ((Complex.norm_le_abs_re_add_abs_im _).trans h₀)
    (mul_le_mul_of_nonneg_left ((Complex.norm_le_abs_re_add_abs_im _).trans h₁) hr))
    (mul_le_mul_of_nonneg_left ((Complex.norm_le_abs_re_add_abs_im _).trans h₂) (by positivity))

/-- Extract component tolerances at a given scale. -/
theorem components (hr : 0 < r) (h : size r (x-y) ≤ e) :
    ‖x.z-y.z‖ ≤ e ∧ ‖x.d-y.d‖ ≤ e/r ∧ ‖x.q-y.q‖ ≤ 2*e/r^2 := by
  have all := And.intro ((value hr.le _).trans h) (And.intro (slope hr h) (curvature hr h))
  rw [sub_data] at all
  simpa only [plus,neg,sub_eq_add_neg] using all

/-- A pair admits a positive separation exactly when the constant
terms differ. The slopes and curvatures can be arbitrary. -/
theorem separation_iff (hr : 0 ≤ r) (x y : Jet) :
    (∃ b, Separator r (x-y) b) ↔ x.z ≠ y.z := by
  constructor
  · rintro ⟨b,cert⟩
    exact sub_ne_zero.mp (by rw [← sub_value]; exact cert.regular)
  · intro h
    have nz : (x-y).z ≠ 0 := by rw [sub_value]; exact sub_ne_zero.mpr h
    have inv := reciprocal_mul nz
    have hp := product hr (x-y) (reciprocal (x-y))
    rw [inv, one] at hp
    have strict : 0 < size r (reciprocal (x-y)) := by
      by_contra! bad
      linarith only [hp,mul_nonpos_of_nonneg_of_nonpos (nonneg hr (x-y)) bad]
    refine ⟨_,precondition (p := reciprocal (x-y)) hr (inv_pos.mpr strict) ?_ ?_⟩
    · rw [mul_comm,inv,sub_self,zero]
      norm_num
    · rw [mul_comm (reciprocal (x-y)),inv,sub_self,zero,sub_zero,inv_mul_cancel₀ strict.ne']

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
