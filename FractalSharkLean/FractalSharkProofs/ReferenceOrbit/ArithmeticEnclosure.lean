module

public import FractalSharkProofs.ReferenceOrbit.Error
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Transport local absolute arithmetic allowances through complex expressions. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit

theorem norm1_sub_triangle (a b c : ℂ) : norm1 (a - c) ≤ norm1 (a - b) + norm1 (b - c) := by
  rw [show a - c = a - b + (b - c) by ring]
  exact norm1_add_le _ _

theorem norm1_sub_reverse (a b : ℂ) : norm1 (a - b) = norm1 (b - a) := by
  simp only [norm1, Complex.sub_re, Complex.sub_im, abs_sub_comm]

theorem norm1_of_error_le {a exactA : ℂ} {e : ℝ} (h : norm1 (a - exactA) ≤ e) :
    norm1 exactA ≤ norm1 a + e := by
  have htri := norm1_sub_triangle exactA a 0
  simp only [sub_zero, norm1_sub_reverse exactA a] at htri
  exact htri.trans (add_le_add h (le_refl _) |>.trans_eq (add_comm _ _))

theorem product_error {a b exactA exactB : ℂ} {ea eb : ℝ}
    (ha : norm1 (a - exactA) ≤ ea) (hb : norm1 (b - exactB) ≤ eb) :
    norm1 (a * b - exactA * exactB) ≤ norm1 a * eb + ea * norm1 exactB := by
  rw [show a * b - exactA * exactB = a * (b - exactB) + (a - exactA) * exactB by ring]
  exact (norm1_add_le _ _).trans (add_le_add
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hb (norm1_nonneg _)))
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_right ha (norm1_nonneg _))))

theorem rounded_product_error {out a b exactA exactB : ℂ} {localError ea eb : ℝ}
    (hout : norm1 (out - a * b) ≤ localError)
    (ha : norm1 (a - exactA) ≤ ea) (hb : norm1 (b - exactB) ≤ eb) :
    norm1 (out - exactA * exactB) ≤ localError + (norm1 a * eb + ea * norm1 exactB) :=
  (norm1_sub_triangle _ _ _).trans (add_le_add hout (product_error ha hb))

theorem rounded_sum_error {out a b exactA exactB : ℂ} {localError ea eb : ℝ}
    (hout : norm1 (out - (a + b)) ≤ localError)
    (ha : norm1 (a - exactA) ≤ ea) (hb : norm1 (b - exactB) ≤ eb) :
    norm1 (out - (exactA + exactB)) ≤ localError + (ea + eb) := by
  refine (norm1_sub_triangle out (a + b) _).trans (add_le_add hout ?_)
  rw [show a + b - (exactA + exactB) = (a - exactA) + (b - exactB) by ring]
  exact (norm1_add_le _ _).trans (add_le_add ha hb)

theorem doubled_error {a exactA : ℂ} {e : ℝ} (h : norm1 (a - exactA) ≤ e) :
    norm1 (2 * a - 2 * exactA) ≤ 2 * e := by
  rw [← mul_sub]
  exact (norm1_double_le _).trans (by linarith only [h])

theorem square_error_of_le {a exactA : ℂ} {e : ℝ} (h : norm1 (a - exactA) ≤ e) :
    norm1 (a ^ 2 - exactA ^ 2) ≤ (2 * norm1 a + e) * e := by
  refine (sq_error _ _).trans (mul_le_mul (add_le_add (le_refl _) h) h (norm1_nonneg _) ?_)
  linarith only [h, norm1_nonneg a, norm1_nonneg (a - exactA)]

/-- A finite operation in the source order, possibly including final reduction. -/
structure RoundedProduct (a b : ℂ) where
  value : ℂ
  localError : ℝ
  error_le : norm1 (value - a * b) ≤ localError

noncomputable def RoundedProduct.bound {a b : ℂ} (op : RoundedProduct a b)
    (exactB : ℂ) (ea eb : ℝ) : ℝ :=
  op.localError + (norm1 a * eb + ea * norm1 exactB)

theorem RoundedProduct.bound_le {a b exactA exactB : ℂ} (op : RoundedProduct a b) {ea eb : ℝ}
    (ha : norm1 (a - exactA) ≤ ea) (hb : norm1 (b - exactB) ≤ eb) :
    norm1 (op.value - exactA * exactB) ≤ op.bound exactB ea eb :=
  rounded_product_error op.error_le ha hb

structure RoundedSum (a b : ℂ) where
  value : ℂ
  localError : ℝ
  error_le : norm1 (value - (a + b)) ≤ localError

def RoundedSum.bound {a b : ℂ} (op : RoundedSum a b) (ea eb : ℝ) : ℝ :=
  op.localError + (ea + eb)

theorem RoundedSum.bound_le {a b exactA exactB : ℂ} (op : RoundedSum a b) {ea eb : ℝ}
    (ha : norm1 (a - exactA) ≤ ea) (hb : norm1 (b - exactB) ≤ eb) :
    norm1 (op.value - (exactA + exactB)) ≤ op.bound ea eb :=
  rounded_sum_error op.error_le ha hb

theorem zero_error (z : ℂ) : norm1 (z - z) ≤ 0 := by simp

end FractalSharkProofs.ReferenceOrbit
