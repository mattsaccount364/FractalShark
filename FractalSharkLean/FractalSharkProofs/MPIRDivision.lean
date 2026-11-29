module

public import FractalSharkProofs.MPIR
import Mathlib.Tactic.Ring

/-! The pinned `mpf_div` prepares an integer dividend of `prec + vsize`
    limbs, divides it by the full divisor, and strips a zero high quotient
    limb by decrementing size and exponent together. -/

@[expose] public section

namespace FractalSharkProofs.MPIR

def dividendSize (p : Precision) (denominator : Limbs) : ℕ := p.limbs + denominator.used

def quotientGridExponent (p : Precision) (u v : Limbs) : ℤ :=
  u.top - v.top - p.limbs

/-- Signed truncation models the exact low-level integer division, after
    removing any low dividend limbs that do not fit the scratch length. -/
def Div (p : Precision) (u v r : Limbs) : Prop :=
  v.value ≠ 0 ∧
    r.value = if u.value = 0 then 0 else truncate (keep u (dividendSize p v) / v.value)
      (grid (quotientGridExponent p u v))

theorem quotient_grid_unchanged (top size : ℤ) : (top - 1) - (size - 1) = top - size := by ring

theorem div_zero {p : Precision} {u v r : Limbs} (h : Div p u v r) (hu : u.value = 0) :
    r.value = 0 := by rw [h.2, ite_eq_left hu]

theorem div_error {p : Precision} {u v r : Limbs} (h : Div p u v r) :
    |r.value - u.value / v.value| ≤
      grid (quotientGridExponent p u v) + p.errorUnit * |u.value| / |v.value| := by
  by_cases hu : u.value = 0
  · simpa [div_zero h hu, hu] using (grid_pos (quotientGridExponent p u v)).le
  · rw [h.2, ite_eq_right hu]
    refine (abs_sub_le _ (keep u (dividendSize p v) / v.value) _).trans
      (add_le_add (truncate_bounds _ (grid_pos _)).2 ?_)
    rw [← sub_div, abs_div]
    exact div_le_div_of_nonneg_right (keep_error p u (Nat.le_add_right _ _)) (abs_nonneg _)

end FractalSharkProofs.MPIR
