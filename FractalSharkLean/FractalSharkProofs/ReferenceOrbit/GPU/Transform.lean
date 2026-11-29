module

public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Field.Defs
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Ring

/-! Algebra of the butterfly and matrix layouts and of the fused input
scale. These identities use the same roots for every packed stream. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Transform

variable {K : Type} [Field K]

theorem radix_two (root x y : K) (start half frequency : ℕ) (h : root ^ half = -1) :
    x * root ^ (start * frequency) + y * root ^ ((start + half) * frequency) =
      (x + y * (-1) ^ frequency) * root ^ (start * frequency) := by
  rw [Nat.add_mul, pow_add, pow_mul root half, h]
  ring

/-- The exponent for the cross term in the matrix layout is a multiple
of the full transform length and contributes one. The remaining terms
are the two local transforms and the matrix diagonal. -/
theorem matrix_weight (root : K) (rows cols jRow jCol kRow kCol : ℕ)
    (hroot : root ^ (rows * cols) = 1) :
    root ^ ((jRow + rows * jCol) * (kCol + cols * kRow)) =
      root ^ (cols * jRow * kRow) * root ^ (jRow * kCol) * root ^ (rows * jCol * kCol) := by
  rw [show (jRow + rows * jCol) * (kCol + cols * kRow) =
      cols * jRow * kRow + jRow * kCol + rows * jCol * kCol + (rows * cols) * (jCol * kRow) by ring]
  rw [pow_add, pow_mul root (rows * cols), hroot, one_pow, mul_one, pow_add, pow_add]

theorem release_scale (width scale radix a b : K)
    (h : width * (scale * scale * radix) = 1) (hr : radix ≠ 0) :
    width * (((scale * radix) * a) * ((scale * radix) * b) * radix⁻¹) = a * b := by
  calc
    _ = (width * (scale * scale * radix)) * (radix * radix⁻¹) * (a * b) := by ring
    _ = _ := by rw [h, mul_inv_cancel₀ hr, one_mul, one_mul]

/-- A common spectral permutation commutes with the pointwise center.
The matching inverse permutation restores natural order without a
separate permutation of either input stream. -/
theorem common_permutation {ι : Type} (order : ι ≃ ι) (a b : ι → K) (index : ι) :
    (a ∘ order) (order.symm index) * (b ∘ order) (order.symm index) = a index * b index := by
  simp

open scoped BigOperators

def cyclicConvolution {ι : Type} [AddCommGroup ι] [Fintype ι] (a b : ι → K) (j : ι) : K :=
  ∑ i, a i * b (j - i)

/-- At each frequency the twiddle character converts cyclic convolution
to the pointwise field product. The planner supplies zero padding before
using a cyclic transform for a linear product. -/
theorem convolution_character {ι : Type} [AddCommGroup ι] [Fintype ι]
    (a b weight : ι → K) (hw : ∀ i j, weight (i + j) = weight i * weight j) :
    ∑ j, cyclicConvolution a b j * weight j =
      (∑ i, a i * weight i) * (∑ k, b k * weight k) := by
  classical
  calc
    _ = ∑ j, ∑ i, a i * b (j - i) * weight j := by simp only [cyclicConvolution, Finset.sum_mul]
    _ = ∑ i, ∑ j, a i * b (j - i) * weight j := Finset.sum_comm
    _ = ∑ i, ∑ k, (a i * weight i) * (b k * weight k) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      let translation : ι ≃ ι := ⟨(· - i), (· + i), by intro j; simp, by intro j; simp⟩
      refine Fintype.sum_equiv translation _ _ fun j => ?_
      change a i * b (j - i) * weight j = a i * weight i * (b (j - i) * weight (j - i))
      have hf := hw (j - i) i
      rw [sub_add_cancel] at hf
      rw [hf]
      ring
    _ = _ := by simp only [← Finset.mul_sum, ← Finset.sum_mul]

theorem no_wrap {n a b lastA lastB : ℕ} (ha : a ≤ lastA) (hb : b ≤ lastB)
    (hsupport : lastA + lastB < n) : (a + b) % n = a + b :=
  Nat.mod_eq_of_lt ((Nat.add_le_add ha hb).trans_lt hsupport)

theorem inverse_of_orthogonal {ι : Type} [Fintype ι] [DecidableEq ι]
    (forward inverse : ι → ι → K) (x : ι → K)
    (horthogonal : ∀ i j, ∑ k, inverse i k * forward k j = if i = j then 1 else 0)
    (i : ι) :
    ∑ k, inverse i k * (∑ j, forward k j * x j) = x i := by
  simp only [Finset.mul_sum, ← mul_assoc]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_mul, horthogonal]
  classical
  simp [ite_mul]

end FractalSharkProofs.ReferenceOrbit.GPU.Transform
