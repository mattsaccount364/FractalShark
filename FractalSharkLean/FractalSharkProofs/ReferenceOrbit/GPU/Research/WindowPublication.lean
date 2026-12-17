module

public import FractalSharkProofs.ReferenceOrbit.GPU.Packing

/-! Local accuracy of the binary64 samples that feed the two HDR
double-float LA builders. Work in magnitudes. Attaching the common
sign and power-of-two scale preserves the ordering of absolute errors.

Write a normalized nonzero significand as q*(2048*B)+k*B+r.
Here q is the 53-bit prefix, k the remaining eleven window bits,
and 0 ≤ r < B is the unread tail. A host truncation stores q.
A nearest-even cast of the 64-bit prefix sees k but not r. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.WindowPublication

def up (q k : ℕ) : Prop := 1024 < k ∨ (1024 = k ∧ q % 2 = 1)

instance (q k : ℕ) : Decidable (up q k) := by unfold up; infer_instance

def window (q k : ℕ) := if up q k then q+1 else q

def nearest (q k r : ℕ) :=
  if 1024 < k ∨ (1024 = k ∧ (0 < r ∨ q % 2 = 1)) then q+1 else q

theorem adjacent (q k : ℕ) : window q k = q ∨ window q k = q+1 := by
  unfold window
  split <;> simp

/-- The missing sticky bit can change only an even downward midpoint.
An exact tie has no discrepancy. -/
theorem discrepancy (q k r : ℕ) :
    window q k ≠ nearest q k r ↔ k = 1024 ∧ q % 2 = 0 ∧ 0 < r := by
  unfold window nearest up
  split <;> split <;> omega

/-- The full residual decides rounding at the native ulp scale. -/
theorem exact_decision (q k r B : ℕ) (tail : r < B) :
    nearest q k r = q+1 ↔
      1024*B < k*B+r ∨ (1024*B = k*B+r ∧ q%2 = 1) := by
  have lt : k < 1024 → k*B+r < 1024*B := by
    intro h
    have t := Nat.mul_le_mul_right B (show k+1 ≤ 1024 by omega)
    rw [Nat.add_mul, Nat.one_mul] at t
    omega
  have gt : 1024 < k → 1024*B < k*B+r := by
    intro h
    have t := Nat.mul_lt_mul_of_pos_right h (show 0 < B by omega)
    omega
  by_cases tie : k = 1024
  · subst k
    unfold nearest
    split <;> omega
  unfold nearest
  split <;> omega

def distance (x y : ℕ) := (x-y)+(y-x)

/-- The full-window export never loses local accuracy relative to
truncation. Its distance from the exact input is strictly below
(1/2 + 2^-11) ulp, including the ambiguous halfway bin. -/
theorem error (q k r B : ℕ) (bin : k < 2048) (tail : r < B) :
    let x := q*(2048*B)+k*B+r
    let e := distance (window q k * (2048*B)) x
    e ≤ distance (q*(2048*B)) x ∧ e < 1025*B := by
  have roof := Nat.mul_le_mul_right B (show k ≤ 2047 by omega)
  have low : 1024 ≤ k → 1024*B ≤ k*B := fun h => Nat.mul_le_mul_right B h
  have high : k ≤ 1024 → k*B ≤ 1024*B := fun h => Nat.mul_le_mul_right B h
  simp only [window, up, distance]
  split
  · simp only [Nat.add_mul, Nat.one_mul]
    omega
  · omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.WindowPublication
