module

public import FractalSharkProofs.ReferenceOrbit.SampleConversion
public import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Absolute local allowances for the CPU scalar operations, expressed in
    value units rather than mantissa units. The integer exponent calculations
    and the native mantissa rounding are explicit source contracts. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.CpuArithmetic

inductive Mantissa where
  | binary32
  | binary64
  deriving DecidableEq

def Mantissa.bits : Mantissa → ℤ
  | .binary32 => 24
  | .binary64 => 53

def Mantissa.subnormalShift : Mantissa → ℤ
  | .binary32 => -149
  | .binary64 => -1074

def Mantissa.maxExponent : Mantissa → ℤ
  | .binary32 => 128
  | .binary64 => 1024

noncomputable def pow2 (e : ℤ) : ℝ := (2 : ℝ) ^ e

theorem pow2_pos (e : ℤ) : 0 < pow2 e := zpow_pos (by norm_num) _

theorem pow2_add (e f : ℤ) : pow2 (e + f) = pow2 e * pow2 f :=
  zpow_add₀ (by norm_num) _ _

noncomputable def Mantissa.largest (format : Mantissa) : ℝ :=
  pow2 format.maxExponent - pow2 (format.maxExponent - format.bits)

noncomputable def Mantissa.unit (format : Mantissa) (x : ℝ) : ℝ :=
  pow2 (max (SampleConversion.exponent x - format.bits) format.subnormalShift)

/-- The real arithmetic supplied to native mantissa operations is either
    rounded on its normal grid or on the fixed subnormal grid. -/
noncomputable def Mantissa.round (format : Mantissa) (exact : ℝ) : Option ℝ :=
  if exact = 0 then some 0 else
    let result := SampleConversion.nearestEven exact (format.unit exact)
    if |result| ≤ format.largest then some result else none

theorem Mantissa.round_error {format : Mantissa} {exact rounded : ℝ}
    (h : format.round exact = some rounded) : |rounded - exact| ≤ format.unit exact / 2 := by
  unfold Mantissa.round at h
  split at h
  · rename_i hz
    simp only [Option.some.injEq] at h
    simp only [hz, ← h, sub_self, abs_zero]
    exact div_nonneg (pow2_pos _).le (by norm_num)
  · dsimp only at h
    split at h
    · injection h with heq
      rw [← heq]
      exact SampleConversion.nearestEven_error _ (pow2_pos _)
    · cases h

structure HDR where
  mantissa : ℝ
  exponent : ℤ

noncomputable def HDR.value (x : HDR) : ℝ := x.mantissa * pow2 x.exponent

/-- Use the signed exponent width before applying the lower range clamp.
    A finite nonzero value that would be clamped is outside this contract. -/
abbrev inRange (e : ℤ) : Prop := -268435456 ≤ e ∧ e ≤ 2147483647

noncomputable def roundedAt (format : Mantissa) (exact : ℝ) (exponent : ℤ) : Option HDR :=
  if inRange exponent then do
    let mantissa ← format.round exact
    pure ⟨mantissa, if mantissa = 0 then -268435456 else exponent⟩
  else none

theorem roundedAt_error {format : Mantissa} {exact : ℝ} {exponent : ℤ} {rounded : HDR}
    (h : roundedAt format exact exponent = some rounded) :
    |rounded.value - exact * pow2 exponent| ≤ (format.unit exact / 2) * pow2 exponent := by
  unfold roundedAt at h
  split at h
  · cases hm : format.round exact with
    | none => simp [hm] at h
    | some mantissa =>
      simp [hm] at h
      subst rounded
      have hv : (⟨mantissa, if mantissa = 0 then -268435456 else exponent⟩ : HDR).value =
          mantissa * pow2 exponent := by
        unfold HDR.value
        split
        · rename_i hz
          rw [hz, zero_mul, zero_mul]
        · rfl
      rw [hv, ← sub_mul, abs_mul, abs_of_pos (pow2_pos exponent)]
      exact mul_le_mul_of_nonneg_right (Mantissa.round_error hm) (pow2_pos _).le
  · cases h

/-- `Reduce` moves a power of two from the mantissa to the exponent. For
    zero the exponent is irrelevant to the real value. The bit-rebias path
    is used on a finite normal mantissa in this contract. -/
def Reduction (x y : HDR) : Prop :=
  (x.mantissa = 0 ∧ y.mantissa = 0) ∨
    ∃ shift : ℤ, y.exponent = x.exponent + shift ∧ y.mantissa = x.mantissa * pow2 (-shift)

theorem reduce_exact {x y : HDR} (h : Reduction x y) : x.value = y.value := by
  unfold HDR.value
  rcases h with ⟨hx, hy⟩ | ⟨shift, he, hm⟩
  · simp [hx, hy]
  · rw [hm, he, mul_assoc, ← pow2_add, show -shift + (x.exponent + shift) = x.exponent by ring]

def alignmentCutoff : ℤ := 120

inductive Alignment where
  | dropRight
  | shiftRight
  | shiftLeft
  | dropLeft
  deriving DecidableEq

/-- Native addition and subtraction make the same decision on the signed
    exponent difference. The extremes drop the smaller operand. -/
def alignment (difference : ℤ) : Alignment :=
  if alignmentCutoff ≤ difference then .dropRight
  else if 0 ≤ difference then .shiftRight
  else if -alignmentCutoff < difference then .shiftLeft
  else .dropLeft

theorem aligned_scale (x : HDR) (destination : ℤ) :
    (x.mantissa * pow2 (x.exponent - destination)) * pow2 destination = x.value := by
  rw [mul_assoc, ← pow2_add, sub_add_cancel]
  rfl

theorem drop_right_error (x y : HDR) (sign : ℝ) (hs : |sign| = 1) :
    |x.value - (x.value + sign * y.value)| = |y.value| := by
  rw [show x.value - (x.value + sign * y.value) = -(sign * y.value) by ring,
    abs_neg, abs_mul, hs, one_mul]

theorem drop_left_error (x y : HDR) (sign : ℝ) :
    |sign * y.value - (x.value + sign * y.value)| = |x.value| := by
  rw [show sign * y.value - (x.value + sign * y.value) = -x.value by ring, abs_neg]

/-- The aligned case charges the native shift of the smaller mantissa and
    the subsequent sum. An exact native power-of-two shift has zero cost. -/
theorem aligned_error {format : Mantissa} {left shifted exactShift : ℝ} {exponent : ℤ} {out : HDR}
    {shiftError : ℝ} (hshift : |shifted - exactShift| ≤ shiftError)
    (hround : roundedAt format (left + shifted) exponent = some out) :
    |out.value - (left + exactShift) * pow2 exponent| ≤
      (format.unit (left + shifted) / 2 + shiftError) * pow2 exponent := by
  rw [add_mul]
  have h := roundedAt_error hround
  refine (abs_sub_le _ ((left + shifted) * pow2 exponent) _).trans ?_
  rw [add_mul (format.unit _ / 2)]
  refine add_le_add h ?_
  rw [show (left + shifted) * pow2 exponent -
    (left * pow2 exponent + exactShift * pow2 exponent) = (shifted - exactShift) * pow2 exponent by ring,
    abs_mul, abs_of_pos (pow2_pos exponent)]
  exact mul_le_mul_of_nonneg_right hshift (pow2_pos exponent).le

theorem multiply_error {format : Mantissa} {x y out : HDR}
    (h : roundedAt format (x.mantissa * y.mantissa) (x.exponent + y.exponent) = some out) :
    |out.value - x.value * y.value| ≤
      (format.unit (x.mantissa * y.mantissa) / 2) * pow2 (x.exponent + y.exponent) := by
  have he : x.value * y.value = (x.mantissa * y.mantissa) * pow2 (x.exponent + y.exponent) := by
    unfold HDR.value
    rw [pow2_add]
    ring
  rw [he]
  exact roundedAt_error h

theorem divide_error {format : Mantissa} {x y out : HDR} (hy : y.mantissa ≠ 0)
    (h : roundedAt format (x.mantissa / y.mantissa) (x.exponent - y.exponent) = some out) :
    |out.value - x.value / y.value| ≤
      (format.unit (x.mantissa / y.mantissa) / 2) * pow2 (x.exponent - y.exponent) := by
  have he : x.value / y.value = (x.mantissa / y.mantissa) * pow2 (x.exponent - y.exponent) := by
    unfold HDR.value
    rw [show pow2 (x.exponent - y.exponent) = pow2 x.exponent / pow2 y.exponent from
      zpow_sub₀ (by norm_num) _ _]
    field_simp [(pow2_pos y.exponent).ne']
  rw [he]
  exact roundedAt_error h

theorem sqrt_error {format : Mantissa} {x out : HDR} {half parity : ℤ}
    (hm : 0 ≤ x.mantissa) (he : x.exponent = half + half + parity)
    (h : roundedAt format (Real.sqrt (x.mantissa * pow2 parity)) half = some out) :
    |out.value - Real.sqrt x.value| ≤
      (format.unit (Real.sqrt (x.mantissa * pow2 parity)) / 2) * pow2 half := by
  have hv : x.value = (x.mantissa * pow2 parity) * (pow2 half * pow2 half) := by
    unfold HDR.value
    rw [he, pow2_add, pow2_add]
    ring
  rw [hv, Real.sqrt_mul (mul_nonneg hm (pow2_pos _).le), Real.sqrt_mul_self (pow2_pos _).le]
  exact roundedAt_error h

theorem reduced_compare_lt {x y : HDR} (hy : 1 ≤ y.mantissa)
    (hxBound : x.mantissa < 2) (he : x.exponent < y.exponent) : x.value < y.value := by
  have hpow : pow2 (x.exponent + 1) ≤ pow2 y.exponent :=
    zpow_le_zpow_right₀ (by norm_num) (by omega)
  have hdouble : pow2 (x.exponent + 1) = 2 * pow2 x.exponent := by
    rw [pow2_add]
    simp [pow2, mul_comm]
  unfold HDR.value
  calc
    _ < 2 * pow2 x.exponent := mul_lt_mul_of_pos_right hxBound (pow2_pos _)
    _ ≤ pow2 y.exponent := hdouble ▸ hpow
    _ ≤ _ := by simpa only [one_mul] using mul_le_mul_of_nonneg_right hy (pow2_pos _).le

theorem reduced_compare_same_exponent {x y : HDR} (he : x.exponent = y.exponent) :
    x.value < y.value ↔ x.mantissa < y.mantissa := by
  unfold HDR.value
  rw [he, mul_lt_mul_iff_left₀ (pow2_pos _)]

theorem reciprocal_error {format : Mantissa} {x out : HDR} (hm : x.mantissa ≠ 0)
    (h : roundedAt format x.mantissa⁻¹ (-x.exponent) = some out) :
    |out.value - x.value⁻¹| ≤ (format.unit x.mantissa⁻¹ / 2) * pow2 (-x.exponent) := by
  have hd := divide_error (x := ⟨1, 0⟩) hm (by simpa using h)
  simpa [HDR.value, pow2, div_eq_mul_inv] using hd

end FractalSharkProofs.ReferenceOrbit.CpuArithmetic
