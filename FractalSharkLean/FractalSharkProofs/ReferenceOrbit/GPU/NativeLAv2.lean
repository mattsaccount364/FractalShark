module

public import FractalSharkProofs.ReferenceOrbit.LAv2DisplacementFixture
public import FractalSharkProofs.ReferenceOrbit.GPU.Raster
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Native IEEE mantissas for the plain CUDA LA v2 paths. Instruction models
    use real values, with either signed zero represented by zero. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.NativeLAv2

open CpuArithmetic (Mantissa pow2)
open PrecisionEstimate RenderTrace LAv2Displacement LAv2DisplacementFixture

/-- These are the exact decimal X bounds of the built-in view, at AA1. -/
def view26Pitch : ℚ := (50239080842163812793217182643435161721693596326026594976431916 / 10 ^ 79) / 200

theorem view26Pitch_binade : grid 66 < view26Pitch ∧ view26Pitch < grid 65 := by decide +kernel

def fixturePitch : ℚ := grid 65
def nativeScaleC : Point := ⟨2 ^ 42, -(2 ^ 42)⟩

def nativeMap (endpoint : Point) : Affine :=
  ⟨(scaleZ.mul endpoint).value, (scaleZ.mul nativeScaleC).value⟩

theorem native_slope (endpoint : Point) : (nativeMap endpoint).slope = ((2 : ℝ) ^ 43 : ℂ) := by
  apply Complex.ext <;> norm_num [nativeMap, Point.mul, scaleZ, nativeScaleC, Parameter.value]

/-- The same endpoint-rounding witness has a nonzero displacement with a
    native-range slope and a pitch within a factor of two of View 26. -/
theorem native_shift :
    screenShift fixturePitch fixturePitch
      (displacement (nativeMap endpointNarrow) (nativeMap endpointWide) 0) = (30 / 4096, 0) := by
  have hi : (nativeMap endpointWide).intercept - (nativeMap endpointNarrow).intercept =
      (epsilon : ℝ) := by
    apply Complex.ext <;>
      norm_num [nativeMap, Point.mul, scaleZ, endpointWide, endpointNarrow, Parameter.value, epsilon, grid]
  simp only [displacement, native_slope, sub_self, zero_mul, add_zero, hi]
  norm_num [screenShift, fixturePitch, epsilon, grid]

/-- The narrow orbit reaches the cap and the wide orbit escapes on its last
    attempted update when evaluating the two stored affine maps exactly. -/
theorem native_zero_offset_counts :
    ((ScalarRebase.direct (nativeMap endpointNarrow).intercept 27 0).1,
      (ScalarRebase.direct (nativeMap endpointNarrow).intercept 27 0).2.isSome) = (27, false) ∧
    ((ScalarRebase.direct (nativeMap endpointWide).intercept 25 0).1,
      (ScalarRebase.direct (nativeMap endpointWide).intercept 25 0).2.isSome) = (24, true) :=
  zero_offset_counts

noncomputable def minNormal32 : ℝ := pow2 (-126)

noncomputable def flush32 (x : ℝ) : ℝ := if |x| < minNormal32 then 0 else x

theorem flush32_error (x : ℝ) : |flush32 x - x| ≤ minNormal32 := by
  unfold flush32
  split
  · rename_i h
    simpa only [zero_sub, abs_neg] using h.le
  · rw [sub_self, abs_zero]
    exact (CpuArithmetic.pow2_pos (-126)).le

noncomputable def instructionOperand (format : Mantissa) (ftz : Bool) (x : ℝ) : ℝ :=
  match format, ftz with
  | .binary32, true => flush32 x
  | _, _ => x

/-- Once-rounded FMA. With FTZ, inputs and the rounded result are flushed. -/
noncomputable def fma (format : Mantissa) (ftz : Bool) (a b c : ℝ) : Option ℝ :=
  let operand := instructionOperand format ftz
  (format.round (operand a * operand b + operand c)).map operand

/-- An instruction allowance charges input changes, one rounding of the
    product-plus-sum, and any result flush separately. -/
theorem fused_error (a b c actualA actualB actualC rounded out : ℝ) :
    |out - (a * b + c)| ≤
      |out - rounded| + |rounded - (actualA * actualB + actualC)| +
      |actualA| * |actualB - b| + |b| * |actualA - a| + |actualC - c| := by
  have h : out - (a * b + c) =
      ((((out - rounded) + (rounded - (actualA * actualB + actualC))) +
        actualA * (actualB - b)) + b * (actualA - a)) + (actualC - c) := by ring
  rw [h]
  calc
    _ ≤ |(((out - rounded) + (rounded - (actualA * actualB + actualC))) +
            actualA * (actualB - b)) + b * (actualA - a)| + |actualC - c| := abs_add_le _ _
    _ ≤ _ := by
      have h₁ := abs_add_le (out - rounded) (rounded - (actualA * actualB + actualC))
      have h₂ := abs_add_le ((out - rounded) + (rounded - (actualA * actualB + actualC)))
        (actualA * (actualB - b))
      have h₃ := abs_add_le (((out - rounded) + (rounded - (actualA * actualB + actualC))) +
        actualA * (actualB - b)) (b * (actualA - a))
      simp only [abs_mul] at h₂ h₃
      linarith only [h₁, h₂, h₃]

theorem fma_error {format : Mantissa} {ftz : Bool} {a b c out : ℝ}
    (h : fma format ftz a b c = some out) :
    let f := instructionOperand format ftz
    let exact := f a * f b + f c
    ∃ rounded, format.round exact = some rounded ∧
      |out - (a * b + c)| ≤
        |out - rounded| + format.unit exact / 2 +
        |f a| * |f b - b| + |b| * |f a - a| + |f c - c| := by
  dsimp only
  unfold fma at h
  cases hr : format.round (instructionOperand format ftz a * instructionOperand format ftz b +
      instructionOperand format ftz c) with
  | none => simp [hr] at h
  | some rounded =>
    have hb := fused_error a b c (instructionOperand format ftz a)
      (instructionOperand format ftz b) (instructionOperand format ftz c) rounded out
    refine ⟨rounded, rfl, hb.trans ?_⟩
    have he := Mantissa.round_error hr
    linarith only [he]

/-- A scalar rebase can differ at native range even for two normal inputs.
    With a readable successor, the kernel's other rebase trigger is false. -/
theorem scalar_rebase_fixture :
    let z : ℝ := pow2 (-66)
    let delta : ℝ := pow2 (-65)
    minNormal32 ≤ z ∧ minNormal32 ≤ delta ∧
    flush32 (z ^ 2) = 0 ∧ flush32 (delta ^ 2) = 0 ∧
    ¬ flush32 (z ^ 2) < flush32 (delta ^ 2) ∧ z ^ 2 < delta ^ 2 := by
  norm_num [flush32, minNormal32, pow2, abs_of_nonneg]

/-- The two squared norms are exactly representable even on the binary32
    subnormal grid. FTZ accounts for the changed comparison in the fixture. -/
theorem scalar_rebase_squares_on_grid :
    roundGrid (grid 132) (grid 149) = grid 132 ∧
    roundGrid (grid 130) (grid 149) = grid 130 ∧
    roundGrid (grid 132) (grid 184) = grid 132 ∧
    roundGrid (grid 130) (grid 182) = grid 130 := by decide +kernel

/-- The same exact scalar fixture parameter lies on the binary64 grid.
    At one, the binary32 grid rounds its imaginary component down to one. -/
theorem scalar_parameter_rounding :
    roundGrid imaginaryParameter.y (grid 23) = narrowParameter.y ∧
    roundGrid imaginaryParameter.y (grid 52) = imaginaryParameter.y := by decide +kernel

private theorem imaginary_orbit_safe (n : ℕ) : Complex.normSq (orbit Complex.I n) < 4 := by
  have states (k : ℕ) :
      orbit Complex.I k = 0 ∨ orbit Complex.I k = Complex.I ∨
      orbit Complex.I k = -1 + Complex.I ∨ orbit Complex.I k = -Complex.I := by
    induction k with
    | zero => exact Or.inl rfl
    | succ k ih =>
      rw [orbit]
      rcases ih with h | h | h | h
      · exact Or.inr (Or.inl (by rw [h]; ring))
      · exact Or.inr (Or.inr (Or.inl (by rw [h, Complex.I_sq])))
      · refine Or.inr (Or.inr (Or.inr ?_))
        rw [h]
        apply Complex.ext <;> norm_num [pow_two, Complex.mul_re, Complex.mul_im]
      · refine Or.inr (Or.inr (Or.inl ?_))
        rw [h]
        simp [Complex.I_sq]
  rcases states n with h | h | h | h <;>
    rw [h] <;> norm_num [Complex.normSq_apply]

/-- A scalar-only mechanism with no AT and identical initial states. In
    the exact recurrence for the delivered float parameter, the cycle
    stays within the disk for every iteration budget.

    The capped View 26 samples motivate this example. Their native replay
    reached the cap with AT inactive, and the checkpoint search left
    recurrence unresolved. The cycle at $c=i$ is a separate checked example.
    `ScalarEscape.float_caps_without_repeat` gives a finite precision
    discrepancy with pairwise distinct states. -/
theorem scalar_narrow_caps (fuel start : ℕ) :
    ScalarRebase.direct narrowParameter.value fuel start = (start + fuel, none) := by
  have hi : narrowParameter.value = Complex.I := by
    apply Complex.ext <;> norm_num [narrowParameter, Parameter.value]
  rw [hi]
  induction fuel generalizing start with
  | zero => simp [ScalarRebase.direct]
  | succ fuel ih =>
    rw [ScalarRebase.direct, ite_eq_right (not_le_of_gt (imaginary_orbit_safe (start + 1))), ih]
    congr 1
    omega

theorem scalar_only_counts :
    (ScalarRebase.direct narrowParameter.value 23 0).1 = 23 ∧
    (ScalarRebase.direct imaginaryParameter.value 23 0).1 = 22 :=
  ⟨congrArg Prod.fst (scalar_narrow_caps 23 0), congrArg Prod.fst imaginary_exact_count⟩

/-- A shared strict guard is stable if both measurements have enough margin.
    Use the corresponding reversed comparison for inclusive continuation. -/
theorem strict_guard_agrees {x y x32 y32 x64 y64 xError32 yError32 xError64 yError64 : ℝ}
    (hx32 : |x32 - x| ≤ xError32) (hy32 : |y32 - y| ≤ yError32)
    (hx64 : |x64 - x| ≤ xError64) (hy64 : |y64 - y| ≤ yError64)
    (h32 : x + xError32 < y - yError32) (h64 : x + xError64 < y - yError64) :
    x32 < y32 ∧ x64 < y64 := by
  constructor <;> linarith only [h32, h64, (abs_le.mp hx32).2, (abs_le.mp hy32).1,
    (abs_le.mp hx64).2, (abs_le.mp hy64).1]

/-- An AA1 channel contribution, with palette indexing and rotation composed
    into the caller's palette function. -/
def channel (cap count : ℕ) (palette : ℕ → ℕ) : ℕ :=
  if count < cap then palette count else 0

theorem capped_channel_black (cap count : ℕ) (palette : ℕ → ℕ) (h : cap ≤ count) :
    channel cap count palette = 0 := by
  simp [channel, not_lt_of_ge h]

theorem escaped_channel_eq (cap count : ℕ) (palette : ℕ → ℕ) (h : count < cap) :
    channel cap count palette = palette count := by
  simp [channel, h]

/-- In the modeled fixture, a palette with a nonblack channel at the wide
    escape count exposes the difference from the capped narrow orbit. -/
theorem native_channel_mismatch (palette : ℕ → ℕ) (h : palette 24 ≠ 0) :
    channel 27 (ScalarRebase.direct (nativeMap endpointNarrow).intercept 27 0).1 palette = 0 ∧
    channel 27 (ScalarRebase.direct (nativeMap endpointWide).intercept 25 0).1 palette ≠ 0 := by
  rw [congrArg Prod.fst native_zero_offset_counts.1, congrArg Prod.fst native_zero_offset_counts.2]
  exact ⟨capped_channel_black _ _ _ le_rfl, by simpa [channel] using h⟩

end FractalSharkProofs.ReferenceOrbit.GPU.NativeLAv2
