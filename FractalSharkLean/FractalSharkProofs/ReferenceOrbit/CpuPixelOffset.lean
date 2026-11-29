module

public import FractalSharkProofs.ReferenceOrbit.Viewport
public import FractalSharkProofs.MPIR
public import FractalSharkProofs.MPIRDivision
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! CPU LA v2 forms its working offset from the upper-left corner. The
    modeled quantities are the represented inputs to the renderer. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.CpuPixelOffset

noncomputable def screenSample (v : Viewport) (x y : ℕ) : ℂ :=
  ⟨v.xMin + x * v.pitchX, v.yMax - y * v.pitchY⟩

theorem screenSample_row_zero (v : Viewport) (x : ℕ) :
    (screenSample v x 0).im = v.yMax := by simp [screenSample]

theorem screenSample_eq (v : Viewport) (x y : ℕ) (hy : y ≤ v.rows) :
    screenSample v x y = v.sample x (v.rows - y) := by
  have hrows : (v.rows : ℝ) ≠ 0 := by exact_mod_cast v.rows_pos.ne'
  have hspan : (v.rows : ℝ) * v.pitchY = v.yMax - v.yMin := by
    unfold Viewport.pitchY Viewport.spanY
    field_simp
  apply Complex.ext
  · rfl
  · change v.yMax - y * v.pitchY = v.yMin + (↑(v.rows - y) : ℝ) * v.pitchY
    rw [Nat.cast_sub hy, sub_mul]
    linarith only [hspan]

theorem screenSample_contains (v : Viewport) {x y : ℕ} (hx : x < v.columns) (hy : y < v.rows) :
    v.Contains (screenSample v x y) := by
  by_cases hzero : y = 0
  · subst y
    have h := v.sample_contains hx v.rows_pos
    exact ⟨h.1, h.2.1, by rw [screenSample_row_zero]; exact v.y_pos.le,
      by rw [screenSample_row_zero]⟩
  · rw [screenSample_eq v x y hy.le]
    exact v.sample_contains hx (by omega)

open FractalSharkProofs.MPIR

/-- Observations for one axis of `CalcCpuPerturbationFractalLAV2`. The
    divisor is the exact positive grid extent. `direction` is +1 for X
    and -1 for Y, and the stored pitch includes that sign. -/
structure AxisTrace (spanPrecision anchorPrecision : Precision)
    (hi lo anchor origin : Limbs) (divisor index : ℕ) (direction : ℝ) where
  span : Limbs
  fromOrigin : Limbs
  span_sub : Sub spanPrecision hi lo span
  anchor_sub : Sub anchorPrecision anchor origin fromOrigin
  quotient : ℝ
  pitch : ℝ
  offsetFromOrigin : ℝ
  convertedIndex : ℝ
  product : ℝ
  delta : ℝ
  divError : ℝ
  pitchConversion : ℝ
  anchorConversion : ℝ
  indexError : ℝ
  mulError : ℝ
  subError : ℝ
  div_le : |quotient - span.value / divisor| ≤ divError
  pitch_le : |pitch - direction * quotient| ≤ pitchConversion
  anchor_le : |offsetFromOrigin - fromOrigin.value| ≤ anchorConversion
  index_le : |convertedIndex - index| ≤ indexError
  mul_le : |product - convertedIndex * pitch| ≤ mulError
  sub_le : |delta - (product - offsetFromOrigin)| ≤ subError

variable {sp ap : Precision} {hi lo anchor origin : Limbs} {n i : ℕ} {direction : ℝ}

noncomputable def AxisTrace.exactPitch (_ : AxisTrace sp ap hi lo anchor origin n i direction) : ℝ :=
  direction * ((hi.value - lo.value) / n)

noncomputable def AxisTrace.pitchBound (t : AxisTrace sp ap hi lo anchor origin n i direction) : ℝ :=
  t.pitchConversion + (t.divError + 2 * sp.errorUnit * max |hi.value| |lo.value| / n)

noncomputable def AxisTrace.anchorBound (t : AxisTrace sp ap hi lo anchor origin n i direction) : ℝ :=
  t.anchorConversion + 2 * ap.errorUnit * max |anchor.value| |origin.value|

noncomputable def AxisTrace.bound (t : AxisTrace sp ap hi lo anchor origin n i direction) : ℝ :=
  t.subError + ((t.mulError + (|t.convertedIndex| * t.pitchBound +
    t.indexError * |t.exactPitch|)) + t.anchorBound)

theorem AxisTrace.pitchBound_le (t : AxisTrace sp ap hi lo anchor origin n i direction)
    (hd : |direction| = 1) : |t.pitch - t.exactPitch| ≤ t.pitchBound := by
  have hspan := sub_error t.span_sub
  have hq : |t.quotient - (hi.value - lo.value) / n| ≤
      t.divError + 2 * sp.errorUnit * max |hi.value| |lo.value| / n := by
    refine (abs_sub_le _ (t.span.value / ↑n) _).trans (add_le_add t.div_le ?_)
    rw [← sub_div, abs_div, show |(n : ℝ)| = n from abs_of_nonneg (Nat.cast_nonneg n)]
    exact div_le_div_of_nonneg_right hspan (Nat.cast_nonneg n)
  refine (abs_sub_le _ (direction * t.quotient) _).trans (add_le_add t.pitch_le ?_)
  unfold AxisTrace.exactPitch
  rw [← mul_sub, abs_mul, hd, one_mul]
  exact hq

/-- The primitive quotient bound supplies the axis trace's division term
    when the positive index extent is represented exactly in MPIR. -/
theorem AxisTrace.division_le (t : AxisTrace sp ap hi lo anchor origin n i direction)
    {divisor result : Limbs} (hd : Div sp t.span divisor result)
    (hn : divisor.value = n) (hq : t.quotient = result.value) :
    |t.quotient - t.span.value / n| ≤
      grid (quotientGridExponent sp t.span divisor) + sp.errorUnit * |t.span.value| / n := by
  rw [hq, ← hn]
  simpa [abs_of_nonneg (show 0 ≤ divisor.value by rw [hn]; positivity)] using div_error hd

theorem AxisTrace.anchorBound_le (t : AxisTrace sp ap hi lo anchor origin n i direction) :
    |t.offsetFromOrigin - (anchor.value - origin.value)| ≤ t.anchorBound :=
  (abs_sub_le _ _ _).trans (add_le_add t.anchor_le (sub_error t.anchor_sub))

theorem AxisTrace.bound_le (t : AxisTrace sp ap hi lo anchor origin n i direction)
    (hd : |direction| = 1) :
    |t.delta - (i * t.exactPitch - (anchor.value - origin.value))| ≤ t.bound := by
  have hp : |t.convertedIndex * t.pitch - i * t.exactPitch| ≤
      |t.convertedIndex| * t.pitchBound + t.indexError * |t.exactPitch| := by
    rw [show t.convertedIndex * t.pitch - i * t.exactPitch =
      t.convertedIndex * (t.pitch - t.exactPitch) + (t.convertedIndex - i) * t.exactPitch by ring]
    refine (abs_add_le _ _).trans ?_
    simp only [abs_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (t.pitchBound_le hd) (abs_nonneg _))
      (mul_le_mul_of_nonneg_right t.index_le (abs_nonneg _))
  have hm := (abs_sub_le t.product (t.convertedIndex * t.pitch) _).trans (add_le_add t.mul_le hp)
  refine (abs_sub_le _ (t.product - t.offsetFromOrigin) _).trans (add_le_add t.sub_le ?_)
  rw [show t.product - t.offsetFromOrigin - (i * t.exactPitch - (anchor.value - origin.value)) =
      (t.product - i * t.exactPitch) - (t.offsetFromOrigin - (anchor.value - origin.value)) by ring]
  exact (abs_sub _ _).trans (add_le_add hm t.anchorBound_le)

/-- The measured offset supplies the parameter discrepancy term of both
    perturbation budgets. X uses `xMin`, and Y uses `yMax` as its origin. -/
theorem offset_error_le (v : Viewport) (x y : ℕ)
    {sx ax sy ay : Precision} {xHi xLo yHi yLo aX aY : Limbs}
    (tx : AxisTrace sx ax xHi xLo aX xLo v.columns x 1)
    (ty : AxisTrace sy ay yHi yLo aY yHi v.rows y (-1))
    (hxHi : xHi.value = v.xMax) (hxLo : xLo.value = v.xMin)
    (hyHi : yHi.value = v.yMax) (hyLo : yLo.value = v.yMin) :
    norm1 ((⟨aX.value, aY.value⟩ : ℂ) + ⟨tx.delta, ty.delta⟩ - screenSample v x y) ≤
      tx.bound + ty.bound := by
  have hx := tx.bound_le (by simp)
  have hy := ty.bound_le (by norm_num)
  unfold AxisTrace.exactPitch at hx hy
  rw [hxHi, hxLo, one_mul] at hx
  rw [hyHi, hyLo, neg_one_mul] at hy
  change |aX.value + tx.delta - (v.xMin + x * v.pitchX)| +
    |aY.value + ty.delta - (v.yMax - y * v.pitchY)| ≤ _
  rw [show aX.value + tx.delta - (v.xMin + x * v.pitchX) =
    tx.delta - (x * v.pitchX - (aX.value - v.xMin)) by ring,
    show aY.value + ty.delta - (v.yMax - y * v.pitchY) =
    ty.delta - (y * (-v.pitchY) - (aY.value - v.yMax)) by ring]
  exact add_le_add hx hy

end FractalSharkProofs.ReferenceOrbit.CpuPixelOffset
