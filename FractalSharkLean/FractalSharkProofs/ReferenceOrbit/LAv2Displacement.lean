module

public import FractalSharkProofs.ReferenceOrbit.ATEscape
public import FractalSharkProofs.ReferenceOrbit.CpuArithmetic
public import FractalSharkProofs.ReferenceOrbit.Viewport
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A signed displacement for the stored AT affine parameter map, with a
    separate allowance for the operations used to evaluate each map. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Displacement

structure Affine where
  intercept : ℂ
  slope : ℂ

def Affine.eval (m : Affine) (offset : ℂ) : ℂ := m.intercept + m.slope * offset

def Affine.ofAT (m : LAv2AT.Model) : Affine :=
  ⟨m.stored.zCoeff * m.endpoint, m.stored.zCoeff * m.stored.cCoeff⟩

theorem Affine.ofAT_eval (m : LAv2AT.Model) : (ofAT m).eval m.offset = m.parameter := by
  unfold ofAT eval LAv2AT.Model.parameter LAv2AT.transformedParameter
  ring

/-- Location of the source contour relative to the target contour. -/
noncomputable def displacement (source target : Affine) (offset : ℂ) : ℂ :=
  (target.intercept - source.intercept + (target.slope - source.slope) * offset) / source.slope

/-- The signed translation accounts for the View 28 AT discrepancy.
    `GPU.ViewPrecisionWitness.view28_at_shift` checks this projection and
    the native parameter agreement using dyadics captured from the GPU. -/
theorem parameter_matches (source target : Affine) (offset : ℂ) (hs : source.slope ≠ 0) :
    source.eval (offset + displacement source target offset) = target.eval offset := by
  unfold Affine.eval displacement
  field_simp
  ring

theorem run_matches (source target : Affine) (offset : ℂ) (hs : source.slope ≠ 0)
    (measure : ℂ → ℝ) (radius : ℝ) (fuel : ℕ) (start : ℂ) :
    LAv2AT.run (fun w => w ^ 2 + source.eval (offset + displacement source target offset))
      measure radius fuel start =
    LAv2AT.run (fun w => w ^ 2 + target.eval offset) measure radius fuel start := by
  rw [parameter_matches source target offset hs]

/-- Pixel coordinates increase to the right and down. Pitches are positive. -/
noncomputable def screenShift (pitchX pitchY : ℝ) (delta : ℂ) : ℝ × ℝ :=
  (delta.re / pitchX, -delta.im / pitchY)

theorem screenShift_recovers (pitchX pitchY : ℝ) (hx : 0 < pitchX) (hy : 0 < pitchY)
    (delta : ℂ) :
    let shift := screenShift pitchX pitchY delta
    (⟨shift.1 * pitchX, -shift.2 * pitchY⟩ : ℂ) = delta := by
  dsimp only [screenShift]
  apply Complex.ext
  · exact div_mul_cancel₀ _ (ne_of_gt hx)
  · change -(-delta.im / pitchY) * pitchY = delta.im
    rw [neg_div, neg_neg, div_mul_cancel₀ _ (ne_of_gt hy)]

theorem screenShift_error (pitchX pitchY : ℝ) (hx : 0 < pitchX) (hy : 0 < pitchY)
    (measured exact : ℂ) {bound : ℝ} (h : ‖measured - exact‖ ≤ bound) :
    |(screenShift pitchX pitchY measured).1 - (screenShift pitchX pitchY exact).1| ≤ bound / pitchX ∧
    |(screenShift pitchX pitchY measured).2 - (screenShift pitchX pitchY exact).2| ≤ bound / pitchY := by
  constructor
  · change |measured.re / pitchX - exact.re / pitchX| ≤ bound / pitchX
    rw [← sub_div, abs_div, abs_of_pos hx, ← Complex.sub_re]
    exact div_le_div_of_nonneg_right ((Complex.abs_re_le_norm _).trans h) hx.le
  · change |-measured.im / pitchY - -exact.im / pitchY| ≤ bound / pitchY
    rw [← sub_div, abs_div, abs_of_pos hy, neg_sub_neg, abs_sub_comm, ← Complex.sub_im]
    exact div_le_div_of_nonneg_right ((Complex.abs_im_le_norm _).trans h) hy.le

/-- Norm of the uncertainty in a signed displacement recovered by division. -/
theorem division_error (slope residual : ℂ) {lower err : ℝ}
    (hlo : 0 < lower) (hs : lower ≤ ‖slope‖) (he : ‖residual‖ ≤ err) :
    ‖residual / slope‖ ≤ err / lower := by
  rw [Complex.norm_div]
  exact (div_le_div_of_nonneg_right he (norm_nonneg _)).trans
    (div_le_div_of_nonneg_left ((norm_nonneg _).trans he) hlo hs)

theorem measured_displacement_error (source target : Affine) (offset actualSource actualTarget : ℂ)
    {lower sourceError targetError : ℝ}
    (hlo : 0 < lower) (hs : lower ≤ ‖source.slope‖)
    (heSource : ‖actualSource - source.eval offset‖ ≤ sourceError)
    (heTarget : ‖actualTarget - target.eval offset‖ ≤ targetError) :
    ‖(actualTarget - actualSource) / source.slope - displacement source target offset‖ ≤
      (sourceError + targetError) / lower := by
  unfold displacement
  rw [← sub_div]
  have h :
      actualTarget - actualSource -
        (target.intercept - source.intercept + (target.slope - source.slope) * offset) =
      (actualTarget - target.eval offset) - (actualSource - source.eval offset) := by
    unfold Affine.eval
    ring
  rw [h]
  apply division_error _ _ hlo hs
  exact (norm_sub_le _ _).trans (by simpa [add_comm] using add_le_add heTarget heSource)

theorem parameter_build_error {m : LAv2AT.Model} (build : LAv2AT.ParameterBuild m) :
    ‖build.sum.value - (Affine.ofAT m).eval m.offset‖ ≤ build.bound := by
  rw [Affine.ofAT_eval]
  exact (Complex.norm_le_abs_re_add_abs_im _).trans build.bound_le

/-- Binary64 supplies 29 additional significand bits in a shared normal binade.
    HDR scaling of both grids preserves their ratio. -/
theorem normal_unit_ratio (x : ℝ)
    (h32 : -149 ≤ SampleConversion.exponent x - 24)
    (h64 : -1074 ≤ SampleConversion.exponent x - 53) :
    CpuArithmetic.Mantissa.binary32.unit x =
      CpuArithmetic.pow2 29 * CpuArithmetic.Mantissa.binary64.unit x := by
  simp only [CpuArithmetic.Mantissa.unit, CpuArithmetic.Mantissa.bits,
    CpuArithmetic.Mantissa.subnormalShift, max_eq_left h32, max_eq_left h64,
    ← CpuArithmetic.pow2_add]
  congr 1
  omega

/-- A signed output difference may be projected through a local derivative.
    The hypothesis charges the nonlinear remainder and any arithmetic errors. -/
theorem local_displacement_error (difference derivative offset remainder : ℂ)
    {lower err : ℝ} (hlo : 0 < lower) (hs : lower ≤ ‖derivative‖)
    (h : difference = derivative * offset + remainder) (he : ‖remainder‖ ≤ err) :
    ‖difference / derivative - offset‖ ≤ err / lower := by
  have hd : derivative ≠ 0 := by
    intro hz
    simp [hz] at hs
    exact (not_le_of_gt hlo) hs
  rw [h, add_div, mul_comm derivative offset, mul_div_cancel_right₀ _ hd,
    add_sub_cancel_left]
  exact division_error _ _ hlo hs he

/-- Compare a delivered scalar step to the exact orbit without dropping the
    sign of the incoming error, parameter error, or local arithmetic residual. -/
theorem signed_step (delivered previous exact computedParameter targetParameter : ℂ) :
    delivered - (exact ^ 2 + targetParameter) =
      (2 * exact + (previous - exact)) * (previous - exact) +
      (computedParameter - targetParameter) + (delivered - (previous ^ 2 + computedParameter)) := by
  ring

end FractalSharkProofs.ReferenceOrbit.LAv2Displacement
