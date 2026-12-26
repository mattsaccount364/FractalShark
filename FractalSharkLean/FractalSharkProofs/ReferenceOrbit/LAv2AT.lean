module

public import FractalSharkProofs.ReferenceOrbit.LAv2Coefficients
public import Mathlib.Analysis.Complex.Norm
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Approximation Transform initialization for a supplied first CPU LA row. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2AT

open LAv2Handoff

def returnMap (coeff : Coefficients) (endpoint offset z : ℂ) : ℂ :=
  z ^ 2 * coeff.zCoeff + offset * coeff.cCoeff + endpoint

def transformedParameter (coeff : Coefficients) (endpoint offset : ℂ) : ℂ :=
  coeff.zCoeff * (offset * coeff.cCoeff + endpoint)

theorem conjugacy (coeff : Coefficients) (endpoint offset z : ℂ) :
    coeff.zCoeff * returnMap coeff endpoint offset z =
      (coeff.zCoeff * z) ^ 2 + transformedParameter coeff endpoint offset := by
  unfold returnMap transformedParameter
  ring

theorem unscale_step (coeff : Coefficients) (endpoint offset w : ℂ) (hn : coeff.zCoeff ≠ 0) :
    (w ^ 2 + transformedParameter coeff endpoint offset) / coeff.zCoeff =
      returnMap coeff endpoint offset (w / coeff.zCoeff) := by
  unfold returnMap transformedParameter
  field_simp [hn]
  ring

/-- The exact AT squared-radius cap implies a weak Prepare bound. AT can
    continue at equality, while the ordinary Prepare test requires `<`. -/
theorem prepared_le_at_radius {a w : ℂ} {radius threshold : ℝ} (ha : a ≠ 0)
    (hm : Complex.normSq w ≤ radius) (hcap : radius ≤ Complex.normSq a * threshold) :
    chebyshev (prepare 0 (w / a)) ≤ threshold := by
  have hnorm : ∀ z : ℂ, chebyshev z ≤ ‖z‖ :=
    fun z => max_le (Complex.abs_re_le_norm z) (Complex.abs_im_le_norm z)
  calc
    chebyshev (prepare 0 (w / a)) = chebyshev ((w / a) ^ 2) := by simp [prepare, pow_two]
    _ ≤ Complex.normSq (w / a) := by
      rw [pow_two]
      have h := hnorm (w / a * (w / a))
      rwa [Complex.norm_mul, Complex.norm_mul_self_eq_normSq] at h
    _ ≤ threshold := by
      rw [Complex.normSq_div, div_le_iff₀ (Complex.normSq_pos.mpr ha)]
      simpa only [mul_comm] using hm.trans hcap

theorem prepared_lt_of_margin {a w : ℂ} {measured error radius threshold : ℝ}
    (ha : a ≠ 0) (hmeasure : |measured - Complex.normSq w| ≤ error)
    (hm : measured ≤ radius) (hcap : radius + error < Complex.normSq a * threshold) :
    chebyshev (prepare 0 (w / a)) < threshold := by
  have hnorm : Complex.normSq w ≤ radius + error := by
    linarith only [(abs_le.mp hmeasure).1, hm]
  have hstrict : (radius + error) / Complex.normSq a < threshold := by
    rw [div_lt_iff₀ (Complex.normSq_pos.mpr ha), mul_comm threshold]
    exact hcap
  apply lt_of_le_of_lt ?_ hstrict
  refine prepared_le_at_radius ha hnorm ?_
  rw [mul_comm, div_mul_cancel₀ _ (Complex.normSq_pos.mpr ha).ne']

/-- Model the two native guards with a single stop test. The sentinel is
only a logical rejection, never a computed floating-point magnitude. The
second measurement is on getDZ(candidate), in physical pixel coordinates. -/
noncomputable def trialMeasure (step decode : ℂ → ℂ) (domain squared : ℂ → ℝ)
    (radius : ℝ) (w : ℂ) : ℝ :=
  if squared (decode (step w)) < 4 then domain w else radius + 1

/-- The generic loop tests admission and returns the last retained state.
    The count is the number of completed transformed updates. -/
noncomputable def run (step : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ) : ℕ → ℂ → ℕ × ℂ
  | 0, w => (0, w)
  | fuel + 1, w =>
    if radius < measure w then (0, w) else
      let rest := run step measure radius fuel (step w)
      (rest.1 + 1, rest.2)

/-- A rejected candidate consumes no return and leaves the previous state
available to LA. The transformed input may equal its validity limit. -/
theorem trial_step (step decode : ℂ → ℂ) (domain squared : ℂ → ℝ) (radius : ℝ)
    (fuel : ℕ) (w : ℂ) :
    run step (trialMeasure step decode domain squared radius) radius (fuel + 1) w =
      if radius < domain w then (0, w) else
      if 4 ≤ squared (decode (step w)) then (0, w) else
        let rest := run step (trialMeasure step decode domain squared radius) radius fuel (step w)
        (rest.1 + 1, rest.2) := by
  rw [run]
  by_cases h : squared (decode (step w)) < 4
  · simp only [trialMeasure, h, not_le.mpr h, ite_true, ite_false]
  · simp [trialMeasure, h, le_of_not_gt h]

theorem run_count_le (step : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ) (fuel : ℕ) (w : ℂ) :
    (run step measure radius fuel w).1 ≤ fuel := by
  induction fuel generalizing w with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [run]
    split
    · exact Nat.zero_le _
    · exact Nat.succ_le_succ (ih (step w))

/-- Iterate the supplied row at the reference origin. The coefficient trace
    and residuals refer to the same stored samples used by the repeated map. -/
structure Model where
  sample : ℕ → ℂ
  anchor : ℂ
  offset : ℂ
  target : ℂ
  tail : ℕ
  stored : Coefficients
  origin : sample 0 = 0
  nonzero : stored.zCoeff ≠ 0
  build : LAv2Coefficients.Build sample tail stored
  referenceBudget : ℕ → ℝ
  reference_le : ∀ k, k < tail + 1 → norm1 (referenceResidual sample anchor k) ≤ referenceBudget k

def Model.length (m : Model) : ℕ := m.tail + 1
def Model.endpoint (m : Model) : ℂ := m.sample m.length
def Model.parameter (m : Model) : ℂ := transformedParameter m.stored m.endpoint m.offset
noncomputable def Model.unscale (m : Model) (w : ℂ) : ℂ := w / m.stored.zCoeff

/-- `CreateAT` builds `A*B` and `q*A` separately; `getC` multiplies the
    first by the pixel offset, adds the second, and reduces the result. -/
structure ParameterBuild (m : Model) where
  coeff : RoundedProduct m.stored.zCoeff m.stored.cCoeff
  ref : RoundedProduct m.endpoint m.stored.zCoeff
  scaled : RoundedProduct m.offset coeff.value
  sum : RoundedSum scaled.value ref.value

noncomputable def ParameterBuild.bound {m : Model} (b : ParameterBuild m) : ℝ :=
  b.sum.bound (b.scaled.bound (m.stored.zCoeff * m.stored.cCoeff) 0 b.coeff.localError)
    b.ref.localError

theorem ParameterBuild.bound_le {m : Model} (b : ParameterBuild m) :
    norm1 (b.sum.value - m.parameter) ≤ b.bound := by
  have h := b.sum.bound_le (b.scaled.bound_le (zero_error _) b.coeff.error_le) b.ref.error_le
  have heq : m.parameter = m.offset * (m.stored.zCoeff * m.stored.cCoeff) +
      m.endpoint * m.stored.zCoeff := by
    unfold Model.parameter transformedParameter
    ring
  rw [heq]
  exact h

/-- Finite represented arithmetic used by `PerformAT`. Residuals cover the
    complex square and sum, and the multiply and reduction in `getDZ`. -/
structure Arithmetic (m : Model) where
  parameter : ParameterBuild m
  inverse : ℂ
  inverseError : ℝ
  inverse_le : norm1 (inverse - m.stored.zCoeff⁻¹) ≤ inverseError
  step : ℂ → ℂ
  stepError : ℂ → ℝ
  step_le : ∀ w, norm1 (step w - (w ^ 2 + parameter.sum.value)) ≤ stepError w
  measure : ℂ → ℝ
  decode : ℂ → ℂ
  decodeError : ℂ → ℝ
  decode_le : ∀ w, norm1 (decode w - w * inverse) ≤ decodeError w

/-- Supply this arithmetic to initializePixel, RunMargins and the buffer
theorems. The same gate also drives online cycle detection in LA v3. -/
noncomputable def Arithmetic.guarded {m : Model} (a : Arithmetic m)
    (squared : ℂ → ℝ) (radius : ℝ) : Arithmetic m :=
  {a with measure := trialMeasure a.step a.decode a.measure squared radius}

noncomputable def Arithmetic.decodeBound {m : Model} (a : Arithmetic m) (w : ℂ) : ℝ :=
  a.decodeError w + norm1 w * a.inverseError

theorem Arithmetic.decodeBound_le {m : Model} (a : Arithmetic m) (w : ℂ) :
    norm1 (a.decode w - m.unscale w) ≤ a.decodeBound w := by
  unfold Model.unscale
  rw [div_eq_mul_inv]
  have h := rounded_product_error (a.decode_le w) (zero_error w) a.inverse_le
  simpa only [Arithmetic.decodeBound, zero_mul, add_zero] using h

private theorem Arithmetic.step_unscale_le {m : Model} (a : Arithmetic m) (w : ℂ) :
    norm1 (m.unscale (a.step w) - returnMap m.stored m.endpoint m.offset (m.unscale w)) ≤
      (a.stepError w + a.parameter.bound) * norm1 m.stored.zCoeff⁻¹ := by
  unfold Model.unscale
  rw [← unscale_step m.stored m.endpoint m.offset w m.nonzero, ← sub_div, div_eq_mul_inv]
  apply (norm1_mul_le _ _).trans
  refine mul_le_mul_of_nonneg_right ((norm1_sub_triangle _ (w ^ 2 + a.parameter.sum.value) _).trans
    (add_le_add (a.step_le w) ?_)) (norm1_nonneg _)
  rw [← Model.parameter, add_sub_add_left_eq_sub]
  exact a.parameter.bound_le

private theorem Model.return_error (m : Model) (z : ℂ) :
    norm1 (returnMap m.stored m.endpoint m.offset z - idealValue m.sample z m.offset m.length) ≤
      norm1 (z ^ 2) * m.build.bound.zError + norm1 m.offset * m.build.bound.cError := by
  have heq : returnMap m.stored m.endpoint m.offset z - idealValue m.sample z m.offset m.length =
      z ^ 2 * (m.stored.zCoeff - (coefficients m.sample m.tail).zCoeff) +
        m.offset * (m.stored.cCoeff - (coefficients m.sample m.tail).cCoeff) := by
    simp only [returnMap, Model.endpoint, Model.length, idealValue, linearDelta,
      Coefficients.evaluate, prepare, m.origin]
    ring
  rw [heq]
  exact (norm1_add_le _ _).trans (add_le_add
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left m.build.bound_le.1 (norm1_nonneg _)))
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left m.build.bound_le.2 (norm1_nonneg _))))

noncomputable def Arithmetic.returnBound {m : Model} (a : Arithmetic m) (w : ℂ)
    (incoming : ℝ) : ℝ :=
  let z := m.unscale w
  ((a.stepError w + a.parameter.bound) * norm1 m.stored.zCoeff⁻¹ +
    (norm1 (z ^ 2) * m.build.bound.zError + norm1 m.offset * m.build.bound.cError)) +
    blockBound m.sample m.anchor z m.offset m.target m.referenceBudget
      (norm1 (prepare (m.sample 0) z)) (norm1 m.offset) incoming m.length

theorem Arithmetic.returnBound_le {m : Model} (a : Arithmetic m) (w : ℂ) (start : ℕ)
    {incoming : ℝ} (hin : norm1 (m.unscale w - orbit m.target start) ≤ incoming) :
    norm1 (m.unscale (a.step w) - orbit m.target (start + m.length)) ≤
      a.returnBound w incoming := by
  refine (norm1_sub_triangle _ (idealValue m.sample (m.unscale w) m.offset m.length) _).trans
    (add_le_add ?_ ?_)
  · exact (norm1_sub_triangle _ (returnMap m.stored m.endpoint m.offset (m.unscale w)) _).trans
      (add_le_add (a.step_unscale_le w) (m.return_error _))
  · apply blockBound_le m.sample m.anchor (m.unscale w) m.offset m.target m.referenceBudget
      start m.length m.reference_le (le_refl _) (le_refl _)
    simpa only [idealValue, m.origin, zero_add] using hin

noncomputable def Arithmetic.runBound {m : Model} (a : Arithmetic m) (radius : ℝ) :
    ℕ → ℂ → ℝ → ℝ
  | 0, _, incoming => incoming
  | fuel + 1, w, incoming =>
    if radius < a.measure w then incoming else
      a.runBound radius fuel (a.step w) (a.returnBound w incoming)

theorem Arithmetic.runBound_le {m : Model} (a : Arithmetic m) (radius : ℝ)
    (fuel done : ℕ) (w : ℂ) (incoming : ℝ)
    (hin : norm1 (m.unscale w - orbit m.target (done * m.length)) ≤ incoming) :
    let result := run a.step a.measure radius fuel w
    norm1 (m.unscale result.2 - orbit m.target ((done + result.1) * m.length)) ≤
      a.runBound radius fuel w incoming := by
  induction fuel generalizing done w incoming with
  | zero => simpa only [run, Arithmetic.runBound, Nat.add_zero] using hin
  | succ fuel ih =>
    dsimp only
    rw [run, Arithmetic.runBound]
    split
    · simpa only [Nat.add_zero] using hin
    · have hs := a.returnBound_le w (done * m.length) hin
      rw [← Nat.succ_mul] at hs
      have hr := ih (done + 1) (a.step w) _ hs
      dsimp only at hr
      rw [show done + ((run a.step a.measure radius fuel (a.step w)).1 + 1) =
        done + 1 + (run a.step a.measure radius fuel (a.step w)).1 by omega]
      exact hr

structure Result where
  iterations : ℕ
  delta : ℂ

abbrev eligible (enabled : Bool) (length : ℕ) (offset : ℂ) (threshold : ℝ) : Prop :=
  enabled = true ∧ 0 < length ∧ chebyshev offset ≤ threshold

noncomputable def initializePixel (step : ℂ → ℂ) (measure : ℂ → ℝ) (decode : ℂ → ℂ)
    (enabled : Bool) (length limit : ℕ) (offset fallback : ℂ) (threshold radius : ℝ) : Result :=
  if eligible enabled length offset threshold then
    let result := run step measure radius (limit / length) 0
    ⟨result.1 * length, decode result.2⟩
  else ⟨0, fallback⟩

theorem initialize_iterations_le (step : ℂ → ℂ) (measure : ℂ → ℝ) (decode : ℂ → ℂ)
    (enabled : Bool) (length limit : ℕ) (offset fallback : ℂ) (threshold radius : ℝ) :
    (initializePixel step measure decode enabled length limit offset fallback threshold radius).iterations ≤
      limit := by
  unfold initializePixel
  split
  · exact (Nat.mul_le_mul_right _ (run_count_le step measure radius _ 0)).trans (Nat.div_mul_le_self _ _)
  · exact Nat.zero_le _

noncomputable def Arithmetic.initialBound {m : Model} (a : Arithmetic m)
    (enabled : Bool) (limit : ℕ) (fallback : ℂ) (threshold radius : ℝ) : ℝ :=
  if eligible enabled m.length m.offset threshold then
    let result := run a.step a.measure radius (limit / m.length) 0
    a.decodeBound result.2 + a.runBound radius (limit / m.length) 0 0
  else norm1 fallback

theorem Arithmetic.initialBound_le {m : Model} (a : Arithmetic m)
    (enabled : Bool) (limit : ℕ) (fallback : ℂ) (threshold radius : ℝ) :
    let result := initializePixel a.step a.measure a.decode enabled m.length limit m.offset fallback threshold radius
    norm1 (result.delta - orbit m.target result.iterations) ≤
      a.initialBound enabled limit fallback threshold radius := by
  dsimp only
  rw [initializePixel, Arithmetic.initialBound]
  split
  · refine (norm1_sub_triangle _ _ _).trans (add_le_add (a.decodeBound_le _) ?_)
    simpa only [Nat.zero_add] using a.runBound_le radius (limit / m.length) 0 0 0
      (by simp [Model.unscale, orbit])
  · simp [orbit]

/-- The shared traversal starts with reference index zero after AT; the
    completed iteration count and decoded delta come from initialization. -/
def seed {p : ScalarRebase.Prefix} (table : Table p) (h : 0 < p.last)
    (halign : table.boundary table.levels 0 = some ⟨0, h⟩) (result : Result) : Location table :=
  ⟨table.levels, 0, ⟨result.iterations, ⟨0, h⟩, result.delta⟩, halign⟩

theorem trace_after_initialize_le {m : Model} (a : Arithmetic m) {p : ScalarRebase.Prefix}
    (table : Table p) (h : 0 < p.last) (halign : table.boundary table.levels 0 = some ⟨0, h⟩)
    (enabled : Bool) (limit : ℕ) (fallback : ℂ) (threshold radius : ℝ)
    {result : Result} (hresult : result =
      initializePixel a.step a.measure a.decode enabled m.length limit m.offset fallback threshold radius)
    {t : Location table} (trace : Trace table m.anchor m.offset limit (seed table h halign result) t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual m.anchor r) ≤ referenceBudget r) :
    norm1 (t.state.value - orbit m.target t.state.iteration) ≤
      trace.bound m.target referenceBudget (a.initialBound enabled limit fallback threshold radius) := by
  apply trace.bound_le referenceBudget href
  change norm1 (p.sample 0 + result.delta - orbit m.target result.iterations) ≤ _
  rw [p.origin, zero_add, hresult]
  exact a.initialBound_le enabled limit fallback threshold radius

end FractalSharkProofs.ReferenceOrbit.LAv2AT
