module

import FractalSharkProofs.ReferenceOrbit.CpuPixelOffset
import FractalSharkProofs.ReferenceOrbit.LAv2Derivatives
import FractalSharkProofs.ReferenceOrbit.LAv2AT
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace FractalSharkProofs.ReferenceOrbit

private def viewport : Viewport :=
  ⟨-2, 2, -1, 3, 4, 2, 2, by norm_num, by norm_num, by decide, by decide, by decide⟩

-- The antialiased grid is 8 by 4. The anchor lies below and to the right
-- of the sample, so the two offset components have opposite signs.
example : CpuPixelOffset.screenSample viewport 3 1 - ⟨1, -1⟩ = ⟨-(3 / 2), 3⟩ := by
  apply Complex.ext <;>
    norm_num [CpuPixelOffset.screenSample, viewport, Viewport.pitchX, Viewport.pitchY,
      Viewport.spanX, Viewport.spanY, Viewport.columns, Viewport.rows]

example : CpuPixelOffset.screenSample viewport 3 0 = viewport.sample 3 4 := by
  exact CpuPixelOffset.screenSample_eq viewport 3 0 (by decide)

namespace LAv2Coefficients

private def exactProduct (a b : ℂ) : RoundedProduct a b := ⟨a * b, 0, zero_error _⟩
private def exactSum (a b : ℂ) : RoundedSum a b := ⟨a + b, 0, zero_error _⟩

private def joinAtOne (z : RoundedProduct (2 * 1) 1) : Composite ⟨1, 1⟩ 1 ⟨1, 1⟩ where
  twice := exactProduct 2 1
  midZ := z
  midC := exactProduct (2 * 1) 1
  finalZ := exactProduct z.value 1
  finalC := exactProduct ((2 * 1) * 1) 1
  cSum := exactSum (((2 * 1) * 1) * 1) 1

private def buildAtOne (z : RoundedProduct (2 * 1) 1) :
    Build (fun _ => 1) 1 (joinAtOne z).value :=
  Build.join (sample := fun _ => 1) (l := 0) (r := 0) (.seed _) (.seed _) (joinAtOne z)

private theorem norm1_one : norm1 (1 : ℂ) = 1 := by norm_num [norm1]

private def roundedZ : RoundedProduct (2 * 1) 1 where
  value := 3
  localError := 1
  error_le := by
    rw [show (3 : ℂ) - (2 * 1) * 1 = 1 by ring, norm1_one]

example : (buildAtOne (exactProduct (2 * 1) 1)).bound.zError = 0 := by
  simp [buildAtOne, Build.bound, joinAtOne, Composite.bound, RoundedProduct.bound, exactProduct]

example : (buildAtOne roundedZ).bound.zError = 1 ∧ (buildAtOne roundedZ).bound.cError = 0 := by
  simp [buildAtOne, Build.bound, joinAtOne, Composite.bound, RoundedProduct.bound, RoundedSum.bound,
    roundedZ, exactProduct, exactSum, LAv2Handoff.coefficients, norm1_one]

example : (buildAtOne roundedZ).bound.Encloses (joinAtOne roundedZ).value
    (LAv2Handoff.coefficients (fun _ => 1) 1) := (buildAtOne roundedZ).bound_le

end LAv2Coefficients

namespace FeatureEndpoint

private def periodTwoStep (_ : ℕ) (s : Jet) : Jet := s.step (-1)

example : exactJet (-1) 2 = ⟨0, -1, 2⟩ := by
  change exactJet (-1) ((0 + 1) + 1) = _
  rw [exactJet_succ, exactJet_succ]
  simp [exactJet, orbit, exactDerivative, exactSecond, Jet.step, firstUpdate, secondUpdate]
  ring

example : evaluate periodTwoStep Jet.zero (runSteps periodTwoStep 0 1 Jet.zero) 1 2 =
    exactJet (-1) 2 := by
  rw [checkpoint_resume periodTwoStep Jet.zero _ (by decide) (by decide) rfl]
  exact evaluate_exact (-1) _ 2

example : evaluate periodTwoStep Jet.zero (exactJet (-1) 2) 2 2 = exactJet (-1) 2 := by
  simp [evaluate, runSteps]

end FeatureEndpoint

namespace LAv2Derivatives

example : idealDerivative (fun _ => 2) 1 6 3 1 = 39 := by
  unfold idealDerivative derivative slope LAv2Handoff.coefficients
  ring

-- The exact pixel at c = 1 has derivative three at the second iterate.
-- The zero-reference block leaves out the tail's square, giving one.
example : idealDerivative (fun _ => 0) 0 0 1 2 = 1 ∧ exactDerivative 1 2 = 3 := by
  constructor
  · simp [idealDerivative, derivative, slope, LAv2Handoff.coefficients]
  · simp [exactDerivative, orbit]
    ring

example : idealDerivative (fun _ => 0) 0 0 1 2 -
    FeatureEndpoint.firstUpdate (LAv2Handoff.idealValue (fun _ => 0) 0 1 1)
      (idealDerivative (fun _ => 0) 0 0 1 1) 1 = -2 := by
  rw [tail_derivative_residual (fun _ => 0) 0 1 0 1 0]
  simp [idealDerivative, derivative, slope, LAv2Handoff.linearDelta, LAv2Handoff.coefficients,
    LAv2Handoff.Coefficients.evaluate, LAv2Handoff.prepare]

end LAv2Derivatives

namespace LAv2AT

private def unitStep (w : ℂ) : ℂ := w + 1

example : (initializePixel unitStep (fun _ => 0) id false 3 7 0 2 0 1).delta = 2 := by
  simp [initializePixel, eligible]

example : (initializePixel unitStep (fun _ => 0) id true 3 2 0 9 1 1).delta = 0 := by
  norm_num [initializePixel, eligible, run, LAv2Handoff.chebyshev]

example : (initializePixel unitStep (fun _ => 0) id true 3 7 0 9 1 1).iterations = 6 := by
  norm_num [initializePixel, eligible, run, LAv2Handoff.chebyshev]

example : (run unitStep (fun _ => 16) 16 1 4).1 = 1 := by norm_num [run]

example : Complex.normSq (4 : ℂ) = 16 ∧ LAv2Handoff.chebyshev (LAv2Handoff.prepare 0 1) = 1 := by
  norm_num [Complex.normSq_apply, LAv2Handoff.chebyshev, LAv2Handoff.prepare]

end LAv2AT

#print axioms CpuPixelOffset.offset_error_le
#print axioms LAv2Coefficients.block_coefficients_le
#print axioms FeatureEndpoint.exact_derivatives
#print axioms FeatureEndpoint.prefix_bound_le
#print axioms FeatureEndpoint.before_body
#print axioms FeatureEndpoint.checkpoint_resume
#print axioms LAv2Derivatives.evaluate_hasDerivAt
#print axioms LAv2Derivatives.block_endpoint_error_le
#print axioms LAv2AT.conjugacy
#print axioms LAv2AT.prepared_lt_of_margin
#print axioms LAv2AT.initialize_iterations_le
#print axioms LAv2AT.trace_after_initialize_le

end FractalSharkProofs.ReferenceOrbit
