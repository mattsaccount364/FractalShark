module

import FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
open LAv2Acceptance LAv2Handoff LAv2Omission

-- The real slice at -2 has a constant reference 2 following update two.
private def ref : ℕ → ℂ
  | 0 => 0
  | 1 => -2
  | _ + 2 => 2

private noncomputable def fine := stage0Thresholds ref defaultScale defaultScale 1
private noncomputable def eps : ℝ := 1 / 2 ^ 48
private noncomputable def t : ℝ := 3 / 2 ^ 28

private theorem shifted :
    dyadicShift (LAv2Omission.peak ref fine fine.offset 2) eps = 3 := by
  have h : 0 < eps := by norm_num [eps]
  have pass := dyadicShift_le_iff (bound := LAv2Omission.peak ref fine fine.offset 2) h 3
  have fail := dyadicShift_le_iff (bound := LAv2Omission.peak ref fine fine.offset 2) h 2
  norm_num [LAv2Omission.peak, fine, stage0Thresholds, Thresholds.seed, Thresholds.step,
    restrict, chebyshev, defaultScale, min_def, max_def, prefixMaximum, envelope_succ,
    envelopeStep, deltaCap, coefficients, ref, norm1, eps] at pass fail ⊢
  omega

-- The single-update rows retain their squares and can pass with zero local error.
private noncomputable def next (x : ℝ) := x * (4 + x) + t
private noncomputable def approx := -3 * t
private noncomputable def exactSecond := approx + t ^ 2

theorem local_gates :
    let limits := candidateThresholds fine fine.offset (dyadicShift (LAv2Omission.peak ref fine fine.offset 2) eps)
    Accepts limits limits.offset (prepare (ref 0) 0) (t : ℂ) ∧
    (∀ x ∈ [approx, next approx, next (next approx)],
      Accepts Thresholds.seed limits.offset (prepare 2 (x : ℂ)) (t : ℂ)) ∧
    LAv2Omission.peak ref Thresholds.seed limits.offset 1 = 0 ∧ t ^ 2 ≤ eps := by
  rw [shifted]
  norm_num [fine, stage0Thresholds, Thresholds.seed, Thresholds.step, restrict, chebyshev,
    defaultScale, min_def, max_def, coefficients, ref, candidateThresholds, Accepts, prepare,
    t, approx, next, LAv2Omission.peak, prefixMaximum, eps, Complex.mul_re, Complex.mul_im]

theorem global_excess :
    eps < next (next (next exactSecond)) - next (next (next approx)) := by
  norm_num [eps, next, exactSecond, approx, t]

-- Connect the real calculation to the exact perturbation and LA definitions.
theorem witness_states :
    exactDelta ref 0 (t : ℂ) 2 = (exactSecond : ℂ) ∧
    linearDelta ref 0 (t : ℂ) 1 = (approx : ℂ) ∧
    ∀ x : ℝ, linearDelta (fun _ => 2) (x : ℂ) (t : ℂ) 0 = (next x : ℂ) ∧
      2 * (2 : ℂ) * x + (x : ℂ) ^ 2 + t = (next x : ℂ) := by
  simp only [exactDelta, ref, linearDelta, Coefficients.evaluate, coefficients,
    prepare, next, exactSecond, approx]
  push_cast
  refine ⟨by ring, by ring, fun x => ⟨by ring, by ring⟩⟩

-- A known first error followed by three exact updates. The ideal real
-- states have magnitude below two, so four bounds each propagation factor.
private noncomputable def exampleStep : ℕ → Quad ℝ
  | 0 => ⟨t ^ 2, 0, 0⟩
  | _ + 1 => ⟨0, 4, 1⟩

theorem transfer_detects : eps < (transfer exampleStep eps 4).eval 0 := by
  rw [(transfer_tight _ _ _).1]
  norm_num [replay, exampleStep, Quad.eval, t, eps]

-- Nontrivial compression between the two interpolation points.
example :
    let f : Quad ℚ := ⟨0, 2, 1⟩
    f.eval (f.eval (1 / 2)) < (f.thenApply f 1).eval (1 / 2) := by
  norm_num [Quad.eval, Quad.thenApply]

#print axioms transfer_bound
#print axioms transfer_tight
#print axioms trace_sound
#print axioms safe
#print axioms scalar_handoff
#print axioms global_excess
#print axioms witness_states
#print axioms local_gates
#print axioms transfer_detects
end FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
