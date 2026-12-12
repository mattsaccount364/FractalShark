module

import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace FractalSharkProofs.ReferenceOrbit.LAv2Acceptance

open LAv2Handoff

-- Prepared displacement, stage offset and row offset all reject equality.
example (limits : Thresholds) (stageOffset : ℝ) (prepared offset : ℂ)
    (h : chebyshev prepared = limits.prepared) : ¬ Accepts limits stageOffset prepared offset :=
  fun accepted => (ne_of_lt accepted.1) h

example (limits : Thresholds) (stageOffset : ℝ) (prepared offset : ℂ)
    (h : chebyshev offset = stageOffset) : ¬ Accepts limits stageOffset prepared offset :=
  fun accepted => (ne_of_lt (accepted.2.trans_le (min_le_left _ _))) h

example (limits : Thresholds) (stageOffset : ℝ) (prepared offset : ℂ)
    (h : chebyshev offset = limits.offset) : ¬ Accepts limits stageOffset prepared offset :=
  fun accepted => (ne_of_lt (accepted.2.trans_le (min_le_right _ _))) h

-- A one-update row evaluates the exact perturbation, with no omitted square.
example (sample : ℕ → ℂ) (delta offset : ℂ) :
    exactDelta sample delta offset 1 = linearDelta sample delta offset 0 := by
  simp only [exactDelta, linearDelta, coefficients, Coefficients.evaluate, prepare]
  ring

private def reference : ℕ → ℂ
  | 0 => 0
  | 1 => -2
  | _ + 2 => 2

private theorem reference_step (k : ℕ) : reference (k + 1) = reference k ^ 2 + (-2) := by
  match k with
  | 0 | 1 | _ + 2 => norm_num [reference]

private theorem reference_abs_le (k : ℕ) : ‖reference k‖ ≤ 2 := by
  match k with
  | 0 | 1 | _ + 2 => norm_num [reference, Complex.norm_ofNat]

private noncomputable def fine : Thresholds := stage0Thresholds reference defaultScale defaultScale 3
private noncomputable def t : ℝ := 1 / 2 ^ 27
private noncomputable def tighterTolerance : ℝ := 1 / 2 ^ 48

private theorem fine_eq : fine = ⟨1 / 2 ^ 27, 2 * defaultScale / 11⟩ := by
  unfold fine
  norm_num [stage0Thresholds, Thresholds.seed, Thresholds.step, restrict, defaultScale,
    coefficients, reference, chebyshev, Complex.mul_re, Complex.mul_im, Complex.add_re,
    Complex.add_im, max_def, min_def]

private theorem fine_accepts : Accepts fine fine.offset (prepare (reference 0) 0) (t : ℂ) := by
  rw [fine_eq]
  norm_num [Accepts, prepare, chebyshev, max_def, reference, defaultScale, t, min_self]

-- The single-threaded uncompressed partition for a 65-update prefix has
-- sixteen four-update rows and one final one-update row. The coarse row
-- joins them left to right. Its first join already rejects this offset.
private noncomputable def joinedFourRows : ℕ → Thresholds
  | 0 => fine
  | n + 1 =>
    let boundary := 4 * (n + 1)
    let right := stage0Thresholds (fun k => reference (boundary + k)) defaultScale defaultScale 3
    (joinedFourRows n).composite right (coefficients reference (boundary - 1))
      (reference boundary) defaultScale defaultScale

private theorem first_join_rejects : (joinedFourRows 1).offset ≤ t := by
  simp only [joinedFourRows]
  rw [fine_eq]
  norm_num [Thresholds.composite, Thresholds.step, stage0Thresholds, Thresholds.seed,
    restrict, reference, defaultScale, t, coefficients, chebyshev, Complex.mul_re, Complex.mul_im,
    Complex.add_re, Complex.add_im, max_def, min_def]

private theorem joined_rejects (n : ℕ) : (joinedFourRows (n + 1)).offset ≤ t := by
  induction n with
  | zero => exact first_join_rejects
  | succ n ih => exact (Thresholds.composite_offset_le _ _ _ _ _ _).trans ih

example :
    ((joinedFourRows 15).composite Thresholds.seed (coefficients reference 63) (reference 64)
      defaultScale defaultScale).offset ≤ chebyshev (t : ℂ) := by
  have h : chebyshev (t : ℂ) = t := by norm_num [chebyshev, t, max_def]
  rw [h]
  exact (Thresholds.composite_offset_le _ _ _ _ _ _).trans (joined_rejects 14)

-- An exact-arithmetic underestimate on the accepted Stage 0 origin row.
private def perturbReal (z d offset : ℝ) : ℝ := 2 * z * d + d ^ 2 + offset

theorem default_gate_exceeds_tighter_tolerance :
    Accepts fine fine.offset (prepare (reference 0) 0) (t : ℂ) ∧
      tighterTolerance < ‖exactDelta reference 0 (t : ℂ) 4 - linearDelta reference 0 (t : ℂ) 3‖ := by
  refine ⟨fine_accepts, ?_⟩
  let d := perturbReal 2 (perturbReal 2 (perturbReal (-2) t t) t) t
  have he : exactDelta reference 0 (t : ℂ) 4 - linearDelta reference 0 (t : ℂ) 3 =
      ((d + 43 * t : ℝ) : ℂ) := by
    apply Complex.ext <;>
      norm_num [d, perturbReal, exactDelta, linearDelta, coefficients, Coefficients.evaluate, prepare,
        reference, Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im, Complex.sub_re,
        Complex.sub_im, pow_two]
    ring
  rw [he, Complex.norm_real, Real.norm_eq_abs]
  norm_num [d, perturbReal, tighterTolerance, t]

example : ‖exactDelta reference 0 (t : ℂ) 4 - linearDelta reference 0 (t : ℂ) 3‖ ≤
    shortRowTolerance :=
  stage0_delta_error_le reference (-2) 0 (t : ℂ) (tail := 3) (stageOffset := fine.offset)
    (by decide) fine_accepts (fun k _ => reference_step k) (fun k _ _ => reference_abs_le k)
    (le_refl 3)

example : Complex.normSq (exactValue reference 0 (t : ℂ) 4) ≤ 256 := by
  apply stage0_no_escape reference (-2) 0 (t : ℂ) (tail := 3) (stageOffset := fine.offset)
    (by decide) fine_accepts (fun k _ => reference_step k) (fun k _ _ => reference_abs_le k)
    (le_refl 4)
  have h : idealValue reference 0 (t : ℂ) 4 = ((2 - 43 * t : ℝ) : ℂ) := by
    apply Complex.ext <;>
      norm_num [idealValue, linearDelta, coefficients, Coefficients.evaluate, prepare, reference,
        Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im]
    ring
  rw [h, Complex.norm_real, Real.norm_eq_abs]
  norm_num [t, shortRowTolerance]

-- A coarser map drops the junction square that a separate right block retains.
example :
    linearDelta (fun k => reference (2 + k)) (linearDelta reference 0 (t : ℂ) 1) (t : ℂ) 1 -
        linearDelta reference 0 (t : ℂ) 3 = ((36 * t ^ 2 : ℝ) : ℂ) := by
  apply Complex.ext <;>
    norm_num [linearDelta, coefficients, Coefficients.evaluate, prepare, reference,
      Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im,
      pow_two]
  ring

example :
    let limits := candidateThresholds fine fine.offset 4
    Accepts limits limits.offset (prepare (reference 0) 0) (((1 : ℝ) / 2 ^ 31) : ℂ) ∧
      uniformBound reference (fun _ => 0) (2 * limits.prepared) (2 * limits.offset) 0 0 4 ≤
        tighterTolerance := by
  rw [fine_eq]
  constructor
  · norm_num [candidateThresholds, Accepts, prepare, chebyshev, max_def, defaultScale, reference,
      min_self]
  · norm_num [candidateThresholds, uniformBound, uniformMagnitude, deltaCap, coefficients,
      reference, defaultScale, tighterTolerance, norm1, Complex.mul_re, Complex.mul_im,
      Complex.add_re, Complex.add_im]

#print axioms stage0_prefix_restrictions
#print axioms stage0_delta_error_le
#print axioms stage0_no_escape
#print axioms first_certified_halvings
#print axioms certified_commit_le
#print axioms default_gate_exceeds_tighter_tolerance

end FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
