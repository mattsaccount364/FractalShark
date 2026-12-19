module

import FractalSharkProofs.ReferenceOrbit.SimpleReplay
import FractalSharkProofs.ReferenceOrbit.Escape
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit

open SampleConversion

example : Format.float64.extractionShift (-1074) = -1074 := by decide
example : Format.float32.narrowingShift (-149) = -149 := by decide
example : Format.hdr32.narrowingShift (-149) = -173 := by decide
example : finish .hdr64 2147483647 1 = none := by norm_num [finish]
example : finish .float64 1025 1 = none := by norm_num [finish]
example : finish .float64 1024 ((2:ℝ)^(1024:ℕ)) = none := by
  simp [finish,abs_of_pos (by positivity : (0:ℝ) < 2^(1024:ℕ))]
example : rounded (-5 / 2) 1 = -2 := by norm_num [rounded,nearestEven]
example : rounded (-7 / 2) 1 = -4 := by norm_num [rounded,nearestEven]

private def maxFloat32 : ℝ := 2 ^ (128 : ℕ) - 2 ^ (104 : ℕ)

-- A value just beyond the largest finite float can still round back to it.
example : finish .float32 128 (maxFloat32 + 2 ^ (102 : ℕ)) = some maxFloat32 := by
  norm_num [finish, maxFloat32, nearestEven, Format.narrowingUnit, Format.narrowingShift,
    Format.isHdr]

example : finish .float32 128 (maxFloat32 + 2 ^ (103 : ℕ)) = none := by
  norm_num [finish, maxFloat32, nearestEven, Format.narrowingUnit, Format.narrowingShift,
    Format.isHdr]

-- The sign and the parity of the retained bit matter at a midpoint.
example : nearestEven (5 / 2) 1 = 2 := by norm_num [nearestEven]
example : nearestEven (7 / 2) 1 = 4 := by norm_num [nearestEven]
example : nearestEven (-5 / 2) 1 = -2 := by norm_num [nearestEven]

-- A search must return the index after an exact waypoint hit.
example : SimpleReplay.upperBound (fun j => 2 * j) 6 0 6 = 4 := by
  have hmono : StrictMono (fun j : ℕ => 2 * j) := by
    intro i j hij
    change 2 * i < 2 * j
    omega
  have hr := SimpleReplay.upperBound_spec _ 6 6 0 6 hmono (by decide) le_rfl
    (fun _ h => by omega) (fun _ hlo hhi => by omega)
  dsimp only at hr
  apply le_antisymm
  · by_contra! tooHigh
    have h := hr.2.2.1 4 tooHigh
    omega
  · by_contra! tooLow
    have h := hr.2.2.2 3 (by omega) (by decide)
    omega

example : (256 : ℝ) ≤ 256 ∧ (256 : ℝ) ≤ 256 :=
  Escape.continue_of_upper (by norm_num : |(256 : ℝ) - 256| ≤ 0) (by norm_num)

example : LAv2Table.entryCursor 0 5 = none := by simp
example : LAv2Table.entryCursor 3 0 = none := by simp

/-- A two-update LA model can predict a small endpoint despite crossing
the bailout threshold at its first exact iterate. -/
theorem endpoint_alone_misses_escape :
    Complex.normSq (LAv2Handoff.idealValue (orbit (-1 / 2)) 0 (35 / 2) 2) ≤ 256 ∧
    256 < Complex.normSq (orbit (17 : ℂ) 1) := by
  have hend : LAv2Handoff.idealValue (orbit (-1 / 2)) 0 (35 / 2) 2 = (-1 / 4 : ℂ) := by
    simp only [LAv2Handoff.idealValue, LAv2Handoff.linearDelta, LAv2Handoff.coefficients,
      LAv2Handoff.Coefficients.evaluate, LAv2Handoff.prepare, orbit]
    ring
  rw [hend]
  norm_num [orbit, Complex.normSq_apply, Complex.div_re, Complex.div_im]

#print axioms SampleConversion.convert_error
#print axioms SampleConversion.rounded_error
#print axioms SampleConversion.narrow_unchanged
#print axioms SampleConversion.bin_constant
#print axioms SampleConversion.accepted_component_eq
#print axioms SampleConversion.stored_residual_le
#print axioms SampleConversion.accepted_sample_eq
#print axioms SampleConversion.accepted_prefix_eq
#print axioms SimpleReplay.encoder_segment_matches
#print axioms SimpleReplay.Cache.sequential_read
#print axioms SimpleReplay.skipped_decoded_error_le
#print axioms LAv2Table.Partition.compose
#print axioms LAv2Table.Partition.append
#print axioms LAv2Table.Generated.fallback_step
#print axioms LAv2Table.Generated.skip_origin
#print axioms Escape.TraceMargins.safe
#print axioms Escape.render_count_agrees
#print axioms endpoint_alone_misses_escape

end FractalSharkProofs.ReferenceOrbit
