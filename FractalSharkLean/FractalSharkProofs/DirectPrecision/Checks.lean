module

import FractalSharkProofs.DirectPrecision.ReferenceCoverage
import FractalSharkProofs.DirectPrecision.Resolution
import FractalSharkProofs.DirectPrecision.OrbitAmplification
import Mathlib.Tactic.NormNum
meta import FractalSharkProofs.DirectPrecision.Certificates
meta import FractalSharkProofs.DirectPrecision.PeriodicSweep
meta import FractalSharkProofs.DirectPrecision.ReferenceCoverage
meta import FractalSharkProofs.DirectPrecision.ReturnMap
meta import FractalSharkProofs.DirectPrecision.Resolution
meta import FractalSharkProofs.DirectPrecision.OrbitAmplification

/-! Viewport, rounding, and weighted statistic boundary cases. -/

namespace FractalSharkProofs.DirectPrecision

example : (⟨⟨0, 0⟩, 8, 3, 3⟩ : Screen).spanX = 1 / 2 := by decide +kernel
example : (⟨⟨0, 0⟩, 8, 6, 3⟩ : Screen).spanX = 1 := by decide +kernel
example : (⟨⟨0, 0⟩, 8, 3, 6⟩ : Screen).spanX = 1 / 4 := by decide +kernel
example : ((⟨⟨0, 0⟩, 8, 1, 1⟩ : Screen).pixel 0 0).y = 0 := by decide +kernel

example : nearestGrid (5 / 2) 1 = 2 := by decide +kernel
example : nearestGrid (-7 / 2) 1 = -4 := by decide +kernel
example : (⟨3, 3⟩ : Format).round (1 / 32) = 0 := by decide +kernel
example : (⟨3, 3⟩ : Format).round (3 / 32) = 1 / 8 := by decide +kernel
example : (⟨3, 3⟩ : Format).checked 16 = none := by decide +kernel

example : summarize [⟨2, ⟨0, 0⟩⟩, ⟨1, ⟨0, 5⟩⟩] = ⟨3, 0, 5 / 3, 0, 0, 1⟩ := by
  norm_num [summarize, lowerValues, upperValues, mean, median, rank, selectRank, weightSum, sumValues]
example : summarize [⟨2, ⟨1, 1⟩⟩, ⟨2, ⟨2, 2⟩⟩] = ⟨4, 3 / 2, 3 / 2, 3 / 2, 3 / 2, 0⟩ := by
  norm_num [summarize, lowerValues, upperValues, mean, median, rank, selectRank, weightSum, sumValues]

#print axioms Format.round_error
#print axioms Format.step_certificate
#print axioms exactBounds_sound
#print axioms roundedBounds_sound
#print axioms partition_length_le
#print axioms screen_summary_sound

open ReturnMap

-- Candidate discovery alone cannot override a failed phase bailout check.
#guard (search ⟨32⟩ ⟨-1, 0⟩ 8 0 ⟨0, 0⟩).candidate == some (2, .nearReturn)
#guard (search ⟨32⟩ ⟨-1, 0⟩ 1 0 ⟨0, 0⟩).candidate.isNone
#guard (Trail.prepare ⟨32⟩ ⟨-1, 0⟩ 1).check 0 0 0 |>.isSome
#guard (Trail.prepare ⟨32⟩ ⟨5/4, 0⟩ 1).check 0 0 0 true |>.isSome
#guard (Trail.prepare ⟨32⟩ ⟨6, 0⟩ 2).check 0 0 0 true |>.isNone
#guard (roundedResidual ⟨3, 3⟩ ⟨⟨1, 1⟩, ⟨0, 0⟩⟩).isNone

#print axioms Phase.enclose_step
#print axioms Trail.check_sound
#print axioms Trail.traps_sound
#print axioms Trail.safeAdvances_sound
#print axioms radial_deadline
#print axioms periodic_screen_summary_sound

-- All three parameters use the same four reference phases. The left pixel
-- survives. At equality the enclosure straddles the boundary. The right pixel escapes.
private def mixedReference : Trail := Trail.reference ⟨64⟩ ⟨1, 0⟩ 15
private def checkedCount (x : ℚ) : Option ℕ :=
  (mixedReference.margins ⟨⟨x, x⟩, ⟨0, 0⟩⟩ 2 2).checked.map (·.count)

#guard mixedReference.length == 4
#guard checkedCount (4 / 5) == some 2
#guard (checkedCount 1).isNone
#guard checkedCount (6 / 5) == some 1
#guard ((Trail.reference ⟨64⟩ ⟨2, 0⟩ 0).margins ⟨⟨19/10, 21/10⟩, ⟨0, 0⟩⟩ 1 1).checked.isNone
#guard (mixedReference.margins ⟨⟨1, 1⟩, ⟨0, 0⟩⟩ 2 1).checked.isNone

#print axioms Trail.margins_sound
#print axioms Agreement.rounded_eq_exact
#print axioms roundedResidual_monotone
#print axioms requiredWidth_sound
#print axioms viewport_coverage_sound

namespace Resolution

-- An independent full-screen oracle for small fixtures, using the original
-- pixel and parameter definitions. The production analyzer visits only axes.
private def exhaustive (s : Screen) (f : Format) (t : ℚ) : Measurement :=
  let coords := ((List.range s.width) ×ˢ (List.range s.height)).map fun ij => s.pixel ij.1 ij.2
  let finite := coords.filterMap fun c => (f.parameter c).map fun q => (q.x,q.y)
  let hits := coords.countP fun c => (f.parameter c).any fun q =>
    decide (|q.x - c.x| ≤ t * s.pitch ∧ |q.y - c.y| ≤ t * s.pitch)
  ⟨finite.length, finite.toFinset.card, hits⟩

private def measured (s : Screen) (f : Format) (t : ℚ) :=
  measure (entries f (columns s)) (entries f (rows s)) (t * s.pitch)

-- Cross zero, the normal/subnormal boundary, a power of two, and both
-- finite endpoints. Include single axes and exact inclusive tolerances.
#guard ([⟨⟨0,0⟩,32,9,1⟩, ⟨⟨-1,1⟩,2,1,7⟩, ⟨⟨0,0⟩,1/4,7,3⟩,
  ⟨⟨16,0⟩,1,1,1⟩, ⟨⟨-14,0⟩,2,5,1⟩, ⟨⟨1/32,3/32⟩,64,2,2⟩] : List Screen).all
  (fun s => ([0,1/4,1/2] : List ℚ).all fun t =>
    measured s ⟨3,3⟩ t == exhaustive s ⟨3,3⟩ t)

-- At three bits the pair straddles a midpoint. Both coordinates hit the
-- same value at four bits, exposing the failure of binary search.
private theorem coarse_pair : axisResolved ⟨3,3⟩ [71/64,73/64] ∧ axisResolved ⟨3,3⟩ [0] := by
  simp [axisResolved]
  decide +kernel
example : fits ⟨3,3⟩ [71/64,73/64] [0] = true := (fits_iff ..).2 coarse_pair
example : fits ⟨3,4⟩ [71/64,73/64] [0] = false := by
  apply Bool.eq_false_iff.mpr
  intro h
  have hn := ((fits_iff ..).mp h).1.2
  have he : (⟨3,4⟩ : Format).checked (71/64) = (⟨3,4⟩ : Format).checked (73/64) := by decide +kernel
  simp [he] at hn
example : minimum 3 [71/64,73/64] [0] = some 3 :=
  (minimum_some ..).2 ⟨coarse_pair, by decide, by omega⟩

private def minibrotView : Screen :=
  ⟨⟨-5.4820574807047570845821256754673302937669927462288245382444483459499599968089529129972505947379718e-1,
     -5.7757083890360384280510898220185055867555172845825531715837895289573690983215542361901805676878083e-1⟩,
   4.98201309068883908096e44, 1920, 1200⟩

#guard minimum 16 (columns minibrotView) (rows minibrotView) == some 157
#guard ([53,156,157,158].map (fun p => measured minibrotView ⟨16,p⟩ (1/4))) ==
  [⟨2304000,1,0⟩, ⟨2304000,861716,209718⟩, ⟨2304000,2304000,841898⟩, ⟨2304000,2304000,2304000⟩]

#print axioms entries_pixel
#print axioms pixelKey_parameter
#print axioms measure_sound
#print axioms collision_outcome
#print axioms minimum_some
#print axioms axisResolved_indices
#print axioms minimum_none

end Resolution

namespace OrbitAmplification

private def testGrid : Grid := ⟨64⟩

-- A one-update cap accepts exactly the 2^(-10) state budget at growth
-- zero. A second update requires a smaller local residual.
#guard calibrate testGrid (trace testGrid ⟨0,0⟩ 1) == some 0
#guard calibrate testGrid (trace testGrid ⟨0,0⟩ 2) == some 1

-- The exact states 1, 2 hit bailout on the second attempted
-- update. A nonzero interval around 2 requires one more step for certification.
#guard (trace testGrid ⟨1,0⟩ 1).finish == .cap
#guard (trace testGrid ⟨1,0⟩ 4).finish == .escaped
#guard (trace testGrid ⟨1,0⟩ 32).profile.magnitudes.size == 3
#guard (calibrate testGrid (trace testGrid ⟨1,0⟩ 4)).isSome

-- An uncertain reference cannot supply a recommendation.
#guard (trace ⟨3⟩ ⟨1,0⟩ 4).finish == .referenceUncertain
#guard (calibrate ⟨3⟩ (trace ⟨3⟩ ⟨1,0⟩ 4)).isNone

example : ¬ Good (some (2 : ℂ)) := by norm_num [Good, radius]

#print axioms quarter_round
#print axioms format_residual
#print axioms escape_within_one
#print axioms assumed_count
#print axioms calibrate_minimum
#print axioms calibrated_count

end OrbitAmplification

end FractalSharkProofs.DirectPrecision
