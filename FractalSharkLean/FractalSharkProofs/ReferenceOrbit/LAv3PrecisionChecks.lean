module

import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
import FractalSharkProofs.ReferenceOrbit.LAv3ReturnMap
import FractalSharkProofs.ReferenceOrbit.GPU.ViewPrecisionWitness
import FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape
import Mathlib.Tactic.Linarith

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open GPU.ViewPrecisionWitness RenderTrace PrecisionEstimate

/-- At a common target a cap and an escape cannot both be certified.
This does not assign blame to a particular instruction or precision. -/
theorem view26_conflict (c : ℂ) :
    ¬ (outcome c view26Cap = (view26Float.completed,false) ∧
       outcome c view26Cap = (view26Double.completed,true)) := by
  rintro ⟨h,g⟩
  exact Bool.false_ne_true (congrArg Prod.snd (h.symm.trans g))

-- Independent identical-parameter experiment. The check charges the
-- residual of every rounded surrogate against the exact recurrence.
private def scalarC : Point := ⟨GPU.ScalarEscape.parameter.1,GPU.ScalarEscape.parameter.2⟩
private def replay : ℕ → Point → List Observation
  | 0, _ => []
  | fuel+1, prev =>
    let z := prev.square.add scalarC
    let t : Point := ⟨down 144 z.x,down 144 z.y⟩
    ⟨t,if fuel = 0 then some t.normSq else none,fuel == 0⟩ :: replay fuel t

private def checked : ℕ × Bool :=
  match check scalarC 50 (replay 49 Point.zero) with
  | .ok o => (o.count,o.escaped)
  | .error _ => (0,false)

set_option maxRecDepth 50000 in
set_option maxHeartbeats 0 in
theorem exact_scalar : outcome scalarC.value 50 = (48,true) := by
  have h : checked = (48,true) := by decide +kernel
  unfold checked at h
  split at h
  · rename_i o ho
    exact (check_correct _ _ _ o ho).symm.trans h
  · contradiction

theorem scalar_mismatch (r i m : GPU.ScalarEscape.Contraction) :
    GPU.ScalarEscape.Checked (GPU.ScalarEscape.run .binary32 r i m 50 (0,0))
      (fun t => (t.completed,t.escaped) ≠ outcome scalarC.value 50) := by
  have h := GPU.ScalarEscape.float_caps_without_repeat r i m
  rw [exact_scalar]
  unfold GPU.ScalarEscape.Checked at *
  split at h <;> simp_all

/-- A parameter-map error expressed in samples. Uses the smaller pitch
for a common horizontal and vertical allowance. -/
theorem spatial {slope residual : ℂ} {pitchX pitchY beta : ℝ}
    (hs : 0 < ‖slope‖) (hx : 0 < pitchX) (hy : 0 < pitchY) (hb : 0 ≤ beta)
    (h : ‖residual‖ ≤ beta * min pitchX pitchY * ‖slope‖) :
    let shift := LAv2Displacement.screenShift pitchX pitchY (residual/slope)
    |shift.1| ≤ beta ∧ |shift.2| ≤ beta := by
  have hq : ‖residual/slope‖ ≤ beta * min pitchX pitchY := by
    rw [Complex.norm_div,div_le_iff₀ hs]
    exact h
  simp only [LAv2Displacement.screenShift,abs_div,abs_neg,abs_of_pos hx,abs_of_pos hy]
  exact ⟨(div_le_iff₀ hx).mpr ((Complex.abs_re_le_norm _).trans
    (hq.trans (mul_le_mul_of_nonneg_left (min_le_left _ _) hb))),
    (div_le_iff₀ hy).mpr ((Complex.abs_im_le_norm _).trans
    (hq.trans (mul_le_mul_of_nonneg_left (min_le_right _ _) hb)))⟩

-- Change one stored coefficient at a time, evaluating the affine maps
-- exactly at the same offset. The wide map is a comparator, not truth.
def mixed (f d : AtSample) : Bool :=
  let unitSq := f.slope.normSq * (min d.pitch.x d.pitch.y)^2
  let i := interceptDifference f d
  let s := slopeContribution f d
  decide (0 < unitSq ∧ 29^2*unitSq < (i.add s).normSq ∧
    29^2*unitSq < i.normSq ∧ 64*s.normSq ≤ unitSq)

set_option maxRecDepth 30000 in
theorem view28_mixed :
    mixed (view28Float 383 160 13042229082673119232 0 13826301845863137280 4604202693433491456)
      (view28Double 383 160 13042229021955696128 0 13826301828067675235 4604202710366660688) ∧
    mixed (view28Float 384 160 0 0 13826301845326266368 4604202693970362368)
      (view28Double 384 160 3620894100405878784 0 13826301827439778300 4604202710892972706) ∧
    mixed (view28Float 385 160 3818857045818343424 0 13826301844789395456 4604202694507233280)
      (view28Double 385 160 3818856985100921344 0 13826301826811881365 4604202711419284724) := by
  decide +kernel

-- Each reset can discard at most referenceSize - 1 cursor increments.
-- This lower bound alone does not imply a single acceptable jump.
theorem view26_resets (resets start : ℕ)
    (accounted : start + (view26Float.completed - view26Float.handoff) ≤
      resets * (view26Float.referenceSize-1) + view26Float.candidateCursor) :
    109 ≤ resets := by
  change start + (500000000 - 4505476) ≤ resets * (4506952-1) + 4261114 at accounted
  omega

#print axioms period_two_fresh
#print axioms Route.count_agrees
#print axioms Covered.return_disk
#print axioms Route.sound
#print axioms audit
#print axioms short_peak
#print axioms measured_screen
#print axioms period_two
#print axioms Covered.scalar
#print axioms Covered.advance
#print axioms Covered.finish
#print axioms screen
#print axioms exact_scalar
#print axioms count_agrees
#print axioms at_count_agrees
#print axioms transformed_contract
#print axioms scalar_mismatch
#print axioms view28_mixed
#print axioms transformed_gate

end FractalSharkProofs.ReferenceOrbit.LAv3
