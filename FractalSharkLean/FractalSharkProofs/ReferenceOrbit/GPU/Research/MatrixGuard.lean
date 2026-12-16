module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RenderPacking
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith

/-! The two-way render matrix uses the same dimension cap at every
precision. An optional transform must expose independent tiles. The
ordinary plan still supports small inputs and may fail for resources. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.MatrixGuard
open Production

-- The canonical outer passes and center cover every factor even when
-- a two-dimensional plan reverses the split. Count *available* blocks,
-- before truncation to the resident grid, in every direction.
def factors (s : ℕ) := Schedule.passes s (Schedule.dims false true s)
def distributed (s : ℕ) :=
  (factors s).all fun f => decide (1 < Schedule.tiles false s f)

theorem cutoff (s : ℕ) (supported : s ≤ 25) :
    distributed s = true ↔ singleBlockLimit < 2^s := by
  interval_cases s <;> decide +kernel

theorem transition :
    factors 11 = [11] ∧ factors 12 = [6,6,6] ∧
    (factors 11).map (Schedule.tiles false 11) = [1] ∧
    (factors 12).map (Schedule.tiles false 12) = [32,32,32] := by decide +kernel

private theorem largeStage {p : Shape} (supported : p.stage ≤ 25)
    (large : singleBlockLimit < 2^p.stage) :
    ∀ f ∈ factors p.stage, 1 < Schedule.tiles false p.stage f := by
  have h := (cutoff p.stage supported).mpr large
  simpa only [distributed,List.all_eq_true,decide_eq_true_eq] using h

-- Signed and unsigned proposals share this guarantee. Keep the actual
-- stage in the conclusion, including the validated stage-cache bound.
theorem allWide {a : Space} {p : Shape} {j : ℕ}
    (storage : 2*a.storage = 2^j) (cap : a.maxStage ≤ 25)
    (ok : current a = some p) (wide : p.width ≠ 16) :
    ∀ f ∈ factors p.stage, 1 < Schedule.tiles false p.stage f := by
  have large := RenderPacking.wideMinimum ok wide
  by_cases band : balancedBucket a.storage = true
  · obtain ⟨_,stage,_,hi,_⟩ :=
      RenderPacking.admitted storage cap (RenderPacking.issued band ok wide)
    apply largeStage (stage.le.trans hi)
    rwa [stage,← storage]
  · rw [RenderPacking.unmodified a (Bool.eq_false_iff.mpr band)] at ok
    obtain ⟨trialOk,hi,_⟩ := Published.selected storage cap ok
    apply largeStage hi
    have stage := (Published.trialWidth trialOk).2
    rw [storage,Nat.log2_two_pow] at stage
    exact large.trans_le (storage.le.trans (Nat.pow_le_pow_right (by decide)
      (show j ≤ p.stage by rw [stage]; exact le_max_left ..)))

-- At the transition B16 needs more than the entire one-block support.
-- This is independent of input alignment. A missing cached root or
-- insufficient workspace still fails closed through the ordinary path.
theorem restored {a : Space} {p : Shape}
    (boundary : 2*a.storage = singleBlockLimit) (active : a.storage/2 < a.limbs)
    (cap : a.maxStage ≤ 25) (ok : current a = some p) :
    p.width = 16 ∧ ∀ f ∈ factors p.stage, 1 < Schedule.tiles false p.stage f := by
  rw [RenderPacking.bypass a boundary.le] at ok
  obtain ⟨support,hi,_⟩ := planned ok
  refine ⟨(Published.trialWidth ok).1,largeStage (hi.trans cap) ?_⟩
  apply lt_of_lt_of_le _ support
  unfold span rounds Protocol.ceilDiv
  omega

-- Reconstruct the exact B16 inputs from the same active magnitudes.
-- The accepted plan supplies both the support and the stage ceiling.
def ordinaryFrame {a : Space} {p : Shape} {x y gx gy : ℕ}
    (boundary : 2*a.storage = singleBlockLimit) (active : a.storage/2 < a.limbs)
    (cap : a.maxStage ≤ 25) (ok : current a = some p)
    (hx : x < 2^(32*a.limbs)) (hy : y < 2^(32*a.limbs))
    (sx : gx ≤ a.gap) (sy : gy ≤ a.gap) (negX negY : Bool) (cx cy : ℤ) :
    Published.Frame 16 p.stage (span 16 a.limbs a.gap) (2^16-1) := by
  rw [RenderPacking.bypass a boundary.le] at ok
  obtain ⟨support,st,_⟩ := planned ok
  have hi := st.trans cap
  have bound := Nat.pow_le_pow_right (by decide : 0 < 2) hi
  have shift {g : ℕ} (le : g ≤ a.gap) : span 16 a.limbs g ≤ span 16 a.limbs a.gap := by
    unfold span rounds Protocol.ceilDiv
    omega
  have pos : 1 ≤ p.stage := by
    by_contra! bad
    rw [show p.stage = 0 by omega,pow_zero] at support
    unfold span rounds Protocol.ceilDiv at support
    omega
  exact PackedState.aligned p.stage 16 (span 16 a.limbs a.gap) _ _ a.productOffset
    negX negY false cx cy (by decide) (.inl rfl)
    (PackedState.fits (by decide) hx (shift sx)) (PackedState.fits (by decide) hy (shift sy))
    pos hi (by simp only [Bool.toNat_false]; omega)
    (by simp only [Bool.toNat_false,Qualification.digitLimit,Bool.false_eq_true,ite_false,
      Montgomery.prime]; omega)

-- Compare two independently partitioned carry schedules, with no
-- equality hypothesis on intermediate digits, spectra or tile counts.
theorem rerouted {a : Space} {p b : Shape} {x y gx gy : ℕ}
    (boundary : 2*a.storage = singleBlockLimit) (active : a.storage/2 < a.limbs)
    (cap : a.maxStage ≤ 25) (previous : unguarded a = some b) (wide : b.width ≠ 16)
    (ok : current a = some p)
    (hx : x < 2^(32*a.limbs)) (hy : y < 2^(32*a.limbs))
    (sx : gx ≤ a.gap) (sy : gy ≤ a.gap) (negX negY : Bool) (cx cy : ℤ)
    (bits : ℕ) (q r : ParallelOrbit.Schedule) :
    let band : balancedBucket a.storage = true := by
      simp only [balancedBucket,boundary]; decide +kernel
    let before := RenderPacking.admittedFrame (j := 11) boundary cap
      (RenderPacking.previousIssued band previous wide) hx hy sx sy negX negY cx cy
    let after := ordinaryFrame boundary active cap ok hx hy sx sy negX negY cx cy
    PackedState.store bits (after.execute r) = PackedState.store bits (before.execute q) := by
  dsimp only
  rw [Published.step,Published.step]
  simp only [Published.Frame.ideal,ordinaryFrame,RenderPacking.admittedFrame,
    PackedState.aligned,Qualification.sourceValue]

-- Work on the critical block of one fully resident tile wave. The
-- center executes two forward and two inverse transforms. Each outer
-- pass executes two. These are butterfly counts, not clock predictions.
def wave (s f streams : ℕ) :=
  let rows := 2^s / 2^f
  let perTile := if f ≤ 10 then 2 else 1
  streams * min rows perTile * Schedule.pairs f

theorem reversal :
    Schedule.work false 11 = 45056 ∧ Schedule.work false 12 = 98304 ∧
    wave 11 11 4 = 45056 ∧
    wave 12 6 2 + wave 12 6 4 + wave 12 6 2 = 3072 ∧
    32 * (wave 12 6 2 + wave 12 6 4 + wave 12 6 2) = Schedule.work false 12 := by
  decide +kernel

-- Compare complete plans for the same number of steps. common is
-- shared setup and publication, and extra includes the additional
-- barriers, data motion and other unmodeled time of the longer plan.
-- Unit prices may differ with the tile shape. Use integral time units.
theorem budget (common steps smallPrice splitPrice extra : ℕ) :
    100 * (common + steps * (3072*splitPrice + extra)) ≤
      95 * (common + steps * (45056*smallPrice)) ↔
    5*common + steps*(307200*splitPrice + 100*extra) ≤
      steps*(4280320*smallPrice) := by
  constructor <;> intro h <;> nlinarith

end FractalSharkProofs.ReferenceOrbit.GPU.Research.MatrixGuard
