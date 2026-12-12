module

import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.LAv2Acceptance

open LAv2Handoff
open ScalarRebase (State)

private noncomputable def anchor : ℂ := ((-127 / 128 : ℝ) : ℂ)
private noncomputable def reference : ℕ → ℂ := orbit anchor

private noncomputable def referencePrefix : ScalarRebase.Prefix :=
  ⟨4, fun k => reference k.val, rfl⟩

private def firstCursor : Fin referencePrefix.last := ⟨0, by decide⟩
private def secondCursor : Fin referencePrefix.last := ⟨2, by decide⟩

private theorem reference_one : reference 1 = ((-127 / 128 : ℝ) : ℂ) := by
  simp [reference, orbit, anchor]

private theorem reference_two : reference 2 = ((-127 / 2 ^ 14 : ℝ) : ℂ) := by
  change reference 1 ^ 2 + anchor = _
  rw [reference_one]
  apply Complex.ext <;> norm_num [anchor, pow_two, Complex.mul_re, Complex.mul_im]

private theorem reference_three : reference 3 = ((-266322175 / 2 ^ 28 : ℝ) : ℂ) := by
  change reference 2 ^ 2 + anchor = _
  rw [reference_two]
  apply Complex.ext <;> norm_num [anchor, pow_two, Complex.mul_re, Complex.mul_im]

-- A nonzero first sample initializes the running minimum below four.
-- At index 2 the default 2^-6 test cuts the first row. The builder then
-- seeds the second row, appends index 3, and reaches the terminal at 4.
example : 0 < chebyshev (reference 1) ∧ chebyshev (reference 1) < 4 ∧
    chebyshev (reference 2) < chebyshev (reference 1) * (1 / 2 ^ 6) := by
  rw [reference_one, reference_two]
  norm_num [chebyshev, max_def]

private noncomputable def firstLimits : Thresholds :=
  stage0Thresholds (spanSample referencePrefix firstCursor) defaultScale defaultScale 1

private noncomputable def secondLimits : Thresholds :=
  stage0Thresholds (spanSample referencePrefix secondCursor) defaultScale defaultScale 1

private theorem thresholds_seed_step (z : ℂ) (h : chebyshev z * defaultScale ≤ 1) :
    Thresholds.seed.step ⟨1, 1⟩ z defaultScale defaultScale =
      ⟨chebyshev z * defaultScale, chebyshev z * defaultScale⟩ := by
  have h_one : chebyshev (1 : ℂ) = 1 := by norm_num [chebyshev]
  rw [show Thresholds.seed.step ⟨1, 1⟩ z defaultScale defaultScale =
    ⟨restrict 1 (chebyshev z) (chebyshev 1) defaultScale,
      restrict 1 (chebyshev z) (chebyshev 1) defaultScale⟩ by rfl, h_one]
  simp [restrict, min_eq_right h]

private theorem firstLimits_eq : firstLimits = ⟨127 / 2 ^ 31, 127 / 2 ^ 31⟩ := by
  change Thresholds.seed.step ⟨1, 1⟩ (reference 1) defaultScale defaultScale = _
  rw [reference_one, thresholds_seed_step] <;> norm_num [chebyshev, max_def, defaultScale]

private theorem secondLimits_eq : secondLimits = ⟨266322175 / 2 ^ 52, 266322175 / 2 ^ 52⟩ := by
  change Thresholds.seed.step ⟨1, 1⟩ (reference 3) defaultScale defaultScale = _
  rw [reference_three, thresholds_seed_step] <;> norm_num [chebyshev, max_def, defaultScale]

-- The exact midpoint of the two fine construction limits, as in the native regression.
private noncomputable def offset : ℝ := 532660479 / 2 ^ 53

private theorem offset_between :
    secondLimits.offset < chebyshev (offset : ℂ) ∧ chebyshev (offset : ℂ) < firstLimits.offset := by
  rw [firstLimits_eq, secondLimits_eq]
  norm_num [offset, chebyshev, max_def]

private noncomputable def firstRow : Row :=
  ⟨1, coefficients (spanSample referencePrefix firstCursor) 1, firstLimits.prepared, 0⟩

private noncomputable def secondRow : Row :=
  ⟨1, coefficients (spanSample referencePrefix secondCursor) 1, secondLimits.prepared, 2⟩

private noncomputable def coarseLimits : Thresholds :=
  firstLimits.composite secondLimits firstRow.stored (reference 2) defaultScale defaultScale

private noncomputable def coarseRow : Row :=
  ⟨3, firstRow.stored.composite (reference 2) secondRow.stored, coarseLimits.prepared, 0⟩

private theorem coarse_rejects : coarseLimits.offset ≤ chebyshev (offset : ℂ) := by
  have hcoeff : firstRow.stored.cCoeff = ((-63 / 64 : ℝ) : ℂ) := by
    change 2 * reference 1 * 1 + 1 = _
    rw [reference_one]
    apply Complex.ext <;> norm_num [Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im]
  unfold coarseLimits Thresholds.composite Thresholds.step
  rw [hcoeff, reference_two, firstLimits_eq, secondLimits_eq]
  norm_num [restrict, chebyshev, defaultScale, offset, Complex.mul_re, Complex.mul_im, min_def, max_def]

-- Lean level 1 is the native Stage 0. Level 2 is the one-row coarse stage.
private noncomputable def boundary : ℕ → ℕ → Option (Fin referencePrefix.last)
  | 0, slot => if h : slot < referencePrefix.last then some ⟨slot, h⟩ else none
  | 1, 0 => some firstCursor
  | 1, 1 => some secondCursor
  | 2, 0 => some firstCursor
  | _, _ => none

private noncomputable def table : Table referencePrefix where
  levels := 2
  boundary := boundary
  raw := by
    intro slot r h
    change (if h : slot < referencePrefix.last then some ⟨slot, h⟩ else none) = some r at h
    split at h
    · exact congrArg Fin.val (Option.some.inj h)
    · contradiction
  row
    | 1, 0 => some firstRow
    | 1, 1 => some secondRow
    | 2, 0 => some coarseRow
    | _, _ => none
  stageThreshold level := if level = 2 then coarseLimits.offset else firstLimits.offset
  macroCount level := if level = 1 then 2 else 1
  prepared := exactPrepared

-- Each block uses exact arithmetic over the actual row and starting state
-- used in the trace, so every local arithmetic allowance is zero.
private noncomputable def exactBlock (s : State referencePrefix) (row : Row)
    (hfit : s.cursor.val + row.length ≤ referencePrefix.last)
    (hcoeff : row.stored = coefficients (spanSample referencePrefix s.cursor) row.tail)
    (hgate : chebyshev (exactPrepared s) < row.preparedThreshold) :
    Block s row anchor (offset : ℂ) where
  fits := hfit
  prepared := exactPrepared s
  output := row.stored.evaluate (exactPrepared s) (offset : ℂ)
  reconstructed := spanSample referencePrefix s.cursor row.length +
    row.stored.evaluate (exactPrepared s) (offset : ℂ)
  preparationError := 0
  zCoeffError := 0
  cCoeffError := 0
  evaluationError := 0
  reconstructionError := 0
  preparation_le := by simp
  zCoeff_le := by simp [hcoeff]
  cCoeff_le := by simp [hcoeff]
  evaluation_le := by simp
  reconstruction_le := by simp
  prepared_lt := hgate

private noncomputable def start : Location table := ⟨1, 0, ⟨0, firstCursor, 0⟩, rfl⟩

private noncomputable def firstBlock : Block start.state firstRow anchor (offset : ℂ) := by
  refine exactBlock start.state firstRow (by decide) rfl ?_
  change chebyshev (prepare (reference 0) 0) < firstLimits.prepared
  rw [firstLimits_eq]
  norm_num [chebyshev, prepare]

private theorem firstOutput_eq : firstBlock.output = ((-33557610177 / 2 ^ 59 : ℝ) : ℂ) := by
  change (coefficients (spanSample referencePrefix firstCursor) 1).evaluate
    (prepare (reference 0) 0) (offset : ℂ) = _
  simp only [coefficients, Coefficients.evaluate, prepare, zero_mul]
  change 0 + (offset : ℂ) * (2 * reference 1 * 1 + 1) = _
  rw [reference_one]
  apply Complex.ext <;>
    norm_num [offset, Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im]

private theorem first_no_rebase :
    ¬ chebyshev firstBlock.reconstructed < chebyshev firstBlock.output := by
  change ¬ chebyshev (reference 2 + firstBlock.output) < chebyshev firstBlock.output
  rw [reference_two, firstOutput_eq]
  norm_num [chebyshev, max_def]

private noncomputable def mid : Location table :=
  ⟨1, 1, ⟨2, secondCursor, firstBlock.output⟩, rfl⟩

private noncomputable def secondBlock : Block mid.state secondRow anchor (offset : ℂ) := by
  refine exactBlock mid.state secondRow (by decide) rfl ?_
  change chebyshev (prepare (reference 2) firstBlock.output) < secondLimits.prepared
  rw [reference_two, firstOutput_eq, secondLimits_eq]
  norm_num [chebyshev, prepare, max_def, Complex.mul_re, Complex.mul_im, Complex.add_re, Complex.add_im]

private noncomputable def finish : Location table :=
  ⟨1, 0, secondBlock.commit true (fun h => by cases h), rfl⟩

private noncomputable def toFirst :
    Transition table anchor (offset : ℂ) 4 (initial table (by decide) rfl) start :=
  Transition.skipStage rfl rfl coarse_rejects rfl

private noncomputable def firstJump : Transition table anchor (offset : ℂ) 4 start mid := by
  refine Transition.accepted firstRow firstBlock (by decide) rfl rfl (by decide)
    offset_between.2 rfl false ?_ rfl (fun _ => by decide) rfl
  simp only [Bool.false_eq_true, false_iff]
  exact fun h => h.elim first_no_rebase (by decide)

private noncomputable def secondJump : Transition table anchor (offset : ℂ) 4 mid finish := by
  refine Transition.accepted secondRow secondBlock (by decide) rfl rfl (by decide)
    offset_between.2 rfl true ?_ rfl (fun h => by cases h) rfl
  exact ⟨fun _ => Or.inr (by decide), fun _ => rfl⟩

/-- The later row is reached from the fresh pixel and accepted at the same
level even though its own construction offset limit is strictly exceeded. -/
theorem later_row_accepted_above_offset_limit :
    Nonempty (Trace table anchor (offset : ℂ) 4 (initial table (by decide) rfl) finish) ∧
      Nonempty (Transition table anchor (offset : ℂ) 4 mid finish) ∧
      secondLimits.offset < chebyshev (offset : ℂ) :=
  ⟨⟨.snoc (.snoc (.snoc (.nil _) toFirst) firstJump) secondJump⟩, ⟨secondJump⟩, offset_between.1⟩

#print axioms later_row_accepted_above_offset_limit

end FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
