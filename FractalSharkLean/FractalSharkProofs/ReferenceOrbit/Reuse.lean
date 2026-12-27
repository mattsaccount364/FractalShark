module

public import FractalSharkProofs.ReferenceOrbit.SimpleReplay
public import FractalSharkProofs.ReferenceOrbit.ArithmeticEnclosure
public import FractalSharkProofs.MPIR
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! CPU MPIR intermediate streams and medium-reference regeneration. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.Reuse

open ScalarRebase

/-- Modes 1 and 2 read the recorded index directly. Their writer runs either
    inline or on the reuse worker. Given the published input and assignment
    contracts, both copies have the same componentwise MPIR allowance. -/
theorem copied_reuse_error_le {p : MPIR.Precision} {x y savedX savedY : MPIR.Limbs}
    (hx : MPIR.Set p x savedX) (hy : MPIR.Set p y savedY) :
    norm1 ((⟨savedX.value, savedY.value⟩ : ℂ) - ⟨x.value, y.value⟩) ≤
      p.errorUnit * (|x.value| + |y.value|) := by
  rw [mul_add]
  exact add_le_add (MPIR.set_error hx) (MPIR.set_error hy)

/-- The intermediate decoder supports a repeat, the next index, or a reset
    to zero. The ordinary waypoint reader's binary search is not used. -/
inductive Read where
  | hit
  | next
  | reset

def readIndex (action : Read) (current : ℕ) : ℕ :=
  match action with
  | .hit => current
  | .next => current + 1
  | .reset => 0

def read (table : SimpleReplay.Table ℂ 0) (step : ℂ → ℂ)
    (cache : SimpleReplay.Cache ℂ) (action : Read) : SimpleReplay.Cache ℂ :=
  match action with
  | .hit => cache
  | .next => cache.next table step
  | .reset => ⟨0, 0, 0⟩

theorem read_valid (table : SimpleReplay.Table ℂ 0) (step : ℂ → ℂ)
    (cache : SimpleReplay.Cache ℂ) (action : Read) (h : cache.Valid table step) :
    (read table step cache action).Valid table step ∧
      (read table step cache action).sample = readIndex action cache.sample := by
  cases action with
  | hit => exact ⟨h, rfl⟩
  | next =>
    refine ⟨SimpleReplay.Cache.next_valid h, ?_⟩
    change (cache.next table step).sample = cache.sample + 1
    unfold SimpleReplay.Cache.next
    split <;> rfl
  | reset =>
    refine ⟨?_, rfl⟩
    change table.Covers 0 0 ∧ (0 : ℂ) = table.replay step 0 0
    refine ⟨⟨table.positive, ?_, ?_⟩, ?_⟩
    · rw [table.first]
    · intro _
      simpa only [table.first] using table.ordered (show (0 : ℕ) < 1 by decide)
    · simp [SimpleReplay.Table.replay, SimpleReplay.advance, table.origin]

theorem read_matches (table : SimpleReplay.Table ℂ 0) (step : ℂ → ℂ)
    (cache : SimpleReplay.Cache ℂ) (action : Read) (h : cache.Valid table step) :
    (read table step cache action).value = table.read step (readIndex action cache.sample) := by
  obtain ⟨hv, hi⟩ := read_valid table step cache action h
  rw [← hi]
  exact SimpleReplay.Cache.hit hv

/-- The imaginary updates multiply by two at different points in the
    native writer and reader. Keep both local residuals in the replay bound. -/
noncomputable def segmentBound (writer : ℕ → ℂ) (writerError readerError : ℕ → ℝ) :
    ℕ → ℝ → ℝ
  | 0, incoming => incoming
  | k + 1, incoming =>
      let previous := segmentBound writer writerError readerError k incoming
      (2 * norm1 (writer k) + previous) * previous + (writerError k + readerError k)

theorem segment_error_le (anchor : ℂ) (writer reader : ℕ → ℂ)
    (writerError readerError : ℕ → ℝ) (length : ℕ) {incoming : ℝ}
    (hstart : norm1 (writer 0 - reader 0) ≤ incoming)
    (hw : ∀ k, k < length → norm1 (writer (k + 1) - (writer k ^ 2 + anchor)) ≤ writerError k)
    (hr : ∀ k, k < length → norm1 (reader (k + 1) - (reader k ^ 2 + anchor)) ≤ readerError k) :
    norm1 (writer length - reader length) ≤ segmentBound writer writerError readerError length incoming := by
  induction length with
  | zero => exact hstart
  | succ k ih =>
    have hprev := ih (fun j hj => hw j (by omega)) (fun j hj => hr j (by omega))
    have hs := propagate_error anchor anchor (writer (k + 1)) (writer k) (reader k) _ _
      hprev (hw k (by omega))
    rw [sub_self, norm1_zero, add_zero] at hs
    have ht := norm1_sub_triangle (writer (k + 1)) (reader k ^ 2 + anchor) (reader (k + 1))
    rw [norm1_sub_reverse (reader k ^ 2 + anchor) (reader (k + 1))] at ht
    unfold segmentBound
    linarith only [ht, hs, hr k (by omega)]

/-- At a skipped waypoint, the two arithmetic traces and the input copy
    contribute independent errors. The scale is the represented MPIR power
    used in the comparison, including its own finite rounding. -/
theorem skipped_reuse_error_le (reader writer payload authoritative : ℂ)
    {scale lhs rhs leftError rightError drift copyError : ℝ} (hscale : 0 < scale)
    (hleft : |lhs - scale * ‖writer - payload‖ ^ 2| ≤ leftError)
    (hright : |rhs - ‖payload‖ ^ 2| ≤ rightError) (hskip : lhs < rhs)
    (hdrift : norm1 (reader - writer) ≤ drift)
    (hcopy : norm1 (payload - authoritative) ≤ copyError) :
    norm1 (reader - authoritative) ≤
      drift + (2 * Real.sqrt ((‖payload‖ ^ 2 + leftError + rightError) / scale) + copyError) := by
  have h := SimpleReplay.skipped_error_le payload writer hscale hleft hright hskip
  have hnorm : norm1 (writer - payload) ≤ 2 * Real.sqrt
      ((‖payload‖ ^ 2 + leftError + rightError) / scale) := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm (writer - payload)).trans h,
      (Complex.abs_im_le_norm (writer - payload)).trans h]
  exact (norm1_sub_triangle reader writer authoritative).trans
    (add_le_add hdrift ((norm1_sub_triangle writer payload authoritative).trans (add_le_add hnorm hcopy)))

/-- A native regenerated step updates the complex displacement, reconstructs
    from the next authoritative sample, then optionally resets to the origin. -/
structure Step (reference next anchor offset : ℂ) where
  delta : ℂ
  updated : ℂ
  reconstructed : ℂ
  updateError : ℝ
  addError : ℝ
  update_le : norm1 (updated - deltaStep reference delta offset) ≤ updateError
  reconstruct_le : norm1 (reconstructed - (next + updated)) ≤ addError

theorem Step.local_residual_le {reference next anchor offset : ℂ}
    (s : Step reference next anchor offset) {referenceError : ℝ}
    (href : norm1 (next - (reference ^ 2 + anchor)) ≤ referenceError) :
    norm1 (s.reconstructed - ((reference + s.delta) ^ 2 + (anchor + offset))) ≤
      s.addError + (s.updateError + referenceError) := by
  refine (norm1_sub_triangle _ (next + s.updated) _).trans (add_le_add s.reconstruct_le ?_)
  refine (norm1_sub_triangle _ (next + deltaStep reference s.delta offset) _).trans ?_
  rw [add_sub_add_left_eq_sub, step_residual]
  exact add_le_add s.update_le href

theorem step_to_exact_le {reference next anchor offset target : ℂ}
    (s : Step reference next anchor offset) (n : ℕ) {incoming referenceError : ℝ}
    (hin : norm1 (reference + s.delta - orbit target n) ≤ incoming)
    (href : norm1 (next - (reference ^ 2 + anchor)) ≤ referenceError) :
    norm1 (s.reconstructed - orbit target (n + 1)) ≤
      (2 * norm1 (reference + s.delta) + incoming) * incoming + norm1 (anchor + offset - target) +
        (s.addError + (s.updateError + referenceError)) := by
  rw [orbit]
  exact propagate_error target (anchor + offset) _ _ _ _ _ hin (s.local_residual_le href)

/-- A cutoff needs no exact period. Reassigning the reconstructed value to
    the displacement at index zero preserves the value of the carried state. -/
theorem reset_value {origin reconstructed : ℂ} (h : origin = 0) :
    origin + reconstructed = reconstructed := by simp [h]

/-- Recorded regeneration has a separate pixel iteration and reusable
    reference cursor. The carried displacement is reconstructed at index zero
    after a reset. A continuing cursor always has a readable successor. -/
structure Transition {p : Prefix} (anchor offset : ℂ) (source dest : ScalarRebase.State p) where
  step : Step (p.sample source.cursor.castSucc) (p.sample source.cursor.succ) anchor offset
  input : step.delta = source.delta
  iteration : dest.iteration = source.iteration + 1
  cursor : dest.cursor.val = 0 ∨ dest.cursor.val = source.cursor.val + 1
  carryError : ℝ
  carry_le : norm1 (dest.value - step.reconstructed) ≤ carryError

noncomputable def Transition.bound {p : Prefix} {anchor offset : ℂ}
    {source dest : ScalarRebase.State p} (record : Transition anchor offset source dest)
    (target : ℂ) (referenceError incoming : ℝ) : ℝ :=
  record.carryError + ((2 * norm1 source.value + incoming) * incoming + norm1 (anchor + offset - target) +
    (record.step.addError + (record.step.updateError + referenceError)))

theorem Transition.bound_le {p : Prefix} {anchor offset target : ℂ} {source dest : ScalarRebase.State p}
    (record : Transition anchor offset source dest) {referenceError incoming : ℝ}
    (href : norm1 (p.residual anchor source.cursor) ≤ referenceError)
    (hin : norm1 (source.value - orbit target source.iteration) ≤ incoming) :
    norm1 (dest.value - orbit target dest.iteration) ≤ record.bound target referenceError incoming := by
  have h := step_to_exact_le record.step source.iteration
    (by simpa only [record.input, ScalarRebase.State.value] using hin) href
  rw [record.iteration]
  exact (norm1_sub_triangle _ record.step.reconstructed _).trans (add_le_add record.carry_le
    (by simpa only [record.input, ScalarRebase.State.value] using h))

inductive Regeneration {p : Prefix} (anchor offset : ℂ) :
    ScalarRebase.State p → ScalarRebase.State p → Type
  | nil (s : ScalarRebase.State p) : Regeneration anchor offset s s
  | snoc {s m t : ScalarRebase.State p} (previous : Regeneration anchor offset s m)
      (record : Transition anchor offset m t) : Regeneration anchor offset s t

noncomputable def Regeneration.bound {p : Prefix} {anchor offset : ℂ} {s t : ScalarRebase.State p}
    (trace : Regeneration anchor offset s t) (target : ℂ) (referenceBudget : Fin p.last → ℝ)
    (incoming : ℝ) : ℝ :=
  match trace with
  | .nil _ => incoming
  | .snoc (m := middle) prev record =>
    record.bound target (referenceBudget middle.cursor) (prev.bound target referenceBudget incoming)

theorem Regeneration.bound_le {p : Prefix} {anchor offset target : ℂ} {s t : ScalarRebase.State p}
    (trace : Regeneration anchor offset s t) (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r) {incoming : ℝ}
    (hin : norm1 (s.value - orbit target s.iteration) ≤ incoming) :
    norm1 (t.value - orbit target t.iteration) ≤ trace.bound target referenceBudget incoming := by
  induction trace with
  | nil => simpa only [Regeneration.bound] using hin
  | snoc _ record ih => simpa only [Regeneration.bound] using record.bound_le (href _) ih

/-- A regenerated reference may be delivered through a conversion or replay
    layer. The upstream orbit and delivery allowances enter independently. -/
theorem stored_residual_le (p : Prefix) (anchor medium mediumNext : ℂ) (r : Fin p.last)
    {before after e₀ e₁ : ℝ}
    (hbefore : norm1 (p.sample r.castSucc - medium) ≤ before)
    (hafter : norm1 (p.sample r.succ - mediumNext) ≤ after)
    (h₀ : norm1 (medium - orbit anchor r.val) ≤ e₀)
    (h₁ : norm1 (mediumNext - orbit anchor (r.val + 1)) ≤ e₁) :
    norm1 (p.residual anchor r) ≤
      (2 * norm1 (orbit anchor r.val) + (before + e₀)) * (before + e₀) + (after + e₁) := by
  have hnow := (norm1_sub_triangle _ medium _).trans (add_le_add hbefore h₀)
  have hnext := (norm1_sub_triangle _ mediumNext _).trans (add_le_add hafter h₁)
  rw [norm1_sub_reverse] at hnow
  have h := p.residual_le_of_conversion anchor (orbit anchor r.val) (orbit anchor (r.val + 1))
    r (before + e₀) (after + e₁) 0 hnow hnext (by rw [orbit]; exact zero_error _)
  simpa only [add_zero] using h

/-- The native radius and period metadata govern eligibility independently
    of the residual of the reference that is ultimately delivered. -/
def eligible (period requested recordedLimit entries : ℕ)
    (precisionDelta headroom : ℤ) (radius dx dy : ℝ) : Prop :=
  5 ≤ period ∧ ¬(recordedLimit ≤ entries ∧ recordedLimit < requested) ∧
    precisionDelta < headroom ∧ dx ≤ radius ∧ dy ≤ radius

theorem eligible_limit {period requested recordedLimit entries : ℕ}
    {precisionDelta headroom : ℤ} {radius dx dy : ℝ}
    (h : eligible period requested recordedLimit entries precisionDelta headroom radius dx dy) :
    entries < recordedLimit ∨ requested ≤ recordedLimit := by
  have hlimit := h.2.1
  omega

end FractalSharkProofs.ReferenceOrbit.Reuse
