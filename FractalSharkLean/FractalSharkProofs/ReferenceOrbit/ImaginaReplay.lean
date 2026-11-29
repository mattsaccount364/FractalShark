module

public import FractalSharkProofs.ReferenceOrbit.ArithmeticEnclosure
public import FractalSharkProofs.ReferenceOrbit.ScalarRebase
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Absolute and self-referenced phases in Imagina maximal decompression.
    Input records contain the decoded native metadata. The residual exposed
    to rendering is measured after all backward corrections. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ImaginaReplay

inductive Phase where
  | absolute
  | perturbation
  deriving DecidableEq

structure Waypoint where
  index : ℕ
  switchOrRebase : Bool
  value : ℂ

def waypointSentinel : ℕ := 2 ^ 63 - 1
def rebaseSentinel : ℕ := 2 ^ 64 - 1

/-- `last` is the highest real sample index. Each list includes the
    sentinel which makes the immediate post-consumption read valid. -/
structure Schedule (last : ℕ) where
  waypoints : List Waypoint
  rebases : List ℕ
  waypoint_end : ∃ live, waypoints = live ++ [⟨waypointSentinel, false, 0⟩] ∧
    live.Pairwise (fun a b => a.index < b.index) ∧ ∀ w ∈ live, w.index ≤ last
  rebase_end : ∃ live, rebases = live ++ [rebaseSentinel] ∧
    live.Pairwise (· < ·) ∧ ∀ r ∈ live, 0 < r ∧ r ≤ last
  fits : last < waypointSentinel

theorem Schedule.waypoints_nonempty {last : ℕ} (s : Schedule last) : s.waypoints ≠ [] := by
  obtain ⟨live, eq, _⟩ := s.waypoint_end
  rw [eq]
  simp

theorem Schedule.rebases_nonempty {last : ℕ} (s : Schedule last) : s.rebases ≠ [] := by
  obtain ⟨live, eq, _⟩ := s.rebase_end
  rw [eq]
  simp

structure Cursor (outputIndex : ℕ) where
  reference : Fin outputIndex
  delta : ℂ

def Cursor.value {i : ℕ} (s : Cursor i) (samples : Fin i → ℂ) : ℂ :=
  samples s.reference + s.delta

def Cursor.reset {i : ℕ} (s : Cursor i) (samples : Fin i → ℂ) : Cursor i :=
  ⟨⟨0, Nat.zero_lt_of_lt s.reference.isLt⟩, s.value samples⟩

theorem Cursor.reset_preserves {i : ℕ} (s : Cursor i) (samples : Fin i → ℂ)
    (zero : ∀ h : 0 < i, samples ⟨0, h⟩ = 0) : (s.reset samples).value samples = s.value samples := by
  unfold Cursor.reset Cursor.value
  rw [zero, zero_add]

def Cursor.advance {i : ℕ} (s : Cursor i) (samples : Fin i → ℂ) : Cursor (i + 1) :=
  ⟨s.reference.succ, ScalarRebase.deltaStep (samples s.reference) s.delta 0⟩

theorem Cursor.advance_residual {i : ℕ} (s : Cursor i) (samples : Fin i → ℂ)
    (newPrefix : Fin (i + 1) → ℂ) (anchor : ℂ) :
    (s.advance samples).value newPrefix - (s.value samples ^ 2 + anchor) =
      newPrefix s.reference.succ - (samples s.reference ^ 2 + anchor) := by
  unfold Cursor.value Cursor.advance
  simpa only [add_zero] using ScalarRebase.step_residual (samples s.reference)
    (newPrefix s.reference.succ) anchor 0 s.delta

/-- The loop accumulates factors from the old segment before its values
    are changed. Keeping the old samples makes the derivative product
    independent of how the already visited suffix is stored. -/
def sensitivity (sample : ℕ → ℂ) (start : ℕ) : ℕ → ℂ
  | 0 => 1
  | n + 1 => sensitivity sample (start + 1) n * (2 * sample start)

noncomputable def correction (defect derivative : ℂ) : Option ℂ :=
  if derivative = 0 then none else some (defect / derivative)

theorem apply_correction {sample : ℕ → ℂ} {start span : ℕ} {defect amount : ℂ}
    (h : correction defect (sensitivity sample start span) = some amount) :
    sensitivity sample start span * amount = defect := by
  unfold correction at h
  split at h
  · cases h
  · rename_i hn
    injection h with he
    rw [← he]
    field_simp

/-- Once the decoder revises a segment, both endpoint corrections affect
    the residual seen by downstream perturbation. -/
theorem corrected_residual (z next correctionHere correctionNext anchor : ℂ) :
    next + correctionNext - ((z + correctionHere) ^ 2 + anchor) =
      (next - (z ^ 2 + anchor)) + (correctionNext - (2 * z * correctionHere + correctionHere ^ 2)) := by
  ring

theorem corrected_residual_le (z next correctionHere correctionNext anchor : ℂ)
    {prior e₀ e₁ : ℝ} (hprior : norm1 (next - (z ^ 2 + anchor)) ≤ prior)
    (h₀ : norm1 correctionHere ≤ e₀) (h₁ : norm1 correctionNext ≤ e₁) :
    norm1 (next + correctionNext - ((z + correctionHere) ^ 2 + anchor)) ≤
      prior + (e₁ + (2 * norm1 z + e₀) * e₀) := by
  rw [corrected_residual]
  refine (norm1_add_le _ _).trans (add_le_add hprior ?_)
  have htri := norm1_sub_triangle correctionNext 0 (2 * z * correctionHere + correctionHere ^ 2)
  rw [sub_zero, norm1_sub_reverse 0, sub_zero] at htri
  refine htri.trans (add_le_add h₁ ?_)
  rw [show 2 * z * correctionHere + correctionHere ^ 2 =
    (2 * z + correctionHere) * correctionHere by ring]
  have hz := (norm1_add_le (2 * z) correctionHere).trans (add_le_add (norm1_double_le z) h₀)
  exact (norm1_mul_le _ _).trans (mul_le_mul hz h₀ (norm1_nonneg _) ((norm1_nonneg _).trans hz))

end FractalSharkProofs.ReferenceOrbit.ImaginaReplay
