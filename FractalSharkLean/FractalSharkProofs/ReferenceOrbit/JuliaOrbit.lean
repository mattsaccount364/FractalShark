module
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

/-! The Julia orbit display operates on stored samples. A missing sample
or a rejected projection contributes nothing to any cell. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.JuliaOrbit

theorem address {x y : ℝ} {w h : ℕ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (right : x < w) (bottom : y < h) :
    ⌊y⌋₊ * w + ⌊x⌋₊ < h*w := by
  calc
    _ < ⌊y⌋₊ * w + w := Nat.add_lt_add_left ((Nat.floor_lt hx).mpr right) _
    _ = (⌊y⌋₊ + 1)*w := (Nat.succ_mul _ _).symm
    _ ≤ h*w := Nat.mul_le_mul_right _ ((Nat.floor_lt hy).mpr bottom)

variable {n : ℕ}
def hits (samples : List (Option (Fin n))) (i : Fin n) := samples.count (some i)

theorem conservation (samples : List (Option (Fin n))) :
    ∑ i, hits samples i = (samples.filter Option.isSome).length := by
  induction samples with
  | nil => simp [hits]
  | cons head tail ih =>
    cases head with
    | none => simpa [hits,List.count_cons] using ih
    | some j =>
      have step (i : Fin n) :
          hits (some j :: tail) i = hits tail i + if j=i then 1 else 0 := by
        simp [hits,List.count_cons]
      simp only [step,Finset.sum_add_distrib,ih]
      simp

theorem reorder {a b : List (Option (Fin n))} (h : a.Perm b) : hits a = hits b := by
  funext i
  exact h.count_eq _

noncomputable def intensity (peak k : ℕ) := Real.log k / Real.log (max (peak : ℝ) 2)

theorem color {k j peak : ℕ} (pos : 0 < k) (le : k ≤ j) (top : j ≤ peak) :
    0 ≤ intensity peak k ∧ intensity peak k ≤ intensity peak j ∧ intensity peak j ≤ 1 := by
  have hp : 0 < Real.log (max (peak : ℝ) 2) :=
    Real.log_pos (lt_of_lt_of_le (by norm_num : (1:ℝ)<2) (le_max_right _ _))
  have hk : 1 ≤ (k : ℝ) := by exact_mod_cast pos
  have hj : (k : ℝ) ≤ j := by exact_mod_cast le
  have he : (j : ℝ) ≤ peak := by exact_mod_cast top
  have hk' : 0 < (k : ℝ) := by positivity
  unfold intensity
  exact ⟨div_nonneg (Real.log_nonneg hk) hp.le,
    div_le_div_of_nonneg_right (Real.log_le_log hk' hj) hp.le,
    (div_le_one hp).mpr (Real.log_le_log (hk'.trans_le hj) (he.trans (le_max_left _ _)))⟩

/-- Successful final frames of matching extent. A display barrier drains
this reduction before reading the paired generation and iteration buffer. -/
structure Frame (α : Type) where
  sequence : ℕ
  source : Option ℕ
  iterations : α

variable {α β : Type}
def publish (old fresh : Frame α) :=
  if old.sequence < fresh.sequence then fresh else old

theorem late (old fresh : Frame α) (h : old.sequence < fresh.sequence) :
    publish (publish old fresh) old = fresh := by
  simp [publish,h,not_lt.mpr h.le]

/-- Navigation acts on the independent viewport. Coalescing projections
must preserve the ordered fold of the gestures, even across resizes. -/
def navigate (s : Frame α × β) (g : β → β) := (s.1,g s.2)

theorem restore (f : Frame α) (v : β) (gestures : List (β → β)) :
    gestures.foldl navigate (f,v) = (f,gestures.foldl (fun x g => g x) v) := by
  induction gestures generalizing v with
  | nil => rfl
  | cons g tail ih => exact ih (g v)

end FractalSharkProofs.ReferenceOrbit.JuliaOrbit
