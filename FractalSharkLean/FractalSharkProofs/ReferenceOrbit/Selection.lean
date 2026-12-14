module
public import FractalSharkProofs.ReferenceOrbit.RenderContract
public import FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape
import Mathlib.Tactic.NormNum

/-! Finite policy choices and non-vacuity checks for the certificate. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3
open FullIteration LAv2Acceptance LAv2Handoff
noncomputable section
namespace Stability

/-- Real-axis controls in the normal range. Round every intermediate in
one fixed format. The rational evaluator rejects unsupported ranges. -/
def orders (f : CpuArithmetic.Mantissa) (a b q z : ℚ) : Option (ℚ × ℚ) := do
  let rnd := GPU.ScalarEscape.round f
  let ab ← rnd (a*b)
  let za ← rnd (z*a)
  let qab ← rnd (q*ab)
  let native ← rnd (qab+za)
  let qb ← rnd (q*b)
  let sum ← rnd (qb+z)
  let factored ← rnd (a*sum)
  return (native,factored)

def h : ℚ := 1/2^23

set_option maxHeartbeats 1000000 in
theorem reversal :
    orders .binary32 (1+h) 1 (1+h) (-1) = some (h,h+h^2) ∧
    orders .binary32 (1+h) 1 1 (1+h) = some (2+4*h,2+2*h) ∧
    |2+4*h-(1+h)*(2+h)| < |2+2*h-(1+h)*(2+h)| ∧
    orders .binary64 (1+h) 1 (1+h) (-1) = some (h+h^2,h+h^2) ∧
    orders .binary64 (1+h) 1 1 (1+h) = some ((1+h)*(2+h),(1+h)*(2+h)) := by
  decide +kernel

variable {target : ℂ} {cap : ℕ}

/-- A candidate is an already certified physical prefix, possibly from a
shorter return. The comparison is in orbit units after inverse scaling. -/
def prefer (eps : ℝ) (x y : Seed target cap) :=
  if x.error ≤ eps ∧ y.value.iterations ≤ x.value.iterations then x else y

def best (eps : ℝ) (xs : List (Seed target cap)) :=
  xs.foldr (prefer eps) (fresh target cap)

theorem best_spec (eps : ℝ) (pos : 0 ≤ eps) (xs : List (Seed target cap)) :
    (best eps xs).error ≤ eps ∧
    ∀ x ∈ xs, x.error ≤ eps → x.value.iterations ≤ (best eps xs).value.iterations := by
  induction xs with
  | nil => exact ⟨pos,by simp⟩
  | cons x xs ih =>
    change (prefer eps x (best eps xs)).error ≤ eps ∧ _
    rw [show best eps (x::xs) = prefer eps x (best eps xs) from rfl]
    unfold prefer
    split
    next ok =>
      refine ⟨ok.1,?_⟩
      intro y hy valid
      rcases List.mem_cons.mp hy with rfl|hmem
      · exact le_rfl
      · exact (ih.2 y hmem valid).trans ok.2
    next bad =>
      refine ⟨ih.1,?_⟩
      intro y hy valid
      rcases List.mem_cons.mp hy with rfl|hmem
      · exact le_of_not_ge (fun ge => bad ⟨valid,ge⟩)
      · exact ih.2 y hmem valid

end Stability

namespace AdaptiveBudget

/-- Meet all assigned visit caps with a downward-representable limit.
A zero input limit is used for an uncertifiable visit. -/
def shared (top : Thresholds) : List Thresholds → Thresholds
  | [] => top
  | x::xs => let t := shared top xs; ⟨min x.prepared t.prepared,min x.offset t.offset⟩

theorem shared_iff (top : Thresholds) (xs : List Thresholds) (p q : ℝ) :
    p ≤ (shared top xs).prepared ∧ q ≤ (shared top xs).offset ↔
    (p ≤ top.prepared ∧ q ≤ top.offset) ∧ ∀ x ∈ xs, p ≤ x.prepared ∧ q ≤ x.offset := by
  induction xs with
  | nil => simp [shared]
  | cons x xs ih =>
    simp only [shared,le_min_iff,List.forall_mem_cons]
    constructor
    · rintro ⟨⟨a,b⟩,⟨c,d⟩⟩
      exact ⟨(ih.mp ⟨b,d⟩).1,⟨a,c⟩,(ih.mp ⟨b,d⟩).2⟩
    · rintro ⟨limit,⟨a,c⟩,rest⟩
      exact ⟨⟨a,(ih.mpr ⟨limit,rest⟩).1⟩,c,(ih.mpr ⟨limit,rest⟩).2⟩

theorem shared_positive (top : Thresholds) (xs : List Thresholds)
    (ht : 0 < top.prepared ∧ 0 < top.offset)
    (ok : ∀ x ∈ xs, 0 < x.prepared ∧ 0 < x.offset) :
    0 < (shared top xs).prepared ∧ 0 < (shared top xs).offset := by
  induction xs with
  | nil => exact ht
  | cons x xs ih =>
    obtain ⟨head,rest⟩ := List.forall_mem_cons.mp ok
    exact ⟨lt_min head.1 (ih rest).1,lt_min head.2 (ih rest).2⟩

theorem disabled (top : Thresholds) (xs : List Thresholds) (x : Thresholds) (mem : x ∈ xs)
    (bad : x.prepared ≤ 0) (p q : ℂ) (stage : ℝ) :
    ¬Accepts (shared top xs) stage p q := by
  intro h
  have le := ((shared_iff top xs _ _).mp ⟨le_rfl,le_rfl⟩).2 x mem
  exact (not_lt_of_ge (le.1.trans bad)) (lt_of_le_of_lt
    ((abs_nonneg p.re).trans (le_max_left _ _)) h.1)

end AdaptiveBudget
end
end FractalSharkProofs.ReferenceOrbit.LAv3
