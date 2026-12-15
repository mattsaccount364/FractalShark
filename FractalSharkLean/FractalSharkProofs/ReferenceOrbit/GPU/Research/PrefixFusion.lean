module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
import Mathlib.Tactic.Ring

/-! Candidate local carry cuts, exact sign conversion, and safe overlap
of the next plan with normalization. No independent kernel launches. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PrefixFusion
open FusedCarry ParallelCarry

-- At most four contributing coefficients for a 24..27 bit radix even
-- with the most adverse bit alignment of the 64-bit signed magnitude.
theorem four {w k i o : ℕ} (wide : w = 24 ∨ w = 25 ∨ w = 26 ∨ w = 27)
    (x : ℤ) (fit : x.natAbs < 2^64) (nz : word (place (o+w*k) x) i ≠ 0) :
    k ≤ ((i+1)*32-1-o)/w ∧ ((i+1)*32-1-o)/w < k+4 := by
  obtain ⟨_,_,_⟩ := (place_range x (o+w*k) i fit).resolve_left nz
  rcases wide with rfl|rfl|rfl|rfl <;> omega

-- Two-level summaries reduce to the same transfer on arbitrary
-- partitions. A tree of such levels needs no fixed segment length.
def layer : List Transfer → Transfer
  | [] => .identity
  | [x] => x
  | x::y::xs => (x.compose y).compose (layer xs)

theorem collapse (xs : List Transfer) (k : ℤ) :
    (layer xs).apply k = (summarize xs).apply k := by
  match xs with
  | [] => rfl
  | [_] => rw [layer,summarize,summarize,Transfer.compose_apply]; rfl
  | x::y::tail =>
    simp only [layer,summarize,Transfer.compose_apply]
    exact collapse tail _

theorem resolve (parts : List (List ℤ)) (k : ℤ) :
    (layer (parts.map fun words => summarize (words.map limbTransfer))).apply k =
      (summarize (parts.flatten.map limbTransfer)).apply k := by
  rw [collapse]
  exact lookback_eq parts k

-- Probe both endpoint carries of the halo. If they differ, retain the
-- complete ordered prefix. Either way the speculative suffix can be
-- written exactly, including its final sign extension.
theorem speculative (past halo rest : List ℤ) (a : Safe past) (b : Safe halo) :
    carryAll ((Carry.resolve halo).getD (carryAll 0 (past++halo)).2) rest =
      ((carryAll 0 (past++halo++rest)).1.drop (carryAll 0 (past++halo)).1.length,
       (carryAll 0 (past++halo++rest)).2) := by
  rw [Carry.local_or_repair _ _ a b,carry_append (past++halo)]
  simp

-- Sign summary and low run are enough to compute the last occupied
-- position of a negative partial result. All-zero low blocks may carry
-- a borrow out past their last word.
theorem negative (a b : List ℤ) (fit : ∀ x ∈ a++b, 0 ≤ x ∧ x < base) :
    Carry.high 0 (Carry.magnitude (a++b)) =
      max (Carry.low (a++b)+1) (Carry.high (base-1) (a++b)) :=
  Carry.fused_high _ fit

-- Preserve a redundant low carry for another squaring. Omitting either
-- cross term changes the recurrence, even for a small carry.
theorem deferred (x y r s b c : ℤ) :
    ((x+b*r)^2-(y+b*s)^2+c,2*(x+b*r)*(y+b*s)) =
    (x^2-y^2+c+2*b*(x*r-y*s)+b^2*(r^2-s^2),
      2*x*y+2*b*(x*s+y*r)+2*b^2*r*s) := by
  apply Prod.ext <;> simp only <;> ring

-- A speculative plan can be published only for the same generation
-- and exact normalized plan inputs. An epoch match alone is insufficient.
def commit {α β : Type} [DecidableEq α] (build : α → β)
    (old now : ℕ) (before after : α) :=
  if old = now ∧ before = after then build before else build after

theorem publish {α β : Type} [DecidableEq α] (build : α → β)
    (old now : ℕ) (before after : α) :
    commit build old now before after = build after := by
  unfold commit
  split
  · rename_i h
    rw [h.2]
  · rfl

-- Price unresolved *groups*, since a single unresolved lane can keep
-- its entire warp on the slow path.
theorem affordable (groups unresolved localCost ordered reissue : ℕ)
    (h : unresolved ≤ groups) :
    groups*localCost + unresolved*(ordered+reissue) < groups*ordered ↔
    groups*localCost + unresolved*reissue < (groups-unresolved)*ordered := by
  have eq : (groups-unresolved)*ordered + unresolved*ordered = groups*ordered := by
    rw [← add_mul,Nat.sub_add_cancel h]
  rw [mul_add]
  omega

theorem overlap (normalize plan skew extra : ℕ) :
    max normalize plan + skew + extra < normalize + plan ↔
      skew + extra < min normalize plan := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PrefixFusion
