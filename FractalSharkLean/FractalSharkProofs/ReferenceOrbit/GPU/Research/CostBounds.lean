module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Pipeline
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Conditional comparisons against complete result times. Rates are
allowed to differ by launch geometry, solver and precision. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
open Architectures hiding base
open FusedCarry

-- Transfer is constant for every legal signed incoming carry unless
-- the digit is near a wrap. The endpoints include negative limbs.
theorem uniform (x : ℤ) :
    carryOut x (-8) = carryOut x 7 ↔ 8 ≤ x%base ∧ x%base ≤ base-8 := by
  unfold carryOut base
  omega

-- A constant local suffix makes older predecessors irrelevant. The
-- publication/visibility of the suffix is still a schedule obligation.
theorem terminate (x k j : ℤ) (safe : -7*(base-1) ≤ x ∧ x ≤ 7*(base-1))
    (h : 8 ≤ x%base ∧ x%base ≤ base-8) (a : -8 ≤ k ∧ k ≤ 7) (b : -8 ≤ j ∧ j ≤ 7) :
    carryOut x k = carryOut x j := by
  rw [← limb_transfer_apply safe a,← limb_transfer_apply safe b]
  simp [limbTransfer,(uniform x).mpr h,Transfer.apply]

-- Even hundreds of words need the whole chain in the worst case.
def propagate (x : ℤ) : ℕ → ℤ → ℤ
  | 0, k => k
  | n+1, k => propagate x n (carryOut x k)

theorem adversary (n : ℕ) :
    propagate (base-1) n 0 = 0 ∧ propagate (base-1) n 1 = 1 := by
  induction n with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih =>
    rw [propagate,propagate,show carryOut (base-1) 0 = 0 by decide,
      show carryOut (base-1) 1 = 1 by decide]
    exact ih

-- Complete pass costs include host rounding and failed work. Shared
-- final correction and certification cancel only for absolute savings.
def total (passes : List ℕ) (common failures replay : ℕ) :=
  passes.sum+common+failures*replay

theorem halley (old new : List ℕ) (common fails redo extra : ℕ) :
    total new common fails redo + new.length*extra < total old common 0 redo ↔
    new.sum + fails*redo + new.length*extra < old.sum := by
  simp only [total,zero_mul]
  omega

theorem singleTrack (old new common : ℕ) :
    10*(new+common) ≤ 9*(old+common) ↔ 10*new+common ≤ 9*old := by omega

-- A failed step in the discarded triangle needs one full repair across
-- all lanes. Counters cannot be averaged independently by output.
def cap (goal fees calls : ℕ) : Option ℕ := ceiling goal fees calls

theorem lowerReject (goal fees count observed : ℕ) (h : goal ≤ fees+count*observed) :
    ∀ x ≥ observed, ¬ fees+count*x < goal := by
  intro x hx
  have := Nat.mul_le_mul_left count hx
  omega

-- Only if both rates and all resources are independently bounded can
-- the same robust timing test be applied to an entire batch.
theorem certification (b : Batch) (w : Work) (p : Card) (t goal : ℕ)
    (bounds : lower w p ≤ t ∧ t ≤ upper w p) :
    (elapsed b w p (upper w p) < goal → elapsed b w p t < goal) ∧
    (goal ≤ elapsed b w p (lower w p) → goal ≤ elapsed b w p t) :=
  ⟨fun h => (bracket b w p t bounds).2.trans_lt h,fun h => h.trans (bracket b w p t bounds).1⟩

-- A prediction error of e basis points is relative to its own
-- prediction, not to the observed value. Apply it on both sides.
theorem holdout (old trial ε actualOld actualTrial : ℕ)
    (a : (10000-ε)*old ≤ 10000*actualOld)
    (b : 10000*actualTrial ≤ (10000+ε)*trial)
    (reserve : 10*((10000+ε)*trial) ≤ 9*((10000-ε)*old)) :
    10*actualTrial ≤ 9*actualOld := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
