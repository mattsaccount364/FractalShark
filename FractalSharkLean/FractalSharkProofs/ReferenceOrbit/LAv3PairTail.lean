module

public import Mathlib.Data.List.Perm.Basic
public import Mathlib.Logic.Function.Iterate
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Fuse two physical warps only when the union of their survivors fits
in one warp. Do not split either group among multiple destination warps.
The retained states must include output identities, all scalar bits, cursor,
and decompression state. Escaped and capped pixels stay retired. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairTail

variable {S : Type}

-- Retired lanes have an absorbing value. They still participate in
-- the rendezvous. All lanes of both physical warps must arrive, even
-- for a clipped image edge or an all-capped hierarchy result.
def freeze (retired : S → Bool) (step : S → S) (x : S) :=
  if retired x then x else step x

theorem stopped {retired : S → Bool} {x : S} (h : retired x)
    (step : S → S) (n : ℕ) : (freeze retired step)^[n] x = x := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply,show freeze retired step x = x by simp [freeze,h],ih]

def dead (r : S → Bool) (xs : List S) := xs.filter r
def live (r : S → Bool) (xs : List S) := xs.filter (fun x => !r x)

theorem partition (r : S → Bool) (xs : List S) :
    (dead r xs ++ live r xs).Perm xs := by
  induction xs with
  | nil => exact List.Perm.refl _
  | cons x xs ih =>
    cases h : r x
    · have p := (List.perm_middle (a := x) (l₁ := dead r xs) (l₂ := live r xs)).trans (ih.cons x)
      simpa [dead,live,h] using p
    · simpa [dead,live,h] using ih.cons x

-- The returned list is scattered by the carried output index. Permutation
-- therefore preserves the result at each address when those indices
-- are unique. There is no assumption of equality for two nearby pixels.
def merge (r : S → Bool) (step : S → S) (remaining : ℕ) (xs : List S) :=
  dead r xs ++ (live r xs).map ((freeze r step)^[remaining])

theorem preserve (r : S → Bool) (step : S → S) (n : ℕ) (xs : List S) :
    (merge r step n xs).Perm (xs.map ((freeze r step)^[n])) := by
  have perm := (partition r xs).map ((freeze r step)^[n])
  have done : (dead r xs).map ((freeze r step)^[n]) = dead r xs := by
    refine Eq.trans (b := (dead r xs).map id) (List.map_congr_left ?_) (by simp)
    intro x h
    exact stopped (List.mem_filter.mp h).2 _ _
  rw [List.map_append,done] at perm
  exact perm

theorem whole (r : S → Bool) (step : S → S) (cut left : ℕ) (xs ys : List S) :
    (merge r step left ((xs++ys).map ((freeze r step)^[cut]))).Perm
      ((xs++ys).map ((freeze r step)^[cut+left])) := by
  have perm := preserve r step left ((xs++ys).map ((freeze r step)^[cut]))
  rw [List.map_map,← Function.iterate_add,Nat.add_comm left cut] at perm
  exact perm

-- ScalarTail increments only on success. An escaping lane has one more
-- attempted update than its post-handoff count difference.
def attempts (limit start done : ℕ) := done-start + if done < limit then 1 else 0

theorem attempts_bound {limit start done : ℕ} (h : start ≤ done) (cap : done ≤ limit) :
    start + attempts limit start done ≤ limit ∧
    (attempts limit start done = 0 ↔ start = limit) := by
  unfold attempts
  split <;> omega

def combine (x y : ℕ) := decide (0 < x ∧ 0 < y ∧ x+y ≤ 32)

theorem holes {x y : ℕ} (ok : combine x y) :
    min x y ≤ 32-max x y ∧ 0 < min x y ∧ max x y < 32 := by
  simp only [combine,decide_eq_true_eq] at ok
  omega

-- With physical order preserved inside each source, the two dense
-- destinations are disjoint and in bounds. A smaller-source-to-holes
-- implementation need only move min x y states (plus metadata).
def destination (left : ℕ) (right : Bool) (index : ℕ) :=
  if right then left+index else index

theorem disjoint {x y i j : ℕ} (ok : combine x y) (a : i < x) (b : j < y) :
    destination x false i < destination x true j ∧ destination x true j < 32 := by
  simp only [combine,decide_eq_true_eq] at ok
  simp [destination]
  omega

-- Cost in issued scalar warp iterations. No foreknowledge of duration
-- is needed by the live-mask test. Durations only price the trace.
def after (a b cut : ℕ) :=
  min cut a + min cut b + max (a-cut) (b-cut)

theorem saving (a b cut : ℕ) :
    after a b cut + (min a b - cut) = a+b := by unfold after; omega

theorem earliest {a b u v : ℕ} (h : u ≤ v) : after a b u ≤ after a b v := by
  have := saving a b u
  have := saving a b v
  omega

-- No profitable prediction is made from one frame's total warp work
-- alone. Include the scalar share, polling, scatter, state transfer and
-- lost residency. Times are in any one common unit.
theorem break_even (kept polls moves pollFee moveFee spill original saved unit : ℕ)
    (bound : saved ≤ original) :
    kept + polls*pollFee + moves*moveFee + spill + (original-saved)*unit <
       kept + original*unit ↔
    polls*pollFee + moves*moveFee + spill < saved*unit := by
  have h : original*unit = saved*unit+(original-saved)*unit := by
    rw [← add_mul,Nat.add_sub_of_le bound]
  omega

theorem target {old warpCost saved overhead : ℕ} (valid : saved*warpCost ≤ old) :
    100*(old-saved*warpCost+overhead) ≤ 95*old ↔
    5*old+100*overhead ≤ 100*saved*warpCost := by
  rw [mul_assoc 100 saved]
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.PairTail
