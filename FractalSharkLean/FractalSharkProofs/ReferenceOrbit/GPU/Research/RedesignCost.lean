module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatProduct
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Arithmetic alternatives inside one resident cooperative launch.
The count model distinguishes 32-bit products, word visits, carry paths,
and global collectives. An elapsed-time quote reserves an explicit budget
for all omitted work. No occupancy or overlap assumption is a theorem. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RedesignCost

-- Tensor dimensions in 32-bit words. A and B can extend above the
-- cut (guard bits, derivative growth, exponent differences, sign).
def short (w : ℕ) : ℕ → ℕ → ℕ → ℕ
  | 0, a, b => (w+a)*(w+b)
  | k+1, a, b =>
    let m := 2^k*w
    (m+a)*(m+b) + short w k a 0 + short w k 0 b

-- Twice the triangular sum avoids any implicit rounding assumption.
theorem short_count (w k a b : ℕ) :
    2*short w k a b = (2^k)*(2^k+1)*w*w + 2*((a+b)*2^k*w+a*b) := by
  induction k generalizing a b with
  | zero => rw [short]; ring
  | succ k ih =>
    simp only [short, Nat.mul_add 2, ih, pow_succ]
    ring

theorem saved_count (w k a b : ℕ) :
    2*short w k a b + 2^k*(2^k-1)*w*w = 2*((2^k*w+a)*(2^k*w+b)) := by
  rw [short_count]
  have pos : 1 ≤ (2:ℕ)^k := Nat.one_le_two_pow
  have h : 2^k*(2^k-1)*w*w + 2^k*w*w = (2:ℕ)^k*2^k*w*w := by
    rw [← add_mul,← add_mul,← Nat.mul_succ,Nat.succ_eq_add_one,Nat.sub_add_cancel pos]
  linarith only [h]

-- If one miss sends all components to the original exact path, replay
-- is charged once per joint miss. A componentwise hit rate is unsafe.
theorem replay (steps hits full cheap collect : ℕ) (le : hits ≤ steps) :
    steps*(cheap+collect) + (steps-hits)*full < steps*full ↔
    steps*(cheap+collect) < hits*full := by
  have eq : steps*full = hits*full + (steps-hits)*full := by
    rw [← add_mul,Nat.add_sub_of_le le]
  rw [eq,add_lt_add_iff_right]

-- Transform length N = 2^(k+1). Payload digits occupy at most N/2
-- positions. Round K upward to a multiple of both N/2 and a word.
def payload (bits k : ℕ) := rounds bits (2^k)
def coeffBits (nr : Bool) (bits k : ℕ) :=
  2*payload bits k + k + (if nr then 3 else 2)
def alignment (k : ℕ) := 2^(max 5 k)
def width (nr : Bool) (bits k : ℕ) := rounds (coeffBits nr bits k) (alignment k)*alignment k

theorem input_fit (bits k : ℕ) : bits ≤ payload bits k * 2^k :=
  (rounds_le (by positivity : 0 < (2:ℕ)^k)).mp le_rfl

theorem width_fit (nr : Bool) (bits k : ℕ) : coeffBits nr bits k ≤ width nr bits k :=
  (rounds_le (by unfold alignment; positivity : 0 < alignment k)).mp le_rfl

theorem stride_fit (nr : Bool) (bits k : ℕ) :
    width nr bits k / 2^k * 2^k = width nr bits k := by
  have h : 2^k ∣ width nr bits k :=
    dvd_mul_of_dvd_right (pow_dvd_pow 2 (le_max_right 5 k)) _
  exact Nat.div_mul_cancel h

def plan (nr : Bool) (bits k : ℕ) : FermatProduct.Plan where
  K := width nr bits k
  k := k
  stride := width nr bits k / 2^k
  size := 2^k
  width := stride_fit nr bits k
  enough := by
    have h := width_fit nr bits k
    unfold coeffBits at h
    split at h <;> omega
  padded := by intro i hi j hj; rw [pow_succ,Nat.mul_two]; omega

-- The larger Newton weights cover 2(XU-YV) and 2(XV+YU).
-- A derivative coefficient bound for the rendering square alone is too small.
theorem capacity (nr : Bool) (bits k : ℕ) {u v : ℤ}
    (weight : |u|+|v| ≤ if nr then 4 else 2) :
    2*((|u|+|v|)*(plan nr bits k).size*((2:ℤ)^payload bits k-1)^2) <
      FermatShift.modulus (plan nr bits k).K := by
  have fit : (2:ℤ)^coeffBits nr bits k ≤ 2^width nr bits k :=
    pow_le_pow_right₀ (by decide) (width_fit nr bits k)
  have h : ((2:ℤ)^payload bits k-1)^2 ≤ ((2:ℤ)^payload bits k)^2 :=
    pow_le_pow_left₀ (by
      have : (1:ℤ) ≤ 2^payload bits k := one_le_pow₀ (by decide)
      omega) (by omega) _
  simp only [plan,FermatShift.modulus]
  push_cast
  refine lt_of_le_of_lt ?_ (lt_of_le_of_lt fit (by omega))
  refine le_trans (mul_le_mul_of_nonneg_left
    (mul_le_mul (mul_le_mul_of_nonneg_right weight (by positivity)) h (by positivity)
      (by split <;> positivity)) (by decide : (0:ℤ) ≤ 2)) ?_
  simp only [coeffBits,pow_add,Nat.mul_comm 2 (payload bits k),pow_mul]
  split <;> exact le_of_eq (by ring)

-- Signed storage allows the exceptional residue 2^K. The added word
-- avoids relying on a K-bit encoding of all 2^K+1 possible residues.
def words (nr : Bool) (bits k : ℕ) := rounds (width nr bits k + 1) 32
def school (nr : Bool) : ℕ := if nr then 7 else 3
def ringProducts (nr : Bool) (bits k : ℕ) :=
  let w := words nr bits k
  school nr * 2^(k+1) * w*w

def shiftVisits (nr : Bool) (bits k : ℕ) :=
  3 * Schedule.transforms nr * Schedule.pairs (k+1) * words nr bits k

theorem shift_count (nr : Bool) (bits k : ℕ) :
    2*shiftVisits nr bits k =
      3*Schedule.transforms nr*(k+1)*2^(k+1)*words nr bits k := by
  unfold shiftVisits
  rw [← Nat.mul_assoc, Nat.mul_left_comm 2, Schedule.pairs_cost]
  ring

-- Calibrated obstacle, not a throughput prediction. The three priced
-- classes are disjoint in this serialized scenario. Missing costs such as
-- packing, carries, loads, stores and setup must fit the remaining slack.
structure Work where
  products : ℕ
  visits : ℕ
  joins : ℕ
  deriving Repr

structure Prices where
  lanes : ℕ
  mul : ℕ
  visit : ℕ
  join : ℕ
  deriving Repr

def price (p : Prices) (w : Work) :=
  rounds w.products p.lanes*p.mul + rounds w.visits p.lanes*p.visit + w.joins*p.join

def budget (deadline fixed steps : ℕ) (p : Prices) (w : Work) :=
  CompletionCosts.ceiling deadline (fixed+steps*price p w) steps

theorem budget_ok {deadline fixed steps room : ℕ} {p : Prices} {w : Work}
    (quote : budget deadline fixed steps p w = some room) (extra : ℕ) :
    fixed + steps*(price p w+extra) ≤ deadline ↔ extra ≤ room := by
  rw [mul_add,← add_assoc]
  exact CompletionCosts.quoted quote extra

-- Closed count for sweeps. The recursive evaluator would visit every
-- terminal tile even when the question concerns only their number.
def shortCost (w k a b : ℕ) :=
  ((2^k)*(2^k+1)*w*w + 2*((a+b)*2^k*w+a*b))/2

theorem shortCost_eq (w k a b : ℕ) : shortCost w k a b = short w k a b := by
  rw [shortCost,← short_count]
  omega

-- A terminal return check may precede the last product. The sweep uses
-- the reported step count as a conservative upper count and prices every
-- attempted launch. No assumption of sharing between separate endpoints.
theorem amortize (baseline unchanged quote work reserve : ℕ) (hle : reserve ≤ baseline) :
    unchanged + work + quote ≤ baseline-reserve ↔
    reserve+unchanged+work+quote ≤ baseline := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RedesignCost
