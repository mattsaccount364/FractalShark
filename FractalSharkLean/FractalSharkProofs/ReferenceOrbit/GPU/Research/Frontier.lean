module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
open Portfolio

-- A guaranteed result is a precondition for a time comparison. Include
-- the validation cost in both sides. Successful proposals are charged
-- once, rejected ones additionally pay a complete replay if necessary.
structure Interval where
  lo : ℕ
  hi : ℕ
  ok : lo ≤ hi

def Interval.add (a b : Interval) : Interval :=
  ⟨a.lo+b.lo,a.hi+b.hi,Nat.add_le_add a.ok b.ok⟩

def Interval.scale (a : Interval) (k : ℕ) : Interval :=
  ⟨k*a.lo,k*a.hi,Nat.mul_le_mul_left k a.ok⟩

theorem interval (a b : Interval) (k x y : ℕ) (ax : a.lo ≤ x ∧ x ≤ a.hi)
    (by' : b.lo ≤ y ∧ y ≤ b.hi) :
    ((a.scale k).add b).lo ≤ k*x+y ∧ k*x+y ≤ ((a.scale k).add b).hi :=
  ⟨Nat.add_le_add (Nat.mul_le_mul_left k ax.1) by'.1,
   Nat.add_le_add (Nat.mul_le_mul_left k ax.2) by'.2⟩

-- Negative differences between a probe and control cannot justify a
-- negative production charge. The upper bound also includes skew, which
-- is not measured by a balanced-grid probe.
theorem control (x y : ℕ) (extra : ℕ) (h : x ≤ y+extra) : x-y ≤ extra := by omega

-- One event interval bounds all events only with an explicit transfer
-- assumption. Preserve skew and avoid adding sampled stalls a second time.
theorem collective (latency : ℕ) (arrivals : List ℕ) :
    (arrivals.map (· + latency)).sum = arrivals.sum + arrivals.length*latency := by
  induction arrivals with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,ih,Nat.succ_mul]
    omega

/-- The concrete triangular reconstruction has one dependent publication
    per digit in this design. The cap is per event, in picoseconds, at
    10,000 limbs and a 75-bit gap. It assigns the whole baseline to sync. -/
theorem residues_cap :
    (bill .residues false 10000 75).calls = 20653 ∧
    (bill .residues true 10000 75).calls = 20653 ∧
    (91592000-1)/20653 = 4434 ∧ (127924128-1)/20653 = 6193 := by decide +kernel

theorem residues_reject {ps other baseline : ℕ} (floor : 6194 ≤ ps)
    (cap : baseline ≤ 127924128) : ¬ other + 20653*ps < baseline := by omega

-- A batch may mix successful shortcuts and full repairs. This prices
-- the actual repair count, so the test needs no statistical assumption.
theorem repair_budget (count fast slow fixed repaired retry : ℕ) (h : 0 < retry) :
    fixed+count*fast+repaired*retry < count*slow ↔
      fixed+count*fast < count*slow ∧
        repaired ≤ (count*slow-(fixed+count*fast)-1)/retry := by
  rw [Nat.mul_comm repaired]
  exact threshold h _ _ _

-- Integer ceiling on the number of cheaper passes that can be afforded.
-- A frozen pass makes sense only if this survives certification and extra
-- iterations. The same identity prices secant-only orbit evaluations.
theorem refresh (old fresh frozen verifyOld verifyNew expensive cheap : ℕ)
    (h : 0 < cheap) :
    fresh*expensive + verifyNew + frozen*cheap < old*expensive + verifyOld ↔
      fresh*expensive + verifyNew < old*expensive + verifyOld ∧
      frozen ≤ (old*expensive + verifyOld - (fresh*expensive+verifyNew) - 1)/cheap := by
  rw [Nat.mul_comm frozen]
  exact threshold h _ _ _

-- Quantization of the carried parameter is exact on increasing grids.
-- A new evaluation still starts at zero. No derivative may be relabeled
-- at the higher precision without a scale conversion.
theorem lift_grid (x : ℤ) (n k : ℕ) :
    ((x:ℚ)*2^k) / 2^(n+k) = (x:ℚ)/2^n := by rw [pow_add]; field_simp

-- A change to the parameter after a frozen derivative step can affect
-- the convergence rate but does not affect the final shared disk check.
theorem frozen (f d stale : ℂ) (h : d ≠ 0) (k : stale ≠ 0) :
    f/stale - f/d = f*(d-stale)/(stale*d) := by field_simp

theorem pass_dominance (a b p : Bill)
    (butterflies : a.butterflies ≤ b.butterflies) (centers : a.centers ≤ b.centers)
    (words : a.words ≤ b.words) (calls : a.calls ≤ b.calls)
    (special : a.special ≤ b.special) (repairs : a.repairs ≤ b.repairs)
    (scratch : a.scratch ≤ b.scratch) :
    charge a p ≤ charge b p := by
  unfold charge
  exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.add_le_add (Nat.mul_le_mul_right _ butterflies) (Nat.mul_le_mul_right _ centers))
    (Nat.mul_le_mul_right _ words)) (Nat.mul_le_mul_right _ calls))
    (Nat.mul_le_mul_right _ special)) (Nat.mul_le_mul_right _ repairs))
    (Nat.mul_le_mul_right _ scratch)

-- Sign interval [4th,12th], counting ties conservatively. This is a
-- finite combinatorial count, not a proof that timing trials are IID.
theorem sign_tails :
    2 * ((List.range 4).map (Nat.choose 15)).sum = 1152 ∧
    100 * 1152 < 5 * 2^15 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
