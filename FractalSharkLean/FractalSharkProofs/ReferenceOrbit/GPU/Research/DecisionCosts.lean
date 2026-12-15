module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PartialTransforms
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PrefixFusion
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.SolverPaths
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Search
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Conservative scenario comparisons. Price *one* critical path between
collectives. Choose a nonnegative decomposition of the measured residual,
not independent charges for overlapping stall categories. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts

-- An unknown allocation of the reference residual among prices cannot
-- exceed the largest workload ratio. The final element may represent
-- completely unchanged overhead. A zero reference count needs its own
-- budget and cannot acquire a free price by division by zero.
def spend {α : Type} (xs : List α) (qty rate : α → ℕ) :=
  (xs.map fun i => qty i * rate i).sum

theorem mix {α : Type} (xs : List α) (base trial rate : α → ℕ) (num den : ℕ)
    (bound : ∀ i ∈ xs, den*trial i ≤ num*base i) :
    den*spend xs trial rate ≤ num*spend xs base rate := by
  induction xs with
  | nil => simp [spend]
  | cons i xs ih =>
    have a := Nat.mul_le_mul_right (rate i) (bound i (by simp))
    have b := ih (fun j h => bound j (List.mem_cons_of_mem _ h))
    simp only [spend,List.map_cons,List.sum_cons] at b ⊢
    rw [mul_add,mul_add num,← mul_assoc,← mul_assoc num]
    exact Nat.add_le_add a b

def batch (common steps fixed entry joins sync extra failures replay : ℕ) :=
  common + steps*fixed + (entry+steps*joins)*sync + extra + failures*replay

theorem extraRoom (base common steps fixed entry joins sync extra failures replay : ℕ) :
    100*batch common steps fixed entry joins sync extra failures replay ≤ 95*base ↔
      100*(extra+failures*replay) ≤ (95:ℤ)*base -
        100*((common:ℤ)+steps*fixed+(entry+steps*joins)*sync) := by
  unfold batch
  rw [le_sub_iff_add_le]
  norm_cast
  omega

-- Entry, setup, publication, solver verification and failed attempts
-- survive even a perfect reduction of every charged butterfly.
theorem commonLimit (base candidate shared : ℕ) :
    100*(candidate+shared) ≤ 95*(base+shared) ↔
    20*candidate+shared ≤ 19*base := by omega

theorem repair (fallback hits steps guard short full : ℕ) (h : hits ≤ steps) :
    steps*guard+hits*short+(steps-hits)*(full+fallback) < steps*full ↔
      steps*guard+hits*short+(steps-hits)*fallback < hits*full := by
  have a : (steps-hits)*full+hits*full = steps*full := by rw [← add_mul,Nat.sub_add_cancel h]
  rw [mul_add]
  omega

-- A nominal factor-of-two cut must also pay for additional scans,
-- redistribution and synchronization. Include the cache-miss path.
theorem shorten (s streams rate fees : ℕ) :
    streams*Schedule.pairs s*rate+fees < streams*Schedule.pairs (s+1)*rate ↔
    fees < streams*(Schedule.pairs s+2^s)*rate := by
  rw [show Schedule.pairs (s+1) = 2*Schedule.pairs s + 2^s by rw [Schedule.pairs]]
  constructor <;> intro h <;> nlinarith

theorem fourthVsThird (h jet thirdFees fourthFees common : ℕ) :
    4*(h+jet)+fourthFees+common < 5*h+thirdFees+common ↔
      4*jet+fourthFees < h+thirdFees := by omega

-- Equal weight is the mean of normalized completion times, independent
-- of the relative sizes of the two jobs. Both baselines must be positive.
theorem score (r n a b : ℕ) (hr : 0 < r) (hn : 0 < n) :
    ((a:ℚ)/r+b/n)/2 ≤ 95/100 ↔ 10*(a*n+b*r) ≤ 19*(r*n) := by
  have pr : (0:ℚ) < r := by exact_mod_cast hr
  have pn : (0:ℚ) < n := by exact_mod_cast hn
  field_simp
  norm_cast
  constructor <;> intro h <;> nlinarith

-- Integer ceiling for a positive number of special operations at an
-- inclusive percentage goal, distinct from a strict speedup test.
def cap (control known calls : ℕ) : Option ℕ :=
  if calls = 0 ∨ 95*control < 100*known then none
  else some ((95*control-100*known)/(100*calls))

theorem priced (control known calls price : ℕ) (cnt : 0 < calls) :
    (cap control known calls).any (price ≤ ·) = true ↔
    100*(known+calls*price) ≤ 95*control := by
  unfold cap
  simp only [Nat.ne_of_gt cnt,false_or]
  split
  · simp only [Option.any_none,Bool.false_eq_true,false_iff]
    rw [mul_add]
    omega
  · simp only [Option.any_some,decide_eq_true_eq]
    rw [Nat.le_div_iff_mul_le (by omega),mul_comm price, mul_add 100,← mul_assoc]
    omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts
