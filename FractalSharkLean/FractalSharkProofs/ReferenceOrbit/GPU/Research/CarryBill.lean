module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnCost
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.WideCarry
import Mathlib.Tactic.Ring

/-! Charge the wider carry separately from the input operand visits
and 96-bit dot-product reduction. Preserve gross prices and the same
resident grid. No probabilistic carry shortcuts are assumed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryBill
open CutBudget

-- n includes signs and aligned operands. pad covers any extra product
-- shift or longer addend. The extra pair includes the high carry.
def pairs (n pad : ℕ) := n+pad/64+2

theorem cover (n pad : ℕ) :
    64*n+pad+64 < 64*pairs n pad ∧ 64*pairs n pad ≤ 64*n+pad+128 := by
  unfold pairs
  omega

-- A power-of-two prefix tree on pairs. Each additional 512-way tier
-- pays a global summary and return edge beyond the existing fences.
def levels (p : ℕ) := if p ≤ 1 then 0 else (p-1).log2+1

theorem depth {p : ℕ} (h : 1 < p) :
    2^(levels p-1) < p ∧ p ≤ 2^levels p := by
  rw [levels,ite_eq_right (by omega)]
  have lo := Nat.log2_self_le (show p-1 ≠ 0 by omega)
  have hi := Nat.lt_log2_self (n := p-1)
  simp only [Nat.add_sub_cancel]
  omega

def tiers (p : ℕ) := (levels p-1)/9

theorem joins (p : ℕ) :
    levels p ≤ 9*(tiers p+1) ∧ (0 < tiers p ↔ 9 < levels p) := by
  unfold tiers
  omega

-- One 64-bit output and one 64-bit threshold, or a sentinel. Model
-- four word visits per summary edge plus the two words read and
-- emitted, four words of metadata, and one extra terminal sign pair.
-- Endpoint workers share waves only in the optimistic case. The
-- middle and stress cases explicitly serialize the two interval passes.
def streams (nr : Bool) := if nr then 4 else 2

def bill (r : Rates) (nr guard : Bool) (n pad : ℕ) : ℕ :=
  let count := pairs n pad
  let both := guard && r.visits == 1
  let cells := count*streams nr*(if both then 2 else 1)
  let wave := rounds cells (r.blocks*r.threads)
  let passes := if guard && !both then 2 else 1
  let transfers := 4*levels count + 8
  passes*(wave*transfers*r.p.visit + 2*tiers count*r.p.join)

-- At fixed width there is no free second endpoint. This is an issue
-- model only. The comparison with a measured fixed-width convolution
-- requires an explicit observation of actual occupancy and bank stalls.
theorem two_pass (r : Rates) (nr : Bool) (n pad : ℕ) (serial : r.visits ≠ 1) :
    bill r nr true n pad = 2*bill r nr false n pad := by
  simp [bill,serial]

-- Reading a field of at most 32 discarded bits costs two adjacent
-- reads, alignment and a predicate. One, two, or four visits per
-- operation describe the same contention scenarios as the input work.
-- The sign and highest bit are already required to normalize the result.
def field (r : Rates) := 4*r.visits*r.p.visit

def endpoint (r : Rates) (nr single : Bool) (n pad : ℕ) :=
  if single then bill r nr false n pad + field r else bill r nr true n pad

theorem serial_gain (r : Rates) (nr : Bool) (n pad extra replay : ℕ)
    (serial : r.visits ≠ 1) :
    endpoint r nr true n pad + extra*replay < endpoint r nr false n pad ↔
      field r + extra*replay < bill r nr false n pad := by
  simp only [endpoint,ite_true,Bool.false_eq_true,ite_false,two_pass r nr n pad serial]
  omega

-- With two concurrent streams the field can only help if removing
-- the high endpoints removes a wave. A branch with equal waves pays
-- the field work even if no extra step needs repair.
theorem concurrent (r : Rates) (nr : Bool) (n pad : ℕ) (parallel : r.visits = 1)
    (same : rounds (pairs n pad * streams nr * 2) (r.blocks*r.threads) =
      rounds (pairs n pad * streams nr) (r.blocks*r.threads)) :
    endpoint r nr true n pad = endpoint r nr false n pad + field r := by
  simp [endpoint,bill,parallel,same]

-- The largest permissible price for extra word visits after synchronization,
-- dot products and all non-displaced solver time have been charged.
theorem limit {fixed probes total top : ℕ}
    (q : CompletionCosts.ceiling (95*total/100) fixed probes = some top) (cost : ℕ) :
    100*(fixed+probes*cost) ≤ 95*total ↔ cost ≤ top := by
  rw [← CompletionCosts.quoted q cost,Nat.le_div_iff_mul_le (by decide),Nat.mul_comm _ 100]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryBill
