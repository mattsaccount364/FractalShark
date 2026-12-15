module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Solver
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Opportunities

open Schedule Cooperative

/-! Time estimates are conditional on the named launch and operation
prices. Unknown terms stay in the residual budget. Cumulative carry/poll
samples must never be added to measured elapsed time. -/

/-- A symmetric enclosure of the signed high product. If its endpoints
land in different quotient cells, recompute the exact product. This works
across zero, including cancellation in x²-y² and negative products. -/
def high (head radius unit : ℤ) : Option ℤ :=
  if (head-radius)/unit = (head+radius)/unit then some ((head-radius)/unit) else none

theorem high_repair {x head radius unit : ℤ} (hu : 0 < unit)
    (err : |x-head| ≤ radius) :
    (high head radius unit).getD (x/unit) = x/unit := by
  rw [abs_le] at err
  have lo := Int.ediv_le_ediv hu (show head-radius ≤ x by omega)
  have hi := Int.ediv_le_ediv hu (show x ≤ head+radius by omega)
  unfold high
  split <;> simp only [Option.getD_some,Option.getD_none]
  omega

theorem combine {x a y b r t : ℤ} (hx : |x-a| ≤ r) (hy : |y-b| ≤ t) :
    |(x-y)-(a-b)| ≤ r+t ∧ |(x+y)-(a+b)| ≤ r+t := by
  rw [abs_le] at hx hy
  constructor <;> rw [abs_le] <;> omega

-- Low columns omitted by a triangular schoolbook product. A column
-- may contain signed sums. M bounds the total number of digit products
-- per column across all terms (including the doubling in 2xy).
def lowColumns (b : ℤ) (c : ℕ → ℤ) : ℕ → ℤ
  | 0 => 0
  | n+1 => lowColumns b c n + c n*b^n

theorem tail_bound {b M : ℤ} (hb : 1 ≤ b) (c : ℕ → ℤ) (k : ℕ)
    (bound : ∀ i < k, |c i| ≤ M*(b-1)^2) :
    |lowColumns b c k| ≤ M*(b-1)*(b^k-1) := by
  induction k with
  | zero => simp [lowColumns]
  | succ k ih =>
    have nonneg : 0 ≤ b := by omega
    rw [lowColumns]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_of_nonneg (pow_nonneg nonneg k)]
    have earlier := ih (fun i h => bound i (by omega))
    have last := mul_le_mul_of_nonneg_right (bound k (by omega)) (pow_nonneg nonneg k)
    rw [pow_succ]
    linarith only [earlier,last]

-- A trace contains the exact x, not the proposed fast head. The doubled
-- radius gives a sufficient test uniform in every admissible fast head.
theorem trace_safe {x head r unit : ℤ} (hu : 0 < unit) (err : |x-head| ≤ r)
    (same : (x-2*r)/unit = (x+2*r)/unit) : high head r unit = some (x/unit) := by
  rw [abs_le] at err
  have a := Int.ediv_le_ediv hu (show x-2*r ≤ head-r by omega)
  have b := Int.ediv_le_ediv hu (show head+r ≤ x+2*r by omega)
  have c := Int.ediv_le_ediv hu (show head-r ≤ x by omega)
  have d := Int.ediv_le_ediv hu (show x ≤ head+r by omega)
  unfold high
  rw [ite_eq_left (by omega),show (head-r)/unit = x/unit by omega]

-- Only the high diagonals are evaluated in the fast branch. A full
-- replay charge includes gathering and normalization of all affected words.
open Portfolio (triangular)
theorem exact_triangle (n : ℕ) : triangular n = Products.triangle n := by
  rw [triangular,← Products.triangle_cost]; omega

theorem omitted (n cut : ℕ) (fit : cut ≤ n) :
    n*n-triangular cut + Products.triangle cut = n*n := by
  have h := Products.triangle_cost cut
  have h' := Nat.mul_le_mul fit fit
  have : cut ≤ cut*cut := by nlinarith
  rw [exact_triangle]
  rw [Nat.mul_add] at h
  omega

-- B20 and cyclic repair can be composed at the first rejected length.
-- Correct the aliased coefficients before a centered lift. The untouched
-- high tail is also needed by normalization. This is a *different* path
-- from the production B16 cyclic experiment.
def wrapped (n gap width length : ℕ) :=
  2*(rounds (32*n) width+rounds gap width)-1-length
theorem at_edge : wrapped 10241 0 20 32768 = 3 ∧
    triangular (wrapped 10241 0 20 32768) = 6 ∧
    wrapped 10241 75 20 32768 = 11 ∧ triangular 11 = 66 := by decide +kernel

/-- Every term of a complex output must pass a strict reconstruction
test. One failing channel makes the entire output a repair candidate. -/
def unambiguous (est : ℚ) (radius : ℚ) (near : ℤ) :=
  decide (radius < 1/2 ∧ |est-near| ≤ 1/2)

theorem accept_fft {est radius : ℚ} {near exactValue : ℤ}
    (ok : unambiguous est radius near = true) (h : |est-exactValue| ≤ radius) :
    near = exactValue := by
  obtain ⟨small,fit⟩ := of_decide_eq_true ok
  exact (Alternatives.recover_fft est exactValue near (h.trans_lt small) fit).symm

-- A byte diagonal has at most 4*n pairs. Each warp MMA can deliver
-- at most 16*8*32 byte products before regrouping equal-weight terms.
def mmaFloor (n channels : ℕ) := rounds (16*channels*n*n) 4096
def accumulatorGroups (n : ℕ) := rounds (4*n) 33025

theorem widen (n k : ℕ) : accumulatorGroups n ≤ k ↔ 4*n ≤ k*33025 :=
  rounds_le (by decide)

theorem mma_limit (n products calls : ℕ) :
    mmaFloor n products ≤ calls ↔ 16*products*n*n ≤ calls*4096 := rounds_le (by decide)

-- Pipelining the current carry and next plan may hide work up to the
-- shorter branch. The final drain and every failed prediction are charged.
def piped (steps chunks plan carry fixed replay : ℕ) :=
  steps*(max plan carry+fixed) + chunks*min plan carry + replay

theorem pipeline {steps chunks : ℕ} (fit : chunks ≤ steps)
    (plan carry fixed replay : ℕ) :
    piped steps chunks plan carry fixed replay < steps*(plan+carry+fixed) ↔
    replay < (steps-chunks)*min plan carry := by
  unfold piped
  rw [Nat.sub_mul,Nat.mul_add steps (max _ _) fixed,Nat.mul_add steps (plan+carry) fixed]
  have eq := congrArg (steps * ·) (show max plan carry+min plan carry = plan+carry by omega)
  rw [Nat.mul_add] at eq
  have := Nat.mul_le_mul_right (min plan carry) fit
  omega

-- Per cooperative chunk, in femtoseconds. The old kernel timing is an
-- upper budget for a replacement, not a decomposition into stage prices.
structure Quote where
  base : ℕ
  fixed : ℕ
  events : ℕ
  unknown : ℕ
  deriving Repr, Inhabited

def Quote.limit (q : Quote) (event : ℕ) : Option ℕ :=
  let paid := q.fixed+q.events*event
  if paid < q.base && 0 < q.unknown then some ((q.base-paid-1)/q.unknown) else none

theorem cap (q : Quote) (event price : ℕ) (count : 0 < q.unknown) :
    q.fixed+q.events*event+q.unknown*price < q.base ↔
    ∃ bound, q.limit event = some bound ∧ price ≤ bound := by
  rw [Portfolio.threshold count]
  by_cases h : q.fixed+q.events*event < q.base <;> simp [Quote.limit,h,count]

/-- Uncertain calibrated prices are compared at opposite endpoints. No
basis-point speedup is inferred from a comparison of operation counts. -/
theorem robust_cap (q : Quote) {event cost : ℕ}
    (sync : event ≤ syncHigh) (fit : q.fixed+q.events*syncHigh+q.unknown*cost < q.base) :
    q.fixed+q.events*event+q.unknown*cost < q.base := by
  have := Nat.mul_le_mul_left q.events sync
  omega

-- Earlier certification reuses no unverified information. If the early
-- disk fails, the next pass and the new scan must both be charged.
theorem early (paid saved verify failed : ℕ) :
    paid+verify+failed < paid+saved+verify ↔ failed < saved := by omega

-- Equal weights after normalization. Both sides must have completed the
-- required rendering publication and independent root verification first.
def score (render solver r₀ s₀ : ℕ) := render*s₀+solver*r₀
theorem equal_weight (r s a b : ℕ) (ha : 0 < a) (hb : 0 < b) :
    score r s a b < score a b a b ↔ (r:ℚ)/a+(s:ℚ)/b < 2 := by
  have aa : (0:ℚ) < a := by exact_mod_cast ha
  have bb : (0:ℚ) < b := by exact_mod_cast hb
  rw [div_add_div _ _ aa.ne' bb.ne',div_lt_iff₀ (by positivity)]
  unfold score
  rw [Nat.mul_comm b a,← two_mul,Nat.mul_comm s a]
  exact_mod_cast Iff.rfl

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Opportunities
