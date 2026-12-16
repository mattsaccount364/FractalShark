module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! One launch. Common overhead is retained on the two sides, and every
attempt incurs its trial, including those repaired by a full replay. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierCosts

-- Each transform has m binary subtransforms and 2^s short odd transforms.
-- Direct short DFTs charge one term per input-output pair including unity.
def binary (m s streams : ℕ) := streams*m*Schedule.pairs s
def oddTerms (m s streams : ℕ) := streams*2^s*(m*m)

theorem counts (m s t : ℕ) :
    2*binary m s t = t*(m*2^s)*s ∧ oddTerms m s t = t*(m*2^s)*m := by
  constructor
  · calc
      _ = t*m*(2*Schedule.pairs s) := by unfold binary; ring
      _ = _ := by rw [Schedule.pairs_cost]; ring
  · unfold oddTerms
    ring

-- Direct odd terms, buffer transposes, metadata, recovery and excess
-- skew all draw from the same budget. Keep operation prices separate
-- from clocks and do not double count stall samples.
def tested (total saved count fee failed replay setup : ℕ) :=
  (DecisionCosts.cap total (total-saved+failed*replay+setup) count).any (fee ≤ ·)

theorem admissible (total saved count fee failed replay setup : ℕ) (fit : saved ≤ total)
    (used : 0 < count) :
    tested total saved count fee failed replay setup = true ↔
    5*total+100*(count*fee+failed*replay+setup) ≤ 100*saved := by
  rw [tested,DecisionCosts.priced _ _ _ _ used]
  omega

-- A robust price must work for each archived run, including the one
-- with the least slack. No price can be transferred between workloads.
structure Run where
  total : ℕ
  known : ℕ
  calls : ℕ
  deriving Repr

def permits (r : Run) (p : ℕ) := (DecisionCosts.cap r.total r.known r.calls).any (p ≤ ·)

theorem allRuns (rs : List Run) (p : ℕ) (live : ∀ r ∈ rs, 0 < r.calls) :
    rs.all (fun r => permits r p) = true ↔
    ∀ r ∈ rs, 100*(r.known+r.calls*p) ≤ 95*r.total := by
  rw [List.all_eq_true]
  exact forall_congr' fun r => forall_congr' fun hr => DecisionCosts.priced _ _ _ _ (live r hr)

-- Reuse over consecutive frames. The first frame builds and uploads.
-- Each invalidation includes a rebuild, even when many pixels are reused.
theorem cache (hits misses table lookup pixels : ℕ) :
    100*(misses*table+(hits+misses)*(lookup+pixels)) ≤ 95*((hits+misses)*(table+pixels)) ↔
      (hits+misses)*(5*(table+pixels)+100*lookup) ≤ 100*hits*table := by
  constructor <;> intro h <;> nlinarith

-- At 5% equal-weight improvement, a change isolated to rendering has
-- to save 10% on that track. Newton-only changes obey the symmetric rule.
theorem oneTrack (r a n : ℕ) (hn : 0 < n) :
    10*(a*n+n*r) ≤ 19*(r*n) ↔ 10*a ≤ 9*r := by
  rw [mul_comm n r, mul_add,← mul_assoc 10,← mul_assoc 10,← mul_assoc 19,
      ← add_mul, Nat.mul_le_mul_right_iff hn]
  omega

-- Pay for a measured render ratio a/r with an independent Newton saving
-- of p basis points. Round the required saving up, even for a one-tick
-- deficit. A requirement above 10000 has no feasible Newton-only offset.
def requiredNewtonBP (r a : ℕ) := (10000*a+r-1)/r - 9000

private theorem jointScaled (r a p scale keep : ℕ) (hr : 0 < r) (hp : p ≤ scale) :
    (scale*a+r-1)/r - keep ≤ p ↔ scale*a + (scale-p)*r ≤ (scale+keep)*r := by
  rw [Nat.sub_le_iff_le_add, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hr,
      Nat.succ_mul, Nat.add_mul, Nat.add_mul, Nat.sub_mul]
  have := Nat.mul_le_mul_right r hp
  omega

theorem jointBudget (r a p : ℕ) (hr : 0 < r) (hp : p ≤ 10000) :
    requiredNewtonBP r a ≤ p ↔ 10000*a + (10000-p)*r ≤ 19000*r := by
  exact jointScaled r a p 10000 9000 hr hp

-- For a small speculative correction, even perfectly overlapping the
-- two independent jobs cannot hide the shared certificate or the join.
theorem overlap (total shared left right join : ℕ) :
    100*(shared+max left right+join) ≤ 95*total ↔
      100*(shared+left+join) ≤ 95*total ∧ 100*(shared+right+join) ≤ 95*total := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierCosts
