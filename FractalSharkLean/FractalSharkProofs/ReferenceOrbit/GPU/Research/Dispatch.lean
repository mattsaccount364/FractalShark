module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Opportunities
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Wide
import Mathlib.Tactic.Ring

/-! Runtime plan selection within the common rendering policy. Lengths are
coefficients, L is an active count of 32-bit limbs, and 2^j is the minimum
prepared transform. Status, exponent alignment, valid table slots and
carry capacity still have to pass the real planner. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
open Schedule

def support (l : ℕ) := 2 * rounds (32*l) 20 - 1
def trial (l m : ℕ) : Bool := Portfolio.eligible l m && decide (support l ≤ m)

/-- The next prepared length is already too long. No alignment which
increases coefficient support can make a rejected trial profitable. -/
theorem only_minimum {l j k : ℕ} (size : 2*l ≤ 2^j) (prepared : j ≤ k)
    (wins : Portfolio.eligible l (2^k) = true) : k = j := by
  have h := (of_decide_eq_true wins).2.2
  by_contra ne
  have e := Nat.pow_le_pow_right (by decide : 0 < 2) (show j+1 ≤ k by omega)
  rw [pow_succ] at e
  omega

theorem admissible_iff {l j : ℕ} (size : 2*l ≤ 2^j) :
    trial l (2^j) = true ↔
    ∃ k, j ≤ k ∧ support l ≤ 2^k ∧ Portfolio.eligible l (2^k) = true := by
  simp only [trial, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · exact fun ⟨w,f⟩ => ⟨j,le_rfl,f,w⟩
  · rintro ⟨k,h,f,w⟩
    obtain rfl := only_minimum size h w
    exact ⟨w,f⟩

/-- Exact unshifted interval. Every supported bucket S has minimum 2S.
The last admissible limb can still fail after a one-bit shift. -/
theorem band (l s : ℕ) (lo : s < 2*l) :
    trial l (2*s) = true ↔ 512 < s ∧ s ≤ 262144 ∧ 8*l ≤ 5*s := by
  simp only [trial, Portfolio.eligible, Bool.and_eq_true, decide_eq_true_eq]
  unfold support rounds Protocol.ceilDiv
  omega

/-- The planner's signed-lift cap remains in force on every bucket. -/
theorem lift {s l : ℕ} (ok : trial l (2^s) = true) :
    Products.admissible 20 (2^s) = true := by
  simp only [trial, Portfolio.eligible, Bool.and_eq_true, decide_eq_true_eq] at ok
  have h := ok.1.2.1
  apply Wide.eligible
  by_contra! hs
  have := Nat.pow_le_pow_right (by decide : 0 < 2) (show 20 ≤ s by omega)
  omega

-- CUDA counts rows per grid wave. The original Lean formula first divides
-- into tiles, then takes the ceiling again. These are the same count.
theorem waves (n t b : ℕ) (ht : 0 < t) (hb : 0 < b) :
    rounds n (b*t) = rounds (rounds n t) b := by
  apply le_antisymm
  · rw [rounds_le (Nat.mul_pos hb ht), ← Nat.mul_assoc, ← rounds_le ht, ← rounds_le hb]
  · rw [rounds_le hb, rounds_le ht, Nat.mul_assoc, ← rounds_le (Nat.mul_pos hb ht)]

def passes (a b : ℕ) := a+b+a
def chosen (a b : ℕ) := if b < a then passes b a else passes a b

theorem reverse_iff (a b : ℕ) : passes b a < passes a b ↔ b < a := by
  unfold passes
  omega

theorem optimum (a b : ℕ) : chosen a b = min (passes a b) (passes b a) := by
  unfold chosen passes
  split <;> omega

theorem cache_tie (a b : ℕ) (x : 0 < a) (y : 0 < b) (fit : a ≤ 1 ∧ b ≤ 1) :
    ¬ b < a := by omega

theorem shape (k : ℕ) : 2^(k+1) * 2^k = (2:ℕ)^(2*k+1) := by
  rw [← pow_add, show k+1+k = 2*k+1 by omega]

/-- A different tile may have a different per-wave price. A waves-only
choice saves elapsed time only if the additional overhead fits. -/
theorem tile_budget (a b price extra : ℕ) (win : b < a) :
    chosen a b * price + extra < passes a b * price ↔ extra < (a-b)*price := by
  simp only [chosen, ite_eq_left win, passes, Nat.add_mul, Nat.sub_mul]
  omega

-- For signed truncation, certify a *normalized* common binade and a
-- unique mantissa. The caller chooses a power-of-two unit and an exponent
-- for that binade. An ambiguous sign, carry across a binade or nonunique
-- mantissa requires exact repair. Zero has its own canonical representation.
def cell (unit lower : ℕ) (guess radius : ℤ) : Option ℤ :=
  let a := guess-radius
  let b := guess+radius
  let low := (lower*unit : ℕ)
  if a = 0 ∧ b = 0 then some 0
  else if (low : ℤ) ≤ a ∧ b < 2*low then Opportunities.high guess radius unit
  else if (low : ℤ) ≤ -b ∧ -a < 2*low then
    (Opportunities.high (-guess) radius unit).map Neg.neg
  else none

def chop (x u : ℤ) := if x < 0 then -((-x)/u) else x/u

theorem normalized {x z r : ℤ} {u h : ℕ} (hu : 0 < u) (hh : 0 < h)
    (err : |x-z| ≤ r) :
    (cell u h z r).getD (chop x u) = chop x u := by
  have pos : (0 : ℤ) < u := by omega
  have lb : (0 : ℤ) < ↑(h*u) := by exact_mod_cast Nat.mul_pos hh hu
  have e := abs_le.mp err
  unfold cell
  dsimp only
  split
  · have : x = 0 := by omega
    simp [this,chop]
  split
  · rw [chop, ite_eq_right (by omega : ¬ x < 0)]
    exact Opportunities.high_repair pos err
  split
  · rw [chop, ite_eq_left (by omega : x < 0)]
    have neg : |-x - -z| ≤ r := by rw [abs_le]; omega
    have eq := Opportunities.high_repair pos neg
    cases a : Opportunities.high (-z) r u <;> simp [a] at eq ⊢
    exact eq
  · rfl

/-- Pointwise repaired transitions preserve all finite prefixes, including
branch and checkpoint state when these are included in the state type. -/
theorem trajectory {α : Type} (full fast : α → α) (same : ∀ z, fast z = full z)
    (n : ℕ) (start : α) : (fast^[n]) start = (full^[n]) start := by
  rw [funext same]

-- A whole batch must pay for all actual repairs, including interrupted
-- passes. Equality is deliberately classified as a tie.
theorem repair_limit {n head base repairs replay : ℕ} (cheap : head ≤ base)
    (paid : 0 < replay) :
    n*head + repairs*replay < n*base ↔ repairs < (n*(base-head)+replay-1)/replay := by
  have := Nat.mul_le_mul_left n cheap
  rw [Nat.lt_div_iff_mul_lt paid, Nat.mul_sub]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
