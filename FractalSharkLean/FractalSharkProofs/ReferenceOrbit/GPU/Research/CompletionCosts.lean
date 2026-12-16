module

public import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Compare completed results. A price is a non-overlapping cost in the
same units as the input trace. All unattested marginal prices remain
variables. Work measured inside an elapsed time cannot be added to it. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts

-- The prefix includes all unchanged costs. A failed experiment resumes
-- the original suffix and original verifier, even after a near miss.
structure Attempt where
  shared : ℕ
  suffix : ℕ
  originalCheck : ℕ
  count : ℕ
  overhead : ℕ
  accepted : Bool
  deriving Repr

def Attempt.base (a : Attempt) := a.shared + (a.suffix+a.originalCheck)
def Attempt.saved (a : Attempt) := if a.accepted then a.suffix+a.originalCheck else 0
def Attempt.time (a : Attempt) (price : ℕ) :=
  a.shared + (if a.accepted then 0 else a.suffix+a.originalCheck) +
  a.overhead + a.count*price

theorem balance (a : Attempt) (price : ℕ) :
    a.time price + a.saved = a.base + a.overhead + a.count*price := by
  unfold Attempt.time Attempt.saved Attempt.base
  split <;> omega

theorem breakEven (a : Attempt) (price : ℕ) :
    a.time price < a.base ↔ a.overhead + a.count*price < a.saved := by
  have := balance a price
  omega

theorem fallback (a : Attempt) (price : ℕ) (miss : a.accepted = false) :
    a.time price = a.base + a.overhead + a.count*price := by
  simpa [Attempt.saved,miss] using balance a price

-- Greatest price satisfying a closed deadline, including exact ties.
-- An impossible fixed cost and zero exposure are both non-quotes. A real
-- zero price at the deadline remains distinguishable from either case.
def ceiling (deadline fixed count : ℕ) : Option ℕ :=
  if fixed ≤ deadline ∧ 0 < count then some ((deadline-fixed)/count) else none

theorem quoted {deadline fixed count top : ℕ} (h : ceiling deadline fixed count = some top)
    (price : ℕ) : fixed + count*price ≤ deadline ↔ price ≤ top := by
  unfold ceiling at h
  split at h
  · rename_i ok
    cases h
    rw [Nat.le_div_iff_mul_le ok.2, Nat.mul_comm price]
    omega
  · contradiction

theorem impossible {deadline fixed count : ℕ} (n : 0 < count)
    (h : ceiling deadline fixed count = none) (price : ℕ) :
    deadline < fixed + count*price := by
  simp [ceiling,n] at h
  omega

theorem meets {a : Attempt} {deadline top : ℕ}
    (h : ceiling deadline (a.time 0) a.count = some top) (price : ℕ) :
    a.time price ≤ deadline ↔ price ≤ top := by
  rw [← quoted h price]
  simp [Attempt.time]

-- Half weight for a published orbit, half for a fully verified root.
-- Compare fractions of their own native baselines before averaging.
structure Pair where
  render : ℕ
  solve : ℕ
  deriving Repr

def numerator (base trial : Pair) := trial.render*base.solve + trial.solve*base.render
def denominator (base : Pair) := 2*base.render*base.solve

theorem equalWeight (b t : Pair) (hr : 0 < b.render) (hs : 0 < b.solve) :
    (numerator b t : ℚ)/denominator b =
      ((t.render : ℚ)/b.render + (t.solve : ℚ)/b.solve)/2 := by
  unfold numerator denominator
  push_cast
  have : (b.render : ℚ) ≠ 0 := by exact_mod_cast hr.ne'
  have : (b.solve : ℚ) ≠ 0 := by exact_mod_cast hs.ne'
  field_simp

-- Robust over the full price box, including a simultaneous expensive
-- synchronization and a low measured incumbent. No independence needed.
theorem robust (b low hi t : Pair) (br : low.render ≤ b.render) (bs : low.solve ≤ b.solve)
    (tr : t.render ≤ hi.render) (ts : t.solve ≤ hi.solve)
    (lr : 0 < low.render) (ls : 0 < low.solve) :
    (numerator b t : ℚ)/denominator b ≤ (numerator low hi : ℚ)/denominator low := by
  rw [equalWeight b t (lr.trans_le br) (ls.trans_le bs), equalWeight low hi lr ls]
  apply div_le_div_of_nonneg_right _ (by decide)
  apply add_le_add
  · exact div_le_div₀ (by positivity) (by exact_mod_cast tr)
      (by exact_mod_cast lr) (by exact_mod_cast br)
  · exact div_le_div₀ (by positivity) (by exact_mod_cast ts)
      (by exact_mod_cast ls) (by exact_mod_cast bs)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
