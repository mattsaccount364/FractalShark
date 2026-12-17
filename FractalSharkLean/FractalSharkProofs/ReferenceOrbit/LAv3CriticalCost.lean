module
public import FractalSharkProofs.ReferenceOrbit.LAv3PairCost
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! The raster need not be throughput limited. Debit aggregate work
and a dependent chain over a common time axis, then keep an explicit
residual. An isolated chain is evidence for that model, not an
unconditional lower bound on concurrently running device code. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.CriticalCost
open PairCost

/-- If a particular candidate can shorten either source of work, compare
both against the *same* previous bottleneck. Here all charges are time. -/
def frame (orbit build upload fixed bulk serial : ℚ) :=
  orbit + build + upload + fixed + max bulk serial

theorem wins {o b u f a s b' u' f' a' s' : ℚ} :
    frame o b' u' f' a' s' < frame o b u f a s ↔
      a' < max a s+(b-b')+(u-u')+(f-f') ∧
      s' < max a s+(b-b')+(u-u')+(f-f') := by
  unfold frame
  rw [← max_lt_iff]
  constructor <;> intro h <;> linarith only [h]

/-- Even eliminating the builder entirely cannot attain the target
if its share is too small. Reused tables amortize only the one-off work. -/
theorem ceiling (orbit build upload pixels replacement : ℚ) (n : ℕ)
    (valid : 0 ≤ replacement)
    (thin : 20*build < orbit + build + upload + n*pixels) :
    95*(orbit + build + upload + n*pixels) <
      100*(orbit + replacement + upload + n*pixels) := by linarith

theorem amortize (extra saved : ℚ) (frames : ℕ) (pos : 0 < saved) :
    extra < frames*saved ↔ extra/saved < frames := (div_lt_iff₀ pos).symm

/-- Derive the possible saving from two submodels and a separate
charge for unmodeled costs. No independence or cancellation is assumed. -/
theorem residual {a b s t p q e f : ℚ}
    (left : |p-max a s| ≤ e) (right : |q-max b t| ≤ f) :
    |(p-q)-(max a s-max b t)| ≤ e+f := by
  obtain ⟨x,y⟩ := abs_le.mp left
  obtain ⟨z,w⟩ := abs_le.mp right
  exact abs_le.mpr ⟨by linarith,by linarith⟩

theorem bound {a b s t e : ℚ} (x : |a-b| ≤ e) (y : |s-t| ≤ e) :
    |max a s-max b t| ≤ e := by
  obtain ⟨x₁,x₂⟩ := abs_le.mp x
  obtain ⟨y₁,y₂⟩ := abs_le.mp y
  have lo : max b t ≤ max a s+e :=
    max_le (by linarith [le_max_left a s]) (by linarith [le_max_right a s])
  have hi : max a s ≤ max b t+e :=
    max_le (by linarith [le_max_left b t]) (by linarith [le_max_right b t])
  exact abs_le.mpr ⟨by linarith only [lo],by linarith only [hi]⟩

/-- Aggregate packet effects can have the wrong sign as a cost model.
Use rows = unanimous hits and steps = probes for these observations.
A positive probe coefficient in the fitted savings equation implies
a *negative* price for checking. No nonnegative price can fit both. -/
theorem impossible (x y : Observation) (nonsingular : 0 < det x y)
    (wrong : 0 < x.rows*y.elapsed-y.rows*x.elapsed) (credit fee : ℚ)
    (valid : 0 ≤ fee)
    (one : x.elapsed = credit*x.rows-fee*x.steps)
    (two : y.elapsed = credit*y.rows-fee*y.steps) : False := by
  rw [one,two] at wrong
  have h := mul_nonneg valid nonsingular.le
  unfold det at h
  linarith only [wrong,h]

/-- Minimal uniform absolute residual for *any* physically admissible fit.
The denominator is the sum of the two hit counts. The fee-free fit at
the pooled price attains equality, with opposite residual signs. -/
theorem errorFloor (x y : Observation) (nonsingular : 0 < det x y)
    (nx : 0 ≤ x.rows) (ny : 0 ≤ y.rows)
    (credit fee e : ℚ) (valid : 0 ≤ fee)
    (one : |x.elapsed - (credit*x.rows-fee*x.steps)| ≤ e)
    (two : |y.elapsed - (credit*y.rows-fee*y.steps)| ≤ e) :
    x.rows*y.elapsed-y.rows*x.elapsed ≤ e*(x.rows+y.rows) := by
  have h := mul_nonneg valid nonsingular.le
  have h₁ := mul_le_mul_of_nonneg_left (abs_le.mp one).1 ny
  have h₂ := mul_le_mul_of_nonneg_left (abs_le.mp two).2 nx
  unfold det at h
  linarith only [h,h₁,h₂]

def pooled (x y : Observation) := (x.elapsed+y.elapsed)/(x.rows+y.rows)

theorem minimax (x y : Observation) (pos : 0 < x.rows+y.rows)
    (wrong : 0 < x.rows*y.elapsed-y.rows*x.elapsed) :
    let e := (x.rows*y.elapsed-y.rows*x.elapsed)/(x.rows+y.rows)
    |x.elapsed-pooled x y*x.rows| = e ∧ |y.elapsed-pooled x y*y.rows| = e := by
  intro e
  have h : 0 < e := div_pos wrong pos
  have one : x.elapsed-pooled x y*x.rows = -e := by
    unfold pooled e
    field_simp
    ring
  have two : y.elapsed-pooled x y*y.rows = e := by
    unfold pooled e
    field_simp
    ring
  rw [one,two,abs_neg,abs_of_pos h]
  exact ⟨rfl,rfl⟩

/-- A single occupancy-independent transfer coefficient is an extra
hypothesis. In particular a measured isolated chain cannot be charged
in full as additional time on top of aggregate throughput. -/
theorem overlap (bulk serial : ℚ) :
    bulk+serial - max bulk serial = min bulk serial := by
  rcases le_total bulk serial with h|h
  · rw [min_eq_left h,max_eq_right h]; ring
  · rw [min_eq_right h,max_eq_left h]; ring

end FractalSharkProofs.ReferenceOrbit.LAv3.CriticalCost
