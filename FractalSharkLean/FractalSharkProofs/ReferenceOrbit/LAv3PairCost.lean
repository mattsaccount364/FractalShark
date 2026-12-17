module
public import FractalSharkProofs.ReferenceOrbit.LAv3PairScreen
public import FractalSharkProofs.ReferenceOrbit.LAv3PairArithmetic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Charge warp issues, table traffic and tails separately. Dimensions
are disjoint accounting terms; one may price a term at zero if measured
with another term. A measured instruction count alone is not time. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairCost

structure Work where
  rows : ℕ
  groups : ℕ
  unique : ℕ
  scalar : ℕ
  warpSteps : ℕ
  packets : ℕ
  hits : ℕ
  deriving Repr

def Work.valid (a : Work) : Prop :=
  a.groups ≤ a.rows ∧ a.rows ≤ 32*a.groups ∧ a.unique ≤ a.rows ∧
  a.warpSteps ≤ a.scalar ∧ a.scalar ≤ 32*a.warpSteps ∧ a.hits ≤ a.packets ∧
  a.warpSteps ≤ a.packets ∧ a.packets ≤ a.scalar

structure Prices where
  fixed : ℕ
  transform : ℕ
  row : ℕ
  fetch : ℕ
  step : ℕ
  decision : ℕ
  check : ℕ
  extra : ℕ

def common (p : Prices) (w : Work) :=
  p.fixed+p.transform+w.groups*p.row+w.unique*p.fetch+w.warpSteps*p.step

def original (p : Prices) (w : Work) := common p w + w.packets*p.decision
def guarded (p : Prices) (w : Work) :=
  common p w + w.packets*p.check + (w.packets-w.hits)*p.decision + p.extra

/-- All unskipped lanes may still issue the full path. Count a saving
only if the whole active mask passes. Extra covers any occupancy loss. -/
theorem screen_price (p : Prices) (w : Work) (h : w.valid) :
    guarded p w + w.hits*p.decision = original p w + w.packets*p.check + p.extra := by
  have hit := h.2.2.2.2.2.1
  unfold original guarded
  rw [Nat.sub_mul]
  have := Nat.mul_le_mul_right p.decision hit
  omega

theorem screen_wins (p : Prices) (w : Work) (h : w.valid) :
    guarded p w < original p w ↔ w.packets*p.check + p.extra < w.hits*p.decision := by
  have := screen_price p w h
  omega

theorem minimum_hits (p : Prices) (w : Work) (h : w.valid) (pos : 0 < p.decision) :
    guarded p w < original p w ↔
      (w.packets*p.check + p.extra)/p.decision + 1 ≤ w.hits := by
  rw [screen_wins p w h, ← Nat.div_lt_iff_lt_mul pos]
  rfl

/-- For two builders a candidate must also recover the existing native
deficit. This formula permits either version to be faster initially. -/
theorem beats_other (p : Prices) (w : Work) (h : w.valid) (other : ℕ) :
    guarded p w < other ↔
      original p w + w.packets*p.check + p.extra < other + w.hits*p.decision := by
  have := screen_price p w h
  omega

/-- Explicit adverse-case test for uncertainty in cost per mixed group,
skipped group, fixed cost and any preexisting native deficit. -/
theorem robust (p : Prices) (w : Work) (h : w.valid) (other d c r b : ℕ)
    (hd : d ≤ p.decision) (hc : p.check ≤ c) (hr : p.extra ≤ r)
    (deficit : original p w ≤ other+b) (enough : b+w.packets*c+r < w.hits*d) :
    guarded p w < other := by
  rw [beats_other p w h]
  have := Nat.mul_le_mul_left w.hits hd
  have := Nat.mul_le_mul_left w.packets hc
  omega

/-- Whole-period skip. The successful probe leaves only the residue,
including zero. All counts here are AT returns within one live group. -/
def skipped (remaining period : ℕ) := remaining - remaining%period

theorem periods (n p : ℕ) (pos : 0 < p) :
    skipped n p = (n/p)*p ∧ skipped n p + n%p = n ∧ n%p < p := by
  have h := Nat.mod_add_div n p
  rw [Nat.mul_comm p] at h
  unfold skipped
  exact ⟨by omega,by omega,Nat.mod_lt n pos⟩

theorem cycle_wins (n p probes step test fixed : ℕ) (pos : 0 < p) :
    (n%p)*step + probes*test + fixed < n*step ↔
      probes*test + fixed < (n/p)*p*step := by
  have h := congrArg (fun x => x * step) (periods n p pos).2.1
  rw [Nat.add_mul,(periods n p pos).1] at h
  omega

/-- A quartet removes an additive linear drift within the block.
The median across blocks remains an empirical summary. -/
theorem balanced (a b start drift : ℤ) :
    ((b+start+drift)+(b+start+2*drift)) - ((a+start)+(a+start+3*drift)) = 2*(b-a) := by
  ring

/-- The table and traversal effects are observable with a crossed
experiment. The residual tests their interaction without assuming zero. -/
theorem crossed (aa ab ba bb : ℤ) :
    (bb-aa = (ba-aa)+(bb-ba)) ∧ ((bb-ba)-(ab-aa) = (bb-ab)-(ba-aa)) := by
  constructor <;> ring

/-- A native v3 tail can cost more despite fewer row packets. Here all
other prices and packet underfill are accounted for by `extra`. -/
theorem fewer_rows (r₂ r₃ s₂ s₃ row scalar extra : ℕ)
    (fewer : r₃ ≤ r₂) (longer : s₂ ≤ s₃) :
    r₂*row+s₂*scalar < r₃*row+s₃*scalar+extra ↔
      (r₂-r₃)*row < (s₃-s₂)*scalar+extra := by
  rw [Nat.sub_mul,Nat.sub_mul]
  have := Nat.mul_le_mul_right row fewer
  have := Nat.mul_le_mul_right scalar longer
  omega


/-- Calibrate two aggregate prices using independent transform-disabled
controls. Each numerator is in elapsed nanoseconds. The fitted fixed
time, if any, must be subtracted before entering these equations. -/
structure Observation where
  rows : ℚ
  steps : ℚ
  elapsed : ℚ

def det (x y : Observation) := x.rows*y.steps - y.rows*x.steps

def fit (x y : Observation) : ℚ × ℚ :=
  ((x.elapsed*y.steps-y.elapsed*x.steps)/det x y,
   (x.rows*y.elapsed-y.rows*x.elapsed)/det x y)

def predict (a : ℚ × ℚ) (z : Observation) := a.1*z.rows+a.2*z.steps

theorem calibration (x y : Observation) (h : det x y ≠ 0) :
    predict (fit x y) x = x.elapsed ∧ predict (fit x y) y = y.elapsed := by
  unfold predict fit
  dsimp only
  constructor <;> field_simp <;> unfold det <;> ring

/-- Leave a residual per held-out observation. The sign of a predicted
difference is certified only with a supplied bound on both residuals. -/
theorem transfer (p : ℚ × ℚ) (x y : Observation) (e f : ℚ)
    (hx : |x.elapsed-predict p x| ≤ e) (hy : |y.elapsed-predict p y| ≤ f)
    (gap : predict p x+e+f < predict p y) : x.elapsed < y.elapsed := by
  linarith only [(abs_le.mp hx).2,(abs_le.mp hy).1,gap]


/-- Throughput and a serial lane give distinct lower bounds on elapsed
time. Here a group count and a longest-lane duration have both already
been converted to the same units. The maximum is a model, not a claim
that a GPU schedule attains both bounds simultaneously. -/
def bottleneck (bulk serial : ℕ) := max bulk serial

theorem long_lane (bulk serial saved extra : ℕ) (h : bulk ≤ serial) :
    serial ≤ bottleneck (bulk-saved+extra) serial ∧
    bottleneck bulk serial = serial := ⟨le_max_right ..,max_eq_right h⟩

theorem critical_wins (bulk serial newBulk newSerial : ℕ) :
    bottleneck newBulk newSerial < bottleneck bulk serial ↔
      newBulk < bottleneck bulk serial ∧ newSerial < bottleneck bulk serial := max_lt_iff

/-- A speed change after disabling the transform includes a change in
the state passed to the downstream computation. The measured time
difference is a transform price only when the downstream costs agree. -/
theorem handoff (transform resumed restarted : ℤ) :
    (transform+resumed)-restarted = transform ↔ resumed = restarted := by omega

end FractalSharkProofs.ReferenceOrbit.LAv3.PairCost
