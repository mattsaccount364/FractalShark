module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Certified
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Architectures
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The experimental adaptive predictor consumes exponents, never a proof of convergence.
A checkpoint covers one phase of one request. The independent root test is
shared by all proposal generators, including segmented proposals. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
open PrecisionEstimate

def first (goal : ℕ) := min goal (129*32-128)
def finalWidth (goal : ℕ) := if goal+128 ≤ 524288*32 then goal+128 else goal

def next (goal bits : ℕ) (e : ℤ) (previous : Option ℤ) (zero : Bool) :=
  if zero || previous.any (e ≥ ·) || goal ≤ bits || e ≥ 0 || e ≤ -(goal:ℤ) then goal
  else min goal (max bits (4*((-e).toNat/2)+32))

def early (goal bits : ℕ) (e : ℤ) (zero recovery : Bool) :=
  let gate := (goal+1)/2+160
  !recovery && (bits == goal || bits ≥ gate) && (zero || e < -(gate:ℤ))

theorem increasing {goal bits : ℕ} (fit : bits ≤ goal) (e : ℤ) (prev : Option ℤ) (z : Bool) :
    bits ≤ next goal bits e prev z ∧ next goal bits e prev z ≤ goal := by
  unfold next
  split <;> omega

theorem stall (goal bits : ℕ) {e last : ℤ} (h : last ≤ e) (z : Bool) :
    next goal bits e (some last) z = goal := by simp [next,h]

theorem recovery (goal bits : ℕ) (e : ℤ) (zero : Bool) : early goal bits e zero true = false := by
  simp [early]

theorem width (goal : ℕ) (h : goal ≤ 524288*32) :
    goal ≤ finalWidth goal ∧ finalWidth goal ≤ 524288*32 := by
  unfold finalWidth
  split <;> omega

-- A speculative intra-pass state cannot be mixed with an incumbent
-- pass after a request, derivative width, precision or phase change.
structure Key where
  request : ℕ
  pass : ℕ
  finalPhase : Bool
  precision : ℕ
  derivative : ℕ
  deriving DecidableEq

def start {α : Type} (key saved : Key) (n period : ℕ) (seed value : α) :=
  -- A callback on the last chunk can run before the outer update. Its
  -- endpoint is usable with zero remaining steps. Zero denotes fresh.
  if key = saved ∧ 0 < n ∧ n ≤ period then (n,value) else (0,seed)

theorem checkpoint {α : Type} (key saved : Key) (n period : ℕ) (seed value : α)
    (f : α → α) (valid : key = saved → 0 < n → n ≤ period → value = f^[n] seed) :
    let item := start key saved n period seed value
    f^[period-item.1] item.2 = f^[period] seed := by
  unfold start
  split
  · rename_i h
    dsimp only
    rw [valid h.1 h.2.1 h.2.2,Independent.resume,Nat.add_sub_of_le h.2.2]
  · simp

-- A local retry can share an incumbent root if its entire certified disk
-- is in the unique parent disk. Mere intersection is insufficient.
theorem nested {a c : Parameter} {R r : ℚ} {x y : ℂ} {p : ℕ}
    (parent : ∀ z ∈ Disk.ball a R, orbit z p = 0 → z = x)
    (localRoot : Period.LeastPeriod y p) (hy : y ∈ Disk.ball c r)
    (h : dist c.value a.value + (r:ℝ) ≤ R) : y = x := by
  apply parent y _ localRoot.2.1
  rw [Disk.ball,Metric.mem_closedBall] at hy ⊢
  linarith [dist_triangle y c.value a.value]

theorem intersection :
    (0 : ℝ) ∈ Set.Icc (-2) (1/4) ∩ Set.Icc (-1/4) 2 ∧
    (∀ x : ℝ, x ∈ Set.Icc (-2) (1/4) → x^2 = 1 → x = -1) ∧
    (∀ x : ℝ, x ∈ Set.Icc (-1/4) 2 → x^2 = 1 → x = 1) := by
  refine ⟨by norm_num,?_,?_⟩
  · intro x h e
    rcases sq_eq_one_iff.mp e with h'|h' <;> linarith [h.2]
  · intro x h e
    rcases sq_eq_one_iff.mp e with h'|h' <;> linarith [h.1]

-- Reuse of a derivative across segments incurs the mixed error term.
theorem tangent (z d dz dd : ℂ) :
    (2*(z+dz)*(d+dd)+1) - (2*z*d+1) = 2*(z*dd+dz*d+dz*dd) := by ring

-- One segment bounds the output mismatch by a monotone affine envelope
-- on its admitted input disk. Preserve *both* admission and error when
-- composing independently generated segments.
structure Segment where
  radius : ℝ
  slope : ℝ
  defect : ℝ
  mono : 0 ≤ slope

noncomputable def bound (s : Segment) (e : ℝ) := s.slope*e+s.defect

theorem shooting (s t : Segment) {e m n : ℝ}
    (inRange : e ≤ s.radius) (bridge : bound s s.radius ≤ t.radius)
    (one : m ≤ bound s e) (two : m ≤ t.radius → n ≤ bound t m) :
    m ≤ t.radius ∧ n ≤ t.slope*s.slope*e+(t.slope*s.defect+t.defect) := by
  have ok : m ≤ t.radius :=
    one.trans ((add_le_add_left (mul_le_mul_of_nonneg_left inRange s.mono) _).trans bridge)
  refine ⟨ok,(two ok).trans ?_⟩
  unfold bound at *
  linarith [mul_le_mul_of_nonneg_left one t.mono]

-- Charge the check to every attempted shortcut and a complete replay to
-- every failure. The saved work includes only passes actually avoided.
theorem retry (cases budget probe failures replay : ℕ) :
    cases*probe+failures*replay < cases*budget ↔
    probe < budget ∧ failures*replay < cases*(budget-probe) := by
  rw [Nat.mul_sub]
  constructor
  · intro h
    refine ⟨?_,by omega⟩
    by_contra! bad
    have := Nat.mul_le_mul_left cases bad
    omega
  · omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
