module

public import Mathlib.Data.Int.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A construction-time certificate for reusing an LA hierarchy when
only the two period-detection exponents change. For detection method 1,
Step uses the stage-zero shift. DetectPeriod (even in CreateLAFromOrbit)
and Composite use the other one. Each comparison contributes one half-line.
Frozen operands, rounding, orbit bytes and scheduling are prerequisites. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.BuildWindow

structure Settings where
  stageZero : ℤ
  general : ℤ
  deriving DecidableEq, Repr

def promoted (p : Settings) : Settings := ⟨p.stageZero+4,p.general-2⟩

inductive Source | step | detect | composite
  deriving DecidableEq, Repr

def exponent (p : Settings) : Source → ℤ
  | .step => p.stageZero
  | .detect | .composite => p.general

-- Left < right * 2^shift, given positive normalized finite magnitudes
-- in a common binade convention. Strict equality belongs on the false side.
def threshold (leftExp rightExp : ℤ) (smaller : Bool) :=
  leftExp-rightExp + if smaller then 0 else 1

theorem strict (x y shift : ℤ) (smaller : Bool) :
    threshold x y smaller ≤ shift ↔ x < y+shift ∨ x = y+shift ∧ smaller = true := by
  cases smaller <;> simp [threshold] <;> omega

structure Gate where
  source : Source
  cut : ℤ
  deriving DecidableEq, Repr

def answer (p : Settings) (g : Gate) := decide (g.cut ≤ exponent p g.source)

-- A pair of optional endpoints represents [lo,hi). Unbounded sides
-- need no fictitious exponent. Unsupported comparisons invalidate the
-- certificate or must be shown independent of both shifts.
structure Range where
  lo : Option ℤ
  hi : Option ℤ
  deriving Repr

def accepts (r : Range) (x : ℤ) :=
  r.lo.all (· ≤ x) && r.hi.all (x < ·)

def intersect (r : Range) (e : ℤ) (yes : Bool) :=
  if yes then {r with lo := some (max (r.lo.getD e) e)}
  else {r with hi := some (min (r.hi.getD e) e)}

theorem tighten (r : Range) (e x : ℤ) (yes : Bool) :
    accepts (intersect r e yes) x = true ↔
      accepts r x = true ∧ decide (e ≤ x) = yes := by
  rcases r with ⟨_ | a,_ | b⟩ <;> cases yes <;>
    simp [accepts,intersect,Option.all] <;> omega

structure Window where
  stageZero : Range
  general : Range
  deriving Repr

def empty : Window := ⟨⟨none,none⟩,⟨none,none⟩⟩

def permits (w : Window) (p : Settings) :=
  accepts w.stageZero p.stageZero && accepts w.general p.general

def record (w : Window) (g : Gate) (yes : Bool) : Window :=
  match g.source with
  | .step => {w with stageZero := intersect w.stageZero g.cut yes}
  | .detect | .composite => {w with general := intersect w.general g.cut yes}

theorem record_iff (w : Window) (g : Gate) (yes : Bool) (p : Settings) :
    permits (record w g yes) p = true ↔ permits w p = true ∧ answer p g = yes := by
  rcases g with ⟨s,c⟩
  cases s <;> simp only [permits,record,Bool.and_eq_true,tighten,answer,exponent] <;> tauto

-- Four endpoints replace an unbounded trace of decisions. A segment
-- can be a stage, an independently built range, or the entire hierarchy.
def summarize : List (Gate × Bool) → Window
  | [] => empty
  | (g,b)::tail => record (summarize tail) g b

theorem summary (rows : List (Gate × Bool)) (p : Settings) :
    permits (summarize rows) p = true ↔ ∀ d ∈ rows, answer p d.1 = d.2 := by
  induction rows with
  | nil => simp [summarize,permits,empty,accepts,Option.all]
  | cons d rest ih =>
    rcases d with ⟨g,b⟩
    rw [summarize,record_iff,ih]
    simp [and_comm]

variable {S : Type}

-- A continuation includes every sequenced row, its coefficient bits,
-- period detector, indices and child cursor. All effects between two
-- parameter-dependent comparisons are represented by advance.
structure Machine (S : Type) where
  query : S → Gate
  advance : S → Bool → S

def trace (m : Machine S) (p : Settings) : ℕ → S → List (Gate × Bool)
  | 0, _ => []
  | n+1, s =>
    let g := m.query s
    let b := answer p g
    (g,b)::trace m p n (m.advance s b)

def build (m : Machine S) (p : Settings) : ℕ → S → S
  | 0, s => s
  | n+1, s => build m p n (m.advance s (answer p (m.query s)))

theorem unchanged (m : Machine S) (p q : Settings) (n : ℕ) (s : S) :
    permits (summarize (trace m p n s)) q = true ↔
    trace m q n s = trace m p n s ∧ build m q n s = build m p n s := by
  induction n generalizing s with
  | zero => simp [trace,build,permits,summarize,empty,accepts,Option.all]
  | succ n ih =>
    simp only [trace,build,summarize,record_iff,ih,List.cons.injEq,Prod.mk.injEq]
    by_cases h : answer q (m.query s) = answer p (m.query s)
    · simp [h]
    · simp [h]

theorem split_build (m : Machine S) (p : Settings) (a b : ℕ) (s : S) :
    build m p (a+b) s = build m p b (build m p a s) := by
  induction a generalizing s with
  | zero => simp [build]
  | succ a ih => simp only [Nat.succ_add,build,ih]

theorem resume (m : Machine S) (p q : Settings) (a b : ℕ) (s : S)
    (good : permits (summarize (trace m p a s)) q = true) :
    build m q b (build m p a s) = build m q (a+b) s := by
  rw [split_build m q,((unchanged m p q a s).mp good).2]

-- A stage-zero Step comparison can agree while the subsequent
-- DetectPeriod changes. Keeping only the Step thresholds is unsafe.
theorem two_axes :
    let p := Settings.mk (-6) (-3)
    let rows := [(Gate.mk .step (-6),true),(Gate.mk .detect (-4),true)]
    permits (summarize rows) p = true ∧
    permits (summarize (rows.take 1)) (promoted p) = true ∧
    permits (summarize rows) (promoted p) = false := by decide

-- Stage-zero, higher composition and AT are separate timing scopes.
-- A cache hit saves only the certified prefix. Upload, rendering and
-- the first build are common, and every lookup (including misses) costs.
theorem break_even (common calls hits work capture lookup : ℕ) (ok : hits ≤ calls) :
    common + capture + calls*lookup + (calls-hits)*work < common + calls*work ↔
      capture + calls*lookup < hits*work := by
  have eq : calls*work = hits*work+(calls-hits)*work := by
    rw [← add_mul,Nat.add_sub_of_le ok]
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.BuildWindow
