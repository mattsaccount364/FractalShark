module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! A timing interval may be measured directly or reconstructed from
non-overlapping terms. In particular, grid synchronization is already
inside a timed launch. Use component prices only to model a change. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ServiceCost
open ColumnRouting (Solver)
open ColumnTrial (barriers)

def chunks (steps : ℕ) := (steps+1023)/1024

theorem lastChunk (n : ℕ) (pos : 0 < n) :
    (chunks n-1)*1024 < n ∧ n ≤ chunks n*1024 := by
  unfold chunks
  omega

-- Observing every kth chunk includes a possibly short last chunk.
-- Zero interval means every chunk. Aborting between observations still
-- requires an endpoint, and a session resumed at its end has none.
def events (count period : ℕ) (observe : Bool) :=
  if count = 0 then 0
  else if !observe then 1
  else if period = 0 then count else (count-1)/period + 1

theorem publication (n k : ℕ) (callback : Bool) :
    events n k callback ≤ n ∧ (events n k callback = 0 ↔ n = 0) := by
  have := Nat.div_le_self (n-1) k
  cases callback <;> simp only [events,Bool.not_true,Bool.not_false] <;>
    split_ifs <;> simp_all <;> omega

structure Pass where
  elapsed : ℕ
  tables : ℕ
  session : ℕ
  launch : ℕ
  progress : ℕ
  publish : ℕ
  deriving Repr

def Pass.parts (p : Pass) := p.tables+p.session+p.launch+p.progress+p.publish
def Pass.other (p : Pass) := p.elapsed-p.parts

theorem reconciles (p : Pass) (ok : p.parts ≤ p.elapsed) :
    p.parts+p.other = p.elapsed := Nat.add_sub_of_le ok

-- "other" is an upper bound on any one unmeasured component such as
-- session teardown. It must never be treated as measured teardown.
theorem hidden (p : Pass) (release rest : ℕ)
    (h : p.elapsed = p.parts+release+rest) : release ≤ p.other := by
  unfold Pass.other
  omega

-- One report includes the cooperative wait. Direct Advance currently
-- reads the endpoint even on an unobserved Newton chunk. Rendering must
-- publish every chunk because the samples themselves are output.
structure Traffic where
  chunks : ℕ
  reports : ℕ
  limits : ℕ
  endpoints : ℕ
  deriving Repr, DecidableEq

def current (n : ℕ) : Traffic := ⟨n,n,0,n⟩
def proposed (n published : ℕ) : Traffic := ⟨n,n,0,published⟩
def transform (n published : ℕ) : Traffic := ⟨n,n,n,published⟩
def diagnostic (n : ℕ) := transform n n

def Traffic.cost (t : Traffic) (launch progress limit endpoint : ℕ) :=
  t.chunks*launch+t.reports*progress+t.limits*limit+t.endpoints*endpoint

theorem deferred (n k launch poll copy extra : ℕ) (ok : k ≤ n) :
    (proposed n k).cost launch poll 0 copy + extra < (current n).cost launch poll 0 copy ↔
      extra < (n-k)*copy := by
  have := Nat.mul_le_mul_right copy ok
  simp only [Traffic.cost,current,proposed,Nat.sub_mul]
  omega

theorem observedOnly (n k launch poll limit copy : ℕ) (ok : k ≤ n) :
    (transform n k).cost launch poll limit copy + (n-k)*copy =
      (diagnostic n).cost launch poll limit copy := by
  have := Nat.mul_le_mul_right copy ok
  simp only [Traffic.cost,transform,diagnostic,Nat.sub_mul]
  omega

-- A delayed endpoint must always be fetched on the actual state of an
-- early stop. A failed chunk publishes only the last coherent snapshot.
inductive Request where
  | progress | finish | cancel | ordinary | failed
  deriving DecidableEq

def observe (q : Request) : Bool := q == .progress || q == .finish || q == .cancel

structure Session (α : Type) where
  device : α
  cached : α
  visible : α

def transition {α : Type} (eager : Bool) (q : Request) (x : α) (s : Session α) : Session α :=
  if q = .failed then s
  else ⟨x, if eager ∨ observe q then x else s.cached, if observe q then x else s.visible⟩

theorem coherent {α : Type} (q : Request) (x : α) (a b : Session α)
    (h : a.visible = b.visible) :
    (transition true q x a).visible = (transition false q x b).visible ∧
    (observe q → (transition false q x b).cached = x) := by
  cases q <;> simp [transition,observe,h]

theorem history {α : Type} (calls : List (Request × α)) (a b : Session α)
    (h : a.visible = b.visible) :
    (calls.foldl (fun s p => transition true p.1 p.2 s) a).visible =
    (calls.foldl (fun s p => transition false p.1 p.2 s) b).visible := by
  induction calls generalizing a b with
  | nil => exact h
  | cons pair tail ih => exact ih _ _ (coherent pair.1 pair.2 a b h).1

-- The isolation trial pays setup and the measured intervals. It omits
-- host publication, teardown and any verifier. Solver-level accounting
-- adds each missing item once. A failed internal check is already in solve.
structure Whole where
  setup : ℕ
  chunks : ℕ
  host : ℕ
  release : ℕ
  included : Bool
  external : ℕ
  deriving Repr

def Whole.total (p : Whole) :=
  ColumnTrial.verified (p.setup+p.chunks+p.host+p.release) p.external p.included

theorem exactlyOnce (p : Whole) :
    p.total = p.setup+p.chunks+p.host+p.release+(if p.included then 0 else p.external) := rfl

def bands (a b : ℕ × ℕ) := a.2 < b.1

theorem separated {a b : ℕ × ℕ} {x y : ℕ} (hx : x ≤ a.2) (hy : b.1 ≤ y)
    (h : bands a b) : x < y := hx.trans_lt (lt_of_lt_of_le h hy)

-- Strict budget with no division at zero slope, and no setup credit for
-- a warmed transform. A larger credit changes only the fresh wide region.
def select (s : Solver) (w n budget : ℕ) (fresh : Bool) : Bool :=
  decide (129 ≤ w ∧ w ≤ 4096) &&
    (decide (w ≤ ColumnRouting.sustained s) ||
      (fresh && decide (n*ColumnRouting.extra s w < budget)))

theorem incumbent (s : Solver) (w n : ℕ) (fresh : Bool) :
    select s w n ColumnRouting.credit fresh = ColumnRouting.direct s w n fresh := by
  by_cases high : 4096 < w
  · simp [select,ColumnRouting.direct,not_le.mpr high]
  by_cases low : w ≤ ColumnRouting.sustained s
  · simp [select,ColumnRouting.direct,low]
  have enough : 129 ≤ w := by
    cases s <;> simp [ColumnRouting.sustained] at low <;> omega
  apply Bool.eq_iff_iff.mpr
  rw [ColumnRouting.threshold s w n fresh (by omega) (by omega)]
  simp [select,enough,le_of_not_gt high,low]

theorem change (s : Solver) (w n a b : ℕ) (fresh : Bool) :
    select s w n a fresh = false ∧ select s w n b fresh = true ↔
      129 ≤ w ∧ w ≤ 4096 ∧ ColumnRouting.sustained s < w ∧ fresh = true ∧
      a ≤ n*ColumnRouting.extra s w ∧ n*ColumnRouting.extra s w < b := by
  cases fresh <;> simp [select]
  omega

-- Reject a slowdown exceeding two percent even if the other task wins.
-- The arithmetic mean of the two ratios has equal weights.
def promote (a b x y : ℕ) :=
  100*a ≤ 102*x ∧ 100*b ≤ 102*y ∧ 100*ColumnTrial.equalScore a b x y ≤ 190*x*y

theorem objective {a b x y : ℕ} (hx : 0 < x) (hy : 0 < y) :
    promote a b x y ↔ (100:ℚ)*a/x ≤ 102 ∧ (100:ℚ)*b/y ≤ 102 ∧
      100*((a:ℚ)/x+(b:ℚ)/y) ≤ 190 := by
  have px : 0 < (x:ℚ) := by exact_mod_cast hx
  have py : 0 < (y:ℚ) := by exact_mod_cast hy
  unfold promote ColumnTrial.equalScore
  rw [← Nat.cast_le (α := ℚ),← Nat.cast_le (α := ℚ) (m := 100*b),
    ← Nat.cast_le (α := ℚ) (m := 100*(a*y+b*x))]
  push_cast
  field_simp

theorem viewFive :
    chunks 16045 = 16 ∧ events 16 4 true = 4 ∧ events 16 0 false = 1 ∧
    barriers 16045 0 0 false = 48135 ∧
    (current 16).endpoints - (proposed 16 1).endpoints = 15 := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ServiceCost
