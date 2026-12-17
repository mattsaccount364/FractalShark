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

/-- Generalize the division in Policy::Select to a study budget.
The production credit is fixed. The zero-credit guard accommodates
the sweep, and the division avoids multiplying a 64-bit step count. -/
def quoteAt (s : Solver) (w n budget : ℕ) (fresh : Bool) : Bool :=
  decide (129 ≤ w ∧ w ≤ 4096) &&
    (decide (w ≤ ColumnRouting.sustained s) ||
      (fresh && decide (0 < budget) && decide (n ≤ (budget-1)/ColumnRouting.extra s w)))

theorem division_price (s : Solver) (w n budget : ℕ) (fresh : Bool) :
    quoteAt s w n budget fresh = select s w n budget fresh := by
  by_cases hi : 4096 < w
  · simp [quoteAt,select,not_le.mpr hi]
  by_cases small : w ≤ ColumnRouting.sustained s
  · simp [quoteAt,select,small]
  have pos := (ColumnRouting.price_width s w (by omega)).2 (by omega)
  apply Bool.eq_iff_iff.mpr
  cases budget with
  | zero => simp [quoteAt,select,small]
  | succ b => simp [quoteAt,select,small,Nat.le_div_iff_mul_le pos]

/-- A single bound covers the loaded price, credit subtraction and
quotient in the machine expression. It does not bound the mathematical
product n * extra, which need not be representable. -/
theorem price_fits (s : Solver) (w budget : ℕ)
    (wide : ColumnRouting.sustained s < w) (ok : w ≤ 4096)
    (nonzero : 0 < budget) (fits : budget < 2^64) :
    0 < ColumnRouting.extra s w ∧ ColumnRouting.extra s w < 2^32 ∧
    budget-1+1 = budget ∧ (budget-1)/ColumnRouting.extra s w < 2^64 := by
  obtain ⟨bound,pos⟩ := ColumnRouting.price_width s w ok
  have q := Nat.div_le_self (budget-1) (ColumnRouting.extra s w)
  exact ⟨pos wide,by omega,by omega,by omega⟩

def lastDirect (s : Solver) (n budget : ℕ) :=
  min 4096 (ColumnRouting.sustained s + (budget-1)/(n*ColumnRouting.slope s))

/-- Invert the strict cost bound in the other direction for a fresh
reference. These are active word counts, not padded storage buckets. -/
theorem width_boundary (s : Solver) (w n budget : ℕ) (steps : 0 < n) (price : 0 < budget) :
    quoteAt s w n budget true = true ↔ 129 ≤ w ∧ w ≤ lastDirect s n budget := by
  have slope : 0 < ColumnRouting.slope s := by cases s <;> decide
  have pos := Nat.mul_pos steps slope
  rw [division_price]
  simp [select,lastDirect,le_min_iff]
  unfold ColumnRouting.extra
  rw [show n * ((w-ColumnRouting.sustained s)*ColumnRouting.slope s) =
      (w-ColumnRouting.sustained s) * (n*ColumnRouting.slope s) by ring]
  have crossing : (w-ColumnRouting.sustained s) * (n*ColumnRouting.slope s) < budget ↔
      w ≤ ColumnRouting.sustained s + (budget-1)/(n*ColumnRouting.slope s) := by
    rw [Nat.add_comm,← Nat.sub_le_iff_le_add,Nat.le_div_iff_mul_le pos]
    exact (Nat.le_sub_one_iff_lt price).symm
  rw [crossing]
  have le := Nat.le_add_right (ColumnRouting.sustained s)
    ((budget-1)/(n*ColumnRouting.slope s))
  omega

/-- Host limbs are 64 bits in the supported builds. A manual override is
rounded directly to a device word. The difference is at most one word. -/
def activeWords (bits : ℕ) (manual : Bool) :=
  if manual then (bits+31)/32 else 2*((bits+63)/64)

theorem host_rounding (bits : ℕ) :
    activeWords bits true ≤ activeWords bits false ∧
    activeWords bits false ≤ activeWords bits true+1 ∧
    (activeWords bits false ≠ activeWords bits true ↔ (bits+31)/32%2 = 1) := by
  simp [activeWords]
  omega

theorem effective_window (requested storage : ℕ)
    (lower : storage/2 < requested) (upper : requested ≤ storage) :
    min storage (max requested (storage/2+1)) = requested := by
  omega

/-- A one-word misquote matters exactly at a cliff. In that case
rounding cannot turn a transform into a direct session. -/
theorem quote_rounding (s : Solver) (bits n budget : ℕ) (steps : 0 < n)
    (price : 0 < budget) (eligible : 129 ≤ activeWords bits true) :
    (quoteAt s (activeWords bits true) n budget true = true ∧
      quoteAt s (activeWords bits false) n budget true ≠ true) ↔
      activeWords bits true = lastDirect s n budget ∧ (bits+31)/32%2 = 1 := by
  have h := host_rounding bits
  simp only [ne_eq,width_boundary s _ n budget steps price]
  omega

/-- The production cutoff agrees with the fresh-session price model at
every width. Cooperative residency is a separate launch precondition. -/
theorem production_boundary (s : Solver) (w n : ℕ) (steps : 0 < n) :
    ColumnRouting.direct s w n true = true ↔
      129 ≤ w ∧ w ≤ lastDirect s n ColumnRouting.credit := by
  rw [← incumbent, ← division_price]
  exact width_boundary s w n ColumnRouting.credit steps (by decide)

/-- The wider cold-start band cannot take a cached table or a previously
selected Direct step away from either solver. -/
theorem production_change (s : Solver) (w n : ℕ) (fresh : Bool) :
    select s w n 20000000 fresh ≠ ColumnRouting.direct s w n fresh ↔
    129 ≤ w ∧ w ≤ 4096 ∧ ColumnRouting.sustained s < w ∧ fresh = true ∧
      20000000 ≤ n * ColumnRouting.extra s w ∧ n * ColumnRouting.extra s w < 40000000 := by
  rw [← incumbent]
  unfold ColumnRouting.credit
  have noReverse : ¬(select s w n 40000000 fresh = false ∧
      select s w n 20000000 fresh = true) := by
    rw [ServiceCost.change]
    omega
  rw [← ServiceCost.change s w n 20000000 40000000 fresh]
  cases a : select s w n 20000000 fresh <;>
    cases b : select s w n 40000000 fresh <;> simp_all

theorem transition_cases :
    lastDirect .render 1024 ColumnRouting.credit = 4096 ∧
    lastDirect .render 2048 ColumnRouting.credit = 3460 ∧
    lastDirect .render 4096 ColumnRouting.credit = 2850 ∧
    lastDirect .render 16045 ColumnRouting.credit = 2395 ∧
    lastDirect .render 20000 ColumnRouting.credit = 2364 ∧
    lastDirect .newton 1024 ColumnRouting.credit = 2989 ∧
    lastDirect .newton 16045 ColumnRouting.credit = 2227 := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ServiceCost
