module

public import FractalSharkProofs.ReferenceOrbit.LAv3Reuse
import Mathlib.Tactic.Ring

/-! Proposed split lifetime of an immutable orbit and its LA hierarchy.
The production container still clears both. Commit is one serialized
operation after both host builds and the requested device copies finish.
A reader pin lasts through the stream's last use, including cancellation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Leases
open Reuse

-- The first base is the consumed representation. The optional second
-- base is the immutable source of the paired conversion. Source numbers
-- stand for exact immutable identities, never an unchecked hash.
structure Bases where
  output : Base
  original : Option Base
  deriving DecidableEq, Repr

def complete (b : Bases) : Bool :=
  match b.original with
  | none => decide (b.output.conversion ≠ .pair)
  | some p => decide (b.output.conversion = .pair ∧ p.conversion = .double ∧
      b.output.source = p.source ∧ b.output.hdr = p.hdr ∧
      b.output.counterBits = p.counterBits ∧ b.output.limit = p.limit)

theorem pair_source (b : Bases) (kind : b.output.conversion = .pair)
    (ok : complete b = true) :
    ∃ p, b.original = some p ∧ p.conversion = .double ∧ p.source = b.output.source ∧
      p.hdr = b.output.hdr ∧ p.counterBits = b.output.counterBits ∧ p.limit = b.output.limit := by
  unfold complete at ok
  split at ok
  · simp [kind] at ok
  · rename_i p h
    simp only [decide_eq_true_eq] at ok
    exact ⟨p,h,ok.2.1,ok.2.2.1.symm,ok.2.2.2.1.symm,ok.2.2.2.2.1.symm,ok.2.2.2.2.2.symm⟩

structure Key where
  bases : Bases
  config : Config
  deriving DecidableEq, Repr

inductive Force | normal | table | all
  deriving DecidableEq, Repr

-- Distinct tokens for the base and table. The two host representations
-- of a converted base share a lease, and are never replaced piecemeal.
structure Bundle where
  key : Key
  base : ℕ
  table : ℕ
  deriving DecidableEq, Repr

def select (old : Option Bundle) (q : Key) (mode : Force) : Action :=
  match old with
  | none => .both
  | some x =>
    if x.key.bases ≠ q.bases ∨ mode = .all then .both
    else if x.key.config ≠ q.config ∨ mode = .table then .table
    else .hit

theorem convert_change (x : Bundle) (q : Key) (m : Force)
    (changed : x.key.bases.original ≠ q.bases.original) : select (some x) q m = .both := by
  have h : x.key.bases ≠ q.bases := fun k => changed (congrArg Bases.original k)
  simp [select,h]

theorem forced (x : Bundle) (q : Key) : select (some x) q .all = .both ∧
    (select (some x) q .table = .table ↔ x.key.bases = q.bases) := by
  simp [select]

theorem exact_hit (x : Bundle) (q : Key) (m : Force) :
    select (some x) q m = .hit ↔ x.key = q ∧ m = .normal := by
  have ext : x.key = q ↔ x.key.bases = q.bases ∧ x.key.config = q.config := by
    cases x with | mk key _ _ => cases key; cases q; simp
  rw [ext]
  cases m <;> simp [select] <;> split_ifs <;> simp_all

def nextBundle (old : Option Bundle) (q : Key) (m : Force) (ticket : ℕ) : Bundle :=
  match old with
  | none => ⟨q,ticket,ticket⟩
  | some x =>
    match select (some x) q m with
    | .hit => x
    | .table => ⟨q,x.base,ticket⟩
    | .both => ⟨q,ticket,ticket⟩

theorem selected_key (old : Option Bundle) (q : Key) (m : Force) (k : ℕ) :
    (nextBundle old q m k).key = q := by
  cases old with
  | none => rfl
  | some x =>
    simp only [nextBundle]
    split
    · exact ((exact_hit ..).mp ‹_›).1
    · rfl
    · rfl

-- A materialized table is a function of both bases, the actual build
-- configuration and the frozen construction order captured in its key.
variable {O T : Type}
def materialize (gen : Bases → O) (build : O → Config → T) (x : Key) :=
  (gen x.bases,build (gen x.bases) x.config)

def reuse (gen : Bases → O) (build : O → Config → T) (x : Bundle) (q : Key) (m : Force)
    (data : O × T) :=
  match select (some x) q m with
  | .both => materialize gen build q
  | .table => (data.1,build data.1 q.config)
  | .hit => data

theorem fresh (gen : Bases → O) (build : O → Config → T) (x : Bundle) (q : Key) (m : Force)
    (data : O × T) (valid : data = materialize gen build x.key) :
    reuse gen build x q m data = materialize gen build q := by
  subst data
  unfold reuse
  split
  · rfl
  · rename_i h
    have same : x.key.bases = q.bases := by
      by_contra ne
      simp [select,ne] at h
    simp [materialize,same]
  · rw [((exact_hit ..).mp ‹_›).1]

-- An orbit-only resident has no LA token. A new table may still reuse
-- its base allocations. A base miss always uploads the whole bundle.
structure Device where
  base : ℕ
  table : Option ℕ
  deriving DecidableEq, Repr

def upload (d : Option Device) (x : Bundle) : Action :=
  match d with
  | none => .both
  | some y => if y.base ≠ x.base then .both
    else if y.table ≠ some x.table then .table else .hit

theorem resident (d : Device) (x : Bundle) :
    (upload (some d) x = .hit ↔ d.base = x.base ∧ d.table = some x.table) ∧
    (upload (some d) x = .table ↔ d.base = x.base ∧ d.table ≠ some x.table) := by
  simp only [upload]
  split_ifs <;> simp_all

theorem orbit_only (x : Bundle) : upload (some ⟨x.base,none⟩) x = .table := by
  simp [upload]

-- The latest request owns the only commit slot. Ticket numbers and
-- generation tokens are unbounded here. Native code must prevent reuse
-- or wraparound while any publication, upload, or read is outstanding.
structure Job where
  key : Key
  mode : Force
  number : ℕ
  deriving DecidableEq, Repr

structure State where
  clock : ℕ
  want : Option Job
  live : Option Bundle
  device : Option Device
  pins : List Bundle
  deriving DecidableEq, Repr

def empty : State := ⟨0,none,none,none,[]⟩

def beginJob (s : State) (q : Key) (m : Force) : State × Job :=
  let ticket := Job.mk q m (s.clock+1)
  ({s with clock := ticket.number, want := some ticket},ticket)

inductive Status | success | canceled | buildFailure | transferFailure
  deriving DecidableEq, Repr

-- Stage into independent storage. A rejected or failed job cannot
-- supply a drawing handle. The previous bundle remains owned, so a
-- caller may request it again by its full key.
def finish (s : State) (j : Job) (status : Status) : State × Option Bundle :=
  if s.want ≠ some j ∨ s.clock ≠ j.number then (s,none)
  else if status ≠ .success ∨ !complete j.key.bases then ({s with want := none},none)
  else
    let b := nextBundle s.live j.key j.mode j.number
    ({s with want := none,live := some b,device := some ⟨b.base,some b.table⟩},some b)

theorem late (s : State) (j : Job) (status : Status) (h : j.number < s.clock) :
    finish s j status = (s,none) := by
  simp [finish,h.ne']

theorem failed (s : State) (j : Job) (status : Status)
    (bad : status ≠ .success ∨ complete j.key.bases = false) :
    let result := finish s j status
    result.2 = none ∧ result.1.live = s.live ∧ result.1.device = s.device ∧
      result.1.pins = s.pins := by
  simp only [finish,Bool.not_eq_true']
  split_ifs <;> simp_all

theorem atomic {s : State} {j : Job} {status : Status} {b : Bundle}
    (yes : (finish s j status).2 = some b) :
    status = .success ∧ j.number = s.clock ∧ complete j.key.bases = true ∧ b.key = j.key ∧
      (finish s j status).1.live = some b ∧
      (finish s j status).1.device = some ⟨b.base,some b.table⟩ := by
  unfold finish at *
  split_ifs at yes ⊢
  simp_all
  grind [selected_key]

def evict (s : State) : State := ⟨s.clock+1,none,none,none,s.pins⟩

theorem after_evict (s : State) (j : Job) (h : j.number ≤ s.clock) :
    finish (evict s) j .success = (evict s,none) :=
  late _ _ _ (by simp [evict]; omega)

-- In the next successful publication after an eviction, equality of
-- request keys does not revive either of the old generation numbers.
theorem refill (s : State) (q : Key) (m : Force) (ok : complete q.bases = true) :
    let t := beginJob (evict s) q m
    (finish t.1 t.2 .success).2 = some ⟨q,s.clock+2,s.clock+2⟩ := by
  simp [finish,beginJob,evict,ok,nextBundle]

def valid (s : State) : Prop :=
  ∀ b, s.live = some b → b.base ≤ b.table ∧ b.table ≤ s.clock

theorem generations (s : State) (q : Key) (m : Force) (ok : valid s) :
    let b := nextBundle s.live q m (s.clock+1)
    b.base ≤ b.table ∧ b.table ≤ s.clock+1 ∧
      (∀ x, s.live = some x → (b.table = x.table ↔ select s.live q m = .hit) ∧
        (b.base = x.base ↔ select s.live q m ≠ .both)) := by
  cases h : s.live with
  | none => simp [nextBundle,select]
  | some x =>
    obtain ⟨le,cap⟩ := ok x h
    simp only [nextBundle]
    cases select (some x) q m <;> simp <;> omega

structure Command where
  key : Key
  mode : Force
  status : Status
  deriving Repr

def run (s : State) (c : Command) : State :=
  let t := beginJob s c.key c.mode
  (finish t.1 t.2 c.status).1

theorem semantics (s : State) (c : Command) :
    (run s c).clock = s.clock + 1 ∧ (run s c).want = none ∧
    (run s c).live = if c.status = .success ∧ complete c.key.bases then
      some (nextBundle s.live c.key c.mode (s.clock+1)) else s.live := by
  cases status : c.status <;> cases done : complete c.key.bases <;>
    simp [run,beginJob,finish,status,done]

-- All future draws are either from the same valid key or from a new
-- generation. After a clear the next base also receives a fresh token.
theorem maintain (s : State) (c : Command) (ok : valid s) :
    valid (run s c) ∧ (∀ x y, s.live = some x → (run s c).live = some y → x.table ≤ y.table) := by
  obtain ⟨clock,_,state⟩ := semantics s c
  simp only [valid,clock,state]
  have gen := generations s c.key c.mode ok
  split
  · exact ⟨fun b hb => by cases hb; exact ⟨gen.1,gen.2.1⟩,
      fun x y hx hy => by
        cases hy
        obtain ⟨_,le⟩ := ok x hx
        rw [hx]
        simp only [nextBundle]
        cases select (some x) c.key c.mode <;> simp <;> omega⟩
  · refine ⟨fun b hb => ⟨(ok b hb).1,(ok b hb).2.trans (Nat.le_succ _)⟩,?_⟩
    intro x y a b
    have := Option.some.inj (a.symm.trans b)
    rw [this]

theorem stale (s : State) (cs : List Command) (ok : valid s)
    (token : ℕ) (issued : token ≤ s.clock) (old : ∀ b, s.live = some b → token < b.table) :
    valid (cs.foldl run s) ∧ ∀ b, (cs.foldl run s).live = some b → token < b.table := by
  induction cs generalizing s with
  | nil => exact ⟨ok,old⟩
  | cons c cs ih =>
    obtain ⟨validNext,mono⟩ := maintain s c ok
    apply ih _ validNext (by rw [(semantics s c).1]; omega)
    intro b hb
    cases h : s.live with
    | some x => exact lt_of_lt_of_le (old x h) (mono x b h hb)
    | none =>
      have state := (semantics s c).2.2
      rw [state,h] at hb
      split at hb
      · cases hb
        exact Nat.lt_succ_of_le issued
      · contradiction

-- Pinning is serialized with publication. A completion consumes one
-- occurrence, not every reader sharing this bundle.
def pin (s : State) (b : Bundle) : State :=
  if s.live = some b then {s with pins := b::s.pins} else s

def release (s : State) (b : Bundle) : State := {s with pins := s.pins.erase b}

def owned (s : State) (b : Bundle) := s.live = some b ∨ b ∈ s.pins
def reclaimBase (s : State) (id : ℕ) := ∀ b, owned s b → b.base ≠ id
def reclaimTable (s : State) (id : ℕ) := ∀ b, owned s b → b.table ≠ id

theorem readers (s : State) (b : Bundle) (j : Job) (status : Status)
    (inFlight : b ∈ s.pins) :
    let t := (finish s j status).1
    b ∈ t.pins ∧ ¬reclaimBase t b.base ∧ ¬reclaimTable t b.table := by
  have keep : b ∈ (finish s j status).1.pins := by
    unfold finish
    split_ifs <;> exact inFlight
  exact ⟨keep,fun h => h b (.inr keep) rfl,fun h => h b (.inr keep) rfl⟩

theorem duplicate (s : State) (b : Bundle) (h : s.live = some b) :
    let t := release (evict (pin (pin s b) b)) b
    b ∈ t.pins ∧ ¬reclaimBase t b.base ∧ ¬reclaimTable t b.table := by
  have keep : b ∈ (release (evict (pin (pin s b) b)) b).pins := by
    simp [release,evict,pin,h]
  exact ⟨keep,fun h => h b (.inr keep) rfl,fun h => h b (.inr keep) rfl⟩

theorem drained (s : State) (clear : s.live = none) (done : s.pins = []) (id : ℕ) :
    reclaimBase s id ∧ reclaimTable s id := by
  simp [reclaimBase,reclaimTable,owned,clear,done]

end FractalSharkProofs.ReferenceOrbit.LAv3.Leases
