module

public import FractalSharkProofs.ReferenceOrbit.LAv3Leases
import Mathlib.Tactic.Ring

/-! Separate the credits for reusing a host reference, a device
reference, and a validated prefix of a period-only table rebuild.
No frequency of interactive changes is assumed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ReuseBudget
open Leases BuildWindow

-- Retagging a hierarchy requires unchanged bases and unchanged
-- nonperiod controls, including the actual construction radius.
def frozen (q : Key) : Key :=
  {q with config := {q.config with shift := ⟨0,0⟩}}

def check (a b : Key) (w : Window) :=
  decide (frozen a = frozen b) && permits w b.config.shift

theorem compatible {a b : Key} {w : Window} (ok : check a b w = true) :
    a.bases = b.bases ∧ a.config.v3 = b.config.v3 ∧
    a.config.smallExponents = b.config.smallExponents ∧
    a.config.parameters = b.config.parameters ∧ a.config.radius = b.config.radius := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq,frozen,Key.mk.injEq,
    Reuse.Config.mk.injEq] at ok
  exact ⟨ok.1.1,ok.1.2.1,ok.1.2.2.1,ok.1.2.2.2.2⟩

-- The machine includes the live accumulators, child indices, merge
-- state and the remaining schedule. Copying just the old output rows
-- does not satisfy the start-state premise.
theorem prefix_sound {S : Type} (machine : Key → Machine S) (a b : Key)
    (same : frozen a = frozen b → machine a = machine b) (x : S) (k rest : ℕ)
    (ok : check a b (summarize (trace (machine a) a.config.shift k x)) = true) :
    build (machine b) b.config.shift rest (build (machine a) a.config.shift k x) =
      build (machine b) b.config.shift (k+rest) x := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq] at ok
  rw [← same ok.1]
  exact resume _ _ _ _ _ _ ok.2

-- One-time host orbit creation, prefix construction, remainder of the
-- table, orbit upload and table upload are disjoint prices. A warm
-- frame pays none of these. Retention includes lookup and pin costs.
structure Fees where
  frame : ℕ
  makeOrbit : ℕ
  startTable : ℕ
  restTable : ℕ
  sendOrbit : ℕ
  sendTable : ℕ
  deriving Repr

def Fees.rebuild (f : Fees) := f.startTable + f.restTable + f.sendTable
def Fees.cold (f : Fees) := f.makeOrbit + f.sendOrbit + f.rebuild

-- cold and edits are disjoint misses. extraUploads include delivery
-- after device loss at a matching host key. The dirty host table must
-- be uploaded even if its bytes happen to match the previous build.
structure Mix where
  frames : ℕ
  cold : ℕ
  edits : ℕ
  extraUploads : ℕ
  deriving Repr

def old (f : Fees) (m : Mix) :=
  m.frames*f.frame + (m.cold+m.edits)*f.cold + m.extraUploads*(f.sendOrbit+f.sendTable)

def new (f : Fees) (m : Mix) (resident hits extra : ℕ) :=
  m.frames*f.frame + m.cold*f.cold + m.extraUploads*(f.sendOrbit+f.sendTable) +
  m.edits*(f.restTable+f.sendTable) + (m.edits-resident)*f.sendOrbit +
  (m.edits-hits)*f.startTable + extra

def credit (f : Fees) (m : Mix) (resident hits : ℕ) :=
  m.edits*f.makeOrbit + resident*f.sendOrbit + hits*f.startTable

theorem ledger (f : Fees) (m : Mix) (resident hits extra : ℕ)
    (d : resident ≤ m.edits) (h : hits ≤ m.edits) :
    new f m resident hits extra + credit f m resident hits = old f m + extra := by
  unfold new credit old Fees.cold Fees.rebuild
  have hd := congrArg (·*f.sendOrbit) (Nat.sub_add_cancel d)
  have hh := congrArg (·*f.startTable) (Nat.sub_add_cancel h)
  simp only [add_mul,mul_add] at hh hd ⊢
  omega

theorem five (f : Fees) (m : Mix) (resident hits extra : ℕ)
    (d : resident ≤ m.edits) (h : hits ≤ m.edits) :
    100*new f m resident hits extra ≤ 95*old f m ↔
      100*extra + 5*old f m ≤ 100*credit f m resident hits := by
  have := ledger f m resident hits extra d h
  omega

-- No host/orbit split can make a table-only optimization save 5% of
-- a cold frame when the entire table and upload cost less than 5%.
theorem ceiling (f : Fees) (other : ℕ) (small : 100*f.rebuild < 5*(f.frame+f.cold)) :
    95*(f.frame+f.cold) < 100*(f.frame+f.makeOrbit+f.sendOrbit+other) := by
  unfold Fees.cold at *
  omega

-- An isolated upload can be larger than the entire observed cold
-- increment. In that case keep the observation, assign no savings, and
-- solve instead for the upload time a repeat would have to achieve.
-- hits counts eligible edits in 1000 cold requests, factor is the
-- sensitivity multiplier applied to the measured, unscaled upload.
def required (frame delta fee hits : ℕ) :=
  (50*(frame+delta) + 1000*fee + hits-1)/hits

theorem enough {hits : ℕ} (positive : 0 < hits) (frame delta fee credit : ℕ) :
    required frame delta fee hits ≤ credit ↔
      50*(frame+delta)+1000*fee ≤ hits*credit := by
  rw [required,← Nat.lt_succ_iff,Nat.div_lt_iff_lt_mul positive,Nat.succ_mul credit hits,
    Nat.mul_comm credit hits]
  omega

def uploadLimit (frame delta build fee hits factor : ℕ) : Option ℕ :=
  let need := required frame delta fee hits
  if 0 < hits ∧ 0 < factor ∧ build+need ≤ delta then some ((delta-build-need)/factor)
  else none

theorem budget (frame delta build fee hits factor upload : ℕ) :
    (∃ u, uploadLimit frame delta build fee hits factor = some u ∧ upload ≤ u) ↔
      0 < hits ∧ 0 < factor ∧ build+factor*upload ≤ delta ∧
      50*(frame+delta)+1000*fee ≤ hits*(delta-(build+factor*upload)) := by
  by_cases h : 0 < hits
  · rw [← enough h]
    unfold uploadLimit
    dsimp only
    split
    · rename_i ok
      simp only [Option.some.injEq,exists_eq_left']
      rw [Nat.le_div_iff_mul_le ok.2.1,Nat.mul_comm upload factor]
      omega
    · rename_i bad
      constructor
      · rintro ⟨u,t,_⟩
        contradiction
      · rintro ⟨_,factorPos,c,r⟩
        exact (bad ⟨h,factorPos,by omega⟩).elim
  · simp [uploadLimit,h]

-- Maintain old allocations through a concurrent replacement. Live and
-- staged tables are separate, and pinned counts only distinct retired
-- allocations beyond those already counted. No orbit duplication on a
-- base hit. Bytes are tested independently in host and device space.
def peak (retired base live staged changedBase : ℕ) :=
  retired+base+live+staged+changedBase

theorem fits (p b a t cap : ℕ) (ok : p+b+a ≤ cap) :
    peak p b a t 0 ≤ cap ↔ t ≤ cap-(p+b+a) := by
  unfold peak
  omega

theorem price_of_copy (p b a t : ℕ) : peak p b a t b = peak p b a t 0 + b := by
  simp [peak]

end FractalSharkProofs.ReferenceOrbit.LAv3.ReuseBudget
