module

public import FractalSharkProofs.ReferenceOrbit.LAv3Auto
public import FractalSharkProofs.ReferenceOrbit.LAv3BuildWindow
import Mathlib.Tactic.Linarith

/-! Candidate two-level cache for a generation that currently bundles
an orbit and an LA table. A base hit may only reuse immutable data.
Both sides of a converted orbit belong to one bundle. Its token changes
on every rebuild, even for identical table bytes under a changed key. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Reuse

-- Source identifies the actual immutable orbit request, including
-- coordinates, provenance (file or backend), and stopping/reuse policy.
-- Identifiers require exact equality, never just a hash comparison.
structure Base where
  source : ℕ
  workingBits : ℕ
  limit : ℕ
  counterBits : ℕ
  conversion : Auto.Scalar
  hdr : Bool
  compression : ℕ
  deriving DecidableEq, Repr

-- Parameters covers the remaining settings, including detection method,
-- threshold exponents, AT options and threading. The radius is the input
-- to GenerateApproximationData and is distinct from a nominal zoom.
structure Config where
  v3 : Bool
  smallExponents : Bool
  shift : BuildWindow.Settings
  parameters : ℕ
  radius : ℚ
  deriving DecidableEq, Repr

structure Request where
  base : Base
  config : Config
  deriving DecidableEq, Repr

inductive Action | hit | table | both
  deriving DecidableEq, Repr

def route (old q : Request) : Action :=
  if old.base = q.base then
    if old.config = q.config then .hit else .table
  else .both

theorem routes (old q : Request) :
    (route old q = .hit ↔ old = q) ∧
    (route old q = .table ↔ old.base = q.base ∧ old.config ≠ q.config) ∧
    (route old q = .both ↔ old.base ≠ q.base) := by
  cases old; cases q
  simp only [route,Request.mk.injEq]
  split_ifs <;> simp_all

theorem different_width {a b : Request} (h : a.base.counterBits ≠ b.base.counterBits ∨
    a.base.workingBits ≠ b.base.workingBits ∨ a.base.conversion ≠ b.base.conversion) :
    route a b = .both := by
  rw [(routes ..).2.2]
  intro eq
  simp [eq] at h

variable {O T : Type}

structure Producer (O T : Type) where
  generate : Base → O
  construct : O → Config → T

structure Entry (O T : Type) where
  key : Request
  token : ℕ
  orbit : O
  table : T

def fresh (f : Producer O T) (q : Request) (token : ℕ) : Entry O T :=
  let o := f.generate q.base
  ⟨q,token,o,f.construct o q.config⟩

def Valid (f : Producer O T) (e : Entry O T) := e = fresh f e.key e.token

def next (old : Request) (token : ℕ) (q : Request) :=
  if old = q then token else token+1

def prepare (f : Producer O T) (e : Entry O T) (q : Request) : Entry O T :=
  match route e.key q with
  | .hit => e
  | .table => ⟨q,e.token+1,e.orbit,f.construct e.orbit q.config⟩
  | .both => fresh f q (e.token+1)

theorem prepare_eq {f : Producer O T} {e : Entry O T} (ok : Valid f e) (q : Request) :
    prepare f e q = fresh f q (next e.key e.token q) := by
  unfold prepare next
  split
  · rename_i pass
    have eq := (routes ..).1.mp pass
    rw [ite_eq_left eq,← eq]
    exact ok
  · rename_i pass
    have same := ((routes ..).2.1.mp pass).1
    have changed := ((routes ..).2.1.mp pass).2
    have ne : e.key ≠ q := fun h => changed (congrArg Request.config h)
    have o : e.orbit = f.generate q.base := by
      rw [← same]
      exact congrArg Entry.orbit ok
    rw [ite_eq_right ne,o]
    rfl
  · rename_i pass
    have ne := (routes ..).2.2.mp pass
    rw [ite_eq_right (fun h => ne (congrArg Request.base h))]

-- An old upload can never become current again merely by switching
-- back to a previous algorithm. Model publication as atomic, serial
-- and nonwrapping. A failed construction keeps the old entry intact.
theorem sequence_eq {f : Producer O T} {e : Entry O T} (ok : Valid f e) (qs : List Request) :
    let out := qs.foldl (prepare f) e
    Valid f out ∧ e.token ≤ out.token ∧
      (out.token = e.token ↔ ∀ q ∈ qs, q = e.key) := by
  induction qs generalizing e with
  | nil => simp [ok]
  | cons q qs ih =>
    simp only [List.foldl_cons,prepare_eq ok]
    let n := next e.key e.token q
    have later := ih (e := fresh f q n) rfl
    simp only [fresh] at later ⊢
    obtain ⟨valid,mono,stable⟩ := later
    refine ⟨valid,?_,?_⟩
    · exact le_trans (show e.token ≤ n by unfold n next; split <;> omega) mono
    · by_cases h : e.key = q
      · have eq : n = e.token := ite_eq_left h
        rw [eq] at stable
        simpa only [List.forall_mem_cons,h,eq,eq_self,true_and,next,ite_true] using stable
      · have eq : n = e.token+1 := ite_eq_right h
        simp only [List.forall_mem_cons,Ne.symm h,false_and,iff_false]
        exact (lt_of_lt_of_le (by omega : e.token < n) mono).ne'

-- Charge every lookup and every extra lifetime/copy. The old and new
-- schemes pay exactly the same table-build and whole-upload costs.
theorem savings (common queries tableChanges cold orbit lookup retention : ℕ) :
    common+cold*orbit+queries*lookup+retention < common+(cold+tableChanges)*orbit ↔
    queries*lookup+retention < tableChanges*orbit := by
  rw [add_mul]
  omega

theorem peak (limit pinned oldTable newTable orbit : ℕ) (fits : pinned+oldTable+orbit ≤ limit) :
    pinned+oldTable+orbit+newTable ≤ limit ↔ newTable ≤ limit-(pinned+oldTable+orbit) := by omega

-- Hit rate in parts per thousand of *cold* requests, at a common
-- workload. Retained costs are present on hits as well as misses.
-- A result above 1000 is an infeasible hit rate, while none means
-- there is no positive credit. Do not cap an impossible quote at 1000.
def need (whole credit overhead : ℕ) : Option ℕ :=
  if credit = 0 then none else some ((50*whole+1000*overhead+credit-1)/credit)

theorem minimum {whole credit overhead rate : ℕ}
    (q : need whole credit overhead = some rate) (hits : ℕ) :
    50*whole+1000*overhead ≤ hits*credit ↔ rate ≤ hits := by
  unfold need at q
  split at q
  · contradiction
  · rename_i pos
    cases q
    have h : (50*whole+1000*overhead+credit-1)/credit < hits+1 ↔
        50*whole+1000*overhead+credit-1 < (hits+1)*credit :=
      Nat.div_lt_iff_lt_mul (by omega)
    rw [Nat.add_mul,one_mul] at h
    omega

-- The transfer scenario credits preparation only. A heavier rebuild
-- may wipe out the entire advantage. Equality leaves no headroom.
def credit (cold retained rebuild : ℕ) := cold-(retained+rebuild)

theorem too_large (cold retained rebuild : ℕ) :
    credit cold retained rebuild = 0 ↔ cold ≤ retained+rebuild := by
  unfold credit
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.Reuse
