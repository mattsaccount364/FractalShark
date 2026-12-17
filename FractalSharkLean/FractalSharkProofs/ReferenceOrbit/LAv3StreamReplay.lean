module
public import FractalSharkProofs.ReferenceOrbit.LAv3TailStream
public import FractalSharkProofs.ReferenceOrbit.LAv3PairDispatch
import Mathlib.Tactic.Linarith

/-! Coupled replay of an ordinary indexed tail and a screened tail
with a bounded sequential reader. The observable result records the
actual attempted reference indices as well as the accepted count. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.StreamReplay
open TailStream
variable {α β : Type}

structure Rules (α β : Type) where
  advance : α → β → β
  combine : α → β → β
  inside : β → Bool
  rebase : β → β → Bool
  skip : α → β → Bool
  sound : ∀ z d, skip z d = true → inside (combine z d) = true ∧ rebase (combine z d) d = false

/-- These are control-flow choices after reading the successor. -/
inductive Branch (β : Type) where
  | escape
  | stop
  | reset (d : β)
  | keep

def full (r : Rules α β) (last finished : Bool) (z : α) (d : β) : Branch β :=
  let v := r.combine z d
  if r.inside v then
    if finished then .stop
    else if last || r.rebase v d then .reset v
    else .keep
  else .escape

def fast (r : Rules α β) (last finished : Bool) (z : α) (d : β) : Branch β :=
  if !last && r.skip z d then (if finished then .stop else .keep)
  else full r last finished z d

theorem branch (r : Rules α β) (last finished : Bool) (z : α) (d : β) :
    fast r last finished z d = full r last finished z d := by
  by_cases test : r.skip z d = true
  · obtain ⟨h,k⟩ := r.sound z d test
    cases last <;> simp [fast,full,test,h,k]
  · simp [fast,test]

theorem terminal (r : Rules α β) (z : α) (d : β) (ok : r.inside (r.combine z d)) :
    fast r true false z d = .reset (r.combine z d) ∧ fast r true true z d = .stop := by
  simp [fast,full,ok]

structure Output where
  refs : List ℕ
  accepted : ℕ
  escaped : Bool

def prepend (i : ℕ) (out : Output) : Output :=
  ⟨i :: out.refs,out.accepted+1,out.escaped⟩

variable (r : Rules α β) (t : Table α)

/-- Indexed reference semantics. Each attempt reads one successor,
including a failing attempt which does not contribute to the count. -/
def indexed : ℕ → ℕ → β → Output
  | 0,_,_ => ⟨[],0,false⟩
  | n+1,i,d =>
    let a := r.advance (t.sample i) d
    match full r (decide (t.entries ≤ i+2)) (decide (n = 0)) (t.sample (i+1)) a with
    | .escape => ⟨[i+1],0,true⟩
    | .stop => ⟨[i+1],1,false⟩
    | .reset x => prepend (i+1) (indexed n 0 x)
    | .keep => prepend (i+1) (indexed n (i+1) a)

/-- Actual read order with a checked lookahead, a pre-initialized
reset workspace, and a shortcut allowed only with a live successor. -/
def streamed (origin : Cursor α) : ℕ → Cursor α → β → Output
  | 0,_,_ => ⟨[],0,false⟩
  | n+1,w,d =>
    let a := r.advance w.z d
    let v := read t w
    match fast r (decide (t.entries ≤ v.index+1)) (decide (n = 0)) v.z a with
    | .escape => ⟨[v.index],0,true⟩
    | .stop => ⟨[v.index],1,false⟩
    | .reset x => prepend v.index (streamed origin n origin x)
    | .keep => prepend v.index (streamed origin n v a)

theorem continueLive {z : α} {d : β} {i : ℕ} {done : Bool}
    (h : full r (decide (t.entries ≤ i+2)) done z d = .keep) :
    i+2 < t.entries := by
  by_contra! late
  simp [full,late] at h
  split_ifs at h

theorem same (origin : Cursor α) (v₀ : Valid t origin) (z₀ : origin.index = 0)
    (entries : 1 < t.entries) (fuel : ℕ) (w : Cursor α) (v : Valid t w)
    (live : w.index+1 < t.entries) (d : β) :
    streamed r t origin fuel w d = indexed r t fuel w.index d := by
  induction fuel generalizing w d with
  | zero => rfl
  | succ n ih =>
    have good := TailStream.advance v live
    have j := readIndex t w
    simp only [streamed,indexed,branch,v.equal,good.equal,j]
    cases h : full r (decide (t.entries ≤ w.index+2)) (decide (n = 0))
        (t.sample (w.index+1)) (r.advance (t.sample w.index) d) with
    | escape => rfl
    | stop => rfl
    | reset x =>
      have e := ih origin v₀ (by omega) x
      rw [z₀] at e
      simp only [e]
    | keep =>
      have stay := continueLive r t h
      have e := ih (read t w) good (by omega) (r.advance (t.sample w.index) d)
      rw [j] at e
      simp only [e]

theorem bounds (fuel i : ℕ) (d : β) :
    let out := indexed r t fuel i d
    out.accepted ≤ fuel ∧ out.refs.length = out.accepted + out.escaped.toNat := by
  induction fuel generalizing i d with
  | zero => simp [indexed]
  | succ n ih =>
    simp only [indexed]
    split
    · simp
    · simp
    · rename_i e _
      have := ih 0 e
      simp [prepend] at *
      omega
    · have := ih (i+1) (r.advance (t.sample i) d)
      simp [prepend] at *
      omega

/-- Construct the sound shortcut from the paired guard and local
rounding budget. The comparator here acts on decoded squared norms.
PairScreen.decisions separately handles ordered normalized word pairs. -/
noncomputable def paired (a : ScalarRebase.Arithmetic) (offset : ℂ)
    (test : ℂ → ℂ → Bool)
    (safe : ∀ z d, test z d = true →
      ∃ e : ℤ, PairScreen.Pass z d e ∧ FastTail.Accuracy a z d (2^e)) :
    Rules ℂ ℂ where
  advance z d := a.update z d offset
  combine := a.reconstruct
  inside x := decide (a.normSq x ≤ 256)
  rebase x d := decide (a.normSq x < a.normSq d)
  skip := test
  sound := by
    intro z d h
    obtain ⟨e,p,q⟩ := safe z d h
    obtain ⟨cap,gap,pos⟩ := PairScreen.margins p q
    simp only [decide_eq_true_eq,decide_eq_false_iff_not]
    constructor <;> linarith

/-- Combine an observed AT prefix with the entire downstream walk.
The shared handoff can do any deterministic LA traversal. If it can
leave zero fuel its cursor may instead be the reset origin. No table
read occurs in that case. -/
structure Handoff (t : Table α) (β : Type) where
  count : ℕ
  cursor : Cursor α
  delta : β
  valid : Valid t cursor
  live : cursor.index+1 < t.entries

theorem pixel (origin : Cursor α) (v₀ : Valid t origin) (z₀ : origin.index = 0)
    (entries : 1 < t.entries) (step : PairArithmetic.Key → Option PairArithmetic.Key)
    (initial : PairArithmetic.Key) (cap len : ℕ)
    (handoff : ℕ → PairArithmetic.Key → Handoff t β)
    (bounded : ∀ n x, (handoff n x).count ≤ cap) :
    let p := Online.plain step (cap/len) initial
    let q := Online.online step PairArithmetic.matchesKey (cap/len) 0 0 initial initial
    let a := handoff (p.1*len) p.2
    let b := handoff (q.1*len) q.2
    let old := indexed r t (cap-a.count) a.cursor.index a.delta
    let new := streamed r t origin (cap-b.count) b.cursor b.delta
    new = old ∧ b.count+new.accepted = a.count+old.accepted ∧ b.count+new.accepted ≤ cap := by
  intro p q a b old new
  have agree : b = a := PairArithmetic.repeated step initial cap len handoff
  have eq : new = old := by
    unfold new old
    rw [agree,same r t origin v₀ z₀ entries _ _ a.valid a.live]
  have room : a.count ≤ cap := bounded _ _
  have h : old.accepted ≤ cap-a.count := (bounds r t (cap-a.count) a.cursor.index a.delta).1
  rw [eq,agree]
  exact ⟨rfl,rfl,by omega⟩

end FractalSharkProofs.ReferenceOrbit.LAv3.StreamReplay
