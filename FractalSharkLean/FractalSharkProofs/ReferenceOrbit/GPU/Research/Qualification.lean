module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Published
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Candidate contracts with the same observable boundary as the production
arithmetic. All prices within an inequality use one unit. No price is
inferred from a butterfly count or transferred between grid shapes. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
open FusedCarry Spectral Products Published
open Montgomery (prime)

def digitLimit (signed : Bool) (w : ℕ) := if signed then 2^(w-1) else 2^w-1
def digits (signed : Bool) (w n x : ℕ) :=
  let a := packDigits (2^w) n x
  if signed then RadixWindow.recode (2^(w-1)) 0 a else a

theorem packed {w n x : ℕ} (hw : 0 < w) (h : x < (2^w)^n) (signed : Bool) :
    let a := digits signed w n x
    decode (2^w) a = x ∧ Bounded a (digitLimit signed w) ∧ a.length = n+signed.toNat := by
  cases signed
  · simpa [digits,digitLimit] using pack_spec (by positivity : 0 < (2:ℕ)^w) n x h
  · have e : (2:ℕ)*2^(w-1) = 2^w := by rw [Nat.mul_comm,← pow_succ,Nat.sub_add_cancel hw]
    have ok := RadixWindow.encode (2^(w-1)) n x (by positivity) (by rw [e]; exact h)
    have z : (2:ℤ)*2^(w-1) = 2^w := by exact_mod_cast e
    simpa [digits,digitLimit,e,z] using ok

-- Headroom is computed on padded support including the terminal carry.
-- Source signs may be applied after recoding without increasing the bound.
def source (s w n x : ℕ) (signed negative : Bool) (hw : 0 < w) (h : x < (2^w)^n) :
    Source s (n+signed.toNat) (digitLimit signed w) :=
  let a := digits signed w n x
  let packedSource : Source s (n+signed.toNat) (digitLimit signed w) :=
    ⟨a,forward s a,(packed hw h signed).2.2.le,(packed hw h signed).2.1,fun _ => rfl⟩
  if negative then packedSource.neg else packedSource

theorem sourceValue (s w n x : ℕ) (signed negative : Bool) (hw : 0 < w) (h : x < (2^w)^n) :
    decode (2^w) (source s w n x signed negative hw h).words =
      if negative then -(x:ℤ) else x := by
  have e : decode (2^w) (digits signed w n x) = x := (packed hw h signed).1
  cases negative
  · exact e
  · exact (decodeNeg _ _).trans (congrArg Neg.neg e)

-- The four real products here specify the decoded derivative. The
-- frequency-domain Gauss combination is equivalent by OperandPlan.gauss.
variable {w s m u : ℕ}
def tangent (a : Published.Frame w s m u) (b d : Source s m u)
    (q : ParallelOrbit.Schedule) (shift : ℕ) (one : ℤ) :=
  (publish q w shift one (((product a.x b a.support).add (product a.y d a.support).neg).twice),
   publish q w shift 0 (((product a.x d a.support).add (product a.y b a.support)).twice))

theorem derivative (a : Published.Frame w s m u) (b d : Source s m u)
    (q : ParallelOrbit.Schedule) (shift : ℕ) (one : ℤ)
    (safe : 4*m*(u*u) ≤ (prime-1)/2) :
    let x := decode (2^w) a.x.words
    let y := decode (2^w) a.y.words
    let v := decode (2^w) b.words
    let t := decode (2^w) d.words
    tangent a b d q shift one =
      (2*(x*v-y*t)*2^shift+one,2*(x*t+y*v)*2^shift) := by
  rw [Nat.mul_assoc] at safe
  have room : (m*(u*u)+m*(u*u))+(m*(u*u)+m*(u*u)) ≤ (prime-1)/2 := by omega
  unfold tangent
  rw [component q _ _ _ a.width a.lo a.hi room,component q _ _ _ a.width a.lo a.hi room]
  simp only [Stream.twice,Stream.add,Stream.neg,product,decodeAdd,decodeNeg,product_value_radix]
  congr 1 <;> ring

def localSchedule : ParallelOrbit.Schedule := ⟨fun xs => [xs],fun xs => by simp⟩

theorem localExact (a : Published.Frame w s m u) (b d : Source s m u)
    (q : ParallelOrbit.Schedule) (shift : ℕ) (one : ℤ) (safe : 4*m*(u*u) ≤ (prime-1)/2) :
    (a.execute localSchedule,tangent a b d localSchedule shift one) =
    (a.execute q,tangent a b d q shift one) := by
  rw [step,step,derivative _ _ _ _ _ _ safe,derivative _ _ _ _ _ _ safe]

-- Instead of asking the exact result for its binade, guess an exponent
-- from the head. Reject any ambiguity in sign, leading bit or retained word.
def attempt (bits shift : ℕ) (head radius : ℤ) : Option ℤ :=
  (Dispatch.cell (2^shift) (2^(bits-1)) head radius).map (· * (2:ℤ)^shift)

theorem highRepair (bits shift : ℕ) (pos : 0 < bits) (head radius x : ℤ)
    (err : |x-head| ≤ radius) :
    (attempt bits shift head radius).getD (Production.normalize bits x) =
      Production.normalize bits x := by
  let low := (2:ℕ)^(bits-1)*2^shift
  have lo : 0 < low := by unfold low; positivity
  have d : (2:ℕ)^(bits-1+shift) = low := pow_add ..
  unfold attempt
  cases hit : Dispatch.cell (2^shift) (2^(bits-1)) head radius with
  | none => rfl
  | some v =>
    have eq := Dispatch.normalized (by positivity : 0 < (2:ℕ)^shift)
      (by positivity : 0 < (2:ℕ)^(bits-1)) err
    rw [hit,Option.getD_some] at eq
    simp only [Option.map_some,Option.getD_some,eq,Production.normalize]
    by_cases zero : x = 0
    · simp [zero,Dispatch.chop]
    have inside : low ≤ x.natAbs ∧ x.natAbs < 2*low := by
      rw [abs_le] at err
      unfold Dispatch.cell at hit
      dsimp only at hit
      change (2:ℕ)^(bits-1)*2^shift ≤ _ ∧ _ < 2*((2:ℕ)^(bits-1)*2^shift)
      split_ifs at hit <;> omega
    have log : x.natAbs.log2 = bits-1+shift := by
      rw [Nat.log2_eq_iff (by omega),pow_succ,d,Nat.mul_comm low]
      exact inside
    rw [log,show bits-1+shift+1-bits = shift by omega]
    push_cast
    rfl

-- Four 64-bit transform tiles, two 128-entry twiddle caches, four
-- signed carry arrays, four 32-bit state arrays and one token per
-- stream and partition. Additional live storage is charged explicitly.
def bytes (n words active tokens extra : ℕ) :=
  8*(4*n+2*128)+32*words+16*active+16*tokens+extra

def eligible (n words active tokens extra budget : ℕ) :=
  decide (0 < n ∧ n ≤ 1024 ∧ bytes n words active tokens extra ≤ budget)

theorem memory {n words active tokens extra budget : ℕ}
    (ok : eligible n words active tokens extra budget = true) :
    n ≤ 1024 ∧ 32*n+2048+32*words+16*active+16*tokens+extra ≤ budget := by
  have h := of_decide_eq_true ok
  unfold bytes at h
  omega

-- With one persistent cooperative launch, failure to stay local costs
-- a transition and a complete fallback. Joint pricing also covers repairs
-- and early certification. Saved work counts each replaced unit once.
def qualifies (total saved attempted trial failures replay setup : ℕ) :=
  decide (saved ≤ total ∧ 100*(total-saved+attempted*trial+failures*replay+setup) ≤ 95*total)

theorem budget (total saved attempted trial failures replay setup : ℕ) (ok : saved ≤ total) :
    qualifies total saved attempted trial failures replay setup = true ↔
      5*total+100*(attempted*trial+failures*replay+setup) ≤ 100*saved := by
  simp only [qualifies,decide_eq_true_eq,ok,true_and]
  omega

theorem ceiling (total saved attempted trial failures replay setup : ℕ)
    (ok : saved ≤ total) (active : 0 < attempted) :
    qualifies total saved attempted trial failures replay setup = true ↔
      (DecisionCosts.cap total (total-saved+failures*replay+setup) attempted).any (trial ≤ ·) = true := by
  rw [DecisionCosts.priced _ _ _ _ active]
  simp only [qualifies,decide_eq_true_eq,ok,true_and]
  omega

-- Evaluate parent rows in parallel only after ordered child ranges are
-- known. No reassociation of rounded operations within a parent is allowed.
theorem parents {A S B : Type} (step : S → A → S) (finish : S → B)
    (seed : S) (ranges : List (List (List A))) (sentinel : B) :
    (ranges.map (fun parts => finish ((parts.map (RowPlan.summary step)).foldl
      (fun q f => f q) seed))) ++ [sentinel] =
    (ranges.map (fun parts => finish (RowPlan.summary step parts.flatten seed))) ++ [sentinel] := by
  congr 1
  exact List.map_congr_left fun parts _ => RowPlan.chunks step finish seed parts

-- Only share an exact prefix. Determine its validity on decoded inputs,
-- including the reference and all construction metadata consumed in a row.
theorem reuse {A S B : Type} (step : S → A → S) (finish : S → B) (seed : S)
    (old new : List A) (cut : ℕ) (same : old.take cut = new.take cut) :
    finish (RowPlan.summary step (new.drop cut) (RowPlan.summary step (old.take cut) seed)) =
      finish (RowPlan.summary step new seed) := by
  rw [same,← Function.comp_apply (f := RowPlan.summary step (new.drop cut)),
    ← RowPlan.concatenate,List.take_append_drop]

-- Conditional on the archived 640 ms pass proxy applying to all five
-- early passes. The complete denominator includes final certification.
theorem newton :
    qualifies 5626000 3200000 5 583740 0 0 0 = true ∧
    qualifies 5626000 3200000 5 583741 0 0 0 = false ∧
    qualifies 5626000 640000 1 358700 0 0 0 = true ∧
    qualifies 5626000 640000 1 661000 0 0 0 = false := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
