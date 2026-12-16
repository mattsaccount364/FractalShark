module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelOrbit
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
import Mathlib.Tactic.Ring

/-! From the selected radix through the two inverse spectra, segmented
carry and the published sequence. The arithmetic model accepts aligned
signed digit arrays. The observer may project to any output grid. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Published
open FusedCarry ParallelCarry Spectral Products Production

theorem trialWidth {a : Space} {p : Shape} {w : ℕ} (h : trial a w = some p) :
    p.width = w ∧ p.stage = Plan.stages (2*a.storage).log2 (2*span w a.limbs a.gap-1) := by
  unfold trial at h
  dsimp only at h
  split at h
  · cases h
    exact ⟨rfl,rfl⟩
  · contradiction

theorem selected {a : Space} {p : Shape} {j : ℕ}
    (storage : 2*a.storage = 2^j) (supported : a.maxStage ≤ 25)
    (ok : unsignedPlan a = some p) :
    trial a p.width = some p ∧ p.stage ≤ 25 ∧
    (p.width = 16 ∨ Packing.Digit p.width) ∧ admissible p.width (2^p.stage) = true := by
  have ordinary (h : trial a 16 = some p) :
      trial a p.width = some p ∧ p.stage ≤ 25 ∧
      (p.width = 16 ∨ Packing.Digit p.width) ∧ admissible p.width (2^p.stage) = true := by
    rw [(trialWidth h).1]
    have hi := (planned h).2.1.trans supported
    refine ⟨h,hi,.inl rfl,?_⟩
    have := Nat.pow_le_pow_right (by decide : 0 < 2) hi
    simp only [admissible,decide_eq_true_eq]
    unfold Montgomery.prime
    omega
  unfold unsignedPlan select at ok
  dsimp only at ok
  split at ok
  · rename_i gate
    simp only [Bool.and_eq_true,decide_eq_true_eq] at gate
    cases hw : trial a (Packing.width (2*a.storage)) with
    | none => exact ordinary (by simpa [hw,Option.or] using ok)
    | some wide =>
      simp only [hw,Option.or,Option.some.injEq] at ok
      subst wide
      obtain ⟨w,s⟩ := trialWidth hw
      rw [w]
      have hd := Packing.selected (2*a.storage)
      have e : 2^p.stage ≤ 2*a.storage := by
        conv => rhs; rw [storage]
        apply Nat.pow_le_pow_right (by decide)
        rw [s,Plan.minimal]
        exact ⟨by rw [storage,Nat.log2_two_pow],gate.2.trans_eq storage⟩
      exact ⟨hw,(planned hw).2.1.trans supported,.inr hd,
        Packing.admissible_limit hd (e.trans gate.1.1.1)⟩
  · exact ordinary ok

theorem decodeAdd (b : ℤ) (xs ys : List ℤ) :
    decode b (addLimbs xs ys) = decode b xs + decode b ys := by
  induction xs generalizing ys with
  | nil => simp [addLimbs,decode]
  | cons x xs ih =>
    cases ys with
    | nil => simp [addLimbs,decode]
    | cons y ys => rw [addLimbs,decode,ih,decode,decode]; ring

theorem decodeNeg (b : ℤ) (xs : List ℤ) :
    decode b (xs.map ((-1:ℤ)*·)) = -decode b xs := by
  induction xs with
  | nil => simp [decode]
  | cons x xs ih => rw [List.map_cons,decode,ih,decode]; ring

theorem safe16 (xs linear : List ℤ) (o : ℕ)
    (h : ∀ x ∈ xs, x.natAbs < 2^64) (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) :
    Safe (addLimbs (Packing.limbs 16 o xs) linear) := by
  have eq : Packing.limbs 16 o xs = productLimbs o xs := by
    clear h
    induction xs generalizing o with
    | nil => rfl
    | cons x xs ih => rw [Packing.limbs,productLimbs,ih]
  rw [eq]
  exact safe_gather _ _ _ h hl

variable {s m u w : ℕ}
abbrev Source (s m u : ℕ) := Stream s m u ((Field.inputScale s : K) * Montgomery.radix)

-- Tighten the generic output bound to the active digit count. This
-- matters for the extra sign digit of a centered representation.
def product (x y : Source s m u) (fit : m + (m-1) ≤ 2^s) : Output s (m*(u*u)) where
  words := convolution x.words y.words
  bins k := center (x.bins k) (y.bins k)
  len := (x.mul y fit).len
  small := (x.small.product y.small).weaken (Nat.mul_le_mul_right _ x.len)
  eq := (x.mul y fit).eq

def publish (q : ParallelOrbit.Schedule) (w o : ℕ) (c : ℤ) (a : Output s u) :=
  let recovered := recover s a.words.length a.bins
  let pieces := q.parts (addLimbs (Packing.limbs w o recovered) (ParallelOrbit.linear c))
  value (emit 0 pieces).1 + base^pieces.flatten.length * (emit 0 pieces).2

theorem component (q : ParallelOrbit.Schedule) (o : ℕ) (c : ℤ) (a : Output s u)
    (width : w = 16 ∨ Packing.Gather w) (lo : 1 ≤ s) (hi : s ≤ 25)
    (headroom : u ≤ (Montgomery.prime-1)/2) :
    publish q w o c a = decode (2^w) a.words * 2^o + c := by
  have eq : recover s a.words.length a.bins = a.words := by
    rw [funext a.eq,recover]
    apply List.ext_getElem
    · simp
    intro i _ h
    rw [List.getElem_ofFn,Layout.inversePlan_eq _ _ _ hi]
    apply lift
    · rw [inverse_scaled lo hi a.words a.len (h.trans_le a.len),List.getElem?_eq_getElem h,
        Option.getD_some]
    · exact (a.small _ (List.getElem_mem _)).trans headroom
  have small : ∀ x ∈ a.words, x.natAbs < 2^64 :=
    fun x hx => lt_of_le_of_lt ((a.small x hx).trans headroom) (by decide)
  have safe : Safe (addLimbs (Packing.limbs w o a.words) (ParallelOrbit.linear c)) := by
    rcases width with rfl | hw
    · exact safe16 _ _ _ small (ParallelOrbit.linear_spec c).2
    · exact Packing.safe hw _ _ _ small (ParallelOrbit.linear_spec c).2
  unfold publish
  dsimp only
  rw [eq,segmented _ (by rw [q.ordered]; exact safe) _ (by decide),q.ordered,
    carryAll_value,value_add,Packing.exact,(ParallelOrbit.linear_spec c).1,add_zero]

structure Frame (w s m u : ℕ) where
  x : Source s m u
  y : Source s m u
  offset : ℕ
  cx : ℤ
  cy : ℤ
  support : m + (m-1) ≤ 2^s
  lo : 1 ≤ s
  hi : s ≤ 25
  width : w = 16 ∨ Packing.Gather w
  headroom : m*(u*u)+m*(u*u) ≤ (Montgomery.prime-1)/2

def Frame.execute (a : Frame w s m u) (q : ParallelOrbit.Schedule) :=
  (publish q w a.offset a.cx ((product a.x a.x a.support).add (product a.y a.y a.support).neg),
   publish q w a.offset a.cy (product a.x a.y a.support).twice)

def Frame.ideal (a : Frame w s m u) :=
  let x := decode (2^w) a.x.words
  let y := decode (2^w) a.y.words
  ((x*x-y*y)*2^a.offset+a.cx,2*x*y*2^a.offset+a.cy)

theorem step (a : Frame w s m u) (q : ParallelOrbit.Schedule) :
    a.execute q = a.ideal := by
  unfold Frame.execute Frame.ideal
  rw [component q _ _ _ a.width a.lo a.hi a.headroom,
      component q _ _ _ a.width a.lo a.hi a.headroom]
  simp only [Stream.add,Stream.twice,Stream.neg,product,decodeAdd,decodeNeg,product_value_radix]
  congr 1
  ring

-- The planner reserves the full aligned span even for leading zeroes.
def dispatched {a : Space} {p : Shape} {j : ℕ}
    (storage : 2*a.storage = 2^j) (supported : a.maxStage ≤ 25)
    (ok : unsignedPlan a = some p) (lo : 1 ≤ p.stage)
    (x y : Source p.stage (span p.width a.limbs a.gap) (2^p.width-1))
    (cx cy : ℤ) :
    Frame p.width p.stage (span p.width a.limbs a.gap) (2^p.width-1) := by
  obtain ⟨h,hi,width,room⟩ := selected storage supported ok
  have bound := (planned h).1
  refine ⟨x,y,a.productOffset,cx,cy,by omega,lo,hi,width.imp_right Or.inl,?_⟩
  have sm : span p.width a.limbs a.gap ≤ 2^p.stage := by omega
  have e := Nat.mul_le_mul_right ((2^p.width-1)*(2^p.width-1)) sm
  have r := of_decide_eq_true room
  rw [sq, Nat.mul_assoc] at r
  omega

-- Every successful step may change precision, radix, partition and
-- normalization. A failed issue publishes no further samples.
inductive Job (α : Type)
  | terminal (last : α)
  | direct (next : α)
  | matrix {w s m u : ℕ} (a : Frame w s m u) (store : ℤ × ℤ → α)

def next {α : Type} (q : Option ParallelOrbit.Schedule) : Job α → α
  | .terminal x => x
  | .direct x => x
  | .matrix a store => store (match q with | some r => a.execute r | none => a.ideal)

def run {α β : Type} (issue : ℕ → α → Option (Job α)) (sample : α → β)
    (q : ℕ → Option ParallelOrbit.Schedule) : ℕ → ℕ → α → List β × α
  | 0, _, x => ([],x)
  | n+1,i,x =>
    match issue i x with
    | none => ([],x)
    | some (.terminal last) => ([sample x],last)
    | some job =>
      let tail := run issue sample q n (i+1) (next (q i) job)
      (sample x :: tail.1,tail.2)

theorem trajectory {α β : Type} (issue : ℕ → α → Option (Job α)) (sample : α → β)
    (q : ℕ → ParallelOrbit.Schedule) (n i : ℕ) (x : α) :
    run issue sample (fun k => some (q k)) n i x = run issue sample (fun _ => none) n i x := by
  induction n generalizing i x with
  | zero => rfl
  | succ n ih =>
    rw [run,run]
    cases h : issue i x with
    | none => rfl
    | some job => cases job <;> simp [next,step,ih]

-- The fused lookahead changes when a probe is executed, not the
-- sequence submitted. A terminal sample stops before the successor.
theorem pipeline {α β : Type} (issue : ℕ → α → Option (Job α)) (sample : α → β)
    (q : ℕ → ParallelOrbit.Schedule) (fused : ℕ → Bool) (n i : ℕ) (x : α) :
    let order := Execution.probes fused n
    order = List.range n ∧
    run issue sample (fun k => some (q k)) order.length i x =
      run issue sample (fun _ => none) n i x := by
  simp only [Execution.probe_order,List.length_range,true_and]
  exact trajectory issue sample q n i x

theorem stop {α β : Type} (issue : ℕ → α → Option (Job α)) (sample : α → β)
    (q : ℕ → Option ParallelOrbit.Schedule) (n i : ℕ) (x last : α)
    (terminal : issue i x = some (.terminal last)) :
    run issue sample q (n+1) i x = ([sample x],last) := by rw [run,terminal]

theorem reject {α β : Type} (issue : ℕ → α → Option (Job α)) (sample : α → β)
    (q : ℕ → Option ParallelOrbit.Schedule) (n i : ℕ) (x : α)
    (failure : issue i x = none) :
    run issue sample q (n+1) i x = ([],x) := by rw [run,failure]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Published
