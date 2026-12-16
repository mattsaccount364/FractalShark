module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.SignedStream
import Mathlib.Tactic.Ring

/-! Complete the lower-endpoint refinement. Align the constant to the
product before the carry. Preserve its low residue for normalization,
including the borrow from a negative constant. Do not left-shift a
nearly full accumulator by up to 31 more bits. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFinish
open AlignedHigh (Line join Cut)
open FusedCarry SignedStream
open TileStream (bounded)

-- The constant may have more words than a product operand. q here is
-- the capacity reserved for the signed upper part of the constant.
def signed (q : ℕ) (x : ℤ) :=
  let a := TileStream.digits q |x|
  if x < 0 then negate a else a

theorem constant (q : ℕ) (x : ℤ) (fit : |x| < base^q) :
    value (signed q x) = x ∧ bounded (signed q x) (base-1) := by
  have eq := TileStream.expand (abs_nonneg _) fit
  have ok := TileStream.digit_bound q |x|
  unfold signed
  split
  · exact ⟨by rw [negative,eq,abs_of_neg ‹_›,neg_neg],neg_bound ok⟩
  · exact ⟨by rw [eq,abs_of_nonneg (not_lt.mp ‹_›)],ok⟩

def upper (l : Line) := l.addend/2^l.shift
def restore (l : Line) (n : ℤ) := n*2^l.shift+l.addend%2^l.shift

theorem alignment (l : Line) (v : ℤ) : restore l (v+upper l) = join l v := by
  unfold restore upper join
  rw [add_mul,mul_comm (_ / _ : ℤ),add_assoc,add_comm (2^l.shift * _),Int.emod_add_mul_ediv]

def inject (w k j : ℕ) := List.replicate ((k+1)*w) (0:ℤ) ++ [-(j:ℤ)]

theorem bias (w k j : ℕ) :
    value (inject w k j) = -(↑j*HeadTiles.block (32*w) k) := by
  rw [inject,value_shift,value,value,HeadTiles.block,show base = 2^32 by decide,
    ← pow_mul,Nat.mul_comm (k+1),Nat.mul_assoc]
  ring

def fused (w k q : ℕ) (l : Line) (v : Stream) :=
  addLimbs (addLimbs v.body (signed q (upper l))) (inject w k v.bias)

theorem fused_eq {w k m n : ℕ} {s : EndpointSpan.Span} {t : Stream}
    (h : Encodes w k m n s t) {q : ℕ} {l : Line} (fit : |upper l| < base^q) :
    value (fused w k q l t) = s.low + upper l := by
  rw [fused,value_add,value_add,(constant _ _ fit).1,bias,h.correct]
  ring

theorem safe {w k m n : ℕ} {s : EndpointSpan.Span} {t : Stream}
    (h : Encodes w k m n s t) (count : n ≤ 6) (tiles : k ≤ m)
    {q : ℕ} {l : Line} (fit : |upper l| < base^q) :
    bounded (fused w k q l t) (WideCarry.limit m) := by
  have body : bounded t.body (6*(m:ℤ)*(base-1)^2) := by
    intro x hx
    refine (h.fits x hx).trans (mul_le_mul_of_nonneg_right ?_ (sq_nonneg _))
    exact mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have adj : bounded (inject w k t.bias) (6*(m:ℤ)) := by
    refine TileStream.pad _ (by positivity) ?_
    intro x hx
    have small := h.range.trans (h.room.trans (Nat.mul_le_mul count tiles))
    simp only [List.mem_singleton] at hx
    rw [hx,abs_neg,abs_of_nonneg (by positivity)]
    omega
  exact TileStream.add (by unfold base; positivity) (by positivity)
    (TileStream.add (by positivity) (by decide) body (constant _ _ fit).2) adj

-- A final zero column supplies the missing partner of an odd word.
-- Keep the signed terminal carry even when the partner emits all ones.
def pair : List ℤ → List (ℤ × ℤ)
  | [] => []
  | [x] => [(x,0)]
  | x::y::xs => (x,y)::pair xs

theorem pairs (xs : List ℤ) : value (WideCarry.columns (pair xs)) = value xs := by
  induction xs using pair.induct with
  | case1 => rfl
  | case2 x => simp [pair,WideCarry.columns,value]
  | case3 x y xs ih =>
    change x+base*(y+base*value (WideCarry.columns (pair xs))) = x+base*(y+base*value xs)
    rw [ih]

theorem all_safe {xs : List ℤ} {m : ℕ} (h : bounded xs (WideCarry.limit m)) :
    ∀ z ∈ pair xs, WideCarry.safe m z.1 ∧ WideCarry.safe m z.2 := by
  induction xs using pair.induct with
  | case1 => simp [pair]
  | case2 x =>
    have pos : 0 ≤ WideCarry.limit m := by unfold WideCarry.limit base; positivity
    simp only [pair,List.forall_mem_singleton]
    exact ⟨h _ (by simp),by simpa [WideCarry.safe] using pos⟩
  | case3 x y xs ih =>
    obtain ⟨a,b⟩ := List.forall_mem_cons.mp h
    obtain ⟨b,c⟩ := List.forall_mem_cons.mp b
    exact List.forall_mem_cons.mpr ⟨⟨a,b⟩,ih c⟩

def total (m : ℕ) (xs : List ℤ) :=
  let ps := pair xs
  let cols := WideCarry.columns ps
  value (carryAll 0 cols).1 + base^cols.length * (WideCarry.summary m ps).apply 0

theorem exact_total {m : ℕ} {xs : List ℤ} (width : m ≤ 2^20)
    (h : bounded xs (WideCarry.limit m)) : total m xs = value xs := by
  have v : WideCarry.valid m 0 := by simpa [WideCarry.valid] using (WideCarry.capacity width).1
  simpa only [total,pairs,add_zero] using WideCarry.conservation width (pair xs) 0 v (all_safe h)

theorem endpoint {w k m n : ℕ} {s : EndpointSpan.Span} {t : Stream}
    (h : Encodes w k m n s t) (count : n ≤ 6) (tiles : k ≤ m)
    (width : m ≤ 2^20) {q : ℕ} {l : Line} (fit : |upper l| < base^q) :
    restore l (total m (fused w k q l t)) = join l s.low := by
  rw [exact_total width (safe h count tiles fit),fused_eq h fit,alignment]

-- The check consumes only the carried lower value and the small
-- uncertainty count, so the same exact-repair theorem applies.
theorem checked {w k m n : ℕ} {s : EndpointSpan.Span} {t : Stream}
    (h : Encodes w k m n s t) (count : n ≤ 6) (tiles : k ≤ m)
    (width : m ≤ 2^20) {q : ℕ} {l : Line} (fit : |upper l| < base^q)
    (c : Cut) (limit bits : ℕ) :
    let z := restore l (total m (fused w k q l t))
    (if s.units == 0 || GuardWindow.clear limit bits (EndpointSpan.exponent c l s) z
      then some (NativeWord.pack bits l.e z) else none) = EndpointSpan.check limit bits c l s := by
  rw [endpoint h count tiles width fit]
  rfl

-- A device implementation computes 'units' with SignedStream.units
-- and additions, without evaluating the mathematical high endpoint.
def guarded (w k m q limit bits units : ℕ) (t : Stream) (l : Line) :=
  let z := restore l (total m (fused w k q l t))
  let e := units.log2+1+(32*w*(k+1)+l.shift)
  if units == 0 || GuardWindow.clear limit bits e z
    then some (NativeWord.pack bits l.e z) else none

theorem accepts {w k m n : ℕ} {s : EndpointSpan.Span} {t : Stream}
    (h : Encodes w k m n s t) (count : n ≤ 6) (tiles : k ≤ m)
    (width : m ≤ 2^20) {q : ℕ} {l : Line} (fit : |upper l| < base^q)
    {limit bits : ℕ} {v : NativeWord.Word} {x : ℤ} (valid : (EndpointSpan.box (cut w k) s).has x)
    (yes : guarded w k m q limit bits s.units t l = some v) :
    v = NativeWord.pack bits l.e (join l x) := by
  apply EndpointSpan.correct (limit := limit) valid
  exact (checked h count tiles width fit (cut w k) limit bits).symm.trans yes

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFinish
