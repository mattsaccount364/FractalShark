module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.TileStream
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointSpan
import Mathlib.Tactic.Ring

/-! Refinement of the lower endpoint in EndpointSpan to signed direct
product columns. Each product contributes a signed head and a small
multiple of the guard unit. Subtraction reverses both slope and bias. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.SignedStream
open AlignedHigh (Cut)
open FusedCarry HeadTiles
open EndpointSpan (Span)
open TileStream (bounded)

def negate (xs : List ℤ) := xs.map (-·)

theorem negative (xs : List ℤ) : value (negate xs) = -value xs := by
  induction xs with
  | nil => simp [negate,value]
  | cons x xs ih => simp only [negate,List.map_cons,value] at *; rw [ih]; ring

theorem neg_bound {a : ℤ} {xs : List ℤ} (ok : bounded xs a) : bounded (negate xs) a := by
  intro v h
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp h
  simpa using ok x hx

def sign (x y : ℤ) (xs : List ℤ) := if x < 0 ↔ y < 0 then xs else negate xs

theorem absolute {u x : ℤ} (h : x%u = 0) : |x|%u = 0 := by
  apply Int.emod_eq_zero_of_dvd
  have d := Int.dvd_of_emod_eq_zero h
  rcases le_total 0 x with hx | hx
  · rwa [abs_of_nonneg hx]
  · rw [abs_of_nonpos hx]; exact d.neg_right

def cut (w k : ℕ) : Cut := ⟨32*w,k,.ordinary⟩

structure Stream where
  body : List ℤ
  bias : ℕ
  deriving Repr

-- count includes repeated products (the factor 2 on a slope).
-- The injection into a SINGLE column is always nonpositive for a
-- lower endpoint, even for subtraction of a negative product.
structure Encodes (w k m count : ℕ) (s : Span) (t : Stream) : Prop where
  range : t.bias ≤ s.units
  room : s.units ≤ count*k
  fits : bounded t.body ((count:ℤ)*m*(base-1)^2)
  correct : s.low = value t.body - t.bias*block (32*w) k

-- Compute the bias from operand bits alone. The guard must not
-- require an auxiliary multiplication to discover its own radius.
def units (w k : ℕ) (x y : ℤ) :=
  let u := block (32*w) k
  if x%u = 0 ∨ y%u = 0 then 0 else k

theorem radius (w k : ℕ) (x y : ℤ) : units w k x y = (EndpointSpan.mul (cut w k) x y).units := by
  simp only [units,cut,EndpointSpan.mul]
  split_ifs <;> simp_all
  by_cases same : x < 0 ↔ y < 0 <;> simp [same]

def product (w k m : ℕ) (x y : ℤ) : Stream :=
  let body := TileStream.columns w m k m |x| |y|
  let j := units w k x y
  ⟨sign x y body,if x < 0 ↔ y < 0 then 0 else j⟩

theorem leaf {w k m : ℕ} {x y : ℤ} (fit : k*w ≤ m)
    (a : |x| < base^m) (b : |y| < base^m) :
    Encodes w k m 1 (EndpointSpan.mul (cut w k) x y) (product w k m x y) := by
  have eq := TileStream.realizes fit fit (abs_nonneg _) (abs_nonneg _) a b
  have bound := TileStream.peak fit m |x| |y|
  have exactHead (h : x%block (32*w) k = 0 ∨ y%block (32*w) k = 0) :
      value (sign x y (TileStream.columns w m k m |x| |y|)) = x*y := by
    have e := eq.trans (TileStream.zero_tail _ _ _ _ (h.imp absolute absolute))
    unfold sign
    split
    · rename_i same
      rw [e]
      by_cases t : x < 0
      · rw [abs_of_neg t,abs_of_neg (same.mp t),neg_mul_neg]
      · rw [abs_of_nonneg (not_lt.mp t),abs_of_nonneg (not_lt.mp (mt same.mpr t))]
    · rename_i diff
      rw [negative,e]
      by_cases t : x < 0
      · have r : 0 ≤ y := by by_contra! l; exact diff (iff_of_true t l)
        rw [abs_of_neg t,abs_of_nonneg r,neg_mul,neg_neg]
      · have r : y < 0 := by by_contra l; exact diff (iff_of_false t l)
        rw [abs_of_nonneg (not_lt.mp t),abs_of_neg r,mul_neg,neg_neg]
  constructor
  · simp only [product,radius]; split <;> simp
  · simpa [cut] using (EndpointSpan.product (cut w k) x y).2
  · simp only [product,sign,Nat.cast_one,one_mul]
    split
    · exact bound
    · exact neg_bound bound
  · simp only [product,radius,cut,EndpointSpan.mul]
    by_cases l : x%block (32*w) k = 0
    · simp [l,exactHead (Or.inl l),ShortProduct.aligned l]
    by_cases r : y%block (32*w) k = 0
    · simp [l,r,exactHead (Or.inr r),ShortProduct.aligned r,mul_comm y x]
    by_cases same : x < 0 ↔ y < 0
    · simp [l,r,sign,same,eq]
    · simp [l,r,sign,same,negative,eq]
      ring

def add (u v : Stream) : Stream := ⟨addLimbs u.body v.body,u.bias+v.bias⟩
def sub (u v : Stream) (units : ℕ) : Stream :=
  ⟨addLimbs u.body (negate v.body),u.bias+(units-v.bias)⟩

theorem sum {w k m n p : ℕ} {a b : Span} {u v : Stream}
    (x : Encodes w k m n a u) (y : Encodes w k m p b v) :
    Encodes w k m (n+p) (EndpointSpan.plus a b) (add u v) := by
  constructor
  · exact Nat.add_le_add x.range y.range
  · rw [Nat.add_mul]; exact Nat.add_le_add x.room y.room
  · simp only [add,Nat.cast_add,add_mul]
    exact TileStream.add (by positivity) (by positivity) x.fits y.fits
  · simp only [add,EndpointSpan.plus,value_add,x.correct,y.correct,Nat.cast_add]
    ring

theorem difference {w k m n p : ℕ} {a b : Span} {u v : Stream}
    (x : Encodes w k m n a u) (y : Encodes w k m p b v) :
    Encodes w k m (n+p) (EndpointSpan.minus (cut w k) a b) (sub u v b.units) := by
  constructor
  · exact Nat.add_le_add x.range (Nat.sub_le ..)
  · rw [Nat.add_mul]; exact Nat.add_le_add x.room y.room
  · simp only [sub,Nat.cast_add,add_mul]
    exact TileStream.add (by positivity) (by positivity) x.fits (neg_bound y.fits)
  · simp only [sub,EndpointSpan.minus,cut,value_add,negative,x.correct,y.correct,
      Nat.cast_add,Nat.cast_sub y.range]
    ring

theorem doubled {w k m n : ℕ} {s : Span} {u : Stream} (x : Encodes w k m n s u) :
    Encodes w k m (2*n) (EndpointSpan.twice s) (add u u) := by
  rw [two_mul]
  simpa only [EndpointSpan.twice,EndpointSpan.plus,two_mul] using sum x x

end FractalSharkProofs.ReferenceOrbit.GPU.Research.SignedStream
