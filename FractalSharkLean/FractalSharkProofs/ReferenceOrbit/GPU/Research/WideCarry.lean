module

public import FractalSharkProofs.ReferenceOrbit.GPU.FusedCarry
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.HeadTiles
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A direct product accumulates 32 by 32 bit products, not pieces of
B16 coefficients. Its carry need not fit the NTT byte transfer. Two
successive columns are enough for a constant or one threshold over the
entire incoming range. No wide concatenation of column sums is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.WideCarry
open FusedCarry

-- m includes sign and exponent-alignment padding. Six products per
-- position cover the doubled Gauss subtraction. The final two units
-- allow a signed affine word and the interval endpoint injection.
def cap (m : ℕ) : ℤ := 6*(m:ℤ)*(base-1)+2
def limit (m : ℕ) : ℤ := 6*(m:ℤ)*(base-1)^2 + (base-1) + 6*m
def safe (m : ℕ) (a : ℤ) := |a| ≤ limit m
def valid (m : ℕ) (c : ℤ) := |c| ≤ cap m

def dot : List (ℤ × ℤ) → ℤ
  | [] => 0
  | (x,y)::xs => x*y+dot xs

theorem partial_sum (xs : List (ℤ × ℤ))
    (digits : ∀ z ∈ xs, |z.1| < base ∧ |z.2| < base) :
    |dot xs| ≤ (xs.length:ℤ)*(base-1)^2 := by
  induction xs with
  | nil => simp [dot]
  | cons z xs ih =>
    obtain ⟨x,y⟩ := z
    obtain ⟨⟨hx,hy⟩,rest⟩ := List.forall_mem_cons.mp digits
    simp only at hx hy
    simp only [dot,List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,one_mul]
    rw [add_comm (_ * _ : ℤ) ((base-1)^2)]
    refine (abs_add_le ..).trans (add_le_add ?_ (ih rest))
    rw [abs_mul,pow_two]
    exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by unfold base; decide)

theorem gather {m : ℕ} {xs : List (ℤ × ℤ)} {affine injection : ℤ}
    (digits : ∀ z ∈ xs, |z.1| < base ∧ |z.2| < base) (length : xs.length ≤ 6*m)
    (a : |affine| < base) (e : |injection| ≤ 6*(m:ℤ)) :
    safe m (dot xs+affine+injection) := by
  have h := partial_sum xs digits
  unfold safe limit
  refine (abs_add_le ..).trans (add_le_add ((abs_add_le ..).trans
    (add_le_add ?_ (by omega))) e)
  exact h.trans (mul_le_mul_of_nonneg_right (by omega) (sq_nonneg _))

theorem capacity {m : ℕ} (width : m ≤ 2^20) :
    0 ≤ cap m ∧ 2*cap m < base^2 ∧ limit m + cap m ≤ cap m * base ∧
    cap m * base < 2^95 ∧ cap m < 2^55 := by
  unfold cap limit base
  omega

theorem closed {m : ℕ} {a c : ℤ} (width : m ≤ 2^20) (h : safe m a) (k : valid m c) :
    |a+c| < 2^95 ∧ valid m (carryOut a c) := by
  have q := (abs_add_le a c).trans (add_le_add h k)
  obtain ⟨_,_,le,lt,_⟩ := capacity width
  refine ⟨q.trans_lt (le.trans_lt lt),?_⟩
  have b := abs_le.mp (q.trans le)
  unfold valid carryOut
  rw [abs_le]
  unfold base at *
  omega

-- Only low 32-bit digits enter the threshold computation. Its
-- intermediate unsigned magnitude is at most 2^64. Test whether the
-- cut is within range before storing a signed 64-bit threshold.
def low (x y c : ℤ) := digit x c + base*digit y (carryOut x c)
def high (x y c : ℤ) := carryOut y (carryOut x c)

theorem split (x y c : ℤ) :
    0 ≤ low x y c ∧ low x y c < base^2 ∧
    low x y c + base^2 * high x y c = x + base*y + c := by
  have h := carry_identity x c
  have k := carry_identity y (carryOut x c)
  refine ⟨?_,?_,?_⟩
  · unfold low digit base; omega
  · unfold low digit base; omega
  · unfold low high
    unfold base at *
    omega

def cut (m : ℕ) (x y : ℤ) := base^2 - low x y (-cap m) - cap m
def transfer (m : ℕ) (x y : ℤ) : Transfer :=
  let out := high x y (-cap m)
  if cut m x y ≤ cap m then .threshold out (cut m x y) else .constant out

theorem apply {m : ℕ} (width : m ≤ 2^20) (x y c : ℤ) (k : valid m c) :
    (transfer m x y).apply c = high x y c := by
  obtain ⟨_,range,_,_,_⟩ := capacity width
  have a := split x y c
  have b := split x y (-cap m)
  rw [valid,abs_le] at k
  unfold transfer cut
  unfold base at *
  split
  · simp only [Transfer.apply]; split <;> omega
  · simp only [Transfer.apply]; omega

def fits : Transfer → Prop
  | .identity => True
  | .constant v => |v| < 2^55
  | .threshold v t => |v| < 2^55 ∧ |t| < 2^55

theorem packed {m : ℕ} (width : m ≤ 2^20) {x y : ℤ} (a : safe m x) (b : safe m y) :
    fits (transfer m x y) := by
  have start : valid m (-cap m) := by simp [valid,abs_of_nonneg (capacity width).1]
  have last : valid m (high x y (-cap m)) := (closed width b (closed width a start).2).2
  have bound := (capacity width).2.2.2.2
  have h := (split x y (-cap m)).2.1
  unfold transfer
  split
  · simp only [fits]
    exact ⟨lt_of_le_of_lt last bound,by rw [abs_lt]; unfold cut at *; omega⟩
  · exact lt_of_le_of_lt last bound

def columns (xs : List (ℤ × ℤ)) := xs.flatMap (fun z => [z.1,z.2])
def summary (m : ℕ) (xs : List (ℤ × ℤ)) :=
  summarize (xs.map (fun z => transfer m z.1 z.2))

-- Prefix composition is valid at every boundary, including negative
-- carries. Retain the true final sign carry instead of padding with a
-- fictitious high word when the stream has an odd number of columns.
theorem scan {m : ℕ} (width : m ≤ 2^20) (xs : List (ℤ × ℤ)) (c : ℤ) (k : valid m c)
    (ok : ∀ z ∈ xs, safe m z.1 ∧ safe m z.2) :
    (summary m xs).apply c = (carryAll c (columns xs)).2 ∧ valid m ((summary m xs).apply c) := by
  induction xs generalizing c with
  | nil => simpa [summary,columns,summarize,Transfer.apply,carryAll] using k
  | cons z xs ih =>
    obtain ⟨⟨a,b⟩,rest⟩ := List.forall_mem_cons.mp ok
    have next : valid m (high z.1 z.2 c) := (closed width b (closed width a k).2).2
    simp only [summary,List.map_cons,summarize,Transfer.compose_apply,apply width _ _ _ k]
    exact ih _ next rest

theorem conservation {m : ℕ} (width : m ≤ 2^20) (xs : List (ℤ × ℤ)) (c : ℤ) (k : valid m c)
    (ok : ∀ z ∈ xs, safe m z.1 ∧ safe m z.2) :
    value (carryAll c (columns xs)).1 + base^(columns xs).length*(summary m xs).apply c =
      value (columns xs)+c := by
  rw [(scan width xs c k ok).1]
  exact carryAll_value _ _

-- Composition must preserve the field width, including the alternate
-- output of a threshold. Constants can reserve a sentinel above cap.
def storable : Transfer → Prop
  | .identity => True
  | .constant v => |v| < 2^55
  | .threshold v t => |v| < 2^55 ∧ |v+1| < 2^55 ∧ |t| < 2^55

theorem encodable {m : ℕ} (width : m ≤ 2^20) {x y : ℤ} (a : safe m x) (b : safe m y) :
    storable (transfer m x y) := by
  have init : valid m (cap m) := by simp [valid,abs_of_nonneg (capacity width).1]
  have bound : |(transfer m x y).apply (cap m)| < 2^55 := by
    rw [apply width x y _ init]
    exact lt_of_le_of_lt (closed width b (closed width a init).2).2 (capacity width).2.2.2.2
  have low := packed width a b
  unfold transfer at *
  split <;> simp_all [storable,fits,Transfer.apply]

theorem merge (a b : Transfer) (x : storable a) (y : storable b) :
    storable (a.compose b) := by
  cases a <;> cases b <;> simp_all [Transfer.compose,Transfer.apply,storable,abs_lt]
  all_goals split_ifs <;> omega

theorem packed_prefix {m : ℕ} (width : m ≤ 2^20) (xs : List (ℤ × ℤ))
    (ok : ∀ z ∈ xs, safe m z.1 ∧ safe m z.2) : storable (summary m xs) := by
  induction xs with
  | nil => exact True.intro
  | cons z xs ih =>
    obtain ⟨⟨a,b⟩,rest⟩ := List.forall_mem_cons.mp ok
    exact merge _ _ (encodable width a b) (ih rest)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.WideCarry
