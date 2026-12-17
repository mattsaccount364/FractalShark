module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnSegments
import Mathlib.Tactic.Ring

/-! Signed normalization after the column prefix. Words are indexed
from the least significant end. Extents are exclusive, with zero for
an empty extent. A missing first nonzero digit has index length. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnMagnitude
open ColumnScan (radix)
open ColumnSegments (join)

def words (xs : List ℤ) := ∀ x ∈ xs, 0 ≤ x ∧ x < radix

theorem emitted (xs : List ℤ) (b : ℤ) : words (ColumnSegments.digits xs b) := by
  induction xs generalizing b with
  | nil => simp [words,ColumnSegments.digits]
  | cons x xs ih =>
    rw [ColumnSegments.digits,words,List.forall_mem_cons]
    exact ⟨⟨Int.emod_nonneg _ (by decide),Int.emod_lt_of_pos _ (by decide)⟩,ih _⟩

def first : List ℤ → ℕ
  | [] => 0
  | d::ds => if d = 0 then 1+first ds else 0

def offset (n k : ℕ) := if k = 0 then 0 else n+k

def last (skip : ℤ) : List ℤ → ℕ
  | [] => 0
  | d::ds => max (if d = skip then 0 else 1) (offset 1 (last skip ds))

structure Width where
  count : ℕ
  start : ℕ
  top : ℕ
  other : ℕ
  deriving DecidableEq

def summarize (xs : List ℤ) : Width :=
  ⟨xs.length, first xs, last 0 xs, last (radix-1) xs⟩

def merge (a b : Width) : Width :=
  ⟨a.count+b.count, if a.start < a.count then a.start else a.count+b.start,
   max a.top (offset a.count b.top), max a.other (offset a.count b.other)⟩

theorem first_append (xs ys : List ℤ) :
    first (xs++ys) = if first xs < xs.length then first xs else xs.length+first ys := by
  induction xs with
  | nil => simp [first]
  | cons d ds ih =>
    simp only [List.cons_append,List.length_cons,first,ih]
    split_ifs <;> omega

theorem last_append (x : ℤ) (xs ys : List ℤ) :
    last x (xs++ys) = max (last x xs) (offset xs.length (last x ys)) := by
  induction xs with
  | nil => simp [last,offset]
  | cons d ds ih =>
    simp only [List.cons_append,List.length_cons,last,ih,offset]
    split_ifs <;> omega

theorem aggregate (xs ys : List ℤ) :
    summarize (xs++ys) = merge (summarize xs) (summarize ys) := by
  simp only [summarize,merge,List.length_append,first_append,last_append]
  rfl

theorem reduce (blocks : List (List ℤ)) :
    (blocks.map summarize).foldr merge (summarize []) = summarize blocks.flatten := by
  induction blocks with
  | nil => rfl
  | cons d ds ih => simp [ih,aggregate]

-- With a signed range bound, the leading bit determines the *entire*
-- high extension of the signed stream. A bare truncation modulo 2^N
-- would not provide that guarantee.
theorem cut (xs : List ℤ) (ok : words xs) (u k : ℤ) :
    join xs u < k*radix^xs.length ↔ u < k := by
  induction xs with
  | nil => simp [join]
  | cons x xs ih =>
    obtain ⟨hx,rest⟩ := List.forall_mem_cons.mp ok
    rw [join,List.length_cons,pow_succ,← mul_assoc,← ih rest]
    unfold radix at *
    omega

theorem sign (xs : List ℤ) (ok : words xs) (top t : ℤ) (ht : 0 ≤ top ∧ top < radix)
    (lo : -(radix/2)*radix^xs.length ≤ join (xs++[top]) t)
    (hi : join (xs++[top]) t < radix/2*radix^xs.length) :
    (if top < radix/2 then t = 0 else t = -1) ∧
    (join (xs++[top]) t < 0 ↔ radix/2 ≤ top) := by
  have glue : join (xs++[top]) t = join xs (top+radix*t) := by
    clear lo hi ok
    induction xs with
    | nil => rfl
    | cons a l ih => simp [join,ih]
  rw [glue,← not_lt,cut xs ok] at lo
  rw [glue,cut xs ok] at hi
  have z := cut xs ok (top+radix*t) 0
  rw [zero_mul,← glue] at z
  unfold radix at *
  split <;> omega

-- Flip every high word only after paying the borrow in the first
-- nonzero word. An all-zero tail here denotes zero, never -2^(64n).
def complement (xs : List ℤ) := xs.map (fun x => radix-1-x)

def negate : List ℤ → List ℤ
  | [] => []
  | d::ds => if d = 0 then 0::negate ds else (radix-d)::complement ds

theorem inverted (xs : List ℤ) : join (complement xs) 0 = -1-join xs (-1) := by
  induction xs with
  | nil => simp [join,complement]
  | cons x xs ih =>
    rw [show complement (x::xs) = (radix-1-x)::complement xs from rfl,join,join,ih]
    ring

theorem negative (xs : List ℤ) (nz : first xs < xs.length) :
    join (negate xs) 0 = -join xs (-1) := by
  induction xs with
  | nil => simp [first] at nz
  | cons d ds ih =>
    by_cases h : d = 0
    · simp only [first,h,ite_true,List.length_cons] at nz
      simp [negate,h,join,ih (by omega)]
    · simp only [negate,ite_eq_right h,join,inverted]
      ring

theorem inverted_top (xs : List ℤ) : last 0 (complement xs) = last (radix-1) xs := by
  induction xs with
  | nil => rfl
  | cons d ds ih =>
    rw [show complement (d::ds) = (radix-1-d)::complement ds from rfl,last,ih,last]
    split_ifs <;> omega

theorem height (xs : List ℤ) (ok : words xs) (nz : first xs < xs.length) :
    last 0 (negate xs) = max (first xs+1) (last (radix-1) xs) := by
  induction xs with
  | nil => simp [first] at nz
  | cons d ds ih =>
    obtain ⟨hd,rest⟩ := List.forall_mem_cons.mp ok
    by_cases h : d = 0
    · simp only [first,h,ite_true,List.length_cons] at nz
      simp only [negate,h,ite_true,last,ih rest (by omega),first,offset]
      split_ifs <;> omega
    · simp only [negate,ite_eq_right h,last,inverted_top,first]
      split_ifs <;> omega

def get : List ℤ → ℕ → ℤ
  | [],_ => 0
  | x::_,0 => x
  | _::xs,i+1 => get xs i

theorem extent (xs : List ℤ) (i : ℕ) :
    last 0 xs ≤ xs.length ∧
    (last 0 xs ≤ i → get xs i = 0) ∧
    (last 0 xs = i+1 → get xs i ≠ 0) := by
  induction xs generalizing i with
  | nil => simp [last,get]
  | cons d ds ih =>
    have h := (ih 0).1
    cases i with
    | zero =>
      simp only [get,last,List.length_cons,offset]
      split_ifs <;> omega
    | succ i =>
      obtain ⟨_,a,b⟩ := ih i
      simp only [get,last,List.length_cons,offset]
      split_ifs <;> omega

theorem below (xs : List ℤ) (i : ℕ) (small : i < first xs) : get xs i = 0 := by
  induction xs generalizing i with
  | nil => rfl
  | cons d ds ih =>
    rw [first] at small
    split at small
    · subst d
      cases i with
      | zero => rfl
      | succ j => exact ih j (by omega)
    · omega

theorem flip (xs : List ℤ) (i : ℕ) (h : i < xs.length) :
    get (complement xs) i = radix-1-get xs i := by
  induction xs generalizing i with
  | nil => simp at h
  | cons d ds ih =>
    cases i with
    | zero => rfl
    | succ j => exact ih j (by simpa using h)

theorem borrow (xs : List ℤ) (i : ℕ) (h : i < xs.length) :
    get (negate xs) i =
      if i < first xs then 0 else if i = first xs then radix-get xs i else radix-1-get xs i := by
  induction xs generalizing i with
  | nil => simp at h
  | cons d ds ih =>
    by_cases x : d = 0
    · subst d
      cases i with
      | zero => simp [negate,get,first]
      | succ j =>
        simp only [negate,ite_true,get,first,ih j (by simpa using h)]
        split_ifs <;> omega
    · cases i with
      | zero => simp [negate,get,first,x]
      | succ j => simp [negate,first,x,get,flip ds j (by simpa using h)]

-- This is the branch order of Magnitude::Load. In particular the top
-- test must precede the complement to avoid turning padding into ones.
def load (xs : List ℤ) (negative : Bool) (size i : ℕ) :=
  if i < first xs ∨ size ≤ i then 0
  else if !negative then get xs i
  else if i = first xs then radix-get xs i else radix-1-get xs i

theorem load_positive (xs : List ℤ) (i : ℕ) :
    load xs false (last 0 xs) i = get xs i := by
  simp only [load, Bool.not_false,ite_true]
  split
  · next h =>
    rcases h with small | large
    · exact (below xs i small).symm
    · exact ((extent xs i).2.1 large).symm
  · rfl

theorem load_negative (xs : List ℤ) (ok : words xs) (nz : first xs < xs.length) (i : ℕ) :
    load xs true (max (first xs+1) (last (radix-1) xs)) i = get (negate xs) i := by
  rw [← height xs ok nz]
  have size : (negate xs).length = xs.length := by
    clear ok nz
    induction xs with
    | nil => rfl
    | cons d ds ih => simp only [negate]; split <;> simp [ih,complement]
  by_cases hi : last 0 (negate xs) ≤ i
  · simp [load,hi,(extent _ _).2.1 hi]
  have lim := (extent (negate xs) i).1
  simp [load,hi,borrow xs i (by omega)]

-- Check a possibly straddling 32-bit extraction within a pair of
-- adjacent normalized words. A zero extension supplies either neighbour
-- when the output is shifted past the beginning or end of the stream.
theorem window (x y : ℕ) (shift : ℕ) (s : shift < 64) :
    ((x + 2^64*y)/2^shift)%2^32 =
    (if shift ≤ 32 then x/2^shift else x/2^shift + 2^(64-shift)*y)%2^32 := by
  have h : (2:ℕ)^64 = 2^shift * 2^(64-shift) := by
    rw [← pow_add,Nat.add_sub_of_le (by omega)]
  rw [h,mul_assoc,Nat.add_mul_div_left _ _ (by positivity : 0 < (2:ℕ)^shift)]
  split
  · next small =>
    have split : (2:ℕ)^(64-shift) = 2^32*2^(32-shift) := by
      rw [← pow_add,show 32+(32-shift) = 64-shift by omega]
    rw [split,mul_assoc,Nat.add_mul_mod_self_left]
  · rfl

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnMagnitude
