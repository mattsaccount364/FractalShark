module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Packing at radix 2H. Each sign bit is computed from the original
digit, so a lane can fetch the predecessor without waiting for a carry. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
open Spectral Products
open Montgomery (prime)

def high (h : ℕ) (x : ℤ) : ℤ := if x < (h:ℤ) then 0 else 1

def change (h : ℕ) (x prev : ℤ) := x + prev - 2*h*high h x

-- The extra top digit is always allocated. It is zero or one before
-- applying the sign of the whole number, including for an empty input.
def recode (h : ℕ) (prev : ℤ) : List ℤ → List ℤ
  | [] => [prev]
  | x::xs => change h x prev :: recode h (high h x) xs

theorem value (h : ℕ) (prev : ℤ) (xs : List ℤ) :
    decode (2*h) (recode h prev xs) = prev + decode (2*h) xs := by
  induction xs generalizing prev with
  | nil => simp [decode,recode]
  | cons x xs ih => rw [recode,decode,decode,ih,change]; ring

theorem adjacent (h : ℕ) (prev a b : ℤ) (xs : List ℤ) :
    (recode h prev (a::b::xs))[1]? = some (change h b (high h a)) := by rfl

theorem range (h : ℕ) (hp : 0 < h) (xs : List ℤ) (prev : ℤ) (b : prev = 0 ∨ prev = 1)
    (ok : ∀ x ∈ xs, 0 ≤ x ∧ x < (2:ℤ)*h) :
    Bounded (recode h prev xs) h ∧ (recode h prev xs).length = xs.length+1 := by
  induction xs generalizing prev with
  | nil =>
    simp only [recode,Bounded,List.mem_singleton,List.length_cons,List.length_nil]
    exact ⟨fun x hx => by omega,trivial⟩
  | cons x xs ih =>
    have hx := ok x (by simp)
    have hb : high h x = 0 ∨ high h x = 1 := by unfold high; split <;> simp
    obtain ⟨small,len⟩ := ih _ hb fun a ha => ok a (by simp [ha])
    rw [recode,List.length_cons,len,List.length_cons]
    refine ⟨fun a ha => ?_,rfl⟩
    rcases List.mem_cons.mp ha with rfl|tail
    · unfold change high
      split <;> simp only [mul_one,mul_zero] <;> omega
    · exact small _ tail

theorem encode (h n x : ℕ) (hp : 0 < h) (fit : x < (2*h)^n) :
    let ds := recode h 0 (packDigits (2*h) n x)
    decode (2*h) ds = x ∧ Bounded ds h ∧ ds.length = n+1 := by
  have pos : 0 < 2*h := by omega
  obtain ⟨e,_,len⟩ := pack_spec pos n x fit
  have ok (m y : ℕ) : ∀ u ∈ packDigits (2*h) m y, 0 ≤ u ∧ u < (2:ℤ)*h := by
    induction m generalizing y with
    | zero => simp [packDigits]
    | succ m ih =>
      intro u hu
      rw [packDigits,List.mem_cons] at hu
      rcases hu with rfl|tail
      · have := Nat.mod_lt y pos
        omega
      · exact ih _ _ tail
  obtain ⟨small,size⟩ := range h hp _ 0 (Or.inl rfl) (ok n x)
  push_cast at e
  dsimp only
  rw [value,e,zero_add]
  exact ⟨rfl,small,size.trans (congrArg Nat.succ len)⟩

-- Mixed radices must align by weight before combining products.
-- Two half-width digits can be processed as one without a new carry.
theorem group (b a c : ℤ) (xs : List ℤ) :
    decode b (a::c::xs) = a+b*c+b^2*decode b xs := by simp only [decode]; ring

-- A residue can be lifted relative to any proved lower endpoint.
-- In particular the doubled unsigned xy term has a known sign. The
-- resulting digit may need sign/magnitude storage beyond signed int64.
def unwrap (p lo r : ℤ) := lo + (r-lo)%p

theorem asymmetric (p lo hi x : ℤ) (inside : lo ≤ x ∧ x ≤ hi) (room : hi-lo < p) :
    unwrap p lo (x%p) = x := by
  unfold unwrap
  rw [Int.sub_emod,Int.emod_emod,← Int.sub_emod,Int.emod_eq_of_lt (by omega) (by omega)]
  omega

-- On diagonal k only indices in [max(0,k+1-m),min(n,k+1)) survive.
def overlap (n m k : ℕ) := min n (k+1) - (k+1-m)

theorem diagonal (n m k i : ℕ) :
    i < n ∧ i ≤ k ∧ k-i < m ↔ k+1-m ≤ i ∧ i < min n (k+1) := by omega

theorem peak (n m k : ℕ) : overlap n m k ≤ min n m := by unfold overlap; omega

theorem localBound (terms : List ℤ) (n m k u v : ℕ)
    (count : terms.length ≤ overlap n m k) (h : ∀ t ∈ terms, t.natAbs ≤ u*v) :
    terms.sum.natAbs ≤ overlap n m k*(u*v) := by
  have aux : terms.sum.natAbs ≤ terms.length*(u*v) := by
    clear count
    induction terms with
    | nil => simp
    | cons a l ih =>
      rw [List.sum_cons,List.length_cons,Nat.succ_mul,add_comm (l.length*_)]
      exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add (h a (by simp))
        (ih fun x hx => h x (by simp [hx])))
  exact aux.trans (Nat.mul_le_mul_right _ count)

-- With unsigned length n and a terminal digit ≤1, the three cases
-- are the interior, a diagonal with two boundary products, and the top.
theorem top (h n : ℕ) (pos : 2 ≤ h) (len : 0 < n) :
    (n-1)*h^2 + 2*h ≤ n*h^2 ∧ 1 ≤ n*h^2 := by
  have e : n*h^2 = (n-1)*h^2+h^2 := by rw [← Nat.succ_mul, show (n-1).succ = n by omega]
  have hh := Nat.mul_le_mul_right h pos
  rw [← sq] at hh
  omega

-- Counterexample to using only a terminal-blind storage bound at a
-- power of two. The exact half-field threshold matters at the cliff.
theorem cliff :
    2*16384*(2^24)^2 > (prime-1)/2 ∧ 2*16383*(2^24)^2 ≤ (prime-1)/2 ∧
    4*16384*(2^23)^2 ≤ (prime-1)/2 ∧ 4*16384*(2^24)^2 > (prime-1)/2 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
