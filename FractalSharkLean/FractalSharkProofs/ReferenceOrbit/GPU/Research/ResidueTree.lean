module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Alternatives
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! Balanced binary CRT. An internal node combines canonical lifts in
independent subtrees. Its inverse is checked, never a primality oracle.
Large-node multiplies and reconstruction are real work, even if every
node in a level executes concurrently. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ResidueTree
open Alternatives

inductive Bank where
  | leaf (modulus : ℤ)
  | node (left right : Bank) (inv : ℤ)
  deriving Repr

def capacity : Bank → ℤ
  | .leaf p => p
  | .node a b _ => capacity a * capacity b

def depth : Bank → ℕ
  | .leaf _ => 0
  | .node a b _ => max (depth a) (depth b)+1

def leaves : Bank → ℕ
  | .leaf _ => 1
  | .node a b _ => leaves a + leaves b

def merges : Bank → ℕ
  | .leaf _ => 0
  | .node a b _ => merges a + merges b + 1

def valid : Bank → Bool
  | .leaf p => decide (1 < p)
  | .node a b i => valid a && valid b && decide ((capacity a*i)%capacity b = 1%capacity b)

def reconstruct (r : ℤ → ℤ) : Bank → ℤ
  | .leaf p => r p
  | .node a b inv => extend (reconstruct r a) (capacity a) (reconstruct r b) (capacity b) inv

theorem treeCost (t : Bank) : merges t + 1 = leaves t ∧ leaves t ≤ 2^depth t := by
  induction t with
  | leaf => exact ⟨rfl,le_rfl⟩
  | node a b _ left right =>
    simp only [depth,merges,leaves,pow_succ]
    have := left.2.trans (Nat.pow_le_pow_right (by decide : 0 < 2) (le_max_left (depth a) (depth b)))
    have := right.2.trans (Nat.pow_le_pow_right (by decide : 0 < 2) (le_max_right (depth a) (depth b)))
    omega

theorem merge (x m p i : ℤ) (hm : 0 < m) (hp : 0 < p) (inv : (m*i)%p = 1%p) :
    extend (x%m) m (x%p) p i = x%(m*p) := by
  have rep := Int.emod_add_mul_ediv x m
  have tr : ((x%p-x%m)*i)%p = (x/m)%p := by
    rw [Int.mul_emod, Int.sub_emod, Int.emod_emod, ← Int.sub_emod, ← Int.mul_emod,
      show (x-x%m)*i = (x/m)*(m*i) by
        rw [show x-x%m = m*(x/m) by omega]; ring,
      Int.mul_emod,inv,← Int.mul_emod,mul_one]
  unfold extend
  rw [tr]
  have a := Int.emod_nonneg x hm.ne'
  have b := Int.emod_lt_of_pos x hm
  have c := Int.emod_nonneg (x/m) hp.ne'
  have d := Int.emod_lt_of_pos (x/m) hp
  have low : 0 ≤ x%m+m*((x/m)%p) := by positivity
  have high : x%m+m*((x/m)%p) < m*p := by
    have := mul_le_mul_of_nonneg_left (show (x/m)%p+1 ≤ p by omega) hm.le
    rw [mul_add,mul_one] at this
    omega
  have form : x = (x%m+m*((x/m)%p)) + m*p*(x/m/p) := by
    linear_combination -rep - m * Int.emod_add_mul_ediv (x/m) p
  conv_rhs => rw [form, mul_comm (m*p), Int.add_mul_emod_self_right,
    Int.emod_eq_of_lt low high]

/-- The leaf premise is discharged by the residue orbit and tangent
identities. The reconstruction handles negative integers as well. -/
theorem correct (t : Bank) (x : ℤ) (r : ℤ → ℤ) (hr : ∀ p, r p = x%p)
    (ok : valid t = true) :
    0 < capacity t ∧ reconstruct r t = x%capacity t := by
  induction t with
  | leaf p => exact ⟨lt_trans (by decide : (0:ℤ) < 1) (of_decide_eq_true ok),hr p⟩
  | node a b i l h =>
    simp only [valid,Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨la,ea⟩ := l ok.1.1
    obtain ⟨lb,eb⟩ := h ok.1.2
    rw [capacity,reconstruct,ea,eb,merge x _ _ i la lb ok.2]
    exact ⟨mul_pos la lb,rfl⟩

def signed (m x : ℤ) := if 2*x > m then x-m else x

theorem sign (x m : ℤ) (range : 2*|x| < m) : signed m (x%m) = x := by
  obtain ⟨l,h⟩ := abs_le.mp (le_refl |x|)
  unfold signed
  by_cases hx : 0 ≤ x
  · rw [Int.emod_eq_of_lt hx (by omega),ite_eq_right (by omega)]
  · have a : x%m = x+m := by
      have hs : (x+m)%m = x%m := by
        simp
      rw [← hs, Int.emod_eq_of_lt (by omega) (by omega)]
    rw [a,ite_eq_left (by omega)]
    omega

/-- Convert into a second bank or a redundant check modulus without a
serial Garner chain. The sign decision must precede the conversion. -/
theorem convert (t : Bank) (x : ℤ) (ok : valid t)
    (range : 2*|x| < capacity t) (q : ℤ) :
    signed (capacity t) (reconstruct (fun p => x%p) t) % q = x%q := by
  rw [(correct t x _ (fun _ => rfl) ok).2,sign x _ range]

-- A dual-base Montgomery step uses a residue modulo the scaling radix R
-- to cancel the low part, then an independent output modulus q.
def correction (x R negInv p : ℤ) := (x*negInv)%R * p
theorem montgomery (x R p negInv : ℤ) (h : (negInv*p)%R = (-1)%R) :
    (x+correction x R negInv p)%R = 0 := by
  unfold correction
  rw [Int.add_emod,Int.mul_emod,Int.emod_emod,← Int.mul_emod,mul_assoc,Int.mul_emod,
    h,← Int.mul_emod,← Int.add_emod]
  simp

theorem quotient (x R p negInv q inv : ℤ) (h : (negInv*p)%R = (-1)%R)
    (hi : (R*inv)%q = 1%q) :
    ((x+correction x R negInv p)*inv)%q = ((x+correction x R negInv p)/R)%q := by
  let y := x+correction x R negInv p
  have div : y = R*(y/R) := by
    have h0 : y%R = 0 := montgomery _ _ _ _ h
    have := Int.emod_add_mul_ediv y R
    omega
  change (y*inv)%q = (y/R)%q
  rw [show y*inv = y/R*(R*inv) by
        conv_lhs => rw [div]
        ring,
    Int.mul_emod,hi,← Int.mul_emod,mul_one]

/-- Every normalization recovers the signed low bits. Modular division
alone would compute the wrong answer for nonmultiples. -/
theorem signedScale (t : Bank) (x R q inv : ℤ) (ok : valid t)
    (range : 2*|x| < capacity t) (h : (R*inv)%q = 1%q) :
    let y := signed (capacity t) (reconstruct (fun p => x%p) t)
    ((x-y.tmod R)*inv)%q = (x.tdiv R)%q := by
  dsimp only
  rw [(correct t x _ (fun _ => rfl) ok).2,sign x _ range,scale_residue x R q inv h]

-- A delayed lift is safe only if the expanding S² numerator still fits.
theorem delayed (a b s c : ℤ) (m : ℤ)
    (h : 2*(a^2+b^2+|s*c|) < m) :
    2*|a*a-b*b+s*c| < m ∧ 2*|2*a*b+s*c| < m := by
  have hc := abs_le.mp (le_refl |s*c|)
  have l : |a*a-b*b+s*c| ≤ a^2+b^2+|s*c| := by
    rw [abs_le]; constructor <;> nlinarith [sq_nonneg a,sq_nonneg b]
  have r : |2*a*b+s*c| ≤ a^2+b^2+|s*c| := by
    rw [abs_le]; constructor <;> nlinarith [sq_nonneg (a+b),sq_nonneg (a-b)]
  omega

-- Extra redundancy cannot rescue an insufficient combined range.
theorem aliasing : ((-52:ℤ)%5,(-52:ℤ)%7,(-52:ℤ)%3) = (53%5,53%7,53%3) ∧
    (-52:ℤ).tdiv 16 ≠ (53:ℤ).tdiv 16 := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ResidueTree
