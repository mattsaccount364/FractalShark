module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
import Mathlib.Tactic.Ring

/-! The two host consumers of normalized words read different windows.
The MPIR model is conditional on the two import capacities. Certification
itself receives the actual stored coordinates and does not use this model. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointCopy
open NativeWord (Word)

-- Units here are the weight of the low bit of the device integer.
-- First discard at import, then at the exponent-adjusted limb boundary.
def first (size words : ℕ) (e : ℤ) : ℕ :=
  size-64*(words+if e%64 = 0 then 1 else 0)

def second (size words : ℕ) (e : ℤ) : ℕ :=
  (((e+(size:ℤ)-1)/64+1-(words+1))*64-e).toNat

def drop (size words : ℕ) (e : ℤ) :=
  max (first size words e) (second size words e)

theorem cap (size words : ℕ) (e : ℤ) :
    size-64*(words+1) ≤ drop size words e ∧ drop size words e ≤ size-64*words := by
  unfold drop first second
  split <;> omega

theorem unaligned (size words : ℕ) (e : ℤ) (h : e%64 ≠ 0) :
    drop size words e = size-64*words := by
  have b := cap size words e
  simp only [drop,first,ite_eq_right h,add_zero] at b ⊢
  omega

theorem aligned (m words : ℕ) (e : ℤ) (h : e%64 = 0) :
    drop (64*m) words e = 64*(m-(words+1)) := by
  simp only [drop,first,second,ite_eq_left h]
  omega

def chop (n d : ℕ) := n / 2^d * 2^d

-- Nested power-of-two lattices preclude an extra rounding error.
theorem cascade (n a b : ℕ) : chop (chop n a) b = chop n (max a b) := by
  rcases le_total a b with h | h
  · rw [max_eq_right h]
    unfold chop
    have scale : (2:ℕ)^b = 2^(b-a)*2^a := by rw [← pow_add,Nat.sub_add_cancel h]
    rw [scale,Nat.mul_div_mul_right _ _ (by positivity),Nat.div_div_eq_div_mul,
      mul_comm ((2:ℕ)^a) (2^(b-a))]
  · rw [max_eq_left h]
    unfold chop
    have scale : (2:ℕ)^a = 2^(a-b)*2^b := by rw [← pow_add,Nat.sub_add_cancel h]
    generalize n / 2^a = q
    rw [scale,← mul_assoc,Nat.mul_div_cancel _ (by positivity)]

theorem import_error (n size words : ℕ) (e : ℤ) :
    let m := chop (chop n (first size words e)) (second size words e)
    m ≤ n ∧ n < m + 2^(size-64*words) := by
  dsimp
  rw [cascade]
  let d := drop size words e
  change chop n d ≤ n ∧ n < chop n d + _
  have lo := Nat.div_mul_le_self n (2^d)
  have hi := Nat.mod_lt n (by positivity : 0 < 2^d)
  have id := Nat.mod_add_div n (2^d)
  have le := Nat.pow_le_pow_right (by decide : 0 < 2) (cap size words e).2
  unfold chop
  rw [Nat.mul_comm (n / _)]
  unfold d at *
  omega

def asMpf (words : ℕ) (x : Word) : ℚ :=
  if x.mag = 0 then 0 else
    let k := drop (x.mag.log2+1) words x.exp
    let n := x.mag >>> k
    (if x.neg then -(n:ℚ) else n)*2^(x.exp+k)

-- The HDR32 exporter reads the normalized 64-bit head as an unsigned
-- integer. A 24-bit significand consumes the upper 24 bits. At 2^24
-- the caller increments the exponent and emits the significand 2^23.
def rounded (n : ℕ) : ℕ :=
  let hi := n >>> 40
  let tail := n % 2^40
  if tail > 2^39 ∨ (tail = 2^39 ∧ hi%2 = 1) then hi+1 else hi

theorem nearest (n : ℕ) :
    n ≤ rounded n * 2^40 + 2^39 ∧ rounded n * 2^40 ≤ n+2^39 ∧
    (n % 2^40 = 2^39 → rounded n % 2 = 0) := by
  simp only [rounded,Nat.shiftRight_eq_div_pow]
  split <;> omega

theorem binade {n : ℕ} (lo : 2^63 ≤ n) (hi : n < 2^64) :
    2^23 ≤ rounded n ∧ rounded n ≤ 2^24 := by
  have := nearest n
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointCopy
