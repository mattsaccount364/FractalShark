module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ShortProduct
import Mathlib.Tactic.Ring

/-! FinalizeSignedStream and NormalizeSummary place the high one at
position width-1. Separate the signed exponent from the *unsigned* limb
array. The exponent of zero is an implementation sentinel. Units are
bits throughout, so a low-word drop is a multiple of 32. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
open ShortProduct (Interval)

structure Word where
  neg : Bool
  mag : ℕ
  exp : ℤ
  deriving DecidableEq, Repr

def zero : Word := ⟨false,0,-100000000⟩
def Word.signed (a : Word) : ℤ := if a.neg then -(a.mag:ℤ) else a.mag

-- Equivalent to a left or right funnel shift of the absolute digits.
def shift (bits h n : ℕ) :=
  if h ≤ bits then n <<< (bits-h) else n >>> (h-bits)

def pack (bits : ℕ) (e x : ℤ) : Word :=
  if x = 0 then zero
  else
    let h := x.natAbs.log2 + 1
    ⟨decide (x < 0), shift bits h x.natAbs, e+(h:ℤ)-bits⟩

theorem shift_eq (bits h n : ℕ) : shift bits h n = n*2^bits / 2^h := by
  unfold shift
  split
  · rename_i le
    rw [Nat.shiftLeft_eq]
    conv => rhs; rw [show bits = bits-h+h by omega,pow_add,← mul_assoc,
        Nat.mul_div_cancel _ (by positivity)]
  · rw [Nat.shiftRight_eq_div_pow]
    conv => rhs; rw [show h = h-bits+bits by omega, pow_add,Nat.mul_div_mul_right _ _ (by positivity)]

theorem range {bits n : ℕ} (w : 0 < bits) (nz : n ≠ 0) :
    2^(bits-1) ≤ shift bits (n.log2+1) n ∧ shift bits (n.log2+1) n < 2^bits := by
  rw [shift_eq,Nat.le_div_iff_mul_le (by positivity),Nat.div_lt_iff_lt_mul (by positivity)]
  constructor
  · rw [← pow_add,show bits-1+(n.log2+1) = n.log2+bits by omega,pow_add]
    exact Nat.mul_le_mul_right _ (Nat.log2_self_le nz)
  · rw [mul_comm (2^bits)]
    exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (by positivity)

theorem canon {bits : ℕ} (w : 0 < bits) (e x : ℤ) :
    (pack bits e x).mag = 0 ↔ x = 0 := by
  by_cases h : x = 0
  · simp [pack,h,zero]
  have low := (range w (Int.natAbs_ne_zero.mpr h)).1
  have nz : 0 < shift bits (x.natAbs.log2+1) x.natAbs :=
    (show 0 < 2^(bits-1) by positivity).trans_le low
  simp [pack,h,nz.ne']

-- The exponent shift compensates for the ignored low limbs. In a
-- nonzero normalized word at least one active bit must survive.
def top (drop : ℕ) (x : Word) : Word :=
  if x.mag = 0 then zero else ⟨x.neg,x.mag >>> drop,x.exp+drop⟩

theorem project (bits drop : ℕ) (w : 0 < bits) (e x : ℤ) :
    top drop (pack (bits+drop) e x) = pack bits e x := by
  unfold top
  simp only [canon (show 0 < bits+drop by omega)]
  by_cases h : x = 0
  · simp [pack,h]
  simp only [pack,ite_eq_right h,shift_eq,Nat.shiftRight_eq_div_pow,Nat.div_div_eq_div_mul]
  rw [pow_add,← mul_assoc,Nat.mul_div_mul_right _ _ (by positivity)]
  push_cast
  congr 1
  omega

-- A 64-bit HDR read and any following compute window see the same
-- leading bits. A checkpoint requiring every word still uses full pack.
theorem hdr (active extra : ℕ) (fit : 64 ≤ active) (e x : ℤ) :
    top (active-64) (top extra (pack (active+extra) e x)) =
      top (active+extra-64) (pack (active+extra) e x) := by
  rw [project _ _ (by omega)]
  have h (n : ℕ) (hn : 64 ≤ n) : top (n-64) (pack n e x) = pack 64 e x := by
    simpa only [show 64+(n-64) = n by omega] using project 64 (n-64) (by decide) e x
  rw [h active fit,h _ (by omega)]

-- Both endpoints must land in the same sign, binade and retained cell.
-- A non-singleton interval touching zero is always ambiguous.
def stable (bits : ℕ) (e : ℤ) (a : Interval) : Option Word :=
  if a.lo = a.hi then some (pack bits e a.lo)
  else if (0 < a.lo ∨ a.hi < 0) ∧ a.lo.natAbs.log2 = a.hi.natAbs.log2 ∧
    (pack bits e a.lo).mag = (pack bits e a.hi).mag then some (pack bits e a.lo)
  else none

theorem mono {a b : ℕ} (ha : 0 < a) (h : a ≤ b) : a.log2 ≤ b.log2 :=
  (Nat.le_log2 (ha.trans_le h).ne').mpr ((Nat.log2_self_le ha.ne').trans h)

theorem between {a b x bits : ℕ} (h : a ≤ x) (k : x ≤ b) (ha : 0 < a)
    (he : a.log2 = b.log2) (hm : shift bits (a.log2+1) a = shift bits (b.log2+1) b) :
    x.log2 = a.log2 ∧ shift bits (x.log2+1) x = shift bits (a.log2+1) a := by
  have log : x.log2 = a.log2 := by
    have := mono ha h
    have := mono (ha.trans_le h) k
    omega
  refine ⟨log,?_⟩
  rw [log,shift_eq,shift_eq]
  rw [← he,shift_eq,shift_eq] at hm
  exact le_antisymm ((Nat.div_le_div_right (Nat.mul_le_mul_right _ k)).trans_eq hm.symm)
    (Nat.div_le_div_right (Nat.mul_le_mul_right _ h))

theorem unique {bits : ℕ} {e x : ℤ} {a : Interval} {out : Word}
    (inside : a.has x) (yes : stable bits e a = some out) : out = pack bits e x := by
  obtain ⟨lo,hi⟩ := inside
  unfold stable at yes
  split at yes
  · cases yes
    rw [show a.lo = x by omega]
  split at yes
  · rename_i pass
    cases yes
    obtain ⟨sign,he,hm⟩ := pass
    simp only [pack,ite_eq_right (show a.lo ≠ 0 by omega),
      ite_eq_right (show a.hi ≠ 0 by omega),ite_eq_right (show x ≠ 0 by omega)] at hm ⊢
    have sg : decide (a.lo < 0) = decide (x < 0) := by simp; omega
    rcases sign with h | h
    · obtain ⟨log,mag⟩ := between (x := x.natAbs) (by omega) (by omega) (by omega) he hm
      rw [sg,mag,log]
    · obtain ⟨log,mag⟩ := between (x := x.natAbs) (by omega) (by omega) (by omega) he.symm hm.symm
      rw [sg,mag,log,hm,he]
  · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
