module

public import Mathlib.Data.ZMod.Basic
public import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! A shift transform in ℤ/(2^K+1). Unlike a field NTT, this design does
not require any primality or generator search. The exact power sums below
are proved by butterfly pairing, never by cancelling a non-unit. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatShift

variable {R : Type} [CommRing R]

def kernel (w : R) (n t : ℕ) := ∑ i ∈ Finset.range n, w^(i*t)

theorem halves (w : R) (m t : ℕ) :
    kernel w (m+m) t = (1+(w^m)^t)*kernel w m t := by
  unfold kernel
  rw [Finset.sum_range_add,add_mul,one_mul,Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [Nat.add_mul,pow_add,pow_mul w m]

theorem thin (w : R) (m t : ℕ) :
    kernel w m (2*t) = kernel (w^2) m t := by
  apply Finset.sum_congr rfl
  intro i _
  rw [← pow_mul]
  congr 1
  ring

-- The half-turn identity propagates to every even-frequency subproblem.
-- For an odd frequency the butterfly factor vanishes exactly.
theorem dyadic (k : ℕ) (w : R) (full : w^(2^k) = 1)
    (half : ∀ m : ℕ, 2^k = m+m → w^m = -1) (t : ℕ) :
    kernel w (2^k) t = if (2:ℕ)^k ∣ t then (↑(2^k : ℕ) : R) else 0 := by
  induction k generalizing w t with
  | zero => simp [kernel]
  | succ k ih =>
    have len : (2:ℕ)^(k+1) = 2^k + 2^k := by rw [pow_succ,Nat.mul_two]
    have turn := half _ len
    have sub : (w^2)^(2^k) = 1 := by
      rw [← pow_mul,Nat.two_mul,← len,full]
    have subhalf : ∀ m : ℕ, 2^k = m+m → (w^2)^m = -1 := by
      intro m hm
      rw [← pow_mul,Nat.two_mul,← hm,turn]
    rw [len,halves,turn]
    rcases Nat.even_or_odd t with ⟨v,h⟩ | ⟨v,h⟩
    · rw [h,← Nat.two_mul v,thin,ih _ sub subhalf,pow_mul,neg_one_sq,one_pow,
        ← Nat.two_mul]
      simp only [Nat.mul_dvd_mul_iff_left (by decide : 0 < 2)]
      push_cast
      split <;> ring
    · have no : ¬ (2^k + 2^k) ∣ t := by
        intro d
        rw [← Nat.two_mul] at d
        have := dvd_trans (dvd_mul_right 2 (2^k)) d
        omega
      rw [ite_eq_right no,h,pow_succ,pow_mul,neg_one_sq,one_pow]
      ring

theorem orthogonal {n a b : ℕ} (ha : a < n) (hb : b < n) :
    n ∣ a+(n-b) ↔ a = b := by
  constructor
  · intro h
    have below := Nat.le_of_dvd (by omega : 0 < a+(n-b)) h
    by_contra ne
    have d : n ∣ a+(n-b)-n := Nat.dvd_sub h (dvd_refl _)
    have above := Nat.le_of_dvd (by omega : 0 < a+(n-b)-n) d
    omega
  · intro eq
    rw [eq,Nat.add_sub_of_le hb.le]

def modulus (K : ℕ) := 2^K + 1
abbrev RingAt (K : ℕ) := ZMod (modulus K)

theorem turn (K : ℕ) : (2 : RingAt K)^K = -1 := by
  have h := ZMod.natCast_self (modulus K)
  change ((↑((2:ℕ)^K+1)) : RingAt K) = 0 at h
  push_cast at h
  exact eq_neg_of_add_eq_zero_left h

-- One split at bit K and a subtraction fold the high part, for either
-- sign of a shifted coefficient. Further normalization is a separate cost.
theorem fold (K : ℕ) (a : ℤ) :
    ((↑(a % 2^K - a / 2^K)) : RingAt K) = (a : RingAt K) := by
  have h := congrArg (fun z : ℤ => (z : RingAt K)) (Int.emod_add_mul_ediv a (2^K))
  simp only [Int.cast_add,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,turn,neg_one_mul] at h
  rw [Int.cast_sub,sub_eq_add_neg]
  exact h

-- N = 2^(k+1) and K = stride * 2^k. The leaf products still require
-- actual wide multiplication. Only the twiddles and scaling are shifts.
def root (K stride : ℕ) : RingAt K := 2^stride
def scale (K l : ℕ) : RingAt K := -(2^(K-l))

theorem scale_ok {K l : ℕ} (h : l ≤ K) :
    scale K l * (↑(2^l : ℕ) : RingAt K) = 1 := by
  unfold scale
  push_cast
  rw [neg_mul,← pow_add,Nat.sub_add_cancel h,turn,neg_neg]

theorem modes {K stride k : ℕ} (h : stride*2^k = K) (t : ℕ) :
    kernel (root K stride) (2^(k+1)) t =
      if (2:ℕ)^(k+1) ∣ t then (↑(2^(k+1) : ℕ) : RingAt K) else 0 := by
  have mid : root K stride ^ (2^k) = -1 := by
    rw [root,← pow_mul,h,turn]
  apply dyadic
  · rw [pow_succ,Nat.mul_two,pow_add,mid,neg_one_mul,neg_neg]
  · intro m hm
    rw [pow_succ,Nat.mul_two] at hm
    rw [show m = 2^k by omega,mid]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatShift
