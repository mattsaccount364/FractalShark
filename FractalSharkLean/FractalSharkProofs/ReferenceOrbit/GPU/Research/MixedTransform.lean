module

public import FractalSharkProofs.ReferenceOrbit.GPU.Spectral
import Mathlib.Tactic.Ring

/-! Odd stages on the Goldilocks field, independent of kernel layout.
The scale belongs to the inverse here. Reusing a power-of-two input
scale across these lengths would change the product. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.MixedTransform
open Spectral FusedCarry

def r3 : K := 18446744065119617025
def r5 : K := 1373043270956696022

theorem three : orderOf r3 = 3 := by
  let _ : Fact (Nat.Prime 3) := ⟨by decide⟩
  apply orderOf_eq_prime <;> decide +kernel

theorem five : orderOf r5 = 5 := by
  let _ : Fact (Nat.Prime 5) := ⟨by decide⟩
  apply orderOf_eq_prime <;> decide +kernel

theorem fifteen : orderOf (r3*r5) = 15 := by
  rw [(Commute.all r3 r5).orderOf_mul_eq_mul_orderOf_of_coprime
    (by rw [three,five]; decide), three, five]

theorem extend {m s : ℕ} {w : K} (hw : orderOf w = m)
    (odd : m.Coprime 2) (hs : s ≤ 25) :
    orderOf (w * root s) = m * 2^s := by
  have h : orderOf (root s) = 2^s := Field.exact_root_order s hs
  rw [(Commute.all w (root s)).orderOf_mul_eq_mul_orderOf_of_coprime
    (by rw [hw,h]; exact odd.pow_right s),hw,h]

-- The cross term is an entire number of periods. Both dimensions
-- therefore use small transforms without intermediate twiddles.
theorem split {m n : ℕ} {w : K} (hw : orderOf w = m*n) (a b c d : ℕ) :
    w^((a*m+b*n)*(c*m+d*n)) =
      (w^(m*m))^(a*c) * (w^(n*n))^(b*d) := by
  rw [show (a*m+b*n)*(c*m+d*n) = m*m*(a*c)+n*n*(b*d)+m*n*(a*d+b*c) by ring,
    pow_add, pow_add, pow_mul w (m*n), period hw, one_pow, mul_one,
    pow_mul w (m*m), pow_mul w (n*n)]

-- Coordinate injectivity modulo the transform length. This includes the
-- wrap of a combined address that is larger than a single tile.
theorem unique {m n a b c d : ℕ} (co : m.Coprime n)
    (ha : a < n) (hb : b < m) (hc : c < n) (hd : d < m)
    (h : (a*m+b*n) % (m*n) = (c*m+d*n) % (m*n)) :
    a = c ∧ b = d := by
  have x := congrArg (· % n) h
  have y := congrArg (· % m) h
  rw [Nat.mod_mod_of_dvd _ (dvd_mul_left n m),Nat.mod_mod_of_dvd _ (dvd_mul_left n m),
    Nat.add_mul_mod_self_right,Nat.add_mul_mod_self_right] at x
  rw [Nat.mod_mod_of_dvd _ (dvd_mul_right m n),Nat.mod_mod_of_dvd _ (dvd_mul_right m n),
    Nat.add_comm,Nat.add_mul_mod_self_right,Nat.add_comm (c*m),Nat.add_mul_mod_self_right] at y
  have ea : a % n = c % n := Nat.ModEq.cancel_right_of_coprime co.symm x
  have eb : b % m = d % m := Nat.ModEq.cancel_right_of_coprime co y
  rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hc] at ea
  rw [Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt hd] at eb
  exact ⟨ea,eb⟩

theorem product {n i : ℕ} {w : K} (hw : orderOf w = n) (a b : List ℤ)
    (fits : (convolution a b).length ≤ n) (hi : i < n) (unit : (n : K) ≠ 0) :
    (n : K)⁻¹ * (∑ k ∈ Finset.range n,
      atRoot (w^k) a * atRoot (w^k) b * ((w^k)^i)⁻¹) =
        (((convolution a b)[i]?.getD 0 : ℤ) : K) := by
  have h := extractOrder hw (by omega) hi (convolution a b) 0 (by simpa)
  simp only [pow_zero,one_mul,Nat.zero_le,ite_true,Nat.sub_zero,at_product] at h
  rw [h,inv_mul_cancel_left₀ unit]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.MixedTransform
