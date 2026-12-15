module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Wide
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Alternatives
open FusedCarry

/-! Arithmetic conditions for alternative *recurrences*. In particular,
    reducing each product modulo a bank of odd primes does not perform
    fixed-point rescaling. A signed remainder or an equivalent certificate
    is required even if one never reconstructs the full product. -/

structure Pair where
  x : ℤ
  y : ℤ
  deriving Repr, BEq

def residue (p : ℤ) (a : Pair) : Pair := ⟨a.x%p,a.y%p⟩

-- S = 2^p. The four outputs are all at scale S² before division.
def raw (s : ℤ) (c z : Pair) : Pair :=
  ⟨z.x*z.x-z.y*z.y+s*c.x,2*z.x*z.y+s*c.y⟩

def tangent (s : ℤ) (z d : Pair) : Pair :=
  ⟨2*(z.x*d.x-z.y*d.y)+s*s,2*(z.x*d.y+z.y*d.x)⟩

theorem residue_orbit (p s : ℤ) (c z : Pair) :
    residue p (raw (s%p) (residue p c) (residue p z)) = residue p (raw s c z) := by
  simp only [residue,raw]
  congr 1 <;> simp [Int.add_emod,Int.sub_emod,Int.mul_emod]

theorem residue_derivative (p s : ℤ) (z d : Pair) :
    residue p (tangent (s%p) (residue p z) (residue p d)) = residue p (tangent s z d) := by
  simp only [residue,tangent]
  congr 1 <;> simp [Int.add_emod,Int.sub_emod,Int.mul_emod]

/-- This uses the truncating quotient, including negative inputs. -/
theorem scale_residue (x s p inv : ℤ) (hi : (s*inv)%p = 1%p) :
    ((x-x.tmod s)*inv)%p = (x.tdiv s)%p := by
  have t : x-x.tmod s = x.tdiv s*s := by
    exact (Int.tdiv_mul_self _ _).symm
  rw [t,mul_assoc,Int.mul_emod,hi,← Int.mul_emod,mul_one]

theorem ambiguous :
    (2:ℤ)%5 = 7%5 ∧ (2:ℤ).tdiv 2 %5 ≠ (7:ℤ).tdiv 2 %5 := by decide +kernel

/-- Exact base extension by one prime. The old lift may be noncanonical.
    The multiplier below is a mixed-radix digit. -/
def extend (x m y p inv : ℤ) := x + m * (((y-x)*inv)%p)

theorem extension (x m y p inv : ℤ) (hi : (m*inv)%p = 1%p) :
    extend x m y p inv %m = x%m ∧ extend x m y p inv %p = y%p := by
  unfold extend
  constructor
  · rw [Int.add_mul_emod_self_left]
  · have h : (m * (((y-x)*inv)%p))%p = (y-x)%p := by
      rw [Int.mul_emod,Int.emod_emod,← Int.mul_emod,
        show m*((y-x)*inv) = (y-x)*(m*inv) by ring,
        Int.mul_emod,hi,← Int.mul_emod,mul_one]
    rw [Int.add_emod,h,← Int.add_emod]
    simp

/-- A representative alone suffices to decide sign only with a checked
    range. Extending the base must precede any comparison outside it. -/
theorem lift (m : ℕ) (x : ℤ) (odd : m%2=1) (range : 2*x.natAbs < m) :
    centered m (x%m).toNat = x :=
  centered_recovers _ _ (by omega) odd (by omega) (by omega)

-- A representation-only worst case, before scale reduction. This is a
-- witness for a bank required to support arbitrary full-width squaring.
def repeated : ℕ → ℕ → ℕ
  | n, 0 => 2^n
  | n, k+1 => repeated n k * repeated n k

theorem growth (n k : ℕ) : repeated n k = 2^(n*2^k) := by
  induction k with
  | zero => simp [repeated]
  | succ i ih => rw [repeated,ih,← pow_add,pow_succ,← mul_assoc,mul_two]

theorem channels (n k count : ℕ) (fits : 2*repeated n k < 2^(31*count)) :
    1+n*2^k < 31*count := by
  rw [growth,← pow_succ'] at fits
  by_contra! h
  have u := Nat.pow_le_pow_right (by decide : 0 < 2) (show 31*count ≤ n*2^k+1 by omega)
  omega

/-- Keeping all products in the transform domain without a representation
    repair already fails on a two-digit radix-16 square. -/
theorem carry_counterexample :
    (15:ℕ)^2/16 = 14 ∧ (15^2%16:ℕ)/16 = 0 := by decide +kernel

-- Accept a floating convolution coefficient only when a strict error
-- bound proves unique nearest-integer recovery. Ties must be repaired.
theorem recover_fft (x : ℚ) (a b : ℤ) (ha : |x-a| < 1/2) (hb : |x-b| ≤ 1/2) :
    a=b := by
  rw [abs_lt] at ha
  rw [abs_le] at hb
  have u : (a:ℚ) < b+1 := by linarith
  have v : (b:ℚ) < a+1 := by linarith
  have l : a < b+1 := by exact_mod_cast u
  have r : b < a+1 := by exact_mod_cast v
  omega

theorem fft_budget {m e ρ : ℚ} {n : ℕ} (h : (n:ℚ)*(2*m*e+e^2)+ρ < 1/2)
    {a : ℤ} {x : ℚ} (hx : |x-a| ≤ (n:ℚ)*(2*m*e+e^2)+ρ) :
    |x-a| < 1/2 := hx.trans_lt h

/-- Widen the accumulator after exactly this many unsigned byte products.
    The next product can overflow a signed 32-bit accumulator. -/
theorem byte_limit (n : ℕ) : n*255^2 < 2^31 ↔ n ≤ 33025 := by omega

theorem split_byte (a b c d : ℤ) :
    (a+256*b)*(c+256*d) = a*c+256*(a*d+b*c)+65536*(b*d) := by ring

theorem karatsuba (a b c d r : ℤ) :
    (a+r*b)*(c+r*d) = a*c + r*((a+b)*(c+d)-a*c-b*d)+r^2*(b*d) := by ring

/-- Top product with one truncated block per operand. The remainder
    includes both cross products, even if the bottom diagonal is omitted. -/
theorem high_tail {a b r u v : ℕ} (hu : u < r) (hv : v < r) :
    (a*r+u)*(b*r+v) - a*b*r^2 < (a+b+1)*r^2 := by
  have h := Nat.mul_lt_mul_of_lt_of_lt
    (Nat.add_lt_add_left hu (a*r)) (Nat.add_lt_add_left hv (b*r))
  rw [show (a*r+r)*(b*r+r) = (a+b+1)*r^2 + a*b*r^2 by ring] at h
  have pos : 0 < (a+b+1)*r^2 := by
    have : 0 < r := by omega
    positivity
  omega

/-- If all possible tails fit a single rounding cell no repair is needed. -/
theorem repair_free {a r q t : ℕ} (lo : q*r ≤ a)
    (hi : a+t < (q+1)*r) (x : ℕ) (h : x ≤ t) : (a+x)/r = q := by
  exact Nat.div_eq_of_lt_le (by omega) (by omega)

-- An exact degree-two return map tracks state, sensitivity, curvature
-- and a remainder. Horner evaluation omits precisely the displayed tail.
theorem jet (z d h c e : ℂ) :
    (z+d*e+h*e^2)^2+(c+e) =
      (z^2+c)+(2*z*d+1)*e+(d^2+2*z*h)*e^2 + e^3*(2*d*h+h^2*e) := by ring

theorem halley (z d h t : ℂ) (nz : 2*d^2-z*h ≠ 0) :
    t = (2*z*d)/(2*d^2-z*h) ↔ t*(2*d^2-z*h) = 2*z*d := eq_div_iff nz

theorem secant (z prev x y t : ℂ) (nz : z-prev ≠ 0) :
    t = z*(x-y)/(z-prev) ↔ t*(z-prev) = z*(x-y) := eq_div_iff nz

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Alternatives
