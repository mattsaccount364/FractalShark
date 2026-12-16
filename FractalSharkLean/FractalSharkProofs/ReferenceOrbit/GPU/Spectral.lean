module

public import FractalSharkProofs.ReferenceOrbit.GPU.Field
public import FractalSharkProofs.ReferenceOrbit.GPU.Packing
public import FractalSharkProofs.ReferenceOrbit.GPU.Transform
public import FractalSharkProofs.ReferenceOrbit.GPU.FusedCarry
public import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.Ring.GeomSum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! The B16 spectral path. Frequencies are in natural order at this interface.
A shared permutation can be inserted on both sides of the pointwise product.
The inverse sum is deliberately unnormalized, as in the release kernel. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Spectral
open Montgomery (prime radix)
open FusedCarry

instance goldilocks : Fact prime.Prime := ⟨Field.prime_prime⟩

abbrev K := ZMod prime

/-- Horner evaluation of the signed, little-endian digit stream at a twiddle. -/
def atRoot (w : K) : List ℤ → K
  | [] => 0
  | a :: t => a + w * atRoot w t

theorem at_add (w : K) (a b : List ℤ) :
    atRoot w (addLimbs a b) = atRoot w a + atRoot w b := by
  induction a generalizing b with
  | nil => simp [addLimbs, atRoot]
  | cons x xs ih =>
    cases b with
    | nil => simp [addLimbs, atRoot]
    | cons y ys =>
      simp only [addLimbs, atRoot, Int.cast_add, ih]
      ring

theorem at_scale (w : K) (c : ℤ) (a : List ℤ) :
    atRoot w (a.map (c * ·)) = c * atRoot w a := by
  induction a with
  | nil => simp [atRoot]
  | cons x xs ih =>
    simp only [List.map_cons, atRoot, Int.cast_mul, ih]
    ring

theorem at_product (w : K) (a b : List ℤ) :
    atRoot w (convolution a b) = atRoot w a * atRoot w b := by
  induction a with
  | nil => simp [convolution, atRoot]
  | cons x xs ih =>
    simp only [convolution, at_add, at_scale, atRoot, ih]
    ring

def root (s : ℕ) : K := Field.root s
def factor (s : ℕ) : K := (Field.inputScale s : K)^2 * radix

theorem normalization {s : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25) :
    factor s * (↑(2 ^ s : ℕ) : K) = 1 := by
  have h := congrArg (Nat.cast (R := K)) (Field.input_scale_valid s lo hi).1
  rw [ZMod.natCast_mod, Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_one] at h
  unfold factor
  rw [mul_right_comm]
  exact h

theorem twiddle_period {s : ℕ} (hs : s ≤ 25) : root s ^ (2^s) = 1 := by
  rw [← Field.exact_root_order s hs]
  exact pow_orderOf_eq_one _

/-- Both binary transforms and products with odd radices use the same
inverse. The order, rather than a choice of butterfly, is the invariant. -/
theorem period {n : ℕ} {ζ : K} (hs : orderOf ζ = n) : ζ^n = 1 := by
  rw [← hs, pow_orderOf_eq_one]

theorem orthogonalOrder {n i j : ℕ} {ζ : K} (hs : orderOf ζ = n) (pos : 0 < n) (hi : i < n) (hj : j < n) :
    ∑ k ∈ Finset.range (n), (ζ ^ k)^j * ((ζ ^ k)^i)⁻¹ =
      if i = j then (↑(n : ℕ) : K) else 0 := by
  have hn : ζ ≠ 0 := by
    intro hz
    have h := period hs
    rw [hz, zero_pow pos.ne'] at h
    exact zero_ne_one h
  by_cases h : i = j
  · subst j
    simp [mul_inv_cancel₀ (pow_ne_zero _ (pow_ne_zero _ hn))]
  rw [ite_eq_right h]
  let a := ζ ^ j / ζ ^ i
  have hne : a ≠ 1 := by
    intro e
    have he := (div_eq_one_iff_eq (pow_ne_zero i hn)).mp e
    have ho : orderOf (ζ) = n := hs
    exact h (pow_injOn_Iio_orderOf (x := ζ)
      (show i < orderOf (ζ) by rwa [ho]) (show j < orderOf (ζ) by rwa [ho]) he.symm)
  have hp : a ^ (n) = 1 := by
    unfold a
    rw [div_pow, ← pow_mul, ← pow_mul, Nat.mul_comm j, Nat.mul_comm i, pow_mul,
      pow_mul, period hs, one_pow, one_pow, div_one]
  have hsum := geom_sum_mul a (n)
  rw [hp, sub_self] at hsum
  rw [← (mul_eq_zero.mp hsum).resolve_right (sub_ne_zero.mpr hne)]
  refine Finset.sum_congr rfl fun k _ => ?_
  unfold a
  rw [div_pow, ← pow_mul, ← pow_mul, Nat.mul_comm k j, Nat.mul_comm k i, pow_mul,
    pow_mul, div_eq_mul_inv]

/-- At frequency k the inverse uses the reciprocal twiddle. The extra
power j locates the first coefficient of a suffix in the input stream. -/
theorem extractOrder {n i : ℕ} {ζ : K} (hs : orderOf ζ = n) (pos : 0 < n) (hi : i < n) (xs : List ℤ)
    (j : ℕ) (fits : j + xs.length ≤ n) :
    ∑ k ∈ Finset.range (n),
      ((ζ ^ k)^j * atRoot (ζ ^ k) xs * ((ζ ^ k)^i)⁻¹) =
      (↑(n : ℕ) : K) * (if j ≤ i then ((xs[i-j]?.getD 0 : ℤ) : K) else 0) := by
  induction xs generalizing j with
  | nil => simp [atRoot]
  | cons x xs ih =>
    rw [List.length_cons] at fits
    have h := ih (j+1) (by omega)
    have e (w : K) : w^j * atRoot w (x :: xs) * (w^i)⁻¹ =
        (w^j * (w^i)⁻¹) * x + w^(j+1) * atRoot w xs * (w^i)⁻¹ := by
      rw [atRoot, pow_succ]
      ring
    simp_rw [e]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, orthogonalOrder hs pos hi (by omega), h]
    rcases lt_trichotomy i j with hlt | he | hgt
    · simp [hlt.ne, show ¬ j ≤ i by omega, show ¬ j + 1 ≤ i by omega]
    · subst i
      simp
    · rw [ite_eq_right hgt.ne', ite_eq_left (by omega), ite_eq_left hgt.le,
        show i - j = i - (j+1) + 1 by omega]
      simp

theorem orthogonal {s i j : ℕ} (hs : s ≤ 25) (hi : i < 2^s) (hj : j < 2^s) :
    ∑ k ∈ Finset.range (2^s), (root s ^ k)^j * ((root s ^ k)^i)⁻¹ =
      if i = j then (↑(2^s : ℕ) : K) else 0 := by
  exact orthogonalOrder (ζ := root s) (Field.exact_root_order s hs) (by positivity) hi hj

theorem extract_aux {s i : ℕ} (hs : s ≤ 25) (hi : i < 2^s) (xs : List ℤ)
    (j : ℕ) (fits : j + xs.length ≤ 2^s) :
    ∑ k ∈ Finset.range (2^s),
      ((root s ^ k)^j * atRoot (root s ^ k) xs * ((root s ^ k)^i)⁻¹) =
      (↑(2^s : ℕ) : K) * (if j ≤ i then ((xs[i-j]?.getD 0 : ℤ) : K) else 0) := by
  exact extractOrder (ζ := root s) (Field.exact_root_order s hs) (by positivity) hi xs j fits

def inverse (s : ℕ) (freq : ℕ → K) (i : ℕ) : K :=
  ∑ k ∈ Finset.range (2^s), freq k * ((root s ^ k)^i)⁻¹

theorem inverse_scaled {s i : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25) (a : List ℤ)
    (fits : a.length ≤ 2^s) (idx : i < 2^s) :
    inverse s (fun k => factor s * atRoot (root s ^ k) a) i =
      ((a[i]?.getD 0 : ℤ) : K) := by
  have h := extract_aux hi idx a 0 (by simpa)
  simp only [pow_zero, one_mul, Nat.zero_le, ite_true, Nat.sub_zero] at h
  unfold inverse
  simp only [mul_assoc]
  rw [← Finset.mul_sum, h, ← mul_assoc, normalization lo hi, one_mul]

theorem montgomery (a b : K) :
    (Montgomery.run a.val b.val : K) = a * b * (radix : K)⁻¹ := by
  have hi : (Montgomery.inverseRadix : K) = (radix : K)⁻¹ := by
    apply eq_inv_of_mul_eq_one_right
    rw [← Nat.cast_mul, ← ZMod.natCast_mod, Montgomery.inverse_radix, Nat.cast_one]
  rw [Montgomery.run_eq _ _ a.val_lt b.val_lt, ZMod.natCast_mod, Nat.cast_mul,
    Nat.cast_mul, ZMod.natCast_zmod_val, ZMod.natCast_zmod_val, hi]

def forward (s : ℕ) (a : List ℤ) (k : ℕ) : K :=
  (Field.inputScale s : K) * radix * atRoot (root s ^ k) a

def center (a b : K) : K := Montgomery.run a.val b.val

theorem center_product (s k : ℕ) (a b : List ℤ) :
    center (forward s a k) (forward s b k) =
      factor s * atRoot (root s ^ k) (convolution a b) := by
  have h : (radix : K) ≠ 0 := by
    intro e
    have h := congrArg ZMod.val e
    rw [ZMod.val_natCast, ZMod.val_zero] at h
    exact (by decide : radix % prime ≠ 0) h
  rw [center, montgomery, forward, forward, at_product, factor]
  conv => rhs; rw [← mul_one (_ * (_ * _)), ← mul_inv_cancel₀ h]
  ring

end FractalSharkProofs.ReferenceOrbit.GPU.Spectral
