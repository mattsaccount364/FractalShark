module

public import FractalSharkProofs.ReferenceOrbit.GPU.Montgomery
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The input packer and the output mantissa window. The input packer's
specialized multiplier currently uses at most 86 bits. The arithmetic proof
also covers the wider candidate products up to 95 bits. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Packing

open Montgomery (radix prime lo hi)

def foldWeight : ℕ := 4294967295
def fold (x : ℕ) : ℕ := lo x + hi x * foldWeight

theorem split_scale (coefficient scale : ℕ) :
    coefficient * scale = coefficient * (scale % 4294967296) +
      (coefficient * (scale / 4294967296)) * 4294967296 := by
  conv_lhs => rw [← Nat.mod_add_div scale 4294967296]
  ring

theorem fold_mod (x : ℕ) : fold x % prime = x % prime := by
  have hw : foldWeight ≡ radix [MOD prime] := by decide +kernel
  have h := (hw.mul_left (hi x)).add_left (lo x)
  have he : lo x + hi x * radix = x := Nat.mod_add_div' x radix
  change (lo x + hi x * foldWeight) % prime = (lo x + hi x * radix) % prime at h
  simpa only [fold, he] using h

/-- A coefficient of up to 31 bits times a 64-bit residue can overflow the first
folded sum. Folding that carry leaves a word strictly below the radix. -/
theorem second_fold_fits (x : ℕ) (hx : x < radix + 2147483648 * foldWeight) :
    fold x < radix := by
  by_cases h : x < radix
  · simp [fold, hi, lo, Nat.div_eq_of_lt h, Nat.mod_eq_of_lt h, h]
  · have hhi : hi x = 1 := by unfold hi radix foldWeight at *; omega
    have hlo : lo x = x - radix := by
      have he := Nat.mod_add_div' x radix
      change lo x + hi x * radix = x at he
      rw [hhi, Nat.one_mul] at he
      omega
    rw [fold, hhi, hlo, Nat.one_mul]
    unfold radix foldWeight at *
    omega

def scaledB16 (a b : ℕ) : ℕ :=
  let result := fold (fold (a * b))
  if prime ≤ result then result - prime else result

theorem scaled_wide_eq (a b : ℕ) (ha : a < 2147483648) (hb : b < radix) :
    scaledB16 a b = a * b % prime := by
  have hr : 0 < radix := by decide
  have hp : hi (a * b) < 2147483648 :=
    (Nat.div_lt_iff_lt_mul hr).mpr (Nat.mul_lt_mul_of_lt_of_lt ha hb)
  have hl : lo (a * b) < radix := Nat.mod_lt _ hr
  have hw : 0 < foldWeight := by decide
  have hm := Nat.mul_lt_mul_of_pos_right hp hw
  have hx : fold (a * b) < radix + 2147483648 * foldWeight := Nat.add_lt_add hl hm
  let result := fold (fold (a * b))
  have hfits : result < radix := second_fold_fits _ hx
  have hbelow : radix < 2 * prime := by decide
  suffices (if prime ≤ result then result - prime else result) = result % prime by
    calc
      scaledB16 a b = result % prime := this
      _ = a * b % prime := by dsimp only [result]; rw [fold_mod, fold_mod]
  by_cases hp' : prime ≤ result
  · rw [ite_eq_left hp', Nat.mod_eq_sub_mod hp',
      Nat.mod_eq_of_lt (show result - prime < prime by omega)]
  · have hr' : result < prime := Nat.lt_of_not_ge hp'
    rw [ite_eq_right hp', Nat.mod_eq_of_lt hr']

theorem scaled_b16_eq (a b : ℕ) (ha : a < 65536) (hb : b < radix) :
    scaledB16 a b = a * b % prime :=
  scaled_wide_eq a b (by omega) hb

/-- A residual bit shift can extend the B16 support by one coefficient.
Whole B16 shifts leave the existing number of coefficients unchanged. -/
def packedWidth (limbs shift : ℕ) : ℕ :=
  2 * limbs + shift / 16 + if shift % 16 = 0 then 0 else 1

theorem packed_width (limbs shift magnitude : ℕ) (h : magnitude < 2 ^ (32 * limbs)) :
    magnitude * 2 ^ shift < (2 ^ 16) ^ packedWidth limbs shift := by
  have hs : 32 * limbs + shift ≤ 16 * packedWidth limbs shift := by
    unfold packedWidth
    split <;> omega
  rw [← pow_mul]
  calc
    magnitude * 2 ^ shift < 2 ^ (32 * limbs) * 2 ^ shift :=
      Nat.mul_lt_mul_of_pos_right h (pow_pos (by decide) _)
    _ = 2 ^ (32 * limbs + shift) := (pow_add _ _ _).symm
    _ ≤ 2 ^ (16 * packedWidth limbs shift) := Nat.pow_le_pow_right (by decide) hs

/-- The two highest limbs of a normalized nonzero bucket have exactly 64
significant bits. Discarding the lower limbs loses less than one window unit
before any floating-point conversion. For one-limb storage the padded
window is already exact. -/
theorem window64_bounds (magnitude dropped : ℕ)
    (hlo : 2 ^ (dropped + 63) ≤ magnitude)
    (hhi : magnitude < 2 ^ (dropped + 64)) :
    let window := magnitude / 2 ^ dropped
    2 ^ 63 ≤ window ∧ window < 2 ^ 64 ∧
      magnitude - window * 2 ^ dropped < 2 ^ dropped := by
  have hd : 0 < (2 : ℕ) ^ dropped := pow_pos (by decide) _
  have hmod := Nat.mod_add_div' magnitude (2 ^ dropped)
  have hrem := Nat.mod_lt magnitude hd
  rw [pow_add, Nat.mul_comm] at hlo hhi
  refine ⟨(Nat.le_div_iff_mul_le hd).2 hlo, (Nat.div_lt_iff_lt_mul hd).2 hhi, ?_⟩
  omega

/-- A cast error on the unsigned window scales by the same binary power
as the retained digits. The denominator gives a relative bound against the
original, normalized mantissa, including the bits discarded by the window. -/
theorem window64_conversion (magnitude dropped : ℕ) (rounded allowance scale : ℝ)
    (hlo : 2 ^ (dropped + 63) ≤ magnitude)
    (hcast : |rounded - (magnitude / (2 ^ dropped : ℕ) : ℕ)| ≤ allowance)
    (hscale : 0 < scale) :
    |rounded * (2 : ℝ) ^ dropped * scale - magnitude * scale| <
      ((allowance + 1) / 2 ^ 63) * (magnitude * scale) := by
  let width := (2 : ℝ) ^ dropped
  let window : ℝ := (magnitude / (2 ^ dropped : ℕ) : ℕ)
  let remainder : ℝ := (magnitude % (2 ^ dropped : ℕ) : ℕ)
  have hwidth : 0 < width := pow_pos (by norm_num) _
  have he : remainder + window * width = (magnitude : ℝ) := by
    dsimp only [remainder, window, width]
    exact_mod_cast Nat.mod_add_div' magnitude (2 ^ dropped)
  have hr : remainder < width := by
    dsimp only [remainder, width]
    exact_mod_cast Nat.mod_lt magnitude (show 0 < (2 : ℕ) ^ dropped by positivity)
  have hr0 : 0 ≤ remainder := Nat.cast_nonneg _
  have hp : 0 ≤ (allowance + 1) / (2 : ℝ) ^ 63 := by
    exact div_nonneg (by linarith only [abs_nonneg (rounded - window), hcast]) (by positivity)
  have hm : width * (2 : ℝ) ^ 63 ≤ magnitude := by
    rw [← pow_add]
    exact_mod_cast hlo
  calc
    |rounded * width * scale - magnitude * scale| =
        |(rounded - window) * width - remainder| * scale := by
      rw [← he, show rounded * width * scale - (remainder + window * width) * scale =
        ((rounded - window) * width - remainder) * scale by ring, abs_mul, abs_of_pos hscale]
    _ ≤ (|rounded - window| * width + remainder) * scale := by
      apply mul_le_mul_of_nonneg_right _ hscale.le
      simpa only [sub_eq_add_neg, abs_neg, abs_mul, abs_of_pos hwidth, abs_of_nonneg hr0] using
        abs_add_le ((rounded - window) * width) (-remainder)
    _ < ((allowance + 1) * width) * scale := by
      apply mul_lt_mul_of_pos_right _ hscale
      nlinarith only [hr, mul_le_mul_of_nonneg_right hcast hwidth.le]
    _ = ((allowance + 1) / 2 ^ 63) * (width * 2 ^ 63) * scale := by ring
    _ ≤ ((allowance + 1) / 2 ^ 63) * (magnitude * scale) := by
      simpa only [mul_assoc] using
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hm hp) hscale.le

end FractalSharkProofs.ReferenceOrbit.GPU.Packing
