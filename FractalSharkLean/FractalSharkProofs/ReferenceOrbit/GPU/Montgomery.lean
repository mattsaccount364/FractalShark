module

public import Mathlib.Data.Nat.ModEq
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The three inline PTX blocks in CUDA `NTT::MontgomeryMul`. Registers are
represented by their unsigned values. The radix is written as a numeral so
that linear arithmetic can reason about splits and carries directly. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Montgomery

set_option maxRecDepth 2000

def radix : ℕ := 0x10000000000000000
def prime : ℕ := 0xFFFFFFFF00000001
def negativeInverse : ℕ := 0xFFFFFFFEFFFFFFFF
def rSquared : ℕ := 0xFFFFFFFE00000001
def inverseRadix : ℕ := 0xFFFFFFFE00000001

def lo (x : ℕ) : ℕ := x % radix
def hi (x : ℕ) : ℕ := x / radix

structure Products where
  productLow : ℕ
  productHigh : ℕ
  multiplier : ℕ
  correctionLow : ℕ
  correctionHigh : ℕ
  deriving DecidableEq

/-- The five `mul.lo.u64` and `mul.hi.u64` instructions in operand order. -/
def products (a b : ℕ) : Products :=
  let productLow := lo (a * b)
  let multiplier := lo (productLow * negativeInverse)
  ⟨productLow, hi (a * b), multiplier, lo (multiplier * prime), hi (multiplier * prime)⟩

structure SumRegisters where
  low : ℕ
  high : ℕ
  carry : ℕ
  deriving DecidableEq

/-- `add.cc` replaces the low correction word, `addc.cc` consumes the low
carry and sets the high carry, and `addc 0, 0` reads the remaining flag. -/
def addWords (w : Products) : SumRegisters :=
  let lowSum := w.productLow + w.correctionLow
  let highSum := w.productHigh + w.correctionHigh + hi lowSum
  ⟨lo lowSum, lo highSum, hi highSum⟩

/-- The unsigned subtraction wraps even when only the carry predicate is true. -/
def correct (s : SumRegisters) : ℕ :=
  if s.carry ≠ 0 ∨ prime ≤ s.high then lo (radix + s.high - prime) else s.high

def run (a b : ℕ) : ℕ := correct (addWords (products a b))

def unreduced (a b : ℕ) : ℕ := a * b + (products a b).multiplier * prime

theorem negative_inverse : (negativeInverse * prime) % radix = radix - 1 := by decide +kernel
theorem inverse_radix : (radix * inverseRadix) % prime = 1 := by decide +kernel
theorem r_squared : radix ^ 2 % prime = rSquared := by decide +kernel

private theorem radix_pos : 0 < radix := by decide

private theorem split (n : ℕ) : lo n + radix * hi n = n := Nat.mod_add_div _ _

theorem low_cancels (a b : ℕ) : lo (unreduced a b) = 0 := by
  let t := a * b
  let x := lo t
  have hx : x ≡ t [MOD radix] := Nat.mod_modEq _ _
  have hm : (products a b).multiplier ≡ x * negativeInverse [MOD radix] :=
    Nat.mod_modEq _ _
  have hi' : negativeInverse * prime ≡ radix - 1 [MOD radix] := by
    show (negativeInverse * prime) % radix = (radix - 1) % radix
    rw [negative_inverse, Nat.mod_eq_of_lt (by decide : radix - 1 < radix)]
  have hprod : (products a b).multiplier * prime ≡ x * (radix - 1) [MOD radix] :=
    (hm.mul_right prime).trans (by
    rw [Nat.mul_assoc]
    exact hi'.mul_left x)
  have h := hx.symm.add hprod
  have hv : x + x * (radix - 1) = x * radix := by
    calc
      x + x * (radix - 1) = x * (1 + (radix - 1)) := by ring
      _ = x * radix := by congr 1
  change (t + (products a b).multiplier * prime) % radix =
    (x + x * (radix - 1)) % radix at h
  rw [hv, Nat.mul_mod_left] at h
  exact h

/-- Both words and the final flag reconstruct the sum. This identity also
covers the 129th bit, which the high word alone cannot represent. -/
theorem words_reconstruct (a b : ℕ) :
    let s := addWords (products a b)
    s.low + radix * (s.high + radix * s.carry) = unreduced a b := by
  dsimp [addWords, products, unreduced]
  rw [split]
  have ht := split (a * b)
  have hm := split (lo (lo (a * b) * negativeInverse) * prime)
  have hs := split (lo (a * b) + lo (lo (lo (a * b) * negativeInverse) * prime))
  calc
    _ = (lo (a * b) + lo (lo (lo (a * b) * negativeInverse) * prime)) +
          (radix * hi (a * b) + radix * hi (lo (lo (a * b) * negativeInverse) * prime)) := by
      rw [Nat.mul_add, Nat.mul_add]
      omega
    _ = _ := by omega

theorem registers (a b : ℕ) :
    let s := addWords (products a b)
    let u := hi (unreduced a b)
    s.low = 0 ∧ s.high = lo u ∧ s.carry = hi u := by
  let s := addWords (products a b)
  let u := hi (unreduced a b)
  have hwords : s.low + radix * (s.high + radix * s.carry) = unreduced a b :=
    words_reconstruct a b
  have hsLow : s.low < radix := Nat.mod_lt _ radix_pos
  have hsHigh : s.high < radix := Nat.mod_lt _ radix_pos
  have hc := low_cancels a b
  have hu := split (unreduced a b)
  change lo (unreduced a b) + radix * u = unreduced a b at hu
  rw [hc, zero_add] at hu
  rw [← hu] at hwords
  have hs : s.low = 0 ∧ s.high + radix * s.carry = u := by
    unfold radix at *
    omega
  refine ⟨hs.1, ?_, ?_⟩
  · change s.high = lo u
    rw [← hs.2, lo, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hsHigh]
  · change s.carry = hi u
    rw [← hs.2, hi, Nat.add_mul_div_left _ _ radix_pos, Nat.div_eq_of_lt hsHigh, zero_add]

private theorem quotient_lt (a b : ℕ) (ht : a * b < prime * radix) :
    hi (unreduced a b) < 2 * prime := by
  have hm : (products a b).multiplier < radix := Nat.mod_lt _ radix_pos
  have hp : 0 < prime := by decide
  have h := Nat.mul_lt_mul_of_pos_right hm hp
  apply (Nat.div_lt_iff_lt_mul radix_pos).2
  dsimp only [unreduced]
  rw [Nat.mul_comm radix prime] at h
  rw [Nat.mul_assoc, Nat.two_mul]
  omega

theorem correction (u : ℕ) (hu : u < 2 * prime) :
    correct ⟨0, lo u, hi u⟩ = (if u < prime then u else u - prime) := by
  by_cases hr : u < radix
  · have hp : prime < radix := by decide
    simp only [correct, lo, hi, Nat.div_eq_of_lt hr, Nat.mod_eq_of_lt hr, ne_eq, not_true_eq_false,
      false_or]
    by_cases ht : u < prime
    · simp [ht, Nat.not_le_of_lt ht]
    · have he : radix + u - prime = (u - prime) + radix := by omega
      rw [ite_eq_left (Nat.le_of_not_gt ht), ite_eq_right ht, he, Nat.add_mod_right]
      exact Nat.mod_eq_of_lt (by omega)
  · have hu' : radix ≤ u ∧ u < radix + radix := by unfold prime radix at *; omega
    have hh : hi u = 1 := by
      unfold hi radix at *
      omega
    have hl : lo u = u - radix := by
      have hs := split u
      rw [hh, Nat.mul_one] at hs
      omega
    have hp : prime < radix := by decide
    have he : radix + (u - radix) - prime = u - prime := by omega
    have hflag : (1 : ℕ) ≠ 0 ∨ prime ≤ u - radix := Or.inl (by decide)
    simp only [correct, hh, hl, ite_eq_left hflag, he, ite_eq_right (show ¬u < prime by omega)]
    exact Nat.mod_eq_of_lt (by omega)

/-- The hardware precondition is weaker than canonical input residues. It
suffices that the product is below `prime * radix`. -/
theorem run_spec (a b : ℕ) (ht : a * b < prime * radix) :
    run a b < prime ∧ run a b * radix ≡ a * b [MOD prime] := by
  let u := hi (unreduced a b)
  obtain ⟨hl, hh, hc⟩ := registers a b
  have hs : addWords (products a b) = ⟨0, lo u, hi u⟩ := by
    cases h : addWords (products a b)
    rw [h] at hl hh hc
    simp_all [u]
  have hr : run a b = if u < prime then u else u - prime := by
    unfold run
    rw [hs, correction u (quotient_lt a b ht)]
  have hu := split (unreduced a b)
  rw [low_cancels, zero_add, Nat.mul_comm] at hu
  have hmod : u * radix ≡ a * b [MOD prime] := by
    change hi (unreduced a b) * radix % prime = (a * b) % prime
    rw [hu, unreduced, Nat.add_mul_mod_self_right]
  by_cases h : u < prime
  · rw [hr, ite_eq_left h]
    exact ⟨h, hmod⟩
  · rw [hr, ite_eq_right h]
    refine ⟨by have hb := quotient_lt a b ht; change u < 2 * prime at hb; omega, ?_⟩
    exact ((Nat.sub_modulus_modEq_iff (Nat.le_of_not_gt h)).2 Nat.ModEq.rfl).mul_right radix |>.trans hmod

theorem run_eq (a b : ℕ) (ha : a < prime) (hb : b < prime) :
    run a b = (a * b * inverseRadix) % prime := by
  have hp : prime < radix := by decide
  obtain ⟨hbound, h⟩ := run_spec a b (Nat.mul_lt_mul_of_lt_of_lt ha (hb.trans hp))
  have hv : radix * inverseRadix ≡ 1 [MOD prime] := by
    show (radix * inverseRadix) % prime = 1 % prime
    exact inverse_radix
  have he : run a b * 1 ≡ a * b * inverseRadix [MOD prime] :=
    (hv.mul_left (run a b)).symm.trans (by
    rw [← Nat.mul_assoc]
    exact h.mul_right inverseRadix)
  change (run a b * 1) % prime = (a * b * inverseRadix) % prime at he
  rwa [Nat.mul_one, Nat.mod_eq_of_lt hbound] at he

/-- The runtime host implementation uses two wrapping adds and compares
both intermediate words. A carry input of one cannot overflow both adds. -/
def hostAdd (a b carry : ℕ) : ℕ × ℕ :=
  let partialSum := lo (a + b)
  let result := lo (partialSum + carry)
  (result, if partialSum < a ∨ result < partialSum then 1 else 0)

theorem host_add (a b carry : ℕ) (ha : a < radix) (hb : b < radix) (hc : carry ≤ 1) :
    hostAdd a b carry = (lo (a + b + carry), hi (a + b + carry)) := by
  apply Prod.ext
  · dsimp [hostAdd, lo]
    rw [Nat.mod_add_mod]
  · change (if lo (a + b) < a ∨ lo (lo (a + b) + carry) < lo (a + b) then 1 else 0) =
      hi (a + b + carry)
    by_cases h : lo (a + b) < a ∨ lo (lo (a + b) + carry) < lo (a + b)
    · rw [ite_eq_left h]
      unfold lo hi radix at *
      omega
    · rw [ite_eq_right h]
      unfold lo hi radix at *
      omega

def hostWords (words : Products) : SumRegisters :=
  let low := hostAdd words.productLow words.correctionLow 0
  let high := hostAdd words.productHigh words.correctionHigh low.2
  ⟨low.1, high.1, high.2⟩

theorem host_words_eq (w : Products) (hl : w.productLow < radix) (hcl : w.correctionLow < radix)
    (hh : w.productHigh < radix) (hch : w.correctionHigh < radix) :
    hostWords w = addWords w := by
  have hc : hi (w.productLow + w.correctionLow) ≤ 1 := by
    unfold hi radix at *
    omega
  change ⟨(hostAdd w.productLow w.correctionLow 0).1,
      (hostAdd w.productHigh w.correctionHigh (hostAdd w.productLow w.correctionLow 0).2).1,
      (hostAdd w.productHigh w.correctionHigh (hostAdd w.productLow w.correctionLow 0).2).2⟩ =
    addWords w
  rw [host_add _ _ 0 hl hcl (by decide)]
  simp only [Nat.add_zero]
  rw [host_add _ _ _ hh hch hc]
  rfl

def hostRun (a b : ℕ) : ℕ := correct (hostWords (products a b))

theorem host_run_eq (a b : ℕ) (ha : a < radix) (hb : b < radix) : hostRun a b = run a b := by
  let w := products a b
  have hl : w.productLow < radix := Nat.mod_lt _ radix_pos
  have hcl : w.correctionLow < radix := Nat.mod_lt _ radix_pos
  have hh : w.productHigh < radix :=
    (Nat.div_lt_iff_lt_mul radix_pos).mpr (Nat.mul_lt_mul_of_lt_of_lt ha hb)
  have hm : w.multiplier < radix := Nat.mod_lt _ radix_pos
  have hch : w.correctionHigh < radix :=
    (Nat.div_lt_iff_lt_mul radix_pos).mpr
      (Nat.mul_lt_mul_of_lt_of_lt hm (by decide : prime < radix))
  exact congrArg correct (host_words_eq w hl hcl hh hch)

theorem enter (x : ℕ) (hx : x < prime) : run x rSquared = x * radix % prime := by
  have hscale : rSquared * inverseRadix % prime = radix % prime := by decide +kernel
  rw [run_eq x rSquared hx (by decide), Nat.mul_assoc, Nat.mul_mod x, hscale, ← Nat.mul_mod]

theorem exit_enter (x : ℕ) (hx : x < prime) : run (run x rSquared) 1 = x := by
  have hp : 0 < prime := by decide
  have he : run x rSquared < prime := by rw [enter _ hx]; exact Nat.mod_lt _ hp
  rw [run_eq _ _ he (by decide), Nat.mul_one, enter _ hx,
    Nat.mod_mul_mod, Nat.mul_assoc, Nat.mul_mod x, inverse_radix]
  simp [Nat.mod_eq_of_lt hx]

end FractalSharkProofs.ReferenceOrbit.GPU.Montgomery
