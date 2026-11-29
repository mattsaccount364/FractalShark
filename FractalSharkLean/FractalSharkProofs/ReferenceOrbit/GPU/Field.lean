module

public import FractalSharkProofs.ReferenceOrbit.GPU.Montgomery
public import Mathlib.Tactic.Primality.Lucas
public import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Tactic.NormNum.Prime

/-! Finite certificates for the concrete Goldilocks constants. The root
checks use modular powers with short intermediate integers. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Field

open Montgomery (prime)
open Mathlib.Tactic.Primality (lucasCheck powMod)

def generator : ℕ := 7

def factors : List (ℕ × ℕ) :=
  [(2, 32), (3, 1), (5, 1), (17, 1), (257, 1), (65537, 1)]

set_option maxRecDepth 3000 in
theorem prime_prime : prime.Prime := by
  apply Mathlib.Tactic.Primality.prime_of_lucasCheck (a := generator) (factorization := factors)
  · intro f hf
    simp only [factors, List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl | rfl | rfl | rfl | rfl <;> norm_num
  · decide +kernel

def root (stage : ℕ) : ℕ := powMod generator ((prime - 1) / 2 ^ stage) prime

def rootValid (stage : ℕ) : Bool :=
  (powMod (root stage) (2 ^ stage) prime == 1) &&
    (stage == 0 || powMod (root stage) (2 ^ (stage - 1)) prime == prime - 1)

set_option maxRecDepth 4000 in
theorem root_checks : (List.range 26).all rootValid = true := by decide +kernel

theorem root_order (stage : ℕ) (hstage : stage ≤ 25) :
    (root stage) ^ (2 ^ stage) % prime = 1 ∧
      (stage = 0 ∨ (root stage) ^ (2 ^ (stage - 1)) % prime = prime - 1) := by
  have h := List.all_eq_true.mp root_checks stage (List.mem_range.mpr (by omega))
  simpa [rootValid, Mathlib.Tactic.Primality.powMod_def] using h

theorem exact_root_order (stage : ℕ) (hstage : stage ≤ 25) :
    orderOf (root stage : ZMod prime) = 2 ^ stage := by
  obtain ⟨hfull, hhalf⟩ := root_order stage hstage
  let z := (root stage : ZMod prime)
  have hz : z ^ (2 ^ stage) = 1 := by
    dsimp only [z]
    rw [← Nat.cast_pow, ← ZMod.natCast_mod, hfull, Nat.cast_one]
  obtain ⟨k, hk, horder⟩ := (Nat.dvd_prime_pow (by decide : Nat.Prime 2)).mp
    (orderOf_dvd_of_pow_eq_one hz)
  have hks : k = stage := by
    by_contra hne
    have hp : orderOf z ∣ 2 ^ (stage - 1) := by
      rw [horder]
      exact pow_dvd_pow _ (by omega)
    have he := orderOf_dvd_iff_pow_eq_one.mp hp
    rcases hhalf with hzero | hbad
    · omega
    · dsimp only [z] at he
      rw [← Nat.cast_pow, ← ZMod.natCast_mod, hbad] at he
      have hv := congrArg ZMod.val he
      rw [ZMod.val_natCast, Nat.mod_eq_of_lt (by decide : prime - 1 < prime),
        ZMod.val_one'' (by decide : prime ≠ 1)] at hv
      exact (by decide : prime - 1 ≠ 1) hv
  rw [horder, hks]

/-- The standard-residue inputs to `ReferenceInputScaleR`. The release
kernel uses the Montgomery-scaled residue or its even-stage shift. -/
def inputScales : List ℕ :=
  [0x0080007FFF800000, 0x7FFFFFFF00000001, 0x0040003FFFC00000, 0xBFFFFFFF00000001,
   0x0020001FFFE00000, 0xDFFFFFFF00000001, 0x0010000FFFF00000, 0xEFFFFFFF00000001,
   0x00080007FFF80000, 0xF7FFFFFF00000001, 0x00040003FFFC0000, 0xFBFFFFFF00000001,
   0x00020001FFFE0000, 0xFDFFFFFF00000001, 0x00010000FFFF0000, 0xFEFFFFFF00000001,
   0x000080007FFF8000, 0xFF7FFFFF00000001, 0x000040003FFFC000, 0xFFBFFFFF00000001,
   0x000020001FFFE000, 0xFFDFFFFF00000001, 0x000010000FFFF000, 0xFFEFFFFF00000001,
   0x0000080007FFF800]

def inputScale : ℕ → ℕ
  | 0 => 0
  | stage + 1 => inputScales[stage]?.getD 0

def scaleValid (stage : ℕ) : Bool :=
  let s := inputScale stage
  (s * s * 2 ^ stage * Montgomery.radix % prime == 1) &&
    (stage % 2 != 0 || s * Montgomery.radix % prime == 2 ^ (32 - stage / 2))

set_option maxRecDepth 4000 in
theorem scale_checks : (List.range 25).all (fun i => scaleValid (i + 1)) = true := by decide +kernel

theorem input_scale_valid (stage : ℕ) (hmin : 1 ≤ stage) (hmax : stage ≤ 25) :
    inputScale stage ^ 2 * 2 ^ stage * Montgomery.radix % prime = 1 ∧
      (stage % 2 ≠ 0 ∨ inputScale stage * Montgomery.radix % prime = 2 ^ (32 - stage / 2)) := by
  have ha := List.all_eq_true.mp scale_checks (stage - 1) (List.mem_range.mpr (by omega))
  have hn : stage - 1 + 1 = stage := by omega
  simpa [scaleValid, hn, pow_two] using ha

/-- The largest coefficient allowance is for the reconstructed FourWay
imaginary derivative. Linear addends are inserted after the signed lift. -/
theorem centered_headroom :
    12 * 2 ^ 25 * ((2 ^ 16 - 1 : ℕ) ^ 2) < (prime - 1) / 2 := by
  decide +kernel

theorem coefficient_headroom {transformLength coefficient : ℕ}
    (hN : transformLength ≤ 2 ^ 25)
    (hc : coefficient ≤ 12 * transformLength * ((2 ^ 16 - 1 : ℕ) ^ 2)) :
    coefficient < (prime - 1) / 2 := by
  exact hc.trans_lt ((Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 12 hN)).trans_lt
    centered_headroom)

end FractalSharkProofs.ReferenceOrbit.GPU.Field
