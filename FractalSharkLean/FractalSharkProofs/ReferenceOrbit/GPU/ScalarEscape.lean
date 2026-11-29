module

public import FractalSharkProofs.ReferenceOrbit.GPU.NativeLAv2
import Mathlib.Tactic.NormNum

/-! A finite precision discrepancy in the plain CUDA LA v2 scalar tail.
    For a two-entry zero reference, every accepted update rebases by exhaustion
    to the zero cursor. With AT and LA jumps inactive, the two represented
    components are the entire evolving state of the scalar evaluator. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape

open CpuArithmetic (Mantissa pow2)
open LAv2DisplacementFixture (roundGrid roundGrid_value)

/-- Bound the fixture arithmetic to normal binary32 magnitudes or zero.
    The upper bound covers both formats and rules out overflow at each round. -/
def InRange (x : ℚ) : Prop := x = 0 ∨ (2 : ℚ) ^ (-126 : ℤ) ≤ |x| ∧ |x| ≤ 2 ^ 16

instance (x : ℚ) : Decidable (InRange x) := by unfold InRange; infer_instance

def unit (format : Mantissa) (x : ℚ) : ℚ :=
  (2 : ℚ) ^ max (Int.log 2 |x| + 1 - format.bits) format.subnormalShift

private theorem unit_cast (format : Mantissa) {x : ℚ} (hx : x ≠ 0) :
    (unit format x : ℝ) = format.unit (x : ℝ) := by
  have hlo : (2 : ℚ) ^ (Int.log 2 |x| + 1 - 1) ≤ |x| := by
    simpa using Int.zpow_log_le_self (b := 2) (by decide) (abs_pos.mpr hx)
  have hhi : |x| < (2 : ℚ) ^ (Int.log 2 |x| + 1) :=
    Int.lt_zpow_succ_log_self (b := 2) (by decide) _
  have hBinade : SampleConversion.exponent (x : ℝ) = Int.log 2 |x| + 1 :=
    SampleConversion.exponent_of_bin
      (by simpa only [Rat.cast_zpow, Rat.cast_ofNat, Rat.cast_abs] using
        (Rat.cast_le (K := ℝ)).mpr hlo)
      (by simpa only [Rat.cast_zpow, Rat.cast_ofNat, Rat.cast_abs] using
        (Rat.cast_lt (K := ℝ)).mpr hhi)
  unfold unit Mantissa.unit pow2
  rw [hBinade]
  simp only [Rat.cast_zpow, Rat.cast_ofNat]

private theorem operand_eq (format : Mantissa) {x : ℚ} (h : InRange x) :
    NativeLAv2.instructionOperand format true (x : ℝ) = (x : ℝ) := by
  cases format with
  | binary64 => rfl
  | binary32 =>
    rcases h with rfl | ⟨hlo, _⟩
    · simp [NativeLAv2.instructionOperand, NativeLAv2.flush32, NativeLAv2.minNormal32, pow2]
    · have hloReal : NativeLAv2.minNormal32 ≤ |(x : ℝ)| := by
        unfold NativeLAv2.minNormal32 pow2
        simpa only [Rat.cast_zpow, Rat.cast_ofNat, Rat.cast_abs] using
          (Rat.cast_le (K := ℝ)).mpr hlo
      simp [NativeLAv2.instructionOperand, NativeLAv2.flush32, not_lt_of_ge hloReal]

private theorem representable_bound (format : Mantissa) {x : ℚ} (h : InRange x) :
    |(x : ℝ)| ≤ format.largest := by
  have hx : |(x : ℝ)| ≤ 2 ^ 16 := by
    rcases h with rfl | ⟨_, hhi⟩
    · norm_num
    · exact_mod_cast hhi
  refine hx.trans ?_
  have hq : (2 : ℚ) ^ (16 : ℕ) ≤
      (2 : ℚ) ^ format.maxExponent - (2 : ℚ) ^ (format.maxExponent - format.bits) := by
    cases format <;> decide +kernel
  simpa only [Mantissa.largest, pow2, Rat.cast_sub, Rat.cast_zpow, Rat.cast_pow, Rat.cast_ofNat]
    using (Rat.cast_le (K := ℝ)).mpr hq

/-- Each successful operation checks the exact expression and its rounded
    result. An out-of-range instruction invalidates the fixture calculation. -/
def round (format : Mantissa) (x : ℚ) : Option ℚ :=
  let y := roundGrid x (unit format x)
  if InRange x ∧ InRange y then some y else none

/-- Every checked operation is the format's native nearest-even rounding.
    The binary32 operand and result flushes leave the checked values intact. -/
theorem round_sound {format : Mantissa} {x y : ℚ} (h : round format x = some y) :
    format.round (x : ℝ) = some (y : ℝ) ∧
      NativeLAv2.instructionOperand format true (x : ℝ) = (x : ℝ) ∧
      NativeLAv2.instructionOperand format true (y : ℝ) = (y : ℝ) := by
  unfold round at h
  dsimp only at h
  split at h
  next hRange =>
    have hy := Option.some.inj h
    subst y
    refine ⟨?_, operand_eq format hRange.1, operand_eq format hRange.2⟩
    by_cases hx : x = 0
    · subst x
      simp [Mantissa.round, roundGrid]
    · have hRounded : (roundGrid x (unit format x) : ℝ) =
          SampleConversion.nearestEven (x : ℝ) (format.unit (x : ℝ)) := by
        rw [roundGrid_value, unit_cast format hx]
      have hxReal : (x : ℝ) ≠ 0 := by exact_mod_cast hx
      have hBound := representable_bound format hRange.2
      rw [hRounded] at hBound
      simp [Mantissa.round, hxReal, hBound, hRounded]
  next => cases h

/-- A fused operation applies the same checked round to the exact product
    plus its addend. Its operands come from the initial parameter or an earlier
    checked round, so flush-to-zero also leaves those operands unchanged. -/
theorem fused_round_sound {format : Mantissa} {a b c y : ℚ}
    (ha : InRange a) (hb : InRange b) (hc : InRange c)
    (h : round format (a * b + c) = some y) :
    NativeLAv2.fma format true (a : ℝ) (b : ℝ) (c : ℝ) = some (y : ℝ) := by
  have hr := round_sound h
  push_cast at hr
  simp [NativeLAv2.fma, operand_eq format ha, operand_eq format hb, operand_eq format hc,
    hr.1, hr.2.2]

/-- Select separate multiplication or contraction of the left or right
    product. The imaginary update also uses these choices for the two ways
    to place its contracted product relative to the parameter addition. -/
inductive Contraction where
  | separate | left | right
  deriving DecidableEq

def sumProducts (r : ℚ → Option ℚ) (schedule : Contraction) (a b : ℚ)
    (subtract : Bool) : Option ℚ := do
  let left ← if schedule = .left then some a else r a
  let right ← if schedule = .right then some b else r b
  r (if subtract then left - right else left + right)

def parameter : ℚ × ℚ := (-391 / 2 ^ 14, 1 + 1 / 2 ^ 13)

theorem parameter_exact (format : Mantissa) :
    round format parameter.1 = some parameter.1 ∧ round format parameter.2 = some parameter.2 := by
  cases format <;> decide +kernel

/-- The exact expression between calls to `round` specifies the instruction
    grouping. The zero reference contributes only exact additions of zero. -/
def attempt (format : Mantissa) (real imag measure : Contraction) (z : ℚ × ℚ) :
    Option ((ℚ × ℚ) × ℚ) := do
  let r := round format
  let reProducts ← sumProducts r real (z.1 * z.1) (z.2 * z.2) true
  let x ← r (reProducts + parameter.1)
  let xy := z.1 * z.2
  let y ← match imag with
    | .right => do
      let product ← r xy
      let addend ← r (product + parameter.2)
      r (xy + addend)
    | other => do
      let products ← sumProducts r other xy xy false
      r (products + parameter.2)
  let norm ← sumProducts r measure (x * x) (y * y) false
  pure ((x, y), norm)

structure Run where
  states : List (ℚ × ℚ)
  escaped : Bool

def Run.completed (r : Run) : ℕ := r.states.length - 1

/-- States include the entry state and every accepted update. A rejected
    candidate leaves the completed count unchanged. `none` means an invalid
    instruction encountered by the checker. -/
def run (format : Mantissa) (real imag measure : Contraction) :
    ℕ → (ℚ × ℚ) → Option Run
  | 0, z => some ⟨[z], false⟩
  | fuel + 1, z => do
    let (next, norm) ← attempt format real imag measure z
    if norm > 256 then
      pure ⟨[z], true⟩
    else
      let rest ← run format real imag measure fuel next
      pure { rest with states := z :: rest.states }

def Checked (result : Option Run) (property : Run → Prop) : Prop :=
  match result with
  | some trace => property trace
  | none => False

instance (result : Option Run) (property : Run → Prop) [∀ t, Decidable (property t)] :
    Decidable (Checked result property) :=
  match result with
  | some trace => inferInstanceAs (Decidable (property trace))
  | none => isFalse id

set_option maxRecDepth 30000 in
set_option maxHeartbeats 0 in
/-- View 26 pixel (97,78) motivates the finite cap/escape discrepancy. The
    native capture checks that pixel's terminal guards. The distinct states
    below belong to this independent fixture, whose two formats receive the
    very same parameter. Distinct represented values rule out a repeat of the
    raw state words, including when either sign of zero is available. -/
theorem float_caps_without_repeat (real imag measure : Contraction) :
    Checked (run .binary32 real imag measure 50 (0, 0))
      (fun t => t.completed = 50 ∧ t.escaped = false ∧ t.states.Nodup) := by
  cases real <;> cases imag <;> cases measure <;> decide +kernel

set_option maxRecDepth 30000 in
set_option maxHeartbeats 0 in
theorem double_escapes (real imag measure : Contraction) :
    Checked (run .binary64 real imag measure 50 (0, 0))
      (fun t => t.completed = 48 ∧ t.escaped = true) := by
  cases real <;> cases imag <;> cases measure <;> decide +kernel

set_option maxRecDepth 30000 in
set_option maxHeartbeats 0 in
theorem float_escapes_later (real imag measure : Contraction) :
    Checked (run .binary32 real imag measure 60 (0, 0))
      (fun t => 54 ≤ t.completed ∧ t.completed ≤ 56 ∧ t.escaped = true) := by
  cases real <;> cases imag <;> cases measure <;> decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape
