module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat

/-! Rounded narrow-path examples for ScaledKernels.cuh. Use a two-entry
zero reference, a positive real offset q = S and q/S = 1. The imaginary
and reference terms vanish. After the first accepted step the prefix ends,
the wide displacement is exactly q, and renormalizing gives w = 1 again. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ScaledPerturbation

open GPU.Research.DoubleFloat

/-- The operation order is (s*w)*w + 1, followed by reconstruction and
squaring. None denotes an unrepresentable intermediate. -/
def singleStep (q w : ℚ) : Option ℚ := do
  let s ← single.checked q
  let u ← plus false (← times false (← times false s w) w) 1
  let z ← times false u s
  times false z z

/-- Device double_to_dblflt stores the head and residual directly. -/
def splitScale (q : ℚ) : Option Pair := do
  let d ← double.checked q
  let head ← single.checked d
  return ⟨head, ← single.checked (← double.checked (d - head))⟩

def pairStep (q : ℚ) (w : Pair) : Option Pair := do
  let s ← splitScale q
  let u ← add false (← mul false (← mul false s w) w) ⟨1, 0⟩
  square false (← mul false u s)

/-- A two-attempt cap. The second step is evaluated only when the first
has passed the inclusive test and rebased. -/
def twoSteps {α : Type} (step : ℚ → α → Option α) (zero one : α)
    (accepted : α → Bool) (q : ℚ) : Option ℕ := do
  if !(accepted (← step q zero)) then return 0
  return if accepted (← step q one) then 2 else 1

def count1x32 := twoSteps singleStep 0 1 (fun m => decide (m ≤ 256))
def count2x32 := twoSteps pairStep ⟨0, 0⟩ ⟨1, 0⟩ (fun m => le m ⟨256, 0⟩)

set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

/-- Rounding the scale loses the positive gap. Even with the correct
comparison and ordering, a one-word result can differ from direct iteration. -/
theorem single_examples :
    singleStep (16 + 1 / 2^24) 0 = some 256 ∧
    count1x32 (16 + 1 / 2^24) = some 1 ∧ count1x32 16 = some 1 ∧
    count1x32 17 = some 0 ∧ count1x32 1 = some 2 := by decide +kernel

theorem pair_examples :
    pairStep (16 - 1 / 2^24) ⟨0, 0⟩ = some ⟨256, -1 / 2^19⟩ ∧
    pairStep (16 + 1 / 2^24) ⟨0, 0⟩ = some ⟨256, 1 / 2^19⟩ ∧
    count2x32 (16 - 1 / 2^24) = some 1 ∧ count2x32 16 = some 1 ∧
    count2x32 (16 + 1 / 2^24) = some 0 := by decide +kernel

/-- At a reset, take Z = 0, w = 1, S = 2^-300 and q = S^2. Both terms
of the normalized update are S. The wide step retains their sum and the
decoded displacement even though both narrow formats lose the inputs. -/
theorem wide_restart :
    let s : ℚ := 1 / 2^300
    let q := s * s
    single.checked s = some 0 ∧ splitScale (q / s) = some ⟨0, 0⟩ ∧
    double.checked (q / s) = some s ∧ double.checked (s + s) = some (1 / 2^299) ∧
    double.checked (s * (s + s)) = some (1 / 2^599) := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.ScaledPerturbation
