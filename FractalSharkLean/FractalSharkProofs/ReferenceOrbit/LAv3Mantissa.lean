module

public import FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape
public import FractalSharkProofs.ReferenceOrbit.LAv3FastTail
public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! One mantissa format per evaluation. The normal-range bounds and
exceptional absolute allowances are separated from exact rescaling. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Scalar
open CpuArithmetic GPU.NativeLAv2 ScalarRebase LAv2Handoff
noncomputable section

/-- Instructions use a signed right operand. The real subtraction
negates y before the right multiplication. -/
def charge (f : Mantissa) (x y : HDR) :=
  f.unit (x.mantissa*y.mantissa)/2 * pow2 (x.exponent+y.exponent)

/-- The dominant operand is first. A flushed alignment multiplier is
charged at the magnitude of the discarded term. -/
theorem align_fma {f : Mantissa} {ftz : Bool} (big small : HDR) (scale out : ℝ)
    (h : fma f ftz small.mantissa scale big.mantissa = some out) :
    let arg := instructionOperand f ftz
    let a := small.mantissa
    let b := big.mantissa
    let t := arg a * arg scale + arg b
    ∃ v, f.round t = some v ∧
      |out*pow2 big.exponent - (big.value + small.value)| ≤
      (|out-v| + f.unit t/2 + |arg a| * |arg scale-scale| + |scale| * |arg a-a| +
         |arg b-b| + |a| * |scale-pow2 (small.exponent-big.exponent)|) * pow2 big.exponent := by
  obtain ⟨v,hv,herr⟩ := fma_error h
  refine ⟨v,hv,?_⟩
  let a := small.mantissa
  let b := big.mantissa
  let u := pow2 (small.exponent-big.exponent)
  have e : out*pow2 big.exponent - (big.value + small.value) =
      (out-(a*scale+b)+a*(scale-u))*pow2 big.exponent := by
    rw [← aligned_scale small big.exponent]
    unfold a b u HDR.value
    ring
  rw [e, abs_mul, abs_of_pos (pow2_pos _)]
  apply mul_le_mul_of_nonneg_right _ (pow2_pos _).le
  apply (abs_add_le _ _).trans
  rw [abs_mul]
  exact add_le_add herr le_rfl

/-- Compose the two rounded products, aligned sum, second FMA and
value-preserving reduction in custom_perturb1. Either ordering of an
aligned pair is allowed by commutativity of addition. -/
theorem two_products {f : Mantissa} {x a y b c left right sum value result : HDR}
    {first second : ℝ}
    (hl : roundedAt f (x.mantissa*a.mantissa) (x.exponent+a.exponent) = some left)
    (hr : roundedAt f (y.mantissa*b.mantissa) (y.exponent+b.exponent) = some right)
    (hs : |sum.value-(left.value+right.value)| ≤ first)
    (ho : |value.value-(sum.value+c.value)| ≤ second)
    (reduce : Reduction value result) :
    |result.value-(x.value*a.value+y.value*b.value+c.value)| ≤
      charge f x a + charge f y b + first + second := by
  have h₁ := multiply_error (x := x) (y := a) hl
  have h₂ := multiply_error (x := y) (y := b) hr
  rw [← reduce_exact reduce]
  unfold charge
  rw [abs_le] at h₁ h₂ hs ho ⊢
  constructor <;> linarith only [h₁,h₂,hs,ho]

theorem cancellation (sum c result : HDR) (zero : sum.mantissa = 0)
    (h : Reduction c result) : |result.value-(sum.value+c.value)| = 0 := by
  rw [← reduce_exact h]
  simp [HDR.value,zero]

/-- A common power of two can be factored out of both the displacement
and parameter while retaining the nonlinear update. -/
def localStep (z u v scale : ℂ) := u*(2*z + scale*u) + v

theorem rescale (z u v scale : ℂ) :
    scale*localStep z u v scale = deltaStep z (scale*u) (scale*v) := by
  unfold localStep deltaStep
  ring

theorem row_rescale (a : Coefficients) (z u v scale : ℂ) :
    scale*a.evaluate (u*(2*z+scale*u)) v =
      a.evaluate (prepare z (scale*u)) (scale*v) := by
  unfold Coefficients.evaluate prepare
  ring

/-- Invariant under a fresh scale on every step. Equality is required
only of the decoded handoff. A reset stores the reconstructed candidate. -/
theorem change_scale (z next u v scale newScale : ℂ) (hn : newScale ≠ 0) (rewind : Bool) :
    let w := scale*localStep z u v scale
    let carried := (if rewind then next+w else w) / newScale
    (if rewind then 0 else next) + newScale*carried =
      next + deltaStep z (scale*u) (scale*v) := by
  dsimp only
  rw [rescale, mul_div_cancel₀ _ hn]
  split <;> simp

/-- The same local relative error conditions work for both precisions.
They apply to the entire reconstruction and magnitude expression.
Exceptional alignment losses have to be included in these budgets. -/
theorem normal_window (f : Precision) {a : Arithmetic} {z d : ℂ} {e : ℤ}
    (gate : FastTail.Screen z d e)
    (ha : chebyshev (a.reconstruct z d-(z+d)) ≤ 8*f.unitRoundoff*2^e)
    (hx : Measured f (Complex.normSq (a.reconstruct z d)) (a.normSq (a.reconstruct z d))
      (64*((2:ℝ)^e)^2) 0)
    (hd : Measured f (Complex.normSq d) (a.normSq d) (64*((2:ℝ)^e)^2) 0) :
    FastTail.Accuracy a z d (2^e) := by
  have small : f.unitRoundoff ≤ 1/1024 := by
    cases f <;> norm_num [Precision.unitRoundoff,Precision.bits]
  have h : f.unitRoundoff * (64*((2:ℝ)^e)^2)+0 ≤ ((2:ℝ)^e)^2 / 16 := by
    nlinarith only [mul_le_mul_of_nonneg_right small (sq_nonneg ((2:ℝ)^e))]
  refine ⟨ha.trans ?_, hx.allowance.trans h, hd.allowance.trans h⟩
  have pos := (FastTail.window gate).1
  nlinarith only [mul_le_mul_of_nonneg_right small pos.le, pos]

end
open GPU.ScalarEscape

/-- All tested operands are representable. A common exponent allows
the same two-product checks in the plain and aligned HDR models. -/
def x : ℚ := 4097/4096
def y : ℚ := 2049/2048

theorem ties :
    round .binary32 x = some x ∧ round .binary32 y = some y ∧
    x*x-y = 1/2^24 ∧
    sumProducts (round .binary32) .separate (x*x) (y*1) true = some 0 ∧
    sumProducts (round .binary32) .left (x*x) (y*1) true = some (1/2^24) ∧
    sumProducts (round .binary32) .separate (x*x) (x*x) true = some 0 ∧
    sumProducts (round .binary32) .left (x*x) (x*x) true = some (1/2^24) ∧
    sumProducts (round .binary64) .separate (x*x) (y*1) true = some (1/2^24) ∧
    sumProducts (round .binary64) .left (x*x) (x*x) true = some 0 := by decide +kernel

theorem fused_witness :
    fma .binary32 true (x:ℝ) (x:ℝ) ((-y:ℚ):ℝ) = some ((1/2^24:ℚ):ℝ) := by
  exact fused_round_sound (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel)

end FractalSharkProofs.ReferenceOrbit.LAv3.Scalar
