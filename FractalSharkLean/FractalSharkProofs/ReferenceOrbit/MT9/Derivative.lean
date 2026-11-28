module

public import FractalSharkProofs.ReferenceOrbit.MT9.FixedAllowance
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A derivative-centered enclosure of the dynamic-to-fixed MT9 difference. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.MT9

/-- Use the dynamic state before clipping. The residual then includes both
the precision change and the rounding of the update. -/
def orbitResidual (c z next : ℂ) : ℂ :=
  next - (z ^ 2 + c)

/-- A derivative supplied from a trace can be approximate. This is its
signed defect in the scheduler recurrence, evaluated on the unclipped state. -/
def derivativeDefect (z g next : ℂ) : ℂ :=
  next - (2 * z * g + 1)

/-- Sensitivity to a common parameter shift switched on at the first
reduced update. Entry k is at absolute iteration start + k. -/
def anchoredDerivative (dynamic : ℕ → ℂ) (start : ℕ) : ℕ → ℂ
  | 0 => 0
  | k + 1 => derivativeStep (dynamic (start + k)) (anchoredDerivative dynamic start k)

theorem anchored_derivative_defect (dynamic : ℕ → ℂ) (start k : ℕ) :
    derivativeDefect (dynamic (start + k)) (anchoredDerivative dynamic start k)
      (anchoredDerivative dynamic start (k + 1)) = 0 := by
  simp only [derivativeDefect, anchoredDerivative, derivativeStep_eq, sub_self]

def driftRemainder (dynamic fixed derivative parameterBias : ℂ) : ℂ :=
  dynamic - fixed - parameterBias * derivative

noncomputable def derivativeDriftBound (derivative parameterBias : ℂ)
    (disk remainder : ℝ) : ℝ :=
  min disk (‖parameterBias * derivative‖ + remainder)

theorem derivative_drift_bound_le_disk (g bias : ℂ) (disk remainder : ℝ) :
    derivativeDriftBound g bias disk remainder ≤ disk :=
  min_le_left _ _

theorem derivative_centered_drift_le {d f g bias : ℂ} {remainder : ℝ}
    (hrem : ‖driftRemainder d f g bias‖ ≤ remainder) :
    ‖d - f‖ ≤ ‖bias * g‖ + remainder := by
  have h : d - f = bias * g + driftRemainder d f g bias := by unfold driftRemainder; ring
  rw [h]
  exact (norm_add_le _ _).trans (add_le_add (le_refl _) hrem)

theorem derivative_drift_le {d f g bias : ℂ} {disk remainder : ℝ}
    (hdisk : ‖d - f‖ ≤ disk) (hrem : ‖driftRemainder d f g bias‖ ≤ remainder) :
    ‖d - f‖ ≤ derivativeDriftBound g bias disk remainder :=
  le_min hdisk (derivative_centered_drift_le hrem)

/-- The constant bias is charged once as an injected parameter perturbation.
Keeping its signed transport separate allows cancellation in the derivative. -/
theorem derivative_remainder_identity (d f dNext fNext c g gNext bias : ℂ) :
    driftRemainder dNext fNext gNext bias =
      2 * d * driftRemainder d f g bias - (d - f) ^ 2 +
        (orbitResidual c d dNext - bias - bias * derivativeDefect d g gNext) -
        orbitResidual c f fNext := by
  unfold driftRemainder orbitResidual derivativeDefect
  ring

noncomputable def derivativeRemainderBound (d dNext c g gNext bias : ℂ)
    (remainder drift fixedError : ℝ) : ℝ :=
  2 * ‖d‖ * remainder + drift ^ 2 +
    ‖orbitResidual c d dNext - bias - bias * derivativeDefect d g gNext‖ + fixedError

theorem derivative_remainder_step {d f dNext fNext c g gNext bias : ℂ}
    {remainder drift fixedError : ℝ}
    (hrem : ‖driftRemainder d f g bias‖ ≤ remainder)
    (hdrift : ‖d - f‖ ≤ drift) (hfixed : ‖orbitResidual c f fNext‖ ≤ fixedError) :
    ‖driftRemainder dNext fNext gNext bias‖ ≤
      derivativeRemainderBound d dNext c g gNext bias remainder drift fixedError := by
  rw [derivative_remainder_identity]
  unfold derivativeRemainderBound
  have hlinear : ‖2 * d * driftRemainder d f g bias‖ ≤ 2 * ‖d‖ * remainder := by
    rw [Complex.norm_mul, Complex.norm_mul, Complex.norm_two]
    exact mul_le_mul_of_nonneg_left hrem (mul_nonneg (by norm_num) (norm_nonneg _))
  have hquad : ‖(d - f) ^ 2‖ ≤ drift ^ 2 := by
    rw [Complex.norm_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) hdrift _
  exact (norm_sub_le _ _).trans (add_le_add
    ((norm_add_le _ _).trans (add_le_add
      ((norm_sub_le _ _).trans (add_le_add hlinear hquad)) (le_refl _))) hfixed)

/-- The existing disk and the remainder can be used together. The smaller
drift enclosure can already be used for the quadratic allowance at the next step. -/
theorem derivative_disk_prefix (dynamic fixed g : ℕ → ℂ) (c bias : ℂ)
    (disk remainder fixedError : ℕ → ℝ) (start last : ℕ)
    (hstate : dynamic start = fixed start) (hderivative : g start = 0)
    (hbase : 0 ≤ remainder start)
    (hdisk : ∀ n, start ≤ n → n ≤ last → ‖dynamic n - fixed n‖ ≤ disk n)
    (hfixed : ∀ n, start ≤ n → n < last → ‖orbitResidual c (fixed n) (fixed (n + 1))‖ ≤ fixedError n)
    (hstep : ∀ n, start ≤ n → n < last →
      derivativeRemainderBound (dynamic n) (dynamic (n + 1)) c (g n) (g (n + 1)) bias
        (remainder n) (derivativeDriftBound (g n) bias (disk n) (remainder n)) (fixedError n) ≤
          remainder (n + 1)) :
    ∀ n, start ≤ n → n ≤ last →
      ‖dynamic n - fixed n‖ ≤ derivativeDriftBound (g n) bias (disk n) (remainder n) := by
  have hremainder (n : ℕ) (hs : start ≤ n) (hl : n ≤ last) :
      ‖driftRemainder (dynamic n) (fixed n) (g n) bias‖ ≤ remainder n := by
    induction n with
    | zero =>
      have hz : start = 0 := by omega
      subst start
      simpa only [driftRemainder, hstate, hderivative, sub_self, mul_zero, sub_zero, norm_zero]
        using hbase
    | succ n ih =>
      by_cases he : start = n + 1
      · subst start
        simpa only [driftRemainder, hstate, hderivative, sub_self, mul_zero, sub_zero, norm_zero]
          using hbase
      · have hs' : start ≤ n := by omega
        have hl' : n < last := by omega
        have hrem := ih hs' (Nat.le_of_lt hl')
        have hf := hfixed n hs' hl'
        have hb := derivative_drift_le (hdisk n hs' (Nat.le_of_lt hl')) hrem
        exact (derivative_remainder_step hrem hb hf).trans (hstep n hs' hl')
  intro n hs hl
  exact derivative_drift_le (hdisk n hs hl) (hremainder n hs hl)

end FractalSharkProofs.ReferenceOrbit.MT9
