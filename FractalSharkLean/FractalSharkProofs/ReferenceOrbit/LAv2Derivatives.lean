module

public import FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
public import FractalSharkProofs.ReferenceOrbit.LAv2Coefficients
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Ring

/-! Derivatives of a fixed LA v2 block and the derivative defect of its linear tail. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Derivatives

open LAv2Handoff FeatureEndpoint

def slope (coeff : Coefficients) (ref delta : ℂ) : ℂ := 2 * (ref + delta) * coeff.zCoeff

def derivative (coeff : Coefficients) (ref delta incoming forcing : ℂ) : ℂ :=
  incoming * slope coeff ref delta + coeff.cCoeff * forcing

/-- References and row selection are fixed across the differentiated map.
    Use unit parameter forcing for `dzdc` and zero forcing for `dzdz`. -/
theorem evaluate_hasDerivAt (coeff : Coefficients) (ref : ℂ) {delta offset : ℂ → ℂ}
    {point incoming forcing : ℂ} (hd : HasDerivAt delta incoming point)
    (hc : HasDerivAt offset forcing point) :
    HasDerivAt (fun t => coeff.evaluate (prepare ref (delta t)) (offset t))
      (derivative coeff ref (delta point) incoming forcing) point := by
  unfold Coefficients.evaluate prepare derivative slope
  have h := ((hd.fun_mul (hd.const_add (2 * ref))).mul_const coeff.zCoeff).fun_add
    (hc.mul_const coeff.cCoeff)
  have he : (incoming * (2 * ref + delta point) + delta point * incoming) * coeff.zCoeff +
      forcing * coeff.cCoeff =
      incoming * (2 * (ref + delta point) * coeff.zCoeff) + coeff.cCoeff * forcing := by ring
  rwa [he] at h

theorem derivative_incoming (coeff : Coefficients) (ref delta offset : ℂ) :
    HasDerivAt (fun d => coeff.evaluate (prepare ref d) offset) (slope coeff ref delta) delta := by
  simpa [derivative] using evaluate_hasDerivAt coeff ref (hasDerivAt_id' delta)
    (hasDerivAt_const delta offset)

theorem derivative_scaled (coeff : Coefficients) (ref delta incoming scale : ℂ) :
    derivative coeff ref delta (scale * incoming) scale =
      scale * derivative coeff ref delta incoming 1 := by
  unfold derivative
  ring

theorem rebase_hasDerivAt {delta : ℂ → ℂ} {d point : ℂ} (oldRef newRef : ℂ)
    (h : HasDerivAt delta d point) :
    HasDerivAt (fun t => oldRef + delta t - newRef) d point :=
  (h.const_add oldRef).sub_const newRef

def idealDerivative (sample : ℕ → ℂ) (delta incoming forcing : ℂ) : ℕ → ℂ
  | 0 => incoming
  | k + 1 => derivative (coefficients sample k) (sample 0) delta incoming forcing

theorem idealValue_hasDerivAt (sample : ℕ → ℂ) (n : ℕ) {delta offset : ℂ → ℂ}
    {point incoming forcing : ℂ} (hd : HasDerivAt delta incoming point)
    (hc : HasDerivAt offset forcing point) :
    HasDerivAt (fun t => idealValue sample (delta t) (offset t) n)
      (idealDerivative sample (delta point) incoming forcing n) point := by
  cases n with
  | zero => exact hd.const_add (sample 0)
  | succ k => exact ((evaluate_hasDerivAt (coefficients sample k) (sample 0) hd hc).const_add
      (sample (k + 1)))

theorem idealDerivative_first (sample : ℕ → ℂ) (delta offset incoming forcing : ℂ) :
    idealDerivative sample delta incoming forcing 1 =
      firstUpdate (idealValue sample delta offset 0) incoming forcing := by
  simp only [idealDerivative, coefficients, derivative, slope, idealValue, firstUpdate]
  ring

theorem idealDerivative_tail (sample : ℕ → ℂ) (delta incoming forcing : ℂ) (k : ℕ) :
    idealDerivative sample delta incoming forcing (k + 2) =
      firstUpdate (sample (k + 1)) (idealDerivative sample delta incoming forcing (k + 1)) forcing := by
  simp only [idealDerivative, coefficients, derivative, slope, firstUpdate]
  ring

/-- This is the signed derivative of the square omitted in `tail_residual`.
    The stored-reference residual is constant with respect to the pixel parameter. -/
theorem tail_derivative_residual (sample : ℕ → ℂ) (delta offset incoming forcing : ℂ) (k : ℕ) :
    idealDerivative sample delta incoming forcing (k + 2) -
      firstUpdate (idealValue sample delta offset (k + 1))
        (idealDerivative sample delta incoming forcing (k + 1)) forcing =
        -(2 * (linearDelta sample delta offset k *
          idealDerivative sample delta incoming forcing (k + 1))) := by
  rw [idealDerivative_tail]
  simp only [firstUpdate, idealValue]
  ring

noncomputable def omittedBound (sample : ℕ → ℂ) (delta offset incoming forcing : ℂ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => 2 * (norm1 (linearDelta sample delta offset k) *
      norm1 (idealDerivative sample delta incoming forcing (k + 1)))

theorem omittedBound_le (sample : ℕ → ℂ) (delta offset incoming forcing : ℂ) (k : ℕ) :
    norm1 (idealDerivative sample delta incoming forcing (k + 1) -
      firstUpdate (idealValue sample delta offset k) (idealDerivative sample delta incoming forcing k)
        forcing) ≤ omittedBound sample delta offset incoming forcing k := by
  cases k with
  | zero => rw [idealDerivative_first]; exact zero_error _
  | succ k =>
    rw [tail_derivative_residual, omittedBound]
    have h := (norm1_double_le (linearDelta sample delta offset k *
      idealDerivative sample delta incoming forcing (k + 1))).trans
        (mul_le_mul_of_nonneg_left (norm1_mul_le _ _) (show (0 : ℝ) ≤ 2 by norm_num))
    simpa only [norm1, Complex.neg_re, Complex.neg_im, abs_neg] using h

theorem scaled_exact_succ (c scale : ℂ) (n : ℕ) :
    scale * exactDerivative c (n + 1) =
      firstUpdate (orbit c n) (scale * exactDerivative c n) scale := by
  simp only [exactDerivative, firstUpdate]
  ring

noncomputable def derivativeBound (sample : ℕ → ℂ) (delta offset incoming scale : ℂ)
    (stateBound : ℕ → ℝ) (startError : ℝ) : ℕ → ℝ
  | 0 => startError
  | k + 1 =>
    let prev := derivativeBound sample delta offset incoming scale stateBound startError k
    omittedBound sample delta offset incoming scale k +
      2 * (norm1 (idealValue sample delta offset k) * prev +
        stateBound k * (norm1 (idealDerivative sample delta incoming scale k) + prev))

theorem derivative_bound_le (sample : ℕ → ℂ) (delta offset incoming scale c : ℂ)
    (start length : ℕ) (stateBound : ℕ → ℝ) {startError : ℝ}
    (hstate : ∀ k, k < length →
      norm1 (idealValue sample delta offset k - orbit c (start + k)) ≤ stateBound k)
    (hstart : norm1 (incoming - scale * exactDerivative c start) ≤ startError) :
    norm1 (idealDerivative sample delta incoming scale length -
      scale * exactDerivative c (start + length)) ≤
        derivativeBound sample delta offset incoming scale stateBound startError length := by
  induction length with
  | zero => exact hstart
  | succ k ih =>
    rw [show start + (k + 1) = start + k + 1 by omega, scaled_exact_succ]
    exact firstUpdate_error (hstate k (by omega)) (ih (fun i hi => hstate i (by omega)))
      (omittedBound_le sample delta offset incoming scale k)

/-- Transfer the coefficient builder's two allowances and the runtime helper's
    local allowance to the derivative of the exact LA surrogate. -/
theorem evaluated_derivative_error (stored exact : Coefficients) (ref delta d scale output : ℂ)
    {e : LAv2Coefficients.Budget} {localError : ℝ} (hc : e.Encloses stored exact)
    (hround : norm1 (output - derivative stored ref delta d scale) ≤ localError) :
    norm1 (output - derivative exact ref delta d scale) ≤ localError +
      (norm1 (d * (2 * (ref + delta))) * e.zError + norm1 scale * e.cError) := by
  refine (norm1_sub_triangle _ (derivative stored ref delta d scale) _).trans (add_le_add hround ?_)
  rw [show derivative stored ref delta d scale - derivative exact ref delta d scale =
    d * (2 * (ref + delta)) * (stored.zCoeff - exact.zCoeff) +
      scale * (stored.cCoeff - exact.cCoeff) by unfold derivative slope; ring]
  exact (norm1_add_le _ _).trans (add_le_add
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hc.1 (norm1_nonneg _)))
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hc.2 (norm1_nonneg _))))

noncomputable def blockStateBound (sample : ℕ → ℂ) (anchor delta offset c : ℂ)
    (referenceBudget : ℕ → ℝ) (stateError : ℝ) (k : ℕ) : ℝ :=
  blockBound sample anchor delta offset c referenceBudget
    (norm1 (prepare (sample 0) delta)) (norm1 offset) stateError k

theorem block_endpoint_error_le (sample : ℕ → ℂ) (anchor delta offset d scale c output : ℂ)
    (start tail : ℕ) (referenceBudget : ℕ → ℝ) {stored : Coefficients}
    (build : LAv2Coefficients.Build sample tail stored) {stateError dError localError : ℝ}
    (href : ∀ k, k < tail + 1 → norm1 (referenceResidual sample anchor k) ≤ referenceBudget k)
    (hz : norm1 (idealValue sample delta offset 0 - orbit c start) ≤ stateError)
    (hd : norm1 (d - scale * exactDerivative c start) ≤ dError)
    (hround : norm1 (output - derivative stored (sample 0) delta d scale) ≤ localError) :
    norm1 (output - scale * exactDerivative c (start + (tail + 1))) ≤
      localError + (norm1 (d * (2 * (sample 0 + delta))) * build.bound.zError +
        norm1 scale * build.bound.cError) +
      derivativeBound sample delta offset d scale
        (blockStateBound sample anchor delta offset c referenceBudget stateError) dError (tail + 1) := by
  refine (norm1_sub_triangle _ (idealDerivative sample delta d scale (tail + 1)) _).trans
    (add_le_add (evaluated_derivative_error _ _ _ _ _ _ _ build.bound_le hround) ?_)
  refine derivative_bound_le sample delta offset d scale c start _ _ ?_ hd
  intro k hk
  exact blockBound_le sample anchor delta offset c referenceBudget start k
    (fun j hj => href j (hj.trans hk)) (le_refl _) (le_refl _) hz

end FractalSharkProofs.ReferenceOrbit.LAv2Derivatives
