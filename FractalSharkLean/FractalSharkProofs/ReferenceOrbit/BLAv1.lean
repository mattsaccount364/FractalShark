module

public import FractalSharkProofs.ReferenceOrbit.Escape
public import FractalSharkProofs.ReferenceOrbit.LAv2Coefficients
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! CPU BLA v1 linearizes every step and checks its endpoint before
    falling back to scalar perturbation. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.BLAv1

open LAv2Handoff

def leaf (ref : ℂ) : Coefficients := ⟨2 * ref, 1⟩

def merge (left right : Coefficients) : Coefficients :=
  ⟨right.zCoeff * left.zCoeff, right.zCoeff * left.cCoeff + right.cCoeff⟩

theorem merge_evaluate (left right : Coefficients) (delta offset : ℂ) :
    (merge left right).evaluate delta offset = right.evaluate (left.evaluate delta offset) offset := by
  unfold merge Coefficients.evaluate
  ring

def coefficients (sample : ℕ → ℂ) : ℕ → Coefficients
  | 0 => ⟨1, 0⟩
  | n + 1 => merge (coefficients sample n) (leaf (sample n))

theorem coefficients_merge (sample : ℕ → ℂ) (left right : ℕ) :
    coefficients sample (left + right) =
      merge (coefficients sample left) (coefficients (fun k => sample (left + k)) right) := by
  induction right with
  | zero =>
    simp only [coefficients, merge, one_mul, add_zero]
  | succ right ih =>
    rw [Nat.add_succ, coefficients, ih, coefficients]
    simp only [merge, Coefficients.mk.injEq]
    constructor <;> ring

/-- The composed radius limits both the incoming delta and the affine
    image passed to the right-hand child. The zero-radius clamp can leave
    a row unusable; the positive-radius case supplies the transport bound. -/
theorem merged_radius_safe (left : Coefficients) (delta offset : ℂ)
    {leftRadius rightRadius pixelRadius mergedRadius : ℝ}
    (hl : mergedRadius ≤ leftRadius) (hd : ‖delta‖ ≤ mergedRadius) (hc : ‖offset‖ ≤ pixelRadius)
    (hj : ‖left.zCoeff‖ * mergedRadius + ‖left.cCoeff‖ * pixelRadius ≤ rightRadius) :
    ‖delta‖ ≤ leftRadius ∧ ‖left.evaluate delta offset‖ ≤ rightRadius := by
  refine ⟨hd.trans hl, ?_⟩
  unfold Coefficients.evaluate
  have h := norm_add_le (delta * left.zCoeff) (offset * left.cCoeff)
  simp only [Complex.norm_mul] at h
  exact h.trans ((add_le_add (mul_le_mul_of_nonneg_right hd (Complex.norm_nonneg _))
    (mul_le_mul_of_nonneg_right hc (Complex.norm_nonneg _))).trans (by simpa only [mul_comm] using hj))

/-- The native single-step origin is excluded; level `l` slots start at
    index `1 + slot * 2^l`. A retained tail row can be shorter. -/
def rowStart (level slot : ℕ) : ℕ := 1 + slot * 2 ^ level

theorem rowStart_aligned (level slot : ℕ) : 2 ^ level ∣ rowStart level slot - 1 := by
  refine ⟨slot, ?_⟩
  simp [rowStart, Nat.mul_comm]

theorem readable_span {level slot length last : ℕ} (fit : rowStart level slot + length ≤ last)
    {k : ℕ} (hk : k < length) : rowStart level slot + k < last := by omega

def JumpFits (cursor count length last limit : ℕ) : Prop :=
  0 < length ∧ cursor + length ≤ last ∧ count + length < limit

theorem jump_fits_read {cursor count length last limit : ℕ} (h : JumpFits cursor count length last limit) :
    cursor < last ∧ cursor + length ≤ last := by
  obtain ⟨hp, hf, _⟩ := h
  exact ⟨by omega, hf⟩

def linearDelta (sample : ℕ → ℂ) (delta offset : ℂ) (n : ℕ) : ℂ :=
  (coefficients sample n).evaluate delta offset

def value (sample : ℕ → ℂ) (delta offset : ℂ) (n : ℕ) : ℂ := sample n + linearDelta sample delta offset n

theorem first_value (sample : ℕ → ℂ) (delta offset : ℂ) :
    value sample delta offset 0 = sample 0 + delta := by
  simp [value, linearDelta, coefficients, Coefficients.evaluate]

theorem residual (sample : ℕ → ℂ) (anchor delta offset : ℂ) (k : ℕ) :
    value sample delta offset (k + 1) - (value sample delta offset k ^ 2 + (anchor + offset)) =
      referenceResidual sample anchor k - linearDelta sample delta offset k ^ 2 := by
  simp only [value, linearDelta, coefficients, merge, leaf, Coefficients.evaluate,
    referenceResidual]
  ring

noncomputable def bound (sample : ℕ → ℂ) (anchor delta offset c : ℂ) (refBudget : ℕ → ℝ)
    (incoming : ℝ) : ℕ → ℝ
  | 0 => incoming
  | k + 1 =>
    let prior := bound sample anchor delta offset c refBudget incoming k
    (2 * norm1 (value sample delta offset k) + prior) * prior + norm1 (anchor + offset - c) +
      (refBudget k + norm1 (linearDelta sample delta offset k ^ 2))

theorem bound_le (sample : ℕ → ℂ) (anchor delta offset c : ℂ) (refBudget : ℕ → ℝ)
    (start length : ℕ) {incoming : ℝ}
    (href : ∀ k, k < length → norm1 (referenceResidual sample anchor k) ≤ refBudget k)
    (hin : norm1 (sample 0 + delta - orbit c start) ≤ incoming) :
    norm1 (value sample delta offset length - orbit c (start + length)) ≤
      bound sample anchor delta offset c refBudget incoming length := by
  induction length with
  | zero => simpa only [first_value, Nat.add_zero, bound] using hin
  | succ k ih =>
    rw [show start + (k + 1) = start + k + 1 by omega, orbit]
    refine propagate_error c (anchor + offset) _ _ _ _ _ (ih (fun j hj => href j (by omega))) ?_
    rw [residual, sub_eq_add_neg]
    have hs := norm1_add_le (referenceResidual sample anchor k) (-(linearDelta sample delta offset k ^ 2))
    simp only [norm1, Complex.neg_re, Complex.neg_im, abs_neg] at hs ⊢
    exact hs.trans (add_le_add (href k (by omega)) (le_refl _))

theorem no_escape (sample : ℕ → ℂ) (anchor delta offset c : ℂ) (refBudget : ℕ → ℝ)
    (start length : ℕ) {incoming : ℝ}
    (href : ∀ k, k < length → norm1 (referenceResidual sample anchor k) ≤ refBudget k)
    (hin : norm1 (sample 0 + delta - orbit c start) ≤ incoming)
    (margins : ∀ k, 0 < k → k ≤ length →
      ‖value sample delta offset k‖ + bound sample anchor delta offset c refBudget incoming k < 2) :
    ∀ k, 0 < k → k ≤ length → Complex.normSq (orbit c (start + k)) < 4 := by
  intro k hpos hk
  have h := (Complex.norm_le_abs_re_add_abs_im _).trans
    (bound_le sample anchor delta offset c refBudget start k (fun j hj => href j (hj.trans_le hk)) hin)
  have ht := norm_sub_norm_le (orbit c (start + k)) (value sample delta offset k)
  rw [norm_sub_rev] at ht
  have hb : ‖orbit c (start + k)‖ < 2 := by linarith only [h, ht, margins k hpos hk]
  rw [Complex.normSq_eq_norm_sq, show (4 : ℝ) = 2 ^ 2 by norm_num]
  exact pow_lt_pow_left₀ hb (Complex.norm_nonneg _) (by decide)

/-- A finite table row and its rounded evaluation contribute an independent
    endpoint error on top of the residuals of the omitted scalar steps. -/
theorem observed_endpoint_le (sample : ℕ → ℂ) (anchor delta offset c observed : ℂ)
    (refBudget : ℕ → ℝ) (start length : ℕ) {incoming evaluationError : ℝ}
    (href : ∀ k, k < length → norm1 (referenceResidual sample anchor k) ≤ refBudget k)
    (hin : norm1 (sample 0 + delta - orbit c start) ≤ incoming)
    (heval : norm1 (observed - value sample delta offset length) ≤ evaluationError) :
    norm1 (observed - orbit c (start + length)) ≤
      evaluationError + bound sample anchor delta offset c refBudget incoming length :=
  (norm1_sub_triangle _ _ _).trans
    (add_le_add heval (bound_le sample anchor delta offset c refBudget start length href hin))

end FractalSharkProofs.ReferenceOrbit.BLAv1
