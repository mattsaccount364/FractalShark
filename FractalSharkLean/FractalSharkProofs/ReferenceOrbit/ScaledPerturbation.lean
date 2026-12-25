module

public import FractalSharkProofs.ReferenceOrbit.Escape
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! ScaledKernels.cuh. A scale change alters the stored direction, while a
rebase also changes the reference cursor. Only accepted steps do either. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ScaledPerturbation

open ScalarRebase

noncomputable section

abbrev Scale := { s : ℝ // 0 < s }

/-- The initial fallback is one. Later zero displacements reuse the initial
scale so both the direction and the normalized parameter remain defined. -/
def magnitude (d : ℂ) (fallback : Scale) : Scale :=
  if h : d = 0 then fallback else ⟨‖d‖, norm_pos_iff.mpr h⟩

structure Scaled (p : Prefix) where
  iteration : ℕ
  cursor : Fin p.last
  scale : Scale
  w : ℂ

variable {p : Prefix}

def decode (s : Scaled p) : State p :=
  ⟨s.iteration, s.cursor, s.scale.val * s.w⟩

def normalize (s : State p) (scale : Scale) : Scaled p :=
  ⟨s.iteration, s.cursor, scale, s.delta / scale.val⟩

theorem decode_normalize (s : State p) (scale : Scale) :
    decode (normalize s scale) = s := by
  have hn := Complex.ofReal_ne_zero.mpr scale.property.ne'
  simp only [decode, normalize, mul_div_cancel₀ _ hn]

def update (ref w offset : ℂ) (scale : Scale) : ℂ :=
  2 * ref * w + scale.val * w ^ 2 + offset / scale.val

theorem update_eq (ref w offset : ℂ) (scale : Scale) :
    (scale.val : ℂ) * update ref w offset scale =
      deltaStep ref (scale.val * w) offset := by
  have hn := Complex.ofReal_ne_zero.mpr scale.property.ne'
  unfold update deltaStep
  field_simp

def attempt (offset : ℂ) (s : Scaled p) : ℂ :=
  p.sample s.cursor.succ + s.scale.val *
    update (p.sample s.cursor.castSucc) s.w offset s.scale

theorem attempt_eq (offset : ℂ) (s : Scaled p) :
    attempt offset s = evaluated exact offset (decode s) := by
  unfold attempt
  rw [update_eq]
  rfl

/-- The decoded update determines the rebase test and the new cursor.
The policy can retain S or choose a fresh positive scale after any step. -/
def carry (offset : ℂ) (choose : Scaled p → State p → Scale) (s : Scaled p) : Scaled p :=
  let t := commit exact offset (decode s)
  normalize t (choose s t)

theorem carry_value (offset : ℂ) (choose : Scaled p → State p → Scale) (s : Scaled p) :
    (decode (carry offset choose s)).value = attempt offset s := by
  rw [carry, decode_normalize, exact_commit, attempt_eq]

/-- A rounded execution may use a different rebase schedule. Only its
measured squared magnitude and the accepted successor affect the count. -/
def count (measure : Scaled p → ℝ) (next : Scaled p → Scaled p) :
    ℕ → Scaled p → ℕ × Bool
  | 0, s => (s.iteration, false)
  | fuel + 1, s =>
    if measure s > 256 then (s.iteration, true) else count measure next fuel (next s)

def observations (r : ℕ × Option ℂ) : ℕ × Bool := (r.1, r.2.isSome)

theorem count_exact (anchor c : ℂ) (href : ∀ r, p.residual anchor r = 0)
    (choose : Scaled p → State p → Scale) (fuel : ℕ) (s : Scaled p)
    (hstart : (decode s).value = orbit c s.iteration) :
    count (fun t => Complex.normSq (attempt (c - anchor) t))
      (carry (c - anchor) choose) fuel s = observations (direct c fuel s.iteration) := by
  induction fuel generalizing s with
  | zero => rfl
  | succ fuel ih =>
    have hz : attempt (c - anchor) s = orbit c (s.iteration + 1) :=
      (attempt_eq _ _).trans (exact_candidate anchor c (decode s) (href _) hstart)
    have hi : (carry (c - anchor) choose s).iteration = s.iteration + 1 :=
      commit_iteration exact (c - anchor) (decode s)
    simp only [count, direct, hz]
    split
    · rfl
    · rw [ih _ (by rw [carry_value, hz, hi]), hi]

/-- Error local to the normalized recurrence is multiplied by the wide
scale. The reconstruction allowance must also cover a narrowed scale,
the projected reference and the multiply/add that form the candidate. -/
theorem attempt_error (offset : ℂ) (s : Scaled p) (roundedW z : ℂ)
    {direction reconstruction : ℝ}
    (hw : norm1 (roundedW - update (p.sample s.cursor.castSucc) s.w offset s.scale) ≤ direction)
    (hz : norm1 (z - (p.sample s.cursor.succ + s.scale.val * roundedW)) ≤ reconstruction) :
    norm1 (z - evaluated exact offset (decode s)) ≤
      reconstruction + norm1 (s.scale.val : ℂ) * direction := by
  rw [← attempt_eq, attempt]
  rw [show z - (p.sample s.cursor.succ + s.scale.val *
      update (p.sample s.cursor.castSucc) s.w offset s.scale) =
      z - (p.sample s.cursor.succ + s.scale.val * roundedW) +
      s.scale.val * (roundedW - update (p.sample s.cursor.castSucc) s.w offset s.scale) by ring]
  exact (norm1_add_le _ _).trans (add_le_add hz
    ((norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hw (norm1_nonneg _))))

/-- Lift the local bound from attempt_error to the state bound consumed
by Margins. The reference residual and viewport offset are independent. -/
theorem candidate_error (anchor offset c z : ℂ) (s : Scaled p)
    {incoming reference localError : ℝ}
    (hi : norm1 ((decode s).value - orbit c s.iteration) ≤ incoming)
    (hr : norm1 (p.residual anchor s.cursor) ≤ reference)
    (hl : norm1 (z - evaluated exact offset (decode s)) ≤ localError) :
    norm1 (z - orbit c (s.iteration + 1)) ≤
      (2 * norm1 (decode s).value + incoming) * incoming + norm1 ((anchor + offset) - c) +
      (reference + localError) := by
  rw [orbit]
  refine propagate_error c (anchor + offset) _ _ _ incoming _ hi ?_
  have h : evaluated exact offset (decode s) - ((decode s).value ^ 2 + (anchor + offset)) =
      p.residual anchor s.cursor :=
    step_residual _ _ _ _ _
  rw [show z - ((decode s).value ^ 2 + (anchor + offset)) =
      p.residual anchor s.cursor + (z - evaluated exact offset (decode s)) by rw [← h]; ring]
  exact (norm1_add_le _ _).trans (add_le_add hr hl)

/-- Certify only the steps actually visited. The incoming bound of each
step must include any rounding incurred when storing or rebasing w. -/
def Margins (c : ℂ) (measure : Scaled p → ℝ) (next : Scaled p → Scaled p) :
    ℕ → Scaled p → Prop
  | 0, _ => True
  | fuel + 1, s =>
    ∃ z stateError measurementError,
      norm1 (z - orbit c (s.iteration + 1)) ≤ stateError ∧
      |measure s - Complex.normSq z| ≤ measurementError ∧
      (256 < measure s - Escape.uncertainty z stateError measurementError ∨
        (measure s + Escape.uncertainty z stateError measurementError ≤ 256 ∧
         (next s).iteration = s.iteration + 1 ∧ Margins c measure next fuel (next s)))

theorem count_rounded {c : ℂ} {measure : Scaled p → ℝ} {next : Scaled p → Scaled p}
    {fuel : ℕ} {s : Scaled p} (m : Margins c measure next fuel s) :
    count measure next fuel s = observations (direct c fuel s.iteration) := by
  induction fuel generalizing s with
  | zero => rfl
  | succ fuel ih =>
    rw [Margins] at m
    obtain ⟨z, stateError, measurementError, hz, hm, branch⟩ := m
    have h := Escape.comparison_error _ _ hz hm
    rcases branch with lower | ⟨upper, hi, rest⟩
    · have he := Escape.escape_of_lower h lower
      simp only [count, direct, ite_eq_left he.1, ite_eq_left he.2, observations,
        Option.isSome_some]
    · have hc := Escape.continue_of_upper h upper
      simp only [count, direct, ite_eq_right (not_lt_of_ge hc.1),
        ite_eq_right (not_lt_of_ge hc.2), ih rest, hi]

end
end FractalSharkProofs.ReferenceOrbit.ScaledPerturbation
