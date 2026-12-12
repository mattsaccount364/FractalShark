module

public import FractalSharkProofs.ReferenceOrbit.Escape
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Acceptance limits for LA v2 and their implications for orbit error. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Acceptance

open LAv2Handoff
open ScalarRebase (Prefix State)

noncomputable def defaultScale : ℝ := 1 / 2 ^ 24

/-- Absolute orbit-state tolerance for the short Stage 0 theorem. -/
noncomputable def shortRowTolerance : ℝ := 1 / 2 ^ 24

structure Thresholds where
  prepared : ℝ
  offset : ℝ

def Thresholds.seed : Thresholds := ⟨1, 1⟩

/-- Exact restriction by one contribution. A zero coefficient contributes
zero, so the mathematical model keeps the previous limit in that case. -/
noncomputable def restrict (previous magnitude coefficient scale : ℝ) : ℝ :=
  if coefficient = 0 then previous else min previous (magnitude / coefficient * scale)

noncomputable def Thresholds.step (previous : Thresholds) (a : Coefficients)
    (sample : ℂ) (preparedScale offsetScale : ℝ) : Thresholds :=
  ⟨restrict previous.prepared (chebyshev sample) (chebyshev a.zCoeff) preparedScale,
    restrict previous.offset (chebyshev sample) (chebyshev a.cCoeff) offsetScale⟩

/-- `Composite` tightens at the junction, then transports the right child's
prepared limit through both junction products. The right offset limit is
absent from the native formula. -/
noncomputable def Thresholds.composite (left right : Thresholds) (a : Coefficients)
    (junction : ℂ) (preparedScale offsetScale : ℝ) : Thresholds :=
  let limits := left.step a junction preparedScale offsetScale
  ⟨restrict limits.prepared right.prepared (chebyshev (2 * junction * a.zCoeff)) 1,
    restrict limits.offset right.prepared (chebyshev (2 * junction * a.cCoeff)) 1⟩

/-- A span of `tail + 1` updates is seeded with one nonlinear update.
Each append adds a restriction at the beginning of the new linear update. -/
noncomputable def stage0Thresholds (sample : ℕ → ℂ) (preparedScale offsetScale : ℝ) :
    ℕ → Thresholds
  | 0 => Thresholds.seed
  | k + 1 => (stage0Thresholds sample preparedScale offsetScale k).step
    (coefficients sample k) (sample (k + 1)) preparedScale offsetScale

/-- The stage compares the offset against the first row's construction
limit. The current row supplies the prepared limit. Both comparisons are strict. -/
def Accepts (row : Thresholds) (stageOffset : ℝ) (prepared offset : ℂ) : Prop :=
  chebyshev prepared < row.prepared ∧ chebyshev offset < stageOffset

private theorem chebyshev_nonneg (z : ℂ) : 0 ≤ chebyshev z :=
  (abs_nonneg z.re).trans (le_max_left _ _)

private theorem restrict_le (previous magnitude coefficient scale : ℝ) :
    restrict previous magnitude coefficient scale ≤ previous := by
  unfold restrict
  split
  · exact le_rfl
  · exact min_le_left _ _

theorem Thresholds.composite_offset_le (left right : Thresholds) (a : Coefficients)
    (junction : ℂ) (preparedScale offsetScale : ℝ) :
    (left.composite right a junction preparedScale offsetScale).offset ≤ left.offset :=
  (restrict_le _ _ _ _).trans (restrict_le _ _ _ _)

private theorem restrict_mul_le {previous magnitude coefficient scale : ℝ}
    (hcoefficient : 0 ≤ coefficient) (hmagnitude : 0 ≤ magnitude) (hscale : 0 ≤ scale) :
    coefficient * restrict previous magnitude coefficient scale ≤ magnitude * scale := by
  unfold restrict
  split
  · rename_i hz
    rw [hz, zero_mul]
    exact mul_nonneg hmagnitude hscale
  · rename_i hz
    calc
      _ ≤ coefficient * (magnitude / coefficient * scale) :=
        mul_le_mul_of_nonneg_left (min_le_right _ _) hcoefficient
      _ = magnitude * scale := by field_simp

/-- All restrictions imposed by `Step` survive subsequent appends. This
multiply-through statement also covers vanishing coefficient contributions. -/
theorem stage0_prefix_restrictions (sample : ℕ → ℂ) {preparedScale offsetScale : ℝ}
    (hp : 0 ≤ preparedScale) (hc : 0 ≤ offsetScale) {k tail : ℕ} (hk : k < tail) :
    let a := coefficients sample k
    let limits := stage0Thresholds sample preparedScale offsetScale tail
    chebyshev a.zCoeff * limits.prepared ≤ chebyshev (sample (k + 1)) * preparedScale ∧
      chebyshev a.cCoeff * limits.offset ≤ chebyshev (sample (k + 1)) * offsetScale := by
  dsimp only
  induction tail with
  | zero => omega
  | succ tail ih =>
    simp only [stage0Thresholds, Thresholds.step]
    by_cases heq : k = tail
    · subst tail
      exact ⟨restrict_mul_le (chebyshev_nonneg _) (chebyshev_nonneg _) hp,
        restrict_mul_le (chebyshev_nonneg _) (chebyshev_nonneg _) hc⟩
    · have hprev := ih (by omega)
      exact ⟨(mul_le_mul_of_nonneg_left (restrict_le _ _ _ _) (chebyshev_nonneg _)).trans hprev.1,
        (mul_le_mul_of_nonneg_left (restrict_le _ _ _ _) (chebyshev_nonneg _)).trans hprev.2⟩

/-- The exact perturbation keeps the square at every update. Its initial
displacement is the same as the LA row's, at any reference boundary. -/
def exactDelta (sample : ℕ → ℂ) (delta offset : ℂ) : ℕ → ℂ
  | 0 => delta
  | k + 1 =>
    let d := exactDelta sample delta offset k
    2 * sample k * d + d ^ 2 + offset

def exactValue (sample : ℕ → ℂ) (delta offset : ℂ) (k : ℕ) : ℂ :=
  sample k + exactDelta sample delta offset k

private theorem exactValue_succ (sample : ℕ → ℂ) (anchor delta offset : ℂ) (k : ℕ)
    (href : sample (k + 1) = sample k ^ 2 + anchor) :
    exactValue sample delta offset (k + 1) = exactValue sample delta offset k ^ 2 +
      (anchor + offset) := by
  simp only [exactValue, exactDelta, href]
  ring

private noncomputable def displacementCap : ℝ := 1 / 2 ^ 20

private theorem norm1_le_short_reference_cap {z : ℂ} (hz : ‖z‖ ≤ 2) :
    norm1 z ≤ 23 / 8 := by
  have hsq := pow_le_pow_left₀ (norm_nonneg z) hz 2
  rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply] at hsq
  have hsum := sq_nonneg (|z.re| - |z.im|)
  have hre := sq_abs z.re
  have him := sq_abs z.im
  unfold norm1
  nlinarith only [hsq, hsum, hre, him, sq_nonneg (|z.re| + |z.im| - 23 / 8)]

private theorem short_deltaCap_le (sample : ℕ → ℂ) {tail k : ℕ} (hk : k < tail)
    {stageOffset : ℝ} (hstagePos : 0 ≤ stageOffset)
    (hstage : stageOffset ≤ (stage0Thresholds sample defaultScale defaultScale tail).offset)
    (hprepared : 0 ≤ (stage0Thresholds sample defaultScale defaultScale tail).prepared)
    (href : ‖sample (k + 1)‖ ≤ 2) :
    deltaCap sample (2 * (stage0Thresholds sample defaultScale defaultScale tail).prepared)
      (2 * stageOffset) k ≤ displacementCap := by
  have hs : 0 ≤ defaultScale := by norm_num [defaultScale]
  have hlimits := stage0_prefix_restrictions sample hs hs hk
  have hz := mul_le_mul_of_nonneg_right (norm1_le_twice_chebyshev (coefficients sample k).zCoeff)
    (show 0 ≤ 2 * (stage0Thresholds sample defaultScale defaultScale tail).prepared by positivity)
  have hc := mul_le_mul_of_nonneg_right (norm1_le_twice_chebyshev (coefficients sample k).cCoeff)
    (show 0 ≤ 2 * stageOffset by positivity)
  have hstageMul := mul_le_mul_of_nonneg_left hstage (chebyshev_nonneg (coefficients sample k).cCoeff)
  have hsample : chebyshev (sample (k + 1)) ≤ 2 :=
    (max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)).trans href
  unfold deltaCap displacementCap defaultScale at *
  nlinarith only [hz, hc, hlimits.1, hlimits.2, hstageMul, hsample]

/-- The first update is exact. Thereafter the fixed allowances are six
for amplification and `displacementCap ^ 2` for the omitted square. -/
private noncomputable def shortError : ℕ → ℝ
  | 0 => 0
  | k + 1 => 6 * shortError k + if k = 0 then 0 else displacementCap ^ 2

private theorem shortError_nonneg (k : ℕ) : 0 ≤ shortError k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    simp only [shortError]
    split <;> positivity

private theorem shortError_le {k : ℕ} (hk : k ≤ 8) : shortError k ≤ shortRowTolerance := by
  have hm : Monotone shortError := monotone_nat_of_le_succ fun j => by
    simp only [shortError]
    split <;> nlinarith only [shortError_nonneg j, sq_nonneg displacementCap]
  exact (hm hk).trans (by norm_num [shortError, displacementCap, shortRowTolerance])

/-- Current Stage 0 acceptance implies the fixed absolute error budget at
every prefix under the short-row and exact-arithmetic hypotheses. `href`
is needed on the complete reference span, including its endpoint. -/
theorem stage0_norm1_error_le (sample : ℕ → ℂ) (anchor delta offset : ℂ) {tail : ℕ}
    {stageOffset : ℝ} (hshort : tail + 1 ≤ 8)
    (hstage : stageOffset ≤ (stage0Thresholds sample defaultScale defaultScale tail).offset)
    (haccept : Accepts (stage0Thresholds sample defaultScale defaultScale tail) stageOffset
      (prepare (sample 0) delta) offset)
    (href : ∀ k, k < tail + 1 → sample (k + 1) = sample k ^ 2 + anchor)
    (hbounded : ∀ k, 1 ≤ k → k < tail + 1 → ‖sample k‖ ≤ 2)
    {length : ℕ} (hprefix : length ≤ tail + 1) :
    norm1 (idealValue sample delta offset length - exactValue sample delta offset length) ≤
      shortRowTolerance := by
  let limits := stage0Thresholds sample defaultScale defaultScale tail
  have hp : norm1 (prepare (sample 0) delta) ≤ 2 * limits.prepared :=
    (norm1_le_twice_chebyshev _).trans (by linarith only [haccept.1])
  have hc : norm1 offset ≤ 2 * stageOffset :=
    (norm1_le_twice_chebyshev _).trans (by linarith only [haccept.2])
  have hd (k : ℕ) (hk : k < tail) : norm1 (linearDelta sample delta offset k) ≤ displacementCap :=
    (linearDelta_le sample delta offset k hp hc).trans
      (short_deltaCap_le sample hk ((chebyshev_nonneg offset).trans haccept.2.le) hstage
        ((chebyshev_nonneg _).trans haccept.1.le) (hbounded (k + 1) (by omega) (by omega)))
  have herror (k : ℕ) (hfit : k ≤ tail + 1) :
      norm1 (idealValue sample delta offset k - exactValue sample delta offset k) ≤ shortError k := by
    induction k with
    | zero => simp [idealValue, exactValue, exactDelta, shortError]
    | succ k ih =>
      have hprev := ih (by omega)
      have hsample := href k (by omega)
      have hresidual : norm1 (referenceResidual sample anchor k) ≤ 0 := by
        simp [referenceResidual, hsample]
      rw [exactValue_succ sample anchor delta offset k hsample]
      cases k with
      | zero =>
        have hfirst := idealStep_error_le sample anchor delta offset (anchor + offset)
          (exactValue sample delta offset 0) 0 hprev hresidual (show (0 : ℝ) ≤ 0 from le_rfl)
        simpa [shortError] using hfirst
      | succ j =>
        have hdelta := hd j (by omega)
        have hvalue : norm1 (idealValue sample delta offset (j + 1)) ≤ 23 / 8 + displacementCap :=
          (norm1_add_le _ _).trans (add_le_add
            (norm1_le_short_reference_cap (hbounded (j + 1) (by omega) (by omega))) hdelta)
        have hamplify : 2 * norm1 (idealValue sample delta offset (j + 1)) + shortError (j + 1) ≤ 6 := by
          have hsmall := shortError_le (show j + 1 ≤ 8 by omega)
          unfold displacementCap shortRowTolerance at *
          linarith only [hsmall, hvalue]
        have hnext := idealStep_error_le sample anchor delta offset (anchor + offset)
          (exactValue sample delta offset (j + 1)) (j + 1) hprev hresidual
          (pow_le_pow_left₀ (norm1_nonneg _) hdelta 2)
        have hmul := mul_le_mul_of_nonneg_right hamplify (shortError_nonneg (j + 1))
        simp only [sub_self, norm1_zero, add_zero, zero_add] at hnext
        change _ ≤ 6 * shortError (j + 1) + if j + 1 = 0 then 0 else displacementCap ^ 2
        rw [ite_eq_right (Nat.succ_ne_zero j)]
        exact hnext.trans (add_le_add hmul le_rfl)
  exact (herror length hprefix).trans (shortError_le (by omega))

/-- The concrete endpoint theorem, also valid for every nonempty prefix. -/
theorem stage0_delta_error_le (sample : ℕ → ℂ) (anchor delta offset : ℂ) {tail : ℕ}
    {stageOffset : ℝ} (hshort : tail + 1 ≤ 8)
    (hstage : stageOffset ≤ (stage0Thresholds sample defaultScale defaultScale tail).offset)
    (haccept : Accepts (stage0Thresholds sample defaultScale defaultScale tail) stageOffset
      (prepare (sample 0) delta) offset)
    (href : ∀ k, k < tail + 1 → sample (k + 1) = sample k ^ 2 + anchor)
    (hbounded : ∀ k, 1 ≤ k → k < tail + 1 → ‖sample k‖ ≤ 2)
    {k : ℕ} (hk : k ≤ tail) :
    ‖exactDelta sample delta offset (k + 1) - linearDelta sample delta offset k‖ ≤
      shortRowTolerance := by
  rw [norm_sub_rev]
  have h := stage0_norm1_error_le sample anchor delta offset hshort hstage haccept href hbounded
    (show k + 1 ≤ tail + 1 by omega)
  simp only [idealValue, exactValue, add_sub_add_left_eq_sub] at h
  exact (Complex.norm_le_abs_re_add_abs_im _).trans h

/-- A short accepted row preserves the exact bailout decision at each
skipped update whose LA value is inside the certified radius margin. -/
theorem stage0_no_escape (sample : ℕ → ℂ) (anchor delta offset : ℂ) {tail : ℕ}
    {stageOffset : ℝ} (hshort : tail + 1 ≤ 8)
    (hstage : stageOffset ≤ (stage0Thresholds sample defaultScale defaultScale tail).offset)
    (haccept : Accepts (stage0Thresholds sample defaultScale defaultScale tail) stageOffset
      (prepare (sample 0) delta) offset)
    (href : ∀ k, k < tail + 1 → sample (k + 1) = sample k ^ 2 + anchor)
    (hbounded : ∀ k, 1 ≤ k → k < tail + 1 → ‖sample k‖ ≤ 2)
    {length : ℕ} (hprefix : length ≤ tail + 1)
    (hmargin : ‖idealValue sample delta offset length‖ + shortRowTolerance ≤ 16) :
    Complex.normSq (exactValue sample delta offset length) ≤ 256 :=
  Escape.no_escape_of_enclosure ((Complex.norm_le_abs_re_add_abs_im _).trans
    (stage0_norm1_error_le sample anchor delta offset hshort hstage haccept href hbounded hprefix))
    hmargin

/-- Start with both offset gates and tighten the two radii together. A
certificate checks the resulting box against the caller's tolerance. -/
noncomputable def candidateThresholds (row : Thresholds) (stageOffset : ℝ) (halvings : ℕ) :
    Thresholds :=
  ⟨row.prepared * (1 / 2) ^ halvings, min row.offset stageOffset * (1 / 2) ^ halvings⟩

/-- Bounds the ideal state magnitude uniformly across the admitted input
box. At the first position, Prepare equals the difference of the squares
of the reconstructed and reference values. Later positions use deltaCap. -/
noncomputable def uniformMagnitude (sample : ℕ → ℂ) (preparedCap offsetCap : ℝ) :
    ℕ → ℝ
  | 0 => 1 + norm1 (sample 0) ^ 2 + preparedCap
  | k + 1 => norm1 (sample (k + 1)) + deltaCap sample preparedCap offsetCap k

private theorem idealValue_le_uniformMagnitude (sample : ℕ → ℂ) (delta offset : ℂ)
    {preparedCap offsetCap : ℝ}
    (hp : norm1 (prepare (sample 0) delta) ≤ preparedCap) (hc : norm1 offset ≤ offsetCap)
    (k : ℕ) : norm1 (idealValue sample delta offset k) ≤
      uniformMagnitude sample preparedCap offsetCap k := by
  cases k with
  | zero =>
    let w := sample 0 + delta
    have hid : w ^ 2 = sample 0 ^ 2 + prepare (sample 0) delta := by
      unfold w prepare
      ring
    have hnorm := Complex.norm_le_abs_re_add_abs_im (sample 0)
    change ‖sample 0‖ ≤ norm1 (sample 0) at hnorm
    have hsq : ‖w‖ ^ 2 ≤ norm1 (sample 0) ^ 2 + preparedCap := calc
      ‖w‖ ^ 2 = ‖w ^ 2‖ := (Complex.norm_pow _ _).symm
      _ ≤ ‖sample 0 ^ 2‖ + ‖prepare (sample 0) delta‖ := by rw [hid]; exact norm_add_le _ _
      _ ≤ norm1 (sample 0) ^ 2 + preparedCap := by
        rw [Complex.norm_pow]
        exact add_le_add (pow_le_pow_left₀ (norm_nonneg _) hnorm 2)
          ((Complex.norm_le_abs_re_add_abs_im _).trans hp)
    have hsum : norm1 w ≤ 2 * ‖w‖ := by
      unfold norm1
      linarith only [Complex.abs_re_le_norm w, Complex.abs_im_le_norm w]
    change norm1 w ≤ 1 + norm1 (sample 0) ^ 2 + preparedCap
    nlinarith only [hsq, hsum, sq_nonneg (‖w‖ - 1)]
  | succ k =>
    exact (norm1_add_le _ _).trans (add_le_add le_rfl (linearDelta_le sample delta offset k hp hc))

/-- A row-wide error budget. It depends on the samples, input caps, and
supplied error allowances, and can be checked before choosing a pixel. -/
noncomputable def uniformBound (sample : ℕ → ℂ) (referenceBudget : ℕ → ℝ)
    (preparedCap offsetCap parameterError incoming : ℝ) : ℕ → ℝ
  | 0 => incoming
  | k + 1 =>
    let previous := uniformBound sample referenceBudget preparedCap offsetCap parameterError incoming k
    let omitted := match k with
      | 0 => 0
      | j + 1 => deltaCap sample preparedCap offsetCap j ^ 2
    (2 * uniformMagnitude sample preparedCap offsetCap k + previous) * previous +
      parameterError + (referenceBudget k + omitted)

theorem blockBound_le_uniformBound (sample : ℕ → ℂ) (anchor delta offset target : ℂ)
    (referenceBudget : ℕ → ℝ) {preparedCap offsetCap parameterError incoming : ℝ}
    (hp : norm1 (prepare (sample 0) delta) ≤ preparedCap) (hc : norm1 offset ≤ offsetCap)
    (hparam : norm1 (anchor + offset - target) ≤ parameterError) (hin : 0 ≤ incoming)
    (href : ∀ k, 0 ≤ referenceBudget k) (length : ℕ) :
    blockBound sample anchor delta offset target referenceBudget preparedCap offsetCap incoming length ≤
      uniformBound sample referenceBudget preparedCap offsetCap parameterError incoming length := by
  have hnonneg (k : ℕ) :
      0 ≤ blockBound sample anchor delta offset target referenceBudget preparedCap offsetCap incoming k := by
    induction k with
    | zero => exact hin
    | succ k ih =>
      have hr := href k
      have hv := norm1_nonneg (idealValue sample delta offset k)
      have hparam := norm1_nonneg (anchor + offset - target)
      simp only [blockBound]
      cases k <;> positivity
  induction length with
  | zero => exact le_rfl
  | succ k ih =>
    have hstep := idealValue_le_uniformMagnitude sample delta offset hp hc k
    have hblock := hnonneg k
    have hv := norm1_nonneg (idealValue sample delta offset k)
    simp only [blockBound, uniformBound]
    exact add_le_add (add_le_add (mul_le_mul (by linarith only [hstep, ih]) ih hblock
      (by linarith only [hv, hstep, hblock, ih])) hparam) le_rfl

/-- Uniform endpoint allowance for an observed block used with the specified
gates. A rebase carries the rounded reconstruction, so it adds that error. -/
noncomputable def certifiedBound {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ) (limits : Thresholds)
    (parameterError incoming : ℝ) (reset : Bool) : ℝ :=
  let preparedCap := 2 * limits.prepared + b.preparationError
  let offsetCap := 2 * limits.offset
  uniformBound (spanSample p s.cursor) (spanBudget s.cursor referenceBudget)
    preparedCap offsetCap parameterError incoming row.length +
    b.cappedEndpointError preparedCap offsetCap + if reset then b.reconstructionError else 0

private theorem uniformBound_continuous (sample : ℕ → ℂ) (referenceBudget : ℕ → ℝ)
    (parameterError incoming : ℝ) {pCap cCap : ℝ → ℝ} (hp : Continuous pCap)
    (hc : Continuous cCap) (length : ℕ) :
    Continuous fun x => uniformBound sample referenceBudget (pCap x) (cCap x) parameterError incoming length := by
  have hdelta (k : ℕ) : Continuous fun x => deltaCap sample (pCap x) (cCap x) k := by
    unfold deltaCap
    fun_prop
  have hmag (k : ℕ) : Continuous fun x => uniformMagnitude sample (pCap x) (cCap x) k := by
    cases k with
    | zero => exact continuous_const.add hp
    | succ k => exact continuous_const.add (hdelta k)
  induction length with
  | zero => exact continuous_const
  | succ k ih =>
    have hv := hmag k
    have homit : Continuous fun x => match k with
        | 0 => (0 : ℝ)
        | j + 1 => deltaCap sample (pCap x) (cCap x) j ^ 2 := by
      cases k with
      | zero => exact continuous_const
      | succ j => exact (hdelta j).pow 2
    simp only [uniformBound]
    fun_prop

/-- If the fixed error allowances leave strict slack at zero input radii,
common dyadic tightening reaches the tolerance in finitely many steps.
The first certified pair is the one with the fewest halvings. -/
theorem first_certified_halvings {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ) (limits : Thresholds)
    (stageOffset parameterError incoming tolerance : ℝ) (reset : Bool)
    (hslack : certifiedBound b referenceBudget ⟨0, 0⟩ parameterError incoming reset < tolerance) :
    ∃ n : ℕ, certifiedBound b referenceBudget (candidateThresholds limits stageOffset n)
        parameterError incoming reset ≤ tolerance ∧
      ∀ k < n, tolerance < certifiedBound b referenceBudget (candidateThresholds limits stageOffset k)
        parameterError incoming reset := by
  let budget (x : ℝ) := certifiedBound b referenceBudget
    ⟨limits.prepared * x, min limits.offset stageOffset * x⟩ parameterError incoming reset
  have hcont : Continuous budget := by
    unfold budget certifiedBound
    dsimp only
    have huniform := uniformBound_continuous (spanSample p s.cursor) (spanBudget s.cursor referenceBudget)
      parameterError incoming (pCap := fun x => 2 * (limits.prepared * x) + b.preparationError)
      (cCap := fun x => 2 * (min limits.offset stageOffset * x)) (by fun_prop) (by fun_prop) row.length
    unfold Block.cappedEndpointError
    fun_prop
  have hzero : budget 0 < tolerance := by simpa only [budget, mul_zero] using hslack
  have hlimit := tendsto_pow_atTop_nhds_zero_of_lt_one (𝕜 := ℝ) (r := 1 / 2) (by norm_num) (by norm_num)
  have hevent := ((hcont.tendsto 0).comp hlimit).eventually (eventually_lt_nhds hzero)
  have hex : ∃ n : ℕ, certifiedBound b referenceBudget (candidateThresholds limits stageOffset n)
      parameterError incoming reset ≤ tolerance := by
    obtain ⟨n, hn⟩ := hevent.exists
    exact ⟨n, hn.le⟩
  classical
  exact ⟨Nat.find hex, Nat.find_spec hex, fun k hk => lt_of_not_ge (Nat.find_min hex hk)⟩

/-- A row certificate applies to either a Step-built or a Composite-built
row. It uses the existing handoff's reference and arithmetic contracts. -/
theorem certified_commit_le {p : Prefix} {s : State p} {row : Row} {anchor offset target : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r) (limits : Thresholds)
    (haccept : Accepts limits limits.offset b.prepared offset) (reset : Bool)
    (hnext : reset = false → s.cursor.val + row.length < p.last)
    {parameterError incoming tolerance : ℝ}
    (hparam : norm1 (anchor + offset - target) ≤ parameterError)
    (hin : norm1 (s.value - orbit target s.iteration) ≤ incoming)
    (hbudget : certifiedBound b referenceBudget limits parameterError incoming reset ≤ tolerance) :
    norm1 ((b.commit reset hnext).value - orbit target (b.commit reset hnext).iteration) ≤ tolerance := by
  have hp := b.prepared_le_of_lt haccept.1
  have hc : norm1 offset ≤ 2 * limits.offset :=
    (norm1_le_twice_chebyshev _).trans (by linarith only [haccept.2])
  have hrefSpanned (k : ℕ) : 0 ≤ spanBudget s.cursor referenceBudget k := by
    unfold spanBudget
    split
    · exact (norm1_nonneg _).trans (href _)
    · exact le_rfl
  have hmajorant := blockBound_le_uniformBound (spanSample p s.cursor) anchor s.delta offset target
    (spanBudget s.cursor referenceBudget) hp hc hparam ((norm1_nonneg _).trans hin) hrefSpanned row.length
  have hblock := (b.intermediate_le_of_caps referenceBudget href hp hc hin (le_refl row.length)).trans
    hmajorant
  have hend := b.endpointError_le_of_caps hp hc
  exact (b.commit_le_of_intermediate reset hnext hblock).trans
    ((add_le_add (add_le_add le_rfl hend) le_rfl).trans hbudget)

end FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
