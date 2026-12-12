module

public import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
public import FractalSharkProofs.ReferenceOrbit.LAv2Coefficients
public import Mathlib.Algebra.Order.Floor.Semiring
public import Mathlib.Data.Nat.Log
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Local omission error for an ideal LA v2 row from an exact incoming state. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Omission

open LAv2Acceptance LAv2Handoff

/-- The nonlinear envelope step shared by the proof and the rational checker. -/
def envelopeStep {α : Type} [Semiring α] (reference displacement previous : α) : α :=
  (2 * (reference + displacement) + previous) * previous + displacement ^ 2

/-- The exact-arithmetic specialization of the existing row-wide allowance.
The caps are in the componentwise sum norm and include the Chebyshev conversion. -/
noncomputable def envelope (sample : ℕ → ℂ) (preparedCap offsetCap : ℝ) : ℕ → ℝ :=
  uniformBound sample (fun _ => 0) preparedCap offsetCap 0 0

@[simp] theorem envelope_zero (sample : ℕ → ℂ) (p c : ℝ) : envelope sample p c 0 = 0 := rfl

@[simp] theorem envelope_one (sample : ℕ → ℂ) (p c : ℝ) : envelope sample p c 1 = 0 := by
  simp [envelope, uniformBound]

theorem envelope_succ (sample : ℕ → ℂ) (p c : ℝ) (k : ℕ) :
    envelope sample p c (k + 2) = envelopeStep (norm1 (sample (k + 1)))
      (deltaCap sample p c k) (envelope sample p c (k + 1)) := by
  simp [envelope, uniformBound, uniformMagnitude, envelopeStep]

private theorem deltaCap_nonneg (sample : ℕ → ℂ) (k : ℕ) {p c : ℝ} (hp : 0 ≤ p) (hc : 0 ≤ c) :
    0 ≤ deltaCap sample p c k :=
  add_nonneg (mul_nonneg (norm1_nonneg _) hp) (mul_nonneg (norm1_nonneg _) hc)

theorem envelope_nonneg (sample : ℕ → ℂ) {p c : ℝ} (hp : 0 ≤ p) (hc : 0 ≤ c) (k : ℕ) :
    0 ≤ envelope sample p c k := by
  cases k with
  | zero => simp
  | succ k =>
    induction k with
    | zero => simp
    | succ k ih =>
      rw [envelope_succ]
      have hd := deltaCap_nonneg sample k hp hc
      have hz := norm1_nonneg (sample (k + 1))
      unfold envelopeStep
      positivity

/-- The two displacement sequences agree before and immediately after Prepare. -/
def difference (sample : ℕ → ℂ) (delta offset : ℂ) : ℕ → ℂ
  | 0 => 0
  | k + 1 => exactDelta sample delta offset (k + 1) - linearDelta sample delta offset k

@[simp] theorem difference_one (sample : ℕ → ℂ) (delta offset : ℂ) :
    difference sample delta offset 1 = 0 := by
  simp only [difference, exactDelta, linearDelta, coefficients, Coefficients.evaluate, prepare]
  ring

/-- Group the mixed term and the error square with the linear propagation. -/
theorem difference_succ (sample : ℕ → ℂ) (delta offset : ℂ) (k : ℕ) :
    let a := linearDelta sample delta offset k
    let e := difference sample delta offset (k + 1)
    difference sample delta offset (k + 2) = (2 * sample (k + 1) + 2 * a + e) * e + a ^ 2 := by
  simp only [difference, linearDelta_succ]
  rw [show k + 2 = (k + 1) + 1 by omega, exactDelta]
  ring

/-- Both the generated omission and its subsequent nonlinear propagation scale
at least quadratically when both input caps shrink by the same factor. -/
theorem difference_le_scaled_envelope (sample : ℕ → ℂ) (delta offset : ℂ) {p c scale : ℝ}
    (hp : 0 ≤ p) (hc : 0 ≤ c) (hscale : 0 ≤ scale) (hscaleOne : scale ≤ 1)
    (hprep : norm1 (prepare (sample 0) delta) ≤ scale * p) (hoff : norm1 offset ≤ scale * c)
    (k : ℕ) : norm1 (difference sample delta offset k) ≤ scale ^ 2 * envelope sample p c k := by
  cases k with
  | zero => simp [difference]
  | succ k =>
    induction k with
    | zero => simp
    | succ k ih =>
      let a := linearDelta sample delta offset k
      let e := difference sample delta offset (k + 1)
      let d := deltaCap sample p c k
      let s := envelope sample p c (k + 1)
      let z := norm1 (sample (k + 1))
      have ha : norm1 a ≤ scale * d := by
        apply (linearDelta_le sample delta offset k hprep hoff).trans
        unfold d deltaCap
        exact le_of_eq (by ring)
      have he : norm1 e ≤ scale ^ 2 * s := ih
      have hd := deltaCap_nonneg sample k hp hc
      have hs := envelope_nonneg sample hp hc (k + 1)
      have hz := norm1_nonneg (sample (k + 1))
      have hscaleSq : scale ^ 2 ≤ 1 := pow_le_one₀ hscale hscaleOne
      have haBase : norm1 a ≤ d := ha.trans (mul_le_of_le_one_left hd hscaleOne)
      have heBase : norm1 e ≤ s := he.trans (mul_le_of_le_one_left hs hscaleSq)
      have hfactor : norm1 (2 * sample (k + 1) + 2 * a + e) ≤ 2 * (z + d) + s := by
        calc
          _ ≤ (norm1 (2 * sample (k + 1)) + norm1 (2 * a)) + norm1 e :=
            (norm1_add_le _ _).trans (add_le_add (norm1_add_le _ _) le_rfl)
          _ ≤ 2 * (z + d) + s := by
            dsimp only [z]
            linarith only [norm1_double_le (sample (k + 1)), norm1_double_le a, haBase, heBase]
      have hsquare : norm1 (a ^ 2) ≤ scale ^ 2 * d ^ 2 := calc
        _ ≤ norm1 a ^ 2 := by simpa only [pow_two] using norm1_mul_le a a
        _ ≤ (scale * d) ^ 2 := pow_le_pow_left₀ (norm1_nonneg _) ha 2
        _ = _ := by ring
      rw [difference_succ, envelope_succ]
      calc
        _ ≤ norm1 (2 * sample (k + 1) + 2 * a + e) * norm1 e + norm1 (a ^ 2) :=
          (norm1_add_le _ _).trans (add_le_add (norm1_mul_le _ _) le_rfl)
        _ ≤ (2 * (z + d) + s) * (scale ^ 2 * s) + scale ^ 2 * d ^ 2 :=
          add_le_add (mul_le_mul hfactor he (norm1_nonneg _) (by positivity)) hsquare
        _ = _ := by unfold envelopeStep; ring

/-- A contracting reference can have its largest allowance before the endpoint. -/
noncomputable def prefixMaximum (bound : ℕ → ℝ) : ℕ → ℝ
  | 0 => bound 0
  | k + 1 => max (prefixMaximum bound k) (bound (k + 1))

theorem le_prefixMaximum (bound : ℕ → ℝ) {k length : ℕ} (hk : k ≤ length) :
    bound k ≤ prefixMaximum bound length := by
  induction length with
  | zero => simp [Nat.eq_zero_of_le_zero hk, prefixMaximum]
  | succ length ih =>
    rw [prefixMaximum]
    rcases Nat.eq_or_lt_of_le hk with h | h
    · rw [h]
      exact le_max_right _ _
    · exact (ih (Nat.le_of_lt_succ h)).trans (le_max_left _ _)

/-- Apply a common scale to the prepared gate and the tighter offset gate. -/
noncomputable def scaledThresholds (row : Thresholds) (stageOffset scale : ℝ) : Thresholds :=
  ⟨row.prepared * scale, min row.offset stageOffset * scale⟩

noncomputable def peak (sample : ℕ → ℂ) (row : Thresholds) (stageOffset : ℝ) (length : ℕ) : ℝ :=
  prefixMaximum (envelope sample (2 * row.prepared) (2 * min row.offset stageOffset)) length

theorem peak_nonneg (sample : ℕ → ℂ) (row : Thresholds) (stageOffset : ℝ) (length : ℕ) :
    0 ≤ peak sample row stageOffset length :=
  (envelope_zero sample _ _).ge.trans (le_prefixMaximum _ (Nat.zero_le _))

theorem accepted_difference_le (sample : ℕ → ℂ) (delta offset : ℂ) (row : Thresholds)
    {stageOffset scale tolerance : ℝ} {k length : ℕ} (hk : k ≤ length)
    (hscale : 0 ≤ scale) (hscaleOne : scale ≤ 1)
    (haccept : let limits := scaledThresholds row stageOffset scale
      Accepts limits limits.offset (prepare (sample 0) delta) offset)
    (hbudget : scale ^ 2 * peak sample row stageOffset length ≤ tolerance) :
    norm1 (difference sample delta offset k) ≤ tolerance := by
  have h := haccept
  simp only [scaledThresholds, Accepts, min_self] at h
  have inputCap {z : ℂ} {limit : ℝ} (hz : chebyshev z < limit * scale) :
      0 ≤ 2 * limit ∧ norm1 z ≤ scale * (2 * limit) := by
    have hpos := ((abs_nonneg z.re).trans (le_max_left |z.re| |z.im|)).trans_lt hz
    exact ⟨mul_nonneg zero_le_two (pos_of_mul_pos_left hpos hscale).le,
      (norm1_le_twice_chebyshev z).trans (by linarith only [hz])⟩
  obtain ⟨hp0, hp⟩ := inputCap h.1
  obtain ⟨hc0, hc⟩ := inputCap h.2
  refine (difference_le_scaled_envelope sample delta offset hp0 hc0 hscale hscaleOne hp hc k).trans ?_
  exact (mul_le_mul_of_nonneg_left (le_prefixMaximum _ hk) (sq_nonneg scale)).trans hbudget

/-- The largest real scale certified by the unscaled peak allowance. -/
noncomputable def realScale (bound budget : ℝ) : ℝ :=
  if bound = 0 then 1 else min 1 (Real.sqrt (budget / bound))

theorem realScale_spec {bound budget : ℝ} (hb : 0 ≤ bound) (he : 0 ≤ budget) :
    0 ≤ realScale bound budget ∧ realScale bound budget ≤ 1 ∧
      realScale bound budget ^ 2 * bound ≤ budget ∧
      ∀ t : ℝ, 0 ≤ t → t ≤ 1 → t ^ 2 * bound ≤ budget → t ≤ realScale bound budget := by
  by_cases hz : bound = 0
  · simp [realScale, hz, he]
  have hpos := lt_of_le_of_ne hb (Ne.symm hz)
  have hdiv := div_nonneg he hb
  have hnonneg := le_min zero_le_one (Real.sqrt_nonneg (budget / bound))
  rw [realScale, ite_eq_right hz]
  refine ⟨hnonneg, min_le_left _ _, ?_, fun t ht ht1 hs => le_min ht1 ?_⟩
  · exact (le_div_iff₀ hpos).mp ((Real.le_sqrt hnonneg hdiv).mp (min_le_right _ _))
  · exact (Real.le_sqrt ht hdiv).mpr ((le_div_iff₀ hpos).mpr hs)

/-- Use the same exact ceiling logarithm over real and rational budgets. -/
def dyadicShift {α : Type} [Semiring α] [PartialOrder α] [FloorSemiring α] [Div α]
    (bound budget : α) : ℕ := Nat.clog 4 ⌈bound / budget⌉₊

theorem dyadicShift_le_iff {α : Type} [Field α] [LinearOrder α] [IsStrictOrderedRing α]
    [FloorSemiring α] {bound budget : α} (he : 0 < budget) (m : ℕ) :
    dyadicShift bound budget ≤ m ↔ ((1 / 2 : α) ^ m) ^ 2 * bound ≤ budget := by
  rw [dyadicShift, Nat.clog_le_iff_le_pow (by decide : 1 < 4), Nat.ceil_le, Nat.cast_pow]
  norm_num only [Nat.cast_ofNat]
  have h₄ : (0 : α) < 4 ^ m := by positivity
  rw [div_le_iff₀ he, pow_two, ← mul_pow, show (1 / 2 : α) * (1 / 2) = 1 / 4 by norm_num,
    div_pow, one_pow, div_mul_eq_mul_div, one_mul, div_le_iff₀ h₄, mul_comm budget]

theorem dyadicShift_mono_budget {bound smaller larger : ℝ} (hb : 0 ≤ bound)
    (hs : 0 < smaller) (h : smaller ≤ larger) : dyadicShift bound larger ≤ dyadicShift bound smaller :=
  Nat.clog_mono_right 4 (Nat.ceil_mono (div_le_div_of_nonneg_left hb hs h))

theorem dyadicShift_minimal {bound budget : ℝ} (he : 0 < budget) {m : ℕ}
    (hm : m < dyadicShift bound budget) : budget < ((1 / 2 : ℝ) ^ m) ^ 2 * bound :=
  lt_of_not_ge (fun h => (not_le_of_gt hm) ((dyadicShift_le_iff he m).mpr h))

theorem dyadicMultiplier_positive (m : ℕ) : 0 < (1 / 2 : ℝ) ^ m := by positivity

theorem dyadicMultiplier_le_one (m : ℕ) : (1 / 2 : ℝ) ^ m ≤ 1 :=
  pow_le_one₀ (by norm_num) (by norm_num)

theorem dyadicThresholds_positive (row : Thresholds) {stageOffset : ℝ}
    (hp : 0 < row.prepared) (hc : 0 < min row.offset stageOffset) (m : ℕ) :
    let limits := candidateThresholds row stageOffset m
    0 < limits.prepared ∧ 0 < limits.offset :=
  ⟨mul_pos hp (dyadicMultiplier_positive m), mul_pos hc (dyadicMultiplier_positive m)⟩

theorem dyadicThresholds_anti_budget (sample : ℕ → ℂ) (row : Thresholds) (stageOffset : ℝ)
    (length : ℕ) {smaller larger : ℝ} (hs : 0 < smaller) (h : smaller ≤ larger)
    (hp : 0 ≤ row.prepared) (hc : 0 ≤ min row.offset stageOffset) :
    let bound := peak sample row stageOffset length
    let small := candidateThresholds row stageOffset (dyadicShift bound smaller)
    let large := candidateThresholds row stageOffset (dyadicShift bound larger)
    small.prepared ≤ large.prepared ∧ small.offset ≤ large.offset := by
  dsimp only [candidateThresholds]
  have hm := dyadicShift_mono_budget (peak_nonneg sample row stageOffset length) hs h
  have hscale := pow_le_pow_of_le_one (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num) hm
  exact ⟨mul_le_mul_of_nonneg_left hscale hp, mul_le_mul_of_nonneg_left hscale hc⟩

theorem dyadic_zero_budget {bound : ℝ} (hb : 0 < bound) (m : ℕ) :
    0 < ((1 / 2 : ℝ) ^ m) ^ 2 * bound :=
  mul_pos (pow_pos (dyadicMultiplier_positive m) _) hb

/-- End-to-end displacement guarantee for each admitted prefix at the calculated shift. -/
theorem dyadic_accepted_error (sample : ℕ → ℂ) (delta offset : ℂ) (row : Thresholds)
    {stageOffset budget : ℝ} {k length : ℕ} (hk : k < length) (he : 0 < budget)
    (haccept :
      let limits := candidateThresholds row stageOffset (dyadicShift (peak sample row stageOffset length) budget)
      Accepts limits limits.offset (prepare (sample 0) delta) offset) :
    ‖exactDelta sample delta offset (k + 1) - linearDelta sample delta offset k‖ ≤ budget := by
  let m := dyadicShift (peak sample row stageOffset length) budget
  have hs := (dyadicMultiplier_positive m).le
  have hb := (dyadicShift_le_iff he m).mp (le_refl m)
  exact (Complex.norm_le_abs_re_add_abs_im _).trans
    (accepted_difference_le sample delta offset row (Nat.succ_le_of_lt hk)
      hs (dyadicMultiplier_le_one m) haccept hb)

/-- A joined row uses its combined affine map, including linearization at the junction. -/
theorem dyadic_composite_error (sample : ℕ → ℂ) (delta offset : ℂ) (row : Thresholds)
    (left right : ℕ) {stageOffset budget : ℝ} (he : 0 < budget)
    (haccept :
      let limits := candidateThresholds row stageOffset
        (dyadicShift (peak sample row stageOffset (left + 1 + right + 1)) budget)
      Accepts limits limits.offset (prepare (sample 0) delta) offset) :
    let joined := (coefficients sample left).composite (sample (left + 1))
      (coefficients (fun k => sample (left + 1 + k)) right)
    ‖exactDelta sample delta offset (left + 1 + right + 1) -
      joined.evaluate (prepare (sample 0) delta) offset‖ ≤ budget := by
  dsimp only
  rw [← coefficients_composite]
  exact dyadic_accepted_error sample delta offset row (Nat.lt_succ_self _) he haccept

/-- A seed, step, or composite build with zero coefficient allowances carries
the ideal map at its endpoint. The same local certificate covers that map. -/
theorem dyadic_built_error {sample : ℕ → ℂ} {tail : ℕ} {stored : Coefficients}
    (build : LAv2Coefficients.Build sample tail stored)
    (hz : build.bound.zError = 0) (hc : build.bound.cError = 0)
    (delta offset : ℂ) (row : Thresholds) {stageOffset budget : ℝ} (he : 0 < budget)
    (haccept :
      let limits := candidateThresholds row stageOffset (dyadicShift (peak sample row stageOffset (tail + 1)) budget)
      Accepts limits limits.offset (prepare (sample 0) delta) offset) :
    ‖exactDelta sample delta offset (tail + 1) - stored.evaluate (prepare (sample 0) delta) offset‖ ≤ budget := by
  obtain ⟨hzBound, hcBound⟩ := build.bound_le
  rw [hz] at hzBound
  rw [hc] at hcBound
  have same {x y : ℂ} (h : norm1 (x - y) ≤ 0) : x = y :=
    sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm ((Complex.norm_le_abs_re_add_abs_im _).trans h) (norm_nonneg _)))
  have hstored : stored = coefficients sample tail := by
    cases stored
    cases h : coefficients sample tail
    rw [h] at hzBound hcBound
    exact congrArg₂ Coefficients.mk (same hzBound) (same hcBound)
  rw [hstored]
  exact dyadic_accepted_error sample delta offset row (Nat.lt_succ_self _) he haccept

end FractalSharkProofs.ReferenceOrbit.LAv2Omission
