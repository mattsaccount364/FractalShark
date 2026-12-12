module

public import FractalSharkProofs.ReferenceOrbit.LAv2Table
public import Mathlib.Analysis.Complex.Norm
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Conditional agreement with the strict CPU bailout. The same numerical
contract serves HDRx32 and HDRx64; each format supplies its own allowances. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.Escape

open ScalarRebase

/-- The CPU calculation squares the two components, adds them and reduces
the result. Each allowance is in squared-magnitude units. -/
theorem measured_normSq_error (w : ℂ) {xx yy measured xError yError sumError : ℝ}
    (hx : |xx - w.re ^ 2| ≤ xError) (hy : |yy - w.im ^ 2| ≤ yError)
    (hsum : |measured - (xx + yy)| ≤ sumError) :
    |measured - Complex.normSq w| ≤ xError + yError + sumError := by
  rw [Complex.normSq_apply]
  have h : measured - (w.re * w.re + w.im * w.im) =
      (xx - w.re ^ 2) + (yy - w.im ^ 2) + (measured - (xx + yy)) := by ring
  rw [h]
  exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add hx hy)) hsum)

noncomputable def uncertainty (w : ℂ) (stateError measurementError : ℝ) : ℝ :=
  (2 * ‖w‖ + stateError) * stateError + measurementError

theorem comparison_error (w z : ℂ) {measured stateError measurementError : ℝ}
    (hstate : norm1 (w - z) ≤ stateError)
    (hmeasured : |measured - Complex.normSq w| ≤ measurementError) :
    |measured - Complex.normSq z| ≤ uncertainty w stateError measurementError := by
  have hnorm : ‖w - z‖ ≤ stateError :=
    (Complex.norm_le_abs_re_add_abs_im _).trans hstate
  have hd := (abs_norm_sub_norm_le w z).trans hnorm
  have hs : ‖w‖ + ‖z‖ ≤ 2 * ‖w‖ + stateError := by
    linarith only [(abs_le.mp hd).1]
  have hsum : 0 ≤ ‖w‖ + ‖z‖ := add_nonneg (norm_nonneg _) (norm_nonneg _)
  have hsq : |Complex.normSq w - Complex.normSq z| ≤
      (2 * ‖w‖ + stateError) * stateError := by
    rw [Complex.normSq_eq_norm_sq, Complex.normSq_eq_norm_sq,
      show ‖w‖ ^ 2 - ‖z‖ ^ 2 = (‖w‖ - ‖z‖) * (‖w‖ + ‖z‖) by ring,
      abs_mul, abs_of_nonneg hsum, mul_comm]
    exact mul_le_mul hs hd (abs_nonneg _) (hsum.trans hs)
  rw [show measured - Complex.normSq z =
    (Complex.normSq w - Complex.normSq z) + (measured - Complex.normSq w) by ring]
  exact (abs_add_le _ _).trans (add_le_add hsq hmeasured)

theorem continue_of_upper {measured exactMag bound : ℝ} (h : |measured - exactMag| ≤ bound)
    (upper : measured + bound ≤ 256) : measured ≤ 256 ∧ exactMag ≤ 256 := by
  have hn := (abs_nonneg _).trans h
  exact ⟨by linarith only [upper, hn], by linarith only [(abs_le.mp h).1, upper]⟩

theorem escape_of_lower {measured exactMag bound : ℝ} (h : |measured - exactMag| ≤ bound)
    (lower : 256 < measured - bound) : 256 < measured ∧ 256 < exactMag := by
  have hn := (abs_nonneg _).trans h
  exact ⟨by linarith only [lower, hn], by linarith only [(abs_le.mp h).2, lower]⟩

/-- Relate the branch to the exact orbit at every attempted iteration.
A margin failure cannot construct either branch certificate. -/
inductive Tail {p : Prefix} (a : Arithmetic) (offset c : ℂ) : ℕ → State p → Prop
  | done (s) : Tail a offset c 0 s
  | continued {fuel s} (bound : ℝ)
      (herror : |a.normSq (evaluated a offset s) -
        Complex.normSq (orbit c (s.iteration + 1))| ≤ bound)
      (hupper : a.normSq (evaluated a offset s) + bound ≤ 256)
      (rest : Tail a offset c fuel (commit a offset s)) : Tail a offset c (fuel + 1) s
  | escaped {fuel s} (bound : ℝ)
      (herror : |a.normSq (evaluated a offset s) -
        Complex.normSq (orbit c (s.iteration + 1))| ≤ bound)
      (hlower : 256 < a.normSq (evaluated a offset s) - bound) : Tail a offset c (fuel + 1) s

theorem Tail.count_agrees {p : Prefix} {a : Arithmetic} {offset c : ℂ} {fuel : ℕ}
    {s : State p} (cert : Tail a offset c fuel s) :
    ((run a offset fuel s).observed.1, (run a offset fuel s).observed.2.isSome) =
      ((direct c fuel s.iteration).1, (direct c fuel s.iteration).2.isSome) := by
  induction cert with
  | done => rfl
  | @continued fuel s bound he hu rest ih =>
    have h := continue_of_upper he hu
    simp only [run, direct, ite_eq_right (not_lt_of_ge h.1), ite_eq_right (not_lt_of_ge h.2)]
    simpa only [commit_iteration] using ih
  | escaped _ he hl =>
    have h := escape_of_lower he hl
    simp only [run, direct, ite_eq_left h.1, ite_eq_left h.2, Result.observed, Option.isSome_some]

theorem attempted_uncertainty_le {p : Prefix} {a : Arithmetic} {anchor offset c : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (s : State p) {incoming magnitudeError : ℝ}
    (hstate : norm1 (s.value - orbit c s.iteration) ≤ incoming)
    (hmag : |a.normSq (evaluated a offset s) - Complex.normSq (evaluated a offset s)| ≤ magnitudeError) :
    |a.normSq (evaluated a offset s) - Complex.normSq (orbit c (s.iteration + 1))| ≤
      uncertainty (evaluated a offset s)
        (b.beforeReconstruct c s incoming + b.reconstruct s) magnitudeError :=
  comparison_error _ _ (b.evaluated_le s hstate) hmag

/-- An enclosure inside the bailout disk makes a skipped update safe. -/
theorem no_escape_of_enclosure {approximate exact : ℂ} {error : ℝ}
    (hdist : ‖approximate - exact‖ ≤ error) (hwithin : ‖approximate‖ + error ≤ 16) :
    Complex.normSq exact ≤ 256 := by
  have ht := norm_sub_norm_le exact approximate
  rw [norm_sub_rev] at ht
  have hnorm : ‖exact‖ ≤ 16 := by linarith only [ht, hdist, hwithin]
  rw [Complex.normSq_eq_norm_sq, show (256 : ℝ) = 16 ^ 2 by norm_num]
  exact pow_le_pow_left₀ (norm_nonneg _) hnorm _

/-- Every evaluated point represented by an accepted block must fit
inside the bailout disk, including the block endpoint. -/
theorem block_no_escape {p : Prefix} {s : State p} {row : LAv2Handoff.Row}
    {anchor offset c : ℂ} (b : LAv2Handoff.Block s row anchor offset)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    (stageThreshold : ℝ) (hc : LAv2Handoff.chebyshev offset < stageThreshold)
    {incoming : ℝ} (hin : norm1 (s.value - orbit c s.iteration) ≤ incoming)
    {k : ℕ} (hk : k ≤ row.length)
    (hwithin : ‖LAv2Handoff.idealValue (LAv2Handoff.spanSample p s.cursor) s.delta offset k‖ +
      b.intermediateBound c referenceBudget stageThreshold incoming k ≤ 16) :
    Complex.normSq (orbit c (s.iteration + k)) ≤ 256 :=
  no_escape_of_enclosure ((Complex.norm_le_abs_re_add_abs_im _).trans
    (b.intermediate_le referenceBudget href stageThreshold hc hin hk)) hwithin

/-- The finite trace covers a contiguous interval because every accepted
block advances the iteration counter by its length. Each transition's
evidence covers exactly those indices between its endpoints. -/
def TraceSafe {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset : ℂ} {limit : ℕ}
    (c : ℂ) {s t : LAv2Handoff.Location table} :
    LAv2Handoff.Trace table anchor offset limit s t → Prop
  | .nil _ => True
  | @LAv2Handoff.Trace.snoc _ _ _ _ _ _ mid _ previous _ =>
    TraceSafe c previous ∧ ∀ n, mid.state.iteration < n → n ≤ t.state.iteration →
      Complex.normSq (orbit c n) ≤ 256

/-- The numerical input to each accepted skip is the bound propagated
through the preceding trace. Descent alone attempts no iteration. -/
def stepMargins {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset : ℂ}
    {limit : ℕ} {s t : LAv2Handoff.Location table}
    (step : LAv2Handoff.Transition table anchor offset limit s t)
    (c : ℂ) (referenceBudget : Fin p.last → ℝ) (incoming : ℝ) : Prop :=
  match step with
  | .skipStage .. | .fallback .. => True
  | .accepted row entry .. =>
    ∀ k, 1 ≤ k → k ≤ row.length →
      ‖LAv2Handoff.idealValue (LAv2Handoff.spanSample p s.state.cursor) s.state.delta offset k‖ +
        entry.intermediateBound c referenceBudget (min (table.stageThreshold s.level) row.offsetThreshold)
          incoming k ≤ 16

theorem step_no_escape {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset c : ℂ}
    {limit : ℕ} {s t : LAv2Handoff.Location table}
    (step : LAv2Handoff.Transition table anchor offset limit s t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    {incoming : ℝ} (hin : norm1 (s.state.value - orbit c s.state.iteration) ≤ incoming)
    (margins : stepMargins step c referenceBudget incoming) :
    ∀ n, s.state.iteration < n → n ≤ t.state.iteration → Complex.normSq (orbit c n) ≤ 256 := by
  intro n hlo hhi
  cases step with
  | skipStage _ _ _ heq => rw [heq] at hhi; omega
  | fallback _ _ _ _ _ _ _ heq => rw [heq] at hhi; omega
  | accepted row entry _ _ _ _ hg ho _ reset _ _ readable commit =>
    have hend : t.state.iteration = s.state.iteration + row.length := by
      rw [commit]
      unfold LAv2Handoff.Block.commit
      split <;> rfl
    let k := n - s.state.iteration
    have hk : k ≤ row.length := by dsimp [k]; omega
    have hpos : 1 ≤ k := by dsimp [k]; omega
    have hn : s.state.iteration + k = n := by dsimp [k]; omega
    rw [← hn]
    exact block_no_escape entry referenceBudget href _ (lt_min hg ho) hin hk (margins k hpos hk)

def TraceMargins {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset : ℂ}
    {limit : ℕ} {s t : LAv2Handoff.Location table} (c : ℂ)
    (referenceBudget : Fin p.last → ℝ) (incoming : ℝ) :
    LAv2Handoff.Trace table anchor offset limit s t → Prop
  | .nil _ => True
  | .snoc previous step => TraceMargins c referenceBudget incoming previous ∧
    stepMargins step c referenceBudget (previous.bound c referenceBudget incoming)

theorem TraceMargins.safe {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset c : ℂ}
    {limit : ℕ} {s t : LAv2Handoff.Location table}
    {tr : LAv2Handoff.Trace table anchor offset limit s t}
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    {incoming : ℝ} (hin : norm1 (s.state.value - orbit c s.state.iteration) ≤ incoming)
    (margins : TraceMargins c referenceBudget incoming tr) : TraceSafe c tr := by
  induction tr with
  | nil => trivial
  | snoc previous step ih =>
    exact ⟨ih margins.1, step_no_escape step referenceBudget href
      (previous.bound_le referenceBudget href hin) margins.2⟩

theorem TraceSafe.prefix {p : Prefix} {table : LAv2Handoff.Table p} {anchor offset c : ℂ}
    {limit : ℕ} {s t : LAv2Handoff.Location table}
    {tr : LAv2Handoff.Trace table anchor offset limit s t} (safe : TraceSafe c tr) :
    ∀ n, s.state.iteration < n → n ≤ t.state.iteration → Complex.normSq (orbit c n) ≤ 256 := by
  induction tr with
  | nil => intro n h1 h2; omega
  | @snoc mid t previous _ ih =>
    intro n h1 h2
    change TraceSafe c previous ∧ _ at safe
    by_cases hn : n ≤ mid.state.iteration
    · exact ih safe.1 n h1 hn
    · exact safe.2 n (by omega) h2

theorem direct_after_safe_prefix (c : ℂ) (skipped fuel start : ℕ)
    (safe : ∀ k, 1 ≤ k → k ≤ skipped → Complex.normSq (orbit c (start + k)) ≤ 256) :
    direct c (skipped + fuel) start = direct c fuel (start + skipped) := by
  induction skipped generalizing start with
  | zero => simp
  | succ k ih =>
    have hfirst := safe 1 le_rfl (by omega)
    have hrest : ∀ j, 1 ≤ j → j ≤ k → Complex.normSq (orbit c (start + 1 + j)) ≤ 256 := by
      intro j hj hk
      rw [show start + 1 + j = start + (j + 1) by omega]
      exact safe _ (by omega) (by omega)
    rw [show k + 1 + fuel = k + fuel + 1 by omega, direct, ite_eq_right (not_lt_of_ge hfirst),
      ih (start + 1) hrest, show start + 1 + k = start + (k + 1) by omega]

/-- End-to-end escape-count agreement, including a budget exhausted by LA.
The result compares the count and the presence of a bailout. -/
theorem render_count_agrees {p : Prefix} {table : LAv2Handoff.Table p} {a : Arithmetic}
    {anchor offset c : ℂ} {limit : ℕ} {s t : LAv2Handoff.Location table}
    {tr : LAv2Handoff.Trace table anchor offset limit s t}
    (initial : s.state.iteration = 0) (remaining : t.state.iteration ≤ limit)
    (safe : TraceSafe c tr) (tail : Tail a offset c (limit - t.state.iteration) t.state) :
    let result := run a offset (limit - t.state.iteration) t.state
    (result.observed.1, result.observed.2.isSome) =
      ((direct c limit 0).1, (direct c limit 0).2.isSome) := by
  have h := direct_after_safe_prefix c t.state.iteration (limit - t.state.iteration) 0
    (fun k hk ht => by
      simpa only [Nat.zero_add] using safe.prefix k (initial.symm ▸ hk) ht)
  rw [show t.state.iteration + (limit - t.state.iteration) = limit by omega, Nat.zero_add] at h
  simpa only [h] using tail.count_agrees

end FractalSharkProofs.ReferenceOrbit.Escape
