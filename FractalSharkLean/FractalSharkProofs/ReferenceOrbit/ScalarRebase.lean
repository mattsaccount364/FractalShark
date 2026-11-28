module

public import FractalSharkProofs.ReferenceOrbit.Viewport
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The uncompressed CPU LA v2 scalar tail and its local error contracts. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ScalarRebase

/-- The renderer reads entries 0 through last, inclusive. -/
structure Prefix where
  last : ℕ
  sample : Fin (last + 1) → ℂ
  origin : sample 0 = 0

/-- Each scalar iteration starts with a readable successor. The pixel count is
independent of the reference cursor, which can return to zero repeatedly. -/
structure State (p : Prefix) where
  iteration : ℕ
  cursor : Fin p.last
  delta : ℂ

def State.value {p : Prefix} (s : State p) : ℂ :=
  p.sample s.cursor.castSucc + s.delta

def Prefix.residual (p : Prefix) (anchor : ℂ) (r : Fin p.last) : ℂ :=
  p.sample r.succ - (p.sample r.castSucc ^ 2 + anchor)

/-- Translate existing MPIR residual bounds to the stored reference. Cast
errors at the two ends have different amplification. -/
theorem Prefix.residual_le_of_conversion (p : Prefix) (anchor mpir mpirNext : ℂ)
    (r : Fin p.last) (before after localError : ℝ)
    (hbefore : norm1 (mpir - p.sample r.castSucc) ≤ before)
    (hafter : norm1 (p.sample r.succ - mpirNext) ≤ after)
    (hstep : norm1 (mpirNext - (mpir ^ 2 + anchor)) ≤ localError) :
    norm1 (p.residual anchor r) ≤ (2 * norm1 mpir + before) * before + localError + after := by
  have hi := propagate_error anchor anchor mpirNext mpir (p.sample r.castSucc) before
    localError hbefore hstep
  simp only [sub_self, norm1_zero, add_zero] at hi
  have h := norm1_add_le (mpirNext - (p.sample r.castSucc ^ 2 + anchor))
    (p.sample r.succ - mpirNext)
  have hid : p.residual anchor r = (mpirNext - (p.sample r.castSucc ^ 2 + anchor)) +
      (p.sample r.succ - mpirNext) := by unfold Prefix.residual; ring
  rw [hid]
  linarith only [h, hi, hafter]

def deltaStep (ref delta offset : ℂ) : ℂ :=
  delta * (2 * ref + delta) + offset

/-- Factorization works even for an inexact reference; its recurrence residual
passes directly into the reconstructed value. -/
theorem step_residual (ref next anchor offset delta : ℂ) :
    next + deltaStep ref delta offset - ((ref + delta) ^ 2 + (anchor + offset)) =
      next - (ref ^ 2 + anchor) := by
  unfold deltaStep
  ring

structure Arithmetic where
  update : ℂ → ℂ → ℂ → ℂ
  reconstruct : ℂ → ℂ → ℂ
  normSq : ℂ → ℝ

noncomputable def exact : Arithmetic := ⟨deltaStep, (· + ·), Complex.normSq⟩

def nextDelta {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) : ℂ :=
  a.update (p.sample s.cursor.castSucc) s.delta offset

def unrounded {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) : ℂ :=
  p.sample s.cursor.succ + nextDelta a offset s

def evaluated {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) : ℂ :=
  a.reconstruct (p.sample s.cursor.succ) (nextDelta a offset s)

def shouldRebase {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) : Prop :=
  a.normSq (evaluated a offset s) < a.normSq (nextDelta a offset s) ∨
    s.cursor.val + 1 = p.last

noncomputable instance {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) :
    Decidable (shouldRebase a offset s) := by unfold shouldRebase; infer_instance

/-- Commit an attempted update after the bailout test. Exhausting the prefix
always resets the cursor, so the next state also has a readable successor. -/
noncomputable def commit {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) :
    State p := by
  exact if h : shouldRebase a offset s then
    ⟨s.iteration + 1, ⟨0, Nat.zero_lt_of_lt s.cursor.isLt⟩, evaluated a offset s⟩
  else
    ⟨s.iteration + 1, ⟨s.cursor.val + 1, by
      have hn : s.cursor.val + 1 ≠ p.last := fun he => h (Or.inr he)
      have hr := s.cursor.isLt
      omega⟩, nextDelta a offset s⟩

theorem commit_iteration {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) :
    (commit a offset s).iteration = s.iteration + 1 := by
  unfold commit
  split <;> rfl

theorem commit_value {p : Prefix} (a : Arithmetic) (offset : ℂ) (s : State p) :
    (commit a offset s).value =
      (if shouldRebase a offset s then evaluated a offset s else unrounded a offset s) := by
  unfold commit
  split
  · change p.sample 0 + _ = _
    rw [p.origin, zero_add]
  · rfl

theorem exact_candidate {p : Prefix} (anchor c : ℂ) (s : State p)
    (href : p.residual anchor s.cursor = 0) (hstart : s.value = orbit c s.iteration) :
    evaluated exact (c - anchor) s = orbit c (s.iteration + 1) := by
  have h := step_residual (p.sample s.cursor.castSucc) (p.sample s.cursor.succ) anchor
    (c - anchor) s.delta
  rw [show anchor + (c - anchor) = c by ring] at h
  change _ = p.residual anchor s.cursor at h
  rw [href] at h
  change evaluated exact (c - anchor) s - (s.value ^ 2 + c) = 0 at h
  rw [orbit, ← hstart]
  exact sub_eq_zero.mp h

theorem exact_commit {p : Prefix} (offset : ℂ) (s : State p) :
    (commit exact offset s).value = evaluated exact offset s := by
  rw [commit_value]
  split <;> rfl

/-- Escape returns the count before the attempted update. Fuel is the
remaining iteration budget, so zero fuel performs no reference reads. -/
inductive Result (p : Prefix) where
  | limit (state : State p)
  | escape (state : State p) (attempted : ℂ)

def Result.observed {p : Prefix} : Result p → ℕ × Option ℂ
  | .limit s => (s.iteration, none)
  | .escape s z => (s.iteration, some z)

noncomputable def run {p : Prefix} (a : Arithmetic) (offset : ℂ) : ℕ → State p → Result p
  | 0, s => .limit s
  | fuel + 1, s =>
    if a.normSq (evaluated a offset s) > 256 then .escape s (evaluated a offset s)
    else run a offset fuel (commit a offset s)

noncomputable def direct (c : ℂ) : ℕ → ℕ → ℕ × Option ℂ
  | 0, iteration => (iteration, none)
  | fuel + 1, iteration =>
    let z := orbit c (iteration + 1)
    if Complex.normSq z > 256 then (iteration, some z)
    else direct c fuel (iteration + 1)

/-- Exact agreement through any number of resets, with no periodicity hypothesis.
The result includes the attempted value when escape preempts the count increment. -/
theorem run_exact {p : Prefix} (anchor c : ℂ)
    (href : ∀ r, p.residual anchor r = 0) (fuel : ℕ) (s : State p)
    (hstart : s.value = orbit c s.iteration) :
    (run exact (c - anchor) fuel s).observed = direct c fuel s.iteration := by
  induction fuel generalizing s with
  | zero => rfl
  | succ fuel ih =>
    have hnext := exact_candidate anchor c s (href _) hstart
    simp only [run, direct, hnext]
    change (if Complex.normSq (orbit c (s.iteration + 1)) > 256 then
      Result.escape s (orbit c (s.iteration + 1))
      else run exact (c - anchor) fuel (commit exact (c - anchor) s)).observed = _
    by_cases hescape : Complex.normSq (orbit c (s.iteration + 1)) > 256
    · simp only [ite_eq_left hescape, Result.observed]
    · have hcommit : (commit exact (c - anchor) s).value =
          orbit c (commit exact (c - anchor) s).iteration := by
        rw [exact_commit, commit_iteration, hnext]
      rw [ite_eq_right hescape, ite_eq_right hescape, ih _ hcommit, commit_iteration]

/-- The local allowances can vary per attempted iteration. The
norm-squared evaluator only chooses branches; both choices have an enclosure. -/
structure ErrorBudget {p : Prefix} (a : Arithmetic) (anchor offset : ℂ) where
  reference : Fin p.last → ℝ
  update : State p → ℝ
  reconstruct : State p → ℝ
  reference_le : ∀ r, norm1 (p.residual anchor r) ≤ reference r
  update_le : ∀ s, norm1 (nextDelta a offset s -
    deltaStep (p.sample s.cursor.castSucc) s.delta offset) ≤ update s
  reconstruct_le : ∀ s, norm1 (evaluated a offset s - unrounded a offset s) ≤ reconstruct s

noncomputable def ErrorBudget.beforeReconstruct {p : Prefix} {a : Arithmetic}
    {anchor offset : ℂ} (b : ErrorBudget (p := p) a anchor offset) (c : ℂ) (s : State p)
    (incoming : ℝ) : ℝ :=
  (2 * norm1 s.value + incoming) * incoming + norm1 ((anchor + offset) - c) +
    (b.reference s.cursor + b.update s)

theorem ErrorBudget.unrounded_le {p : Prefix} {a : Arithmetic} {anchor offset c : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (s : State p) {incoming : ℝ}
    (h : norm1 (s.value - orbit c s.iteration) ≤ incoming) :
    norm1 (unrounded a offset s - orbit c (s.iteration + 1)) ≤
      b.beforeReconstruct c s incoming := by
  have hid : unrounded a offset s - (s.value ^ 2 + (anchor + offset)) =
      p.residual anchor s.cursor + (nextDelta a offset s -
        deltaStep (p.sample s.cursor.castSucc) s.delta offset) := by
    unfold unrounded State.value Prefix.residual deltaStep
    ring
  rw [orbit]
  refine propagate_error c (anchor + offset) _ _ _ incoming _ h ?_
  rw [hid]
  exact (norm1_add_le _ _).trans (add_le_add (b.reference_le _) (b.update_le _))

theorem ErrorBudget.evaluated_le {p : Prefix} {a : Arithmetic} {anchor offset c : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (s : State p) {incoming : ℝ}
    (h : norm1 (s.value - orbit c s.iteration) ≤ incoming) :
    norm1 (evaluated a offset s - orbit c (s.iteration + 1)) ≤
      b.beforeReconstruct c s incoming + b.reconstruct s := by
  have hid : evaluated a offset s - orbit c (s.iteration + 1) =
      (unrounded a offset s - orbit c (s.iteration + 1)) +
        (evaluated a offset s - unrounded a offset s) := by ring
  rw [hid]
  exact (norm1_add_le _ _).trans (add_le_add (b.unrounded_le s h) (b.reconstruct_le s))

noncomputable def ErrorBudget.carried {p : Prefix} {a : Arithmetic} {anchor offset : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (c : ℂ) (s : State p) (incoming : ℝ) : ℝ :=
  b.beforeReconstruct c s incoming + if shouldRebase a offset s then b.reconstruct s else 0

theorem ErrorBudget.commit_le {p : Prefix} {a : Arithmetic} {anchor offset c : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (s : State p) {incoming : ℝ}
    (h : norm1 (s.value - orbit c s.iteration) ≤ incoming) :
    norm1 ((commit a offset s).value - orbit c (commit a offset s).iteration) ≤
      b.carried c s incoming := by
  rw [commit_value, commit_iteration]
  unfold ErrorBudget.carried
  by_cases hr : shouldRebase a offset s
  · simpa only [ite_eq_left hr] using b.evaluated_le s h
  · simpa only [ite_eq_right hr, add_zero] using b.unrounded_le s h

/-- At the iteration limit bound the carried state. At escape bound the
evaluated value of the attempted, uncommitted iteration. -/
noncomputable def Result.error {p : Prefix} (c : ℂ) : Result p → ℝ
  | .limit s => norm1 (s.value - orbit c s.iteration)
  | .escape s z => norm1 (z - orbit c (s.iteration + 1))

noncomputable def ErrorBudget.runBound {p : Prefix} {a : Arithmetic} {anchor offset : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (c : ℂ) : ℕ → State p → ℝ → ℝ
  | 0, _, incoming => incoming
  | fuel + 1, s, incoming =>
    if a.normSq (evaluated a offset s) > 256 then
      b.beforeReconstruct c s incoming + b.reconstruct s
    else b.runBound c fuel (commit a offset s) (b.carried c s incoming)

theorem ErrorBudget.run_le {p : Prefix} {a : Arithmetic} {anchor offset c : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (fuel : ℕ) (s : State p) (incoming : ℝ)
    (h : norm1 (s.value - orbit c s.iteration) ≤ incoming) :
    (run a offset fuel s).error c ≤ b.runBound c fuel s incoming := by
  induction fuel generalizing s incoming with
  | zero => exact h
  | succ fuel ih =>
    simp only [run, ErrorBudget.runBound]
    split
    · exact b.evaluated_le s h
    · exact ih _ _ (b.commit_le s h)

noncomputable def Result.sampleError {p : Prefix} (c : ℂ) (v : Viewport) : Result p → ℝ
  | .limit s => v.sampleError (s.value - orbit c s.iteration)
  | .escape s z => v.sampleError (z - orbit c (s.iteration + 1))

theorem Result.sampleError_le {p : Prefix} (c : ℂ) (v : Viewport) (out : Result p)
    {fraction : ℝ} (h : out.error c ≤ v.sampleBudget fraction) :
    out.sampleError c v ≤ fraction := by
  cases out <;> exact v.sampleError_le h

end FractalSharkProofs.ReferenceOrbit.ScalarRebase
