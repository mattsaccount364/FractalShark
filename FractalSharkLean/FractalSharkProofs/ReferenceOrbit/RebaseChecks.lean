module

import FractalSharkProofs.ReferenceOrbit.Escape
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit

open ScalarRebase LAv2Handoff

private def exactPrefix (c : ℂ) (last : ℕ) : Prefix :=
  ⟨last, fun r => orbit c r.val, rfl⟩

private def short : Prefix := exactPrefix (-1) 1
private def longer : Prefix := exactPrefix (-1) 3

private def startShort : State short := ⟨0, ⟨0, by decide⟩, 0⟩
private def startLong : State longer := ⟨0, ⟨0, by decide⟩, 0⟩

private theorem exactResidual (c : ℂ) (last : ℕ) (r : Fin last) :
    (exactPrefix c last).residual c r = 0 := by
  change orbit c (r.val + 1) - (orbit c r.val ^ 2 + c) = 0
  rw [orbit, sub_self]

private theorem endpointRebase (a : Arithmetic) (offset : ℂ) (s : State short) :
    shouldRebase a offset s := by
  right
  have hr := s.cursor.isLt
  change s.cursor.val < 1 at hr
  change s.cursor.val + 1 = 1
  omega

-- The cutoff sample is -1. Reusing the prefix twice gives the true pixel iterate -3/16.
example : (commit exact (1 / 4) (commit exact (1 / 4) startShort)).value =
    (-3 / 16 : ℂ) := by
  let c : ℂ := -3 / 4
  have hoffset : c - (-1) = (1 / 4 : ℂ) := by unfold c; ring
  have hstart : startShort.value = orbit c startShort.iteration := by change 0 + 0 = 0; simp
  have hfirst := exact_candidate (-1) c startShort (exactResidual (-1) 1 _) hstart
  rw [hoffset, ← exact_commit, ← commit_iteration] at hfirst
  have hsecond := exact_candidate (-1) c (commit exact (1 / 4) startShort)
    (exactResidual (-1) 1 _) hfirst
  rw [hoffset, ← exact_commit, commit_iteration] at hsecond
  rw [hsecond]
  change orbit c 2 = _
  unfold c
  norm_num [orbit]

example : (commit exact (1 / 4) (commit exact (1 / 4) startShort)).cursor.val = 0 := by
  rw [commit, dite_eq_left (endpointRebase _ _ _)]

private theorem firstLongDelta (a : Arithmetic) (offset : ℂ) (h : a.update = exact.update) :
    nextDelta a offset startLong = offset := by
  unfold nextDelta
  rw [h]
  change deltaStep 0 0 offset = offset
  simp [deltaStep]

private theorem exactLongValue (offset : ℂ) :
    evaluated exact offset startLong = -1 + offset := by
  unfold evaluated
  rw [firstLongDelta _ _ rfl]
  change orbit (-1) 1 + offset = _
  simp [orbit]

-- At the same reference index, a delta of 3/4 reconstructs -1/4 and triggers
-- a magnitude reset. A delta of 1/4 reconstructs -3/4 and keeps index 1.
example : (commit exact (3 / 4) startLong).cursor.val = 0 := by
  have h : shouldRebase exact (3 / 4) startLong := by
    left
    rw [exactLongValue, firstLongDelta _ _ rfl]
    change Complex.normSq _ < Complex.normSq _
    norm_num [Complex.normSq_apply]
  rw [commit, dite_eq_left h]

example : (commit exact (1 / 4) startLong).cursor.val = 1 := by
  have h : ¬ shouldRebase exact (1 / 4) startLong := by
    unfold shouldRebase
    rw [exactLongValue, firstLongDelta _ _ rfl]
    change ¬ (Complex.normSq _ < Complex.normSq _ ∨ 1 = 3)
    norm_num [Complex.normSq_apply]
  rw [commit, dite_eq_right h]
  rfl

example : (run exact (1 / 4) 0 startShort).observed = (0, none) := rfl

private def escapePrefix : Prefix := exactPrefix 16 2
private def escapeStart : State escapePrefix := ⟨0, ⟨0, by decide⟩, 0⟩

-- At the first attempt the squared magnitude is exactly 256. The second
-- attempt exceeds it at the reference endpoint, before the commit.
example : (run exact 0 2 escapeStart).observed = (1, some 272) := by
  have hstart : escapeStart.value = orbit 16 escapeStart.iteration := by
    change 0 + 0 = 0
    simp
  have h := run_exact 16 16 (exactResidual 16 2) 2 escapeStart hstart
  rw [sub_self] at h
  rw [h]
  change direct 16 2 0 = _
  norm_num [direct, orbit, Complex.normSq_apply]

private noncomputable def rounded : Arithmetic :=
  { exact with reconstruct := fun ref delta => ref + delta + 1 / 8 }

-- Only the endpoint rebase stores the reconstruction with the injected error.
example : (commit rounded (1 / 4) startShort).value =
    unrounded rounded (1 / 4) startShort + 1 / 8 := by
  rw [commit_value, ite_eq_left (endpointRebase _ _ _)]
  rfl

example : (commit rounded (1 / 4) startLong).value =
    unrounded rounded (1 / 4) startLong := by
  rw [commit_value, ite_eq_right]
  unfold shouldRebase
  have he : evaluated rounded (1 / 4) startLong = (-1 + 1 / 4 + 1 / 8 : ℂ) := by
    unfold evaluated
    rw [firstLongDelta rounded _ rfl]
    change orbit (-1) 1 + 1 / 4 + 1 / 8 = _
    simp [orbit]
  rw [he, firstLongDelta rounded _ rfl]
  change ¬ (Complex.normSq _ < Complex.normSq _ ∨ 1 = 3)
  norm_num [Complex.normSq_apply]

private noncomputable def t : ℝ := (1 : ℝ) / 2 ^ 27
private noncomputable def threshold : ℝ := (1 : ℝ) / 2 ^ 25
private noncomputable def half : ℕ → ℂ := orbit (-1 / 2)

-- The seed thresholds in Step tighten to |reference(1)| * 2^-24.
example : threshold = chebyshev (half 1) * (1 / 2 ^ 24) := by
  have h : half 1 = (-1 / 2 : ℂ) := by simp [half, orbit]
  rw [h]
  norm_num [threshold, chebyshev, max_eq_left]

example : chebyshev (prepare (half 0) 0) < threshold ∧
    chebyshev (t : ℂ) < threshold := by
  norm_num [prepare, chebyshev, threshold, t, max_eq_left]

-- Both strict gates pass, yet the two-update block misses t² at the endpoint.
example : idealValue half 0 (t : ℂ) 2 = half 2 ∧
    orbit ((-1 / 2 : ℂ) + (t : ℂ)) 2 - idealValue half 0 (t : ℂ) 2 =
      ((t ^ 2 : ℝ) : ℂ) := by
  have h : half 1 = (-1 / 2 : ℂ) := by simp [half, orbit]
  have h₂ : half 2 = (-1 / 4 : ℂ) := by unfold half; norm_num [orbit]
  constructor
  · simp only [idealValue, linearDelta, prepare, zero_mul, coefficients, Coefficients.evaluate, h]
    ring
  · simp only [idealValue, linearDelta, prepare, zero_mul, coefficients, Coefficients.evaluate, h,
      h₂, orbit, Complex.ofReal_pow]
    ring

private def boundary (_ : ℕ) (slot : ℕ) : Option (Fin longer.last) :=
  if h : slot < longer.last then some ⟨slot, h⟩ else none

private def active : Row := ⟨0, ⟨1, 1⟩, 1, 1, 0⟩
private def rejected : Row := ⟨2, coefficients (orbit (-1)) 2, 0, 1, 0⟩
private def lastRejected : Row := ⟨0, ⟨1, 1⟩, 0, 1, 2⟩

private def table : Table longer where
  levels := 2
  boundary := boundary
  raw := by
    intro slot r h
    unfold boundary at h
    split at h
    · cases h
      rfl
    · contradiction
  row := fun level slot =>
    if level = 2 then some rejected
    else if slot = 2 then some lastRejected else some active
  stageThreshold := fun _ => 1
  macroCount := fun _ => 3
  prepared := fun _ => 0

private def fineStart : Location table := ⟨1, 0, startLong, rfl⟩
private def fineNext : Location table := ⟨1, 1, ⟨1, ⟨1, by decide⟩, 0⟩, rfl⟩
private def fineLast : Location table := ⟨1, 2, ⟨2, ⟨2, by decide⟩, 0⟩, rfl⟩
private def scalarStart : Location table := ⟨0, 2, fineLast.state, rfl⟩

private noncomputable def exactBlock (s : State longer) (h : s.cursor.val + active.length ≤ 3)
    (hd : s.delta = 0) : Block s active (-1) 0 where
  fits := h
  prepared := 0
  output := 0
  reconstructed := spanSample longer s.cursor 1
  preparationError := 0
  zCoeffError := 0
  cCoeffError := 0
  evaluationError := 0
  reconstructionError := 0
  preparation_le := by simp [exactPrepared, prepare, hd]
  zCoeff_le := by simp [active, coefficients]
  cCoeff_le := by simp [active, coefficients]
  evaluation_le := by simp [active, Coefficients.evaluate]
  reconstruction_le := by simp [active, Row.length]
  prepared_lt := by norm_num [active, chebyshev]

private theorem stageValid (level : ℕ) : chebyshev (0 : ℂ) < table.stageThreshold level := by
  norm_num [chebyshev, table]

private theorem noMagnitudeRebase (z : ℂ) : ¬ chebyshev z < chebyshev 0 := by
  have h : 0 ≤ chebyshev z := (abs_nonneg z.re).trans (le_max_left _ _)
  change ¬ chebyshev z < max |(0 : ℂ).re| |(0 : ℂ).im|
  simpa only [Complex.zero_re, Complex.zero_im, abs_zero, max_self] using not_lt_of_ge h

private noncomputable def firstBlock : Block fineStart.state active (-1) 0 :=
  exactBlock fineStart.state (by decide) rfl

private noncomputable def secondBlock : Block fineNext.state active (-1) 0 :=
  exactBlock fineNext.state (by decide) rfl

private noncomputable def twoBlocks (remaining : ℕ) :
    Trace table (-1) 0 (remaining + 2) (initial table (by decide) rfl) fineLast := by
  refine .snoc (m := fineNext) (.snoc (m := fineStart) (.snoc (.nil _) ?_) ?_) ?_
  · exact Transition.fallback rejected rfl rfl rfl (stageValid 2)
      (.inr (.inr (by norm_num [rejected, table, chebyshev]))) (by change 0 < remaining + 2; omega) rfl
  · refine Transition.accepted active firstBlock (by decide) rfl rfl
      (by change 1 ≤ remaining + 2; omega)
      (stageValid 1) (stageValid 1) rfl false ?_ rfl (fun _ => by decide) rfl
    simp only [Bool.false_eq_true, false_iff]
    exact fun h => h.elim (noMagnitudeRebase _) (by decide)
  · refine Transition.accepted active secondBlock (by decide) rfl rfl
      (by change 2 ≤ remaining + 2; omega)
      (stageValid 1) (stageValid 1) rfl false ?_ rfl (fun _ => by decide) rfl
    simp only [Bool.false_eq_true, false_iff]
    exact fun h => h.elim (noMagnitudeRebase _) (by decide)

private noncomputable def multiTrace :
    Trace table (-1) 0 3 (initial table (by decide) rfl) scalarStart :=
  .snoc (twoBlocks 1) (Transition.fallback lastRejected rfl rfl rfl (stageValid 1)
    (.inr (.inr (by norm_num [lastRejected, table, chebyshev]))) (by decide) rfl)

-- When LA uses the whole budget, no scalar comparison is needed.
example (a : Arithmetic) :
    ((run a 0 0 fineLast.state).observed.1, (run a 0 0 fineLast.state).observed.2.isSome) =
      ((direct (-1) 2 0).1, (direct (-1) 2 0).2.isSome) := by
  have safe : Escape.TraceSafe (-1) (twoBlocks 0) := by
    refine ⟨⟨⟨trivial, ?_⟩, ?_⟩, ?_⟩
    · intro n hlo hhi
      change 0 < n at hlo
      change n ≤ 0 at hhi
      omega
    · intro n hlo hhi
      change 0 < n at hlo
      change n ≤ 1 at hhi
      obtain rfl : n = 1 := by omega
      norm_num [orbit, Complex.normSq_apply]
    · intro n hlo hhi
      change 1 < n at hlo
      change n ≤ 2 at hhi
      obtain rfl : n = 2 := by omega
      norm_num [orbit, Complex.normSq_apply]
  exact Escape.render_count_agrees rfl (by decide) safe (.done fineLast.state)

example (c : ℂ) : (initial table (by decide) rfl).state.value = orbit c 0 :=
  initial_exact table (by decide) rfl c

private noncomputable def allStagesRejected : Table longer :=
  { table with stageThreshold := fun _ => 0 }

private noncomputable def afterStageRejection (level : ℕ) : Location allStagesRejected :=
  ⟨level, 0, startLong, rfl⟩

-- Both stage gates reject on equality and hand off the exact origin.
private noncomputable def zeroTrace :
    Trace allStagesRejected (-1) 0 3 (initial allStagesRejected (by decide) rfl)
      (afterStageRejection 0) := by
  have h : (0 : ℝ) ≤ chebyshev (0 : ℂ) :=
    (abs_nonneg _).trans (le_max_left _ _)
  exact .snoc (m := afterStageRejection 1) (.snoc (.nil _)
      (.skipStage rfl rfl h rfl)) (.skipStage rfl rfl h rfl)

example (c : ℂ) : zeroTrace.bound c (fun _ => 0) 0 = 0 := rfl

example : multiTrace.bound (-1) (fun _ => 0) 0 = 0 := by
  norm_num [multiTrace, twoBlocks, Trace.bound, Transition.bound, Block.bound, Block.endpointError,
    Block.intermediateBound, spanBudget, blockBound, table, firstBlock, secondBlock, exactBlock,
    active, Row.length]

example : norm1 (scalarStart.state.value - orbit (-1) scalarStart.state.iteration) ≤
    multiTrace.bound (-1) (fun _ => 0) 0 := by
  apply multiTrace.handoff_le (by decide) rfl
  intro r
  change norm1 ((exactPrefix (-1) 3).residual (-1) r) ≤ 0
  rw [exactResidual (-1) 3 r, norm1_zero]

#print axioms ScalarRebase.run_exact
#print axioms ScalarRebase.Prefix.residual_le_of_conversion
#print axioms ScalarRebase.ErrorBudget.run_le
#print axioms ScalarRebase.Result.sampleError_le
#print axioms LAv2Handoff.coefficients_composite
#print axioms LAv2Handoff.blockBound_le
#print axioms LAv2Handoff.Trace.handoff_le
#print axioms LAv2Handoff.Trace.render_le
#print axioms LAv2Handoff.Trace.render_sample_le

end FractalSharkProofs.ReferenceOrbit
