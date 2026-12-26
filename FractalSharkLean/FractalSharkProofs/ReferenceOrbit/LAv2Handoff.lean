module

public import FractalSharkProofs.ReferenceOrbit.ScalarRebase
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! LA v2 block enclosures and their composition along a CPU handoff trace. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Handoff

open ScalarRebase

def chebyshev (z : ℂ) : ℝ := max |z.re| |z.im|

theorem norm1_le_twice_chebyshev (z : ℂ) : norm1 z ≤ 2 * chebyshev z := by
  unfold norm1 chebyshev
  linarith only [le_max_left |z.re| |z.im|, le_max_right |z.re| |z.im|]

def prepare (ref delta : ℂ) : ℂ := delta * (2 * ref + delta)

structure Coefficients where
  zCoeff : ℂ
  cCoeff : ℂ

def Coefficients.evaluate (a : Coefficients) (prepared offset : ℂ) : ℂ :=
  prepared * a.zCoeff + offset * a.cCoeff

/-- Stage 0 starts with one nonlinear update, then extends the linear tail. -/
def coefficients (sample : ℕ → ℂ) : ℕ → Coefficients
  | 0 => ⟨1, 1⟩
  | k + 1 =>
    let a := coefficients sample k
    let m := 2 * sample (k + 1)
    ⟨m * a.zCoeff, m * a.cCoeff + 1⟩

def Coefficients.composite (left : Coefficients) (junction : ℂ) (right : Coefficients) :
    Coefficients :=
  ⟨2 * junction * left.zCoeff * right.zCoeff,
    2 * junction * left.cCoeff * right.zCoeff + right.cCoeff⟩

/-- The exact Composite formula concatenates two linear tails and linearizes
the junction. Only Prepare at the first input retains its square. -/
theorem coefficients_composite (sample : ℕ → ℂ) (left right : ℕ) :
    coefficients sample (left + 1 + right) =
      (coefficients sample left).composite (sample (left + 1))
        (coefficients (fun k => sample (left + 1 + k)) right) := by
  induction right with
  | zero =>
    simp only [coefficients, Coefficients.composite, Coefficients.mk.injEq]
    constructor <;> ring
  | succ right ih =>
    rw [Nat.add_succ, coefficients, ih, coefficients]
    simp only [Coefficients.composite, Coefficients.mk.injEq, Nat.add_succ]
    constructor <;> ring

def linearDelta (sample : ℕ → ℂ) (delta offset : ℂ) (tail : ℕ) : ℂ :=
  (coefficients sample tail).evaluate (prepare (sample 0) delta) offset

theorem linearDelta_succ (sample : ℕ → ℂ) (delta offset : ℂ) (k : ℕ) :
    linearDelta sample delta offset (k + 1) =
      2 * sample (k + 1) * linearDelta sample delta offset k + offset := by
  unfold linearDelta Coefficients.evaluate
  simp only [coefficients]
  ring

def idealValue (sample : ℕ → ℂ) (delta offset : ℂ) : ℕ → ℂ
  | 0 => sample 0 + delta
  | k + 1 => sample (k + 1) + linearDelta sample delta offset k

def referenceResidual (sample : ℕ → ℂ) (anchor : ℂ) (k : ℕ) : ℂ :=
  sample (k + 1) - (sample k ^ 2 + anchor)

theorem first_residual (sample : ℕ → ℂ) (anchor delta offset : ℂ) :
    idealValue sample delta offset 1 -
      (idealValue sample delta offset 0 ^ 2 + (anchor + offset)) =
        referenceResidual sample anchor 0 := by
  simp only [idealValue, referenceResidual, linearDelta, coefficients, Coefficients.evaluate,
    prepare]
  ring

theorem tail_residual (sample : ℕ → ℂ) (anchor delta offset : ℂ) (k : ℕ) :
    idealValue sample delta offset (k + 2) -
      (idealValue sample delta offset (k + 1) ^ 2 + (anchor + offset)) =
        referenceResidual sample anchor (k + 1) - linearDelta sample delta offset k ^ 2 := by
  simp only [idealValue, linearDelta_succ, referenceResidual]
  ring

/-- The two domain gates bound the two inputs of the linear map. Using
separate terms retains a valid cap even when the contributions cancel. -/
noncomputable def deltaCap (sample : ℕ → ℂ) (preparedCap offsetCap : ℝ) (k : ℕ) : ℝ :=
  norm1 (coefficients sample k).zCoeff * preparedCap +
    norm1 (coefficients sample k).cCoeff * offsetCap

theorem linearDelta_le (sample : ℕ → ℂ) (delta offset : ℂ) (k : ℕ)
    {preparedCap offsetCap : ℝ}
    (hp : norm1 (prepare (sample 0) delta) ≤ preparedCap) (hc : norm1 offset ≤ offsetCap) :
    norm1 (linearDelta sample delta offset k) ≤ deltaCap sample preparedCap offsetCap k := by
  unfold linearDelta Coefficients.evaluate deltaCap
  refine (norm1_add_le _ _).trans (add_le_add ?_ ?_)
  · simpa only [mul_comm] using
      (norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_right hp (norm1_nonneg
        (coefficients sample k).zCoeff))
  · simpa only [mul_comm] using
      (norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_right hc (norm1_nonneg
        (coefficients sample k).cCoeff))

/-- Propagate a local omission allowance from any exact state. The first
update retains its square, so its omission allowance can be zero. -/
theorem idealStep_error_le (sample : ℕ → ℂ) (anchor delta offset target exact : ℂ) (k : ℕ)
    {incoming referenceError omitted : ℝ}
    (hin : norm1 (idealValue sample delta offset k - exact) ≤ incoming)
    (href : norm1 (referenceResidual sample anchor k) ≤ referenceError)
    (homit : (match k with
      | 0 => 0
      | j + 1 => norm1 (linearDelta sample delta offset j) ^ 2) ≤ omitted) :
    norm1 (idealValue sample delta offset (k + 1) - (exact ^ 2 + target)) ≤
      (2 * norm1 (idealValue sample delta offset k) + incoming) * incoming +
        norm1 (anchor + offset - target) + (referenceError + omitted) := by
  refine propagate_error target (anchor + offset) _ _ exact incoming _ hin ?_
  cases k with
  | zero =>
    rw [first_residual]
    linarith only [href, homit]
  | succ j =>
    rw [tail_residual]
    have hsquare : norm1 (-(linearDelta sample delta offset j ^ 2)) ≤ omitted := by
      simp only [norm1, Complex.neg_re, Complex.neg_im, abs_neg]
      change norm1 (linearDelta sample delta offset j ^ 2) ≤ omitted
      rw [pow_two]
      exact (norm1_mul_le _ _).trans (by simpa only [pow_two] using homit)
    exact (norm1_add_le _ _).trans (add_le_add href hsquare)

noncomputable def blockBound (sample : ℕ → ℂ) (anchor delta offset c : ℂ)
    (referenceBudget : ℕ → ℝ) (preparedCap offsetCap incoming : ℝ) : ℕ → ℝ
  | 0 => incoming
  | k + 1 =>
    let b := blockBound sample anchor delta offset c referenceBudget preparedCap offsetCap incoming k
    let omitted := match k with
      | 0 => 0
      | j + 1 => deltaCap sample preparedCap offsetCap j ^ 2
    (2 * norm1 (idealValue sample delta offset k) + b) * b +
      norm1 (anchor + offset - c) + (referenceBudget k + omitted)

theorem blockBound_le (sample : ℕ → ℂ) (anchor delta offset c : ℂ)
    (referenceBudget : ℕ → ℝ) (start length : ℕ) {preparedCap offsetCap incoming : ℝ}
    (hreference : ∀ k, k < length →
      norm1 (referenceResidual sample anchor k) ≤ referenceBudget k)
    (hp : norm1 (prepare (sample 0) delta) ≤ preparedCap) (hc : norm1 offset ≤ offsetCap)
    (hstart : norm1 (idealValue sample delta offset 0 - orbit c start) ≤ incoming) :
    norm1 (idealValue sample delta offset length - orbit c (start + length)) ≤
      blockBound sample anchor delta offset c referenceBudget preparedCap offsetCap incoming length := by
  induction length with
  | zero => exact hstart
  | succ k ih =>
    have hprev := ih (fun j hj => hreference j (Nat.lt_succ_of_lt hj))
    rw [show start + (k + 1) = start + k + 1 by omega, orbit]
    simp only [blockBound]
    refine idealStep_error_le sample anchor delta offset c _ k hprev (hreference k (by omega)) ?_
    cases k with
    | zero => exact le_rfl
    | succ j =>
      exact pow_le_pow_left₀ (norm1_nonneg _) (linearDelta_le sample delta offset j hp hc) 2

/-- The stored coefficients and the two evaluation operations are rounded
independently of the omitted-square bound. -/
theorem evaluatedDelta_le (ideal stored : Coefficients) (input actualInput offset output : ℂ)
    {preparation zCoeffError cCoeffError evaluation : ℝ}
    (hp : norm1 (actualInput - input) ≤ preparation)
    (hz : norm1 (stored.zCoeff - ideal.zCoeff) ≤ zCoeffError)
    (hc : norm1 (stored.cCoeff - ideal.cCoeff) ≤ cCoeffError)
    (he : norm1 (output - stored.evaluate actualInput offset) ≤ evaluation) :
    norm1 (output - ideal.evaluate input offset) ≤
      evaluation + norm1 stored.zCoeff * preparation +
        norm1 input * zCoeffError + norm1 offset * cCoeffError := by
  have hid : output - ideal.evaluate input offset =
      ((output - stored.evaluate actualInput offset) + stored.zCoeff * (actualInput - input)) +
        input * (stored.zCoeff - ideal.zCoeff) + offset * (stored.cCoeff - ideal.cCoeff) := by
    unfold Coefficients.evaluate
    ring
  rw [hid]
  refine (norm1_add_le _ _).trans (add_le_add ((norm1_add_le _ _).trans (add_le_add
    ((norm1_add_le _ _).trans (add_le_add he ?_)) ?_)) ?_)
  · exact (norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hp (norm1_nonneg _))
  · exact (norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hz (norm1_nonneg _))
  · exact (norm1_mul_le _ _).trans (mul_le_mul_of_nonneg_left hc (norm1_nonneg _))


/-- The table contract places the block at its raw reference boundary and
accounts for the length recorded by StepLength. -/
structure Row where
  tail : ℕ
  stored : Coefficients
  preparedThreshold : ℝ
  offsetThreshold : ℝ
  nextStageIndex : ℕ

def Row.length (row : Row) : ℕ := row.tail + 1

noncomputable def spanSample (p : Prefix) (r : Fin p.last) (k : ℕ) : ℂ :=
  if h : r.val + k ≤ p.last then p.sample ⟨r.val + k, by omega⟩ else 0

private theorem spanSample_zero (p : Prefix) (r : Fin p.last) :
    spanSample p r 0 = p.sample r.castSucc := by
  unfold spanSample
  split
  · rfl
  · have hr := r.isLt
    omega

private theorem spanSample_residual (p : Prefix) (r : Fin p.last) (anchor : ℂ)
    (k : ℕ) (h : r.val + (k + 1) ≤ p.last) :
    referenceResidual (spanSample p r) anchor k =
      p.residual anchor ⟨r.val + k, by omega⟩ := by
  unfold referenceResidual spanSample Prefix.residual
  split <;> split
  · simp only [Nat.add_succ]
    rfl
  all_goals omega

def exactPrepared {p : Prefix} (s : State p) : ℂ :=
  prepare (p.sample s.cursor.castSucc) s.delta

/-- Observed HDR values and their local contracts at an accepted CPU entry.
The reconstruction is used as the new displacement only if LA rebases. -/
structure Block {p : Prefix} (s : State p) (row : Row) (anchor offset : ℂ) where
  fits : s.cursor.val + row.length ≤ p.last
  prepared : ℂ
  output : ℂ
  reconstructed : ℂ
  preparationError : ℝ
  zCoeffError : ℝ
  cCoeffError : ℝ
  evaluationError : ℝ
  reconstructionError : ℝ
  preparation_le : norm1 (prepared - exactPrepared s) ≤ preparationError
  zCoeff_le : norm1 (row.stored.zCoeff -
    (coefficients (spanSample p s.cursor) row.tail).zCoeff) ≤ zCoeffError
  cCoeff_le : norm1 (row.stored.cCoeff -
    (coefficients (spanSample p s.cursor) row.tail).cCoeff) ≤ cCoeffError
  evaluation_le : norm1 (output - row.stored.evaluate prepared offset) ≤ evaluationError
  reconstruction_le : norm1 (reconstructed -
    (spanSample p s.cursor row.length + output)) ≤ reconstructionError
  prepared_lt : chebyshev prepared < row.preparedThreshold

theorem Block.prepared_le_of_lt {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) {threshold : ℝ} (hgate : chebyshev b.prepared < threshold) :
    norm1 (prepare (spanSample p s.cursor 0) s.delta) ≤
      2 * threshold + b.preparationError := by
  rw [spanSample_zero, ← exactPrepared]
  have h := norm1_add_le b.prepared (-(b.prepared - exactPrepared s))
  rw [show b.prepared + -(b.prepared - exactPrepared s) = exactPrepared s by ring] at h
  simp only [norm1, Complex.neg_re, Complex.neg_im, abs_neg] at h
  have hg := (norm1_le_twice_chebyshev b.prepared).trans (by linarith only [hgate] :
    2 * chebyshev b.prepared ≤ 2 * threshold)
  exact h.trans (add_le_add hg b.preparation_le)

theorem Block.prepared_le {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) :
    norm1 (prepare (spanSample p s.cursor 0) s.delta) ≤
      2 * row.preparedThreshold + b.preparationError :=
  b.prepared_le_of_lt b.prepared_lt

noncomputable def Block.endpointError {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) : ℝ :=
  b.evaluationError + norm1 row.stored.zCoeff * b.preparationError +
    norm1 (exactPrepared s) * b.zCoeffError + norm1 offset * b.cCoeffError

noncomputable def Block.cappedEndpointError {p : Prefix} {s : State p} {row : Row}
    {anchor offset : ℂ} (b : Block s row anchor offset) (preparedCap offsetCap : ℝ) : ℝ :=
  b.evaluationError + norm1 row.stored.zCoeff * b.preparationError +
    preparedCap * b.zCoeffError + offsetCap * b.cCoeffError

theorem Block.endpointError_le_of_caps {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) {preparedCap offsetCap : ℝ}
    (hp : norm1 (prepare (spanSample p s.cursor 0) s.delta) ≤ preparedCap)
    (hc : norm1 offset ≤ offsetCap) :
    b.endpointError ≤ b.cappedEndpointError preparedCap offsetCap := by
  rw [spanSample_zero, ← exactPrepared] at hp
  have hz := (norm1_nonneg _).trans b.zCoeff_le
  have hparam := (norm1_nonneg _).trans b.cCoeff_le
  unfold Block.endpointError Block.cappedEndpointError
  exact add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_right hp hz))
    (mul_le_mul_of_nonneg_right hc hparam)

def spanBudget {p : Prefix} (r : Fin p.last) (referenceBudget : Fin p.last → ℝ)
    (k : ℕ) : ℝ :=
  if h : r.val + k < p.last then referenceBudget ⟨r.val + k, h⟩ else 0

noncomputable def Block.intermediateBound {p : Prefix} {s : State p} {row : Row}
    {anchor offset : ℂ} (b : Block s row anchor offset) (c : ℂ)
    (referenceBudget : Fin p.last → ℝ) (stageThreshold incoming : ℝ) (k : ℕ) : ℝ :=
  blockBound (spanSample p s.cursor) anchor s.delta offset c (spanBudget s.cursor referenceBudget)
    (2 * row.preparedThreshold + b.preparationError) (2 * stageThreshold) incoming k

theorem Block.intermediate_le_of_caps {p : Prefix} {s : State p} {row : Row} {anchor offset c : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    {preparedCap offsetCap incoming : ℝ}
    (hp : norm1 (prepare (spanSample p s.cursor 0) s.delta) ≤ preparedCap)
    (hc : norm1 offset ≤ offsetCap) (hin : norm1 (s.value - orbit c s.iteration) ≤ incoming)
    {k : ℕ} (hk : k ≤ row.length) :
    norm1 (idealValue (spanSample p s.cursor) s.delta offset k - orbit c (s.iteration + k)) ≤
      blockBound (spanSample p s.cursor) anchor s.delta offset c (spanBudget s.cursor referenceBudget)
        preparedCap offsetCap incoming k := by
  have hr (j : ℕ) (hj : j < k) :
      norm1 (referenceResidual (spanSample p s.cursor) anchor j) ≤
        spanBudget s.cursor referenceBudget j := by
    have hfit := b.fits
    have hvalid : s.cursor.val + j < p.last := by omega
    rw [spanSample_residual p s.cursor anchor j (by omega)]
    simpa only [spanBudget, dite_eq_left hvalid] using href ⟨s.cursor.val + j, hvalid⟩
  have hstart : norm1 (idealValue (spanSample p s.cursor) s.delta offset 0 -
      orbit c s.iteration) ≤ incoming := by
    simpa only [idealValue, spanSample_zero, State.value] using hin
  exact blockBound_le _ anchor _ _ c _ s.iteration k hr hp hc hstart

theorem Block.intermediate_le {p : Prefix} {s : State p} {row : Row} {anchor offset c : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    (stageThreshold : ℝ) (hc : chebyshev offset < stageThreshold)
    {incoming : ℝ} (hin : norm1 (s.value - orbit c s.iteration) ≤ incoming)
    {k : ℕ} (hk : k ≤ row.length) :
    norm1 (idealValue (spanSample p s.cursor) s.delta offset k - orbit c (s.iteration + k)) ≤
      b.intermediateBound c referenceBudget stageThreshold incoming k :=
  b.intermediate_le_of_caps referenceBudget href b.prepared_le
    ((norm1_le_twice_chebyshev offset).trans (by linarith only [hc])) hin hk

noncomputable def Block.bound {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) (c : ℂ) (referenceBudget : Fin p.last → ℝ)
    (stageThreshold incoming : ℝ) (reset : Bool) : ℝ :=
  b.intermediateBound c referenceBudget stageThreshold incoming row.length +
    b.endpointError + if reset then b.reconstructionError else 0

noncomputable def Block.commit {p : Prefix} {s : State p} {row : Row} {anchor offset : ℂ}
    (b : Block s row anchor offset) (reset : Bool)
    (hnext : reset = false → s.cursor.val + row.length < p.last) : State p :=
  if h : reset = false then
    ⟨s.iteration + row.length, ⟨s.cursor.val + row.length, hnext h⟩, b.output⟩
  else
    ⟨s.iteration + row.length, ⟨0, Nat.zero_lt_of_lt s.cursor.isLt⟩, b.reconstructed⟩

theorem Block.commit_le_of_intermediate {p : Prefix} {s : State p} {row : Row} {anchor offset c : ℂ}
    (b : Block s row anchor offset)
    (reset : Bool) (hnext : reset = false → s.cursor.val + row.length < p.last)
    {intermediate : ℝ} (hblock : norm1 (idealValue (spanSample p s.cursor) s.delta offset row.length -
      orbit c (s.iteration + row.length)) ≤ intermediate) :
    norm1 ((b.commit reset hnext).value - orbit c (b.commit reset hnext).iteration) ≤
      intermediate + b.endpointError + if reset then b.reconstructionError else 0 := by
  let x := spanSample p s.cursor
  have hout : norm1 (b.output - linearDelta x s.delta offset row.tail) ≤ b.endpointError := by
    simpa only [linearDelta, x, spanSample_zero, exactPrepared, Block.endpointError] using
      evaluatedDelta_le (coefficients x row.tail) row.stored (exactPrepared s)
        b.prepared offset b.output b.preparation_le b.zCoeff_le b.cCoeff_le b.evaluation_le
  let target := orbit c (s.iteration + row.length)
  have hid : x row.length + b.output - target =
      (idealValue x s.delta offset row.length - target) +
        (b.output - linearDelta x s.delta offset row.tail) := by
    simp only [Row.length, idealValue]
    ring
  have hcarried := (norm1_add_le _ _).trans (add_le_add hblock hout)
  rw [← hid] at hcarried
  unfold Block.commit
  split
  · rename_i hn
    have hsample : p.sample (Fin.castSucc ⟨s.cursor.val + row.length, hnext hn⟩) =
        x row.length := by
      unfold x spanSample
      split
      · rfl
      · have h := hnext hn
        omega
    simp only [hn, Bool.false_eq_true, ite_false, add_zero, State.value, hsample]
    exact hcarried
  · rename_i hn
    have hreset : reset = true := by cases reset <;> simp_all
    have hid' : b.reconstructed - target =
        (x row.length + b.output - target) + (b.reconstructed - (x row.length + b.output)) := by
      ring
    change norm1 (p.sample 0 + b.reconstructed - target) ≤ _
    rw [p.origin, zero_add, hid']
    simpa only [hreset, ite_true] using
      (norm1_add_le _ _).trans (add_le_add hcarried b.reconstruction_le)

theorem Block.commit_le {p : Prefix} {s : State p} {row : Row} {anchor offset c : ℂ}
    (b : Block s row anchor offset) (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r)
    (stageThreshold : ℝ) (hc : chebyshev offset < stageThreshold)
    (reset : Bool) (hnext : reset = false → s.cursor.val + row.length < p.last)
    {incoming : ℝ} (hin : norm1 (s.value - orbit c s.iteration) ≤ incoming) :
    norm1 ((b.commit reset hnext).value - orbit c (b.commit reset hnext).iteration) ≤
      b.bound c referenceBudget stageThreshold incoming reset :=
  b.commit_le_of_intermediate reset hnext
    (b.intermediate_le referenceBudget href stageThreshold hc hin (Nat.le_refl row.length))

/-- Levels count from 1 for the finest LA stage; level 0 is the raw orbit.
Boundary metadata is supplied by the table contract. -/
structure Table (p : Prefix) where
  levels : ℕ
  boundary : ℕ → ℕ → Option (Fin p.last)
  raw : ∀ (slot : ℕ) (r : Fin p.last), boundary 0 slot = some r → slot = r.val
  row : ℕ → ℕ → Option Row
  stageThreshold : ℕ → ℝ
  macroCount : ℕ → ℕ
  /-- Observed reduced result of Prepare on this input. Shared by the
  rejection and acceptance branches. -/
  prepared : State p → ℂ

structure Location {p : Prefix} (table : Table p) where
  level : ℕ
  slot : ℕ
  state : State p
  aligned : table.boundary level slot = some state.cursor

theorem Location.rawIndex {p : Prefix} {table : Table p} (s : Location table)
    (h : s.level = 0) : s.slot = s.state.cursor.val := by
  exact table.raw _ _ (h ▸ s.aligned)

/-- With AT inactive, initialization contributes zero error at the origin. -/
def initial {p : Prefix} (table : Table p) (h : 0 < p.last)
    (halign : table.boundary table.levels 0 = some ⟨0, h⟩) : Location table :=
  ⟨table.levels, 0, ⟨0, ⟨0, h⟩, 0⟩, halign⟩

theorem initial_exact {p : Prefix} (table : Table p) (h : 0 < p.last)
    (halign : table.boundary table.levels 0 = some ⟨0, h⟩) (c : ℂ) :
    (initial table h halign).state.value = orbit c 0 := by
  change p.sample 0 + 0 = _
  simp only [p.origin, add_zero, orbit]

/-- Events in an observed traversal. Each location must agree with the table
at its level. Descent preserves the raw boundary even when the local slot
changes. A stage gate rejection keeps the same local slot as AdvancePixel. -/
inductive Transition {p : Prefix} (table : Table p) (anchor offset : ℂ) (limit : ℕ) :
    Location table → Location table → Type
  | skipStage {s t : Location table}
      (down : s.level = t.level + 1) (sameSlot : t.slot = s.slot)
      (invalid : table.stageThreshold s.level ≤ chebyshev offset)
      (sameState : t.state = s.state) : Transition table anchor offset limit s t
  | fallback {s t : Location table} (row : Row)
      (down : s.level = t.level + 1) (lookup : table.row s.level s.slot = some row)
      (nextSlot : t.slot = row.nextStageIndex)
      (stageValid : chebyshev offset < table.stageThreshold s.level)
      (unusable : limit < s.state.iteration + row.length ∨
        row.offsetThreshold ≤ chebyshev offset ∨
        row.preparedThreshold ≤ chebyshev (table.prepared s.state) ∨
        ∃ trial : Block s.state row anchor offset,
          trial.prepared = table.prepared s.state ∧ 4 ≤ Complex.normSq trial.reconstructed)
      (remaining : s.state.iteration < limit)
      (sameState : t.state = s.state) : Transition table anchor offset limit s t
  | accepted {s t : Location table} (row : Row)
      (entry : Block s.state row anchor offset)
      (inLA : 0 < s.level) (sameLevel : t.level = s.level)
      (lookup : table.row s.level s.slot = some row)
      (withinBudget : s.state.iteration + row.length ≤ limit)
      (stageValid : chebyshev offset < table.stageThreshold s.level)
      (rowValid : chebyshev offset < row.offsetThreshold)
      (prepared : entry.prepared = table.prepared s.state)
      (reset : Bool)
      (resetWhen : reset = true ↔ chebyshev entry.reconstructed < chebyshev entry.output ∨
        table.macroCount s.level ≤ s.slot + 1)
      (nextSlot : t.slot = if reset then 0 else s.slot + 1)
      (readable : reset = false → s.state.cursor.val + row.length < p.last)
      (commit : t.state = entry.commit reset readable) : Transition table anchor offset limit s t

noncomputable def Transition.bound {p : Prefix} {table : Table p} {anchor offset : ℂ} {limit : ℕ}
    {s t : Location table} (step : Transition table anchor offset limit s t) (c : ℂ)
    (referenceBudget : Fin p.last → ℝ) (incoming : ℝ) : ℝ :=
  match step with
  | .skipStage .. | .fallback .. => incoming
  | .accepted row entry _ _ _ _ _ _ _ reset _ _ _ _ =>
    entry.bound c referenceBudget (min (table.stageThreshold s.level) row.offsetThreshold) incoming reset

theorem Transition.bound_le {p : Prefix} {table : Table p} {anchor offset c : ℂ} {limit : ℕ}
    {s t : Location table} (step : Transition table anchor offset limit s t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r) {incoming : ℝ}
    (hin : norm1 (s.state.value - orbit c s.state.iteration) ≤ incoming) :
    norm1 (t.state.value - orbit c t.state.iteration) ≤ step.bound c referenceBudget incoming := by
  cases step with
  | skipStage _ _ _ heq => simpa only [heq, Transition.bound] using hin
  | fallback _ _ _ _ _ _ _ heq => simpa only [heq, Transition.bound] using hin
  | accepted _ entry _ _ _ _ hg ho _ reset _ _ hr heq =>
    simpa only [heq, Transition.bound] using
      entry.commit_le referenceBudget href _ (lt_min hg ho) reset hr hin

/-- A finite sequence of LA actions ending at a specified location. -/
inductive Trace {p : Prefix} (table : Table p) (anchor offset : ℂ) (limit : ℕ) :
    Location table → Location table → Type
  | nil (s : Location table) : Trace table anchor offset limit s s
  | snoc {s m t : Location table} (previous : Trace table anchor offset limit s m)
      (step : Transition table anchor offset limit m t) : Trace table anchor offset limit s t

noncomputable def Trace.bound {p : Prefix} {table : Table p} {anchor offset : ℂ} {limit : ℕ}
    {s t : Location table} (trace : Trace table anchor offset limit s t) (c : ℂ)
    (referenceBudget : Fin p.last → ℝ) (incoming : ℝ) : ℝ :=
  match trace with
  | .nil _ => incoming
  | .snoc previous step => step.bound c referenceBudget (previous.bound c referenceBudget incoming)

theorem Trace.bound_le {p : Prefix} {table : Table p} {anchor offset c : ℂ} {limit : ℕ}
    {s t : Location table} (trace : Trace table anchor offset limit s t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r) {incoming : ℝ}
    (hin : norm1 (s.state.value - orbit c s.state.iteration) ≤ incoming) :
    norm1 (t.state.value - orbit c t.state.iteration) ≤ trace.bound c referenceBudget incoming := by
  induction trace with
  | nil => exact hin
  | snoc _ step ih => exact step.bound_le referenceBudget href ih

theorem Trace.handoff_le {p : Prefix} {table : Table p} {anchor offset c : ℂ} {limit : ℕ}
    (h : 0 < p.last) (halign : table.boundary table.levels 0 = some ⟨0, h⟩) {t : Location table}
    (trace : Trace table anchor offset limit (initial table h halign) t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual anchor r) ≤ referenceBudget r) :
    norm1 (t.state.value - orbit c t.state.iteration) ≤ trace.bound c referenceBudget 0 := by
  apply trace.bound_le referenceBudget href
  rw [initial_exact table h halign c]
  simp only [initial, sub_self, norm1_zero, le_refl]

/-- Use the computed handoff enclosure as the initial scalar allowance. -/
theorem Trace.render_le {p : Prefix} {table : Table p} {arith : Arithmetic}
    {anchor offset c : ℂ} {limit : ℕ}
    (h : 0 < p.last) (halign : table.boundary table.levels 0 = some ⟨0, h⟩) {t : Location table}
    (trace : Trace table anchor offset limit (initial table h halign) t)
    (hscalar : t.level = 0)
    (budget : ErrorBudget (p := p) arith anchor offset) :
    t.slot = t.state.cursor.val ∧
      (run arith offset (limit - t.state.iteration) t.state).error c ≤
      budget.runBound c (limit - t.state.iteration) t.state (trace.bound c budget.reference 0) :=
  ⟨t.rawIndex hscalar,
    budget.run_le _ _ _ (trace.handoff_le h halign budget.reference budget.reference_le)⟩

/-- Judge the combined LA and scalar orbit-state bound in antialiased sample units. -/
theorem Trace.render_sample_le {p : Prefix} {table : Table p} {arith : Arithmetic}
    {anchor offset c : ℂ} {limit : ℕ}
    (h : 0 < p.last) (halign : table.boundary table.levels 0 = some ⟨0, h⟩) {t : Location table}
    (trace : Trace table anchor offset limit (initial table h halign) t)
    (hscalar : t.level = 0) (budget : ErrorBudget (p := p) arith anchor offset)
    (v : Viewport) (fraction : ℝ)
    (hbudget : budget.runBound c (limit - t.state.iteration) t.state
      (trace.bound c budget.reference 0) ≤ v.sampleBudget fraction) :
    (run arith offset (limit - t.state.iteration) t.state).sampleError c v ≤ fraction :=
  Result.sampleError_le c v _ ((trace.render_le h halign hscalar budget).2.trans hbudget)

end FractalSharkProofs.ReferenceOrbit.LAv2Handoff
