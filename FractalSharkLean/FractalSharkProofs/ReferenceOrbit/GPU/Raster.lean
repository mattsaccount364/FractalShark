module

public import FractalSharkProofs.ReferenceOrbit.ATEscape
public import FractalSharkProofs.ReferenceOrbit.CpuPixelOffset
public import FractalSharkProofs.ReferenceOrbit.GPU.Trace
import Mathlib.Tactic.Linarith

/-! The published reference prefix provides a residual budget for LA v2.
    A raster certificate also needs the executed AT and LA decisions, scalar
    bailout margins, and the readback location of each count. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Raster

open ScalarRebase

noncomputable def outputPrefix (working : ℂ) (grids : ℕ → OutputGrid) (exit : Trace.Exit) : Prefix :=
  ⟨exit.published, fun n => renderedOrbit working grids n, rfl⟩

theorem outputPrefix_sample (target working : ℂ) (grids : ℕ → OutputGrid) (exit : Trace.Exit)
    (n : Fin (exit.published + 1)) :
    norm1 ((outputPrefix working grids exit).sample n - orbit target n) ≤
      referenceBudget target working grids n :=
  (Trace.published_at target working grids exit (List.mem_range.mpr n.isLt)).2

theorem outputPrefix_residual (anchor working : ℂ) (grids : ℕ → OutputGrid) (exit : Trace.Exit)
    (r : Fin exit.published) {here next hereError nextError stepError parameterError : ℝ}
    {rawHere rawNext : ℂ}
    (hh : norm1 ((outputPrefix working grids exit).sample r.castSucc - rawHere) ≤ hereError)
    (hn : norm1 ((outputPrefix working grids exit).sample r.succ - rawNext) ≤ nextError)
    (hs : norm1 (rawNext - (rawHere ^ 2 + working)) ≤ stepError)
    (hp : norm1 (working - anchor) ≤ parameterError)
    (hm : norm1 ((outputPrefix working grids exit).sample r.castSucc) ≤ here)
    (hb : nextError + stepError + (2 * here + hereError) * hereError + parameterError ≤ next) :
    norm1 ((outputPrefix working grids exit).residual anchor r) ≤ next := by
  apply (delivered_residual hh hn hs hp).trans
  have hnonneg := (norm1_nonneg _).trans hh
  have hmul := mul_le_mul_of_nonneg_right
    (show 2 * norm1 ((outputPrefix working grids exit).sample r.castSucc) + hereError ≤
      2 * here + hereError by linarith only [hm]) hnonneg
  linarith only [hmul, hb]

def index (stride row column : ℕ) : ℕ := row * stride + column

/-- Padding in the output row does not allow two in-range samples to share a slot. -/
theorem index_injective {stride x y x' y' : ℕ} (hx : x < stride) (hx' : x' < stride)
    (h : index stride y x = index stride y' x') : x = x' ∧ y = y' := by
  have hstride : 0 < stride := Nat.zero_lt_of_lt hx
  have hmod := congrArg (· % stride) h
  have hcol : x = x' := by
    simpa [index, Nat.add_mod, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hx'] using hmod
  subst x'
  have hmul : y * stride = y' * stride := Nat.add_right_cancel h
  exact ⟨rfl, Nat.eq_of_mul_eq_mul_right hstride hmul⟩

/-- Conditional correctness for one sample in the CUDA iteration buffer.
    The terminal count must come from the modeled scalar tail. -/
theorem stored_count_agrees {p : Prefix} {table : LAv2Handoff.Table p} {arith : Arithmetic}
    {m : LAv2AT.Model} (a : LAv2AT.Arithmetic m)
    (enabled : Bool) (limit : ℕ) (fallback : ℂ) (threshold radius : ℝ)
    (h : 0 < p.last) (halign : table.boundary table.levels 0 = some ⟨0, h⟩)
    {t : LAv2Handoff.Location table}
    (trace : LAv2Handoff.Trace table m.anchor m.offset limit
      (LAv2AT.seed table h halign
        (LAv2AT.initializePixel a.step a.measure a.decode enabled m.length limit m.offset
          fallback threshold radius)) t)
    (referenceBudget : Fin p.last → ℝ)
    (href : ∀ r, norm1 (p.residual m.anchor r) ≤ referenceBudget r)
    (hat : ATEscape.InitialMargins a enabled limit threshold radius)
    (hla : Escape.TraceMargins m.target referenceBudget
      (a.initialBound enabled limit fallback threshold radius) trace)
    (hremaining : t.state.iteration ≤ limit)
    (htail : Escape.Tail arith m.offset m.target (limit - t.state.iteration) t.state)
    (readback : ℕ → ℕ) (stride row column : ℕ)
    (hstore : readback (index stride row column) =
      (ScalarRebase.run arith m.offset (limit - t.state.iteration) t.state).observed.1) :
    readback (index stride row column) = (direct m.target limit 0).1 := by
  have hstart := a.initialBound_le enabled limit fallback threshold radius
  have hstart' :
      norm1 ((LAv2AT.seed table h halign
        (LAv2AT.initializePixel a.step a.measure a.decode enabled m.length limit m.offset
          fallback threshold radius)).state.value -
        orbit m.target (LAv2AT.initializePixel a.step a.measure a.decode enabled m.length limit
          m.offset fallback threshold radius).iterations) ≤
      a.initialBound enabled limit fallback threshold radius := by
    change norm1 (p.sample 0 +
      (LAv2AT.initializePixel a.step a.measure a.decode enabled m.length limit m.offset
        fallback threshold radius).delta - orbit m.target _) ≤ _
    simpa only [p.origin, zero_add] using hstart
  rw [hstore]
  exact congrArg (fun result : ℕ × Bool => result.1) (ATEscape.count_agrees (trace := trace)
    (ATEscape.initial_safe a enabled limit fallback threshold radius hat)
    hremaining (Escape.TraceMargins.safe referenceBudget href hstart' hla) htail)

/-- If both precisions certify the same exact pixel and limit, their stored
    iteration counts coincide even if the accepted skips differ. -/
theorem precisions_agree (c : ℂ) (limit narrow wide : ℕ)
    (hn : narrow = (direct c limit 0).1) (hw : wide = (direct c limit 0).1) :
    narrow = wide := hn.trans hw.symm

/-- Apply the per-sample certificate at every top-down viewport coordinate. -/
theorem viewport_counts (v : Viewport) (stride limit : ℕ) (readback : ℕ → ℕ)
    (certify : ∀ x : Fin v.columns, ∀ y : Fin v.rows,
      readback (index stride y x) = (direct (CpuPixelOffset.screenSample v x y) limit 0).1) :
    (fun x : Fin v.columns => fun y : Fin v.rows => readback (index stride y x)) =
      fun (x : Fin v.columns) (y : Fin v.rows) =>
        (direct (CpuPixelOffset.screenSample v x y) limit 0).1 :=
  funext fun x => funext (certify x)

end FractalSharkProofs.ReferenceOrbit.GPU.Raster
