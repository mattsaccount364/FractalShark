module
public import FractalSharkProofs.ReferenceOrbit.LAv3Online
public import FractalSharkProofs.ReferenceOrbit.QuadraticBound
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.NativePipeline
open LAv2Acceptance LAv2Handoff LAv2Table ScalarRebase GPU.Dispatch GPU.WholeOrbit
open ScalarScreen FastTail
noncomputable section

/-- Method 1 uses a strict comparison against the previous running minimum.
The implication is local to identical prefixes. A cut restarts that minimum. -/
def detect (m x t : ℝ) := x < m*t

theorem detector (m x : ℝ) (hm : 0 ≤ m) :
    (detect m x (1/64) → detect m x (1/4)) ∧
    (detect m x (1/32) → detect m x (1/8)) := by
  unfold detect
  constructor <;> intro h <;> linarith

theorem strict_change :
    ¬ detect 1 (1/16) (1/64) ∧ detect 1 (1/16) (1/4) ∧
    detect 1 (1/16) (1/8) ∧ ¬ detect 1 (1/16) (1/32) := by
  norm_num [detect]

/-- Window selection must be bounded by the remaining raw samples.
This includes the partial last window. -/
theorem clipping {i last period : ℕ} (live : i < last) (pos : 0 < period) :
    let next := i+min period (last-i)
    i < next ∧ next ≤ last ∧ last-next < last-i := by
  dsimp
  omega

/-- A padded stage has one readable terminal sample after its final row.
The following descriptor starts after that sentinel. -/
theorem address {last : ℕ} (p : Partition last) (base j : ℕ) (live : j < p.count) :
    let width := p.cut (j+1)-p.cut j
    0 < width ∧ p.cut j+width = p.cut (j+1) ∧ p.cut (j+1) ≤ last ∧
    base+j < base+p.count ∧ base+j+1 < base+(p.count+1) := by
  have h := p.adjacent j live
  have s := p.at_le_last (j := j+1) live
  dsimp
  omega

/-- Repeated extensions of the origin row can only tighten the offset gate. -/
inductive Origin : Thresholds → Thresholds → Prop
  | same (t) : Origin t t
  | merge {first left} (h : Origin first left) (right a z ps cs) :
      Origin first (left.composite right a z ps cs)

theorem monotone_origin {first last : Thresholds} (h : Origin first last) :
    last.offset ≤ first.offset := by
  induction h with
  | same => exact le_rfl
  | merge _ _ _ _ _ _ ih => exact (Thresholds.composite_offset_le _ _ _ _ _ _).trans ih

variable {p : Prefix}
def emitted (r : Pipeline.Recipe p) : Prop :=
  ∀ k, k+1 < r.height → ∃ first last : Thresholds,
    first.offset = (r.payload (k+1) 0).offsetThreshold ∧
    last.offset = (r.payload (k+2) 0).offsetThreshold ∧ Origin first last

/-- Discharge the discrepancy between the recursive recipe gate and the
first row stored by LAReference::GenerateApproximationData. -/
theorem actual_gate (r : Pipeline.Recipe p) (h : emitted r) (k : ℕ) (hk : k < r.height) :
    r.gate (k+1) = (r.payload (k+1) 0).offsetThreshold := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨a,b,ha,hb,link⟩ := h k hk
    rw [Pipeline.Recipe.gate, ih (by omega),← ha,← hb,min_eq_right (monotone_origin link)]

theorem actual_domain (r : Pipeline.Recipe p) (h : emitted r) (k j : ℕ) (hk : k < r.height)
    (dc : ℂ) (hs : chebyshev dc < (r.payload (k+1) 0).offsetThreshold)
    (hr : chebyshev dc < (r.payload (k+1) j).offsetThreshold) :
    chebyshev dc < min (r.table.stageThreshold (k+1)) (r.entry (k+1) j).offsetThreshold := by
  apply lt_min
  · change chebyshev dc < r.gate (k+1)
    rwa [actual_gate r h k hk]
  · exact hr

/-- From the guarded online initializer to the actual generated raster write.
Numerical guard margins and device instruction allowances are explicit inputs. -/
theorem rendered {m : LAv2AT.Model} (d : Device m.anchor) (n : ℕ)
    (r : Pipeline.Recipe (delivered d n)) (live : 0 < (delivered d n).last)
    (atOp : LAv2AT.Arithmetic m) (enabled : Bool) (limit : ℕ) (threshold radius : ℝ)
    (hat : ATEscape.InitialMargins atOp enabled limit threshold radius)
    (op : Pipeline.Ops) {arith : Arithmetic}
    (b : ErrorBudget (p := delivered d n) arith m.anchor m.offset)
    (w : Inputs (delivered d n) arith m.offset)
    (same : ℂ → ℂ → Bool) (sound : ∀ a b, same a b = true → a=b)
    (memory : ℕ → ℕ) (stride row col : ℕ) :
    let seed := Online.startPixel atOp.step atOp.measure atOp.decode enabled m.length limit
      m.offset 0 threshold radius same
    ∃ ok : seed.iterations ≤ limit,
      let tr := Pipeline.traverse r m.anchor m.offset limit live op seed ok
      let start := atOp.initialBound enabled limit 0 threshold radius
      let s := tr.1.state
      Escape.TraceMargins m.target (fun _ => 0) start tr.2.val →
      Guards b m.target (limit-s.iteration) s (tr.2.val.bound m.target (fun _ => 0) start) →
      memory (GPU.Raster.index stride row col) =
        (loop (policy w) (limit-s.iteration) s).observed.1 →
      memory (GPU.Raster.index stride row col) = (direct m.target limit 0).1 := by
  rw [Online.initialize_eq _ _ _ _ _ _ _ _ _ _ _ sound]
  exact ⟨LAv2AT.initialize_iterations_le _ _ _ _ _ _ _ _ _ _,
    generated_pixel d n r live atOp enabled limit threshold radius hat op b w memory stride row col⟩

end
end FractalSharkProofs.ReferenceOrbit.LAv3.NativePipeline
