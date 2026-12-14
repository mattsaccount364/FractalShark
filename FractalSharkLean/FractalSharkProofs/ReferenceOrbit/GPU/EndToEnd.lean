module
public import FractalSharkProofs.ReferenceOrbit.GPU.PixelChain
public import FractalSharkProofs.ReferenceOrbit.HandoffStudy
public import FractalSharkProofs.ReferenceOrbit.TransformDrift
public import FractalSharkProofs.ReferenceOrbit.CycleEvidence
public import FractalSharkProofs.ReferenceOrbit.EscapingExecution

/-! End-to-end specialization. The selected transform, both traversal
phases and the scalar successor loads refer to the same rounded stream. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd
open ScalarRebase LAv2Handoff LAv3 FullIteration
noncomputable section
variable {p : Prefix} {anchor working : ℂ}

structure Origin (r : Pipeline.Recipe p) (live : 0 < p.last) where
  index : ℕ
  active : index < r.height
  nonzero : (r.entry (index+1) 0).stored.zCoeff ≠ 0
  build : LAv2Coefficients.Build (spanSample p ⟨0,live⟩) (r.entry (index+1) 0).tail
    (r.entry (index+1) 0).stored

variable {r : Pipeline.Recipe p} {live : 0 < p.last}

theorem readable (o : Origin r live) :
    r.table.row (o.index+1) 0 = some (r.entry (o.index+1) 0) ∧
    (r.entry (o.index+1) 0).length ≤ p.last := by
  let layout := r.cuts (o.index+1)
  have positive : 0 < layout.count := by
    by_contra! h
    have endpt := layout.terminal
    rw [Nat.eq_zero_of_le_zero h,layout.origin] at endpt
    omega
  constructor
  · have hs : 0 < (r.cuts (o.index+1)).count := positive
    have hh : o.index+1 ≤ r.height := o.active
    simp [Pipeline.Recipe.table,hs,hh]
  · change layout.cut (0+1)-layout.cut 0-1+1 ≤ p.last
    rw [Nat.sub_add_cancel (layout.length_pos positive),layout.origin,Nat.sub_zero]
    exact layout.at_le_last positive

def model (ref : Residual p anchor) (o : Origin r live) (target dc : ℂ) :=
  transform ref live target dc (r.entry (o.index+1) 0) (readable o).2 o.nonzero o.build

/-- Sufficient conditions on a single rounded run. The reference budget,
AT sample function, row lookup, fuel, traversal, raw handoff and terminal
count are derived. The two stores may have different counter widths. -/
theorem rounded_pixel (base : Dispatch.Device working) (schedule : ℕ → ParallelOrbit.Schedule)
    (grids : ℕ → OutputGrid) (roundD : ℕ → FeatureEndpoint.Jet → ℂ × ℂ)
    (n : ℕ) (anchor target dc : ℂ) (cap : ℕ) (small : cap < 2^32)
    (live : 0 < (Rounded.stream base schedule grids roundD n).last)
    (recipe : Pipeline.Recipe (Rounded.stream base schedule grids roundD n))
    (native : NativePipeline.emitted recipe) (o : Origin recipe live)
    (atOp : LAv2AT.Arithmetic (model (Rounded.certified base schedule grids roundD anchor n) o target dc))
    (gate radius : ℝ) (atOK : ATEscape.InitialMargins atOp true cap gate radius)
    (same : ℂ → ℂ → Bool) (sound : ∀ x y, same x y = true → x=y)
    (op : Pipeline.Ops) (arith : Arithmetic)
    (screen : ScalarScreen.Inputs (Rounded.stream base schedule grids roundD n) arith dc) :
    let ref := Rounded.certified base schedule grids roundD anchor n
    let seed := accelerated atOp true cap gate radius atOK same sound
    let tr := handoff ref dc recipe live op seed
    let z := tr.1.state
    let out := FullIteration.observe (FastTail.loop (ScalarScreen.policy screen) (cap-z.iteration) z)
    ∀ la : Escape.TraceMargins target ref.bound seed.error tr.2.val,
      checked (scalarBudget ref arith dc) (descends ref dc recipe live op seed la) →
      recipe.gate (o.index+1) = (recipe.entry (o.index+1) 0).offsetThreshold ∧
      (z.iteration < cap → tr.1.slot = z.cursor.val) ∧
      out = outcome target cap ∧
      out.1 % 2^32 = (direct target cap 0).1 ∧ out.1 % 2^64 = (direct target cap 0).1 := by
  intro ref seed tr z out la tail
  have ok : Certified ref live target cap out :=
    .screened arith dc recipe op seed screen la tail
  refine ⟨NativePipeline.actual_gate recipe native o.index o.active,?_,ok.correct,
    (word_correct ok small).1,(word_correct ok (bits := 64) (by omega)).1⟩
  intro left
  exact tr.1.rawIndex (tr.2.property.1.resolve_right left.ne)

end
end FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd
