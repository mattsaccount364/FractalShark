module
public import FractalSharkProofs.ReferenceOrbit.GPU.RoundedExecution
public import FractalSharkProofs.ReferenceOrbit.AdaptiveTraversal
public import FractalSharkProofs.ReferenceOrbit.RowAssembly
public import FractalSharkProofs.ReferenceOrbit.TransformExecution

/-! Produce reference data, execute the generated traversal, and recover at
the last certified physical time. Exact replay is a mathematical fallback. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit
open ScalarRebase LAv3 GPU FullIteration
noncomputable section

namespace GPU.Delivery
variable {p : Prefix} {c : ℂ}

/-- Copy every (s+1)-st entry, including zero. A final partial segment
is read by the same binary predecessor search as every interior segment. -/
def encode (p : Prefix) (s : ℕ) : SimpleReplay.Table ℂ 0 where
  last := p.last
  count := p.last/(s+1)+1
  positive := Nat.succ_pos _
  index i := i*(s+1)
  value i := Assembly.samples p (i*(s+1)) 0
  first := Nat.zero_mul _
  origin := by simp [Assembly.samples,p.origin]
  ordered := fun _ _ h => Nat.mul_lt_mul_of_pos_right h (Nat.succ_pos _)
  inRange := fun _ h => (Nat.mul_le_mul_right _ (Nat.le_of_lt_succ h)).trans
    (Nat.div_mul_le_self _ _)

theorem copied (d : Dispatch.Device c) (n s : ℕ) :
    WholeOrbit.Copied d n (encode (Dispatch.delivered d n) s) := by
  refine ⟨rfl,?_⟩
  intro i hi
  let t := encode (Dispatch.delivered d n) s
  have h : i*(s+1) ≤ (Dispatch.delivered d n).last := t.inRange _ hi
  change (0 :: (Dispatch.render d n).entries)[i*(s+1)]? = some (t.value i)
  rw [Dispatch.published_at d n _ h]
  change some (orbit c (i*(s+1))) = some (Assembly.samples (Dispatch.delivered d n) (i*(s+1)) 0)
  simp only [Assembly.samples,Nat.add_zero,dite_eq_left h,Dispatch.delivered_eq]

def replay (d : Dispatch.Device c) (n s : ℕ) :=
  Residual.replay d n (copied d n s)

variable (ref : Residual p c) (span : ℕ → ℕ) (defect : ℕ → ℂ)

/-- Sensitivity uses the original samples of the segment. Invalid lengths,
the host origin and singular products never receive a division. -/
def changeAt (p : Prefix) (i : Fin (p.last+1)) :=
  if i.val = 0 ∨ p.last < i.val+span i then 0 else
    (ImaginaReplay.correction (defect i)
      (ImaginaReplay.sensitivity (Assembly.samples p 0) i (span i))).getD 0

theorem generated (i : Fin (p.last+1)) (used : changeAt span defect p i ≠ 0) :
    i.val ≠ 0 ∧ i.val + span i ≤ p.last ∧
    ImaginaReplay.sensitivity (Assembly.samples p 0) i (span i) *
      changeAt span defect p i = defect i := by
  unfold changeAt at used ⊢
  split at used
  · exact (used rfl).elim
  next ok =>
    rw [ite_eq_right ok]
    refine ⟨fun h => ok (.inl h),le_of_not_gt (fun h => ok (.inr h)),?_⟩
    cases e : ImaginaReplay.correction (defect i)
        (ImaginaReplay.sensitivity (Assembly.samples p 0) i (span i)) with
    | none => rw [e] at used; exact (used rfl).elim
    | some x => exact ImaginaReplay.apply_correction e

def corrected : Residual ⟨p.last,fun i => p.sample i + changeAt span defect p i,
    by simp [changeAt,p.origin]⟩ c :=
  ref.corrected (changeAt span defect p) (by simp [changeAt])
    (fun i => norm1 (changeAt span defect p i)) (fun _ => le_rfl)

end GPU.Delivery

namespace FullIteration
variable {p : Prefix} {anchor target dc : ℂ} {cap : ℕ} (ref : Residual p anchor)

/-- On an unresolved suffix, retain the proven history and recompute the
exact orbit at that index. Never restart exact iteration from an inexact
endpoint or count the uncertain candidate. -/
def recoverAt (a : Arithmetic) (x : Checkpoint p target cap) (q : ℂ) : ℕ × Bool := by
  classical
  exact if checked (scalarBudget ref a q) x then
    observe (ScalarRebase.run a q (cap-x.state.iteration) x.state)
  else
    let z := direct target (cap-x.state.iteration) x.state.iteration
    (z.1,z.2.isSome)

theorem recoverAt_correct (a : Arithmetic) (x : Checkpoint p target cap) (q : ℂ) :
    recoverAt ref a x q = outcome target cap := by
  unfold recoverAt
  split
  next h => exact (finish _ _ h).1
  next =>
    have e := Escape.direct_after_safe_prefix target x.state.iteration (cap-x.state.iteration)
      0 (by intro k hk hi; rw [Nat.zero_add]; exact x.safe k hk hi)
    rw [Nat.add_sub_of_le x.fuel,Nat.zero_add] at e
    rw [outcome,e]

/-- Attempt the generated prefix once. If its margins are inconclusive,
discard that prefix and resume at the certified AT entry instead. -/
def recoverRow (live : 0 < p.last) (seed : Seed target cap) (r : Pipeline.Recipe p)
    (op : Pipeline.Ops) (a : Arithmetic) (q : ℂ) : ℕ × Bool := by
  classical
  exact if h : Escape.TraceMargins target ref.bound seed.error (handoff ref q r live op seed).2.val
    then recoverAt ref a (descends ref q r live op seed h) q
    else recoverAt ref a (start live seed) q

theorem recovery (live : 0 < p.last) (seed : Seed target cap) (r : Pipeline.Recipe p)
    (op : Pipeline.Ops) (a : Arithmetic) (q : ℂ) :
    recoverRow ref live seed r op a q = outcome target cap := by
  unfold recoverRow
  split <;> exact recoverAt_correct _ _ _ _

/-- The chosen transform origin and its build come from the same assembled
table as the descent. Raw AT and screened scalar equality are used here. -/
structure Accelerated (live : 0 < p.last) (c : ℂ) (N : ℕ) where
  builder : Assembly.Builder
  height : ℕ
  prepare : ScalarRebase.State p → ℂ
  stage : ℕ
  active : stage < height
  nz : (Assembly.packet p builder (stage+1) 0).stored.zCoeff ≠ 0
  offset : ℂ
  radius : ℝ
  gate : ℝ
  transformOp : LAv2AT.Arithmetic (EndToEnd.model ref
    (Assembly.origin p builder height prepare live stage active nz) c offset)
  machine : RawTransform.Machine
  implements : RawTransform.Implements machine transformOp.step transformOp.measure radius
  initial : ATEscape.InitialMargins transformOp true N gate radius
  op : Pipeline.Ops
  a : Arithmetic
  screen : ScalarScreen.Inputs p a offset

variable {ref} {live : 0 < p.last} (job : Accelerated ref live target cap)
namespace Accelerated

def table := Assembly.recipe p job.builder job.height job.prepare
def seed : Seed target cap :=
  RawTransform.seed job.machine job.radius job.transformOp job.gate cap job.implements job.initial
def endState := (handoff ref job.offset job.table live job.op job.seed).1.state
def result := observe (FastTail.loop (ScalarScreen.policy job.screen)
  (cap-job.endState.iteration) job.endState)

theorem gate_eq : job.table.gate (job.stage+1) =
    (job.table.entry (job.stage+1) 0).offsetThreshold :=
  NativePipeline.actual_gate _ (Assembly.emitted _ _ _ _) _ job.active

structure Evidence : Prop where
  rows : Escape.TraceMargins target ref.bound job.seed.error
    (handoff ref job.offset job.table live job.op job.seed).2.val
  tail : checked (scalarBudget ref job.a job.offset)
    (descends ref job.offset job.table live job.op job.seed rows)

theorem certified (h : job.Evidence) : Certified ref live target cap job.result :=
  .screened job.a job.offset job.table job.op job.seed job.screen h.rows h.tail

theorem adaptive (prec : Precision) (box : ℕ → ℕ → AdaptiveBudget.Box)
    (budget : ScalarRebase.State p → ℝ)
    (entry : job.seed.error ≤ budget (start live job.seed).state)
    (safe : AdaptiveBudget.Uniform ref job.table job.op target job.offset cap box budget)
    (tail : Guards (scalarBudget ref job.a job.offset) target (cap-job.endState.iteration)
      job.endState (2*budget job.endState)) : job.result = outcome target cap := by
  rw [result,ScalarScreen.same_tail]
  exact AdaptiveBudget.render ref job.table job.op live job.seed job.a prec entry safe tail

end Accelerated

theorem accelerated_buffer (v : Viewport) (stride bits : ℕ)
    (wide : v.columns ≤ stride) (fit : cap < 2^bits)
    (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
      Accelerated ref live (CpuPixelOffset.screenSample v x y) cap)
    (evidence : ∀ x y, (jobs x y).Evidence)
    (buffer : ℕ → ℕ) (writes : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (Raster.index stride y.val x.val) =
      (jobs x y).result.1 % 2^bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y x) =
      (direct (CpuPixelOffset.screenSample v x y) cap 0).1) ∧
    Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1) :=
  viewport_buffer_correct v stride bits wide fit _ (fun x y =>
    (jobs x y).certified (evidence x y)) buffer writes

end FullIteration
end
end FractalSharkProofs.ReferenceOrbit
