module
public import FractalSharkProofs.ReferenceOrbit.ResetCycle

/-! Retiming the generated descent. A stage is fixed for the lifetime of
each detector. Its reset key has slot zero and raw cursor zero. A stateful
reader must include its additional state in the key or establish purity. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
open ScalarRebase LAv2Handoff FullIteration Balance
noncomputable section

variable {p : Prefix} (r : Pipeline.Recipe p) (op : Pipeline.Ops) (dc : ℂ)

structure Point (p : Prefix) where
  slot : ℕ
  cursor : Fin p.last
  delta : ℂ

abbrev point {table : Table p} (s : Location table) : Point p :=
  ⟨s.slot,s.state.cursor,s.state.delta⟩

def Point.atTime (x : Point p) (n : ℕ) : ScalarRebase.State p := ⟨n,x.cursor,x.delta⟩

-- Ops.evaluate and Ops.add cannot read the iteration by construction.
def Independent : Prop :=
  ∀ x : ScalarRebase.State p, r.prepare {x with iteration := 0} = r.prepare x

def emit (level : ℕ) (x : Point p) (row : Row) (a : ℂ) : Point p :=
  let out := op.evaluate row a dc
  let y := op.add (spanSample p x.cursor row.length) out
  let reset := decide (chebyshev y < chebyshev out ∨ r.table.macroCount level ≤ x.slot+1)
  if reset then ⟨0,⟨0,Nat.zero_lt_of_lt x.cursor.isLt⟩,y⟩
  else ⟨x.slot+1,if h : x.cursor.val+row.length < p.last then ⟨_,h⟩ else x.cursor,out⟩

def edge (level : ℕ) (x : Point p) : Option (ℕ × Point p) :=
  let row := r.entry level x.slot
  let a := r.prepare (x.atTime 0)
  if chebyshev dc < r.gate level ∧ chebyshev dc < row.offsetThreshold ∧
      chebyshev a < row.preparedThreshold ∧
      Complex.normSq (op.add (spanSample p x.cursor row.length) (op.evaluate row a dc)) < 4 then
    some (row.length,emit r op dc level x row a)
  else none

theorem positive {level n : ℕ} {x y : Point p} (h : edge r op dc level x = some (n,y)) :
    0 < n := by
  simp only [edge] at h
  split at h
  · simp only [Option.some.injEq,Prod.mk.injEq] at h
    rw [← h.1]
    exact Nat.succ_pos _
  contradiction

def lowerSlot (k : ℕ) (x : Point p) : Point p :=
  if chebyshev dc < r.gate k then {x with slot := (r.entry k x.slot).nextStageIndex} else x

variable (cap : ℕ) (eq : Point p → Point p → Bool)

/-- The fallback receives the unspent fuel, including a rejected short row.
At zero fuel the current cursor is retained even if there are stages left. -/
def walk (fast : Bool) : ℕ → ℕ → Point p → ScalarRebase.State p
  | 0 => fun f x => x.atTime (cap-f)
  | k+1 => fun f x =>
    let stop := fun n y => if n = 0 then Point.atTime y cap
      else walk fast k n (lowerSlot r dc (k+1) y)
    if fast then online (edge r op dc (k+1)) stop eq (fun _ y => y.slot == 0) powers f 0 0 none x
    else machine (edge r op dc (k+1)) stop f x

theorem same_walk (sound : ∀ a b, eq a b = true → a = b) (k : ℕ) :
    walk r op dc cap eq true k = walk r op dc cap eq false k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    funext f x
    simp only [walk,ih,ite_true,Bool.false_eq_true,ite_false]
    exact online_eq _ _ _ _ _ sound _ _ _ _ _ trivial

def rest (s : Location r.table) :=
  walk r op dc cap eq false s.level (cap-s.state.iteration) (point s)

theorem done (s : Location r.table) (fit : s.state.iteration ≤ cap)
    (h : s.level = 0 ∨ s.state.iteration = cap) : rest r op dc cap eq s = s.state := by
  unfold rest
  cases hl : s.level with
  | zero => simp only [walk,Nat.sub_sub_self fit]; rfl
  | succ k =>
    have e : s.state.iteration = cap := h.resolve_left (by omega)
    rw [e,Nat.sub_self,walk]
    simp only [Bool.false_eq_true,ite_false]
    rw [machine]
    have ret : (point s).atTime cap = s.state := by rw [← e]; rfl
    split
    · exact ret
    · split
      · omega
      exact ret

private theorem commit_view {st : ScalarRebase.State p} {row : Row} {a c : ℂ}
    (b : Block st row a c) (reset : Bool) (read) :
    b.commit reset read = if reset then
      ⟨st.iteration+row.length,⟨0,Nat.zero_lt_of_lt st.cursor.isLt⟩,b.reconstructed⟩
    else ⟨st.iteration+row.length,
      if h : st.cursor.val+row.length < p.last then ⟨_,h⟩ else st.cursor,b.output⟩ := by
  cases reset with
  | true => rfl
  | false => simp [Block.commit,read rfl]

theorem retime (indep : Independent r) (anchor : ℂ) (s : Location r.table)
    (active : Pipeline.Active r dc cap s) (pos : 0 < s.level) (left : s.state.iteration < cap) :
    rest r op dc cap eq s =
      rest r op dc cap eq (Pipeline.next r anchor dc cap op s active pos left).1 := by
  have prep : r.prepare ((point s).atTime 0) = r.prepare s.state := indep s.state
  have levels : s.level = s.level-1+1 := by omega
  have start :
      rest r op dc cap eq s =
      machine (edge r op dc s.level)
        (fun n y => if n = 0 then y.atTime cap else
          walk r op dc cap eq false (s.level-1) n (lowerSlot r dc s.level y))
        (cap-s.state.iteration) (point s) := by
    unfold rest
    conv => lhs; rw [levels, walk]
    simp only [← levels,Bool.false_eq_true,ite_false]
  have nz : cap-s.state.iteration ≠ 0 := by omega
  rw [start,machine]
  simp only [edge,prep]
  unfold Pipeline.next
  by_cases stage : chebyshev dc < r.gate s.level
  · simp only [stage,true_and,dite_true]
    by_cases gates : chebyshev dc < (r.entry s.level s.slot).offsetThreshold ∧
        chebyshev (r.prepare s.state) < (r.entry s.level s.slot).preparedThreshold ∧
        Complex.normSq (op.add (spanSample p s.state.cursor (r.entry s.level s.slot).length)
          (op.evaluate (r.entry s.level s.slot) (r.prepare s.state) dc)) < 4
    · have hp : 0 < (r.entry s.level s.slot).length := Nat.succ_pos _
      simp only [gates,ite_true,and_true,hp,true_and]
      split
      next allowed =>
        simp only [Pipeline.accept,rest,point,emit,commit_view,Pipeline.observe,Nat.sub_sub]
        have unwrap (f : ℕ) (x : Point p) :
            machine (edge r op dc s.level)
              (fun n y => if n = 0 then y.atTime cap else
                walk r op dc cap eq false (s.level-1) n (lowerSlot r dc s.level y))
              f x = walk r op dc cap eq false s.level f x := by
          conv => rhs; rw [levels,walk]
          simp only [← levels,Bool.false_eq_true,ite_false]
        rw [unwrap]
        obtain ⟨slot,cur⟩ := Pipeline.source r s
        have len : s.state.cursor.val+(r.entry s.level s.slot).length =
            (r.cuts s.level).cut (s.slot+1) := by
          have := (r.cuts s.level).adjacent _ slot
          simp only [Row.length,Pipeline.Recipe.entry]
          omega
        have room : ¬r.table.macroCount s.level ≤ s.slot+1 →
            s.state.cursor.val+(r.entry s.level s.slot).length < p.last :=
          fun hn => len.trans_lt ((r.cuts s.level).before_last (lt_of_not_ge hn))
        by_cases h : decide
            (chebyshev (op.add (spanSample p s.state.cursor (r.entry s.level s.slot).length)
              (op.evaluate (r.entry s.level s.slot) (r.prepare s.state) dc)) <
              chebyshev (op.evaluate (r.entry s.level s.slot) (r.prepare s.state) dc) ∨
              r.table.macroCount s.level ≤ s.slot+1) = true
        · simp only [h,ite_true]
          split_ifs <;> first | rfl | (exfalso; grind)
        · have hr := room (fun le => h (decide_eq_true (.inr le)))
          simp only [h,hr,dite_true]
          split_ifs <;> first | rfl | (exfalso; grind)
      next denied =>
        simp only [LAv2Table.Generated.fallback_step,rest,
          lowerSlot,stage,ite_true]
    · simp only [gates,ite_false,and_false,dite_false,LAv2Table.Generated.fallback_step,
        rest,nz,lowerSlot,stage,ite_true]
  · simp only [stage,false_and,ite_false,dite_false,nz,LAv2Table.Generated.skip_origin,rest,lowerSlot]

theorem generated (indep : Independent r) (anchor : ℂ) (init : Location r.table)
    (fit : init.state.iteration ≤ cap) (n : ℕ) (s : Location r.table)
    (tr : LAv2Handoff.Trace r.table anchor dc cap init s) (active : Pipeline.Active r dc cap s)
    (rank : cap-s.state.iteration+s.level ≤ n) :
    rest r op dc cap eq s = (Pipeline.descend r anchor dc cap op init fit n s tr active rank).1.state := by
  induction n generalizing s with
  | zero => rw [Pipeline.descend]; exact done _ _ _ _ _ _ active.2.1 (.inl (by omega))
  | succ n ih =>
    rw [Pipeline.descend]
    split
    next h => exact done _ _ _ _ _ _ active.2.1 h
    next h =>
      exact (retime r op dc cap eq indep anchor s active (by omega)
        (by have := active.2.1; omega)).trans (ih _ _ _ _)

/-- No error, stopping or prefix certificate is needed for this equality.
In particular the transform may have delivered an inaccurate state. -/
theorem traverse_generated (indep : Independent r) (sound : ∀ a b, eq a b = true → a = b)
    (anchor : ℂ) (live : 0 < p.last) (seed : LAv2AT.Result) (fit : seed.iterations ≤ cap) :
    walk r op dc cap eq true r.height (cap-seed.iterations) ⟨0,⟨0,live⟩,seed.delta⟩ =
      (Pipeline.traverse r anchor dc cap live op seed fit).1.state := by
  rw [same_walk _ _ _ _ _ sound]
  let s := LAv2AT.seed r.table live (r.generated.origin_boundary live le_rfl) seed
  exact generated r op dc cap eq indep anchor s fit (cap+r.height) s (.nil s)
    ⟨le_rfl,fit,.inl rfl⟩ (Nat.add_le_add_right (Nat.sub_le _ _) _)

open GPU

/-- An arbitrary successfully initialized seed. The no-AT branch needs
neither a positive-stage transform nor a nonzero complex coefficient. -/
structure Job (p : Prefix) (target : ℂ) (limit : ℕ) where
  builder : Assembly.Builder
  height : ℕ
  prepare : ScalarRebase.State p → ℂ
  op : Pipeline.Ops
  offset : ℂ
  seed : Seed target limit
  compare : Point p → Point p → Bool
  sound : ∀ x y, compare x y = true → x = y
  purePrep : ∀ s, prepare {s with iteration := 0} = prepare s
  arithmetic : Arithmetic
  screen : ScalarScreen.Inputs p arithmetic offset

namespace Job
variable {target anchor : ℂ} {limit : ℕ} {ref : Residual p anchor}
  {live : 0 < p.last} (j : Job p target limit)

def table := Assembly.recipe p j.builder j.height j.prepare

def noAT (builder : Assembly.Builder) (height : ℕ)
    (prepare : ScalarRebase.State p → ℂ) (op : Pipeline.Ops) (offset : ℂ)
    (cmp : Point p → Point p → Bool) (sound : ∀ x y, cmp x y = true → x = y)
    (hp : ∀ s, prepare {s with iteration := 0} = prepare s)
    (a : Arithmetic) (screen : ScalarScreen.Inputs p a offset) : Job p target limit :=
  ⟨builder,height,prepare,op,offset,fresh target limit,cmp,sound,hp,a,screen⟩

def fromAT (job : Accelerated ref live target limit)
    (cmp : Point p → Point p → Bool) (sound : ∀ x y, cmp x y = true → x = y)
    (hp : ∀ s, job.prepare {s with iteration := 0} = job.prepare s) : Job p target limit :=
  ⟨job.builder,job.height,job.prepare,job.op,job.offset,job.seed,cmp,sound,hp,job.a,job.screen⟩

def fast (ok : 0 < p.last) := walk j.table j.op j.offset limit j.compare true
  j.height (limit-j.seed.value.iterations) ⟨0,⟨0,ok⟩,j.seed.value.delta⟩

def finish (s : ScalarRebase.State p) :=
  observe (FastTail.loop (ScalarScreen.policy j.screen) (limit-s.iteration) s)

theorem handoff_eq (ref : Residual p anchor) (ok : 0 < p.last) :
    j.fast ok = (handoff ref j.offset j.table ok j.op j.seed).1.state := by
  exact traverse_generated j.table j.op j.offset limit j.compare j.purePrep j.sound
    anchor ok j.seed.value j.seed.fuel

theorem execution (ref : Residual p anchor) (ok : 0 < p.last) :
    j.finish (j.fast ok) =
    j.finish (handoff ref j.offset j.table ok j.op j.seed).1.state :=
  congrArg j.finish (j.handoff_eq ref ok)

structure Evidence (ref : Residual p anchor) (ok : 0 < p.last) : Prop where
  rows : Escape.TraceMargins target ref.bound j.seed.error
    (handoff ref j.offset j.table ok j.op j.seed).2.val
  tail : checked (scalarBudget ref j.arithmetic j.offset)
    (descends ref j.offset j.table ok j.op j.seed rows)

theorem certified (h : j.Evidence ref live) :
    Certified ref live target limit (j.finish (j.fast live)) := by
  rw [j.execution ref]
  exact .screened _ _ _ _ _ _ h.rows h.tail

end Job

/-- Both routes can consume exactly the stream published by the rounded
reference device. The first conclusion requires no row or tail margins. -/
theorem raster {anchor : ℂ} (ref : Residual p anchor) (live : 0 < p.last)
    (v : Viewport) (stride bits limit : ℕ) (wide : v.columns ≤ stride) (fit : limit < 2^bits)
    (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
      Job p (CpuPixelOffset.screenSample v x y) limit)
    (buffer : ℕ → ℕ) (writes : ∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y.val x.val) =
      ((jobs x y).finish ((jobs x y).fast live)).1 % 2^bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y.val x.val) =
      ((jobs x y).finish (handoff ref (jobs x y).offset (jobs x y).table live
        (jobs x y).op (jobs x y).seed).1.state).1 % 2^bits) ∧
    ((∀ x y, (jobs x y).Evidence ref live) →
      (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y x) =
        (direct (CpuPixelOffset.screenSample v x y) limit 0).1) ∧
      Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1)) := by
  refine ⟨fun x y => ?_,fun ev => viewport_buffer_correct v stride bits wide fit
    _ (fun x y => (jobs x y).certified (ev x y)) buffer writes⟩
  rw [writes,(jobs x y).execution ref]

open FeatureEndpoint GPU.Rounded

/-- The concrete rounded producer, with its actual shadow exit and strided
buffer. Unlike the selected-AT frame, either Job constructor is available. -/
theorem published {c : ℂ} {α : Type} (d : Dispatch.Device c)
    (s : ℕ → ParallelOrbit.Schedule) (g : ℕ → OutputGrid) (rd : ℕ → Jet → ℂ × ℂ)
    (ops : GPU.Trace.ShadowArithmetic α) (radius : α) (project : ℂ → α × α)
    (initial : α × α) (anchor : ℂ) (n : ℕ)
    (v : Viewport) (stride bits limit : ℕ) (wide : v.columns ≤ stride) (fit : limit < 2^bits) :
    let device := shadow d g rd ops radius project initial
    let ref := certified device s g rd anchor n
    ∀ (live : 0 < (stream device s g rd n).last)
      (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
        Job (stream device s g rd n) (CpuPixelOffset.screenSample v x y) limit)
      (buffer : ℕ → ℕ), (∀ (x : Fin v.columns) (y : Fin v.rows),
        buffer (Raster.index stride y x) = ((jobs x y).finish ((jobs x y).fast live)).1 % 2^bits) →
      output device s g rd n =
        result g rd c 1 (GPU.Trace.runFrom (fun i => (GPU.Rounded.compare d g rd ops radius project initial i).1) n 1) ∧
      ((∀ x y, (jobs x y).Evidence ref live) →
       (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y x) =
        (direct (CpuPixelOffset.screenSample v x y) limit 0).1) ∧
        Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1)) := by
  intro device ref live jobs buffer writes
  exact ⟨publication _ _ _ _ _ _ _ _ _, (raster ref live v stride bits limit wide fit jobs buffer writes).2⟩

end
end FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
