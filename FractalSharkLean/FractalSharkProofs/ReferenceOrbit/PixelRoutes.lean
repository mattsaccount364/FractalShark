module
public import FractalSharkProofs.ReferenceOrbit.PixelLoops
public import FractalSharkProofs.ReferenceOrbit.OrbitStorage
public import FractalSharkProofs.ReferenceOrbit.EscapeWindow
public import FractalSharkProofs.ReferenceOrbit.LAv3PairDispatch
public import FractalSharkProofs.ReferenceOrbit.SampleConversion
public import FractalSharkProofs.ReferenceOrbit.ViewportPrecision
public import FractalSharkProofs.ReferenceOrbit.Reuse
public import FractalSharkProofs.ReferenceOrbit.GPU.CompleteFrame

/-! From a producer's actual published prefix to the iteration array.
The dispatch inventory is finite. The camera, arithmetic and iteration limit
are arbitrary. Machine stores and the error checks are explicit hypotheses. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.PixelRoutes
open ScalarRebase GPU FullIteration LAv3
noncomputable section

-- SingleThreaded.viewportPrefix, MT3.viewportPrefix and MT9.viewportPrefix
-- include the copy into the working precision. The first edge is a copy alone.
variable {prec : MPIR.Precision} {coeff : ℝ} {last : ℕ}
def cpu (x : MPIRViewportPrefix prec coeff last) :
    Residual ⟨last,fun i => x.state i.val,x.zero⟩ x.anchor := by
  refine ⟨fun i => (if i.val = 0 then 0 else
    prec.errorUnit * (coeff * norm1 (x.state i.val) ^ 2 + 2 * norm1 x.working)) +
    prec.errorUnit * norm1 x.anchor, fun i => ?_⟩
  change norm1 (x.state (i.val+1) - (x.state i.val ^ 2 + x.anchor)) ≤ _
  by_cases h : i.val = 0
  · simpa only [h,x.first,x.zero,zero_pow (by decide : 2 ≠ 0),zero_add,ite_true] using x.copy_error
  rw [ite_eq_right h]
  refine (norm1_sub_triangle _ (x.state i.val ^ 2 + x.working) _).trans
    (add_le_add (x.step_error _ (Nat.one_le_iff_ne_zero.mpr h) i.isLt) ?_)
  rw [add_sub_add_left_eq_sub]
  exact x.copy_error

variable {p : Prefix} {anchor c : ℂ} {cap : ℕ}

-- Apply once for the initial storage format and again for decoded replay
-- or corrected waypoints. The cost at each end enters the residual.
def delivered (r : Residual p anchor) (f : SampleConversion.Format)
    (read : Fin (p.last+1) → ℂ) (zero : read 0 = 0)
    (rounds : ∀ i, SampleConversion.convert f (p.sample i).re = some (read i).re ∧
                   SampleConversion.convert f (p.sample i).im = some (read i).im) :
    Residual ⟨p.last,read,zero⟩ anchor :=
  r.convert read zero (fun i => SampleConversion.complexAllowance f (p.sample i))
    (fun i => SampleConversion.pair_error (rounds i).1 (rounds i).2)

def reused (p : Prefix) (anchor : ℂ) (medium : ℕ → ℂ) (copy error : ℕ → ℝ)
    (storage : ∀ i, norm1 (p.sample i - medium i.val) ≤ copy i.val)
    (generated : ∀ i, i ≤ p.last → norm1 (medium i - orbit anchor i) ≤ error i) :
    Residual p anchor :=
  ⟨fun i => (2 * norm1 (orbit anchor i.val) + (copy i.val + error i.val)) *
      (copy i.val + error i.val) + (copy (i.val+1) + error (i.val+1)),
   fun i => Reuse.stored_residual_le p anchor _ _ i (storage i.castSucc) (storage i.succ)
      (generated i.val i.isLt.le) (generated (i.val+1) i.isLt)⟩

inductive Mode | full | perturb | laOnly | v3 deriving DecidableEq
inductive Legacy | double | hdr32 | hdr64 deriving DecidableEq
inductive ScaleMode | single | pair | hdr32 deriving DecidableEq
inductive Route
  | cpuV2 (wide : Bool) (storage : OrbitStorage.Mode) (longCount : Bool)
  | cuda (mode : Mode) (storage : OrbitStorage.Mode) (format : PairDispatch.Route)
  | bla (gpu longCount : Bool) (format : Legacy)
  | scaled (longCount : Bool) (format : ScaleMode)
  deriving DecidableEq

def inventory : List Route :=
  (do
    let w ← [false,true]
    let r ← OrbitStorage.methods
    let b ← [false,true]
    return Route.cpuV2 w r b) ++
  (do
    let m ← [Mode.full,.perturb,.laOnly,.v3]
    let r ← OrbitStorage.methods
    let f ← PairDispatch.formats
    return Route.cuda m r f) ++
  (do
    let g ← [false,true]
    let b ← [false,true]
    let f ← [Legacy.double,.hdr32,.hdr64]
    return Route.bla g b f) ++
  (do
    let b ← [false,true]
    let f ← [ScaleMode.single,.pair,.hdr32]
    return Route.scaled b f)

inductive Kind | plain | linear | screened | partialLA | bla | scaled deriving DecidableEq

def Route.kind : Route → Kind
  | .cpuV2 .. | .cuda .full _ _ => .linear
  | .cuda .perturb _ _ => .plain
  | .cuda .laOnly _ _ => .partialLA
  | .cuda .v3 _ f => if PairDispatch.screen f then .screened else .linear
  | .bla .. => .bla
  | .scaled .. => .scaled

def Route.bits (r : Route) : ℕ :=
  let long := match r with
    | .cuda _ _ f => f.longCount
    | .cpuV2 _ _ b | .bla _ b _ | .scaled b _ => b
  if long then 64 else 32

/-- Neither the path through the kernel nor its counter width depends on
the representation used to read a reference. -/
theorem same_dispatch (m : Mode) (f : PairDispatch.Route) (a b : OrbitStorage.Mode) :
    (Route.cuda m a f).kind = (Route.cuda m b f).kind ∧
    (Route.cuda m a f).bits = (Route.cuda m b f).bits := by
  cases m <;> exact ⟨rfl,rfl⟩

-- 2 CPU and 24 CUDA renderers × 2 counters × 5 storage choices.
-- The 18 BLA and scaled paths have no selectable storage.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem inventory_checked :
    inventory.length = 278 ∧ inventory.Nodup ∧
    (inventory.filter (fun r => r.kind = .partialLA)).length = 60 ∧
    (inventory.filter (fun r => r.kind = .screened)).length = 25 ∧
    (inventory.filter (fun r => r.bits = 32)).length = 139 := by decide +kernel

theorem covered (r : Route) : r ∈ inventory := by
  cases r with
  | cpuV2 x y z =>
    have h := OrbitStorage.covered y
    cases x <;> cases z <;> simp [inventory,List.mem_flatMap,h]
  | cuda m y f =>
    have h := PairDispatch.covered f
    have k := OrbitStorage.covered y
    cases m <;> simp [inventory,List.mem_flatMap,h,k]
  | bla g b f => cases g <;> cases b <;> cases f <;> decide
  | scaled b f => cases b <;> cases f <;> decide

-- A partial result is deliberately just a prefix length. The remaining
-- modes must produce the full outcome, including the final escape flag.
inductive Evidence (ref : Residual p anchor) (live : 0 < p.last)
    (c : ℂ) (cap : ℕ) : Kind → ℕ × Bool → Prop
  | plain (a : Arithmetic) (dc : ℂ)
      (tail : checked (scalarBudget ref a dc) (start live (fresh c cap))) :
      Evidence ref live c cap .plain (observe (ScalarRebase.run a dc cap
        (⟨0,⟨0,live⟩,0⟩ : ScalarRebase.State p)))
  | linear (a : Arithmetic) (dc : ℂ) (r : Pipeline.Recipe p) (op : Pipeline.Ops) (seed : Seed c cap)
      (la : Escape.TraceMargins c ref.bound seed.error (handoff ref dc r live op seed).2.val)
      (tail : checked (scalarBudget ref a dc) (descends ref dc r live op seed la)) :
      Evidence ref live c cap .linear (let s := (handoff ref dc r live op seed).1.state
        observe (ScalarRebase.run a dc (cap-s.iteration) s))
  | screened (a : Arithmetic) (dc : ℂ) (r : Pipeline.Recipe p) (op : Pipeline.Ops)
      (seed : Seed c cap) (w : ScalarScreen.Inputs p a dc)
      (la : Escape.TraceMargins c ref.bound seed.error (handoff ref dc r live op seed).2.val)
      (tail : checked (scalarBudget ref a dc) (descends ref dc r live op seed la)) :
      Evidence ref live c cap .screened (let s := (handoff ref dc r live op seed).1.state
        observe (FastTail.loop (ScalarScreen.policy w) (cap-s.iteration) s))
  | partialLA (dc : ℂ) (r : Pipeline.Recipe p) (op : Pipeline.Ops) (seed : Seed c cap)
      (la : Escape.TraceMargins c ref.bound seed.error (handoff ref dc r live op seed).2.val) :
      Evidence ref live c cap .partialLA ((handoff ref dc r live op seed).1.state.iteration,false)
  | bla (a : Arithmetic) (dc : ℂ) (lookup) (out)
      (run : BLAv1.Run ref a dc c lookup cap ⟨0,⟨0,live⟩,0⟩ 0 out) :
      Evidence ref live c cap .bla out
  | scaled (dc : ℂ) (measure next) (scale : ScaledPerturbation.Scale)
      (localSteps : ScaledPerturbation.Local ref dc c measure next cap ⟨0,⟨0,live⟩,scale,0⟩ 0) :
      Evidence ref live c cap .scaled
        (ScaledPerturbation.count measure next cap ⟨0,⟨0,live⟩,scale,0⟩)

variable {ref : Residual p anchor} {live : 0 < p.last} {out : ℕ × Bool} {k : Kind}

def Goal (k : Kind) (c : ℂ) (cap : ℕ) (out : ℕ × Bool) : Prop :=
  if k = .partialLA then out.1 ≤ (outcome c cap).1 ∧ out.2 = false else out = outcome c cap

theorem pixel (h : Evidence ref live c cap k out) : Goal k c cap out := by
  cases h with
  | plain a dc tail => exact perturbation_pixel_correct ref live a dc c cap tail
  | linear a dc r op s la tail => exact lav2_pixel_correct ref live r op s la tail
  | screened a dc r op s w la tail => exact (lav3_pixel_correct ref live r op s la w tail).1
  | partialLA dc r op s la =>
    let x := descends ref dc r live op s la
    have skip := Escape.direct_after_safe_prefix c x.state.iteration (cap-x.state.iteration) 0
      (by intro j hj hk; rw [Nat.zero_add]; exact x.safe j hj hk)
    rw [Nat.add_sub_of_le x.fuel,Nat.zero_add] at skip
    change x.state.iteration ≤ (direct c cap 0).1 ∧ false = false
    rw [skip]
    exact ⟨(Window.committed _ _ _).1,rfl⟩
  | bla a dc lookup out run =>
    exact run.correct (by simp [ScalarRebase.State.value,p.origin,orbit,norm1_zero])
  | scaled dc measure next scale steps =>
    exact ScaledPerturbation.count_rounded (ScaledPerturbation.local_margins steps
      (by simp [ScaledPerturbation.decode,ScalarRebase.State.value,p.origin,orbit,norm1_zero]))

theorem agree {q : Prefix} {a : ℂ} {other : Residual q a} {ok : 0 < q.last}
    {r t : Route} {v : ℕ × Bool} (full : r.kind ≠ .partialLA) (full' : t.kind ≠ .partialLA)
    (left : Evidence ref live c cap r.kind out) (right : Evidence other ok c cap t.kind v) :
    out = v := by
  have h := pixel left
  have h' := pixel right
  rw [Goal,ite_eq_right full] at h
  rw [Goal,ite_eq_right full'] at h'
  exact h.trans h'.symm

theorem frame (r : Route) (v : Viewport) (stride : ℕ)
    (wide : v.columns ≤ stride) (fit : cap < 2^r.bits)
    (samples : Fin v.columns → Fin v.rows → ℕ × Bool)
    (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows), Evidence ref live (CpuPixelOffset.screenSample v x y) cap r.kind (samples x y))
    (buffer : ℕ → ℕ)
    (writes : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (Raster.index stride y x) = (samples x y).1 % 2^r.bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), let n := buffer (Raster.index stride y x)
      n = (samples x y).1 ∧ Goal r.kind (CpuPixelOffset.screenSample v x y) cap (n,(samples x y).2)) ∧
    Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1) := by
  constructor
  · intro x y
    have h := pixel (jobs x y)
    have bound : (samples x y).1 ≤ cap := by
      have le := (direct_fits (CpuPixelOffset.screenSample v x y) cap 0).1
      rw [Nat.zero_add] at le
      unfold Goal at h
      split at h
      · exact h.1.trans le
      · rw [h]; exact le
    dsimp only
    rw [writes,Nat.mod_eq_of_lt (bound.trans_lt fit)]
    exact ⟨rfl,h⟩
  · intro a b h
    have eq := Raster.index_injective (a.1.isLt.trans_le wide) (b.1.isLt.trans_le wide) h
    exact Prod.ext (Fin.ext eq.1) (Fin.ext eq.2)

end
end FractalSharkProofs.ReferenceOrbit.PixelRoutes
