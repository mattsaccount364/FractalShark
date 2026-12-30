module

public import FractalSharkProofs.ReferenceOrbit.HybridDelivery
public import FractalSharkProofs.ReferenceOrbit.ResetFrame
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Both hybrid reference generators through stopping, delivery, the
renderer and sample-addressed output. Arithmetic obligations belong
to one canonical dense execution. They are never assumed for the
packed renderer that is being verified. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HybridPipeline
noncomputable section

open PixelRoutes (Route Evidence Goal)
open HybridDelivery (Packet Upload control)
open HybridPublication (Publication)

variable {r : Publication} {b : ℕ} {p : Packet r b}

/-- Storage is a property of the route. A path with no storage option
uses the uncompressed reader. -/
def storage : Route → OrbitStorage.Mode
  | .cpuV2 _ s _ | .cuda _ s _ => s
  | .bla .. | .scaled .. => .uncompressed

def layout : Route → Option (Lossless.Version × Lossless.Path)
  | .cpuV2 .. => some (.cpu2,.full)
  | .cuda .full _ _ => some (.cuda2,.full)
  | .cuda .perturb _ _ => some (.cuda2,.perturbOnly)
  | .cuda .laOnly _ _ => some (.cuda2,.laOnly)
  | .cuda .v3 _ _ => some (.cuda3,.full)
  | .bla .. | .scaled .. => none

theorem word_size (route : Route) : Lossless.Counter route.bits := by
  unfold Lossless.Counter PixelRoutes.Route.bits
  split <;> simp

/-- These conditions already occur in the common producer comparison.
An LA-only pass has a handoff, whereas complete routes have a first
escape or a capped result. -/
def Result (route : Route) (v : Viewport) (stride cap : ℕ)
    (flags : Fin v.columns → Fin v.rows → Bool) (buffer : ℕ → ℕ) : Prop :=
  (∀ (x : Fin v.columns) (y : Fin v.rows), Goal route.kind (CpuPixelOffset.screenSample v x y) cap
    (buffer (GPU.Raster.index stride y.val x.val), flags x y)) ∧
  Function.Injective (fun xy : Fin v.columns × Fin v.rows => GPU.Raster.index stride xy.2 xy.1)

theorem frame (d : Upload p) (route : Route) (v : Viewport) (stride cap : ℕ)
    (live : 0 < r.stop.entered) (wide : v.columns ≤ stride) (fit : cap < 2^route.bits)
    (jobs : Fin v.columns → Fin v.rows → ℕ × Bool)
    (checked : ∀ (x : Fin v.columns) (y : Fin v.rows), Evidence (d.numeric (storage route)).errors live
      (CpuPixelOffset.screenSample v x y) cap route.kind (jobs x y))
    (buffer : ℕ → ℕ) (store : ∀ (x : Fin v.columns) (y : Fin v.rows), buffer (GPU.Raster.index stride y x) =
      (jobs x y).1 % 2^route.bits) :
    Result route v stride cap (fun x y => (jobs x y).2) buffer := by
  have h := PixelRoutes.frame route v stride wide fit jobs checked buffer store
  exact ⟨fun x y => (h.1 x y).2,h.2⟩

/-- The canonical count is the output of the dense bit model. Execution
evidence connects its operators to the sampled arithmetic. This link
does not require a target count from a direct orbit. -/
structure Plane (d : Upload p) (route : Route) (v : Viewport) (cap : ℕ) where
  renderer : Lossless.Renderer b route.bits
  config : Lossless.Settings route.bits
  sameUpload : renderer.sample = d.send
  sameLayout : layout route = some (config.version,config.path)
  budget : config.budget.toNat = cap
  shape : renderer.offsets.length = v.rows*v.columns
  live : 0 < r.stop.entered
  flags : Fin v.columns → Fin v.rows → Bool
  checked : ∀ (x : Fin v.columns) (y : Fin v.rows) (word : BitVec route.bits),
    (control p renderer config (storage route))[GPU.Raster.index v.columns y x]? = some word →
      Evidence (d.numeric (storage route)).errors live
        (CpuPixelOffset.screenSample v x y) cap route.kind (word.toNat, flags x y)

variable {d : Upload p} {route : Route} {v : Viewport} {cap stride : ℕ}

def Plane.output (a : Plane d route v cap) (rows : Lossless.Storage b route.bits) :=
  OrbitStorage.draw p.plan a.renderer a.config rows (storage route)

theorem Plane.complete (a : Plane d route v cap) (rows : Lossless.Storage b route.bits) :
    a.output rows = control p a.renderer a.config (storage route) ∧
      (a.output rows).length = v.rows*v.columns := by
  have h := HybridDelivery.controlled p a.renderer a.config (storage route) rows (word_size route)
  refine ⟨h,?_⟩
  rw [output,h]
  simp only [HybridDelivery.control,Lossless.render,List.length_map,a.shape]

theorem valid_index (x : Fin v.columns) (y : Fin v.rows) :
    GPU.Raster.index v.columns y x < v.rows*v.columns := by
  have addr := Nat.mul_le_mul_right v.columns (show y.val+1 ≤ v.rows from y.isLt)
  rw [Nat.succ_mul] at addr
  exact lt_of_lt_of_le (Nat.add_lt_add_left x.isLt _) addr

def Plane.atSample (a : Plane d route v cap) (rows : Lossless.Storage b route.bits)
    (x : Fin v.columns) (y : Fin v.rows) : BitVec route.bits :=
  (a.output rows)[GPU.Raster.index v.columns y x]'(by
    rw [(a.complete rows).2]
    exact valid_index x y)

theorem Plane.evidence (a : Plane d route v cap) (rows : Lossless.Storage b route.bits)
    (x : Fin v.columns) (y : Fin v.rows) :
    Evidence (d.numeric (storage route)).errors a.live (CpuPixelOffset.screenSample v x y)
      cap route.kind ((a.atSample rows x y).toNat, a.flags x y) := by
  apply a.checked
  rw [← (a.complete rows).1,List.getElem?_eq_getElem (by
    rw [(a.complete rows).2]
    exact valid_index x y)]
  rfl

theorem Plane.fits (a : Plane d route v cap) : cap < 2^route.bits :=
  a.budget ▸ a.config.budget.isLt

/-- No assumed equality between two stopping indices, LA tables, escape
counts or bit planes. The output may use any of the five readers and
either LA row policy. The stride can include padding. -/
theorem Plane.stored (a : Plane d route v cap) (rows : Lossless.Storage b route.bits)
    (wide : v.columns ≤ stride) (buffer : ℕ → ℕ)
    (write : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (GPU.Raster.index stride y x) = (a.atSample rows x y).toNat) :
    Result route v stride cap a.flags buffer := by
  refine frame d route v stride cap a.live wide a.fits
    (fun x y => ((a.atSample rows x y).toNat,a.flags x y))
    (a.evidence rows) buffer ?_
  intro x y
  rw [write,Nat.mod_eq_of_lt (a.atSample rows x y).isLt]

theorem Result.full {flags : Fin v.columns → Fin v.rows → Bool} {buffer : ℕ → ℕ}
    (h : Result route v stride cap flags buffer) (done : route.kind ≠ .partialLA)
    (x : Fin v.columns) (y : Fin v.rows) :
    (buffer (GPU.Raster.index stride y x),flags x y) =
      LAv3.outcome (CpuPixelOffset.screenSample v x y) cap := by
  simpa only [Goal,ite_eq_right done] using h.1 x y

theorem Result.handoff {flags : Fin v.columns → Fin v.rows → Bool} {buffer : ℕ → ℕ}
    (h : Result route v stride cap flags buffer) (partialOnly : route.kind = .partialLA)
    (x : Fin v.columns) (y : Fin v.rows) :
    buffer (GPU.Raster.index stride y x) ≤
      (LAv3.outcome (CpuPixelOffset.screenSample v x y) cap).1 ∧ flags x y = false := by
  simpa only [Goal,ite_eq_left partialOnly] using h.1 x y

/-- The route can change as well as the producer. A numerical proof for
each run is essential when even one published sample may differ. -/
theorem Plane.compare {q : Publication} {w : ℕ} {other : Packet q w} {send : Upload other}
    {right : Route} (a : Plane d route v cap) (aRows : Lossless.Storage b route.bits)
    (b' : Plane send right v cap) (bRows : Lossless.Storage w right.bits)
    (full : route.kind ≠ .partialLA) (full' : right.kind ≠ .partialLA)
    (x : Fin v.columns) (y : Fin v.rows) :
    ((a.atSample aRows x y).toNat, a.flags x y) =
      ((b'.atSample bRows x y).toNat, b'.flags x y) :=
  PixelRoutes.agree full full' (a.evidence aRows x y) (b'.evidence bRows x y)

/-- Common destination with MPIR, multithreaded and GPU references.
The other delivery need not arise from a hybrid attempt. Strides
and iteration widths can differ on the two sides. -/
theorem Result.compare {other : PixelRoutes.Publication} {route' : Route} {stride' : ℕ}
    {flags : Fin v.columns → Fin v.rows → Bool} {buffer : ℕ → ℕ}
    (h : Result route v stride cap flags buffer)
    (full : route.kind ≠ .partialLA) (full' : route'.kind ≠ .partialLA)
    (live : 0 < other.data.last) (wide : v.columns ≤ stride') (fit : cap < 2^route'.bits)
    (jobs : Fin v.columns → Fin v.rows → ℕ × Bool)
    (proofs : ∀ (x : Fin v.columns) (y : Fin v.rows), Evidence other.errors live
      (CpuPixelOffset.screenSample v x y) cap route'.kind (jobs x y))
    (dst : ℕ → ℕ) (store : ∀ (x : Fin v.columns) (y : Fin v.rows),
      dst (GPU.Raster.index stride' y x) = (jobs x y).1 % 2^route'.bits)
    (x : Fin v.columns) (y : Fin v.rows) :
    (buffer (GPU.Raster.index stride y x),flags x y) =
      (dst (GPU.Raster.index stride' y x),(jobs x y).2) := by
  have saved := (PixelRoutes.frame route' v stride' wide fit jobs proofs dst store).1 x y
  rw [h.full full x y]
  exact (show (dst (GPU.Raster.index stride' y x),(jobs x y).2) =
    LAv3.outcome (CpuPixelOffset.screenSample v x y) cap by
      simpa only [Goal,ite_eq_right full'] using saved.2).symm

open HybridReturnMap (Producer Event finish)

/-- A retry that exhausts the hybrid policy cannot use any of its
previously accepted samples. The ordinary producer can be either GPU
schedule or CPU. Its independent contract applies, even when the
private attempt was Certified. A cancelled attempt yields no frame. -/
theorem restart {α β τ : Type} (push : β → α → β) (initial : β)
    (ordinary : Producer → Option (β × LoopExit)) (selected : Producer)
    (stop : LoopExit) (prior : List α) (suffix : List (Event α))
    (consume : β × LoopExit → Option τ) :
    let run := fun event => (finish push ordinary selected stop
      (prior.map Event.append ++ event :: suffix) initial).bind consume
    run .reject = (ordinary selected).bind consume ∧ run .cancel = none := by
  obtain ⟨reject,cancel⟩ :=
    HybridReturnMap.whole_restart push ordinary selected stop prior suffix initial
  dsimp only
  rw [reject,cancel]
  exact ⟨rfl,rfl⟩

/-- The concrete LA construction interface used by the other producers.
The job includes a selected transform from generated coefficients and
a screened suffix. Its cap is independent of the reference stop. -/
theorem assembled (d : Upload p) (m : OrbitStorage.Mode)
    (v : Viewport) (stride bits cap : ℕ)
    (wide : v.columns ≤ stride) (fit : cap < 2^bits) (live : 0 < r.stop.entered)
    (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
      FullIteration.Accelerated (d.numeric m).errors live (CpuPixelOffset.screenSample v x y) cap)
    (evidence : ∀ x y, (jobs x y).Evidence) (buffer : ℕ → ℕ)
    (writes : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (GPU.Raster.index stride y x) = (jobs x y).result.1 % 2^bits) :
    r.stop = r.driver.terminal r.reference.state r.word r.method ∧
    (∀ j : Fin (r.stop.entered+1), ((OrbitStorage.readers p.plan d.send m).pixel j.val).map
      d.decode = some ((d.numeric m).data.sample j)) ∧
    (∀ (x : Fin v.columns) (y : Fin v.rows),
      (jobs x y).result = LAv3.outcome (CpuPixelOffset.screenSample v x y) cap ∧
      buffer (GPU.Raster.index stride y x) = (ScalarRebase.direct
        (CpuPixelOffset.screenSample v x y) cap 0).1) ∧
    Function.Injective (fun xy : Fin v.columns × Fin v.rows => GPU.Raster.index stride xy.2 xy.1) := by
  obtain ⟨saved,unique⟩ :=
    FullIteration.accelerated_buffer v stride bits wide fit jobs evidence buffer writes
  exact ⟨r.accepted.exit,d.reader m,fun x y =>
    ⟨((jobs x y).certified (evidence x y)).correct,saved x y⟩,unique⟩

/-- Reset skipping is a separate optimization inside the pixel loop.
Both the detector's comparison with ordinary descent and the numerical
argument use the same hybrid reader. -/
theorem resets (d : Upload p) (m : OrbitStorage.Mode)
    (v : Viewport) (stride bits cap : ℕ)
    (wide : v.columns ≤ stride) (fit : cap < 2^bits) (live : 0 < r.stop.entered)
    (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
      LAv3.ResetCycle.Job (d.numeric m).data (CpuPixelOffset.screenSample v x y) cap)
    (buffer : ℕ → ℕ) (writes : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (GPU.Raster.index stride y x) =
        ((jobs x y).finish ((jobs x y).fast live)).1 % 2^bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (GPU.Raster.index stride y x) =
      ((jobs x y).finish (FullIteration.handoff (d.numeric m).errors
        (jobs x y).offset (jobs x y).table live (jobs x y).op (jobs x y).seed).1.state).1 % 2^bits) ∧
    ((∀ x y, (jobs x y).Evidence (d.numeric m).errors live) →
      (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (GPU.Raster.index stride y x) =
        (ScalarRebase.direct (CpuPixelOffset.screenSample v x y) cap 0).1) ∧
      Function.Injective (fun xy : Fin v.columns × Fin v.rows =>
        GPU.Raster.index stride xy.2 xy.1)) :=
  LAv3.ResetCycle.raster (d.numeric m).errors live v stride bits cap wide fit jobs buffer writes

end
end FractalSharkProofs.ReferenceOrbit.HybridPipeline
