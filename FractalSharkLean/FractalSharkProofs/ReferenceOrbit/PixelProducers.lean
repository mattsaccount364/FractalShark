module
public import FractalSharkProofs.ReferenceOrbit.PixelRoutes
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OrbitAgreement
public import FractalSharkProofs.ReferenceOrbit.TransformExecution
import Mathlib.Tactic.NormNum

/-! The producer may change while a stored pixel keeps its meaning. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.PixelRoutes
open GPU ScalarRebase LAv3
noncomputable section

-- A delivery binds downstream evidence to the same stored samples. For a
-- compressed consumer read is the stream after decoding and any corrections.
structure Publication where
  anchor : ℂ
  data : Prefix
  errors : Residual data anchor

namespace Publication
def mpir {prec : MPIR.Precision} {coeff : ℝ} {last : ℕ}
    (x : MPIRViewportPrefix prec coeff last) : Publication :=
  ⟨x.anchor,_,cpu x⟩

def gpu {working : ℂ} (d : Dispatch.Device working) (s : ℕ → ParallelOrbit.Schedule)
    (g : ℕ → OutputGrid) (rd : ℕ → FeatureEndpoint.Jet → ℂ × ℂ) (anchor : ℂ) (n : ℕ) :
    Publication := ⟨anchor,_,Rounded.certified d s g rd anchor n⟩

def replay (x : Publication) (read : Fin (x.data.last+1) → ℂ) (zero : read 0 = 0)
    (cost : Fin (x.data.last+1) → ℝ) (bound : ∀ i, norm1 (read i - x.data.sample i) ≤ cost i) :
    Publication := ⟨x.anchor,_,x.errors.convert read zero cost bound⟩

-- The two GPU multiplication backends may choose independently at each
-- iteration. Decode must use the same layout, exit and grid on both sides.
open GPU.Research.OrbitAgreement in
theorem switch_gpu {α β : Type} (issue : α → Option (Job α)) (sample : α → β)
    (left right : α → Option ParallelOrbit.Schedule) (n : ℕ) (initial : α)
    (decode : List β × α → Publication) :
    decode (GPU.Research.OrbitAgreement.run issue sample left n initial) = decode (GPU.Research.OrbitAgreement.run issue sample right n initial) :=
  congrArg decode (trajectory issue sample left right n initial)

-- In dynamic precision only validated samples may inherit the fixed
-- run's delivery bound. A failed check needs its own residual estimate.
theorem dynamic {prec : MPIR.Precision} {coeff : ℝ} {last : ℕ}
    (x : MPIRViewportPrefix prec coeff last) (f : SampleConversion.Format)
    (exit : LoopExit) (published : ∀ i : Fin (last+1), i.val ∈ exit.samples .mt9)
    (dyn : ℕ → ℂ) (e : ℕ → ℝ) (origin : dyn 0 = x.state 0)
    (cert : ∀ n ∈ exit.samples .mt9, n ∈ MT9.checkedStates exit →
      SampleConversion.Certified f (dyn n).re (x.state n).re (e n) ∧
      SampleConversion.Certified f (dyn n).im (x.state n).im (e n))
    (read : Fin (last+1) → ℂ)
    (native : ∀ i, SampleConversion.convert f (dyn i.val).re = some (read i).re ∧
                   SampleConversion.convert f (dyn i.val).im = some (read i).im) :
    ∀ i, SampleConversion.convert f (x.state i.val).re = some (read i).re ∧
         SampleConversion.convert f (x.state i.val).im = some (read i).im := by
  intro i
  have h := SampleConversion.accepted_prefix_eq f exit dyn x.state e origin cert i.val (published i)
  exact ⟨(congrArg (fun q => q.1.2) h).symm.trans (native i).1,
    (congrArg (fun q => q.2.2) h).symm.trans (native i).2⟩

theorem buffers (x y : Publication) (a b : Route) (view : Viewport) (cap stride : ℕ)
    (live : 0 < x.data.last) (other : 0 < y.data.last)
    (full : a.kind ≠ .partialLA) (full' : b.kind ≠ .partialLA)
    (wide : view.columns ≤ stride) (fit : cap < 2^a.bits) (fit' : cap < 2^b.bits)
    (u v : Fin view.columns → Fin view.rows → ℕ × Bool)
    (left : ∀ (i : Fin view.columns) (j : Fin view.rows),
      Evidence x.errors live (CpuPixelOffset.screenSample view i j) cap a.kind (u i j))
    (right : ∀ (i : Fin view.columns) (j : Fin view.rows),
      Evidence y.errors other (CpuPixelOffset.screenSample view i j) cap b.kind (v i j))
    (first second : ℕ → ℕ)
    (writes : ∀ (i : Fin view.columns) (j : Fin view.rows),
      first (Raster.index stride j i) = (u i j).1 % 2^a.bits)
    (writes' : ∀ (i : Fin view.columns) (j : Fin view.rows),
      second (Raster.index stride j i) = (v i j).1 % 2^b.bits) :
    ∀ (i : Fin view.columns) (j : Fin view.rows),
      first (Raster.index stride j i) = second (Raster.index stride j i) := by
  intro i j
  rw [((frame a view stride wide fit u left first writes).1 i j).1,
      ((frame b view stride wide fit' v right second writes').1 i j).1,
      agree full full' (left i j) (right i j)]

end Publication

namespace RoundedExample
-- A one-interval reference at 1/2 + 2^-27 is narrowed to exactly 1/2.
-- The parameter and the physical pixel are distinct. The delivered sample
-- is used as working center, hence the represented pixel offset is zero.
def source : ℝ := 1/2 + 1/2^27
def host : MPIRViewportPrefix ⟨2,by decide⟩ 32 1 where
  anchor := source
  working := source
  state i := if i = 0 then 0 else (source:ℂ)
  coefficient_nonneg := by norm_num
  copy_error := by
    rw [sub_self,norm1_zero]
    exact mul_nonneg (MPIR.Precision.errorUnit_pos _).le (norm1_nonneg _)
  working_size := le_rfl
  zero := rfl
  first := rfl
  step_error := by intros; omega

-- A near-return publishes the terminal entry without issuing another job.
def device : Dispatch.Device (source:ℂ) :=
  ⟨fun _ _ => none,by simp,fun _ _ => true,fun _ _ => false⟩

def gpu := Publication.gpu device ParallelOrbit.bisect
  (fun _ => ⟨1/2^64,1/2^64,by norm_num,by norm_num⟩) (fun _ _ => (0,0)) source 1

theorem narrow : SampleConversion.convert .float32 source = some (1/2) := by
  have expo : SampleConversion.exponent source = 0 :=
    SampleConversion.exponent_of_bin (by norm_num [source]) (by norm_num [source])
  rw [SampleConversion.convert,ite_eq_right (by norm_num [source] : source ≠ 0),expo]
  norm_num [SampleConversion.extract,SampleConversion.finish,SampleConversion.Format.narrows,
    SampleConversion.Format.extractionUnit,SampleConversion.Format.extractionShift,
    SampleConversion.Format.narrowingUnit,SampleConversion.Format.narrowingShift,
    SampleConversion.Format.isHdr,MPIR.truncate,SampleConversion.nearestEven,source]

theorem both (i : Fin 2) :
    (Publication.mpir host).data.sample i = gpu.data.sample i ∧
    SampleConversion.convert .float32 (gpu.data.sample i).re = some (ActiveExample.ref.sample i).re ∧
    SampleConversion.convert .float32 (gpu.data.sample i).im = some (ActiveExample.ref.sample i).im := by
  rcases show i = 0 ∨ i = 1 by
    rcases i with ⟨i,hi⟩
    rcases show i = 0 ∨ i = 1 by omega with rfl|rfl <;> decide +revert
    with rfl | rfl
  · change (0:ℂ) = 0 ∧ SampleConversion.convert .float32 (0:ℂ).re = some (0:ℂ).re ∧
      SampleConversion.convert .float32 (0:ℂ).im = some (0:ℂ).im
    simp [SampleConversion.convert_zero]
  · change (source:ℂ) = source ∧
      SampleConversion.convert .float32 (source:ℂ).re = some (1/2:ℂ).re ∧
      SampleConversion.convert .float32 (source:ℂ).im = some (1/2:ℂ).im
    norm_num [narrow,SampleConversion.convert_zero]

def gpuDelivery : Residual ActiveExample.ref (source:ℂ) :=
  delivered gpu.errors .float32 ActiveExample.ref.sample rfl (fun i => (both i).2)

def cpuDelivery : Residual ActiveExample.ref (source:ℂ) :=
  delivered (cpu host) .float32 ActiveExample.ref.sample rfl (fun i => by
    change SampleConversion.convert _ ((Publication.mpir host).data.sample i).re = _ ∧
      SampleConversion.convert _ ((Publication.mpir host).data.sample i).im = _
    rw [(both i).1]
    exact (both i).2)

-- The equality to ActiveExample.ref above connects both producers to the
-- same AT, accepted row, reset, rejection and scalar suffix for every cap.
theorem stored (n : ℕ) (fit : n+3 < 2^32) :
    let s := (ActiveExample.run n).1.state
    let out := FullIteration.observe (ScalarRebase.run exact 0 (n+3-s.iteration) s)
    ActiveExample.ref.residual source ⟨0,by decide⟩ ≠ 0 ∧
    s.iteration = 2 ∧ out = outcome (1/2) (n+3) ∧
    out.1 % 2^32 = (outcome (1/2) (n+3)).1 ∧ out.1 % 2^64 = (outcome (1/2) (n+3)).1 := by
  intro s out
  have ok : out = outcome (1/2) (n+3) := ActiveExample.pixel n
  have le : out.1 ≤ n+3 := by
    rw [ok]
    exact (FullIteration.direct_fits (1/2) (n+3) 0).1.trans (by omega)
  refine ⟨?_,(ActiveExample.handoff n).2.1,ok,?_,?_⟩
  · change (1/2:ℂ) - (0^2 + source) ≠ 0
    norm_num [source]
  · rw [Nat.mod_eq_of_lt (le.trans_lt fit),ok]
  · rw [Nat.mod_eq_of_lt (show out.1 < 2^64 by omega),ok]

-- In the seven-update case both decoded streams feed the same recurrence.
-- Check the stopping index numerically, independently of the traversal proof.
set_option maxHeartbeats 1000000 in
theorem seven :
    let j : Fin ActiveExample.ref.last := ⟨0,by decide⟩
    let err := norm1 (ActiveExample.ref.residual source j)
    let s := (ActiveExample.run 4).1.state
    let out := FullIteration.observe (ScalarRebase.run exact 0 (7-s.iteration) s)
    err ≤ cpuDelivery.bound j ∧ err ≤ gpuDelivery.bound j ∧
    out = (4,true) ∧ out.1 % 2^32 = 4 ∧ out.1 % 2^64 = 4 := by
  intro j err s out
  have count : outcome (1/2) 7 = (4,true) := by
    norm_num [outcome,direct,orbit,Complex.normSq_apply]
  have ok : out = outcome (1/2) 7 := (stored 4 (by decide)).2.2.1
  exact ⟨cpuDelivery.valid j,gpuDelivery.valid j,ok.trans count,
    by rw [ok,count]; decide,by rw [ok,count]; decide⟩

end RoundedExample
end
end FractalSharkProofs.ReferenceOrbit.PixelRoutes
