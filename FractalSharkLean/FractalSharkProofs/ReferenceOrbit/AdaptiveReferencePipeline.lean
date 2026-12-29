module

public import FractalSharkProofs.ReferenceOrbit.AdaptiveReferencePath
public import FractalSharkProofs.ReferenceOrbit.HybridPipeline

/-! Carry a checked Adaptive trajectory through the existing actual
stopping rule, representation choice, upload and renderer. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.AdaptiveReference

noncomputable section
open AdaptiveEngines ReturnMapChain
open AdaptiveReturnMap (spacing)
open InterpolatedReturnMap (Published)
open HybridPublication (Driver Publication)
open HybridDelivery (Packet Upload)

variable {choice : Choice}

/-- The driver stops on the checked rounded pair, including inside a
proposed jump. An unpublished suffix need never be encoded or drawn. -/
structure Completed (choice : Choice) where
  t : Serial
  d : Driver
  w : ℕ → ℂ
  zero : w 0 = 0
  finalPoint : Point
  engines : List Engine
  mapped : ℕ
  path : Path choice t d.format w finalPoint engines mapped
  last : finalPoint.index ≤ t.last
  through : (d.bounded w).entered ≤ finalPoint.index
  live : (d.bounded w).reason ≠ .cancelled

theorem Completed.rows (a : Completed choice) (i : ℕ) (hi : i ≤ (a.d.bounded a.w).entered) :
    Published a.d.format a.t.z i (a.w i) := by
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · rw [a.zero]
    exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [a.t.source.start])))
      (.zero rfl rfl rfl) (.zero rfl rfl rfl))
  exact (a.path.valid a.last).checked i pos (hi.trans a.through)

/-- This value supplies the actual finite source, conversion allowance,
stop and original coordinates to the common numeric rendering pipeline. -/
def Completed.publish (a : Completed choice) : Publication :=
  HybridPublication.fromSteps (d := a.d) (w := a.w) (e := a.d.bounded a.w) (method := .adaptive)
    a.t.inputX a.t.inputY a.t.c a.t.s a.t.copyX a.t.copyY a.t.zero a.t.firstX a.t.firstY
    (fun i lo hi => a.t.steps i lo (hi.trans_le (a.through.trans a.last)))
    (.adaptive fun i hi => a.rows i (HybridPublication.member.mp hi)) a.live

def Respects (choice : Choice) (es : List Engine) : Prop :=
  ∀ requested, choice = .pin requested → ∀ actual ∈ es, actual = requested

theorem Completed.respects (a : Completed choice) : Respects choice a.engines := by
  intro expected h
  subst choice
  exact a.path.manual

def Contract (a : Completed choice) : Prop :=
  Respects choice a.engines ∧ a.finalPoint.index = a.engines.length + a.mapped ∧
  a.publish.stop = a.d.bounded a.w ∧
  (∀ i ≤ a.publish.stop.entered,
    |(a.w i).re-(a.t.z i).re| < spacing a.d.format (a.t.z i).re ∧
    |(a.w i).im-(a.t.z i).im| < spacing a.d.format (a.t.z i).im)

theorem contract (a : Completed choice) : Contract a :=
  ⟨a.respects,a.path.counts.2,rfl,fun i hi => (a.rows i hi).bound⟩

/-- All five menu options deliver the same *kind* of guarantee. The
actual words and actual period of different attempts need not agree. -/
theorem auto (a : Completed .auto) : Contract a := contract a
theorem st (a : Completed (.pin .st)) : Contract a := contract a
theorem mt3 (a : Completed (.pin .team)) : Contract a := contract a
theorem direct (a : Completed (.pin .gpuDirect)) : Contract a := contract a
theorem ntt (a : Completed (.pin .ntt)) : Contract a := contract a

/-- This theorem continues the very same path through the storage plan,
upload and LA row reader to each counter. The evidence in Plane concerns
the control calculation on the delivered samples, never the packed output. -/
theorem end_to_end (a : Completed choice) {b : ℕ} {p : Packet a.publish b} {d : Upload p}
    {route : PixelRoutes.Route} {v : Viewport} {cap stride : ℕ}
    (plane : HybridPipeline.Plane d route v cap)
    (rows : Lossless.Storage b route.bits) (wide : v.columns ≤ stride) (buffer : ℕ → ℕ)
    (write : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (GPU.Raster.index stride y x) = (plane.atSample rows x y).toNat) :
    Contract a ∧
    (∀ j : Fin (a.publish.stop.entered+1),
      ((OrbitStorage.readers p.plan d.send (HybridPipeline.storage route)).pixel j.val).map
        d.decode = some ((d.numeric (HybridPipeline.storage route)).data.sample j)) ∧
    plane.output rows = HybridDelivery.control p plane.renderer plane.config
      (HybridPipeline.storage route) ∧
    HybridPipeline.Result route v stride cap plane.flags buffer :=
  ⟨contract a,d.reader _,(plane.complete rows).1,plane.stored rows wide buffer write⟩

end
end FractalSharkProofs.ReferenceOrbit.AdaptiveReference
