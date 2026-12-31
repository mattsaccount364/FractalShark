module

public import FractalSharkProofs.ReferenceOrbit.AdaptiveReferenceContinuation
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
  t : FullReference
  d : Driver
  w : ℕ → ℂ
  zero : w 0 = 0
  finalPoint : Point
  engines : List Engine
  mapped : ℕ
  path : Path choice t d.format w finalPoint engines mapped
  last : finalPoint.index ≤ t.last
  through : (d.bounded w).entered ≤ t.last
  -- The period or cap can occur before a proposed endpoint is needed.
  -- In that case only the intervening protected words are committed.
  fragment : ∀ i, finalPoint.index < i → i ≤ (d.bounded w).entered →
    Protected d.format t.z i (w i)
  live : (d.bounded w).reason ≠ .cancelled

theorem Completed.rows (a : Completed choice) (i : ℕ) (hi : i ≤ (a.d.bounded a.w).entered) :
    Published a.d.format a.t.z i (a.w i) := by
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · rw [a.zero]
    exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [a.t.source.start])))
      (.zero rfl rfl rfl) (.zero rfl rfl rfl))
  exact (a.path.valid a.last).truncate a.fragment i pos hi

/-- Convert the comparison engine's Euclidean step estimates to the
renderer's component sum. Include the initial precision copy on every
edge. At index zero only the engine-specific parameter load is needed. -/
def FullReference.reference (t : FullReference) {n : ℕ} (last : n ≤ t.last) :
    HybridPublication.Reference n where
  anchor := ⟨t.inputX.value,t.inputY.value⟩
  state := t.z
  zero := t.zero
  errors := by
    let c : ℂ := ⟨t.inputX.value,t.inputY.value⟩
    let cost := fun i : ℕ => if i = 0 then 16*t.p.errorUnit else
      (64*‖t.z i‖^2 + 24)*t.p.errorUnit
    refine ⟨fun i => 2*cost i.val + t.p.errorUnit * norm1 c,fun i => ?_⟩
    have h : ‖t.z (i.val+1) - (t.z i.val ^ 2 + t.c.value)‖ ≤ cost i.val := by
      by_cases h : i.val = 0
      · simpa [h,t.zero,cost] using t.first.error t.size
      · simpa only [cost,ite_eq_right h,HybridReturnMap.unitAt_host] using
          (t.steps i.val (Nat.one_le_iff_ne_zero.mpr h) (i.isLt.trans_le last)).error t.size
    change norm1 (t.z (i.val+1) - (t.z i.val ^ 2 + c)) ≤ _
    refine (norm1_sub_triangle _ (t.z i.val ^ 2 + t.c.value) _).trans (add_le_add ?_ ?_)
    · rw [norm1,two_mul]
      exact add_le_add ((Complex.abs_re_le_norm _).trans h) ((Complex.abs_im_le_norm _).trans h)
    · rw [add_sub_add_left_eq_sub]
      exact parameterCopy_error t.copyX t.copyY

/-- Supply the finite target, original coordinate, conversion allowance
and stopping decision to the common numeric rendering pipeline. -/
def Completed.publish (a : Completed choice) : Publication where
  driver := a.d
  method := .adaptive
  stop := a.d.bounded a.w
  reference := a.t.reference a.through
  word := a.w
  accepted := .adaptive fun i hi => a.rows i (HybridPublication.member.mp hi)
  commit := a.live

def Respects (choice : Choice) (es : List Engine) : Prop :=
  ∀ requested, choice = .pin requested → ∀ actual ∈ es, actual = requested

theorem Completed.respects (a : Completed choice) : Respects choice a.engines := by
  intro expected h
  subst choice
  exact a.path.manual

def Contract (a : Completed choice) : Prop :=
  Respects choice a.engines ∧ a.engines.getLast? = some a.t.engine ∧
  a.finalPoint.index = a.engines.length + a.mapped ∧
  a.publish.stop = a.d.bounded a.w ∧
  (∀ i ≤ a.publish.stop.entered,
    |(a.w i).re-(a.t.z i).re| < spacing a.d.format (a.t.z i).re ∧
    |(a.w i).im-(a.t.z i).im| < spacing a.d.format (a.t.z i).im)

theorem contract (a : Completed choice) : Contract a :=
  ⟨a.respects,a.path.target,a.path.counts.2,rfl,fun i hi => (a.rows i hi).bound⟩

/-- At any published row compare with conversion of the same starting
engine at full width. No equality of stopping decisions is assumed.
A comparison with a differently rounded engine has no such guarantee. -/
theorem Completed.comparison (a : Completed choice) {i : ℕ}
    (entered : i ≤ a.publish.stop.entered) {plain : ℂ}
    (realPart : SampleConversion.convert a.d.format (a.t.z i).re = some plain.re)
    (imagPart : SampleConversion.convert a.d.format (a.t.z i).im = some plain.im) :
    |(a.w i).re - plain.re| <
      (1+projectionFactor a.d.format)*spacing a.d.format (a.t.z i).re ∧
    |(a.w i).im - plain.im| <
      (1+projectionFactor a.d.format)*spacing a.d.format (a.t.z i).im := by
  have h := (a.rows i entered).bound
  exact ⟨comparison_gap h.1 realPart,comparison_gap h.2 imagPart⟩

/-- The last observed sample can be inside a final block. If the
completed path ends at or before that stop, only its observed suffix
earns skip credit. Extra ordinary work includes lookahead, replays
and recapture. Fit work must be priced separately. -/
theorem Completed.net (a : Completed choice)
    (through : a.finalPoint.index ≤ a.publish.stop.entered)
    {extra actual : ℕ} (charge : actual = a.engines.length + extra) :
    let mapped := a.mapped + (a.publish.stop.entered - a.finalPoint.index)
    a.publish.stop.entered = a.engines.length + mapped ∧
    (actual < a.publish.stop.entered ↔ extra < mapped) := by
  have count := a.path.counts.2
  dsimp only
  constructor <;> omega

/-- With three products per MT3 update the initial parameter load
must be excluded on both sides. This is an exact break-even test
for numbers of real multiplies, with no assertion about time. -/
theorem Completed.mt3_cost (a : Completed (.pin .team))
    (through : a.finalPoint.index ≤ a.publish.stop.entered) (extra training : ℕ) :
    3 * (a.engines.length - 1 + extra) + training < 3 * (a.publish.stop.entered - 1) ↔
      3 * extra + training < 3 * (a.mapped + (a.publish.stop.entered - a.finalPoint.index)) := by
  have count := a.path.counts.2
  have live := a.path.target
  have pos : 0 < a.engines.length := by
    cases e : a.engines <;> simp_all only [List.getLast?_nil, List.length_cons,
      Nat.zero_lt_succ, reduceCtorEq]
  omega

/-- Cost of a completed run with a reconstructed prefix. Each of the
s nonempty intervals supplies its own seed, so p captured rows charge
p-s recurrence updates. Count the fragment up to the actual stop, even
when the proposed endpoint is never consumed. The common weight is
a per-update accounting unit (for example three CPU scalar products),
not a claim of uniform latency across precisions or arithmetic engines.
Charge training and any other overhead separately in those units. -/
theorem Completed.discovery_cost (a : Completed choice)
    (through : a.finalPoint.index ≤ a.publish.stop.entered)
    {p s : ℕ} (cover : s ≤ p) (extra overhead : ℕ)
    (weight : ℕ) :
    let covered := a.mapped + (a.publish.stop.entered - a.finalPoint.index)
    weight * (a.engines.length-1 + (p-s) + extra) + overhead <
        weight * (a.publish.stop.entered-1) ↔
      weight * (p + extra) + overhead < weight * (covered + s) := by
  have count := a.path.counts.2
  have live := a.path.target
  have seed : 0 < a.engines.length := by
    cases e : a.engines <;> simp_all only [List.getLast?_nil, List.length_cons,
      Nat.zero_lt_succ, reduceCtorEq]
  intro covered
  have parts : a.publish.stop.entered-1 = a.engines.length-1 + covered := by
    dsimp only [covered]
    omega
  have rebuild : p + extra = p-s + extra + s := by omega
  rw [parts, rebuild, Nat.add_assoc (a.engines.length-1)]
  simp only [Nat.mul_add]
  omega

/-- All six menu options deliver the same *kind* of guarantee. The
actual words and actual period of different attempts need not agree. -/
theorem auto (a : Completed .auto) : Contract a := contract a
theorem st (a : Completed (.pin .st)) : Contract a := contract a
theorem mt2 (a : Completed (.pin .mt2)) : Contract a := contract a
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
