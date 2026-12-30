module

public import FractalSharkProofs.ReferenceOrbit.HybridPublication
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Bit-level storage and the numerical error seen by a pixel.
A packet ties both readers to the same emitted list. Conversion to
a paired mantissa happens at the upload boundary. In RC it acts on
waypoints, so construction and pixel replay can follow distinct paths. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HybridDelivery
noncomputable section

open HybridPublication
open Lossless (Sample)

/-- The exact encoder is format-specific. Even if signed zeros or HDR
representations decode identically the same emitted bits must reach the
storage planner. The origin belongs to the emitted list. -/
structure Packet (r : Publication) (b : ℕ) where
  plan : OrbitStorage.Plan b
  wire : ℕ → Sample b
  unpack : Sample b → ℂ
  input : plan.xs = (Indices r.stop).map wire
  represents : ∀ i ≤ r.stop.entered, unpack (wire i) = r.word i

variable {r : Publication} {b i : ℕ}

theorem Packet.length (p : Packet r b) : p.plan.xs.length = r.stop.entered+1 := by
  rw [p.input,Indices,serial_samples,List.length_map,List.length_range]

theorem Packet.last (p : Packet r b) : p.plan.points.last = r.stop.entered :=
  Nat.succ.inj (p.plan.length.trans p.length)

theorem Packet.read (p : Packet r b) {j : ℕ} (hj : j ≤ r.stop.entered) :
    p.plan.xs[j]? = some (p.wire j) := by
  simp [p.input,Indices,serial_samples,Nat.lt_succ_of_le hj]

theorem Packet.origin (p : Packet r b) : p.plan.origin = p.wire 0 := by
  have h := p.plan.retained 0 p.plan.points.positive
  rw [p.plan.points.first,p.plan.points.origin,p.read (Nat.zero_le _)] at h
  exact (Option.some.inj h).symm

/-- Indexed reads use the sequential control as specification even
when the query sequence runs backward or visits a sample many times. -/
def Packet.source (p : Packet r b) (m : OrbitStorage.Mode) (j : ℕ) : Sample b :=
  match m with
  | .lossyRC => (OrbitStorage.serial p.plan.points p.plan.constructionStep j).value
  | _ => p.wire j

def Packet.target (p : Packet r b) (send : Sample b → Sample b)
    (m : OrbitStorage.Mode) (j : ℕ) : Sample b :=
  match m with
  | .lossyRC =>
    (OrbitStorage.serial (OrbitStorage.convert p.plan.points send) p.plan.pixelStep j).value
  | _ => send (p.wire j)

theorem Packet.access (p : Packet r b) (send : Sample b → Sample b) (m : OrbitStorage.Mode)
    (j : ℕ) :
    let read := OrbitStorage.readers p.plan send m
    read.construction j = (if j ≤ r.stop.entered then some (p.source m j) else none) ∧
    read.pixel j = (if j ≤ r.stop.entered then some (p.target send m j) else none) := by
  rw [OrbitStorage.samples]
  have raw : p.plan.xs[j]? = if j ≤ r.stop.entered then some (p.wire j) else none := by
    split
    · exact p.read ‹_›
    · apply List.getElem?_eq_none
      rw [p.length]
      omega
  cases m <;> by_cases test : j ≤ r.stop.entered <;>
    simp [OrbitStorage.reference,OrbitStorage.plain,OrbitStorage.sequential,
      OrbitStorage.convert,source,target,raw,p.last,List.getElem?_map,test]

/-- Direct access to a compressed table cannot expand the published
horizon. This includes any speculative samples beyond the terminal test. -/
theorem Packet.extent (p : Packet r b) (send : Sample b → Sample b)
    (m : OrbitStorage.Mode) (j : ℕ) :
    ((OrbitStorage.readers p.plan send m).pixel j).isSome ↔ j ≤ r.stop.entered := by
  rw [(p.access send m j).2]
  split <;> simp_all

/-- A conversion can still be inexact even if the source is lossless.
All charges here are exact discrepancies, which may be replaced by
outward upper bounds in a concrete arithmetic certificate. -/
structure Upload (p : Packet r b) where
  send : Sample b → Sample b
  decode : Sample b → ℂ
  zero : decode (send p.plan.origin) = 0

variable {p : Packet r b}

def Upload.word (d : Upload p) (m : OrbitStorage.Mode) (j : ℕ) :=
  d.decode (p.target d.send m j)

def Upload.charge (d : Upload p) (m : OrbitStorage.Mode) (j : ℕ) : ℝ :=
  norm1 (d.word m j-r.word j)

theorem Upload.first (d : Upload p) (m : OrbitStorage.Mode) : d.word m 0 = 0 := by
  cases m with
  | lossyRC => exact d.zero
  | _ => simpa only [word,Packet.target,← p.origin] using d.zero

theorem Upload.direct (d : Upload p) {m : OrbitStorage.Mode} (exact : m ≠ .lossyRC)
    {j : ℕ} (hj : j ≤ r.stop.entered) :
    p.unpack (p.source m j) = r.word j ∧
    d.charge m j = norm1 (d.decode (d.send (p.wire j))-p.unpack (p.wire j)) := by
  cases m with
  | lossyRC => contradiction
  | _ => exact ⟨p.represents j hj,by rw [p.represents j hj];rfl⟩

theorem Upload.unchanged (d : Upload p) {m : OrbitStorage.Mode} (exact : m ≠ .lossyRC)
    {j : ℕ} (hj : j ≤ r.stop.entered)
    (same : d.decode (d.send (p.wire j)) = p.unpack (p.wire j)) : d.charge m j = 0 := by
  rw [(d.direct exact hj).2,same,sub_self,norm1_zero]

def Upload.numeric (d : Upload p) (m : OrbitStorage.Mode) : PixelRoutes.Publication :=
  r.numeric.replay (fun j => d.word m j.val) (d.first m)
    (fun j => d.charge m j.val) (fun _ => le_rfl)

/-- Every numerical proof uses exactly the sample returned by the
pixel handle, at exactly the logical index delivered by the driver. -/
theorem Upload.reader (d : Upload p) (m : OrbitStorage.Mode)
    (j : Fin (r.stop.entered+1)) :
    ((OrbitStorage.readers p.plan d.send m).pixel j.val).map d.decode =
      some ((d.numeric m).data.sample j) := by
  rw [(p.access d.send m j).2,ite_eq_left (Nat.le_of_lt_succ j.isLt)]
  rfl

theorem Upload.edge (d : Upload p) (m : OrbitStorage.Mode) (j : Fin r.stop.entered) :
    let u := d.word m j.val
    let e := d.charge m j.val
    norm1 (d.word m (j.val+1)-(u^2+r.reference.anchor)) ≤
      d.charge m (j.val+1)+r.numeric.errors.bound j+(2*norm1 u+e)*e := by
  have h := (d.numeric m).errors.valid j
  change norm1 (d.word m (j.val+1)-(d.word m j.val^2+r.reference.anchor)) ≤ _ + 0 at h
  rw [add_zero] at h
  exact h

/-- Dense sequential control for a whole renderer. A single choice of
grouping, arithmetic, upload conversion and offset order is fixed. -/
def control (p : Packet r b) (renderer : Lossless.Renderer b i)
    (cfg : Lossless.Settings i) (m : OrbitStorage.Mode) :=
  let reader := OrbitStorage.reference p.plan renderer.sample m
  Lossless.render renderer cfg (r.stop.entered+1) reader.construction reader.pixel .dense

theorem controlled (p : Packet r b) (renderer : Lossless.Renderer b i)
    (cfg : Lossless.Settings i) (m : OrbitStorage.Mode) (rows : Lossless.Storage b i)
    (width : Lossless.Counter i) :
    OrbitStorage.draw p.plan renderer cfg rows m = control p renderer cfg m := by
  rw [OrbitStorage.pixels p.plan renderer cfg rows m width, p.length]
  rfl

/-- Equality holds for both LA versions, every step size and either
row representation. It compares only methods that preserve all words. -/
theorem exact_plane (p : Packet r b) (renderer : Lossless.Renderer b i)
    (cfg : Lossless.Settings i) {m : OrbitStorage.Mode} (rows : Lossless.Storage b i)
    (width : Lossless.Counter i) (exact : m ≠ .lossyRC) :
    OrbitStorage.draw p.plan renderer cfg rows m =
      Lossless.raw renderer cfg ((Indices r.stop).map p.wire) := by
  rw [(OrbitStorage.exact_modes p.plan renderer cfg rows m exact width).2,p.input]

/-- A certified encoding reaches the same bit plane as raw ST. This
equality can hold even at an unresolved numerical escape comparison.
Only the arithmetic correctness proof requires margins. -/
theorem certified_plane (p : Packet r b) {fast : ℕ → ℂ} {rx ry : ℕ → ℝ}
    (h : Strict r.driver r.reference.state fast rx ry)
    (used : r.stop = r.driver.strict fast)
    (pack : HybridReturnMap.WordPair → Sample b)
    (physical : ∀ j ≤ r.stop.entered,
      p.wire j = pack (HybridReturnMap.keys r.driver.format fast j))
    (renderer : Lossless.Renderer b i) (cfg : Lossless.Settings i)
    {m : OrbitStorage.Mode} (rows : Lossless.Storage b i)
    (width : Lossless.Counter i) (exact : m ≠ .lossyRC) :
    OrbitStorage.draw p.plan renderer cfg rows m = Lossless.raw renderer cfg
      ((Indices (r.driver.strict r.reference.state)).map
        fun j => pack (HybridReturnMap.keys r.driver.format r.reference.state j)) := by
  rw [exact_plane p renderer cfg rows width exact,← h.packed pack,← used]
  exact congrArg _ (List.map_congr_left fun j hj => physical j (member.mp hj))

/-- Lossy equality uses a common deterministic waypoint builder and
the same arithmetic on each side. It does not identify RC with raw. -/
theorem certified_choice {d : Driver} {z fast : ℕ → ℂ} {rx ry : ℕ → ℝ}
    (h : Strict d z fast rx ry) (pack : HybridReturnMap.WordPair → Sample b)
    (build : List (Sample b) → Option (OrbitStorage.Plan b))
    (renderer : Lossless.Renderer b i) (cfg : Lossless.Settings i)
    (m : OrbitStorage.Mode) (rows : Lossless.Storage b i) (width : Lossless.Counter i) :
    let draw := fun s storage => (build ((Indices (d.strict s)).map
      (fun j => pack (HybridReturnMap.keys d.format s j)))).map
        (fun plan => OrbitStorage.draw plan renderer cfg storage m)
    draw fast rows = draw z .dense := by
  dsimp only
  rw [h.packed pack]
  cases build _ with
  | none => rfl
  | some plan =>
    simp only [Option.map_some,OrbitStorage.pixels _ _ _ _ _ width]

end
end FractalSharkProofs.ReferenceOrbit.HybridDelivery
