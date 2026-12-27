module
public import FractalSharkProofs.ReferenceOrbit.OrbitStorageMode
public import FractalSharkProofs.ReferenceOrbit.LosslessRenderer
public import FractalSharkProofs.ReferenceOrbit.SimpleReplay

/-! The five representations share a construction reader, a per-pixel reader
and one LA renderer. Only the choice of reference against which to check the
returned words depends on fidelity. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.OrbitStorage
open Lossless

variable {w i : Nat} {α : Type} {seed : α}

-- The reference decoder walks once from slot zero. The production reader
-- may seek directly to any sample. The proofs share the same waypoint values
-- and deterministic step, even when rounding differs between two consumers.
def serial (t : SimpleReplay.Table α seed) (step : α → α) : Nat → SimpleReplay.Cache α
  | 0 => ⟨0,0,seed⟩
  | n+1 => (serial t step n).next t step

theorem serial_valid (t : SimpleReplay.Table α seed) (step : α → α) (n : Nat) :
    (serial t step n).Valid t step ∧ (serial t step n).sample = n := by
  induction n with
  | zero =>
    refine ⟨⟨⟨t.positive, ?_, ?_⟩, ?_⟩, rfl⟩
    · simp [serial,t.first]
    · intro _
      simpa [serial,t.first] using t.ordered (show 0 < 0+1 by decide)
    · simp [serial,SimpleReplay.Table.replay,t.origin,SimpleReplay.advance]
  | succ n ih =>
    refine ⟨SimpleReplay.Cache.next_valid ih.1, ?_⟩
    rw [serial,SimpleReplay.Cache.next]
    split <;> exact congrArg Nat.succ ih.2

def seek (t : SimpleReplay.Table α seed) (step : α → α) (n : Nat) : Option α :=
  if n ≤ t.last then some (t.read step n) else none

def sequential (t : SimpleReplay.Table α seed) (step : α → α) (n : Nat) : Option α :=
  if n ≤ t.last then some (serial t step n).value else none

theorem seek_eq_sequential (t : SimpleReplay.Table α seed) (step : α → α) :
    seek t step = sequential t step := by
  funext n
  obtain ⟨valid, index⟩ := serial_valid t step n
  simp only [seek,sequential,SimpleReplay.Cache.hit valid,index]

/-- A paired RC upload converts each *waypoint* to the target arithmetic.
Replaying paired values need not commute with splitting a replayed double. -/
def convert (t : SimpleReplay.Table α seed) (f : α → α) : SimpleReplay.Table α (f seed) where
  last := t.last
  count := t.count
  positive := t.positive
  index := t.index
  value k := f (t.value k)
  first := t.first
  origin := congrArg f t.origin
  ordered := t.ordered
  inRange := t.inRange

/-- The common input is the published word sequence. The RC compressor can
choose any increasing subset containing the origin. Its threshold, precision
and numerical error bounds are separate from the access guarantee. -/
structure Plan (w : Nat) where
  xs : List (Sample w)
  blocks : Codec w
  upload : Upload
  strategy : Strategy (Sample w)
  origin : Sample w
  points : SimpleReplay.Table (Sample w) origin
  length : points.last + 1 = xs.length
  retained : ∀ k, k < points.count → xs[points.index k]? = some (points.value k)
  constructionStep : Sample w → Sample w
  pixelStep : Sample w → Sample w

structure Readers (w : Nat) where
  construction : OrbitReader w
  pixel : OrbitReader w

def plain (p : Plan w) (publish : Sample w → Sample w) : Readers w :=
  ⟨(p.xs[·]?), ((p.xs.map publish)[·]?)⟩

/-- The two handles correspond to LA construction and the pixel loop.
Both handle arbitrary query orders and out-of-range indices. -/
def readers (p : Plan w) (publish : Sample w → Sample w) : Mode → Readers w
  | .uncompressed => plain p publish
  | .lossyRC => ⟨seek p.points p.constructionStep, seek (convert p.points publish) p.pixelStep⟩
  | .lossless method =>
    let c := {p.blocks with method := method}
    let d := intern p.strategy p.xs
    ⟨readOrbit c .packed id d, readOrbit c p.upload publish d⟩

def reference (p : Plan w) (publish : Sample w → Sample w) : Mode → Readers w
  | .lossyRC => ⟨sequential p.points p.constructionStep,
                sequential (convert p.points publish) p.pixelStep⟩
  | _ => plain p publish

theorem samples (p : Plan w) (publish : Sample w → Sample w) (m : Mode) :
    readers p publish m = reference p publish m := by
  cases m with
  | uncompressed => rfl
  | lossyRC => simp only [readers,reference,seek_eq_sequential]
  | lossless method =>
    simp only [readers,reference,plain]
    congr 1
    · funext n
      rw [readOrbit_exact,List.map_id]
    · exact funext (readOrbit_exact _ _ _ _ _)

theorem seek_waypoint (t : SimpleReplay.Table α seed) (step : α → α) (k : Nat)
    (hk : k < t.count) : seek t step (t.index k) = some (t.value k) := by
  have atSlot : t.Covers k (t.index k) :=
    ⟨hk, le_rfl, fun _ => t.ordered (Nat.lt_succ_self k)⟩
  have found := t.cover_unique (t.predecessor_covers _) atSlot
  rw [seek,ite_eq_left (t.inRange k hk),SimpleReplay.Table.read,found,
      SimpleReplay.Table.replay,Nat.sub_self,SimpleReplay.advance]

/-- Every retained word, even a signed zero or a noncanonical HDR origin,
survives RC. No such equality is assumed for an omitted word. -/
theorem waypoint (p : Plan w) (publish : Sample w → Sample w) (k : Nat)
    (hk : k < p.points.count) :
    (readers p publish .lossyRC).construction (p.points.index k) = p.xs[p.points.index k]? ∧
    (readers p publish .lossyRC).pixel (p.points.index k) =
      (p.xs[p.points.index k]?).map publish := by
  rw [p.retained k hk]
  exact ⟨seek_waypoint p.points _ _ hk, seek_waypoint (convert p.points publish) _ k hk⟩

/-- At an omitted index, word identity requires one exact prediction
from the preceding *published* sample. Test the word representation in
use here, including the two HDR exponents when present. -/
def FollowsGaps (t : SimpleReplay.Table α seed) (step : α → α) (xs : List α) : Prop :=
  ∀ n, n+1 ≤ t.last → (∀ k, k < t.count → t.index k ≠ n+1) →
    xs[n+1]? = (xs[n]?).map step

theorem seek_gap (t : SimpleReplay.Table α seed) (step : α → α) (n : Nat)
    (inside : n+1 ≤ t.last) (gap : ∀ k, k < t.count → t.index k ≠ n+1) :
    seek t step (n+1) = (seek t step n).map step := by
  let c := serial t step n
  obtain ⟨valid, index⟩ : c.Valid t step ∧ c.sample = n := serial_valid t step n
  have skip : ¬ (c.waypoint+1 < t.count ∧ t.index (c.waypoint+1) ≤ c.sample+1) := by
    rintro ⟨existsNext, le⟩
    have lt := valid.1.2.2 existsNext
    exact gap _ existsNext (by omega)
  rw [seek_eq_sequential, sequential, ite_eq_left inside, sequential, ite_eq_left (by omega)]
  change some (c.next t step).value = (some c.value).map step
  rw [SimpleReplay.Cache.next, ite_eq_right skip]
  rfl

/-- With the origin and retained values fixed, the local gap test is
both necessary and sufficient for equality of the entire reader. -/
theorem seek_eq_list_iff (t : SimpleReplay.Table α seed) (step : α → α) (xs : List α)
    (length : t.last+1 = xs.length)
    (retained : ∀ k, k < t.count → xs[t.index k]? = some (t.value k)) :
    seek t step = (xs[·]?) ↔ FollowsGaps t step xs := by
  constructor
  · intro eq n inside gap
    simpa only [eq] using seek_gap t step n inside gap
  · intro follows
    funext n
    induction n with
    | zero =>
      simpa only [t.first] using
        (seek_waypoint t step 0 t.positive).trans (retained 0 t.positive).symm
    | succ n ih =>
      by_cases inside : n+1 ≤ t.last
      · by_cases hit : ∃ k, k < t.count ∧ t.index k = n+1
        · obtain ⟨k,hk,atIndex⟩ := hit
          rw [← atIndex, seek_waypoint _ _ _ hk, retained k hk]
        · have gap : ∀ k, k < t.count → t.index k ≠ n+1 :=
            fun k hk eq => hit ⟨k,hk,eq⟩
          rw [seek_gap t step n inside gap, ih, follows n inside gap]
      · rw [seek, ite_eq_right inside, List.getElem?_eq_none (by omega)]

/-- Even exact replay at construction precision does not justify skipping
the second test. Converted waypoints use the target recurrence. -/
theorem rc_reads_iff (p : Plan w) (publish : Sample w → Sample w) :
    readers p publish .lossyRC = plain p publish ↔
      FollowsGaps p.points p.constructionStep p.xs ∧
      FollowsGaps (convert p.points publish) p.pixelStep (p.xs.map publish) := by
  have length : (convert p.points publish).last+1 = (p.xs.map publish).length := by
    simpa only [convert,List.length_map] using p.length
  have retained : ∀ k, k < (convert p.points publish).count →
      (p.xs.map publish)[(convert p.points publish).index k]? =
        some ((convert p.points publish).value k) := by
    intro k hk
    simp only [convert,List.getElem?_map,p.retained k hk,Option.map_some]
  rw [readers, plain, Readers.mk.injEq,
      seek_eq_list_iff _ _ _ p.length p.retained, seek_eq_list_iff _ _ _ length retained]

def draw (p : Plan w) (r : Renderer w i) (cfg : Settings i) (rows : Storage w i) (m : Mode) :=
  let v := readers p r.sample m
  render r cfg p.xs.length v.construction v.pixel rows

/-- A common end-to-end theorem, including the RC control. The specification
uses dense rows and a sequential oracle. Version, step size, acceptance and
all arithmetic operations are held fixed across the two sides. -/
theorem pixels (p : Plan w) (r : Renderer w i) (cfg : Settings i)
    (rows : Storage w i) (m : Mode) (width : Counter i) :
    draw p r cfg rows m =
      render r cfg p.xs.length (reference p r.sample m).construction
        (reference p r.sample m).pixel .dense := by
  unfold draw
  rw [samples]
  exact storage_exact _ _ _ _ _ _ width

theorem exact_modes (p : Plan w) (r : Renderer w i) (cfg : Settings i)
    (rows : Storage w i) (m : Mode) (exactMode : m ≠ .lossyRC) (width : Counter i) :
    readers p r.sample m = readers p r.sample .uncompressed ∧
    draw p r cfg rows m = raw r cfg p.xs := by
  rw [samples,pixels _ _ _ _ _ width]
  cases m with
  | lossyRC => exact (exactMode rfl).elim
  | _ => exact ⟨rfl,rfl⟩

/-- A sufficient condition for a particular lossy run to agree with raw
pixels. Equality of the output plane alone cannot certify its inputs. -/
theorem rc_pixels_of_gaps (p : Plan w) (r : Renderer w i) (cfg : Settings i)
    (rows : Storage w i) (width : Counter i)
    (source : FollowsGaps p.points p.constructionStep p.xs)
    (target : FollowsGaps (convert p.points r.sample) p.pixelStep (p.xs.map r.sample)) :
    draw p r cfg rows .lossyRC = raw r cfg p.xs := by
  rw [draw, (rc_reads_iff p r.sample).2 ⟨source,target⟩]
  exact storage_exact _ _ _ _ _ _ width

theorem row_storage (p : Plan w) (r : Renderer w i) (cfg : Settings i)
    (m : Mode) (policy : RowPolicy w i) (width : Counter i) :
    draw p r cfg (.dedup policy) m = draw p r cfg .dense m := by
  rw [pixels _ _ _ _ _ width,pixels _ _ _ _ _ width]

end FractalSharkProofs.ReferenceOrbit.OrbitStorage
