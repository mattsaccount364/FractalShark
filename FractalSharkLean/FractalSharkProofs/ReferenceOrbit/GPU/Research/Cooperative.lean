module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Geometry
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative

open Schedule FusedCarry ParallelCarry

/-! The descriptors have device-scope publication and a generation token.
A constant summary can retire the outgoing dependency early, but the owner
still needs its incoming carry before emitting digits. Costs are elapsed
ticks, not sums of warp stall samples. -/

theorem hierarchy (parts : List (List (List ℤ))) (k : ℤ) :
    (summarize (parts.map lookback)).apply k =
      (lookback parts.flatten).apply k := by
  induction parts generalizing k with
  | nil => rfl
  | cons block rest ih =>
    simp only [List.map_cons,List.flatten_cons,summarize,Transfer.compose_apply]
    rw [ih]
    unfold lookback
    rw [List.map_append,summarize_append]

-- Separate streams may take different shortcuts at the same partition.
-- A failed test performs exact lookback, including arbitrarily long borrows.
theorem stream (earlier : List (List ℤ)) (part : List ℤ)
    (h : Safe earlier.flatten) (hp : Safe part) :
    (Carry.resolve part).getD ((summarize (part.map limbTransfer)).apply
      ((lookback earlier).apply 0)) = (carryAll 0 (earlier.flatten++part)).2 := by
  rw [lookback_eq,summary_matches_serial _ _ h (by decide),
    summary_matches_serial _ _ hp (closed _ h _ (by decide))]
  simpa only [carry_append] using Carry.local_or_repair earlier.flatten part h hp

structure Part where
  arrival : ℕ
  independent : Bool
  deriving Repr

structure State where
  published : ℕ := 0
  finished : ℕ := 0
  deriving Repr

def retire (publish work : ℕ) (s : State) (a : Part) : State :=
  let ready := max s.published a.arrival
  ⟨(if a.independent then a.arrival else ready)+publish,
   max s.finished (ready+work)⟩

def State.endTime (s : State) := max s.published s.finished

-- The packed stream has to wait for all its components. Assuming the
-- same issue prices, a separate component cannot retire later.
def dominated (a b : Part) : Prop :=
  a.arrival ≤ b.arrival ∧ (b.independent = true → a.independent = true)
def ahead (a b : State) := a.published ≤ b.published ∧ a.finished ≤ b.finished

theorem one {a b : Part} {s t : State} (ha : dominated a b) (hs : ahead s t)
    (p w : ℕ) : ahead (retire p w s a) (retire p w t b) := by
  obtain ⟨l,c⟩ := ha
  obtain ⟨u,v⟩ := hs
  unfold ahead retire
  dsimp only
  split <;> split <;> first | omega | grind

def latency (xs : List Part) (p w : ℕ) (s : State := {}) :=
  (xs.foldl (retire p w) s).endTime

theorem unpack {xs ys : List Part} (h : List.Forall₂ dominated xs ys)
    (p w : ℕ) {s t : State} (start : ahead s t) :
    latency xs p w s ≤ latency ys p w t := by
  induction h generalizing s t with
  | nil => exact max_le_max start.1 start.2
  | cons a _ ih => exact ih (one a start _ _)

-- All-dependent chains are an essential adversarial control. Even when
-- every block arrives at tick zero, there are n ordered publications.
theorem serial (n p w : ℕ) (s : State) :
    ((List.replicate n (Part.mk 0 false)).foldl (retire p w) s).published =
      s.published+n*p := by
  induction n generalizing s with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ,List.foldl_cons,ih]
    simp only [retire,Bool.false_eq_true,ite_false,max_eq_left (Nat.zero_le _),Nat.succ_mul]
    omega

theorem split_budget (a b packed fee : ℕ) :
    max a b + fee < packed ↔ a+fee < packed ∧ b+fee < packed := by omega

-- Repeated acquisition counts traffic, not additional elapsed time.
def polls (publish arrival interval : ℕ) := 1+rounds (publish-arrival) interval
theorem poll_bound {tick : ℕ} (pos : 0 < tick) (p a k : ℕ) :
    polls p a tick ≤ k+1 ↔ p ≤ a+k*tick := by
  unfold polls
  rw [Nat.add_comm 1,Nat.add_le_add_iff_right,rounds_le pos]
  omega

-- 65 x 256 RTX 5090. Extremes of the interior quartiles of the three
-- paired probe batches, in femtoseconds per event. Transfer to an orbit
-- requires matching residency. Production skew is additional.
def syncLow := 479687500
def syncHigh := 591687500
def publishLow := 631750000
def publishHigh := 724812500

theorem observed :
    second.gridWait[4]? = some 237002 ∧ second.polls[4]? = some 8309071 ∧
    rounds (words 10000 0 1) threads = 79 ∧
    rounds 79 capturedBlocks = 2 ∧ unused 79 capturedBlocks = 51 := by decide +kernel

/-- Sequential mixed-radix RNS needs a dependent publication per digit.
Even charging only the smaller synchronization floor to that path exceeds
both measured budgets. The hypothesis is explicit about hardware transfer. -/
theorem sequential_reject (fs other : ℕ) (floor : syncLow ≤ fs) :
    127924128*1000 < 20653*fs+other ∧ 91592000*1000 < 20653*fs+other := by
  unfold syncLow at floor; omega

/-- CTA ownership within one persistent cooperative launch. Each of
orbit, first derivative and curvature can have its own active length. -/
structure Partition where
  z : ℕ
  d : ℕ
  h : ℕ
  deriving Repr, Inhabited

def Partition.total (a : Partition) := a.z+a.d+a.h
def owner (offset count tile : ℕ) := offset+tile%count

theorem unique {count : ℕ} (pos : 0 < count) (offset tile : ℕ) :
    offset ≤ owner offset count tile ∧ owner offset count tile < offset+count ∧
    ∃! id, id = owner offset count tile ∧
      tile = id-offset + count*(tile/count) := by
  have := Nat.mod_lt tile pos
  unfold owner
  refine ⟨by omega,by omega,⟨offset+tile%count,⟨rfl,?_⟩,fun _ h => h.1⟩⟩
  rw [Nat.add_sub_cancel_left,Nat.mod_add_div]

theorem disjoint (a : Partition) (i j k : ℕ) (z : 0 < a.z) (d : 0 < a.d)
    (h : 0 < a.h) : owner 0 a.z i < owner a.z a.d j ∧
    owner a.z a.d j < owner (a.z+a.d) a.h k ∧ owner (a.z+a.d) a.h k < a.total := by
  have x := unique z 0 i
  have y := unique d a.z j
  have u := unique h (a.z+a.d) k
  unfold Partition.total
  omega

-- Idle CTAs execute every join. Neither split nor pipelined execution
-- permits a spectrum to be overwritten while another role is reading it.
theorem joint (grid : Grid) (i j : Fin grid.blocks) (phases : List ℕ)
    (e : Epoch) (k : ℕ) (h : e.firstRead ≤ k ∧ k ≤ e.lastRead) :
    collectives grid i phases = collectives grid j phases ∧
    e.writeDone < k ∧ k < e.reuseAt :=
  ⟨uniform grid i j phases,safe_read e h⟩

structure Job where
  tiles : ℕ
  tick : ℕ
  startup : ℕ
  deriving Inhabited

def Job.ticks (j : Job) (blocks : ℕ) := j.startup + rounds j.tiles blocks*j.tick

structure Split where
  z : Job
  d : Job
  h : Job
  exchange : ℕ
  joins : ℕ
  skew : ℕ
  deriving Inhabited

def Split.time (s : Split) (a : Partition) :=
  max (s.z.ticks a.z) (max (s.d.ticks a.d) (s.h.ticks a.h)) +
    s.exchange+s.joins+s.skew

def Split.ok (s : Split) (a : Partition) (blocks : ℕ) : Bool :=
  decide (a.total = blocks ∧ 0 < a.z ∧ 0 < a.d ∧ (0 < s.h.tiles → 0 < a.h))

theorem split_break (s : Split) (a : Partition) (fused : ℕ) :
    s.time a < fused ↔
      let budget := fused-(s.exchange+s.joins+s.skew)
      s.z.ticks a.z < budget ∧ s.d.ticks a.d < budget ∧ s.h.ticks a.h < budget := by
  unfold Split.time
  dsimp only
  omega

-- With shared z, forward transforms may overlap. Pointwise zD and
-- its inverse must wait for both forward producers. A separately clipped
-- z frees this dependency, at the price of two more forward transforms.
def sharedTime (zf df zi di curvature fee : ℕ) :=
  max (zf+zi) (max (max zf df+di) curvature) + fee

theorem sharing (zf df zi di h fees : ℕ) :
    sharedTime zf df zi di h fees =
    max (max (zf+zi) (max (df+di) h)) (zf+di) + fees := by
  unfold sharedTime
  omega

theorem clipped_support {z d : ℕ} (narrow : d ≤ z) :
    2*d-1 ≤ z+(d-1) ∧ z+(d-1) ≤ z+(z-1) := by omega

/-- Given a fixed memory and thread bound, role branching alone leaves
the per-kernel register maximum in the residency test. -/
def resident (regs cap lanes blocks : ℕ) := regs*lanes*blocks ≤ cap

theorem resources (z d h cap lanes blocks : ℕ) :
    resident (max z (max d h)) cap lanes blocks ↔
    resident z cap lanes blocks ∧ resident d cap lanes blocks ∧ resident h cap lanes blocks := by
  unfold resident
  simp only [max_mul_of_nonneg _ _ (Nat.zero_le _),max_le_iff]

/-! Shared memory in MatrixForwardWarpLocalPair and MatrixInverseWarpLocalPair.
A warp processes two disjoint groups of 32 coefficients. Within each group,
the split layout gives each lane two slots 16 apart and the adjacent layout
gives each lane two consecutive slots. -/
def splitOwner (slot : ℕ) := slot % 16
def adjacentOwner (slot : ℕ) := slot / 2

theorem owners {slot : ℕ} (h : slot < 32) :
    splitOwner slot < 16 ∧ adjacentOwner slot < 16 ∧
    splitOwner slot + 16 * (slot / 16) = slot ∧
    2 * adjacentOwner slot + slot % 2 = slot ∧
    (splitOwner slot = adjacentOwner slot ↔ slot = 0 ∨ slot = 31) := by
  unfold splitOwner adjacentOwner
  omega

theorem distinct_groups {a b i j : ℕ} (groups : a ≠ b) (hi : i < 32) (hj : j < 32) :
    32 * a + i ≠ 32 * b + j := by omega

/-- Assume one collective orders every participant's old reads before
every participant's new writes. The assumptions refer only to one warp.
The two implications cover forward and inverse ownership respectively. -/
theorem warp_order {slot half : ℕ} (h : slot < 32) (sub : half < 2)
    (ordered : ℕ → ℕ → Prop)
    (sync : ∀ i j, i < 32 → j < 32 → ordered i j) :
    ordered (16 * half + splitOwner slot) (16 * half + adjacentOwner slot) ∧
    ordered (16 * half + adjacentOwner slot) (16 * half + splitOwner slot) := by
  obtain ⟨hs, ha, _⟩ := owners h
  constructor <;> apply sync <;> omega

/-- MakeCarryPrefixLookbackToken and PackCarryPrefixLookbackStatus use
two low bits for the status. The layout check reserves 30 bits for the
generation. The result excludes mistaking an older batch of this launch
for the requested one. Atomic semantics and initialization are external. -/
def packedStatus (part count batch status : ℕ) :=
  4 * (part * count + batch) + status

theorem unpack_status {part count batch status parts : ℕ}
    (hp : part < parts) (hb : batch < count) (hs : status < 4)
    (fits : parts * count ≤ 2^30) :
    let word := packedStatus part count batch status
    word < 2^32 ∧ word % 4 = status ∧ word / 4 % count = batch ∧
      word / 4 / count = part := by
  have limit := Nat.mul_le_mul_right count hp
  rw [Nat.succ_mul] at limit
  have countPos : 0 < count := by omega
  unfold packedStatus
  dsimp only
  have extract : (4 * (part * count + batch) + status) / 4 = part * count + batch := by omega
  have quotient : (part * count + batch) / count = part := by
    rw [Nat.mul_comm part count, Nat.mul_add_div countPos, Nat.div_eq_of_lt hb, Nat.add_zero]
  rw [extract, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hb, quotient]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative
