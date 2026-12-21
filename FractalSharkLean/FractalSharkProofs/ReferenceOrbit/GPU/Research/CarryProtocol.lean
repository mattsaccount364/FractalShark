module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative
import Mathlib.Tactic.Ring

/-! Shared lookback slots in ResolveCarryPrefixBlockExclusive, common to
ReferenceCarry_cu.h and NewtonCarry_cu.h. A projection retains one worker
warp and the coordinator. It allows other warps to finish a part early.
The data arithmetic and the global descriptor publication are separate. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryProtocol

/-- A full window covers 32 earlier parts. A batch can continue only if
its last window is still full and there is more history to examine.
The single-warp route uses ResolveCarryPrefixHistory and never advances. -/
theorem next_batch {part parts batch warps : ℕ}
    (hp : part < parts) (hw : 1 < warps)
    (ready : 32 ≤ part - 1 - (batch * warps + (warps-1)) * 32) :
    batch + 1 < (parts + warps * 32 - 1) / (warps * 32) := by
  have window : (batch * warps + (warps-1)) * 32 + 32 =
      (batch + 1) * (warps * 32) := by
    rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.add_assoc, Nat.sub_add_cancel (by omega)]
    ring
  rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le (by omega), Nat.succ_mul]
  omega

/-- The token comparison in the poll uniquely identifies the status,
part and batch, including the initially published Pending status. -/
theorem token_match {p q parts count b c x y : ℕ}
    (hp : p < parts) (hq : q < parts) (hb : b < count) (hc : c < count)
    (hx : x < 4) (hy : y < 4) (fits : parts * count ≤ 2^30)
    (same : Cooperative.packedStatus p count b x =
      Cooperative.packedStatus q count c y) :
    p = q ∧ b = c ∧ x = y := by
  have left := Cooperative.unpack_status hp hb hx fits
  have right := Cooperative.unpack_status hq hc hy fits
  dsimp only at left right
  rw [same] at left
  exact ⟨left.2.2.2.symm.trans right.2.2.2, left.2.2.1.symm.trans right.2.2.1,
    left.2.1.symm.trans right.2.1⟩

/-- The block uses four disjoint ranges of 32 words for warp aggregates,
exclusive prefixes, transforms and states. Worker w has its own payload
and flag. Slot zero belongs to the coordinator. -/
theorem layout {w v warps : ℕ} (wpos : 0 < w) (wlt : w < warps)
    (vlt : v < warps) (bound : warps ≤ 32) :
    64 < 64+w ∧ 64+w < 96+v ∧ 96 < 96+w ∧ 96+w < 128 ∧ 96+v < 128 ∧
    (64+w = 64+v ↔ w = v) ∧ (96+w = 96+v ↔ w = v) := by omega

/-- The first two fields are zero-based batch indices. The next two
count publications and reads of this worker's slot within this part.
The terminal flag denotes the coordinator's Ready, independent of the
Ready/Prefix/End value that this worker publishes in its own slot. -/
structure State where
  batch : ℕ
  worker : ℕ
  posts : ℕ
  reads : ℕ
  closed : Bool
  deriving DecidableEq, BEq, Repr

def initial : State := ⟨0,0,0,0,false⟩

inductive Event | publish | take | issue | observe | finish
  deriving DecidableEq, Repr

/-- Polls that do not match stutter. A late publish and an observation of
a previously issued Pending are allowed even after an early finish.
Taking this slot requires a matching worker status. Issuing the next
command requires all slots, in particular this one, to have been read. -/
def step (count : ℕ) (s : State) (event : Event) : Option State :=
  match event with
  | .publish => if s.posts = s.worker then some {s with posts := s.posts+1} else none
  | .take => if !s.closed && s.posts == s.batch+1 && s.reads == s.batch then
      some {s with reads := s.reads+1} else none
  | .issue => if !s.closed && s.batch+1 < count && s.reads == s.batch+1 then
      some {s with batch := s.batch+1} else none
  | .observe => if s.worker+1 = s.batch then some {s with worker := s.worker+1} else none
  | .finish => if s.closed then none else some {s with closed := true}

def Safe (count : ℕ) (s : State) : Prop :=
  s.worker ≤ s.batch ∧ s.batch < count ∧ s.batch ≤ s.reads ∧
  s.reads ≤ s.posts ∧ s.posts ≤ s.worker+1

theorem invariant {count : ℕ} {s t : State} (e : Event)
    (safe : Safe count s) (move : step count s e = some t) : Safe count t := by
  unfold Safe at *
  cases e <;> simp only [step, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at move <;>
    split at move <;> cases move <;> dsimp only <;> omega

theorem reachable {count : ℕ} (positive : 0 < count) (events : List Event)
    {s : State} (run : events.foldlM (step count) initial = some s) : Safe count s := by
  suffices ∀ a : State, Safe count a → events.foldlM (step count) a = some s →
      Safe count s from this initial (by simp [Safe, initial, positive]) run
  clear run
  induction events with
  | nil =>
    intro a ha equal
    cases equal
    exact ha
  | cons e more ih =>
    intro a ok
    simp only [List.foldlM_cons]
    cases h : step count a e with
    | none => simp
    | some t => exact ih t (invariant e ok h)

/-- On every subsequent write all earlier writes have been consumed.
A write made after an early finish is harmless until the block join. -/
theorem reuse {count : ℕ} {s t : State} (ok : Safe count s)
    (write : step count s .publish = some t) :
    s.reads = s.posts ∧ s.worker = s.batch ∧ t.posts = s.reads+1 := by
  unfold Safe at ok
  simp only [step] at write
  split at write <;> cases write
  dsimp only
  omega

/-- The coordinator cannot skip an unpublished worker and cannot consume
twice. Early finish may leave an unread suffix but can issue no new work. -/
theorem authorized {count : ℕ} {s t : State} (ok : Safe count s)
    (issue : step count s .issue = some t) :
    s.closed = false ∧ s.worker = s.batch ∧ s.reads = s.posts ∧ s.posts = t.batch := by
  unfold Safe at ok
  simp only [step, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at issue
  split at issue <;> cases issue
  rename_i h
  dsimp only
  exact ⟨h.1.1,by omega,by omega,by omega⟩

inductive Reply | spin | advance | stop
  deriving DecidableEq, Repr

/-- A fresh sample of the control slot. The low status bits are Pending
or Ready. Other parts and stale unrecognized tokens merely spin. -/
def poll (count : ℕ) (s : State) : Reply :=
  if s.worker = s.batch ∧ s.closed then .stop
  else if s.worker+1 < count ∧ s.worker+1 = s.batch then
    if s.closed then .stop else .advance
  else .spin

theorem terminal {count : ℕ} {s : State} (ok : Safe count s)
    (done : s.closed = true) : poll count s = .stop := by
  unfold Safe at ok
  by_cases same : s.worker = s.batch
  · simp [poll, done, same]
  · have next : s.worker+1 = s.batch := by omega
    simp [poll, done, same, next, ok.2.1]

theorem advance_requires_read {count : ℕ} {s : State} (ok : Safe count s)
    (advance : poll count s = .advance) : s.reads = s.worker+1 ∧ s.posts = s.reads := by
  unfold Safe at ok
  unfold poll at advance
  split at advance
  · contradiction
  · split at advance
    · exact ⟨by omega,by omega⟩
    · contradiction

/-- Abstract happens-before edges for the non-atomic payload of a
continuing worker. The two synchronization edges require the matching
acquire to read the release. No ordering of distinct workers is assumed. -/
theorem payload_order {E : Type} {before : E → E → Prop}
    (trans : ∀ {a b c}, before a b → before b c → before a c)
    {write release acquire read signal observe rewrite : E}
    (post : before write release) (publication : before release acquire)
    (take : before acquire read) (ack : before read signal)
    (command : before signal observe) (use : before observe rewrite) :
    before write read ∧ before read rewrite := by
  exact ⟨trans (trans post publication) take, trans (trans ack command) use⟩

/-- All non-stuttering event sequences for one worker, deduplicated by
state after every round. Each of the four counters plus the stop bit
changes monotonically. At most 4*count+1 events can succeed. -/
def frontier (count : ℕ) : ℕ → List State
  | 0 => [initial]
  | fuel+1 =>
    let old := frontier count fuel
    (old ++ old.flatMap (fun s =>
      [Event.publish, .take, .issue, .observe, .finish].filterMap (step count s))).eraseDups

def sweep (count : ℕ) : Bool :=
  let states := frontier count (4*count+1)
  states == frontier count (4*count+2) &&
  states.all fun s =>
    decide (s.worker ≤ s.batch ∧ s.batch < count ∧ s.batch ≤ s.reads ∧
      s.reads ≤ s.posts ∧ s.posts ≤ s.worker+1) &&
    (!s.closed || decide (poll count s = .stop))

theorem schedules : sweep 1 && sweep 2 && sweep 3 && sweep 4 := by decide +kernel

/-- An earlier worker can miss Pending entirely. Matching only the
current Ready would strand it. Conversely, issuing a command before
the read lets the next write destroy a still-needed payload. -/
theorem weakened :
    let late : State := ⟨1,0,1,1,true⟩
    let early : State := ⟨1,0,1,0,false⟩
    [Event.publish,.take,.issue,.finish].foldlM (step 2) initial = some late ∧
    late.worker ≠ late.batch ∧ poll 2 late = .stop ∧
    step 2 {early with batch := 0} .issue = none ∧
    [Event.observe,.publish].foldlM (step 2) early = some ⟨1,1,2,0,false⟩ := by
  decide +kernel

/-- The same shared slots serve the strided sequence of partitions of a
block. A successful shortcut can leave a worker's status several rounds
old. It still cannot match. The initial Pending status has value zero. -/
def partAt (block stride round : ℕ) := block + stride * round

theorem stale {block stride i j parts count b c x y : ℕ}
    (pos : 0 < stride) (past : i ≤ j)
    (valid : partAt block stride j < parts)
    (hb : b < count) (hc : c < count) (hx : x < 4) (hy : y < 4)
    (ready : 0 < y) (fits : parts * count ≤ 2^30)
    (same : Cooperative.packedStatus (partAt block stride i) count b x =
      Cooperative.packedStatus (partAt block stride j) count c y) :
    i = j ∧ b = c ∧ 0 < x := by
  have earlier := Nat.add_le_add_left (Nat.mul_le_mul_left stride past) block
  obtain ⟨index,batch,status⟩ := token_match (earlier.trans_lt valid) valid hb hc hx hy fits same
  exact ⟨Nat.eq_of_mul_eq_mul_left pos (Nat.add_left_cancel index),batch,status.symm ▸ ready⟩

/-- Every worker projects the same coordinator command. On a continuation
all their reads have completed. On early termination *all* workers can
recognize the final command, including a worker that missed Pending. -/
theorem group {W : Type} {count batch : ℕ} {closed : Bool} {slots : W → State}
    (valid : ∀ i, Safe count (slots i))
    (agree : ∀ i, (slots i).batch = batch ∧ (slots i).closed = closed) :
    (∀ i j, (slots i).worker ≤ (slots j).worker + 1) ∧
    (closed → ∀ i, poll count (slots i) = .stop) ∧
    ((∀ i, ∃ t, step count (slots i) .issue = some t) →
      ∀ i, (slots i).reads = (slots i).posts ∧ (slots i).posts = batch+1) := by
  refine ⟨?_, fun done i => terminal (valid i) ((agree i).2.trans done), ?_⟩
  · intro i j
    have a := valid i
    have b := valid j
    have := (agree i).1.trans (agree j).1.symm
    unfold Safe at *
    omega
  · intro issue i
    obtain ⟨t,h⟩ := issue i
    have same := (agree i).1
    obtain ⟨_,_,read,_⟩ := authorized (valid i) h
    simp only [step, Bool.and_eq_true, beq_iff_eq] at h
    split at h <;> cases h
    exact ⟨read, by omega⟩

/-- The two unconditional block joins separate the aggregate stores
(epoch 2r) from the scan, then the scan from digit emission. There is
no intervening join between emission and the next aggregate stores.
The optional ready vote is not needed to separate different rounds. -/
inductive Buffer | aggregate | exclusive | lookback
  deriving DecidableEq

def phases (r : ℕ) : Buffer → ℕ × ℕ
  | .aggregate => (2*r, 2*r+1)
  | .exclusive => (2*r+1, 2*r+2)
  | .lookback => (2*r+1, 2*r+1)

theorem cross_round {i j : ℕ} (later : i < j) (buf : Buffer) :
    (phases i buf).2 < (phases j buf).1 ∧
    (phases i .exclusive).2 = (phases (i+1) .aggregate).1 := by
  cases buf <;> simp [phases] <;> omega

/-- The lookback payload occupies slots 1..31. The control slot 0 and
the warp prefixes are both exclusive buffers. Distinct epochs alone
cannot protect the concurrent aggregate write and exclusive reads. -/
theorem disjoint {a w : ℕ} (ha : a < 32) (hw : w < 32) :
    a ≠ 32+w ∧ a ≠ 64 ∧ 32+w ≠ 64 := by omega

/-- Only thread zero can have a ready exclusive input. Every other
thread votes false, including all workers in the early-publish case.
"Independent" concerns the outgoing carry and cannot enable a hit. -/
def useHistory (enabled first previous : Bool) (others : ℕ) : Bool :=
  let vote := enabled && (first || previous)
  !enabled || !((vote :: List.replicate others false).any id)

theorem uniform (enabled first previous : Bool) (others : ℕ) :
    useHistory enabled first previous others = !(enabled && (first || previous)) := by
  have h : (List.replicate others false).any id = false := by
    induction others <;> simp_all [List.replicate_succ]
  cases enabled <;> simp [useHistory, h]

/-- Extract both active threshold nibbles of the B16 summary. Upper
bytes are ignored here, which is only valid for the two-stream caller. -/
theorem independent {word : ℕ} (mask : word &&& 0x0000f0f0 = 0)
    (a b c d : ℤ) :
    FusedCarry.applyByte (↑(word % 256 : ℕ)) a = FusedCarry.applyByte (↑(word % 256 : ℕ)) b ∧
    FusedCarry.applyByte (↑(word / 256 % 256 : ℕ)) c =
      FusedCarry.applyByte (↑(word / 256 % 256 : ℕ)) d := by
  have nibble (i : ℕ) (cut : 0x0000f0f0 >>> i &&& (2^4-1) = (2^4-1 : ℕ)) :
      word / 2^i % 16 = 0 := by
    have h := congrArg (fun v : ℕ => v >>> i &&& (2^4-1)) mask
    rw [Nat.shiftRight_and_distrib, Nat.and_assoc, cut] at h
    simp only [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.zero_div,
      Nat.zero_mod] at h
    exact h
  have lo := nibble 4 (by decide)
  have hi := nibble 12 (by decide)
  have small (x : ℕ) (h : x < 16) (u v : ℤ) :
      FusedCarry.applyByte x u = FusedCarry.applyByte x v := by
    have different : (x:ℤ) ≠ 255 := by omega
    have constant : (x:ℤ) / 16 = 0 := by omega
    simp [FusedCarry.applyByte, different, constant]
  exact ⟨small _ (by omega) a b, small _ (by omega) c d⟩

/-- The limb eight maps every legal incoming carry to zero, but its
digits differ already at incoming carries zero and one. -/
theorem need_input :
    FusedCarry.carryByte 8 = 8 ∧ FusedCarry.digit 8 0 ≠ FusedCarry.digit 8 1 := by
  decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryProtocol
