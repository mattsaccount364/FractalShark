module

public import FractalSharkProofs.ReferenceOrbit.GPU.Protocol
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Ring

/-! A single cooperative grid is resident for an entire chunk. Counts here describe
completed matrix steps, excluding setup and early returns. Samples constrain waiting
patterns, never coefficients in a conversion from samples to time. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research

/-- The list order is plan, forward, center, inverse, carry, low, high, publish.
Each entry counts barrier samples in the SASS arrival and deferred exit windows.
Polls count executed acquire loads, one master per block. -/
structure Capture where
  action : ℕ
  ns : ℕ
  cycles : ℕ -- sm__cycles_elapsed.avg rounded to the nearest cycle
  samples : ℕ
  barrier : ℕ
  covered : ℕ
  gridWait : List ℕ
  polls : List ℕ
  spills : ℕ
  tileWarps : ℕ
  partWarps : ℕ
  carryWords : ℕ -- one stream
  deriving Repr

-- testcuda_hpshark.ncu-rep, SHA-256
-- c3a8adf2cb8bd61b0767774570bcc2b3b8f1b1cba0652673b21bb225b8215698.
-- Both joins had zero unattributed CSV samples. Action zero only sets up tables.
def first : Capture :=
  ⟨1,74729856,144750881,2295999,627171,626808,
    [102480,35816,37264,28688,235101,29567,39067,59650],
    [3547085,568031,715873,551117,8316543,208213,1509391,393056],
    22327889,1024000,632000,20002834⟩

def second : Capture :=
  ⟨2,80455520,145367776,2326070,631296,629391,
    [102119,36127,37159,29500,237002,29529,39118,59566],
    [3545044,573361,721983,550471,8309071,209220,1506474,394395],
    22327876,1024000,632000,20002834⟩

def updates := 1000
def capturedBlocks := 65
def threads := 256
def sms := 170
def units (warps : ℕ) := warps / (updates * (threads / 32))
def combined (xs : List ℕ) := xs[0]?.getD 0 + xs[4]?.getD 0

/-- These inequalities are facts about the supplied numbers. The capture and
SASS-to-source association are empirical inputs outside the Lean kernel. -/
def consistent (c : Capture) : Bool :=
  c.gridWait.length == 8 && c.polls.length == 8 &&
  c.gridWait.sum ≤ c.covered && c.covered ≤ c.barrier && c.barrier ≤ c.samples &&
  90*c.covered < 100*c.gridWait.sum &&
  53*c.covered < 100*combined c.gridWait && 74*c.polls.sum < 100*combined c.polls &&
  units c.tileWarps == 128 && units c.partWarps == 79

theorem captures : consistent first = true ∧ consistent second = true ∧
    first.barrier - first.covered = 363 ∧ second.barrier - second.covered = 1905 ∧
    1000 * (second.cycles - first.cycles) < 5 * first.cycles := by decide +kernel

/-- Count actual blocks assigned a second tile instead of charging every
participant for every tile. Elapsed work follows the slowest block. -/
def rounds (units blocks : ℕ) := Protocol.ceilDiv units blocks
def assigned (units blocks id : ℕ) :=
  units / blocks + if id < units % blocks then 1 else 0

theorem rounds_le {n b k : ℕ} (hb : 0 < b) :
    rounds n b ≤ k ↔ n ≤ k*b := by
  rw [rounds, Protocol.ceilDiv, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hb, Nat.succ_mul]
  omega

theorem slowest {n b : ℕ} (hb : 0 < b) (i : ℕ) :
    assigned n b i ≤ rounds n b ∧ assigned n b 0 = rounds n b := by
  have h := Nat.mod_add_div n b
  rw [Nat.mul_comm b] at h
  have r := Nat.mod_lt n hb
  have ub : rounds n b ≤ assigned n b 0 := by
    rw [rounds_le hb, assigned]
    split <;> simp only [Nat.add_mul, Nat.zero_mul, Nat.one_mul] <;> omega
  have lb : assigned n b 0 ≤ rounds n b := by
    by_contra! less
    have hle := (rounds_le hb).mp (le_refl (rounds n b))
    unfold assigned at less
    split at less
    · have := Nat.mul_le_mul_right b (show rounds n b ≤ n / b by omega)
      omega
    · have := Nat.mul_lt_mul_of_pos_right (show rounds n b < n / b by omega) hb
      omega
  refine ⟨?_, le_antisymm lb ub⟩
  unfold assigned at lb ⊢
  split <;> split at lb <;> omega

def unused (n b : ℕ) := rounds n b * b - n

theorem empty_slots {n b : ℕ} (h : 0 < b) :
    n + unused n b = rounds n b * b :=
  Nat.add_sub_of_le ((rounds_le h).mp le_rfl)

def matrixBarriers (dimensions : ℕ) :=
  1 + (dimensions - 1) + 1 + (dimensions - 1) + 1 + 2 + 1

theorem matrix_count {d : ℕ} (h : 0 < d) : matrixBarriers d = 2*d + 4 := by
  unfold matrixBarriers
  omega

/-- Cycle inputs are independent of the sampled wait distribution. A phase
includes local barriers, memory dependencies, spills and look-back latency in
each arrival. Collectives begin retirement after the last arrival. -/
structure Phase where
  arrivals : List ℕ
  latency : ℕ

def Phase.last (p : Phase) := p.arrivals.foldl max 0
def Phase.elapsed (p : Phase) := p.last + p.latency
def Phase.waiting (p : Phase) := (p.arrivals.map (p.last - ·)).sum

theorem arrival_le (xs : List ℕ) (seed t : ℕ) (h : t = seed ∨ t ∈ xs) :
    t ≤ xs.foldl max seed := by
  induction xs generalizing seed t with
  | nil => simp_all
  | cons a xs ih =>
    rw [List.foldl_cons]
    have u := ih (max seed a) _ (Or.inl rfl)
    rcases h with rfl | h
    · exact (le_max_left _ _).trans u
    rcases List.mem_cons.mp h with rfl | h
    · exact (le_max_right _ _).trans u
    exact ih _ _ (Or.inr h)

theorem wait_identity (p : Phase) :
    p.waiting + p.arrivals.sum = p.arrivals.length * p.last := by
  have aux (xs : List ℕ) (h : ∀ t ∈ xs, t ≤ p.last) :
      (xs.map (p.last - ·)).sum + xs.sum = xs.length * p.last := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have := ih (fun t ht => h t (List.mem_cons_of_mem x ht))
      have := h x (by simp)
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      omega
  exact aux _ (fun t ht => arrival_le _ _ _ (.inr ht))

/-- One resident grid. Generation k reads buffer k%2 and writes the other
buffer. All blocks, including empty workers, execute the same barrier list. -/
structure Grid where
  blocks : ℕ
  perSM : ℕ
  positive : 0 < blocks
  resident : blocks ≤ sms * perSM

def collectives (g : Grid) (_ : Fin g.blocks) (counts : List ℕ) :=
  counts.flatMap List.range

theorem uniform (g : Grid) (a b : Fin g.blocks) (counts : List ℕ) :
    collectives g a counts = collectives g b counts := rfl

theorem ping_pong (k : ℕ) : k%2 ≠ (k+1)%2 ∧ (k+2)%2 = k%2 := by omega

/-- Fused schedules must publish every output before the first consumer and
retire all reads before the next reuse. No synchronization between launches. -/
structure Epoch where
  writeDone : ℕ
  releaseAt : ℕ
  firstRead : ℕ
  lastRead : ℕ
  reuseAt : ℕ
  publication : writeDone ≤ releaseAt
  collective : releaseAt < firstRead
  readers : firstRead ≤ lastRead
  retirement : lastRead < reuseAt

theorem safe_read (e : Epoch) {t : ℕ} (ht : e.firstRead ≤ t ∧ t ≤ e.lastRead) :
    e.writeDone < t ∧ t < e.reuseAt :=
  ⟨lt_of_le_of_lt e.publication (lt_of_lt_of_le e.collective ht.1),
   lt_of_le_of_lt ht.2 e.retirement⟩

/-- For the measured 256 x 256 factorization each phase has 128 two-row
tiles. Carry units are 256-word partitions. Prices are cycles on the critical
path, never poll counts. Extra costs include residency and contention changes. -/
structure Prices where
  forward : ℕ
  center : ℕ
  inverse : ℕ
  carry : ℕ
  fixed : ℕ

def Prices.matrix (p : Prices) := p.forward + p.center + p.inverse
def Prices.elapsed (p : Prices) (b overhead : ℕ) :=
  p.fixed + rounds 128 b * p.matrix + rounds 79 b * p.carry + overhead

theorem schedule_break_even (p : Prices) (extra : ℕ) :
    (p.elapsed 79 extra < p.elapsed 65 0 ↔ extra < p.carry) ∧
    (p.elapsed 128 extra < p.elapsed 65 0 ↔ extra < p.carry + p.matrix) := by
  simp only [Prices.elapsed, show rounds 128 79 = 2 from rfl,
    show rounds 128 65 = 2 from rfl, show rounds 79 65 = 2 from rfl,
    show rounds 79 79 = 1 from rfl, show rounds 79 128 = 1 from rfl,
    show rounds 128 128 = 1 from rfl]
  omega

theorem fusion_break_even (a b fused : Phase) (extra : ℕ) :
    fused.elapsed + extra < a.elapsed + b.elapsed ↔
    fused.last + fused.latency + extra < a.last + b.last + (a.latency + b.latency) := by
  unfold Phase.elapsed
  omega

/-- Worst-case charge for retries includes the failed attempt. -/
theorem retry_break_even (n base fast check failures replay : ℕ) :
    n*(fast+check) + failures*replay < n*base ↔
      failures*replay < n*base - n*(fast+check) := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research
