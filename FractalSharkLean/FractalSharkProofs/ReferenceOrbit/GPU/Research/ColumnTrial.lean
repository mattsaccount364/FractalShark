module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnGap
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnCost
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! The trial repairs with the complete signed columns, inside the same
resident cooperative launch. No NTT setup is included in that route.
Separate first use (allocation, plan and upload) from marginal service. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnTrial

structure Rate where
  setup : ℕ
  step : ℕ
  deriving Repr

def elapsed (a : Rate) (n : ℕ) := a.setup+n*a.step

/-- If direct has both lower setup and lower service time then no
positive length can rescue the NTT at this width under these prices. -/
theorem dominates {a b : Rate} (cheap : a.setup ≤ b.setup) (fast : a.step < b.step)
    {n : ℕ} (pos : 0 < n) : elapsed a n < elapsed b n :=
  Nat.add_lt_add_of_le_of_lt cheap (Nat.mul_lt_mul_of_pos_left fast pos)

/-- First strict crossover, with ties retained by the lower-setup
implementation. Integer charges may be in any common unit. -/
def first (direct ntt : Rate) := (ntt.setup-direct.setup)/(direct.step-ntt.step)+1

theorem crossover {direct ntt : Rate} (cheap : direct.setup ≤ ntt.setup)
    (fast : ntt.step < direct.step) (n : ℕ) :
    elapsed ntt n < elapsed direct n ↔ first direct ntt ≤ n := by
  unfold elapsed first
  rw [Nat.succ_le_iff,Nat.div_lt_iff_lt_mul (by omega),Nat.mul_sub]
  have := Nat.mul_le_mul_left n fast.le
  omega

/-- Independent intervals incorporate run-to-run variation in startup
and per-step prices. Overlap gives no preference. -/
def covers (lo a hi : Rate) := lo.setup ≤ a.setup ∧ a.setup ≤ hi.setup ∧
  lo.step ≤ a.step ∧ a.step ≤ hi.step

theorem robust {a b x y lo hi : Rate} (ca : covers lo a x) (cb : covers y b hi)
    (n : ℕ) (gap : elapsed x n < elapsed y n) : elapsed a n < elapsed b n :=
  lt_of_le_of_lt (Nat.add_le_add ca.2.1 (Nat.mul_le_mul_left n ca.2.2.2))
    (lt_of_lt_of_le gap (Nat.add_le_add cb.1 (Nat.mul_le_mul_left n cb.2.2.1)))

structure Invoice where
  setup : ℕ
  common : ℕ
  attempts : ℕ
  repairs : ℕ
  separate : ℕ
  backfills : ℕ
  full : ℕ
  trial : ℕ
  wide : ℕ
  replay : ℕ

def fixed (p : Invoice) := p.setup+p.common+p.separate*p.wide+p.backfills*p.replay
def guarded (p : Invoice) := fixed p+p.attempts*p.trial+p.repairs*p.full
def complete (p : Invoice) := fixed p+p.attempts*p.full

theorem savings (p : Invoice) (h : p.repairs ≤ p.attempts) :
    guarded p < complete p ↔ p.attempts*p.trial < (p.attempts-p.repairs)*p.full := by
  unfold guarded complete
  rw [Nat.sub_mul]
  have := Nat.mul_le_mul_right p.full h
  omega

theorem no_gain (p : Invoice) (expensive : p.full ≤ p.trial) :
    complete p ≤ guarded p := by
  unfold complete guarded
  have := Nat.mul_le_mul_left p.attempts expensive
  omega

/-- The test uses a different number of active words from the storage
capacity. A checkpoint consumes the whole latter quantity. -/
def skip (active required : ℕ) := ((2*active-required)*32-33)/256-1

theorem checkpoint (active storage : ℕ) (room : active ≤ storage) :
    skip active storage ≤ skip active active := by
  unfold skip
  omega

theorem selected (a w k : ℕ) (positive : 0 < k) :
    k ≤ skip a w ↔ 256*(k+1)+33 ≤ (2*a-w)*32 := by
  unfold skip
  omega

/-- Newton and guarded-product trials. OutputIterCount includes the stopping sample. Capture has one grid
join per sample, but the terminating probe bypasses Advance. Each repair
or full republication calls Step once more, with two joins per Step. -/
def barriers (published repairs replays : ℕ) (stopped : Bool) :=
  published + 2*(published-stopped.toNat+repairs+replays)

inductive Event where
  | advance | stop | repair | replay

def charge : Event → ℕ
  | .advance => 3
  | .stop => 1
  | .repair | .replay => 2

theorem schedule (n r b : ℕ) (last : Bool) :
    barriers (n+last.toNat) r b last =
      n*charge .advance + last.toNat*charge .stop + r*charge .repair + b*charge .replay := by
  simp only [barriers, charge]
  omega

theorem stop_delta (n r b : ℕ) :
    barriers (n+1) r b true + 2 = barriers (n+1) r b false := by
  simp [barriers]
  omega

theorem chunks (n m r s b c : ℕ) (last : Bool) (valid : last.toNat ≤ m) :
    barriers n r b false + barriers m s c last = barriers (n+m) (r+s) (b+c) last := by
  simp only [barriers, Bool.toNat_false]
  omega

theorem boundaries :
    barriers 0 0 0 false = 0 ∧ barriers 1 0 0 true = 1 ∧
    barriers 1024 0 0 false = 3072 ∧ barriers 1025 0 0 true = 3073 ∧
    barriers 16045 0 1 true = 48135 ∧ barriers 16045 3 1 true = 48141 := by decide

theorem sync_bill (n r b : ℕ) (last : Bool) :
    barriers n r b last = barriers n 0 0 last + 2*r + 2*b := by unfold barriers; ring

/-- The Direct render grid probes once at chunk entry, converges after each
product, and publishes normalized Z between successive samples. An immediate
stop skips the only product. Replaying saved columns adds no grid join. -/
def renderChunk (published : ℕ) (stopped : Bool) :=
  let immediate := stopped && published == 1
  (published != 0).toNat + (published - immediate.toNat) + (published - 1)

/-- A run of full 1024-sample chunks followed by one nonempty final chunk.
Only the first probe of that final chunk can end before multiplication. -/
def renderBarriers (published : ℕ) (stopped : Bool) :=
  2*published - (stopped && published%1024 == 1).toNat

theorem render_schedule (full n : ℕ) (stop : Bool) (positive : 0 < n) (fits : n ≤ 1024) :
    full * renderChunk 1024 false + renderChunk n stop =
      renderBarriers (full*1024+n) stop := by
  have h : ((full*1024+n)%1024 == 1) = (n == 1) := by
    rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
    omega
  unfold renderBarriers
  rw [h]
  have hn : (n != 0) = true := by simp [positive.ne']
  simp only [renderChunk, hn, Bool.toNat_true]
  change full * 2048 + _ = _
  cases stop && n == 1 <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

theorem render_boundaries :
    renderBarriers 0 false = 0 ∧ renderBarriers 1 true = 1 ∧
    renderBarriers 1024 false = 2048 ∧ renderBarriers 1025 true = 2049 ∧
    renderBarriers 16045 true = 32090 := by decide

/-- The valid indices of a column are closed under i ↦ k-i. Pairing loads
both cross-products off the diagonal, but only one on the diagonal. -/
theorem paired_column (k : ℕ) (s : Finset ℕ) (x y : ℕ → ℤ)
    (valid : ∀ i ∈ s, i ≤ k ∧ k-i ∈ s) :
    (∑ i ∈ s, ((if i ≤ k-i then x i * y (k-i) else 0) +
               (if i < k-i then x (k-i) * y i else 0))) =
      ∑ i ∈ s, x i * y (k-i) := by
  have flip : (∑ i ∈ s, if i < k-i then x (k-i) * y i else 0) =
      ∑ i ∈ s, if k-i < i then x i * y (k-i) else 0 := by
    refine Finset.sum_bij' (fun i _ => k-i) (fun i _ => k-i)
      (fun i h => (valid i h).2) (fun i h => (valid i h).2)
      (fun i h => Nat.sub_sub_self (valid i h).1) (fun i h => Nat.sub_sub_self (valid i h).1) ?_
    intro i h
    rw [Nat.sub_sub_self (valid i h).1]
  rw [Finset.sum_add_distrib, flip, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _
  by_cases h : i ≤ k-i
  · simp [h, Nat.not_lt.mpr h]
  · simp [h, Nat.lt_of_not_ge h]

/-- An independent verifier is charged exactly once. Recovery work
belongs in the solver interval. A wider second solve is never free. -/
def verified (solve check : ℕ) (internal : Bool) :=
  solve + if internal then 0 else check

theorem earlier (solve check scan saved : ℕ) (possible : saved ≤ solve) :
    verified (solve-saved+scan) 0 true < verified solve check false ↔ scan < saved+check := by
  simp [verified]
  omega

/-- Compare the two solver objectives on their own scales. Equal
weights here refer to normalized latency, never to a pool of raw ticks. -/
def equalScore (orbit root baseOrbit baseRoot : ℕ) :=
  orbit*baseRoot+root*baseOrbit

theorem normalized (a b x y : ℕ) (p : 0 < x) (q : 0 < y) :
    equalScore a b x y < equalScore x y x y ↔ (a:ℚ)/x+(b:ℚ)/y < 2 := by
  unfold equalScore
  have px : 0 < (x:ℚ) := by exact_mod_cast p
  have py : 0 < (y:ℚ) := by exact_mod_cast q
  rw [← Nat.cast_lt (α := ℚ)]
  push_cast
  field_simp
  constructor <;> intro h <;> linarith

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnTrial
