module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Decisions involving a complete result. Native timing, interval inputs
and the identity of a captured table/seed are explicit external observations. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

-- testcuda_hpshark.ncu-rep SHA-256
-- c1425a05f29c70957722ecbd2f0dcc377cecf91848dfe102a3a0aaad26424e81
-- Range 0, actions 0 and 1. The specialization identifies storage
-- (16384 words), not the runtime active width. 65 blocks x 256 threads,
-- 127 registers per thread, 98304 dynamic shared bytes per block.
-- Times are ns per launch. SM elapsed cycles are rounded to integers.
structure Launch where
  ns : ℕ
  cycles : ℕ
  samples : ℕ
  barrier : ℕ
  scoreboard : ℕ
  wait : ℕ
  localLoads : ℕ
  localStores : ℕ

def action0 : Launch := ⟨86471552,154051229,2434061,623200,440026,572107,17463185,9883788⟩
def action1 : Launch := ⟨82768640,153642954,2444439,624374,449994,572831,17463211,9883801⟩

-- A short, elapsed-only comparison can move significantly more than
-- the cycle count. No samples are priced as elapsed cycles.
theorem spread :
    104*action1.ns < 100*action0.ns ∧ action1.cycles < action0.cycles ∧
    1000*action0.cycles < 1003*action1.cycles ∧
    25*action0.samples < 100*action0.barrier ∧ 100*action0.barrier < 26*action0.samples ∧
    25*action1.samples < 100*action1.barrier ∧ 100*action1.barrier < 26*action1.samples := by
  decide +kernel

-- Interval test on a common batch, including all charged setup. It is
-- valid only if the observed bounds transfer to the candidate workload.
theorem within_budget (lo hi fixed units : ℕ) (positive : 0 < units) :
    (∀ base event : ℕ, lo ≤ base → event ≤ hi → fixed+units*event < base) ↔
      fixed < lo ∧ hi ≤ (lo-fixed-1)/units := by
  rw [← Portfolio.threshold positive]
  constructor
  · exact fun h => h lo hi le_rfl le_rfl
  · intro fit base event size price
    have := Nat.mul_le_mul_left units price
    omega

/-- One scan can certify a batch of trial corrections. Reusing a scan
requires exactly the same center, radius, period, grid and tolerance. -/
theorem batch {g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid}
    {c : Parameter} {ρ ε : ℚ} {p : ℕ} {b : Disk.Box}
    (hp : 0 < p) (run : Disk.scan g c ρ p p 0 Disk.initial = some b)
    (test : Disk.selfTest g b ρ = true) (xs : List Parameter) :
    ∃ root ∈ Disk.ball c ρ, Period.LeastPeriod root p ∧
      (∀ y ∈ Disk.ball c ρ, orbit y p = 0 → y = root) ∧
      ∀ x ∈ xs.filter (Disk.accepts g c b ρ ε),
        x.value ∈ Disk.ball c ρ ∧ ‖b.d.value⁻¹ * orbit x.value p‖ ≤ (ε : ℝ) ∧
          dist x.value root ≤ (ε : ℝ) := by
  obtain ⟨root, inside, least, unique, all⟩ := Disk.common_root hp run test
  exact ⟨root, inside, least, unique, fun x hx => all x ε (List.mem_filter.mp hx).2⟩

/-- End-to-end five-percent improvement including the scan shared by both
strategies. The scan cancels at break-even but affects a fractional target. -/
theorem five (inc candidate retries scan : ℕ) :
    100*(candidate+retries+scan) ≤ 95*(inc+scan) ↔
    100*(candidate+retries)+5*scan ≤ 95*inc := by omega

-- A failed early certification pays a whole extra scan and the ordinary
-- correction anyway. Use trial counts, with no probabilistic independence.
theorem early (wins losses pass scan check : ℕ) :
    (wins+losses)*check + losses*(pass+scan) < (wins+losses)*pass ↔
    (wins+losses)*check + losses*scan < wins*pass := by
  rw [Nat.mul_add, Nat.add_mul wins losses pass]; omega

/-- Two producer groups and the join share a cooperative grid. No serial
barrier cost can be saved merely by moving work between the groups. -/
theorem split (z d traffic skew spill fused : ℕ) :
    max z d + traffic + skew + spill < fused ↔
    z + traffic + skew + spill < fused ∧ d + traffic + skew + spill < fused := by omega

/-- Parallel CRT merging requires at least this many levels of binary
combination. Encoding, range checks and carry are extra work. -/
def leaves : ℕ → ℕ
  | 0 => 1
  | i+1 => leaves i + leaves i

theorem fanIn (i : ℕ) : leaves i = 2^i := by
  induction i with
  | zero => rfl
  | succ i ih => rw [leaves, ih, pow_succ, Nat.mul_two]

theorem span_bound (i n : ℕ) (covered : n ≤ leaves i) :
    n ≤ 2^i := by simpa only [fanIn] using covered

/-- Delayed normalization retains a quadratic correction. The three
cross terms are needed before the next cutoff or branch comparison. -/
theorem redundant (x y r s : ℤ) :
    (x+r)^2-(y+s)^2 = x^2-y^2+2*(x*r-y*s)+(r^2-s^2) ∧
    2*(x+r)*(y+s) = 2*x*y+2*(x*s+y*r+r*s) := by
  constructor <;> ring

/-- Spectral reuse after a chop needs the transformed discarded tail.
Dropping this term is valid only when its image vanishes. -/
theorem spectral {R : Type} [CommRing R] (raw head tail scale : R)
    (split : raw = scale * head + tail) :
    raw = scale * head ↔ tail = 0 := by
  rw [split, add_eq_left]

-- All channel-wise errors must fit before converting a Fourier result.
-- A failed rounding test pays the entire exact replay.
theorem recover_many (estimate : ℕ → ℚ) (r : ℕ → ℚ) (y x : ℕ → ℤ) (n : ℕ)
    (safe : ∀ i < n, Opportunities.unambiguous (estimate i) (r i) (y i) = true)
    (bound : ∀ i < n, |estimate i-x i| ≤ r i) :
    ∀ i < n, y i = x i :=
  fun i hi => Opportunities.accept_fft (safe i hi) (bound i hi)

-- A single wrap leaves the upper tail necessary for normalization.
theorem unfold_tail (lo hi b : ℤ) :
    (lo+hi)+(b-1)*hi = lo+b*hi := by ring

/-- Pixel coverage in a dense 16 by 2 warp traversal. The native reader
also checks uniqueness and count before comparing the raw lane fields. -/
theorem raster (x y tiles : ℕ) (fits : x < tiles*16) :
    let i := ((y/2)*tiles+x/16)*32 + y%2*16 + x%16
    (i/32%tiles*16+i%16, i/32/tiles*2+i/16%2) = (x,y) := by
  have t : 0 < tiles := by omega
  have h : x/16 < tiles := by omega
  have a : ((y/2*tiles+x/16)*32 + y%2*16 + x%16)/32 = y/2*tiles+x/16 := by omega
  dsimp only
  rw [a, Nat.mul_comm (y/2) tiles, Nat.mul_add_mod, Nat.mod_eq_of_lt h,
    Nat.mul_add_div t, Nat.div_eq_of_lt h]
  apply Prod.ext <;> simp only <;> omega

-- At a fixed scalar update the surviving lanes occupy at least this
-- many warps. A descending sort of *eventual* lifetimes leaves all live
-- lanes in a prefix. Only the last occupied warp can then be partial.
theorem live_warps (live occupied : ℕ) (capacity : live ≤ occupied*32) :
    (live+31)/32 ≤ occupied ∧
    ((live+31)/32 = occupied ↔ occupied*32 < live+32) := by omega

-- Count the lower bound once per update. This permits independent
-- schedules at each update, even if movement were free.
theorem live_sum (steps : List (ℕ × ℕ))
    (fits : ∀ s ∈ steps, s.1 ≤ s.2*32) :
    (steps.map fun s => (s.1+31)/32).sum ≤ (steps.map Prod.snd).sum := by
  induction steps with
  | nil => exact le_rfl
  | cons s rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (live_warps _ _ (fits s (by simp))).1
      (ih fun t ht => fits t (List.mem_cons_of_mem _ ht))

/-- Compose a coefficient construction bound with a transformed parameter
bound. A screen using only the last rounding omits all three input terms. -/
theorem transform {z Z a A d b B out rz ra rb r : ℚ}
    (ez : |z-Z| ≤ rz) (ea : |a-A| ≤ ra) (eb : |b-B| ≤ rb)
    (last : |out-(z*a+d*b)| ≤ r) :
    |out-(Z*A+d*B)| ≤ r + rz * |A| + |z| * ra + |d| * rb := by
  have h : out-(Z*A+d*B) = (out-(z*a+d*b)) + (z-Z)*A + z*(a-A) + d*(b-B) := by ring
  rw [h]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · exact (abs_add_le _ _).trans (add_le_add last (by
        rw [abs_mul]; exact mul_le_mul_of_nonneg_right ez (abs_nonneg _)))
    · rw [abs_mul]; exact mul_le_mul_of_nonneg_left ea (abs_nonneg _)
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left eb (abs_nonneg _)

-- A scalar decision may use the propagated error on the value and
-- also on the threshold. Touching the strict boundary requires care.
def screen (value threshold valueErr thresholdErr : ℚ) : Option Bool :=
  if value+valueErr < threshold-thresholdErr then some true
  else if threshold+thresholdErr ≤ value-valueErr then some false
  else none

theorem screen_exact {x t v b r s : ℚ} (hx : |v-x| ≤ r) (ht : |b-t| ≤ s) :
    (screen v b r s).getD (decide (x < t)) = decide (x < t) := by
  obtain ⟨h₁,h₂⟩ := abs_le.mp hx
  obtain ⟨h₃,h₄⟩ := abs_le.mp ht
  unfold screen
  split
  · simp [show x < t by linarith]
  split
  · simp [show ¬ x < t by linarith]
  · rfl

/-- Composing optimizations may save the very same delivery twice. -/
theorem composed (savedReuse savedReset overlap pressure : ℕ)
    (common : overlap ≤ savedReuse) :
    pressure < savedReuse-overlap+savedReset ↔
    pressure+overlap < savedReuse+savedReset := by omega

-- Routing selected warps to persistent queues must repay the cost of
-- classification, storage, regrouping and the final scatter.
theorem regroup (old new classify queue scatter : ℕ) :
    new + classify + queue + scatter < old ↔ classify + queue + scatter < old-new := by omega

/-- Include construction and upload exactly once per table generation. -/
theorem amortize (old new extra frames : ℕ) (faster : new < old) :
    extra+frames*new < frames*old ↔ extra/(old-new) < frames := by
  rw [Nat.div_lt_iff_lt_mul (by omega : 0 < old-new), Nat.mul_sub]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
