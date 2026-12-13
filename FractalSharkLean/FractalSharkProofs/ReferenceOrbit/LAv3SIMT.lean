module

public import FractalSharkProofs.ReferenceOrbit.LAv3Warp
import Mathlib.Tactic.Linarith

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT

/-- Scalar attempts (including an escaping attempt) by lane and reset ordinal.
Finished or masked lanes contribute zero in all subsequent segments. -/
abbrev Runs := ℕ → ℕ → ℕ

def laneTotal (r : Runs) (m i : ℕ) := ∑ j ∈ Finset.range m, r i j

def peak (r : Runs) (n j : ℕ) := (Finset.range n).sup fun i => r i j

def persistent (r : Runs) (n m : ℕ) :=
  (Finset.range n).sup (laneTotal r m)

def nested (r : Runs) (n m : ℕ) :=
  ∑ j ∈ Finset.range m, peak r n j

variable {r : Runs} {n m i j : ℕ}

theorem lane_le_peak (hi : i < n) : r i j ≤ peak r n j :=
  Finset.le_sup (f := fun k => r k j) (Finset.mem_range.mpr hi)

theorem rejoin (r : Runs) (n m : ℕ) : persistent r n m ≤ nested r n m := by
  apply Finset.sup_le
  intro i hi
  exact Finset.sum_le_sum fun _ _ => lane_le_peak (Finset.mem_range.mp hi)

/-- Excess PT issues are exactly the slack of a longest-total lane.
Neither a successful LA evaluation nor a change in total work is needed. -/
theorem gap (hi : i < n) (h : persistent r n m = laneTotal r m i) :
    nested r n m - persistent r n m =
      ∑ j ∈ Finset.range m, (peak r n j - r i j) := by
  rw [h, Finset.sum_tsub_distrib _ (fun _ _ => lane_le_peak hi)]
  rfl

theorem common_winner (hn : 0 < n) :
    nested r n m = persistent r n m ↔
      ∃ i < n, ∀ j < m, r i j = peak r n j := by
  constructor
  · intro h
    obtain ⟨i, hi, hw⟩ := Finset.exists_mem_eq_sup (Finset.range n)
      ⟨0,Finset.mem_range.mpr hn⟩ (laneTotal r m)
    have hi' := Finset.mem_range.mp hi
    refine ⟨i,hi',fun j hj => ?_⟩
    have hz := gap (r := r) (m := m) hi' hw
    rw [h, Nat.sub_self] at hz
    have hd := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)).mp
      hz.symm j (Finset.mem_range.mpr hj)
    exact le_antisymm (lane_le_peak hi') (Nat.sub_eq_zero_iff_le.mp hd)
  · rintro ⟨i,hi,hw⟩
    apply le_antisymm _ (rejoin _ _ _)
    calc
      nested r n m = laneTotal r m i :=
        Finset.sum_congr rfl fun j hj => (hw j (Finset.mem_range.mp hj)).symm
      _ ≤ persistent r n m := Finset.le_sup (f := laneTotal r m) (Finset.mem_range.mpr hi)

/-- A sum of column maxima cannot exceed the number of actual scalar
attempts, which itself cannot exceed the capacity of a persistent warp. -/
theorem capacity (r : Runs) (n m : ℕ) :
    nested r n m ≤ ∑ i ∈ Finset.range n, laneTotal r m i ∧
    ∑ i ∈ Finset.range n, laneTotal r m i ≤ n * persistent r n m := by
  constructor
  · unfold laneTotal
    rw [Finset.sum_comm]
    apply Finset.sum_le_sum
    intro j _
    apply Finset.sup_le
    intro i hi
    exact Finset.single_le_sum (f := fun k => r k j) (fun _ _ => Nat.zero_le _) hi
  · simpa using (Finset.sum_le_sum (s := Finset.range n) (f := laneTotal r m)
      (g := fun _ => persistent r n m) fun _ h => Finset.le_sup (f := laneTotal r m) h)

/-- Changing where the PT loop breaks preserves the persistent count
when each lane performs the same total number of attempts. -/
theorem same_totals {s : Runs} {k : ℕ}
    (h : ∀ i < n, laneTotal r m i = laneTotal s k i) :
    persistent r n m = persistent s n k := by
  apply Finset.sup_congr rfl
  exact fun i hi => h i (Finset.mem_range.mp hi)

/-- On an aligned 16-byte orbit, all four HDR32 successor words use
the same sector. Splitting the warp clock by parity makes its sector
index affine on each half-open run, even when the offset is negative. -/
theorem sector_run (start len cursor u parity : ℕ) (hp : parity < 2) :
    (start ≤ 2*u+parity ∧ 2*u+parity < start+len ↔
      (start+1-parity)/2 ≤ u ∧ u < (start+len+1-parity)/2) ∧
    ((cursor : ℤ)+1+(2*u+parity)-start)/2 =
      (u : ℤ)+((cursor : ℤ)+1-start+parity)/2 := by
  omega

/-- The PT price is inclusive of HDR arithmetic, control and the four
successor loads. Other phases must be accounted for separately. -/
def work (price passes other : ℕ) := price * passes + other

theorem recovery {price p q a b : ℕ} (h : q ≤ p) :
    work price q b < work price p a ↔ b < a + price * (p-q) := by
  have he : price * p = price * q + price * (p-q) := by
    rw [← Nat.mul_add, Nat.add_sub_of_le h]
  unfold work
  omega

/-- If baseline utilization is high, the candidate may need more than
the available lanes to pay for its additional instructions. -/
theorem packing_limit {price p q a b attempts width : ℕ}
    (hc : attempts ≤ width*q) (hw : 0 < width)
    (h : width * work price p a ≤ price * attempts + width * b) :
    work price p a ≤ work price q b := by
  apply Nat.le_of_mul_le_mul_left _ hw
  refine h.trans ?_
  rw [work, Nat.mul_add, Nat.mul_left_comm width price]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ hc) _

/-- View 5, uint32 HDR32, 16 × 8 blocks. These prices use the baseline
only. PT rounds (47,604,080,055 - 11 × 4,727,489) / 193,545,997 to the
nearest instruction after removing workspace reloads. LA uses the existing
component prices in localityCost. The three-level search additionally
pays for descriptors and row gates at each depth, including failed scans. -/
def ptPrice : ℕ := 246

structure Traversal where
  stages : ℕ
  gates : ℕ
  prepares : ℕ
  deliveries : ℕ
  fallbacks : ℕ
  deriving Inhabited, Repr, BEq

def Traversal.instructions (t : Traversal) : ℕ :=
  19*t.stages + 27*t.gates + 53*t.prepares + 90*t.deliveries + 6*t.fallbacks

def Traversal.loads (t : Traversal) : ℕ :=
  4*t.stages + 3*t.gates + 5*t.prepares + 9*t.deliveries + t.fallbacks

/-- Counts are issued groups, even if only one lane participates.
The search charge includes a descriptor, gate and norm test. Its first
row is already gated, so charge only preparation and delivery there. -/
structure Phases where
  warps : ℕ
  passes : ℕ
  workspaces : ℕ
  searches : ℕ
  screens : ℕ
  initial : Traversal
  resumed : Traversal
  deriving Inhabited, Repr, BEq

def Phases.other (t : Phases) : ℕ :=
  -- 427 initialization/AT and 23 output instructions per warp.
  -- The pack/branch estimate is one stage entry per search.
  450*t.warps + 11*t.workspaces + 19*t.searches + (19+27+17)*t.screens +
    t.initial.instructions + t.resumed.instructions

def Phases.instructions (t : Phases) := work ptPrice t.passes t.other

def Phases.loads (t : Phases) :=
  4*(t.passes+t.workspaces) + 9*t.screens + t.initial.loads + t.resumed.loads

/-- Times scale with the instruction ratio at equal sustained issue
throughput. An independent rate in basis points tests that assumption. -/
def forecastNs (baseNs base candidate rate : ℕ) : ℕ :=
  baseNs*candidate*10000/(base*rate)

theorem time_budget {ns bound base candidate rate : ℕ} (h : 0 < base * rate) :
    bound < forecastNs ns base candidate rate ↔
      (bound+1)*(base*rate) ≤ ns*candidate*10000 := by
  exact Nat.le_div_iff_mul_le h

namespace View5

-- Frozen sums from --simt-summary, 512 warps / 16,256 valid pixels.
-- Shared by the checked arithmetic and the optional replay comparison.
-- No candidate counts enter the generation or pricing of a trace.
def baselineNs : ℕ := 43506080
def initial : Traversal := ⟨2560,34147,34147,31587,4368⟩
def resumed : Traversal := ⟨846,7572,8034,6726,1935⟩
def baseline : Phases := ⟨512,2697750,66438,0,0,initial,default⟩
def splitOnly : Phases := ⟨512,3385260,10099,0,0,initial,default⟩
def current : Phases := ⟨512,3295203,10134,60331,180993,initial,resumed⟩
def candidate : Phases := ⟨512,2634044,67771,67259,201777,initial,resumed⟩
def originalAttempts : ℕ := 75506756
def reentryAttempts : ℕ := 73258299
def baselineSectors : ℕ := 39782780
def currentSectors : ℕ := 31001656
def candidateSectors : ℕ := 41412520

end View5

end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT
