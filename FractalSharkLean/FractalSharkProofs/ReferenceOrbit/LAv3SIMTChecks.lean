module

import FractalSharkProofs.ReferenceOrbit.LAv3SIMT

namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT

open View5

-- No accepted jump. Alternating bottlenecks alone lose 800 passes.
def crossed : Runs := fun i j => if i % 2 == j then 900 else 100

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
theorem rejected_reset :
    persistent crossed 32 2 = 1000 ∧ nested crossed 32 2 = 1800 := by decide +kernel

theorem fewer_attempts :
    (∀ i, laneTotal crossed 2 i < 1100) ∧
    work ptPrice 1100 0 < work ptPrice (nested crossed 32 2) 0 := by
  constructor
  · intro i
    have parity : i%2 = 0 ∨ i%2 = 1 := by omega
    rcases parity with even | odd
    · simp [laneTotal, Finset.sum_range_succ, crossed, even]
    · simp [laneTotal, Finset.sum_range_succ, crossed, odd]
  · rw [rejected_reset.2]
    decide

-- A lane exits, another keeps going, and the third was masked out.
theorem ragged :
    let r : Runs := fun i j => if i == 0 then 4 else if i == 1 && j == 0 then 3 else 0
    persistent r 3 2 = 8 ∧ nested r 3 2 = 8 ∧ nested r 0 2 = 0 := by decide +kernel

-- testcuda.ncu-rep SHA256 23a75557cffdb840fa1701a8bba9d98c8d75d01071ca828be98e0e19ca3b59ac
-- Range 0, actions 9 and 12, RTX 5090. View 5, default 4,718,592,
-- 1080 × 1080 AA1, Bits32 HDRFloat<float>, uncompressed, 68 × 135 blocks.
-- SASS offsets relative to the first PC. The independent hardware
-- counters are not forced to match the source replay.
structure Capture where
  ns : ℕ
  hardware : ℕ
  source : ℕ
  pt : ℕ
  passes : ℕ
  attempts : ℕ
  loads : ℕ
  sectors : ℕ
  l1HitPpm : ℕ
  l2HitPpm : ℕ
  registers : ℕ
  occupancyPpm : ℕ
  lanesMilli : ℕ

def v2 : Capture :=
  ⟨baselineNs,48031431805,48027363853,47604080055,193545997,5413103347,
    833840252,2923935874,985565,799028,43,720445,27298⟩

def v3 : Capture :=
  ⟨55678784,58633991669,58635694139,57743255599,236358145,5250354364,
    1033087056,2322713290,981991,829686,46,703981,21732⟩

-- v2 boundaries 2340,3640. v3 boundaries 2120,2200,3480,47c0.
-- Successor LDG at 2c30 / 2b60. v2 reload at 3540..35e0. v3
-- workspace 2150, reset 34b0, outer backedge 47b0. The entry to
-- reentry and the post-reconvergence workspace have different masks.
theorem reconcile :
    422439538+v2.pt+844260 = v2.source ∧
    391347148+10103464+v3.pt+483321832+7666096 = v3.source ∧
    36704+684972 = 721676 ∧ 1165013+8683192 = 9848205 ∧
    684972 < 1624162 ∧ 1624162 < 8683192 ∧
    (v2.pt-11*4727489+v2.passes/2)/v2.passes = ptPrice ∧
    v3.pt*10/v3.passes = 2443 := by decide +kernel

-- At least 95% of the source increase is in PT, even though there
-- are fewer scalar attempts and fewer global read sectors.
theorem paired :
    v3.attempts < v2.attempts ∧ v3.passes > v2.passes ∧
    v3.loads > v2.loads ∧ v3.sectors < v2.sectors ∧
    95*(v3.source-v2.source) < 100*(v3.pt-v2.pt) ∧
    v2.hardware < v3.hardware ∧ v2.ns < v3.ns := by decide +kernel

-- Compare ratios by cross multiplication, without rounding or treating
-- per-kernel active lanes as the PT successor instruction's lane count.
abbrev within (num den actualNum actualDen toleranceBp : ℕ) : Prop :=
  0 < den ∧ 0 < actualDen ∧
  ((num*actualDen - actualNum*den) + (actualNum*den - num*actualDen)) * 10000 ≤
    toleranceBp * den * actualDen

-- Ratios are allowed five percentage points of error for passes and
-- instructions, ten for time and 1.5 lanes for scalar participation.
theorem sample_pt :
    reentryAttempts < originalAttempts ∧ baseline.passes < current.passes ∧
    within current.passes baseline.passes v3.passes v2.passes 500 ∧
    within originalAttempts baseline.passes v2.attempts v2.passes 15000 ∧
    within reentryAttempts current.passes v3.attempts v3.passes 15000 := by decide +kernel

def predicted (p : Phases) (rate : ℕ) :=
  forecastNs v2.ns baseline.instructions p.instructions rate

theorem sample_cost :
    baseline.instructions = 670257156 ∧ current.instructions = 830423368 ∧
    baseline.instructions < current.instructions ∧ current.instructions < splitOnly.instructions ∧
    within current.instructions baseline.instructions v3.hardware v2.hardware 500 ∧
    predicted current 10000 = 53902394 ∧ v2.ns < predicted current 10000 ∧
    within (predicted current 10000) v2.ns v3.ns v2.ns 1000 ∧
    predicted current 10500 < v3.ns ∧ v3.ns < predicted current 9500 := by decide +kernel

-- The PT sector count is a subset of global traffic. Even a close PT
-- prediction can miss narrower masks for reentry and total load issues.
theorem sample_memory :
    baseline.loads = 11628819 ∧ current.loads = 15551091 ∧
    currentSectors < baselineSectors ∧ baselineSectors < candidateSectors ∧
    3*1624162*512 > current.searches*36720 ∧
    2*1624162*512 < current.searches*36720 ∧
    100*current.loads*36720 > 105*v3.loads*512 := by decide +kernel

-- Prospective only. A persistent scalar loop with identical reentry
-- decisions avoids the reset barrier, but searches can issue more often.
theorem forecast :
    baseline.passes-candidate.passes = 63706 ∧
    candidate.instructions = 669853285 ∧ candidate.loads = 13324059 ∧
    candidate.instructions < baseline.instructions ∧
    baseline.instructions-candidate.instructions = 403871 ∧
    predicted candidate 10000 = 43479864 ∧
    predicted candidate 9500 = 45768278 ∧ predicted candidate 10500 = 41409395 := by
  decide +kernel

theorem reversal (extra : ℕ) :
    (candidate.instructions + ptPrice*extra < baseline.instructions ↔ extra ≤ 1641) ∧
    (candidate.instructions + candidate.searches*extra < baseline.instructions ↔ extra ≤ 6) := by
  rw [forecast.2.1, sample_cost.1]
  change (669853285+246*extra < 670257156 ↔ _) ∧
    (669853285+67259*extra < 670257156 ↔ _)
  omega

-- Hold the successful jumps and shared work fixed. Even if all
-- incremental search and LA costs disappeared, only 2.4% is available.
theorem ideal_ceiling (other : ℕ) (h : baseline.other ≤ other) :
    976*baseline.instructions < 1000*work ptPrice candidate.passes other := by
  have floor : 976*baseline.instructions < 1000*work ptPrice candidate.passes baseline.other :=
    by decide +kernel
  exact floor.trans_le (Nat.mul_le_mul_left _ (Nat.add_le_add_left h _))

-- A uniform exposed surcharge per successor sector in ten-thousandths
-- of an instruction. No charge for any other memory traffic here.
theorem sector_reversal (price : ℕ) :
    10000*candidate.instructions + candidateSectors*price <
      10000*baseline.instructions + baselineSectors*price ↔ price ≤ 2478 := by
  rw [forecast.2.1, sample_cost.1]
  unfold candidateSectors baselineSectors
  omega

#print axioms lane_le_peak
#print axioms rejoin
#print axioms gap
#print axioms common_winner
#print axioms capacity
#print axioms same_totals
#print axioms sector_run
#print axioms recovery
#print axioms packing_limit
#print axioms time_budget
#print axioms rejected_reset
#print axioms paired
#print axioms sample_pt
#print axioms sample_cost
#print axioms sample_memory
#print axioms forecast
#print axioms reversal
#print axioms ideal_ceiling
#print axioms sector_reversal
end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT
