module

import FractalSharkProofs.ReferenceOrbit.LAv3Grouping

namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT

-- Same report and offsets as LAv3SIMTChecks. Freeze one input to
-- calibration, the number of warp groups at the search entry (34b0).
-- Compare in integer units of 1/512 launch, before extrapolation.
def residual (count : ℕ) :=
  (36720*count-512*1624162) + (512*1624162-36720*count)

def windowCounts : List ℕ :=
  [60331,56335,50212,39841,31055,23720,18851,15476,
   12676,11139,10100,9734,9652,9622,9622,9622]

theorem calibration :
    windowCounts[5]? = some 23720 ∧
    windowCounts.all (fun x => decide (x = 23720 ∨ residual 23720 < residual x)) ∧
    100*residual 23720 < 5*512*1624162 := by decide +kernel

-- Count the first descriptor, gate and threshold load at 37e0,
-- 3930 and 3a90, preparation at 3b80 and delivery at 4000.
def fitted : Phases :=
  {View5.current with
    searches := 23720, screens := 71160
    resumed := ⟨71894-71160,77782-71160,7028,5888,1775⟩}

theorem site_checks :
    fitted.screens = 3*fitted.searches ∧
    fitted.instructions = 822650804 ∧ fitted.loads = 14546564 ∧
    forecastNs View5.baselineNs View5.baseline.instructions fitted.instructions 10000 = 53397880 ∧
    100*7028*36720 > 145*341328*512 ∧ 100*5888*36720 > 145*289016*512 ∧
    100*fitted.loads*36720 < 101*1033087056*512 ∧
    100*fitted.instructions*36720 < 101*58633991669*512 ∧
    1033087056*512 < fitted.loads*36720 ∧ 58633991669*512 < fitted.instructions*36720 := by
  decide +kernel

-- A cheap maximum comparison is paid even when it fails. All
-- preparations and committed LA rows stay fixed in this comparison.
def guarded : Phases := {View5.candidate with searches := 462, screens := 1386}
def gatedWork := guarded.instructions + 4*View5.candidate.searches

theorem guarded_cost :
    gatedWork = 656228545 ∧ guarded.loads = 11520540 ∧
    View5.candidate.instructions-gatedWork = 13624740 ∧
    View5.baseline.instructions-gatedWork = 14028611 ∧
    forecastNs View5.baselineNs View5.baseline.instructions gatedWork 10000 = 42595489 := by
  decide +kernel

theorem hot_loop (extra : ℕ) :
    gatedWork + extra*guarded.passes < View5.baseline.instructions ↔ extra ≤ 5 := by
  change 656228545 + extra*2634044 < 670257156 ↔ _
  omega

-- The same eight interleaved warp subsets in both precisions. Each
-- pair gives (guarded, descending) in unmodified table layout.
def pairedGroups : List (ℕ × ℕ) :=
  [(80457148,82047515),(83365670,84516488),(84991068,85843727),(81898295,83356015),
   (80602682,82569532),(81303496,83539985),(80806384,83225622),(82803802,85158272),
   (80059416,81740204),(82690099,83958813),(84920028,85849785),(81918817,83428060),
   (80141228,82080248),(81586393,83568093),(80216321,82717302),(83507590,85864621)]

theorem paired_groups :
    pairedGroups.all (fun x => decide (x.1 < x.2)) ∧
    ((pairedGroups.take 8).map Prod.fst).sum = gatedWork ∧
    ((pairedGroups.take 8).map Prod.snd).sum = View5.baseline.instructions ∧
    ((pairedGroups.drop 8).map Prod.fst).sum = 655039892 ∧
    ((pairedGroups.drop 8).map Prod.snd).sum = 669207126 := by decide +kernel

-- Layout 4 with preparation reuse, charging exposed waits for sectors
-- and dependent decisions on both sides. The four corners imply the
-- full rectangle below because the two excess counters are positive.
theorem matched_wait (sector dep : ℕ) (hs : sector ≤ 2880) (hd : dep ≤ 4) :
    exposed 647870551 11308133 162716 sector 1 dep <
      exposed 661772829 10740763 75222 sector 1 dep ∧
    exposed 649393423 21753045 162076 sector 1 dep <
      exposed 663495620 20764319 74736 sector 1 dep := by
  unfold exposed
  constructor <;> omega

-- Keep only PT, preparations and deliveries after scalar handoff.
-- Award the *entire* layout/reuse credit to this subset, even the
-- credit for discarded phases. Nonnegative residual costs cannot win.
def optimistic (pt prepares rows original best : ℕ) :=
  ptPrice*pt + 53*prepares + 90*rows - (original-best)

theorem scheduled_floor (extra : ℕ) :
    661772829 < optimistic 1689865 2306227 1751070 834765530 822605996 + extra ∧
    663495620 < optimistic 1687464 2305197 1750498 833804149 823785340 + extra ∧
    661772829 < optimistic 1690975 2303861 1755583 798362523 786271935 + extra ∧
    663495620 < optimistic 1688432 2302888 1755067 797546689 787595929 + extra := by
  unfold optimistic ptPrice
  omega

theorem vote_floor (votePrice : ℕ) (h : 4 ≤ votePrice) :
    670257156 < 726859673-16*2758273+votePrice*2758273 := by omega

-- A counterexample to transferring the View 5 design ordering to
-- the fixed synthetic prefixes. No native timing is assumed here.
theorem prefix_order :
    834765530 > 670257156 ∧ 833804149 > 669207126 ∧
    55456256 < 64558208 ∧ 35283328 < 64565952 ∧
    4018496 > 3792000 ∧ 10298048 > 10088896 := by decide +kernel

#print axioms partition
#print axioms masks
#print axioms regroup
#print axioms coarsen
#print axioms grouping_bounds
#print axioms max_screen
#print axioms phase_margin
#print axioms mandatory_floor
#print axioms screening_margin
#print axioms calibration
#print axioms site_checks
#print axioms guarded_cost
#print axioms hot_loop
#print axioms paired_groups
#print axioms matched_wait
#print axioms scheduled_floor
#print axioms vote_floor
#print axioms prefix_order
end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT
