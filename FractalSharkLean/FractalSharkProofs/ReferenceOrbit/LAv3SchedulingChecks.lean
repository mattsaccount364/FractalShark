module

import FractalSharkProofs.ReferenceOrbit.LAv3Scheduling

namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.Scheduling

/-- The dense policy admits a whole cohort for testing, or suppresses
it. Even the dense case still filters every lane on its own gate. -/
theorem dense_vote (offers : Finset ℕ) (slot len : ℕ → ℕ) (eligible : ℕ → Bool)
    (width : offers.card ≤ 32) :
    commitMask {quorum := 32} offers slot len true eligible =
    if offers.card = 32 then offers.filter (fun i => eligible i) else ∅ := by
  have iff : 32 ≤ offers.card ↔ offers.card = 32 := by omega
  simp [commitMask,Filter.admit,iff]

/-- Free oracles on the two native panels, in order of increasing
choice. Per-warp minima over all 73 controls include the 14 free
switches. The arithmetic assumes the replayed minima as inputs. -/
def ordered (base guard pair oneSwitch anyPolicy : ℕ) : Prop :=
  anyPolicy ≤ oneSwitch ∧ oneSwitch ≤ pair ∧ pair ≤ guard ∧ guard < base ∧
  100*pair > 97*base ∧ 100*oneSwitch < 92*base ∧ 100*anyPolicy > 89*base

theorem oracle_gap :
    ordered 670257156 656228545 655743960 611026977 601870306 ∧
    ordered 669207126 655039892 654564113 610248921 602167824 := by
  unfold ordered
  decide +kernel

-- The first loop pays for the countdown and dispatch. At 128 PT
-- attempts both panels use the whole allowance on every warp.
theorem charged_front :
    620736281 + 512*(2*128+4) = 620869401 ∧
    619805437 + 512*(2*128+4) = 619938557 ∧
    100*620869401 < 93*670257156 ∧ 100*619938557 < 93*669207126 ∧
    100*64199616 > 99*64558208 ∧ 100*52238656 > 80*64565952 := by decide +kernel

-- The first 32 scalar attempts are free of votes. Each subsequent
-- reached, unscreened sibling cohort costs 16 instructions to decide.
theorem dense_cost :
    55388160 + 64*(2*32+4) + 38272*16 = 56004864 ∧
    35079296 + 64*(2*32+4) + 8256*16 = 35215744 ∧
    100*56004864 < 87*64558208 ∧ 100*35215744 < 55*64565952 ∧
    100*623169603 < 94*670257156 ∧ 100*623306535 < 94*669207126 ∧
    3800704 > 3792000 ∧ 10097344 > 10088896 := by decide +kernel

-- Use signed differences in units of 1/10000 of an issue. Four
-- additional instructions per PT pass and 32 per ballot (16 already
-- included) still fit even at the adverse sector and dependency prices.
theorem dense_margin (sector dep extra vote : ℕ) (hs : sector ≤ 2880)
    (hd : dep ≤ 4) (he : extra ≤ 4) (hv : vote ≤ 32) :
    exposed (623169603-16*33985+vote*33985+extra*2099990) 139768539 1723590 sector 1 dep <
      exposed 670257156 40939666 75222 sector 1 dep ∧
    exposed (623306535-16*33978+vote*33978+extra*2100582) 140075697 1723380 sector 1 dep <
      exposed 669207126 40964492 74736 sector 1 dep ∧
    exposed (56004864-16*38272+vote*38272+extra*192512) 1830592 323456 sector 1 dep <
      exposed 64558208 1054528 1152 sector 1 dep ∧
    exposed (35215744-16*8256+vote*8256+extra*120320) 1118976 131776 sector 1 dep <
      exposed 64565952 1057344 1152 sector 1 dep := by
  unfold exposed
  refine ⟨?_,?_,?_,?_⟩ <;> omega

-- A small throughput change can reverse the result. Here the ratio
-- on the right assumes only 98 percent of the original issue rate.
theorem reversal :
    100*exposed 623169603 139768539 1723590 180 16 4 >
      98*exposed 670257156 40939666 75222 180 16 4 ∧
    100*exposed 623306535 140075697 1723380 180 16 4 >
      98*exposed 669207126 40964492 74736 180 16 4 := by decide +kernel

-- The eight held-out column ranges in each precision. Each entry
-- lists the baseline, billed selection including BOTH pilot paths,
-- and regret against the cheaper of the two fixed holdout policies.
def folds : List (ℕ × ℕ × ℕ) := [
  (577718879,538493511,0),(595349146,557943648,0),(594827709,553600512,0),(594062829,552370082,0),
  (592002612,549267492,0),(595376542,556227505,0),(577101842,538419291,0),(565360533,526034793,0),
  (576787439,537764815,0),(593964514,556771656,0),(593861865,552440604,0),(592758027,551713062,0),
  (591666892,548916817,0),(594278432,555145401,0),(576427967,537669130,0),(564704746,525491178,0)]

theorem pilot_holdout :
    folds.length = 16 ∧ folds.all (fun (base,charge,regret) =>
      decide (100*charge < 94*base ∧ regret = 0)) ∧
    useResume 1003119 865424 56 ∧ useResume 816229 548098 56 ∧
    100*50332287 < 90*56488432 ∧ 100*32057815 < 57*56495208 ∧
    ¬ useResume 59578 59302 56 ∧ ¬ useResume 157963 157687 56 := by
  decide +kernel

-- Per block the cap increases from 8192 through 32768 to 131072.
-- Each pair uses irregular then uniform cuts. The third entry is the
-- number of differing pixel counts out of the eight 32-lane warps.
def panels : List (ℕ × ℕ × ℕ) := [
  -- View 26, 24 bits, 4096 updates
  (474000,475088,0),(474000,475088,0),(474000,475088,0),
  (474000,475088,0),(474000,475088,0),(474000,475088,0),
  -- View 26, 24 bits, 16384 updates
  (30840,30968,0),(6472,6504,0),(32256640,13734232,0),
  (32256640,13155792,0),(225722080,96027992,0),(225722080,91980880,0),
  -- View 26, 24 bits, 65536 updates
  (30840,30968,0),(6472,6504,0),(14632,14664,0),
  (14632,14664,0),(129004096,36184040,0),(129004096,34900056,0),
  -- View 26, 53 bits, 4096 updates
  (8069776,7612248,0),(8069776,7000608,0),(56438512,56407048,0),
  (56438512,51882256,0),(249913456,252415920,0),(249913456,232180424,0),
  -- View 26, 53 bits, 16384 updates
  (30840,30968,0),(6472,6504,0),(32256640,27164496,0),
  (32256640,25176408,0),(225722080,207513416,0),(225722080,192332112,0),
  -- View 26, 53 bits, 65536 updates
  (30840,30968,0),(6472,6504,0),(14632,14664,0),
  (14632,14664,0),(129004008,128238392,0),(129004008,118737088,0),
  -- View 28, 24 bits, 4096 updates
  (1261112,1262168,0),(1261112,1262168,0),(1261112,1262168,0),
  (1261112,1262168,0),(1261112,1262168,0),(1261112,1262168,0),
  -- View 28, 24 bits, 16384 updates
  (30840,30968,0),(6472,6504,0),(2679056,2136224,0),
  (2677696,2132896,0),(2679056,2136224,0),(2677696,2132896,0),
  -- View 28, 24 bits, 65536 updates
  (30840,30968,0),(6472,6504,0),(32955240,5741248,0),
  (32953880,5741872,0),(100582504,19506560,0),(100581144,19505392,0),
  -- View 28, 53 bits, 4096 updates
  (8070744,4505768,0),(8070744,4401968,0),(9010096,5502656,256),
  (9010096,5331224,256),(9010096,5502656,256),(9010096,5331224,256),
  -- View 28, 53 bits, 16384 updates
  (30840,30968,0),(6472,6504,0),(17652040,7436144,256),
  (17650680,7054696,256),(17652040,7436144,256),(17650680,7054696,256),
  -- View 28, 53 bits, 65536 updates
  (30840,30968,0),(6472,6504,0),(32955240,5741248,0),
  (32953880,5741872,0),(120982056,31035208,256),(120980696,31011792,256)]

theorem panel_counts :
    panels.length = 72 ∧
    panels.countP (fun (a,b,_) => b < a) = 39 ∧
    panels.countP (fun (a,b,_) => 100*b < 95*a) = 37 ∧
    panels.countP (fun (_,_,n) => n != 0) = 10 ∧
    panels.all (fun (a,b,n) => decide (10000*b ≤ 10101*a ∧ (n = 0 ∨ n = 256))) ∧
    (panels.take 54).all (fun (_,_,n) => n == 0) := by decide +kernel

-- Two controls differing only in the interior row boundaries. The
-- same reference length, cap and number of rows admit opposite rankings.
theorem irregular_reversal :
    panels[22]? = some (249913456,252415920,0) ∧
    panels[23]? = some (249913456,232180424,0) ∧
    249913456 < 252415920 ∧ 100*232180424 < 93*249913456 := by decide +kernel

-- On this View 28 panel every baseline count is 24990 and every
-- dense count is 24890. The two absolute-error sums uniquely identify
-- the reference outcome for every sampled pixel. First maximize the
-- difference of the distances (100), then the baseline distance (7778).
theorem capped_panel (direct : ℕ → ℕ) (cap : ∀ i < 256, direct i ≤ 32768)
    (old : ∑ i ∈ Finset.range 256, ((24990-direct i)+(direct i-24990)) = 1991168)
    (new : ∑ i ∈ Finset.range 256, ((24890-direct i)+(direct i-24890)) = 2016768) :
    ∀ i < 256, direct i = 32768 := by
  let indices := Finset.range 256
  let a := fun i => (24990-direct i)+(direct i-24990)
  let b := fun i => (24890-direct i)+(direct i-24890)
  have eq : ∑ i ∈ indices, b i = ∑ i ∈ indices, (a i+100) := by
    rw [show ∑ i ∈ indices, b i = 2016768 from new,Finset.sum_add_distrib,
      show ∑ i ∈ indices, a i = 1991168 from old]
    simp [indices]
  have sat := (Finset.sum_eq_sum_iff_of_le
    (s := indices) (f := b) (g := fun i => a i+100)
    (by intro i _; dsimp [a,b]; omega)).mp eq
  have aux (i : ℕ) (hi : i ∈ indices) : 24990 ≤ direct i ∧ a i ≤ 7778 := by
    have he := sat i hi
    have := cap i (Finset.mem_range.mp hi)
    dsimp [a,b] at he ⊢
    omega
  have top : ∑ i ∈ indices, a i = ∑ _i ∈ indices, (7778 : ℕ) := by
    rw [show ∑ i ∈ indices, a i = 1991168 from old]
    simp [indices]
  have every := (Finset.sum_eq_sum_iff_of_le (fun i hi => (aux i hi).2)).mp top
  intro i hi
  have mem : i ∈ indices := Finset.mem_range.mpr hi
  have := every i mem
  have lower := (aux i mem).1
  dsimp [a] at this
  omega

-- Gains and losses compare direct matches on the same changed pixels.
-- Unchanged pixels make exactly zero contribution to the net difference.
theorem match_tradeoff :
    47+66+4263 = 4376 ∧ 66+802+1411 = 2279 ∧
    802-66 = 736 ∧ 687-84 = 603 ∧ 482-115 = 367 ∧ 31-19 = 12 ∧
    54684 < 79462 ∧ 11283 < 11715 ∧
    100*621391682 < 93*669207126 := by decide +kernel

#print axioms capped_panel
#print axioms match_tradeoff
#print axioms pilot_holdout
#print axioms panel_counts
#print axioms irregular_reversal
#print axioms saturation
#print axioms participants
#print axioms disabled
#print axioms fallback
#print axioms append_route
#print axioms decreases
#print axioms bounded
#print axioms interval_bill
#print axioms critical_lane
#print axioms break_even
#print axioms margin
#print axioms optimal
#print axioms amortized
#print axioms pilot_decision
#print axioms dense_vote
#print axioms oracle_gap
#print axioms charged_front
#print axioms dense_cost
#print axioms dense_margin
#print axioms reversal

end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.Scheduling
