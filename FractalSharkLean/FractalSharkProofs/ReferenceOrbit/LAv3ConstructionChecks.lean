module

import FractalSharkProofs.ReferenceOrbit.LAv3Construction

namespace FractalSharkProofs.ReferenceOrbit.LAv3.Construction

-- A longer row can fail its prepared gate while two short rows succeed.
-- Two successful rows can also cost more than a single accepted row.
theorem misleading_proxies :
    (2 : ℕ) > 1 ∧ 27+53+2*SIMT.ptPrice > 2*(27+53+90) ∧
      2*(27+53+90) > 27+53+90 := by decide +kernel

-- One expensive rejection can justify splitting while the colder pair
-- should stay merged. All edges have the same byte stride in this example.
def exampleGraph : Graph
  | 0 => [⟨2,60,572⟩,⟨1,60,170⟩]
  | 1 => [⟨1,60,170⟩]
  | 2 => [⟨2,60,170⟩,⟨1,60,170⟩]
  | 3 => [⟨1,60,170⟩]
  | _ => []

theorem example_frontier :
    solve exampleGraph 4 1000 4 0 119 = 1000 ∧
    solve exampleGraph 4 1000 4 0 120 = 742 ∧
    solve exampleGraph 4 1000 4 0 180 = 510 ∧
    solve exampleGraph 4 1000 4 0 240 = 510 := by decide +kernel

-- Cross-check the old instruction convention before charging per-return AT.
theorem historical :
    SIMT.View5.baseline.instructions = 670257156 := by decide +kernel

-- Full (uncensored) HDR32 holdout on View 25. A bound for every handoff
-- change within one raw period in each warp, even with free LA.
theorem one_period_ceiling {q : ℕ} (h : 2211793727 ≤ q + 4*900000) :
    let a := SIMT.Traversal.instructions ⟨24,18535,18535,18520,41⟩
    998 * SIMT.work SIMT.ptPrice 2211793727 (1844+a) <
      1000 * SIMT.work SIMT.ptPrice q 1844 := by
  simp only [SIMT.work, SIMT.ptPrice, SIMT.Traversal.instructions]
  omega

/-- Conditional instruction saving on the HDR32 View 25 holdout. The
four thresholds are minima over 32 lanes, not average handoff gains.
Allow another one billion modeled instructions for reloads and setup. -/
theorem five_update_saving {q extra : ℕ}
    (h : q + (1189907 + 4210007 + 1099120112 + 4820007) ≤ 2211793727)
    (budget : extra ≤ 1000000000) :
    let a := SIMT.Traversal.instructions ⟨24,18535,18535,18520,41⟩
    let b := SIMT.Traversal.instructions ⟨28,442731163,442731158,442731149,83⟩
    storage (205723-7) 7 60 16 < storage (235006-6) 6 60 16 ∧
    100 * SIMT.work SIMT.ptPrice q (b+extra) <
      64 * SIMT.work SIMT.ptPrice 2211793727 a := by
  simp only [storage, SIMT.work, SIMT.ptPrice, SIMT.Traversal.instructions]
  omega

-- Holding the AT fixed, a shorter scalar tail on View 28 HDR32 need
-- not pay for additional rows. View 14 AA1 even increases both the
-- per-warp PT passes and the complete AT-independent charge.
theorem five_update_reversal :
    SIMT.work SIMT.ptPrice 20317 (SIMT.Traversal.instructions ⟨28,328,324,309,88⟩) <
      SIMT.work SIMT.ptPrice 17278 (SIMT.Traversal.instructions ⟨28,7235,7231,7220,129⟩) ∧
    SIMT.work SIMT.ptPrice 144 (SIMT.Traversal.instructions ⟨20,290,280,270,93⟩) <
      SIMT.work SIMT.ptPrice 118610 (SIMT.Traversal.instructions ⟨24,116,104,92,48⟩) ∧
    SIMT.work SIMT.ptPrice 18577 (SIMT.Traversal.instructions ⟨20,4013,4013,3993,113⟩) <
      SIMT.work SIMT.ptPrice 22231 (SIMT.Traversal.instructions ⟨20,282,282,262,72⟩) := by
  decide +kernel

/-- The complete View 25 HDR32 baseline and four projected warp maxima
contradict any tighter common endpoint allowance, even without finishing
all candidate tails. This rules out the equality premise of the saving. -/
theorem endpoint_obstruction (d : ℕ) :
    (2062515 + 12757412 + 1099120112 + 1099120112 ≤ 2211793727 + 4*d → 316606 ≤ d) ∧
    (2189902 + 16548169 + 1099120112 + 1099120112 ≤ 2211793727 + 4*d → 1296142 ≤ d) := by
  omega

/-- The storage savings on View 28 do not justify counting a changed
AT trajectory as a speedup. The first result uses the new AT, the
second keeps the native one. Inputs are the recorded cap flips. -/
theorem at_guard :
    storage (39766-5) 5 60 16 < storage (274136-7) 7 60 16 ∧
    1380 < 207270 ∧ 100*59 > 45*128 ∧ 25977 > 20317 ∧ 20590 > 20317 := by
  decide +kernel

/-- Applying the same projection to single-lane groups can be stronger
than applying it to the original warps. Use the complete baseline sum
of handoffs and attempts, with one allowance d per lane. -/
theorem lane_obstruction (d : ℕ) :
    (44228548910 + 45805269 ≤ 107198464 + 43715691242 + 128*d → 3527067 ≤ d) ∧
    (44387628910 + 46247261 ≤ 107198464 + 43715691242 + 128*d → 4773332 ≤ d) := by
  omega

/-- Check both HDR strides and both additional plain formats on View 25.
Counts in the captures already include one sentinel per level. -/
def fitsPercent (percent old levels rows depth stride descriptor : ℕ) : Prop :=
    100 * storage (rows-depth) depth stride descriptor ≤
      percent * storage (old-levels) levels stride descriptor

theorem fixed_at_storage :
    (∀ (s d : ℕ), (s = 60 ∧ d = 16) ∨ (s = 112 ∧ d = 24) →
      fitsPercent 15 4900 5 714 4 s d ∧
      fitsPercent 99 33844 5 33340 5 s d ∧
      fitsPercent 59 235006 6 138099 10 s d ∧
      fitsPercent 15 274136 7 39766 5 s d) ∧
    fitsPercent 59 235006 6 138099 10 40 12 ∧
    fitsPercent 59 235006 6 138099 10 72 16 := by
  unfold fitsPercent storage
  constructor
  · rintro s d (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> decide +kernel
  · decide +kernel

/-- At (563,538) in the completed View 25 HDR32 comparison one answer
must miss the correct count by at least 49,177,093 updates. Even complete
agreement about the cap on this warp would not remove the discrepancy. -/
theorem view25_conflict (correct : ℕ) :
    49177093 ≤ max (countGap 276449560 correct) (countGap 178095374 correct) := by
  exact incompatible_counts 276449560 178095374 correct

/-- Price the completed fixed-AT grid without a common-endpoint hypothesis.
On the four prior warps the two measured work counts differ by over 90%.
This arithmetic is deliberately separate from the numerical screen. -/
theorem grid_completed :
    let bill (t : SIMT.Traversal) (pt ws : ℕ) :=
      SIMT.work SIMT.ptPrice pt (450*4 + 11*ws + t.instructions)
    10 * bill ⟨40,221026098,221026093,221026068,119⟩ 6600012 1294 <
      bill ⟨24,18535,18535,18520,41⟩ 2211793727 5887 := by
  decide +kernel

/-- Two independent validation warps give opposite preferences. The
conclusion tolerates millions of updates of uncertainty in either MPIR
estimate. The hypotheses are explicit, not conclusions about MPIR. -/
theorem grid_reversal {upper lower : ℕ}
    (a : countGap upper 9611219 ≤ 7877054)
    (b : countGap lower 8859552 ≤ 8343742) :
    countGap 9554971 upper < countGap 25421577 upper ∧
    countGap 9046247 lower < countGap 25733733 lower :=
  ⟨robust_ranking a (by decide +kernel), robust_ranking b (by decide +kernel)⟩

/-- The 512-warp sample uses native AT with a 256-return warm-up.
For each recorded View 14 ledger, at least 40 percent of total work is
saved throughout the price range. F includes *all* non-AT work and
is in the same 1/10,000 units as SIMT.exposed. -/
theorem view14_cycle_margin (fixed atPrice probePrice : ℕ)
    (f : fixed ≤ 15850000*10000) (a : 32 ≤ atPrice) (p : probePrice ≤ 24)
    (s : CycleLedger) (row :
      s = ⟨592218,70083,58388,64,32⟩ ∨ s = ⟨536498,38976,28289,47,29⟩ ∨
      s = ⟨593577,95798,82625,83,32⟩ ∨ s = ⟨537947,72740,60887,64,28⟩) :
    5 * s.after 512 fixed atPrice probePrice ≤ 3 * s.before fixed atPrice := by
  rcases row with rfl | rfl | rfl | rfl <;>
    simp only [CycleLedger.after, CycleLedger.before] <;> omega

/-- At the View 28 witness pitch, the 512-warp native ledgers save at
least 9% (HDR32) and 1% (HDR64) including all comparison and split
charges. The common ceiling on non-AT work is rounded up from both
observations. No statement about absolute elapsed time follows. -/
theorem view28_cycle_margin (fixed atPrice probePrice : ℕ)
    (f : fixed ≤ 873000000*10000) (a : 32 ≤ atPrice) (p : probePrice ≤ 24) :
    let single : CycleLedger := ⟨3172737,296193,153953,498,29⟩
    let double : CycleLedger := ⟨2555064,1290936,1158793,536,23⟩
    100 * single.after 512 fixed atPrice probePrice ≤ 91 * single.before fixed atPrice ∧
    100 * double.after 512 fixed atPrice probePrice ≤ 99 * double.before fixed atPrice := by
  simp only [CycleLedger.after, CycleLedger.before]
  omega

#print axioms view28_cycle_margin

/-- A capped pair, a censored pair, an exact percentage boundary and an
AA4 one-pixel shift exercise the conventions used in the trace reader. -/
theorem accuracy_boundaries :
    pairedCount 101 101 = some 100 ∧ pairedCount 0 0 = none ∧
    boundedPair 100 9 9 9 = none ∧ boundedPair 100 9 8 8 = some 8 ∧
    boundedPair 100 100 100 100 = some 100 ∧ boundedPair 100 9 7 8 = none ∧
    boundedPair 100 9 0 0 = some 0 ∧
    pairedCount 8 9 = none ∧ rankNeeded 99 512 = 507 ∧
    ¬ exceedsPercent 10 110 100 ∧ exceedsPercent 10 111 100 ∧
    withinPixel 4 3 7 ∧ ¬ withinPixel 4 3 8 := by
  unfold exceedsPercent withinPixel
  decide

/-- View 25, first grid setting, discovery panel. Each term is the
increment over a common-endpoint projection for one late warp. The
unaffected warps pay zero increment by guard_charge. The HDR32 debit is
more than four times the HDR64 debit on the supplied trajectories. -/
theorem view25_guarded :
    let extra := fun b c n => guardedRounds b c n - c
    let single := extra 24428763 16828761 5 + extra 10297116 4010133 5 +
      extra 6690001 2552040 1 + extra 11634806 4644814 3 + extra 10199167 873044 2
    let double := extra 24428763 16828761 1
    54638997 + single = 88980058 ∧ 49816556 + double = 57416558 ∧
    4 * double < single ∧ 88980058 < 104788070 := by
  decide +kernel

/-- Conditional on the measured discovery ledgers, the HDR64 grid
(-2,-5,-24,-24) saves over 42% in every price scenario, even allowing
for integer ppm truncation, and improves all six raw count quantiles.
Relative errors are truncated to parts per billion. -/
theorem view25_grid_trade :
    let worst := max 527417 (max 526867 574617)
    worst + 1 ≤ 580000 ∧ 262 < 341 ∧ 47793 < 54993 ∧ 430129 < 618374 ∧
      76052 < 112807 ∧ 10387219 < 11907661 ∧ 52365807 < 75849802 := by
  decide +kernel

/-- The two center warps of the original small table finish in LA.
For a common cap and no late lanes, even the scattered upper price
saves over 86% against the scalar work alone in either the native
ledger (2198240224 rounds) or the ten-period ledger (2182200200).
The per-load price combines sectors per load with exposed miss cost. -/
theorem view25_center_margin (loadPrice dep baseline : ℕ)
    (l : loadPrice ≤ 32 * 2880) (d : dep ≤ 4) (b : 2182200200 ≤ baseline) :
    let t : SIMT.Traversal := ⟨20,219859186,219859184,219859172,57⟩
    let candidate := SIMT.exposed (2*450 + t.instructions + SIMT.ptPrice *
      guardedRounds baseline 0 0) t.loads (t.gates+t.stages) loadPrice 1 dep
    100 * candidate < 14 * (10000 * SIMT.ptPrice * baseline) := by
  simp only [SIMT.exposed, SIMT.Traversal.instructions, SIMT.Traversal.loads,
    SIMT.ptPrice, guardedRounds, ite_true]
  omega

#print axioms view25_center_margin

#print axioms view25_guarded
#print axioms view25_grid_trade

#print axioms jump_components
#print axioms cascade_bound
#print axioms decision_stable
#print axioms rebase_norm_error
#print axioms rebase_stable
#print axioms guard_charge
#print axioms minimum_margin
#print axioms frontier_iff

#print axioms rank_transfer
#print axioms margin_coverage
#print axioms credit_iff

#print axioms accuracy_boundaries
#print axioms pairedCount_iff
#print axioms rank_iff
#print axioms exceedsPercent_iff
#print axioms margin_mono
#print axioms pixel_iff

#print axioms delayed_cycle
#print axioms view14_cycle_margin
#print axioms robust_ranking
#print axioms grid_reversal
#print axioms remap_commit
#print axioms accepted_at
#print axioms skip_at
#print axioms incompatible_counts
#print axioms view25_conflict
#print axioms grid_completed
#print axioms refine_span
#print axioms fine_origin
#print axioms fine_admission
#print axioms accepted_append
#print axioms unchanged_prefix
#print axioms skip_cycle
#print axioms completed_work
#print axioms endpoint_sensitivity
#print axioms fixed_ceiling
#print axioms lane_obstruction
#print axioms fixed_at_storage
#print axioms projected_passes
#print axioms panel_projection
#print axioms endpoint_obstruction
#print axioms at_guard
#print axioms signed_saving
#print axioms relative_bound
#print axioms uniform_saving
#print axioms sector_four
#print axioms five_update_saving
#print axioms five_update_reversal
#print axioms legal_merge
#print axioms solve_iff
#print axioms optimum
#print axioms exchange
#print axioms amortize
#print axioms period_break_even
#print axioms equal_views
#print axioms handoff_bound
#print axioms prefix_bounds
#print axioms ceiling
#print axioms misleading_proxies
#print axioms example_frontier
#print axioms historical
#print axioms one_period_ceiling

end FractalSharkProofs.ReferenceOrbit.LAv3.Construction
