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
