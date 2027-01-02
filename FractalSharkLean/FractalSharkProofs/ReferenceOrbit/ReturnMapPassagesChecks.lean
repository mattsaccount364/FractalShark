module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapPassages
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapPassages

open ReturnMapGeometry

-- The input consists of bounds from a prefix scan. Neither the raw
-- HDR words nor the integer scan that supplied them are trusted Lean
-- definitions of the orbit. All powers with large exponents stay symbolic.
private theorem noise_budget {a ν : ℝ} (nn : 0 ≤ ν)
    (growth : a ≤ (2:ℝ)^(540184:ℤ)) (small : ν ≤ (2:ℝ)^(-2161332:ℤ)) :
    a * (2 * (22680804:ℕ) * ν) ≤ (2:ℝ)^(-540179:ℤ) := by
  have count : 2 * ((22680804:ℕ):ℝ) ≤ (2:ℝ)^(26:ℤ) := by norm_num
  calc
    _ ≤ 2^(540184:ℤ) * (2^(26:ℤ) * (2:ℝ)^(-2161332:ℤ)) :=
      mul_le_mul growth (mul_le_mul count small nn (by positivity)) (by positivity) (by positivity)
    _ ≤ _ := by
      rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      exact zpow_le_zpow_right₀ (by norm_num) (by decide)

private theorem endpoint_budget {x a ν : ℝ}
    (nn : 0 ≤ ν) (growth : a ≤ (2:ℝ)^(540184:ℤ)) (small : ν ≤ (2:ℝ)^(-2161332:ℤ))
    (first : x ≤ 3 * (2:ℝ)^(-540179:ℤ)) :
    x + a * (2 * (22680804:ℕ) * ν) ≤ (2:ℝ)^(-(540177:ℤ)) := by
  have cost := noise_budget nn growth small
  refine (add_le_add first cost).trans_eq ?_
  rw [show -(540177:ℤ) = 2 + (-540179:ℤ) by decide,
    zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  rw [show (2:ℝ)^(2:ℤ) = 3 + 1 by norm_num, add_mul, one_mul]

private theorem entrances (k : ℕ) (hk : k < 16) :
    ((2:ℝ)^(-depth 540177 540184 k))^2 ≤ (2:ℝ)^(-542466:ℤ) := by
  have bound : 278041 ≤ depth 540177 540184 k := by
    interval_cases k <;> decide
  rw [pow_two, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  exact zpow_le_zpow_right₀ (by norm_num) (by omega)

-- The seventeenth entrance is outside the range certified by this
-- forecast. The actual orbit could return much closer than the bound.
example : depth 540177 540184 15 = 278041 ∧ depth 540177 540184 16 = 15897 := by
  norm_num [depth, min_def]

/-- A sufficient condition for sixteen additional close passages.
The 22,680,804-step length refers to the nearby center, not the full
period of the parameter under test. The condition only covers rows
strictly inside the blocks. -/
theorem view34_interiors {c : ℂ} {z : ℕ → ℂ} {ν : ℝ} {n : ℕ} {A m : ℕ → ℝ}
    (table : Passage z ν ((2:ℝ)^(-542466:ℤ)) 22680804 A m)
    (run : Trace c z ν n) (noise : ν ≤ (2:ℝ)^(-2161332:ℤ))
    (first : ‖z 22680804‖ ≤ 3 * (2:ℝ)^(-540179:ℤ))
    (growth : A 22680804 ≤ (2:ℝ)^(540184:ℤ))
    (k : ℕ) (hk : k < 16) (room : (k+1)*22680804 + 22680804 ≤ n) :
    ∀ j, 1 ≤ j → j < 22680804 →
      ‖z ((k+1)*22680804+j) - z j‖ ≤ m j := by
  exact table.interiors run (endpoint_budget run.nonneg growth noise first) growth entrances k hk room

-- At this horizon a fresh map whose entrances are at least one
-- passage apart can use at most 15 nonzero nodes before a full jump.
example {k : ℕ} (fits : (k+2)*22680804 ≤ 399289978) : k ≤ 15 := by omega

-- Before rounding the squared input, each of the first fourteen
-- entrances lies in the smaller cluster. A stored node needs its own
-- containment check, even if it represents one of these entrances.
theorem view34_squares {c : ℂ} {z : ℕ → ℂ} {ν : ℝ} {n : ℕ} {A m : ℕ → ℝ}
    (table : Passage z ν ((2:ℝ)^(-542466:ℤ)) 22680804 A m)
    (run : Trace c z ν n) (noise : ν ≤ (2:ℝ)^(-2161332:ℤ))
    (first : ‖z 22680804‖ ≤ 3 * (2:ℝ)^(-540179:ℤ))
    (growth : A 22680804 ≤ (2:ℝ)^(540184:ℤ))
    (k : ℕ) (hk : k < 14) (room : (k+1)*22680804 ≤ n) :
    ‖z ((k+1)*22680804) * z ((k+1)*22680804)‖ ≤ (2:ℝ)^(-949298:ℤ) := by
  have actual := table.returns run (endpoint_budget run.nonneg growth noise first)
    growth entrances k (by omega) room
  have bits : 474649 ≤ depth 540177 540184 k := by interval_cases k <;> decide
  rw [norm_mul]
  refine (mul_self_le_mul_self (norm_nonneg _) actual).trans ?_
  rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- A separate exclusion hypothesis makes the possible training starts
exhaustive. For a target at 5p the only nonzero earlier entrances are
then p, 2p, 3p and 4p. The selector tests squared inputs below 2^-542465,
so using a radius of 2^-271232 permits a little more than it requires. -/
theorem view34_starts {c : ℂ} {z : ℕ → ℂ} {ν : ℝ} {n : ℕ} {A m : ℕ → ℝ}
    (table : Passage z ν ((2:ℝ)^(-542466:ℤ)) 22680804 A m)
    (run : Trace c z ν n) (noise : ν ≤ (2:ℝ)^(-2161332:ℤ))
    (first : ‖z 22680804‖ ≤ 3 * (2:ℝ)^(-540179:ℤ))
    (growth : A 22680804 ≤ (2:ℝ)^(540184:ℤ))
    (away : ∀ j, 1 ≤ j → j < 22680804 → (2:ℝ)^(-271232:ℤ) + m j < ‖z j‖)
    {s : ℕ} (available : 5*22680804 ≤ n) (prior : s < 5*22680804)
    (visit : ‖z s * z s‖ ≤ (2:ℝ)^(-542465:ℤ)) : ∃ i < 5, s = i*22680804 := by
  refine visit_grid table.positive ?_ away prior ?_
  · intro i hi
    cases i with
    | zero =>
      intro j lo last
      rw [zero_mul, zero_add, sub_self, norm_zero]
      have aj := table.unit j lo last.le
      have upper := table.fits j lo last
      have plus := run.nonneg
      exact le_trans (mul_nonneg (zero_le_one.trans aj) (by positivity)) upper
    | succ k =>
      exact view34_interiors table run noise first growth k (by omega) (by omega)
  · rw [norm_mul] at visit
    apply le_of_sq_le_sq _ (by positivity)
    rw [pow_two, pow_two, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    exact visit.trans (zpow_le_zpow_right₀ (by norm_num) (by decide))

-- Zero and three distinct nonzero squares. Each factor buys at least
-- 406,830 bits, even if all four distances attain the diameter.
public theorem view34_four_nodes {c : ℂ} {z : ℕ → ℂ} {ν : ℝ} {n : ℕ} {A m : ℕ → ℝ}
    (table : Passage z ν ((2:ℝ)^(-542466:ℤ)) 22680804 A m)
    (run : Trace c z ν n) (available : 22680804 ≤ n)
    (xs : Finset ℂ) (t : ℂ) (count : xs.card = 4)
    (inputs : ∀ i ∈ xs, ‖i‖ ≤ (2:ℝ)^(-949298:ℤ))
    (target : ‖t‖ ≤ (2:ℝ)^(-949298:ℤ)) :
    ‖block c t 22680804 - InterpolatedReturnMap.interpolate xs (fun x => block c x 22680804) t‖ ≤
      A 22680804 * ((2:ℝ)^(-542466:ℤ) + 2 * (22680804:ℕ) * ν) / (2:ℝ)^(1627320:ℕ) := by
  have power : 4 * (2:ℝ)^(-949298:ℤ) * 2^(406830:ℕ) ≤ 2^(-542466:ℤ) := by
    rw [show (4:ℝ) = 2^(2:ℤ) by norm_num, ← zpow_natCast (2:ℝ) 406830,
      ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    exact zpow_le_zpow_right₀ (by norm_num) (by decide)
  have bound := table.cluster run available (by positivity) power inputs
    (Finset.card_pos.mp (by omega)) target
  rw [count] at bound
  exact bound

#print axioms spare_of_reserved
#print axioms Spare.move
#print axioms Spare.publish
#print axioms promote_interior
#print axioms Passage.scan
#print axioms Passage.return_bound
#print axioms depth_step
#print axioms Passage.returns
#print axioms Passage.interiors
#print axioms Passage.nested_centers
#print axioms Passage.cluster
#print axioms Passage.spacing
#print axioms Passage.history_room
#print axioms visit_grid
#print axioms view34_starts
#print axioms view34_interiors
#print axioms view34_squares
#print axioms view34_four_nodes

end FractalSharkProofs.ReferenceOrbit.ReturnMapPassages
