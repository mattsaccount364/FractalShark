module

import FractalSharkProofs.ReferenceOrbit.ReturnMapHierarchy
import FractalSharkProofs.ReferenceOrbit.ReturnMapPassagesChecks
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapHierarchy
open InterpolatedReturnMap ReturnMapGeometry ReturnMapPassages
open scoped Classical

-- Repeated siblings leave a frozen length untouched. A length built
-- from those rows, in contrast, must use the inherited discount.
example : max (max 0 (0+1)) (0+1) = 1 ∧ max 1 (1+1) = 2 := by decide

-- The 64-bit cursor allows 64 slots. A full binary64 charge on each
-- edge still fits easily in a 16-bit accumulator.
example : 64 * 53 < (2:ℕ)^16 := by decide

-- A full GPU batch can follow the first possible long jump
-- trained at order three within this bounded run.
example : (3+2)*22680804 + 1024 = (113405044:ℕ) := by decide

-- Partial jumps and previous shorter jumps cannot both earn credit.
-- Arithmetic accounting only, using the two recorded passage lengths.
example : 2*22680804 - (921653+12372193) = (32067762:ℕ) := by decide

/-- Sufficient conditions for a computed four-node estimate on a
22,680,804-step block. The real observations remain conditional. Their
errors include the stored input, the state at the other endpoint, and
the finite block floor. The transport term is paid again at the target.
A small analytic remainder alone cannot discharge the final gate. -/
theorem view34_computed {c : ℂ} {z : ℕ → ℂ} {ν : ℝ} {n : ℕ} {A m : ℕ → ℝ}
    (table : Passage z ν ((2:ℝ)^(-542466:ℤ)) 22680804 A m)
    (run : Trace c z ν n) (available : 22680804 ≤ n)
    (xs : Finset ℂ) (t : ℂ) (count : xs.card = 4)
    (inputs : ∀ i ∈ xs, ‖i‖ ≤ (2:ℝ)^(-949298:ℤ))
    (target : ‖t‖ ≤ (2:ℝ)^(-949298:ℤ))
    {sample : ℂ → ℂ} {err : ℂ → ℝ} {q truth : ℂ} {rounding inherited : ℝ}
    (observed : ∀ i ∈ xs, ‖sample i-block c i 22680804‖ ≤ err i)
    (computed : ‖q-interpolate xs sample t‖ ≤ rounding)
    (transport : ‖block c t 22680804-truth‖ ≤ inherited) :
    ‖q-truth‖ ≤ rounding + (∑ i ∈ xs, ‖weight xs i t‖ * err i) +
      A 22680804 * ((2:ℝ)^(-542466:ℤ) + 2 * (22680804:ℕ) * ν) /
        (2:ℝ)^(1627320:ℕ) + inherited :=
  measured_endpoint (f := fun u => block c u 22680804) observed computed
    (view34_four_nodes table run available xs t count inputs target) transport

/-- One explicit sufficient test for the separate added-error gate.
Use the actual geometric product, including zero, and require the
measured data and arithmetic charge to leave room for the analytic
term. A failed estimate is never permission to advance. -/
theorem view34_admission {xs : Finset ℂ} {t : ℂ} {D r bill pad limit : ℝ}
    (count : xs.card = 4) (inputs : ∀ i ∈ xs, ‖i‖ ≤ (2:ℝ)^(-949298:ℤ))
    (target : ‖t‖ ≤ (2:ℝ)^(-949298:ℤ)) (nn : 0 ≤ D)
    (outward : bill ≤ r + D * ∏ i ∈ xs, (2*‖t-i‖/(2:ℝ)^(-542466:ℤ)) + pad)
    (room : r + D / (2:ℝ)^(1627320:ℕ) + pad < limit) : bill < limit := by
  refine ReturnMapNodes.candidate_count (b := 406830) (by positivity) ?_
    (by rw [count]) nn outward room
  intro i hi
  have near := (norm_sub_le t i).trans (add_le_add target (inputs i hi))
  refine (mul_le_mul_of_nonneg_right
    (by linarith only [near] : 2*‖t-i‖ ≤ 4*(2:ℝ)^(-949298:ℤ)) (by positivity)).trans ?_
  rw [show (4:ℝ) = 2^(2:ℤ) by norm_num, ← zpow_natCast (2:ℝ) 406830,
    ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  exact zpow_le_zpow_right₀ (by norm_num) (by decide)

/-- Conditional sufficient obstruction at the start of passage six.
The target, disk, variation, and relative separations are assumptions
about a fit, not a formal execution of this orbit. At most two nonzero
nodes leave at most three factors, each at least 2^(-538762),
even if the analytic radius grows by as many as 1024 bits. Three or more force a weight of at least 2^316, against less
than 300 bits available for the uncertainty of the zero observation. -/
theorem view34_next {xs : Finset ℂ} {t exceptional : ℂ} {V B R : ℝ} {err : ℂ → ℝ}
    (zero : (0:ℂ) ∈ xs)
    (far : ∀ j ∈ xs, (2:ℝ)^80 * ‖j‖ ≤ ‖t‖)
    (farther : ∀ j ∈ xs, j ≠ exceptional → (2:ℝ)^120 * ‖j‖ ≤ ‖t‖)
    (pos : 0 < R) (radius : R ≤ (2:ℝ)^(-541440:ℤ))
    (target : (2:ℝ)^(-1080202:ℤ) ≤ ‖t‖)
    (variation : (2:ℝ)^(-4096:ℤ) ≤ V)
    (limit : B ≤ (2:ℝ)^(-1620855:ℤ))
    (base : 0 ≤ err 0) (room : B ≤ (2:ℝ)^300 * err 0) :
    B ≤ V * (∏ j ∈ xs, 2 * ‖t-j‖ / R) ∨
    ∃ x ∈ xs.erase 0, B ≤ ‖weight xs x t‖ * max (err x) (err 0) := by
  have nn : 0 ≤ V := le_trans (by positivity) variation
  have two : (1:ℝ) ≤ 2 := by norm_num
  have nz : (2:ℝ) ≠ 0 := by norm_num
  refine proposal_obstruction (r := (2:ℝ)^(-538762:ℤ)) zero (by norm_num)
    (by norm_num) far farther pos nn base (by positivity) ?_ ?_ ?_ ?_
  · exact zpow_le_one_of_nonpos₀ two (by decide)
  · refine le_trans (mul_le_mul_of_nonneg_left radius (by positivity)) ?_
    rw [← zpow_add₀ nz]
    exact target
  · refine limit.trans (le_trans ?_ (mul_le_mul_of_nonneg_right variation (by positivity)))
    rw [← zpow_natCast ((2:ℝ)^(-538762:ℤ)) 3, ← zpow_mul, ← zpow_add₀ nz]
    exact zpow_le_zpow_right₀ two (by decide)
  · refine room.trans (mul_le_mul_of_nonneg_right ?_ base)
    calc
      (2:ℝ)^300 ≤ 2^(120+(118+78)) := pow_le_pow_right₀ two (by decide)
      _ = 2^120 * ((2^120/4) * (2^80/4)) := by
        rw [pow_add, pow_add]
        norm_num

#print axioms Reserved.fast
#print axioms Reserved.transfer
#print axioms credit_exponent
#print axioms half_credit
#print axioms tight_credit
#print axioms tight_limit
#print axioms Prefix.fast
#print axioms Prefix.weaken
#print axioms Prefix.append
#print axioms Prefix.endpoint
#print axioms Prefix.upper
#print axioms Prefix.promote
#print axioms siblings
#print axioms Snapshot.observation
#print axioms Application.jump
#print axioms Application.accept
#print axioms Application.partial
#print axioms Application.promote
#print axioms Application.continuePrefix
#print axioms Application.complete
#print axioms Application.stopped
#print axioms HierarchicalReference.Fragment.publish
#print axioms HierarchicalReference.end_to_end
#print axioms firstFit_after_rejections
#print axioms preferred_proposal
#print axioms within_prefix
#print axioms disjoint_charge
#print axioms charged_prefix
#print axioms prepared_terms
#print axioms preparation_overlap
#print axioms slot_discount
#print axioms linear_scan
#print axioms sparse_forecast
#print axioms visible_component
#print axioms net_gain
#print axioms measured_endpoint
#print axioms centered_data
#print axioms proposal_room
#print axioms outward_extension
#print axioms prefix_obstruction
#print axioms training_reserve
#print axioms early_weight
#print axioms protected_span
#print axioms view34_computed
#print axioms view34_admission
#print axioms separated_weight
#print axioms proposal_obstruction
#print axioms view34_next

end FractalSharkProofs.ReferenceOrbit.ReturnMapHierarchy
