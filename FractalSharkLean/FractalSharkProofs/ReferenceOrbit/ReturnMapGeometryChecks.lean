module

import FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry

-- The parameter derivative at the period-two center is -1. The nonlinear
-- term at this point has size at most d², including for complex offsets.
example (c : ℂ) (d : ℝ) (close : ‖c-(-1)‖ ≤ d) :
    ‖c-(-1)‖ - d^2 ≤ ‖orbit c 2‖ ∧ ‖orbit c 2‖ ≤ ‖c-(-1)‖ + d^2 := by
  have center : orbit (-1) 2 = 0 := by norm_num [orbit]
  have h := center_band (Trace.exact c 2) le_rfl center close
  have point := And.intro h.1 (h.2.trans (min_le_right _ _))
  norm_num [nonlinear,displacement,exactDerivative,orbit] at point
  simpa [orbit] using point

-- A return need not have period equal to its prefix length.
example (c : ℂ) :
    ‖orbit c (9078127+(283576+1)) - orbit c (283576+1)‖ =
      ‖orbit c 9078127‖^2 * ∏ k ∈ Finset.range 283576,
        ‖orbit c (9078127+(k+1)) + orbit c (k+1)‖ :=
  exact_growth c 9078127 283576

example (u : ℂ) (deep : ‖u‖ ≤ 1/(2:ℝ)^6000) :
    ‖u*u‖ ≤ 1/(2:ℝ)^12000 :=
  return_bits u 6000 deep

#print axioms Trace.exact
#print axioms Trace.restrict
#print axioms near_parameter
#print axioms center_band
#print axioms travel_bound
#print axioms several_returns
#print axioms prefix_identity
#print axioms exact_growth
#print axioms Scanned.disks
#print axioms observed_square
#print axioms growth
#print axioms safe_iff
#print axioms loss_floor
#print axioms enough_room
#print axioms Scanned.visit
#print axioms invariant_returns
#print axioms interior_from_center
#print axioms outside_disk
#print axioms return_bits

end FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry
