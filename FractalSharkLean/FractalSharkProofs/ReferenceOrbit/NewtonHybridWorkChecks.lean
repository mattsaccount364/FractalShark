module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridWork

example : cells 8 = 28 := by decide

-- Counts include setup and the scalar scan.
example : (examplePlan 16 4).work < (examplePlan 16 4).direct := by
  norm_num [examplePlan, Plan.work, Plan.fixed, Plan.direct, Plan.total, cells]

example : (examplePlan 1 1).direct ≤ (examplePlan 1 1).work := by
  norm_num [examplePlan, Plan.work, Plan.fixed, Plan.direct, Plan.total, cells]

#print axioms Prepared.count
#print axioms Prepared.evaluate
#print axioms cached_iff
#print axioms triangle_count
#print axioms saved_cells
#print axioms full_count
#print axioms break_even
#print axioms scaled
#print axioms strict_order
#print axioms validation_floor
#print axioms example_saving
#print axioms example_order

end FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
