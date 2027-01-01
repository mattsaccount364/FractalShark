module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridWork

example : cells 8 = 28 ∧ cells 16 = 120 ∧ cells 32 = 496 := by decide
example : cells 16 - cells 8 = 92 ∧ cells 32 - cells 16 = 376 := by decide

-- The derivative table includes the critical entrance. Extending
-- the current diagonal pays only for the new rows.
example : cells 64 = 2016 ∧ cells 128 = 8128 ∧ cells 128 - cells 64 = 6112 := by
  have a := triangle_count 64
  have b := triangle_count 128
  norm_num at a b
  omega

-- Counts include setup and the scalar scan.
example : (examplePlan 16 4).work < (examplePlan 16 4).direct := by
  norm_num [examplePlan, Plan.work, Plan.fixed, Plan.direct, Plan.total, cells]

example : (examplePlan 1 1).direct ≤ (examplePlan 1 1).work := by
  norm_num [examplePlan, Plan.work, Plan.fixed, Plan.direct, Plan.total, cells]

#print axioms Prepared.count
#print axioms Prepared.evaluate
#print axioms cached_iff
#print axioms triangle_count
#print axioms visit_window
#print axioms extend_cells
#print axioms saved_cells
#print axioms full_count
#print axioms break_even
#print axioms scaled
#print axioms strict_order
#print axioms validation_floor
#print axioms example_saving
#print axioms example_order

end FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
