module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridTable
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTable

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridInterpolation

-- U = 1/3 and b = 1 give linear growth even after three divisions.
example : growth 1 (1/3) 4 = 8 := by norm_num [growth]
example : growth 1 1 4 = 80 := by norm_num [growth]

example (t out : Jet) (g : Jet → Jet) (e : Jet → ℝ) (v : ℝ) :
    ¬ Table 1 t [scalar 0,variableAt 0] g e out v := by
  intro w
  have := w.pairwise
  simp [scalar,variableAt] at this

example (g : Jet → Jet) (t : Jet) :
    Table 1 t [scalar 0,variableAt 1] g (fun _ => 0)
      (interpolate [scalar 0,variableAt 1] g t) 0 := by
  apply exact_table (by norm_num)
  simp [scalar,variableAt]

#print axioms Table.pairwise
#print axioms Table.check
#print axioms Table.endpoint
#print axioms exact_table
#print axioms Uniform.budget
#print axioms Uniform.bits

end FractalSharkProofs.ReferenceOrbit.NewtonHybridTable
