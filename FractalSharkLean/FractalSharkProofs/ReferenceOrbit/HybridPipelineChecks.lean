module

import FractalSharkProofs.ReferenceOrbit.HybridPipeline
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.HybridPipeline

-- Storage, LA version and counter width are independent.
example (s : OrbitStorage.Mode) (fast wide : Bool) :
    storage (.cpuV2 fast s wide) = s ∧
      layout (.cpuV2 fast s wide) = some (.cpu2,.full) := ⟨rfl,rfl⟩

example (s : OrbitStorage.Mode) (f : LAv3.PairDispatch.Route) :
    storage (.cuda .v3 s f) = s ∧
      layout (.cuda .v3 s f) = some (.cuda3,.full) ∧
      layout (.cuda .full s f) = some (.cuda2,.full) ∧
      layout (.cuda .perturb s f) = some (.cuda2,.perturbOnly) := ⟨rfl,rfl,rfl,rfl⟩

-- An ordinary restart discards the private prefix even when a later
-- speculative delivery would have been valid.
example (choice : HybridReturnMap.Producer) (stop : LoopExit) (rows : List ℂ) :
    HybridReturnMap.finish (fun n (_ : ℂ) => n+1) (fun _ => some (0,stop)) choice stop
      (rows.map HybridReturnMap.Event.append ++ [.reject,.append 0]) 0 = some (0,stop) := by
  rw [HybridReturnMap.private_prefix]
  rfl

#print axioms word_size
#print axioms frame
#print axioms Plane.complete
#print axioms valid_index
#print axioms Plane.evidence
#print axioms Plane.fits
#print axioms Plane.stored
#print axioms Result.full
#print axioms Plane.compare
#print axioms Result.compare
#print axioms restart
#print axioms assembled
#print axioms resets

end FractalSharkProofs.ReferenceOrbit.HybridPipeline
