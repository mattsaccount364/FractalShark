module
import FractalSharkProofs.ReferenceOrbit.LAParallel

namespace FractalSharkProofs.ReferenceOrbit.LAParallel

-- A deliberately order-sensitive payload. Two times the candidate must
-- be strictly smaller. Equality at the child's reference is insufficient,
-- even when its interior lowers the minimum.
private def fixture : Ops Nat Nat :=
  ⟨min, fun m a => decide (2*a < m), fun r x => 10*r + x.payload⟩

private def initial : Span Nat Nat := ⟨0, ⟨7,16,3,1⟩, []⟩
private def suffix : List (Child Nat Nat) :=
  [⟨8,1,4,2⟩, ⟨2,8,2,3⟩, ⟨0,0,1,4⟩]

-- The first deadline forces a cut. The rejected trial's minimum is 1,
-- so the lookahead forces a second seed child even across the next deadline.
example : (scan fixture 3 1 false initial (replay fixture initial).info suffix).map
    (replay fixture) = [⟨⟨16,0,3⟩,1⟩, ⟨⟨1,1,6⟩,23⟩, ⟨⟨0,3,1⟩,4⟩] := by decide +kernel

example : (scan fixture 12 1 false initial (replay fixture initial).info suffix).map
    (replay fixture) = [⟨⟨1,0,9⟩,123⟩, ⟨⟨0,3,1⟩,4⟩] := by decide +kernel

example : writes 9 [[1,2],[],[3]] = [(1,9),(2,10),(3,11)] := by decide +kernel

#print axioms planned_eq_online
#print axioms scan_indexed
#print axioms scatter
#print axioms same_result
end FractalSharkProofs.ReferenceOrbit.LAParallel
