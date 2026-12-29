module

import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapChain

-- A real change of center must retain inherited uncertainty even if
-- no samples are issued during the change.
example (x y : Point) (h : Transfer x y) : x.error ≤ y.error :=
  (le_add_of_nonneg_right (norm_nonneg _)).trans h.cover

-- Concrete arithmetic checks on counters only. They do not certify
-- a CUDA trace or assert that every parameter has this coverage.
example :
    2*35452 + 12*70899 + 11*141785 + 9*283577 + 3*567545 + 1134708 =
      (7870825 + 38 : ℕ) := by decide
example :
    (22680804 : ℕ) = 14809941 + 7870825 + 38 ∧
    (14869504 : ℕ) + 7811300 = 22680804 ∧
    (14869504 : ℕ) ≤ 14809941 + 38*(2*1024) := by decide

-- A rejected probe can be arbitrarily late without splicing the two streams.
example (fallback : HybridReturnMap.Producer → Option (List ℂ × ℕ))
    (prefixRows : List ℂ) :
    HybridReturnMap.finish (fun acc word => word :: acc) fallback .direct 0
      (prefixRows.map HybridReturnMap.Event.append ++ [.reject]) [] = fallback .direct :=
  (HybridReturnMap.whole_restart (fun acc word => word :: acc) fallback .direct 0 prefixRows [] []).1

#print axioms Transfer.valid
#print axioms Ordinary.valid
#print axioms Output.publish
#print axioms Jump.certify
#print axioms st_source
#print axioms Source.advance
#print axioms shorten
#print axioms Jump.extend
#print axioms Walk.certified
#print axioms Walk.counts
#print axioms Walk.strict_saving
#print axioms Walk.stopped
#print axioms Walk.after_replay
#print axioms certified_mixed

end FractalSharkProofs.ReferenceOrbit.ReturnMapChain
