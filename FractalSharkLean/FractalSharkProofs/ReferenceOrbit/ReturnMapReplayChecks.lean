module

import FractalSharkProofs.ReferenceOrbit.ReturnMapReplay
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapReplay

open ReturnMapBall ReturnMapWord

-- Two missing cells are inconclusive even if both centers are the same.
example : agrees ⟨64⟩ origin origin true = false := by decide
example : agrees ⟨64⟩ origin origin false = false := by decide

-- The real and imaginary components have independent binades.
example : words ⟨64⟩ ⟨⟨3*2^64,-5*2^56⟩,2⟩ =
    some (3*2^64,-5*2^56) := by decide

#print axioms agrees_ok
#print axioms copies_ok
#print axioms pattern_ok
#print axioms scan_ok
#print axioms replay_ok
#print axioms encode_ok
#print axioms verified
#print axioms probe_ok

end FractalSharkProofs.ReferenceOrbit.ReturnMapReplay
