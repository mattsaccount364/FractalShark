module

import FractalSharkProofs.ReferenceOrbit.LAv3Promotion

namespace FractalSharkProofs.ReferenceOrbit.LAv3.Promotion

-- Include thresholds on either side of the smallest supported bin.
theorem encoding_edges :
    pack 7 (2^353) = 0 ∧ pack 7 (2^353+1) = 7 ∧
    pack 1 (2^354) = 1 ∧ pack 1 (2^354+1) = 9 ∧
    pack 7 (2^385) = 255 ∧ pack 1 (2^385+1) = 0 ∧
    pack 8 (2^384) = 0 ∧ pack 0 (2^384) = 0 ∧ pack 1 0 = 0 := by
  decide +kernel

theorem native_bytes :
    4185*100 < 2*(4900*60) ∧ 4185*100 < 4900*112 := by decide

#print axioms decoded
#print axioms schedule
#print axioms sibling_event
#print axioms scheduled_trace
#print axioms rounded_gate
#print axioms bin_product
#print axioms exponent
#print axioms encoding_edges

end FractalSharkProofs.ReferenceOrbit.LAv3.Promotion
