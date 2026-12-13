module

import FractalSharkProofs.ReferenceOrbit.LAv3Locality

namespace FractalSharkProofs.ReferenceOrbit.LAv3.Locality

-- testcuda.ncu-rep SHA256 dbfff1f095ae303edbc9cd910accc7dffa3fa068690ae5b4dfd36abbdc714017
-- Range 0 action 9. Source intervals start at SASS ordinals 0,295,539,827.
-- The hardware load total and canonical stall counters are independent.
theorem view5 :
    15330941+403799611+43724213663+587520 = 44143931735 ∧
    2880559307+43376567 = 2923935874 ∧
    35828+6360 = 42188 ∧ 917927+216 = 918143 ∧
    193545997*3 = 580637991 ∧
    43724213663/193545997 = 225 ∧ 194076001/2433564 = 79 ∧
    203500986/2249996 = 90 := by decide +kernel

theorem one_step : (80+90)/226+1 = 1 ∧ (2*80+90)/226+1 = 2 := by decide

-- Sum the eight native tiles, original tables, 16 by 2 warp, layout
-- zero. Even refunding all 48 preparation instructions on every warp
-- probe only to scheduled v3 leaves a gap at zero exposed latency.
-- The observed cache misses and dependencies increase that gap.
theorem view5_wait_prices (miss control : ℕ) :
    score 68249055 134177 8632 miss control <
      score (100028293-48*200506) 1565626 1024928 miss control ∧
    score 67559867 327565 8588 miss control <
      score (100125377-48*200316) 2313926 1025610 miss control := by
  unfold score
  constructor <;> omega

#print axioms carry
#print axioms sensitivity
#print axioms promotion
#print axioms threshold
#print axioms packed
#print axioms sector
#print axioms mapping
#print axioms layout
#print axioms view5_wait_prices
end FractalSharkProofs.ReferenceOrbit.LAv3.Locality
