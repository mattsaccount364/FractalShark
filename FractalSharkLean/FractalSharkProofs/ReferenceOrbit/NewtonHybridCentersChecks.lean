module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters
import Mathlib.Tactic.NormNum
meta import FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters

open ReturnMapBall NewtonHybridJump NewtonHybridReplay

-- The disk about -253/256 with radius 1/64 contains the period-two
-- center in its outer half. It cannot certify a period-four center
-- because the divisor-two image includes zero. A zero denominator
-- also fails even when the disk itself passes.
#guard (match scan ⟨64⟩ ⟨⟨-253*2^56,0⟩,0⟩ 6 2 with
  | some (2,w) => passes w 6 && !improves ⟨64⟩ w 6 1 ⟨origin,origin⟩
  | _ => false)
#guard (scan ⟨64⟩ ⟨⟨-253*2^56,0⟩,0⟩ 6 4).isNone
#guard (match scan ⟨64⟩ ⟨⟨-253*2^56,0⟩,0⟩ 8 2 with
  | some (2,w) => !passes w 8
  | _ => false)

-- Specialize to the experiment without reducing the long scans in
-- the kernel. The executable supplies the premises, no root witness.
example (a : PrecisionEstimate.Parameter) (u : Box) (s : Cover)
    (ok : scan ⟨32768⟩ (ReturnMapReplay.encode ⟨32768⟩ a) 16726 35452 = some (35452,s))
    (disk : passes s 16726 = true)
    (newt : improves ⟨32768⟩ s 16726 931 (newton u) = true)
    (hal : improves ⟨32768⟩ s 16726 931 (halley ⟨32768⟩ u) = true) :
    ∃ b, GPU.Period.LeastPeriod b 35452 ∧
      ‖(a.value-proposal ⟨32768⟩ (newton u))-b‖ < 2*weight 17657 ∧
      ‖(a.value-proposal ⟨32768⟩ (halley ⟨32768⟩ u))-b‖ < 2*weight 17657 := by
  obtain ⟨b,period,_,_,_,first,second⟩ := same_center (by decide : 0 < 35452)
    (ReturnMapReplay.encode_ok _ _) ok disk newt hal
  exact ⟨b,period,first,second⟩

#print axioms widen_ok
#print axioms prefix_ok
#print axioms scan_ok
#print axioms band
#print axioms uniform_disk
#print axioms frozen
#print axioms annulus
#print axioms within_ok
#print axioms corrects
#print axioms same_center

end FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters
