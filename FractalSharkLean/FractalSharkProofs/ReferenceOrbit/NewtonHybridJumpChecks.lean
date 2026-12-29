module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
meta import FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridJump

open FeatureEndpoint NewtonHybridJet NewtonHybridReplay ReturnMapBall
open GPU.Research.IntegerScan (G)

-- A fraction centered at 1/2, a vanishing step and a pole.
-- The axiom checks below concern the implication from acceptance.
-- The executable guards exercise the large integer square-root code.
#guard sufficient ⟨64⟩ (newton ⟨identity ⟨64⟩,
    (identity ⟨64⟩).plus (identity ⟨64⟩),origin⟩) 56
#guard !sufficient ⟨64⟩ ⟨origin,identity ⟨64⟩⟩ 1
#guard !sufficient ⟨64⟩ ⟨identity ⟨64⟩,origin⟩ 1

-- Consume a genuine jump and a nonempty tail without assuming either
-- derivative or a bound on the direct result at the jumped endpoint.
example (u : Box) (point : PrecisionEstimate.Parameter)
    (ok : jump ⟨32768⟩ (ReturnMapReplay.encode ⟨32768⟩ point)
      ⟨4820,2238,12000,none⟩ 8860 8865 8865 = some u)
    (safe : sufficient ⟨32768⟩ (newton u) 908 = true) :
    let x := exactJet point.value 35452
    Accurate ⟨32768⟩ (newton u) x.z x.d 908 := by
  have h := jump_ok (ReturnMapReplay.encode_ok _ _) ok
  exact certified (newton_ok h) safe

-- Both mixed-width proposals are certified at the true final index
-- even without the additional, independent center audit.
example (u : Box) (point : PrecisionEstimate.Parameter)
    (ok : jump ⟨32768⟩ (ReturnMapReplay.encode ⟨32768⟩ point)
      ⟨4815,2245,12000,some ⟨1024,256⟩⟩ 8860 8865 8865 = some u)
    (hn : sufficient ⟨32768⟩ (newton u) 931 = true)
    (hh : sufficient ⟨32768⟩ (halley ⟨32768⟩ u) 931 = true) :
    let x := exactJet point.value 35452
    Accurate ⟨32768⟩ (newton u) x.z x.d 931 ∧
      Accurate ⟨32768⟩ (halley ⟨32768⟩ u) (2*x.z*x.d) (2*x.d^2-x.z*x.q) 931 := by
  exact both ok hn hh

#print axioms unit_pos
#print axioms weight_pos
#print axioms ceiling
#print axioms shift_bound
#print axioms magnitude_ok
#print axioms major_ok
#print axioms charge
#print axioms start_ok
#print axioms push_ok
#print axioms train_ok
#print axioms grow_ok
#print axioms enclose_ok
#print axioms scale_ok
#print axioms jump_ok
#print axioms point_ok
#print axioms below_ok
#print axioms certified
#print axioms both

end FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
