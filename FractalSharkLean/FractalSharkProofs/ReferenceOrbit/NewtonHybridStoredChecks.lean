module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridStored
import Mathlib.Tactic.NormNum
meta import FractalSharkProofs.ReferenceOrbit.NewtonHybridStored

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridStored

open ReturnMapBall NewtonHybridJump NewtonHybridReplay

-- A negative component needs Euclidean remainder, and a positive
-- imaginary component can require a finer grid than the real part.
example : gap (-17) 16 = 1 := by decide
example : gap (-8) 16 = 8 := by decide
#guard tight ⟨64⟩ (wire ⟨64⟩ 8 ⟨-32,48⟩) 10 7 4 ⟨-2,3⟩
#guard !tight ⟨64⟩ (wire ⟨64⟩ 8 ⟨-32,48⟩) 10 7 3 ⟨-1,2⟩
#guard !tight ⟨64⟩ (wire ⟨64⟩ 8 ⟨-32,48⟩) 10 7 5 ⟨-4,6⟩
#guard !tight ⟨64⟩ (wire ⟨64⟩ 8 ⟨-32,48⟩) 6 7 4 ⟨-2,3⟩

-- Subtract 1/256 from 1. The proposal at seven bits is a tie
-- and rounds back to 1. Its realized displacement must be rejected.
#guard (let one := identity ⟨64⟩
        let u : Fraction Ball := ⟨wire ⟨64⟩ 8 ⟨1,0⟩,one⟩
        store ⟨64⟩ one u 7 == some ⟨128,0⟩ &&
        !accurate ⟨64⟩ one u 7 1 ⟨128,0⟩ &&
        store ⟨64⟩ one u 8 == some ⟨255,0⟩ &&
        accurate ⟨64⟩ one u 8 40 ⟨255,0⟩)
#guard (store ⟨64⟩ origin ⟨origin,origin⟩ 8).isNone
#guard (store ⟨64⟩ origin ⟨origin,identity ⟨64⟩⟩ 65).isNone

#print axioms stride_ok
#print axioms wire_ok
#print axioms accurate_ok
#print axioms validates_ok
#print axioms gap_le
#print axioms lattice
#print axioms tight_ok
#print axioms resolution
#print axioms stored_jump

end FractalSharkProofs.ReferenceOrbit.NewtonHybridStored
