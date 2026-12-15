module
import FractalSharkProofs.ReferenceOrbit.ResetBounds
meta import FractalSharkProofs.ReferenceOrbit.ResetCycle
meta import FractalSharkProofs.ReferenceOrbit.BalanceSkips

namespace FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
open Balance CycleEvidence

#guard ((List.range 18).filter powers) == [1,2,4,8,16]
#guard same ⟨0,.fp64 0,0,.fp64 0⟩ ⟨0,.fp64 0x8000000000000000,0,.fp64 0⟩ == false
#guard same ⟨0,.fp32 0x7f800000,0,.fp32 0⟩ ⟨0,.fp32 0x7f800000,0,.fp32 0⟩ == false

-- Two rows consume 11 updates. Replacing this by the row count changes
-- the short-row cursor. A missed comparison simply runs both rows.
#guard machine demo Prod.mk 14 true == (3,true) && machine demo Prod.mk (14%2) true == (0,true)
#guard online demo Prod.mk (· == ·) (fun _ _ => false) powers 14 0 0 none true == (3,true)
#guard online demo Prod.mk (· == ·) (fun _ _ => true) powers 1000 0 0 none true ==
  machine demo Prod.mk 1000 true

-- A one-ulp difference can change an inclusive gate. A shared displacement
-- at the wrong stage need not name the same row, even for exact zero.
example : (1:ℚ) < 1+1/2^23 ∧ ¬ (1+1/2^23:ℚ) ≤ 1 := by norm_num
example :
    let z : Raw := ⟨0,.fp32 0,0,.fp32 0⟩
    same z z = true ∧ matchesKey ⟨2,0,z,0⟩ ⟨1,0,z,0⟩ = false := by decide +kernel

example (f k : ℕ) (h : k ∣ f) : f-f%k = f := by
  rw [Nat.mod_eq_zero_of_dvd h,Nat.sub_zero]

#print axioms represented
#print axioms detected
#print axioms online_eq
#print axioms traverse_eq
#print axioms counter
#print axioms weighted
#print axioms positive
#print axioms retime
#print axioms generated
#print axioms traverse_generated
#print axioms Job.handoff_eq
#print axioms Job.execution
#print axioms Job.certified
#print axioms raster
#print axioms published
#print axioms select
#print axioms repeated
#print axioms stable
#print axioms attracting
#print axioms trapped
#print axioms false_interior

end FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
