module

import FractalSharkProofs.ReferenceOrbit.LAv3Warp
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Warp

theorem straggler :
    let xs := (8,0) :: List.replicate 31 (8,8)
    rounds xs = 8 ∧ tailRounds xs = 8 := by decide +kernel

theorem minority :
    let xs := (16,12) :: List.replicate 31 (4,0)
    170+32 < 226*(rounds xs-tailRounds xs) := by decide +kernel

-- 64 View 5 warps. Keep all modeled work outside PT rounds fixed.
theorem packed_floor (passes : ℕ) (h : 4814148 ≤ 32*passes) :
    68249055 < 71086281 ∧ 71086281 ≤ 100028293 - 278505*226 + passes*226 := by omega

theorem packed_floor64 (passes : ℕ) (h : 4816114 ≤ 32*passes) :
    67559867 < 71100875 ∧ 71100875 ≤ 100125377 - 278931*226 + passes*226 := by omega

#print axioms individual
#print axioms progress
#print axioms route
#print axioms critical
#print axioms uniform
#print axioms profitable
#print axioms packed_floor
#print axioms packed_floor64
end FractalSharkProofs.ReferenceOrbit.LAv3.Warp
