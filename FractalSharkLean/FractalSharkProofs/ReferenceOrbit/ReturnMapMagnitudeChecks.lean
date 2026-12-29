module

import FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude

open ReturnMapBall

-- A true magnitude 5 between 4 and 8, and an unresolved
-- lower boundary after enlarging the input radius by one.
example : bracket ⟨⟨3,4⟩,0⟩ ⟨⟨1024,0⟩,0⟩ (-8) = true := by
  simp only [bracket, show (square ⟨⟨3,4⟩,0⟩).toNat = 5^2 by decide,
    show (square ⟨⟨1024,0⟩,0⟩).toNat = 1024^2 by decide,Nat.sqrt_eq']
  decide
example : bracket ⟨⟨3,4⟩,1⟩ ⟨⟨1024,0⟩,0⟩ (-8) = false := by
  simp only [bracket, show (square ⟨⟨3,4⟩,1⟩).toNat = 5^2 by decide,
    show (square ⟨⟨1024,0⟩,0⟩).toNat = 1024^2 by decide,Nat.sqrt_eq']
  decide

example : (-2249:ℤ) + 5804 = 3555 ∧ (-4497:ℤ) + 5804 = 1307 ∧
    (-6746:ℤ) + 5804 = -942 := by decide

#print axioms difference_ok
#print axioms mid_square
#print axioms bound
#print axioms dyadic
#print axioms bracket_ok
#print axioms relative_ok
#print axioms row_ok
#print axioms locate_ok
#print axioms split
#print axioms lost_bits
#print axioms replay_loss

end FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude
