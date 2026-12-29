module

import FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim

open ReturnMapBall

-- The smaller imaginary component shares the larger shift. The
-- retained signs are separate and a carry cannot enlarge the width.
example : let input : Ball := ⟨⟨-127,63⟩,1⟩
          (trim input 4).mid.x = -120 ∧ (trim input 4).mid.y = 56 ∧ (trim input 4).rad = 17 := by
  decide

example : let input : Ball := ⟨⟨-16,0⟩,4⟩
          (trim input 5).mid.x = -16 ∧ (trim input 5).rad = 4 := by decide

example (w : Ball) : (signed w.mid.x (dropBits w 1024)).natAbs < 2^1024 :=
  (widths w 1024).1

#print axioms fits
#print axioms widths
#print axioms component
#print axioms trim_ok
#print axioms retain_ok
#print axioms row_ok
#print axioms continue_ok

end FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim
