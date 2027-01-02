module

import FractalSharkProofs.ReferenceOrbit.HybridPublication
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.HybridPublication

open HybridReturnMap (Producer)

-- Even a nonempty private prefix is unavailable after cancellation.
example (rows : List ℂ) (initial : ℕ) (ordinary : Producer → Option (ℕ × LoopExit)) :
    commit ⟨17,2,.cancelled⟩ rows (fun n _ => n+1) initial ordinary .transform = none := by
  rw [commit_eq]
  rfl

-- The last exposed index is the exit's own index. No endpoint past it.
example (e : LoopExit) : e.entered ∈ Indices e ∧ e.entered+1 ∉ Indices e := by
  simp [member]

-- The constructor from step witnesses and the numerical delivery are
-- transparent to the subsequent proof.
#print axioms fromSteps
#print axioms Publication.numeric

#print axioms member
#print axioms Strict.agree
#print axioms Strict.converted
#print axioms issued
#print axioms walked
#print axioms hierarchical_charge
#print axioms Accepted.cost
#print axioms Accepted.origin
#print axioms Accepted.exit
#print axioms Publication.read
#print axioms Strict.packed
#print axioms commit_eq
#print axioms Strict.builder
#print axioms Publication.complete
#print axioms Publication.period

end FractalSharkProofs.ReferenceOrbit.HybridPublication
