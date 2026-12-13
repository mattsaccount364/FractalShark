module

import FractalSharkProofs.ReferenceOrbit.LAv3Memory

namespace FractalSharkProofs.ReferenceOrbit.LAv3.Memory

-- Coalesced, scattered and dependent requests with identical local work.
theorem sectors :
    cost 1 1 1 0 = 17 ∧ cost 1 1 32 0 = 141 ∧ cost 1 1 32 1 = 149 := by decide

-- Four singles cost 40. Two pairs beat one four-way record.
theorem cuts :
    best (fun _ w => if w = 1 then 10 else if w = 2 then 13 else 27) 4 = 26 := by
  decide +kernel

-- These are imported observations, not a proof that the CUDA kernel
-- emits this trace. Test all prices, including free local arithmetic.
theorem view5_prices (l g s d : ℕ) :
    let score := fun a n k b : ℕ => l*a + g*n + s*(k-n) + d*b
    score 6544 7051 97641 294 ≤ score 23072 40690 226117 21556 ∧
    score 6416 6916 98819 291 ≤ score 23029 40725 267633 21578 ∧
    score 6416 6918 98748 292 ≤ score 22265 39147 252106 20667 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  all_goals apply dominance <;> decide

#print axioms dominance
#print axioms view5_prices
#print axioms junction
#print axioms fusion
#print axioms extra_lookup
#print axioms break_even
#print axioms optimal
#print axioms attained
end FractalSharkProofs.ReferenceOrbit.LAv3.Memory
