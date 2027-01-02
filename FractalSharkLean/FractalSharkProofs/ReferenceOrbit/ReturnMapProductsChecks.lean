module

import FractalSharkProofs.ReferenceOrbit.ReturnMapProducts

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapProducts

-- For a pair of 2,161,344-bit factors there is room for both extra
-- MPIR limbs. Four digits per limb require a 2^19 transform.
example : 2^18 < 4*(33773+33773) ∧ 4*(33773+33773) ≤ (2:ℕ)^19 := by decide

-- Twenty-bit digits fit in exactly half that transform.
example : digits 20 33773 + digits 20 33773 ≤ (2:ℕ)^18 := by decide

example : transformed 4 16 1 1 65535 65535 = 65535 * 65535 :=
  full_product (by decide) (by decide) (Or.inl rfl) (by decide) (by decide) (by decide)

example : (2^25 * 65535^2 + (2^42 - 1)) / 65536 < (2:ℕ)^42 :=
  (digit_carry (a := 2^25 * 65535^2) (carry := 2^42 - 1) le_rfl (by decide)).2

example : transformed 3 20 1 1 123 321 = 123 * 321 :=
  full_product (by decide) (by decide) (Or.inr ⟨rfl,by decide⟩) (by decide) (by decide) (by decide)

#print axioms allowed
#print axioms packed_width
#print axioms full_product
#print axioms mpir_product
#print axioms split_four
#print axioms group20
#print axioms split_full20
#print axioms split_short20
#print axioms digit_carry
#print axioms digit_carry20
#print axioms normalize
#print axioms merge
#print axioms propagate
#print axioms assignment
#print axioms ballot_owner
#print axioms ballot_tail
#print axioms ballot_segments
#print axioms owner_carry
#print axioms column_identity
#print axioms no_overflow
#print axioms retained_suffix
#print axioms input_window
#print axioms staging
#print axioms butterfly
#print axioms injective

#print axioms pair_unique
#print axioms warp_pair
#print axioms center_pair

end FractalSharkProofs.ReferenceOrbit.ReturnMapProducts
