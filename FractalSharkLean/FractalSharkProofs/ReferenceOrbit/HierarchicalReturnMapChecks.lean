module

import FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap

-- Earlier radii are never replaced by the last block's displacement.
example (st : ℕ → ℂ) (h : ℂ) (a b c : ℝ)
    (seed : ‖h-st 1‖ ≤ a) (first : ‖st 10-st 1‖ ≤ b) (second : ‖st 100-st 10‖ ≤ c) :
    ‖h-st 100‖ ≤ a+b+c :=
  nested_disk (.repeatRow (by decide : 10 < 100)
    (.repeatRow (by decide : 1 < 10) (.record seed) first le_rfl) second le_rfl)

-- A power of two can fail the exact truncation test even when its published
-- value satisfies the one-ULP envelope, using the lower adjacent spacing.
example {e : ℝ} (small : e < (2 : ℝ)^(-24 : ℤ)) :
    Bounded .hdr32 1 e 1 := by
  apply Bounded.finite
  refine ⟨1, 0, ?_, by norm_num, by decide, Or.inl (by decide), ?_⟩
  · have exp : SampleConversion.exponent 1 = 1 :=
      SampleConversion.exponent_of_bin (by norm_num) (by norm_num)
    norm_num [SampleConversion.convert, exp, SampleConversion.extract,
      SampleConversion.finish, SampleConversion.Format.narrows,
      SampleConversion.Format.extractionUnit, SampleConversion.Format.extractionShift,
      SampleConversion.Format.narrowingUnit, SampleConversion.Format.narrowingShift,
      SampleConversion.Format.isHdr, SampleConversion.nearestEven, MPIR.truncate]
  · simpa [digits, SampleConversion.Format.narrows] using small

-- Widths are in bits. A batch row holds two tags followed by two windows.
example (limbs : ℕ) : 2*(limbs+1)*4 = 8+8*limbs := by omega

-- One bit less (or more) than a whole limb boundary must not lower the
-- proposed width below it. Small gains and late stages can clamp to p.
example : Predictor.previewBits 960 1024 1 = 1024 := by decide
example : Predictor.previewBits 960 1024 128 = 1024 := by decide
example : Predictor.previewBits 1024 960 128 = 1024 := by decide
example : Predictor.proposedBits 1024 15 8 = 1024 := by decide
example : Predictor.proposedBits 1024 15 71 = 1024 := by decide
example : Predictor.proposedBits 1024 15 72 = 960 := by decide
example : Predictor.proposedBits 1024 15 73 = 960 := by decide
example : Predictor.proposedBits 1024 15 2048 = 64 := by decide
example : Predictor.excess 1024 15 72 960 = 0 := Predictor.excess_zero (by decide)

#print axioms Predictor.guarded_step
#print axioms Predictor.preview_range
#print axioms Predictor.preview_step
#print axioms Predictor.preview_gain
#print axioms Predictor.excess_nonneg
#print axioms Predictor.excess_zero
#print axioms Predictor.guarded_run
#print axioms mixed_noise
#print axioms cpu_stage
#print axioms gpu_stage
#print axioms checkpoint
#print axioms staged_prefix
#print axioms capture_column
#print axioms clipped_product
#print axioms scalar_factors
#print axioms gauss_product
#print axioms gauss_square
#print axioms scaled_bound
#print axioms size_bound
#print axioms split_product
#print axioms omitted_bound
#print axioms advance_error
#print axioms fit_step
#print axioms variation
#print axioms horner
#print axioms endpoint
#print axioms trained
-- A mismatching endpoint is read at the same logical cursor. The
-- measured 4,538,868-word interior does not require a divisor period.
example : 4538868 - 1 < 13610031 ∧
    4538868 - 1 < 13610031 + 4538868 - 1 ∧
    13610031 + 4538868 < 13610031 + 4538869 ∧
    13610031 + (4538868 - 1) + 1 = 13610031 + 4538868 :=
  prefix_addresses (by decide) (by decide)

#print axioms endpoint_chain
#print axioms shortened_chain
#print axioms prefix_addresses
-- View 28's last block starts after Z882475. A single offer covers
-- the remaining interior but leaves Z898520 to the endpoint check.
example : 1 - 1 + 16043 < 882475 ∧ 882475 + 1 + 16043 < 882475 + 16045 ∧
    882475 + 1 + 16043 ≤ 898520 :=
  Deferred.interior_offer (start := 882475) (p := 16045) (k := 1)
    (limit := 898520) (extra := 16043) (by decide) ⟨by decide, by decide⟩
    (by decide) (by decide)

-- All 55 endpoints, and no unfinished block. Only the 55 endpoint
-- rows are saved, while the driver still publishes all 882475 words.
example {α : Type} (body saved : List α) (h : body.length = 16044) (k : saved.length = 55) :
    (saved.flatMap fun e => body ++ [e]).length = 55 + 882420 := by
  simpa only [List.append_nil, List.length_nil, h, k, Nat.add_zero] using
    Deferred.omitted_rows body saved []

#print axioms Deferred.expand_eq_eager
#print axioms Deferred.omitted_rows
#print axioms Deferred.raw_offset
#print axioms Deferred.interior_offer
#print axioms Deferred.publish_batches
#print axioms shorter_training_work
#print axioms leading_upper
#print axioms prefix_distance
#print axioms prefix_word
#print axioms Issued.bound
#print axioms bounded_retry
#print axioms nested_disk
#print axioms nested_keys
#print axioms Evidence.bounds
#print axioms exact_stream
#print axioms spacing_lower
#print axioms binade_floor
#print axioms checked_word
#print axioms promoted_repeat
#print axioms linear_tile
#print axioms hierarchical_commit
#print axioms hierarchical_stopped

end FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
