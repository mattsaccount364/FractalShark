module

import FractalSharkProofs.ReferenceOrbit.GPU.Field
import FractalSharkProofs.ReferenceOrbit.GPU.Packing
import FractalSharkProofs.ReferenceOrbit.GPU.FusedCarry
import FractalSharkProofs.ReferenceOrbit.GPU.Protocol
import FractalSharkProofs.ReferenceOrbit.GPU.Trace
import FractalSharkProofs.ReferenceOrbit.GPU.Raster
import FractalSharkProofs.ReferenceOrbit.GPU.NativeLAv2
import FractalSharkProofs.ReferenceOrbit.GPU.ScalarEscape
import FractalSharkProofs.ReferenceOrbit.GPU.ViewPrecisionWitness
import FractalSharkProofs.ReferenceOrbit.GPU.Refinement
import FractalSharkProofs.ReferenceOrbit.GPU.Transform
import FractalSharkProofs.ReferenceOrbit.GPU.ReplayOrbit
import FractalSharkProofs.ReferenceOrbit.GPU.ShadowComparison
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.GPU

set_option maxRecDepth 2000

-- Each way of reaching the PTX predicate is tested with its actual flags.
example : Montgomery.run 1 1 = Montgomery.inverseRadix ∧
    (Montgomery.addWords (Montgomery.products 1 1)).carry = 0 := by decide +kernel

example :
    let s := Montgomery.addWords (Montgomery.products 0x7fffffff80000000 0x7fffffff80000001)
    s.carry = 0 ∧ Montgomery.prime ≤ s.high ∧ Montgomery.correct s = 0x40000000 := by
  decide +kernel

example :
    let s := Montgomery.addWords (Montgomery.products 0x7fffffff80000001 0xfffffffefffffffe)
    s.carry = 1 ∧ s.high < Montgomery.prime ∧ Montgomery.correct s = 0x180000000 := by
  decide +kernel

-- Offset 31 exercises the high word of a shifted negative B16 coefficient.
example : FusedCarry.pieces (-4294967297) 31 = [-2147483648, -2147483648, 0] := by
  decide +kernel

-- Full cancellation must clear the digits and the final signed carry.
example :
    FusedCarry.carryAll 0 (FusedCarry.fuse 0 [65536, 1] [-131072]) = ([0, 0, 0], 0) := by
  decide +kernel

example : FusedCarry.carryAll 0 [-1, 0] = ([4294967295, 4294967295], -1) := by
  decide +kernel

-- The top-64-bit window of 1 + 2^-70 decodes to one even when the stored
-- and active mantissas both represent the entire number.
example : (2 ^ 70 + 1 : ℕ) / 2 ^ 7 = 2 ^ 63 := by decide +kernel

private def stopAtTwo (n : ℕ) : Trace.Decision :=
  if n = 2 then .nearReturn else .advance

example : Trace.runFrom stopAtTwo 1024 1 = ⟨1, 2, .nearReturn⟩ := by decide +kernel
example : Trace.samples (Trace.runFrom stopAtTwo 1024 1) = [0, 1, 2] := by decide +kernel

example : Trace.runFrom (fun _ => .unsupported) 1 1 = ⟨0, 0, .unsupported⟩ := by
  decide +kernel

private def exactShadow : Trace.ShadowArithmetic ℚ :=
  ⟨(· + ·), (· - ·), (· * ·), abs, id, max, fun a b => decide (a < b),
    fun a b => decide (a > b), 1, 2, 256⟩

-- On the existing c = 3/8 fixture, the threshold is equal at z₁ and
-- strictly larger at z₂, while the exact critical orbit stays positive.
example :
    let first := Trace.shadowStep exactShadow (3/16) (3/8, 0) (1, 0) (3/8, 0) true
    let second := Trace.shadowStep exactShadow (3/16) (33/64, 0) first.2 (3/8, 0) true
    first.1 = .advance ∧ second.1 = .nearReturn := by decide +kernel

example (n : ℕ) : 0 < (orbit ((3/8 : ℝ) : ℂ) (n + 1)).re :=
  Period.positive_real_no_return _ (by norm_num) n

example : Trace.compareEnclosures ⟨1, 2⟩ ⟨3, 4⟩ = some true ∧
    Trace.compareEnclosures ⟨1, 2⟩ ⟨2, 4⟩ = none ∧
    Trace.compareEnclosures ⟨2, 3⟩ ⟨1, 2⟩ = some false := by decide +kernel

#print axioms Montgomery.run_eq
#print axioms Montgomery.host_run_eq
#print axioms Field.prime_prime
#print axioms Field.exact_root_order
#print axioms Field.input_scale_valid
#print axioms Packing.scaled_b16_eq
#print axioms Packing.scaled_wide_eq
#print axioms Packing.packed_width
#print axioms Packing.window64_conversion
#print axioms Transform.convolution_character
#print axioms FusedCarry.multiply_add_exact
#print axioms FusedCarry.carryByte_correct
#print axioms FusedCarry.Transfer.compose_apply
#print axioms FusedCarry.summary_matches_serial
#print axioms Protocol.status_ordered
#print axioms Protocol.payload_ordered
#print axioms Protocol.same_publication
#print axioms Protocol.shared_slot_ordered
#print axioms Protocol.max_capacity_token_witness
#print axioms rendered_prefix
#print axioms agrees_with_st
#print axioms agrees_with_mt3
#print axioms Trace.first_stop
#print axioms Trace.published_at
#print axioms Trace.st_samples_agree
#print axioms Trace.mt3_samples_agree
#print axioms Trace.comparison_sound
#print axioms Raster.outputPrefix_residual
#print axioms Raster.index_injective
#print axioms Raster.stored_count_agrees
#print axioms Raster.viewport_counts
#print axioms NativeLAv2.native_shift
#print axioms NativeLAv2.native_zero_offset_counts
#print axioms NativeLAv2.fma_error
#print axioms NativeLAv2.scalar_rebase_fixture
#print axioms NativeLAv2.scalar_rebase_squares_on_grid
#print axioms NativeLAv2.scalar_narrow_caps
#print axioms NativeLAv2.scalar_only_counts
#print axioms NativeLAv2.strict_guard_agrees
#print axioms NativeLAv2.capped_channel_black
#print axioms ScalarCycle.Witness.reaches_cap
#print axioms ScalarEscape.round_sound
#print axioms ScalarEscape.fused_round_sound
#print axioms ScalarEscape.parameter_exact
#print axioms ScalarEscape.float_caps_without_repeat
#print axioms ScalarEscape.double_escapes
#print axioms ScalarEscape.float_escapes_later
#print axioms ViewPrecisionWitness.view26_cap_escape
#print axioms ViewPrecisionWitness.view26_channel_counts
#print axioms ViewPrecisionWitness.screenPrediction_eq
#print axioms ViewPrecisionWitness.view28_at_shift
#print axioms Period.period_three_center
#print axioms Period.certified_escape
#print axioms Refinement.endpoint_bounds
#print axioms Refinement.endpoint_agrees
#print axioms Refinement.quotient_error
#print axioms Refinement.refinement_floor
#print axioms Refinement.root_in_disk
#print axioms Refinement.period_two_disk

-- Follow the integer and field proofs through the published orbit.
#print axioms Spectral.inverse_scaled
#print axioms Spectral.ntt_multiply_add
#print axioms Layout.scheduled_forward
#print axioms Layout.inversePlan_eq
#print axioms Plan.packed_step
#print axioms ParallelCarry.parallel_finish
#print axioms ParallelOrbit.published_orbit
#print axioms Dispatch.resume
#print axioms Dispatch.render_pixel
#print axioms WholeOrbit.backends
#print axioms WholeOrbit.compressed_pixel
#print axioms WholeOrbit.period_two_full
#print axioms ReplayOrbit.replay_eq
#print axioms ReplayOrbit.reflected_prefix
#print axioms ShadowComparison.extra_sample
#print axioms ShadowComparison.reduced_gt

end FractalSharkProofs.ReferenceOrbit.GPU
