module

import FractalSharkProofs.ReferenceOrbit.LAv3Execute
import FractalSharkProofs.ReferenceOrbit.LAv3PeriodTwo
import FractalSharkProofs.ReferenceOrbit.LAv3Mantissa
import FractalSharkProofs.ReferenceOrbit.LAv3ScreenCost
import FractalSharkProofs.ReferenceOrbit.LAv3ScalarScreen
import FractalSharkProofs.ReferenceOrbit.GPU.ShadowComparison
import FractalSharkProofs.ReferenceOrbit.LAv3NativePipeline
import FractalSharkProofs.ReferenceOrbit.QuadraticEndpoint
import FractalSharkProofs.ReferenceOrbit.QuadraticCost
import FractalSharkProofs.ReferenceOrbit.ReferenceOrbitView
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open FastTail ScalarRebase

-- Nonzero displacement in the last admissible delta bin. A two-bit
-- gap is deliberately left on the original path.
example : Screen (-1/2) (1/16) (-1) := by
  refine ⟨?_,by decide,.inr ⟨-4,?_,by decide⟩⟩ <;>
    norm_num [Bin,LAv2Handoff.chebyshev]

example : ¬ Screen (-1/2) (1/8) (-1) := by
  intro h
  rcases h.2.2 with zero | ⟨e,he,gap⟩
  · norm_num at zero
  · have hi := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
      (show e+1 ≤ -3 by omega)
    have ht := he.2.trans_le hi
    norm_num [LAv2Handoff.chebyshev] at ht

-- Frozen scenario checks, in warp rounds. Hit counts remain conditional
-- on a displacement window. The estimates are not hardware measurements.
example : saves 2697750 1273910 8 64 ∧ saves 62699979 59149006 8 64 ∧
    ¬saves 144 0 8 64 ∧ saves 4000000 2719872 8 12 := by
  unfold saves
  decide +kernel

example : 2697750*8/64+1 = 337219 ∧ 4000000*8/12+1 = 2666667 := by decide +kernel

-- The first component has a frexp mantissa, so its stored exponent 0
-- denotes bin -1. The same field with a reduced mantissa is too large.
open ScalarScreen in
example :
    let z : Pair := ⟨⟨0,126⟩,⟨-120,127⟩⟩
    let d : Pair := ⟨⟨-4,127⟩,⟨-120,127⟩⟩
    accept .binary32 z d 0 2 = true ∧
    accept .binary32 z d 0 1 = false ∧
    accept .binary32 {z with x := ⟨0,127⟩} d 0 2 = false ∧
    accept .binary32 z {d with y := ⟨-120,0⟩} 0 2 = false ∧
    accept .binary32 z {d with x := ⟨0,127⟩} 0 2 = false ∧
    accept .binary64 ⟨⟨0,1022⟩,⟨-120,1023⟩⟩ ⟨⟨-4,1023⟩,⟨-120,1023⟩⟩ 0 2 = true := by
  decide +kernel

-- Freeze the HDR32 break-even prices on the four observed prefixes.
-- These are conditional instruction counts, with no timing hypothesis.
example :
    (36*63106+4*2392)/60524+1 = 38 ∧ (36*1047+4*503)/418+1 = 95 ∧
    (36*65536+4*21)/65510+1 = 37 ∧ (36*65536+4*8567)/56969+1 = 43 := by
  decide +kernel

#print axioms Pipeline.Recipe.generated
#print axioms Pipeline.fuel
#print axioms Pipeline.gpu_count
#print axioms Pipeline.traverse
#print axioms Pipeline.from_reference
#print axioms PeriodTwo.published_pair
#print axioms PeriodTwo.all_updates
#print axioms PeriodTwo.ReturnRow.repeated
#print axioms PeriodTwo.ReturnRow.period_two
#print axioms FastTail.safe
#print axioms FastTail.identical
#print axioms FastTail.unanimous
#print axioms FastTail.target_iff
#print axioms FastTail.uniform
#print axioms FastTail.mixed_iff
#print axioms FastTail.least_gross
#print axioms GPU.ShadowComparison.escape_iff
#print axioms GPU.ShadowComparison.machine_escape
#print axioms GPU.ShadowComparison.split_escape
#print axioms ScalarScreen.range
#print axioms ScalarScreen.accepted
#print axioms ScalarScreen.flushed_sum
#print axioms ScalarScreen.accuracy
#print axioms ScalarScreen.same_tail
#print axioms ScalarScreen.compressed_successor
#print axioms ScalarScreen.compressed_pixel
#print axioms ScalarScreen.generated_pixel
#print axioms Scalar.align_fma
#print axioms Scalar.two_products
#print axioms Scalar.normal_window
#print axioms Scalar.change_scale
#print axioms Scalar.ties
#print axioms Scalar.fused_witness

#print axioms Online.online_eq
#print axioms Online.downstream
#print axioms Online.counter
#print axioms Online.plain_at
#print axioms Online.initialize_eq
#print axioms NativePipeline.detector
#print axioms NativePipeline.strict_change
#print axioms NativePipeline.clipping
#print axioms NativePipeline.address
#print axioms NativePipeline.monotone_origin
#print axioms NativePipeline.actual_gate
#print axioms NativePipeline.actual_domain
#print axioms NativePipeline.rendered
#print axioms QA.identities
#print axioms QA.associative
#print axioms QA.join_associative
#print axioms QA.recurrence
#print axioms QA.direct_merge
#print axioms QA.linear_agreement
#print axioms QA.two_exact
#print axioms QA.derivatives
#print axioms QA.omission
#print axioms QA.homogeneous
#print axioms QA.factored
#print axioms QA.rank_one
#print axioms QA.transformed
#print axioms QA.reduced_decode
#print axioms QA.cancellation
#print axioms QA.period_two
#print axioms QA.neutral
#print axioms QA.parts
#print axioms QA.propagate
#print axioms QA.scaled_step
#print axioms QA.cubic
#print axioms QA.shift_iff
#print axioms QA.tighter
#print axioms QA.all_prefixes
#print axioms QA.origin
#print axioms QA.minibrot
#print axioms QA.misiurewicz
#print axioms QA.repelling
#print axioms QA.parabolic
#print axioms QA.critical_gain
#print axioms QA.three_error
#print axioms QA.reversal
#print axioms QA.trapping
#print axioms QA.unavoidable_floor
#print axioms QA.quadratic_charge
#print axioms QA.break_even
#print axioms QA.safe_selection
#print axioms QA.cache_reversal
#print axioms QA.illustrative_shifts
#print axioms QA.orbit_delta
#print axioms QA.endpoint
#print axioms QA.matching_pixel
#print axioms NativeCost.cycles_iff
#print axioms NativeCost.long_grids
#print axioms NativeCost.short_grids
#print axioms NativeCost.paired_iff
#print axioms NativeCost.view5_limit
#print axioms NativeCost.view14_limit
#print axioms EndpointDisk.zero
#print axioms EndpointDisk.difference
#print axioms EndpointDisk.inverse
#print axioms EndpointDisk.pixels
#print axioms ReferenceOrbitView.address
#print axioms ReferenceOrbitView.conservation
#print axioms ReferenceOrbitView.reorder
#print axioms ReferenceOrbitView.tile_roundtrip
#print axioms ReferenceOrbitView.color
#print axioms ReferenceOrbitView.pixel_local
#print axioms ReferenceOrbitView.unmodified_slot
#print axioms ReferenceOrbitView.activity_window
#print axioms ReferenceOrbitView.late
#print axioms ReferenceOrbitView.restore
#print axioms ReferenceOrbitView.append_hits
#print axioms ReferenceOrbitView.batch_fold
#print axioms ReferenceOrbitView.batch_count
#print axioms ReferenceOrbitView.sparse_tick
#print axioms ReferenceOrbitView.stable_tick
#print axioms ReferenceOrbitView.counter_bound
#print axioms ReferenceOrbitView.coalesce
#print axioms ReferenceOrbitView.stale
#print axioms ReferenceOrbitView.retired
#print axioms ReferenceOrbitView.cancel
#print axioms ReferenceOrbitView.cadence
#print axioms ReferenceOrbitView.schedule_gap
#print axioms ReferenceOrbitView.schedule_bound
#print axioms ReferenceOrbitView.replace_late
#print axioms ReferenceOrbitView.layout_rejected
#print axioms ReferenceOrbitView.shown_history
#print axioms ReferenceOrbitView.recolor_source
#print axioms ReferenceOrbitView.empty_recolor

end FractalSharkProofs.ReferenceOrbit.LAv3
