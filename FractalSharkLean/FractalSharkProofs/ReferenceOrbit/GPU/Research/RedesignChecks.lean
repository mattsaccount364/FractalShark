module

import FractalSharkProofs.ReferenceOrbit.GPU.Research.BoundedLift
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.DualRadius
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatShift
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatButterfly
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ShortProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RedesignCost
import FractalSharkProofs.ReferenceOrbit.GPU.Research.StripedProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.SegmentPilot

/-! Small deterministic guards for the normal proof build. The standalone
studies use full View 5 trajectories, native pass traces and timing data. -/
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research

-- 4097 is composite. The top residue squared exercises the inclusive
-- bound. A full turn, a negative product, and a zero need distinct folds.
example :
    FermatButterfly.normalized 12 (4096*4096) = 1 ∧
    FermatButterfly.normalized 12 4096 = 4096 ∧
    FermatButterfly.normalized 12 4097 = 0 ∧
    FermatButterfly.normalized 12 (4096*3) = 4094 := by decide +kernel

example :
    FermatButterfly.five (7:ℤ) (-11) (-3) 5 = (-72,-154,68,136) ∧
    FermatButterfly.pairs 10 = 5120 ∧
    RedesignCost.shortCost 2 3 1 1 = 177 := by decide +kernel

-- A missed truncation cell must remain a miss. Signed floor is
-- required for a negative integer outside the retained grid.
example :
    ShortProduct.decideHigh 5 ⟨-32,-1⟩ = some (-1) ∧
    ShortProduct.decideHigh 5 ⟨-1,0⟩ = none ∧
    ShortProduct.decideHigh 5 (ShortProduct.band 1 3 (-256) 21) = some (-168) ∧
    BoundedLift.recover (-3) 1 8 10 2 = some (-1) ∧
    BoundedLift.recover (-3) 1 2 10 2 = none := by decide +kernel

example :
    (StripedProduct.add ⟨0,0,0⟩ (-1)).lo = 2^32-1 ∧
    (StripedProduct.add ⟨0,0,0⟩ (-1)).mid = 2^32-1 ∧
    (StripedProduct.add ⟨0,0,0⟩ (-1)).high = -1 ∧
    StripedProduct.waves 170 512 2 1361 = 2 := by decide +kernel

-- Zero headroom and no quote are different. Charging a rejected scan
-- must preserve all of the old work in addition to the two attempts.
example :
    CompletionCosts.ceiling 100 100 1 = some 0 ∧
    CompletionCosts.ceiling 100 101 1 = none ∧
    CompletionCosts.ceiling 100 4 0 = none ∧
    CompletionCosts.ceiling 100 6 3 = some 31 ∧
    (CompletionCosts.Attempt.mk 40 30 15 2 4 false).time 8 = 105 ∧
    (CompletionCosts.Attempt.mk 40 30 15 2 4 true).time 8 = 60 := by decide +kernel

example :
    SegmentPilot.lengths 16045 4 3 = 4012 ∧
    SegmentPilot.cost 16045 4 4 1 0 0 = 16048 ∧
    SegmentPilot.cost 16045 4 3 1 2 100 = 12142 := by decide +kernel

#print axioms BoundedLift.first_spec
#print axioms BoundedLift.extremes
#print axioms BoundedLift.exact_iff
#print axioms BoundedLift.unique
#print axioms BoundedLift.signed
#print axioms BoundedLift.boundary
#print axioms CompletionCosts.balance
#print axioms CompletionCosts.breakEven
#print axioms CompletionCosts.fallback
#print axioms CompletionCosts.quoted
#print axioms CompletionCosts.impossible
#print axioms CompletionCosts.meets
#print axioms CompletionCosts.equalWeight
#print axioms CompletionCosts.robust
#print axioms CorrectingScan.cancel
#print axioms CorrectingScan.proposed
#print axioms CorrectingScan.upper_eq
#print axioms CorrectingScan.next_eq
#print axioms CorrectingScan.scan_eq
#print axioms CorrectingScan.sound
#print axioms DualRadius.small_step
#print axioms DualRadius.large_step
#print axioms DualRadius.projections
#print axioms DualRadius.covers
#print axioms DualRadius.independent
#print axioms DualRadius.wide_unique
#print axioms DualRadius.sound
#print axioms DualRadius.agreement

example :
    ScaledDisk.up 3 15 = 16 ∧ ScaledDisk.up 3 14 = 14 ∧ ScaledDisk.up 3 (-15) = -14 ∧
    ScaledDisk.up 0 15 = 15 ∧ ScaledDisk.multiplier 32 32 = 1 ∧
    ScaledDisk.multiplier 32 33 = 2 ∧ ScaledDisk.multiplier 32 64 = 2 ∧
    ScaledDisk.multiplier 32 65 = 4 := by decide +kernel

#print axioms ScaledDisk.enlarged
#print axioms ScaledDisk.ceil_iff
#print axioms ScaledDisk.positive
#print axioms ScaledDisk.compare
#print axioms ScaledDisk.projection
#print axioms ScaledDisk.next
#print axioms ScaledDisk.small_grow
#print axioms ScaledDisk.guard
#print axioms ScaledDisk.inside
#print axioms ScaledDisk.refine_scan
#print axioms ScaledDisk.self
#print axioms ScaledDisk.finish
#print axioms ScaledDisk.gate
#print axioms ScaledDisk.refine_run
#print axioms ScaledDisk.sound
#print axioms ScaledDisk.width
#print axioms ScaledDisk.shifted_product
#print axioms ScaledDisk.savings
#print axioms FermatShift.halves
#print axioms FermatShift.thin
#print axioms FermatShift.dyadic
#print axioms FermatShift.orthogonal
#print axioms FermatShift.turn
#print axioms FermatShift.fold
#print axioms FermatShift.scale_ok
#print axioms FermatShift.modes
#print axioms FermatProduct.basis
#print axioms FermatProduct.read_sum
#print axioms FermatProduct.read_product
#print axioms FermatProduct.multiply
#print axioms FermatProduct.bound
#print axioms FermatProduct.channel_eq
#print axioms FermatProduct.mix_bound
#print axioms FermatProduct.recover_eq
#print axioms FermatProduct.exact_channel
#print axioms FermatButterfly.split_spec
#print axioms FermatButterfly.repeat_spec
#print axioms FermatButterfly.exact_fft
#print axioms FermatButterfly.count
#print axioms FermatButterfly.half_turn
#print axioms FermatButterfly.forward_eq
#print axioms FermatButterfly.backward_eq
#print axioms FermatButterfly.channel_fast
#print axioms FermatButterfly.five_eq
#print axioms FermatButterfly.full
#print axioms FermatButterfly.canonical
#print axioms FermatButterfly.rotate
#print axioms FermatButterfly.child
#print axioms ShortProduct.square
#print axioms ShortProduct.positive
#print axioms ShortProduct.recurrence
#print axioms ShortProduct.enclosure
#print axioms ShortProduct.aligned
#print axioms ShortProduct.fits
#print axioms ShortProduct.add_ok
#print axioms ShortProduct.sub_ok
#print axioms ShortProduct.twice_ok
#print axioms ShortProduct.high_ok
#print axioms ShortProduct.mantissa_ok
#print axioms ShortProduct.orbit_ok
#print axioms ShortProduct.slope_ok
#print axioms ShortProduct.repair
#print axioms ShortProduct.all_steps
#print axioms RedesignCost.short_count
#print axioms RedesignCost.saved_count
#print axioms RedesignCost.replay
#print axioms RedesignCost.input_fit
#print axioms RedesignCost.width_fit
#print axioms RedesignCost.stride_fit
#print axioms RedesignCost.capacity
#print axioms RedesignCost.shift_count
#print axioms RedesignCost.budget_ok
#print axioms RedesignCost.shortCost_eq
#print axioms RedesignCost.amortize
#print axioms StripedProduct.add_eq
#print axioms StripedProduct.safe
#print axioms StripedProduct.headroom
#print axioms StripedProduct.stripe
#print axioms StripedProduct.coverage
#print axioms StripedProduct.transfer
#print axioms ReducedProduct.square_bound
#print axioms ReducedProduct.slope_bound
#print axioms ReducedProduct.read_ok
#print axioms ReducedProduct.same_step
#print axioms ReducedProduct.trajectory
#print axioms ReducedProduct.growth
#print axioms ReducedProduct.headroom
#print axioms ReducedProduct.saving
#print axioms ReducedProduct.wins
#print axioms SegmentPilot.acceptance
#print axioms SegmentPilot.progress
#print axioms SegmentPilot.finish
#print axioms SegmentPilot.endpoint
#print axioms SegmentPilot.emitted
#print axioms SegmentPilot.cover
#print axioms SegmentPilot.entire
#print axioms SegmentPilot.no_gain
#print axioms SegmentPilot.budget
#print axioms SegmentPilot.max_length

end FractalSharkProofs.ReferenceOrbit.GPU.Research
