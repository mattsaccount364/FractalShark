module

import FractalSharkProofs.ReferenceOrbit.GPU.Research.DivisionGrid
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ExactCorrection
import FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FinishProtocol
import FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
import FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointCopy
import FractalSharkProofs.ReferenceOrbit.GPU.Research.HeadTiles
import FractalSharkProofs.ReferenceOrbit.GPU.Research.AlignedHigh
import FractalSharkProofs.ReferenceOrbit.GPU.Research.OutputGuard
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CutBudget
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnCost
import FractalSharkProofs.ReferenceOrbit.GPU.Research.WideCarry
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryBill
import FractalSharkProofs.ReferenceOrbit.GPU.Research.GuardWindow
import FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointSpan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.TileStream
import FractalSharkProofs.ReferenceOrbit.GPU.Research.SignedStream
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFinish
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnWarp
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnGap
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnTrial
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnOptions
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnSegments
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnMagnitude
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRepair
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnPrices
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFit
import FractalSharkProofs.ReferenceOrbit.GPU.Research.HostFive
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ServiceCost
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelUpper
import FractalSharkProofs.ReferenceOrbit.GPU.Research.WindowPublication
import FractalSharkProofs.ReferenceOrbit.GPU.Research.SlopeLimit
import FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonResume
import FractalSharkProofs.ReferenceOrbit.GPU.Research.InteractiveNewton
import FractalSharkProofs.ReferenceOrbit.GPU.Research.OrbitAgreement
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelReturn
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CriticalOrder
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnInput

namespace FractalSharkProofs.ReferenceOrbit.GPU.Research

/-! Deterministic boundary cases for the new certification and short-product
models. Keep external fixtures and timing calibration in standalone studies. -/

-- Flooring after subtraction is essential. Rounding a delivered MPIR
-- magnitude toward zero is a separate operation, including for negative x.
example :
    DivisionGrid.component ⟨4⟩ 3 1 3 = -3 ∧
    DivisionGrid.component ⟨4⟩ (-3) (-1) 3 = 2 ∧
    DivisionGrid.trim (-19) 2 = -16 ∧
    (DivisionGrid.correct ⟨4⟩ ⟨1,2⟩ ⟨1,3⟩ ⟨0,0⟩).isNone := by decide +kernel

private def request : FinalAcceptance.Request := ⟨⟨-1,0⟩,1/16,2,16,⟨-1,0⟩⟩

-- The center of the period-two component has a nonzero slope. A bad
-- destination, a repeated period, or a stop at step zero forbids emission.
private def stored (q : FinalAcceptance.Request) (stop bad : Bool) :=
  (StoredCorrection.run q (1/256) ⟨64⟩ 32 16 ⟨-(2^64),0⟩ (2^52) (fun _ => stop)
    (fun x => if bad then ⟨-1+1/256,0⟩ else IntegerScan.pair ⟨64⟩ x)).isSome

set_option maxRecDepth 4096 in
example :
    stored request false false = true ∧ stored request false true = false ∧
    stored request true false = false ∧ stored {request with period := 4} false false = false := by
  decide +kernel

example :
    (FinishProtocol.restore 4 4 0 8 default).1 = 0 ∧
    (FinishProtocol.restore 4 4 1 8 default).1 = 1 ∧
    (FinishProtocol.restore 4 4 8 8 default).1 = 0 ∧
    (FinishProtocol.restore 4 5 1 8 default).1 = 0 ∧
    FinishProtocol.maxFee 100 5 95 = some 0 ∧
    FinishProtocol.maxFee 100 4 95 = none := by decide +kernel

-- The first tie is even. The second rounds across a binade. A limb-
-- aligned exponent retains an extra word on import.
example :
    EndpointCopy.rounded (2^63+2^39) = 2^23 ∧
    EndpointCopy.rounded (2^64-2^39) = 2^24 ∧
    EndpointCopy.drop 256 2 (-64) = 64 ∧
    EndpointCopy.drop 256 2 (-63) = 128 ∧
    EndpointCopy.asMpf 2 ⟨true,2^255+1,-255⟩ = -1 := by decide +kernel

-- Zero, crossing zero and crossing a normalization boundary use distinct
-- paths. Stable negative intervals preserve sign after active projection.
example :
    NativeWord.stable 4 0 ⟨0,0⟩ = some NativeWord.zero ∧
    NativeWord.stable 4 0 ⟨-1,0⟩ = none ∧
    NativeWord.stable 4 0 ⟨31,32⟩ = none ∧
    NativeWord.stable 4 0 ⟨-33,-32⟩ = some ⟨true,8,2⟩ ∧
    NativeWord.top 4 (NativeWord.pack 8 (-10) (-33)) = ⟨true,8,-8⟩ := by decide +kernel

-- A published full-width output may have no room to omit even a
-- single tile. An interior result at the same active width can skip 14.
example :
    (CutBudget.plan 129 129 32 8 .reduced).skip = 14 ∧
    (CutBudget.plan 129 256 32 8 .ordinary).skip = 0 ∧
    (CutBudget.layout false .ordinary 129 129 32 8 8).terms = 31323 ∧
    (CutBudget.layout false .ordinary 129 256 32 8 8).terms = 51483 ∧
    ColumnCost.credit 120 20 220 80 = 100 := by decide +kernel

-- Borrow propagation through two zero words must distinguish -1 from
-- zero even at maximum width. The next pair can absorb a full borrow.
example :
    (WideCarry.transfer (2^20) 0 0).apply (-1) = -1 ∧
    (WideCarry.transfer (2^20) 0 0).apply 0 = 0 ∧
    (WideCarry.summary 8 [(0,0),(1,0)]).apply (-1) = 0 ∧
    (WideCarry.summary 8 [(-1,-1),(0,0)]).apply 0 = -1 ∧
    CarryBill.pairs 131 74 = 134 ∧
    CarryBill.tiers 512 = 0 ∧ CarryBill.tiers 513 = 1 ∧
    CarryBill.tiers (512^2+1) = 2 := by decide +kernel

#print axioms Disk.residual
#print axioms ScaledDisk.witness
#print axioms DivisionGrid.component_eq
#print axioms DivisionGrid.scale
#print axioms DivisionGrid.signed
#print axioms DivisionGrid.loss
#print axioms DivisionGrid.stable
#print axioms ExactCorrection.diagonal
#print axioms ExactCorrection.actual
#print axioms ExactCorrection.pair
#print axioms StoredCorrection.checked
#print axioms StoredCorrection.sound
#print axioms StoredCorrection.agreement
#print axioms FinishProtocol.append
#print axioms FinishProtocol.restart
#print axioms FinishProtocol.resume
#print axioms FinishProtocol.interrupted
#print axioms FinishProtocol.cancel
#print axioms FinishProtocol.misses
#print axioms FinishProtocol.safe
#print axioms FinishProtocol.deadline
#print axioms NativeWord.shift_eq
#print axioms NativeWord.range
#print axioms NativeWord.canon
#print axioms NativeWord.project
#print axioms NativeWord.hdr
#print axioms NativeWord.mono
#print axioms NativeWord.between
#print axioms NativeWord.unique
#print axioms EndpointCopy.cap
#print axioms EndpointCopy.unaligned
#print axioms EndpointCopy.aligned
#print axioms EndpointCopy.cascade
#print axioms EndpointCopy.import_error
#print axioms EndpointCopy.nearest
#print axioms EndpointCopy.binade
#print axioms HeadTiles.carry
#print axioms HeadTiles.fits
#print axioms HeadTiles.triangle
#print axioms HeadTiles.count
#print axioms HeadTiles.incoming
#print axioms AlignedHigh.base_le
#print axioms AlignedHigh.aligned
#print axioms AlignedHigh.value
#print axioms AlignedHigh.lift
#print axioms AlignedHigh.structural
#print axioms AlignedHigh.dependence
#print axioms AlignedHigh.z_bounds
#print axioms AlignedHigh.gauss_bounds
#print axioms AlignedHigh.d_bounds
#print axioms OutputGuard.agrees
#print axioms OutputGuard.joint
#print axioms OutputGuard.repair
#print axioms OutputGuard.projection
#print axioms OutputGuard.equivalent
#print axioms OutputGuard.trace
#print axioms OutputGuard.backfill
#print axioms CutBudget.slack
#print axioms CutBudget.capacity
#print axioms CutBudget.no_triangle
#print axioms CutBudget.capacity_paid
#print axioms CutBudget.margin
#print axioms CutBudget.lost
#print axioms ColumnCost.traffic
#print axioms ColumnCost.provision
#print axioms ColumnCost.plateau
#print axioms ColumnCost.direct
#print axioms ColumnCost.strictly_faster
#print axioms ColumnCost.retained
#print axioms ColumnCost.no_overlap
#print axioms WideCarry.partial_sum
#print axioms WideCarry.gather
#print axioms WideCarry.capacity
#print axioms WideCarry.closed
#print axioms WideCarry.split
#print axioms WideCarry.apply
#print axioms WideCarry.packed
#print axioms WideCarry.scan
#print axioms WideCarry.conservation
#print axioms WideCarry.encodable
#print axioms WideCarry.merge
#print axioms WideCarry.packed_prefix
#print axioms CarryBill.cover
#print axioms CarryBill.depth
#print axioms CarryBill.joins
#print axioms CarryBill.two_pass
#print axioms CarryBill.serial_gain
#print axioms CarryBill.concurrent
#print axioms CarryBill.limit

-- With four retained bits the positive cell is [64,72). A negative
-- lower endpoint moves toward the opposite edge as error is added.
example :
    GuardWindow.clear 32 4 1 64 = true ∧
    GuardWindow.clear 32 4 1 70 = false ∧
    GuardWindow.clear 32 4 1 (-64) = false ∧
    GuardWindow.clear 32 4 1 (-66) = true ∧
    GuardWindow.clear 32 4 3 64 = false ∧
    GuardWindow.clear 0 4 1 64 = false ∧
    GuardWindow.digit 511 7 5 = 31 := by decide +kernel

-- The uncertainty unit is 2^4 for a two-bit, one-diagonal cut.
-- An exact leading power may be certified by a zero-width span.
example :
    (EndpointSpan.mul ⟨2,1,.ordinary⟩ 16 (-13)).units = 0 ∧
    (EndpointSpan.mul ⟨2,1,.ordinary⟩ 15 (-13)).units = 1 ∧
    (EndpointSpan.check 32 4 ⟨2,1,.ordinary⟩ ⟨0,0,0⟩ ⟨0,0⟩).isSome ∧
    (EndpointSpan.check 32 4 ⟨2,1,.ordinary⟩ ⟨0,0,0⟩ ⟨0,1⟩).isNone ∧
    (EndpointSpan.check 32 4 ⟨2,1,.ordinary⟩ ⟨0,0,0⟩ ⟨1024,1⟩).isSome := by
  decide +kernel

#print axioms GuardWindow.cell
#print axioms GuardWindow.extraction
#print axioms GuardWindow.room
#print axioms GuardWindow.accepts
#print axioms EndpointSpan.product
#print axioms EndpointSpan.add
#print axioms EndpointSpan.sub
#print axioms EndpointSpan.double
#print axioms EndpointSpan.square_eq
#print axioms EndpointSpan.slope_eq
#print axioms EndpointSpan.budget
#print axioms EndpointSpan.enclosure
#print axioms EndpointSpan.correct
#print axioms EndpointSpan.emits
#print axioms EndpointSpan.repair

-- The wide column model keeps a negative carry past the high word.
-- The affine shift decomposes -9 as (-2)*8+7 before normalization.
example :
    TileStream.terms 8 131 14 131 = 10441 ∧
    SignedStream.units 1 1 (-7) 5 = 1 ∧
    SignedStream.units 1 1 (2^64) (-1) = 0 ∧
    ColumnFinish.total 1 [-1] = -1 ∧
    ColumnFinish.total 2 [0,-1] = -(2^32) ∧
    ColumnFinish.upper ⟨0,3,-9⟩ = -2 ∧
    ColumnFinish.restore ⟨0,3,-9⟩ (-2) = -9 ∧
    ColumnFinish.guarded 1 0 1 2 8 6 0 (SignedStream.product 1 0 1 (-7) 5) ⟨0,3,-9⟩ =
      some (NativeWord.pack 6 0 (-289)) := by decide +kernel

#print axioms TileStream.high_add
#print axioms TileStream.strip
#print axioms TileStream.expand
#print axioms TileStream.scale
#print axioms TileStream.rectangle
#print axioms TileStream.split
#print axioms TileStream.realizes
#print axioms TileStream.tally
#print axioms TileStream.add
#print axioms TileStream.pad
#print axioms TileStream.digit_bound
#print axioms TileStream.sum_bound
#print axioms TileStream.peak
#print axioms TileStream.zero_right
#print axioms TileStream.zero_tail
#print axioms SignedStream.negative
#print axioms SignedStream.neg_bound
#print axioms SignedStream.absolute
#print axioms SignedStream.radius
#print axioms SignedStream.leaf
#print axioms SignedStream.sum
#print axioms SignedStream.difference
#print axioms SignedStream.doubled
#print axioms ColumnFinish.constant
#print axioms ColumnFinish.alignment
#print axioms ColumnFinish.bias
#print axioms ColumnFinish.fused_eq
#print axioms ColumnFinish.safe
#print axioms ColumnFinish.pairs
#print axioms ColumnFinish.all_safe
#print axioms ColumnFinish.exact_total
#print axioms ColumnFinish.endpoint
#print axioms ColumnFinish.checked
#print axioms ColumnFinish.accepts

#print axioms ColumnScan.slots
#print axioms ColumnScan.identity
#print axioms ColumnScan.merged
#print axioms ColumnScan.adjustment
#print axioms ColumnScan.encoded
#print axioms ColumnScan.overlap
#print axioms ColumnScan.advance
#print axioms ColumnScan.prefix_correct
#print axioms ColumnScan.grouping
#print axioms ColumnScan.constant_prefix
#print axioms ColumnScan.exact_stream
#print axioms ColumnScan.published

#print axioms ColumnWarp.order
#print axioms ColumnWarp.fold
#print axioms ColumnWarp.lane_zero
#print axioms ColumnWarp.limbs
#print axioms ColumnWarp.fits
#print axioms ColumnWarp.Newton.split_lane
#print axioms ColumnWarp.Newton.limbs
#print axioms ColumnWarp.Newton.fits

#print axioms ColumnGap.leading
#print axioms ColumnGap.divide
#print axioms ColumnGap.sign_and_prefix
#print axioms ColumnGap.enough
#print axioms ColumnGap.layout
#print axioms ColumnGap.contracted
#print axioms ColumnGap.cancelled
#print axioms ColumnGap.boundary

#print axioms ColumnTrial.dominates
#print axioms ColumnTrial.crossover
#print axioms ColumnTrial.robust
#print axioms ColumnTrial.savings
#print axioms ColumnTrial.no_gain
#print axioms ColumnTrial.checkpoint
#print axioms ColumnTrial.selected
#print axioms ColumnTrial.schedule
#print axioms ColumnTrial.stop_delta
#print axioms ColumnTrial.chunks
#print axioms ColumnTrial.boundaries
#print axioms ColumnTrial.sync_bill
#print axioms ColumnTrial.render_schedule
#print axioms ColumnTrial.render_boundaries
#print axioms ColumnTrial.paired_column
#print axioms ColumnTrial.earlier
#print axioms ColumnTrial.normalized

#print axioms ColumnRouting.eligible
#print axioms ColumnRouting.price_width
#print axioms ColumnRouting.threshold
#print axioms ColumnRouting.fresh_wins
#print axioms ColumnRouting.reused
#print axioms ColumnRouting.rounding
#print axioms ColumnRouting.dispatch
#print axioms ColumnRouting.square_fits
#print axioms ColumnRouting.final_width
#print axioms ColumnRouting.edges

#print axioms WindowPublication.adjacent
#print axioms WindowPublication.discrepancy
#print axioms WindowPublication.exact_decision
#print axioms WindowPublication.error

#print axioms SlopeLimit.small_error
#print axioms SlopeLimit.linear
#print axioms SlopeLimit.run
#print axioms SlopeLimit.correction
#print axioms SlopeLimit.width
#print axioms SlopeLimit.exhausted

#print axioms ColumnOptions.delta
#print axioms ColumnOptions.recombine
#print axioms ColumnOptions.operand
#print axioms ColumnOptions.product
#print axioms ColumnOptions.masked
#print axioms ColumnOptions.stream
#print axioms ColumnOptions.accumulator
#print axioms ColumnOptions.assemble
#print axioms ColumnOptions.signedHigh
#print axioms ColumnOptions.zeroRepair
#print axioms ColumnOptions.axis
#print axioms ColumnOptions.trajectory

#print axioms ColumnSegments.independent
#print axioms ColumnSegments.rooms
#print axioms ColumnSegments.summary
#print axioms ColumnSegments.cut
#print axioms ColumnSegments.partition
#print axioms ColumnSegments.parallel
#print axioms ColumnSegments.serial
#print axioms ColumnSegments.publish

#print axioms ColumnMagnitude.emitted
#print axioms ColumnMagnitude.first_append
#print axioms ColumnMagnitude.last_append
#print axioms ColumnMagnitude.aggregate
#print axioms ColumnMagnitude.reduce
#print axioms ColumnMagnitude.cut
#print axioms ColumnMagnitude.sign
#print axioms ColumnMagnitude.inverted
#print axioms ColumnMagnitude.negative
#print axioms ColumnMagnitude.inverted_top
#print axioms ColumnMagnitude.height
#print axioms ColumnMagnitude.extent
#print axioms ColumnMagnitude.below
#print axioms ColumnMagnitude.flip
#print axioms ColumnMagnitude.borrow
#print axioms ColumnMagnitude.load_positive
#print axioms ColumnMagnitude.load_negative
#print axioms ColumnMagnitude.window

#print axioms ColumnRepair.empty
#print axioms ColumnRepair.omitted
#print axioms ColumnRepair.exact
#print axioms ColumnRepair.bound
#print axioms ColumnRepair.sum
#print axioms ColumnRepair.stable
#print axioms ColumnRepair.selective
#print axioms ColumnRepair.checkpoint
#print axioms ColumnRepair.history
#print axioms ColumnRepair.width_witness

#print axioms ColumnPrices.diagonal
#print axioms ColumnPrices.room
#print axioms ColumnPrices.square_cost
#print axioms ColumnPrices.price
#print axioms ColumnPrices.uncut
#print axioms ColumnPrices.gauss_price
#print axioms ColumnPrices.required
#print axioms ColumnPrices.share
#print axioms ColumnPrices.visits
#print axioms ColumnPrices.checkpoint
#print axioms ColumnPrices.split_wins
#print axioms ColumnPrices.first_win
#print axioms ColumnPrices.no_cut
#print axioms ColumnPrices.progress
#print axioms ColumnPrices.replay
#print axioms ColumnPrices.partial_wins
#print axioms ColumnPrices.all_repaired
#print axioms ColumnPrices.imbalance
#print axioms ColumnPrices.edges
#print axioms ColumnPrices.removed
#print axioms ColumnPrices.trajectory
#print axioms ColumnPrices.completeTarget
#print axioms ColumnPrices.passBound

#print axioms ColumnFit.leastSquares
#print axioms ColumnFit.band

#print axioms HostFive.signed
#print axioms HostFive.half
#print axioms HostFive.formula
#print axioms HostFive.conventional
#print axioms HostFive.correcting
#print axioms HostFive.sameScan
#print axioms HostFive.away
#print axioms HostFive.positiveLow
#print axioms HostFive.squareFits
#print axioms HostFive.slopeFits
#print axioms HostFive.commonShift
#print axioms HostFive.wins

#print axioms ServiceCost.lastChunk
#print axioms ServiceCost.publication
#print axioms ServiceCost.reconciles
#print axioms ServiceCost.hidden
#print axioms ServiceCost.deferred
#print axioms ServiceCost.observedOnly
#print axioms ServiceCost.coherent
#print axioms ServiceCost.history
#print axioms ServiceCost.exactlyOnce
#print axioms ServiceCost.separated
#print axioms ServiceCost.incumbent
#print axioms ServiceCost.change
#print axioms ServiceCost.division_price
#print axioms ServiceCost.price_fits
#print axioms ServiceCost.width_boundary
#print axioms ServiceCost.host_rounding
#print axioms ServiceCost.effective_window
#print axioms ServiceCost.quote_rounding
#print axioms ServiceCost.transition_cases
#print axioms ServiceCost.objective
#print axioms ServiceCost.viewFive

#print axioms PixelBlocks.magnitude
#print axioms PixelBlocks.sum
#print axioms PixelBlocks.product
#print axioms PixelBlocks.append
#print axioms PixelBlocks.bound
#print axioms PixelBlocks.leaf
#print axioms PixelBlocks.join
#print axioms PixelBlocks.evaluate
#print axioms PixelBlocks.scalar
#print axioms PixelBlocks.rebase
#print axioms PixelBlocks.trim
#print axioms PixelBlocks.sticky
#print axioms PixelBlocks.checked
#print axioms PixelBlocks.firstEscape
#print axioms PixelBlocks.coordinate

#print axioms PixelUpper.upper
#print axioms PixelUpper.least
#print axioms PixelUpper.carry
#print axioms PixelUpper.shifted
#print axioms PixelUpper.normalize
#print axioms PixelUpper.head
#print axioms PixelUpper.multiply
#print axioms PixelUpper.add
#print axioms PixelUpper.order
#print axioms PixelUpper.compare
#print axioms PixelUpper.axis
#print axioms PixelUpper.square
#print axioms PixelUpper.norm
#print axioms PixelUpper.outside

-- Signed operands, an odd column, a middle product and zero padding.
example :
    OrbitAgreement.square [-7,4,-1] 0 = 49 ∧ OrbitAgreement.square [-7,4,-1] 1 = -56 ∧
    OrbitAgreement.square [-7,4,-1] 2 = 30 ∧ OrbitAgreement.square [-7,4,-1] 4 = 1 ∧
    OrbitAgreement.square [-7,4,-1] 5 = 0 ∧ OrbitAgreement.dot [2,-3] [7,5] 1 = -11 := by
  decide +kernel

example :
    let c : NewtonResume.Saved := ⟨2,512,32,.final,2,640,0,true⟩
    NewtonResume.resume c 0 640 = some ⟨32,.final,2⟩ ∧
    NewtonResume.resume c 640 640 = some ⟨32,.final,0⟩ ∧
    NewtonResume.resume {c with slope := 512} 0 640 = some ⟨32,.final,0⟩ ∧
    NewtonResume.resume {c with phase := .main} 0 640 = none ∧
    NewtonResume.resume {c with inner := 3} 0 640 = none ∧
    NewtonResume.resume {c with active := 511} 0 640 = none ∧
    NewtonResume.resume {c with phase := .complete} 0 640 = some ⟨32,.complete,0⟩ ∧
    NewtonResume.derivative 512 256 0 (-(2^31)) = 512 ∧
    NewtonResume.derivative 512 256 0 (-544) = 512 ∧
    NewtonResume.derivative 512 256 0 (-543) = 1 := by decide +kernel

-- Once the transform has passed the first escape, no forward suffix can repair the count.
example : LAv3.Attribution.boundary ⟨52980590,53001545,3150,53004913,53004913⟩
    42786538 = .transform := by decide +kernel

-- Whole and residual shifts, sign, a predecessor crossing bit 31, and
-- the two-word constant in the even column of a pair.
example :
    ColumnInput.capture 0 1 [5,7] = [5,7] ∧
    ColumnInput.capture 32 (-1) [1,3] = [0,-1,-3] ∧
    ColumnInput.capture 63 1 [4294967295,1] = [0,2147483648,4294967295,0] ∧
    ColumnInput.together [-1,-1,4] = [-4294967297,0,4] := by decide +kernel

#print axioms ColumnInput.window
#print axioms ColumnInput.split
#print axioms ColumnInput.shifted
#print axioms ColumnInput.captured
#print axioms ColumnInput.active
#print axioms ColumnInput.separate
#print axioms ColumnInput.together_eq
#print axioms ColumnInput.together_bound
#print axioms ColumnInput.withConstant
#print axioms ColumnInput.finish
#print axioms CriticalOrder.seed
#print axioms CriticalOrder.omitted
#print axioms CriticalOrder.bound
#print axioms CriticalOrder.orders
#print axioms CriticalOrder.scaled
#print axioms CriticalOrder.physical
#print axioms CriticalOrder.field_error
#print axioms CriticalOrder.returns
#print axioms CriticalOrder.output
#print axioms CriticalOrder.inverse
#print axioms CriticalOrder.cell
#print axioms CriticalOrder.past
#print axioms OrbitAgreement.outside
#print axioms OrbitAgreement.interleave
#print axioms OrbitAgreement.lanes
#print axioms OrbitAgreement.positional
#print axioms OrbitAgreement.scale_value
#print axioms OrbitAgreement.scaled
#print axioms OrbitAgreement.convolution_bound
#print axioms OrbitAgreement.direct_bound
#print axioms OrbitAgreement.streams
#print axioms OrbitAgreement.room
#print axioms OrbitAgreement.signed96
#print axioms OrbitAgreement.dot_eq
#print axioms OrbitAgreement.symmetry
#print axioms OrbitAgreement.ordinary
#print axioms OrbitAgreement.symmetric
#print axioms OrbitAgreement.product
#print axioms OrbitAgreement.align_value
#print axioms OrbitAgreement.Carry.exact
#print axioms OrbitAgreement.render
#print axioms OrbitAgreement.newton
#print axioms OrbitAgreement.packed
#print axioms OrbitAgreement.trajectory
#print axioms NewtonPublication.corrections
#print axioms NewtonPublication.contained
#print axioms NewtonPublication.radius_grid
#print axioms NewtonPublication.radius_bounds
#print axioms NewtonPublication.grid_contained
#print axioms NewtonPublication.early
#print axioms NewtonPublication.same_iff
#print axioms NewtonPublication.sound
#print axioms NewtonPublication.recenter
#print axioms NewtonPublication.agree
-- The actual View 31 pass has no periodic snapshot. A 1,903,002
-- iteration pass has three. A resumed suffix counts from its own start.
example :
    InteractiveNewton.snapshots 452276 = 0 ∧
    InteractiveNewton.snapshots 524288 = 0 ∧
    InteractiveNewton.snapshots 524289 = 1 ∧
    InteractiveNewton.snapshots 1903002 = 3 ∧
    InteractiveNewton.snapshots (1903002 - 1114112) = 1 ∧
    NewtonResume.derivative 5010 256 (-4754) 0 = 1196 ∧
    NewtonResume.derivative 49152 256 0 0 = 12232 ∧
    NewtonResume.derivative 43587 256 (-43331) 0 = 10840 := by decide +kernel

#print axioms InteractiveNewton.cadence
#print axioms InteractiveNewton.gpu_cpu
#print axioms InteractiveNewton.periodic_prefix
#print axioms InteractiveNewton.next_cpu_poll
#print axioms InteractiveNewton.restored_jet
#print axioms InteractiveNewton.single_pass
#print axioms InteractiveNewton.out_of_region
#print axioms InteractiveNewton.stopped
#print axioms InteractiveNewton.completed
#print axioms InteractiveNewton.subtraction
#print axioms InteractiveNewton.Correction.conditioned
#print axioms InteractiveNewton.Correction.full_step
#print axioms InteractiveNewton.Correction.rem_succ
#print axioms InteractiveNewton.Correction.encloses
#print axioms InteractiveNewton.Correction.accuracy
#print axioms InteractiveNewton.Probe.predict
#print axioms InteractiveNewton.Probe.local_gate
#print axioms InteractiveNewton.Probe.measured
#print axioms InteractiveNewton.Probe.one_correction
#print axioms InteractiveNewton.Probe.compatible
#print axioms InteractiveNewton.Probe.break_even
#print axioms InteractiveNewton.Probe.five_percent
#print axioms InteractiveNewton.smaller_period
#print axioms InteractiveNewton.origin_jet
#print axioms InteractiveNewton.origin_center
#print axioms InteractiveNewton.origin_halley
#print axioms InteractiveNewton.origin_limit
#print axioms InteractiveNewton.SeedGrid.fits
#print axioms InteractiveNewton.SeedGrid.monotone
#print axioms InteractiveNewton.SeedGrid.minimum
#print axioms NewtonResume.floor
#print axioms NewtonResume.ordinary
#print axioms NewtonResume.safe
#print axioms NewtonResume.tiny
#print axioms NewtonResume.bounds
#print axioms NewtonResume.complete
#print axioms NewtonResume.endpoint
#print axioms NewtonResume.replay
#print axioms NewtonResume.verified
#print axioms PixelReturn.square
#print axioms PixelReturn.propagate
#print axioms PixelReturn.scalar
#print axioms PixelReturn.sound
#print axioms PixelReturn.chain
#print axioms PixelReturn.agree
#print axioms PixelReturn.capped
#print axioms PixelReturn.escaped

end FractalSharkProofs.ReferenceOrbit.GPU.Research
