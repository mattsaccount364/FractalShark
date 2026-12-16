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

end FractalSharkProofs.ReferenceOrbit.GPU.Research
