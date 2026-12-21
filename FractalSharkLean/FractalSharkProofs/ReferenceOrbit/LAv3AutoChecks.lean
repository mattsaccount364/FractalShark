module

import FractalSharkProofs.ReferenceOrbit.LAv3Auto
import FractalSharkProofs.ReferenceOrbit.LAv3BuildWindow
import FractalSharkProofs.ReferenceOrbit.LAv3Jet
import FractalSharkProofs.ReferenceOrbit.LAv3PairTail
import FractalSharkProofs.ReferenceOrbit.LAv3PairArithmetic
import FractalSharkProofs.ReferenceOrbit.LAv3PairScreen
import FractalSharkProofs.ReferenceOrbit.LAv3PairCost
import FractalSharkProofs.ReferenceOrbit.LAv3Publication
import FractalSharkProofs.ReferenceOrbit.OrbitPublication
import FractalSharkProofs.ReferenceOrbit.LAv3BuilderVariants
import FractalSharkProofs.ReferenceOrbit.LAv3CriticalCost
import FractalSharkProofs.ReferenceOrbit.LAv3TailStream
import FractalSharkProofs.ReferenceOrbit.LAv3PairDispatch
import FractalSharkProofs.ReferenceOrbit.LAv3StreamReplay
import FractalSharkProofs.ReferenceOrbit.LAv3Viewport
import FractalSharkProofs.ReferenceOrbit.LAv3Reuse

/-! Promotion and candidate regression cases. Numerical checks against
captured frames and jump records remain opt-in. -/
namespace FractalSharkProofs.ReferenceOrbit.LAv3

example :
    Auto.resolve 9999 true = .direct ∧
    Auto.resolve 10000 true = .perturbOnly ∧
    Auto.resolve (10^9-1) true = .perturbOnly ∧
    Auto.resolve (10^9) true = .v3 .single false ∧
    Auto.resolve (Auto.deep-1) true = .v3 .single false ∧
    Auto.resolve Auto.deep true = .v3 .single true ∧
    Auto.resolve Auto.deep false = .cpuHDRv2 := by decide +kernel

example :
    Auto.choose Auto.deep true (some (.v2 .pair true)) = .v2 .pair true ∧
    Auto.saved true (some false) Auto.deep = .v3 .double false ∧
    Auto.saved false (some true) 1 = .v3 .single true ∧
    Auto.saved false none Auto.deep = .v3 .single true ∧
    Auto.feature false = none ∧ Auto.feature true = some (.v3 .single true) := by decide +kernel

example :
    Auto.reciprocal false true 1 = none ∧ Auto.reciprocal true false 1 = none ∧
    Auto.reciprocal true true 0 = none ∧ Auto.reciprocal true true (-1) = none ∧
    Auto.load Auto.limit64 = some (2^63-1) ∧ Auto.load (Auto.limit64+1) = some (2^63) ∧
    Auto.renderCount (Auto.limit64+1) = Auto.limit64 ∧
    Auto.load (2^64-2) = some (2^64-1) ∧ Auto.load (2^64-1) = none ∧
    Viewport.bin (1/4) 1 = 4 ∧ Viewport.bin (1/4) (1-1/65536) = 3 := by decide +kernel

private def orbit : Reuse.Base := ⟨7,4096,2880000,32,.pair,true,0⟩
private def table : Reuse.Config := ⟨true,true,⟨-6,-3⟩,8,1/32⟩

example :
    Reuse.route ⟨orbit,table⟩ ⟨orbit,table⟩ = .hit ∧
    Reuse.route ⟨orbit,table⟩ ⟨orbit,{table with smallExponents := false}⟩ = .table ∧
    Reuse.route ⟨orbit,table⟩ ⟨orbit,{table with v3 := false}⟩ = .table ∧
    Reuse.route ⟨orbit,table⟩ ⟨orbit,{table with radius := 1/64}⟩ = .table ∧
    Reuse.route ⟨orbit,table⟩ ⟨{orbit with conversion := .double},table⟩ = .both ∧
    Reuse.route ⟨orbit,table⟩ ⟨{orbit with source := 8},table⟩ = .both := by decide +kernel

example :
    BuildWindow.threshold 2 5 false = -2 ∧ BuildWindow.threshold 2 5 true = -3 ∧
    BuildWindow.accepts ⟨some (-4),some 0⟩ (-4) = true ∧
    BuildWindow.accepts ⟨some (-4),some 0⟩ 0 = false ∧
    PairTail.combine 17 15 = true ∧ PairTail.combine 17 16 = false ∧
    PairTail.combine 0 17 = false ∧ PairTail.after 40 52 24 = 76 ∧
    PairTail.attempts 64 64 64 = 0 ∧ PairTail.attempts 64 23 23 = 1 := by decide +kernel

example :
    (Jet.Mask.mk true false false).cells = 1 ∧ (Jet.Mask.mk true true true).cells = 3 ∧
    Jet.trim 3 (-15) = -14 ∧ Jet.trim 3 15 = 14 ∧ Jet.trim 0 (-15) = -15 := by decide +kernel

#print axioms Auto.literal
#print axioms Auto.cpu
#print axioms Auto.gpu
#print axioms Auto.noGpuV2
#print axioms Auto.explicit
#print axioms Auto.same
#print axioms Auto.embedded_format
#print axioms Auto.location
#print axioms Auto.roundtrip
#print axioms Auto.unsigned_capacity
#print axioms Auto.usable_count
#print axioms Auto.many
#print axioms Auto.boundary
#print axioms Auto.guarded
#print axioms BuildWindow.strict
#print axioms BuildWindow.tighten
#print axioms BuildWindow.record_iff
#print axioms BuildWindow.summary
#print axioms BuildWindow.unchanged
#print axioms BuildWindow.split_build
#print axioms BuildWindow.resume
#print axioms BuildWindow.two_axes
#print axioms BuildWindow.break_even
#print axioms Jet.local_rule
#print axioms Jet.forward
#print axioms Jet.row
#print axioms Jet.value
#print axioms Jet.expansion
#print axioms Jet.omission
#print axioms Jet.trim_bound
#print axioms Jet.payback
#print axioms Jet.partial_row
#print axioms Jet.sparse_payback
#print axioms Jet.prepare_change
#print axioms Jet.sparse_build
#print axioms Jet.sensitivity
#print axioms Jet.row_loss
#print axioms PairTail.stopped
#print axioms PairTail.partition
#print axioms PairTail.preserve
#print axioms PairTail.whole
#print axioms PairTail.attempts_bound
#print axioms PairTail.holes
#print axioms PairTail.disjoint
#print axioms PairTail.saving
#print axioms PairTail.earliest
#print axioms PairTail.break_even
#print axioms PairTail.target

#print axioms PairArithmetic.scale
#print axioms PairArithmetic.replay_products
#print axioms PairArithmetic.zero_sign
#print axioms PairArithmetic.zero_witness
#print axioms PairArithmetic.rescale_error
#print axioms PairArithmetic.boundary
#print axioms PairArithmetic.ignored
#print axioms PairArithmetic.aligned
#print axioms PairArithmetic.sound
#print axioms PairArithmetic.exclusions
#print axioms PairArithmetic.repeated

#print axioms PairScreen.component
#print axioms PairScreen.box
#print axioms PairScreen.window
#print axioms PairScreen.norm_local
#print axioms PairScreen.local_budget
#print axioms PairScreen.margins
#print axioms PairScreen.ordered
#print axioms PairScreen.decisions
#print axioms PairScreen.identical

#print axioms PairCost.screen_price
#print axioms PairCost.screen_wins
#print axioms PairCost.minimum_hits
#print axioms PairCost.beats_other
#print axioms PairCost.robust
#print axioms PairCost.periods
#print axioms PairCost.cycle_wins
#print axioms PairCost.balanced
#print axioms PairCost.crossed
#print axioms PairCost.fewer_rows
#print axioms PairCost.calibration
#print axioms PairCost.transfer
#print axioms PairCost.long_lane
#print axioms PairCost.critical_wins
#print axioms PairCost.handoff
#print axioms Viewport.movement
#print axioms Viewport.identity
#print axioms Viewport.bin_iff
#print axioms Viewport.unstable
#print axioms Viewport.stable
#print axioms Viewport.inversion
#print axioms Reuse.routes
#print axioms Reuse.different_width
#print axioms Reuse.prepare_eq
#print axioms Reuse.sequence_eq
#print axioms Reuse.savings
#print axioms Reuse.peak
#print axioms Reuse.minimum
#print axioms Reuse.too_large

#print axioms Publication.project
#print axioms OrbitPublication.leading_words
#print axioms OrbitPublication.half_grid
#print axioms OrbitPublication.stripes
#print axioms OrbitPublication.suffix
#print axioms OrbitPublication.low_word
#print axioms OrbitPublication.patch
#print axioms OrbitPublication.partial_stores
#print axioms OrbitPublication.ordered
#print axioms OrbitPublication.observed
#print axioms OrbitPublication.exclusive
#print axioms OrbitPublication.nearest_grid
#print axioms OrbitPublication.scaled_grid
#print axioms OrbitPublication.pair_repair
#print axioms OrbitPublication.publication_grid
#print axioms OrbitPublication.pair_window
#print axioms OrbitPublication.device_pair
#print axioms OrbitPublication.pair_witness
#print axioms OrbitPublication.visible_index
#print axioms OrbitPublication.stored_encoding
#print axioms Publication.mask
#print axioms Publication.guarded_exact
#print axioms Publication.missing_bit
#print axioms Publication.strict
#print axioms Publication.closest
#print axioms Publication.encoding
#print axioms Publication.signed
#print axioms Publication.response
#print axioms Publication.composed
#print axioms Publication.gate
#print axioms Publication.consensus

#print axioms BuilderVariants.same
#print axioms BuilderVariants.replay
#print axioms BuilderVariants.sample
#print axioms BuilderVariants.stateful
#print axioms BuilderVariants.once
#print axioms BuilderVariants.transform
#print axioms BuilderVariants.gate
#print axioms BuilderVariants.reads
#print axioms BuilderVariants.amortize

#print axioms CriticalCost.wins
#print axioms CriticalCost.ceiling
#print axioms CriticalCost.amortize
#print axioms CriticalCost.residual
#print axioms CriticalCost.bound
#print axioms CriticalCost.impossible
#print axioms CriticalCost.errorFloor
#print axioms CriticalCost.minimax
#print axioms CriticalCost.overlap

#print axioms TailStream.hasLatest
#print axioms TailStream.initialized
#print axioms TailStream.nextSlot
#print axioms TailStream.gap
#print axioms TailStream.advance
#print axioms TailStream.readIndex
#print axioms TailStream.many
#print axioms TailStream.midpoint
#print axioms TailStream.upper_correct
#print axioms TailStream.searched_span
#print axioms TailStream.lookahead
#print axioms TailStream.uncovered
#print axioms TailStream.finalGap

#print axioms PairDispatch.routes
#print axioms PairDispatch.covered
#print axioms PairDispatch.plainSound
#print axioms PairDispatch.plainReplay
#print axioms PairDispatch.transition
#print axioms PairDispatch.noWrap
#print axioms PairDispatch.headRange
#print axioms PairDispatch.valid
#print axioms PairDispatch.admitted
#print axioms PairDispatch.exponents

#print axioms StreamReplay.branch
#print axioms StreamReplay.terminal
#print axioms StreamReplay.continueLive
#print axioms StreamReplay.same
#print axioms StreamReplay.bounds
#print axioms StreamReplay.pixel

end FractalSharkProofs.ReferenceOrbit.LAv3
