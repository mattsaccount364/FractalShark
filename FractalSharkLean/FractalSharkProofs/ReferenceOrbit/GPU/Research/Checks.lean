module
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryProtocol
import FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowAudit
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState
import FractalSharkProofs.ReferenceOrbit.GPU.Research.MatrixGuard
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.MatrixGuard
import FractalSharkProofs.ReferenceOrbit.GPU.Research.BuilderAccuracy
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.BuilderAccuracy
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.MixedTransform
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Correction
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierBridge
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Published
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FinalAcceptance
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReplayMargin
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowResidual
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Independent
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Certified
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Packing
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ResidueTree
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Recovery
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Architectures
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Witness
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Pipeline
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Traversal
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
import FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.SolverPaths
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PartialTransforms
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PrefixFusion
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan
import FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelWitness
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds
import FractalSharkProofs.ReferenceOrbit.LAv3Locality

import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Search
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Search
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Wide
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Alternatives
import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
meta import FractalSharkProofs.ReferenceOrbit.GPU.Plan
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Model
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Products
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
meta import FractalSharkProofs.ReferenceOrbit.GPU.Research.View

/-! Fast regressions. The longer numerical sweeps are opt-in via
lake env lean --run GpuOrbitStudy.lean from FractalSharkLean. -/
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research

open Schedule

#guard supported == [256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288]
#guard capacity 10000 == some 16384 && capacity (compensate 524288 1) == none
#guard (rounds 128 65,unused 128 65,rounds 79 65,unused 79 65) == (2,2,2,51)
#guard first.polls.sum > 15000000 && second.polls.sum > 15000000
#guard words 10000 0 1 == 20003 && words 10000 0 0 == 20002
#guard rounds View.period 1024 == 16 && View.period % 1024 == 685
#guard need (span 1024 0 16) 0 == 4095 && need (span 1024 1 16) 0 == 4097
#guard Plan.stages 1 (need (span 10000 8 16) 0) == 16
#guard Plan.stages 1 (need (span 10000 8 20) 0) == 15
#guard 32*work false 15 == 15*work false 16 && 32*work true 15 == 15*work true 16
#guard exchange false 16 1 == 524288 && exchange true 16 1 == 1048576
#guard Carry.cell 11 1 8 == some 1 && Carry.cell 8 1 8 == none && Carry.cell 0 1 8 == none
#guard Carry.resolve [0,0] == none
#guard Products.triangle 1 == 1 && Products.triangle 17 == 153
#guard Products.decode (2^20) (Products.packDigits (2^20) 5 (2^89+17)) == 2^89+17

-- Period 2 must pass and period 4 at the same center must fail.
private def checkPeriod (p : ℕ) : Bool :=
  let g : DirectPrecision.ReturnMap.Grid := ⟨64⟩
  let c : PrecisionEstimate.Parameter := ⟨-1,0⟩
  let ρ := 1/(2:ℚ)^20
  match Disk.scan g c ρ p p 0 Disk.initial with
  | none => false
  | some b => Disk.selfTest g b ρ && Disk.accepts g c b ρ (1/2^32) c &&
    !Disk.accepts g c b ρ (1/2^32) ⟨-1+ρ/2,0⟩

#guard checkPeriod 2 && !checkPeriod 4
#guard Dynamics.audit ⟨128⟩ View.center (1/2^64) Disk.initial (Dynamics.experiment 96 96 8 false)
#guard !Dynamics.audit ⟨128⟩ View.center (1/2^64) Disk.initial [⟨0,0⟩]

#print axioms captures
#print axioms wait_identity
#print axioms schedule_break_even
#print axioms Carry.local_or_repair
#print axioms Carry.fused_high
#print axioms Execution.normalized
#print axioms Execution.packed_publish
#print axioms Execution.schedule
#print axioms Execution.phase_cost
#print axioms Execution.pipeline_budget
#print axioms Execution.observations
#print axioms Execution.probe_order
#print axioms Execution.preview
#print axioms Execution.owners
#print axioms Execution.screen
#print axioms Execution.shift48
#print axioms Execution.half
#print axioms Execution.center
#print axioms Wide.exact
#print axioms Wide.window
#print axioms Wide.safe
#print axioms Wide.eligible
#print axioms Wide.stream_bounds
#print axioms Wide.finish20
#print axioms Wide.packing
#print axioms Wide.speed_gate
#print axioms Carry.three_passes
#print axioms Carry.cell_sound
#print axioms Products.repair
#print axioms Products.singleton_tail
#print axioms Products.wide_product
#print axioms Products.product_value_radix
#print axioms Products.crt_lift
#print axioms Products.split_center
#print axioms Schedule.retile
#print axioms Schedule.short_break_even
#print axioms Dynamics.audit_sound
#print axioms Dynamics.shooting
#print axioms Dynamics.split_error
#print axioms Disk.common_root
#print axioms Disk.pair_sound
#print axioms Dynamics.solver_gate

#guard Portfolio.methods.length == 19
#guard (Portfolio.bill .residues true 10000 0).calls > 20000
#guard (Portfolio.bill .wide false 10000 0).butterflies < (Portfolio.bill .classic false 10000 0).butterflies
#guard (Portfolio.bill .wide true 16384 0).special == 1
#guard DoubleFloat.le ⟨1,0⟩ ⟨2,0⟩ && !DoubleFloat.le ⟨1,1/2^25⟩ ⟨1,0⟩
#guard DoubleFloat.rn true (1/2^130) == some 0
#guard DoubleFloat.rn false (1/2^130) == some (1/2^130)
#guard (DoubleFloat.quotient false ⟨1,0⟩ ⟨0,0⟩ 0).isNone
#guard DoubleFloat.square false ⟨1,1/2^25⟩ == some ⟨1,1/2^24⟩

#print axioms Attribution.signed
#print axioms Attribution.derivative
#print axioms Attribution.curvature
#print axioms Attribution.account
#print axioms Attribution.allowance
#print axioms Attribution.independent
#print axioms Attribution.closer_sound
#print axioms Alternatives.residue_orbit
#print axioms Alternatives.residue_derivative
#print axioms Alternatives.scale_residue
#print axioms Alternatives.ambiguous
#print axioms Alternatives.extension
#print axioms Alternatives.lift
#print axioms Alternatives.growth
#print axioms Alternatives.channels
#print axioms Alternatives.carry_counterexample
#print axioms Alternatives.recover_fft
#print axioms Alternatives.fft_budget
#print axioms Alternatives.byte_limit
#print axioms Alternatives.karatsuba
#print axioms Alternatives.repair_free
#print axioms Alternatives.jet
#print axioms Alternatives.halley
#print axioms Alternatives.secant
#print axioms DoubleFloat.convert_bound
#print axioms DoubleFloat.separated
#print axioms DoubleFloat.bailout
#print axioms DoubleFloat.edge_loss
#print axioms DoubleFloat.product_error
#print axioms DoubleFloat.correction
#print axioms DoubleFloat.exponent_rescale
#print axioms Renderer.direct_cpu
#print axioms Renderer.direct_gpu
#print axioms Renderer.directed
#print axioms Renderer.head_guard
#print axioms Renderer.head_counterexample
#print axioms Renderer.perturb
#print axioms Renderer.scaled
#print axioms Renderer.compose
#print axioms Renderer.prepare
#print axioms Renderer.handoff
#print axioms Renderer.inside
#print axioms Renderer.outside
#print axioms Renderer.reset_domain
#print axioms Renderer.trajectory
#print axioms Renderer.sentinel
#print axioms Renderer.fuel
#print axioms Renderer.key
#print axioms Renderer.threshold_flip
#print axioms Portfolio.roof
#print axioms Portfolio.monotone
#print axioms Portfolio.calibrated
#print axioms Portfolio.break_even
#print axioms Portfolio.robust
#print axioms Portfolio.threshold
#print axioms Portfolio.impossible
#print axioms Portfolio.full_trial
#print axioms Portfolio.duplicate
#print axioms Portfolio.linear
#print axioms Portfolio.extension_count
#print axioms Portfolio.rejected_band
#print axioms Portfolio.cliff
#print axioms Portfolio.solve_threshold
#print axioms Portfolio.balanced
#print axioms Portfolio.shoot_break
#print axioms Portfolio.matched

#print axioms Frontier.interval
#print axioms Frontier.control
#print axioms Frontier.collective
#print axioms Frontier.residues_cap
#print axioms Frontier.residues_reject
#print axioms Frontier.repair_budget
#print axioms Frontier.refresh
#print axioms Frontier.lift_grid
#print axioms Frontier.frozen
#print axioms Frontier.pass_dominance
#print axioms Frontier.sign_tails

#print axioms Proposals.predictor
#print axioms Proposals.early_budget
#print axioms Proposals.bound_cost

-- The full solver and hardware sweeps live in StudyStrategies. Keep both
-- accepting and rejecting directed cases in the normal proof build.
#guard Solver.halleyBits 100 300 200 53 0 == 253
#guard Solver.halleyBits 100 300 200 100 8 == 292
#guard Solver.series (1/3) 3 == 13/9
#guard (Portfolio.bill .high true 524288 0).special == 5*(524288*524289/2)
#guard (Portfolio.bill .halley true 10000 0).scratch == 6*65536
#guard Opportunities.high (-12) 2 8 == some (-2)
#guard Opportunities.high 0 1 8 == none
#guard !Opportunities.unambiguous (1/2) (1/2) 0
#guard Opportunities.accumulatorGroups 8256 == 1 && Opportunities.accumulatorGroups 8257 == 2
#guard (Opportunities.Quote.mk 100 4 2 3).limit 3 == some 29
#guard (Opportunities.Quote.mk 100 4 2 3).limit 48 == none
#guard Cooperative.latency [⟨0,false⟩,⟨0,false⟩,⟨0,false⟩] 3 1 == 9
#guard Cooperative.latency [⟨0,false⟩,⟨0,true⟩,⟨0,true⟩] 3 1 == 4
#guard !Solver.valid [⟨4,2,1⟩] id
#guard !Solver.audit [⟨4,2,1⟩] 2 4 [⟨4,2,2⟩]
private def menu : Search.Scenario := {
  initial := 32, goal := 96, loss := 0, period := 3
  scaling := .flat, curvaturePercent := 25, hCap := 32 }
#guard (Search.run menu).toOption.join.any (fun r => r.total == 750)
#guard (Search.run {menu with enableHalley := false}).toOption.join.any (fun r => r.total == 1200)
#guard (Search.run {menu with loss := 1000}).toOption.any Option.isNone

#print axioms MontgomeryVariants.multiplier
#print axioms MontgomeryVariants.high
#print axioms MontgomeryVariants.lower
#print axioms MontgomeryVariants.equivalent
#print axioms MontgomeryVariants.domain
#print axioms MontgomeryVariants.step_spec
#print axioms MontgomeryVariants.two_rounds
#print axioms MontgomeryVariants.price
#print axioms Halley.guarded
#print axioms Halley.cubic_identity
#print axioms Halley.sensitivity
#print axioms Halley.perturb
#print axioms Halley.enclose
#print axioms Halley.mixed
#print axioms Halley.expansion
#print axioms Halley.coefficients
#print axioms Halley.third
#print axioms Halley.return_remainder
#print axioms Halley.inverse
#print axioms Solver.weighted
#print axioms Solver.minimal
#print axioms Solver.allocation
#print axioms Solver.third_precision
#print axioms Solver.finite
#print axioms Solver.flat
#print axioms Solver.tail
#print axioms Solver.threshold
#print axioms Solver.discrete
#print axioms Solver.bound
#print axioms Solver.optimal
#print axioms Solver.path_of_audit
#print axioms Solver.certificate
#print axioms Solver.margin_spec
#print axioms Solver.budgets
#print axioms StepBound.local_step
#print axioms StepBound.equations
#print axioms StepBound.cubic
#print axioms StepBound.curvature
#print axioms StepBound.guard_bits
#print axioms StepBound.ideal_ceiling
#print axioms Geometry.power
#print axioms Geometry.roots
#print axioms Geometry.half_order
#print axioms Geometry.storage
#print axioms Geometry.recover
#print axioms Geometry.intermediate
#print axioms Geometry.cliff
#print axioms Geometry.two_prime
#print axioms Geometry.stage_budget
#print axioms Cooperative.hierarchy
#print axioms Cooperative.stream
#print axioms Cooperative.one
#print axioms Cooperative.unpack
#print axioms Cooperative.serial
#print axioms Cooperative.split_budget
#print axioms Cooperative.poll_bound
#print axioms Cooperative.observed
#print axioms Cooperative.sequential_reject
#print axioms Cooperative.unique
#print axioms Cooperative.disjoint
#print axioms Cooperative.joint
#print axioms Cooperative.split_break
#print axioms Cooperative.sharing
#print axioms Cooperative.clipped_support
#print axioms Cooperative.resources
#print axioms Cooperative.owners
#print axioms Cooperative.distinct_groups
#print axioms Cooperative.warp_order
#print axioms Cooperative.unpack_status
#print axioms CarryProtocol.next_batch
#print axioms CarryProtocol.token_match
#print axioms CarryProtocol.layout
#print axioms CarryProtocol.invariant
#print axioms CarryProtocol.reachable
#print axioms CarryProtocol.reuse
#print axioms CarryProtocol.authorized
#print axioms CarryProtocol.terminal
#print axioms CarryProtocol.advance_requires_read
#print axioms CarryProtocol.payload_order
#print axioms CarryProtocol.schedules
#print axioms CarryProtocol.weakened
#print axioms CarryProtocol.stale
#print axioms CarryProtocol.group
#print axioms CarryProtocol.cross_round
#print axioms CarryProtocol.disjoint
#print axioms CarryProtocol.uniform
#print axioms CarryProtocol.independent
#print axioms CarryProtocol.need_input

example :
    ((List.range 32).filter fun i =>
      Cooperative.splitOwner i != Cooperative.adjacentOwner i).length = 30 := by decide +kernel
#print axioms Opportunities.high_repair
#print axioms Opportunities.tail_bound
#print axioms Opportunities.trace_safe
#print axioms Opportunities.omitted
#print axioms Opportunities.combine
#print axioms Opportunities.exact_triangle
#print axioms Opportunities.at_edge
#print axioms Opportunities.accept_fft
#print axioms Opportunities.widen
#print axioms Opportunities.mma_limit
#print axioms Opportunities.pipeline
#print axioms Opportunities.cap
#print axioms Opportunities.robust_cap
#print axioms Opportunities.early
#print axioms Opportunities.equal_weight

-- Both sides of every B20 boundary and an independent prepared minimum.
#guard Schedule.supported.all fun s =>
  let edge := 5*s/8
  (Dispatch.trial edge (2*s) == decide (512 < s ∧ s ≤ 262144)) &&
  !Dispatch.trial (edge+1) (2*s) && !Dispatch.trial edge (4*s)
#guard Dispatch.chosen 2 1 == 4 && Dispatch.chosen 1 1 == 3
#guard Dispatch.cell 8 4 (-44) 2 == some (-5) && Dispatch.cell 8 4 (-40) 1 == none
#guard Dispatch.cell 8 4 63 1 == none && Dispatch.cell 8 4 0 0 == some 0
#print axioms Dispatch.only_minimum
#print axioms Dispatch.admissible_iff
#print axioms Dispatch.band
#print axioms Dispatch.lift
#print axioms Dispatch.waves
#print axioms Dispatch.reverse_iff
#print axioms Dispatch.optimum
#print axioms Dispatch.cache_tie
#print axioms Dispatch.shape
#print axioms Dispatch.tile_budget
#print axioms Dispatch.normalized
#print axioms Dispatch.trajectory
#print axioms Dispatch.repair_limit
#print axioms Evidence.spread
#print axioms Evidence.within_budget
#print axioms Evidence.batch
#print axioms Evidence.five
#print axioms Evidence.early
#print axioms Evidence.split
#print axioms Evidence.fanIn
#print axioms Evidence.span_bound
#print axioms Evidence.redundant
#print axioms Evidence.spectral
#print axioms Evidence.recover_many
#print axioms Evidence.unfold_tail
#print axioms Evidence.raster
#print axioms Evidence.live_warps
#print axioms Evidence.live_sum
#guard Evidence.screen 4 5 1 0 == none && Evidence.screen 5 5 0 0 == some false
#guard Evidence.screen 1 5 1 1 == some true && Evidence.screen 4 5 0 1 == none
#print axioms Evidence.screen_exact
#print axioms Evidence.transform
#print axioms Evidence.composed
#print axioms Evidence.regroup
#print axioms Evidence.amortize

#print axioms Independent.curvature
#print axioms Independent.resume
#print axioms Independent.anchored
#print axioms Independent.center
#print axioms Independent.rows
#print axioms Independent.disjoint
#print axioms Independent.terminal
#print axioms Independent.profitable
#print axioms Independent.assembly
#print axioms Independent.viewFive
#print axioms Certified.clipBounds
#print axioms Certified.guardAddition
#print axioms Certified.lostCarry
#print axioms Certified.scaled
#print axioms Certified.numerator
#print axioms Certified.secantNumerator
#print axioms Certified.simulation
#print axioms Certified.verified
#print axioms Certified.samePrefix
#print axioms Certified.reject
#print axioms Certified.resume

#guard Control.first 8192 == 4000 && Control.finalWidth 8192 == 8320
#guard Control.next 8192 4000 (-2821) (some (-1477)) false == 5672
#guard Control.next 8192 4000 (-1477) (some (-1477)) false == 8192
#guard !Control.early 8192 4256 (-4256) false false
#guard Control.early 8192 4256 (-4257) false false
#guard !Control.early 8192 4256 (-4257) false true
#guard Production.candidate 16384 == some 24 && Production.candidate 32768 == some 23
#guard (Production.unsignedPlan {storage := 16384, limbs := 11892, gap := 75}).map (·.width) == some 16
#guard (Production.current {storage := 16384, limbs := 11892, gap := 75}).map (·.width) == some 25
#guard (Production.current {storage := 16384, limbs := 12798, gap := 0}).map (·.width) == some 25
#guard (Production.current {storage := 16384, limbs := 12798, gap := 1}).map (·.width) == some 16
#guard (Production.current {storage := 16384, limbs := 12799, gap := 0}).map (·.width) == some 16
#print axioms RenderPacking.centered
#print axioms RenderPacking.window
#print axioms RenderPacking.capacity
#print axioms RenderPacking.preservesSupport
#print axioms RenderPacking.fallback
#print axioms RenderPacking.unmodified
#print axioms RenderPacking.bypass
#print axioms RenderPacking.unchanged
#print axioms RenderPacking.wideMinimum
#print axioms RenderPacking.issued
#print axioms MatrixGuard.cutoff
#print axioms MatrixGuard.transition
#print axioms MatrixGuard.allWide
#print axioms MatrixGuard.restored
#print axioms RenderPacking.previousIssued
#print axioms RenderPacking.admittedFrame
#print axioms MatrixGuard.ordinaryFrame
#print axioms MatrixGuard.rerouted
#print axioms MatrixGuard.reversal
#print axioms MatrixGuard.budget

#guard (Production.unguarded {storage := 1024,limbs := 750,gap := 0}).map (·.stage) == some 11
#guard (Production.current {storage := 1024,limbs := 750,gap := 0}).map (·.stage) == some 12
#guard (Production.current {storage := 1024,limbs := 750,gap := 0,valid := (· == 11)}).isNone
#guard (Production.current {storage := 512,limbs := 400,gap := 0}).map (·.stage) == some 11
#guard (Production.current {storage := 2048,limbs := 1500,gap := 0}).map (·.width) == some 25
#print axioms RenderPacking.admitted
#print axioms RenderPacking.execute
#print axioms RenderPacking.selectedFrame
#print axioms BuilderAccuracy.fromBuild
#print axioms BuilderAccuracy.native
#print axioms BuilderAccuracy.paired
#print axioms BuilderAccuracy.count
#print axioms BuilderAccuracy.capped
#print axioms BuilderAccuracy.corrected
#print axioms BuilderAccuracy.fullCap
#print axioms BuilderAccuracy.firstEscape
#print axioms RepairCosts.boundary
#print axioms RepairCosts.lastRead
#print axioms RepairCosts.reuse
#print axioms RepairCosts.residual
#print axioms RepairCosts.repair
#print axioms RepairCosts.profit
#print axioms RepairCosts.retries
#print axioms RepairCosts.serial
#print axioms RepairCosts.floor

#guard BuilderAccuracy.classify 100 99 99 99 == .unresolved
#guard BuilderAccuracy.classify 100 100 99 98 == .unresolved
#guard BuilderAccuracy.classify 100 100 100 100 == .capped
#guard BuilderAccuracy.classify 100 99 98 99 == .escaped 98
#guard RepairCosts.ceiling 100 ⟨0,0,1,10,0,65,5,1⟩ 10 == some 2
#guard RepairCosts.retryLimit 100 ⟨0,0,1,10,0,65,5,1⟩ 2 10 == some 1
#guard RepairCosts.ceiling 100 ⟨0,0,1,10,0,65,5,3⟩ 10 == none
#guard (Architectures.packed {storage := 16384, limbs := 11892, gap := 75}).map (·.width) == some 24
#guard Architectures.ceiling 101 10 10 == some 9 && Architectures.ceiling 10 10 1 == none
#guard CostBounds.propagate 4294967295 64 1 == 1

#print axioms Production.covers
#print axioms Production.alignment
#print axioms Production.support
#print axioms Production.fallback
#print axioms Production.planned
#print axioms Production.extremal
#print axioms Production.middle
#print axioms Production.boundary
#print axioms Production.recoverStream
#print axioms Production.assemble
#print axioms Production.repaired
#print axioms Production.difference

#print axioms ResidueTree.treeCost
#print axioms ResidueTree.merge
#print axioms ResidueTree.correct
#print axioms ResidueTree.sign
#print axioms ResidueTree.convert
#print axioms ResidueTree.montgomery
#print axioms ResidueTree.quotient
#print axioms ResidueTree.signedScale
#print axioms ResidueTree.delayed
#print axioms ResidueTree.aliasing

#print axioms Recovery.repairMany
#print axioms Recovery.complementary
#print axioms Recovery.wrapped
#print axioms Recovery.tensor
#print axioms Recovery.tile
#print axioms Recovery.signedDot
#print axioms Recovery.toom
#print axioms Recovery.head
#print axioms Recovery.complexRadius
#print axioms Recovery.progressive_exact
#print axioms Recovery.butterfly
#print axioms Recovery.pointwise
#print axioms Recovery.modular

#print axioms Architectures.bracket
#print axioms Architectures.resource
#print axioms Architectures.balanced
#print axioms Architectures.tree_count
#print axioms Architectures.unfoldDot
#print axioms Architectures.dotPacking
#print axioms Architectures.byteTileLimit
#print axioms Architectures.ceiling_exact

#print axioms Control.increasing
#print axioms Control.stall
#print axioms Control.recovery
#print axioms Control.width
#print axioms Control.checkpoint
#print axioms Control.nested
#print axioms Control.intersection
#print axioms Control.tangent
#print axioms Control.shooting
#print axioms Control.retry

#print axioms Witness.triangle
#print axioms Witness.guard
#print axioms Witness.closer
#print axioms Witness.grow

#print axioms Pipeline.decode
#print axioms Pipeline.both
#print axioms Pipeline.derivativeRange
#print axioms Pipeline.slopeBound
#print axioms Pipeline.envelope
#print axioms Pipeline.bands
#print axioms Pipeline.rescue
#print axioms Pipeline.iterate
#print axioms Pipeline.robust

#print axioms CostBounds.uniform
#print axioms CostBounds.terminate
#print axioms CostBounds.adversary
#print axioms CostBounds.halley
#print axioms CostBounds.singleTrack
#print axioms CostBounds.lowerReject
#print axioms CostBounds.certification
#print axioms CostBounds.holdout

#print axioms Traversal.paired
#print axioms Traversal.domain
#print axioms Traversal.same
#print axioms Traversal.admitted
#print axioms Traversal.pipeline
#print axioms Traversal.reset
#print axioms Traversal.compose
#print axioms Traversal.dcExample
#print axioms Traversal.accounting
#print axioms Traversal.crossover
#print axioms Traversal.ceiling
#print axioms RadixWindow.value
#print axioms RadixWindow.adjacent
#print axioms RadixWindow.range
#print axioms RadixWindow.encode
#print axioms RadixWindow.group
#print axioms RadixWindow.asymmetric
#print axioms RadixWindow.diagonal
#print axioms RadixWindow.peak
#print axioms RadixWindow.localBound
#print axioms RadixWindow.top
#print axioms RadixWindow.cliff
#print axioms OperandPlan.aligned
#print axioms OperandPlan.support
#print axioms OperandPlan.gauss
#print axioms OperandPlan.crossOnly
#print axioms OperandPlan.coverage
#print axioms OperandPlan.admitted
#print axioms OperandPlan.conservative
#print axioms SolverPaths.resume
#print axioms SolverPaths.shared
#print axioms SolverPaths.inexact
#print axioms SolverPaths.secant
#print axioms SolverPaths.series3
#print axioms SolverPaths.fourth
#print axioms SolverPaths.cancellation
#print axioms SolverPaths.allocation
#print axioms SolverPaths.earlyBudget
#print axioms PartialTransforms.suffix
#print axioms PartialTransforms.invert
#print axioms PartialTransforms.truncated
#print axioms PartialTransforms.prune
#print axioms PartialTransforms.nested
#print axioms PartialTransforms.overlapAdd
#print axioms PartialTransforms.rectangular
#print axioms PartialTransforms.middle
#print axioms PartialTransforms.highBlock
#print axioms PartialTransforms.hybrid
#print axioms PartialTransforms.full
#print axioms PartialTransforms.bounded
#print axioms PartialTransforms.kept
#print axioms PrefixFusion.four
#print axioms PrefixFusion.collapse
#print axioms PrefixFusion.resolve
#print axioms PrefixFusion.speculative
#print axioms PrefixFusion.negative
#print axioms PrefixFusion.deferred
#print axioms PrefixFusion.publish
#print axioms PrefixFusion.affordable
#print axioms PrefixFusion.overlap
#print axioms RowPlan.concatenate
#print axioms RowPlan.chunks
#print axioms RowPlan.reuse
#print axioms RowPlan.cover
#print axioms RowPlan.crossing
#print axioms RowPlan.roundtrip
#print axioms RowPlan.skipStage
#print axioms RowPlan.reject
#print axioms RowPlan.accept
#print axioms RowPlan.boundary
#print axioms RowPlan.repay
#print axioms RowPlan.span
#print axioms DecisionCosts.mix
#print axioms DecisionCosts.extraRoom
#print axioms DecisionCosts.commonLimit
#print axioms DecisionCosts.repair
#print axioms DecisionCosts.shorten
#print axioms DecisionCosts.fourthVsThird
#print axioms DecisionCosts.score
#print axioms DecisionCosts.priced
#print axioms PixelWitness.squareRaster
#print axioms PixelWitness.normBounds
#print axioms PixelWitness.gridStep
#print axioms PixelWitness.inflate
#print axioms PixelWitness.earliest
#print axioms PixelWitness.boundary
#print axioms PixelWitness.commonError
#print axioms PixelWitness.rebase

#print axioms Packing.caps
#print axioms Packing.band
#print axioms Packing.bounds
#print axioms Packing.streams
#print axioms Packing.window
#print axioms Packing.finish
#print axioms Packing.margin
#print axioms Packing.unchangedNewton
#print axioms Packing.measured
#print axioms Published.trialWidth
#print axioms Published.selected
#print axioms Published.decodeAdd
#print axioms Published.decodeNeg
#print axioms Published.safe16
#print axioms Published.dispatched
#print axioms Published.component
#print axioms Published.step
#print axioms Published.trajectory
#print axioms Published.pipeline
#print axioms Published.stop
#print axioms Published.reject
#print axioms FinalAcceptance.square
#print axioms FinalAcceptance.shrink
#print axioms FinalAcceptance.scaled
#print axioms FinalAcceptance.reduce
#print axioms FinalAcceptance.sound
#print axioms FinalAcceptance.attempts
#print axioms FinalAcceptance.incomplete
#print axioms FinalAcceptance.checkpoint
#print axioms ReplayMargin.propagate
#print axioms ReplayMargin.decision
#print axioms ReplayMargin.sound
#print axioms ReplayMargin.scalar
#print axioms ReplayMargin.pixel
#print axioms ReplayMargin.stored
#print axioms ReplayMargin.boundaries
#print axioms RowResidual.initial
#print axioms RowResidual.firstError
#print axioms RowResidual.omitted
#print axioms RowResidual.row
#print axioms RowResidual.crossing
#print axioms RowResidual.continuation
#print axioms RowResidual.recovery
#print axioms Qualification.packed
#print axioms Qualification.sourceValue
#print axioms Qualification.derivative
#print axioms Qualification.localExact
#print axioms Qualification.highRepair
#print axioms Qualification.memory
#print axioms Qualification.budget
#print axioms Qualification.ceiling
#print axioms Qualification.parents
#print axioms Qualification.reuse
#print axioms Qualification.newton
#print axioms FractalSharkProofs.ReferenceOrbit.LAv3.Locality.traverse_eq
#print axioms FractalSharkProofs.ReferenceOrbit.LAv3.Locality.handoff

#print axioms Spectral.period
#print axioms Spectral.orthogonalOrder
#print axioms Spectral.extractOrder
#print axioms ReplayMargin.exactRadius
#print axioms IntegerScan.scale
#print axioms IntegerScan.floor
#print axioms IntegerScan.ceil
#print axioms IntegerScan.magnitude
#print axioms IntegerScan.norm
#print axioms IntegerScan.step_eq
#print axioms IntegerScan.refinement
#print axioms IntegerScan.residual
#print axioms IntegerScan.identity
#print axioms RowAudit.partition
#print axioms RowAudit.fallback
#print axioms RowAudit.generate
#print axioms RowAudit.safeCuts
#print axioms RowAudit.counterExamples
#print axioms RowAudit.depth
#print axioms RowAudit.scaledStep
#print axioms RowAudit.remainder
#print axioms RowAudit.restart
#print axioms RowAudit.sparse
#print axioms PackedState.fits
#print axioms PackedState.resources
#print axioms PackedState.result
#print axioms PackedState.chop_error
#print axioms PackedState.disagreement
#print axioms PackedState.stale
#print axioms PackedState.cancelled
#print axioms PackedState.identify
#print axioms PackedState.cliff
#print axioms MixedTransform.three
#print axioms MixedTransform.five
#print axioms MixedTransform.fifteen
#print axioms MixedTransform.extend
#print axioms MixedTransform.split
#print axioms MixedTransform.unique
#print axioms MixedTransform.product
#print axioms Correction.omission
#print axioms Correction.repair
#print axioms Correction.difference
#print axioms Correction.defect
#print axioms Correction.compose
#print axioms Correction.regroup
#print axioms Correction.scanPrefix
#print axioms Correction.quadratic
#print axioms Correction.tail
#print axioms Correction.reuse
#print axioms FrontierCosts.counts
#print axioms FrontierCosts.admissible
#print axioms FrontierCosts.allRuns
#print axioms FrontierCosts.cache
#print axioms FrontierCosts.oneTrack
#print axioms FrontierCosts.jointBudget
#print axioms FrontierCosts.overlap
#print axioms FrontierBridge.fromTrial
#print axioms FrontierBridge.fromScan
#print axioms FrontierBridge.coefficients
#print axioms FrontierBridge.associative
#print axioms FrontierBridge.omitted

end FractalSharkProofs.ReferenceOrbit.GPU.Research
