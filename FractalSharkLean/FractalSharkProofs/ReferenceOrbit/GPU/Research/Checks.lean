module

import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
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

end FractalSharkProofs.ReferenceOrbit.GPU.Research
