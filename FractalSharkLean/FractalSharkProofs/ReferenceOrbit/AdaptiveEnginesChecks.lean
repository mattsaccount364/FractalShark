module

import FractalSharkProofs.ReferenceOrbit.AdaptiveReferencePipeline
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveOptions

namespace FractalSharkProofs.ReferenceOrbit

open AdaptiveEngines

private def host : Device := ⟨false,false,8⟩
private def gpu : Device := ⟨true,true,8⟩

-- Widths for a CPU-only reference use the original request, even
-- if a later stage needs fewer significant bits.
example : ReferenceStage.run ⟨host,639,256,false⟩ .auto = some .st := by decide
example : ReferenceStage.run ⟨host,640,256,false⟩ .auto = some .mt2 := by decide
example : ReferenceStage.run ⟨host,640,256,false⟩ (.pin .st) = some .st := by decide
example : ReferenceStage.run ⟨host,640,256,false⟩ (.pin .ntt) = none := by decide

-- The same host arithmetic width can lead to different scheduling decisions.
example : (MPIR.Precision.ofRequestedBits 639).bits = 640 := by decide
example : (MPIR.Precision.ofRequestedBits 640).bits = 640 := by decide

-- Do not round an odd number of GPU words up to a host limb.
example : AdaptiveReference.deviceWidth (MPIR.Precision.ofRequestedBits 5003) 129 = 4128 := by decide
example : AdaptiveReference.deviceWidth (MPIR.Precision.ofRequestedBits 639) 129 = 640 := by decide

-- View 35 uses 154 active limbs in a 256-limb allocation. View 32
-- uses 25,360 out of 32,768. Neither product should claim all the padding.
example : AdaptiveReference.storageWords 4928 = 256 ∧
    AdaptiveReference.activeWindow 4928 = 154 := by decide
example : AdaptiveReference.storageWords 811520 = 32768 ∧
    AdaptiveReference.activeWindow 811520 = 25360 := by decide
example : AdaptiveReference.activeWindow 640 = 129 := by decide
example : ReferenceStage.run ⟨gpu,4928,4928,false⟩ .auto = some .mt2 := by decide
example : ReferenceStage.run ⟨gpu,4928,4928,false⟩ (.pin .team) = some .team := by decide
example : ReferenceStage.run ⟨gpu,4928,4928,false⟩ (.pin .ntt) = some .ntt := by decide

-- A resident batch and a fresh launch need different minimum widths.
example : ReferenceStage.run ⟨gpu,98304,192*32,false⟩ .auto = some .mt2 := by decide
example : ReferenceStage.run ⟨gpu,98304,192*32,true⟩ .auto = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,98304,2240*32,true⟩ .auto = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,98304,2242*32,true⟩ .auto = some .ntt := by decide
example : ReferenceStage.run ⟨gpu,98304,2242*32,true⟩ (.pin .gpuDirect) = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,811520,321536,true⟩ (.pin .gpuDirect) = none := by decide
example : ReferenceStage.run ⟨gpu,811520,321536,true⟩ (.pin .ntt) = some .ntt := by decide

-- At the same width a long host span can justify the seven products
-- even when ordinary Auto would choose the serial evaluator.
private def checkStage : NewtonStage := ⟨gpu,5003,guarded 5003,452272,2048,false⟩

example : checkStage.run (.pin .mt2) = none := by decide
example : guarded 5003 = 5184 := by decide
example : checkStage.ordinary = .st := by decide
example : checkStage.run .auto = some .team := by decide
example : NewtonStage.run {checkStage with span := 2047} .auto = some .st := by decide
example : checkStage.run (.pin .st) = some .st := by decide
example : checkStage.run (.pin .team) = some .team := by decide
example : checkStage.run (.pin .gpuDirect) = some .gpuDirect := by decide
example : checkStage.run (.pin .ntt) = some .ntt := by decide

-- A small speculative stage cannot admit a product unable to finish.
example : NewtonStage.run ⟨gpu,196608,5184,2,1,false⟩ (.pin .gpuDirect) = none := by decide
example : NewtonStage.run ⟨gpu,196608,196736,2,1,false⟩ (.pin .ntt) = some .ntt := by decide
example : NewtonStage.run ⟨gpu,69504,2176*32,4000,4000,false⟩ .auto = some .gpuDirect := by decide
example : NewtonStage.run ⟨gpu,69568,2178*32,4000,4000,false⟩ .auto = some .ntt := by decide
example : NewtonStage.run {checkStage with device := ⟨true,false,8⟩}
    (.pin .gpuDirect) = none := by decide

example : slot (.pin .ntt) ≠ slot (.pin .gpuDirect) := by decide

#print axioms AdaptiveEngines.slot_unique
#print axioms AdaptiveEngines.guard_width
#print axioms AdaptiveEngines.direct_capacity
#print axioms AdaptiveEngines.cpu_team
#print axioms AdaptiveEngines.auto_difference
#print axioms AdaptiveEngines.trace_pinned
#print axioms HybridReturnMap.unitAt_host
#print axioms AdaptiveReference.device_cover
#print axioms AdaptiveReference.window_cover
#print axioms AdaptiveReference.full_window
#print axioms AdaptiveReference.TwoStep.serial
#print axioms AdaptiveReference.st_noise
#print axioms AdaptiveReference.mt2_noise
#print axioms AdaptiveReference.mt3_against_st
#print axioms AdaptiveReference.mt3_noise
#print axioms AdaptiveReference.Product.scaled
#print axioms AdaptiveReference.Product.noise
#print axioms AdaptiveReference.FullReference.stepBound
#print axioms AdaptiveReference.FullReference.difference
#print axioms AdaptiveReference.FullReference.visit
#print axioms AdaptiveReference.FullReference.escape
#print axioms AdaptiveReference.FullReference.before
#print axioms AdaptiveReference.Cell.same
#print axioms AdaptiveReference.square_window
#print axioms AdaptiveReference.Cell.clear
#print axioms AdaptiveReference.Cell.compare
#print axioms AdaptiveReference.Cell.magnitude
#print axioms AdaptiveReference.Cell.coarsen
#print axioms AdaptiveReference.gpu_range
#print axioms AdaptiveReference.Cell.gpu
#print axioms AdaptiveReference.cpu_difference
#print axioms AdaptiveReference.cpu_aligned
#print axioms AdaptiveReference.PreAdd.error
#print axioms AdaptiveReference.PreAdd.window
#print axioms AdaptiveReference.Finish.same
#print axioms AdaptiveReference.Rejoin.equal
#print axioms AdaptiveReference.StepGuard.valid
#print axioms AdaptiveReference.MapEntry.valid
#print axioms AdaptiveReference.zero_extend
#print axioms AdaptiveReference.coefficient_step
#print axioms AdaptiveReference.CoefficientTrace.valid
#print axioms AdaptiveReference.DeviceFit.column_limit
#print axioms AdaptiveReference.DeviceFit.fold_bound
#print axioms AdaptiveReference.DeviceFit.fold_identity
#print axioms AdaptiveReference.DeviceFit.encoded
#print axioms AdaptiveReference.DeviceFit.represented_small
#print axioms AdaptiveReference.DeviceFit.tail_small
#print axioms AdaptiveReference.DeviceFit.Window.error
#print axioms AdaptiveReference.DeviceFit.top_range
#print axioms AdaptiveReference.DeviceFit.grid_fits
#print axioms AdaptiveReference.device_pairs
#print axioms AdaptiveReference.device_change
#print axioms AdaptiveReference.device_size
#print axioms AdaptiveReference.DeviceFit.overlap_iff
#print axioms AdaptiveReference.DeviceFit.column_bound
#print axioms AdaptiveReference.DeviceFit.column_value
#print axioms AdaptiveReference.DeviceFit.Products.sound
#print axioms AdaptiveReference.DeviceFit.Products.safe
#print axioms AdaptiveReference.DeviceFit.Products.decompose
#print axioms AdaptiveReference.DeviceFit.Products.round
#print axioms AdaptiveReference.DeviceFit.Products.shift
#print axioms AdaptiveReference.DeviceFit.Pair.exact
#print axioms AdaptiveReference.DeviceFit.Columns.fold
#print axioms AdaptiveReference.DeviceFit.writer
#print axioms AdaptiveReference.DeviceFit.address_bounds
#print axioms AdaptiveReference.DeviceFit.address_unique
#print axioms AdaptiveReference.device_convolution
#print axioms AdaptiveReference.device_coefficient
#print axioms AdaptiveReference.DeviceFit.tile
#print axioms AdaptiveReference.DeviceFit.bank
#print axioms AdaptiveReference.DeviceFit.Folded.bound
#print axioms AdaptiveReference.DeviceFit.Update.error
#print axioms AdaptiveReference.DeviceFit.Folded.next
#print axioms AdaptiveReference.cell_of_bits
#print axioms AdaptiveReference.DeviceFit.capacity
#print axioms AdaptiveReference.DeviceFit.tiling
#print axioms AdaptiveReference.DeviceFit.view35_batches
#print axioms AdaptiveReference.fitting_cost
#print axioms AdaptiveReference.view35_work
#print axioms AdaptiveReference.FitRow.norm
#print axioms AdaptiveReference.FitRow.residual
#print axioms AdaptiveReference.fitProducts_strict
#print axioms AdaptiveReference.fitProducts_four
#print axioms AdaptiveReference.fitProducts_counter
#print axioms AdaptiveReference.Scan.valid
#print axioms AdaptiveReference.Scan.interior
#print axioms AdaptiveReference.Training.reuse
#print axioms AdaptiveReference.Piece.valid
#print axioms AdaptiveReference.Pieces.valid
#print axioms AdaptiveReference.Fit.sound
#print axioms AdaptiveReference.segment_writes
#print axioms AdaptiveReference.view35_counts
#print axioms AdaptiveReference.shared_rows
#print axioms AdaptiveReference.Checkpoint.replay
#print axioms AdaptiveReference.Path.repair
#print axioms AdaptiveReference.Path.target
#print axioms AdaptiveReference.Path.valid
#print axioms AdaptiveReference.TrainedCopy.protect
#print axioms AdaptiveReference.Path.trained
#print axioms AdaptiveReference.Path.trainedPrefix
#print axioms AdaptiveReference.Completed.net
#print axioms AdaptiveReference.Completed.mt3_cost
#print axioms AdaptiveReference.Valid.truncate
#print axioms AdaptiveReference.Path.saving
#print axioms AdaptiveReference.normal_of_limb
#print axioms AdaptiveReference.normal_mpir
#print axioms AdaptiveReference.normal_allowance
#print axioms AdaptiveReference.exact_gate
#print axioms AdaptiveReference.mpir_bin
#print axioms AdaptiveReference.fast_conversion
#print axioms AdaptiveReference.FastOperand.bound
#print axioms AdaptiveReference.Path.stream
#print axioms AdaptiveReference.Path.exact_cpu
#print axioms AdaptiveReference.discovery_necessary
#print axioms AdaptiveReference.discovery_pair
#print axioms AdaptiveReference.exact_training
#print axioms AdaptiveReference.Reconstruction.valid
#print axioms AdaptiveReference.training_tape
#print axioms AdaptiveReference.Training.reuse_prefix
#print axioms AdaptiveReference.shared_prefix_count
#print axioms AdaptiveReference.two_lengths
#print axioms AdaptiveReference.Path.discovery_saving
#print axioms AdaptiveReference.fitsTerms_iff
#print axioms AdaptiveReference.proposedTerms_mono
#print axioms AdaptiveReference.proposedTerms_cap
#print axioms AdaptiveReference.fitsTerms_shorter
#print axioms AdaptiveReference.same_scale_difference
#print axioms AdaptiveReference.shorter_continuation
#print axioms AdaptiveReference.scaled_return
#print axioms AdaptiveReference.forecast_error
#print axioms AdaptiveReference.model_escape
#print axioms AdaptiveReference.forecast_chain
#print axioms AdaptiveReference.Forecast.fold_summary
#print axioms AdaptiveReference.Forecast.reuse
#print axioms AdaptiveReference.materialize_count
#print axioms AdaptiveReference.Forecast.run
#print axioms AdaptiveReference.summary_saving
#print axioms AdaptiveReference.return_disk
#print axioms AdaptiveReference.interval_writer
#print axioms AdaptiveReference.exact_intervals
#print axioms AdaptiveReference.interval_updates
#print axioms AdaptiveReference.Path.interval_saving
#print axioms AdaptiveReference.discovery_examples
#print axioms AdaptiveReference.thinning_slots
#print axioms AdaptiveReference.thin_intervals
#print axioms AdaptiveReference.bounded_writers
#print axioms AdaptiveReference.Tape.append
#print axioms AdaptiveReference.materialize_valid
#print axioms AdaptiveReference.closedRuns.restore
#print axioms AdaptiveReference.shorter_reads
#print axioms AdaptiveReference.frozen_saving
#print axioms AdaptiveReference.Path.protected_repair
#print axioms AdaptiveReference.Path.twice_reused
#print axioms AdaptiveReference.auto
#print axioms AdaptiveReference.guard_size
#print axioms AdaptiveReference.guard_u64
example : AdaptiveReference.guardBits (2^31-2) = 384 ∧
    AdaptiveReference.guardBits (2^31-1) = 384 ∧
    AdaptiveReference.guardBits (2^31) = 448 ∧
    AdaptiveReference.guardBits (2^32) = 448 ∧
    AdaptiveReference.guardBits (2^63-2) = 448 ∧
    AdaptiveReference.guardBits (2^63-1) = 448 ∧
    AdaptiveReference.guardBits (2^63) = 512 ∧
    AdaptiveReference.guardBits (2^64-1) = 512 := by decide
#print axioms AdaptiveReference.limbCeil_spec
#print axioms AdaptiveReference.interpolation_spend
#print axioms AdaptiveReference.auto_spend
#print axioms AdaptiveReference.start_preserved
#print axioms AdaptiveReference.auto_manual
#print axioms AdaptiveReference.auto_geometry
#print axioms AdaptiveReference.custom_plan
#print axioms AdaptiveReference.spend_monotone
#print axioms AdaptiveReference.reserve_noise
#print axioms AdaptiveReference.guard_charge_iff
#print axioms AdaptiveReference.guard_minimal
#print axioms AdaptiveReference.spend_maximal
#print axioms AdaptiveReference.charge_sum
#print axioms AdaptiveReference.summed_charge_iff
#print axioms AdaptiveReference.guard_bit_slack
#print axioms AdaptiveReference.guard_limb_slack
#print axioms AdaptiveReference.charge_spacing
#print axioms AdaptiveReference.guard_obstruction
#print axioms AdaptiveReference.guardCharge_pos
#print axioms AdaptiveReference.GuardStage.split_push
#print axioms AdaptiveReference.GuardStage.uncharged_iff
#print axioms AdaptiveReference.GuardStage.exhausted
#print axioms AdaptiveReference.GuardStage.required_bits
#print axioms AdaptiveReference.GuardStage.budget_iff
#print axioms AdaptiveReference.GuardStage.checked_chain
#print axioms AdaptiveReference.GuardStage.room_iff
#print axioms AdaptiveReference.GuardStage.fits_iff
#print axioms AdaptiveReference.GuardStage.headroom_admits
#print axioms AdaptiveReference.GuardStage.guarded_chain
#print axioms AdaptiveReference.nearest_screen
#print axioms AdaptiveReference.endpoint_work
#print axioms AdaptiveReference.earlier_first
#print axioms AdaptiveReference.worker_partition

private def wideReference : AdaptiveReference.GuardRequest :=
  ⟨1080512,2147483646,.ntt,false,true,true⟩

-- Match the native escape test. If only the low word reaches the
-- planner, the count fails the minimum sparse-passage requirement.
example : ({ wideReference with base := 80000, iterations := 2^32 + 512 }).plan .auto =
    some (.ntt,80448) := by decide
example : ({ wideReference with base := 80000, iterations := 512 }).plan .auto =
    some (.ntt,80000) := by decide
example : wideReference.plan .auto = some (.ntt,1080896) := by decide
example : wideReference.plan .off = some (.ntt,1080512) := by decide
example : wideReference.plan (.custom 65) = some (.ntt,1080640) := by decide
example : ({ wideReference with manualBase := true }).plan .auto = some (.ntt,1080512) := by decide
example : ({ wideReference with sameTransform := false }).plan .auto = some (.ntt,1080512) := by decide
example : ({ wideReference with base := 131072, start := .gpuDirect }).plan (.custom 1) = none := by decide
example : ({ wideReference with base := 131072 }).plan (.custom 1) = some (.ntt,131136) := by decide
example : AdaptiveReference.activeWindow 1080896 = 33778 ∧
    AdaptiveReference.storageWords 1080896 = 65536 := by decide
example : AdaptiveReference.activeWindow 10000000 = 312500 ∧
    AdaptiveReference.storageWords 10000000 = 524288 := by decide
example : AdaptiveReference.interpolationBits 2147483646 128 = 0 ∧
    AdaptiveReference.interpolationBits 2147483646 320 = 65 ∧
    AdaptiveReference.interpolationBits 2147483646 384 = 128 := by decide
#print axioms AdaptiveReference.guarded_noise
#print axioms AdaptiveReference.guarded_interpolation
#print axioms AdaptiveReference.guarded_contract
example : AdaptiveReference.guardBits 2147483646 = 384 := by decide
example : AdaptiveReference.storageWords (86848 + AdaptiveReference.guardBits 2147483646) =
    AdaptiveReference.storageWords 86848 := by decide
#print axioms AdaptiveReference.st
#print axioms AdaptiveReference.mt2
#print axioms AdaptiveReference.mt3
#print axioms AdaptiveReference.direct
#print axioms AdaptiveReference.ntt
#print axioms AdaptiveReference.Completed.discovery_cost
#print axioms AdaptiveReference.projection_allowance
#print axioms AdaptiveReference.comparison_gap
#print axioms AdaptiveReference.common_grid
#print axioms AdaptiveReference.Completed.comparison
#print axioms AdaptiveReference.end_to_end
#print axioms AdaptiveReference.strict_rejection
#print axioms AdaptiveReference.restart
#print axioms NewtonAdaptiveOptions.DeviceRow.holds
#print axioms NewtonAdaptiveOptions.Local.holds
#print axioms NewtonAdaptiveOptions.Receipt.capacity
#print axioms NewtonAdaptiveOptions.Trail.restore
#print axioms NewtonAdaptiveOptions.Guarded.pinned
#print axioms NewtonAdaptiveOptions.Solve.manual
#print axioms NewtonAdaptiveOptions.auto
#print axioms NewtonAdaptiveOptions.st
#print axioms NewtonAdaptiveOptions.mt
#print axioms NewtonAdaptiveOptions.direct
#print axioms NewtonAdaptiveOptions.ntt
#print axioms NewtonAdaptiveOptions.end_to_end

end FractalSharkProofs.ReferenceOrbit
