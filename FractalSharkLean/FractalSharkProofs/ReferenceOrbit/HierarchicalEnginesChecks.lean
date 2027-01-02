module

import FractalSharkProofs.ReferenceOrbit.HierarchicalReferencePipeline
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalOptions

namespace FractalSharkProofs.ReferenceOrbit

open HierarchicalEngines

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
example : HierarchicalReference.deviceWidth (MPIR.Precision.ofRequestedBits 5003) 129 = 4128 := by decide
example : HierarchicalReference.deviceWidth (MPIR.Precision.ofRequestedBits 639) 129 = 640 := by decide

-- View 35 uses 154 active limbs in a 256-limb allocation. View 32
-- uses 25,360 out of 32,768. Neither product should claim all the padding.
example : HierarchicalReference.storageWords 4928 = 256 ∧
    HierarchicalReference.activeWindow 4928 = 154 := by decide
example : HierarchicalReference.storageWords 811520 = 32768 ∧
    HierarchicalReference.activeWindow 811520 = 25360 := by decide
example : HierarchicalReference.activeWindow 640 = 129 := by decide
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

#print axioms HierarchicalEngines.slot_unique
#print axioms HierarchicalEngines.guard_width
#print axioms HierarchicalEngines.direct_capacity
#print axioms HierarchicalEngines.cpu_team
#print axioms HierarchicalEngines.auto_difference
#print axioms HierarchicalEngines.trace_pinned
#print axioms HybridReturnMap.unitAt_host
#print axioms HierarchicalReference.device_cover
#print axioms HierarchicalReference.window_cover
#print axioms HierarchicalReference.full_window
#print axioms HierarchicalReference.TwoStep.serial
#print axioms HierarchicalReference.st_noise
#print axioms HierarchicalReference.mt2_noise
#print axioms HierarchicalReference.mt3_against_st
#print axioms HierarchicalReference.mt3_noise
#print axioms HierarchicalReference.Product.scaled
#print axioms HierarchicalReference.Product.noise
#print axioms HierarchicalReference.FullReference.stepBound
#print axioms HierarchicalReference.FullReference.difference
#print axioms HierarchicalReference.FullReference.visit
#print axioms HierarchicalReference.FullReference.escape
#print axioms HierarchicalReference.FullReference.before
#print axioms HierarchicalReference.Cell.same
#print axioms HierarchicalReference.square_window
#print axioms HierarchicalReference.Cell.clear
#print axioms HierarchicalReference.Cell.compare
#print axioms HierarchicalReference.Cell.magnitude
#print axioms HierarchicalReference.Cell.coarsen
#print axioms HierarchicalReference.gpu_range
#print axioms HierarchicalReference.Cell.gpu
#print axioms HierarchicalReference.cpu_difference
#print axioms HierarchicalReference.cpu_aligned
#print axioms HierarchicalReference.PreAdd.error
#print axioms HierarchicalReference.PreAdd.window
#print axioms HierarchicalReference.Finish.same
#print axioms HierarchicalReference.Rejoin.equal
#print axioms HierarchicalReference.StepGuard.valid
#print axioms HierarchicalReference.MapEntry.valid
#print axioms HierarchicalReference.zero_extend
#print axioms HierarchicalReference.coefficient_step
#print axioms HierarchicalReference.CoefficientTrace.valid
#print axioms HierarchicalReference.DeviceFit.column_limit
#print axioms HierarchicalReference.DeviceFit.fold_bound
#print axioms HierarchicalReference.DeviceFit.fold_identity
#print axioms HierarchicalReference.DeviceFit.encoded
#print axioms HierarchicalReference.DeviceFit.represented_small
#print axioms HierarchicalReference.DeviceFit.tail_small
#print axioms HierarchicalReference.DeviceFit.Window.error
#print axioms HierarchicalReference.DeviceFit.top_range
#print axioms HierarchicalReference.DeviceFit.grid_fits
#print axioms HierarchicalReference.device_pairs
#print axioms HierarchicalReference.device_change
#print axioms HierarchicalReference.device_size
#print axioms HierarchicalReference.DeviceFit.overlap_iff
#print axioms HierarchicalReference.DeviceFit.column_bound
#print axioms HierarchicalReference.DeviceFit.column_value
#print axioms HierarchicalReference.DeviceFit.Products.sound
#print axioms HierarchicalReference.DeviceFit.Products.safe
#print axioms HierarchicalReference.DeviceFit.Products.decompose
#print axioms HierarchicalReference.DeviceFit.Products.round
#print axioms HierarchicalReference.DeviceFit.Products.shift
#print axioms HierarchicalReference.DeviceFit.Pair.exact
#print axioms HierarchicalReference.DeviceFit.Columns.fold
#print axioms HierarchicalReference.DeviceFit.writer
#print axioms HierarchicalReference.DeviceFit.address_bounds
#print axioms HierarchicalReference.DeviceFit.address_unique
#print axioms HierarchicalReference.device_convolution
#print axioms HierarchicalReference.device_coefficient
#print axioms HierarchicalReference.DeviceFit.tile
#print axioms HierarchicalReference.DeviceFit.bank
#print axioms HierarchicalReference.DeviceFit.Folded.bound
#print axioms HierarchicalReference.DeviceFit.Update.error
#print axioms HierarchicalReference.DeviceFit.Folded.next
#print axioms HierarchicalReference.cell_of_bits
#print axioms HierarchicalReference.DeviceFit.capacity
#print axioms HierarchicalReference.DeviceFit.tiling
#print axioms HierarchicalReference.DeviceFit.view35_batches
#print axioms HierarchicalReference.fitting_cost
#print axioms HierarchicalReference.view35_work
#print axioms HierarchicalReference.FitRow.norm
#print axioms HierarchicalReference.FitRow.residual
#print axioms HierarchicalReference.fitProducts_strict
#print axioms HierarchicalReference.fitProducts_four
#print axioms HierarchicalReference.fitProducts_counter
#print axioms HierarchicalReference.Scan.valid
#print axioms HierarchicalReference.Scan.interior
#print axioms HierarchicalReference.Training.reuse
#print axioms HierarchicalReference.Piece.valid
#print axioms HierarchicalReference.Pieces.valid
#print axioms HierarchicalReference.Fit.sound
#print axioms HierarchicalReference.segment_writes
#print axioms HierarchicalReference.view35_counts
#print axioms HierarchicalReference.shared_rows
#print axioms HierarchicalReference.Checkpoint.replay
#print axioms HierarchicalReference.Path.repair
#print axioms HierarchicalReference.Path.target
#print axioms HierarchicalReference.Path.valid
#print axioms HierarchicalReference.TrainedCopy.protect
#print axioms HierarchicalReference.Path.trained
#print axioms HierarchicalReference.Path.trainedPrefix
#print axioms HierarchicalReference.Completed.net
#print axioms HierarchicalReference.Completed.mt3_cost
#print axioms HierarchicalReference.Valid.truncate
#print axioms HierarchicalReference.Path.saving
#print axioms HierarchicalReference.normal_of_limb
#print axioms HierarchicalReference.normal_mpir
#print axioms HierarchicalReference.normal_allowance
#print axioms HierarchicalReference.exact_gate
#print axioms HierarchicalReference.mpir_bin
#print axioms HierarchicalReference.fast_conversion
#print axioms HierarchicalReference.FastOperand.bound
#print axioms HierarchicalReference.Path.stream
#print axioms HierarchicalReference.Path.exact_cpu
#print axioms HierarchicalReference.discovery_necessary
#print axioms HierarchicalReference.discovery_pair
#print axioms HierarchicalReference.exact_training
#print axioms HierarchicalReference.Reconstruction.valid
#print axioms HierarchicalReference.training_tape
#print axioms HierarchicalReference.Training.reuse_prefix
#print axioms HierarchicalReference.shared_prefix_count
#print axioms HierarchicalReference.two_lengths
#print axioms HierarchicalReference.Path.discovery_saving
#print axioms HierarchicalReference.fitsTerms_iff
#print axioms HierarchicalReference.proposedTerms_mono
#print axioms HierarchicalReference.proposedTerms_cap
#print axioms HierarchicalReference.fitsTerms_shorter
#print axioms HierarchicalReference.same_scale_difference
#print axioms HierarchicalReference.shorter_continuation
#print axioms HierarchicalReference.scaled_return
#print axioms HierarchicalReference.forecast_error
#print axioms HierarchicalReference.model_escape
#print axioms HierarchicalReference.forecast_chain
#print axioms HierarchicalReference.Forecast.fold_summary
#print axioms HierarchicalReference.Forecast.reuse
#print axioms HierarchicalReference.materialize_count
#print axioms HierarchicalReference.Forecast.run
#print axioms HierarchicalReference.summary_saving
#print axioms HierarchicalReference.return_disk
#print axioms HierarchicalReference.interval_writer
#print axioms HierarchicalReference.exact_intervals
#print axioms HierarchicalReference.interval_updates
#print axioms HierarchicalReference.Path.interval_saving
#print axioms HierarchicalReference.discovery_examples
#print axioms HierarchicalReference.thinning_slots
#print axioms HierarchicalReference.thin_intervals
#print axioms HierarchicalReference.bounded_writers
#print axioms HierarchicalReference.Tape.append
#print axioms HierarchicalReference.materialize_valid
#print axioms HierarchicalReference.closedRuns.restore
#print axioms HierarchicalReference.shorter_reads
#print axioms HierarchicalReference.frozen_saving
#print axioms HierarchicalReference.Path.protected_repair
#print axioms HierarchicalReference.Path.twice_reused
#print axioms HierarchicalReference.auto
#print axioms HierarchicalReference.guard_size
#print axioms HierarchicalReference.guard_u64
example : HierarchicalReference.guardBits (2^31-2) = 384 ∧
    HierarchicalReference.guardBits (2^31-1) = 384 ∧
    HierarchicalReference.guardBits (2^31) = 448 ∧
    HierarchicalReference.guardBits (2^32) = 448 ∧
    HierarchicalReference.guardBits (2^63-2) = 448 ∧
    HierarchicalReference.guardBits (2^63-1) = 448 ∧
    HierarchicalReference.guardBits (2^63) = 512 ∧
    HierarchicalReference.guardBits (2^64-1) = 512 := by decide
#print axioms HierarchicalReference.limbCeil_spec
#print axioms HierarchicalReference.interpolation_spend
#print axioms HierarchicalReference.auto_spend
#print axioms HierarchicalReference.start_preserved
#print axioms HierarchicalReference.auto_manual
#print axioms HierarchicalReference.auto_geometry
#print axioms HierarchicalReference.custom_plan
#print axioms HierarchicalReference.spend_monotone
#print axioms HierarchicalReference.reserve_noise
#print axioms HierarchicalReference.guard_charge_iff
#print axioms HierarchicalReference.guard_minimal
#print axioms HierarchicalReference.spend_maximal
#print axioms HierarchicalReference.charge_sum
#print axioms HierarchicalReference.summed_charge_iff
#print axioms HierarchicalReference.guard_bit_slack
#print axioms HierarchicalReference.guard_limb_slack
#print axioms HierarchicalReference.charge_spacing
#print axioms HierarchicalReference.guard_obstruction
#print axioms HierarchicalReference.guardCharge_pos
#print axioms HierarchicalReference.GuardStage.split_push
#print axioms HierarchicalReference.GuardStage.uncharged_iff
#print axioms HierarchicalReference.GuardStage.exhausted
#print axioms HierarchicalReference.GuardStage.required_bits
#print axioms HierarchicalReference.GuardStage.budget_iff
#print axioms HierarchicalReference.GuardStage.checked_chain
#print axioms HierarchicalReference.GuardStage.room_iff
#print axioms HierarchicalReference.GuardStage.fits_iff
#print axioms HierarchicalReference.GuardStage.headroom_admits
#print axioms HierarchicalReference.GuardStage.guarded_chain
#print axioms HierarchicalReference.nearest_screen
#print axioms HierarchicalReference.endpoint_work
#print axioms HierarchicalReference.earlier_first
#print axioms HierarchicalReference.worker_partition

private def wideReference : HierarchicalReference.GuardRequest :=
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
example : HierarchicalReference.activeWindow 1080896 = 33778 ∧
    HierarchicalReference.storageWords 1080896 = 65536 := by decide
example : HierarchicalReference.activeWindow 10000000 = 312500 ∧
    HierarchicalReference.storageWords 10000000 = 524288 := by decide
example : HierarchicalReference.interpolationBits 2147483646 128 = 0 ∧
    HierarchicalReference.interpolationBits 2147483646 320 = 65 ∧
    HierarchicalReference.interpolationBits 2147483646 384 = 128 := by decide
#print axioms HierarchicalReference.guarded_noise
#print axioms HierarchicalReference.guarded_interpolation
#print axioms HierarchicalReference.guarded_contract
example : HierarchicalReference.guardBits 2147483646 = 384 := by decide
example : HierarchicalReference.storageWords (86848 + HierarchicalReference.guardBits 2147483646) =
    HierarchicalReference.storageWords 86848 := by decide
#print axioms HierarchicalReference.st
#print axioms HierarchicalReference.mt2
#print axioms HierarchicalReference.mt3
#print axioms HierarchicalReference.direct
#print axioms HierarchicalReference.ntt
#print axioms HierarchicalReference.Completed.discovery_cost
#print axioms HierarchicalReference.projection_allowance
#print axioms HierarchicalReference.comparison_gap
#print axioms HierarchicalReference.common_grid
#print axioms HierarchicalReference.Completed.comparison
#print axioms HierarchicalReference.end_to_end
#print axioms HierarchicalReference.strict_rejection
#print axioms HierarchicalReference.restart
#print axioms NewtonHierarchicalOptions.DeviceRow.holds
#print axioms NewtonHierarchicalOptions.Local.holds
#print axioms NewtonHierarchicalOptions.Receipt.capacity
#print axioms NewtonHierarchicalOptions.Trail.restore
#print axioms NewtonHierarchicalOptions.Guarded.pinned
#print axioms NewtonHierarchicalOptions.Solve.manual
#print axioms NewtonHierarchicalOptions.auto
#print axioms NewtonHierarchicalOptions.st
#print axioms NewtonHierarchicalOptions.mt
#print axioms NewtonHierarchicalOptions.direct
#print axioms NewtonHierarchicalOptions.ntt
#print axioms NewtonHierarchicalOptions.end_to_end

end FractalSharkProofs.ReferenceOrbit
