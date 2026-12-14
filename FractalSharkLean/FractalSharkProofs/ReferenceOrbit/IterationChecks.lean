module
import FractalSharkProofs.ReferenceOrbit.IterationExamples
import FractalSharkProofs.ReferenceOrbit.GPU.CompleteFrame

/-! Audit the joins as well as the standalone fixtures. -/
namespace FractalSharkProofs.ReferenceOrbit

#print axioms GPU.gpu_iteration_correct
#print axioms GPU.gpu_reference_correct
#print axioms GPU.scheduled_resume
#print axioms GPU.Rounded.aligned
#print axioms GPU.Rounded.read
#print axioms GPU.Rounded.gpu_reference_bounded
#print axioms GPU.Rounded.certified
#print axioms GPU.Residual.convert
#print axioms GPU.Residual.replay
#print axioms GPU.Residual.corrected
#print axioms GPU.Worker.identity
#print axioms GPU.Shadow.scheduled
#print axioms GPU.Frame.exact_guards
#print axioms GPU.Frame.all_samples
#print axioms GPU.Frame.two_pixels
#print axioms GPU.EndToEnd.readable
#print axioms GPU.EndToEnd.rounded_pixel
#print axioms FullIteration.transform
#print axioms FullIteration.accelerated
#print axioms FullIteration.finish
#print axioms FullIteration.perturbation_pixel_correct
#print axioms FullIteration.lav2_pixel_correct
#print axioms FullIteration.lav3_pixel_correct
#print axioms FullIteration.Certified.correct
#print axioms FullIteration.certified_renderers_agree
#print axioms FullIteration.word_correct
#print axioms FullIteration.viewport_buffer_correct
#print axioms FullIteration.invariant
#print axioms FullIteration.Basin.exhausted
#print axioms FullIteration.Basin.packed_pixel
#print axioms FullIteration.EscapeBand.certificate
#print axioms FullIteration.EscapeBand.encloses
#print axioms FullIteration.EscapeBand.direct_count
#print axioms FullIteration.EscapeBand.handoff_state
#print axioms FullIteration.EscapeBand.packed_escape
#print axioms FullIteration.Examples.parabolic
#print axioms FullIteration.Examples.misiurewicz
#print axioms FullIteration.Examples.minibrot
#print axioms FullIteration.Examples.equality_continues
#print axioms FullIteration.Examples.corrected_escape
#print axioms FullIteration.cause
#print axioms FullIteration.local_opportunity
#print axioms FullIteration.matched_endpoints
#print axioms FullIteration.price
#print axioms FullIteration.matching_sample
#print axioms LAv3.AdaptiveBudget.optimal
#print axioms LAv3.AdaptiveBudget.monotone
#print axioms LAv3.AdaptiveBudget.floor_reject
#print axioms LAv3.AdaptiveBudget.independent
#print axioms LAv3.AdaptiveBudget.usable
#print axioms LAv3.AdaptiveBudget.contract
#print axioms LAv3.AdaptiveBudget.adaptive_acceptance_correct
#print axioms LAv3.AdaptiveBudget.accepted_block
#print axioms LAv3.AdaptiveBudget.complete
#print axioms LAv3.AdaptiveBudget.Example.choose
#print axioms LAv3.AdaptiveBudget.Example.thresholds
#print axioms LAv3.AdaptiveBudget.Example.widened
#print axioms LAv3.AdaptiveBudget.Example.additional_offset
#print axioms LAv3.CycleEvidence.exclusions
#print axioms LAv3.CycleEvidence.lav3_cycle_equivalent
#print axioms LAv3.CycleEvidence.rotate
#print axioms LAv3.CycleEvidence.first_again
#print axioms LAv3.CycleEvidence.laterHit_spec
#print axioms LAv3.CycleEvidence.cheaper
#print axioms LAv3.CycleEvidence.no_opportunity
#print axioms TransformDrift.parameter
#print axioms TransformDrift.advance
#print axioms TransformDrift.guard_gap
#print axioms TransformDrift.paired
#print axioms TransformDrift.transfer
#print axioms TransformDrift.Captured.distance_eq
#print axioms TransformDrift.Captured.view28_returns

#print axioms GPU.Rounded.execution
#print axioms GPU.Rounded.resume
#print axioms GPU.Rounded.publication
#print axioms GPU.Delivery.copied
#print axioms GPU.Delivery.generated
#print axioms LAv3.Assembly.extending
#print axioms LAv3.Assembly.emitted
#print axioms LAv3.Assembly.concatenate
#print axioms LAv3.Assembly.assembled
#print axioms LAv3.AdaptiveBudget.transfer
#print axioms LAv3.AdaptiveBudget.traversal
#print axioms LAv3.AdaptiveBudget.render
#print axioms LAv3.AdaptiveBudget.shared_iff
#print axioms LAv3.AdaptiveBudget.shared_positive
#print axioms LAv3.AdaptiveBudget.disabled
#print axioms LAv3.RawTransform.decoded
#print axioms LAv3.RawTransform.start_eq
#print axioms LAv3.RawTransform.fixed_hit
#print axioms LAv3.Stability.factored
#print axioms LAv3.Stability.better_bound
#print axioms LAv3.Stability.step
#print axioms LAv3.Stability.reversal
#print axioms LAv3.Stability.best_spec
#print axioms LAv3.ActiveExample.first
#print axioms LAv3.ActiveExample.handoff
#print axioms LAv3.ActiveExample.pixel
#print axioms FullIteration.recoverAt_correct
#print axioms FullIteration.recovery
#print axioms FullIteration.Accelerated.gate_eq
#print axioms FullIteration.Accelerated.certified
#print axioms FullIteration.Accelerated.adaptive
#print axioms FullIteration.accelerated_buffer

#print axioms GPU.Rounded.assembled_frame
#print axioms GPU.BasinFrame.inside
#print axioms GPU.BasinFrame.raster

end FractalSharkProofs.ReferenceOrbit
