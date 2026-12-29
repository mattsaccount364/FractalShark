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
example : ReferenceStage.run ⟨host,640,256,false⟩ .auto = some .team := by decide
example : ReferenceStage.run ⟨host,640,256,false⟩ (.pin .st) = some .st := by decide
example : ReferenceStage.run ⟨host,640,256,false⟩ (.pin .ntt) = none := by decide

-- The same host arithmetic width can lead to different scheduling decisions.
example : (MPIR.Precision.ofRequestedBits 639).bits = 640 := by decide
example : (MPIR.Precision.ofRequestedBits 640).bits = 640 := by decide

-- Do not round an odd number of GPU words up to a host limb.
example : AdaptiveReference.deviceWidth (MPIR.Precision.ofRequestedBits 5003) 129 = 4128 := by decide
example : AdaptiveReference.deviceWidth (MPIR.Precision.ofRequestedBits 639) 129 = 640 := by decide

-- A resident batch and a fresh launch need different minimum widths.
example : ReferenceStage.run ⟨gpu,98304,192*32,false⟩ .auto = some .st := by decide
example : ReferenceStage.run ⟨gpu,98304,192*32,true⟩ .auto = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,98304,2240*32,true⟩ .auto = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,98304,2242*32,true⟩ .auto = some .ntt := by decide
example : ReferenceStage.run ⟨gpu,98304,2242*32,true⟩ (.pin .gpuDirect) = some .gpuDirect := by decide
example : ReferenceStage.run ⟨gpu,811520,321536,true⟩ (.pin .gpuDirect) = none := by decide
example : ReferenceStage.run ⟨gpu,811520,321536,true⟩ (.pin .ntt) = some .ntt := by decide

-- At the same width a long host span can justify the seven products
-- even when ordinary Auto would choose the serial evaluator.
private def checkStage : NewtonStage := ⟨gpu,5003,guarded 5003,452272,2048,false⟩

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
#print axioms AdaptiveReference.st_noise
#print axioms AdaptiveReference.mt3_noise
#print axioms AdaptiveReference.Product.noise
#print axioms AdaptiveReference.Path.valid
#print axioms AdaptiveReference.Path.saving
#print axioms AdaptiveReference.auto
#print axioms AdaptiveReference.st
#print axioms AdaptiveReference.mt3
#print axioms AdaptiveReference.direct
#print axioms AdaptiveReference.ntt
#print axioms AdaptiveReference.end_to_end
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
