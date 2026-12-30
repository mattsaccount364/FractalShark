#pragma once

#include "CudaCrap.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <stdint.h>

namespace HpShark::NTT {

template <class SharkFloatParams, class... Windows>
void ComputeHpSharkFeatureFinderGpuLoop(const HpShark::LaunchParams &launchParams,
                                        cudaStream_t &stream,
                                        void *kernelArgs[]);

template <class SharkFloatParams>
void ComputeHpSharkFeatureFinderSetup(const HpShark::LaunchParams &launchParams,
                                      cudaStream_t &stream,
                                      void *kernelArgs[]);

template <class SharkFloatParams, class... Windows>
CUDA_GLOBAL void HpSharkFeatureFinderGpuLoop(HpSharkFeatureFinderResults<SharkFloatParams> *combo,
                                             uint64_t *tempData,
                                             uint32_t sharedMemoryBytes,
                                             Windows... windows);

template <class SharkFloatParams>
CUDA_GLOBAL void HpSharkFeatureFinderSetupKernel(
    HpSharkFeatureFinderWorkspace<SharkFloatParams> *workspace, uint64_t *tempData);

} // namespace HpShark::NTT
