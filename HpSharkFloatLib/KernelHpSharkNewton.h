#pragma once

#include "CudaCrap.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <stdint.h>

namespace HpShark::NTT {

template <class SharkFloatParams, class... Windows>
void ComputeHpSharkNewtonGpuLoop(const HpShark::LaunchParams &launchParams,
                                 cudaStream_t &stream,
                                 void *kernelArgs[]);

template <class SharkFloatParams>
void ComputeHpSharkNewtonSetup(const HpShark::LaunchParams &launchParams,
                               cudaStream_t &stream,
                               void *kernelArgs[]);

template <class SharkFloatParams, class... Windows>
CUDA_GLOBAL void HpSharkNewtonGpuLoop(HpSharkNewtonResults<SharkFloatParams> *combo,
                                      uint64_t *tempData,
                                      uint32_t sharedMemoryBytes,
                                      Windows... windows);

template <class SharkFloatParams>
CUDA_GLOBAL void HpSharkNewtonSetupKernel(HpSharkNewtonWorkspace<SharkFloatParams> *workspace,
                                          uint64_t *tempData);

} // namespace HpShark::NTT
