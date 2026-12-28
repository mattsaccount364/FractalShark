#pragma once

#include "CudaCrap.h"
#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <stdint.h>

namespace HpShark::NTT {

template <class SharkFloatParams>
void ComputeHpSharkReferenceGpuLoop(const HpShark::LaunchParams &launchParams,
                                    cudaStream_t &stream,
                                    void *kernelArgs[],
                                    bool capture);

template <class SharkFloatParams>
void ComputeHpSharkReferenceSetup(const HpShark::LaunchParams &launchParams,
                                  cudaStream_t &stream,
                                  void *kernelArgs[]);

template <class SharkFloatParams, bool capture>
CUDA_GLOBAL void HpSharkReferenceGpuLoop(HpSharkReferenceResults<SharkFloatParams> *combo,
                                         uint64_t *tempData,
                                         uint32_t sharedMemoryBytes);

template <class SharkFloatParams>
CUDA_GLOBAL void HpSharkReferenceSetupKernel(HpSharkReferenceWorkspace<SharkFloatParams> *workspace,
                                             uint64_t *tempData);

} // namespace HpShark::NTT
