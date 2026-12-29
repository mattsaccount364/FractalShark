#include "../KernelHpSharkNewton_cu.h"

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template void ComputeHpSharkNewtonGpuLoop<SharkFloatParams>(                                        \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    template void ComputeHpSharkNewtonGpuLoop<SharkFloatParams, HpShark::NewtonWindow>(                \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    template void ComputeHpSharkNewtonSetup<SharkFloatParams>(                                          \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    /* end */

namespace HpShark::NTT {
#include "Slots.inc"
} // namespace HpShark::NTT

#undef ExplicitlyInstantiate
