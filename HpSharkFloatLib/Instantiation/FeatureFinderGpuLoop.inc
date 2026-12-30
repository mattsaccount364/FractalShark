#include "../KernelHpSharkFeatureFinder_cu.h"

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template void ComputeHpSharkFeatureFinderGpuLoop<SharkFloatParams>(                                 \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    template void ComputeHpSharkFeatureFinderGpuLoop<SharkFloatParams, HpShark::FeatureFinderWindow>(   \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    template void ComputeHpSharkFeatureFinderSetup<SharkFloatParams>(                                   \
        const HpShark::LaunchParams &launchParams, cudaStream_t &stream, void *kernelArgs[]);           \
    /* end */

namespace HpShark::NTT {
#include "Slots.inc"
} // namespace HpShark::NTT

#undef ExplicitlyInstantiate
