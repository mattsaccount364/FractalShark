#include "../KernelInvokeReferencePerf_cu.h"
#include "../RefOrbitDevice.h"

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>                                 \
    InitHpSharkReferenceKernel<SharkFloatParams>(const HpShark::LaunchParams &launchParams,             \
                                                 const typename SharkFloatParams::Float hdrRadiusY,     \
                                                 const mpf_t,                                           \
                                                 const mpf_t,                                           \
                                                 uint32_t);                                             \
    template std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>                                 \
    InitHpSharkReferenceKernel<SharkFloatParams>(const HpShark::LaunchParams &launchParams,             \
                                                 const typename SharkFloatParams::Float hdrRadiusY,     \
                                                 const HpSharkFloat<SharkFloatParams> &xNum,            \
                                                 const HpSharkFloat<SharkFloatParams> &yNum,            \
                                                 uint32_t);                                             \
    template std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>                                 \
    InitHpSharkReferenceKernel<SharkFloatParams>(                                                       \
        const HpShark::LaunchParams &launchParams,                                                      \
        const typename SharkFloatParams::Float hdrRadiusY,                                              \
        const HpSharkFloat<SharkFloatParams> &xNum,                                                     \
        const HpSharkFloat<SharkFloatParams> &yNum,                                                     \
        ReferencePreparedTables<SharkFloatParams> &preparedTables);                                     \
    template void InvokeHpSharkReferenceKernel<SharkFloatParams>(                                       \
        const HpShark::LaunchParams &launchParams,                                                      \
        HpSharkReferenceResults<SharkFloatParams> &results,                                             \
        uint64_t numIters, CaptureWindow *capture);                                                     \
    template void ShutdownHpSharkReferenceKernel<SharkFloatParams>(                                     \
        const HpShark::LaunchParams &launchParams,                                                      \
        HpSharkReferenceResults<SharkFloatParams> &results,                                             \
        DebugGpuCombo *debugResults);                                                                   \
    /* end */

namespace HpShark::NTT {
#include "Slots.inc"
} // namespace HpShark::NTT

#undef ExplicitlyInstantiate

// Bind the same checkpoint operations for Direct and NTT. Only the CUDA
// translation unit needs the definition of the device transfer functions.
#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template void DownloadCaptureState(HpSharkReferenceResults<SharkFloatParams> &);                   \
    template void UploadCaptureState(HpSharkReferenceResults<SharkFloatParams> &);                     \
    /* end */

namespace HpShark::RefOrbitArithmetic {
#include "Slots.inc"
} // namespace HpShark::RefOrbitArithmetic

#undef ExplicitlyInstantiate
