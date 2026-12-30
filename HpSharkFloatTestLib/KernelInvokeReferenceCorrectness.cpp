#include "BenchmarkTimer.h"
#include "Exceptions.h"
#include "HpSharkFloat.h"
#include "KernelInvoke.h"
#include "KernelInvokeFeatureFinder.h"
#include "KernelInvokeReferenceSetup.h"

#include <cuda_runtime.h>
#include <sstream>

namespace HpShark::NTT {

template <class SharkFloatParams>
void
InvokeHpSharkReferenceKernelCorrectness(const HpShark::LaunchParams &launchParams,
                                        FractalShark::BenchmarkTimer &timer,
                                        HpSharkReferenceResults<SharkFloatParams> &results,
                                        DebugGpuCombo *debugResults)
{
    auto preparedTables = PrepareHpSharkReferenceTables<SharkFloatParams>(
        launchParams, results.CReal, results.CImag, SharkFloatParams::GlobalNumUint32);
    InvokeHpSharkReferenceKernelCorrectness(launchParams, timer, results, debugResults, *preparedTables);
}

template <class SharkFloatParams>
void
InvokeHpSharkReferenceKernelCorrectness(const HpShark::LaunchParams &launchParams,
                                        FractalShark::BenchmarkTimer &timer,
                                        HpSharkReferenceResults<SharkFloatParams> &results,
                                        DebugGpuCombo *debugResults,
                                        ReferencePreparedTables<SharkFloatParams> &preparedTables)
{
    // The single-step harness seeds a nonzero z with a zero slope, in
    // contrast to a fresh endpoint solve. Keep the legacy test result layout.
    auto session = [&]() {
        if constexpr (SharkFloatParams::EnableFeatureFinder)
            return GpuFeatureFinderSession<SharkFloatParams>{
                launchParams, results.CReal, results.CImag, preparedTables};
        else
            return GpuOrbitSession<SharkFloatParams>{launchParams,
                                                     results.RadiusY,
                                                     results.CReal,
                                                     results.CImag,
                                                     preparedTables,
                                                     debugResults};
    }();
    auto &sessionResults = session.GetResults();
    sessionResults.ZReal = results.ZReal;
    sessionResults.ZImag = results.ZImag;

    const cudaError_t copyResult = cudaMemcpy(
        sessionResults.DeviceResults, &sessionResults, sizeof(sessionResults), cudaMemcpyHostToDevice);
    if (copyResult != cudaSuccess) {
        std::ostringstream message;
        message << "cudaMemcpy(reference correctness input H2D) failed: "
                << cudaGetErrorString(copyResult) << " (code " << static_cast<int>(copyResult) << ')';
        throw FractalShark::FractalSharkSeriousException(message.str());
    }

    {
        FractalShark::ScopedBenchmarkStopper stopper{timer};
        session.InvokeChunk(1);
    }

    results.ZReal = sessionResults.ZReal;
    results.ZImag = sessionResults.ZImag;
    if constexpr (SharkFloatParams::EnableFeatureFinder) {
        results.PeriodicityStatus = PeriodicityResult::Continue;
        if (debugResults) {
            if constexpr (HpShark::DebugChecksums) {
                constexpr size_t count = static_cast<size_t>(DebugStatePurpose::NumPurposes);
                debugResults->States.resize(count);
                HpShark::RefOrbitArithmetic::CheckCuda(
                    cudaMemcpy(debugResults->States.data(),
                               &sessionResults.DeviceDebugStorage[HpShark::AdditionalChecksumsOffset],
                               count * sizeof(DebugStateRaw),
                               cudaMemcpyDeviceToHost),
                    "Newton checksums");
            }
            if constexpr (HpShark::DebugGlobalState) {
                debugResults->MultiplyCounts.resize(SharkFloatParams::NumDebugMultiplyCounts);
                HpShark::RefOrbitArithmetic::CheckCuda(
                    cudaMemcpy(debugResults->MultiplyCounts.data(),
                               &sessionResults.DeviceDebugStorage[HpShark::AdditionalDebugCountsOffset],
                               SharkFloatParams::NumDebugMultiplyCounts * sizeof(DebugGlobalCountRaw),
                               cudaMemcpyDeviceToHost),
                    "Newton debug counters");
            }
        }
    } else {
        results.PeriodicityStatus = sessionResults.PeriodicityStatus;
    }
    results.OutputIterCount = sessionResults.OutputIterCount;
}

#define ExplicitlyInstantiate(SharkFloatParams)                                                         \
    template void InvokeHpSharkReferenceKernelCorrectness<SharkFloatParams>(                            \
        const HpShark::LaunchParams &,                                                                  \
        FractalShark::BenchmarkTimer &,                                                                 \
        HpSharkReferenceResults<SharkFloatParams> &,                                                    \
        DebugGpuCombo *);                                                                               \
    template void InvokeHpSharkReferenceKernelCorrectness<SharkFloatParams>(                            \
        const HpShark::LaunchParams &,                                                                  \
        FractalShark::BenchmarkTimer &,                                                                 \
        HpSharkReferenceResults<SharkFloatParams> &,                                                    \
        DebugGpuCombo *,                                                                                \
        ReferencePreparedTables<SharkFloatParams> &);

ExplicitInstantiateAll();
ExplicitlyInstantiate(SharkParamsFeatureFinder1);

#undef ExplicitlyInstantiate

} // namespace HpShark::NTT
