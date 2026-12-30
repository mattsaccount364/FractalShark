#pragma once

#include "HDRFloat.h"
#include "LaunchParams.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace HpShark {

template <class SharkFloatParams> struct HpSharkFloat;

} // namespace HpShark

namespace FractalShark {
class BenchmarkTimer;
}
namespace HpShark {

class DebugGpuCombo;

} // namespace HpShark

namespace HpShark {
struct CaptureWindow;
template <class SharkFloatParams> struct HpSharkReferenceResults;

// The CPU orchestrator sees typed states but has no dependency on CUDA
// runtime headers. Both product engines checkpoint the same device layout.
namespace RefOrbitArithmetic {
template <class Results> void DownloadCaptureState(Results &state);
template <class Results> void UploadCaptureState(Results &state);
} // namespace RefOrbitArithmetic

namespace NTT {

template <class SharkFloatParams> class ReferencePreparedTables;

template <class SharkFloatParams>
std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> PrepareHpSharkReferenceTables(
    const HpShark::LaunchParams &launchParams,
    const HpSharkFloat<SharkFloatParams> &cReal,
    const HpSharkFloat<SharkFloatParams> &cImag,
    uint32_t actualPrecisionLimbs);

template <class SharkFloatParams>
std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> PrepareHpSharkReferenceTables(
    const HpShark::LaunchParams &launchParams,
    const HpSharkFloat<SharkFloatParams> &cReal,
    const HpSharkFloat<SharkFloatParams> &cImag,
    uint32_t actualPrecisionLimbs,
    uint32_t minFusedStages,
    uint32_t maxFusedStages);

template <class SharkFloatParams>
std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> PrepareHpSharkReferenceTables(
    const HpShark::LaunchParams &launchParams,
    const mpf_t cReal,
    const mpf_t cImag,
    uint32_t actualPrecisionLimbs);

template <class SharkFloatParams>
std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> PrepareHpSharkReferenceTables(
    const HpShark::LaunchParams &launchParams,
    const mpf_t cReal,
    const mpf_t cImag,
    uint32_t actualPrecisionLimbs,
    uint32_t minFusedStages,
    uint32_t maxFusedStages);

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>> InitHpSharkReferenceKernel(
    const HpShark::LaunchParams &launchParams,
    typename SharkFloatParams::Float hdrRadiusY,
    const mpf_t srcX,
    const mpf_t srcY,
    uint32_t actualPrecisionLimbs);

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>> InitHpSharkReferenceKernel(
    const HpShark::LaunchParams &launchParams,
    typename SharkFloatParams::Float hdrRadiusY,
    const HpSharkFloat<SharkFloatParams> &xNum,
    const HpSharkFloat<SharkFloatParams> &yNum,
    uint32_t actualPrecisionLimbs);

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>> InitHpSharkReferenceKernel(
    const HpShark::LaunchParams &launchParams,
    typename SharkFloatParams::Float hdrRadiusY,
    const HpSharkFloat<SharkFloatParams> &xNum,
    const HpSharkFloat<SharkFloatParams> &yNum,
    ReferencePreparedTables<SharkFloatParams> &preparedTables);

template <class SharkFloatParams>
void InvokeHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                                  HpSharkReferenceResults<SharkFloatParams> &results,
                                  uint64_t numIters,
                                  CaptureWindow *capture);

template <class SharkFloatParams>
void ShutdownHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                                    HpSharkReferenceResults<SharkFloatParams> &results,
                                    DebugGpuCombo *debugResults);

template <class SharkFloatParams> class GpuOrbitSession {
    std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>> m_Results;
    HpShark::LaunchParams m_LaunchParams;
    DebugGpuCombo *m_DebugResults;

    GpuOrbitSession(std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>> results,
                    const HpShark::LaunchParams &launchParams,
                    DebugGpuCombo *debugResults)
        : m_Results{std::move(results)}, m_LaunchParams{launchParams}, m_DebugResults{debugResults}
    {
    }

public:
    GpuOrbitSession(const HpShark::LaunchParams &launchParams,
                    typename SharkFloatParams::Float hdrRadiusY,
                    const mpf_t srcX,
                    const mpf_t srcY,
                    uint32_t actualPrecisionLimbs,
                    DebugGpuCombo *debugResults)
        : GpuOrbitSession{InitHpSharkReferenceKernel<SharkFloatParams>(
                              launchParams, hdrRadiusY, srcX, srcY, actualPrecisionLimbs),
                          launchParams,
                          debugResults}
    {
    }

    GpuOrbitSession(const HpShark::LaunchParams &launchParams,
                    typename SharkFloatParams::Float hdrRadiusY,
                    const HpSharkFloat<SharkFloatParams> &xNum,
                    const HpSharkFloat<SharkFloatParams> &yNum,
                    ReferencePreparedTables<SharkFloatParams> &preparedTables,
                    DebugGpuCombo *debugResults)
        : GpuOrbitSession{InitHpSharkReferenceKernel<SharkFloatParams>(
                              launchParams, hdrRadiusY, xNum, yNum, preparedTables),
                          launchParams,
                          debugResults}
    {
    }

    GpuOrbitSession(const HpShark::LaunchParams &launchParams,
                    typename SharkFloatParams::Float hdrRadiusY,
                    const HpSharkFloat<SharkFloatParams> &xNum,
                    const HpSharkFloat<SharkFloatParams> &yNum,
                    uint32_t actualPrecisionLimbs,
                    DebugGpuCombo *debugResults)
        : GpuOrbitSession{InitHpSharkReferenceKernel<SharkFloatParams>(
                              launchParams, hdrRadiusY, xNum, yNum, actualPrecisionLimbs),
                          launchParams,
                          debugResults}
    {
    }

    ~GpuOrbitSession()
    {
        ShutdownHpSharkReferenceKernel<SharkFloatParams>(m_LaunchParams, *m_Results, m_DebugResults);
    }

    GpuOrbitSession(const GpuOrbitSession &) = delete;
    GpuOrbitSession &operator=(const GpuOrbitSession &) = delete;
    GpuOrbitSession(GpuOrbitSession &&) = delete;
    GpuOrbitSession &operator=(GpuOrbitSession &&) = delete;

    void
    InvokeRenderChunk(uint64_t numIters)
    {
        InvokeChunk(numIters);
    }

    void
    InvokeChunk(uint64_t numIters)
    {
        InvokeHpSharkReferenceKernel<SharkFloatParams>(m_LaunchParams, *m_Results, numIters, nullptr);
    }

    // Only the requested windows and their count cross back to the
    // host. Use DownloadCaptureState for an explicit batch checkpoint.
    size_t
    Capture(uint64_t count, CaptureWindow *output)
    {
        InvokeHpSharkReferenceKernel<SharkFloatParams>(m_LaunchParams, *m_Results, count, output);
        return static_cast<size_t>(m_Results->OutputIterCount);
    }

    HpSharkReferenceResults<SharkFloatParams> &
    GetResults()
    {
        return *m_Results;
    }

    const HpSharkReferenceResults<SharkFloatParams> &
    GetResults() const
    {
        return *m_Results;
    }
};

template <class SharkFloatParams>
void InvokeHpSharkReferenceKernelCorrectness(const HpShark::LaunchParams &launchParams,
                                             FractalShark::BenchmarkTimer &timer,
                                             HpSharkReferenceResults<SharkFloatParams> &results,
                                             DebugGpuCombo *debugResults);

template <class SharkFloatParams>
void InvokeHpSharkReferenceKernelCorrectness(const HpShark::LaunchParams &launchParams,
                                             FractalShark::BenchmarkTimer &timer,
                                             HpSharkReferenceResults<SharkFloatParams> &results,
                                             DebugGpuCombo *debugResults,
                                             ReferencePreparedTables<SharkFloatParams> &preparedTables);

} // namespace NTT
} // namespace HpShark
