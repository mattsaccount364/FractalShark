#pragma once

#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <memory>

namespace HpShark {
namespace NTT {
template <class P> class ReferencePreparedTables;

// One session owns one numerical trajectory. Its prepared tables belong to
// the caller and may be reused sequentially across parameter corrections.
template <class P> class GpuFeatureFinderSession {
    std::unique_ptr<HpSharkFeatureFinderResults<P>> m_Results;
    LaunchParams m_Launch;

public:
    GpuFeatureFinderSession(const LaunchParams &launch,
                            const HpSharkFloat<P> &real,
                            const HpSharkFloat<P> &imag,
                            ReferencePreparedTables<P> &tables);
    ~GpuFeatureFinderSession();
    GpuFeatureFinderSession(const GpuFeatureFinderSession &) = delete;
    GpuFeatureFinderSession &operator=(const GpuFeatureFinderSession &) = delete;

    HpSharkFeatureFinderResults<P> &
    GetResults()
    {
        return *m_Results;
    }
    void InvokeChunk(uint64_t count);
    // A failed chunk invalidates this trajectory. Only complete chunks may be published.
    [[nodiscard]] bool Advance(uint64_t count);
    void Publish();
};

} // namespace NTT

template <class SharkFloatParams>
uint64_t EvaluateCriticalOrbitAndDerivs_GPU(
    const mpf_t cReal,
    const mpf_t cImag,
    uint64_t period,
    mpf_t outZReal,
    mpf_t outZImag,
    mpf_t outDzdcReal,
    mpf_t outDzdcImag,
    FractalShark::HDRFloat<double> &outD2Real,
    FractalShark::HDRFloat<double> &outD2Imag,
    const HpShark::LaunchParams &externalLaunchParams,
    HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *preparedTables,
    uint64_t startIter,
    bool (*shouldAbort)(),
    void (*onProgress)(uint64_t, void *),
    void *progressContext);

template <class SharkFloatParams>
uint64_t EvaluateCriticalOrbitAndDerivs_GPU(const mpf_t cReal,
                                            const mpf_t cImag,
                                            uint64_t period,
                                            mpf_t outZReal,
                                            mpf_t outZImag,
                                            mpf_t outDzdcReal,
                                            mpf_t outDzdcImag,
                                            FractalShark::HDRFloat<double> &outD2Real,
                                            FractalShark::HDRFloat<double> &outD2Imag,
                                            const HpShark::LaunchParams &externalLaunchParams,
                                            uint32_t actualPrecisionLimbs,
                                            uint64_t startIter,
                                            bool (*shouldAbort)(),
                                            void (*onProgress)(uint64_t, void *),
                                            void *progressContext);

} // namespace HpShark
