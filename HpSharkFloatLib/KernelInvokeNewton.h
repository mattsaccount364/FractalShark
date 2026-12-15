#pragma once

#include "HpSharkFloat.h"
#include "LaunchParams.h"
#include <memory>

namespace HpShark {
template <class P> class ReferencePreparedTables;

// One session owns one numerical trajectory. Its prepared tables belong to
// the caller and may be reused sequentially across parameter corrections.
template <class P> class GpuNewtonSession {
    std::unique_ptr<HpSharkNewtonResults<P>> m_Results;
    LaunchParams m_Launch;

public:
    GpuNewtonSession(const LaunchParams &launch,
                     const HpSharkFloat<P> &real,
                     const HpSharkFloat<P> &imag,
                     ReferencePreparedTables<P> &tables);
    ~GpuNewtonSession();
    GpuNewtonSession(const GpuNewtonSession &) = delete;
    GpuNewtonSession &operator=(const GpuNewtonSession &) = delete;

    HpSharkNewtonResults<P> &
    GetResults()
    {
        return *m_Results;
    }
    void InvokeChunk(uint64_t count);
    // A failed chunk invalidates this trajectory. Only complete chunks may be published.
    [[nodiscard]] bool Advance(uint64_t count);
    void Publish();
};

template <class SharkFloatParams>
uint64_t EvaluateCriticalOrbitAndDerivs_GPU(const mpf_t cReal,
                                            const mpf_t cImag,
                                            uint64_t period,
                                            mpf_t outZReal,
                                            mpf_t outZImag,
                                            mpf_t outDzdcReal,
                                            mpf_t outDzdcImag,
                                            HDRFloat<double> &outD2Real,
                                            HDRFloat<double> &outD2Imag,
                                            const HpShark::LaunchParams &externalLaunchParams,
                                            ReferencePreparedTables<SharkFloatParams> *preparedTables,
                                            uint64_t startIter,
                                            bool (*shouldAbort)(),
                                            void (*onProgress)(uint64_t, void *),
                                            void *progressContext,
                                            uint64_t progressInterval);

template <class SharkFloatParams>
uint64_t EvaluateCriticalOrbitAndDerivs_GPU(const mpf_t cReal,
                                            const mpf_t cImag,
                                            uint64_t period,
                                            mpf_t outZReal,
                                            mpf_t outZImag,
                                            mpf_t outDzdcReal,
                                            mpf_t outDzdcImag,
                                            HDRFloat<double> &outD2Real,
                                            HDRFloat<double> &outD2Imag,
                                            const HpShark::LaunchParams &externalLaunchParams,
                                            uint32_t actualPrecisionLimbs,
                                            uint64_t startIter,
                                            bool (*shouldAbort)(),
                                            void (*onProgress)(uint64_t, void *),
                                            void *progressContext,
                                            uint64_t progressInterval);

} // namespace HpShark
