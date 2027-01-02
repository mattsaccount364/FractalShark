#pragma once

#include "HpSharkFloat.h"
#include "LaunchParams.h"

#include <cstdint>
#include <memory>

namespace HpShark {

// A nonzero component has magnitude in [Leading, Leading+1) * 2^(Exponent-64).
// Zero is exact. Keeping both components avoids multiplying a loose max-norm
// estimate by sqrt(2) millions of times in the error recurrence.
struct FeatureFinderHead {
    uint64_t Leading;
    int64_t Exponent;
};

struct FeatureFinderObservation {
    FeatureFinderHead X;
    FeatureFinderHead Y;
    FeatureFinderHead Dx;
    FeatureFinderHead Dy;
    // The device-to-host row packs two binary64 words and two 32-bit
    // exponents without a padding word per HDR component. Keep this order
    // shared by both writers. Consumers use HDRFloat to read the values.
    double Qx;
    double Qy;
    int32_t Ex;
    int32_t Ey;

    template <class T>
    CUDA_CRAP static FeatureFinderObservation
    Capture(FeatureFinderHead x,
            FeatureFinderHead y,
            FeatureFinderHead dx,
            FeatureFinderHead dy,
            const T &qx,
            const T &qy)
    {
        return {x, y, dx, dy, qx.getMantissa(), qy.getMantissa(), qx.getExp(), qy.getExp()};
    }

    CUDA_CRAP FractalShark::HDRFloat<double>
    CurvatureReal() const
    {
        return {Ex, Qx};
    }
    CUDA_CRAP FractalShark::HDRFloat<double>
    CurvatureImag() const
    {
        return {Ey, Qy};
    }
};

// First is a one-based offset. Setting it beyond the launch length disables
// early exits. Only the hierarchical specialization receives this device view.
struct FeatureFinderWindow {
    FeatureFinderObservation *Rows;
    uint32_t First;
    int32_t ReturnExponent;
};

#if defined(__CUDACC__)
namespace RefOrbitArithmetic {

template <class P>
__device__ inline FeatureFinderHead
ObserveHead(const HpSharkFloat<P> &value)
{
    constexpr int top = P::GlobalNumUint32 - 1;
    const auto high = value.Digits[top];
    return {high ? (uint64_t(high) << 32) | value.Digits[top - 1] : uint64_t{},
            int64_t(value.Exponent) + 32LL * P::GlobalNumUint32};
}

// All blocks see the same immutable, normalized state after the arithmetic
// grid barrier. Only the leader emits a row. The next update cannot overwrite
// Z until every thread has finished staging its inputs.
template <class P>
__device__ inline bool
ObserveFeatureFinder(const HpSharkFeatureFinderResults<P> &state,
                     uint32_t step,
                     FeatureFinderWindow window)
{
    const auto x = ObserveHead(state.ZReal);
    const auto y = ObserveHead(state.ZImag);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        window.Rows[step] = FeatureFinderObservation::Capture(
            x, y, ObserveHead(state.DzdcReal), ObserveHead(state.DzdcImag), state.D2Real, state.D2Imag);
    }
    return step + 1 >= window.First && (!x.Leading || x.Exponent <= window.ReturnExponent) &&
           (!y.Leading || y.Exponent <= window.ReturnExponent);
}
} // namespace RefOrbitArithmetic
#endif

// The host owns the endpoint. Zero means a fresh critical orbit. A positive
// index always transfers all three components from the same parameter.
struct FeatureFinderEndpoint {
    mpf_t &X;
    mpf_t &Y;
    mpf_t &Dx;
    mpf_t &Dy;
    FractalShark::HDRFloat<double> &Qx;
    FractalShark::HDRFloat<double> &Qy;
};

template <class P> class FeatureFinderHierarchicalSession {
public:
    FeatureFinderHierarchicalSession(
        const mpf_t cx, const mpf_t cy, uint32_t active, uint64_t remaining, OrbitProduct product);
    ~FeatureFinderHierarchicalSession();
    FeatureFinderHierarchicalSession(const FeatureFinderHierarchicalSession &) = delete;
    FeatureFinderHierarchicalSession &operator=(const FeatureFinderHierarchicalSession &) = delete;

    OrbitProduct Product() const;
    void Restore(uint64_t index, FeatureFinderEndpoint point);
    // The device retains the full endpoint. Only a return, a checkpoint or
    // the end of a stage needs a Download. A short successful batch ends
    // immediately after a small Z, before another expensive multiply.
    uint32_t Advance(uint32_t count,
                     uint32_t first,
                     int32_t returnExponent,
                     FeatureFinderObservation *host);
    void Download(FeatureFinderEndpoint point);

private:
    struct Storage;
    std::unique_ptr<Storage> m_Storage;
};

} // namespace HpShark
