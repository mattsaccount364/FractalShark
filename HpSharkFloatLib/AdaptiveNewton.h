#pragma once

#include "HpSharkFloat.h"
#include "LaunchParams.h"

#include <cstdint>
#include <memory>

namespace HpShark {

// A nonzero component has magnitude in [Leading, Leading+1) * 2^(Exponent-64).
// Zero is exact. Keeping both components avoids multiplying a loose max-norm
// estimate by sqrt(2) millions of times in the error recurrence.
struct NewtonHead {
    uint64_t Leading;
    int64_t Exponent;
};

struct NewtonObservation {
    NewtonHead X;
    NewtonHead Y;
    NewtonHead Dx;
    NewtonHead Dy;
    double Qx;
    double Qy;
    int32_t Ex;
    int32_t Ey;
};

// First is a one-based offset. Setting it beyond the launch length disables
// early exits. Only the adaptive specialization receives this device view.
struct NewtonWindow {
    NewtonObservation *Rows;
    uint32_t First;
    int32_t ReturnExponent;
};

#if defined(__CUDACC__)
namespace OrbitArithmetic {

template <class P>
__device__ inline NewtonHead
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
ObserveNewton(const HpSharkNewtonResults<P> &state, uint32_t step, NewtonWindow window)
{
    const auto x = ObserveHead(state.ZReal);
    const auto y = ObserveHead(state.ZImag);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        window.Rows[step] = {x,
                             y,
                             ObserveHead(state.DzdcReal),
                             ObserveHead(state.DzdcImag),
                             state.D2Real.getMantissa(),
                             state.D2Imag.getMantissa(),
                             state.D2Real.getExp(),
                             state.D2Imag.getExp()};
    }
    return step + 1 >= window.First && (!x.Leading || x.Exponent <= window.ReturnExponent) &&
           (!y.Leading || y.Exponent <= window.ReturnExponent);
}
} // namespace OrbitArithmetic
#endif

// The host owns the endpoint. Zero means a fresh critical orbit. A positive
// index always transfers all three components from the same parameter.
struct NewtonEndpoint {
    mpf_t &X;
    mpf_t &Y;
    mpf_t &Dx;
    mpf_t &Dy;
    FractalShark::HDRFloat<double> &Qx;
    FractalShark::HDRFloat<double> &Qy;
};

template <class P> class AdaptiveNewtonSession {
public:
    AdaptiveNewtonSession(
        const mpf_t cx, const mpf_t cy, uint32_t active, uint64_t remaining, OrbitProduct product);
    ~AdaptiveNewtonSession();
    AdaptiveNewtonSession(const AdaptiveNewtonSession &) = delete;
    AdaptiveNewtonSession &operator=(const AdaptiveNewtonSession &) = delete;

    OrbitProduct Product() const;
    void Restore(uint64_t index, NewtonEndpoint point);
    // The device retains the full endpoint. Only a return, a checkpoint or
    // the end of a stage needs a Download. A short successful batch ends
    // immediately after a small Z, before another expensive multiply.
    uint32_t Advance(uint32_t count, uint32_t first, int32_t returnExponent, NewtonObservation *host);
    void Download(NewtonEndpoint point);

private:
    struct Storage;
    std::unique_ptr<Storage> m_Storage;
};

} // namespace HpShark
