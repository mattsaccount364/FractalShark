#pragma once

#include <cmath>
#include <type_traits>

namespace FractalShark {

// Credit only finite physical pixel candidates with |z|² < 4. Equality stops
// even on the bounded critical orbit of -2. AT and LA validity gates decide
// whether to try a block. The decoded endpoint still has to pass this test.
// Reference generation controls how many samples are available independently.
inline constexpr int PixelBailoutSquared = 4;

template <class T>
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool
    FinitePixelComponent(T x)
{
#ifdef __CUDA_ARCH__
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Normalized expansions are ordered lexicographically, even when rounding the
// leading component alone would put the result exactly on the boundary.
template <class T>
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool
    WithinPixelBailout(T head, T tail)
{
    return FinitePixelComponent(head) && FinitePixelComponent(tail) &&
           (head < PixelBailoutSquared || (head == PixelBailoutSquared && tail < 0));
}

template <class T>
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool
    WithinPixelBailout(const T &squared)
{
    if constexpr (requires { squared.getMantissa(); }) {
        // HDR callers reduce the norm first. Cancellation can leave a zero
        // mantissa with a stale exponent, so recognize zero before ordering.
        const auto m = squared.getMantissa();
        if constexpr (requires { m.d.head; }) {
            if (!FinitePixelComponent(m.d.head) || !FinitePixelComponent(m.d.tail))
                return false;
        } else if (!FinitePixelComponent(m))
            return false;
        return m == std::remove_cvref_t<decltype(m)>{} ||
               squared.compareToBothPositiveReduced(T{static_cast<float>(PixelBailoutSquared)}) < 0;
    } else if constexpr (requires {
                             squared.head();
                             squared.tail();
                         }) {
        return WithinPixelBailout(squared.head(), squared.tail());
    } else {
        // The ordered comparison also rejects a NaN or positive infinite norm.
        return squared < T{PixelBailoutSquared};
    }
}

} // namespace FractalShark
