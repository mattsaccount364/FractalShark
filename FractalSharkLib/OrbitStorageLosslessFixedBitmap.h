#pragma once

#include "OrbitStorageWords.h"

namespace FractalShark::OrbitStorage::Blocks {

// Round a signed 128-bit product by adding half a quantum and taking
// the arithmetic quotient. Only the low 64 result bits are needed.
// The unsigned shifts also define carry and wrap at negative products.
template <unsigned Shift>
CUDA_CRAP inline uint64_t
Product(int64_t a, int64_t b)
{
#if defined(__CUDA_ARCH__)
    const uint64_t hi = static_cast<uint64_t>(__mul64hi(a, b));
    const uint64_t lo = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
#elif defined(_MSC_VER)
    int64_t high;
    const uint64_t lo = static_cast<uint64_t>(_mul128(a, b, &high));
    const uint64_t hi = static_cast<uint64_t>(high);
#else
    const auto value = static_cast<__int128>(a) * b;
    const uint64_t hi = static_cast<uint64_t>(value >> 64);
    const uint64_t lo = static_cast<uint64_t>(value);
#endif
    return ((hi << (64 - Shift)) | (lo >> Shift)) + ((lo >> (Shift - 1)) & 1);
}

template <class F>
CUDA_CRAP inline int64_t
Quantize(F value)
{
    // Keep the fixed predictor in its bounded orbit domain. A larger
    // escape value retains its corrected double words, but resets the
    // predictor coordinate rather than risking an out-of-range cast.
    if ((Bits(value) & ~Format<F>::SignBit) > Bits(F{2}))
        return 0;
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same_v<F, float>)
        return __float2ll_rn(value * static_cast<F>(Scale));
    else
        return __double2ll_rn(value * Scale);
#else
    return static_cast<int64_t>(std::nearbyint(value * static_cast<F>(Scale)));
#endif
}

// A corrected coordinate locates the true state within a rounding interval.
// Keep an already correct estimate. Otherwise approach the interval from
// the prediction side, staying two grid units inside its boundary. The
// spacing on the lower side of an exact power of two is half the upper one.
// This affects only future prediction. The returned words are always exact.
template <class F>
CUDA_CRAP inline int64_t
Adjust(int64_t state, F prediction, F actual)
{
    if (Bits(prediction) == Bits(actual))
        return state;
    const auto magnitude = Bits(actual) & ~Format<F>::SignBit;
    if (magnitude > Bits(F{2}))
        return 0;
    const auto center = Quantize(actual);
    int shift = static_cast<int>(magnitude >> Format<F>::FractionWidth) - Format<F>::Bias +
                static_cast<int>(FractionBits) - Format<F>::FractionWidth - 1;
    if (!(magnitude & Format<F>::FractionMask) && (Bits(prediction) & ~Format<F>::SignBit) < magnitude)
        --shift;
    if (shift <= 1)
        return center;
    const int64_t offset = (int64_t{1} << shift) - 2;
    return prediction > actual ? center + offset : center - offset;
}

// Extra fractional bits retain the prediction between
// samples. Convert directly to the publication width to avoid double rounding.
template <class F>
CUDA_CRAP inline void
PredictFixed(F &x, F &y, int64_t &qx, int64_t &qy, const Center &c)
{
    const uint64_t oldX = static_cast<uint64_t>(qx), oldY = static_cast<uint64_t>(qy);
    qx = static_cast<int64_t>(
        Product<FractionBits>(static_cast<int64_t>(oldX + oldY), static_cast<int64_t>(oldX - oldY)) +
        static_cast<uint64_t>(c.FixedX));
    qy = static_cast<int64_t>(
        Product<FractionBits - 1>(static_cast<int64_t>(oldX), static_cast<int64_t>(oldY)) +
        static_cast<uint64_t>(c.FixedY));
    x = static_cast<F>(qx) * static_cast<F>(1.0 / Scale);
    y = static_cast<F>(qy) * static_cast<F>(1.0 / Scale);
}

} // namespace FractalShark::OrbitStorage::Blocks
