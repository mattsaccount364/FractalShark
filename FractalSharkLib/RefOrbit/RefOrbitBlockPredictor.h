#pragma once

#include "RefOrbit/RefOrbitBlockWords.h"

namespace FractalShark {

// Round a signed 128-bit product by adding half a quantum and taking
// the arithmetic quotient. Only the low 64 result bits are needed.
// The unsigned shifts also define carry and wrap at negative products.
template <unsigned Shift>
CUDA_CRAP inline uint64_t
RefOrbitFixedProduct(int64_t a, int64_t b)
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
QuantizeRefOrbitComponent(F value)
{
    // Keep the fixed predictor in its bounded orbit domain. A larger
    // escape value retains its corrected double words, but resets the
    // predictor coordinate rather than risking an out-of-range cast.
    if ((RefOrbitWordBits(value) & ~RefOrbitWordFormat<F>::SignBit) > RefOrbitWordBits(F{2}))
        return 0;
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same_v<F, float>)
        return __float2ll_rn(value * static_cast<F>(RefOrbitFixedScale));
    else
        return __double2ll_rn(value * RefOrbitFixedScale);
#else
    return static_cast<int64_t>(std::nearbyint(value * static_cast<F>(RefOrbitFixedScale)));
#endif
}

// A corrected coordinate locates the true state within a rounding interval.
// Keep an already correct estimate. Otherwise approach the interval from
// the prediction side, staying two grid units inside its boundary. The
// spacing on the lower side of an exact power of two is half the upper one.
// This affects only future prediction. The returned words are always exact.
template <class F>
CUDA_CRAP inline int64_t
AdjustRefOrbitFixedPrediction(int64_t state, F prediction, F actual)
{
    if (RefOrbitWordBits(prediction) == RefOrbitWordBits(actual))
        return state;
    const auto magnitude = RefOrbitWordBits(actual) & ~RefOrbitWordFormat<F>::SignBit;
    if (magnitude > RefOrbitWordBits(F{2}))
        return 0;
    const auto center = QuantizeRefOrbitComponent(actual);
    int shift = static_cast<int>(magnitude >> RefOrbitWordFormat<F>::FractionWidth) -
                RefOrbitWordFormat<F>::Bias + static_cast<int>(RefOrbitFixedFractionBits) -
                RefOrbitWordFormat<F>::FractionWidth - 1;
    if (!(magnitude & RefOrbitWordFormat<F>::FractionMask) &&
        (RefOrbitWordBits(prediction) & ~RefOrbitWordFormat<F>::SignBit) < magnitude)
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
PredictRefOrbitFixed(F &x, F &y, int64_t &qx, int64_t &qy, const RefOrbitPredictorCenter &c)
{
    const uint64_t oldX = static_cast<uint64_t>(qx), oldY = static_cast<uint64_t>(qy);
    qx = static_cast<int64_t>(RefOrbitFixedProduct<RefOrbitFixedFractionBits>(
                                  static_cast<int64_t>(oldX + oldY), static_cast<int64_t>(oldX - oldY)) +
                              static_cast<uint64_t>(c.FixedX));
    qy = static_cast<int64_t>(RefOrbitFixedProduct<RefOrbitFixedFractionBits - 1>(
                                  static_cast<int64_t>(oldX), static_cast<int64_t>(oldY)) +
                              static_cast<uint64_t>(c.FixedY));
    x = static_cast<F>(qx) * static_cast<F>(1.0 / RefOrbitFixedScale);
    y = static_cast<F>(qy) * static_cast<F>(1.0 / RefOrbitFixedScale);
}

// Do not let the CUDA compilation unit's fast-math setting flush a
// subnormal input or result of a predictor operation.
CUDA_CRAP inline float
RefOrbitMultiplyAdd(float x, float y, float z)
{
#if defined(__CUDA_ARCH__)
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(x), "f"(y), "f"(z));
    return result;
#else
    return std::fma(x, y, z);
#endif
}

CUDA_CRAP inline float
DoubleRefOrbitComponent(float x)
{
#if defined(__CUDA_ARCH__)
    float result;
    asm("add.rn.f32 %0, %1, %1;" : "=f"(result) : "f"(x));
    return result;
#else
    return x + x;
#endif
}

CUDA_CRAP inline double
RefOrbitMultiplyAdd(double x, double y, double z)
{
#if defined(__CUDA_ARCH__)
    return __fma_rn(x, y, z);
#else
    return std::fma(x, y, z);
#endif
}

// Keep the original x live for the imaginary update. The same predictor
// is shared by the byte and bitmap representations at the published width.
template <class F>
CUDA_CRAP inline void
PredictRefOrbitFma(F &x, F &y, const RefOrbitPredictorCenter &c)
{
    if constexpr (std::is_same_v<F, float>) {
        const auto twiceX = DoubleRefOrbitComponent(x);
        x = RefOrbitMultiplyAdd(x, x, RefOrbitMultiplyAdd(-y, y, c.SingleX));
        y = RefOrbitMultiplyAdd(twiceX, y, c.SingleY);
    } else {
        const auto oldX = x;
        x = RefOrbitMultiplyAdd(x, x, RefOrbitMultiplyAdd(-y, y, c.X));
        y = RefOrbitMultiplyAdd(oldX + oldX, y, c.Y);
    }
}

// A clear bit means that both predicted coordinates already have their
// exact published words. Both bitmap methods use one bit per transition.
CUDA_CRAP_BOTH inline constexpr bool
RefOrbitHasCorrectionMask(RefOrbitStorageMode method)
{
    return method == RefOrbitStorageMode::LosslessFmaBitmap ||
           method == RefOrbitStorageMode::LosslessFixedBitmap;
}

CUDA_CRAP_BOTH inline constexpr uint32_t
RefOrbitMaskWords(RefOrbitStorageMode method, uint32_t blockSize)
{
    return RefOrbitHasCorrectionMask(method) ? (blockSize + 63) / 64 : 0;
}

CUDA_CRAP inline bool
RefOrbitNeedsCorrection(const RefOrbitBlockView &view, uint64_t start, uint32_t offset, uint64_t &mask)
{
    // Bit zero describes the first transition after the anchor. A random
    // jump restarts at that anchor, including the first mask word.
    const auto bit = offset - 1;
    if (!(bit % 64))
        mask = view.Words[start + bit / 64];
    const bool corrected = (mask & 1) != 0;
    mask >>= 1;
    return corrected;
}

// Both encoder and decoder advance the predictor from the last exact sample.
template <class F> struct RefOrbitBlockPredictor {
    F X{}, Y{};
    int64_t Qx{}, Qy{};

    CUDA_CRAP void
    Start(F x, F y, RefOrbitStorageMode method)
    {
        X = x;
        Y = y;
        if (method == RefOrbitStorageMode::LosslessFixedBitmap) {
            Qx = QuantizeRefOrbitComponent(x);
            Qy = QuantizeRefOrbitComponent(y);
        }
    }

    CUDA_CRAP void
    Predict(const RefOrbitPredictorCenter &c, RefOrbitStorageMode method)
    {
        if (method == RefOrbitStorageMode::LosslessFixedBitmap) {
            PredictRefOrbitFixed(X, Y, Qx, Qy, c);
        } else {
            PredictRefOrbitFma(X, Y, c);
        }
    }

    CUDA_CRAP void
    Correct(F x, F y, RefOrbitStorageMode method)
    {
        if (method == RefOrbitStorageMode::LosslessFixedBitmap) {
            Qx = AdjustRefOrbitFixedPrediction(Qx, X, x);
            Qy = AdjustRefOrbitFixedPrediction(Qy, Y, y);
        }
        X = x;
        Y = y;
    }
};

} // namespace FractalShark
