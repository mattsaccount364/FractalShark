#pragma once

#include "OrbitStorageWords.h"

namespace FractalShark::OrbitStorage::Blocks {

// Do not let the CUDA compilation unit's fast-math setting flush a
// subnormal input or result of a predictor operation.
CUDA_CRAP inline float
MultiplyAdd(float x, float y, float z)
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
Twice(float x)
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
MultiplyAdd(double x, double y, double z)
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
PredictFma(F &x, F &y, const Center &c)
{
    if constexpr (std::is_same_v<F, float>) {
        const auto twiceX = Twice(x);
        x = MultiplyAdd(x, x, MultiplyAdd(-y, y, c.SingleX));
        y = MultiplyAdd(twiceX, y, c.SingleY);
    } else {
        const auto oldX = x;
        x = MultiplyAdd(x, x, MultiplyAdd(-y, y, c.X));
        y = MultiplyAdd(oldX + oldX, y, c.Y);
    }
}

} // namespace FractalShark::OrbitStorage::Blocks
