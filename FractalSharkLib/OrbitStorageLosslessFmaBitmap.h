#pragma once

#include "OrbitStorageLosslessFma.h"

namespace FractalShark::OrbitStorage::Blocks {

// A clear bit means that both predicted coordinates already have their
// exact published words. Both bitmap methods use one bit per transition.
CUDA_CRAP_BOTH inline constexpr bool
HasMask(Mode method)
{
    return method == Mode::LosslessFmaBitmap || method == Mode::LosslessFixedBitmap;
}

CUDA_CRAP_BOTH inline constexpr uint32_t
MaskWords(Mode method, uint32_t blockSize)
{
    return HasMask(method) ? (blockSize + 63) / 64 : 0;
}

CUDA_CRAP inline bool
NeedsCorrection(const View &view, uint64_t start, uint32_t offset, uint64_t &mask)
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

} // namespace FractalShark::OrbitStorage::Blocks
