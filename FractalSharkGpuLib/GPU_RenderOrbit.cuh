#pragma once

// Shared launch types and padded pixel layout for the main renderer and
// both LA counter widths. The host's orbit ownership stays in GPU_Render.cu.
#include "GPU_Render.h"
#include "LAstep.h"

#include "CudaDblflt.h"
#include "GPU_LAReference.h"

namespace FractalShark {

enum FractalSharkError : int32_t {
    Error1 = 10000,
    Error2,
    Error3,
    Error4,
    Error5,
    Error6,
    Error7,
    Error8,
    Error9,
};

// Every row includes padding up to the next whole thread block. Use the
// division and remainder form to avoid overflowing when rounding the width up.
static __device__ size_t
ConvertLocToIndex(size_t x, size_t y, size_t width)
{
    const auto roundedBlocks =
        width / GPURenderer::NB_THREADS_W + (width % GPURenderer::NB_THREADS_W != 0);
    const auto roundedWidth = roundedBlocks * GPURenderer::NB_THREADS_W;
    return y * roundedWidth + x;
}

} // namespace FractalShark
