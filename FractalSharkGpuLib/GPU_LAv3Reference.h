#pragma once
#include "GPU_LAReference.h"

namespace FractalShark::LAv3 {
// The descriptor and its allocations remain owned by the renderer. A stage
// index selects a logical run of rows followed by one reference sentinel.
template <class Reference> struct Table {
    const Reference &source;

    template <class I>
    CUDA_CRAP const auto &
    Row(I stage, I slot) const
    {
        return source.GetRow(source.getLAIndex(stage) + slot);
    }

    template <class I>
    CUDA_CRAP I
    Fallback(I stage, I slot, I denseNext) const
    {
        return source.NextAt(source.getLAIndex(stage) + slot, denseNext);
    }
};
} // namespace FractalShark::LAv3
