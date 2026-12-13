#pragma once
#include "GPU_LAReference.h"

namespace FractalShark::LAv3 {
// The descriptor and its allocations remain owned by the renderer. A stage
// index selects a contiguous run of rows followed by one reference sentinel.
template <class Reference> struct Table {
    const Reference &source;

    template <class I>
    CUDA_CRAP const auto &
    Row(I stage, I slot) const
    {
        return source.Rows()[source.getLAIndex(stage) + slot];
    }
};
} // namespace FractalShark::LAv3
