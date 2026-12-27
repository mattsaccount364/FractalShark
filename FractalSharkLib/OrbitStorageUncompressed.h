#pragma once

#include "HDRFloat.h"
#include "OrbitStorage.h"

namespace FractalShark::OrbitStorage {

// Raw and waypoint cursors have identical call sites on CPU and CUDA. For
// raw storage the compiler drops the counts and the low precision center.
template <class I, class T> struct Cursor<Mode::Uncompressed, I, T> {
    I Index{};
    T zx{}, zy{};

    template <class Points>
    CUDA_CRAP void
    Seek(const Points &points, I, I, I start, const T &, const T &)
    {
        Index = start;
        zx = points[Index].x;
        zy = points[Index].y;
    }

    template <class Points>
    CUDA_CRAP void
    Advance(const Points &points, I, const T &, const T &)
    {
        ++Index;
        zx = points[Index].x;
        zy = points[Index].y;
    }
};

} // namespace FractalShark::OrbitStorage
