#pragma once

#include "HDRFloat.h"
#include "RefOrbit/RefOrbitStorage.h"

namespace FractalShark {

// Raw and waypoint cursors have identical call sites on CPU and CUDA. For
// raw storage the compiler drops the counts and the low precision center.
template <class I, class T> struct RefOrbitStorageCursor<RefOrbitStorageMode::Uncompressed, I, T> {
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

// Simple compression stores z0 followed by strictly increasing absolute waypoints.
// The cursor always holds the current logical sample and the first unread physical
// slot. That slot may equal the allocation length for an arbitrarily long suffix.
// Build the same implementation for CUDA and for the bounds-checked CPU replay.
template <typename I, class T> struct RefOrbitStorageCursor<RefOrbitStorageMode::LossyRC, I, T> {
    I NextSlot{};
    I Index{};
    T zx{}, zy{};

    CUDA_CRAP
    void
    Reconstruct(const T &cx, const T &cy)
    {
        const auto oldX = zx;
        zx = zx * zx - zy * zy + cx;
        HdrReduce(zx);
        zy = T{2} * oldX * zy + cy;
        HdrReduce(zy);
    }

    // Upper bound in [1, stored). The origin is known to precede every
    // valid query. Neither mid + 1 nor the midpoint sum can wrap.
    template <class Points>
    CUDA_CRAP void
    Seek(const Points &points, I stored, I entries, I start, const T &cx, const T &cy)
    {
        if (stored == 0 || start >= entries) {
            *this = {};
            return;
        }
        I low = 1;
        I high = stored;
        while (low < high) {
            const I mid = low + (high - low) / 2;
            if (points[mid].u.f.CompressionIndex <= start)
                low = mid + 1;
            else
                high = mid;
        }
        NextSlot = low;
        const auto &anchor = points[low - 1];
        Index = static_cast<I>(anchor.u.f.CompressionIndex);
        zx = anchor.x;
        zy = anchor.y;
        for (; Index < start; ++Index)
            Reconstruct(cx, cy);
    }

    // Callers rebase before passing the last logical sample. Only the
    // physical bound permits looking ahead, even for a live successor.
    template <class Points>
    CUDA_CRAP void
    Advance(const Points &points, I stored, const T &cx, const T &cy)
    {
        ++Index;
        if (NextSlot < stored && points[NextSlot].u.f.CompressionIndex == Index) {
            zx = points[NextSlot].x;
            zy = points[NextSlot].y;
            ++NextSlot;
        } else {
            Reconstruct(cx, cy);
        }
    }
};

} // namespace FractalShark
