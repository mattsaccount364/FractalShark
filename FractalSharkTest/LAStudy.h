#pragma once
#include "GPU_ReferenceIter.h"
#include "LAReference.h"
#include <filesystem>

// The host constructs one table per scene. The CUDA test retains the uploads
// across all timings. Coordinates are full-resolution pre-AA sample pitches.
namespace LAStudy {
template <class T, class M> struct Panel {
    const LAReference<uint32_t, T, M, PerturbExtras::Disable> &Table;
    const GPUReferenceIter<T, PerturbExtras::Disable> *Points;
    uint32_t Size;
    uint32_t Period;
    T Cx, Cy;
    T Dx, Dy;
    T CenterX, CenterY;
    uint32_t Width, Height;
    uint32_t Limit;
    bool FullRaster;
};

// Full-resolution counts before palette mapping for a fixed upload.
template <class T, class M> void Replay(const Panel<T, M> &panel, const std::filesystem::path &output);
template <class T, class M> void Measure(const Panel<T, M> &panel, const std::filesystem::path &output);
} // namespace LAStudy
