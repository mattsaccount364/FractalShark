#pragma once
#include "GPU_ReferenceIter.h"
#include "LAReference.h"
#include "OrbitStorageLosslessBlocks.h"
#include <filesystem>
#include <vector>

// The host constructs one table per scene. The CUDA test retains the uploads
// across all timings. Coordinates are full-resolution pre-AA sample pitches.
namespace FractalShark::Tests {

namespace LAStudy {
void CheckOrbitBlockWords(const OrbitStorage::Blocks::View &view,
                          const std::vector<OrbitStorage::Blocks::Sample> &samples);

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

// The study fixes physical pixels and AA, and keeps the native iteration
// cap and coordinates from each view. A block is one ABBA or BAAB quartet.
inline constexpr unsigned Width = 3840;
inline constexpr unsigned Height = 2160;
inline constexpr int Blocks = 12;
using PairMantissa = CudaDblflt<MattDblflt>;
using PairNumber = HDRFloat<PairMantissa>;
using PairPanel = Panel<PairNumber, PairMantissa>;
using PairTable = LAReference<uint32_t, PairNumber, PairMantissa, PerturbExtras::Disable>;

void MeasurePair(const PairPanel &panel,
                 const PairTable &second,
                 unsigned view,
                 const std::filesystem::path &directory,
                 bool profile,
                 bool diagnostics,
                 bool crossed);

// LA coefficient experiment. Q is a signed eight-bit significand in
// each component, with its own binary exponent. A zero code is exact.
struct PackedSquare {
    int32_t Real, Imag;
};

struct Probe {
    unsigned X, Y;
    uint32_t Expected;
};
using NativeTable = LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable>;
using NativePanel = Panel<HDRFloat<double>, double>;

struct Rebuilt {
    const NativeTable &Serial;
    const NativeTable &Balanced;
    const NativeTable &Rounded;
    const std::vector<PackedSquare> &Square;
    const std::vector<Probe> &Probes;
};

void RunRebuilt(const NativePanel &native,
                const NativeTable &second,
                const Rebuilt &alternative,
                const std::filesystem::path &output);
void PrepareRebuilt(unsigned view, const std::filesystem::path &directory);

// Upload and switch generations while preserving full published counts.
template <class T, class M>
void MeasureVersions(const Panel<T, M> &input,
                     const LAReference<uint32_t, T, M, PerturbExtras::Disable> &second,
                     uint64_t source,
                     uint64_t converted,
                     const std::filesystem::path &path);
} // namespace LAStudy

} // namespace FractalShark::Tests
