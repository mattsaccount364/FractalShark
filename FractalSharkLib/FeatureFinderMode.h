#pragma once

#include <cstddef>
#include <cstdint>

namespace FractalShark {

enum class FeatureFinderMode {
    Direct,
    PT,
    LA,

    DirectScan,
    PTScan,
    LAScan
};

// GPU chooses the arithmetic per precision pass. Global Auto resolves
// once per candidate, before opening a checkpoint or choosing a slope.
enum class NRInnerLoopBackend { GPU, CpuMT, CpuST, Auto, GpuDirect, GpuNtt };

} // namespace FractalShark

namespace FractalShark::Newton {
constexpr bool
IsGpu(NRInnerLoopBackend backend)
{
    return backend == NRInnerLoopBackend::GPU || backend == NRInnerLoopBackend::GpuDirect ||
           backend == NRInnerLoopBackend::GpuNtt;
}

NRInnerLoopBackend SelectBackend(uint64_t period,
                                 uint64_t bits,
                                 bool gpuAvailable,
                                 size_t logicalProcessors);

} // namespace FractalShark::Newton

namespace FractalShark {

enum class NRCheckpointSavePolicy { Save, PreserveExisting };

} // namespace FractalShark
