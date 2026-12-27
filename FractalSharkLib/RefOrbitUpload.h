#pragma once

#include <cstdint>

namespace FractalShark {

// Snapshot of the allocations used by a single completed CUDA upload.
// A pinned host allocation is additional to the source CPU table or orbit.
// These counts exclude allocator granularity, staging buffers and other frames.
struct RefOrbitUpload {
    uint64_t Generation{};
    uint64_t DeviceOrbitBytes{}, MappedOrbitBytes{};
    uint64_t DeviceLABytes{}, MappedLABytes{};
    bool Direct{};
};

} // namespace FractalShark
