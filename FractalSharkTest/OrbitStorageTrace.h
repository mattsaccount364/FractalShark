#pragma once

#include "GPU_ReferenceIter.h"
#include "LAReference.h"
#include "OrbitStorageLosslessBlocks.h"
#include "PerturbationResultsHelpers.h"

#include <cstdint>
#include <vector>

namespace FractalShark::Tests::OrbitStorageTrace {

// Record objects by scalar fields. Object padding and host/device addresses
// are deliberately absent. Paired words store the head in the low lane.
struct Point {
    uint64_t X{}, Y{};
    int32_t Ex{}, Ey{};
    bool operator==(const Point &) const = default;
};

struct Entry {
    LA::PayloadKey Data;
    uint64_t Link;
    bool operator==(const Entry &) const = default;
};

struct Stage {
    uint64_t Base, Count;
    LA::PayloadKey::Scalar Limit;
    bool operator==(const Stage &) const = default;
};

// A committed control transition for the first raster sample. A scalar
// bailout consumes zero budget. Failed LA trials are never committed.
enum class Kind : uint32_t { Scalar, Jump, Transform, Tail };
struct Event {
    Kind Operation;
    uint64_t Begin, Length, Level, Slot;
    bool operator==(const Event &) const = default;
};

struct Readback {
    std::vector<Point> Samples;
    std::vector<Entry> Rows;
    std::vector<Stage> Stages;
    std::vector<Event> Events;
    std::vector<uint64_t> Counts;
};

// A read-only view valid during the synchronous inspection. Keep MPIR and
// the construction machinery on the C++ side of the NVCC boundary.
template <class I, class Source, PerturbExtras Extras> struct DeviceInput {
    const LAReference<I, Source, typename TemplateHelpers<I, Source, Extras>::SubType, Extras> &Table;
    I Count, Stored, Period;
    Source X, Y;
    const GPUReferenceIter<Source, Extras> *Data;
    const OrbitStorage::Blocks::View *Encoded;
};

// CUDA exports come from production readers and the actual CUDA LA
// descriptor. Only the test executable instantiates this inspection pass.
template <class I, class Source, class Target, class Mantissa, PerturbExtras Extras>
void ReadDevice(const DeviceInput<I, Source, Extras> &result,
                bool third,
                Target offsetX,
                Target offsetY,
                I limit,
                Readback &output);

} // namespace FractalShark::Tests::OrbitStorageTrace
