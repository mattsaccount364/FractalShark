#pragma once

#include "HybridCapture.h"

#include <memory>
#include <optional>
#include <span>

namespace FractalShark::ReturnMap {

// F_j(t) starts at c+t, with t the square of the initial return.
// Variation bounds the weighted coefficient norm of F_j - ST_j on
// |t| <= 2^Scale. Sensitivity and Floor transport a separate error in
// the fixed dyadic input through j steps, including finite ST rounding.
struct InterpolationDisk {
    int64_t Scale;
    RefOrbitErrorBound Noise;
    RefOrbitErrorBound Variation;
    RefOrbitErrorBound Sensitivity;
    RefOrbitErrorBound Floor;

    InterpolationDisk(int64_t scale, RefOrbitErrorBound noise);
    bool Advance(RefOrbitErrorBound upper);
    RefOrbitErrorBound Transport(RefOrbitErrorBound input) const;
    bool Contains(RefOrbitErrorBound input) const;
};

// The fixed dyadic abscissas have no arithmetic uncertainty. A discrepancy
// between an abscissa and the true squared state is paid in the ordinate.
struct ReturnObservation {
    const Pair *Node;
    const Pair *Value;
    RefOrbitErrorBound Radius;
};

// The first observation must be at zero. On success the enclosure covers
// the exact polynomial at the supplied dyadic target. The caller still
// charges target uncertainty and checks projection and continuation.
bool InterpolateEndpoint(const InterpolationDisk &disk,
                         std::span<const ReturnObservation> observations,
                         const Pair &target,
                         Pair &out,
                         RefOrbitErrorBound &error);

// The narrow history belongs to ProjectionPrefix. Only selected states
// and endpoint pairs are stored here, in separate file-backed tapes.
class SparseReturns {
public:
    // Quadratic work in the node count applies only at a jump boundary.
    // Amortize it over at least one double-buffered batch per possible
    // nonzero node. Neither bound depends on the preset or a timer.
    static constexpr size_t MaxNodes = 8;
    static constexpr size_t MinimumLength = 2 * BatchSize * MaxNodes;

    SparseReturns(uint32_t full,
                  uint32_t storageBits,
                  RefOrbitSampleFormat format,
                  RefOrbitReturnMapStats &stats);
    ~SparseReturns();
    SparseReturns(const SparseReturns &) = delete;
    SparseReturns &operator=(const SparseReturns &) = delete;

    Pair &Anchor();
    void CheckMargin(uint64_t index,
                     const Pair &center,
                     RefOrbitErrorBound x,
                     RefOrbitErrorBound y,
                     const OrbitStorage::Blocks::Sample &word);
    void Record(uint64_t index,
                const Pair &point,
                RefOrbitErrorBound error,
                std::optional<int64_t> recordScale);
    size_t Prepare(uint64_t index,
                   uint64_t remaining,
                   const ProjectionPrefix &prefix,
                   RefOrbitErrorBound gain,
                   bool &cancelled);
    RefOrbitErrorBound InteriorUpper(const OrbitStorage::Blocks::Sample &word) const;
    const Pair &Endpoint() const;
    RefOrbitErrorBound EndpointError() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark::ReturnMap
