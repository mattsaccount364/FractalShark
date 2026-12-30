#pragma once

#include "RefOrbit/RefOrbitAdaptiveCapture.h"

#include <memory>
#include <optional>
#include <span>

namespace FractalShark {

class RefOrbitAdaptiveTrajectory;

// F_j(t) starts at c+t, with t the square of the initial return.
// Variation bounds the weighted coefficient norm of F_j - ST_j on
// |t| <= 2^Scale. Sensitivity and Floor transport a separate error in
// the fixed dyadic input through j steps, including finite ST rounding.
struct RefOrbitInterpolationDisk {
    int64_t Scale;
    ReturnMapErrorBound Noise;
    ReturnMapErrorBound Variation;
    ReturnMapErrorBound Sensitivity;
    ReturnMapErrorBound Floor;

    RefOrbitInterpolationDisk(int64_t scale, ReturnMapErrorBound noise);
    bool Advance(ReturnMapErrorBound upper);
    ReturnMapErrorBound Transport(ReturnMapErrorBound input) const;
    bool Contains(ReturnMapErrorBound input) const;
};

// The fixed dyadic abscissas have no arithmetic uncertainty. A discrepancy
// between an abscissa and the true squared state is paid in the ordinate.
struct RefOrbitReturnObservation {
    const ScopedMpirComplex *Node;
    const ScopedMpirComplex *Value;
    ReturnMapErrorBound Radius;
};

// The caller can try a shorter length on rejection, but must stop on cancellation.
struct RefOrbitInterpolationResult {
    bool Accepted{};
    bool Cancelled{};
    uint32_t Threads{}; // Includes the caller. Zero for rejection before term evaluation.
};

// The first observation must be at zero. A null pool requests serial evaluation.
// Only successful evaluations publish the polynomial enclosure. The caller still
// charges target uncertainty and checks projection and continuation.
RefOrbitInterpolationResult InterpolateRefOrbitEndpoint(
    const RefOrbitInterpolationDisk &disk,
    std::span<const RefOrbitReturnObservation> observations,
    const ScopedMpirComplex &target,
    ScopedMpirComplex &out,
    ReturnMapErrorBound &error,
    Platform::TaskWorkers *workers);

// The narrow history belongs to ProjectionPrefix. Only selected states
// and endpoint pairs are stored here, in separate file-backed tapes.
class RefOrbitSparseReturns {
public:
    // Quadratic work in the node count applies only at a jump boundary.
    // Amortize it over at least one double-buffered batch per possible
    // nonzero node. Neither bound depends on the preset or a timer.
    static constexpr size_t MaxNodes = 8;
    static constexpr size_t MinimumLength = 2 * RefOrbitCaptureBatchSize * MaxNodes;

    RefOrbitSparseReturns(uint32_t full,
                          uint32_t storageBits,
                          RefOrbitSampleFormat format,
                          RefOrbitReturnMapStats &stats,
                          RefOrbitAdaptiveTrajectory *trajectory);
    ~RefOrbitSparseReturns();
    RefOrbitSparseReturns(const RefOrbitSparseReturns &) = delete;
    RefOrbitSparseReturns &operator=(const RefOrbitSparseReturns &) = delete;

    ScopedMpirComplex &Anchor();
    void CheckMargin(uint64_t index,
                     const ScopedMpirComplex &center,
                     ReturnMapErrorBound x,
                     ReturnMapErrorBound y,
                     const RefOrbitSampleWords &word);
    void Record(uint64_t index,
                const ScopedMpirComplex &point,
                ReturnMapErrorBound error,
                std::optional<int64_t> recordScale);
    size_t Prepare(uint64_t index,
                   uint64_t remaining,
                   const RefOrbitProjectionPrefix &prefix,
                   ReturnMapErrorBound gain,
                   bool &cancelled);
    ReturnMapErrorBound InteriorUpper(const RefOrbitSampleWords &word) const;
    const ScopedMpirComplex &Endpoint() const;
    ReturnMapErrorBound EndpointError() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
