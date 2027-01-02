#pragma once

#include "RefOrbit/RefOrbitHierarchicalCapture.h"
#include "RefOrbitInterpolationProducts.h"

#include <memory>
#include <optional>
#include <span>

namespace FractalShark {

class RefOrbitHierarchicalTrajectory;
class RefOrbitPrecisionHints;

// F_j(t) starts at c+t, with t the square of the initial return.
// Variation bounds the weighted coefficient norm of F_j minus the
// full-width reference at j on |t| <= 2^Scale. Sensitivity and Floor
// transport input error and the starting engine's rounding allowance
// separately from the interpolation remainder.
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
    int64_t AnalyticRadiusBits() const;

private:
    // Only the analytic interpolation remainder benefits from the larger
    // radius. Nodes, finite trajectories and copied points use Scale.
    int64_t m_MinExponentGap{};
    uint64_t m_Length{1};
};

// The fixed dyadic abscissas have no arithmetic uncertainty. A discrepancy
// between an abscissa and the true squared state is paid in the ordinate.
struct RefOrbitReturnObservation {
    const ScopedMpirComplex *Node;
    const ScopedMpirComplex *Value;
    ReturnMapErrorBound Radius;
    // Product grid for a proposed term. Zero keeps the endpoint width.
    // The node and ordinate differences are always taken before narrowing.
    uint32_t ProductBits{};
};

// The caller can try a shorter length on rejection, but must stop on cancellation.
struct RefOrbitInterpolationResult {
    bool Accepted{};
    bool Cancelled{};
    uint32_t Threads{}; // Includes the caller. Zero for rejection before term evaluation.
};

// The render thread owns the optional NTT scratch. Borrowed CPU workers
// only access immutable observations and their separate MPIR workspaces.
struct RefOrbitInterpolationWorkers {
    Platform::TaskWorkers *Team;
    HpShark::NTT::InterpolationProducts *Products;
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
    RefOrbitInterpolationWorkers workers);

// The narrow history belongs to ProjectionPrefix. Only selected states
// and endpoint pairs are stored here, in separate file-backed tapes.
class RefOrbitSparseReturns {
public:
    // Count nonzero inputs, in addition to the known value at zero. Keep
    // the original minimum block length and worker team independent of how
    // many extra terms a difficult endpoint might need.
    static constexpr size_t InitialNodes = 8;
    // Double only after the smaller fits fail. This ceiling bounds the
    // quadratic product work, independently of precision and mask word size.
    static constexpr size_t MaxNodes = 128;
    static constexpr uint32_t MaxWorkers = 16;
    static constexpr size_t MinimumLength = 2 * RefOrbitCaptureBatchSize * InitialNodes;

    RefOrbitSparseReturns(uint32_t full,
                          uint32_t storageBits,
                          RefOrbitSampleFormat format,
                          RefOrbitReturnMapStats &stats,
                          RefOrbitHierarchicalTrajectory *trajectory);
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
    // After successful preparation, issue offsets [0, length-1) in order.
    // The final interior folds the forecast before the caller supplies the endpoint.
    void AppendInterior(RefOrbitProjectionPrefix &prefix, RefOrbitPrecisionHints &hints, size_t offset);
    const ScopedMpirComplex &Endpoint() const;
    ReturnMapErrorBound EndpointError() const;
    size_t Bytes() const;

private:
    class State;
    std::unique_ptr<State> m_State;
};

} // namespace FractalShark
