#pragma once

#include "RefOrbit/RefOrbitBackendPolicy.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace FractalShark {

// Arithmetic charged to polynomial training alone. Include completed
// coefficient updates even on rejected attempts. A row transferred to
// another level is counted as shared, never as a second update.
struct RefOrbitFitWork {
    uint64_t Rows{};
    uint64_t ScalarProducts{}; // CPU coefficient updates only.
    uint64_t DeviceRows{};
    uint64_t DevicePieces{};
    uint64_t SharedRows{};

    void
    ChargeRow(uint32_t terms)
    {
        // Three real products per linear complex term, two per square
        // and three per distinct off-diagonal pair. The factor two on
        // cross terms is an addition. Totals for 1..4 powers: 3,8,14,22.
        ++Rows;
        ScalarProducts += 3 * terms + 2 * (terms / 2) + 3 * (((terms - 1) * (terms - 1)) / 4);
    }
};

// One record per installed polynomial, never per orbit sample. Start is the
// index of the input Z, before the first application. Skipped includes the
// endpoints and the delivered part of a last, possibly incomplete traversal.
// ProtectedPrefix is the planned length per application. ProtectedSteps is
// what the ordinary recurrence actually delivered across all applications.
struct RefOrbitPolynomialLevelStats {
    uint64_t Start{}, Length{}, ProtectedPrefix{};
    uint64_t Applications{}, Skipped{}, ProtectedSteps{};
    uint32_t Pieces{}, Threads{};
    int64_t Log2Domain{};
    // One coefficient per power of the squared input, through degree eight.
    std::array<uint32_t, 4> CoefficientBits{};
    uint32_t Terms{};
    RefOrbitFitWork Training;
};

// Several sparse jumps can use the same prefix length. A partially delivered
// jump earns credit for its visible interiors but no completed application.
struct RefOrbitInterpolationLengthStats {
    uint64_t Length{}, Applications{}, Skipped{};
    // A depth-one block has only ordinary rows in its source. A deeper
    // block also reuses interiors of earlier, shorter interpolations.
    uint32_t Depth{1};
};

// Counts are logical samples, excluding the synthetic zero. Recovery is
// additional arithmetic and never a second publication of those samples.
struct RefOrbitReturnMapStats {
    uint64_t Block{};
    uint64_t Direct{};
    uint64_t Repeated{};
    uint64_t Endpoints{};
    // Hybrid only. GpuSamples includes unused speculative samples at a
    // batch boundary and samples recaptured for training.
    uint64_t GpuSamples{};
    // A prefix match reuses a projection while the ordinary recurrence
    // advances. These are subsets of Direct, never polynomial skips.
    uint64_t PrefixSamples{};
    uint64_t PrefixFast{};
    uint64_t PrefixRuns{};
    uint64_t LongestPrefix{};
    uint64_t LongestPrefixStart{};
    // Interpolation counts are subsets of Repeated and Endpoints.
    // GpuSamples also charges discarded lookahead at successful jumps.
    uint64_t SparseAnchors{};
    uint64_t InterpolationAttempts{};
    uint64_t InterpolationBlocks{};
    uint64_t InterpolationRows{};
    // Includes rejected endpoint evaluations, excluding selection and interior checks.
    uint64_t InterpolationEvaluations{};
    uint64_t InterpolationNanoseconds{};
    uint64_t InterpolationSelectionNanoseconds{};
    // Counts refer to accepted jumps. The common zero input is implicit.
    uint64_t InterpolationUpTo8{};
    uint64_t Interpolation9To16{};
    uint64_t Interpolation17To32{};
    uint64_t Interpolation33To64{};
    uint64_t Interpolation65To128{};
    uint64_t InterpolationDeepSets{}; // Accepted using the retained low-magnitude inputs.
    uint32_t MaxInterpolationNodes{};
    uint32_t MaxInterpolationThreads{};
    uint64_t LongestJump{};
    // Discovery can continue after a jump. Separate an eligible length
    // from a measured traversal and from the points actually delivered.
    uint64_t LongestNestedCandidate{};
    uint64_t LongestNestedPairs{}; // Observed traversals before conditioning and node selection.
    uint64_t LongestNestedTrials{};
    uint64_t NestedCandidates{};
    uint64_t NestedApplications{};
    uint64_t NestedSteps{};
    uint64_t InterpolationScanRows{};
    uint64_t InterpolationScanNanoseconds{};
    uint64_t PrefixMarginLimit{}; // First unreserved row, zero if none.
    uint32_t LastInterpolationDepth{};
    uint32_t MaxInterpolationDepth{};
    uint32_t PrefixMarginBits{};            // Largest discount against the original 1/32 spacing.
    uint64_t InterpolationDeviceProducts{}; // Scalar multiplications completed on the device.
    uint64_t InterpolationDeferred{};       // Looser proposals declined during a first observation.
    uint64_t InterpolationDeferredSteps{};  // Full proposed lengths, including overlaps.
    uint64_t InterpolationRejected{};
    uint64_t InterpolationInteriorMisses{};
    uint64_t InterpolationBudgetMisses{};
    uint64_t InterpolationEndpointMisses{};
    uint64_t InterpolationSelectionMisses{};
    // Mutually exclusive reasons for a selection miss. These describe the
    // search only. A proposed endpoint still has to pass the arithmetic checks.
    uint64_t InterpolationNoMargin{};
    uint64_t InterpolationHistoryLimited{};
    uint64_t InterpolationWorkLimited{};
    uint64_t InterpolationOrderLimited{};
    uint64_t InterpolationWeightLimited{};
    uint64_t InterpolationEarlySets{}; // Accepted with the early, better separated labels.
    RefOrbitPrecisionPlan Precision{};
    RefOrbitBackend StartingEngine{RefOrbitBackend::Auto};
    // Projection precedes conversion to a paired renderer or lossy storage.
    const char *ProjectionFormat{};
    uint64_t SparseBytes{};
    uint64_t Replayed{};
    // A committed recovery may re-execute far more rows than a local
    // checkpoint restore. These counters describe the one exact suffix.
    uint64_t RecoveryFirst{};
    uint64_t RecoveryThrough{};
    uint64_t RecoveryMilliseconds{};
    const char *RecoveryReason{"none"};
    // One-based first unpublishable sample, or zero on completed attempts.
    // Restart counters describe discarded work, never the replacement stream.
    uint64_t FailureIndex{};
    uint64_t DiscardedMilliseconds{};
    const char *FailureComponent{"none"};
    const char *FailureBoundary{"none"};
    double FailureGapLog2{std::numeric_limits<double>::quiet_NaN()};
    double FailureErrorLog2{std::numeric_limits<double>::quiet_NaN()};
    // Only Z1 has a free, exact ST comparison (the input coordinates).
    std::optional<bool> SeedProjectionMatches;
    uint32_t FractionBits{};
    // The requested precision is an upper target, not the width of every
    // product. Actual widths include the minimum supported GPU bucket.
    uint32_t MinimumBits{};
    uint32_t MaximumBits{};
    uint32_t MinimumCaptureBits{};
    uint32_t MaximumCaptureBits{};
    uint32_t FitBits{};
    uint32_t Terms{};
    uint32_t Levels{};
    uint32_t MaxFitThreads{};
    uint64_t FitNanoseconds{}; // Training history, attempted fits, declines and worker joins.
    uint32_t ShorterFits{};    // Polynomial levels starting beyond the end of their template.
    RefOrbitFitWork FitWork;
    // The engine split counts accepted logical samples. Physical CPU
    // updates exclude the seed and include retries and history scans.
    uint64_t CpuUpdates{};
    uint64_t HistoryCpuUpdates{}; // Already included in CpuUpdates. Interval seeds cost no product.
    uint64_t HistoryGpuSamples{}; // Already included in GpuSamples.
    uint64_t CpuSteps{};
    uint64_t Mt2Steps{}; // Subset computed with the ST-ordered imaginary product worker.
    uint64_t Mt3Steps{}; // Subset computed with the two square workers.
    uint64_t DirectSteps{};
    uint64_t TransformSteps{};
    uint64_t PrecisionDrops{};
    uint64_t PrecisionRises{};
    uint64_t BackendChanges{};
    uint64_t CheckpointRestores{};
    uint64_t ProtectedSteps{}; // Ordinary prefix steps before a shifted polynomial.
    uint64_t ExactReturns{};   // Both next components proved in one target rounding cell.
    uint64_t OrdinaryContinuations{};
    bool GpuTarget{}; // Immutable comparison arithmetic of the first step.
    uint64_t ScratchBytes{};
    double MinimumHeadroom{std::numeric_limits<double>::infinity()};
    bool Parallel{};
    bool Transform{};
    const char *Reason{"no eligible return"};
    // Populated at publication, alongside the aggregate counters. These travel
    // with the generated reference and do not form part of the cache key.
    std::vector<RefOrbitPolynomialLevelStats> PolynomialLevels;
    std::vector<RefOrbitInterpolationLengthStats> InterpolationLengths;
};

enum class RefOrbitPrecisionFailure { None, AmbiguousSample, UnsupportedConversion, InvalidBound };

// Counts classify fixed-MT9 equivalence certification, not rendering: an uncertain
// attempt counts once as a failure even though calculation continues. Only clean,
// noncancelled attempts with at least one step count as successes.
struct RefOrbitDynamicPrecisionCounters {
    uint64_t Successes{};
    uint64_t Failures{};
};

// Per-attempt diagnostics are deliberately independent of the saved orbit format.
// GenerationNumber identifies the dynamic attempt; PublishedGenerationNumber also
// follows conversions into another cached sample type. Failure records the first
// fixed-equivalence uncertainty; it does not imply calculation or publication failure.
struct RefOrbitDynamicPrecisionStats {
    uint64_t GenerationNumber{};
    uint64_t PublishedGenerationNumber{};
    uint64_t FailureIteration{};
    uint64_t FailureWorkingBits{};
    uint64_t FullBits{};
    uint64_t MinimumBits{};
    uint64_t Steps{};
    uint64_t ReducedSteps{};
    // Routes count real/imaginary component checks, not iterations or MPIR calls.
    // Structural real-axis skips and on-demand diagnostic replay do not count.
    uint64_t FastCertifiedComponents{};
    uint64_t RegularCertificationComponents{};
    double MeanBits{};
    uint64_t ElapsedMilliseconds{};
    RefOrbitPrecisionFailure Failure{RefOrbitPrecisionFailure::None};
};

} // namespace FractalShark
