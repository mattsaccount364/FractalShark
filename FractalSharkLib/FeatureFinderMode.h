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
enum class NRInnerLoopBackend { GPU, CpuMT, CpuST, Auto, GpuDirect, GpuNtt, CpuCertifiedReturnMap };

} // namespace FractalShark

namespace FractalShark::Newton {
// Value-only summary for a presented frame. The search owns the seed,
// MPIR values and all proposal diagnostics.
struct VerifiedCenter {
    uint64_t Period;
    uint64_t GoalBits;
};

// Recorded only with an independently verified result. DirectSteps
// counts MPIR anchor iterations, separate from fallback and integer scans.
struct ReturnMapStats {
    uint64_t Block{};
    uint64_t DirectSteps{};
    // Successful high-order estimates count each logical step once.
    // Construction and comparison work is separate from the verifier.
    uint64_t BlockApplications{};
    uint64_t TailSteps{};
    uint64_t LastTail{};
    uint64_t PeakTemplateBytes{};
    uint32_t TemplatesBuilt{};
    uint32_t ReusedSteps{};
    uint32_t ReuseFailures{};
    uint32_t DegreeRetries{};
    uint32_t MaxDegree{};
    uint64_t GoalBits{};
    uint64_t FirstSlope{};
    uint64_t LastSlope{};
    uint64_t CertificateMilliseconds{};
    uint32_t MaxAnchors{};
    uint32_t ProposalSteps{};
    uint32_t CertificateAttempts{};
    bool Parallel{};
    bool ParallelCheck{};
    const char *Fallback{"none"}; // Static diagnostic string.
};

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
