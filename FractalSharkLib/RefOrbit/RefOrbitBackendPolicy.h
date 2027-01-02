#pragma once

#include "CommandCatalog.h"
#include "Exceptions.h"
#include "LaunchParams.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace FractalShark {

class Fractal;
class RenderAlgorithm;

} // namespace FractalShark

namespace FractalShark {

// These values also identify render fixtures. Preserve their numeric order.
enum class RefOrbitBackend {
    ST,
    MT,
    STPeriodicity,
    MTPeriodicity3,
    MTPeriodicity3PerturbMTHighSTMed,
    MTPeriodicity3PerturbMTHighMTMed1,
    MTPeriodicity3PerturbMTHighMTMed2,
    MTPeriodicity3PerturbMTHighMTMed3,
    MTPeriodicity3PerturbMTHighMTMed4,
    MTPeriodicity5,
    GPU,
    Auto,
    MTPeriodicity9Karatsuba,
    MTPeriodicity9KaratsubaDynamicPrecision,
    GpuDirect,
    // Leave retired fixture IDs 15 and 16 unassigned.
    HierarchicalReturnMap = 17,
    HierarchicalCpuST,
    HierarchicalCpuMT3,
    HierarchicalGpuDirect,
    HierarchicalGpuNtt,
    MTPeriodicity2,
    HierarchicalCpuMT2,
    IdLimit
};

enum class RefOrbitProgressBackend {
    Direct,
    Ntt,
    CpuST,
    CpuMT2,
    HierarchicalCpuMT2,
    CpuMT3,
    CpuMT9,
    HierarchicalReturnMap,
    HierarchicalCpuST,
    HierarchicalCpuMT3,
    HierarchicalGpuDirect,
    HierarchicalGpuNtt
};

// Only concrete producers can report progress. Auto resolves before publication.
struct RefOrbitBackendOption {
    RefOrbitBackend Value;
    std::string_view Name;
    const char *DisplayName;
    FractalCommand Command;
    std::optional<RefOrbitProgressBackend> Progress;
    bool Reuse{};
};

// The host can estimate the backend without probing CUDA. A zero storage
// width means the forced request exceeds capacity and must fail before launch.
struct RefOrbitGpuPlan {
    HpShark::OrbitProduct Arithmetic;
    uint32_t ActiveLimbs{};
    uint32_t StorageLimbs{};

    uint64_t WorkingBits() const;
    void CheckWidth() const;
};

// One atomic setting travels through the GUI, CLI and movie paths. Zero in
// the precision override means Auto. Off here explicitly disables widening.
enum class RefOrbitGuardMode : uint32_t { Auto, Off, Custom };

struct RefOrbitGuard {
    RefOrbitGuardMode Mode{RefOrbitGuardMode::Auto};
    uint32_t Bits{};
    bool operator==(const RefOrbitGuard &) const = default;

    static std::optional<RefOrbitGuard> Parse(std::string_view value);
    std::string Text() const;
};

// The coordinate is rounded once at BaseBits. ExtraBits widens only arithmetic.
// The engine is chosen at the base width, before allocating a wider GPU grid.
// Reasons are static strings and remain valid in a detached report snapshot.
struct RefOrbitPrecisionPlan {
    RefOrbitGuard Guard{};
    uint32_t BaseBits{};
    uint32_t ExtraBits{};
    uint32_t InterpolationBits{};
    RefOrbitBackend Start{RefOrbitBackend::Auto};
    const char *Reason{};
    const char *Error{};

    bool Matches(const RefOrbitPrecisionPlan &other) const;
};

// An incompatible pin or a failed Hierarchical request rejects just this frame.
// The previous image remains available for inspection and the next command.
struct RefOrbitRenderError : FractalSharkSeriousException {
    explicit RefOrbitRenderError(const std::string &message) : FractalSharkSeriousException(message) {}
};

// Requested is the user's setting. Backend is the cache key and the best
// pre-launch estimate. Only the session that runs knows the actual producer.
struct RefOrbitDecision {
    RefOrbitBackend Requested{RefOrbitBackend::Auto};
    uint64_t RequestedBits{};
    RefOrbitBackend Backend{RefOrbitBackend::Auto};
    std::optional<RefOrbitGpuPlan> Gpu;
    RefOrbitPrecisionPlan Precision{};

    RefOrbitBackend InitialGenerator() const;
    std::string PlannedName() const;
};

// Stateless render policy. HpSharkFloatLib owns the arithmetic cost model,
// storage families and device-specific cooperative launch checks.
class RefOrbitBackendPolicy {
public:
    // Below this MPIR width the product rarely amortizes a worker handoff.
    static constexpr uint32_t HierarchicalParallelBits = 640;
    static std::span<const RefOrbitBackendOption> Catalog();
    static const RefOrbitBackendOption &Describe(RefOrbitBackend backend);
    static std::optional<RefOrbitBackend> Parse(std::string_view name);
    static std::optional<RefOrbitBackend> FromCommand(FractalCommand command);
    static FractalCommand MenuCommand(RefOrbitBackend backend);
    static std::wstring_view MenuLabel(RefOrbitBackend backend);
    static const char *DisplayName(RefOrbitBackend backend);
    static const char *GeneratorName(RefOrbitBackend generator);
    static bool IsMt9(RefOrbitBackend backend);
    static bool IsGpu(RefOrbitBackend backend);
    static constexpr bool
    IsHierarchical(RefOrbitBackend backend)
    {
        return backend == RefOrbitBackend::HierarchicalReturnMap ||
               backend == RefOrbitBackend::HierarchicalCpuST ||
               backend == RefOrbitBackend::HierarchicalCpuMT2 ||
               backend == RefOrbitBackend::HierarchicalCpuMT3 ||
               backend == RefOrbitBackend::HierarchicalGpuDirect ||
               backend == RefOrbitBackend::HierarchicalGpuNtt;
    }
    static constexpr bool
    IsHierarchicalCpu(RefOrbitBackend backend)
    {
        return backend == RefOrbitBackend::HierarchicalCpuST ||
               backend == RefOrbitBackend::HierarchicalCpuMT2 ||
               backend == RefOrbitBackend::HierarchicalCpuMT3;
    }
    static bool RequiresReuse(RefOrbitBackend backend);
    static bool InvalidatesCache(RefOrbitBackend previous, RefOrbitBackend next);
    static bool MatchesProducer(RefOrbitBackend planned, RefOrbitBackend producer);
    static RefOrbitProgressBackend ProgressBackend(RefOrbitBackend generator);
    static const char *ProgressGenerator(RefOrbitProgressBackend progress);
    static const char *ProgressCaption(RefOrbitProgressBackend progress);

    // Eligibility uses the unpadded view. The arithmetic quote uses the
    // actual MPIR working precision, including any explicit override.
    static RefOrbitBackend ResolveAuto(uint64_t precisionBits,
                                       bool gpuAvailable,
                                       const RenderAlgorithm &renderAlgorithm,
                                       size_t logicalProcessorCount);
    static RefOrbitBackend ApplyPrecisionOverride(RefOrbitBackend backend, uint64_t bits);
    static HpShark::OrbitProduct HybridProduct(uint32_t activeLimbs);
    static RefOrbitDecision PlanGpu(RefOrbitBackend requested,
                                    uint64_t requestedBits,
                                    uint64_t defaultBits,
                                    uint64_t iterations);
    static uint32_t AutomaticGuardBits(uint64_t iterations);
    static RefOrbitDecision PlanHierarchical(RefOrbitBackend requested,
                                             uint64_t requestedBits,
                                             RefOrbitGuard guard,
                                             uint64_t defaultBits,
                                             uint64_t iterations,
                                             bool gpuAvailable,
                                             size_t logicalProcessorCount);
    static RefOrbitDecision Resolve(RefOrbitBackend requested,
                                    uint64_t requestedBits,
                                    RefOrbitGuard guard,
                                    const Fractal &fractal,
                                    size_t logicalProcessorCount);
    static std::string Description();
};

} // namespace FractalShark
