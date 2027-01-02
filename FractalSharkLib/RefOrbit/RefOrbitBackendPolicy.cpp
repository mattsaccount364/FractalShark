#include "stdafx.h"

#include "DirectConvolutionSession.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "GpuPrecisionDispatch.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitHierarchicalInterpolation.h"
#include "RenderAlgorithm.h"

#include <array>
#include <bit>
#include <charconv>
#include <limits>
#include <sstream>
#include <tuple>
#include <type_traits>

namespace FractalShark {
namespace {

constexpr uint64_t AutoMultithreadPrecisionBits = 640;
constexpr uint64_t AutoKaratsubaPrecisionBits = 8'192;
// MT9 spins eight product workers while the calling thread computes the ninth product.
constexpr size_t AutoKaratsubaMinimumLogicalProcessors = 9;
constexpr uint64_t GpuReferenceLimbBits = 32;
// Dynamic MT9 can skip enough low words to beat Direct for longer
// prefixes in the first part of the GPU range. The two become close
// on shorter prefixes around 448 words. MT3 crosses over earlier.
constexpr uint64_t AutoGpuPrecisionBits = HpShark::DirectConvolution::Policy::AutoMinimumBits;
constexpr uint64_t AutoGpuWithMt9Bits = 448 * GpuReferenceLimbBits;
constexpr uint64_t AutoGpuMaximumPrecisionBits =
    static_cast<uint64_t>(HpShark::MaxSupportedLimbCount) * GpuReferenceLimbBits;

// Derive the supported orbit types from the render catalog once at compile time.
// Double-float LA renderers generate their reference in OriginatingType, then convert it.
constexpr auto AutoGpuReferenceCompatible = [] {
    std::array<bool, std::tuple_size_v<RenderAlgorithmsTupleT>> compatible{};
    std::apply(
        [&](const auto &...renderAlgorithms) {
            auto populate = [&]<typename RenderAlg>(const RenderAlg &) {
                constexpr bool hdrReference =
                    std::is_same_v<typename RenderAlg::OriginatingType, HDRFloat<float>> ||
                    std::is_same_v<typename RenderAlg::OriginatingType, HDRFloat<double>> ||
                    std::is_same_v<typename RenderAlg::OriginatingType,
                                   HDRFloat<CudaDblflt<MattDblflt>>>;
                // All runtime storage builders consume the same batches of
                // projected samples. Scaled arithmetic needs extra flags.
                compatible[static_cast<size_t>(RenderAlg::Algorithm)] =
                    RenderAlg::RequiresReferencePoints && hdrReference &&
                    RenderAlg::Algorithm != RenderAlgorithmEnum::GpuHDRx32PerturbedScaled;
            };
            (populate(renderAlgorithms), ...);
        },
        RenderAlgorithmsTuple);
    return compatible;
}();

// CLI and movie help enumerate this order. Every entry has a unique menu command.
constexpr auto Backends = std::to_array<RefOrbitBackendOption>({
    {RefOrbitBackend::Auto, "Auto", "Auto", FractalCommand::PerturbationAuto, std::nullopt},
    {RefOrbitBackend::ST,
     "ST",
     "Single Thread (ST)",
     FractalCommand::PerturbationSinglethread,
     RefOrbitProgressBackend::CpuST},
    {RefOrbitBackend::MT,
     "MT",
     "Multi Thread (MT)",
     FractalCommand::PerturbationMultithread,
     RefOrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::STPeriodicity,
     "STPeriodicity",
     "ST + Periodicity",
     FractalCommand::PerturbationSinglethreadPeriodicity,
     RefOrbitProgressBackend::CpuST},
    {RefOrbitBackend::MTPeriodicity2,
     "MTPeriodicity2",
     "MT2 + Periodicity",
     FractalCommand::PerturbationMT2Periodicity,
     RefOrbitProgressBackend::CpuMT2},
    {RefOrbitBackend::MTPeriodicity3,
     "MTPeriodicity3",
     "MT3 + Periodicity",
     FractalCommand::PerturbationMultithread2Periodicity,
     RefOrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighSTMed,
     "MTPeriodicity3PerturbMTHighSTMed",
     "MT3 + Periodicity + Perturb ST",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighStmed,
     RefOrbitProgressBackend::CpuST,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed1,
     "MTPeriodicity3PerturbMTHighMTMed1",
     "MT3 + Periodicity + Perturb MT v1",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed1,
     RefOrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed2,
     "MTPeriodicity3PerturbMTHighMTMed2",
     "MT3 + Periodicity + Perturb MT v2",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed2,
     RefOrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3,
     "MTPeriodicity3PerturbMTHighMTMed3",
     "MT3 + Periodicity + Perturb MT v3",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed3,
     RefOrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed4,
     "MTPeriodicity3PerturbMTHighMTMed4",
     "MT3 + Periodicity + Perturb MT v4",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed4,
     RefOrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity5,
     "MTPeriodicity5",
     "MT5 + Periodicity",
     FractalCommand::PerturbationMultithread5Periodicity,
     RefOrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::MTPeriodicity9Karatsuba,
     "MTPeriodicity9Karatsuba",
     "MT9 + Periodicity + Karatsuba",
     FractalCommand::PerturbationMultithread9KaratsubaPeriodicity,
     RefOrbitProgressBackend::CpuMT9},
    {RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision,
     "MTPeriodicity9KaratsubaDynamicPrecision",
     "MT9 + Periodicity + Karatsuba + Dynamic Precision",
     FractalCommand::PerturbationMultithread9KaratsubaDynamicPrecision,
     RefOrbitProgressBackend::CpuMT9},
    {RefOrbitBackend::GPU,
     "GPU",
     "GPU NTT",
     FractalCommand::PerturbationGpu,
     RefOrbitProgressBackend::Ntt},
    {RefOrbitBackend::GpuDirect,
     "GPUDirect",
     "GPU Direct Convolution",
     FractalCommand::PerturbationGpuDirect,
     RefOrbitProgressBackend::Direct},
    {RefOrbitBackend::HierarchicalReturnMap,
     "AdaptiveReturnMap",
     "Auto - Hierarchical (Experimental)",
     FractalCommand::PerturbationHierarchicalReturnMap,
     RefOrbitProgressBackend::HierarchicalReturnMap},
    {RefOrbitBackend::HierarchicalCpuST,
     "AdaptiveCpuST",
     "CPU ST - Hierarchical",
     FractalCommand::PerturbationHierarchicalCpuST,
     RefOrbitProgressBackend::HierarchicalCpuST},
    {RefOrbitBackend::HierarchicalCpuMT2,
     "AdaptiveCpuMT2",
     "CPU MT2 - Hierarchical",
     FractalCommand::PerturbationHierarchicalCpuMT2,
     RefOrbitProgressBackend::HierarchicalCpuMT2},
    {RefOrbitBackend::HierarchicalCpuMT3,
     "AdaptiveCpuMT3",
     "CPU MT3 - Hierarchical",
     FractalCommand::PerturbationHierarchicalCpuMT3,
     RefOrbitProgressBackend::HierarchicalCpuMT3},
    {RefOrbitBackend::HierarchicalGpuDirect,
     "AdaptiveGpuDirect",
     "GPU Direct - Hierarchical",
     FractalCommand::PerturbationHierarchicalGpuDirect,
     RefOrbitProgressBackend::HierarchicalGpuDirect},
    {RefOrbitBackend::HierarchicalGpuNtt,
     "AdaptiveGpuNtt",
     "GPU NTT - Hierarchical",
     FractalCommand::PerturbationHierarchicalGpuNtt,
     RefOrbitProgressBackend::HierarchicalGpuNtt},
});

constexpr size_t BackendSlots = static_cast<size_t>(RefOrbitBackend::IdLimit);

constexpr std::optional<RefOrbitBackend>
FindByName(std::string_view name)
{
    for (const auto &option : Backends)
        if (option.Name == name)
            return option.Value;
    return std::nullopt;
}

constexpr std::optional<RefOrbitBackend>
FindByCommand(FractalCommand command)
{
    if (command != FractalCommand::None)
        for (const auto &option : Backends)
            if (option.Command == command)
                return option.Value;
    return std::nullopt;
}

// Cardinality alone would miss a new backend hidden by a duplicate.
// Round trips detect duplicated CLI names and menu IDs as well.
consteval bool
ValidCatalog()
{
    std::array<bool, BackendSlots> seen{};
    // Two retired IDs are deliberate holes. No catalog entry can reuse them.
    seen[15] = seen[16] = true;
    for (const auto &option : Backends) {
        const auto index = static_cast<size_t>(option.Value);
        if (index >= seen.size() || seen[index] || option.Name.empty() ||
            FindByName(option.Name) != option.Value || !option.DisplayName || !*option.DisplayName)
            return false;
        seen[index] = true;
        if (FindByCommand(option.Command) != option.Value ||
            option.Progress.has_value() != (option.Value != RefOrbitBackend::Auto))
            return false;
    }
    for (const bool exists : seen)
        if (!exists)
            return false;
    return !FindByName("") && !FindByName("Count") && !FindByName("UnknownReferenceAlgorithm");
}
static_assert(ValidCatalog());

} // namespace

std::span<const RefOrbitBackendOption>
RefOrbitBackendPolicy::Catalog()
{
    return Backends;
}

const RefOrbitBackendOption &
RefOrbitBackendPolicy::Describe(RefOrbitBackend backend)
{
    for (const auto &option : Backends)
        if (option.Value == backend)
            return option;
    throw FractalSharkSeriousException("Invalid reference orbit backend");
}

std::optional<RefOrbitBackend>
RefOrbitBackendPolicy::Parse(std::string_view name)
{
    return FindByName(name);
}

std::optional<RefOrbitBackend>
RefOrbitBackendPolicy::FromCommand(FractalCommand command)
{
    return FindByCommand(command);
}

FractalCommand
RefOrbitBackendPolicy::MenuCommand(RefOrbitBackend backend)
{
    return Describe(backend).Command;
}

std::wstring_view
RefOrbitBackendPolicy::MenuLabel(RefOrbitBackend backend)
{
    // The portable menu holds a view for its entire lifetime. The display
    // names are ASCII and only these two entries carry a menu-specific suffix.
    static const auto labels = [] {
        std::array<std::wstring, BackendSlots> names;
        for (const auto &option : Backends) {
            const std::string_view name = option.DisplayName;
            names[static_cast<size_t>(option.Value)].assign(name.begin(), name.end());
        }
        names[static_cast<size_t>(RefOrbitBackend::HierarchicalReturnMap)] += L" (default)";
        names[static_cast<size_t>(RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed4)] += L" (broken)";
        return names;
    }();
    return labels.at(static_cast<size_t>(backend));
}

const char *
RefOrbitBackendPolicy::DisplayName(RefOrbitBackend backend)
{
    return Describe(backend).DisplayName;
}

const char *
RefOrbitBackendPolicy::GeneratorName(RefOrbitBackend generator)
{
    // Imported orbits carry the Auto sentinel because their producer is unknown.
    return generator == RefOrbitBackend::Auto ? "Unknown (loaded orbit)" : DisplayName(generator);
}

bool
RefOrbitBackendPolicy::IsMt9(RefOrbitBackend backend)
{
    return backend == RefOrbitBackend::MTPeriodicity9Karatsuba ||
           backend == RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision;
}

bool
RefOrbitBackendPolicy::IsGpu(RefOrbitBackend backend)
{
    // This predicate controls availability in a CPU-only process.
    return backend == RefOrbitBackend::GPU || backend == RefOrbitBackend::GpuDirect ||
           backend == RefOrbitBackend::HierarchicalGpuDirect ||
           backend == RefOrbitBackend::HierarchicalGpuNtt;
}

bool
RefOrbitBackendPolicy::RequiresReuse(RefOrbitBackend backend)
{
    return Describe(backend).Reuse;
}

bool
RefOrbitBackendPolicy::InvalidatesCache(RefOrbitBackend previous, RefOrbitBackend next)
{
    // Comparing forced GPU kernels or MT9 modes requires a fresh orbit,
    // including when the previous producer was chosen by Auto.
    const auto needsFresh = [](RefOrbitBackend backend) {
        return IsGpu(backend) || IsMt9(backend) || IsHierarchical(backend) ||
               backend == RefOrbitBackend::MTPeriodicity2;
    };
    return previous != next && (needsFresh(previous) || needsFresh(next));
}

bool
RefOrbitBackendPolicy::MatchesProducer(RefOrbitBackend planned, RefOrbitBackend producer)
{
    return planned != RefOrbitBackend::Auto && planned == producer;
}

RefOrbitProgressBackend
RefOrbitBackendPolicy::ProgressBackend(RefOrbitBackend generator)
{
    const auto progress = Describe(generator).Progress;
    if (!progress)
        throw FractalSharkSeriousException("Unresolved reference orbit producer");
    return *progress;
}

const char *
RefOrbitBackendPolicy::ProgressGenerator(RefOrbitProgressBackend progress)
{
    for (const auto &option : Backends)
        if (option.Progress == progress)
            return IsGpu(option.Value) || IsHierarchical(option.Value) ? option.DisplayName
                                                                       : ProgressCaption(progress);
    return "";
}

const char *
RefOrbitBackendPolicy::ProgressCaption(RefOrbitProgressBackend progress)
{
    switch (progress) {
        case RefOrbitProgressBackend::CpuST:
            return "CPU ST";
        case RefOrbitProgressBackend::CpuMT2:
            return "CPU MT2";
        case RefOrbitProgressBackend::CpuMT3:
            return "CPU MT3";
        case RefOrbitProgressBackend::CpuMT9:
            return "CPU MT9";
        case RefOrbitProgressBackend::HierarchicalReturnMap:
            return "Auto - Hierarchical";
        case RefOrbitProgressBackend::HierarchicalCpuST:
            return "CPU ST - Hierarchical";
        case RefOrbitProgressBackend::HierarchicalCpuMT2:
            return "CPU MT2 - Hierarchical";
        case RefOrbitProgressBackend::HierarchicalCpuMT3:
            return "CPU MT3 - Hierarchical";
        case RefOrbitProgressBackend::HierarchicalGpuDirect:
            return "GPU Direct - Hierarchical";
        case RefOrbitProgressBackend::HierarchicalGpuNtt:
            return "GPU NTT - Hierarchical";
        case RefOrbitProgressBackend::Direct:
            return "GPU DIRECT CONVOLUTION";
        case RefOrbitProgressBackend::Ntt:
            return "GPU NTT";
    }
    return "";
}

uint64_t
RefOrbitGpuPlan::WorkingBits() const
{
    return uint64_t{ActiveLimbs} * GpuReferenceLimbBits;
}

void
RefOrbitGpuPlan::CheckWidth() const
{
    if (StorageLimbs != 0)
        return;
    if (Arithmetic == HpShark::OrbitProduct::Complete)
        throw FractalSharkSeriousException("GPU Direct supports up to " +
                                           std::to_string(HpShark::DirectConvolution::MaxActive) +
                                           " limbs. Select Auto or GPU NTT.");
    throw FractalSharkSeriousException("Reference precision exceeds the GPU storage limit.");
}

RefOrbitBackend
RefOrbitDecision::InitialGenerator() const
{
    // MT5 delegates to MT3. The GPU session publishes its own identity
    // after checking device capacity, since Auto can fall back to NTT.
    if (Gpu)
        return RefOrbitBackend::Auto;
    return Backend == RefOrbitBackend::MTPeriodicity5 ? RefOrbitBackend::MTPeriodicity3 : Backend;
}

std::string
RefOrbitDecision::PlannedName() const
{
    if (Backend == RefOrbitBackend::Auto)
        return "Not used";
    const auto engine = Precision.Start == RefOrbitBackend::Auto ? Backend : Precision.Start;
    std::string name = RefOrbitBackendPolicy::DisplayName(engine);
    if (Precision.Error)
        return name + " (" + Precision.Error + ")";
    if (Gpu && !Gpu->StorageLimbs)
        name += " (exceeds supported width)";
    return name;
}

RefOrbitBackend
RefOrbitBackendPolicy::ApplyPrecisionOverride(RefOrbitBackend backend, uint64_t bits)
{
    if (bits != 0 && backend == RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision) {
        return RefOrbitBackend::MTPeriodicity9Karatsuba;
    }
    if (backend == RefOrbitBackend::GPU && bits > AutoGpuMaximumPrecisionBits) {
        return RefOrbitBackend::MTPeriodicity3;
    }
    return backend;
}

RefOrbitBackend
RefOrbitBackendPolicy::ResolveAuto(uint64_t precisionBits,
                                   bool gpuAvailable,
                                   const RenderAlgorithm &renderAlgorithm,
                                   size_t logicalProcessorCount)
{
    if (precisionBits < AutoMultithreadPrecisionBits) {
        return RefOrbitBackend::STPeriodicity;
    }
    // Medium-precision reuse changes the stored anchor and its padding.
    // Only an explicit reuse selection should change the coordinate budget.
    if (precisionBits < AutoKaratsubaPrecisionBits)
        return RefOrbitBackend::MTPeriodicity3;

    // HpShark::RoundToSupportedLimbCount saturates at the largest GPU bucket. Avoid silently
    // lowering requested precision when Auto exceeds that storage capacity.
    const bool mt9Available = logicalProcessorCount >= AutoKaratsubaMinimumLogicalProcessors;
    const uint64_t gpuMinimum = mt9Available ? AutoGpuWithMt9Bits : AutoGpuPrecisionBits;
    if (precisionBits >= gpuMinimum && precisionBits <= AutoGpuMaximumPrecisionBits && gpuAvailable &&
        static_cast<size_t>(renderAlgorithm.Algorithm) < AutoGpuReferenceCompatible.size() &&
        AutoGpuReferenceCompatible[static_cast<size_t>(renderAlgorithm.Algorithm)]) {
        return RefOrbitBackend::GPU;
    }

    // Unknown capacity also uses MT3 to avoid nine polling threads.
    if (!mt9Available) {
        return RefOrbitBackend::MTPeriodicity3;
    }
    return RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision;
}

HpShark::OrbitProduct
RefOrbitBackendPolicy::HybridProduct(uint32_t activeLimbs)
{
    // The first batch and every resumed batch use the same precision
    // crossover, regardless of run length or transform setup time.
    return activeLimbs <= HpShark::DirectConvolution::Policy::Render.SustainedWords &&
                   activeLimbs <= HpShark::DirectConvolution::MaxActive
               ? HpShark::OrbitProduct::Complete
               : HpShark::OrbitProduct::Transform;
}

RefOrbitDecision
RefOrbitBackendPolicy::PlanGpu(RefOrbitBackend requested,
                               uint64_t requestedBits,
                               uint64_t defaultBits,
                               uint64_t iterations)
{
    const bool automatic = requested == RefOrbitBackend::Auto;
    const bool hierarchicalAuto = requested == RefOrbitBackend::HierarchicalReturnMap;
    if (!automatic && !hierarchicalAuto && !IsGpu(requested))
        throw FractalSharkSeriousException("Expected a GPU reference orbit request");

    // Check the width in bits before adding any rounding bias. Rounding to a
    // storage family saturates and cannot by itself detect a too-wide request.
    const uint64_t bits = requestedBits ? requestedBits : defaultBits;
    // An explicit NTT override above the last bucket has the same MT3
    // fallback as an automatic quote. A forced Direct request stays forced.
    const auto eligible = ApplyPrecisionOverride(automatic ? RefOrbitBackend::GPU : requested,
                                                 automatic ? bits : requestedBits);
    if (!hierarchicalAuto && !IsGpu(eligible))
        return {requested, requestedBits, eligible, std::nullopt};

    // The hierarchical prefix must cover the actual (whole MPIR limb) precision.
    const bool direct =
        requested == RefOrbitBackend::GpuDirect || requested == RefOrbitBackend::HierarchicalGpuDirect;
    RefOrbitGpuPlan plan{automatic ? HpShark::OrbitProduct::Automatic
                         : direct  ? HpShark::OrbitProduct::Complete
                                   : HpShark::OrbitProduct::Transform};
    if (bits > AutoGpuMaximumPrecisionBits ||
        (direct && bits > uint64_t{HpShark::DirectConvolution::MaxActive} * GpuReferenceLimbBits))
        return {requested, requestedBits, requested, plan};

    const auto paddedBits =
        IsHierarchical(requested) ? (bits + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS * GMP_NUMB_BITS : bits;
    const auto limbs = (paddedBits + GpuReferenceLimbBits - 1) / GpuReferenceLimbBits;
    plan.StorageLimbs = HpShark::RoundToSupportedLimbCount(limbs);
    plan.ActiveLimbs = HpShark::GetReferenceEffectivePrecisionLimbs(limbs, plan.StorageLimbs);
    auto backend = requested;
    if (hierarchicalAuto) {
        plan.Arithmetic = HybridProduct(plan.ActiveLimbs);
    } else if (automatic) {
        const auto product =
            HpShark::DirectConvolution::Policy::Select(HpShark::ReferenceConsumer::Render,
                                                       plan.ActiveLimbs,
                                                       iterations,
                                                       HpShark::OrbitTables::Fresh);
        backend = product == HpShark::OrbitProduct::Complete ? RefOrbitBackend::GpuDirect
                                                             : RefOrbitBackend::GPU;
    }
    return {requested, requestedBits, backend, plan};
}

std::optional<RefOrbitGuard>
RefOrbitGuard::Parse(std::string_view value)
{
    if (value == "auto")
        return RefOrbitGuard{};
    if (value == "off" || value == "0")
        return RefOrbitGuard{RefOrbitGuardMode::Off, 0};
    if (value.empty())
        return std::nullopt;
    uint32_t bits{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, bits);
    if (parsed.ptr != end || parsed.ec != std::errc{} || !bits || bits > FractalLimits::MaxPrecisionBits)
        return std::nullopt;
    return RefOrbitGuard{RefOrbitGuardMode::Custom, bits};
}

std::string
RefOrbitGuard::Text() const
{
    if (Mode == RefOrbitGuardMode::Auto)
        return "auto";
    return Mode == RefOrbitGuardMode::Off ? "off" : std::to_string(Bits);
}

bool
RefOrbitPrecisionPlan::Matches(const RefOrbitPrecisionPlan &other) const
{
    return !Error && !other.Error && Guard == other.Guard && BaseBits == other.BaseBits &&
           ExtraBits == other.ExtraBits && InterpolationBits == other.InterpolationBits &&
           Start == other.Start;
}

namespace {
// At a refined center the last component can be as small as the amplified
// last bit of c. A nearby exact zero has no positive lower bound. This is
// a reserve for proposals, never permission to bypass the coordinate gate.
constexpr uint32_t ParameterSlackBits = 2 * GMP_NUMB_BITS; // MPIR can retain two extra words.
constexpr uint32_t ProjectionBits = std::numeric_limits<double>::digits;
// Two additional limbs are a policy choice for ill-conditioned node sets.
// Only the proposal for NEW interpolation error may spend them. Inherited
// uncertainty is propagated at its measured magnitude, even on Custom.
constexpr uint32_t InterpolationReserveBits = 2 * GMP_NUMB_BITS;

uint32_t
RecurrenceReserve(uint64_t limit)
{
    // At full width P the noise on |Z| < 4 is 2^(12-P). Use the
    // full iteration limit N, since the stopping row is still unknown.
    // bit_width(N) gives ceil(log2(N+1)) without overflowing at UINT64_MAX.
    // One factor of N+1 covers accumulation of up to N local errors, each
    // scaled by the largest transported sensitivity at this row. The
    // second leaves 1/(N+1) of that scale. Independent losses, inherited
    // error and cancellation still need their own checks (Lean charge_sum,
    // charge_spacing and GuardStage.guarded_chain).
    return ParameterSlackBits + ProjectionBits + uint32_t(ReturnMapNoiseBits) +
           2 * static_cast<uint32_t>(std::bit_width(limit));
}
} // namespace

uint32_t
RefOrbitBackendPolicy::AutomaticGuardBits(uint64_t iterations)
{
    // With N = 2^31 - 2 the sum is 128+53+12+62+128 = 383, rounded to
    // 384 bits. Even after spending 128 bits on interpolation, the local
    // charge is at most 2^(-BaseBits-128-53-2*bit_width(N)). At the
    // 64-bit renderer limit (2^63 - 2), the proposal rounds to 448 bits.
    // HierarchicalReference.guard_u64 and guard_minimal prove both thresholds
    // and minimality for this budget. Actual orbits can need less or more.
    return RoundToMpirLimbBits(RecurrenceReserve(iterations) + InterpolationReserveBits);
}

RefOrbitDecision
RefOrbitBackendPolicy::PlanHierarchical(RefOrbitBackend requested,
                                        uint64_t requestedBits,
                                        RefOrbitGuard guard,
                                        uint64_t defaultBits,
                                        uint64_t iterations,
                                        bool gpuAvailable,
                                        size_t logicalProcessorCount)
{
    const bool automatic = requested == RefOrbitBackend::HierarchicalReturnMap;
    const uint64_t nominal = requestedBits ? requestedBits : defaultBits;
    RefOrbitDecision plan{requested, requestedBits, requested, std::nullopt};
    auto &precision = plan.Precision;
    precision.Guard = guard;
    if (nominal > FractalLimits::MaxPrecisionBits) {
        precision.Error = "Reference precision exceeds the application limit.";
        return plan;
    }
    precision.BaseBits = RoundToMpirLimbBits(static_cast<uint32_t>(nominal));
    const bool available = gpuAvailable && nominal <= AutoGpuMaximumPrecisionBits;
    const bool cpu = IsHierarchicalCpu(requested) ||
                     (automatic && (!available || precision.BaseBits < RefOrbitFitCeiling));
    if (cpu) {
        const bool parallel = nominal >= HierarchicalParallelBits && logicalProcessorCount >= 2;
        precision.Start = automatic ? (parallel ? RefOrbitBackend::HierarchicalCpuMT2
                                                : RefOrbitBackend::HierarchicalCpuST)
                                    : requested;
        // A CPU start can still use the CUDA fitter. Only a CPU-only
        // calculation resolves to a fixed CPU team for its entire lifetime.
        if (automatic && !available)
            plan.Backend = precision.Start;
    } else {
        plan.Gpu = PlanGpu(requested, requestedBits, defaultBits, iterations).Gpu;
        precision.Start = plan.Gpu->Arithmetic == HpShark::OrbitProduct::Complete
                              ? RefOrbitBackend::HierarchicalGpuDirect
                              : RefOrbitBackend::HierarchicalGpuNtt;
        if (!plan.Gpu->StorageLimbs || !gpuAvailable) {
            precision.Error = !gpuAvailable
                                  ? "Hierarchical GPU engine requires CUDA."
                                  : "Base precision exceeds the selected GPU engine's capacity.";
            return plan;
        }
    }

    const bool custom = guard.Mode == RefOrbitGuardMode::Custom;
    if (guard.Mode == RefOrbitGuardMode::Off)
        precision.Reason = "disabled";
    else if (custom) {
        if (!guard.Bits || guard.Bits > FractalLimits::MaxPrecisionBits) {
            precision.Error = "Custom guard bits are outside the supported range.";
            return plan;
        }
        precision.ExtraBits = RoundToMpirLimbBits(guard.Bits);
    } else if (requestedBits)
        precision.Reason = "explicit base precision";
    else if (cpu)
        precision.Reason = "CPU start";
    else if (precision.BaseBits < RefOrbitFitCeiling)
        precision.Reason = "below sparse interpolation width";
    else if (iterations < 3 * RefOrbitSparseReturns::MinimumLength)
        precision.Reason = "iteration limit too short for three sparse passages";
    else
        precision.ExtraBits = AutomaticGuardBits(iterations);

    const uint64_t width = uint64_t{precision.BaseBits} + precision.ExtraBits;
    if (width > FractalLimits::MaxPrecisionBits) {
        precision.Error = "Base precision plus guard bits exceeds the application limit.";
        return plan;
    }
    if (cpu) {
        if (automatic && available && width <= AutoGpuMaximumPrecisionBits)
            plan.Gpu = PlanGpu(requested, 0, width, iterations).Gpu;
        else if (automatic)
            plan.Backend = precision.Start;
    } else if (precision.ExtraBits) {
        // Custom may buy a larger grid, never a different starting product.
        // The ordinary crossover is a speed choice, not Direct's hard limit.
        const auto proposed = custom ? precision.Start : requested;
        const auto wider = *PlanGpu(proposed, 0, width, iterations).Gpu;
        const auto &base = *plan.Gpu;
        if (!wider.StorageLimbs) {
            if (custom) {
                precision.Error = "Guarded precision exceeds the starting GPU engine's capacity. "
                                  "Reduce guard bits or select a different engine.";
                return plan;
            }
            precision.Reason = "GPU capacity limit";
        } else if (!custom && wider.Arithmetic != base.Arithmetic)
            precision.Reason = "would change the starting engine";
        else if (!custom && wider.StorageLimbs != base.StorageLimbs)
            precision.Reason = "would require a larger GPU allocation";
        else if (!custom && base.Arithmetic == HpShark::OrbitProduct::Transform &&
                 RefOrbitTransformLength(base.StorageLimbs, uint32_t(base.WorkingBits())) !=
                     RefOrbitTransformLength(wider.StorageLimbs, uint32_t(wider.WorkingBits())))
            precision.Reason = "would require a longer NTT";
        else
            plan.Gpu = wider;
        if (precision.Reason)
            precision.ExtraBits = 0;
    }
    // Custom reserves smaller than the recurrence budget cannot claim
    // any interpolation headroom. Saturate before unsigned subtraction.
    const auto required = RecurrenceReserve(iterations);
    if (precision.ExtraBits > required)
        precision.InterpolationBits = std::min(InterpolationReserveBits, precision.ExtraBits - required);
    return plan;
}

RefOrbitDecision
RefOrbitBackendPolicy::Resolve(RefOrbitBackend requested,
                               uint64_t requestedBits,
                               RefOrbitGuard guard,
                               const Fractal &fractal,
                               size_t logicalProcessorCount)
{
    const auto bits = HighPrecision::defaultPrecisionInBits();
    const auto limit = fractal.GetNumIterationsRT();
    if (IsHierarchical(requested))
        return PlanHierarchical(
            requested, requestedBits, guard, bits, limit, !fractal.GpuBypassed(), logicalProcessorCount);
    auto backend = requested;
    if (requested == RefOrbitBackend::Auto) {
        // Estimate the unpadded view directly. The normal precision query
        // itself asks RequiresReuse(), which resolves Auto.
        backend = ResolveAuto(Fractal::GetPrecision(fractal.GetPtz(), false),
                              !fractal.GpuBypassed(),
                              fractal.GetRenderAlgorithm(),
                              logicalProcessorCount);
    }
    auto plan = IsGpu(backend) ? PlanGpu(requested, requestedBits, bits, limit)
                               : RefOrbitDecision{requested,
                                                  requestedBits,
                                                  ApplyPrecisionOverride(backend, requestedBits),
                                                  std::nullopt};
    plan.Precision.BaseBits = static_cast<uint32_t>(requestedBits ? requestedBits : bits);
    return plan;
}

std::string
RefOrbitBackendPolicy::Description()
{
    // A fresh render has no reusable transform tables. Use the same prices
    // and catalog spellings as the selector, including the strict break-even test.
    constexpr auto rate = HpShark::DirectConvolution::Policy::Render;
    const auto mt3 = Describe(RefOrbitBackend::MTPeriodicity3).Name;
    const auto mt9 = Describe(RefOrbitBackend::MTPeriodicity9Karatsuba).Name;
    const auto dynamic = Describe(RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision).Name;
    std::ostringstream policy;
    policy << "                    Auto uses estimated precision bits without reuse padding\n"
           << "                      <" << AutoMultithreadPrecisionBits << "    "
           << Describe(RefOrbitBackend::STPeriodicity).Name << "\n"
           << "                      " << AutoMultithreadPrecisionBits << '-'
           << AutoKaratsubaPrecisionBits - 1 << "    " << mt3 << " (intermediate reuse is manual only)\n"
           << "                      >=" << AutoKaratsubaPrecisionBits << "      " << dynamic << "\n"
           << "                                  with at least " << AutoKaratsubaMinimumLogicalProcessors
           << " logical processors, otherwise " << mt3 << "\n"
           << "                    GPU priority starts at " << AutoGpuWithMt9Bits
           << " bits with MT9 available or " << AutoGpuPrecisionBits << " bits otherwise,\n"
           << "                    up to " << AutoGpuMaximumPrecisionBits << " bits inclusive.\n"
           << "                    GPU and GPUDirect require CUDA and an HDR perturbation renderer.\n"
           << "                    Auto prefers Direct through " << rate.SustainedWords
           << " active 32-bit limbs. Up to " << HpShark::DirectConvolution::MaxActive << " limbs,\n"
           << "                    it prefers Direct when (limbs - " << rate.SustainedWords
           << ") * iterations * " << rate.ExtraWordNs << " < "
           << HpShark::DirectConvolution::Policy::SetupCreditNs << " ns.\n"
           << "                    Otherwise it uses NTT, including when Direct cannot launch.\n"
           << "                    Explicit reference choices bypass Auto.\n"
           << "                    " << mt9
           << " uses eight workers plus the caller at fixed precision.\n"
           << "                    " << dynamic << " adjusts working precision.\n"
           << "                    Failed certification checks warn and continue.\n"
           << "                    " << Describe(RefOrbitBackend::GPU).Name << " forces NTT. "
           << Describe(RefOrbitBackend::GpuDirect).Name << " forces Direct Convolution.\n"
           << "                    AdaptiveReturnMap selects Auto - Hierarchical (CPU, Direct or NTT).\n"
           << "                    For CPU stages it selects MT2 from " << HierarchicalParallelBits
           << " bits with at least two logical processors, else ST.\n"
           << "                    AdaptiveCpuST, AdaptiveCpuMT2, AdaptiveCpuMT3, AdaptiveGpuDirect and "
              "AdaptiveGpuNtt\n"
           << "                    pin the recurrence engine while retaining adaptive precision.\n"
           << "                    Hierarchical allows one ULP per component vs. the full-width start "
              "engine.\n"
           << "                    --allow-adaptive-restart permits an ordinary rebuild on failure.\n";
    return policy.str();
}

} // namespace FractalShark
