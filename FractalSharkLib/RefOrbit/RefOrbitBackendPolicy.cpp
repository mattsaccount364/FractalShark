#include "stdafx.h"

#include "DirectConvolutionSession.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "GpuPrecisionDispatch.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RenderAlgorithm.h"

#include <array>
#include <sstream>
#include <tuple>
#include <type_traits>

namespace FractalShark {
namespace {

constexpr uint64_t AutoMultithreadPrecisionBits = 640;
constexpr uint64_t AutoReusePrecisionBits = 4'096;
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
    {RefOrbitBackend::AdaptiveReturnMap,
     "AdaptiveReturnMap",
     "Auto - Adaptive (Experimental)",
     FractalCommand::PerturbationAdaptiveReturnMap,
     RefOrbitProgressBackend::AdaptiveReturnMap},
    {RefOrbitBackend::AdaptiveCpuST,
     "AdaptiveCpuST",
     "CPU ST - Adaptive",
     FractalCommand::PerturbationAdaptiveCpuST,
     RefOrbitProgressBackend::AdaptiveCpuST},
    {RefOrbitBackend::AdaptiveCpuMT2,
     "AdaptiveCpuMT2",
     "CPU MT2 - Adaptive",
     FractalCommand::PerturbationAdaptiveCpuMT2,
     RefOrbitProgressBackend::AdaptiveCpuMT2},
    {RefOrbitBackend::AdaptiveCpuMT3,
     "AdaptiveCpuMT3",
     "CPU MT3 - Adaptive",
     FractalCommand::PerturbationAdaptiveCpuMT3,
     RefOrbitProgressBackend::AdaptiveCpuMT3},
    {RefOrbitBackend::AdaptiveGpuDirect,
     "AdaptiveGpuDirect",
     "GPU Direct - Adaptive",
     FractalCommand::PerturbationAdaptiveGpuDirect,
     RefOrbitProgressBackend::AdaptiveGpuDirect},
    {RefOrbitBackend::AdaptiveGpuNtt,
     "AdaptiveGpuNtt",
     "GPU NTT - Adaptive",
     FractalCommand::PerturbationAdaptiveGpuNtt,
     RefOrbitProgressBackend::AdaptiveGpuNtt},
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
        names[static_cast<size_t>(RefOrbitBackend::AdaptiveReturnMap)] += L" (default)";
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
           backend == RefOrbitBackend::AdaptiveGpuDirect || backend == RefOrbitBackend::AdaptiveGpuNtt;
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
        return IsGpu(backend) || IsMt9(backend) || IsAdaptive(backend) ||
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
            return IsGpu(option.Value) || IsAdaptive(option.Value) ? option.DisplayName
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
        case RefOrbitProgressBackend::AdaptiveReturnMap:
            return "Auto - Adaptive";
        case RefOrbitProgressBackend::AdaptiveCpuST:
            return "CPU ST - Adaptive";
        case RefOrbitProgressBackend::AdaptiveCpuMT2:
            return "CPU MT2 - Adaptive";
        case RefOrbitProgressBackend::AdaptiveCpuMT3:
            return "CPU MT3 - Adaptive";
        case RefOrbitProgressBackend::AdaptiveGpuDirect:
            return "GPU Direct - Adaptive";
        case RefOrbitProgressBackend::AdaptiveGpuNtt:
            return "GPU NTT - Adaptive";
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
    std::string name = RefOrbitBackendPolicy::DisplayName(Backend);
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
    if (precisionBits < AutoReusePrecisionBits) {
        return RefOrbitBackend::MTPeriodicity3;
    }
    if (precisionBits < AutoKaratsubaPrecisionBits) {
        return RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3;
    }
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
    const bool adaptiveAuto = requested == RefOrbitBackend::AdaptiveReturnMap;
    if (!automatic && !adaptiveAuto && !IsGpu(requested))
        throw FractalSharkSeriousException("Expected a GPU reference orbit request");

    // Check the width in bits before adding any rounding bias. Rounding to a
    // storage family saturates and cannot by itself detect a too-wide request.
    const uint64_t bits = requestedBits ? requestedBits : defaultBits;
    // An explicit NTT override above the last bucket has the same MT3
    // fallback as an automatic quote. A forced Direct request stays forced.
    const auto eligible = ApplyPrecisionOverride(automatic ? RefOrbitBackend::GPU : requested,
                                                 automatic ? bits : requestedBits);
    if (!adaptiveAuto && !IsGpu(eligible))
        return {requested, requestedBits, eligible, std::nullopt};

    // The adaptive prefix must cover the actual (whole MPIR limb) precision.
    const bool direct =
        requested == RefOrbitBackend::GpuDirect || requested == RefOrbitBackend::AdaptiveGpuDirect;
    RefOrbitGpuPlan plan{automatic ? HpShark::OrbitProduct::Automatic
                         : direct  ? HpShark::OrbitProduct::Complete
                                   : HpShark::OrbitProduct::Transform};
    if (bits > AutoGpuMaximumPrecisionBits ||
        (direct && bits > uint64_t{HpShark::DirectConvolution::MaxActive} * GpuReferenceLimbBits))
        return {requested, requestedBits, requested, plan};

    const auto paddedBits =
        IsAdaptive(requested) ? (bits + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS * GMP_NUMB_BITS : bits;
    const auto limbs = (paddedBits + GpuReferenceLimbBits - 1) / GpuReferenceLimbBits;
    plan.StorageLimbs = HpShark::RoundToSupportedLimbCount(limbs);
    plan.ActiveLimbs = HpShark::GetReferenceEffectivePrecisionLimbs(limbs, plan.StorageLimbs);
    auto backend = requested;
    if (adaptiveAuto) {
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

RefOrbitDecision
RefOrbitBackendPolicy::Resolve(RefOrbitBackend requested,
                               uint64_t requestedBits,
                               const Fractal &fractal,
                               size_t logicalProcessorCount)
{
    auto backend = requested;
    if (requested == RefOrbitBackend::Auto) {
        // The normal precision query asks RequiresReuse(), which resolves Auto.
        // Estimate directly from the unpadded view to break that dependency.
        backend = ResolveAuto(Fractal::GetPrecision(fractal.GetPtz(), false),
                              !fractal.GpuBypassed(),
                              fractal.GetRenderAlgorithm(),
                              logicalProcessorCount);
    }
    if (backend == RefOrbitBackend::AdaptiveReturnMap) {
        const auto bits = requestedBits ? requestedBits : HighPrecision::defaultPrecisionInBits();
        if (fractal.GpuBypassed() || bits > AutoGpuMaximumPrecisionBits) {
            // Select the team once for the reference. Precision can still
            // vary at every step without waking workers at each crossover.
            constexpr size_t mt2Threads = 2;
            const bool parallel = bits >= AdaptiveParallelBits && logicalProcessorCount >= mt2Threads;
            backend = parallel ? RefOrbitBackend::AdaptiveCpuMT2 : RefOrbitBackend::AdaptiveCpuST;
        }
    }
    if (IsGpu(backend) || backend == RefOrbitBackend::AdaptiveReturnMap)
        return PlanGpu(requested,
                       requestedBits,
                       HighPrecision::defaultPrecisionInBits(),
                       fractal.GetNumIterationsRT());
    return {requested, requestedBits, ApplyPrecisionOverride(backend, requestedBits), std::nullopt};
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
    policy
        << "                    Auto uses estimated precision bits without reuse padding\n"
        << "                      <" << AutoMultithreadPrecisionBits << "    "
        << Describe(RefOrbitBackend::STPeriodicity).Name << "\n"
        << "                      " << AutoMultithreadPrecisionBits << '-' << AutoReusePrecisionBits - 1
        << "    " << mt3 << "\n"
        << "                      " << AutoReusePrecisionBits << '-' << AutoKaratsubaPrecisionBits - 1
        << "   " << Describe(RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3).Name << "\n"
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
        << "                    " << mt9 << " uses eight workers plus the caller at fixed precision.\n"
        << "                    " << dynamic << " adjusts working precision.\n"
        << "                    Failed certification checks warn and continue.\n"
        << "                    " << Describe(RefOrbitBackend::GPU).Name << " forces NTT. "
        << Describe(RefOrbitBackend::GpuDirect).Name << " forces Direct Convolution.\n"
        << "                    AdaptiveReturnMap selects CPU, Direct or NTT at dynamic precision.\n"
        << "                    For CPU stages it selects MT2 from " << AdaptiveParallelBits
        << " bits with at least two logical processors, else ST.\n"
        << "                    AdaptiveCpuST, AdaptiveCpuMT2, AdaptiveCpuMT3, AdaptiveGpuDirect and "
           "AdaptiveGpuNtt\n"
        << "                    pin the recurrence engine while retaining adaptive precision.\n"
        << "                    Adaptive allows one ULP relative to the starting engine at full width.\n"
        << "                    --allow-adaptive-restart permits an ordinary rebuild on failure.\n";
    return policy.str();
}

} // namespace FractalShark
