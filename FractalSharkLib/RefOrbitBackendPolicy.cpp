#include "stdafx.h"

#include "DirectConvolutionSession.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "GpuPrecisionDispatch.h"
#include "RefOrbitBackendPolicy.h"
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
                constexpr bool hdrDoubleFloat =
                    std::is_same_v<typename RenderAlg::MainType, HDRFloat<CudaDblflt<MattDblflt>>>;
                // GPU generation publishes plain entries. Scaled rendering requires Bad
                // bookkeeping; compressed double-float rendering lacks plain-to-compressed
                // materialization before conversion. Both must use CPU generation in Auto.
                compatible[static_cast<size_t>(RenderAlg::Algorithm)] =
                    RenderAlg::RequiresReferencePoints && hdrReference &&
                    RenderAlg::Algorithm != RenderAlgorithmEnum::GpuHDRx32PerturbedScaled &&
                    !(hdrDoubleFloat && RenderAlg::RequiresCompression);
            };
            (populate(renderAlgorithms), ...);
        },
        RenderAlgorithmsTuple);
    return compatible;
}();

// CLI and movie help enumerate this order. Only the historical GPUDirect
// family request has no menu command. The menu exposes its individual kernels.
constexpr std::array<RefOrbitBackendOption, static_cast<size_t>(RefOrbitBackend::Count)> Backends{{
    {RefOrbitBackend::Auto, "Auto", "Auto", FractalCommand::PerturbationAuto, std::nullopt},
    {RefOrbitBackend::ST,
     "ST",
     "Single Thread (ST)",
     FractalCommand::PerturbationSinglethread,
     OrbitProgressBackend::CpuST},
    {RefOrbitBackend::MT,
     "MT",
     "Multi Thread (MT)",
     FractalCommand::PerturbationMultithread,
     OrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::STPeriodicity,
     "STPeriodicity",
     "ST + Periodicity",
     FractalCommand::PerturbationSinglethreadPeriodicity,
     OrbitProgressBackend::CpuST},
    {RefOrbitBackend::MTPeriodicity3,
     "MTPeriodicity3",
     "MT3 + Periodicity",
     FractalCommand::PerturbationMultithread2Periodicity,
     OrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighSTMed,
     "MTPeriodicity3PerturbMTHighSTMed",
     "MT3 + Periodicity + Perturb ST",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighStmed,
     OrbitProgressBackend::CpuST,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed1,
     "MTPeriodicity3PerturbMTHighMTMed1",
     "MT3 + Periodicity + Perturb MT v1",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed1,
     OrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed2,
     "MTPeriodicity3PerturbMTHighMTMed2",
     "MT3 + Periodicity + Perturb MT v2",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed2,
     OrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3,
     "MTPeriodicity3PerturbMTHighMTMed3",
     "MT3 + Periodicity + Perturb MT v3",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed3,
     OrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed4,
     "MTPeriodicity3PerturbMTHighMTMed4",
     "MT3 + Periodicity + Perturb MT v4",
     FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed4,
     OrbitProgressBackend::CpuMT3,
     true},
    {RefOrbitBackend::MTPeriodicity5,
     "MTPeriodicity5",
     "MT5 + Periodicity",
     FractalCommand::PerturbationMultithread5Periodicity,
     OrbitProgressBackend::CpuMT3},
    {RefOrbitBackend::MTPeriodicity9Karatsuba,
     "MTPeriodicity9Karatsuba",
     "MT9 + Periodicity + Karatsuba",
     FractalCommand::PerturbationMultithread9KaratsubaPeriodicity,
     OrbitProgressBackend::CpuMT9},
    {RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision,
     "MTPeriodicity9KaratsubaDynamicPrecision",
     "MT9 + Periodicity + Karatsuba + Dynamic Precision",
     FractalCommand::PerturbationMultithread9KaratsubaDynamicPrecision,
     OrbitProgressBackend::CpuMT9},
    {RefOrbitBackend::GPU, "GPU", "GPU NTT", FractalCommand::PerturbationGpu, OrbitProgressBackend::Ntt},
    {RefOrbitBackend::GpuDirect,
     "GPUDirect",
     "GPU Direct Convolution",
     FractalCommand::None,
     std::nullopt,
     false,
     HpShark::DirectConvolution::DirectLayout::Automatic},
    {RefOrbitBackend::GpuDirectParallel,
     "GPUDirectParallel",
     "GPU Direct Parallel",
     FractalCommand::PerturbationGpuDirectParallel,
     OrbitProgressBackend::DirectParallel,
     false,
     HpShark::DirectConvolution::DirectLayout::Parallel},
    {RefOrbitBackend::GpuDirectPaired,
     "GPUDirectPaired",
     "GPU Direct Paired",
     FractalCommand::PerturbationGpuDirectPaired,
     OrbitProgressBackend::DirectPaired,
     false,
     HpShark::DirectConvolution::DirectLayout::Paired},
    {RefOrbitBackend::GpuDirectLegacy,
     "GPUDirectLegacy",
     "GPU Direct Legacy",
     FractalCommand::PerturbationGpuDirectLegacy,
     OrbitProgressBackend::DirectLegacy,
     false,
     HpShark::DirectConvolution::DirectLayout::Legacy},
}};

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
    std::array<bool, Backends.size()> seen{};
    for (const auto &option : Backends) {
        const auto index = static_cast<size_t>(option.Value);
        if (index >= seen.size() || seen[index] || option.Name.empty() ||
            FindByName(option.Name) != option.Value || !option.DisplayName || !*option.DisplayName)
            return false;
        seen[index] = true;
        const bool family = option.Value == RefOrbitBackend::GpuDirect;
        if (family != (option.Command == FractalCommand::None) ||
            (!family && FindByCommand(option.Command) != option.Value) ||
            option.Progress.has_value() == (family || option.Value == RefOrbitBackend::Auto))
            return false;
        if (option.Layout) {
            if (family != (*option.Layout == HpShark::DirectConvolution::DirectLayout::Automatic))
                return false;
            for (const auto &other : Backends)
                if (other.Value != option.Value &&
                    (other.Layout == option.Layout ||
                     (option.Progress && other.Progress == option.Progress)))
                    return false;
        }
    }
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
    const auto command = Describe(backend).Command;
    return command == FractalCommand::None ? Describe(RefOrbitBackend::Auto).Command : command;
}

std::wstring_view
RefOrbitBackendPolicy::MenuLabel(RefOrbitBackend backend)
{
    // The portable menu holds a view for its entire lifetime. The display
    // names are ASCII and only these two entries carry a menu-specific suffix.
    static const auto labels = [] {
        std::array<std::wstring, Backends.size()> names;
        for (const auto &option : Backends) {
            const std::string_view name = option.DisplayName;
            names[static_cast<size_t>(option.Value)].assign(name.begin(), name.end());
        }
        names[static_cast<size_t>(RefOrbitBackend::Auto)] += L" (default)";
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
RefOrbitBackendPolicy::IsDirect(RefOrbitBackend backend)
{
    return Describe(backend).Layout.has_value();
}

bool
RefOrbitBackendPolicy::IsGpu(RefOrbitBackend backend)
{
    return backend == RefOrbitBackend::GPU || IsDirect(backend);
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
    const auto needsFresh = [](RefOrbitBackend backend) { return IsGpu(backend) || IsMt9(backend); };
    return previous != next && (needsFresh(previous) || needsFresh(next));
}

bool
RefOrbitBackendPolicy::MatchesProducer(RefOrbitBackend planned, RefOrbitBackend producer)
{
    // A family quote is satisfied by either optimized kernel. Auto can
    // fall back to NTT on the device but never elects Legacy.
    if (planned == RefOrbitBackend::GpuDirect)
        return producer == RefOrbitBackend::GpuDirectParallel ||
               producer == RefOrbitBackend::GpuDirectPaired;
    return planned != RefOrbitBackend::Auto && planned == producer;
}

RefOrbitBackend
RefOrbitBackendPolicy::DirectGenerator(HpShark::DirectConvolution::DirectLayout layout)
{
    for (const auto &option : Backends)
        if (option.Layout == layout && option.Progress)
            return option.Value;
    throw FractalSharkSeriousException("GPU Direct session has no resolved kernel");
}

OrbitProgressBackend
RefOrbitBackendPolicy::ProgressBackend(RefOrbitBackend generator)
{
    const auto progress = Describe(generator).Progress;
    if (!progress)
        throw FractalSharkSeriousException("Unresolved reference orbit producer");
    return *progress;
}

const char *
RefOrbitBackendPolicy::ProgressGenerator(OrbitProgressBackend progress)
{
    for (const auto &option : Backends)
        if (option.Progress == progress)
            return IsGpu(option.Value) ? option.DisplayName : ProgressCaption(progress);
    return "";
}

const char *
RefOrbitBackendPolicy::ProgressCaption(OrbitProgressBackend progress)
{
    switch (progress) {
        case OrbitProgressBackend::CpuST:
            return "CPU ST";
        case OrbitProgressBackend::CpuMT3:
            return "CPU MT3";
        case OrbitProgressBackend::CpuMT9:
            return "CPU MT9";
        case OrbitProgressBackend::DirectParallel:
            return "GPU DIRECT PARALLEL";
        case OrbitProgressBackend::DirectPaired:
            return "GPU DIRECT PAIRED";
        case OrbitProgressBackend::DirectLegacy:
            return "GPU DIRECT LEGACY";
        case OrbitProgressBackend::Ntt:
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
    // after checking device capacity and resolving the requested layout.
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

RefOrbitDecision
RefOrbitBackendPolicy::PlanGpu(RefOrbitBackend requested,
                               uint64_t requestedBits,
                               uint64_t defaultBits,
                               uint64_t iterations)
{
    const bool automatic = requested == RefOrbitBackend::Auto;
    if (!automatic && !IsGpu(requested))
        throw FractalSharkSeriousException("Expected a GPU reference orbit request");

    // Check the width in bits before adding any rounding bias. Rounding to a
    // storage family saturates and cannot by itself detect a too-wide request.
    const uint64_t bits = requestedBits ? requestedBits : defaultBits;
    // An explicit NTT override above the last bucket has the same MT3
    // fallback as an automatic quote. A forced Direct request stays forced.
    const auto eligible = ApplyPrecisionOverride(automatic ? RefOrbitBackend::GPU : requested,
                                                 automatic ? bits : requestedBits);
    if (!IsGpu(eligible))
        return {requested, requestedBits, eligible, std::nullopt};

    const auto layout = Describe(requested).Layout;
    RefOrbitGpuPlan plan{automatic ? HpShark::OrbitProduct::Automatic
                         : layout  ? HpShark::OrbitProduct::Complete
                                   : HpShark::OrbitProduct::Transform,
                         layout.value_or(HpShark::DirectConvolution::DirectLayout::Automatic)};
    if (bits > AutoGpuMaximumPrecisionBits ||
        (layout && bits > uint64_t{HpShark::DirectConvolution::MaxActive} * GpuReferenceLimbBits))
        return {requested, requestedBits, requested, plan};

    const auto limbs = (bits + GpuReferenceLimbBits - 1) / GpuReferenceLimbBits;
    plan.StorageLimbs = HpShark::RoundToSupportedLimbCount(limbs);
    plan.ActiveLimbs = HpShark::GetReferenceEffectivePrecisionLimbs(limbs, plan.StorageLimbs);
    auto backend = requested;
    if (automatic) {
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
    if (IsGpu(backend))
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
        << "                    GPU backends require CUDA and a compatible HDR perturbation renderer.\n"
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
        << Describe(RefOrbitBackend::GpuDirect).Name << " selects Parallel or Paired.\n"
        << "                    " << Describe(RefOrbitBackend::GpuDirectParallel).Name << ", "
        << Describe(RefOrbitBackend::GpuDirectPaired).Name << " and "
        << Describe(RefOrbitBackend::GpuDirectLegacy).Name << " force a kernel.\n";
    return policy.str();
}

} // namespace FractalShark
