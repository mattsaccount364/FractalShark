#include "stdafx.h"
#include "OrbitProgress.h"
#include "ReferenceOrbitView.h"

#include "AbortMonitor.h"
#include "CertifiedReturnMap.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "Fractal.h"
#include "HybridReturnMap.h"
#include "PerturbationResults.h"
#include "RefOrbitCalc.h"
#include "RefOrbitKaratsuba.h"
#include "RefOrbitPrecision.h"
#include "RefOrbitPublication.h"
#include "ReturnMapDriver.h"

#include "ExactImagina.h"
#include "Exceptions.h"
#include "ImaginaOrbit.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "MpirSerialization.h"
#include "OrbitParameterPack.h"
#include "PointZoomBBConverter.h"
#include "PrecisionCalculator.h"
#include "RecommendedSettings.h"
#include "RenderAlgorithm.h"
#include "SaveFileTransaction.h"
#include "ScopedMpir.h"

#include "DirectConvolutionSession.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "KernelInvoke.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <math.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <vector>

// clang-format off
#include "GlIncludes.h"
// clang-format on

#include <filesystem>
#include <immintrin.h>
#include <string>
#include <string_view>
#include <tuple>

namespace FractalShark {

namespace {

bool
IsObsoleteNativeOrbitCache(const std::filesystem::path &metadata)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(metadata, error))) {
        return false;
    }

    // A version mismatch invalidates any native bundle. Check the typed
    // header before deleting files because other applications also use .met.
    std::ifstream input(metadata, std::ios::binary);
    std::string version, iterationType, scalarType, extras, firstField;
    size_t orbitSize{};
    if (!(input >> version) || version == PerturbationResultsBase::Version ||
        !(input >> orbitSize >> iterationType >> scalarType >> extras >> firstField)) {
        return false;
    }

    constexpr std::array<std::string_view, 6> scalarTypes{"float",
                                                          "double",
                                                          "CudaDblflt<MattDblflt>",
                                                          "HDRFloat<float>",
                                                          "HDRFloat<double>",
                                                          "HDRFloat<CudaDblflt<MattDblflt>>"};
    return (iterationType == "uint32_t" || iterationType == "uint64_t") &&
           std::ranges::find(scalarTypes, std::string_view{scalarType}) != scalarTypes.end() &&
           (extras == "PerturbExtras::Disable" || extras == "PerturbExtras::SimpleCompression" ||
            extras == "PerturbExtras::Bad") &&
           firstField == "PrecisionInBits:";
}

void
RemoveObsoleteNativeOrbitCache(const std::filesystem::path &metadata)
{
    const auto sibling = [&](GrowableVectorTypes type) {
        auto path = metadata;
        path.replace_extension(GetFileExtension(type));
        return path;
    };
    const std::array paths{
        sibling(GrowableVectorTypes::GPUReferenceIter),
        sibling(GrowableVectorTypes::LAInfoDeep),
        sibling(GrowableVectorTypes::LAStageInfo),
        std::filesystem::path{sibling(GrowableVectorTypes::LAInfoDeep)}.concat(".index"),
        metadata};

    for (const auto &path : paths) {
        std::error_code error;
        const auto status = std::filesystem::symlink_status(path, error);
        if (status.type() != std::filesystem::file_type::not_found &&
            (error || !std::filesystem::is_regular_file(status))) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << L"Cannot remove obsolete native reference cache entry: "
                << FractalShark::Platform::FromFsPath(path);
            return;
        }
    }

    // Keep the metadata as the version marker until all companions are gone.
    // A locked file leaves the entry eligible for cleanup on the next load.
    for (const auto &path : paths) {
        std::error_code error;
        std::filesystem::remove(path, error);
        if (error) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << L"Cannot remove obsolete native reference cache entry: "
                << FractalShark::Platform::FromFsPath(path);
            return;
        }
    }
}

// Fresh anchors and replays must select matching template specializations.
// The ST reader is the exception: it consumes the compressed v3 anchor with
// its original v1 replay loop. Keep that pairing next to the four MT3 pairs.
template <class SingleThreaded, class MultiThreaded>
decltype(auto)
DispatchReferenceReuse(FractalShark::RefOrbitBackend backend,
                       SingleThreaded singleThreaded,
                       MultiThreaded multiThreaded)
{
    switch (backend) {
        case FractalShark::RefOrbitBackend::MTPeriodicity3PerturbMTHighSTMed:
            return singleThreaded.template
            operator()<RefOrbitCalc::ReuseMode::SaveForReuse3, RefOrbitCalc::ReuseMode::SaveForReuse1>();
        case FractalShark::RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed1:
            return multiThreaded.template operator()<RefOrbitCalc::ReuseMode::SaveForReuse1>();
        case FractalShark::RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed2:
            return multiThreaded.template operator()<RefOrbitCalc::ReuseMode::SaveForReuse2>();
        case FractalShark::RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed3:
            return multiThreaded.template operator()<RefOrbitCalc::ReuseMode::SaveForReuse3>();
        case FractalShark::RefOrbitBackend::MTPeriodicity3PerturbMTHighMTMed4:
            return multiThreaded.template operator()<RefOrbitCalc::ReuseMode::SaveForReuse4>();
        default:
            throw FractalSharkSeriousException("Invalid reference replay backend");
    }
}

template <class Results>
mp_bitcnt_t
CpuReferencePrecisionBits(const Results &results, RefOrbitCalc::ReuseMode reuse)
{
    const auto requestedBits = results.GetReferencePrecisionKey().RequestedBits;
    if (requestedBits == 0) {
        // A viewport may have been installed before the user selected reuse.
        // Its MPIR default then lacks the extra digits promised to later
        // replays. Give every operand (including the worker scratch) at
        // least the advertised anchor width without changing the viewport.
        const auto anchor = results.GetAuthoritativePrecisionInBits();
        return anchor == 0 ? 0
                           : static_cast<mp_bitcnt_t>(
                                 std::max<uint64_t>(anchor, HighPrecision::defaultPrecisionInBits()));
    }
    const auto padding =
        reuse == RefOrbitCalc::ReuseMode::DontSaveForReuse ? 0 : RefOrbitCalc::ReferenceReusePaddingBits;
    return static_cast<mp_bitcnt_t>(requestedBits + padding);
}

template <class... Operands>
void
InitCpuReferenceOperands(mp_bitcnt_t bits, Operands &...operands)
{
    // Ordinary automatic references use the current default. Explicit
    // widths stay local because changing the default affects other threads.
    if (bits == 0) {
        (mpf_init(operands), ...);
    } else {
        (mpf_init2(operands, bits), ...);
    }
}

// Raw MPIR operands need an explicit clear even when a worker, a progress
// callback, or table growth fails. Construct this guard after initialization
// and before the batch so the workers finish before any operand is released.
template <class... Values> class MpfCleanup {
public:
    explicit MpfCleanup(Values &...values) : m_Values{values...} {}
    ~MpfCleanup()
    {
        for (auto *value : m_Values)
            mpf_clear(value);
    }
    MpfCleanup(const MpfCleanup &) = delete;
    MpfCleanup &operator=(const MpfCleanup &) = delete;

private:
    std::array<mpf_ptr, sizeof...(Values)> m_Values;
};

// Record MPIR's actual allocation after rounding, including the separate
// source and working widths when replaying a higher precision anchor.
template <class Results>
void
RecordCpuPrecision(Results &results, mp_bitcnt_t working, mp_bitcnt_t anchor)
{
    auto origin = results.GetReferencePrecisionKey();
    origin.WorkingBits = working;
    origin.ReplayAnchorBits = anchor;
    results.SetReferencePrecisionKey(origin);
}

template <class T, class SubType>
T
ProjectBailoutCoordinate(mpf_srcptr value)
{
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        return static_cast<T>(mpf_get_d(value));
    } else {
        double mantissa;
        const auto exponent =
            static_cast<int32_t>(FractalShark::Platform::MantissaExponent(&mantissa, value));
        return T{exponent, static_cast<SubType>(mantissa)};
    }
}

// Durable mapped output has no metadata until it is published. A cancelled
// or rejected attempt must also release its data file. Declare this guard
// before the result so the mapping closes before unlinking on Windows.
class UnpublishedOrbitFile {
public:
    template <class Results>
    void
    Track(const Results &results)
    {
        if (results.GetRefOrbitOptions() != AddPointOptions::EnableWithSave)
            return;
        auto file = Platform::ToFsPath(results.GenFilename(GrowableVectorTypes::GPUReferenceIter));
        // Only a new file for this generation belongs to this transaction.
        if (!std::filesystem::exists(file))
            m_File = std::move(file);
    }
    void
    Publish()
    {
        m_File.clear();
    }
    ~UnpublishedOrbitFile()
    {
        if (m_File.empty())
            return;
        std::error_code error;
        std::filesystem::remove(m_File, error);
        if (error)
            Log::LogLine(__FILE__, __LINE__)
                << "Could not remove abandoned reference file, error " << error.value();
    }

private:
    std::filesystem::path m_File;
};

// The renderer's period is independent of the first reusable block.
// A completed capture may certify every sample without accelerating any
// block. Keep that case distinct from a rejected speculative reference.
std::string
ReturnMapDetails(const RefOrbitReturnMapStats &stats)
{
    std::ostringstream out;
    if (stats.FailureIndex) {
        out << " [hybrid restart at Z" << stats.FailureIndex << ", " << stats.FailureComponent << ", "
            << stats.Reason << ", discarded " << stats.DiscardedMilliseconds << " ms]";
        return out.str();
    }
    out << " [";
    if (stats.MaximumBits)
        out << (stats.Adaptive ? "bounded to 1 ULP" : "ST words certified") << ", " << stats.MinimumBits
            << "-" << stats.MaximumBits << " bits, capture " << stats.MinimumCaptureBits << "-"
            << stats.MaximumCaptureBits << " bits, " << stats.CpuSteps << " CPU / " << stats.DirectSteps
            << " Direct / " << stats.TransformSteps << " NTT, " << stats.BackendChanges << " switches, "
            << stats.Levels << " polynomial levels (" << stats.ShorterFits << " shorter fits), "
            << stats.CheckpointRestores << " restores, ";
    else if (stats.FractionBits)
        out << "fit " << stats.FractionBits << " bits, ";
    if (stats.Block) {
        out << "block size " << stats.Block;
        if (stats.Levels)
            out << ", " << stats.Terms << " terms at up to " << stats.FitBits << " bits";
    } else if (stats.InterpolationBlocks)
        out << stats.InterpolationBlocks << " interpolated jumps, longest " << stats.LongestJump;
    else
        out << (stats.PrefixSamples ? "no polynomial block" : "no reusable block");
    out << ", " << stats.Direct << " ordinary steps";
    if (stats.PrefixSamples)
        out << " (" << stats.PrefixSamples << " projections reused in " << stats.PrefixRuns << " runs, "
            << stats.PrefixFast << " fast checks, longest " << stats.LongestPrefix << " after Z"
            << stats.LongestPrefixStart << ")";
    out << ", " << stats.Repeated << " block interiors, " << stats.Endpoints << " endpoints, "
        << stats.Tail << " tail, " << stats.Replayed << " replayed";
    if (stats.Adaptive)
        out << ", " << stats.GpuSamples << " GPU samples including lookahead, " << stats.SparseAnchors
            << " wide anchors (" << stats.SparseBytes << " bytes), " << stats.InterpolationRows
            << " interpolated interiors, " << stats.InterpolationRejected << "/"
            << stats.InterpolationAttempts << " trials rejected";
    if (std::string_view{stats.Reason} != "none" &&
        std::string_view{stats.Reason} != "no eligible return")
        out << ", " << stats.Reason;
    out << "]";
    return out.str();
}

void
ReportReturnMap(const RefOrbitReturnMapStats &stats)
{
    Log::LogLine(__FILE__, __LINE__)
        << (stats.Adaptive ? "Adaptive" : "Certified") << " return map p=" << stats.Block
        << " direct=" << stats.Direct << " repeated=" << stats.Repeated
        << " endpoints=" << stats.Endpoints << " prefix_samples=" << stats.PrefixSamples
        << " prefix_fast=" << stats.PrefixFast << " prefix_runs=" << stats.PrefixRuns
        << " longest_prefix=" << stats.LongestPrefix << " after=" << stats.LongestPrefixStart
        << " prefix=" << (stats.GpuSamples ? (stats.Transform ? "NTT" : "Direct") : "MPIR")
        << " gpu_samples=" << stats.GpuSamples << " tail=" << stats.Tail << " rebases=" << stats.Rebases
        << " retries=" << stats.Retries << " replayed=" << stats.Replayed
        << " bits=" << stats.FractionBits << " min_headroom_bits=" << stats.MinimumHeadroom
        << " arithmetic_bits=" << stats.MinimumBits << "-" << stats.MaximumBits
        << " capture_bits=" << stats.MinimumCaptureBits << "-" << stats.MaximumCaptureBits
        << " cpu=" << stats.CpuSteps << " direct_gpu=" << stats.DirectSteps
        << " ntt=" << stats.TransformSteps << " drops=" << stats.PrecisionDrops
        << " rises=" << stats.PrecisionRises << " switches=" << stats.BackendChanges
        << " restores=" << stats.CheckpointRestores << " levels=" << stats.Levels
        << " shorter_fits=" << stats.ShorterFits << " fit_bits=" << stats.FitBits
        << " terms=" << stats.Terms << " scratch_bytes=" << stats.ScratchBytes
        << " anchors=" << stats.SparseAnchors << " anchor_bytes=" << stats.SparseBytes
        << " trials=" << stats.InterpolationAttempts << " rejected=" << stats.InterpolationRejected
        << " jumps=" << stats.InterpolationBlocks << " skipped=" << stats.InterpolationRows
        << " longest_jump=" << stats.LongestJump << " parallel=" << stats.Parallel << " status="
        << (stats.PrefixSamples && std::string_view{stats.Reason} == "no eligible return"
                ? "projection reuse only"
                : stats.Reason);
}

// Local to one generation, including a failed reuse attempt. Only the
// thread appending the public orbit may inspect its contiguous prefix.
// MPIR worker scratch and the intermediate reuse stream stay private.
class CpuOrbitProgress {
public:
    CpuOrbitProgress(const FractalShark::OrbitProgressSink *sink,
                     FractalShark::OrbitProgressBackend backend,
                     uint64_t limit)
        : m_Backend(backend), m_Limit(limit)
    {
        if (sink) {
            m_LastTime = std::chrono::steady_clock::now();
            m_Progress.emplace(*sink, m_LastTime);
            m_Next = InitialSteps;
        }
    }

    template <class Results>
    void
    Observe(uint64_t steps, const Results &results, mpf_srcptr working)
    {
        if (steps != m_Next || !m_Progress)
            return;
        const auto now = std::chrono::steady_clock::now();
        const auto stride = FractalShark::OrbitProgress::CpuStride(steps - m_Last, now - m_LastTime);
        m_Last = steps;
        m_LastTime = now;
        m_Next = steps + stride;
        // The logical count includes z0. The physical vector can contain
        // just the absolute waypoints for a simple-compression reference.
        const auto completed = static_cast<uint64_t>(results.GetCountOrbitEntries()) - 1;
        const auto limbs =
            static_cast<uint32_t>((static_cast<uint64_t>(mpf_get_prec(working)) + 31) / 32);
        m_Progress->BatchOrbit(results, m_Backend, limbs, completed, m_Limit, completed >= m_Limit, now);
    }

private:
    // Start small so even the widest MPIR jobs get an early observation.
    static constexpr uint64_t InitialSteps = 16;
    FractalShark::OrbitProgressBackend m_Backend;
    uint64_t m_Limit;
    uint64_t m_Last{}, m_Next{};
    std::chrono::steady_clock::time_point m_LastTime{};
    std::optional<FractalShark::OrbitProgress> m_Progress;
};

template <class T>
T
ReferenceRadiusForView(const HighPrecision &height)
{
    // Match the rounding in InitResults and, for double-float, the subsequent
    // copy from the corresponding double source. The original view must still
    // match after a save/load round trip.
    if constexpr (std::is_same_v<T, CudaDblflt<MattDblflt>>) {
        return T{static_cast<double>(height) / 2.0};
    } else if constexpr (std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>>) {
        return T{HDRFloat<double>{height} / HDRFloat<double>{2.0}};
    } else {
        return T{height} / T{2.0f};
    }
}

// The orbit lookup checks geometry, precision and storage first. Both
// the renderer preflight and the builder must then apply the same table
// key, including the small-exponent policy of the double-to-pair path.
struct RequestedHierarchy {
    RefOrbitCalc::Extras m_Mode;
    bool m_SmallExponents;
    LAParameters m_Parameters;

    RequestedHierarchy(RefOrbitCalc::Extras mode, bool smallExponents, const LAParameters &settings)
        : m_Mode{mode}, m_SmallExponents{smallExponents},
          m_Parameters{mode == RefOrbitCalc::Extras::IncludeLAv3
                           ? FractalShark::LAv3::ConstructionParameters(settings)
                           : settings}
    {
    }

    template <class Results>
    bool
    Matches(const Results &results) const
    {
        if (m_Mode == RefOrbitCalc::Extras::None)
            return true;
        const auto *table = results.GetLaReference();
        return table && table->MatchesConstruction(
                            m_Parameters, m_Mode == RefOrbitCalc::Extras::IncludeLAv3, m_SmallExponents);
    }
};

// All lookups run under the calculator lock. Rank only entries which can
// satisfy this request. In particular a deeper orphaned conversion must
// not hide an exact conversion of the selected source.
template <class IterType,
          class T,
          bool Authoritative,
          PerturbExtras extras,
          class Calculator,
          class Eligible>
auto *
FindCachedReference(Calculator &cache,
                    size_t count,
                    const FractalShark::RefOrbitDecision &decision,
                    Eligible eligible)
{
    const auto entry = [&](size_t index) {
        if constexpr (std::is_const_v<Calculator>)
            return cache.template GetEltConst<IterType, T, extras>(index);
        else
            return cache.template GetElt<IterType, T, extras>(index);
    };
    decltype(entry(0)) selected = nullptr;
    for (size_t i = 0; i < count; ++i) {
        auto *candidate = entry(i);
        if (!candidate || !eligible(*candidate))
            continue;
        if (!cache.template IsPerturbationResultUsefulHere<IterType, T, Authoritative, extras>(i,
                                                                                               decision))
            continue;
        if constexpr (!Authoritative) {
            if (cache.IsPreferredImport(candidate->GetGenerationNumber(),
                                        candidate->GetConversionSourceGeneration()))
                return candidate;
            // Other eligible references favor depth, then the latest insertion.
            if (selected && candidate->GetHiZoomFactor() < selected->GetHiZoomFactor())
                continue;
        }
        selected = candidate;
    }
    return selected;
}

} // namespace

template <class Type> struct alignas(64) ThreadPtrs {
    std::atomic<Type *> In;
    char pad0[64 - sizeof(std::atomic<Type *>)];
    std::atomic<Type *> Out;
    char pad1[64 - sizeof(std::atomic<Type *>)];
};
static_assert(alignof(ThreadPtrs<int>) == 64);

// Authoritative workers publish with release ordering so the caller's acquire
// claim makes the square and its low-precision shadow visible.
template <class Job>
static void
PublishWorkerResult(ThreadPtrs<Job> *mailbox, Job *job, const std::atomic<bool> &stopping)
{
    for (;;) {
        // A failed CAS updates expected. Each retry must still require an empty slot.
        Job *expected = nullptr;
        if (mailbox->Out.compare_exchange_weak(
                expected, job, std::memory_order_release, std::memory_order_relaxed)) {
            return;
        }
        // A failed caller may no longer consume output.
        if (stopping.load(std::memory_order_acquire))
            return;
        _mm_pause();
    }
}

#define ENABLE_PREFETCH(ARG0, ARG1) _mm_prefetch(ARG0, ARG1)
// #define ENABLE_PREFETCH(ARG0, ARG1)

// Only the caller publishes inputs. After it requests a stop, drain the last
// publication (especially the final reuse entry) before parking. Reading In
// after the acquire prevents missing a store just before the stop request.
template <class Job>
static Job *
ClaimWork(ThreadPtrs<Job> *mailbox, const std::atomic<bool> &stopping)
{
    for (;;) {
        _mm_pause();
        const bool closing = stopping.load(std::memory_order_acquire);
        auto *job = mailbox->In.load(std::memory_order_relaxed);
        if (!job) {
            if (closing)
                return nullptr;
            continue;
        }
        if (mailbox->In.compare_exchange_weak(
                job, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {
            ENABLE_PREFETCH(reinterpret_cast<const char *>(job), _MM_HINT_T0);
            return job;
        }
    }
}

static inline void
prefetch_range(void *addr, std::size_t len)
{
    constexpr uintptr_t prefetch_stride = 64;
    void *vp = addr;
    void *end =
        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(addr) + static_cast<uintptr_t>(len));
    while (vp < end) {
        ENABLE_PREFETCH((const char *)vp, _MM_HINT_T0);
        vp = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(vp) +
                                      static_cast<uintptr_t>(prefetch_stride));
    }
}

static inline void
PrefetchHighPrec(const mpf_t &target)
{
    ENABLE_PREFETCH((const char *)&target[0], _MM_HINT_T0);
    size_t lastindex = abs(target[0]._mp_size);
    size_t size_elt = sizeof(mp_limb_t);
    size_t total = size_elt * lastindex;
    prefetch_range(target[0]._mp_d, total);
}

RefOrbitCalc::RefOrbitCalc(const Fractal &fractal, uint64_t commitLimitInBytes)
    : m_PerturbationAlg{PerturbationAlg::Auto}, m_Fractal(fractal), m_PerturbationGuessCalcX(0),
      m_PerturbationGuessCalcY(0), m_HasPerturbationGuess(false),
      m_RefOrbitOptions{AddPointOptions::DontSave}, m_GuessReserveSize(), m_GenerationNumber(),
      m_CommitLimitInBytes{commitLimitInBytes}
{

    m_NumCpuCores = FractalShark::Platform::LogicalProcessorCount();
    m_HyperthreadingEnabled = FractalShark::Platform::IsHyperthreadingEnabled();
}

bool
RefOrbitCalc::RequiresReuse() const
{
    return FractalShark::RefOrbitBackendPolicy::RequiresReuse(GetPerturbationAlg());
}

template <typename IterType, class T, PerturbExtras PExtras>
void
RefOrbitCalc::OptimizeMemory()
{
    const size_t evictionThreshold = m_CommitLimitInBytes / 2;

    if (evictionThreshold == 0) {
        return;
    }

    auto commitCharge = FractalShark::Platform::ProcessCommitChargeBytes();

    // Clear out the memory if the type of the orbit is different from the currently selected algorithm.
    if (commitCharge > evictionThreshold) {
        // Iterate over all elements in the vector and remove the ones that are not of the desired type.
        auto removalFn = [](auto &elt) {
            using eltType = std::decay_t<decltype(elt)>;
            if constexpr (std::is_same_v<eltType,
                                         std::unique_ptr<PerturbationResults<IterType, T, PExtras>>>) {
                return false; // Keep the element if it is of the desired type
            } else {
                return true; // Remove the element if it is not of the desired type
            }
        };

        if (std::erase_if(m_C, removalFn))
            ResetLastUsedOrbit();
    }

    commitCharge = FractalShark::Platform::ProcessCommitChargeBytes();
    if (commitCharge > evictionThreshold) {
        // PushbackResults already owns the non-recursive cache lock.
        // The cache currently clears every resolution in a single pass.
        ClearPerturbationResultsLocked();
    }

    commitCharge = FractalShark::Platform::ProcessCommitChargeBytes();
    if (commitCharge > evictionThreshold) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << L"Watch the memory use... this is just a warning";
        assert(false);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetLast()
{
    return m_C.empty() ? nullptr : GetElt<IterType, T, PExtras>(m_C.size() - 1);
}

template <typename IterType, class T, PerturbExtras PExtras>
const PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetLastConst() const
{
    return m_C.empty() ? nullptr : GetEltConst<IterType, T, PExtras>(m_C.size() - 1);
}

// External orbit-inspection callers need emitted definitions in optimized builds;
// internal uses alone can be entirely inlined and leave these specializations unexported.
// Imagina imports can select 32-bit counters for plain and extended-range samples.
template PerturbationResults<uint32_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint32_t, float, PerturbExtras::Disable>();
template PerturbationResults<uint32_t, double, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint32_t, double, PerturbExtras::Disable>();
template PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint32_t, HDRFloat<double>, PerturbExtras::Disable>();
template PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint32_t, HDRFloat<float>, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, float, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, double, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, double, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<float>, PerturbExtras::Disable>();
// Replay inspection uses the compressed variant of each supported CPU sample type.
template PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::SimpleCompression> *
RefOrbitCalc::GetLast<uint32_t, HDRFloat<double>, PerturbExtras::SimpleCompression>();
template PerturbationResults<uint64_t, float, PerturbExtras::SimpleCompression> *RefOrbitCalc::
    GetLast<uint64_t, float, PerturbExtras::SimpleCompression>();
template PerturbationResults<uint64_t, double, PerturbExtras::SimpleCompression> *RefOrbitCalc::
    GetLast<uint64_t, double, PerturbExtras::SimpleCompression>();
template PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::SimpleCompression> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<float>, PerturbExtras::SimpleCompression>();
template PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::SimpleCompression> *
RefOrbitCalc::GetLast<uint64_t, HDRFloat<double>, PerturbExtras::SimpleCompression>();
template PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Bad> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Bad>();

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetElt(size_t i)
{
    using Results = PerturbationResults<IterType, T, PExtras>;
    const auto *stored = std::get_if<std::unique_ptr<Results>>(&m_C[i]);
    return stored == nullptr ? nullptr : stored->get();
}

template <typename IterType, class T, PerturbExtras PExtras>
const PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetEltConst(size_t i) const
{
    using Results = PerturbationResults<IterType, T, PExtras>;
    const auto *stored = std::get_if<std::unique_ptr<Results>>(&m_C[i]);
    return stored == nullptr ? nullptr : stored->get();
}

void
RefOrbitCalc::SetOptions(AddPointOptions options)
{
    m_RefOrbitOptions = options;
}

AddPointOptions
RefOrbitCalc::GetOptions() const
{
    return m_RefOrbitOptions;
}

template <typename IterType,
          class T,
          class SubType,
          PerturbExtras PExtras,
          RefOrbitCalc::BenchmarkMode BenchmarkState>
void
RefOrbitCalc::AddPerturbationReferencePoint(const PointZoomBBConverter &ptz)
{
    AddPerturbationReferencePoint<IterType, T, SubType, PExtras, BenchmarkState>(GetBackendDecision(),
                                                                                 ptz);
}

template <typename IterType,
          class T,
          class SubType,
          PerturbExtras PExtras,
          RefOrbitCalc::BenchmarkMode BenchmarkState>
void
RefOrbitCalc::AddPerturbationReferencePoint(const FractalShark::RefOrbitDecision &decision,
                                            const PointZoomBBConverter &ptz)
{
    if (!m_HasPerturbationGuess) {
        m_PerturbationGuessCalcX = (ptz.GetMaxX() + ptz.GetMinX()) / HighPrecision(2);
        m_PerturbationGuessCalcY = (ptz.GetMaxY() + ptz.GetMinY()) / HighPrecision(2);
        m_HasPerturbationGuess = true;
    }

    const auto &x = m_PerturbationGuessCalcX;
    const auto &y = m_PerturbationGuessCalcY;
    // Select a concrete producer before entering any generation loop. Neither
    // ordinary ST nor ordinary GPU rendering owns experimental engine state.
    if (decision.Backend == PerturbationAlg::CertifiedReturnMap ||
        RefOrbitBackendPolicy::IsHybrid(decision.Backend)) {
        if constexpr (PExtras != PerturbExtras::Bad &&
                      (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                       std::is_same_v<T, HDRFloat<float>> || std::is_same_v<T, HDRFloat<double>>)) {
            if (decision.Backend == PerturbationAlg::HybridReturnMap)
                return AddPerturbationReferencePointReturnMap<ReturnMap::HybridReference,
                                                              IterType,
                                                              T,
                                                              SubType,
                                                              PExtras,
                                                              BenchmarkState>(decision, ptz, x, y);
            if (decision.Backend == PerturbationAlg::AdaptiveReturnMap)
                return AddPerturbationReferencePointReturnMap<ReturnMap::AdaptiveReference,
                                                              IterType,
                                                              T,
                                                              SubType,
                                                              PExtras,
                                                              BenchmarkState>(decision, ptz, x, y);
            return AddPerturbationReferencePointReturnMap<ReturnMap::Reference,
                                                          IterType,
                                                          T,
                                                          SubType,
                                                          PExtras,
                                                          BenchmarkState>(decision, ptz, x, y);
        } else {
            // Scaled renderers require the original per-sample glitch flags.
            const RefOrbitDecision direct{decision.Requested,
                                          decision.RequestedBits,
                                          PerturbationAlg::STPeriodicity,
                                          std::nullopt};
            return AddPerturbationReferencePointST<IterType,
                                                   T,
                                                   SubType,
                                                   true,
                                                   BenchmarkState,
                                                   PExtras,
                                                   ReuseMode::DontSaveForReuse>(direct, ptz, x, y);
        }
    }
    if (decision.Gpu) {
        // The session publishes bounded batches in its native precision.
        // Each batch goes straight into the requested runtime writer.
        if constexpr (std::is_same_v<T, HDRFloat<float>> || std::is_same_v<T, HDRFloat<double>> ||
                      std::is_same_v<T, HDRFloat<CudaDblflt<dblflt>>>) {
            AddPerturbationReferencePointGPU<IterType,
                                             T,
                                             true,
                                             BenchmarkState,
                                             PExtras,
                                             ReuseMode::DontSaveForReuse>(decision, ptz, x, y);
        } else {
            throw FractalSharkSeriousException(
                "GPU perturbation algorithm supports HDRFloat<float>, HDRFloat<double>, and "
                "HDRFloat<CudaDblflt<dblflt>>. Pick a different combination for other types.");
        }
        return;
    }

    // The policy owns selection. These adapters only bind template
    // arguments for the CPU kernels that can produce the requested type.
    const auto singleThreaded = [&]<bool Periodic, ReuseMode Reuse>() {
        AddPerturbationReferencePointST<IterType, T, SubType, Periodic, BenchmarkState, PExtras, Reuse>(
            decision, ptz, x, y);
    };
    const auto multiThreaded = [&]<bool Periodic, ReuseMode Reuse>() {
        AddPerturbationReferencePointMT3<IterType, T, SubType, Periodic, BenchmarkState, PExtras, Reuse>(
            decision, ptz, x, y);
    };
    if (FractalShark::RefOrbitBackendPolicy::RequiresReuse(decision.Backend)) {
        return DispatchReferenceReuse(
            decision.Backend,
            [&]<ReuseMode Anchor, ReuseMode>() { singleThreaded.template operator()<true, Anchor>(); },
            [&]<ReuseMode Mode>() { multiThreaded.template operator()<true, Mode>(); });
    }

    switch (decision.Backend) {
        case PerturbationAlg::ST:
            return singleThreaded.template operator()<false, ReuseMode::DontSaveForReuse>();
        case PerturbationAlg::MT:
            return multiThreaded.template operator()<false, ReuseMode::DontSaveForReuse>();
        case PerturbationAlg::STPeriodicity:
            return singleThreaded.template operator()<true, ReuseMode::DontSaveForReuse>();
        case PerturbationAlg::MTPeriodicity3:
            return multiThreaded.template operator()<true, ReuseMode::DontSaveForReuse>();
        case PerturbationAlg::MTPeriodicity9Karatsuba:
            return AddPerturbationReferencePointMT9Karatsuba<IterType,
                                                             T,
                                                             SubType,
                                                             BenchmarkState,
                                                             PExtras,
                                                             false>(decision, ptz, x, y);
        case PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision:
            return AddPerturbationReferencePointMT9Karatsuba<IterType,
                                                             T,
                                                             SubType,
                                                             BenchmarkState,
                                                             PExtras,
                                                             true>(decision, ptz, x, y);
        case PerturbationAlg::MTPeriodicity5:
            AddPerturbationReferencePointMT5<IterType,
                                             T,
                                             SubType,
                                             true,
                                             BenchmarkState,
                                             PExtras,
                                             ReuseMode::DontSaveForReuse>(decision, ptz, x, y);
            return;
        default:
            throw FractalSharkSeriousException("Unresolved reference orbit backend");
    }
}

size_t
RefOrbitCalc::GetNextGenerationNumber() const
{
    // Zero denotes an empty renderer slot. Never revive an old upload.
    if (m_GenerationNumber == std::numeric_limits<size_t>::max())
        throw FractalSharkSeriousException("Reference generation exhausted.");
    return ++m_GenerationNumber;
}

template <typename IterType,
          class T,
          class PerturbationResultsType,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::InitResults(const FractalShark::RefOrbitDecision &decision,
                          PerturbationResultsType &results,
                          const PointZoomBBConverter &ptz,
                          const HighPrecision &initX,
                          const HighPrecision &initY)
{

    if constexpr (std::remove_reference_t<PerturbationResultsType>::CanStoreBlocks) {
        if (OrbitStorage::IsPacked(m_Fractal.GetOrbitStorage().Method))
            results.EnableBlocks(m_Fractal.GetOrbitStorage(), initX, initY);
    }
    results.InitResults(Reuse,
                        initX,
                        initY,
                        ptz.GetMinX(),
                        ptz.GetMinY(),
                        ptz.GetMaxX(),
                        ptz.GetMaxY(),
                        m_Fractal.GetNumIterations<IterType>(),
                        m_ReserveLayout == PExtras ? m_GuessReserveSize : 0);
    // Keep the original generator separate from the lookup key. Changing
    // a setting or converting a cached orbit must never rename the producer.
    results.SetReferencePrecisionKey({decision.RequestedBits,
                                      decision.Backend,
                                      decision.InitialGenerator(),
                                      results.GetGenerationNumber()});
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::AddPerturbationReferencePointST(const FractalShark::RefOrbitDecision &decision,
                                              const PointZoomBBConverter &ptz,
                                              HighPrecision cx,
                                              HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *results = GetLast<IterType, T, PExtras>();

    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(decision, *results, ptz, cx, cy);

    const auto referenceBits = CpuReferencePrecisionBits(*results, Reuse);

    std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
    std::unique_ptr<MPIRBumpAllocator> bumpAllocator;

    InitAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);
    const auto tlsMode = bumpAllocator ? MpirTlsScope::Mode::Bump : MpirTlsScope::Mode::Bounded;
    MpirTlsScope callerTls(tlsMode);

    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

        results->InitReused();
    }

    {
        mpf_t cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf;
        InitCpuReferenceOperands(referenceBits, cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf);
        MpfCleanup cleanup(cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf);
        RecordCpuPrecision(*results, mpf_get_prec(zx), 0);
        mpf_set(cxMpf, cx.backend());
        mpf_set(cyMpf, cy.backend());

        IterTypeFull i;

        const T smallFloat = T((SubType)1.1754944e-38);
        // Note: results->bad is not here.  See end of this function.
        SubType glitch = (SubType)0.0000001;

        T dzdcX = T{1};
        T dzdcY = T{0};

        constexpr bool floatOrDouble = std::is_same<T, double>::value || std::is_same<T, float>::value;
        T cxCast;
        T cyCast;
        if constexpr (floatOrDouble) {
            cxCast = (T)mpf_get_d(cxMpf);
            cyCast = (T)mpf_get_d(cyMpf);
        } else {
            int32_t cxExponent, cyExponent;
            double cxMantissa, cyMantissa;

            cxExponent =
                static_cast<int32_t>(FractalShark::Platform::MantissaExponent(&cxMantissa, cxMpf));
            cyExponent =
                static_cast<int32_t>(FractalShark::Platform::MantissaExponent(&cyMantissa, cyMpf));

            cxCast = T{cxExponent, static_cast<SubType>(cxMantissa)};
            cyCast = T{cyExponent, static_cast<SubType>(cyMantissa)};
        }

        static const T HighOne = T{1.0};
        static const T HighTwo = T{2.0};
        static const T TwoFiftySix = T(256);

        OrbitStorage::Builder builder{*results,
                                      m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

        SimpleIntermediateOrbitCompressor<IterType, T, PExtras> intermediateCompressor{
            *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Intermediate)};

        MaxIntermediateOrbitCompressor<IterType, T, PExtras> maxIntermediateCompressor{
            *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Intermediate)};

        mpf_set(zx, cxMpf);
        mpf_set(zy, cyMpf);

        for (i = 0; i < m_Fractal.GetNumIterations<IterType>(); i++) {
            if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal()) {
                break;
            }

            mpf_mul_2exp(zx2, zx, 1); // Multiply by 2

            const auto x = FractalShark::ProjectOrbitSample<T>(zx);
            const auto y = FractalShark::ProjectOrbitSample<T>(zy);
            T doubleZx = x.Control;
            T doubleZy = y.Control;

            builder.Append(x.Published, y.Published);

            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                          Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {

                results->AddUncompressedReusedEntry(zx, zy);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                intermediateCompressor.MaybeAddCompressedIteration(zx, zy, i + 1);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                maxIntermediateCompressor.MaybeAddCompressedIteration(zx, zy, i + 1);
            }

            if constexpr (PExtras == PerturbExtras::Bad) {
                const T sqX = doubleZx * doubleZx;
                const T sqY = doubleZy * doubleZy;
                const T norm = HdrReduce((sqX + sqY) * glitch);

                // TODO This is stupid - we can fix this by using doubleZx/doubleZy:
                const auto zxReduced = HdrReduce(HdrAbs((T)mpf_get_d(zx)));
                const auto zyReduced = HdrReduce(HdrAbs((T)mpf_get_d(zy)));
                const bool underflow = (HdrCompareToBothPositiveReducedLE(zxReduced, smallFloat) ||
                                        HdrCompareToBothPositiveReducedLE(zyReduced, smallFloat) ||
                                        HdrCompareToBothPositiveReducedLE(norm, smallFloat));
                results->SetBad(underflow);
            }
            progress.Observe(i + 1, *results, zx);

            if constexpr (Periodicity) {
                // x^2+2*I*x*y-y^2
                // dzdc = 2.0 * z * dzdc + real(1.0);
                // dzdc = 2.0 * (zx + zy * i) * (dzdcX + dzdcY * i) + HighPrecision(1.0);
                // dzdc = 2.0 * (zx * dzdcX + zx * dzdcY * i + zy * i * dzdcX + zy * i * dzdcY * i) +
                // HighPrecision(1.0); dzdc = 2.0 * zx * dzdcX + 2.0 * zx * dzdcY * i + 2.0 * zy * i *
                // dzdcX + 2.0 * zy * i * dzdcY * i + HighPrecision(1.0); dzdc = 2.0 * zx * dzdcX + 2.0 *
                // zx * dzdcY * i + 2.0 * zy * i * dzdcX - 2.0 * zy * dzdcY + HighPrecision(1.0);
                //
                // dzdcX = 2.0 * zx * dzdcX - 2.0 * zy * dzdcY + HighPrecision(1.0)
                // dzdcY = 2.0 * zx * dzdcY + 2.0 * zy * dzdcX

                HdrReduce(dzdcX);
                auto dzdcX1 = HdrAbs(dzdcX);

                HdrReduce(dzdcY);
                auto dzdcY1 = HdrAbs(dzdcY);

                HdrReduce(doubleZx);
                auto zxCopy1 = HdrAbs(doubleZx);

                HdrReduce(doubleZy);
                auto zyCopy1 = HdrAbs(doubleZy);

                T n2 = HdrMaxPositiveReduced(zxCopy1, zyCopy1);

                T r0 = HdrMaxPositiveReduced(dzdcX1, dzdcY1);
                auto n3 = results->GetMaxRadius() * r0 * HighTwo;
                HdrReduce(n3);

                if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
                    if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                        results->SetPeriodMaybeZero((IterType)results->GetCountOrbitEntries());
                        break;
                    }
                } else {
                    auto dzdcXOrig = dzdcX;
                    dzdcX = HighTwo * (doubleZx * dzdcX - doubleZy * dzdcY) + HighOne;
                    dzdcY = HighTwo * (doubleZx * dzdcY + doubleZy * dzdcXOrig);
                }
            }

            // Compute both next coordinates from the unchanged current pair.
            mpf_mul(temp2Mpf, zx2, zy);
            mpf_add(temp2Mpf, temp2Mpf, cyMpf);

            mpf_add(zx2, zx, zy);
            mpf_sub(tempMpf, zx, zy);
            mpf_mul(zx, zx2, tempMpf);
            mpf_add(zx, zx, cxMpf);
            // Publish nextY without copying its limbs.
            mpf_swap(zy, temp2Mpf);

            // Publication can continue past the center pixel's bailout. Nearby pixels
            // can still use those samples. Reuse the pre-update shadow here to avoid
            // another MPIR extraction or a high-precision norm. |Z+c|² > 256 is a
            // conservative publication proxy, not |Z²+c|² or the pixel test.
            T tempZX = doubleZx + cxCast;
            T tempZY = doubleZy + cyCast;
            T znSize = tempZX * tempZX + tempZY * tempZY;
            // Compare the completed norm in the same reduced form as the GPU.
            HdrReduce(znSize);
            if (HdrCompareToBothPositiveReducedGT(znSize, TwoFiftySix)) {
                break;
            }
        }

        if constexpr (PExtras == PerturbExtras::Bad) {
            results->SetBad(false);
        }

        if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
            maxIntermediateCompressor.CompleteResults();
        }

        results->template CompleteResults<Reuse>(
            bumpAllocator ? bumpAllocator->GetAllocated(bumpAllocator->GetAllocatorIndex()) : nullptr);
        RememberReservation(*results);

    } // End of scope for allocators.
}

// Keep speculative construction out of the ordinary ST loop. In particular,
// a GPU prefix may have produced millions of samples before an uncertain
// projection. Neither the cache nor the next producer may see that prefix.
template <class Engine,
          typename IterType,
          class T,
          class SubType,
          PerturbExtras PExtras,
          RefOrbitCalc::BenchmarkMode BenchmarkState>
void
RefOrbitCalc::AddPerturbationReferencePointReturnMap(const RefOrbitDecision &decision,
                                                     const PointZoomBBConverter &ptz,
                                                     const HighPrecision &cx,
                                                     const HighPrecision &cy)
{
    constexpr auto reuse = ReuseMode::DontSaveForReuse;
    constexpr bool hybrid = !std::is_same_v<Engine, ReturnMap::Reference>;
    constexpr bool benchmark = BenchmarkState == BenchmarkMode::Enable;
    constexpr auto format = ReturnMap::Format<T>;
    constexpr auto projectionBytes = sizeof(ReturnMap::Projection<T>);
    const uint64_t limit = m_Fractal.GetNumIterations<IterType>();
    const auto start = std::chrono::steady_clock::now();
    uint64_t workingBits{};
    const auto attempt = [&]() -> std::optional<RefOrbitReturnMapStats> {
        UnpublishedOrbitFile pending;
        auto results = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
            m_RefOrbitOptions, GetNextGenerationNumber());
        pending.Track(*results);
        InitResults<IterType, T, decltype(*results), PExtras, reuse>(decision, *results, ptz, cx, cy);
        const auto bits = CpuReferencePrecisionBits(*results, reuse);

        std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
        std::unique_ptr<MPIRBumpAllocator> bumpAllocator;
        InitAllocatorsIfNeeded<reuse>(boundedAllocator, bumpAllocator);
        MpirTlsScope callerTls(MpirTlsScope::Mode::Bounded);
        mpf_t real, imag;
        InitCpuReferenceOperands(bits, real, imag);
        MpfCleanup cleanup(real, imag);
        mpf_set(real, cx.backend());
        mpf_set(imag, cy.backend());
        workingBits = mpf_get_prec(real);

        CpuOrbitProgress progress{benchmark ? nullptr : m_ProgressSink,
                                  RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                                  limit};
        OrbitStorage::Builder builder{*results,
                                      m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};
        const auto run = [&](Engine &engine) {
            return ReturnMap::Generate<benchmark>(
                engine,
                *results,
                builder,
                ProjectBailoutCoordinate<T, SubType>(real),
                ProjectBailoutCoordinate<T, SubType>(imag),
                limit,
                [&](uint64_t step) { progress.Observe(step, *results, real); });
        };
        std::optional<RefOrbitReturnMapStats> stats;
        if constexpr (hybrid) {
            Engine engine(real, imag, limit, format, *decision.Gpu);
            stats = run(engine);
        } else {
            mpf_t x, y;
            InitCpuReferenceOperands(bits, x, y);
            MpfCleanup state(x, y);
            mpf_set(x, real);
            mpf_set(y, imag);
            Engine engine(
                real,
                imag,
                x,
                y,
                limit,
                ReturnMap::TemplateByteLimit / projectionBytes,
                format,
                Platform::EnvironmentVariable("FS_RETURN_MAP_THREADS") == "3" ? &m_Mt3Workers : nullptr);
            stats = run(engine);
        }
        if (!stats || AbortMonitor::GetStopCalculatingGlobal())
            return std::nullopt;
        if (stats->FailureIndex)
            return stats;

        auto origin = results->GetReferencePrecisionKey();
        origin.WorkingBits = workingBits;
        origin.Generator = decision.Backend;
        origin.ReturnMap = stats;
        if constexpr (hybrid) {
            // A low-width adaptive run may never create a device session.
            // Report a GPU bucket only when the attempt actually used it.
            origin.ActiveLimbs = stats->GpuSamples ? decision.Gpu->ActiveLimbs : 0;
            origin.StorageLimbs = stats->GpuSamples ? decision.Gpu->StorageLimbs : 0;
        }
        results->SetReferencePrecisionKey(origin);
        results->template CompleteResults<reuse>(nullptr);
        RememberReservation(*results);
        PushbackResults(std::move(results));
        pending.Publish();
        ReportReturnMap(*stats);
        return stats;
    };

    auto stats = attempt();
    if constexpr (hybrid) {
        // All capture, MPIR and mapped output state has been released. Restart
        // the ordinary generator at z0 using the original coordinates, so its
        // derivative, stopping decision and storage all refer to one stream.
        if (!stats || !stats->FailureIndex || AbortMonitor::GetStopCalculatingGlobal())
            return;
        stats->DiscardedMilliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
                                           std::chrono::steady_clock::now() - start)
                                           .count();
        constexpr bool gpuOutput =
            std::is_same_v<T, HDRFloat<double>> || std::is_same_v<T, HDRFloat<float>>;
        const auto replacement =
            gpuOutput ? RefOrbitBackendPolicy::PlanGpu(PerturbationAlg::Auto,
                                                       decision.RequestedBits,
                                                       HighPrecision::defaultPrecisionInBits(),
                                                       limit)
                      : RefOrbitDecision{decision.Requested,
                                         decision.RequestedBits,
                                         PerturbationAlg::STPeriodicity,
                                         std::nullopt};
        if (stats->FailureBoundary != std::string_view{"none"})
            Log::LogLine(__FILE__, __LINE__)
                << "Hybrid " << stats->FailureComponent << " boundary=" << stats->FailureBoundary
                << " log2_gap=" << stats->FailureGapLog2
                << " log2_error_bound=" << stats->FailureErrorLog2;
        if (stats->SeedProjectionMatches)
            Log::LogLine(__FILE__, __LINE__)
                << "Hybrid captured Z1 control and publication words "
                << (*stats->SeedProjectionMatches ? "match" : "differ from") << " the ST seed";
        Log::LogLine(__FILE__, __LINE__)
            << "Hybrid reference rejected at Z" << stats->FailureIndex << " (" << stats->FailureComponent
            << ", " << stats->Reason << ")"
            << " working_bits=" << workingBits << " capture_bits=" << stats->FractionBits
            << " gpu_samples=" << stats->GpuSamples << " discarded=" << stats->FailureIndex - 1
            << " discarded_ms=" << stats->DiscardedMilliseconds << ". Restarting from Z0 with "
            << replacement.PlannedName()
            << (gpuOutput ? " (ordinary GPU rounding, ST equivalence no longer certified)." : ".");
        if constexpr (gpuOutput) {
            if (!AddPerturbationReferencePointGPU<IterType, T, true, BenchmarkState, PExtras, reuse>(
                    replacement, ptz, cx, cy))
                return;
        } else {
            AddPerturbationReferencePointST<IterType, T, SubType, true, BenchmarkState, PExtras, reuse>(
                replacement, ptz, cx, cy);
        }
        auto *completed = GetLast<IterType, T, PExtras>();
        auto origin = completed->GetReferencePrecisionKey();
        // Match subsequent manual lookups without renaming the actual generator.
        origin.Backend = decision.Backend;
        origin.ReturnMap = stats;
        completed->SetReferencePrecisionKey(origin);
        Log::LogLine(__FILE__, __LINE__) << "Hybrid replacement generated by "
                                         << RefOrbitBackendPolicy::GeneratorName(origin.Generator);
    }
}

void
RefOrbitCalc::GetEstimatedPrecision(uint64_t authoritativePrecisionInBits,
                                    int64_t &deltaPrecision,
                                    int64_t &extraPrecision) const
{

    // Only the replay readers call this function. Their anchor budget
    // always includes reuse padding, even when Auto chose the reader.
    constexpr bool requiresReuse = true;
    const auto newPrecision = PrecisionCalculator::GetPrecision(m_Fractal.GetMinX(),
                                                                m_Fractal.GetMinY(),
                                                                m_Fractal.GetMaxX(),
                                                                m_Fractal.GetMaxY(),
                                                                requiresReuse);
    deltaPrecision =
        static_cast<int64_t>(newPrecision) - static_cast<int64_t>(authoritativePrecisionInBits);
    extraPrecision = static_cast<int64_t>(ReferenceReusePaddingBits);
}

template <typename IterType, class T, PerturbExtras Anchor, PerturbExtras PExtras>
bool
RefOrbitCalc::GetReuseResults(
    const HighPrecision &cx,
    const HighPrecision &cy,
    const PerturbationResults<IterType, T, Anchor> &existingAuthoritativeResults,
    PerturbationResults<IterType, T, PExtras> &outResults)
{

    int64_t deltaPrecision;
    int64_t extraPrecision;
    // Never credit a source with bits it did not compute. In particular,
    // the manual override can be narrower than the geometric estimate.
    // A larger allocation does not extend the stored reuse error budget.
    const auto working = existingAuthoritativeResults.GetReferencePrecisionKey().WorkingBits;
    const auto advertised = existingAuthoritativeResults.GetAuthoritativePrecisionInBits();
    if (working == 0)
        return false;
    GetEstimatedPrecision(std::min(working, advertised), deltaPrecision, extraPrecision);
    if (deltaPrecision >= extraPrecision) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Reference replay exceeds the available source precision. Regenerating the orbit.";
        return false;
    }

    // Verify that existing results are for an orbit that's "nearby" the current point
    // we're trying to perturb.
    const auto &existingResultsHiX = existingAuthoritativeResults.GetHiX();
    const auto &existingResultsHiY = existingAuthoritativeResults.GetHiY();
    const auto deltaX = T{abs(cx - existingResultsHiX)};
    const auto deltaY = T{abs(cy - existingResultsHiY)};

    if (HdrCompareToBothPositiveReducedGT(deltaX, existingAuthoritativeResults.GetMaxRadius()) ||
        HdrCompareToBothPositiveReducedGT(deltaY, existingAuthoritativeResults.GetMaxRadius())) {

        // const std::string deltaStr =
        //     cx.str() + ", " + cy.str() + ", " +
        //     existingResultsHiX.str() + ", " + existingResultsHiY.str() + ", " +
        //     deltaX.str() + ", " + deltaY.str();
        return false;
    }

    outResults.SetIntermediateCachedPrecision(deltaPrecision, extraPrecision);
    return true;
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          RefOrbitCalc::ReuseMode Reuse,
          PerturbExtras PExtras,
          PerturbExtras Anchor>
bool
RefOrbitCalc::AddPerturbationReferencePointSTReuse(
    const FractalShark::RefOrbitDecision &decision,
    const PointZoomBBConverter &ptz,
    HighPrecision cx,
    HighPrecision cy,
    const PerturbationResults<IterType, T, Anchor> *existingResults)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    auto *results = newArray.get();
    if (!GetReuseResults(cx, cy, *existingResults, *results))
        return false;

    MPIRPrecision prec(AuthoritativeReuseExtraPrecisionInBits);
    InitResults<IterType, T, decltype(*results), PExtras, ReuseMode::DontSaveForReuse>(
        decision, *results, ptz, cx, cy);
    OrbitStorage::Builder builder{*results,
                                  m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

    const auto authoritativeBits = existingResults->GetReferencePrecisionKey().WorkingBits;

    mpf_t zx, zy;
    mpf_init(zx);
    mpf_init(zy);

    IterTypeFull i;

    mpf_t HighOne;
    mpf_init(HighOne);
    mpf_set_d(HighOne, 1.0);

    mpf_t HighTwo;
    mpf_init(HighTwo);
    mpf_set_d(HighTwo, 2.0);

    static const T TwoFiftySix = T(256.0);

    mpf_t DeltaReal;
    mpf_init2(DeltaReal, authoritativeBits);
    RecordCpuPrecision(*results, mpf_get_prec(zx), mpf_get_prec(DeltaReal));
    mpf_sub(DeltaReal, cx.backend(), existingResults->GetHiX().backend());
    mpf_set_prec(DeltaReal, AuthoritativeReuseExtraPrecisionInBits);

    mpf_t DeltaImaginary;
    mpf_init2(DeltaImaginary, authoritativeBits);
    mpf_sub(DeltaImaginary, cy.backend(), existingResults->GetHiY().backend());
    mpf_set_prec(DeltaImaginary, AuthoritativeReuseExtraPrecisionInBits);

    mpf_t DeltaSub0X;
    mpf_init(DeltaSub0X);
    mpf_set(DeltaSub0X, DeltaReal);

    mpf_t DeltaSub0Y;
    mpf_init(DeltaSub0Y);
    mpf_set(DeltaSub0Y, DeltaImaginary);

    mpf_t DeltaSubNX;
    mpf_init(DeltaSubNX);

    mpf_t DeltaSubNY;
    mpf_init(DeltaSubNY);

    IterTypeFull RefIteration = 0;
    IterTypeFull MaxRefIteration = existingResults->GetCountOrbitEntries() - 1;

    T dzdcX = T{1};
    T dzdcY = T{0};

    T zxCopy;
    T zyCopy;

    T znSize;
    T normDeltaSubN;

    T tempZXLow;
    T tempZYLow;

    T tempDeltaSubNXLow;
    T tempDeltaSubNYLow;

    mpf_set(zx, cx.backend());
    mpf_set(zy, cy.backend());

    mpf_t DeltaSubNXOrig;
    mpf_init(DeltaSubNXOrig);

    mpf_t DeltaSubNYOrig;
    mpf_init(DeltaSubNYOrig);

    mpf_t tempMpf;
    mpf_init(tempMpf);

    mpf_t temp2Mpf;
    mpf_init(temp2Mpf);

    IntermediateRuntimeDecompressor<IterType, T, Anchor> intermediateCompressor{*existingResults};

    constexpr bool floatOrDouble = std::is_same<T, double>::value || std::is_same<T, float>::value;

    const mpf_t *ReuseX = nullptr;
    const mpf_t *ReuseY = nullptr;

    for (i = 0; i < m_Fractal.GetNumIterations<IterType>(); i++) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
            AbortMonitor::GetStopCalculatingGlobal()) {
            break;
        }

        if constexpr (Periodicity) {
            if constexpr (floatOrDouble) {
                zxCopy = (T)mpf_get_d(zx);
                zyCopy = (T)mpf_get_d(zy);
            } else {
                zxCopy = T{zx};
                zyCopy = T{zy};
            }
        }

        mpf_set(DeltaSubNXOrig, DeltaSubNX);
        mpf_set(DeltaSubNYOrig, DeltaSubNY);

        existingResults->GetCompressedReuseEntries(intermediateCompressor, RefIteration, ReuseX, ReuseY);

        // DeltaSubNX =
        //     DeltaSubNXOrig * ((*ReuseX) * HighTwo + DeltaSubNXOrig) -
        //     DeltaSubNYOrig * ((*ReuseY) * HighTwo + DeltaSubNYOrig) +
        //     DeltaSub0X;
        mpf_mul(tempMpf, *ReuseX, HighTwo);
        mpf_add(tempMpf, tempMpf, DeltaSubNXOrig);
        mpf_mul(temp2Mpf, *ReuseY, HighTwo);
        mpf_add(temp2Mpf, temp2Mpf, DeltaSubNYOrig);
        mpf_mul(DeltaSubNX, DeltaSubNXOrig, tempMpf);
        mpf_mul(tempMpf, DeltaSubNYOrig, temp2Mpf);
        mpf_sub(DeltaSubNX, DeltaSubNX, tempMpf);
        mpf_add(DeltaSubNX, DeltaSubNX, DeltaSub0X);

        // DeltaSubNY =
        //     DeltaSubNXOrig * ((*ReuseY) * HighTwo + DeltaSubNYOrig) +
        //     DeltaSubNYOrig * ((*ReuseX) * HighTwo + DeltaSubNXOrig) +
        //     DeltaSub0Y;
        mpf_mul(tempMpf, *ReuseY, HighTwo);
        mpf_add(tempMpf, tempMpf, DeltaSubNYOrig);
        mpf_mul(temp2Mpf, *ReuseX, HighTwo);
        mpf_add(temp2Mpf, temp2Mpf, DeltaSubNXOrig);
        mpf_mul(DeltaSubNY, DeltaSubNXOrig, tempMpf);
        mpf_mul(tempMpf, DeltaSubNYOrig, temp2Mpf);
        mpf_add(DeltaSubNY, DeltaSubNY, tempMpf);
        mpf_add(DeltaSubNY, DeltaSubNY, DeltaSub0Y);

        // tempDeltaSubNXLow = (T)DeltaSubNX;
        // tempDeltaSubNYLow = (T)DeltaSubNY;
        if constexpr (floatOrDouble) {
            tempDeltaSubNXLow = (T)mpf_get_d(DeltaSubNX);
            tempDeltaSubNYLow = (T)mpf_get_d(DeltaSubNY);
            tempZXLow = (T)mpf_get_d(zx);
            tempZYLow = (T)mpf_get_d(zy);
        } else {
            tempDeltaSubNXLow = T{DeltaSubNX};
            tempDeltaSubNYLow = T{DeltaSubNY};
            tempZXLow = T{zx};
            tempZYLow = T{zy};
        }

        ++RefIteration;

        existingResults->GetCompressedReuseEntries(intermediateCompressor, RefIteration, ReuseX, ReuseY);

        // zx = (*ReuseX) + DeltaSubNX;
        mpf_add(zx, *ReuseX, DeltaSubNX);

        // zy = (*ReuseY) + DeltaSubNY;
        mpf_add(zy, *ReuseY, DeltaSubNY);

        znSize = tempZXLow * tempZXLow + tempZYLow * tempZYLow;
        HdrReduce(znSize);
        normDeltaSubN = tempDeltaSubNXLow * tempDeltaSubNXLow + tempDeltaSubNYLow * tempDeltaSubNYLow;
        HdrReduce(normDeltaSubN);

        if (HdrCompareToBothPositiveReducedLT(znSize, normDeltaSubN) ||
            RefIteration == MaxRefIteration) {
            // DeltaSubNX = zx;
            mpf_set(DeltaSubNX, zx);

            // DeltaSubNY = zy;
            mpf_set(DeltaSubNY, zy);

            RefIteration = 0;
        }

        if constexpr (Periodicity) {
            HdrReduce(dzdcX);
            auto dzdcX1 = HdrAbs(dzdcX);

            HdrReduce(dzdcY);
            auto dzdcY1 = HdrAbs(dzdcY);

            HdrReduce(zxCopy);
            auto zxCopy1 = HdrAbs(zxCopy);

            HdrReduce(zyCopy);
            auto zyCopy1 = HdrAbs(zyCopy);

            T n2 = HdrMaxPositiveReduced(zxCopy1, zyCopy1);

            T r0 = HdrMaxPositiveReduced(dzdcX1, dzdcY1);
            auto n3 = results->GetMaxRadius() * r0 * T(2.0);
            HdrReduce(n3);

            if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
                if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                    // TODO: note that this implementation simply does not seem
                    // to work with period-2 orbits.  It's not clear why.
                    // T reducedZx = (T)mpf_get_d(zx);
                    // T reducedZy = (T)mpf_get_d(zy);

                    // Break before adding the result.
                    results->SetPeriodMaybeZero((IterType)results->GetCountOrbitEntries());
                    break;
                }
            } else {
                auto dzdcXOrig = dzdcX;
                dzdcX = T(2.0) * (zxCopy * dzdcX - zyCopy * dzdcY) + T(1.0);
                dzdcY = T(2.0) * (zxCopy * dzdcY + zyCopy * dzdcXOrig);
            }
        }

        // Reuse already reconstructed the absolute shadow. Its norm (without
        // adding c again) controls reference length, independent of pixel escape.
        if (HdrCompareToBothPositiveReducedGT(znSize, TwoFiftySix)) {
            break;
        }

        builder.Append(FractalShark::ProjectOrbitSample<T>(zx).Published,
                       FractalShark::ProjectOrbitSample<T>(zy).Published);
        progress.Observe(i + 1, *results, zx);
    }

    mpf_clear(zx);
    mpf_clear(zy);
    mpf_clear(HighOne);
    mpf_clear(HighTwo);
    mpf_clear(DeltaReal);
    mpf_clear(DeltaImaginary);
    mpf_clear(DeltaSub0X);
    mpf_clear(DeltaSub0Y);
    mpf_clear(DeltaSubNX);
    mpf_clear(DeltaSubNY);
    mpf_clear(DeltaSubNXOrig);
    mpf_clear(DeltaSubNYOrig);
    mpf_clear(tempMpf);
    mpf_clear(temp2Mpf);

    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);
    RememberReservation(*results);

    PushbackResults(std::move(newArray));
    return true;
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          RefOrbitCalc::ReuseMode Reuse,
          PerturbExtras PExtras,
          PerturbExtras Anchor>
bool
RefOrbitCalc::AddPerturbationReferencePointMT3Reuse(
    const FractalShark::RefOrbitDecision &decision,
    const PointZoomBBConverter &ptz,
    HighPrecision cx,
    HighPrecision cy,
    const PerturbationResults<IterType, T, Anchor> *existingResults)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    auto *results = newArray.get();
    if (!GetReuseResults(cx, cy, *existingResults, *results))
        return false;

    MPIRPrecision prec(AuthoritativeReuseExtraPrecisionInBits);
    InitResults<IterType, T, decltype(*results), PExtras, ReuseMode::DontSaveForReuse>(
        decision, *results, ptz, cx, cy);
    OrbitStorage::Builder builder{*results,
                                  m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

    const auto authoritativeBits = existingResults->GetReferencePrecisionKey().WorkingBits;

    mpf_t zx, zy;
    mpf_init(zx);
    mpf_init(zy);

    IterTypeFull i;

    mpf_t HighOne;
    mpf_init(HighOne);
    mpf_set_d(HighOne, 1.0);

    mpf_t HighTwo;
    mpf_init(HighTwo);
    mpf_set_d(HighTwo, 2.0);

    mpf_t DeltaReal;
    mpf_init2(DeltaReal, authoritativeBits);
    RecordCpuPrecision(*results, mpf_get_prec(zx), mpf_get_prec(DeltaReal));
    mpf_sub(DeltaReal, cx.backend(), existingResults->GetHiX().backend());
    mpf_set_prec(DeltaReal, AuthoritativeReuseExtraPrecisionInBits);

    mpf_t DeltaImaginary;
    mpf_init2(DeltaImaginary, authoritativeBits);
    mpf_sub(DeltaImaginary, cy.backend(), existingResults->GetHiY().backend());
    mpf_set_prec(DeltaImaginary, AuthoritativeReuseExtraPrecisionInBits);

    mpf_t DeltaSub0X;
    mpf_init(DeltaSub0X);
    mpf_set(DeltaSub0X, DeltaReal);

    mpf_t DeltaSub0Y;
    mpf_init(DeltaSub0Y);
    mpf_set(DeltaSub0Y, DeltaImaginary);

    mpf_t DeltaSubNX;
    mpf_init(DeltaSubNX);

    mpf_t DeltaSubNY;
    mpf_init(DeltaSubNY);
    MpfCleanup cleanup(zx,
                       zy,
                       HighOne,
                       HighTwo,
                       DeltaReal,
                       DeltaImaginary,
                       DeltaSub0X,
                       DeltaSub0Y,
                       DeltaSubNX,
                       DeltaSubNY);

    IterTypeFull RefIteration = 0;
    IterTypeFull MaxRefIteration = existingResults->GetCountOrbitEntries() - 1;

    T dzdcX = T(1.0);
    T dzdcY = T(0.0);

    T zxCopy;
    T zyCopy;

    T znSize;
    T normDeltaSubN;

    mpf_set(zx, cx.backend());
    mpf_set(zy, cy.backend());

    struct ThreadZxData {
        ThreadZxData()
            : ReferenceIteration{}, DeltaSubNXOrig{}, DeltaSubNYOrig{}, DeltaSub0X{}, DeltaSubNX{},
              OutZx{}, OutZxLow{}, OutDeltaSubNXLow{}
        {

            mpf_init(DeltaSubNX);
            mpf_init(OutZx);
        }

        ~ThreadZxData()
        {
            mpf_clear(DeltaSubNX);
            mpf_clear(OutZx);
        }

        IterTypeFull ReferenceIteration;
        const mpf_t *DeltaSubNXOrig;
        const mpf_t *DeltaSubNYOrig;
        const mpf_t *DeltaSub0X;
        mpf_t DeltaSubNX;
        mpf_t OutZx;
        FractalShark::RefOrbitSample<T> OutZxLow;
        T OutDeltaSubNXLow;
    };

    struct ThreadZyData {
        ThreadZyData()
            : ReferenceIteration{}, DeltaSubNXOrig{}, DeltaSubNYOrig{}, DeltaSub0Y{}, DeltaSubNY{},
              OutZy{}, OutZyLow{}, OutDeltaSubNYLow{}
        {

            mpf_init(DeltaSubNY);
            mpf_init(OutZy);
        }

        ~ThreadZyData()
        {
            mpf_clear(DeltaSubNY);
            mpf_clear(OutZy);
        }

        IterTypeFull ReferenceIteration;
        const mpf_t *DeltaSubNXOrig;
        const mpf_t *DeltaSubNYOrig;
        const mpf_t *DeltaSub0Y;
        mpf_t DeltaSubNY;
        mpf_t OutZy;
        FractalShark::RefOrbitSample<T> OutZyLow;
        T OutDeltaSubNYLow;
    };

    // The mailboxes and operands belong to this orbit, never to the idle team.
    std::atomic<bool> stopping{};
    ThreadPtrs<ThreadZxData> xMailbox{};
    ThreadPtrs<ThreadZyData> yMailbox{};
    auto *ThreadZxMemory = &xMailbox;
    auto *ThreadZyMemory = &yMailbox;

    constexpr bool floatOrDouble = std::is_same<T, double>::value || std::is_same<T, float>::value;

    auto ThreadSqZx = [&](ThreadPtrs<ThreadZxData> *ThreadMemory) {
        FractalShark::Platform::SetCurrentThreadName(
            L"AddPerturbationReferencePointMT3Reuse SqZxThread");

        mpf_t tempMpf;
        mpf_init(tempMpf);

        mpf_t temp2Mpf;
        mpf_init(temp2Mpf);
        MpfCleanup workerCleanup(tempMpf, temp2Mpf);

        IntermediateRuntimeDecompressor<IterType, T, Anchor> intermediateDecompressor{*existingResults};

        IntermediateMaxRuntimeDecompressor<IterType, T, Anchor> maxIntermediateDecompressor{
            *existingResults};

        const mpf_t *ReuseX{};
        const mpf_t *ReuseY{};

        while (auto *ok = ClaimWork(ThreadMemory, stopping)) {
            PrefetchHighPrec(*ok->DeltaSubNXOrig);
            PrefetchHighPrec(*ok->DeltaSubNYOrig);
            PrefetchHighPrec(*ok->DeltaSub0X);
            // PrefetchHighPrec(existingReuseX[ok->ReferenceIteration]);
            // PrefetchHighPrec(existingReuseY[ok->ReferenceIteration]);

            // TODO factor out
            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                          Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {

                existingResults->GetUncompressedReuseEntries(ok->ReferenceIteration, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                existingResults->GetCompressedReuseEntries(
                    intermediateDecompressor, ok->ReferenceIteration, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                existingResults->GetMaxCompressedReuseEntries(
                    maxIntermediateDecompressor, ok->ReferenceIteration, ReuseX, ReuseY);
            } else {
                assert(false);
            }

            // ok->DeltaSubNX =
            //     (*ok->DeltaSubNXOrig) * ((*ReuseX) * HighTwo + (*ok->DeltaSubNXOrig)) -
            //     (*ok->DeltaSubNYOrig) * ((*ReuseY) * HighTwo + (*ok->DeltaSubNYOrig)) +
            //     (*ok->DeltaSub0X);

            mpf_mul(tempMpf, *ReuseX, HighTwo);
            mpf_add(tempMpf, tempMpf, *ok->DeltaSubNXOrig);
            mpf_mul(temp2Mpf, *ReuseY, HighTwo);
            mpf_add(temp2Mpf, temp2Mpf, *ok->DeltaSubNYOrig);
            mpf_mul(ok->DeltaSubNX, *ok->DeltaSubNXOrig, tempMpf);
            mpf_mul(tempMpf, *ok->DeltaSubNYOrig, temp2Mpf);
            mpf_sub(ok->DeltaSubNX, ok->DeltaSubNX, tempMpf);
            mpf_add(ok->DeltaSubNX, ok->DeltaSubNX, *ok->DeltaSub0X);

            // TODO
            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                          Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {

                existingResults->GetUncompressedReuseEntries(ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                existingResults->GetCompressedReuseEntries(
                    intermediateDecompressor, ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                existingResults->GetMaxCompressedReuseEntries(
                    maxIntermediateDecompressor, ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else {
                assert(false);
            }

            mpf_add(ok->OutZx, *ReuseX, ok->DeltaSubNX);
            ok->OutZxLow = FractalShark::ProjectOrbitSample<T>(ok->OutZx);
            if constexpr (floatOrDouble) {
                ok->OutDeltaSubNXLow = (T)mpf_get_d(ok->DeltaSubNX);
            } else {
                ok->OutDeltaSubNXLow = T(ok->DeltaSubNX);
            }

            PublishWorkerResult(ThreadMemory, ok, stopping);
        }
    };

    auto ThreadSqZy = [&](ThreadPtrs<ThreadZyData> *ThreadMemory) {
        FractalShark::Platform::SetCurrentThreadName(
            L"AddPerturbationReferencePointMT3Reuse SqZyThread");

        mpf_t tempMpf;
        mpf_init(tempMpf);

        mpf_t temp2Mpf;
        mpf_init(temp2Mpf);
        MpfCleanup workerCleanup(tempMpf, temp2Mpf);

        IntermediateRuntimeDecompressor<IterType, T, Anchor> intermediateDecompressor{*existingResults};

        IntermediateMaxRuntimeDecompressor<IterType, T, Anchor> maxIntermediateDecompressor{
            *existingResults};

        const mpf_t *ReuseX{};
        const mpf_t *ReuseY{};

        while (auto *ok = ClaimWork(ThreadMemory, stopping)) {
            PrefetchHighPrec(*ok->DeltaSubNXOrig);
            PrefetchHighPrec(*ok->DeltaSubNYOrig);
            PrefetchHighPrec(*ok->DeltaSub0Y);
            // PrefetchHighPrec(existingReuseX[ok->ReferenceIteration]);
            // PrefetchHighPrec(existingReuseY[ok->ReferenceIteration]);

            // TODO factor out
            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                          Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {

                existingResults->GetUncompressedReuseEntries(ok->ReferenceIteration, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                existingResults->GetCompressedReuseEntries(
                    intermediateDecompressor, ok->ReferenceIteration, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                existingResults->GetMaxCompressedReuseEntries(
                    maxIntermediateDecompressor, ok->ReferenceIteration, ReuseX, ReuseY);
            } else {
                assert(false);
            }

            // ok->DeltaSubNY =
            //     (*ok->DeltaSubNXOrig) * ((*ReuseY) * HighTwo + (*ok->DeltaSubNYOrig)) +
            //     (*ok->DeltaSubNYOrig) * ((*ReuseX) * HighTwo + (*ok->DeltaSubNXOrig)) +
            //     (*ok->DeltaSub0Y);

            mpf_mul(tempMpf, *ReuseY, HighTwo);
            mpf_add(tempMpf, tempMpf, *ok->DeltaSubNYOrig);
            mpf_mul(temp2Mpf, *ReuseX, HighTwo);
            mpf_add(temp2Mpf, temp2Mpf, *ok->DeltaSubNXOrig);
            mpf_mul(ok->DeltaSubNY, *ok->DeltaSubNXOrig, tempMpf);
            mpf_mul(tempMpf, *ok->DeltaSubNYOrig, temp2Mpf);
            mpf_add(ok->DeltaSubNY, ok->DeltaSubNY, tempMpf);
            mpf_add(ok->DeltaSubNY, ok->DeltaSubNY, *ok->DeltaSub0Y);

            // TODO
            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                          Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {

                existingResults->GetUncompressedReuseEntries(ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                existingResults->GetCompressedReuseEntries(
                    intermediateDecompressor, ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                existingResults->GetMaxCompressedReuseEntries(
                    maxIntermediateDecompressor, ok->ReferenceIteration + 1, ReuseX, ReuseY);
            } else {
                assert(false);
            }

            mpf_add(ok->OutZy, *ReuseY, ok->DeltaSubNY);
            ok->OutZyLow = FractalShark::ProjectOrbitSample<T>(ok->OutZy);
            if constexpr (floatOrDouble) {
                ok->OutDeltaSubNYLow = (T)mpf_get_d(ok->DeltaSubNY);
            } else {
                ok->OutDeltaSubNYLow = T(ok->DeltaSubNY);
            }

            PublishWorkerResult(ThreadMemory, ok, stopping);
        }
    };

    alignas(64) ThreadZxData xData{};
    alignas(64) ThreadZyData yData{};
    auto *threadZxdata = &xData;
    auto *threadZydata = &yData;
    Platform::TaskWorkers::Batch workers(
        m_Mt3Workers,
        2,
        [&](size_t role) {
            if (role == 0)
                ThreadSqZx(ThreadZxMemory);
            else
                ThreadSqZy(ThreadZyMemory);
        },
        [&] { stopping.store(true, std::memory_order_release); });

    ThreadZxData *expectedZx = nullptr;
    ThreadZyData *expectedZy = nullptr;

    T tempDeltaSubNXLow = T(0);
    T tempDeltaSubNYLow = T(0);

    T Low256 = T(256);
    FractalShark::RefOrbitSample<T> tempZYLow;
    FractalShark::RefOrbitSample<T> tempZXLow;

    bool RanOnce = false;
    for (i = 0; i < m_Fractal.GetNumIterations<IterType>(); i++) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
            AbortMonitor::GetStopCalculatingGlobal()) {
            break;
        }

        threadZxdata->ReferenceIteration = RefIteration;
        threadZxdata->DeltaSubNXOrig = &DeltaSubNX;
        threadZxdata->DeltaSubNYOrig = &DeltaSubNY;
        threadZxdata->DeltaSub0X = &DeltaSub0X;

        ThreadZxMemory->In.store(threadZxdata, std::memory_order_release);

        threadZydata->ReferenceIteration = RefIteration;
        threadZydata->DeltaSubNXOrig = &DeltaSubNX;
        threadZydata->DeltaSubNYOrig = &DeltaSubNY;
        threadZydata->DeltaSub0Y = &DeltaSub0Y;

        ThreadZyMemory->In.store(threadZydata, std::memory_order_release);

        ++RefIteration;

        // TODO Lame conditional.
        // Could erase first elt but that's O(n) in size of vector
        if (RanOnce) {
            builder.Append(tempZXLow.Published, tempZYLow.Published);
            progress.Observe(i, *results, zx);
        }

        if constexpr (Periodicity) {
            if constexpr (floatOrDouble) {
                zxCopy = (T)mpf_get_d(zx);
                zyCopy = (T)mpf_get_d(zy);
            } else {
                zxCopy = T{zx};
                zyCopy = T{zy};
            }

            HdrReduce(dzdcX);
            auto dzdcX1 = HdrAbs(dzdcX);

            HdrReduce(dzdcY);
            auto dzdcY1 = HdrAbs(dzdcY);

            HdrReduce(zxCopy);
            auto zxCopy1 = HdrAbs(zxCopy);

            HdrReduce(zyCopy);
            auto zyCopy1 = HdrAbs(zyCopy);

            T n2 = HdrMaxPositiveReduced(zxCopy1, zyCopy1);

            T r0 = HdrMaxPositiveReduced(dzdcX1, dzdcY1);
            auto n3 = results->GetMaxRadius() * r0 * T(2.0);
            HdrReduce(n3);

            if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
                if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                    // TODO: note that this implementation simply does not seem
                    // to work with period-2 orbits.  It's not clear why.
                    // T reducedZx = (T)mpf_get_d(zx);
                    // T reducedZy = (T)mpf_get_d(zy);

                    // Break before adding the result.
                    results->SetPeriodMaybeZero((IterType)results->GetCountOrbitEntries());
                    break;
                }
            } else {
                auto dzdcXOrig = dzdcX;
                dzdcX = T(2.0) * (zxCopy * dzdcX - zyCopy * dzdcY) + T(1.0);
                dzdcY = T(2.0) * (zxCopy * dzdcY + zyCopy * dzdcXOrig);
            }
        }

        bool done1 = false;
        bool done2 = false;

        for (;;) {
            if (workers.Failed())
                workers.Wait();
            expectedZy = threadZydata;

            _mm_pause();
            if (!done2 &&
                ThreadZyMemory->Out.compare_exchange_weak(
                    expectedZy, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {
                done2 = true;
                mpf_set(zy, threadZydata->OutZy);

                tempDeltaSubNYLow = threadZydata->OutDeltaSubNYLow;
                tempZYLow = threadZydata->OutZyLow;
            }

            expectedZx = threadZxdata;

            _mm_pause();
            if (!done1 &&
                ThreadZxMemory->Out.compare_exchange_weak(
                    expectedZx, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {
                done1 = true;
                mpf_set(zx, threadZxdata->OutZx);

                tempDeltaSubNXLow = threadZxdata->OutDeltaSubNXLow;
                tempZXLow = threadZxdata->OutZxLow;
            }

            if (done1 && done2) {
                break;
            }
        }

        mpf_set(DeltaSubNX, threadZxdata->DeltaSubNX);
        mpf_set(DeltaSubNY, threadZydata->DeltaSubNY);

        znSize = tempZXLow.Control * tempZXLow.Control + tempZYLow.Control * tempZYLow.Control;
        HdrReduce(znSize);
        normDeltaSubN = tempDeltaSubNXLow * tempDeltaSubNXLow + tempDeltaSubNYLow * tempDeltaSubNYLow;
        HdrReduce(normDeltaSubN);

        // As in single-threaded reuse, this is the reconstructed reference
        // norm. Preserve its longer prefix even when a pixel has already stopped.
        if (HdrCompareToBothPositiveReducedGT(znSize, Low256)) {
            break;
        }

        if (HdrCompareToBothPositiveReducedLT(znSize, normDeltaSubN) ||
            RefIteration == MaxRefIteration) {
            mpf_set(DeltaSubNX, zx);
            mpf_set(DeltaSubNY, zy);
            RefIteration = 0;
        }

        RanOnce = true;
    }

    workers.Wait();

    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);
    RememberReservation(*results);

    PushbackResults(std::move(newArray));
    return true;
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::AddPerturbationReferencePointMT3(const FractalShark::RefOrbitDecision &decision,
                                               const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *results = GetLast<IterType, T, PExtras>();

    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(decision, *results, ptz, cx, cy);

    const auto referenceBits = CpuReferencePrecisionBits(*results, Reuse);

    std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
    std::unique_ptr<MPIRBumpAllocator> bumpAllocator;

    InitAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);
    const auto tlsMode = bumpAllocator ? MpirTlsScope::Mode::Bump : MpirTlsScope::Mode::Bounded;
    MpirTlsScope callerTls(tlsMode);

    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

        results->InitReused();
    }

    std::unique_ptr<ThreadMemory> reusedAllocator;

    {
        mpf_t cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf, zySqOrig;
        InitCpuReferenceOperands(referenceBits, cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf, zySqOrig);
        MpfCleanup cleanup(cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf, zySqOrig);
        RecordCpuPrecision(*results, mpf_get_prec(zx), 0);
        mpf_set(cxMpf, cx.backend());
        mpf_set(cyMpf, cy.backend());

        constexpr bool floatOrDouble = std::is_same<T, double>::value || std::is_same<T, float>::value;
        T cxCast;
        T cyCast;
        if constexpr (floatOrDouble) {
            cxCast = (T)mpf_get_d(cxMpf);
            cyCast = (T)mpf_get_d(cyMpf);
        } else {
            int32_t cxExponent, cyExponent;
            double cxMantissa, cyMantissa;

            cxExponent =
                static_cast<int32_t>(FractalShark::Platform::MantissaExponent(&cxMantissa, cxMpf));
            cyExponent =
                static_cast<int32_t>(FractalShark::Platform::MantissaExponent(&cyMantissa, cyMpf));

            cxCast = T{cxExponent, static_cast<SubType>(cxMantissa)};
            cyCast = T{cyExponent, static_cast<SubType>(cyMantissa)};
        }

        T dzdcX = T{1.0};
        T dzdcY = T{0.0};

        const T smallFloat = T((SubType)1.1754944e-38);
        // Note: results->bad is not here.  See end of this function.
        SubType glitch = (SubType)0.0000001;

        struct ThreadZxData {
            explicit ThreadZxData(mp_bitcnt_t bits) { InitCpuReferenceOperands(bits, zx, zxSq); }

            ~ThreadZxData()
            {
                mpf_clear(zx);
                mpf_clear(zxSq);
            }

            mpf_t zx;
            mpf_t zxSq;
            FractalShark::RefOrbitSample<T> zxLow;
        };

        struct ThreadZyData {
            explicit ThreadZyData(mp_bitcnt_t bits) { InitCpuReferenceOperands(bits, zy, zySq); }

            ~ThreadZyData()
            {
                mpf_clear(zy);
                mpf_clear(zySq);
            }

            mpf_t zy;
            mpf_t zySq;
            FractalShark::RefOrbitSample<T> zyLow;
        };

        struct ThreadReusedData {
            explicit ThreadReusedData(mp_bitcnt_t bits) { InitCpuReferenceOperands(bits, zx, zy); }

            ~ThreadReusedData()
            {
                mpf_clear(zx);
                mpf_clear(zy);
            }

            mpf_t zx;
            mpf_t zy;
        };

        // The mailboxes and operands belong to this orbit, never to the idle team.
        std::atomic<bool> stopping{};
        ThreadPtrs<ThreadZxData> xMailbox{};
        ThreadPtrs<ThreadZyData> yMailbox{};
        auto *ThreadZxMemory = &xMailbox;
        auto *ThreadZyMemory = &yMailbox;
        ThreadPtrs<ThreadReusedData> captureMailbox{};
        auto *ThreadReusedMemory = &captureMailbox;

        auto ThreadSqZx = [&](ThreadPtrs<ThreadZxData> *ThreadMemory) {
            FractalShark::Platform::SetCurrentThreadName(L"AddPerturbationReferencePointMT3 ThreadSqZx");

            while (auto *ok = ClaimWork(ThreadMemory, stopping)) {
                // PrefetchHighPrec(ok->zx);

                // Copy both projections before squaring or handing the scratch back.
                ok->zxLow = FractalShark::ProjectPipelinedOrbitSample<T>(ok->zx);

                mpf_mul(ok->zxSq, ok->zx, ok->zx);

                PublishWorkerResult(ThreadMemory, ok, stopping);
            }
        };

        auto ThreadSqZy = [&](ThreadPtrs<ThreadZyData> *ThreadMemory) {
            FractalShark::Platform::SetCurrentThreadName(L"AddPerturbationReferencePointMT3 ThreadSqZy");

            while (auto *ok = ClaimWork(ThreadMemory, stopping)) {
                // PrefetchHighPrec(ok->zy);

                // Copy both projections before squaring or handing the scratch back.
                ok->zyLow = FractalShark::ProjectPipelinedOrbitSample<T>(ok->zy);

                mpf_mul(ok->zySq, ok->zy, ok->zy);

                PublishWorkerResult(ThreadMemory, ok, stopping);
            }
        };

        const int32_t IntermediateCompressionErrorExp =
            m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Intermediate);

        auto ThreadReused = [&](ThreadPtrs<ThreadReusedData> *ThreadMemory) {
            FractalShark::Platform::SetCurrentThreadName(
                L"AddPerturbationReferencePointMT3 ThreadReused");

            {
                // Scoped block: compressors must be destroyed before ShutdownTls()
                // so mpf_clear() dispatches to the bump allocator (still active),
                // not the HeapCpp fallback (which would crash on bump-allocated ptrs).
                SimpleIntermediateOrbitCompressor<IterType, T, PExtras> intermediateCompressor{
                    *results, IntermediateCompressionErrorExp};

                MaxIntermediateOrbitCompressor<IterType, T, PExtras> maxIntermediateCompressor{
                    *results, IntermediateCompressionErrorExp};

                // Initialize to 1 because the array starts with a zero at the front
                size_t index = 1;

                while (auto *ok = ClaimWork(ThreadMemory, stopping)) {

                    // SaveForReuse1 shouldn't be done on this thread.
                    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2) {
                        results->AddUncompressedReusedEntry(ok->zx, ok->zy, index);
                    } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3) {
                        intermediateCompressor.MaybeAddCompressedIteration(ok->zx, ok->zy, index);
                    } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                        maxIntermediateCompressor.MaybeAddCompressedIteration(ok->zx, ok->zy, index);
                    } else {
                        assert(false);
                    }

                    index++;

                    PublishWorkerResult(ThreadMemory, ok, stopping);
                }

                if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                    maxIntermediateCompressor.CompleteResults();
                }
            }

            auto allocatorIndex = bumpAllocator->GetAllocatorIndex();
            reusedAllocator = bumpAllocator->GetAllocated(allocatorIndex);
        };

        alignas(64) ThreadZxData xData{referenceBits};
        alignas(64) ThreadZyData yData{referenceBits};
        alignas(64) ThreadReusedData captureData{referenceBits};
        auto *threadReuseddata = &captureData;
        constexpr bool capture = Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                                 Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                                 Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4;
        auto *threadZxdata = &xData;
        auto *threadZydata = &yData;
        Platform::TaskWorkers::Batch workers(
            m_Mt3Workers,
            capture ? 3 : 2,
            [&](size_t role) {
                MpirTlsScope workerTls(tlsMode);
                if (role == 0)
                    ThreadSqZx(ThreadZxMemory);
                else if (role == 1)
                    ThreadSqZy(ThreadZyMemory);
                else if constexpr (capture)
                    ThreadReused(ThreadReusedMemory);
            },
            [&] { stopping.store(true, std::memory_order_release); });

        ThreadZxData *expectedZx = nullptr;
        ThreadZyData *expectedZy = nullptr;
        ThreadReusedData *expectedReused = nullptr;

        bool done1 = false;
        bool done2 = false;

        mpf_set(zx, cxMpf);
        mpf_set(zy, cyMpf);

        bool periodicityShouldBreak = false;

        static const T HighOne = T{1.0};
        static const T HighTwo = T{2.0};
        bool zyStarted = false;

        FractalShark::RefOrbitSample<T> previousX;
        FractalShark::RefOrbitSample<T> previousY;

        OrbitStorage::Builder builder{*results,
                                      m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

        for (IterTypeFull i = 0; i < m_Fractal.GetNumIterations<IterType>(); i++) {
            if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal()) {
                break;
            }

            // Start Zx squaring thread
            mpf_set(threadZxdata->zx, zx);

            if (!zyStarted) {
                mpf_set(threadZydata->zy, zy);
            }

            ThreadZxMemory->In.store(threadZxdata, std::memory_order_release);

            if (!zyStarted) {
                // Publish the first snapshot to the worker's acquire claim, as for lookahead.
                ThreadZyMemory->In.store(threadZydata, std::memory_order_release);

                zyStarted = true;
            }

            T doubleZx = previousX.Control;
            T doubleZy = previousY.Control;

            SubType znSize;

            if (i > 0) {
                builder.Append(previousX.Published, previousY.Published);

                if constexpr (PExtras == PerturbExtras::Bad) {
                    const T norm = HdrReduce((doubleZx * doubleZx + doubleZy * doubleZy) * glitch);
                    const auto zxReduced = HdrReduce(HdrAbs((T)doubleZx));
                    const auto zyReduced = HdrReduce(HdrAbs((T)doubleZy));

                    const bool underflow = (HdrCompareToBothPositiveReducedLE(zxReduced, smallFloat) ||
                                            HdrCompareToBothPositiveReducedLE(zyReduced, smallFloat) ||
                                            HdrCompareToBothPositiveReducedLE(norm, smallFloat));
                    results->SetBad(underflow);
                }
                progress.Observe(i, *results, zx);

                // Use the delayed control samples already returned by the workers.
                // The |Z+c|² > 256 publication test uses SubType to avoid another
                // MPIR read. An earlier pixel bailout does not truncate this prefix.
                const SubType tempZX = (SubType)doubleZx + (SubType)cxCast;
                const SubType tempZY = (SubType)doubleZy + (SubType)cyCast;
                znSize = tempZX * tempZX + tempZY * tempZY;

                if constexpr (Periodicity) {
                    HdrReduce(dzdcX);
                    auto dzdcX1 = HdrAbs(dzdcX);

                    HdrReduce(dzdcY);
                    auto dzdcY1 = HdrAbs(dzdcY);

                    HdrReduce(doubleZx);
                    auto zxCopy1 = HdrAbs(doubleZx);

                    HdrReduce(doubleZy);
                    auto zyCopy1 = HdrAbs(doubleZy);

                    T n2 = HdrMaxPositiveReduced(zxCopy1, zyCopy1);

                    T r0 = HdrMaxPositiveReduced(dzdcX1, dzdcY1);
                    auto n3 = results->GetMaxRadius() * r0 * HighTwo; // TODO optimize HDRFloat *2.
                    HdrReduce(n3);

                    if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
                        if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                            periodicityShouldBreak = true;
                        }
                    } else {
                        auto dzdcXOrig = dzdcX;
                        dzdcX = HighTwo * (doubleZx * dzdcX - doubleZy * dzdcY) + HighOne;
                        dzdcY = HighTwo * (doubleZx * dzdcY + doubleZy * dzdcXOrig);
                    }
                }

                if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                              Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                              Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

                    for (;;) {
                        if (workers.Failed())
                            workers.Wait();
                        expectedReused = threadReuseddata;

                        _mm_pause();
                        if (ThreadReusedMemory->Out.compare_exchange_weak(expectedReused,
                                                                          nullptr,
                                                                          std::memory_order_acquire,
                                                                          std::memory_order_relaxed)) {
                            break;
                        }
                    }
                }
            } else {
                znSize = 0;
            }

            if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1) {
                results->AddUncompressedReusedEntry(zx, zy, i + 1);
            } else if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                                 Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                                 Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

                mpf_set(threadReuseddata->zx, zx);
                mpf_set(threadReuseddata->zy, zy);

                ThreadReusedMemory->In.store(threadReuseddata, std::memory_order_release);
            }

            // zy = zx * 2 * zy + cy;

            // Store in temp
            mpf_mul(tempMpf, zx, zy);
            mpf_mul_ui(tempMpf, tempMpf, 2);
            mpf_add(zy, tempMpf, cyMpf);

            done1 = false;
            done2 = false;
            bool quitting = false;

            for (;;) {
                if (workers.Failed())
                    workers.Wait();
                expectedZy = threadZydata;

                _mm_pause();
                if (!done2 &&
                    ThreadZyMemory->Out.compare_exchange_weak(
                        expectedZy, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {
                    done2 = true;

                    PrefetchHighPrec(threadZydata->zySq);

                    if constexpr (Periodicity) {
                        if (periodicityShouldBreak) {
                            results->SetPeriodMaybeZero((IterType)results->GetCountOrbitEntries());
                            quitting = true;
                        }
                    }

                    if (znSize > 256) {
                        quitting = true;
                    }

                    if (!quitting) {
                        mpf_set(zySqOrig, threadZydata->zySq);
                        previousY = threadZydata->zyLow;

                        // Restart right away!
                        mpf_set(threadZydata->zy, zy);

                        ThreadZyMemory->In.store(threadZydata, std::memory_order_release);
                    }
                }

                expectedZx = threadZxdata;

                _mm_pause();
                if (!done1 &&
                    ThreadZxMemory->Out.compare_exchange_weak(
                        expectedZx, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {
                    done1 = true;

                    previousX = threadZxdata->zxLow;
                    PrefetchHighPrec(threadZxdata->zxSq);
                }

                if (done1 && done2) {
                    break;
                }
            }

            // zx = threadZxdata->zxSq - zySqOrig + cx;
            mpf_sub(tempMpf, threadZxdata->zxSq, zySqOrig);
            mpf_add(zx, tempMpf, cxMpf);

            if (!quitting) {
                continue;
            }

            break;
        }

        if constexpr (PExtras == PerturbExtras::Bad) {
            results->SetBad(false);
        }

        workers.Wait();

        if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1) {
            // These authoritative entries were copied on this thread. Keep their backing
            // allocation alive with the orbit, just as the capture thread does in modes 2-4.
            reusedAllocator = bumpAllocator->GetAllocated(bumpAllocator->GetAllocatorIndex());
        }

        results->template CompleteResults<Reuse>(std::move(reusedAllocator));
        RememberReservation(*results);

    } // End of scope for boundedAllocator and bumpAllocator
}

namespace {

// Keeping the switch next to MT9 lets counters and their output compile out together.
constexpr bool EnableMT9DynamicPrecisionCounters = true;

// These must be shared by all MT9 template instantiations, rather than function
// statics that would split the totals by sample type, iteration width, or storage.
constinit std::atomic<uint64_t> MT9DynamicPrecisionSuccesses{0};
constinit std::atomic<uint64_t> MT9DynamicPrecisionFailures{0};

// Only occupied limbs belong to an exact coordinate; unused allocation can contain garbage.
void
AppendMT9Coordinate(std::ostream &message, const char *name, mpf_srcptr value)
{
    const auto size = value->_mp_size;
    const auto limbs = size < 0 ? -size : size;
    message << ", " << name << '=' << (size < 0 ? "-" : "") << "0x0" << std::hex << std::setfill('0');
    constexpr int HexDigitsPerLimb = GMP_NUMB_BITS / 4;
    for (auto limb = limbs; limb > 0; --limb) {
        message << std::setw(HexDigitsPerLimb) << value->_mp_d[limb - 1];
    }
    message << std::dec << " * 2^" << (static_cast<int64_t>(value->_mp_exp) - limbs) * GMP_NUMB_BITS;
}

double
MT9FastCertificationPercent(const FractalShark::RefOrbitDynamicPrecisionStats &stats)
{
    // Convert before adding so even very long attempts cannot overflow the
    // integer denominator. This formatting-only calculation never enters a step.
    const double fast = static_cast<double>(stats.FastCertifiedComponents);
    const double total = fast + static_cast<double>(stats.RegularCertificationComponents);
    return total == 0.0 ? 0.0 : 100.0 * fast / total;
}

std::string
MT9WorstErrorBudgets(const FractalShark::RefOrbitWorstCertificationDiagnostics &diagnostics,
                     const char *separator)
{
    // A separate stream keeps the concise bit budgets from changing precision or
    // notation for coordinates, route statistics, or the surrounding report.
    std::ostringstream message;
    message << std::fixed << std::setprecision(2);
    const auto appendBudget = [&](const FractalShark::RefOrbitComponentErrorBudget &budget) {
        if (budget.Status == FractalShark::RefOrbitErrorBudgetStatus::Bounded) {
            message << budget.UsedBits << '/' << budget.MaxBits;
        } else {
            // The labels follow the contiguous diagnostic enum; Bounded is numeric.
            constexpr std::array StatusNames{
                "not_checked", "", "exact", "zero_gap", "unsupported_conversion", "invalid_bound"};
            static_assert(StatusNames.size() ==
                          static_cast<size_t>(FractalShark::RefOrbitErrorBudgetStatus::InvalidBound) +
                              1);
            message << StatusNames[static_cast<size_t>(budget.Status)];
        }
    };
    message << "worst_real_error_bits=";
    appendBudget(diagnostics.Real);
    message << separator << "worst_real_error_state_Z=" << diagnostics.Real.StateIteration << separator
            << "worst_imaginary_error_bits=";
    appendBudget(diagnostics.Imaginary);
    message << separator << "worst_imaginary_error_state_Z=" << diagnostics.Imaginary.StateIteration;
    return message.str();
}

void
RecordMT9CertificationFailure(FractalShark::RefOrbitPrecisionSchedule &schedule,
                              FractalShark::RefOrbitDynamicPrecisionStats &stats,
                              const HighPrecision &cx,
                              const HighPrecision &cy,
                              mpf_srcptr x,
                              mpf_srcptr y,
                              FractalShark::RefOrbitSampleFormat format,
                              uint64_t generation,
                              IterTypeFull orbitIteration,
                              IterTypeFull iterationLimit,
                              const char *sampleType)
{
    // A failed certificate reports uncertainty only. The caller continues the same
    // arithmetic and sample publication path, and reports at most once per orbit.
    stats = schedule.GetStats();
    stats.GenerationNumber = generation;
    if constexpr (EnableMT9DynamicPrecisionCounters) {
        MT9DynamicPrecisionFailures.fetch_add(1, std::memory_order_relaxed);
    }

    const char *reason = "InvalidBound";
    switch (stats.Failure) {
        case FractalShark::RefOrbitPrecisionFailure::AmbiguousSample:
            reason = "AmbiguousSample";
            break;
        case FractalShark::RefOrbitPrecisionFailure::UnsupportedConversion:
            reason = "UnsupportedConversion";
            break;
        case FractalShark::RefOrbitPrecisionFailure::InvalidBound:
        case FractalShark::RefOrbitPrecisionFailure::None:
            break;
    }
    std::ostringstream summary;
    summary << "MT9 dynamic precision warning: Cannot guarantee equivalence to fixed MT9: " << reason
            << ", Z" << orbitIteration << ", steps=" << stats.Steps << '/' << iterationLimit
            << ", bits=" << mpf_get_prec(x) << '/' << stats.FullBits;
    const auto margin = schedule.DescribeWorstCertification();
    // Extra gap replay and formatting happen only for the first warning. Both
    // source components are still live, so the limiting budget belongs to this state.
    const auto current = schedule.DescribeCertification(x, y, format);
    std::ostringstream message;
    message << std::setprecision(std::numeric_limits<double>::max_digits10) << summary.str()
            << ", certification_target=fixed_mt9, generation=" << stats.GenerationNumber
            << ", min_bits=" << stats.MinimumBits << ", mean_bits=" << stats.MeanBits
            << ", reduced_steps=" << stats.ReducedSteps
            << ", certification_fast_components=" << stats.FastCertifiedComponents
            << ", certification_regular_components=" << stats.RegularCertificationComponents
            << ", certification_fast_percent=" << MT9FastCertificationPercent(stats)
            << ", continuing dynamic orbit with uncertified samples, sample_type=" << sampleType << ", "
            << MT9WorstErrorBudgets(margin, ", ") << ", limiting_component=" << current.Component
            << ", limiting_boundary=" << current.Boundary << ", headroom_bits=" << current.HeadroomBits;

    AppendMT9Coordinate(message, "cx", cx.backend());
    AppendMT9Coordinate(message, "cy", cy.backend());
    if constexpr (EnableMT9DynamicPrecisionCounters) {
        const auto counters = RefOrbitCalc::GetDynamicPrecisionCounters();
        message << ", totals: successes=" << counters->Successes << " failures=" << counters->Failures;
    }
    FractalShark::Log::Write(message.str(), __FILE__, __LINE__);
}

} // namespace

std::optional<FractalShark::RefOrbitDynamicPrecisionCounters>
RefOrbitCalc::GetDynamicPrecisionCounters()
{
    if constexpr (EnableMT9DynamicPrecisionCounters) {
        // Totals do not publish orbit data. Relaxed ordering is sufficient; the two
        // independent loads are an observational snapshot, not a transaction.
        return FractalShark::RefOrbitDynamicPrecisionCounters{
            MT9DynamicPrecisionSuccesses.load(std::memory_order_relaxed),
            MT9DynamicPrecisionFailures.load(std::memory_order_relaxed)};
    } else {
        return std::nullopt;
    }
}

// Samples retain MT3's delayed pipeline: iteration i>0 publishes the preceding
// sampled state, starting with Z1=c. Dynamic scheduling has an independent derivative
// and an error certificate; the fixed specialization contains neither mechanism.
template <typename IterType,
          class T,
          class SubType,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          bool DynamicPrecision>
void
RefOrbitCalc::AddPerturbationReferencePointMT9Karatsuba(const FractalShark::RefOrbitDecision &decision,
                                                        const PointZoomBBConverter &ptz,
                                                        HighPrecision cx,
                                                        HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::RefOrbitBackendPolicy::ProgressBackend(decision.Backend),
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    auto *results = newArray.get();
    std::conditional_t<DynamicPrecision, BenchmarkData, std::monostate> dynamicTimer;
    std::conditional_t<DynamicPrecision,
                       FractalShark::RefOrbitWorstCertificationDiagnostics,
                       std::monostate>
        certification;
    if constexpr (DynamicPrecision) {
        dynamicTimer.StartTimer();
        m_LastDynamicPrecisionStats.emplace();
        m_LastDynamicPrecisionStats->GenerationNumber = results->GetGenerationNumber();
        m_LastDynamicPrecisionStats->FullBits = HighPrecision::defaultPrecisionInBits();
        m_LastDynamicPrecisionStats->MinimumBits = HighPrecision::defaultPrecisionInBits();
    }
    InitResults<IterType, T, decltype(*results), PExtras, ReuseMode::DontSaveForReuse>(
        decision, *results, ptz, cx, cy);

    const auto requestedBits = results->GetReferencePrecisionKey().RequestedBits;
    const IterTypeFull iterationLimit = m_Fractal.GetNumIterations<IterType>();
    OrbitStorage::Builder builder{*results,
                                  m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};
    if (iterationLimit != 0) {
        MPIRBoundedAllocator boundedAllocator;
        boundedAllocator.InitScopedAllocators();
        MpirTlsScope callerTls(MpirTlsScope::Mode::Bounded);
        // Reverse destruction order guarantees that products and all MPIR
        // values disappear before callerTls, including on cancellation or exceptions.
        const auto makeOperand = [requestedBits] {
            return requestedBits == 0 ? HighPrecision{}
                                      : HighPrecision{HighPrecision::SetPrecision::True, requestedBits};
        };
        auto cxMpf = makeOperand();
        RecordCpuPrecision(*results, mpf_get_prec(cxMpf.backend()), 0);
        auto cyMpf = makeOperand();
        auto zx = makeOperand();
        auto zy = makeOperand();
        auto zxSquared = makeOperand();
        auto zySquared = makeOperand();
        auto cross = makeOperand();
        auto temporary = makeOperand();
        mpf_set(cxMpf.backend(), cx.backend());
        mpf_set(cyMpf.backend(), cy.backend());
        mpf_set(zx.backend(), cxMpf.backend());
        mpf_set(zy.backend(), cyMpf.backend());
        std::conditional_t<DynamicPrecision,
                           std::optional<FractalShark::RefOrbitPrecisionSchedule>,
                           std::monostate>
            schedule;
        std::conditional_t<DynamicPrecision,
                           std::optional<FractalShark::RefOrbitRawPrecisionGuard>,
                           std::monostate>
            precisionGuard;
        if constexpr (DynamicPrecision) {
            schedule.emplace(mpf_get_prec(zx.backend()), cxMpf.backend(), cyMpf.backend());
            schedule->EnableDiagnosticCapture(m_MT9DiagnosticObserver != nullptr);
            precisionGuard.emplace(zx.backend(),
                                   zy.backend(),
                                   zxSquared.backend(),
                                   zySquared.backend(),
                                   cross.backend(),
                                   temporary.backend());
        }
        constexpr auto format = std::is_same_v<T, double>  ? FractalShark::RefOrbitSampleFormat::Native64
                                : std::is_same_v<T, float> ? FractalShark::RefOrbitSampleFormat::Native32
                                : std::is_same_v<T, HDRFloat<double>>
                                    ? FractalShark::RefOrbitSampleFormat::Hdr64
                                    : FractalShark::RefOrbitSampleFormat::Hdr32;
        // Certify and observe the same live state that is converted below. Only
        // the schedule's first failure transition emits a warning; replay is observational.
        const auto checkState = [&](uint64_t stateIteration) {
            bool certified = true;
            if constexpr (DynamicPrecision) {
                const bool previouslyFailed =
                    schedule->GetStats().Failure != FractalShark::RefOrbitPrecisionFailure::None;
                certified = schedule->Certify(zx.backend(), zy.backend(), format);
                if (!certified && !previouslyFailed) {
                    RecordMT9CertificationFailure(*schedule,
                                                  *m_LastDynamicPrecisionStats,
                                                  cx,
                                                  cy,
                                                  zx.backend(),
                                                  zy.backend(),
                                                  format,
                                                  results->GetGenerationNumber(),
                                                  stateIteration,
                                                  iterationLimit,
                                                  typeid(T).name());
                }
            }
            if (m_MT9DiagnosticObserver == nullptr) {
                return;
            }
            FractalShark::RefOrbitCertificationDiagnostics diagnostics;
            const FractalShark::RefOrbitCertificationDiagnostics *certificate = nullptr;
            const FractalShark::RefOrbitStepDiagnostics *step = nullptr;
            if constexpr (DynamicPrecision) {
                diagnostics = schedule->DescribeCertification(zx.backend(), zy.backend(), format);
                certificate = &diagnostics;
                step = &schedule->GetStepDiagnostics();
            }
            m_MT9DiagnosticObserver->OnState({stateIteration,
                                              zx.backend(),
                                              zy.backend(),
                                              cx.backend(),
                                              cy.backend(),
                                              mpf_get_prec(zx.backend()),
                                              certified,
                                              certificate,
                                              step});
        };
        FractalShark::RefOrbitKaratsubaProductsT<DynamicPrecision> products(mpf_get_prec(zx.backend()),
                                                                            m_Mt9Workers);
        const T cxCast = ProjectBailoutCoordinate<T, SubType>(cxMpf.backend());
        const T cyCast = ProjectBailoutCoordinate<T, SubType>(cyMpf.backend());
        const T highOne{1.0};
        const T highTwo{2.0};
        // Match MT3's |Z+c|² > 256 test on the existing control samples. It
        // terminates publication only. Testing this proxy against 4 would even
        // truncate the bounded c=-1 orbit at Z=-1. Bad uses float-normal range.
        const SubType escapeNormSquared = static_cast<SubType>(256);
        const T smallFloat{static_cast<SubType>(1.1754944e-38)};
        const SubType glitch = static_cast<SubType>(0.0000001);
        T dzdcX{1.0};
        T dzdcY{0.0};
        FractalShark::RefOrbitSample<T> previousX;
        FractalShark::RefOrbitSample<T> previousY;

        // One update sequence keeps startup and steady-state arithmetic identical.
        // Workers snapshot occupied widths after clipping, including exact zero inputs.
        const auto advanceState = [&](uint64_t stateIteration, bool allowReduction) {
            if constexpr (DynamicPrecision) {
                const auto bits = schedule->BeginStep(zx.backend(), zy.backend(), allowReduction);
                precisionGuard->Set(bits, *schedule);
            }
            if (m_MT9DiagnosticObserver != nullptr) {
                m_MT9DiagnosticObserver->OnStepInput(stateIteration, zx.backend(), zy.backend());
            }
            products.Compute(
                zxSquared.backend(), zySquared.backend(), cross.backend(), zx.backend(), zy.backend());
            if constexpr (DynamicPrecision) {
                schedule->ComputeStep(zx.backend(),
                                      zy.backend(),
                                      zxSquared.backend(),
                                      zySquared.backend(),
                                      cross.backend(),
                                      temporary.backend(),
                                      cxMpf.backend(),
                                      cyMpf.backend());
            } else {
                mpf_mul_ui(cross.backend(), cross.backend(), 2);
                mpf_add(zy.backend(), cross.backend(), cyMpf.backend());
                mpf_sub(temporary.backend(), zxSquared.backend(), zySquared.backend());
                mpf_add(zx.backend(), temporary.backend(), cxMpf.backend());
            }
        };

        // Cancellation is checked after setup, before the first certification/update.
        if (!AbortMonitor::GetStopCalculatingGlobal()) {
            // Peel iteration zero: capture Z1=c and advance once without publishing a sample
            // or updating the periodicity derivative. The steady loop has a preceding sample, so
            // its publication and periodicity work need no per-iteration startup condition.
            checkState(1);
            const auto firstX = FractalShark::ProjectPipelinedOrbitSample<T>(zx.backend());
            const auto firstY = FractalShark::ProjectPipelinedOrbitSample<T>(zy.backend());
            advanceState(1, false);
            previousX = firstX;
            previousY = firstY;

            for (IterTypeFull i = 1; i < iterationLimit; ++i) {
                if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                    AbortMonitor::GetStopCalculatingGlobal()) {
                    break;
                }
                checkState(i + 1);
                const auto currentX = FractalShark::ProjectPipelinedOrbitSample<T>(zx.backend());
                const auto currentY = FractalShark::ProjectPipelinedOrbitSample<T>(zy.backend());
                T doubleZx = previousX.Control;
                T doubleZy = previousY.Control;
                [[maybe_unused]] bool periodicityShouldBreak = false;
                builder.Append(previousX.Published, previousY.Published);
                if constexpr (PExtras == PerturbExtras::Bad) {
                    const T norm = HdrReduce((doubleZx * doubleZx + doubleZy * doubleZy) * glitch);
                    const auto zxReduced = HdrReduce(HdrAbs(doubleZx));
                    const auto zyReduced = HdrReduce(HdrAbs(doubleZy));
                    results->SetBad(HdrCompareToBothPositiveReducedLE(zxReduced, smallFloat) ||
                                    HdrCompareToBothPositiveReducedLE(zyReduced, smallFloat) ||
                                    HdrCompareToBothPositiveReducedLE(norm, smallFloat));
                }
                progress.Observe(i, *results, zx.backend());
                const SubType tempZX = static_cast<SubType>(doubleZx) + static_cast<SubType>(cxCast);
                const SubType tempZY = static_cast<SubType>(doubleZy) + static_cast<SubType>(cyCast);
                const SubType znSize = tempZX * tempZX + tempZY * tempZY;

                HdrReduce(dzdcX);
                HdrReduce(dzdcY);
                HdrReduce(doubleZx);
                HdrReduce(doubleZy);
                const T orbitNorm = HdrMaxPositiveReduced(HdrAbs(doubleZx), HdrAbs(doubleZy));
                const T derivativeNorm = HdrMaxPositiveReduced(HdrAbs(dzdcX), HdrAbs(dzdcY));
                auto periodicityRadius = results->GetMaxRadius() * derivativeNorm * highTwo;
                HdrReduce(periodicityRadius);
                if (HdrCompareToBothPositiveReducedLT(orbitNorm, periodicityRadius)) {
                    if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                        periodicityShouldBreak = true;
                    }
                } else {
                    const T dzdcXOrig = dzdcX;
                    dzdcX = highTwo * (doubleZx * dzdcX - doubleZy * dzdcY) + highOne;
                    dzdcY = highTwo * (doubleZx * dzdcY + doubleZy * dzdcXOrig);
                }
                advanceState(i + 1, true);
                previousX = currentX;
                previousY = currentY;
                // Benchmark mode retains derivative work but compiles out periodicity termination.
                if constexpr (BenchmarkState == BenchmarkMode::Disable) {
                    if (periodicityShouldBreak) {
                        results->SetPeriodMaybeZero(
                            static_cast<IterType>(results->GetCountOrbitEntries()));
                        break;
                    }
                }
                if (znSize > escapeNormSquared) {
                    break;
                }
            }
            if constexpr (DynamicPrecision) {
                m_LastDynamicPrecisionStats = schedule->GetStats();
                // Convert stored certificate bounds to display units only at exit.
                // Unchecked final pipeline updates cannot replace tighter checked states.
                certification = schedule->DescribeWorstCertification();
            }
        }
    }

    // Every normal exit, including startup and cancellation, completes metadata once.
    // Certification is diagnostic; warned samples retain the normal publication path.
    if constexpr (PExtras == PerturbExtras::Bad) {
        results->SetBad(false);
    }
    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);
    RememberReservation(*results);
    PushbackResults(std::move(newArray));
    if constexpr (DynamicPrecision) {
        m_LastDynamicPrecisionStats->GenerationNumber = results->GetGenerationNumber();
        m_LastDynamicPrecisionStats->PublishedGenerationNumber = results->GetGenerationNumber();
        dynamicTimer.StopTimer();
        m_LastDynamicPrecisionStats->ElapsedMilliseconds = dynamicTimer.GetDeltaInMs();
        auto origin = results->GetReferencePrecisionKey();
        origin.Dynamic = m_LastDynamicPrecisionStats;
        results->SetReferencePrecisionKey(origin);
        // Report each component's tightest checked certificate, including its limit
        // and state index. Current/max use the same full precision unit; their
        // difference is the conservative headroom at that check, before display rounding.
        // Keep console work outside timing and independent of the optional atomics.
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "MT9 dynamic precision orbit: generation="
            << m_LastDynamicPrecisionStats->GenerationNumber
            << " steps=" << m_LastDynamicPrecisionStats->Steps
            << " reduced_steps=" << m_LastDynamicPrecisionStats->ReducedSteps
            << " certification_enabled=1 certification_diagnostic_only=1"
            << " certification_target=fixed_mt9"
            << " certification_fast_components=" << m_LastDynamicPrecisionStats->FastCertifiedComponents
            << " certification_regular_components="
            << m_LastDynamicPrecisionStats->RegularCertificationComponents
            << " certification_fast_percent="
            << MT9FastCertificationPercent(*m_LastDynamicPrecisionStats) << ' '
            << MT9WorstErrorBudgets(certification, " ");
        if constexpr (EnableMT9DynamicPrecisionCounters) {
            if (m_LastDynamicPrecisionStats->Steps != 0 &&
                m_LastDynamicPrecisionStats->Failure == FractalShark::RefOrbitPrecisionFailure::None &&
                !AbortMonitor::GetStopCalculatingGlobal()) {
                MT9DynamicPrecisionSuccesses.fetch_add(1, std::memory_order_relaxed);
            }
            // One snapshot per completed attempt; neither atomics nor logging enter
            // the per-iteration path, and both compile out when instrumentation is off.
            const auto counters = GetDynamicPrecisionCounters();
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "MT9 dynamic precision totals: successes=" << counters->Successes
                << " failures=" << counters->Failures;
        }
    }
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::AddPerturbationReferencePointMT5(const FractalShark::RefOrbitDecision &decision,
                                               const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << L"AddPerturbationReferencePointMT5 disabled, using MT3";
    AddPerturbationReferencePointMT3<IterType, T, SubType, Periodicity, BenchmarkState, PExtras, Reuse>(
        decision, ptz, cx, cy);
}

template <typename IterType,
          class T,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
bool
RefOrbitCalc::AddPerturbationReferencePointGPU(const FractalShark::RefOrbitDecision &decision,
                                               const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    UnpublishedOrbitFile pending;
    bool cancelled = false;
    std::optional<FractalShark::OrbitProgress> progress;
    if (m_ProgressSink)
        progress.emplace(*m_ProgressSink, std::chrono::steady_clock::now());

    auto results = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    pending.Track(*results);
    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(decision, *results, ptz, cx, cy);

    const uint64_t numIters = m_Fractal.GetNumIterations<IterType>();
    const auto &gpu = *decision.Gpu;
    gpu.CheckWidth();
    HpShark::LaunchParams launchParams{0, 0};
    launchParams.Arithmetic = gpu.Arithmetic;

    auto runReference = [&]<class SharkFloatParams>() {
        uint64_t totalExecutedIters = 0;
        const auto effectivePrecisionLimbs = gpu.ActiveLimbs;

        HighPrecision cxCopy;
        HighPrecision cyCopy;
        if (decision.RequestedBits != 0) {
            const auto effectiveBits = gpu.WorkingBits();
            cxCopy.precisionInBits(effectiveBits);
            cyCopy.precisionInBits(effectiveBits);
        }
        mpf_set(cxCopy.backend(), cx.backend());
        mpf_set(cyCopy.backend(), cy.backend());

        const auto publish = [&](auto &session, PerturbationAlg generator) {
            // A capacity check can choose NTT after the initial Direct quote.
            // Only the session that actually runs may identify the producer.
            auto origin = results->GetReferencePrecisionKey();
            const auto progressBackend = FractalShark::RefOrbitBackendPolicy::ProgressBackend(generator);
            origin.Generator = generator;
            origin.WorkingBits = gpu.WorkingBits();
            origin.ActiveLimbs = effectivePrecisionLimbs;
            origin.StorageLimbs = SharkFloatParams::GlobalNumUint32;
            results->SetReferencePrecisionKey(origin);
            auto &combo = session.GetResults();
            OrbitStorage::Builder builder{
                *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

            for (;;) {
                if (AbortMonitor::GetStopCalculatingGlobal()) {
                    cancelled = true;
                    return;
                }
                constexpr uint64_t maxOutputIters =
                    HpShark::HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters;

                const uint64_t remaining =
                    numIters > totalExecutedIters ? numIters - totalExecutedIters : 0;
                if (remaining == 0) {
                    break;
                }

                const uint64_t itersToRun = remaining > maxOutputIters ? maxOutputIters : remaining;
                session.InvokeRenderChunk(itersToRun);
                totalExecutedIters += combo.OutputIterCount;

                for (uint64_t i = 0; i < combo.OutputIterCount; ++i) {
                    builder.Append(combo.OutputIters[i].x, combo.OutputIters[i].y);
                }

                const bool terminal =
                    combo.PeriodicityStatus == HpShark::PeriodicityResult::PeriodFound ||
                    combo.PeriodicityStatus == HpShark::PeriodicityResult::Escaped ||
                    combo.PeriodicityStatus == HpShark::PeriodicityResult::Unknown ||
                    totalExecutedIters >= numIters;
                if (progress) {
                    // The append above already owns the complete host prefix. No
                    // extra device reads or synchronization for either product.
                    progress->BatchOrbit(*results,
                                         progressBackend,
                                         effectivePrecisionLimbs,
                                         totalExecutedIters,
                                         numIters,
                                         terminal,
                                         std::chrono::steady_clock::now());
                }
                if (terminal) {
                    break;
                }
            }

            if (combo.PeriodicityStatus == HpShark::PeriodicityResult::PeriodFound) {
                results->SetPeriodMaybeZero(results->GetCountOrbitEntries());
            } else {
                results->SetPeriodMaybeZero(0);
            }
        };
        if constexpr (SharkFloatParams::GlobalNumUint32 <= HpShark::DirectConvolution::MaxActive) {
            const auto plan = HpShark::DirectConvolution::Session<SharkFloatParams>::Select(
                effectivePrecisionLimbs, numIters, HpShark::OrbitTables::Fresh, launchParams.Arithmetic);
            if (plan.Blocks) {
                auto real = std::make_unique<HpShark::HpSharkFloat<SharkFloatParams>>();
                auto imag = std::make_unique<HpShark::HpSharkFloat<SharkFloatParams>>();
                real->MpfToHpGpu(cxCopy.backend(), HpShark::InjectNoiseInLowOrder::Disable);
                imag->MpfToHpGpu(cyCopy.backend(), HpShark::InjectNoiseInLowOrder::Disable);
                HpShark::DirectConvolution::Session<SharkFloatParams> direct(
                    launchParams, results->GetMaxRadius(), *real, *imag, plan);
                publish(direct, PerturbationAlg::GpuDirect);
                return;
            }
        }
        HpShark::NTT::GpuOrbitSession<SharkFloatParams> session(launchParams,
                                                                results->GetMaxRadius(),
                                                                cxCopy.backend(),
                                                                cyCopy.backend(),
                                                                effectivePrecisionLimbs,
                                                                nullptr);
        publish(session, PerturbationAlg::GPU);
    };

    const auto limbCount = gpu.StorageLimbs;
    if constexpr (std::is_same_v<T, HDRFloat<double>>) {
        HpShark::DispatchByLimbCount<HpShark::SharkParamsDblFamily>(limbCount, runReference);
    } else if constexpr (std::is_same_v<T, HDRFloat<CudaDblflt<dblflt>>>) {
        HpShark::DispatchByLimbCount<HpShark::SharkParamsDbfFamily>(limbCount, runReference);
    } else {
        HpShark::DispatchByLimbCount<HpShark::SharkParamsBaseFamily>(limbCount, runReference);
    }

    if (cancelled || AbortMonitor::GetStopCalculatingGlobal())
        return false;
    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);
    RememberReservation(*results);

    // A CUDA initialization or transfer failure must leave the cache untouched.
    PushbackResults(std::move(results));
    pending.Publish();
    return true;
}

template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
bool
RefOrbitCalc::IsPerturbationResultUsefulHere(size_t i,
                                             const FractalShark::RefOrbitDecision &decision) const
{
    const auto *results = GetEltConst<IterType, T, PExtras>(i);
    if (results == nullptr) {
        return false;
    }

    // Public samples match the entire effective storage configuration.
    // A reuse anchor contributes only its separate intermediate stream.
    if constexpr (!Authoritative &&
                  (PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::SimpleCompression)) {
        if (results->GetOrbitStorage() != m_Fractal.GetOrbitStorage())
            return false;
        if constexpr (PExtras == PerturbExtras::SimpleCompression) {
            if (results->GetCompressionErrorExp() !=
                m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low))
                return false;
        }
    }

    const auto &key = results->GetReferencePrecisionKey();
    // A manual comparison must run the experimental producer even at the
    // default precision. A deliberately imported orbit has no producer.
    const auto experimental = [](PerturbationAlg method) {
        return method == PerturbationAlg::CertifiedReturnMap || RefOrbitBackendPolicy::IsHybrid(method);
    };
    if (decision.RequestedBits != 0 || (key.Generator != PerturbationAlg::Auto &&
                                        (experimental(decision.Backend) || experimental(key.Backend)))) {
        if (key.RequestedBits != decision.RequestedBits || key.Backend != decision.Backend)
            return false;
    }

    const auto maxIterations = results->GetMaxIterations();
    if (maxIterations <= results->GetCountOrbitEntries() &&
        maxIterations < m_Fractal.GetNumIterations<IterType>()) {
        return false;
    }

    if constexpr (Authoritative) {
        return results->GetAuthoritativePrecisionInBits() != 0;
    } else {
        if (results->GetHiX() < m_Fractal.GetMinX() || results->GetHiX() > m_Fractal.GetMaxX() ||
            results->GetHiY() < m_Fractal.GetMinY() || results->GetHiY() > m_Fractal.GetMaxY()) {
            return false;
        }
        if (results->GetPeriodMaybeZero() == 0) {
            return true;
        }

        // The periodicity stop depends on the generation radius. A short
        // orbit from a wider view can hide detail on zoom-in at the same center.
        auto viewRadius = ReferenceRadiusForView<T>(m_Fractal.GetMaxY() - m_Fractal.GetMinY());
        auto generationRadius = results->GetMaxRadius();
        HdrReduce(viewRadius);
        HdrReduce(generationRadius);
        const auto positiveRadius = [](const T &radius) {
            if constexpr (requires { radius.getMantissa(); }) {
                // HDR zero can carry a non-canonical exponent in saved data.
                return radius.getMantissa() > typename T::TemplateSubType{};
            } else {
                return radius > T{};
            }
        };
        return positiveRadius(viewRadius) && positiveRadius(generationRadius) &&
               HdrCompareToBothPositiveReducedGE(viewRadius, generationRadius);
    }
}

template <typename IterType,
          class T,
          class SubType,
          PerturbExtras PExtras,
          RefOrbitCalc::Extras Ex,
          class ConvertTType>
const PerturbationResults<IterType, ConvertTType, PExtras> *
RefOrbitCalc::GetUsefulPerturbationResults() const
{
    std::lock_guard lk(m_PerturbationMutex);

    m_GenerationBeforeLookup = m_GenerationNumber;
    const bool paired = !std::is_same_v<T, ConvertTType> ||
                        (OrbitStorage::IsPacked(m_Fractal.GetOrbitStorage().Method) &&
                         UsesPairedOrbit(m_Fractal.GetRenderAlgorithm().Algorithm));
    const RequestedHierarchy request{Ex, paired, m_Fractal.GetLAParameters()};
    const auto decision = GetBackendDecision();
    const auto *resultsExisting = FindCachedReference<IterType, ConvertTType, false, PExtras>(
        *this, m_C.size(), decision, [&](const auto &entry) { return request.Matches(entry); });
    m_LastUsedRefOrbit = resultsExisting;
    return resultsExisting;
}

template <typename IterType,
          class T,
          class SubType,
          PerturbExtras PExtras,
          RefOrbitCalc::Extras Ex,
          class ConvertTType>
PerturbationResults<IterType, ConvertTType, PExtras> *
RefOrbitCalc::GetAndCreateUsefulPerturbationResults(const PointZoomBBConverter &ptz)
{
    std::lock_guard lk(m_PerturbationMutex);

    m_GenerationBeforeLookup = m_GenerationNumber;
    // Trim before any lookup so a later lookup during double-float conversion
    // cannot evict the source orbit selected earlier in this call.
    if (m_C.size() > MaxStoredOrbits) {
        ResetLastUsedOrbit();
        m_C.erase(m_C.begin());
    }

    constexpr bool IsHdrDblflt = std::is_same<ConvertTType, HDRFloat<CudaDblflt<MattDblflt>>>::value;
    constexpr bool IsDblflt = std::is_same<ConvertTType, CudaDblflt<MattDblflt>>::value;
    constexpr bool UsingDblflt = IsHdrDblflt || IsDblflt;
    bool added = false;

    constexpr bool useV3 = Ex == Extras::IncludeLAv3;
    // A packed paired render uploads a converted hierarchy directly from
    // the source. It needs exactly the raw paired acceptance and AT policy.
    const bool paired = UsingDblflt || (OrbitStorage::IsPacked(m_Fractal.GetOrbitStorage().Method) &&
                                        UsesPairedOrbit(m_Fractal.GetRenderAlgorithm().Algorithm));
    const RequestedHierarchy request{Ex, paired, m_Fractal.GetLAParameters()};

    const auto decision = GetBackendDecision();
    PerturbationResults<IterType, T, PExtras> *results =
        GetUsefulPerturbationResultsMutable<IterType, T, false, PExtras>(decision);
    if constexpr (UsingDblflt) {
        // A self-contained converted hit needs neither its original double
        // table nor the original double orbit. Only a rebuild needs both.
        auto *ready = FindCachedReference<IterType, ConvertTType, false, PExtras>(
            *this, m_C.size(), decision, [&](const auto &entry) { return request.Matches(entry); });
        const bool preferredSource = results && IsPreferredImport(results->GetGenerationNumber(), 0);
        if (ready &&
            (!results ||
             (preferredSource ? ready->GetConversionSourceGeneration() == results->GetGenerationNumber()
                              : ready->GetHiZoomFactor() >= results->GetHiZoomFactor()))) {
            m_LastUsedRefOrbit = ready;
            return ready;
        }
    }
    if (!results) {
        // A replay reads only the intermediate stream, so an anchor stored
        // alongside either layout can serve any of the five destinations.
        // Scaled arithmetic needs fresh underflow flags from its own generator.
        if constexpr (PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::SimpleCompression) {
            if (FractalShark::RefOrbitBackendPolicy::RequiresReuse(decision.Backend)) {
                if (!m_HasPerturbationGuess) {
                    m_PerturbationGuessCalcX = (ptz.GetMaxX() + ptz.GetMinX()) / HighPrecision{2};
                    m_PerturbationGuessCalcY = (ptz.GetMaxY() + ptz.GetMinY()) / HighPrecision{2};
                    m_HasPerturbationGuess = true;
                }
                const auto &x = m_PerturbationGuessCalcX;
                const auto &y = m_PerturbationGuessCalcY;
                const auto replay = [&]<PerturbExtras Anchor>(size_t index) {
                    if (!IsPerturbationResultUsefulHere<IterType, T, true, Anchor>(index, decision))
                        return false;
                    const auto *source = GetEltConst<IterType, T, Anchor>(index);
                    // The two look-ahead entries and the initial values must
                    // be available before a replay worker can start.
                    constexpr IterType minAnchorPeriod = 5;
                    if (!source || source->GetPeriodMaybeZero() < minAnchorPeriod)
                        return false;
                    return DispatchReferenceReuse(
                        decision.Backend,
                        [&]<ReuseMode, ReuseMode Replay>() {
                            return AddPerturbationReferencePointSTReuse<IterType,
                                                                        T,
                                                                        SubType,
                                                                        true,
                                                                        BenchmarkMode::Disable,
                                                                        Replay,
                                                                        PExtras>(
                                decision, ptz, x, y, source);
                        },
                        [&]<ReuseMode Mode>() {
                            return AddPerturbationReferencePointMT3Reuse<IterType,
                                                                         T,
                                                                         SubType,
                                                                         true,
                                                                         BenchmarkMode::Disable,
                                                                         Mode,
                                                                         PExtras>(
                                decision, ptz, x, y, source);
                        });
                };
                // Search newest first across all layouts. Grouping by the
                // physical entry type would silently favor plain anchors
                // over newer RC anchors with the same intermediate precision.
                for (size_t end = m_C.size(); end && !added; --end) {
                    added = replay.template operator()<PerturbExtras::Disable>(end - 1) ||
                            replay.template operator()<PerturbExtras::SimpleCompression>(end - 1);
                }
            }
        }
        if (!added) {
            AddPerturbationReferencePoint<IterType, T, SubType, PExtras, BenchmarkMode::Disable>(
                decision, ptz);
            // A cancelled private build has no cache entry. Never select an
            // older generation or start building an LA table in its place.
            if (AbortMonitor::GetStopCalculatingGlobal())
                return nullptr;
        }
        added = true;
        results = GetLast<IterType, T, PExtras>();
    }

    // This is a weird case.  Suppose you generate a Perturbation-only set of results
    // with things set to DontSave.  Then you generate a an LA-enabled orbit with
    // things set to EnableWithSave.  The LA-enabled orbit will not be saved.
    AddPointOptions optionsToUse = m_RefOrbitOptions;

    if (results == nullptr) {
        throw FractalSharkSeriousException("So it seems there's a bug.  Unexpected nullptr results.");
    }

    if (results->GetRefOrbitOptions() == AddPointOptions::DontSave &&
        (m_RefOrbitOptions == AddPointOptions::EnableWithSave ||
         m_RefOrbitOptions == AddPointOptions::EnableWithoutSave)) {

        optionsToUse = AddPointOptions::DontSave;
    }

    // Stage a complete replacement before detaching the previous table.
    // A retained file-backed orbit may already own the canonical LA files.
    // Keep its on-disk snapshot intact: a replacement uses scratch storage
    // and an explicit save writes a fresh, self-contained bundle.
    const auto tableStorage = [](AddPointOptions original, bool newOrbit) {
        if (newOrbit || original == AddPointOptions::DontSave)
            return original;
        return AddPointOptions::EnableWithoutSave;
    };
    if constexpr (Ex != Extras::None) {
        static_assert(PExtras == PerturbExtras::Disable || PExtras == PerturbExtras::SimpleCompression);
        if (!request.Matches(*results)) {
            auto table = std::make_unique<LAReference<IterType, T, SubType, PExtras>>(
                request.m_Parameters,
                useV3,
                tableStorage(optionsToUse, added),
                results->GenFilename(GrowableVectorTypes::LAInfoDeep, L"", true),
                results->GenFilename(GrowableVectorTypes::LAStageInfo, L"", true));
            table->GenerateApproximationData(m_LaWorkers, *results, results->GetMaxRadius(), paired);
            results->SetLaReference(std::move(table), GetNextGenerationNumber());
        }
    }

    const auto saveSource = [&] {
        if ((optionsToUse == AddPointOptions::EnableWithSave ||
             optionsToUse == AddPointOptions::EnableWithoutSave) &&
            added) {
            results->WriteMetadata();
        }
    };

    if constexpr (UsingDblflt) {
        auto *resultsExisting = FindCachedReference<IterType, ConvertTType, false, PExtras>(
            *this, m_C.size(), decision, [&](const auto &entry) {
                return entry.GetConversionSourceGeneration() == results->GetGenerationNumber();
            });
        if (!resultsExisting) {
            saveSource();

            // Now generate the 2x32 results:
            auto results2(std::make_unique<PerturbationResults<IterType, ConvertTType, PExtras>>(
                optionsToUse, GetNextGenerationNumber()));
            results2->template CopyPerturbationResults<true>(m_CopyWorkers, *results);

            auto *results2Raw = results2.get();

            // A new converted orbit owns its own persistent files even
            // when the source was retained from an earlier render.
            if (optionsToUse == AddPointOptions::EnableWithSave ||
                optionsToUse == AddPointOptions::EnableWithoutSave)
                results2Raw->WriteMetadata();
            // Cache insertion may retire the source type under memory pressure.
            // Read its generation before insertion can release that source.
            const bool tracksPrecisionAttempt =
                m_LastDynamicPrecisionStats.has_value() &&
                m_LastDynamicPrecisionStats->PublishedGenerationNumber == results->GetGenerationNumber();
            PushbackResults(std::move(results2));
            m_LastUsedRefOrbit = results2Raw;
            if (tracksPrecisionAttempt) {
                // Double-float consumers receive a new cached generation after conversion.
                // Keep warning diagnostics attached to that final render reference.
                m_LastDynamicPrecisionStats->PublishedGenerationNumber =
                    results2Raw->GetGenerationNumber();
            }
            return results2Raw;
        } else {
            if constexpr (Ex != Extras::None) {
                if (!request.Matches(*resultsExisting)) {
                    // The source rows were built at double precision. Repeating
                    // the builder on rounded 2x32 samples changes decisions.
                    auto converted = std::make_unique<LAReference<
                        IterType,
                        ConvertTType,
                        typename PerturbationResults<IterType, ConvertTType, PExtras>::SubType,
                        PExtras>>(
                        tableStorage(resultsExisting->GetRefOrbitOptions(), false),
                        resultsExisting->GenFilename(GrowableVectorTypes::LAInfoDeep, L"", true),
                        resultsExisting->GenFilename(GrowableVectorTypes::LAStageInfo, L"", true));
                    converted->CopyLAReference(m_CopyWorkers, *results->GetLaReference());
                    resultsExisting->SetLaReference(std::move(converted), GetNextGenerationNumber());
                }
            }
            m_LastUsedRefOrbit = resultsExisting;
            return resultsExisting;
        }
    } else {
        m_LastUsedRefOrbit = results;
        saveSource();
        return results;
    }
}

template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetUsefulPerturbationResultsMutable(const FractalShark::RefOrbitDecision &decision)
{
    return FindCachedReference<IterType, T, Authoritative, PExtras>(
        *this, m_C.size(), decision, [](const auto &) { return true; });
}

template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
const PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetUsefulPerturbationResultsConst() const
{
    const auto decision = GetBackendDecision();
    return FindCachedReference<IterType, T, Authoritative, PExtras>(
        *this, m_C.size(), decision, [](const auto &) { return true; });
}

template <typename IterType,
          class SrcT,
          PerturbExtras SrcEnableBad,
          class DestT,
          PerturbExtras DestEnableBad>
PerturbationResults<IterType, DestT, DestEnableBad> *
RefOrbitCalc::CopyUsefulPerturbationResults(PerturbationResults<IterType, SrcT, SrcEnableBad> &source)
requires((SrcEnableBad == PerturbExtras::Bad && DestEnableBad == PerturbExtras::Bad) ||
         (SrcEnableBad == PerturbExtras::Disable && DestEnableBad == PerturbExtras::Disable))
{
    std::lock_guard lk(m_PerturbationMutex);

    // Both scaled renderers can start from double. Allocate the requested
    // projection and keep the fallback samples and their Bad flags in sync.
    auto copy = std::make_unique<PerturbationResults<IterType, DestT, DestEnableBad>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    copy->template CopyPerturbationResults<false>(m_CopyWorkers, source);
    auto *dest = copy.get();
    m_C.push_back(std::move(copy));
    return dest;
}

void
RefOrbitCalc::ClearPerturbationResults(PerturbationResultType type)
{
    std::lock_guard lk(m_PerturbationMutex);
    if (type == PerturbationResultType::LAOnly) {
        // Invalidate source and converted tables under the same lock. The
        // samples, generation radius, reference guess and provenance survive.
        for (auto &entry : m_C) {
            std::visit(
                [&](auto &results) {
                    if (results && results->GetLaReference())
                        results->SetLaReference(nullptr, GetNextGenerationNumber());
                },
                entry);
        }
        return;
    }
    ClearPerturbationResultsLocked();
}

void
RefOrbitCalc::ClearPerturbationResultsLocked()
{
    m_C.clear();
    m_PreferredImport = 0;

    ResetGuess();

    ResetLastUsedOrbit();
}

void
RefOrbitCalc::ResetLastUsedOrbit()
{
    m_LastUsedRefOrbit = {};
}

void
RefOrbitCalc::ResetGuess()
{
    m_PerturbationGuessCalcX = {};
    m_PerturbationGuessCalcY = {};
    m_HasPerturbationGuess = false;
}

void
RefOrbitCalc::ResetGuess(HighPrecision x, HighPrecision y)
{
    m_PerturbationGuessCalcX = std::move(x);
    m_PerturbationGuessCalcY = std::move(y);
    m_HasPerturbationGuess = true;
}

void
RefOrbitCalc::SaveAllOrbits()
{
    std::lock_guard lk(m_PerturbationMutex);

    auto lambda = [&](auto &elt) {
        const auto *results = elt.get();

        // Remove const / references / pointers
        using StrippedType = typename std::decay<decltype(results)>::type;
        using StrippedType2 = typename std::remove_pointer<StrippedType>::type;
        constexpr auto CurPExtras = StrippedType2::LocalPExtras;

        if constexpr (CurPExtras != PerturbExtras::MaxCompression) {
            auto resultsCopy = elt->CopyPerturbationResults(
                m_CopyWorkers, AddPointOptions::EnableWithSave, GetNextGenerationNumber());
            resultsCopy->WriteMetadata();
        }
    };

    for (size_t i = 0; i < m_C.size(); i++) {
        std::visit(lambda, m_C[i]);
    }
}

void
RefOrbitCalc::LoadAllOrbits()
{
    std::lock_guard lk(m_PerturbationMutex);

    // Identify obsolete entries before attempting any typed load. Evict them
    // after the scan so removals cannot affect directory iteration.
    std::vector<std::filesystem::path> obsoleteMetadata;
    const auto metadataExtension = GetFileExtension(GrowableVectorTypes::Metadata);
    for (const auto &entry : std::filesystem::directory_iterator(".")) {
        if (entry.path().extension() == metadataExtension && IsObsoleteNativeOrbitCache(entry.path())) {
            obsoleteMetadata.push_back(entry.path());
        }
    }
    for (const auto &metadata : obsoleteMetadata) {
        RemoveObsoleteNativeOrbitCache(metadata);
    }

    // Each native cache is an independent input boundary. A cache left
    // incomplete in the existing persistence window must not prevent loading
    // other saved references or force every later resume to fail on that file.
    // Do not catch allocation failures or change any save/flush behavior.
    const auto readMetadata = [](auto &results) {
        try {
            return results->ReadMetadata();
        } catch (const std::invalid_argument &exception) {
            FractalShark::Log::WriteException(
                "Skipping incomplete native reference metadata", exception, __FILE__, __LINE__);
        } catch (const std::out_of_range &exception) {
            FractalShark::Log::WriteException(
                "Skipping invalid native reference metadata", exception, __FILE__, __LINE__);
        } catch (const FractalSharkSeriousException &exception) {
            FractalShark::Log::WriteException(
                "Skipping unavailable native reference cache", exception, __FILE__, __LINE__);
        }
        return false;
    };

    // Probe in historical order. Destroy each failed mapping before opening the
    // next representation, and assign just one generation per file in this pass.
    auto lambda = [&]<typename IterType, PerturbExtras PExtras>() {
        for (const auto &entry : std::filesystem::directory_iterator(".")) {
            const auto file = entry.path().string();
            const auto dot = file.find_last_of('.');
            if (std::string_view(file).substr(dot + 1) != "met")
                continue;
            const auto nextGeneration = GetNextGenerationNumber();
            const auto stem = std::string_view(file).substr(0, dot);
            const std::wstring filename(stem.begin(), stem.end());
            auto probe = [&]<class T>() {
                auto results = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
                    filename, AddPointOptions::OpenExistingWithSave, nextGeneration);
                if (!readMetadata(results))
                    return false;
                m_C.push_back(std::move(results));
                return true;
            };
            auto tryTypes = [&]<class... Types>() {
                return (probe.template operator()<Types>() || ...);
            };
            tryTypes.template operator()<double,
                                         float,
                                         CudaDblflt<MattDblflt>,
                                         HDRFloat<double>,
                                         HDRFloat<float>,
                                         HDRFloat<CudaDblflt<MattDblflt>>>();
        }
    };

    lambda.template operator()<uint32_t, PerturbExtras::Disable>();
    lambda.template operator()<uint32_t, PerturbExtras::Bad>();
    lambda.template operator()<uint32_t, PerturbExtras::SimpleCompression>();
    lambda.template operator()<uint64_t, PerturbExtras::Disable>();
    lambda.template operator()<uint64_t, PerturbExtras::Bad>();
    lambda.template operator()<uint64_t, PerturbExtras::SimpleCompression>();
}

void
RefOrbitCalc::SetPerturbationAlg(PerturbationAlg alg)
{
    const auto previous = GetRequestedPerturbationAlg();
    if (alg != previous) {
        if (FractalShark::RefOrbitBackendPolicy::InvalidatesCache(previous, alg)) {
            ClearPerturbationResults(PerturbationResultType::All);
        }
        // Match the diagnostics reader lock when retiring the last attempt.
        std::lock_guard lock(m_PerturbationMutex);
        m_LastDynamicPrecisionStats.reset();
        m_PerturbationAlg = alg;
    }
}

void
RefOrbitCalc::SetReferencePrecisionOverride(uint64_t bits)
{
    if (bits > MaxReferencePrecisionOverrideBits) {
        throw FractalSharkSeriousException(
            "Reference orbit precision override exceeds the supported range.");
    }
    std::lock_guard lock(m_PerturbationMutex);
    if (bits == GetReferencePrecisionOverride()) {
        return;
    }
    // The same reference location can be regenerated at the new width.
    m_C.clear();
    ResetLastUsedOrbit();
    m_LastDynamicPrecisionStats.reset();
    m_ReferencePrecisionOverride.store(bits, std::memory_order_relaxed);
}

uint64_t
RefOrbitCalc::GetReferencePrecisionOverride() const
{
    return m_ReferencePrecisionOverride.load(std::memory_order_relaxed);
}

std::optional<FractalShark::RefOrbitDynamicPrecisionStats>
RefOrbitCalc::GetLastDynamicPrecisionStats() const
{
    std::lock_guard lock(m_PerturbationMutex);
    return m_LastDynamicPrecisionStats;
}

void
RefOrbitCalc::SetMT9DiagnosticObserver(FractalShark::RefOrbitMT9DiagnosticObserver *observer)
{
    std::lock_guard lock(m_PerturbationMutex);
    m_MT9DiagnosticObserver = observer;
}

FractalShark::RefOrbitDecision
RefOrbitCalc::GetBackendDecision() const
{
    return FractalShark::RefOrbitBackendPolicy::Resolve(
        GetRequestedPerturbationAlg(), GetReferencePrecisionOverride(), m_Fractal, m_NumCpuCores);
}

RefOrbitCalc::PerturbationAlg
RefOrbitCalc::GetPerturbationAlg() const
{
    return GetBackendDecision().Backend;
}

std::string
RefOrbitCalc::GetPerturbationAlgStr() const
{
    return std::string(FractalShark::RefOrbitBackendPolicy::Describe(GetPerturbationAlg()).Name);
}

void
RefOrbitCalc::RecordUpload(RefOrbitUpload upload)
{
    // No renderer pointers escape the owning worker. Join to the CPU
    // snapshot by upload generation, which changes when the rows change.
    std::lock_guard lock(m_PerturbationMutex);
    m_LastUpload = upload;
}

void
RefOrbitCalc::GetSomeDetails(RefOrbitDetails &details) const
{
    std::lock_guard lk(m_PerturbationMutex);

    // Both branches replace the entire snapshot. Reset only on a cache
    // miss so a hit needs no throwaway high-precision zoom object.
    auto lambda = [&](auto &&arg) {
        if (arg == nullptr) {
            details = {};
            return;
        }

        uint64_t LAMilliseconds = 0;
        uint64_t LASize = 0;

        if (arg->GetLaReference() != nullptr) {
            LAMilliseconds = arg->GetLaReference()->GetBenchmarkLA().GetDeltaInMs();
            LASize = arg->GetLaReference()->LogicalRows();
        }

        int64_t deltaPrecisionCached = 0;
        int64_t extraPrecisionCached = 0;
        arg->GetIntermediatePrecision(deltaPrecisionCached, extraPrecisionCached);

        const auto &origin = arg->GetReferencePrecisionKey();
        const bool imported = origin.Generator == PerturbationAlg::Auto;
        std::string algStr = FractalShark::RefOrbitBackendPolicy::GeneratorName(origin.Generator);
        if (FractalShark::RefOrbitBackendPolicy::IsGpu(origin.Generator)) {
            using ResultT = std::remove_pointer_t<std::decay_t<decltype(arg)>>;
            using OrbitT = typename ResultT::Type;
            if constexpr (std::is_same_v<OrbitT, HDRFloat<float>>) {
                algStr += "<HDRFloat<float>>";
            } else if constexpr (std::is_same_v<OrbitT, HDRFloat<double>>) {
                algStr += "<HDRFloat<double>>";
            } else if constexpr (std::is_same_v<OrbitT, HDRFloat<CudaDblflt<dblflt>>>) {
                algStr += "<HDRFloat<CudaDblflt>>";
            }
        }

        uint64_t orbitMilliseconds = arg->GetBenchmarkOrbit();
        if (origin.ReturnMap) {
            const auto &stats = *origin.ReturnMap;
            orbitMilliseconds += stats.DiscardedMilliseconds;
            algStr += ReturnMapDetails(stats);
        }
        if (origin.Dynamic) {
            const auto &stats = *origin.Dynamic;
            orbitMilliseconds = stats.ElapsedMilliseconds;
            if (stats.Failure != FractalShark::RefOrbitPrecisionFailure::None) {
                algStr += " [fixed-MT9 equivalence uncertain at Z" +
                          std::to_string(stats.FailureIteration) + ", " +
                          std::to_string(stats.FullBits) + " bits]";
            } else {
                algStr += " [min " + std::to_string(stats.MinimumBits) + " bits, " +
                          std::to_string(stats.ReducedSteps) + " reduced steps]";
            }
        }

        details = {arg->GetPeriodMaybeZero(),
                   arg->GetCompressedOrUncompressedOrbitSize(),
                   arg->GetCountOrbitEntries(),
                   arg->GetReuseSize(),
                   arg->GetCompressionErrorExp(),
                   arg->GetIntermediateCompressionErrorExp(),
                   deltaPrecisionCached,
                   extraPrecisionCached,
                   orbitMilliseconds,
                   LAMilliseconds,
                   LASize,
                   std::move(algStr),
                   arg->GetHiZoomFactor()};
        details.ReturnMap = origin.ReturnMap;
        if (const auto *table = arg->GetLaReference()) {
            details.LADeduplicated = table->UsesDeduplication();
            details.LAPhysicalRows = table->GetLAs().GetSize();
            details.LAIndexedPages = table->GetRowIndex().IndexedPages();
            details.LAIndexBytes = table->GetRowIndex().WordCount() * sizeof(uint32_t);
            const auto rowBytes = sizeof(*table->GetLAs().GetData());
            const auto stageBytes =
                table->GetLAStages().GetSize() * sizeof(*table->GetLAStages().GetData());
            details.LABytes = details.LAPhysicalRows * rowBytes + details.LAIndexBytes + stageBytes;
            details.LADenseBytes = LASize * rowBytes + stageBytes;
        }
        const auto *encoded = arg->GetBlocks();
        details.Storage = arg->GetOrbitStorage().Method;
        details.OrbitBytes = encoded ? encoded->GetView().Bytes()
                                     : details.CompressedIters * sizeof(*arg->GetOrbitData());
        using Result = std::remove_pointer_t<std::decay_t<decltype(arg)>>;
        details.RawOrbitBytes = details.UncompressedIters *
                                sizeof(GPUReferenceIter<typename Result::Type, PerturbExtras::Disable>);
        details.SharedSpans = encoded ? encoded->GetView().SpanCount : 0;
        const auto renderer = m_Fractal.GetRenderAlgorithm();
        if (renderer.Gpu == RequiresGpu::Yes && SupportsOrbitStorage(renderer.Algorithm)) {
            // Raw samples and RC waypoints upload as the same typed vector
            // used on the host. A packed upload may choose a dictionary.
            details.PreferredUploadBytes = details.OrbitBytes;
            if (encoded) {
                const auto &view = encoded->GetView();
                // Paired renderers keep the source precision on the host,
                // but a direct GPU dictionary already contains split pairs.
                const size_t entryBytes =
                    UsesPairedOrbit(renderer.Algorithm)
                        ? (view.Extended
                               ? sizeof(GPUReferenceIter<HDRFloat<CudaDblflt<MattDblflt>>,
                                                         PerturbExtras::Disable>)
                               : sizeof(
                                     GPUReferenceIter<CudaDblflt<MattDblflt>, PerturbExtras::Disable>))
                        : sizeof(*arg->GetOrbitData());
                details.PreferredUploadBytes = view.PreferredUploadBytes(entryBytes);
                details.DirectDictionary = view.PrefersDirect();
            }
        }
        if (m_LastUpload.Generation == arg->GetUploadGeneration() &&
            m_Fractal.GetRenderAlgorithm().Gpu == RequiresGpu::Yes)
            details.Upload = m_LastUpload;
        details.Generator = origin.Generator;
        details.Generation = arg->GetGenerationNumber();
        details.Imported = imported;
        details.Cached = !imported && origin.Generation <= m_GenerationBeforeLookup;
        details.WorkingBits = origin.WorkingBits;
        details.ReplayAnchorBits = origin.ReplayAnchorBits;
        details.ActiveLimbs = origin.ActiveLimbs;
        details.StorageLimbs = origin.StorageLimbs;
    };

    std::visit(lambda, m_LastUsedRefOrbit);

    // Each selectable algorithm and the MAX sentinel have a tuple entry.
    static_assert(std::tuple_size_v<RenderAlgorithmsTupleT> ==
                  static_cast<size_t>(RenderAlgorithmEnum::MAX) + 1);
}

namespace {

// Scratch mappings must never be named after a user's interchange file.
// The sequence also disambiguates two live Fractal instances in this process.
std::wstring
InterchangeScratch()
{
    static std::atomic<uint64_t> sequence{};
    return L"FractalShark-IM-" + std::to_wstring(FractalShark::Platform::CurrentProcessId()) + L"-" +
           std::to_wstring(sequence.fetch_add(1)) + L".tmp";
}

template <typename IterType, class T>
void
SaveExactReference(const Fractal &fractal,
                   const PerturbationResults<IterType, T, PerturbExtras::Disable> &results,
                   bool paired,
                   size_t generation,
                   const std::wstring &filename)
{
    if (!results.HasExactSource() || !results.HasOrbit() || results.GetCountOrbitEntries() < 2)
        throw FractalSharkSeriousException(
            "Exact save requires an original raw or lossless orbit. Recalculate the reference first.");
    const auto error = fractal.GetCompressionErrorExp(Fractal::CompressionError::Low);
    const auto limit = fractal.GetNumIterationsRT();
    ExactImagina::Metadata info{results.GetHiX(),
                                results.GetHiY(),
                                fractal.GetMinX(),
                                fractal.GetMinY(),
                                fractal.GetMaxX(),
                                fractal.GetMaxY(),
                                Imagina::HRReal{results.GetMaxRadius()},
                                fractal.GetPrecision(),
                                limit,
                                results.GetMaxIterations() - 1,
                                results.GetPeriodMaybeZero(),
                                sizeof(IterType) == 8,
                                paired};
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] Saving exact " << (results.IsHDR ? "HDR " : "")
        << (paired                                  ? "2x32 (binary64 source)"
            : OrbitStorage::Blocks::SingleSource<T> ? "float"
                                                    : "double")
        << ", " << sizeof(IterType) * 8 << "-bit counters, " << results.GetCountOrbitEntries()
        << " samples, generation " << results.GetGenerationNumber()
        << ". Building binary64 Imagina preview with max compression, error exponent " << error;

    // The location is small and variable in length. Stage just this record
    // so the standard offsets are known before hashing the first byte.
    std::ostringstream location(std::ios::binary | std::ios::out);
    location.write(reinterpret_cast<const char *>(&info.Radius), sizeof(info.Radius));
    location.write(reinterpret_cast<const char *>(&info.ReferenceLimit), sizeof(info.ReferenceLimit));
    results.SaveOrbitLocation(location);
    if (!location)
        throw FractalSharkSeriousException("Could not encode Imagina location");
    const Imagina::IMFileHeader header{Imagina::IMMagicNumber,
                                       ExactImagina::Marker,
                                       sizeof(Imagina::IMFileHeader),
                                       sizeof(Imagina::IMFileHeader) + location.view().size()};
    const Imagina::ReferenceHeader reference{results.IsHDR};

    // Preserve the existing stream verbatim. A raw reference needs only a
    // forward pass into a temporary file-backed dictionary, never a second
    // uncompressed orbit. The runtime upload policy is local to the reader.
    const auto *packed = results.GetBlocks();
    std::unique_ptr<OrbitStorage::Blocks::Orbit> temporary;
    if (!packed) {
        temporary = std::make_unique<OrbitStorage::Blocks::Orbit>(
            OrbitStorage::Options{
                OrbitStorage::Mode::LosslessFixedBitmap, OrbitStorage::Dictionary::Automatic, 64},
            results.IsHDR,
            OrbitStorage::Blocks::SingleSource<T>,
            info.X,
            info.Y,
            AddPointOptions::EnableWithoutSave,
            InterchangeScratch());
        OrbitStorage::Reader<IterType, T, PerturbExtras::Disable> reader{results};
        for (IterType i = 0; i < results.GetCountOrbitEntries(); ++i) {
            T x{}, y{};
            results.GetComplex(reader, i, x, y);
            temporary->Append(OrbitStorage::Blocks::Sample::Capture(x, y));
        }
        temporary->Seal();
        packed = temporary.get();
    }
    const auto &view = packed->GetView();
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] " << (temporary ? "Packed raw samples" : "Reusing packed samples") << " with "
        << OrbitStorage::Describe(view.Settings.Method).Name << ", block " << view.Settings.BlockSize
        << ", " << view.PhysicalCount << " physical samples, " << view.Bytes() << " bytes.";
    const auto save = SaveFileTransaction::Write(
        filename, SaveOverwritePolicy::ReplaceExisting, [&](std::ostream &file) {
            ExactImagina::Write(file, info, view, [&](std::ostream &out) {
                out.write(reinterpret_cast<const char *>(&header), sizeof(header));
                out.write(location.view().data(), static_cast<std::streamsize>(location.view().size()));
                out.write(reinterpret_cast<const char *>(&reference), sizeof(reference));
                const auto waypoints =
                    results.WriteImaginaPreview(out, error, generation, InterchangeScratch());
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "[Imagina] Wrote " << waypoints
                    << " preview waypoints. Appending exact recovery block and CRC-64 footer.";
            });
        });
    if (!save.Succeeded())
        throw FractalSharkSeriousException(save.Diagnostic);
}

} // namespace

void
RefOrbitCalc::SaveOrbit(CompressToDisk desiredCompression, std::wstring filename) const
{
    std::lock_guard lk(m_PerturbationMutex);
    const auto start = std::chrono::steady_clock::now();
    const bool exact = desiredCompression == CompressToDisk::ExactImagina;
    const bool imagina = exact || desiredCompression == CompressToDisk::MaxCompressionImagina;
    if (imagina)
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << (exact ? L"[Imagina] Save with exact orbit: " : L"[Imagina] Ordinary save: ") << filename;
    if (exact && IsCustomFormula(m_Fractal.GetRenderAlgorithm().Algorithm))
        throw FractalSharkSeriousException("Exact Imagina save requires a Mandelbrot reference");

    auto resultsSaver = [this, &filename](const auto &resultsToSave) {
        const auto compressedResults = resultsToSave->Compress(
            m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low), GetNextGenerationNumber());
        compressedResults->SaveOrbit(filename);
    };

    auto resultsSaverMax = [this, &filename](const auto &resultsToSave) {
        const auto compressedResults =
            resultsToSave->CompressMax(m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low),
                                       GetNextGenerationNumber(),
                                       false);
        compressedResults->SaveOrbit(filename);
    };

    bool lastOrbitNull = true;

    auto lambda = [this, &lastOrbitNull, resultsSaver, resultsSaverMax, desiredCompression, filename](
                      auto &&results) {
        if (results == nullptr) {
            return;
        }

        lastOrbitNull = false; // TODO we should use monostate properly

        using StrippedType = typename std::decay<decltype(results)>::type;
        using StrippedType2 = typename std::remove_pointer<StrippedType>::type;
        constexpr auto PExtras = StrippedType2::LocalPExtras;
        using IterType = decltype(Introspection::Extract(*results))::IterType_;

        if (desiredCompression == CompressToDisk::Disable) {
            results->SaveOrbit(filename);
        } else if (desiredCompression == CompressToDisk::SimpleCompression) {
            if constexpr (PExtras != PerturbExtras::Bad &&
                          !Introspection::IsDblFlt<std::remove_cvref_t<decltype(*results)>>()) {

                if constexpr (PExtras == PerturbExtras::Disable) {
                    resultsSaver(results);
                } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                    // Already compressed
                    results->SaveOrbit(filename);
                } else {
                    throw FractalSharkSeriousException("Currently unsupported type 1");
                }
            } else {
                throw FractalSharkSeriousException("Currently unsupported type 3");
            }
        } else if (desiredCompression == CompressToDisk::MaxCompression) {
            if constexpr (PExtras != PerturbExtras::Bad &&
                          !Introspection::IsDblFlt<std::remove_cvref_t<decltype(*results)>>()) {

                resultsSaverMax(results);
            } else if constexpr (PExtras != PerturbExtras::Bad) {
                if constexpr (StrippedType2::IsHDR) {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, HDRFloat<double>, false, PExtras>();

                    resultsSaverMax(relatedResults);
                } else {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, double, false, PExtras>();

                    resultsSaverMax(relatedResults);
                }
            } else {
                throw FractalSharkSeriousException("Currently unsupported type 1");
            }
        } else if (desiredCompression == CompressToDisk::ExactImagina) {
            if constexpr (StrippedType2::CanStoreBlocks) {
                const bool paired = UsesPairedOrbit(m_Fractal.GetRenderAlgorithm().Algorithm) &&
                                    !OrbitStorage::Blocks::SingleSource<typename StrippedType2::Type>;
                SaveExactReference(m_Fractal, *results, paired, GetNextGenerationNumber(), filename);
            } else if constexpr (StrippedType2::Is2X32 && PExtras == PerturbExtras::Disable) {
                // A numerically nearby double orbit cannot stand in for the
                // original generation used to split this particular pair.
                using Source = std::conditional_t<StrippedType2::IsHDR, HDRFloat<double>, double>;
                const auto source = results->GetConversionSourceGeneration();
                for (size_t i = 0; i < m_C.size(); ++i) {
                    const auto *entry = GetEltConst<IterType, Source, PerturbExtras::Disable>(i);
                    if (entry && source && entry->GetGenerationNumber() == source) {
                        SaveExactReference(m_Fractal, *entry, true, GetNextGenerationNumber(), filename);
                        return;
                    }
                }
                throw FractalSharkSeriousException(
                    "Exact save needs the original binary64 reference for this 2x32 orbit.");
            } else {
                throw FractalSharkSeriousException(
                    "Exact save cannot recover discarded RC samples. Use ordinary Save or render with "
                    "raw or lossless storage.");
            }
        } else if (desiredCompression == CompressToDisk::MaxCompressionImagina) {
            if constexpr (!Introspection::IsDblFlt<std::remove_cvref_t<decltype(*results)>>() &&
                          PExtras != PerturbExtras::Bad) {

                SaveOrbitResults(*results, filename);
            } else if constexpr (PExtras != PerturbExtras::Bad) {
                if constexpr (StrippedType2::IsHDR) {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, HDRFloat<double>, false, PExtras>();
                    if (!relatedResults)
                        throw FractalSharkSeriousException(
                            "Imagina save requires the HDR double source.");
                    SaveOrbitResults(*relatedResults, filename);
                } else {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, double, false, PExtras>();
                    if (!relatedResults)
                        throw FractalSharkSeriousException("Imagina save requires the double source.");
                    SaveOrbitResults(*relatedResults, filename);
                }
            } else {
                throw FractalSharkSeriousException("Currently unsupported type 2");
            }
        } else {
            throw FractalSharkSeriousException("Unknown CompressToDisk");
        }
    };

    // Check if m_LastUsedRefOrbit holds anything
    std::visit(lambda, m_LastUsedRefOrbit);

    if (lastOrbitNull) {
        if (exact)
            throw FractalSharkSeriousException("No reference available for exact Imagina save.");
        FractalShark::Log::Write("[Imagina] Saving location only.", __FILE__, __LINE__);
        SaveOrbitResults(filename);
    }
    if (imagina)
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] Save complete in "
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                     start)
                   .count()
            << " ms.";
}

void
RefOrbitCalc::DiffOrbit(CompressToDisk compression,
                        std::wstring outFile,
                        std::wstring filename1,
                        std::wstring filename2) const
{

    const auto results1 = LoadOrbitConst(compression, filename1, std::nullopt, nullptr);
    const auto results2 = LoadOrbitConst(compression, filename2, std::nullopt, nullptr);

    auto lambda = [&](const auto &results1, const auto &results2) {
        using decl1 = decltype(*results1);
        using decl2 = decltype(*results2);
        if constexpr (std::is_same_v<decl1, decl2> && !Introspection::IsDblFlt<decl1>() &&
                      !Introspection::IsDblFlt<decl2>()) {
            if (!results1 || !results2) {
                FractalShark::Log::Write(
                    "Cannot compare a location without an orbit", __FILE__, __LINE__);
                return;
            }
            results1->DiffOrbit(*results2, outFile);
        } else {
            FractalShark::Log::Write("Error diffing orbits: Different types", __FILE__, __LINE__);
        }
    };

    try {
        std::visit(lambda, results1, results2);
    } catch (const std::exception &e) {
        const auto outstr = std::string("Error diffing orbits: ") + e.what();
        FractalShark::Log::LogLine(__FILE__, __LINE__) << outstr;
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
RefOrbitCalc::SaveOrbitResults(const PerturbationResults<IterType, T, PExtras> &results,
                               std::wstring imagFilename) const
{

    std::ofstream file(FractalShark::Platform::ToFsPath(imagFilename), std::ios::binary);
    if (!file.is_open()) {
        throw FractalSharkSeriousException("Failed to open file for writing");
    }

    // Note: the flush() calls are just for debugging and the IO performance is
    // irrelevant on this path so it's fine to leave them in.

    Imagina::IMFileHeader fileHeader;
    using ResultsSubType = typename std::remove_reference<decltype(results)>::type::SubType;
    if (std::is_same_v<ResultsSubType, float>) {
        fileHeader.Magic = Imagina::SharksMagicNumber;
    } else if (std::is_same_v<ResultsSubType, double>) {
        fileHeader.Magic = Imagina::IMMagicNumber;
    } else {
        throw FractalSharkSeriousException("Invalid SubType");
    }

    fileHeader.Reserved = 0;
    fileHeader.LocationOffset = sizeof(fileHeader);
    fileHeader.ReferenceOffset = 0;
    file.write(reinterpret_cast<const char *>(&fileHeader), sizeof(fileHeader));
    file.flush();

    const uint64_t locationOffset = file.tellp();

    {
        Imagina::HRReal halfH{};
        const auto radius = results.GetMaxRadius();
        halfH = Imagina::HRReal{radius};
        file.write(reinterpret_cast<const char *>(&halfH), sizeof(Imagina::HRReal));
        file.flush();
    }

    {
        const uint64_t iterationLimit = results.GetMaxIterations() - 1;
        file.write((const char *)&iterationLimit, sizeof(iterationLimit));
        file.flush();
    }

    results.SaveOrbitLocation(file);

    const uint64_t referenceOffset = file.tellp();
    auto compressedResults =
        results.CompressMax(m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low),
                            GetNextGenerationNumber(),
                            false);

    static_assert(std::is_trivially_copyable_v<Imagina::ReferenceHeader>, "");
    // static_assert(std::is_trivially_copyable_v<ReferenceTrivialContent>, "");
    //  static_assert(std::is_trivially_copyable_v<LAReferenceTrivialContent>, "");

    {
        Imagina::ReferenceHeader referenceHeader;
        referenceHeader.ExtendedRange = results.IsHDR;
        file.write(reinterpret_cast<const char *>(&referenceHeader), sizeof(referenceHeader));
    }

    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] Ordinary " << (results.IsHDR ? "HDR " : "")
        << (std::is_same_v<ResultsSubType, float> ? "FractalShark float" : "binary64") << ", "
        << results.GetCountOrbitEntries() << " samples, " << compressedResults->GetCompressedOrbitSize()
        << " lossy max waypoints.";
    compressedResults->SaveOrbitBin(file);

    file.seekp(0);
    fileHeader.ReferenceOffset = referenceOffset;
    fileHeader.LocationOffset = locationOffset;

    file.write(reinterpret_cast<const char *>(&fileHeader), sizeof(fileHeader));
    file.close();
    if (!file)
        throw FractalSharkSeriousException("Failed to write Imagina reference");
}

void
RefOrbitCalc::SaveOrbitResults(std::wstring imagFilename) const
{
    // A location can be saved before the first reference is available, even at HDR zooms.

    std::ofstream file(FractalShark::Platform::ToFsPath(imagFilename), std::ios::binary);
    if (!file.is_open()) {
        throw FractalSharkSeriousException("Failed to open file for writing");
    }

    Imagina::IMFileHeader fileHeader{};
    fileHeader.Magic = Imagina::IMMagicNumber;
    fileHeader.Reserved = 0;
    fileHeader.LocationOffset = sizeof(fileHeader);
    fileHeader.ReferenceOffset = 0;
    file.write(reinterpret_cast<const char *>(&fileHeader), sizeof(fileHeader));

    HighPrecision orbitX, orbitY;

    {
        const auto minX = m_Fractal.GetMinX();
        const auto maxX = m_Fractal.GetMaxX();
        const auto minY = m_Fractal.GetMinY();
        const auto maxY = m_Fractal.GetMaxY();

        PointZoomBBConverter zoomConverter{
            minX, minY, maxX, maxY, PointZoomBBConverter::TestMode::Enabled};

        // Preserve the exponent until the file's extended-range conversion. A double
        // intermediate would write a zero radius for a deep location such as View 11.
        const Imagina::HRReal halfH{(maxY - minY) / HighPrecision{2}};
        orbitX = zoomConverter.GetPtX();
        orbitY = zoomConverter.GetPtY();

        file.write(reinterpret_cast<const char *>(&halfH), sizeof(Imagina::HRReal));
        file.flush();
    }

    {
        const uint64_t iterationLimit = m_Fractal.GetNumIterations<IterTypeFull>();
        file.write((const char *)&iterationLimit, sizeof(iterationLimit));
        file.flush();
    }

    orbitX.SaveToStream(file);
    orbitY.SaveToStream(file);

    file.close();
    if (!file)
        throw FractalSharkSeriousException("Failed to write Imagina location");
}

namespace {

// Same-format publication is a word copy, including noncanonical HDR zeros.
// Conversion is requested only by "current renderer". Apply the exponent
// before narrowing to a fixed-range scalar to avoid premature underflow.
template <class T>
T
ConvertRecoveredValue(double value, int32_t exponent, bool extended, bool single)
{
    constexpr bool hdr = std::is_same_v<T, HDRFloat<float>> || std::is_same_v<T, HDRFloat<double>>;
    if constexpr (!hdr) {
        if (extended)
            return static_cast<T>(std::ldexp(value, exponent));
    }
    const auto mantissa = [&]() {
        if constexpr (OrbitStorage::Blocks::SingleSource<T>)
            return single ? OrbitStorage::Blocks::RestoreSingle(value) : static_cast<float>(value);
        else
            return value;
    }();
    T result{};
    if constexpr (hdr) {
        if (!extended) {
            result = T{mantissa};
            HdrReduce(result);
            return result;
        }
    }
    OrbitStorage::Blocks::Publish(mantissa, exponent, result);
    return result;
}

template <typename IterType, class T, PerturbExtras Extras>
std::unique_ptr<PerturbationResults<IterType, T, Extras>>
RecoverReference(ExactImagina::Recovery &recovery,
                 size_t generation,
                 const OrbitStorage::Options &options,
                 int32_t error)
{
    using Results = PerturbationResults<IterType, T, Extras>;
    const auto &info = recovery.Info;
    const auto &view = recovery.Packed->GetView();
    if (view.Count - 1 > Fractal::GetMaxIterations<IterType>())
        throw FractalSharkSeriousException(
            "The reference is too long for the current counter width. Load with saved precision.");
    const auto limit = static_cast<IterType>(
        std::min<uint64_t>(info.ReferenceLimit, Fractal::GetMaxIterations<IterType>()));
    const bool sameWords =
        view.Single == OrbitStorage::Blocks::SingleSource<T> && view.Extended == Results::IsHDR;
    auto results = std::make_unique<Results>(AddPointOptions::EnableWithoutSave, generation);
    constexpr bool rc = Extras == PerturbExtras::SimpleCompression;
    const bool packed = OrbitStorage::IsPacked(options.Method);
    const bool adopt = !rc && packed && sameWords && view.Settings == options;
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] " << (sameWords ? "Keeping " : "Converting samples to ")
        << (Results::IsHDR ? "HDR " : "") << (OrbitStorage::Blocks::SingleSource<T> ? "float" : "double")
        << ", " << sizeof(IterType) * 8 << "-bit counters. "
        << (rc       ? "Expanding samples in order into lossy RC waypoints."
            : adopt  ? "Adopting the packed reference directly."
            : packed ? "Repacking into the selected lossless codec."
                     : "Expanding the complete raw reference.");
    if constexpr (Results::CanStoreBlocks) {
        if (!packed) {
            constexpr uint64_t stride = sizeof(GPUReferenceIter<T, Extras>);
            if (view.Count > static_cast<uint64_t>(INT64_MAX) / stride)
                throw FractalSharkSeriousException("The raw reference exceeds the addressable size.");
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "[Imagina] Requested raw sample array: " << view.Count * stride << " bytes.";
        }
        if (packed && !adopt) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "[Imagina] Repacking with " << OrbitStorage::Describe(options.Method).Name
                << ", block " << options.BlockSize;
            results->EnableBlocks(options, info.X, info.Y);
        }
    }
    const auto radius = ConvertRecoveredValue<T>(
        info.Radius.getMantissa(), static_cast<int32_t>(info.Radius.getExp()), true, false);
    // Raw output has a known final length. Size its file once, including
    // z0, so a second sample never triggers a 256 MiB vector growth. RC
    // has an unknown waypoint count. A packed import needs at most z0.
    constexpr size_t initialWaypoints = 4096;
    const size_t reserve = rc ? std::min<size_t>(initialWaypoints, view.Count) : packed ? 1 : view.Count;
    results->InitResults(
        RefOrbitCalc::ReuseMode::DontSaveForReuse, info.X, info.Y, radius, limit, reserve);
    results->SetPeriodMaybeZero(static_cast<IterType>(info.Period));
    if (!sameWords)
        results->MarkApproximate();

    // InitResults has installed z0. The extension reader has already checked
    // its word representation. A direct adoption transfers ownership of the
    // entire mapping, otherwise one cursor supplies all subsequent samples.
    if constexpr (Results::CanStoreBlocks) {
        if (adopt)
            results->AdoptImportedOrbit(std::move(recovery.Packed));
    }
    if (!adopt) {
        OrbitStorage::Builder builder{*results, error};
        OrbitStorage::Blocks::Cursor cursor{};
        for (IterType i = 1; i < view.Count; ++i) {
            const auto sample = recovery.Packed->Read(cursor, i);
            builder.Append(ConvertRecoveredValue<T>(sample.X, sample.Ex, view.Extended, view.Single),
                           ConvertRecoveredValue<T>(sample.Y, sample.Ey, view.Extended, view.Single));
        }
    }
    if constexpr (rc)
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] RC error exponent " << error << ", " << results->GetCompressedOrbitSize()
            << " runtime waypoints. Original sample bits are no longer recoverable from RC.";
    results->template CompleteResults<RefOrbitCalc::ReuseMode::DontSaveForReuse>(nullptr);
    return results;
}

} // namespace

// Both load commands use the same decoder. Choosing the source precision
// and storage happens before this point and cannot alter the file parser.
template <typename IterType, class T>
RefOrbitCalc::AwesomeVariantUniquePtr
RefOrbitCalc::DecodeOrbit(OrbitParameterPack &params, OrbitStorage::Options options) const
{
    if (params.m_OrbitType != OrbitParameterPack::IncludedOrbit::OrbitIncluded)
        return {};
    const auto error = m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low);
    return OrbitStorage::VisitLayout(
        options.Method, [&]<PerturbExtras Layout>() -> AwesomeVariantUniquePtr {
            if (params.Exact)
                return RecoverReference<IterType, T, Layout>(
                    *params.Exact, GetNextGenerationNumber(), options, error);

            // Imagina max correction can revisit earlier samples. It retains
            // its temporary mapping until correction is finished. Packing this
            // approximation cannot restore the original source provenance.
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "[Imagina] Correcting the approximate orbit before storing it as "
                << OrbitStorage::Describe(options.Method).Name << " with " << sizeof(IterType) * 8
                << "-bit counters.";
            auto input =
                std::make_unique<PerturbationResults<IterType, T, PerturbExtras::MaxCompression>>(
                    AddPointOptions::EnableWithoutSave, GetNextGenerationNumber());
            input->LoadOrbitBin(std::move(params.orbitX),
                                std::move(params.orbitY),
                                params.GetSaturatedIterationCount<IterType>(),
                                params.halfH,
                                *params.file);
            auto decoded = input->template DecompressMax<Layout>(error, GetNextGenerationNumber());
            decoded->MarkApproximate();
            if constexpr (Layout == PerturbExtras::Disable) {
                if (OrbitStorage::IsPacked(options.Method))
                    decoded->PackImportedOrbit(options);
            }
            return decoded;
        });
}

const PerturbationResultsBase *
RefOrbitCalc::LoadOrbit(ImaginaSettings imaginaSettings,
                        CompressToDisk compression,
                        RenderAlgorithm renderAlg,
                        std::wstring imagFilename,
                        RecommendedSettings *recommendedSettings)
{
    std::lock_guard lk(m_PerturbationMutex);

    const auto start = std::chrono::steady_clock::now();
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << (imaginaSettings == ImaginaSettings::UseSaved ? L"[Imagina] Load with saved precision: "
                                                         : L"[Imagina] Load for current renderer: ")
        << imagFilename;
    auto lambda = [&](auto &ptr) -> const PerturbationResultsBase * {
        const auto *retval = ptr.get();
        // Location-only files have no orbit to publish. Do not insert a null
        // reference into the cache traversed by subsequent render requests.
        if (retval == nullptr) {
            m_PreferredImport = 0;
            ResetLastUsedOrbit();
            return nullptr;
        }
        // Publish only after decoding, conversion and allocation have all succeeded.
        m_C.push_back(std::move(ptr));
        if (recommendedSettings)
            recommendedSettings->Storage = retval->GetOrbitStorage();
        if (GetReferencePrecisionOverride() == 0) {
            m_PreferredImport = retval->GetGenerationNumber();
            m_LastUsedRefOrbit = retval;
        } else {
            // The restored view stays usable but the imported orbit lacks manual precision provenance.
            FractalShark::Log::Write(
                "[Imagina] Manual reference precision requires recalculation.", __FILE__, __LINE__);
            m_PreferredImport = 0;
            ResetLastUsedOrbit();
        }
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] Loaded generation " << retval->GetGenerationNumber() << " with "
            << retval->GetCountOrbitEntries() << " samples as "
            << OrbitStorage::Describe(retval->GetOrbitStorage().Method).Name << " in "
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                     start)
                   .count()
            << " ms.";
        return retval;
    };

    if (imaginaSettings == ImaginaSettings::UseSaved) {
        auto decoded =
            LoadOrbitConst(compression, imagFilename, m_Fractal.GetOrbitStorage(), recommendedSettings);
        return std::visit(lambda, decoded);
    }

    RecommendedSettings localSettings{};
    auto &settings = recommendedSettings ? *recommendedSettings : localSettings;
    OrbitParameterPack params{};
    LoadOrbitConstInternal(params, compression, imagFilename, &settings);
    if (renderAlg.Algorithm == RenderAlgorithmEnum::AUTO) {
        const auto &view = settings.GetPointZoomBBConverter();
        renderAlg = GetRenderAlgorithmTupleEntry(
            Fractal::ResolveAutoRenderAlgorithm(view.GetZoomFactor(), !m_Fractal.GpuBypassed()));
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] Auto resolved the loaded view to " << renderAlg.AlgorithmStr << ".";
    }
    const auto options = SupportsOrbitStorage(renderAlg.Algorithm) ? m_Fractal.GetOrbitStorage()
                                                                   : OrbitStorage::Options{};
    const auto decode = [&]<class T>() -> AwesomeVariantUniquePtr {
        if (m_Fractal.GetIterType() == IterTypeEnum::Bits64)
            return DecodeOrbit<uint64_t, T>(params, options);
        return DecodeOrbit<uint32_t, T>(params, options);
    };
    AwesomeVariantUniquePtr decoded;
    if (SupportsOrbitStorage(renderAlg.Algorithm)) {
        IterateRenderAlgs([&](auto index) {
            constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
            if constexpr (SupportsOrbitStorage(candidate.Algorithm)) {
                if (candidate.Algorithm == renderAlg.Algorithm)
                    decoded =
                        decode.template operator()<typename decltype(candidate)::OriginatingType>();
            }
        });
    } else {
        // A direct renderer has no per-pixel reader. Retain the ordinary
        // HDR double import for inspection and subsequent renderer changes.
        decoded = decode.template operator()<HDRFloat<double>>();
    }
    return std::visit(lambda, decoded);
}

RefOrbitCalc::AwesomeVariantUniquePtr
RefOrbitCalc::LoadOrbitConst(CompressToDisk compression,
                             std::wstring imagFilename,
                             std::optional<OrbitStorage::Options> request,
                             RecommendedSettings *recommendedSettings) const
{

    // DiffOrbit also needs the saved iteration width, even though it does not return a
    // renderer recommendation. Decode the file once and use the same metadata in both paths.
    RecommendedSettings localSettings{};
    auto &settings = recommendedSettings ? *recommendedSettings : localSettings;
    OrbitParameterPack params{};
    LoadOrbitConstInternal(params, compression, imagFilename, &settings);

    const auto load = [&]<RenderAlgorithmEnum Algorithm>() -> AwesomeVariantUniquePtr {
        const bool paired = params.Exact && params.Exact->Info.Paired;
        settings.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(
            paired ? (params.extendedRange ? RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3
                                           : RenderAlgorithmEnum::Gpu2x32PerturbedLAv3)
                   : Algorithm));
        if (params.m_OrbitType != OrbitParameterPack::IncludedOrbit::OrbitIncluded)
            return {};

        // Saved precision must preserve every recovered bit. A lossy
        // runtime selection yields to the file's own method and block size.
        // Explicit raw or packed requests keep their selected representation.
        // A file comparison has no renderer request. Keep an exact file's
        // blocks and read an ordinary file at its corrected precision. RC
        // recompression could otherwise compare two different waypoint lists.
        auto options = request.value_or(OrbitStorage::Options{});
        if (params.Exact && (!request || !OrbitStorage::IsExact(options.Method))) {
            options = params.Exact->Packed->GetOptions();
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "[Imagina] Saved precision selects " << OrbitStorage::Describe(options.Method).Name
                << ", block " << options.BlockSize << ", to keep all recovered samples exact.";
        }
        using T = typename RenderAlgorithmCompileTime<Algorithm>::MainType;
        if (settings.GetIterType() == IterTypeEnum::Bits64)
            return DecodeOrbit<uint64_t, T>(params, options);
        return DecodeOrbit<uint32_t, T>(params, options);
    };

    // LoadOrbitConstInternal has validated both supported file signatures.
    const bool isDouble = params.Exact ? !params.Exact->Packed->GetView().Single
                                       : params.fileHeader.Magic == Imagina::IMMagicNumber;
    if (params.extendedRange) {
        if (isDouble)
            return load.operator()<RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3>();
        return load.operator()<RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3>();
    }
    if (isDouble)
        return load.operator()<RenderAlgorithmEnum::Gpu1x64PerturbedLAv3>();
    return load.operator()<RenderAlgorithmEnum::Gpu1x32PerturbedLAv3>();
}

void
RefOrbitCalc::LoadOrbitConstInternal(OrbitParameterPack &params,
                                     CompressToDisk compression,
                                     std::wstring imagFilename,
                                     RecommendedSettings *recommendedSettings) const
{

    if (compression != CompressToDisk::MaxCompressionImagina) {
        throw FractalSharkSeriousException("Invalid compression type");
    }

    constexpr bool singleStepHelper = false;

    // Read the ReferenceHeader to determine the type
    auto file = std::make_unique<std::ifstream>(FractalShark::Platform::ToFsPath(imagFilename),
                                                std::ios::binary);
    if (!file->is_open()) {
        throw FractalSharkSeriousException("Failed to open file for reading");
    }

    // Read the header to determine the type
    Imagina::IMFileHeader fileHeader{};
    file->read(reinterpret_cast<char *>(&fileHeader), sizeof(fileHeader));

    if (!*file ||
        (fileHeader.Magic != Imagina::IMMagicNumber && fileHeader.Magic != Imagina::SharksMagicNumber)) {
        throw FractalSharkSeriousException("Invalid file format");
    }

    params.Exact = ExactImagina::TryRead(
        *file, fileHeader, m_Fractal.GetOrbitStorage().Upload, InterchangeScratch());
    if (params.Exact) {
        const auto &info = params.Exact->Info;
        const auto &view = params.Exact->Packed->GetView();
        params.fileHeader = fileHeader;
        params.extendedRange = view.Extended;
        params.iterationLimit = info.Limit;
        params.m_OrbitType = OrbitParameterPack::IncludedOrbit::OrbitIncluded;
        if (recommendedSettings) {
            *recommendedSettings = RecommendedSettings{
                info.Precision, info.MinX, info.MinY, info.MaxX, info.MaxY, {}, info.Limit};
            recommendedSettings->OverrideIterType(info.WideCounters ? IterTypeEnum::Bits64
                                                                    : IterTypeEnum::Bits32);
        }
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] CRC-64 verified. Read exact " << (view.Extended ? "HDR " : "")
            << (info.Paired   ? "2x32 (binary64 source)"
                : view.Single ? "float"
                              : "double")
            << ", " << (info.WideCounters ? 64 : 32) << "-bit counters, " << view.Count << " samples, "
            << view.Bytes() << " packed bytes, " << OrbitStorage::Describe(view.Settings.Method).Name
            << ", block " << view.Settings.BlockSize << ". Skipped Imagina max decompression.";
        return;
    }

    // Seek to the location offset to read precision information
    file->seekg(fileHeader.LocationOffset);
    Imagina::HRReal halfH{};
    file->read(reinterpret_cast<char *>(&halfH), sizeof(Imagina::HRReal));
    // Older location-only files may contain a zero after underflow. Reject invalid
    // radii before using the exponent for MPIR precision or taking the reciprocal.
    if (!*file || !std::isfinite(halfH.getMantissa()) || halfH.getMantissa() <= 0 ||
        halfH.getExp() == std::numeric_limits<int64_t>::min()) {
        throw FractalSharkSeriousException("Invalid saved orbit radius");
    }

    // Validate the original 64-bit limit before a narrower renderer can
    // saturate it. An included reference also needs a slot for the seed z=0.
    uint64_t iterationLimit{};
    file->read(reinterpret_cast<char *>(&iterationLimit), sizeof(iterationLimit));
    if (!*file) {
        throw FractalSharkSeriousException("Missing saved iteration limit");
    }
    if (fileHeader.ReferenceOffset && iterationLimit == std::numeric_limits<uint64_t>::max()) {
        throw FractalSharkSeriousException("The saved iteration limit leaves no room for z=0");
    }

    // Based on the precision of halfH, determine the type
    uint64_t precision = -std::min(static_cast<int64_t>(0), static_cast<int64_t>(halfH.getExp())) +
                         AuthoritativeMinExtraPrecisionInBits;
    HighPrecision::defaultPrecisionInBits(precision);

    // Convert to zoom factor
    HighPrecision zoomFactor{};
    halfH.GetHighPrecision(zoomFactor);
    zoomFactor = HighPrecision{2} / zoomFactor;
    std::string zoomFactorStr = zoomFactor.str();

    HighPrecision orbitX{precision, *file};
    std::string orbitXStr = orbitX.str();

    HighPrecision orbitY{precision, *file};
    std::string orbitYStr = orbitY.str();

    if constexpr (singleStepHelper) {
        std::string orbitXStr2 = orbitX.str();
        std::string orbitYStr2 = orbitY.str();
    }

    RecommendedSettings settingsOut{precision, orbitX, orbitY, zoomFactor, {}, iterationLimit};

    bool extendedRange = false;
    OrbitParameterPack::IncludedOrbit includedOrbit = OrbitParameterPack::IncludedOrbit::NoOrbit;

    if (fileHeader.ReferenceOffset) {
        includedOrbit = OrbitParameterPack::IncludedOrbit::OrbitIncluded;
        file->seekg(fileHeader.ReferenceOffset);

        {
            Imagina::ReferenceHeader referenceHeader;
            file->read(reinterpret_cast<char *>(&referenceHeader), sizeof(referenceHeader));

            extendedRange = referenceHeader.ExtendedRange;
        }
    } else {
        // In this case, no orbit was saved, only the location.
        // Let's look at zoomFactor to figure out if we should use HDRFloat or not.
        // This is the same cut-off as used in Fractal::GetRenderAlgorithm
        if (zoomFactor < HighPrecision{1e34}) {
            extendedRange = false;
        } else {
            extendedRange = true;
        }
    }

    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] Conventional " << (extendedRange ? "HDR " : "")
        << (fileHeader.Magic == Imagina::IMMagicNumber ? "double" : "FractalShark float")
        << ", iteration limit " << iterationLimit
        << (fileHeader.ReferenceOffset ? ". Expanding lossy max-compressed reference."
                                       : ". Location only.");
    params = OrbitParameterPack(std::move(fileHeader),
                                std::move(orbitX),
                                std::move(orbitY),
                                iterationLimit,
                                halfH,
                                extendedRange,
                                includedOrbit,
                                std::move(file));

    if (recommendedSettings != nullptr) {
        *recommendedSettings = settingsOut;
    }
}

void
RefOrbitCalc::CollectPerturbationOverlay(const PointZoomBBConverter &view,
                                         size_t width,
                                         size_t height,
                                         IterTypeFull numIterations,
                                         FractalShark::RenderOverlaySnapshot &overlay) const
{
    std::lock_guard lock(m_PerturbationMutex);
    // Visit the same stored scalar/compression variants as the former GL draw loop.
    // Use the frame's view and iteration limit, not potentially newer live state.
    for (const auto &stored : m_C) {
        std::visit(
            [&](const auto &result) {
                if (!result || result->GetHiX() < view.GetMinX() || result->GetHiX() > view.GetMaxX() ||
                    result->GetHiY() < view.GetMinY() || result->GetHiY() > view.GetMaxY()) {
                    return;
                }
                if (result->GetMaxIterations() <= result->GetCountOrbitEntries() &&
                    result->GetMaxIterations() < numIterations) {
                    return;
                }
                const int screenX =
                    Convert<HighPrecision, int>(view.XFromCalcToScreen(result->GetHiX(), width));
                // Reference markers historically use height - y; feature lines use height - 1 - y.
                const int screenY =
                    static_cast<int>(height) -
                    Convert<HighPrecision, int>(view.YFromCalcToScreen(result->GetHiY(), height));
                overlay.ReferencePoints.push_back({screenX, screenY});
            },
            stored);
    }
}

template <RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::InitAllocatorsIfNeeded(std::unique_ptr<MPIRBoundedAllocator> &boundedAllocator,
                                     std::unique_ptr<MPIRBumpAllocator> &bumpAllocator)
{

    if constexpr (Reuse != RefOrbitCalc::ReuseMode::SaveForReuse1 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse2 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse3 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse4) {

        boundedAllocator = std::make_unique<MPIRBoundedAllocator>();
        boundedAllocator->InitScopedAllocators();
    } else {
        bumpAllocator = std::make_unique<MPIRBumpAllocator>();
        bumpAllocator->InitScopedAllocators();
    }
}

void
RefOrbitCalc::PushbackResults(auto results)
{
    using StrippedType = typename std::decay<decltype(results)>::type;
    // decayedT is a unique_ptr<PerturbationResults<IterType, T, PExtras>>
    // Figure out what IterType, T, and PExtras are
    using StrippedType2 = typename StrippedType::element_type;
    constexpr auto PExtras = StrippedType2::LocalPExtras;
    using IterType = decltype(Introspection::Extract(*results))::IterType_;
    using T = decltype(Introspection::Extract(*results))::Float_;

    OptimizeMemory<IterType, T, PExtras>();
    m_C.push_back(std::move(results));
}

} // namespace FractalShark

#include "RefOrbitCalcTemplates.h"

namespace FractalShark {

bool
RefOrbitCalc::ProjectOrbit(FractalShark::ReferenceOrbitView &image) const
{
    if (!image.Width || !image.Height || image.Width > SIZE_MAX / image.Height)
        return false;

    const auto &view = image.View;
    const auto sx = Convert<HighPrecision, double>(view.GetMaxX() - view.GetMinX());
    const auto sy = Convert<HighPrecision, double>(view.GetMaxY() - view.GetMinY());
    if (!(sx > 0 && sy > 0))
        return false;
    FractalShark::OrbitDensity density(image.Width,
                                       image.Height,
                                       Convert<HighPrecision, double>(view.GetMinX()),
                                       Convert<HighPrecision, double>(view.GetMaxY()),
                                       sx,
                                       sy);
    // The lock protects the owning variant for the duration of the scan. In
    // particular a later cache lookup must never silently change the parameter.
    bool found = false;
    {
        std::lock_guard lock(m_PerturbationMutex);
        for (const auto &stored : m_C) {
            found = std::visit(
                [&](const auto &result) {
                    if (!result || result->GetGenerationNumber() != image.Generation)
                        return false;
                    using Results = typename std::decay_t<decltype(result)>::element_type;
                    constexpr auto extras = Results::LocalPExtras;
                    if (const auto *encoded = result->GetBlocks()) {
                        density.AddOrbitBlocks(*encoded, 0);
                        return encoded->Count() != 0;
                    }
                    const auto *data = result->GetOrbitData();
                    if (!data)
                        return false;
                    if constexpr (extras != PerturbExtras::SimpleCompression &&
                                  extras != PerturbExtras::MaxCompression) {
                        const auto size = result->GetCompressedOrUncompressedOrbitSize();
                        density.AddSamples(std::span{data, static_cast<size_t>(size)});
                        return size != 0;
                    } else {
                        // Keep the history in absolute waypoint order. After a
                        // max-compression rebase ordinary entries are differences.
                        bool relative = false;
                        bool any = false;
                        const auto size = result->GetCompressedOrbitSize();
                        for (size_t i = 0; i < size; ++i) {
                            const auto &sample = data[i];
                            if (sample.u.f.CompressionIndex >= result->GetCountOrbitEntries())
                                continue;
                            if constexpr (extras == PerturbExtras::MaxCompression) {
                                if (sample.u.f.Rebase)
                                    relative = true;
                                else if (relative)
                                    continue;
                            }
                            density.AddSample(sample);
                            any = true;
                        }
                        return any;
                    }
                },
                stored);
            if (found)
                break;
        }
    }
    if (found)
        density.Colorize(image.Colors);
    return found;
}

} // namespace FractalShark
