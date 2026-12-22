#include "stdafx.h"
#include "OrbitProgress.h"
#include "ReferenceOrbitView.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "Fractal.h"
#include "PerturbationResults.h"
#include "RefOrbitCalc.h"
#include "RefOrbitKaratsuba.h"
#include "RefOrbitPrecision.h"
#include "RefOrbitPublication.h"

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
#include "ScopedMpir.h"

#include "ColumnSession.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFloat.h"
#include "KernelInvoke.h"

#include <algorithm>
#include <array>
#include <atomic>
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
constexpr uint64_t AutoGpuPrecisionBits = HpShark::Columns::Policy::AutoMinimumBits;
constexpr uint64_t AutoGpuWithMt9Bits = 448 * GpuReferenceLimbBits;
constexpr uint64_t AutoGpuMaximumPrecisionBits =
    static_cast<uint64_t>(MaxSupportedLimbCount) * GpuReferenceLimbBits;

bool
IsObsoleteNativeOrbitCache(const std::filesystem::path &metadata)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(metadata, error))) {
        return false;
    }

    // The directory can contain unrelated .met files. Match the retired
    // version and the typed native header before treating a file as a cache.
    std::ifstream input(metadata, std::ios::binary);
    std::string version, iterationType, scalarType, extras, firstField;
    size_t orbitSize{};
    // Only known writers qualify for cleanup. Unknown versions may belong
    // to a newer renderer and must be left intact.
    constexpr std::array<std::string_view, 5> retiredVersions{
        "0.46", "0.545", "0.546", "0.547", "0.548"};
    if (!(input >> version) || std::ranges::find(retiredVersions, version) == retiredVersions.end() ||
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
    const std::array paths{sibling(GrowableVectorTypes::GPUReferenceIter),
                           sibling(GrowableVectorTypes::LAInfoDeep),
                           sibling(GrowableVectorTypes::LAStageInfo),
                           metadata};

    for (const auto &path : paths) {
        std::error_code error;
        const auto status = std::filesystem::symlink_status(path, error);
        if (status.type() != std::filesystem::file_type::not_found &&
            (error || !std::filesystem::is_regular_file(status))) {
            FractalSharkLog::LogLine(__FILE__, __LINE__)
                << L"Cannot remove obsolete native reference cache entry: "
                << Environment::FromFsPath(path);
            return;
        }
    }

    // Keep the metadata as the version marker until all companions are gone.
    // A locked file leaves the entry eligible for cleanup on the next load.
    for (const auto &path : paths) {
        std::error_code error;
        std::filesystem::remove(path, error);
        if (error) {
            FractalSharkLog::LogLine(__FILE__, __LINE__)
                << L"Cannot remove obsolete native reference cache entry: "
                << Environment::FromFsPath(path);
            return;
        }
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
        m_Progress->Batch(
            std::span{results.GetOrbitData(), results.GetCompressedOrUncompressedOrbitSize()},
            m_Backend,
            limbs,
            completed,
            m_Limit,
            completed >= m_Limit,
            now);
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
FindCachedReference(Calculator &cache, size_t count, Eligible eligible)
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
        // Authoritative reuse applies its own offset/precision tests.
        // Render references favor depth, then the most recent insertion.
        if constexpr (!Authoritative) {
            if (selected && candidate->GetHiZoomFactor() < selected->GetHiZoomFactor())
                continue;
        }
        if (cache.template IsPerturbationResultUsefulHere<IterType, T, Authoritative, extras>(i))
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
PublishWorkerResult(ThreadPtrs<Job> *mailbox, Job *job)
{
    for (;;) {
        // A failed CAS updates expected. Each retry must still require an empty slot.
        Job *expected = nullptr;
        if (mailbox->Out.compare_exchange_weak(
                expected, job, std::memory_order_release, std::memory_order_relaxed)) {
            return;
        }
        _mm_pause();
    }
}

#define ENABLE_PREFETCH(ARG0, ARG1) _mm_prefetch(ARG0, ARG1)
// #define ENABLE_PREFETCH(ARG0, ARG1)

#define CheckStartCriteria                                                                              \
    while (true) {                                                                                      \
        _mm_pause();                                                                                    \
        expected = ThreadMemory->In.load(std::memory_order_relaxed);                                    \
        if (expected == nullptr) {                                                                      \
            continue;                                                                                   \
        }                                                                                               \
        if (ThreadMemory->In.compare_exchange_weak(                                                     \
                expected, nullptr, std::memory_order_acquire, std::memory_order_relaxed)) {             \
            break;                                                                                      \
        }                                                                                               \
    }                                                                                                   \
    if (expected == (void *)0x1) {                                                                      \
        break;                                                                                          \
    }                                                                                                   \
    ENABLE_PREFETCH((const char *)expected, _MM_HINT_T0);                                               \
    ok = expected;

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

    m_NumCpuCores = Environment::LogicalProcessorCount();
    m_HyperthreadingEnabled = Environment::IsHyperthreadingEnabled();
}

bool
RefOrbitCalc::RequiresReuse() const
{
    switch (GetPerturbationAlg()) {
        case PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed:
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1:
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2:
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3:
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4:
            return true;
        default:
            return false;
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
RefOrbitCalc::OptimizeMemory()
{
    const size_t evictionThreshold = m_CommitLimitInBytes / 2;

    if (evictionThreshold == 0) {
        return;
    }

    auto commitCharge = Environment::ProcessCommitChargeBytes();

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

    commitCharge = Environment::ProcessCommitChargeBytes();
    if (commitCharge > evictionThreshold) {
        // PushbackResults already owns the non-recursive cache lock.
        // The cache currently clears every resolution in a single pass.
        ClearPerturbationResultsLocked();
    }

    commitCharge = Environment::ProcessCommitChargeBytes();
    if (commitCharge > evictionThreshold) {
        FractalSharkLog::LogLine(__FILE__, __LINE__)
            << L"Watch the memory use... this is just a warning";
        assert(false);
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetLast()
{
    return GetElt<IterType, T, PExtras>(m_C.size() - 1);
}

template <typename IterType, class T, PerturbExtras PExtras>
const PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetLastConst() const
{
    return GetEltConst<IterType, T, PExtras>(m_C.size() - 1);
}

// External orbit-inspection callers need emitted definitions in optimized builds;
// internal uses alone can be entirely inlined and leave these specializations unexported.
template PerturbationResults<uint64_t, float, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, float, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, double, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, double, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<double>, PerturbExtras::Disable>();
template PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> *RefOrbitCalc::
    GetLast<uint64_t, HDRFloat<float>, PerturbExtras::Disable>();
// Replay inspection uses the compressed variant of each supported CPU sample type.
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
    if (!m_HasPerturbationGuess) {
        m_PerturbationGuessCalcX = (ptz.GetMaxX() + ptz.GetMinX()) / HighPrecision(2);
        m_PerturbationGuessCalcY = (ptz.GetMaxY() + ptz.GetMinY()) / HighPrecision(2);
        m_HasPerturbationGuess = true;
    }

    if (GetPerturbationAlg() == PerturbationAlg::ST) {
        AddPerturbationReferencePointST<IterType,
                                        T,
                                        SubType,
                                        false,
                                        BenchmarkState,
                                        PExtras,
                                        ReuseMode::DontSaveForReuse>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MT) {
        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         false,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::DontSaveForReuse>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::STPeriodicity) {
        AddPerturbationReferencePointST<IterType,
                                        T,
                                        SubType,
                                        true,
                                        BenchmarkState,
                                        PExtras,
                                        ReuseMode::DontSaveForReuse>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3) {
        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::DontSaveForReuse>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity9Karatsuba) {
        AddPerturbationReferencePointMT9Karatsuba<IterType, T, SubType, BenchmarkState, PExtras, false>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision) {
        AddPerturbationReferencePointMT9Karatsuba<IterType, T, SubType, BenchmarkState, PExtras, true>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed) {
        // TODO: we're hardcoding SaveForReuse3 here.  This is the single-threaded case.
        // Single threaded only supports one option, so we're hardcoding it here.
        AddPerturbationReferencePointST<IterType,
                                        T,
                                        SubType,
                                        true,
                                        BenchmarkState,
                                        PExtras,
                                        ReuseMode::SaveForReuse3>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);

        // If you want to test, use single threaded for both high-precision and
        // medium precision orbit calculations.
        // AddPerturbationReferencePointST<IterType, T, SubType, true, BenchmarkState, PExtras,
        // ReuseMode::SaveForReuse3>(
        //    m_PerturbationGuessCalcX,
        //    m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1) {

        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::SaveForReuse1>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2) {
        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::SaveForReuse2>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3) {
        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::SaveForReuse3>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4) {
        AddPerturbationReferencePointMT3<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::SaveForReuse4>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (GetPerturbationAlg() == PerturbationAlg::MTPeriodicity5) {
        AddPerturbationReferencePointMT5<IterType,
                                         T,
                                         SubType,
                                         true,
                                         BenchmarkState,
                                         PExtras,
                                         ReuseMode::DontSaveForReuse>(
            ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
    } else if (IsGpuReference(GetPerturbationAlg())) {
        if constexpr (std::is_same_v<T, HDRFloat<float>>) {
            AddPerturbationReferencePointGPU<IterType,
                                             HDRFloat<float>,
                                             true,
                                             BenchmarkState,
                                             PerturbExtras::Disable,
                                             ReuseMode::DontSaveForReuse>(
                ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
        } else if constexpr (std::is_same_v<T, HDRFloat<double>>) {
            AddPerturbationReferencePointGPU<IterType,
                                             HDRFloat<double>,
                                             true,
                                             BenchmarkState,
                                             PerturbExtras::Disable,
                                             ReuseMode::DontSaveForReuse>(
                ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
        } else if constexpr (std::is_same_v<T, HDRFloat<CudaDblflt<dblflt>>>) {
            AddPerturbationReferencePointGPU<IterType,
                                             HDRFloat<CudaDblflt<dblflt>>,
                                             true,
                                             BenchmarkState,
                                             PerturbExtras::Disable,
                                             ReuseMode::DontSaveForReuse>(
                ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
        } else {
            throw FractalSharkSeriousException(
                "GPU perturbation algorithm supports HDRFloat<float>, HDRFloat<double>, and "
                "HDRFloat<CudaDblflt<dblflt>>. Pick a different combination for other types.");
        }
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
RefOrbitCalc::InitResults(PerturbationResultsType &results,
                          const PointZoomBBConverter &ptz,
                          const HighPrecision &initX,
                          const HighPrecision &initY)
{

    results.InitResults(Reuse,
                        initX,
                        initY,
                        ptz.GetMinX(),
                        ptz.GetMinY(),
                        ptz.GetMaxX(),
                        ptz.GetMaxY(),
                        m_Fractal.GetNumIterations<IterType>(),
                        m_GuessReserveSize);
    // Keep the original generator separate from the lookup key. Changing
    // a setting or converting a cached orbit must never rename the producer.
    const auto requestedBits = GetReferencePrecisionOverride();
    const auto backend = GetPerturbationAlg();
    const auto generator =
        backend == PerturbationAlg::MTPeriodicity5 ? PerturbationAlg::MTPeriodicity3 : backend;
    results.SetReferencePrecisionKey({requestedBits, backend, generator, results.GetGenerationNumber()});
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::AddPerturbationReferencePointST(const PointZoomBBConverter &ptz,
                                              HighPrecision cx,
                                              HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::OrbitProgressBackend::CpuST,
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *results = GetLast<IterType, T, PExtras>();

    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(*results, ptz, cx, cy);

    const auto referenceBits = CpuReferencePrecisionBits(*results, Reuse);

    std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
    std::unique_ptr<MPIRBumpAllocator> bumpAllocator;

    InitAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);

    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                  Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

        results->InitReused();
    }

    {
        mpf_t cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf;
        InitCpuReferenceOperands(referenceBits, cxMpf, cyMpf, zx, zy, zx2, tempMpf, temp2Mpf);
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

            cxExponent = static_cast<int32_t>(mpf_get_2exp_d(&cxMantissa, cxMpf));
            cyExponent = static_cast<int32_t>(mpf_get_2exp_d(&cyMantissa, cyMpf));

            cxCast = T{cxExponent, static_cast<SubType>(cxMantissa)};
            cyCast = T{cyExponent, static_cast<SubType>(cyMantissa)};
        }

        static const T HighOne = T{1.0};
        static const T HighTwo = T{2.0};
        static const T TwoFiftySix = T(256);

        RefOrbitCompressor<IterType, T, PExtras> compressor{
            *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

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

            if constexpr (PExtras == PerturbExtras::Disable) {
                results->AddUncompressedIteration({x.Published, y.Published});
            } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                compressor.MaybeAddCompressedIteration({x.Published, y.Published, i + 1});
            } else if constexpr (PExtras == PerturbExtras::Bad) {
                results->AddUncompressedIteration({x.Published, y.Published, false});
            }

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

        results->template CompleteResults<Reuse>(bumpAllocator->GetAllocated(1));
        m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();

        mpf_clear(cxMpf);
        mpf_clear(cyMpf);
        mpf_clear(zx);
        mpf_clear(zy);

        mpf_clear(zx2);
        mpf_clear(tempMpf);
        mpf_clear(temp2Mpf);
    } // End of scope for allocators.

    ShutdownAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);
}

void
RefOrbitCalc::GetEstimatedPrecision(uint64_t authoritativePrecisionInBits,
                                    int64_t &deltaPrecision,
                                    int64_t &extraPrecision) const
{

    const auto newPrecision = PrecisionCalculator::GetPrecision(m_Fractal.GetMinX(),
                                                                m_Fractal.GetMinY(),
                                                                m_Fractal.GetMaxX(),
                                                                m_Fractal.GetMaxY(),
                                                                RequiresReuse());
    deltaPrecision =
        static_cast<int64_t>(newPrecision) - static_cast<int64_t>(authoritativePrecisionInBits);
    extraPrecision = static_cast<int64_t>(ReferenceReusePaddingBits);
}

template <typename IterType, class T>
bool
RefOrbitCalc::GetReuseResults(
    const HighPrecision &cx,
    const HighPrecision &cy,
    const PerturbationResults<IterType, T, PerturbExtras::Disable> &existingAuthoritativeResults,
    PerturbationResults<IterType, T, PerturbExtras::Disable> *&outResults)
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
        FractalSharkLog::LogLine(__FILE__, __LINE__)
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

    outResults = GetLast<IterType, T, PerturbExtras::Disable>();
    outResults->SetIntermediateCachedPrecision(deltaPrecision, extraPrecision);
    return true;
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          RefOrbitCalc::ReuseMode Reuse>
bool
RefOrbitCalc::AddPerturbationReferencePointSTReuse(const PointZoomBBConverter &ptz,
                                                   HighPrecision cx,
                                                   HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::OrbitProgressBackend::CpuST,
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PerturbExtras::Disable>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *existingResults =
        GetUsefulPerturbationResultsMutable<IterType, T, true, PerturbExtras::Disable>();

    // TODO Lame hack with < 5.
    if (existingResults == nullptr || existingResults->GetPeriodMaybeZero() < 5) {

        m_C.pop_back();
        return false;
    }

    PerturbationResults<IterType, T, PerturbExtras::Disable> *results = nullptr;
    bool reuse = GetReuseResults<IterType, T>(cx, cy, *existingResults, results);
    if (!reuse) {
        m_C.pop_back();
        return false;
    }

    MPIRPrecision prec(AuthoritativeReuseExtraPrecisionInBits);
    InitResults<IterType, T, decltype(*results), PerturbExtras::Disable, ReuseMode::DontSaveForReuse>(
        *results, ptz, cx, cy);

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

    IntermediateRuntimeDecompressor<IterType, T, PerturbExtras::Disable> intermediateCompressor{
        *existingResults};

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

        // results->AddUncompressedIteration({ tempZXLow, tempZYLow });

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
                    // results->AddUncompressedIteration({ reducedZx, reducedZy });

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

        if (HdrCompareToBothPositiveReducedGT(znSize, TwoFiftySix)) {
            break;
        }

        results->AddUncompressedIteration({FractalShark::ProjectOrbitSample<T>(zx).Published,
                                           FractalShark::ProjectOrbitSample<T>(zy).Published});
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
    m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();

    return true;
}

template <typename IterType,
          class T,
          class SubType,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          RefOrbitCalc::ReuseMode Reuse>
bool
RefOrbitCalc::AddPerturbationReferencePointMT3Reuse(const PointZoomBBConverter &ptz,
                                                    HighPrecision cx,
                                                    HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::OrbitProgressBackend::CpuMT3,
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PerturbExtras::Disable>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *existingResults =
        GetUsefulPerturbationResultsMutable<IterType, T, true, PerturbExtras::Disable>();

    // TODO Lame hack with < 5.
    if (existingResults == nullptr || existingResults->GetPeriodMaybeZero() < 5) {

        m_C.pop_back();
        return false;
    }

    PerturbationResults<IterType, T, PerturbExtras::Disable> *results = nullptr;
    bool reuse = GetReuseResults<IterType, T>(cx, cy, *existingResults, results);
    if (!reuse) {
        m_C.pop_back();
        return false;
    }

    MPIRPrecision prec(AuthoritativeReuseExtraPrecisionInBits);
    InitResults<IterType, T, decltype(*results), PerturbExtras::Disable, ReuseMode::DontSaveForReuse>(
        *results, ptz, cx, cy);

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

    auto *ThreadZxMemory =
        (ThreadPtrs<ThreadZxData> *)Environment::AlignedAlloc(sizeof(ThreadPtrs<ThreadZxData>), 64);
    if (ThreadZxMemory == nullptr) {
        throw FractalSharkSeriousException(
            "Memory allocation failure site: ThreadZxMemory (RefOrbitCalc ST)");
    }

    memset(ThreadZxMemory, 0, sizeof(*ThreadZxMemory));

    auto *ThreadZyMemory =
        (ThreadPtrs<ThreadZyData> *)Environment::AlignedAlloc(sizeof(ThreadPtrs<ThreadZyData>), 64);
    if (ThreadZyMemory == nullptr) {
        throw FractalSharkSeriousException(
            "Memory allocation failure site: ThreadZyMemory (RefOrbitCalc ST)");
    }

    memset(ThreadZyMemory, 0, sizeof(*ThreadZyMemory));

    constexpr bool floatOrDouble = std::is_same<T, double>::value || std::is_same<T, float>::value;

    auto ThreadSqZx = [&](ThreadPtrs<ThreadZxData> *ThreadMemory) {
        Environment::SetCurrentThreadName(L"AddPerturbationReferencePointMT3Reuse SqZxThread");

        mpf_t tempMpf;
        mpf_init(tempMpf);

        mpf_t temp2Mpf;
        mpf_init(temp2Mpf);

        IntermediateRuntimeDecompressor<IterType, T, PerturbExtras::Disable> intermediateDecompressor{
            *existingResults};

        IntermediateMaxRuntimeDecompressor<IterType, T, PerturbExtras::Disable>
            maxIntermediateDecompressor{*existingResults};

        const mpf_t *ReuseX{};
        const mpf_t *ReuseY{};

        for (;;) {
            ThreadZxData *expected = ThreadMemory->In.load();
            ThreadZxData *ok = nullptr;

            CheckStartCriteria;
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

            PublishWorkerResult(ThreadMemory, ok);
        }

        mpf_clear(tempMpf);
        mpf_clear(temp2Mpf);
    };

    auto ThreadSqZy = [&](ThreadPtrs<ThreadZyData> *ThreadMemory) {
        Environment::SetCurrentThreadName(L"AddPerturbationReferencePointMT3Reuse SqZyThread");

        mpf_t tempMpf;
        mpf_init(tempMpf);

        mpf_t temp2Mpf;
        mpf_init(temp2Mpf);

        IntermediateRuntimeDecompressor<IterType, T, PerturbExtras::Disable> intermediateDecompressor{
            *existingResults};

        IntermediateMaxRuntimeDecompressor<IterType, T, PerturbExtras::Disable>
            maxIntermediateDecompressor{*existingResults};

        const mpf_t *ReuseX{};
        const mpf_t *ReuseY{};

        for (;;) {
            ThreadZyData *expected = ThreadMemory->In.load();
            ThreadZyData *ok = nullptr;

            CheckStartCriteria;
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

            PublishWorkerResult(ThreadMemory, ok);
        }

        mpf_clear(tempMpf);
        mpf_clear(temp2Mpf);
    };

    auto *threadZxdata = (ThreadZxData *)Environment::AlignedAlloc(sizeof(ThreadZxData), 64);
    auto *threadZydata = (ThreadZyData *)Environment::AlignedAlloc(sizeof(ThreadZyData), 64);

    new (threadZxdata)(ThreadZxData){};
    new (threadZydata)(ThreadZyData){};

    std::unique_ptr<std::thread> tZx(DEBUG_NEW std::thread(ThreadSqZx, ThreadZxMemory));
    std::unique_ptr<std::thread> tZy(DEBUG_NEW std::thread(ThreadSqZy, ThreadZyMemory));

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
            results->AddUncompressedIteration({tempZXLow.Published, tempZYLow.Published});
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
                    // results->AddUncompressedIteration({ reducedZx, reducedZy });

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

    bool res1 = false, res2 = false;
    while (!res1) {
        expectedZx = nullptr;
        res1 = ThreadZxMemory->In.compare_exchange_strong(
            expectedZx, (ThreadZxData *)0x1, std::memory_order_release);
    }

    while (!res2) {
        expectedZy = nullptr;
        res2 = ThreadZyMemory->In.compare_exchange_strong(
            expectedZy, (ThreadZyData *)0x1, std::memory_order_release);
    }

    // results->x.erase(results->x.begin());
    // results->y.erase(results->y.begin());

    tZx->join();
    tZy->join();

    Environment::AlignedFree(ThreadZxMemory);
    Environment::AlignedFree(ThreadZyMemory);

    threadZxdata->~ThreadZxData();
    threadZydata->~ThreadZyData();

    Environment::AlignedFree(threadZxdata);
    Environment::AlignedFree(threadZydata);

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

    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);
    m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();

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
RefOrbitCalc::AddPerturbationReferencePointMT3(const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::OrbitProgressBackend::CpuMT3,
                              m_Fractal.GetNumIterations<IterType>()};
    auto newArray = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    PushbackResults(std::move(newArray));
    auto *results = GetLast<IterType, T, PExtras>();

    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(*results, ptz, cx, cy);

    const auto referenceBits = CpuReferencePrecisionBits(*results, Reuse);

    std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
    std::unique_ptr<MPIRBumpAllocator> bumpAllocator;

    InitAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);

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

            cxExponent = static_cast<int32_t>(mpf_get_2exp_d(&cxMantissa, cxMpf));
            cyExponent = static_cast<int32_t>(mpf_get_2exp_d(&cyMantissa, cyMpf));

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

        auto *ThreadZxMemory =
            (ThreadPtrs<ThreadZxData> *)Environment::AlignedAlloc(sizeof(ThreadPtrs<ThreadZxData>), 64);
        if (ThreadZxMemory == nullptr) {
            throw FractalSharkSeriousException(
                "Memory allocation failure site: ThreadZxMemory (RefOrbitCalc MT)");
        }

        memset(ThreadZxMemory, 0, sizeof(*ThreadZxMemory));

        auto *ThreadZyMemory =
            (ThreadPtrs<ThreadZyData> *)Environment::AlignedAlloc(sizeof(ThreadPtrs<ThreadZyData>), 64);
        if (ThreadZyMemory == nullptr) {
            throw FractalSharkSeriousException(
                "Memory allocation failure site: ThreadZyMemory (RefOrbitCalc MT)");
        }

        memset(ThreadZyMemory, 0, sizeof(*ThreadZyMemory));

        auto *ThreadReusedMemory = (ThreadPtrs<ThreadReusedData> *)Environment::AlignedAlloc(
            sizeof(ThreadPtrs<ThreadReusedData>), 64);
        if (ThreadReusedMemory == nullptr) {
            throw FractalSharkSeriousException(
                "Memory allocation failure site: ThreadReusedMemory (RefOrbitCalc MT)");
        }

        memset(ThreadReusedMemory, 0, sizeof(*ThreadReusedMemory));

        auto InitTls = [&]() {
            if constexpr (Reuse != RefOrbitCalc::ReuseMode::SaveForReuse1 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse2 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse3 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse4) {
                boundedAllocator->InitTls();
            } else {
                bumpAllocator->InitTls();
            }
        };

        auto ShutdownTls = [&]() {
            if constexpr (Reuse != RefOrbitCalc::ReuseMode::SaveForReuse1 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse2 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse3 &&
                          Reuse != RefOrbitCalc::ReuseMode::SaveForReuse4) {
                boundedAllocator->ShutdownTls();
            } else {
                bumpAllocator->ShutdownTls();
            }
        };

        auto ThreadSqZx = [&InitTls, &ShutdownTls](ThreadPtrs<ThreadZxData> *ThreadMemory) {
            Environment::SetCurrentThreadName(L"AddPerturbationReferencePointMT3 ThreadSqZx");

            InitTls();

            for (;;) {
                ThreadZxData *expected = ThreadMemory->In.load();
                ThreadZxData *ok = nullptr;

                CheckStartCriteria;
                // PrefetchHighPrec(ok->zx);

                // Copy both projections before squaring or handing the scratch back.
                ok->zxLow = FractalShark::ProjectPipelinedOrbitSample<T>(ok->zx);

                mpf_mul(ok->zxSq, ok->zx, ok->zx);

                PublishWorkerResult(ThreadMemory, ok);
            }

            ShutdownTls();
        };

        auto ThreadSqZy = [&InitTls, &ShutdownTls](ThreadPtrs<ThreadZyData> *ThreadMemory) {
            Environment::SetCurrentThreadName(L"AddPerturbationReferencePointMT3 ThreadSqZy");

            InitTls();

            for (;;) {
                ThreadZyData *expected = ThreadMemory->In.load();
                ThreadZyData *ok = nullptr;

                CheckStartCriteria;
                // PrefetchHighPrec(ok->zy);

                // Copy both projections before squaring or handing the scratch back.
                ok->zyLow = FractalShark::ProjectPipelinedOrbitSample<T>(ok->zy);

                mpf_mul(ok->zySq, ok->zy, ok->zy);

                PublishWorkerResult(ThreadMemory, ok);
            }

            ShutdownTls();
        };

        const int32_t IntermediateCompressionErrorExp =
            m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Intermediate);

        auto ThreadReused =
            [results,
             &bumpAllocator,
             &reusedAllocator,
             &InitTls,
             &ShutdownTls,
             IntermediateCompressionErrorExp](ThreadPtrs<ThreadReusedData> *ThreadMemory) {
                Environment::SetCurrentThreadName(L"AddPerturbationReferencePointMT3 ThreadReused");
                InitTls();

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

                    for (;;) {
                        ThreadReusedData *expected = ThreadMemory->In.load();
                        ThreadReusedData *ok = nullptr;

                        CheckStartCriteria;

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

                        PublishWorkerResult(ThreadMemory, ok);
                    }

                    if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {
                        maxIntermediateCompressor.CompleteResults();
                    }
                }

                auto allocatorIndex = bumpAllocator->GetAllocatorIndex();
                reusedAllocator = bumpAllocator->GetAllocated(allocatorIndex);

                ShutdownTls();
            };

        auto *threadZxdata = (ThreadZxData *)Environment::AlignedAlloc(sizeof(ThreadZxData), 64);
        auto *threadZydata = (ThreadZyData *)Environment::AlignedAlloc(sizeof(ThreadZyData), 64);
        auto *threadReuseddata =
            (ThreadReusedData *)Environment::AlignedAlloc(sizeof(ThreadReusedData), 64);

        new (threadZxdata) ThreadZxData{referenceBits};
        new (threadZydata) ThreadZyData{referenceBits};
        new (threadReuseddata) ThreadReusedData{referenceBits};

        std::unique_ptr<std::thread> tZx(DEBUG_NEW std::thread(ThreadSqZx, ThreadZxMemory));
        std::unique_ptr<std::thread> tZy(DEBUG_NEW std::thread(ThreadSqZy, ThreadZyMemory));

        std::unique_ptr<std::thread> tReuse;

        // Mode 2/3 we use another thread
        if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                      Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                      Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

            tReuse =
                std::unique_ptr<std::thread>(DEBUG_NEW std::thread(ThreadReused, ThreadReusedMemory));
        }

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

        RefOrbitCompressor<IterType, T, PExtras> compressor{
            *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};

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
                if constexpr (PExtras == PerturbExtras::Disable) {
                    results->AddUncompressedIteration({previousX.Published, previousY.Published});
                } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                    compressor.MaybeAddCompressedIteration(
                        {previousX.Published, previousY.Published, i});
                } else if constexpr (PExtras == PerturbExtras::Bad) {
                    results->AddUncompressedIteration({previousX.Published, previousY.Published, false});
                }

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

                // Note: not T.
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

        bool res1 = false, res2 = false, res3 = false;
        while (!res1) {
            expectedZx = nullptr;
            res1 = ThreadZxMemory->In.compare_exchange_strong(
                expectedZx, (ThreadZxData *)0x1, std::memory_order_release);
        }

        while (!res2) {
            expectedZy = nullptr;
            res2 = ThreadZyMemory->In.compare_exchange_strong(
                expectedZy, (ThreadZyData *)0x1, std::memory_order_release);
        }

        while (!res3) {
            expectedReused = nullptr;
            res3 = ThreadReusedMemory->In.compare_exchange_strong(
                expectedReused, (ThreadReusedData *)0x1, std::memory_order_release);
        }

        tZx->join();
        tZy->join();

        if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse2 ||
                      Reuse == RefOrbitCalc::ReuseMode::SaveForReuse3 ||
                      Reuse == RefOrbitCalc::ReuseMode::SaveForReuse4) {

            tReuse->join();
        }

        Environment::AlignedFree(ThreadZxMemory);
        Environment::AlignedFree(ThreadZyMemory);
        Environment::AlignedFree(ThreadReusedMemory);

        threadZxdata->~ThreadZxData();
        threadZydata->~ThreadZyData();
        threadReuseddata->~ThreadReusedData();

        Environment::AlignedFree(threadZxdata);
        Environment::AlignedFree(threadZydata);
        Environment::AlignedFree(threadReuseddata);

        if constexpr (Reuse == RefOrbitCalc::ReuseMode::SaveForReuse1) {
            // These authoritative entries were copied on this thread. Keep their backing
            // allocation alive with the orbit, just as the capture thread does in modes 2-4.
            reusedAllocator = bumpAllocator->GetAllocated(bumpAllocator->GetAllocatorIndex());
        }

        results->template CompleteResults<Reuse>(std::move(reusedAllocator));
        m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();

        mpf_clear(cxMpf);
        mpf_clear(cyMpf);
        mpf_clear(zx);
        mpf_clear(zy);
        mpf_clear(zx2);
        mpf_clear(tempMpf);
        mpf_clear(temp2Mpf);
        mpf_clear(zySqOrig);

    } // End of scope for boundedAllocator and bumpAllocator

    ShutdownAllocatorsIfNeeded<Reuse>(boundedAllocator, bumpAllocator);
}

namespace {

// Keeping the switch next to MT9 lets counters and their output compile out together.
constexpr bool EnableMT9DynamicPrecisionCounters = true;

// These must be shared by all MT9 template instantiations, rather than function
// statics that would split the totals by sample type, iteration width, or storage.
constinit std::atomic<uint64_t> MT9DynamicPrecisionSuccesses{0};
constinit std::atomic<uint64_t> MT9DynamicPrecisionFailures{0};

// This guard is declared before MPIR values so their destructors run before TLS shutdown.
class MT9CallerTls {
public:
    MT9CallerTls() { MPIRBoundedAllocator::InitTls(); }
    ~MT9CallerTls() { MPIRBoundedAllocator::ShutdownTls(); }
    MT9CallerTls(const MT9CallerTls &) = delete;
    MT9CallerTls &operator=(const MT9CallerTls &) = delete;
};

template <class T, class SubType>
T
ConvertMT9Coordinate(mpf_srcptr value)
{
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        return static_cast<T>(mpf_get_d(value));
    } else {
        double mantissa;
        const auto exponent = static_cast<int32_t>(mpf_get_2exp_d(&mantissa, value));
        return T{exponent, static_cast<SubType>(mantissa)};
    }
}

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
    FractalSharkLog::Write(message.str(), __FILE__, __LINE__);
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
RefOrbitCalc::AddPerturbationReferencePointMT9Karatsuba(const PointZoomBBConverter &ptz,
                                                        HighPrecision cx,
                                                        HighPrecision cy)
{
    CpuOrbitProgress progress{BenchmarkState == BenchmarkMode::Disable ? m_ProgressSink : nullptr,
                              FractalShark::OrbitProgressBackend::CpuMT9,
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
        *results, ptz, cx, cy);

    const auto requestedBits = results->GetReferencePrecisionKey().RequestedBits;
    const IterTypeFull iterationLimit = m_Fractal.GetNumIterations<IterType>();
    RefOrbitCompressor<IterType, T, PExtras> compressor{
        *results, m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low)};
    if (iterationLimit != 0) {
        MPIRBoundedAllocator boundedAllocator;
        boundedAllocator.InitScopedAllocators();
        MT9CallerTls callerTls;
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
        FractalShark::RefOrbitKaratsubaProductsT<DynamicPrecision> products(mpf_get_prec(zx.backend()));
        const T cxCast = ConvertMT9Coordinate<T, SubType>(cxMpf.backend());
        const T cyCast = ConvertMT9Coordinate<T, SubType>(cyMpf.backend());
        const T highOne{1.0};
        const T highTwo{2.0};
        // Match MT3: escape is tested against radius 16, and Bad uses float-normal range.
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
                if constexpr (PExtras == PerturbExtras::Disable) {
                    results->AddUncompressedIteration({previousX.Published, previousY.Published});
                } else if constexpr (PExtras == PerturbExtras::SimpleCompression) {
                    compressor.MaybeAddCompressedIteration(
                        {previousX.Published, previousY.Published, i});
                } else if constexpr (PExtras == PerturbExtras::Bad) {
                    results->AddUncompressedIteration({previousX.Published, previousY.Published, false});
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
    m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();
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
        FractalSharkLog::LogLine(__FILE__, __LINE__)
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
            FractalSharkLog::LogLine(__FILE__, __LINE__)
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
RefOrbitCalc::AddPerturbationReferencePointMT5(const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    FractalSharkLog::LogLine(__FILE__, __LINE__)
        << L"AddPerturbationReferencePointMT5 disabled, using MT3";
    AddPerturbationReferencePointMT3<IterType, T, SubType, Periodicity, BenchmarkState, PExtras, Reuse>(
        ptz, cx, cy);
}

template <typename IterType,
          class T,
          bool Periodicity,
          RefOrbitCalc::BenchmarkMode BenchmarkState,
          PerturbExtras PExtras,
          RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::AddPerturbationReferencePointGPU(const PointZoomBBConverter &ptz,
                                               HighPrecision cx,
                                               HighPrecision cy)
{
    std::optional<FractalShark::OrbitProgress> progress;
    if (m_ProgressSink)
        progress.emplace(*m_ProgressSink, std::chrono::steady_clock::now());

    auto results = std::make_unique<PerturbationResults<IterType, T, PExtras>>(
        m_RefOrbitOptions, GetNextGenerationNumber());
    InitResults<IterType, T, decltype(*results), PExtras, Reuse>(*results, ptz, cx, cy);

    const uint64_t numIters = m_Fractal.GetNumIterations<IterType>();
    const auto requestedBits = results->GetReferencePrecisionKey().RequestedBits;
    const auto precisionInBits =
        requestedBits == 0 ? HighPrecision::defaultPrecisionInBits() : requestedBits;
    const auto requestedPrecisionLimbs =
        (precisionInBits + GpuReferenceLimbBits - 1) / GpuReferenceLimbBits;

    // Auto may choose either engine before the first chunk. Forced
    // selections never change the arithmetic or truncate a wide request.
    const auto requested = GetRequestedPerturbationAlg();
    if (requested == PerturbationAlg::GpuDirect && requestedPrecisionLimbs > HpShark::Columns::MaxActive)
        throw FractalSharkSeriousException(
            "GPU Direct supports up to 4096 limbs. Select Auto or GPU NTT.");
    if (requestedPrecisionLimbs > MaxSupportedLimbCount)
        throw FractalSharkSeriousException("Reference precision exceeds the GPU storage limit.");
    HpShark::LaunchParams launchParams{0, 0};
    if (requested == PerturbationAlg::GPU)
        launchParams.Arithmetic = HpShark::Columns::Product::Transform;
    if (requested == PerturbationAlg::GpuDirect)
        launchParams.Arithmetic = HpShark::Columns::Product::Complete;

    auto runReference = [&]<class SharkFloatParams>() {
        uint64_t totalExecutedIters = 0;
        const uint32_t effectivePrecisionLimbs = GetReferenceEffectivePrecisionLimbs(
            requestedPrecisionLimbs, SharkFloatParams::GlobalNumUint32);

        HighPrecision cxCopy;
        HighPrecision cyCopy;
        if (requestedBits != 0) {
            const auto effectiveBits = effectivePrecisionLimbs * GpuReferenceLimbBits;
            cxCopy.precisionInBits(effectiveBits);
            cyCopy.precisionInBits(effectiveBits);
        }
        mpf_set(cxCopy.backend(), cx.backend());
        mpf_set(cyCopy.backend(), cy.backend());

        const auto publish = [&](auto &session, PerturbationAlg generator) {
            // A capacity check can choose NTT after the initial Direct quote.
            // Only the session that actually runs may identify the producer.
            auto origin = results->GetReferencePrecisionKey();
            origin.Generator = generator;
            origin.WorkingBits = uint64_t{effectivePrecisionLimbs} * GpuReferenceLimbBits;
            origin.ActiveLimbs = effectivePrecisionLimbs;
            origin.StorageLimbs = SharkFloatParams::GlobalNumUint32;
            results->SetReferencePrecisionKey(origin);
            auto &combo = session.GetResults();

            for (;;) {
                constexpr uint64_t maxOutputIters =
                    HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters;

                const uint64_t remaining =
                    numIters > totalExecutedIters ? numIters - totalExecutedIters : 0;
                if (remaining == 0) {
                    break;
                }

                const uint64_t itersToRun = remaining > maxOutputIters ? maxOutputIters : remaining;
                session.InvokeRenderChunk(itersToRun);
                totalExecutedIters += combo.OutputIterCount;

                for (uint64_t i = 0; i < combo.OutputIterCount; ++i) {
                    results->AddUncompressedIteration(combo.OutputIters[i]);
                }

                const bool terminal = combo.PeriodicityStatus == PeriodicityResult::PeriodFound ||
                                      combo.PeriodicityStatus == PeriodicityResult::Escaped ||
                                      combo.PeriodicityStatus == PeriodicityResult::Unknown ||
                                      totalExecutedIters >= numIters;
                if (progress) {
                    // The append above already owns the complete host prefix. No
                    // extra device reads or synchronization for either product.
                    progress->Batch(std::span{results->GetOrbitData(),
                                              results->GetCompressedOrUncompressedOrbitSize()},
                                    generator == PerturbationAlg::GpuDirect
                                        ? FractalShark::OrbitProgressBackend::Direct
                                        : FractalShark::OrbitProgressBackend::Ntt,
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

            if (combo.PeriodicityStatus == PeriodicityResult::PeriodFound) {
                results->SetPeriodMaybeZero(
                    static_cast<IterType>(results->GetCompressedOrUncompressedOrbitSize()));
            } else {
                results->SetPeriodMaybeZero(0);
            }

            m_GuessReserveSize = results->GetCompressedOrUncompressedOrbitSize();
        };
        if constexpr (SharkFloatParams::GlobalNumUint32 <= HpShark::Columns::MaxActive) {
            const auto plan = HpShark::Columns::Session<SharkFloatParams>::Select(
                effectivePrecisionLimbs, numIters, HpShark::OrbitTables::Fresh, launchParams.Arithmetic);
            if (plan.Blocks) {
                auto real = std::make_unique<HpSharkFloat<SharkFloatParams>>();
                auto imag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
                real->MpfToHpGpu(cxCopy.backend(), InjectNoiseInLowOrder::Disable);
                imag->MpfToHpGpu(cyCopy.backend(), InjectNoiseInLowOrder::Disable);
                HpShark::Columns::Session<SharkFloatParams> columns(
                    launchParams, results->GetMaxRadius(), *real, *imag, plan);
                publish(columns, PerturbationAlg::GpuDirect);
                return;
            }
        }
        HpShark::GpuOrbitSession<SharkFloatParams> session(launchParams,
                                                           results->GetMaxRadius(),
                                                           cxCopy.backend(),
                                                           cyCopy.backend(),
                                                           effectivePrecisionLimbs,
                                                           nullptr);
        publish(session, PerturbationAlg::GPU);
    };

    const uint32_t limbCount = RoundToSupportedLimbCount(requestedPrecisionLimbs);
    if constexpr (std::is_same_v<T, HDRFloat<double>>) {
        DispatchByLimbCount<SharkParamsDblFamily>(limbCount, runReference);
    } else if constexpr (std::is_same_v<T, HDRFloat<CudaDblflt<dblflt>>>) {
        DispatchByLimbCount<SharkParamsDbfFamily>(limbCount, runReference);
    } else {
        DispatchByLimbCount<SharkParamsBaseFamily>(limbCount, runReference);
    }

    results->template CompleteResults<ReuseMode::DontSaveForReuse>(nullptr);

    // A CUDA initialization or transfer failure must leave the cache untouched.
    PushbackResults(std::move(results));
}

template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
bool
RefOrbitCalc::IsPerturbationResultUsefulHere(size_t i) const
{
    const auto *results = GetEltConst<IterType, T, PExtras>(i);
    if (results == nullptr) {
        return false;
    }

    const auto requestedBits = GetReferencePrecisionOverride();
    if (requestedBits != 0) {
        const auto &key = results->GetReferencePrecisionKey();
        if (key.RequestedBits != requestedBits || key.Backend != GetPerturbationAlg()) {
            return false;
        }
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
    const RequestedHierarchy request{Ex, !std::is_same_v<T, ConvertTType>, m_Fractal.GetLAParameters()};
    const auto *resultsExisting = FindCachedReference<IterType, ConvertTType, false, PExtras>(
        *this, m_C.size(), [&](const auto &entry) { return request.Matches(entry); });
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
    constexpr auto PExtrasHackYay =
        (PExtras == PerturbExtras::SimpleCompression) ? PerturbExtras::Disable : PExtras;
    bool added = false;

    constexpr bool useV3 = Ex == Extras::IncludeLAv3;
    const RequestedHierarchy request{Ex, UsingDblflt, m_Fractal.GetLAParameters()};

    if (RequiresReuse()) {
        if (!m_HasPerturbationGuess) {
            m_PerturbationGuessCalcX = (ptz.GetMaxX() + ptz.GetMinX()) / HighPrecision{2};
            m_PerturbationGuessCalcY = (ptz.GetMaxY() + ptz.GetMinY()) / HighPrecision{2};
            m_HasPerturbationGuess = true;
        }

        PerturbationResults<IterType, T, PExtrasHackYay> *results =
            GetUsefulPerturbationResultsMutable<IterType, T, false, PExtrasHackYay>();
        if (results == nullptr) {
            switch (GetPerturbationAlg()) {
                case PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed:
                    added = AddPerturbationReferencePointSTReuse<IterType,
                                                                 T,
                                                                 SubType,
                                                                 true,
                                                                 BenchmarkMode::Disable,
                                                                 ReuseMode::SaveForReuse1>(
                        ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
                    break;
                case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1:
                    added = AddPerturbationReferencePointMT3Reuse<IterType,
                                                                  T,
                                                                  SubType,
                                                                  true,
                                                                  BenchmarkMode::Disable,
                                                                  ReuseMode::SaveForReuse1>(
                        ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
                    break;
                case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2:
                    added = AddPerturbationReferencePointMT3Reuse<IterType,
                                                                  T,
                                                                  SubType,
                                                                  true,
                                                                  BenchmarkMode::Disable,
                                                                  ReuseMode::SaveForReuse2>(
                        ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
                    break;
                case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3:
                    added = AddPerturbationReferencePointMT3Reuse<IterType,
                                                                  T,
                                                                  SubType,
                                                                  true,
                                                                  BenchmarkMode::Disable,
                                                                  ReuseMode::SaveForReuse3>(
                        ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
                    break;
                case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4:
                    added = AddPerturbationReferencePointMT3Reuse<IterType,
                                                                  T,
                                                                  SubType,
                                                                  true,
                                                                  BenchmarkMode::Disable,
                                                                  ReuseMode::SaveForReuse4>(
                        ptz, m_PerturbationGuessCalcX, m_PerturbationGuessCalcY);
                    break;
                default:
                    FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Some stupid bug #2343 :(";
                    assert(false);
                    break;
            }
        }
    }

    PerturbationResults<IterType, T, PExtras> *results =
        GetUsefulPerturbationResultsMutable<IterType, T, false, PExtras>();
    if constexpr (UsingDblflt) {
        // A self-contained converted hit needs neither its original double
        // table nor the original double orbit. Only a rebuild needs both.
        auto *ready = FindCachedReference<IterType, ConvertTType, false, PExtras>(
            *this, m_C.size(), [&](const auto &entry) { return request.Matches(entry); });
        if (ready && (!results || ready->GetHiZoomFactor() >= results->GetHiZoomFactor())) {
            m_LastUsedRefOrbit = ready;
            return ready;
        }
    }
    if (!results) {
        AddPerturbationReferencePoint<IterType, T, SubType, PExtras, BenchmarkMode::Disable>(ptz);
        added = true;

        results = GetLast<IterType, T, PExtras>();
        if constexpr (PExtras == PerturbExtras::SimpleCompression) {
            // The GPU reference backend produces an uncompressed orbit even for a
            // compressed request. Materialize the requested type before returning.
            if (IsGpuReference(GetPerturbationAlg())) {

                auto *plainResults = GetLast<IterType, T, PerturbExtras::Disable>();
                if (plainResults == nullptr) {
                    throw FractalSharkSeriousException(
                        "Reference generation produced no orbit for feature finding.");
                }
                auto compressedResults = plainResults->Compress(
                    m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low),
                    GetNextGenerationNumber());
                results = compressedResults.get();
                PushbackResults(std::move(compressedResults));
            }
        }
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
            table->GenerateApproximationData(*results, results->GetMaxRadius(), UsingDblflt);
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
            *this, m_C.size(), [&](const auto &entry) {
                return entry.GetConversionSourceGeneration() == results->GetGenerationNumber();
            });
        if (!resultsExisting) {
            saveSource();

            // Now generate the 2x32 results:
            auto results2(std::make_unique<PerturbationResults<IterType, ConvertTType, PExtras>>(
                optionsToUse, GetNextGenerationNumber()));
            results2->template CopyPerturbationResults<true>(*results);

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
                    converted->CopyLAReference(*results->GetLaReference());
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
RefOrbitCalc::GetUsefulPerturbationResultsMutable()
{
    return FindCachedReference<IterType, T, Authoritative, PExtras>(
        *this, m_C.size(), [](const auto &) { return true; });
}

template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
const PerturbationResults<IterType, T, PExtras> *
RefOrbitCalc::GetUsefulPerturbationResultsConst() const
{
    return FindCachedReference<IterType, T, Authoritative, PExtras>(
        *this, m_C.size(), [](const auto &) { return true; });
}

template <typename IterType,
          class SrcT,
          PerturbExtras SrcEnableBad,
          class DestT,
          PerturbExtras DestEnableBad>
PerturbationResults<IterType, DestT, DestEnableBad> *
RefOrbitCalc::CopyUsefulPerturbationResults(PerturbationResults<IterType, SrcT, SrcEnableBad> &src_array)
requires((SrcEnableBad == PerturbExtras::Bad && DestEnableBad == PerturbExtras::Bad) ||
         (SrcEnableBad == PerturbExtras::Disable && DestEnableBad == PerturbExtras::Disable))
{
    std::lock_guard lk(m_PerturbationMutex);

    if constexpr (std::is_same<SrcT, double>::value) {
        auto newarray = std::make_unique<PerturbationResults<IterType, float, DestEnableBad>>(
            m_RefOrbitOptions, GetNextGenerationNumber());
        m_C.push_back(std::move(newarray));
        auto *dest = GetLast<IterType, DestT, DestEnableBad>();
        dest->template CopyPerturbationResults<false>(src_array);
        return dest;
    } else if constexpr (std::is_same<SrcT, float>::value) {
        return nullptr;
    } else if constexpr (std::is_same<SrcT, HDRFloat<double>>::value) {
        auto newarray = std::make_unique<PerturbationResults<IterType, HDRFloat<float>, DestEnableBad>>(
            m_RefOrbitOptions, GetNextGenerationNumber());
        m_C.push_back(std::move(newarray));
        auto *dest = GetLast<IterType, DestT, DestEnableBad>();
        dest->template CopyPerturbationResults<false>(src_array);
        return dest;
    } else if constexpr (std::is_same<SrcT, HDRFloat<float>>::value) {
        auto newarray = std::make_unique<PerturbationResults<IterType, float, DestEnableBad>>(
            m_RefOrbitOptions, GetNextGenerationNumber());
        m_C.push_back(std::move(newarray));
        auto *dest = GetLast<IterType, DestT, DestEnableBad>();
        dest->template CopyPerturbationResults<false>(src_array);
        return dest;
    } else {
        return nullptr;
    }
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
            auto resultsCopy =
                elt->CopyPerturbationResults(AddPointOptions::EnableWithSave, GetNextGenerationNumber());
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
            FractalSharkLog::WriteException(
                "Skipping incomplete native reference metadata", exception, __FILE__, __LINE__);
        } catch (const std::out_of_range &exception) {
            FractalSharkLog::WriteException(
                "Skipping invalid native reference metadata", exception, __FILE__, __LINE__);
        } catch (const FractalSharkSeriousException &exception) {
            FractalSharkLog::WriteException(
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
        // Explicit fixed/dynamic choices must recalculate rather than reuse an orbit
        // from the previous backend, including one generated while Auto was selected.
        if (IsGpuReference(alg) || IsGpuReference(previous) ||
            alg == PerturbationAlg::MTPeriodicity9Karatsuba ||
            alg == PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision ||
            previous == PerturbationAlg::MTPeriodicity9Karatsuba ||
            previous == PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision) {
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

RefOrbitCalc::PerturbationAlg
RefOrbitCalc::ResolvePrecisionOverrideBackend(PerturbationAlg backend, uint64_t bits)
{
    if (bits != 0 && backend == PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision) {
        return PerturbationAlg::MTPeriodicity9Karatsuba;
    }
    if (backend == PerturbationAlg::GPU && bits > AutoGpuMaximumPrecisionBits) {
        return PerturbationAlg::MTPeriodicity3;
    }
    return backend;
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

RefOrbitCalc::PerturbationAlg
RefOrbitCalc::GetPerturbationAlg() const
{
    const auto requestedBits = GetReferencePrecisionOverride();
    const auto selection = GetRequestedPerturbationAlg();
    if (selection != PerturbationAlg::Auto) {
        return ResolvePrecisionOverrideBackend(selection, requestedBits);
    }

    // GetPrecision() asks RequiresReuse(), which resolves Auto again. Estimate
    // directly from the view without reuse padding to avoid recursion and an
    // eligibility threshold that changes with the selected backend.
    const auto precisionBits = Fractal::GetPrecision(m_Fractal.GetPtz(), false);
    const auto backend = ResolveAutoPerturbationAlg(
        precisionBits, !m_Fractal.GpuBypassed(), m_Fractal.GetRenderAlgorithm(), m_NumCpuCores);
    // Eligibility uses the unpadded view. Quote the arithmetic at the
    // same working width as the launch, including MPIR's limb rounding.
    if (backend == PerturbationAlg::GPU) {
        const auto bits = requestedBits ? requestedBits : HighPrecision::defaultPrecisionInBits();
        return ResolveGpuReferenceArithmetic(bits, m_Fractal.GetNumIterationsRT());
    }
    return ResolvePrecisionOverrideBackend(backend, requestedBits);
}

RefOrbitCalc::PerturbationAlg
RefOrbitCalc::ResolveGpuReferenceArithmetic(uint64_t workingBits, uint64_t iterations)
{
    if (workingBits > AutoGpuMaximumPrecisionBits)
        return PerturbationAlg::MTPeriodicity3;
    const auto limbs = (workingBits + GpuReferenceLimbBits - 1) / GpuReferenceLimbBits;
    if (limbs <= HpShark::Columns::MaxActive &&
        HpShark::Columns::Policy::Select(
            HpShark::ReferenceConsumer::Render,
            GetReferenceEffectivePrecisionLimbs(limbs, RoundToSupportedLimbCount(limbs)),
            iterations,
            HpShark::OrbitTables::Fresh) == HpShark::Columns::Product::Complete)
        return PerturbationAlg::GpuDirect;
    return PerturbationAlg::GPU;
}

RefOrbitCalc::PerturbationAlg
RefOrbitCalc::ResolveAutoPerturbationAlg(uint64_t precisionBits,
                                         bool gpuAvailable,
                                         const RenderAlgorithm &renderAlgorithm,
                                         size_t logicalProcessorCount)
{
    if (precisionBits < AutoMultithreadPrecisionBits) {
        return PerturbationAlg::STPeriodicity;
    }
    if (precisionBits < AutoReusePrecisionBits) {
        return PerturbationAlg::MTPeriodicity3;
    }
    if (precisionBits < AutoKaratsubaPrecisionBits) {
        return PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3;
    }
    // RoundToSupportedLimbCount saturates at the largest GPU bucket. Avoid silently
    // lowering requested precision when Auto exceeds that storage capacity.
    const bool mt9Available = logicalProcessorCount >= AutoKaratsubaMinimumLogicalProcessors;
    const uint64_t gpuMinimum = mt9Available ? AutoGpuWithMt9Bits : AutoGpuPrecisionBits;
    if (precisionBits >= gpuMinimum && precisionBits <= AutoGpuMaximumPrecisionBits && gpuAvailable &&
        AutoGpuReferenceCompatible[static_cast<size_t>(renderAlgorithm.Algorithm)]) {
        return PerturbationAlg::GPU;
    }

    // Unknown capacity also uses MT3 to avoid nine polling threads.
    if (!mt9Available) {
        return PerturbationAlg::MTPeriodicity3;
    }
    return PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision;
}

std::string
RefOrbitCalc::GetAutoPerturbationPolicyDescription()
{
    // The same constants drive selection and its CLI description. Hardware and
    // format eligibility are stated separately from these fixed precision ranges.
    std::ostringstream policy;
    policy << "                      <" << AutoMultithreadPrecisionBits << ": STPeriodicity; "
           << AutoMultithreadPrecisionBits << '-' << AutoReusePrecisionBits - 1 << ": MTPeriodicity3\n"
           << "                      " << AutoReusePrecisionBits << '-' << AutoKaratsubaPrecisionBits - 1
           << ": MTPeriodicity3PerturbMTHighMTMed3\n"
           << "                      >=" << AutoKaratsubaPrecisionBits
           << ": MTPeriodicity9KaratsubaDynamicPrecision with at least "
           << AutoKaratsubaMinimumLogicalProcessors << " logical processors; otherwise MTPeriodicity3\n"
           << "                    GPU priority starts at " << AutoGpuWithMt9Bits
           << " bits with MT9 available or " << AutoGpuPrecisionBits << " bits otherwise,\n"
           << "                    up to " << AutoGpuMaximumPrecisionBits << " bits inclusive.\n"
           << "                    GPU eligibility requires working CUDA and a compatible HDR format\n"
           << "                    GPU Direct through "
           << HpShark::Columns::Policy::Render.SustainedWords << " active 32-bit limbs. Up to "
           << HpShark::Columns::MaxActive << " limbs, Direct if\n"
           << "                    (limbs - " << HpShark::Columns::Policy::Render.SustainedWords
           << ") * iterations * " << HpShark::Columns::Policy::Render.ExtraWordNs << " < "
           << HpShark::Columns::Policy::SetupCreditNs << " ns. Otherwise GPU NTT.\n";
    return policy.str();
}

std::string
RefOrbitCalc::GetPerturbationAlgStr() const
{
    const auto backend = GetPerturbationAlg();
    for (const auto &item : FractalShark::PerturbationAlgorithms)
        if (item.Value == backend)
            return std::string(item.Name);
    return "Unknown";
}

const char *
RefOrbitCalc::DisplayName(PerturbationAlg algorithm)
{
    switch (algorithm) {
        case PerturbationAlg::Auto:
            return "Auto";
        case PerturbationAlg::ST:
            return "Single Thread (ST)";
        case PerturbationAlg::MT:
            return "Multi Thread (MT)";
        case PerturbationAlg::STPeriodicity:
            return "ST + Periodicity";
        case PerturbationAlg::MTPeriodicity3:
            return "MT3 + Periodicity";
        case PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed:
            return "MT3 + Periodicity + Perturb ST";
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1:
            return "MT3 + Periodicity + Perturb MT v1";
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2:
            return "MT3 + Periodicity + Perturb MT v2";
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3:
            return "MT3 + Periodicity + Perturb MT v3";
        case PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4:
            return "MT3 + Periodicity + Perturb MT v4";
        case PerturbationAlg::MTPeriodicity5:
            return "MT5 + Periodicity";
        case PerturbationAlg::MTPeriodicity9Karatsuba:
            return "MT9 + Periodicity + Karatsuba";
        case PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision:
            return "MT9 + Periodicity + Karatsuba + Dynamic Precision";
        case PerturbationAlg::GPU:
            return "GPU NTT";
        case PerturbationAlg::GpuDirect:
            return "GPU Direct Convolution";
        default:
            return "Unknown";
    }
}

void
RefOrbitCalc::GetSomeDetails(RefOrbitDetails &details) const
{
    std::lock_guard lk(m_PerturbationMutex);

    details = {};

    auto lambda = [&](auto &&arg) {
        if (arg == nullptr) {
            return;
        }

        uint64_t LAMilliseconds = 0;
        uint64_t LASize = 0;

        if (arg->GetLaReference() != nullptr) {
            LAMilliseconds = arg->GetLaReference()->GetBenchmarkLA().GetDeltaInMs();
            LASize = arg->GetLaReference()->GetLAs().GetSize();
        }

        int64_t deltaPrecisionCached = 0;
        int64_t extraPrecisionCached = 0;
        arg->GetIntermediatePrecision(deltaPrecisionCached, extraPrecisionCached);

        const auto &origin = arg->GetReferencePrecisionKey();
        const bool imported = origin.Generator == PerturbationAlg::Auto;
        const auto *generator = imported ? "Unknown (loaded orbit)" : DisplayName(origin.Generator);
        std::string algStr = generator;
        if (IsGpuReference(origin.Generator)) {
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
                   algStr,
                   arg->GetHiZoomFactor()};
        details.Generator = generator;
        details.Generation = arg->GetGenerationNumber();
        details.Imported = imported;
        details.Cached = !imported && origin.Generation <= m_GenerationBeforeLookup;
        details.WorkingBits = origin.WorkingBits;
        details.ReplayAnchorBits = origin.ReplayAnchorBits;
        details.ActiveLimbs = origin.ActiveLimbs;
        details.StorageLimbs = origin.StorageLimbs;
    };

    std::visit(lambda, m_LastUsedRefOrbit);

    static_assert(static_cast<int>(RenderAlgorithmEnum::MAX) == 73, "Fix me");
    static_assert(std::tuple_size<RenderAlgorithmsTupleT>() == 74, "Fix me");
}

void
RefOrbitCalc::SaveOrbit(CompressToDisk desiredCompression, std::wstring filename) const
{
    std::lock_guard lk(m_PerturbationMutex);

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
        } else if (desiredCompression == CompressToDisk::MaxCompressionImagina) {
            if constexpr (!Introspection::IsDblFlt<std::remove_cvref_t<decltype(*results)>>() &&
                          PExtras != PerturbExtras::Bad) {

                SaveOrbitResults(*results, filename);
            } else if constexpr (PExtras != PerturbExtras::Bad) {
                if constexpr (StrippedType2::IsHDR) {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, HDRFloat<double>, false, PExtras>();
                    SaveOrbitResults(*relatedResults, filename);
                } else {
                    const auto *relatedResults =
                        GetUsefulPerturbationResultsConst<IterType, double, false, PExtras>();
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
        // Save location only, no orbit.
        SaveOrbitResults(filename);
    }
}

void
RefOrbitCalc::DiffOrbit(CompressToDisk compression,
                        std::wstring outFile,
                        std::wstring filename1,
                        std::wstring filename2) const
{

    const auto results1 = LoadOrbitConst(compression, filename1, nullptr);
    const auto results2 = LoadOrbitConst(compression, filename2, nullptr);

    auto lambda = [&](const auto &results1, const auto &results2) {
        using decl1 = decltype(*results1);
        using decl2 = decltype(*results2);
        if constexpr (std::is_same_v<decl1, decl2> && !Introspection::IsDblFlt<decl1>() &&
                      !Introspection::IsDblFlt<decl2>()) {
            if (!results1 || !results2) {
                FractalSharkLog::Write("Cannot compare a location without an orbit", __FILE__, __LINE__);
                return;
            }
            results1->DiffOrbit(*results2, outFile);
        } else {
            FractalSharkLog::Write("Error diffing orbits: Different types", __FILE__, __LINE__);
        }
    };

    try {
        std::visit(lambda, results1, results2);
    } catch (const std::exception &e) {
        const auto outstr = std::string("Error diffing orbits: ") + e.what();
        FractalSharkLog::LogLine(__FILE__, __LINE__) << outstr;
    }
}

template <typename IterType, class T, PerturbExtras PExtras>
void
RefOrbitCalc::SaveOrbitResults(const PerturbationResults<IterType, T, PExtras> &results,
                               std::wstring imagFilename) const
{

    std::ofstream file(Environment::ToFsPath(imagFilename), std::ios::binary);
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

    compressedResults->SaveOrbitBin(file);

    file.seekp(0);
    fileHeader.ReferenceOffset = referenceOffset;
    fileHeader.LocationOffset = locationOffset;

    file.write(reinterpret_cast<const char *>(&fileHeader), sizeof(fileHeader));
    file.flush();
}

void
RefOrbitCalc::SaveOrbitResults(std::wstring imagFilename) const
{
    // A location can be saved before the first reference is available, even at HDR zooms.

    std::ofstream file(Environment::ToFsPath(imagFilename), std::ios::binary);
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
}

// Definition must precede LoadOrbit (its caller) so clang can implicitly
// instantiate it at the call site. MSVC accepts the reverse order; clang
// follows the standard more strictly.
template <typename DestIterType, class DestT, PerturbExtras DestPExtras>
RefOrbitCalc::AwesomeVariantUniquePtr
RefOrbitCalc::LoadOrbitConvert(CompressToDisk compression,
                               std::wstring imagFilename,
                               RecommendedSettings *recommendedSettings)
{

    OrbitParameterPack params{};
    LoadOrbitConstInternal(params, compression, imagFilename, recommendedSettings);

    // Depending on the header, read the rest of the file and determine the type
    // Extended range implies the use of high precision types
    // For this example, let's assume HDRFloat<HRReal>

    auto TypeHelper = [&]<typename LDestIterType, typename LT, PerturbExtras LPExtrasDest>()
        -> std::unique_ptr<PerturbationResults<LDestIterType, LT, LPExtrasDest>> {
        auto results =
            std::make_unique<PerturbationResults<LDestIterType, LT, PerturbExtras::MaxCompression>>(
                AddPointOptions::EnableWithoutSave, GetNextGenerationNumber());

        const auto saturatedIterationLimit = params.GetSaturatedIterationCount<LDestIterType>();

        results->LoadOrbitBin(std::move(params.orbitX),
                              std::move(params.orbitY),
                              saturatedIterationLimit,
                              params.halfH,
                              *params.file);

        auto decompressedResults = results->template DecompressMax<LPExtrasDest>(
            m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low), GetNextGenerationNumber());
        return decompressedResults;
    };

    if (params.m_OrbitType == OrbitParameterPack::IncludedOrbit::OrbitIncluded) {
        AwesomeVariantUniquePtr retval;
        // params.fileHeader.Magic == Imagina::IMMagicNumber
        retval = TypeHelper.template operator()<DestIterType, DestT, DestPExtras>();
        return retval;
    } else {
        // TODO use monostate?
        return {};
    }
}

const PerturbationResultsBase *
RefOrbitCalc::LoadOrbit(ImaginaSettings imaginaSettings,
                        CompressToDisk compression,
                        RenderAlgorithm renderAlg,
                        std::wstring imagFilename,
                        RecommendedSettings *recommendedSettings)
{
    std::lock_guard lk(m_PerturbationMutex);

    auto lambda = [&](auto &ptr) -> const PerturbationResultsBase * {
        const auto *retval = ptr.get();
        // Location-only files have no orbit to publish. Do not insert a null
        // reference into the cache traversed by subsequent render requests.
        if (retval == nullptr) {
            ResetLastUsedOrbit();
            return nullptr;
        }
        if (GetReferencePrecisionOverride() == 0) {
            m_LastUsedRefOrbit = retval;
        } else {
            // The restored view stays usable but the imported orbit lacks manual precision provenance.
            ResetLastUsedOrbit();
        }
        m_C.push_back(std::move(ptr));
        return retval;
    };

    if (imaginaSettings == ImaginaSettings::UseSaved) {
        auto decompressedResults = LoadOrbitConst(compression, imagFilename, recommendedSettings);

        // get the unique_ptr out of the AwesomeVariantUniquePtr

        auto decompressedResultsPtr = std::visit(lambda, decompressedResults);
        return decompressedResultsPtr;
    } else {
        auto helper = [&]<typename DestIterType, typename T>() -> const PerturbationResultsBase * {
            if (renderAlg.RequiresCompression) {
                constexpr auto PExtrasDest = PerturbExtras::SimpleCompression;
                auto decompressedResults = LoadOrbitConvert<DestIterType, T, PExtrasDest>(
                    compression, imagFilename, recommendedSettings);

                auto decompressedResultsPtr = std::visit(lambda, decompressedResults);
                return decompressedResultsPtr;
            } else {
                constexpr auto PExtrasDest = PerturbExtras::Disable;
                auto decompressedResults = LoadOrbitConvert<DestIterType, T, PExtrasDest>(
                    compression, imagFilename, recommendedSettings);
                auto decompressedResultsPtr = std::visit(lambda, decompressedResults);
                return decompressedResultsPtr;
            }
        };

        auto helperT = [&]<typename T>() -> const PerturbationResultsBase * {
            const auto RuntimeIterType = m_Fractal.GetIterType();
            if (RuntimeIterType == IterTypeEnum::Bits64) {
                return helper.template operator()<uint64_t, T>();
            } else {
                return helper.template operator()<uint32_t, T>();
            }
        };

        switch (renderAlg.Algorithm) {
            case RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2LAO:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv3:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2LAO:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2LAO:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv3:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2LAO:
                return helperT.template operator()<HDRFloat<double>>();

            case RenderAlgorithmEnum::Gpu1x64PerturbedLAv3:
            case RenderAlgorithmEnum::Gpu1x64PerturbedLAv2:
            case RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO:
            case RenderAlgorithmEnum::Gpu1x64PerturbedLAv2LAO:
            case RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv3:
            case RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2:
            case RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2LAO:
            case RenderAlgorithmEnum::Gpu2x32PerturbedLAv3:
            case RenderAlgorithmEnum::Gpu2x32PerturbedLAv2:
            case RenderAlgorithmEnum::Gpu2x32PerturbedLAv2PO:
            case RenderAlgorithmEnum::Gpu2x32PerturbedLAv2LAO:
            case RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv3:
            case RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2:
            case RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2LAO:
                return helperT.template operator()<double>();

            case RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2LAO:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv3:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2LAO:
                return helperT.template operator()<HDRFloat<float>>();

            case RenderAlgorithmEnum::Gpu1x32PerturbedLAv3:
            case RenderAlgorithmEnum::Gpu1x32PerturbedLAv2:
            case RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO:
            case RenderAlgorithmEnum::Gpu1x32PerturbedLAv2LAO:
            case RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv3:
            case RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2:
            case RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2PO:
            case RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2LAO:
                return helperT.template operator()<float>();

            default:
                FractalSharkLog::LogLine(__FILE__, __LINE__) << L"Unknown render algorithm";
                return helperT.template operator()<HDRFloat<double>>();
        }
    }
}

RefOrbitCalc::AwesomeVariantUniquePtr
RefOrbitCalc::LoadOrbitConst(CompressToDisk compression,
                             std::wstring imagFilename,
                             RecommendedSettings *recommendedSettings) const
{

    // DiffOrbit also needs the saved iteration width, even though it does not return a
    // renderer recommendation. Decode the file once and use the same metadata in both paths.
    RecommendedSettings localSettings{};
    auto &settings = recommendedSettings ? *recommendedSettings : localSettings;
    OrbitParameterPack params{};
    LoadOrbitConstInternal(params, compression, imagFilename, &settings);

    const auto load = [&]<RenderAlgorithmEnum Algorithm>() -> AwesomeVariantUniquePtr {
        settings.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(Algorithm));
        if (params.m_OrbitType != OrbitParameterPack::IncludedOrbit::OrbitIncluded)
            return {};

        // The file records the scalar format independently of the iteration counter width.
        // Use the recommended renderer's scalar for both decompression and subsequent reuse.
        const auto decode = [&]<typename IterType>() -> AwesomeVariantUniquePtr {
            using T = typename RenderAlgorithmCompileTime<Algorithm>::MainType;
            auto results =
                std::make_unique<PerturbationResults<IterType, T, PerturbExtras::MaxCompression>>(
                    AddPointOptions::EnableWithoutSave, GetNextGenerationNumber());
            results->LoadOrbitBin(std::move(params.orbitX),
                                  std::move(params.orbitY),
                                  static_cast<IterType>(params.iterationLimit),
                                  params.halfH,
                                  *params.file);
            return results->template DecompressMax<PerturbExtras::Disable>(
                m_Fractal.GetCompressionErrorExp(Fractal::CompressionError::Low),
                GetNextGenerationNumber());
        };
        if (settings.GetIterType() == IterTypeEnum::Bits64)
            return decode.template operator()<uint64_t>();
        return decode.template operator()<uint32_t>();
    };

    // LoadOrbitConstInternal has validated both supported file signatures.
    const bool isDouble = params.fileHeader.Magic == Imagina::IMMagicNumber;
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
    auto file = std::make_unique<std::ifstream>(Environment::ToFsPath(imagFilename), std::ios::binary);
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

    // Based on the precision of halfH, determine the type
    uint64_t precision = -std::min(static_cast<int64_t>(0), static_cast<int64_t>(halfH.getExp())) +
                         AuthoritativeMinExtraPrecisionInBits;
    HighPrecision::defaultPrecisionInBits(precision);

    // Convert to zoom factor
    HighPrecision zoomFactor{};
    halfH.GetHighPrecision(zoomFactor);
    zoomFactor = HighPrecision{2} / zoomFactor;
    std::string zoomFactorStr = zoomFactor.str();

    uint64_t iterationLimit;
    file->read((char *)&iterationLimit, sizeof(iterationLimit));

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
        boundedAllocator->InitTls();
    } else {
        bumpAllocator = std::make_unique<MPIRBumpAllocator>();
        bumpAllocator->InitScopedAllocators();
        bumpAllocator->InitTls();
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

template <RefOrbitCalc::ReuseMode Reuse>
void
RefOrbitCalc::ShutdownAllocatorsIfNeeded(std::unique_ptr<MPIRBoundedAllocator> &boundedAllocator,
                                         std::unique_ptr<MPIRBumpAllocator> &bumpAllocator)
{

    if constexpr (Reuse != RefOrbitCalc::ReuseMode::SaveForReuse1 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse2 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse3 &&
                  Reuse != RefOrbitCalc::ReuseMode::SaveForReuse4) {

        boundedAllocator->ShutdownTls();
    } else {
        bumpAllocator->ShutdownTls();
    }
}

#include "RefOrbitCalcTemplates.h"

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
                    const auto *data = result->GetOrbitData();
                    if (!data)
                        return false;
                    size_t size;
                    if constexpr (extras == PerturbExtras::SimpleCompression ||
                                  extras == PerturbExtras::MaxCompression)
                        size = result->GetCompressedOrbitSize();
                    else
                        size = result->GetCompressedOrUncompressedOrbitSize();
                    // After the first max-compression rebase, ordinary waypoints
                    // contain differences. Only subsequent rebases are absolute.
                    bool relative = false;
                    bool any = false;
                    for (size_t i = 0; i < size; ++i) {
                        const auto &sample = data[i];
                        if constexpr (extras == PerturbExtras::SimpleCompression ||
                                      extras == PerturbExtras::MaxCompression) {
                            if (sample.u.f.CompressionIndex >= result->GetCountOrbitEntries())
                                continue;
                            if constexpr (extras == PerturbExtras::MaxCompression) {
                                if (sample.u.f.Rebase)
                                    relative = true;
                                else if (relative)
                                    continue;
                            }
                        }
                        density.AddSample(sample);
                        any = true;
                    }
                    return any;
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
