#pragma once
namespace FractalShark {
struct ReferenceOrbitView;
struct OrbitProgressSink;
} // namespace FractalShark

#include "HDRFloat.h"
#include "RefOrbitPrecisionStats.h"
#include "RenderOverlaySnapshot.h"
#include "Vectors.h"
#include <array>
#include <atomic>
#include <mutex>
#include <optional>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

class Fractal;
struct RefOrbitDetails;

class PerturbationResultsBase;
template <typename IterType, class T, PerturbExtras PExtras> class PerturbationResults;

struct RecommendedSettings;
struct OrbitParameterPack;

class RenderAlgorithm;

class MPIRBoundedAllocator;
class MPIRBumpAllocator;
class PointZoomBBConverter;

namespace FractalShark {
class RefOrbitMT9DiagnosticObserver;
}

class RefOrbitCalc {
public:
    using AwesomeVariant = std::variant<
        const PerturbationResults<uint32_t, double, PerturbExtras::Disable> *,
        const PerturbationResults<uint32_t, float, PerturbExtras::Disable> *,
        const PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable> *,
        const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> *,
        const PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> *,
        const PerturbationResults<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable> *,

        const PerturbationResults<uint32_t, double, PerturbExtras::Bad> *,
        const PerturbationResults<uint32_t, float, PerturbExtras::Bad> *,
        const PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *,
        const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Bad> *,
        const PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Bad> *,
        const PerturbationResults<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad> *,

        const PerturbationResults<uint32_t, double, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint32_t, float, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint32_t,
                                  HDRFloat<CudaDblflt<MattDblflt>>,
                                  PerturbExtras::SimpleCompression> *,

        const PerturbationResults<uint64_t, double, PerturbExtras::Disable> *,
        const PerturbationResults<uint64_t, float, PerturbExtras::Disable> *,
        const PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable> *,
        const PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable> *,
        const PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> *,
        const PerturbationResults<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable> *,

        const PerturbationResults<uint64_t, double, PerturbExtras::Bad> *,
        const PerturbationResults<uint64_t, float, PerturbExtras::Bad> *,
        const PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad> *,
        const PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Bad> *,
        const PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Bad> *,
        const PerturbationResults<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad> *,

        const PerturbationResults<uint64_t, double, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint64_t, float, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::SimpleCompression> *,
        const PerturbationResults<uint64_t,
                                  HDRFloat<CudaDblflt<MattDblflt>>,
                                  PerturbExtras::SimpleCompression> *>;

    using AwesomeVariantUniquePtr = std::variant<
        std::unique_ptr<PerturbationResults<uint32_t, double, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint32_t, float, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable>>,
        std::unique_ptr<
            PerturbationResults<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable>>,

        std::unique_ptr<PerturbationResults<uint32_t, double, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint32_t, float, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::Bad>>,
        std::unique_ptr<
            PerturbationResults<uint32_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad>>,

        std::unique_ptr<PerturbationResults<uint32_t, double, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<PerturbationResults<uint32_t, float, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint32_t, HDRFloat<double>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint32_t, HDRFloat<float>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<PerturbationResults<uint32_t,
                                            HDRFloat<CudaDblflt<MattDblflt>>,
                                            PerturbExtras::SimpleCompression>>,

        std::unique_ptr<PerturbationResults<uint64_t, double, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint64_t, float, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable>>,
        std::unique_ptr<PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable>>,
        std::unique_ptr<
            PerturbationResults<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Disable>>,

        std::unique_ptr<PerturbationResults<uint64_t, double, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint64_t, float, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::Bad>>,
        std::unique_ptr<PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::Bad>>,
        std::unique_ptr<
            PerturbationResults<uint64_t, HDRFloat<CudaDblflt<MattDblflt>>, PerturbExtras::Bad>>,

        std::unique_ptr<PerturbationResults<uint64_t, double, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<PerturbationResults<uint64_t, float, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint64_t, HDRFloat<double>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<
            PerturbationResults<uint64_t, HDRFloat<float>, PerturbExtras::SimpleCompression>>,
        std::unique_ptr<PerturbationResults<uint64_t,
                                            HDRFloat<CudaDblflt<MattDblflt>>,
                                            PerturbExtras::SimpleCompression>>>;

    enum class ReuseMode {
        DontSaveForReuse,
        SaveForReuse1, // 3 thread, no compression
        SaveForReuse2, // 4 thread, no compression
        SaveForReuse3, // 4 thread, compression
        SaveForReuse4, // 4 thread, max compression
    };

    enum class BenchmarkMode { Disable, Enable };

    enum class PerturbationAlg {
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
        // Keep Count last: CLI catalog validation covers every preceding, contiguous value.
        Count
    };

    enum class PerturbationResultType { None, LAOnly, MediumRes, HighRes, All };

    // Runtime only. RequestedBits and Backend are the manual-precision cache
    // key. The remaining fields travel with the orbit through conversion and
    // compression. A file with no generating process has no Generator.
    struct ReferencePrecisionKey {
        uint64_t RequestedBits{};
        PerturbationAlg Backend{PerturbationAlg::Auto};
        PerturbationAlg Generator{PerturbationAlg::Auto};
        size_t Generation{};
        uint64_t WorkingBits{};
        uint64_t ReplayAnchorBits{};
        uint32_t ActiveLimbs{};
        uint32_t StorageLimbs{};
        std::optional<FractalShark::RefOrbitDynamicPrecisionStats> Dynamic{};
    };

    static constexpr uint64_t ReferenceReusePaddingBits =
        AuthoritativeReuseExtraPrecisionInBits - AuthoritativeMinExtraPrecisionInBits;
    static constexpr uint64_t MaxReferencePrecisionOverrideBits =
        FractalLimits::MaxPrecisionBits - ReferenceReusePaddingBits;

    RefOrbitCalc(const Fractal &fractal, uint64_t commitLimitInBytes);

    bool RequiresReuse() const;

    // A sink borrows a single calculation's callbacks. Its owner serializes
    // use of the calculator, and the scope must end before the callbacks die.
    class ProgressScope {
    public:
        ProgressScope(RefOrbitCalc &calculator, const FractalShark::OrbitProgressSink *sink)
            : m_Calculator(calculator), m_Previous(calculator.m_ProgressSink)
        {
            m_Calculator.m_ProgressSink = sink;
        }
        ~ProgressScope() { m_Calculator.m_ProgressSink = m_Previous; }
        ProgressScope(const ProgressScope &) = delete;
        ProgressScope &operator=(const ProgressScope &) = delete;

    private:
        RefOrbitCalc &m_Calculator;
        const FractalShark::OrbitProgressSink *m_Previous;
    };

    void SetPerturbationAlg(PerturbationAlg alg);
    void SetReferencePrecisionOverride(uint64_t bits);
    uint64_t GetReferencePrecisionOverride() const;
    static PerturbationAlg ResolvePrecisionOverrideBackend(PerturbationAlg backend, uint64_t bits);
    // Preserve the user's Auto checkmark independently of a specific
    // view's effective backend. The historical GPU identifier forces NTT.
    PerturbationAlg
    GetRequestedPerturbationAlg() const
    {
        return m_PerturbationAlg.load();
    }
    static constexpr bool
    IsGpuReference(PerturbationAlg alg)
    {
        return alg == PerturbationAlg::GPU || alg == PerturbationAlg::GpuDirect;
    }
    PerturbationAlg GetPerturbationAlg() const;
    std::string GetPerturbationAlgStr() const;
    static const char *DisplayName(PerturbationAlg algorithm);
    static PerturbationAlg ResolveGpuReferenceArithmetic(uint64_t workingBits, uint64_t iterations);
    std::optional<FractalShark::RefOrbitDynamicPrecisionStats> GetLastDynamicPrecisionStats() const;
    // Non-owning, opt-in observer. Set only while idle; callbacks run under this
    // calculator's lock and must not reenter it or retain borrowed arithmetic pointers.
    void SetMT9DiagnosticObserver(FractalShark::RefOrbitMT9DiagnosticObserver *observer);
    // Independent atomic totals, shared across instances and template specializations.
    // Returns no snapshot when the compile-time MT9 instrumentation is disabled.
    static std::optional<FractalShark::RefOrbitDynamicPrecisionCounters> GetDynamicPrecisionCounters();

    // Resolve Auto from the view's bit estimate without reuse padding. GPU eligibility
    // uses an already resolved renderer and runtime state; no CUDA probe is performed here.
    // The reported logical CPU count gates MT9 only; zero cannot establish MT9 capacity.
    // Human-readable CLI policy, generated from the resolver's own thresholds.
    static std::string GetAutoPerturbationPolicyDescription();

    static PerturbationAlg ResolveAutoPerturbationAlg(uint64_t precisionBits,
                                                      bool gpuAvailable,
                                                      const RenderAlgorithm &renderAlgorithm,
                                                      size_t logicalProcessorCount);

    template <typename IterType, class T, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetLast();

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetLastConst() const;
    bool ProjectOrbit(FractalShark::ReferenceOrbitView &image) const;

    template <typename IterType, class T, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetElt(size_t i);

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetEltConst(size_t i) const;

    void SetOptions(AddPointOptions options);
    AddPointOptions GetOptions() const;

    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              BenchmarkMode BenchmarkState>
    void AddPerturbationReferencePoint(const PointZoomBBConverter &ptz);

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    bool IsPerturbationResultUsefulHere(size_t i) const;

    bool RequiresReferencePoints() const;

    enum class Extras { None, IncludeLAv2, IncludeLAv3 };

    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              RefOrbitCalc::Extras Ex,
              class ConvertTType = T>
    const PerturbationResults<IterType, ConvertTType, PExtras> *GetUsefulPerturbationResults() const;

    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              RefOrbitCalc::Extras Ex,
              class ConvertTType = T>
    PerturbationResults<IterType, ConvertTType, PExtras> *GetAndCreateUsefulPerturbationResults(
        const PointZoomBBConverter &ptz);

    template <typename IterType,
              class SrcT,
              PerturbExtras SrcEnableBad,
              class DestT,
              PerturbExtras DestEnableBad>
    PerturbationResults<IterType, DestT, DestEnableBad> *CopyUsefulPerturbationResults(
        PerturbationResults<IterType, SrcT, SrcEnableBad> &src_array)
    requires((SrcEnableBad == PerturbExtras::Bad && DestEnableBad == PerturbExtras::Bad) ||
             (SrcEnableBad == PerturbExtras::Disable && DestEnableBad == PerturbExtras::Disable));

    void ClearPerturbationResults(PerturbationResultType type);
    void ResetGuess();
    void ResetGuess(HighPrecision x, HighPrecision y);
    void ResetLastUsedOrbit();

    void SaveAllOrbits();
    void LoadAllOrbits();

    void GetSomeDetails(RefOrbitDetails &details) const;
    void SaveOrbit(CompressToDisk compression, std::wstring filename) const;
    void DiffOrbit(CompressToDisk compression,
                   std::wstring outFile,
                   std::wstring filename1,
                   std::wstring filename2) const;

    template <typename IterType, class T, PerturbExtras PExtras>
    void SaveOrbitResults(const PerturbationResults<IterType, T, PExtras> &results,
                          std::wstring imagFilename) const;
    void SaveOrbitResults(std::wstring imagFilename) const;

    const PerturbationResultsBase *LoadOrbit(ImaginaSettings imaginaSettings,
                                             CompressToDisk compression,
                                             RenderAlgorithm renderAlg,
                                             std::wstring imagFilename,
                                             RecommendedSettings *recommendedSettings);

    RefOrbitCalc::AwesomeVariantUniquePtr LoadOrbitConst(CompressToDisk compression,
                                                         std::wstring imagFilename,
                                                         RecommendedSettings *recommendedSettings) const;

    // Caller holds the calculation lock; collection also locks orbit storage.
    void CollectPerturbationOverlay(const PointZoomBBConverter &view,
                                    size_t width,
                                    size_t height,
                                    IterTypeFull numIterations,
                                    FractalShark::RenderOverlaySnapshot &overlay) const;

private:
    // Neither the callbacks nor their borrowed storage enter the cache.
    const FractalShark::OrbitProgressSink *m_ProgressSink{};
    // Both operations require the caller to hold m_PerturbationMutex.
    template <typename IterType, class T, PerturbExtras PExtras> void OptimizeMemory();
    void ClearPerturbationResultsLocked();
    static constexpr size_t MaxStoredOrbits = 64;

    template <typename DestIterType, class DestT, PerturbExtras DestPExtras>
    RefOrbitCalc::AwesomeVariantUniquePtr LoadOrbitConvert(CompressToDisk compression,
                                                           std::wstring imagFilename,
                                                           RecommendedSettings *recommendedSettings);

    void LoadOrbitConstInternal(OrbitParameterPack &orbitParameterPack,
                                CompressToDisk compression,
                                std::wstring imagFilename,
                                RecommendedSettings *recommendedSettings) const;

    bool RequiresCompression(RenderAlgorithm renderAlg) const;
    // bool IsThisPerturbationArrayUsed(void *check) const;

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetPerturbationResults(size_t index) const;

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              ReuseMode Reuse>
    bool AddPerturbationReferencePointSTReuse(const PointZoomBBConverter &ptz,
                                              HighPrecision initX,
                                              HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              ReuseMode Reuse>
    bool AddPerturbationReferencePointMT3Reuse(const PointZoomBBConverter &ptz,
                                               HighPrecision initX,
                                               HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void AddPerturbationReferencePointST(const PointZoomBBConverter &ptz,
                                         HighPrecision initX,
                                         HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void AddPerturbationReferencePointMT3(const PointZoomBBConverter &ptz,
                                          HighPrecision initX,
                                          HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              bool DynamicPrecision>
    void AddPerturbationReferencePointMT9Karatsuba(const PointZoomBBConverter &ptz,
                                                   HighPrecision initX,
                                                   HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void AddPerturbationReferencePointMT5(const PointZoomBBConverter &ptz,
                                          HighPrecision initX,
                                          HighPrecision initY);

    template <typename IterType,
              class T,
              bool Periodicity,
              RefOrbitCalc::BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              RefOrbitCalc::ReuseMode Reuse>
    void AddPerturbationReferencePointGPU(const PointZoomBBConverter &ptz,
                                          HighPrecision cx,
                                          HighPrecision cy);

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetUsefulPerturbationResultsMutable();

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetUsefulPerturbationResultsConst() const;

    template <typename IterType,
              class T,
              class PerturbationResultsType,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void InitResults(PerturbationResultsType &results,
                     const PointZoomBBConverter &ptz,
                     const HighPrecision &initX,
                     const HighPrecision &initY);

    template <RefOrbitCalc::ReuseMode Reuse>
    void InitAllocatorsIfNeeded(std::unique_ptr<MPIRBoundedAllocator> &boundedAllocator,
                                std::unique_ptr<MPIRBumpAllocator> &bumpAllocator);

    template <RefOrbitCalc::ReuseMode Reuse>
    void ShutdownAllocatorsIfNeeded(std::unique_ptr<MPIRBoundedAllocator> &boundedAllocator,
                                    std::unique_ptr<MPIRBumpAllocator> &bumpAllocator);

    template <typename IterType, class T>
    bool GetReuseResults(
        const HighPrecision &cx,
        const HighPrecision &cy,
        const PerturbationResults<IterType, T, PerturbExtras::Disable> &existingAuthoritativeResults,
        PerturbationResults<IterType, T, PerturbExtras::Disable> *&outResults);

    void GetEstimatedPrecision(uint64_t authoritativePrecisionInBits,
                               int64_t &deltaPrecision,
                               int64_t &extraPrecision) const;

    // The popup can read the requested radio selection during a long build.
    std::atomic<PerturbationAlg> m_PerturbationAlg;
    std::optional<FractalShark::RefOrbitDynamicPrecisionStats> m_LastDynamicPrecisionStats;
    FractalShark::RefOrbitMT9DiagnosticObserver *m_MT9DiagnosticObserver{};
    const Fractal &m_Fractal;
    HighPrecision m_PerturbationGuessCalcX;
    HighPrecision m_PerturbationGuessCalcY;
    bool m_HasPerturbationGuess;

    AddPointOptions m_RefOrbitOptions;

    size_t m_GuessReserveSize;

    size_t GetNextGenerationNumber() const;
    mutable size_t m_GenerationNumber;
    // A new materialization (LA or 2x32) can still use a cached source orbit.
    mutable size_t m_GenerationBeforeLookup{};

    size_t m_NumCpuCores;
    bool m_HyperthreadingEnabled;

    void PushbackResults(auto results);
    std::vector<AwesomeVariantUniquePtr> m_C;

    mutable AwesomeVariant m_LastUsedRefOrbit;

    // Serializes access to m_C, m_LastUsedRefOrbit, and perturbation result
    // creation/lookup.  Acquired at public entry points; internal helpers
    // (GetUsefulPerturbationResultsMutable, GetUsefulPerturbationResultsConst,
    // PushbackResults) are always called within a locked scope.
    mutable std::mutex m_PerturbationMutex;
    // Written under the cache lock on the render queue, also read by the GUI dialog.
    std::atomic<uint64_t> m_ReferencePrecisionOverride{};

    // Helper to strip const and reference qualifiers
    template <typename T> struct StripQualifiers {
        using Type = typename std::remove_const<typename std::remove_reference<T>::type>::type;
    };

    const uint64_t m_CommitLimitInBytes;
};

namespace FractalShark {

struct PerturbationAlgorithmOption {
    std::string_view Name;
    RefOrbitCalc::PerturbationAlg Value;
};

// Parsing and help share the exact CLI spellings so every advertised reference backend is accepted.
inline constexpr auto PerturbationAlgorithms = std::array{
    PerturbationAlgorithmOption{"Auto", RefOrbitCalc::PerturbationAlg::Auto},
    PerturbationAlgorithmOption{"ST", RefOrbitCalc::PerturbationAlg::ST},
    PerturbationAlgorithmOption{"MT", RefOrbitCalc::PerturbationAlg::MT},
    PerturbationAlgorithmOption{"STPeriodicity", RefOrbitCalc::PerturbationAlg::STPeriodicity},
    PerturbationAlgorithmOption{"MTPeriodicity3", RefOrbitCalc::PerturbationAlg::MTPeriodicity3},
    PerturbationAlgorithmOption{"MTPeriodicity3PerturbMTHighSTMed",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed},
    PerturbationAlgorithmOption{"MTPeriodicity3PerturbMTHighMTMed1",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1},
    PerturbationAlgorithmOption{"MTPeriodicity3PerturbMTHighMTMed2",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2},
    PerturbationAlgorithmOption{"MTPeriodicity3PerturbMTHighMTMed3",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3},
    PerturbationAlgorithmOption{"MTPeriodicity3PerturbMTHighMTMed4",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4},
    PerturbationAlgorithmOption{"MTPeriodicity5", RefOrbitCalc::PerturbationAlg::MTPeriodicity5},
    PerturbationAlgorithmOption{"MTPeriodicity9Karatsuba",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity9Karatsuba},
    PerturbationAlgorithmOption{"MTPeriodicity9KaratsubaDynamicPrecision",
                                RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision},
    PerturbationAlgorithmOption{"GPU", RefOrbitCalc::PerturbationAlg::GPU},
    PerturbationAlgorithmOption{"GPUDirect", RefOrbitCalc::PerturbationAlg::GpuDirect}};

template <std::size_t N>
consteval bool
ValidatePerturbationAlgorithms(const std::array<PerturbationAlgorithmOption, N> &algorithms)
{
    // Checking values as well as cardinality catches an omitted mode hidden by a duplicate.
    // Parsing and help consume this same table, so a new enum cannot silently be GUI-only.
    constexpr auto count = static_cast<std::size_t>(RefOrbitCalc::PerturbationAlg::Count);
    if (N != count) {
        return false;
    }
    std::array<bool, count> seen{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto index = static_cast<std::size_t>(algorithms[i].Value);
        if (index >= count || seen[index] || algorithms[i].Name.empty()) {
            return false;
        }
        seen[index] = true;
        for (std::size_t j = 0; j < i; ++j) {
            if (algorithms[i].Name == algorithms[j].Name) {
                return false;
            }
        }
    }
    return true;
}

static_assert(ValidatePerturbationAlgorithms(PerturbationAlgorithms),
              "Every PerturbationAlg must have exactly one unique, nonempty CLI name");

} // namespace FractalShark
