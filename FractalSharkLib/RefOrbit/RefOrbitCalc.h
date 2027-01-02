#pragma once

#include "Exceptions.h"
#include "TaskWorkers.h"
namespace FractalShark {
struct RefOrbitDisplay;
struct RefOrbitProgressSink;
} // namespace FractalShark

#include "HDRFloat.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitPrecisionStats.h"
#include "RefOrbit/RefOrbitStorage.h"
#include "RefOrbit/RefOrbitUpload.h"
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

namespace FractalShark {

class Fractal;
struct RefOrbitDetails;

class PerturbationResultsBase;
template <typename IterType, class T, PerturbExtras PExtras> class PerturbationResults;

struct RecommendedSettings;
struct RefOrbitParameterPack;

class RenderAlgorithm;

class MPIRBoundedAllocator;
class MPIRBumpAllocator;
class PointZoomBBConverter;

} // namespace FractalShark

namespace FractalShark {
class RefOrbitMT9DiagnosticObserver;
}

namespace FractalShark {

namespace Tests {
class RefOrbitStorageTraceAccess;
}

// An exhausted hierarchical attempt has already discarded its private output.
// The render queue can reject this one operation and keep its last final frame.
struct HierarchicalRestartRequired final : RefOrbitRenderError {
    explicit HierarchicalRestartRequired(const std::string &message) : RefOrbitRenderError(message) {}
};

class RefOrbitCalc {
    friend class Tests::RefOrbitStorageTraceAccess;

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

    // Preserve the public type used by render fixtures, UI commands and clients.
    using PerturbationAlg = FractalShark::RefOrbitBackend;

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
        std::optional<FractalShark::RefOrbitReturnMapStats> ReturnMap{};
    };

    static constexpr uint64_t ReferenceReusePaddingBits =
        AuthoritativeReuseExtraPrecisionInBits - AuthoritativeMinExtraPrecisionInBits;
    static constexpr uint64_t MaxReferencePrecisionOverrideBits =
        FractalLimits::MaxPrecisionBits - ReferenceReusePaddingBits;

    RefOrbitCalc(const Fractal &fractal, uint64_t commitLimitInBytes);

    bool RequiresReuse() const;

    // The render queue serializes these borrowed settings with the view.
    // A pin applies to interactive pixel renders only. Feature search, export
    // and ordinary cache queries must never inherit a forced reuse decision.
    class RenderScope {
    public:
        RenderScope(RefOrbitCalc &calculator, const RefOrbitProgressSink *sink, bool interactive)
            : m_Calculator(calculator), m_Previous(calculator.m_ProgressSink),
              m_PreviousPin(calculator.m_RenderPin)
        {
            calculator.m_ProgressSink = sink;
            calculator.m_RenderPin = interactive ? calculator.m_PinnedSource.load() : 0;
        }
        ~RenderScope()
        {
            m_Calculator.m_RenderPin = m_PreviousPin;
            m_Calculator.m_ProgressSink = m_Previous;
        }
        RenderScope(const RenderScope &) = delete;
        RenderScope &operator=(const RenderScope &) = delete;

    private:
        RefOrbitCalc &m_Calculator;
        const RefOrbitProgressSink *m_Previous;
        size_t m_PreviousPin;
    };

    void PinReferenceOrbit(size_t generation);
    bool
    ReferenceOrbitPinned() const noexcept
    {
        return m_PinnedSource.load() != 0;
    }

    void SetPerturbationAlg(PerturbationAlg alg);
    void
    SetFailOnHierarchicalRestart(bool fail) noexcept
    {
        m_FailOnHierarchicalRestart.store(fail);
    }
    bool
    FailOnHierarchicalRestart() const noexcept
    {
        return m_FailOnHierarchicalRestart.load();
    }
    void SetHierarchicalGuard(RefOrbitGuard guard);
    RefOrbitGuard
    GetHierarchicalGuard() const noexcept
    {
        return m_HierarchicalGuard.load();
    }
    void SetReferencePrecisionOverride(uint64_t bits);
    uint64_t GetReferencePrecisionOverride() const;
    // Preserve the user's Auto checkmark independently of a specific
    // view's effective backend. The historical GPU identifier forces NTT.
    PerturbationAlg
    GetRequestedPerturbationAlg() const
    {
        return m_PerturbationAlg.load();
    }
    FractalShark::RefOrbitDecision GetBackendDecision() const;
    PerturbationAlg GetPerturbationAlg() const;
    std::string GetPerturbationAlgStr() const;
    std::optional<FractalShark::RefOrbitDynamicPrecisionStats> GetLastDynamicPrecisionStats() const;
    // Non-owning, opt-in observer. Set only while idle; callbacks run under this
    // calculator's lock and must not reenter it or retain borrowed arithmetic pointers.
    void SetMT9DiagnosticObserver(FractalShark::RefOrbitMT9DiagnosticObserver *observer);
    // Independent atomic totals, shared across instances and template specializations.
    // Returns no snapshot when the compile-time MT9 instrumentation is disabled.
    static std::optional<FractalShark::RefOrbitDynamicPrecisionCounters> GetDynamicPrecisionCounters();

    template <typename IterType, class T, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetLast();

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetLastConst() const;
    bool ProjectOrbit(FractalShark::RefOrbitDisplay &image) const;

    template <typename IterType, class T, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetElt(size_t i);

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetEltConst(size_t i) const;

    // Called under the calculator lock after all ordinary eligibility
    // checks. A user-selected file takes precedence over cached copies.
    bool
    IsPreferredImport(size_t generation, size_t source) const
    {
        return m_PreferredImport && (m_PreferredImport == generation || m_PreferredImport == source);
    }

    void SetOptions(AddPointOptions options);
    AddPointOptions GetOptions() const;

    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              BenchmarkMode BenchmarkState>
    void AddPerturbationReferencePoint(const PointZoomBBConverter &ptz);

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    bool IsPerturbationResultUsefulHere(size_t i, const FractalShark::RefOrbitDecision &decision) const;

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
        PerturbationResults<IterType, SrcT, SrcEnableBad> &source)
    requires((SrcEnableBad == PerturbExtras::Bad && DestEnableBad == PerturbExtras::Bad) ||
             (SrcEnableBad == PerturbExtras::Disable && DestEnableBad == PerturbExtras::Disable));

    void ClearPerturbationResults(PerturbationResultType type);
    void ResetGuess();
    void ResetGuess(HighPrecision x, HighPrecision y);
    void ResetLastUsedOrbit();

    void SaveAllOrbits();
    void LoadAllOrbits();

    void RecordUpload(RefOrbitUpload upload);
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

    // A comparison passes no runtime storage request and reads the saved
    // precision directly. Interactive loads pass the selected storage.
    RefOrbitCalc::AwesomeVariantUniquePtr LoadOrbitConst(CompressToDisk compression,
                                                         std::wstring imagFilename,
                                                         std::optional<RefOrbitStorageOptions> request,
                                                         RecommendedSettings *recommendedSettings) const;

    // Caller holds the calculation lock; collection also locks orbit storage.
    void CollectPerturbationOverlay(const PointZoomBBConverter &view,
                                    size_t width,
                                    size_t height,
                                    IterTypeFull numIterations,
                                    FractalShark::RenderOverlaySnapshot &overlay) const;

private:
    // Neither the callbacks nor their borrowed storage enter the cache.
    const FractalShark::RefOrbitProgressSink *m_ProgressSink{};
    // Both operations require the caller to hold m_PerturbationMutex.
    template <typename IterType, class T, PerturbExtras PExtras> void OptimizeMemory();
    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              BenchmarkMode BenchmarkState>
    void AddPerturbationReferencePoint(const FractalShark::RefOrbitDecision &decision,
                                       const PointZoomBBConverter &ptz);
    void ClearPerturbationResultsLocked();
    static constexpr size_t MaxStoredOrbits = 64;

    template <typename IterType, class T>
    AwesomeVariantUniquePtr DecodeOrbit(RefOrbitParameterPack &params,
                                        RefOrbitStorageOptions options) const;

    void LoadOrbitConstInternal(RefOrbitParameterPack &orbitParameterPack,
                                CompressToDisk compression,
                                std::wstring imagFilename,
                                RecommendedSettings *recommendedSettings) const;

    template <typename IterType, class T, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetPerturbationResults(size_t index) const;

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              ReuseMode Reuse,
              PerturbExtras PExtras,
              PerturbExtras Anchor>
    bool AddPerturbationReferencePointSTReuse(
        const FractalShark::RefOrbitDecision &decision,
        const PointZoomBBConverter &ptz,
        HighPrecision initX,
        HighPrecision initY,
        const PerturbationResults<IterType, T, Anchor> *existingResults);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              ReuseMode Reuse,
              PerturbExtras PExtras,
              PerturbExtras Anchor>
    bool AddPerturbationReferencePointMT3Reuse(
        const FractalShark::RefOrbitDecision &decision,
        const PointZoomBBConverter &ptz,
        HighPrecision initX,
        HighPrecision initY,
        const PerturbationResults<IterType, T, Anchor> *existingResults);

    template <typename IterType,
              class T,
              class SubType,
              PerturbExtras PExtras,
              BenchmarkMode BenchmarkState>
    void AddPerturbationReferencePointReturnMap(const FractalShark::RefOrbitDecision &decision,
                                                const PointZoomBBConverter &ptz,
                                                const HighPrecision &cx,
                                                const HighPrecision &cy);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse,
              bool Parallel>
    void AddPerturbationReferencePointST(const FractalShark::RefOrbitDecision &decision,
                                         const PointZoomBBConverter &ptz,
                                         HighPrecision initX,
                                         HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void AddPerturbationReferencePointMT3(const FractalShark::RefOrbitDecision &decision,
                                          const PointZoomBBConverter &ptz,
                                          HighPrecision initX,
                                          HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              bool DynamicPrecision>
    void AddPerturbationReferencePointMT9Karatsuba(const FractalShark::RefOrbitDecision &decision,
                                                   const PointZoomBBConverter &ptz,
                                                   HighPrecision initX,
                                                   HighPrecision initY);

    template <typename IterType,
              class T,
              class SubType,
              bool Periodicity,
              BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void AddPerturbationReferencePointMT5(const FractalShark::RefOrbitDecision &decision,
                                          const PointZoomBBConverter &ptz,
                                          HighPrecision initX,
                                          HighPrecision initY);

    template <typename IterType,
              class T,
              bool Periodicity,
              RefOrbitCalc::BenchmarkMode BenchmarkState,
              PerturbExtras PExtras,
              RefOrbitCalc::ReuseMode Reuse>
    bool AddPerturbationReferencePointGPU(const FractalShark::RefOrbitDecision &decision,
                                          const PointZoomBBConverter &ptz,
                                          HighPrecision cx,
                                          HighPrecision cy);

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    PerturbationResults<IterType, T, PExtras> *GetUsefulPerturbationResultsMutable(
        const FractalShark::RefOrbitDecision &decision);

    template <typename IterType, class T, bool Authoritative, PerturbExtras PExtras>
    const PerturbationResults<IterType, T, PExtras> *GetUsefulPerturbationResultsConst() const;

    template <typename IterType,
              class T,
              class PerturbationResultsType,
              PerturbExtras PExtras,
              ReuseMode Reuse>
    void InitResults(const FractalShark::RefOrbitDecision &decision,
                     PerturbationResultsType &results,
                     const PointZoomBBConverter &ptz,
                     const HighPrecision &initX,
                     const HighPrecision &initY);

    template <RefOrbitCalc::ReuseMode Reuse>
    void InitAllocatorsIfNeeded(std::unique_ptr<MPIRBoundedAllocator> &boundedAllocator,
                                std::unique_ptr<MPIRBumpAllocator> &bumpAllocator);

    template <typename IterType, class T, PerturbExtras Anchor, PerturbExtras PExtras>
    bool GetReuseResults(const HighPrecision &cx,
                         const HighPrecision &cy,
                         const PerturbationResults<IterType, T, Anchor> &existingAuthoritativeResults,
                         PerturbationResults<IterType, T, PExtras> &outResults);

    void GetEstimatedPrecision(uint64_t authoritativePrecisionInBits,
                               int64_t &deltaPrecision,
                               int64_t &extraPrecision) const;

    // The popup can read the requested radio selection during a long build.
    std::atomic<PerturbationAlg> m_PerturbationAlg;
    std::atomic<bool> m_FailOnHierarchicalRestart{true};
    std::optional<FractalShark::RefOrbitDynamicPrecisionStats> m_LastDynamicPrecisionStats;
    FractalShark::RefOrbitMT9DiagnosticObserver *m_MT9DiagnosticObserver{};
    // These teams survive cache invalidation, precision changes and LA-only
    // rebuilds. They retain no orbit, table or allocator between operations.
    Platform::TaskWorkers m_LaWorkers;
    Platform::TaskWorkers m_CopyWorkers;
    Platform::TaskWorkers m_Mt3Workers;
    Platform::TaskWorkers m_Mt9Workers;
    const Fractal &m_Fractal;
    HighPrecision m_PerturbationGuessCalcX;
    HighPrecision m_PerturbationGuessCalcY;
    bool m_HasPerturbationGuess;

    AddPointOptions m_RefOrbitOptions;

    // Never reserve a raw orbit's high water mark for a sparse RC vector.
    // A packed store grows its own streams so its vector count is zero.
    size_t m_GuessReserveSize;
    PerturbExtras m_ReserveLayout{PerturbExtras::Disable};
    template <class Results>
    void
    RememberReservation(const Results &results)
    {
        m_ReserveLayout = Results::LocalPExtras;
        m_GuessReserveSize = results.VectorEntryCount();
    }

    size_t GetNextGenerationNumber() const;
    mutable size_t m_GenerationNumber;
    // A new materialization (LA or 2x32) can still use a cached source orbit.
    mutable size_t m_GenerationBeforeLookup{};
    size_t m_PreferredImport{};
    // Store identity, never a pointer into an evictable orbit. A 2x32
    // conversion and its double source are the same pinned trajectory.
    std::atomic<size_t> m_PinnedSource{};
    size_t m_RenderPin{};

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
    RefOrbitUpload m_LastUpload{};
    // Written under the cache lock on the render queue, also read by the GUI dialog.
    std::atomic<uint64_t> m_ReferencePrecisionOverride{};
    std::atomic<RefOrbitGuard> m_HierarchicalGuard{};

    // Helper to strip const and reference qualifiers
    template <typename T> struct StripQualifiers {
        using Type = typename std::remove_const<typename std::remove_reference<T>::type>::type;
    };

    const uint64_t m_CommitLimitInBytes;
};

} // namespace FractalShark
