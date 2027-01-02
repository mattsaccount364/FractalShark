#pragma once

#include "TaskWorkers.h"

//
// Search for TODO
//

#include "About.h"
#include "FractalPalette.h"
#include "GPU_Render.h"
#include "PlatformTypes.h"

#include <array>
#include <atomic>

namespace FractalShark::Tests {
class FractalSaveTestAccess;
class RefOrbitStorageTraceAccess;
} // namespace FractalShark::Tests

namespace FractalShark {

struct CalcContext;

} // namespace FractalShark
#include "CudaDblflt.h"
#include "CustomFormulaMpir.h"
#include "FeatureFinder/FeatureFinderMode.h"
#include "HDRFloat.h"
#include "HighPrecision.h"
#include "ItersMemoryContainer.h"
#include "RefOrbit/RefOrbitCalc.h"
#include "RefOrbit/RefOrbitStorageLayout.h"
#include "WPngImage/WPngImage.hh"

#include "PointZoomBBConverter.h"
#include "RefOrbit/RefOrbitDisplay.h"
#include "RenderThreadPool.h"

#include "BenchmarkDataCollection.h"
#include "PngParallelSave.h"
#include "Utilities.h"

namespace FractalShark {

class AbortMonitor;

} // namespace FractalShark
#include "LAParameters.h"

#include "RefOrbit/RefOrbitDetails.h"

#include <deque>
#include <filesystem>
#include <future>
#include <string>

namespace FractalShark {

template <typename IterType, class T, class SubType, PerturbExtras PExtras> class LAReference;

class FeatureFinderOrchestrator;
class FeatureSummary;
class FractalSaveThreadPool;
struct ItersMemoryContainer;

enum class GpuMode { Auto, Disabled };

class Fractal {
public:
    // TODO get rid of this junk:
    friend class Tests::FractalSaveTestAccess;
    friend class Tests::RefOrbitStorageTraceAccess;
    friend class BenchmarkData;
    friend class AutoZoomer;
    friend class RenderThreadPool;
    friend class FeatureFinderOrchestrator;

    Fractal(int width,
            int height,
            void *nativeWindow,
            bool UseSensoCursor,
            uint64_t commitLimitInBytes,
            bool hostOwnedGlPresentation,
            GpuMode gpuMode);
    ~Fractal();

    void InitialDefaultViewAndSettings(int width = 0, int height = 0);

    bool GetStopCalculating() const;
    void ResetStopCalculating();

    uint64_t GetPrecision() const;
    static uint64_t GetPrecision(const PointZoomBBConverter &ptz, bool requiresReuse);
    void SetPrecision();
    void SetPrecision(uint64_t prec);

    void ResetDimensions(size_t width, size_t height, uint32_t gpuAntialiasing);
    bool RecenterViewCalc(const PointZoomBBConverter &ptz);
    // Offline sequences own their schedule and must not retain a copy of every
    // multi-million-digit view in the interactive Back history. Drain first.
    void SetOfflineView(const PointZoomBBConverter &ptz);
    bool RecenterViewScreen(FractalShark::Platform::ScreenRect rect);
    bool CenterAtPoint(size_t x, size_t y);
    void ZoomAtCenter(double factor);
    void ZoomRecentered(size_t scrnX, size_t scrnY, double factor);
    void ZoomTowardPoint(size_t scrnX, size_t scrnY, double factor);
    void PanByFraction(double fracX, double fracY);

    enum class AutoZoomHeuristic { Max, Feature, FeatureNoSave, FilamentTip };

    FractalShark::FeatureAutoZoomSpeed
    GetFeatureAutoZoomSpeed() const noexcept
    {
        return m_FeatureAutoZoomSpeed.load();
    }
    void
    SetFeatureAutoZoomSpeed(FractalShark::FeatureAutoZoomSpeed speed) noexcept
    {
        m_FeatureAutoZoomSpeed.store(speed);
    }

    template <AutoZoomHeuristic h> void AutoZoom();
    template <AutoZoomHeuristic h> void AutoZoom(int clientX, int clientY);

    void View(size_t i, bool includeMsgBox = true);
    void SquareCurrentView();
    bool Back();

    template <typename IterType> void SetNumIterations(IterTypeFull num);

    template <typename IterType> IterType GetNumIterations() const;

    template <typename IterType>
    static constexpr IterType
    GetMaxIterations()
    {
        return ((sizeof(IterType) == 4) ? (INT32_MAX - 1) : (INT64_MAX - 1));
    }

    IterTypeFull GetMaxIterationsRT() const;

    void SetIterType(IterTypeEnum type);
    IterTypeEnum GetIterType() const;
    void ResetNumIterations();

    static RenderAlgorithmEnum ResolveAutoRenderAlgorithm(const HighPrecision &zoomFactor,
                                                          bool gpuAvailable);
    RenderAlgorithm GetRenderAlgorithm() const;

    // The effective selection is always valid for the resolved renderer.
    // Interactive Auto transitions to a direct renderer discard the choice.
    void SetOrbitStorage(RefOrbitStorageOptions options);
    const RefOrbitStorageOptions &
    GetOrbitStorage() const
    {
        return m_OrbitStorage;
    }
    [[nodiscard]] bool SetRenderAlgorithm(RenderAlgorithm alg);
    // Call directly only after draining, or from an exclusive render command.
    void InstallFormula(std::unique_ptr<Formula::Kernel> kernel);
    RenderJobHandle EnqueueFormula(std::unique_ptr<Formula::Kernel> kernel);
    const char *GetRenderAlgorithmName() const;
    static const char *GetRenderAlgorithmName(RenderAlgorithm alg);

    enum class CompressionError : size_t { Low, Intermediate, Num };

    static constexpr int32_t DefaultCompressionExp[] = {
        20,
        450 // Consider AuthoritativeMinExtraPrecisionInBits.  TODO: 450 is a guess.
    };

    const HighPrecision &GetCompressionError(CompressionError) const;
    int32_t GetCompressionErrorExp(CompressionError) const;
    void IncCompressionError(CompressionError, int32_t amount);
    void DecCompressionError(CompressionError, int32_t amount);
    void SetCompressionErrorExp(CompressionError, int32_t CompressionExp);
    void DefaultCompressionErrorExp(CompressionError);

    inline uint32_t
    GetGpuAntialiasing() const
    {
        return m_GpuAntialiasing;
    }
    inline uint32_t
    GetIterationPrecision() const
    {
        return m_IterationPrecision;
    }
    inline void
    SetIterationPrecision(uint32_t iteration_precision)
    {
        m_IterationPrecision = iteration_precision;
    }

    HighPrecision GetZoomFactor() const;
    void SetPerturbationAlg(RefOrbitCalc::PerturbationAlg alg);
    void ToggleReferenceOrbitPin();
    bool
    ReferenceOrbitPinned() const noexcept
    {
        return m_RefOrbit.ReferenceOrbitPinned();
    }
    void
    SetFailOnHierarchicalRestart(bool fail) noexcept
    {
        m_RefOrbit.SetFailOnHierarchicalRestart(fail);
    }
    bool
    FailOnHierarchicalRestart() const noexcept
    {
        return m_RefOrbit.FailOnHierarchicalRestart();
    }
    RefOrbitCalc::PerturbationAlg GetPerturbationAlg() const;
    RefOrbitCalc::PerturbationAlg GetRequestedPerturbationAlg() const;
    void SetReferencePrecisionOverride(uint64_t bits);
    uint64_t GetReferencePrecisionOverride() const;
    void SetHierarchicalGuard(RefOrbitGuard guard);
    RefOrbitGuard
    GetHierarchicalGuard() const noexcept
    {
        return m_RefOrbit.GetHierarchicalGuard();
    }
    void ClearPerturbationResults(RefOrbitCalc::PerturbationResultType type);
    void SavePerturbationOrbits();
    void LoadPerturbationOrbits();

    // Drawing functions
    bool RequiresUseLocalColor() const;
    void CalcFractal(bool drawFractal);
    void CalcFractal(bool drawFractal, bool resetStopCalculatingBeforeRender);
    void CalcFractal(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    // Reference preparation uses the same typed lookup/generation as rendering,
    // without launching pixels or changing reference-cache policy.
    void PrepareReferenceForCurrentView();
    std::future<SaveResult> EnqueueRenderToPng(std::string_view operationName,
                                               std::function<void(Fractal &)> prepare,
                                               std::wstring filename,
                                               SaveOverwritePolicy overwrite,
                                               std::function<bool()> cancelled);
    void QueueRenderedPng(std::unique_ptr<RenderPngWork> request, ItersMemoryContainer &iterations);

    // Async render pool: enqueue current state for rendering.
    // Returns a handle that can optionally be waited on.
    RenderJobHandle EnqueueRender(std::string_view operationName);
    RenderJobHandle EnqueueNavigation(std::string_view name,
                                      std::function<void(Fractal &)> cmd,
                                      bool supersedable);
    bool
    OrbitViewRequested() const noexcept
    {
        return m_RenderPool && m_RenderPool->OrbitViewRequested();
    }
    bool
    CanShowReferenceOrbit() const noexcept
    {
        return m_RenderPool && m_RenderPool->CanShowReferenceOrbit();
    }
    bool SaveReferenceOrbitImage(const std::wstring &filename) const;

    // Enqueue a command that mutates Fractal state on a worker thread,
    // then renders.  Keeps the UI thread responsive and race-free.
    RenderJobHandle EnqueueCommand(
        std::string_view operationName,
        std::function<void(Fractal &)> cmd,
        bool supersedable = true,
        RenderPresentationMode presentationMode = RenderPresentationMode::Immediate,
        uint64_t presentationGroup = 0,
        bool resetStopCalculatingBeforeRender = true);

    // Enqueue a palette-only recolor of the current CPU iteration buffer.
    RenderJobHandle EnqueuePaletteRecolor(std::string_view operationName,
                                          std::function<void(Fractal &)> cmd);
    RenderJobHandle EnqueueCustomPalette(std::filesystem::path path);
    RenderJobHandle EnqueuePaletteRecolor(std::string_view operationName,
                                          std::function<void(Fractal &)> cmd,
                                          RenderPresentationMode presentationMode,
                                          uint64_t presentationGroup);

    uint64_t BeginPacedAnimation();
    void CancelPacedAnimation(uint64_t presentationGroup);

    // Enqueue a mutation-only command: executes under the lock but does
    // NOT trigger CalcFractal or frame production.
    RenderJobHandle EnqueueMutation(std::string_view operationName, std::function<void(Fractal &)> cmd);

    RenderThreadPool *
    GetRenderPool()
    {
        return m_RenderPool.get();
    }

    void SetRepaint(bool repaint);
    bool GetRepaint() const;
    void ToggleRepainting();
    RepaintAction NextRepaintAction() const noexcept;

    // Palette functions
    uint32_t GetPaletteDepthFromIndex(size_t index) const;
    uint32_t GetPaletteDepth() const;
    int GetPaletteDepthIndex() const;
    void UsePalette(int depth);
    void UseNextPaletteDepth();
    void SetPaletteAuxDepth(int32_t aux_depth);
    void UseNextPaletteAuxDepth(int32_t inc);
    void UsePaletteType(FractalPaletteType type);
    FractalPaletteType GetPaletteType() const;
    void LoadCustomPalette(const std::filesystem::path &path);
    bool HasCustomPalette() const;

    void ResetFractalPalette();
    void RotateFractalPalette(int delta);
    void CreateNewFractalPalette();

    FractalPalette &GetPalette();

    // The caller must serialize capture with mutations (the render pool holds
    // m_CalcFractalMutex). Drawing the resulting value needs no Fractal access.
    FractalShark::RenderOverlaySnapshot CaptureRenderOverlay(const PointZoomBBConverter &view,
                                                             size_t width,
                                                             size_t height,
                                                             IterTypeFull numIterations) const;
    static void DrawRenderOverlay(const FractalShark::RenderOverlaySnapshot &overlay,
                                  FractalShark::FeatureOverlayVisibility features);
    void DrawFeatureFinderResults();

    // Queue saves and return 0 after submission. Workers log encoding and file errors;
    // CleanupThreads(true) waits for all queued saves and buffer recycling to finish.
    int SaveCurrentFractal(std::wstring filenameBase, bool copyTheIters, SaveOverwritePolicy overwrite);
    // Return this job's encoding/publication result without waiting. A retained future must
    // not retain the image snapshot; CleanupThreads(true) still guarantees buffer recycling.
    std::future<SaveResult> SaveCurrentFractalWithResult(std::wstring filenameBase,
                                                         bool copyTheIters,
                                                         SaveOverwritePolicy overwrite);
    int SaveHiResFractal(std::wstring filenameBase, SaveOverwritePolicy overwrite);
    int SaveItersAsText(std::wstring filenameBase, SaveOverwritePolicy overwrite);
    void SaveRefOrbit(CompressToDisk compression, std::wstring filename) const;
    void DiffRefOrbits(CompressToDisk compression,
                       std::wstring outFile,
                       std::wstring filename1,
                       std::wstring filename2) const;

    void LoadRefOrbit(RecommendedSettings *oldSettings,
                      CompressToDisk compression,
                      ImaginaSettings imaginaSettings,
                      std::wstring filename);

    bool CleanupThreads(bool all);

    // Benchmark results
    const BenchmarkDataCollection &GetBenchmark() const;

    // Used for retrieving our current location
    const HighPrecision &GetMinX() const;
    const HighPrecision &GetMaxX() const;
    const HighPrecision &GetMinY() const;
    const HighPrecision &GetMaxY() const;
    size_t GetRenderWidth() const;
    size_t GetRenderHeight() const;

    // Accessors for RenderThreadPool snapshot
    const PointZoomBBConverter &
    GetPtz() const
    {
        return m_Ptz;
    }
    size_t
    GetScrnWidth() const
    {
        return m_ScrnWidth;
    }
    size_t
    GetScrnHeight() const
    {
        return m_ScrnHeight;
    }
    // Like GetCurIters, this snapshot is borrowed after Drain() and remains
    // valid only until another calculation publishes or consumes the counts.
    const PresentedViewState *GetCompletedView() const;
    const ItersMemoryContainer &
    GetCurIters() const
    {
        return m_CurIters;
    }
    IterTypeFull
    GetNumIterationsRT() const
    {
        return m_NumIterations;
    }
    bool
    GetChangedWindow() const
    {
        return m_ChangedWindow;
    }
    bool
    GetChangedScrn() const
    {
        return m_ChangedScrn;
    }
    bool
    GetChangedIterations() const
    {
        return m_ChangedIterations;
    }

    void
    GetSomeDetails(RefOrbitDetails &details) const
    {
        m_RefOrbit.GetSomeDetails(details);
    }

    void SetResultsAutosave(AddPointOptions Enable);
    AddPointOptions GetResultsAutosave() const;

    // Unit conversion helpers
    template <bool IncludeGpuAntialiasing = false>
    HighPrecision XFromScreenToCalc(HighPrecision x) const;
    template <bool IncludeGpuAntialiasing = false>
    HighPrecision YFromScreenToCalc(HighPrecision y) const;

    HighPrecision XFromCalcToScreen(HighPrecision x) const;
    HighPrecision YFromCalcToScreen(HighPrecision y) const;

    void ForceRecalc();

    const LAParameters &GetLAParameters() const;
    LAParameters &GetLAParameters();

    void GetRenderDetails(std::string &shortStr, std::string &longStr) const;
    void GetRenderDetails(std::string &shortStr,
                          std::string &longStr,
                          bool includeClipboardNotice) const;
    // Current settings are a prediction. Displayed and recalculated views
    // are immutable frame records, including the reference actually used.
    RenderFacts CaptureRenderFacts(const PointZoomBBConverter &ptz, RenderAlgorithm algorithm) const;
    static RenderDetailsReport FormatRenderDetails(const PresentedViewState &view,
                                                   bool settingsOnly,
                                                   bool includeClipboardNotice);
    std::string AutoReferenceLabel() const;

    GpuMode GetGpuMode() const;
    bool GpuBypassed() const;
    AboutInfo GetAboutInfo() const;

    void TryFindPeriodicPoint(size_t scrnX, size_t scrnY, FeatureFinderMode mode);

    HighPrecision ComputeZoomFactorForFeature(const FeatureSummary &feature) const;

    void ClearAllFoundFeatures();
    FeatureSummary *ChooseClosestFeatureToScreenPoint(int clientX, int clientY) const;
    bool ZoomToFoundFeature(FeatureSummary &feature,
                            const HighPrecision *zoomFactor,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy =
                                FeatureFinderCheckpointSavePolicy::Save);
    bool ZoomToFoundFeature(int clientX,
                            int clientY,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy =
                                FeatureFinderCheckpointSavePolicy::Save);
    bool ResumeFeatureFinderFromCheckpoint();
    FeatureFinderBackend GetFeatureFinderBackend() const;
    void SetFeatureFinderBackend(FeatureFinderBackend v);

private:
    void Initialize(int width, int height, void *nativeWindow, bool UseSensoCursor, GpuMode gpuMode);
    void Uninitialize();

    void SaveCurPos();

    // Keeps track of what has changed and what hasn't since the last draw
    inline void
    ChangedMakeClean()
    {
        m_ChangedWindow = m_ChangedScrn = m_ChangedIterations = false;
    }
    inline void
    ChangedMakeDirty()
    {
        m_ChangedWindow = m_ChangedScrn = m_ChangedIterations = true;
    }
    inline bool
    ChangedIsDirty() const
    {
        return (m_ChangedWindow || m_ChangedScrn || m_ChangedIterations);
    }
    inline bool
    ChangedItersOnly() const
    {
        return (m_ChangedIterations && !(m_ChangedScrn || m_ChangedWindow));
    }

    template <typename IterType>
    void CalcFractalTypedIter(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    void FillCoord(const HighPrecision &src, MattQFltflt &dest);
    void FillCoord(const HighPrecision &src, MattQDbldbl &dest);
    void FillCoord(const HighPrecision &src, MattDbldbl &dest);
    void FillCoord(const HighPrecision &src, double &dest);
    void FillCoord(const HighPrecision &src, HDRFloat<float> &dest);
    void FillCoord(const HighPrecision &src, HDRFloat<double> &dest);
    void FillCoord(const HighPrecision &src, MattDblflt &dest);
    void FillCoord(const HighPrecision &src, float &dest);
    void FillCoord(const HighPrecision &src, CudaDblflt<MattDblflt> &dest);
    void FillCoord(const HighPrecision &src, HDRFloat<CudaDblflt<MattDblflt>> &dest);

    template <class T> void FillGpuCoords(T &cx2, T &cy2, T &dx2, T &dy2, const CalcContext &ctx);

    template <typename IterType> void CalcAutoFractal();

    template <typename IterType, class T>
    void CalcGpuFractal(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    template <typename IterType> void CalcCpuPerturbationFractal(CalcContext &ctx);

    template <typename IterType, class T, class SubType> void CalcCpuHDR(CalcContext &ctx);

    template <typename IterType, class T, class SubType>
    void CalcCpuPerturbationFractalBLA(CalcContext &ctx);

    // HDRFloatComplex<float>* initializeFromBLA2(
    //     LAReference& laReference,
    //     HDRFloatComplex<float> dpixel,
    //     IterType& BLA2SkippedIterations,
    //     IterType& BLA2SkippedSteps);

    template <typename IterType, class SubType, PerturbExtras PExtras>
    void CalcCpuPerturbationFractalLAV2(CalcContext &ctx);

    template <typename IterType, class T, class SubType>
    void CalcGpuPerturbationFractalBLA(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    template <typename IterType, typename RenderAlg, PerturbExtras PExtras>
    void CalcGpuPerturbationFractalLAv2(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    template <typename IterType, class T, class SubType, class T2, class SubType2>
    void CalcGpuPerturbationFractalScaledBLA(RendererIndex idx, bool drawFractal, CalcContext &ctx);

    template <PngParallelSave::Type Typ>
    int SaveFractalData(std::wstring filenameBase, bool copyTheIters, SaveOverwritePolicy overwrite);
    std::unique_ptr<PngParallelSave> CreateSaveTask(PngParallelSave::Type type,
                                                    PngParallelSave::EncoderBackend backend,
                                                    std::wstring filenameBase,
                                                    bool copyTheIters,
                                                    SaveOverwritePolicy overwrite);

    std::unique_ptr<PngParallelSave> MakeSaveSnapshot(PngParallelSave::Type type,
                                                      PngParallelSave::EncoderBackend backend,
                                                      std::wstring filename,
                                                      SaveOverwritePolicy overwrite,
                                                      ItersMemoryContainer &iterations,
                                                      bool copy,
                                                      IterTypeFull limit,
                                                      PngParallelSave::ReturnIterationsFunction recycle);
    uint64_t FindTotalItersUsed();

    // True if GPU is not working / should be bypassed
    bool m_BypassGpu;
    GpuDiagnostics m_GpuDiagnostics;

    // Member Variables
    // Keep the thread identities across frames, even when LA/BLA data is replaced.
    Platform::TaskWorkers m_CpuPixelWorkers;
    Platform::TaskWorkers m_BlaWorkers;
    RefOrbitCalc m_RefOrbit;
    Formula::MpirRefOrbitCalc m_FormulaRefOrbit;
    std::string m_FormulaDetails; // copied into the frame under the calculation lock
    // Worker-owned display state. The Mandelbrot view and iteration storage
    // remain untouched during orbit navigation, including client resizes.
    std::optional<FractalShark::RefOrbitDisplay> m_OrbitView;
    const PointZoomBBConverter &
    NavigationView() const
    {
        return m_OrbitView ? m_OrbitView->View : m_Ptz;
    }
    std::unique_ptr<FeatureFinderOrchestrator> m_FeatureOrchestrator;

    std::unique_ptr<FractalSaveThreadPool> m_SavePool;

    // Defaults
    static constexpr IterTypeFull DefaultIterations = 256 * 32;
    // static constexpr IterType DefaultIterations = 256;

    std::unique_ptr<AbortMonitor> m_AbortMonitor;
    void *m_NativeWindow;

    // Holds all previous positions within the fractal.
    // Allows us to go "back."
    std::vector<PointZoomBBConverter> m_PrevPtz;

    // Describes the exact spot within the fractal
    // we are currently looking at.
    PointZoomBBConverter m_Ptz{PointZoomBBConverter::TestMode::Enabled};
    bool m_ChangedWindow{};

    // Holds the dimensions of the window onto which we are drawing.
    size_t m_ScrnWidth{}, m_ScrnHeight{};
    bool m_ChangedScrn{};

    // The maximum number of iterations to go through on a pixel
    // in an effort to determine whether the point is within the set
    // or not.
    mutable IterTypeFull m_NumIterations{};
    bool m_ChangedIterations{};

    // Antialiasing;
    // 1 = none
    // 2 = 2x2 grid average
    // 3 = 3x3 grid average
    // 4 = 4x4 grid average

    // m_GpuAntialiasing = average final colors picked
    uint32_t m_GpuAntialiasing{};

    // Iteration precision
    // 1 = precise
    // 2 = unroll inner mandel loop, so iterations are multiples of 2.
    // 3 = unroll more, multiples of 3.
    // higher = faster but less precise iteration count
    uint32_t m_IterationPrecision;

    // Render algorithm
    RenderAlgorithm m_RenderAlgorithm;
    // A lossless block directory lives outside GPUReferenceIter. Keep the
    // exact sample ABI and its PerturbExtras::Disable instantiations.
    RefOrbitStorageOptions m_OrbitStorage{};
    void NormalizeOrbitStorage();
    RenderAlgorithm AlgorithmForView(const PointZoomBBConverter &view) const;
    bool ApplyRenderAlgorithm(RenderAlgorithm algorithm, bool keepImportedReference);

    FractalPalette m_Palette;

    uint32_t InitializeGPUMemory(RendererIndex idx,
                                 bool expectedReuse,
                                 ItersMemoryContainer &itersMemory);

    void InitializeMemory();
    void SetCurItersMemory();
    int SaveSquareFractal(std::wstring filename, SaveOverwritePolicy overwrite, size_t side);
    PngParallelSave::EncoderBackend CurrentSaveBackend() const;

    void ReturnIterMemory(ItersMemoryContainer &&to_return);

    // Acquire an ItersMemoryContainer from the pool. Blocks if none available.
    ItersMemoryContainer AcquireItersMemory();

    IterTypeEnum m_IterType{IterTypeEnum::Bits32};

    // Published with RenderThreadPool::m_PublishedView. Its layout can differ
    // from the requested layout until the next successful calculation.
    ItersMemoryContainer m_CurIters;
    std::mutex m_ItersMemoryStorageLock;
    std::condition_variable m_ItersMemoryStorageCV;
    std::vector<ItersMemoryContainer> m_ItersMemoryStorage;

    // Reference compression
    int32_t m_CompressionExp[static_cast<size_t>(CompressionError::Num)];
    HighPrecision m_CompressionError[static_cast<size_t>(CompressionError::Num)];

    // GPU rendering
    std::unique_ptr<Formula::Kernel> m_Formula;
    std::array<GPURenderer, NumRenderers> m_Renderers;

    GPURenderer &
    GetRenderer(RendererIndex idx)
    {
        return m_Renderers[static_cast<size_t>(idx)];
    }

    const GPURenderer &
    GetRenderer(RendererIndex idx) const
    {
        return m_Renderers[static_cast<size_t>(idx)];
    }

    // Repaint flag (controls whether rendering produces visible output)
    std::atomic<bool> m_Repaint{true};

    // Benchmarking
    mutable BenchmarkDataCollection m_BenchmarkData;

    void MessageBoxCudaError(uint32_t err, const char *file, int line);

    LAParameters m_LAParameters;

    const uint64_t m_CommitLimitInBytes;
    const bool m_HostOwnedGlPresentation = false;
    const GpuMode m_GpuMode;

    // The menu can read this session setting while a worker prepares a zoom.
    std::atomic<FractalShark::FeatureAutoZoomSpeed> m_FeatureAutoZoomSpeed{
        FractalShark::DefaultFeatureAutoZoomSpeed};

    // Async render thread pool
    std::unique_ptr<RenderThreadPool> m_RenderPool;
};

} // namespace FractalShark
