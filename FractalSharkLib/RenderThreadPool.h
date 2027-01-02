#pragma once

#include "BenchmarkData.h"
#include "FeatureAutoZoomPlayback.h"
#include "FeatureFinder/FeatureFinderMode.h"
#include "GPU_Types.h"
#include "ItersMemoryContainer.h"
#include "LAParameters.h"
#include "OpenGLContext.h"
#include "PointZoomBBConverter.h"
#include "RefOrbit/RefOrbitDetails.h"
#include "RefOrbit/RefOrbitProgress.h"
#include "RenderAlgorithm.h"
#include "RenderDetails.h"
#include "RenderOverlaySnapshot.h"
#include "SaveResult.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace FractalShark::Tests {
class RenderOverlayTestAccess;
}

namespace FractalShark {

class Fractal;
class GPURenderer;
class PngParallelSave;

} // namespace FractalShark
namespace FractalShark {
class NvencMovieEncoder;
}

namespace FractalShark {

enum class RenderPresentationMode {
    Immediate,
    PacedAnimation,
};

// The next repaint toggle either pauses the display or resumes with exactly one action.
enum class RepaintAction { Pause, Redraw, Recolor, Render };

enum class RenderWorkMode {
    Render,
    MutationOnly,
    AutomaticSetting,
    RefreshOverlay,
    ToggleRepainting,
    RecolorCurrentFrame,
    ShowReferenceOrbit,
    ShowMandelbrot,
    OrbitNavigation,
    RenderToPng,
};

// Overlay commands update only their own layers on the last completed view.
enum class OverlayChange { ClearFeatures, Search, References };

// A headless request has one owner: queue -> renderer worker -> PNG worker.
// The promise survives until PNG publication, while a discarded request resolves
// as failed so cancellation cannot leave a caller waiting forever.
struct RenderPngWork {
    std::wstring Filename;
    SaveOverwritePolicy Overwrite;
    std::function<bool()> Cancelled;
    uint64_t PreparationOrder = 0;
    uint64_t NumIterations = 0;
    uint64_t MaxIterations = 0;
    PaletteMapping Mapping{};
    uint32_t PaletteDepth = 0;
    bool CpuEncoder = false;
    std::vector<Color16> Palette;
    FractalShark::NvencMovieEncoder *Video = nullptr;
    size_t Surface = 0;
    std::optional<std::promise<SaveResult>> Completion{std::in_place};
    void RunSave(PngParallelSave &save);
    ~RenderPngWork()
    {
        if (Completion) {
            Complete({SaveOutcome::Failed, Filename, 0, "Render cancelled before frame delivery"});
        }
    }
    void
    Complete(SaveResult result)
    {
        auto promise = std::move(*Completion);
        Completion.reset();
        promise.set_value(std::move(result));
    }
    void
    Fail(std::exception_ptr error)
    {
        auto promise = std::move(*Completion);
        Completion.reset();
        promise.set_exception(std::move(error));
    }
};

// Value-only diagnostics travel with the pixels. No pointers into the
// reference cache, mutable timers or configuration survive a calculation.
struct RenderFacts {
    uint64_t PaletteRotation{};
    RenderAlgorithm Algorithm;
    RefOrbitStorageMode Storage{};
    IterTypeEnum IterType{};
    bool AutoPixels{};
    bool FormulaPerturbation{};
    std::string FormulaDetails;
    FractalShark::RefOrbitDecision ReferencePlan;
    std::optional<RefOrbitDetails> Reference;
    std::optional<LAParameters> Table;
    size_t Width{}, Height{};
    uint32_t Antialiasing{}, PaletteDepth{};
    uint64_t CoordinateBits{}, PolicyBits{};
    uint64_t OverallMs{}, PixelMs{}, SaveMs{}, LoadMs{}, FeatureMs{}, RefinementMs{};
    FeatureFinderExecution LastRefinement{};
    std::optional<FeatureFinderHierarchicalStats> LastHierarchicalFeatureFinder;
    bool Recolored{};
    bool Progressive{};
};

struct PresentedViewState {
    PointZoomBBConverter Ptz;
    IterTypeFull NumIterations;
    uint64_t DisplayEpoch{};
    bool OrbitView{};
    RenderFacts Facts{};
};

// A recalculation hotkey owns its result until retirement. Cancellation
// and queue teardown deliver an empty result rather than a previous frame.
struct RenderDetailsRequest {
    std::promise<std::optional<PresentedViewState>> Completion;
    std::optional<PresentedViewState> Result;
    ~RenderDetailsRequest() { Completion.set_value(std::move(Result)); }
};

struct RenderWorkItem {
    RenderWorkMode WorkMode = RenderWorkMode::Render;
    std::unique_ptr<RenderPngWork> Png;
    std::unique_ptr<RenderDetailsRequest> Details;
    RenderFacts Facts;
    // Another worker can launch before this one finishes readback.
    BenchmarkData OverallTimer, PixelTimer;
    bool Navigation{};
    uint64_t DisplayEpoch{};
    std::optional<size_t> OrbitGeneration;
    bool
    DisplayBarrier() const
    {
        return WorkMode == RenderWorkMode::ShowReferenceOrbit ||
               WorkMode == RenderWorkMode::ShowMandelbrot || WorkMode == RenderWorkMode::OrbitNavigation;
    }

    bool
    HasPresentationSequence() const
    {
        return WorkMode != RenderWorkMode::MutationOnly &&
               WorkMode != RenderWorkMode::AutomaticSetting && WorkMode != RenderWorkMode::RenderToPng;
    }

    // Settings must be observed by the next navigation. An overlay or
    // recolor needs the preceding frame's completed readback and publication.
    bool
    Exclusive() const
    {
        return (WorkMode != RenderWorkMode::Render && WorkMode != RenderWorkMode::RenderToPng) ||
               static_cast<bool>(TryCommand);
    }

    // Human-readable description shown in the console queue log.
    std::string OperationName;

    // Monotonic operation identifier shared by renders and mutations.
    uint64_t OperationId = 0;

    // Monotonic sequence number assigned at enqueue time
    uint64_t SequenceNumber;

    // Location / zoom — always snapshotted from m_Ptz after command execution.
    PointZoomBBConverter Ptz{PointZoomBBConverter::TestMode::Enabled};

    // Algorithm
    RenderAlgorithm Algorithm;

    // Iteration config
    IterTypeEnum IterType;
    IterTypeFull NumIterations;
    uint32_t IterationPrecision;

    // Screen dimensions
    size_t ScrnWidth;
    size_t ScrnHeight;

    // GPU antialiasing (1=none, 2=4x, 3=9x, 4=16x)
    uint32_t GpuAntialiasing;

    // Captured under the calculation lock, then copied into produced frames.
    FractalShark::RenderOverlaySnapshot Overlay;

    // Changed flags
    bool ChangedWindow;
    bool ChangedScrn;
    bool ChangedIterations;

    // Back-pointer to Fractal for reference orbit access (not snapshotted).
    // Potential race deferred to future work.
    Fractal *FractalPtr;

    // Pre-render command: executed by the worker under m_CalcFractalMutex
    // before CalcFractal.  Use this to mutate Fractal state from the worker
    // thread instead of the UI thread, avoiding data races.
    // When set, the worker re-snapshots state after executing the command.
    std::function<void(Fractal &)> Command;
    std::move_only_function<bool(Fractal &)> TryCommand;
    OverlayChange OverlayAction{};

    // When true (default), this render item can be superseded by a newer
    // enqueue — the older queued item is discarded.  Set to false for
    // pipelined renders (AutoZoomer) that must all execute.
    bool Supersedable = true;

    // Generation number stamped at enqueue time.  Workers skip items
    // whose generation is older than the latest enqueued supersedable item.
    uint64_t EnqueueGeneration = 0;

    // Paced animation frames retain normal rendering behavior but final
    // frames are presented at an adaptive cadence.  PresentationGroup separates
    // consecutive animations so each one receives its own pre-roll.
    RenderPresentationMode PresentationMode = RenderPresentationMode::Immediate;
    uint64_t PresentationGroup = 0;
    std::optional<FractalShark::FeatureAutoZoomFrame> FeatureZoom;

    // Ordinary user renders clear a stale abort before starting.  Autozoom
    // clears once at startup, then preserves a live abort across its frames.
    bool ResetStopCalculatingBeforeRender = true;

    // Promise to signal job completion
    std::shared_ptr<std::promise<void>> CompletionPromise;
};

// A rendered frame produced by a worker thread.
// Contains owned color data ready for GL texture upload.
struct RenderFrame {
    // Sequence number matching the originating RenderWorkItem
    uint64_t SequenceNumber;

    // Owned color buffer (RGBA16)
    std::unique_ptr<Color16[]> ColorData;

    // Dimensions of the color buffer
    size_t OutputWidth;
    size_t OutputHeight;

    // True if this is a progressive (partial) frame
    bool IsProgressive;

    // True if this is the final (complete) frame for this sequence
    bool IsFinal;

    // Distinguish an intentional (possibly empty) overlay replacement
    // from the tombstone that merely retires a cancelled sequence.
    bool ReplaceOverlay{};

    RenderPresentationMode PresentationMode;
    uint64_t PresentationGroup;
    std::optional<FractalShark::FeatureAutoZoomFrame> FeatureZoom;
    std::chrono::steady_clock::time_point ReadyAt{};

    // An ordered, unpaced control event has no pixels and leaves the last
    // displayed view intact. It survives cancellation of the zoom group.
    std::optional<FractalShark::FeatureOverlayVisibility> FeatureOverlayChange;
    std::optional<PresentedViewState> ViewState;

    // A preview shares the sequence of its eventual frame, never its pixels.
    std::unique_ptr<FractalShark::RefOrbitProgressFrame> Progress;

    FractalShark::RenderOverlaySnapshot Overlay;

    // Actual allocation size of ColorData (may be larger than
    // OutputWidth*OutputHeight due to GPU block-rounding).
    size_t BufferPixelCount;
};

struct RenderFrameInfo {
    RenderPresentationMode PresentationMode;
    uint64_t PresentationGroup;
    std::optional<FractalShark::FeatureAutoZoomFrame> FeatureZoom;
    bool IsProgressive;
    bool IsFinal;
};

struct PacedFrameBuffer {
    size_t Count{};
    std::chrono::steady_clock::duration MeanInterval{};
};

// Manages checkout/return of GPURenderer instances from the Fractal's
// m_Renderers array. Workers acquire a renderer for the duration of a
// job and release it when done.
class RendererPool {
public:
    RendererPool();

    // Initialize with pointers to the Fractal's renderer array.
    // Called once during RenderThreadPool construction.
    void Initialize(GPURenderer *renderers, size_t count);

    // Acquire a free renderer. Blocks if all are in use.
    // Returns the RendererIndex of the acquired renderer.
    RendererIndex Acquire();

    // Release a previously acquired renderer back to the pool.
    void Release(RendererIndex idx);

private:
    std::mutex m_Mutex;
    std::condition_variable m_CV;
    std::vector<bool> m_Available;
    GPURenderer *m_Renderers;
    size_t m_Count;
};

// Handle returned by Enqueue. Callers can optionally Wait() for completion.
class RenderJobHandle {
public:
    RenderJobHandle() = default;
    explicit RenderJobHandle(std::shared_future<void> future);

    // Block until the job completes.
    void Wait();

    // Check if the job is done without blocking.
    bool IsReady() const;

private:
    std::shared_future<void> m_Future;
};

// Thread-safe queue of completed frames, supporting ordered retrieval.
class FrameCompletionQueue {
public:
    FrameCompletionQueue();

    // Push a completed frame (progressive or final).
    void Push(RenderFrame frame);

    // Try to pop the next frame in sequence order.
    // Returns true and fills 'frame' if the next expected frame is available.
    // expectedSeqNum: the sequence number the consumer expects next.
    // If progressive frames for expectedSeqNum are available, returns those first.
    // When a final frame for expectedSeqNum is returned, consumer should advance.
    bool TryPopNextInOrder(uint64_t expectedSeqNum, RenderFrame &frame);

    // Inspect the next frame without removing it.  Used by the presenter
    // to defer paced final frames while keeping progressive frames immediate.
    bool TryPeekNextInOrder(uint64_t expectedSeqNum, RenderFrameInfo &frameInfo);

    // Count consecutive completed paced-animation steps beginning at
    // expectedSeqNum.  Progressive frames do not affect the count.
    PacedFrameBuffer InspectPacedBuffer(uint64_t expectedSeqNum, uint64_t presentationGroup);

    // Discard unpresented frames from an aborted paced animation and
    // replace each affected sequence with one tombstone.
    void CancelPacedAnimation(uint64_t presentationGroup);

    void PushTombstone(uint64_t sequenceNumber);

    // Wait until at least one frame for expectedSeqNum (or newer) is available, or shutdown.
    // Returns false on shutdown.
    bool WaitForFrame(uint64_t expectedSeqNum);

    // Wait until a frame for exactly seqNum is available, or shutdown.
    // Unlike WaitForFrame, does NOT wake for newer sequences.
    // Returns false on shutdown.
    bool WaitForFrameExact(uint64_t seqNum);

    // Wait for queue activity or a pacing deadline.  changeGeneration must
    // come from GetChangeGeneration() before checking presentation readiness.
    bool WaitForChangeUntil(uint64_t changeGeneration, std::chrono::steady_clock::time_point deadline);

    uint64_t GetChangeGeneration();

    // If the expected sequence is missing, advance expectedSeqNum to the
    // next available sequence in the queue.  Purges orphaned older frames.
    // Returns true if a sequence was found, false if queue is empty.
    bool SkipToNextAvailable(uint64_t &expectedSeqNum);

    // Signal shutdown to unblock any waiting consumers.
    void Shutdown();

    // Wake the consumer for an overlay-only repaint (no new frame).
    // Thread-safe: can be called from the UI thread.
    void NotifyOverlay();

    // Check and clear the overlay-dirty flag.  Called by the consumer
    // after waking to distinguish overlay wakeups from frame wakeups.
    bool ConsumeOverlayDirty();

private:
    void PushTombstoneLocked(uint64_t sequenceNumber);

    std::mutex m_Mutex;
    std::condition_variable m_CV;

    // Frames stored by sequence number. Each sequence can have
    // multiple progressive frames and one final frame.
    std::deque<RenderFrame> m_Frames;
    std::unordered_set<uint64_t> m_CancelledPresentationGroups;

    uint64_t m_ChangeGeneration = 0;
    bool m_ShutdownFlag;

    // Set by NotifyOverlay(), cleared by ConsumeOverlayDirty().
    // Protected by m_Mutex to share the same CV without missed wakeups.
    bool m_OverlayDirty = false;
};

// The main render thread pool. Owns 4 worker threads and a GL consumer thread.
// Replaces the old CalcFractal → DrawFractal → WaitForDrawFractal path.
class RenderThreadPool {
public:
    RenderThreadPool(Fractal *fractal, void *nativeWindow, bool hostOwnedGlPresentation = false);
    ~RenderThreadPool();

    // Enqueue a render job. Returns a handle for optional waiting.
    // Captures a snapshot of render state at call time.
    RenderJobHandle Enqueue(RenderWorkItem item);
    RenderJobHandle EnqueueDisplay(bool orbitView);
    RenderJobHandle EnqueueOverlay(std::string_view name,
                                   OverlayChange action,
                                   std::function<void(Fractal &)> command);
    RenderJobHandle EnqueueAutomaticSetting(std::string_view name,
                                            std::function<void(Fractal &)> command);
    RenderJobHandle EnqueueRepaintToggle();
    RenderJobHandle EnqueueIfChanged(std::string_view name,
                                     std::move_only_function<bool(Fractal &)> command,
                                     bool resetStopBeforeRender);
    bool
    OrbitViewRequested() const noexcept
    {
        return m_OrbitViewRequested.load();
    }
    bool
    CanShowReferenceOrbit() const noexcept
    {
        return m_HasOrbit.load();
    }
    std::future<SaveResult> EnqueueRenderToPng(std::string_view operationName,
                                               std::function<void(Fractal &)> prepare,
                                               std::wstring filename,
                                               SaveOverwritePolicy overwrite,
                                               std::function<bool()> cancelled);

    // Enqueue a render-only job for the Fractal's current state.
    std::future<SaveResult> EnqueueMovieSurface(std::function<void(Fractal &)> prepare,
                                                FractalShark::NvencMovieEncoder &encoder,
                                                size_t surface,
                                                std::function<bool()> cancelled);
    RenderJobHandle EnqueueRender(std::string_view operationName);

    // Enqueue a command that mutates Fractal state, then renders.
    // The command lambda runs on a worker thread under m_CalcFractalMutex.
    // After the command, the worker snapshots state and renders.
    RenderJobHandle EnqueueCommand(
        std::string_view operationName,
        std::function<void(Fractal &)> cmd,
        bool supersedable = true,
        RenderPresentationMode presentationMode = RenderPresentationMode::Immediate,
        uint64_t presentationGroup = 0,
        bool resetStopCalculatingBeforeRender = true);

    // Enqueue a palette mutation and rebuild the current frame from
    // m_CurIters without recalculating fractal geometry.
    RenderJobHandle EnqueueRecolorCurrentFrame(std::string_view operationName,
                                               std::function<void(Fractal &)> cmd,
                                               RenderPresentationMode presentationMode,
                                               uint64_t presentationGroup);

    // Allocate an identity for a paced animation.  The presenter resets
    // pre-roll state whenever it sees a new group.
    uint64_t BeginPacedAnimation();
    void StartPaletteRotation();
    void FreezePaletteRotation();

    RenderJobHandle EnqueueFeatureZoomStep(std::function<void(Fractal &)> command,
                                           uint64_t presentationGroup,
                                           FractalShark::FeatureAutoZoomFrame step);
    void QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility visibility);

    // Abort queued, buffered, and in-flight work for one paced animation.
    void CancelPacedAnimation(uint64_t presentationGroup);

    std::optional<PresentedViewState> GetLastPresentedView() const;
    std::optional<PresentedViewState> GetCurrentSettings() const;
    RenderDetailsReport DescribeDisplayed() const;
    std::string AutoReferenceLabel() const;
    std::future<std::optional<PresentedViewState>> RecalculateForDetails(
        std::string_view operationName, std::function<void(Fractal &)> command);

    // Enqueue a mutation-only command: executes the lambda under the lock
    // but does NOT trigger CalcFractal or frame production.
    // Use for settings changes that take effect on the next render.
    RenderJobHandle EnqueueMutation(std::string_view operationName, std::function<void(Fractal &)> cmd);

    // Shutdown the pool and join all threads.
    void Shutdown();

    // Wait for all queued and in-flight work items to complete.
    // Returns once no workers are processing and the queue is empty.
    void Drain();

    // Wake the GL consumer to redraw the last presented frame without
    // enqueuing a new fractal calculation.
    void RequestOverlayRepaint();

    // Host-owned GL presentation mode (Linux GUI).  When the pool was
    // constructed with hostOwnedGlPresentation=true, no internal GL
    // consumer thread is started; the host's main loop is expected to
    // call TryPresentTick() each tick to upload the next ready frame and
    // present it on the GL context the host owns.  Returns true if a frame
    // was uploaded to GL (host should compose its overlay + swap),
    // false if no frame was ready.  No-op (returns false) when the
    // pool owns its own consumer thread.
    bool TryPresentTick(OpenGlContext &glContext);

    // Host-owned GL presentation mode only.  Returns the remaining wait
    // until a deferred paced frame becomes eligible for presentation.
    std::optional<std::chrono::milliseconds> GetTimeUntilNextPresentation() const;
    void WaitForHostPresentation(std::chrono::milliseconds idleTimeout);

    // Host-owned GL presentation mode only.  Re-uploads the most
    // recently rendered frame to GL.  Used for overlay-only repaints
    // when no new fractal frame is available (e.g. user is hovering
    // a popup with no fractal updates in flight).  Returns false if
    // no cached frame exists yet.
    bool RepresentLastFrame(OpenGlContext &glContext);

    // Update the drag-zoom selection rectangle overlay.
    // active=false hides it.  Thread-safe: called from the UI thread.
    void SetDragRect(bool active, int x0, int y0, int x1, int y1);

private:
    // Headless regression tests consume the same completed frames as GL presentation.
    friend class Tests::RenderOverlayTestAccess;
    friend class Fractal;

    // Fractal replaces or directly fills the retained buffer during a
    // serialized mutation or after Drain(). Keep its provenance with it.
    void InvalidatePublishedIters();
    void RememberDirectIters(std::optional<size_t> orbitGeneration);

    static constexpr size_t NumWorkers = NumRenderers;
    static constexpr auto PacedAnimationPreRollTimeout = std::chrono::milliseconds(500);
    static constexpr auto PacedAnimationFrameInterval = std::chrono::milliseconds(100);

    // Pre-seed enough buffers to cover in-flight frames across all workers
    // plus progressive frames queued for the GL consumer.
    static constexpr size_t PreSeedCount = 2 * NumRenderers;

    // Worker thread entry point
    void WorkerLoop(size_t workerIndex);

    // GL consumer thread entry point
    void GlConsumerLoop();

    // Dequeue the next work item. Blocks until available or shutdown.
    // Returns false on shutdown.
    bool DequeueWorkItem(RenderWorkItem &item);
    bool CanStartWork(const RenderWorkItem &next) const;

    // Produce a RenderFrame from the current renderer state and push to completion queue.
    // Uses the worker's local ItersMemoryContainer, not the shared m_CurIters.
    // Returns true if a frame was pushed, false on early-out (dimension mismatch, error, etc.).
    bool ProduceFrame(const RenderWorkItem &item,
                      RendererIndex rendererIdx,
                      ItersMemoryContainer &workerIters,
                      bool isFinal);

    class WorkerJobScope;

    struct WorkerRenderResult {
        bool FinalFramePushed = false;
        bool CompletedFramePushed = false;
    };

    void ExecuteMutationOnly(const RenderWorkItem &item);
    bool ExecuteRecolorCurrentFrame(RenderWorkItem &item, RendererIndex rendererIdx);
    bool ShouldSkipRender(const RenderWorkItem &item) const;
    WorkerRenderResult RenderWorkerItem(RenderWorkItem &item,
                                        RendererIndex rendererIdx,
                                        ItersMemoryContainer &workerIters,
                                        std::mutex &workerMutex,
                                        std::condition_variable &workerCV);
    void PublishCompletedIters(Fractal &fractal,
                               ItersMemoryContainer &workerIters,
                               const RenderWorkItem &item);
    bool ExecuteDisplay(RenderWorkItem &item);
    void AbortAfterWorkerException(const std::exception &e, const char *file, int line);

    // Push a tombstone (empty IsFinal) frame so the GL consumer can advance
    // past the given sequence number.
    void PushTombstone(uint64_t sequenceNumber);

    void RefreshOverlay(const RenderWorkItem &item);
    void PushOverlay(const RenderWorkItem &item);
    void ApplyAutomaticSetting(const RenderWorkItem &item);
    RepaintAction ToggleRepainting(RenderWorkItem &item);

    enum class CalcRenderResult {
        Rendered,
        Cancelled,
        Failed,
    };

    // Run CalcFractal under m_CalcFractalMutex.
    // If item.Command is set, executes it first, then re-snapshots state.
    // Sets dirty flags from the work item and calls CalcFractal with a
    // CalcContext backed by workerIters.
    CalcRenderResult RunCalcFractal(Fractal *fractal,
                                    RenderWorkItem &item,
                                    RendererIndex rendererIdx,
                                    ItersMemoryContainer &workerIters);

    // Wait for GPU compute to finish, producing progressive frames periodically.
    void WaitForGpuAndProduceProgressiveFrames(Fractal *fractal,
                                               GPURenderer &renderer,
                                               const RenderWorkItem &item,
                                               RendererIndex rendererIdx,
                                               ItersMemoryContainer &workerIters,
                                               std::mutex &workerMutex,
                                               std::condition_variable &workerCV);

    // Upload a RenderFrame to the GL context as a textured quad.
    // If persistTexOut is non-null (hardware path), stores the new texture
    // ID there (caller owns lifetime) and does NOT delete it after drawing.
    // Deletes the old *persistTexOut first if non-zero.
    void RenderFrameToGL(OpenGlContext &glContext,
                         const RenderFrame &frame,
                         unsigned int *persistTexOut = nullptr);

    // Redraw the last persistent texture as a fullscreen quad (hardware path).
    void RedrawLastTexture(OpenGlContext &glContext, unsigned int texId, size_t width, size_t height);

    // Draw the drag-zoom selection rectangle overlay using GL_INVERT.
    // Reads drag rect state under m_DragRectMutex.  frameHeight is needed
    // to flip Y from screen coords (top=0) to GL coords (bottom=0).
    void DrawDragRectOverlay(size_t frameHeight);

    // Snapshot current Fractal state into a RenderWorkItem.
    void RefreshSnapshot(RenderWorkItem &item) const;
    void RememberSettings(const PresentedViewState &view);
    bool PreviewIsCurrent(uint64_t displayEpoch, uint64_t enqueueGeneration) const;
    bool PreparePreview(RenderFrame &frame);
    bool RefreshPreviewStatus();
    void ForgetPreview();
    RenderWorkItem SnapshotCurrentState() const;

    void LogOperationEvent(const RenderWorkItem &item,
                           std::string_view event,
                           size_t pendingCount,
                           const char *file,
                           int line);

    bool IsPresentationReady(uint64_t expectedSeqNum,
                             const RenderFrameInfo &frameInfo,
                             std::chrono::steady_clock::time_point now);
    void RecordPresentedFrame(const RenderFrame &frame, std::chrono::steady_clock::time_point now);
    static std::chrono::milliseconds GetPacedAnimationFrameInterval(size_t bufferedFrames);
    void ResetPacedAnimationState();
    bool IsPacedAnimationCancelled(const RenderWorkItem &item) const;

    Fractal *m_Fractal;
    void *m_NativeWindow;

    // Work queue
    std::mutex m_WorkQueueMutex;
    std::condition_variable m_WorkQueueCV;
    std::deque<RenderWorkItem> m_WorkQueue;
    // A due render receives a sequence only when admitted. Until then,
    // ordinary commands can run and a real render can consume the changes.
    static constexpr auto SettingDelay = std::chrono::milliseconds{200};
    std::optional<std::chrono::steady_clock::time_point> m_SettingDeadline;
    // Writers hold the calculation mutex. The menu can sample the pending work
    // without waiting for a render. Only suppressed requests affect resume.
    std::atomic<RepaintAction> m_PendingRepaint{RepaintAction::Redraw};
    // Barriers are admitted by the queue only when all earlier work has retired.
    bool m_ExclusiveBusy{};
    // Held from dequeue through readback and renderer release. Only live
    // feature steps contend for this slot. Movie submissions stay parallel.
    bool m_FeatureZoomBusy{};
    std::atomic<bool> m_OrbitViewRequested{false}, m_HasOrbit{false};
    std::atomic<uint64_t> m_DisplayEpoch{0};
    // Published with m_CurIters under the calculation lock.
    std::optional<uint64_t> m_PublishedSequence;
    std::optional<size_t> m_OrbitGeneration;
    size_t m_PendingWidth{}, m_PendingHeight{};
    std::atomic<uint64_t> m_NextSequenceNumber;
    std::atomic<uint64_t> m_NextOperationId;
    // Renderer pool
    RendererPool m_RendererPool;

    // Serializes CalcFractal calls to avoid data races on shared Fractal state
    // (m_CurIters, changed flags, etc.). Multiple workers can compute concurrently
    // on different renderers, but CalcFractal itself modifies shared state.
    std::mutex m_CalcFractalMutex;
    // Movie preparation is FIFO, but its GPU work/saving completes independently.
    std::condition_variable m_PngPreparationCV;
    uint64_t m_NextPngOrder = 0;       // work queue mutex
    uint64_t m_NextPngPreparation = 0; // calculation mutex

    // Frame completion queue
    FrameCompletionQueue m_FrameQueue;

    // Frame buffer pool: reuse Color16[] buffers to avoid per-frame alloc/free
    std::mutex m_BufferPoolMutex;
    std::vector<std::unique_ptr<Color16[]>> m_BufferPool;
    size_t m_BufferPoolPixelCount = 0;

    std::unique_ptr<Color16[]> AcquireFrameBuffer(size_t totalPixels);
    void ReleaseFrameBuffer(std::unique_ptr<Color16[]> buffer, size_t totalPixels);

    // Threads
    std::vector<std::thread> m_Workers;
    std::thread m_GlConsumerThread;

    // Shutdown flag
    std::atomic<bool> m_ShutdownFlag;

    // In-flight job tracking for Drain()
    std::atomic<size_t> m_InFlightCount{0};
    std::mutex m_DrainMutex;
    std::condition_variable m_DrainCV;

    // Supersedable-work generation for skipping stale in-flight renders.
    // Only incremented for supersedable items.
    std::atomic<uint64_t> m_EnqueueGeneration = 0;

    std::atomic<uint64_t> m_NextPresentationGroup = 0;

    mutable std::mutex m_CancelledPresentationGroupsMutex;
    std::unordered_set<uint64_t> m_CancelledPresentationGroups;

    // Host-owned GL presentation mode (Linux GUI).  When true the pool
    // does not start m_GlConsumerThread; the host's main loop drives
    // presentation by calling TryPresentTick / RepresentLastFrame.
    const bool m_HostOwnedGlPresentation = false;

    // Host-owned mode: per-host sequence-number tracker (counterpart
    // to GlConsumerLoop's nextExpectedSeqNum local).
    uint64_t m_HostExpectedSeqNum = 0;

    // Host-owned mode: most recently uploaded frame, retained for
    // overlay-only repaints via RepresentLastFrame.  ColorData is
    // released back to the pool only when superseded by a newer frame.
    RenderFrame m_HostLastFrame{};
    // Only accessed by the active presenter (native worker or host GL thread).
    RenderFrame m_VisiblePreview{};
    std::atomic<RefOrbitPhase> m_ReferencePhase{RefOrbitPhase::Advancing};
    FractalShark::FeatureOverlayVisibility m_FeatureOverlay{
        FractalShark::FeatureOverlayVisibility::Visible};

    // Presenter-thread-only paced-animation state.  In Windows mode this
    // is owned by the GL consumer; in host-owned mode it is owned by the
    // Linux event-loop thread.
    // At most one rotation step is outstanding. A presenter schedules its
    // successor after displaying it, leaving both GUI event loops responsive.
    std::atomic<uint64_t> m_RotationGroup{0};
    void QueueRotationStep(uint64_t group);
    uint64_t m_PacedAnimationGroup = 0;
    bool m_PacedAnimationStarted = false;
    std::optional<std::chrono::steady_clock::time_point> m_PacedAnimationPreRollStart;
    std::optional<std::chrono::steady_clock::time_point> m_NextPacedPresentation;
    std::optional<FractalShark::FeatureAutoZoomPlayback> m_FeaturePlayback;
    std::mutex m_PresentationMutex;

    mutable std::mutex m_LastPresentedViewMutex;
    std::optional<PresentedViewState> m_LastPresentedView;
    std::optional<FractalShark::RefOrbitProgressInfo> m_DisplayedProgress;
    std::optional<PresentedViewState> m_CurrentSettings;
    // Owned with m_CurIters under the calculation lock for palette changes.
    std::optional<PresentedViewState> m_PublishedView;
    // The reference cache may change during export, and live features may
    // belong to a later view. Keep the screen-space annotations for these counts.
    RenderOverlaySnapshot m_PublishedOverlay;

    // --- Drag-zoom selection rectangle overlay ---
    // Written by the UI thread via SetDragRect(), read by the GL consumer.
    std::mutex m_DragRectMutex;
    bool m_DragRectActive = false;
    int m_DragRectX0 = 0;
    int m_DragRectY0 = 0;
    int m_DragRectX1 = 0;
    int m_DragRectY1 = 0;
};

} // namespace FractalShark
