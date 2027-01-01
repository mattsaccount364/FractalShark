#include "stdafx.h"
#include "Environment.h"

// clang-format off
#include "GlIncludes.h"
// clang-format on

#include "CalcContext.h"
#include "ConsoleLog.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "FractalPalette.h"
#include "FractalSharkGpuLib/NvencMovieEncoder.h"
#include "GPU_Render.h"
#include "OpenGLContext.h"
#include "PngParallelSave.h"
#include "RefOrbit/RefOrbitDrawing.h"
#include "RenderThreadPool.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <utility>

namespace FractalShark {

static void
ColorizeCpuIterations(ItersMemoryContainer &iters,
                      const FractalPalette &palette,
                      IterTypeFull numIterations,
                      IterTypeEnum iterType,
                      uint32_t gpuAntialiasing)
{

    if (!iters.m_RoundedOutputColorMemory) {
        return;
    }

    const IterTypeFull maxPossibleIters = (iterType == IterTypeEnum::Bits32)
                                              ? static_cast<IterTypeFull>(INT32_MAX - 1)
                                              : static_cast<IterTypeFull>(INT64_MAX - 1);
    const auto &colors = palette.GetHostColors();
    const auto mapping = palette.GetMapping();
    const auto aux = static_cast<uint32_t>(palette.GetAuxDepth());
    constexpr uint32_t grayLevels = 1u << 16;
    const auto factor =
        !mapping.Fitted() && numIterations <= grayLevels ? grayLevels / numIterations : 1;
    const uint32_t size = colors.empty() ? grayLevels : static_cast<uint32_t>(colors.size());
    const size_t aa = gpuAntialiasing;
    const auto samples = aa * aa;
    // Match the GPU and PNG paths. Classify and map individual AA samples
    // before averaging, with interior samples contributing black.
    auto colorize = [&](auto **rows, auto limit) {
        for (size_t y = 0; y < iters.m_OutputHeight; ++y) {
            for (size_t x = 0; x < iters.m_OutputWidth; ++x) {
                size_t red = 0, green = 0, blue = 0;
                for (size_t dy = 0; dy < aa; ++dy) {
                    for (size_t dx = 0; dx < aa; ++dx) {
                        const auto count = rows[y * aa + dy][x * aa + dx];
                        if (count >= limit)
                            continue;
                        const auto index = mapping.Index(count, size, aux, maxPossibleIters - 1);
                        const auto gray = static_cast<uint16_t>(index * factor);
                        const auto color = mapping.EscapedColor(
                            count, colors.empty() ? Color16{gray, gray, gray, 0} : colors[index]);
                        red += color.r;
                        green += color.g;
                        blue += color.b;
                    }
                }
                iters.m_RoundedOutputColorMemory[y * iters.m_OutputWidth + x] = {
                    static_cast<uint16_t>(red / samples),
                    static_cast<uint16_t>(green / samples),
                    static_cast<uint16_t>(blue / samples),
                    65535};
            }
        }
    };

    if (iterType == IterTypeEnum::Bits32) {
        colorize(iters.GetItersArray<uint32_t>(), static_cast<uint32_t>(numIterations));
    } else {
        colorize(iters.GetItersArray<uint64_t>(), static_cast<uint64_t>(numIterations));
    }
}

// ============================================================================
// RendererPool
// ============================================================================

RendererPool::RendererPool() : m_Renderers(nullptr), m_Count(0) {}

void
RendererPool::Initialize(GPURenderer *renderers, size_t count)
{
    m_Renderers = renderers;
    m_Count = count;
    m_Available.assign(count, true);
}

RendererIndex
RendererPool::Acquire()
{
    std::unique_lock lk(m_Mutex);
    m_CV.wait(lk, [this] {
        return std::any_of(m_Available.begin(), m_Available.end(), [](bool v) { return v; });
    });

    for (size_t i = 0; i < m_Count; ++i) {
        if (m_Available[i]) {
            m_Available[i] = false;
            return static_cast<RendererIndex>(i);
        }
    }

    // Should never reach here
    return RendererIndex::Renderer0;
}

void
RendererPool::Release(RendererIndex idx)
{
    {
        std::lock_guard lk(m_Mutex);
        m_Available[static_cast<size_t>(idx)] = true;
    }
    m_CV.notify_one();
}

// ============================================================================
// RenderJobHandle
// ============================================================================

RenderJobHandle::RenderJobHandle(std::shared_future<void> future) : m_Future(std::move(future)) {}

void
RenderJobHandle::Wait()
{
    if (m_Future.valid()) {
        m_Future.get();
    }
}

bool
RenderJobHandle::IsReady() const
{
    if (!m_Future.valid()) {
        return true;
    }
    return m_Future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

// ============================================================================
// FrameCompletionQueue
// ============================================================================

void
RenderPngWork::RunSave(PngParallelSave &save)
{
    // The save worker must report errors through the same future as the render
    // worker. Complete consumes the promise, so never attempt a second delivery.
    try {
        Complete(save.Run());
    } catch (...) {
        if (Completion)
            Fail(std::current_exception());
    }
}

FrameCompletionQueue::FrameCompletionQueue() : m_ShutdownFlag(false) {}

void
FrameCompletionQueue::Push(RenderFrame frame)
{
    std::unique_lock lk(m_Mutex);

    if (frame.PresentationMode == RenderPresentationMode::PacedAnimation && frame.IsFinal) {
        m_CV.wait(lk, [this, &frame] {
            if (m_ShutdownFlag || m_CancelledPresentationGroups.contains(frame.PresentationGroup)) {
                return true;
            }

            const auto bufferedFrames = std::ranges::count_if(m_Frames, [](const RenderFrame &queued) {
                return queued.PresentationMode == RenderPresentationMode::PacedAnimation &&
                       queued.IsFinal;
            });
            if (std::cmp_less(bufferedFrames, FractalShark::PacedAnimationBufferFrames)) {
                return true;
            }

            // A slow earlier CUDA step must never wait behind later
            // completed steps: presentation cannot advance past the gap.
            return std::ranges::any_of(m_Frames, [&](const RenderFrame &queued) {
                return queued.PresentationMode == RenderPresentationMode::PacedAnimation &&
                       queued.IsFinal && frame.SequenceNumber < queued.SequenceNumber;
            });
        });
    }

    if (m_ShutdownFlag) {
        return;
    }

    if (frame.PresentationMode == RenderPresentationMode::PacedAnimation &&
        m_CancelledPresentationGroups.contains(frame.PresentationGroup)) {
        PushTombstoneLocked(frame.SequenceNumber);
        lk.unlock();
        m_CV.notify_all();
        return;
    }

    // A stalled presenter needs only the latest density. A regular frame
    // (even a partial Mandelbrot frame) permanently ends preview for this
    // sequence. Other sequences and paced animation ordering are untouched.
    if (frame.Progress && std::ranges::any_of(m_Frames, [&](const RenderFrame &queued) {
            return queued.SequenceNumber == frame.SequenceNumber && !queued.Progress;
        }))
        return;
    std::erase_if(m_Frames, [&](const RenderFrame &queued) {
        return queued.SequenceNumber == frame.SequenceNumber && queued.Progress;
    });
    m_Frames.push_back(std::move(frame));
    ++m_ChangeGeneration;
    lk.unlock();
    m_CV.notify_all();
}

bool
FrameCompletionQueue::TryPopNextInOrder(uint64_t expectedSeqNum, RenderFrame &frame)
{
    std::unique_lock lk(m_Mutex);

    for (auto it = m_Frames.begin(); it != m_Frames.end(); ++it) {
        if (it->SequenceNumber == expectedSeqNum) {
            frame = std::move(*it);
            m_Frames.erase(it);
            ++m_ChangeGeneration;
            lk.unlock();
            m_CV.notify_all();
            return true;
        }
    }

    return false;
}

bool
FrameCompletionQueue::TryPeekNextInOrder(uint64_t expectedSeqNum, RenderFrameInfo &frameInfo)
{
    std::lock_guard lk(m_Mutex);

    for (const auto &frame : m_Frames) {
        if (frame.SequenceNumber == expectedSeqNum) {
            frameInfo.PresentationMode = frame.PresentationMode;
            frameInfo.PresentationGroup = frame.PresentationGroup;
            frameInfo.FeatureZoom = frame.FeatureZoom;
            frameInfo.IsProgressive = frame.IsProgressive;
            frameInfo.IsFinal = frame.IsFinal;
            return true;
        }
    }

    return false;
}

PacedFrameBuffer
FrameCompletionQueue::InspectPacedBuffer(uint64_t expectedSeqNum, uint64_t presentationGroup)
{
    std::lock_guard lk(m_Mutex);

    PacedFrameBuffer buffer;
    std::chrono::steady_clock::time_point first{}, last{};
    for (uint64_t sequenceNumber = expectedSeqNum;; ++sequenceNumber) {
        const auto it = std::ranges::find_if(m_Frames, [&](const RenderFrame &frame) {
            return frame.SequenceNumber == sequenceNumber &&
                   frame.PresentationMode == RenderPresentationMode::PacedAnimation &&
                   frame.PresentationGroup == presentationGroup && frame.IsFinal;
        });
        if (it == m_Frames.end()) {
            break;
        }
        if (buffer.Count == 0)
            first = it->ReadyAt;
        last = it->ReadyAt;
        ++buffer.Count;
    }

    // Only serialized feature frames carry completion timestamps. Their
    // first-to-last spacing excludes the cost of preparing the reference.
    if (buffer.Count > 1 && last > first)
        buffer.MeanInterval = (last - first) / static_cast<int64_t>(buffer.Count - 1);
    return buffer;
}

void
FrameCompletionQueue::PushTombstoneLocked(uint64_t sequenceNumber)
{
    if (m_ShutdownFlag) {
        return;
    }

    std::erase_if(m_Frames, [sequenceNumber](const RenderFrame &queued) {
        return queued.SequenceNumber == sequenceNumber && queued.Progress;
    });
    const auto alreadyQueued = std::ranges::any_of(m_Frames, [sequenceNumber](const RenderFrame &f) {
        return f.SequenceNumber == sequenceNumber && f.IsFinal;
    });
    if (alreadyQueued) {
        return;
    }

    RenderFrame skipFrame{};
    skipFrame.SequenceNumber = sequenceNumber;
    skipFrame.IsFinal = true;
    m_Frames.push_back(std::move(skipFrame));
    ++m_ChangeGeneration;
}

void
FrameCompletionQueue::CancelPacedAnimation(uint64_t presentationGroup)
{
    std::unique_lock lk(m_Mutex);

    m_CancelledPresentationGroups.insert(presentationGroup);

    std::unordered_set<uint64_t> cancelledSequences;
    std::erase_if(m_Frames, [&](const RenderFrame &frame) {
        if (frame.PresentationMode != RenderPresentationMode::PacedAnimation ||
            frame.PresentationGroup != presentationGroup) {
            return false;
        }

        cancelledSequences.insert(frame.SequenceNumber);
        return true;
    });

    for (const auto sequenceNumber : cancelledSequences) {
        PushTombstoneLocked(sequenceNumber);
    }

    ++m_ChangeGeneration;
    lk.unlock();
    m_CV.notify_all();
}

void
FrameCompletionQueue::PushTombstone(uint64_t sequenceNumber)
{
    std::unique_lock lk(m_Mutex);
    PushTombstoneLocked(sequenceNumber);
    lk.unlock();
    m_CV.notify_all();
}

bool
FrameCompletionQueue::WaitForFrame(uint64_t expectedSeqNum)
{
    std::unique_lock lk(m_Mutex);
    // Wake on the exact sequence or any newer frame.  If a sequence is
    // permanently lost (e.g. worker crash), newer frames will still wake
    // us so the consumer can skip forward rather than blocking forever.
    m_CV.wait(lk, [this, expectedSeqNum] {
        if (m_ShutdownFlag)
            return true;
        return std::ranges::any_of(m_Frames, [expectedSeqNum](const RenderFrame &f) {
            return f.SequenceNumber >= expectedSeqNum;
        });
    });
    return !m_ShutdownFlag;
}

bool
FrameCompletionQueue::WaitForFrameExact(uint64_t seqNum)
{
    std::unique_lock lk(m_Mutex);
    m_CV.wait(lk, [this, seqNum] {
        if (m_ShutdownFlag || m_OverlayDirty)
            return true;
        return std::ranges::any_of(
            m_Frames, [seqNum](const RenderFrame &f) { return f.SequenceNumber == seqNum; });
    });
    return !m_ShutdownFlag;
}

bool
FrameCompletionQueue::WaitForChangeUntil(uint64_t changeGeneration,
                                         std::chrono::steady_clock::time_point deadline)
{
    std::unique_lock lk(m_Mutex);
    m_CV.wait_until(lk, deadline, [this, changeGeneration] {
        return m_ShutdownFlag || m_OverlayDirty || m_ChangeGeneration != changeGeneration;
    });
    return !m_ShutdownFlag;
}

uint64_t
FrameCompletionQueue::GetChangeGeneration()
{
    std::lock_guard lk(m_Mutex);
    return m_ChangeGeneration;
}

bool
FrameCompletionQueue::SkipToNextAvailable(uint64_t &expectedSeqNum)
{
    std::lock_guard lk(m_Mutex);

    // Find the minimum sequence number >= expectedSeqNum
    uint64_t minSeq = UINT64_MAX;
    for (const auto &f : m_Frames) {
        if (f.SequenceNumber >= expectedSeqNum && f.SequenceNumber < minSeq) {
            minSeq = f.SequenceNumber;
        }
    }

    if (minSeq == UINT64_MAX) {
        return false; // No frames available
    }

    // Purge orphaned frames from lost sequences (seq < minSeq)
    std::erase_if(m_Frames, [minSeq](const RenderFrame &f) { return f.SequenceNumber < minSeq; });

    expectedSeqNum = minSeq;
    ++m_ChangeGeneration;
    m_CV.notify_all();
    return true;
}

void
FrameCompletionQueue::Shutdown()
{
    {
        std::lock_guard lk(m_Mutex);
        m_ShutdownFlag = true;
        ++m_ChangeGeneration;
    }
    m_CV.notify_all();
}

void
FrameCompletionQueue::NotifyOverlay()
{
    {
        std::lock_guard lk(m_Mutex);
        m_OverlayDirty = true;
    }
    m_CV.notify_all();
}

bool
FrameCompletionQueue::ConsumeOverlayDirty()
{
    std::lock_guard lk(m_Mutex);
    bool wasDirty = m_OverlayDirty;
    m_OverlayDirty = false;
    return wasDirty;
}

// ============================================================================
// RenderThreadPool
// ============================================================================

RenderThreadPool::RenderThreadPool(Fractal *fractal, void *nativeWindow, bool hostOwnedGlPresentation)
    : m_Fractal(fractal), m_NativeWindow(nativeWindow), m_NextSequenceNumber(0), m_NextOperationId(0),
      m_ShutdownFlag(false), m_HostOwnedGlPresentation(hostOwnedGlPresentation)
{

    m_RendererPool.Initialize(&fractal->GetRenderer(RendererIndex::Renderer0), NumRenderers);
    if (m_NativeWindow)
        RememberSettings(
            {fractal->GetPtz(),
             fractal->GetNumIterationsRT(),
             0,
             false,
             fractal->CaptureRenderFacts(fractal->GetPtz(), fractal->GetRenderAlgorithm())});

    for (size_t i = 0; i < NumWorkers; ++i) {
        m_Workers.emplace_back(&RenderThreadPool::WorkerLoop, this, i);
    }

    if (!m_HostOwnedGlPresentation) {
        m_GlConsumerThread = std::thread(&RenderThreadPool::GlConsumerLoop, this);
    }
}

RenderThreadPool::~RenderThreadPool() { Shutdown(); }

void
RenderThreadPool::LogOperationEvent(
    const RenderWorkItem &item, std::string_view event, size_t pendingCount, const char *file, int line)
{
    auto log = FractalShark::Log::LogLine(file, line);
    log << "[RenderQueue] " << event << " #" << item.OperationId << " "
        << (item.OperationName.empty() ? "unnamed operation" : item.OperationName);
    if (pendingCount != std::numeric_limits<size_t>::max()) {
        log << " (pending " << pendingCount << ')';
    }
}

std::unique_ptr<Color16[]>
RenderThreadPool::AcquireFrameBuffer(size_t totalPixels)
{
    std::lock_guard lk(m_BufferPoolMutex);
    if (!m_BufferPool.empty() && m_BufferPoolPixelCount == totalPixels) {
        auto buf = std::move(m_BufferPool.back());
        m_BufferPool.pop_back();
        return buf;
    }

    // Dimension changed or first call — pre-seed the pool so future
    // acquires hit the fast path even when the GL consumer hasn't
    // returned buffers yet (producer-consumer timing gap).
    if (m_BufferPoolPixelCount != totalPixels) {
        m_BufferPool.clear();
        m_BufferPoolPixelCount = totalPixels;
    }

    for (size_t i = 0; i < PreSeedCount; ++i) {
        m_BufferPool.push_back(std::make_unique_for_overwrite<Color16[]>(totalPixels));
    }

    // Default-init (no zero-fill) — buffer is always fully overwritten
    // by ExtractItersAndColors or memcpy before use.
    return std::make_unique_for_overwrite<Color16[]>(totalPixels);
}

void
RenderThreadPool::ReleaseFrameBuffer(std::unique_ptr<Color16[]> buffer, size_t totalPixels)
{
    std::lock_guard lk(m_BufferPoolMutex);
    if (m_BufferPoolPixelCount != totalPixels) {
        // Dimension changed — discard old buffers
        m_BufferPool.clear();
        m_BufferPoolPixelCount = totalPixels;
    }
    m_BufferPool.push_back(std::move(buffer));
}

class RenderThreadPool::WorkerJobScope {
public:
    WorkerJobScope(RenderThreadPool &pool, RenderWorkItem &item) : m_Pool(pool), m_Item(item) {}

    ~WorkerJobScope() noexcept
    {
        if (!m_CompletionSignaled && !m_Pool.m_ShutdownFlag.load()) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "WorkerJobScope: job exited without explicit completion";
            if (FractalShark::Platform::IsDebuggerAttached()) {
                FractalShark::Platform::DebugBreakpoint();
            }
        }

        if (m_RendererIdx.has_value()) {
            m_Pool.m_RendererPool.Release(*m_RendererIdx);
        }

        {
            // Pair the idle transition with Drain's wait mutex so the final
            // notification cannot arrive between its predicate check and sleep.
            std::lock_guard drainLock(m_Pool.m_DrainMutex);
            std::lock_guard queueLock(m_Pool.m_WorkQueueMutex);
            m_Pool.m_InFlightCount.fetch_sub(1);
            if (m_Item.Exclusive())
                m_Pool.m_ExclusiveBusy = false;
            if (m_Item.FeatureZoom)
                m_Pool.m_FeatureZoomBusy = false;
        }
        // The last retiring worker may have made the next barrier eligible.
        m_Pool.m_WorkQueueCV.notify_all();
        m_Pool.m_DrainCV.notify_all();
    }

    void
    SetRenderer(RendererIndex rendererIdx)
    {
        m_RendererIdx = rendererIdx;
    }

    void
    MarkFinalFramePushed()
    {
        m_FinalFramePushed = true;
    }

    void
    Complete()
    {
        if (m_CompletionSignaled) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "WorkerJobScope: Complete called more than once";
            if (FractalShark::Platform::IsDebuggerAttached()) {
                FractalShark::Platform::DebugBreakpoint();
            }
        }

        if (m_RequiresFinalFrame && !m_FinalFramePushed) {
            m_Pool.PushTombstone(m_Item.SequenceNumber);
            m_FinalFramePushed = true;
        }

        if (m_Item.CompletionPromise) {
            m_Item.CompletionPromise->set_value();
        }
        m_CompletionSignaled = true;
    }

private:
    RenderThreadPool &m_Pool;
    RenderWorkItem &m_Item;
    std::optional<RendererIndex> m_RendererIdx;
    const bool m_RequiresFinalFrame = m_Item.HasPresentationSequence();
    bool m_FinalFramePushed = false;
    bool m_CompletionSignaled = false;
};

RenderJobHandle
RenderThreadPool::EnqueueDisplay(bool orbitView)
{
    RenderWorkItem item{};
    item.WorkMode = orbitView ? RenderWorkMode::ShowReferenceOrbit : RenderWorkMode::ShowMandelbrot;
    item.OperationName = orbitView ? "show reference orbit" : "show Mandelbrot iterations";
    item.Supersedable = false;
    item.FractalPtr = m_Fractal;
    return Enqueue(std::move(item));
}

RenderJobHandle
RenderThreadPool::Enqueue(RenderWorkItem item)
{
    auto promise = std::make_shared<std::promise<void>>();
    auto future = promise->get_future().share();

    RenderWorkItem workItem = std::move(item);
    workItem.CompletionPromise = std::move(promise);
    workItem.OperationId = m_NextOperationId++;

    std::vector<uint64_t> tombstoneSeqs;
    std::vector<std::pair<uint64_t, std::string>> supersededOperations;
    uint64_t queuedOperationId = 0;
    std::string queuedOperationName;
    size_t pendingCount = 0;

    {
        std::lock_guard lk(m_WorkQueueMutex);
        if (m_ShutdownFlag.load()) {
            workItem.CompletionPromise->set_value();
            LogOperationEvent(workItem, "discarded (shutdown)", 0, __FILE__, __LINE__);
            return RenderJobHandle(std::move(future));
        }

        // Decide the destination at enqueue time, including when the switch
        // itself is waiting behind an asynchronous render.
        if (workItem.DisplayBarrier()) {
            m_OrbitViewRequested = workItem.WorkMode == RenderWorkMode::ShowReferenceOrbit;
            ++m_DisplayEpoch;
        } else if (m_OrbitViewRequested) {
            if (!workItem.Navigation) {
                workItem.CompletionPromise->set_value();
                return RenderJobHandle(std::move(future));
            }
            workItem.WorkMode = RenderWorkMode::OrbitNavigation;
            workItem.Supersedable = false;
        }
        workItem.DisplayEpoch = m_DisplayEpoch.load();
        if (workItem.HasPresentationSequence()) {
            workItem.SequenceNumber = m_NextSequenceNumber++;
        }

        if (workItem.Png) {
            workItem.Png->PreparationOrder = m_NextPngOrder++;
        }
        // Supersede: when a new render arrives, discard earlier queued
        // renders that it replaces (e.g., rapid zoom — only last matters).
        // Keep mutations and non-supersedable items (AutoZoomer pipeline).
        if (workItem.WorkMode == RenderWorkMode::Render && !workItem.TryCommand) {
            for (auto it = m_WorkQueue.begin(); it != m_WorkQueue.end();) {
                if (it->DisplayEpoch == workItem.DisplayEpoch && it->Supersedable &&
                    it->WorkMode == RenderWorkMode::Render) {
                    tombstoneSeqs.push_back(it->SequenceNumber);
                    supersededOperations.emplace_back(it->OperationId, it->OperationName);
                    if (it->CompletionPromise) {
                        it->CompletionPromise->set_value();
                    }
                    it = m_WorkQueue.erase(it);
                } else {
                    ++it;
                }
            }
        }

        // Stamp generation for in-flight superseding.
        // Only supersedable items advance the counter.
        if (workItem.Supersedable) {
            workItem.EnqueueGeneration = ++m_EnqueueGeneration;
        }

        queuedOperationId = workItem.OperationId;
        queuedOperationName = workItem.OperationName;
        m_WorkQueue.push_back(std::move(workItem));
        pendingCount = m_WorkQueue.size();
    }

    for (const auto &[operationId, operationName] : supersededOperations) {
        RenderWorkItem supersededItem{};
        supersededItem.OperationId = operationId;
        supersededItem.OperationName = operationName;
        LogOperationEvent(supersededItem, "superseded", pendingCount, __FILE__, __LINE__);
    }

    RenderWorkItem queuedItem{};
    queuedItem.OperationId = queuedOperationId;
    queuedItem.OperationName = std::move(queuedOperationName);
    LogOperationEvent(queuedItem, "queued", pendingCount, __FILE__, __LINE__);

    // Push tombstones for superseded sequences outside the work queue
    // lock to avoid nested locking with the FrameQueue mutex.
    for (auto seq : tombstoneSeqs) {
        PushTombstone(seq);
    }

    m_WorkQueueCV.notify_one();

    return RenderJobHandle(std::move(future));
}

std::future<SaveResult>
RenderThreadPool::EnqueueRenderToPng(std::string_view operationName,
                                     std::function<void(Fractal &)> prepare,
                                     std::wstring filename,
                                     SaveOverwritePolicy overwrite,
                                     std::function<bool()> cancelled)
{
    RenderWorkItem item{};
    item.WorkMode = RenderWorkMode::RenderToPng;
    item.OperationName = operationName;
    item.Command = std::move(prepare);
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    item.ResetStopCalculatingBeforeRender = false;
    item.Png = std::make_unique<RenderPngWork>();
    item.Png->Filename = std::move(filename);
    item.Png->Overwrite = overwrite;
    item.Png->Cancelled = std::move(cancelled);
    auto result = item.Png->Completion->get_future();
    Enqueue(std::move(item));
    return result;
}

std::future<SaveResult>
RenderThreadPool::EnqueueMovieSurface(std::function<void(Fractal &)> prepare,
                                      FractalShark::NvencMovieEncoder &encoder,
                                      size_t surface,
                                      std::function<bool()> cancelled)
{
    RenderWorkItem item{};
    item.WorkMode = RenderWorkMode::RenderToPng;
    item.OperationName = "render movie surface";
    item.Command = std::move(prepare);
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    item.ResetStopCalculatingBeforeRender = false;
    item.Png = std::make_unique<RenderPngWork>();
    item.Png->Video = &encoder;
    item.Png->Surface = surface;
    item.Png->Cancelled = std::move(cancelled);
    auto result = item.Png->Completion->get_future();
    Enqueue(std::move(item));
    return result;
}

RenderJobHandle
RenderThreadPool::EnqueueRender(std::string_view operationName)
{
    // Read the actual inputs on the worker, after any queued settings edits.
    RenderWorkItem item{};
    item.FractalPtr = m_Fractal;
    item.OperationName = operationName;
    return Enqueue(std::move(item));
}

RenderWorkItem
RenderThreadPool::SnapshotCurrentState() const
{
    RenderWorkItem item{};
    RefreshSnapshot(item);
    item.FractalPtr = m_Fractal;
    return item;
}

// Refresh only render inputs. Preserve queue identity, completion and pacing state,
// and copy the high-precision view directly into its final owner.
void
RenderThreadPool::RefreshSnapshot(RenderWorkItem &item) const
{
    item.Ptz = m_Fractal->GetPtz();
    item.Algorithm = m_Fractal->GetRenderAlgorithm();
    item.IterType = m_Fractal->GetIterType();
    item.NumIterations = m_Fractal->GetNumIterationsRT();
    item.IterationPrecision = m_Fractal->GetIterationPrecision();
    item.ScrnWidth = m_Fractal->GetScrnWidth();
    item.ScrnHeight = m_Fractal->GetScrnHeight();
    item.GpuAntialiasing = m_Fractal->GetGpuAntialiasing();
    // Always mark dirty so CalcFractal actually computes.
    // If the snapshot captured clean flags (e.g. a prior enqueue already
    // snapshotted them), CalcFractal would skip computation and the worker
    // would produce frames from stale/garbage GPU memory.
    item.ChangedWindow = true;
    item.ChangedScrn = true;
    item.ChangedIterations = true;
}

RenderJobHandle
RenderThreadPool::EnqueueCommand(std::string_view operationName,
                                 std::function<void(Fractal &)> cmd,
                                 bool supersedable,
                                 RenderPresentationMode presentationMode,
                                 uint64_t presentationGroup,
                                 bool resetStopCalculatingBeforeRender)
{
    RenderWorkItem item{};
    item.OperationName = operationName;
    item.Command = std::move(cmd);
    item.Supersedable = supersedable;
    item.PresentationMode = presentationMode;
    item.PresentationGroup = presentationGroup;
    item.ResetStopCalculatingBeforeRender = resetStopCalculatingBeforeRender;
    item.FractalPtr = m_Fractal;
    item.ChangedWindow = true;
    item.ChangedScrn = true;
    item.ChangedIterations = true;
    return Enqueue(std::move(item));
}

RenderJobHandle
RenderThreadPool::EnqueueRecolorCurrentFrame(std::string_view operationName,
                                             std::function<void(Fractal &)> cmd,
                                             RenderPresentationMode presentationMode,
                                             uint64_t presentationGroup)
{
    RenderWorkItem item{};
    item.OperationName = operationName;
    item.WorkMode = RenderWorkMode::RecolorCurrentFrame;
    item.Command = std::move(cmd);
    item.Supersedable = false;
    item.PresentationMode = presentationMode;
    item.PresentationGroup = presentationGroup;
    item.FractalPtr = m_Fractal;
    return Enqueue(std::move(item));
}

void
RenderThreadPool::QueueRotationStep(uint64_t group)
{
    constexpr int step = 10;
    EnqueueRecolorCurrentFrame(
        "rotate palette",
        [](Fractal &f) { f.RotateFractalPalette(step); },
        RenderPresentationMode::PacedAnimation,
        group);
}

void
RenderThreadPool::StartPaletteRotation()
{
    if (m_RotationGroup.load())
        return;
    m_Fractal->ResetStopCalculating();
    const auto group = BeginPacedAnimation();
    m_RotationGroup.store(group);
    QueueRotationStep(group);
}

void
RenderThreadPool::FreezePaletteRotation()
{
    const auto group = m_RotationGroup.exchange(0);
    if (!group)
        return;
    // Cancellation fences presentation. A worker may already have applied
    // the next step, so restore the visible phase in the same ordered queue.
    CancelPacedAnimation(group);
    const auto visible = GetLastPresentedView();
    if (visible) {
        EnqueueRecolorCurrentFrame(
            "freeze palette",
            [phase = visible->Facts.PaletteRotation](Fractal &f) {
                auto mapping = f.GetPalette().GetMapping();
                mapping.Rotation = phase;
                f.GetPalette().SetMapping(mapping);
            },
            RenderPresentationMode::Immediate,
            0);
    }
}

uint64_t
RenderThreadPool::BeginPacedAnimation()
{
    return ++m_NextPresentationGroup;
}

RenderJobHandle
RenderThreadPool::EnqueueFeatureZoomStep(std::function<void(Fractal &)> command,
                                         uint64_t presentationGroup,
                                         FractalShark::FeatureAutoZoomFrame step)
{
    RenderWorkItem item{};
    item.OperationName = "feature autozoom step";
    item.FractalPtr = m_Fractal;
    item.Command = std::move(command);
    item.Supersedable = false;
    item.ResetStopCalculatingBeforeRender = false;
    item.PresentationMode = RenderPresentationMode::PacedAnimation;
    item.PresentationGroup = presentationGroup;
    item.FeatureZoom = step;
    return Enqueue(std::move(item));
}

void
RenderThreadPool::QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility visibility)
{
    // Take the same sequence as a render without booking a worker or
    // superseding any work. A restore must follow even the last buffered
    // image, or its tombstone if the animation was cancelled.
    RenderFrame frame{};
    {
        std::lock_guard lock(m_WorkQueueMutex);
        if (m_ShutdownFlag.load())
            return;
        frame.SequenceNumber = m_NextSequenceNumber++;
    }
    frame.FeatureOverlayChange = visibility;
    frame.IsFinal = true;
    m_FrameQueue.Push(std::move(frame));
}

void
RenderThreadPool::CancelPacedAnimation(uint64_t presentationGroup)
{
    {
        std::lock_guard lk(m_CancelledPresentationGroupsMutex);
        m_CancelledPresentationGroups.insert(presentationGroup);
    }

    std::vector<uint64_t> tombstoneSeqs;
    std::vector<std::pair<uint64_t, std::string>> cancelledOperations;
    size_t pendingCount = 0;
    {
        // Removing the final queued job can also satisfy Drain. Match its
        // lock order: drain mutex before work-queue mutex.
        std::lock_guard drainLock(m_DrainMutex);
        std::lock_guard lk(m_WorkQueueMutex);
        for (auto it = m_WorkQueue.begin(); it != m_WorkQueue.end();) {
            if (it->PresentationMode == RenderPresentationMode::PacedAnimation &&
                it->PresentationGroup == presentationGroup) {
                tombstoneSeqs.push_back(it->SequenceNumber);
                cancelledOperations.emplace_back(it->OperationId, it->OperationName);
                if (it->CompletionPromise) {
                    it->CompletionPromise->set_value();
                }
                it = m_WorkQueue.erase(it);
            } else {
                ++it;
            }
        }
        pendingCount = m_WorkQueue.size();
    }

    for (const auto &[operationId, operationName] : cancelledOperations) {
        RenderWorkItem cancelledItem{};
        cancelledItem.OperationId = operationId;
        cancelledItem.OperationName = operationName;
        LogOperationEvent(cancelledItem, "cancelled", pendingCount, __FILE__, __LINE__);
    }

    {
        std::lock_guard lk(m_PresentationMutex);
        m_FrameQueue.CancelPacedAnimation(presentationGroup);
    }

    for (const auto sequenceNumber : tombstoneSeqs) {
        PushTombstone(sequenceNumber);
    }

    m_WorkQueueCV.notify_all();
    m_DrainCV.notify_all();
}

std::future<std::optional<PresentedViewState>>
RenderThreadPool::RecalculateForDetails(std::string_view operationName,
                                        std::function<void(Fractal &)> command)
{
    RenderWorkItem item{};
    item.OperationName = operationName;
    item.FractalPtr = m_Fractal;
    item.Command = std::move(command);
    item.Supersedable = false;
    item.Details = std::make_unique<RenderDetailsRequest>();
    auto result = item.Details->Completion.get_future();
    Enqueue(std::move(item));
    return result;
}

void
RenderThreadPool::RememberSettings(const PresentedViewState &view)
{
    // Menus and the settings dialog must remain responsive while another
    // thread owns the calculation or orbit lock for a deep reference.
    std::lock_guard guard(m_LastPresentedViewMutex);
    m_CurrentSettings = view;
}

std::optional<PresentedViewState>
RenderThreadPool::GetCurrentSettings() const
{
    std::lock_guard guard(m_LastPresentedViewMutex);
    return m_CurrentSettings;
}

RenderDetailsReport
RenderThreadPool::DescribeDisplayed() const
{
    std::optional<PresentedViewState> view;
    std::optional<FractalShark::RefOrbitProgressInfo> progress;
    {
        std::lock_guard guard(m_LastPresentedViewMutex);
        progress = m_DisplayedProgress;
        if (!progress)
            view = m_LastPresentedView;
    }
    if (progress) {
        RenderDetailsReport report;
        report.Clipboard = report.Body = progress->Description();
        return report;
    }
    if (view)
        return Fractal::FormatRenderDetails(*view, false, false);
    return {};
}

std::string
RenderThreadPool::AutoReferenceLabel() const
{
    std::lock_guard guard(m_LastPresentedViewMutex);
    if (!m_CurrentSettings ||
        m_CurrentSettings->Facts.ReferencePlan.Requested != FractalShark::RefOrbitBackend::Auto)
        return "Auto";
    if (m_DisplayedProgress)
        return std::string("Auto (building: ") + m_DisplayedProgress->Generator() + ")";
    const auto &planned = m_CurrentSettings->Facts.ReferencePlan;
    if (!m_LastPresentedView || !m_LastPresentedView->Facts.Reference)
        return "Auto (fresh: " + planned.PlannedName() + ")";
    const auto &reference = *m_LastPresentedView->Facts.Reference;
    std::string shown = reference.GeneratorName();
    if (reference.Cached)
        shown += ", cached";
    if (FractalShark::RefOrbitBackendPolicy::MatchesProducer(planned.Backend, reference.Generator))
        return "Auto (" + shown + ")";
    return "Auto (shown: " + shown + ", fresh: " + planned.PlannedName() + ")";
}

std::optional<PresentedViewState>
RenderThreadPool::GetLastPresentedView() const
{
    std::lock_guard lk(m_LastPresentedViewMutex);
    return m_LastPresentedView;
}

bool
RenderThreadPool::IsPacedAnimationCancelled(const RenderWorkItem &item) const
{
    if (item.PresentationMode != RenderPresentationMode::PacedAnimation) {
        return false;
    }

    std::lock_guard lk(m_CancelledPresentationGroupsMutex);
    return m_CancelledPresentationGroups.contains(item.PresentationGroup);
}

RenderJobHandle
RenderThreadPool::EnqueueMutation(std::string_view operationName, std::function<void(Fractal &)> cmd)
{
    RenderWorkItem workItem{};
    workItem.OperationName = operationName;
    workItem.Command = std::move(cmd);
    workItem.WorkMode = RenderWorkMode::MutationOnly;
    workItem.Supersedable = false;
    workItem.FractalPtr = m_Fractal;
    // Enqueue assigns the completion promise and operation identifier.  Mutations
    // intentionally keep their frame sequence number at zero because they do not
    // produce frames for the GL consumer.
    return Enqueue(std::move(workItem));
}

void
RenderThreadPool::PushTombstone(uint64_t sequenceNumber)
{
    m_FrameQueue.PushTombstone(sequenceNumber);
}

RenderJobHandle
RenderThreadPool::EnqueueOverlay(std::string_view name,
                                 OverlayChange action,
                                 std::function<void(Fractal &)> command)
{
    RenderWorkItem item{};
    item.OperationName = name;
    item.Command = std::move(command);
    item.OverlayAction = action;
    item.WorkMode = RenderWorkMode::RefreshOverlay;
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    return Enqueue(std::move(item));
}

RenderJobHandle
RenderThreadPool::EnqueueAutomaticSetting(std::string_view name, std::function<void(Fractal &)> command)
{
    RenderWorkItem item{};
    item.OperationName = name;
    item.Command = std::move(command);
    item.WorkMode = RenderWorkMode::AutomaticSetting;
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    return Enqueue(std::move(item));
}

RenderJobHandle
RenderThreadPool::EnqueueRepaintToggle()
{
    RenderWorkItem item{};
    item.OperationName = "toggle repainting";
    item.WorkMode = RenderWorkMode::ToggleRepainting;
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    return Enqueue(std::move(item));
}

RenderJobHandle
RenderThreadPool::EnqueueIfChanged(std::string_view name,
                                   std::move_only_function<bool(Fractal &)> command,
                                   bool resetStopBeforeRender)
{
    RenderWorkItem item{};
    item.OperationName = name;
    item.TryCommand = std::move(command);
    item.ResetStopCalculatingBeforeRender = resetStopBeforeRender;
    item.FractalPtr = m_Fractal;
    item.Supersedable = false;
    return Enqueue(std::move(item));
}

void
RenderThreadPool::PushOverlay(const RenderWorkItem &item)
{
    RenderFrame frame{};
    frame.SequenceNumber = item.SequenceNumber;
    frame.IsFinal = true;
    frame.ReplaceOverlay = true;
    frame.Overlay = m_PublishedOverlay;
    m_FrameQueue.Push(std::move(frame));
}

void
RenderThreadPool::RefreshOverlay(const RenderWorkItem &item)
{
    std::lock_guard lock(m_CalcFractalMutex);
    item.Command(*m_Fractal);
    // The search commits its summaries only on success. On abort keep the
    // published geometry too, even if the search started a new reference.
    if (item.OverlayAction == OverlayChange::Search && m_Fractal->GetStopCalculating()) {
        PushTombstone(item.SequenceNumber);
        return;
    }

    if (item.OverlayAction == OverlayChange::ClearFeatures) {
        m_PublishedOverlay.FeatureLines.clear();
        m_PublishedOverlay.FeatureCenters.clear();
    } else if (m_PublishedView) {
        // Pending edits can have a different grid and iteration limit.
        const auto &view = *m_PublishedView;
        auto fresh = m_Fractal->CaptureRenderOverlay(
            view.Ptz, view.Facts.Width, view.Facts.Height, view.NumIterations);
        if (item.OverlayAction == OverlayChange::References) {
            m_PublishedOverlay.ReferencePoints = std::move(fresh.ReferencePoints);
            // Loading the cache first clears the previous generations.
            m_HasOrbit = false;
            m_OrbitGeneration.reset();
        } else {
            fresh.PinWarningLines = std::move(m_PublishedOverlay.PinWarningLines);
            m_PublishedOverlay = std::move(fresh);
        }
    }
    PushOverlay(item);
}

void
RenderThreadPool::ApplyAutomaticSetting(const RenderWorkItem &item)
{
    // This item is exclusive. Apply *each* relative adjustment in queue order,
    // but share a single idle deadline for the expensive calculation.
    std::lock_guard lock(m_CalcFractalMutex);
    const auto iterations = m_Fractal->GetNumIterationsRT();
    const auto aa = m_Fractal->GetGpuAntialiasing();
    item.Command(*m_Fractal);
    if (iterations == m_Fractal->GetNumIterationsRT() && aa == m_Fractal->GetGpuAntialiasing())
        return;
    RememberSettings(
        {m_Fractal->GetPtz(),
         m_Fractal->GetNumIterationsRT(),
         item.DisplayEpoch,
         false,
         m_Fractal->CaptureRenderFacts(m_Fractal->GetPtz(), m_Fractal->GetRenderAlgorithm())});
    if (!m_Fractal->GetRepaint()) {
        m_PendingRepaint = RepaintAction::Render;
        return;
    }
    std::lock_guard queueLock(m_WorkQueueMutex);
    if (!m_ShutdownFlag.load())
        m_SettingDeadline = std::chrono::steady_clock::now() + SettingDelay;
}

RepaintAction
RenderThreadPool::ToggleRepainting(RenderWorkItem &item)
{
    std::lock_guard lock(m_CalcFractalMutex);
    const auto action = m_Fractal->NextRepaintAction();
    if (action == RepaintAction::Pause) {
        std::lock_guard queueLock(m_WorkQueueMutex);
        if (m_SettingDeadline)
            m_PendingRepaint = RepaintAction::Render;
        m_SettingDeadline.reset();
    }
    m_Fractal->ToggleRepainting();
    if (action != RepaintAction::Pause)
        m_PendingRepaint = RepaintAction::Redraw;
    if (action == RepaintAction::Redraw)
        PushOverlay(item);
    return action;
}

void
RenderThreadPool::Shutdown()
{
    // A failing worker also sets the stop flag. Only the owner can join
    // the workers, including that worker. Repeated owner calls are safe.
    m_ShutdownFlag.store(true);

    // Discard all queued work — exit takes priority.
    std::vector<std::pair<uint64_t, std::string>> cancelledOperations;
    {
        std::lock_guard drainLock(m_DrainMutex);
        std::lock_guard lk(m_WorkQueueMutex);
        for (auto &item : m_WorkQueue) {
            cancelledOperations.emplace_back(item.OperationId, item.OperationName);
            if (item.CompletionPromise) {
                item.CompletionPromise->set_value();
            }
        }
        m_WorkQueue.clear();
        m_SettingDeadline.reset();
    }

    for (const auto &[operationId, operationName] : cancelledOperations) {
        RenderWorkItem cancelledItem{};
        cancelledItem.OperationId = operationId;
        cancelledItem.OperationName = operationName;
        LogOperationEvent(cancelledItem, "cancelled (shutdown)", 0, __FILE__, __LINE__);
    }

    // Wake up all workers
    m_WorkQueueCV.notify_all();
    m_DrainCV.notify_all();
    m_PngPreparationCV.notify_all();

    // Shut down the frame queue to unblock GL consumer
    m_FrameQueue.Shutdown();

    for (auto &w : m_Workers) {
        if (w.joinable()) {
            w.join();
        }
    }

    if (m_GlConsumerThread.joinable()) {
        m_GlConsumerThread.join();
    }
}

void
RenderThreadPool::Drain()
{
    // Completion and queue cancellation hold this mutex when they can make
    // the predicate true. The queue lock also keeps dequeue's pop/increment
    // transition indivisible to this check. Always acquire drain before queue.
    std::unique_lock lk(m_DrainMutex);
    m_DrainCV.wait(lk, [this] {
        std::lock_guard qlk(m_WorkQueueMutex);
        return m_WorkQueue.empty() && !m_SettingDeadline && m_InFlightCount.load() == 0;
    });
}

void
RenderThreadPool::RequestOverlayRepaint()
{
    m_FrameQueue.NotifyOverlay();
}

void
RenderThreadPool::SetDragRect(bool active, int x0, int y0, int x1, int y1)
{
    {
        std::lock_guard lk(m_DragRectMutex);
        m_DragRectActive = active;
        m_DragRectX0 = x0;
        m_DragRectY0 = y0;
        m_DragRectX1 = x1;
        m_DragRectY1 = y1;
    }

    // Wake the GL consumer for an overlay-only repaint.
    m_FrameQueue.NotifyOverlay();
}

void
RenderThreadPool::DrawDragRectOverlay(size_t frameHeight)
{
    bool active;
    int x0, y0, x1, y1;
    {
        std::lock_guard lk(m_DragRectMutex);
        active = m_DragRectActive;
        x0 = m_DragRectX0;
        y0 = m_DragRectY0;
        x1 = m_DragRectX1;
        y1 = m_DragRectY1;
    }

    if (!active || frameHeight == 0)
        return;

    // Flip Y from screen coords (top=0) to GL coords (bottom=0).
    const int h = static_cast<int>(frameHeight);
    const int glY0 = h - y0;
    const int glY1 = h - y1;

    glEnable(GL_COLOR_LOGIC_OP);
    glLogicOp(GL_INVERT);
    glDisable(GL_TEXTURE_2D);

    glBegin(GL_QUADS);
    glVertex2i(x0, glY0);
    glVertex2i(x1, glY0);
    glVertex2i(x1, glY1);
    glVertex2i(x0, glY1);
    glEnd();

    glLineWidth(1.0f);
    glDisable(GL_COLOR_LOGIC_OP);
}

bool
RenderThreadPool::CanStartWork(const RenderWorkItem &next) const
{
    // Admit the next zoom step in FIFO order, before workers compete for
    // renderer leases or the calculation mutex. A later zoom must not
    // launch pixels while its predecessor is still coloring or reading back.
    return !m_ExclusiveBusy && !(next.FeatureZoom && m_FeatureZoomBusy) &&
           (!next.Exclusive() || m_InFlightCount.load() == 0);
}

bool
RenderThreadPool::DequeueWorkItem(RenderWorkItem &item)
{
    std::unique_lock lk(m_WorkQueueMutex);
    while (!m_ShutdownFlag.load()) {
        if (!m_WorkQueue.empty() && CanStartWork(m_WorkQueue.front()))
            break;
        if (!m_SettingDeadline || !m_WorkQueue.empty() || m_InFlightCount.load() != 0) {
            m_WorkQueueCV.wait(lk);
            continue;
        }
        // Do not block ordinary commands behind a sleeping worker. Every
        // wake rechecks the deadline and queue under the same mutex as Drain.
        const auto deadline = *m_SettingDeadline;
        if (std::chrono::steady_clock::now() < deadline) {
            m_WorkQueueCV.wait_until(lk, deadline);
            continue;
        }
        m_SettingDeadline.reset();
        auto &due = m_WorkQueue.emplace_back(SnapshotCurrentState());
        due.OperationName = "apply iteration and antialiasing settings";
        due.OperationId = m_NextOperationId++;
        due.FractalPtr = m_Fractal;
        due.DisplayEpoch = m_DisplayEpoch.load();
        due.SequenceNumber = m_NextSequenceNumber++;
        due.EnqueueGeneration = ++m_EnqueueGeneration;
        break;
    }

    // Exit immediately on shutdown — don't process remaining items.
    if (m_ShutdownFlag.load()) {
        return false;
    }

    m_ExclusiveBusy = m_WorkQueue.front().Exclusive();
    if (m_WorkQueue.front().FeatureZoom)
        m_FeatureZoomBusy = true;
    item = std::move(m_WorkQueue.front());
    m_WorkQueue.pop_front();
    // Increment in-flight count while queue lock is held to prevent
    // Drain() TOCTOU: without this, Drain() could see empty queue +
    // zero in-flight between pop and the old increment site.
    m_InFlightCount.fetch_add(1);
    return true;
}

RenderThreadPool::CalcRenderResult
RenderThreadPool::RunCalcFractal(Fractal *fractal,
                                 RenderWorkItem &item,
                                 RendererIndex rendererIdx,
                                 ItersMemoryContainer &workerIters)
{

    // Hold the lock for the full CalcFractal call.  CalcFractalTypedIter
    // calls ChangedMakeClean() at the end, which clears the shared flags.
    // Without the lock covering CalcFractal, Worker A's clean can wipe
    // Worker B's flags between set and read, causing B to skip computation
    // and produce a final frame from stale GPU data.
    std::unique_lock lk(m_CalcFractalMutex);
    if (item.Png) {
        m_PngPreparationCV.wait(lk, [&] {
            return m_ShutdownFlag.load() || item.Png->PreparationOrder == m_NextPngPreparation;
        });
    }
    struct AdvancePreparation {
        bool Offline;
        uint64_t &Next;
        std::condition_variable &Wake;
        ~AdvancePreparation()
        {
            if (Offline) {
                ++Next;
                Wake.notify_all();
            }
        }
    } advance{item.Png != nullptr, m_NextPngPreparation, m_PngPreparationCV};
    if (m_ShutdownFlag.load() || (item.Png && item.Png->Cancelled && item.Png->Cancelled())) {
        return CalcRenderResult::Failed;
    }

    if (IsPacedAnimationCancelled(item)) {
        return CalcRenderResult::Failed;
    }

    // Defer resizing the Mandelbrot backing store until an actual render.
    // Restoring a resized reference orbit view therefore only repaints the retained image.
    if (!item.Png && m_PendingWidth && m_PendingHeight) {
        fractal->ResetDimensions(m_PendingWidth, m_PendingHeight, UINT32_MAX);
        m_PendingWidth = m_PendingHeight = 0;
        if (!item.Command && !item.TryCommand) {
            fractal->ReturnIterMemory(std::move(workerIters));
            workerIters = fractal->AcquireItersMemory();
        }
    }
    // Failed navigation must not consume a pending settings render.
    if (item.Command || item.TryCommand) {
        if (item.TryCommand && !item.TryCommand(*fractal))
            return CalcRenderResult::Cancelled;
        if (item.Command)
            item.Command(*fractal);

        // Always re-acquire ItersMemoryContainer after command execution.
        // The command may have changed dimensions, antialiasing, iter type,
        // or anything else that invalidates the pre-acquired container.
        fractal->ReturnIterMemory(std::move(workerIters));
        workerIters = fractal->AcquireItersMemory();
    }

    // Commandless renders also need the current layout. A setting can have
    // been queued ahead of this render but not yet applied at enqueue time.
    RefreshSnapshot(item);

    // Commands that own the abort latch (feature searches and animation)
    // must not launch a follow-up render or publish partial results on stop.
    if (!item.ResetStopCalculatingBeforeRender && fractal->GetStopCalculating())
        return CalcRenderResult::Cancelled;
    if (!item.Png) {
        item.Facts = fractal->CaptureRenderFacts(item.Ptz, fractal->GetRenderAlgorithm());
        RememberSettings({item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts});
        std::lock_guard queueLock(m_WorkQueueMutex);
        m_SettingDeadline.reset();
        if (!fractal->GetRepaint()) {
            m_PendingRepaint = RepaintAction::Render;
            return CalcRenderResult::Cancelled;
        }
    }

    // A new counter width can invalidate an equally sized container.
    if (workerIters.m_OutputWidth != item.ScrnWidth || workerIters.m_OutputHeight != item.ScrnHeight ||
        workerIters.m_Antialiasing != item.GpuAntialiasing ||
        workerIters.GetIterType() != item.IterType) {
        return CalcRenderResult::Failed;
    }

    fractal->m_ChangedWindow = item.ChangedWindow;
    fractal->m_ChangedScrn = item.ChangedScrn;
    fractal->m_ChangedIterations = item.ChangedIterations;

    if (item.Png) {
        // Capture save metadata while the frame's state is still serialized.
        // Later workers are free to change the live view/iteration limit.
        item.Png->NumIterations = static_cast<uint64_t>(item.NumIterations);
        item.Png->MaxIterations = fractal->GetMaxIterationsRT();
        item.Png->Mapping = fractal->m_Palette.GetMapping();
        item.Png->PaletteDepth = static_cast<uint32_t>(fractal->m_Palette.GetAuxDepth());
        item.Png->CpuEncoder = item.Algorithm.UseLocalColor || fractal->GpuBypassed();
        if (!item.Png->Video || item.Png->CpuEncoder)
            item.Png->Palette = fractal->m_Palette.GetSnapshotColors(item.NumIterations);
    }
    // Bind only while the serialized interactive calculation is using this
    // reference calculator. Offline renders, benchmarks and Newton never
    // install a sink. No GUI lifetime is extended by a queued histogram.
    std::optional<FractalShark::RefOrbitProgressSink> sink;
    if (m_NativeWindow && item.WorkMode == RenderWorkMode::Render &&
        item.PresentationMode == RenderPresentationMode::Immediate) {
        const auto generation = item.Supersedable ? item.EnqueueGeneration : uint64_t{0};
        m_ReferencePhase.store(RefOrbitPhase::Rendering, std::memory_order_relaxed);
        sink.emplace(FractalShark::RefOrbitProgressSink{
            item.ScrnWidth,
            item.ScrnHeight,
            [this, &item, generation] { return PreviewIsCurrent(item.DisplayEpoch, generation); },
            [this, &item, generation](const FractalShark::RefOrbitProgressInfo &info,
                                      const FractalShark::RefOrbitDensity &density) {
                RenderFrame frame{};
                frame.SequenceNumber = item.SequenceNumber;
                frame.OutputWidth = info.Width;
                frame.OutputHeight = info.Height;
                frame.IsProgressive = true;
                frame.Progress = std::make_unique<FractalShark::RefOrbitProgressFrame>(
                    info, item.DisplayEpoch, generation, density);
                m_FrameQueue.Push(std::move(frame));
            },
            &m_ReferencePhase});
    }
    CalcContext ctx{item.Ptz, workerIters, item.ResetStopCalculatingBeforeRender};
    const bool interactive = item.WorkMode == RenderWorkMode::Render &&
                             item.PresentationMode == RenderPresentationMode::Immediate && !item.Png;
    RefOrbitCalc::RenderScope reference(fractal->m_RefOrbit, sink ? &*sink : nullptr, interactive);
    ctx.Progress = sink ? &*sink : nullptr;
    // Arithmetic and storage failures in an editable formula reject this
    // frame only. The author can correct the formula in the same session.
    if (IsCustomFormula(item.Algorithm.Algorithm)) {
        try {
            fractal->CalcFractal(rendererIdx, false, ctx);
            item.Facts.FormulaDetails = fractal->m_FormulaDetails;
        } catch (const std::exception &error) {
            FractalShark::Log::WriteException("Custom formula render", error, __FILE__, __LINE__);
            ctx.Failed = true;
        }
    } else {
        fractal->CalcFractal(rendererIdx, false, ctx);
    }
    if (ctx.Failed)
        return CalcRenderResult::Failed;
    item.OrbitGeneration = ctx.OrbitGeneration;
    item.PixelTimer = fractal->m_BenchmarkData.m_PerPixel;
    if (!item.Png && ctx.OrbitGeneration) {
        RefOrbitDetails orbit;
        fractal->GetSomeDetails(orbit);
        if (orbit.Generation == *ctx.OrbitGeneration)
            item.Facts.Reference = std::move(orbit);
    }
    // Capture before another worker can clear features or replace the view/orbits.
    // The presenter remains independent of this lock even during long searches.
    if (!item.Png) {
        item.Overlay = fractal->CaptureRenderOverlay(
            item.Ptz, workerIters.m_OutputWidth, workerIters.m_OutputHeight, item.NumIterations);
        if (item.Facts.Reference)
            RefOrbitDrawing::AppendPinWarnings(item.Overlay,
                                               item.Facts.Reference->PinWarnings,
                                               workerIters.m_OutputWidth,
                                               workerIters.m_OutputHeight);
    }
    return CalcRenderResult::Rendered;
}

void
RenderThreadPool::WaitForGpuAndProduceProgressiveFrames(Fractal *fractal,
                                                        GPURenderer &renderer,
                                                        const RenderWorkItem &item,
                                                        RendererIndex rendererIdx,
                                                        ItersMemoryContainer &workerIters,
                                                        std::mutex &workerMutex,
                                                        std::condition_variable &workerCV)
{

    if (fractal->m_BypassGpu) {
        return;
    }

    static constexpr auto ProgressiveDrawInterval = std::chrono::milliseconds(1000);

    renderer.ResetComputeDoneFlag();
    renderer.EnqueueComputeDoneCallback();

    for (;;) {
        std::unique_lock lk(workerMutex);
        auto computeDone = workerCV.wait_for(lk, ProgressiveDrawInterval, [&] {
            return renderer.IsComputeDone() || m_ShutdownFlag.load() || fractal->GetStopCalculating() ||
                   IsPacedAnimationCancelled(item);
        });
        lk.unlock();

        if (m_ShutdownFlag.load() || fractal->GetStopCalculating() || IsPacedAnimationCancelled(item)) {
            if (fractal->GetStopCalculating() &&
                item.PresentationMode == RenderPresentationMode::PacedAnimation) {
                CancelPacedAnimation(item.PresentationGroup);
            }
            renderer.SyncComputeStream();
            break;
        }

        if (computeDone) {
            uint32_t result = renderer.SyncComputeStream();
            if (result) {
                fractal->MessageBoxCudaError(result, __FILE__, __LINE__);
            }
            break;
        }

        if (!IsPacedAnimationCancelled(item)) {
            ProduceFrame(item, rendererIdx, workerIters, false);
        }
    }
}

static uint32_t
NextPOT(uint32_t v)
{
    if (v == 0)
        return 1;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}

static long long
ElapsedMilliseconds(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                 start)
        .count();
}

void
RenderThreadPool::ResetPacedAnimationState()
{
    m_PacedAnimationGroup = 0;
    m_PacedAnimationStarted = false;
    m_PacedAnimationPreRollStart.reset();
    m_NextPacedPresentation.reset();
    m_FeaturePlayback.reset();
}

bool
RenderThreadPool::IsPresentationReady(uint64_t expectedSeqNum,
                                      const RenderFrameInfo &frameInfo,
                                      std::chrono::steady_clock::time_point now)
{
    if (frameInfo.PresentationMode != RenderPresentationMode::PacedAnimation) {
        ResetPacedAnimationState();
        return true;
    }

    if (m_PacedAnimationGroup != frameInfo.PresentationGroup) {
        ResetPacedAnimationState();
        m_PacedAnimationGroup = frameInfo.PresentationGroup;
    }

    // A presentation-driven animation cannot fill a pre-roll buffer.
    if (frameInfo.PresentationGroup == m_RotationGroup.load())
        m_PacedAnimationStarted = true;
    if (frameInfo.IsProgressive) {
        // Slow CUDA work should remain visibly active.  Once an animation
        // emits progress, do not add an initial pre-roll delay.
        m_PacedAnimationStarted = true;
        m_PacedAnimationPreRollStart.reset();
        return true;
    }

    if (!frameInfo.IsFinal) {
        return true;
    }

    if (!m_PacedAnimationStarted) {
        if (!m_PacedAnimationPreRollStart) {
            m_PacedAnimationPreRollStart = now;
        }

        const auto preRollDeadline = *m_PacedAnimationPreRollStart + PacedAnimationPreRollTimeout;
        const auto buffer = m_FrameQueue.InspectPacedBuffer(expectedSeqNum, frameInfo.PresentationGroup);
        // A short zoom cannot fill four slots. Start as soon as its entire
        // remaining sequence is ready instead of waiting out the timeout.
        constexpr auto preRoll = FractalShark::PacedAnimationBufferFrames;
        const size_t required =
            frameInfo.FeatureZoom ? std::min(preRoll, frameInfo.FeatureZoom->Remaining + 1) : preRoll;
        if (buffer.Count < required && now < preRollDeadline) {
            m_NextPacedPresentation = preRollDeadline;
            return false;
        }

        if (frameInfo.FeatureZoom)
            m_FeaturePlayback.emplace(frameInfo.FeatureZoom->Speed, buffer.MeanInterval);
        m_PacedAnimationStarted = true;
        m_PacedAnimationPreRollStart.reset();
        m_NextPacedPresentation.reset();
        return true;
    }

    if (m_NextPacedPresentation && now < *m_NextPacedPresentation) {
        return false;
    }

    m_NextPacedPresentation.reset();
    return true;
}

void
RenderThreadPool::RecordPresentedFrame(const RenderFrame &frame,
                                       std::chrono::steady_clock::time_point now)
{
    if (frame.ReplaceOverlay)
        return;
    if (frame.FeatureOverlayChange) {
        m_FeatureOverlay = *frame.FeatureOverlayChange;
        return;
    }
    {
        std::lock_guard lk(m_LastPresentedViewMutex);
        if (frame.Progress) {
            m_DisplayedProgress = frame.Progress->Info;
            return;
        }
        m_DisplayedProgress.reset();
        if (frame.ViewState)
            m_LastPresentedView = frame.ViewState;
    }

    if (frame.PresentationMode == RenderPresentationMode::PacedAnimation && frame.IsFinal) {
        const auto buffer =
            m_FrameQueue.InspectPacedBuffer(frame.SequenceNumber + 1, frame.PresentationGroup);
        if (frame.FeatureZoom) {
            if (!frame.FeatureZoom->Remaining) {
                m_NextPacedPresentation.reset();
                return;
            }
            // A progressive update can bypass pre-roll on a very slow view.
            if (!m_FeaturePlayback)
                m_FeaturePlayback.emplace(frame.FeatureZoom->Speed, buffer.MeanInterval);
            // For a live zoom, now is the actual start of presentation.
            // Upload and swap consume part of the period. A missed deadline
            // starts a new period here instead of causing a catch-up burst.
            m_NextPacedPresentation =
                now + m_FeaturePlayback->NextInterval(buffer.Count, frame.FeatureZoom->Remaining);
        } else {
            m_NextPacedPresentation = now + GetPacedAnimationFrameInterval(buffer.Count);
            if (frame.PresentationGroup && frame.PresentationGroup == m_RotationGroup.load()) {
                if (m_Fractal->GetStopCalculating()) {
                    m_RotationGroup.store(0);
                    m_Fractal->ResetStopCalculating();
                } else {
                    QueueRotationStep(frame.PresentationGroup);
                }
            }
        }
    }
}

std::chrono::milliseconds
RenderThreadPool::GetPacedAnimationFrameInterval(size_t bufferedFrames)
{
    if (bufferedFrames >= 4) {
        return std::chrono::milliseconds(33);
    }
    if (bufferedFrames == 3) {
        return std::chrono::milliseconds(50);
    }
    if (bufferedFrames == 2) {
        return std::chrono::milliseconds(67);
    }
    return PacedAnimationFrameInterval;
}

std::optional<std::chrono::milliseconds>
RenderThreadPool::GetTimeUntilNextPresentation() const
{
    if (!m_HostOwnedGlPresentation || !m_NextPacedPresentation) {
        return std::nullopt;
    }

    const auto remaining = *m_NextPacedPresentation - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::steady_clock::duration::zero()) {
        return std::chrono::milliseconds::zero();
    }

    auto roundedDown = std::chrono::duration_cast<std::chrono::milliseconds>(remaining);
    if (roundedDown < remaining) {
        roundedDown += std::chrono::milliseconds(1);
    }
    return roundedDown;
}

void
RenderThreadPool::WaitForHostPresentation(std::chrono::milliseconds idleTimeout)
{
    // A producer can finish while the host is composing or swapping. Check
    // readiness after sampling the generation to avoid missing that wakeup.
    if (!m_HostOwnedGlPresentation)
        return;
    const auto generation = m_FrameQueue.GetChangeGeneration();
    const auto now = std::chrono::steady_clock::now();
    RenderFrameInfo frame{};
    if (m_FrameQueue.TryPeekNextInOrder(m_HostExpectedSeqNum, frame) &&
        IsPresentationReady(m_HostExpectedSeqNum, frame, now))
        return;

    auto deadline = now + idleTimeout;
    if (m_NextPacedPresentation && *m_NextPacedPresentation > now)
        deadline = std::min(deadline, *m_NextPacedPresentation);
    m_FrameQueue.WaitForChangeUntil(generation, deadline);
}

void
RenderThreadPool::RenderFrameToGL(OpenGlContext &glContext,
                                  const RenderFrame &frame,
                                  GLuint *persistTexOut)
{
    glContext.glResetViewDim(frame.OutputWidth, frame.OutputHeight);

    if (glContext.IsSoftwareRenderer()) {
        // GL 1.1-safe path: tile the frame into chunks that fit within
        // GL_MAX_TEXTURE_SIZE (1024 on GDI Generic), RGBA8, power-of-two.
        const GLint maxTex = glContext.GetMaxTextureSize();
        if (maxTex <= 0) {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << "RenderFrameToGL: maxTex <= 0, skipping";
            return;
        }

        // One-shot diagnostic on first frame.
        static bool loggedOnce = false;
        if (!loggedOnce) {
            loggedOnce = true;
            char buf[256];
            snprintf(buf,
                     sizeof(buf),
                     "RenderFrameToGL: software path, frame(pixels)=%zux%zu, maxTex=%d",
                     frame.OutputWidth,
                     frame.OutputHeight,
                     maxTex);
            FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
        }

        constexpr size_t SoftwareTileCap = 1024;
        const size_t frameW = frame.OutputWidth;
        const size_t frameH = frame.OutputHeight;
        const size_t tileW = std::min(static_cast<size_t>(maxTex), SoftwareTileCap);
        const size_t tileH = std::min(static_cast<size_t>(maxTex), SoftwareTileCap);
        const Color16 *src = frame.ColorData.get();

        {
            static bool loggedTileConfig = false;
            if (!loggedTileConfig) {
                loggedTileConfig = true;
                char buf[256];
                snprintf(buf,
                         sizeof(buf),
                         "RenderFrameToGL: software tiles(pixels)=%zux%zu, stagingBytes=%zu",
                         tileW,
                         tileH,
                         tileW * tileH * 4);
                FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
            }
        }

        GLuint texid;
        glEnable(GL_TEXTURE_2D);
        glGenTextures(1, &texid);
        glBindTexture(GL_TEXTURE_2D, texid);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glColor4f(1.f, 1.f, 1.f, 1.f);

        // Reusable buffer for the largest capped software tile.
        std::vector<uint8_t> rgba8(tileW * tileH * 4, 0);

        for (size_t tileY = 0; tileY < frameH; tileY += tileH) {
            for (size_t tileX = 0; tileX < frameW; tileX += tileW) {
                // Actual pixel extent of this tile (may be smaller at edges).
                const size_t tw = std::min(tileW, frameW - tileX);
                const size_t th = std::min(tileH, frameH - tileY);

                // Pad to POT, capped at maxTex.
                const uint32_t potW =
                    std::min(NextPOT(static_cast<uint32_t>(tw)), static_cast<uint32_t>(maxTex));
                const uint32_t potH =
                    std::min(NextPOT(static_cast<uint32_t>(th)), static_cast<uint32_t>(maxTex));

                // Convert this tile's Color16 region to RGBA8.
                // Zero-fill the buffer first for the POT padding region.
                std::fill(
                    rgba8.begin(), rgba8.begin() + static_cast<size_t>(potW) * potH * 4, uint8_t{0});

                for (size_t y = 0; y < th; ++y) {
                    for (size_t x = 0; x < tw; ++x) {
                        const size_t srcIdx = (tileY + y) * frameW + (tileX + x);
                        const size_t dstIdx = (y * potW + x) * 4;
                        rgba8[dstIdx + 0] = static_cast<uint8_t>(src[srcIdx].r >> 8);
                        rgba8[dstIdx + 1] = static_cast<uint8_t>(src[srcIdx].g >> 8);
                        rgba8[dstIdx + 2] = static_cast<uint8_t>(src[srcIdx].b >> 8);
                        rgba8[dstIdx + 3] = static_cast<uint8_t>(src[srcIdx].a >> 8);
                    }
                }

                // One-shot GL error check on first tile of first frame.
                static bool checkedError = false;
                const bool diagnoseFirstTile = !checkedError;
                std::chrono::steady_clock::time_point uploadStart;
                if (diagnoseFirstTile) {
                    checkedError = true;
                    FractalShark::Log::LogLine(__FILE__, __LINE__)
                        << "RenderFrameToGL: first software tile glTexImage2D begin";
                    uploadStart = std::chrono::steady_clock::now();
                }

                glTexImage2D(GL_TEXTURE_2D,
                             0,
                             GL_RGBA8,
                             static_cast<GLsizei>(potW),
                             static_cast<GLsizei>(potH),
                             0,
                             GL_RGBA,
                             GL_UNSIGNED_BYTE,
                             rgba8.data());

                if (diagnoseFirstTile) {
                    const GLenum err = glGetError();
                    char buf[192];
                    snprintf(buf,
                             sizeof(buf),
                             "RenderFrameToGL: first software tile glTexImage2D end, "
                             "elapsedMs=%lld, error(base16)=0x%x, potW=%u, "
                             "potH=%u",
                             ElapsedMilliseconds(uploadStart),
                             err,
                             potW,
                             potH);
                    FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
                }

                // Tex coords: only the content region of the POT texture.
                const GLfloat texMaxS = static_cast<GLfloat>(tw) / static_cast<GLfloat>(potW);
                const GLfloat texMaxT = static_cast<GLfloat>(th) / static_cast<GLfloat>(potH);

                // Screen-space quad for this tile. GL ortho has bottom-left
                // origin, so Y increases upward. The frame data is stored
                // with row 0 at the top (screen convention), but glResetViewDim
                // sets gluOrtho2D(0, W, 0, H) with Y=0 at bottom. The existing
                // quad mapping flips Y (texCoord 0,0 maps to vertex 0,H).
                // Maintain the same flip per tile.
                const GLint x0 = static_cast<GLint>(tileX);
                const GLint x1 = static_cast<GLint>(tileX + tw);
                const GLint y0 = static_cast<GLint>(frameH - tileY - th); // bottom
                const GLint y1 = static_cast<GLint>(frameH - tileY);      // top

                std::chrono::steady_clock::time_point drawStart;
                if (diagnoseFirstTile) {
                    FractalShark::Log::LogLine(__FILE__, __LINE__)
                        << "RenderFrameToGL: first software tile quad draw begin";
                    drawStart = std::chrono::steady_clock::now();
                }

                glBegin(GL_QUADS);
                glTexCoord2f(0.0f, 0.0f);
                glVertex2i(x0, y1);
                glTexCoord2f(0.0f, texMaxT);
                glVertex2i(x0, y0);
                glTexCoord2f(texMaxS, texMaxT);
                glVertex2i(x1, y0);
                glTexCoord2f(texMaxS, 0.0f);
                glVertex2i(x1, y1);
                glEnd();

                if (diagnoseFirstTile) {
                    char buf[128];
                    snprintf(buf,
                             sizeof(buf),
                             "RenderFrameToGL: first software tile quad draw end, elapsedMs=%lld",
                             ElapsedMilliseconds(drawStart));
                    FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
                }
            }
        }

        // Software path always deletes — persistent texture not supported
        // (tiled approach overwrites a single texture per tile).
        glDeleteTextures(1, &texid);
        glBindTexture(GL_TEXTURE_2D, 0);
        glDisable(GL_TEXTURE_2D);
    } else {
        // Hardware path: single RGBA16 texture with NPOT dimensions.
        // If persistTexOut is set, keep the texture alive for overlay repaints.
        if (persistTexOut && *persistTexOut != 0) {
            glDeleteTextures(1, persistTexOut);
            *persistTexOut = 0;
        }

        GLuint texid;
        glEnable(GL_TEXTURE_2D);
        glGenTextures(1, &texid);
        glBindTexture(GL_TEXTURE_2D, texid);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

        static bool diagnosedFirstHardwareFrame = false;
        const bool diagnoseHardwareFrame = !diagnosedFirstHardwareFrame;
        std::chrono::steady_clock::time_point uploadStart;
        if (diagnoseHardwareFrame) {
            diagnosedFirstHardwareFrame = true;
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "RenderFrameToGL: first hardware glTexImage2D begin";
            uploadStart = std::chrono::steady_clock::now();
        }

        glTexImage2D(GL_TEXTURE_2D,
                     0,
                     GL_RGBA16,
                     (GLsizei)frame.OutputWidth,
                     (GLsizei)frame.OutputHeight,
                     0,
                     GL_RGBA,
                     GL_UNSIGNED_SHORT,
                     frame.ColorData.get());

        if (diagnoseHardwareFrame) {
            const GLenum err = glGetError();
            char buf[160];
            snprintf(buf,
                     sizeof(buf),
                     "RenderFrameToGL: first hardware glTexImage2D end, elapsedMs=%lld, "
                     "error(base16)=0x%x",
                     ElapsedMilliseconds(uploadStart),
                     err);
            FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
        }

        glColor4f(1.f, 1.f, 1.f, 1.f);

        std::chrono::steady_clock::time_point drawStart;
        if (diagnoseHardwareFrame) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "RenderFrameToGL: first hardware quad draw begin";
            drawStart = std::chrono::steady_clock::now();
        }

        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f);
        glVertex2i(0, (GLint)frame.OutputHeight);
        glTexCoord2f(0.0f, 1.0f);
        glVertex2i(0, 0);
        glTexCoord2f(1.0f, 1.0f);
        glVertex2i((GLint)frame.OutputWidth, 0);
        glTexCoord2f(1.0f, 0.0f);
        glVertex2i((GLint)frame.OutputWidth, (GLint)frame.OutputHeight);
        glEnd();

        if (diagnoseHardwareFrame) {
            char buf[128];
            snprintf(buf,
                     sizeof(buf),
                     "RenderFrameToGL: first hardware quad draw end, elapsedMs=%lld",
                     ElapsedMilliseconds(drawStart));
            FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
        }

        if (persistTexOut) {
            // Keep texture alive for caller to reuse.
            *persistTexOut = texid;
            glBindTexture(GL_TEXTURE_2D, 0);
            glDisable(GL_TEXTURE_2D);
        } else {
            glDeleteTextures(1, &texid);
            glBindTexture(GL_TEXTURE_2D, 0);
            glDisable(GL_TEXTURE_2D);
        }
    }
}

void
RenderThreadPool::RedrawLastTexture(OpenGlContext &glContext, GLuint texId, size_t width, size_t height)
{
    glContext.glResetViewDim(width, height);

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, texId);
    glColor4f(1.f, 1.f, 1.f, 1.f);

    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f);
    glVertex2i(0, (GLint)height);
    glTexCoord2f(0.0f, 1.0f);
    glVertex2i(0, 0);
    glTexCoord2f(1.0f, 1.0f);
    glVertex2i((GLint)width, 0);
    glTexCoord2f(1.0f, 0.0f);
    glVertex2i((GLint)width, (GLint)height);
    glEnd();

    glBindTexture(GL_TEXTURE_2D, 0);
    glDisable(GL_TEXTURE_2D);
}

void
RenderThreadPool::ExecuteMutationOnly(const RenderWorkItem &item)
{
    std::lock_guard lk(m_CalcFractalMutex);
    if (item.Command) {
        item.Command(*item.FractalPtr);
        const auto &fractal = *item.FractalPtr;
        RememberSettings({fractal.GetPtz(),
                          fractal.GetNumIterationsRT(),
                          item.DisplayEpoch,
                          false,
                          fractal.CaptureRenderFacts(fractal.GetPtz(), fractal.GetRenderAlgorithm())});
    }
}

bool
RenderThreadPool::ExecuteRecolorCurrentFrame(RenderWorkItem &item, RendererIndex rendererIdx)
{
    Fractal *fractal = item.FractalPtr;

    std::unique_ptr<Color16[]> colorData;
    size_t outputWidth = 0;
    size_t outputHeight = 0;
    size_t roundedColorTotal = 0;

    {
        std::lock_guard lk(m_CalcFractalMutex);

        if (IsPacedAnimationCancelled(item) || m_ShutdownFlag.load()) {
            return false;
        }

        if (item.Command) {
            item.Command(*fractal);
        }

        RefreshSnapshot(item);
        item.Facts = fractal->CaptureRenderFacts(item.Ptz, item.Algorithm);
        RememberSettings({item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts});
        // A palette-only redraw uses retained counts, even if a different
        // renderer, perturbation choice or view is now configured.
        if (m_PublishedView) {
            item.Facts = m_PublishedView->Facts;
            item.IterType = item.Facts.IterType;
            item.GpuAntialiasing = item.Facts.Antialiasing;
            item.ScrnWidth = item.Facts.Width;
            item.ScrnHeight = item.Facts.Height;
            item.Facts.Recolored = true;
            item.Facts.PaletteRotation = fractal->m_Palette.GetPaletteRotation();
            item.Facts.PaletteDepth = fractal->GetPaletteDepth();
            item.Algorithm = item.Facts.Algorithm;
            item.Ptz = m_PublishedView->Ptz;
            item.NumIterations = m_PublishedView->NumIterations;
        }

        if (!fractal->GetRepaint() && item.WorkMode != RenderWorkMode::ShowMandelbrot) {
            // A pending render already includes the latest palette.
            if (m_PendingRepaint != RepaintAction::Render)
                m_PendingRepaint = RepaintAction::Recolor;
            // The palette mutation succeeded. Retire this sequence without a frame,
            // just as for a palette change before the first image.
            PushTombstone(item.SequenceNumber);
            return true;
        } else {
            auto &curIters = fractal->m_CurIters;
            if (!m_PublishedView) {
                // Before the first frame, only the palette mutation is needed.
                PushTombstone(item.SequenceNumber);
                return true;
            }
            if (!curIters.m_RoundedOutputColorMemory || curIters.GetIterType() != item.IterType ||
                curIters.m_OutputWidth != item.ScrnWidth || curIters.m_OutputHeight != item.ScrnHeight ||
                curIters.m_Antialiasing != item.GpuAntialiasing) {
                return false;
            }

            outputWidth = curIters.m_OutputWidth;
            outputHeight = curIters.m_OutputHeight;
            roundedColorTotal = curIters.m_RoundedOutputColorTotal;
            const size_t totalPixels = outputWidth * outputHeight;
            if (totalPixels == 0 || roundedColorTotal < totalPixels) {
                return false;
            }

            if (!item.Algorithm.UseLocalColor && !fractal->GpuBypassed()) {
                auto result = fractal->InitializeGPUMemory(rendererIdx, true, curIters);
                auto &renderer = fractal->GetRenderer(rendererIdx);
                const auto coloringMode =
                    fractal->GetPalette().GetPaletteType() == FractalPaletteType::Basic
                        ? FractalShark::ColoringMode::BasicGrayscale
                        : FractalShark::ColoringMode::PaletteLookup;
                if (result == 0) {
                    if (item.IterType == IterTypeEnum::Bits32) {
                        result =
                            renderer.RecolorFromHostIterations(curIters.GetIters<uint32_t>(),
                                                               curIters.m_RoundedWidth,
                                                               static_cast<uint32_t>(item.NumIterations),
                                                               coloringMode,
                                                               curIters.m_RoundedOutputColorMemory.get(),
                                                               roundedColorTotal);
                    } else {
                        result =
                            renderer.RecolorFromHostIterations(curIters.GetIters<uint64_t>(),
                                                               curIters.m_RoundedWidth,
                                                               static_cast<uint64_t>(item.NumIterations),
                                                               coloringMode,
                                                               curIters.m_RoundedOutputColorMemory.get(),
                                                               roundedColorTotal);
                    }
                }
                if (result != 0) {
                    fractal->MessageBoxCudaError(result, __FILE__, __LINE__);
                    return false;
                }
            } else {
                ColorizeCpuIterations(curIters,
                                      fractal->GetPalette(),
                                      item.NumIterations,
                                      item.IterType,
                                      item.GpuAntialiasing);
            }

            if (ShouldSkipRender(item) || m_ShutdownFlag.load()) {
                return false;
            }

            colorData = AcquireFrameBuffer(roundedColorTotal);
            memcpy(colorData.get(),
                   curIters.m_RoundedOutputColorMemory.get(),
                   totalPixels * sizeof(Color16));
            item.Overlay = m_PublishedOverlay;
        }
    }

    if (!colorData) {
        return false;
    }

    RenderFrame frame;
    frame.SequenceNumber = item.SequenceNumber;
    frame.ColorData = std::move(colorData);
    frame.OutputWidth = outputWidth;
    frame.OutputHeight = outputHeight;
    frame.IsProgressive = false;
    frame.IsFinal = true;
    frame.PresentationMode = item.PresentationMode;
    frame.PresentationGroup = item.PresentationGroup;
    frame.ViewState =
        PresentedViewState{item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts};
    frame.Overlay = item.Overlay;
    frame.BufferPixelCount = roundedColorTotal;

    m_FrameQueue.Push(std::move(frame));
    return true;
}

bool
RenderThreadPool::ShouldSkipRender(const RenderWorkItem &item) const
{
    return (item.Supersedable && item.DisplayEpoch == m_DisplayEpoch.load() &&
            item.EnqueueGeneration < m_EnqueueGeneration.load()) ||
           IsPacedAnimationCancelled(item);
}

RenderThreadPool::WorkerRenderResult
RenderThreadPool::RenderWorkerItem(RenderWorkItem &item,
                                   RendererIndex rendererIdx,
                                   ItersMemoryContainer &workerIters,
                                   std::mutex &workerMutex,
                                   std::condition_variable &workerCV)
{
    WorkerRenderResult result;
    Fractal *fractal = item.FractalPtr;
    auto &renderer = fractal->GetRenderer(rendererIdx);

    if (item.WorkMode == RenderWorkMode::RenderToPng) {
        const auto calculated = RunCalcFractal(fractal, item, rendererIdx, workerIters);
        if (calculated != CalcRenderResult::Rendered || fractal->GetStopCalculating()) {
            return {true, false};
        }
        if (auto *video = item.Png->Video) {
            const auto &frame = *item.Png;
            const auto error = frame.CpuEncoder
                                   ? video->WriteCpu(frame.Surface,
                                                     PngParallelSave::ColorCpuFrame(workerIters,
                                                                                    frame.NumIterations,
                                                                                    frame.Mapping,
                                                                                    frame.PaletteDepth,
                                                                                    frame.MaxIterations,
                                                                                    frame.Palette))
                                   : renderer.WriteMovieSurface(*video,
                                                                frame.Surface,
                                                                frame.NumIterations,
                                                                item.IterType == IterTypeEnum::Bits64);
            if (error) {
                throw FractalSharkSeriousException("Movie surface conversion failed: " +
                                                   std::to_string(error));
            }
            item.Png->Complete({});
            return {true, false};
        }
        if (!item.Png->CpuEncoder) {
            // Synchronize only this renderer, outside the calculation lock, so
            // the other three renderer streams can be submitted concurrently.
            // The PNG encoder colors the retained counts with its own palette.
            // No renderer colors or summary statistics are consumed here.
            auto error = renderer.SyncComputeStream();
            if (!error) {
                error = item.IterType == IterTypeEnum::Bits32
                            ? renderer.RenderCurrent<uint32_t>(static_cast<uint32_t>(item.NumIterations),
                                                               workerIters.GetIters<uint32_t>(),
                                                               nullptr,
                                                               nullptr,
                                                               false)
                            : renderer.RenderCurrent<uint64_t>(static_cast<uint64_t>(item.NumIterations),
                                                               workerIters.GetIters<uint64_t>(),
                                                               nullptr,
                                                               nullptr,
                                                               false);
            }
            if (!error) {
                error = renderer.SyncComputeStream();
            }
            if (error) {
                throw FractalSharkSeriousException("Movie GPU readback failed: " +
                                                   std::to_string(error));
            }
        }
        fractal->QueueRenderedPng(std::move(item.Png), workerIters);
        // The save owns the completed iterations. Restore a reusable worker
        // container and release this renderer without waiting for PNG encoding.
        workerIters = fractal->AcquireItersMemory();
        return {true, false};
    }

    item.OverallTimer.StartTimer();

    const CalcRenderResult calcResult = RunCalcFractal(fractal, item, rendererIdx, workerIters);
    if (calcResult == CalcRenderResult::Cancelled)
        return result;
    if (calcResult != CalcRenderResult::Rendered) {
        // One-shot log for first tombstone from RunCalcFractal failure.
        static bool loggedCalcFail = false;
        if (!loggedCalcFail) {
            loggedCalcFail = true;
            char buf[256];
            snprintf(buf,
                     sizeof(buf),
                     "WorkerLoop: RunCalcFractal returned false, seq=%zu, "
                     "itersWH=%zux%zu, scrnWH=%zux%zu, aa=%u",
                     item.SequenceNumber,
                     workerIters.m_OutputWidth,
                     workerIters.m_OutputHeight,
                     item.ScrnWidth,
                     item.ScrnHeight,
                     item.GpuAntialiasing);
            FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
        }
        PushTombstone(item.SequenceNumber);
        result.FinalFramePushed = true;
    } else {
        if (fractal->GetStopCalculating() &&
            item.PresentationMode == RenderPresentationMode::PacedAnimation) {
            CancelPacedAnimation(item.PresentationGroup);
        }

        // For CPU algorithms, convert iteration counts to colors.
        if (item.Algorithm.UseLocalColor) {
            ColorizeCpuIterations(workerIters,
                                  fractal->GetPalette(),
                                  item.NumIterations,
                                  item.IterType,
                                  item.GpuAntialiasing);
        }

        WaitForGpuAndProduceProgressiveFrames(
            fractal, renderer, item, rendererIdx, workerIters, workerMutex, workerCV);

        item.PixelTimer.StopTimer();
        item.OverallTimer.StopTimer();
        item.Facts.PixelMs = item.PixelTimer.GetDeltaInMs();
        item.Facts.OverallMs = item.OverallTimer.GetDeltaInMs();

        const bool pushed = !m_ShutdownFlag.load() && !fractal->GetStopCalculating() &&
                            !IsPacedAnimationCancelled(item) &&
                            ProduceFrame(item, rendererIdx, workerIters, true);
        if (pushed) {
            if (item.Details)
                item.Details->Result.emplace(PresentedViewState{
                    item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts});
            result.CompletedFramePushed = true;
            static bool loggedSuccess = false;
            if (!loggedSuccess) {
                loggedSuccess = true;
                char buf[128];
                snprintf(buf,
                         sizeof(buf),
                         "WorkerLoop: first frame produced, seq=%zu, "
                         "size(pixels)=%zux%zu",
                         item.SequenceNumber,
                         workerIters.m_OutputWidth,
                         workerIters.m_OutputHeight);
                FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
            }
        } else {
            static bool loggedPushFail = false;
            if (!loggedPushFail) {
                loggedPushFail = true;
                char buf[128];
                snprintf(buf,
                         sizeof(buf),
                         "WorkerLoop: ProduceFrame returned false or skipped, "
                         "seq=%zu",
                         item.SequenceNumber);
                FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
            }
            PushTombstone(item.SequenceNumber);
        }
        result.FinalFramePushed = true;
    }

    item.OverallTimer.StopTimer();
    return result;
}

bool
RenderThreadPool::ExecuteDisplay(RenderWorkItem &item)
{
    // Dequeue admits this item exclusively, after all earlier frame publications.
    // No worker waits for a GL presentation (the Linux consumer runs on the UI thread).
    if (item.WorkMode == RenderWorkMode::ShowMandelbrot) {
        {
            std::lock_guard lock(m_CalcFractalMutex);
            if (!m_Fractal->m_OrbitView)
                return false;
            m_Fractal->m_OrbitView.reset();
            if (m_PendingRepaint == RepaintAction::Render && m_Fractal->GetRepaint()) {
                std::lock_guard queueLock(m_WorkQueueMutex);
                if (!m_ShutdownFlag.load())
                    m_SettingDeadline = std::chrono::steady_clock::now();
                m_PendingRepaint = RepaintAction::Redraw;
            }
        }
        const auto renderer = m_RendererPool.Acquire();
        struct Lease {
            RendererPool &Pool;
            RendererIndex Index;
            ~Lease() { Pool.Release(Index); }
        } lease{m_RendererPool, renderer};
        return ExecuteRecolorCurrentFrame(item, renderer);
    }
    RenderFrame frame{};
    {
        std::lock_guard lock(m_CalcFractalMutex);
        auto &view = m_Fractal->m_OrbitView;
        if (item.WorkMode == RenderWorkMode::ShowReferenceOrbit) {
            if (view)
                return false;
            if (m_OrbitGeneration && m_HasOrbit) {
                const size_t width = m_PendingWidth ? m_PendingWidth : m_Fractal->GetScrnWidth();
                const size_t height = m_PendingHeight ? m_PendingHeight : m_Fractal->GetScrnHeight();
                view.emplace(FractalShark::RefOrbitDisplay{*m_OrbitGeneration, width, height});
                view->Resize(width, height);
            }
        } else {
            if (!view)
                return false;
            item.Command(*m_Fractal);
            if (view->Width != m_Fractal->GetScrnWidth() || view->Height != m_Fractal->GetScrnHeight()) {
                m_PendingWidth = view->Width;
                m_PendingHeight = view->Height;
            } else
                m_PendingWidth = m_PendingHeight = 0;
            // Apply every gesture in order, but draw only the last pending view.
            std::lock_guard queueLock(m_WorkQueueMutex);
            if (!m_WorkQueue.empty() && m_WorkQueue.front().WorkMode == RenderWorkMode::OrbitNavigation)
                return false;
        }
        if (!view || !m_Fractal->m_RefOrbit.ProjectOrbit(*view)) {
            if (item.WorkMode == RenderWorkMode::ShowReferenceOrbit) {
                view.reset();
                m_HasOrbit = false;
                std::lock_guard queueLock(m_WorkQueueMutex);
                if (m_DisplayEpoch == item.DisplayEpoch)
                    m_OrbitViewRequested = false;
            }
            return false;
        }
        // Resume a pending Mandelbrot edit only when returning from the orbit display.
        if (item.WorkMode == RenderWorkMode::ShowReferenceOrbit) {
            std::lock_guard queueLock(m_WorkQueueMutex);
            if (m_SettingDeadline)
                m_PendingRepaint = RepaintAction::Render;
            m_SettingDeadline.reset();
        }
        frame.SequenceNumber = item.SequenceNumber;
        frame.OutputWidth = view->Width;
        frame.OutputHeight = view->Height;
        frame.BufferPixelCount = view->Colors.size();
        frame.ColorData = AcquireFrameBuffer(frame.BufferPixelCount);
        std::copy(view->Colors.begin(), view->Colors.end(), frame.ColorData.get());
        frame.IsFinal = true;
        auto facts = m_PublishedView ? m_PublishedView->Facts : RenderFacts{};
        facts.Width = view->Width;
        facts.Height = view->Height;
        facts.Antialiasing = 1;
        facts.CoordinateBits = view->View.GetMinX().precisionInBits();
        frame.ViewState = PresentedViewState{
            view->View,
            m_PublishedView ? m_PublishedView->NumIterations : m_Fractal->GetNumIterationsRT(),
            item.DisplayEpoch,
            true,
            std::move(facts)};
    }
    m_FrameQueue.Push(std::move(frame));
    return true;
}

void
RenderThreadPool::InvalidatePublishedIters()
{
    // A replacement buffer has no usable counts. The prior texture remains
    // visible until presentation, and older in-flight jobs stay retired.
    m_PublishedView.reset();
    m_PublishedOverlay = {};
    m_OrbitGeneration.reset();
    m_HasOrbit = false;
}

void
RenderThreadPool::RememberDirectIters(std::optional<size_t> orbitGeneration)
{
    // Direct callers already drained the worker queue. Preserve the same
    // provenance as a pool render without claiming the image was presented.
    auto facts = m_Fractal->CaptureRenderFacts(m_Fractal->GetPtz(), m_Fractal->GetRenderAlgorithm());
    PresentedViewState view{m_Fractal->GetPtz(),
                            m_Fractal->GetNumIterationsRT(),
                            m_DisplayEpoch.load(),
                            false,
                            std::move(facts)};
    RememberSettings(view);
    if (IsCustomFormula(view.Facts.Algorithm.Algorithm))
        view.Facts.FormulaDetails = m_Fractal->m_FormulaDetails;
    if (orbitGeneration) {
        RefOrbitDetails orbit;
        m_Fractal->GetSomeDetails(orbit);
        if (orbit.Generation == *orbitGeneration)
            view.Facts.Reference = std::move(orbit);
    }
    view.Facts.OverallMs = m_Fractal->GetBenchmark().m_Overall.GetDeltaInMs();
    view.Facts.PixelMs = m_Fractal->GetBenchmark().m_PerPixel.GetDeltaInMs();
    m_PublishedOverlay = m_Fractal->CaptureRenderOverlay(
        view.Ptz, view.Facts.Width, view.Facts.Height, view.NumIterations);
    m_PublishedView = std::move(view);
    m_OrbitGeneration = orbitGeneration;
    m_HasOrbit = orbitGeneration.has_value();
}

void
RenderThreadPool::PublishCompletedIters(Fractal &fractal,
                                        ItersMemoryContainer &workerIters,
                                        const RenderWorkItem &item)
{
    std::lock_guard lk(m_CalcFractalMutex);
    // GPU completions may arrive in reverse order even at identical dimensions.
    if ((m_PublishedSequence && item.SequenceNumber <= *m_PublishedSequence) ||
        IsPacedAnimationCancelled(item) || item.Png)
        return;
    // The preceding frame can have a different layout. Validate against
    // the actual completed request, never the old frame or pending settings.
    if (item.ScrnWidth == workerIters.m_OutputWidth && item.ScrnHeight == workerIters.m_OutputHeight &&
        item.GpuAntialiasing == workerIters.m_Antialiasing &&
        item.IterType == workerIters.GetIterType()) {
        std::swap(fractal.m_CurIters, workerIters);
        m_PublishedSequence = item.SequenceNumber;
        m_PublishedOverlay = item.Overlay;
        m_PublishedView =
            PresentedViewState{item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts};
        fractal.m_BenchmarkData.m_Overall = item.OverallTimer;
        fractal.m_BenchmarkData.m_PerPixel = item.PixelTimer;
        m_OrbitGeneration = item.OrbitGeneration;
        m_HasOrbit = m_OrbitGeneration.has_value();
    }
}

static void
LogWorkerException(const std::exception &e, const char *file, int line)
{
    FractalShark::Log::WriteException("RenderThreadPool worker fatal exception", e, file, line);
    if (FractalShark::Platform::IsDebuggerAttached()) {
        FractalShark::Platform::DebugBreakpoint();
    }
}

void
RenderThreadPool::AbortAfterWorkerException(const std::exception &e, const char *file, int line)
{
    if (m_ShutdownFlag.exchange(true)) {
        return;
    }

    LogWorkerException(e, file, line);

    {
        std::lock_guard drainLock(m_DrainMutex);
        std::lock_guard lk(m_WorkQueueMutex);
        for (auto &item : m_WorkQueue) {
            LogOperationEvent(item, "cancelled (worker failure)", 0, file, line);
            if (item.CompletionPromise) {
                item.CompletionPromise->set_value();
            }
        }
        m_WorkQueue.clear();
        m_SettingDeadline.reset();
    }

    m_WorkQueueCV.notify_all();
    m_DrainCV.notify_all();
    m_PngPreparationCV.notify_all();
    m_FrameQueue.Shutdown();
}

void
RenderThreadPool::WorkerLoop(size_t workerIndex)
{
    FractalShark::Platform::SetCurrentThreadName(
        std::format(L"RenderPool Worker {}", workerIndex).c_str());

    std::mutex workerMutex;
    std::condition_variable workerCV;

    while (!m_ShutdownFlag.load()) {
        RenderWorkItem item;
        if (!DequeueWorkItem(item)) {
            break;
        }

        LogOperationEvent(item, "started", std::numeric_limits<size_t>::max(), __FILE__, __LINE__);
        WorkerJobScope jobScope(*this, item);
        try {
            if (item.DisplayBarrier()) {
                if (ExecuteDisplay(item))
                    jobScope.MarkFinalFramePushed();
                jobScope.Complete();
                continue;
            }
            if (item.WorkMode == RenderWorkMode::RefreshOverlay) {
                RefreshOverlay(item);
                jobScope.MarkFinalFramePushed();
                jobScope.Complete();
                continue;
            }
            if (item.WorkMode == RenderWorkMode::AutomaticSetting) {
                ApplyAutomaticSetting(item);
                jobScope.Complete();
                continue;
            }
            bool recolor = item.WorkMode == RenderWorkMode::RecolorCurrentFrame;
            if (item.WorkMode == RenderWorkMode::ToggleRepainting) {
                const auto action = ToggleRepainting(item);
                if (action == RepaintAction::Pause || action == RepaintAction::Redraw) {
                    if (action == RepaintAction::Redraw)
                        jobScope.MarkFinalFramePushed();
                    jobScope.Complete();
                    continue;
                }
                recolor = action == RepaintAction::Recolor;
            }
            if (item.WorkMode == RenderWorkMode::MutationOnly) {
                ExecuteMutationOnly(item);
                jobScope.Complete();
                LogOperationEvent(
                    item, "completed", std::numeric_limits<size_t>::max(), __FILE__, __LINE__);
                continue;
            }

            // Skip stale in-flight renders: if a newer supersedable item was
            // enqueued since this one, this frame's output will never be seen.
            // Check before acquiring renderer/memory (expensive).
            if (ShouldSkipRender(item)) {
                jobScope.Complete();
                LogOperationEvent(item,
                                  IsPacedAnimationCancelled(item) ? "cancelled" : "superseded",
                                  std::numeric_limits<size_t>::max(),
                                  __FILE__,
                                  __LINE__);
                continue;
            }

            RendererIndex rendererIdx = m_RendererPool.Acquire();
            jobScope.SetRenderer(rendererIdx);
            if (recolor) {
                const bool framePushed = ExecuteRecolorCurrentFrame(item, rendererIdx);
                if (framePushed) {
                    jobScope.MarkFinalFramePushed();
                }
                jobScope.Complete();
                LogOperationEvent(item,
                                  framePushed ? "completed" : "failed",
                                  std::numeric_limits<size_t>::max(),
                                  __FILE__,
                                  __LINE__);
                continue;
            }

            Fractal *fractal = item.FractalPtr;
            auto &renderer = fractal->GetRenderer(rendererIdx);
            renderer.SetComputeDoneNotification(&workerMutex, &workerCV);
            ItersMemoryContainer workerIters = fractal->AcquireItersMemory();

            const WorkerRenderResult renderResult =
                RenderWorkerItem(item, rendererIdx, workerIters, workerMutex, workerCV);

            if (renderResult.FinalFramePushed) {
                jobScope.MarkFinalFramePushed();
            }

            if (renderResult.CompletedFramePushed) {
                PublishCompletedIters(*fractal, workerIters, item);
            }

            fractal->ReturnIterMemory(std::move(workerIters));
            jobScope.Complete();
            LogOperationEvent(item,
                              (fractal->GetStopCalculating() || IsPacedAnimationCancelled(item))
                                  ? "cancelled"
                                  : "completed",
                              std::numeric_limits<size_t>::max(),
                              __FILE__,
                              __LINE__);
        } catch (const RefOrbitRenderError &error) {
            // No frame was committed. Complete supplies a tombstone that
            // removes the preview and restores the last presented texture.
            // Movie and headless callers must receive failure, never an
            // acknowledgement for a frame that was not produced.
            Log::WriteException("Reference orbit", error, __FILE__, __LINE__);
            LogOperationEvent(item, "failed", std::numeric_limits<size_t>::max(), __FILE__, __LINE__);
            if (item.Png && item.Png->Completion)
                item.Png->Fail(std::current_exception());
            if (item.CompletionPromise && !m_NativeWindow) {
                item.CompletionPromise->set_exception(std::current_exception());
                item.CompletionPromise.reset();
            }
            jobScope.Complete();
            if (m_NativeWindow && !item.Png) {
                const std::string message = error.what();
                Platform::ShowWarning(std::wstring(message.begin(), message.end()).c_str());
            }
        } catch (const std::exception &e) {
            LogOperationEvent(item, "failed", std::numeric_limits<size_t>::max(), __FILE__, __LINE__);
            if (item.WorkMode == RenderWorkMode::RenderToPng) {
                if (item.Png && item.Png->Completion) {
                    item.Png->Fail(std::current_exception());
                }
                jobScope.Complete();
                continue;
            }
            AbortAfterWorkerException(e, __FILE__, __LINE__);
            break;
        }
    }
}

bool
RenderThreadPool::PreviewIsCurrent(uint64_t displayEpoch, uint64_t enqueueGeneration) const
{
    return !m_ShutdownFlag.load() && !m_Fractal->GetStopCalculating() &&
           displayEpoch == m_DisplayEpoch.load() &&
           (!enqueueGeneration || enqueueGeneration == m_EnqueueGeneration.load());
}

bool
RenderThreadPool::PreparePreview(RenderFrame &frame)
{
    auto &progress = *frame.Progress;
    if (!PreviewIsCurrent(progress.DisplayEpoch, progress.EnqueueGeneration))
        return false;
    // Alternate two native-size allocations. A cancellation during drawing
    // leaves the visible frame intact until the presenter restores its predecessor.
    frame.BufferPixelCount = frame.OutputWidth * frame.OutputHeight;
    const bool reuse =
        m_VisiblePreview.Progress && frame.BufferPixelCount == m_VisiblePreview.BufferPixelCount;
    if (reuse && m_VisiblePreview.Progress->Spare)
        frame.ColorData = std::move(m_VisiblePreview.Progress->Spare);
    else
        frame.ColorData = std::make_unique_for_overwrite<Color16[]>(frame.BufferPixelCount);
    const auto now = std::chrono::steady_clock::now();
    progress.Presented = now;
    // Only hold the last two callouts within the same reference preview.
    // A resize, replacement render or restarted orbit gets a fresh choice.
    const auto &previous = m_VisiblePreview.Progress;
    if (previous && previous->DisplayEpoch == progress.DisplayEpoch &&
        previous->EnqueueGeneration == progress.EnqueueGeneration &&
        m_VisiblePreview.SequenceNumber == frame.SequenceNumber &&
        previous->Info.Width == progress.Info.Width && previous->Info.Height == progress.Info.Height &&
        previous->Info.Completed < progress.Info.Completed && now < previous->HoldUntil) {
        progress.HoldUntil = previous->HoldUntil;
        progress.Lenses = previous->Lenses;
    } else {
        progress.HoldUntil = now + std::chrono::seconds(3);
    }
    progress.Colorize({frame.ColorData.get(), frame.BufferPixelCount});
    if (!PreviewIsCurrent(progress.DisplayEpoch, progress.EnqueueGeneration))
        return false;
    if (reuse)
        progress.Spare = std::move(m_VisiblePreview.ColorData);
    m_VisiblePreview = std::move(frame);
    return true;
}

bool
RenderThreadPool::RefreshPreviewStatus()
{
    auto &frame = m_VisiblePreview;
    return frame.Progress &&
           PreviewIsCurrent(frame.Progress->DisplayEpoch, frame.Progress->EnqueueGeneration) &&
           frame.Progress->RefreshStatus({frame.ColorData.get(), frame.BufferPixelCount},
                                         m_ReferencePhase.load(std::memory_order_relaxed),
                                         std::chrono::steady_clock::now());
}

void
RenderThreadPool::ForgetPreview()
{
    if (m_VisiblePreview.IsProgressive) {
        m_VisiblePreview = {};
        std::lock_guard lock(m_LastPresentedViewMutex);
        m_DisplayedProgress.reset();
    }
}

void
RenderThreadPool::GlConsumerLoop()
{
    FractalShark::Platform::SetCurrentThreadName(L"RenderPool GL Consumer");

    // Create OpenGL context for this thread
    auto glContext = std::make_unique<OpenGlContext>(m_NativeWindow);
    if (!glContext->IsValid()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "GlConsumerLoop: OpenGL context creation FAILED, no rendering will occur";
        return;
    }

    {
        char buf[256];
        snprintf(buf,
                 sizeof(buf),
                 "GlConsumerLoop: context valid, software(bool)=%d, maxTex=%d",
                 glContext->IsSoftwareRenderer() ? 1 : 0,
                 glContext->GetMaxTextureSize());
        FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
    }

    uint64_t nextExpectedSeqNum = 0;

    // Persistent GL texture for overlay-only repaints (hardware path).
    // Instead of caching the full CPU-side Color16 buffer, we keep the
    // last-uploaded texture alive and redraw from it.
    GLuint lastTex = 0;
    size_t lastFrameWidth = 0;
    size_t lastFrameHeight = 0;
    FractalShark::RenderOverlaySnapshot lastOverlay;
    const bool isSoftwareRenderer = glContext->IsSoftwareRenderer();

    // A software renderer has no persistent GL texture. Retain one CPU
    // frame there so cancellation can restore exactly what was shown.
    RenderFrame lastSoftware{};
    auto redraw = [&] {
        if (m_VisiblePreview.Progress) {
            const auto &preview = *m_VisiblePreview.Progress;
            if (PreviewIsCurrent(preview.DisplayEpoch, preview.EnqueueGeneration)) {
                RenderFrameToGL(*glContext, m_VisiblePreview);
                glContext->SwapBuffers();
                return;
            }
            ForgetPreview();
        }
        if (m_VisiblePreview.IsProgressive) {
            RenderFrameToGL(*glContext, m_VisiblePreview);
            glContext->SwapBuffers();
            return;
        }
        if (lastTex || lastSoftware.ColorData) {
            if (lastTex)
                RedrawLastTexture(*glContext, lastTex, lastFrameWidth, lastFrameHeight);
            else
                RenderFrameToGL(*glContext, lastSoftware);
            Fractal::DrawRenderOverlay(lastOverlay, m_FeatureOverlay);
            DrawDragRectOverlay(lastFrameHeight);
        } else {
            glClear(GL_COLOR_BUFFER_BIT);
        }
        glContext->SwapBuffers();
    };

    while (!m_ShutdownFlag.load()) {
        if (m_VisiblePreview.Progress) {
            // A cancellation can arrive mid-chunk, with no frame to wake
            // the presenter until a long cooperative launch returns. Poll
            // only while a preview is visible. Snapshot before peeking to
            // avoid sleeping through a frame delivered between the calls.
            const auto &progress = *m_VisiblePreview.Progress;
            if (!PreviewIsCurrent(progress.DisplayEpoch, progress.EnqueueGeneration)) {
                redraw();
                continue;
            }
            const auto before = m_FrameQueue.GetChangeGeneration();
            RenderFrameInfo ready{};
            // Check cancellation independently of the slower image cadence.
            // Idle polls only repaint when the one-second status changes.
            constexpr auto cancellationPoll = std::chrono::milliseconds(125);
            if (!m_FrameQueue.TryPeekNextInOrder(nextExpectedSeqNum, ready) &&
                !m_FrameQueue.WaitForChangeUntil(before,
                                                 std::chrono::steady_clock::now() + cancellationPoll))
                break;
        } else if (!m_FrameQueue.WaitForFrameExact(nextExpectedSeqNum)) {
            break; // Shutdown
        }

        // Check if we woke for an overlay-only repaint (no new frame).
        bool overlayDirty = m_FrameQueue.ConsumeOverlayDirty();
        const auto changeGeneration = m_FrameQueue.GetChangeGeneration();

        RenderFrameInfo frameInfo{};
        if (!m_FrameQueue.TryPeekNextInOrder(nextExpectedSeqNum, frameInfo)) {
            // Keep the real count and image during a long operation.
            if (RefreshPreviewStatus() || overlayDirty)
                redraw();
            continue;
        }

        if (!IsPresentationReady(nextExpectedSeqNum, frameInfo, std::chrono::steady_clock::now())) {
            if (overlayDirty)
                redraw();

            if (!m_FrameQueue.WaitForChangeUntil(changeGeneration, *m_NextPacedPresentation)) {
                break;
            }
            continue;
        }

        std::lock_guard presentationLock(m_PresentationMutex);

        RenderFrame frame;
        if (!m_FrameQueue.TryPopNextInOrder(nextExpectedSeqNum, frame)) {
            continue;
        }

        if (frame.FeatureOverlayChange) {
            RecordPresentedFrame(frame, std::chrono::steady_clock::now());
            ++nextExpectedSeqNum;
            if (lastOverlay.HasFeatures())
                redraw();
            continue;
        }

        if (frame.Progress) {
            if (PreparePreview(frame)) {
                RenderFrameToGL(*glContext, m_VisiblePreview);
                glContext->SwapBuffers();
                RecordPresentedFrame(m_VisiblePreview, std::chrono::steady_clock::now());
            }
            continue;
        }

        if (frame.ReplaceOverlay) {
            lastOverlay = std::move(frame.Overlay);
            ++nextExpectedSeqNum;
            redraw();
            continue;
        }

        // Tombstone frame (skipped work item) — advance without rendering.
        if (!frame.ColorData || frame.OutputWidth == 0 || frame.OutputHeight == 0) {
            if (frame.IsFinal && m_VisiblePreview.IsProgressive) {
                ForgetPreview();
                redraw();
            }
            if (frame.IsFinal) {
                nextExpectedSeqNum++;
            }
            continue;
        }

        // A progressive readback has no complete counts. Draw it temporarily
        // and preserve the final texture for cancellation or failure.
        if (frame.IsProgressive) {
            ForgetPreview();
            m_VisiblePreview = std::move(frame);
            RenderFrameToGL(*glContext, m_VisiblePreview);
            glContext->SwapBuffers();
            continue;
        }

        const auto presentationStart = std::chrono::steady_clock::now();
        // Upload frame to GL. On hardware path, persist the texture.
        GLuint *persistPtr = isSoftwareRenderer ? nullptr : &lastTex;
        RenderFrameToGL(*glContext, frame, persistPtr);

        lastFrameWidth = frame.OutputWidth;
        lastFrameHeight = frame.OutputHeight;
        lastOverlay = std::move(frame.Overlay);

        if (frame.IsFinal) {
            Fractal::DrawRenderOverlay(lastOverlay, m_FeatureOverlay);
        }
        DrawDragRectOverlay(lastFrameHeight);

        m_VisiblePreview = {};
        if (!isSoftwareRenderer)
            ReleaseFrameBuffer(std::move(frame.ColorData), frame.BufferPixelCount);
        glContext->SwapBuffers();
        RecordPresentedFrame(frame,
                             frame.FeatureZoom ? presentationStart : std::chrono::steady_clock::now());

        if (frame.IsFinal) {
            nextExpectedSeqNum++;
        }
        if (isSoftwareRenderer) {
            if (lastSoftware.ColorData)
                ReleaseFrameBuffer(std::move(lastSoftware.ColorData), lastSoftware.BufferPixelCount);
            lastSoftware = std::move(frame);
        }
    }

    // A worker failure can shut the queue before it publishes a tombstone.
    if (m_VisiblePreview.IsProgressive) {
        ForgetPreview();
        redraw();
    }
    // Clean up persistent texture on shutdown.
    if (lastTex != 0) {
        glDeleteTextures(1, &lastTex);
    }
}

bool
RenderThreadPool::TryPresentTick(OpenGlContext &glContext)
{
    if (!m_HostOwnedGlPresentation) {
        return false;
    }

    std::lock_guard presentationLock(m_PresentationMutex);

    const bool overlayDirty = m_FrameQueue.ConsumeOverlayDirty();
    bool rendered = false;
    const auto restore = [&] {
        ForgetPreview();
        if (!RepresentLastFrame(glContext))
            glClear(GL_COLOR_BUFFER_BIT);
        rendered = true;
    };
    if (m_VisiblePreview.Progress && !PreviewIsCurrent(m_VisiblePreview.Progress->DisplayEpoch,
                                                       m_VisiblePreview.Progress->EnqueueGeneration))
        restore();

    // Skip ready tombstones, but upload at most one visible frame per
    // host tick.  The host swaps after this returns, so uploading more
    // than one frame here would overwrite intermediate animation frames.
    for (;;) {
        RenderFrameInfo frameInfo{};
        if (!m_FrameQueue.TryPeekNextInOrder(m_HostExpectedSeqNum, frameInfo)) {
            if (m_NextPacedPresentation &&
                std::chrono::steady_clock::now() >= *m_NextPacedPresentation) {
                // CUDA underrun: there is nothing to present at the old
                // deadline.  The next completed frame should display
                // immediately and establish a fresh cadence.
                m_NextPacedPresentation.reset();
            }
            break;
        }
        if (!IsPresentationReady(m_HostExpectedSeqNum, frameInfo, std::chrono::steady_clock::now())) {
            break;
        }

        RenderFrame frame;
        if (!m_FrameQueue.TryPopNextInOrder(m_HostExpectedSeqNum, frame)) {
            break;
        }

        if (frame.FeatureOverlayChange) {
            RecordPresentedFrame(frame, std::chrono::steady_clock::now());
            ++m_HostExpectedSeqNum;
            if (m_HostLastFrame.Overlay.HasFeatures())
                return RepresentLastFrame(glContext);
            continue;
        }

        if (frame.Progress) {
            if (!PreparePreview(frame))
                continue;
            RenderFrameToGL(glContext, m_VisiblePreview);
            RecordPresentedFrame(m_VisiblePreview, std::chrono::steady_clock::now());
            return true;
        }
        if (frame.ReplaceOverlay) {
            m_HostLastFrame.Overlay = std::move(frame.Overlay);
            ++m_HostExpectedSeqNum;
            return RepresentLastFrame(glContext);
        }

        const bool tombstone = !frame.ColorData || frame.OutputWidth == 0 || frame.OutputHeight == 0;

        if (!tombstone && frame.IsProgressive) {
            ForgetPreview();
            m_VisiblePreview = std::move(frame);
            RenderFrameToGL(glContext, m_VisiblePreview);
            return true;
        }
        if (!tombstone) {
            static bool diagnosedFirstHostFrame = false;
            const bool diagnoseHostFrame = !diagnosedFirstHostFrame;
            const auto presentationStart = std::chrono::steady_clock::now();
            if (diagnoseHostFrame) {
                diagnosedFirstHostFrame = true;
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "TryPresentTick: first host frame begin";
            }

            m_VisiblePreview = {};
            RenderFrameToGL(glContext, frame);

            // Release the previously cached frame's buffer back to the
            // pool now that a newer one supersedes it, then keep the
            // new frame for overlay-only repaints.
            if (m_HostLastFrame.ColorData) {
                ReleaseFrameBuffer(std::move(m_HostLastFrame.ColorData),
                                   m_HostLastFrame.BufferPixelCount);
            }
            m_HostLastFrame = std::move(frame);
            rendered = true;

            if (m_HostLastFrame.IsFinal) {
                static bool diagnosedFirstPerturbationOverlay = false;
                const bool diagnosePerturbationOverlay = !diagnosedFirstPerturbationOverlay;
                std::chrono::steady_clock::time_point perturbationStart;
                if (diagnosePerturbationOverlay) {
                    diagnosedFirstPerturbationOverlay = true;
                    FractalShark::Log::LogLine(__FILE__, __LINE__)
                        << "TryPresentTick: first perturbation overlay begin";
                    perturbationStart = std::chrono::steady_clock::now();
                }

                Fractal::DrawRenderOverlay(m_HostLastFrame.Overlay, m_FeatureOverlay);

                if (diagnosePerturbationOverlay) {
                    char buf[128];
                    snprintf(buf,
                             sizeof(buf),
                             "TryPresentTick: first perturbation overlay end, elapsedMs=%lld",
                             ElapsedMilliseconds(perturbationStart));
                    FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
                }

                ++m_HostExpectedSeqNum;
                RecordPresentedFrame(
                    m_HostLastFrame,
                    m_HostLastFrame.FeatureZoom ? presentationStart : std::chrono::steady_clock::now());
                if (diagnoseHostFrame) {
                    char buf[128];
                    snprintf(buf,
                             sizeof(buf),
                             "TryPresentTick: first host frame end, elapsedMs=%lld",
                             ElapsedMilliseconds(presentationStart));
                    FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
                }
                return true;
            }

            if (diagnoseHostFrame) {
                char buf[128];
                snprintf(buf,
                         sizeof(buf),
                         "TryPresentTick: first host frame end, elapsedMs=%lld",
                         ElapsedMilliseconds(presentationStart));
                FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
            }
            RecordPresentedFrame(m_HostLastFrame, std::chrono::steady_clock::now());
            return true;
        } else if (frame.IsFinal) {
            if (m_VisiblePreview.IsProgressive)
                restore();
            ++m_HostExpectedSeqNum;
        }
    }

    return rendered || ((RefreshPreviewStatus() || overlayDirty) && RepresentLastFrame(glContext));
}

bool
RenderThreadPool::RepresentLastFrame(OpenGlContext &glContext)
{
    if (!m_HostOwnedGlPresentation) {
        return false;
    }
    if (m_VisiblePreview.IsProgressive) {
        RenderFrameToGL(glContext, m_VisiblePreview);
        return true;
    }
    if (!m_HostLastFrame.ColorData) {
        return false;
    }
    RenderFrameToGL(glContext, m_HostLastFrame);
    Fractal::DrawRenderOverlay(m_HostLastFrame.Overlay, m_FeatureOverlay);
    return true;
}

bool
RenderThreadPool::ProduceFrame(const RenderWorkItem &item,
                               RendererIndex rendererIdx,
                               ItersMemoryContainer &workerIters,
                               bool isFinal)
{

    Fractal *fractal = item.FractalPtr;
    auto &renderer = fractal->GetRenderer(rendererIdx);

    // Extract colors from GPU to a local buffer via RenderCurrent
    ReductionResults gpuReductionResults;

    const size_t outputWidth = workerIters.m_OutputWidth;
    const size_t outputHeight = workerIters.m_OutputHeight;
    const size_t totalPixels = outputWidth * outputHeight;

    if (totalPixels == 0) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << "ProduceFrame: totalPixels == 0";
        return false;
    }

    // Allocate for the block-rounded color count so ExtractItersAndColors
    // (which copies N_color_cu elements) never overflows the buffer.
    const size_t roundedColorTotal = workerIters.m_RoundedOutputColorTotal;

    // Acquire reusable color buffer for this frame
    auto colorData = AcquireFrameBuffer(roundedColorTotal);

    if (item.Algorithm.UseLocalColor) {
        // CPU coloring path: copy from worker's color memory.
        // No renderer dimension check needed — this path doesn't use the GPU renderer.
        if (workerIters.m_RoundedOutputColorMemory) {
            memcpy(colorData.get(),
                   workerIters.m_RoundedOutputColorMemory.get(),
                   totalPixels * sizeof(Color16));
        }
    } else {
        // GPU coloring path: call RenderCurrent to extract colors.
        // Safety net: if the renderer's dimensions don't match the worker's
        // container (e.g., due to a data race on m_CurIters during resize),
        // skip the frame to prevent buffer overflow in ExtractItersAndColors.
        if (renderer.GetWidth() != workerIters.m_Width || renderer.GetHeight() != workerIters.m_Height) {
            static bool loggedMismatch = false;
            if (!loggedMismatch) {
                loggedMismatch = true;
                char buf[256];
                snprintf(buf,
                         sizeof(buf),
                         "ProduceFrame: dimension mismatch, renderer(pixels)=%ux%u, "
                         "iters=%zux%zu",
                         renderer.GetWidth(),
                         renderer.GetHeight(),
                         workerIters.m_Width,
                         workerIters.m_Height);
                FractalShark::Log::LogLine(__FILE__, __LINE__) << buf;
            }
            return false;
        }

        // Progressive (non-final) frames use the display stream to avoid
        // blocking behind compute kernels on the compute stream.
        const bool progressive = !isFinal;
        uint32_t result = 0;
        if (item.IterType == IterTypeEnum::Bits32) {
            uint32_t *iter = isFinal ? workerIters.GetIters<uint32_t>() : nullptr;
            result = renderer.RenderCurrent<uint32_t>(static_cast<uint32_t>(item.NumIterations),
                                                      iter,
                                                      colorData.get(),
                                                      &gpuReductionResults,
                                                      progressive);
        } else {
            uint64_t *iter = isFinal ? workerIters.GetIters<uint64_t>() : nullptr;
            result = renderer.RenderCurrent<uint64_t>(static_cast<uint64_t>(item.NumIterations),
                                                      iter,
                                                      colorData.get(),
                                                      &gpuReductionResults,
                                                      progressive);
        }

        if (result) {
            fractal->MessageBoxCudaError(result, __FILE__, __LINE__);
            return false;
        }

        result = progressive ? renderer.SyncDisplayStream() : renderer.SyncComputeStream();
        if (result) {
            fractal->MessageBoxCudaError(result, __FILE__, __LINE__);
            return false;
        }
    }

    RenderFrame frame;
    frame.SequenceNumber = item.SequenceNumber;
    frame.ColorData = std::move(colorData);
    frame.OutputWidth = outputWidth;
    frame.OutputHeight = outputHeight;
    frame.IsProgressive = !isFinal;
    frame.IsFinal = isFinal;
    frame.PresentationMode = item.PresentationMode;
    frame.PresentationGroup = item.PresentationGroup;
    frame.FeatureZoom = item.FeatureZoom;
    if (frame.FeatureZoom && isFinal)
        frame.ReadyAt = std::chrono::steady_clock::now();
    frame.ViewState =
        PresentedViewState{item.Ptz, item.NumIterations, item.DisplayEpoch, false, item.Facts};
    frame.ViewState->Facts.Progressive = !isFinal;
    frame.Overlay = item.Overlay;
    frame.BufferPixelCount = roundedColorTotal;

    m_FrameQueue.Push(std::move(frame));
    return true;
}

} // namespace FractalShark
