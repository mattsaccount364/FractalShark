#include "stdafx.h"

#include "AutoZoomer.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureSummary.h"
#include "PerturbationResults.h"
#include "WaitCursor.h"

#include <array>
#include <cmath>
#include <utility>

namespace FractalShark {

namespace {

// Worker completion can precede display by several frames. Bracket the
// animation in presentation order, including setup failures and aborts.
class AutoZoomOverlayScope {
public:
    explicit AutoZoomOverlayScope(RenderThreadPool &pool) : m_Pool(pool)
    {
        m_Pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Hidden);
    }

    ~AutoZoomOverlayScope()
    {
        m_Pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Visible);
    }

    AutoZoomOverlayScope(const AutoZoomOverlayScope &) = delete;
    AutoZoomOverlayScope &operator=(const AutoZoomOverlayScope &) = delete;

private:
    RenderThreadPool &m_Pool;
};

} // namespace

AutoZoomer::AutoZoomer(Fractal &fractal) : m_Fractal(fractal) {}

template <Fractal::AutoZoomHeuristic h>
void
AutoZoomer::Run()
{
    static_assert(
        h != Fractal::AutoZoomHeuristic::Feature && h != Fractal::AutoZoomHeuristic::FeatureNoSave,
        "Use RunFeatureAtPoint() for feature autozoom.");

    FractalShark::Platform::WaitCursor waitCursor;
    auto &pool = *m_Fractal.GetRenderPool();
    AutoZoomOverlayScope overlays(pool);
    // Both image-based heuristics inspect the retained iteration buffer.
    // Let the preceding view finish publishing it before the first search.
    pool.Drain();
    m_Fractal.ResetStopCalculating();

    HighPrecision width = m_Fractal.GetMaxX() - m_Fractal.GetMinX();
    HighPrecision height = m_Fractal.GetMaxY() - m_Fractal.GetMinY();

    HighPrecision guessX;
    HighPrecision guessY;

    HighPrecision Divisor;

    if constexpr (h == Fractal::AutoZoomHeuristic::Max) {
        Divisor = HighPrecision{32};
    }

    if constexpr (h == Fractal::AutoZoomHeuristic::FilamentTip) {
        Divisor = HighPrecision{8};
    }

    {
        // Max/FilamentTip heuristic: serial loop that analyzes CPU-side
        // iteration data after each render.

        bool aborted = false;
        for (;;) {
            FractalShark::Platform::PumpUIEvents();

            if (m_Fractal.GetStopCalculating()) {
                aborted = true;
                break;
            }

            width = m_Fractal.GetMaxX() - m_Fractal.GetMinX();
            height = m_Fractal.GetMaxY() - m_Fractal.GetMinY();

            size_t numAtMax = 0;
            size_t numAtLimit = 0;
            bool shouldBreak = false;

            auto lambda = [&]([[maybe_unused]] auto **ItersArray, [[maybe_unused]] auto NumIterations) {
                // ---------------- MAX ----------------
                if constexpr (h == Fractal::AutoZoomHeuristic::Max) {

                    bool foundTarget = false;
                    size_t targetX = 0;
                    size_t targetY = 0;
                    size_t maxiter = 0;

                    for (size_t y = 0; y < m_Fractal.GetScrnHeight() * m_Fractal.GetGpuAntialiasing();
                         y++) {
                        for (size_t x = 0; x < m_Fractal.GetScrnWidth() * m_Fractal.GetGpuAntialiasing();
                             x++) {
                            auto curiter = ItersArray[y][x];
                            if (curiter > maxiter)
                                maxiter = curiter;
                        }
                    }

                    for (size_t y = 0; y < m_Fractal.GetScrnHeight() * m_Fractal.GetGpuAntialiasing();
                         y++) {
                        for (size_t x = 0; x < m_Fractal.GetScrnWidth() * m_Fractal.GetGpuAntialiasing();
                             x++) {
                            auto curiter = ItersArray[y][x];

                            if (curiter == maxiter) {
                                numAtLimit++;
                                if (!foundTarget) {
                                    foundTarget = true;
                                    targetX = x;
                                    targetY = y;
                                }
                            }

                            if (curiter >= NumIterations)
                                numAtMax++;
                        }
                    }

                    guessX = m_Fractal.XFromScreenToCalc<true>(HighPrecision{targetX});
                    guessY = m_Fractal.YFromScreenToCalc<true>(HighPrecision{targetY});

                    if (numAtLimit == m_Fractal.GetScrnWidth() * m_Fractal.GetScrnHeight() *
                                          m_Fractal.GetGpuAntialiasing() *
                                          m_Fractal.GetGpuAntialiasing()) {
                        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Flat screen! :(";
                        shouldBreak = true;
                        return;
                    }
                }

                // ---------------- FILAMENT TIP ----------------
                if constexpr (h == Fractal::AutoZoomHeuristic::FilamentTip) {

                    const auto scrnW =
                        static_cast<int>(m_Fractal.GetScrnWidth() * m_Fractal.GetGpuAntialiasing());
                    const auto scrnH =
                        static_cast<int>(m_Fractal.GetScrnHeight() * m_Fractal.GetGpuAntialiasing());

                    // Pass 1: compute average iteration count
                    double totalIters = 0;
                    size_t pixelCount = 0;
                    for (int y = 0; y < scrnH; y++) {
                        for (int x = 0; x < scrnW; x++) {
                            totalIters += ItersArray[y][x];
                            pixelCount++;
                        }
                    }

                    if (pixelCount == 0 || totalIters == 0) {
                        shouldBreak = true;
                        return;
                    }

                    const double avgIters = totalIters / pixelCount;

                    // Candidates: any pixel above average, even barely.
                    // Faint tips may be just slightly above background.
                    const auto candidateThreshold = static_cast<size_t>(avgIters + 1);

                    static constexpr int dx8[] = {0, 1, 1, 1, 0, -1, -1, -1};
                    static constexpr int dy8[] = {-1, -1, 0, 1, 1, 1, 0, -1};

                    const int margin = 18;

                    double bestScore = -1.0;
                    int bestX = scrnW / 2;
                    int bestY = scrnH / 2;

                    size_t dbgCandidates = 0;
                    size_t dbgHighCountHist[9] = {};
                    size_t dbgRunReject = 0;

                    for (int y = margin; y < scrnH - margin; y++) {
                        for (int x = margin; x < scrnW - margin; x++) {
                            auto curiter = ItersArray[y][x];

                            if (curiter < candidateThreshold)
                                continue;

                            dbgCandidates++;

                            if (curiter >= NumIterations)
                                numAtMax++;

                            // Sample 8 directions at the largest radius.
                            // Classify each direction as "high" (close to
                            // center iter count) or "low" (below center).
                            // Use center value minus 1 as the threshold:
                            // a neighbor is "high" only if it's at least
                            // as high as the center pixel (allowing for
                            // the fuzzy, gradual iteration landscape).
                            static constexpr int SampleR = 12;
                            bool isHigh[8];
                            int highCount = 0;
                            const auto highThreshold = (curiter > 0) ? curiter - 1 : curiter;
                            for (int d = 0; d < 8; d++) {
                                int sx = x + dx8[d] * SampleR;
                                int sy = y + dy8[d] * SampleR;
                                if (sx < 0 || sx >= scrnW || sy < 0 || sy >= scrnH) {
                                    isHigh[d] = false;
                                    continue;
                                }
                                // "High" if neighbor is within 1 iteration
                                // of center.  This is very strict — only
                                // truly flat/equal neighbors count.
                                isHigh[d] = (ItersArray[sy][sx] >= highThreshold);
                                if (isHigh[d])
                                    highCount++;
                            }

                            // A TIP has exactly 1-2 contiguous high
                            // directions (the filament body behind it)
                            // and the rest low.
                            //
                            // A BODY has 2 high directions on opposite
                            // sides (along the filament axis) and low
                            // on perpendicular sides.
                            //
                            // An INTERIOR has 5+ high directions.
                            //
                            // Count the longest contiguous run of "high"
                            // directions (wrapping around the 8-ring).
                            int maxRun = 0;
                            int curRun = 0;
                            for (int i = 0; i < 16; i++) {
                                if (isHigh[i % 8]) {
                                    curRun++;
                                    if (curRun > maxRun)
                                        maxRun = curRun;
                                } else {
                                    curRun = 0;
                                }
                            }

                            dbgHighCountHist[highCount]++;

                            // Tip criterion:
                            // - highCount 0: perfectly isolated peak (best tip)
                            // - highCount 1-2: tip with filament behind it
                            // - highCount 3: borderline, accept if contiguous
                            // - highCount 4+: body or interior, reject
                            if (highCount > 3)
                                continue;
                            // For highCount > 0, require contiguous run
                            // (rejects bodies with opposing high groups)
                            if (highCount > 0 && maxRun < highCount) {
                                dbgRunReject++;
                                continue;
                            }

                            // Tipness: fewer high neighbors = more tip-like
                            // highCount 0 → tipness 1.0 (isolated peak)
                            // highCount 3 → tipness 0.25
                            double tipness = 1.0 - static_cast<double>(highCount) / 4.0;

                            // Favor "boring" tips: low iteration count
                            // relative to screen max.  Mini-brots have high
                            // iters; plain filament tips have iters barely
                            // above background.  Invert the elevation so
                            // lower-iteration tips score higher.
                            double numerator = static_cast<double>(curiter) - avgIters;
                            double denominator = static_cast<double>(NumIterations) - avgIters;
                            double rawElevation =
                                (denominator > 0) ? log(1.0 + numerator) / log(1.0 + denominator) : 0.5;
                            double elevation = 1.0 - rawElevation;

                            // Prefer tips away from center (exploring outward)
                            double ddx = static_cast<double>(x - scrnW / 2);
                            double ddy = static_cast<double>(y - scrnH / 2);
                            double maxDist =
                                sqrt(static_cast<double>(scrnW * scrnW + scrnH * scrnH)) / 2.0;
                            double distFromCenter = sqrt(ddx * ddx + ddy * ddy) / maxDist;

                            double score = tipness * elevation * (0.3 + 0.7 * distFromCenter);

                            if (score > bestScore) {
                                bestScore = score;
                                bestX = x;
                                bestY = y;
                            }
                        }
                    }

                    if (bestScore < 0) {
                        auto log = FractalShark::Log::LogLine(__FILE__, __LINE__);
                        log << L"FilamentTip: no tip found. " << L"candidates=" << dbgCandidates
                            << L" highHist=[";
                        for (int i = 0; i <= 8; i++)
                            log << dbgHighCountHist[i] << (i < 8 ? L"," : L"");
                        log << L"] runReject=" << dbgRunReject << L" avgIters=" << avgIters
                            << L" threshold=" << candidateThreshold;
                        shouldBreak = true;
                        return;
                    }

                    FractalShark::Log::LogLine(__FILE__, __LINE__)
                        << L"FilamentTip: target (" << bestX << L"," << bestY << L") score=" << bestScore
                        << L" numAtMax=" << numAtMax;

                    guessX = m_Fractal.XFromScreenToCalc<true>(HighPrecision{bestX});
                    guessY = m_Fractal.YFromScreenToCalc<true>(HighPrecision{bestY});

                    if (numAtMax > static_cast<size_t>(scrnW) * scrnH / 2) {
                        shouldBreak = true;
                        return;
                    }
                }
            };

            if (m_Fractal.GetIterType() == IterTypeEnum::Bits32) {
                lambda(m_Fractal.m_CurIters.GetItersArray<uint32_t>(),
                       m_Fractal.GetNumIterations<uint32_t>());
            } else {
                lambda(m_Fractal.m_CurIters.GetItersArray<uint64_t>(),
                       m_Fractal.GetNumIterations<uint64_t>());
            }

            if (shouldBreak)
                break;

            HighPrecision newMinX = guessX - width / Divisor;
            HighPrecision newMinY = guessY - height / Divisor;
            HighPrecision newMaxX = guessX + width / Divisor;
            HighPrecision newMaxY = guessY + height / Divisor;

            PointZoomBBConverter newPtz{
                newMinX, newMinY, newMaxX, newMaxY, PointZoomBBConverter::TestMode::Enabled};

            m_Fractal
                .EnqueueCommand(
                    "autozoom step",
                    [newPtz = std::move(newPtz)](Fractal &f) { f.RecenterViewCalc(newPtz); },
                    false,
                    RenderPresentationMode::Immediate,
                    0,
                    false)
                .Wait();

            if constexpr (h != Fractal::AutoZoomHeuristic::FilamentTip) {
                if (numAtMax > 500)
                    break;
            }

            if (m_Fractal.GetStopCalculating()) {
                aborted = true;
                break;
            }
        }

        if (aborted) {
            RestoreLastPresentedView();
        }
    }
}

template void AutoZoomer::Run<Fractal::AutoZoomHeuristic::Max>();
template void AutoZoomer::Run<Fractal::AutoZoomHeuristic::FilamentTip>();

void
AutoZoomer::RunFeatureAtPoint(int clientX, int clientY, NRCheckpointSavePolicy checkpointSavePolicy)
{
    FractalShark::Platform::WaitCursor waitCursor;
    auto &pool = *m_Fractal.GetRenderPool();
    AutoZoomOverlayScope overlays(pool);
    // Older commands can already be on different workers. Finish a pending
    // zoom-out or speed change before sampling the starting view and speed.
    pool.Drain();

    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Forcing GPU HDRx32 Perturbed LAv3 for AutoZoom(Feature) since it relies on "
           "perturbation results to perform the zoom.";

    m_Fractal.ResetStopCalculating();

    FeatureZoomSetup setup;
    m_Fractal
        .EnqueueMutation("prepare feature autozoom",
                         [&, clientX, clientY, checkpointSavePolicy](Fractal &f) {
                             SetupFeatureZoom(f, setup, clientX, clientY, checkpointSavePolicy);
                         })
        .Wait();

    if (setup.Failed) {
        if (m_Fractal.GetStopCalculating()) {
            RestoreLastPresentedView();
        }
        return;
    }

    if (!RunFeatureZoomPipeline(setup)) {
        RestoreLastPresentedView();
    }
}

void
AutoZoomer::ApplyFeatureZoomStep(Fractal &f, const FeatureZoomStep &step)
{
    f.m_Ptz = step.Ptz;
    f.SquareCurrentView();
    f.SetPrecision();
    f.SetNumIterations<IterTypeFull>(step.NumIterations);
}

void
AutoZoomer::SetupFeatureZoom(Fractal &f,
                             FeatureZoomSetup &out,
                             int clientX,
                             int clientY,
                             NRCheckpointSavePolicy checkpointSavePolicy)
{
    out.Speed = f.GetFeatureAutoZoomSpeed();
    const auto startingPtz = f.GetPtz();
    const auto startingIters = f.GetNumIterations<IterTypeFull>();
    const FeatureZoomStep startingStep{startingPtz, startingIters};

    [[maybe_unused]] const bool success =
        f.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3));
    if (!success) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Error: could not set render algorithm for AutoZoom(Feature).";
        out.Failed = true;
        return;
    }

    FeatureSummary *feature = f.ChooseClosestFeatureToScreenPoint(clientX, clientY);
    if (!feature) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "AutoZoom(Feature): no feature found. Use the feature finder first.";
        out.Failed = true;
        return;
    }

    if (f.GetStopCalculating() || !f.ZoomToFoundFeature(*feature, nullptr, checkpointSavePolicy) ||
        f.GetStopCalculating()) {
        if (!f.GetStopCalculating())
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "AutoZoom(Feature): feature refinement failed.";
        out.Failed = true;
        return;
    }

    const HighPrecision guessX = feature->GetFoundX();
    const HighPrecision guessY = feature->GetFoundY();

    HighPrecision targetZoomFactor = feature->ComputeZoomFactor(f.GetPtz());

    {
        auto log = FractalShark::Log::LogLine(__FILE__, __LINE__);
        log << "AutoZoom(Feature): targetZoomFactor=";
        {
            double m;
            long e;
            targetZoomFactor.frexp(m, e);
            log << m << " * 2^" << e;
        }
        log << " origZoom=";
        {
            double m;
            long e;
            f.GetPtz().GetZoomFactor().frexp(m, e);
            log << m << " * 2^" << e;
        }
        log << " intrinsicRadius=";
        {
            double m;
            long e;
            feature->GetIntrinsicRadius().frexp(m, e);
            log << m << " * 2^" << e;
        }
    }
    if (targetZoomFactor <= HighPrecision{0}) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "AutoZoom(Feature): invalid target zoom factor.";
        out.Failed = true;
        return;
    }

    HighPrecision origZoom = f.GetPtz().GetZoomFactor();
    const IterTypeFull startIters = f.GetNumIterations<IterTypeFull>();
    const IterTypeFull targetIters = feature->GetNumIterationsAtFind();

    // Use the destination's tighter radius so that the same reference
    // stays useful throughout the zoom.
    {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);

        PointZoomBBConverter targetPtz{
            guessX, guessY, targetZoomFactor, PointZoomBBConverter::TestMode::Enabled};
        f.m_Ptz = targetPtz;
        f.SquareCurrentView();
        f.SetPrecision();
        if (targetIters > 0) {
            f.SetNumIterations<IterTypeFull>(targetIters);
        }
        f.ForceRecalc();

        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "AutoZoom(Feature): pre-computing ref orbit at target zoom...";
        // Prepare the destination orbit and LA table without launching a
        // discarded destination image ahead of the first visible frame.
        f.PrepareReferenceForCurrentView();
        if (f.GetStopCalculating()) {
            ApplyFeatureZoomStep(f, startingStep);
            out.Failed = true;
            return;
        }
        FractalShark::Log::LogLine(__FILE__, __LINE__) << "AutoZoom(Feature): ref orbit ready.";

        // Restore starting iteration count
        f.SetNumIterations<IterTypeFull>(startIters);
    }

    // Set starting position for zoom animation
    PointZoomBBConverter startPtzCentered{
        guessX, guessY, origZoom, PointZoomBBConverter::TestMode::Enabled};
    // Direct assignment + SquareCurrentView instead of RecenterViewCalc.
    // RecenterViewCalc calls SetPrecision() which resets MPIR precision to
    // match the current (low) zoom depth, truncating the feature's
    // high-precision coordinates.
    f.m_Ptz = startPtzCentered;
    f.SquareCurrentView();

    const HighPrecision zoomRatio = targetZoomFactor / origZoom;
    double mantissa{};
    long exp2{};
    zoomRatio.frexp(mantissa, exp2);
    const double logRatio = std::log(std::abs(mantissa)) + exp2 * std::log(2.0);
    const double logZoomPerStep = std::log(1.1);
    const int64_t totalSteps =
        (zoomRatio > HighPrecision{1}) ? static_cast<int64_t>(std::ceil(logRatio / logZoomPerStep)) : 1;

    const bool shouldInterpolateIters = targetIters > 0 && startIters < targetIters;

    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "AutoZoom(Feature): startIters=" << startIters << " targetIters=" << targetIters
        << " period=" << feature->GetPeriod() << " totalSteps=" << totalSteps
        << " interpolate=" << shouldInterpolateIters;

    out.Steps.reserve(totalSteps);
    {
        PointZoomBBConverter stepPtz = f.GetPtz();
        for (int64_t i = 0; i < totalSteps; ++i) {
            stepPtz.ZoomInPlace(-1.0 / 22.0);
            const IterTypeFull stepIters =
                shouldInterpolateIters ? startIters + (targetIters - startIters) * (i + 1) / totalSteps
                                       : startIters;
            out.Steps.push_back(FeatureZoomStep{stepPtz, stepIters});
        }
    }
}

bool
AutoZoomer::RunFeatureZoomPipeline(const FeatureZoomSetup &setup)
{
    const auto &steps = setup.Steps;
    if (steps.empty()) {
        return true;
    }

    // One active render and one command ready to take its place. The
    // independent display buffer can still hold four completed images.
    constexpr size_t submissionDepth = 2;
    auto &pool = *m_Fractal.GetRenderPool();
    const auto presentationGroup = pool.BeginPacedAnimation();
    std::array<RenderJobHandle, submissionDepth> handles;

    bool aborted = false;
    for (size_t i = 0; i < steps.size(); ++i) {
        FractalShark::Platform::PumpUIEvents();

        if (m_Fractal.GetStopCalculating()) {
            aborted = true;
            break;
        }

        // Wait for the oldest in-flight item before enqueueing.
        auto &handle = handles[i % submissionDepth];
        handle.Wait();

        if (m_Fractal.GetStopCalculating()) {
            aborted = true;
            break;
        }

        handle =
            pool.EnqueueFeatureZoomStep([step = steps[i]](Fractal &f) { ApplyFeatureZoomStep(f, step); },
                                        presentationGroup,
                                        {setup.Speed, steps.size() - i - 1});
    }

    if (aborted) {
        pool.CancelPacedAnimation(presentationGroup);
    }

    // Drain all remaining in-flight renders.
    for (auto &handle : handles) {
        handle.Wait();
    }

    if (aborted)
        return false;
    if (m_Fractal.GetStopCalculating()) {
        pool.CancelPacedAnimation(presentationGroup);
        return false;
    }

    // Update live state to the final zoom position so the view does not snap
    // back to the original zoom after the loop completes.
    auto finalStep = steps.back();
    m_Fractal
        .EnqueueMutation("finalize feature autozoom",
                         [step = std::move(finalStep)](Fractal &f) { ApplyFeatureZoomStep(f, step); })
        .Wait();
    return true;
}

void
AutoZoomer::RestoreLastPresentedView()
{
    auto *renderPool = m_Fractal.GetRenderPool();
    if (!renderPool) {
        return;
    }

    auto lastPresentedView = renderPool->GetLastPresentedView();
    if (!lastPresentedView) {
        return;
    }

    m_Fractal
        .EnqueueMutation("restore presented view",
                         [step = FeatureZoomStep{std::move(lastPresentedView->Ptz),
                                                 lastPresentedView->NumIterations}](Fractal &f) {
                             ApplyFeatureZoomStep(f, step);
                         })
        .Wait();
}

} // namespace FractalShark
