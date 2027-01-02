#include "stdafx.h"

// clang-format off
#include "GlIncludes.h"
// clang-format on

#include "AbortMonitor.h"
#include "CalcContext.h"
#include "ConsoleLog.h"
#include "CustomFormula.h"
#include "Environment.h"
#include "Fractal.h"
#include "PixelEscape.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitPublication.h"

#include "BLAS.h"
#include "CpuRenderTrace.h"
#include "FeatureFinder/FeatureFinderOrchestrator.h"
#include "FractalSaveThreadPool.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "AutoZoomer.h"
#include "FeatureFinder/FeatureFinder.h"
#include "FeatureFinder/FeatureSummary.h"
#include "HDRFloatComplex.h"
#include "LAInfoDeep.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "ScopedMpir.h"
#include "TransactionalFileSave.h"
#include "WPngImage/lodepng.h"

#include "BenchmarkData.h"
#include "CudaDblflt.h"
#include "Exceptions.h"
#include "FractalViewPresets.h"
#include "Logging.h"
#include "PerturbationResults.h"
#include "PrecisionCalculator.h"
#include "RecommendedSettings.h"

#include <chrono>

namespace FractalShark {

namespace {
// Ordinary and skipped steps partition the advance from Z0 to the
// stopping point. Replay and speculative device work do not extend it.
std::string
FormatReturnMapWork(const RefOrbitReturnMapStats &stats)
{
    const auto skipped = stats.Repeated + stats.Endpoints;
    const auto interpolated = stats.InterpolationRows + stats.InterpolationBlocks;
    const auto total = stats.Direct + skipped;
    const auto percent = [total](uint64_t steps) {
        return total ? 100.0 * static_cast<double>(steps) / static_cast<double>(total) : 0.0;
    };

    std::string work = std::format("\r\nWork summary:\r\nReference steps (excluding Z0) = {}\r\n"
                                   "Ordinary recurrence steps = {} ({:.2f}%)\r\n"
                                   "Return-map skips = {} ({:.2f}%)\r\n",
                                   total,
                                   stats.Direct,
                                   percent(stats.Direct),
                                   skipped,
                                   percent(skipped));
    work +=
        std::format("Completed jumps = {}\r\nReplayed steps = {}\r\n", stats.Endpoints, stats.Replayed);
    if (!skipped && stats.PolynomialLevels.empty() && stats.InterpolationLengths.empty())
        return work;

    work += std::format(
        "Polynomial / interpolated skips = {} / {}\r\n", skipped - interpolated, interpolated);
    return work;
}

std::string
FormatReturnMapBlocks(const RefOrbitReturnMapStats &stats)
{
    if (stats.PolynomialLevels.empty() && stats.InterpolationLengths.empty())
        return {};
    std::string work;
    if (!stats.PolynomialLevels.empty()) {
        work += "\r\nPolynomial blocks:\r\n";
        work +=
            std::format("{:>5} {:>12} {:>12} {:>13}\r\n", "Level", "Length", "Applications", "Skipped");
        size_t index = 0;
        for (const auto &level : stats.PolynomialLevels)
            work += std::format("{:>5} {:>12} {:>12} {:>13}\r\n",
                                ++index,
                                level.Length,
                                level.Applications,
                                level.Skipped);
    }
    if (!stats.InterpolationLengths.empty()) {
        work += "\r\nInterpolated blocks:\r\n";
        work +=
            std::format("{:>5} {:>12} {:>12} {:>13}\r\n", "Depth", "Length", "Applications", "Skipped");
        for (const auto &row : stats.InterpolationLengths)
            work += std::format(
                "{:>5} {:>12} {:>12} {:>13}\r\n", row.Depth, row.Length, row.Applications, row.Skipped);
        work += "Depth 1 uses an ordinary prefix. Deeper blocks contain earlier jumps.\r\n";
    }
    work += "Applications count completed jumps.\r\n"
            "Skips include partial blocks and endpoints.\r\n"
            "Protected steps count as ordinary steps.\r\n";
    return work;
}

std::string
FormatPolynomialFits(const RefOrbitReturnMapStats &stats)
{
    std::string info;
    size_t index = 0;
    for (const auto &level : stats.PolynomialLevels) {
        const auto &fit = level.Training;
        info += std::format("\r\nLevel {} starting at Z{} (length {})\r\n"
                            "Protected prefix / total steps = {} / {}\r\n"
                            "Pieces / fitting threads = {} / {}\r\n"
                            "Training rows (CPU / CUDA / shared) = {} / {} / {}\r\n"
                            "CUDA pieces = {}\r\n"
                            "Domain (log2) = {}\r\n"
                            "Coefficient bits = ",
                            ++index,
                            level.Start,
                            level.Length,
                            level.ProtectedPrefix,
                            level.ProtectedSteps,
                            level.Pieces,
                            level.Threads,
                            fit.Rows - fit.DeviceRows,
                            fit.DeviceRows,
                            fit.SharedRows,
                            fit.DevicePieces,
                            level.Log2Domain);
        for (size_t term = 0; term < level.Terms; ++term) {
            if (term)
                info += ", ";
            info += std::to_string(level.CoefficientBits[term]);
        }
        info += "\r\n";
    }
    return info;
}

// A failed attempt cannot claim the replacement's work or accuracy.
std::string
FormatHierarchicalResult(const RefOrbitReturnMapStats &stats)
{
    std::string info;
    if (stats.FailureIndex) {
        info += std::format("Result = Restarted from Z0 with ordinary arithmetic\r\n"
                            "First rejected orbit point = Z{}\r\n"
                            "Component = {}\r\n"
                            "Reason = {}\r\n"
                            "Discarded orbit points (excluding Z0) = {}\r\n"
                            "Discarded time (ms) = {}\r\n",
                            stats.FailureIndex,
                            stats.FailureComponent,
                            stats.Reason,
                            stats.FailureIndex - 1,
                            stats.DiscardedMilliseconds);
        if (std::string_view{stats.FailureBoundary} != "none")
            info +=
                std::format("Boundary = {}\r\nGap (log2) = {:.3f}\r\nError bound (log2) = {:.3f}\r\n",
                            stats.FailureBoundary,
                            stats.FailureGapLog2,
                            stats.FailureErrorLog2);
        return info;
    }

    info += stats.RecoveryFirst ? "Result = Completed after exact checkpoint recovery\r\n"
                                : "Result = Completed without restart\r\n";
    info += FormatReturnMapWork(stats);
    if (!stats.Repeated && !stats.Endpoints)
        info += std::format("Block selection = {}\r\n", stats.Reason);
    return info;
}

std::string
FormatHierarchicalExecution(const RefOrbitReturnMapStats &stats)
{
    std::string info{"\r\nEngine work:\r\n"};
    if (stats.CpuSteps)
        info += std::format("CPU steps (ST / MT2 / MT3) = {} / {} / {}\r\n",
                            stats.CpuSteps - stats.Mt2Steps - stats.Mt3Steps,
                            stats.Mt2Steps,
                            stats.Mt3Steps);
    if (stats.CpuUpdates)
        info += std::format("CPU updates including training history and recovery = {}\r\n",
                            stats.CpuUpdates);
    if (stats.GpuSamples)
        info += std::format("GPU steps (Direct / NTT) = {} / {}\r\n"
                            "GPU orbit points including lookahead and recapture = {}\r\n",
                            stats.DirectSteps,
                            stats.TransformSteps,
                            stats.GpuSamples);
    info += std::format("Engine switches = {}\r\n"
                        "Precision changes (down / up) = {} / {}\r\n",
                        stats.BackendChanges,
                        stats.PrecisionDrops,
                        stats.PrecisionRises);
    // History recapture is already included in the physical CPU and
    // GPU counts. Logical ordinary steps and skipped interiors count
    // only the rows published to the renderer.
    if (stats.HistoryCpuUpdates || stats.HistoryGpuSamples)
        info += std::format("Training history (CPU updates / GPU orbit points) = {} / {}\r\n",
                            stats.HistoryCpuUpdates,
                            stats.HistoryGpuSamples);
    info += std::format("\r\nRecovery and continuation:\r\n"
                        "Checkpoint restores = {}\r\n"
                        "Ordinary continuations = {}\r\n"
                        "Exact returns = {}\r\n"
                        "Protected prefix steps = {}\r\n",
                        stats.CheckpointRestores,
                        stats.OrdinaryContinuations,
                        stats.ExactReturns,
                        stats.ProtectedSteps);
    if (stats.RecoveryFirst)
        info += std::format("Exact recovery = Z{} to Z{} ({} ms)\r\nReason = {}\r\n",
                            stats.RecoveryFirst,
                            stats.RecoveryThrough,
                            stats.RecoveryMilliseconds,
                            stats.RecoveryReason);
    info += FormatReturnMapBlocks(stats);
    if (stats.Repeated || stats.Endpoints)
        info += std::format(
            "Skipped steps (interiors / endpoints) = {} / {}\r\n", stats.Repeated, stats.Endpoints);
    if (stats.FitWork.Rows || stats.Levels)
        info += "\r\nPolynomial preparation:\r\n";
    if (stats.FitWork.Rows)
        info += std::format("Polynomial preparation including history (ms) = {:.3f}\r\n"
                            "Coefficient rows trained / reused = {} / {}\r\n"
                            "CPU scalar products in coefficient updates = {}\r\n",
                            stats.FitNanoseconds / 1.0e6,
                            stats.FitWork.Rows,
                            stats.FitWork.SharedRows,
                            stats.FitWork.ScalarProducts);
    if (stats.FitWork.DeviceRows)
        info += std::format("CUDA coefficient rows / pieces = {} / {}\r\n",
                            stats.FitWork.DeviceRows,
                            stats.FitWork.DevicePieces);
    if (stats.Levels)
        info += std::format("Polynomial levels = {}\r\n"
                            "Peak fitting threads = {}\r\n"
                            "Shorter fits = {}\r\n"
                            "Last polynomial block length = {}\r\n"
                            "Last polynomial term limit = {}\r\n"
                            "Last leading coefficient precision (bits) = {}\r\n",
                            stats.Levels,
                            stats.MaxFitThreads,
                            stats.ShorterFits,
                            stats.Block,
                            stats.Terms,
                            stats.FitBits);
    info += FormatPolynomialFits(stats);
    if (stats.PrefixSamples)
        info += std::format("\r\nProjection reuse (ordinary steps):\r\nReused projections = {}\r\n"
                            "Fast projection checks = {}\r\n"
                            "Projection runs = {}\r\n"
                            "Longest projection run = {} after Z{}\r\n",
                            stats.PrefixSamples,
                            stats.PrefixFast,
                            stats.PrefixRuns,
                            stats.LongestPrefix,
                            stats.LongestPrefixStart);
    if (stats.NestedCandidates)
        info += std::format("\r\nNested interpolation:\r\n"
                            "Candidate lengths = {}\r\n"
                            "Longest candidate (steps) = {}\r\n"
                            "  Observed pairs / trials = {} / {}\r\n"
                            "Maximum accepted depth = {}\r\n"
                            "Completed nested jumps = {}\r\n"
                            "Steps skipped by nested jumps = {}\r\n"
                            "Prefix margin reduction (bits) = {}\r\n",
                            stats.NestedCandidates,
                            stats.LongestNestedCandidate,
                            stats.LongestNestedPairs,
                            stats.LongestNestedTrials,
                            stats.MaxInterpolationDepth,
                            stats.NestedApplications,
                            stats.NestedSteps,
                            stats.PrefixMarginBits);
    if (stats.PrefixMarginLimit)
        info += std::format("First orbit point without spare margin = Z{}\r\n", stats.PrefixMarginLimit);
    if (stats.SparseAnchors || stats.InterpolationAttempts)
        info += std::format("\r\nInterpolation:\r\nWide anchors = {}\r\n"
                            "Interpolation trials (rejected / total) = {} / {}\r\n"
                            "Rejected by interior / error budget / endpoint = {} / {} / {}\r\n"
                            "Proposals deferred for a longer return (count / steps) = {} / {}\r\n"
                            "Trials without a node set = {}\r\n"
                            "  Insufficient margin / failed weighted estimate = {} / {}\r\n"
                            "  Remainder limited by observations / work / node cap = {} / {} / {}\r\n"
                            "Jumps using early / deep observations = {} / {}\r\n"
                            "Interpolated jumps = {}\r\n"
                            "Longest interpolated jump = {}\r\n"
                            "Interpolated block interiors = {}\r\n"
                            "Jumps by nonzero nodes (1-8 / 9-16 / 17-32 / 33-64 / 65-128)"
                            " = {} / {} / {} / {} / {}\r\n"
                            "Most nonzero nodes in a jump = {}\r\n"
                            "Prefix points scanned = {}\r\n"
                            "Prefix scan time (ms) = {:.3f}\r\n"
                            "Node selection time (ms) = {:.3f}\r\n"
                            "Endpoint evaluations = {}\r\n"
                            "CUDA scalar products for endpoints = {}\r\n"
                            "Interpolation threads (max) = {}\r\n"
                            "Endpoint evaluation time (ms) = {:.3f}\r\n",
                            stats.SparseAnchors,
                            stats.InterpolationRejected,
                            stats.InterpolationAttempts,
                            stats.InterpolationInteriorMisses,
                            stats.InterpolationBudgetMisses,
                            stats.InterpolationEndpointMisses,
                            stats.InterpolationDeferred,
                            stats.InterpolationDeferredSteps,
                            stats.InterpolationSelectionMisses,
                            stats.InterpolationNoMargin,
                            stats.InterpolationWeightLimited,
                            stats.InterpolationHistoryLimited,
                            stats.InterpolationWorkLimited,
                            stats.InterpolationOrderLimited,
                            stats.InterpolationEarlySets,
                            stats.InterpolationDeepSets,
                            stats.InterpolationBlocks,
                            stats.LongestJump,
                            stats.InterpolationRows,
                            stats.InterpolationUpTo8,
                            stats.Interpolation9To16,
                            stats.Interpolation17To32,
                            stats.Interpolation33To64,
                            stats.Interpolation65To128,
                            stats.MaxInterpolationNodes,
                            stats.InterpolationScanRows,
                            stats.InterpolationScanNanoseconds / 1.0e6,
                            stats.InterpolationSelectionNanoseconds / 1.0e6,
                            stats.InterpolationEvaluations,
                            stats.InterpolationDeviceProducts,
                            stats.MaxInterpolationThreads,
                            stats.InterpolationNanoseconds / 1.0e6);
    return info;
}

// A fresh estimate belongs to the requested settings. Once an orbit
// exists, all widths, formats and counters must come from that generation.
std::string
FormatReferencePrecision(const RenderFacts &facts, bool estimate)
{
    const auto &plan = facts.ReferencePlan;
    const auto *orbit = !estimate && facts.Reference ? &*facts.Reference : nullptr;
    const auto *stats = orbit && orbit->ReturnMap ? &*orbit->ReturnMap : nullptr;
    if (orbit && orbit->Imported)
        return orbit->WorkingBits ? std::format("File precision = {} bits\r\n", orbit->WorkingBits) : "";
    if (!orbit && !estimate)
        return {};
    const auto *precision = stats ? &stats->Precision
                            : estimate && RefOrbitBackendPolicy::IsHierarchical(plan.Requested)
                                ? &plan.Precision
                                : nullptr;
    const auto requested = orbit ? orbit->RequestedBits : plan.RequestedBits;
    const uint64_t working = orbit       ? orbit->WorkingBits
                             : precision ? uint64_t{precision->BaseBits} + precision->ExtraBits
                             : plan.Gpu  ? plan.Gpu->WorkingBits()
                                         : plan.Precision.BaseBits;
    const auto base = precision   ? precision->BaseBits
                      : requested ? requested
                      : orbit     ? working
                                  : uint64_t{plan.Precision.BaseBits};
    std::string info{"\r\nReference precision:\r\n"};
    if (base) {
        info += std::format("Base precision = {} ({} bits)\r\n",
                            requested ? std::format("Custom {} bits", requested) : "Auto",
                            base);
    }
    if (precision) {
        const auto &guard = precision->Guard;
        const auto mode = guard.Mode == RefOrbitGuardMode::Custom
                              ? std::format("Custom {} bits", guard.Bits)
                              : std::string(guard.Mode == RefOrbitGuardMode::Auto ? "Auto" : "Off");
        info += std::format(
            "Guard bits = {} ({} extra bits at fixed coordinates)\r\n", mode, precision->ExtraBits);
        if (precision->Reason && guard.Mode != RefOrbitGuardMode::Off)
            info += std::format("Guard decision = {}\r\n", precision->Reason);
        if (precision->Error)
            return info;
        if (precision->ExtraBits)
            info += std::format("Interpolation reserve within guards = {} bits\r\n",
                                precision->InterpolationBits);
    }
    if (working)
        info += std::format("Full arithmetic width = {} bits\r\n", working);
    if (orbit && orbit->ReplayAnchorBits)
        info += std::format("Replay anchor precision = {} bits\r\n", orbit->ReplayAnchorBits);
    const auto active = orbit ? orbit->ActiveLimbs
                        : plan.Gpu && (!precision || RefOrbitBackendPolicy::IsGpu(precision->Start))
                            ? plan.Gpu->ActiveLimbs
                            : 0;
    if (active)
        info += std::format("Full GPU width = {} active / {} storage limbs (32-bit)\r\n",
                            active,
                            orbit ? orbit->StorageLimbs : plan.Gpu->StorageLimbs);
    if (stats && !stats->FailureIndex) {
        const auto target = stats->GpuTarget ? "GPU fused"
                            : stats->StartingEngine == RefOrbitBackend::HierarchicalCpuMT3
                                ? "CPU MT3"
                                : "CPU ST / MT2";
        info += std::format("Arithmetic width (min / max bits) = {} / {}\r\n"
                            "Capture width (min / max bits) = {} / {}\r\n"
                            "Full-width comparison = {}\r\n"
                            "Orbit projection = {}\r\n"
                            "Projection error bound = 1 ULP per component\r\n",
                            stats->MinimumBits,
                            stats->MaximumBits,
                            stats->MinimumCaptureBits,
                            stats->MaximumCaptureBits,
                            target,
                            stats->ProjectionFormat ? stats->ProjectionFormat : "unknown");
    }
    if (orbit && orbit->Dynamic) {
        const auto &dynamic = *orbit->Dynamic;
        info += std::format("MT9 minimum width = {} bits\r\nReduced-width steps = {}\r\n",
                            dynamic.MinimumBits,
                            dynamic.ReducedSteps);
        if (dynamic.Failure != RefOrbitPrecisionFailure::None)
            info += std::format("Fixed MT9 equivalence uncertain at Z{} ({} bits)\r\n",
                                dynamic.FailureIteration,
                                dynamic.FullBits);
    }
    return info;
}

std::string
FormatReferenceSummary(const RenderFacts &facts, bool estimate)
{
    const auto &plan = facts.ReferencePlan;
    const auto *orbit = facts.Reference && !estimate ? &*facts.Reference : nullptr;
    const bool used = facts.Algorithm.RequiresReferencePoints || facts.FormulaPerturbation || orbit;
    if (!used)
        return "Reference orbit = Not used\r\n";
    std::string info =
        estimate ? "\r\nReference orbit (fresh estimate):\r\n" : "\r\nReference orbit:\r\n";
    info +=
        std::format("Reference selection = {}\r\n", RefOrbitBackendPolicy::DisplayName(plan.Requested));
    if (facts.FormulaPerturbation)
        info += "Reference orbit = Custom MPIR (single-threaded)\r\n";
    else if (estimate)
        info += std::format("Planned engine = {}\r\n", plan.PlannedName());
    else if (!orbit)
        info += "Reference orbit = Unavailable\r\n";
    if (orbit) {
        const auto *stats = orbit->ReturnMap ? &*orbit->ReturnMap : nullptr;
        if (stats && stats->StartingEngine != RefOrbitBackend::Auto) {
            info += std::format("Starting engine = {}\r\n",
                                RefOrbitBackendPolicy::DisplayName(stats->StartingEngine));
        }
        if (stats && stats->FailureIndex)
            info += std::format("Replacement engine = {}\r\n", orbit->GeneratorName());
        else if (!stats && (orbit->Imported || plan.Requested != orbit->Generator))
            info += std::format("Reference orbit = {}\r\n", orbit->GeneratorName());
        info += std::format("Reference source = {} (generation {})\r\n",
                            orbit->Imported ? "Loaded"
                            : orbit->Cached ? "Cached"
                                            : "Generated",
                            orbit->Generation);
        if (orbit->Pinned) {
            info += "Reference orbit pinned = Yes\r\n";
            if (!orbit->PinWarnings.empty())
                info += "Forced reuse may hide detail.\r\n";
            for (const auto &reason : orbit->PinWarnings)
                info += "  Warning - " + reason + "\r\n";
        }
        if (orbit->PointFormat)
            info += std::format("Stored coordinate type = {}\r\n", orbit->PointFormat);
        if (orbit->InternalPeriodMaybeZero)
            info += std::format("Detected period = {}\r\n", orbit->InternalPeriodMaybeZero - 1);
        else
            info += "Detected period = none\r\n";
        if (orbit->UncompressedIters)
            info += std::format("Last orbit point = Z{}\r\n", orbit->UncompressedIters - 1);
        if (stats)
            info += FormatHierarchicalResult(*stats);
    }
    if (plan.Requested == RefOrbitBackend::Auto)
        info += std::format("Auto view estimate = {} bits (before reuse padding)\r\n", facts.PolicyBits);
    if (estimate)
        info += "Fresh estimate excludes cache hits and runtime capacity checks.\r\n";
    info += FormatReferencePrecision(facts, estimate);
    if (orbit && orbit->ReturnMap && !orbit->ReturnMap->FailureIndex)
        info += FormatHierarchicalExecution(*orbit->ReturnMap);
    return info;
}

// Compile the shared LA traversal separately so it does not increase register pressure
// in the CPU perturbation loop. This call occurs once per pixel, before that loop.
template <class Reference, typename IterType, class Complex, class OrbitReader, class Observer>
#if defined(_MSC_VER)
__declspec(noinline)
#endif
void
AdvanceCpuLaPixel(Reference &reference,
                  IterType maxIterations,
                  const Complex &deltaC,
                  IterType maxRefIteration,
                  IterType referencePeriod,
                  const OrbitReader &readOrbit,
                  IterType &iterations,
                  IterType &referenceIteration,
                  Complex &deltaZ,
                  Complex &z,
                  Observer &observer)
{
    FractalShark::LA::AdvancePixel(reference,
                                   maxIterations,
                                   deltaC,
                                   maxRefIteration,
                                   referencePeriod,
                                   readOrbit,
                                   iterations,
                                   referenceIteration,
                                   deltaZ,
                                   z,
                                   observer);
}

FractalShark::CpuTraceNumber
CaptureMpirForTrace(const HighPrecision &coordinate)
{
    const auto *value = coordinate.backend();
    FractalShark::CpuTraceNumber result;
    const auto used = static_cast<size_t>(std::abs(value->_mp_size));
    if (used != 0) {
        constexpr auto limbBits = std::numeric_limits<mp_limb_t>::digits;
        result.m_Exponent =
            limbBits * (static_cast<int64_t>(value->_mp_exp) - static_cast<int64_t>(used));
        result.m_Negative = value->_mp_size < 0;
        result.m_Limbs.assign(value->_mp_d, value->_mp_d + used);
    }
    return result;
}

template <class IterType, class T, PerturbExtras PExtras>
void
CaptureCpuReference(FractalShark::CpuRenderTrace &trace,
                    const PointZoomBBConverter &view,
                    const PerturbationResults<IterType, T, PExtras> &results,
                    size_t columns,
                    size_t rows,
                    IterType limit)
{
    trace = {};
    trace.m_Columns = columns;
    trace.m_Rows = rows;
    trace.m_Limit = limit;
    trace.m_Min = {CaptureMpirForTrace(view.GetMinX()), CaptureMpirForTrace(view.GetMinY())};
    trace.m_Max = {CaptureMpirForTrace(view.GetMaxX()), CaptureMpirForTrace(view.GetMaxY())};
    trace.m_Anchor = {CaptureMpirForTrace(results.GetHiX()), CaptureMpirForTrace(results.GetHiY())};
    trace.m_Pixels.resize(columns * rows);
    RefOrbitStorageReader<IterType, T, PExtras> reader{results};
    const auto count = results.GetCountOrbitEntries();
    trace.m_Reference.reserve(count);
    for (size_t index = 0; index < count; ++index) {
        // Match the renderers and LA construction, which read the shared-exponent
        // complex value. Forming it can round one of the separately stored components.
        trace.m_Reference.push_back(
            FractalShark::CpuTraceComplex::Capture(results.GetComplex(reader, index)));
    }
}

template <class IterType, class T, class SubType, PerturbExtras PExtras>
void
CaptureCpuLaTable(FractalShark::CpuRenderTrace &trace,
                  LAReference<IterType, T, SubType, PExtras> &reference)
{
    if (!reference.IsValid()) {
        return;
    }
    for (IterType level = 0; level < reference.GetLAStageCount(); ++level) {
        const auto &stage = reference.GetLAStages()[level];
        FractalShark::CpuTraceStage record;
        record.m_Threshold = FractalShark::CpuTraceNumber::Capture(stage.LAThresholdC);
        record.m_Rows.reserve(stage.MacroItCount + 1);
        for (IterType slot = 0; slot <= stage.MacroItCount; ++slot) {
            const auto row = reference.LogicalRow(stage.LAIndex + slot);
            const auto &index = row.GetLAi();
            record.m_Rows.push_back({index.StepLength,
                                     index.NextStageLAIndex,
                                     FractalShark::CpuTraceComplex::Capture(row.Ref),
                                     FractalShark::CpuTraceComplex::Capture(row.ZCoeff),
                                     FractalShark::CpuTraceComplex::Capture(row.CCoeff),
                                     FractalShark::CpuTraceNumber::Capture(row.LAThreshold),
                                     FractalShark::CpuTraceNumber::Capture(row.LAThresholdC)});
        }
        trace.m_Stages.push_back(std::move(record));
    }
}

template <class T>
void
RecordCpuBailout(FractalShark::CpuTracePixel &pixel,
                 FractalShark::CpuTraceEvent::Kind kind,
                 uint64_t begin,
                 uint64_t length,
                 uint64_t reference,
                 const T &real,
                 const T &imag,
                 const T &magnitude,
                 bool escaped)
{
    FractalShark::CpuTraceEvent event;
    event.m_Kind = kind;
    event.m_Begin = begin;
    event.m_Length = length;
    event.m_Reference = reference;
    event.m_Value = {FractalShark::CpuTraceNumber::Capture(real),
                     FractalShark::CpuTraceNumber::Capture(imag)};
    event.m_Magnitude = FractalShark::CpuTraceNumber::Capture(magnitude);
    event.m_HasMagnitude = true;
    event.m_Escaped = escaped;
    pixel.m_Events.push_back(std::move(event));
    if (kind == FractalShark::CpuTraceEvent::Kind::Scalar && escaped) {
        pixel.m_Escaped = true;
    }
}

template <class T>
bool
IsRenderCoordinateZero(const T &value)
{
    if constexpr (requires { value == T{}; }) {
        return value == T{};
    } else if constexpr (requires {
                             value.head;
                             value.tail;
                         }) {
        return value.head == 0 && value.tail == 0;
    } else if constexpr (requires {
                             value.x;
                             value.y;
                             value.z;
                             value.w;
                         }) {
        return value.x == 0 && value.y == 0 && value.z == 0 && value.w == 0;
    } else {
        static_assert(sizeof(T) == 0, "Unsupported GPU coordinate type");
    }
}
} // namespace

Fractal::Fractal(int width,
                 int height,
                 void *nativeWindow,
                 bool UseSensoCursor,
                 uint64_t commitLimitInBytes,
                 bool hostOwnedGlPresentation,
                 GpuMode gpuMode)
    : m_RefOrbit{*this, commitLimitInBytes}, m_FormulaRefOrbit{commitLimitInBytes},
      m_CommitLimitInBytes{commitLimitInBytes}, m_HostOwnedGlPresentation{hostOwnedGlPresentation},
      m_GpuMode{gpuMode}
{
    Initialize(width, height, nativeWindow, UseSensoCursor, gpuMode);
}

Fractal::~Fractal() { Uninitialize(); }

void
Fractal::Initialize(int width, int height, void *nativeWindow, bool UseSensoCursor, GpuMode gpuMode)
{
    m_BypassGpu = true;
    std::jthread setupThread;
    if (gpuMode == GpuMode::Auto) {
        setupThread = std::jthread{[this] {
            auto res = GPURenderer::TestCudaIsWorking(m_GpuDiagnostics);

            if (!res) {
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "CUDA initialization failed.  GPU rendering will be disabled.";
                MessageBoxCudaError(res, __FILE__, __LINE__);
                m_BypassGpu = true;
                return;
            }

            m_BypassGpu = false;
        }};
    }

    // Create the control-key-down/mouse-movement-monitoring thread.
    if (nativeWindow != nullptr) {
        m_NativeWindow = nativeWindow;
        m_AbortMonitor = std::make_unique<AbortMonitor>(UseSensoCursor);
    } else {
        m_NativeWindow = nullptr;
    }

    // This one needs to be done before setting up the view.
    if (setupThread.joinable()) {
        setupThread.join();
    }

    InitialDefaultViewAndSettings(width, height);

    // ResetDimensions has already allocated storage for a sized window.
    // Headless callers can defer sizing until after construction.
    if (m_ItersMemoryStorage.empty())
        InitializeMemory();

    // Prepare GUI workers before the splash closes. Palette data belongs to
    // the first actual draw and is independent of these per-worker buffers.
    if (m_NativeWindow && !m_BypassGpu && !RequiresUseLocalColor() && m_CurIters.m_Width &&
        m_CurIters.m_Height) {
        const auto prepare = [&]<typename T>(GPURenderer &renderer) {
            return renderer.InitializeWorkspace<T>(static_cast<uint32_t>(m_CurIters.m_Width),
                                                   static_cast<uint32_t>(m_CurIters.m_Height),
                                                   static_cast<uint32_t>(m_CurIters.m_Antialiasing),
                                                   true);
        };
        for (auto &renderer : m_Renderers) {
            const auto error = m_CurIters.GetIterType() == IterTypeEnum::Bits32
                                   ? prepare.operator()<uint32_t>(renderer)
                                   : prepare.operator()<uint64_t>(renderer);
            const auto result = error ? error : renderer.SyncComputeStream();
            if (result) {
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "CUDA workspace initialization failed, using CPU rendering. "
                    << GPURenderer::ConvertErrorToString(result);
                m_BypassGpu = true;
                break;
            }
        }
    }

    m_SavePool = std::make_unique<FractalSaveThreadPool>(
        std::thread::hardware_concurrency(), [] { return FractalShark::Platform::GetMemoryLoad(); });

    // Initialize the render thread pool
    m_RenderPool = std::make_unique<RenderThreadPool>(this, m_NativeWindow, m_HostOwnedGlPresentation);

    // Initialize the feature finder orchestrator
    m_FeatureOrchestrator = std::make_unique<FeatureFinderOrchestrator>(*this);
}

void
Fractal::InitializeMemory()
{
    // Wait until anyone using any of this memory is done.
    if (m_SavePool) {
        m_SavePool->Cleanup(true);
    }

    // Workers always use the requested layout. Keep a slot for the first
    // publication at this layout, even when it retires an incompatible frame.
    static constexpr size_t NumContainers = 1 + NumRenderers + 2;
    std::vector<ItersMemoryContainer> storage;
    storage.reserve(NumContainers);
    for (size_t i = 0; i < NumContainers; ++i)
        storage.emplace_back(GetIterType(), m_ScrnWidth, m_ScrnHeight, GetGpuAntialiasing());

    {
        std::lock_guard lock(m_ItersMemoryStorageLock);
        m_ItersMemoryStorage.swap(storage);
        if (!GetCompletedView()) {
            m_CurIters = std::move(m_ItersMemoryStorage.back());
            m_ItersMemoryStorage.pop_back();
        }
    }
    m_ItersMemoryStorageCV.notify_all();
}

const PresentedViewState *
Fractal::GetCompletedView() const
{
    return m_RenderPool && m_RenderPool->m_PublishedView ? &*m_RenderPool->m_PublishedView : nullptr;
}

uint32_t
Fractal::InitializeGPUMemory(RendererIndex idx, bool expectedReuse, ItersMemoryContainer &itersMemory)
{
    if (m_BypassGpu) {
        return 1;
    }

    auto &renderer = GetRenderer(idx);
    uint32_t res;
    if (itersMemory.GetIterType() == IterTypeEnum::Bits32) {
        res = renderer.InitializeMemory<uint32_t>((uint32_t)itersMemory.m_Width,
                                                  (uint32_t)itersMemory.m_Height,
                                                  (uint32_t)itersMemory.m_Antialiasing,
                                                  m_Palette.GetSource(),
                                                  m_Palette.GetAuxDepth(),
                                                  m_Palette.GetMapping(),
                                                  GetMaxIterations<uint32_t>(),
                                                  m_Palette.GetPaletteGeneration(),
                                                  expectedReuse);
    } else {
        res = renderer.InitializeMemory<uint64_t>((uint32_t)itersMemory.m_Width,
                                                  (uint32_t)itersMemory.m_Height,
                                                  (uint32_t)itersMemory.m_Antialiasing,
                                                  m_Palette.GetSource(),
                                                  m_Palette.GetAuxDepth(),
                                                  m_Palette.GetMapping(),
                                                  GetMaxIterations<uint64_t>(),
                                                  m_Palette.GetPaletteGeneration(),
                                                  expectedReuse);
    }

    // A failed workspace allocation (especially a large export) does not
    // disable CUDA for unrelated views or later recolors.
    return res;
}

void
Fractal::ReturnIterMemory(ItersMemoryContainer &&toReturn)
{
    std::unique_lock<std::mutex> lock(m_ItersMemoryStorageLock);

    // Discard containers with stale dimensions or antialiasing (from before a resize/AA change)
    if (toReturn.m_OutputWidth != m_ScrnWidth || toReturn.m_OutputHeight != m_ScrnHeight ||
        toReturn.m_Antialiasing != m_GpuAntialiasing || toReturn.GetIterType() != m_IterType) {
        return;
    }

    // A resize back to an earlier layout can make a retired buffer match
    // again. Returning it from a save destructor must never grow the pool.
    if (m_ItersMemoryStorage.size() == m_ItersMemoryStorage.capacity())
        return;
    m_ItersMemoryStorage.push_back(std::move(toReturn));
    lock.unlock();
    m_ItersMemoryStorageCV.notify_one();
}

ItersMemoryContainer
Fractal::AcquireItersMemory()
{
    std::unique_lock<std::mutex> lock(m_ItersMemoryStorageLock);
    m_ItersMemoryStorageCV.wait(lock, [this] { return !m_ItersMemoryStorage.empty(); });
    auto container = std::move(m_ItersMemoryStorage.back());
    m_ItersMemoryStorage.pop_back();
    return container;
}

void
Fractal::SetCurItersMemory()
{
    m_CurIters = AcquireItersMemory();
    ChangedMakeDirty();
    if (m_RenderPool)
        m_RenderPool->InvalidatePublishedIters();
}

void
Fractal::Uninitialize()
{
    // Shutdown the render thread pool first
    if (m_RenderPool) {
        m_RenderPool->Shutdown();
        m_RenderPool.reset();
    }

    if (m_SavePool) {
        m_SavePool->Shutdown();
        m_SavePool.reset();
    }

    // Get rid of the abort thread, if we created one.
    m_AbortMonitor.reset();
}

//////////////////////////////////////////////////////////////////////////////
// Resets the dimensions of the screen to width x height.
//////////////////////////////////////////////////////////////////////////////
void
Fractal::ResetDimensions(size_t width, size_t height, uint32_t gpuAntialiasing)
{
    if (m_OrbitView) {
        if (width != SIZE_MAX && height != SIZE_MAX)
            m_OrbitView->Resize(width, height);
        return;
    }
    if (width == SIZE_MAX) {
        width = m_ScrnWidth;
    }
    if (height == SIZE_MAX) {
        height = m_ScrnHeight;
    }

    if (gpuAntialiasing == UINT32_MAX) {
        gpuAntialiasing = m_GpuAntialiasing;
    }

    if (gpuAntialiasing > 4) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << L"You're doing it wrong.  4x is max == 16 samples per pixel";
        gpuAntialiasing = 4;
    }

    if (m_ScrnWidth != width || m_ScrnHeight != height || m_GpuAntialiasing != gpuAntialiasing) {
        // Never drain while holding the storage mutex: moved saves return buffers
        // through that same mutex before their outstanding reservation is released.
        if (m_SavePool) {
            m_SavePool->Cleanup(true);
        }
        {
            std::lock_guard lock(m_ItersMemoryStorageLock);
            m_ScrnWidth = width;
            m_ScrnHeight = height;
            m_GpuAntialiasing = gpuAntialiasing;
        }

        m_ChangedScrn = true;

        if (m_ScrnWidth != 0 && m_ScrnHeight != 0) {
            SquareCurrentView();
            InitializeMemory();
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Recenters the view to the coordinates specified.  Note that the coordinates
// are "calculator coordinates," not screen coordinates.
//////////////////////////////////////////////////////////////////////////////
void
Fractal::SetPrecision()
{
    auto precInBits = GetPrecision();
    m_Ptz.SetPrecision(precInBits);
}

void
Fractal::SetPrecision(uint64_t prec)
{
    m_Ptz.SetPrecision(prec);
}

// void Fractal::SetPrecision(PointZoomBBConverter &ptz, bool requiresReuse) {
//     auto precInBits = GetPrecision(ptz, requiresReuse);
//     ptz.SetPrecision(precInBits);
// }

uint64_t
Fractal::GetPrecision() const
{
    return Fractal::GetPrecision(m_Ptz, m_RefOrbit.RequiresReuse());
}

uint64_t
Fractal::GetPrecision(const PointZoomBBConverter &ptz, bool requiresReuse)
{

    return PrecisionCalculator::GetPrecision(ptz, requiresReuse);
}

bool
Fractal::RecenterViewCalc(const PointZoomBBConverter &ptz)
{
    if (m_OrbitView) {
        if (ptz.Degenerate())
            return false;
        m_OrbitView->View = ptz;
        SquareCurrentView();
        return true;
    }
    SaveCurPos();

    m_Ptz = ptz;
    m_RefOrbit.ResetGuess();

    SetPrecision();
    SquareCurrentView();

    m_ChangedWindow = true;
    return true;
}

void
Fractal::SetOfflineView(const PointZoomBBConverter &ptz)
{
    m_Ptz = ptz;
    m_RefOrbit.ResetGuess();
    SetPrecision();
    SquareCurrentView();
    m_ChangedWindow = true;
}

//////////////////////////////////////////////////////////////////////////////
// Recenters the view to the the given screen coordinates.  Translates the
// screen coordinates to calculator coordinates, using whatever dimensions were
// specified when the Fractal object was constructed or whatever coordinates
// were given to the last call to the Reset function.
//////////////////////////////////////////////////////////////////////////////
bool
Fractal::RecenterViewScreen(FractalShark::Platform::ScreenRect rect)
{
    if (!m_OrbitView)
        SaveCurPos();

    HighPrecision newMinX = XFromScreenToCalc(HighPrecision{rect.left});
    HighPrecision newMaxX = XFromScreenToCalc(HighPrecision{rect.right});
    HighPrecision newMinY = YFromScreenToCalc(HighPrecision{rect.top});
    HighPrecision newMaxY = YFromScreenToCalc(HighPrecision{rect.bottom});

    if (newMaxX < newMinX) {
        std::swap(newMinX, newMaxX);
    }

    if (rect.right < rect.left) {
        std::swap(rect.left, rect.right);
    }

    if (newMaxY < newMinY) {
        std::swap(newMinY, newMaxY);
    }

    if (rect.bottom < rect.top) {
        std::swap(rect.top, rect.bottom);
    }

    if (newMinX == newMaxX) {
        return false;
    }

    if (newMinY == newMaxY) {
        return false;
    }

    if (m_OrbitView)
        return RecenterViewCalc(PointZoomBBConverter{
            newMinX, newMinY, newMaxX, newMaxY, PointZoomBBConverter::TestMode::Disabled});
    // An offscreen selection has no visible region to use for a reference guess.
    m_RefOrbit.ResetGuess();

    if (GetRenderAlgorithm().RequiresReferencePoints) {
        const int64_t left = std::max<int64_t>(std::min(rect.left, rect.right), 0);
        const int64_t right =
            std::min<int64_t>(std::max(rect.left, rect.right), static_cast<int64_t>(m_ScrnWidth));
        const int64_t top = std::max<int64_t>(std::min(rect.top, rect.bottom), 0);
        const int64_t bottom =
            std::min<int64_t>(std::max(rect.top, rect.bottom), static_cast<int64_t>(m_ScrnHeight));

        if (left < right && top < bottom) {
            const HighPrecision centerX =
                (HighPrecision{left} + HighPrecision{right}) / HighPrecision{2};
            const HighPrecision centerY =
                (HighPrecision{top} + HighPrecision{bottom}) / HighPrecision{2};
            m_RefOrbit.ResetGuess(XFromScreenToCalc(centerX), YFromScreenToCalc(centerY));
        }
    }

    m_Ptz = PointZoomBBConverter{
        newMinX, newMinY, newMaxX, newMaxY, PointZoomBBConverter::TestMode::Enabled};

    SetPrecision();
    SquareCurrentView();

    m_ChangedWindow = true;
    return true;
}

//////////////////////////////////////////////////////////////////////////////
// Recenters the view to the given point specified by x, y, which are screen
// cordinates.  These screen coordinates are translated to calculator coordinates
// for you.
//////////////////////////////////////////////////////////////////////////////
bool
Fractal::CenterAtPoint(size_t x, size_t y)
{
    const HighPrecision newCenterX = XFromScreenToCalc((HighPrecision)x);
    const HighPrecision newCenterY = YFromScreenToCalc((HighPrecision)y);
    auto ptz = NavigationView().Recentered(newCenterX, newCenterY);
    return RecenterViewCalc(ptz);
}

void
Fractal::ZoomAtCenter(double factor)
{
    auto ptz = NavigationView().ZoomedAtCenter(factor);
    RecenterViewCalc(ptz);
}

// This one recenters and zooms in on the mouse cursor.
// This one is better with the keyboard.
void
Fractal::ZoomRecentered(size_t scrnX, size_t scrnY, double factor)
{
    const HighPrecision calcX = XFromScreenToCalc((HighPrecision)scrnX);
    const HighPrecision calcY = YFromScreenToCalc((HighPrecision)scrnY);
    auto ptz = NavigationView().ZoomedRecentered(calcX, calcY, factor);
    RecenterViewCalc(ptz);
}

// The idea is to zoom in on the mouse cursor, without also recentering it.
// This one is better with the wheel.
void
Fractal::ZoomTowardPoint(size_t scrnX, size_t scrnY, double factor)
{
    const HighPrecision calcX = XFromScreenToCalc((HighPrecision)scrnX);
    const HighPrecision calcY = YFromScreenToCalc((HighPrecision)scrnY);
    auto ptz = NavigationView().ZoomedTowardPoint(calcX, calcY, factor);
    RecenterViewCalc(ptz);
}

void
Fractal::PanByFraction(double fracX, double fracY)
{
    const HighPrecision dx =
        (NavigationView().GetMaxX() - NavigationView().GetMinX()) * HighPrecision{fracX};
    const HighPrecision dy =
        (NavigationView().GetMaxY() - NavigationView().GetMinY()) * HighPrecision{fracY};
    auto ptz = NavigationView().Panned(dx, dy);
    RecenterViewCalc(ptz);
}

void
Fractal::InitialDefaultViewAndSettings(int width, int height)
{
    // Note!  This specific setting is overridden in MainWindow via a hardcoded
    // commandDispatcher.Dispatch(IDM_ALG_AUTO); call
    const bool success = SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO));
    if (!success && !m_BypassGpu) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Error: could not set default render algorithm.";
    }

    SetIterationPrecision(1);

    m_RefOrbit.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::HierarchicalReturnMap);
    m_RefOrbit.ResetGuess();

    DefaultCompressionErrorExp(CompressionError::Low);
    DefaultCompressionErrorExp(CompressionError::Intermediate);
    if (width != 0 && height != 0) {
        ResetDimensions(width, height, 1);
    } else {
        ResetDimensions(SIZE_MAX, SIZE_MAX, 1);
    }

    // SetIterType(IterTypeEnum::Bits64);
    SetIterType(IterTypeEnum::Bits32);

    SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    // SetResultsAutosave(AddPointOptions::DontSave);
    LoadPerturbationOrbits();
    View(0);
    // View(5);
    // View(11);
    // View(14);
    // View(27); // extremely hard

    m_Palette.SetDefaults();
    UsePaletteType(FractalPaletteType::Default);

    // Make sure the screen is completely redrawn the first time.
    ChangedMakeDirty();

    // Doesn't do anything with the palette.
}

template <Fractal::AutoZoomHeuristic h>
void
Fractal::AutoZoom()
{
    static_assert(h != AutoZoomHeuristic::Feature && h != AutoZoomHeuristic::FeatureNoSave,
                  "Use AutoZoom<AutoZoomHeuristic::Feature>(clientX, clientY) for feature autozoom.");
    AutoZoomer(*this).Run<h>();
}

template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::Max>();
template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::FilamentTip>();

template <Fractal::AutoZoomHeuristic h>
void
Fractal::AutoZoom(int clientX, int clientY)
{
    if constexpr (h == AutoZoomHeuristic::Feature) {
        AutoZoomer(*this).RunFeatureAtPoint(clientX, clientY, FeatureFinderCheckpointSavePolicy::Save);
    } else if constexpr (h == AutoZoomHeuristic::FeatureNoSave) {
        AutoZoomer(*this).RunFeatureAtPoint(
            clientX, clientY, FeatureFinderCheckpointSavePolicy::PreserveExisting);
    } else {
        AutoZoom<h>();
    }
}

template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::Max>(int, int);
template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::Feature>(int, int);
template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::FeatureNoSave>(int, int);
template void Fractal::AutoZoom<Fractal::AutoZoomHeuristic::FilamentTip>(int, int);

//////////////////////////////////////////////////////////////////////////////
// Resets the fractal to the standard view.
// Make sure the view is square on all monitors at all weird aspect ratios.
//////////////////////////////////////////////////////////////////////////////
void
Fractal::View(size_t view, bool includeMsgBox)
{
    auto preset =
        GetViewPreset(view,
                      DefaultIterations,
                      DefaultCompressionExp[static_cast<size_t>(CompressionError::Low)],
                      DefaultCompressionExp[static_cast<size_t>(CompressionError::Intermediate)]);

    if (includeMsgBox && !preset.warningMessage.empty()) {
        FractalShark::Platform::ShowWarning(preset.warningMessage.c_str());
    }

    ResetDimensions(SIZE_MAX, SIZE_MAX, preset.gpuAntialiasing);
    SetCompressionErrorExp(CompressionError::Low, preset.compressionErrorExpLow);
    SetCompressionErrorExp(CompressionError::Intermediate, preset.compressionErrorExpIntermediate);
    SetIterType(preset.iterType);
    SetNumIterations<IterTypeFull>(preset.numIterations);

    if (preset.useRelaxedLAAcceptance) {
        m_LAParameters.SetAcceptance(LAParameters::Acceptance::Relaxed);
    }

    PointZoomBBConverter convert{
        preset.minX, preset.minY, preset.maxX, preset.maxY, PointZoomBBConverter::TestMode::Enabled};
    RecenterViewCalc(convert);
}

//////////////////////////////////////////////////////////////////////////////
// This function will "square" the current view, and it will take into account the
// aspect ratio of the monitor!  Wowee!  Thus, the view really is "square" even if
// your resolution is 1024x768 or some other "nonsquare" resolution.
//////////////////////////////////////////////////////////////////////////////
void
Fractal::SquareCurrentView()
{
    if (m_OrbitView) {
        m_OrbitView->View.SquareAspectRatio(m_OrbitView->Width, m_OrbitView->Height);
        return;
    }
    m_Ptz.SquareAspectRatio(m_ScrnWidth, m_ScrnHeight);
    NormalizeOrbitStorage();
    m_ChangedWindow = true;
    CleanupThreads(false);
}

//////////////////////////////////////////////////////////////////////////////
// Returns to the previous view.
//////////////////////////////////////////////////////////////////////////////
bool
Fractal::Back()
{
    if (!m_PrevPtz.empty()) {
        m_Ptz = m_PrevPtz.back();
        NormalizeOrbitStorage();
        SetPrecision();
        m_RefOrbit.ResetGuess();

        m_PrevPtz.pop_back();

        m_ChangedWindow = true;
        return true;
    }

    return false;
}

//////////////////////////////////////////////////////////////////////////////
// Call this before modifying the calculator window.
// This allows the user to use the "Back" function to return to
// the previous coordinates.
//////////////////////////////////////////////////////////////////////////////
void
Fractal::SaveCurPos()
{
    if (!m_Ptz.Degenerate()) {
        m_PrevPtz.push_back(m_Ptz);
    }
}

///////////////////////////////////////////////////////////////////////////////
// Functions for dealing with the number of iterations
///////////////////////////////////////////////////////////////////////////////
template <typename IterType>
void
Fractal::SetNumIterations(IterTypeFull num)
{
    if (num <= GetMaxIterations<IterType>()) {
        m_NumIterations = num;
    } else {
        m_NumIterations = GetMaxIterations<IterType>();
    }

    m_ChangedIterations = true;
}

template void Fractal::SetNumIterations<uint32_t>(IterTypeFull);
template void Fractal::SetNumIterations<uint64_t>(IterTypeFull);

template <typename IterType>
IterType
Fractal::GetNumIterations() const
{
    if constexpr (std::is_same<IterType, uint32_t>::value) {
        if (m_NumIterations > GetMaxIterations<IterType>()) {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Iteration limit exceeded somehow.";
            m_NumIterations = GetMaxIterations<IterType>();
            return GetMaxIterations<IterType>();
        }
    } else {
        static_assert(std::is_same<IterType, uint64_t>::value, "!");
    }
    return (IterType)m_NumIterations;
}

template uint32_t Fractal::GetNumIterations<uint32_t>() const;
template uint64_t Fractal::GetNumIterations<uint64_t>() const;

IterTypeFull
Fractal::GetMaxIterationsRT() const
{
    if (GetIterType() == IterTypeEnum::Bits32) {
        return GetMaxIterations<uint32_t>();
    } else {
        return GetMaxIterations<uint64_t>();
    }
}

void
Fractal::SetIterType(IterTypeEnum type)
{
    if (m_IterType != type) {
        if (m_SavePool) {
            m_SavePool->Cleanup(true);
        }
        {
            std::lock_guard lock(m_ItersMemoryStorageLock);
            m_IterType = type;
        }
        m_ChangedIterations = true;
        InitializeMemory();
    }
}

HighPrecision
Fractal::GetZoomFactor() const
{
    return m_Ptz.GetZoomFactor();
}

void
Fractal::ToggleReferenceOrbitPin()
{
    // A queued mutation owns the same lock as publication. Pin the orbit of
    // the completed frame, even if a subsequent lookup inspected another one.
    if (ReferenceOrbitPinned()) {
        m_RefOrbit.PinReferenceOrbit(0);
        return;
    }
    const auto *view = GetCompletedView();
    if (!view || !view->Facts.Reference || !CanShowReferenceOrbit())
        throw RefOrbitRenderError("No completed reference orbit is available to pin.");
    m_RefOrbit.PinReferenceOrbit(view->Facts.Reference->Generation);
}

void
Fractal::SetPerturbationAlg(RefOrbitCalc::PerturbationAlg alg)
{
    m_RefOrbit.SetPerturbationAlg(alg);
}

RefOrbitCalc::PerturbationAlg
Fractal::GetRequestedPerturbationAlg() const
{
    return m_RefOrbit.GetRequestedPerturbationAlg();
}

RefOrbitCalc::PerturbationAlg
Fractal::GetPerturbationAlg() const
{
    return m_RefOrbit.GetPerturbationAlg();
}

void
Fractal::SetHierarchicalGuard(RefOrbitGuard guard)
{
    if (guard != GetHierarchicalGuard()) {
        m_RefOrbit.SetHierarchicalGuard(guard);
        if (RefOrbitBackendPolicy::IsHierarchical(GetRequestedPerturbationAlg()))
            ForceRecalc();
    }
}

void
Fractal::SetReferencePrecisionOverride(uint64_t bits)
{
    if (bits != m_RefOrbit.GetReferencePrecisionOverride()) {
        m_RefOrbit.SetReferencePrecisionOverride(bits);
        m_FormulaRefOrbit.ClearPerturbationResults();
        ForceRecalc();
    }
}

uint64_t
Fractal::GetReferencePrecisionOverride() const
{
    return m_RefOrbit.GetReferencePrecisionOverride();
}

void
Fractal::ClearPerturbationResults(RefOrbitCalc::PerturbationResultType type)
{
    m_RefOrbit.ClearPerturbationResults(type);
    if (type != RefOrbitCalc::PerturbationResultType::LAOnly)
        m_FormulaRefOrbit.ClearPerturbationResults();
}

void
Fractal::SavePerturbationOrbits()
{
    m_RefOrbit.SaveAllOrbits();
}

void
Fractal::LoadPerturbationOrbits()
{
    ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    m_RefOrbit.LoadAllOrbits();
}

IterTypeEnum
Fractal::GetIterType() const
{
    //
    // Returns the current iteration type
    //

    return m_IterType;
}

void
Fractal::ResetNumIterations()
{
    //
    // Resets the number of iterations to the default value.
    //

    m_NumIterations = DefaultIterations;
    m_ChangedIterations = true;
}

RenderAlgorithmEnum
Fractal::ResolveAutoRenderAlgorithm(const HighPrecision &zoomFactor, bool gpuAvailable)
{
    // Compare the original binary64 cutoffs directly against the MPIR zoom.
    // Converting the zoom to double instead would lose the distinction just
    // below a cutoff. Constructing an mpf for each cutoff costs a heap call.
    constexpr double directLimit = 1e4;
    constexpr double perturbationLimit = 1e9;
    constexpr double hdrLimit = 1e34;
    if (!gpuAvailable) {
        if (mpf_cmp_d(zoomFactor.backend(), perturbationLimit) < 0)
            return RenderAlgorithmEnum::Cpu64;
        if (mpf_cmp_d(zoomFactor.backend(), hdrLimit) < 0)
            return RenderAlgorithmEnum::Cpu64PerturbedBLA;
        return RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR;
    }

    if (mpf_cmp_d(zoomFactor.backend(), directLimit) < 0)
        return RenderAlgorithmEnum::Gpu1x32;
    // The legacy PO renderer consumes only the orbit. Avoid building a table here.
    if (mpf_cmp_d(zoomFactor.backend(), perturbationLimit) < 0)
        return RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO;
    // Match the range transition for location-only imports. HDR extends the exponent
    // range while retaining a single-precision significand.
    if (mpf_cmp_d(zoomFactor.backend(), hdrLimit) < 0)
        return RenderAlgorithmEnum::Gpu1x32PerturbedLAv3;
    return RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3;
}

void
Fractal::SetOrbitStorage(RefOrbitStorageOptions options)
{
    const auto selected = SupportsOrbitStorage(GetRenderAlgorithm().Algorithm)
                              ? NormalizeRefOrbitStorage(options)
                              : RefOrbitStorageOptions{};
    if (m_OrbitStorage == selected)
        return;
    m_OrbitStorage = selected;
    m_RefOrbit.ResetLastUsedOrbit();
    ForceRecalc();
}

void
Fractal::NormalizeOrbitStorage()
{
    // Apply this at the mutation boundary. A getter must never mutate the
    // selection, and zooming back in cannot restore a hidden old preference.
    if (m_OrbitStorage.Method != RefOrbitStorageMode::Uncompressed &&
        !SupportsOrbitStorage(GetRenderAlgorithm().Algorithm))
        SetOrbitStorage({});
}

RenderAlgorithm
Fractal::GetRenderAlgorithm() const
{
    return AlgorithmForView(m_Ptz);
}

RenderAlgorithm
Fractal::AlgorithmForView(const PointZoomBBConverter &view) const
{
    if (m_RenderAlgorithm.Algorithm != RenderAlgorithmEnum::AUTO)
        return m_RenderAlgorithm;
    return GetRenderAlgorithmTupleEntry(ResolveAutoRenderAlgorithm(view.GetZoomFactor(), !m_BypassGpu));
}

void
Fractal::InstallFormula(std::unique_ptr<Formula::Kernel> kernel)
{
    if (!kernel || m_BypassGpu)
        throw FractalSharkSeriousException("Custom formulas require an active GPU");
    const auto algorithm = Formula::Algorithm(kernel->Requested);
    m_Formula = std::move(kernel);
    if (!SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)))
        throw FractalSharkSeriousException("Cannot activate custom formula");
    ForceRecalc();
}

RenderJobHandle
Fractal::EnqueueFormula(std::unique_ptr<Formula::Kernel> kernel)
{
    // Exclusive jobs wait for the preceding streams to finish before
    // destroying the old library. Navigation cannot supersede an edit.
    return m_RenderPool->EnqueueIfChanged(
        "apply custom formula",
        [kernel = std::move(kernel)](Fractal &target) mutable {
            target.InstallFormula(std::move(kernel));
            return true;
        },
        true);
}

bool
Fractal::SetRenderAlgorithm(RenderAlgorithm alg)
{
    return ApplyRenderAlgorithm(alg, false);
}

bool
Fractal::ApplyRenderAlgorithm(RenderAlgorithm alg, bool keepImportedReference)
{
    if (IsCustomFormula(alg.Algorithm) &&
        (m_BypassGpu || !m_Formula || Formula::Algorithm(m_Formula->Requested) != alg.Algorithm))
        return false;
    bool ret = true;
    if (m_BypassGpu) {
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Bypassing GPU in effect: CPU-only render algorithms enforced.";
        if (alg.Gpu == RequiresGpu::Yes && alg.Algorithm != RenderAlgorithmEnum::AUTO) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Bypassing GPU: Forcing CPU64 render algorithm.";
            alg = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);
            ret = false;
        }
    }

    m_RenderAlgorithm = alg;
    NormalizeOrbitStorage();
    // An ordinary switch invalidates the previous selection. A saved-
    // precision load already installed a reference for this algorithm.
    // Keep it available for inspection or re-export before the first frame.
    if (!keepImportedReference || !ret)
        m_RefOrbit.ResetLastUsedOrbit();
    return ret;
}

const char *
Fractal::GetRenderAlgorithmName() const
{
    return GetRenderAlgorithmName(GetRenderAlgorithm());
}

const char *
Fractal::GetRenderAlgorithmName(RenderAlgorithm alg)
{
    //
    // Returns the name of the render algorithm
    //

    return alg.AlgorithmStr;
}

const HighPrecision &
Fractal::GetCompressionError(CompressionError err) const
{
    return m_CompressionError[static_cast<size_t>(err)];
}

int32_t
Fractal::GetCompressionErrorExp(CompressionError err) const
{
    return m_CompressionExp[static_cast<size_t>(err)];
}

void
Fractal::IncCompressionError(CompressionError err, int32_t amount)
{
    size_t errIndex = static_cast<size_t>(err);
    if (m_CompressionExp[errIndex] >= 1000) {
        return;
    }

    m_CompressionExp[errIndex] += amount;
    m_CompressionError[errIndex] = HighPrecision{10.0}.power(m_CompressionExp[errIndex]);
    ChangedMakeDirty();
}

void
Fractal::DecCompressionError(CompressionError err, int32_t amount)
{
    size_t errIndex = static_cast<size_t>(err);
    if (m_CompressionExp[errIndex] <= 1) {
        return;
    }

    m_CompressionExp[errIndex] -= amount;
    m_CompressionError[errIndex] = HighPrecision{10.0}.power(m_CompressionExp[errIndex]);
    ChangedMakeDirty();
}

void
Fractal::SetCompressionErrorExp(CompressionError err, int32_t CompressionExp)
{
    size_t errIndex = static_cast<size_t>(err);

    if (CompressionExp >= 1000) {
        CompressionExp = 1000;
    }

    m_CompressionExp[errIndex] = CompressionExp;
    m_CompressionError[errIndex] = HighPrecision{10.0}.power(m_CompressionExp[errIndex]);
    ChangedMakeDirty();
}

void
Fractal::DefaultCompressionErrorExp(CompressionError err)
{
    size_t errIndex = static_cast<size_t>(err);
    m_CompressionExp[errIndex] = DefaultCompressionExp[errIndex];
    m_CompressionError[errIndex] = HighPrecision{10.0}.power(m_CompressionExp[errIndex]);
    ChangedMakeDirty();
}

///////////////////////////////////////////////////////////////////////////////
// Functions for drawing the fractal
///////////////////////////////////////////////////////////////////////////////
bool
Fractal::RequiresUseLocalColor() const
{
    return GetRenderAlgorithm().UseLocalColor;
}

void
Fractal::CalcFractal(bool drawFractal)
{
    CalcFractal(drawFractal, true);
}

void
Fractal::CalcFractal(bool drawFractal, bool resetStopCalculatingBeforeRender)
{
    if (!ChangedIsDirty() || !m_ScrnWidth || !m_ScrnHeight)
        return;

    // Direct callers have drained the queue. Use the same commit-on-success
    // rule as a worker, including when a render is aborted or throws.
    struct Scratch {
        Fractal &Owner;
        ItersMemoryContainer Buffer;
        ~Scratch() { Owner.ReturnIterMemory(std::move(Buffer)); }
    } scratch{*this, AcquireItersMemory()};
    CalcContext ctx{m_Ptz, scratch.Buffer, resetStopCalculatingBeforeRender};
    {
        ScopedBenchmarkStopper stopper(m_BenchmarkData.m_Overall);
        CalcFractal(RendererIndex::Renderer0, drawFractal, ctx);
    }
    if (ctx.Failed)
        throw FractalSharkSeriousException("Direct fractal calculation failed");
    if (!GetStopCalculating() && (drawFractal || RequiresUseLocalColor())) {
        std::swap(m_CurIters, scratch.Buffer);
        m_RenderPool->RememberDirectIters(ctx.OrbitGeneration);
    }
}

void
Fractal::CalcFractal(RendererIndex idx, bool drawFractal, CalcContext &ctx)
{
    // Bypass this function if the screen is too small.
    if (!ctx.ItersMemory.m_Width || !ctx.ItersMemory.m_Height) {
        return;
    }

    if (ctx.ItersMemory.GetIterType() == IterTypeEnum::Bits32) {
        CalcFractalTypedIter<uint32_t>(idx, drawFractal, ctx);
    } else {
        CalcFractalTypedIter<uint64_t>(idx, drawFractal, ctx);
    }
}

std::future<SaveResult>
Fractal::EnqueueRenderToPng(std::string_view operationName,
                            std::function<void(Fractal &)> prepare,
                            std::wstring filename,
                            SaveOverwritePolicy overwrite,
                            std::function<bool()> cancelled)
{
    return m_RenderPool->EnqueueRenderToPng(
        operationName, std::move(prepare), std::move(filename), overwrite, std::move(cancelled));
}

void
Fractal::PrepareReferenceForCurrentView()
{
    // Feature AutoZoom and movie export prepare the reference and LA table
    // in a mutation before submitting frames. No pixel launch is needed.
    const auto algorithm = GetRenderAlgorithm().Algorithm;
    auto prepare = [&]<typename IterType>() {
        IterateRenderAlgs([&](auto index) {
            constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
            if constexpr (candidate.RequiresReferencePoints) {
                if (algorithm != candidate.Algorithm) {
                    return;
                }
                if constexpr (candidate.Algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedScaled ||
                              candidate.Algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedScaled) {
                    m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                                     double,
                                                                     double,
                                                                     PerturbExtras::Bad,
                                                                     RefOrbitCalc::Extras::None>(m_Ptz);
                } else if constexpr (candidate.Algorithm ==
                                     RenderAlgorithmEnum::GpuHDRx32PerturbedScaled) {
                    m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                                     HDRFloat<float>,
                                                                     float,
                                                                     PerturbExtras::Bad,
                                                                     RefOrbitCalc::Extras::None>(m_Ptz);
                } else {
                    // These are numeric representation selections, matching
                    // CalcGpuPerturbationFractalLAv2's double-to-2x32 mapping.
                    using OrbitType = typename decltype(candidate)::MainType;
                    using OrbitSubtype = typename decltype(candidate)::SubType;
                    using PreparedType =
                        typename DoubleTo2x32Converter<OrbitType, OrbitSubtype>::ConditionalT;
                    using PreparedSubtype =
                        typename DoubleTo2x32Converter<OrbitType, OrbitSubtype>::ConditionalSubType;
                    constexpr auto la = IsLAv3(candidate.Algorithm) ? RefOrbitCalc::Extras::IncludeLAv3
                                        : RequiresLATable(candidate.Algorithm, candidate.LAv2)
                                            ? RefOrbitCalc::Extras::IncludeLAv2
                                            : RefOrbitCalc::Extras::None;
                    // Keep the method through dispatch. Raw and packed inputs
                    // share a plain entry type but have different host types
                    // for 2x32. Only vector inputs own a converted host array.
                    const auto build = [&]<RefOrbitStorageMode Method>() {
                        using HostType =
                            std::conditional_t<IsPackedRefOrbit(Method), PreparedType, OrbitType>;
                        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                                         PreparedType,
                                                                         PreparedSubtype,
                                                                         RefOrbitStorageLayout<Method>,
                                                                         la,
                                                                         HostType>(m_Ptz);
                    };
                    if constexpr (SupportsOrbitStorage(candidate.Algorithm))
                        VisitRefOrbitStorage(m_OrbitStorage.Method, build);
                    else
                        build.template operator()<RefOrbitStorageMode::Uncompressed>();
                }
            }
        });
    };
    if (GetIterType() == IterTypeEnum::Bits32) {
        prepare.template operator()<uint32_t>();
    } else {
        prepare.template operator()<uint64_t>();
    }
}

void
Fractal::QueueRenderedPng(std::unique_ptr<RenderPngWork> request, ItersMemoryContainer &iterations)
{
    // Reserve before transferring the frame. Encoding never reads live Fractal
    // state, and completion does not retain the large snapshot after publication.
    m_SavePool->Submit([&] {
        auto save = std::make_unique<PngParallelSave>(
            PngParallelSave::Type::PngImg,
            request->CpuEncoder ? PngParallelSave::EncoderBackend::Cpu
                                : PngParallelSave::EncoderBackend::Gpu,
            request->Filename,
            request->Overwrite,
            iterations,
            false,
            request->NumIterations,
            request->Mapping,
            request->PaletteDepth,
            request->MaxIterations,
            std::move(request->Palette),
            *m_SavePool,
            [this](ItersMemoryContainer &&returned) { ReturnIterMemory(std::move(returned)); });
        return FractalSaveThreadPool::Task(
            [save = std::move(save), request = std::move(request)]() mutable {
                request->RunSave(*save);
            });
    });
}

RenderJobHandle
Fractal::EnqueueRender(std::string_view operationName)
{
    if (m_RenderPool) {
        return m_RenderPool->EnqueueRender(operationName);
    }
    return RenderJobHandle{};
}

RenderJobHandle
Fractal::EnqueueNavigation(std::string_view name, std::function<void(Fractal &)> cmd, bool supersedable)
{
    if (!m_RenderPool)
        return {};
    RenderWorkItem item{};
    item.OperationName = name;
    item.Command = std::move(cmd);
    item.FractalPtr = this;
    item.Navigation = true;
    item.Supersedable = supersedable;
    return m_RenderPool->Enqueue(std::move(item));
}

RenderJobHandle
Fractal::EnqueueCommand(std::string_view operationName,
                        std::function<void(Fractal &)> cmd,
                        bool supersedable,
                        RenderPresentationMode presentationMode,
                        uint64_t presentationGroup,
                        bool resetStopCalculatingBeforeRender)
{
    if (m_RenderPool) {
        return m_RenderPool->EnqueueCommand(operationName,
                                            std::move(cmd),
                                            supersedable,
                                            presentationMode,
                                            presentationGroup,
                                            resetStopCalculatingBeforeRender);
    }
    return RenderJobHandle{};
}

RenderJobHandle
Fractal::EnqueueCustomPalette(std::filesystem::path path)
{
    return EnqueuePaletteRecolor("load custom palette", [path = std::move(path)](Fractal &target) {
        // Parsing validates the entire map before replacing the current palette.
        // A bad user file must not shut down the render workers.
        try {
            target.LoadCustomPalette(path);
        } catch (const FractalSharkSeriousException &error) {
            FractalShark::Log::WriteException("Loading custom palette", error, __FILE__, __LINE__);
        }
    });
}

RenderJobHandle
Fractal::EnqueuePaletteRecolor(std::string_view operationName, std::function<void(Fractal &)> cmd)
{
    return EnqueuePaletteRecolor(operationName, std::move(cmd), RenderPresentationMode::Immediate, 0);
}

RenderJobHandle
Fractal::EnqueuePaletteRecolor(std::string_view operationName,
                               std::function<void(Fractal &)> cmd,
                               RenderPresentationMode presentationMode,
                               uint64_t presentationGroup)
{
    if (m_RenderPool) {
        return m_RenderPool->EnqueueRecolorCurrentFrame(
            operationName, std::move(cmd), presentationMode, presentationGroup);
    }
    return RenderJobHandle{};
}

uint64_t
Fractal::BeginPacedAnimation()
{
    if (m_RenderPool) {
        return m_RenderPool->BeginPacedAnimation();
    }
    return 0;
}

void
Fractal::CancelPacedAnimation(uint64_t presentationGroup)
{
    if (m_RenderPool) {
        m_RenderPool->CancelPacedAnimation(presentationGroup);
    }
}

RenderJobHandle
Fractal::EnqueueMutation(std::string_view operationName, std::function<void(Fractal &)> cmd)
{
    if (m_RenderPool) {
        return m_RenderPool->EnqueueMutation(operationName, std::move(cmd));
    }
    return RenderJobHandle{};
}

template <typename IterType>
void
Fractal::CalcFractalTypedIter(RendererIndex idx, bool drawFractal, CalcContext &ctx)
{
    if (ctx.ResetStopCalculatingBeforeRender) {
        ResetStopCalculating();
    }

    // Do nothing if nothing has changed
    if (!ctx.Export && !ChangedIsDirty()) {
        return;
    }

    // Auto selection follows the target bounds, including a square export.
    const auto algorithm = AlgorithmForView(ctx.Ptz);
    switch (algorithm.Algorithm) {
        case RenderAlgorithmEnum::CpuHigh:
            CalcCpuHDR<IterType, HighPrecision, double>(ctx);
            break;
        case RenderAlgorithmEnum::CpuHDR32:
            CalcCpuHDR<IterType, HDRFloat<float>, float>(ctx);
            break;
        case RenderAlgorithmEnum::Cpu32PerturbedBLAHDR:
            CalcCpuPerturbationFractalBLA<IterType, HDRFloat<float>, float>(ctx);
            break;
        case RenderAlgorithmEnum::Cpu64:
            CalcCpuHDR<IterType, double, double>(ctx);
            break;
        case RenderAlgorithmEnum::CpuHDR64:
            CalcCpuHDR<IterType, HDRFloat<double>, double>(ctx);
            break;
        case RenderAlgorithmEnum::Cpu64PerturbedBLA:
            CalcCpuPerturbationFractalBLA<IterType, double, double>(ctx);
            break;
        case RenderAlgorithmEnum::Cpu64PerturbedBLAHDR:
            CalcCpuPerturbationFractalBLA<IterType, HDRFloat<double>, double>(ctx);
            break;
        case RenderAlgorithmEnum::GpuAutoCustom:
        case RenderAlgorithmEnum::Gpu1x32Custom:
        case RenderAlgorithmEnum::Gpu2x32Custom:
        case RenderAlgorithmEnum::Gpu1x64Custom: {
            auto &target = ctx.ItersMemory;
            const auto precision = m_Formula->Resolve(
                ctx.Ptz, target.m_OutputWidth, target.m_OutputHeight, target.m_Antialiasing);
            if (!ctx.Export)
                m_FormulaDetails = m_Formula->Details(precision, sizeof(IterType) == sizeof(uint64_t));
            if (precision == Formula::Precision::Float)
                CalcGpuFractal<IterType, float>(idx, drawFractal, ctx);
            else if (precision == Formula::Precision::DoubleFloat)
                CalcGpuFractal<IterType, CudaDblflt<MattDblflt>>(idx, drawFractal, ctx);
            else
                CalcGpuFractal<IterType, double>(idx, drawFractal, ctx);
            if (!ctx.Export && m_Formula->Reference)
                m_FormulaDetails += m_FormulaRefOrbit.GetSomeDetails();
            break;
        }
        case RenderAlgorithmEnum::Gpu1x64:
            CalcGpuFractal<IterType, double>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu2x64:
            CalcGpuFractal<IterType, MattDbldbl>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu4x64:
            CalcGpuFractal<IterType, MattQDbldbl>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu1x32:
            CalcGpuFractal<IterType, float>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu2x32:
            CalcGpuFractal<IterType, MattDblflt>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu4x32:
            CalcGpuFractal<IterType, MattQFltflt>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::GpuHDRx32:
            CalcGpuFractal<IterType, HDRFloat<double>>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu1x32PerturbedScaled:
            CalcGpuPerturbationFractalScaledBLA<IterType, double, double, float, float>(
                idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::GpuHDRx32PerturbedScaled:
            CalcGpuPerturbationFractalScaledBLA<IterType, HDRFloat<float>, float, float, float>(
                idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu1x64PerturbedBLA:
            CalcGpuPerturbationFractalBLA<IterType, double, double>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::Gpu2x32PerturbedScaled:
            CalcGpuPerturbationFractalScaledBLA<IterType,
                                                double,
                                                double,
                                                CudaDblflt<MattDblflt>,
                                                CudaDblflt<MattDblflt>>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::GpuHDRx32PerturbedBLA:
            CalcGpuPerturbationFractalBLA<IterType, HDRFloat<float>, float>(idx, drawFractal, ctx);
            break;
        case RenderAlgorithmEnum::GpuHDRx64PerturbedBLA:
            CalcGpuPerturbationFractalBLA<IterType, HDRFloat<double>, double>(idx, drawFractal, ctx);
            break;

        default:
            if (!SupportsOrbitStorage(algorithm.Algorithm)) {
                ctx.Failed = true;
                return;
            }
            // One dispatch per frame. Kernel types, precision and LA
            // version are renderer properties independent of storage.
            IterateRenderAlgs([&](auto index) {
                constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
                using Algorithm = std::remove_cv_t<decltype(candidate)>;
                if constexpr (SupportsOrbitStorage(candidate.Algorithm)) {
                    if (candidate.Algorithm != algorithm.Algorithm)
                        return;
                    VisitRefOrbitLayout(m_OrbitStorage.Method, [&]<PerturbExtras Layout>() {
                        if constexpr (candidate.Gpu == RequiresGpu::Yes)
                            CalcGpuPerturbationFractalLAv2<IterType, Algorithm, Layout>(
                                idx, drawFractal, ctx);
                        else
                            CalcCpuPerturbationFractalLAV2<IterType,
                                                           typename Algorithm::SubType,
                                                           Layout>(ctx);
                    });
                }
            });
            break;
    }

    if (ctx.Failed || GetStopCalculating())
        return;

    // Direct renders need complete host counts. The pool instead reads them
    // back with the final colors, after releasing the calculation lock.
    if (drawFractal && !algorithm.UseLocalColor) {
        auto &renderer = GetRenderer(idx);
        auto result = renderer.SyncComputeStream();
        if (!result)
            result = renderer.RenderCurrent<IterType>(GetNumIterations<IterType>(),
                                                      ctx.ItersMemory.GetIters<IterType>(),
                                                      nullptr,
                                                      nullptr,
                                                      false);
        if (!result)
            result = renderer.SyncComputeStream();
        if (result) {
            MessageBoxCudaError(result, __FILE__, __LINE__);
            ctx.Failed = true;
            return;
        }
    }

    if (drawFractal && !ctx.Export)
        m_BenchmarkData.m_PerPixel.StopTimer();
    if (!ctx.Export)
        ChangedMakeClean();
}

void
Fractal::UsePaletteType(FractalPaletteType type)
{
    m_Palette.UsePaletteType(type);
}

FractalPaletteType
Fractal::GetPaletteType() const
{
    return m_Palette.GetPaletteType();
}

void
Fractal::LoadCustomPalette(const std::filesystem::path &path)
{
    m_Palette.LoadCustomPalette(path);
    UsePaletteType(FractalPaletteType::Custom);
}

bool
Fractal::HasCustomPalette() const
{
    return m_Palette.HasCustomPalette();
}

uint32_t
Fractal::GetPaletteDepthFromIndex(size_t index) const
{
    return m_Palette.GetPaletteDepthFromIndex(index);
}

void
Fractal::UsePalette(int depth)
{
    m_Palette.UsePalette(depth);
}

void
Fractal::UseNextPaletteDepth()
{
    m_Palette.UseNextPaletteDepth();
}

void
Fractal::SetPaletteAuxDepth(int32_t depth)
{
    m_Palette.SetPaletteAuxDepth(depth);
}

void
Fractal::UseNextPaletteAuxDepth(int32_t inc)
{
    m_Palette.UseNextPaletteAuxDepth(inc);
}

uint32_t
Fractal::GetPaletteDepth() const
{
    return m_Palette.GetPaletteDepth();
}

int
Fractal::GetPaletteDepthIndex() const
{
    return m_Palette.GetPaletteDepthIndex();
}

void
Fractal::ResetFractalPalette()
{
    m_Palette.ResetPaletteRotation();
}

void
Fractal::RotateFractalPalette(int delta)
{
    const auto *frame = GetCompletedView();
    const auto type = frame ? frame->Facts.IterType : GetIterType();
    m_Palette.RotatePalette(
        delta,
        type == IterTypeEnum::Bits32 ? GetMaxIterations<uint32_t>() : GetMaxIterations<uint64_t>());
}

void
Fractal::CreateNewFractalPalette()
{
    m_Palette.CreateNewRandomPalette();
}

FractalPalette &
Fractal::GetPalette()
{
    return m_Palette;
}

void
Fractal::SetRepaint(bool repaint)
{
    m_Repaint = repaint;
}

bool
Fractal::GetRepaint() const
{
    return m_Repaint;
}

RepaintAction
Fractal::NextRepaintAction() const noexcept
{
    if (m_Repaint)
        return RepaintAction::Pause;
    return m_RenderPool ? m_RenderPool->m_PendingRepaint.load() : RepaintAction::Redraw;
}

void
Fractal::ToggleRepainting()
{
    m_Repaint = !m_Repaint;
}

static inline void
DrawFilledCircle2i(int cx, int cy, int radius, int segments)
{
    if (segments < 8)
        segments = 8;

    glBegin(GL_TRIANGLE_FAN);
    glVertex2i(cx, cy); // center

    // simple fan; last point repeats first for closure
    for (int i = 0; i <= segments; ++i) {
        const double a = (2.0 * 3.14159265358979323846 * i) / (double)segments;
        const int x = cx + (int)std::lround(std::cos(a) * (double)radius);
        const int y = cy + (int)std::lround(std::sin(a) * (double)radius);
        glVertex2i(x, y);
    }
    glEnd();
}

FractalShark::RenderOverlaySnapshot
Fractal::CaptureRenderOverlay(const PointZoomBBConverter &view,
                              size_t width,
                              size_t height,
                              IterTypeFull numIterations) const
{
    FractalShark::RenderOverlaySnapshot overlay;
    if (width == 0 || height == 0) {
        return overlay;
    }

    // Lock order is calculation state (held by the caller), then orbit storage.
    // No MPIR data or feature ownership crosses the frame-queue boundary.
    m_RefOrbit.CollectPerturbationOverlay(view, width, height, numIterations, overlay);

    const auto &featureSummaries = m_FeatureOrchestrator->GetFeatureSummaries();
    const bool showLines = featureSummaries.size() == 1;
    for (const auto &feature : featureSummaries) {
        if (feature) {
            const auto line = feature->ComputeScreenCoordinates(view, width, height);
            if (showLines) {
                overlay.FeatureLines.push_back(line);
            } else {
                overlay.FeatureCenters.push_back(line.End);
            }
        }
    }
    return overlay;
}

void
Fractal::DrawRenderOverlay(const FractalShark::RenderOverlaySnapshot &overlay,
                           FractalShark::FeatureOverlayVisibility features)
{
    // The presenter has already drawn the image. Only the Feature Finder
    // annotations are temporarily hidden, including on a cached repaint.
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_POINTS);
    for (const auto &point : overlay.ReferencePoints) {
        glVertex2i(point.X, point.Y);
    }
    glEnd();

    if (features == FractalShark::FeatureOverlayVisibility::Visible && overlay.HasFeatures()) {
        glEnable(GL_COLOR_LOGIC_OP);
        glLogicOp(GL_INVERT);

        if (!overlay.FeatureLines.empty()) {
            glLineWidth(2.0f);
            glBegin(GL_LINES);
            for (const auto &line : overlay.FeatureLines) {
                glVertex2i(line.Start.X, line.Start.Y);
                glVertex2i(line.End.X, line.End.Y);
            }
            glEnd();
            glLineWidth(1.0f);
        }

        // Preserve the existing six-pixel, 28-segment found-feature markers.
        constexpr int featureRadiusPixels = 6;
        constexpr int featureCircleSegments = 28;
        for (const auto &center : overlay.FeatureCenters) {
            DrawFilledCircle2i(center.X, center.Y, featureRadiusPixels, featureCircleSegments);
        }
        glDisable(GL_COLOR_LOGIC_OP);
    }

    // A dark outline keeps the warning legible across the palette.
    // Feature visibility and palette animation must not hide it.
    if (!overlay.PinWarningLines.empty()) {
        const auto strokes = [&] {
            glBegin(GL_LINES);
            for (const auto &line : overlay.PinWarningLines) {
                glVertex2i(line.Start.X, line.Start.Y);
                glVertex2i(line.End.X, line.End.Y);
            }
            glEnd();
        };
        glColor3f(0, 0, 0);
        glLineWidth(5);
        strokes();
        glColor3f(1.0f, 0.8f, 0.2f);
        glLineWidth(2);
        strokes();
        glLineWidth(1);
        glColor3f(1, 1, 1);
    }
    glFlush();
}

void
Fractal::FillCoord(const HighPrecision &src, MattQFltflt &dest)
{
    // qflt
    dest.x = Convert<HighPrecision, float>(src);
    dest.y = Convert<HighPrecision, float>(src - HighPrecision{dest.x});
    dest.z = Convert<HighPrecision, float>(src - HighPrecision{dest.x} - HighPrecision{dest.y});
    dest.w = Convert<HighPrecision, float>(src - HighPrecision{dest.x} - HighPrecision{dest.y} -
                                           HighPrecision{dest.z});
}

void
Fractal::FillCoord(const HighPrecision &src, MattQDbldbl &dest)
{
    // qdbl
    dest.x = Convert<HighPrecision, double>(src);
    dest.y = Convert<HighPrecision, double>(src - HighPrecision{dest.x});
    dest.z = Convert<HighPrecision, double>(src - HighPrecision{dest.x} - HighPrecision{dest.y});
    dest.w = Convert<HighPrecision, double>(src - HighPrecision{dest.x} - HighPrecision{dest.y} -
                                            HighPrecision{dest.z});
}

void
Fractal::FillCoord(const HighPrecision &src, MattDbldbl &dest)
{
    // dbl
    dest.head = Convert<HighPrecision, double>(src);
    dest.tail = Convert<HighPrecision, double>(src - HighPrecision{dest.head});
}

void
Fractal::FillCoord(const HighPrecision &src, double &dest)
{
    // doubleOnly
    dest = Convert<HighPrecision, double>(src);
}

void
Fractal::FillCoord(const HighPrecision &src, HDRFloat<float> &dest)
{
    // hdrflt
    dest = (HDRFloat<float>)src;
    HdrReduce(dest);
}

void
Fractal::FillCoord(const HighPrecision &src, HDRFloat<double> &dest)
{
    //  hdrdbl
    dest = (HDRFloat<double>)src;
    HdrReduce(dest);
}

void
Fractal::FillCoord(const HighPrecision &src, MattDblflt &dest)
{
    // flt
    dest.head = Convert<HighPrecision, float>(src);
    dest.tail = Convert<HighPrecision, float>(src - HighPrecision{dest.head});
}

void
Fractal::FillCoord(const HighPrecision &src, float &dest)
{
    // floatOnly
    dest = Convert<HighPrecision, float>(src);
}

void
Fractal::FillCoord(const HighPrecision &src, CudaDblflt<MattDblflt> &dest)
{
    double destDbl = Convert<HighPrecision, double>(src);
    dest = CudaDblflt(destDbl);
}

void
Fractal::FillCoord(const HighPrecision &src, HDRFloat<CudaDblflt<MattDblflt>> &dest)
{
    HDRFloat<CudaDblflt<MattDblflt>> destDbl(src);
    dest = destDbl;
}

template <class T>
void
Fractal::FillGpuCoords(T &cx2, T &cy2, T &dx2, T &dy2, const CalcContext &ctx)
{
    const auto &ptz = ctx.Ptz;
    const auto &target = ctx.ItersMemory;
    HighPrecision srcDy = ptz.GetDeltaY(target.m_OutputHeight, target.m_Antialiasing);
    HighPrecision srcDx = ptz.GetDeltaX(target.m_OutputWidth, target.m_Antialiasing);

    FillCoord(ptz.GetMinX(), cx2);
    FillCoord(ptz.GetMinY(), cy2);
    FillCoord(srcDx, dx2);
    FillCoord(srcDy, dy2);

    const bool lostDx = mpf_sgn(srcDx.backend()) != 0 && IsRenderCoordinateZero(dx2);
    const bool lostDy = mpf_sgn(srcDy.backend()) != 0 && IsRenderCoordinateZero(dy2);
    if (lostDx || lostDy) {
        throw std::range_error(std::string{GetRenderAlgorithmName()} +
                               " cannot represent this viewport's pixel spacing. Select the "
                               "corresponding HDR renderer or Auto.");
    }
}

void
Fractal::TryFindPeriodicPoint(size_t scrnX, size_t scrnY, FeatureFinderMode mode)
{
    m_FeatureOrchestrator->TryFindPeriodicPoint(scrnX, scrnY, mode);
}

void
Fractal::ClearAllFoundFeatures()
{
    m_FeatureOrchestrator->ClearAllFoundFeatures();
}

bool
Fractal::ZoomToFoundFeature(FeatureSummary &feature,
                            const HighPrecision *zoomFactor,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy)
{
    return m_FeatureOrchestrator->ZoomToFoundFeature(feature, zoomFactor, checkpointSavePolicy);
}

FeatureSummary *
Fractal::ChooseClosestFeatureToScreenPoint(int clientX, int clientY) const
{
    return m_FeatureOrchestrator->ChooseClosestFeatureToScreenPoint(clientX, clientY);
}

bool
Fractal::ZoomToFoundFeature(int clientX,
                            int clientY,
                            FeatureFinderCheckpointSavePolicy checkpointSavePolicy)
{
    return m_FeatureOrchestrator->ZoomToFoundFeature(clientX, clientY, checkpointSavePolicy);
}

bool
Fractal::ResumeFeatureFinderFromCheckpoint()
{
    return m_FeatureOrchestrator->ResumeFromCheckpoint();
}

FeatureFinderBackend
Fractal::GetFeatureFinderBackend() const
{
    return m_FeatureOrchestrator->GetFeatureFinderBackend();
}

void
Fractal::SetFeatureFinderBackend(FeatureFinderBackend v)
{
    m_FeatureOrchestrator->SetFeatureFinderBackend(v);
}

template <typename IterType, class T>
void
Fractal::CalcGpuFractal(RendererIndex idx, [[maybe_unused]] bool drawFractal, CalcContext &ctx)
{
    T cx2{}, cy2{}, dx2{}, dy2{};
    const auto algorithm = AlgorithmForView(ctx.Ptz);
    const auto limit = GetNumIterations<IterType>();
    const bool perturb = IsCustomFormula(algorithm.Algorithm) && m_Formula->Reference;
    constexpr bool pair = std::is_same_v<T, CudaDblflt<MattDblflt>>;
    if constexpr (!pair) {
        if (!perturb)
            FillGpuCoords<T>(cx2, cy2, dx2, dy2, ctx);
    }

    uint32_t err = InitializeGPUMemory(idx, true, ctx.ItersMemory);
    if (err) {
        ctx.Failed = true;
        MessageBoxCudaError(err, __FILE__, __LINE__);
        return;
    }

    auto &renderer = GetRenderer(idx);
    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();
    if constexpr (pair || std::is_same_v<T, float> || std::is_same_v<T, double>) {
        const auto &view = ctx.Ptz;
        const auto &target = ctx.ItersMemory;
        auto project = [](const HighPrecision &value) {
            if constexpr (pair) {
                HighPrecision scratch{HighPrecision::SetPrecision::True, value.precisionInBits()};
                return Formula::ProjectPair(value, scratch);
            } else
                return ProjectRefOrbitSample<T>(value.backend()).Published;
        };
        if (perturb || pair) {
            dx2 = project(view.GetDeltaX(target.m_OutputWidth, target.m_Antialiasing));
            dy2 = project(view.GetDeltaY(target.m_OutputHeight, target.m_Antialiasing));
            if (!static_cast<double>(dx2) || !static_cast<double>(dy2) ||
                !std::isfinite(static_cast<double>(dx2)) || !std::isfinite(static_cast<double>(dy2)))
                throw FractalSharkSeriousException(
                    std::is_same_v<T, double>
                        ? "Pixel spacing exceeds FP64 delta range. Zoom out."
                        : "Pixel spacing exceeds FP32 exponent range. Select FP64 or zoom out.");
        }
        if (perturb) {
            Formula::OrbitRequest request{*m_Formula->Reference,
                                          view,
                                          limit,
                                          GetReferencePrecisionOverride(),
                                          GetResultsAutosave(),
                                          ctx.Progress};
            const auto *orbit = m_FormulaRefOrbit.GetAndCreateUsefulPerturbationResults<T>(request);
            if (!orbit || GetStopCalculating())
                return;
            // Subtract in MPIR before rounding. The cached reference can be
            // off-center after panning, and adjacent absolute pixels may coincide in T.
            cx2 = project(view.GetMinX() - orbit->X);
            cy2 = project(view.GetMinY() - orbit->Y);
            auto refX = project(orbit->X), refY = project(orbit->Y);
            if (!std::isfinite(static_cast<double>(cx2)) || !std::isfinite(static_cast<double>(cy2)) ||
                !std::isfinite(static_cast<double>(refX)) || !std::isfinite(static_cast<double>(refY)))
                throw FractalSharkSeriousException("Reference coordinates outside selected range");
            const auto size = static_cast<IterType>(
                std::min<size_t>(orbit->Samples.size(), std::numeric_limits<IterType>::max()));
            GPUPerturbResults<IterType, T, PerturbExtras::Disable> samples{
                size, size, refX, refY, orbit->Samples.data(), 0};
            err = renderer.InitializePerturb<IterType, T, T, PerturbExtras::Disable, T>(
                true, orbit->Generation, &samples, 0, nullptr, nullptr);
            if (!err)
                err = renderer.RenderFormula(*m_Formula, cx2, cy2, dx2, dy2, limit, &samples);
        } else if (IsCustomFormula(algorithm.Algorithm)) {
            if constexpr (pair) {
                cx2 = project(view.GetMinX());
                cy2 = project(view.GetMinY());
            }
            err = renderer.RenderFormula<IterType, T>(*m_Formula, cx2, cy2, dx2, dy2, limit, nullptr);
        } else if constexpr (!pair) {
            err = renderer.Render(algorithm, cx2, cy2, dx2, dy2, limit, m_IterationPrecision);
        }
    } else {
        err = renderer.Render(algorithm, cx2, cy2, dx2, dy2, limit, m_IterationPrecision);
    }

    if (err) {
        ctx.Failed = true;
        MessageBoxCudaError(err, __FILE__, __LINE__);
    }
}

template <typename IterType>
void
Fractal::CalcCpuPerturbationFractal(CalcContext &ctx)
{
    auto *results =
        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                         double,
                                                         double,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(ctx.Ptz);
    if (results)
        ctx.OrbitGeneration = results->GetGenerationNumber();

    if (GetStopCalculating())
        return;

    const auto &maxX = ctx.Ptz.GetMaxX();
    const auto &minX = ctx.Ptz.GetMinX();
    const auto &maxY = ctx.Ptz.GetMaxY();
    const auto &minY = ctx.Ptz.GetMinY();

    HighPrecision hiDx{(maxX - minX) / HighPrecision{ctx.ItersMemory.m_Width}};
    HighPrecision hiDy{(maxY - minY) / HighPrecision{ctx.ItersMemory.m_Height}};
    double dx = Convert<HighPrecision, double>(hiDx);
    double dy = Convert<HighPrecision, double>(hiDy);

    double centerX = (double)(results->GetHiX() - minX);
    double centerY = (double)(results->GetHiY() - maxY);

    static const size_t numThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
    std::deque<std::atomic_uint64_t> atomics;
    atomics.resize(ctx.ItersMemory.m_Height);

    //
    // From
    // https://fractalforums.org/fractal-mathematics-and-new-theories/28/another-solution-to-perturbation-glitches/4360/msg29835#msg29835
    //

    // complex Reference[]; // Reference orbit (MUST START WITH ZERO)
    // IterType MaxRefIteration; // The last valid iteration of the reference (the iteration just before
    // it escapes) complex dz = 0, dc; // Delta z and Delta c IterType Iteration = 0, RefIteration = 0;

    // while (Iteration < MaxIteration) {
    //     dz = 2 * dz * Reference[RefIteration] + dz * dz + dc;
    //     RefIteration++;

    //    complex z = Reference[RefIteration] + dz;
    //    if (| z | > BailoutRadius) break;
    //    if (| z | < | dz| || RefIteration == MaxRefIteration) {
    //        dz = z;
    //        RefIteration = 0;
    //    }
    //    Iteration++;
    //}

    auto oneThread = [&]() {
        FractalShark::Platform::SetCurrentThreadName(L"CalcCpuPerturbationFractal thread");
        auto compressionHelper{
            std::make_unique<RefOrbitStorageReader<IterType, double, PerturbExtras::Disable>>(*results)};

        for (size_t y = 0; y < ctx.ItersMemory.m_Height; y++) {
            if (atomics[y] != 0) {
                continue;
            }

            uint64_t expected = 0;
            if (atomics[y].compare_exchange_strong(expected, 1llu) == false) {
                continue;
            }

            for (size_t x = 0; x < ctx.ItersMemory.m_Width; x++) {
                IterType iter = 0;
                IterType RefIteration = 0;
                double deltaReal = dx * x - centerX;
                double deltaImaginary = -dy * y - centerY;

                double DeltaSub0X = deltaReal;
                double DeltaSub0Y = deltaImaginary;
                double DeltaSubNX = 0;
                double DeltaSubNY = 0;

                while (iter < GetNumIterations<IterType>()) {
                    const double DeltaSubNXOrig = DeltaSubNX;
                    const double DeltaSubNYOrig = DeltaSubNY;

                    //
                    // wrn = (2 * Xr + wr * s) * wr - (2 * Xi + wi * s) * wi + ur;
                    // win = 2 * ((Xr + wr * s) * wi + Xi * wr) + ui;
                    //     = 2 * (Xr * wi + wr * s * wi + Xi * wr) + ui;
                    //     = 2 * Xr * wi + 2 * wr * s * wi + 2 * Xi * wr + ui;
                    //
                    // https://mathr.co.uk/blog/2021-05-14_deep_zoom_theory_and_practice.html#a2021-05-14_deep_zoom_theory_and_practice_rescaling
                    //
                    // DeltaSubN = 2 * DeltaSubN * results.complex[RefIteration] + DeltaSubN * DeltaSubN
                    // + DeltaSub0; S * w = 2 * S * w * results.complex[RefIteration] + S * w * S * w + S
                    // * d
                    //
                    // S * (DeltaSubNWX + DeltaSubNWY I) = 2 * S * (DeltaSubNWX + DeltaSubNWY I) *
                    // (results.x[RefIteration] + results.y[RefIteration] * I) +
                    //                                     S * S * (DeltaSubNWX + DeltaSubNWY I) *
                    //                                     (DeltaSubNWX + DeltaSubNWY I) + S * (dX + dY
                    //                                     I)
                    //
                    // (DeltaSubNWX + DeltaSubNWY I) = 2 * (DeltaSubNWX + DeltaSubNWY I) *
                    // (results.x[RefIteration] + results.y[RefIteration] * I) +
                    //                                 S * (DeltaSubNWX + DeltaSubNWY I) * (DeltaSubNWX +
                    //                                 DeltaSubNWY I) + (dX + dY I)
                    // DeltaSubNWX = 2 * (DeltaSubNWX * results.x[RefIteration] - DeltaSubNWY *
                    // results.y[RefIteration]) +
                    //               S * (DeltaSubNWX * DeltaSubNWX - DeltaSubNWY * DeltaSubNWY) +
                    //               dX
                    // DeltaSubNWX = 2 * DeltaSubNWX * results.x[RefIteration] - 2 * DeltaSubNWY *
                    // results.y[RefIteration] +
                    //               S * DeltaSubNWX * DeltaSubNWX - S * DeltaSubNWY * DeltaSubNWY +
                    //               dX
                    //
                    // DeltaSubNWY = 2 * DeltaSubNWX * results.y[RefIteration] + 2 * DeltaSubNWY *
                    // results.x[RefIteration] +
                    //               S * DeltaSubNWX * DeltaSubNWY + S * DeltaSubNWY * DeltaSubNWX +
                    //               dY
                    // DeltaSubNWY = 2 * DeltaSubNWX * results.y[RefIteration] + 2 * DeltaSubNWY *
                    // results.x[RefIteration] +
                    //               2 * S * DeltaSubNWX * DeltaSubNWY +
                    //               dY

                    const auto tempZComplex = results->GetComplex(*compressionHelper, RefIteration);
                    DeltaSubNX = DeltaSubNXOrig * (tempZComplex.getRe() * 2 + DeltaSubNXOrig) -
                                 DeltaSubNYOrig * (tempZComplex.getIm() * 2 + DeltaSubNYOrig) +
                                 DeltaSub0X;
                    DeltaSubNY = DeltaSubNXOrig * (tempZComplex.getIm() * 2 + DeltaSubNYOrig) +
                                 DeltaSubNYOrig * (tempZComplex.getRe() * 2 + DeltaSubNXOrig) +
                                 DeltaSub0Y;

                    ++RefIteration;

                    const auto tempZComplex2 = results->GetComplex(*compressionHelper, RefIteration);
                    const double tempZX = tempZComplex2.getRe() + DeltaSubNX;
                    const double tempZY = tempZComplex2.getIm() + DeltaSubNY;
                    const double znSize = tempZX * tempZX + tempZY * tempZY;
                    const double normDeltaSubN = DeltaSubNX * DeltaSubNX + DeltaSubNY * DeltaSubNY;

                    if (!WithinPixelBailout(znSize)) {
                        break;
                    }

                    if (znSize < normDeltaSubN ||
                        RefIteration == (IterType)results->GetCountOrbitEntries() - 1) {
                        DeltaSubNX = tempZX;
                        DeltaSubNY = tempZY;
                        RefIteration = 0;
                    }

                    ++iter;
                }

                ctx.ItersMemory.GetItersArray<IterType>()[y][x] = static_cast<IterType>(iter);
            }
        }
    };

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();

    m_CpuPixelWorkers.Run(numThreads, [&](size_t) { oneThread(); });
}

//////////////////////////////////////////////////////////////////////////////
// old comment
// This function recalculates the local component of the fractal.  That is,
// it draws only those parts of the fractal delegated to the client computer.
// It does not calculate the parts of the fractal delegated to the remote computer.
// If we are not using network rendering, this function calculates and draws the
// entire fractal.
//////////////////////////////////////////////////////////////////////////////
template <typename IterType, class T, class SubType>
void
Fractal::CalcCpuHDR(CalcContext &ctx)
{
    const auto &maxX = ctx.Ptz.GetMaxX();
    const auto &minX = ctx.Ptz.GetMinX();
    const auto &maxY = ctx.Ptz.GetMaxY();
    const auto &minY = ctx.Ptz.GetMinY();

    // Use bounded allocator for HighPrecision temporaries to avoid
    // per-iteration heap alloc/free overhead from MPIR operator overloads.
    constexpr bool usesHighPrecision = std::is_same_v<T, HighPrecision>;
    std::unique_ptr<MPIRBoundedAllocator> boundedAllocator;
    if constexpr (usesHighPrecision) {
        boundedAllocator = std::make_unique<MPIRBoundedAllocator>();
        boundedAllocator->InitScopedAllocators();
    }
    constexpr auto tlsMode =
        usesHighPrecision ? MpirTlsScope::Mode::Bounded : MpirTlsScope::Mode::Disabled;
    MpirTlsScope callerTls(tlsMode);

    {
        // Scoped block: all T locals must be destroyed before
        // ShutdownTls() so mpf_clear dispatches to the bounded
        // allocator, not the restored default allocator.
        const T dx = T((maxX - minX) / HighPrecision{ctx.ItersMemory.m_Width});
        const T dy = T((maxY - minY) / HighPrecision{ctx.ItersMemory.m_Height});

        const size_t numThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
        std::deque<std::atomic_uint64_t> atomics;
        atomics.resize(ctx.ItersMemory.m_Height);

        const T bailoutSquared{PixelBailoutSquared};
        const T Two{2};

        auto oneThread = [&]() {
            FractalShark::Platform::SetCurrentThreadName(L"CalcCpuHDR thread");

            MpirTlsScope workerTls(tlsMode);

            for (size_t y = 0; y < ctx.ItersMemory.m_Height; y++) {
                if (atomics[y] != 0) {
                    continue;
                }

                uint64_t expected = 0;
                if (atomics[y].compare_exchange_strong(expected, 1llu) == false) {
                    continue;
                }

                T cx = T{minX};

                // This is kind of kludgy.  We cast the integer y to a float.
                T cy = T{T{maxY} - dy * T{static_cast<float>(y)}};
                T zx, zy;
                T zx2, zy2;
                T sum;
                IterType i;

                for (size_t x = 0; x < ctx.ItersMemory.m_Width; x++) {
                    // (zx + zy)^2 = zx^2 + 2*zx*zy + zy^2
                    // (zx + zy)^3 = zx^3 + 3*zx^2*zy + 3*zx*zy^2 + zy
                    zx = cx;
                    zy = cy;
                    for (i = 0; i < GetNumIterations<IterType>(); i++) { // x^2+2*I*x*y-y^2
                        zx2 = zx * zx;
                        zy2 = zy * zy;
                        sum = zx2 + zy2;
                        HdrReduce(sum);
                        // z starts at c. This is the candidate for count i+1.
                        if constexpr (usesHighPrecision) {
                            if (!(sum < bailoutSquared))
                                break;
                        } else if (!WithinPixelBailout(sum))
                            break;

                        zy = Two * zx * zy;
                        zx = zx2 - zy2;

                        zx += cx;
                        zy += cy;

                        HdrReduce(zx);
                        HdrReduce(zy);
                    }
                    cx += dx;
                    // HdrReduce(cx);

                    ctx.ItersMemory.GetItersArray<IterType>()[y][x] = static_cast<IterType>(i);
                }
            }
        };

        if (!ctx.Export)
            m_BenchmarkData.m_PerPixel.StartTimer();

        m_CpuPixelWorkers.Run(numThreads, [&](size_t) { oneThread(); });
    }
}

template <typename IterType, class T, class SubType>
void
Fractal::CalcCpuPerturbationFractalBLA(CalcContext &ctx)
{
    const auto &maxX = ctx.Ptz.GetMaxX();
    const auto &minX = ctx.Ptz.GetMinX();
    const auto &maxY = ctx.Ptz.GetMaxY();
    const auto &minY = ctx.Ptz.GetMinY();

    auto *results =
        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                         T,
                                                         SubType,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(ctx.Ptz);
    if (results)
        ctx.OrbitGeneration = results->GetGenerationNumber();

    if (GetStopCalculating())
        return;

    if (!results || results->GetCountOrbitEntries() < 2)
        throw FractalSharkSeriousException("BLA requires a reference successor");

    BLAS<IterType, T> blas(*results);
    blas.Init(m_BlaWorkers, (IterType)results->GetCountOrbitEntries(), results->GetMaxRadius());
    auto *proofTrace = FractalShark::ScopedCpuRenderTrace::Get();
    if (proofTrace != nullptr) {
        CaptureCpuReference(*proofTrace,
                            ctx.Ptz,
                            *results,
                            ctx.ItersMemory.m_Width,
                            ctx.ItersMemory.m_Height,
                            GetNumIterations<IterType>());
    }

    T dx = T((maxX - minX) / HighPrecision{ctx.ItersMemory.m_Width});
    HdrReduce(dx);
    T dy = T((maxY - minY) / HighPrecision{ctx.ItersMemory.m_Height});
    HdrReduce(dy);

    T centerX = (T)(results->GetHiX() - minX);
    HdrReduce(centerX);
    T centerY = (T)(results->GetHiY() - maxY);
    HdrReduce(centerY);

    const size_t numThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
    std::deque<std::atomic_uint64_t> atomics;
    atomics.resize(ctx.ItersMemory.m_Height);

    auto oneThread = [&]<bool Capture>() {
        FractalShark::Platform::SetCurrentThreadName(L"CalcCpuPerturbationFractalBLA thread");
        // T dzdcX = T(1);
        // T dzdcY = T(0);
        // bool periodicity_should_break = false;

        auto compressionHelper{
            std::make_unique<RefOrbitStorageReader<IterType, T, PerturbExtras::Disable>>(*results)};

        for (size_t y = 0; y < ctx.ItersMemory.m_Height; y++) {
            if (atomics[y] != 0) {
                continue;
            }

            uint64_t expected = 0;
            if (atomics[y].compare_exchange_strong(expected, 1llu) == false) {
                continue;
            }

            for (size_t x = 0; x < ctx.ItersMemory.m_Width; x++) {
                IterType iter = 0;
                IterType RefIteration = 0;
                T deltaReal = dx * (SubType)x;
                HdrReduce(deltaReal);
                deltaReal -= centerX;

                T deltaImaginary = -dy * (SubType)y;
                HdrReduce(deltaImaginary);
                deltaImaginary -= centerY;

                HdrReduce(deltaReal);
                HdrReduce(deltaImaginary);

                T DeltaSub0X = deltaReal;
                T DeltaSub0Y = deltaImaginary;
                T DeltaSubNX = T(0);
                T DeltaSubNY = T(0);
                T DeltaNormSquared = T(0);
                FractalShark::CpuTracePixel *observed{};
                if constexpr (Capture) {
                    observed = &proofTrace->m_Pixels[y * proofTrace->m_Columns + x];
                    observed->m_Offset = {FractalShark::CpuTraceNumber::Capture(deltaReal),
                                          FractalShark::CpuTraceNumber::Capture(deltaImaginary)};
                }

                while (iter < GetNumIterations<IterType>()) {
                    BLA<T> *b = nullptr;
                    while ((b = blas.LookupBackwards(RefIteration, DeltaNormSquared)) != nullptr) {
                        // A jump is speculative until its endpoint passes. On failure the
                        // scalar step below must start from the unchanged, readable cursor.
                        const int length = b->getL();
                        if (length <= 0 ||
                            static_cast<IterType>(length) >=
                                results->GetCountOrbitEntries() - RefIteration ||
                            static_cast<IterType>(length) >= GetNumIterations<IterType>() - iter)
                            break;
                        const auto endpoint = RefIteration + static_cast<IterType>(length);
                        T nextX = DeltaSubNX, nextY = DeltaSubNY;
                        b->getValue(nextX, nextY, DeltaSub0X, DeltaSub0Y);
                        const auto reference = results->GetComplex(*compressionHelper, endpoint);
                        auto tempZX = reference.getRe() + nextX;
                        auto tempZY = reference.getIm() + nextY;
                        auto normSquared = tempZX * tempZX + tempZY * tempZY;
                        HdrReduce(normSquared);
                        if (!WithinPixelBailout(normSquared))
                            break;

                        // Rejected proposals never enter the trace of consumed updates.
                        if constexpr (Capture)
                            RecordCpuBailout(*observed,
                                             FractalShark::CpuTraceEvent::Kind::BLA,
                                             iter,
                                             length,
                                             RefIteration,
                                             tempZX,
                                             tempZY,
                                             normSquared,
                                             false);
                        iter += length;
                        RefIteration = endpoint;
                        DeltaSubNX = nextX;
                        DeltaSubNY = nextY;
                        DeltaNormSquared = nextX * nextX + nextY * nextY;
                        HdrReduce(DeltaNormSquared);

                        if (HdrCompareToBothPositiveReducedLT(normSquared, DeltaNormSquared) ||
                            RefIteration >= (IterType)results->GetCountOrbitEntries() - 1) {
                            DeltaSubNX = tempZX;
                            DeltaSubNY = tempZY;
                            DeltaNormSquared = normSquared;
                            RefIteration = 0;
                        }
                    }

                    if (iter >= GetNumIterations<IterType>()) {
                        break;
                    }

                    const T DeltaSubNXOrig = DeltaSubNX;
                    const T DeltaSubNYOrig = DeltaSubNY;

                    const auto tempZComplex = results->GetComplex(*compressionHelper, RefIteration);
                    T TermB1 = DeltaSubNXOrig * (tempZComplex.getRe() * 2 + DeltaSubNXOrig);
                    T TermB2 = DeltaSubNYOrig * (tempZComplex.getIm() * 2 + DeltaSubNYOrig);

                    DeltaSubNX = TermB1 - TermB2;
                    DeltaSubNX += DeltaSub0X;
                    HdrReduce(DeltaSubNX);

                    T Term3 = tempZComplex.getIm() * 2 + DeltaSubNYOrig;
                    T Term4 = tempZComplex.getRe() * 2 + DeltaSubNXOrig;
                    DeltaSubNY = DeltaSubNXOrig * Term3 + DeltaSubNYOrig * Term4;
                    DeltaSubNY += DeltaSub0Y;
                    HdrReduce(DeltaSubNY);

                    ++RefIteration;
                    // Every committed endpoint at the final entry rebases to zero.
                    // A rejected jump leaves the previous successor readable.
                    assert(RefIteration < results->GetCountOrbitEntries());

                    const auto tempZComplex2 = results->GetComplex(*compressionHelper, RefIteration);
                    T tempZX = tempZComplex2.getRe() + DeltaSubNX;
                    T tempZY = tempZComplex2.getIm() + DeltaSubNY;
                    T nT1 = tempZX * tempZX;
                    T nT2 = tempZY * tempZY;
                    T normSquared = nT1 + nT2;
                    HdrReduce(normSquared);

                    DeltaNormSquared = DeltaSubNX * DeltaSubNX + DeltaSubNY * DeltaSubNY;
                    HdrReduce(DeltaNormSquared);

                    const bool escaped = !WithinPixelBailout(normSquared);
                    if constexpr (Capture) {
                        RecordCpuBailout(*observed,
                                         FractalShark::CpuTraceEvent::Kind::Scalar,
                                         iter,
                                         1,
                                         RefIteration - 1,
                                         tempZX,
                                         tempZY,
                                         normSquared,
                                         escaped);
                    }
                    if (escaped) {
                        break;
                    }

                    if (HdrCompareToBothPositiveReducedLT(normSquared, DeltaNormSquared) ||
                        RefIteration >= (IterType)results->GetCountOrbitEntries() - 1) {
                        DeltaSubNX = tempZX;
                        DeltaSubNY = tempZY;
                        DeltaNormSquared = normSquared;
                        RefIteration = 0;
                    }

                    ++iter;
                }

                ctx.ItersMemory.GetItersArray<IterType>()[y][x] = static_cast<IterType>(iter);
                if constexpr (Capture) {
                    observed->m_Count = ctx.ItersMemory.GetItersArray<IterType>()[y][x];
                    observed->m_Complete = observed->m_Escaped || iter == GetNumIterations<IterType>();
                }
            }
        }
    };

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();

    m_CpuPixelWorkers.Run(numThreads, [&](size_t) {
        if (proofTrace != nullptr)
            oneThread.template operator()<true>();
        else
            oneThread.template operator()<false>();
    });
}

template <typename IterType, class SubType, PerturbExtras PExtras>
void
Fractal::CalcCpuPerturbationFractalLAV2(CalcContext &ctx)
{
    using T = HDRFloat<SubType>;
    using TComplex = HDRFloatComplex<SubType>;
    auto *results =
        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                         T,
                                                         SubType,
                                                         PExtras,
                                                         RefOrbitCalc::Extras::IncludeLAv2>(ctx.Ptz);
    if (results)
        ctx.OrbitGeneration = results->GetGenerationNumber();

    if (GetStopCalculating())
        return;

    if (!results || !results->GetLaReference() || !results->HasOrbit()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Missing orbit or LA table for CPU rendering";
        ctx.Failed = true;
        return;
    }

    auto &LaReference = *results->GetLaReference();
    auto *proofTrace = FractalShark::ScopedCpuRenderTrace::Get();
    if (proofTrace != nullptr) {
        CaptureCpuReference(*proofTrace,
                            ctx.Ptz,
                            *results,
                            ctx.ItersMemory.m_Width,
                            ctx.ItersMemory.m_Height,
                            GetNumIterations<IterType>());
        CaptureCpuLaTable(*proofTrace, LaReference);
    }

    const auto &maxX = ctx.Ptz.GetMaxX();
    const auto &minX = ctx.Ptz.GetMinX();
    const auto &maxY = ctx.Ptz.GetMaxY();
    const auto &minY = ctx.Ptz.GetMinY();

    T dx = T((maxX - minX) / HighPrecision(ctx.ItersMemory.m_Width));
    HdrReduce(dx);
    T dy = T((maxY - minY) / HighPrecision(ctx.ItersMemory.m_Height));
    HdrReduce(dy);

    T centerX = (T)(results->GetHiX() - minX);
    HdrReduce(centerX);
    T centerY = (T)(results->GetHiY() - maxY);
    HdrReduce(centerY);

    const size_t numThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
    std::deque<std::atomic_uint64_t> atomics;
    atomics.resize(ctx.ItersMemory.m_Height);

    const IterType maxRefIteration = results->GetCountOrbitEntries() - 1;
    const IterType period = results->GetPeriodMaybeZero();
    const IterType limit = GetNumIterations<IterType>();
    auto oneThread = [&]<RefOrbitStorageMode Method, bool Capture>() {
        FractalShark::Platform::SetCurrentThreadName(L"CalcCpuPerturbationFractalLAV2 thread");

        RefOrbitPixelReader<Method, IterType, T> orbit{*results};
        const auto readOrbit = [&](IterType index) {
            T x, y;
            orbit.Read(index, x, y);
            return TComplex{x, y};
        };

        for (size_t y = 0; y < ctx.ItersMemory.m_Height; y++) {
            if (atomics[y] != 0) {
                continue;
            }

            uint64_t expected = 0;
            if (atomics[y].compare_exchange_strong(expected, 1llu) == false) {
                continue;
            }

            for (size_t x = 0; x < ctx.ItersMemory.m_Width; x++) {
                TComplex DeltaSub0;
                TComplex DeltaSubN;

                T deltaReal = dx * (SubType)x;
                HdrReduce(deltaReal);
                deltaReal -= centerX;

                T deltaImaginary = -dy * (SubType)y;
                HdrReduce(deltaImaginary);
                deltaImaginary -= centerY;

                HdrReduce(deltaReal);
                HdrReduce(deltaImaginary);

                DeltaSub0 = {deltaReal, deltaImaginary};

                IterType iterations = 0;
                IterType RefIteration = 0;
                TComplex complex0{};
                auto advance = [&](auto &observer) {
                    AdvanceCpuLaPixel(LaReference,
                                      limit,
                                      DeltaSub0,
                                      maxRefIteration,
                                      period,
                                      readOrbit,
                                      iterations,
                                      RefIteration,
                                      DeltaSubN,
                                      complex0,
                                      observer);
                };
                FractalShark::CpuTracePixel *observed{};
                if constexpr (Capture) {
                    observed = &proofTrace->m_Pixels[y * proofTrace->m_Columns + x];
                    observed->m_Offset = FractalShark::CpuTraceComplex::Capture(DeltaSub0);
                    FractalShark::CpuTraceJumpObserver observer{*observed};
                    advance(observer);
                } else {
                    int noObserver{};
                    advance(noObserver);
                }

                T normSquared{};

                if (iterations < limit) {
                    normSquared = complex0.norm_squared();
                }

                for (; iterations < limit; iterations++) {
                    auto curIter = readOrbit(RefIteration);
                    curIter = curIter * T(2);
                    curIter = curIter + DeltaSubN;
                    DeltaSubN = DeltaSubN * curIter;
                    DeltaSubN = DeltaSubN + DeltaSub0;
                    HdrReduce(DeltaSubN);

                    RefIteration++;

                    complex0 = readOrbit(RefIteration) + DeltaSubN;
                    HdrReduce(complex0);

                    normSquared = complex0.norm_squared();
                    HdrReduce(normSquared);

                    auto DeltaNormSquared = DeltaSubN.norm_squared();
                    HdrReduce(DeltaNormSquared);

                    const bool escaped = !WithinPixelBailout(normSquared);
                    if constexpr (Capture) {
                        RecordCpuBailout(*observed,
                                         FractalShark::CpuTraceEvent::Kind::Scalar,
                                         iterations,
                                         1,
                                         RefIteration - 1,
                                         complex0.getRe(),
                                         complex0.getIm(),
                                         normSquared,
                                         escaped);
                    }
                    if (escaped) {
                        break;
                    }

                    if (HdrCompareToBothPositiveReducedLT(normSquared, DeltaNormSquared) ||
                        (RefIteration >= maxRefIteration)) {
                        DeltaSubN = complex0;
                        RefIteration = 0;
                    }
                }

                ctx.ItersMemory.GetItersArray<IterType>()[y][x] = static_cast<IterType>(iterations);
                if constexpr (Capture) {
                    observed->m_Count = ctx.ItersMemory.GetItersArray<IterType>()[y][x];
                    observed->m_Complete = observed->m_Escaped || iterations == limit;
                }
            }
        }
    };

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();

    VisitRefOrbitStorage(results->GetOrbitStorage().Method, [&]<RefOrbitStorageMode Method>() {
        if constexpr (RefOrbitStorageLayout<Method> == PExtras) {
            m_CpuPixelWorkers.Run(numThreads, [&](size_t) {
                if (proofTrace)
                    oneThread.template operator()<Method, true>();
                else
                    oneThread.template operator()<Method, false>();
            });
        }
    });
}

template <typename IterType, class T, class SubType>
void
Fractal::CalcGpuPerturbationFractalBLA(RendererIndex idx,
                                       [[maybe_unused]] bool drawFractal,
                                       CalcContext &ctx)
{
    T cx2{}, cy2{}, dx2{}, dy2{};
    T centerX2{}, centerY2{};
    FillGpuCoords<T>(cx2, cy2, dx2, dy2, ctx);

    auto *results =
        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                         T,
                                                         SubType,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(ctx.Ptz);
    if (results)
        ctx.OrbitGeneration = results->GetGenerationNumber();

    if (GetStopCalculating())
        return;

    uint32_t err = InitializeGPUMemory(idx, true, ctx.ItersMemory);
    if (err) {
        ctx.Failed = true;
        MessageBoxCudaError(err, __FILE__, __LINE__);
        return;
    }

    auto &renderer = GetRenderer(idx);
    renderer.ClearMemory<IterType>();

    HighPrecision centerX = results->GetHiX() - ctx.Ptz.GetMinX();
    HighPrecision centerY = results->GetHiY() - ctx.Ptz.GetMaxY();

    FillCoord(centerX, centerX2);
    FillCoord(centerY, centerY2);

    GPUPerturbResults<IterType, T, PerturbExtras::Disable> gpuResults{
        (IterType)results->GetCompressedOrUncompressedOrbitSize(),
        results->GetCountOrbitEntries(),
        results->GetOrbitXLow(),
        results->GetOrbitYLow(),
        results->GetOrbitData(),
        results->GetPeriodMaybeZero()};

    BLAS<IterType, T> blas(*results);
    blas.Init(m_BlaWorkers, results->GetCountOrbitEntries(), results->GetMaxRadius());

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();
    const uint32_t result = renderer.RenderPerturbBLA<IterType, T>(AlgorithmForView(ctx.Ptz),
                                                                   &gpuResults,
                                                                   &blas,
                                                                   cx2,
                                                                   cy2,
                                                                   dx2,
                                                                   dy2,
                                                                   centerX2,
                                                                   centerY2,
                                                                   GetNumIterations<IterType>(),
                                                                   m_IterationPrecision);

    if (result) {
        ctx.Failed = true;
        MessageBoxCudaError(result, __FILE__, __LINE__);
    }
}

template <typename IterType, typename RenderAlg, PerturbExtras PExtras>
void
Fractal::CalcGpuPerturbationFractalLAv2(RendererIndex idx,
                                        [[maybe_unused]] bool drawFractal,
                                        CalcContext &ctx)
{

    using T = RenderAlg::MainType;
    using SubType = RenderAlg::SubType;
    constexpr LAv2Mode Mode = RenderAlg::LAv2;

    T cx2{}, cy2{}, dx2{}, dy2{};
    T centerX2{}, centerY2{};
    FillGpuCoords<T>(cx2, cy2, dx2, dy2, ctx);

    using ConditionalT = typename DoubleTo2x32Converter<T, SubType>::ConditionalT;
    using ConditionalSubType = typename DoubleTo2x32Converter<T, SubType>::ConditionalSubType;

    constexpr auto RefOrbitMode = IsLAv3(RenderAlg::Algorithm) ? RefOrbitCalc::Extras::IncludeLAv3
                                  : RequiresLATable(RenderAlg::Algorithm, Mode)
                                      ? RefOrbitCalc::Extras::IncludeLAv2
                                      : RefOrbitCalc::Extras::None;

    auto &renderer = GetRenderer(idx);
    const auto prepare = [&]<bool Encoded>() {
        // The paired raw mode keeps its converted cache. Encoded mode
        // instead streams conversion from the exact double source during
        // upload, avoiding a second full orbit and host hierarchy.
        using HostType = std::conditional_t<Encoded, ConditionalT, T>;
        const auto *cached = m_RefOrbit.GetUsefulPerturbationResults<IterType,
                                                                     ConditionalT,
                                                                     ConditionalSubType,
                                                                     PExtras,
                                                                     RefOrbitMode,
                                                                     HostType>();
        auto error = InitializeGPUMemory(idx, cached != nullptr, ctx.ItersMemory);
        if (error) {
            ctx.Failed = true;
            MessageBoxCudaError(error, __FILE__, __LINE__);
            return false;
        }
        const auto *results = m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                                               ConditionalT,
                                                                               ConditionalSubType,
                                                                               PExtras,
                                                                               RefOrbitMode,
                                                                               HostType>(ctx.Ptz);
        if (GetStopCalculating())
            return false;
        if (!results || !results->HasOrbit() ||
            (RefOrbitMode != RefOrbitCalc::Extras::None && !results->GetLaReference()) ||
            Encoded != (results->GetBlocks() != nullptr)) {
            FractalShark::Log::Write("Missing orbit or LA table for GPU rendering", __FILE__, __LINE__);
            ctx.Failed = true;
            return false;
        }
        ctx.OrbitGeneration = results->GetGenerationNumber();
        if constexpr (Encoded) {
            error =
                renderer.InitializeOrbitBlocks<IterType, T, SubType, ConditionalT, ConditionalSubType>(
                    results->GetUploadGeneration(),
                    results->GetBlocks()->GetView(),
                    results->GetPeriodMaybeZero(),
                    results->GetLaReference());
        } else {
            GPUPerturbResults<IterType, T, PExtras> gpuResults{
                static_cast<IterType>(results->GetCompressedOrUncompressedOrbitSize()),
                results->GetCountOrbitEntries(),
                results->GetOrbitXLow(),
                results->GetOrbitYLow(),
                results->GetOrbitData(),
                results->GetPeriodMaybeZero()};
            error = renderer.InitializePerturb<IterType, T, SubType, PExtras, T>(
                false,
                results->GetUploadGeneration(),
                &gpuResults,
                0,
                nullptr,
                results->GetLaReference());
        }
        if (error) {
            ctx.Failed = true;
            MessageBoxCudaError(error, __FILE__, __LINE__);
            return false;
        }
        m_RefOrbit.RecordUpload(renderer.GetReferenceUpload());
        renderer.ClearMemory<IterType>();
        HighPrecision centerX = results->GetHiX() - ctx.Ptz.GetMinX();
        HighPrecision centerY = results->GetHiY() - ctx.Ptz.GetMaxY();
        FillCoord(centerX, centerX2);
        FillCoord(centerY, centerY2);
        return true;
    };
    if constexpr (PExtras == PerturbExtras::Disable) {
        if (!(IsPackedRefOrbit(m_OrbitStorage.Method) ? prepare.template operator()<true>()
                                                      : prepare.template operator()<false>()))
            return;
    } else if (!prepare.template operator()<false>()) {
        return;
    }

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();
    // A generation owns both the orbit and its version-specific table.
    const auto result = [&] {
        if constexpr (IsLAv3(RenderAlg::Algorithm)) {
            return renderer.RenderPerturbLAv3<IterType, T, SubType, PExtras>(
                dx2, dy2, centerX2, centerY2, GetNumIterations<IterType>());
        } else {
            return renderer.RenderPerturbLAv2<IterType, T, SubType, Mode, PExtras>(
                AlgorithmForView(ctx.Ptz),
                cx2,
                cy2,
                dx2,
                dy2,
                centerX2,
                centerY2,
                GetNumIterations<IterType>());
        }
    }();

    if (result) {
        ctx.Failed = true;
        MessageBoxCudaError(result, __FILE__, __LINE__);
        return;
    }
}

template <typename IterType, class T, class SubType, class T2, class SubType2>
void
Fractal::CalcGpuPerturbationFractalScaledBLA(RendererIndex idx,
                                             [[maybe_unused]] bool drawFractal,
                                             CalcContext &ctx)
{
    T cx2{}, cy2{}, dx2{}, dy2{};
    T centerX2{}, centerY2{};
    FillGpuCoords<T>(cx2, cy2, dx2, dy2, ctx);

    auto *results =
        m_RefOrbit.GetAndCreateUsefulPerturbationResults<IterType,
                                                         T,
                                                         SubType,
                                                         PerturbExtras::Bad,
                                                         RefOrbitCalc::Extras::None>(ctx.Ptz);
    if (GetStopCalculating())
        return;

    // Each nonempty pixel loop needs the origin and a readable successor.
    if (!results || (GetNumIterations<IterType>() && results->GetCountOrbitEntries() < 2)) {
        ctx.Failed = true;
        FractalShark::Log::LogLine(__FILE__, __LINE__) << "Missing scaled reference samples";
        return;
    }
    ctx.OrbitGeneration = results->GetGenerationNumber();

    auto *results2 =
        m_RefOrbit
            .CopyUsefulPerturbationResults<IterType, T, PerturbExtras::Bad, T2, PerturbExtras::Bad>(
                *results);

    uint32_t err = InitializeGPUMemory(idx, true, ctx.ItersMemory);
    if (err) {
        ctx.Failed = true;
        MessageBoxCudaError(err, __FILE__, __LINE__);
        return;
    }

    auto &renderer = GetRenderer(idx);
    renderer.ClearMemory<IterType>();

    HighPrecision centerX = results->GetHiX() - ctx.Ptz.GetMinX();
    HighPrecision centerY = results->GetHiY() - ctx.Ptz.GetMaxY();

    FillCoord(centerX, centerX2);
    FillCoord(centerY, centerY2);

    GPUPerturbResults<IterType, T, PerturbExtras::Bad> gpuResults{
        (IterType)results->GetCountOrbitEntries(),
        results->GetCountOrbitEntries(),
        results->GetOrbitXLow(),
        results->GetOrbitYLow(),
        results->GetOrbitData(),
        results->GetPeriodMaybeZero()};

    GPUPerturbResults<IterType, T2, PerturbExtras::Bad> gpuResults2{
        (IterType)results2->GetCountOrbitEntries(),
        results2->GetCountOrbitEntries(),
        results2->GetOrbitXLow(),
        results2->GetOrbitYLow(),
        results2->GetOrbitData(),
        results2->GetPeriodMaybeZero()};

    if (gpuResults.GetCompressedSize() != gpuResults2.GetCompressedSize()) {
        FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Mismatch on size";
        ctx.Failed = true;
        return;
    }

    if (!ctx.Export)
        m_BenchmarkData.m_PerPixel.StartTimer();
    auto result = renderer.RenderPerturbBLAScaled<IterType, T>(AlgorithmForView(ctx.Ptz),
                                                               &gpuResults,
                                                               &gpuResults2,
                                                               cx2,
                                                               cy2,
                                                               dx2,
                                                               dy2,
                                                               centerX2,
                                                               centerY2,
                                                               GetNumIterations<IterType>(),
                                                               m_IterationPrecision);

    if (result) {
        ctx.Failed = true;
        MessageBoxCudaError(result, __FILE__, __LINE__);
    }
}

void
Fractal::MessageBoxCudaError(uint32_t result, const char *file, int line)
{
    HpShark::LogCudaError(result, file, line);
}

// Called by the current-image GUI command after draining the render queue.
// Preserve the displayed density colors rather than recoloring Mandelbrot counts.
bool
Fractal::SaveReferenceOrbitImage(const std::wstring &filename) const
{
    if (!m_OrbitView)
        return false;
    const auto &image = *m_OrbitView;
    std::vector<unsigned char> raw;
    raw.reserve(image.Colors.size() * 6);
    for (const auto &color : image.Colors) {
        for (auto word : {color.r, color.g, color.b}) {
            raw.push_back(static_cast<unsigned char>(word >> 8));
            raw.push_back(static_cast<unsigned char>(word));
        }
    }
    std::vector<unsigned char> png;
    if (lodepng::encode(png,
                        raw,
                        static_cast<unsigned>(image.Width),
                        static_cast<unsigned>(image.Height),
                        LCT_RGB,
                        16))
        throw FractalSharkSeriousException("Cannot encode reference orbit image");
    const auto result =
        WriteFileTransactionally(filename, SaveOverwritePolicy::ReplaceExisting, [&](std::ostream &out) {
            out.write(reinterpret_cast<const char *>(png.data()),
                      static_cast<std::streamsize>(png.size()));
        });
    if (result.Outcome != SaveOutcome::Written)
        throw FractalSharkSeriousException("Cannot save reference orbit image");
    return true;
}

PngParallelSave::EncoderBackend
Fractal::CurrentSaveBackend() const
{
    const auto *view = GetCompletedView();
    return view && !view->Facts.Algorithm.UseLocalColor && !GpuBypassed()
               ? PngParallelSave::EncoderBackend::Gpu
               : PngParallelSave::EncoderBackend::Cpu;
}

int
Fractal::SaveCurrentFractal(std::wstring filenameBase, bool copyTheIters, SaveOverwritePolicy overwrite)
{
    return SaveFractalData<PngParallelSave::Type::PngImg>(
        std::move(filenameBase), copyTheIters, overwrite);
}

std::future<SaveResult>
Fractal::SaveCurrentFractalWithResult(std::wstring filenameBase,
                                      bool copyTheIters,
                                      SaveOverwritePolicy overwrite)
{
    const auto backend = CurrentSaveBackend();
    std::future<SaveResult> completion;
    m_SavePool->Submit(
        [this, backend, filenameBase = std::move(filenameBase), copyTheIters, overwrite, &completion] {
            // Submit reserves capacity before creating the potentially large image snapshot.
            auto save = CreateSaveTask(
                PngParallelSave::Type::PngImg, backend, filenameBase, copyTheIters, overwrite);
            // Pass ownership as an invocation argument rather than capturing it in the
            // packaged task's shared state. Keeping the future cannot keep the snapshot alive.
            std::packaged_task<SaveResult(std::unique_ptr<PngParallelSave>)> task(
                [](std::unique_ptr<PngParallelSave> snapshot) { return snapshot->Run(); });
            completion = task.get_future();
            return FractalSaveThreadPool::Task(
                [task = std::move(task), save = std::move(save)]() mutable { task(std::move(save)); });
        });
    return completion;
}

template <PngParallelSave::Type Typ>
int
Fractal::SaveFractalData(std::wstring filenameBase, bool copyTheIters, SaveOverwritePolicy overwrite)
{
    const auto backend = Typ == PngParallelSave::Type::PngImg ? CurrentSaveBackend()
                                                              : PngParallelSave::EncoderBackend::Cpu;
    m_SavePool->Submit([this, backend, filenameBase = std::move(filenameBase), copyTheIters, overwrite] {
        auto save = CreateSaveTask(Typ, backend, filenameBase, copyTheIters, overwrite);
        return FractalSaveThreadPool::Task([save = std::move(save)] { save->Run(); });
    });
    return 0;
}

std::unique_ptr<PngParallelSave>
Fractal::CreateSaveTask(PngParallelSave::Type type,
                        PngParallelSave::EncoderBackend backend,
                        std::wstring filenameBase,
                        bool copyTheIters,
                        SaveOverwritePolicy overwrite)
{
    PngParallelSave::ReturnIterationsFunction returnIterations;
    if (!copyTheIters) {
        // Uninitialize and dimension changes drain saves before this owner can disappear.
        returnIterations = [this](ItersMemoryContainer &&iterations) {
            ReturnIterMemory(std::move(iterations));
        };
    }
    const auto *view = GetCompletedView();
    auto save = MakeSaveSnapshot(type,
                                 backend,
                                 std::move(filenameBase),
                                 overwrite,
                                 m_CurIters,
                                 copyTheIters,
                                 view ? view->NumIterations : m_NumIterations,
                                 std::move(returnIterations));
    if (!copyTheIters)
        SetCurItersMemory();
    return save;
}

std::unique_ptr<PngParallelSave>
Fractal::MakeSaveSnapshot(PngParallelSave::Type type,
                          PngParallelSave::EncoderBackend backend,
                          std::wstring filename,
                          SaveOverwritePolicy overwrite,
                          ItersMemoryContainer &iterations,
                          bool copy,
                          IterTypeFull limit,
                          PngParallelSave::ReturnIterationsFunction recycle)
{
    std::vector<Color16> palette;
    if (type == PngParallelSave::Type::PngImg)
        palette = m_Palette.GetSnapshotColors(limit);
    const auto maximum = iterations.GetIterType() == IterTypeEnum::Bits32 ? GetMaxIterations<uint32_t>()
                                                                          : GetMaxIterations<uint64_t>();
    return std::make_unique<PngParallelSave>(type,
                                             backend,
                                             std::move(filename),
                                             overwrite,
                                             iterations,
                                             copy,
                                             limit,
                                             m_Palette.GetMapping(),
                                             static_cast<uint32_t>(m_Palette.GetAuxDepth()),
                                             maximum,
                                             std::move(palette),
                                             *m_SavePool,
                                             std::move(recycle));
}

bool
Fractal::CleanupThreads(bool all)
{
    return m_SavePool ? m_SavePool->Cleanup(all) : false;
}

const BenchmarkDataCollection &
Fractal::GetBenchmark() const
{
    return m_BenchmarkData;
}

const HighPrecision &
Fractal::GetMinX() const
{
    return m_Ptz.GetMinX();
}

const HighPrecision &
Fractal::GetMaxX() const
{
    return m_Ptz.GetMaxX();
}

const HighPrecision &
Fractal::GetMinY() const
{
    return m_Ptz.GetMinY();
}

const HighPrecision &
Fractal::GetMaxY() const
{
    return m_Ptz.GetMaxY();
}

size_t
Fractal::GetRenderWidth() const
{
    return m_ScrnWidth;
}

size_t
Fractal::GetRenderHeight() const
{
    return m_ScrnHeight;
}

int
Fractal::SaveHiResFractal(std::wstring filename, SaveOverwritePolicy overwrite)
{
    m_RenderPool->Drain();
    ResetStopCalculating();
    constexpr size_t highResolutionDimension = 16'384;
    return SaveSquareFractal(std::move(filename), overwrite, highResolutionDimension);
}

int
Fractal::SaveSquareFractal(std::wstring filename, SaveOverwritePolicy overwrite, size_t side)
{
    // The direct calculation borrows renderer 0 and the reference cache.
    // Only the copied bounds and the private output ever have export dimensions.
    auto view = m_Ptz;
    view.SquareAspectRatio(side, side);
    const auto backend = AlgorithmForView(view).UseLocalColor ? PngParallelSave::EncoderBackend::Cpu
                                                              : PngParallelSave::EncoderBackend::Gpu;
    ItersMemoryContainer target(
        GetIterType(), side, side, GetGpuAntialiasing(), ItersMemoryContainer::Storage::CountsOnly);
    // Respect cancellation during allocation as well as during computation.
    if (GetStopCalculating())
        return 1;
    CalcContext ctx{view, target, false, true};
    CalcFractal(RendererIndex::Renderer0, true, ctx);
    if (ctx.Failed || GetStopCalculating())
        return 1;

    // Submit invokes the factory synchronously. Only the owned count buffer
    // and palette travel to the encoder. Do not recycle this into the UI pool.
    m_SavePool->Submit([&] {
        auto save = MakeSaveSnapshot(PngParallelSave::Type::PngImg,
                                     backend,
                                     std::move(filename),
                                     overwrite,
                                     target,
                                     false,
                                     m_NumIterations,
                                     {});
        return FractalSaveThreadPool::Task([save = std::move(save)] { save->Run(); });
    });
    return 0;
}

int
Fractal::SaveItersAsText(std::wstring filenameBase, SaveOverwritePolicy overwrite)
{
    return SaveFractalData<PngParallelSave::Type::ItersText>(std::move(filenameBase), true, overwrite);
}

void
Fractal::SaveRefOrbit(CompressToDisk compression, std::wstring filename) const
{
    ScopedBenchmarkStopper stopper(m_BenchmarkData.m_RefOrbitSave);
    m_RefOrbit.SaveOrbit(compression, filename);
}

void
Fractal::DiffRefOrbits(CompressToDisk compression,
                       std::wstring outFile,
                       std::wstring filename1,
                       std::wstring filename2) const
{

    m_RefOrbit.DiffOrbit(compression, outFile, filename1, filename2);
}

void
Fractal::LoadRefOrbit(RecommendedSettings *oldSettings,
                      CompressToDisk compression,
                      ImaginaSettings imaginaSettings,
                      std::wstring filename)
{

    ScopedBenchmarkStopper stopper(m_BenchmarkData.m_RefOrbitLoad);

    RecommendedSettings recommendedSettings{};

    // Store the old algorithm so we can restore it later.
    if (oldSettings) {
        // Store "RenderAlgorithm::AUTO" if applicable.
        *oldSettings = RecommendedSettings{GetPrecision(),
                                           m_Ptz.GetMinX(),
                                           m_Ptz.GetMinY(),
                                           m_Ptz.GetMaxX(),
                                           m_Ptz.GetMaxY(),
                                           m_RenderAlgorithm,
                                           GetNumIterations<IterTypeFull>()};

        oldSettings->OverrideIterType(GetIterType());
        oldSettings->Storage = m_OrbitStorage;
    }

    // For current-renderer loads Auto resolves against the file's bounds.
    // Failure leaves both the visible selection and the current view intact.
    const auto *imported = m_RefOrbit.LoadOrbit(
        imaginaSettings, compression, m_RenderAlgorithm, filename, &recommendedSettings);
    if (imported) {
        // This reference has just become the preferred cache entry. The
        // ordinary interactive setter would discard that association.
        m_OrbitStorage = recommendedSettings.Storage;
    }

    if (imaginaSettings == ImaginaSettings::UseSaved) {
        auto saved = recommendedSettings.GetRenderAlgorithm();
        // In CPU-only mode the HDR LA v2 renderers consume exactly the
        // same reference words as their GPU counterparts.
        if (m_BypassGpu && saved.Algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3)
            saved = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
        if (m_BypassGpu && saved.Algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)
            saved = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR);
        const bool success = ApplyRenderAlgorithm(saved, true);
        if (!success) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << L"Warning: saved render algorithm is not supported on this system.";
        }

        SetIterType(recommendedSettings.GetIterType());
    }

    const auto requestedLimit = recommendedSettings.GetNumIterations();
    const auto actualLimit = std::min<IterTypeFull>(requestedLimit, GetMaxIterationsRT());
    if (actualLimit != requestedLimit)
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "[Imagina] Clamping " << requestedLimit << " iterations to " << actualLimit
            << " for the current counter width.";
    SetNumIterations<IterTypeFull>(actualLimit);

    const auto &ptz = recommendedSettings.GetPointZoomBBConverter();
    m_Ptz = ptz;
    NormalizeOrbitStorage();
    // Keep the imported orbit, but discard the previous viewport's reference guess.
    // A different counter width, renderer or precision can require a fresh orbit.
    // In that case the calculator must start at the newly loaded center.
    m_RefOrbit.ResetGuess();
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "[Imagina] Restored view with " << GetRenderAlgorithmName() << ", "
        << (GetIterType() == IterTypeEnum::Bits32 ? 32 : 64) << "-bit counters and " << actualLimit
        << " iterations per pixel.";

    ChangedMakeDirty();
}

void
Fractal::SetResultsAutosave(AddPointOptions enable)
{
    // Custom samples are always session-local. Switching between the two
    // file-backed settings leaves the same temporary mapping eligible.
    if ((enable == AddPointOptions::DontSave) != (GetResultsAutosave() == AddPointOptions::DontSave))
        m_FormulaRefOrbit.ClearPerturbationResults();
    m_RefOrbit.SetOptions(enable);
}

AddPointOptions
Fractal::GetResultsAutosave() const
{
    return m_RefOrbit.GetOptions();
}

// This function is used for benchmarking.
// Note that it does not return correct results
// if there are any pixels on the screen that took
// zero iterations to escape from.
uint64_t
Fractal::FindTotalItersUsed()
{
    uint64_t numIters = 0;
    size_t x, y;
    for (y = 0; y < m_CurIters.m_OutputHeight; y++) {
        for (x = 0; x < m_CurIters.m_OutputWidth; x++) {
            numIters += m_CurIters.GetItersArrayValSlow(x, y);
        }
    }

    return numIters;
}

//////////////////////////////////////////////////////////////////////////////
// Helper functions for converting from one coordinate system to another.
// "Calculator coordinates" are those one normally thinks of in math with
// the x-y axes.  "Screen coordinates" are those one thinks of with regards
// to most computer screens.
//////////////////////////////////////////////////////////////////////////////
template <bool IncludeGpuAntialiasing>
HighPrecision
Fractal::XFromScreenToCalc(HighPrecision x) const
{
    size_t aa = IncludeGpuAntialiasing ? GetGpuAntialiasing() : 1;
    return NavigationView().XFromScreenToCalc(
        std::move(x), m_OrbitView ? m_OrbitView->Width : m_ScrnWidth, aa);
}

template <bool IncludeGpuAntialiasing>
HighPrecision
Fractal::YFromScreenToCalc(HighPrecision y) const
{
    size_t aa = IncludeGpuAntialiasing ? GetGpuAntialiasing() : 1;
    return NavigationView().YFromScreenToCalc(
        std::move(y), m_OrbitView ? m_OrbitView->Height : m_ScrnHeight, aa);
}

template HighPrecision Fractal::XFromScreenToCalc<false>(HighPrecision x) const;
template HighPrecision Fractal::XFromScreenToCalc<true>(HighPrecision x) const;
template HighPrecision Fractal::YFromScreenToCalc<false>(HighPrecision y) const;
template HighPrecision Fractal::YFromScreenToCalc<true>(HighPrecision y) const;

HighPrecision
Fractal::XFromCalcToScreen(HighPrecision x) const
{
    return m_Ptz.XFromCalcToScreen(std::move(x), m_ScrnWidth);
}

HighPrecision
Fractal::YFromCalcToScreen(HighPrecision y) const
{
    return m_Ptz.YFromCalcToScreen(std::move(y), m_ScrnHeight);
}

void
Fractal::ForceRecalc()
{
    ChangedMakeDirty();
}

const LAParameters &
Fractal::GetLAParameters() const
{
    return m_LAParameters;
}

LAParameters &
Fractal::GetLAParameters()
{
    return m_LAParameters;
}

void
Fractal::GetRenderDetails(std::string &shortStr, std::string &longStr) const
{
    GetRenderDetails(shortStr, longStr, true);
}

RenderFacts
Fractal::CaptureRenderFacts(const PointZoomBBConverter &ptz, RenderAlgorithm algorithm) const
{
    RenderFacts facts;
    facts.PaletteRotation = m_Palette.GetPaletteRotation();
    facts.Algorithm = algorithm;
    facts.Storage = SupportsOrbitStorage(algorithm.Algorithm) ? m_OrbitStorage.Method
                                                              : RefOrbitStorageMode::Uncompressed;
    facts.IterType = GetIterType();
    facts.AutoPixels = m_RenderAlgorithm.Algorithm == RenderAlgorithmEnum::AUTO;
    facts.Width = GetRenderWidth();
    facts.Height = GetRenderHeight();
    facts.Antialiasing = GetGpuAntialiasing();
    facts.PaletteDepth = GetPaletteDepth();
    facts.PolicyBits = GetPrecision(ptz, false);
    facts.CoordinateBits = ptz.GetMinX().precisionInBits();
    if (IsCustomFormula(algorithm.Algorithm) && m_Formula && m_Formula->Reference) {
        facts.FormulaPerturbation = true;
        facts.ReferencePlan.Requested = RefOrbitBackend::ST;
        facts.ReferencePlan.Backend = RefOrbitBackend::ST;
        facts.ReferencePlan.RequestedBits = GetReferencePrecisionOverride();
    } else if (algorithm.RequiresReferencePoints) {
        facts.ReferencePlan = m_RefOrbit.GetBackendDecision();
        IterateRenderAlgs([&](auto index) {
            constexpr auto candidate = std::get<index.value>(RenderAlgorithmsTuple);
            if (algorithm == candidate.Algorithm && RequiresLATable(candidate.Algorithm, candidate.LAv2))
                facts.Table = IsLAv3(candidate.Algorithm)
                                  ? FractalShark::LAv3::ConstructionParameters(GetLAParameters())
                                  : GetLAParameters();
        });
    } else {
        facts.ReferencePlan.Requested = GetRequestedPerturbationAlg();
        facts.ReferencePlan.RequestedBits = GetReferencePrecisionOverride();
    }
    facts.SaveMs = GetBenchmark().m_RefOrbitSave.GetDeltaInMs();
    facts.LoadMs = GetBenchmark().m_RefOrbitLoad.GetDeltaInMs();
    facts.FeatureMs = GetBenchmark().m_FeatureFinder.GetDeltaInMs();
    facts.RefinementMs = GetBenchmark().m_FeatureFinderHP.GetDeltaInMs();
    // The first snapshot is taken during pool construction, before
    // construction of the feature finder. Later frames own a value copy.
    if (m_FeatureOrchestrator) {
        facts.LastRefinement = m_FeatureOrchestrator->GetLastExecution();
        facts.LastHierarchicalFeatureFinder =
            m_FeatureOrchestrator->GetLastFeatureFinderHierarchicalStats();
    }
    return facts;
}

std::string
Fractal::AutoReferenceLabel() const
{
    return m_RenderPool ? m_RenderPool->AutoReferenceLabel() : "Auto";
}

void
Fractal::GetRenderDetails(std::string &shortStr, std::string &longStr, bool includeClipboardNotice) const
{
    // Synchronous callers inspect the retained CPU buffer after Drain().
    // A new buffer can only describe current settings until its first render.
    RenderDetailsReport report;
    if (m_RenderPool && m_RenderPool->m_PublishedView) {
        report = FormatRenderDetails(*m_RenderPool->m_PublishedView, false, includeClipboardNotice);
    } else {
        PresentedViewState view{
            m_Ptz, GetNumIterationsRT(), 0, false, CaptureRenderFacts(m_Ptz, GetRenderAlgorithm())};
        report = FormatRenderDetails(view, true, includeClipboardNotice);
    }
    shortStr = std::move(report.Body);
    longStr = std::move(report.Clipboard);
}

RenderDetailsReport
Fractal::FormatRenderDetails(const PresentedViewState &view,
                             bool settingsOnly,
                             bool includeClipboardNotice)
{
    // Format each field once. Preserve the linear order for CLI and clipboard
    // consumers while grouping the same sections in the two dialog panes.
    RenderDetailsReport report;
    std::string section;
    const auto finishSection = [&](std::string &pane) {
        report.Body += section;
        pane += section;
        section.clear();
    };
    const auto &facts = view.Facts;
    const auto &minX = view.Ptz.GetMinX();
    const auto &minY = view.Ptz.GetMinY();
    const auto &maxX = view.Ptz.GetMaxX();
    const auto &maxY = view.Ptz.GetMaxY();

    std::stringstream ss;
    std::string s;

    const auto setupSS = [&](const HighPrecision &num) -> std::string {
        ss.str("");
        ss.clear();
        ss << std::setprecision(std::numeric_limits<HighPrecision>::max_digits10);
        ss << num;
        return ss.str();
    };

    s = setupSS(minX);
    const auto sminX = std::string(s.begin(), s.end());

    s = setupSS(minY);
    const auto sminY = std::string(s.begin(), s.end());

    s = setupSS(maxX);
    const auto smaxX = std::string(s.begin(), s.end());

    s = setupSS(maxY);
    const auto smaxY = std::string(s.begin(), s.end());

    const auto &pz = view.Ptz;
    s = setupSS(pz.GetPtX());
    const auto ptXStr = std::string(s.begin(), s.end());

    s = setupSS(pz.GetPtY());
    const auto ptYStr = std::string(s.begin(), s.end());

    auto reducedPrecZF = pz.GetZoomFactor();
    reducedPrecZF.precisionInBits(50);
    s = setupSS(reducedPrecZF);
    const auto zoomFactorStr = std::string(s.begin(), s.end());

    section = includeClipboardNotice ? "This text is copied to clipboard.\r\n" : "";
    section += std::format("Per-pixel algorithm = {}{}\r\n",
                           view.OrbitView ? "Reference orbit density" : facts.Algorithm.AlgorithmStr,
                           !view.OrbitView && facts.AutoPixels ? " (Auto)" : "");
    if (IsCustomFormula(facts.Algorithm.Algorithm)) {
        section +=
            facts.FormulaPerturbation ? "Formula mode = Perturbation\r\n" : "Formula mode = Direct\r\n";
        section += facts.FormulaDetails;
    }
    if (facts.Recolored)
        section += "Recolored from retained iterations\r\n";
    if (facts.Progressive)
        section += "Rendering in progress\r\n";
    section += std::format("Iteration limit = {}\r\n"
                           "Iteration counter = {} bits\r\n"
                           "Dimensions: {} x {}\r\n"
                           "Antialiasing: {}\r\n"
                           "Pixel sample dimensions: {} x {}\r\n"
                           "Palette depth: {}\r\n"
                           "Coordinate precision = {} bits\r\n",
                           view.NumIterations,
                           facts.IterType == IterTypeEnum::Bits32 ? 32 : 64,
                           facts.Width,
                           facts.Height,
                           facts.Antialiasing,
                           facts.Width * facts.Antialiasing,
                           facts.Height * facts.Antialiasing,
                           facts.PaletteDepth,
                           facts.CoordinateBits);
    std::string laParametersStr{"LA construction = none\r\n"};
    if (facts.Table && !view.OrbitView) {
        const auto &laParameters = *facts.Table;
        const bool useV3 = IsLAv3(facts.Algorithm.Algorithm);
        const auto threadingVal = laParameters.GetThreading();
        std::string threadingStr;
        if (threadingVal == LAParameters::LAThreadingAlgorithm::SingleThreaded) {
            threadingStr = "Single threaded";
        } else if (threadingVal == LAParameters::LAThreadingAlgorithm::MultiThreaded) {
            threadingStr = "Multi threaded";
        } else {
            threadingStr = "Unknown";
        }

        laParametersStr =
            std::string("LA construction = ") + (useV3 ? "v3" : "v2") + "\r\n" +
            std::string("LA step size divisor = ") + std::to_string(laParameters.PeriodDivisor()) +
            "\r\n" + std::string("LA row storage = ") +
            (laParameters.GetStorage() == LAParameters::Storage::Dense ? "dense"
                                                                       : "lossless deduplication") +
            "\r\n" + std::string("Detection method = ") +
            std::to_string(laParameters.GetDetectionMethod()) + "\r\n" +
            std::string("Threshold scale = ") + std::to_string(laParameters.GetLAThresholdScaleExp()) +
            "\r\n" + std::string("Threshold C scale = ") +
            std::to_string(laParameters.GetLAThresholdCScaleExp()) + "\r\n" +
            std::string("Stage 0 period detection threshold 2 = ") +
            std::to_string(laParameters.GetStage0PeriodDetectionThreshold2Exp()) + "\r\n" +
            std::string("Period detection threshold 2 = ") +
            std::to_string(laParameters.GetPeriodDetectionThreshold2Exp()) + "\r\n" +
            std::string("Stage 0 period detection threshold = ") +
            std::to_string(laParameters.GetStage0PeriodDetectionThresholdExp()) + "\r\n" +
            std::string("Period detection threshold = ") +
            std::to_string(laParameters.GetPeriodDetectionThresholdExp()) + "\r\n" +
            std::string("LA Threading: ") + threadingStr + "\r\n";
        if (facts.Reference) {
            const auto &reference = *facts.Reference;
            laParametersStr += std::format("LA size: {}\r\n", reference.LASize);
            if (reference.LASize)
                laParametersStr +=
                    std::format("LA storage = {}\r\nPhysical rows = {}\r\n"
                                "Indexed pages = {}\r\nIndex bytes = {}\r\nLA bytes = {} (dense {})\r\n",
                                reference.LADeduplicated ? "Lossless deduplication" : "Dense",
                                reference.LAPhysicalRows,
                                reference.LAIndexedPages,
                                reference.LAIndexBytes,
                                reference.LABytes,
                                reference.LADenseBytes);
        }
    }

    if (!view.OrbitView)
        section += "\r\nLA parameters:\r\n" + laParametersStr;
    if (!settingsOnly && !view.OrbitView && !facts.Progressive) {
        section += std::format("\r\nBenchmark data:\r\nOverall (ms) = {}\r\nPer pixel (ms) = {}\r\n"
                               "Last RefOrbit save (ms) = {}\r\nLast RefOrbit load (ms) = {}\r\n"
                               "Last Feature Finder time low-prec (ms) = {}\r\n"
                               "Last Feature Finder time high-prec (ms) = {}\r\n",
                               facts.OverallMs,
                               facts.PixelMs,
                               facts.SaveMs,
                               facts.LoadMs,
                               facts.FeatureMs,
                               facts.RefinementMs);
        if (facts.Reference) {
            const auto &orbit = *facts.Reference;
            // A stored duration describes the original generation on a cache hit.
            if (!orbit.Imported)
                section += std::format("Original RefOrbit build (ms) = {}\r\n", orbit.OrbitMilliseconds);
            if (facts.Table)
                section += std::format("LA generation time (ms) = {}\r\n", orbit.LAMilliseconds);
        }
        const auto &run = facts.LastRefinement;
        if (run.First != FeatureFinderBackend::Auto) {
            section += std::format("\r\nLast Feature Finder refinement:\r\n"
                                   "Selection = {}\r\nStarting engine = {}\r\n",
                                   FeatureFinderBackendName(run.Selection),
                                   FeatureFinderBackendName(run.First));
            if (run.Switches)
                section += std::format("Last engine = {}\r\nEngine switches = {}\r\n",
                                       FeatureFinderBackendName(run.Last),
                                       run.Switches);
        }
        if (const auto &nr = facts.LastHierarchicalFeatureFinder) {
            section += std::format(
                "Last Newton result = Hierarchical, period {}, "
                "{}, {}-bit target\r\n"
                "Newton / Halley corrections = {} / {}, {} main and {} validation passes\r\n"
                "Refinement start = {}\r\n"
                "Newton work = {} CPU ST / {} CPU MT / {} Direct / {} NTT ({} validation, {} replayed), "
                "{} training steps, {} CPU training products, {} envelope steps\r\n"
                "Newton preparation = {:.3f} ms, {} fresh / {} reused base rows, {} CPU / {} CUDA "
                "pieces ({} CUDA rows), {} fallbacks\r\n"
                "Newton scalar preparation = {:.3f} ms, {} anchors, {} coefficient rows reused\r\n"
                "Newton joins = {} CUDA pairs in {} rounds, {} CPU products in {:.3f} ms\r\n"
                "Newton interpolation = {} divisions, {} terms evaluated, {} tables deferred\r\n"
                "Newton deferred interiors = {} recorded, {} expanded for larger maps\r\n"
                "Newton fits = {} shared, {} promoted, {} degree upgrades, {} deferred, "
                "{} peak threads\r\n"
                "Newton skips = {} in {} blocks ({} polynomial, {} interpolated, "
                "{} shifted), lengths {}-{}, {} levels, degree {}, peak {} table nodes (including "
                "critical entrance)\r\n"
                "Newton precision = {}-{} bits, {} changes, {} restores, {} fresh passes, "
                "{} rejected jumps, {} proper divisor checks, {} map bytes\r\n",
                nr->Period,
                nr->BoundedValidation ? "bounded residual and earlier returns"
                                      : "guarded numerical check",
                nr->GoalBits,
                nr->NewtonSteps,
                nr->HalleySteps,
                nr->MainPasses,
                nr->ValidationPasses,
                nr->Resumed ? "resumed" : "fresh",
                nr->CpuSteps - nr->MtSteps,
                nr->MtSteps,
                nr->DirectSteps,
                nr->NttSteps,
                nr->ValidationSteps,
                nr->ReplayedSteps,
                nr->TrainingSteps,
                nr->TrainingProducts,
                nr->EnvelopeSteps,
                nr->FitNanoseconds / 1.e6,
                nr->ScalarRows,
                nr->SharedScalarRows,
                nr->CpuFitPieces,
                nr->DeviceFitPieces,
                nr->DeviceFitRows,
                nr->FitFallbacks,
                nr->ScalarNanoseconds / 1.e6,
                nr->FitAnchors,
                nr->SharedCoefficientRows,
                nr->DeviceFitJoins,
                nr->DeviceFitRounds,
                nr->JoinProducts,
                nr->JoinNanoseconds / 1.e6,
                nr->TableDivisions,
                nr->TableTerms,
                nr->DeferredTables,
                nr->DeferredInteriors,
                nr->ExpandedInteriors,
                nr->SharedFits,
                nr->PromotedFits,
                nr->DegreeUpgrades,
                nr->DeferredFits,
                nr->MaxFitThreads,
                nr->Skipped,
                nr->Jumps,
                nr->PolynomialJumps,
                nr->InterpolationJumps,
                nr->ShiftedJumps,
                nr->ShortestBlock,
                nr->LongestBlock,
                nr->Levels,
                nr->MaxDegree,
                nr->MaxNodes,
                nr->MinBits,
                nr->MaxBits,
                nr->WidthChanges,
                nr->Restores,
                nr->FreshPasses,
                nr->RejectedJumps,
                nr->CheckedDivisors,
                nr->PeakBytes);
        }
    }
    section += std::format("ZoomFactor = {}\r\n", zoomFactorStr);
    finishSection(report.Rendering);
    section = FormatReferenceSummary(facts, settingsOnly);
    if (facts.Reference || (!view.OrbitView && SupportsOrbitStorage(facts.Algorithm.Algorithm))) {
        const auto storage = facts.Reference ? facts.Reference->Storage : facts.Storage;
        section += std::format("\r\nStorage and memory:\r\nOrbit storage = {}\r\n",
                               DescribeRefOrbitStorage(storage).Name);
    }
    if (facts.Reference) {
        const auto &orbit = *facts.Reference;
        const auto ratio = [&](uint64_t stored) {
            return stored ? std::to_string(static_cast<double>(orbit.UncompressedIters) / stored)
                          : std::string{"n/a"};
        };
        if (orbit.ReturnMap && !orbit.ReturnMap->FailureIndex) {
            section += std::format("Hierarchical scratch bytes = {}\r\n", orbit.ReturnMap->ScratchBytes);
            if (orbit.ReturnMap->SparseAnchors)
                section += std::format("Anchor bytes = {}\r\n", orbit.ReturnMap->SparseBytes);
        }
        if (orbit.Upload.Generation) {
            const auto &upload = orbit.Upload;
            section += std::format("CUDA orbit bytes (device / mapped host) = {} / {}\r\n"
                                   "CUDA LA bytes (device / mapped host) = {} / {}\r\n",
                                   upload.DeviceOrbitBytes,
                                   upload.MappedOrbitBytes,
                                   upload.DeviceLABytes,
                                   upload.MappedLABytes);
            if (IsPackedRefOrbit(orbit.Storage))
                section += std::format("CUDA orbit lookup = {}\r\n",
                                       upload.Direct ? "Direct dictionary" : "Packed blocks");
        }
        section += std::format("Reference bytes = {}\r\nOrbit points (including Z0) = {}\r\n",
                               orbit.OrbitBytes,
                               orbit.UncompressedIters);
        if (IsPackedRefOrbit(orbit.Storage))
            section += std::format("Physical entries = {}\r\n", orbit.CompressedIters);
        if (orbit.OrbitBytes && orbit.UncompressedIters)
            section +=
                std::format("Bits per orbit point = {:.3f}\r\nCompression ratio (bytes) = {:.3f}\r\n",
                            8.0 * orbit.OrbitBytes / orbit.UncompressedIters,
                            static_cast<double>(orbit.RawOrbitBytes) / orbit.OrbitBytes);
        if (IsPackedRefOrbit(orbit.Storage)) {
            section += std::format("Shared spans = {}\r\n", orbit.SharedSpans);
            if (orbit.PreferredUploadBytes)
                section += std::format("Preferred GPU orbit bytes = {} ({})\r\n",
                                       orbit.PreferredUploadBytes,
                                       orbit.DirectDictionary ? "direct dictionary" : "packed blocks");
        } else if (orbit.Storage == RefOrbitStorageMode::LossyRC) {
            section += std::format("Waypoints = {}\r\nCompression error exp = {}\r\n",
                                   orbit.CompressedIters,
                                   orbit.CompressionErrorExp);
        }
        if (orbit.CompressedIntermediateIters || orbit.DeltaIntermediatePrecision ||
            orbit.ExtraIntermediatePrecision)
            section += std::format(
                "\r\nIntermediate reuse:\r\nStored intermediate points = {}\r\nReuse compression error "
                "exponent = {}\r\n"
                "Reuse compression ratio = {}\r\nIntermediate precision difference (bits) = {}\r\n"
                "Extra intermediate precision (bits) = {}\r\n",
                orbit.CompressedIntermediateIters,
                orbit.IntermediateCompressionErrorExp,
                ratio(orbit.CompressedIntermediateIters),
                orbit.DeltaIntermediatePrecision,
                orbit.ExtraIntermediatePrecision);
    }
    finishSection(report.Reference);
    section += std::format("\r\nSetNumIterations<IterTypeFull>({});\r\n", view.NumIterations);
    finishSection(report.Rendering);
    report.Clipboard = report.Body;

    // Put some extra information on the clipboard.
    auto tempStr = std::format("Bounding box:\r\n"
                               "Center X: \"{}\"\r\n"
                               "Center Y: \"{}\"\r\n"
                               "zoomFactor: \"{}\"\r\n"
                               "minX = HighPrecision{{ \"{}\" }};\r\n"
                               "minY = HighPrecision{{ \"{}\" }};\r\n"
                               "maxX = HighPrecision{{ \"{}\" }};\r\n"
                               "maxY = HighPrecision{{ \"{}\" }};\r\n",
                               ptXStr,
                               ptYStr,
                               zoomFactorStr,
                               sminX,
                               sminY,
                               smaxX,
                               smaxY);

    report.Clipboard += tempStr;
    return report;
}

AboutInfo
Fractal::GetAboutInfo() const
{
    return BuildAboutInfo(m_GpuDiagnostics, m_GpuMode == GpuMode::Disabled, m_BypassGpu);
}

GpuMode
Fractal::GetGpuMode() const
{
    return m_GpuMode;
}

bool
Fractal::GpuBypassed() const
{
    return m_BypassGpu;
}

bool
Fractal::GetStopCalculating() const
{
    return AbortMonitor::GetStopCalculatingGlobal();
}

void
Fractal::ResetStopCalculating()
{
    AbortMonitor::ResetStopCalculatingGlobal();
}

} // namespace FractalShark
