#include "AbortMonitor.h"
#include "AlgCmds.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Exceptions.h"
#include "FeatureAutoZoomPlayback.h"
#include "FeatureFinder/FeatureFinder.h"
#include "FeatureFinder/FeatureFinderHierarchical.h"
#include "FeatureFinder/FeatureFinderOrchestrator.h"
#include "FeatureFinder/FeatureSummary.h"
#include "FeatureFinder/RefOrbitEndpointEvaluator.h"
#include "FeatureFinderCertificate.h"
#include "FeatureFinderProgress.h"
#include "Fractal.h"
#include "FractalPalette.h"
#include "FractalSaveThreadPool.h"
#include "GpuPrecisionDispatch.h"
#include "GuiFileOperations.h"
#include "ItersMemoryContainer.h"
#include "MenuState.h"
#include "PointZoomBBConverter.h"
#include "RecommendedSettings.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitDrawing.h"
#include "RefOrbit/RefOrbitParameterPack.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "RenderToConsole.h"
#include "RenderToPng.h"
#include "ScopedMpir.h"
#include "TaskWorkers.h"
#include "TestFramework.h"
#include "WPngImage/lodepng.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace FractalShark::Tests {

class RenderOverlayTestAccess {
public:
    static bool
    CanStart(RenderThreadPool &pool, const RenderWorkItem &item)
    {
        std::lock_guard lock(pool.m_WorkQueueMutex);
        return pool.CanStartWork(item);
    }

    static void
    PushFrame(RenderThreadPool &pool, RenderFrame frame)
    {
        pool.m_FrameQueue.Push(std::move(frame));
    }

    static bool
    ReadyAt(RenderThreadPool &pool, uint64_t sequence, std::chrono::steady_clock::time_point now)
    {
        RenderFrameInfo info{};
        return pool.m_FrameQueue.TryPeekNextInOrder(sequence, info) &&
               pool.IsPresentationReady(sequence, info, now);
    }

    static void
    PresentAt(RenderThreadPool &pool,
              const RenderFrame &frame,
              std::chrono::steady_clock::time_point now)
    {
        pool.RecordPresentedFrame(frame, now);
    }

    static bool
    FeaturesVisible(const RenderThreadPool &pool)
    {
        return pool.m_FeatureOverlay == FractalShark::FeatureOverlayVisibility::Visible;
    }

    static void
    Present(RenderThreadPool &pool, const RenderFrame &frame)
    {
        pool.RecordPresentedFrame(frame, std::chrono::steady_clock::now());
    }

    static bool
    PresentPreview(RenderThreadPool &pool, RenderFrame &frame)
    {
        if (!pool.PreparePreview(frame))
            return false;
        Present(pool, pool.m_VisiblePreview);
        return true;
    }

    static uint64_t
    Generation(const RenderThreadPool &pool)
    {
        return pool.m_EnqueueGeneration.load();
    }

    static void
    CancelPreview(RenderThreadPool &pool)
    {
        pool.ForgetPreview();
    }

    static void
    SetCurrent(RenderThreadPool &pool, const PresentedViewState &current)
    {
        pool.RememberSettings(current);
    }

    static bool
    WorkersJoined(RenderThreadPool &pool)
    {
        for (const auto &worker : pool.m_Workers)
            if (worker.joinable())
                return false;
        return !pool.m_GlConsumerThread.joinable();
    }

    static bool
    PopFrame(RenderThreadPool &pool, uint64_t sequenceNumber, RenderFrame &frame)
    {
        return pool.m_FrameQueue.TryPopNextInOrder(sequenceNumber, frame);
    }
};

namespace {

struct ScopedMpfComplex {
    mpf_complex Value;

    explicit ScopedMpfComplex(mp_bitcnt_t precision) { mpf_complex_init(Value, precision); }
    ~ScopedMpfComplex() { mpf_complex_clear(Value); }
};

void
SetComplex(mpf_complex &value, double real, double imaginary)
{
    mpf_set_d(value.re, real);
    mpf_set_d(value.im, imaginary);
}

std::filesystem::path
FindTestMap()
{
    std::filesystem::path directory = std::filesystem::current_path();
    while (true) {
        const std::filesystem::path candidate = directory / "test.map";
        std::error_code error;
        if (std::filesystem::is_regular_file(candidate, error)) {
            return candidate;
        }

        const std::filesystem::path parent = directory.parent_path();
        if (parent == directory) {
            return {};
        }
        directory = parent;
    }
}

} // namespace

TEST(FractalSharkLib_TaskWorkersReuseAfterFailure)
{
    Platform::TaskWorkers team;
    std::array<std::thread::id, 3> ids{};
    std::array<size_t, 3> runs{};
    auto record = [&](size_t i) {
        ids[i] = std::this_thread::get_id();
        ++runs[i];
    };

    team.Run(2, record);
    const auto first = ids;
    auto fail = [&](size_t i) {
        record(i);
        if (i == 0)
            throw FractalSharkSeriousException("worker failure");
    };
    ASSERT_THROWS(team.Run(3, fail), FractalSharkSeriousException);
    ASSERT_TRUE(ids[0] == first[0] && ids[1] == first[1]);
    const auto grown = ids;

    // Only the requested prefix runs, even after a failed larger batch.
    team.Run(1, record);
    team.Run(3, record);
    ASSERT_TRUE(ids == grown);
    ASSERT_EQ(runs[0], 4u);
    ASSERT_EQ(runs[1], 3u);
    ASSERT_EQ(runs[2], 2u);
}

TEST(FractalSharkLib_ItersMemoryContainerStores32BitValues)
{
    ItersMemoryContainer iters(IterTypeEnum::Bits32, 3, 2, 2);

    ASSERT_EQ(iters.m_OutputWidth, size_t{3});
    ASSERT_EQ(iters.m_OutputHeight, size_t{2});
    ASSERT_EQ(iters.m_Width, size_t{6});
    ASSERT_EQ(iters.m_Height, size_t{4});

    uint64_t expectedSum = 0;
    for (size_t y = 0; y < iters.m_Height; ++y) {
        for (size_t x = 0; x < iters.m_Width; ++x) {
            const uint32_t value = static_cast<uint32_t>(y * iters.m_Width + x + 1);
            iters.SetItersArrayValSlow(x, y, value);
            expectedSum += value;
        }
    }

    ASSERT_EQ(iters.GetItersArrayValSlow(5, 3), IterTypeFull{24});

    ReductionResults results;
    iters.GetReductionResults(results);
    ASSERT_EQ(results.Min, uint64_t{1});
    ASSERT_EQ(results.Max, uint64_t{24});
    ASSERT_EQ(results.Sum, expectedSum);
}

TEST(FractalSharkLib_ItersMemoryContainerStores64BitValues)
{
    ItersMemoryContainer iters(IterTypeEnum::Bits64, 2, 1, 1);
    iters.SetItersArrayValSlow(0, 0, uint64_t{1} << 40);
    iters.SetItersArrayValSlow(1, 0, uint64_t{1} << 41);

    ReductionResults results;
    iters.GetReductionResults(results);
    ASSERT_EQ(results.Min, uint64_t{1} << 40);
    ASSERT_EQ(results.Max, uint64_t{1} << 41);
    ASSERT_EQ(results.Sum, (uint64_t{1} << 40) + (uint64_t{1} << 41));
}

TEST(FractalSharkLib_PaletteFitRanksAndMapping)
{
    for (const auto type : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        // 120 active samples at 2x AA. 100 escape and 20 reach the limit.
        // Padding, if included, would move both ranks.
        ItersMemoryContainer iters(type, 5, 6, 2);
        const uint64_t base = type == IterTypeEnum::Bits32 ? 0 : uint64_t{1} << 40;
        const auto limit = base + 200;
        for (size_t i = 0; i < 120; ++i)
            iters.SetItersArrayValSlow(i % 10, i / 10, i < 100 ? base + i : limit);
        FractalPalette palette;
        palette.Fit(iters, limit);
        const auto mapping = palette.GetMapping();
        ASSERT_EQ(mapping.Low, base + 1);
        ASSERT_EQ(mapping.High, base + 98);
        ASSERT_EQ(mapping.Index(base, 98, 0, INT64_MAX), 0u);
        ASSERT_EQ(mapping.Index(base + 40, 98, 0, INT64_MAX), 39u);
        ASSERT_EQ(mapping.Index(base + 99, 98, 0, INT64_MAX), 69u);
        palette.UsePaletteType(FractalPaletteType::Opal);
        palette.RotatePalette(5, 1000);
        ASSERT_EQ(palette.GetMapping().Index(base + 98, 98, 0, INT64_MAX), 74u);
        palette.ResetPaletteRotation();
        // Neither an empty nor a constant selection destroys a usable fit.
        palette.Fit(iters, base);
        palette.Fit(iters, base + 1);
        ASSERT_EQ(palette.GetMapping().Low, base + 1);
        palette.ClearFit();
        ASSERT_FALSE(palette.GetMapping().Fitted());
    }
    // The intermediate product exceeds 64 bits. The exact quotient is
    // 65535/2 rounded down, since the span is an even number.
    const PaletteMapping wide{0, 1, INT64_MAX};
    ASSERT_EQ(wide.Index(uint64_t{1} << 62, 65536, 0, INT64_MAX), 32767u);
}

TEST(FractalSharkLib_PaletteInitializationAndStateTransitions)
{
    FractalPalette palette;

    ASSERT_EQ(palette.GetPaletteDepth(), FractalPalette::DefaultPaletteDepth);
    ASSERT_TRUE(palette.GetCurrentPalInterleaved() != nullptr);
    ASSERT_TRUE(palette.GetCurrentNumColors() > 0);
    ASSERT_EQ(palette.GetCurrentNumColors(), 7u << FractalPalette::DefaultPaletteDepth);
    ASSERT_TRUE(palette.GetPaletteGeneration() > 0);

    palette.UsePaletteType(FractalPaletteType::Patriotic);
    ASSERT_EQ(static_cast<int>(palette.GetPaletteType()),
              static_cast<int>(FractalPaletteType::Patriotic));
    palette.UsePalette(20);
    ASSERT_EQ(palette.GetPaletteDepth(), uint32_t{20});
    palette.UsePalette(999);
    ASSERT_EQ(palette.GetPaletteDepthIndex(), 0);

    palette.SetPaletteAuxDepth(0);
    palette.UseNextPaletteAuxDepth(-1);
    ASSERT_EQ(palette.GetAuxDepth(), 16);
    palette.UseNextPaletteAuxDepth(1);
    ASSERT_EQ(palette.GetAuxDepth(), 0);

    palette.ResetPaletteRotation();
    palette.RotatePalette(3, 10);
    ASSERT_EQ(palette.GetPaletteRotation(), IterTypeFull{3});
    palette.RotatePalette(7, 10);
    ASSERT_EQ(palette.GetPaletteRotation(), IterTypeFull{0});
}

TEST(FractalSharkLib_CustomPaletteLoadsRgb8MapsTransactionally)
{
    const std::filesystem::path suppliedPalettePath = FindTestMap();
    ASSERT_FALSE(suppliedPalettePath.empty());

    const std::filesystem::path palettePath =
        std::filesystem::temp_directory_path() / "fractalshark-custom-palette-test.map";
    std::error_code error;
    std::filesystem::remove(palettePath, error);
    ASSERT_FALSE(static_cast<bool>(error));

    FractalPalette palette;
    const uint64_t generationBeforeLoad = palette.GetPaletteGeneration();
    palette.LoadCustomPalette(suppliedPalettePath);

    ASSERT_TRUE(palette.HasCustomPalette());
    ASSERT_TRUE(palette.GetPaletteGeneration() > generationBeforeLoad);

    palette.UsePaletteType(FractalPaletteType::Custom);
    for (auto depth : FractalPalette::PaletteDepths) {
        palette.UsePalette(static_cast<int>(depth));
        ASSERT_EQ(palette.GetHostColors().size(), size_t{1} << depth);
        ASSERT_EQ(palette.GetCurrentNumColors(), 1u << depth);
    }
    palette.UsePalette(FractalPalette::DefaultPaletteDepth);
    const auto &eightBitPalette = palette.GetHostColors();
    ASSERT_EQ(eightBitPalette.size(), size_t{256});
    ASSERT_EQ(eightBitPalette[0].r, uint16_t{65535});
    ASSERT_EQ(eightBitPalette[0].g, uint16_t{16962});
    ASSERT_EQ(eightBitPalette[0].b, uint16_t{15163});
    ASSERT_EQ(eightBitPalette[127].r, uint16_t{0});
    ASSERT_EQ(eightBitPalette[127].g, uint16_t{47802});
    ASSERT_EQ(eightBitPalette[127].b, uint16_t{50886});
    ASSERT_EQ(eightBitPalette[255].r, uint16_t{65535});
    ASSERT_EQ(eightBitPalette[255].g, uint16_t{17733});
    ASSERT_EQ(eightBitPalette[255].b, uint16_t{14649});

    palette.UsePaletteType(FractalPaletteType::Custom);
    palette.UsePalette(static_cast<int>(FractalPalette::DefaultPaletteDepth));
    ASSERT_EQ(palette.GetCurrentNumColors(), uint32_t{256});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[0].r, uint16_t{65535});

    {
        std::ofstream output(palettePath);
        ASSERT_TRUE(static_cast<bool>(output));
        output << "# comment\n";
        output << "\n";
        output << "  // another comment\n";
        output << "-1 256 42 ignored trailing components\n";
        output << "+1 2 3\n";
    }

    const uint64_t generationBeforeReplacement = palette.GetPaletteGeneration();
    palette.LoadCustomPalette(palettePath);
    ASSERT_EQ(palette.GetPaletteGeneration(), generationBeforeReplacement + 1);
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[0].r, uint16_t{0});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[0].g, uint16_t{65535});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[0].b, uint16_t{10794});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[128].r, uint16_t{257});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[128].g, uint16_t{514});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[128].b, uint16_t{771});

    {
        std::ofstream output(palettePath, std::ios::trunc);
        ASSERT_TRUE(static_cast<bool>(output));
        output << "1 2\n";
    }

    ASSERT_THROWS(palette.LoadCustomPalette(palettePath), FractalSharkSeriousException);
    ASSERT_TRUE(palette.HasCustomPalette());
    ASSERT_EQ(palette.GetPaletteGeneration(), generationBeforeReplacement + 1);
    ASSERT_EQ(palette.GetCurrentNumColors(), uint32_t{256});
    ASSERT_EQ(palette.GetCurrentPalInterleaved()[0].r, uint16_t{0});

    std::filesystem::remove(palettePath, error);
    ASSERT_FALSE(static_cast<bool>(error));
}

TEST(FractalSharkLib_AutoRendererTransitions)
{
    // Compare at the exact production thresholds without rounding through a viewport.
    MPIRPrecision precision{256};
    const auto edge = [](double cutoff, bool gpu, RenderAlgorithmEnum below, RenderAlgorithmEnum at) {
        const HighPrecision zoom{cutoff};
        ASSERT_TRUE(Fractal::ResolveAutoRenderAlgorithm(zoom - HighPrecision{1}, gpu) == below);
        ASSERT_TRUE(Fractal::ResolveAutoRenderAlgorithm(zoom, gpu) == at);
        ASSERT_TRUE(Fractal::ResolveAutoRenderAlgorithm(zoom + HighPrecision{1}, gpu) == at);
    };
    edge(1e4, true, RenderAlgorithmEnum::Gpu1x32, RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO);
    edge(1e9,
         true,
         RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO,
         RenderAlgorithmEnum::Gpu1x32PerturbedLAv3);
    edge(1e34,
         true,
         RenderAlgorithmEnum::Gpu1x32PerturbedLAv3,
         RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    edge(1e9, false, RenderAlgorithmEnum::Cpu64, RenderAlgorithmEnum::Cpu64PerturbedBLA);
    edge(1e34,
         false,
         RenderAlgorithmEnum::Cpu64PerturbedBLA,
         RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
    constexpr RenderAlgorithmCompileTime<RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO> po{};
    ASSERT_FALSE(RequiresLATable(po.Algorithm, po.LAv2));
}

TEST(FractalSharkLib_RenderAlgorithmMetadataIsIndexedAndPartitioned)
{
    const size_t maxAlgorithm = static_cast<size_t>(RenderAlgorithmEnum::MAX);
    const size_t firstGpu = static_cast<size_t>(RenderAlgorithmEnum::Gpu1x32);
    const size_t autoAlgorithm = static_cast<size_t>(RenderAlgorithmEnum::AUTO);

    for (size_t i = 0; i < maxAlgorithm; ++i) {
        const auto &algorithm = RenderAlgorithms[i];
        ASSERT_EQ(static_cast<size_t>(algorithm.Algorithm), i);
        ASSERT_TRUE(algorithm.AlgorithmStr != nullptr);
        ASSERT_TRUE(algorithm.AlgorithmStr[0] != '\0');
        for (size_t j = 0; j < i; ++j) {
            ASSERT_TRUE(std::string{algorithm.AlgorithmStr} != RenderAlgorithms[j].AlgorithmStr);
        }

        if (i < firstGpu) {
            ASSERT_EQ(static_cast<int>(algorithm.Gpu), static_cast<int>(RequiresGpu::No));
        } else if (i < autoAlgorithm) {
            ASSERT_EQ(static_cast<int>(algorithm.Gpu), static_cast<int>(RequiresGpu::Yes));
        }
    }

    ASSERT_EQ(static_cast<size_t>(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64).Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::Cpu64));
    ASSERT_EQ(static_cast<size_t>(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO).Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::AUTO));
}

TEST(FractalSharkLib_FileHelpersHandleExtensionsAndOrbitDiscovery)
{
    ASSERT_EQ(FractalShark::AppendExtensionIfMissing("image", ".png"), "image.png");
    ASSERT_EQ(FractalShark::AppendExtensionIfMissing("folder.v1/image", ".png"), "folder.v1/image.png");
    ASSERT_EQ(FractalShark::AppendExtensionIfMissing("image.jpg", ".png"), "image.jpg");
    ASSERT_TRUE(FractalShark::AppendExtensionIfMissing(std::wstring{L"image"}, L".png") ==
                std::wstring{L"image.png"});

    const auto directory = std::filesystem::temp_directory_path() / "fractalshark-file-helper-test";
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory, error);
    ASSERT_FALSE(static_cast<bool>(error));

    std::ofstream(directory / "B.IM").put('\n');
    std::ofstream(directory / "a.im").put('\n');
    std::ofstream(directory / "ignored.txt").put('\n');
    std::filesystem::create_directories(directory / "nested.im", error);
    ASSERT_FALSE(static_cast<bool>(error));

    const auto files = FractalShark::FindReferenceOrbitFiles(directory, 1);
    ASSERT_EQ(files.size(), size_t{1});
    ASSERT_EQ(files.front().filename().string(), "a.im");

    std::filesystem::remove_all(directory, error);
}

TEST(FractalSharkLib_RecommendedSettingsAndOrbitParametersPreserveContracts)
{
    HighPrecision orbitX{0};
    HighPrecision orbitY{0};
    HighPrecision zoom{1};
    const RenderAlgorithm cpu64 = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);

    RecommendedSettings settings(
        256, orbitX, orbitY, zoom, cpu64, Fractal::GetMaxIterations<uint32_t>());
    ASSERT_EQ(static_cast<int>(settings.GetIterType()), static_cast<int>(IterTypeEnum::Bits32));
    ASSERT_EQ(static_cast<size_t>(settings.GetRenderAlgorithm().Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::Cpu64));
    ASSERT_EQ(settings.GetNumIterations(), Fractal::GetMaxIterations<uint32_t>());

    settings.OverrideIterType(IterTypeEnum::Bits64);
    ASSERT_EQ(static_cast<int>(settings.GetIterType()), static_cast<int>(IterTypeEnum::Bits64));

    RecommendedSettings empty;
    ASSERT_THROWS(empty.GetPointZoomBBConverter(), FractalSharkSeriousException);
    // Loading copies the decoded metadata to the caller before selecting the renderer.
    const RecommendedSettings copied{settings};
    empty = copied;
    ASSERT_EQ(copied.GetPrecisionInBits(), uint64_t{256});
    ASSERT_EQ(empty.GetPrecisionInBits(), uint64_t{256});
    ASSERT_TRUE(empty.GetIterType() == IterTypeEnum::Bits64);

    RefOrbitParameterPack parameters;
    parameters.iterationLimit = std::numeric_limits<uint64_t>::max();
    ASSERT_EQ(parameters.GetSaturatedIterationCount<uint32_t>(), uint32_t{UINT32_MAX - 1});
    ASSERT_EQ(parameters.GetSaturatedIterationCount<uint64_t>(), uint64_t{UINT64_MAX - 1});
    parameters.iterationLimit = 37;
    ASSERT_EQ(parameters.GetSaturatedIterationCount<uint32_t>(), uint32_t{37});
}

TEST(FractalSharkLib_DisabledGpuModeAvoidsRuntimeInitialization)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);

    ASSERT_EQ(static_cast<int>(fractal.GetGpuMode()), static_cast<int>(GpuMode::Disabled));
    ASSERT_TRUE(fractal.GpuBypassed());
    ASSERT_EQ(static_cast<size_t>(fractal.GetRenderAlgorithm().Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::Cpu64));

    const auto gpuAlgorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32);
    ASSERT_FALSE(fractal.SetRenderAlgorithm(gpuAlgorithm));
    ASSERT_EQ(static_cast<size_t>(fractal.GetRenderAlgorithm().Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::Cpu64));

    const auto cpuAlgorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::CpuHDR32);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(cpuAlgorithm));
    ASSERT_EQ(static_cast<size_t>(fractal.GetRenderAlgorithm().Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::CpuHDR32));
}

TEST(FractalSharkLib_FeatureSummaryTracksCandidatesAndScreenCoordinates)
{
    FeatureSummary summary(
        HighPrecision{-1}, HighPrecision{-1}, HighPrecision{0.5}, FeatureFinderMode::Direct);
    summary.SetCandidate(HighPrecision{-0.75},
                         HighPrecision{0.1},
                         7,
                         HDRFloat<double>{0.001},
                         HighPrecision{0.25},
                         -3,
                         256);
    ASSERT_TRUE(summary.HasCandidate());
    ASSERT_EQ(summary.GetCandidate()->period, IterTypeFull{7});
    ASSERT_EQ(summary.GetCandidate()->mpfPrecBits, mp_bitcnt_t{256});

    summary.SetFound(
        HighPrecision{1}, HighPrecision{1}, 11, HDRFloat<double>{0.0001}, HighPrecision{0.25});
    summary.SetNumIterationsAtFind(123);
    summary.SetRefined();
    ASSERT_TRUE(summary.IsRefined());
    ASSERT_EQ(summary.GetPeriod(), IterTypeFull{11});
    ASSERT_EQ(summary.GetNumIterationsAtFind(), IterTypeFull{123});
    ASSERT_NEAR(summary.GetResidual2().toDouble(), 0.0001, 1e-15);

    PointZoomBBConverter view(
        HighPrecision{0}, HighPrecision{0}, HighPrecision{1}, PointZoomBBConverter::TestMode::Enabled);
    ASSERT_TRUE(summary.ComputeZoomFactor(view) >= view.GetZoomFactor());

    const auto line = summary.ComputeScreenCoordinates(view, 32, 32);
    ASSERT_TRUE(line.Start.X >= 0 && line.Start.X < 32);
    ASSERT_TRUE(line.End.X >= 0 && line.End.X < 32);
    ASSERT_TRUE(line.Start.Y >= 0 && line.Start.Y < 32);
    ASSERT_TRUE(line.End.Y >= 0 && line.End.Y < 32);

    summary.ClearCandidate();
    ASSERT_FALSE(summary.HasCandidate());
}

TEST(FractalSharkLib_OverlayProjectionClipsUsingExplicitViewport)
{
    const PointZoomBBConverter view(HighPrecision{-1},
                                    HighPrecision{-1},
                                    HighPrecision{1},
                                    HighPrecision{1},
                                    PointZoomBBConverter::TestMode::Enabled);
    FeatureSummary feature(HighPrecision{-2}, HighPrecision{0}, HighPrecision{1}, FeatureFinderMode::LA);
    feature.SetFound(HighPrecision{2}, HighPrecision{0}, 2, HDRFloat<double>{0}, HighPrecision{1});
    const auto line = feature.ComputeScreenCoordinates(view, 32, 16);
    ASSERT_EQ(line.Start.X, 0);
    ASSERT_EQ(line.End.X, 31);
    ASSERT_EQ(line.Start.Y, 7);
    ASSERT_EQ(line.End.Y, 7);

    const auto resized = feature.ComputeScreenCoordinates(view, 64, 32);
    ASSERT_EQ(resized.End.X, 63);
    ASSERT_EQ(resized.End.Y, 15);
    ASSERT_TRUE(feature.ComputeScreenCoordinates(view, 0, 16) == FractalShark::RenderOverlayLine{});
    ASSERT_TRUE(feature.ComputeScreenCoordinates(view, 32, 0) == FractalShark::RenderOverlayLine{});

    // A rejected segment can have arbitrarily large endpoints. Clamp before integer conversion.
    FeatureSummary offscreen(
        HighPrecision{"1e1000"}, HighPrecision{0}, HighPrecision{1}, FeatureFinderMode::LA);
    const auto rejected = offscreen.ComputeScreenCoordinates(view, 32, 16);
    ASSERT_EQ(rejected.Start.X, 31);
    ASSERT_EQ(rejected.End.X, 31);
    feature.SetFound(HighPrecision{0}, HighPrecision{1}, 2, HDRFloat<double>{0}, HighPrecision{1});
    ASSERT_EQ(feature.ComputeScreenCoordinates(view, 32, 16).End.Y, 15);
    // The previous result is an owned value, unaffected by subsequent refinement.
    ASSERT_EQ(line.End.X, 31);
    ASSERT_EQ(line.End.Y, 7);
}

TEST(MenuPolicy_AutomaticAndOrderedWork)
{
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(32);

    // Hold the queue until all relative edits have arrived. No sleeps or
    // assumptions about worker speed are needed to check the frame count.
    std::promise<void> release;
    auto ready = release.get_future().share();
    pool.EnqueueMutation("hold", [ready](Fractal &) { ready.wait(); });
    for (int step = 0; step < 3; ++step)
        pool.EnqueueAutomaticSetting(
            "raise limit", [](Fractal &f) { f.SetNumIterations<uint32_t>(f.GetNumIterationsRT() + 1); });
    release.set_value();
    pool.Drain();
    RenderFrame first{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, first));
    ASSERT_TRUE(first.ColorData && first.ViewState && first.ViewState->NumIterations == 35);
    RenderFrame extra{};
    ASSERT_FALSE(RenderOverlayTestAccess::PopFrame(pool, 1, extra));

    // An explicit calculation consumes the pending edit. An overlay must
    // follow it without superseding it or producing a second image.
    std::promise<void> proceed;
    auto gate = proceed.get_future().share();
    pool.EnqueueMutation("hold", [gate](Fractal &) { gate.wait(); });
    pool.EnqueueAutomaticSetting("lower limit", [](Fractal &f) { f.SetNumIterations<uint32_t>(30); });
    fractal.EnqueueRender("calculate");
    pool.EnqueueOverlay(
        "clear markers", OverlayChange::ClearFeatures, [](Fractal &f) { f.ClearAllFoundFeatures(); });
    proceed.set_value();
    pool.Drain();
    RenderFrame calculated{}, overlay{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, calculated));
    ASSERT_TRUE(calculated.ColorData && calculated.ViewState &&
                calculated.ViewState->NumIterations == 30);
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 2, overlay));
    ASSERT_TRUE(overlay.ReplaceOverlay && !overlay.ColorData && !overlay.Overlay.HasFeatures());
    ASSERT_FALSE(RenderOverlayTestAccess::PopFrame(pool, 3, extra));
}

TEST(FractalSharkLib_CancelledSearchPreservesDisplayedFeatureUntilClear)
{
    AbortMonitor abort{false};
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(128);
    const PointZoomBBConverter view{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{8}, PointZoomBBConverter::TestMode::Enabled};
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.GetRenderPool()->Drain();
    fractal.CalcFractal(true);
    auto &pool = *fractal.GetRenderPool();
    const auto *counts = fractal.GetCurIters().GetIters<uint32_t>();
    pool.EnqueueOverlay("initial feature",
                        OverlayChange::Search,
                        [](Fractal &f) { f.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA); })
        .Wait();
    RenderFrame original{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, original));
    ASSERT_TRUE(original.ReplaceOverlay && !original.ColorData);
    ASSERT_EQ(original.Overlay.FeatureLines.size(), size_t{1});

    // A cancelled scan still consumes its queue slot. It must neither erase
    // the old overlay nor reset the abort latch to redraw a stale result.
    pool.EnqueueOverlay("cancel scan",
                        OverlayChange::Search,
                        [&](Fractal &f) {
                            abort.SetStopCalculating(true);
                            f.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LAScan);
                        })
        .Wait();
    ASSERT_TRUE(fractal.GetStopCalculating());
    ASSERT_EQ(fractal.CaptureRenderOverlay(view, 32, 32, 128).FeatureLines.size(), size_t{1});
    RenderFrame cancelled{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), 1, cancelled));
    ASSERT_FALSE(cancelled.ColorData || cancelled.ReplaceOverlay);
    pool.EnqueueOverlay(
            "clear references",
            OverlayChange::References,
            [](Fractal &f) { f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All); })
        .Wait();
    RenderFrame references{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 2, references));
    ASSERT_TRUE(references.ReplaceOverlay && references.Overlay.ReferencePoints.empty());
    ASSERT_TRUE(references.Overlay.FeatureLines == original.Overlay.FeatureLines);

    pool.EnqueueOverlay("clear features",
                        OverlayChange::ClearFeatures,
                        [](Fractal &f) { f.ClearAllFoundFeatures(); })
        .Wait();
    RenderFrame cleared{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 3, cleared));
    ASSERT_TRUE(cleared.ReplaceOverlay && cleared.IsFinal && !cleared.ColorData);
    ASSERT_TRUE(cleared.Overlay.ReferencePoints == references.Overlay.ReferencePoints);
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    ASSERT_TRUE(cleared.Overlay.FeatureLines.empty());
    ASSERT_TRUE(cleared.Overlay.FeatureCenters.empty());
    ASSERT_EQ(original.Overlay.FeatureLines.size(), size_t{1});
}

namespace {
// Trigger the same global stop as Ctrl+Alt on a successful Phase A result.
// The message is emitted synchronously on the worker before runOne returns.
// Using that boundary avoids a timer race or a hook in the production loop.
class CancelOnCandidate final : public std::stringbuf {
public:
    explicit CancelOnCandidate(AbortMonitor &abort) : m_Abort{abort}, m_Previous{std::cerr.rdbuf(this)}
    {
    }
    ~CancelOnCandidate() override { std::cerr.rdbuf(m_Previous); }
    CancelOnCandidate(const CancelOnCandidate &) = delete;
    CancelOnCandidate &operator=(const CancelOnCandidate &) = delete;

    // Only the command executing the scan arms this observer. The queue
    // and completion messages can also reach the stream from other threads.
    void
    BeginScan()
    {
        m_Candidates = 0;
        m_Armed = true;
    }

    size_t
    EndScan()
    {
        m_Armed = false;
        return m_Candidates;
    }

private:
    std::streamsize
    xsputn(const char *s, std::streamsize n) override
    {
        const std::string_view message{s, static_cast<size_t>(n)};
        if (message.starts_with("Periodic point:") && m_Armed) {
            ++m_Candidates;
            m_Abort.SetStopCalculating(true);
        }
        return std::stringbuf::xsputn(s, n);
    }

    AbortMonitor &m_Abort;
    std::streambuf *m_Previous;
    std::atomic<bool> m_Armed{false};
    size_t m_Candidates{};
};
} // namespace

TEST(FractalSharkLib_ActiveScanCancellationDoesNotPublishPartialCandidates)
{
    AbortMonitor abort{false};
    // Redirect once while no render thread exists. Enqueue and completion
    // may log concurrently with the worker, even across a job's Wait().
    // Destruction order joins the entire pool before restoring the stream.
    CancelOnCandidate watch{abort};
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    fractal.SetNumIterations<uint32_t>(128);
    const PointZoomBBConverter view{
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{8}, PointZoomBBConverter::TestMode::Enabled};
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.CalcFractal(true);
    fractal
        .EnqueueCommand(
            "seed feature",
            [](Fractal &f) { f.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA); },
            false)
        .Wait();
    uint64_t sequence = 0;
    RenderFrame first{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence++, first));
    ASSERT_EQ(first.Overlay.FeatureLines.size(), size_t{1});
    const auto candidate = first.Overlay.FeatureLines;
    for (auto mode :
         {FeatureFinderMode::DirectScan, FeatureFinderMode::PTScan, FeatureFinderMode::LAScan}) {
        abort.ResetStopCalculating();
        size_t observed{};
        fractal
            .EnqueueCommand(
                "interrupt active scan",
                [&](Fractal &f) {
                    watch.BeginScan();
                    f.TryFindPeriodicPoint(16, 16, mode);
                    observed = watch.EndScan();
                },
                false,
                RenderPresentationMode::Immediate,
                0,
                false)
            .Wait();
        ASSERT_EQ(observed, size_t{1});
        ASSERT_TRUE(abort.GetStopCalculating());
        RenderFrame cancelled{};
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence++, cancelled));
        ASSERT_TRUE(cancelled.IsFinal && !cancelled.ColorData);
        const auto kept = fractal.CaptureRenderOverlay(view, 32, 32, 128);
        ASSERT_TRUE(kept.FeatureLines == candidate && kept.FeatureCenters.empty());
    }
    // A subsequent uncancelled command can replace the original selection.
    abort.ResetStopCalculating();
    fractal
        .EnqueueCommand(
            "complete scan",
            [](Fractal &f) { f.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LAScan); },
            false)
        .Wait();
    RenderFrame full{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence, full));
    ASSERT_TRUE(full.IsFinal && full.ColorData && full.Overlay.FeatureLines.empty());
    ASSERT_TRUE(full.Overlay.FeatureCenters.size() > 1);
    ASSERT_TRUE(first.Overlay.FeatureLines == candidate);
}

TEST(FractalSharkLib_OverlayFramesSurviveSearchClearScanAndResize)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(128);
    const PointZoomBBConverter view(
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{8}, PointZoomBBConverter::TestMode::Enabled);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    ASSERT_TRUE(fractal.CaptureRenderOverlay(view, 32, 32, 128).FeatureLines.empty());
    fractal.CalcFractal(true);
    fractal
        .EnqueueCommand(
            "find overlay fixture",
            [](Fractal &value) { value.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA); },
            false)
        .Wait();

    RenderFrame displayed{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), 0, displayed));
    ASSERT_EQ(displayed.Overlay.FeatureLines.size(), size_t{1});
    ASSERT_TRUE(displayed.Overlay.FeatureCenters.empty());
    ASSERT_FALSE(displayed.Overlay.ReferencePoints.empty());
    const auto retained = displayed.Overlay;

    // Stop each worker after destruction of the old summaries. Reading the cached
    // overlay at this barrier reproduces the original overlap without timing sleeps.
    constexpr uint64_t repeatedSearches = 8;
    for (uint64_t sequenceNumber = 1; sequenceNumber <= repeatedSearches; ++sequenceNumber) {
        std::promise<void> cleared;
        auto clearedFuture = cleared.get_future();
        std::promise<void> repaintRead;
        auto repaintFuture = repaintRead.get_future();
        auto job = fractal.EnqueueCommand(
            "replace overlay fixture",
            [&](Fractal &value) {
                value.ClearAllFoundFeatures();
                cleared.set_value();
                repaintFuture.wait();
                value.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA);
            },
            false);
        clearedFuture.wait();
        const bool cachedOverlayUnchanged = displayed.Overlay == retained;
        repaintRead.set_value();
        job.Wait();
        ASSERT_TRUE(cachedOverlayUnchanged);
        RenderFrame next{};
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), sequenceNumber, next));
        ASSERT_EQ(next.Overlay.FeatureLines.size(), size_t{1});
        ASSERT_EQ(next.OutputWidth, size_t{32});
        ASSERT_TRUE(displayed.Overlay == retained);
    }

    fractal
        .EnqueueCommand(
            "scan overlay fixture",
            [](Fractal &value) { value.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LAScan); },
            false)
        .Wait();
    RenderFrame scan{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), repeatedSearches + 1, scan));
    ASSERT_TRUE(scan.Overlay.FeatureLines.empty());
    ASSERT_TRUE(scan.Overlay.FeatureCenters.size() > 1);

    fractal
        .EnqueueCommand(
            "clear and resize overlay fixture",
            [](Fractal &value) {
                value.ClearAllFoundFeatures();
                value.ResetDimensions(48, 24, 1);
            },
            false)
        .Wait();
    RenderFrame cleared{};
    ASSERT_TRUE(
        RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), repeatedSearches + 2, cleared));
    ASSERT_EQ(cleared.OutputWidth, size_t{48});
    ASSERT_EQ(cleared.OutputHeight, size_t{24});
    ASSERT_TRUE(cleared.Overlay.FeatureLines.empty());
    ASSERT_TRUE(cleared.Overlay.FeatureCenters.empty());
    ASSERT_TRUE(displayed.Overlay == retained);
    ASSERT_TRUE(fractal.CaptureRenderOverlay(view, 0, 24, 128) == FractalShark::RenderOverlaySnapshot{});

    fractal
        .EnqueueCommand(
            "create overlay",
            [](Fractal &value) { value.TryFindPeriodicPoint(24, 12, FeatureFinderMode::LA); },
            false)
        .Wait();
    RenderFrame annotated{};
    ASSERT_TRUE(
        RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), repeatedSearches + 3, annotated));
    ASSERT_EQ(annotated.Overlay.FeatureLines.size(), size_t{1});
    // A later settings edit can remove the live summaries. Recolor the
    // existing image with its original annotations, including reference points.
    fractal
        .EnqueueMutation("retire summaries",
                         [](Fractal &value) {
                             value.ClearAllFoundFeatures();
                             value.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                         })
        .Wait();
    fractal
        .EnqueuePaletteRecolor("recolor overlay fixture",
                               [](Fractal &value) { value.UseNextPaletteDepth(); })
        .Wait();
    RenderFrame recolored{};
    ASSERT_TRUE(
        RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), repeatedSearches + 4, recolored));
    ASSERT_TRUE(recolored.Overlay == annotated.Overlay);
    ASSERT_EQ(recolored.OutputWidth, size_t{48});
    fractal.GetRenderPool()->Drain();
}

TEST(FeatureAutoZoom_CeilingsAndSmoothTiming)
{
    for (const auto &choice : FractalShark::FeatureAutoZoomChoices) {
        if (choice.Speed == FractalShark::FeatureAutoZoomSpeed::Max)
            continue;
        const int fps = static_cast<int>(choice.Speed);
        const auto minimum = std::chrono::ceil<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>{1.0 / fps});
        FractalShark::FeatureAutoZoomPlayback playback(choice.Speed, std::chrono::milliseconds{1});
        ASSERT_TRUE(playback.NextInterval(3, 20) == minimum);
        ASSERT_TRUE(playback.NextInterval(3, 19) == minimum);
        // Alternating fast/slow arrivals do not modulate playback.
        ASSERT_TRUE(playback.NextInterval(0, 18) == minimum);
        ASSERT_TRUE(playback.NextInterval(3, 17) == minimum);
        ASSERT_TRUE(playback.NextInterval(1, 16) == minimum);
        const auto slower = playback.NextInterval(0, 15);
        ASSERT_TRUE(slower == minimum + minimum / 20);
        ASSERT_TRUE(playback.NextInterval(3, 14) == slower);
        ASSERT_TRUE(playback.NextInterval(3, 13) == minimum);
    }

    FractalShark::FeatureAutoZoomPlayback fast(FractalShark::FeatureAutoZoomSpeed::Max,
                                               std::chrono::milliseconds{4});
    ASSERT_TRUE(fast.NextInterval(3, 10) == std::chrono::milliseconds{4});
    const auto accelerated = fast.NextInterval(3, 9);
    ASSERT_TRUE(accelerated < std::chrono::milliseconds{4});
    // A ready tail drains naturally, even though the reserve falls to zero.
    for (size_t count : {3, 2, 1, 0})
        ASSERT_TRUE(fast.NextInterval(count, count) == accelerated);
}

TEST(FeatureAutoZoom_ProtectsFullReserveAtEverySpeed)
{
    // Start below every ceiling so all six choices can move in either direction.
    constexpr std::chrono::steady_clock::duration initial = std::chrono::milliseconds{250};
    constexpr auto slowest = std::chrono::milliseconds{500};
    for (const auto &choice : FractalShark::FeatureAutoZoomChoices) {
        FractalShark::FeatureAutoZoomPlayback playback(choice.Speed, initial);
        // Even two ready images mean pressure. A single observation in
        // either direction must not undo the previous speed adjustment.
        ASSERT_TRUE(playback.NextInterval(2, 100) == initial);
        const auto slower = initial + initial / 20;
        ASSERT_TRUE(playback.NextInterval(2, 99) == slower);
        ASSERT_TRUE(playback.NextInterval(3, 98) == slower);
        auto interval = playback.NextInterval(3, 97);
        ASSERT_TRUE(interval == slower - slower / 20);

        // Sustained starvation reaches the common 2 FPS target and holds
        // there. Once rendering catches up, accelerate smoothly again.
        for (size_t remaining = 96; remaining > 64; --remaining) {
            const auto next = playback.NextInterval(0, remaining);
            ASSERT_TRUE(next >= interval && next <= interval + interval / 20 && next <= slowest);
            interval = next;
        }
        ASSERT_TRUE(interval == slowest);
        ASSERT_TRUE(playback.NextInterval(3, 64) == slowest);
        ASSERT_TRUE(playback.NextInterval(3, 63) == slowest - slowest / 20);
        for (size_t remaining = 62; remaining > 3; --remaining)
            interval = playback.NextInterval(3, remaining);
        ASSERT_TRUE(interval < initial);
    }
}

TEST(FeatureAutoZoom_TracksTenFpsRenderer)
{
    // Model a steady 10 FPS producer after four frames of pre-roll.
    // Render completions continue on their own clock between presentations.
    constexpr auto renderTime = std::chrono::milliseconds{100};
    constexpr size_t presentations = 100;
    FractalShark::FeatureAutoZoomPlayback playback(FractalShark::FeatureAutoZoomSpeed::Fps30,
                                                   renderTime);
    size_t ready = FractalShark::PacedAnimationBufferFrames;
    std::chrono::steady_clock::duration elapsed{};
    auto nextCompletion = renderTime;
    for (size_t i = 0; i < presentations; ++i) {
        ASSERT_TRUE(ready > 0);
        --ready;
        elapsed +=
            playback.NextInterval(ready, presentations - i + FractalShark::PacedAnimationBufferFrames);
        while (nextCompletion <= elapsed) {
            ready = std::min(ready + 1, FractalShark::PacedAnimationBufferFrames);
            nextCompletion += renderTime;
        }
    }
    // The controller probes for faster rendering, but the average period
    // should stay within 5% of the producer's, without exhausting the queue.
    const auto expected = renderTime * static_cast<int>(presentations);
    ASSERT_TRUE(std::chrono::abs(elapsed - expected) <= expected / 20);

    // With no measured spacing (pre-roll timeout), Max starts at the
    // default cadence and can immediately probe above it once buffered.
    FractalShark::FeatureAutoZoomPlayback unmeasured(FractalShark::FeatureAutoZoomSpeed::Max,
                                                     std::chrono::steady_clock::duration::zero());
    const auto defaultInterval =
        std::chrono::ceil<std::chrono::steady_clock::duration>(std::chrono::duration<double>{1.0 / 30});
    ASSERT_TRUE(unmeasured.NextInterval(3, 10) == defaultInterval);
    ASSERT_TRUE(unmeasured.NextInterval(3, 9) < defaultInterval);
}

TEST(FeatureAutoZoom_DeadlinesAndShortSequences)
{
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    const auto group = pool.BeginPacedAnimation();
    const auto start = std::chrono::steady_clock::time_point{};
    const auto interval = std::chrono::milliseconds{7};
    constexpr size_t length = 3;
    for (size_t i = 0; i < length; ++i) {
        RenderFrame frame{};
        frame.SequenceNumber = i;
        frame.IsFinal = true;
        frame.PresentationMode = RenderPresentationMode::PacedAnimation;
        frame.PresentationGroup = group;
        frame.FeatureZoom =
            FractalShark::FeatureAutoZoomFrame{FractalShark::FeatureAutoZoomSpeed::Max, length - i - 1};
        frame.ReadyAt = start + interval * static_cast<int>(i);
        const auto now = frame.ReadyAt;
        RenderOverlayTestAccess::PushFrame(pool, std::move(frame));
        ASSERT_TRUE(RenderOverlayTestAccess::ReadyAt(pool, 0, now) == (i + 1 == length));
    }

    RenderFrame displayed{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, displayed));
    const auto first = start + interval * 2;
    RenderOverlayTestAccess::PresentAt(pool, displayed, first);
    ASSERT_FALSE(RenderOverlayTestAccess::ReadyAt(pool, 1, first + interval / 2));
    // A late swap cannot cause a burst of overdue frames.
    const auto late = first + interval * 5;
    ASSERT_TRUE(RenderOverlayTestAccess::ReadyAt(pool, 1, late));
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, displayed));
    RenderOverlayTestAccess::PresentAt(pool, displayed, late);
    ASSERT_FALSE(RenderOverlayTestAccess::ReadyAt(pool, 2, late + interval / 2));
    ASSERT_TRUE(RenderOverlayTestAccess::ReadyAt(pool, 2, late + interval));
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 2, displayed));
    RenderOverlayTestAccess::PresentAt(pool, displayed, late + interval);
    ASSERT_FALSE(pool.GetTimeUntilNextPresentation().has_value());
}

TEST(FeatureAutoZoom_SerializesOnlyLiveZoomWork)
{
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(128);
    auto &pool = *fractal.GetRenderPool();
    const auto group = pool.BeginPacedAnimation();
    const auto speed = FractalShark::FeatureAutoZoomSpeed::Fps24;
    pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Hidden);

    // Hold a real worker inside its command while checking admission. No
    // assertions before release, so a test failure cannot strand the worker.
    std::promise<void> entered, resume;
    auto release = resume.get_future();
    auto first = pool.EnqueueFeatureZoomStep(
        [&](Fractal &) {
            entered.set_value();
            release.wait();
        },
        group,
        {speed, 1});
    entered.get_future().wait();
    RenderWorkItem next{};
    next.Supersedable = false;
    next.PresentationMode = RenderPresentationMode::PacedAnimation;
    next.FeatureZoom = FractalShark::FeatureAutoZoomFrame{speed, 0};
    const bool secondZoom = RenderOverlayTestAccess::CanStart(pool, next);
    next.FeatureZoom.reset();
    next.WorkMode = RenderWorkMode::RecolorCurrentFrame;
    const bool palette = RenderOverlayTestAccess::CanStart(pool, next);
    next.PresentationMode = RenderPresentationMode::Immediate;
    // Both movie surfaces and batch PNGs use RenderToPng admission.
    next.WorkMode = RenderWorkMode::RenderToPng;
    const bool bulk = RenderOverlayTestAccess::CanStart(pool, next);
    auto last = pool.EnqueueFeatureZoomStep([](Fractal &) {}, group, {speed, 0});
    resume.set_value();
    first.Wait();
    last.Wait();
    pool.Drain();
    ASSERT_FALSE(secondZoom);
    ASSERT_TRUE(bulk);
    ASSERT_FALSE(palette);
    pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Visible);

    // The producer is done. The presenter must keep features hidden for
    // both buffered images, then reveal them without replacing the view.
    RenderFrame frame{};
    for (uint64_t sequence = 0; sequence < 4; ++sequence) {
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence, frame));
        if (sequence == 1 || sequence == 2) {
            ASSERT_TRUE(frame.IsFinal && frame.ColorData && frame.FeatureZoom);
            ASSERT_TRUE(frame.FeatureZoom->Speed == speed);
            ASSERT_EQ(frame.FeatureZoom->Remaining, 2 - sequence);
        } else {
            ASSERT_TRUE(frame.FeatureOverlayChange && !frame.ColorData);
        }
        RenderOverlayTestAccess::Present(pool, frame);
        ASSERT_TRUE(RenderOverlayTestAccess::FeaturesVisible(pool) == (sequence == 3));
    }
    ASSERT_TRUE(pool.GetLastPresentedView().has_value());
}

TEST(FeatureAutoZoom_CancellationRestoresFeatures)
{
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    const auto group = pool.BeginPacedAnimation();
    pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Hidden);
    pool.EnqueueFeatureZoomStep([](Fractal &) {}, group, {FractalShark::FeatureAutoZoomSpeed::Fps5, 1})
        .Wait();
    pool.CancelPacedAnimation(group);
    pool.QueueFeatureOverlay(FractalShark::FeatureOverlayVisibility::Visible);
    RenderFrame frame{};
    for (uint64_t sequence = 0; sequence < 3; ++sequence) {
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence, frame));
        ASSERT_TRUE(frame.IsFinal && !frame.ColorData);
        ASSERT_TRUE(frame.FeatureOverlayChange.has_value() == (sequence != 1));
        RenderOverlayTestAccess::Present(pool, frame);
        ASSERT_TRUE(RenderOverlayTestAccess::FeaturesVisible(pool) == (sequence == 2));
    }
}

TEST(FeatureAutoZoom_UnavailableRendererRestoresFeatures)
{
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    // Setup cannot select GPU LA v3 here. The failed command must still
    // restore the overlay even though there are no animation frames.
    fractal.AutoZoom<Fractal::AutoZoomHeuristic::FeatureNoSave>(4, 4);
    pool.Drain();
    RenderFrame frame{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, frame));
    ASSERT_TRUE(frame.FeatureOverlayChange == FractalShark::FeatureOverlayVisibility::Hidden);
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, frame));
    ASSERT_TRUE(frame.FeatureOverlayChange == FractalShark::FeatureOverlayVisibility::Visible);
    ASSERT_FALSE(RenderOverlayTestAccess::PopFrame(pool, 2, frame));
}

namespace {

// Exercise the actual Feature Finder -> zoom out -> AutoZoom path with no
// window. Choose a short flight that fits entirely in the presentation
// buffer so the producer can finish before the first headless presentation.
void
CheckFeatureAutoZoomGpu()
{
    RenderTests::ScopedDirectory scratch{"FeatureAutoZoom_GpuPlayback"};
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_FALSE(fractal.GpuBypassed());
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(128);
    const PointZoomBBConverter view(
        HighPrecision{-1}, HighPrecision{0}, HighPrecision{8}, PointZoomBBConverter::TestMode::Enabled);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.CalcFractal(true);
    ASSERT_EQ(fractal.SaveCurrentFractal(L"start.png", true, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    fractal.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA);
    auto *feature = fractal.ChooseClosestFeatureToScreenPoint(16, 16);
    ASSERT_TRUE(feature != nullptr);
    ASSERT_TRUE(fractal.ZoomToFoundFeature(
        *feature, nullptr, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(feature->GetIntrinsicRadius() > HighPrecision{0});

    // A factor of 1.25 lies strictly between two and three 1.1x steps.
    const auto target = FeatureSummary::ComputeZoomFactorForRadius(feature->GetIntrinsicRadius());
    const auto start = target / HighPrecision{1.25};
    const PointZoomBBConverter zoomedOut(
        feature->GetFoundX(), feature->GetFoundY(), start, PointZoomBBConverter::TestMode::Enabled);
    // Start the animation immediately after changing the view and speed,
    // without waiting on either queued mutation from the calling thread.
    fractal.EnqueueMutation("zoom out", [zoomedOut](Fractal &f) { f.RecenterViewCalc(zoomedOut); });
    fractal.EnqueueMutation("select maximum speed", [](Fractal &f) {
        f.SetFeatureAutoZoomSpeed(FractalShark::FeatureAutoZoomSpeed::Max);
    });
    fractal.AutoZoom<Fractal::AutoZoomHeuristic::FeatureNoSave>(16, 16);
    pool.Drain();
    ASSERT_TRUE(fractal.GetRenderAlgorithm() == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));

    RenderFrame displayed{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, displayed));
    RenderOverlayTestAccess::Present(pool, displayed);
    ASSERT_FALSE(RenderOverlayTestAccess::FeaturesVisible(pool));
    auto previous = start;
    constexpr uint64_t steps = 3;
    for (uint64_t i = 1; i <= steps; ++i) {
        do {
            ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, i, displayed));
        } while (displayed.IsProgressive);
        ASSERT_TRUE(displayed.IsFinal && displayed.ColorData && displayed.ViewState);
        ASSERT_TRUE(displayed.FeatureZoom &&
                    displayed.FeatureZoom->Speed == FractalShark::FeatureAutoZoomSpeed::Max);
        ASSERT_EQ(displayed.FeatureZoom->Remaining, steps - i);
        ASSERT_TRUE(displayed.Overlay.HasFeatures());
        ASSERT_EQ(displayed.Overlay.FeatureLines.size(), size_t{1});
        const auto zoom = displayed.ViewState->Ptz.GetZoomFactor();
        ASSERT_NEAR(static_cast<double>(zoom / previous), 1.1, 1e-10);
        previous = zoom;
        RenderOverlayTestAccess::Present(pool, displayed);
        ASSERT_FALSE(RenderOverlayTestAccess::FeaturesVisible(pool));
    }
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, steps + 1, displayed));
    RenderOverlayTestAccess::Present(pool, displayed);
    ASSERT_TRUE(RenderOverlayTestAccess::FeaturesVisible(pool));
    const auto restored = pool.GetLastPresentedView();
    ASSERT_TRUE(restored && restored->Ptz.GetZoomFactor() == previous);
    ASSERT_TRUE(fractal.ChooseClosestFeatureToScreenPoint(16, 16) != nullptr);
}

const bool registeredFeatureAutoZoomGpu =
    TestFramework::RegisterCase("FeatureAutoZoom_GpuPlayback", CheckFeatureAutoZoomGpu, true, "", false);

} // namespace

TEST(FractalSharkLib_OverlayQueuePreservesFrameAssociation)
{
    FrameCompletionQueue queue;
    // Out-of-order completion must retain each frame's own geometry, including
    // progressive/final copies from the same work item and move into a cached frame.
    RenderWorkItem item{};
    item.Overlay.ReferencePoints.push_back({3, 4});
    for (uint64_t sequenceNumber : {uint64_t{1}, uint64_t{0}}) {
        RenderFrame frame{};
        frame.SequenceNumber = sequenceNumber;
        frame.IsFinal = sequenceNumber == 1;
        frame.IsProgressive = !frame.IsFinal;
        frame.Overlay = item.Overlay;
        frame.Overlay.FeatureCenters.push_back({static_cast<int>(sequenceNumber), 7});
        queue.Push(std::move(frame));
    }
    item.Overlay = {};
    RenderFrame progressive{};
    ASSERT_TRUE(queue.TryPopNextInOrder(0, progressive));
    ASSERT_EQ(progressive.Overlay.FeatureCenters.front().X, 0);
    ASSERT_EQ(progressive.Overlay.ReferencePoints.front().Y, 4);
    RenderFrame final{};
    ASSERT_TRUE(queue.TryPopNextInOrder(1, final));
    RenderFrame cached = std::move(final);
    ASSERT_EQ(cached.Overlay.FeatureCenters.front().X, 1);
    ASSERT_EQ(cached.Overlay.ReferencePoints.front().X, 3);
    queue.Shutdown();
}

TEST(FractalSharkLib_LAFeatureFinderAgreesWithPerturbationNearPeriodTwo)
{
    for (const IterTypeEnum iterType : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        Fractal fractal(
            32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
        ASSERT_TRUE(
            fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
        fractal.SetIterType(iterType);
        fractal.SetNumIterations<uint64_t>(128);
        const PointZoomBBConverter view(HighPrecision{-1},
                                        HighPrecision{0},
                                        HighPrecision{8},
                                        PointZoomBBConverter::TestMode::Enabled);
        ASSERT_TRUE(fractal.RecenterViewCalc(view));
        fractal.CalcFractal(true);

        fractal.TryFindPeriodicPoint(16, 16, FeatureFinderMode::PT);
        const FeatureSummary *pt = fractal.ChooseClosestFeatureToScreenPoint(16, 16);
        ASSERT_TRUE(pt != nullptr);
        const IterTypeFull ptPeriod = pt->GetPeriod();
        const double ptX = static_cast<double>(pt->GetFoundX());
        const double ptY = static_cast<double>(pt->GetFoundY());

        fractal.TryFindPeriodicPoint(16, 16, FeatureFinderMode::LA);
        const FeatureSummary *la = fractal.ChooseClosestFeatureToScreenPoint(16, 16);
        ASSERT_TRUE(la != nullptr);
        ASSERT_EQ(la->GetPeriod(), ptPeriod);
        ASSERT_NEAR(static_cast<double>(la->GetFoundX()), ptX, 1e-8);
        ASSERT_NEAR(static_cast<double>(la->GetFoundY()), ptY, 1e-8);

        fractal.TryFindPeriodicPoint(20, 16, FeatureFinderMode::PT);
        ASSERT_TRUE(fractal.ChooseClosestFeatureToScreenPoint(20, 16) == nullptr);
        fractal.TryFindPeriodicPoint(20, 16, FeatureFinderMode::LA);
        ASSERT_TRUE(fractal.ChooseClosestFeatureToScreenPoint(20, 16) == nullptr);
    }
}

TEST(FractalSharkLib_LAFeatureFinderHandlesIncompleteSearch)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(32);
    const PointZoomBBConverter view(HighPrecision{"-0.743643887037151"},
                                    HighPrecision{"0.13182590420533"},
                                    HighPrecision{1000},
                                    PointZoomBBConverter::TestMode::Enabled);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.CalcFractal(true);

    fractal.TryFindPeriodicPoint(20, 16, FeatureFinderMode::PT);
    ASSERT_TRUE(fractal.ChooseClosestFeatureToScreenPoint(20, 16) == nullptr);
    fractal.TryFindPeriodicPoint(20, 16, FeatureFinderMode::LA);
    ASSERT_TRUE(fractal.ChooseClosestFeatureToScreenPoint(20, 16) == nullptr);
}

TEST(FractalSharkLib_PTFeatureFinderFindsPeriod43)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(256);
    const PointZoomBBConverter view(HighPrecision{"-0.743643887037151"},
                                    HighPrecision{"0.13182590420533"},
                                    HighPrecision{1000},
                                    PointZoomBBConverter::TestMode::Enabled);
    ASSERT_TRUE(fractal.RecenterViewCalc(view));
    fractal.CalcFractal(true);

    fractal.TryFindPeriodicPoint(20, 16, FeatureFinderMode::PT);
    const FeatureSummary *feature = fractal.ChooseClosestFeatureToScreenPoint(20, 16);
    ASSERT_TRUE(feature != nullptr);
    ASSERT_EQ(feature->GetPeriod(), IterTypeFull{43});
    ASSERT_NEAR(static_cast<double>(feature->GetFoundX()), -0.7431325047313953, 1e-10);
    ASSERT_NEAR(static_cast<double>(feature->GetFoundY()), 0.1317911288697174, 1e-10);
}

TEST(FractalSharkLib_OrbitEndpointCpuBackendsAgree)
{
    constexpr mp_bitcnt_t precision = 256;
    constexpr uint64_t period = 12;
    ScopedMpfComplex c{precision};
    ScopedMpfComplex zSt{precision};
    ScopedMpfComplex dzSt{precision};
    ScopedMpfComplex zMt{precision};
    ScopedMpfComplex dzMt{precision};
    SetComplex(c.Value, -0.125, 0.2);

    HDRFloat<double> d2rSt;
    HDRFloat<double> d2iSt;
    HDRFloat<double> d2rMt;
    HDRFloat<double> d2iMt;
    const auto completedSt = EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                                            c.Value,
                                                            period,
                                                            zSt.Value,
                                                            dzSt.Value,
                                                            d2rSt,
                                                            d2iSt,
                                                            precision,
                                                            precision);
    const auto completedMt = EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuMT,
                                                            c.Value,
                                                            period,
                                                            zMt.Value,
                                                            dzMt.Value,
                                                            d2rMt,
                                                            d2iMt,
                                                            precision,
                                                            precision);

    ASSERT_EQ(completedSt, period);
    ASSERT_EQ(completedMt, period);
    ASSERT_NEAR(mpf_get_d(zSt.Value.re), mpf_get_d(zMt.Value.re), 1e-12);
    ASSERT_NEAR(mpf_get_d(zSt.Value.im), mpf_get_d(zMt.Value.im), 1e-12);
    ASSERT_NEAR(mpf_get_d(dzSt.Value.re), mpf_get_d(dzMt.Value.re), 1e-12);
    ASSERT_NEAR(mpf_get_d(dzSt.Value.im), mpf_get_d(dzMt.Value.im), 1e-12);
    ASSERT_NEAR(d2rSt.toDouble(), d2rMt.toDouble(), 1e-12);
    ASSERT_NEAR(d2iSt.toDouble(), d2iMt.toDouble(), 1e-12);
}

TEST(FractalSharkLib_OrbitEndpointResumeMatchesFreshEvaluation)
{
    constexpr mp_bitcnt_t precision = 256;
    constexpr uint64_t checkpoint = 5;
    constexpr uint64_t period = 12;
    ScopedMpfComplex c{precision};
    ScopedMpfComplex zFresh{precision};
    ScopedMpfComplex dzFresh{precision};
    ScopedMpfComplex zResume{precision};
    ScopedMpfComplex dzResume{precision};
    SetComplex(c.Value, -0.125, 0.2);

    HDRFloat<double> d2rFresh;
    HDRFloat<double> d2iFresh;
    HDRFloat<double> d2rResume;
    HDRFloat<double> d2iResume;
    const auto completedFresh = EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                                               c.Value,
                                                               period,
                                                               zFresh.Value,
                                                               dzFresh.Value,
                                                               d2rFresh,
                                                               d2iFresh,
                                                               precision,
                                                               precision);
    const auto completedCheckpoint = EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                                                    c.Value,
                                                                    checkpoint,
                                                                    zResume.Value,
                                                                    dzResume.Value,
                                                                    d2rResume,
                                                                    d2iResume,
                                                                    precision,
                                                                    precision);
    const auto completedResume = EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                                                c.Value,
                                                                period,
                                                                zResume.Value,
                                                                dzResume.Value,
                                                                d2rResume,
                                                                d2iResume,
                                                                precision,
                                                                precision,
                                                                checkpoint);

    ASSERT_EQ(completedFresh, period);
    ASSERT_EQ(completedCheckpoint, checkpoint);
    ASSERT_EQ(completedResume, period);
    ASSERT_NEAR(mpf_get_d(zFresh.Value.re), mpf_get_d(zResume.Value.re), 1e-12);
    ASSERT_NEAR(mpf_get_d(zFresh.Value.im), mpf_get_d(zResume.Value.im), 1e-12);
    ASSERT_NEAR(mpf_get_d(dzFresh.Value.re), mpf_get_d(dzResume.Value.re), 1e-12);
    ASSERT_NEAR(mpf_get_d(dzFresh.Value.im), mpf_get_d(dzResume.Value.im), 1e-12);
    ASSERT_NEAR(d2rFresh.toDouble(), d2rResume.toDouble(), 1e-12);
    ASSERT_NEAR(d2iFresh.toDouble(), d2iResume.toDouble(), 1e-12);
}

TEST(NewtonCertificate_CriticalOrbitAndProperDivisors)
{
    constexpr mp_bitcnt_t precision = 256;
    ScopedMpfComplex center{precision};
    ScopedMpfComplex other{precision};
    SetComplex(center.Value, -1, 0);
    SetComplex(other.Value, -1, 0);
    const auto verify = [&](uint64_t period) {
        return FeatureFinderCertificate::Verify(center.Value, other.Value, period, precision, nullptr);
    };
    ASSERT_TRUE(verify(2) == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(verify(0) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(verify(4) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(verify(1) == FeatureFinderCertificate::Certificate::Inconclusive);
    mpf_set_ui(other.Value.im, 1);
    mpf_div_2exp(other.Value.im, other.Value.im, precision + 4);
    ASSERT_TRUE(verify(2) == FeatureFinderCertificate::Certificate::Verified);
    mpf_mul_2exp(other.Value.im, other.Value.im, 7);
    ASSERT_TRUE(verify(2) == FeatureFinderCertificate::Certificate::Inconclusive);
    SetComplex(center.Value, 0, 0);
    SetComplex(other.Value, 0, 0);
    ASSERT_TRUE(verify(1) == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(verify(2) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(FeatureFinderCertificate::Verify(center.Value, other.Value, 1, precision, [] {
                    return true;
                }) == FeatureFinderCertificate::Certificate::Cancelled);
}

TEST(NewtonCertificate_EnclosedRoot)
{
    constexpr mp_bitcnt_t bits = 512;
    ScopedMpfComplex center{bits}, seed{bits}, radius{bits};
    SetComplex(center.Value, -1, 0);
    SetComplex(seed.Value, -1, 0);
    mpf_set_ui(radius.Value.re, 1);
    mpf_div_2exp(radius.Value.re, radius.Value.re, 16);
    const auto check = [&](uint64_t period) {
        return FeatureFinderCertificate::VerifyRefinement(
            center.Value,
            seed.Value,
            period,
            bits,
            radius.Value.re,
            FeatureFinderCertificate::Isolation::SearchRegion,
            nullptr);
    };
    ASSERT_TRUE(check(2) == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(check(4) == FeatureFinderCertificate::Certificate::Inconclusive);
    // The coordinate is on the boundary. Its entire error ball must fit.
    mpf_set_d(seed.Value.im, 0x1p-8);
    ASSERT_TRUE(check(2) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRefinement(
                    center.Value,
                    center.Value,
                    2,
                    bits,
                    radius.Value.re,
                    FeatureFinderCertificate::Isolation::SearchRegion,
                    [] { return true; }) == FeatureFinderCertificate::Certificate::Cancelled);
}

// A squared radius has twice the unit exponent of a coordinate. Low bits
// beyond the scan grid are common at deep zooms, including after text I/O.
// The exact root -1 of z_2(c) = c^2 + c lets us isolate the radius test.
TEST(NewtonCertificate_FractionalSquaredRadius)
{
    constexpr mp_bitcnt_t bits = 512;
    constexpr mp_bitcnt_t grid = bits + 384;
    ScopedMpfComplex center{bits}, seed{bits}, radius{2 * grid + 64};
    SetComplex(center.Value, -1, 0);
    SetComplex(seed.Value, -1, 0);
    mpf_set_d(radius.Value.re, 0x1p-16);
    mpf_set_ui(radius.Value.im, 1);
    mpf_div_2exp(radius.Value.im, radius.Value.im, 2 * grid + 1);
    const auto check = [&](FeatureFinderCertificate::Isolation isolation) {
        return FeatureFinderCertificate::VerifyRefinement(
            center.Value, seed.Value, 2, bits, radius.Value.re, isolation, nullptr);
    };
    const auto correct = [&] {
        return FeatureFinderCertificate::CorrectAndVerify(
            center.Value, seed.Value, 2, bits, radius.Value.re, nullptr);
    };
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::SearchRegion) ==
                FeatureFinderCertificate::Certificate::Verified);
    mpf_add(radius.Value.re, radius.Value.re, radius.Value.im);
    ASSERT_TRUE(mpf_cmp_d(radius.Value.re, 0x1p-16) > 0);
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::SearchRegion) ==
                FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::RecoveredRoot) ==
                FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(correct() == FeatureFinderCertificate::Certificate::Verified);

    // A center at distance 2^-8 leaves too little room for the accuracy disk.
    // Neither scanner may round the search disk outwards for containment.
    mpf_set_d(seed.Value.im, 0x1p-8);
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::RecoveredRoot) ==
                FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(correct() == FeatureFinderCertificate::Certificate::Inconclusive);
    // The fractional part is harmless only for a nonnegative squared
    // radius. A half-grid offset in the seed must still fail exact encoding.
    mpf_set_ui(seed.Value.im, 1);
    mpf_div_2exp(seed.Value.im, seed.Value.im, grid + 1);
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::RecoveredRoot) ==
                FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(correct() == FeatureFinderCertificate::Certificate::Inconclusive);
    mpf_set_ui(seed.Value.im, 0);
    mpf_neg(radius.Value.re, radius.Value.im);
    ASSERT_TRUE(check(FeatureFinderCertificate::Isolation::SearchRegion) ==
                FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(correct() == FeatureFinderCertificate::Certificate::Inconclusive);
}

TEST(NewtonCertificate_CommonRecoveryDisk)
{
    constexpr mp_bitcnt_t bits = 512;
    ScopedMpfComplex point{bits}, reference{bits}, seed{bits}, squared{bits};
    SetComplex(point.Value, -1, 0);
    SetComplex(reference.Value, -1, 0);
    SetComplex(seed.Value, -1, 0);
    // The search disk contains both roots of z_2. It cannot prove
    // uniqueness, even though both proposals agree on the period-two root.
    mpf_set_ui(squared.Value.re, 4);
    ASSERT_TRUE(FeatureFinderCertificate::VerifyRefinement(
                    point.Value,
                    seed.Value,
                    2,
                    bits,
                    squared.Value.re,
                    FeatureFinderCertificate::Isolation::SearchRegion,
                    nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    const auto check = [&](uint64_t period, bool (*cancel)()) {
        return FeatureFinderCertificate::VerifyRecoveryPair(
            point.Value, reference.Value, seed.Value, period, bits, squared.Value.re, cancel);
    };
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(check(4, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(check(2, [] { return true; }) == FeatureFinderCertificate::Certificate::Cancelled);
    // Proximity alone is insufficient. A point within 2 epsilon of the
    // first must also pass its own residual bound at the requested goal.
    mpf_set_ui(reference.Value.im, 3);
    mpf_div_2exp(reference.Value.im, reference.Value.im, bits + 1);
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    mpf_div_2exp(reference.Value.im, reference.Value.im, 3);
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Verified);
    SetComplex(seed.Value, 1, 0);
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
}

TEST(NewtonCertificate_CompletedCheckpointRequiresVerification)
{
    RenderTests::ScopedDirectory scratch{"NewtonCertificate_CompletedCheckpointRequiresVerification"};
    const std::filesystem::path checkpoint{"nr_checkpoint.txt"};
    std::filesystem::remove(checkpoint);
    constexpr mp_bitcnt_t bits = 512;
    MPIRPrecision restore{bits};
    const HighPrecision seed{-1}, zero{0}, radius{2};
    const auto squared = radius * radius;
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, squared, 1, bits);
    feature.SetNumIterationsAtFind(1024);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::CpuST, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    FeatureFinderCheckpointData data{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_FALSE(data.diag.fullPrecisionRecovery);
    ASSERT_EQ(data.diag.activePrecisionBits, 0u);
    ASSERT_TRUE(data.centerReal == seed && data.centerImag == zero);
    // The numerical equation for period four also vanishes at a period-two
    // center. The independent least-period test above rejects that ambiguity.
    feature.SetCandidate(seed, zero, 4, HDRFloat<double>{}, squared, 1, bits);
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::CpuMT,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_EQ(feature.GetPeriod(), 4u);
    ASSERT_TRUE(feature.GetFoundX() == seed && feature.GetFoundY() == zero);

    const auto read = [&] {
        std::ifstream input{checkpoint};
        ASSERT_TRUE(input.good());
        return std::string{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    };
    const std::string original = read();
    const auto replace = [&](std::string text, const std::string &key, const std::string &value) {
        const auto start = text.find(key + ": ");
        ASSERT_TRUE(start != std::string::npos);
        const auto end = text.find('\n', start);
        ASSERT_TRUE(end != std::string::npos);
        text.replace(start, end - start, key + ": " + value);
        return text;
    };
    const auto write = [&](const std::string &text) {
        std::ofstream out{checkpoint};
        out << text;
        out.close();
        ASSERT_TRUE(out.good());
    };

    // Corrupt only c_re, keeping a perfectly valid, matching seed.
    // The UI used to trust Complete, bypassing the numerical check.
    const auto altered = replace(original, "c_re", "0 -95");
    Fractal camera(96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    FeatureFinderOrchestrator orchestrator{camera};
    orchestrator.SetFeatureFinderBackend(FeatureFinderBackend::CpuST);
    ASSERT_TRUE(orchestrator.ResumeFromCheckpoint());
    const auto &published = orchestrator.GetFeatureSummaries();
    ASSERT_EQ(published.size(), 1u);
    ASSERT_TRUE(published.front()->IsRefined());
    ASSERT_TRUE(published.front()->GetFoundX() == seed && published.front()->GetFoundY() == zero);
    const auto *previous = published.front().get();
    write(altered);
    ASSERT_FALSE(orchestrator.ResumeFromCheckpoint());
    ASSERT_TRUE(read() == altered);
    ASSERT_TRUE(published.size() == 1 && published.front().get() == previous);

    // An older narrow solve can be far outside the original disk even
    // though its last local step was small. Retain the scale, period and
    // resume index of the failing long run with a synthetic near-zero c.
    auto escaped = replace(original, "period", "1903002");
    escaped = replace(escaped, "coord_prec", "43587");
    escaped = replace(escaped, "scaleExp2", "-43331");
    escaped = replace(escaped, "iteration", "13");
    escaped = replace(escaped, "phase", "main");
    escaped = replace(escaped, "innerIteration", "1114112");
    escaped = replace(escaped, "deriv_prec", "43587");
    escaped = replace(escaped, "c_re", "-2244 -22716");
    escaped = replace(escaped, "c_im", "-2244 57979");
    escaped = replace(escaped, "cand_re", "0 -19730848");
    escaped = replace(escaped, "cand_im", "1 11038012");
    escaped = replace(escaped, "sqrRadius", "-13422 597823");
    escaped += "activePrecisionBits: 43587\nfullPrecisionRecovery: 0\n";
    write(escaped);
    ASSERT_FALSE(orchestrator.ResumeFromCheckpoint());
    ASSERT_TRUE(read() == escaped);
    ASSERT_TRUE(published.size() == 1 && published.front().get() == previous);

    // A period-three endpoint has a nonzero residual at this center.
    write(replace(original, "period", "3"));
    camera.SetNumIterations<uint32_t>(2048);
    ASSERT_FALSE(orchestrator.ResumeFromCheckpoint());
    ASSERT_EQ(camera.GetNumIterations<uint32_t>(), 2048u);
    ASSERT_TRUE(published.size() == 1 && published.front().get() == previous);
    write(replace(original, "iteration", "4294967295"));
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    write(replace(original, "innerIteration", "3"));
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    write(replace(replace(original, "phase", "main"), "iteration", "32"));
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    write(replace(original, "deriv_prec", "0"));
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    write(replace(original, "deriv_prec", "641"));
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    // A nonzero width identifies GPU state, even on a CPU resume. The
    // recovery flag must not conceal a bogus partial width in either reader.
    const auto badWidth = original + "activePrecisionBits: 511\nfullPrecisionRecovery: 1\n";
    write(badWidth);
    ASSERT_THROWS(ReadFullFeatureFinderCheckpoint(data), std::runtime_error);
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, squared, 1, bits);
    ASSERT_THROWS(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::CpuST,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting),
        std::runtime_error);
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_TRUE(read() == badWidth);

    // A legacy final pass at the coordinate width is structurally valid.
    // Its partial derivative cannot be reused by the guarded final pass.
    auto partial = replace(original, "phase", "final");
    partial = replace(partial, "iteration", "32");
    partial = replace(partial, "innerIteration", "2");
    partial = replace(partial, "deriv_prec", "512");
    partial = replace(partial, "dzdc_re", "0 0");
    write(partial);
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Final && data.innerIteration == data.period);
    ASSERT_TRUE(orchestrator.ResumeFromCheckpoint());
    ASSERT_EQ(published.size(), 1u);
    ASSERT_TRUE(published.front()->IsRefined());
    ASSERT_TRUE(published.front()->GetFoundX() == seed && published.front()->GetFoundY() == zero);
    // An incomplete file is writable. A successful guarded correction
    // commits the endpoint without spending an extra outer step.
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    ASSERT_TRUE(data.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(data.iteration, 32u);
    ASSERT_EQ(data.innerIteration, 0u);
    ASSERT_TRUE(data.centerReal == seed && data.centerImag == zero);
    ASSERT_FALSE(data.diag.fullPrecisionRecovery);
    write(original);
}

// The first inner update at period two is exactly (z,d,q)=(c,1,0).
// A partial guarded CPU orbit is still Main until the measured step
// qualifies. No optional predictions are needed to resume that orbit.
TEST(NewtonRefinement_CpuGuardedResume)
{
    RenderTests::ScopedDirectory scratch{"NewtonRefinement_CpuGuardedResume"};
    constexpr mp_bitcnt_t bits = 512;
    constexpr mp_bitcnt_t guarded = bits + 128;
    MPIRPrecision precision{bits};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    const HighPrecision seed{-1}, zero{0}, radius{2};
    const auto squared = radius * radius;
    AbortMonitor abort{false};

    const auto resume = [&](FeatureFinderBackend backend,
                            const std::string &parameter,
                            mp_bitcnt_t slope,
                            const std::string &z) {
        {
            std::ofstream file{"nr_checkpoint.txt"};
            file << "period: 2\ncoord_prec: " << bits << "\nscaleExp2: 1\niteration: 1\nphase: main\n"
                 << "c_re: " << parameter << "\nc_im: 0 0\ncand_re: 1 -1\ncand_im: 0 0\n"
                 << "sqrRadius: 1 4\nintrinsicRadius: 1 2\nnumIterationsAtFind: 1024\n"
                 << "innerIteration: 1\nderiv_prec: " << slope << "\nz_re: " << z
                 << "\nz_im: 0 0\ndzdc_re: 1 1\ndzdc_im: 0 0\nd2r: 0 0\nd2i: 0 0\n";
            file.close();
            ASSERT_TRUE(file.good());
        }

        FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
        feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, squared, 1, bits);
        const auto run = [&] {
            return finder.RefinePeriodicPoint_HighPrecision(
                feature, backend, false, FeatureFinderCheckpointSavePolicy::Save);
        };
        abort.SetStopCalculating(true);
        const bool cancelled = !run();
        abort.ResetStopCalculating();
        ASSERT_TRUE(cancelled && !feature.IsRefined());
        FeatureFinderCheckpointData state{};
        ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(state));
        ASSERT_TRUE(state.phase == FeatureFinderCheckpointPhase::Main && state.innerIteration == 1);
        ASSERT_TRUE(run() && feature.IsRefined());
        ASSERT_FALSE(feature.IsHierarchical());
        ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(state));
        ASSERT_TRUE(state.phase == FeatureFinderCheckpointPhase::Complete && !state.innerIteration);
        ASSERT_TRUE(state.diag.valid && !state.diag.activePrecisionBits);
        ASSERT_EQ(feature.GetPeriod(), 2u);

        ScopedMpfComplex actual{bits}, root{bits};
        mpf_set(actual.Value.re, feature.GetFoundX().backend());
        mpf_set(actual.Value.im, feature.GetFoundY().backend());
        SetComplex(root.Value, -1, 0);
        ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                        root.Value, actual.Value, root.Value, 2, bits, squared.backend(), nullptr) ==
                    FeatureFinderCertificate::Certificate::Verified);
        return state;
    };
    // The remaining parameter error is about 2^-362. One Newton
    // correction suffices at the guarded target of 640 bits.
    const std::string close = "1 -1" + std::string(108, '0') + "1";
    for (const auto backend : {FeatureFinderBackend::CpuST, FeatureFinderBackend::CpuMT}) {
        const auto hit = resume(backend, close, guarded, close);
        ASSERT_EQ(hit.iteration, 1u);
        ASSERT_FALSE(hit.diag.wantHalley);
        ASSERT_TRUE(hit.diag.err.getMantissa() > 0 &&
                    hit.diag.err.getExp() < -2 * static_cast<int>(guarded));
        // A premature probe must spend its endpoint as a main step.
        const auto miss = resume(backend, "1 -101", guarded, "1 -101");
        ASSERT_TRUE(miss.iteration > 1);
        // A stale partial derivative width cannot feed either schedule.
        // If reused, z=-1/2 would produce a singular slope at the next update.
        const auto stale = resume(backend, close, guarded - 1, "0 -5");
        ASSERT_TRUE(stale.diag.wantHalley);
    }
}

TEST(NewtonCertificate_ZeroSeed)
{
    RenderTests::ScopedDirectory scratch{"NewtonCertificate_ZeroSeed"};
    constexpr mp_bitcnt_t bits = 512;
    MPIRPrecision restore{bits};
    const HighPrecision zero{0}, radius{"0.125"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{zero, zero, radius, FeatureFinderMode::PT};
    feature.SetCandidate(zero, zero, 1, HDRFloat<double>{}, radius * radius, INT32_MIN, bits);
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::CpuST,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_TRUE(feature.GetFoundX() == zero && feature.GetFoundY() == zero);
    ASSERT_EQ(feature.GetPeriod(), 1u);
}

TEST(NewtonCertificate_CorrectingScan)
{
    constexpr mp_bitcnt_t bits = 512;
    ScopedMpfComplex point{bits}, seed{bits}, squared{bits}, before{bits};
    SetComplex(seed.Value, -1, 0);
    SetComplex(point.Value, -1, 0);
    mpf_set_d(squared.Value.re, 0x1p-16);
    // A perturbation well inside the correction disk but outside the
    // requested tolerance. One Newton step must actually change the point.
    mpf_set_d(point.Value.im, -0x1p-357);
    mpf_complex_set(before.Value, point.Value);
    const auto check = [&](uint64_t period, bool (*cancel)()) {
        return FeatureFinderCertificate::CorrectAndVerify(
            point.Value, seed.Value, period, bits, squared.Value.re, cancel);
    };
    const auto unchanged = [&] {
        ASSERT_EQ(mpf_cmp(point.Value.re, before.Value.re), 0);
        ASSERT_EQ(mpf_cmp(point.Value.im, before.Value.im), 0);
    };
    ASSERT_TRUE(check(0, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(check(4, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_TRUE(check(2, [] { return true; }) == FeatureFinderCertificate::Certificate::Cancelled);
    unchanged();
    mpf_set_d(seed.Value.im, 0x1p-8);
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Inconclusive);
    unchanged();
    mpf_set_ui(seed.Value.im, 0);
    ASSERT_TRUE(check(2, nullptr) == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(mpf_cmp(point.Value.im, before.Value.im) != 0);
    ASSERT_TRUE(FeatureFinderCertificate::Verify(point.Value, seed.Value, 2, bits, nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
    // A center outside the small disk must fall back even if it is
    // in the original search region.
    ScopedMpfComplex tiny{64}, tinySeed{64};
    SetComplex(tiny.Value, -1, 0);
    SetComplex(tinySeed.Value, -1, 0);
    mpf_set_d(tiny.Value.im, 0x1p-32);
    ASSERT_TRUE(FeatureFinderCertificate::CorrectAndVerify(
                    tiny.Value, tinySeed.Value, 2, bits, squared.Value.re, nullptr) ==
                FeatureFinderCertificate::Certificate::Inconclusive);
    ASSERT_EQ(mpf_cmp_d(tiny.Value.im, 0x1p-32), 0);
}

// The two nonreal roots of c^3 + 2c^2 + c + 1 are primitive
// period-three centers. Decimal Newton iteration on that cubic supplies
// independent fixtures. Exercise both signs through both disk scans,
// including a nonzero correction and rejection of the conjugate's disk.
TEST(NewtonCertificate_ComplexConjugates)
{
    constexpr mp_bitcnt_t goal = 512;
    constexpr mp_bitcnt_t displacement = goal / 2 + FeatureFinderCertificate::CorrectionGuard + 32;
    constexpr uint64_t period = 3;
    constexpr char real[] =
        "-0.1225611668766536199752455518207356540526966911136034280053580146769596724359594546308864"
        "53578874848175811316043593288530851201442196862073925933335430760830979777314531568220077663";
    constexpr char imag[] =
        "0.74486176661974423659317042860439236724016308490682457420184759215441521783783976779114375"
        "49329641590392528048733773660334389407270450476542594890429237807756506573265055383604820362";
    for (const bool conjugate : {false, true}) {
        ScopedMpfComplex seed{goal}, point{goal}, scale{goal};
        ASSERT_EQ(mpf_set_str(seed.Value.re, real, 10), 0);
        ASSERT_EQ(mpf_set_str(seed.Value.im, imag, 10), 0);
        if (conjugate)
            mpf_neg(seed.Value.im, seed.Value.im);
        mpf_complex_set(point.Value, seed.Value);
        mpf_set_d(scale.Value.re, 0x1p-32);
        mpf_set_ui(scale.Value.im, 1);
        mpf_div_2exp(scale.Value.im, scale.Value.im, displacement);
        mpf_sub(point.Value.re, point.Value.re, scale.Value.im);
        mpf_add(point.Value.im, point.Value.im, scale.Value.im);

        const auto check = [&](uint64_t requested) {
            return FeatureFinderCertificate::VerifyRefinement(
                point.Value,
                seed.Value,
                requested,
                goal,
                scale.Value.re,
                FeatureFinderCertificate::Isolation::SearchRegion,
                nullptr);
        };
        ASSERT_TRUE(check(period) == FeatureFinderCertificate::Certificate::Inconclusive);
        ASSERT_TRUE(FeatureFinderCertificate::CorrectAndVerify(
                        point.Value, seed.Value, period, goal, scale.Value.re, nullptr) ==
                    FeatureFinderCertificate::Certificate::Verified);
        ASSERT_TRUE(check(period) == FeatureFinderCertificate::Certificate::Verified);
        ASSERT_TRUE(check(2 * period) == FeatureFinderCertificate::Certificate::Inconclusive);
        ASSERT_TRUE(FeatureFinderCertificate::Verify(point.Value, seed.Value, period, goal, nullptr) ==
                    FeatureFinderCertificate::Certificate::Verified);
        mpf_neg(seed.Value.im, seed.Value.im);
        ASSERT_TRUE(check(period) == FeatureFinderCertificate::Certificate::Inconclusive);
        // Both conjugates solve the same period inside this wider
        // search. They cannot both belong to the same local root disk.
        mpf_set_ui(scale.Value.re, 4);
        ASSERT_TRUE(FeatureFinderCertificate::VerifyRecoveryPair(
                        point.Value, seed.Value, point.Value, period, goal, scale.Value.re, nullptr) ==
                    FeatureFinderCertificate::Certificate::Inconclusive);
    }
}

TEST(NewtonCheckpoint_FixedCadence)
{
    static_assert(HpShark::FeatureFinderCheckpointIterations == 524288);
    static_assert(!HpShark::FeatureFinderCheckpointDue<1>(0));
    static_assert(!HpShark::FeatureFinderCheckpointDue<1>(524287));
    static_assert(HpShark::FeatureFinderCheckpointDue<1>(524288));
    static_assert(!HpShark::FeatureFinderCheckpointDue<1>(524289));
    static_assert(!HpShark::FeatureFinderCheckpointDue<1024>(511));
    static_assert(HpShark::FeatureFinderCheckpointDue<1024>(512));
    static_assert(!HpShark::FeatureFinderCheckpointDue<1024>(513));
    for (const uint64_t start : {0u, 37u}) {
        unsigned cpu = 0, gpu = 0;
        for (uint64_t i = start; i < 1'903'002; ++i)
            cpu += HpShark::FeatureFinderCheckpointDue<1>(i - start);
        for (uint64_t i = start; i < 1'903'002; i += 1024)
            gpu += HpShark::FeatureFinderCheckpointDue<1024>((i - start) / 1024);
        ASSERT_EQ(cpu, 3u);
        ASSERT_EQ(cpu, gpu);
    }
}

TEST(NewtonRefinement_RejectsOutsideRadiusAndSingularSlope)
{
    RenderTests::ScopedDirectory scratch{"NewtonRefinement_RejectsOutsideRadiusAndSingularSlope"};
    MPIRPrecision restore{512};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    const HighPrecision zero{0}, radius{"0.001"};
    // F2(c) = c*c + c. The first correction from -1.05 leaves this
    // radius, while the derivative at -0.5 is exactly zero.
    for (const auto *value : {"-1.05", "-0.5"}) {
        const HighPrecision x{value};
        FeatureSummary feature{x, zero, radius, FeatureFinderMode::PT};
        feature.SetCandidate(x, zero, 2, HDRFloat<double>{}, radius * radius, -10, 512);
        ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
            feature, FeatureFinderBackend::CpuST, false, FeatureFinderCheckpointSavePolicy::Save));
        ASSERT_FALSE(feature.IsRefined());
        ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    }
}

TEST(NewtonRefinement_AbortPreventsPublication)
{
    RenderTests::ScopedDirectory scratch{"NewtonRefinement_AbortPreventsPublication"};
    MPIRPrecision precision{512};
    AbortMonitor abort{false};
    const HighPrecision x{-1}, y{0}, radius{1};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    abort.SetStopCalculating(true);
    FeatureSummary feature{x, y, radius, FeatureFinderMode::Direct};
    ASSERT_FALSE(finder.FindPeriodicPoint(1024, feature));
    ASSERT_FALSE(feature.HasCandidate());
    feature.SetCandidate(x, y, 2, HDRFloat<double>{}, radius * radius, 0, 512);
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::CpuST, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    abort.ResetStopCalculating();
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::CpuST,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(feature.IsRefined());
}

namespace {
void
CheckGpuOrbitEndpointMatchesMpirAfterResume()
{
    constexpr mp_bitcnt_t Precision = 256;
    constexpr uint64_t Period = 6;
    constexpr uint64_t Checkpoint = 3;
    ScopedMpfComplex c{Precision};
    ScopedMpfComplex zMpir{Precision};
    ScopedMpfComplex dMpir{Precision};
    ScopedMpfComplex zGpu{Precision};
    ScopedMpfComplex dGpu{Precision};
    // The per-iterate derivatives for the period-two center are exactly representable.
    SetComplex(c.Value, -1, 0);
    HDRFloat<double> qRealMpir, qImagMpir, qRealGpu, qImagGpu;

    ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                             c.Value,
                                             Period,
                                             zMpir.Value,
                                             dMpir.Value,
                                             qRealMpir,
                                             qImagMpir,
                                             Precision,
                                             Precision),
              Period);
    auto evaluateGpu = [&](FeatureFinderBackend method, uint64_t target, uint64_t start) {
        return EvaluateCriticalOrbitAndDerivs(method,
                                              c.Value,
                                              target,
                                              zGpu.Value,
                                              dGpu.Value,
                                              qRealGpu,
                                              qImagGpu,
                                              Precision,
                                              Precision,
                                              start);
    };
    // Cross the arithmetic boundary in both directions. Index zero
    // must discard the previous run's endpoint, while a positive index
    // must retain all six coordinates regardless of its producer.
    for (const auto &[first, second] :
         {std::pair{FeatureFinderBackend::GPU, FeatureFinderBackend::GPU},
          std::pair{FeatureFinderBackend::GpuDirect, FeatureFinderBackend::GpuDirect},
          std::pair{FeatureFinderBackend::GpuNtt, FeatureFinderBackend::GpuNtt},
          std::pair{FeatureFinderBackend::GpuDirect, FeatureFinderBackend::GpuNtt},
          std::pair{FeatureFinderBackend::GpuNtt, FeatureFinderBackend::GpuDirect}}) {
        ASSERT_EQ(evaluateGpu(first, Checkpoint, 0), Checkpoint);
        ASSERT_EQ(evaluateGpu(second, Period, Checkpoint), Period);
        ASSERT_EQ(mpf_cmp(zMpir.Value.re, zGpu.Value.re), 0);
        ASSERT_EQ(mpf_cmp(zMpir.Value.im, zGpu.Value.im), 0);
        ASSERT_EQ(mpf_cmp(dMpir.Value.re, dGpu.Value.re), 0);
        ASSERT_EQ(mpf_cmp(dMpir.Value.im, dGpu.Value.im), 0);
        ASSERT_EQ(qRealMpir.toDouble(), qRealGpu.toDouble());
        ASSERT_EQ(qImagMpir.toDouble(), qImagGpu.toDouble());
    }
}

// Cancel at the first published chunk boundary. The exact period-two
// trajectory at c=-1 lets us check all six endpoint coordinates after
// the other engine consumes the partial state and a short final chunk.
void
CheckGpuCancelledEndpoint()
{
    constexpr mp_bitcnt_t bits = 256;
    constexpr uint64_t checkpoint = HpShark::FeatureFinderCheckpointIterations;
    constexpr uint64_t target = checkpoint + 3;
    MPIRPrecision precision{bits};
    AbortMonitor abort{false};
    ScopedMpfComplex c{bits}, z{bits}, slope{bits};
    SetComplex(c.Value, -1, 0);
    HDRFloat<double> qReal, qImag;
    const auto stop =
        +[](uint64_t, void *context) { static_cast<AbortMonitor *>(context)->SetStopCalculating(true); };
    const auto check = [&](int expectedZ, int expectedSlope, int expectedQ) {
        ASSERT_EQ(mpf_cmp_si(z.Value.re, expectedZ), 0);
        ASSERT_EQ(mpf_cmp_ui(z.Value.im, 0), 0);
        ASSERT_EQ(mpf_cmp_si(slope.Value.re, expectedSlope), 0);
        ASSERT_EQ(mpf_cmp_ui(slope.Value.im, 0), 0);
        ASSERT_EQ(qReal.toDouble(), static_cast<double>(expectedQ));
        ASSERT_EQ(qImag.toDouble(), 0.0);
    };
    for (const auto &[first, second] :
         {std::pair{FeatureFinderBackend::GpuDirect, FeatureFinderBackend::GpuNtt},
          std::pair{FeatureFinderBackend::GpuNtt, FeatureFinderBackend::GpuDirect}}) {
        const auto completed = EvaluateCriticalOrbitAndDerivs(
            first, c.Value, target, z.Value, slope.Value, qReal, qImag, bits, bits, 0, stop, &abort);
        const bool cancelled = AbortMonitor::GetStopCalculatingGlobal();
        abort.ResetStopCalculating();
        ASSERT_TRUE(cancelled);
        ASSERT_EQ(completed, checkpoint);
        check(0, -1, -2);
        ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(second,
                                                 c.Value,
                                                 target,
                                                 z.Value,
                                                 slope.Value,
                                                 qReal,
                                                 qImag,
                                                 bits,
                                                 bits,
                                                 completed,
                                                 nullptr,
                                                 nullptr),
                  target);
        check(-1, 1, 2);
    }
}

const bool registeredGpuEndpoint = [] {
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_CancelAndSwitch", CheckGpuCancelledEndpoint, true, "", false);
    TestFramework::RegisterCase("GpuReferenceEndpoint_MpirAgreementAfterResume",
                                CheckGpuOrbitEndpointMatchesMpirAfterResume,
                                true,
                                "",
                                false);
    return true;
}();

void
CheckGpuFeatureFinderRefinesPeriodTwo(FeatureFinderBackend method)
{
    RenderTests::ScopedDirectory scratch{"GpuReferenceEndpoint_FeatureFinderPeriodTwo"};
    const HighPrecision seed{"-1.05"};
    const HighPrecision zero{0};
    const HighPrecision radius{"0.1"};
    constexpr IterTypeFull Period = 2;
    constexpr mp_bitcnt_t Precision = 256;
    // The initial residual selects Newton. The corrected candidate is
    // close enough for the following Halley steps and final correction.
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
    feature.SetCandidate(
        seed, zero, Period, HDRFloat<double>{0.00275625}, radius * radius, -4, Precision);

    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, method, true, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), Period);
    ASSERT_NEAR(static_cast<double>(feature.GetFoundX()), -1.0, 1e-14);
    ASSERT_EQ(static_cast<double>(feature.GetFoundY()), 0.0);

    // The application first reads the public summary, then reopens the
    // matching checkpoint in the solver. A completed file still has to
    // pass the guarded correction check after decimal serialization.
    FeatureFinderCheckpointData saved{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(saved));
    ASSERT_TRUE(saved.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(saved.diag.activePrecisionBits, Precision);
    ASSERT_EQ(saved.period, Period);
    // Replay the old spelling of a zero imaginary component in the
    // fixture's private file. The next line must still be read as cand_re.
    {
        std::ifstream input("nr_checkpoint.txt");
        std::string line, contents;
        bool found = false;
        while (std::getline(input, line)) {
            if (line == "c_im: 0 0") {
                line = "c_im: 0 ";
                found = true;
            }
            contents += line + '\n';
        }
        ASSERT_TRUE(found);
        input.close();
        std::ofstream output("nr_checkpoint.txt");
        output << contents;
        ASSERT_TRUE(output.good());
    }
    FeatureSummary restored{saved.seedReal, saved.seedImag, radius, FeatureFinderMode::PT};
    restored.SetCandidate(saved.seedReal,
                          saved.seedImag,
                          saved.period,
                          HDRFloat<double>{},
                          saved.sqrRadius,
                          saved.scaleExp2,
                          saved.coordBits);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        restored, method, true, FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(restored.GetFoundX() == feature.GetFoundX());
    ASSERT_TRUE(restored.GetFoundY() == feature.GetFoundY());

    // Reopen the final pass on a different engine with z1=c and dz1/dc=1.
    // Prove that the guarded checkpoint really supplied the first iteration,
    // since silently replaying from zero produces the same exact root here.
    constexpr auto guarded = Precision + 4 * 32;
    std::ifstream complete{"nr_checkpoint.txt"};
    std::string line, partial;
    while (std::getline(complete, line)) {
        if (line.starts_with("phase:"))
            line = "phase: final";
        else if (line.starts_with("innerIteration:"))
            line = "innerIteration: 1";
        else if (line.starts_with("activePrecisionBits:"))
            line = "activePrecisionBits: " + std::to_string(guarded);
        else if (line.starts_with("z_re:"))
            line = "z_re: 1 -1";
        else if (line.starts_with("dzdc_re:"))
            line = "dzdc_re: 1 1";
        else if (line.starts_with("d2r:"))
            line = "d2r: 0 0";
        partial += line + '\n';
    }
    ASSERT_TRUE(complete.eof());
    complete.close();
    std::ofstream output{"nr_checkpoint.txt"};
    output << partial;
    output.close();
    ASSERT_TRUE(output.good());
    class FinalPass final : public FractalShark::ScopedFeatureFinderStudy {
    public:
        unsigned m_Passes{};
        void
        Record(const HpShark::FeatureFinderPassMeasurements &sample,
               uint64_t,
               uint64_t bits,
               uint32_t,
               uint32_t,
               uint64_t start,
               uint64_t completed,
               const mpf_complex &,
               const mpf_complex &,
               const mpf_complex &,
               const HDRFloat<double> &,
               const HDRFloat<double> &) override
        {
            ASSERT_EQ(start, 1u);
            ASSERT_EQ(completed, 2u);
            ASSERT_TRUE(bits == guarded);
            ASSERT_EQ(sample.Chunks, 1u);
            ++m_Passes;
        }
    } trace;
    const auto consumer = method == FeatureFinderBackend::GpuDirect ? FeatureFinderBackend::GpuNtt
                                                                    : FeatureFinderBackend::GpuDirect;
    // Match the menu path exactly. Squaring the original in-memory radius
    // can differ in guard bits from reading its serialized square. That
    // constitutes a different search key and correctly starts a new solve.
    FeatureFinderCheckpointData checkpoint{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(checkpoint));
    ASSERT_TRUE(checkpoint.phase == FeatureFinderCheckpointPhase::Final &&
                checkpoint.innerIteration == 1);
    ASSERT_EQ(checkpoint.diag.activePrecisionBits, guarded);
    FeatureSummary resumed{
        checkpoint.seedReal, checkpoint.seedImag, checkpoint.intrinsicRadius, FeatureFinderMode::PT};
    resumed.SetCandidate(checkpoint.seedReal,
                         checkpoint.seedImag,
                         checkpoint.period,
                         HDRFloat<double>{},
                         checkpoint.sqrRadius,
                         checkpoint.scaleExp2,
                         checkpoint.coordBits);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        resumed, consumer, true, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_EQ(trace.m_Passes, 1u);
    ASSERT_TRUE(resumed.GetFoundX() == feature.GetFoundX());
    ASSERT_TRUE(resumed.GetFoundY() == feature.GetFoundY());
}

void
WriteFeatureFinderScalar(std::ostream &output, mpf_srcptr value)
{
    constexpr auto limbBits = std::numeric_limits<mp_limb_t>::digits;
    const auto used = std::abs(value->_mp_size);
    const int64_t exponent = (static_cast<int64_t>(value->_mp_exp) - used) * limbBits;
    output << exponent << ' ' << value->_mp_size;
    for (int i = 0; i < used; ++i)
        output << ' ' << value->_mp_d[i];
    output << '\n';
}

// Record the actual solver's c, z, first derivative and HDR curvature for every pass.
// Never time the solve containing this file I/O as a performance trial. The internal
// intervals end before serialization and include the existing CUDA synchronizations.
class FeatureFinderPassEvidence final : public FractalShark::ScopedFeatureFinderStudy {
    std::ofstream m_Out;
    uint64_t m_Period;
    uint64_t m_GoalBits;
    uint64_t m_LastBits{};
    size_t m_Passes{};
    FeatureFinderBackend m_Backend;

public:
    FeatureFinderPassEvidence(const std::filesystem::path &directory,
                              uint64_t period,
                              uint64_t bits,
                              FeatureFinderBackend backend)
        : m_Out{directory / ("gpu-" + std::to_string(period) + "-" + std::to_string(bits) + ".passes")},
          m_Period{period}, m_GoalBits{bits}, m_Backend{backend}
    {
        ASSERT_TRUE(m_Out.good());
        ASSERT_TRUE(FractalShark::IsGpuFeatureFinderBackend(backend));
        const auto choice = backend == FeatureFinderBackend::GpuDirect ? "direct"
                            : backend == FeatureFinderBackend::GpuNtt  ? "ntt"
                                                                       : "auto";
        m_Out << "passes2 " << period << ' ' << bits << ' ' << std::numeric_limits<mp_limb_t>::digits
              << ' ' << choice << '\n';
    }

    void
    Record(const HpShark::FeatureFinderPassMeasurements &sample,
           uint64_t elapsedNs,
           uint64_t bits,
           uint32_t storage,
           uint32_t active,
           uint64_t start,
           uint64_t completed,
           const mpf_complex &parameter,
           const mpf_complex &value,
           const mpf_complex &slope,
           const HDRFloat<double> &curvatureReal,
           const HDRFloat<double> &curvatureImag) override
    {
        ASSERT_EQ(start, 0ull);
        ASSERT_EQ(completed, m_Period);
        // A pass after a guarded correction would be a second solve or
        // verification replay. All exported goals leave room for four limbs.
        if (m_Passes)
            ASSERT_EQ(m_LastBits, m_GoalBits);
        else
            ASSERT_EQ(bits, m_GoalBits);
        m_LastBits = bits;
        ASSERT_TRUE(sample.Chunks > 0 && sample.LaunchNs > 0);
        ASSERT_TRUE(sample.TablesNs + sample.SessionNs + sample.LaunchNs + sample.ProgressNs +
                        sample.PublicationNs <=
                    elapsedNs);
        const bool direct = sample.Arithmetic == HpShark::OrbitProduct::Complete;
        ASSERT_TRUE(direct || sample.Arithmetic == HpShark::OrbitProduct::Transform);
        ASSERT_TRUE(!direct ||
                    (!sample.ReusedTables && active <= HpShark::DirectConvolution::MaxActive));
        ASSERT_TRUE(m_Backend != FeatureFinderBackend::GpuDirect || direct);
        ASSERT_TRUE(m_Backend != FeatureFinderBackend::GpuNtt || !direct);
        m_Out << (direct ? "direct " : "ntt ") << m_Passes++ << ' ' << bits << ' ' << storage << ' '
              << active << ' ' << start << ' ' << completed << ' ' << sample.Chunks << ' '
              << sample.ReusedTables << ' ' << elapsedNs << ' ' << sample.TablesNs << ' '
              << sample.SessionNs << ' ' << sample.LaunchNs << ' ' << sample.ProgressNs << ' '
              << sample.PublicationNs << '\n';
        for (const auto *point : {&parameter, &value, &slope}) {
            WriteFeatureFinderScalar(m_Out, point->re);
            WriteFeatureFinderScalar(m_Out, point->im);
        }
        for (const auto &part : {curvatureReal, curvatureImag})
            m_Out << part.getExp() << ' ' << std::bit_cast<uint64_t>(part.getMantissa()) << '\n';
    }

    void
    Finish()
    {
        ASSERT_TRUE(m_Passes >= 2);
        ASSERT_EQ(m_LastBits, m_GoalBits + 4 * 32);
        m_Out << "end " << m_Passes << '\n';
        m_Out.close();
        ASSERT_TRUE(m_Out.good());
    }
};

// Export integer limbs rather than rounded decimal strings. Include the
// original seed and search radius so replay can check both root identity
// and membership independently of the native verification return value.
void
WriteRootEvidence(const std::filesystem::path &directory,
                  uint64_t period,
                  mp_bitcnt_t bits,
                  FeatureFinderBackend backend,
                  const HighPrecision &x,
                  const HighPrecision &y,
                  const HighPrecision &radius,
                  const mpf_complex &proposal,
                  const mpf_complex &comparison)
{
    std::filesystem::create_directories(directory);
    std::ofstream output(directory /
                         ((FractalShark::IsGpuFeatureFinderBackend(backend) ? "gpu-" : "cpu-") +
                          std::to_string(period) + "-" + std::to_string(bits) + ".root"));
    const auto write = [&](mpf_srcptr value) { WriteFeatureFinderScalar(output, value); };
    output << "root1 " << period << ' ' << bits << ' ' << std::numeric_limits<mp_limb_t>::digits << '\n';
    write(x.backend());
    write(y.backend());
    write(radius.backend());
    write(proposal.re);
    write(proposal.im);
    write(comparison.re);
    write(comparison.im);
    output.close();
    ASSERT_TRUE(output.good());
}

// Import the signed dyadics written by WriteRootEvidence without a
// decimal round trip. Reject a replay if the native precision cannot
// represent the recorded value exactly.
void
ReadFeatureFinderScalar(std::istream &input, mpf_ptr value)
{
    int64_t exponent{};
    int used{};
    ASSERT_TRUE(input >> exponent >> used);
    const auto precision = mpf_get_prec(value);
    const auto limit = static_cast<int64_t>(precision) + 4 * GMP_NUMB_BITS;
    ASSERT_TRUE(used >= -(limit / GMP_NUMB_BITS) && used <= limit / GMP_NUMB_BITS &&
                exponent >= -2 * limit && exponent <= 2 * limit);
    std::vector<mp_limb_t> words(std::abs(used));
    for (auto &word : words)
        ASSERT_TRUE(input >> word);
    HighPrecision full{0};
    full.precisionInBits(limit);
    mpz_t numerator;
    mpz_init(numerator);
    mpz_import(numerator, words.size(), -1, sizeof(mp_limb_t), 0, GMP_NAIL_BITS, words.data());
    if (used < 0)
        mpz_neg(numerator, numerator);
    mpf_set_z(full.backend(), numerator);
    mpz_clear(numerator);
    if (exponent < 0)
        mpf_div_2exp(full.backend(), full.backend(), -exponent);
    else
        mpf_mul_2exp(full.backend(), full.backend(), exponent);
    mpf_set(value, full.backend());
    ASSERT_EQ(mpf_cmp(value, full.backend()), 0);
}

// Price the two complete public host checks on identical recorded
// endpoints. A displaced proposal exercises a real, signed correction.
// The optional larger goal is a CPU-only extrapolation from a saved
// root, never reported as a GPU measurement at the new precision.
void
ReplayFeatureFinderEndpoint(const std::filesystem::path &path,
                            std::ostream &times,
                            std::ostream &answers,
                            mp_bitcnt_t extended)
{
    std::ifstream input{path};
    std::string tag;
    uint64_t period{};
    mp_bitcnt_t source{};
    int wordBits{};
    ASSERT_TRUE(input >> tag >> period >> source >> wordBits);
    ASSERT_TRUE(tag == "root1" && period && source && source <= 1'000'000);
    ASSERT_EQ(wordBits, std::numeric_limits<mp_limb_t>::digits);
    const auto goal = std::max(source, extended);
    MPIRPrecision precision{goal};
    ScopedMpfComplex seed{goal}, proposal{goal}, comparison{goal}, destination{goal};
    HighPrecision radius{0};
    ReadFeatureFinderScalar(input, seed.Value.re);
    ReadFeatureFinderScalar(input, seed.Value.im);
    ReadFeatureFinderScalar(input, radius.backend());
    ReadFeatureFinderScalar(input, proposal.Value.re);
    ReadFeatureFinderScalar(input, proposal.Value.im);
    ReadFeatureFinderScalar(input, comparison.Value.re);
    ReadFeatureFinderScalar(input, comparison.Value.im);
    ASSERT_TRUE(mpf_sgn(radius.backend()) > 0);
    const HighPrecision squared = radius * radius;
    const auto correct = [&](mpf_complex &point, bool (*cancel)()) {
        return FeatureFinderCertificate::CorrectAndVerify(
            point, seed.Value, period, goal, squared.backend(), cancel);
    };
    const auto verify = [&](const mpf_complex &point, FeatureFinderCertificate::Isolation isolation) {
        return FeatureFinderCertificate::VerifyRefinement(
            point, seed.Value, period, goal, squared.backend(), isolation, nullptr);
    };
    if (goal > source) {
        ASSERT_TRUE(correct(proposal.Value, nullptr) == FeatureFinderCertificate::Certificate::Verified);
        mpf_set(comparison.Value.re, proposal.Value.re);
        mpf_set(comparison.Value.im, proposal.Value.im);
    }
    const auto restore = [&](const mpf_complex &origin) {
        mpf_set(destination.Value.re, origin.re);
        mpf_set(destination.Value.im, origin.im);
    };
    const auto unchanged = [&](const mpf_complex &origin) {
        ASSERT_EQ(mpf_cmp(destination.Value.re, origin.re), 0);
        ASSERT_EQ(mpf_cmp(destination.Value.im, origin.im), 0);
    };
    // Cancellation at the first poll and after the last scan iteration
    // must both leave the caller's point untouched.
    restore(proposal.Value);
    ASSERT_TRUE(correct(destination.Value, [] { return true; }) ==
                FeatureFinderCertificate::Certificate::Cancelled);
    unchanged(proposal.Value);
    static thread_local uint64_t polls;
    polls = (period + 63) / 64;
    ASSERT_TRUE(correct(destination.Value, [] { return polls-- == 0; }) ==
                FeatureFinderCertificate::Certificate::Cancelled);
    unchanged(proposal.Value);

    const auto timed = [&](const char *name, const auto &prepare, const auto &invoke) {
        // Repeat very short checks so the timer and scheduler do not
        // dominate. Exclude all I/O, reconstruction and point setup.
        int runs = 0;
        std::chrono::steady_clock::duration elapsed{};
        do {
            prepare();
            const auto before = std::chrono::steady_clock::now();
            const auto result = invoke();
            elapsed += std::chrono::steady_clock::now() - before;
            ASSERT_TRUE(result == FeatureFinderCertificate::Certificate::Verified);
            ++runs;
        } while (elapsed < std::chrono::milliseconds(12) && runs < 500);
        times << path.stem().string() << ' ' << period << ' ' << source << ' ' << goal << ' ' << name
              << ' ' << runs << ' '
              << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
        answers << period << ' ' << goal << ' ' << name << '\n';
        WriteFeatureFinderScalar(answers, destination.Value.re);
        WriteFeatureFinderScalar(answers, destination.Value.im);
        times.flush();
        ASSERT_TRUE(times.good() && answers.good());
    };
    // A small dyadic step in the imaginary direction covers real-axis
    // endpoints as well as general complex multiplication.
    HighPrecision shift{1};
    mpf_div_2exp(shift.backend(), shift.backend(), (goal + 1) / 2 + 192);
    timed(
        "correct",
        [&] {
            restore(proposal.Value);
            mpf_add(destination.Value.im, destination.Value.im, shift.backend());
        },
        [&] { return correct(destination.Value, nullptr); });
    ASSERT_TRUE(
        FeatureFinderCertificate::Verify(destination.Value, comparison.Value, period, goal, nullptr) ==
        FeatureFinderCertificate::Certificate::Verified);
    timed(
        "region",
        [&] { restore(proposal.Value); },
        [&] { return verify(destination.Value, FeatureFinderCertificate::Isolation::SearchRegion); });
    timed(
        "recovered",
        [&] { restore(proposal.Value); },
        [&] { return verify(destination.Value, FeatureFinderCertificate::Isolation::RecoveredRoot); });
    unchanged(proposal.Value);
    // A correct endpoint for p cannot be certified as a least-period 2p root.
    ASSERT_TRUE(FeatureFinderCertificate::CorrectAndVerify(
                    destination.Value, seed.Value, period * 2, goal, squared.backend(), nullptr) ==
                FeatureFinderCertificate::Certificate::Inconclusive);
    unchanged(proposal.Value);
}

// Recreate a Phase A candidate from the actual View 31 viewport. The
// viewport center is not itself a refinement seed. Run the expensive
// search only in the expanded Newton suite.
void
CheckView31Refinement(FeatureFinderBackend backend)
{
    constexpr mp_bitcnt_t reportedBits = 5010;
    constexpr uint64_t period = 452276;
    MPIRPrecision precision{reportedBits};
    constexpr size_t side = 1200;
    Fractal camera(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(31, false);
    camera.ResetDimensions(side, side, 1);
    camera.SetNumIterations<uint64_t>(period + 1);
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    FeatureFinderOrchestrator search{camera};
    search.TryFindPeriodicPoint(side / 2, side / 2, FeatureFinderMode::PTScan);
    const auto &features = search.GetFeatureSummaries();
    const auto match = std::find_if(features.begin(), features.end(), [](const auto &candidate) {
        return candidate->HasCandidate() && candidate->GetCandidate()->period == period;
    });
    ASSERT_TRUE(match != features.end());
    auto &feature = **match;
    // Phase A selects the precision from the local scale. The grid
    // can hit another center of the same period as the original click.
    const auto bits = feature.GetCandidate()->mpfPrecBits;
    ASSERT_TRUE(bits >= reportedBits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, backend, false, FeatureFinderCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.IsHierarchical(), backend == FeatureFinderBackend::HierarchicalReturnMap);
    if (feature.IsHierarchical()) {
        const auto &stats = *feature.GetHierarchicalStats();
        ASSERT_TRUE(stats.Skipped > period && stats.ShiftedJumps);
        ASSERT_EQ(stats.ReplayedSteps, 0u);
        ASSERT_EQ(stats.Updates() + stats.Skipped, period * stats.MainPasses + stats.ValidationSteps);
        // The nested returns amortize a spare diagonal over the shorter
        // prefixes. Count arithmetic work independently of machine speed.
        ASSERT_TRUE(stats.SharedFits && stats.PromotedFits && stats.DeferredFits);
        ASSERT_TRUE(stats.TrainingSteps < period / 8);
    }
    ASSERT_EQ(feature.GetPeriod(), period);
    FeatureFinderCheckpointData complete{};
    ASSERT_TRUE(feature.IsHierarchical()
                    ? FeatureFinderHierarchical::ReadHierarchicalCheckpoint(complete, backend)
                    : ReadFullFeatureFinderCheckpoint(complete));
    ASSERT_TRUE(complete.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_FALSE(complete.diag.fullPrecisionRecovery);
    ASSERT_EQ(complete.coordBits, bits);
    // Independent replay of the published coordinate at higher precision.
    // Check |F/D| <= 2^-P. This does not claim a least-period certificate.
    const mp_bitcnt_t verifyBits = bits + 320;
    ScopedMpfComplex c{verifyBits}, z{verifyBits}, d{verifyBits};
    mpf_set(c.Value.re, feature.GetFoundX().backend());
    mpf_set(c.Value.im, feature.GetFoundY().backend());
    HDRFloat<double> hRe{}, hIm{};
    ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                             c.Value,
                                             period,
                                             z.Value,
                                             d.Value,
                                             hRe,
                                             hIm,
                                             verifyBits,
                                             verifyBits),
              period);
    ASSERT_TRUE(std::isfinite(hRe.getMantissa()) && std::isfinite(hIm.getMantissa()));
    HighPrecision numer{0}, denom{0}, t1{0}, t2{0};
    mpf_complex_norm(numer.backend(), z.Value, t1.backend(), t2.backend());
    mpf_complex_norm(denom.backend(), d.Value, t1.backend(), t2.backend());
    ASSERT_TRUE(mpf_sgn(denom.backend()) > 0);
    mpf_mul_2exp(numer.backend(), numer.backend(), 2 * bits);
    ASSERT_TRUE(numer <= denom);

    // Separate the numerical result from the cost of proving uniqueness.
    // Use the same root and the same input radius in both checks. A wide
    // disk may include several centers, even when the local disk isolates
    // the desired one. The independent check below is stronger than the solver's stopping rule.
    const auto &candidate = *feature.GetCandidate();
    ScopedMpfComplex seed{bits};
    mpf_set(seed.Value.re, candidate.cX_hp.backend());
    mpf_set(seed.Value.im, candidate.cY_hp.backend());
    const auto checkDisk = [&](FeatureFinderCertificate::Isolation isolation) {
        return FeatureFinderCertificate::VerifyRefinement(
            c.Value, seed.Value, period, bits, candidate.sqrRadius_hp.backend(), isolation, nullptr);
    };
    const auto wide = checkDisk(FeatureFinderCertificate::Isolation::SearchRegion);
    const auto local = checkDisk(FeatureFinderCertificate::Isolation::RecoveredRoot);
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "View 31 verified on search disk="
        << (wide == FeatureFinderCertificate::Certificate::Verified)
        << ", local disk=" << (local == FeatureFinderCertificate::Certificate::Verified);
    ASSERT_TRUE(local == FeatureFinderCertificate::Certificate::Verified);
}

// The period-1024 regression runs on both MPIR backends in normal tests.
// Opt in to the full sweep and the longer cooperative GPU runs.
void
CheckFeatureFinderRefinementStudy(FeatureFinderBackend backend)
{
    const bool expanded = Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value();
    const bool compareBackends = backend != FeatureFinderBackend::CpuST;
    const auto &options = TestFramework::CurrentOptions();
    const bool evidence = options.ExportCpuProofTraces;
    const bool wide = Platform::EnvironmentVariable("FS_NEWTON_WIDE").has_value();
    ASSERT_TRUE(!evidence || !options.OutputDirectory.empty());
    const auto directory =
        evidence ? std::filesystem::absolute(options.OutputDirectory) : std::filesystem::path{};
    RenderTests::ScopedDirectory scratch{compareBackends ? "GpuReferenceEndpoint_FixedWidthViewFive"
                                                         : "NewtonCertificate_MpirCenters"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    // Include a complex non-power-of-two period and the real doubling
    // sequence. The decimal seeds are guesses. Each result is checked
    // independently with the full-width MPIR comparison certificate.
    const auto compare = [&](uint64_t period,
                             mp_bitcnt_t bits,
                             const char *real,
                             const char *imag,
                             const char *width,
                             int scale) {
        MPIRPrecision precision{bits};
        const HighPrecision x{real}, y{imag}, radius{width};
        ScopedMpfComplex proposal{bits}, cpu{bits};
        const auto run = [&](FeatureFinderBackend method, mpf_complex &point) {
            FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
            feature.SetCandidate(x, y, period, HDRFloat<double>{}, radius * radius, scale, bits);
            const auto start = std::chrono::steady_clock::now();
            const bool ok = finder.RefinePeriodicPoint_HighPrecision(
                feature, method, true, FeatureFinderCheckpointSavePolicy::PreserveExisting);
            const auto solved = std::chrono::steady_clock::now();
            ASSERT_TRUE(ok);
            ASSERT_EQ(feature.GetPeriod(), period);
            mpf_set(point.re, feature.GetFoundX().backend());
            mpf_set(point.im, feature.GetFoundY().backend());
            return solved - start;
        };
        if (evidence) {
            // Global Auto is a per-candidate decision. A valid CPU solve
            // has no GPU passes, while both forced GPU engines do.
            const auto selected =
                backend == FeatureFinderBackend::Auto
                    ? FractalShark::SelectFeatureFinderBackend(
                          period, bits, true, FractalShark::Platform::LogicalProcessorCount())
                    : backend;
            if (FractalShark::IsGpuFeatureFinderBackend(selected)) {
                std::filesystem::create_directories(directory);
                FeatureFinderPassEvidence passes{directory, period, bits, selected};
                run(backend, proposal.Value);
                passes.Finish();
            } else {
                run(backend, proposal.Value);
            }
            run(selected == FeatureFinderBackend::CpuST ? FeatureFinderBackend::CpuMT
                                                        : FeatureFinderBackend::CpuST,
                cpu.Value);
            ASSERT_TRUE(
                FeatureFinderCertificate::Verify(proposal.Value, cpu.Value, period, bits, nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
            WriteRootEvidence(
                directory, period, bits, selected, x, y, radius, proposal.Value, cpu.Value);
            return;
        }
        if (compareBackends && !expanded) {
            // Exercise the production dispatcher in ordinary GPU tests.
            // The independent MPIR check covers the point, accuracy and
            // least period without enabling the optional timing trials.
            run(backend, proposal.Value);
            run(FeatureFinderBackend::CpuST, cpu.Value);
            ASSERT_TRUE(
                FeatureFinderCertificate::Verify(proposal.Value, cpu.Value, period, bits, nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
            return;
        }
        if (compareBackends) {
            // Use the same disk for the entire rotation. Preparing its fixed
            // center is test setup. Every measured result, including CpuST,
            // pays for its own independent interval check, outside the solver.
            run(FeatureFinderBackend::CpuST, cpu.Value);
            ScopedMpfComplex origin{bits};
            mpf_set(origin.Value.re, x.backend());
            mpf_set(origin.Value.im, y.backend());
            const HighPrecision square = radius * radius;
            const auto timed = [&](FeatureFinderBackend method) {
                const auto elapsed = run(method, proposal.Value);
                const auto start = std::chrono::steady_clock::now();
                const auto verdict = FeatureFinderCertificate::VerifyRecoveryPair(
                    proposal.Value, cpu.Value, origin.Value, period, bits, square.backend(), nullptr);
                const auto check = std::chrono::steady_clock::now() - start;
                ASSERT_TRUE(verdict == FeatureFinderCertificate::Certificate::Verified);
                const auto micros = [](auto interval) {
                    return std::chrono::duration_cast<std::chrono::microseconds>(interval).count();
                };
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "Refinement period=" << period << " bits=" << bits
                    << " backend=" << static_cast<int>(method)
                    << " success=1 solver_us=" << micros(elapsed)
                    << " additional_check_us=" << micros(check)
                    << " total_us=" << micros(elapsed + check);
            };
            // Trial zero warms all paths. Rotate the remaining three trials so every
            // backend sees the same number of first, middle and last positions.
            const std::array methods{backend, FeatureFinderBackend::CpuST, FeatureFinderBackend::CpuMT};
            for (size_t trial = 0; trial <= methods.size(); ++trial) {
                FractalShark::Log::LogLine(__FILE__, __LINE__) << "Refinement trial=" << trial;
                for (size_t index = 0; index < methods.size(); ++index)
                    timed(methods[(trial + index) % methods.size()]);
            }
            return;
        }
        run(backend, proposal.Value);

        // On the real doubling center, the final MPIR subtraction can
        // discard a carry at the requested fractional precision. Check the
        // published coordinates of both CPU paths on one isolating disk.
        if (period == 1024) {
            run(FeatureFinderBackend::CpuMT, cpu.Value);
            ASSERT_TRUE(
                FeatureFinderCertificate::Verify(proposal.Value, cpu.Value, period, bits, nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
        }

        // Compare both radius recurrences at the same MPIR endpoint, grid,
        // and tight disk. Exclude the CPU solve from both scan timings.
        ScopedMpfComplex seed{bits};
        mpf_set(seed.Value.re, x.backend());
        mpf_set(seed.Value.im, y.backend());
        const HighPrecision squared = radius * radius;
        const auto start = std::chrono::steady_clock::now();
        const auto exact =
            FeatureFinderCertificate::Verify(proposal.Value, proposal.Value, period, bits, nullptr);
        const auto middle = std::chrono::steady_clock::now();
        const auto shortNorm = FeatureFinderCertificate::VerifyRefinement(
            proposal.Value,
            seed.Value,
            period,
            bits,
            squared.backend(),
            FeatureFinderCertificate::Isolation::RecoveredRoot,
            nullptr);
        const auto end = std::chrono::steady_clock::now();
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "MPIR certificate period=" << period << " bits=" << bits << " exact_us="
            << std::chrono::duration_cast<std::chrono::microseconds>(middle - start).count()
            << " bounded_us="
            << std::chrono::duration_cast<std::chrono::microseconds>(end - middle).count();
        ASSERT_TRUE(exact == FeatureFinderCertificate::Certificate::Verified);
        ASSERT_TRUE(shortNorm == exact);
    };
    if (wide && expanded && compareBackends) {
        // Check fixed-width evaluation for both real and complex seeds.
        constexpr mp_bitcnt_t firstGoal = 48 * 1024, secondGoal = 80 * 1024;
        for (const auto goal : {firstGoal, secondGoal})
            compare(43, goal, "-0.7431325047313953", "0.1317911288697174", "1e-12", -40);
        compare(1024, firstGoal, "-1.40115478254661784121861253772186469868", "0", "1e-28", -93);
        // Both forced engines must cover the same two widths as GPU Auto
        // to measure the table setup / sustained arithmetic crossover.
        compare(1024, 90'112, "-1.4011547825466178412186125", "0", "1e-23", -76);
        compare(1024, 98'304, "-1.40115478254661784121861254", "0", "1e-23", -76);
        return;
    }
    // Direct and global Auto bracket the host/device decision. Test
    // both a real and a complex center, since the CPU cost can differ
    // even at the same requested precision. The forced NTT and GPU Auto
    // controls still run the common panel and the wide comparison.
    const bool hostCrossover = expanded && (backend == FeatureFinderBackend::GpuDirect ||
                                            backend == FeatureFinderBackend::Auto);
    if (expanded || !compareBackends) {
        for (const mp_bitcnt_t bits : {6144u, 7168u, 8192u, 10'240u, 12'288u, 16'384u}) {
            if (bits == 8192 || hostCrossover)
                compare(1024, bits, "-1.40115478254661784121861253772186469868", "0", "1e-28", -93);
        }
        if (!expanded)
            return;
        if (!compareBackends) {
            CheckView31Refinement(FeatureFinderBackend::Auto);
            compare(2, 512, "-0.9999", "0", "0.01", -6);
        }
        compare(43, 512, "-0.7431325047313953", "0.1317911288697174", "1e-12", -40);
        compare(256, 4096, "-1.40114632582694617864728823871260634766", "0", "1e-28", -93);
    } else if (backend != FeatureFinderBackend::GPU) {
        compare(43, 8192, "-0.7431325047313953", "0.1317911288697174", "1e-12", -40);
        return;
    }
    for (const mp_bitcnt_t bits : {512u, 6144u, 8192u, 10'240u, 12'288u}) {
        if (bits != 8192 && !(bits == 512 ? expanded : hostCrossover))
            continue;
        compare(16045,
                bits,
                "-0.54820574807047570845821256754673302937669927462288245382444483459499599968089"
                "529129972505947379718",
                "-0.57757083890360384280510898220185055867555172845825531715837895289573690983215"
                "542361901805676878083",
                "4.014441478963416e-45",
                -148);
    }
}

const bool registeredGpuRefinement = [] {
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_GlobalAuto",
        [] { CheckFeatureFinderRefinementStudy(FeatureFinderBackend::Auto); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_ForcedNtt",
        [] { CheckFeatureFinderRefinementStudy(FeatureFinderBackend::GpuNtt); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_FixedWidthViewFive",
        [] { CheckFeatureFinderRefinementStudy(FeatureFinderBackend::GPU); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_ColumnRefinement",
        [] { CheckFeatureFinderRefinementStudy(FeatureFinderBackend::GpuDirect); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_FeatureFinderPeriodTwo",
        [] {
            for (const auto backend : {FeatureFinderBackend::GPU,
                                       FeatureFinderBackend::GpuDirect,
                                       FeatureFinderBackend::GpuNtt})
                CheckGpuFeatureFinderRefinesPeriodTwo(backend);
        },
        true,
        "",
        false);
    return true;
}();
} // namespace

// Opt-in replay of an out-of-region checkpoint. Use a copy in the test
// directory to exercise the actual reader. Only the Phase A seed, its
// precision and its original search disk may enter the subsequent fresh run.
TEST(NewtonCheckpoint_FreshCpuReplay)
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return;
    const auto input = std::filesystem::absolute(options.OutputDirectory) / "rejected-seed.txt";
    if (!std::filesystem::is_regular_file(input))
        return;
    RenderTests::ScopedDirectory scratch{"NewtonCheckpoint_FreshCpuReplay"};
    const std::filesystem::path checkpoint{"nr_checkpoint.txt"};
    ASSERT_TRUE(std::filesystem::copy_file(input, checkpoint));
    FeatureFinderCheckpointData source{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(source));
    const auto bits = source.coordBits;
    MPIRPrecision precision{bits};
    ASSERT_TRUE(mpf_get_prec(source.seedReal.backend()) >= bits);
    ASSERT_TRUE(mpf_get_prec(source.seedImag.backend()) >= bits);
    const auto dx = source.centerReal - source.seedReal;
    const auto dy = source.centerImag - source.seedImag;
    ASSERT_TRUE(dx * dx + dy * dy > source.sqrRadius);

    // One budget covers both the numerical solve and the independent
    // integer disk check. Stop through the normal poll, so a long solve
    // can save a valid partial orbit in the isolated directory.
    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::hours{4};
    AbortMonitor abort{false};
    std::jthread timeout{[&](std::stop_token stop) {
        std::condition_variable_any timer;
        std::mutex mutex;
        std::unique_lock lock{mutex};
        timer.wait_until(lock, stop, deadline, [] { return false; });
        if (!stop.stop_requested())
            abort.SetStopCalculating(true);
    }};
    const auto seconds = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{
        source.seedReal, source.seedImag, source.intrinsicRadius, FeatureFinderMode::Direct};
    feature.SetCandidate(source.seedReal,
                         source.seedImag,
                         source.period,
                         HDRFloat<double>{},
                         source.sqrRadius,
                         source.scaleExp2,
                         bits);
    feature.SetNumIterationsAtFind(source.numIterationsAtFind);
    ASSERT_FALSE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::CpuMT,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(feature.IsRefined());
    ASSERT_FALSE(abort.GetStopCalculating());
    std::filesystem::rename(checkpoint, "rejected-copy.txt");
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Fresh CPU MT from original seed, period=" << source.period << " bits=" << bits;
    const bool solved = finder.RefinePeriodicPoint_HighPrecision(
        feature, FeatureFinderBackend::CpuMT, false, FeatureFinderCheckpointSavePolicy::Save);
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "CPU MT solved=" << solved << " elapsed_s=" << seconds()
        << " cancelled=" << abort.GetStopCalculating();
    ASSERT_TRUE(solved && feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), source.period);
    FeatureFinderCheckpointData completed{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(completed));
    ASSERT_TRUE(completed.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(completed.coordBits, bits);
    ASSERT_EQ(completed.period, source.period);
    ASSERT_TRUE(completed.seedReal == source.seedReal && completed.seedImag == source.seedImag);
    ASSERT_TRUE(completed.sqrRadius == source.sqrRadius);

    // Capture the actual fresh result before constructing the headless
    // camera. The camera initializes its own view at startup precision.
    ScopedMpfComplex seed{bits}, answer{bits}, resumed{bits};
    mpf_set(seed.Value.re, source.seedReal.backend());
    mpf_set(seed.Value.im, source.seedImag.backend());
    mpf_set(answer.Value.re, feature.GetFoundX().backend());
    mpf_set(answer.Value.im, feature.GetFoundY().backend());
    ASSERT_EQ(mpf_cmp(answer.Value.re, feature.GetFoundX().backend()), 0);
    ASSERT_EQ(mpf_cmp(answer.Value.im, feature.GetFoundY().backend()), 0);
    // Exercise the same completed-file path as the menu. A successful
    // fresh solve alone cannot rule out loss in serialization or resume.
    {
        Fractal camera{96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
        camera.GetRenderPool()->Drain();
        FeatureFinderOrchestrator orchestrator{camera};
        orchestrator.SetFeatureFinderBackend(FeatureFinderBackend::CpuMT);
        ASSERT_TRUE(orchestrator.ResumeFromCheckpoint());
        const auto &published = orchestrator.GetFeatureSummaries();
        ASSERT_EQ(published.size(), 1u);
        const auto &root = *published.front();
        ASSERT_TRUE(root.IsRefined());
        ASSERT_EQ(root.GetPeriod(), source.period);
        ASSERT_TRUE(root.GetFoundX() == completed.centerReal &&
                    root.GetFoundY() == completed.centerImag);
        mpf_set(resumed.Value.re, root.GetFoundX().backend());
        mpf_set(resumed.Value.im, root.GetFoundY().backend());
        ASSERT_EQ(mpf_cmp(resumed.Value.re, root.GetFoundX().backend()), 0);
        ASSERT_EQ(mpf_cmp(resumed.Value.im, root.GetFoundY().backend()), 0);
    }
    const bool identical = mpf_cmp(answer.Value.re, resumed.Value.re) == 0 &&
                           mpf_cmp(answer.Value.im, resumed.Value.im) == 0;
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Completed checkpoint resumed, identical coordinates=" << identical
        << " elapsed_s=" << seconds();

    // One independent integer orbit checks both proposals against a
    // common local disk, including containment, all proper divisors and
    // the requested correction bound. Decimal round trips may change
    // low bits without changing the root.
    const auto verdict =
        FeatureFinderCertificate::VerifyRecoveryPair(resumed.Value,
                                                     answer.Value,
                                                     seed.Value,
                                                     source.period,
                                                     bits,
                                                     source.sqrRadius.backend(),
                                                     AbortMonitor::GetStopCalculatingGlobal);
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Independent common certificate verified="
        << (verdict == FeatureFinderCertificate::Certificate::Verified)
        << " cancelled=" << (verdict == FeatureFinderCertificate::Certificate::Cancelled)
        << " elapsed_s=" << seconds();
    ASSERT_TRUE(verdict == FeatureFinderCertificate::Certificate::Verified);
}

// Use both an old rejected checkpoint and a known good completed file
// as sources of a *seed*. The timed solve must never load either orbit.
// The separate check can certify a repeated exact dyadic result once.
namespace {
std::filesystem::path
FeatureFinderSeedDirectory()
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return {};
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    return std::filesystem::is_regular_file(directory / "study-seed.txt") ? directory
                                                                          : std::filesystem::path{};
}

void
ReadStudyCheckpoint(const std::filesystem::path &path, FeatureFinderCheckpointData &data)
{
    const std::filesystem::path checkpoint{"nr_checkpoint.txt"};
    ASSERT_TRUE(std::filesystem::copy_file(path, checkpoint));
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(data));
    std::filesystem::rename(checkpoint, path.filename());
}

// Preserve the raw dyadic coordinates. Decimal checkpoint serialization
// can change guard bits and is tested separately by the menu resume path.
void
WriteFeatureFinderAnswer(const std::filesystem::path &path,
                         const FeatureFinderCheckpointData &source,
                         const FeatureSummary &feature)
{
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), source.period);
    std::ofstream answer{path};
    answer << source.period << ' ' << source.coordBits << '\n';
    WriteFeatureFinderScalar(answer, source.seedReal.backend());
    WriteFeatureFinderScalar(answer, source.seedImag.backend());
    WriteFeatureFinderScalar(answer, source.sqrRadius.backend());
    WriteFeatureFinderScalar(answer, feature.GetFoundX().backend());
    WriteFeatureFinderScalar(answer, feature.GetFoundY().backend());
    answer.close();
    ASSERT_TRUE(answer.good());
}

// A saved main or complete checkpoint supplies only the original search geometry.
// Never resume its iterate. Global Auto with GPU availability disabled is the CPU
// control. GPU Auto must choose between the two device engines for every pass.
void
SolveFeatureFinderSeed(FeatureFinderBackend requested)
{
    const auto directory = FeatureFinderSeedDirectory();
    if (directory.empty())
        return;
    RenderTests::ScopedDirectory scratch{"NewtonCheckpoint_SolveSeed"};
    FeatureFinderCheckpointData source{};
    ReadStudyCheckpoint(directory / "study-seed.txt", source);
    const auto bits = source.coordBits;
    MPIRPrecision precision{bits};
    const bool gpu = FractalShark::IsGpuFeatureFinderBackend(requested);
    const auto backend =
        gpu ? requested
            : FractalShark::SelectFeatureFinderBackend(
                  source.period, bits, false, FractalShark::Platform::LogicalProcessorCount());
    ASSERT_EQ(FractalShark::IsGpuFeatureFinderBackend(backend), gpu);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    FeatureSummary feature{
        source.seedReal, source.seedImag, source.intrinsicRadius, FeatureFinderMode::Direct};
    feature.SetCandidate(source.seedReal,
                         source.seedImag,
                         source.period,
                         HDRFloat<double>{},
                         source.sqrRadius,
                         source.scaleExp2,
                         bits);
    feature.SetNumIterationsAtFind(source.numIterationsAtFind);
    ASSERT_FALSE(std::filesystem::exists("nr_checkpoint.txt"));
    const auto solve = [&] {
        ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
            feature, backend, gpu, FeatureFinderCheckpointSavePolicy::Save));
        ASSERT_TRUE(feature.IsRefined());
    };
    std::chrono::steady_clock::duration elapsed{};
    if (gpu) {
        FeatureFinderPassEvidence passes{directory, source.period, bits, backend};
        solve();
        passes.Finish();
    } else {
        const auto start = std::chrono::steady_clock::now();
        solve();
        elapsed = std::chrono::steady_clock::now() - start;
    }
    ASSERT_EQ(feature.GetPeriod(), source.period);
    FeatureFinderCheckpointData completed{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(completed));
    ASSERT_TRUE(completed.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(completed.coordBits, bits);
    ASSERT_EQ(completed.period, source.period);
    ASSERT_TRUE(completed.seedReal == source.seedReal && completed.seedImag == source.seedImag);
    ASSERT_TRUE(completed.sqrRadius == source.sqrRadius);
    WriteFeatureFinderAnswer(directory / (gpu ? "gpu-answer.txt" : "cpu-answer.txt"), source, feature);
    auto message = FractalShark::Log::LogLine(__FILE__, __LINE__);
    message << (gpu ? "Fresh GPU" : "Fresh CPU") << " solve period=" << source.period << " bits=" << bits
            << " backend=" << static_cast<int>(backend) << " iteration=" << completed.iteration;
    if (!gpu)
        message << " solver_us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
}

// Keep a separate output directory per run so that replay never replaces the
// raw CPU answer. Certification can proceed on the CPU after releasing CUDA.
const bool registeredGpuSeeds = [] {
    for (const auto &[name, backend] :
         {std::pair{"GpuNewtonSeed_Direct", FeatureFinderBackend::GpuDirect},
          std::pair{"GpuNewtonSeed_NTT", FeatureFinderBackend::GpuNtt},
          std::pair{"GpuNewtonSeed_Auto", FeatureFinderBackend::GPU}}) {
        TestFramework::RegisterCase(
            name,
            [name, backend] {
                // General GPU runs do not carry an external checkpoint. An
                // explicitly selected replay must never report an empty pass.
                const auto &options = TestFramework::CurrentOptions();
                if (std::ranges::find(options.Filters, name) != options.Filters.end())
                    ASSERT_FALSE(FeatureFinderSeedDirectory().empty());
                SolveFeatureFinderSeed(backend);
            },
            true,
            "",
            false);
    }
    return true;
}();
} // namespace

TEST(NewtonCheckpoint_SolveSeed) { SolveFeatureFinderSeed(FeatureFinderBackend::Auto); }

// A partial orbit exercises the application's real resume path. Keep
// its timing out of the fresh-solve comparison even for identical seeds.
TEST(NewtonCheckpoint_ResumeSeed)
{
    const auto directory = FeatureFinderSeedDirectory();
    if (directory.empty())
        return;
    RenderTests::ScopedDirectory scratch{"NewtonCheckpoint_ResumeSeed"};
    FeatureFinderCheckpointData source{};
    ReadStudyCheckpoint(directory / "study-seed.txt", source);
    ASSERT_TRUE(source.phase != FeatureFinderCheckpointPhase::Complete && source.innerIteration > 0);
    std::filesystem::rename("study-seed.txt", "nr_checkpoint.txt");
    MPIRPrecision precision{source.coordBits};
    Fractal camera{96, 60, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    FeatureFinderOrchestrator search{camera};
    search.SetFeatureFinderBackend(FeatureFinderBackend::Auto);
    ASSERT_TRUE(search.ResumeFromCheckpoint());
    ASSERT_EQ(search.GetFeatureSummaries().size(), 1u);
    FeatureFinderCheckpointData completed{};
    ASSERT_TRUE(ReadFullFeatureFinderCheckpoint(completed));
    ASSERT_TRUE(completed.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(completed.coordBits, source.coordBits);
    ASSERT_TRUE(completed.seedReal == source.seedReal && completed.seedImag == source.seedImag);
    ASSERT_TRUE(completed.sqrRadius == source.sqrRadius);
    WriteFeatureFinderAnswer(
        directory / "cpu-answer.txt", source, *search.GetFeatureSummaries().front());
}

namespace {
// The search radius squared can be of order 2^(-2P) with a P-bit significand.
// Its raw limb shift then approaches -3P. Decode on the double-width grid.
void
ReadFeatureFinderAnswer(const std::filesystem::path &path,
                        const FeatureFinderCheckpointData &source,
                        mpf_complex &point)
{
    std::ifstream input{path};
    uint64_t period{};
    mp_bitcnt_t requested{};
    ASSERT_TRUE(input >> period >> requested);
    ASSERT_EQ(period, source.period);
    ASSERT_EQ(requested, source.coordBits);
    ScopedMpfComplex seed{requested};
    HighPrecision squared{HighPrecision::SetPrecision::True, 2 * requested};
    ReadFeatureFinderScalar(input, seed.Value.re);
    ReadFeatureFinderScalar(input, seed.Value.im);
    ReadFeatureFinderScalar(input, squared.backend());
    ASSERT_EQ(mpf_cmp(seed.Value.re, source.seedReal.backend()), 0);
    ASSERT_EQ(mpf_cmp(seed.Value.im, source.seedImag.backend()), 0);
    ASSERT_TRUE(squared == source.sqrRadius);
    ReadFeatureFinderScalar(input, point.re);
    ReadFeatureFinderScalar(input, point.im);
    ASSERT_TRUE((input >> std::ws).eof());
}

void
CheckFeatureFinderSeed(bool gpu)
{
    const auto directory = FeatureFinderSeedDirectory();
    if (directory.empty())
        return;
    RenderTests::ScopedDirectory scratch{"NewtonCheckpoint_CheckSeed"};
    FeatureFinderCheckpointData source{}, known{};
    ReadStudyCheckpoint(directory / "study-seed.txt", source);
    ReadStudyCheckpoint(directory / "verified-center.txt", known);
    const auto bits = source.coordBits;
    MPIRPrecision precision{bits};
    ASSERT_TRUE(known.phase == FeatureFinderCheckpointPhase::Complete);
    ASSERT_EQ(known.period, source.period);
    ASSERT_EQ(known.coordBits, bits);
    ASSERT_TRUE(known.seedReal == source.seedReal && known.seedImag == source.seedImag);
    ASSERT_TRUE(known.sqrRadius == source.sqrRadius);

    ScopedMpfComplex seed{bits}, proposal{bits}, reference{bits};
    mpf_set(seed.Value.re, source.seedReal.backend());
    mpf_set(seed.Value.im, source.seedImag.backend());
    // The second argument to VerifyRecoveryPair sets the disk center. Both
    // device engines must use the same exact CPU answer, including guard bits.
    ReadFeatureFinderAnswer(directory / "cpu-answer.txt", source, reference.Value);
    if (gpu) {
        ReadFeatureFinderAnswer(directory / "gpu-answer.txt", source, proposal.Value);
    } else {
        mpf_set(proposal.Value.re, known.centerReal.backend());
        mpf_set(proposal.Value.im, known.centerImag.backend());
        ASSERT_EQ(mpf_cmp(proposal.Value.re, known.centerReal.backend()), 0);
        ASSERT_EQ(mpf_cmp(proposal.Value.im, known.centerImag.backend()), 0);
    }
    // One independent interval orbit encloses both centers on a common
    // disk, excludes proper divisors and checks both final corrections.
    const auto verdict =
        FeatureFinderCertificate::VerifyRecoveryPair(proposal.Value,
                                                     reference.Value,
                                                     seed.Value,
                                                     source.period,
                                                     bits,
                                                     source.sqrRadius.backend(),
                                                     AbortMonitor::GetStopCalculatingGlobal);
    ASSERT_TRUE(verdict == FeatureFinderCertificate::Certificate::Verified);
}
} // namespace

TEST(NewtonCheckpoint_CheckSeed) { CheckFeatureFinderSeed(false); }
TEST(NewtonCheckpoint_CheckGpuSeed)
{
    const auto &options = TestFramework::CurrentOptions();
    if (std::ranges::find(options.Filters, "NewtonCheckpoint_CheckGpuSeed") != options.Filters.end())
        ASSERT_FALSE(FeatureFinderSeedDirectory().empty());
    CheckFeatureFinderSeed(true);
}

namespace {
// Round the parameter, not the residual, to a specified significand width.
// MPIR itself allocates whole limbs plus guard space. In particular its
// requested precision alone cannot distinguish 22293 bits from 22294.
void
RoundStudySeed(mpf_ptr out, mpf_srcptr x, mp_bitcnt_t bits)
{
    if (!mpf_sgn(x)) {
        mpf_set_ui(out, 0);
        return;
    }
    long exponent{};
    (void)mpf_get_d_2exp(&exponent, x);
    ASSERT_TRUE(exponent < int64_t(bits));
    const auto shift = static_cast<mp_bitcnt_t>(int64_t(bits) - exponent);
    HighPrecision scaled{0}, fraction{0};
    mpf_abs(scaled.backend(), x);
    mpf_mul_2exp(scaled.backend(), scaled.backend(), shift);
    mpz_t whole;
    mpz_init(whole);
    mpz_set_f(whole, scaled.backend());
    mpf_set_z(out, whole);
    mpf_sub(fraction.backend(), scaled.backend(), out);
    mpf_mul_2exp(fraction.backend(), fraction.backend(), 1);
    const auto cmp = mpf_cmp_ui(fraction.backend(), 1);
    if (cmp > 0 || (cmp == 0 && mpz_odd_p(whole)))
        mpf_add_ui(out, out, 1);
    mpz_clear(whole);
    mpf_div_2exp(out, out, shift);
    if (mpf_sgn(x) < 0)
        mpf_neg(out, out);
}

struct SeedEndpoint {
    ScopedMpfComplex m_Z, m_D;
    uint64_t m_EscapedBy{};

    SeedEndpoint(const mpf_complex &c, uint64_t period, mp_bitcnt_t bits) : m_Z{bits}, m_D{bits}
    {
        // Under-resolved parameters can escape arbitrarily early. Reuse
        // the actual MPIR evaluator in short, resumable pieces. Even an
        // escaping orbit cannot overflow the HDR exponent in 16 squarings
        // from components below four for a Mandelbrot parameter |c| <= 2.
        constexpr uint64_t chunk = 16;
        HDRFloat<double> qr{}, qi{};
        for (uint64_t i = 0; i < period; i += chunk) {
            const auto end = std::min(i + chunk, period);
            ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(FeatureFinderBackend::CpuST,
                                                     c,
                                                     end,
                                                     m_Z.Value,
                                                     m_D.Value,
                                                     qr,
                                                     qi,
                                                     bits,
                                                     bits,
                                                     i,
                                                     nullptr,
                                                     nullptr),
                      end);
            if (std::max(approx_ilogb_mpf(m_Z.Value.re), approx_ilogb_mpf(m_Z.Value.im)) >= 2) {
                m_EscapedBy = end;
                return;
            }
            if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0)
                ASSERT_FALSE(AbortMonitor::GetStopCalculatingGlobal());
        }
    }
};
} // namespace

TEST(NewtonCheckpoint_SeedWidth)
{
    const auto directory = FeatureFinderSeedDirectory();
    if (directory.empty())
        return;
    RenderTests::ScopedDirectory scratch{"NewtonCheckpoint_SeedWidth"};
    FeatureFinderCheckpointData source{};
    ReadStudyCheckpoint(directory / "study-seed.txt", source);
    constexpr mp_bitcnt_t goal = 43'587;
    ASSERT_EQ(source.coordBits, goal);
    ASSERT_EQ(source.period, 1'903'002u);
    constexpr mp_bitcnt_t reference = goal + 512;
    MPIRPrecision precision{reference};
    ScopedMpfComplex seed{reference}, rounded{reference}, diff{reference}, step{reference};
    mpf_set(seed.Value.re, source.seedReal.backend());
    mpf_set(seed.Value.im, source.seedImag.backend());
    HighPrecision a{0}, b{0}, norm{0};
    const auto squared = [&](const mpf_complex &v) {
        mpf_complex_norm(norm.backend(), v, a.backend(), b.backend());
        return approx_ilogb_mpf(norm.backend());
    };
    const auto difference = [&](const mpf_complex &x, const mpf_complex &y) {
        mpf_complex_sub(diff.Value, x, y);
        return squared(diff.Value);
    };
    const auto proposal = [&](mpf_complex &out, const mpf_complex &x, const SeedEndpoint &e) {
        const auto &z = e.m_Z.Value;
        const auto &d = e.m_D.Value;
        squared(d);
        ASSERT_TRUE(mpf_sgn(norm.backend()) > 0);
        mpf_mul(a.backend(), z.re, d.re);
        mpf_mul(b.backend(), z.im, d.im);
        mpf_add(a.backend(), a.backend(), b.backend());
        mpf_div(step.Value.re, a.backend(), norm.backend());
        mpf_mul(a.backend(), z.im, d.re);
        mpf_mul(b.backend(), z.re, d.im);
        mpf_sub(a.backend(), a.backend(), b.backend());
        mpf_div(step.Value.im, a.backend(), norm.backend());
        mpf_complex_sub(out, x, step.Value);
    };

    // All exponents are floor(log2(squared norm)), with INT32_MIN
    // denoting zero. Compare a wide orbit at the same rounded input to
    // separate parameter sensitivity from arithmetic in the recurrence.
    std::ofstream out{directory / "seed-width.txt"};
    out << "bits round inDisk narrowEscape wideEscape seedZ seedD evalZ evalD "
           "proposed stepDistance stepError proposedInDisk\n";
    const SeedEndpoint exact{seed.Value, source.period, reference};
    ASSERT_EQ(exact.m_EscapedBy, 0u);
    ScopedMpfComplex ideal{reference}, high{reference}, low{reference};
    proposal(ideal.Value, seed.Value, exact);
    const auto idealDistance = difference(ideal.Value, seed.Value);
    ASSERT_TRUE(norm <= source.sqrRadius);
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Wide CPU seed |F|^2 exponent=" << squared(exact.m_Z.Value)
        << " |D|^2 exponent=" << squared(exact.m_D.Value) << " |step|^2 exponent=" << idealDistance;
    for (const mp_bitcnt_t bits : {4000u, 4128u, 8192u, 16384u, 22293u, 22294u, 32768u, 43587u}) {
        RoundStudySeed(rounded.Value.re, seed.Value.re, bits);
        RoundStudySeed(rounded.Value.im, seed.Value.im, bits);
        const auto rounding = difference(rounded.Value, seed.Value);
        const bool inside = norm <= source.sqrRadius;
        ASSERT_EQ(inside, bits >= 22'294);
        const SeedEndpoint narrow{rounded.Value, source.period, bits};
        const SeedEndpoint wide{rounded.Value, source.period, reference};
        out << bits << ' ' << rounding << ' ' << inside << ' ' << narrow.m_EscapedBy << ' '
            << wide.m_EscapedBy;
        if (!wide.m_EscapedBy) {
            out << ' ' << difference(wide.m_Z.Value, exact.m_Z.Value) << ' '
                << difference(wide.m_D.Value, exact.m_D.Value);
            proposal(high.Value, rounded.Value, wide);
        }
        if (!narrow.m_EscapedBy && !wide.m_EscapedBy) {
            proposal(low.Value, rounded.Value, narrow);
            out << ' ' << difference(narrow.m_Z.Value, wide.m_Z.Value) << ' '
                << difference(narrow.m_D.Value, wide.m_D.Value) << ' '
                << difference(low.Value, seed.Value);
            const bool accepted = norm <= source.sqrRadius;
            out << ' ' << difference(low.Value, high.Value) << ' ' << difference(low.Value, ideal.Value)
                << ' ' << accepted;
            if (bits == goal)
                ASSERT_TRUE(accepted);
        } else {
            ASSERT_TRUE(bits != goal);
        }
        out << '\n';
        out.flush();
        ASSERT_TRUE(out.good());
    }
}

// A shallow zoom can select a short derivative even for a
// very wide coordinate. Reaching the outer iteration budget and staying
// inside the radius do not establish the requested accuracy.
TEST(NewtonCertificate_WideMixedDerivative)
{
    constexpr mp_bitcnt_t goal = 49'152;
    constexpr uint64_t period = 43;
    MPIRPrecision precision{goal};
    RenderTests::ScopedDirectory scratch{"NewtonCertificate_WideMixedDerivative"};
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    const HighPrecision x{"-0.7431325047313953"}, y{"0.1317911288697174"}, radius{"1e-12"};
    const HighPrecision squared = radius * radius;
    ScopedMpfComplex seed{goal}, single{goal}, multi{goal};
    mpf_set(seed.Value.re, x.backend());
    mpf_set(seed.Value.im, y.backend());
    const auto solve = [&](FeatureFinderBackend backend, mpf_complex &answer) {
        FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
        feature.SetCandidate(x, y, period, HDRFloat<double>{}, squared, -40, goal);
        ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
            feature, backend, false, FeatureFinderCheckpointSavePolicy::PreserveExisting));
        ASSERT_EQ(feature.GetPeriod(), period);
        mpf_set(answer.re, feature.GetFoundX().backend());
        mpf_set(answer.im, feature.GetFoundY().backend());
        ASSERT_TRUE(FeatureFinderCertificate::VerifyRefinement(
                        answer,
                        seed.Value,
                        period,
                        goal,
                        squared.backend(),
                        FeatureFinderCertificate::Isolation::SearchRegion,
                        nullptr) == FeatureFinderCertificate::Certificate::Verified);
    };
    solve(FeatureFinderBackend::CpuST, single.Value);
    solve(FeatureFinderBackend::CpuMT, multi.Value);
    ASSERT_TRUE(FeatureFinderCertificate::Verify(single.Value, multi.Value, period, goal, nullptr) ==
                FeatureFinderCertificate::Certificate::Verified);
}

TEST(OrbitDispatch_BackendCatalog)
{
    const auto options = FractalShark::RefOrbitBackendPolicy::Catalog();
    constexpr size_t retiredIds = 2;
    ASSERT_EQ(options.size() + retiredIds, static_cast<size_t>(FractalShark::RefOrbitBackend::IdLimit));
    for (const auto &option : options) {
        ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::Parse(option.Name) == option.Value);
        const auto command = FractalShark::RefOrbitBackendPolicy::MenuCommand(option.Value);
        ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::FromCommand(command) == option.Value);
        ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(option.Value, option.Value));
    }
    ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::Parse("gpu").has_value());
    ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::FromCommand(FractalShark::FractalCommand::None)
                     .has_value());
    ASSERT_FALSE(
        FractalShark::RefOrbitBackendPolicy::FromCommand(FractalShark::FractalCommand::PerturbationLoad)
            .has_value());
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(
        FractalShark::RefOrbitBackend::Auto, FractalShark::RefOrbitBackend::MTPeriodicity9Karatsuba));
    ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(
        FractalShark::RefOrbitBackend::STPeriodicity, FractalShark::RefOrbitBackend::MTPeriodicity3));
}

TEST(OrbitDispatch_ReportedProducer)
{
    constexpr auto automatic = FractalShark::RefOrbitBackend::Auto;
    constexpr auto direct = FractalShark::RefOrbitBackend::GpuDirect;
    constexpr auto ntt = FractalShark::RefOrbitBackend::GPU;
    constexpr auto progress = FractalShark::RefOrbitProgressBackend::Direct;
    const auto plan = FractalShark::RefOrbitBackendPolicy::PlanGpu(direct, 0, 16'384, 1000);
    ASSERT_TRUE(plan.Gpu && plan.Gpu->Arithmetic == HpShark::OrbitProduct::Complete);
    ASSERT_TRUE(plan.Backend == direct);
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::Parse("GPUDirect") == direct);
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::MenuCommand(direct) ==
                FractalShark::FractalCommand::PerturbationGpuDirect);
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::ProgressBackend(direct) == progress);
    ASSERT_TRUE(std::string_view{FractalShark::RefOrbitBackendPolicy::ProgressGenerator(progress)} ==
                "GPU Direct Convolution");
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(automatic, direct));
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(direct, automatic));
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::InvalidatesCache(direct, ntt));
    // Auto can fall back to NTT after the host estimates Direct.
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::MatchesProducer(direct, direct));
    ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::MatchesProducer(direct, ntt));
    ASSERT_FALSE(FractalShark::RefOrbitBackendPolicy::MatchesProducer(automatic, automatic));
    ASSERT_THROWS(FractalShark::RefOrbitBackendPolicy::ProgressBackend(automatic),
                  FractalSharkSeriousException);
}

TEST(OrbitDispatch_WidthAndOverride)
{
    constexpr uint64_t limbBits = 32;
    constexpr uint64_t directBits = HpShark::DirectConvolution::MaxActive * limbBits;
    constexpr uint64_t maximumBits = HpShark::MaxSupportedLimbCount * limbBits;
    constexpr auto automatic = FractalShark::RefOrbitBackend::Auto;
    constexpr auto direct = FractalShark::RefOrbitBackend::GpuDirect;
    constexpr auto transform = FractalShark::RefOrbitBackend::GPU;
    // A precise override wins over the MPIR default. Quote the active
    // window within its bucket, keeping the device free to reject Direct.
    const auto quote =
        FractalShark::RefOrbitBackendPolicy::PlanGpu(automatic, 512 * limbBits + 1, maximumBits, 1000);
    ASSERT_TRUE(quote.Requested == automatic && quote.Backend == direct);
    ASSERT_TRUE(quote.Gpu && quote.Gpu->Arithmetic == HpShark::OrbitProduct::Automatic);
    ASSERT_EQ(quote.Gpu->ActiveLimbs, 513u);
    ASSERT_EQ(quote.Gpu->StorageLimbs, 1024u);
    ASSERT_EQ(quote.Gpu->WorkingBits(), 513 * limbBits);
    const auto forced = FractalShark::RefOrbitBackendPolicy::PlanGpu(direct, 0, directBits, UINT64_MAX);
    ASSERT_TRUE(forced.Gpu && forced.Gpu->Arithmetic == HpShark::OrbitProduct::Complete);
    forced.Gpu->CheckWidth();
    const auto wide = FractalShark::RefOrbitBackendPolicy::PlanGpu(direct, directBits + 1, 0, 1);
    ASSERT_TRUE(wide.Gpu && wide.Backend == direct);
    ASSERT_TRUE(wide.PlannedName().contains("exceeds supported width"));
    ASSERT_THROWS(wide.Gpu->CheckWidth(), FractalSharkSeriousException);
    const auto ntt = FractalShark::RefOrbitBackendPolicy::PlanGpu(transform, 0, 214, 1);
    ASSERT_TRUE(ntt.Gpu && ntt.Gpu->Arithmetic == HpShark::OrbitProduct::Transform);
    ASSERT_EQ(ntt.Gpu->ActiveLimbs, HpShark::MinimumEffectiveLimbs(HpShark::MinSupportedLimbCount));
    for (const auto requested : {automatic, transform}) {
        const auto fallback =
            FractalShark::RefOrbitBackendPolicy::PlanGpu(requested, maximumBits + 1, 0, 1);
        ASSERT_TRUE(!fallback.Gpu && fallback.Backend == FractalShark::RefOrbitBackend::MTPeriodicity3);
    }
    ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::ApplyPrecisionOverride(
                    FractalShark::RefOrbitBackend::MTPeriodicity9KaratsubaDynamicPrecision, 1024) ==
                FractalShark::RefOrbitBackend::MTPeriodicity9Karatsuba);
}

TEST(OrbitDispatch_DirectColumnCoverage)
{
    // Each render warp writes both outputs of a padded column. Every
    // column must be visited once, even on a partially occupied last pass.
    const auto checkRender = [](int active, int capacity) {
        const int span = HpShark::DirectConvolution::ColumnCount(active);
        const int blocks = HpShark::DirectConvolution::ResidentBlocks(
            active, HpShark::ReferenceConsumer::Render, capacity);
        ASSERT_TRUE(blocks >= 2 && blocks <= capacity);
        ASSERT_EQ(HpShark::DirectConvolution::RenderColumn(0, span), 0);
        ASSERT_EQ(HpShark::DirectConvolution::RenderColumn(1, span), span - 1);
        ASSERT_EQ(HpShark::DirectConvolution::RenderColumn(span - 1, span), span / 2);
        std::vector<int> writes(span);
        const int stride = blocks * HpShark::DirectConvolution::Warps;
        for (int warp = 0; warp < stride; ++warp) {
            for (int index = warp; index < span; index += stride) {
                const int column = HpShark::DirectConvolution::RenderColumn(index, span);
                ASSERT_TRUE(column >= 0 && column < span);
                ++writes[column];
            }
        }
        ASSERT_TRUE(std::all_of(writes.begin(), writes.end(), [](int count) { return count == 1; }));
    };
    const auto checkFeatureFinder = []<int channels>(int active, int capacity) {
        constexpr bool staged = channels == HpShark::DirectConvolution::FeatureFinderRoles;
        const int span = HpShark::DirectConvolution::ColumnCount(active);
        const int blocks = staged
                               ? HpShark::DirectConvolution::StagedFeatureFinderBlocks(active, capacity)
                               : HpShark::DirectConvolution::ResidentBlocks(
                                     active, HpShark::ReferenceConsumer::FeatureFinder, capacity);
        // The default kernel captures one aligned limb per thread.
        // Staged Newton needs at least one block per role instead.
        if (capacity < channels ||
            (!staged && capacity * HpShark::DirectConvolution::Threads <
                            active + HpShark::DirectConvolution::AlignmentWords)) {
            ASSERT_EQ(blocks, 0);
            return;
        }
        ASSERT_TRUE(blocks > 0 && blocks <= capacity);
        std::vector<int> writes(span * channels);
        for (int block = 0; block < blocks; ++block) {
            for (int warp = 0; warp < HpShark::DirectConvolution::Warps; ++warp) {
                const auto stripe = [&] {
                    if constexpr (staged)
                        return HpShark::DirectConvolution::FeatureFinderStripe(block, blocks, warp);
                    else
                        return HpShark::DirectConvolution::Stripe<channels>(block, blocks, warp);
                }();
                ASSERT_TRUE(stripe.First >= 0 && stripe.Step > 0);
                const int channel = staged ? block % channels : warp % channels;
                // Groups alternate even and odd columns even when the grid
                // or an individual role has an even number of blocks.
                const int group = staged ? warp : warp / channels;
                const int owner = staged ? block / channels : block;
                ASSERT_EQ(stripe.First % 2, (owner + group) % 2);
                for (int column = stripe.First; column < span; column += stripe.Step)
                    ++writes[channel * span + column];
            }
        }
        ASSERT_TRUE(std::all_of(writes.begin(), writes.end(), [](int count) { return count == 1; }));
    };
    for (const int active : {129, 246, 247, 256, 513, 2048, 4095, 4096}) {
        for (const int capacity : {2, 4, 5, 6, 7, 31, 32, 33, 160, 510, 680, 4096}) {
            checkRender(active, capacity);
            checkFeatureFinder.operator()<HpShark::DirectConvolution::FeatureFinderComponents>(active,
                                                                                               capacity);
            checkFeatureFinder.operator()<HpShark::DirectConvolution::FeatureFinderRoles>(active,
                                                                                          capacity);
        }
    }
}

TEST(OrbitDispatch_DirectResidentBlocks)
{
    constexpr auto render = HpShark::ReferenceConsumer::Render;
    // Two blocks are needed for the independent carry passes. Once every
    // column has a warp, extra capacity cannot shorten the product pass.
    ASSERT_EQ(HpShark::DirectConvolution::ResidentBlocks(129, render, 0), 0);
    ASSERT_EQ(HpShark::DirectConvolution::ResidentBlocks(129, render, 1), 0);
    ASSERT_EQ(HpShark::DirectConvolution::ResidentBlocks(129, render, 2), 2);
    ASSERT_EQ(HpShark::DirectConvolution::ResidentBlocks(448, render, 72), 72);
    ASSERT_EQ(HpShark::DirectConvolution::ResidentBlocks(448, render, 510), 115);
}

TEST(OrbitDispatch_AutoAndForcedPaths)
{
    // Widths are active words, independent of the rounded storage bucket.
    // A reused transform has already paid setup and cannot claim it again.
    const auto choose =
        [](HpShark::ReferenceConsumer who, uint32_t words, uint64_t steps, HpShark::OrbitTables tables) {
            return HpShark::DirectConvolution::Policy::Select(who, words, steps, tables);
        };
    constexpr auto render = HpShark::ReferenceConsumer::Render;
    constexpr auto solve = HpShark::ReferenceConsumer::FeatureFinder;
    constexpr auto fresh = HpShark::OrbitTables::Fresh;
    constexpr auto reused = HpShark::OrbitTables::Reuse;
    constexpr auto direct = HpShark::OrbitProduct::Complete;
    constexpr auto ntt = HpShark::OrbitProduct::Transform;
    ASSERT_TRUE(choose(render, 128, 1, fresh) == ntt);
    ASSERT_TRUE(choose(render, 129, UINT64_MAX, fresh) == direct);
    ASSERT_TRUE(choose(render, 2240, UINT64_MAX, fresh) == direct);
    ASSERT_TRUE(choose(render, 2241, 2'499'999, fresh) == direct);
    ASSERT_TRUE(choose(render, 2241, 2'500'000, fresh) == ntt);
    ASSERT_TRUE(choose(solve, 2176, UINT64_MAX, reused) == direct);
    ASSERT_TRUE(choose(solve, 2177, 833'333, fresh) == direct);
    ASSERT_TRUE(choose(solve, 2177, 833'334, fresh) == ntt);
    ASSERT_TRUE(choose(solve, 2177, 1, reused) == ntt);
    for (const auto who : {render, solve}) {
        ASSERT_TRUE(choose(who, 4096, 1, fresh) == direct);
        ASSERT_TRUE(choose(who, 4096, UINT64_MAX, fresh) == ntt);
        ASSERT_TRUE(choose(who, 4097, 1, fresh) == ntt);
        const auto rate = who == render ? HpShark::DirectConvolution::Policy::Render
                                        : HpShark::DirectConvolution::Policy::FeatureFinder;
        // Exhaust each active width at the adjacent integer step counts.
        // Derive the answer independently from the price of one extra step.
        for (uint32_t words = rate.SustainedWords + 1; words <= HpShark::DirectConvolution::MaxActive;
             ++words) {
            const uint64_t price = (words - rate.SustainedWords) * rate.ExtraWordNs;
            constexpr auto credit = HpShark::DirectConvolution::Policy::SetupCreditNs;
            const uint64_t crossing = (credit + price - 1) / price;
            ASSERT_TRUE(choose(who, words, crossing - 1, fresh) == direct);
            ASSERT_TRUE(choose(who, words, crossing, fresh) == ntt);
            ASSERT_TRUE(choose(who, words, crossing - 1, reused) == ntt);
            ASSERT_TRUE(choose(who, words, UINT64_MAX, fresh) == ntt);
        }
    }
    for (const uint64_t steps : {1, 1024, 2048, 4096, 16'045, 20'000, 1'000'000, 2'500'000}) {
        const uint64_t last = std::min<uint64_t>(4096, 2240 + 2'499'999 / steps);
        ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::PlanGpu(
                        FractalShark::RefOrbitBackend::Auto, 0, last * 32, steps)
                        .Backend == RefOrbitCalc::PerturbationAlg::GpuDirect);
        ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::PlanGpu(
                        FractalShark::RefOrbitBackend::Auto, 0, last * 32 + 1, steps)
                        .Backend == RefOrbitCalc::PerturbationAlg::GPU);
    }
    const auto expect =
        [](uint64_t period, uint64_t bits, bool gpu, size_t workers, FeatureFinderBackend backend) {
            ASSERT_TRUE(FractalShark::SelectFeatureFinderBackend(period, bits, gpu, workers) == backend);
        };
    expect(16'045, 512, true, 9, FeatureFinderBackend::CpuST);
    expect(256, 4096, true, 9, FeatureFinderBackend::CpuST);
    expect(1024, 8192, true, 9, FeatureFinderBackend::CpuST);
    expect(16'045, 8192, true, 9, FeatureFinderBackend::CpuMT);
    expect(16'045, 8192, true, 2, FeatureFinderBackend::GPU);
    expect(2047, 12'256, true, 3, FeatureFinderBackend::CpuST);
    expect(2048, 12'256, true, 3, FeatureFinderBackend::CpuMT);
    expect(2048, 12'257, true, 3, FeatureFinderBackend::GPU);
    expect(2048, 6112, true, 2, FeatureFinderBackend::CpuST);
    expect(2048, 6113, true, 2, FeatureFinderBackend::GPU);
    expect(16'045, 8192, false, 9, FeatureFinderBackend::CpuMT);
    expect(16'045, 8192, false, 1, FeatureFinderBackend::CpuST);
    expect(43, 49'152, true, 9, FeatureFinderBackend::GPU);
    expect(UINT64_MAX, UINT64_MAX, true, 9, FeatureFinderBackend::CpuMT);
    // Both floors obey the same work bound. At 200 and 400 words it
    // takes exactly 800 and 200 steps respectively, including partial words.
    expect(799, 6400, true, 2, FeatureFinderBackend::CpuST);
    expect(800, 6399, true, 2, FeatureFinderBackend::GPU);
    expect(199, 12'800, true, 3, FeatureFinderBackend::CpuST);
    expect(200, 12'799, true, 3, FeatureFinderBackend::GPU);
}

TEST(NewtonCertificate_AutoWithoutCuda)
{
    constexpr uint64_t bits = 512;
    const HighPrecision seed{"-1.05"}, zero{0}, radius{"0.1"};
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -4, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(
        finder.RefinePeriodicPoint_HighPrecision(feature,
                                                 FeatureFinderBackend::Auto,
                                                 false,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), 2u);
    ASSERT_EQ(static_cast<double>(feature.GetFoundX()), -1.0);
    ASSERT_EQ(static_cast<double>(feature.GetFoundY()), 0.0);

    FeatureSummary tooWide{seed, zero, radius, FeatureFinderMode::PT};
    tooWide.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -4, 4096 * 32);
    ASSERT_FALSE(
        finder.RefinePeriodicPoint_HighPrecision(tooWide,
                                                 FeatureFinderBackend::GpuDirect,
                                                 true,
                                                 FeatureFinderCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(tooWide.IsRefined());
}

TEST(NewtonCertificate_MpirCenters) { CheckFeatureFinderRefinementStudy(FeatureFinderBackend::CpuST); }

// Opt in to the actual PT scan without also running the timing sweeps.
TEST(HierarchicalNewton_View31)
{
    if (Platform::EnvironmentVariable("FS_NEWTON_STUDY")) {
        RenderTests::ScopedDirectory scratch{"HierarchicalNewton_View31"};
        std::filesystem::remove(FeatureFinderHierarchicalCheckpointName);
        CheckView31Refinement(FeatureFinderBackend::HierarchicalReturnMap);
    }
}

TEST(NewtonCertificate_EndpointReplay)
{
    const auto &options = TestFramework::CurrentOptions();
    const auto folder = Platform::EnvironmentVariable("FS_NEWTON_ENDPOINTS").value_or("");
    if (!options.ExportCpuProofTraces || folder.empty())
        return;
    ASSERT_FALSE(options.OutputDirectory.empty());
    const auto output = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(output);
    std::ofstream times{output / "certificate-times.txt"};
    std::ofstream answers{output / "certificate-answers.txt"};
    times << "fixture period recorded goal operation repeats totalNs\n";
    std::set<std::filesystem::path> roots;
    for (const auto &entry : std::filesystem::directory_iterator(folder))
        if (entry.path().extension() == ".root")
            roots.insert(entry.path());
    ASSERT_FALSE(roots.empty());
    for (const auto &root : roots) {
        ReplayFeatureFinderEndpoint(root, times, answers, 0);
        if (root.filename() == "gpu-43-49152.root")
            ReplayFeatureFinderEndpoint(root, times, answers, 80 * 1024);
    }
    answers.close();
    ASSERT_TRUE(answers.good());
}

TEST(FractalSharkLib_RenderPoolSeparatesMutationFromCommand)
{
    Fractal fractal(
        16, 16, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    const auto cpu64 = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);

    fractal.EnqueueMutation("test mutation", [](Fractal &value) { value.SetIterationPrecision(7); })
        .Wait();
    ASSERT_EQ(fractal.GetIterationPrecision(), uint32_t{7});

    fractal
        .EnqueueCommand("test command",
                        [cpu64](Fractal &value) {
                            value.SetNumIterations<uint32_t>(64);
                            (void)value.SetRenderAlgorithm(cpu64);
                        })
        .Wait();
    fractal.GetRenderPool()->Drain();

    ASSERT_EQ(fractal.GetNumIterationsRT(), IterTypeFull{64});
    ASSERT_EQ(static_cast<size_t>(fractal.GetRenderAlgorithm().Algorithm),
              static_cast<size_t>(RenderAlgorithmEnum::Cpu64));
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{16});
    ASSERT_EQ(fractal.GetCurIters().m_OutputHeight, size_t{16});
}

TEST(FractalSharkLib_RecenterViewScreenHandlesDragPastLastRow)
{
    Fractal fractal(
        800, 800, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));

    const PointZoomBBConverter oldView = fractal.GetPtz();
    const HighPrecision expectedCenterX = oldView.XFromScreenToCalc(HighPrecision{192}, 800, 1);
    const HighPrecision expectedCenterY = oldView.YFromScreenToCalc(HighPrecision{800}, 800, 1);

    ASSERT_TRUE(fractal.RecenterViewScreen(FractalShark::Platform::ScreenRect{184, 790, 200, 810}));
    const HighPrecision centerX = (fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2};
    const HighPrecision centerY = (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2};
    ASSERT_NEAR(static_cast<double>(centerX), static_cast<double>(expectedCenterX), 1e-12);
    ASSERT_NEAR(static_cast<double>(centerY), static_cast<double>(expectedCenterY), 1e-12);
}

TEST(FractalSharkLib_RecenterViewScreenHandlesOffscreenAndReversedDrag)
{
    Fractal fractal(
        16, 16, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));
    fractal.ResetDimensions(16, 16, 2);

    const PointZoomBBConverter oldView = fractal.GetPtz();
    const HighPrecision reversedCenterX = oldView.XFromScreenToCalc(HighPrecision{14}, 16, 1);
    const HighPrecision reversedCenterY = oldView.YFromScreenToCalc(HighPrecision{14}, 16, 1);
    ASSERT_TRUE(fractal.RecenterViewScreen(FractalShark::Platform::ScreenRect{20, 20, 8, 8}));
    ASSERT_NEAR(static_cast<double>((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2}),
                static_cast<double>(reversedCenterX),
                1e-12);
    ASSERT_NEAR(static_cast<double>((fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2}),
                static_cast<double>(reversedCenterY),
                1e-12);

    const PointZoomBBConverter currentView = fractal.GetPtz();
    const HighPrecision expectedCenterX = currentView.XFromScreenToCalc(HighPrecision{20}, 16, 1);
    const HighPrecision expectedCenterY = currentView.YFromScreenToCalc(HighPrecision{20}, 16, 1);
    ASSERT_TRUE(fractal.RecenterViewScreen(FractalShark::Platform::ScreenRect{24, 24, 16, 16}));
    const HighPrecision centerX = (fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2};
    const HighPrecision centerY = (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2};
    ASSERT_NEAR(static_cast<double>(centerX), static_cast<double>(expectedCenterX), 1e-12);
    ASSERT_NEAR(static_cast<double>(centerY), static_cast<double>(expectedCenterY), 1e-12);
}

TEST(FractalSharkLib_RenderToConsoleProducesTextAndColorModes)
{
    Fractal fractal(
        16, 16, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);

    ConsoleRenderOptions options;
    options.ConsoleWidth = 8;
    options.ConsoleHeight = 4;
    std::ostringstream plain;
    RenderToConsole(fractal, options, plain);
    ASSERT_TRUE(!plain.str().empty());
    ASSERT_TRUE(plain.str().find('\n') != std::string::npos);

    options.Color = true;
    std::ostringstream color;
    RenderToConsole(fractal, options, color);
    ASSERT_TRUE(color.str().find("\033[") != std::string::npos ||
                color.str().find("All pixels are set-interior") != std::string::npos);
}

TEST(FractalSharkLib_SavePoolBoundsAndReusesWorkers)
{
    FractalSaveThreadPool pool(2, [] { return uint32_t{0}; });
    std::mutex mutex;
    std::condition_variable condition;
    std::set<std::thread::id> workerIds;
    size_t started = 0;
    bool release = false;

    const auto makeBlockedTask = [&] {
        return FractalSaveThreadPool::Task([&] {
            std::unique_lock lock(mutex);
            workerIds.insert(std::this_thread::get_id());
            ++started;
            condition.notify_all();
            condition.wait(lock, [&] { return release; });
        });
    };
    pool.Submit(makeBlockedTask);
    pool.Submit(makeBlockedTask);

    bool bothStarted = false;
    {
        std::unique_lock lock(mutex);
        bothStarted = condition.wait_for(lock, std::chrono::seconds(5), [&] { return started == 2; });
    }

    std::atomic<bool> attempting = false;
    std::atomic<bool> submitted = false;
    std::thread submitter([&] {
        attempting.store(true);
        attempting.notify_one();
        pool.Submit([&] {
            return FractalSaveThreadPool::Task([&] {
                std::lock_guard lock(mutex);
                workerIds.insert(std::this_thread::get_id());
            });
        });
        submitted.store(true);
    });
    attempting.wait(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool blockedAtCapacity = !submitted.load();
    const bool noEarlyCompletion = !pool.Cleanup(false);

    {
        std::lock_guard lock(mutex);
        release = true;
    }
    condition.notify_all();
    submitter.join();
    const bool hadWork = pool.Cleanup(true);

    ASSERT_TRUE(bothStarted);
    ASSERT_TRUE(blockedAtCapacity);
    ASSERT_TRUE(noEarlyCompletion);
    ASSERT_TRUE(hadWork);
    ASSERT_EQ(workerIds.size(), size_t{2});
    ASSERT_EQ(started, size_t{2});
}

TEST(FractalSharkLib_SavePoolRechecksMemoryPressure)
{
    std::atomic<uint32_t> memoryLoad = 95;
    FractalSaveThreadPool pool(2, [&] { return memoryLoad.load(); });
    std::mutex mutex;
    std::condition_variable condition;
    bool firstStarted = false;
    bool releaseFirst = false;
    bool secondSubmitted = false;

    pool.Submit([&] {
        return FractalSaveThreadPool::Task([&] {
            std::unique_lock lock(mutex);
            firstStarted = true;
            condition.notify_all();
            condition.wait(lock, [&] { return releaseFirst; });
        });
    });
    {
        std::unique_lock lock(mutex);
        condition.wait(lock, [&] { return firstStarted; });
    }

    std::thread submitter([&] {
        pool.Submit([] { return FractalSaveThreadPool::Task([] {}); });
        {
            std::lock_guard lock(mutex);
            secondSubmitted = true;
        }
        condition.notify_all();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    bool blockedUnderPressure;
    {
        std::lock_guard lock(mutex);
        blockedUnderPressure = !secondSubmitted;
    }
    memoryLoad.store(50);
    bool resumedAfterPressureDropped;
    {
        std::unique_lock lock(mutex);
        resumedAfterPressureDropped =
            condition.wait_for(lock, std::chrono::seconds(5), [&] { return secondSubmitted; });
        releaseFirst = true;
    }
    condition.notify_all();
    submitter.join();
    pool.Cleanup(true);

    ASSERT_TRUE(blockedUnderPressure);
    ASSERT_TRUE(resumedAfterPressureDropped);
}

TEST(FractalSharkLib_SavePoolReleasesFailedSubmission)
{
    FractalSaveThreadPool pool(1, [] { return uint32_t{0}; });
    ASSERT_THROWS(pool.Submit([]() -> FractalSaveThreadPool::Task {
        throw std::runtime_error("task construction failed");
    }),
                  std::runtime_error);
    ASSERT_FALSE(pool.Cleanup(false));

    std::atomic<bool> completed = false;
    pool.Submit([&] { return FractalSaveThreadPool::Task([&] { completed.store(true); }); });
    ASSERT_TRUE(pool.Cleanup(true));
    ASSERT_TRUE(completed.load());
}

TEST(FractalSharkLib_SavePoolContinuesAfterTaskFailure)
{
    FractalSaveThreadPool pool(1, [] { return uint32_t{0}; });
    pool.Submit([] {
        return FractalSaveThreadPool::Task([] { throw std::runtime_error("save task failed"); });
    });

    std::atomic<bool> completed = false;
    pool.Submit([&] { return FractalSaveThreadPool::Task([&] { completed.store(true); }); });
    ASSERT_TRUE(pool.Cleanup(true));
    ASSERT_TRUE(completed.load());
    ASSERT_FALSE(pool.Cleanup(false));
}

TEST(FractalSharkLib_SavePoolGpuLeaseLeavesQueueAvailable)
{
    FractalSaveThreadPool pool(2, [] { return uint32_t{0}; });
    std::mutex mutex;
    std::condition_variable condition;
    bool cpuCompleted = false;
    std::atomic<bool> gpuEntered = false;
    bool cpuRanWhileGpuBlocked = false;
    bool gpuWaited = false;
    {
        const auto lease = pool.AcquireGpuEncoding();
        pool.Submit([&] {
            return FractalSaveThreadPool::Task([&] {
                const auto workerLease = pool.AcquireGpuEncoding();
                gpuEntered.store(true);
            });
        });
        pool.Submit([&] {
            return FractalSaveThreadPool::Task([&] {
                {
                    std::lock_guard lock(mutex);
                    cpuCompleted = true;
                }
                condition.notify_all();
            });
        });
        std::unique_lock lock(mutex);
        cpuRanWhileGpuBlocked =
            condition.wait_for(lock, std::chrono::seconds(5), [&] { return cpuCompleted; });
        gpuWaited = !gpuEntered.load();
    }
    ASSERT_TRUE(pool.Cleanup(true));
    ASSERT_TRUE(cpuRanWhileGpuBlocked);
    ASSERT_TRUE(gpuWaited);
    ASSERT_TRUE(gpuEntered.load());
}

TEST(FractalSharkLib_SavePoolGpuLeaseReleasesAfterTaskFailure)
{
    FractalSaveThreadPool pool(1, [] { return uint32_t{0}; });
    pool.Submit([&] {
        return FractalSaveThreadPool::Task([&] {
            const auto lease = pool.AcquireGpuEncoding();
            throw std::runtime_error("GPU encoding failed while holding the lease");
        });
    });
    std::atomic<bool> completed = false;
    pool.Submit([&] {
        return FractalSaveThreadPool::Task([&] {
            const auto lease = pool.AcquireGpuEncoding();
            completed.store(true);
        });
    });
    ASSERT_TRUE(pool.Cleanup(true));
    ASSERT_TRUE(completed.load());
}

TEST(FractalSharkLib_SavePoolPreservesImageSnapshotsAcrossResize)
{
    const auto directory = std::filesystem::temp_directory_path();
    const auto copiedOutput = directory / "fractalshark-save-pool-copied.png";
    const auto movedOutput = directory / "fractalshark-save-pool-moved.png";
    const auto resizedOutput = directory / "fractalshark-save-pool-resized.png";
    const auto textOutput = directory / "fractalshark-save-pool-iters.txt";
    std::error_code error;
    for (const auto &output : {copiedOutput, movedOutput, resizedOutput, textOutput}) {
        std::filesystem::remove(output, error);
    }

    Fractal fractal(
        16, 16, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);

    ASSERT_EQ(
        fractal.SaveCurrentFractal(copiedOutput.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    ASSERT_EQ(
        fractal.SaveCurrentFractal(movedOutput.wstring(), false, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CalcFractal(true);
    ASSERT_EQ(fractal.SaveItersAsText(textOutput.wstring(), SaveOverwritePolicy::SkipExisting), 0);
    fractal.ResetDimensions(24, 12, UINT32_MAX);
    fractal.CalcFractal(true);
    ASSERT_EQ(
        fractal.SaveCurrentFractal(resizedOutput.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    for (const auto &output : {copiedOutput, movedOutput, resizedOutput}) {
        ASSERT_TRUE(std::filesystem::is_regular_file(output));
        WPngImage image;
        ASSERT_TRUE(image.loadImage(output.string()) == WPngImage::kIOStatus_Ok);
        ASSERT_EQ(image.width(), output == resizedOutput ? 24 : 16);
        ASSERT_EQ(image.height(), output == resizedOutput ? 12 : 16);
        ASSERT_EQ(image.originalFileFormat(), WPngImage::kPngFileFormat_RGBA16);
    }
    ASSERT_TRUE(std::filesystem::is_regular_file(textOutput));
    ASSERT_TRUE(std::filesystem::file_size(textOutput) > 0);

    for (const auto &output : {copiedOutput, movedOutput, resizedOutput, textOutput}) {
        std::filesystem::remove(output, error);
    }
    ASSERT_FALSE(static_cast<bool>(error));
}

TEST(FractalSharkLib_RenderToPngRejectsMissingViewSource)
{
    RenderRequest request;
    request.Width = 16;
    request.Height = 16;
    request.Algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);

    Fractal fractal(
        16, 16, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    std::string error;
    ASSERT_EQ(RenderToPng(request, fractal, &error), 2);
    ASSERT_TRUE(error.find("ViewSource must be set") != std::string::npos);
}

namespace {

void
AppendPngChannel(std::vector<unsigned char> &pixels, uint16_t channel)
{
    pixels.push_back(static_cast<unsigned char>(channel >> 8));
    pixels.push_back(static_cast<unsigned char>(channel & 0xff));
}

void
VerifyPngEncodingRoundTrip(const WPngImage &image, unsigned colorType)
{
    std::vector<unsigned char> expected;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const WPngImage::Pixel16 pixel = image.get16(x, y);
            AppendPngChannel(expected, pixel.r);
            AppendPngChannel(expected, pixel.g);
            AppendPngChannel(expected, pixel.b);
            AppendPngChannel(expected, pixel.a);
        }
    }

    const WPngImage::PngEncodingOptions optimized{false, false, 32};
    std::vector<unsigned char> encoded;
    ASSERT_TRUE(image.SaveImageToRAM(encoded, WPngImage::kPngFileFormat_RGBA16, optimized) ==
                WPngImage::kIOStatus_Ok);
    ASSERT_TRUE(encoded.size() >= 33);
    ASSERT_EQ(encoded[24], 16);
    ASSERT_EQ(encoded[25], colorType);

    std::vector<unsigned char> decoded;
    unsigned width = 0;
    unsigned height = 0;
    ASSERT_EQ(lodepng::decode(decoded, width, height, encoded, LCT_RGBA, 16), 0u);
    ASSERT_EQ(width, static_cast<unsigned>(image.width()));
    ASSERT_EQ(height, static_cast<unsigned>(image.height()));
    ASSERT_TRUE(decoded == expected);

    std::vector<unsigned char> legacy;
    ASSERT_TRUE(image.saveImageToRAM(legacy, WPngImage::kPngFileFormat_RGBA16) ==
                WPngImage::kIOStatus_Ok);
    decoded.clear();
    ASSERT_EQ(lodepng::decode(decoded, width, height, legacy, LCT_RGBA, 16), 0u);
    ASSERT_TRUE(decoded == expected);

    const WPngImage::PngEncodingOptions original{true, true, 128};
    std::vector<unsigned char> explicitOriginal;
    ASSERT_TRUE(image.SaveImageToRAM(explicitOriginal, WPngImage::kPngFileFormat_RGBA16, original) ==
                WPngImage::kIOStatus_Ok);
    ASSERT_TRUE(explicitOriginal == legacy);
}

} // namespace

TEST(FractalSharkLib_PngEncodingPreserves16BitGradientsAndTransparency)
{
    WPngImage opaque(17, 9, WPngImage::Pixel16(0, 0, 0));
    WPngImage transparent(17, 9, WPngImage::Pixel16(0, 0, 0, 0));
    for (int y = 0; y < opaque.height(); ++y) {
        for (int x = 0; x < opaque.width(); ++x) {
            const auto red = static_cast<uint16_t>(0x0102 + x * 257 + y * 13);
            const auto green = static_cast<uint16_t>(0x2345 + x * 19 + y * 511);
            const auto blue = static_cast<uint16_t>(0xabcd - x * 31 - y * 127);
            const auto alpha = static_cast<uint16_t>(x * 4093 + y * 17);
            opaque.set(x, y, WPngImage::Pixel16(red, green, blue));
            transparent.set(x, y, WPngImage::Pixel16(red, green, blue, alpha));
        }
    }
    VerifyPngEncodingRoundTrip(opaque, 2);
    VerifyPngEncodingRoundTrip(transparent, 6);
}

TEST(FractalSharkLib_PngEncodingKeepsRgb16ForSimpleImages)
{
    VerifyPngEncodingRoundTrip(WPngImage(1, 1, WPngImage::Pixel16(0x0102, 0x2345, 0xabcd)), 2);
    VerifyPngEncodingRoundTrip(WPngImage(8, 5, WPngImage::Pixel16(0, 0, 0)), 2);

    WPngImage repeated(32, 8, WPngImage::Pixel16(0x1111, 0x7777, 0xeeee));
    for (int y = 0; y < repeated.height(); ++y) {
        for (int x = 0; x < repeated.width(); ++x) {
            if ((x + y) % 2 == 0) {
                repeated.set(x, y, WPngImage::Pixel16(0x3333, 0xaaaa, 0x5555));
            }
        }
    }
    VerifyPngEncodingRoundTrip(repeated, 2);

    std::vector<unsigned char> legacy;
    ASSERT_TRUE(repeated.saveImageToRAM(legacy, WPngImage::kPngFileFormat_RGBA16) ==
                WPngImage::kIOStatus_Ok);
    ASSERT_TRUE(legacy.size() >= 33);
    ASSERT_TRUE(legacy[24] <= 8);
}

TEST(ReferenceOrbitView_Density)
{
    FractalShark::RefOrbitDensity density(8, 4, -4, 2, 8, 4);
    density.Add(-4, 2);
    density.Add(0, 0);
    density.Add(0, 0);
    density.Add(4, 0);
    density.Add(0, -2);
    density.Add(std::numeric_limits<double>::quiet_NaN(), 1);
    std::vector<uint64_t> observed(32);
    uint64_t total = 0;
    density.ForEachOccupied([&](size_t x, size_t y, uint64_t hits) {
        observed.at(y * 8 + x) = hits;
        total += hits;
    });
    ASSERT_EQ(observed[0], uint64_t{1});
    ASSERT_EQ(observed[20], uint64_t{2});
    ASSERT_EQ(total, uint64_t{3});
    std::vector<Color16> pixels;
    density.Colorize(pixels);
    ASSERT_TRUE(pixels[20].r > pixels[0].r && pixels[0].g > pixels[1].g);
}

TEST(ReferenceOrbitView_SinglePixelExposure)
{
    // Non-multiple dimensions leave partial tiles on both axes. Cross a
    // tile seam and exercise all four outer edges without coloring neighbors.
    constexpr size_t width = 129, height = 97;
    FractalShark::RefOrbitDensity forward(width, height, 0, height, width, height);
    auto reverse = forward;
    struct Visit {
        size_t X, Y, Count;
    };
    const std::vector<Visit> visits{{0, 0, 1},
                                    {128, 0, 1},
                                    {0, 96, 1},
                                    {128, 96, 1},
                                    {15, 32, 1},
                                    {16, 32, 3},
                                    {48, 48, 1},
                                    {96, 48, 10000}};
    const auto insert = [&](FractalShark::RefOrbitDensity &image, const Visit &v) {
        for (size_t i = 0; i < v.Count; ++i)
            image.Add(double(v.X), double(height - v.Y));
    };
    for (const auto &v : visits)
        insert(forward, v);
    for (auto it = visits.rbegin(); it != visits.rend(); ++it)
        insert(reverse, *it);
    const auto frozen = forward;
    insert(forward, {16, 32, 20000});
    ASSERT_FALSE(forward.SameCounts(frozen));
    ASSERT_TRUE(reverse.SameCounts(frozen));
    size_t occupied = 0;
    frozen.ForEachOccupied([&](size_t x, size_t y, uint64_t hits) {
        ASSERT_TRUE(std::ranges::any_of(
            visits, [&](const Visit &v) { return v.X == x && v.Y == y && v.Count == hits; }));
        ++occupied;
    });
    ASSERT_EQ(occupied, visits.size());
    std::vector<Color16> a, b;
    frozen.Colorize(a);
    reverse.Colorize(b);
    ASSERT_TRUE(std::ranges::equal(a, b, [](Color16 p, Color16 q) {
        return p.r == q.r && p.g == q.g && p.b == q.b && p.a == q.a;
    }));
    constexpr auto background = FractalShark::RefOrbitDensity::Background;
    size_t lit = 0;
    for (const auto &p : a)
        if (p.r != background.r || p.g != background.g || p.b != background.b)
            ++lit;
    ASSERT_EQ(lit, visits.size());
    for (const auto &v : visits)
        ASSERT_TRUE(a[v.Y * width + v.X].g > background.g);
    // A new maximum elsewhere must never dim a stationary point. Revisit
    // just one pixel and check every other channel against the frozen copy.
    forward.Colorize(b);
    constexpr size_t changed = 32 * width + 16;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i == changed) {
            ASSERT_TRUE(b[i].r > a[i].r && b[i].g > a[i].g && b[i].b > a[i].b);
        } else {
            ASSERT_TRUE(a[i].r == b[i].r && a[i].g == b[i].g && a[i].b == b[i].b);
        }
    }
    ASSERT_TRUE(a[changed].r > a[changed - 1].r);
    ASSERT_TRUE(a[48 * width + 96].r > a[changed].r);
    ASSERT_TRUE(frozen.SameCounts(reverse));
}

namespace {

bool
SameOrbitPixel(Color16 a, Color16 b)
{
    return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
}

bool
IsReturnTip(Color16 pixel)
{
    // Only the newest magnified return has this warm hue. The live
    // activity cursor uses a paler amber and the overview is always blue.
    return pixel.r > 60'000 && pixel.g > 35'000 && pixel.b < 15'000;
}

// The wide fixtures have room for a close-up in each side margin.
// Each contains a single highlighted return occupying several pixels.
void
CheckTwoReturnTips(std::span<const Color16> pixels, size_t width)
{
    size_t left = 0, right = 0;
    for (size_t i = 0; i < pixels.size(); ++i) {
        if (!IsReturnTip(pixels[i]))
            continue;
        if (i % width < width / 2)
            ++left;
        else
            ++right;
    }
    ASSERT_TRUE(left > 1 && right > 1);
}

// Opt-in preview images use the actual presenter pixels. The queued save
// test below separately verifies all sixteen bits of the production PNG.
void
SaveOrbitPreview(std::string_view name, std::span<const Color16> pixels, size_t pitch)
{
    const auto &destination = TestFramework::CurrentOptions().OutputDirectory;
    if (destination.empty())
        return;
    const auto folder = std::filesystem::absolute(destination);
    std::filesystem::create_directories(folder);
    std::vector<unsigned char> rgb;
    rgb.reserve(3 * pixels.size());
    for (const auto &pixel : pixels) {
        rgb.push_back(static_cast<unsigned char>(pixel.r >> 8));
        rgb.push_back(static_cast<unsigned char>(pixel.g >> 8));
        rgb.push_back(static_cast<unsigned char>(pixel.b >> 8));
    }
    const auto path = folder / std::format("{}.png", name);
    ASSERT_EQ(lodepng::encode(
                  path.string(), rgb, unsigned(pitch), unsigned(pixels.size() / pitch), LCT_RGB, 8),
              0u);
}

struct OrbitPoint {
    double x, y;
};

// An attracting cycle contracts slowly enough to leave visible returns
// in each magnification after the last points share an overview pixel.
std::vector<OrbitPoint>
AttractingOrbit(OrbitPoint c)
{
    std::vector<OrbitPoint> samples;
    OrbitPoint z{};
    for (size_t i = 0; i < 4096; ++i) {
        samples.push_back(z);
        z = {z.x * z.x - z.y * z.y + c.x, 2 * z.x * z.y + c.y};
    }
    return samples;
}

// Synthetic host prefix. These cases use neither CUDA initialization nor a GL context.
RenderFrame
PreviewFixture(uint64_t sequence, uint64_t completed, uint64_t epoch)
{
    RenderFrame frame{};
    frame.SequenceNumber = sequence;
    frame.IsProgressive = true;
    frame.OutputWidth = 480;
    frame.OutputHeight = 270;
    const FractalShark::RefOrbitProgressInfo info{
        FractalShark::RefOrbitProgressBackend::Ntt, 3072, completed, 16'045, 480, 270};
    frame.Progress = std::make_unique<FractalShark::RefOrbitProgressFrame>(
        info, epoch, uint64_t{0}, FractalShark::RefOrbitDensity{480, 270, -4, 2, 8, 4});
    return frame;
}

} // namespace

TEST(ReferenceOrbitView_MagnifiedReturns)
{
    // A slowly attracting period-two orbit. At this point the last 512
    // samples still trace two spirals, each smaller than an overview pixel.
    const auto samples = AttractingOrbit({-1.244, 0.05});
    const std::span<const OrbitPoint> prefix{samples};
    for (const size_t height : {1080u, 2160u}) {
        if (height > 1080 && TestFramework::CurrentOptions().OutputDirectory.empty())
            continue;
        const size_t width = height * 16 / 9;
        FractalShark::RefOrbitDisplay image{1, width, height};
        image.Resize(width, height);
        const auto &v = image.View;
        FractalShark::RefOrbitDensity full(width,
                                           height,
                                           double(v.GetMinX()),
                                           double(v.GetMaxY()),
                                           double(v.GetMaxX() - v.GetMinX()),
                                           double(v.GetMaxY() - v.GetMinY()));
        full.AddSamples(prefix);
        std::vector<Color16> stored;
        full.Colorize(stored);
        SaveOrbitPreview(std::format("spirals-{}-stored", height), stored, width);

        CheckTwoReturnTips(stored, width);
        std::vector<Color16> other(width * height);
        // Reserve the whole field to obtain the unannotated base layer.
        // Every occupied overview pixel must survive the decoration.
        full.Colorize(other, height);
        uint64_t visits = 0;
        full.ForEachOccupied([&](size_t x, size_t y, uint64_t count) {
            visits += count;
            ASSERT_TRUE(SameOrbitPixel(stored[y * width + x], other[y * width + x]));
        });
        ASSERT_EQ(visits, samples.size());

        size_t publications = 0;
        FractalShark::RefOrbitProgressSink sink{
            width,
            height,
            [] { return true; },
            [&](const FractalShark::RefOrbitProgressInfo &info,
                const FractalShark::RefOrbitDensity &density) {
                ++publications;
                if (info.Completed + 1 != samples.size())
                    return;
                ASSERT_TRUE(full.SameCounts(density));
                density.Colorize(other);
                ASSERT_TRUE(std::ranges::equal(stored, other, SameOrbitPixel));
                FractalShark::RefOrbitProgressFrame frame{info, 0, 0, density};
                frame.Colorize(other);
                CheckTwoReturnTips(other, width);
                SaveOrbitPreview(std::format("spirals-{}-live", height), other, width);
            }};
        // Put the ring seam in the middle of the close-ups, on an odd
        // return. Traversing the underlying storage out of order changes
        // both the brightness gradient and which dots are highlighted.
        const std::chrono::steady_clock::time_point start{};
        FractalShark::RefOrbitProgress progress{sink, start};
        for (const size_t length : {3701u, 4096u})
            progress.Batch(prefix.first(length),
                           FractalShark::RefOrbitProgressBackend::Direct,
                           64,
                           length - 1,
                           16'045,
                           false,
                           start + FractalShark::RefOrbitProgress::Interval * int(publications + 1));
        ASSERT_EQ(publications, size_t{2});
    }
}

TEST(ReferenceOrbitView_SampleCaptions)
{
    // Each group spans half an overview pixel. The same 256x close-up
    // fits at both 540p and 360p, with different room for its caption.
    const auto check = [](size_t height, size_t pairs, size_t clipped, std::string_view caption) {
        const size_t width = height * 16 / 9;
        FractalShark::RefOrbitDensity density{
            width, height, 0, double(height), double(width), double(height)};
        for (size_t i = 0; i < pairs; ++i) {
            const double offset = i % 2 ? 0.75 : 0.25;
            density.Add(double(width * 2 / 5) + offset, double(height / 2));
            density.Add(double(width * 3 / 5) + offset, double(height / 2));
        }
        for (size_t i = 0; i < clipped; ++i)
            density.Add(-1, 0);

        std::vector<Color16> pixels;
        density.Colorize(pixels);
        if (caption.empty()) {
            // Even the fraction alone would be illegible at this size.
            ASSERT_TRUE(std::ranges::none_of(pixels, IsReturnTip));
            return;
        }
        CheckTwoReturnTips(pixels, width);
        SaveOrbitPreview(std::format("captions-{}-{}", height, pairs * 2 + clipped), pixels, width);

        // Both outer thirds are empty below their respective rims. Compare
        // the entire area to one centered line, including the blank margins
        // down to the bottom edge, to catch stray, wrapped or clipped text.
        constexpr double scale = 0.82;
        constexpr Color16 ink{40500, 51200, 58000, UINT16_MAX};
        constexpr auto background = FractalShark::RefOrbitDensity::Background;
        std::vector<Color16> expected(pixels.size(), background);
        const FractalShark::RefOrbitDrawing::Canvas canvas{expected, width};
        for (const char id : {'A', 'B'}) {
            const auto text = std::format("{}  {}", id, caption);
            const double lineWidth = FractalShark::RefOrbitDrawing::Length(text) * scale;
            const double radius = std::floor(0.22 * double(height));
            const double left = 0.18 * double(width);
            const double center = id == 'A' ? left : double(width) - left;
            const double bottom = double(height) * (id == 'A' ? 1 : 2) / 3 + radius;
            ASSERT_TRUE(lineWidth + 4 <= 2 * radius);
            canvas.Caption({center - lineWidth / 2, bottom + 10 * scale}, scale, text, ink, background);
            for (size_t y = size_t(bottom) + 3; y < height; ++y) {
                const size_t start = y * width + (id == 'A' ? 0 : width - width / 3);
                ASSERT_TRUE(std::equal(expected.begin() + start,
                                       expected.begin() + start + width / 3,
                                       pixels.begin() + start,
                                       SameOrbitPixel));
            }
        }
    };
    check(540, 32, 0, "256x / 32 OF 64 SAMPLES");
    check(540, 32, 8, "256x / 32 OF 72 SAMPLES");
    check(540, 300, 0, "256x  256/512 SAMPLES");
    check(360, 300, 0, "256x  256/512");
    check(288, 300, 0, "");
}

TEST(ReferenceOrbitView_HigherPeriods)
{
    // Centers near the boundaries of four different attracting components.
    // For periods five and six the two busiest groups together account
    // for less than half the visits. All the groups should still be marked.
    struct Cycle {
        size_t Period;
        OrbitPoint Parameter;
    };
    constexpr Cycle cycles[]{{3, {-0.03127421819586005, 0.7499956711946558}},
                             {4, {-0.1528049747444981, 1.0350509071592693}},
                             {5, {0.3617643729687252, 0.6430883486798675}},
                             {6, {-0.16362684426829058, 1.0976489129517448}}};
    constexpr size_t width = 1920, height = 1080;
    for (const auto &[period, parameter] : cycles) {
        const auto samples = AttractingOrbit(parameter);
        FractalShark::RefOrbitDensity density{width, height, -3.75, 2.109375, 7.5, 4.21875};
        const std::span<const OrbitPoint> prefix{samples};
        density.AddSamples(prefix.first(prefix.size() - period));
        std::set<size_t> cells;
        for (const auto &sample : prefix.last(period)) {
            const auto address = density.AddSample(sample);
            ASSERT_TRUE(address.has_value());
            cells.insert(*address);
        }
        ASSERT_EQ(cells.size(), period);
        std::vector<Color16> pixels;
        density.Colorize(pixels);
        SaveOrbitPreview(std::format("period-{}-1080", period), pixels, width);
        // Each source has a ring at radius 14. Test a short arc away
        // from the center, where the raw histogram cannot supply a ring.
        for (const auto address : cells) {
            size_t arc = 0;
            for (size_t y = 0; y < 5; ++y) {
                const auto start = address + y * width + 12;
                for (size_t i = start; i < start + 5; ++i)
                    if (!SameOrbitPixel(pixels[i], FractalShark::RefOrbitDensity::Background))
                        ++arc;
            }
            ASSERT_TRUE(arc >= 5);
        }
        CheckTwoReturnTips(pixels, width);
    }
}

TEST(ReferenceOrbitView_BusiestClusters)
{
    // Reverse a group's arrival order without changing its histogram.
    // Only the two close-ups should be sensitive to the order. The central
    // group is spread over more pixels than either outlying group.
    const auto render = [](std::array<size_t, 3> hits, size_t reverse) {
        FractalShark::RefOrbitDensity density{1280, 720, 0, 720, 1280, 720};
        const auto group = [&](size_t index, size_t visits, double x, double span) {
            for (size_t i = 0; i < visits; ++i) {
                const double t = double(reverse == index ? visits - 1 - i : i) / visits;
                density.Add(x + t * span, 360 + t * 0.1);
            }
        };
        group(1, hits[0], 480, 0.1);
        group(2, hits[1], 640, 4.0);
        group(3, hits[2], 800, 0.1);
        std::vector<Color16> pixels;
        density.Colorize(pixels);
        return pixels;
    };
    constexpr std::array<size_t, 3> hits{80, 252, 180};
    const auto all = render(hits, 0);
    ASSERT_TRUE(std::ranges::equal(all, render(hits, 1), SameOrbitPixel));
    ASSERT_FALSE(std::ranges::equal(all, render(hits, 2), SameOrbitPixel));
    ASSERT_FALSE(std::ranges::equal(all, render(hits, 3), SameOrbitPixel));

    // The last 512 visits to a period-three orbit leave one group a
    // single visit short. The middle group must stay unselected as this
    // rotates, even when it ties for first place.
    std::array<size_t, 3> balanced{170, 171, 171};
    for (size_t phase = 0; phase < balanced.size(); ++phase) {
        const auto current = render(balanced, 0);
        CheckTwoReturnTips(current, 1280);
        ASSERT_TRUE(std::ranges::equal(current, render(balanced, 2), SameOrbitPixel));
        std::ranges::rotate(balanced, balanced.begin() + 1);
    }
}

TEST(ReferenceOrbitView_PortraitLayout)
{
    // Align the sources with the two vertical leaders. A caption below
    // the upper close-up would cross its leader and obscure the simple
    // connection to the source. Expect it in the empty upper margin.
    constexpr size_t width = 720, height = 1280;
    FractalShark::RefOrbitDensity density{width, height, 0, height, width, height};
    for (size_t i = 0; i < FractalShark::RefOrbitDensity::RecentLimit / 2; ++i) {
        const double offset = double(i) / 512;
        density.Add(165 + offset, 660 + offset);
        density.Add(555 + offset, 620 - offset);
    }
    std::vector<Color16> pixels;
    density.Colorize(pixels);
    SaveOrbitPreview("portrait-1280", pixels, width);
    CheckTwoReturnTips(pixels, width);
    const auto top = std::span<const Color16>{pixels}.first(width * (height / 5));
    ASSERT_TRUE(std::ranges::any_of(top, [](Color16 pixel) { return pixel.r > 30'000; }));
}

TEST(ReferenceOrbitView_CoincidentReturns)
{
    // z^2 - 1 alternates exactly between zero and minus one. Preserve a
    // count of all visits at each source even after the recent ring wraps.
    constexpr size_t width = 1920, height = 1080;
    FractalShark::RefOrbitDensity density{width, height, -3.75, 2.109375, 7.5, 4.21875};
    std::optional<size_t> endpoint;
    const auto addPairs = [&](size_t pairs) {
        for (size_t i = 0; i < pairs; ++i) {
            density.Add(0, 0);
            endpoint = density.Add(-1, 0);
        }
    };
    std::vector<Color16> before, stored;
    addPairs(256);
    density.Colorize(before);
    addPairs(2048 - 256);
    density.Colorize(stored);
    SaveOrbitPreview("repeats-1080-stored", stored, width);
    size_t cells = 0;
    density.ForEachOccupied([&](size_t x, size_t y, uint64_t count) {
        ++cells;
        ASSERT_EQ(count, uint64_t{2048});
        const auto center = y * width + x;
        ASSERT_FALSE(SameOrbitPixel(stored[center + 2], FractalShark::RefOrbitDensity::Background));
        // Only the center intensity and the label should change. The row
        // above the ring must distinguish 2,048 from 256 visits.
        const auto start = center - 36 * width - 80;
        bool changed = false;
        for (size_t row = start; row < start + 18 * width; row += width)
            changed |= !std::equal(
                before.begin() + row, before.begin() + row + 160, stored.begin() + row, SameOrbitPixel);
        ASSERT_TRUE(changed);
    });
    ASSERT_EQ(cells, size_t{2});
    ASSERT_TRUE(std::ranges::none_of(stored, IsReturnTip));
    FractalShark::RefOrbitProgressInfo info{
        FractalShark::RefOrbitProgressBackend::CpuMT9, 64, 4095, 16'045, width, height};
    info.Activity.Advance(endpoint);
    FractalShark::RefOrbitProgressFrame first{info, 0, 0, density};
    first.Colorize(before);
    info.Activity.Advance(endpoint);
    FractalShark::RefOrbitProgressFrame next{info, 0, 0, density};
    next.Colorize(stored);
    ASSERT_FALSE(std::ranges::equal(before, stored, SameOrbitPixel));
    SaveOrbitPreview("repeats-1080-live", stored, width);
    // The idle label can change without manufacturing a completed step,
    // advancing the activity marker, or touching the density image.
    before = stored;
    const auto start = std::chrono::steady_clock::now();
    next.Presented = start;
    ASSERT_FALSE(next.RefreshStatus(stored, RefOrbitPhase::Advancing, start));
    ASSERT_TRUE(next.RefreshStatus(stored, RefOrbitPhase::Fitting, start + std::chrono::seconds(1)));
    ASSERT_FALSE(
        next.RefreshStatus(stored, RefOrbitPhase::Fitting, start + std::chrono::milliseconds(1500)));
    ASSERT_EQ(next.Info.Completed, 4095u);
    ASSERT_EQ(next.Info.Activity.Latest, info.Activity.Latest);
    ASSERT_FALSE(std::ranges::equal(before, stored, SameOrbitPixel));
    ASSERT_TRUE(std::equal(
        before.begin() + width * 42, before.end(), stored.begin() + width * 42, SameOrbitPixel));
    ASSERT_TRUE(next.RefreshStatus(stored, RefOrbitPhase::Recovering, start + std::chrono::seconds(2)));
}

TEST(ReferenceOrbitView_HdrReturnsAndClipping)
{
    // All y components underflow when projected. The constant, much
    // larger x component must not set the scale of the varying axis.
    constexpr size_t width = 960, height = 540;
    FractalShark::RefOrbitDensity density{width, height, -4, 2.25, 8, 4.5};
    struct Sample {
        HDRFloat<double> x, y;
    };
    for (double y : {-1.5, -1.0, 1.0, 1.5})
        density.AddSample(Sample{{0, 1.0}, {-3000, y}});
    const auto frozen = density;
    std::vector<Color16> pixels;
    density.Colorize(pixels);
    SaveOrbitPreview("hdr-540-stored", pixels, width);
    const auto tip = std::ranges::find_if(pixels, IsReturnTip);
    ASSERT_TRUE(tip != pixels.end());
    // A positive imaginary displacement goes up in the magnification.
    ASSERT_TRUE(size_t(tip - pixels.begin()) / width < height / 3);
    size_t cells = 0;
    density.ForEachOccupied([&](size_t, size_t, uint64_t count) {
        ASSERT_EQ(count, uint64_t{4});
        ++cells;
    });
    ASSERT_EQ(cells, size_t{1});
    // A whole recent window outside the viewport retires the old lens.
    // The queued copy still owns its original history and every counter.
    for (size_t i = 0; i < FractalShark::RefOrbitDensity::RecentLimit; ++i)
        ASSERT_FALSE(density.Add(100, 0).has_value());
    ASSERT_TRUE(frozen.SameCounts(density));
    std::vector<Color16> after;
    density.Colorize(after);
    ASSERT_EQ(
        std::ranges::count_if(
            after,
            [](Color16 p) { return !SameOrbitPixel(p, FractalShark::RefOrbitDensity::Background); }),
        1);
    frozen.Colorize(after);
    ASSERT_TRUE(std::ranges::equal(pixels, after, SameOrbitPixel));
}

TEST(ReferenceOrbitView_UnclutteredOverview)
{
    constexpr size_t width = 640, height = 400;
    FractalShark::RefOrbitDensity density{width, height, 0, height, width, height};
    const auto expectPlain = [&] {
        std::vector<Color16> pixels;
        density.Colorize(pixels);
        size_t occupied = 0;
        density.ForEachOccupied([&](size_t, size_t, uint64_t) { ++occupied; });
        const auto drawn = std::ranges::count_if(pixels, [](Color16 p) {
            return !SameOrbitPixel(p, FractalShark::RefOrbitDensity::Background);
        });
        ASSERT_EQ(size_t(drawn), occupied);
    };
    // Diffuse samples give no dominant groups, even on an empty field.
    for (size_t i = 0; i < 16; ++i)
        density.Add(100 + 20 * double(i), 100);
    expectPlain();

    // A sparse history can still obstruct every available close-up. Keep
    // the data visible even when there is no space for a readable inset.
    FractalShark::RefOrbitDensity blocked{1280, 720, 0, 720, 1280, 720};
    for (double x : {230.0, 640.0, 1050.0})
        for (double y : {240.0, 360.0, 480.0})
            blocked.Add(x, y);
    for (size_t i = 0; i < FractalShark::RefOrbitDensity::RecentLimit; ++i)
        blocked.Add(640 + double(i) * 0.0001, 360);
    std::vector<Color16> pixels;
    blocked.Colorize(pixels);
    ASSERT_TRUE(std::ranges::none_of(pixels, IsReturnTip));
    // A focused tail after a dense traversal should not cover the earlier plot.
    for (size_t x = 0; x < width; x += 10)
        for (size_t y = 1; y < height; y += 10)
            density.Add(double(x), double(y));
    for (size_t i = 0; i < FractalShark::RefOrbitDensity::RecentLimit; ++i)
        density.Add(320.0 + i * 0.0001, 200);
    expectPlain();
}

// Replay the native output of CudaReference_PublishedPrefixes without
// launching a renderer or calculating another orbit. The first two words
// are the period and entry count. Each HDR component stores its exponent
// and the raw bits of its binary32 mantissa in separate 64-bit words.
TEST(ReferenceOrbitView_PublishedPrefixes)
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return;
    const auto folder = std::filesystem::absolute(options.OutputDirectory);
    if (!std::filesystem::is_directory(folder))
        return;
    for (const auto &file : std::filesystem::directory_iterator(folder)) {
        const auto stem = file.path().stem().string();
        if (file.path().extension() != ".bin" || !stem.starts_with("orbit-"))
            continue;
        unsigned view{}, bits{}, autoGpu{}, trial{};
        uint64_t limit{}, period{}, entries{};
        std::ifstream metadata(folder / (stem + ".txt"));
        ASSERT_TRUE(bool(metadata >> view >> limit >> bits >> autoGpu >> trial >> period >> entries));
        ASSERT_TRUE(entries > 1 && entries - 1 <= limit);
        ASSERT_EQ(stem, std::format("orbit-{}-{}", view, limit));
        std::ifstream input(file.path(), std::ios::binary);
        const auto word = [&] {
            int64_t value{};
            ASSERT_TRUE(bool(input.read(reinterpret_cast<char *>(&value), sizeof(value))));
            return value;
        };
        ASSERT_EQ(uint64_t(word()), period);
        ASSERT_EQ(uint64_t(word()), entries);
        ASSERT_EQ((file.file_size() - 16) / 32, entries);
        struct Sample {
            double x, y;
        };
        const auto component = [&] {
            const auto exponent = word();
            const auto mantissa = std::bit_cast<float>(uint32_t(word()));
            return std::ldexp(double(mantissa), int(exponent));
        };
        std::vector<Sample> samples;
        samples.reserve(entries);
        for (size_t i = 0; i < entries; ++i)
            samples.push_back({component(), component()});
        ASSERT_TRUE(input.peek() == std::char_traits<char>::eof());
        // The capture reports the requested precision. A short orbit can
        // still need the minimum active window of the smallest GPU bucket.
        constexpr uint64_t limbBits = std::numeric_limits<uint32_t>::digits;
        const auto active = HpShark::GetReferenceEffectivePrecisionLimbs(
            (bits + limbBits - 1) / limbBits, HpShark::BitsToSupportedLimbCount(bits));
        for (const unsigned height : {1080u, 2160u}) {
            const unsigned width = height * 16 / 9;
            FractalShark::RefOrbitDisplay image{1, width, height};
            image.Resize(width, height);
            const auto &v = image.View;
            FractalShark::RefOrbitDensity full(width,
                                               height,
                                               double(v.GetMinX()),
                                               double(v.GetMaxY()),
                                               double(v.GetMaxX() - v.GetMinX()),
                                               double(v.GetMaxY() - v.GetMinY()));
            for (const auto &sample : samples)
                full.AddSample(sample);
            const auto save = [&](std::string_view name, std::span<const Color16> pixels, size_t pitch) {
                SaveOrbitPreview(std::format("{}-{}-{}", stem, height, name), pixels, pitch);
            };
            // Replay the real 1024-step output boundaries. At each tick the
            // producer sees the growing prefix. As on a busy display, consume
            // only the newest publication at the end of the trace.
            size_t updates = 0;
            FractalShark::RefOrbitProgressSink sink{
                width,
                height,
                [] { return true; },
                [&](const FractalShark::RefOrbitProgressInfo &info,
                    const FractalShark::RefOrbitDensity &density) {
                    ASSERT_EQ(info.Activity.Latest, updates % FractalShark::RefOrbitActivity::Slots);
                    ++updates;
                    ASSERT_EQ(info.Width, width);
                    ASSERT_EQ(info.Height, height);
                    if (info.Completed != entries - 1)
                        return;
                    // Quantization can conceal a missing hit. Compare exact
                    // counts before drawing the live display and stored image.
                    ASSERT_TRUE(full.SameCounts(density));
                    FractalShark::RefOrbitProgressFrame frame{info, 0, 0, density};
                    std::vector<Color16> pixels(info.Width * info.Height);
                    frame.Colorize(pixels);
                    save("live", pixels, info.Width);
                }};
            const std::chrono::steady_clock::time_point start{};
            FractalShark::RefOrbitProgress progress{sink, start};
            constexpr size_t chunk = 1024;
            const std::span<const Sample> prefix{samples};
            const size_t batches = (prefix.size() - 2) / chunk + 1;
            for (size_t batch = 1; batch <= batches; ++batch) {
                const auto done = std::min(batch * chunk, prefix.size() - 1);
                progress.Batch(prefix.first(done + 1),
                               FractalShark::RefOrbitProgressBackend::Ntt,
                               active,
                               done,
                               limit,
                               false,
                               start + std::chrono::milliseconds(500 * batch));
            }
            ASSERT_EQ(updates, batches);
            full.Colorize(image.Colors);
            save("stored", image.Colors, width);
        }
    }
}

TEST(ReferenceOrbitView_BatchDensity)
{
    struct Sample {
        double x, y;
    };
    const std::vector<Sample> data{{0, 0}, {1, 1}, {1, 1}, {-0.5, 0.5}, {8, 9}, {-1, 0}};
    const std::span<const Sample> prefix{data};
    const std::chrono::steady_clock::time_point start{};
    bool current = true;
    size_t calls = 0;
    FractalShark::RefOrbitProgressSink sink{
        3840,
        2160,
        [&] { return current; },
        [&](const FractalShark::RefOrbitProgressInfo &info,
            const FractalShark::RefOrbitDensity &density) {
            ++calls;
            ASSERT_EQ(info.Width, sink.Width);
            ASSERT_EQ(info.Height, sink.Height);
            ASSERT_EQ(info.Limit, uint64_t{16'045});
            ASSERT_EQ(info.ActiveLimbs, uint32_t{2304});
            ASSERT_TRUE(info.Description().find("GPU Direct Convolution") != std::string::npos);
            ASSERT_EQ(info.Completed, calls == 1 ? uint64_t{2} : uint64_t{5});
            uint64_t total = 0;
            density.ForEachOccupied([&](size_t, size_t, uint64_t count) { total += count; });
            ASSERT_EQ(total, calls == 1 ? uint64_t{3} : uint64_t{5});
            // Match a full independent redraw, including points arriving
            // during the throttle interval and an off-screen point.
            FractalShark::RefOrbitDisplay image{1, info.Width, info.Height};
            image.Resize(info.Width, info.Height);
            const auto &v = image.View;
            FractalShark::RefOrbitDensity full(info.Width,
                                               info.Height,
                                               double(v.GetMinX()),
                                               double(v.GetMaxY()),
                                               double(v.GetMaxX() - v.GetMinX()),
                                               double(v.GetMaxY() - v.GetMinY()));
            for (const auto &sample : prefix.first(info.Completed + 1))
                full.Add(sample.x, sample.y);
            ASSERT_TRUE(full.SameCounts(density));
        }};
    FractalShark::RefOrbitProgress progress{sink, start};
    const auto batch = [&](uint64_t done, int ms, bool terminal) {
        progress.Batch(prefix.first(done + 1),
                       FractalShark::RefOrbitProgressBackend::Direct,
                       2304,
                       done,
                       16'045,
                       terminal,
                       start + std::chrono::milliseconds(ms));
    };
    batch(1, 499, false);
    ASSERT_EQ(calls, size_t{0});
    batch(2, 500, false);
    batch(3, 625, false);
    batch(3, 999, false);
    batch(2, 1000, false);
    current = false;
    batch(4, 1000, false);
    ASSERT_EQ(calls, size_t{1});
    current = true;
    batch(5, 1000, true);
    ASSERT_EQ(calls, size_t{2});

    FractalShark::RefOrbitProgress shortRun{sink, start};
    shortRun.Batch(prefix,
                   FractalShark::RefOrbitProgressBackend::Ntt,
                   3072,
                   5,
                   5,
                   true,
                   start + std::chrono::seconds(1));
    ASSERT_EQ(calls, size_t{2});

    // At nonstandard aspect ratios, an ulp in the half-width or half-height
    // can move the origin over a bin boundary. Include both orientations.
    for (const auto [width, height] : {std::pair{992u, 600u},
                                       std::pair{600u, 992u},
                                       std::pair{2046u, 1080u},
                                       std::pair{1080u, 2046u},
                                       std::pair{1279u, 719u}}) {
        calls = 0;
        sink.Width = width;
        sink.Height = height;
        FractalShark::RefOrbitProgress resized{sink, start};
        resized.Batch(prefix.first(3),
                      FractalShark::RefOrbitProgressBackend::Direct,
                      2304,
                      2,
                      16'045,
                      false,
                      start + FractalShark::RefOrbitProgress::Delay);
        ASSERT_EQ(calls, size_t{1});
    }
}

TEST(ReferenceOrbitView_CpuStrideAndSparseWaypoints)
{
    // Same wall-clock target for a slow wide product and a cheap reuse step.
    ASSERT_EQ(FractalShark::RefOrbitProgress::CpuStride(1024, std::chrono::milliseconds{25}), 4096u);
    ASSERT_EQ(FractalShark::RefOrbitProgress::CpuStride(1024, std::chrono::milliseconds{400}), 256u);
    ASSERT_EQ(FractalShark::RefOrbitProgress::CpuStride(1, std::chrono::seconds{1}), 1u);
    ASSERT_EQ(FractalShark::RefOrbitProgress::CpuStride(1024, std::chrono::milliseconds{0}), 1u << 20);
    struct Sample {
        double x, y;
    };
    const std::array<Sample, 2> samples{{{0, 0}, {-1, 0}}};
    const std::chrono::steady_clock::time_point start{};
    for (auto backend : {FractalShark::RefOrbitProgressBackend::CpuST,
                         FractalShark::RefOrbitProgressBackend::CpuMT3,
                         FractalShark::RefOrbitProgressBackend::CpuMT9}) {
        size_t calls = 0;
        FractalShark::RefOrbitProgressSink sink{
            160,
            120,
            [] { return true; },
            [&](const FractalShark::RefOrbitProgressInfo &info,
                const FractalShark::RefOrbitDensity &density) {
                ++calls;
                ASSERT_TRUE(info.Backend == backend);
                ASSERT_TRUE(info.Description().find(info.CaptionLabel()) != std::string::npos);
                ASSERT_EQ(info.Completed, 1000 * calls);
                uint64_t hits = 0;
                density.ForEachOccupied([&](size_t, size_t, uint64_t amount) { hits += amount; });
                ASSERT_EQ(hits, calls == 3 ? 2u : 1u);
                const auto &cursor = info.Activity;
                ASSERT_EQ(cursor.Endpoints[cursor.Latest].has_value(), calls != 2);
            }};
        FractalShark::RefOrbitProgress progress{sink, start};
        const auto publish = [&](uint64_t steps, size_t stored, int ms) {
            progress.Batch(std::span<const Sample>{samples}.first(stored),
                           backend,
                           512,
                           steps,
                           5000,
                           false,
                           start + std::chrono::milliseconds{ms});
        };
        publish(1000, 1, 500);
        publish(1000, 1, 1000);
        publish(2000, 1, 1000);
        publish(3000, 2, 1500);
        ASSERT_EQ(calls, 3u);
    }
}

TEST(ReferenceOrbitView_LiveActivity)
{
    // Forty growing prefixes arrive in five seconds. Only ten of them
    // should publish. Include a clipped endpoint and a return after a gap.
    struct Sample {
        double x, y;
    };
    constexpr size_t width = 320, height = 180;
    std::vector<Sample> samples(41, Sample{0, 0});
    samples[12] = {100, 0};
    samples[24] = {1, 0};
    size_t updates = 0;
    std::optional<size_t> origin;
    std::optional<FractalShark::RefOrbitActivity> first;
    std::vector<Color16> prior;
    const auto equal = [](Color16 a, Color16 b) {
        return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
    };
    FractalShark::RefOrbitProgressSink sink{
        width,
        height,
        [] { return true; },
        [&](const FractalShark::RefOrbitProgressInfo &info,
            const FractalShark::RefOrbitDensity &density) {
            const auto &activity = info.Activity;
            ASSERT_EQ(activity.Latest, updates % FractalShark::RefOrbitActivity::Slots);
            ++updates;
            ASSERT_EQ(info.Completed, 4 * updates);
            const auto endpoint = activity.Endpoints[activity.Latest];
            if (updates == 1) {
                first = activity;
                origin = endpoint;
                ASSERT_TRUE(origin.has_value());
            }
            ASSERT_EQ(endpoint.has_value(), updates != 3);
            ASSERT_EQ(endpoint == origin, updates != 3 && updates != 6);

            std::vector<Color16> stored, live(width * height);
            density.Colorize(stored);
            FractalShark::RefOrbitProgressFrame frame{info, 0, 0, density};
            frame.Colorize(live);
            uint64_t total = 0;
            density.ForEachOccupied([&](size_t x, size_t y, uint64_t count) {
                total += count;
                ASSERT_TRUE(equal(stored[y * width + x], live[y * width + x]));
            });
            ASSERT_EQ(total, info.Completed + 1 - (updates >= 3 ? 1 : 0));
            // Ignore the top strip and the actual data pixels. Repeated
            // arrivals at one pixel must visibly advance the cursor, while
            // a clipped endpoint must leave no stale cursor behind.
            size_t marks = 0, changed = 0;
            for (size_t i = width * (height / 3); i < live.size(); ++i) {
                if (!equal(live[i], stored[i])) {
                    ++marks;
                    if (!prior.empty() && !equal(prior[i], live[i]))
                        ++changed;
                }
            }
            ASSERT_EQ(marks != 0, endpoint.has_value());
            if (updates == 2)
                ASSERT_TRUE(changed > 0);
            prior = std::move(live);
        }};
    const std::chrono::steady_clock::time_point start{};
    FractalShark::RefOrbitProgress progress{sink, start};
    const std::span<const Sample> prefix{samples};
    for (size_t i = 1; i < samples.size(); ++i)
        progress.Batch(prefix.first(i + 1),
                       FractalShark::RefOrbitProgressBackend::Ntt,
                       3072,
                       i,
                       16'045,
                       false,
                       start + std::chrono::milliseconds(125 * i));
    ASSERT_EQ(updates, size_t{10});
    ASSERT_TRUE(first && first->Latest == 0 && !first->Endpoints[1]);
}

TEST(ReferenceOrbitView_PreviewQueue)
{
    FrameCompletionQueue queue;
    queue.Push(PreviewFixture(1, 1024, 0));
    queue.Push(PreviewFixture(0, 1024, 0));
    queue.Push(PreviewFixture(0, 2048, 0));
    RenderFrame first{};
    ASSERT_TRUE(queue.TryPopNextInOrder(0, first));
    ASSERT_TRUE(first.Progress && !first.IsFinal);
    ASSERT_EQ(first.Progress->Info.Completed, uint64_t{2048});
    ASSERT_FALSE(queue.TryPopNextInOrder(0, first));
    queue.PushTombstone(1);
    RenderFrame tombstone{};
    ASSERT_TRUE(queue.TryPopNextInOrder(1, tombstone));
    ASSERT_TRUE(tombstone.IsFinal && !tombstone.Progress && !tombstone.ColorData);
    queue.Push(PreviewFixture(2, 1024, 0));
    RenderFrame finalFrame{};
    finalFrame.SequenceNumber = 2;
    finalFrame.IsFinal = true;
    queue.Push(std::move(finalFrame));
    queue.Push(PreviewFixture(2, 2048, 0));
    ASSERT_TRUE(queue.TryPopNextInOrder(2, finalFrame));
    ASSERT_TRUE(!finalFrame.Progress && finalFrame.IsFinal);
    ASSERT_FALSE(queue.TryPopNextInOrder(2, finalFrame));

    // Exercise the text strip and its small-window bar-only fallback.
    for (const size_t width : {1, 128, 480, 1280}) {
        const size_t height = std::max<size_t>(1, width / 2);
        auto &frame = *first.Progress;
        frame.Info.Width = width;
        frame.Info.Height = height;
        frame.Density.emplace(width, height, -4, 2, 8, 4);
        std::vector<Color16> colors(width * height);
        frame.Colorize(colors);
        ASSERT_FALSE(frame.Density.has_value());
        ASSERT_TRUE(colors.back().a == UINT16_MAX);

        // Both engines publish the same ink for the same visits. Only
        // windows with space for the caption should expose the backend.
        auto direct = frame.Info;
        direct.Backend = FractalShark::RefOrbitProgressBackend::Direct;
        FractalShark::RefOrbitProgressFrame other{
            direct, 0, 0, FractalShark::RefOrbitDensity{width, height, -4, 2, 8, 4}};
        std::vector<Color16> alternate(width * height);
        other.Colorize(alternate);
        const bool same = std::ranges::equal(colors, alternate, [](Color16 a, Color16 b) {
            return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
        });
        ASSERT_EQ(same, width <= 128);
    }
}

// Exercise the headless portion of presentation. A queued supersedable
// preview may be stale before it reaches the consumer. A non-supersedable
// preview still honors global abort. Neither may replace the last render.
TEST(ReferenceOrbitView_CpuPreviewInvalidation)
{
    AbortMonitor abort{false};
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetNumIterations<uint32_t>(128);
    fractal.EnqueueCommand("initial frame", [](Fractal &f) { f.ForceRecalc(); }, true).Wait();
    RenderFrame first{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, first));
    ASSERT_TRUE(first.ViewState && first.ColorData);
    RenderOverlayTestAccess::Present(pool, first);
    const auto generation = RenderOverlayTestAccess::Generation(pool);
    ASSERT_TRUE(generation > 0);
    auto makePreview = [&](FractalShark::RefOrbitProgressBackend backend, uint64_t stamp) {
        auto frame = PreviewFixture(1, 8192, first.ViewState->DisplayEpoch);
        frame.Progress->Info.Backend = backend;
        frame.Progress->EnqueueGeneration = stamp;
        return frame;
    };
    auto report = pool.DescribeDisplayed();
    const auto rendered = report.Body;
    ASSERT_TRUE(report.Rendering.contains("Benchmark data"));
    ASSERT_FALSE(rendered.empty());
    auto preview = makePreview(FractalShark::RefOrbitProgressBackend::CpuST, generation);
    ASSERT_TRUE(RenderOverlayTestAccess::PresentPreview(pool, preview));
    report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Body.contains("8192 / 16045"));
    ASSERT_TRUE(report.Rendering.empty() && report.Reference.empty());
    ASSERT_EQ(report.Body, report.Clipboard);
    ASSERT_EQ(pool.GetLastPresentedView()->NumIterations, IterTypeFull{128});
    auto delayed = makePreview(FractalShark::RefOrbitProgressBackend::CpuST, generation);
    fractal
        .EnqueueCommand(
            "supersede preview",
            [](Fractal &f) {
                f.SetNumIterations<uint32_t>(256);
                f.ForceRecalc();
            },
            true)
        .Wait();
    ASSERT_TRUE(RenderOverlayTestAccess::Generation(pool) > generation);
    ASSERT_FALSE(RenderOverlayTestAccess::PresentPreview(pool, delayed));
    ASSERT_TRUE(delayed.Progress->Density.has_value());
    RenderOverlayTestAccess::CancelPreview(pool);
    report = pool.DescribeDisplayed();
    ASSERT_EQ(report.Body, rendered);
    for (auto backend : {FractalShark::RefOrbitProgressBackend::CpuMT3,
                         FractalShark::RefOrbitProgressBackend::CpuMT9}) {
        auto live = makePreview(backend, 0);
        const auto expected = live.Progress->Info.Description();
        ASSERT_TRUE(RenderOverlayTestAccess::PresentPreview(pool, live));
        report = pool.DescribeDisplayed();
        ASSERT_EQ(report.Body, expected);
        auto interrupted = makePreview(backend, 0);
        abort.SetStopCalculating(true);
        ASSERT_FALSE(RenderOverlayTestAccess::PresentPreview(pool, interrupted));
        ASSERT_TRUE(interrupted.Progress->Density.has_value());
        RenderOverlayTestAccess::CancelPreview(pool);
        report = pool.DescribeDisplayed();
        ASSERT_EQ(report.Body, rendered);
        abort.ResetStopCalculating();
    }
    RenderFrame next{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, next));
    ASSERT_TRUE(next.IsFinal && next.ColorData && next.ViewState);
    RenderOverlayTestAccess::Present(pool, next);
    ASSERT_EQ(pool.GetLastPresentedView()->NumIterations, IterTypeFull{256});
    ASSERT_FALSE(fractal.OrbitViewRequested());
}

TEST(RenderDetails_HierarchicalBreakdown)
{
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    auto view = pool.RecalculateForDetails("report fixture", [](Fractal &f) { f.ForceRecalc(); }).get();
    ASSERT_TRUE(view);
    auto &reference = view->Facts.Reference.emplace();
    reference.Cached = true;
    auto &stats = reference.ReturnMap.emplace();
    const auto empty = Fractal::FormatRenderDetails(*view, false, false);
    ASSERT_TRUE(empty.Reference.contains("Return-map skips = 0 (0.00%)"));
    ASSERT_FALSE(empty.Reference.contains("Polynomial blocks:"));

    // A zoom near View 35. The two protected prefixes make the nominal
    // lengths times the number of applications a substantial overestimate.
    stats.Direct = 3'236'734;
    stats.HistoryCpuUpdates = 52'833;
    stats.Replayed = 81;
    stats.CpuUpdates = stats.Direct - 1 + stats.HistoryCpuUpdates + stats.Replayed;
    stats.GpuSamples = 4'000'000; // Physical lookahead must not enter the denominator.
    stats.StartingEngine = RefOrbitBackend::HierarchicalGpuNtt;
    stats.Precision.BaseBits = 86'848;
    stats.Precision.ExtraBits = 384;
    stats.Precision.InterpolationBits = 128;
    reference.WorkingBits = 87'232;
    const auto addLevel = [&](uint64_t start, uint64_t length, uint64_t prefix, uint64_t applications) {
        auto &level = stats.PolynomialLevels.emplace_back();
        level.Start = start;
        level.Length = length;
        level.ProtectedPrefix = prefix;
        level.ProtectedSteps = prefix * applications;
        level.Applications = applications;
        level.Skipped = (length - prefix) * applications;
        ++stats.Levels;
        stats.ProtectedSteps += level.ProtectedSteps;
        stats.Endpoints += applications;
        stats.Repeated += level.Skipped - applications;
    };
    addLevel(52'859, 52'859, 6'720, 5);
    addLevel(317'154, 26'427, 0, 1);
    addLevel(370'013, 13'216, 0, 1);
    addLevel(422'872, 1'661, 0, 1);
    addLevel(452'276, 452'276, 264'345, 11);
    addLevel(5'427'312, 6'608, 0, 1);
    addLevel(5'453'739, 3'307, 0, 1);
    auto &first = stats.PolynomialLevels.front();
    first.Terms = 3;
    first.CoefficientBits = {2880, 1920, 960};
    first.Training = {52858, 0, 52858, 182, 0};
    const auto summary = Fractal::FormatRenderDetails(*view, false, false);
    ASSERT_TRUE(summary.Reference.contains("Reference source = Cached"));
    ASSERT_TRUE(summary.Reference.contains("Starting engine = GPU NTT - Hierarchical"));
    ASSERT_TRUE(summary.Reference.contains("Guard bits = Auto (384 extra bits at fixed coordinates)"));
    ASSERT_TRUE(summary.Reference.contains("Full arithmetic width = 87232 bits"));
    ASSERT_TRUE(summary.Reference.contains("Projection error bound = 1 ULP per component"));
    ASSERT_FALSE(summary.Reference.contains("PerturbationAlg"));
    ASSERT_FALSE(summary.Reference.contains("samples"));
    ASSERT_FALSE(summary.Reference.contains("Intermediate reuse:"));
    ASSERT_TRUE(summary.Reference.find("Work summary:") <
                summary.Reference.find("Reference precision:"));
    ASSERT_TRUE(summary.Reference.find("Engine work:") < summary.Reference.find("Polynomial blocks:"));
    ASSERT_TRUE(summary.Reference.contains("Reference steps (excluding Z0) = 5585889"));
    ASSERT_TRUE(summary.Reference.contains("Ordinary recurrence steps = 3236734 (57.94%)"));
    ASSERT_TRUE(summary.Reference.contains("Return-map skips = 2349155 (42.06%)"));
    ASSERT_TRUE(
        summary.Reference.contains("Training history (CPU updates / GPU orbit points) = 52833 / 0"));
    ASSERT_TRUE(
        summary.Reference.contains("CPU updates including training history and recovery = 3289647"));
    ASSERT_TRUE(summary.Reference.contains("Level 5 starting at Z452276"));
    ASSERT_TRUE(summary.Reference.contains("2067241"));
    ASSERT_TRUE(summary.Reference.contains("Training rows (CPU / CUDA / shared) = 0 / 52858 / 0"));
    ASSERT_TRUE(summary.Reference.contains("Coefficient bits = 2880, 1920, 960"));
    ASSERT_FALSE(summary.Rendering.contains("Return-map skips"));
    ASSERT_TRUE(summary.Body.contains("Return-map skips = 2349155 (42.06%)"));
    ASSERT_TRUE(summary.Clipboard.starts_with(summary.Body));
    ASSERT_TRUE(summary.Clipboard.contains("Bounding box:"));
    stats.InterpolationLengths.push_back({64, 2, 133, 2}); // Two jumps and five interiors.
    stats.NestedCandidates = 1;
    stats.LongestNestedCandidate = 64;
    stats.LongestNestedPairs = 5;
    stats.LongestNestedTrials = 3;
    stats.MaxInterpolationDepth = 2;
    stats.NestedApplications = 2;
    stats.NestedSteps = 133;
    stats.PrefixMarginLimit = 335;
    stats.InterpolationBlocks = 2;
    stats.InterpolationRows = 131;
    stats.SparseAnchors = 5;
    stats.InterpolationDeviceProducts = 54;
    stats.InterpolationDeferred = 1;
    stats.InterpolationDeferredSteps = 64;
    stats.Endpoints += 2;
    stats.Repeated += 131;
    const auto jumps = Fractal::FormatRenderDetails(*view, false, false);
    ASSERT_TRUE(jumps.Reference.contains("Interpolated blocks:"));
    ASSERT_TRUE(jumps.Reference.contains("Longest candidate (steps) = 64"));
    ASSERT_TRUE(jumps.Reference.contains("Observed pairs / trials = 5 / 3"));
    ASSERT_TRUE(jumps.Reference.contains("Completed nested jumps = 2"));
    ASSERT_TRUE(jumps.Reference.contains("CUDA scalar products for endpoints = 54"));
    ASSERT_TRUE(jumps.Reference.contains("deferred for a longer return (count / steps) = 1 / 64"));
    ASSERT_TRUE(jumps.Reference.contains("Steps skipped by nested jumps = 133"));
    ASSERT_TRUE(jumps.Reference.contains("First orbit point without spare margin = Z335"));
    ASSERT_TRUE(jumps.Reference.contains("Polynomial / interpolated skips = 2349155 / 133"));

    // When the reference was replaced, the old attempt cannot claim
    // any saved work or a one-ULP guarantee for the ordinary result.
    stats.FailureIndex = 101;
    const auto failed = Fractal::FormatRenderDetails(*view, false, false);
    ASSERT_TRUE(failed.Reference.contains("Discarded orbit points (excluding Z0) = 100"));
    ASSERT_FALSE(failed.Body.contains("Return-map skips"));
    ASSERT_FALSE(failed.Clipboard.contains("1 ULP"));
}

TEST(ReferenceOrbitView_PinNavigationWarnings)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(64, 64, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    const MenuState menu{fractal};
    constexpr auto pin = static_cast<uint32_t>(FractalCommand::PinReferenceOrbit);
    ASSERT_FALSE(menu.CommandEnabled(pin));
    ASSERT_FALSE(menu.IsChecked(pin));
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.SetNumIterations<uint64_t>(128);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));
    const PointZoomBBConverter wide(HighPrecision{0},
                                    HighPrecision{0},
                                    HighPrecision{1e10},
                                    PointZoomBBConverter::TestMode::Disabled);
    // RecalculateForDetails is the normal queue path and returns the same
    // immutable facts as a displayed frame. Recoloring must keep its warnings.
    uint64_t sequence = 0;
    const auto render = [&](const PointZoomBBConverter &view, bool warned) {
        const auto result = pool.RecalculateForDetails("pin navigation",
                                                       [&](Fractal &f) {
                                                           f.RecenterViewCalc(view);
                                                           f.ForceRecalc();
                                                       })
                                .get();
        ASSERT_TRUE(result && result->Facts.Reference);
        RenderFrame frame{};
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence++, frame));
        ASSERT_EQ(!frame.Overlay.PinWarningLines.empty(), warned);
        RenderOverlayTestAccess::Present(pool, frame);
        return *result->Facts.Reference;
    };
    const auto original = render(wide, false);
    ASSERT_TRUE(original.InternalPeriodMaybeZero && !original.Pinned);
    ASSERT_TRUE(menu.CommandEnabled(pin));
    const auto toggle = [&] {
        fractal.EnqueueMutation("pin test orbit", [](Fractal &f) { f.ToggleReferenceOrbitPin(); })
            .Wait();
    };
    toggle();
    ASSERT_TRUE(menu.IsChecked(pin));
    const auto same = render(wide, false);
    ASSERT_TRUE(same.Pinned && same.PinWarnings.empty());
    const auto deep = wide.ZoomedAtCenter(-0.3);
    const auto zoom = render(deep, true);
    ASSERT_EQ(zoom.Generation, original.Generation);
    ASSERT_TRUE(zoom.Cached && zoom.Pinned);
    const auto zoomReport = pool.DescribeDisplayed();
    ASSERT_TRUE(zoomReport.Reference.contains("View smaller than periodic stop radius"));
    ASSERT_FALSE(zoomReport.Reference.contains("Reference center outside view"));
    const auto shifted = deep.Panned(HighPrecision{2}, HighPrecision{0});
    const auto pan = render(shifted, true);
    ASSERT_EQ(pan.Generation, original.Generation);
    const auto report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Reference.contains("Forced reuse may hide detail"));
    ASSERT_TRUE(report.Reference.contains("View smaller than periodic stop radius"));
    ASSERT_TRUE(report.Reference.contains("Reference center outside view"));
    fractal.EnqueuePaletteRecolor("pin recolor", [](Fractal &) {}).Wait();
    RenderFrame recolor{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, sequence++, recolor));
    ASSERT_FALSE(recolor.Overlay.PinWarningLines.empty());
    toggle();
    ASSERT_FALSE(menu.IsChecked(pin));
    const auto fresh = render(deep, false);
    ASSERT_TRUE(!fresh.Pinned && fresh.Generation != original.Generation);
    toggle();
    fractal
        .EnqueueMutation(
            "clear pinned orbit",
            [](Fractal &f) { f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All); })
        .Wait();
    ASSERT_FALSE(menu.IsChecked(pin));
}

TEST(RenderDetails_PresentedAndCurrent)
{
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    auto report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Body.empty());
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));
    fractal.SetNumIterations<uint32_t>(128);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    auto exact = pool.RecalculateForDetails("details fixture", [](Fractal &f) { f.ForceRecalc(); });
    const auto first = exact.get();
    ASSERT_TRUE(first && first->Facts.Reference);
    const auto &original = *first->Facts.Reference;
    ASSERT_TRUE(!original.Cached && !original.Imported && original.WorkingBits > 0);
    ASSERT_TRUE(original.Generator == FractalShark::RefOrbitBackend::STPeriodicity);
    ASSERT_EQ(std::string(original.GeneratorName()), std::string("ST + Periodicity"));
    ASSERT_TRUE(!pool.GetLastPresentedView());
    RenderFrame source{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, source));
    RenderOverlayTestAccess::Present(pool, source);

    // MT3 can reuse a suitable ST reference. An Auto or manual request is
    // not evidence that the existing coefficients came from that generator.
    auto cached = pool.RecalculateForDetails(
                          "details reuse",
                          [](Fractal &f) {
                              f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
                              f.ForceRecalc();
                          })
                      .get();
    ASSERT_TRUE(cached && cached->Facts.Reference && cached->Facts.Reference->Cached);
    ASSERT_EQ(cached->Facts.Reference->Generation, original.Generation);
    ASSERT_TRUE(cached->Facts.Reference->Generator == original.Generator);
    ASSERT_EQ(cached->Facts.ReferencePlan.PlannedName(), std::string("MT3 + Periodicity"));
    RenderFrame second{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, second));
    RenderOverlayTestAccess::Present(pool, second);

    fractal
        .EnqueueMutation("change without rendering",
                         [](Fractal &f) {
                             f.SetNumIterations<uint32_t>(257);
                             f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
                             f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                         })
        .Wait();
    const auto settings = pool.GetCurrentSettings();
    ASSERT_TRUE(settings && settings->NumIterations == 257 && !settings->Facts.Reference);
    report = Fractal::FormatRenderDetails(*settings, true, false);
    ASSERT_TRUE(report.Reference.contains("fresh estimate"));
    ASSERT_FALSE(report.Rendering.contains("Benchmark data"));
    ASSERT_TRUE(report.Body.contains("fresh estimate") && !report.Body.contains("Benchmark data"));
    report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Body.contains("Reference source = Cached") &&
                report.Body.contains("Iteration limit = 128"));
    ASSERT_TRUE(report.Body.contains("Reference orbit = ST + Periodicity"));
    ASSERT_TRUE(report.Body.contains("Reference selection = MT3 + Periodicity"));
    ASSERT_TRUE(report.Clipboard.starts_with(report.Body));
    ASSERT_TRUE(report.Clipboard.contains("Bounding box"));
    ASSERT_FALSE(report.Body.contains("Bounding box"));
    ASSERT_TRUE(report.Rendering.contains("Iteration limit = 128"));
    ASSERT_TRUE(report.Reference.contains("Reference source = Cached"));
    ASSERT_TRUE(report.Reference.contains("Reference bytes = "));
    ASSERT_FALSE(report.Reference.contains("Iteration limit = "));
    const FractalShark::MenuState menu(fractal);
    ASSERT_EQ(menu.GetRadioSelection(FractalShark::RadioGroup::PerturbationMode),
              uint32_t{IDM_PERTURBATION_AUTO});
    ASSERT_TRUE(
        menu.CommandEnabled(static_cast<uint32_t>(FractalShark::FractalCommand::CurrentSettings)));
    auto predicted = *settings;
    predicted.Facts.ReferencePlan = FractalShark::RefOrbitBackendPolicy::PlanGpu(
        FractalShark::RefOrbitBackend::Auto, 0, 16'384, 1024);
    RenderOverlayTestAccess::SetCurrent(pool, predicted);
    ASSERT_TRUE(pool.AutoReferenceLabel().contains("fresh: GPU Direct Convolution"));
    ASSERT_TRUE(pool.AutoReferenceLabel().contains("shown: ST + Periodicity, cached"));
    ASSERT_EQ(fractal.AutoReferenceLabel(), pool.AutoReferenceLabel());

    auto stale = PreviewFixture(2, 1024, 1);
    ASSERT_FALSE(RenderOverlayTestAccess::PresentPreview(pool, stale));
    auto preview = PreviewFixture(2, 2048, 0);
    ASSERT_TRUE(RenderOverlayTestAccess::PresentPreview(pool, preview));
    ASSERT_FALSE(fractal.OrbitViewRequested());
    ASSERT_TRUE(pool.AutoReferenceLabel().contains("building: GPU NTT"));
    report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Body.contains("GPU NTT") && report.Body.contains("2048 / 16045"));
    ASSERT_TRUE(pool.GetLastPresentedView()->NumIterations == 128);
    RenderOverlayTestAccess::CancelPreview(pool);
    report = pool.DescribeDisplayed();
    ASSERT_TRUE(report.Body.contains("Reference source = Cached"));

    fractal.EnqueuePaletteRecolor("keep original counts", [](Fractal &) {}).Wait();
    RenderFrame recolor{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 2, recolor));
    ASSERT_TRUE(recolor.ViewState && recolor.ViewState->Facts.Recolored);
    ASSERT_EQ(recolor.ViewState->NumIterations, IterTypeFull{128});
    ASSERT_TRUE(recolor.ViewState->Facts.Reference->Generator == original.Generator);
    ASSERT_TRUE(pool.GetCurrentSettings()->NumIterations == 257);
    RenderFrame overlay{};
    overlay.ReplaceOverlay = true;
    RenderOverlayTestAccess::Present(pool, overlay);
    report = pool.DescribeDisplayed();
    ASSERT_FALSE(report.Body.empty());
    ASSERT_EQ(pool.GetLastPresentedView()->NumIterations, IterTypeFull{128});
}

TEST(PaletteChanges_CustomMapReplacement)
{
    Fractal fractal(24, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);
    const auto *counts = fractal.GetCurIters().GetIters<uint32_t>();
    const auto path = FindTestMap();
    ASSERT_FALSE(path.empty());
    const auto generation = fractal.GetPalette().GetPaletteGeneration();
    fractal.EnqueueCustomPalette(path).Wait();
    fractal.EnqueueCustomPalette(path.parent_path() / "missing-custom.map").Wait();
    fractal.EnqueueCustomPalette(path).Wait();
    pool.Drain();
    ASSERT_EQ(fractal.GetPalette().GetPaletteGeneration(), generation + 2);
    ASSERT_TRUE(fractal.GetPaletteType() == FractalPaletteType::Custom);
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    RenderFrame frame{};
    for (uint64_t seq = 0; seq != 3; ++seq) {
        ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, seq, frame));
        ASSERT_TRUE(frame.ViewState && frame.ViewState->Facts.Recolored);
    }
}

TEST(PaletteChanges_WaitForPendingRender)
{
    Fractal fractal(24, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    std::promise<void> entered, resume;
    auto gate = resume.get_future();
    auto pending = fractal.EnqueueCommand("pending zoom", [&](Fractal &target) {
        target.SetNumIterations<uint32_t>(137);
        entered.set_value();
        gate.wait();
    });
    entered.get_future().wait();
    const auto generation = RenderOverlayTestAccess::Generation(pool);
    auto color = fractal.EnqueuePaletteRecolor("depth during zoom",
                                               [](Fractal &target) { target.UsePalette(12); });
    resume.set_value();
    pending.Wait();
    color.Wait();
    pool.Drain();
    ASSERT_EQ(RenderOverlayTestAccess::Generation(pool), generation);
    RenderFrame rendered{}, recolored{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, rendered));
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, recolored));
    ASSERT_TRUE(rendered.ViewState && recolored.ViewState);
    ASSERT_FALSE(rendered.ViewState->Facts.Recolored);
    ASSERT_TRUE(recolored.ViewState->Facts.Recolored);
    ASSERT_EQ(recolored.ViewState->NumIterations, IterTypeFull{137});
    ASSERT_EQ(recolored.ViewState->Facts.PaletteDepth, 12u);
}

TEST(RenderDetails_RetainedBufferLifetime)
{
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(128);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    fractal.ForceRecalc();
    fractal.CalcFractal(true);

    // Direct builds supply recolorable counts without presenting anything.
    ASSERT_FALSE(pool.GetLastPresentedView().has_value());
    bool switched = false;
    fractal
        .EnqueueMutation("switch renderer",
                         [&switched](Fractal &f) {
                             switched = f.SetRenderAlgorithm(
                                 GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64));
                             f.SetNumIterations<uint32_t>(257);
                             f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                         })
        .Wait();
    ASSERT_TRUE(switched);
    std::string body, clipboard;
    fractal.GetRenderDetails(body, clipboard, false);
    // A matching manual selection and producer are shown once.
    ASSERT_TRUE(body.contains("Reference selection = ST + Periodicity"));
    ASSERT_TRUE(body.contains("Reference source = Generated"));
    ASSERT_TRUE(body.contains("Iteration limit = 128") && body.contains("Iteration counter = 32 bits"));
    fractal.EnqueuePaletteRecolor("direct recolor", [](Fractal &) {}).Wait();
    RenderFrame recolor{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, recolor));
    ASSERT_TRUE(recolor.ViewState && recolor.ViewState->Facts.Recolored);
    ASSERT_TRUE(recolor.ViewState->Facts.Algorithm.Algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLA);
    RenderOverlayTestAccess::Present(pool, recolor);

    // Changing the requested counter width or size leaves the last completed
    // layout available for color changes until a replacement actually succeeds.
    const auto *counts = fractal.GetCurIters().GetIters<uint32_t>();
    fractal
        .EnqueueMutation("replace counters",
                         [](Fractal &f) {
                             f.SetIterType(IterTypeEnum::Bits64);
                             f.ResetDimensions(39, 21, 2);
                         })
        .Wait();
    fractal.EnqueuePaletteRecolor("retained counts", [](Fractal &f) { f.UseNextPaletteDepth(); }).Wait();
    RenderFrame retained{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, retained));
    ASSERT_TRUE(retained.IsFinal && retained.ColorData && retained.ViewState);
    ASSERT_TRUE(retained.ViewState->Facts.Recolored);
    ASSERT_EQ(retained.OutputWidth, size_t{32});
    ASSERT_EQ(retained.OutputHeight, size_t{32});
    ASSERT_EQ(retained.ViewState->Facts.Antialiasing, 1u);
    ASSERT_TRUE(retained.ViewState->Facts.IterType == IterTypeEnum::Bits32);
    ASSERT_TRUE(pool.GetCurrentSettings()->Facts.IterType == IterTypeEnum::Bits64);
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    fractal.GetRenderDetails(body, clipboard, false);
    ASSERT_TRUE(body.contains("Iteration counter = 32 bits") && body.contains("ST + Periodicity"));
    const auto displayed = pool.DescribeDisplayed();
    ASSERT_TRUE(displayed.Rendering.contains("Iteration counter = 32 bits"));
    ASSERT_TRUE(displayed.Reference.contains("ST + Periodicity"));
    const auto replacement =
        pool.RecalculateForDetails("new counters", [](Fractal &f) { f.ForceRecalc(); }).get();
    ASSERT_TRUE(replacement && !replacement->Facts.Reference);
    ASSERT_TRUE(replacement->Facts.IterType == IterTypeEnum::Bits64);
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{39});
    ASSERT_EQ(fractal.GetCurIters().m_OutputHeight, size_t{21});
    ASSERT_EQ(fractal.GetCurIters().m_Antialiasing, size_t{2});
    ASSERT_TRUE(replacement->Facts.Algorithm.Algorithm == RenderAlgorithmEnum::Cpu64);
}

TEST(HierarchicalReturnMap_WorkerRecovery)
{
    Fractal fractal(32, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);
    const auto *image = fractal.GetCurIters().GetIters<uint32_t>();
    ASSERT_TRUE(image != nullptr);
    const auto first = image[0];

    // A failed Hierarchical job must report the exception to the headless
    // submitter without publishing worker scratch or retiring the pool.
    auto failed = fractal.EnqueueCommand(
        "reject hierarchical reference",
        [](Fractal &) { throw HierarchicalRestartRequired("expected restart in worker recovery test"); },
        true);
    ASSERT_THROWS(failed.Wait(), HierarchicalRestartRequired);
    pool.Drain();
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == image);
    ASSERT_EQ(image[0], first);

    bool selected = false;
    fractal
        .EnqueueCommand(
            "switch back to ordinary Auto",
            [&selected](Fractal &current) {
                current.SetPerturbationAlg(RefOrbitBackend::Auto);
                current.ForceRecalc();
                selected = true;
            },
            true)
        .Wait();
    pool.Drain();
    ASSERT_TRUE(selected);
    ASSERT_TRUE(fractal.GetRequestedPerturbationAlg() == RefOrbitBackend::Auto);
    ASSERT_FALSE(RefOrbitBackendPolicy::IsHierarchical(fractal.GetPerturbationAlg()));
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() != nullptr);
}

TEST(RenderDetails_WorkerFailureRetiresRequest)
{
    // The fatal-exception handler intentionally traps an attached debugger.
    if (FractalShark::Platform::IsDebuggerAttached())
        return;
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    auto failed = pool.RecalculateForDetails("injected failure", [](Fractal &) {
        throw FractalSharkSeriousException("Expected worker failure in shutdown regression test");
    });
    ASSERT_FALSE(failed.get().has_value());
    // Stopping from a worker must not prevent the owner from joining it.
    pool.Shutdown();
    ASSERT_TRUE(RenderOverlayTestAccess::WorkersJoined(pool));
    ASSERT_FALSE(pool.RecalculateForDetails("retired", [](Fractal &) {}).get().has_value());
}

TEST(ReferenceOrbitView_QueuedRoundTrip)
{
    RenderTests::ScopedDirectory scratch{"ReferenceOrbitView_QueuedRoundTrip"};
    Fractal fractal(32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLA)));
    fractal.SetNumIterations<uint32_t>(128);
    const auto original = fractal.GetPtz();
    // No intervening waits. The entry must retain the render it depends on.
    auto source = fractal.EnqueueRender("source");
    auto enter = pool.EnqueueDisplay(true);
    fractal.EnqueueNavigation("pan", [](Fractal &f) { f.PanByFraction(0.1, 0); }, true);
    fractal.EnqueueNavigation("zoom", [](Fractal &f) { f.ZoomAtCenter(-0.3); }, true);
    fractal.EnqueueNavigation(
        "resize", [](Fractal &f) { f.ResetDimensions(640, 360, UINT32_MAX); }, true);
    auto restore = pool.EnqueueDisplay(false);
    pool.Drain();
    ASSERT_TRUE(source.IsReady() && enter.IsReady() && restore.IsReady());
    ASSERT_FALSE(fractal.OrbitViewRequested());
    ASSERT_TRUE(fractal.GetMinX() == original.GetMinX());
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{32});
    RenderFrame first{}, orbitView{}, resized{}, last{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, first));
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, orbitView));
    ASSERT_TRUE(orbitView.ViewState && orbitView.ViewState->OrbitView && orbitView.ColorData);
    ASSERT_TRUE(orbitView.ViewState->Ptz.GetPtX() == HighPrecision{0});
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 4, resized));
    ASSERT_TRUE(resized.ViewState && resized.ViewState->OrbitView);
    ASSERT_EQ(resized.OutputWidth, size_t{640});
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 5, last));
    ASSERT_TRUE(last.ViewState && !last.ViewState->OrbitView && first.ColorData && last.ColorData);
    for (size_t i = 0; i < 32 * 32; ++i) {
        ASSERT_EQ(first.ColorData[i].r, last.ColorData[i].r);
        ASSERT_EQ(first.ColorData[i].g, last.ColorData[i].g);
        ASSERT_EQ(first.ColorData[i].b, last.ColorData[i].b);
    }
    pool.EnqueueDisplay(true);
    fractal.EnqueueNavigation(
        "resize for PNG", [](Fractal &f) { f.ResetDimensions(640, 360, UINT32_MAX); }, true);
    pool.Drain();
    RenderFrame stored{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 7, stored));
    ASSERT_TRUE(stored.ViewState && stored.ViewState->OrbitView && stored.ColorData);
    // Saving the stored orbit must preserve all 16 bits of the displayed
    // image and must not decorate it with live status text or a progress bar.
    ASSERT_TRUE(fractal.SaveReferenceOrbitImage(L"stored.png"));
    std::vector<unsigned char> decoded, expected;
    unsigned width{}, height{};
    ASSERT_EQ(lodepng::decode(decoded, width, height, "stored.png", LCT_RGB, 16), 0u);
    ASSERT_EQ(width, stored.OutputWidth);
    ASSERT_EQ(height, stored.OutputHeight);
    for (size_t i = 0; i < stored.BufferPixelCount; ++i) {
        const auto &pixel = stored.ColorData[i];
        AppendPngChannel(expected, pixel.r);
        AppendPngChannel(expected, pixel.g);
        AppendPngChannel(expected, pixel.b);
    }
    ASSERT_TRUE(decoded == expected);
    pool.EnqueueDisplay(false);
    pool.EnqueueDisplay(true);
    pool.EnqueueDisplay(false);
    pool.Drain();
    ASSERT_FALSE(fractal.OrbitViewRequested());
}

TEST(ReferenceOrbitView_NoReference)
{
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.EnqueueDisplay(true);
    pool.Drain();
    ASSERT_FALSE(fractal.OrbitViewRequested());
    ASSERT_FALSE(fractal.CanShowReferenceOrbit());
}

} // namespace FractalShark::Tests
