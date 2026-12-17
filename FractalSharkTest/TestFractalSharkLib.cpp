#include "ColumnSession.h"
#include "ConsoleLog.h"
#include "Exceptions.h"
#include "FeatureFinder.h"
#include "FeatureSummary.h"
#include "Fractal.h"
#include "FractalPalette.h"
#include "FractalSaveThreadPool.h"
#include "GuiFileOperations.h"
#include "ItersMemoryContainer.h"
#include "NewtonCertificate.h"
#include "OrbitEndpointEvaluator.h"
#include "OrbitParameterPack.h"
#include "PointZoomBBConverter.h"
#include "RecommendedSettings.h"
#include "RenderAlgorithm.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "RenderToConsole.h"
#include "RenderToPng.h"
#include "ScopedMpir.h"
#include "TestFramework.h"
#include "WPngImage/lodepng.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

class RenderOverlayTestAccess {
public:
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

TEST(FractalSharkLib_PaletteInitializationAndStateTransitions)
{
    FractalPalette palette;
    palette.InitializeAllPalettes();

    ASSERT_EQ(palette.GetPaletteDepth(), FractalPalette::DefaultPaletteDepth);
    ASSERT_TRUE(palette.GetCurrentPalInterleaved() != nullptr);
    ASSERT_TRUE(palette.GetCurrentNumColors() > 0);
    ASSERT_EQ(palette.GetCurrentNumColors(),
              palette.GetPalIters(FractalPaletteType::Default)[palette.GetPaletteDepthIndex()]);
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
    palette.InitializeAllPalettes();
    const uint64_t generationBeforeLoad = palette.GetPaletteGeneration();
    palette.LoadCustomPalette(suppliedPalettePath);

    ASSERT_TRUE(palette.HasCustomPalette());
    ASSERT_TRUE(palette.GetPaletteGeneration() > generationBeforeLoad);

    const auto *customPalettes = palette.GetPalInterleaved(FractalPaletteType::Custom);
    const auto &customCounts = palette.GetPalIters(FractalPaletteType::Custom);
    for (size_t paletteIndex = 0; paletteIndex < FractalPalette::PaletteDepths.size(); ++paletteIndex) {
        const size_t expectedCount = size_t{1} << FractalPalette::PaletteDepths[paletteIndex];
        ASSERT_EQ(customPalettes[paletteIndex].size(), expectedCount);
        ASSERT_EQ(customCounts[paletteIndex], static_cast<uint32_t>(expectedCount));
    }

    const auto &eightBitPalette = customPalettes[FractalPalette::DefaultPaletteDepthIndex];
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

    OrbitParameterPack parameters;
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
        .EnqueuePaletteRecolor(
            "recolor overlay fixture",
            [](Fractal &value) { value.TryFindPeriodicPoint(24, 12, FeatureFinderMode::LA); },
            false)
        .Wait();
    RenderFrame recolored{};
    ASSERT_TRUE(
        RenderOverlayTestAccess::PopFrame(*fractal.GetRenderPool(), repeatedSearches + 3, recolored));
    ASSERT_EQ(recolored.Overlay.FeatureLines.size(), size_t{1});
    ASSERT_EQ(recolored.OutputWidth, size_t{48});
    fractal.GetRenderPool()->Drain();
}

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
    const auto completedSt = EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuST,
                                                            c.Value,
                                                            period,
                                                            zSt.Value,
                                                            dzSt.Value,
                                                            d2rSt,
                                                            d2iSt,
                                                            precision,
                                                            precision);
    const auto completedMt = EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuMT,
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
    const auto completedFresh = EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuST,
                                                               c.Value,
                                                               period,
                                                               zFresh.Value,
                                                               dzFresh.Value,
                                                               d2rFresh,
                                                               d2iFresh,
                                                               precision,
                                                               precision);
    const auto completedCheckpoint = EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuST,
                                                                    c.Value,
                                                                    checkpoint,
                                                                    zResume.Value,
                                                                    dzResume.Value,
                                                                    d2rResume,
                                                                    d2iResume,
                                                                    precision,
                                                                    precision);
    const auto completedResume = EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuST,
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
        return FractalShark::Newton::Verify(center.Value, other.Value, period, precision, nullptr);
    };
    ASSERT_TRUE(verify(2) == FractalShark::Newton::Certificate::Verified);
    ASSERT_TRUE(verify(0) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(verify(4) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(verify(1) == FractalShark::Newton::Certificate::Inconclusive);
    mpf_set_ui(other.Value.im, 1);
    mpf_div_2exp(other.Value.im, other.Value.im, precision + 4);
    ASSERT_TRUE(verify(2) == FractalShark::Newton::Certificate::Verified);
    mpf_mul_2exp(other.Value.im, other.Value.im, 7);
    ASSERT_TRUE(verify(2) == FractalShark::Newton::Certificate::Inconclusive);
    SetComplex(center.Value, 0, 0);
    SetComplex(other.Value, 0, 0);
    ASSERT_TRUE(verify(1) == FractalShark::Newton::Certificate::Verified);
    ASSERT_TRUE(verify(2) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(FractalShark::Newton::Verify(center.Value, other.Value, 1, precision, [] {
                    return true;
                }) == FractalShark::Newton::Certificate::Cancelled);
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
        return FractalShark::Newton::VerifyRefinement(center.Value,
                                                      seed.Value,
                                                      period,
                                                      bits,
                                                      radius.Value.re,
                                                      FractalShark::Newton::Isolation::SearchRegion,
                                                      nullptr);
    };
    ASSERT_TRUE(check(2) == FractalShark::Newton::Certificate::Verified);
    ASSERT_TRUE(check(4) == FractalShark::Newton::Certificate::Inconclusive);
    // The coordinate is on the boundary. Its entire error ball must fit.
    mpf_set_d(seed.Value.im, 0x1p-8);
    ASSERT_TRUE(check(2) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(FractalShark::Newton::VerifyRefinement(center.Value,
                                                       center.Value,
                                                       2,
                                                       bits,
                                                       radius.Value.re,
                                                       FractalShark::Newton::Isolation::SearchRegion,
                                                       [] { return true; }) ==
                FractalShark::Newton::Certificate::Cancelled);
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
        return FractalShark::Newton::CorrectAndVerify(
            point.Value, seed.Value, period, bits, squared.Value.re, cancel);
    };
    const auto unchanged = [&] {
        ASSERT_EQ(mpf_cmp(point.Value.re, before.Value.re), 0);
        ASSERT_EQ(mpf_cmp(point.Value.im, before.Value.im), 0);
    };
    ASSERT_TRUE(check(0, nullptr) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(check(4, nullptr) == FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_TRUE(check(2, [] { return true; }) == FractalShark::Newton::Certificate::Cancelled);
    unchanged();
    mpf_set_d(seed.Value.im, 0x1p-8);
    ASSERT_TRUE(check(2, nullptr) == FractalShark::Newton::Certificate::Inconclusive);
    unchanged();
    mpf_set_ui(seed.Value.im, 0);
    ASSERT_TRUE(check(2, nullptr) == FractalShark::Newton::Certificate::Verified);
    ASSERT_TRUE(mpf_cmp(point.Value.im, before.Value.im) != 0);
    ASSERT_TRUE(FractalShark::Newton::Verify(point.Value, seed.Value, 2, bits, nullptr) ==
                FractalShark::Newton::Certificate::Verified);
    // A center outside the small disk must fall back even if it is
    // in the original search region.
    ScopedMpfComplex tiny{64}, tinySeed{64};
    SetComplex(tiny.Value, -1, 0);
    SetComplex(tinySeed.Value, -1, 0);
    mpf_set_d(tiny.Value.im, 0x1p-32);
    ASSERT_TRUE(FractalShark::Newton::CorrectAndVerify(
                    tiny.Value, tinySeed.Value, 2, bits, squared.Value.re, nullptr) ==
                FractalShark::Newton::Certificate::Inconclusive);
    ASSERT_EQ(mpf_cmp_d(tiny.Value.im, 0x1p-32), 0);
}

// The two nonreal roots of c^3 + 2c^2 + c + 1 are primitive
// period-three centers. Decimal Newton iteration on that cubic supplies
// independent fixtures. Exercise both signs through both disk scans,
// including a nonzero correction and rejection of the conjugate's disk.
TEST(NewtonCertificate_ComplexConjugates)
{
    constexpr mp_bitcnt_t goal = 512;
    constexpr mp_bitcnt_t displacement = goal / 2 + FractalShark::Newton::CorrectionGuard + 32;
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
            return FractalShark::Newton::VerifyRefinement(point.Value,
                                                          seed.Value,
                                                          requested,
                                                          goal,
                                                          scale.Value.re,
                                                          FractalShark::Newton::Isolation::SearchRegion,
                                                          nullptr);
        };
        ASSERT_TRUE(check(period) == FractalShark::Newton::Certificate::Inconclusive);
        ASSERT_TRUE(FractalShark::Newton::CorrectAndVerify(
                        point.Value, seed.Value, period, goal, scale.Value.re, nullptr) ==
                    FractalShark::Newton::Certificate::Verified);
        ASSERT_TRUE(check(period) == FractalShark::Newton::Certificate::Verified);
        ASSERT_TRUE(check(2 * period) == FractalShark::Newton::Certificate::Inconclusive);
        ASSERT_TRUE(FractalShark::Newton::Verify(point.Value, seed.Value, period, goal, nullptr) ==
                    FractalShark::Newton::Certificate::Verified);
        mpf_neg(seed.Value.im, seed.Value.im);
        ASSERT_TRUE(check(period) == FractalShark::Newton::Certificate::Inconclusive);
    }
}

TEST(NewtonCertificate_Widths)
{
    ASSERT_EQ(FractalShark::Newton::FirstPassBits(256), 256u);
    ASSERT_EQ(FractalShark::Newton::FirstPassBits(8094), 4000u);
    ASSERT_EQ(FractalShark::Newton::NextPassBits(8094, 4000, -302), 4000u);
    ASSERT_EQ(FractalShark::Newton::NextPassBits(8094, 4000, -2198), 4428u);
    ASSERT_EQ(FractalShark::Newton::NextPassBits(8094, 4428, -5500), 8094u);
    ASSERT_EQ(FractalShark::Newton::NextPassBits(8094, 8094, 0), 8094u);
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

    ASSERT_EQ(EvaluateCriticalOrbitAndDerivs(NRInnerLoopBackend::CpuST,
                                             c.Value,
                                             Period,
                                             zMpir.Value,
                                             dMpir.Value,
                                             qRealMpir,
                                             qImagMpir,
                                             Precision,
                                             Precision),
              Period);
    auto evaluateGpu = [&](NRInnerLoopBackend method, uint64_t target, uint64_t start) {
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
         {std::pair{NRInnerLoopBackend::GPU, NRInnerLoopBackend::GPU},
          std::pair{NRInnerLoopBackend::GpuDirect, NRInnerLoopBackend::GpuNtt},
          std::pair{NRInnerLoopBackend::GpuNtt, NRInnerLoopBackend::GpuDirect}}) {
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

const bool registeredGpuEndpoint = [] {
    TestFramework::RegisterCase("GpuReferenceEndpoint_MpirAgreementAfterResume",
                                CheckGpuOrbitEndpointMatchesMpirAfterResume,
                                true,
                                "",
                                false);
    return true;
}();

void
CheckGpuFeatureFinderRefinesPeriodTwo()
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
        feature, NRInnerLoopBackend::GPU, true, NRCheckpointSavePolicy::Save));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), Period);
    ASSERT_NEAR(static_cast<double>(feature.GetFoundX()), -1.0, 1e-14);
    ASSERT_EQ(static_cast<double>(feature.GetFoundY()), 0.0);

    // The application first reads the public summary, then reopens the
    // matching checkpoint in the solver. A completed file still has to
    // pass the independent disk check after decimal serialization.
    NRCheckpointData saved{};
    ASSERT_TRUE(ReadFullNRCheckpoint(saved));
    ASSERT_TRUE(saved.phase == NRCheckpointPhase::Complete);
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
    FeatureSummary restored{saved.cand_re, saved.cand_im, radius, FeatureFinderMode::PT};
    restored.SetCandidate(saved.cand_re,
                          saved.cand_im,
                          saved.period,
                          HDRFloat<double>{},
                          saved.sqrRadius,
                          saved.scaleExp2,
                          saved.coord_prec);
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        restored, NRInnerLoopBackend::GPU, true, NRCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(restored.GetFoundX() == feature.GetFoundX());
    ASSERT_TRUE(restored.GetFoundY() == feature.GetFoundY());
}

void
WriteNewtonScalar(std::ostream &output, mpf_srcptr value)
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
class NewtonPassEvidence final : public FractalShark::ScopedNewtonStudy {
    std::ofstream m_Out;
    uint64_t m_Period;
    size_t m_Passes{};

public:
    NewtonPassEvidence(const std::filesystem::path &directory, uint64_t period, uint64_t bits)
        : m_Out{directory / ("gpu-" + std::to_string(period) + "-" + std::to_string(bits) + ".passes")},
          m_Period{period}
    {
        ASSERT_TRUE(m_Out.good());
        m_Out << "passes1 " << period << ' ' << bits << ' ' << std::numeric_limits<mp_limb_t>::digits
              << '\n';
    }

    void
    Record(const HpShark::NewtonPassMeasurements &sample,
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
        ASSERT_TRUE(sample.Chunks > 0 && sample.LaunchNs > 0);
        ASSERT_TRUE(sample.TablesNs + sample.SessionNs + sample.LaunchNs + sample.ProgressNs +
                        sample.PublicationNs <=
                    elapsedNs);
        m_Out << "pass " << m_Passes++ << ' ' << bits << ' ' << storage << ' ' << active << ' ' << start
              << ' ' << completed << ' ' << sample.Chunks << ' ' << sample.ReusedTables << ' '
              << elapsedNs << ' ' << sample.TablesNs << ' ' << sample.SessionNs << ' ' << sample.LaunchNs
              << ' ' << sample.ProgressNs << ' ' << sample.PublicationNs << '\n';
        for (const auto *point : {&parameter, &value, &slope}) {
            WriteNewtonScalar(m_Out, point->re);
            WriteNewtonScalar(m_Out, point->im);
        }
        for (const auto &part : {curvatureReal, curvatureImag})
            m_Out << part.getExp() << ' ' << std::bit_cast<uint64_t>(part.getMantissa()) << '\n';
    }

    void
    Finish()
    {
        ASSERT_TRUE(m_Passes > 0);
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
                  NRInnerLoopBackend backend,
                  const HighPrecision &x,
                  const HighPrecision &y,
                  const HighPrecision &radius,
                  const mpf_complex &proposal,
                  const mpf_complex &comparison)
{
    std::filesystem::create_directories(directory);
    std::ofstream output(directory / ((backend == NRInnerLoopBackend::GPU ? "gpu-" : "cpu-") +
                                      std::to_string(period) + "-" + std::to_string(bits) + ".root"));
    const auto write = [&](mpf_srcptr value) { WriteNewtonScalar(output, value); };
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
ReadNewtonScalar(std::istream &input, mpf_ptr value)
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
ReplayNewtonEndpoint(const std::filesystem::path &path,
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
    ReadNewtonScalar(input, seed.Value.re);
    ReadNewtonScalar(input, seed.Value.im);
    ReadNewtonScalar(input, radius.backend());
    ReadNewtonScalar(input, proposal.Value.re);
    ReadNewtonScalar(input, proposal.Value.im);
    ReadNewtonScalar(input, comparison.Value.re);
    ReadNewtonScalar(input, comparison.Value.im);
    ASSERT_TRUE(mpf_sgn(radius.backend()) > 0);
    const HighPrecision squared = radius * radius;
    const auto correct = [&](mpf_complex &point, bool (*cancel)()) {
        return FractalShark::Newton::CorrectAndVerify(
            point, seed.Value, period, goal, squared.backend(), cancel);
    };
    const auto verify = [&](const mpf_complex &point, FractalShark::Newton::Isolation isolation) {
        return FractalShark::Newton::VerifyRefinement(
            point, seed.Value, period, goal, squared.backend(), isolation, nullptr);
    };
    if (goal > source) {
        ASSERT_TRUE(correct(proposal.Value, nullptr) == FractalShark::Newton::Certificate::Verified);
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
                FractalShark::Newton::Certificate::Cancelled);
    unchanged(proposal.Value);
    static thread_local uint64_t polls;
    polls = (period + 63) / 64;
    ASSERT_TRUE(correct(destination.Value, [] { return polls-- == 0; }) ==
                FractalShark::Newton::Certificate::Cancelled);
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
            ASSERT_TRUE(result == FractalShark::Newton::Certificate::Verified);
            ++runs;
        } while (elapsed < std::chrono::milliseconds(12) && runs < 500);
        times << path.stem().string() << ' ' << period << ' ' << source << ' ' << goal << ' ' << name
              << ' ' << runs << ' '
              << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
        answers << period << ' ' << goal << ' ' << name << '\n';
        WriteNewtonScalar(answers, destination.Value.re);
        WriteNewtonScalar(answers, destination.Value.im);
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
        FractalShark::Newton::Verify(destination.Value, comparison.Value, period, goal, nullptr) ==
        FractalShark::Newton::Certificate::Verified);
    timed(
        "region",
        [&] { restore(proposal.Value); },
        [&] { return verify(destination.Value, FractalShark::Newton::Isolation::SearchRegion); });
    timed(
        "recovered",
        [&] { restore(proposal.Value); },
        [&] { return verify(destination.Value, FractalShark::Newton::Isolation::RecoveredRoot); });
    unchanged(proposal.Value);
    // A correct endpoint for p cannot be certified as a least-period 2p root.
    ASSERT_TRUE(FractalShark::Newton::CorrectAndVerify(
                    destination.Value, seed.Value, period * 2, goal, squared.backend(), nullptr) ==
                FractalShark::Newton::Certificate::Inconclusive);
    unchanged(proposal.Value);
}

// The period-1024 regression runs on both MPIR backends in normal tests.
// Opt in to the full sweep and the longer cooperative GPU runs.
void
CheckNewtonRefinementStudy(NRInnerLoopBackend backend)
{
#ifdef _WIN32
    size_t length{};
    ASSERT_EQ(getenv_s(&length, nullptr, 0, "FS_NEWTON_STUDY"), 0);
    const bool expanded = length != 0;
#else
    const bool expanded = std::getenv("FS_NEWTON_STUDY") != nullptr;
#endif
    const bool compareBackends = backend != NRInnerLoopBackend::CpuST;
    if (!expanded && compareBackends)
        return;
    const auto &options = TestFramework::CurrentOptions();
    const bool evidence = options.ExportCpuProofTraces;
#ifdef _WIN32
    size_t wideLength{};
    ASSERT_EQ(getenv_s(&wideLength, nullptr, 0, "FS_NEWTON_WIDE"), 0);
    const bool wide = wideLength != 0;
#else
    const bool wide = std::getenv("FS_NEWTON_WIDE") != nullptr;
#endif
    ASSERT_TRUE(!evidence || !options.OutputDirectory.empty());
    const auto directory =
        evidence ? std::filesystem::absolute(options.OutputDirectory) : std::filesystem::path{};
    RenderTests::ScopedDirectory scratch{compareBackends ? "GpuReferenceEndpoint_AdaptiveViewFive"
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
        const auto run = [&](NRInnerLoopBackend method, mpf_complex &point) {
            FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
            feature.SetCandidate(x, y, period, HDRFloat<double>{}, radius * radius, scale, bits);
            const auto *columns =
                method == backend && compareBackends ? HpShark::Columns::Trial::Current() : nullptr;
            const auto attempted = columns ? columns->GuardedSteps : 0;
            const auto repaired = columns ? columns->Repairs : 0;
            const auto start = std::chrono::steady_clock::now();
            const bool ok = finder.RefinePeriodicPoint_HighPrecision(
                feature, method, true, NRCheckpointSavePolicy::PreserveExisting);
            const auto solved = std::chrono::steady_clock::now();
            ASSERT_TRUE(ok);
            ASSERT_EQ(feature.GetPeriod(), period);
            if (columns)
                FractalSharkLog::LogLine(__FILE__, __LINE__)
                    << "Column refinement period=" << period << " bits=" << bits
                    << " guarded=" << columns->GuardedSteps - attempted
                    << " repairs=" << columns->Repairs - repaired;
            mpf_set(point.re, feature.GetFoundX().backend());
            mpf_set(point.im, feature.GetFoundY().backend());
            if (evidence)
                return;

            // Normally only the GPU includes a disk check. Expose both
            // intervals so an exhausted CPU solve already verified during
            // recovery can be priced without its redundant external scan.
            // The cross-backend assertion below is outside all intervals.
            const auto elapsed = solved - start;
            std::chrono::steady_clock::duration check{};
            if (compareBackends && method != backend) {
                ScopedMpfComplex seed{bits};
                mpf_set(seed.Value.re, x.backend());
                mpf_set(seed.Value.im, y.backend());
                const HighPrecision squared = radius * radius;
                const auto before = std::chrono::steady_clock::now();
                const auto result =
                    FractalShark::Newton::VerifyRefinement(point,
                                                           seed.Value,
                                                           period,
                                                           bits,
                                                           squared.backend(),
                                                           FractalShark::Newton::Isolation::SearchRegion,
                                                           nullptr);
                check = std::chrono::steady_clock::now() - before;
                ASSERT_TRUE(result == FractalShark::Newton::Certificate::Verified);
            }
            FractalSharkLog::LogLine(__FILE__, __LINE__)
                << "Refinement period=" << period << " bits=" << bits
                << " backend=" << static_cast<int>(method) << " success=" << ok << " elapsed_ms="
                << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
                << " solver_us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                << " additional_check_us="
                << std::chrono::duration_cast<std::chrono::microseconds>(check).count() << " total_us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed + check).count();
        };
        if (evidence) {
            if (compareBackends) {
                std::filesystem::create_directories(directory);
                NewtonPassEvidence passes{directory, period, bits};
                run(backend, proposal.Value);
                passes.Finish();
            } else {
                run(backend, proposal.Value);
            }
            run(compareBackends ? NRInnerLoopBackend::CpuST : NRInnerLoopBackend::CpuMT, cpu.Value);
            ASSERT_TRUE(FractalShark::Newton::Verify(proposal.Value, cpu.Value, period, bits, nullptr) ==
                        FractalShark::Newton::Certificate::Verified);
            WriteRootEvidence(directory, period, bits, backend, x, y, radius, proposal.Value, cpu.Value);
            return;
        }
        if (compareBackends) {
            ScopedMpfComplex multi{bits};
            // Trial zero warms all paths. Rotate the remaining three trials so every
            // backend sees the same number of first, middle and last positions.
            constexpr unsigned methods = 3;
            for (unsigned trial = 0; trial <= methods; ++trial) {
                FractalSharkLog::LogLine(__FILE__, __LINE__) << "Refinement trial=" << trial;
                for (unsigned index = 0; index < methods; ++index) {
                    switch ((trial + index) % methods) {
                        case 0:
                            run(backend, proposal.Value);
                            break;
                        case 1:
                            run(NRInnerLoopBackend::CpuST, cpu.Value);
                            break;
                        case 2:
                            run(NRInnerLoopBackend::CpuMT, multi.Value);
                            break;
                    }
                }
                for (const auto *other : {&cpu.Value, &multi.Value})
                    ASSERT_TRUE(
                        FractalShark::Newton::Verify(proposal.Value, *other, period, bits, nullptr) ==
                        FractalShark::Newton::Certificate::Verified);
            }
            return;
        }
        run(backend, proposal.Value);

        // On the real doubling center, the final MPIR subtraction can
        // discard a carry at the requested fractional precision. Check the
        // published coordinates of both CPU paths on one isolating disk.
        if (period == 1024) {
            run(NRInnerLoopBackend::CpuMT, cpu.Value);
            ASSERT_TRUE(FractalShark::Newton::Verify(proposal.Value, cpu.Value, period, bits, nullptr) ==
                        FractalShark::Newton::Certificate::Verified);
        }

        // Compare both radius recurrences at the same MPIR endpoint, grid,
        // and tight disk. Exclude the CPU solve from both scan timings.
        ScopedMpfComplex seed{bits};
        mpf_set(seed.Value.re, x.backend());
        mpf_set(seed.Value.im, y.backend());
        const HighPrecision squared = radius * radius;
        const auto start = std::chrono::steady_clock::now();
        const auto exact =
            FractalShark::Newton::Verify(proposal.Value, proposal.Value, period, bits, nullptr);
        const auto middle = std::chrono::steady_clock::now();
        const auto shortNorm =
            FractalShark::Newton::VerifyRefinement(proposal.Value,
                                                   seed.Value,
                                                   period,
                                                   bits,
                                                   squared.backend(),
                                                   FractalShark::Newton::Isolation::RecoveredRoot,
                                                   nullptr);
        const auto end = std::chrono::steady_clock::now();
        FractalSharkLog::LogLine(__FILE__, __LINE__)
            << "MPIR certificate period=" << period << " bits=" << bits << " exact_us="
            << std::chrono::duration_cast<std::chrono::microseconds>(middle - start).count()
            << " bounded_us="
            << std::chrono::duration_cast<std::chrono::microseconds>(end - middle).count();
        ASSERT_TRUE(exact == FractalShark::Newton::Certificate::Verified);
        ASSERT_TRUE(shortNorm == exact);
    };
    if (wide && expanded && compareBackends) {
        // A complex orbit can certify a high product, whereas the
        // identically zero imaginary stream of a real orbit forces repair.
        // Include the complete adaptive solve and its independent disk check.
        // Exercise complex products in both the 2,048- and 4,096-word
        // storage buckets. The real case is the repair stress control.
        constexpr mp_bitcnt_t firstGoal = 48 * 1024, secondGoal = 80 * 1024;
        for (const auto goal : {firstGoal, secondGoal})
            compare(43, goal, "-0.7431325047313953", "0.1317911288697174", "1e-12", -40);
        compare(1024, firstGoal, "-1.40115478254661784121861253772186469868", "0", "1e-28", -93);
        return;
    }
    compare(1024, 8192, "-1.40115478254661784121861253772186469868", "0", "1e-28", -93);
    if (!expanded)
        return;
    compare(43, 512, "-0.7431325047313953", "0.1317911288697174", "1e-12", -40);
    compare(256, 4096, "-1.40114632582694617864728823871260634766", "0", "1e-28", -93);
    for (const mp_bitcnt_t bits : {512u, 8192u}) {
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
        [] { CheckNewtonRefinementStudy(NRInnerLoopBackend::Auto); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_ForcedNtt",
        [] { CheckNewtonRefinementStudy(NRInnerLoopBackend::GpuNtt); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_AdaptiveViewFive",
        [] { CheckNewtonRefinementStudy(NRInnerLoopBackend::GPU); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "GpuReferenceEndpoint_ColumnResume",
        [] {
            for (const auto strategy :
                 {HpShark::Columns::Product::Complete, HpShark::Columns::Product::Guarded}) {
                HpShark::Columns::Trial trial{strategy};
                CheckGpuOrbitEndpointMatchesMpirAfterResume();
                CheckGpuFeatureFinderRefinesPeriodTwo();
                ASSERT_TRUE(trial.Sessions > 0 && trial.Chunks > 0);
            }
        },
        true,
        "",
        false);
    const auto columns = [](const char *name, HpShark::Columns::Product method) {
        TestFramework::RegisterCase(
            name,
            [method] {
                HpShark::Columns::Trial trial{method};
                CheckNewtonRefinementStudy(NRInnerLoopBackend::GpuDirect);
                FractalSharkLog::LogLine(__FILE__, __LINE__)
                    << "Newton columns sessions=" << trial.Sessions << " chunks=" << trial.Chunks
                    << " max_words=" << trial.MaxWords << " guarded=" << trial.GuardedSteps
                    << " repairs=" << trial.Repairs << " separate=" << trial.SeparateSteps;
            },
            true,
            "",
            false);
    };
    columns("GpuReferenceEndpoint_ColumnRefinement", HpShark::Columns::Product::Complete);
    columns("GpuReferenceEndpoint_GuardedRefinement", HpShark::Columns::Product::Guarded);
    TestFramework::RegisterCase("GpuReferenceEndpoint_FeatureFinderPeriodTwo",
                                CheckGpuFeatureFinderRefinesPeriodTwo,
                                true,
                                "",
                                false);
    return true;
}();
} // namespace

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
    const auto solve = [&](NRInnerLoopBackend backend, mpf_complex &answer) {
        FeatureSummary feature{x, y, radius, FeatureFinderMode::PT};
        feature.SetCandidate(x, y, period, HDRFloat<double>{}, squared, -40, goal);
        ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
            feature, backend, false, NRCheckpointSavePolicy::PreserveExisting));
        ASSERT_EQ(feature.GetPeriod(), period);
        mpf_set(answer.re, feature.GetFoundX().backend());
        mpf_set(answer.im, feature.GetFoundY().backend());
        ASSERT_TRUE(FractalShark::Newton::VerifyRefinement(answer,
                                                           seed.Value,
                                                           period,
                                                           goal,
                                                           squared.backend(),
                                                           FractalShark::Newton::Isolation::SearchRegion,
                                                           nullptr) ==
                    FractalShark::Newton::Certificate::Verified);
    };
    solve(NRInnerLoopBackend::CpuST, single.Value);
    solve(NRInnerLoopBackend::CpuMT, multi.Value);
    ASSERT_TRUE(FractalShark::Newton::Verify(single.Value, multi.Value, period, goal, nullptr) ==
                FractalShark::Newton::Certificate::Verified);
}

TEST(OrbitDispatch_AutoAndForcedPaths)
{
    // Widths are active words, independent of the rounded storage bucket.
    // A reused transform has already paid setup and cannot claim it again.
    const auto choose =
        [](HpShark::ReferenceConsumer who, uint32_t words, uint64_t steps, HpShark::OrbitTables tables) {
            return HpShark::Columns::Policy::Select(who, words, steps, tables);
        };
    constexpr auto render = HpShark::ReferenceConsumer::Render;
    constexpr auto solve = HpShark::ReferenceConsumer::Newton;
    constexpr auto fresh = HpShark::OrbitTables::Fresh;
    constexpr auto reused = HpShark::OrbitTables::Reuse;
    constexpr auto direct = HpShark::Columns::Product::Complete;
    constexpr auto ntt = HpShark::Columns::Product::Transform;
    ASSERT_TRUE(choose(render, 128, 1, fresh) == ntt);
    ASSERT_TRUE(choose(render, 129, UINT64_MAX, fresh) == direct);
    ASSERT_TRUE(choose(render, 2240, UINT64_MAX, fresh) == direct);
    ASSERT_TRUE(choose(render, 2241, 1'249'999, fresh) == direct);
    ASSERT_TRUE(choose(render, 2241, 1'250'000, fresh) == ntt);
    ASSERT_TRUE(choose(solve, 2176, UINT64_MAX, reused) == direct);
    ASSERT_TRUE(choose(solve, 2177, 416'666, fresh) == direct);
    ASSERT_TRUE(choose(solve, 2177, 416'667, fresh) == ntt);
    ASSERT_TRUE(choose(solve, 2177, 1, reused) == ntt);
    for (const auto who : {render, solve}) {
        ASSERT_TRUE(choose(who, 4096, 1, fresh) == direct);
        ASSERT_TRUE(choose(who, 4096, UINT64_MAX, fresh) == ntt);
        ASSERT_TRUE(choose(who, 4097, 1, fresh) == ntt);
    }

    const auto expect =
        [](uint64_t period, uint64_t bits, bool gpu, size_t workers, NRInnerLoopBackend backend) {
            ASSERT_TRUE(FractalShark::Newton::SelectBackend(period, bits, gpu, workers) == backend);
        };
    expect(16'045, 512, true, 9, NRInnerLoopBackend::CpuST);
    expect(256, 4096, true, 9, NRInnerLoopBackend::CpuST);
    expect(1024, 8192, true, 9, NRInnerLoopBackend::GPU);
    expect(16'045, 8192, false, 9, NRInnerLoopBackend::CpuMT);
    expect(16'045, 8192, false, 1, NRInnerLoopBackend::CpuST);
    expect(43, 49'152, true, 9, NRInnerLoopBackend::GPU);
    expect(UINT64_MAX, UINT64_MAX, true, 9, NRInnerLoopBackend::CpuMT);
    // A width of 200 words needs exactly 800 iterations to reach the
    // work threshold. Check a sub-word precision and both boundary cases.
    expect(799, 6400, true, 9, NRInnerLoopBackend::CpuST);
    expect(800, 6399, true, 9, NRInnerLoopBackend::GPU);
}

TEST(NewtonCertificate_AutoWithoutCuda)
{
    constexpr uint64_t bits = 512;
    const HighPrecision seed{"-1.05"}, zero{0}, radius{"0.1"};
    FeatureSummary feature{seed, zero, radius, FeatureFinderMode::PT};
    feature.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -4, bits);
    const FeatureFinder<uint64_t, HDRFloat<double>, PerturbExtras::Disable> finder;
    ASSERT_TRUE(finder.RefinePeriodicPoint_HighPrecision(
        feature, NRInnerLoopBackend::Auto, false, NRCheckpointSavePolicy::PreserveExisting));
    ASSERT_TRUE(feature.IsRefined());
    ASSERT_EQ(feature.GetPeriod(), 2u);
    ASSERT_EQ(static_cast<double>(feature.GetFoundX()), -1.0);
    ASSERT_EQ(static_cast<double>(feature.GetFoundY()), 0.0);

    FeatureSummary tooWide{seed, zero, radius, FeatureFinderMode::PT};
    tooWide.SetCandidate(seed, zero, 2, HDRFloat<double>{}, radius * radius, -4, 4096 * 32);
    ASSERT_FALSE(finder.RefinePeriodicPoint_HighPrecision(
        tooWide, NRInnerLoopBackend::GpuDirect, true, NRCheckpointSavePolicy::PreserveExisting));
    ASSERT_FALSE(tooWide.IsRefined());
}

TEST(NewtonCertificate_MpirCenters) { CheckNewtonRefinementStudy(NRInnerLoopBackend::CpuST); }

TEST(NewtonCertificate_EndpointReplay)
{
    const auto &options = TestFramework::CurrentOptions();
#ifdef _WIN32
    size_t length{};
    ASSERT_EQ(getenv_s(&length, nullptr, 0, "FS_NEWTON_ENDPOINTS"), 0);
    if (!options.ExportCpuProofTraces || !length)
        return;
    std::string folder(length, '\0');
    ASSERT_EQ(getenv_s(&length, folder.data(), folder.size(), "FS_NEWTON_ENDPOINTS"), 0);
    folder.resize(length - 1);
#else
    const char *folder = std::getenv("FS_NEWTON_ENDPOINTS");
    if (!options.ExportCpuProofTraces || !folder)
        return;
#endif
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
        ReplayNewtonEndpoint(root, times, answers, 0);
        if (root.filename() == "gpu-43-49152.root")
            ReplayNewtonEndpoint(root, times, answers, 80 * 1024);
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

    ASSERT_TRUE(fractal.RecenterViewScreen(Environment::ScreenRect{184, 790, 200, 810}));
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
    ASSERT_TRUE(fractal.RecenterViewScreen(Environment::ScreenRect{20, 20, 8, 8}));
    ASSERT_NEAR(static_cast<double>((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2}),
                static_cast<double>(reversedCenterX),
                1e-12);
    ASSERT_NEAR(static_cast<double>((fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2}),
                static_cast<double>(reversedCenterY),
                1e-12);

    const PointZoomBBConverter currentView = fractal.GetPtz();
    const HighPrecision expectedCenterX = currentView.XFromScreenToCalc(HighPrecision{20}, 16, 1);
    const HighPrecision expectedCenterY = currentView.YFromScreenToCalc(HighPrecision{20}, 16, 1);
    ASSERT_TRUE(fractal.RecenterViewScreen(Environment::ScreenRect{24, 24, 16, 16}));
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

TEST(Julia_Density)
{
    FractalShark::OrbitDensity density(8, 4, -4, 2, 8, 4);
    density.Add(-4, 2);
    density.Add(0, 0);
    density.Add(0, 0);
    density.Add(4, 0);
    density.Add(0, -2);
    density.Add(std::numeric_limits<double>::quiet_NaN(), 1);
    ASSERT_EQ(density.Hits()[0], uint64_t{1});
    ASSERT_EQ(density.Hits()[20], uint64_t{2});
    uint64_t total = 0;
    for (auto hits : density.Hits())
        total += hits;
    ASSERT_EQ(total, uint64_t{3});
    std::vector<Color16> pixels;
    density.Colorize(pixels);
    ASSERT_TRUE(pixels[20].r > pixels[0].r && pixels[0].g > pixels[1].g);
}

TEST(Julia_QueuedRoundTrip)
{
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
    fractal.EnqueueNavigation("resize", [](Fractal &f) { f.ResetDimensions(48, 24, UINT32_MAX); }, true);
    auto restore = pool.EnqueueDisplay(false);
    pool.Drain();
    ASSERT_TRUE(source.IsReady() && enter.IsReady() && restore.IsReady());
    ASSERT_FALSE(fractal.JuliaRequested());
    ASSERT_TRUE(fractal.GetMinX() == original.GetMinX());
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{32});
    RenderFrame first{}, julia{}, resized{}, last{};
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 0, first));
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 1, julia));
    ASSERT_TRUE(julia.ViewState && julia.ViewState->Julia && julia.ColorData);
    ASSERT_TRUE(julia.ViewState->Ptz.GetPtX() == HighPrecision{0});
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 4, resized));
    ASSERT_TRUE(resized.ViewState && resized.ViewState->Julia);
    ASSERT_EQ(resized.OutputWidth, size_t{48});
    ASSERT_TRUE(RenderOverlayTestAccess::PopFrame(pool, 5, last));
    ASSERT_TRUE(last.ViewState && !last.ViewState->Julia && first.ColorData && last.ColorData);
    for (size_t i = 0; i < 32 * 32; ++i) {
        ASSERT_EQ(first.ColorData[i].r, last.ColorData[i].r);
        ASSERT_EQ(first.ColorData[i].g, last.ColorData[i].g);
        ASSERT_EQ(first.ColorData[i].b, last.ColorData[i].b);
    }
    pool.EnqueueDisplay(true);
    pool.EnqueueDisplay(false);
    pool.EnqueueDisplay(true);
    pool.EnqueueDisplay(false);
    pool.Drain();
    ASSERT_FALSE(fractal.JuliaRequested());
}

TEST(Julia_NoReference)
{
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.EnqueueDisplay(true);
    pool.Drain();
    ASSERT_FALSE(fractal.JuliaRequested());
    ASSERT_FALSE(fractal.CanShowJulia());
}
