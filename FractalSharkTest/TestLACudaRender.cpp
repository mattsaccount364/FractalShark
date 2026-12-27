#include "ConsoleLog.h"
#include "CpuRenderTrace.h"
#include "Crc64.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "Fractal.h"
#include "LAStudy.h"
#include "LAv3Construction.h"
#include "LosslessTraceRunner.h"
#include "OrbitProgress.h"
#include "PerturbationResults.h"
#include "PixelEscape.h"
#include "PointZoomBBConverter.h"
#include "ReferencePackingStudy.h"
#include "RenderThreadPool.h"
#include "RenderToPng.h"
#include "ScopedMpir.h"
#include "TestFramework.h"
#include "heap_allocator/include/HeapCpp.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace FractalShark::Tests {

namespace {

// These selectors only control test duration and workload.
inline bool
BenchmarkRequested(const char *name)
{
    return Platform::EnvironmentVariable(name) == "1";
}

class RenderDirectory {
    std::filesystem::path m_Previous = std::filesystem::current_path();
    std::filesystem::path m_Directory =
        std::filesystem::temp_directory_path() /
        ("fractalshark-cuda-render-" + std::to_string(FractalShark::Platform::CurrentProcessId()));

public:
    RenderDirectory()
    {
        ASSERT_TRUE(std::filesystem::create_directory(m_Directory));
        std::filesystem::current_path(m_Directory);
    }
    ~RenderDirectory()
    {
        std::error_code error;
        std::filesystem::current_path(m_Previous, error);
        std::filesystem::remove(m_Directory, error);
    }
};

void
CheckRender(std::string_view algorithmName, const char *broadViewCrc)
{
    // Fractal discovers native caches in the working directory during construction.
    RenderDirectory directory;
    const RenderAlgorithm *algorithm = nullptr;
    for (const auto &candidate : RenderAlgorithms) {
        if (algorithmName == candidate.AlgorithmStr) {
            algorithm = &candidate;
            break;
        }
    }
    ASSERT_TRUE(algorithm != nullptr);
    for (size_t view : {size_t{0}, size_t{5}}) {
        RenderRequest request;
        request.Width = 128;
        request.Height = 128;
        request.ViewSource = RenderRequest::ViewSourceKind::Builtin;
        request.BuiltinView = view;
        request.Iterations = 10000;
        request.Antialiasing = 1;
        request.Algorithm = *algorithm;
        Fractal fractal{128, 128, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        fractal.GetRenderPool()->Drain();
        fractal.SetResultsAutosave(AddPointOptions::DontSave);
        std::string error;
        ASSERT_EQ(RenderToPng(request, fractal, &error), 0);
        for (IterTypeEnum bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
            fractal.GetRenderPool()->Drain();
            fractal.SetIterType(bits);
            fractal.ResetDimensions(128, 128, 1);
            fractal.SetNumIterations<uint64_t>(10000);
            fractal.CalcFractal(true);
            ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == algorithm->Algorithm);
            std::vector<uint64_t> iterations;
            iterations.reserve(128 * 128);
            for (size_t y = 0; y < 128; ++y) {
                for (size_t x = 0; x < 128; ++x) {
                    iterations.push_back(fractal.GetCurIters().GetItersArrayValSlow(x, y));
                }
            }
            // Both counter widths and storage modes must agree on the raw pixel counts.
            const std::string expected = view == 0 ? broadViewCrc : "54719d198d67aced";
            ASSERT_EQ(
                Crc64::ToHex(Crc64::Compute(iterations.data(), iterations.size() * sizeof(uint64_t))),
                expected);
        }
    }
}

void
CheckLAv3Replacement()
{
    RenderDirectory directory;
    Fractal fractal{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.View(5, false);
    fractal.SetNumIterations<uint64_t>(10000);
    fractal.ResetDimensions(32, 32, 1);

    // Keep the view and the renderer alive. The first upload contains only
    // the orbit. Later renders must replace the bundle as the policy changes.
    const auto render = [&](RenderAlgorithmEnum algorithm) {
        fractal.GetRenderPool()->Drain();
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
        fractal.ForceRecalc();
        fractal.CalcFractal(true);
        ASSERT_EQ(fractal.SaveCurrentFractal(L"switch.png", true, SaveOverwritePolicy::SkipExisting), 0);
        fractal.CleanupThreads(true);
        ASSERT_TRUE(std::filesystem::remove("switch.png"));
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == algorithm);
        ASSERT_EQ(fractal.GetCurIters().GetItersArrayValSlow(16, 16), uint64_t{10000});
        RefOrbitDetails details;
        fractal.GetSomeDetails(details);
        return details.LASize;
    };
    ASSERT_EQ(render(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO), uint64_t{0});
    const auto v3 = render(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3);
    const auto v2 = render(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2);
    ASSERT_TRUE(v3 > 0 && v2 > 0 && v3 != v2);
    ASSERT_EQ(render(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3), v3);
}

void
CheckLaBailoutEquality()
{
    RenderDirectory directory;
    // The second row samples real parameters 0, 1, 2, and 3 exactly.
    // Its third sample is rejected at equality on the first attempt.
    Fractal fractal{4, 2, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    RenderRequest request;
    request.Width = 4;
    request.Height = 2;
    request.ViewSource = RenderRequest::ViewSourceKind::BoundingBox;
    request.MinX = HighPrecision{0};
    request.MinY = HighPrecision{-1};
    request.MaxX = HighPrecision{4};
    request.MaxY = HighPrecision{1};
    request.Iterations = 2;
    request.Antialiasing = 1;
    request.Algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2PO);
    request.Perturbation = RefOrbitCalc::PerturbationAlg::ST;
    request.ClearReferenceOrbits = true;
    request.OutPngBasename = L"bailout.png";
    std::string error;
    ASSERT_EQ(RenderToPng(request, fractal, &error), 0);
    ASSERT_TRUE(std::filesystem::remove(request.OutPngBasename));
    ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == request.Algorithm.Algorithm);
    const auto &counts = fractal.GetCurIters();
    ASSERT_EQ(counts.GetItersArrayValSlow(1, 1), uint64_t{1});
    ASSERT_EQ(counts.GetItersArrayValSlow(2, 1), uint64_t{0});
    ASSERT_EQ(counts.GetItersArrayValSlow(3, 1), uint64_t{0});
}

// Keep the table resident for each series. Launch policy is fixed for the
// process. Compare the printed full-frame CRC across processes as well as
// checking repeatability in-process. Exclude PNG work from render timing.
void
MeasureLAv3()
{
    if (!BenchmarkRequested("FS_LA_BENCH"))
        return;
    RenderDirectory directory;
    constexpr size_t Side = 64;
    // The short run is a control, with many lanes reaching the cap. The
    // longer run gives a repeated stage time to reach a usable checkpoint.
    const uint32_t limit = BenchmarkRequested("FS_LA_LONG") ? 16'000'000u : 1'000'000u;
    for (size_t view : {size_t{25}, size_t{14}, size_t{28}}) {
        for (auto algorithm : {RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3,
                               RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3}) {
            Fractal fractal{Side, Side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
            fractal.GetRenderPool()->Drain();
            fractal.SetResultsAutosave(AddPointOptions::DontSave);
            fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
            fractal.View(view, false);
            fractal.SetIterType(IterTypeEnum::Bits32);
            fractal.ResetDimensions(Side, Side, 1);
            fractal.SetNumIterations<uint32_t>(limit);
            ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
            std::vector<uint64_t> expected;
            for (unsigned trial = 0; trial <= 9; ++trial) {
                fractal.GetRenderPool()->Drain();
                fractal.ForceRecalc();
                const auto start = std::chrono::steady_clock::now();
                fractal.CalcFractal(true);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                ASSERT_EQ(
                    fractal.SaveCurrentFractal(L"sample.png", true, SaveOverwritePolicy::SkipExisting),
                    0);
                fractal.CleanupThreads(true);
                ASSERT_TRUE(std::filesystem::remove("sample.png"));
                ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == algorithm);
                std::vector<uint64_t> counts;
                counts.reserve(Side * Side);
                for (size_t y = 0; y < Side; ++y)
                    for (size_t x = 0; x < Side; ++x)
                        counts.push_back(fractal.GetCurIters().GetItersArrayValSlow(x, y));
                if (trial == 0)
                    expected = counts;
                ASSERT_TRUE(expected == counts);
                RefOrbitDetails details;
                fractal.GetSomeDetails(details);
                FractalShark::Log::LogLine(__FILE__, __LINE__)
                    << "LAv3 sample " << view << " "
                    << (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3 ? 32 : 64) << " "
                    << trial << " "
                    << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
                    << " us rows " << details.LASize << " limit " << limit << " capped "
                    << std::count(counts.begin(), counts.end(), limit) << " crc "
                    << Crc64::ToHex(Crc64::Compute(counts.data(), counts.size() * sizeof(uint64_t)));
            }
        }
    }
}

// End-to-end timing includes synchronization and the iteration readback. Saving the PNG
// and extracting the uncolored counts are deliberately outside the timed interval.
struct NativeFrame {
    uint64_t PrepareNs;
    uint64_t RenderNs;
    std::vector<uint64_t> Counts;
};

// Persist the uncolored counts after the render has completed. The
// correctness fixtures below never depend on timing or on a palette.
std::vector<uint64_t>
ReadNativePixels(Fractal &fractal)
{
    ASSERT_FALSE(fractal.GetStopCalculating());
    ASSERT_EQ(fractal.SaveCurrentFractal(L"native.png", true, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(std::filesystem::remove("native.png"));
    std::vector<uint64_t> counts;
    const auto &pixels = fractal.GetCurIters();
    const size_t width = fractal.GetRenderWidth();
    const size_t height = fractal.GetRenderHeight();
    counts.reserve(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            counts.push_back(pixels.GetItersArrayValSlow(x, y));
    return counts;
}

struct FrameHeapCalls {
    HeapCallCounts Before;
    HeapCallCounts Prepared;
    HeapCallCounts Done;
};

NativeFrame
CaptureNativeFrame(Fractal &fractal, FrameHeapCalls *calls)
{
    fractal.GetRenderPool()->Drain();
    fractal.ForceRecalc();
    // Isolate the render from fixture allocations (PNG, raw pixels, logs).
    // Workers are drained, so these deltas include all parallel preparation.
    if (calls)
        calls->Before = GlobalHeap().GetCallCounts();
    const auto start = std::chrono::steady_clock::now();
    fractal.PrepareReferenceForCurrentView();
    const auto prepared = std::chrono::steady_clock::now();
    if (calls)
        calls->Prepared = GlobalHeap().GetCallCounts();
    fractal.CalcFractal(true);
    const auto done = std::chrono::steady_clock::now();
    if (calls)
        calls->Done = GlobalHeap().GetCallCounts();
    const auto nanos = [](auto interval) -> uint64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count();
    };
    return {nanos(prepared - start), nanos(done - prepared), ReadNativePixels(fractal)};
}

void
CheckCachedHierarchy(unsigned view,
                     IterTypeEnum width,
                     bool compressed,
                     RefOrbitCalc::PerturbationAlg producer)
{
    RenderDirectory directory;
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    constexpr unsigned columns = 96;
    constexpr unsigned rows = 54;
    Fractal camera{columns, rows, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    ASSERT_FALSE(camera.GpuBypassed());
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(view, false);
    camera.SetPerturbationAlg(producer);
    camera.SetIterType(width);
    camera.ResetDimensions(columns, rows, 1);
    camera.SetNumIterations<uint64_t>(view == 5 ? 120'000 : 800'000);
    const auto v2 = compressed ? RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2
                               : RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2;
    const auto v3 = compressed ? RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv3
                               : RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3;
    const auto capture = [&](RenderAlgorithmEnum algorithm) {
        camera.GetRenderPool()->Drain();
        ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
        camera.ForceRecalc();
        camera.CalcFractal(true);
        auto pixels = ReadNativePixels(camera);
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_TRUE(details.Generation != 0 && details.LASize > 0);
        ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::MatchesProducer(producer, details.Generator));
        return std::pair{std::move(pixels), details.Generation};
    };

    const auto first = capture(v3);
    ASSERT_TRUE(capture(v3) == first);
    const auto second = capture(v2);
    ASSERT_EQ(second.second, first.second);
    if (view == 5 && !compressed)
        ASSERT_TRUE(first.first != second.first);
    ASSERT_TRUE(capture(v3) == first);
    auto &parameters = camera.GetLAParameters();
    const auto defaults = parameters;
    parameters.AdjustLAThresholdCScaleExponent(-2);
    const auto adjusted = capture(v3);
    ASSERT_EQ(adjusted.second, first.second);
    camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
    ASSERT_TRUE(capture(v3) == adjusted);
    camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    const auto fresh = capture(v3);
    ASSERT_TRUE(fresh.second > first.second && fresh.first == adjusted.first);
    parameters = defaults;
    ASSERT_TRUE(capture(v2).first == second.first);
    ASSERT_TRUE(capture(v3).first == first.first);
}

void
CheckAutoRendering()
{
    RenderDirectory directory;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    constexpr unsigned side = 32;
    Fractal fractal{side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    ASSERT_FALSE(fractal.GpuBypassed());
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    const auto choose = [&](RenderAlgorithmEnum algorithm) {
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    };

    // Keep the calculator alive through transitions in both directions, as for a movie.
    // A fixed center outside the set keeps even the deepest threshold checks inexpensive.
    const auto check = [&](double zoom, RenderAlgorithmEnum expected) {
        choose(RenderAlgorithmEnum::AUTO);
        const PointZoomBBConverter box{HighPrecision{-0.75},
                                       HighPrecision{0.1},
                                       HighPrecision{zoom},
                                       PointZoomBBConverter::TestMode::Disabled};
        fractal.SetOfflineView(box);
        fractal.SetNumIterations<uint64_t>(2048);
        ASSERT_TRUE(fractal.GetRenderAlgorithm() == expected);
        const auto automatic = CaptureNativeFrame(fractal, nullptr);
        std::string summary;
        std::string details;
        fractal.GetRenderDetails(summary, details, false);
        ASSERT_TRUE(
            summary.contains(IsLAv3(expected) ? "LA construction = v3" : "LA construction = none"));
        choose(expected);
        ASSERT_TRUE(CaptureNativeFrame(fractal, nullptr).Counts == automatic.Counts);
    };
    for (const auto width : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        fractal.SetIterType(width);
        check(1e3, RenderAlgorithmEnum::Gpu1x32);
        check(1e6, RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO);
        check(1e15, RenderAlgorithmEnum::Gpu1x32PerturbedLAv3);
        check(1e40, RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
        check(1e12, RenderAlgorithmEnum::Gpu1x32PerturbedLAv3);
        check(1e5, RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO);

        // Require an actual hierarchy and a nonuniform deep image, including a forced
        // switch through v2 so a stale compatible-looking upload cannot pass unnoticed.
        fractal.View(5, false);
        fractal.SetIterType(width);
        fractal.ResetDimensions(side, side, 1);
        fractal.SetNumIterations<uint64_t>(100'000);
        choose(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
        const auto explicitV3 = CaptureNativeFrame(fractal, nullptr);
        ASSERT_TRUE(std::ranges::min(explicitV3.Counts) != std::ranges::max(explicitV3.Counts));
        choose(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2);
        CaptureNativeFrame(fractal, nullptr);
        choose(RenderAlgorithmEnum::AUTO);
        ASSERT_TRUE(fractal.GetRenderAlgorithm() == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
        ASSERT_TRUE(CaptureNativeFrame(fractal, nullptr).Counts == explicitV3.Counts);
        RefOrbitDetails details;
        fractal.GetSomeDetails(details);
        ASSERT_TRUE(details.LASize > 0);
    }

    // With no feature selected, setup stops immediately after choosing its renderer.
    choose(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2);
    fractal.AutoZoom<Fractal::AutoZoomHeuristic::FeatureNoSave>(0, 0);
    fractal.GetRenderPool()->Drain();
    ASSERT_TRUE(fractal.GetRenderAlgorithm() == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
}

// Use the actual renderer, including each version's native traversal. In contrast, the
// panel replay below deliberately holds traversal fixed to isolate builder differences.
void
CompareNativeRenderers(unsigned view)
{
    if (!BenchmarkRequested("FS_LA_BENCH"))
        return;
    const auto &options = TestFramework::CurrentOptions();
    ASSERT_TRUE(!options.OutputDirectory.empty());
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    const int side = BenchmarkRequested("FS_LA_REPLAY") ? 256 : 128;
    Fractal fractal{side, side, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    ASSERT_FALSE(fractal.GpuBypassed());
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(side, side, 1);
    if (BenchmarkRequested("FS_LA_SMOKE"))
        fractal.SetNumIterations<uint32_t>(8192);
    else if (!BenchmarkRequested("FS_LA_DEFAULT"))
        fractal.SetNumIterations<uint32_t>(BenchmarkRequested("FS_LA_LONG") ? 16'000'000 : 1'000'000);
    const auto limit = fractal.GetNumIterations<uint32_t>();
    const auto stem =
        "native-" + std::to_string(view) + "-" + std::to_string(side) + "-" + std::to_string(limit);
    std::ofstream timings(directory / (stem + ".txt"));
    timings << "algorithm trial warm prepareNs renderNs rows entries period capped crc\n";
    const auto pair = [&](RenderAlgorithmEnum v2, RenderAlgorithmEnum v3) {
        std::vector<uint64_t> oldPixels, newPixels;
        // Four measured pairs in alternating order, preceded by unpriced warmups.
        constexpr unsigned pairs = 4;
        for (unsigned trial = 0; trial <= pairs; ++trial) {
            for (unsigned index = 0; index < 2; ++index) {
                const bool latest = (index + trial) % 2 == 1;
                const auto algorithm = latest ? v3 : v2;
                auto &expected = latest ? newPixels : oldPixels;
                const auto selected = GetRenderAlgorithmTupleEntry(algorithm);
                ASSERT_TRUE(fractal.SetRenderAlgorithm(selected));
                fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                for (const bool warm : {false, true}) {
                    const auto frame = CaptureNativeFrame(fractal, nullptr);
                    ASSERT_TRUE(fractal.GetRenderAlgorithm() == algorithm);
                    RefOrbitDetails details;
                    fractal.GetSomeDetails(details);
                    ASSERT_TRUE(details.UncompressedIters > 0);
                    const auto bytes = frame.Counts.size() * sizeof(uint64_t);
                    if (expected.empty()) {
                        expected = frame.Counts;
                        const auto path = directory / (stem + "-" + selected.AlgorithmStr + ".bin");
                        std::ofstream raw(path, std::ios::binary);
                        raw.write(reinterpret_cast<const char *>(expected.data()), bytes);
                        raw.close();
                        ASSERT_TRUE(raw.good());
                    }
                    ASSERT_TRUE(expected == frame.Counts);
                    timings << selected.AlgorithmStr << ' ' << trial << ' ' << warm << ' '
                            << frame.PrepareNs << ' ' << frame.RenderNs << ' ' << details.LASize << ' '
                            << details.UncompressedIters << ' ' << details.InternalPeriodMaybeZero << ' '
                            << std::count(expected.begin(), expected.end(), limit) << ' '
                            << Crc64::ToHex(Crc64::Compute(expected.data(), bytes)) << '\n';
                }
            }
        }
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
        if (fractal.GetRenderAlgorithm() == v3)
            ASSERT_TRUE(CaptureNativeFrame(fractal, nullptr).Counts == newPixels);
    };
    pair(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    pair(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3);
    pair(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3);
    timings.close();
    ASSERT_TRUE(timings.good());
}

// Profile the native Auto route from reference preparation through synchronized
// readback. Only the LA table is invalidated between the three rebuilds.
void
ProfileAutoView(unsigned view, uint32_t expectedLimit)
{
    const auto &options = TestFramework::CurrentOptions();
    ASSERT_FALSE(options.OutputDirectory.empty());
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    Fractal camera{LAStudy::Width, LAStudy::Height, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    ASSERT_FALSE(camera.GpuBypassed());
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    camera.View(view, false);
    camera.ResetDimensions(LAStudy::Width, LAStudy::Height, 1);
    ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    ASSERT_TRUE(camera.GetRenderAlgorithm() == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    ASSERT_TRUE(camera.GetIterType() == IterTypeEnum::Bits32);
    ASSERT_EQ(camera.GetNumIterations<uint32_t>(), expectedLimit);
    const auto stem = "view" + std::to_string(view);
    std::ofstream log{directory / (stem + "-frame.txt")};
    // Keep the native frame file compatible with the View 10 Lean checks.
    std::ofstream heap{directory / (stem + "-heap.txt")};
    heap << "mode prepareAlloc prepareFree renderAlloc renderFree\n";
    log << "mode prepareNs renderNs totalNs pixelMs generation entries period rows crc\n";
    std::vector<uint64_t> expected;
    size_t generation = 0;
    const auto capture = [&](const char *mode) {
        FrameHeapCalls calls{};
        auto frame = CaptureNativeFrame(camera, &calls);
        heap << mode << ' ' << calls.Prepared.Allocations - calls.Before.Allocations << ' '
             << calls.Prepared.Frees - calls.Before.Frees << ' '
             << calls.Done.Allocations - calls.Prepared.Allocations << ' '
             << calls.Done.Frees - calls.Prepared.Frees << std::endl;
        ASSERT_TRUE(heap.good());
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_TRUE(details.Generation && details.LASize && details.InternalPeriodMaybeZero);
        ASSERT_EQ(frame.Counts.size(), size_t{LAStudy::Width} * LAStudy::Height);
        const auto bytes = frame.Counts.size() * sizeof(uint64_t);
        if (expected.empty()) {
            generation = details.Generation;
            expected = std::move(frame.Counts);
            std::ofstream raw{directory / (stem + "-counts.bin"), std::ios::binary};
            raw.write(reinterpret_cast<const char *>(expected.data()), bytes);
            raw.close();
            ASSERT_TRUE(raw.good());
        } else {
            ASSERT_EQ(details.Generation, generation);
            ASSERT_TRUE(expected == frame.Counts);
        }
        log << mode << ' ' << frame.PrepareNs << ' ' << frame.RenderNs << ' '
            << frame.PrepareNs + frame.RenderNs << ' ' << camera.GetBenchmark().m_PerPixel.GetDeltaInMs()
            << ' ' << generation << ' ' << details.UncompressedIters << ' '
            << details.InternalPeriodMaybeZero << ' ' << details.LASize << ' '
            << Crc64::ToHex(Crc64::Compute(expected.data(), bytes)) << std::endl;
        ASSERT_TRUE(log.good());
    };
    camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    capture("cold");
    for (int i = 0; i < 3; ++i) {
        camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
        capture("rebuild");
    }
    capture("resident");
}

template <class F>
void
BuildLosslessUpload(Lossless::Options settings, bool extended, int repetitions)
{
    Lossless::Orbit orbit{settings,
                          extended,
                          std::is_same_v<F, float>,
                          HighPrecision{-0.125},
                          HighPrecision{0.25},
                          AddPointOptions::DontSave,
                          L""};
    std::vector<Lossless::Sample> samples;
    const auto append = [&](Lossless::Sample sample) {
        orbit.Append(sample);
        samples.push_back(sample);
    };
    const auto point = [=](F x, F y) {
        int32_t ex{}, ey{};
        if (extended) {
            x = Lossless::Unfold(x, ex, false);
            y = Lossless::Unfold(y, ey, false);
        }
        auto sample = Lossless::Sample::Capture(x, y);
        sample.Ex = ex;
        sample.Ey = ey;
        return sample;
    };
    append(point(0.0, 0.0));
    for (int run = 0; run < repetitions; ++run) {
        F x = -0.125, y = 0.25;
        for (int i = 0; i < 517; ++i) {
            // Include an escaping pair inside a predictive block and
            // verify both the exception and its subsequent transition.
            append(i == 260 ? point(5.125, -0.375) : point(x, y));
            const auto next = std::fma(x, x, std::fma(-y, y, F{-0.125}));
            y = std::fma(x + x, y, F{0.25});
            x = Lossless::Format<F>::Decode(Lossless::Bits(next) + (i % 17 == 2 ? 1 : 0));
        }
        append(point(-0.0, static_cast<F>(0.125 + run * 0.03125)));
    }
    if (extended) {
        append({1.125, -1.375, -120000, 23000});
        append({-0.0, 0.0, INT32_MIN, INT32_MAX});
    } else {
        append(point(static_cast<F>(0x1.000001p-118), static_cast<F>(-0x1.4p-140)));
        append(point(static_cast<F>(0x1p-149), static_cast<F>(-0x1p-149)));
    }
    orbit.Seal();
    LAStudy::CheckLosslessWords(orbit.GetView(), samples);
}

void
CheckLosslessUploads()
{
    for (const auto options :
         {Lossless::Options{Lossless::Predictor::Fma, Lossless::Dictionary::Packed, 64},
          Lossless::Options{Lossless::Predictor::FmaBitmap, Lossless::Dictionary::Packed, 128},
          Lossless::Options{Lossless::Predictor::Wide, Lossless::Dictionary::Packed, 32},
          Lossless::Options{Lossless::Predictor::Fixed, Lossless::Dictionary::Packed, 128},
          Lossless::Options{Lossless::Predictor::Fma, Lossless::Dictionary::Direct, 64},
          Lossless::Options{}}) {
        for (bool extended : {false, true}) {
            BuildLosslessUpload<double>(options, extended, 10);
            BuildLosslessUpload<float>(options, extended, 10);
            if (options.Method != Lossless::Predictor::Wide) {
                BuildLosslessUpload<double>(options, extended, 1);
                BuildLosslessUpload<float>(options, extended, 1);
            }
        }
    }
}

void
CompareLosslessFrames(Fractal &camera,
                      unsigned view,
                      RenderAlgorithmEnum algorithm,
                      IterTypeEnum width,
                      LAParameters::Grouping grouping,
                      RefOrbitCalc::PerturbationAlg backend,
                      uint64_t limit)
{
    camera.GetRenderPool()->Drain();
    camera.View(view, false);
    camera.ResetDimensions(80, 48, 1);
    camera.SetPerturbationAlg(backend);
    camera.SetIterType(width);
    camera.SetNumIterations<uint64_t>(limit);
    auto &parameters = camera.GetLAParameters();
    parameters.SetGrouping(grouping);
    parameters.SetStorage(LAParameters::Storage::Dense);
    ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    camera.SetLosslessOrbit(false);
    const auto raw = CaptureNativeFrame(camera, nullptr);
    RefOrbitDetails original;
    camera.GetSomeDetails(original);
    ASSERT_FALSE(original.LosslessOrbit);
    ASSERT_TRUE(original.UncompressedIters > 256);
    // Changing storage at the same location must invalidate the LA
    // hierarchy without changing the source orbit or its generation.
    const auto compareStorage = [&](const RefOrbitDetails &dense) {
        if (!dense.LASize)
            return;
        ASSERT_FALSE(dense.LADeduplicated);
        ASSERT_EQ(dense.LAPhysicalRows, dense.LASize);
        ASSERT_EQ(dense.LAIndexBytes, 0u);
        parameters.SetStorage(LAParameters::Storage::Deduplicated);
        const auto indexed = CaptureNativeFrame(camera, nullptr);
        RefOrbitDetails detail;
        camera.GetSomeDetails(detail);
        ASSERT_TRUE(detail.LADeduplicated);
        ASSERT_TRUE(detail.LosslessOrbit == dense.LosslessOrbit);
        ASSERT_EQ(detail.LASize, dense.LASize);
        ASSERT_TRUE(detail.LABytes <= dense.LADenseBytes);
        ASSERT_TRUE(detail.LAPhysicalRows <= detail.LASize);
        if (GetRenderAlgorithmTupleEntry(algorithm).Gpu == RequiresGpu::Yes) {
            ASSERT_TRUE(detail.Upload.Generation != 0);
            ASSERT_TRUE(detail.Upload.DeviceLABytes + detail.Upload.MappedLABytes > 0);
            ASSERT_TRUE(detail.Upload.DeviceOrbitBytes + detail.Upload.MappedOrbitBytes > 0);
        }
        ASSERT_TRUE(raw.Counts == indexed.Counts);
        ASSERT_TRUE(raw.Counts == CaptureNativeFrame(camera, nullptr).Counts);
        parameters.SetStorage(LAParameters::Storage::Dense);
    };
    compareStorage(original);
    // A predictor switch at a fixed location must never reuse a stale
    // CPU reference, typed GPU dictionary or table from the prior mode.
    auto priorGeneration = original.Generation;
    for (auto method :
         {Lossless::Predictor::Fma, Lossless::Predictor::FmaBitmap, Lossless::Predictor::Fixed}) {
        camera.SetLosslessOptions({method});
        camera.SetLosslessOrbit(true);
        const auto packed = CaptureNativeFrame(camera, nullptr);
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_TRUE(details.LosslessOrbit);
        ASSERT_TRUE(details.OrbitPredictor == method);
        ASSERT_TRUE(details.Generation != priorGeneration);
        priorGeneration = details.Generation;
        ASSERT_TRUE(details.Generator == original.Generator);
        ASSERT_EQ(details.UncompressedIters, original.UncompressedIters);
        ASSERT_EQ(details.InternalPeriodMaybeZero, original.InternalPeriodMaybeZero);
        ASSERT_EQ(details.LASize, original.LASize);
        ASSERT_TRUE(details.OrbitBytes < original.OrbitBytes);
        if (view == 28)
            ASSERT_TRUE(details.SharedSpans > 0);
        if (GetRenderAlgorithmTupleEntry(algorithm).Gpu != RequiresGpu::Yes) {
            ASSERT_FALSE(details.DirectDictionary);
            ASSERT_EQ(details.PreferredUploadBytes, 0u);
        } else if (view == 28) {
            ASSERT_TRUE(details.DirectDictionary);
            const auto sampleBytes = original.OrbitBytes / original.UncompressedIters;
            ASSERT_EQ(
                details.PreferredUploadBytes,
                details.CompressedIters * sampleBytes + 2 * sizeof(uint64_t) * details.SharedSpans);
            ASSERT_TRUE(details.PreferredUploadBytes < original.OrbitBytes);
        } else {
            ASSERT_EQ(details.PreferredUploadBytes, details.OrbitBytes);
        }
        ASSERT_TRUE(raw.Counts == packed.Counts);
        compareStorage(details);
        ASSERT_TRUE(raw.Counts == CaptureNativeFrame(camera, nullptr).Counts);
    }
    camera.SetLosslessOrbit(false);
    ASSERT_TRUE(raw.Counts == CaptureNativeFrame(camera, nullptr).Counts);
}

TEST(LosslessOrbit_CpuRenderParity)
{
    RenderDirectory directory;
    MPIRPrecision precision{256};
    Fractal camera{80, 48, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    for (const auto algorithm :
         {RenderAlgorithmEnum::Cpu32PerturbedBLAV2HDR, RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR}) {
        CompareLosslessFrames(camera,
                              5,
                              algorithm,
                              IterTypeEnum::Bits32,
                              LAParameters::Grouping::Default,
                              RefOrbitCalc::PerturbationAlg::STPeriodicity,
                              24000);
        CompareLosslessFrames(camera,
                              28,
                              algorithm,
                              IterTypeEnum::Bits64,
                              LAParameters::Grouping::Compact,
                              RefOrbitCalc::PerturbationAlg::STPeriodicity,
                              200000);
    }
}

void
CheckLosslessFrames()
{
    RenderDirectory directory;
    MPIRPrecision precision{256};
    Fractal camera{80, 48, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    ASSERT_FALSE(camera.GpuBypassed());
    camera.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    // Plain 2x32 inherits float's exponent range. View 5 pixel spacing
    // is below that range even at this small resolution.
    const auto supportedView = [](RenderAlgorithmEnum algorithm) {
        return (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2 ||
                algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO ||
                algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2LAO ||
                algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv3 ||
                algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv3 ||
                algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2 ||
                algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2PO ||
                algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2LAO)
                   ? 25u
                   : 5u;
    };
    constexpr auto cpu = RefOrbitCalc::PerturbationAlg::STPeriodicity;
    constexpr auto native = LAParameters::Grouping::Default;
    constexpr auto compact = LAParameters::Grouping::Compact;
    for (auto algorithm : {RenderAlgorithmEnum::Gpu1x32PerturbedLAv2,
                           RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2,
                           RenderAlgorithmEnum::Gpu1x32PerturbedLAv3,
                           RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3,
                           RenderAlgorithmEnum::Gpu1x64PerturbedLAv3,
                           RenderAlgorithmEnum::Gpu2x32PerturbedLAv3,
                           RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3,
                           RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3,
                           RenderAlgorithmEnum::Gpu1x64PerturbedLAv2,
                           RenderAlgorithmEnum::Gpu2x32PerturbedLAv2,
                           RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2,
                           RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2}) {
        CompareLosslessFrames(
            camera, supportedView(algorithm), algorithm, IterTypeEnum::Bits32, native, cpu, 120000);
        CompareLosslessFrames(
            camera, supportedView(algorithm), algorithm, IterTypeEnum::Bits64, compact, cpu, 120000);
    }
    for (auto algorithm : {RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO,
                           RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2PO,
                           RenderAlgorithmEnum::Gpu1x32PerturbedLAv2LAO,
                           RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2LAO,
                           RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO,
                           RenderAlgorithmEnum::Gpu2x32PerturbedLAv2PO,
                           RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO,
                           RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO,
                           RenderAlgorithmEnum::Gpu1x64PerturbedLAv2LAO,
                           RenderAlgorithmEnum::Gpu2x32PerturbedLAv2LAO,
                           RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2LAO,
                           RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2LAO})
        CompareLosslessFrames(
            camera, supportedView(algorithm), algorithm, IterTypeEnum::Bits32, native, cpu, 8192);
    // A short prefix of this repeating orbit already qualifies for direct
    // lookup. Verify the renderer and cache on both GPU sample layouts.
    CompareLosslessFrames(camera,
                          28,
                          RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2,
                          IterTypeEnum::Bits32,
                          native,
                          cpu,
                          200000);
    CompareLosslessFrames(camera,
                          28,
                          RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2,
                          IterTypeEnum::Bits64,
                          compact,
                          cpu,
                          200000);
    CompareLosslessFrames(camera,
                          28,
                          RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3,
                          IterTypeEnum::Bits64,
                          native,
                          cpu,
                          200000);
    CompareLosslessFrames(camera,
                          5,
                          RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2,
                          IterTypeEnum::Bits64,
                          LAParameters::Grouping::Medium,
                          RefOrbitCalc::PerturbationAlg::GpuDirect,
                          24000);
    CompareLosslessFrames(camera,
                          5,
                          RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2,
                          IterTypeEnum::Bits32,
                          native,
                          RefOrbitCalc::PerturbationAlg::GPU,
                          4096);

    // RC is lossy by design. Compare against a dense RC table built from
    // the same waypoints, never against a different reference trajectory.
    camera.View(28, false);
    camera.SetNumIterations<uint64_t>(200000);
    camera.SetPerturbationAlg(cpu);
    camera.SetLosslessOrbit(true);
    for (auto algorithm : {RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2,
                           RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv3}) {
        ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
        ASSERT_FALSE(camera.UsesLosslessOrbit());
        camera.GetLAParameters().SetStorage(LAParameters::Storage::Dense);
        const auto baseline = CaptureNativeFrame(camera, nullptr);
        camera.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);
        ASSERT_TRUE(baseline.Counts == CaptureNativeFrame(camera, nullptr).Counts);
        RefOrbitDetails details;
        camera.GetSomeDetails(details);
        ASSERT_FALSE(details.LosslessOrbit);
        ASSERT_TRUE(details.LADeduplicated);
    }
}

void
CheckGpuLosslessTraces()
{
    const auto output = LosslessTrace::TraceDirectory();
    RenderDirectory workingDirectory;
    MPIRPrecision precision{256};
    Fractal camera{12, 8, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    ASSERT_FALSE(camera.GpuBypassed());
    LosslessTrace::Check<true, false, PerturbExtras::Disable, uint32_t, float, float, float, float>(
        camera, output, RenderAlgorithmEnum::Gpu1x32PerturbedLAv2, 25, 8192);
    LosslessTrace::Check<true, false, PerturbExtras::Disable, uint64_t, double, double, double, double>(
        camera, output, RenderAlgorithmEnum::Gpu1x64PerturbedLAv2, 5, 8192);
    LosslessTrace::Check<true,
                         false,
                         PerturbExtras::Disable,
                         uint32_t,
                         double,
                         double,
                         CudaDblflt<MattDblflt>,
                         CudaDblflt<MattDblflt>>(
        camera, output, RenderAlgorithmEnum::Gpu2x32PerturbedLAv2, 25, 8192);
    LosslessTrace::Check<true,
                         false,
                         PerturbExtras::Disable,
                         uint32_t,
                         HDRFloat<float>,
                         float,
                         HDRFloat<float>,
                         float>(camera, output, RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2, 5, 8192);
    LosslessTrace::Check<true,
                         false,
                         PerturbExtras::Disable,
                         uint64_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<double>,
                         double>(camera, output, RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2, 5, 8192);
    LosslessTrace::Check<true,
                         false,
                         PerturbExtras::Disable,
                         uint32_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<CudaDblflt<MattDblflt>>,
                         CudaDblflt<MattDblflt>>(
        camera, output, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2, 28, 40000);
    LosslessTrace::Check<true,
                         false,
                         PerturbExtras::SimpleCompression,
                         uint64_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<double>,
                         double>(
        camera, output, RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2, 28, 40000);
    LosslessTrace::Check<true, true, PerturbExtras::Disable, uint32_t, float, float, float, float>(
        camera, output, RenderAlgorithmEnum::Gpu1x32PerturbedLAv3, 25, 8192);
    LosslessTrace::Check<true, true, PerturbExtras::Disable, uint64_t, double, double, double, double>(
        camera, output, RenderAlgorithmEnum::Gpu1x64PerturbedLAv3, 5, 8192);
    LosslessTrace::Check<true,
                         true,
                         PerturbExtras::Disable,
                         uint32_t,
                         double,
                         double,
                         CudaDblflt<MattDblflt>,
                         CudaDblflt<MattDblflt>>(
        camera, output, RenderAlgorithmEnum::Gpu2x32PerturbedLAv3, 25, 8192);
    LosslessTrace::Check<true,
                         true,
                         PerturbExtras::Disable,
                         uint32_t,
                         HDRFloat<float>,
                         float,
                         HDRFloat<float>,
                         float>(camera, output, RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3, 5, 8192);
    LosslessTrace::Check<true,
                         true,
                         PerturbExtras::Disable,
                         uint64_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<double>,
                         double>(camera, output, RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3, 5, 8192);
    LosslessTrace::Check<true,
                         true,
                         PerturbExtras::Disable,
                         uint32_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<CudaDblflt<MattDblflt>>,
                         CudaDblflt<MattDblflt>>(
        camera, output, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3, 28, 40000);
    LosslessTrace::Check<true,
                         true,
                         PerturbExtras::SimpleCompression,
                         uint64_t,
                         HDRFloat<double>,
                         double,
                         HDRFloat<double>,
                         double>(
        camera, output, RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv3, 28, 40000);
}

void
MeasureLosslessFrames()
{
    if (!BenchmarkRequested("FS_LOSSLESS_BENCH"))
        return;
    RenderDirectory directory;
    MPIRPrecision precision{256};
    Fractal camera{256, 144, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    camera.GetRenderPool()->Drain();
    ASSERT_FALSE(camera.GpuBypassed());
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    const bool longRun = BenchmarkRequested("FS_LOSSLESS_LONG");
    const auto grouping = BenchmarkRequested("FS_LOSSLESS_COMPACT") ? LAParameters::Grouping::Compact
                                                                    : LAParameters::Grouping::Fine;

    if (BenchmarkRequested("FS_LOSSLESS_DEDUP"))
        camera.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);

    // Warm the renderer and upload, then time complete resident frames.
    // Each measurement uses the same LA policy as the raw control.
    const auto run = [&](unsigned view,
                         RenderAlgorithmEnum exact,
                         RenderAlgorithmEnum rc,
                         uint32_t limit) {
        camera.View(view, false);
        camera.SetIterType(IterTypeEnum::Bits32);
        camera.ResetDimensions(256, 144, 1);
        camera.SetNumIterations<uint32_t>(limit);
        camera.GetLAParameters().SetGrouping(grouping);
        std::vector<uint64_t> expected;
        const auto measure = [&](const char *name,
                                 RenderAlgorithmEnum algorithm,
                                 bool lossless,
                                 Lossless::Options options) {
            camera.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
            ASSERT_TRUE(camera.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
            camera.SetLosslessOptions(options);
            camera.SetLosslessOrbit(lossless);
            const auto cold = CaptureNativeFrame(camera, nullptr);
            if (expected.empty())
                expected = cold.Counts;
            if (algorithm == exact)
                ASSERT_TRUE(expected == cold.Counts);
            RefOrbitDetails detail;
            camera.GetSomeDetails(detail);
            ASSERT_TRUE(detail.LosslessOrbit == lossless);
            ASSERT_TRUE(!lossless || detail.OrbitPredictor == options.Method);
            std::vector<uint64_t> durations;
            for (unsigned i = 0; i < 5; ++i) {
                const auto warm = CaptureNativeFrame(camera, nullptr);
                ASSERT_TRUE(cold.Counts == warm.Counts);
                durations.push_back(warm.RenderNs);
            }
            std::sort(durations.begin(), durations.end());
            const auto hits = LosslessTraceAccess::CountPredictions(camera);
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "LosslessBench view=" << view << " algorithm=" << camera.GetRenderAlgorithmName()
                << " codec=" << name << " block=" << options.BlockSize << " cap=" << limit
                << " samples=" << detail.UncompressedIters << " physical=" << detail.CompressedIters
                << " bytes=" << detail.OrbitBytes << " predicted=" << hits.Predicted
                << " exact_xy=" << hits.BothExact
                << " upload=" << (lossless ? detail.PreferredUploadBytes : detail.OrbitBytes)
                << " direct=" << detail.DirectDictionary << " rows=" << detail.LASize
                << " stored=" << detail.LAPhysicalRows << " la_bytes=" << detail.LABytes
                << " index_bytes=" << detail.LAIndexBytes << " device_la=" << detail.Upload.DeviceLABytes
                << " mapped_la=" << detail.Upload.MappedLABytes
                << " device_orbit=" << detail.Upload.DeviceOrbitBytes
                << " mapped_orbit=" << detail.Upload.MappedOrbitBytes
                << " divisor=" << camera.GetLAParameters().PeriodDivisor(algorithm == rc) << " escaped="
                << std::count_if(cold.Counts.begin(),
                                 cold.Counts.end(),
                                 [limit](uint64_t count) { return count < limit; })
                << " prepare_us=" << cold.PrepareNs / 1000 << " cold_us=" << cold.RenderNs / 1000
                << " median_us=" << durations[durations.size() / 2] / 1000;
        };
        measure("raw", exact, false, {});
        measure("RC", rc, false, {});
        if (grouping != LAParameters::Grouping::Compact &&
            exact != RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO &&
            exact != RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO) {
            camera.GetLAParameters().SetGrouping(LAParameters::Grouping::Default);
            measure("RC-default", rc, false, {});
            camera.GetLAParameters().SetGrouping(grouping);
        }
        measure("auto", exact, true, {});
        if (longRun && !BenchmarkRequested("FS_LOSSLESS_ALL")) {
            measure(
                "fixed", exact, true, {Lossless::Predictor::Fixed, Lossless::Dictionary::Automatic, 64});
            return;
        }
        for (auto block : {32u, 64u, 128u}) {
            measure("fma", exact, true, {Lossless::Predictor::Fma, Lossless::Dictionary::Packed, block});
            measure("fma-bitmap",
                    exact,
                    true,
                    {Lossless::Predictor::FmaBitmap, Lossless::Dictionary::Packed, block});
            if (block == 64 || BenchmarkRequested("FS_LOSSLESS_ALL")) {
                measure("wide",
                        exact,
                        true,
                        {Lossless::Predictor::Wide, Lossless::Dictionary::Packed, block});
                measure("fixed",
                        exact,
                        true,
                        {Lossless::Predictor::Fixed, Lossless::Dictionary::Packed, block});
            }
        }
        // Forced direct is meaningful only when the input has spans.
        RefOrbitDetails last;
        camera.GetSomeDetails(last);
        if (last.SharedSpans)
            measure("direct", exact, true, {Lossless::Predictor::Fma, Lossless::Dictionary::Direct, 64});
    };
    if (BenchmarkRequested("FS_LOSSLESS_ALL")) {
        run(5,
            RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2,
            RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2,
            120000);
        run(25,
            RenderAlgorithmEnum::Gpu1x32PerturbedLAv3,
            RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv3,
            120000);
        run(28,
            RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3,
            RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv3,
            200000);
    }
    run(5,
        RenderAlgorithmEnum::Gpu1x64PerturbedLAv2,
        RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2,
        longRun ? 4'718'592u : 120000u);
    run(5,
        RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2,
        RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2,
        longRun ? 4'718'592u : 120000u);
    run(25,
        RenderAlgorithmEnum::Gpu2x32PerturbedLAv2,
        RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2,
        longRun ? 1'000'000u : 120000u);
    run(5,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2,
        longRun ? 4'718'592u : 120000u);
    run(5,
        RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO,
        RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2PO,
        longRun ? 65'536u : 8192u);
    run(5,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2PO,
        longRun ? 65'536u : 8192u);
    run(28,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2,
        RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2,
        longRun ? 128'000'000u : 200000u);
}

// CUDA render fixtures use Release because the Debug GPU PNG encoder can fail in CUB scan.
const bool registered = [] {
    TestFramework::RegisterCase("LosslessOrbit_CudaTraceReplay", CheckGpuLosslessTraces, true, "", true);
    TestFramework::RegisterCase("LosslessOrbit_CudaWords", CheckLosslessUploads, true, "", false);
    TestFramework::RegisterCase("LosslessOrbit_RenderParity", CheckLosslessFrames, true, "", true);
    TestFramework::RegisterCase("LosslessOrbit_Benchmark", MeasureLosslessFrames, true, "", true);
    TestFramework::RegisterCase(
        "CudaLA_ProfileView5",
        [] {
            if (BenchmarkRequested("FS_LA_VIEW5"))
                ProfileAutoView(5, 4'718'592u);
        },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLA_ProfileView10",
        [] {
            if (BenchmarkRequested("FS_LA_VIEW10"))
                ProfileAutoView(10, 2'147'483'646u);
        },
        true,
        "",
        true);
    TestFramework::RegisterCase("CudaLARender_Auto", CheckAutoRendering, true, "", true);
    TestFramework::RegisterCase(
        "CudaLARender_CachedHierarchy",
        [] {
            constexpr auto cpu = RefOrbitCalc::PerturbationAlg::STPeriodicity;
            CheckCachedHierarchy(5, IterTypeEnum::Bits32, false, cpu);
            CheckCachedHierarchy(5, IterTypeEnum::Bits64, true, cpu);
            CheckCachedHierarchy(11, IterTypeEnum::Bits32, false, cpu);
            CheckCachedHierarchy(14, IterTypeEnum::Bits64, false, cpu);
            // GPU producers first publish plain doubles. The compressed
            // pair must retain that exact source across table changes.
            CheckCachedHierarchy(
                5, IterTypeEnum::Bits32, true, RefOrbitCalc::PerturbationAlg::GpuDirect);
            CheckCachedHierarchy(5, IterTypeEnum::Bits64, true, RefOrbitCalc::PerturbationAlg::GPU);
        },
        true,
        "",
        true);
    for (unsigned view : {5u, 11u, 14u, 25u, 26u, 28u, 30u})
        TestFramework::RegisterCase(
            "CudaLA_Native" + std::to_string(view),
            [view] { CompareNativeRenderers(view); },
            true,
            "",
            true);
    TestFramework::RegisterCase("CudaLA_Performance", MeasureLAv3, true, "", true);
    TestFramework::RegisterCase("CudaLARender_BailoutEquality", CheckLaBailoutEquality, true, "", true);
    TestFramework::RegisterCase("CudaLARender_V3Replacement", CheckLAv3Replacement, true, "", true);
    // These inputs share the established raw count baselines. Exercise
    // both sequential readers and counter widths through normal dispatch.
    TestFramework::RegisterCase(
        "CudaLARender_V3",
        [] { CheckRender("GpuHDRx32PerturbedLAv3", "fce327cad6f3d50d"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_V3Compressed",
        [] { CheckRender("GpuHDRx32PerturbedRCLAv3", "fce327cad6f3d50d"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_Full",
        [] { CheckRender("GpuHDRx32PerturbedLAv2", "fce327cad6f3d50d"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_LAOnly",
        [] { CheckRender("GpuHDRx32PerturbedLAv2LAO", "0000000000000000"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_CompressedFull",
        [] { CheckRender("GpuHDRx32PerturbedRCLAv2", "fce327cad6f3d50d"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_CompressedLAOnly",
        [] { CheckRender("GpuHDRx32PerturbedRCLAv2LAO", "0000000000000000"); },
        true,
        "",
        true);
    return true;
}();

} // namespace

// A bounded raster has its own pitch. Do not pool it with the stratified
// samples from the full-resolution viewport, even when the orbit is shared.
namespace {
// The direct control uses the mathematical screen coordinate and starts at
// critical z=0. Counts exclude the first rejected iterate, as in ScalarTail.
// Repeat with more guard bits before interpreting a chaotic sample.
uint32_t
DirectEscapes(const PointZoomBBConverter &box,
              unsigned x,
              unsigned y,
              unsigned width,
              unsigned height,
              unsigned limit,
              uint64_t bits)
{
    MPIRPrecision precision{bits};
    const auto cx = box.GetMinX() + box.GetDeltaX(width, 1) * HighPrecision{x};
    const auto cy = box.GetMaxY() - box.GetDeltaY(height, 1) * HighPrecision{y};
    HighPrecision zr{0}, zi{0}, xx{0}, yy{0}, norm{0};
    for (unsigned i = 0; i < limit; ++i) {
        mpf_mul(zi.backend(), zr.backend(), zi.backend());
        mpf_mul_2exp(zi.backend(), zi.backend(), 1);
        mpf_add(zi.backend(), zi.backend(), cy.backend());
        mpf_sub(zr.backend(), xx.backend(), yy.backend());
        mpf_add(zr.backend(), zr.backend(), cx.backend());
        mpf_mul(xx.backend(), zr.backend(), zr.backend());
        mpf_mul(yy.backend(), zi.backend(), zi.backend());
        mpf_add(norm.backend(), xx.backend(), yy.backend());
        if (mpf_cmp_ui(norm.backend(), PixelBailoutSquared) >= 0)
            return i;
    }
    return limit;
}

// An independent host execution over the same staged rows used for upload.
// Preserve exact dyadics, including the common exponent of each complex value.
// No CUDA runtime or timers are used by this observer.
struct RowEvidence {
    LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> &Table;
    std::ofstream &Output;
    HDRFloatComplex<double> Input{}, Prepared{};
    uint32_t Next{};

    void
    Scalar(HDRFloat<double> value)
    {
        const auto raw = FractalShark::CpuTraceNumber::Capture(value);
        ASSERT_TRUE(raw.m_Finite && raw.m_Limbs.size() <= 1);
        Output << ' ' << (raw.m_Negative ? "-" : "") << (raw.m_Limbs.empty() ? 0 : raw.m_Limbs.front())
               << ' ' << raw.m_Exponent;
    }

    void
    Pair(const HDRFloatComplex<double> &value)
    {
        Scalar(value.getRe());
        Scalar(value.getIm());
    }

    void
    AtReturn(uint32_t start, uint32_t length, const HDRFloatComplex<double> &value)
    {
        ASSERT_EQ(start, Next);
        Next += length;
        Output << "at " << start << ' ' << length;
        Pair(value);
        Output << '\n';
    }

    void
    LaInput(const HDRFloatComplex<double> &input, const HDRFloatComplex<double> &prepared)
    {
        Input = input;
        Prepared = prepared;
    }

    void
    LaJump(
        uint32_t stage, uint32_t index, uint32_t start, uint32_t length, const HDRFloatComplex<double> &)
    {
        ASSERT_EQ(start, Next);
        Next += length;
        const auto entry = Table.getLAIndex(stage) + index;
        const auto &row = Table.GetLAs()[entry];
        ASSERT_EQ(row.LAi.StepLength, length);
        Output << "row " << start << ' ' << length << ' ' << stage << ' ' << index << ' '
               << Table.getMacroItCount(stage);
        Scalar(row.LAThreshold);
        Scalar(row.LAThresholdC);
        Pair(row.Ref);
        Pair(Table.GetLAs()[entry + 1].Ref);
        Pair(row.ZCoeff);
        Pair(row.CCoeff);
        Pair(Input);
        Pair(Prepared);
    }

    void
    LaOutput(const HDRFloatComplex<double> &delta, const HDRFloatComplex<double> &z, bool reset)
    {
        Pair(delta);
        Pair(z);
        Output << ' ' << reset << '\n';
    }
};

void
CaptureHostRows(const LAStudy::Panel<HDRFloat<double>, double> &panel,
                LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> &table,
                const std::filesystem::path &path)
{
    std::ofstream output(path);
    ASSERT_TRUE(output.good());
    output << "rows1 " << panel.Width << ' ' << panel.Height << ' ' << panel.Size << ' ' << panel.Limit
           << '\n';
    const auto readOrbit = [&](uint32_t i) {
        ASSERT_TRUE(i < panel.Size);
        return HDRFloatComplex<double>{panel.Points[i].x, panel.Points[i].y};
    };
    for (const auto [x, y] : {std::pair{185, 10}, {96, 61}, {185, 245}, {96, 194}, {0, 0}}) {
        RowEvidence trace{table, output};
        const HDRFloatComplex<double> dc{panel.Dx * HDRFloat<double>{x} - panel.CenterX,
                                         -panel.Dy * HDRFloat<double>{y} - panel.CenterY};
        output << "pixel " << x << ' ' << y;
        trace.Pair(dc);
        output << '\n';
        HDRFloatComplex<double> delta{HDRFloat<double>{0}, HDRFloat<double>{0}}, z{};
        uint32_t count = 0, cursor = 0;
        FractalShark::LA::AdvancePixel(table,
                                       panel.Limit,
                                       dc,
                                       panel.Size - 1,
                                       panel.Period,
                                       readOrbit,
                                       count,
                                       cursor,
                                       delta,
                                       z,
                                       trace);
        ASSERT_EQ(trace.Next, count);
        output << "tail " << count << ' ' << cursor;
        trace.Pair(delta);
        trace.Pair(readOrbit(cursor));
        output << '\n';

        // Keep the scalar operands separate after handoff. A shared complex
        // exponent would round the smaller component before the next step.
        auto a = delta.getRe();
        auto b = delta.getIm();
        while (count < panel.Limit) {
            ASSERT_TRUE(cursor + 1 < panel.Size);
            const auto &current = panel.Points[cursor];
            const auto sx = current.x * HDRFloat<double>{2} + a;
            const auto sy = current.y * HDRFloat<double>{2} + b;
            HDRFloat<double>::custom_perturb2(a, b, a, sx, b, sy, dc.getRe(), dc.getIm());
            const auto &next = panel.Points[++cursor];
            const auto zx = next.x + a;
            const auto zy = next.y + b;
            const auto norm = HdrReduce(zx.square() + zy.square());
            const auto offset = HdrReduce(a.square() + b.square());
            const bool escape =
                norm.getMantissa() != 0 && norm.compareToBothPositiveReduced(HDRFloat<double>{4}) >= 0;
            const bool reset =
                !escape && count + 1 < panel.Limit &&
                (HdrCompareToBothPositiveReducedLT(norm, offset) || cursor >= panel.Size - 1);
            output << "step " << count << ' ' << cursor;
            trace.Scalar(next.x);
            trace.Scalar(next.y);
            trace.Scalar(a);
            trace.Scalar(b);
            trace.Scalar(zx);
            trace.Scalar(zy);
            trace.Scalar(norm);
            trace.Scalar(offset);
            output << ' ' << reset << ' ' << escape << '\n';
            if (escape)
                break;
            ++count;
            if (reset) {
                cursor = 0;
                a = zx;
                b = zy;
            }
        }
        output << "end " << count << '\n';
    }
    output.close();
    ASSERT_TRUE(output.good());
}

enum class PanelTask { Device, HostEvidence, FullFrame };

template <class M>
void
CapturePanel(
    uint32_t view, uint32_t aa, const std::filesystem::path &directory, uint32_t budget, PanelTask task)
{
    using T = HDRFloat<M>;
    const bool fullFrame = task == PanelTask::FullFrame;
    const bool replay =
        !fullFrame && (task == PanelTask::HostEvidence || BenchmarkRequested("FS_LA_REPLAY"));
    const bool raster = fullFrame || replay || BenchmarkRequested("FS_LA_RASTER");
    const uint32_t width = fullFrame    ? LAStudy::Width
                           : replay     ? 256
                           : view == 28 ? (raster ? 192 : 768)
                                        : (raster ? 128 : 1080);
    const uint32_t height = fullFrame    ? LAStudy::Height
                            : replay     ? 256
                            : view == 28 ? (raster ? 80 : 320)
                                         : (raster ? 128 : 1080);
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(width, height, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    fractal.ResetDimensions(width, height, aa);
    fractal.SetIterType(IterTypeEnum::Bits32);
    if (budget)
        fractal.SetNumIterations<uint32_t>(budget);
    fractal.GetLAParameters() = LAParameters{};
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2},
                          (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2});
    const auto &box = fractal.GetPtz();
    const auto *orbit = calculator.GetAndCreateUsefulPerturbationResults<
        uint32_t,
        std::conditional_t<std::is_floating_point_v<M>, T, HDRFloat<double>>,
        std::conditional_t<std::is_floating_point_v<M>, M, double>,
        PerturbExtras::Disable,
        RefOrbitCalc::Extras::IncludeLAv3,
        T>(box);
    ASSERT_TRUE(orbit && orbit->GetLaReference());
    const LAStudy::Panel<T, M> panel{*orbit->GetLaReference(),
                                     orbit->GetOrbitData(),
                                     orbit->GetCountOrbitEntries(),
                                     orbit->GetPeriodMaybeZero(),
                                     orbit->GetOrbitXLow(),
                                     orbit->GetOrbitYLow(),
                                     T(box.GetDeltaX(width, aa)),
                                     T(box.GetDeltaY(height, aa)),
                                     T(orbit->GetHiX() - box.GetMinX()),
                                     T(orbit->GetHiY() - box.GetMaxY()),
                                     width * aa,
                                     height * aa,
                                     fractal.GetNumIterations<uint32_t>(),
                                     raster};
    if (task == PanelTask::HostEvidence) {
        if constexpr (std::is_same_v<M, double>) {
            // Vary only the acceptance budgets. The underlying reference,
            // pixel pitch and detector settings stay fixed within each series.
            for (const bool v3 : {false, true}) {
                for (const int guard : {0, 8, 16}) {
                    auto parameters = fractal.GetLAParameters();
                    if (v3)
                        parameters = FractalShark::LAv3::ConstructionParameters(parameters);
                    parameters.AdjustLAThresholdScaleExponent(-guard);
                    parameters.AdjustLAThresholdCScaleExponent(-guard);
                    LAReference<uint32_t, T, M, PerturbExtras::Disable> table{
                        parameters, v3, AddPointOptions::DontSave, L"", L""};
                    table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                    ASSERT_TRUE(table.IsValid());
                    CaptureHostRows(
                        panel,
                        table,
                        directory / ((v3 ? "rows-v3-" : "rows-v2-") + std::to_string(guard) + ".txt"));
                }
            }
        }
        return;
    }
    const auto file = (raster ? "raster-" : "panel-") + std::to_string(view) + "-" + std::to_string(aa) +
                      "-" + (std::is_floating_point_v<M> ? std::to_string(sizeof(M) * 8) : "2x32") +
                      "-" + std::to_string(budget) + ".txt";
    if (replay) {
        if constexpr (std::is_same_v<M, double>) {
            if (view == 11 && aa == 1) {
                std::ofstream direct(directory / ("direct-" + file));
                const uint64_t bits = HighPrecision::defaultPrecisionInBits() + 256;
                for (const auto [x, y] : {std::pair{185u, 10u},
                                          std::pair{96u, 61u},
                                          std::pair{185u, 245u},
                                          std::pair{96u, 194u},
                                          std::pair{0u, 0u}}) {
                    const auto a = DirectEscapes(box, x, y, width, height, panel.Limit, bits);
                    const auto b = DirectEscapes(box, x, y, width, height, panel.Limit, bits + 256);
                    direct << x << ' ' << y << ' ' << bits << ' ' << a << ' ' << b << '\n';
                    ASSERT_TRUE(a == b);
                }
                ASSERT_TRUE(direct.good());
            }
        }
        LAStudy::Replay(panel, directory / ("v3-" + file));
        if constexpr (std::is_floating_point_v<M>) {
            // Freeze the source orbit across stage detectors. Keep assembly
            // separate from composition, upload and pixel execution.
            std::ofstream costs(directory / ("builder-" + file));
            for (const bool v3 : {false, true}) {
                auto parameters = fractal.GetLAParameters();
                parameters.SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
                if (v3)
                    parameters = FractalShark::LAv3::ConstructionParameters(parameters);
                LAConstructionStudy study{};
                LAReference<uint32_t, T, M, PerturbExtras::Disable> table{
                    parameters, v3, AddPointOptions::DontSave, L"", L""};
                table.ObserveConstruction(&study);
                table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                table.ObserveConstruction(nullptr);
                ASSERT_TRUE(study.Identical);
                costs << v3 << ' ' << table.GetLAs().GetSize() << ' ' << table.GetLAStageCount() << ' '
                      << study.Ranges << ' ' << study.CopiedRows << ' ' << study.StageZero << ' '
                      << study.Merge << ' ' << study.Composition << ' ' << study.Transform << '\n';
                if (!v3) {
                    const LAStudy::Panel<T, M> control{table,
                                                       panel.Points,
                                                       panel.Size,
                                                       panel.Period,
                                                       panel.Cx,
                                                       panel.Cy,
                                                       panel.Dx,
                                                       panel.Dy,
                                                       panel.CenterX,
                                                       panel.CenterY,
                                                       panel.Width,
                                                       panel.Height,
                                                       panel.Limit,
                                                       true};
                    LAStudy::Replay(control, directory / ("v2-" + file));
                }
            }
            ASSERT_TRUE(costs.good());
        }
        return;
    }
    LAStudy::Measure(panel, directory / file);
}

void
CapturePanels(uint32_t view, uint32_t aa)
{
    if (!BenchmarkRequested("FS_LA_BENCH"))
        return;
    const auto directory = std::filesystem::path{TestFramework::CurrentOptions().OutputDirectory};
    ASSERT_TRUE(!directory.empty());
    std::filesystem::create_directories(directory);
    const auto cap = BenchmarkRequested("FS_LA_SMOKE")     ? 8192u
                     : BenchmarkRequested("FS_LA_DEFAULT") ? 0u
                     : BenchmarkRequested("FS_LA_LONG")    ? 16'000'000u
                                                           : 1'000'000u;
    if (BenchmarkRequested("FS_LA_PAIR")) {
        CapturePanel<CudaDblflt<MattDblflt>>(view, aa, directory, cap, PanelTask::Device);
        return;
    }
    CapturePanel<float>(view, aa, directory, cap, PanelTask::Device);
    CapturePanel<double>(view, aa, directory, cap, PanelTask::Device);
}
} // namespace

TEST(LA_HostRowEvidence)
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces)
        return;
    ASSERT_TRUE(!options.OutputDirectory.empty());
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    CapturePanel<double>(11, 1, directory, 0, PanelTask::HostEvidence);
}

TEST(LA_HostDirectControls)
{
    // The paired comparison and the row witness study use different
    // square rasters. Require agreement at two precisions before checking
    // the first rejected iterate for each named pixel.
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    struct Witness {
        unsigned X;
        unsigned Y;
        unsigned Safe;
    };
    const auto check = [](unsigned view,
                          unsigned side,
                          unsigned budget,
                          unsigned bits,
                          std::initializer_list<Witness> samples) {
        Fractal fractal(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
        fractal.GetRenderPool()->Drain();
        fractal.SetResultsAutosave(AddPointOptions::DontSave);
        fractal.View(view, false);
        fractal.ResetDimensions(side, side, 1);
        std::ostringstream differences;
        for (const auto &sample : samples) {
            const auto &box = fractal.GetPtz();
            const auto count = DirectEscapes(box, sample.X, sample.Y, side, side, budget, bits);
            ASSERT_EQ(count, DirectEscapes(box, sample.X, sample.Y, side, side, budget, bits + 256));
            if (count != sample.Safe)
                differences << view << " (" << sample.X << ", " << sample.Y << ") " << count << " ";
        }
        return differences.str();
    };
    const auto paired = check(5,
                              128,
                              4'718'592,
                              576,
                              {{30, 1, 79994},
                               {75, 18, 82477},
                               {55, 38, 84937},
                               {36, 63, 90666},
                               {108, 73, 81291},
                               {8, 107, 81601},
                               {36, 117, 82635},
                               {99, 127, 79529}});
    ASSERT_EQ(paired, std::string{});
    // The five View 11 controls take millions of 2752-bit MPIR updates.
    // Run them with the opt-in trace audit, alongside the row evidence.
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    const auto rows = check(
        11,
        256,
        2'880'000,
        2752,
        {{185, 10, 490096}, {96, 61, 515590}, {185, 245, 492387}, {96, 194, 528594}, {0, 0, 484123}});
    ASSERT_EQ(rows, std::string{});
}

namespace {

// Timing and correctness runs must construct the same AA1 camera, including
// Auto reference selection and the iteration width used to capture the baseline.
std::unique_ptr<Fractal>
PairCamera(unsigned view, RenderAlgorithmEnum algorithm)
{
    auto f = std::make_unique<Fractal>(
        LAStudy::Width, LAStudy::Height, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    f->GetRenderPool()->Drain();
    ASSERT_FALSE(f->GpuBypassed());
    f->SetResultsAutosave(AddPointOptions::DontSave);
    f->View(view, false);
    f->SetIterType(IterTypeEnum::Bits32);
    f->ResetDimensions(LAStudy::Width, LAStudy::Height, 1);
    f->SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    ASSERT_TRUE(f->SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    return f;
}

// Native render validation. The two cameras are independent so both
// full uploads remain warm when the experiment alternates algorithms.
void
PairNative(unsigned view, const std::filesystem::path &directory)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    auto v2 = PairCamera(view, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2);
    auto v3 = PairCamera(view, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3);
    const auto limit = v3->GetNumIterations<uint32_t>();
    ASSERT_EQ(limit, v2->GetNumIterations<uint32_t>());
    if (view == 5)
        ASSERT_EQ(limit, 4'718'592u);
    const auto stem = "frame-" + std::to_string(view);
    std::ofstream out(directory / (stem + ".txt"));
    out << "block rank version limit rows entries period prepareNs renderNs\n";
    std::vector<uint64_t> a;
    std::vector<uint64_t> b;
    for (int block = -1; block < LAStudy::Blocks; ++block) {
        const int count = block < 0 ? 2 : 4;
        for (int rank = 0; rank < count; ++rank) {
            const bool newest = block < 0 ? rank != 0 : (rank == 1 || rank == 2) != bool(block & 1);
            auto &fractal = newest ? *v3 : *v2;
            auto &expected = newest ? b : a;
            auto frame = CaptureNativeFrame(fractal, nullptr);
            ASSERT_EQ(frame.Counts.size(), size_t(LAStudy::Width) * LAStudy::Height);
            RefOrbitDetails details;
            fractal.GetSomeDetails(details);
            ASSERT_TRUE(details.UncompressedIters > 0);
            ASSERT_TRUE(fractal.GetRenderAlgorithm() ==
                        (newest ? RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3
                                : RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2));
            if (expected.empty()) {
                expected = std::move(frame.Counts);
                std::ofstream raw(directory / (stem + (newest ? "-3.bin" : "-2.bin")), std::ios::binary);
                raw.write(reinterpret_cast<const char *>(expected.data()),
                          expected.size() * sizeof(uint64_t));
                raw.close();
                ASSERT_TRUE(raw.good());
            } else {
                ASSERT_TRUE(frame.Counts == expected);
            }
            out << block << ' ' << rank << ' ' << (newest ? 3 : 2) << ' ' << limit << ' '
                << details.LASize << ' ' << details.UncompressedIters << ' '
                << details.InternalPeriodMaybeZero << ' ' << frame.PrepareNs << ' ' << frame.RenderNs
                << '\n';
            out.flush();
            ASSERT_TRUE(out.good());
        }
    }
}

// HDR32 can borrow its original orbit directly. The paired study below
// exercises a separate converted generation and the same switch protocol.
void
FloatVersions(unsigned view, const std::filesystem::path &directory)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal camera(LAStudy::Width, LAStudy::Height, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    camera.GetRenderPool()->Drain();
    camera.SetResultsAutosave(AddPointOptions::DontSave);
    camera.View(view, false);
    camera.ResetDimensions(LAStudy::Width, LAStudy::Height, 1);
    camera.SetIterType(IterTypeEnum::Bits32);
    ASSERT_TRUE(camera.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)));
    const auto &box = camera.GetPtz();
    RefOrbitCalc calculator(camera, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                          (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
    using Input = HDRFloat<float>;
    using Hierarchy = LAReference<unsigned, Input, float, PerturbExtras::Disable>;
    std::ofstream out(directory / ("build-float-" + std::to_string(view) + ".txt"));
    auto start = std::chrono::steady_clock::now();
    const auto record = [&](const char *name) {
        const auto end = std::chrono::steady_clock::now();
        out << name << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
            << '\n';
        start = std::chrono::steady_clock::now();
    };
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         Input,
                                                         float,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(box);
    ASSERT_TRUE(orbit && orbit->GetCountOrbitEntries() > 1);
    record("orbit");
    Hierarchy second(camera.GetLAParameters(), false, AddPointOptions::DontSave, L"", L"");
    second.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
    record("second");
    Hierarchy third(FractalShark::LAv3::ConstructionParameters(camera.GetLAParameters()),
                    true,
                    AddPointOptions::DontSave,
                    L"",
                    L"");
    third.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
    record("third");
    ASSERT_TRUE(second.IsValid() && third.IsValid() && out.good());
    const LAStudy::Panel<Input, float> panel{third,
                                             orbit->GetOrbitData(),
                                             orbit->GetCountOrbitEntries(),
                                             orbit->GetPeriodMaybeZero(),
                                             orbit->GetOrbitXLow(),
                                             orbit->GetOrbitYLow(),
                                             Input(box.GetDeltaX(LAStudy::Width, 1)),
                                             Input(box.GetDeltaY(LAStudy::Height, 1)),
                                             Input(orbit->GetHiX() - box.GetMinX()),
                                             Input(orbit->GetHiY() - box.GetMaxY()),
                                             LAStudy::Width,
                                             LAStudy::Height,
                                             camera.GetNumIterations<uint32_t>(),
                                             true};
    LAStudy::MeasureVersions(panel,
                             second,
                             orbit->GetGenerationNumber(),
                             orbit->GetGenerationNumber(),
                             directory / ("version-float-" + std::to_string(view) + ".txt"));
}

// Repeat direct iteration at two independent working precisions. The
// sector samples estimate typical errors and disagreement-conditioned
// errors separately. Extreme differences are diagnostics only.
void
AuditPair(const PointZoomBBConverter &box,
          unsigned view,
          unsigned limit,
          const std::filesystem::path &directory)
{
    constexpr unsigned w = LAStudy::Width, h = LAStudy::Height;
    const auto suffix = std::to_string(view);
    const auto load = [&](int version) {
        std::ifstream raw(directory / ("pair-" + suffix + "-" + std::to_string(version) + ".bin"),
                          std::ios::binary);
        std::vector<uint32_t> values(size_t(w) * h);
        raw.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(uint32_t));
        ASSERT_TRUE(raw.good());
        ASSERT_EQ(raw.peek(), std::char_traits<char>::eof());
        return values;
    };
    const auto a = load(2), b = load(3);
    const bool auditChanges = BenchmarkRequested("FS_LA_AUDIT_DELTA");
    std::ofstream out(directory / ((auditChanges ? "delta-" : "oracle-") + suffix + ".txt"));
    out << "group x y v2 v3 bits direct guarded\n";
    const uint64_t bits = HighPrecision::defaultPrecisionInBits() + 256;
    const auto label = [&](const char *group, unsigned index) {
        const auto x = index % w, y = index / w;
        const auto low = DirectEscapes(box, x, y, w, h, limit, bits);
        const auto high = DirectEscapes(box, x, y, w, h, limit, bits + 256);
        out << group << ' ' << x << ' ' << y << ' ' << a[index] << ' ' << b[index] << ' ' << bits << ' '
            << low << ' ' << high << '\n';
        out.flush();
        ASSERT_TRUE(out.good());
    };
    // Optionally compare with a previous build at identical dimensions
    // and camera geometry. Audit every changed pixel on sparse revisions.
    // A bounded uniform reservoir covers larger changes without allowing
    // an accidental full-frame direct MPIR render.
    if (auditChanges) {
        const auto prior = [&](unsigned version) {
            const auto path = directory / ("prior-" + suffix + "-" + std::to_string(version) + ".bin");
            std::ifstream raw(path, std::ios::binary);
            std::vector<uint64_t> values(size_t(w) * h);
            raw.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(uint64_t));
            ASSERT_TRUE(raw.good());
            ASSERT_EQ(raw.peek(), std::char_traits<char>::eof());
            return values;
        };
        const auto oldA = prior(2), oldB = prior(3);
        constexpr unsigned budget = 64;
        std::mt19937 engine(263U);
        std::vector<unsigned> selected;
        unsigned changed = 0;
        for (unsigned i = 0; i < w * h; ++i) {
            if (a[i] == oldA[i] && b[i] == oldB[i])
                continue;
            ++changed;
            if (changed <= budget) {
                selected.push_back(i);
            } else {
                const auto j = std::uniform_int_distribution<unsigned>(0, changed - 1)(engine);
                if (j < budget)
                    selected[j] = i;
            }
        }
        for (const auto index : selected)
            label("changed", index);
        return;
    }
    // Exactly one uniformly selected location per equal-area sector.
    // Reservoir selection makes the second sample uniform among the
    // disagreements in that sector without treating it as an image mean.
    // Independent streams keep uniform samples stable across arithmetic
    // revisions even when the number of disagreements changes.
    std::mt19937 uniform(419U);
    std::mt19937 random(421U);
    constexpr unsigned side = 240;
    static_assert(w % side == 0 && h % side == 0);
    std::vector<unsigned> extremes;
    for (unsigned y = 0; y < h; y += side) {
        for (unsigned x = 0; x < w; x += side) {
            unsigned disagreements = 0, pick = 0, largest = 0;
            const auto distance = [&](unsigned i) { return std::abs(int64_t(a[i]) - b[i]); };
            const auto pos = [&](unsigned j) { return (y + j / side) * w + x + j % side; };
            label("uniform", pos(std::uniform_int_distribution<unsigned>(0, side * side - 1)(uniform)));
            for (unsigned j = 0; j < side * side; ++j) {
                const auto i = pos(j);
                if (a[i] == b[i])
                    continue;
                if (!disagreements || distance(i) > distance(largest))
                    largest = i;
                if (std::uniform_int_distribution<unsigned>(1, ++disagreements)(random) == 1)
                    pick = i;
            }
            if (disagreements) {
                label("different", pick);
                extremes.push_back(largest);
            }
        }
    }
    std::sort(extremes.begin(), extremes.end(), [&](unsigned i, unsigned j) {
        return std::abs(int64_t(a[i]) - b[i]) > std::abs(int64_t(a[j]) - b[j]);
    });
    for (size_t i = 0; i < std::min<size_t>(16, extremes.size()); ++i)
        label("extreme", extremes[i]);
}

// Freeze one original and one converted orbit. Build each hierarchy from
// the original double values with the application's small-exponent policy.
// Converting the finished table is different from building on rounded pairs.
void
PairDevice(unsigned view, const std::filesystem::path &directory)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(LAStudy::Width, LAStudy::Height, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(LAStudy::Width, LAStudy::Height, 1);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
    const auto limit = fractal.GetNumIterations<uint32_t>();
    const auto &box = fractal.GetPtz();
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                          (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
    std::ofstream timing(directory / ("build-" + std::to_string(view) + ".txt"));
    const auto begin = std::chrono::steady_clock::now();
    const auto *original =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         HDRFloat<double>,
                                                         double,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(box);
    ASSERT_TRUE(original && original->GetCountOrbitEntries() > 1);
    const auto sourceGeneration = original->GetGenerationNumber();
    const auto ready = std::chrono::steady_clock::now();
    const auto *orbit = calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                         HDRFloat<double>,
                                                                         double,
                                                                         PerturbExtras::Disable,
                                                                         RefOrbitCalc::Extras::None,
                                                                         LAStudy::PairNumber>(box);
    const auto converted = std::chrono::steady_clock::now();
    ASSERT_TRUE(orbit && !orbit->GetLaReference());
    // Conversion can retire entries under memory pressure. Reacquire the
    // original before borrowing it, and insist on the captured generation.
    original = calculator.GetUsefulPerturbationResults<uint32_t,
                                                       HDRFloat<double>,
                                                       double,
                                                       PerturbExtras::Disable,
                                                       RefOrbitCalc::Extras::None>();
    ASSERT_TRUE(original && original->GetGenerationNumber() == sourceGeneration);
    ASSERT_EQ(orbit->GetCountOrbitEntries(), original->GetCountOrbitEntries());
    const auto ns = [](auto interval) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count();
    };
    timing << "orbit " << sourceGeneration << ' ' << orbit->GetGenerationNumber() << ' '
           << orbit->GetCountOrbitEntries() << ' ' << orbit->GetPeriodMaybeZero() << ' ' << limit << ' '
           << ns(ready - begin) << ' ' << ns(converted - ready) << '\n';
    const auto makeTable = [&](bool newest) {
        const auto parameters =
            newest ? FractalShark::LAv3::ConstructionParameters(fractal.GetLAParameters())
                   : fractal.GetLAParameters();
        const auto start = std::chrono::steady_clock::now();
        LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> table{
            parameters, newest, AddPointOptions::DontSave, L"", L""};
        table.GenerateApproximationData(*original, original->GetMaxRadius(), true);
        const auto built = std::chrono::steady_clock::now();
        auto published = std::make_unique<LAStudy::PairTable>(AddPointOptions::DontSave, L"", L"");
        published->CopyLAReference(table);
        const auto copied = std::chrono::steady_clock::now();
        ASSERT_TRUE(published->IsValid() == table.IsValid());
        timing << "table " << (newest ? 3 : 2) << ' ' << published->GetLAStageCount() << ' '
               << published->GetLAs().GetSize() << ' ' << ns(built - start) << ' ' << ns(copied - built)
               << '\n';
        return published;
    };
    auto second = makeTable(false);
    auto third = makeTable(true);
    ASSERT_TRUE(!original->GetLaReference() && !orbit->GetLaReference());
    timing.close();
    ASSERT_TRUE(timing.good());
    const LAStudy::PairPanel panel{*third,
                                   orbit->GetOrbitData(),
                                   orbit->GetCountOrbitEntries(),
                                   orbit->GetPeriodMaybeZero(),
                                   orbit->GetOrbitXLow(),
                                   orbit->GetOrbitYLow(),
                                   LAStudy::PairNumber(box.GetDeltaX(LAStudy::Width, 1)),
                                   LAStudy::PairNumber(box.GetDeltaY(LAStudy::Height, 1)),
                                   LAStudy::PairNumber(orbit->GetHiX() - box.GetMinX()),
                                   LAStudy::PairNumber(orbit->GetHiY() - box.GetMaxY()),
                                   LAStudy::Width,
                                   LAStudy::Height,
                                   limit,
                                   true};
    if (BenchmarkRequested("FS_LA_VERSIONS"))
        LAStudy::MeasureVersions(panel,
                                 *second,
                                 sourceGeneration,
                                 orbit->GetGenerationNumber(),
                                 directory / ("version-pair-" + std::to_string(view) + ".txt"));
    if (BenchmarkRequested("FS_LA_PAIR_DEVICE"))
        LAStudy::MeasurePair(panel,
                             *second,
                             view,
                             directory,
                             BenchmarkRequested("FS_LA_PROFILE"),
                             BenchmarkRequested("FS_LA_PAIR_DIAGNOSTICS"),
                             BenchmarkRequested("FS_LA_PAIR_CROSS"));
    if (BenchmarkRequested("FS_LA_AUDIT") || BenchmarkRequested("FS_LA_AUDIT_DELTA"))
        AuditPair(box, view, limit, directory);
}

void
PairStudy(unsigned view)
{
    const bool native = BenchmarkRequested("FS_LA_PAIR_FRAME");
    const bool device = BenchmarkRequested("FS_LA_PAIR_DEVICE");
    const bool rebuild = BenchmarkRequested("FS_LA_REBUILD");
    const bool versions = BenchmarkRequested("FS_LA_VERSIONS");
    const bool audit = BenchmarkRequested("FS_LA_AUDIT") || BenchmarkRequested("FS_LA_AUDIT_DELTA");
    if (!native && !device && !rebuild && !versions && !audit)
        return;
    const auto &options = TestFramework::CurrentOptions();
    ASSERT_FALSE(options.OutputDirectory.empty());
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    if (native)
        PairNative(view, directory);
    if (versions)
        FloatVersions(view, directory);
    if (device || versions || audit)
        PairDevice(view, directory);
    if (rebuild)
        LAStudy::PrepareRebuilt(view, directory);
}
} // namespace

TEST(CudaLA_4kView5) { PairStudy(5); }
TEST(CudaLA_4kView11) { PairStudy(11); }
TEST(CudaLA_4kView14) { PairStudy(14); }
TEST(CudaLA_4kView28) { PairStudy(28); }

// Export one independent render per case for the two-precision CPU disk
// oracle. No warmup, timing loop or environment benchmark switches are needed.
TEST(CudaLA_PublishedPlanes)
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return;
    const auto directory = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    for (unsigned view : {5u, 11u, 14u, 28u}) {
        for (const auto algorithm : {RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2,
                                     RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3}) {
            MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
            auto camera = PairCamera(view, algorithm);
            camera->GetRenderPool()->Drain();
            camera->ForceRecalc();
            camera->CalcFractal(true);
            const auto pixels = ReadNativePixels(*camera);
            ASSERT_EQ(pixels.size(), size_t(LAStudy::Width) * LAStudy::Height);
            ASSERT_TRUE(camera->GetRenderAlgorithm() == algorithm);
            RefOrbitDetails details;
            camera->GetSomeDetails(details);
            ASSERT_TRUE(details.UncompressedIters > 0 && details.LASize > 0);
            const bool v3 = algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3;
            const auto stem = "frame-" + std::to_string(view) + (v3 ? "-3" : "-2");
            std::ofstream raw(directory / (stem + ".bin"), std::ios::binary);
            raw.write(reinterpret_cast<const char *>(pixels.data()), pixels.size() * sizeof(uint64_t));
            raw.close();
            ASSERT_TRUE(raw.good());
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << stem << " cap=" << camera->GetNumIterations<uint32_t>()
                << " entries=" << details.UncompressedIters << " rows=" << details.LASize;
        }
    }
}

// Replay existing AA1 frames without creating a CUDA context. Sampling by
// raster rank keeps the sample independent of the size or direction of
// each discrepancy. Cap crossings are a separate population. No endpoint
// is inferred from the two renderers agreeing with one another.
TEST(LAAccuracy_NativePairReplay)
{
    const auto &options = TestFramework::CurrentOptions();
    if (!options.ExportCpuProofTraces || options.OutputDirectory.empty())
        return;
    constexpr uint32_t width = LAStudy::Width;
    constexpr uint32_t height = LAStudy::Height;
    constexpr size_t pixels = size_t{width} * height;
    const auto dir = std::filesystem::absolute(options.OutputDirectory);
    RenderDirectory scratch;
    for (unsigned view : {5u, 11u, 14u, 28u}) {
        const auto stem = "frame-" + std::to_string(view);
        const auto left = dir / (stem + "-2.bin");
        const auto right = dir / (stem + "-3.bin");
        if (!std::filesystem::exists(left) && !std::filesystem::exists(right))
            continue;

        MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
        Fractal camera(width, height, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
        camera.GetRenderPool()->Drain();
        camera.SetResultsAutosave(AddPointOptions::DontSave);
        camera.View(view, false);
        camera.SetIterType(IterTypeEnum::Bits32);
        camera.ResetDimensions(width, height, 1);
        const auto limit = camera.GetNumIterations<uint32_t>();
        const auto load = [&](const std::filesystem::path &path) {
            std::vector<uint64_t> counts(pixels);
            std::ifstream input(path, std::ios::binary);
            input.read(reinterpret_cast<char *>(counts.data()), pixels * sizeof(uint64_t));
            ASSERT_TRUE(input.good() && input.peek() == std::char_traits<char>::eof());
            ASSERT_TRUE(std::ranges::max(counts) <= limit);
            return counts;
        };
        const auto a = load(left), b = load(right);

        // Scale the direct-iteration budget inversely with the square of
        // operand width. A full-budget return below the actual render cap
        // is an unresolved prefix, even if both precisions return it.
        constexpr uint64_t guard = 256, referenceBits = 1024, referenceSteps = 12'000'000;
        const uint64_t bits = HighPrecision::defaultPrecisionInBits() + guard;
        const auto costBits = std::max(referenceBits, bits + guard);
        const auto budget = static_cast<uint32_t>(std::min<uint64_t>(
            limit,
            std::max<uint64_t>(1,
                               referenceSteps * referenceBits * referenceBits / costBits / costBits)));
        std::ofstream out(dir / ("bounded-" + std::to_string(view) + ".txt"));
        out << "group x y v2 v3 bits direct guarded budget limit population\n";
        const auto sample = [&](const char *name, size_t quota, auto eligible) {
            size_t population = 0;
            for (size_t i = 0; i < pixels; ++i)
                population += eligible(i);
            // Take the midpoint of each equal-sized rank interval. Keep
            // the full frame on disk in its original order.
            const auto n = std::min(population, quota);
            size_t rank = 0, taken = 0;
            for (size_t i = 0; i < pixels && taken < n; ++i) {
                if (!eligible(i) || rank++ != (2 * taken + 1) * population / (2 * n))
                    continue;
                const auto x = static_cast<uint32_t>(i % width), y = static_cast<uint32_t>(i / width);
                const auto direct = DirectEscapes(camera.GetPtz(), x, y, width, height, budget, bits);
                const auto guarded =
                    DirectEscapes(camera.GetPtz(), x, y, width, height, budget, bits + guard);
                out << name << ' ' << x << ' ' << y << ' ' << a[i] << ' ' << b[i] << ' ' << bits << ' '
                    << direct << ' ' << guarded << ' ' << budget << ' ' << limit << ' ' << population
                    << std::endl;
                ASSERT_TRUE(out.good());
                ++taken;
            }
            ASSERT_EQ(taken, n);
        };
        sample("control", 8, [&](size_t i) { return a[i] == b[i]; });
        sample("escape", 32, [&](size_t i) { return a[i] != b[i] && std::max(a[i], b[i]) < limit; });
        sample("crossing", 4, [&](size_t i) { return a[i] != b[i] && std::max(a[i], b[i]) == limit; });
    }
}

// Compare the existing traversal policies on the full Auto workload.
// Device-event timings here exclude upload and readback. The separate
// ProfileAutoView fixture measures the complete native frame.
TEST(CudaLA_Panel10)
{
    if (!BenchmarkRequested("FS_LA_VIEW10"))
        return;
    const auto directory = std::filesystem::path{TestFramework::CurrentOptions().OutputDirectory};
    ASSERT_TRUE(!directory.empty());
    std::filesystem::create_directories(directory);
    CapturePanel<float>(10, 1, directory, 0, PanelTask::FullFrame);
}

TEST(CudaLA_Panel5) { CapturePanels(5, 1); }
TEST(CudaLA_Panel11) { CapturePanels(11, 1); }
TEST(CudaLA_Panel30) { CapturePanels(30, 1); }
TEST(CudaLA_Panel14) { CapturePanels(14, 1); }
TEST(CudaLA_Panel14AA) { CapturePanels(14, 4); }
TEST(CudaLA_Panel25) { CapturePanels(25, 1); }
TEST(CudaLA_Panel26) { CapturePanels(26, 1); }
TEST(CudaLA_Panel28) { CapturePanels(28, 1); }

namespace {
// A fresh calculator per sample includes planning, readback and publication. Keep
// viewport initialization and the byte-for-byte comparison outside the interval.
void
MeasurePublishedOrbit(unsigned view, unsigned limit)
{
    if (!BenchmarkRequested("FS_ORBIT_BENCH"))
        return;
    const auto directory = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(1080, 1080, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(limit);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)));
    const auto &box = fractal.GetPtz();
    const auto bits = HighPrecision::defaultPrecisionInBits();
    const auto file = directory / ("orbit-" + std::to_string(view) + "-" + std::to_string(limit));
    std::ofstream timings(file.string() + ".txt");
    ASSERT_TRUE(timings.good());
    // Long runs have separate trials across builds. Short runs include a warmup.
    const unsigned trials = limit > 100'000 ? 1 : 6;
    std::vector<int64_t> first;
    for (unsigned trial = 0; trial < trials; ++trial) {
        RefOrbitCalc calculator(fractal, UINT64_MAX);
        const auto automatic = calculator.GetPerturbationAlg();
        calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::GPU);
        calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                              (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
        const auto start = std::chrono::steady_clock::now();
        const auto *orbit =
            calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                             HDRFloat<float>,
                                                             float,
                                                             PerturbExtras::Disable,
                                                             RefOrbitCalc::Extras::None>(box);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        ASSERT_TRUE(orbit && orbit->GetCountOrbitEntries() > 1);
        // Encode the actual published components without ABI padding, including signed zero.
        std::vector<int64_t> words{orbit->GetPeriodMaybeZero(), orbit->GetCountOrbitEntries()};
        for (uint32_t i = 0; i < orbit->GetCountOrbitEntries(); ++i) {
            const auto &sample = orbit->GetOrbitData()[i];
            const auto append = [&](const auto &value) {
                words.push_back(value.getExp());
                words.push_back(std::bit_cast<uint32_t>(value.getMantissa()));
            };
            append(sample.x);
            append(sample.y);
        }
        if (trial == 0) {
            first = words;
            std::ofstream raw(file.string() + ".bin", std::ios::binary);
            raw.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(int64_t));
            raw.close();
            ASSERT_TRUE(raw.good());
        }
        ASSERT_TRUE(first == words);
        timings << view << ' ' << limit << ' ' << bits << ' '
                << FractalShark::RefOrbitBackendPolicy::IsGpu(automatic) << ' ' << trial << ' '
                << words[0] << ' ' << words[1] << ' '
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count() << '\n';
    }
    timings.close();
    ASSERT_TRUE(timings.good());
}
} // namespace

TEST(CudaReference_PublishedPrefixes)
{
    for (unsigned view : {5u, 14u, 25u, 28u, 30u, 32u, 33u, 34u})
        MeasurePublishedOrbit(view, 1024);
    for (unsigned view : {32u, 33u, 34u})
        MeasurePublishedOrbit(view, 8192);
}
TEST(CudaReference_PublishedComplete)
{
    MeasurePublishedOrbit(5, 20'000);
    MeasurePublishedOrbit(30, 700'000);
}

namespace {
// Preserve the real center and vary the dyadic radius to request a given
// width. A precision override would silently disable dynamic Karatsuba.
PointZoomBBConverter
OrbitZoom(const PointZoomBBConverter &center, unsigned limbs)
{
    const uint64_t bits = 32ULL * limbs;
    const auto workingBits = std::max<uint64_t>(
        bits, std::max(center.GetPtX().precisionInBits(), center.GetPtY().precisionInBits()));
    MPIRPrecision precision(workingBits + 256);
    HighPrecision radius{1};
    mpf_div_2exp(radius.backend(), radius.backend(), bits);
    const auto bounds = [&] {
        return PointZoomBBConverter(
            -radius, -radius, radius, radius, PointZoomBBConverter::TestMode::Enabled);
    };
    const auto measured = Fractal::GetPrecision(bounds(), false);
    if (measured > bits)
        mpf_mul_2exp(radius.backend(), radius.backend(), measured - bits);
    else if (measured < bits)
        mpf_div_2exp(radius.backend(), radius.backend(), bits - measured);
    // HighPrecision arithmetic inherits the left operand's width.
    // A finer radius can disappear when it is added to the original
    // center at that center's old precision. Widen before recentering.
    HighPrecision wideX, wideY;
    mpf_set(wideX.backend(), center.GetPtX().backend());
    mpf_set(wideY.backend(), center.GetPtY().backend());
    auto result = bounds().Recentered(wideX, wideY);
    ASSERT_EQ(Fractal::GetPrecision(result, false), bits);
    return result;
}

constexpr const char *OrbitTimingHeader =
    "view requested trial rank backend auto bits entries period changed full min reduced "
    "mean failure ns decoded\n";

struct OrbitCandidate {
    RefOrbitCalc::PerturbationAlg Backend;
    const char *Name;
};

std::vector<OrbitCandidate>
CrossoverMethods(uint64_t bits)
{
    std::vector<OrbitCandidate> methods{
        {RefOrbitCalc::PerturbationAlg::STPeriodicity, "st"},
        {RefOrbitCalc::PerturbationAlg::MTPeriodicity3, "mt3"},
        {RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision, "mt9"},
        {RefOrbitCalc::PerturbationAlg::GPU, "ntt"}};
    if (bits <= HpShark::DirectConvolution::MaxActive * 32)
        methods.push_back({RefOrbitCalc::PerturbationAlg::GpuDirect, "direct"});
    return methods;
}

// Long orbits use the CPU path selected on a machine with nine or more
// threads. Neither backend receives an arithmetic or precision override.
std::vector<OrbitCandidate>
SustainedMethods(uint64_t)
{
    return {{RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision, "mt9"},
            {RefOrbitCalc::PerturbationAlg::GPU, "ntt"}};
}

// These MT pipelines prime the first output on the first pass. Give them
// one additional pass to publish the same prefix as the ST and GPU paths.
uint32_t
OrbitPrefixLimit(uint32_t steps, RefOrbitCalc::PerturbationAlg backend)
{
    const bool pipelined =
        backend == RefOrbitCalc::PerturbationAlg::MTPeriodicity3 ||
        backend == RefOrbitCalc::PerturbationAlg::MTPeriodicity9Karatsuba ||
        backend == RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision;
    ASSERT_TRUE(!pipelined || steps < UINT32_MAX);
    return steps + unsigned(pipelined);
}

// Compare the full published prefix on the production backends.
// A new calculator per observation charges thread startup and GPU planning.
void
CompareOrbitBackends(unsigned view,
                     uint32_t limit,
                     std::ofstream &out,
                     const std::filesystem::path &directory,
                     unsigned limbs,
                     std::vector<OrbitCandidate> (*panel)(uint64_t))
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(1080, 1080, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    if (limbs != 0) {
        // Auto adds reuse padding in its intermediate band. Every timed
        // calculator here operates without cross-orbit reuse. Request
        // that same precision for the camera, leaving dynamic MT9 active.
        fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
        ASSERT_TRUE(fractal.RecenterViewCalc(OrbitZoom(fractal.GetPtz(), limbs)));
        ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), 32ULL * limbs);
    }
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(limit);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)));
    const auto &box = fractal.GetPtz();
    const auto x = (box.GetMinX() + box.GetMaxX()) / HighPrecision{2};
    const auto y = (box.GetMinY() + box.GetMaxY()) / HighPrecision{2};
    auto methods = panel(HighPrecision::defaultPrecisionInBits());
    std::vector<int64_t> oracle, incumbent;
    uint64_t incumbentPeriod{};
    // Trial zero warms all methods. Rotate to balance rank and
    // compare every published value with the panel's first CPU method.
    for (size_t trial = 0; trial <= methods.size(); ++trial) {
        for (size_t rank = 0; rank < methods.size(); ++rank) {
            const auto &entry = methods[(trial + rank) % methods.size()];
            fractal.SetNumIterations<uint32_t>(OrbitPrefixLimit(limit, entry.Backend));
            RefOrbitCalc calculator(fractal, UINT64_MAX);
            const auto automatic = calculator.GetPerturbationAlg();
            // Resolve Auto on the original request before adjusting for
            // the CPU pipeline's priming pass. Keep the actual request
            // on Auto so this arm measures the production dispatcher.
            const bool useAuto = entry.Backend == RefOrbitCalc::PerturbationAlg::Auto;
            const auto backend = useAuto ? automatic : entry.Backend;
            if (useAuto)
                fractal.SetNumIterations<uint32_t>(OrbitPrefixLimit(limit, backend));
            calculator.SetPerturbationAlg(entry.Backend);
            ASSERT_TRUE(calculator.GetPerturbationAlg() == backend);
            calculator.ResetGuess(x, y);
            const auto start = std::chrono::steady_clock::now();
            const auto *orbit =
                calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                 HDRFloat<float>,
                                                                 float,
                                                                 PerturbExtras::Disable,
                                                                 RefOrbitCalc::Extras::None>(box);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            ASSERT_TRUE(orbit && orbit->GetCountOrbitEntries() > 1);
            std::vector<int64_t> words;
            const auto append = [&](const auto &v) {
                words.push_back(v.getExp());
                words.push_back(std::bit_cast<uint32_t>(v.getMantissa()));
            };
            for (uint32_t i = 0; i < orbit->GetCountOrbitEntries(); ++i) {
                const auto &sample = orbit->GetOrbitData()[i];
                append(sample.x);
                append(sample.y);
            }
            if (trial == 0) {
                std::ofstream raw(directory / (std::to_string(view) + "-" + std::to_string(limit) + "-" +
                                               (limbs ? std::to_string(limbs) + "-" : std::string{}) +
                                               entry.Name + ".bin"),
                                  std::ios::binary);
                raw.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(int64_t));
                raw.close();
                ASSERT_TRUE(raw.good());
            }
            if (oracle.empty())
                oracle = words;
            if (FractalShark::RefOrbitBackendPolicy::IsGpu(backend)) {
                if (incumbent.empty()) {
                    ASSERT_TRUE(backend == RefOrbitCalc::PerturbationAlg::GPU);
                    incumbent = words;
                    incumbentPeriod = orbit->GetPeriodMaybeZero();
                }
                ASSERT_TRUE(words == incumbent);
                ASSERT_EQ(incumbentPeriod, orbit->GetPeriodMaybeZero());
            }
            if (FractalShark::RefOrbitBackendPolicy::IsGpu(backend) || useAuto) {
                RefOrbitDetails details;
                calculator.GetSomeDetails(details);
                ASSERT_EQ(details.Generation, orbit->GetGenerationNumber());
                ASSERT_TRUE(
                    FractalShark::RefOrbitBackendPolicy::MatchesProducer(backend, details.Generator));
                ASSERT_FALSE(details.Cached);
            }
            size_t different = 0;
            size_t decoded = 0;
            const auto reduced = [](const std::vector<int64_t> &components, size_t i) {
                HDRFloat<float> value{int32_t(components[i]),
                                      std::bit_cast<float>(uint32_t(components[i + 1]))};
                HdrReduce(value);
                return std::pair{value.getExp(), std::bit_cast<uint32_t>(value.getMantissa())};
            };
            for (size_t i = 0; i < std::min(oracle.size(), words.size()); i += 4) {
                different += !std::equal(words.begin() + i, words.begin() + i + 4, oracle.begin() + i);
                decoded += reduced(oracle, i) != reduced(words, i) ||
                           reduced(oracle, i + 2) != reduced(words, i + 2);
            }
            if (backend == RefOrbitCalc::PerturbationAlg::STPeriodicity)
                ASSERT_TRUE(oracle == words);
            if (limbs) {
                ASSERT_EQ(orbit->GetCountOrbitEntries(), limit + 1);
                ASSERT_EQ(decoded, 0u);
            }
            const auto stats = calculator.GetLastDynamicPrecisionStats();
            out << view << ' ' << limit << ' ' << trial << ' ' << rank << ' ' << entry.Name << ' '
                << static_cast<int>(automatic) << ' ' << HighPrecision::defaultPrecisionInBits() << ' '
                << orbit->GetCountOrbitEntries() << ' ' << orbit->GetPeriodMaybeZero() << ' '
                << different << ' ' << (stats ? stats->FullBits : 0) << ' '
                << (stats ? stats->MinimumBits : 0) << ' ' << (stats ? stats->ReducedSteps : 0) << ' '
                << (stats ? stats->MeanBits : 0) << ' ' << (stats ? static_cast<int>(stats->Failure) : 0)
                << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << ' '
                << decoded << '\n';
            out.flush();
            ASSERT_TRUE(out.good());
        }
    }
}
} // namespace

namespace {
// Both paired LA builders consume a binary64 reference before converting
// to two floats. Retain the old toward-zero and 64-bit window projections
// as negative controls. The reference for every backend is now the exact
// nearest-even projection, including sticky bits beyond a tied window.
struct PublicationQuote {
    HDRFloat<double> Truncated;
    HDRFloat<double> Nearest;
    HDRFloat<double> Window;
};

bool
SameSample(const HDRFloat<double> &a, const HDRFloat<double> &b)
{
    return a.getExp() == b.getExp() && a.getMantissa() == b.getMantissa();
}

PublicationQuote
QuoteSample(const HighPrecision &value, HighPrecision &residual, HighPrecision &work)
{
    double mantissa{};
    long exponent{};
    value.frexp(mantissa, exponent);
    if (mantissa == 0)
        return {};
    mpf_abs(residual.backend(), value.backend());
    if (exponent > 0)
        mpf_div_2exp(residual.backend(), residual.backend(), exponent);
    else
        mpf_mul_2exp(residual.backend(), residual.backend(), -exponent);
    // In [1/2,1) the spacing between binary64 values is 2^-53.
    // Extract the exact fractional ulp with MPIR before examining a tie.
    constexpr int precision = std::numeric_limits<double>::digits;
    constexpr int extra = 64 - precision;
    mpf_set_d(work.backend(), std::abs(mantissa));
    mpf_sub(residual.backend(), residual.backend(), work.backend());
    mpf_mul_2exp(residual.backend(), residual.backend(), precision);
    ASSERT_TRUE(mpf_sgn(residual.backend()) >= 0 && mpf_cmp_ui(residual.backend(), 1) < 0);
    const auto half = mpf_cmp_d(residual.backend(), 0.5);
    const bool odd = (std::bit_cast<uint64_t>(mantissa) & 1u) != 0;
    const bool nearest = half > 0 || (half == 0 && odd);
    const bool window =
        (half >= 0 && odd) || mpf_cmp_d(residual.backend(), 0.5 + std::ldexp(1.0, -extra)) >= 0;
    const auto outward = std::nextafter(mantissa, std::copysign(1.0, mantissa));
    HDRFloat<double> down{int32_t(exponent), mantissa};
    HDRFloat<double> up{int32_t(exponent), outward};
    HdrReduce(down);
    HdrReduce(up);
    return {down, nearest ? up : down, window ? up : down};
}

std::vector<PublicationQuote>
QuoteOrbit(const HighPrecision &cx, const HighPrecision &cy, uint32_t count, uint64_t bits)
{
    MPIRPrecision precision{bits};
    HighPrecision x{0}, y{0}, xx{0}, yy{0}, residual{0}, work{0};
    std::vector<PublicationQuote> expected;
    expected.reserve(2 * size_t(count));
    for (uint32_t i = 0; i < count; ++i) {
        expected.push_back(QuoteSample(x, residual, work));
        expected.push_back(QuoteSample(y, residual, work));
        mpf_mul(xx.backend(), x.backend(), x.backend());
        mpf_mul(yy.backend(), y.backend(), y.backend());
        mpf_mul(y.backend(), x.backend(), y.backend());
        mpf_mul_2exp(y.backend(), y.backend(), 1);
        mpf_add(y.backend(), y.backend(), cy.backend());
        mpf_sub(x.backend(), xx.backend(), yy.backend());
        mpf_add(x.backend(), x.backend(), cx.backend());
    }
    return expected;
}

// The same viewport and table code are used for all five paths. Two
// independent MPIR widths check whether a changed pixel buffer originated
// in projection to double or an earlier divergence of the orbit itself.
void
CheckPairPublication(unsigned view,
                     uint32_t fullCount,
                     unsigned limbs,
                     const std::filesystem::path &directory)
{
    MPIRPrecision restore{HighPrecision::defaultPrecisionInBits()};
    const bool full = !directory.empty();
    if (full)
        std::filesystem::create_directories(directory);
    RenderDirectory scratch;
    constexpr uint32_t prefix = 2048;
    std::vector<PublicationQuote> anchor;
    std::vector<uint64_t> cpuFrame;
    std::vector<uint64_t> gpuFrame;
    const auto check = [&](RefOrbitCalc::PerturbationAlg backend, const std::string &name) {
        Fractal camera(LAStudy::Width, LAStudy::Height, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
        camera.GetRenderPool()->Drain();
        camera.SetResultsAutosave(AddPointOptions::DontSave);
        camera.View(view, false);
        camera.SetIterType(IterTypeEnum::Bits32);
        camera.ResetDimensions(LAStudy::Width, LAStudy::Height, 1);
        camera.SetPerturbationAlg(backend);
        ASSERT_TRUE(camera.SetRenderAlgorithm(
            GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3)));
        if (limbs) {
            // Exercise the MT9/Direct boundary by changing the radius.
            // A precision override disables the dynamic CPU path.
            ASSERT_TRUE(camera.RecenterViewCalc(OrbitZoom(camera.GetPtz(), limbs)));
            // Auto uses the unpadded estimate. MPIR rounds the working
            // precision up to a host limb, even if the request was one
            // 32-bit word below the dispatch boundary.
            const uint64_t estimatedBits = 32ULL * limbs;
            ASSERT_EQ(Fractal::GetPrecision(camera.GetPtz(), false), estimatedBits);
            const auto workingBits = (estimatedBits + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS * GMP_NUMB_BITS;
            ASSERT_EQ(HighPrecision::defaultPrecisionInBits(), workingBits);
            if (backend == RefOrbitCalc::PerturbationAlg::Auto) {
                const auto expected =
                    FractalShark::Platform::LogicalProcessorCount() >= 9 && limbs < 448
                        ? RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision
                        : RefOrbitCalc::PerturbationAlg::GpuDirect;
                ASSERT_TRUE(camera.GetPerturbationAlg() == expected);
            }
        }
        if (!full)
            camera.SetNumIterations<uint32_t>(OrbitPrefixLimit(prefix, camera.GetPerturbationAlg()));
        const auto &box = camera.GetPtz();
        const auto cx = (box.GetMinX() + box.GetMaxX()) / HighPrecision{2};
        const auto cy = (box.GetMinY() + box.GetMaxY()) / HighPrecision{2};
        RefOrbitCalc calculator(camera, UINT64_MAX);
        calculator.SetPerturbationAlg(backend);
        calculator.ResetGuess(cx, cy);
        const auto *orbit =
            calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                             HDRFloat<double>,
                                                             double,
                                                             PerturbExtras::Disable,
                                                             RefOrbitCalc::Extras::None>(box);
        ASSERT_TRUE(orbit && orbit->GetCountOrbitEntries() > 1);
        const auto count = orbit->GetCountOrbitEntries();
        ASSERT_EQ(count, full ? fullCount : prefix + 1);
        const auto bits = HighPrecision::defaultPrecisionInBits();
        if (anchor.empty()) {
            anchor = QuoteOrbit(cx, cy, count, bits + 512);
            const auto other = QuoteOrbit(cx, cy, count, bits + 256);
            for (size_t i = 0; i < anchor.size(); ++i) {
                ASSERT_TRUE(SameSample(anchor[i].Truncated, other[i].Truncated));
                ASSERT_TRUE(SameSample(anchor[i].Nearest, other[i].Nearest));
                ASSERT_TRUE(SameSample(anchor[i].Window, other[i].Window));
            }
        }
        ASSERT_EQ(size_t(count) * 2, anchor.size());
        const bool gpu = FractalShark::RefOrbitBackendPolicy::IsGpu(calculator.GetPerturbationAlg());
        size_t nearest = 0, truncated = 0, window = 0, mismatches = 0;
        // Compare stored exponents too. A second reduction here would hide
        // equal values whose different encodings can change LA alignment.
        const auto observe = [&](const HDRFloat<double> &value, size_t index) {
            const auto &expected = anchor[index];
            nearest += SameSample(value, expected.Nearest);
            truncated += SameSample(value, expected.Truncated);
            window += SameSample(value, expected.Window);
            if (!SameSample(value, expected.Nearest)) {
                if (mismatches == 0)
                    FractalShark::Log::LogLine(__FILE__, __LINE__)
                        << "First publication difference " << name << " view=" << view
                        << " component=" << index << " exponent=" << value.getExp()
                        << " expected=" << expected.Nearest.getExp()
                        << " mantissa=" << std::bit_cast<uint64_t>(value.getMantissa())
                        << " target=" << std::bit_cast<uint64_t>(expected.Nearest.getMantissa());
                ++mismatches;
            }
        };
        for (uint32_t i = 0; i < count; ++i) {
            const auto &sample = orbit->GetOrbitData()[i];
            observe(sample.x, 2 * size_t(i));
            observe(sample.y, 2 * size_t(i) + 1);
        }
        FractalShark::Log::LogLine(__FILE__, __LINE__)
            << "Pair publication " << name << " view=" << view << " bits=" << bits
            << " components=" << anchor.size() << " nearest=" << nearest << " truncated=" << truncated
            << " window=" << window << " mismatches=" << mismatches;
        ASSERT_EQ(mismatches, size_t{0});
        if (!full)
            return;
        ASSERT_TRUE(nearest > truncated && nearest > window);
        camera.GetRenderPool()->Drain();
        camera.ForceRecalc();
        camera.CalcFractal(true);
        auto pixels = ReadNativePixels(camera);
        ASSERT_EQ(pixels.size(), size_t(LAStudy::Width) * LAStudy::Height);
        auto &expected = gpu ? gpuFrame : cpuFrame;
        if (expected.empty()) {
            expected = std::move(pixels);
            std::ofstream raw(directory / (name + "-v3.bin"), std::ios::binary);
            raw.write(reinterpret_cast<const char *>(expected.data()),
                      expected.size() * sizeof(uint64_t));
            raw.close();
            ASSERT_TRUE(raw.good());
        } else {
            ASSERT_TRUE(expected == pixels);
        }
    };
    check(RefOrbitCalc::PerturbationAlg::STPeriodicity, "st");
    check(RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision, "mt9");
    check(RefOrbitCalc::PerturbationAlg::GpuDirect, "direct");
    check(RefOrbitCalc::PerturbationAlg::GPU, "ntt");
    check(RefOrbitCalc::PerturbationAlg::Auto, "auto");
    if (full)
        ASSERT_TRUE(cpuFrame == gpuFrame);
}
} // namespace

TEST(CudaReference_PairPublication)
{
    // Resolve paths before either render fixture changes the working directory.
    // Retain the View 14 filenames consumed by the Lean replay. The shorter
    // return uses a separate directory and the same arithmetic checks.
    const auto &options = TestFramework::CurrentOptions();
    std::filesystem::path directory;
    if (options.ExportCpuProofTraces || BenchmarkRequested("FS_ORBIT_CROSSOVER")) {
        ASSERT_FALSE(options.OutputDirectory.empty());
        directory = std::filesystem::absolute(options.OutputDirectory);
    }
    // Counts include z_0 and the final published component pair. An early
    // stop common to all five producers must not silently shorten the oracle.
    CheckPairPublication(5, 16'046, 0, directory.empty() ? directory : directory / "view-5");
    CheckPairPublication(14, 116'695, 0, directory);
    // Validate both sides at double publication precision, including
    // both host and device generators and the actual Auto choice.
    CheckPairPublication(11, 0, 384, {});
    CheckPairPublication(14, 0, 447, {});
    CheckPairPublication(14, 0, 448, {});
}

TEST(CudaReference_ArithmeticRouting)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(1080, 1080, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(14, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)));
    const auto center = fractal.GetPtz();
    // Reuse one calculator across explicit selections to catch a stale
    // orbit masking a requested engine change.
    const auto check = [&](unsigned limbs, uint32_t limit, bool expectDirect) {
        ASSERT_TRUE(fractal.RecenterViewCalc(OrbitZoom(center, limbs)));
        fractal.SetNumIterations<uint32_t>(limit);
        const auto &box = fractal.GetPtz();
        RefOrbitCalc calculator(fractal, UINT64_MAX);
        calculator.ResetGuess((box.GetMinX() + box.GetMaxX()) / HighPrecision{2},
                              (box.GetMinY() + box.GetMaxY()) / HighPrecision{2});
        const auto run = [&](RefOrbitCalc::PerturbationAlg backend) {
            calculator.SetPerturbationAlg(backend);
            ASSERT_TRUE(calculator.GetRequestedPerturbationAlg() == backend);
            const auto automatic = expectDirect ? RefOrbitCalc::PerturbationAlg::GpuDirect
                                                : RefOrbitCalc::PerturbationAlg::GPU;
            const auto expected = backend == RefOrbitCalc::PerturbationAlg::Auto ? automatic : backend;
            ASSERT_TRUE(calculator.GetPerturbationAlg() == expected);
            const auto *orbit =
                calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                 HDRFloat<float>,
                                                                 float,
                                                                 PerturbExtras::Disable,
                                                                 RefOrbitCalc::Extras::None>(box);
            ASSERT_TRUE(orbit != nullptr);
            ASSERT_EQ(orbit->GetCountOrbitEntries(), limit + 1);
            RefOrbitDetails details;
            calculator.GetSomeDetails(details);
            ASSERT_EQ(details.Generation, orbit->GetGenerationNumber());
            ASSERT_TRUE(
                FractalShark::RefOrbitBackendPolicy::MatchesProducer(expected, details.Generator));
            ASSERT_TRUE(details.Generator == orbit->GetReferencePrecisionKey().Generator);
            ASSERT_EQ(details.ActiveLimbs, limbs);
            ASSERT_TRUE(details.StorageLimbs >= limbs && !details.Cached && !details.Imported);
            ASSERT_EQ(details.WorkingBits, uint64_t{32} * limbs);
            std::vector<uint32_t> words;
            for (uint32_t i = 0; i < orbit->GetCountOrbitEntries(); ++i) {
                const auto &point = orbit->GetOrbitData()[i];
                words.push_back(uint32_t(point.x.getExp()));
                words.push_back(std::bit_cast<uint32_t>(point.x.getMantissa()));
                words.push_back(uint32_t(point.y.getExp()));
                words.push_back(std::bit_cast<uint32_t>(point.y.getMantissa()));
            }
            return words;
        };
        const auto automatic = run(RefOrbitCalc::PerturbationAlg::Auto);
        ASSERT_TRUE(automatic == run(RefOrbitCalc::PerturbationAlg::GPU));
        ASSERT_TRUE(automatic == run(RefOrbitCalc::PerturbationAlg::GpuDirect));
        if (limbs == 448)
            ASSERT_TRUE(automatic == run(RefOrbitCalc::PerturbationAlg::Auto));
    };
    check(448, 257, true);
    check(2240, 2049, true);
    check(3072, 1024, true);
    check(3072, 2048, true);
    check(2560, 4096, true);
    // The two adjacent budgets straddle the strict cold-start cutoff.
    check(4096, 1346, true);
    check(4096, 1347, false);
    check(4096, 2048, false);
}

TEST(CudaReference_CpuCrossover)
{
    if (!BenchmarkRequested("FS_ORBIT_CROSSOVER"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-backends.txt");
    ASSERT_TRUE(out.good());
    out << OrbitTimingHeader;
    if (BenchmarkRequested("FS_COLUMN_DEEP_RETURN")) {
        // Large exponent differences between C and z² at repeated near returns.
        CompareOrbitBackends(14, 125'000, out, dir, 0, CrossoverMethods);
        return;
    }
    for (unsigned view : {5u, 11u, 12u, 13u, 14u, 21u, 29u, 30u})
        CompareOrbitBackends(view, 1024, out, dir, 0, CrossoverMethods);
    CompareOrbitBackends(5, 20'000, out, dir, 0, CrossoverMethods);
    if (BenchmarkRequested("FS_COLUMN_LONG")) {
        for (unsigned view : {13u, 14u, 21u})
            CompareOrbitBackends(view, 8192, out, dir, 0, CrossoverMethods);
        CompareOrbitBackends(14, 125'000, out, dir, 0, CrossoverMethods);
    }
}

TEST(CudaReference_Sustained)
{
    if (!BenchmarkRequested("FS_ORBIT_BENCH"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-sustained.txt");
    ASSERT_TRUE(out.good());
    out << OrbitTimingHeader;
    // Fixed prefixes exercise the transform buckets above the direct
    // crossover. The last pair follows the natural orbit to its return.
    for (unsigned limbs : {3072u, 4096u, 8192u})
        CompareOrbitBackends(14, 32'768, out, dir, limbs, SustainedMethods);
    CompareOrbitBackends(30, 700'000, out, dir, 0, SustainedMethods);
}

TEST(CudaReference_LiveProgress)
{
    // Exercise each engine once with and without the observer in correctness
    // runs. Only the optional repeated study writes benchmark samples.
    const bool benchmark = BenchmarkRequested("FS_COLUMN_STUDY");
    std::ofstream out;
    if (benchmark) {
        const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
        std::filesystem::create_directories(dir);
        out.open(dir / "orbit-progress.txt");
        ASSERT_TRUE(out.good());
        out << "limbs trial rank enabled steps entries updates last ns\n";
    }
    RenderDirectory scratch;
    // Keep the same nonterminal center and vary only the width and observer.
    // A partial last chunk also exercises terminal publication. Trial zero
    // warms both paths. Copy exactly one queued histogram per notification;
    // colorization belongs to presentation and is outside this measurement.
    constexpr uint32_t steps = 65'529;
    const unsigned repetitions = benchmark ? 6 : 0;
    for (unsigned limbs : {2240u, 3072u}) {
        MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
        Fractal fractal(3840, 2160, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
        fractal.GetRenderPool()->Drain();
        fractal.SetResultsAutosave(AddPointOptions::DontSave);
        fractal.View(14, false);
        fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
        ASSERT_TRUE(fractal.RecenterViewCalc(OrbitZoom(fractal.GetPtz(), limbs)));
        fractal.SetIterType(IterTypeEnum::Bits32);
        fractal.SetNumIterations<uint32_t>(steps);
        ASSERT_TRUE(fractal.SetRenderAlgorithm(
            GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)));
        const auto &box = fractal.GetPtz();
        const auto x = (box.GetMinX() + box.GetMaxX()) / HighPrecision{2};
        const auto y = (box.GetMinY() + box.GetMaxY()) / HighPrecision{2};
        const auto expected = limbs == 2240 ? RefOrbitCalc::PerturbationAlg::GpuDirect
                                            : RefOrbitCalc::PerturbationAlg::GPU;
        std::vector<int64_t> baseline;
        for (unsigned trial = 0; trial <= repetitions; ++trial) {
            for (unsigned rank = 0; rank != 2; ++rank) {
                const bool enabled = (rank + trial) % 2 != 0;
                RefOrbitCalc calculator(fractal, UINT64_MAX);
                ASSERT_TRUE(calculator.GetPerturbationAlg() == expected);
                calculator.ResetGuess(x, y);
                std::optional<FractalShark::OrbitDensity> latest;
                uint64_t completed = 0, updates = 0;
                std::optional<FractalShark::OrbitProgressBackend> reported;
                FractalShark::OrbitProgressSink sink{
                    3840,
                    2160,
                    [] { return true; },
                    [&](const FractalShark::OrbitProgressInfo &info,
                        const FractalShark::OrbitDensity &density) {
                        ASSERT_TRUE(info.Completed > completed && info.Completed <= steps);
                        ASSERT_EQ(info.Limit, uint64_t{steps});
                        ASSERT_EQ(info.ActiveLimbs, limbs);
                        ASSERT_EQ(info.Width, size_t{3840});
                        ASSERT_EQ(info.Height, size_t{2160});
                        ASSERT_EQ(info.Activity.Latest, updates % FractalShark::OrbitActivity::Slots);
                        ASSERT_TRUE(!reported || *reported == info.Backend);
                        reported = info.Backend;
                        completed = info.Completed;
                        ++updates;
                        latest.emplace(density);
                    }};
                RefOrbitCalc::ProgressScope observer(calculator, enabled ? &sink : nullptr);
                const auto start = std::chrono::steady_clock::now();
                const auto *orbit =
                    calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                     HDRFloat<float>,
                                                                     float,
                                                                     PerturbExtras::Disable,
                                                                     RefOrbitCalc::Extras::None>(box);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                ASSERT_TRUE(orbit);
                const auto producer = orbit->GetReferencePrecisionKey().Generator;
                ASSERT_TRUE(FractalShark::RefOrbitBackendPolicy::MatchesProducer(expected, producer));
                ASSERT_TRUE(!reported ||
                            *reported == FractalShark::RefOrbitBackendPolicy::ProgressBackend(producer));
                ASSERT_EQ(orbit->GetCountOrbitEntries(), steps + 1);
                ASSERT_EQ(orbit->GetPeriodMaybeZero(), 0u);
                // An orbit that finishes before the initial display delay
                // legitimately produces no previews even with an observer.
                ASSERT_TRUE(enabled || !latest);
                if (enabled && elapsed >= FractalShark::OrbitProgress::Delay +
                                              FractalShark::OrbitProgress::Interval)
                    ASSERT_TRUE(latest.has_value());
                if (latest) {
                    // A fast run can end between its first and second update.
                    ASSERT_TRUE(updates > 0 &&
                                elapsed >= FractalShark::OrbitProgress::Delay +
                                               FractalShark::OrbitProgress::Interval * (updates - 1));
                    // Reproject the published prefix independently using
                    // the manual reference orbit viewport, including the initial z0.
                    FractalShark::ReferenceOrbitView image{1, sink.Width, sink.Height};
                    image.Resize(sink.Width, sink.Height);
                    const auto &view = image.View;
                    FractalShark::OrbitDensity full(sink.Width,
                                                    sink.Height,
                                                    double(view.GetMinX()),
                                                    double(view.GetMaxY()),
                                                    double(view.GetMaxX() - view.GetMinX()),
                                                    double(view.GetMaxY() - view.GetMinY()));
                    for (uint64_t i = 0; i <= completed; ++i)
                        full.AddSample(orbit->GetOrbitData()[i]);
                    ASSERT_TRUE(latest->SameCounts(full));
                }
                // Compare every exported word, including the final partial chunk.
                std::vector<int64_t> words;
                words.reserve(4 * (steps + 1));
                for (uint32_t i = 0; i <= steps; ++i) {
                    const auto &point = orbit->GetOrbitData()[i];
                    words.push_back(point.x.getExp());
                    words.push_back(std::bit_cast<uint32_t>(point.x.getMantissa()));
                    words.push_back(point.y.getExp());
                    words.push_back(std::bit_cast<uint32_t>(point.y.getMantissa()));
                }
                if (baseline.empty())
                    baseline = std::move(words);
                else
                    ASSERT_TRUE(baseline == words);
                if (!benchmark)
                    continue;
                out << limbs << ' ' << trial << ' ' << rank << ' ' << enabled << ' ' << steps << ' '
                    << orbit->GetCountOrbitEntries() << ' ' << updates << ' ' << completed << ' '
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
                out.flush();
                ASSERT_TRUE(out.good());
            }
        }
    }
}

TEST(CudaReference_ColumnTransition)
{
    // Compare the real producers across the Auto transition. Include budgets
    // close to the last Direct step at several widths and both controls.
    if (!BenchmarkRequested("FS_COLUMN_STUDY"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-backends.txt");
    ASSERT_TRUE(out.good());
    out << OrbitTimingHeader;
    for (const auto &[limbs, steps] : {std::pair{2240u, 4096u},
                                       {2560u, 4096u},
                                       {3072u, 2048u},
                                       {4096u, 1024u},
                                       {4096u, 2048u},
                                       {2432u, 13'020u},
                                       {2560u, 7812u},
                                       {3072u, 3004u},
                                       {4096u, 1346u}})
        CompareOrbitBackends(14, steps, out, dir, limbs, CrossoverMethods);
}

TEST(CudaReference_ColumnZoomSweep)
{
    if (!BenchmarkRequested("FS_COLUMN_ZOOM"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-backends.txt");
    ASSERT_TRUE(out.good());
    out << OrbitTimingHeader;
    // Hold the orbit prefix fixed to separate the CPU crossover from
    // changes in escape time. Cover both sides of the CUDA bucket edges.
    for (unsigned limbs : {128, 160, 192, 224, 256, 272, 288, 304, 320, 336, 352, 368, 384,
                           400, 416, 432, 448, 464, 480, 512, 528, 544, 576, 640, 704})
        CompareOrbitBackends(14, 4096, out, dir, limbs, CrossoverMethods);

    // Check the host/device transition on longer orbits. Dynamic MT9
    // can save different numbers of bits with each center and prefix.
    // Keep the actual Auto arm in each of the six cyclic permutations.
    std::ofstream routing(dir / "orbit-routing.txt");
    ASSERT_TRUE(routing.good());
    routing << OrbitTimingHeader;
    const auto withAuto = [](uint64_t bits) {
        auto methods = CrossoverMethods(bits);
        methods.push_back({RefOrbitCalc::PerturbationAlg::Auto, "auto"});
        return methods;
    };
    for (unsigned view : {11u, 14u})
        for (unsigned limbs : {384u, 416u, 448u, 480u, 512u})
            CompareOrbitBackends(view, 16'384, routing, dir, limbs, withAuto);
}

// Check the sustained rate separately from the setup-dominated transition
// panel. Rotate the CPU reference and both GPU producers on identical inputs.
// The second center is an independent check of the inferred crossover.
TEST(CudaReference_ColumnSteady)
{
    if (!BenchmarkRequested("FS_COLUMN_STUDY"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-steady.txt");
    ASSERT_TRUE(out.good());
    out << OrbitTimingHeader;
    CompareOrbitBackends(5, 20'000, out, dir, 0, CrossoverMethods);
    for (unsigned limbs : {352u, 384u, 416u})
        CompareOrbitBackends(14, 16'384, out, dir, limbs, CrossoverMethods);

    const auto wide = [](uint64_t bits) {
        auto methods = SustainedMethods(bits);
        methods.push_back({RefOrbitCalc::PerturbationAlg::GpuDirect, "direct"});
        return methods;
    };
    constexpr uint32_t prefix = 32'768;
    for (unsigned limbs : {2240u, 2432u, 2560u, 2816u, 3072u, 4096u})
        CompareOrbitBackends(14, prefix, out, dir, limbs, wide);
    for (unsigned limbs : {2432u, 2560u, 2816u})
        CompareOrbitBackends(11, prefix, out, dir, limbs, wide);
}

namespace {
template <auto Study>
void
OrbitStudyCase(std::ofstream &out,
               unsigned view,
               unsigned active,
               uint64_t limit,
               unsigned repeats,
               uint64_t period)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    constexpr unsigned side = 1080;
    Fractal fractal(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(static_cast<uint32_t>(limit));
    const auto &box = fractal.GetPtz();
    const auto x = (box.GetMinX() + box.GetMaxX()) / HighPrecision{2};
    const auto y = (box.GetMinY() + box.GetMaxY()) / HighPrecision{2};
    const auto radius = HDRFloat<float>{box.GetMaxY() - box.GetMinY()} / HDRFloat<float>{2.0f};
    const auto limbs = active == 0 ? (HighPrecision::defaultPrecisionInBits() + 31) / 32 : active;
    ASSERT_TRUE(limbs <= UINT32_MAX);
    Study({view, static_cast<unsigned>(limbs), limit, repeats, period, x.backend(), y.backend(), radius},
          out);
}

void
PackingPanel(bool complete)
{
    if (!BenchmarkRequested("FS_PACKING_STUDY"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / (complete ? "packing-full.txt" : "packing-edges.txt"));
    ASSERT_TRUE(out.good());
    out << "view storage active limit trial eligibleBits setupNs executionNs completed status wideEnds "
           "probes\n";
    constexpr unsigned repeats = 3;
    if (complete) {
        // Complete trajectories cover a single-row center, the distributed
        // matrix sizes, and the native View 30 precision.
        for (unsigned active :
             {600u, 705u, 750u, 798u, 800u, 900u, 1500u, 5400u, 6200u, 10000u, 11892u, 12500u, 14000u})
            OrbitStudyCase<ReferencePackingStudy::Run>(out, 5, active, 20000, repeats, 16045);
        OrbitStudyCase<ReferencePackingStudy::Run>(out, 30, 0, 700000, repeats, 669772);
    } else {
        // Exercise all five signed storage sizes. The centered lift
        // reserves a slot for the terminal, even at zero alignment gap.
        constexpr unsigned centeredCapacity = 16383;
        for (unsigned storage = 1024; storage <= 16384; storage *= 2) {
            const auto newEdge = 25u * (std::min(storage, centeredCapacity) - 1u) / 32u;
            for (unsigned active : {storage / 2u + 1u, newEdge - 1u, newEdge, newEdge + 1u, storage})
                OrbitStudyCase<ReferencePackingStudy::Run>(out, 5, active, 1061, repeats, 0);
        }
        OrbitStudyCase<ReferencePackingStudy::Run>(out, 30, 0, 8192, repeats, 0);
    }
}
} // namespace

TEST(CudaReference_PackingPanel) { PackingPanel(false); }
TEST(CudaReference_PackingComplete) { PackingPanel(true); }

TEST(CudaReference_ColumnNewtonComparison)
{
    if (!BenchmarkRequested("FS_COLUMN_STUDY"))
        return;
    const auto &options = TestFramework::CurrentOptions();
    ASSERT_FALSE(options.OutputDirectory.empty());
    const auto dir = std::filesystem::absolute(options.OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-newton.txt");
    ASSERT_TRUE(out.good());
    out << "view newton storage active limit trial method setupNs runNs completed stopped\n";
    // Rotate the two Newton kernels so each runs first three times.
    // Trial zero checks short checkpoints.
    constexpr unsigned repeats = 6;
    for (unsigned view : {14u, 21u, 12u, 13u})
        OrbitStudyCase<HpShark::DirectConvolution::RunNewtonComparison>(out, view, 0, 1024, repeats, 0);
    // Keep the trajectory fixed across the five storage buckets. Two
    // full chunks exercise state reuse without changing the stopping rule.
    for (unsigned active : {129u,
                            256u,
                            384u,
                            512u,
                            768u,
                            1024u,
                            1536u,
                            2048u,
                            2176u,
                            2240u,
                            2560u,
                            2816u,
                            3072u,
                            3328u,
                            3584u,
                            4096u})
        OrbitStudyCase<HpShark::DirectConvolution::RunNewtonComparison>(
            out, 5, active, 2048, repeats, 0);
}

TEST(CudaReference_ColumnCrossover)
{
    if (!BenchmarkRequested("FS_COLUMN_STUDY"))
        return;
    const auto dir = std::filesystem::absolute(TestFramework::CurrentOptions().OutputDirectory);
    std::filesystem::create_directories(dir);
    RenderDirectory scratch;
    std::ofstream out(dir / "orbit-columns.txt");
    ASSERT_TRUE(out.good());
    out << "view newton storage active limit trial method setupNs runNs completed stopped\n";
    // Alternate the two production engines equally in each position.
    constexpr unsigned repeats = 4;
    // Natural inputs on either side of the CPU/GPU Auto boundary first.
    // The fixed-width sweep separates limb cost from orbit conditioning.
    for (unsigned view : {14u, 21u, 12u, 13u})
        OrbitStudyCase<HpShark::DirectConvolution::Run>(out, view, 0, 1024, 6, 0);
    for (unsigned active : {129u,  178u,  256u,  257u,  260u,  384u,  512u,  513u,  600u,  682u,  798u,
                            799u,  800u,  900u,  1024u, 1025u, 1130u, 1280u, 1408u, 1472u, 1536u, 1537u,
                            1568u, 1600u, 1632u, 1664u, 1696u, 1728u, 1792u, 1856u, 1920u, 1984u, 2048u})
        OrbitStudyCase<HpShark::DirectConvolution::Run>(out, 5, active, 1061, repeats, 0);
    // Measure the first full bucket above the direct product's
    // earlier crossover, including both sides of the NTT plan change.
    for (unsigned active : {2049u, 2112u, 2176u, 2240u, 2304u, 2368u, 2432u, 2496u, 2560u,
                            2624u, 2688u, 2752u, 2816u, 2880u, 2944u, 3008u, 3072u, 3136u,
                            3200u, 3264u, 3328u, 3456u, 3584u, 3712u, 3840u, 3968u, 4096u})
        OrbitStudyCase<HpShark::DirectConvolution::Run>(out, 5, active, 1061, repeats, 0);
    OrbitStudyCase<HpShark::DirectConvolution::Run>(out, 5, 129, 20000, repeats, 16045);
}

} // namespace FractalShark::Tests
