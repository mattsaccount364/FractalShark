#include "ConsoleLog.h"
#include "CpuRenderTrace.h"
#include "Crc64.h"
#include "Environment.h"
#include "Fractal.h"
#include "LAStudy.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "PointZoomBBConverter.h"
#include "ReferencePackingStudy.h"
#include "RenderThreadPool.h"
#include "RenderToPng.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// These selectors only control test duration and workload.
inline bool
BenchmarkRequested(const char *name)
{
#ifdef _WIN32
    size_t length = 0;
    char value[2]{};
    return getenv_s(&length, nullptr, 0, name) == 0 && length == sizeof(value) &&
           getenv_s(&length, value, sizeof(value), name) == 0 && value[0] == '1';
#else
    const char *value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
#endif
}

class RenderDirectory {
    std::filesystem::path m_Previous = std::filesystem::current_path();
    std::filesystem::path m_Directory =
        std::filesystem::temp_directory_path() /
        ("fractalshark-cuda-render-" + std::to_string(Environment::CurrentProcessId()));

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
            // Raw iteration baselines captured before compacting the LA rows.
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
    // The second row samples real parameters 14, 15, 16, and 17 exactly.
    // Its third sample is at equality on the first attempt and escapes on the second.
    Fractal fractal{4, 2, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    RenderRequest request;
    request.Width = 4;
    request.Height = 2;
    request.ViewSource = RenderRequest::ViewSourceKind::BoundingBox;
    request.MinX = HighPrecision{14};
    request.MinY = HighPrecision{-1};
    request.MaxX = HighPrecision{18};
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
    ASSERT_EQ(counts.GetItersArrayValSlow(2, 1), uint64_t{1});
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
                FractalSharkLog::LogLine(__FILE__, __LINE__)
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

NativeFrame
CaptureNativeFrame(Fractal &fractal)
{
    fractal.GetRenderPool()->Drain();
    fractal.ForceRecalc();
    const auto start = std::chrono::steady_clock::now();
    fractal.PrepareReferenceForCurrentView();
    const auto prepared = std::chrono::steady_clock::now();
    fractal.CalcFractal(true);
    const auto done = std::chrono::steady_clock::now();
    ASSERT_FALSE(fractal.GetStopCalculating());
    ASSERT_EQ(fractal.SaveCurrentFractal(L"native.png", true, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(std::filesystem::remove("native.png"));
    const auto nanos = [](auto interval) -> uint64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count();
    };
    NativeFrame result{nanos(prepared - start), nanos(done - prepared), {}};
    const auto &pixels = fractal.GetCurIters();
    const size_t width = fractal.GetRenderWidth();
    const size_t height = fractal.GetRenderHeight();
    result.Counts.reserve(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            result.Counts.push_back(pixels.GetItersArrayValSlow(x, y));
    return result;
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
        const auto automatic = CaptureNativeFrame(fractal);
        std::string summary;
        std::string details;
        fractal.GetRenderDetails(summary, details, false);
        ASSERT_TRUE(
            summary.contains(IsLAv3(expected) ? "LA construction = v3" : "LA construction = none"));
        choose(expected);
        ASSERT_TRUE(CaptureNativeFrame(fractal).Counts == automatic.Counts);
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
        const auto explicitV3 = CaptureNativeFrame(fractal);
        ASSERT_TRUE(std::ranges::min(explicitV3.Counts) != std::ranges::max(explicitV3.Counts));
        choose(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2);
        CaptureNativeFrame(fractal);
        choose(RenderAlgorithmEnum::AUTO);
        ASSERT_TRUE(fractal.GetRenderAlgorithm() == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
        ASSERT_TRUE(CaptureNativeFrame(fractal).Counts == explicitV3.Counts);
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
                    const auto frame = CaptureNativeFrame(fractal);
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
            ASSERT_TRUE(CaptureNativeFrame(fractal).Counts == newPixels);
    };
    pair(RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3);
    pair(RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx64PerturbedLAv3);
    pair(RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2, RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv3);
    timings.close();
    ASSERT_TRUE(timings.good());
}

// CUDA render fixtures use Release because the Debug GPU PNG encoder can fail in CUB scan.
const bool registered = [] {
    TestFramework::RegisterCase("CudaLARender_Auto", CheckAutoRendering, true, "", true);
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
        [] { CheckRender("GpuHDRx32PerturbedLAv3", "38a7d3f19bcfef5b"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_V3Compressed",
        [] { CheckRender("GpuHDRx32PerturbedRCLAv3", "38a7d3f19bcfef5b"); },
        true,
        "",
        true);
    TestFramework::RegisterCase(
        "CudaLARender_Full",
        [] { CheckRender("GpuHDRx32PerturbedLAv2", "38a7d3f19bcfef5b"); },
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
        [] { CheckRender("GpuHDRx32PerturbedRCLAv2", "38a7d3f19bcfef5b"); },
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
std::pair<uint32_t, uint32_t>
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
    unsigned old = limit;
    for (unsigned i = 0; i < limit; ++i) {
        mpf_mul(zi.backend(), zr.backend(), zi.backend());
        mpf_mul_2exp(zi.backend(), zi.backend(), 1);
        mpf_add(zi.backend(), zi.backend(), cy.backend());
        mpf_sub(zr.backend(), xx.backend(), yy.backend());
        mpf_add(zr.backend(), zr.backend(), cx.backend());
        mpf_mul(xx.backend(), zr.backend(), zr.backend());
        mpf_mul(yy.backend(), zi.backend(), zi.backend());
        mpf_add(norm.backend(), xx.backend(), yy.backend());
        if (old == limit && mpf_cmp_ui(norm.backend(), 4) >= 0)
            old = i;
        if (mpf_cmp_ui(norm.backend(), 256) > 0)
            return {old, i};
    }
    return {old, limit};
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
                norm.getMantissa() != 0 && norm.compareToBothPositiveReduced(HDRFloat<double>{256}) > 0;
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

enum class PanelTask { Device, HostEvidence };

template <class M>
void
CapturePanel(
    uint32_t view, uint32_t aa, const std::filesystem::path &directory, uint32_t budget, PanelTask task)
{
    using T = HDRFloat<M>;
    const bool replay = task == PanelTask::HostEvidence || BenchmarkRequested("FS_LA_REPLAY");
    const bool raster = replay || BenchmarkRequested("FS_LA_RASTER");
    const uint32_t width = replay ? 256 : view == 28 ? (raster ? 192 : 768) : (raster ? 128 : 1080);
    const uint32_t height = replay ? 256 : view == 28 ? (raster ? 80 : 320) : (raster ? 128 : 1080);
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
                    direct << x << ' ' << y << ' ' << bits << ' ' << a.first << ' ' << a.second << ' '
                           << b.first << ' ' << b.second << '\n';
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
    // Independent MPIR controls for the 128-square View 5 raster used by
    // StudyPixels --paired. Both grids must agree on the first rejected
    // radius-16 sample. No LA table or GPU configuration participates.
    constexpr unsigned side = 128;
    constexpr unsigned budget = 4'718'592;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(side, side, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(5, false);
    fractal.ResetDimensions(side, side, 1);
    struct Witness {
        unsigned X;
        unsigned Y;
        unsigned Safe;
    };
    for (const auto &sample : {Witness{30, 1, 79996},
                               Witness{75, 18, 82479},
                               Witness{55, 38, 84939},
                               Witness{36, 63, 90668},
                               Witness{108, 73, 81293},
                               Witness{8, 107, 81603},
                               Witness{36, 117, 82637},
                               Witness{99, 127, 79531}}) {
        for (const unsigned bits : {576u, 832u}) {
            const auto count =
                DirectEscapes(fractal.GetPtz(), sample.X, sample.Y, side, side, budget, bits);
            ASSERT_EQ(count.second, sample.Safe);
        }
    }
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
                << (automatic == RefOrbitCalc::PerturbationAlg::GPU) << ' ' << trial << ' ' << words[0]
                << ' ' << words[1] << ' '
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
void
PackingCase(std::ofstream &out,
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
    ReferencePackingStudy::Run(
        {view, static_cast<unsigned>(limbs), limit, repeats, period, x.backend(), y.backend(), radius},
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
    out << "view storage active limit trial bits setupNs executionNs completed status wideEnds probes\n";
    constexpr unsigned pairs = 4;
    if (complete) {
        // Full traversals within the old band, inside the extension and
        // beyond both policies, plus the natural View 30 precision.
        // Cover the single-row center, its support edge, and the next
        // distributed size under exactly the same full-orbit protocol.
        for (unsigned active :
             {600u, 705u, 750u, 798u, 800u, 900u, 1500u, 5400u, 6200u, 10000u, 11892u, 12500u, 14000u})
            PackingCase(out, 5, active, 20000, pairs, 16045);
        PackingCase(out, 30, 0, 700000, pairs, 669772);
    } else {
        // Exercise all five signed storage sizes. The centered lift
        // reserves a slot for the terminal, even at zero alignment gap.
        constexpr unsigned centeredCapacity = 16383;
        for (unsigned storage = 1024; storage <= 16384; storage *= 2) {
            const auto oldEdge = 22u * storage / 32u;
            const auto newEdge = 25u * (std::min(storage, centeredCapacity) - 1u) / 32u;
            for (unsigned active : {storage / 2u + 1u,
                                    oldEdge - 1u,
                                    oldEdge,
                                    oldEdge + 1u,
                                    newEdge - 1u,
                                    newEdge,
                                    newEdge + 1u,
                                    storage})
                PackingCase(out, 5, active, 1061, pairs, 0);
        }
        PackingCase(out, 30, 0, 8192, pairs, 0);
    }
}
} // namespace

TEST(CudaReference_PackingPanel) { PackingPanel(false); }
TEST(CudaReference_PackingComplete) { PackingPanel(true); }
