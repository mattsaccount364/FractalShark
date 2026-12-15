#include "ConsoleLog.h"
#include "Crc64.h"
#include "Environment.h"
#include "Fractal.h"
#include "LAStudy.h"
#include "PerturbationResults.h"
#include "RenderThreadPool.h"
#include "RenderToPng.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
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

// CUDA render fixtures use Release because the Debug GPU PNG encoder can fail in CUB scan.
const bool registered = [] {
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

// Keep the production aspect ratio when constructing the viewport. Reducing
// the frame dimensions before View() changes both the pitch and the samples.
namespace {
template <class M>
void
CapturePanel(uint32_t view, uint32_t aa, const std::filesystem::path &directory, uint32_t budget)
{
    using T = HDRFloat<M>;
    const uint32_t width = view == 28 ? 768 : 1080;
    const uint32_t height = view == 28 ? 320 : 1080;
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
                                     fractal.GetNumIterations<uint32_t>()};
    const auto file = "panel-" + std::to_string(view) + "-" + std::to_string(aa) + "-" +
                      (std::is_floating_point_v<M> ? std::to_string(sizeof(M) * 8) : "2x32") + "-" +
                      std::to_string(budget) + ".txt";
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
    const auto cap = BenchmarkRequested("FS_LA_DEFAULT") ? 0u
                     : BenchmarkRequested("FS_LA_LONG")  ? 16'000'000u
                                                         : 1'000'000u;
    if (BenchmarkRequested("FS_LA_PAIR")) {
        CapturePanel<CudaDblflt<MattDblflt>>(view, aa, directory, cap);
        return;
    }
    CapturePanel<float>(view, aa, directory, cap);
    CapturePanel<double>(view, aa, directory, cap);
}
} // namespace

TEST(CudaLA_Panel5) { CapturePanels(5, 1); }
TEST(CudaLA_Panel14) { CapturePanels(14, 1); }
TEST(CudaLA_Panel14AA) { CapturePanels(14, 4); }
TEST(CudaLA_Panel25) { CapturePanels(25, 1); }
TEST(CudaLA_Panel28) { CapturePanels(28, 1); }
