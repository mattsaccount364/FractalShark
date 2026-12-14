#include "Crc64.h"
#include "Environment.h"
#include "RenderThreadPool.h"
#include "RenderToPng.h"
#include "TestFramework.h"

#include <filesystem>
#include <string_view>
#include <vector>

namespace {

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

// CUDA render fixtures use Release because the Debug GPU PNG encoder can fail in CUB scan.
const bool registered = [] {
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
