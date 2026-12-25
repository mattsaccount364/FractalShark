#include "RenderTestCatalog.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FractalShark::Tests {

namespace RenderTests {
namespace {
// Independent direct iteration on the real axis. Use the high-precision
// viewport so the input retains even offsets below binary64 precision at -2.
uint64_t
RealAxisCount(const HighPrecision &c, uint64_t limit)
{
    HighPrecision z{0};
    for (uint64_t count = 0; count < limit; ++count) {
        z = z * z + c;
        if (z * z > HighPrecision{256})
            return count;
    }
    return limit;
}

void
CheckScaledCounts(RenderAlgorithmEnum algorithm, IterTypeEnum bits, const std::string &name)
{
    ScopedDirectory directory{name};
    MPIRPrecision precision(1024);
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Auto);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    unsigned frame = 0;
    const auto check = [&](size_t side, uint64_t limit, bool wholeFrame) {
        fractal.GetRenderPool()->Drain();
        fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        fractal.SetIterType(bits);
        fractal.SetNumIterations<uint64_t>(limit);
        fractal.ForceRecalc();
        fractal.CalcFractal(true);
        ASSERT_FALSE(fractal.GetStopCalculating());
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == algorithm);
        const auto &counts = fractal.GetCurIters();
        if (wholeFrame) {
            // Each sample in these fixtures remains inside through the cap.
            for (size_t y = 0; y < side; ++y)
                for (size_t x = 0; x < side; ++x)
                    ASSERT_EQ(counts.GetItersArrayValSlow(x, y), limit);
        } else {
            const auto &view = fractal.GetPtz();
            const auto pitch = view.GetDeltaX(side, 1);
            for (size_t x = 0; x < side; ++x) {
                const auto c = view.GetMinX() + pitch * HighPrecision{x};
                ASSERT_EQ(counts.GetItersArrayValSlow(x, side / 2), RealAxisCount(c, limit));
            }
        }
        const auto filename = L"scaled-" + std::to_wstring(frame++) + L".png";
        ASSERT_EQ(fractal.SaveCurrentFractal(filename, false, SaveOverwritePolicy::SkipExisting), 0);
        fractal.CleanupThreads(true);
        ASSERT_TRUE(std::filesystem::is_regular_file(filename));
    };
    const auto setView = [&](size_t side, int center, const HighPrecision &radius) {
        fractal.GetRenderPool()->Drain();
        fractal.ResetDimensions(side, side, 1);
        fractal.SetOfflineView(PointZoomBBConverter{HighPrecision{center} - radius,
                                                    -radius,
                                                    HighPrecision{center} + radius,
                                                    radius,
                                                    PointZoomBBConverter::TestMode::Enabled});
    };

    // Includes a stationary reference pixel with identically zero displacement.
    setView(8, 0, HighPrecision{1} / HighPrecision{32});
    check(8, 12, true);
    // With anchor +1 the sample -17 escapes despite |-17| < |-18|.
    // Both signs of 16 pass at equality. The sample 0 rebases to zero.
    setView(40, 1, HighPrecision{20});
    check(40, 2, false);
    // Z[1] = 1 has a zero imaginary part and selects the wide fallback.
    setView(8, 1, HighPrecision{1} / HighPrecision{2});
    check(8, 2, true);
    // View 7 used to lose a square of offsets whose squares round to zero.
    fractal.GetRenderPool()->Drain();
    fractal.View(7, false);
    fractal.ResetDimensions(40, 40, 1);
    check(40, 1, true);

    // At a pitch of 2^-600 the left neighbor of -2 escapes after 302
    // accepted updates. A blanket replacement of tiny offsets by zero fails.
    {
        MPIRPrecision deepPrecision(1024);
        HighPrecision radius{1};
        mpf_div_2exp(radius.backend(), radius.backend(), 599);
        setView(4, -2, radius);
        check(4, 320, false);
    }

    if (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedScaled) {
        // Adjacent fixtures have the same binary32 head. The residual in
        // the squared norm determines which side of the bailout they occupy.
        const auto gap = HighPrecision{1} / HighPrecision{1 << 24};
        for (int sign : {-1, 1}) {
            setView(4, 0, HighPrecision{2} * (HighPrecision{16} + HighPrecision{sign} * gap));
            check(4, 2, false);
        }
    }
}

// Run the numerical checks in Debug too, independently of PNG checksum generation.
const bool scaledRegistered = [] {
    for (const auto algorithm : {RenderAlgorithmEnum::Gpu1x32PerturbedScaled,
                                 RenderAlgorithmEnum::Gpu2x32PerturbedScaled,
                                 RenderAlgorithmEnum::GpuHDRx32PerturbedScaled}) {
        for (const auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
            const auto name = std::string{"RenderCounts_"} +
                              GetRenderAlgorithmTupleEntry(algorithm).AlgorithmStr +
                              (bits == IterTypeEnum::Bits32 ? "_Bits32" : "_Bits64");
            TestFramework::RegisterCase(
                name, [=] { CheckScaledCounts(algorithm, bits, name); }, true, "", false);
        }
    }
    return true;
}();

void
Configure(Fractal &fractal, const RenderCase &test, size_t view)
{
    fractal.GetRenderPool()->Drain();
    fractal.View(view, false);
    fractal.SetIterType(test.Bits);
    if (test.IterationLimit != 0) {
        fractal.SetNumIterations<uint64_t>(test.IterationLimit);
    }
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.SetIterationPrecision(test.Step);
    fractal.SetCompressionErrorExp(Fractal::CompressionError::Low, test.Compression);
    fractal.SetResultsAutosave(test.Storage);
    fractal.GetLAParameters().SetDefaults(test.LA);
    fractal.GetLAParameters().SetThreading(test.Threading);
    fractal.SetPerturbationAlg(test.Reference);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    ASSERT_TRUE(fractal.GetIterType() == test.Bits);
    ASSERT_EQ(fractal.GetGpuAntialiasing(), test.Antialiasing);
    ASSERT_EQ(fractal.GetIterationPrecision(), test.Step);
    ASSERT_EQ(fractal.GetCompressionErrorExp(Fractal::CompressionError::Low), test.Compression);
    if (test.Algorithm.Algorithm != RenderAlgorithmEnum::AUTO) {
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == test.Algorithm.Algorithm);
    } else {
        const auto zoom = fractal.GetZoomFactor();
        const auto expected =
            test.AutoGpu ? (zoom < HighPrecision{1e4}    ? RenderAlgorithmEnum::Gpu1x32
                            : zoom < HighPrecision{1e9}  ? RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO
                            : zoom < HighPrecision{1e34} ? RenderAlgorithmEnum::Gpu1x32PerturbedLAv3
                                                         : RenderAlgorithmEnum::GpuHDRx32PerturbedLAv3)
                         : (zoom < HighPrecision{1e9}    ? RenderAlgorithmEnum::Cpu64
                            : zoom < HighPrecision{1e34} ? RenderAlgorithmEnum::Cpu64PerturbedBLA
                                                         : RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
        ASSERT_TRUE(fractal.GetRenderAlgorithm().Algorithm == expected);
    }
    fractal.ForceRecalc();
}

void
Calculate(Fractal &fractal, const RenderCase &test)
{
    fractal.GetRenderPool()->Drain();
    fractal.CalcFractal(true);
    ASSERT_FALSE(fractal.GetStopCalculating());
    if (test.Algorithm.Algorithm == RenderAlgorithmEnum::AUTO) {
        const auto algorithm = fractal.GetRenderAlgorithm().Algorithm;
        const auto construction = algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR
                                      ? "LA construction = v2"
                                  : IsLAv3(algorithm) ? "LA construction = v3"
                                                      : "LA construction = none";
        std::string summary;
        std::string details;
        fractal.GetRenderDetails(summary, details, false);
        ASSERT_TRUE(summary.contains(construction));
    }
    if (test.Kind == Scenario::Basic && test.View == 0 && test.Antialiasing == 1 &&
        test.Algorithm.Algorithm == RenderAlgorithmEnum::GpuHDRx32) {
        // The HDR direct kernel represents each mantissa with two floats.
        // View 0 spans [-2,2]^2, with device row y stored at height-1-y.
        // For c=i, the exact orbit is i, -1+i, -i, -1+i, ... . Its
        // conjugate is also bounded. A fabricated tail on a zero component
        // can make either one escape. Check counts before palette mapping.
        const auto side = MatrixDimension();
        ASSERT_EQ(side % 4, 0u);
        const auto &counts = fractal.GetCurIters();
        const uint64_t limit = fractal.GetNumIterations<uint64_t>();
        for (const auto y : {side / 4, 3 * side / 4}) {
            const auto count = counts.GetItersArrayValSlow(side / 2, side - 1 - y);
            ASSERT_TRUE(count >= limit);
            ASSERT_TRUE(count - limit < test.Step);
        }
    }
    if (test.Kind == Scenario::ReferenceBackend && test.View == 5 &&
        test.Algorithm.Algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR &&
        (test.Reference == RefOrbitCalc::PerturbationAlg::ST ||
         test.Reference == RefOrbitCalc::PerturbationAlg::MT)) {
        const auto &iters = fractal.GetCurIters();
        ASSERT_EQ(iters.GetItersArrayValSlow(0, 0), uint64_t{77'496});
        ASSERT_NE(iters.GetItersArrayValSlow(0, 0),
                  iters.GetItersArrayValSlow(MatrixDimension() / 2, MatrixDimension() / 2));
    }
}

bool
Render(Fractal &fractal, const RenderCase &test, std::string_view id)
{
    Calculate(fractal, test);
    return SaveAndCheck(fractal, id);
}

std::vector<uint64_t>
CaptureIterations(const Fractal &fractal)
{
    const auto &pixels = fractal.GetCurIters();
    const auto width = fractal.GetRenderWidth();
    const auto height = fractal.GetRenderHeight();
    std::vector<uint64_t> counts;
    counts.reserve(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            counts.push_back(pixels.GetItersArrayValSlow(x, y));
    return counts;
}

void
ReferenceRoundtrip(Fractal &fractal, const RenderCase &test)
{
    const bool originalHasDetail = Render(fractal, test, test.Name + "_Original");
    const auto expectedIterations = fractal.GetNumIterations<uint64_t>();
    const auto save = [&](CompressToDisk compression, std::string_view suffix) {
        const auto path = std::filesystem::current_path() / ("orbit-" + std::string{suffix});
        fractal.SaveRefOrbit(compression, path.wstring());
        ASSERT_TRUE(std::filesystem::is_regular_file(path));
        ASSERT_TRUE(std::filesystem::file_size(path) != 0);
        return path;
    };
    if (test.View == 5) {
        save(CompressToDisk::Disable, "plain.txt");
        if (std::string_view{test.Algorithm.AlgorithmStr}.find("2x32") == std::string_view::npos) {
            save(CompressToDisk::SimpleCompression, "simple.txt");
        }
    }
    save(CompressToDisk::MaxCompression, "max.txt");
    const auto saved = save(CompressToDisk::MaxCompressionImagina, "max.im");

    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    Configure(fractal, test, 0);
    Render(fractal, test, test.Name + "_Reset");
    if (test.LoadSettings == ImaginaSettings::UseSaved) {
        ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    }
    fractal.LoadRefOrbit(
        nullptr, CompressToDisk::MaxCompressionImagina, test.LoadSettings, saved.wstring());
    ASSERT_EQ(fractal.GetNumIterations<uint64_t>(), expectedIterations);
    if (test.LoadSettings == ImaginaSettings::UseSaved) {
        const auto savedWidth = expectedIterations <= Fractal::GetMaxIterations<uint32_t>()
                                    ? IterTypeEnum::Bits32
                                    : IterTypeEnum::Bits64;
        ASSERT_TRUE(fractal.GetIterType() == savedWidth);
        if (test.Algorithm.Gpu == RequiresGpu::Yes)
            ASSERT_TRUE(IsLAv3(fractal.GetRenderAlgorithm().Algorithm));
    }
    if (test.Algorithm.Gpu == RequiresGpu::No) {
        ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    }
    // Exercise the original counter width even when the loader recommended a
    // narrower one. A cache miss must regenerate at the loaded center, not View 0.
    const bool counterChanged = fractal.GetIterType() != test.Bits;
    fractal.SetIterType(test.Bits);
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.ForceRecalc();
    Calculate(fractal, test);
    // SaveAndCheck transfers ownership of the iteration buffer to the PNG writer.
    const auto loaded = counterChanged ? CaptureIterations(fractal) : std::vector<uint64_t>{};
    const bool loadedHasDetail = SaveAndCheck(fractal, test.Name + "_Decompressed");
    // The deliberately lossy sweep includes settings that erase detail.
    // SaveAndCheck still checks the decoded pixel checksum for each setting.
    constexpr auto normal =
        Fractal::DefaultCompressionExp[static_cast<size_t>(Fractal::CompressionError::Low)];
    if (test.Kind != Scenario::Compression || test.Compression == normal)
        ASSERT_TRUE(!originalHasDetail || loadedHasDetail);
    if (counterChanged) {
        // Recompute independently at the restored bounds. A preset can have a
        // different radius after conversion through the file's HRReal format.
        // Compare every raw count so palette collisions cannot hide a bad guess.
        const auto selected = fractal.GetRenderAlgorithm();
        fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        ASSERT_TRUE(fractal.SetRenderAlgorithm(selected));
        fractal.ForceRecalc();
        Calculate(fractal, test);
        ASSERT_EQ(fractal.SaveCurrentFractal(L"fresh.png", true, SaveOverwritePolicy::SkipExisting), 0);
        fractal.CleanupThreads(true);
        ASSERT_TRUE(loaded == CaptureIterations(fractal));
    }
}

void
Imagina(Fractal &fractal, const RenderCase &test)
{
    const auto fixture = FractalShark::Platform::FindEmbeddedImaginaFixture(test.Fixture);
    ASSERT_TRUE(fixture.has_value());
    const auto path = std::filesystem::current_path() / "fixture.im";
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(fixture->bytes.data()), fixture->bytes.size());
        ASSERT_TRUE(output.good());
    }
    bool hasPreset = false;
    for (const auto &info : FractalShark::Platform::GetEmbeddedImaginaFixtureInfos()) {
        if (info.name == test.Fixture) {
            hasPreset = info.presetView.has_value();
        }
    }
    if (hasPreset) {
        Render(fractal, test, test.Name + "_Original");
    }
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    fractal.LoadRefOrbit(
        nullptr, CompressToDisk::MaxCompressionImagina, ImaginaSettings::UseSaved, path.wstring());
    // Pin rendering independently of GPU availability, while checking the saved location and orbit.
    ASSERT_TRUE(fractal.SetRenderAlgorithm(test.Algorithm));
    fractal.SetIterType(test.Bits);
    fractal.ResetDimensions(MatrixDimension(), MatrixDimension(), test.Antialiasing);
    fractal.ForceRecalc();
    Render(fractal, test, test.Name + "_Imagina");
}
} // namespace

void
Execute(const RenderCase &test)
{
    ASSERT_TRUE(test.DisabledReason.empty());
    ScopedDirectory directory{test.Name};
    const bool useGpu = test.AutoGpu ||
                        (test.Algorithm.Algorithm != RenderAlgorithmEnum::AUTO &&
                         test.Algorithm.Gpu == RequiresGpu::Yes) ||
                        FractalShark::RefOrbitBackendPolicy::IsGpu(test.Reference);
    Fractal fractal{static_cast<int>(MatrixDimension()),
                    static_cast<int>(MatrixDimension()),
                    nullptr,
                    false,
                    UINT64_MAX,
                    true,
                    useGpu ? GpuMode::Auto : GpuMode::Disabled};
    ASSERT_FALSE(useGpu && fractal.GpuBypassed());
    fractal.GetRenderPool()->Drain();
    fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    Configure(fractal, test, test.View);
    switch (test.Kind) {
        case Scenario::ReferenceSave:
        case Scenario::Compression:
            ReferenceRoundtrip(fractal, test);
            break;
        case Scenario::Imagina:
            Imagina(fractal, test);
            break;
        case Scenario::Reuse:
            // The second camera is much deeper. A replay that overestimates its
            // source precision can yield a uniform frame. Reject that outcome
            // even when generating replacement checksums.
            if (test.Algorithm.Algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2 ||
                test.Algorithm.Algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2) {
                // Both deep views exceed the range of these two original non-HDR selections.
                // Check the explicit renderer's range guard, then exercise reuse with its HDR variant.
                ASSERT_THROWS(fractal.CalcFractal(true), std::range_error);
                auto hdrTest = test;
                hdrTest.Algorithm = GetRenderAlgorithmTupleEntry(
                    test.Algorithm.RequiresCompression ? RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2
                                                       : RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2);
                Configure(fractal, hdrTest, test.View);
                ASSERT_TRUE(Render(fractal, hdrTest, test.Name + "_HdrOriginal"));
                Configure(fractal, hdrTest, 12);
                ASSERT_TRUE(Render(fractal, hdrTest, test.Name + "_HdrPerturbed"));
                break;
            }
            ASSERT_TRUE(Render(fractal, test, test.Name + "_Original"));
            Configure(fractal, test, 12);
            ASSERT_TRUE(Render(fractal, test, test.Name + "_Perturbed"));
            break;
        default:
            Render(fractal, test, test.Name);
            if (test.Kind == Scenario::ReferenceBackend &&
                test.Reference >= RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed &&
                test.Reference <= RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3) {
                RefOrbitDetails originalDetails;
                fractal.GetSomeDetails(originalDetails);
                ASSERT_TRUE(originalDetails.CompressedIntermediateIters > 0);
                const auto originalZoom = fractal.GetZoomFactor();
                fractal.PanByFraction(0.25, 0.25);
                // ZoomAtCenter uses additive edge scaling: -0.375 shrinks the box by four.
                fractal.ZoomAtCenter(-0.375);
                ASSERT_TRUE(fractal.GetZoomFactor() > originalZoom);
                // Bound this additional reuse probe; the original preset is rendered above in full.
                fractal.SetNumIterations<uint64_t>(500'000);
                fractal.ForceRecalc();
                ASSERT_TRUE(Render(fractal, test, test.Name + "_ReusedAfterZoom"));
                RefOrbitDetails reusedDetails;
                fractal.GetSomeDetails(reusedDetails);
                ASSERT_TRUE(reusedDetails.ExtraIntermediatePrecision > 0);
            }
            if (test.Storage == AddPointOptions::EnableWithoutSave) {
                fractal.SavePerturbationOrbits();
            }
            break;
    }
}
} // namespace RenderTests

} // namespace FractalShark::Tests
