#include "ConsoleLog.h"
#include "Environment.h"
#include "Fractal.h"
#include "FractalSharkCli/BatchFile.h"
#include "FractalSharkCli/CliArguments.h"
#include "FractalSharkCli/MovieJob.h"
#include "FractalSharkCli/MovieRunner.h"
#include "FractalSharkCli/MovieVideo.h"
#include "MovieCommandExport.h"
#include "MovieTestDirectory.h"
#include "ScopedMpir.h"
#include "TestFramework.h"
#include "WPngImage/lodepng.h"

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <sstream>
#include <thread>

namespace FractalShark::Tests {

namespace {
void
WriteFrame(const std::filesystem::path &path, unsigned width, unsigned height, uint64_t index)
{
    std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 6);
    for (size_t i = 0; i < pixels.size() / 2; ++i) {
        // Include non-replicated RGB16 samples to exercise nearest rounding.
        const auto value = static_cast<unsigned>((i * 419 + index * 977) & 65535);
        pixels[2 * i] = static_cast<unsigned char>(value >> 8);
        pixels[2 * i + 1] = static_cast<unsigned char>(value);
    }
    std::vector<unsigned char> encoded;
    ASSERT_EQ(lodepng::encode(encoded, pixels, width, height, LCT_RGB, 16), 0u);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(encoded.data()),
                 static_cast<std::streamsize>(encoded.size()));
    output.close();
    ASSERT_TRUE(static_cast<bool>(output));
}
FractalShark::Cli::MovieRenderSettings
Settings(const FractalShark::Cli::MovieConfig &config)
{
    HighPrecision::defaultPrecisionInBits(1024);
    FractalShark::Cli::MovieRenderSettings settings;
    settings.Request.CenterX = HighPrecision(config.Values.at("center-x"));
    settings.Request.CenterY = HighPrecision(config.Values.at("center-y"));
    settings.Request.Zoom = HighPrecision(config.Values.at("zoom"));
    settings.Request.Iterations = 64;
    settings.Request.Width = 16;
    settings.Request.Height = 16;
    settings.Request.Algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);
    return settings;
}

void
CheckGeneratedMovieComments(const std::string &ini)
{
    ASSERT_FALSE(ini.contains("\n\n\n"));
    for (const std::string_view key : {"render-algorithm",
                                       "perturbation-alg",
                                       "orbit-storage",
                                       "la-grouping",
                                       "la-acceptance",
                                       "la-storage",
                                       "render-order",
                                       "video-profile",
                                       "video-preset",
                                       "video-cq",
                                       "video-max-bitrate-mbps",
                                       "video-average-bitrate-mbps",
                                       "video-vbv-buffer-ms",
                                       "video-vbv-initial-ms",
                                       "video-output"}) {
        const auto comments = FractalShark::MovieIniComments(key);
        ASSERT_TRUE(comments.starts_with("\n# "));
        ASSERT_TRUE(ini.contains('\n' + comments + std::string(key) + '='));
    }
    ASSERT_TRUE(ini.contains("1920x1080: Level 4"));
    ASSERT_TRUE(ini.contains("5120x2160: Level 6"));
    ASSERT_TRUE(ini.contains("An omitted value defaults to two-thirds of the effective peak"));
}
} // namespace

TEST(MovieExport_CapturesViewAndPalette)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    Fractal fractal(40, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.EnqueueMutation("prepare movie export test", [](Fractal &current) {
        current.SetOfflineView(PointZoomBBConverter(HighPrecision("-0.75"),
                                                    HighPrecision("0.1"),
                                                    HighPrecision("16"),
                                                    PointZoomBBConverter::TestMode::Enabled));
        current.SetNumIterations<uint64_t>(12345);
        current.ResetDimensions(40, 24, 3);
        current.UsePaletteType(FractalPaletteType::Random);
        current.UsePalette(12);
        current.SetPaletteAuxDepth(3);
        current.GetPalette().SetMapping({19, 4, 12000});
    });
    const auto configuration = FractalShark::CaptureMovieConfiguration(fractal);
    const auto output = FractalShark::BuildMovieCommandExport(
        directory.Path / "target.ini", "cli", FractalShark::MovieCommandShell::Posix);
    FractalShark::SaveMovieConfiguration(output, configuration);
    const auto config = FractalShark::Cli::MovieConfig::Load(output.ConfigurationPath);
    CheckGeneratedMovieComments(FractalShark::Cli::ReadMovieText(output.ConfigurationPath));
    ASSERT_EQ(config.Values.at("center-x"), fractal.GetPtz().GetPtX().str());
    ASSERT_EQ(config.Values.at("center-y"), fractal.GetPtz().GetPtY().str());
    ASSERT_TRUE(HighPrecision(config.Values.at("zoom")) == fractal.GetPtz().GetZoomFactor());
    ASSERT_EQ(config.Values.at("width"), "40");
    ASSERT_EQ(config.Values.at("height"), "24");
    ASSERT_EQ(config.Values.at("antialiasing"), "3");
    ASSERT_EQ(config.Values.at("iterations"), "12345");
    ASSERT_EQ(config.Values.at("render-algorithm"), "AutoSelect");
    ASSERT_EQ(config.Values.at("perturbation-alg"), "AdaptiveReturnMap");
    ASSERT_EQ(config.Values.at("allow-adaptive-restart"), "false");
    ASSERT_EQ(config.Values.at("zoom-per-frame"), "1.02");
    ASSERT_EQ(config.WideIterations, 8192u);
    ASSERT_EQ(config.Video.Fps, 30u);
    ASSERT_EQ(config.Video.GopFrames, 1000u);
    ASSERT_EQ(config.SlopeRatio, 8);
    ASSERT_EQ(config.Values.at("video-profile"), "hevc-high");
    ASSERT_EQ(config.Video.Quality, 16u);
    ASSERT_EQ(config.Values.at("video-max-bitrate-mbps"), "180");
    ASSERT_EQ(config.Values.at("video-average-bitrate-mbps"), "20");
    ASSERT_EQ(config.Values.at("video-vbv-buffer-ms"), "250");
    ASSERT_EQ(config.Values.at("video-vbv-initial-ms"), "100");
    ASSERT_EQ(config.VideoOutput, std::filesystem::canonical(output.JobDirectory) / "movie.ts");
    for (const auto &algorithm : RenderAlgorithms) {
        if (IsCustomFormula(algorithm.Algorithm)) {
            ASSERT_FALSE(configuration.Ini.contains(algorithm.AlgorithmStr));
        } else if (FractalShark::IsCliRenderAlgorithm(algorithm)) {
            ASSERT_TRUE(configuration.Ini.contains(std::string("# render-algorithm=") +
                                                   algorithm.AlgorithmStr + '\n'));
        }
    }
    for (const auto &algorithm : FractalShark::RefOrbitBackendPolicy::Catalog()) {
        ASSERT_TRUE(
            configuration.Ini.contains("# perturbation-alg=" + std::string(algorithm.Name) + '\n'));
    }
    for (const auto order : FractalShark::MovieRenderOrders) {
        ASSERT_TRUE(configuration.Ini.contains("# render-order=" + std::string(order) + '\n'));
    }
    for (const auto &profile : FractalShark::MovieVideoProfiles) {
        ASSERT_TRUE(configuration.Ini.contains("# video-profile=" + std::string(profile.Name) + "  # "));
    }
    ASSERT_TRUE(configuration.Ini.find("hevc-low") != std::string::npos);
    FractalPalette restored;
    Cli::ApplyMoviePalette(restored, config);
    ASSERT_TRUE(restored.GetPaletteType() == FractalPaletteType::Random);
    ASSERT_EQ(restored.GetPaletteDepth(), 12u);
    ASSERT_EQ(restored.GetAuxDepth(), 3);
    ASSERT_EQ(restored.GetMapping().Rotation, 19u);
    ASSERT_EQ(restored.GetMapping().Low, 4u);
    ASSERT_EQ(restored.GetMapping().High, 12000u);
    const auto &expected = fractal.GetPalette().GetHostColors();
    const auto &actual = restored.GetHostColors();
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin(), [](Color16 a, Color16 b) {
        return a.r == b.r && a.g == b.g && a.b == b.b;
    }));
    ASSERT_FALSE(std::filesystem::exists(directory.Path / "target.ini"));
    ASSERT_EQ(output.ConfigurationPath, directory.Path / "target.movie" / "movie.ini");
    ASSERT_TRUE(output.Command.find("--movie-config") == std::string::npos);
    ASSERT_TRUE(output.Command.find("--ffmpeg") == std::string::npos);
    ASSERT_THROWS(FractalShark::SaveMovieConfiguration(output, {"replacement", {}}),
                  FractalSharkSeriousException);
    ASSERT_TRUE(
        FractalShark::Cli::ReadMovieText(output.ConfigurationPath).starts_with(configuration.Ini));
    ASSERT_EQ(std::distance(std::filesystem::directory_iterator(directory.Path),
                            std::filesystem::directory_iterator()),
              1);
    fractal.EnqueueMutation("change movie export test palette", [](Fractal &current) {
        current.UsePaletteType(FractalPaletteType::Summer);
        current.UsePalette(5);
        current.SetPaletteAuxDepth(0);
    });
    ASSERT_NE(FractalShark::CaptureMovieConfiguration(fractal).Ini, configuration.Ini);
}

TEST(HierarchicalReturnMap_MovieAndBatchPolicy)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    Fractal fractal(40, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal
        .EnqueueMutation("export restart opt-out",
                         [](Fractal &current) {
                             current.View(5, false);
                             current.SetPerturbationAlg(RefOrbitBackend::HierarchicalCpuMT3);
                             current.SetReferencePrecisionOverride(1024);
                             current.SetHierarchicalGuard({RefOrbitGuardMode::Custom, 65});
                             current.SetFailOnHierarchicalRestart(false);
                         })
        .Wait();
    const auto output =
        BuildMovieCommandExport(directory.Path / "hierarchical.ini", "cli", MovieCommandShell::Posix);
    SaveMovieConfiguration(output, CaptureMovieConfiguration(fractal));
    auto config = Cli::MovieConfig::Load(output.ConfigurationPath);
    const auto request = Cli::BuildMovieSettings(config, UINT64_MAX).Request;
    ASSERT_TRUE(request.AllowHierarchicalRestart);
    ASSERT_EQ(request.ReferencePrecision, 1024u);
    ASSERT_EQ(request.HierarchicalGuard.Bits, 65u);
    ASSERT_TRUE(request.HierarchicalGuard.Mode == RefOrbitGuardMode::Custom);
    config.Values["adaptive-guard-bits"] = "-1";
    ASSERT_THROWS(Cli::BuildMovieSettings(config, UINT64_MAX), FractalSharkSeriousException);
    config.Values["adaptive-guard-bits"] = "auto";
    config.Values["reference-precision"] = "0";
    ASSERT_EQ(Cli::BuildMovieSettings(config, UINT64_MAX).Request.ReferencePrecision, 0u);
    ASSERT_TRUE(request.Perturbation == RefOrbitBackend::HierarchicalCpuMT3);
    config.Values["allow-adaptive-restart"] = "ignore";
    ASSERT_THROWS(Cli::BuildMovieSettings(config, UINT64_MAX), FractalSharkSeriousException);

    const auto file = directory.Path / "batch.ini";
    Cli::WriteMovieText(file,
                        "[defaults]\nbuiltin-view=5\nout={name}.png\n"
                        "render-algorithm=Cpu64PerturbedBLAV2HDR\n"
                        "[image strict]\n[image allow]\nallow-adaptive-restart=true\n"
                        "reference-precision=1024\nadaptive-guard-bits=off\n"
                        "perturbation-alg=AdaptiveCpuMT2\n[image ordinary]\n"
                        "perturbation-alg=Auto\nallow-adaptive-restart=false\n");
    Cli::BatchFile batch;
    std::string error;
    ASSERT_TRUE(Cli::LoadBatchFile(file, batch, error));
    ASSERT_EQ(batch.Images.size(), 3u);
    const RefOrbitBackend expected[] = {RefOrbitBackend::HierarchicalReturnMap,
                                        RefOrbitBackend::HierarchicalCpuMT2,
                                        RefOrbitBackend::Auto};
    for (size_t i = 0; i < batch.Images.size(); ++i) {
        ASSERT_TRUE(batch.Images[i].Error.empty());
        Cli::CliArgs args;
        std::ostringstream errors;
        ASSERT_TRUE(Cli::ParseArgs(batch.Images[i].Arguments, args, errors));
        ASSERT_TRUE(Cli::ValidateRenderArgs(args, error, false));
        RenderRequest image;
        ASSERT_EQ(Cli::BuildRenderRequest(args, image, error, 16, 16, UINT64_MAX), 0);
        ASSERT_EQ(image.AllowHierarchicalRestart, i == 1);
        ASSERT_EQ(image.ReferencePrecision, i == 1 ? 1024u : 0u);
        ASSERT_TRUE(image.HierarchicalGuard.Mode ==
                    (i == 1 ? RefOrbitGuardMode::Off : RefOrbitGuardMode::Auto));
        ASSERT_TRUE(image.Perturbation == expected[i]);
    }
}

TEST(OrbitStorage_MovieAndBatchSettings)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    Fractal fractal(40, 24, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    bool selected = false;
    fractal
        .EnqueueMutation("prepare storage export",
                         [&selected](Fractal &current) {
                             current.View(5, false);
                             selected = current.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(
                                 RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR));
                             current.GetLAParameters().SetGrouping(LAParameters::Grouping::Medium);
                             current.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);
                             current.GetLAParameters().SetAcceptance(LAParameters::Acceptance::Relaxed);
                         })
        .Wait();
    ASSERT_TRUE(selected &&
                fractal.GetRenderAlgorithm().Algorithm == RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
    std::string batchText = "[defaults]\nbuiltin-view=5\nout={name}.png\n"
                            "render-algorithm=Cpu64PerturbedBLAV2HDR\n"
                            "la-storage=deduplicated\nla-grouping=medium\n"
                            "la-acceptance=relaxed\norbit-storage=lossy-rc\n";
    const auto check = [](const RenderRequest &request, RefOrbitStorageMode method) {
        ASSERT_TRUE(request.Storage == method);
        ASSERT_TRUE(request.LAGrouping == LAParameters::Grouping::Medium);
        ASSERT_TRUE(request.LAStorage == LAParameters::Storage::Deduplicated);
        ASSERT_TRUE(request.LAAcceptance == LAParameters::Acceptance::Relaxed);
    };
    for (const auto &entry : RefOrbitStorageMethods) {
        fractal
            .EnqueueMutation(
                "switch storage",
                [method = entry.Method](Fractal &current) { current.SetOrbitStorage({method}); })
            .Wait();
        const auto configuration = CaptureMovieConfiguration(fractal);
        const auto output = BuildMovieCommandExport(
            directory.Path / (std::string(entry.Key) + ".ini"), "cli", MovieCommandShell::Posix);
        SaveMovieConfiguration(output, configuration);
        auto config = Cli::MovieConfig::Load(output.ConfigurationPath);
        ASSERT_EQ(config.Values.at("orbit-storage"), entry.Key);
        check(Cli::BuildMovieSettings(config, UINT64_MAX).Request, entry.Method);
        config.Values["orbit-storage"] = "unknown";
        ASSERT_THROWS(Cli::BuildMovieSettings(config, UINT64_MAX), FractalSharkSeriousException);

        batchText += std::string("[image ") + entry.Key + "]\n";
        if (entry.Method != RefOrbitStorageMode::LossyRC)
            batchText += std::string("orbit-storage=") + entry.Key + "\n";
    }
    const auto file = directory.Path / "batch.ini";
    Cli::WriteMovieText(file, batchText);
    Cli::BatchFile batch;
    std::string error;
    ASSERT_TRUE(Cli::LoadBatchFile(file, batch, error));
    ASSERT_EQ(batch.Images.size(), RefOrbitStorageMethods.size());
    for (size_t i = 0; i < batch.Images.size(); ++i) {
        const auto &image = batch.Images[i];
        ASSERT_TRUE(image.Error.empty());
        Cli::CliArgs args;
        std::ostringstream errors;
        ASSERT_TRUE(Cli::ParseArgs(image.Arguments, args, errors));
        ASSERT_TRUE(Cli::ValidateRenderArgs(args, error, false));
        RenderRequest request;
        ASSERT_EQ(Cli::BuildRenderRequest(args, request, error, 16, 16, UINT64_MAX), 0);
        check(request, RefOrbitStorageMethods[i].Method);
    }
}

TEST(OrbitStorage_MovieAutoTransitionsAndResume)
{
    // Three frames cross CPU direct, BLA and LA. Searching for anchors
    // visits them out of order. A direct frame must not clear the job choice.
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    for (const auto order : MovieRenderOrders) {
        MovieTestDirectory directory;
        const auto file = directory.Config(std::string("video-profile=png-only\nrender-order=") +
                                           std::string(order) + "\norbit-storage=lossless-fma-bitmap\n");
        auto contents = Cli::ReadMovieText(file);
        contents.replace(contents.find("zoom=16"), 7, "zoom=1e40");
        contents.replace(contents.find("zoom-per-frame=2"), 16, "zoom-per-frame=1e20");
        Cli::WriteMovieText(file, contents);
        const auto job = directory.Path / "job";
        const auto request = [](const Cli::MovieConfig &config) {
            const auto settings = Cli::BuildMovieSettings(config, UINT64_MAX);
            ASSERT_TRUE(settings.Request.Algorithm.Algorithm == RenderAlgorithmEnum::AUTO);
            ASSERT_TRUE(settings.Request.Storage == RefOrbitStorageMode::LosslessFmaBitmap);
            return settings;
        };
        ASSERT_EQ(Cli::RunMovie(job, file, GpuMode::Disabled, UINT64_MAX, request), 0);
        const auto references = [&]() {
            size_t plain = 0, packed = 0;
            for (const auto &entry : std::filesystem::directory_iterator(job)) {
                if (entry.path().extension() != ".met")
                    continue;
                const auto metadata = Cli::ReadMovieText(entry.path());
                plain += metadata.contains("OrbitStorage: uncompressed");
                packed += metadata.contains("OrbitStorage: lossless-fma-bitmap");
            }
            return std::pair{plain, packed};
        };
        const auto before = references();
        ASSERT_TRUE(before.first > 0 && before.second > 0);
        {
            Cli::MovieJob state(job, {});
            const auto deep = order == "wide-to-deep" ? 2u : 0u;
            std::filesystem::remove(state.FramePath(deep));
        }
        ASSERT_EQ(Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, request), 0);
        ASSERT_TRUE(references() == before);
    }
}

TEST(MovieExport_OwnsCustomMapAndValidatesFit)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    const auto path = directory.Path / "custom.map";
    std::ofstream(path) << "255 0 41\n0 255 128\n";
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.EnqueueMutation("set movie palette", [path](Fractal &current) {
        current.SetOfflineView(PointZoomBBConverter(HighPrecision(0),
                                                    HighPrecision(0),
                                                    HighPrecision(2),
                                                    PointZoomBBConverter::TestMode::Enabled));
        current.LoadCustomPalette(path);
        current.UsePalette(6);
    });
    const auto capture = CaptureMovieConfiguration(fractal);
    std::filesystem::remove(path);
    const auto output =
        BuildMovieCommandExport(directory.Path / "custom.ini", "cli", MovieCommandShell::Posix);
    SaveMovieConfiguration(output, capture);
    auto config = Cli::MovieConfig::Load(output.ConfigurationPath);
    FractalPalette palette;
    Cli::ApplyMoviePalette(palette, config);
    ASSERT_TRUE(palette.GetPaletteType() == FractalPaletteType::Custom);
    ASSERT_EQ(palette.GetHostColors().size(), size_t{64});
    ASSERT_EQ(palette.GetHostColors()[0].b, 41u * 257u);
    ASSERT_EQ(palette.GetHostColors()[32].b, 128u * 257u);
    config.Values["palette-fit-low"] = "11";
    ASSERT_THROWS(Cli::ApplyMoviePalette(palette, config), FractalSharkSeriousException);
    config.Values["palette-fit-high"] = "10";
    ASSERT_THROWS(Cli::ApplyMoviePalette(palette, config), FractalSharkSeriousException);
    config.Values["palette-fit-high"] = "42";
    config.Values["palette-aux-depth"] = "17";
    ASSERT_THROWS(Cli::ApplyMoviePalette(palette, config), FractalSharkSeriousException);
}

TEST(MovieExport_PreservesCoordinatesBeyondCommandLineLimits)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    // More than 32768 coordinate digits exercises the Windows command-line
    // boundary. Only file paths, never these digits, belong in the command.
    HighPrecision::defaultPrecisionInBits(160000);
    const HighPrecision center("0." + std::string(40000, '1'));
    const PointZoomBBConverter view(center,
                                    HighPrecision("0.125"),
                                    HighPrecision("1e40000"),
                                    PointZoomBBConverter::TestMode::Disabled);
    fractal.SetOfflineView(view);
    const auto output = FractalShark::BuildMovieCommandExport(
        directory.Path / "deep.ini", "cli", FractalShark::MovieCommandShell::PowerShell);
    const auto configuration = FractalShark::CaptureMovieConfiguration(fractal);
    FractalShark::SaveMovieConfiguration(output, configuration);
    const auto config = FractalShark::Cli::MovieConfig::Load(output.ConfigurationPath);
    ASSERT_TRUE(config.Values.at("center-x").size() > 32768);
    ASSERT_EQ(config.Values.at("center-x"), fractal.GetPtz().GetPtX().str());
    const auto &zoom = config.Values.at("zoom");
    ASSERT_TRUE(zoom.find('e') <= 40);
    const auto ratio = HighPrecision(zoom) / fractal.GetPtz().GetZoomFactor();
    ASSERT_TRUE(ratio > HighPrecision("0.9999999999999999999999999999999999999"));
    ASSERT_TRUE(ratio < HighPrecision("1.0000000000000000000000000000000000001"));
    ASSERT_TRUE(output.Command.size() < 32768);
    ASSERT_TRUE(output.Command.find("--center-x") == std::string::npos);
}

TEST(MovieExport_QuotesBothShellsAndRejectsMultilinePaths)
{
    MovieTestDirectory directory;
    const auto ini = directory.Path / "named 'movie' $(literal).ini";
    const auto cli = directory.Path / "CLI with spaces";
    const auto powershell =
        FractalShark::BuildMovieCommandExport(ini, cli, FractalShark::MovieCommandShell::PowerShell);
    const auto posix =
        FractalShark::BuildMovieCommandExport(ini, cli, FractalShark::MovieCommandShell::Posix);
    ASSERT_TRUE(powershell.Command.starts_with("& '"));
    ASSERT_TRUE(powershell.Command.find("named ''movie'' $(literal).movie'") != std::string::npos);
    ASSERT_TRUE(posix.Command.starts_with("'"));
    ASSERT_TRUE(posix.Command.find("named '\\''movie'\\'' $(literal).movie'") != std::string::npos);
    const auto unicode = FractalShark::BuildMovieCommandExport(
        directory.Path / std::filesystem::path(u8"movie \u03b2.ini"),
        cli,
        FractalShark::MovieCommandShell::PowerShell);
    ASSERT_TRUE(unicode.Command.find("movie \xce\xb2.movie'") != std::string::npos);
    ASSERT_EQ(powershell.JobDirectory, directory.Path / "named 'movie' $(literal).movie");
    ASSERT_TRUE(FractalShark::DescribeMovieCommandExport(powershell, false).find(powershell.Command) !=
                std::string::npos);
    ASSERT_TRUE(FractalShark::DescribeMovieCommandExport(powershell, false).find("manually") !=
                std::string::npos);
    ASSERT_THROWS(FractalShark::BuildMovieCommandExport(
                      directory.Path / "bad\nname.ini", cli, FractalShark::MovieCommandShell::Posix),
                  FractalSharkSeriousException);
    ASSERT_THROWS(
        FractalShark::BuildMovieCommandExport({}, cli, FractalShark::MovieCommandShell::PowerShell),
        FractalSharkSeriousException);
}

TEST(MovieExport_DiscoversInstalledAndCMakeCliPaths)
{
    MovieTestDirectory directory;
    const auto gui = directory.Path / "FractalSharkLinux" / "FractalShark";
    std::filesystem::create_directory(gui.parent_path());
    ASSERT_FALSE(FractalShark::FindMovieCliExecutable(gui, FractalShark::MovieCommandShell::Posix));
    const auto target = directory.Path / "FractalSharkCli" / "FractalSharkCli";
    std::filesystem::create_directory(target.parent_path());
    FractalShark::Cli::WriteMovieText(target, "executable fixture");
    const auto cmakeCli =
        FractalShark::FindMovieCliExecutable(gui, FractalShark::MovieCommandShell::Posix);
    ASSERT_TRUE(cmakeCli.has_value());
    ASSERT_EQ(*cmakeCli, target);
    const auto sibling = gui.parent_path() / "FractalSharkCli.exe";
    FractalShark::Cli::WriteMovieText(sibling, "executable fixture");
    const auto installedCli =
        FractalShark::FindMovieCliExecutable(gui, FractalShark::MovieCommandShell::PowerShell);
    ASSERT_TRUE(installedCli.has_value());
    ASSERT_EQ(*installedCli, sibling);
    ASSERT_TRUE(FractalShark::Platform::ExecutablePath().is_absolute());
    ASSERT_TRUE(std::filesystem::is_regular_file(FractalShark::Platform::ExecutablePath()));
}

TEST(MovieExport_ValidatesTargetsAndReportsPublicationFailure)
{
    MovieTestDirectory directory;
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.EnqueueMutation("set invalid movie target", [](Fractal &current) {
        current.SetOfflineView(PointZoomBBConverter(HighPrecision(0),
                                                    HighPrecision(0),
                                                    HighPrecision("0.5"),
                                                    PointZoomBBConverter::TestMode::Enabled));
    });
    ASSERT_THROWS(FractalShark::CaptureMovieConfiguration(fractal), FractalSharkSeriousException);
    // A capture validation error must not terminate the render worker.
    fractal.EnqueueMutation("set valid movie target", [](Fractal &current) {
        current.SetOfflineView(PointZoomBBConverter(HighPrecision(0),
                                                    HighPrecision(0),
                                                    HighPrecision(1),
                                                    PointZoomBBConverter::TestMode::Enabled));
    });
    const auto configuration = FractalShark::CaptureMovieConfiguration(fractal);
    const auto output = FractalShark::BuildMovieCommandExport(
        directory.Path / "missing" / "target.ini", "cli", FractalShark::MovieCommandShell::Posix);
    ASSERT_THROWS(FractalShark::SaveMovieConfiguration(output, configuration),
                  FractalSharkSeriousException);
    ASSERT_FALSE(std::filesystem::exists(output.ConfigurationPath));
    ASSERT_FALSE(std::filesystem::exists(output.JobDirectory));
}

TEST(MovieExport_RendersAndResumesFromExportedConfiguration)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};
    MovieTestDirectory directory;
    FractalShark::MovieConfiguration capture;
    {
        Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
        fractal.EnqueueMutation("prepare single-frame movie export", [](Fractal &current) {
            current.SetOfflineView(PointZoomBBConverter(HighPrecision("-0.75"),
                                                        HighPrecision("0.1"),
                                                        HighPrecision(1),
                                                        PointZoomBBConverter::TestMode::Enabled));
            current.SetNumIterations<uint64_t>(64);
        });
        capture = FractalShark::CaptureMovieConfiguration(fractal);
    }
    const auto output = FractalShark::BuildMovieCommandExport(
        directory.Path / "target.ini", "cli", FractalShark::MovieCommandShell::Posix);
    FractalShark::SaveMovieConfiguration(output, capture);
    auto configuration = FractalShark::Cli::ReadMovieText(output.ConfigurationPath);
    const auto profile = configuration.find("\nvideo-profile=hevc-high\n");
    ASSERT_TRUE(profile != std::string::npos);
    configuration.replace(
        profile + 1, std::string_view("video-profile=hevc-high").size(), "video-profile=png-only");
    for (const std::string_view key : {"video-preset",
                                       "video-cq",
                                       "video-max-bitrate-mbps",
                                       "video-average-bitrate-mbps",
                                       "video-vbv-buffer-ms",
                                       "video-vbv-initial-ms"}) {
        const auto setting = configuration.find('\n' + std::string(key) + '=');
        ASSERT_TRUE(setting != std::string::npos);
        configuration.insert(setting + 1, "# ");
    }
    FractalShark::Cli::WriteMovieText(output.ConfigurationPath, configuration);
    ASSERT_EQ(
        FractalShark::Cli::RunMovie(output.JobDirectory, {}, GpuMode::Disabled, UINT64_MAX, Settings),
        0);
    ASSERT_EQ(
        FractalShark::Cli::RunMovie(output.JobDirectory, {}, GpuMode::Disabled, UINT64_MAX, Settings),
        0);
    FractalShark::Cli::MovieJob job(output.JobDirectory, {});
    ASSERT_EQ(job.Config().Values.at("wide-iterations"), "64");
    ASSERT_EQ(job.Remaining(), 0u);
    ASSERT_TRUE(std::filesystem::exists(job.FramePath(0)));
    ASSERT_FALSE(job.Config().Values.contains("palette-map"));
}

TEST(MovieConfig_ResolvesHevcPlaybackBudget)
{
    MovieTestDirectory directory;
    const auto ini = directory.Path / "playback.ini";
    const auto load = [&](const std::string &options) {
        FractalShark::Cli::WriteMovieText(
            ini, "[movie]\ncenter-x=0\ncenter-y=0\nzoom=1\niterations=64\n" + options);
        return FractalShark::Cli::MovieConfig::Load(ini);
    };
    const auto high = load("width=5120\nheight=2160\n");
    ASSERT_EQ(high.Values.at("zoom-per-frame"), "1.02");
    ASSERT_EQ(high.Video.Fps, 30u);
    ASSERT_TRUE(high.Video.Hevc.Tier == FractalShark::MovieHevcTier::High);
    ASSERT_EQ(high.Video.Hevc.LevelIdc, 180u);
    ASSERT_EQ(high.Video.Hevc.PeakBitsPerSecond, 180'000'000u);
    ASSERT_EQ(high.Video.Hevc.AverageBitsPerSecond, 120'000'000u);
    ASSERT_EQ(high.Video.Hevc.BufferBits, 45'000'000u);
    ASSERT_EQ(high.Video.Hevc.InitialBufferBits, 18'000'000u);

    const auto low = load("width=1920\nheight=1080\nvideo-profile=hevc-low\n");
    ASSERT_TRUE(low.Video.Hevc.Tier == FractalShark::MovieHevcTier::Main);
    ASSERT_EQ(low.Video.Quality, 22u);
    ASSERT_EQ(low.Video.Hevc.LevelIdc, 120u);
    ASSERT_EQ(low.Video.Hevc.PeakBitsPerSecond, 12'000'000u);

    const auto custom = load("width=3840\nheight=2160\nvideo-fps=60\nzoom-per-frame=1.01\n"
                             "video-cq=20\nvideo-max-bitrate-mbps=140\n");
    ASSERT_EQ(custom.Values.at("zoom-per-frame"), "1.01");
    ASSERT_EQ(custom.Video.Fps, 60u);
    ASSERT_EQ(custom.Video.Quality, 20u);
    ASSERT_EQ(custom.Video.Hevc.LevelIdc, 153u);
    ASSERT_EQ(custom.Video.Hevc.PeakBitsPerSecond, 140'000'000u);
    const auto tuned = load("width=5120\nheight=2160\nvideo-cq=16.625\nvideo-max-bitrate-mbps=160\n"
                            "video-average-bitrate-mbps=95.25\nvideo-vbv-buffer-ms=500\n"
                            "video-vbv-initial-ms=200\n");
    ASSERT_EQ(tuned.Video.Quality, 16u);
    ASSERT_EQ(tuned.Video.QualityFraction, 160u);
    ASSERT_EQ(tuned.Video.Hevc.AverageBitsPerSecond, 95'250'000u);
    ASSERT_EQ(tuned.Video.Hevc.BufferBits, 80'000'000u);
    ASSERT_EQ(tuned.Video.Hevc.InitialBufferBits, 32'000'000u);
    ASSERT_THROWS(load("video-vbv-buffer-ms=100\nvideo-vbv-initial-ms=200\n"),
                  FractalSharkSeriousException);
    ASSERT_THROWS(load("video-output=relative.ts\n"), FractalSharkSeriousException);
    ASSERT_THROWS(load("video-max-bitrate-mbps=0\n"), FractalSharkSeriousException);
    ASSERT_THROWS(load("video-profile=png-only\nvideo-max-bitrate-mbps=50\n"),
                  FractalSharkSeriousException);
    ASSERT_THROWS(load("video-qp=16\n"), FractalSharkSeriousException);
}

TEST(MoviePath_OrderedZoomPanHoldAndReverse)
{
    MovieTestDirectory directory;
    const auto ini = directory.Path / "path.ini";
    Cli::WriteMovieText(ini, R"([movie]
zoom-per-frame=2
video-profile=png-only
[keyframe wide]
center-x=0
center-y=-1
zoom=1
iterations=20
[keyframe deep]
center-x=3
center-y=2
zoom=4
iterations=60
[keyframe pan]
center-x=-1
center-y=0
zoom=4
iterations=30
frames=2
[keyframe hold]
center-x=-1
center-y=0
zoom=4
iterations=30
frames=3
[keyframe back]
center-x=2
center-y=0
zoom=1
iterations=10
)");
    const Cli::MoviePath path(Cli::MovieConfig::Load(ini));
    ASSERT_EQ(path.FrameCount(), 10u);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(1).Zoom), 2, 1e-12);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(1).X), 2, 1e-12);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(1).Y), 1, 1e-12);
    ASSERT_EQ(path.IterationsAt(1), 40u);
    ASSERT_EQ(path.IterationsAt(3), 45u);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(2).X), 3, 0);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(3).X), 1, 0);
    for (uint64_t index = 4; index <= 7; ++index)
        ASSERT_NEAR(static_cast<double>(path.ViewAt(index).X), -1, 0);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(8).X), 0, 1e-12);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(9).X), 2, 0);
    ASSERT_THROWS(path.ViewAt(10), FractalSharkSeriousException);
}

TEST(MoviePath_SavedLocationsFrozenOnResume)
{
    MovieTestDirectory directory;
    const auto ini = directory.Path / "input.ini";
    const auto rows = directory.Path / "locations.txt";
    const auto job = directory.Path / "job";
    Cli::WriteMovieText(rows, "16 16 -2 -2 2 2 32 1 \n16 16 -1 -1 1 1 64 1 deep\n");
    Cli::WriteMovieText(
        ini,
        "[movie]\nvideo-profile=png-only\nwidth=16\nheight=16\n"
        "[keyframe start]\nlocations=locations.txt\nlocation-index=0\n"
        "[keyframe end]\nlocations=locations.txt\nlocation-index=1\nframes=2\niterations=80\n");
    const auto settings = [](const Cli::MovieConfig &config) {
        auto target = config;
        target.Values["center-x"] = target.Keyframes.front().X;
        target.Values["center-y"] = target.Keyframes.front().Y;
        target.Values["zoom"] = target.Keyframes.front().Zoom;
        return Settings(target);
    };
    ASSERT_EQ(Cli::RunMovie(job, ini, GpuMode::Disabled, UINT64_MAX, settings), 0);
    Cli::WriteMovieText(rows, "16 16 -2 -2 2 2 99 1 changed\n");
    {
        Cli::MovieJob state(job, {});
        ASSERT_EQ(state.FrameCount(), 3u);
        ASSERT_FALSE(Cli::ReadMovieText(job / "movie.ini").contains("locations="));
        const Cli::MoviePath path(state.Config());
        ASSERT_EQ(path.IterationsAt(0), 32u);
        ASSERT_EQ(path.IterationsAt(2), 80u);
        ASSERT_NEAR(static_cast<double>(path.ViewAt(2).Zoom), 2, 0);
        std::filesystem::remove(state.FramePath(1));
    }
    ASSERT_EQ(Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, settings), 0);
    Cli::MovieJob resumed(job, {});
    ASSERT_TRUE(std::filesystem::is_regular_file(resumed.FramePath(1)));
}

TEST(MoviePath_RejectsAmbiguityAndPreservesDeepEndpoints)
{
    MovieTestDirectory directory;
    const auto ini = directory.Path / "path.ini";
    const std::string first = "[keyframe a]\ncenter-x=0\ncenter-y=0\nzoom=1\niterations=4\n";
    const auto load = [&](const std::string &suffix) {
        Cli::WriteMovieText(ini, "[movie]\n" + first + suffix);
        return Cli::MovieConfig::Load(ini);
    };
    ASSERT_THROWS(load("frames=1\n"), FractalSharkSeriousException);
    ASSERT_THROWS(load(first), FractalSharkSeriousException);
    ASSERT_THROWS(load("locations=other.txt\n"), FractalSharkSeriousException);
    ASSERT_THROWS(load("[keyframe b]\nzoom=16\n"), FractalSharkSeriousException);
    const std::string last = "[keyframe b]\ncenter-x=1\ncenter-y=0\nzoom=1e10000\niterations=8\n";
    ASSERT_THROWS(load(last + "frames=0\n"), FractalSharkSeriousException);
    ASSERT_THROWS(load(last + "frames=2147483647\n"), FractalSharkSeriousException);
    const Cli::MoviePath path(load(last + "frames=2\n"));
    ASSERT_NEAR(Cli::MovieSchedule::Log2(path.ViewAt(1).Zoom), 5000 * std::log2(10.0), 1e-8);
    ASSERT_NEAR(static_cast<double>(path.ViewAt(2).X), 1, 0);
}

TEST(MovieSchedule_EndpointsCurveAndHugeExponents)
{
    HighPrecision::defaultPrecisionInBits(1024);
    FractalShark::Cli::MovieSchedule schedule(HighPrecision("16"), "2", 10, 110, 2, 4, true);
    ASSERT_EQ(schedule.FrameCount(), 5u);
    ASSERT_NEAR(static_cast<double>(schedule.ZoomAt(4)), 16, 0);
    ASSERT_NEAR(static_cast<double>(schedule.ZoomAt(0)), 1, 0);
    ASSERT_EQ(schedule.IterationsAt(4), 110u);
    ASSERT_EQ(schedule.IterationsAt(2), 30u);
    ASSERT_EQ(schedule.IterationsAt(1), 20u);
    ASSERT_EQ(schedule.IterationsAt(0), 10u);
    FractalShark::Cli::MovieSchedule partial(HighPrecision("15"), "2", 10, 100, 2, 8, true);
    ASSERT_EQ(partial.FrameCount(), 5u);
    ASSERT_NEAR(static_cast<double>(partial.ZoomAt(4)), 15, 0);
    ASSERT_NEAR(static_cast<double>(partial.ZoomAt(3)), 8, 0);
    ASSERT_NEAR(static_cast<double>(partial.ZoomAt(0)), 1, 0);
    HighPrecision huge{HighPrecision::SetPrecision::True, 256};
    mpf_set_ui(huge.backend(), 1);
    mpf_mul_2exp(huge.backend(), huge.backend(), 10'000'000);
    FractalShark::Cli::MovieSchedule deep(huge, "2", 10, 1000, 30, 8, false);
    ASSERT_EQ(deep.FrameCount(), 10'000'001u);
    ASSERT_NEAR(FractalShark::Cli::MovieSchedule::Log2(deep.ZoomAt(1)), 9'999'999, 1e-8L);
    ASSERT_EQ(deep.IterationsAt(10'000'000), 10u);
    ASSERT_EQ(deep.IterationsAt(0), 1000u);
    ASSERT_THROWS(FractalShark::Cli::MovieSchedule(
                      HighPrecision("16"), "1.00000000000000000001", 10, 100, 2, 8, false),
                  FractalSharkSeriousException);
    FractalShark::Cli::MovieSchedule single(HighPrecision("1"), "2", 10, 100, 30, 8, false);
    ASSERT_EQ(single.FrameCount(), 1u);
    ASSERT_EQ(single.IterationsAt(0), 100u);
    FractalShark::Cli::MovieSchedule nearOne(
        HighPrecision("1.00000000000000000001"), "1.000000000000000000001", 10, 100, 0, 8, false);
    ASSERT_EQ(nearOne.FrameCount(), 11u);
    ASSERT_TRUE(nearOne.DepthAt(0) > 0);
    FractalShark::Cli::MovieSchedule steep(
        HighPrecision("16"), "2", 10, 100, 2, std::numeric_limits<double>::max(), false);
    ASSERT_TRUE(steep.IterationsAt(1) >= steep.IterationsAt(3));
}

TEST(MovieJob_RejectsUnsupportedFrameCounts)
{
    MovieTestDirectory directory;
    const auto config = directory.Config("video-gop-frames=3000\n");
    FractalShark::Cli::MovieJob job(directory.Path / "job", config);
    ASSERT_THROWS(
        job.InitializeProgress(static_cast<uint64_t>(std::numeric_limits<int>::max()) + 1, true, 0),
        FractalSharkSeriousException);
    const auto state = FractalShark::Cli::ReadMovieText(job.Directory() / "movie-state.ini");
    ASSERT_TRUE(state.find("\ntotal-frames=0\n") != std::string::npos);
    ASSERT_TRUE(state.find("\npercent-complete=unknown\n") != std::string::npos);
    job.InitializeProgress(10001, true, 0);
    ASSERT_EQ(job.Remaining(), 10001u);
    ASSERT_EQ(job.FramePath(8999).parent_path().filename().string(), "chunk_0000000002");
    ASSERT_EQ(job.FramePath(9000).parent_path().filename().string(), "chunk_0000000003");
    ASSERT_THROWS(
        FractalShark::Cli::MovieSchedule(HighPrecision("16"), "1.000000001", 10, 100, 2, 8, false),
        FractalSharkSeriousException);
}

TEST(MoviePng_Rgb16RoundingAndDimensionValidation)
{
    MovieTestDirectory directory;
    const auto path = directory.Path / "frame.png";
    WriteFrame(path, 16, 16, 7);
    const auto pixels = FractalShark::Cli::ReadMovieRgb8(path, 16, 16);
    for (size_t i = 0; i < pixels.size(); ++i) {
        const auto value = (i * 419 + 7 * 977) & 65535;
        ASSERT_EQ(pixels[i], (value + 128) / 257);
    }
    ASSERT_THROWS(FractalShark::Cli::ReadMovieRgb8(path, 8, 32), FractalSharkSeriousException);
    FractalShark::Cli::WriteMovieText(path, "broken png");
    ASSERT_THROWS(FractalShark::Cli::ReadMovieRgb8(path, 16, 16), FractalSharkSeriousException);
}

TEST(MovieRunner_CreateResumeAndRecoverMissingFrame)
{
    MovieTestDirectory directory;
    const auto config = directory.Config("video-gop-frames=2\nvideo-profile=png-only\n");
    const auto job = directory.Path / "job";
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, config, GpuMode::Disabled, UINT64_MAX, Settings), 0);
    std::filesystem::path frame;
    {
        FractalShark::Cli::MovieJob state(job, {});
        state.InitializeProgress(5, true, 0);
        ASSERT_EQ(state.Remaining(), 0u);
        ASSERT_EQ(state.Config().Values.at("video-profile"), "png-only");
        frame = state.FramePath(3);
        std::filesystem::remove(frame);
    }
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, Settings), 0);
    ASSERT_TRUE(std::filesystem::exists(frame));
    // Recover a malformed orphan after rewinding the newest progress record.
    {
        FractalShark::Cli::MovieJob state(job, {});
        state.InitializeProgress(5, true, 0);
        state.Rewind(3);
        FractalShark::Cli::WriteMovieText(state.FramePath(3), "incomplete PNG");
    }
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, config, GpuMode::Disabled, UINT64_MAX, Settings), 0);
}

TEST(MovieRunner_NativeReferenceReuseAfterRestart)
{
    MovieTestDirectory directory;
    const auto config = directory.Config("video-gop-frames=2\nvideo-profile=png-only\n");
    auto contents = FractalShark::Cli::ReadMovieText(config);
    contents.replace(contents.find("zoom=16"), 7, "zoom=1e40");
    contents.replace(contents.find("zoom-per-frame=2"), 16, "zoom-per-frame=1e20");
    FractalShark::Cli::WriteMovieText(config, contents);
    const auto job = directory.Path / "job";
    const auto referenceSettings = [](const FractalShark::Cli::MovieConfig &settings) {
        auto result = Settings(settings);
        result.Request.Algorithm =
            GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR);
        result.Request.Perturbation = RefOrbitCalc::PerturbationAlg::ST;
        return result;
    };
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, config, GpuMode::Disabled, UINT64_MAX, referenceSettings),
              0);
    const auto countMetadata = [&] {
        size_t count = 0;
        for (const auto &file : std::filesystem::directory_iterator(job)) {
            count += file.path().extension() == ".met" ? 1 : 0;
        }
        return count;
    };
    const auto count = countMetadata();
    ASSERT_TRUE(count > 0);
    std::string damagedMetadata;
    for (const auto &entry : std::filesystem::directory_iterator(job)) {
        if (entry.path().extension() == ".met") {
            damagedMetadata = FractalShark::Cli::ReadMovieText(entry.path());
            break;
        }
    }
    const auto damagedBegin = damagedMetadata.find("MaxIterationsPerPixel: ");
    ASSERT_TRUE(damagedBegin != std::string::npos);
    damagedMetadata.replace(damagedBegin,
                            damagedMetadata.find('\n', damagedBegin) - damagedBegin,
                            "MaxIterationsPerPixel: incomplete");
    FractalShark::Cli::WriteMovieText(job / "incomplete.met", damagedMetadata);
    {
        FractalShark::Cli::MovieJob state(job, {});
        state.InitializeProgress(3, true, 0);
        std::filesystem::remove(state.FramePath(2));
    }
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, referenceSettings), 0);
    ASSERT_EQ(countMetadata(), count + 1);
}

TEST(MovieRunner_SetupFailureReleasesJob)
{
    MovieTestDirectory directory;
    const auto config = directory.Config("video-profile=png-only\n");
    const auto job = directory.Path / "job";
    const auto failSetup =
        [](const FractalShark::Cli::MovieConfig &) -> FractalShark::Cli::MovieRenderSettings {
        throw FractalSharkSeriousException("Test setup failure");
    };
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, config, GpuMode::Disabled, UINT64_MAX, failSetup), 1);
    // The timing worker must have published the checkpoint and released the
    // job lock before the caller attempts to resume in the same process.
    ASSERT_TRUE(std::filesystem::is_regular_file(job / "movie-state.ini"));
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, Settings), 0);
}

TEST(MovieRunner_OrderlyStopAndResume)
{
    MovieTestDirectory directory;
    const auto config = directory.Config("video-gop-frames=2\nvideo-profile=png-only\n");
    const auto job = directory.Path / "job";
    const auto stopDuringSetup = [](const FractalShark::Cli::MovieConfig &settings) {
        // RunMovie installs its signal handler before invoking the factory.
        // Request a stop synchronously, avoiding timing-dependent thread races.
        std::raise(SIGINT);
        return Settings(settings);
    };
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, config, GpuMode::Disabled, UINT64_MAX, stopDuringSetup),
              130);
    {
        FractalShark::Cli::MovieJob state(job, {});
        state.InitializeProgress(5, true, 4);
        ASSERT_EQ(state.Remaining(), 5u);
    }
    ASSERT_EQ(FractalShark::Cli::RunMovie(job, {}, GpuMode::Disabled, UINT64_MAX, Settings), 0);
}

TEST(MovieJob_RejectsLegacyMetadataBeforeWriting)
{
    MovieTestDirectory directory;
    const auto configuration = directory.Config("");
    const auto jobPath = directory.Path / "job";
    std::filesystem::create_directory(jobPath);
    const auto legacy = jobPath / "progress.txt";
    FractalShark::Cli::WriteMovieText(legacy, "legacy checkpoint");
    ASSERT_THROWS(FractalShark::Cli::MovieJob(jobPath, configuration), FractalSharkSeriousException);
    ASSERT_EQ(FractalShark::Cli::ReadMovieText(legacy), "legacy checkpoint");
    ASSERT_FALSE(std::filesystem::exists(jobPath / "movie-state.ini"));
    ASSERT_FALSE(std::filesystem::exists(jobPath / "movie.lock"));
    ASSERT_FALSE(std::filesystem::exists(jobPath / "movie.ini"));
}

TEST(MovieJob_HeartbeatKeepsCheckpointAndElapsedTime)
{
    MovieTestDirectory directory;
    const auto configuration = directory.Config("");
    const auto jobPath = directory.Path / "job";
    const auto statePath = jobPath / "movie-state.ini";
    uint64_t persistedTime;
    uint64_t durableBytes;
    {
        FractalShark::Cli::MovieJob job(jobPath, configuration);
        job.InitializeProgress(2, true, 2.5L);
        const std::array<unsigned char, 300> unit{0, 0, 1, 0x26};
        FractalShark::Cli::MovieVideo video(job);
        video.Append(0, unit, true);
        video.Finish();
        durableBytes = job.VideoBytes();
        const auto committedWrite = std::filesystem::last_write_time(statePath);
        const auto elapsedTime = [](const std::string &state) {
            constexpr std::string_view Key = "\nactive-time-ms=";
            const auto offset = state.find(Key);
            ASSERT_TRUE(offset != std::string::npos);
            return std::stoull(state.substr(offset + Key.size()));
        };
        const auto committedTime = elapsedTime(FractalShark::Cli::ReadMovieText(statePath));

        // Wait for an idle heartbeat without doing any more render or video work.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::filesystem::last_write_time(statePath) == committedWrite &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        const auto state = FractalShark::Cli::ReadMovieText(statePath);
        persistedTime = elapsedTime(state);
        ASSERT_TRUE(persistedTime > committedTime);
        ASSERT_TRUE(state.find("\ncheckpointed-frames=1\n") != std::string::npos);
        ASSERT_TRUE(state.find("\nvideo-bytes=" + std::to_string(durableBytes) + '\n') !=
                    std::string::npos);
    }
    FractalShark::Cli::MovieJob job(jobPath, {});
    ASSERT_EQ(job.NextFrame(), 1u);
    ASSERT_EQ(job.VideoBytes(), durableBytes);
    ASSERT_EQ(job.LaDepth(), 2.5L);
    ASSERT_TRUE(job.ElapsedMilliseconds() >= persistedTime);
}

TEST(MovieVideo_TruncatesUncommittedTailAndPublishes)
{
    MovieTestDirectory directory;
    const auto configuration = directory.Config("video-gop-frames=2\n");
    const auto jobPath = directory.Path / "job";
    const auto partial = jobPath / "movie.ts.partial";
    const auto target = jobPath / "movie.ts";
    // Fake Annex B payload. This test exercises transport and commit logic on
    // hosted runners without loading CUDA or NVENC.
    const std::array<unsigned char, 300> unit{0, 0, 1, 0x26};
    uint64_t durableBytes;
    {
        FractalShark::Cli::MovieJob job(jobPath, configuration);
        CheckGeneratedMovieComments(FractalShark::Cli::ReadMovieText(jobPath / "movie.ini"));
        ASSERT_EQ(job.Config().Video.Hevc.PeakBitsPerSecond, 30'000'000u);
        ASSERT_EQ(job.Config().Video.Hevc.AverageBitsPerSecond, 20'000'000u);
        job.InitializeProgress(3, true, 0);
        ASSERT_THROWS(FractalShark::Cli::MovieJob(jobPath, configuration), std::system_error);
        FractalShark::Cli::MovieVideo video(job);
        ASSERT_THROWS(video.Append(0, unit, false), FractalSharkSeriousException);
        video.Append(0, unit, true);
        video.Finish();
        ASSERT_EQ(job.NextFrame(), 1u);
        durableBytes = job.VideoBytes();
        ASSERT_EQ(durableBytes % 188, 0u);
        const auto state = FractalShark::Cli::ReadMovieText(jobPath / "movie-state.ini");
        ASSERT_TRUE(state.find("\ntotal-frames=3\ncheckpointed-frames=1\npercent-complete=33.33\n") !=
                    std::string::npos);
        ASSERT_FALSE(std::filesystem::exists(target));
        video.Append(1, unit, false);
    }
    ASSERT_TRUE(std::filesystem::file_size(partial) > durableBytes);
    {
        FractalShark::Cli::MovieJob job(jobPath, {});
        ASSERT_EQ(job.NextFrame(), 1u);
        FractalShark::Cli::MovieVideo video(job);
        ASSERT_EQ(std::filesystem::file_size(partial), durableBytes);
        ASSERT_THROWS(video.Append(1, unit, false), FractalSharkSeriousException);
        video.Append(1, unit, true);
        video.Append(2, unit, true);
        video.Finish();
        ASSERT_EQ(job.Remaining(), 0u);
        ASSERT_EQ(std::filesystem::file_size(target), job.VideoBytes());
        ASSERT_FALSE(std::filesystem::exists(partial));
    }
    FractalShark::Cli::MovieJob job(jobPath, {});
    FractalShark::Cli::MovieVideo(job).Finish();
    ASSERT_EQ(job.NextFrame(), 3u);
    const auto state = FractalShark::Cli::ReadMovieText(jobPath / "movie-state.ini");
    ASSERT_TRUE(state.find("\ncheckpointed-frames=3\npercent-complete=100.00\n") != std::string::npos);
    const auto transport = FractalShark::Cli::ReadMovieText(target);
    unsigned accessUnits = 0;
    for (size_t offset = 0; offset < transport.size(); offset += 188) {
        const auto *packet = reinterpret_cast<const unsigned char *>(transport.data() + offset);
        ASSERT_EQ(packet[0], 0x47u);
        if ((packet[1] & 0x5f) == 0x41 && packet[2] == 0) {
            ++accessUnits;
        }
    }
    ASSERT_EQ(accessUnits, 3u);
}

TEST(MovieVideo_ResumesCustomDestinationAndPreservesCollision)
{
    MovieTestDirectory directory;
    const auto destination = directory.Path / "other drive";
    std::filesystem::create_directory(destination);
    const auto target = destination / FractalShark::Platform::ToFsPath(
                                          FractalShark::Platform::Utf8ToWide("zoom \xC3\xA9.ts"));
    const auto configuration = directory.Config(
        "video-output=" +
        FractalShark::Platform::WideToUtf8(FractalShark::Platform::FromFsPath(target)) + '\n');
    const auto jobPath = directory.Path / "job";
    const std::array<unsigned char, 300> unit{0, 0, 1, 0x26};
    std::filesystem::path partial;
    uint64_t durableBytes;
    {
        FractalShark::Cli::MovieJob job(jobPath, configuration);
        job.InitializeProgress(2, true, 0);
        FractalShark::Cli::MovieVideo video(job);
        partial = job.StagingVideoPath();
        ASSERT_EQ(partial.parent_path(), std::filesystem::canonical(destination));
        const auto state = FractalShark::Cli::ReadMovieText(jobPath / "movie-state.ini");
        ASSERT_TRUE(state.find("\nstaging-filename=" + partial.filename().string() + '\n') !=
                    std::string::npos);
        video.Append(0, unit, true);
        video.Finish();
        durableBytes = job.VideoBytes();
        std::ofstream torn(partial, std::ios::binary | std::ios::app);
        torn << "interrupted write";
    }
    {
        FractalShark::Cli::MovieJob job(jobPath, {});
        ASSERT_EQ(job.NextFrame(), 1u);
        ASSERT_EQ(job.StagingVideoPath(), partial);
        FractalShark::Cli::MovieVideo video(job);
        ASSERT_EQ(std::filesystem::file_size(partial), durableBytes);
        video.Append(1, unit, true);
        FractalShark::Cli::WriteMovieText(target, "unrelated file");
        ASSERT_THROWS(video.Finish(), std::system_error);
        ASSERT_EQ(FractalShark::Cli::ReadMovieText(target), "unrelated file");
        ASSERT_EQ(std::filesystem::file_size(partial), job.VideoBytes());
    }
    ASSERT_THROWS(FractalShark::Cli::MovieJob(directory.Path / "new job", configuration),
                  FractalSharkSeriousException);
    std::filesystem::remove(target);
    FractalShark::Cli::MovieJob job(jobPath, {});
    FractalShark::Cli::MovieVideo(job).Finish();
    ASSERT_EQ(std::filesystem::file_size(target), job.VideoBytes());
    ASSERT_FALSE(std::filesystem::exists(partial));
}

} // namespace FractalShark::Tests
