#include "AbortMonitor.h"
#include "Environment.h"
#include "FractalSaveThreadPool.h"
#include "FractalSharkGpuLib/GpuSaveEncoder.h"
#include "PngParallelSave.h"
#include "RenderThreadPool.h"
#include "RenderToPng.h"
#include "TestFramework.h"
#include "WPngImage/lodepng.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Only the integration fixture needs to hold the encoder lease before submitting a save.
// This keeps scheduling controls out of Fractal's public interface.
namespace FractalShark::Tests {

class FractalSaveTestAccess {
public:
    static std::unique_ptr<PngParallelSave>
    CreateSave(Fractal &fractal,
               PngParallelSave::EncoderBackend backend,
               const std::filesystem::path &path,
               bool copyTheIters)
    {
        return fractal.CreateSaveTask(PngParallelSave::Type::PngImg,
                                      backend,
                                      path.wstring(),
                                      copyTheIters,
                                      SaveOverwritePolicy::SkipExisting);
    }

    static int
    Export(Fractal &fractal, const std::filesystem::path &path, size_t side)
    {
        return fractal.SaveSquareFractal(path.wstring(), SaveOverwritePolicy::ReplaceExisting, side);
    }

    static FractalSaveThreadPool &
    GetPool(Fractal &fractal)
    {
        return *fractal.m_SavePool;
    }

    static bool
    BuffersMatch(Fractal &fractal)
    {
        std::lock_guard lock(fractal.m_ItersMemoryStorageLock);
        for (const auto &buffer : fractal.m_ItersMemoryStorage) {
            if (buffer.GetIterType() != fractal.GetIterType() ||
                buffer.m_OutputWidth != fractal.GetRenderWidth() ||
                buffer.m_OutputHeight != fractal.GetRenderHeight() ||
                buffer.m_Antialiasing != fractal.GetGpuAntialiasing()) {
                return false;
            }
        }
        return true;
    }
};

namespace {

class PngSaveDirectory {
public:
    PngSaveDirectory()
        : m_Path(std::filesystem::temp_directory_path() /
                 ("fractalshark-png-save-" + std::to_string(FractalShark::Platform::CurrentProcessId())))
    {
        std::filesystem::create_directory(m_Path);
    }
    ~PngSaveDirectory()
    {
        std::error_code error;
        for (const auto &file : m_Files) {
            std::filesystem::remove(file, error);
        }
        std::filesystem::remove(m_Path, error);
    }
    std::filesystem::path
    File(const std::wstring &name)
    {
        const auto path = m_Path / FractalShark::Platform::ToFsPath(name);
        std::error_code error;
        std::filesystem::remove(path, error);
        m_Files.push_back(path);
        return path;
    }

private:
    std::filesystem::path m_Path;
    std::vector<std::filesystem::path> m_Files;
};

std::vector<unsigned char>
DecodeSavedPng(const std::filesystem::path &path, unsigned expectedWidth, unsigned expectedHeight)
{
    ASSERT_TRUE(std::filesystem::is_regular_file(path));
    std::ifstream input(path, std::ios::binary);
    const std::vector<unsigned char> encoded{std::istreambuf_iterator<char>(input),
                                             std::istreambuf_iterator<char>()};
    std::vector<unsigned char> decoded;
    unsigned width = 0;
    unsigned height = 0;
    ASSERT_EQ(lodepng::decode(decoded, width, height, encoded, LCT_RGBA, 16), 0u);
    ASSERT_EQ(width, expectedWidth);
    ASSERT_EQ(height, expectedHeight);
    return decoded;
}

std::vector<unsigned char>
SaveCpuOracle(Fractal &fractal, const std::filesystem::path &path)
{
    auto save =
        FractalSaveTestAccess::CreateSave(fractal, PngParallelSave::EncoderBackend::Cpu, path, true);
    ASSERT_TRUE(save->Run().Succeeded());
    return DecodeSavedPng(path,
                          static_cast<unsigned>(fractal.GetRenderWidth()),
                          static_cast<unsigned>(fractal.GetRenderHeight()));
}

void
CheckQueuedPngCounts()
{
    // Exercise both consumers of the counts-only GPU transfer on a grid
    // whose padded device stride differs from the output width.
    PngSaveDirectory directory;
    constexpr unsigned width = 23;
    constexpr unsigned height = 15;
    Fractal fractal{width, height, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    for (const auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        fractal.SetIterType(bits);
        fractal.ResetDimensions(width, height, 3);
        fractal.SetNumIterations<uint64_t>(97);
        fractal.ForceRecalc();
        fractal.CalcFractal(true);
        const auto direct = directory.File(L"direct.png");
        ASSERT_EQ(fractal.SaveCurrentFractal(direct.wstring(), true, SaveOverwritePolicy::SkipExisting),
                  0);
        ASSERT_TRUE(fractal.CleanupThreads(true));
        const auto queued = directory.File(L"queued.png");
        auto completion = fractal.EnqueueRenderToPng(
            "queued count readback",
            [](Fractal &target) { target.ForceRecalc(); },
            queued.wstring(),
            SaveOverwritePolicy::SkipExisting,
            [] { return false; });
        ASSERT_TRUE(completion.get().Outcome == SaveOutcome::Written);
        fractal.GetRenderPool()->Drain();
        ASSERT_TRUE(DecodeSavedPng(queued, width, height) == DecodeSavedPng(direct, width, height));
    }
}

void
CheckIsolatedExport(GpuMode mode, RenderAlgorithmEnum algorithm)
{
    PngSaveDirectory directory;
    Fractal fractal{27, 15, nullptr, false, UINT64_MAX, true, mode};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(algorithm)));
    fractal.ResetDimensions(27, 15, 1);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);
    const auto original = SaveCpuOracle(fractal, directory.File(L"original.png"));
    const auto *counts = fractal.GetCurIters().GetIters<uint32_t>();

    // Keep the window's completed image while changing the next calculation.
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.SetNumIterations<uint64_t>(121);
    fractal.ResetDimensions(31, 17, 2);
    const auto view = fractal.GetPtz();
    const auto square = directory.File(L"square.png");
    constexpr unsigned side = 37;
    AbortMonitor abort{false};
    abort.SetStopCalculating(true);
    const auto cancelled = FractalSaveTestAccess::Export(fractal, square, side);
    abort.ResetStopCalculating();
    ASSERT_TRUE(cancelled != 0 && !std::filesystem::exists(square));
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    ASSERT_EQ(FractalSaveTestAccess::Export(fractal, square, side), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    const auto pixels = DecodeSavedPng(square, side, side);
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    ASSERT_EQ(fractal.GetCompletedView()->NumIterations, IterTypeFull{64});
    ASSERT_TRUE(fractal.GetChangedIterations() && fractal.GetChangedScrn());
    ASSERT_TRUE(fractal.GetMinX() == view.GetMinX() && fractal.GetMaxX() == view.GetMaxX());
    ASSERT_TRUE(fractal.GetMinY() == view.GetMinY() && fractal.GetMaxY() == view.GetMaxY());
    ASSERT_TRUE(FractalSaveTestAccess::BuffersMatch(fractal));
    const auto current = directory.File(L"current.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(current.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(DecodeSavedPng(current, 27, 15) == original);

    fractal.EnqueuePaletteRecolor("export recolor", [](Fractal &f) { f.RotateFractalPalette(17); })
        .Wait();
    fractal.GetRenderPool()->Drain();
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    const auto recolored = directory.File(L"recolored.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(recolored.wstring(), true, SaveOverwritePolicy::SkipExisting),
              0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(DecodeSavedPng(recolored, 27, 15) != original);

    // Basic has no palette table. Compare the PNG samples directly to the
    // displayed grayscale, including the retained 32-bit limit.
    fractal
        .EnqueuePaletteRecolor("grayscale",
                               [](Fractal &f) { f.UsePaletteType(FractalPaletteType::Basic); })
        .Wait();
    fractal.GetRenderPool()->Drain();
    const auto basic = directory.File(L"basic.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(basic.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    const auto gray = DecodeSavedPng(basic, 27, 15);
    const auto *colors = fractal.GetCurIters().m_RoundedOutputColorMemory.get();
    constexpr size_t rgba16Bytes = 8;
    for (size_t i = 0; i < gray.size() / rgba16Bytes; ++i) {
        const size_t offset = i * rgba16Bytes;
        const auto red = static_cast<uint16_t>((gray[offset] << 8) | gray[offset + 1]);
        ASSERT_EQ(red, colors[i].r);
    }
    const auto failed = square / "unwritable.png";
    ASSERT_EQ(FractalSaveTestAccess::Export(fractal, failed, side), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_FALSE(std::filesystem::is_regular_file(failed));
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);

    // Compare against an independent direct calculation of the requested view.
    fractal.ResetFractalPalette();
    fractal.UsePaletteType(FractalPaletteType::Default);
    fractal.ResetDimensions(side, side, 2);
    fractal.CalcFractal(true);
    ASSERT_TRUE(SaveCpuOracle(fractal, directory.File(L"expected.png")) == pixels);
}

TEST(PngSave_IsolatedSquareExport)
{
    CheckIsolatedExport(GpuMode::Disabled, RenderAlgorithmEnum::Cpu64);
}

void
CheckSnapshotsAndResize()
{
    PngSaveDirectory directory;
    Fractal fractal{17, 11, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    ASSERT_FALSE(fractal.RequiresUseLocalColor());
    for (const auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        for (uint32_t aa = 1; aa <= 4; ++aa) {
            fractal.GetRenderPool()->Drain();
            fractal.SetIterType(bits);
            const unsigned width = 17 + 2 * aa;
            const unsigned height = 11 + 2 * aa;
            fractal.ResetDimensions(width, height, aa);
            fractal.SetNumIterations<uint64_t>(64);
            fractal.CalcFractal(true);
            const auto expected = SaveCpuOracle(fractal, directory.File(L"oracle.png"));
            const auto copied = directory.File(L"copied.png");
            ASSERT_EQ(
                fractal.SaveCurrentFractal(copied.wstring(), true, SaveOverwritePolicy::SkipExisting),
                0);
            ASSERT_TRUE(fractal.CleanupThreads(true));
            ASSERT_TRUE(DecodeSavedPng(copied, width, height) == expected);
            ASSERT_FALSE(fractal.CleanupThreads(false));
            const auto moved = directory.File(L"moved.png");
            ASSERT_EQ(
                fractal.SaveCurrentFractal(moved.wstring(), false, SaveOverwritePolicy::SkipExisting),
                0);
            ASSERT_TRUE(fractal.CleanupThreads(true));
            ASSERT_TRUE(DecodeSavedPng(moved, width, height) == expected);
            ASSERT_FALSE(fractal.CleanupThreads(true));
        }
    }
}

void
CheckRenderPoolSnapshot()
{
    PngSaveDirectory directory;
    Fractal fractal{23, 15, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetNumIterations<uint32_t>(128);
    fractal.CalcFractal(true);
    const auto original = SaveCpuOracle(fractal, directory.File(L"original.png"));
    fractal.EnqueueCommand("PNG save fixture", [](Fractal &target) {
        target.View(0, false);
        target.SetNumIterations<uint32_t>(16);
    });
    fractal.GetRenderPool()->Drain();
    const auto expected = SaveCpuOracle(fractal, directory.File(L"pool-oracle.png"));
    ASSERT_TRUE(expected != original);
    const auto output = directory.File(L"pool.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(
                  FractalShark::Platform::FromFsPath(output), true, SaveOverwritePolicy::SkipExisting),
              0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(DecodeSavedPng(output, 23, 15) == expected);
    ASSERT_FALSE(fractal.CleanupThreads(true));
}

void
CheckRotatedSnapshots()
{
    PngSaveDirectory directory;
    const auto customPath = directory.File(L"palette.map");
    {
        std::ofstream output(customPath);
        output << "12 231 44\n255 7 193\n0 41 255\n";
        ASSERT_TRUE(static_cast<bool>(output));
    }
    Fractal fractal{23, 15, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.LoadCustomPalette(customPath);
    for (const auto bits : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        for (uint32_t aa = 1; aa <= 4; ++aa) {
            fractal.GetRenderPool()->Drain();
            fractal.SetIterType(bits);
            fractal.ResetDimensions(23, 15, aa);
            fractal.SetNumIterations<uint64_t>(97);
            fractal.CalcFractal(true);
            for (const auto type : {FractalPaletteType::Default, FractalPaletteType::Custom}) {
                fractal.UsePaletteType(type);
                fractal.ResetFractalPalette();
                fractal.SetPaletteAuxDepth(0);
                const auto unrotated = SaveCpuOracle(fractal, directory.File(L"unrotated.png"));
                fractal.RotateFractalPalette(37);
                fractal.SetPaletteAuxDepth(2);
                const auto cpuPath = directory.File(L"rotated-cpu.png");
                const auto gpuPath = directory.File(L"rotated-gpu.png");
                auto cpu = FractalSaveTestAccess::CreateSave(
                    fractal, PngParallelSave::EncoderBackend::Cpu, cpuPath, true);
                auto gpu = FractalSaveTestAccess::CreateSave(
                    fractal, PngParallelSave::EncoderBackend::Gpu, gpuPath, true);
                // Both saves must use captured settings even if the renderer currently has newer ones.
                fractal.RotateFractalPalette(11);
                fractal.SetPaletteAuxDepth(1);
                ASSERT_TRUE(cpu->Run().Succeeded());
                ASSERT_TRUE(gpu->Run().Succeeded());
                const auto expected = DecodeSavedPng(cpuPath, 23, 15);
                ASSERT_TRUE(expected != unrotated);
                ASSERT_TRUE(DecodeSavedPng(gpuPath, 23, 15) == expected);
            }
        }
    }
}

void
CheckBackgroundAndWriteErrors()
{
    PngSaveDirectory directory;
    Fractal fractal{19, 13, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    RenderRequest request;
    request.Width = 19;
    request.Height = 13;
    request.ViewSource = RenderRequest::ViewSourceKind::Builtin;
    request.BuiltinView = 0;
    request.Iterations = 64;
    request.Antialiasing = 2;
    request.Algorithm = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO);
    request.PngCompletion = PngCompletionMode::Background;
    const auto output = directory.File(L"frame.with-dots-\u03bb.png");
    request.OutPngBasename = FractalShark::Platform::FromFsPath(output);
    std::string error;
    ASSERT_EQ(RenderToPng(request, fractal, &error), 0);
    ASSERT_FALSE(fractal.RequiresUseLocalColor());
    ASSERT_TRUE(fractal.CleanupThreads(true));
    const auto expected = DecodeSavedPng(output, 19, 13);
    ASSERT_FALSE(fractal.CleanupThreads(true));
    ASSERT_EQ(fractal.SaveCurrentFractal(output.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(DecodeSavedPng(output, 19, 13) == expected);
    request.OutPngBasename = directory.File(L"missing-parent").wstring() + L"/frame.png";
    ASSERT_EQ(RenderToPng(request, fractal, &error), 0);
    ASSERT_TRUE(error.empty());
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_FALSE(std::filesystem::exists(std::filesystem::path(request.OutPngBasename)));

    // Batch mode keeps the GPU save asynchronous but receives this image's failure.
    std::future<SaveResult> completion;
    std::ostringstream outputLog;
    ASSERT_EQ(RenderToPng(request, fractal, &error, outputLog, &completion), 0);
    ASSERT_TRUE(error.empty());
    ASSERT_TRUE(completion.valid());
    fractal.CleanupThreads(true);
    ASSERT_TRUE(completion.get().Outcome == SaveOutcome::Failed);

    request.PngCompletion = PngCompletionMode::Wait;
    // Wait drains saves and reports the worker's failure to the requesting caller.
    ASSERT_EQ(RenderToPng(request, fractal, &error), 1);
    ASSERT_TRUE(error.find("could not write PNG file") != std::string::npos);
    ASSERT_TRUE(error.find("missing-parent") != std::string::npos);
    ASSERT_FALSE(std::filesystem::exists(std::filesystem::path(request.OutPngBasename)));
    ASSERT_FALSE(fractal.CleanupThreads(true));

    // A failed worker write must not retain the encoder lease. Wait mode returns only after
    // the following valid save has been written, using the same reusable GPU workspace.
    const auto recovered = directory.File(L"recovered.png");
    request.OutPngBasename = recovered.wstring();
    request.PngCompletion = PngCompletionMode::Wait;
    ASSERT_EQ(RenderToPng(request, fractal, &error), 0);
    ASSERT_TRUE(DecodeSavedPng(recovered, 19, 13) == expected);
    ASSERT_FALSE(fractal.CleanupThreads(true));

    // Selecting a CPU algorithm on this same instance still queues the CPU save worker.
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.CalcFractal(true);
    const auto cpuOutput = directory.File(L"cpu.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(cpuOutput.wstring(), true, SaveOverwritePolicy::SkipExisting),
              0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    DecodeSavedPng(cpuOutput, 19, 13);
}

void
CheckAsyncSubmissionAndRenderOverlap()
{
    PngSaveDirectory directory;
    Fractal fractal{31, 19, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetNumIterations<uint32_t>(128);
    fractal.CalcFractal(true);
    const auto original = SaveCpuOracle(fractal, directory.File(L"original.png"));
    const auto copied = directory.File(L"queued-copy.png");

    std::packaged_task<std::future<SaveResult>()> submit([&] {
        return fractal.SaveCurrentFractalWithResult(
            copied.wstring(), true, SaveOverwritePolicy::SkipExisting);
    });
    auto submitted = submit.get_future();
    std::jthread submitter;
    bool returnedWhileBlocked = false;
    bool pendingWhileBlocked = false;
    {
        const auto lease = FractalSaveTestAccess::GetPool(fractal).AcquireGpuEncoding();
        submitter = std::jthread(std::move(submit));
        returnedWhileBlocked = submitted.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        if (returnedWhileBlocked) {
            pendingWhileBlocked = !std::filesystem::exists(copied) && !fractal.CleanupThreads(false);
            // The queued save owns its iterations and palette, so render-pool work can publish
            // a different frame while its GPU encoding is deliberately held back.
            fractal.EnqueueCommand("render while PNG is queued", [](Fractal &target) {
                target.RotateFractalPalette(37);
                target.SetPaletteAuxDepth(2);
                target.SetNumIterations<uint32_t>(16);
            });
            fractal.GetRenderPool()->Drain();
        }
    }
    // Always release the gate and join before asserting, including a synchronous regression.
    submitter.join();
    auto completion = submitted.get();
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(completion.get().Outcome == SaveOutcome::Written);
    ASSERT_TRUE(returnedWhileBlocked);
    ASSERT_TRUE(pendingWhileBlocked);
    ASSERT_TRUE(DecodeSavedPng(copied, 31, 19) == original);

    const auto next = SaveCpuOracle(fractal, directory.File(L"next-oracle.png"));
    ASSERT_TRUE(next != original);
    const auto moved = directory.File(L"queued-move.png");
    const auto secondCopy = directory.File(L"second-copy.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(secondCopy.wstring(), true, SaveOverwritePolicy::SkipExisting),
              0);
    ASSERT_EQ(fractal.SaveCurrentFractal(moved.wstring(), false, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CalcFractal(true);
    // Resize uses the existing CPU save drain, including returning the moved buffer.
    fractal.ResetDimensions(29, 17, 2);
    fractal.CalcFractal(true);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(DecodeSavedPng(secondCopy, 31, 19) == next);
    ASSERT_TRUE(DecodeSavedPng(moved, 31, 19) == next);
    const auto resized = directory.File(L"resized.png");
    const auto resizedOracle = SaveCpuOracle(fractal, directory.File(L"resized-oracle.png"));
    ASSERT_EQ(fractal.SaveCurrentFractal(resized.wstring(), false, SaveOverwritePolicy::SkipExisting),
              0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    ASSERT_TRUE(DecodeSavedPng(resized, 29, 17) == resizedOracle);
}

void
CheckShutdownCompletesSave()
{
    PngSaveDirectory directory;
    const auto output = directory.File(L"shutdown.png");
    std::vector<unsigned char> expected;
    {
        Fractal fractal{23, 15, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
        fractal.GetRenderPool()->Drain();
        fractal.View(0, false);
        ASSERT_TRUE(
            fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
        fractal.SetNumIterations<uint32_t>(64);
        fractal.CalcFractal(true);
        expected = SaveCpuOracle(fractal, directory.File(L"oracle.png"));
        ASSERT_EQ(fractal.SaveCurrentFractal(output.wstring(), false, SaveOverwritePolicy::SkipExisting),
                  0);
    }
    ASSERT_TRUE(DecodeSavedPng(output, 23, 15) == expected);
}

void
CheckWorkspaceReuseAndFailureRecovery()
{
    PngSaveDirectory directory;
    Fractal fractal{61, 35, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.ResetDimensions(61, 35, 2);
    fractal.SetNumIterations<uint64_t>(97);
    fractal.CalcFractal(true);
    const auto firstOracle = SaveCpuOracle(fractal, directory.File(L"reuse-first-oracle.png"));
    const auto first = directory.File(L"reuse-first.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(first.wstring(), true, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(DecodeSavedPng(first, 61, 35) == firstOracle);

    auto &pool = FractalSaveTestAccess::GetPool(fractal);
    size_t capacity = 0;
    {
        const auto lease = pool.AcquireGpuEncoding();
        auto &encoder = lease.GetEncoder();
        capacity = encoder.GetWorkspaceBytes();
        ASSERT_TRUE(capacity > 0);
        std::vector<unsigned char> bytes{1, 2, 3};
        // A rejected input must clear stale output and leave this same context usable.
        ASSERT_NE(encoder.Encode<uint64_t>(nullptr,
                                           1,
                                           1,
                                           1,
                                           1,
                                           97,
                                           fractal.GetPalette().GetCurrentPalInterleaved(),
                                           fractal.GetPalette().GetCurrentNumColors(),
                                           0,
                                           PaletteMapping{},
                                           static_cast<uint64_t>(INT64_MAX - 1),
                                           bytes),
                  0u);
        ASSERT_TRUE(bytes.empty());
        ASSERT_EQ(encoder.GetWorkspaceBytes(), capacity);
    }

    fractal.ResetDimensions(23, 15, 1);
    fractal.CalcFractal(true);
    const auto nextOracle = SaveCpuOracle(fractal, directory.File(L"reuse-next-oracle.png"));
    const auto next = directory.File(L"reuse-next.png");
    ASSERT_EQ(fractal.SaveCurrentFractal(next.wstring(), false, SaveOverwritePolicy::SkipExisting), 0);
    fractal.CleanupThreads(true);
    ASSERT_TRUE(DecodeSavedPng(next, 23, 15) == nextOracle);
    {
        const auto lease = pool.AcquireGpuEncoding();
        // Smaller frames retain the complete save workspace, not only compression scratch.
        ASSERT_EQ(lease.GetEncoder().GetWorkspaceBytes(), capacity);
    }
}

void
CheckControlledStorageChanges()
{
    PngSaveDirectory directory;
    Fractal fractal{19, 13, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);
    const auto expected = SaveCpuOracle(fractal, directory.File(L"controlled-oracle.png"));
    const auto path = directory.File(L"controlled.png");
    std::atomic<bool> entered{false}, finished{false};
    int submissionCode = 0;
    std::jthread mutation;
    bool waited = false;
    {
        const auto lease = FractalSaveTestAccess::GetPool(fractal).AcquireGpuEncoding();
        submissionCode =
            fractal.SaveCurrentFractal(path.wstring(), false, SaveOverwritePolicy::SkipExisting);
        mutation = std::jthread([&] {
            entered.store(true);
            entered.notify_one();
            fractal.SetIterType(IterTypeEnum::Bits64);
            fractal.ResetDimensions(23, 17, 3);
            finished.store(true);
        });
        entered.wait(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        waited = !fractal.CleanupThreads(false) && !finished.load();
    }
    // Release the lease and join before assertions, so a failing predicate cannot deadlock cleanup.
    mutation.join();
    ASSERT_TRUE(waited);
    ASSERT_EQ(submissionCode, 0);
    ASSERT_TRUE(DecodeSavedPng(path, 19, 13) == expected);
    ASSERT_TRUE(FractalSaveTestAccess::BuffersMatch(fractal));
    ASSERT_TRUE(fractal.GetIterType() == IterTypeEnum::Bits64);
    ASSERT_EQ(fractal.GetGpuAntialiasing(), uint32_t{3});
}

void
CheckTypedSaturationAndValidation()
{
    PngSaveDirectory directory;
    FractalSaveThreadPool pool(2, [] { return uint32_t{0}; });
    const std::vector<Color16> palette{
        {1000, 2000, 3000, 65535}, {4000, 5000, 6000, 65535}, {7000, 8000, 9000, 65535}};
    for (auto type : {IterTypeEnum::Bits32, IterTypeEnum::Bits64}) {
        for (size_t aa = 1; aa <= 4; ++aa) {
            ItersMemoryContainer iterations(type, 3, 5, aa);
            for (size_t y = 0; y < iterations.m_Height; ++y) {
                for (size_t x = 0; x < iterations.m_Width; ++x) {
                    iterations.SetItersArrayValSlow(x, y, (x + y) % 5);
                }
            }
            for (const auto mapping : {PaletteMapping{UINT64_MAX}, PaletteMapping{2, 1, 3}}) {
                const auto cpuPath = directory.File(L"saturation-cpu.png");
                const auto gpuPath = directory.File(L"saturation-gpu.png");
                PngParallelSave cpu(PngParallelSave::Type::PngImg,
                                    PngParallelSave::EncoderBackend::Cpu,
                                    cpuPath.wstring(),
                                    SaveOverwritePolicy::ReplaceExisting,
                                    iterations,
                                    true,
                                    4,
                                    mapping,
                                    1,
                                    100,
                                    palette,
                                    pool,
                                    {});
                PngParallelSave gpu(PngParallelSave::Type::PngImg,
                                    PngParallelSave::EncoderBackend::Gpu,
                                    gpuPath.wstring(),
                                    SaveOverwritePolicy::ReplaceExisting,
                                    iterations,
                                    true,
                                    4,
                                    mapping,
                                    1,
                                    100,
                                    palette,
                                    pool,
                                    {});
                ASSERT_TRUE(cpu.Run().Succeeded());
                ASSERT_TRUE(gpu.Run().Succeeded());
                ASSERT_TRUE(DecodeSavedPng(cpuPath, 3, 5) == DecodeSavedPng(gpuPath, 3, 5));
            }
        }
    }
    for (auto backend : {PngParallelSave::EncoderBackend::Cpu, PngParallelSave::EncoderBackend::Gpu}) {
        for (unsigned invalid = 0; invalid < 3; ++invalid) {
            ItersMemoryContainer iterations(IterTypeEnum::Bits32, 3, 5, 1);
            if (invalid == 0) {
                iterations.m_Antialiasing = 5;
            } else if (invalid == 1) {
                iterations.m_RoundedWidth = SIZE_MAX;
            } else {
                iterations.m_RoundedTotal = SIZE_MAX;
            }
            const auto path = directory.File(L"invalid-snapshot.png");
            PngParallelSave save(PngParallelSave::Type::PngImg,
                                 backend,
                                 path.wstring(),
                                 SaveOverwritePolicy::ReplaceExisting,
                                 iterations,
                                 false,
                                 4,
                                 PaletteMapping{0},
                                 1,
                                 100,
                                 palette,
                                 pool,
                                 {});
            const auto result = save.Run();
            ASSERT_TRUE(result.Outcome == SaveOutcome::Failed);
            ASSERT_TRUE(!result.Diagnostic.empty());
            ASSERT_FALSE(std::filesystem::exists(path));
        }
    }
}

void
CheckReplacementBehavior()
{
    PngSaveDirectory directory;
    Fractal fractal{19, 13, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    fractal.View(0, false);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);
    const auto path = directory.File(L"replace.png");
    const auto save = [&](SaveOverwritePolicy policy) {
        ASSERT_EQ(fractal.SaveCurrentFractal(path.wstring(), true, policy), 0);
        fractal.CleanupThreads(true);
    };
    save(SaveOverwritePolicy::SkipExisting);
    const auto original = DecodeSavedPng(path, 19, 13);
    fractal.RotateFractalPalette(17);
    save(SaveOverwritePolicy::SkipExisting);
    ASSERT_TRUE(DecodeSavedPng(path, 19, 13) == original);
    const auto expected = SaveCpuOracle(fractal, directory.File(L"replacement-oracle.png"));
    ASSERT_TRUE(expected != original);
    save(SaveOverwritePolicy::ReplaceExisting);
    ASSERT_TRUE(DecodeSavedPng(path, 19, 13) == expected);
}

// The production size requires several GiB of both device and host memory.
// Exercise it explicitly without making it a requirement for smaller GPUs.
void
CheckProductionExport()
{
    PngSaveDirectory directory;
    Fractal fractal{31, 19, nullptr, false, UINT64_MAX, true, GpuMode::Auto};
    fractal.GetRenderPool()->Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Gpu1x32)));
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(31, 19, 1);
    fractal.SetNumIterations<uint32_t>(32);
    fractal.CalcFractal(true);
    const auto *counts = fractal.GetCurIters().GetIters<uint32_t>();
    const auto path = directory.File(L"large.png");
    ASSERT_EQ(fractal.SaveHiResFractal(path.wstring(), SaveOverwritePolicy::ReplaceExisting), 0);
    ASSERT_TRUE(fractal.CleanupThreads(true));
    // Read only the IHDR dimensions to avoid decoding a second 16K image.
    std::ifstream input(path, std::ios::binary);
    input.seekg(16);
    unsigned char dimensions[8]{};
    ASSERT_TRUE(static_cast<bool>(input.read(reinterpret_cast<char *>(dimensions), sizeof(dimensions))));
    // Both 32-bit big-endian values must be 0x00004000 (16,384).
    for (size_t i = 0; i < sizeof(dimensions); ++i)
        ASSERT_EQ(static_cast<unsigned>(dimensions[i]), i % 4 == 2 ? 0x40u : 0u);
    fractal.EnqueuePaletteRecolor("16K export recolor", [](Fractal &f) { f.UsePalette(6); }).Wait();
    fractal.GetRenderPool()->Drain();
    ASSERT_TRUE(fractal.GetCurIters().GetIters<uint32_t>() == counts);
    ASSERT_TRUE(FractalSaveTestAccess::BuffersMatch(fractal));
}

const bool registered = [] {
    if (Platform::EnvironmentVariable("FRACTALSHARK_TEST_16K"))
        TestFramework::RegisterCase(
            "CudaPngSave_ProductionExport", CheckProductionExport, true, "", false);
    TestFramework::RegisterCase("CudaPngSave_QueuedCounts", CheckQueuedPngCounts, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_IsolatedSquareExport",
        [] { CheckIsolatedExport(GpuMode::Auto, RenderAlgorithmEnum::Gpu1x32); },
        true,
        "",
        false);
    TestFramework::RegisterCase(
        "CudaPngSave_ReplacementBehavior", CheckReplacementBehavior, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_TypedSaturationAndValidation", CheckTypedSaturationAndValidation, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_ControlledStorageChanges", CheckControlledStorageChanges, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_SnapshotsAndResize", CheckSnapshotsAndResize, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_RenderPoolSnapshot", CheckRenderPoolSnapshot, true, "", false);
    TestFramework::RegisterCase(
        "CudaPngSave_BackgroundAndWriteErrors", CheckBackgroundAndWriteErrors, true, "", false);
    TestFramework::RegisterCase("CudaPngSave_RotatedSnapshots", CheckRotatedSnapshots, true, "", false);
    TestFramework::RegisterCase("CudaPngSave_AsyncSubmissionAndRenderOverlap",
                                CheckAsyncSubmissionAndRenderOverlap,
                                true,
                                "",
                                false);
    TestFramework::RegisterCase(
        "CudaPngSave_ShutdownCompletesSave", CheckShutdownCompletesSave, true, "", false);
    TestFramework::RegisterCase("CudaPngSave_WorkspaceReuseAndFailureRecovery",
                                CheckWorkspaceReuseAndFailureRecovery,
                                true,
                                "",
                                false);
    return true;
}();

} // namespace

} // namespace FractalShark::Tests
