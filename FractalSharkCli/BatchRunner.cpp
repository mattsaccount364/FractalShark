#include "stdafx.h"

#include "BatchFile.h"
#include "CliArguments.h"
#include "ConsoleLog.h"
#include "RenderThreadPool.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>

namespace FractalShark::Cli {

void
ResetBatchRenderSettings(Fractal &fractal)
{
    fractal.GetRenderPool()->Drain();
    fractal.ResetNumIterations();
    fractal.ResetDimensions(SIZE_MAX, SIZE_MAX, 1);
    fractal.DefaultCompressionErrorExp(Fractal::CompressionError::Low);
    fractal.DefaultCompressionErrorExp(Fractal::CompressionError::Intermediate);
    fractal.GetLAParameters() = LAParameters{};
    fractal.SetOrbitStorage({});
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::HierarchicalReturnMap);
    fractal.SetFailOnHierarchicalRestart(true);
    if (fractal.GetPaletteType() != FractalPaletteType::Default) {
        fractal.UsePaletteType(FractalPaletteType::Default);
    }
    if (fractal.GetPaletteDepth() != FractalPalette::DefaultPaletteDepth) {
        fractal.UsePalette(static_cast<int>(FractalPalette::DefaultPaletteDepth));
    }
}

PendingBatchResult
ExecuteBatchImage(const std::vector<std::string> &arguments,
                  Fractal &fractal,
                  int defaultWidth,
                  int defaultHeight,
                  uint64_t commitCapBytes,
                  bool serverMode)
{
    const auto started = std::chrono::steady_clock::now();
    PendingBatchResult pending;
    auto &result = pending.Result;
    std::ostringstream output;
    std::ostringstream errors;
    CliArgs args;
    try {
        if (!ParseArgs(arguments, args, errors)) {
            result.Response.Status = 2;
        } else {
            std::string validationError;
            if (!ValidateRenderArgs(args, validationError, false)) {
                errors << "error: " << validationError << "\n";
                result.Response.Status = 2;
            } else if (serverMode && args.GpuRuntimeMode == GpuMode::Disabled) {
                errors << "error: --no-gpu is a server startup option; put it on --server\n";
                result.Response.Status = 2;
            } else if (serverMode && args.CommitCapBytes != UINT64_MAX &&
                       args.CommitCapBytes != commitCapBytes) {
                errors << "error: request commit cap does not match server startup cap\n";
                result.Response.Status = 2;
            } else {
                ResetBatchRenderSettings(fractal);
                RenderRequest request;
                std::string requestError;
                result.Response.Status = BuildRenderRequest(
                    args, request, requestError, defaultWidth, defaultHeight, commitCapBytes);
                if (result.Response.Status != 0) {
                    errors << "error: " << requestError << "\n";
                } else {
                    request.PngCompletion = PngCompletionMode::Background;
                    pending.Output = args.OutFile;
                    pending.AnnounceOutput = !args.Quiet;
                    result.Width = static_cast<uint32_t>(request.Width);
                    result.Height = static_cast<uint32_t>(request.Height);
                    result.Response.Status = ExecuteRenderRequest(
                        args, request, fractal, output, errors, &pending.PngCompletion);
                    if (result.Response.Status == 0) {
                        result.Iterations = fractal.GetNumIterations<uint64_t>();
                        result.OverallMs = fractal.GetBenchmark().m_Overall.GetDeltaInMs();
                        result.PerPixelMs = fractal.GetBenchmark().m_PerPixel.GetDeltaInMs();
                        RefOrbitDetails details;
                        fractal.GetSomeDetails(details);
                        result.RefOrbitMs = details.OrbitMilliseconds;
                    }
                }
            }
        }
    } catch (const std::exception &exception) {
        errors << "error: " << exception.what() << "\n";
        result.Response.Status = 1;
    }
    result.CliImageMs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started)
            .count());
    result.Response.Stdout = std::move(output).str();
    result.Response.Stderr = std::move(errors).str();
    return pending;
}

void
PrintBatchImageError(size_t index, size_t count, const BatchImage &image)
{
    std::cerr << "[" << index + 1 << "/" << count << "] " << image.Name
              << " status=failed: " << image.Error << "\n";
}

void
PrintBatchImageResult(size_t index, size_t count, const BatchImage &image, const IpcBatchResult &result)
{
    const bool success = result.Response.Status == 0;
    std::cout << "[" << index + 1 << "/" << count << "] " << image.Name
              << " status=" << (success ? "ok" : "failed") << " cli_image_ms=" << result.CliImageMs;
    if (success) {
        std::cout << " overall_ms=" << result.OverallMs << " per_pixel_ms=" << result.PerPixelMs
                  << " ref_orbit_ms=" << result.RefOrbitMs << " size=" << result.Width << "x"
                  << result.Height << " iterations=" << result.Iterations;
    }
    if (!image.Output.empty()) {
        std::cout << " out=" << std::quoted(image.Output);
    }
    std::cout << "\n";
    if (!result.Response.Stdout.empty()) {
        std::cout << result.Response.Stdout;
    }
    if (!result.Response.Stderr.empty()) {
        std::cerr << result.Response.Stderr;
    }
    std::cout.flush();
    std::cerr.flush();
}

int
RunBatch(const CliArgs &args)
{
    const auto started = std::chrono::steady_clock::now();
    BatchFile batch;
    std::string error;
    if (!LoadBatchFile(args.BatchPath, batch, error)) {
        std::cerr << "error: " << error << "\n";
        return 2;
    }

    std::vector<size_t> validIndexes;
    std::set<std::string> outputPaths;
    size_t skippedCount = 0;
    size_t failedCount = 0;
    for (size_t index = 0; index < batch.Images.size(); ++index) {
        auto &image = batch.Images[index];
        if (args.AllowHierarchicalRestart)
            image.Arguments.emplace_back("--allow-adaptive-restart");
        if (args.ClearReferenceOrbits) {
            // A batch-level reset applies to every image, even when its inherited
            // boolean option was false and therefore emitted no clearing argument.
            image.Arguments.emplace_back("--clear-reference-orbits");
        }
        if (image.Error.empty()) {
            CliArgs imageArgs;
            std::ostringstream parseError;
            if (!ParseArgs(image.Arguments, imageArgs, parseError)) {
                image.Error = parseError.str();
            } else if (!ValidateRenderArgs(imageArgs, image.Error, false)) {
                // The validation error is stored on the image for ordered reporting.
            } else if (!image.Output.empty()) {
                const auto path =
                    Platform::ToFsPath(PngParallelSave::PngFilename(Platform::Utf8ToWide(image.Output)));
                if (!outputPaths.insert(Platform::OutputPathKey(path)).second) {
                    image.Error = "duplicate output path: " + image.Output;
                } else if (args.SkipExisting && !imageArgs.Console) {
                    std::error_code ec;
                    image.Skipped = std::filesystem::is_regular_file(path, ec);
                    if (ec && ec != std::errc::no_such_file_or_directory)
                        image.Error = ec.message();
                }
            }
        }
        if (image.Skipped) {
            ++skippedCount;
        } else if (image.Error.empty()) {
            validIndexes.push_back(index);
        } else {
            ++failedCount;
        }
    }

    const auto skippedSummary = args.SkipExisting ? std::to_string(skippedCount) + " skipped, " : "";
    const auto reportOmitted = [&](size_t index) {
        const auto &image = batch.Images[index];
        if (image.Skipped) {
            std::cout << "[" << index + 1 << "/" << batch.Images.size() << "] " << image.Name
                      << " status=skipped out=" << std::quoted(image.Output) << "\n";
        } else {
            PrintBatchImageError(index, batch.Images.size(), image);
        }
    };
    size_t nextToReport = 0;
    // Both local and remote completions use valid-image ordinals. This also keeps
    // prevalidated errors in input order when an earlier PNG is still being written.
    const auto onResult = [&](size_t validIndex, const IpcBatchResult &result) {
        const size_t imageIndex = validIndexes[validIndex];
        while (nextToReport < imageIndex) {
            reportOmitted(nextToReport);
            ++nextToReport;
        }
        PrintBatchImageResult(imageIndex, batch.Images.size(), batch.Images[imageIndex], result);
        if (result.Response.Status != 0) {
            ++failedCount;
        }
        nextToReport = imageIndex + 1;
    };
    if (args.Mode == CliMode::Client && !validIndexes.empty()) {
        IpcRequest request;
        request.Operation = IpcOperation::Batch;
        request.BatchArguments.reserve(validIndexes.size());
        for (const size_t index : validIndexes) {
            request.BatchArguments.push_back(batch.Images[index].Arguments);
        }
        size_t completedCount = 0;
        if (!SendBatch(args.Endpoint, request, onResult, completedCount, error)) {
            std::cerr << "error: batch IPC failed after " << completedCount << " responses: " << error
                      << "\n";
            size_t unknownCount = 0;
            while (nextToReport < batch.Images.size()) {
                const auto &image = batch.Images[nextToReport];
                if (image.Error.empty() && !image.Skipped) {
                    std::cerr << "[" << nextToReport + 1 << "/" << batch.Images.size() << "] "
                              << image.Name << " status=unknown: no server response\n";
                    ++unknownCount;
                } else {
                    reportOmitted(nextToReport);
                }
                ++nextToReport;
            }
            std::cout << "Batch: " << skippedSummary
                      << batch.Images.size() - skippedCount - failedCount - unknownCount
                      << " succeeded, " << failedCount << " failed, " << unknownCount << " unknown\n";
            return 3;
        }
    } else {
        std::unique_ptr<Fractal> fractal;
        if (!validIndexes.empty()) {
            fractal = std::make_unique<Fractal>(1024,
                                                768,
                                                /*nativeWindow=*/nullptr,
                                                /*UseSensoCursor=*/false,
                                                UINT64_MAX,
                                                /*hostOwnedGlPresentation=*/true,
                                                GpuMode::Auto);
        }
        BatchCompletionQueue completions;
        const auto report = [&](size_t validIndex, const IpcBatchResult &result) {
            onResult(validIndex, result);
            return true;
        };
        for (size_t validIndex = 0; validIndex < validIndexes.size(); ++validIndex) {
            const auto &image = batch.Images[validIndexes[validIndex]];
            completions.Push(validIndex,
                             ExecuteBatchImage(image.Arguments, *fractal, 1024, 768, UINT64_MAX, false));
            completions.ReportReady(report);
        }
        completions.ReportAll(report);
        if (fractal) {
            fractal->CleanupThreads(/*all=*/true);
        }
    }

    while (nextToReport < batch.Images.size()) {
        reportOmitted(nextToReport);
        ++nextToReport;
    }

    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started)
            .count();
    std::cout << "Batch: " << skippedSummary << batch.Images.size() - skippedCount - failedCount
              << " succeeded, " << failedCount << " failed; elapsed_ms=" << elapsed << "\n";
    return failedCount == 0 ? 0 : 1;
}

} // namespace FractalShark::Cli
