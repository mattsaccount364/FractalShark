// FractalSharkCli: headless PNG renderer.
//
// The normal single-shot mode is also the client/server front end. Server
// mode keeps the expensive Fractal and CUDA/reference-orbit state alive while
// client mode forwards the usual render arguments over local IPC.

#include "stdafx.h"

#include "About.h"
#include "CliArguments.h"
#include "ConsoleLog.h"
#include "CrashHandler.h"
#include "LocalIpcTransport.h"
#include "RenderThreadPool.h"
#include "heap_allocator/include/HeapCpp.h"

#include <chrono>
#include <iostream>
#include <sstream>

namespace FractalShark::Cli {

namespace {

int
ExecuteServerRender(const CliArgs &args,
                    Fractal &fractal,
                    std::ostream &out,
                    std::ostream &errorOut,
                    int defaultWidth,
                    int defaultHeight,
                    uint64_t commitCapBytes)
{
    RenderRequest req;
    std::string error;
    int rc = BuildRenderRequest(args, req, error, defaultWidth, defaultHeight, commitCapBytes);
    if (rc != 0) {
        errorOut << "error: " << error << "\n";
        return rc;
    }
    // Each IPC request has the same LA defaults as a single render.
    // Do this before the preset and explicit command-line overrides.
    fractal.GetRenderPool()->Drain();
    fractal.GetLAParameters() = LAParameters{};
    req.PngCompletion = PngCompletionMode::Background;

    return ExecuteRenderRequest(args, req, fractal, out, errorOut, nullptr);
}

std::vector<std::string>
BuildForwardedArguments(int argc, char *argv[])
{
    std::vector<std::string> result;
    for (int i = 1; i < argc; i++) {
        const std::string_view argument = argv[i];
        if (argument == "--connect" || argument == "--server" || argument == "--shutdown") {
            continue;
        }
        if (argument == "--endpoint") {
            if (i + 1 < argc) {
                i++;
            }
            continue;
        }
        result.emplace_back(argv[i]);
    }
    return result;
}

void
InitializeCliProcess()
{
    FractalShark::Platform::RegisterHeapCleanup();
    HighPrecision::defaultPrecisionInBits(FractalLimits::MaxPrecisionLame);
    FractalShark::Platform::CrashHandler::Install();
}

int
RunClient(const CliArgs &args, std::vector<std::string> forwardedArguments)
{
    const auto startTime = std::chrono::steady_clock::now();

    IpcRequest request;
    request.Operation = args.Shutdown ? IpcOperation::Shutdown : IpcOperation::Render;
    request.Arguments = std::move(forwardedArguments);

    IpcResponse response;
    std::string error;
    if (!SendRequest(args.Endpoint, request, response, error)) {
        std::cerr << "error: " << error << "\n";
        return 3;
    }

    const auto endTime = std::chrono::steady_clock::now();

    if (!response.Stdout.empty()) {
        std::cout << response.Stdout;
        std::cout.flush();
    }
    if (!response.Stderr.empty()) {
        std::cerr << response.Stderr;
        std::cerr.flush();
    }
    if (!args.Shutdown) {
        const std::chrono::duration<double, std::milli> elapsed = endTime - startTime;
        std::cout << std::fixed << std::setprecision(1) << "Frame time: " << elapsed.count() << " ms\n";
        std::cout.flush();
    }

    if (response.Status < 0 || response.Status > 255) {
        return 1;
    }
    return static_cast<int>(response.Status);
}

int
RunServer(const CliArgs &serverArgs)
{
    Fractal fractal(serverArgs.Width,
                    serverArgs.Height,
                    /*nativeWindow=*/nullptr,
                    /*UseSensoCursor=*/false,
                    serverArgs.CommitCapBytes,
                    /*hostOwnedGlPresentation=*/true,
                    serverArgs.GpuRuntimeMode);

    FractalShark::Platform::LocalIpcListener listener;
    std::string error;
    if (!listener.Open(ServiceName, serverArgs.Endpoint, error)) {
        std::cerr << "error: " << error << "\n";
        return 1;
    }

    std::cout << "FractalSharkCli server listening on " << listener.Endpoint() << "\n";
    std::cout.flush();

    for (;;) {
        std::string acceptError;
        FractalShark::Platform::LocalIpcConnection connection = listener.Accept(acceptError);
        if (!connection.IsOpen()) {
            std::cerr << "error: " << acceptError << "\n";
            listener.Close();
            return 1;
        }

        IpcRequest request;
        if (!ReadRequest(connection, request, error)) {
            std::cerr << "warning: rejected malformed IPC request: " << error << "\n";
            continue;
        }

        if (request.Operation == IpcOperation::Batch) {
            BatchCompletionQueue completions;
            std::string writeError;
            const auto report = [&](size_t, const IpcBatchResult &result) {
                return WriteBatchResult(connection, result, writeError);
            };
            size_t imageIndex = 0;
            bool connected = true;
            for (const auto &arguments : request.BatchArguments) {
                completions.Push(imageIndex++,
                                 ExecuteBatchImage(arguments,
                                                   fractal,
                                                   serverArgs.Width,
                                                   serverArgs.Height,
                                                   serverArgs.CommitCapBytes,
                                                   true));
                if (!completions.ReportReady(report)) {
                    connected = false;
                    break;
                }
            }
            if (connected) {
                connected = completions.ReportAll(report);
            }
            if (!connected) {
                std::cerr << "warning: could not send batch result: " << writeError << "\n";
            }
            continue;
        }

        IpcResponse response;
        if (request.Operation == IpcOperation::Shutdown) {
            fractal.CleanupThreads(/*all=*/true);
            response.Status = 0;
            response.Stdout = "FractalSharkCli server stopped.\n";
        } else {
            std::ostringstream requestOut;
            std::ostringstream requestError;
            CliArgs requestArgs;
            try {
                if (!ParseArgs(request.Arguments, requestArgs, requestError)) {
                    response.Status = 2;
                } else {
                    std::string validationError;
                    if (!requestArgs.FormulaMode.empty() || !requestArgs.FormulaFile.empty()) {
                        requestError << "error: --formula is only supported in standalone renders\n";
                        response.Status = 2;
                    } else if (!ValidateRenderArgs(requestArgs, validationError, false)) {
                        requestError << "error: " << validationError << "\n";
                        response.Status = 2;
                    } else if (requestArgs.GpuRuntimeMode == GpuMode::Disabled) {
                        requestError
                            << "error: --no-gpu is a server startup option; put it on --server\n";
                        response.Status = 2;
                    } else if (requestArgs.CommitCapBytes != UINT64_MAX &&
                               requestArgs.CommitCapBytes != serverArgs.CommitCapBytes) {
                        requestError << "error: request commit cap does not match server startup cap\n";
                        response.Status = 2;
                    } else {
                        response.Status = ExecuteServerRender(requestArgs,
                                                              fractal,
                                                              requestOut,
                                                              requestError,
                                                              serverArgs.Width,
                                                              serverArgs.Height,
                                                              serverArgs.CommitCapBytes);
                    }
                }
            } catch (const std::exception &exception) {
                requestError << "error: " << exception.what() << "\n";
                response.Status = 1;
            }

            response.Stdout = std::move(requestOut).str();
            response.Stderr = std::move(requestError).str();
        }

        std::string writeError;
        if (!WriteResponse(connection, response, writeError)) {
            std::cerr << "warning: could not send response: " << writeError << "\n";
        }

        if (request.Operation == IpcOperation::Shutdown) {
            break;
        }
    }

    listener.Close();
    return 0;
}

int
RunCli(int argc, char *argv[])
{
    // A local executable query, never a server request or batch render option.
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "FractalSharkCli " << ApplicationVersion() << '\n';
        return 0;
    }
    InitializeCliProcess();

    CliArgs args;
    if (!ParseArgs(argc, argv, args, std::cerr)) {
        PrintUsage();
        return 2;
    }

    if (args.Help) {
        PrintUsage();
        return 0;
    }

    if (args.ListRenderAlgorithms) {
        PrintRenderAlgorithms("");
        return 0;
    }

    std::string validationError;
    if (!args.MovieDirectory.empty()) {
        if (args.Mode != CliMode::SingleShot || args.BatchSet || args.Shutdown ||
            !args.Endpoint.empty() || args.Source != ViewSource::None || args.WidthSet ||
            args.HeightSet || args.Iterations != 0 || args.Antialiasing != 0 ||
            !args.FormulaMode.empty() || !args.FormulaFile.empty() || !args.RenderAlgorithm.empty() ||
            !args.PerturbationAlg.empty() || !args.OutFile.empty() || args.Console || args.Color ||
            args.ClearReferenceOrbits || args.AllowHierarchicalRestart || args.ReferencePrecision ||
            args.HierarchicalGuard || args.Storage || args.LAGrouping || args.LAStorage ||
            args.LAAcceptance || !args.PaletteMapFile.empty() || args.PaletteDepth ||
            args.LocationIndex != SIZE_MAX || args.Quiet) {
            FractalShark::Log::Write(
                "Movie mode is standalone; put render settings in --movie-config", __FILE__, __LINE__);
            return 2;
        }
        return RunMovie(
            args.MovieDirectory,
            args.MovieConfiguration,
            args.GpuRuntimeMode,
            args.CommitCapBytes,
            [&](const MovieConfig &config) { return BuildMovieSettings(config, args.CommitCapBytes); });
    }
    if (!args.MovieConfiguration.empty()) {
        FractalShark::Log::Write("--movie-config requires --movie JOBDIR", __FILE__, __LINE__);
        return 2;
    }
    if (args.BatchSet) {
        if (!ValidateBatchArgs(args, validationError)) {
            std::cerr << "error: " << validationError << "\n";
            return 2;
        }
        return RunBatch(args);
    }
    if (args.Mode == CliMode::Client) {
        if (args.Shutdown) {
            if (!ValidateShutdownArgs(args, validationError)) {
                std::cerr << "error: " << validationError << "\n";
                return 2;
            }
        } else if (!ValidateRenderArgs(args, validationError, true)) {
            std::cerr << "error: " << validationError << "\n";
            return 2;
        }
        auto forwardedArguments = BuildForwardedArguments(argc, argv);
        return RunClient(args, std::move(forwardedArguments));
    }

    if (args.Shutdown) {
        std::cerr << "error: --shutdown requires --connect\n";
        return 2;
    }
    if (args.Mode == CliMode::SingleShot && !args.Endpoint.empty()) {
        std::cerr << "error: --endpoint requires --server or --connect\n";
        return 2;
    }

    if (args.Mode == CliMode::Server) {
        if (!ValidateServerArgs(args, validationError)) {
            std::cerr << "error: " << validationError << "\n";
            return 2;
        }
        return RunServer(args);
    }

    if (!ValidateRenderArgs(args, validationError, false)) {
        std::cerr << "error: " << validationError << "\n";
        PrintUsage();
        return 2;
    }

    RenderRequest request;
    std::string requestError;
    int requestStatus =
        BuildRenderRequest(args, request, requestError, args.Width, args.Height, args.CommitCapBytes);
    if (requestStatus != 0) {
        std::cerr << "error: " << requestError << "\n";
        return requestStatus;
    }

    Fractal fractal(request.Width,
                    request.Height,
                    /*nativeWindow=*/nullptr,
                    /*UseSensoCursor=*/false,
                    request.CommitCapBytes,
                    /*hostOwnedGlPresentation=*/true,
                    args.GpuRuntimeMode);
    return ExecuteRenderRequest(args, request, fractal, std::cout, std::cerr, nullptr);
}

} // anonymous namespace

int
RunApplication(int argc, char *argv[])
{
    try {
        return RunCli(argc, argv);
    } catch (const std::exception &exception) {
        Log::WriteException("CLI failed", exception, __FILE__, __LINE__);
        return 1;
    }
}

} // namespace FractalShark::Cli

// OS process entry point.
int
main(int argc, char *argv[])
{
    return FractalShark::Cli::RunApplication(argc, argv);
}
