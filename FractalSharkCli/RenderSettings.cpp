#include "stdafx.h"

#include "CliArguments.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RenderToConsole.h"
#include "ViewInput.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace FractalShark::Cli {

int
BuildRenderRequest(const CliArgs &args,
                   RenderRequest &req,
                   std::string &error,
                   int defaultWidth,
                   int defaultHeight,
                   uint64_t commitCapBytes)
{
    // RecenterViewCalc lowers the MPIR default to the current view's working
    // precision. Each new location must be parsed at full input precision.
    HighPrecision::defaultPrecisionInBits(FractalLimits::MaxPrecisionLame);

    auto parsedAlg = ParseRenderAlgorithm(args.RenderAlgorithm);
    if (!parsedAlg) {
        error = "unknown render algorithm: " + args.RenderAlgorithm;
        return 2;
    }

    int width = args.WidthSet ? args.Width : defaultWidth;
    int height = args.HeightSet ? args.Height : defaultHeight;
    req.Width = width;
    req.Height = height;
    req.CommitCapBytes = commitCapBytes;
    if (IsCustomFormula(parsedAlg->Algorithm) != !args.FormulaFile.empty()) {
        error = "Custom algorithms require --formula for a single render";
        return 2;
    }
    req.FormulaFile = args.FormulaFile;
    req.FormulaPerturbation = args.FormulaMode == "perturbation";
    req.Algorithm = *parsedAlg;
    req.Iterations = args.Iterations;
    req.Antialiasing = args.Antialiasing;
    req.Quiet = args.Quiet;
    req.ClearReferenceOrbits = args.ClearReferenceOrbits;
    req.AllowHierarchicalRestart = args.AllowHierarchicalRestart;
    req.ReferencePrecision = args.ReferencePrecision.value_or(0);
    req.HierarchicalGuard = args.HierarchicalGuard.value_or(RefOrbitGuard{});
    req.Storage = args.Storage.value_or(RefOrbitStorageMode::Uncompressed);
    req.LAGrouping = args.LAGrouping;
    req.LAStorage = args.LAStorage;
    req.LAAcceptance = args.LAAcceptance;
    req.PreserveIterationBuffer = args.Console;

    std::optional<SavedLocation> loc;
    if (args.Source == ViewSource::LocationsFile) {
        loc = ResolveSavedLocation(args.LocationsFile, args.LocationIndex);
        if (!args.WidthSet) {
            if (loc->Width > static_cast<size_t>(INT32_MAX)) {
                error = "saved location width is too large";
                return 2;
            }
            width = static_cast<int>(loc->Width);
        }
        if (!args.HeightSet) {
            if (loc->Height > static_cast<size_t>(INT32_MAX)) {
                error = "saved location height is too large";
                return 2;
            }
            height = static_cast<int>(loc->Height);
        }
    }

    // Console-only: use console dimensions for the fractal computation
    // instead of the default 1024x768. This avoids computing far more pixels
    // than are needed. 80x40 gives correct visual proportions because
    // terminal characters are roughly 2:1 (height:width).
    const bool consoleOnly = args.Console && args.OutFile.empty();
    if (consoleOnly && !args.WidthSet && !args.HeightSet) {
        width = ConsoleWidth;
        height = ConsoleHeight;
    }
    if (width <= 0 || height <= 0) {
        error = "render width and height must be positive";
        return 2;
    }
    req.Width = width;
    req.Height = height;

    switch (args.Source) {
        case ViewSource::Builtin:
            req.ViewSource = RenderRequest::ViewSourceKind::Builtin;
            req.BuiltinView = args.BuiltinView;
            break;
        case ViewSource::LocationsFile:
            req.ViewSource = RenderRequest::ViewSourceKind::BoundingBox;
            req.MinX = loc->MinX;
            req.MinY = loc->MinY;
            req.MaxX = loc->MaxX;
            req.MaxY = loc->MaxY;
            if (args.Iterations == 0)
                req.Iterations = loc->NumIterations;
            if (args.Antialiasing == 0)
                req.Antialiasing = loc->Antialiasing;
            break;
        case ViewSource::Direct:
            req.ViewSource = RenderRequest::ViewSourceKind::Direct;
            if (!ParseHighPrecision(args.CenterX,
                                    req.CenterX,
                                    "--center-x",
                                    false,
                                    HighPrecision::defaultPrecisionInBits(),
                                    error) ||
                !ParseHighPrecision(args.CenterY,
                                    req.CenterY,
                                    "--center-y",
                                    false,
                                    HighPrecision::defaultPrecisionInBits(),
                                    error) ||
                !ParseHighPrecision(args.Zoom,
                                    req.Zoom,
                                    "--zoom",
                                    true,
                                    HighPrecision::defaultPrecisionInBits(),
                                    error)) {
                return 2;
            }
            break;
        case ViewSource::None:
            error = "render view source is missing";
            return 2;
    }

    req.Perturbation = RefOrbitBackend::HierarchicalReturnMap;
    if (!args.PerturbationAlg.empty()) {
        auto perturbation = FractalShark::RefOrbitBackendPolicy::Parse(args.PerturbationAlg);
        if (!perturbation) {
            error = "unknown perturbation algorithm: " + args.PerturbationAlg;
            return 2;
        }
        req.Perturbation = *perturbation;
    }

    if (!args.OutFile.empty()) {
        req.OutPngBasename = Platform::Utf8ToWide(args.OutFile);
    }

    return 0;
}

MovieRenderSettings
BuildMovieSettings(const MovieConfig &config, uint64_t commitCapBytes)
{
    const auto &values = config.Values;
    CliArgs args;
    args.Source = ViewSource::Direct;
    args.WidthSet = args.HeightSet = true;
    if (!ParseInt(values.at("width").c_str(), args.Width) || args.Width <= 0 ||
        !ParseInt(values.at("height").c_str(), args.Height) || args.Height <= 0)
        throw FractalSharkSeriousException("Invalid movie dimensions");
    if (values.contains("antialiasing")) {
        uint64_t aa{};
        if (!ParseUint64(values.at("antialiasing").c_str(), aa) || aa == 0 || aa > UINT32_MAX)
            throw FractalSharkSeriousException("Invalid movie antialiasing");
        args.Antialiasing = static_cast<uint32_t>(aa);
    }
    // Use the same vocabulary and invalid-value diagnostics for images,
    // batches, server requests and persistent movie settings.
    std::vector<std::string> choices;
    for (const auto *key : {"reference-precision",
                            "adaptive-guard-bits",
                            "orbit-storage",
                            "la-grouping",
                            "la-storage",
                            "la-acceptance"}) {
        if (const auto value = values.find(key); value != values.end()) {
            choices.emplace_back(std::string("--") + key);
            choices.emplace_back(value->second);
        }
    }
    std::ostringstream errors;
    if (!ParseArgs(choices, args, errors))
        throw FractalSharkSeriousException(errors.str());
    args.RenderAlgorithm = values.at("render-algorithm");
    args.PerturbationAlg = values.at("perturbation-alg");
    if (const auto setting = values.find("allow-adaptive-restart"); setting != values.end()) {
        if (setting->second != "true" && setting->second != "false")
            throw FractalSharkSeriousException("allow-adaptive-restart must be true or false");
        args.AllowHierarchicalRestart = setting->second == "true";
    }
    if (config.Keyframes.empty()) {
        args.CenterX = values.at("center-x");
        args.CenterY = values.at("center-y");
        args.Zoom = values.at("zoom");
        if (!ParseUint64(values.at("iterations").c_str(), args.Iterations))
            throw FractalSharkSeriousException("Invalid movie iterations");
    } else {
        const auto &start = config.Keyframes.front();
        args.CenterX = start.X;
        args.CenterY = start.Y;
        args.Zoom = start.Zoom;
        args.Iterations = start.Iterations;
    }
    MovieRenderSettings settings;
    std::string error;
    if (BuildRenderRequest(args, settings.Request, error, args.Width, args.Height, commitCapBytes))
        throw FractalSharkSeriousException(error);
    return settings;
}

int
ExecuteRenderRequest(const CliArgs &args,
                     const RenderRequest &req,
                     Fractal &fractal,
                     std::ostream &out,
                     std::ostream &errorOut,
                     std::future<SaveResult> *pngCompletion)
{
    // Single-shot construction of Fractal initializes its default view after
    // parsing the request, which also lowers the MPIR default precision.
    HighPrecision::defaultPrecisionInBits(FractalLimits::MaxPrecisionLame);

    if (!args.PaletteMapFile.empty()) {
        fractal.LoadCustomPalette(std::filesystem::path(args.PaletteMapFile));
    }
    if (args.PaletteDepth) {
        fractal.UsePalette(static_cast<int>(*args.PaletteDepth));
    }

    std::string error;
    int rc = RenderToPng(req, fractal, &error, out, pngCompletion);
    if (rc != 0) {
        errorOut << "error: " << error << "\n";
        return rc;
    }

    if (args.Console) {
        ConsoleRenderOptions consoleOpts;
        consoleOpts.ConsoleWidth = ConsoleWidth;
        consoleOpts.ConsoleHeight = ConsoleHeight;
        consoleOpts.Color = args.Color;
        RenderToConsole(fractal, consoleOpts, out);
    }
    // Tracked batch saves announce publication when their completion result is reported.
    if (!args.Quiet && !args.OutFile.empty() && !pngCompletion) {
        out << "Wrote " << args.OutFile << "\n";
        out.flush();
    }
    return 0;
}

} // namespace FractalShark::Cli
