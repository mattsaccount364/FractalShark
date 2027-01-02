#include "stdafx.h"
#include "CustomFormula.h"

#include "RenderToPng.h"

#include "ConsoleLog.h"
#include "Environment.h"
#include "PointZoomBBConverter.h"
#include "RenderThreadPool.h"

#include <iostream>
#include <ostream>
#include <sstream>
#include <string>

namespace FractalShark {

int
RenderToPng(const RenderRequest &req, Fractal &fractal, std::string *err)
{
    return RenderToPng(req, fractal, err, std::cout);
}

int
RenderToPng(const RenderRequest &req, Fractal &fractal, std::string *err, std::ostream &out)
{
    return RenderToPng(req, fractal, err, out, nullptr);
}

int
RenderToPng(const RenderRequest &req,
            Fractal &fractal,
            std::string *err,
            std::ostream &out,
            std::future<SaveResult> *pngCompletion)
{
    if (pngCompletion) {
        *pngCompletion = std::future<SaveResult>{};
    }
    auto fail = [&](const std::string &message, int code) {
        if (err) {
            *err = message;
        } else {
            FractalShark::Log::LogLine(__FILE__, __LINE__) << message;
        }
        return code;
    };

    if (req.ViewSource == RenderRequest::ViewSourceKind::None) {
        return fail("RenderToPng: ViewSource must be set", 2);
    }

    fractal.SetReferencePrecisionOverride(req.ReferencePrecision);
    fractal.SetHierarchicalGuard(req.HierarchicalGuard);
    fractal.SetFailOnHierarchicalRestart(!req.AllowHierarchicalRestart);
    if (req.Perturbation.has_value()) {
        // View setup chooses precision from the reference backend's reuse requirements.
        // Apply this request's backend first so a preceding render cannot affect that choice.
        fractal.SetPerturbationAlg(*req.Perturbation);
    }

    // Recenter fits the incoming bounds to the current viewport. Set the
    // destination dimensions first so preceding (or skipped) batch images
    // cannot expand the view a second time at a different aspect ratio.
    fractal.GetRenderPool()->Drain();
    fractal.ResetDimensions(static_cast<size_t>(req.Width), static_cast<size_t>(req.Height), UINT32_MAX);
    fractal.SetIterType(IterTypeEnum::Bits64);

    // A reused batch or server renderer must not leak a preceding image's
    // acceptance preset. A built-in view may supply its own default below.
    fractal.GetLAParameters().SetAcceptance(LAParameters::Acceptance::Standard);
    try {
        switch (req.ViewSource) {
            case RenderRequest::ViewSourceKind::Builtin:
                fractal.View(req.BuiltinView, /*includeMsgBox=*/false);
                break;
            case RenderRequest::ViewSourceKind::BoundingBox: {
                PointZoomBBConverter view(
                    req.MinX, req.MinY, req.MaxX, req.MaxY, PointZoomBBConverter::TestMode::Enabled);
                fractal.SetOfflineView(view);
                break;
            }
            case RenderRequest::ViewSourceKind::Direct: {
                PointZoomBBConverter view(
                    req.CenterX, req.CenterY, req.Zoom, PointZoomBBConverter::TestMode::Enabled);
                fractal.SetOfflineView(view);
                break;
            }
            case RenderRequest::ViewSourceKind::None:
                break;
        }
    } catch (const std::exception &exception) {
        return fail(std::string{"RenderToPng: could not build view: "} + exception.what(), 2);
    }

    // Explicit settings win over any view-specific acceptance selection.
    if (req.LAAcceptance)
        fractal.GetLAParameters().SetAcceptance(*req.LAAcceptance);
    fractal.GetLAParameters().SetStorage(req.LAStorage.value_or(LAParameters::Storage::Dense));
    fractal.GetLAParameters().SetGrouping(req.LAGrouping.value_or(LAParameters::Grouping::Fine));

    if (req.Iterations != 0) {
        fractal.SetNumIterations<uint64_t>(req.Iterations);
    }

    // Built-in presets can set their own sampling rate during view setup.
    if (req.Antialiasing != 0) {
        fractal.ResetDimensions(SIZE_MAX, SIZE_MAX, req.Antialiasing);
    }

    if (IsCustomFormula(req.Algorithm.Algorithm)) {
        if (req.FormulaFile.empty() || fractal.GpuBypassed())
            return fail("Custom rendering requires a formula file and an active NVIDIA GPU", 2);
        Formula::Editor draft;
        draft.Load(Formula::ReadFileText(req.FormulaFile));
        draft.Requested = Formula::FromAlgorithm(req.Algorithm.Algorithm);
        draft.Perturbation = req.FormulaPerturbation;
        fractal.InstallFormula(Formula::Compile(draft));
    } else if (!fractal.SetRenderAlgorithm(req.Algorithm)) {
        std::ostringstream message;
        message << "RenderToPng: SetRenderAlgorithm failed for "
                << (req.Algorithm.AlgorithmStr ? req.Algorithm.AlgorithmStr : "<null>");
        return fail(message.str(), 1);
    }

    // Resolve Auto with this request's bounds, after both the view and
    // renderer are installed. A reused server must not inherit a previous choice.
    fractal.SetOrbitStorage({req.Storage});

    if (!req.Quiet) {
        if (fractal.GetOrbitStorage().Method != req.Storage)
            out << "Using uncompressed orbit storage for " << fractal.GetRenderAlgorithmName() << ".\n";
        out << "Rendering " << req.Width << "x" << req.Height << " pixels with "
            << (req.Algorithm.AlgorithmStr ? req.Algorithm.AlgorithmStr : "<null>") << "...\n";
        out.flush();
    }

    fractal.GetRenderPool()->Drain();
    if (req.ClearReferenceOrbits) {
        // Workers must release their reference pointers before the cache is destroyed.
        // Clearing all results also discards derived LA data and resets the reference guess.
        fractal.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        fractal.ForceRecalc();
    }
    fractal.CalcFractal(/*drawFractal=*/true);

    // A PNG-only save can transfer the iteration buffer to the encoder and retire
    // the published view. Capture actual reference work while this frame still
    // owns its statistics, including hierarchical skips, repairs and any restart.
    if (!req.Quiet) {
        std::string renderDetailsShort, renderDetailsLong;
        fractal.GetRenderDetails(renderDetailsShort, renderDetailsLong, false);
        std::erase(renderDetailsShort, '\r');
        out << renderDetailsShort;
        out.flush();
    }

    if (!req.OutPngBasename.empty()) {
        if (req.PngCompletion == PngCompletionMode::Background && !pngCompletion) {
            fractal.SaveCurrentFractal(
                req.OutPngBasename, req.PreserveIterationBuffer, SaveOverwritePolicy::SkipExisting);
        } else {
            auto completion = fractal.SaveCurrentFractalWithResult(
                req.OutPngBasename, req.PreserveIterationBuffer, SaveOverwritePolicy::SkipExisting);
            if (req.PngCompletion == PngCompletionMode::Background) {
                *pngCompletion = std::move(completion);
                return 0;
            }
            // Draining also releases task captures and recycles moved iteration buffers.
            fractal.CleanupThreads(/*all=*/true);
            const auto result = completion.get();
            if (!result.Succeeded()) {
                return fail("RenderToPng: could not write PNG file \"" +
                                FractalShark::Platform::WideToUtf8(result.OutputPath) +
                                "\": " + result.Diagnostic,
                            1);
            }
        }
    }

    return 0;
}

} // namespace FractalShark
