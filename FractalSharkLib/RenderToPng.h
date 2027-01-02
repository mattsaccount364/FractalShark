// RenderToPng — shared headless render helper used by FractalSharkCli and
// FractalSharkTest's golden-CRC regression tests.  Wraps view selection +
// algorithm/perturbation setup + CalcFractal(true) + SaveCurrentFractal
// into one call.  The caller owns the Fractal and may reuse it for
// additional output (e.g. console rendering) after the call returns.

#pragma once

#include "Fractal.h"
#include "HighPrecision.h"
#include "RefOrbit/RefOrbitCalc.h"
#include "RenderAlgorithm.h"

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

namespace FractalShark {

enum class PngCompletionMode { Wait, Background };

struct RenderRequest {
    enum class ViewSourceKind { None, Builtin, BoundingBox, Direct };

    int Width = 1024;
    int Height = 768;

    ViewSourceKind ViewSource = ViewSourceKind::None;

    // ViewSource == Builtin
    size_t BuiltinView = 0;

    // ViewSource == BoundingBox (e.g. from a saved-locations record)
    HighPrecision MinX, MinY, MaxX, MaxY;

    // ViewSource == Direct
    HighPrecision CenterX, CenterY, Zoom;

    // Optional overrides — 0 means "use whatever the view source produced".
    uint64_t Iterations = 0;
    uint32_t Antialiasing = 0;

    uint64_t CommitCapBytes = UINT64_MAX;

    RenderAlgorithm Algorithm; // mandatory
    std::filesystem::path FormulaFile;
    bool FormulaPerturbation{};
    std::optional<RefOrbitCalc::PerturbationAlg> Perturbation;

    // Discard cached references for this render; later requests may reuse the new orbits.
    bool ClearReferenceOrbits = false;
    bool AllowHierarchicalRestart{};
    uint64_t ReferencePrecision{};
    RefOrbitGuard HierarchicalGuard{};
    RefOrbitStorageMode Storage{RefOrbitStorageMode::Uncompressed};
    std::optional<LAParameters::Grouping> LAGrouping;
    std::optional<LAParameters::Storage> LAStorage;
    std::optional<LAParameters::Acceptance> LAAcceptance;

    // Output path; .png is appended only when its filename has no extension.
    // If empty, PNG output is skipped (useful when the caller only wants
    // the computed Fractal for other output like console rendering).
    std::wstring OutPngBasename;

    bool Quiet = true;
    bool PreserveIterationBuffer = true;
    PngCompletionMode PngCompletion = PngCompletionMode::Wait;
};

// Returns 0 after rendering and successful save completion (Wait), or submission (Background).
// Request/setup and completed-save failures return non-zero and set *err if non-null.
// Exceptions from the underlying render path propagate to the caller.
// PreserveIterationBuffer keeps the computed frame available for additional output.
// Background PNG completion is drained later by the owning Fractal for either encoder backend.
// Wait drains the save pool before returning and checks this image's result.
int RenderToPng(const RenderRequest &req, Fractal &fractal, std::string *err);
int RenderToPng(const RenderRequest &req, Fractal &fractal, std::string *err, std::ostream &out);
// Background callers can opt into completion tracking. The output is reset on entry and
// remains invalid when no PNG was submitted or when Wait consumed the result.
int RenderToPng(const RenderRequest &req,
                Fractal &fractal,
                std::string *err,
                std::ostream &out,
                std::future<SaveResult> *pngCompletion);

} // namespace FractalShark
