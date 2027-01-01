// PortableCommandHandlers.h
//
// Shared command dispatch and implementations for the native GUI shells.
// Native shells provide the active Fractal, command position, and operations
// that require platform UI services.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "CommandCatalog.h"
#include "CustomFormula.h"
#include "RenderDetails.h"

namespace FractalShark {

class Fractal;
enum class CompressToDisk;
enum class FeatureFinderMode;
enum class FeatureFinderBackend;
enum class RenderAlgorithmEnum : uint32_t;

} // namespace FractalShark

namespace FractalShark {

// One dialog edits either the coordinate precision or the extra arithmetic
// bits. FillBits is a snapshot. Pressing Fill never mutates renderer state.
struct ReferencePrecisionEdit {
    bool Guard;
    uint64_t Bits;
    uint64_t FillBits;
};

struct MenuPoint {
    int X;
    int Y;
};

class PortableCommandHandlers {
public:
    virtual ~PortableCommandHandlers() = default;

    void ExecuteCommand(FractalCommand command);
    static std::optional<uint64_t> ParseReferencePrecisionOverride(std::string_view text);
    static std::string ReferencePrecisionOverrideError();

protected:
    virtual Fractal &GetFractal() noexcept = 0;
    virtual MenuPoint GetMenuMousePos() const = 0;

    virtual void OnAutoZoomFeatureWithCheckpointSave() = 0;
    virtual void OnAutoZoomFeatureWithoutCheckpointSave();

    virtual void OnAbout() = 0;
    virtual void OnShowHotkeys() = 0;
    virtual void OnViewsHelp() = 0;
    virtual void OnHelpAlg() = 0;
    virtual void OnWindowed() = 0;
    virtual void OnWindowedSq() = 0;
    virtual void OnMinimize() = 0;
    virtual void ShowRenderDetails(const char *title, RenderDetailsReport report) = 0;
    // Host-driven presenters can display reference progress while the caller
    // waits for a specific recalculation. Win32 has its own GL thread.
    virtual void
    PumpDetailsWait()
    {
    }
    virtual void OnExit() = 0;

    virtual void OnSaveLocation() = 0;
    virtual void OnExportZoomMovie() = 0;
    virtual void OnSaveHiResBmp() = 0;
    virtual void OnSaveItersText() = 0;
    virtual void OnSaveBmp() = 0;
    virtual void OnSaveRefOrbitText() = 0;
    virtual void OnSaveRefOrbitTextSimple() = 0;
    virtual void OnSaveRefOrbitTextMax() = 0;
    virtual void OnSaveRefOrbitImag(CompressToDisk compression) = 0;
    virtual void OnDiffRefOrbitImagMax() = 0;
    virtual void OnLoadLocation() = 0;
    virtual void OnLoadEnterLocation() = 0;
    virtual void OnOverrideReferenceOrbitPrecision(ReferencePrecisionEdit settings) = 0;
    void ApplyReferencePrecisionOverride(bool guard, uint64_t bits);
    virtual void OnLoadRefOrbitImagMax() = 0;
    virtual void OnLoadRefOrbitImagMaxSaved() = 0;
    virtual void OnLoadCustomPalette() = 0;
    virtual void OnCustomFormula() = 0;

    Formula::Editor m_FormulaEditor;
    void ApplyFormula(Formula::Editor draft);

private:
    void OnSetAlgorithm(FractalShark::RenderAlgorithmEnum alg);

    void OnCenterViewClearPerturbation();
    void OnDetails(FractalCommand command);

    void OnRepainting();

    void OnBack();
    void OnCenterView();
    void OnZoomIn();
    void OnZoomOut();
    void OnAutoZoomMax();
    void OnAutoZoomFilament();
    void OnFeatureFinderDirect();
    void OnFeatureFinderDirectScan();
    void OnFeatureFinderPt();
    void OnFeatureFinderPtScan();
    void OnFeatureFinderLa();
    void OnFeatureFinderLaScan();
    void OnFeatureFinder(FeatureFinderMode mode);
    void OnFeatureFinderZoom();
    void OnFeatureFinderClear();
    void OnFeatureFinderResume();
    void OnFeatureFinderBackend(FeatureFinderBackend backend);

    void OnSelectBuiltInView(size_t oneBasedIndex);

    void OnIterationPrecision1x();
    void OnIterationPrecision2x();
    void OnIterationPrecision3x();
    void OnIterationPrecision4x();
    void SetIterationPrecision(std::string_view operationName, uint32_t precision);

    void SetPaletteDepth(size_t paletteDepthIndex);
    void OnPalette5();
    void OnPalette6();
    void OnPalette8();
    void OnPalette12();
    void OnPalette16();
    void OnPalette20();
    void OnPaletteRotate();

    void OnBenchmarkFull();
    void OnBenchmarkInt();
};

} // namespace FractalShark
