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

class Fractal;
enum class FeatureFinderMode;
enum class NRInnerLoopBackend;
enum class RenderAlgorithmEnum : uint32_t;

namespace FractalShark {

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

    virtual void OnShowHotkeys() = 0;
    virtual void OnViewsHelp() = 0;
    virtual void OnHelpAlg() = 0;
    virtual void OnWindowed() = 0;
    virtual void OnWindowedSq() = 0;
    virtual void OnMinimize() = 0;
    virtual void ShowRenderDetails(const char *title, const std::string &body) = 0;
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
    virtual void OnSaveRefOrbitImagMax() = 0;
    virtual void OnDiffRefOrbitImagMax() = 0;
    virtual void OnLoadLocation() = 0;
    virtual void OnLoadEnterLocation() = 0;
    virtual void OnOverrideReferenceOrbitPrecision() = 0;
    void ApplyReferencePrecisionOverride(uint64_t bits);
    virtual void OnLoadRefOrbitImagMax() = 0;
    virtual void OnLoadRefOrbitImagMaxSaved() = 0;
    virtual void OnLoadCustomPalette() = 0;

private:
    void OnSetAlgorithm(::RenderAlgorithmEnum alg);

    void OnCenterViewClearPerturbation();
    void OnResetCompressionDefaults();
    void OnLaThresholdScaleIncrease();
    void OnLaThresholdScaleDecrease();
    void OnLaPeriodDetectionIncrease();
    void OnLaPeriodDetectionDecrease();
    void OnDetails(FractalCommand command);
    void OnIntermediateCompressionIncrease();
    void OnIntermediateCompressionDecrease();
    void OnLowCompressionIncrease();
    void OnLowCompressionDecrease();
    void OnPaletteAuxDepthNext();
    void OnPaletteAuxDepthPrevious();
    void OnPaletteDepthNext();
    void OnRecalcClearAllSquareView();

    void OnSquareView();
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
    void OnNrInnerLoop(NRInnerLoopBackend backend);

    void OnStandardView();
    void OnSelectBuiltInView(size_t oneBasedIndex);

    void OnGpuAntialiasing1x();
    void OnGpuAntialiasing4x();
    void OnGpuAntialiasing9x();
    void OnGpuAntialiasing16x();
    void SetGpuAntialiasing(std::string_view operationName, uint32_t factor);

    void OnResetIterations();
    void OnIncreaseIterations1p5x();
    void OnIncreaseIterations6x();
    void OnIncreaseIterations24x();
    void OnDecreaseIterations();
    void OnIterations32Bit();
    void OnIterations64Bit();

    void OnIterationPrecision1x();
    void OnIterationPrecision2x();
    void OnIterationPrecision3x();
    void OnIterationPrecision4x();
    void SetIterationPrecision(std::string_view operationName, uint32_t precision);

    void OnPerturbClearAll();
    void OnPerturbClearMed();
    void OnPerturbClearHigh();
    void OnPerturbationAuto();
    void OnPerturbationSinglethread();
    void OnPerturbationMultithread();
    void OnPerturbationSinglethreadPeriodicity();
    void OnPerturbationMultithread2Periodicity();
    void OnPerturbationMultithread9KaratsubaPeriodicity();
    void OnPerturbationMultithread9KaratsubaDynamicPrecision();
    void OnPerturbationMt2PerturbMthighStmed();
    void OnPerturbationMt2PerturbMthighMtmed1();
    void OnPerturbationMt2PerturbMthighMtmed2();
    void OnPerturbationMt2PerturbMthighMtmed3();
    void OnPerturbationMt2PerturbMthighMtmed4();
    void OnPerturbationMultithread5Periodicity();
    void OnPerturbationGpu();
    void OnPerturbationLoad();
    void OnPerturbationSave();

    void OnPerturbAutosaveOnDelete();
    void OnPerturbAutosaveOn();
    void OnPerturbAutosaveOff();

    void OnPaletteType0();
    void OnPaletteType1();
    void OnPaletteType2();
    void OnPaletteType3();
    void OnPaletteType4();
    void OnPaletteType5();
    void OnCreateNewPalette();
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

    void OnLaMultithreaded();
    void OnLaSinglethreaded();
    void OnLaSettings1();
    void OnLaSettings2();
    void OnLaSettings3();
};

} // namespace FractalShark
