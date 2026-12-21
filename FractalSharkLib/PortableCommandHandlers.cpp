// PortableCommandHandlers.cpp
// Platform-independent command implementations shared by the native GUI shells.

#include "stdafx.h"
#include "PortableCommandHandlers.h"
#include <utility>

#include "AlgCmds.h"
#include "Environment.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "MenuState.h"
#include "RefOrbitCalc.h"
#include "RenderAlgorithm.h"
#include "RenderBenchmark.h"
#include "WaitCursor.h"

#include "LAParameters.h"

#include <charconv>
#include <chrono>
#include <climits>
#include <cstddef>
#include <future>
#include <iostream>
#include <string>

namespace FractalShark {

namespace {

const RenderAlgorithmEnum *
TryFindAlgForCommand(FractalCommand command) noexcept
{
    const auto idm = static_cast<int>(IdmFromCommand(command));
    for (const auto &entry : kAlgCmds) {
        if (entry.id == idm) {
            return &entry.alg;
        }
    }
    return nullptr;
}

} // namespace

std::optional<uint64_t>
PortableCommandHandlers::ParseReferencePrecisionOverride(std::string_view text)
{
    constexpr std::string_view whitespace = " \t\r\n";
    const auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) {
        return std::nullopt;
    }
    text = text.substr(first, text.find_last_not_of(whitespace) - first + 1);
    uint64_t bits{};
    const auto last = text.data() + text.size();
    const auto [end, error] = std::from_chars(text.data(), last, bits);
    if (error != std::errc{} || end != last || bits > RefOrbitCalc::MaxReferencePrecisionOverrideBits) {
        return std::nullopt;
    }
    return bits;
}

std::string
PortableCommandHandlers::ReferencePrecisionOverrideError()
{
    return "Enter a whole number from 0 to " +
           std::to_string(RefOrbitCalc::MaxReferencePrecisionOverrideBits) + ".";
}

void
PortableCommandHandlers::ApplyReferencePrecisionOverride(uint64_t bits)
{
    // A view change can supersede a render. It must still observe this setting edit.
    GetFractal().EnqueueCommand(
        "override reference orbit precision",
        [bits](Fractal &f) { f.SetReferencePrecisionOverride(bits); },
        false);
}

void
PortableCommandHandlers::ExecuteCommand(FractalCommand cmd)
{
    if (!MenuState(GetFractal()).CommandEnabled(static_cast<uint32_t>(cmd)))
        return;
    if (cmd == FractalCommand::ShowReferenceOrbit || cmd == FractalCommand::ShowMandelbrotIterations) {
        if (auto *pool = GetFractal().GetRenderPool())
            pool->EnqueueDisplay(cmd == FractalCommand::ShowReferenceOrbit);
        return;
    }
    // Algorithm-selection commands first; they all share OnSetAlgorithm.
    if (const auto *alg = TryFindAlgForCommand(cmd); alg != nullptr) {
        OnSetAlgorithm(*alg);
        return;
    }

    // Built-in view range (View1..View40) → portable index hook.
    {
        const auto raw = std::to_underlying(cmd);
        const auto v1 = std::to_underlying(FractalCommand::View1);
        const auto v40 = std::to_underlying(FractalCommand::View40);
        if (raw >= v1 && raw <= v40) {
            OnSelectBuiltInView(static_cast<size_t>(raw - v1) + 1u);
            return;
        }
    }

    switch (cmd) {
        // ---- Autozoom commands ----
        case FractalCommand::AutoZoomFeatureWithCheckpointSave:
            OnAutoZoomFeatureWithCheckpointSave();
            return;
        case FractalCommand::AutoZoomFeatureWithoutCheckpointSave:
            OnAutoZoomFeatureWithoutCheckpointSave();
            return;
        case FractalCommand::AutoZoomMax:
            OnAutoZoomMax();
            return;
        case FractalCommand::AutoZoomFilament:
            OnAutoZoomFilament();
            return;

        // ---- Synthetic shortcut commands ----
        case FractalCommand::CenterViewClearPerturbation:
            OnCenterViewClearPerturbation();
            return;
        case FractalCommand::ResetCompressionDefaults:
            OnResetCompressionDefaults();
            return;
        case FractalCommand::LaThresholdScaleIncrease:
            OnLaThresholdScaleIncrease();
            return;
        case FractalCommand::LaThresholdScaleDecrease:
            OnLaThresholdScaleDecrease();
            return;
        case FractalCommand::LaPeriodDetectionIncrease:
            OnLaPeriodDetectionIncrease();
            return;
        case FractalCommand::LaPeriodDetectionDecrease:
            OnLaPeriodDetectionDecrease();
            return;
        case FractalCommand::RecalcCurrentCopyDetails:
        case FractalCommand::RecalcClearMediumCopyDetails:
        case FractalCommand::RecalcClearAllCopyDetails:
        case FractalCommand::RecalcClearLaCopyDetails:
        case FractalCommand::CurrentSettings:
        case FractalCommand::CurPos:
            OnDetails(cmd);
            return;
        case FractalCommand::IntermediateCompressionIncrease:
            OnIntermediateCompressionIncrease();
            return;
        case FractalCommand::IntermediateCompressionDecrease:
            OnIntermediateCompressionDecrease();
            return;
        case FractalCommand::LowCompressionIncrease:
            OnLowCompressionIncrease();
            return;
        case FractalCommand::LowCompressionDecrease:
            OnLowCompressionDecrease();
            return;
        case FractalCommand::PaletteAuxDepthNext:
            OnPaletteAuxDepthNext();
            return;
        case FractalCommand::PaletteAuxDepthPrevious:
            OnPaletteAuxDepthPrevious();
            return;
        case FractalCommand::PaletteDepthNext:
            OnPaletteDepthNext();
            return;
        case FractalCommand::RecalcClearAllSquareView:
            OnRecalcClearAllSquareView();
            return;

        // ---- Help / Window ----
        case FractalCommand::ShowHotkeys:
            OnShowHotkeys();
            return;
        case FractalCommand::ViewsHelp:
            OnViewsHelp();
            return;
        case FractalCommand::HelpAlg:
            OnHelpAlg();
            return;
        case FractalCommand::SquareView:
            OnSquareView();
            return;
        case FractalCommand::Repainting:
            OnRepainting();
            return;
        case FractalCommand::Windowed:
            OnWindowed();
            return;
        case FractalCommand::WindowedSq:
            OnWindowedSq();
            return;
        case FractalCommand::Minimize:
            OnMinimize();
            return;
        case FractalCommand::Exit:
            OnExit();
            return;

        // ---- Navigate ----
        case FractalCommand::Back:
            OnBack();
            return;
        case FractalCommand::CenterView:
            OnCenterView();
            return;
        case FractalCommand::ZoomIn:
            OnZoomIn();
            return;
        case FractalCommand::ZoomOut:
            OnZoomOut();
            return;
        case FractalCommand::FeatureFinderDirect:
            OnFeatureFinderDirect();
            return;
        case FractalCommand::FeatureFinderDirectScan:
            OnFeatureFinderDirectScan();
            return;
        case FractalCommand::FeatureFinderPt:
            OnFeatureFinderPt();
            return;
        case FractalCommand::FeatureFinderPtScan:
            OnFeatureFinderPtScan();
            return;
        case FractalCommand::FeatureFinderLa:
            OnFeatureFinderLa();
            return;
        case FractalCommand::FeatureFinderLaScan:
            OnFeatureFinderLaScan();
            return;
        case FractalCommand::FeatureFinderZoom:
            OnFeatureFinderZoom();
            return;
        case FractalCommand::FeatureFinderClear:
            OnFeatureFinderClear();
            return;
        case FractalCommand::FeatureFinderResume:
            OnFeatureFinderResume();
            return;
        case FractalCommand::NrInnerLoopAuto:
            OnNrInnerLoop(NRInnerLoopBackend::Auto);
            return;
        case FractalCommand::NrInnerLoopGpu:
            OnNrInnerLoop(NRInnerLoopBackend::GPU);
            return;
        case FractalCommand::NrInnerLoopGpuDirect:
            OnNrInnerLoop(NRInnerLoopBackend::GpuDirect);
            return;
        case FractalCommand::NrInnerLoopGpuNtt:
            OnNrInnerLoop(NRInnerLoopBackend::GpuNtt);
            return;
        case FractalCommand::NrInnerLoopCpu:
            OnNrInnerLoop(NRInnerLoopBackend::CpuMT);
            return;
        case FractalCommand::NrInnerLoopCpuSt:
            OnNrInnerLoop(NRInnerLoopBackend::CpuST);
            return;

        // ---- Built-In Views ----
        case FractalCommand::StandardView:
            OnStandardView();
            return;

        // ---- Antialiasing ----
        case FractalCommand::GpuAntialiasing1x:
            OnGpuAntialiasing1x();
            return;
        case FractalCommand::GpuAntialiasing4x:
            OnGpuAntialiasing4x();
            return;
        case FractalCommand::GpuAntialiasing9x:
            OnGpuAntialiasing9x();
            return;
        case FractalCommand::GpuAntialiasing16x:
            OnGpuAntialiasing16x();
            return;

        // ---- Iterations ----
        case FractalCommand::ResetIterations:
            OnResetIterations();
            return;
        case FractalCommand::IncreaseIterations1p5x:
            OnIncreaseIterations1p5x();
            return;
        case FractalCommand::IncreaseIterations6x:
            OnIncreaseIterations6x();
            return;
        case FractalCommand::IncreaseIterations24x:
            OnIncreaseIterations24x();
            return;
        case FractalCommand::DecreaseIterations:
            OnDecreaseIterations();
            return;
        case FractalCommand::Iterations32Bit:
            OnIterations32Bit();
            return;
        case FractalCommand::Iterations64Bit:
            OnIterations64Bit();
            return;

        // ---- Iteration Precision ----
        case FractalCommand::IterationPrecision1x:
            OnIterationPrecision1x();
            return;
        case FractalCommand::IterationPrecision2x:
            OnIterationPrecision2x();
            return;
        case FractalCommand::IterationPrecision3x:
            OnIterationPrecision3x();
            return;
        case FractalCommand::IterationPrecision4x:
            OnIterationPrecision4x();
            return;

        // ---- Perturbation ----
        case FractalCommand::OverrideReferenceOrbitPrecision:
            OnOverrideReferenceOrbitPrecision();
            return;
        case FractalCommand::PerturbClearAll:
            OnPerturbClearAll();
            return;
        case FractalCommand::PerturbClearMed:
            OnPerturbClearMed();
            return;
        case FractalCommand::PerturbClearHigh:
            OnPerturbClearHigh();
            return;
        case FractalCommand::PerturbationAuto:
            OnPerturbationAuto();
            return;
        case FractalCommand::PerturbationSinglethread:
            OnPerturbationSinglethread();
            return;
        case FractalCommand::PerturbationMultithread:
            OnPerturbationMultithread();
            return;
        case FractalCommand::PerturbationSinglethreadPeriodicity:
            OnPerturbationSinglethreadPeriodicity();
            return;
        case FractalCommand::PerturbationMultithread2Periodicity:
            OnPerturbationMultithread2Periodicity();
            return;
        case FractalCommand::PerturbationMultithread9KaratsubaPeriodicity:
            OnPerturbationMultithread9KaratsubaPeriodicity();
            return;
        case FractalCommand::PerturbationMultithread9KaratsubaDynamicPrecision:
            OnPerturbationMultithread9KaratsubaDynamicPrecision();
            return;
        case FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighStmed:
            OnPerturbationMt2PerturbMthighStmed();
            return;
        case FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed1:
            OnPerturbationMt2PerturbMthighMtmed1();
            return;
        case FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed2:
            OnPerturbationMt2PerturbMthighMtmed2();
            return;
        case FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed3:
            OnPerturbationMt2PerturbMthighMtmed3();
            return;
        case FractalCommand::PerturbationMultithread2PeriodicityPerturbMthighMtmed4:
            OnPerturbationMt2PerturbMthighMtmed4();
            return;
        case FractalCommand::PerturbationMultithread5Periodicity:
            OnPerturbationMultithread5Periodicity();
            return;
        case FractalCommand::PerturbationGpuDirect:
            GetFractal().EnqueueMutation("use direct GPU reference orbit", [](Fractal &f) {
                f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::GpuDirect);
            });
            return;
        case FractalCommand::PerturbationGpu:
            OnPerturbationGpu();
            return;
        case FractalCommand::PerturbationLoad:
            OnPerturbationLoad();
            return;
        case FractalCommand::PerturbationSave:
            OnPerturbationSave();
            return;

        // ---- Memory / Autosave ----
        case FractalCommand::PerturbAutosaveOnDelete:
            OnPerturbAutosaveOnDelete();
            return;
        case FractalCommand::PerturbAutosaveOn:
            OnPerturbAutosaveOn();
            return;
        case FractalCommand::PerturbAutosaveOff:
            OnPerturbAutosaveOff();
            return;

        // ---- Palette ----
        case FractalCommand::PaletteType0:
            OnPaletteType0();
            return;
        case FractalCommand::PaletteType1:
            OnPaletteType1();
            return;
        case FractalCommand::PaletteType2:
            OnPaletteType2();
            return;
        case FractalCommand::PaletteType3:
            OnPaletteType3();
            return;
        case FractalCommand::PaletteType4:
            OnPaletteType4();
            return;
        case FractalCommand::PaletteType5:
            OnPaletteType5();
            return;
        case FractalCommand::CreateNewPalette:
            OnCreateNewPalette();
            return;
        case FractalCommand::LoadCustomPalette:
            OnLoadCustomPalette();
            return;
        case FractalCommand::Palette5:
            OnPalette5();
            return;
        case FractalCommand::Palette6:
            OnPalette6();
            return;
        case FractalCommand::Palette8:
            OnPalette8();
            return;
        case FractalCommand::Palette12:
            OnPalette12();
            return;
        case FractalCommand::Palette16:
            OnPalette16();
            return;
        case FractalCommand::Palette20:
            OnPalette20();
            return;
        case FractalCommand::PaletteRotate:
            OnPaletteRotate();
            return;

        // ---- Save / Load ----
        case FractalCommand::SaveLocation:
            OnSaveLocation();
            return;
        case FractalCommand::SaveHiResBmp:
            OnSaveHiResBmp();
            return;
        case FractalCommand::SaveItersText:
            OnSaveItersText();
            return;
        case FractalCommand::SaveBmp:
            OnSaveBmp();
            return;
        case FractalCommand::ExportZoomMovie:
            OnExportZoomMovie();
            return;
        case FractalCommand::SaveRefOrbitText:
            OnSaveRefOrbitText();
            return;
        case FractalCommand::SaveRefOrbitTextSimple:
            OnSaveRefOrbitTextSimple();
            return;
        case FractalCommand::SaveRefOrbitTextMax:
            OnSaveRefOrbitTextMax();
            return;
        case FractalCommand::SaveRefOrbitImagMax:
            OnSaveRefOrbitImagMax();
            return;
        case FractalCommand::DiffRefOrbitImagMax:
            OnDiffRefOrbitImagMax();
            return;
        case FractalCommand::LoadLocation:
            OnLoadLocation();
            return;
        case FractalCommand::LoadEnterLocation:
            OnLoadEnterLocation();
            return;
        case FractalCommand::LoadRefOrbitImagMax:
            OnLoadRefOrbitImagMax();
            return;
        case FractalCommand::LoadRefOrbitImagMaxSaved:
            OnLoadRefOrbitImagMaxSaved();
            return;

        // ---- Tests / Benchmarks ----
        case FractalCommand::BenchmarkFull:
            OnBenchmarkFull();
            return;
        case FractalCommand::BenchmarkInt:
            OnBenchmarkInt();
            return;

        // ---- LA ----
        case FractalCommand::LaMultithreaded:
            OnLaMultithreaded();
            return;
        case FractalCommand::LaSinglethreaded:
            OnLaSinglethreaded();
            return;
        case FractalCommand::LaSettings1:
            OnLaSettings1();
            return;
        case FractalCommand::LaSettings2:
            OnLaSettings2();
            return;
        case FractalCommand::LaSettings3:
            OnLaSettings3();
            return;

        default:
            break;
    }

    throw FractalSharkSeriousException("Unhandled FractalCommand in ExecuteCommand");
}

// ---- Algorithm selection --------------------------------------------------
void
PortableCommandHandlers::OnSetAlgorithm(::RenderAlgorithmEnum alg)
{
    auto entry = GetRenderAlgorithmTupleEntry(alg);
    GetFractal().EnqueueMutation("change render algorithm", [entry](Fractal &f) {
        [[maybe_unused]] const bool ok = f.SetRenderAlgorithm(entry);
    });
}

// ---- Synthetic shortcut command hooks -------------------------------------
void
PortableCommandHandlers::OnAutoZoomFeatureWithoutCheckpointSave()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().AutoZoom<Fractal::AutoZoomHeuristic::FeatureNoSave>(pt.X, pt.Y);
}

void
PortableCommandHandlers::OnCenterViewClearPerturbation()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().EnqueueCommand("center and clear perturbation", [x = pt.X, y = pt.Y](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.CenterAtPoint(x, y);
    });
}

void
PortableCommandHandlers::OnResetCompressionDefaults()
{
    GetFractal().EnqueueCommand("reset compression defaults", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.DefaultCompressionErrorExp(Fractal::CompressionError::Low);
        f.DefaultCompressionErrorExp(Fractal::CompressionError::Intermediate);
    });
}

void
PortableCommandHandlers::OnLaThresholdScaleIncrease()
{
    GetFractal().EnqueueCommand("increase LA threshold scale", [](Fractal &f) {
        auto &laParameters = f.GetLAParameters();
        laParameters.AdjustLAThresholdScaleExponent(1);
        laParameters.AdjustLAThresholdCScaleExponent(1);
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
        f.ForceRecalc();
    });
}

void
PortableCommandHandlers::OnLaThresholdScaleDecrease()
{
    GetFractal().EnqueueCommand("decrease LA threshold scale", [](Fractal &f) {
        auto &laParameters = f.GetLAParameters();
        laParameters.AdjustLAThresholdScaleExponent(-1);
        laParameters.AdjustLAThresholdCScaleExponent(-1);
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
        f.ForceRecalc();
    });
}

void
PortableCommandHandlers::OnLaPeriodDetectionIncrease()
{
    GetFractal().EnqueueCommand("increase LA period detection", [](Fractal &f) {
        auto &laParameters = f.GetLAParameters();
        laParameters.AdjustPeriodDetectionThreshold2Exponent(1);
        laParameters.AdjustStage0PeriodDetectionThreshold2Exponent(1);
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
        f.ForceRecalc();
    });
}

void
PortableCommandHandlers::OnLaPeriodDetectionDecrease()
{
    GetFractal().EnqueueCommand("decrease LA period detection", [](Fractal &f) {
        auto &laParameters = f.GetLAParameters();
        laParameters.AdjustPeriodDetectionThreshold2Exponent(-1);
        laParameters.AdjustStage0PeriodDetectionThreshold2Exponent(-1);
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
        f.ForceRecalc();
    });
}

void
PortableCommandHandlers::OnDetails(FractalCommand command)
{
    auto *pool = GetFractal().GetRenderPool();
    if (!pool)
        return;

    const bool settings = command == FractalCommand::CurrentSettings;
    const bool displayed = command == FractalCommand::CurPos;
    const char *title = settings    ? "Current Settings"
                        : displayed ? "Displayed Render Details"
                                    : "Recalculated Render Details";
    std::optional<PresentedViewState> view;
    std::string body;
    std::string clipboard;
    if (settings)
        view = pool->GetCurrentSettings();
    else if (displayed)
        pool->DescribeDisplayed(body, clipboard);
    else {
        // Recalculation hotkeys request this exact calculation. Waiting for
        // the next swap can pick up an older frame or deadlock a host presenter.
        auto pending = pool->RecalculateForDetails("recalculate render details", [command](Fractal &f) {
            if (command == FractalCommand::RecalcClearMediumCopyDetails)
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::MediumRes);
            else if (command == FractalCommand::RecalcClearAllCopyDetails)
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
            else if (command == FractalCommand::RecalcClearLaCopyDetails)
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
            f.ForceRecalc();
        });
        while (pending.wait_for(std::chrono::milliseconds(33)) != std::future_status::ready)
            PumpDetailsWait();
        view = pending.get();
    }

    if (!view && body.empty()) {
        ShowRenderDetails(
            title, displayed ? "No render has been displayed yet." : "Render details are unavailable.");
        return;
    }
    if (view)
        Fractal::FormatRenderDetails(*view, settings, false, body, clipboard);
    if (Environment::SetClipboardText(clipboard))
        body += "\r\nDetails and coordinates copied to the clipboard.";
    else
        body += "\r\nCould not copy details to the clipboard.";
    ShowRenderDetails(title, body);
}

void
PortableCommandHandlers::OnIntermediateCompressionIncrease()
{
    GetFractal().EnqueueCommand("increase intermediate compression", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.IncCompressionError(Fractal::CompressionError::Intermediate, 10);
    });
}

void
PortableCommandHandlers::OnIntermediateCompressionDecrease()
{
    GetFractal().EnqueueCommand("decrease intermediate compression", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.DecCompressionError(Fractal::CompressionError::Intermediate, 10);
    });
}

void
PortableCommandHandlers::OnLowCompressionIncrease()
{
    GetFractal().EnqueueCommand("increase low compression", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.IncCompressionError(Fractal::CompressionError::Low, 1);
    });
}

void
PortableCommandHandlers::OnLowCompressionDecrease()
{
    GetFractal().EnqueueCommand("decrease low compression", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.DecCompressionError(Fractal::CompressionError::Low, 1);
    });
}

void
PortableCommandHandlers::OnPaletteAuxDepthNext()
{
    GetFractal().EnqueueCommand("next auxiliary palette depth",
                                [](Fractal &f) { f.UseNextPaletteAuxDepth(1); });
}

void
PortableCommandHandlers::OnPaletteAuxDepthPrevious()
{
    GetFractal().EnqueueCommand("previous auxiliary palette depth",
                                [](Fractal &f) { f.UseNextPaletteAuxDepth(-1); });
}

void
PortableCommandHandlers::OnPaletteDepthNext()
{
    GetFractal().EnqueueCommand("next palette depth", [](Fractal &f) { f.UseNextPaletteDepth(); });
}

void
PortableCommandHandlers::OnRecalcClearAllSquareView()
{
    GetFractal().EnqueueCommand("clear perturbation and square view", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
        f.SquareCurrentView();
    });
}

// ---- Help / Window --------------------------------------------------------
void
PortableCommandHandlers::OnSquareView()
{
    GetFractal().EnqueueCommand("square view", [](Fractal &f) { f.SquareCurrentView(); });
}

void
PortableCommandHandlers::OnRepainting()
{
    GetFractal().EnqueueCommand("toggle repainting", [](Fractal &f) { f.ToggleRepainting(); }, false);
}

// ---- Navigate -------------------------------------------------------------
void
PortableCommandHandlers::OnBack()
{
    GetFractal().EnqueueCommand("go back", [](Fractal &f) { f.Back(); });
}

void
PortableCommandHandlers::OnCenterView()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().EnqueueNavigation(
        "center view", [x = pt.X, y = pt.Y](Fractal &f) { f.CenterAtPoint(x, y); }, true);
}

void
PortableCommandHandlers::OnZoomIn()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().EnqueueNavigation(
        "zoom in", [x = pt.X, y = pt.Y](Fractal &f) { f.ZoomRecentered(x, y, -.45); }, true);
}

void
PortableCommandHandlers::OnZoomOut()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().EnqueueNavigation(
        "zoom out", [x = pt.X, y = pt.Y](Fractal &f) { f.ZoomRecentered(x, y, 1); }, true);
}

void
PortableCommandHandlers::OnAutoZoomMax()
{
    GetFractal().AutoZoom<Fractal::AutoZoomHeuristic::Max>();
}

void
PortableCommandHandlers::OnAutoZoomFilament()
{
    GetFractal().AutoZoom<Fractal::AutoZoomHeuristic::FilamentTip>();
}

void
PortableCommandHandlers::OnFeatureFinder(FeatureFinderMode mode)
{
    const MenuPoint pt = GetMenuMousePos();
    // Reset before the command. An abort inside the search must also stop
    // the render that would otherwise follow it.
    GetFractal().EnqueueCommand(
        "find periodic point",
        [x = pt.X, y = pt.Y, mode](Fractal &f) {
            f.ResetStopCalculating();
            f.TryFindPeriodicPoint(x, y, mode);
        },
        true,
        RenderPresentationMode::Immediate,
        0,
        false);
}

void
PortableCommandHandlers::OnFeatureFinderDirect()
{
    OnFeatureFinder(FeatureFinderMode::Direct);
}

void
PortableCommandHandlers::OnFeatureFinderDirectScan()
{
    OnFeatureFinder(FeatureFinderMode::DirectScan);
}

void
PortableCommandHandlers::OnFeatureFinderPt()
{
    OnFeatureFinder(FeatureFinderMode::PT);
}

void
PortableCommandHandlers::OnFeatureFinderPtScan()
{
    OnFeatureFinder(FeatureFinderMode::PTScan);
}

void
PortableCommandHandlers::OnFeatureFinderLa()
{
    OnFeatureFinder(FeatureFinderMode::LA);
}

void
PortableCommandHandlers::OnFeatureFinderLaScan()
{
    OnFeatureFinder(FeatureFinderMode::LAScan);
}

void
PortableCommandHandlers::OnFeatureFinderZoom()
{
    const MenuPoint pt = GetMenuMousePos();
    GetFractal().EnqueueCommand(
        "zoom to found feature",
        [x = pt.X, y = pt.Y](Fractal &f) {
            f.ResetStopCalculating();
            f.ZoomToFoundFeature(x, y);
        },
        true,
        RenderPresentationMode::Immediate,
        0,
        false);
}

void
PortableCommandHandlers::OnFeatureFinderClear()
{
    // Clearing is an ordered state change. Publish a new overlay snapshot
    // even if another render arrives immediately after this command.
    GetFractal().EnqueueCommand(
        "clear found features",
        [](Fractal &f) { f.ClearAllFoundFeatures(); },
        false,
        RenderPresentationMode::Immediate,
        0,
        true);
}

void
PortableCommandHandlers::OnFeatureFinderResume()
{
    GetFractal().EnqueueCommand(
        "resume Newton refinement",
        [](Fractal &f) {
            f.ResetStopCalculating();
            f.ResumeNRFromCheckpoint();
        },
        true,
        RenderPresentationMode::Immediate,
        0,
        false);
}

void
PortableCommandHandlers::OnNrInnerLoop(NRInnerLoopBackend backend)
{
    GetFractal().EnqueueMutation("select Newton refinement backend",
                                 [backend](Fractal &f) { f.SetNRInnerLoopBackend(backend); });
}

// ---- Built-In Views -------------------------------------------------------
void
PortableCommandHandlers::OnStandardView()
{
    GetFractal().EnqueueCommand("standard view", [](Fractal &f) { f.View(0); });
}

void
PortableCommandHandlers::OnSelectBuiltInView(size_t oneBasedIndex)
{
    GetFractal().EnqueueCommand("select built-in view",
                                [oneBasedIndex](Fractal &f) { f.View(oneBasedIndex); });
}

// ---- Antialiasing ---------------------------------------------------------
void
PortableCommandHandlers::OnGpuAntialiasing1x()
{
    SetGpuAntialiasing("set 1x antialiasing", 1);
}

void
PortableCommandHandlers::OnGpuAntialiasing4x()
{
    SetGpuAntialiasing("set 4x antialiasing", 2);
}

void
PortableCommandHandlers::OnGpuAntialiasing9x()
{
    SetGpuAntialiasing("set 9x antialiasing", 3);
}

void
PortableCommandHandlers::OnGpuAntialiasing16x()
{
    SetGpuAntialiasing("set 16x antialiasing", 4);
}

void
PortableCommandHandlers::SetGpuAntialiasing(std::string_view operationName, uint32_t factor)
{
    GetFractal().EnqueueMutation(
        operationName, [factor](Fractal &f) { f.ResetDimensions(SIZE_MAX, SIZE_MAX, factor); });
}

// ---- Iterations -----------------------------------------------------------
namespace {
void
multiplyIterations(Fractal &f, double factor)
{
    if (f.GetIterType() == IterTypeEnum::Bits32) {
        uint64_t curIters = f.GetNumIterations<uint32_t>();
        curIters = static_cast<uint64_t>(static_cast<double>(curIters) * factor);
        f.SetNumIterations<uint32_t>(curIters);
    } else {
        uint64_t curIters = f.GetNumIterations<uint64_t>();
        curIters = static_cast<uint64_t>(static_cast<double>(curIters) * factor);
        f.SetNumIterations<uint64_t>(curIters);
    }
}
} // namespace

void
PortableCommandHandlers::OnResetIterations()
{
    GetFractal().EnqueueCommand("reset iterations", [](Fractal &f) { f.ResetNumIterations(); });
}

void
PortableCommandHandlers::OnIncreaseIterations1p5x()
{
    GetFractal().EnqueueCommand("increase iterations 1.5x",
                                [](Fractal &f) { multiplyIterations(f, 1.5); });
}

void
PortableCommandHandlers::OnIncreaseIterations6x()
{
    GetFractal().EnqueueCommand("increase iterations 6x",
                                [](Fractal &f) { multiplyIterations(f, 6.0); });
}

void
PortableCommandHandlers::OnIncreaseIterations24x()
{
    GetFractal().EnqueueCommand("increase iterations 24x",
                                [](Fractal &f) { multiplyIterations(f, 24.0); });
}

void
PortableCommandHandlers::OnDecreaseIterations()
{
    GetFractal().EnqueueCommand("decrease iterations",
                                [](Fractal &f) { multiplyIterations(f, 2.0 / 3.0); });
}

void
PortableCommandHandlers::OnIterations32Bit()
{
    GetFractal().EnqueueMutation("use 32-bit iterations",
                                 [](Fractal &f) { f.SetIterType(IterTypeEnum::Bits32); });
}

void
PortableCommandHandlers::OnIterations64Bit()
{
    GetFractal().EnqueueMutation("use 64-bit iterations",
                                 [](Fractal &f) { f.SetIterType(IterTypeEnum::Bits64); });
}

// ---- Iteration precision --------------------------------------------------
void
PortableCommandHandlers::OnIterationPrecision1x()
{
    SetIterationPrecision("set iteration precision 1x", 1);
}

void
PortableCommandHandlers::OnIterationPrecision2x()
{
    SetIterationPrecision("set iteration precision 2x", 4);
}

void
PortableCommandHandlers::OnIterationPrecision3x()
{
    SetIterationPrecision("set iteration precision 3x", 8);
}

void
PortableCommandHandlers::OnIterationPrecision4x()
{
    SetIterationPrecision("set iteration precision 4x", 16);
}

void
PortableCommandHandlers::SetIterationPrecision(std::string_view operationName, uint32_t precision)
{
    GetFractal().EnqueueMutation(operationName,
                                 [precision](Fractal &f) { f.SetIterationPrecision(precision); });
}

// ---- Perturbation ---------------------------------------------------------
void
PortableCommandHandlers::OnPerturbClearAll()
{
    GetFractal().EnqueueMutation("clear all perturbation results", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
    });
}

void
PortableCommandHandlers::OnPerturbClearMed()
{
    GetFractal().EnqueueMutation("clear medium perturbation results", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::MediumRes);
    });
}

void
PortableCommandHandlers::OnPerturbClearHigh()
{
    GetFractal().EnqueueMutation("clear high perturbation results", [](Fractal &f) {
        f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::HighRes);
    });
}

void
PortableCommandHandlers::OnPerturbationAuto()
{
    GetFractal().EnqueueMutation("set perturbation algorithm auto", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    });
}

void
PortableCommandHandlers::OnPerturbationSinglethread()
{
    GetFractal().EnqueueMutation("set perturbation algorithm single-threaded", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::ST);
    });
}

void
PortableCommandHandlers::OnPerturbationMultithread()
{
    GetFractal().EnqueueMutation("set perturbation algorithm multithreaded", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MT);
    });
}

void
PortableCommandHandlers::OnPerturbationSinglethreadPeriodicity()
{
    GetFractal().EnqueueMutation("set perturbation algorithm ST periodicity", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    });
}

void
PortableCommandHandlers::OnPerturbationMultithread9KaratsubaPeriodicity()
{
    GetFractal().EnqueueCommand("set perturbation algorithm MT9 Karatsuba periodicity", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity9Karatsuba);
    });
}

void
PortableCommandHandlers::OnPerturbationMultithread9KaratsubaDynamicPrecision()
{
    GetFractal().EnqueueCommand("set perturbation algorithm MT9 dynamic precision", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision);
    });
}

void
PortableCommandHandlers::OnPerturbationMultithread2Periodicity()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT periodicity", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3);
    });
}

void
PortableCommandHandlers::OnPerturbationMt2PerturbMthighStmed()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT high ST medium", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed);
    });
}

void
PortableCommandHandlers::OnPerturbationMt2PerturbMthighMtmed1()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT high MT medium 1", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1);
    });
}

void
PortableCommandHandlers::OnPerturbationMt2PerturbMthighMtmed2()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT high MT medium 2", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2);
    });
}

void
PortableCommandHandlers::OnPerturbationMt2PerturbMthighMtmed3()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT high MT medium 3", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3);
    });
}

void
PortableCommandHandlers::OnPerturbationMt2PerturbMthighMtmed4()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT high MT medium 4", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4);
    });
}

void
PortableCommandHandlers::OnPerturbationMultithread5Periodicity()
{
    GetFractal().EnqueueMutation("set perturbation algorithm MT periodicity 5", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::MTPeriodicity5);
    });
}

void
PortableCommandHandlers::OnPerturbationGpu()
{
    GetFractal().EnqueueMutation("use NTT GPU reference orbit", [](Fractal &f) {
        f.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::GPU);
    });
}

void
PortableCommandHandlers::OnPerturbationLoad()
{
    GetFractal().EnqueueMutation("load perturbation orbits",
                                 [](Fractal &f) { f.LoadPerturbationOrbits(); });
}

void
PortableCommandHandlers::OnPerturbationSave()
{
    GetFractal().EnqueueMutation("save perturbation orbits",
                                 [](Fractal &f) { f.SavePerturbationOrbits(); });
}

// ---- Autosave -------------------------------------------------------------
void
PortableCommandHandlers::OnPerturbAutosaveOnDelete()
{
    GetFractal().EnqueueMutation("enable autosave without saving", [](Fractal &f) {
        f.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
    });
}

void
PortableCommandHandlers::OnPerturbAutosaveOn()
{
    GetFractal().EnqueueMutation("enable autosave with saving", [](Fractal &f) {
        f.SetResultsAutosave(AddPointOptions::EnableWithSave);
    });
}

void
PortableCommandHandlers::OnPerturbAutosaveOff()
{
    GetFractal().EnqueueMutation("disable autosave",
                                 [](Fractal &f) { f.SetResultsAutosave(AddPointOptions::DontSave); });
}

// ---- Palette --------------------------------------------------------------
namespace {
void
applyPaletteType(Fractal &f, FractalPaletteType type)
{
    f.UsePaletteType(type);
    if (type == FractalPaletteType::Default) {
        f.UsePalette(static_cast<int>(FractalPalette::DefaultPaletteDepth));
        f.SetPaletteAuxDepth(0);
    }
}
} // namespace

void
PortableCommandHandlers::OnPaletteType0()
{
    GetFractal().EnqueueCommand("use basic palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Basic); });
}

void
PortableCommandHandlers::OnPaletteType1()
{
    GetFractal().EnqueueCommand("use default palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Default); });
}

void
PortableCommandHandlers::OnPaletteType2()
{
    GetFractal().EnqueueCommand("use patriotic palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Patriotic); });
}

void
PortableCommandHandlers::OnPaletteType3()
{
    GetFractal().EnqueueCommand("use summer palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Summer); });
}

void
PortableCommandHandlers::OnPaletteType4()
{
    GetFractal().EnqueueCommand("use random palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Random); });
}

void
PortableCommandHandlers::OnPaletteType5()
{
    GetFractal().EnqueueCommand("use custom palette",
                                [](Fractal &f) { applyPaletteType(f, FractalPaletteType::Custom); });
}

void
PortableCommandHandlers::OnCreateNewPalette()
{
    GetFractal().EnqueueCommand("create random palette", [](Fractal &f) {
        f.CreateNewFractalPalette();
        f.UsePaletteType(FractalPaletteType::Random);
    });
}

void
PortableCommandHandlers::SetPaletteDepth(size_t paletteDepthIndex)
{
    const int paletteDepth = static_cast<int>(FractalPalette::PaletteDepths[paletteDepthIndex]);
    const std::string operationName = "use palette depth " + std::to_string(paletteDepth);
    GetFractal().EnqueueCommand(operationName,
                                [paletteDepth](Fractal &f) { f.UsePalette(paletteDepth); });
}

void
PortableCommandHandlers::OnPalette5()
{
    SetPaletteDepth(0);
}

void
PortableCommandHandlers::OnPalette6()
{
    SetPaletteDepth(1);
}

void
PortableCommandHandlers::OnPalette8()
{
    SetPaletteDepth(2);
}

void
PortableCommandHandlers::OnPalette12()
{
    SetPaletteDepth(3);
}

void
PortableCommandHandlers::OnPalette16()
{
    SetPaletteDepth(4);
}

void
PortableCommandHandlers::OnPalette20()
{
    SetPaletteDepth(5);
}

void
PortableCommandHandlers::OnPaletteRotate()
{
    auto &fractal = GetFractal();
    fractal.ResetStopCalculating();
    if (auto *pool = fractal.GetRenderPool()) {
        pool->Drain();
    }

    const uint64_t presentationGroup = fractal.BeginPacedAnimation();
    while (!fractal.GetStopCalculating()) {
        auto handle = fractal.EnqueuePaletteRecolor(
            "rotate palette",
            [](Fractal &f) { f.RotateFractalPalette(10); },
            false,
            RenderPresentationMode::PacedAnimation,
            presentationGroup);
        handle.Wait();
        Environment::PumpUIEvents();
    }

    fractal.CancelPacedAnimation(presentationGroup);
    fractal.EnqueuePaletteRecolor(
               "reset palette", [](Fractal &f) { f.ResetFractalPalette(); }, false)
        .Wait();
    fractal.ResetStopCalculating();
}

// ---- Tests / Benchmarks ---------------------------------------------------
void
PortableCommandHandlers::OnBenchmarkFull()
{
    Environment::WaitCursor waitCursor;
    FractalShark::BenchmarkFractal(GetFractal(), RefOrbitCalc::PerturbationResultType::All);
}

void
PortableCommandHandlers::OnBenchmarkInt()
{
    Environment::WaitCursor waitCursor;
    FractalShark::BenchmarkFractal(GetFractal(), RefOrbitCalc::PerturbationResultType::MediumRes);
}

// ---- LA -------------------------------------------------------------------
void
PortableCommandHandlers::OnLaMultithreaded()
{
    GetFractal().EnqueueMutation("set LA multithreading", [](Fractal &f) {
        f.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
    });
}

void
PortableCommandHandlers::OnLaSinglethreaded()
{
    GetFractal().EnqueueMutation("set LA single-threading", [](Fractal &f) {
        f.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
    });
}

void
PortableCommandHandlers::OnLaSettings1()
{
    GetFractal().EnqueueMutation("set LA maximum accuracy defaults", [](Fractal &f) {
        f.GetLAParameters().SetDefaults(LAParameters::LADefaults::MaxAccuracy);
    });
}

void
PortableCommandHandlers::OnLaSettings2()
{
    GetFractal().EnqueueMutation("set LA maximum performance defaults", [](Fractal &f) {
        f.GetLAParameters().SetDefaults(LAParameters::LADefaults::MaxPerf);
    });
}

void
PortableCommandHandlers::OnLaSettings3()
{
    GetFractal().EnqueueMutation("set LA minimum memory defaults", [](Fractal &f) {
        f.GetLAParameters().SetDefaults(LAParameters::LADefaults::MinMemory);
    });
}

} // namespace FractalShark
