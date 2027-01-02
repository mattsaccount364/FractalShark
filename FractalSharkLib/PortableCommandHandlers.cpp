// PortableCommandHandlers.cpp
// Platform-independent command implementations shared by the native GUI shells.

#include "stdafx.h"
#include "PortableCommandHandlers.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include <utility>

#include "AlgCmds.h"
#include "Environment.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "MenuState.h"
#include "RefOrbit/RefOrbitCalc.h"
#include "RefOrbit/RefOrbitStorageCommands.h"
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

CommandEffect
EffectOf(FractalCommand command) noexcept
{
    if (command >= FractalCommand::StandardView && command <= FractalCommand::View40)
        return CommandEffect::Render;
    if (TryFindAlgForCommand(command) || RefOrbitBackendPolicy::FromCommand(command) ||
        RefOrbitStorageFromCommand(command))
        return CommandEffect::Deferred;
    for (const auto &choice : FeatureFinderChoices)
        if (choice.Command == command)
            return CommandEffect::Plain;
    for (const auto &choice : FeatureAutoZoomChoices)
        if (choice.Command == command)
            return CommandEffect::Plain;
    switch (command) {
        case FractalCommand::About:
        case FractalCommand::ShowHotkeys:
        case FractalCommand::ViewsHelp:
        case FractalCommand::HelpAlg:
        case FractalCommand::Windowed:
        case FractalCommand::WindowedSq:
        case FractalCommand::Minimize:
        case FractalCommand::CurPos:
        case FractalCommand::Exit:
        case FractalCommand::PerturbationSave:
        case FractalCommand::PerturbAutosaveOnDelete:
        case FractalCommand::PerturbAutosaveOn:
        case FractalCommand::PerturbAutosaveOff:
        case FractalCommand::SaveLocation:
        case FractalCommand::SaveItersText:
        case FractalCommand::SaveBmp:
        case FractalCommand::ExportZoomMovie:
        case FractalCommand::SaveRefOrbitText:
        case FractalCommand::SaveRefOrbitTextSimple:
        case FractalCommand::SaveRefOrbitTextMax:
        case FractalCommand::SaveRefOrbitImagMax:
        case FractalCommand::SaveRefOrbitImagExact:
        case FractalCommand::DiffRefOrbitImagMax:
        case FractalCommand::CurrentSettings:
        case FractalCommand::PinReferenceOrbit:
        case FractalCommand::FailOnHierarchicalRestart:
            return CommandEffect::Plain;
        case FractalCommand::SquareView:
        case FractalCommand::Back:
        case FractalCommand::CenterView:
        case FractalCommand::ZoomIn:
        case FractalCommand::ZoomOut:
        case FractalCommand::AutoZoomFeatureWithoutCheckpointSave:
        case FractalCommand::AutoZoomMax:
        case FractalCommand::FeatureFinderZoom:
        case FractalCommand::AutoZoomFilament:
        case FractalCommand::FeatureFinderResume:
        case FractalCommand::LoadLocation:
        case FractalCommand::LoadEnterLocation:
        case FractalCommand::LoadRefOrbitImagMax:
        case FractalCommand::LoadRefOrbitImagMaxSaved:
        case FractalCommand::AutoZoomFeatureWithCheckpointSave:
        case FractalCommand::CenterViewClearPerturbation:
        case FractalCommand::RecalcCurrentCopyDetails:
        case FractalCommand::RecalcClearMediumCopyDetails:
        case FractalCommand::RecalcClearAllCopyDetails:
        case FractalCommand::RecalcClearLaCopyDetails:
        case FractalCommand::RecalcClearAllSquareView:
            return CommandEffect::Render;
        case FractalCommand::Repainting:
        case FractalCommand::ShowReferenceOrbit:
        case FractalCommand::FeatureFinderDirect:
        case FractalCommand::FeatureFinderPt:
        case FractalCommand::FeatureFinderLa:
        case FractalCommand::FeatureFinderDirectScan:
        case FractalCommand::FeatureFinderPtScan:
        case FractalCommand::FeatureFinderLaScan:
        case FractalCommand::FeatureFinderClear:
        case FractalCommand::PerturbClearAll:
        case FractalCommand::PerturbClearMed:
        case FractalCommand::PerturbClearHigh:
        case FractalCommand::PerturbationLoad:
            return CommandEffect::Redraw;
        case FractalCommand::CustomFormula:
            return CommandEffect::Render;
        case FractalCommand::ShowMandelbrotIterations:
        case FractalCommand::PaletteType0:
        case FractalCommand::PaletteType1:
        case FractalCommand::PaletteType2:
        case FractalCommand::PaletteType3:
        case FractalCommand::PaletteType4:
        case FractalCommand::PaletteType5:
        case FractalCommand::PaletteAbyss:
        case FractalCommand::PaletteEmber:
        case FractalCommand::PalettePorcelain:
        case FractalCommand::PaletteOpal:
        case FractalCommand::CreateNewPalette:
        case FractalCommand::LoadCustomPalette:
        case FractalCommand::Palette5:
        case FractalCommand::Palette6:
        case FractalCommand::Palette8:
        case FractalCommand::Palette12:
        case FractalCommand::Palette16:
        case FractalCommand::Palette20:
        case FractalCommand::PaletteRotate:
        case FractalCommand::FreezePalette:
        case FractalCommand::ResetPaletteRotation:
        case FractalCommand::FitColorsToView:
        case FractalCommand::ClearColorFit:
        case FractalCommand::PaletteAuxDepthNext:
        case FractalCommand::PaletteAuxDepthPrevious:
        case FractalCommand::PaletteDepthNext:
            return CommandEffect::Recolor;
        case FractalCommand::GpuAntialiasing1x:
        case FractalCommand::GpuAntialiasing4x:
        case FractalCommand::GpuAntialiasing9x:
        case FractalCommand::GpuAntialiasing16x:
        case FractalCommand::ResetIterations:
        case FractalCommand::IncreaseIterations1p5x:
        case FractalCommand::IncreaseIterations6x:
        case FractalCommand::IncreaseIterations24x:
        case FractalCommand::DecreaseIterations:
            return CommandEffect::Automatic;
        case FractalCommand::Iterations32Bit:
        case FractalCommand::Iterations64Bit:
        case FractalCommand::OverrideReferenceOrbitPrecision:
        case FractalCommand::ReferencePrecisionAuto:
        case FractalCommand::HierarchicalGuardAuto:
        case FractalCommand::HierarchicalGuardOff:
        case FractalCommand::HierarchicalGuardCustom:
        case FractalCommand::LaMultithreaded:
        case FractalCommand::LaSinglethreaded:
        case FractalCommand::LaStandard:
        case FractalCommand::LaRelaxed:
        case FractalCommand::LaFine:
        case FractalCommand::LaMedium:
        case FractalCommand::LaCompact:
        case FractalCommand::LaDense:
        case FractalCommand::LaDeduplicated:
        case FractalCommand::IterationPrecision4x:
        case FractalCommand::IterationPrecision3x:
        case FractalCommand::IterationPrecision2x:
        case FractalCommand::IterationPrecision1x:
        case FractalCommand::ResetCompressionDefaults:
        case FractalCommand::LaThresholdScaleIncrease:
        case FractalCommand::LaThresholdScaleDecrease:
        case FractalCommand::LaPeriodDetectionIncrease:
        case FractalCommand::LaPeriodDetectionDecrease:
        case FractalCommand::IntermediateCompressionIncrease:
        case FractalCommand::IntermediateCompressionDecrease:
        case FractalCommand::LowCompressionIncrease:
        case FractalCommand::LowCompressionDecrease:
            return CommandEffect::Deferred;
        case FractalCommand::SaveHiResBmp:
        case FractalCommand::BenchmarkFull:
        case FractalCommand::BenchmarkInt:
            return CommandEffect::Separate;
        default:
            return CommandEffect::Missing;
    }
}

namespace {
// One policy controls both the symbol and the queue for ordinary edits.
// Navigation, dialogs and paced animations retain their specialized handlers.
void
QueueEdit(Fractal &fractal,
          FractalCommand command,
          std::string_view name,
          std::function<void(Fractal &)> edit)
{
    auto *pool = fractal.GetRenderPool();
    if (!pool)
        return;
    switch (EffectOf(command)) {
        case CommandEffect::Automatic:
            pool->EnqueueAutomaticSetting(name, std::move(edit));
            return;
        case CommandEffect::Deferred:
        case CommandEffect::Plain:
            fractal.EnqueueMutation(name, std::move(edit));
            return;
        case CommandEffect::Redraw:
            pool->EnqueueOverlay(name,
                                 command == FractalCommand::FeatureFinderClear
                                     ? OverlayChange::ClearFeatures
                                     : OverlayChange::References,
                                 std::move(edit));
            return;
        case CommandEffect::Recolor:
            fractal.EnqueuePaletteRecolor(name, std::move(edit));
            return;
        case CommandEffect::Render:
            fractal.EnqueueCommand(name, std::move(edit));
            return;
        default:
            throw FractalSharkSeriousException("Unsupported command edit");
    }
}
} // namespace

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

namespace {
void
multiplyIterations(Fractal &f, double factor)
{
    // Repeated shortcuts can reach the counter limit before the delayed render.
    const auto maximum = f.GetMaxIterationsRT();
    const double scaled = static_cast<double>(f.GetNumIterationsRT()) * factor;
    const auto iterations = scaled >= static_cast<double>(maximum) ? maximum
                            : scaled < 1                           ? uint64_t{1}
                                                                   : static_cast<uint64_t>(scaled);
    if (f.GetIterType() == IterTypeEnum::Bits32)
        f.SetNumIterations<uint32_t>(iterations);
    else
        f.SetNumIterations<uint64_t>(iterations);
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
PortableCommandHandlers::ApplyReferencePrecisionOverride(bool guard, uint64_t bits)
{
    if (guard) {
        const RefOrbitGuard value{bits ? RefOrbitGuardMode::Custom : RefOrbitGuardMode::Off,
                                  static_cast<uint32_t>(bits)};
        QueueEdit(GetFractal(),
                  FractalCommand::HierarchicalGuardCustom,
                  "set hierarchical guard bits",
                  [value](Fractal &f) { f.SetHierarchicalGuard(value); });
        return;
    }
    QueueEdit(GetFractal(),
              FractalCommand::OverrideReferenceOrbitPrecision,
              "override reference orbit precision",
              [bits](Fractal &f) { f.SetReferencePrecisionOverride(bits); });
}

void
PortableCommandHandlers::ExecuteCommand(FractalCommand cmd)
{
    if (!MenuState(GetFractal()).CommandEnabled(static_cast<uint32_t>(cmd)))
        return;
    const auto effect = EffectOf(cmd);
    if (cmd != FractalCommand::PaletteRotate &&
        (effect == CommandEffect::Render || effect == CommandEffect::Recolor ||
         effect == CommandEffect::Automatic || cmd == FractalCommand::Repainting ||
         cmd == FractalCommand::ShowReferenceOrbit || cmd == FractalCommand::SaveBmp ||
         cmd == FractalCommand::SaveHiResBmp)) {
        if (auto *pool = GetFractal().GetRenderPool())
            pool->FreezePaletteRotation();
    }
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

    if (const auto method = RefOrbitStorageFromCommand(cmd)) {
        QueueEdit(GetFractal(), cmd, "select orbit storage", [selected = *method](Fractal &f) {
            f.SetOrbitStorage({selected});
        });
        return;
    }

    for (const auto &choice : FeatureFinderChoices) {
        if (choice.Command == cmd) {
            OnFeatureFinderBackend(choice.Backend);
            return;
        }
    }

    // A backend change applies to the next render. Queue it with the
    // other mutations to avoid racing an in-flight reference calculation.
    if (const auto backend = RefOrbitBackendPolicy::FromCommand(cmd)) {
        QueueEdit(GetFractal(),
                  cmd,
                  std::string("set reference orbit ") + RefOrbitBackendPolicy::DisplayName(*backend),
                  [selected = *backend](Fractal &f) { f.SetPerturbationAlg(selected); });
        return;
    }

    for (const auto &choice : FeatureAutoZoomChoices) {
        if (cmd == choice.Command) {
            QueueEdit(
                GetFractal(), cmd, "set feature autozoom speed", [speed = choice.Speed](Fractal &f) {
                    f.SetFeatureAutoZoomSpeed(speed);
                });
            return;
        }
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
            QueueEdit(GetFractal(), cmd, "reset compression defaults", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.DefaultCompressionErrorExp(Fractal::CompressionError::Low);
                f.DefaultCompressionErrorExp(Fractal::CompressionError::Intermediate);
            });
            return;
        case FractalCommand::LaThresholdScaleIncrease:
            QueueEdit(GetFractal(), cmd, "increase LA threshold scale", [](Fractal &f) {
                auto &laParameters = f.GetLAParameters();
                laParameters.AdjustLAThresholdScaleExponent(1);
                laParameters.AdjustLAThresholdCScaleExponent(1);
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
                f.ForceRecalc();
            });
            return;
        case FractalCommand::LaThresholdScaleDecrease:
            QueueEdit(GetFractal(), cmd, "decrease LA threshold scale", [](Fractal &f) {
                auto &laParameters = f.GetLAParameters();
                laParameters.AdjustLAThresholdScaleExponent(-1);
                laParameters.AdjustLAThresholdCScaleExponent(-1);
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
                f.ForceRecalc();
            });
            return;
        case FractalCommand::LaPeriodDetectionIncrease:
            QueueEdit(GetFractal(), cmd, "increase LA period detection", [](Fractal &f) {
                auto &laParameters = f.GetLAParameters();
                laParameters.AdjustPeriodDetectionThreshold2Exponent(1);
                laParameters.AdjustStage0PeriodDetectionThreshold2Exponent(1);
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
                f.ForceRecalc();
            });
            return;
        case FractalCommand::LaPeriodDetectionDecrease:
            QueueEdit(GetFractal(), cmd, "decrease LA period detection", [](Fractal &f) {
                auto &laParameters = f.GetLAParameters();
                laParameters.AdjustPeriodDetectionThreshold2Exponent(-1);
                laParameters.AdjustStage0PeriodDetectionThreshold2Exponent(-1);
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::LAOnly);
                f.ForceRecalc();
            });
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
            QueueEdit(GetFractal(), cmd, "increase intermediate compression", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.IncCompressionError(Fractal::CompressionError::Intermediate, 10);
            });
            return;
        case FractalCommand::IntermediateCompressionDecrease:
            QueueEdit(GetFractal(), cmd, "decrease intermediate compression", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.DecCompressionError(Fractal::CompressionError::Intermediate, 10);
            });
            return;
        case FractalCommand::LowCompressionIncrease:
            QueueEdit(GetFractal(), cmd, "increase low compression", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.IncCompressionError(Fractal::CompressionError::Low, 1);
            });
            return;
        case FractalCommand::LowCompressionDecrease:
            QueueEdit(GetFractal(), cmd, "decrease low compression", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.DecCompressionError(Fractal::CompressionError::Low, 1);
            });
            return;
        case FractalCommand::PaletteAuxDepthNext:
            QueueEdit(GetFractal(), cmd, "next auxiliary palette depth", [](Fractal &f) {
                f.UseNextPaletteAuxDepth(1);
            });
            return;
        case FractalCommand::PaletteAuxDepthPrevious:
            QueueEdit(GetFractal(), cmd, "previous auxiliary palette depth", [](Fractal &f) {
                f.UseNextPaletteAuxDepth(-1);
            });
            return;
        case FractalCommand::PaletteDepthNext:
            QueueEdit(
                GetFractal(), cmd, "next palette depth", [](Fractal &f) { f.UseNextPaletteDepth(); });
            return;
        case FractalCommand::RecalcClearAllSquareView:
            QueueEdit(GetFractal(), cmd, "clear perturbation and square view", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
                f.SquareCurrentView();
            });
            return;

        // ---- Help / Window ----
        case FractalCommand::About:
            OnAbout();
            return;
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
            QueueEdit(GetFractal(), cmd, "square view", [](Fractal &f) { f.SquareCurrentView(); });
            return;
        case FractalCommand::PinReferenceOrbit:
            QueueEdit(GetFractal(), cmd, "toggle reference orbit pin", [](Fractal &f) {
                f.ToggleReferenceOrbitPin();
            });
            return;
        case FractalCommand::FailOnHierarchicalRestart:
            QueueEdit(GetFractal(), cmd, "toggle Hierarchical restart policy", [](Fractal &f) {
                f.SetFailOnHierarchicalRestart(!f.FailOnHierarchicalRestart());
            });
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

        // ---- Built-In Views ----
        case FractalCommand::StandardView:
            QueueEdit(GetFractal(), cmd, "standard view", [](Fractal &f) { f.View(0); });
            return;

        // ---- Antialiasing ----
        case FractalCommand::GpuAntialiasing1x:
            QueueEdit(GetFractal(), cmd, "set 1x antialiasing", [](Fractal &f) {
                f.ResetDimensions(SIZE_MAX, SIZE_MAX, 1);
            });
            return;
        case FractalCommand::GpuAntialiasing4x:
            QueueEdit(GetFractal(), cmd, "set 4x antialiasing", [](Fractal &f) {
                f.ResetDimensions(SIZE_MAX, SIZE_MAX, 2);
            });
            return;
        case FractalCommand::GpuAntialiasing9x:
            QueueEdit(GetFractal(), cmd, "set 9x antialiasing", [](Fractal &f) {
                f.ResetDimensions(SIZE_MAX, SIZE_MAX, 3);
            });
            return;
        case FractalCommand::GpuAntialiasing16x:
            QueueEdit(GetFractal(), cmd, "set 16x antialiasing", [](Fractal &f) {
                f.ResetDimensions(SIZE_MAX, SIZE_MAX, 4);
            });
            return;

        // ---- Iterations ----
        case FractalCommand::ResetIterations:
            QueueEdit(GetFractal(), cmd, "reset iterations", [](Fractal &f) { f.ResetNumIterations(); });
            return;
        case FractalCommand::IncreaseIterations1p5x:
            QueueEdit(GetFractal(), cmd, "increase iterations 1.5x", [](Fractal &f) {
                multiplyIterations(f, 1.5);
            });
            return;
        case FractalCommand::IncreaseIterations6x:
            QueueEdit(GetFractal(), cmd, "increase iterations 6x", [](Fractal &f) {
                multiplyIterations(f, 6.0);
            });
            return;
        case FractalCommand::IncreaseIterations24x:
            QueueEdit(GetFractal(), cmd, "increase iterations 24x", [](Fractal &f) {
                multiplyIterations(f, 24.0);
            });
            return;
        case FractalCommand::DecreaseIterations:
            QueueEdit(GetFractal(), cmd, "decrease iterations", [](Fractal &f) {
                multiplyIterations(f, 2.0 / 3.0);
            });
            return;
        case FractalCommand::Iterations32Bit:
            QueueEdit(GetFractal(), cmd, "use 32-bit iterations", [](Fractal &f) {
                f.SetIterType(IterTypeEnum::Bits32);
            });
            return;
        case FractalCommand::Iterations64Bit:
            QueueEdit(GetFractal(), cmd, "use 64-bit iterations", [](Fractal &f) {
                f.SetIterType(IterTypeEnum::Bits64);
            });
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
        case FractalCommand::ReferencePrecisionAuto:
            ApplyReferencePrecisionOverride(false, 0);
            return;
        case FractalCommand::HierarchicalGuardAuto:
            QueueEdit(GetFractal(), cmd, "automatic hierarchical guard bits", [](Fractal &f) {
                f.SetHierarchicalGuard({});
            });
            return;
        case FractalCommand::HierarchicalGuardOff:
            ApplyReferencePrecisionOverride(true, 0);
            return;
        case FractalCommand::OverrideReferenceOrbitPrecision:
        case FractalCommand::HierarchicalGuardCustom: {
            auto &fractal = GetFractal();
            const auto *pool = fractal.GetRenderPool();
            const auto view = pool ? pool->GetCurrentSettings() : std::nullopt;
            const auto requested = fractal.GetReferencePrecisionOverride();
            // Do not read the UI thread's MPIR default or fold previously
            // applied guard bits back into the coordinate precision.
            const uint64_t base = requested ? requested
                                  : view && view->Facts.ReferencePlan.Precision.BaseBits
                                      ? view->Facts.ReferencePlan.Precision.BaseBits
                                  : view ? view->Facts.CoordinateBits
                                         : 0;
            if (cmd == FractalCommand::OverrideReferenceOrbitPrecision) {
                OnOverrideReferenceOrbitPrecision({false, requested, base});
                return;
            }
            auto backend = fractal.GetRequestedPerturbationAlg();
            if (!RefOrbitBackendPolicy::IsHierarchical(backend))
                backend = RefOrbitBackend::HierarchicalReturnMap;
            const auto automatic =
                RefOrbitBackendPolicy::PlanHierarchical(backend,
                                                        requested,
                                                        {},
                                                        base,
                                                        view ? view->NumIterations : 0,
                                                        !fractal.GpuBypassed(),
                                                        Platform::LogicalProcessorCount());
            const auto fill = automatic.Precision.ExtraBits;
            const auto guard = fractal.GetHierarchicalGuard();
            OnOverrideReferenceOrbitPrecision(
                {true, guard.Mode == RefOrbitGuardMode::Auto ? fill : guard.Bits, fill});
            return;
        }
        case FractalCommand::PerturbClearAll:
            QueueEdit(GetFractal(), cmd, "clear all perturbation results", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::All);
            });
            return;
        case FractalCommand::PerturbClearMed:
            QueueEdit(GetFractal(), cmd, "clear medium perturbation results", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::MediumRes);
            });
            return;
        case FractalCommand::PerturbClearHigh:
            QueueEdit(GetFractal(), cmd, "clear high perturbation results", [](Fractal &f) {
                f.ClearPerturbationResults(RefOrbitCalc::PerturbationResultType::HighRes);
            });
            return;
        case FractalCommand::PerturbationLoad:
            QueueEdit(GetFractal(), cmd, "load perturbation orbits", [](Fractal &f) {
                f.LoadPerturbationOrbits();
            });
            return;
        case FractalCommand::PerturbationSave:
            QueueEdit(GetFractal(), cmd, "save perturbation orbits", [](Fractal &f) {
                f.SavePerturbationOrbits();
            });
            return;

        // ---- Memory / Autosave ----
        case FractalCommand::PerturbAutosaveOnDelete:
            QueueEdit(GetFractal(), cmd, "enable autosave without saving", [](Fractal &f) {
                f.SetResultsAutosave(AddPointOptions::EnableWithoutSave);
            });
            return;
        case FractalCommand::PerturbAutosaveOn:
            QueueEdit(GetFractal(), cmd, "enable autosave with saving", [](Fractal &f) {
                f.SetResultsAutosave(AddPointOptions::EnableWithSave);
            });
            return;
        case FractalCommand::PerturbAutosaveOff:
            QueueEdit(GetFractal(), cmd, "disable autosave", [](Fractal &f) {
                f.SetResultsAutosave(AddPointOptions::DontSave);
            });
            return;

        // ---- Palette ----
        case FractalCommand::PaletteAbyss:
            QueueEdit(GetFractal(), cmd, "use Abyss palette", [](Fractal &f) {
                f.UsePaletteType(FractalPaletteType::Abyss);
            });
            return;
        case FractalCommand::PaletteEmber:
            QueueEdit(GetFractal(), cmd, "use Ember palette", [](Fractal &f) {
                f.UsePaletteType(FractalPaletteType::Ember);
            });
            return;
        case FractalCommand::PalettePorcelain:
            QueueEdit(GetFractal(), cmd, "use Porcelain palette", [](Fractal &f) {
                f.UsePaletteType(FractalPaletteType::Porcelain);
            });
            return;
        case FractalCommand::PaletteOpal:
            QueueEdit(GetFractal(), cmd, "use Opal palette", [](Fractal &f) {
                f.UsePaletteType(FractalPaletteType::Opal);
            });
            return;
        case FractalCommand::FreezePalette:
            return;
        case FractalCommand::ResetPaletteRotation:
            QueueEdit(GetFractal(), cmd, "reset palette rotation", [](Fractal &f) {
                f.ResetFractalPalette();
            });
            return;
        case FractalCommand::FitColorsToView:
            QueueEdit(GetFractal(), cmd, "fit colors to view", [](Fractal &f) {
                // Serialized behind any pending view, under the publication lock.
                if (const auto *view = f.GetCompletedView())
                    f.GetPalette().Fit(f.GetCurIters(), view->NumIterations);
            });
            return;
        case FractalCommand::ClearColorFit:
            QueueEdit(
                GetFractal(), cmd, "clear color fit", [](Fractal &f) { f.GetPalette().ClearFit(); });
            return;
        case FractalCommand::PaletteType0:
            QueueEdit(GetFractal(), cmd, "use basic palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Basic);
            });
            return;
        case FractalCommand::PaletteType1:
            QueueEdit(GetFractal(), cmd, "use default palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Default);
            });
            return;
        case FractalCommand::PaletteType2:
            QueueEdit(GetFractal(), cmd, "use patriotic palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Patriotic);
            });
            return;
        case FractalCommand::PaletteType3:
            QueueEdit(GetFractal(), cmd, "use summer palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Summer);
            });
            return;
        case FractalCommand::PaletteType4:
            QueueEdit(GetFractal(), cmd, "use random palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Random);
            });
            return;
        case FractalCommand::PaletteType5:
            QueueEdit(GetFractal(), cmd, "use custom palette", [](Fractal &f) {
                applyPaletteType(f, FractalPaletteType::Custom);
            });
            return;
        case FractalCommand::CreateNewPalette:
            QueueEdit(GetFractal(), cmd, "create random palette", [](Fractal &f) {
                f.CreateNewFractalPalette();
                f.UsePaletteType(FractalPaletteType::Random);
            });
            return;
        case FractalCommand::LoadCustomPalette:
            OnLoadCustomPalette();
            return;
        case FractalCommand::CustomFormula:
            OnCustomFormula();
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
            OnSaveRefOrbitImag(CompressToDisk::MaxCompressionImagina);
            return;
        case FractalCommand::SaveRefOrbitImagExact:
            OnSaveRefOrbitImag(CompressToDisk::ExactImagina);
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
            QueueEdit(GetFractal(), cmd, "set LA multithreading", [](Fractal &f) {
                f.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
            });
            return;
        case FractalCommand::LaSinglethreaded:
            QueueEdit(GetFractal(), cmd, "set LA single-threading", [](Fractal &f) {
                f.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
            });
            return;
        case FractalCommand::LaStandard:
            QueueEdit(GetFractal(), cmd, "select Standard (default)", [](Fractal &f) {
                f.GetLAParameters().SetAcceptance(LAParameters::Acceptance::Standard);
            });
            return;
        case FractalCommand::LaRelaxed:
            QueueEdit(GetFractal(), cmd, "select Relaxed (may reduce accuracy)", [](Fractal &f) {
                f.GetLAParameters().SetAcceptance(LAParameters::Acceptance::Relaxed);
            });
            return;
        case FractalCommand::LaFine:
            QueueEdit(GetFractal(), cmd, "select Fine", [](Fractal &f) {
                f.GetLAParameters().SetGrouping(LAParameters::Grouping::Fine);
            });
            return;
        case FractalCommand::LaMedium:
            QueueEdit(GetFractal(), cmd, "select Medium", [](Fractal &f) {
                f.GetLAParameters().SetGrouping(LAParameters::Grouping::Medium);
            });
            return;
        case FractalCommand::LaCompact:
            QueueEdit(GetFractal(), cmd, "select Compact", [](Fractal &f) {
                f.GetLAParameters().SetGrouping(LAParameters::Grouping::Compact);
            });
            return;
        case FractalCommand::LaDense:
        case FractalCommand::LaDeduplicated:
            QueueEdit(GetFractal(), cmd, "select LA row storage", [cmd](Fractal &f) {
                f.GetLAParameters().SetStorage(cmd == FractalCommand::LaDense
                                                   ? LAParameters::Storage::Dense
                                                   : LAParameters::Storage::Deduplicated);
            });
            return;

        default:
            break;
    }

    throw FractalSharkSeriousException("Unhandled FractalCommand in ExecuteCommand");
}

// ---- Algorithm selection --------------------------------------------------
void
PortableCommandHandlers::ApplyFormula(Formula::Editor draft)
{
    // Validate both generated entry points before moving library ownership
    // to the render queue. A failed edit leaves the previous draft active.
    auto kernel = Formula::Compile(draft);
    GetFractal().EnqueueFormula(std::move(kernel));
    m_FormulaEditor = std::move(draft);
}

void
PortableCommandHandlers::OnSetAlgorithm(FractalShark::RenderAlgorithmEnum alg)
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
RenderDetailsReport::CopyAll()
{
    if (!Platform::SetClipboardText(Clipboard))
        CopyStatus = "Could not copy details to the clipboard.";
    else if (Rendering.empty())
        CopyStatus = "Progress copied to the clipboard.";
    else
        CopyStatus = "Details and coordinates copied to the clipboard.";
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
    RenderDetailsReport report;
    if (settings)
        view = pool->GetCurrentSettings();
    else if (displayed)
        report = pool->DescribeDisplayed();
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

    if (view)
        report = Fractal::FormatRenderDetails(*view, settings, false);
    if (report.Body.empty())
        report.Body =
            displayed ? "No render has been displayed yet." : "Render details are unavailable.";
    else
        report.CopyAll();
    ShowRenderDetails(title, std::move(report));
}

// ---- Help / Window --------------------------------------------------------

void
PortableCommandHandlers::OnRepainting()
{
    if (auto *pool = GetFractal().GetRenderPool())
        pool->EnqueueRepaintToggle();
}

// ---- Navigate -------------------------------------------------------------
void
PortableCommandHandlers::OnBack()
{
    if (auto *pool = GetFractal().GetRenderPool())
        pool->EnqueueIfChanged("go back", [](Fractal &f) { return f.Back(); }, true);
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
    if (auto *pool = GetFractal().GetRenderPool())
        pool->EnqueueOverlay(
            "find periodic point", OverlayChange::Search, [x = pt.X, y = pt.Y, mode](Fractal &f) {
                f.ResetStopCalculating();
                f.TryFindPeriodicPoint(x, y, mode);
            });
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
    if (auto *pool = GetFractal().GetRenderPool())
        pool->EnqueueIfChanged(
            "zoom to found feature",
            [x = pt.X, y = pt.Y](Fractal &f) {
                f.ResetStopCalculating();
                return f.ZoomToFoundFeature(x, y);
            },
            false);
}

void
PortableCommandHandlers::OnFeatureFinderClear()
{
    QueueEdit(GetFractal(), FractalCommand::FeatureFinderClear, "clear found features", [](Fractal &f) {
        f.ClearAllFoundFeatures();
    });
}

void
PortableCommandHandlers::OnFeatureFinderResume()
{
    if (auto *pool = GetFractal().GetRenderPool())
        pool->EnqueueIfChanged(
            "resume Newton refinement",
            [](Fractal &f) {
                f.ResetStopCalculating();
                return f.ResumeFeatureFinderFromCheckpoint();
            },
            false);
}

void
PortableCommandHandlers::OnFeatureFinderBackend(FeatureFinderBackend backend)
{
    GetFractal().EnqueueMutation("select Newton refinement backend",
                                 [backend](Fractal &f) { f.SetFeatureFinderBackend(backend); });
}

// ---- Built-In Views -------------------------------------------------------

void
PortableCommandHandlers::OnSelectBuiltInView(size_t oneBasedIndex)
{
    GetFractal().EnqueueCommand("select built-in view",
                                [oneBasedIndex](Fractal &f) { f.View(oneBasedIndex); });
}

// ---- Antialiasing ---------------------------------------------------------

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

// ---- Palette --------------------------------------------------------------

void
PortableCommandHandlers::SetPaletteDepth(size_t paletteDepthIndex)
{
    const int paletteDepth = static_cast<int>(FractalPalette::PaletteDepths[paletteDepthIndex]);
    const std::string operationName = "use palette depth " + std::to_string(paletteDepth);
    GetFractal().EnqueuePaletteRecolor(operationName,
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
    if (auto *pool = GetFractal().GetRenderPool())
        pool->StartPaletteRotation();
}

// ---- Tests / Benchmarks ---------------------------------------------------
void
PortableCommandHandlers::OnBenchmarkFull()
{
    FractalShark::Platform::WaitCursor waitCursor;
    FractalShark::BenchmarkFractal(GetFractal(), RefOrbitCalc::PerturbationResultType::All);
}

void
PortableCommandHandlers::OnBenchmarkInt()
{
    FractalShark::Platform::WaitCursor waitCursor;
    FractalShark::BenchmarkFractal(GetFractal(), RefOrbitCalc::PerturbationResultType::MediumRes);
}

} // namespace FractalShark
