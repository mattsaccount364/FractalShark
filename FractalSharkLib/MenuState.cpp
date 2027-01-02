#include "stdafx.h"

#include "MenuState.h"

#include "AlgCmds.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "LAParameters.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitStorageCommands.h"

#include <array>
#include <cstddef>
#include <filesystem>

namespace FractalShark {

namespace {

int
FindCommandForAlgorithm(FractalShark::RenderAlgorithmEnum algorithm) noexcept
{
    for (const auto &entry : kAlgCmds) {
        if (entry.alg == algorithm) {
            return entry.id;
        }
    }
    return -1;
}

constexpr std::array<int, FractalPalette::PaletteDepths.size()> kPaletteDepthCommands{
    IDM_PALETTE_5,
    IDM_PALETTE_6,
    IDM_PALETTE_8,
    IDM_PALETTE_12,
    IDM_PALETTE_16,
    IDM_PALETTE_20,
};

} // namespace

MenuState::MenuState(const Fractal &fractal) noexcept : m_Fractal(fractal) {}

bool
MenuState::CommandEnabled(uint32_t command) const noexcept
{
    const bool orbitView = m_Fractal.OrbitViewRequested();
    if (const auto method = RefOrbitStorageFromCommand(static_cast<FractalCommand>(command)))
        return !orbitView && (*method == RefOrbitStorageMode::Uncompressed ||
                              SupportsOrbitStorage(m_Fractal.GetRenderAlgorithm().Algorithm));
    switch (static_cast<FractalCommand>(command)) {
        // Periodic-point search is derived specifically for z^2+c. Movie
        // configurations and saved reference orbits also have no formula payload.
        case FractalCommand::FeatureFinderDirect:
        case FractalCommand::FeatureFinderPt:
        case FractalCommand::FeatureFinderLa:
        case FractalCommand::FeatureFinderDirectScan:
        case FractalCommand::FeatureFinderPtScan:
        case FractalCommand::FeatureFinderLaScan:
        case FractalCommand::FeatureFinderZoom:
        case FractalCommand::FeatureFinderResume:
        case FractalCommand::AutoZoomFeatureWithCheckpointSave:
        case FractalCommand::AutoZoomFeatureWithoutCheckpointSave:
        case FractalCommand::ExportZoomMovie:
            return !orbitView && !IsCustomFormula(m_Fractal.GetRenderAlgorithm().Algorithm);
        case FractalCommand::PinReferenceOrbit:
            return !orbitView && (m_Fractal.ReferenceOrbitPinned() || m_Fractal.CanShowReferenceOrbit());
        case FractalCommand::ShowReferenceOrbit:
            return !orbitView && m_Fractal.CanShowReferenceOrbit() &&
                   !IsCustomFormula(m_Fractal.GetRenderAlgorithm().Algorithm);
        case FractalCommand::ShowMandelbrotIterations:
            return orbitView;
        case FractalCommand::About:
        case FractalCommand::CurPos:
        case FractalCommand::CurrentSettings:
        case FractalCommand::CenterView:
        case FractalCommand::ZoomIn:
        case FractalCommand::ZoomOut:
        case FractalCommand::SaveBmp:
        case FractalCommand::Exit:
            return true;
        default:
            return !orbitView || command == 0;
    }
}

CommandEffect
MenuState::GetCommandEffect(FractalCommand command) const noexcept
{
    if (command == FractalCommand::Repainting) {
        switch (m_Fractal.NextRepaintAction()) {
            case RepaintAction::Pause:
                return CommandEffect::Plain;
            case RepaintAction::Redraw:
                return CommandEffect::Redraw;
            case RepaintAction::Recolor:
                return CommandEffect::Recolor;
            case RepaintAction::Render:
                return CommandEffect::Render;
        }
    }

    // Orbit gestures reproject cached points even while Mandelbrot rendering is paused.
    if (m_Fractal.OrbitViewRequested() &&
        (command == FractalCommand::ZoomIn || command == FractalCommand::ZoomOut ||
         command == FractalCommand::CenterView))
        return CommandEffect::Redraw;

    // Describe the resize event's render without scheduling one in the window command itself.
    auto effect = EffectOf(command);
    if (command == FractalCommand::Windowed || command == FractalCommand::WindowedSq)
        effect = CommandEffect::Render;

    if (!m_Fractal.GetRepaint() &&
        (effect == CommandEffect::Render || effect == CommandEffect::Automatic ||
         (effect == CommandEffect::Recolor && command != FractalCommand::ShowMandelbrotIterations)))
        return CommandEffect::Deferred;
    return effect;
}

bool
MenuState::IsEnabled(Rule rule) const noexcept
{
    switch (rule) {
        case Rule::Always:
            return true;

        case Rule::Never:
            return false;

        case Rule::EnableIfGpuActive:
            return !m_Fractal.GpuBypassed();

        case Rule::EnableIfCpuActive:
            return true;

        case Rule::EnableIfPerturbationAvailable:
            return false;

        case Rule::EnableIfFeatureFinderCheckpointExists: {
            std::error_code error;
            const auto choice = m_Fractal.GetFeatureFinderBackend();
            const auto path = IsHierarchicalFeatureFinderBackend(choice)
                                  ? FeatureFinderHierarchicalCheckpointFor(choice)
                                  : "nr_checkpoint.txt";
            return std::filesystem::exists(path, error);
        }

        case Rule::EnableIfCustomPaletteLoaded:
            return m_Fractal.HasCustomPalette();

        default:
            return true;
    }
}

bool
MenuState::IsChecked(uint32_t commandId) const noexcept
{
    switch (commandId) {
        case IDM_REPAINTING:
            return m_Fractal.GetRepaint();
        case static_cast<uint32_t>(FractalCommand::PinReferenceOrbit):
            return m_Fractal.ReferenceOrbitPinned();
        case static_cast<uint32_t>(FractalCommand::FailOnHierarchicalRestart):
            return m_Fractal.FailOnHierarchicalRestart();

        default:
            return false;
    }
}

std::wstring
MenuState::GetCommandLabel(uint32_t commandId) const
{
    const auto cmd = static_cast<FractalCommand>(commandId);
    if (commandId == IDM_PERTURBATION_AUTO) {
        const std::string label = m_Fractal.AutoReferenceLabel();
        return {label.begin(), label.end()};
    }
    if (const auto backend = RefOrbitBackendPolicy::FromCommand(cmd))
        return std::wstring(RefOrbitBackendPolicy::MenuLabel(*backend));
    for (const auto &entry : FeatureFinderChoices)
        if (entry.Command == cmd)
            return std::wstring(entry.Label);
    if (cmd == FractalCommand::ReferencePrecisionAuto || cmd == FractalCommand::HierarchicalGuardAuto)
        return L"Auto";
    if (cmd == FractalCommand::HierarchicalGuardOff)
        return L"Off";
    if (cmd == FractalCommand::OverrideReferenceOrbitPrecision ||
        cmd == FractalCommand::HierarchicalGuardCustom) {
        const auto bits = cmd == FractalCommand::HierarchicalGuardCustom
                              ? m_Fractal.GetHierarchicalGuard().Bits
                              : m_Fractal.GetReferencePrecisionOverride();
        if (bits)
            return L"Custom... (" + std::to_wstring(bits) + L" bits)";
    }
    return {};
}

uint32_t
MenuState::GetRadioSelection(RadioGroup group) const
{
    using RG = RadioGroup;

    switch (group) {
        case RG::FeatureAutoZoomSpeed: {
            const auto speed = m_Fractal.GetFeatureAutoZoomSpeed();
            uint32_t defaultId = 0;
            for (const auto &choice : FeatureAutoZoomChoices) {
                if (choice.Speed == speed)
                    return IdmFromCommand(choice.Command);
                if (choice.Speed == DefaultFeatureAutoZoomSpeed)
                    defaultId = IdmFromCommand(choice.Command);
            }
            return defaultId;
        }

        case RG::RenderAlgorithm: {
            const auto renderAlgorithm = m_Fractal.GetRenderAlgorithm();
            if (IsCustomFormula(renderAlgorithm.Algorithm))
                return IdmFromCommand(FractalCommand::CustomFormula);
            const int command = FindCommandForAlgorithm(renderAlgorithm.Algorithm);
            return command >= 0 ? static_cast<uint32_t>(command) : 0;
        }

        case RG::GpuAntialiasing:
            switch (m_Fractal.GetGpuAntialiasing()) {
                case 1:
                    return IDM_GPUANTIALIASING_1X;
                case 2:
                    return IDM_GPUANTIALIASING_4X;
                case 3:
                    return IDM_GPUANTIALIASING_9X;
                case 4:
                    return IDM_GPUANTIALIASING_16X;
                default:
                    return IDM_GPUANTIALIASING_1X;
            }

        case RG::IterationPrecision:
            switch (m_Fractal.GetIterationPrecision()) {
                case 1:
                    return IDM_ITERATIONPRECISION_1X;
                case 4:
                    return IDM_ITERATIONPRECISION_2X;
                case 8:
                    return IDM_ITERATIONPRECISION_3X;
                case 16:
                    return IDM_ITERATIONPRECISION_4X;
                default:
                    return IDM_ITERATIONPRECISION_1X;
            }

        case RG::LaStorage:
            return IdmFromCommand(m_Fractal.GetLAParameters().GetStorage() ==
                                          LAParameters::Storage::Dense
                                      ? FractalCommand::LaDense
                                      : FractalCommand::LaDeduplicated);
        case RG::OrbitStorage:
            for (const auto &entry : RefOrbitStorageCommands)
                if (entry.Method == m_Fractal.GetOrbitStorage().Method)
                    return IdmFromCommand(entry.Id);
            return 0;
        case RG::LaAcceptance: {
            // The manual shortcuts can leave both named settings unselected.
            const auto &la = m_Fractal.GetLAParameters();
            if (la.MatchesAcceptance(LAParameters::Acceptance::Standard))
                return IdmFromCommand(FractalCommand::LaStandard);
            if (la.MatchesAcceptance(LAParameters::Acceptance::Relaxed))
                return IdmFromCommand(FractalCommand::LaRelaxed);
            return 0;
        }
        case RG::LaGrouping:
            switch (m_Fractal.GetLAParameters().GetGrouping()) {
                case LAParameters::Grouping::Fine:
                    return IdmFromCommand(FractalCommand::LaFine);
                case LAParameters::Grouping::Medium:
                    return IdmFromCommand(FractalCommand::LaMedium);
                case LAParameters::Grouping::Compact:
                    return IdmFromCommand(FractalCommand::LaCompact);
            }
            return 0;
        case RG::LaThreading:
            return m_Fractal.GetLAParameters().GetThreading() ==
                           LAParameters::LAThreadingAlgorithm::MultiThreaded
                       ? IDM_LA_MULTITHREADED
                       : IDM_LA_SINGLETHREADED;

        case RG::ReferencePrecision:
            return IdmFromCommand(m_Fractal.GetReferencePrecisionOverride()
                                      ? FractalCommand::OverrideReferenceOrbitPrecision
                                      : FractalCommand::ReferencePrecisionAuto);
        case RG::HierarchicalGuard:
            switch (m_Fractal.GetHierarchicalGuard().Mode) {
                case RefOrbitGuardMode::Auto:
                    return IdmFromCommand(FractalCommand::HierarchicalGuardAuto);
                case RefOrbitGuardMode::Off:
                    return IdmFromCommand(FractalCommand::HierarchicalGuardOff);
                case RefOrbitGuardMode::Custom:
                    return IdmFromCommand(FractalCommand::HierarchicalGuardCustom);
            }
            return 0;
        case RG::PerturbationMode:
            return IdmFromCommand(
                RefOrbitBackendPolicy::MenuCommand(m_Fractal.GetRequestedPerturbationAlg()));

        case RG::PaletteType:
            switch (m_Fractal.GetPaletteType()) {
                case FractalPaletteType::Basic:
                    return IDM_PALETTE_TYPE_0;
                case FractalPaletteType::Default:
                    return IDM_PALETTE_TYPE_1;
                case FractalPaletteType::Patriotic:
                    return IDM_PALETTE_TYPE_2;
                case FractalPaletteType::Summer:
                    return IDM_PALETTE_TYPE_3;
                case FractalPaletteType::Random:
                    return IDM_PALETTE_TYPE_4;
                case FractalPaletteType::Custom:
                    return IDM_PALETTE_TYPE_5;
                case FractalPaletteType::Abyss:
                    return IdmFromCommand(FractalCommand::PaletteAbyss);
                case FractalPaletteType::Ember:
                    return IdmFromCommand(FractalCommand::PaletteEmber);
                case FractalPaletteType::Porcelain:
                    return IdmFromCommand(FractalCommand::PalettePorcelain);
                case FractalPaletteType::Opal:
                    return IdmFromCommand(FractalCommand::PaletteOpal);
                case FractalPaletteType::Num:
                    throw FractalSharkSeriousException(
                        "FractalPaletteType::Num is not a valid palette selection");
            }
            throw FractalSharkSeriousException("Unknown FractalPaletteType selection");

        case RG::PaletteBitDepth: {
            const int paletteDepthIndex = m_Fractal.GetPaletteDepthIndex();
            if (paletteDepthIndex >= 0 &&
                static_cast<size_t>(paletteDepthIndex) < kPaletteDepthCommands.size()) {
                return kPaletteDepthCommands[static_cast<size_t>(paletteDepthIndex)];
            }

            return kPaletteDepthCommands[FractalPalette::DefaultPaletteDepthIndex];
        }

        case RG::MemoryAutosave:
            switch (m_Fractal.GetResultsAutosave()) {
                case AddPointOptions::EnableWithSave:
                    return IDM_PERTURB_AUTOSAVE_ON;
                case AddPointOptions::EnableWithoutSave:
                    return IDM_PERTURB_AUTOSAVE_ON_DELETE;
                case AddPointOptions::DontSave:
                    return IDM_PERTURB_AUTOSAVE_OFF;
                case AddPointOptions::OpenExistingWithSave:
                    throw FractalSharkSeriousException(
                        "AddPointOptions::OpenExistingWithSave is not a memory autosave setting");
            }
            throw FractalSharkSeriousException("Unknown AddPointOptions memory autosave setting");

        case RG::IterationsWidth:
            return m_Fractal.GetIterType() == IterTypeEnum::Bits32 ? IDM_32BIT_ITERATIONS
                                                                   : IDM_64BIT_ITERATIONS;

        case RG::FeatureFinderBackend:
            for (const auto &entry : FeatureFinderChoices)
                if (entry.Backend == m_Fractal.GetFeatureFinderBackend())
                    return IdmFromCommand(entry.Command);
            return 0;

        case RG::None:
        default:
            return 0;
    }
}

} // namespace FractalShark
