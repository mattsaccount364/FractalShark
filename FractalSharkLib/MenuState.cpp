#include "stdafx.h"

#include "MenuState.h"

#include "AlgCmds.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "LAParameters.h"
#include "RefOrbitCalc.h"

#include <array>
#include <cstddef>
#include <filesystem>

namespace FractalShark {

namespace {

int
FindCommandForAlgorithm(::RenderAlgorithmEnum algorithm) noexcept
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
    switch (static_cast<FractalCommand>(command)) {
        case FractalCommand::ShowReferenceOrbit:
            return !orbitView && m_Fractal.CanShowReferenceOrbit();
        case FractalCommand::ShowMandelbrotIterations:
            return orbitView;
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

        case Rule::EnableIfNRCheckpointExists: {
            std::error_code error;
            return std::filesystem::exists("nr_checkpoint.txt", error);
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

        default:
            return false;
    }
}

std::wstring
MenuState::GetCommandLabel(uint32_t commandId) const
{
    if (commandId != IDM_PERTURBATION_AUTO)
        return {};

    const std::string label = m_Fractal.AutoReferenceLabel();
    return {label.begin(), label.end()};
}

uint32_t
MenuState::GetRadioSelection(RadioGroup group) const
{
    using RG = RadioGroup;

    switch (group) {
        case RG::RenderAlgorithm: {
            const auto renderAlgorithm = m_Fractal.GetRenderAlgorithm();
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

        case RG::LaThreading:
            return m_Fractal.GetLAParameters().GetThreading() ==
                           LAParameters::LAThreadingAlgorithm::MultiThreaded
                       ? IDM_LA_MULTITHREADED
                       : IDM_LA_SINGLETHREADED;

        case RG::PerturbationMode:
            switch (m_Fractal.GetRequestedPerturbationAlg()) {
                case RefOrbitCalc::PerturbationAlg::Auto:
                    return IDM_PERTURBATION_AUTO;
                case RefOrbitCalc::PerturbationAlg::ST:
                    return IDM_PERTURBATION_SINGLETHREAD;
                case RefOrbitCalc::PerturbationAlg::MT:
                    return IDM_PERTURBATION_MULTITHREAD;
                case RefOrbitCalc::PerturbationAlg::STPeriodicity:
                    return IDM_PERTURBATION_SINGLETHREAD_PERIODICITY;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity9Karatsuba:
                    return IDM_PERTURBATION_MULTITHREAD9_KARATSUBA_PERIODICITY;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity9KaratsubaDynamicPrecision:
                    return IDM_PERTURBATION_MULTITHREAD9_KARATSUBA_DYNAMIC_PRECISION;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighSTMed:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY_PERTURB_MTHIGH_STMED;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed1:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY_PERTURB_MTHIGH_MTMED1;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed2:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY_PERTURB_MTHIGH_MTMED2;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed3:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY_PERTURB_MTHIGH_MTMED3;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity3PerturbMTHighMTMed4:
                    return IDM_PERTURBATION_MULTITHREAD2_PERIODICITY_PERTURB_MTHIGH_MTMED4;
                case RefOrbitCalc::PerturbationAlg::MTPeriodicity5:
                    return IDM_PERTURBATION_MULTITHREAD5_PERIODICITY;
                case RefOrbitCalc::PerturbationAlg::GpuDirect:
                    return IDM_PERTURBATION_GPU_DIRECT;
                case RefOrbitCalc::PerturbationAlg::GPU:
                    return IDM_PERTURBATION_GPU;
                default:
                    return IDM_PERTURBATION_AUTO;
            }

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

        case RG::NRInnerLoopBackend:
            switch (m_Fractal.GetNRInnerLoopBackend()) {
                case NRInnerLoopBackend::Auto:
                    return IDM_NR_INNERLOOP_AUTO;
                case NRInnerLoopBackend::GpuDirect:
                    return IDM_NR_INNERLOOP_GPU_DIRECT;
                case NRInnerLoopBackend::GpuNtt:
                    return IDM_NR_INNERLOOP_GPU_NTT;
                case NRInnerLoopBackend::GPU:
                    return IDM_NR_INNERLOOP_GPU;
                case NRInnerLoopBackend::CpuMT:
                    return IDM_NR_INNERLOOP_CPU;
                case NRInnerLoopBackend::CpuST:
                    return IDM_NR_INNERLOOP_CPUST;
                default:
                    return IDM_NR_INNERLOOP_AUTO;
            }

        case RG::None:
        default:
            return 0;
    }
}

} // namespace FractalShark
