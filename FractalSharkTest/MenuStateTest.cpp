#include "TestFramework.h"

#include "AlgCmds.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "MenuState.h"
#include "MenuTree.h"
#include "RenderAlgorithm.h"
#include "ScopedMpir.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <utility>

namespace {

const FractalShark::Node *
FindMenuNode(std::span<const FractalShark::Node> nodes, uint32_t commandId)
{
    for (const auto &node : nodes) {
        if (node.kind == FractalShark::Kind::Popup) {
            if (const auto *child = FindMenuNode(node.kids, commandId)) {
                return child;
            }
        } else if (node.kind == FractalShark::Kind::Item && node.id == commandId) {
            return &node;
        }
    }
    return nullptr;
}

uint32_t
CommandForAlgorithm(RenderAlgorithmEnum algorithm)
{
    for (const auto &entry : FractalShark::kAlgCmds) {
        if (entry.alg == algorithm) {
            return static_cast<uint32_t>(entry.id);
        }
    }
    return 0;
}

} // namespace

TEST(MenuState_EnablementRulesUseSharedRuntimeState)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    FractalShark::MenuState state(fractal);

    ASSERT_TRUE(state.IsEnabled(FractalShark::Rule::Always));
    ASSERT_FALSE(state.IsEnabled(FractalShark::Rule::Never));
    ASSERT_TRUE(state.IsEnabled(FractalShark::Rule::EnableIfCpuActive));
    ASSERT_FALSE(state.IsEnabled(FractalShark::Rule::EnableIfPerturbationAvailable));
    ASSERT_EQ(state.IsEnabled(FractalShark::Rule::EnableIfGpuActive), !fractal.GpuBypassed());

    const std::filesystem::path checkpoint{"nr_checkpoint.txt"};
    const bool checkpointInitiallyExists = std::filesystem::exists(checkpoint);
    ASSERT_EQ(state.IsEnabled(FractalShark::Rule::EnableIfNRCheckpointExists),
              checkpointInitiallyExists);

    if (!checkpointInitiallyExists) {
        {
            std::ofstream output(checkpoint);
            output << "menu-state test\n";
        }
        ASSERT_TRUE(state.IsEnabled(FractalShark::Rule::EnableIfNRCheckpointExists));
        std::error_code error;
        std::filesystem::remove(checkpoint, error);
        ASSERT_FALSE(error);
    }
}

TEST(MenuState_ZoomMovieExportIsAvailableInSharedMenu)
{
#include "MenuTreeDef.h"
    const auto *node = FindMenuNode(std::span<const FractalShark::Node>{menu}, IDM_EXPORT_ZOOM_MOVIE);
    ASSERT_TRUE(node != nullptr);
    ASSERT_TRUE(node->checkKind == FractalShark::CheckKind::None);
    ASSERT_EQ(FractalShark::IdmFromCommand(FractalShark::FractalCommand::ExportZoomMovie),
              static_cast<uint32_t>(IDM_EXPORT_ZOOM_MOVIE));
}

TEST(MenuState_LAv3AlgorithmCommands)
{
#include "MenuTreeDef.h"
    size_t plain = 0;
    size_t compressed = 0;
    for (const auto &algorithm : RenderAlgorithms) {
        if (!IsLAv3(algorithm.Algorithm)) {
            continue;
        }
        ASSERT_TRUE(FractalShark::IsCliRenderAlgorithm(algorithm));
        const auto id = CommandForAlgorithm(algorithm.Algorithm);
        ASSERT_TRUE(id != 0);
        const auto *node = FindMenuNode(std::span<const FractalShark::Node>{menu}, id);
        ASSERT_TRUE(node != nullptr);
        ASSERT_TRUE(node->radioGroup == FractalShark::RadioGroup::RenderAlgorithm);
        ASSERT_TRUE(node->enableRule == FractalShark::Rule::EnableIfGpuActive);
        if (algorithm.RequiresCompression) {
            ++compressed;
        } else {
            ++plain;
        }
    }
    ASSERT_EQ(plain, size_t{6});
    ASSERT_EQ(compressed, size_t{6});
}

TEST(MenuState_RepaintingReflectsFractalState)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    FractalShark::MenuState state(fractal);

    fractal.SetRepaint(false);
    ASSERT_FALSE(state.IsChecked(IDM_REPAINTING));
    fractal.SetRepaint(true);
    ASSERT_TRUE(state.IsChecked(IDM_REPAINTING));

    ASSERT_FALSE(state.IsChecked(IDM_WINDOWED));
    ASSERT_FALSE(state.IsChecked(IDM_WINDOWED_SQ));
}

TEST(MenuState_OrbitAndNewtonChoices)
{
#include "MenuTreeDef.h"
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    FractalShark::MenuState state(fractal);
    const auto nr = [&] {
        return state.GetRadioSelection(FractalShark::RadioGroup::NRInnerLoopBackend);
    };
    const auto reference = [&] {
        return state.GetRadioSelection(FractalShark::RadioGroup::PerturbationMode);
    };
    ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
    ASSERT_EQ(reference(), static_cast<uint32_t>(IDM_PERTURBATION_AUTO));
    ASSERT_FALSE(state.IsEnabled(FractalShark::Rule::EnableIfGpuActive));
    for (const auto &[mode, command] :
         {std::pair{NRInnerLoopBackend::GPU, IDM_NR_INNERLOOP_GPU},
          std::pair{NRInnerLoopBackend::GpuDirect, IDM_NR_INNERLOOP_GPU_DIRECT},
          std::pair{NRInnerLoopBackend::GpuNtt, IDM_NR_INNERLOOP_GPU_NTT},
          std::pair{NRInnerLoopBackend::CpuST, IDM_NR_INNERLOOP_CPUST},
          std::pair{NRInnerLoopBackend::CpuMT, IDM_NR_INNERLOOP_CPU},
          std::pair{NRInnerLoopBackend::Auto, IDM_NR_INNERLOOP_AUTO}}) {
        fractal.SetNRInnerLoopBackend(mode);
        ASSERT_EQ(nr(), static_cast<uint32_t>(command));
    }
    const FractalShark::Node *orbitMenu = nullptr;
    for (const auto &node : menu) {
        if (node.adornGroup == FractalShark::RadioGroup::PerturbationMode) {
            ASSERT_TRUE(orbitMenu == nullptr);
            orbitMenu = &node;
        }
    }
    ASSERT_TRUE(orbitMenu && orbitMenu->text == L"Reference Orbit");
    for (const auto &option : FractalShark::RefOrbitBackendPolicy::Catalog()) {
        if (option.Command == FractalShark::FractalCommand::None)
            continue;
        const auto *entry = FindMenuNode(orbitMenu->kids, FractalShark::IdmFromCommand(option.Command));
        ASSERT_TRUE(entry &&
                    entry->text == FractalShark::RefOrbitBackendPolicy::MenuLabel(option.Value));
    }
    const auto pixelAlgorithm = state.GetRadioSelection(FractalShark::RadioGroup::RenderAlgorithm);
    for (const auto &[mode, command] :
         {std::pair{RefOrbitCalc::PerturbationAlg::GpuDirectParallel,
                    IDM_PERTURBATION_GPU_DIRECT_PARALLEL},
          std::pair{RefOrbitCalc::PerturbationAlg::GpuDirectPaired, IDM_PERTURBATION_GPU_DIRECT_PAIRED},
          std::pair{RefOrbitCalc::PerturbationAlg::GpuDirectLegacy, IDM_PERTURBATION_GPU_DIRECT_LEGACY},
          std::pair{RefOrbitCalc::PerturbationAlg::GPU, IDM_PERTURBATION_GPU}}) {
        const auto *node = FindMenuNode(orbitMenu->kids, command);
        ASSERT_TRUE(node && node->checkKind == FractalShark::CheckKind::Radio);
        ASSERT_TRUE(node->radioGroup == FractalShark::RadioGroup::PerturbationMode);
        ASSERT_TRUE(node->enableRule == FractalShark::Rule::EnableIfGpuActive);
        fractal.SetPerturbationAlg(mode);
        ASSERT_EQ(reference(), static_cast<uint32_t>(command));
        ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
        ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::RenderAlgorithm), pixelAlgorithm);
    }
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    ASSERT_EQ(reference(), static_cast<uint32_t>(IDM_PERTURBATION_AUTO));
    ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
}

TEST(MenuState_RadioGroupsFollowFractalState)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    FractalShark::MenuState state(fractal);

    const auto cpu64 = GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64);
    (void)fractal.SetRenderAlgorithm(cpu64);
    fractal.ResetDimensions(SIZE_MAX, SIZE_MAX, 4);
    fractal.SetIterationPrecision(8);
    fractal.GetLAParameters().SetThreading(LAParameters::LAThreadingAlgorithm::SingleThreaded);
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    fractal.UsePaletteType(FractalPaletteType::Summer);
    fractal.UsePalette(12);
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.SetIterType(IterTypeEnum::Bits64);
    fractal.SetNRInnerLoopBackend(NRInnerLoopBackend::CpuST);

    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::RenderAlgorithm),
              CommandForAlgorithm(RenderAlgorithmEnum::Cpu64));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::GpuAntialiasing),
              static_cast<uint32_t>(IDM_GPUANTIALIASING_16X));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::IterationPrecision),
              static_cast<uint32_t>(IDM_ITERATIONPRECISION_3X));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::LaThreading),
              static_cast<uint32_t>(IDM_LA_SINGLETHREADED));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::PerturbationMode),
              static_cast<uint32_t>(IDM_PERTURBATION_SINGLETHREAD_PERIODICITY));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::PaletteType),
              static_cast<uint32_t>(IDM_PALETTE_TYPE_3));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::PaletteBitDepth),
              static_cast<uint32_t>(IDM_PALETTE_12));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::MemoryAutosave),
              static_cast<uint32_t>(IDM_PERTURB_AUTOSAVE_OFF));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::IterationsWidth),
              static_cast<uint32_t>(IDM_64BIT_ITERATIONS));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::NRInnerLoopBackend),
              static_cast<uint32_t>(IDM_NR_INNERLOOP_CPUST));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::None), 0u);
}

TEST(MenuState_CustomPaletteRequiresSuccessfulLoad)
{
    Fractal fractal(
        32, 32, nullptr, false, std::numeric_limits<uint64_t>::max(), true, GpuMode::Disabled);
    FractalShark::MenuState state(fractal);

    ASSERT_FALSE(state.IsEnabled(FractalShark::Rule::EnableIfCustomPaletteLoaded));

    const std::filesystem::path palettePath =
        std::filesystem::temp_directory_path() / "fractalshark-menu-custom-palette-test.map";
    std::error_code error;
    std::filesystem::remove(palettePath, error);
    ASSERT_FALSE(static_cast<bool>(error));
    {
        std::ofstream output(palettePath);
        ASSERT_TRUE(static_cast<bool>(output));
        output << "0 0 0\n255 255 255\n";
    }

    fractal.LoadCustomPalette(palettePath);
    ASSERT_TRUE(state.IsEnabled(FractalShark::Rule::EnableIfCustomPaletteLoaded));
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::PaletteType),
              static_cast<uint32_t>(IDM_PALETTE_TYPE_5));

    std::filesystem::remove(palettePath, error);
    ASSERT_FALSE(static_cast<bool>(error));
}

TEST(MenuState_WindowSizeCommandsAreActions)
{
#include "MenuTreeDef.h"

    const auto nodes = std::span<const FractalShark::Node>{menu};
    const FractalShark::Node *windowed = FindMenuNode(nodes, IDM_WINDOWED);
    const FractalShark::Node *windowedSquare = FindMenuNode(nodes, IDM_WINDOWED_SQ);

    ASSERT_TRUE(windowed != nullptr);
    ASSERT_TRUE(windowedSquare != nullptr);
    ASSERT_TRUE(windowed->checkKind == FractalShark::CheckKind::None);
    ASSERT_TRUE(windowedSquare->checkKind == FractalShark::CheckKind::None);
}

TEST(ViewPresets_LoadViews33And34)
{
    MPIRPrecision restorePrecision{HighPrecision::defaultPrecisionInBits()};

    const ViewPresetResult view33 = GetViewPreset(33, 1, 0, 0);
    const ViewPresetResult view34 = GetViewPreset(34, 1, 0, 0);

    ASSERT_EQ(view33.numIterations, 2'147'483'646ull);
    ASSERT_EQ(view34.numIterations, 50'000'000'000ull);
    ASSERT_EQ(view33.gpuAntialiasing, 1u);
    ASSERT_EQ(view34.gpuAntialiasing, 1u);
    ASSERT_TRUE(view33.minX < view33.maxX);
    ASSERT_TRUE(view33.minY < view33.maxY);
    ASSERT_TRUE(view34.minX < view34.maxX);
    ASSERT_TRUE(view34.minY < view34.maxY);
}
