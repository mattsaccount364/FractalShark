#include "TestFramework.h"

#include "AlgCmds.h"
#include "Fractal.h"
#include "FractalViewPresets.h"
#include "MenuState.h"
#include "MenuTree.h"
#include "RefOrbit/RefOrbitStorageCommands.h"
#include "RenderAlgorithm.h"
#include "ScopedMpir.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <span>
#include <utility>

namespace FractalShark::Tests {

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

TEST(MenuPolicy_CatalogCoverage)
{
#include "MenuTreeDef.h"
    std::set<FractalCommand> fixed;
    std::set<FractalCommand> shortcuts;
    const auto check = [](FractalCommand command) {
        const auto effect = EffectOf(command);
        ASSERT_TRUE(effect != CommandEffect::Missing);
        ASSERT_TRUE((SymbolFor(effect) != nullptr) == (effect != CommandEffect::Plain));
    };
    const auto visit = [&](const auto &self, std::span<const Node> nodes) -> void {
        for (const auto &node : nodes) {
            if (node.kind == Kind::Popup)
                self(self, node.kids);
            else if (node.kind == Kind::Item && node.id) {
                const auto command = CommandFromIdm(node.id);
                check(command);
                fixed.insert(command);
            }
        }
    };
    visit(visit, menu);
    for (const auto &entry : kCommands) {
        check(entry.id);
        if (!fixed.contains(entry.id))
            shortcuts.insert(entry.id);
    }
    ASSERT_EQ(fixed.size(), size_t{232});
    ASSERT_TRUE(fixed.contains(FractalCommand::PinReferenceOrbit));
    ASSERT_TRUE(EffectOf(FractalCommand::PinReferenceOrbit) == CommandEffect::Plain);
    for (const auto choice : {FractalCommand::ReferencePrecisionAuto,
                              FractalCommand::OverrideReferenceOrbitPrecision,
                              FractalCommand::HierarchicalGuardAuto,
                              FractalCommand::HierarchicalGuardOff,
                              FractalCommand::HierarchicalGuardCustom}) {
        ASSERT_TRUE(fixed.contains(choice));
        ASSERT_TRUE(EffectOf(choice) == CommandEffect::Deferred);
    }
    ASSERT_TRUE(fixed.contains(FractalCommand::View35));
    ASSERT_TRUE(fixed.contains(FractalCommand::View36));
    ASSERT_TRUE(fixed.contains(FractalCommand::PerturbationMT2Periodicity));
    ASSERT_TRUE(EffectOf(FractalCommand::PerturbationMT2Periodicity) == CommandEffect::Deferred);
    ASSERT_TRUE(fixed.contains(FractalCommand::FailOnHierarchicalRestart));
    ASSERT_TRUE(EffectOf(FractalCommand::FailOnHierarchicalRestart) == CommandEffect::Plain);
    for (const auto &entry : RefOrbitBackendPolicy::Catalog()) {
        if (RefOrbitBackendPolicy::IsHierarchical(entry.Value)) {
            ASSERT_TRUE(fixed.contains(entry.Command));
            ASSERT_TRUE(EffectOf(entry.Command) == CommandEffect::Deferred);
        }
    }
    for (const auto &entry : FeatureFinderChoices) {
        ASSERT_TRUE(fixed.contains(entry.Command));
        ASSERT_TRUE(EffectOf(entry.Command) == CommandEffect::Plain);
    }
    ASSERT_TRUE(fixed.contains(FractalCommand::SaveRefOrbitImagExact));
    ASSERT_TRUE(EffectOf(FractalCommand::SaveRefOrbitImagExact) == CommandEffect::Plain);
    // A shortcut entry alone does not make a choice available in the
    // shared Windows/Linux menu. All five alternatives use the same effect.
    for (const auto &entry : RefOrbitStorageCommands) {
        ASSERT_TRUE(fixed.contains(entry.Id));
        ASSERT_TRUE(EffectOf(entry.Id) == CommandEffect::Deferred);
    }
    for (auto choice : {FractalCommand::LaDense, FractalCommand::LaDeduplicated}) {
        ASSERT_TRUE(fixed.contains(choice));
        ASSERT_TRUE(EffectOf(choice) == CommandEffect::Deferred);
    }
    ASSERT_TRUE(fixed.contains(FractalCommand::About));
    ASSERT_TRUE(EffectOf(FractalCommand::About) == CommandEffect::Plain);
    ASSERT_EQ(IdmFromCommand(FractalCommand::About), uint32_t{IDM_ABOUT});
    ASSERT_TRUE(fixed.contains(FractalCommand::CustomFormula));
    ASSERT_TRUE(EffectOf(FractalCommand::CustomFormula) == CommandEffect::Render);
    ASSERT_EQ(shortcuts.size(), size_t{18});
    ASSERT_TRUE(EffectOf(FractalCommand::SquareView) == CommandEffect::Render);
    ASSERT_TRUE(EffectOf(FractalCommand::IncreaseIterations24x) == CommandEffect::Automatic);
    ASSERT_TRUE(EffectOf(FractalCommand::GpuAntialiasing16x) == CommandEffect::Automatic);
    ASSERT_TRUE(EffectOf(FractalCommand::OverrideReferenceOrbitPrecision) == CommandEffect::Deferred);
    ASSERT_TRUE(EffectOf(FractalCommand::FeatureFinderClear) == CommandEffect::Redraw);
    ASSERT_TRUE(EffectOf(FractalCommand::PerturbationLoad) == CommandEffect::Redraw);
    ASSERT_TRUE(EffectOf(FractalCommand::SaveRefOrbitText) == CommandEffect::Plain);
    ASSERT_TRUE(EffectOf(FractalCommand::SaveHiResBmp) == CommandEffect::Separate);
}

TEST(MenuPolicy_RefreshSymbolAndLegend)
{
    // Both operations share one legend entry while retaining different queue behavior.
    const auto *refresh = SymbolFor(CommandEffect::Redraw);
    ASSERT_TRUE(refresh != nullptr);
    ASSERT_TRUE(refresh == SymbolFor(CommandEffect::Recolor));
    ASSERT_TRUE(refresh->Description == L"Refresh existing image");
    ASSERT_EQ(refresh->Rgb, 0x1ca36au);

    std::set<const MenuSymbol *> distinct;
    for (const auto &entry : MenuLegend) {
        const auto *symbol = SymbolFor(entry.legendEffect);
        ASSERT_TRUE(symbol != nullptr);
        ASSERT_TRUE(distinct.insert(symbol).second);
    }
    ASSERT_EQ(distinct.size(), size_t{5});
    ASSERT_TRUE(distinct.contains(refresh));
}

TEST(MenuPolicy_WindowAndRepaintSymbols)
{
#include "MenuTreeDef.h"
    Fractal fractal(16, 16, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    auto &pool = *fractal.GetRenderPool();
    pool.Drain();
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.SetNumIterations<uint32_t>(64);
    fractal.CalcFractal(true);

    const MenuState state(fractal);
    const auto check = [&](FractalCommand command, CommandEffect expected) {
        const auto *node = FindMenuNode(menu, IdmFromCommand(command));
        ASSERT_TRUE(node != nullptr);
        ASSERT_TRUE(state.GetCommandEffect(command) == expected);
        ASSERT_TRUE(SymbolFor(*node, state) == SymbolFor(expected));
    };
    const auto toggle = [&] { pool.EnqueueRepaintToggle().Wait(); };
    const auto recolor = [&] {
        fractal.EnqueuePaletteRecolor("request recolor", [](Fractal &) {}).Wait();
    };

    check(FractalCommand::Windowed, CommandEffect::Render);
    check(FractalCommand::WindowedSq, CommandEffect::Render);
    check(FractalCommand::Minimize, CommandEffect::Plain);
    check(FractalCommand::Palette5, CommandEffect::Recolor);
    check(FractalCommand::FeatureFinderClear, CommandEffect::Redraw);
    check(FractalCommand::Repainting, CommandEffect::Plain);
    toggle();
    check(FractalCommand::Windowed, CommandEffect::Deferred);
    check(FractalCommand::WindowedSq, CommandEffect::Deferred);
    check(FractalCommand::Minimize, CommandEffect::Plain);
    check(FractalCommand::ZoomIn, CommandEffect::Deferred);
    check(FractalCommand::LoadLocation, CommandEffect::Deferred);
    check(FractalCommand::GpuAntialiasing4x, CommandEffect::Deferred);
    check(FractalCommand::Palette5, CommandEffect::Deferred);
    check(FractalCommand::FeatureFinderClear, CommandEffect::Redraw);
    check(FractalCommand::SaveHiResBmp, CommandEffect::Separate);
    check(FractalCommand::Repainting, CommandEffect::Redraw);
    recolor();
    check(FractalCommand::Repainting, CommandEffect::Recolor);
    toggle();
    check(FractalCommand::Repainting, CommandEffect::Plain);
    check(FractalCommand::GpuAntialiasing4x, CommandEffect::Automatic);

    // The platform resize callback supplies the render request. Recoloring
    // on either side of that request must leave one full render pending.
    toggle();
    check(FractalCommand::Repainting, CommandEffect::Redraw);
    recolor();
    fractal.EnqueueNavigation(
               "resize", [](Fractal &f) { f.ResetDimensions(24, 16, UINT32_MAX); }, true)
        .Wait();
    check(FractalCommand::Repainting, CommandEffect::Render);
    recolor();
    check(FractalCommand::Repainting, CommandEffect::Render);
    pool.Drain();
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{16});
    toggle();
    pool.Drain();
    ASSERT_EQ(fractal.GetCurIters().m_OutputWidth, size_t{24});
    toggle();
    check(FractalCommand::Repainting, CommandEffect::Redraw);
    toggle();
    check(FractalCommand::Repainting, CommandEffect::Plain);
}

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
    ASSERT_EQ(state.IsEnabled(FractalShark::Rule::EnableIfFeatureFinderCheckpointExists),
              checkpointInitiallyExists);

    if (!checkpointInitiallyExists) {
        {
            std::ofstream output(checkpoint);
            output << "menu-state test\n";
        }
        ASSERT_TRUE(state.IsEnabled(FractalShark::Rule::EnableIfFeatureFinderCheckpointExists));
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
    size_t renderers = 0;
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
        ASSERT_TRUE(SupportsOrbitStorage(algorithm.Algorithm));
        ++renderers;
    }
    ASSERT_EQ(renderers, size_t{6});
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
        return state.GetRadioSelection(FractalShark::RadioGroup::FeatureFinderBackend);
    };
    const auto reference = [&] {
        return state.GetRadioSelection(FractalShark::RadioGroup::PerturbationMode);
    };
    ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
    ASSERT_EQ(reference(), static_cast<uint32_t>(FractalCommand::PerturbationHierarchicalReturnMap));
    const auto restart = static_cast<uint32_t>(FractalCommand::FailOnHierarchicalRestart);
    const auto *toggle = FindMenuNode(menu, restart);
    ASSERT_TRUE(toggle && toggle->checkKind == CheckKind::Toggle);
    ASSERT_TRUE(state.IsChecked(restart));
    fractal.SetFailOnHierarchicalRestart(false);
    ASSERT_FALSE(state.IsChecked(restart));
    ASSERT_FALSE(state.IsEnabled(FractalShark::Rule::EnableIfGpuActive));
    for (const auto &choice : FeatureFinderChoices) {
        const auto command = IdmFromCommand(choice.Command);
        const auto *entry = FindMenuNode(menu, command);
        ASSERT_TRUE(entry && entry->checkKind == CheckKind::Radio);
        ASSERT_TRUE(entry->radioGroup == RadioGroup::FeatureFinderBackend);
        ASSERT_EQ(state.IsEnabled(entry->enableRule), !IsGpuFeatureFinderBackend(choice.Backend));
        fractal.SetFeatureFinderBackend(choice.Backend);
        ASSERT_EQ(nr(), command);
    }
    fractal.SetFeatureFinderBackend(FeatureFinderBackend::Auto);
    const FractalShark::Node *orbitMenu = nullptr;
    for (const auto &node : menu) {
        if (node.adornGroup == FractalShark::RadioGroup::PerturbationMode) {
            ASSERT_TRUE(orbitMenu == nullptr);
            orbitMenu = &node;
        }
    }
    ASSERT_TRUE(orbitMenu && orbitMenu->text == L"Reference Orbit");
    for (const auto &option : FractalShark::RefOrbitBackendPolicy::Catalog()) {
        const auto *entry = FindMenuNode(orbitMenu->kids, FractalShark::IdmFromCommand(option.Command));
        ASSERT_TRUE(entry &&
                    entry->text == FractalShark::RefOrbitBackendPolicy::MenuLabel(option.Value));
        ASSERT_TRUE(entry->checkKind == CheckKind::Radio);
        ASSERT_TRUE(entry->radioGroup == RadioGroup::PerturbationMode);
    }
    const auto pixelAlgorithm = state.GetRadioSelection(FractalShark::RadioGroup::RenderAlgorithm);
    for (const auto &option : RefOrbitBackendPolicy::Catalog()) {
        const auto mode = option.Value;
        if (!RefOrbitBackendPolicy::IsGpu(mode) && !RefOrbitBackendPolicy::IsHierarchical(mode))
            continue;
        const auto command = IdmFromCommand(option.Command);
        const auto *node = FindMenuNode(orbitMenu->kids, command);
        ASSERT_TRUE(node && node->checkKind == FractalShark::CheckKind::Radio);
        ASSERT_TRUE(node->radioGroup == FractalShark::RadioGroup::PerturbationMode);
        ASSERT_EQ(state.IsEnabled(node->enableRule), !RefOrbitBackendPolicy::IsGpu(mode));
        fractal.SetPerturbationAlg(mode);
        ASSERT_EQ(reference(), static_cast<uint32_t>(command));
        ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
        ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::RenderAlgorithm), pixelAlgorithm);
    }
    fractal.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::Auto);
    ASSERT_EQ(reference(), static_cast<uint32_t>(IDM_PERTURBATION_AUTO));
    ASSERT_EQ(nr(), static_cast<uint32_t>(IDM_NR_INNERLOOP_AUTO));
}

TEST(MenuState_SharedRadioGroupsAndFileCommands)
{
#include "MenuTreeDef.h"
    Fractal fractal{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    const MenuState state{fractal};
    std::set<RadioGroup> groups, selected;
    const auto visit = [&](const auto &self, std::span<const Node> items) -> void {
        for (const auto &node : items) {
            if (node.kind == Kind::Popup)
                self(self, node.kids);
            if (node.checkKind == CheckKind::Toggle) {
                // A mixed popup groups only its radio choices. Independent
                // toggles retain their own check state on both platforms.
                ASSERT_TRUE(node.radioGroup == RadioGroup::None && node.id);
                ASSERT_EQ(IsMenuItemChecked(node, state), state.IsChecked(node.id));
            }
            if (node.checkKind != CheckKind::Radio)
                continue;
            ASSERT_TRUE(node.radioGroup != RadioGroup::None && node.id);
            groups.insert(node.radioGroup);
            if (IsMenuItemChecked(node, state))
                ASSERT_TRUE(selected.insert(node.radioGroup).second);
        }
    };
    visit(visit, menu);
    ASSERT_EQ(groups.size(), size_t{17});
    ASSERT_TRUE(selected.contains(RadioGroup::ReferencePrecision));
    ASSERT_TRUE(selected.contains(RadioGroup::HierarchicalGuard));
    ASSERT_TRUE(groups == selected);
    const auto root = std::span<const Node>{menu};
    bool found = false;
    for (size_t i = 1; i < root.size(); ++i) {
        if (root[i].text != L"LA Parameters")
            continue;
        ASSERT_TRUE(i >= 2 && root[i - 2].text == L"Choose Render Algorithm");
        ASSERT_TRUE(root[i - 1].text == L"Orbit storage");
        ASSERT_EQ(root[i - 1].kids.size(), RefOrbitStorageMethods.size());
        for (const auto &entry : RefOrbitStorageCommands)
            ASSERT_TRUE(FindMenuNode(root[i - 1].kids, IdmFromCommand(entry.Id)));
        ASSERT_TRUE(FindMenuNode(root[i].kids, IdmFromCommand(FractalCommand::LaCompact)));
        ASSERT_TRUE(FindMenuNode(root[i].kids, IdmFromCommand(FractalCommand::LaDeduplicated)));
        found = true;
    }
    ASSERT_TRUE(found);
    const auto *saved = FindMenuNode(root, IDM_LOAD_REFORBIT_IMAG_MAX_SAVED);
    const auto *current = FindMenuNode(root, IDM_LOAD_REFORBIT_IMAG_MAX);
    ASSERT_TRUE(saved && current && saved->text == L"Load Imagina (saved precision)...");
    ASSERT_TRUE(current->text == L"Load Imagina (current renderer)...");
    ASSERT_TRUE(saved + 1 == current);
}

TEST(MenuState_OrbitStorageAndIndependentLAControls)
{
    Fractal fractal{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    FractalShark::MenuState state{fractal};
    const auto selected = [&](RadioGroup group, FractalCommand command) {
        ASSERT_EQ(state.GetRadioSelection(group), IdmFromCommand(command));
        ASSERT_TRUE(EffectOf(command) == CommandEffect::Deferred);
    };
    selected(RadioGroup::LaStorage, FractalCommand::LaDense);
    selected(RadioGroup::OrbitStorage, FractalCommand::OrbitUncompressed);
    selected(RadioGroup::LaGrouping, FractalCommand::LaFine);
    selected(RadioGroup::LaAcceptance, FractalCommand::LaStandard);
    ASSERT_TRUE(fractal.SetRenderAlgorithm(
        GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64PerturbedBLAV2HDR)));
    for (const auto &entry : RefOrbitStorageCommands) {
        ASSERT_TRUE(state.CommandEnabled(IdmFromCommand(entry.Id)));
        ASSERT_TRUE(RefOrbitStorageFromCommand(entry.Id) == entry.Method);
        fractal.SetOrbitStorage({entry.Method});
        selected(RadioGroup::OrbitStorage, entry.Id);
        selected(RadioGroup::LaGrouping, FractalCommand::LaFine);
        selected(RadioGroup::LaStorage, FractalCommand::LaDense);
    }
    fractal.GetLAParameters().SetGrouping(LAParameters::Grouping::Compact);
    fractal.GetLAParameters().SetAcceptance(LAParameters::Acceptance::Relaxed);
    fractal.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);
    fractal.SetOrbitStorage({RefOrbitStorageMode::LossyRC});
    selected(RadioGroup::OrbitStorage, FractalCommand::OrbitLossyRC);
    selected(RadioGroup::LaGrouping, FractalCommand::LaCompact);
    selected(RadioGroup::LaAcceptance, FractalCommand::LaRelaxed);
    selected(RadioGroup::LaStorage, FractalCommand::LaDeduplicated);

    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::Cpu64)));
    for (const auto &entry : RefOrbitStorageCommands) {
        ASSERT_EQ(state.CommandEnabled(IdmFromCommand(entry.Id)),
                  entry.Method == RefOrbitStorageMode::Uncompressed);
        fractal.SetOrbitStorage({entry.Method});
        selected(RadioGroup::OrbitStorage, FractalCommand::OrbitUncompressed);
    }
    // Auto resolves with each viewport mutation, including navigating back.
    ASSERT_TRUE(fractal.SetRenderAlgorithm(GetRenderAlgorithmTupleEntry(RenderAlgorithmEnum::AUTO)));
    fractal.View(5, false);
    ASSERT_TRUE(SupportsOrbitStorage(fractal.GetRenderAlgorithm().Algorithm));
    fractal.SetOrbitStorage({RefOrbitStorageMode::LosslessFixedBitmap});
    selected(RadioGroup::OrbitStorage, FractalCommand::OrbitLosslessFixedBitmap);
    fractal.View(0, false);
    selected(RadioGroup::OrbitStorage, FractalCommand::OrbitUncompressed);
    fractal.View(5, false);
    selected(RadioGroup::OrbitStorage, FractalCommand::OrbitUncompressed);
    fractal.GetLAParameters().AdjustLAThresholdCScaleExponent(-1);
    ASSERT_EQ(state.GetRadioSelection(RadioGroup::LaAcceptance), 0u);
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
    fractal.SetFeatureFinderBackend(FeatureFinderBackend::CpuST);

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
    ASSERT_EQ(state.GetRadioSelection(FractalShark::RadioGroup::FeatureFinderBackend),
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

    ASSERT_TRUE(FindMenuNode(nodes, IDM_VIEW35) != nullptr);
    ASSERT_TRUE(FindMenuNode(nodes, IDM_VIEW36) != nullptr);
    ASSERT_TRUE(windowed != nullptr);
    ASSERT_TRUE(windowedSquare != nullptr);
    ASSERT_TRUE(windowed->checkKind == FractalShark::CheckKind::None);
    ASSERT_TRUE(windowedSquare->checkKind == FractalShark::CheckKind::None);
}

TEST(ViewPresets_LoadViews33To35)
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
    const ViewPresetResult view35 = GetViewPreset(35, 1, 0, 0);
    ASSERT_EQ(view35.numIterations, 69'120'000ull);
    ASSERT_EQ(view35.gpuAntialiasing, 4u);
    ASSERT_TRUE(view35.minX < view35.maxX);
    ASSERT_TRUE(view35.minY < view35.maxY);
}

} // namespace FractalShark::Tests
