//
// MenuTree.h - portable, backend-agnostic menu data tree.
//
// This header defines the data layer of the application's context menu so
// both the Win32 GUI and the Linux GUI can walk the same tree. It is
// intentionally free of any windowing-system dependency: command IDs are
// plain uint32_t, optional Win32-only fields (HBITMAP/ULONG_PTR) are stored
// as void*/uintptr_t and treated as opaque. The Linux GUI ignores them.
//
// Lifetime invariants (carried over from the original DynamicPopupMenu
// design):
//
//   - Node::Kids is std::span<const Node>. It is non-owning and assumes the
//     referenced child arrays have stable lifetime (typically static const
//     Node[]).
//
//   - Avoid storing std::initializer_list inside Node; braced child lists
//     create temporary arrays whose backing storage can go away before the
//     consumer recurses. The FS_POPUP macros in MenuTreeDef.h hoist children
//     into hidden static const Node arrays to keep storage stable for the
//     lifetime of the program.
//
// The Win32 builder (FractalSharkWin32/DynamicPopupMenu.{h,cpp}) and the
// Linux builder (FractalSharkLinux, future) both consume this same tree.
//

#pragma once

#include "CommandCatalog.h"
#include "FeatureAutoZoomPlayback.h"
#include "FeatureFinder/FeatureFinderMode.h"
#include "RefOrbit/RefOrbitBackendPolicy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

// X11 (Xlib.h) defines `None` and `Always` as preprocessor macros that
// collide with our enum member names below.  Undefine them here so any
// translation unit that includes both headers (in either order) works.
// Code that genuinely needs the X11 constants can still spell them as
// `0L` (None) and `2` (Always) directly, or re-include <X11/X.h> *after*
// this header.
#ifdef None
#undef None
#endif
#ifdef Always
#undef Always
#endif

namespace FractalShark {

enum class RadioGroup : uint16_t {
    None = 0,

    RenderAlgorithm,
    GpuAntialiasing,
    IterationPrecision,
    LaThreading,
    LaAcceptance,
    LaGrouping,
    OrbitStorage,
    LaStorage,
    PerturbationMode,
    ReferencePrecision,
    HierarchicalGuard,
    PaletteType,
    PaletteBitDepth,
    MemoryAutosave,
    IterationsWidth,
    FeatureFinderBackend,
    FeatureAutoZoomSpeed,
};

enum class Rule : uint16_t {
    Always = 0,
    Never,

    EnableIfGpuActive,
    EnableIfCpuActive,
    EnableIfPerturbationAvailable,
    EnableIfFeatureFinderCheckpointExists,
    EnableIfCustomPaletteLoaded,
};

struct IMenuState {
    virtual ~IMenuState() = default;

    virtual bool IsEnabled(Rule rule) const noexcept = 0;
    virtual bool
    CommandEnabled(uint32_t) const noexcept
    {
        return true;
    }
    virtual CommandEffect GetCommandEffect(FractalCommand command) const noexcept = 0;
    virtual bool IsChecked(uint32_t commandId) const noexcept = 0;
    virtual uint32_t GetRadioSelection(RadioGroup group) const = 0;

    virtual uint32_t
    GetPopupAdornmentCommandId(RadioGroup /*group*/) const noexcept
    {
        return 0;
    }

    // A live menu label owns its text. The producer can publish a different
    // frame as soon as the state lock is released.
    virtual std::wstring
    GetCommandLabel(uint32_t /*commandId*/) const
    {
        return {};
    }
};

enum class Kind : uint8_t { Item, Separator, Popup };

enum class CheckKind : uint8_t {
    None = 0,
    Toggle,
    Radio,
};

struct Node final {
    Kind kind;
    std::wstring_view text;
    uint32_t id;
    Rule enableRule;

    std::span<const Node> kids;
    CheckKind checkKind;
    RadioGroup radioGroup;
    bool isDefault;
    bool ownerDraw;
    void *hbmpItem;     // Win32 HBITMAP cast to void *; nullptr on Linux
    uintptr_t itemData; // Win32 ULONG_PTR; 0 on Linux
    RadioGroup adornGroup;
    CommandEffect legendEffect{CommandEffect::Missing};
};

// A group can span several nested menus, and one menu may contain multiple
// groups. Determine membership by command, never by sibling index or range.
inline bool
IsMenuItemChecked(const Node &node, const IMenuState &state)
{
    if (node.checkKind == CheckKind::Toggle)
        return state.IsChecked(node.id);
    if (node.checkKind == CheckKind::Radio)
        return node.id != 0 && state.GetRadioSelection(node.radioGroup) == node.id;
    return false;
}

// Both presenters use the same silhouettes and RGB colors. Coordinates
// run from -1 to +1 in the icon square with positive Y pointing down.
struct MenuSymbol {
    CommandEffect Effect;
    uint32_t Rgb;
    std::wstring_view Description;

    bool
    Contains(float x, float y) const noexcept
    {
        const float ax = x < 0 ? -x : x;
        const float ay = y < 0 ? -y : y;
        const float radiusSquared = x * x + y * y;
        switch (Effect) {
            case CommandEffect::Render:
                return x >= -0.65f && x + 1.8f * ay <= 0.92f;
            case CommandEffect::Automatic:
                return radiusSquared <= 0.85f &&
                       (radiusSquared >= 0.42f || (ax < 0.13f && y <= 0) || (ay < 0.13f && x >= 0));
            case CommandEffect::Deferred:
                return (ay < 0.17f && x >= -0.9f && x <= 0.6f) ||
                       (x + ay >= 0.4f && x + ay <= 0.98f && ay <= 0.78f);
            case CommandEffect::Redraw:
                return radiusSquared >= 0.33f && radiusSquared <= 0.85f;
            case CommandEffect::Separate:
                return (2.3f * ax + ay < 1 || ax + 2.3f * ay < 1);
            default:
                return false;
        }
    }
};

inline constexpr MenuSymbol MenuSymbols[] = {
    {CommandEffect::Render, 0xea7025, L"Render immediately"},
    {CommandEffect::Automatic, 0xdba600, L"Render after a short pause"},
    {CommandEffect::Deferred, 0x3783dc, L"Apply on resume or next render"},
    {CommandEffect::Redraw, 0x1ca36a, L"Refresh existing image"},
    {CommandEffect::Separate, 0xdf3943, L"Separate calculation"}};

inline const MenuSymbol *
SymbolFor(CommandEffect effect) noexcept
{
    // The green ring means the fractal iterations stay valid. Only the menu
    // groups recoloring pixels and redrawing overlays under one symbol.
    if (effect == CommandEffect::Recolor)
        effect = CommandEffect::Redraw;
    for (const auto &symbol : MenuSymbols)
        if (symbol.Effect == effect)
            return &symbol;
    return nullptr;
}

inline const MenuSymbol *
SymbolFor(const Node &node, const IMenuState &state)
{
    return SymbolFor(node.id ? state.GetCommandEffect(CommandFromIdm(node.id)) : node.legendEffect);
}

constexpr Node
Sep() noexcept
{
    return Node{Kind::Separator,
                L"",
                0u,
                Rule::Always,
                {},
                CheckKind::None,
                RadioGroup::None,
                false,
                false,
                nullptr,
                0u,
                RadioGroup::None};
}

constexpr Node
Item(std::wstring_view text, uint32_t id, Rule enableRule = Rule::Always) noexcept
{
    return Node{Kind::Item,
                text,
                id,
                enableRule,
                {},
                CheckKind::None,
                RadioGroup::None,
                false,
                false,
                nullptr,
                0u,
                RadioGroup::None};
}

constexpr Node
Toggle(std::wstring_view text, uint32_t id, Rule enableRule = Rule::Always) noexcept
{
    return Node{Kind::Item,
                text,
                id,
                enableRule,
                {},
                CheckKind::Toggle,
                RadioGroup::None,
                false,
                false,
                nullptr,
                0u,
                RadioGroup::None};
}

constexpr Node
Radio(std::wstring_view text, uint32_t id, RadioGroup group, Rule enableRule = Rule::Always) noexcept
{
    return Node{Kind::Item,
                text,
                id,
                enableRule,
                {},
                CheckKind::Radio,
                group,
                false,
                false,
                nullptr,
                0u,
                RadioGroup::None};
}

// FractalCommand-typed overloads. These forward to the uint32_t versions
// after casting the command to its underlying numeric ID, so existing call
// sites that already pass uint32_t still resolve cleanly. New menu entries
// authored against MenuTreeDef.h pick the strongly-typed path.
constexpr Node
Item(std::wstring_view text, FractalCommand id, Rule enableRule = Rule::Always) noexcept
{
    return Item(text, IdmFromCommand(id), enableRule);
}

constexpr Node
Toggle(std::wstring_view text, FractalCommand id, Rule enableRule = Rule::Always) noexcept
{
    return Toggle(text, IdmFromCommand(id), enableRule);
}

constexpr Node
Radio(std::wstring_view text,
      FractalCommand id,
      RadioGroup group,
      Rule enableRule = Rule::Always) noexcept
{
    return Radio(text, IdmFromCommand(id), group, enableRule);
}

struct FeatureAutoZoomChoice {
    FeatureAutoZoomSpeed Speed;
    FractalCommand Command;
    std::wstring_view Label;
};

// The two menu backends, radio state and command dispatcher share this mapping.
inline constexpr FeatureAutoZoomChoice FeatureAutoZoomChoices[] = {
    {FeatureAutoZoomSpeed::Fps5, FractalCommand::FeatureAutoZoom5, L"5 FPS"},
    {FeatureAutoZoomSpeed::Fps10, FractalCommand::FeatureAutoZoom10, L"10 FPS"},
    {FeatureAutoZoomSpeed::Fps24, FractalCommand::FeatureAutoZoom24, L"24 FPS"},
    {FeatureAutoZoomSpeed::Fps30, FractalCommand::FeatureAutoZoom30, L"30 FPS"},
    {FeatureAutoZoomSpeed::Fps60, FractalCommand::FeatureAutoZoom60, L"60 FPS"},
    {FeatureAutoZoomSpeed::Max, FractalCommand::FeatureAutoZoomMax, L"Max"},
};

// Zero IDs are informational rows. They never dispatch a command.
inline constexpr auto MenuLegend = [] {
    std::array<Node, std::size(MenuSymbols)> items{};
    for (size_t i = 0; i < items.size(); ++i) {
        items[i] = Item(MenuSymbols[i].Description, 0u);
        items[i].legendEffect = MenuSymbols[i].Effect;
    }
    return items;
}();

inline constexpr auto FeatureAutoZoomItems = [] {
    std::array<Node, std::size(FeatureAutoZoomChoices)> items{};
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &choice = FeatureAutoZoomChoices[i];
        items[i] = Radio(choice.Label, choice.Command, RadioGroup::FeatureAutoZoomSpeed);
    }
    return items;
}();

// One mapping for the radio mark and for dispatch in both native menus.
// GPU product selection inside Auto is never a separate user request.
struct FeatureFinderMenuEntry {
    FeatureFinderBackend Backend;
    FractalCommand Command;
    std::wstring_view Label;
};

inline constexpr FeatureFinderMenuEntry FeatureFinderChoices[] = {
    {FeatureFinderBackend::Auto, FractalCommand::NrInnerLoopAuto, L"NR Inner Loop: Auto (CPU or GPU)"},
    {FeatureFinderBackend::CpuST, FractalCommand::NrInnerLoopCpuSt, L"NR Inner Loop: CPU ST"},
    {FeatureFinderBackend::CpuMT, FractalCommand::NrInnerLoopCpu, L"NR Inner Loop: CPU MT"},
    {FeatureFinderBackend::GpuDirect,
     FractalCommand::NrInnerLoopGpuDirect,
     L"NR Inner Loop: GPU Direct Convolution"},
    {FeatureFinderBackend::GpuNtt, FractalCommand::NrInnerLoopGpuNtt, L"NR Inner Loop: GPU NTT"},
    {FeatureFinderBackend::HierarchicalReturnMap,
     FractalCommand::NrInnerLoopHierarchicalReturnMap,
     L"NR Inner Loop: Auto - Hierarchical (Experimental)"},
    {FeatureFinderBackend::HierarchicalCpuST,
     FractalCommand::NrInnerLoopHierarchicalCpuST,
     L"NR Inner Loop: CPU ST - Hierarchical"},
    {FeatureFinderBackend::HierarchicalCpuMT,
     FractalCommand::NrInnerLoopHierarchicalCpuMT,
     L"NR Inner Loop: CPU MT - Hierarchical"},
    {FeatureFinderBackend::HierarchicalGpuDirect,
     FractalCommand::NrInnerLoopHierarchicalGpuDirect,
     L"NR Inner Loop: GPU Direct - Hierarchical"},
    {FeatureFinderBackend::HierarchicalGpuNtt,
     FractalCommand::NrInnerLoopHierarchicalGpuNtt,
     L"NR Inner Loop: GPU NTT - Hierarchical"},
};

constexpr Node
FeatureFinderChoice(FeatureFinderBackend backend)
{
    for (const auto &entry : FeatureFinderChoices)
        if (entry.Backend == backend)
            return Radio(entry.Label,
                         entry.Command,
                         RadioGroup::FeatureFinderBackend,
                         IsGpuFeatureFinderBackend(backend) ? Rule::EnableIfGpuActive : Rule::Always);
    return {};
}

// Keep menu order in the tree and share names and commands with the CLI
// and dispatcher. MT5 retains its separate availability rule.
inline Node
ReferenceOrbitChoice(RefOrbitBackend backend)
{
    const auto label = RefOrbitBackendPolicy::MenuLabel(backend);
    const auto command = RefOrbitBackendPolicy::MenuCommand(backend);
    if (backend == RefOrbitBackend::MTPeriodicity5)
        return Radio(label, command, RadioGroup::PerturbationMode, Rule::EnableIfPerturbationAvailable);
    return Radio(label,
                 command,
                 RadioGroup::PerturbationMode,
                 RefOrbitBackendPolicy::IsGpu(backend) ? Rule::EnableIfGpuActive : Rule::Always);
}

constexpr Node
Popup(std::wstring_view text,
      std::span<const Node> kids,
      Rule enableRule = Rule::Always,
      RadioGroup adornGroup = RadioGroup::None) noexcept
{
    return Node{Kind::Popup,
                text,
                0u,
                enableRule,
                kids,
                CheckKind::None,
                RadioGroup::None,
                false,
                false,
                nullptr,
                0u,
                adornGroup};
}

} // namespace FractalShark
