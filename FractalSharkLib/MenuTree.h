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
// The Win32 builder (FractalSharkGuiWin32/DynamicPopupMenu.{h,cpp}) and the
// Linux builder (FractalSharkGuiLinux, future) both consume this same tree.
//

#pragma once

#include "CommandCatalog.h"
#include "FeatureAutoZoomPlayback.h"
#include "RefOrbitBackendPolicy.h"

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
    PerturbationMode,
    PaletteType,
    PaletteBitDepth,
    MemoryAutosave,
    IterationsWidth,
    NRInnerLoopBackend,
    FeatureAutoZoomSpeed,
};

enum class Rule : uint16_t {
    Always = 0,
    Never,

    EnableIfGpuActive,
    EnableIfCpuActive,
    EnableIfPerturbationAvailable,
    EnableIfNRCheckpointExists,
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
};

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

inline constexpr auto FeatureAutoZoomItems = [] {
    std::array<Node, std::size(FeatureAutoZoomChoices)> items{};
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &choice = FeatureAutoZoomChoices[i];
        items[i] = Radio(choice.Label, choice.Command, RadioGroup::FeatureAutoZoomSpeed);
    }
    return items;
}();

// Keep menu order in the tree and share names and commands with the CLI
// and dispatcher. MT5 retains its separate availability rule.
inline Node
ReferenceOrbitChoice(RefOrbitBackend backend)
{
    const auto label = RefOrbitBackendPolicy::MenuLabel(backend);
    const auto command = RefOrbitBackendPolicy::MenuCommand(backend);
    if (backend == RefOrbitBackend::MTPeriodicity5)
        return Item(label, command, Rule::EnableIfPerturbationAvailable);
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
