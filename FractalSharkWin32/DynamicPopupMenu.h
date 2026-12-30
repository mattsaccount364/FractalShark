// Native popup over the portable command tree. The menu owns its submenus
// and the snapshot of labels and symbols used by WM_DRAWITEM.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "AlgCmds.h"
#include "MenuTree.h"

#include "UniqueHMenu.h"

#include <optional>
#include <string>
#include <vector>

namespace FractalShark::Win32 {

class DynamicPopupMenu final {
public:
    static DynamicPopupMenu Create(const IMenuState &state);
    static HBITMAP SymbolBitmap(const MenuSymbol &symbol);
    HMENU
    GetPopup() const noexcept
    {
        return m_Popup.get();
    }
    std::optional<LRESULT> HandleMessage(HWND owner, UINT message, WPARAM wParam, LPARAM lParam) const;

private:
    struct Row {
        UINT Id;
        std::wstring Label;
        CheckKind Check;
        const MenuSymbol *Symbol; // Static portable symbol table.
    };

    // dwItemData is a one-based index, never a pointer into a growing
    // vector. Moving a newly created menu to the window preserves it.
    std::vector<Row> m_Rows;
    UniqueHMenu m_Popup;

    bool BuildMenuTree(HMENU parent, std::span<const Node> nodes, const IMenuState &state);
    bool InsertNodeAtEnd(HMENU menu, const Node &node, const IMenuState &state, bool drawRows);
    bool InsertItemAtEnd(HMENU menu, const Node &node, const IMenuState &state, bool drawRows);
    static bool InsertSeparatorAtEnd(HMENU menu);
    static bool InsertPopupAtEnd(HMENU menu, const Node &node, HMENU popup, const IMenuState &state);
    static UINT GetEnabledState(const Node &node, const IMenuState &state) noexcept;
    static void BuildPopupLabel(const Node &node,
                                const IMenuState &state,
                                wchar_t *buf,
                                size_t bufCount);
    static UINT GetMenuItemCountSafe(HMENU menu) noexcept;
};

} // namespace FractalShark::Win32
