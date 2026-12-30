#include "StdAfx.h"
#include "AlgCmds.h"
#include "DynamicPopupMenu.h"
#include "UniqueHMenu.h"

#include <algorithm>
#include <cstddef> // size_t
#include <cwchar>  // wmemcpy, wcslen, wmemset
#include <map>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility> // std::exchange

namespace FractalShark::Win32 {

// -------------------- UniqueHMenu --------------------

UniqueHMenu::~UniqueHMenu() { reset(); }

UniqueHMenu &
UniqueHMenu::operator=(UniqueHMenu &&other) noexcept
{
    if (this != &other) {
        reset();
        h_ = std::exchange(other.h_, nullptr);
    }
    return *this;
}

void
UniqueHMenu::reset(HMENU h) noexcept
{
    if (h_) {
        ::DestroyMenu(h_);
    }
    h_ = h;
}

// Native menus borrow the action bitmap. Keep a small cache for each DPI
// used by the UI thread. Selection is independent of the command effect.
namespace {

UINT
MenuDpi(HWND owner)
{
    const auto dpi = ::GetDpiForWindow(owner);
    return dpi ? dpi : USER_DEFAULT_SCREEN_DPI;
}

HBITMAP
MenuBitmap(const MenuSymbol &symbol, int size, uint32_t rgb)
{
    struct DestroyBitmap {
        void
        operator()(HBITMAP bitmap) const noexcept
        {
            ::DeleteObject(bitmap);
        }
    };
    using OwnedBitmap = std::unique_ptr<std::remove_pointer_t<HBITMAP>, DestroyBitmap>;
    static thread_local std::map<std::tuple<CommandEffect, int, uint32_t>, OwnedBitmap> bitmaps;
    auto &bitmap = bitmaps[{symbol.Effect, size, rgb}];
    if (!bitmap) {
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = size;
        info.bmiHeader.biHeight = -size; // top-down, transparent BGRA
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        void *pixels = nullptr;
        bitmap.reset(::CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &pixels, nullptr, 0));
        if (!bitmap)
            return nullptr;
        const auto step = 2.f / static_cast<float>(size);
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                static_cast<uint32_t *>(pixels)[y * size + x] =
                    symbol.Contains((x + .5f) * step - 1, (y + .5f) * step - 1) ? 0xff000000u | rgb : 0u;
    }
    return bitmap.get();
}

// Use the same DPI, font and spacing for measuring and painting. The
// caller supplies the DC for drawing. For measurement it must be borrowed
// from the owner window because WM_MEASUREITEM supplies no DC.
class MenuRowDrawing {
public:
    MenuRowDrawing(HWND owner, HDC dc, bool bold)
        : m_Owner(owner), m_Dc(dc ? dc : ::GetDC(owner)), m_Borrowed(!dc), m_Dpi(MenuDpi(owner)),
          m_Saved(::SaveDC(m_Dc))
    {
        NONCLIENTMETRICSW metrics{sizeof(NONCLIENTMETRICSW)};
        if (::SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof(metrics), &metrics, 0, m_Dpi)) {
            if (bold)
                metrics.lfMenuFont.lfWeight = FW_BOLD;
            m_Font = ::CreateFontIndirectW(&metrics.lfMenuFont);
            if (m_Font)
                ::SelectObject(m_Dc, m_Font);
        }
    }

    ~MenuRowDrawing()
    {
        ::RestoreDC(m_Dc, m_Saved);
        if (m_Font)
            ::DeleteObject(m_Font);
        if (m_Borrowed)
            ::ReleaseDC(m_Owner, m_Dc);
    }

    void
    Measure(MEASUREITEMSTRUCT &item, const std::wstring &label) const
    {
        RECT extent{};
        ::DrawTextW(m_Dc, label.c_str(), -1, &extent, DT_SINGLELINE | DT_CALCRECT);
        item.itemWidth = TextOffset() + extent.right + Scale(12);
        item.itemHeight = std::max<int>(
            {::GetSystemMetricsForDpi(SM_CYMENU, m_Dpi), extent.bottom + Scale(5), Scale(20)});
    }

    void
    Paint(const DRAWITEMSTRUCT &item,
          const std::wstring &label,
          CheckKind check,
          const MenuSymbol *symbol) const
    {
        const auto &bounds = item.rcItem;
        const bool selected = (item.itemState & (ODS_SELECTED | ODS_HOTLIGHT)) != 0;
        const bool disabled = (item.itemState & (ODS_DISABLED | ODS_GRAYED)) != 0;
        HIGHCONTRASTW contrast{sizeof(HIGHCONTRASTW)};
        const bool highContrast =
            ::SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(contrast), &contrast, 0) &&
            (contrast.dwFlags & HCF_HIGHCONTRASTON);
        const auto background = ::GetSysColor(selected ? COLOR_HIGHLIGHT : COLOR_MENU);
        const auto ink = ::GetSysColor(disabled   ? COLOR_GRAYTEXT
                                       : selected ? COLOR_HIGHLIGHTTEXT
                                                  : COLOR_MENUTEXT);
        ::SetDCBrushColor(m_Dc, background);
        ::FillRect(m_Dc, &bounds, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
        const auto middle = (bounds.top + bounds.bottom) / 2;
        if (check != CheckKind::None)
            Mark(bounds.left + Scale(14), middle, check, (item.itemState & ODS_CHECKED) != 0, ink);
        if (symbol) {
            // Use the system foreground in high contrast. Otherwise retain
            // the color and silhouette defined by the portable menu legend.
            const auto rgb = highContrast || disabled
                                 ? RGB(GetBValue(ink), GetGValue(ink), GetRValue(ink))
                                 : symbol->Rgb;
            const int side = Scale(14);
            if (auto image = MenuBitmap(*symbol, side, rgb)) {
                const auto source = ::CreateCompatibleDC(m_Dc);
                const auto old = ::SelectObject(source, image);
                ::GdiAlphaBlend(m_Dc,
                                bounds.left + Scale(27),
                                middle - side / 2,
                                side,
                                side,
                                source,
                                0,
                                0,
                                side,
                                side,
                                {AC_SRC_OVER, 0, 255, AC_SRC_ALPHA});
                ::SelectObject(source, old);
                ::DeleteDC(source);
            }
        }
        RECT text = bounds;
        text.left += TextOffset();
        ::SetTextColor(m_Dc, ink);
        ::SetBkMode(m_Dc, TRANSPARENT);
        UINT flags = DT_SINGLELINE | DT_VCENTER;
        if (item.itemState & ODS_NOACCEL)
            flags |= DT_HIDEPREFIX;
        ::DrawTextW(m_Dc, label.c_str(), -1, &text, flags);
        if ((item.itemState & (ODS_FOCUS | ODS_NOFOCUSRECT)) == ODS_FOCUS)
            ::DrawFocusRect(m_Dc, &bounds);
    }

private:
    int
    Scale(int logical) const
    {
        return ::MulDiv(logical, m_Dpi, USER_DEFAULT_SCREEN_DPI);
    }
    int
    TextOffset() const
    {
        return Scale(49);
    }

    void
    Mark(int x, int y, CheckKind check, bool checked, COLORREF ink) const
    {
        const int radius = Scale(6);
        ::SelectObject(m_Dc, ::GetStockObject(DC_PEN));
        ::SetDCPenColor(m_Dc, ink);
        ::SelectObject(m_Dc, ::GetStockObject(HOLLOW_BRUSH));
        if (check == CheckKind::Radio) {
            ::Ellipse(m_Dc, x - radius, y - radius, x + radius + 1, y + radius + 1);
            if (checked) {
                ::SelectObject(m_Dc, ::GetStockObject(DC_BRUSH));
                ::SetDCBrushColor(m_Dc, ink);
                const auto dot = Scale(3);
                ::Ellipse(m_Dc, x - dot, y - dot, x + dot + 1, y + dot + 1);
            }
        } else {
            ::Rectangle(m_Dc, x - radius, y - radius, x + radius + 1, y + radius + 1);
            if (checked) {
                const auto pen = ::CreatePen(PS_SOLID, Scale(2), ink);
                const auto old = ::SelectObject(m_Dc, pen);
                ::MoveToEx(m_Dc, x - Scale(4), y, nullptr);
                ::LineTo(m_Dc, x - Scale(1), y + Scale(3));
                ::LineTo(m_Dc, x + Scale(4), y - Scale(4));
                ::SelectObject(m_Dc, old);
                ::DeleteObject(pen);
            }
        }
    }

    HWND m_Owner;
    HDC m_Dc;
    bool m_Borrowed;
    UINT m_Dpi;
    int m_Saved;
    HFONT m_Font{};
};
} // namespace

HBITMAP
DynamicPopupMenu::SymbolBitmap(const MenuSymbol &symbol)
{
    return MenuBitmap(
        symbol, ::MulDiv(14, MenuDpi(::GetActiveWindow()), USER_DEFAULT_SCREEN_DPI), symbol.Rgb);
}

std::optional<LRESULT>
DynamicPopupMenu::HandleMessage(HWND owner, UINT message, WPARAM wParam, LPARAM lParam) const
{
    const auto lookup = [&](ULONG_PTR index, UINT id) -> const Row * {
        if (!index || index > m_Rows.size() || m_Rows[index - 1].Id != id)
            return nullptr;
        return &m_Rows[index - 1];
    };
    if (message == WM_MEASUREITEM) {
        auto &item = *reinterpret_cast<MEASUREITEMSTRUCT *>(lParam);
        if (item.CtlType == ODT_MENU) {
            if (const auto *row = lookup(item.itemData, item.itemID)) {
                MenuRowDrawing(owner, nullptr, false).Measure(item, row->Label);
                return TRUE;
            }
        }
    } else if (message == WM_DRAWITEM) {
        const auto &item = *reinterpret_cast<const DRAWITEMSTRUCT *>(lParam);
        if (item.CtlType == ODT_MENU) {
            if (const auto *row = lookup(item.itemData, item.itemID)) {
                MenuRowDrawing(owner, item.hDC, (item.itemState & ODS_DEFAULT) != 0)
                    .Paint(item, row->Label, row->Check, row->Symbol);
                return TRUE;
            }
        }
    } else if (message == WM_MENUCHAR) {
        // Windows handles arrows, Enter and the native rows. It delegates
        // mnemonic lookup on owner-drawn items to the owning window.
        const auto menu = reinterpret_cast<HMENU>(lParam);
        const auto key = static_cast<wchar_t>(LOWORD(wParam));
        const auto count = GetMenuItemCountSafe(menu);
        for (UINT pos = 0; pos < count; ++pos) {
            MENUITEMINFOW item{sizeof(MENUITEMINFOW)};
            item.fMask = MIIM_FTYPE | MIIM_STATE | MIIM_DATA | MIIM_ID;
            if (!::GetMenuItemInfoW(menu, pos, TRUE, &item) || !(item.fType & MFT_OWNERDRAW) ||
                (item.fState & MFS_DISABLED))
                continue;
            const auto *row = lookup(item.dwItemData, item.wID);
            if (!row)
                continue;
            const auto &label = row->Label;
            for (size_t i = 0; i + 1 < label.size(); ++i) {
                if (label[i] != L'&')
                    continue;
                ++i;
                if (label[i] != L'&' &&
                    ::CompareStringOrdinal(&label[i], 1, &key, 1, TRUE) == CSTR_EQUAL)
                    return MAKELRESULT(pos, MNC_EXECUTE);
            }
        }
    }
    return std::nullopt;
}

UINT
DynamicPopupMenu::GetMenuItemCountSafe(HMENU menu) noexcept
{
    const int c = ::GetMenuItemCount(menu);
    return (c < 0) ? 0u : static_cast<UINT>(c);
}

UINT
DynamicPopupMenu::GetEnabledState(const Node &n, const IMenuState &state) noexcept
{
    // Convert Rule evaluation into MFS state.
    const bool enabled =
        state.IsEnabled(n.enableRule) && (n.kind != Kind::Item || state.CommandEnabled(n.id));
    return enabled ? MFS_ENABLED : MFS_DISABLED;
}

void
DynamicPopupMenu::BuildPopupLabel(const Node &n,
                                  const IMenuState &state,
                                  /*out*/ wchar_t *buf,
                                  size_t bufCount)
{
    if (!buf || bufCount == 0) {
        return;
    }

    // Default: just the base label.
    buf[0] = L'\0';

    // Copy base label.
    const size_t baseLen = n.text.size();
    const size_t baseCopy = (baseLen < (bufCount - 1)) ? baseLen : (bufCount - 1);
    if (baseCopy > 0) {
        wmemcpy(buf, n.text.data(), baseCopy);
        buf[baseCopy] = L'\0';
    }

    // Optional adornment: "Label (Selection)"
    if (n.adornGroup == RadioGroup::None) {
        return;
    }

    const UINT adornId = state.GetPopupAdornmentCommandId(n.adornGroup);
    const UINT selId = (adornId != 0) ? adornId : state.GetRadioSelection(n.adornGroup);
    if (selId == 0) {
        return;
    }

    const auto selLabel = state.GetCommandLabel(selId);
    if (selLabel.empty()) {
        return; // no label available => no adornment
    }

    // Append " (" + selLabel + ")"
    size_t cur = wcslen(buf);
    auto append = [&](const wchar_t *s) {
        if (!s)
            return;
        const size_t sl = wcslen(s);
        const size_t rem = (cur < bufCount) ? (bufCount - 1 - cur) : 0;
        const size_t cp = (sl < rem) ? sl : rem;
        if (cp > 0) {
            wmemcpy(buf + cur, s, cp);
            cur += cp;
            buf[cur] = L'\0';
        }
    };
    auto appendView = [&](std::wstring_view v) {
        const size_t rem = (cur < bufCount) ? (bufCount - 1 - cur) : 0;
        const size_t cp = (v.size() < rem) ? v.size() : rem;
        if (cp > 0) {
            wmemcpy(buf + cur, v.data(), cp);
            cur += cp;
            buf[cur] = L'\0';
        }
    };

    append(L" (");
    appendView(selLabel);
    append(L")");
}

bool
DynamicPopupMenu::InsertSeparatorAtEnd(HMENU menu)
{
    MENUITEMINFOW mii{};
    mii.cbSize = sizeof(mii);
    mii.fMask = MIIM_FTYPE;
    mii.fType = MFT_SEPARATOR;

    const UINT pos = GetMenuItemCountSafe(menu);
    return ::InsertMenuItemW(menu, pos, TRUE /*by position*/, &mii) != FALSE;
}

bool
DynamicPopupMenu::InsertItemAtEnd(HMENU menu, const Node &node, const IMenuState &state, bool drawRows)
{
    MENUITEMINFOW item{};
    item.cbSize = sizeof(item);
    item.fMask = MIIM_FTYPE | MIIM_STRING | MIIM_ID | MIIM_STATE;
    item.fType = node.checkKind == CheckKind::Radio ? MFT_RADIOCHECK : MFT_STRING;
    item.wID = node.id;
    item.fState = GetEnabledState(node, state);
    if (IsMenuItemChecked(node, state))
        item.fState |= MFS_CHECKED;
    if (node.isDefault)
        item.fState |= MFS_DEFAULT;

    auto text = state.GetCommandLabel(node.id);
    if (text.empty())
        text.assign(node.text);
    // Keep the real label, ID and check state available to Win32 and
    // accessibility clients even when the app paints the row.
    item.dwTypeData = text.data();
    item.cch = static_cast<UINT>(text.size());
    const auto *symbol = SymbolFor(node, state);
    if (drawRows) {
        m_Rows.push_back({node.id, text, node.checkKind, symbol});
        item.fType |= MFT_OWNERDRAW;
        item.fMask |= MIIM_DATA;
        item.dwItemData = m_Rows.size();
    } else {
        if (node.ownerDraw)
            item.fType |= MFT_OWNERDRAW;
        if (node.itemData) {
            item.fMask |= MIIM_DATA;
            item.dwItemData = node.itemData;
        }
        if (node.hbmpItem || symbol) {
            item.fMask |= MIIM_BITMAP;
            item.hbmpItem = node.hbmpItem ? static_cast<HBITMAP>(node.hbmpItem) : SymbolBitmap(*symbol);
        }
    }
    return ::InsertMenuItemW(menu, GetMenuItemCountSafe(menu), TRUE, &item) != FALSE;
}

bool
DynamicPopupMenu::InsertPopupAtEnd(HMENU menu, const Node &n, HMENU popup, const IMenuState &state)
{
    MENUITEMINFOW mii{};
    mii.cbSize = sizeof(mii);

    mii.fMask = MIIM_FTYPE | MIIM_STRING | MIIM_SUBMENU | MIIM_STATE;

    // Optional extras
    if (n.hbmpItem != nullptr) {
        mii.fMask |= MIIM_BITMAP;
        mii.hbmpItem = static_cast<HBITMAP>(n.hbmpItem);
    }
    if (n.itemData != 0) {
        mii.fMask |= MIIM_DATA;
        mii.dwItemData = n.itemData;
    }

    mii.fType = MFT_STRING;
    if (n.ownerDraw) {
        mii.fType |= MFT_OWNERDRAW;
    }

    UINT stateFlags = GetEnabledState(n, state);
    if (n.isDefault) {
        stateFlags |= MFS_DEFAULT;
    }
    mii.fState = stateFlags;

    mii.hSubMenu = popup;

    // If adornment is requested, build a temporary label.
    wchar_t labelBuf[256];
    if (n.adornGroup != RadioGroup::None) {
        BuildPopupLabel(n, state, labelBuf, sizeof(labelBuf) / sizeof(labelBuf[0]));
        mii.dwTypeData = labelBuf;
        mii.cch = static_cast<UINT>(wcslen(labelBuf));
    } else {
        mii.dwTypeData = const_cast<wchar_t *>(n.text.data());
        mii.cch = static_cast<UINT>(n.text.size());
    }

    const UINT pos = GetMenuItemCountSafe(menu);
    return ::InsertMenuItemW(menu, pos, TRUE /*by position*/, &mii) != FALSE;
}

bool
DynamicPopupMenu::InsertNodeAtEnd(HMENU menu, const Node &node, const IMenuState &state, bool drawRows)
{
    switch (node.kind) {
        case Kind::Separator:
            return InsertSeparatorAtEnd(menu);
        case Kind::Item:
            return InsertItemAtEnd(menu, node, state, drawRows);
        case Kind::Popup: {
            const auto sub = ::CreatePopupMenu();
            if (!sub)
                return false;
            if (!InsertPopupAtEnd(menu, node, sub, state)) {
                ::DestroyMenu(sub);
                return false;
            }
            // Once attached, the parent alone owns the submenu, including
            // when a later insertion fails and the entire menu is discarded.
            return BuildMenuTree(sub, node.kids, state);
        }
    }
    return false;
}

bool
DynamicPopupMenu::BuildMenuTree(HMENU parent, std::span<const Node> nodes, const IMenuState &state)
{
    // Some Windows themes share the bitmap and selection gutter. Give
    // every leaf in an affected popup the same two independent slots.
    // Keep separators, submenu arrows and ordinary popups fully native.
    const bool drawRows =
        std::ranges::any_of(nodes, [](const Node &node) { return node.checkKind != CheckKind::None; });
    for (const auto &node : nodes)
        if (!InsertNodeAtEnd(parent, node, state, drawRows))
            return false;
    return true;
}

DynamicPopupMenu
DynamicPopupMenu::Create(const IMenuState &state)
{
#include "MenuTreeDef.h"
    DynamicPopupMenu popup;
    popup.m_Popup.reset(::CreatePopupMenu());
    if (!popup.m_Popup || !popup.BuildMenuTree(popup.GetPopup(), menu, state))
        return {};
    return popup;
}

} // namespace FractalShark::Win32
