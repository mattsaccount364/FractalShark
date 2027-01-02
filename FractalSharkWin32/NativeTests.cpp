#include "DynamicPopupMenu.h"
#include "Environment.h"
#include "Fractal.h"
#include "FractalSharkTest/NativeTestSupport.h"
#include "FractalSharkTest/TestFramework.h"
#include "MenuState.h"
#include "UniqueHMenu.h"
#include "Vectors.h"
#include <cstdlib>
#include <malloc.h>
#include <utility>

namespace FractalShark::Tests {
void
CheckTemporaryBacking(const std::wstring &path)
{
    ASSERT_TRUE(FractalShark::Platform::FileSizeBytes(path.c_str()).has_value());
}
void
CheckHeapBacking(const HeapBackingDiagnostics &diag)
{
    ASSERT_TRUE(FractalShark::Platform::FileSizeBytes(diag.Filename).has_value());
}

namespace {

// Exercise the same Win32 messages sent by TrackPopupMenu, including the
// selected row. A check state or a non-null bitmap alone cannot detect an
// icon hidden by the native menu theme.
void
CheckSelectionDrawing(const Win32::DynamicPopupMenu &popup,
                      const MENUITEMINFOW &item,
                      const MenuSymbol *symbol)
{
    MEASUREITEMSTRUCT measure{};
    measure.CtlType = ODT_MENU;
    measure.itemID = item.wID;
    measure.itemData = item.dwItemData;
    ASSERT_TRUE(popup.HandleMessage(nullptr, WM_MEASUREITEM, 0, reinterpret_cast<LPARAM>(&measure)));
    const int width = static_cast<int>(measure.itemWidth);
    const int height = static_cast<int>(measure.itemHeight);
    ASSERT_TRUE(width > 50 && height >= 14);

    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    void *pixels = nullptr;
    const auto image = ::CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
    const auto dc = ::CreateCompatibleDC(nullptr);
    const auto old = ::SelectObject(dc, image);
    DRAWITEMSTRUCT draw{};
    draw.CtlType = ODT_MENU;
    draw.itemID = item.wID;
    draw.itemData = item.dwItemData;
    draw.hDC = dc;
    draw.rcItem = {0, 0, width, height};
    const auto paint = [&](UINT state) {
        draw.itemState = state;
        const auto painted =
            popup.HandleMessage(nullptr, WM_DRAWITEM, 0, reinterpret_cast<LPARAM>(&draw));
        ::GdiFlush();
        return painted.has_value();
    };
    // A null owner uses 96 DPI. Inspect only the two gutters, ignoring
    // system font rasterization, anti-aliasing and the label's locale.
    const auto *words = static_cast<const uint32_t *>(pixels);
    const auto pixel = [&](int x, int y) { return words[y * width + x] & 0x00ffffffu; };
    const bool unselected = paint(0);
    const auto empty = pixel(14, height / 2);
    const bool selected = paint(ODS_CHECKED);
    bool mark = false;
    bool icon = false;
    HIGHCONTRASTW contrast{sizeof(HIGHCONTRASTW)};
    ::SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(contrast), &contrast, 0);
    for (int y = 0; y < height; ++y) {
        if (std::abs(y - height / 2) <= 2 && pixel(14, y) != empty)
            mark = true;
        for (int x = 27; x < 41; ++x) {
            if (symbol && pixel(x, y) != empty &&
                ((contrast.dwFlags & HCF_HIGHCONTRASTON) || pixel(x, y) == symbol->Rgb))
                icon = true;
        }
    }
    ::SelectObject(dc, old);
    ::DeleteDC(dc);
    ::DeleteObject(image);
    ASSERT_TRUE(unselected && selected && mark);
    ASSERT_TRUE(!symbol || icon);
}

} // namespace

TEST(MenuState_WindowsNativeRadioIndicators)
{
#include "MenuTreeDef.h"
    Fractal fractal{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    fractal.GetLAParameters().SetGrouping(LAParameters::Grouping::Compact);
    fractal.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);
    const MenuState state{fractal};
    const auto root = Win32::DynamicPopupMenu::Create(state);
    ASSERT_TRUE(root.GetPopup());
    // Check the actual HMENU. A correct model alone would miss the themed
    // checkmark disappearing behind an action bitmap.
    size_t checked = 0;
    bool sawRestart = false;
    bool sawMnemonic = false;
    const auto visit = [&](const auto &self, HMENU popup, std::span<const Node> nodes) -> void {
        ASSERT_TRUE(popup);
        ASSERT_EQ(::GetMenuItemCount(popup), static_cast<int>(nodes.size()));
        for (UINT i = 0; i < nodes.size(); ++i) {
            const auto &node = nodes[i];
            if (node.kind == Kind::Popup)
                self(self, ::GetSubMenu(popup, i), node.kids);
            if (node.id == static_cast<uint32_t>(FractalCommand::ResetIterations)) {
                const auto result = root.HandleMessage(
                    nullptr, WM_MENUCHAR, MAKEWPARAM(L'F', MF_POPUP), reinterpret_cast<LPARAM>(popup));
                ASSERT_TRUE(result && HIWORD(*result) == MNC_EXECUTE && LOWORD(*result) == i);
                sawMnemonic = true;
            }
            if (node.checkKind == CheckKind::None)
                continue;
            MENUITEMINFOW item{};
            item.cbSize = sizeof(item);
            wchar_t text[256]{};
            item.dwTypeData = text;
            item.cch = static_cast<UINT>(std::size(text));
            item.fMask = MIIM_DATA | MIIM_ID | MIIM_STATE | MIIM_FTYPE | MIIM_STRING;
            ASSERT_TRUE(::GetMenuItemInfoW(popup, i, TRUE, &item));
            ASSERT_EQ(item.wID, node.id);
            const bool selected = IsMenuItemChecked(node, state);
            ASSERT_TRUE(((item.fState & MFS_CHECKED) != 0) == selected);
            ASSERT_TRUE((item.fType & MFT_OWNERDRAW) != 0 && item.dwItemData);
            auto label = state.GetCommandLabel(node.id);
            if (label.empty())
                label.assign(node.text);
            ASSERT_TRUE(label == text);
            if (node.checkKind == CheckKind::Radio) {
                ASSERT_TRUE((item.fType & MFT_RADIOCHECK) != 0);
                checked += selected;
                if (selected)
                    CheckSelectionDrawing(root, item, SymbolFor(node, state));
            } else {
                ASSERT_TRUE((item.fType & MFT_RADIOCHECK) == 0);
                if (node.id == static_cast<uint32_t>(FractalCommand::FailOnHierarchicalRestart)) {
                    ASSERT_TRUE(selected);
                    CheckSelectionDrawing(root, item, SymbolFor(node, state));
                    sawRestart = true;
                }
            }
        }
    };
    visit(visit, root.GetPopup(), menu);
    ASSERT_EQ(checked, size_t{17});
    ASSERT_TRUE(sawRestart && sawMnemonic);
}

TEST(HeapWindowsAlignedAllocCompatibility)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t Size = 524336;

    void *ptr = _aligned_malloc(Size, Alignment);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, Alignment));
    HeapTestAssertHeapOwned(ptr);
    ASSERT_TRUE(_aligned_msize(ptr, Alignment, 0) >= Size);
    HeapTestFillBytes(ptr, Size, 0x81);
    HeapTestAssertBytes(ptr, Size, 0x81);
    _aligned_free(ptr);
}
} // namespace FractalShark::Tests
