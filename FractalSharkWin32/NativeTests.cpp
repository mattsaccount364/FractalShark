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

TEST(MenuState_WindowsNativeRadioIndicators)
{
#include "MenuTreeDef.h"
    Fractal fractal{32, 32, nullptr, false, UINT64_MAX, true, GpuMode::Disabled};
    fractal.GetLAParameters().SetGrouping(LAParameters::Grouping::Compact);
    fractal.GetLAParameters().SetStorage(LAParameters::Storage::Deduplicated);
    const MenuState state{fractal};
    const auto root = Win32::DynamicPopupMenu::Create(state);
    ASSERT_TRUE(root.get());
    // Check the actual HMENU. A correct model alone would miss the themed
    // checkmark disappearing behind an action bitmap.
    size_t checked = 0;
    bool sawRestart = false;
    const auto visit = [&](const auto &self, HMENU popup, std::span<const Node> nodes) -> void {
        ASSERT_TRUE(popup);
        ASSERT_EQ(::GetMenuItemCount(popup), static_cast<int>(nodes.size()));
        for (UINT i = 0; i < nodes.size(); ++i) {
            const auto &node = nodes[i];
            if (node.kind == Kind::Popup)
                self(self, ::GetSubMenu(popup, i), node.kids);
            if (node.checkKind == CheckKind::None)
                continue;
            MENUITEMINFOW item{};
            item.cbSize = sizeof(item);
            wchar_t text[256]{};
            item.dwTypeData = text;
            item.cch = static_cast<UINT>(std::size(text));
            item.fMask = MIIM_BITMAP | MIIM_ID | MIIM_STATE | MIIM_FTYPE | MIIM_STRING;
            ASSERT_TRUE(::GetMenuItemInfoW(popup, i, TRUE, &item));
            ASSERT_EQ(item.wID, node.id);
            const bool selected = IsMenuItemChecked(node, state);
            ASSERT_TRUE(((item.fState & MFS_CHECKED) != 0) == selected);
            if (SymbolFor(node, state))
                ASSERT_TRUE(item.hbmpItem != nullptr);
            if (node.checkKind == CheckKind::Radio) {
                ASSERT_TRUE((item.fType & MFT_RADIOCHECK) != 0);
                ASSERT_TRUE(text[0] == (selected ? L'\u25cf' : L'\u25cb'));
                checked += selected;
            } else {
                ASSERT_TRUE((item.fType & MFT_RADIOCHECK) == 0);
                MENUINFO info{};
                info.cbSize = sizeof(info);
                info.fMask = MIM_STYLE;
                ASSERT_TRUE(::GetMenuInfo(popup, &info));
                if (info.dwStyle & MNS_NOCHECK)
                    ASSERT_TRUE(text[0] == (selected ? L'\u2611' : L'\u2610'));
                if (node.id == static_cast<uint32_t>(FractalCommand::FailOnAdaptiveRestart)) {
                    ASSERT_TRUE(selected && text[0] == L'\u2611');
                    sawRestart = true;
                }
            }
        }
    };
    visit(visit, Win32::DynamicPopupMenu::GetPopup(root.get()), menu);
    ASSERT_EQ(checked, size_t{15});
    ASSERT_TRUE(sawRestart);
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
