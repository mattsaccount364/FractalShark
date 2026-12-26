#include "stdafx.h"

#include "About.h"
#include "Environment.h"
#include "Exceptions.h"
#include "Fractal.h"
#include "MainWindow.h"
#include "WPngImage/WPngImage.hh"
#include "WindowDpi.h"
#include "resource.h"

#include <shellapi.h>

namespace FractalShark::Win32 {
namespace {

// The owner's modal loop keeps the data and decoded pixels alive through WM_DESTROY.
struct DialogData {
    AboutInfo Info;
    std::wstring Title = Platform::Utf8ToWide(Info.Title);
    WPngImage Art;
};

void
LoadArt(HINSTANCE instance, WPngImage &art)
{
    const auto resource = FindResourceW(instance, MAKEINTRESOURCEW(IDB_PNG_SPLASH1), L"PNG");
    if (!resource)
        return;
    const auto bytes = LockResource(LoadResource(instance, resource));
    if (!bytes ||
        art.loadImageFromRAM(bytes, SizeofResource(instance, resource), WPngImage::kPixelFormat_RGBA8) !=
            WPngImage::kIOStatus_Ok)
        return;

    // A top-down BI_RGB bitmap expects blue before red. Keep the converted pixels for repaints.
    static_assert(sizeof(WPngImage::Pixel8) == 4);
    auto pixels = art.getRawPixelData8();
    for (int i = 0; pixels && i < art.width() * art.height(); ++i)
        std::swap(pixels[i].r, pixels[i].b);
}

void
PaintBrand(HWND dialog, const DRAWITEMSTRUCT &item, const DialogData &data)
{
    RECT bounds = item.rcItem;
    const auto dc = item.hDC;
    FillRect(dc, &bounds, GetSysColorBrush(COLOR_3DFACE));
    if (item.CtlID == IDC_ABOUT_TITLE) {
        // Recreate from the current dialog font so the title follows per-monitor DPI changes.
        LOGFONTW font{};
        GetObjectW(reinterpret_cast<HFONT>(SendMessageW(dialog, WM_GETFONT, 0, 0)), sizeof(font), &font);
        font.lfHeight = -ScaleWindowUiPixels(dialog, 23);
        font.lfWeight = FW_SEMIBOLD;
        const auto titleFont = CreateFontIndirectW(&font);
        const auto previous = SelectObject(dc, titleFont);
        const auto oldMode = SetBkMode(dc, TRANSPARENT);
        const auto oldColor = SetTextColor(dc, GetSysColor(COLOR_BTNTEXT));
        DrawTextW(dc, data.Title.c_str(), -1, &bounds, DT_VCENTER | DT_SINGLELINE);
        SetTextColor(dc, oldColor);
        SetBkMode(dc, oldMode);
        SelectObject(dc, previous);
        DeleteObject(titleFont);
        return;
    }

    const auto &art = data.Art;
    if (!art.getRawPixelData8())
        return;
    BITMAPINFO bitmap{};
    bitmap.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bitmap.bmiHeader.biWidth = art.width();
    bitmap.bmiHeader.biHeight = -art.height();
    bitmap.bmiHeader.biPlanes = 1;
    bitmap.bmiHeader.biBitCount = 32;
    const auto side = std::min(bounds.right - bounds.left, bounds.bottom - bounds.top);
    const auto previous = SetStretchBltMode(dc, HALFTONE);
    SetBrushOrgEx(dc, 0, 0, nullptr);
    StretchDIBits(dc,
                  bounds.left,
                  bounds.top,
                  side,
                  side,
                  0,
                  0,
                  art.width(),
                  art.height(),
                  art.getRawPixelData8(),
                  &bitmap,
                  DIB_RGB_COLORS,
                  SRCCOPY);
    SetStretchBltMode(dc, previous);
}

INT_PTR CALLBACK
AboutProc(HWND dialog, UINT message, WPARAM wParam, LPARAM lParam)
{
    if (message == WM_INITDIALOG)
        SetWindowLongPtrW(dialog, DWLP_USER, lParam);
    const auto data = reinterpret_cast<DialogData *>(GetWindowLongPtrW(dialog, DWLP_USER));
    if (!data)
        return FALSE;

    switch (message) {
        case WM_INITDIALOG: {
            SetDlgItemTextW(
                dialog, IDC_ABOUT_DESCRIPTION, Platform::Utf8ToWide(AboutInfo::Description).c_str());
            SetDlgItemTextW(dialog, IDC_ABOUT_CREDIT, Platform::Utf8ToWide(AboutInfo::Credit).c_str());
            SetDlgItemTextW(
                dialog, IDC_ABOUT_THANKS, Platform::Utf8ToWide(AboutInfo::Acknowledgments).c_str());
            // Native multiline edit controls require CRLF line breaks.
            std::wstring details;
            for (const auto ch : Platform::Utf8ToWide(data->Info.Diagnostics)) {
                if (ch == L'\n')
                    details += L'\r';
                details += ch;
            }
            SetDlgItemTextW(dialog, IDC_ABOUT_DETAILS, details.c_str());
            SetFocus(GetDlgItem(dialog, IDOK));
            return FALSE;
        }
        case WM_DRAWITEM:
            PaintBrand(dialog, *reinterpret_cast<const DRAWITEMSTRUCT *>(lParam), *data);
            return TRUE;
        case WM_CLOSE:
            EndDialog(dialog, IDCANCEL);
            return TRUE;
        case WM_COMMAND:
            switch (LOWORD(wParam)) {
                case IDOK:
                case IDCANCEL:
                    EndDialog(dialog, LOWORD(wParam));
                    return TRUE;
                case IDC_ABOUT_COPY:
                    SetDlgItemTextW(dialog,
                                    IDC_ABOUT_STATUS,
                                    Platform::SetClipboardText(data->Info.ClipboardText())
                                        ? L"Diagnostics copied"
                                        : L"Clipboard unavailable");
                    return TRUE;
                case IDC_ABOUT_PROJECT:
                case IDC_ABOUT_ISSUES: {
                    const auto url =
                        LOWORD(wParam) == IDC_ABOUT_PROJECT ? AboutInfo::Project : AboutInfo::Issues;
                    const auto result = ShellExecuteW(dialog,
                                                      L"open",
                                                      Platform::Utf8ToWide(url).c_str(),
                                                      nullptr,
                                                      nullptr,
                                                      SW_SHOWNORMAL);
                    // ShellExecute signals success with a value greater than 32.
                    if (reinterpret_cast<INT_PTR>(result) <= 32)
                        SetDlgItemTextW(dialog, IDC_ABOUT_STATUS, L"Cannot open browser");
                    return TRUE;
                }
            }
    }
    return FALSE;
}

} // namespace

void
MainWindow::OnAbout()
{
    DialogData data{GetFractal().GetAboutInfo()};
    LoadArt(hInst, data.Art);
    if (DialogBoxParamW(hInst,
                        MAKEINTRESOURCEW(IDD_DIALOG_ABOUT),
                        hWnd,
                        AboutProc,
                        reinterpret_cast<LPARAM>(&data)) == -1)
        throw FractalSharkSeriousException("Unable to open About FractalShark");
}
} // namespace FractalShark::Win32
