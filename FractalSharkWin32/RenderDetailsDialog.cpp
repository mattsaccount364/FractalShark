#include "stdafx.h"

#include "Environment.h"
#include "Exceptions.h"
#include "MainWindow.h"
#include "RenderDetails.h"
#include "WindowDpi.h"
#include "resource.h"

#include <algorithm>
#include <utility>

namespace FractalShark::Win32 {
namespace {

// The modal dialog borrows this stack object for the entire message loop.
// Keeping a third, single-column edit preserves each pane's selection and
// scroll position across resizes. Only Copy All uses the long coordinates.
struct DetailsDialog {
    RenderDetailsReport &Report;
    std::wstring Title;
    HFONT TextFont{};
    int ColumnWidth{};

    ~DetailsDialog()
    {
        if (TextFont)
            ::DeleteObject(TextFont);
    }

    void
    SetTextFont(HWND dialog)
    {
        // A fixed pitch aligns the per-level tables. Measure an actual
        // glyph rather than assuming that the requested font is installed.
        LOGFONTW font{};
        font.lfHeight = -ScaleWindowUiPixels(dialog, 13);
        font.lfPitchAndFamily = FIXED_PITCH | FF_MODERN;
        wcscpy_s(font.lfFaceName, L"Consolas");
        const auto replacement = ::CreateFontIndirectW(&font);
        if (replacement) {
            for (const auto id : {IDC_DETAILS_RENDERING, IDC_DETAILS_REFERENCE, IDC_DETAILS_ALL})
                ::SendDlgItemMessageW(
                    dialog, id, WM_SETFONT, reinterpret_cast<WPARAM>(replacement), TRUE);
            if (TextFont)
                ::DeleteObject(TextFont);
            TextFont = replacement;
        }
        constexpr int minimumColumns = 53;
        const auto dc = ::GetDC(dialog);
        const auto previous = TextFont ? ::SelectObject(dc, TextFont) : nullptr;
        TEXTMETRICW metrics{};
        ::GetTextMetricsW(dc, &metrics);
        if (previous)
            ::SelectObject(dc, previous);
        ::ReleaseDC(dialog, dc);
        ColumnWidth = minimumColumns * metrics.tmAveCharWidth + ScaleWindowUiPixels(dialog, 32);
    }

    void
    Layout(HWND dialog) const
    {
        RECT client{};
        ::GetClientRect(dialog, &client);
        const auto scale = [dialog](int value) { return ScaleWindowUiPixels(dialog, value); };
        const int margin = scale(14);
        const int gap = scale(10);
        const int buttonWidth = scale(96);
        const int buttonHeight = scale(30);
        const int header = scale(24);
        const int width = client.right - 2 * margin;
        const int column = (width - gap) / 2;
        const bool split = !Report.Rendering.empty() && column >= ColumnWidth;
        const bool stackStatus = width < scale(574) && !Report.CopyStatus.empty();
        const int buttons = client.bottom - margin - buttonHeight;
        const int status = stackStatus ? buttons - header : buttons + scale(5);
        const int bottom = (stackStatus ? status : buttons) - gap;
        const int close = client.right - margin - buttonWidth;
        const int copy = close - gap - buttonWidth;
        const auto place = [&](int id, int x, int y, int w, int h) {
            ::MoveWindow(::GetDlgItem(dialog, id), x, y, w, h, TRUE);
        };

        if (split) {
            const int right = margin + column + gap;
            place(IDC_DETAILS_RENDERING_LABEL, margin, margin, column, header);
            place(IDC_DETAILS_REFERENCE_LABEL, right, margin, column, header);
            const int top = margin + header;
            place(IDC_DETAILS_RENDERING, margin, top, column, bottom - top);
            place(IDC_DETAILS_REFERENCE, right, top, width - column - gap, bottom - top);
        } else {
            place(IDC_DETAILS_ALL, margin, margin, width, bottom - margin);
        }
        const auto focus = ::GetFocus();
        for (const auto id : {IDC_DETAILS_RENDERING_LABEL,
                              IDC_DETAILS_REFERENCE_LABEL,
                              IDC_DETAILS_RENDERING,
                              IDC_DETAILS_REFERENCE})
            ::ShowWindow(::GetDlgItem(dialog, id), split ? SW_SHOWNA : SW_HIDE);
        ::ShowWindow(::GetDlgItem(dialog, IDC_DETAILS_ALL), split ? SW_HIDE : SW_SHOWNA);
        if (focus && ::IsChild(dialog, focus) && !::IsWindowVisible(focus))
            ::SetFocus(::GetDlgItem(dialog, IDOK));

        place(IDC_DETAILS_STATUS, margin, status, stackStatus ? width : copy - margin - gap, header);
        place(IDC_DETAILS_COPY, copy, buttons, buttonWidth, buttonHeight);
        place(IDOK, close, buttons, buttonWidth, buttonHeight);
    }

    void
    Open(HWND dialog)
    {
        ::SetWindowTextW(dialog, Title.c_str());
        ::SetDlgItemTextW(dialog, IDC_DETAILS_RENDERING, Platform::Utf8ToWide(Report.Rendering).c_str());
        ::SetDlgItemTextW(dialog, IDC_DETAILS_REFERENCE, Platform::Utf8ToWide(Report.Reference).c_str());
        ::SetDlgItemTextW(dialog, IDC_DETAILS_ALL, Platform::Utf8ToWide(Report.Body).c_str());
        ::SetDlgItemTextW(dialog, IDC_DETAILS_STATUS, Platform::Utf8ToWide(Report.CopyStatus).c_str());
        ::EnableWindow(::GetDlgItem(dialog, IDC_DETAILS_COPY), !Report.Clipboard.empty());
        SetTextFont(dialog);

        // Start on the owner's monitor, leave the desktop and taskbar
        // reachable, and avoid a report-sized window for a live counter.
        const auto owner = ::GetWindow(dialog, GW_OWNER);
        MONITORINFO monitor{sizeof(MONITORINFO)};
        ::GetMonitorInfoW(::MonitorFromWindow(owner, MONITOR_DEFAULTTONEAREST), &monitor);
        const auto &area = monitor.rcWork;
        const bool compact = Report.Rendering.empty();
        const int width = std::min<int>(ScaleWindowUiPixels(dialog, compact ? 580 : 1180),
                                        (area.right - area.left) * 95 / 100);
        const int height = std::min<int>(ScaleWindowUiPixels(dialog, compact ? 316 : 760),
                                         (area.bottom - area.top) * 92 / 100);
        RECT bounds{};
        ::GetWindowRect(owner, &bounds);
        const auto x =
            std::clamp((bounds.left + bounds.right - width) / 2, area.left, area.right - width);
        const auto y =
            std::clamp((bounds.top + bounds.bottom - height) / 2, area.top, area.bottom - height);
        ::SetWindowPos(dialog, nullptr, x, y, width, height, SWP_NOZORDER | SWP_NOACTIVATE);
        Layout(dialog);
        ::SetFocus(::GetDlgItem(dialog, IDOK));
    }
};

INT_PTR CALLBACK
RenderDetailsProc(HWND dialog, UINT message, WPARAM wParam, LPARAM lParam)
{
    if (message == WM_INITDIALOG)
        ::SetWindowLongPtrW(dialog, DWLP_USER, lParam);
    const auto data = reinterpret_cast<DetailsDialog *>(::GetWindowLongPtrW(dialog, DWLP_USER));
    if (!data)
        return FALSE;

    switch (message) {
        case WM_INITDIALOG:
            data->Open(dialog);
            return FALSE; // Open assigned the initial keyboard focus.
        case WM_GETMINMAXINFO: {
            auto &limits = *reinterpret_cast<MINMAXINFO *>(lParam);
            limits.ptMinTrackSize = {ScaleWindowUiPixels(dialog, 376), ScaleWindowUiPixels(dialog, 240)};
            return TRUE;
        }
        case WM_DPICHANGED: {
            const auto &bounds = *reinterpret_cast<const RECT *>(lParam);
            data->SetTextFont(dialog);
            ::SetWindowPos(dialog,
                           nullptr,
                           bounds.left,
                           bounds.top,
                           bounds.right - bounds.left,
                           bounds.bottom - bounds.top,
                           SWP_NOZORDER | SWP_NOACTIVATE);
            data->Layout(dialog);
            return TRUE;
        }
        case WM_SIZE:
            if (wParam != SIZE_MINIMIZED)
                data->Layout(dialog);
            return TRUE;
        case WM_CLOSE:
            ::EndDialog(dialog, IDCANCEL);
            return TRUE;
        case WM_COMMAND:
            switch (LOWORD(wParam)) {
                case IDC_DETAILS_COPY:
                    data->Report.CopyAll();
                    ::SetDlgItemTextW(dialog,
                                      IDC_DETAILS_STATUS,
                                      Platform::Utf8ToWide(data->Report.CopyStatus).c_str());
                    return TRUE;
                case IDOK:
                case IDCANCEL:
                    ::EndDialog(dialog, LOWORD(wParam));
                    return TRUE;
            }
    }
    return FALSE;
}

} // namespace

void
MainWindow::ShowRenderDetails(const char *title, RenderDetailsReport report)
{
    DetailsDialog data{report, Platform::Utf8ToWide(title)};
    if (::DialogBoxParamW(hInst,
                          MAKEINTRESOURCEW(IDD_DIALOG_RENDER_DETAILS),
                          hWnd,
                          RenderDetailsProc,
                          reinterpret_cast<LPARAM>(&data)) == -1)
        throw FractalSharkSeriousException("Unable to open render details");
}

} // namespace FractalShark::Win32
