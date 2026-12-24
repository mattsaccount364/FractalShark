#include "stdafx.h"
#include "ConsoleWindow.h"

#include <iostream>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace FractalShark::Win32 {

void
AttachBackgroundConsole(bool initiallyVisible)
{
    SetThreadDescription(GetCurrentThread(), L"Background Console Thread");

    // AllocConsoleWithOptions (Win11 24H2+) lets us create the console window
    // hidden from the start, avoiding the visible flash.  On older Windows
    // the function does not exist, so load it dynamically and fall back to
    // plain AllocConsole + immediate ShowWindow(SW_HIDE).
    using AllocConsoleWithOptionsFn = HRESULT(WINAPI *)(PALLOC_CONSOLE_OPTIONS, PALLOC_CONSOLE_RESULT);

    bool consoleAllocated = false;

    auto pfn = reinterpret_cast<AllocConsoleWithOptionsFn>(
        ::GetProcAddress(::GetModuleHandleW(L"kernel32.dll"), "AllocConsoleWithOptions"));

    if (pfn) {
        ALLOC_CONSOLE_OPTIONS opts{};
        opts.mode = ALLOC_CONSOLE_MODE_NEW_WINDOW;
        opts.useShowWindow = TRUE;
        opts.showWindow = SW_HIDE;

        ALLOC_CONSOLE_RESULT result = ALLOC_CONSOLE_RESULT_NO_CONSOLE;
        HRESULT hr = pfn(&opts, &result);
        consoleAllocated = SUCCEEDED(hr) && (result == ALLOC_CONSOLE_RESULT_NEW_CONSOLE);
    }

    if (!consoleAllocated) {
        if (!::AllocConsole())
            return;
    }

    HWND hConsole = ::GetConsoleWindow();
    if (!hConsole)
        return;

    // Redundant for the WithOptions path, but harmless (and needed for fallback).
    ::ShowWindow(hConsole, SW_HIDE);

    // Redirect stdio
    FILE *fp;
    freopen_s(&fp, "CONOUT$", "w", stdout);
    freopen_s(&fp, "CONOUT$", "w", stderr);
    freopen_s(&fp, "CONIN$", "r", stdin);
    std::ios::sync_with_stdio(true);

    // Alt-Tab visible: APPWINDOW on, TOOLWINDOW off
    LONG_PTR ex = ::GetWindowLongPtrW(hConsole, GWL_EXSTYLE);
    ex |= WS_EX_APPWINDOW;
    ex &= ~WS_EX_TOOLWINDOW;
    ::SetWindowLongPtrW(hConsole, GWL_EXSTYLE, ex);

    // Apply the style change
    ::SetWindowPos(hConsole,
                   nullptr,
                   0,
                   0,
                   0,
                   0,
                   SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER | SWP_FRAMECHANGED);

    if (initiallyVisible) {
        // Force it behind everything (your prior behavior)
        ::SetWindowPos(hConsole, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);

        // Show without activation
        ::ShowWindow(hConsole, SW_SHOWNOACTIVATE);
    }
}

} // namespace FractalShark::Win32
