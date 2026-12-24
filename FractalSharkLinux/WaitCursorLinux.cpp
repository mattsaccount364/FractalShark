#include "DesktopIntegration.h"
#include "WaitCursor.h"

#include <X11/Xlib.h>
#include <X11/cursorfont.h>

#include <mutex>

namespace FractalShark::Linux {

namespace {

struct LinuxCursorTarget {
    Display *DisplayHandle = nullptr;
    Window WindowHandle = 0;
    Cursor NormalCursor = 0;
    Cursor WaitCursor = 0;
};

std::mutex g_LinuxCursorMutex;
LinuxCursorTarget g_LinuxCursorTarget;

void
ReleaseLinuxCursorTargetLocked() noexcept
{
    if (Linux::g_LinuxCursorTarget.DisplayHandle && Linux::g_LinuxCursorTarget.WaitCursor) {
        XFreeCursor(Linux::g_LinuxCursorTarget.DisplayHandle, Linux::g_LinuxCursorTarget.WaitCursor);
    }
    Linux::g_LinuxCursorTarget = {};
}

} // namespace

} // namespace FractalShark::Linux

namespace FractalShark::Platform {
WaitCursor::WaitCursor() : m_CursorSet{false}
{
    std::lock_guard lock{Linux::g_LinuxCursorMutex};
    if (!Linux::g_LinuxCursorTarget.DisplayHandle || !Linux::g_LinuxCursorTarget.WindowHandle ||
        !Linux::g_LinuxCursorTarget.WaitCursor) {
        return;
    }

    XDefineCursor(Linux::g_LinuxCursorTarget.DisplayHandle,
                  Linux::g_LinuxCursorTarget.WindowHandle,
                  Linux::g_LinuxCursorTarget.WaitCursor);
    XFlush(Linux::g_LinuxCursorTarget.DisplayHandle);
    m_CursorSet = true;
}

WaitCursor::~WaitCursor() noexcept { ResetCursor(); }

void
WaitCursor::ResetCursor() noexcept
{
    std::lock_guard lock{Linux::g_LinuxCursorMutex};
    if (!m_CursorSet || !Linux::g_LinuxCursorTarget.DisplayHandle ||
        !Linux::g_LinuxCursorTarget.WindowHandle) {
        return;
    }

    if (Linux::g_LinuxCursorTarget.NormalCursor) {
        XDefineCursor(Linux::g_LinuxCursorTarget.DisplayHandle,
                      Linux::g_LinuxCursorTarget.WindowHandle,
                      Linux::g_LinuxCursorTarget.NormalCursor);
    } else {
        XUndefineCursor(Linux::g_LinuxCursorTarget.DisplayHandle,
                        Linux::g_LinuxCursorTarget.WindowHandle);
    }
    XFlush(Linux::g_LinuxCursorTarget.DisplayHandle);
    m_CursorSet = false;
}

} // namespace FractalShark::Platform

namespace FractalShark::Linux {
void
RegisterCursorTarget(void *display, std::uintptr_t window, std::uintptr_t normalCursor)
{
    auto *xDisplay = static_cast<Display *>(display);
    std::lock_guard lock{Linux::g_LinuxCursorMutex};

    ReleaseLinuxCursorTargetLocked();
    if (!xDisplay || window == 0) {
        return;
    }

    Linux::g_LinuxCursorTarget.DisplayHandle = xDisplay;
    Linux::g_LinuxCursorTarget.WindowHandle = static_cast<Window>(window);
    Linux::g_LinuxCursorTarget.NormalCursor = static_cast<Cursor>(normalCursor);
    Linux::g_LinuxCursorTarget.WaitCursor = XCreateFontCursor(xDisplay, XC_watch);
}

void
UnregisterCursorTarget()
{
    std::lock_guard lock{Linux::g_LinuxCursorMutex};
    ReleaseLinuxCursorTargetLocked();
}

} // namespace FractalShark::Linux
