#include "WaitCursor.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace FractalShark::Platform {

WaitCursor::WaitCursor() : m_PreviousCursor{SetCursor(LoadCursor(nullptr, IDC_WAIT))}, m_CursorSet{true}
{
}

WaitCursor::~WaitCursor() noexcept { ResetCursor(); }

void
WaitCursor::ResetCursor() noexcept
{
    if (!m_CursorSet) {
        return;
    }

    SetCursor(static_cast<HCURSOR>(m_PreviousCursor));
    m_CursorSet = false;
}

} // namespace FractalShark::Platform
