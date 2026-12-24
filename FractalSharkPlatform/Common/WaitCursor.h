#pragma once

#include <cstdint>

namespace FractalShark::Platform {

// RAII Class that sets/resets mouse cursor to wait cursor
class WaitCursor {
public:
    WaitCursor();
    ~WaitCursor() noexcept;

    WaitCursor &operator=(const WaitCursor &) = delete;
    WaitCursor &operator=(WaitCursor &&) = delete;
    WaitCursor(const WaitCursor &) = delete;
    WaitCursor(WaitCursor &&) = delete;

    void ResetCursor() noexcept;

private:
    void *m_PreviousCursor = nullptr;
    bool m_CursorSet = false;
};

} // namespace FractalShark::Platform
