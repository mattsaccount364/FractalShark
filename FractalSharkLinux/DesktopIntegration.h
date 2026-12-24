#pragma once
#include <cstdint>
#include <string_view>

namespace FractalShark::Linux {
// The event loop owns both registrations. Remove them before destroying the X11 window.
using ClipboardTextSetter = bool (*)(void *context, std::string_view text);

// Register a GUI-owned clipboard implementation for platforms where clipboard ownership is tied
// to a live UI window/event loop. Passing nullptr clears no state; use UnregisterClipboardTextSetter.
void RegisterClipboardTextSetter(ClipboardTextSetter setter, void *context);
void UnregisterClipboardTextSetter(ClipboardTextSetter setter, void *context);

void RegisterCursorTarget(void *display, std::uintptr_t window, std::uintptr_t normalCursor);
void UnregisterCursorTarget();

} // namespace FractalShark::Linux
