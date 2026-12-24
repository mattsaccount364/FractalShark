#pragma once

// Standalone crash-handler module.  Call FractalShark::Platform::CrashHandler::Install() once
// early in process lifetime (before any work that might crash).

namespace FractalShark::Platform {

struct CrashHandler {
    // Registers all crash/termination handlers and reserves extra stack
    // space for the handler itself.  Safe to call exactly once.
    static void Install();
};

} // namespace FractalShark::Platform
