#include "include/HeapPanic.h"
#include "Environment.h"

namespace FractalShark {

[[noreturn]] void
HeapPanic(const char *msg)
{
    // Best-effort debug output; DebugOutput is required to be heap-safe.
    FractalShark::Platform::DebugOutput("FractalShark Heap panic: ");
    FractalShark::Platform::DebugOutput(msg);
    FractalShark::Platform::DebugOutput("\n");

#ifdef _WIN32
    if (FractalShark::Platform::IsDebuggerAttached()) {
        FractalShark::Platform::DebugBreakpoint();
    }
#endif

    // Fail-fast: no unwinding, no handlers, no allocations.
    FractalShark::Platform::FastFail(7);
}

} // namespace FractalShark
