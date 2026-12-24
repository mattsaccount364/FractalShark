#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "CrashHandler.h"

#include <cstdlib>
#include <exception>
#include <minidumpapiset.h>

namespace FractalShark::Win32 {

// ---------------------------------------------------------------------------
// File-static state — initialised once by Install(), used by all handlers.
// ---------------------------------------------------------------------------

using MiniDumpWriteDumpFn = BOOL(WINAPI *)(HANDLE hProcess,
                                           DWORD dwPid,
                                           HANDLE hFile,
                                           MINIDUMP_TYPE DumpType,
                                           CONST PMINIDUMP_EXCEPTION_INFORMATION ExceptionParam,
                                           CONST PMINIDUMP_USER_STREAM_INFORMATION UserStreamParam,
                                           CONST PMINIDUMP_CALLBACK_INFORMATION CallbackParam);

static MiniDumpWriteDumpFn s_MiniDumpWriteDump = nullptr;

static constexpr MINIDUMP_TYPE DumpFlags = static_cast<MINIDUMP_TYPE>(
    MiniDumpNormal | MiniDumpWithDataSegs | MiniDumpWithIndirectlyReferencedMemory);

// ---------------------------------------------------------------------------
// Minidump writer — called from every handler path.
// Avoids heap allocation; uses only stack-local data and pre-loaded pointers.
// ---------------------------------------------------------------------------

static void
WriteMiniDump(EXCEPTION_POINTERS *exceptionInfo)
{
    if (s_MiniDumpWriteDump == nullptr) {
        return;
    }

    HANDLE hFile = ::CreateFileW(L"core.dmp",
                                 GENERIC_WRITE,
                                 FILE_SHARE_WRITE,
                                 nullptr,
                                 CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL,
                                 nullptr);

    if (hFile == INVALID_HANDLE_VALUE) {
        return;
    }

    MINIDUMP_EXCEPTION_INFORMATION exInfo{};
    exInfo.ThreadId = ::GetCurrentThreadId();
    exInfo.ExceptionPointers = exceptionInfo;
    exInfo.ClientPointers = FALSE;

    s_MiniDumpWriteDump(::GetCurrentProcess(),
                        ::GetCurrentProcessId(),
                        hFile,
                        DumpFlags,
                        exceptionInfo ? &exInfo : nullptr,
                        nullptr,
                        nullptr);

    ::CloseHandle(hFile);
}

// ---------------------------------------------------------------------------
// Helper: capture context and write dump when no EXCEPTION_POINTERS exist
// (used by CRT handlers that don't receive one).
// ---------------------------------------------------------------------------

static void
WriteMiniDumpFromCurrentContext()
{
    // GetExceptionInformation() is only valid inside the __except filter
    // expression, so the dump must be written there.  Copy the structures
    // to stack-locals in the filter so WriteMiniDump operates on data that
    // outlives the filter evaluation.
    EXCEPTION_RECORD record{};
    CONTEXT ctx{};
    EXCEPTION_POINTERS captured{&record, &ctx};

    __try {
        ::RaiseException(0xE0000001, 0, 0, nullptr);
    } __except (record = *GetExceptionInformation()->ExceptionRecord,
                ctx = *GetExceptionInformation()->ContextRecord,
                EXCEPTION_EXECUTE_HANDLER) {
        WriteMiniDump(&captured);
    }
}

static void
TerminateAfterMiniDump()
{
    WriteMiniDumpFromCurrentContext();
    ::TerminateProcess(::GetCurrentProcess(), 1);
}

// ---------------------------------------------------------------------------
// SEH unhandled-exception filter
// ---------------------------------------------------------------------------

static LONG WINAPI
UnhandledExceptionHandler(EXCEPTION_POINTERS *exceptionInfo)
{
    WriteMiniDump(exceptionInfo);
    return EXCEPTION_CONTINUE_SEARCH;
}

// ---------------------------------------------------------------------------
// CRT invalid-parameter handler
// ---------------------------------------------------------------------------

static void
InvalidParameterHandler(const wchar_t * /*expression*/,
                        const wchar_t * /*function*/,
                        const wchar_t * /*file*/,
                        unsigned int /*line*/,
                        uintptr_t /*reserved*/)
{
    TerminateAfterMiniDump();
}

// ---------------------------------------------------------------------------
// Pure-virtual-call handler
// ---------------------------------------------------------------------------

static void
PureCallHandler()
{
    TerminateAfterMiniDump();
}

// ---------------------------------------------------------------------------
// std::terminate handler (unhandled C++ exceptions, failed noexcept, etc.)
// ---------------------------------------------------------------------------

static void
TerminateHandler()
{
    TerminateAfterMiniDump();
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

} // namespace FractalShark::Win32

namespace FractalShark::Platform {
void
CrashHandler::Install()
{
    // Must be called exactly once, on the main thread, before any worker
    // threads are created.
    static bool installed = false;
    if (installed) {
        return;
    }
    installed = true;

    // Eagerly load dbghelp.dll and resolve MiniDumpWriteDump so the crash
    // path doesn't have to call LoadLibrary (which touches the heap).
    HMODULE dbgHelpModule = ::LoadLibraryW(L"dbghelp.dll");
    if (dbgHelpModule != nullptr) {
        Win32::s_MiniDumpWriteDump = reinterpret_cast<Win32::MiniDumpWriteDumpFn>(
            ::GetProcAddress(dbgHelpModule, "MiniDumpWriteDump"));
    }

    // SEH top-level filter.
    ::SetUnhandledExceptionFilter(Win32::UnhandledExceptionHandler);

    // CRT handlers for crashes that bypass SEH.
    _set_invalid_parameter_handler(Win32::InvalidParameterHandler);
    _set_purecall_handler(Win32::PureCallHandler);
    std::set_terminate(Win32::TerminateHandler);

    // Prevent abort() from showing a dialog.
    _set_abort_behavior(0, _WRITE_ABORT_MSG);

    // Reserve extra stack space so the crash handler can execute even
    // during a stack overflow.  32 KB is generous for our dump-only handler.
    ULONG extraStack = 32 * 1024;
    ::SetThreadStackGuarantee(&extraStack);
}

} // namespace FractalShark::Platform
