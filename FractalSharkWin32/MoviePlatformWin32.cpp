#include "../HpSharkFloatLib/Exceptions.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "MoviePlatform.h"
#include "MoviePlatformDetail.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <optional>
#include <random>
#include <system_error>
#include <thread>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>

namespace FractalShark::Win32 {
namespace {
BOOL WINAPI
ConsoleInterrupt(DWORD event)
{
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
        Platform::Detail::InterruptMovie(0);
        return TRUE;
    }
    return FALSE;
}
class NativeFile {
public:
    HANDLE Value = INVALID_HANDLE_VALUE;
    ~NativeFile() { Close(); }
    void
    Close()
    {
        if (Value != INVALID_HANDLE_VALUE && Value != nullptr) {
            CloseHandle(Value);
            Value = INVALID_HANDLE_VALUE;
        }
    }
};
[[noreturn]] void
SystemFailure(const char *operation)
{
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}
} // namespace
} // namespace FractalShark::Win32

namespace FractalShark::Platform {
MovieDriverLibrary::MovieDriverLibrary(MovieDriver driver)
{
    const auto *name = driver == MovieDriver::Cuda ? L"nvcuda.dll" : L"nvEncodeAPI64.dll";
    m_Library = LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (m_Library == nullptr) {
        throw FractalSharkSeriousException(driver == MovieDriver::Cuda
                                               ? "Cannot load the NVIDIA CUDA driver"
                                               : "Cannot load the NVIDIA NVENC driver");
    }
}

MovieDriverLibrary::~MovieDriverLibrary() { FreeLibrary(static_cast<HMODULE>(m_Library)); }

void *
MovieDriverLibrary::Symbol(const char *name) const
{
    const auto symbol = reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(m_Library), name));
    if (symbol == nullptr) {
        throw FractalSharkSeriousException(std::string("NVIDIA driver entry point is missing: ") + name);
    }
    return symbol;
}

struct MovieInterruptScope::Impl {
    ~Impl();

    bool m_OwnsHandlers = false;
    std::jthread m_KeyMonitor;
    decltype(&Detail::InterruptMovie) m_Previous = nullptr;
};

MovieInterruptScope::MovieInterruptScope() : m_Impl(std::make_unique<Impl>())
{
    if (Detail::InterruptOwned.exchange(true)) {
        throw std::system_error(std::make_error_code(std::errc::device_or_resource_busy),
                                "movie interrupt subscription already owned");
    }
    Detail::Interrupted.store(false, std::memory_order_relaxed);
    if (!SetConsoleCtrlHandler(Win32::ConsoleInterrupt, TRUE)) {
        Detail::InterruptOwned.store(false);
        Win32::SystemFailure("install movie console handler");
    }
    m_Impl->m_Previous = std::signal(SIGINT, Detail::InterruptMovie);
    if (m_Impl->m_Previous == SIG_ERR) {
        SetConsoleCtrlHandler(Win32::ConsoleInterrupt, FALSE);
        Detail::InterruptOwned.store(false);
        Win32::SystemFailure("install movie interrupt handler");
    }
    // Impl also restores the handlers if creating the monitor thread throws.
    m_Impl->m_OwnsHandlers = true;
    m_Impl->m_KeyMonitor = std::jthread(Detail::WatchMovieInterrupt);
}

MovieInterruptScope::~MovieInterruptScope() = default;

MovieInterruptScope::Impl::~Impl()
{
    if (!m_OwnsHandlers) {
        return;
    }
    // Join before releasing the process-wide latch so the outgoing monitor
    // cannot request a pause for the next movie subscription.
    m_KeyMonitor.request_stop();
    if (m_KeyMonitor.joinable()) {
        m_KeyMonitor.join();
    }
    std::signal(SIGINT, m_Previous);
    SetConsoleCtrlHandler(Win32::ConsoleInterrupt, FALSE);
    Detail::InterruptOwned.store(false);
}

bool
MovieInterruptScope::StopRequested() const
{
    return Detail::Interrupted.load(std::memory_order_relaxed);
}

struct MovieJobLock::Impl {
    Win32::NativeFile File;
};

MovieJobLock::MovieJobLock(const std::filesystem::path &path) : m_Impl(std::make_unique<Impl>())
{
    m_Impl->File.Value = CreateFileW(path.c_str(),
                                     GENERIC_READ | GENERIC_WRITE,
                                     0,
                                     nullptr,
                                     OPEN_ALWAYS,
                                     FILE_ATTRIBUTE_NORMAL,
                                     nullptr);
    if (m_Impl->File.Value == INVALID_HANDLE_VALUE) {
        Win32::SystemFailure("lock movie job (another process may own it)");
    }
}
MovieJobLock::~MovieJobLock() = default;

void
FlushMovieFile(const std::filesystem::path &path)
{
    Win32::NativeFile file;
    file.Value = CreateFileW(path.c_str(),
                             GENERIC_WRITE,
                             FILE_SHARE_READ,
                             nullptr,
                             OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL,
                             nullptr);
    if (file.Value == INVALID_HANDLE_VALUE || !FlushFileBuffers(file.Value)) {
        Win32::SystemFailure("flush movie output");
    }
}

void
PublishMovieFile(const std::filesystem::path &temporary,
                 const std::filesystem::path &target,
                 bool replace)
{
    FlushMovieFile(temporary);
    const DWORD flags = MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0);
    if (!MoveFileExW(temporary.c_str(), target.c_str(), flags)) {
        Win32::SystemFailure("publish movie output");
    }
}

bool
Detail::ReserveExclusive(const std::filesystem::path &path)
{
    Win32::NativeFile file;
    file.Value =
        CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file.Value == INVALID_HANDLE_VALUE) {
        const auto error = GetLastError();
        if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) {
            return false;
        }
        Win32::SystemFailure("reserve movie staging file");
    }
    return true;
}

bool
MovieCompletionEvent::Supported() noexcept
{
    return true;
}
MovieCompletionEvent::~MovieCompletionEvent()
{
    if (m_Handle)
        CloseHandle(m_Handle);
}
void
MovieCompletionEvent::Create()
{
    m_Handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_Handle)
        Win32::SystemFailure("create NVENC completion event");
}
void
MovieCompletionEvent::Wait() const
{
    if (WaitForSingleObject(m_Handle, INFINITE) != WAIT_OBJECT_0)
        Win32::SystemFailure("wait for NVENC");
}
} // namespace FractalShark::Platform
