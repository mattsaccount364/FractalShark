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

#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <unistd.h>

namespace FractalShark::Linux {
namespace {
class NativeFile {
public:
    int Value = -1;
    ~NativeFile() { Close(); }
    void
    Close()
    {
        if (Value >= 0) {
            close(Value);
            Value = -1;
        }
    }
};
[[noreturn]] void
SystemFailure(const char *operation)
{
    throw std::system_error(errno, std::generic_category(), operation);
}
} // namespace
} // namespace FractalShark::Linux

namespace FractalShark::Platform {
MovieDriverLibrary::MovieDriverLibrary(MovieDriver driver)
{
    const auto *name = driver == MovieDriver::Cuda ? "libcuda.so.1" : "libnvidia-encode.so.1";
    m_Library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (m_Library == nullptr) {
        throw FractalSharkSeriousException(driver == MovieDriver::Cuda
                                               ? "Cannot load the NVIDIA CUDA driver"
                                               : "Cannot load the NVIDIA NVENC driver");
    }
}

MovieDriverLibrary::~MovieDriverLibrary() { dlclose(m_Library); }

void *
MovieDriverLibrary::Symbol(const char *name) const
{
    const auto symbol = dlsym(m_Library, name);
    if (symbol == nullptr) {
        throw FractalSharkSeriousException(std::string("NVIDIA driver entry point is missing: ") + name);
    }
    return symbol;
}

struct MovieInterruptScope::Impl {
    ~Impl();

    bool m_OwnsHandlers = false;
    std::jthread m_KeyMonitor;
    struct sigaction m_PreviousInt{};
    struct sigaction m_PreviousTerm{};
};

MovieInterruptScope::MovieInterruptScope() : m_Impl(std::make_unique<Impl>())
{
    if (Detail::InterruptOwned.exchange(true)) {
        throw std::system_error(std::make_error_code(std::errc::device_or_resource_busy),
                                "movie interrupt subscription already owned");
    }
    Detail::Interrupted.store(false, std::memory_order_relaxed);
    // sigaction retains the subscription across repeated Ctrl+C requests.
    struct sigaction action{};
    action.sa_handler = Detail::InterruptMovie;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &m_Impl->m_PreviousInt) != 0) {
        Detail::InterruptOwned.store(false);
        Linux::SystemFailure("install movie interrupt handler");
    }
    if (sigaction(SIGTERM, &action, &m_Impl->m_PreviousTerm) != 0) {
        const auto error = errno;
        sigaction(SIGINT, &m_Impl->m_PreviousInt, nullptr);
        Detail::InterruptOwned.store(false);
        throw std::system_error(error, std::generic_category(), "install movie termination handler");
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
    sigaction(SIGTERM, &m_PreviousTerm, nullptr);
    sigaction(SIGINT, &m_PreviousInt, nullptr);
    Detail::InterruptOwned.store(false);
}

bool
MovieInterruptScope::StopRequested() const
{
    return Detail::Interrupted.load(std::memory_order_relaxed);
}

struct MovieJobLock::Impl {
    Linux::NativeFile File;
};

MovieJobLock::MovieJobLock(const std::filesystem::path &path) : m_Impl(std::make_unique<Impl>())
{
    m_Impl->File.Value = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (m_Impl->File.Value < 0 || flock(m_Impl->File.Value, LOCK_EX | LOCK_NB) != 0) {
        Linux::SystemFailure("lock movie job (another process may own it)");
    }
}
MovieJobLock::~MovieJobLock() = default;

void
FlushMovieFile(const std::filesystem::path &path)
{
    Linux::NativeFile file;
    file.Value = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (file.Value < 0 || fsync(file.Value) != 0) {
        Linux::SystemFailure("flush movie output");
    }
    Linux::NativeFile directory;
    directory.Value = open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory.Value < 0 || fsync(directory.Value) != 0) {
        Linux::SystemFailure("flush movie frame directory");
    }
}

void
PublishMovieFile(const std::filesystem::path &temporary,
                 const std::filesystem::path &target,
                 bool replace)
{
    FlushMovieFile(temporary);
    Linux::NativeFile directory;
    directory.Value = open(target.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory.Value < 0) {
        Linux::SystemFailure("open movie output directory");
    }
    if (replace) {
        if (rename(temporary.c_str(), target.c_str()) != 0) {
            Linux::SystemFailure("publish movie output");
        }
    } else {
        if (link(temporary.c_str(), target.c_str()) != 0) {
            Linux::SystemFailure("publish movie output");
        }
        // The assembled movie may be the only payload copy. Make the new
        // name durable before unlinking the old one, even on a power loss.
        if (fsync(directory.Value) != 0) {
            Linux::SystemFailure("flush published movie link");
        }
        if (unlink(temporary.c_str()) != 0) {
            Linux::SystemFailure("remove published movie temporary");
        }
    }
    if (fsync(directory.Value) != 0) {
        Linux::SystemFailure("flush movie output directory");
    }
}

bool
Detail::ReserveExclusive(const std::filesystem::path &path)
{
    Linux::NativeFile file;
    file.Value = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (file.Value < 0) {
        if (errno == EEXIST) {
            return false;
        }
        Linux::SystemFailure("reserve movie staging file");
    }
    return true;
}

bool
MovieCompletionEvent::Supported() noexcept
{
    return false;
}
MovieCompletionEvent::~MovieCompletionEvent() = default;
void
MovieCompletionEvent::Create()
{
    throw FractalSharkSeriousException("NVENC requires synchronous encoding");
}
void
MovieCompletionEvent::Wait() const
{
    throw FractalSharkSeriousException("No NVENC completion event");
}
} // namespace FractalShark::Platform
