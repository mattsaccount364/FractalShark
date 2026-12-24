// Linux (POSIX) implementation of the portable platform contracts.
// This file is only compiled on Linux builds.

#include "ConsoleLog.h"
#include "DesktopIntegration.h"
#include "Environment.h"
#include <algorithm>
#include <cctype>
#include <memory>

#include <X11/Xlib.h>
#include <X11/keysym.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#include <fcntl.h>
#include <ftw.h>
#include <malloc.h> // malloc_usable_size
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include <immintrin.h> // _mm_pause (x86 Linux)

namespace FractalShark::Linux {

namespace {

// -------------------------------------------------------------------------
// Helper: convert wchar_t (UTF-32 on Linux) to UTF-8.
// -------------------------------------------------------------------------
std::string
EncodeWidePath(const wchar_t *wide)
{
    if (wide == nullptr || *wide == L'\0') {
        return {};
    }

    std::string result;
    for (const wchar_t *p = wide; *p != L'\0'; ++p) {
        auto c = static_cast<uint32_t>(*p);
        if (c < 0x80) {
            result.push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            result.push_back(static_cast<char>(0xC0 | (c >> 6)));
            result.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            result.push_back(static_cast<char>(0xE0 | (c >> 12)));
            result.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            result.push_back(static_cast<char>(0xF0 | (c >> 18)));
            result.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }
    return result;
}

// Command line storage (set once at program startup).
static const wchar_t *g_commandLine = L"";
FractalShark::Linux::ClipboardTextSetter g_ClipboardTextSetter = nullptr;
void *g_ClipboardTextContext = nullptr;

class X11KeyState {
public:
    ~X11KeyState()
    {
        if (m_Display) {
            ::XCloseDisplay(m_Display);
        }
    }

    bool
    IsKeyDown(FractalShark::Platform::Key key)
    {
        if (!EnsureDisplay()) {
            return false;
        }

        char keyMap[32]{};
        ::XQueryKeymap(m_Display, keyMap);

        switch (key) {
            case FractalShark::Platform::Key::Control:
                return IsKeySymDown(keyMap, XK_Control_L) || IsKeySymDown(keyMap, XK_Control_R);
            case FractalShark::Platform::Key::Alt:
                return IsKeySymDown(keyMap, XK_Alt_L) || IsKeySymDown(keyMap, XK_Alt_R);
            case FractalShark::Platform::Key::Escape:
                return IsKeySymDown(keyMap, XK_Escape);
        }
        return false;
    }

private:
    bool
    EnsureDisplay()
    {
        if (!m_Initialized) {
            m_Display = ::XOpenDisplay(nullptr);
            m_Initialized = true;
        }
        return m_Display != nullptr;
    }

    bool
    IsKeySymDown(const char *keyMap, KeySym keySym) const
    {
        const KeyCode keyCode = ::XKeysymToKeycode(m_Display, keySym);
        if (keyCode == 0) {
            return false;
        }
        return (static_cast<unsigned char>(keyMap[keyCode >> 3]) & (1U << (keyCode & 7))) != 0;
    }

    Display *m_Display = nullptr;
    bool m_Initialized = false;
};

thread_local X11KeyState g_X11KeyState;

struct ConsoleRawGuard {
    termios original{};
    bool valid = false;

    ConsoleRawGuard()
    {
        if (!::isatty(STDIN_FILENO)) {
            return;
        }
        if (::tcgetattr(STDIN_FILENO, &original) != 0) {
            return;
        }

        termios raw = original;
        raw.c_lflag &= ~(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        valid = (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0);
    }

    ~ConsoleRawGuard()
    {
        if (valid) {
            ::tcsetattr(STDIN_FILENO, TCSANOW, &original);
        }
    }
};

ConsoleRawGuard &
GetConsoleRawGuard()
{
    static ConsoleRawGuard guard;
    return guard;
}

int g_ConsolePending = -1;

cpu_set_t
CpuSetFromMask(uint64_t mask)
{
    cpu_set_t result{};
    CPU_ZERO(&result);
    for (int cpu = 0; cpu < 64; ++cpu) {
        if ((mask & (static_cast<uint64_t>(1) << cpu)) != 0) {
            CPU_SET(cpu, &result);
        }
    }
    return result;
}

uint64_t
MaskFromCpuSet(const cpu_set_t &cpuSet)
{
    uint64_t result = 0;
    for (int cpu = 0; cpu < 64; ++cpu) {
        if (CPU_ISSET(cpu, &cpuSet)) {
            result |= static_cast<uint64_t>(1) << cpu;
        }
    }
    return result;
}

} // anonymous namespace

} // namespace FractalShark::Linux

struct FractalShark::Platform::MappedFile::Impl {
    int file{-1};
    void *data{MAP_FAILED};
    size_t size{};

    ~Impl()
    {
        if (data != MAP_FAILED) {
            ::munmap(data, size);
        }
        if (file >= 0) {
            ::close(file);
        }
    }
};

FractalShark::Platform::MappedFile::MappedFile() : m_Impl{std::make_unique<Impl>()} {}

FractalShark::Platform::MappedFile::~MappedFile() noexcept = default;

std::unique_ptr<FractalShark::Platform::MappedFile>
FractalShark::Platform::MappedFile::CreateWrite(const wchar_t *path, size_t bytes)
{
    if (path == nullptr || bytes == 0)
        return nullptr;
    const std::string utf8Path = WideToUtf8(path);
    auto mapped = std::unique_ptr<MappedFile>(new MappedFile{});
    mapped->m_Impl->file = ::open(utf8Path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (mapped->m_Impl->file < 0)
        return nullptr;
    if (::ftruncate(mapped->m_Impl->file, static_cast<off_t>(bytes)) != 0)
        return nullptr;
    mapped->m_Impl->data =
        ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mapped->m_Impl->file, 0);
    if (mapped->m_Impl->data == MAP_FAILED)
        return nullptr;
    mapped->m_Impl->size = bytes;
    return mapped;
}

std::unique_ptr<FractalShark::Platform::MappedFile>
FractalShark::Platform::MappedFile::OpenRead(const wchar_t *path)
{
    if (path == nullptr)
        return nullptr;
    const std::string utf8Path = WideToUtf8(path);
    auto mapped = std::unique_ptr<MappedFile>(new MappedFile{});
    mapped->m_Impl->file = ::open(utf8Path.c_str(), O_RDONLY);
    if (mapped->m_Impl->file < 0)
        return nullptr;
    struct stat status{};
    if (::fstat(mapped->m_Impl->file, &status) != 0 || status.st_size <= 0)
        return nullptr;
    mapped->m_Impl->size = static_cast<size_t>(status.st_size);
    mapped->m_Impl->data =
        ::mmap(nullptr, mapped->m_Impl->size, PROT_READ, MAP_PRIVATE, mapped->m_Impl->file, 0);
    if (mapped->m_Impl->data == MAP_FAILED)
        return nullptr;
    return mapped;
}

uint8_t *
FractalShark::Platform::MappedFile::Data() noexcept
{
    return m_Impl->data != MAP_FAILED ? static_cast<uint8_t *>(m_Impl->data) : nullptr;
}

const uint8_t *
FractalShark::Platform::MappedFile::Data() const noexcept
{
    return m_Impl->data != MAP_FAILED ? static_cast<const uint8_t *>(m_Impl->data) : nullptr;
}

size_t
FractalShark::Platform::MappedFile::Size() const noexcept
{
    return m_Impl->size;
}

bool
FractalShark::Platform::MappedFile::Flush() noexcept
{
    return m_Impl->data != MAP_FAILED && ::msync(m_Impl->data, m_Impl->size, MS_SYNC) == 0 &&
           ::fsync(m_Impl->file) == 0;
}

// =========================================================================
// File handle operations (for PerturbationResults delete-on-close)
// =========================================================================

void *
FractalShark::Platform::FileOpenDeleteOnClose(const wchar_t *path)
{
    const std::string utf8Path = WideToUtf8(path);
    int fd = ::open(utf8Path.c_str(), O_RDWR);
    if (fd < 0) {
        return FractalShark::Platform::InvalidHandle;
    }
    // POSIX delete-on-close idiom: unlink while open.
    if (::unlink(utf8Path.c_str()) != 0) {
        ::close(fd);
        return FractalShark::Platform::InvalidHandle;
    }
    return reinterpret_cast<void *>(static_cast<intptr_t>(fd));
}

void
FractalShark::Platform::FileClose(void *handle)
{
    if (handle != nullptr && handle != FractalShark::Platform::InvalidHandle) {
        int fd = static_cast<int>(reinterpret_cast<intptr_t>(handle));
        ::close(fd);
    }
}

// =========================================================================
// System information
// =========================================================================

std::filesystem::path
FractalShark::Platform::ExecutablePath()
{
    // procfs identifies the loaded binary even when launched through PATH or a symlink.
    return std::filesystem::read_symlink("/proc/self/exe");
}

size_t
FractalShark::Platform::SystemPageSize()
{
    long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<size_t>(ps) : 4096;
}

uint64_t
FractalShark::Platform::ProcessCommitChargeBytes()
{
    // Read VmSize from /proc/self/status — total committed virtual memory,
    // which is the closest Linux equivalent to Win32 PagefileUsage.
    std::unique_ptr<FILE, decltype(&::fclose)> f{::fopen("/proc/self/status", "r"), &::fclose};
    if (f == nullptr) {
        return 0;
    }

    uint64_t vmSizeKB = 0;
    char line[256];
    while (::fgets(line, sizeof(line), f.get()) != nullptr) {
        if (::strncmp(line, "VmSize:", 7) == 0) {
            ::sscanf(line + 7, " %lu", &vmSizeKB);
            break;
        }
    }
    return vmSizeKB * 1024;
}

uint32_t
FractalShark::Platform::LogicalProcessorCount()
{
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? static_cast<uint32_t>(n) : 1;
}

bool
FractalShark::Platform::IsHyperthreadingEnabled()
{
    // Parse /proc/cpuinfo for "siblings" vs "cpu cores" on any package.
    std::unique_ptr<FILE, decltype(&::fclose)> f{::fopen("/proc/cpuinfo", "r"), &::fclose};
    if (f == nullptr) {
        return false;
    }

    int siblings = 0;
    int cores = 0;
    char line[256];
    while (::fgets(line, sizeof(line), f.get()) != nullptr) {
        if (::strncmp(line, "siblings", 8) == 0 && siblings == 0) {
            const char *colon = ::strchr(line, ':');
            if (colon != nullptr) {
                ::sscanf(colon + 1, " %d", &siblings);
            }
        } else if (::strncmp(line, "cpu cores", 9) == 0 && cores == 0) {
            const char *colon = ::strchr(line, ':');
            if (colon != nullptr) {
                ::sscanf(colon + 1, " %d", &cores);
            }
        }
        if (siblings > 0 && cores > 0) {
            break;
        }
    }
    return siblings > 0 && cores > 0 && siblings > cores;
}

// =========================================================================
// Debugging
// =========================================================================

void
FractalShark::Platform::DebugOutput(const char *msg)
{
    if (msg == nullptr) {
        msg = "<null>";
    }

    size_t len = 0;
    while (msg[len] != '\0') {
        ++len;
    }

    while (len != 0) {
        const ssize_t written = ::write(STDERR_FILENO, msg, len);
        if (written <= 0) {
            return;
        }

        msg += written;
        len -= static_cast<size_t>(written);
    }
}

bool
FractalShark::Platform::IsDebuggerAttached()
{
    // Check TracerPid in /proc/self/status.
    std::unique_ptr<FILE, decltype(&::fclose)> f{::fopen("/proc/self/status", "r"), &::fclose};
    if (f == nullptr) {
        return false;
    }

    bool attached = false;
    char line[256];
    while (::fgets(line, sizeof(line), f.get()) != nullptr) {
        if (::strncmp(line, "TracerPid:", 10) == 0) {
            int pid = 0;
            ::sscanf(line + 10, " %d", &pid);
            attached = (pid != 0);
            break;
        }
    }
    return attached;
}

void
FractalShark::Platform::DebugBreakpoint()
{
    ::raise(SIGTRAP);
}

[[noreturn]] void
FractalShark::Platform::FastFail(int /*code*/)
{
    ::abort();
}

// =========================================================================
// Threading
// =========================================================================

void
FractalShark::Platform::SetCurrentThreadName(const wchar_t *name)
{
    std::string u8 = WideToUtf8(name);
    // pthread_setname_np limit: 16 chars including null terminator.
    if (u8.size() > 15) {
        u8.resize(15);
    }
    ::pthread_setname_np(::pthread_self(), u8.c_str());
}

void
FractalShark::Platform::SleepMs(uint32_t ms)
{
    struct timespec ts{};
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = static_cast<long>(ms % 1000) * 1000000L;
    ::nanosleep(&ts, nullptr);
}

void
FractalShark::Platform::YieldProcessor()
{
    _mm_pause();
}

int32_t
FractalShark::Platform::InterlockedCAS32(volatile int32_t *dest, int32_t exchange, int32_t comparand)
{
    int32_t expected = comparand;
    __atomic_compare_exchange_n(dest, &expected, exchange, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}

void *
FractalShark::Platform::GetCurrentThreadHandle()
{
    return reinterpret_cast<void *>(::pthread_self());
}

uint64_t
FractalShark::Platform::SetThreadAffinity(void *threadHandle, uint64_t mask)
{
    const cpu_set_t cpuSet = FractalShark::Linux::CpuSetFromMask(mask);
    const auto thread = static_cast<pthread_t>(reinterpret_cast<uintptr_t>(threadHandle));

    // Read previous affinity.
    cpu_set_t previous{};
    if (::pthread_getaffinity_np(thread, sizeof(previous), &previous) != 0) {
        return 0;
    }

    if (::pthread_setaffinity_np(thread, sizeof(cpuSet), &cpuSet) != 0) {
        return 0;
    }
    return FractalShark::Linux::MaskFromCpuSet(previous);
}

// =========================================================================
// Timing
// =========================================================================

uint64_t
FractalShark::Platform::HighResCounter()
{
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t
FractalShark::Platform::HighResFrequency()
{
    return 1000000000ULL; // nanoseconds
}

// =========================================================================
// Keyboard / mouse input (for AbortMonitor)
// =========================================================================

bool
FractalShark::Platform::IsKeyDown(Key key)
{
    return FractalShark::Linux::g_X11KeyState.IsKeyDown(key);
}

FractalShark::Platform::ScreenPoint
FractalShark::Platform::GetCursorPosition()
{
    Display *display = ::XOpenDisplay(nullptr);
    if (!display) {
        return ScreenPoint{0, 0};
    }

    Window rootReturn = 0;
    Window childReturn = 0;
    int rootX = 0;
    int rootY = 0;
    int windowX = 0;
    int windowY = 0;
    unsigned int mask = 0;

    const Window root = DefaultRootWindow(display);
    const Bool ok = ::XQueryPointer(
        display, root, &rootReturn, &childReturn, &rootX, &rootY, &windowX, &windowY, &mask);
    ::XCloseDisplay(display);

    if (!ok) {
        return ScreenPoint{0, 0};
    }
    return ScreenPoint{rootX, rootY};
}

// =========================================================================
// System heap
// =========================================================================

void *
FractalShark::Platform::SystemHeapAlloc(size_t bytes)
{
    return ::malloc(bytes);
}

void *
FractalShark::Platform::SystemHeapRealloc(void *ptr, size_t bytes)
{
    return ::realloc(ptr, bytes);
}

void *
FractalShark::Platform::SystemHeapAllocZeroed(size_t bytes)
{
    return ::calloc(1, bytes);
}

void
FractalShark::Platform::SystemHeapFree(void *ptr)
{
    ::free(ptr);
}

size_t
FractalShark::Platform::SystemHeapSize(const void *ptr)
{
    if (ptr == nullptr) {
        return 0;
    }
    // malloc_usable_size takes non-const; cast is safe (read-only query).
    return ::malloc_usable_size(const_cast<void *>(ptr));
}

// =========================================================================
// OS error codes
// =========================================================================

uint32_t
FractalShark::Platform::GetLastOSError()
{
    return static_cast<uint32_t>(errno);
}

// =========================================================================
// Process / command line
// =========================================================================

const wchar_t *
FractalShark::Platform::GetCommandLineWide()
{
    return FractalShark::Linux::g_commandLine;
}

// =========================================================================
// Console
// =========================================================================

void
FractalShark::Platform::ClearConsole()
{
    // ANSI escape: clear screen + home cursor.
    (void)::write(STDOUT_FILENO, "\033[2J\033[H", 7);
}

bool
FractalShark::Platform::ConsoleKeyAvailable()
{
    auto &guard = FractalShark::Linux::GetConsoleRawGuard();
    if (!guard.valid) {
        return false;
    }

    if (FractalShark::Linux::g_ConsolePending != -1) {
        return true;
    }

    unsigned char c = 0;
    const ssize_t n = ::read(STDIN_FILENO, &c, 1);
    if (n == 1) {
        FractalShark::Linux::g_ConsolePending = c;
        return true;
    }

    return false;
}

int
FractalShark::Platform::ConsoleReadCharBlocking()
{
    FractalShark::Linux::GetConsoleRawGuard();

    if (FractalShark::Linux::g_ConsolePending != -1) {
        const int c = FractalShark::Linux::g_ConsolePending;
        FractalShark::Linux::g_ConsolePending = -1;
        return c;
    }

    unsigned char c = 0;
    termios current{};
    bool changed = false;
    if (::tcgetattr(STDIN_FILENO, &current) == 0) {
        termios blocking = current;
        blocking.c_cc[VMIN] = 1;
        blocking.c_cc[VTIME] = 0;
        changed = (::tcsetattr(STDIN_FILENO, TCSANOW, &blocking) == 0);
    }

    const ssize_t n = ::read(STDIN_FILENO, &c, 1);

    if (changed) {
        ::tcsetattr(STDIN_FILENO, TCSANOW, &current);
    }

    return (n == 1) ? static_cast<int>(c) : -1;
}

// =========================================================================
// File I/O (general-purpose)
// =========================================================================

void *
FractalShark::Platform::FileOpen(const wchar_t *path,
                                 FileAccess access,
                                 FileDisposition disposition,
                                 FileFlags flags)
{
    std::string u8 = WideToUtf8(path);

    int oflags = 0;
    switch (access) {
        case FileAccess::Read:
            oflags = O_RDONLY;
            break;
        case FileAccess::Write:
            oflags = O_WRONLY;
            break;
        case FileAccess::ReadWrite:
            oflags = O_RDWR;
            break;
    }

    switch (disposition) {
        case FileDisposition::OpenExisting:
            break; // no extra flags
        case FileDisposition::OpenAlways:
            oflags |= O_CREAT;
            break;
        case FileDisposition::CreateAlways:
            oflags |= O_CREAT | O_TRUNC;
            break;
    }

    mode_t mode = 0666; // default; umask applies
    int fd = ::open(u8.c_str(), oflags, mode);
    if (fd < 0) {
        return FractalShark::Platform::InvalidHandle;
    }

    if (HasFileFlag(flags, FileFlags::DeleteOnClose)) {
        // POSIX delete-on-close: unlink now; data lives until fd is closed.
        if (::unlink(u8.c_str()) != 0) {
            ::close(fd);
            return FractalShark::Platform::InvalidHandle;
        }
    }

    return reinterpret_cast<void *>(static_cast<intptr_t>(fd));
}

size_t
FractalShark::Platform::FileWrite(void *fileHandle, const void *data, size_t bytes)
{
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(fileHandle));
    ssize_t n = ::write(fd, data, bytes);
    return (n >= 0) ? static_cast<size_t>(n) : 0;
}

bool
FractalShark::Platform::FileDelete(const wchar_t *path)
{
    std::string u8 = WideToUtf8(path);
    return ::unlink(u8.c_str()) == 0;
}

bool
FractalShark::Platform::FileRename(const wchar_t *sourcePath,
                                   const wchar_t *destinationPath,
                                   bool replaceExisting)
{
    const std::string source = WideToUtf8(sourcePath);
    const std::string destination = WideToUtf8(destinationPath);
    if (!replaceExisting && ::access(destination.c_str(), F_OK) == 0)
        return false;
    return ::rename(source.c_str(), destination.c_str()) == 0;
}

FractalShark::Platform::FilePublication
FractalShark::Platform::PublishFile(const wchar_t *sourcePath,
                                    const wchar_t *destinationPath,
                                    bool replaceExisting,
                                    std::error_code &error)
{
    error.clear();
    const std::string source = WideToUtf8(sourcePath);
    const std::string destination = WideToUtf8(destinationPath);
    // link is an atomic no-overwrite publication. A prior existence check followed
    // by rename would let two independent pools overwrite one another's output.
    const int result = replaceExisting ? ::rename(source.c_str(), destination.c_str())
                                       : ::link(source.c_str(), destination.c_str());
    if (result == 0) {
        return FilePublication::Published;
    }
    const int code = errno;
    if (!replaceExisting && code == EEXIST) {
        return FilePublication::AlreadyExists;
    }
    error = std::error_code(code, std::generic_category());
    return FilePublication::Failed;
}

std::optional<uint64_t>
FractalShark::Platform::FileSizeBytes(const wchar_t *path)
{
    std::string u8 = WideToUtf8(path);
    struct stat st{};
    if (::stat(u8.c_str(), &st) != 0) {
        return std::nullopt;
    }
    if (!S_ISREG(st.st_mode)) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(st.st_size);
}

// =========================================================================
// Process information
// =========================================================================

uint64_t
FractalShark::Platform::CurrentProcessId()
{
    return static_cast<uint64_t>(::getpid());
}

std::wstring
FractalShark::Platform::TempDirectoryPath()
{
    const char *env = ::getenv("TMPDIR");
    std::string narrow = (env != nullptr && *env != '\0') ? std::string(env) : std::string("/tmp");
    if (narrow.back() != '/') {
        narrow.push_back('/');
    }
    return Utf8ToWide(narrow);
}

// =========================================================================
// System information (extended)
// =========================================================================

uint32_t
FractalShark::Platform::GetMemoryLoad()
{
    // Parse /proc/meminfo to compute memory usage percentage.
    std::unique_ptr<FILE, decltype(&::fclose)> f{::fopen("/proc/meminfo", "r"), &::fclose};
    if (f == nullptr) {
        return 0;
    }

    uint64_t memTotal = 0;
    uint64_t memAvailable = 0;
    bool gotTotal = false;
    bool gotAvailable = false;

    char line[256];
    while (::fgets(line, sizeof(line), f.get())) {
        if (!gotTotal && ::strncmp(line, "MemTotal:", 9) == 0) {
            memTotal = ::strtoull(line + 9, nullptr, 10);
            gotTotal = true;
        } else if (!gotAvailable && ::strncmp(line, "MemAvailable:", 13) == 0) {
            memAvailable = ::strtoull(line + 13, nullptr, 10);
            gotAvailable = true;
        }
        if (gotTotal && gotAvailable) {
            break;
        }
    }

    if (!gotTotal || memTotal == 0) {
        return 0;
    }

    uint64_t used = (memTotal > memAvailable) ? (memTotal - memAvailable) : 0;
    return static_cast<uint32_t>(used * 100 / memTotal);
}

// =========================================================================
// File system utilities
// =========================================================================

bool
FractalShark::Platform::DirectoryCreate(const wchar_t *path)
{
    std::string u8 = WideToUtf8(path);
    if (::mkdir(u8.c_str(), 0777) == 0) {
        return true;
    }
    return errno == EEXIST && DirectoryExists(path);
}

bool
FractalShark::Platform::DirectoryExists(const wchar_t *path)
{
    std::string u8 = WideToUtf8(path);
    struct stat st{};
    if (::stat(u8.c_str(), &st) != 0) {
        return false;
    }
    return S_ISDIR(st.st_mode);
}

namespace FractalShark::Linux {

namespace {

int
NftwRemoveCallback(const char *fpath,
                   const struct stat * /*sb*/,
                   int /*typeflag*/,
                   struct FTW * /*ftwbuf*/)
{
    return ::remove(fpath);
}

} // anonymous namespace

} // namespace FractalShark::Linux

bool
FractalShark::Platform::DirectoryRemoveRecursive(const wchar_t *path)
{
    std::string u8 = WideToUtf8(path);
    // FTW_DEPTH: process directory contents before the directory itself.
    // FTW_PHYS: do not follow symlinks.
    return ::nftw(u8.c_str(), FractalShark::Linux::NftwRemoveCallback, 64, FTW_DEPTH | FTW_PHYS) == 0;
}

// =========================================================================
// UI helpers
// =========================================================================

void
FractalShark::Platform::ShowWarning(const wchar_t *message)
{
    FractalShark::Log::LogLine(__FILE__, __LINE__) << L"Warning: " << message;
}

void
FractalShark::Linux::RegisterClipboardTextSetter(ClipboardTextSetter setter, void *context)
{
    if (setter == nullptr) {
        return;
    }
    FractalShark::Linux::g_ClipboardTextSetter = setter;
    FractalShark::Linux::g_ClipboardTextContext = context;
}

void
FractalShark::Linux::UnregisterClipboardTextSetter(ClipboardTextSetter setter, void *context)
{
    if (FractalShark::Linux::g_ClipboardTextSetter == setter &&
        FractalShark::Linux::g_ClipboardTextContext == context) {
        FractalShark::Linux::g_ClipboardTextSetter = nullptr;
        FractalShark::Linux::g_ClipboardTextContext = nullptr;
    }
}

bool
FractalShark::Platform::SetClipboardText(std::string_view text)
{
    if (FractalShark::Linux::g_ClipboardTextSetter == nullptr) {
        return false;
    }
    return FractalShark::Linux::g_ClipboardTextSetter(FractalShark::Linux::g_ClipboardTextContext, text);
}

void
FractalShark::Platform::PumpUIEvents()
{
    // Linux UI integrations pump their own event loops.
}

std::string
FractalShark::Platform::WideToUtf8(std::wstring_view text)
{
    return FractalShark::Linux::EncodeWidePath(std::wstring(text).c_str());
}

std::wstring
FractalShark::Platform::Utf8ToWide(std::string_view text)
{
    std::wstring result;
    result.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const auto c0 = static_cast<uint8_t>(text[i]);
        if (c0 < 0x80) {
            result.push_back(static_cast<wchar_t>(c0));
            ++i;
            continue;
        }

        uint32_t codePoint = 0;
        size_t length = 0;
        uint32_t minValue = 0;
        if ((c0 & 0xe0) == 0xc0) {
            codePoint = c0 & 0x1f;
            length = 2;
            minValue = 0x80;
        } else if ((c0 & 0xf0) == 0xe0) {
            codePoint = c0 & 0x0f;
            length = 3;
            minValue = 0x800;
        } else if ((c0 & 0xf8) == 0xf0) {
            codePoint = c0 & 0x07;
            length = 4;
            minValue = 0x10000;
        } else {
            result.push_back(static_cast<wchar_t>(0xfffd));
            ++i;
            continue;
        }

        if (i + length > text.size()) {
            result.push_back(static_cast<wchar_t>(0xfffd));
            break;
        }

        bool valid = true;
        for (size_t j = 1; j < length; ++j) {
            const auto cj = static_cast<uint8_t>(text[i + j]);
            if ((cj & 0xc0) != 0x80) {
                valid = false;
                break;
            }
            codePoint = (codePoint << 6) | (cj & 0x3f);
        }

        if (!valid || codePoint < minValue || (codePoint >= 0xd800 && codePoint <= 0xdfff) ||
            codePoint > 0x10ffff) {
            result.push_back(static_cast<wchar_t>(0xfffd));
            ++i;
            continue;
        }

        result.push_back(static_cast<wchar_t>(codePoint));
        i += length;
    }
    return result;
}

namespace FractalShark::Platform {
const char *
PlatformName() noexcept
{
    return "linux";
}
std::filesystem::path
ToFsPath(const std::wstring &s)
{
    return std::filesystem::path(WideToUtf8(s));
}
std::wstring
FromFsPath(const std::filesystem::path &path)
{
    return Utf8ToWide(path.string());
}
void *
AlignedAlloc(size_t size, size_t alignment)
{
    // aligned_alloc requires a whole number of alignment units.
    if (!alignment || size > SIZE_MAX - (alignment - 1))
        return nullptr;
    return aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
}
void
AlignedFree(void *ptr)
{
    free(ptr);
}
std::string
OutputPathKey(const std::filesystem::path &path)
{
    return path.lexically_normal().string();
}
std::optional<std::string>
EnvironmentVariable(const char *name)
{
    if (const char *value = std::getenv(name))
        return std::string(value);
    return std::nullopt;
}
std::tm
LocalTime(std::time_t timestamp)
{
    std::tm result{};
    localtime_r(&timestamp, &result);
    return result;
}
} // namespace FractalShark::Platform
