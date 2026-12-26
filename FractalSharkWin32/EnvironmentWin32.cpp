// Win32 implementation of the portable platform contracts.
// This is the ONLY file in the library projects that should include <windows.h>.

#include "Environment.h"
#include "WindowDpi.h"
#include <algorithm>
#include <cctype>

#include <array>
#include <conio.h>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
// clang-format off
#include <psapi.h>      // must follow windows.h
#include <shellapi.h>   // SHFileOperationW
// clang-format on

#include "../FractalShark/resource.h"

namespace FractalShark::Win32 {

namespace {

struct ImaginaResourceEntry {
    FractalShark::Platform::ImaginaFixtureInfo info;
    int resourceId;
};

constexpr std::array<FractalShark::Platform::ImaginaFixtureInfo, 6> kImaginaFixtureInfos{{
    {L"View0.im", size_t{0}},
    {L"View5.im", size_t{5}},
    {L"View14.im", size_t{14}},
    {L"View15.im", size_t{15}},
    {L"View19.im", size_t{19}},
    {L"ViewEasy1.im", std::nullopt},
}};

constexpr std::array<ImaginaResourceEntry, 6> kImaginaResources{{
    {kImaginaFixtureInfos[0], IDR_IMAGINA_VIEW0},
    {kImaginaFixtureInfos[1], IDR_IMAGINA_VIEW5},
    {kImaginaFixtureInfos[2], IDR_IMAGINA_VIEW14},
    {kImaginaFixtureInfos[3], IDR_IMAGINA_VIEW15},
    {kImaginaFixtureInfos[4], IDR_IMAGINA_VIEW19},
    {kImaginaFixtureInfos[5], IDR_IMAGINA_VIEWEASY1},
}};

} // namespace

} // namespace FractalShark::Win32

namespace FractalShark::Win32 {
uint32_t
GetWindowDpi(void *nativeWindow) noexcept
{
    return ::GetDpiForWindow(static_cast<HWND>(nativeWindow));
}

int32_t
ScaleWindowUiPixels(void *nativeWindow, int32_t logicalPixels) noexcept
{
    const uint32_t dpi = GetWindowDpi(nativeWindow);
    if (dpi == 0) {
        return logicalPixels;
    }

    return ::MulDiv(logicalPixels, static_cast<int>(dpi), USER_DEFAULT_SCREEN_DPI);
}

bool
ApplyWindowDpiChange(void *nativeWindow,
                     const Platform::ScreenRect &suggestedBounds,
                     bool fullscreen) noexcept
{
    RECT bounds{
        suggestedBounds.left, suggestedBounds.top, suggestedBounds.right, suggestedBounds.bottom};
    if (fullscreen) {
        // Use the suggested destination, since the HWND may still belong to its previous monitor
        // while WM_DPICHANGED is being handled. Monitor coordinates are already physical pixels.
        const HMONITOR monitor = ::MonitorFromRect(&bounds, MONITOR_DEFAULTTONEAREST);
        MONITORINFO monitorInfo{};
        monitorInfo.cbSize = sizeof(monitorInfo);
        if (!::GetMonitorInfoW(monitor, &monitorInfo)) {
            return false;
        }
        bounds = monitorInfo.rcMonitor;
    }

    return ::SetWindowPos(static_cast<HWND>(nativeWindow),
                          nullptr,
                          bounds.left,
                          bounds.top,
                          bounds.right - bounds.left,
                          bounds.bottom - bounds.top,
                          SWP_NOZORDER | SWP_NOACTIVATE) != FALSE;
}

} // namespace FractalShark::Win32

struct FractalShark::Platform::MappedFile::Impl {
    HANDLE file{INVALID_HANDLE_VALUE};
    HANDLE mapping{};
    uint8_t *data{};
    size_t size{};

    ~Impl()
    {
        if (data != nullptr) {
            ::UnmapViewOfFile(data);
        }
        if (mapping != nullptr) {
            ::CloseHandle(mapping);
        }
        if (file != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file);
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
    auto mapped = std::unique_ptr<MappedFile>(new MappedFile{});
    mapped->m_Impl->file = ::CreateFileW(path,
                                         GENERIC_READ | GENERIC_WRITE,
                                         FILE_SHARE_READ,
                                         nullptr,
                                         CREATE_ALWAYS,
                                         FILE_ATTRIBUTE_NORMAL,
                                         nullptr);
    if (mapped->m_Impl->file == INVALID_HANDLE_VALUE)
        return nullptr;

    LARGE_INTEGER size{};
    size.QuadPart = static_cast<LONGLONG>(bytes);
    if (!::SetFilePointerEx(mapped->m_Impl->file, size, nullptr, FILE_BEGIN) ||
        !::SetEndOfFile(mapped->m_Impl->file))
        return nullptr;

    mapped->m_Impl->mapping = ::CreateFileMappingW(
        mapped->m_Impl->file, nullptr, PAGE_READWRITE, size.HighPart, size.LowPart, nullptr);
    if (mapped->m_Impl->mapping == nullptr)
        return nullptr;
    mapped->m_Impl->data = static_cast<uint8_t *>(
        ::MapViewOfFile(mapped->m_Impl->mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0));
    if (mapped->m_Impl->data == nullptr)
        return nullptr;
    mapped->m_Impl->size = bytes;
    return mapped;
}

std::unique_ptr<FractalShark::Platform::MappedFile>
FractalShark::Platform::MappedFile::OpenRead(const wchar_t *path)
{
    if (path == nullptr)
        return nullptr;
    auto mapped = std::unique_ptr<MappedFile>(new MappedFile{});
    mapped->m_Impl->file = ::CreateFileW(path,
                                         GENERIC_READ,
                                         FILE_SHARE_READ | FILE_SHARE_WRITE,
                                         nullptr,
                                         OPEN_EXISTING,
                                         FILE_ATTRIBUTE_NORMAL,
                                         nullptr);
    if (mapped->m_Impl->file == INVALID_HANDLE_VALUE)
        return nullptr;
    LARGE_INTEGER size{};
    if (!::GetFileSizeEx(mapped->m_Impl->file, &size) || size.QuadPart <= 0)
        return nullptr;
    mapped->m_Impl->size = static_cast<size_t>(size.QuadPart);
    mapped->m_Impl->mapping =
        ::CreateFileMappingW(mapped->m_Impl->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapped->m_Impl->mapping == nullptr)
        return nullptr;
    mapped->m_Impl->data =
        static_cast<uint8_t *>(::MapViewOfFile(mapped->m_Impl->mapping, FILE_MAP_READ, 0, 0, 0));
    if (mapped->m_Impl->data == nullptr)
        return nullptr;
    return mapped;
}

uint8_t *
FractalShark::Platform::MappedFile::Data() noexcept
{
    return m_Impl->data;
}

const uint8_t *
FractalShark::Platform::MappedFile::Data() const noexcept
{
    return m_Impl->data;
}

size_t
FractalShark::Platform::MappedFile::Size() const noexcept
{
    return m_Impl->size;
}

bool
FractalShark::Platform::MappedFile::Flush() noexcept
{
    return m_Impl->data != nullptr && ::FlushViewOfFile(m_Impl->data, m_Impl->size) != FALSE &&
           ::FlushFileBuffers(m_Impl->file) != FALSE;
}

// =========================================================================
// File handle operations
// =========================================================================

void *
FractalShark::Platform::FileOpenDeleteOnClose(const wchar_t *path)
{
    HANDLE h = ::CreateFileW(path,
                             0, // no read or write access
                             FILE_SHARE_DELETE,
                             nullptr,
                             OPEN_EXISTING,
                             FILE_FLAG_DELETE_ON_CLOSE,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return FractalShark::Platform::InvalidHandle;
    }
    return static_cast<void *>(h);
}

void
FractalShark::Platform::FileClose(void *handle)
{
    if (handle && handle != FractalShark::Platform::InvalidHandle) {
        ::CloseHandle(static_cast<HANDLE>(handle));
    }
}

// =========================================================================
// System information
// =========================================================================

std::filesystem::path
FractalShark::Platform::ExecutablePath()
{
    // Grow on truncation rather than relying on the legacy MAX_PATH limit.
    std::vector<wchar_t> buffer(256);
    for (;;) {
        const DWORD length =
            ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            throw std::system_error(
                static_cast<int>(::GetLastError()), std::system_category(), "GetModuleFileNameW");
        }
        if (length < buffer.size()) {
            return std::filesystem::path(std::wstring(buffer.data(), length));
        }
        buffer.resize(buffer.size() * 2);
    }
}

size_t
FractalShark::Platform::SystemPageSize()
{
    SYSTEM_INFO si;
    ::GetSystemInfo(&si);
    return static_cast<size_t>(si.dwPageSize);
}

uint64_t
FractalShark::Platform::ProcessCommitChargeBytes()
{
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (::GetProcessMemoryInfo(
            ::GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.PagefileUsage);
    }
    return 0;
}

uint32_t
FractalShark::Platform::LogicalProcessorCount()
{
    SYSTEM_INFO si;
    ::GetSystemInfo(&si);
    return si.dwNumberOfProcessors;
}

bool
FractalShark::Platform::IsHyperthreadingEnabled()
{
    DWORD returnLength = 0;
    ::GetLogicalProcessorInformation(nullptr, &returnLength);
    if (::GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return false;
    }

    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buffer(
        returnLength / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!::GetLogicalProcessorInformation(buffer.data(), &returnLength)) {
        return false;
    }

    for (const auto &info : buffer) {
        if (info.Relationship == RelationProcessorCore) {
            if (info.ProcessorCore.Flags == LTP_PC_SMT) {
                return true;
            }
        }
    }
    return false;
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

    ::OutputDebugStringA(msg);
}

bool
FractalShark::Platform::IsDebuggerAttached()
{
    return ::IsDebuggerPresent() != FALSE;
}

void
FractalShark::Platform::DebugBreakpoint()
{
    __debugbreak();
}

[[noreturn]] void
FractalShark::Platform::FastFail(int code)
{
    __fastfail(static_cast<unsigned int>(code));
}

// =========================================================================
// Threading
// =========================================================================

void
FractalShark::Platform::SetCurrentThreadName(const wchar_t *name)
{
    ::SetThreadDescription(::GetCurrentThread(), name);
}

void
FractalShark::Platform::SleepMs(uint32_t ms)
{
    ::Sleep(static_cast<DWORD>(ms));
}

#undef YieldProcessor
#include <immintrin.h> // _mm_pause

void
FractalShark::Platform::YieldProcessor()
{
    _mm_pause();
}

int32_t
FractalShark::Platform::InterlockedCAS32(volatile int32_t *dest, int32_t exchange, int32_t comparand)
{
    return static_cast<int32_t>(
        ::InterlockedCompareExchange(reinterpret_cast<volatile LONG *>(dest), exchange, comparand));
}

void *
FractalShark::Platform::GetCurrentThreadHandle()
{
    return ::GetCurrentThread();
}

uint64_t
FractalShark::Platform::SetThreadAffinity(void *threadHandle, uint64_t mask)
{
    DWORD_PTR result =
        ::SetThreadAffinityMask(static_cast<HANDLE>(threadHandle), static_cast<DWORD_PTR>(mask));
    return static_cast<uint64_t>(result);
}

// =========================================================================
// Timing
// =========================================================================

uint64_t
FractalShark::Platform::HighResCounter()
{
    LARGE_INTEGER li;
    ::QueryPerformanceCounter(&li);
    return static_cast<uint64_t>(li.QuadPart);
}

uint64_t
FractalShark::Platform::HighResFrequency()
{
    LARGE_INTEGER li;
    ::QueryPerformanceFrequency(&li);
    return static_cast<uint64_t>(li.QuadPart);
}

// =========================================================================
// Keyboard / mouse input
// =========================================================================

bool
FractalShark::Platform::IsKeyDown(Key key)
{
    return (::GetAsyncKeyState(static_cast<int>(key)) & 0x8000) != 0;
}

FractalShark::Platform::ScreenPoint
FractalShark::Platform::GetCursorPosition()
{
    POINT pt{};
    ::GetCursorPos(&pt);
    return ScreenPoint{pt.x, pt.y};
}

// =========================================================================
// System heap
// =========================================================================

void *
FractalShark::Platform::SystemHeapAlloc(size_t bytes)
{
    return ::HeapAlloc(::GetProcessHeap(), 0, bytes);
}

void *
FractalShark::Platform::SystemHeapRealloc(void *ptr, size_t bytes)
{
    return ::HeapReAlloc(::GetProcessHeap(), 0, ptr, bytes);
}

void *
FractalShark::Platform::SystemHeapAllocZeroed(size_t bytes)
{
    return ::HeapAlloc(::GetProcessHeap(), HEAP_ZERO_MEMORY, bytes);
}

void
FractalShark::Platform::SystemHeapFree(void *ptr)
{
    ::HeapFree(::GetProcessHeap(), 0, ptr);
}

size_t
FractalShark::Platform::SystemHeapSize(const void *ptr)
{
    SIZE_T s = ::HeapSize(::GetProcessHeap(), 0, ptr);
    if (s == static_cast<SIZE_T>(-1)) {
        return 0;
    }
    return static_cast<size_t>(s);
}

// =========================================================================
// OS error codes
// =========================================================================

uint32_t
FractalShark::Platform::GetLastOSError()
{
    return ::GetLastError();
}

// =========================================================================
// Process / command line
// =========================================================================

const wchar_t *
FractalShark::Platform::GetCommandLineWide()
{
    return ::GetCommandLineW();
}

// =========================================================================
// Console
// =========================================================================

void
FractalShark::Platform::ClearConsole()
{
    HANDLE hOut = ::GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut == INVALID_HANDLE_VALUE) {
        return;
    }

    CONSOLE_SCREEN_BUFFER_INFO csbi{};
    if (!::GetConsoleScreenBufferInfo(hOut, &csbi)) {
        return;
    }

    const DWORD cells = static_cast<DWORD>(csbi.dwSize.X) * csbi.dwSize.Y;
    DWORD written = 0;
    const COORD home{0, 0};

    ::FillConsoleOutputCharacterA(hOut, ' ', cells, home, &written);
    ::FillConsoleOutputAttribute(hOut, csbi.wAttributes, cells, home, &written);
    ::SetConsoleCursorPosition(hOut, home);
}

bool
FractalShark::Platform::ConsoleKeyAvailable()
{
    return _kbhit() != 0;
}

int
FractalShark::Platform::ConsoleReadCharBlocking()
{
    return _getch();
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
    DWORD desiredAccess = 0;
    if (HasFileAccess(access, FileAccess::Read)) {
        desiredAccess |= GENERIC_READ;
    }
    if (HasFileAccess(access, FileAccess::Write)) {
        desiredAccess |= GENERIC_WRITE;
    }

    DWORD creationDisp = 0;
    switch (disposition) {
        case FileDisposition::OpenExisting:
            creationDisp = OPEN_EXISTING;
            break;
        case FileDisposition::OpenAlways:
            creationDisp = OPEN_ALWAYS;
            break;
        case FileDisposition::CreateAlways:
            creationDisp = CREATE_ALWAYS;
            break;
    }

    DWORD attributes = 0;
    DWORD shareMode = 0;

    if (HasFileFlag(flags, FileFlags::DeleteOnClose)) {
        attributes |= FILE_FLAG_DELETE_ON_CLOSE;
    }
    if (HasFileFlag(flags, FileFlags::Temporary)) {
        attributes |= FILE_ATTRIBUTE_TEMPORARY;
    }
    if (attributes == 0) {
        attributes = FILE_ATTRIBUTE_NORMAL;
    }
    if (HasFileFlag(flags, FileFlags::ShareRead)) {
        shareMode |= FILE_SHARE_READ;
    }

    HANDLE h = ::CreateFileW(path, desiredAccess, shareMode, nullptr, creationDisp, attributes, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return FractalShark::Platform::InvalidHandle;
    }
    return static_cast<void *>(h);
}

size_t
FractalShark::Platform::FileWrite(void *fileHandle, const void *data, size_t bytes)
{
    DWORD written = 0;
    if (!::WriteFile(
            static_cast<HANDLE>(fileHandle), data, static_cast<DWORD>(bytes), &written, nullptr)) {
        return 0;
    }
    return static_cast<size_t>(written);
}

bool
FractalShark::Platform::FileDelete(const wchar_t *path)
{
    return ::DeleteFileW(path) != FALSE;
}

bool
FractalShark::Platform::FileRename(const wchar_t *sourcePath,
                                   const wchar_t *destinationPath,
                                   bool replaceExisting)
{
    const DWORD flags = replaceExisting ? MOVEFILE_REPLACE_EXISTING : 0;
    return ::MoveFileExW(sourcePath, destinationPath, flags) != FALSE;
}

FractalShark::Platform::FilePublication
FractalShark::Platform::PublishFile(const wchar_t *sourcePath,
                                    const wchar_t *destinationPath,
                                    bool replaceExisting,
                                    std::error_code &error)
{
    error.clear();
    if (::MoveFileExW(sourcePath, destinationPath, replaceExisting ? MOVEFILE_REPLACE_EXISTING : 0)) {
        return FilePublication::Published;
    }
    const DWORD code = ::GetLastError();
    if (!replaceExisting && (code == ERROR_FILE_EXISTS || code == ERROR_ALREADY_EXISTS)) {
        return FilePublication::AlreadyExists;
    }
    error = std::error_code(static_cast<int>(code), std::system_category());
    return FilePublication::Failed;
}

std::optional<uint64_t>
FractalShark::Platform::FileSizeBytes(const wchar_t *path)
{
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!::GetFileAttributesExW(path, GetFileExInfoStandard, &fad)) {
        return std::nullopt;
    }
    if ((fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        return std::nullopt;
    }
    LARGE_INTEGER size;
    size.LowPart = fad.nFileSizeLow;
    size.HighPart = static_cast<LONG>(fad.nFileSizeHigh);
    return static_cast<uint64_t>(size.QuadPart);
}

std::span<const FractalShark::Platform::ImaginaFixtureInfo>
FractalShark::Platform::GetEmbeddedImaginaFixtureInfos()
{
    return FractalShark::Win32::kImaginaFixtureInfos;
}

std::optional<FractalShark::Platform::EmbeddedResourceView>
FractalShark::Platform::FindEmbeddedImaginaFixture(std::wstring_view name)
{
    for (const auto &entry : FractalShark::Win32::kImaginaResources) {
        if (entry.info.name != name) {
            continue;
        }

        auto hInst = ::GetModuleHandleW(nullptr);
        auto hRes = ::FindResourceW(hInst, MAKEINTRESOURCEW(entry.resourceId), L"SHARK_DATA");
        if (hRes == nullptr) {
            return std::nullopt;
        }

        auto hGlobal = ::LoadResource(hInst, hRes);
        if (hGlobal == nullptr) {
            return std::nullopt;
        }

        auto *resourceData = ::LockResource(hGlobal);
        if (resourceData == nullptr) {
            return std::nullopt;
        }

        const auto resourceSize = ::SizeofResource(hInst, hRes);
        if (resourceSize == 0) {
            return std::nullopt;
        }

        return EmbeddedResourceView{
            entry.info.name,
            std::span<const std::byte>{static_cast<const std::byte *>(resourceData),
                                       static_cast<size_t>(resourceSize)}};
    }

    return std::nullopt;
}

// =========================================================================
// Process information
// =========================================================================

uint64_t
FractalShark::Platform::CurrentProcessId()
{
    return static_cast<uint64_t>(::GetCurrentProcessId());
}

std::wstring
FractalShark::Platform::TempDirectoryPath()
{
    wchar_t buf[MAX_PATH + 1] = {};
    DWORD len = ::GetTempPathW(MAX_PATH, buf);
    if (len == 0 || len > MAX_PATH) {
        return L".\\";
    }
    return std::wstring(buf, len);
}

// =========================================================================
// System information (extended)
// =========================================================================

uint32_t
FractalShark::Platform::GetMemoryLoad()
{
    MEMORYSTATUSEX statex{};
    statex.dwLength = sizeof(statex);
    if (::GlobalMemoryStatusEx(&statex)) {
        return static_cast<uint32_t>(statex.dwMemoryLoad);
    }
    return 0;
}

// =========================================================================
// File system utilities
// =========================================================================

bool
FractalShark::Platform::DirectoryCreate(const wchar_t *path)
{
    if (::CreateDirectoryW(path, nullptr)) {
        return true;
    }
    return ::GetLastError() == ERROR_ALREADY_EXISTS && DirectoryExists(path);
}

bool
FractalShark::Platform::DirectoryExists(const wchar_t *path)
{
    DWORD attr = ::GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool
FractalShark::Platform::DirectoryRemoveRecursive(const wchar_t *path)
{
    // SHFileOperationW requires a double-null-terminated string.
    size_t len = wcslen(path);
    std::vector<wchar_t> from(len + 2, L'\0');
    wcsncpy_s(from.data(), from.size(), path, len);

    SHFILEOPSTRUCTW fileOp{};
    fileOp.wFunc = FO_DELETE;
    fileOp.pFrom = from.data();
    fileOp.fFlags = FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT;

    return ::SHFileOperationW(&fileOp) == 0;
}

// =========================================================================
// UI helpers
// =========================================================================

void
FractalShark::Platform::ShowWarning(const wchar_t *message)
{
    ::MessageBoxW(nullptr, message, L"Warning", MB_OK | MB_APPLMODAL | MB_ICONWARNING);
}

bool
FractalShark::Platform::SetClipboardText(std::string_view text)
{
    // Portable callers provide UTF-8. Publish Unicode text so shell commands
    // containing non-ASCII executable and output paths survive clipboard paste.
    const auto wideText = FractalShark::Platform::Utf8ToWide(text);
    const size_t bytes = (wideText.size() + 1) * sizeof(wchar_t);
    // EmptyClipboard assigns ownership to this window. Use the active dialog when copying from it.
    if (!::OpenClipboard(::GetActiveWindow())) {
        return false;
    }

    struct ClipboardSession {
        ~ClipboardSession() { ::CloseClipboard(); }
    } session;
    if (!::EmptyClipboard())
        return false;

    // Windows takes ownership only after successful publication.
    std::unique_ptr<std::remove_pointer_t<HGLOBAL>, decltype(&::GlobalFree)> textHandle{
        ::GlobalAlloc(GMEM_MOVEABLE, bytes), &::GlobalFree};
    if (!textHandle)
        return false;
    auto *clipboardBytes = ::GlobalLock(textHandle.get());
    if (!clipboardBytes)
        return false;
    std::memcpy(clipboardBytes, wideText.c_str(), bytes);
    ::GlobalUnlock(textHandle.get());
    if (!::SetClipboardData(CF_UNICODETEXT, textHandle.get()))
        return false;
    textHandle.release();
    return true;
}

void
FractalShark::Platform::PumpUIEvents()
{
    MSG msg;
    ::PeekMessageW(&msg, nullptr, 0, 0, PM_NOREMOVE);
}

std::string
FractalShark::Platform::WideToUtf8(std::wstring_view text)
{
    if (text.empty()) {
        return {};
    }
    if (text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("UTF-16 path exceeds conversion limits");
    }
    const int length = static_cast<int>(text.size());
    const int bytes = ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), length, nullptr, 0, nullptr, nullptr);
    if (bytes == 0) {
        throw std::invalid_argument("invalid UTF-16 path");
    }
    std::string result(static_cast<size_t>(bytes), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), length, result.data(), bytes, nullptr, nullptr);
    return result;
}

std::wstring
FractalShark::Platform::Utf8ToWide(std::string_view text)
{
    if (text.empty()) {
        return {};
    }
    if (text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return {};
    }

    const int textLength = static_cast<int>(text.size());
    int wideLength =
        ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), textLength, nullptr, 0);
    if (wideLength <= 0) {
        std::wstring fallback;
        fallback.reserve(text.size());
        for (char ch : text) {
            fallback.push_back(static_cast<unsigned char>(ch));
        }
        return fallback;
    }

    std::wstring result(static_cast<size_t>(wideLength), L'\0');
    ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), textLength, result.data(), wideLength);
    return result;
}

namespace FractalShark::Platform {
const char *
PlatformName() noexcept
{
    return "windows";
}
std::filesystem::path
ToFsPath(const std::wstring &s)
{
    return std::filesystem::path(s);
}
std::wstring
FromFsPath(const std::filesystem::path &path)
{
    return path.wstring();
}
void *
AlignedAlloc(size_t size, size_t alignment)
{
    return _aligned_malloc(size, alignment);
}
void
AlignedFree(void *ptr)
{
    _aligned_free(ptr);
}
std::string
OutputPathKey(const std::filesystem::path &path)
{
    auto key = path.lexically_normal().string();
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return key;
}
std::optional<std::string>
EnvironmentVariable(const char *name)
{
    size_t length{};
    if (getenv_s(&length, nullptr, 0, name) || !length)
        return std::nullopt;
    std::string value(length, '\0');
    if (getenv_s(&length, value.data(), value.size(), name) || !length)
        return std::nullopt;
    value.resize(length - 1);
    return value;
}
std::tm
LocalTime(std::time_t timestamp)
{
    std::tm result{};
    localtime_s(&result, &timestamp);
    return result;
}
} // namespace FractalShark::Platform
