#include "DesktopIntegration.h"
#include "Environment.h"
#include "FractalSharkTest/MovieTestDirectory.h"
#include "FractalSharkTest/NativeTestSupport.h"
#include "FractalSharkTest/TestFramework.h"
#include "MovieCommandExport.h"
#include "Vectors.h"
#include <cstdlib>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace FractalShark::Tests {
void
CheckTemporaryBacking(const std::wstring &path)
{
    ASSERT_FALSE(FractalShark::Platform::FileSizeBytes(path.c_str()).has_value());
}
void
CheckHeapBacking(const HeapBackingDiagnostics &diag)
{
    ASSERT_FALSE(FractalShark::Platform::FileSizeBytes(diag.Filename).has_value());

    struct stat st{};
    ASSERT_EQ(fstat(static_cast<int>(diag.FileHandle), &st), 0);
    ASSERT_TRUE(S_ISREG(st.st_mode));
    ASSERT_TRUE(static_cast<uint64_t>(st.st_size) >= diag.CapacityBytes);
}

TEST(HeapPosixMemalignCompatibility)
{
    void *ptr = nullptr;
    ASSERT_EQ(posix_memalign(&ptr, 4096, 4093), 0);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, 4096));
    HeapTestAssertHeapOwned(ptr);
    HeapTestFillBytes(ptr, 4093, 0x81);
    HeapTestAssertBytes(ptr, 4093, 0x81);
    std::free(ptr);
}
namespace {
std::string
WideAsciiToNarrow(const std::wstring &path)
{
    std::string result;
    result.reserve(path.size());
    for (wchar_t ch : path) {
        result.push_back(static_cast<char>(ch));
    }
    return result;
}

uint64_t
AllocatedBytesForPath(const std::wstring &path)
{
    struct stat st{};
    const std::string narrowPath = WideAsciiToNarrow(path);
    if (stat(narrowPath.c_str(), &st) != 0) {
        return UINT64_MAX;
    }

    return static_cast<uint64_t>(st.st_blocks) * 512u;
}
} // namespace
// Use the process working directory, which may be a Windows-mounted
// filesystem under WSL. The heap uses exactly this unnamed temporary
// path before main. The descriptor must still refer to the live mapping
// when a different filesystem was needed to reserve the sparse view.
TEST(GrowableVector_UnnamedTemporaryBacking)
{
    constexpr size_t viewBytes = 8 * 1024 * 1024;
    GrowableVector<uint8_t> vec(AddPointOptions::EnableWithoutSave, L"", viewBytes);
    vec.MutableResize(4096);
    const auto fd = static_cast<int>(vec.GetFileHandleForDiagnostics());
    struct stat info{};
    ASSERT_EQ(fstat(fd, &info), 0);
    ASSERT_TRUE(S_ISREG(info.st_mode));
    ASSERT_EQ(static_cast<size_t>(info.st_size), viewBytes);
    ASSERT_FALSE(FractalShark::Platform::FileSizeBytes(vec.GetFilenameForDiagnostics()).has_value());

    auto *data = vec.GetData();
    ASSERT_TRUE(data != nullptr);
    vec.MutableResize(viewBytes);
    ASSERT_TRUE(vec.GetData() == data);
    vec[viewBytes - 1] = 0xA5;
    uint8_t value{};
    ASSERT_EQ(pread(fd, &value, sizeof(value), static_cast<off_t>(viewBytes - 1)), ssize_t{1});
    ASSERT_EQ(value, uint8_t{0xA5});
}

// ---------------------------------------------------------------------------
// Linux sparse files should report a large logical size without allocating
// matching disk blocks until mapped pages are actually written.
// ---------------------------------------------------------------------------
TEST(GrowableVector_LinuxSparseFileConsumesBlocksOnlyWhenWritten)
{
    const std::wstring path = MakeVectorTestPath("sparse_blocks");
    FractalShark::Platform::FileDelete(path.c_str());

    constexpr size_t ReserveBytes = 128ull * 1024ull * 1024ull;

    {
        GrowableVector<uint8_t> vec(AddPointOptions::EnableWithSave, path.c_str(), ReserveBytes);
        vec.MutableResize(ReserveBytes);

        auto logicalSize = FractalShark::Platform::FileSizeBytes(path.c_str());
        ASSERT_TRUE(logicalSize.has_value());
        ASSERT_EQ(static_cast<size_t>(*logicalSize), ReserveBytes);

        const uint64_t allocatedBefore = AllocatedBytesForPath(path);
        ASSERT_NE(allocatedBefore, UINT64_MAX);
        ASSERT_TRUE(allocatedBefore < 1024ull * 1024ull);

        const size_t pageSize = FractalShark::Platform::SystemPageSize();
        vec[0] = 0x11;
        vec[ReserveBytes - pageSize] = 0x22;

        ASSERT_EQ(msync(vec.GetData(), pageSize, MS_SYNC), 0);
        ASSERT_EQ(msync(vec.GetData() + ReserveBytes - pageSize, pageSize, MS_SYNC), 0);

        const uint64_t allocatedAfter = AllocatedBytesForPath(path);
        ASSERT_NE(allocatedAfter, UINT64_MAX);
        ASSERT_TRUE(allocatedAfter >= allocatedBefore);
        ASSERT_TRUE(allocatedAfter < 16ull * 1024ull * 1024ull);
    }

    FractalShark::Platform::FileDelete(path.c_str());
}

// ---------------------------------------------------------------------------

TEST(MovieExport_ClipboardFailuresPreserveManualCopyRecovery)
{
    struct ClipboardRegistration {
        bool Throw = false;
        bool Accept = false;
        std::string Text;

        static bool
        Set(void *context, std::string_view text)
        {
            auto &registration = *static_cast<ClipboardRegistration *>(context);
            if (registration.Throw) {
                throw FractalSharkSeriousException("Simulated clipboard ownership failure");
            }
            registration.Text = text;
            return registration.Accept;
        }
        ClipboardRegistration() { Linux::RegisterClipboardTextSetter(Set, this); }
        ~ClipboardRegistration() { Linux::UnregisterClipboardTextSetter(Set, this); }
    } clipboard;
    MovieTestDirectory directory;
    const auto output = FractalShark::BuildMovieCommandExport(
        directory.Path / "clipboard.ini", "cli", FractalShark::MovieCommandShell::Posix);
    const std::string configuration =
        "[movie]\ncenter-x=0\ncenter-y=0\nzoom=1\nzoom-per-frame=1.01\niterations=64\n";
    FractalShark::SaveMovieConfiguration(output, {configuration, {}});
    const auto saved = FractalShark::Cli::ReadMovieText(output.ConfigurationPath);
    ASSERT_FALSE(FractalShark::CopyMovieCommandToClipboard(output));
    clipboard.Throw = true;
    ASSERT_FALSE(FractalShark::CopyMovieCommandToClipboard(output));
    ASSERT_EQ(FractalShark::Cli::ReadMovieText(output.ConfigurationPath), saved);
    clipboard.Throw = false;
    clipboard.Accept = true;
    ASSERT_TRUE(FractalShark::CopyMovieCommandToClipboard(output));
    ASSERT_EQ(clipboard.Text, output.Command);
}
} // namespace FractalShark::Tests
