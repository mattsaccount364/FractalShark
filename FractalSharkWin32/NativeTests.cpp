#include "Environment.h"
#include "FractalSharkTest/NativeTestSupport.h"
#include "FractalSharkTest/TestFramework.h"
#include "Vectors.h"
#include <cstdlib>
#include <malloc.h>

namespace FractalShark::Tests {
void
CheckTemporaryBacking(const std::wstring &path)
{
    ASSERT_TRUE(FractalShark::Platform::FileSizeBytes(path.c_str()).has_value());
}
void
CheckHeapBacking(const HeapBackingDiagnostics &diag)
{
    ASSERT_TRUE(FractalShark::Platform::FileSizeBytes(diag.Filename).has_value());
}

TEST(HeapWindowsAlignedAllocCompatibility)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t Size = 524336;

    void *ptr = _aligned_malloc(Size, Alignment);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, Alignment));
    HeapTestAssertHeapOwned(ptr);
    ASSERT_TRUE(_aligned_msize(ptr, Alignment, 0) >= Size);
    HeapTestFillBytes(ptr, Size, 0x81);
    HeapTestAssertBytes(ptr, Size, 0x81);
    _aligned_free(ptr);
}
} // namespace FractalShark::Tests
