#include "NativeTestSupport.h"
#include "TestFramework.h"

#include "heap_allocator/include/HeapCpp.h"

#include <array>
#include <barrier>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

namespace FractalShark {

extern "C" void *aligned_alloc(size_t alignment, size_t size);

void *CppAlignedMalloc(size_t size, size_t alignment);
void *CppAlignedRealloc(void *ptr, size_t newUserSize, size_t alignment, bool zeroNew);

} // namespace FractalShark

namespace FractalShark::Tests {

constexpr size_t TailCanaryBytes = 2 * sizeof(uint64_t);

size_t
HeapTestExpectedActualSize(size_t requestedSize)
{
    return (requestedSize + TailCanaryBytes + HeapAlignment - 1) & ~(HeapAlignment - 1);
}

bool
HeapTestIsAligned(const void *ptr, size_t alignment)
{
    return (reinterpret_cast<uintptr_t>(ptr) % alignment) == 0;
}

void
HeapTestAssertHeapOwned(const void *ptr)
{
    ASSERT_TRUE(GlobalHeap().OwnsPointer(ptr));
}

void
HeapTestFillBytes(void *ptr, size_t size, unsigned char value)
{
    std::memset(ptr, value, size);
}

void
HeapTestAssertBytes(const void *ptr, size_t size, unsigned char value)
{
    const auto *bytes = static_cast<const unsigned char *>(ptr);
    for (size_t i = 0; i < size; ++i) {
        ASSERT_EQ(bytes[i], value);
    }
}

TEST(HeapAllocationCountDuringCoalescing)
{
    // Repeat the exit diagnostic while a second caller splits and rejoins
    // adjacent blocks. Stable live allocations guarantee a lower bound even
    // if the two threads make progress at completely different rates.
    constexpr size_t liveBlocks = 32;
    constexpr size_t rounds = 64;
    auto &heap = GlobalHeap();
    std::array<void *, liveBlocks> live{};
    for (auto &entry : live)
        entry = heap.Allocate(128);

    std::barrier start{2};
    std::jthread writer([&] {
        for (size_t i = 0; i < rounds; ++i) {
            start.arrive_and_wait();
            auto *a = heap.Allocate(256);
            auto *b = heap.Allocate(512);
            heap.Deallocate(a);
            heap.Deallocate(b);
        }
    });
    bool valid = true;
    for (size_t i = 0; i < rounds; ++i) {
        start.arrive_and_wait();
        valid &= heap.CountAllocations() >= liveBlocks;
    }
    writer.join();
    for (auto *entry : live)
        heap.Deallocate(entry);
    ASSERT_TRUE(valid);
}

TEST(HeapCAllocationApisUseGlobalHeap)
{
    void *ptr = std::malloc(123);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, 64));
    HeapTestAssertHeapOwned(ptr);
    HeapTestFillBytes(ptr, 123, 0x33);

    void *reallocPtr = std::realloc(ptr, 512);
    ASSERT_TRUE(reallocPtr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(reallocPtr, 64));
    HeapTestAssertHeapOwned(reallocPtr);
    HeapTestAssertBytes(reallocPtr, 123, 0x33);
    std::free(reallocPtr);

    auto *callocPtr = static_cast<unsigned char *>(std::calloc(17, 11));
    ASSERT_TRUE(callocPtr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(callocPtr, 64));
    HeapTestAssertHeapOwned(callocPtr);
    HeapTestAssertBytes(callocPtr, 17 * 11, 0);
    std::free(callocPtr);
}

TEST(HeapAllocationDiagnosticsDescribeTailCanary)
{
    constexpr size_t Size = 123;
    void *ptr = std::malloc(Size);
    ASSERT_TRUE(ptr != nullptr);

    const HeapAllocationDiagnostics diagnostics = GlobalHeap().GetAllocationDiagnostics(ptr);
    ASSERT_TRUE(diagnostics.ReturnedUser == ptr);
    ASSERT_EQ(diagnostics.RequestedSize, Size);
    ASSERT_TRUE(diagnostics.ReturnedActualSize >= HeapTestExpectedActualSize(Size));
    ASSERT_EQ(diagnostics.ReturnedActualSize % HeapAlignment, size_t{0});
    ASSERT_TRUE(diagnostics.ReturnedCanary ==
                static_cast<char *>(ptr) + diagnostics.ReturnedActualSize - TailCanaryBytes);
    ASSERT_TRUE(diagnostics.BackingUser == ptr);
    ASSERT_EQ(diagnostics.BackingActualSize, diagnostics.ReturnedActualSize);
    ASSERT_TRUE(diagnostics.BackingCanary == diagnostics.ReturnedCanary);
    ASSERT_TRUE(diagnostics.AllocationSequence != 0);

    const auto *canary = static_cast<const uint64_t *>(diagnostics.ReturnedCanary);
    ASSERT_EQ(canary[0], node_t::Magic);
    ASSERT_EQ(canary[1], node_t::Magic);
    std::free(ptr);
}

TEST(HeapAlignedAllocationDiagnosticsDescribeBothTailCanaries)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t Size = 4093;
    void *ptr = CppAlignedMalloc(Size, Alignment);
    ASSERT_TRUE(ptr != nullptr);

    const HeapAllocationDiagnostics diagnostics = GlobalHeap().GetAllocationDiagnostics(ptr);
    ASSERT_TRUE(diagnostics.ReturnedUser == ptr);
    ASSERT_EQ(diagnostics.RequestedSize, Size);
    ASSERT_TRUE(diagnostics.ReturnedActualSize >= HeapTestExpectedActualSize(Size));
    ASSERT_EQ(diagnostics.ReturnedActualSize % HeapAlignment, size_t{0});
    ASSERT_TRUE(diagnostics.ReturnedCanary ==
                static_cast<char *>(ptr) + diagnostics.ReturnedActualSize - TailCanaryBytes);
    ASSERT_TRUE(diagnostics.BackingActualSize >= diagnostics.ReturnedActualSize);
    ASSERT_EQ(diagnostics.BackingActualSize % HeapAlignment, size_t{0});
    ASSERT_TRUE(diagnostics.BackingCanary == static_cast<char *>(diagnostics.BackingUser) +
                                                 diagnostics.BackingActualSize - TailCanaryBytes);
    ASSERT_TRUE(diagnostics.AllocationSequence != 0);

    const auto *returnedCanary = static_cast<const uint64_t *>(diagnostics.ReturnedCanary);
    const auto *backingCanary = static_cast<const uint64_t *>(diagnostics.BackingCanary);
    ASSERT_EQ(returnedCanary[0], node_t::Magic);
    ASSERT_EQ(returnedCanary[1], node_t::Magic);
    ASSERT_EQ(backingCanary[0], node_t::Magic);
    ASSERT_EQ(backingCanary[1], node_t::Magic);
    std::free(ptr);
}

TEST(HeapAlignedAllocSupportsLargeNonMultipleSize)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t Size = 524336;

    void *ptr = aligned_alloc(Alignment, Size);

    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, Alignment));
    HeapTestAssertHeapOwned(ptr);
    HeapTestFillBytes(ptr, Size, 0x5A);
    HeapTestAssertBytes(ptr, Size, 0x5A);

    std::free(ptr);
}

TEST(HeapAlignedNewSupportsLargeAlignment)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t Size = 524336;

    void *ptr = ::operator new(Size, std::align_val_t{Alignment});
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, Alignment));
    HeapTestAssertHeapOwned(ptr);
    HeapTestFillBytes(ptr, Size, 0xA5);
    HeapTestAssertBytes(ptr, Size, 0xA5);
    ::operator delete(ptr, std::align_val_t{Alignment});
}

TEST(HeapMultipleOverAlignedAllocationsFreeInMixedOrder)
{
    void *p128 = aligned_alloc(128, 257);
    void *p256 = aligned_alloc(256, 4097);
    void *p4096 = aligned_alloc(4096, 524336);
    void *p65536 = aligned_alloc(65536, 777);
    void *normal = std::malloc(333);

    ASSERT_TRUE(p128 != nullptr);
    ASSERT_TRUE(p256 != nullptr);
    ASSERT_TRUE(p4096 != nullptr);
    ASSERT_TRUE(p65536 != nullptr);
    ASSERT_TRUE(normal != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(p128, 128));
    ASSERT_TRUE(HeapTestIsAligned(p256, 256));
    ASSERT_TRUE(HeapTestIsAligned(p4096, 4096));
    ASSERT_TRUE(HeapTestIsAligned(p65536, 65536));
    ASSERT_TRUE(HeapTestIsAligned(normal, 64));
    HeapTestAssertHeapOwned(p128);
    HeapTestAssertHeapOwned(p256);
    HeapTestAssertHeapOwned(p4096);
    HeapTestAssertHeapOwned(p65536);
    HeapTestAssertHeapOwned(normal);

    std::free(p4096);
    std::free(normal);
    std::free(p128);
    std::free(p65536);
    std::free(p256);
}

TEST(HeapReallocCopiesOverAlignedAllocation)
{
    constexpr size_t Alignment = 4096;
    constexpr size_t OldSize = 4093;
    constexpr size_t NewSize = 9000;

    void *ptr = CppAlignedMalloc(OldSize, Alignment);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(ptr, Alignment));
    HeapTestAssertHeapOwned(ptr);
    HeapTestFillBytes(ptr, OldSize, 0xC3);

    void *newPtr = CppAlignedRealloc(ptr, NewSize, Alignment, false);
    ASSERT_TRUE(newPtr != nullptr);
    ASSERT_TRUE(HeapTestIsAligned(newPtr, Alignment));
    HeapTestAssertHeapOwned(newPtr);
    HeapTestAssertBytes(newPtr, OldSize, 0xC3);

    std::free(newPtr);
}

} // namespace FractalShark::Tests
