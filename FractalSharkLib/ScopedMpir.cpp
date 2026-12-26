#include "stdafx.h"

#include "Environment.h"
#include "HighPrecision.h"
#include "ScopedMpir.h"
#include "Vectors.h"

#include <algorithm>
#include <cstring>
#include <new>

namespace FractalShark {

thread_local std::unique_ptr<MPIRBoundedAllocator::Arena> MPIRBoundedAllocator::m_Arena;
thread_local uint8_t *MPIRBoundedAllocator::AllocatedEnd[NumBlocks];
thread_local size_t MPIRBoundedAllocator::AllocatedIndex = 0;
thread_local size_t MPIRBoundedAllocator::AllocationsAndFrees[NumBlocks];
std::atomic<size_t> MPIRBoundedAllocator::MaxAllocatedDebug = 0;
void *(*MPIRBoundedAllocator::s_ExistingMalloc)(size_t) = nullptr;
void *(*MPIRBoundedAllocator::s_ExistingRealloc)(void *, size_t, size_t) = nullptr;
void (*MPIRBoundedAllocator::s_ExistingFree)(void *, size_t) = nullptr;
thread_local bool MPIRBoundedAllocator::TlsInitialized = false;
bool MPIRBumpAllocator::InstalledBumpAllocator = false;

static constexpr bool DebugInstrument = false;

MPIRBoundedAllocator::MPIRBoundedAllocator() : ExistingMalloc{}, ExistingRealloc{}, ExistingFree{} {}

MPIRBoundedAllocator::~MPIRBoundedAllocator()
{
    if (ExistingMalloc == nullptr) {
        return;
    }

    mp_set_memory_functions(ExistingMalloc, ExistingRealloc, ExistingFree);
}

bool
MPIRBumpAllocator::IsBumpAllocatorInstalled()
{
    return InstalledBumpAllocator;
}

void
MPIRBoundedAllocator::InitScopedAllocators()
{
    mp_get_memory_functions(&ExistingMalloc, &ExistingRealloc, &ExistingFree);

    s_ExistingMalloc = ExistingMalloc;
    s_ExistingRealloc = ExistingRealloc;
    s_ExistingFree = ExistingFree;

    mp_set_memory_functions(NewMalloc, NewRealloc, NewFree);
}

void
MPIRBoundedAllocator::InitTls()
{
    // Allocate outside MPIR callbacks. If storage is unavailable the
    // existing unbound-thread path uses the original heap hooks instead.
    if (!m_Arena) {
        m_Arena.reset(new (std::nothrow) Arena);
        if (!m_Arena)
            return;
    }
    std::memset(m_Arena->Blocks, 0, sizeof(m_Arena->Blocks));
    memset(AllocationsAndFrees, 0, sizeof(AllocationsAndFrees));
    AllocatedIndex = 0;

    for (size_t i = 0; i < NumBlocks; i++) {
        AllocatedEnd[i] = &m_Arena->Blocks[i][BytesPerBlock];
    }

    TlsInitialized = true;
}

void
MPIRBoundedAllocator::ShutdownTls()
{
    // If there are any allocations left, we have a memory leak.
    if constexpr (DebugInstrument) {
        for (size_t i = 0; i < NumBlocks; i++) {
            if (AllocationsAndFrees[i] != 0) {
                FractalShark::Platform::DebugBreakpoint();
            }
        }
    }

    TlsInitialized = false;
}

void *
MPIRBoundedAllocator::NewMalloc(size_t size)
{
    // The TLS arena is a fast path, not a precision limit. A several-million-
    // digit coordinate needs individual MPIR values larger than one block.
    // Such allocations must retain ordinary heap ownership, which NewFree
    // already recognizes, rather than underflow a block or spin on exhaustion.
    if (!TlsInitialized || size > BytesPerBlock) {
        return s_ExistingMalloc(size);
    }

    const auto allocateInCurrentBlock = [&]() -> void * {
        constexpr uintptr_t AlignmentBytes = 64;
        const auto begin = reinterpret_cast<uintptr_t>(&m_Arena->Blocks[AllocatedIndex][0]);
        const auto end = reinterpret_cast<uintptr_t>(AllocatedEnd[AllocatedIndex]);
        // Check integer byte counts before subtracting: pointer arithmetic
        // outside the arena would itself be undefined, even if checked later.
        if (size > end - begin) {
            return nullptr;
        }
        const auto address = (end - size) & ~(AlignmentBytes - 1);
        if (address < begin) {
            return nullptr;
        }
        auto *newPtr = reinterpret_cast<uint8_t *>(address);
        AllocationsAndFrees[AllocatedIndex]++;
        AllocatedEnd[AllocatedIndex] = newPtr;

        if constexpr (DebugInstrument) {
            // This all is a bit overkill but at least it's guaranteed to work.
            // Keeps track of maximum allocations required.
            for (;;) {
                auto oldVal = MaxAllocatedDebug.load(std::memory_order_seq_cst);
                if (AllocationsAndFrees[AllocatedIndex] > oldVal) {
                    auto result = MaxAllocatedDebug.compare_exchange_weak(
                        oldVal, AllocationsAndFrees[AllocatedIndex], std::memory_order_seq_cst);

                    if (result) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        return newPtr;
    };

    if (void *result = allocateInCurrentBlock()) {
        return result;
    }
    // Inspect each block once. More simultaneous live values than the original
    // four-block assumption permits are valid and fall back to the same heap.
    for (size_t inspected = 0; inspected < NumBlocks; ++inspected) {
        AllocatedIndex = (AllocatedIndex + 1) % NumBlocks;
        if (AllocationsAndFrees[AllocatedIndex] == 0) {
            AllocatedEnd[AllocatedIndex] = &m_Arena->Blocks[AllocatedIndex][BytesPerBlock];
            if (void *result = allocateInCurrentBlock()) {
                return result;
            }
        }
    }
    return s_ExistingMalloc(size);
}

void *
MPIRBoundedAllocator::NewRealloc(void *ptr, size_t oldSize, size_t newSize)
{
    if (!TlsInitialized)
        return s_ExistingRealloc(ptr, oldSize, newSize);
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto begin = reinterpret_cast<uintptr_t>(&m_Arena->Blocks[0][0]);
    const auto end = begin + sizeof(m_Arena->Blocks);
    if (address < begin || address >= end) {
        return s_ExistingRealloc(ptr, oldSize, newSize);
    }

    // MPIR may grow a bounded allocation beyond the arena's block size. Move
    // it through the allocation/free dispatchers so heap and TLS ownership
    // remain correct in both directions, preserving the existing payload.
    void *result = NewMalloc(newSize);
    if (result != nullptr) {
        std::memcpy(result, ptr, std::min(oldSize, newSize));
        NewFree(ptr, oldSize);
    }
    return result;
}

void
MPIRBoundedAllocator::NewFree(void *ptr, size_t size)
{
    if (!TlsInitialized) {
        s_ExistingFree(ptr, size);
        return;
    }
    // Check whether ptr belongs to this thread's arena.
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto base = reinterpret_cast<uintptr_t>(&m_Arena->Blocks[0][0]);

    if (address < base || address - base >= sizeof(m_Arena->Blocks)) {
        s_ExistingFree(ptr, size);
        return;
    }

    // Find offset relative to base of Allocated:
    const auto offset = address - base;

    // Find index of Allocated:
    const size_t index = offset / BytesPerBlock;

    if constexpr (DebugInstrument) {
        if (index >= NumBlocks) {
            FractalShark::Platform::DebugBreakpoint();
        }

        if (AllocationsAndFrees[index] == 0) {
            FractalShark::Platform::DebugBreakpoint();
        }
    }

    --AllocationsAndFrees[index];
}

//////////////////////////////////////////////////////////////////////////

ThreadMemory::ThreadMemory()
    : m_Bump{std::make_unique<GrowableVector<uint8_t>>(AddPointOptions::EnableWithoutSave, L"")},
      m_FreedMemory{}, m_FreedMemorySize{}
{
}

void *
ThreadMemory::Allocate(size_t size)
{
    // Search the list in reverse order, so we find the most recently freed memory first.
    for (size_t i = m_FreedMemory.size(); i-- > 0;) {
        if (m_FreedMemorySize[i] >= size) {
            void *ptr = m_FreedMemory[i];
            m_FreedMemory.erase(m_FreedMemory.begin() + i);
            m_FreedMemorySize.erase(m_FreedMemorySize.begin() + i);
            return ptr;
        }
    }

    // Round up size to nearest 64-byte multiple
    size = (size + 63) & ~63;
    m_Bump->GrowVectorIfNeeded();
    m_Bump->MutableResize(m_Bump->GetSize() + size);
    return m_Bump->GetData() + m_Bump->GetSize() - size;
}

void
ThreadMemory::Free(void *ptr, size_t size)
{
    // Note: stores the pointer and size in a vector, so that we can reuse it later.
    static constexpr size_t maxFreedMemory = 4;
    size_t alignedSize = (size + 63) & ~63;
    if (m_FreedMemory.size() >= maxFreedMemory) {
        // Erase the first element and push the new one.
        m_FreedMemory.erase(m_FreedMemory.begin());
        m_FreedMemorySize.erase(m_FreedMemorySize.begin());
    }

    if (ptr != nullptr) {
        m_FreedMemory.push_back(ptr);
        m_FreedMemorySize.push_back(alignedSize);
    }
}

std::atomic<size_t> MPIRBumpAllocator::MaxAllocatedDebug = 0;
std::unique_ptr<ThreadMemory> MPIRBumpAllocator::m_Allocated[NumAllocators];
thread_local uint64_t MPIRBumpAllocator::m_ThreadIndex;
std::atomic<uint64_t> MPIRBumpAllocator::m_MaxIndex = 0;
void *(*MPIRBumpAllocator::s_ExistingMalloc)(size_t) = nullptr;
void *(*MPIRBumpAllocator::s_ExistingRealloc)(void *, size_t, size_t) = nullptr;
void (*MPIRBumpAllocator::s_ExistingFree)(void *, size_t) = nullptr;
thread_local bool MPIRBumpAllocator::TlsInitialized = false;

MPIRBumpAllocator::MPIRBumpAllocator() : ExistingMalloc{}, ExistingRealloc{}, ExistingFree{} {}

MPIRBumpAllocator::~MPIRBumpAllocator()
{
    if (ExistingMalloc == nullptr) {
        return;
    }

    mp_set_memory_functions(ExistingMalloc, ExistingRealloc, ExistingFree);

    for (size_t i = 0; i < NumAllocators; i++) {
        m_Allocated[i].reset();
    }

    InstalledBumpAllocator = false;
}

void
MPIRBumpAllocator::InitScopedAllocators()
{
    mp_get_memory_functions(&ExistingMalloc, &ExistingRealloc, &ExistingFree);

    s_ExistingMalloc = ExistingMalloc;
    s_ExistingRealloc = ExistingRealloc;
    s_ExistingFree = ExistingFree;

    mp_set_memory_functions(NewMalloc, NewRealloc, NewFree);

    InstalledBumpAllocator = true;

    // Note: initialize m_MaxIndex to 1 so that the first thread to call InitTls will get index 1.
    // That way, if a thread doesn't call InitTls, it will get index 0, and it will AV
    // if it tries to use the allocator. This is a good thing, because it means that
    // we will catch the error early, rather than having it silently corrupt memory.
    m_MaxIndex = 1;
    m_ThreadIndex = 0;

    // Initialize all the allocators except at index 0.
    // Index 0 is left uninitialized so that we can catch errors if a thread doesn't call InitTls.
    m_Allocated[0] = nullptr;
    for (size_t i = 1; i < NumAllocators; i++) {
        m_Allocated[i] = std::make_unique<ThreadMemory>();
    }
}

void
MPIRBumpAllocator::InitTls()
{
    // Atomically increment m_MaxIndex and use the result as the index for this thread.
    // Returns the previous value of m_MaxIndex.
    m_ThreadIndex = m_MaxIndex.fetch_add(1, std::memory_order_seq_cst);
    TlsInitialized = true;
}

void
MPIRBumpAllocator::ShutdownTls()
{
    // Can we really check for leaks here given how we're using it?
    // Whatever.  Be careful LOLZ

    TlsInitialized = false;
    m_Allocated[m_ThreadIndex].reset();
}

std::unique_ptr<ThreadMemory>
MPIRBumpAllocator::GetAllocated(size_t index)
{
    return std::move(m_Allocated[index]);
}

size_t
MPIRBumpAllocator::GetAllocatorIndex()
{
    return m_ThreadIndex;
}

void *
MPIRBumpAllocator::NewMalloc(size_t size)
{
    if (!TlsInitialized) {
        return s_ExistingMalloc(size);
    }

    auto &curAllocator = *m_Allocated[m_ThreadIndex];
    return curAllocator.Allocate(size);
}

void *
MPIRBumpAllocator::NewRealloc(void *ptr, size_t old_size, size_t new_size)
{
    if (!TlsInitialized) {
        return s_ExistingRealloc(ptr, old_size, new_size);
    }

    // Implement realloc by copying memory to new location and freeing old location.
    auto minSize = std::min(old_size, new_size);
    void *newLoc = NewMalloc(new_size);
    memcpy(newLoc, ptr, minSize);
    return newLoc;

    // return realloc(ptr, new_size);
}

void
MPIRBumpAllocator::NewFree(void *ptr, size_t size)
{
    if (!TlsInitialized) {
        s_ExistingFree(ptr, size);
        return;
    }

    if (m_Allocated[m_ThreadIndex] != nullptr) {
        auto &curAllocator = *m_Allocated[m_ThreadIndex];
        curAllocator.Free(ptr, size);
    }
}

MPIRPrecision::MPIRPrecision(size_t bits) : m_SavedBits(HighPrecision::defaultPrecisionInBits())
{
    HighPrecision::defaultPrecisionInBits(bits);
}

MPIRPrecision::~MPIRPrecision() { HighPrecision::defaultPrecisionInBits(m_SavedBits); }

void
MPIRPrecision::reset(size_t bits)
{
    HighPrecision::defaultPrecisionInBits(bits);
}

void
MPIRPrecision::reset()
{
    HighPrecision::defaultPrecisionInBits(m_SavedBits);
}

} // namespace FractalShark
