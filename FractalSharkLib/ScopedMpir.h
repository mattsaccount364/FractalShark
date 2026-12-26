#pragma once

#include "Environment.h"
#include <atomic>
#include <memory>
#include <stdarg.h>
#include <vector>

// Forward declare GrowableVector
namespace FractalShark {

template <typename T> class GrowableVector;

// Bump allocator that bumps downwards
class MPIRBoundedAllocator {
public:
    MPIRBoundedAllocator();
    ~MPIRBoundedAllocator();

    void InitScopedAllocators();

    static void InitTls();
    static void ShutdownTls();

private:
    void *(*ExistingMalloc)(size_t);
    void *(*ExistingRealloc)(void *, size_t, size_t);
    void (*ExistingFree)(void *, size_t);

    // It looks like we only need two blocks but we use four in case anything
    // changes in the RefOrbit calculation.  This all is pretty balanced together.
    static constexpr size_t NumBlocks = 4;
    static constexpr size_t BytesPerBlock = 1024 * 1024;

    // Only threads using bounded MPIR need this storage. The arena is
    // retained across operations, while ownership counters are per operation.
    struct alignas(64) Arena {
        uint8_t Blocks[NumBlocks][BytesPerBlock];
    };
    static thread_local std::unique_ptr<Arena> m_Arena;
    thread_local static uint8_t *AllocatedEnd[NumBlocks];
    thread_local static size_t AllocatedIndex;
    thread_local static size_t AllocationsAndFrees[NumBlocks];

    // Currently, this one maxes out around 10.  So 10 live allocations at once.
    static std::atomic<size_t> MaxAllocatedDebug;

    // Static fallback allocators for threads that haven't initialized TLS.
    // Set once in InitScopedAllocators, read by New* static functions.
    static void *(*s_ExistingMalloc)(size_t);
    static void *(*s_ExistingRealloc)(void *, size_t, size_t);
    static void (*s_ExistingFree)(void *, size_t);
    thread_local static bool TlsInitialized;

    static void *NewMalloc(size_t size);
    static void *NewRealloc(void *ptr, size_t old_size, size_t new_size);
    static void NewFree(void *ptr, size_t size);
};

class ThreadMemory {
public:
    ThreadMemory();
    ThreadMemory(const ThreadMemory &) = delete;
    ThreadMemory &operator=(const ThreadMemory &) = delete;
    ~ThreadMemory() = default;
    ThreadMemory(ThreadMemory &&) = default;
    ThreadMemory &operator=(ThreadMemory &&) = default;

    void *Allocate(size_t size);
    void Free(void *ptr, size_t size);

private:
    std::unique_ptr<GrowableVector<uint8_t>> m_Bump;
    std::vector<void *> m_FreedMemory;
    std::vector<size_t> m_FreedMemorySize;
};

// Bump allocator backed by a GrowableVector
class MPIRBumpAllocator {
public:
    MPIRBumpAllocator();
    ~MPIRBumpAllocator();

    void InitScopedAllocators();

    static void InitTls();
    static void ShutdownTls();
    static std::unique_ptr<ThreadMemory> GetAllocated(size_t index);
    static size_t GetAllocatorIndex();
    static bool IsBumpAllocatorInstalled();

private:
    void *(*ExistingMalloc)(size_t);
    void *(*ExistingRealloc)(void *, size_t, size_t);
    void (*ExistingFree)(void *, size_t);

    static std::atomic<size_t> MaxAllocatedDebug;
    static bool InstalledBumpAllocator;

    // Static fallback allocators for threads that haven't initialized TLS.
    static void *(*s_ExistingMalloc)(size_t);
    static void *(*s_ExistingRealloc)(void *, size_t, size_t);
    static void (*s_ExistingFree)(void *, size_t);
    thread_local static bool TlsInitialized;

    static void *NewMalloc(size_t size);
    static void *NewRealloc(void *ptr, size_t old_size, size_t new_size);
    static void NewFree(void *ptr, size_t size);

    static constexpr size_t NumAllocators = 5;
    static std::unique_ptr<ThreadMemory> m_Allocated[NumAllocators];
    static thread_local uint64_t m_ThreadIndex;
    static std::atomic<uint64_t> m_MaxIndex;
};

// Allocator hooks belong to the caller. Each participating thread binds
// its own storage for just one operation, including on exceptional exits.
// Declare this guard before any MPIR temporaries it protects.
class MpirTlsScope {
public:
    enum class Mode { Disabled, Bounded, Bump };
    explicit MpirTlsScope(Mode mode) : m_Mode(mode)
    {
        if (mode == Mode::Bounded)
            MPIRBoundedAllocator::InitTls();
        else if (mode == Mode::Bump)
            MPIRBumpAllocator::InitTls();
    }
    ~MpirTlsScope()
    {
        if (m_Mode == Mode::Bounded)
            MPIRBoundedAllocator::ShutdownTls();
        else if (m_Mode == Mode::Bump)
            MPIRBumpAllocator::ShutdownTls();
    }
    MpirTlsScope(const MpirTlsScope &) = delete;
    MpirTlsScope &operator=(const MpirTlsScope &) = delete;

private:
    Mode m_Mode;
};

class MPIRPrecision {
public:
    size_t m_SavedBits;

    MPIRPrecision(size_t bits);
    ~MPIRPrecision();
    void reset(size_t bits);
    void reset();
};

} // namespace FractalShark
