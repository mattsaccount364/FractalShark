#pragma once

#include "Environment.h"
#include "Exceptions.h"
#include "MpirComplex.h"
#include <array>
#include <atomic>
#include <cassert>
#include <memory>
#include <stdarg.h>
#include <type_traits>
#include <utility>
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

// Keep equally sized MPIR operands alive through their last worker and
// checkpoint writer. Guard limbs on internal scratch operands are independent
// of the maximum user coordinate precision. Declare after MpirTlsScope.
template <class Value, size_t Count> class ScopedMpirTemporaries {
    static_assert(Count > 0 && (std::is_same_v<Value, mpf_complex> || std::is_same_v<Value, mpf_t>));
    std::array<Value, Count> m_Values;

public:
    explicit ScopedMpirTemporaries(mp_bitcnt_t bits)
    {
        // A zero request selects the existing default without changing it.
        if (!bits)
            bits = mpf_get_default_prec();
        for (auto &value : m_Values) {
            if constexpr (std::is_same_v<Value, mpf_complex>)
                mpf_complex_init(value, bits);
            else
                mpf_init2(value, bits);
        }
    }

    ~ScopedMpirTemporaries()
    {
        for (auto &value : m_Values) {
            if constexpr (std::is_same_v<Value, mpf_complex>)
                mpf_complex_clear(value);
            else
                mpf_clear(value);
        }
    }

    // A structured binding names a batch without transferring any limb ownership.
    std::array<Value, Count> &
    Operands() noexcept
    {
        return m_Values;
    }
    Value &
    Get() noexcept
    requires(Count == 1)
    {
        return m_Values.front();
    }
    const Value &
    Get() const noexcept
    requires(Count == 1)
    {
        return m_Values.front();
    }

    ScopedMpirTemporaries(const ScopedMpirTemporaries &) = delete;
    ScopedMpirTemporaries &operator=(const ScopedMpirTemporaries &) = delete;
};

// Borrow equal-capacity operands, changing their working widths without a
// reallocation. Width changes do not truncate the stored limbs or recover
// discarded bits. The caller either overwrites or explicitly rounds a value.
template <size_t Count> class ScopedMpirPrecision {
public:
    explicit ScopedMpirPrecision(std::array<mpf_ptr, Count> values)
        : m_Values(values), m_Capacity(mpf_get_prec(values.front()))
    {
        static_assert(Count != 0);
        for (auto *value : m_Values) {
            if (mpf_get_prec(value) != m_Capacity)
                throw FractalSharkSeriousException("Inconsistent MPIR operand precision");
        }
    }
    ~ScopedMpirPrecision()
    {
        for (auto *value : m_Values)
            mpf_set_prec_raw(value, m_Capacity);
    }
    ScopedMpirPrecision(const ScopedMpirPrecision &) = delete;
    ScopedMpirPrecision &operator=(const ScopedMpirPrecision &) = delete;

    void
    SetWorkingBits(mp_bitcnt_t bits)
    {
        if (!bits || bits > m_Capacity)
            throw FractalSharkSeriousException("Invalid MPIR working precision");
        for (auto *value : m_Values)
            mpf_set_prec_raw(value, bits);
    }

    // The borrowed headers stay put when their backing allocations move.
    void
    SwapAllocations(ScopedMpirPrecision &other) noexcept
    {
        for (size_t i = 0; i < Count; ++i)
            mpf_swap(m_Values[i], other.m_Values[i]);
        std::swap(m_Capacity, other.m_Capacity);
    }

private:
    std::array<mpf_ptr, Count> m_Values;
    mp_bitcnt_t m_Capacity;
};

// Reuse the same complex operands as the recurrence backends. The guard is
// destroyed first, so mpf_clear always sees the original allocation size.
class ScopedMpirComplex {
public:
    explicit ScopedMpirComplex(mp_bitcnt_t bits) : m_Storage(bits), m_Precision({Real(), Imag()}) {}

    // Preserve the MPIR array type when binding a borrowed CPU/GPU endpoint.
    // Calls to the C API decay the reference to its native pointer as usual.
    mpf_t &
    Real()
    {
        return m_Storage.Get().re;
    }
    mpf_t &
    Imag()
    {
        return m_Storage.Get().im;
    }
    const mpf_t &
    Real() const
    {
        return m_Storage.Get().re;
    }
    const mpf_t &
    Imag() const
    {
        return m_Storage.Get().im;
    }
    uint32_t
    Bits() const
    {
        return static_cast<uint32_t>(mpf_get_prec(Real()));
    }
    void
    SetWorkingBits(uint32_t bits)
    {
        m_Precision.SetWorkingBits(bits);
    }
    void
    Set(const ScopedMpirComplex &source)
    {
        SetWorkingBits(source.Bits());
        mpf_complex_set(m_Storage.Get(), source.m_Storage.Get());
    }
    void
    Swap(ScopedMpirComplex &other) noexcept
    {
        m_Precision.SwapAllocations(other.m_Precision);
    }

private:
    ScopedMpirTemporaries<mpf_complex, 1> m_Storage;
    ScopedMpirPrecision<2> m_Precision;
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
