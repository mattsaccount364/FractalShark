#pragma once

#include "GPU_ReferenceIter.h"
#include "RefOrbit/RefOrbitBlockCursor.h"

#include <algorithm>
#include <limits>
#include <memory>

namespace FractalShark {

// Kernels receive a borrowed descriptor. Keeping the owner and allocator
// state out of the kernel argument also leaves the existing RC ABI alone.
template <class I, class T, class Path> struct RefOrbitGpuBlockReader {
    static constexpr bool Direct = std::is_same_v<Path, RefOrbitDirectAccess>;
    static constexpr bool IsHDR = std::is_same_v<T, HDRFloat<float>> ||
                                  std::is_same_v<T, HDRFloat<double>> ||
                                  std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>>;
    using Source = std::conditional_t<RefOrbitUsesFloat<T>, float, double>;
    RefOrbitBlockView Data;
    I Period;

    CUDA_CRAP I
    GetCountOrbitEntries() const
    {
        return static_cast<I>(Data.Count);
    }
    CUDA_CRAP I
    GetPeriodMaybeZero() const
    {
        return Period;
    }

    CUDA_CRAP void
    Load(uint64_t physical, T &x, T &y) const
    {
        const auto *samples =
            reinterpret_cast<const GPUReferenceIter<T, PerturbExtras::Disable> *>(Data.Words);
        x = samples[physical].x;
        y = samples[physical].y;
    }

    struct SeqWorkspace {
        std::conditional_t<Direct, RefOrbitSpanCursor, RefOrbitBlockCursor<Source>> State{};
        T zx{}, zy{};

        CUDA_CRAP
        SeqWorkspace(const RefOrbitGpuBlockReader &orbit, I index)
        {
            if constexpr (Direct) {
                if (index >= orbit.Data.Count) {
                    State.Logical = orbit.Data.Count;
                    return;
                }
                State.Seek(orbit.Data, index);
                orbit.Load(State.Physical, zx, zy);
            } else {
                const auto sample = State.template ReadAs<Path>(orbit.Data, index);
                PublishRefOrbitComponent(sample.X, sample.Ex, zx);
                PublishRefOrbitComponent(sample.Y, sample.Ey, zy);
            }
        }
    };

    CUDA_CRAP void
    GetIterRandom(I index, T &x, T &y) const
    {
        const SeqWorkspace workspace{*this, index};
        x = workspace.zx;
        y = workspace.zy;
    }

    CUDA_CRAP void
    GetIterSeq(SeqWorkspace &workspace) const
    {
        auto &state = workspace.State;
        if constexpr (Direct) {
            if (state.Logical >= Data.Count || (!state.Advance(Data) && state.Logical == Data.Count)) {
                workspace.zx = T{};
                workspace.zy = T{};
                return;
            }
            Load(state.Physical, workspace.zx, workspace.zy);
        } else {
            const auto sample = state.template ReadAs<Path>(Data, state.Where.Logical + 1);
            PublishRefOrbitComponent(sample.X, sample.Ex, workspace.zx);
            PublishRefOrbitComponent(sample.Y, sample.Ey, workspace.zy);
        }
    }
};

// RefOrbitUnitBits allocation contains either the encoded block streams or a typed
// dictionary, followed by the same flat span map. Only heavily shared
// references expand their *physical* samples for the default fast path.
class RefOrbitGpuBlockUpload {
public:
    explicit RefOrbitGpuBlockUpload(cudaStream_t stream) : m_Stream(stream) {}
    RefOrbitGpuBlockUpload(const RefOrbitGpuBlockUpload &) = delete;
    RefOrbitGpuBlockUpload &operator=(const RefOrbitGpuBlockUpload &) = delete;

    ~RefOrbitGpuBlockUpload()
    {
        if (!m_Storage)
            return;
        if (m_Host) {
            cudaStreamSynchronize(m_Stream);
            cudaFreeHost(m_Storage);
        } else {
            cudaFreeAsync(m_Storage, m_Stream);
        }
    }

    template <class T>
    cudaError_t
    Initialize(const RefOrbitBlockView &source, uint64_t period, size_t deviceBudgetBytes)
    {
        using Entry = GPUReferenceIter<T, PerturbExtras::Disable>;
        if (source.Single != RefOrbitUsesFloat<T> || !source.Count || !source.PhysicalCount ||
            !source.Words || !source.Offsets || source.PhysicalCount > SIZE_MAX / sizeof(Entry) ||
            (source.SpanCount && !source.Spans))
            return cudaErrorInvalidValue;
        m_View = source;
        m_Period = period;
        m_Paired = IsPaired<T>();
        m_Direct = source.PrefersDirect();
        static_assert(sizeof(Entry) % sizeof(uint64_t) == 0);
        const auto directWords = source.PhysicalCount * (sizeof(Entry) / sizeof(uint64_t));
        const auto packedWords = source.WordCount() + source.Blocks() + 1;
        auto payload = m_Direct ? directWords : packedWords;
        if (payload > SIZE_MAX / 8 || source.SpanCount > (SIZE_MAX / 8 - payload) / 2)
            return cudaErrorInvalidValue;
        const auto bytes = [&] { return (payload + 2 * source.SpanCount) * sizeof(uint64_t); };
        // A caller can reserve device space for other allocations. A zero
        // budget exercises mapped host reads without exhausting GPU memory.
        const auto allocateDevice = [&] {
            if (bytes() > deviceBudgetBytes)
                return cudaErrorMemoryAllocation;
            const auto status = cudaMallocAsync(&m_Storage, bytes(), m_Stream);
            if (status == cudaErrorMemoryAllocation)
                cudaGetLastError();
            return status;
        };
        auto error = allocateDevice();
        if (error == cudaErrorMemoryAllocation && m_Direct && packedWords < directWords) {
            // Prefer the smaller device allocation before going to the host.
            m_Direct = false;
            payload = packedWords;
            error = allocateDevice();
        }
        if (error == cudaErrorMemoryAllocation) {
            m_Host = true;
            error = cudaMallocHost(&m_Storage, bytes());
        }
        if (error != cudaSuccess)
            return error;

        m_Bytes = bytes();
        m_View.Words = m_Storage;
        m_View.Spans = m_Storage + payload;
        m_View.Offsets = m_Direct ? nullptr : m_Storage + source.WordCount();
        if (m_Direct) {
            error = StageDictionary<T>(source);
        } else {
            error = Copy(m_Storage, source.Words, source.WordCount());
            if (error == cudaSuccess)
                error = Copy(m_Storage + source.WordCount(), source.Offsets, source.Blocks() + 1);
        }
        if (error == cudaSuccess && source.SpanCount)
            error = Copy(m_Storage + payload, source.Spans, 2 * source.SpanCount);
        return error;
    }

    template <class T>
    bool
    Matches(bool extended) const
    {
        return m_View.Extended == extended && m_View.Single == RefOrbitUsesFloat<T> &&
               m_Paired == IsPaired<T>();
    }

    bool
    Direct() const
    {
        return m_Direct;
    }

    size_t
    StorageBytes(bool host) const
    {
        return m_Host == host ? m_Bytes : 0;
    }

    bool
    OnHost() const
    {
        return m_Host;
    }

    // Dispatch exactly once per launch. In particular never pass a direct
    // dictionary to a reader that expects block offsets after an OOM retry.
    template <class I, class T, class Launch>
    void
    Dispatch(Launch &&launch) const
    {
        const auto period = static_cast<I>(m_Period);
        if (m_Direct) {
            launch(RefOrbitGpuBlockReader<I, T, RefOrbitDirectAccess>{m_View, period});
        } else if (m_View.SpanCount) {
            launch(RefOrbitGpuBlockReader<I, T, RefOrbitPackedAccess>{m_View, period});
        } else {
            VisitRefOrbitStorage(m_View.Settings.Method, [&]<RefOrbitStorageMode Method>() {
                if constexpr (IsPackedRefOrbit(Method)) {
                    using Path = RefOrbitPredictiveAccess<Method, RefOrbitBlockAddress::Linear>;
                    launch(RefOrbitGpuBlockReader<I, T, Path>{m_View, period});
                } else {
                    throw FractalSharkSeriousException("Expected a packed CUDA orbit");
                }
            });
        }
    }

private:
    template <class T>
    static constexpr bool
    IsPaired()
    {
        return std::is_same_v<T, CudaDblflt<MattDblflt>> ||
               std::is_same_v<T, HDRFloat<CudaDblflt<MattDblflt>>>;
    }

    cudaError_t
    Copy(uint64_t *destination, const uint64_t *source, uint64_t count)
    {
        return cudaMemcpyAsync(
            destination, source, count * sizeof(uint64_t), cudaMemcpyDefault, m_Stream);
    }

    template <class T>
    cudaError_t
    StageDictionary(RefOrbitBlockView physical)
    {
        using Entry = GPUReferenceIter<T, PerturbExtras::Disable>;
        // Walk only the physical stream. The host never stages logical
        // repetitions and never allocates another full dictionary.
        physical.SpanCount = 0;
        physical.Count = physical.PhysicalCount;
        constexpr size_t stagingBytes = 4 * 1024 * 1024;
        const size_t chunk = std::min<size_t>(physical.Count, stagingBytes / sizeof(Entry));
        auto staging = std::make_unique<Entry[]>(chunk);
        RefOrbitBlockCursor<std::conditional_t<RefOrbitUsesFloat<T>, float, double>> cursor;
        auto *destination = reinterpret_cast<Entry *>(m_Storage);
        for (size_t first = 0; first < physical.Count; first += chunk) {
            const auto count = std::min<size_t>(physical.Count - first, chunk);
            for (size_t j = 0; j < count; ++j) {
                const auto sample = cursor.Read(physical, first + j);
                PublishRefOrbitComponent(sample.X, sample.Ex, staging[j].x);
                PublishRefOrbitComponent(sample.Y, sample.Ey, staging[j].y);
            }
            const auto error = cudaMemcpyAsync(
                destination + first, staging.get(), count * sizeof(Entry), cudaMemcpyDefault, m_Stream);
            const auto completed = cudaStreamSynchronize(m_Stream);
            if (error != cudaSuccess || completed != cudaSuccess)
                return error == cudaSuccess ? completed : error;
        }
        return cudaSuccess;
    }

    cudaStream_t m_Stream;
    uint64_t *m_Storage{};
    RefOrbitBlockView m_View{};
    uint64_t m_Period{};
    bool m_Paired{}, m_Direct{}, m_Host{};
    size_t m_Bytes{};
};

} // namespace FractalShark
