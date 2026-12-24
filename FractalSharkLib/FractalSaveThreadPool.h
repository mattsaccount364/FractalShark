#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace FractalShark {

namespace Png {
class GpuSaveEncoder;
}

class FractalSaveThreadPool {
public:
    using Task = std::move_only_function<void()>;
    using TaskFactory = std::function<Task()>;
    using MemoryLoadFunction = std::function<uint32_t()>;

    // Serialize the reusable GPU workspace without holding the queue mutex during CUDA work.
    // A lease must end before its owning task completes or the pool is destroyed.
    class GpuEncodingLease {
    public:
        ~GpuEncodingLease();
        GpuEncodingLease(const GpuEncodingLease &) = delete;
        GpuEncodingLease &operator=(const GpuEncodingLease &) = delete;
        // Lazy construction and access are protected by this lease, not the queue lock.
        Png::GpuSaveEncoder &GetEncoder() const;

    private:
        friend class FractalSaveThreadPool;
        explicit GpuEncodingLease(FractalSaveThreadPool &pool);
        FractalSaveThreadPool &m_Pool;
    };

    FractalSaveThreadPool(size_t maxWorkers, MemoryLoadFunction getMemoryLoad);
    ~FractalSaveThreadPool();

    FractalSaveThreadPool(const FractalSaveThreadPool &) = delete;
    FractalSaveThreadPool &operator=(const FractalSaveThreadPool &) = delete;

    // Reserve capacity before constructing a job, then return once it is queued.
    // Cleanup(true) waits for jobs and their owned captures to be destroyed.
    void Submit(const TaskFactory &makeTask);
    GpuEncodingLease AcquireGpuEncoding();
    bool Cleanup(bool all);
    void Shutdown();

private:
    void WorkerLoop();

    const size_t m_MaxWorkers;
    const MemoryLoadFunction m_GetMemoryLoad;
    std::mutex m_Mutex;
    std::condition_variable m_WorkAvailable;
    std::condition_variable m_SlotAvailable;
    std::deque<Task> m_Queue;
    std::vector<std::thread> m_Workers;
    size_t m_Outstanding = 0;
    size_t m_UnreportedCompletions = 0;
    bool m_Accepting = true;
    bool m_Stopping = false;
    bool m_GpuEncodingBusy = false;
    std::unique_ptr<Png::GpuSaveEncoder> m_GpuEncoder;
};

} // namespace FractalShark
