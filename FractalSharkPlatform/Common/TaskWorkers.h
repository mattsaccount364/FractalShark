#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace FractalShark::Platform {

// One subsystem owns one group. Each index has a stable thread and receives
// the current operation directly. There is no backlog or cross-group scheduling.
class TaskWorkers {
    struct Slot;

public:
    TaskWorkers();
    ~TaskWorkers();
    TaskWorkers(const TaskWorkers &) = delete;
    TaskWorkers &operator=(const TaskWorkers &) = delete;

    // A batch borrows its inputs until Wait (or scope exit). Arithmetic
    // protocols use stop to finish their inner polling loops before parking.
    // Callbacks captured by stop must be nonthrowing and outlive the batch.
    class Batch {
    public:
        Batch(TaskWorkers &owner,
              size_t count,
              std::function<void(size_t)> work,
              std::function<void()> stop);
        ~Batch();
        Batch(const Batch &) = delete;
        Batch &operator=(const Batch &) = delete;

        void Wait();
        bool
        Failed() const noexcept
        {
            return m_Failed.load(std::memory_order_relaxed);
        }

    private:
        friend struct TaskWorkers::Slot;
        std::exception_ptr Finish() noexcept;
        TaskWorkers &m_Owner;
        std::unique_lock<std::mutex> m_Lock;
        size_t m_Count;
        std::function<void(size_t)> m_Work;
        std::function<void()> m_Stop;
        std::atomic<bool> m_Failed{};
    };

    void Run(size_t count, std::function<void(size_t)> work);

private:
    std::mutex m_Mutex;
    std::vector<std::unique_ptr<Slot>> m_Slots;
};

} // namespace FractalShark::Platform
