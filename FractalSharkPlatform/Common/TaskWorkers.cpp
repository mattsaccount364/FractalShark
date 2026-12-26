#include "TaskWorkers.h"

#include <semaphore>
#include <thread>
#include <utility>

namespace FractalShark::Platform {

// The wake/completion pair publishes both the batch pointer and the result.
// A null pointer on wake is reserved for teardown. No callback or exception
// remains attached to a parked worker after the owner collects completion.
struct TaskWorkers::Slot {
    std::binary_semaphore Wake{0};
    std::binary_semaphore Done{0};
    Batch *Current{};
    std::exception_ptr Error;
    std::thread Thread;

    explicit Slot(size_t index)
        : Thread([this, index] {
              for (;;) {
                  Wake.acquire();
                  if (!Current)
                      return;
                  try {
                      Current->m_Work(index);
                  } catch (...) {
                      // A failure must reach the submitter without escaping the
                      // thread or leaving the next operation a stale completion.
                      Error = std::current_exception();
                      Current->m_Failed.store(true, std::memory_order_relaxed);
                  }
                  Current = nullptr;
                  Done.release();
              }
          })
    {
    }

    ~Slot()
    {
        Wake.release();
        Thread.join();
    }
};

TaskWorkers::TaskWorkers() = default;
TaskWorkers::~TaskWorkers() = default;

TaskWorkers::Batch::Batch(TaskWorkers &owner,
                          size_t count,
                          std::function<void(size_t)> work,
                          std::function<void()> stop)
    : m_Owner(owner), m_Lock(owner.m_Mutex), m_Count(count), m_Work(std::move(work)),
      m_Stop(std::move(stop))
{
    // Finish all potentially throwing growth before publishing any inputs.
    // Previously created threads remain parked if a later creation fails.
    auto &slots = owner.m_Slots;
    slots.reserve(count);
    while (slots.size() < count)
        slots.push_back(std::make_unique<Slot>(slots.size()));
    for (size_t i = 0; i < count; ++i) {
        slots[i]->Current = this;
        slots[i]->Wake.release();
    }
}

std::exception_ptr
TaskWorkers::Batch::Finish() noexcept
{
    if (!m_Lock.owns_lock())
        return {};
    if (m_Stop)
        m_Stop();
    std::exception_ptr first;
    for (size_t i = 0; i < m_Count; ++i) {
        auto &slot = *m_Owner.m_Slots[i];
        slot.Done.acquire();
        if (!first)
            first = std::move(slot.Error);
        slot.Error = nullptr;
    }
    m_Work = {};
    m_Stop = {};
    m_Lock.unlock();
    return first;
}

TaskWorkers::Batch::~Batch()
{
    // During caller unwinding preserve the original exception.
    Finish();
}

void
TaskWorkers::Batch::Wait()
{
    if (auto error = Finish())
        std::rethrow_exception(error);
}

void
TaskWorkers::Run(size_t count, std::function<void(size_t)> work)
{
    Batch batch(*this, count, std::move(work), {});
    batch.Wait();
}

} // namespace FractalShark::Platform
