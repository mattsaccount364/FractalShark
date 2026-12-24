#pragma once

#include <atomic>
#include <chrono>
#include <thread>

namespace FractalShark {

class AbortMonitor {
public:
    AbortMonitor(bool useSensoCursor);
    ~AbortMonitor();

    AbortMonitor(const AbortMonitor &) = delete;
    AbortMonitor &operator=(const AbortMonitor &) = delete;

    bool GetStopCalculating() const;
    void SetStopCalculating(bool value);
    void ResetStopCalculating();

    static bool GetStopCalculatingGlobal();
    static void ResetStopCalculatingGlobal();

    static constexpr uint64_t AbortCheckInterval = 16384;

private:
    void Run();
    static bool IsDownControlAlt();

    static AbortMonitor *s_Instance;

    std::atomic<bool> m_QuitFlag;
    std::atomic<bool> m_StopCalculating;
    bool m_UseSensoCursor;
    // Start only after all state used by Run has been initialized.
    std::thread m_Thread;
};

} // namespace FractalShark
