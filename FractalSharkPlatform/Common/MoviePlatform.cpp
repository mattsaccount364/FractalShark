#include "MoviePlatform.h"
#include "../../HpSharkFloatLib/Exceptions.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "MoviePlatformDetail.h"

#include <chrono>
#include <optional>
#include <random>
#include <thread>

namespace FractalShark::Platform::Detail {
std::atomic<bool> Interrupted{false};
std::atomic<bool> InterruptOwned{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void
InterruptMovie(int)
{
    Interrupted.store(true, std::memory_order_relaxed);
}

void
WatchMovieInterrupt(std::stop_token stop)
{
    // Match the GUI's three-second hold, with a monotonic clock so a slow poll
    // does not change the hold threshold. The latch is shared with Ctrl+C.
    constexpr auto holdDuration = std::chrono::seconds(3);
    constexpr auto pollInterval = std::chrono::milliseconds(100);
    std::optional<std::chrono::steady_clock::time_point> holdStarted;
    while (!stop.stop_requested() && !Interrupted.load(std::memory_order_relaxed)) {
        if (IsKeyDown(Key::Control) && IsKeyDown(Key::Alt)) {
            const auto now = std::chrono::steady_clock::now();
            if (!holdStarted) {
                holdStarted = now;
            }
            if (now - *holdStarted >= holdDuration) {
                InterruptMovie(0);
                break;
            }
        } else {
            holdStarted.reset();
        }
        std::this_thread::sleep_for(pollInterval);
    }
    if (Interrupted.load(std::memory_order_relaxed)) {
        FractalShark::Log::Write("Movie pause requested. Finishing active work.", __FILE__, __LINE__);
    }
}

} // namespace FractalShark::Platform::Detail

namespace FractalShark::Platform {
std::filesystem::path
ReserveMoviePartialFile(const std::filesystem::path &directory)
{
    std::random_device random;
    constexpr unsigned ReservationAttempts = 16;
    for (unsigned attempt = 0; attempt < ReservationAttempts; ++attempt) {
        const auto path = directory / (".fractalshark-" + std::to_string(random()) + "-" +
                                       std::to_string(random()) + ".ts.partial");
        if (Detail::ReserveExclusive(path)) {
            FlushMovieFile(path);
            return path;
        }
    }
    throw FractalSharkSeriousException("Unable to reserve a unique movie staging file");
}
} // namespace FractalShark::Platform
