#include "stdafx.h"

#include "FeatureAutoZoomPlayback.h"

#include <algorithm>
#include <utility>

namespace FractalShark {

namespace {

// Measure the reserve after taking the current frame out of the buffer.
constexpr size_t fullReserve = PacedAnimationBufferFrames - 1;
// Target at least 2 FPS. An empty queue can still delay the next presentation.
constexpr std::chrono::steady_clock::duration maximumInterval = std::chrono::milliseconds{500};

std::chrono::steady_clock::duration
MinimumInterval(FeatureAutoZoomSpeed speed)
{
    if (speed == FeatureAutoZoomSpeed::Max)
        return std::chrono::steady_clock::duration::zero();

    return std::chrono::ceil<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>{1.0 / std::to_underlying(speed)});
}

} // namespace

FeatureAutoZoomPlayback::FeatureAutoZoomPlayback(FeatureAutoZoomSpeed speed,
                                                 std::chrono::steady_clock::duration initial)
    : m_Minimum(MinimumInterval(speed)),
      // A single completed frame provides no spacing estimate. Start at
      // the default cadence, respecting the selected ceiling in either case.
      m_Interval(std::clamp(initial > std::chrono::steady_clock::duration::zero()
                                ? initial
                                : MinimumInterval(DefaultFeatureAutoZoomSpeed),
                            m_Minimum,
                            maximumInterval))
{
}

std::chrono::steady_clock::duration
FeatureAutoZoomPlayback::NextInterval(size_t ready, size_t remaining)
{
    // Once every remaining frame is available, a shrinking queue says
    // nothing about throughput. Hold the cadence all the way to the end.
    if (ready >= remaining)
        return m_Interval;

    // Count consecutive observations in the same direction. A single late
    // readback or a single unusually cheap view should not change speed.
    constexpr int observations = 2;
    if (ready < fullReserve)
        m_Pressure = std::min(observations, std::max(0, m_Pressure) + 1);
    else
        m_Pressure = std::max(-observations, std::min(0, m_Pressure) - 1);

    // Limit the change to 5% per frame. The producer can block on a full
    // buffer, so timing its arrivals during playback would measure our own
    // throttle and prevent acceleration when the renderer gets faster.
    constexpr int slewDivisor = 20;
    if (m_Pressure == observations)
        m_Interval = std::min(maximumInterval, m_Interval + m_Interval / slewDivisor);
    else if (m_Pressure == -observations)
        m_Interval = std::max(m_Minimum, m_Interval - m_Interval / slewDivisor);
    return m_Interval;
}

} // namespace FractalShark
