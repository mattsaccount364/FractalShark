#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace FractalShark {

// Shared by the completion queue and presenter. After popping one frame,
// a full pre-roll leaves three more available to absorb a slow render.
inline constexpr size_t PacedAnimationBufferFrames = 4;

// Every speed adapts to the available reserve. Numeric choices cap the
// frame rate in frames per second, while Max leaves it uncapped.
enum class FeatureAutoZoomSpeed : uint8_t {
    Fps5 = 5,
    Fps10 = 10,
    Fps24 = 24,
    Fps30 = 30,
    Fps60 = 60,
    Max,
};

inline constexpr auto DefaultFeatureAutoZoomSpeed = FeatureAutoZoomSpeed::Fps30;

// Only a live Feature AutoZoom step carries this tag. In particular, an
// offline movie frame or a paced palette change is not a zoom step.
struct FeatureAutoZoomFrame {
    FeatureAutoZoomSpeed Speed = DefaultFeatureAutoZoomSpeed;
    size_t Remaining = 0; // After this frame, excluding the overlay restoration.
};

// Presenter-owned timing state for one run. All intervals use the steady
// clock's native precision so that a 60 FPS ceiling is never rounded to 16 ms.
class FeatureAutoZoomPlayback {
public:
    FeatureAutoZoomPlayback(FeatureAutoZoomSpeed speed, std::chrono::steady_clock::duration initial);

    std::chrono::steady_clock::duration NextInterval(size_t ready, size_t remaining);

private:
    std::chrono::steady_clock::duration m_Minimum;
    std::chrono::steady_clock::duration m_Interval;
    int m_Pressure = 0;
};

} // namespace FractalShark
