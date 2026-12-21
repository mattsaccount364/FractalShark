#include "stdafx.h"

#include "ReferenceOrbitView.h"

#include <algorithm>
#include <cmath>

namespace FractalShark {
namespace {

// One visit is already visible against the dark field. Brighten all three
// channels as hits accumulate. A fixed exposure keeps a pixel's color
// independent of the busiest point and of where the batches are split.
Color16
VisitColor(uint64_t visits)
{
    constexpr Color16 single{6200, 42500, 60500, UINT16_MAX};
    if (visits == 1)
        return single;

    // Six doublings (64 visits) give half the remaining headroom to white.
    // The ratio remains bounded for every positive 64-bit count.
    constexpr double halfExposureStops = 6.0;
    const double stops = std::log2(static_cast<double>(visits));
    const double exposure = stops / (stops + halfExposureStops);
    const auto brighten = [exposure](uint16_t base) {
        return static_cast<uint16_t>(std::lerp(double(base), double(UINT16_MAX), exposure) + 0.5);
    };
    return {brighten(single.r), brighten(single.g), brighten(single.b), UINT16_MAX};
}

} // namespace

void
OrbitDensity::Colorize(std::span<Color16> pixels) const
{
    if (!m_Width || !m_Height || m_Width > SIZE_MAX / m_Height || pixels.size() != m_Width * m_Height)
        return;
    std::fill(pixels.begin(), pixels.end(), Background);
    // Each occupied cell owns one physical pixel, even at 4K. Neighbors
    // remain independent when dense parts of the orbit are adjacent.
    ForEachOccupied(
        [&](size_t x, size_t y, uint64_t visits) { pixels[y * m_Width + x] = VisitColor(visits); });
}

} // namespace FractalShark
