#pragma once
#include "GPU_Types.h"
#include "PointZoomBBConverter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace FractalShark {

// The reference generation is the identity of the orbit (including its exact c).
// Coordinates are projected once per redraw. No orbit pointers survive the visit.
struct JuliaOrbitView {
    size_t Generation;
    size_t Width;
    size_t Height;
    PointZoomBBConverter View{HighPrecision{0},
                              HighPrecision{0},
                              HighPrecision{0.95},
                              PointZoomBBConverter::TestMode::Disabled};
    std::vector<Color16> Colors;

    void
    Resize(size_t width, size_t height)
    {
        if (width && height) {
            Width = width;
            Height = height;
            View.SquareAspectRatio(width, height);
        }
    }
};

// The histogram has display resolution regardless of Mandelbrot supersampling.
// Keep counts integral even when many millions of samples hit a single pixel.
class OrbitDensity {
public:
    OrbitDensity(size_t width, size_t height, double left, double top, double spanX, double spanY)
        : m_Width(width), m_Height(height), m_Left(left), m_Top(top), m_ScaleX(width / spanX),
          m_ScaleY(height / spanY), m_Hits(width * height)
    {
    }

    void
    Add(double x, double y)
    {
        const double col = (x - m_Left) * m_ScaleX;
        const double row = (m_Top - y) * m_ScaleY;
        // Test before converting to unsigned. This excludes NaNs and infinities too.
        if (col >= 0 && col < m_Width && row >= 0 && row < m_Height) {
            auto &hits = m_Hits[static_cast<size_t>(row) * m_Width + static_cast<size_t>(col)];
            m_Peak = std::max(m_Peak, ++hits);
        }
    }

    const std::vector<uint64_t> &
    Hits() const
    {
        return m_Hits;
    }

    void
    Colorize(std::vector<Color16> &pixels) const
    {
        constexpr Color16 background{700, 1250, 3200, UINT16_MAX};
        constexpr Color16 cyan{5800, 47000, 55000, UINT16_MAX};
        constexpr Color16 gold{65535, 52000, 18500, UINT16_MAX};
        constexpr Color16 bright{65535, 64700, 58000, UINT16_MAX};
        const double denominator = std::log(static_cast<double>(std::max<uint64_t>(m_Peak, 2)));
        pixels.resize(m_Hits.size());
        for (size_t i = 0; i < m_Hits.size(); ++i) {
            if (m_Hits[i] == 0) {
                pixels[i] = background;
                continue;
            }
            const double t = std::log(static_cast<double>(m_Hits[i])) / denominator;
            constexpr double knee = 0.65;
            const auto &a = t < knee ? cyan : gold;
            const auto &b = t < knee ? gold : bright;
            const double fraction = t < knee ? t / knee : (t - knee) / (1 - knee);
            const auto channel = [fraction](uint16_t lo, uint16_t hi) {
                return static_cast<uint16_t>(std::lerp(double(lo), double(hi), fraction));
            };
            pixels[i] = {channel(a.r, b.r), channel(a.g, b.g), channel(a.b, b.b), UINT16_MAX};
        }
    }

private:
    size_t m_Width, m_Height;
    double m_Left, m_Top, m_ScaleX, m_ScaleY;
    std::vector<uint64_t> m_Hits;
    uint64_t m_Peak{};
};
} // namespace FractalShark
