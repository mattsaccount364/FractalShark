#pragma once
#include "GPU_Types.h"
#include "PointZoomBBConverter.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace FractalShark {

// The reference generation is the identity of the orbit (including its exact c).
// Coordinates are projected once per redraw. No orbit pointers survive the visit.
struct ReferenceOrbitView {
    static constexpr double InitialZoom = 0.95;
    size_t Generation;
    size_t Width;
    size_t Height;
    PointZoomBBConverter View{HighPrecision{0},
                              HighPrecision{0},
                              HighPrecision{InitialZoom},
                              PointZoomBBConverter::TestMode::Disabled};
    std::vector<Color16> Colors{};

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
    static constexpr Color16 Background{530, 980, 2350, UINT16_MAX};

    OrbitDensity(size_t width, size_t height, double left, double top, double spanX, double spanY)
        : m_Width(width), m_Height(height), m_Left(left), m_Top(top), m_ScaleX(width / spanX),
          m_ScaleY(height / spanY)
    {
    }

    // Return the row-major address to the live cursor. Reuse the projection
    // that incremented the counter, including its exact clipping decision.
    std::optional<size_t>
    Add(double x, double y)
    {
        const double col = (x - m_Left) * m_ScaleX;
        const double row = (m_Top - y) * m_ScaleY;
        // Test before converting to unsigned. This excludes NaNs and infinities too.
        if (col >= 0 && col < m_Width && row >= 0 && row < m_Height) {
            const size_t px = static_cast<size_t>(col);
            const size_t py = static_cast<size_t>(row);
            const size_t dx = px % TileSide, dy = py % TileSide;
            // Key each tile by the address of its top left pixel. Only tiles
            // with visits exist. Copying a density freezes just these tiles,
            // even when the window is 4K and the orbit has millions of hits.
            auto &tile = m_Tiles[(py - dy) * m_Width + (px - dx)];
            ++tile[dy * TileSide + dx];
            return py * m_Width + px;
        }
        return std::nullopt;
    }

    bool
    SameCounts(const OrbitDensity &other) const
    {
        return m_Width == other.m_Width && m_Height == other.m_Height && m_Tiles == other.m_Tiles;
    }

    // Edge tiles are full size but only in-bounds cells can be populated.
    // Order is intentionally unspecified. Drawing must be order independent.
    template <class Visitor>
    void
    ForEachOccupied(Visitor &&visit) const
    {
        for (const auto &[origin, tile] : m_Tiles) {
            const size_t left = origin % m_Width, top = origin / m_Width;
            for (size_t i = 0; i < tile.size(); ++i)
                if (tile[i])
                    visit(left + i % TileSide, top + i / TileSide, tile[i]);
        }
    }

    // Manual projection and the live GPU prefix must use the same conversion,
    // including the exponent of each HDR component.
    template <class Sample>
    std::optional<size_t>
    AddSample(const Sample &sample)
    {
        const auto scalar = [](const auto &value) {
            if constexpr (requires {
                              value.getMantissa();
                              value.getExp();
                          })
                return std::ldexp(static_cast<double>(value.getMantissa()), value.getExp());
            else
                return static_cast<double>(value);
        };
        return Add(scalar(sample.x), scalar(sample.y));
    }

    void
    Colorize(std::vector<Color16> &pixels) const
    {
        pixels.resize(m_Width * m_Height);
        Colorize(std::span<Color16>{pixels});
    }

    void Colorize(std::span<Color16> pixels) const;

private:
    // 2 KiB per occupied tile balances scattered orbits against the cost
    // of a hash lookup for every point in a dense cluster.
    static constexpr size_t TileSide = 16;
    size_t m_Width, m_Height;
    double m_Left, m_Top, m_ScaleX, m_ScaleY;
    std::unordered_map<size_t, std::array<uint64_t, TileSide * TileSide>> m_Tiles;
};
} // namespace FractalShark
