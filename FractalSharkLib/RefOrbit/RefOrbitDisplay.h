#pragma once

#include "GPU_Types.h"
#include "PointZoomBBConverter.h"
#include "RefOrbit/RefOrbitBlockCursor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace FractalShark {

// Only live previews retain this small preference between frames. Pixel
// addresses identify the two neighborhoods. Slots index the fixed, collision-
// checked lens positions. Neither points nor images survive in this record.
struct RefOrbitLensLayout {
    std::array<size_t, 2> Peaks{SIZE_MAX, SIZE_MAX};
    std::array<size_t, 2> Slots{SIZE_MAX, SIZE_MAX};
};

// The reference generation is the identity of the orbit (including its exact c).
// Coordinates are projected once per redraw. No orbit pointers survive the visit.
struct RefOrbitDisplay {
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
class RefOrbitDensity {
public:
    static constexpr Color16 Background{530, 980, 2350, UINT16_MAX};
    static constexpr size_t RecentLimit = 512;

    RefOrbitDensity(size_t width, size_t height, double left, double top, double spanX, double spanY)
        : m_Width(width), m_Height(height), m_Left(left), m_Top(top), m_ScaleX(width / spanX),
          m_ScaleY(height / spanY)
    {
    }

    std::optional<size_t>
    Add(double x, double y)
    {
        return AddPoint(Component(x), Component(y), true);
    }

    template <class Sample>
    std::optional<size_t>
    AddSample(const Sample &sample)
    {
        return AddPoint(Component(sample.x), Component(sample.y), true);
    }

    // A long batch replaces the entire recent window. Count its earlier
    // visits without writing transient samples into the ring. An empty
    // batch (sparse waypoints) has no new endpoint for the activity dial.
    template <class Sample>
    std::optional<size_t>
    AddSamples(std::span<const Sample> samples)
    {
        const size_t skip = samples.size() - std::min(samples.size(), RecentLimit);
        for (const auto &sample : samples.first(skip))
            AddPoint(Component(sample.x), Component(sample.y), false);
        std::optional<size_t> endpoint;
        for (const auto &sample : samples.subspan(skip))
            endpoint = AddSample(sample);
        return endpoint;
    }

    // Read only the newly published interval, including the unflushed tail
    // of a live builder. No expanded staging buffer is needed for previews.
    template <class Orbit>
    std::optional<size_t>
    AddOrbitBlocks(const Orbit &orbit, uint64_t start)
    {
        RefOrbitHostBlockCursor cursor;
        std::optional<size_t> endpoint;
        for (auto i = start; i < orbit.Count(); ++i) {
            const auto point = orbit.Read(cursor, i);
            endpoint = AddPoint(point.Real(), point.Imag(), orbit.Count() - i <= RecentLimit);
        }
        return endpoint;
    }

    bool
    SameCounts(const RefOrbitDensity &other) const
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

    void
    Colorize(std::vector<Color16> &pixels) const
    {
        pixels.resize(m_Width * m_Height);
        Colorize(std::span<Color16>{pixels}, 0);
    }

    void
    Colorize(std::span<Color16> pixels, size_t reservedRows) const
    {
        Colorize(pixels, reservedRows, nullptr);
    }
    void Colorize(std::span<Color16> pixels, size_t reservedRows, RefOrbitLensLayout *live) const;

private:
    // An HDR sample can be nonzero even when its overview projection
    // underflows. Keep the unscaled components until fitting a close-up.
    static double
    ProjectCoordinate(const HDRFloat<double> &coordinate)
    {
        // Native samples take the fast path. ldexp also preserves the
        // overview's subnormal rounding for a component near underflow.
        return coordinate.getExp() == 0 ? coordinate.getMantissa()
                                        : std::ldexp(coordinate.getMantissa(), coordinate.getExp());
    }

    struct Visit {
        HDRFloat<double> X, Y;
        size_t Address;
    };

    template <class Scalar>
    static HDRFloat<double>
    Component(const Scalar &value)
    {
        if constexpr (requires {
                          value.getMantissa();
                          value.getExp();
                      })
            return {value.getExp(), static_cast<double>(value.getMantissa())};
        else
            return {0, static_cast<double>(value)};
    }

    std::optional<size_t>
    AddPoint(const HDRFloat<double> &x, const HDRFloat<double> &y, bool remember)
    {
        const auto address = Count(ProjectCoordinate(x), ProjectCoordinate(y));
        if (remember) {
            // A clipped entry ages the window without becoming a visible return.
            if (m_Recent.empty())
                m_Recent.reserve(RecentLimit);
            const Visit visit{x, y, address.value_or(SIZE_MAX)};
            if (m_Recent.size() < RecentLimit)
                m_Recent.push_back(visit);
            else {
                m_Recent[m_Oldest] = visit;
                m_Oldest = (m_Oldest + 1) % RecentLimit;
            }
        }
        return address;
    }

    // Share the histogram's exact clipping decision and row-major address
    // with the close-ups and the live cursor.
    std::optional<size_t>
    Count(double x, double y)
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

    struct Cluster;
    void DrawReturns(std::span<Color16> pixels, size_t reservedRows, RefOrbitLensLayout *live) const;

    // 2 KiB per occupied tile balances scattered orbits against the cost
    // of a hash lookup for every point in a dense cluster.
    static constexpr size_t TileSide = 16;
    size_t m_Width, m_Height;
    double m_Left, m_Top, m_ScaleX, m_ScaleY;
    std::unordered_map<size_t, std::array<uint64_t, TileSide * TileSide>> m_Tiles;
    std::vector<Visit> m_Recent;
    size_t m_Oldest{};
};
} // namespace FractalShark
