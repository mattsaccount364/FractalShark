#include "stdafx.h"

#include "OrbitProgress.h"
#include "RefOrbitCalc.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <string_view>

namespace FractalShark {

const char *
OrbitProgressInfo::Generator() const
{
    switch (Backend) {
        case OrbitProgressBackend::Direct:
            return RefOrbitCalc::DisplayName(RefOrbitCalc::PerturbationAlg::GpuDirect);
        case OrbitProgressBackend::Ntt:
            return RefOrbitCalc::DisplayName(RefOrbitCalc::PerturbationAlg::GPU);
        default:
            return CaptionLabel();
    }
}

const char *
OrbitProgressInfo::CaptionLabel() const
{
    switch (Backend) {
        case OrbitProgressBackend::CpuST:
            return "CPU ST";
        case OrbitProgressBackend::CpuMT3:
            return "CPU MT3";
        case OrbitProgressBackend::CpuMT9:
            return "CPU MT9";
        case OrbitProgressBackend::Direct:
            return "GPU DIRECT";
        case OrbitProgressBackend::Ntt:
            return "GPU NTT";
    }
    return "";
}

uint64_t
OrbitProgress::CpuStride(uint64_t advances, std::chrono::steady_clock::duration elapsed)
{
    // Aim for five opportunities per display interval. Limit extrapolation
    // when elapsed time is below clock resolution or the precision changes.
    constexpr auto probe = Interval / 5;
    constexpr uint64_t maximum = uint64_t{1} << 20;
    const double milliseconds = std::chrono::duration<double, std::milli>(elapsed).count();
    const double estimate =
        static_cast<double>(advances) * probe.count() / std::max(milliseconds, 0.001);
    return static_cast<uint64_t>(std::clamp(estimate, 1.0, static_cast<double>(maximum)));
}

std::string
OrbitProgressInfo::Description() const
{
    return std::format("Reference orbit density (live)\r\nReference orbit = {}\r\n"
                       "Completed iterations = {} / {}\r\nActive limbs = {} ({} bits)\r\n"
                       "Preview = {}x{} (native)\r\n",
                       Generator(),
                       Completed,
                       Limit,
                       ActiveLimbs,
                       uint64_t{ActiveLimbs} * 32,
                       Width,
                       Height);
}

void
OrbitProgress::Initialize()
{
    // Match the stored view's MPIR-to-double conversion. Rounding to double
    // before applying the aspect ratio can move z0 to an adjacent pixel.
    // Only the two initial half-extents need this calculation, once per
    // preview. Allow bits for the dimension, zoom mantissa and result
    // mantissa without allocating at the precision of the reference orbit.
    constexpr auto projectionBits =
        std::numeric_limits<size_t>::digits + 2 * std::numeric_limits<double>::digits;
    HighPrecision denominator{HighPrecision::SetPrecision::True, projectionBits};
    mpf_set_d(denominator.backend(), ReferenceOrbitView::InitialZoom);
    mpf_mul_ui(denominator.backend(), denominator.backend(), std::min(m_Sink.Width, m_Sink.Height));
    const auto extent = [&](size_t side) {
        HighPrecision half{HighPrecision::SetPrecision::True, projectionBits};
        mpf_set_ui(half.backend(), side);
        half.mulFrom_ui(half, PointZoomBBConverter::Factor);
        half.divFrom(half, denominator);
        return static_cast<double>(half);
    };
    const double x = extent(m_Sink.Width);
    const double y = extent(m_Sink.Height);
    m_Density.emplace(m_Sink.Width, m_Sink.Height, -x, y, 2 * x, 2 * y);
}

namespace {

// The progress strip is composited at the drawable's resolution, only
// for a live frame. The two GL paths and software tiling see the same ink.
constexpr Color16 Strip{1320, 2520, 4450, UINT16_MAX};
constexpr Color16 Label{59200, 62300, 65535, UINT16_MAX};
constexpr Color16 Muted{38900, 44600, 51500, UINT16_MAX};
constexpr Color16 Accent{10400, 55900, 53600, UINT16_MAX};

// A small, open dial locates the most recent sample. The amber sector
// advances on publication only. Older sectors light up if their updates
// ended at this same pixel, so even a repeating orbit shows its activity.
void
DrawActivity(std::span<Color16> pixels, const OrbitProgressInfo &info, size_t stripRows)
{
    const auto &activity = info.Activity;
    const auto address = activity.Endpoints[activity.Latest];
    if (!address || *address >= pixels.size())
        return;
    const size_t centerX = *address % info.Width, centerY = *address / info.Width;
    const size_t shortSide = std::min(info.Width, info.Height);
    constexpr size_t minimumSide = 96;
    if (centerY < stripRows || shortSide < minimumSide)
        return;

    constexpr Color16 guide{8500, 14200, 19000, UINT16_MAX};
    constexpr Color16 current{65535, 49200, 16600, UINT16_MAX};
    constexpr auto background = OrbitDensity::Background;
    constexpr int sectors = static_cast<int>(OrbitActivity::Slots);
    constexpr double sectorAngle = 2 * std::numbers::pi / sectors;
    // Keep the cursor thin and localized, independently of the number of
    // visits. All distances, including the coverage ramp, are in pixels.
    const double radius = std::clamp(double(shortSide) / 120.0, 7.0, 13.0);
    constexpr double halfGap = 0.85;
    const int extent = static_cast<int>(std::ceil(radius + 2));
    for (int dy = -extent; dy <= extent; ++dy) {
        const size_t y = centerY + dy;
        if (y < stripRows || y >= info.Height)
            continue;
        for (int dx = -extent; dx <= extent; ++dx) {
            const size_t x = centerX + dx;
            if (x >= info.Width)
                continue;
            const double distance = std::abs(std::sqrt(double(dx * dx + dy * dy)) - radius);
            if (distance >= 1.5)
                continue;
            auto &pixel = pixels[y * info.Width + x];
            // A nearby orbit point always wins over the cursor, even in a
            // crowded cluster. The center and all visit counts stay intact.
            if (pixel.r != background.r || pixel.g != background.g || pixel.b != background.b)
                continue;

            // Clockwise sectors, centered on twelve o'clock for the first one.
            const double angle = std::atan2(double(dx), double(-dy)) / sectorAngle;
            const int nearest = static_cast<int>(std::round(angle));
            const size_t slot = (nearest + sectors) % sectors;
            const size_t age = (activity.Latest + sectors - slot) % sectors;
            const double toEdge = (0.5 - std::abs(angle - nearest)) * radius * sectorAngle;
            const double edge = std::clamp(toEdge - halfGap + 0.5, 0.0, 1.0);
            const bool returned = activity.Endpoints[slot] == address;
            const Color16 ink = age == 0 ? current : returned ? Accent : guide;
            const double halfStroke = age == 0 ? 1.0 : 0.6;
            const double fade = returned ? 1.0 - 0.7 * double(age) / sectors : 1.0;
            const double opacity = fade * edge * std::clamp(halfStroke + 0.5 - distance, 0.0, 1.0);
            const auto blend = [opacity](uint16_t base, uint16_t color) {
                return static_cast<uint16_t>(std::lerp(double(base), double(color), opacity) + 0.5);
            };
            pixel = {blend(background.r, ink.r),
                     blend(background.g, ink.g),
                     blend(background.b, ink.b),
                     UINT16_MAX};
        }
    }
}

struct Point {
    double X, Y;
};

// Small monoline alphabet on an 8 by 12 design grid. Rasterizing short
// strokes avoids scaling a bitmap font and requires no platform fonts or
// text rendering context on the presenter thread.
template <class Draw>
void
Letter(char c, const Draw &draw)
{
    switch (c) {
        case '0':
            draw({{4, 0},
                  {2, 0.5},
                  {0.5, 2},
                  {0, 4},
                  {0, 8},
                  {0.5, 10},
                  {2, 11.5},
                  {4, 12},
                  {6, 11.5},
                  {7.5, 10},
                  {8, 8},
                  {8, 4},
                  {7.5, 2},
                  {6, 0.5},
                  {4, 0}});
            break;
        case '1':
            draw({{1, 2}, {4.5, 0}, {4.5, 12}});
            draw({{1, 12}, {8, 12}});
            break;
        case '2':
            draw({{0, 2.5}, {1, 1}, {3, 0}, {5.5, 0}, {7.5, 1.5}, {8, 3.5}, {7, 5.5}, {0, 12}, {8, 12}});
            break;
        case '3':
            draw({{0, 0},
                  {7.5, 0},
                  {3, 5},
                  {5, 5},
                  {7, 6},
                  {8, 8},
                  {7.5, 10.5},
                  {5, 12},
                  {2, 12},
                  {0, 10.5}});
            break;
        case '4':
            draw({{6, 12}, {6, 0}, {0, 8.5}, {8.5, 8.5}});
            break;
        case '5':
            draw({{7.5, 0},
                  {0.5, 0},
                  {0, 6},
                  {2.5, 5},
                  {5, 5},
                  {7, 6},
                  {8, 8},
                  {7.5, 10.5},
                  {5, 12},
                  {2, 12},
                  {0, 10.5}});
            break;
        case '6':
            draw({{7, 0.5},
                  {5, 0},
                  {3, 0.5},
                  {1, 2.5},
                  {0, 5.5},
                  {0, 8.5},
                  {1, 11},
                  {3, 12},
                  {5, 12},
                  {7, 11},
                  {8, 8.5},
                  {7, 6},
                  {5, 5},
                  {3, 5},
                  {1, 6},
                  {0, 8}});
            break;
        case '7':
            draw({{0, 0}, {8, 0}, {2.5, 12}});
            break;
        case '8':
            draw({{4, 5.5},
                  {1.5, 5},
                  {0.5, 3},
                  {1.5, 1},
                  {3.5, 0},
                  {5, 0},
                  {7, 1},
                  {7.5, 3},
                  {6.5, 5},
                  {4, 5.5},
                  {1.5, 6.5},
                  {0, 8.5},
                  {0.5, 10.5},
                  {3, 12},
                  {5, 12},
                  {7.5, 10.5},
                  {8, 8.5},
                  {6.5, 6.5},
                  {4, 5.5}});
            break;
        case '9':
            draw({{1, 11.5},
                  {3, 12},
                  {5, 11.5},
                  {7, 9.5},
                  {8, 6.5},
                  {8, 3.5},
                  {7, 1},
                  {5, 0},
                  {3, 0},
                  {1, 1},
                  {0, 3.5},
                  {1, 6},
                  {3, 7},
                  {5, 7},
                  {7, 6},
                  {8, 4}});
            break;
        case 'B':
            draw({{0, 12}, {0, 0}, {5, 0}, {7, 1}, {7.5, 3}, {7, 5}, {5, 6}, {0, 6}});
            draw({{5, 6}, {7, 7}, {8, 9}, {7, 11}, {5, 12}, {0, 12}});
            break;
        case 'G':
        case 'C':
            draw({{8, 1.5},
                  {6, 0},
                  {3, 0},
                  {1, 1.5},
                  {0, 4},
                  {0, 8},
                  {1, 10.5},
                  {3, 12},
                  {6, 12},
                  {8, 10.5}});
            if (c == 'G')
                draw({{8, 10.5}, {8, 6.5}, {5, 6.5}});
            break;
        case 'D':
            draw({{0, 12},
                  {0, 0},
                  {4, 0},
                  {6, 0.5},
                  {7.5, 2},
                  {8, 4},
                  {8, 8},
                  {7.5, 10},
                  {6, 11.5},
                  {4, 12},
                  {0, 12}});
            break;
        case 'E':
        case 'L':
            draw({{0, 0}, {0, 12}, {8, 12}});
            if (c == 'E') {
                draw({{0, 0}, {8, 0}});
                draw({{0, 6}, {6.5, 6}});
            }
            break;
        case 'I':
            draw({{4, 0}, {4, 12}});
            break;
        case 'M':
            draw({{0, 12}, {0, 0}, {4, 8}, {8, 0}, {8, 12}});
            break;
        case 'N':
            draw({{0, 12}, {0, 0}, {8, 12}, {8, 0}});
            break;
        case 'R':
        case 'P':
            draw({{0, 12}, {0, 0}, {5, 0}, {7, 1}, {8, 3}, {7, 5.5}, {5, 6.5}, {0, 6.5}});
            if (c == 'R')
                draw({{4.5, 6.5}, {8, 12}});
            break;
        case 'S':
            draw({{7.5, 1.5},
                  {5.5, 0},
                  {2.5, 0},
                  {0.5, 1.5},
                  {0.5, 3.5},
                  {2, 5},
                  {6, 6.5},
                  {8, 8.5},
                  {7.5, 10.5},
                  {5.5, 12},
                  {2.5, 12},
                  {0, 10.5}});
            break;
        case 'T':
            draw({{0, 0}, {8, 0}});
            draw({{4, 0}, {4, 12}});
            break;
        case 'U':
            draw({{0, 0}, {0, 8.5}, {1, 11}, {3, 12}, {5, 12}, {7, 11}, {8, 8.5}, {8, 0}});
            break;
        case '/':
            draw({{1, 13}, {7, -1}});
            break;
        case ',':
            draw({{3, 11}, {2, 14}});
            break;
    }
}

std::string
Grouped(uint64_t value)
{
    std::string digits = std::to_string(value);
    for (size_t end = digits.size(); end > 3; end -= 3)
        digits.insert(end - 3, 1, ',');
    return digits;
}

double
Advance(char c)
{
    if (c == ',')
        return 6;
    return c == ' ' || c == 'I' ? 7 : 12;
}

double
Length(std::string_view text)
{
    double length = 0;
    for (char c : text)
        length += Advance(c);
    return length;
}

void
Caption(std::span<Color16> pixels,
        size_t width,
        double scale,
        double left,
        std::string_view text,
        Color16 ink)
{
    // Compute the distance from a pixel center to the nearest point on
    // each segment, restricting the work to the segment's bounding box.
    const double radius = 0.88 * scale;
    const double reach = radius + 0.5;
    const auto project = [&](Point p) { return Point{(left + p.X) * scale, (15 + p.Y) * scale}; };
    const auto stroke = [&](std::initializer_list<Point> path) {
        auto from = project(*path.begin());
        for (auto it = path.begin() + 1; it != path.end(); ++it) {
            const auto to = project(*it);
            const double dx = to.X - from.X, dy = to.Y - from.Y;
            const double inverse = 1.0 / (dx * dx + dy * dy);
            const int x0 = int(std::floor(std::min(from.X, to.X) - reach));
            const int y0 = int(std::floor(std::min(from.Y, to.Y) - reach));
            for (int y = y0; y <= std::max(from.Y, to.Y) + reach; ++y) {
                for (int x = x0; x <= std::max(from.X, to.X) + reach; ++x) {
                    if (size_t(x) >= width || size_t(y) >= pixels.size() / width)
                        continue;
                    const double u = x + 0.5 - from.X, v = y + 0.5 - from.Y;
                    const double t = std::clamp((dx * u + dy * v) * inverse, 0.0, 1.0);
                    const double ex = u - dx * t, ey = v - dy * t;
                    const double alpha = std::clamp(reach - std::sqrt(ex * ex + ey * ey), 0.0, 1.0);
                    auto &pixel = pixels[size_t(y) * width + size_t(x)];
                    const auto blend = [alpha](uint16_t background, uint16_t color, uint16_t previous) {
                        return std::max(previous,
                                        uint16_t(std::lerp(double(background), double(color), alpha)));
                    };
                    pixel.r = blend(Strip.r, ink.r, pixel.r);
                    pixel.g = blend(Strip.g, ink.g, pixel.g);
                    pixel.b = blend(Strip.b, ink.b, pixel.b);
                }
            }
            from = to;
        }
    };
    for (char c : text) {
        if (c == 'I')
            left -= 2.5;
        Letter(c, stroke);
        left += Advance(c) + (c == 'I' ? 2.5 : 0.0);
    }
}

} // namespace

void
OrbitProgressFrame::Colorize(std::span<Color16> pixels)
{
    const auto width = Info.Width;
    if (!Density || !width || !Info.Height || width > SIZE_MAX / Info.Height ||
        pixels.size() != width * Info.Height)
        return;
    Density->Colorize(pixels);
    Density.reset();

    // The 42-unit strip scales from a 1080p reference. Omit the caption
    // when it would collide or consume more than a quarter of the image.
    const std::string_view backend = Info.CaptionLabel();
    const auto precision = Grouped(Info.ActiveLimbs) + " LIMBS";
    const auto completed = Grouped(Info.Completed);
    const auto limit = " / " + Grouped(Info.Limit);
    constexpr double padding = 20, gap = 28, height = 42;
    const double needed =
        2 * padding + Length(backend) + Length(precision) + Length(completed) + Length(limit) + 2 * gap;
    const double scale = std::min({std::clamp(double(std::min(width, Info.Height)) / 1080, 1.0, 3.0),
                                   double(width) / needed,
                                   double(Info.Height) / (4 * height)});
    const size_t strip = scale >= 0.8 ? size_t(std::lround(height * scale)) : 0;
    const size_t bar = std::max<size_t>(1, std::lround(2 * scale));
    DrawActivity(pixels, Info, strip + bar);
    std::fill_n(pixels.begin(), width * (strip + bar), Strip);
    if (strip) {
        const double right = double(width) / scale - padding - Length(limit);
        const auto band = pixels.first(strip * width);
        Caption(band, width, scale, padding, backend, Accent);
        Caption(band, width, scale, padding + Length(backend) + gap, precision, Muted);
        Caption(band, width, scale, right - Length(completed), completed, Label);
        Caption(band, width, scale, right, limit, Muted);
    }
    constexpr Color16 track{4140, 6580, 9340, UINT16_MAX};
    const double ratio = Info.Limit ? std::min(1.0, double(Info.Completed) / Info.Limit) : 0.0;
    const size_t filled = size_t(std::lround(ratio * width));
    for (size_t row = strip; row < strip + bar; ++row) {
        auto line = pixels.subspan(row * width, width);
        std::fill_n(line.begin(), filled, Accent);
        std::fill(line.begin() + filled, line.end(), track);
    }
}

} // namespace FractalShark
