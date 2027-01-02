#include "stdafx.h"

#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitDrawing.h"
#include "RefOrbit/RefOrbitProgress.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <string_view>

namespace FractalShark {

const char *
RefOrbitProgressInfo::Generator() const
{
    return RefOrbitBackendPolicy::ProgressGenerator(Backend);
}

const char *
RefOrbitProgressInfo::CaptionLabel() const
{
    return RefOrbitBackendPolicy::ProgressCaption(Backend);
}

uint64_t
RefOrbitProgress::CpuStride(uint64_t advances, std::chrono::steady_clock::duration elapsed)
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
RefOrbitProgressInfo::Description() const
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
RefOrbitProgress::Initialize()
{
    // Match the stored view's MPIR-to-double conversion. Rounding to double
    // before applying the aspect ratio can move z0 to an adjacent pixel.
    // Only the two initial half-extents need this calculation, once per
    // preview. Allow bits for the dimension, zoom mantissa and result
    // mantissa without allocating at the precision of the reference orbit.
    constexpr auto projectionBits =
        std::numeric_limits<size_t>::digits + 2 * std::numeric_limits<double>::digits;
    HighPrecision denominator{HighPrecision::SetPrecision::True, projectionBits};
    mpf_set_d(denominator.backend(), RefOrbitDisplay::InitialZoom);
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
DrawActivity(std::span<Color16> pixels, const RefOrbitProgressInfo &info, size_t stripRows)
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
    constexpr auto background = RefOrbitDensity::Background;
    constexpr int sectors = static_cast<int>(RefOrbitActivity::Slots);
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

} // namespace

void
RefOrbitProgressFrame::Colorize(std::span<Color16> pixels)
{
    const auto width = Info.Width;
    if (!Density || !width || !Info.Height || width > SIZE_MAX / Info.Height ||
        pixels.size() != width * Info.Height)
        return;
    // The 42-unit strip scales from a 1080p reference. Omit the caption
    // when it would collide or consume more than a quarter of the image.
    // The overlay has a deliberately small uppercase stroke alphabet.
    std::string backend = Info.CaptionLabel();
    for (auto &c : backend)
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    const auto precision = RefOrbitDrawing::Grouped(Info.ActiveLimbs) + " LIMBS";
    const auto completed = RefOrbitDrawing::Grouped(Info.Completed);
    const auto limit = " / " + RefOrbitDrawing::Grouped(Info.Limit);
    constexpr double padding = 20, gap = 28, height = 42;
    const double needed = 2 * padding + RefOrbitDrawing::Length(backend) +
                          RefOrbitDrawing::Length(precision) + RefOrbitDrawing::Length(completed) +
                          RefOrbitDrawing::Length(limit) + 2 * gap;
    const double scale = std::min({std::clamp(double(std::min(width, Info.Height)) / 1080, 1.0, 3.0),
                                   double(width) / needed,
                                   double(Info.Height) / (4 * height)});
    const size_t strip = scale >= 0.8 ? size_t(std::lround(height * scale)) : 0;
    const size_t bar = std::max<size_t>(1, std::lround(2 * scale));
    StripScale = strip ? scale : 0;
    Density->Colorize(pixels, strip + bar, &Lenses);
    Density.reset();
    DrawActivity(pixels, Info, strip + bar);
    std::fill_n(pixels.begin(), width * (strip + bar), Strip);
    if (strip) {
        const double right = double(width) / scale - padding - RefOrbitDrawing::Length(limit);
        const RefOrbitDrawing::Canvas band{pixels.first(strip * width), width};
        const auto caption = [&](double left, std::string_view text, Color16 ink) {
            band.Caption({left * scale, 15 * scale}, scale, text, ink, Strip);
        };
        caption(padding, backend, Accent);
        caption(padding + RefOrbitDrawing::Length(backend) + gap, precision, Muted);
        caption(right - RefOrbitDrawing::Length(completed), completed, Label);
        caption(right, limit, Muted);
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

bool
RefOrbitProgressFrame::RefreshStatus(std::span<Color16> pixels,
                                     RefOrbitPhase phase,
                                     std::chrono::steady_clock::time_point now)
{
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - Presented).count();
    if (!StripScale || elapsed <= IdleSeconds || pixels.size() != Info.Width * Info.Height)
        return false;
    IdleSeconds = elapsed;
    // Replace just the left caption once per second. Seconds refer to the
    // age of the last visible orbit point, not a predicted completion time.
    const auto label = [&]() -> const char * {
        switch (phase) {
            case RefOrbitPhase::Fitting:
                return "FITTING POLYNOMIAL";
            case RefOrbitPhase::Interpolating:
                return "INTERPOLATING";
            case RefOrbitPhase::Recovering:
                return "REPLAYING ORBIT";
            case RefOrbitPhase::Rendering:
                return "RENDERING";
            case RefOrbitPhase::Advancing:
                switch (Info.Backend) {
                    case RefOrbitProgressBackend::Ntt:
                    case RefOrbitProgressBackend::HierarchicalGpuNtt:
                        return "GPU NTT BATCH";
                    case RefOrbitProgressBackend::Direct:
                    case RefOrbitProgressBackend::HierarchicalGpuDirect:
                        return "GPU DIRECT BATCH";
                    default:
                        return "ADVANCING ORBIT";
                }
        }
        return "ORBIT";
    };
    constexpr double padding = 20;
    const auto counter =
        RefOrbitDrawing::Grouped(Info.Completed) + " / " + RefOrbitDrawing::Grouped(Info.Limit);
    const auto available =
        double(Info.Width) / StripScale - 3 * padding - RefOrbitDrawing::Length(counter);
    const auto caption = std::format("{}  {} S", label(), elapsed);
    const auto font = std::min(StripScale, StripScale * available / RefOrbitDrawing::Length(caption));
    if (font < 0.65)
        return false;
    const size_t rows = std::lround(42 * StripScale);
    auto strip = pixels.first(rows * Info.Width);
    const size_t leftWidth = size_t((padding + available) * StripScale);
    for (size_t y = 0; y < rows; ++y)
        std::fill_n(strip.begin() + y * Info.Width, leftWidth, Strip);
    const RefOrbitDrawing::Canvas band{strip, Info.Width};
    band.Caption({padding * StripScale, 15 * StripScale}, font, caption, Accent, Strip);
    return true;
}

} // namespace FractalShark
