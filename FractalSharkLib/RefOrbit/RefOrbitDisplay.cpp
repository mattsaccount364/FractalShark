#include "stdafx.h"

#include "RefOrbit/RefOrbitDisplay.h"
#include "RefOrbit/RefOrbitDrawing.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <format>
#include <map>
#include <ranges>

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

// Annotations go behind the histogram. Every accepted sample keeps its
// exact display pixel and visit color, including pixels crossed by a leader.
constexpr Color16 Rim{14600, 38600, 49000, UINT16_MAX};
constexpr Color16 Leader{10500, 24100, 30000, UINT16_MAX};
constexpr Color16 Lens{1250, 3360, 6050, UINT16_MAX};
constexpr Color16 Recent{14200, 55400, 65535, UINT16_MAX};
constexpr Color16 Newest{65535, 47000, 9600, UINT16_MAX};
constexpr Color16 CaptionInk{40500, 51200, 58000, UINT16_MAX};

struct Link {
    RefOrbitDrawing::Point Center, Source;
};

struct Box {
    double Left, Top, Right, Bottom;

    bool
    Contains(RefOrbitDrawing::Point p) const
    {
        return Left <= p.X && p.X <= Right && Top <= p.Y && p.Y <= Bottom;
    }

    bool
    Intersects(Box other) const
    {
        return Left <= other.Right && other.Left <= Right && Top <= other.Bottom && other.Top <= Bottom;
    }

    // A segment can miss a rectangle on either screen axis or along
    // the segment normal. Compare the center distance with the projected
    // half-size along that normal, avoiding slopes for vertical links.
    bool
    Crosses(Link link) const
    {
        const auto [a, b] = link;
        if (std::max(a.X, b.X) < Left || std::min(a.X, b.X) > Right || std::max(a.Y, b.Y) < Top ||
            std::min(a.Y, b.Y) > Bottom)
            return false;
        const double dx = b.X - a.X, dy = b.Y - a.Y;
        const double distance = std::abs(dx * (Top + Bottom - 2 * a.Y) - dy * (Left + Right - 2 * a.X));
        return distance <= std::abs(dx) * (Bottom - Top) + std::abs(dy) * (Right - Left);
    }
};

struct LensPosition {
    RefOrbitDrawing::Point Center;
    double CaptionY;
};

// Prefer the full wording at the normal font size. Shorten the wording
// before shrinking the type, always keeping both counts on the same line.
std::string
LensCaption(char id, std::string_view factor, size_t count, size_t historySize, double availableUnits)
{
    auto text = std::format("{}  {}x / {} OF {} SAMPLES", id, factor, count, historySize);
    if (RefOrbitDrawing::Length(text) <= availableUnits)
        return text;

    text = std::format("{}  {}x  {}/{}", id, factor, count, historySize);
    constexpr std::string_view suffix = " SAMPLES";
    if (RefOrbitDrawing::Length(text) + RefOrbitDrawing::Length(suffix) <= availableUnits)
        text += suffix;
    return text;
}

// Keep fixed candidate positions across live updates. Choose a smaller
// lens or omit it if the available margin is occupied. Text, the progress
// strip and both source markers are included in the collision test.
struct Layout {
    double Width, Height, Top, Scale;
    std::vector<RefOrbitDrawing::Point> Occupied;
    std::vector<Box> Reserved;
    std::vector<Link> Links;
    RefOrbitLensLayout *Live{};

    bool
    Free(Box box) const
    {
        return box.Left >= 0 && box.Right <= Width && box.Top >= Top && box.Bottom <= Height &&
               std::ranges::none_of(Reserved, [&](Box other) { return box.Intersects(other); }) &&
               std::ranges::none_of(Links, [&](Link link) { return box.Crosses(link); }) &&
               std::ranges::none_of(Occupied, [&](RefOrbitDrawing::Point p) { return box.Contains(p); });
    }

    std::optional<LensPosition>
    PlaceLens(double radius, bool second, RefOrbitDrawing::Point source, double textWidth)
    {
        // Round the outer clearance to whole pixels. A margin flush
        // with the left edge must have an exact zero bound, including
        // when the font scale is fractional on a small drawable.
        const double pad = std::ceil(9 * Scale);
        const double reach = radius + pad;
        const double caption = std::ceil(30 * Scale);
        const double side = std::max(reach, Width * 0.18);
        const double upper = std::max(Top + reach, Height / 3);
        const double lower = std::min(Height - reach - caption, Height * 2 / 3);
        // Prefer opposite corners for the two clusters.
        const double left = second ? Width - side : side;
        const double right = Width - left;
        const double first = second ? lower : upper;
        const double last = second ? upper : lower;
        const std::array<RefOrbitDrawing::Point, 8> positions{{{left, first},
                                                               {right, first},
                                                               {left, last},
                                                               {right, last},
                                                               {Width / 2, first},
                                                               {Width / 2, last},
                                                               {left, Height / 2},
                                                               {right, Height / 2}}};
        const size_t preferred = Live ? Live->Slots[second] : SIZE_MAX;
        // Try the previous slot first. A moving source, a new orbit point
        // or a wider caption can invalidate it even during the hold.
        for (size_t i = 0; i <= positions.size(); ++i) {
            const auto slot = i == 0 ? preferred : i - 1;
            if (slot >= positions.size() || (i && slot == preferred))
                continue;
            const auto p = positions[slot];
            // In a portrait window the source can be directly below
            // the lens. Move the caption above it to keep the link clear.
            const Link link{p, source};
            const double halfWidth = textWidth / 2 + pad;
            const bool above =
                Box{p.X - halfWidth, p.Y + radius, p.X + halfWidth, p.Y + radius + caption}.Crosses(
                    link);
            const Box bounds{p.X - reach,
                             p.Y - reach - (above ? caption : 0),
                             p.X + reach,
                             p.Y + reach + (above ? 0 : caption)};
            if (!Free(bounds) || std::ranges::any_of(Reserved, [&](Box other) {
                    return !other.Contains(source) && other.Crosses(link);
                }))
                continue;
            Reserved.push_back(bounds);
            Links.push_back(link);
            if (Live)
                Live->Slots[second] = slot;
            return LensPosition{p, above ? p.Y - radius - 22 * Scale : p.Y + radius + 10 * Scale};
        }
        return std::nullopt;
    }

    void
    Label(const RefOrbitDrawing::Canvas &canvas, RefOrbitDrawing::Point p, std::string_view text)
    {
        const double width = RefOrbitDrawing::Length(text) * Scale;
        const double x =
            std::clamp(p.X - width / 2, 4 * Scale, std::max(4 * Scale, Width - width - 4 * Scale));
        // The early approach to a cluster can extend beyond the source
        // ring. Try a few more line heights before sacrificing the label.
        for (double offset : {21.0, 39.0, 57.0}) {
            const double gap = offset * Scale;
            for (double y : {p.Y - gap - 12 * Scale, p.Y + gap}) {
                const Box area{x - 3 * Scale, y - 3 * Scale, x + width + 3 * Scale, y + 15 * Scale};
                if (Free(area)) {
                    canvas.Caption({x, y}, Scale, text, CaptionInk, RefOrbitDensity::Background);
                    Reserved.push_back(area);
                    return;
                }
            }
        }
    }
};

} // namespace

// A cluster only borrows the frozen history while this image is being
// drawn. Its point order is the order of the stored absolute returns.
struct RefOrbitDensity::Cluster {
    size_t Peak{};
    RefOrbitDrawing::Point Source{};
    std::vector<const Visit *> Samples;
    std::vector<RefOrbitDrawing::Point> Offsets;
    int64_t Exponent{};
    double Extent{};

    // Express each axis in units of its own largest nonzero component
    // before subtracting. For example, x can be constant near one while
    // y varies around 2^-3000. Converting y to binary64 first loses it.
    void
    Measure()
    {
        Offsets.resize(Samples.size());
        constexpr int64_t constant = INT64_MIN;
        const auto centerAxis = [&](HDRFloat<double> Visit::*axis, double RefOrbitDrawing::Point::*out) {
            int64_t exponent = constant;
            for (const auto *sample : Samples) {
                const auto value = sample->*axis;
                if (value.getMantissa() != 0)
                    exponent =
                        std::max(exponent, int64_t{value.getExp()} + std::ilogb(value.getMantissa()));
            }
            if (exponent == constant)
                return constant;
            double low = 2, high = -2;
            for (size_t i = 0; i < Samples.size(); ++i) {
                const auto value = Samples[i]->*axis;
                const auto shift = int64_t{value.getExp()} - exponent;
                const double v = value.getMantissa() == 0 || shift < INT_MIN
                                     ? 0
                                     : std::ldexp(value.getMantissa(), int(shift));
                Offsets[i].*out = v;
                low = std::min(low, v);
                high = std::max(high, v);
            }
            // Subtract the lower bound before centering so two adjacent
            // representable values remain symmetric about the origin.
            for (auto &p : Offsets)
                p.*out = (p.*out - low) - (high - low) / 2;
            return low == high ? constant : exponent;
        };
        const int64_t ex = centerAxis(&Visit::X, &RefOrbitDrawing::Point::X);
        const int64_t ey = centerAxis(&Visit::Y, &RefOrbitDrawing::Point::Y);
        Exponent = std::max(ex, ey);
        if (Exponent == constant)
            return;
        // Restore equal length units and orient the positive imaginary
        // axis upwards. Exponent differences may exceed an int.
        const auto scale = [&](int64_t e) {
            return e == constant || e - Exponent < INT_MIN ? 0.0 : std::ldexp(1.0, int(e - Exponent));
        };
        const double sx = scale(ex), sy = -scale(ey);
        for (auto &p : Offsets) {
            p.X *= sx;
            p.Y *= sy;
            Extent = std::max(Extent, std::hypot(p.X, p.Y));
        }
    }

    bool
    DrawLens(const RefOrbitDrawing::Canvas &canvas,
             Layout &layout,
             bool second,
             double pixelsPerUnit,
             size_t historySize) const
    {
        if (Extent == 0 || !std::isfinite(pixelsPerUnit) || pixelsPerUnit <= 0)
            return false;

        // Keep the factor relative to the overview as a power of two.
        // Only the display-sized factor is evaluated as a double. The
        // magnification itself can have thousands of bits in its exponent.
        int scaleExponent{};
        const double fraction = std::frexp(pixelsPerUnit, &scaleExponent);
        constexpr double usable = 0.9;       // Leave a margin inside the rim for the highlighted tip.
        constexpr double minimumFont = 0.76; // About nine physical pixels per capital letter.
        constexpr int64_t decimalLimit = 20; // Use powers beyond six decimal digits.
        const auto side = std::min(layout.Width, layout.Height);
        for (const double share : {0.22, 0.17, 0.13}) {
            const double radius = std::floor(side * share);
            const int power = std::ilogb(usable * radius / (Extent * fraction));
            const int64_t zoom = power - Exponent - scaleExponent;
            if (zoom < 1)
                return false;
            const auto factor = zoom < decimalLimit ? RefOrbitDrawing::Grouped(uint64_t{1} << zoom)
                                                    : std::format("2^{}", zoom);
            // Reserve one design unit for the half-stroke plus half a pixel
            // for antialiasing on each side, inside the padded lens bounds.
            const double available = 2 * (radius - std::ceil(layout.Scale + 0.5));
            const auto caption = LensCaption(
                second ? 'B' : 'A', factor, Samples.size(), historySize, available / layout.Scale);
            const auto units = RefOrbitDrawing::Length(caption);
            const double font = std::min(layout.Scale, available / units);
            if (font < minimumFont)
                continue;
            const double textWidth = units * font;
            const auto position = layout.PlaceLens(radius, second, Source, textWidth);
            if (!position)
                continue;

            const auto c = position->Center;
            const double dx = Source.X - c.X, dy = Source.Y - c.Y;
            const double length = std::hypot(dx, dy);
            const auto fromCenter = [&](double distance) {
                return RefOrbitDrawing::Point{c.X + dx * distance / length,
                                              c.Y + dy * distance / length};
            };
            canvas.Line(fromCenter(radius),
                        fromCenter(length - 15 * layout.Scale),
                        layout.Scale,
                        Leader,
                        Background);
            canvas.Disc(c, radius, Lens);
            canvas.Ring(c, radius, layout.Scale, Leader);
            canvas.Caption(
                {c.X - textWidth / 2, position->CaptionY}, font, caption, CaptionInk, Background);

            // Recent returns are brighter. The amber dot refers to the
            // last return in this cluster, even when the other one is active.
            const double magnified = std::ldexp(fraction, power);
            for (size_t i = 0; i < Offsets.size(); ++i) {
                const auto p = Offsets[i];
                const bool last = i + 1 == Offsets.size();
                const double light = 0.32 + 0.68 * double(i + 1) / Offsets.size();
                const Color16 ink{uint16_t(Recent.r * light),
                                  uint16_t(Recent.g * light),
                                  uint16_t(Recent.b * light),
                                  UINT16_MAX};
                canvas.Disc({c.X + p.X * magnified, c.Y + p.Y * magnified},
                            (last ? 3.5 : 1.75) * layout.Scale,
                            last ? Newest : ink);
            }
            return true;
        }
        return false;
    }
};

void
RefOrbitDensity::DrawReturns(std::span<Color16> pixels,
                             size_t reservedRows,
                             RefOrbitLensLayout *live) const
{
    const double side = double(std::min(m_Width, m_Height));
    // Leave small or crowded displays as plain density maps. A long
    // reference concentrated in two cells is still sparse at any duration.
    constexpr size_t minimumSide = 240;
    const auto sparseLimit = pixels.size() / 400; // at most 0.25% of the screen
    if (side < minimumSide || m_Tiles.size() > sparseLimit || m_Recent.empty())
        return;

    // Choose peaks from the recent window only. The full histogram can be
    // dominated by a previous part of a slowly drifting orbit. A row-major
    // tie break keeps the choice independent of the hash table's order.
    std::vector<const Visit *> visible;
    visible.reserve(m_Recent.size());
    for (size_t i = 0; i < m_Recent.size(); ++i) {
        const auto &sample = m_Recent[(m_Oldest + i) % m_Recent.size()];
        if (sample.Address != SIZE_MAX && sample.Address / m_Width >= reservedRows)
            visible.push_back(&sample);
    }
    const auto total = visible.size();
    if (!total)
        return;

    const auto point = [&](size_t address) {
        return RefOrbitDrawing::Point{double(address % m_Width) + 0.5, double(address / m_Width) + 0.5};
    };
    // Six overview pixels at 1080p keep almost-coincident returns
    // together, even if they straddle a tile or pixel boundary.
    const double clusterRadius = std::max(3.0, side / 180);
    const auto neighbors = [clusterRadius](RefOrbitDrawing::Point a, RefOrbitDrawing::Point b) {
        return std::abs(a.X - b.X) <= clusterRadius && std::abs(a.Y - b.Y) <= clusterRadius;
    };
    // Score the whole neighborhood, not just its busiest pixel. A compact
    // spiral spread over several cells can have more visits than a fixed
    // point. Combine identical addresses before scanning the bounded window.
    std::map<size_t, size_t> counts;
    for (const auto *sample : visible)
        ++counts[sample->Address];

    // A balanced cycle with up to eight branches can qualify. Count all
    // dominant groups toward the coverage test, independently of the two
    // available close-ups. A diffuse orbit should keep its plain overview.
    constexpr size_t maxGroups = 8;
    const size_t minimumVisits = (total + maxGroups - 1) / maxGroups;
    std::vector<Cluster> clusters;
    while (visible.size() >= minimumVisits) {
        Cluster cluster;
        size_t mostVisits = 0, peakCount = 0;
        for (const auto &[address, count] : counts) {
            const auto center = point(address);
            size_t visits = 0;
            for (const auto &[other, hits] : counts)
                if (neighbors(center, point(other)))
                    visits += hits;
            if (visits > mostVisits || (visits == mostVisits && count > peakCount)) {
                mostVisits = visits;
                peakCount = count;
                cluster.Peak = address;
                cluster.Source = center;
            }
        }
        if (mostVisits < minimumVisits)
            break;
        // Assign each return once, in its original time order.
        const auto remainder =
            std::stable_partition(visible.begin(), visible.end(), [&](const Visit *v) {
                return neighbors(point(v->Address), cluster.Source);
            });
        cluster.Samples.assign(visible.begin(), remainder);
        visible.erase(visible.begin(), remainder);
        for (const auto *sample : cluster.Samples)
            counts.erase(sample->Address);
        clusters.push_back(std::move(cluster));
    }
    if (visible.size() * 2 > total)
        return;

    Layout layout{
        double(m_Width), double(m_Height), double(reservedRows), std::clamp(side / 1080, 0.82, 2.5)};
    ForEachOccupied([&](size_t x, size_t y, uint64_t) {
        if (layout.Occupied.size() <= sparseLimit)
            layout.Occupied.push_back({x + 0.5, y + 0.5});
    });
    if (layout.Occupied.size() > sparseLimit)
        return;

    // Put A on the left (or above B in a tall window). When a rolling
    // window ends partway through a cycle, equally busy groups can differ
    // by one visit. Prefer opposite spatial extremes within that tie so
    // the labels do not rotate with the last sample.
    const auto before = [&](const Cluster &a, const Cluster &b) {
        if (m_Width >= m_Height && a.Source.X != b.Source.X)
            return a.Source.X < b.Source.X;
        return a.Peak < b.Peak;
    };
    const double ring = 14 * layout.Scale;
    for (auto &cluster : clusters) {
        cluster.Measure();
        const auto p = cluster.Source;
        layout.Reserved.push_back({p.X - ring, p.Y - ring, p.X + ring, p.Y + ring});
    }
    const auto busiest = [&](const Cluster *exclude) {
        const Cluster *choice = nullptr;
        // Greedy neighborhood selection above yields decreasing visit counts.
        size_t best = 0;
        for (const auto &cluster : clusters) {
            if (cluster.Extent == 0 || &cluster == exclude)
                continue;
            if (!choice)
                best = cluster.Samples.size();
            if (cluster.Samples.size() + 1 < best)
                break;
            if (!choice || (exclude ? before(*choice, cluster) : before(cluster, *choice)))
                choice = &cluster;
        }
        return choice;
    };
    const Cluster *first = busiest(nullptr);
    const Cluster *second = first ? busiest(first) : nullptr;
    if (second && before(*second, *first))
        std::swap(first, second);

    if (live) {
        layout.Live = live;
        // Preserve the subjects, never stale magnified pixels. A cluster
        // which has left the rolling history gives up its slot immediately.
        const auto retained = [&](size_t peak, const Cluster *other) -> const Cluster * {
            if (peak != SIZE_MAX)
                for (const auto &cluster : clusters)
                    if (&cluster != other && cluster.Extent && neighbors(point(peak), cluster.Source))
                        return &cluster;
            return nullptr;
        };
        const auto *a = retained(live->Peaks[0], nullptr);
        const auto *b = retained(live->Peaks[1], a);
        if (a || b) {
            first = a ? a : busiest(b);
            second = b ? b : busiest(first);
        }
        live->Peaks = {first ? first->Peak : SIZE_MAX, second ? second->Peak : SIZE_MAX};
    }

    const RefOrbitDrawing::Canvas canvas{pixels, m_Width};
    const double pixelsPerUnit = std::min(m_ScaleX, m_ScaleY);
    // Clipped samples still occupy the recent history. Panning can change
    // which points are visible without changing the denominator.
    for (const auto *focus : {first, second})
        if (focus && focus->DrawLens(canvas, layout, focus == second, pixelsPerUnit, m_Recent.size()))
            layout.Label(canvas, focus->Source, focus == second ? "B" : "A");

    for (const auto &cluster : clusters) {
        const auto p = cluster.Source;
        canvas.Ring(p, ring, 1.25 * layout.Scale, Rim);
        if (cluster.Extent == 0) {
            // Coincident positions have no extent to magnify. Show the
            // full pixel count, including visits before the recent window.
            const auto x = cluster.Peak % m_Width, y = cluster.Peak / m_Width;
            const auto offset = (y % TileSide) * m_Width + x % TileSide;
            const auto count =
                m_Tiles.at(cluster.Peak - offset)[(y % TileSide) * TileSide + x % TileSide];
            canvas.Disc(p, 4.5 * layout.Scale, Recent);
            layout.Label(
                canvas, p, RefOrbitDrawing::Grouped(count) + (count == 1 ? " VISIT" : " VISITS"));
        }
    }
}

void
RefOrbitDensity::Colorize(std::span<Color16> pixels, size_t reservedRows, RefOrbitLensLayout *live) const
{
    if (!m_Width || !m_Height || m_Width > SIZE_MAX / m_Height || pixels.size() != m_Width * m_Height)
        return;
    std::fill(pixels.begin(), pixels.end(), Background);
    DrawReturns(pixels, reservedRows, live);
    ForEachOccupied(
        [&](size_t x, size_t y, uint64_t visits) { pixels[y * m_Width + x] = VisitColor(visits); });
}

} // namespace FractalShark
