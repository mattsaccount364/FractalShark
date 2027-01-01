#include "stdafx.h"

#include "RefOrbit/RefOrbitDrawing.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace FractalShark::RefOrbitDrawing {
namespace {

// Small monoline alphabet on an 8 by 12 design grid. Rasterizing short
// strokes avoids scaling a bitmap font and requires no platform fonts or
// text rendering context on the presenter thread.
template <class Draw>
void
Letter(char c, const Draw &draw)
{
    switch (c) {
        case 'O':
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
        case 'A':
            draw({{0, 12}, {4, 0}, {8, 12}});
            draw({{1.5, 7.5}, {6.5, 7.5}});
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
        case 'F':
            draw({{0, 12}, {0, 0}, {8, 0}});
            draw({{0, 6}, {6.5, 6}});
            break;
        case 'H':
            draw({{0, 0}, {0, 12}});
            draw({{0, 6}, {8, 6}});
            draw({{8, 0}, {8, 12}});
            break;
        case '-':
            draw({{1, 6}, {7, 6}});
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
        case 'W':
            draw({{0, 0}, {1, 12}, {4, 5}, {7, 12}, {8, 0}});
            break;
        case 'Y':
            draw({{0, 0}, {4, 6}, {8, 0}});
            draw({{4, 6}, {4, 12}});
            break;
        case 'V':
            draw({{0, 0}, {4, 12}, {8, 0}});
            break;
        case 'x':
            draw({{1, 4}, {7, 10}});
            draw({{1, 10}, {7, 4}});
            break;
        case '^':
            draw({{0, 5}, {4, 0}, {8, 5}});
            break;
        case '/':
            draw({{1, 13}, {7, -1}});
            break;
        case ',':
            draw({{3, 11}, {2, 14}});
            break;
    }
}

double
Advance(char c)
{
    if (c == ',')
        return 6;
    return c == ' ' || c == 'I' ? 7 : 12;
}

// The preview bitmap and the OpenGL overlay use the same stroke font.
template <class Draw>
void
TraceCaption(Point origin, double scale, std::string_view text, const Draw &line)
{
    const auto project = [&](Point p) { return Point{origin.X + p.X * scale, origin.Y + p.Y * scale}; };
    const auto stroke = [&](std::initializer_list<Point> path) {
        auto from = project(*path.begin());
        for (auto it = path.begin() + 1; it != path.end(); ++it) {
            const auto to = project(*it);
            line(from, to);
            from = to;
        }
    };
    for (char c : text) {
        if (c == 'I')
            origin.X -= 2.5 * scale;
        Letter(c, stroke);
        origin.X += scale * (Advance(c) + (c == 'I' ? 2.5 : 0.0));
    }
}

Color16
Blend(Color16 base, Color16 ink, double coverage)
{
    const auto blend = [coverage](uint16_t a, uint16_t b) {
        return static_cast<uint16_t>(std::lerp(double(a), double(b), coverage));
    };
    return {blend(base.r, ink.r), blend(base.g, ink.g), blend(base.b, ink.b), UINT16_MAX};
}

// The one-pixel coverage ramp is shared by filled points and thin outlines.
// Bound the scan to the drawable, including markers clipped by the viewport.
void
Radial(const Canvas &canvas, Point center, double inner, double outer, Color16 ink)
{
    const double reach = outer + 0.5;
    // The interior of a large ring is empty. Reject it before computing
    // distances for the narrow antialiased edge.
    const double hole = std::max(0.0, inner - 0.5);
    const int left = std::max(0, int(std::floor(center.X - reach)));
    const int right = std::min(int(canvas.Width), int(std::ceil(center.X + reach)));
    const int top = std::max(0, int(std::floor(center.Y - reach)));
    const int bottom =
        std::min(int(canvas.Pixels.size() / canvas.Width), int(std::ceil(center.Y + reach)));
    for (int y = top; y < bottom; ++y) {
        const double dy = y + 0.5 - center.Y;
        for (int x = left; x < right; ++x) {
            const double dx = x + 0.5 - center.X;
            const double squared = dx * dx + dy * dy;
            if (squared >= reach * reach || squared < hole * hole)
                continue;
            auto &pixel = canvas.Pixels[size_t(y) * canvas.Width + x];
            if (inner <= 0 && squared <= (outer - 0.5) * (outer - 0.5)) {
                pixel = ink;
                continue;
            }
            const double distance = std::sqrt(squared);
            const double edge =
                inner > 0 ? std::min(reach - distance, distance - inner + 0.5) : reach - distance;
            if (edge > 0)
                pixel = Blend(pixel, ink, std::min(1.0, edge));
        }
    }
}

} // namespace

std::string
Grouped(uint64_t value)
{
    std::string digits = std::to_string(value);
    for (size_t end = digits.size(); end > 3; end -= 3)
        digits.insert(end - 3, 1, ',');
    return digits;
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
Canvas::Disc(Point center, double radius, Color16 ink) const
{
    Radial(*this, center, 0, radius, ink);
}

void
Canvas::Ring(Point center, double radius, double thickness, Color16 ink) const
{
    Radial(*this, center, radius - thickness / 2, radius + thickness / 2, ink);
}

void
Canvas::Line(Point from, Point to, double thickness, Color16 ink, Color16 background) const
{
    const double dx = to.X - from.X, dy = to.Y - from.Y;
    const double squared = dx * dx + dy * dy;
    if (squared == 0)
        return;
    const double reach = (thickness + 1) / 2;
    // Partition long leaders into short bounding boxes. Evaluate distances
    // against the whole segment so the subdivisions leave no visible joints.
    constexpr double sectionLength = 12;
    const int sections = int(std::ceil(std::max(std::abs(dx), std::abs(dy)) / sectionLength));
    Point a = from;
    for (int i = 1; i <= sections; ++i) {
        const Point b{from.X + dx * i / sections, from.Y + dy * i / sections};
        const int x0 = std::max(0, int(std::floor(std::min(a.X, b.X) - reach)));
        const int y0 = std::max(0, int(std::floor(std::min(a.Y, b.Y) - reach)));
        const int x1 = std::min(int(Width), int(std::ceil(std::max(a.X, b.X) + reach)));
        const int y1 = std::min(int(Pixels.size() / Width), int(std::ceil(std::max(a.Y, b.Y) + reach)));
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const double u = x + 0.5 - from.X, v = y + 0.5 - from.Y;
                const double t = std::clamp((dx * u + dy * v) / squared, 0.0, 1.0);
                const double ex = u - dx * t, ey = v - dy * t;
                const double alpha = std::clamp(reach - std::sqrt(ex * ex + ey * ey), 0.0, 1.0);
                if (alpha == 0)
                    continue;
                auto &pixel = Pixels[size_t(y) * Width + x];
                // Use peak coverage where strokes meet, including glyph corners.
                const auto color = Blend(background, ink, alpha);
                pixel.r = std::max(pixel.r, color.r);
                pixel.g = std::max(pixel.g, color.g);
                pixel.b = std::max(pixel.b, color.b);
            }
        }
        a = b;
    }
}

void
Canvas::Caption(Point origin, double scale, std::string_view text, Color16 ink, Color16 background) const
{
    TraceCaption(origin, scale, text, [&](Point from, Point to) {
        Line(from, to, 1.76 * scale, ink, background);
    });
}

void
AppendPinWarnings(RenderOverlaySnapshot &overlay,
                  std::span<const std::string> warnings,
                  size_t width,
                  size_t height)
{
    if (warnings.empty() || !width || !height)
        return;
    constexpr std::string_view title = "PINNED ORBIT - DETAIL MAY BE MISSING";
    constexpr double lineHeight = 20; // twelve units of ink and eight of leading
    double longest = Length(title);
    for (const auto &warning : warnings)
        longest = std::max(longest, Length(warning));
    const double scale =
        std::min({1.25, width / (longest + 16), height / ((warnings.size() + 1) * lineHeight + 8)});
    // Lay out at the bottom left, then invert the font's downward Y axis.
    Point origin{8 * scale, -(warnings.size() * lineHeight + 16) * scale};
    const auto pixel = [](Point p) {
        return RenderOverlayPoint{int(std::lround(p.X)), int(std::lround(-p.Y))};
    };
    const auto draw = [&](std::string_view text) {
        TraceCaption(origin, scale, text, [&](Point from, Point to) {
            overlay.PinWarningLines.push_back({pixel(from), pixel(to)});
        });
        origin.Y += lineHeight * scale;
    };
    draw(title);
    for (auto warning : warnings) {
        for (auto &c : warning)
            if (c >= 'a' && c <= 'z')
                c = char(c - 'a' + 'A');
        draw(warning);
    }
}

} // namespace FractalShark::RefOrbitDrawing
