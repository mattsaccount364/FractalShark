#pragma once

#include "GPU_Types.h"
#include "RenderOverlaySnapshot.h"

#include <span>
#include <string>
#include <string_view>

namespace FractalShark::RefOrbitDrawing {

// All coordinates and stroke widths are in physical pixels. Pixel (i,j)
// has its center at (i+0.5,j+0.5) in the native, top-down color buffer.
struct Point {
    double X, Y;
};

std::string Grouped(uint64_t value);
double Length(std::string_view text);

void AppendPinWarnings(RenderOverlaySnapshot &overlay,
                       std::span<const std::string> warnings,
                       size_t width,
                       size_t height);

struct Canvas {
    std::span<Color16> Pixels;
    size_t Width;

    void Caption(
        Point origin, double scale, std::string_view text, Color16 ink, Color16 background) const;
    void Line(Point from, Point to, double thickness, Color16 ink, Color16 background) const;
    void Disc(Point center, double radius, Color16 ink) const;
    void Ring(Point center, double radius, double thickness, Color16 ink) const;
};

} // namespace FractalShark::RefOrbitDrawing
