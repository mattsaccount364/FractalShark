#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace FractalShark {

struct Color16 {
    uint16_t r, g, b, a;
};

enum class FractalPaletteType : size_t {
    Basic = 0,
    Default,
    Patriotic,
    Summer,
    Random,
    Custom,
    Abyss,
    Ember,
    Porcelain,
    Opal,
    Num
};

// A gradient borrows consecutive endpoints including the initial color. A table
// borrows Count already interpolated colors (custom maps). Basic needs neither.
struct PaletteSource {
    const Color16 *Colors{};
    uint32_t Count{};
    uint32_t Depth{};
    bool StartsWhite{};
    bool
    IsGradient() const
    {
        return Depth != 0;
    }
};

PaletteSource BuiltinPalette(FractalPaletteType type, uint32_t depth);
std::vector<Color16> GeneratePaletteCpu(PaletteSource source);
const char *PaletteName(FractalPaletteType type);

// A disabled fit has equal endpoints. These are raw sample counts, never pixel
// averages or frame-relative percentages, so the fit can survive navigation.
struct PaletteMapping {
    uint64_t Rotation{};
    uint64_t Low{};
    uint64_t High{};

#ifdef __CUDACC__
    __host__ __device__
#endif
        bool
        Fitted() const
    {
        return Low < High;
    }

    // floor(value * scale / span), with value < span <= INT64_MAX and a
    // palette-sized scale. Only very wide iteration ranges need long division.
#ifdef __CUDACC__
    __host__ __device__
#endif
        static uint64_t
        Scale(uint64_t value, uint64_t span, uint32_t scale)
    {
        if (!scale || value <= UINT64_MAX / scale)
            return value * scale / span;
        uint64_t quotient = 0, remainder = 0;
        for (uint32_t bit = 1u << 31; bit; bit >>= 1) {
            quotient *= 2;
            remainder *= 2;
            if (remainder >= span) {
                remainder -= span;
                ++quotient;
            }
            if (scale & bit) {
                remainder += value;
                if (remainder >= span) {
                    remainder -= span;
                    ++quotient;
                }
            }
        }
        return quotient;
    }

    // Escape classification precedes this operation. The legacy path saturates
    // before the auxiliary shift. For fitted colors, quantize the range and the
    // sample identically, then rotate the resulting palette index cyclically.
#ifdef __CUDACC__
    __host__ __device__
#endif
        uint64_t
        Index(uint64_t count, uint32_t size, uint32_t aux, uint64_t maximum) const
    {
        if (!Fitted()) {
            const uint64_t rotated =
                count >= maximum || Rotation >= maximum - count ? maximum : count + Rotation;
            return (rotated >> aux) % size;
        }
        const auto shift = (High >> aux) == (Low >> aux) ? 0u : aux;
        const uint64_t low = Low >> shift, high = High >> shift, sample = count >> shift;
        uint64_t index = 0;
        if (sample > low) {
            const uint64_t distance = sample - low;
            const uint64_t span = high - low;
            if (distance <= span / 2) {
                index = Scale(distance, span, size - 1);
            } else {
                // For x = distance/span use (7x-2)/(8x-1). It meets the linear
                // part with unit slope and approaches 7/8, leaving detail above
                // the 99th percentile instead of flattening it to the final stop.
                // Compute 1/x in Q30 after subtracting the 64-bit origin. Its
                // range is [0,2), and the final product fits even for uint32 sizes.
                constexpr uint32_t unit = 1u << 30;
                const uint64_t reciprocal = span >= distance
                                                ? unit + Scale(span - distance, distance, unit)
                                                : Scale(span, distance, unit);
                index = (7ull * unit - 2 * reciprocal) * (size - 1) / (8ull * unit - reciprocal);
            }
        }
        return (index + ((Rotation >> aux) % size)) % size;
    }

    // Apply only to escaped samples, after rotation and before AA averaging.
    // A dark custom stop can still obscure the boundary. Lift all channels
    // equally just enough to reach the floor, preserving channel differences.
#ifdef __CUDACC__
    __host__ __device__
#endif
        Color16
        EscapedColor(uint64_t count, Color16 color) const
    {
        constexpr uint32_t peakFloor = 48 * 257; // 48/255 in RGB16
        if (!Fitted() || count <= Low || color.r >= peakFloor || color.g >= peakFloor ||
            color.b >= peakFloor)
            return color;
        const auto span = High - Low;
        const auto distance = count - Low;
        if (distance <= span / 2)
            return color;
        const auto target = distance >= span ? peakFloor : Scale(2 * distance - span, span, peakFloor);
        const auto rg = color.r > color.g ? color.r : color.g;
        const auto peak = rg > color.b ? rg : color.b;
        if (peak < target) {
            const auto lift = static_cast<uint16_t>(target - peak);
            color.r += lift;
            color.g += lift;
            color.b += lift;
        }
        return color;
    }
};

} // namespace FractalShark
