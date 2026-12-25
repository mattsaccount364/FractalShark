#include "stdafx.h"
#include "Exceptions.h"
#include "PaletteGeneration.h"

namespace FractalShark {
namespace {
constexpr Color16
Rgb(uint32_t rgb)
{
    return {static_cast<uint16_t>((rgb >> 16) * 257),
            static_cast<uint16_t>(((rgb >> 8) & 255) * 257),
            static_cast<uint16_t>((rgb & 255) * 257),
            0};
}

// Include both ends of the cycle. Only Patriotic emits an extra initial sample.
static constexpr Color16 DefaultStops[] = {Rgb(0),
                                           Rgb(0xff0000),
                                           Rgb(0xffff00),
                                           Rgb(0x00ff00),
                                           Rgb(0x00ffff),
                                           Rgb(0x0000ff),
                                           Rgb(0xff00ff),
                                           Rgb(0)};
static constexpr Color16 PatrioticStops[] = {Rgb(0xffffff), Rgb(0xb31942), Rgb(0x0a3161), Rgb(0xffffff)};
static constexpr Color16 SummerStops[] = {Rgb(0),
                                          Rgb(0xff0000),
                                          {0, 32767, 0, 0},
                                          Rgb(0xffff00),
                                          Rgb(0xffffff),
                                          {32767, 32767, 65535, 0},
                                          {65535, 43690, 0, 0},
                                          Rgb(0)};
static constexpr Color16 AbyssStops[] = {Rgb(0x030917),
                                         Rgb(0x0a234c),
                                         Rgb(0x126891),
                                         Rgb(0x16afa6),
                                         Rgb(0xabe7cd),
                                         Rgb(0xffe6bb),
                                         Rgb(0x1899ae),
                                         Rgb(0x123661),
                                         Rgb(0x030917)};
static constexpr Color16 EmberStops[] = {Rgb(0x0e071a),
                                         Rgb(0x3a0c36),
                                         Rgb(0x9a2741),
                                         Rgb(0xed622f),
                                         Rgb(0xffba52),
                                         Rgb(0xfff7dc),
                                         Rgb(0xe57141),
                                         Rgb(0x632141),
                                         Rgb(0x0e071a)};
static constexpr Color16 PorcelainStops[] = {Rgb(0xf8f1d9),
                                             Rgb(0xd4e4dc),
                                             Rgb(0x89b3cf),
                                             Rgb(0x366797),
                                             Rgb(0x143665),
                                             Rgb(0x071930),
                                             Rgb(0x3d7990),
                                             Rgb(0xcfab73),
                                             Rgb(0xf8f1d9)};
static constexpr Color16 OpalStops[] = {Rgb(0x0a071b),
                                        Rgb(0x38286c),
                                        Rgb(0x7942bd),
                                        Rgb(0xfd759e),
                                        Rgb(0xffd2a4),
                                        Rgb(0x8dfad8),
                                        Rgb(0x13869a),
                                        Rgb(0x153259),
                                        Rgb(0x0a071b)};
constexpr const char *Names[] = {"basic",
                                 "default",
                                 "patriotic",
                                 "summer",
                                 "random",
                                 "custom",
                                 "abyss",
                                 "ember",
                                 "porcelain",
                                 "opal"};
static_assert(std::size(Names) == static_cast<size_t>(FractalPaletteType::Num));
} // namespace

const char *
PaletteName(FractalPaletteType type)
{
    if (type >= FractalPaletteType::Num)
        throw FractalSharkSeriousException("Invalid palette type");
    return Names[static_cast<size_t>(type)];
}

PaletteSource
BuiltinPalette(FractalPaletteType type, uint32_t depth)
{
    const auto gradient = [depth, type]<size_t N>(const Color16(&stops)[N]) {
        const bool white = type == FractalPaletteType::Patriotic;
        return PaletteSource{stops, static_cast<uint32_t>(((N - 1) << depth) + white), depth, white};
    };
    switch (type) {
        case FractalPaletteType::Basic:
            return {};
        case FractalPaletteType::Default:
            return gradient(DefaultStops);
        case FractalPaletteType::Summer:
            return gradient(SummerStops);
        case FractalPaletteType::Patriotic:
            return gradient(PatrioticStops);
        case FractalPaletteType::Abyss:
            return gradient(AbyssStops);
        case FractalPaletteType::Ember:
            return gradient(EmberStops);
        case FractalPaletteType::Porcelain:
            return gradient(PorcelainStops);
        case FractalPaletteType::Opal:
            return gradient(OpalStops);
        default:
            throw FractalSharkSeriousException("Expected a built-in palette");
    }
}

std::vector<Color16>
GeneratePaletteCpu(PaletteSource source)
{
    if (!source.Count)
        return {};
    if (!source.IsGradient())
        return {source.Colors, source.Colors + source.Count};
    std::vector<Color16> result;
    result.reserve(source.Count);
    if (source.StartsWhite)
        result.push_back(source.Colors[0]);
    const uint32_t length = 1u << source.Depth;
    // The original FP64 interpolation is exact for up to 20 bits of sample
    // position and 16 bits of color. Truncation is part of the image format.
    for (size_t segment = 0; result.size() < source.Count; ++segment) {
        const auto a = source.Colors[segment], b = source.Colors[segment + 1];
        for (uint32_t step = 1; step <= length; ++step) {
            const auto component = [step, length](int from, int to) {
                return static_cast<uint16_t>(from + (static_cast<double>(to - from) / length) * step);
            };
            result.push_back({component(a.r, b.r), component(a.g, b.g), component(a.b, b.b), 0});
        }
    }
    return result;
}
} // namespace FractalShark
