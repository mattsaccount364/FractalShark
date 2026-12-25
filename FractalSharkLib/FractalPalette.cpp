#include "stdafx.h"
#include "Exceptions.h"
#include "FractalPalette.h"
#include "ItersMemoryContainer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace FractalShark {

namespace {

constexpr size_t MaxCustomPaletteEntries = size_t{1} << FractalPalette::PaletteDepths.back();

[[noreturn]] void
ThrowCustomPaletteError(const std::filesystem::path &path, size_t lineNumber, const std::string &message)
{
    std::ostringstream error;
    error << "Custom palette \"" << path.string() << "\"";
    if (lineNumber != 0) {
        error << " line " << lineNumber;
    }
    error << ": " << message;
    throw FractalSharkSeriousException(error.str());
}

int32_t
ParseCustomPaletteComponent(const std::string &token,
                            const std::filesystem::path &path,
                            size_t lineNumber)
{
    const char *begin = token.data();
    if (!token.empty() && *begin == '+') {
        ++begin;
    }

    int32_t component = 0;
    const auto [end, error] = std::from_chars(begin, token.data() + token.size(), component, 10);
    if (error != std::errc{} || end != token.data() + token.size()) {
        ThrowCustomPaletteError(path, lineNumber, "components must be signed 32-bit decimal integers");
    }
    return component;
}

uint16_t
ConvertCustomPaletteComponent(int32_t component)
{
    constexpr int32_t MinComponent = 0;
    constexpr int32_t MaxComponent = 255;
    constexpr int32_t Color16Scale = 257;
    return static_cast<uint16_t>(std::clamp(component, MinComponent, MaxComponent) * Color16Scale);
}

uint16_t
InterpolateCustomPaletteComponent(uint16_t first,
                                  uint16_t second,
                                  uint64_t fraction,
                                  uint64_t denominator)
{
    const uint64_t weighted = static_cast<uint64_t>(first) * (denominator - fraction) +
                              static_cast<uint64_t>(second) * fraction;
    return static_cast<uint16_t>(weighted / denominator);
}

Color16
InterpolateCustomPaletteColor(const Color16 &first,
                              const Color16 &second,
                              uint64_t fraction,
                              uint64_t denominator)
{
    return {InterpolateCustomPaletteComponent(first.r, second.r, fraction, denominator),
            InterpolateCustomPaletteComponent(first.g, second.g, fraction, denominator),
            InterpolateCustomPaletteComponent(first.b, second.b, fraction, denominator),
            0};
}

} // namespace

FractalPalette::FractalPalette()
{
    SetDefaults();
    CreateNewRandomPalette();
}

void
FractalPalette::SetDefaults()
{
    m_Mapping = {};
    m_PaletteDepthIndex = static_cast<int>(DefaultPaletteDepthIndex);
    m_PaletteAuxDepth = 0;
    m_WhichPalette = FractalPaletteType::Default;
}

void
FractalPalette::UsePaletteType(FractalPaletteType type)
{
    if (type == FractalPaletteType::Custom && !HasCustomPalette()) {
        throw FractalSharkSeriousException("No custom palette has been loaded");
    }

    m_WhichPalette = type;
}

FractalPaletteType
FractalPalette::GetPaletteType() const
{
    return m_WhichPalette;
}

bool
FractalPalette::HasCustomPalette() const
{
    return !m_CustomSource.empty();
}

void
FractalPalette::LoadCustomPalette(const std::filesystem::path &path)
{
    std::ifstream input(path);
    if (!input) {
        ThrowCustomPaletteError(path, 0, "could not open file");
    }

    std::vector<Color16> sourceColors;
    sourceColors.reserve(1u << DefaultPaletteDepth);

    std::string line;
    size_t lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;

        std::istringstream fields(line);
        std::string redToken;
        if (!(fields >> redToken)) {
            continue;
        }
        if (redToken.starts_with('#') || redToken.starts_with("//")) {
            continue;
        }

        std::string greenToken;
        std::string blueToken;
        if (!(fields >> greenToken >> blueToken)) {
            ThrowCustomPaletteError(path, lineNumber, "expected at least three RGB components");
        }

        if (sourceColors.size() == MaxCustomPaletteEntries) {
            ThrowCustomPaletteError(
                path, lineNumber, "contains more entries than the maximum supported palette depth");
        }

        sourceColors.push_back(
            {ConvertCustomPaletteComponent(ParseCustomPaletteComponent(redToken, path, lineNumber)),
             ConvertCustomPaletteComponent(ParseCustomPaletteComponent(greenToken, path, lineNumber)),
             ConvertCustomPaletteComponent(ParseCustomPaletteComponent(blueToken, path, lineNumber)),
             0});
    }

    if (input.bad()) {
        ThrowCustomPaletteError(path, 0, "failed while reading file");
    }
    if (sourceColors.empty()) {
        ThrowCustomPaletteError(path, 0, "contains no RGB entries");
    }

    m_CustomSource = std::move(sourceColors);
    ++m_PaletteGeneration;
}

uint32_t
FractalPalette::GetPaletteDepthFromIndex(size_t index) const
{
    if (index < PaletteDepths.size()) {
        return PaletteDepths[index];
    }

    return DefaultPaletteDepth;
}

void
FractalPalette::UsePalette(int depth)
{
    m_PaletteDepthIndex = 0;
    for (size_t i = 0; i < PaletteDepths.size(); ++i) {
        if (depth >= 0 && PaletteDepths[i] == static_cast<uint32_t>(depth)) {
            m_PaletteDepthIndex = static_cast<int>(i);
            break;
        }
    }
}

void
FractalPalette::UseNextPaletteDepth()
{
    m_PaletteDepthIndex = (m_PaletteDepthIndex + 1) % static_cast<int>(PaletteDepths.size());
}

void
FractalPalette::SetPaletteAuxDepth(int32_t depth)
{
    if (depth < 0 || depth > 16) {
        return;
    }

    m_PaletteAuxDepth = depth;
}

void
FractalPalette::UseNextPaletteAuxDepth(int32_t inc)
{
    if (inc < -5 || inc > 5 || inc == 0) {
        return;
    }

    if (inc < 0) {
        if (m_PaletteAuxDepth == 0) {
            m_PaletteAuxDepth = 17 + inc;
        } else {
            m_PaletteAuxDepth += inc;
        }
    } else {
        if (m_PaletteAuxDepth >= 16) {
            m_PaletteAuxDepth = -1 + inc;
        } else {
            m_PaletteAuxDepth += inc;
        }
    }
}

uint32_t
FractalPalette::GetPaletteDepth() const
{
    return GetPaletteDepthFromIndex(m_PaletteDepthIndex);
}

void
FractalPalette::ResetPaletteRotation()
{
    m_Mapping.Rotation = 0;
}

void
FractalPalette::RotatePalette(int delta, IterTypeFull maxIters)
{
    m_Mapping.Rotation += delta;
    if (m_Mapping.Rotation >= maxIters) {
        m_Mapping.Rotation = 0;
    }
}

void
FractalPalette::CreateNewRandomPalette()
{
    std::mt19937 generator(std::random_device{}());
    constexpr unsigned levels = 5;
    std::uniform_int_distribution<unsigned> level(0, levels - 1);
    auto channel = [&] { return static_cast<uint16_t>(level(generator) * (65535 / (levels - 1))); };
    // Select endpoints once so all depths sample the same cyclic gradient.
    RandomStops stops{};
    for (size_t i = 1; i + 1 < stops.size(); ++i)
        stops[i] = {channel(), channel(), channel(), 0};
    SetRandomStops(stops);
}

void
FractalPalette::SetRandomStops(const RandomStops &stops)
{
    m_RandomStops = stops;
    ++m_PaletteGeneration;
}

IterTypeFull
FractalPalette::GetPaletteRotation() const
{
    return m_Mapping.Rotation;
}

int
FractalPalette::GetPaletteDepthIndex() const
{
    return m_PaletteDepthIndex;
}

int32_t
FractalPalette::GetAuxDepth() const
{
    return m_PaletteAuxDepth;
}

PaletteSource
FractalPalette::GetSource() const
{
    const auto depth = GetPaletteDepth();
    if (m_WhichPalette == FractalPaletteType::Random)
        return {m_RandomStops.data(),
                static_cast<uint32_t>(m_RandomStops.size() - 1) << depth,
                depth,
                false};
    if (m_WhichPalette == FractalPaletteType::Custom)
        return {GetHostColors().data(), 1u << depth};
    return BuiltinPalette(m_WhichPalette, depth);
}

const std::vector<Color16> &
FractalPalette::GetHostColors() const
{
    std::lock_guard lock(m_CacheMutex);
    const auto depth = GetPaletteDepth();
    if (m_CachedType == m_WhichPalette && m_CachedDepth == depth &&
        m_CachedGeneration == m_PaletteGeneration)
        return m_HostColors;
    if (m_WhichPalette == FractalPaletteType::Custom) {
        // The last source entry blends back to the first. Multiply before
        // dividing so a map of arbitrary length keeps its exact RGB8 samples.
        const size_t count = size_t{1} << depth;
        std::vector<Color16> colors(count);
        for (size_t i = 0; i < count; ++i) {
            const uint64_t position = i * m_CustomSource.size();
            const auto index = position / count;
            colors[i] =
                InterpolateCustomPaletteColor(m_CustomSource[index],
                                              m_CustomSource[(index + 1) % m_CustomSource.size()],
                                              position % count,
                                              count);
        }
        m_HostColors = std::move(colors);
    } else {
        m_HostColors = GeneratePaletteCpu(GetSource());
    }
    m_CachedType = m_WhichPalette;
    m_CachedDepth = depth;
    m_CachedGeneration = m_PaletteGeneration;
    return m_HostColors;
}

std::vector<Color16>
FractalPalette::GetSnapshotColors(IterTypeFull limit) const
{
    if (m_WhichPalette != FractalPaletteType::Basic)
        return GetHostColors();
    // The file encoders consume tables. One complete period reproduces the
    // live grayscale product including its wrap at 16 bits.
    constexpr uint32_t levels = 1u << 16;
    const auto factor = !m_Mapping.Fitted() && limit && limit <= levels ? levels / limit : 1;
    std::vector<Color16> result(levels);
    for (uint32_t i = 0; i < levels; ++i) {
        const auto gray = static_cast<uint16_t>(i * factor);
        result[i] = {gray, gray, gray, 0};
    }
    return result;
}

void
FractalPalette::Fit(const ItersMemoryContainer &iters, IterTypeFull limit)
{
    auto fit = [&]<typename T>() {
        // Select actual sample ranks, including AA but excluding row padding
        // and interior points. Never permute the retained iteration buffer.
        std::vector<T> escaped;
        const auto counts = iters.GetIters<T>();
        for (size_t y = 0; y < iters.m_Height; ++y)
            for (size_t x = 0; x < iters.m_Width; ++x)
                if (counts[y * iters.m_RoundedWidth + x] < limit)
                    escaped.push_back(counts[y * iters.m_RoundedWidth + x]);
        if (escaped.empty())
            return;
        const auto trim = escaped.size() / 100;
        const auto lower = escaped.begin() + trim;
        const auto upper = escaped.end() - 1 - trim;
        std::nth_element(escaped.begin(), lower, escaped.end());
        const auto low = *lower;
        std::nth_element(lower, upper, escaped.end());
        if (low < *upper) {
            m_Mapping.Low = low;
            m_Mapping.High = *upper;
        }
    };
    if (iters.GetIterType() == IterTypeEnum::Bits32)
        fit.operator()<uint32_t>();
    else
        fit.operator()<uint64_t>();
}

} // namespace FractalShark
