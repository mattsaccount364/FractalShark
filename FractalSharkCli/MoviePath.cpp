#include "stdafx.h"

#include "MovieJob.h"
#include "PointZoomBBConverter.h"
#include "ViewInput.h"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace FractalShark::Cli {
namespace {
constexpr uint64_t ScaleBits = 256;
constexpr uint64_t MaximumFrames = INT32_MAX;

uint64_t
Number(const std::string &value, const std::string &key)
{
    uint64_t result{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw FractalSharkSeriousException("Invalid keyframe integer: " + key);
    return result;
}

HighPrecision
Coordinate(const std::string &text, const char *key, bool positive, uint64_t minimumBits)
{
    HighPrecision value{HighPrecision::SetPrecision::True, ScaleBits};
    std::string error;
    if (!ParseHighPrecision(text, value, key, positive, minimumBits, error))
        throw FractalSharkSeriousException(error);
    return value;
}

// Evaluate (deep/wide)^(offset/count) directly. Successive square roots supply
// the binary fractional powers. Even ratios beyond double's exponent range stay
// in MPIR. The shrinking remainder costs at most 256 roots per sampled frame.
HighPrecision
InterpolateZoom(const HighPrecision &wide, const HighPrecision &deep, uint64_t offset, uint64_t count)
{
    HighPrecision power{HighPrecision::SetPrecision::True, ScaleBits};
    HighPrecision zoom{HighPrecision::SetPrecision::True, ScaleBits};
    mpf_div(power.backend(), deep.backend(), wide.backend());
    mpf_set(zoom.backend(), wide.backend());
    for (uint64_t bit = 0; bit < ScaleBits && offset; ++bit) {
        mpf_sqrt(power.backend(), power.backend());
        offset *= 2;
        if (offset >= count) {
            offset -= count;
            mpf_mul(zoom.backend(), zoom.backend(), power.backend());
        }
    }
    return zoom;
}
} // namespace

MovieKeyframe
ResolveKeyframe(const std::string &name,
                const std::map<std::string, std::string> &fields,
                const std::filesystem::path &directory)
{
    MovieKeyframe result{};
    result.Name = name;
    const bool saved = fields.contains("locations");
    for (const auto &[key, value] : fields) {
        if (key == "frames")
            result.Frames = Number(value, key);
        else if (key == "iterations")
            result.Iterations = Number(value, key);
        else if (saved ? key != "locations" && key != "location-index"
                       : key != "center-x" && key != "center-y" && key != "zoom")
            throw FractalSharkSeriousException("Unknown or conflicting keyframe option: " + key);
    }
    if (saved) {
        // Parse the bounds before subtracting them, even when the previous
        // frame has lowered the renderer's default coordinate precision.
        const auto path = directory / Platform::ToFsPath(Platform::Utf8ToWide(fields.at("locations")));
        const auto index = fields.contains("location-index")
                               ? Number(fields.at("location-index"), "location-index")
                               : SIZE_MAX;
        if (fields.contains("location-index") && index == SIZE_MAX)
            throw FractalSharkSeriousException("Invalid saved location index");
        const auto location = ResolveSavedLocation(path, index);
        if (mpf_cmp(location.MaxY.backend(), location.MinY.backend()) <= 0 ||
            mpf_cmp(location.MaxX.backend(), location.MinX.backend()) <= 0)
            throw FractalSharkSeriousException("Invalid saved location bounds");
        const PointZoomBBConverter view(location.MinX,
                                        location.MinY,
                                        location.MaxX,
                                        location.MaxY,
                                        PointZoomBBConverter::TestMode::Disabled);
        result.X = view.GetPtX().str();
        result.Y = view.GetPtY().str();
        result.Zoom = view.GetZoomFactor().str();
        if (!fields.contains("iterations"))
            result.Iterations = location.NumIterations;
    } else {
        if (!fields.contains("center-x") || !fields.contains("center-y") || !fields.contains("zoom"))
            throw FractalSharkSeriousException("Incomplete movie keyframe: " + name);
        result.X = fields.at("center-x");
        result.Y = fields.at("center-y");
        result.Zoom = fields.at("zoom");
    }
    if (!result.Iterations || result.Iterations >= INT64_MAX)
        throw FractalSharkSeriousException("Invalid or missing iterations for keyframe " + name);
    return result;
}

MoviePath::MoviePath(const MovieConfig &config)
{
    if (config.Keyframes.empty() || config.Keyframes.front().Frames)
        throw FractalSharkSeriousException("The initial keyframe has no incoming frames");
    const auto &step = config.Values.at("zoom-per-frame");
    // Validate the rate even for paths with exclusively explicit durations.
    const auto one = Coordinate("1", "zoom", true, ScaleBits);
    static_cast<void>(MovieSchedule(one, step, 1, 1, 0, 1, true));
    uint64_t index = 0;
    for (const auto &key : config.Keyframes) {
        auto zoom = Coordinate(key.Zoom, "zoom", true, ScaleBits);
        const auto depth = MovieSchedule::Log2(zoom);
        if (depth < 0 || depth > 63'000'000)
            throw FractalSharkSeriousException("Keyframe zoom outside renderer precision range");
        // A short decimal such as 0.1 is not exactly representable in binary.
        // Preserve its value through all visible bits even at extreme zoom.
        const auto bits = static_cast<uint64_t>(std::ceil(depth)) + ScaleBits;
        MovieView view{Coordinate(key.X, "center-x", false, bits),
                       Coordinate(key.Y, "center-y", false, bits),
                       std::move(zoom),
                       key.Iterations};
        if (!m_Endpoints.empty()) {
            uint64_t count = 0;
            if (key.Frames) {
                count = *key.Frames;
            } else {
                const auto &previous = m_Endpoints.back().View.Zoom;
                HighPrecision ratio{HighPrecision::SetPrecision::True, ScaleBits};
                const bool increasing = mpf_cmp(view.Zoom.backend(), previous.backend()) >= 0;
                mpf_div(ratio.backend(),
                        increasing ? view.Zoom.backend() : previous.backend(),
                        increasing ? previous.backend() : view.Zoom.backend());
                // The existing logarithmic schedule corrects exact powers at MPIR precision.
                const MovieSchedule segment(ratio, step, 1, 1, 0, 1, true);
                count = std::max<uint64_t>(1, segment.FrameCount() - 1);
            }
            if (count == 0 || count >= MaximumFrames - index)
                throw FractalSharkSeriousException(
                    "Invalid keyframe duration or movie exceeds INT_MAX frames");
            index += count;
        }
        m_Endpoints.push_back({std::move(view), index});
    }
}

uint64_t
MoviePath::FrameCount() const
{
    return m_Endpoints.back().Index + 1;
}

const MoviePath::Endpoint &
MoviePath::Destination(uint64_t index) const
{
    if (index >= FrameCount())
        throw FractalSharkSeriousException("Movie frame index out of range");
    return *std::ranges::lower_bound(m_Endpoints, index, {}, &Endpoint::Index);
}

uint64_t
MoviePath::IterationsAt(uint64_t index) const
{
    const auto &end = Destination(index);
    if (end.Index == index)
        return end.View.Iterations;
    const auto &start = *(&end - 1);
    const auto low = std::min(start.View.Iterations, end.View.Iterations);
    const auto high = std::max(start.View.Iterations, end.View.Iterations);
    const auto count = end.Index - start.Index;
    const auto offset = low == start.View.Iterations ? index - start.Index : end.Index - index;
    // Round to nearest, splitting the product to stay in range for 63-bit limits.
    return low + (high - low) / count * offset + ((high - low) % count * offset + count / 2) / count;
}

MovieView
MoviePath::ViewAt(uint64_t index) const
{
    const auto &end = Destination(index);
    if (end.Index == index)
        return end.View;
    const auto &start = *(&end - 1);
    const auto count = end.Index - start.Index;
    const int direction = mpf_cmp(start.View.Zoom.backend(), end.View.Zoom.backend());
    const auto &wide = direction > 0 ? end.View : start.View;
    const auto &deep = direction > 0 ? start.View : end.View;
    const auto offset = direction > 0 ? end.Index - index : index - start.Index;
    auto zoom = direction ? InterpolateZoom(wide.Zoom, deep.Zoom, offset, count) : wide.Zoom;

    // Form the small weight of the wider endpoint directly. Subtracting a
    // rounded fraction from one would erase the pan near a deep destination.
    // w = (1/z - 1/deep) / (1/wide - 1/deep).
    const uint64_t bits = static_cast<uint64_t>(std::ceil(MovieSchedule::Log2(zoom))) + ScaleBits;
    HighPrecision weight{HighPrecision::SetPrecision::True, direction ? ScaleBits : bits};
    HighPrecision span{HighPrecision::SetPrecision::True, ScaleBits};
    mpf_sub(span.backend(), deep.Zoom.backend(), wide.Zoom.backend());
    if (direction && mpf_cmp(zoom.backend(), wide.Zoom.backend()) != 0) {
        mpf_sub(weight.backend(), deep.Zoom.backend(), zoom.backend());
        mpf_div(weight.backend(), weight.backend(), span.backend());
        mpf_mul(weight.backend(), weight.backend(), wide.Zoom.backend());
        mpf_div(weight.backend(), weight.backend(), zoom.backend());
    } else {
        mpf_set_ui(weight.backend(), count - offset);
        mpf_div_ui(weight.backend(), weight.backend(), count);
    }
    const auto blend = [&](const HighPrecision &a, const HighPrecision &b) {
        HighPrecision result{HighPrecision::SetPrecision::True, bits};
        mpf_sub(result.backend(), a.backend(), b.backend());
        mpf_mul(result.backend(), result.backend(), weight.backend());
        mpf_add(result.backend(), result.backend(), b.backend());
        return result;
    };
    return {blend(wide.X, deep.X), blend(wide.Y, deep.Y), std::move(zoom), IterationsAt(index)};
}
} // namespace FractalShark::Cli
