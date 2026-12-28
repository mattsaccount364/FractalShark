#pragma once

#include "AbortMonitor.h"
#include "CertifiedReturnMap.h"
#include "HybridReturnMap.h"
#include "RefOrbitPublication.h"
#include "ReturnMapStorage.h"

#include <optional>
#include <type_traits>
#include <utility>

namespace FractalShark::ReturnMap {

// A record owns both projections. The control word drives periodicity and
// bailout, while only the published word enters storage. Neither a waypoint
// stream nor a lossless stream can serve as the control template.
template <class T> struct Projection {
    RefOrbitSample<T> X;
    RefOrbitSample<T> Y;
};

template <class T>
constexpr RefOrbitSampleFormat Format =
    std::is_same_v<T, double>             ? RefOrbitSampleFormat::Native64
    : std::is_same_v<T, float>            ? RefOrbitSampleFormat::Native32
    : std::is_same_v<T, HDRFloat<double>> ? RefOrbitSampleFormat::Hdr64
                                          : RefOrbitSampleFormat::Hdr32;

// This driver deliberately owns its own copy of ST's stopping rules. The two
// engines are different instantiations. Ordinary ST never enters this loop.
// An empty result means cancellation. A nonzero failure index requests a
// fresh producer, before any part of this attempt becomes a cache entry.
template <bool Benchmark, class Engine, class Results, class Builder, class Observer>
std::optional<RefOrbitReturnMapStats>
Generate(Engine &engine,
         Results &results,
         Builder &builder,
         const typename Results::Type &cx,
         const typename Results::Type &cy,
         uint64_t limit,
         Observer &&observe)
{
    using T = typename Results::Type;
    ScratchRows<Projection<T>> projected;
    constexpr bool hybrid = !std::is_same_v<Engine, Reference>;

    const T one{1.0}, two{2.0}, bailout{256.0};
    T dx{1}, dy{0};
    for (uint64_t i = 0; i < limit; ++i) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
            AbortMonitor::GetStopCalculatingGlobal())
            return std::nullopt;
        const auto sample = engine.Next(i + 1);
        if (sample.From == Reference::Source::Cancelled)
            return std::nullopt;
        if (sample.From == Reference::Source::Restart)
            return engine.Finish();

        Projection<T> pair;
        if (sample.From == Reference::Source::Repeat) {
            pair = projected.Get(sample.Offset);
        } else {
            pair = {ProjectOrbitSample<T>(sample.X), ProjectOrbitSample<T>(sample.Y)};
            if constexpr (std::is_same_v<Engine, AdaptiveReference>) {
                // The bounded policy uses its checked rounded sample for
                // both stopping and storage. ST keeps its truncated control.
                pair.X.Control = pair.X.Published;
                pair.Y.Control = pair.Y.Published;
            }
        }
        if constexpr (hybrid) {
            // A larger return can include interior repeats and endpoints
            // from any earlier level. Offsets are absolute in this stream.
            projected.Append(pair);
        } else if (sample.From == Reference::Source::Record) {
            if (!sample.Offset)
                projected.Clear();
            projected.Append(pair);
        }

        builder.Append(pair.X.Published, pair.Y.Published);
        observe(i + 1);
        T x = pair.X.Control, y = pair.Y.Control;

        // Match the ST derivative update, reduction order, strict inequality
        // and count including z0. Benchmark probes skip the same update.
        HdrReduce(dx);
        HdrReduce(dy);
        HdrReduce(x);
        HdrReduce(y);
        const auto magnitude = HdrMaxPositiveReduced(HdrAbs(x), HdrAbs(y));
        const auto slope = HdrMaxPositiveReduced(HdrAbs(dx), HdrAbs(dy));
        auto threshold = results.GetMaxRadius() * slope * two;
        HdrReduce(threshold);
        if (HdrCompareToBothPositiveReducedLT(magnitude, threshold)) {
            if constexpr (!Benchmark) {
                results.SetPeriodMaybeZero(
                    static_cast<typename Results::LocalIterType>(results.GetCountOrbitEntries()));
                break;
            }
        } else {
            const T previous = dx;
            dx = two * (x * dx - y * dy) + one;
            dy = two * (x * dy + y * previous);
        }

        // The historical publication cutoff uses the old state plus c.
        const T a = x + cx, b = y + cy;
        T size = a * a + b * b;
        HdrReduce(size);
        if (HdrCompareToBothPositiveReducedGT(size, bailout))
            break;
    }
    auto stats = engine.Finish();
    stats.ScratchBytes += projected.Bytes();
    return stats;
}

} // namespace FractalShark::ReturnMap
