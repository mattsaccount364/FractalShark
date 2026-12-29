#pragma once

#include "AbortMonitor.h"
#include "AdaptiveReturnMap.h"
#include "RefOrbitPublication.h"
#include "ReturnMapStorage.h"

#include <optional>
#include <type_traits>
#include <utility>

namespace FractalShark::ReturnMap {

// Adaptive uses the same checked, rounded pair for stopping and publication.
// Keep a single typed pair for absolute repeat offsets. It is independent
// of the storage builder, which may discard samples or compress lossily.
template <class T> struct Projection {
    T X;
    T Y;
};

template <class T>
constexpr RefOrbitSampleFormat Format =
    std::is_same_v<T, double>             ? RefOrbitSampleFormat::Native64
    : std::is_same_v<T, float>            ? RefOrbitSampleFormat::Native32
    : std::is_same_v<T, HDRFloat<double>> ? RefOrbitSampleFormat::Hdr64
                                          : RefOrbitSampleFormat::Hdr32;

// Ordinary ST never enters this loop. A failed attempt cannot publish a
// partially filled orbit into the cache.
template <bool Benchmark, class Results, class Builder, class Observer>
std::optional<RefOrbitReturnMapStats>
Generate(AdaptiveReference &engine,
         Results &results,
         Builder &builder,
         const typename Results::Type &cx,
         const typename Results::Type &cy,
         uint64_t limit,
         Observer &&observe)
{
    using T = typename Results::Type;
    ScratchRows<Projection<T>> projected;

    const T one{1.0}, two{2.0}, bailout{256.0};
    T dx{1}, dy{0};
    for (uint64_t i = 0; i < limit; ++i) {
        if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
            AbortMonitor::GetStopCalculatingGlobal())
            return std::nullopt;
        const auto sample = engine.Next(i + 1);
        if (sample.From == AdaptiveReference::Source::Cancelled)
            return std::nullopt;
        if (sample.From == AdaptiveReference::Source::Restart)
            return engine.Finish();

        const auto pair = sample.From == AdaptiveReference::Source::Repeat
                              ? projected.Get(sample.Offset)
                              : Projection<T>{ProjectOrbitSample<T>(sample.X).Published,
                                              ProjectOrbitSample<T>(sample.Y).Published};
        projected.Append(pair);
        builder.Append(pair.X, pair.Y);
        observe(i + 1);
        T x = pair.X, y = pair.Y;

        // Apply the usual derivative, period and bailout rules to the same
        // rounded samples the caller has just committed to the builder.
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
