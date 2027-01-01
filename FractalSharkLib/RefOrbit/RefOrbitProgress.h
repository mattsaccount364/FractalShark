#pragma once

#include "RefOrbit/RefOrbitBackendPolicy.h"
#include "RefOrbit/RefOrbitDisplay.h"
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace FractalShark {

// One slot per published update. A missing address means the actual endpoint
// was clipped. Keeping this small history on the producer preserves its time
// order even when the queue coalesces previews on a slow display.
struct RefOrbitActivity {
    static constexpr size_t Slots = 8;
    std::array<std::optional<size_t>, Slots> Endpoints{};
    size_t Latest{Slots - 1};

    void
    Advance(std::optional<size_t> address)
    {
        Latest = (Latest + 1) % Slots;
        Endpoints[Latest] = address;
    }
};

// The presenter receives values, never a pointer to a CUDA session or the
// growing orbit. In particular a repaint cannot advance the activity marker.
struct RefOrbitProgressInfo {
    RefOrbitProgressBackend Backend;
    uint32_t ActiveLimbs;
    uint64_t Completed, Limit;
    size_t Width, Height;
    RefOrbitActivity Activity{};
    const char *Generator() const;
    const char *CaptionLabel() const;
    std::string Description() const;
};

// The worker can be busy for seconds without publishing another orbit
// point. The presenter reads this hint independently of the queued frame.
// No renderer data or progress counts are synchronized by the hint.
enum class RefOrbitPhase { Advancing, Fitting, Interpolating, Recovering, Rendering };

// One scoped sink, owned by the interactive render worker during CalcFractal.
struct RefOrbitProgressSink {
    size_t Width, Height;
    std::function<bool()> Current;
    std::function<void(const RefOrbitProgressInfo &, const RefOrbitDensity &)> Publish;
    std::atomic<RefOrbitPhase> *Phase{};
};

// Nested operations restore the previous hint even on cancellation. The
// producer owns the scope and the render pool outlives all of its workers.
class ScopedRefOrbitPhase {
public:
    ScopedRefOrbitPhase(const RefOrbitProgressSink *sink, RefOrbitPhase phase)
        : m_Hint(sink ? sink->Phase : nullptr)
    {
        if (m_Hint)
            m_Previous = m_Hint->exchange(phase, std::memory_order_relaxed);
    }
    ~ScopedRefOrbitPhase()
    {
        if (m_Hint)
            m_Hint->store(m_Previous, std::memory_order_relaxed);
    }
    ScopedRefOrbitPhase(const ScopedRefOrbitPhase &) = delete;
    ScopedRefOrbitPhase &operator=(const ScopedRefOrbitPhase &) = delete;

private:
    std::atomic<RefOrbitPhase> *m_Hint;
    RefOrbitPhase m_Previous{};
};

class RefOrbitProgress {
public:
    // Bound full-window colorization and upload to two previews per second.
    static constexpr auto Interval = std::chrono::milliseconds(500);
    static constexpr auto Delay = Interval;

    RefOrbitProgress(const RefOrbitProgressSink &sink, std::chrono::steady_clock::time_point start)
        : m_Sink(sink), m_NextUpdate(start + Delay)
    {
    }

    // Only the producer samples its clock. The cadence for a slow wide
    // multiply and a cheap reuse step should feel the same to the viewer.
    static uint64_t CpuStride(uint64_t advances, std::chrono::steady_clock::duration elapsed);

    // The input is the physical prefix including z0. It can move between
    // chunks. Keep just a cursor, and backfill exactly once at the first tick.
    template <class Sample>
    void
    Batch(std::span<const Sample> prefix,
          RefOrbitProgressBackend backend,
          uint32_t activeLimbs,
          uint64_t completed,
          uint64_t limit,
          bool terminal,
          std::chrono::steady_clock::time_point now)
    {
        Update(prefix.size(),
               backend,
               activeLimbs,
               completed,
               limit,
               terminal,
               now,
               [&](RefOrbitDensity &density, size_t start) {
                   return density.AddSamples(prefix.subspan(start));
               });
    }

    template <class Results>
    void
    BatchOrbit(const Results &results,
               RefOrbitProgressBackend backend,
               uint32_t activeLimbs,
               uint64_t completed,
               uint64_t limit,
               bool terminal,
               std::chrono::steady_clock::time_point now)
    {
        if (const auto *encoded = results.GetBlocks()) {
            Update(encoded->Count(),
                   backend,
                   activeLimbs,
                   completed,
                   limit,
                   terminal,
                   now,
                   [&](RefOrbitDensity &density, size_t start) {
                       return density.AddOrbitBlocks(*encoded, start);
                   });
        } else {
            Batch(std::span{results.GetOrbitData(), results.GetCompressedOrUncompressedOrbitSize()},
                  backend,
                  activeLimbs,
                  completed,
                  limit,
                  terminal,
                  now);
        }
    }

private:
    template <class Consume>
    void
    Update(size_t size,
           RefOrbitProgressBackend backend,
           uint32_t activeLimbs,
           uint64_t completed,
           uint64_t limit,
           bool terminal,
           std::chrono::steady_clock::time_point now,
           Consume consume)
    {
        if (!m_Sink.Width || !m_Sink.Height ||
            m_Sink.Width > SIZE_MAX / sizeof(Color16) / m_Sink.Height || now < m_NextUpdate ||
            completed <= m_Completed || !size || size < m_Consumed || (terminal && !m_Density) ||
            !m_Sink.Current())
            return;
        if (!m_Density)
            Initialize();
        // Simple compression may advance many logical iterations without
        // storing a new absolute waypoint. Update the count without adding
        // another hit or inventing an endpoint for that interval.
        const auto endpoint = consume(*m_Density, m_Consumed);
        m_Consumed = size;
        m_Completed = completed;
        m_NextUpdate = now + Interval;
        if (m_Sink.Current()) {
            m_Activity.Advance(endpoint);
            m_Sink.Publish(
                {backend, activeLimbs, completed, limit, m_Sink.Width, m_Sink.Height, m_Activity},
                *m_Density);
        }
    }

    void Initialize();
    const RefOrbitProgressSink &m_Sink;
    std::chrono::steady_clock::time_point m_NextUpdate;
    size_t m_Consumed{};
    uint64_t m_Completed{};
    RefOrbitActivity m_Activity;
    std::optional<RefOrbitDensity> m_Density;
};

// Immutable queued histogram. Colorization runs only for frames actually
// consumed, off the calculation path. The presenter retains the colored copy
// for expose events and the old Mandelbrot image for cancellation.
struct RefOrbitProgressFrame {
    RefOrbitProgressInfo Info;
    uint64_t DisplayEpoch, EnqueueGeneration;
    std::optional<RefOrbitDensity> Density;
    // Attached by the presenter only. Retire both native-size buffers
    // together when a regular frame replaces the live preview.
    std::unique_ptr<Color16[]> Spare{};

    // Presenter-only state. The live status can change while the density,
    // iteration counter and activity marker remain exactly as published.
    RefOrbitLensLayout Lenses{};
    std::chrono::steady_clock::time_point HoldUntil{}, Presented{};
    int64_t IdleSeconds{};
    double StripScale{};
    void Colorize(std::span<Color16> pixels);
    bool RefreshStatus(std::span<Color16> pixels,
                       RefOrbitPhase phase,
                       std::chrono::steady_clock::time_point now);
};

} // namespace FractalShark
