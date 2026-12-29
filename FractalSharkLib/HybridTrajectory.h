#pragma once

#include "HybridPolynomial.h"

#include <algorithm>
#include <atomic>
#include <immintrin.h>

namespace FractalShark::ReturnMap {

// The two square jobs see a single immutable input pair. The caller
// computes 2xy+c_y and joins both jobs before touching either operand.
// Borrow the regular MT3 pool only while the adaptive trajectory runs.
class AdaptiveSquares {
public:
    AdaptiveSquares(Platform::TaskWorkers &workers, const Pair &source, Pair &squares)
        : m_Batch(
              workers,
              2,
              [this, &source, &squares](size_t i) {
                  MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                  auto &request = m_Jobs[i].Pending;
                  for (;;) {
                      while (!request.load(std::memory_order_acquire)) {
                          if (m_Stop.load(std::memory_order_acquire))
                              return;
                          _mm_pause();
                      }
                      const auto *input = i == 0 ? source.X : source.Y;
                      mpf_mul(i == 0 ? squares.X : squares.Y, input, input);
                      request.store(false, std::memory_order_release);
                  }
              },
              [this] { m_Stop.store(true, std::memory_order_release); })
    {
    }

    void
    Start()
    {
        for (auto &job : m_Jobs)
            job.Pending.store(true, std::memory_order_release);
    }

    void
    Join()
    {
        for (auto &job : m_Jobs) {
            while (job.Pending.load(std::memory_order_acquire)) {
                if (m_Batch.Failed())
                    m_Batch.Wait();
                _mm_pause();
            }
        }
    }

    void
    Finish()
    {
        m_Batch.Wait();
    }

private:
    // Keep the two polling flags on disjoint cache lines.
    static constexpr size_t CacheLineBytes = 64;
    struct alignas(CacheLineBytes) Job {
        std::atomic<bool> Pending{};
    };
    std::array<Job, 2> m_Jobs{};
    std::atomic<bool> m_Stop{};
    Platform::TaskWorkers::Batch m_Batch;
};

// GPU checkpoints hold Z_first for a batch. A CPU stage can roll back
// the last product by exchanging its two ping-pong buffers. Neither
// recurrence ever consumes a clipped projection as its next input.
class Trajectory {
public:
    Trajectory(mpf_srcptr cx,
               mpf_srcptr cy,
               uint64_t limit,
               uint32_t full,
               uint32_t cap,
               uint32_t window,
               const RefOrbitDecision &decision,
               Platform::TaskWorkers *workers,
               RefOrbitReturnMapStats &stats)
        : m_Cx(cx), m_Cy(cy), m_Limit(limit), m_Full(full), m_Cap(cap), m_Window(window),
          m_Decision(decision), m_Workers(workers), m_Stats(stats),
          m_Anchor(StorageBits() + GMP_NUMB_BITS), m_Staged(StorageBits() + GMP_NUMB_BITS),
          m_CpuNext(StorageBits() + GMP_NUMB_BITS), m_CpuTemp(full + GMP_NUMB_BITS),
          m_Error(StepNoise(full))
    {
        if (decision.Backend == RefOrbitBackend::AdaptiveCpuMT3 && !workers)
            throw FractalSharkSeriousException("Adaptive MT3 needs two square workers");
        m_Anchor.Target(full);
        mpf_set(m_Anchor.X, cx);
        mpf_set(m_Anchor.Y, cy);
    }

    uint32_t
    StorageBits() const
    {
        return m_Decision.Gpu ? std::max(m_Full, m_Decision.Gpu->StorageLimbs * GpuLimbBits) : m_Full;
    }

    bool
    Supported() const
    {
        if (!Inside(Magnitude(m_Cx, m_Cy)))
            return false;
        if (RefOrbitBackendPolicy::IsAdaptiveCpu(m_Decision.Backend))
            return true;
        const auto &gpu = m_Decision.Gpu;
        return gpu && HpShark::IsSupportedLimbCount(gpu->StorageLimbs) && gpu->WorkingBits() >= m_Full &&
               Capture::ValidSeed(m_Cx) && Capture::ValidSeed(m_Cy);
    }

    ProductRoute
    Route(uint32_t bits, bool resident) const
    {
        // Only the automatic policy may cross from one engine to another.
        switch (m_Decision.Backend) {
            case RefOrbitBackend::AdaptiveCpuST:
            case RefOrbitBackend::AdaptiveCpuMT3:
                return ProductRoute::Cpu;
            case RefOrbitBackend::AdaptiveGpuDirect:
                return ProductRoute::Direct;
            case RefOrbitBackend::AdaptiveGpuNtt:
                return ProductRoute::Transform;
            case RefOrbitBackend::AdaptiveReturnMap:
                return RouteForBits(bits, resident);
            default:
                throw FractalSharkSeriousException("Invalid adaptive reference backend");
        }
    }

    void
    RetainForFits()
    {
        m_Window = m_Cap;
    }

    bool
    ReadAnchor(uint64_t index, Pair &point, RefOrbitErrorBound &radius) const
    {
        // m_Error is the uncertainty of Z_index until Accept propagates
        // it. Never substitute the narrow projection's clipping error.
        radius = m_Error;
        if (m_Capture.Active())
            return m_Capture.ReadAnchor(index, point, radius);
        // A near return on the CPU already has a wide state in memory.
        // Copy it before accepting the row, while its error is still current.
        point.Set(m_Anchor);
        return radius.IsFinite();
    }

    void
    Drain()
    {
        m_Capture.Wait(m_Stats);
        // Promotion scans and ordinary recovery can borrow the same pool.
        if (m_Squares) {
            m_Squares->Finish();
            m_Squares.reset();
        }
    }

    void
    Stop()
    {
        Drain();
        m_Capture.Stop();
        m_Widen = m_CpuUndo = m_CpuPending = false;
    }

    // Source for the next ordinary stretch following a completed block.
    // The return has already been published, so consume its update only.
    bool
    Resume(uint64_t index, const Pair &center, RefOrbitErrorBound error, uint32_t requested)
    {
        Stop();
        if (&center != &m_Anchor)
            m_Anchor.Set(center);
        m_Error = error;
        ++m_Stats.CheckpointRestores;
        if (!StartBatch(index, requested, false))
            return false;
        if (m_Capture.Active()) {
            if (m_Capture.End() == index + 1 && index < m_Limit)
                return false;
            Propagate(Sum(center.Norm(), m_Error));
        } else {
            CpuAdvance(requested);
        }
        return true;
    }

    // Width changes at a batch boundary use the unprojected device state.
    // A contraction inside a batch can require an earlier increase. In
    // that case rebuild only this batch from its entry checkpoint.
    bool
    Prepare(uint64_t index, uint32_t requested, const ProjectionPrefix *prefix, Pair &scratch)
    {
        if (m_CpuPending) {
            m_CpuPending = false;
            if (Route(requested, false) != ProductRoute::Cpu)
                return Resume(index - 1, m_Anchor, m_Error, requested);
            CpuAdvance(requested);
            return true;
        }
        if (m_Widen && !Restore(index, scratch))
            return false;
        if (m_Capture.Active()) {
            if (index < m_Capture.End())
                return true;
            if (index != m_Capture.End())
                throw FractalSharkSeriousException("Hybrid checkpoint out of sequence");
            if (m_Capture.HasNext()) {
                // A queued batch uses the previous precision. A possible
                // reduction waits at most one batch. Widening within this
                // batch still uses its own checkpoint and inherited error.
                if (CanRestore())
                    m_Anchor.Swap(m_Staged);
                m_AnchorError = m_Error;
                m_Capture.Consume(m_Stats);
                if (Covers(requested))
                    QueueNext(index);
                return true;
            }
            // A covering grid costs no new setup. Consult the tape only
            // when actually moving to a cheaper grid, never per sample.
            if (prefix && requested < m_Capture.Bits() && !Covers(requested))
                requested = prefix->GuardReduction(
                    requested, std::min(m_Full, m_Capture.Bits()), m_Limit - index + 1);
            if (CanRestore() || !Covers(requested))
                m_Capture.Checkpoint(m_Anchor);
        }
        return StartBatch(index, requested, false);
    }

    // A miss falls through to Read on the very same row. No cursor,
    // checkpoint or uncertainty is changed by a speculative comparison.
    bool
    Match(uint64_t index,
          RefOrbitSampleFormat format,
          const OrbitStorage::Blocks::Sample &word,
          RefOrbitErrorBound &z)
    {
        return m_Capture.Active() && m_Capture.Match(index, format, word, m_Error, z);
    }

    bool
    Read(uint64_t index,
         Pair &h,
         RefOrbitErrorBound &xError,
         RefOrbitErrorBound &yError,
         RefOrbitErrorBound &radius)
    {
        RefOrbitErrorBound clipX, clipY;
        if (m_Capture.Active()) {
            if (const auto *issue = m_Capture.Read(index, h, clipX, clipY)) {
                m_Stats.FailureComponent = issue;
                return false;
            }
        } else {
            h.Target(std::min(m_Anchor.Bits(), m_Window + uint32_t(GMP_NUMB_BITS)));
            clipX = RefOrbitPrecisionSchedule::CopyError(m_Anchor.X, h.X);
            clipY = RefOrbitPrecisionSchedule::CopyError(m_Anchor.Y, h.Y);
            mpf_set(h.X, m_Anchor.X);
            mpf_set(h.Y, m_Anchor.Y);
        }
        // Coordinate-local clipping is essential for near-axis orbits.
        // The combined disk is used for nonlinear propagation and fitting.
        xError = Sum(m_Error, clipX);
        yError = Sum(m_Error, clipY);
        radius = Sum(m_Error, Sum(clipX, clipY));
        return true;
    }

    bool
    CanRestore() const
    {
        return m_Capture.Active() ? m_Capture.Bits() < m_Full : m_CpuUndo;
    }

    bool
    Restore(uint64_t index, Pair &h)
    {
        if (!CanRestore())
            return false;
        if (!m_Capture.Active()) {
            m_Anchor.Swap(m_CpuNext);
            m_Error = m_AnchorError;
            ++m_Stats.CheckpointRestores;
            ++m_Stats.Replayed;
            CpuAdvance(m_Full);
            return true;
        }
        const auto first = m_Capture.First();
        m_Error = m_AnchorError;
        Stop();
        ++m_Stats.CheckpointRestores;
        if (!StartBatch(first, m_Full, true) || !m_Capture.Active() || m_Capture.End() < index)
            return false;
        for (auto j = first; j < index; ++j) {
            RefOrbitErrorBound x, y, radius;
            if (!Read(j, h, x, y, radius))
                return false;
            const auto z = Sum(h.Norm(), radius);
            if (!Inside(z))
                return false;
            Propagate(z);
        }
        return true;
    }

    void
    Accept(uint64_t index, RefOrbitErrorBound z, const PrecisionHints &hints)
    {
        if (m_Capture.Active()) {
            if (m_Capture.Route() == ProductRoute::Direct)
                ++m_Stats.DirectSteps;
            else
                ++m_Stats.TransformSteps;
            m_Widen = hints.NeedsWiderStep(index, z, m_Capture.Bits());
            Propagate(z);
        } else {
            ++m_Stats.CpuSteps;
            if (m_Decision.Backend == RefOrbitBackend::AdaptiveCpuMT3)
                ++m_Stats.Mt3Steps;
            // A CPU stage has no speculative batch. Wait for the caller's
            // next request before multiplying a potentially terminal Z.
            m_CpuPending = true;
        }
    }

private:
    void
    RecordWidth(uint32_t bits, uint32_t window, ProductRoute route)
    {
        if (m_Stats.MaximumBits) {
            m_Stats.PrecisionDrops += bits < m_LastBits;
            m_Stats.PrecisionRises += bits > m_LastBits;
            m_Stats.BackendChanges += route != m_LastRoute;
        } else {
            m_Stats.MinimumBits = bits;
            m_Stats.MinimumCaptureBits = window;
            m_Stats.Transform = route == ProductRoute::Transform;
        }
        m_Stats.MinimumBits = std::min(m_Stats.MinimumBits, bits);
        m_Stats.MaximumBits = std::max(m_Stats.MaximumBits, bits);
        m_Stats.MinimumCaptureBits = std::min(m_Stats.MinimumCaptureBits, window);
        m_Stats.MaximumCaptureBits = std::max(m_Stats.MaximumCaptureBits, window);
        m_Stats.FractionBits = window;
        m_LastRoute = route;
        m_LastBits = bits;
    }

    bool
    Covers(uint32_t requested) const
    {
        if (!m_Capture.Active() || m_Capture.Bits() < requested)
            return false;
        const auto route = Route(requested, true);
        if (route != m_Capture.Route())
            return false;
        const auto storage = HpShark::RoundToSupportedLimbCount(requested / GpuLimbBits);
        if (route == ProductRoute::Transform)
            return TransformLength(m_Capture.Storage(), m_Capture.Bits()) <=
                   TransformLength(storage, requested);
        // The active interval spans half a bucket. Allow one intermediate
        // contraction inside it. Smaller drops rarely change the number of
        // carry tiles and would reallocate the cooperative session each time.
        return m_Capture.Storage() == storage &&
               m_Capture.Bits() - requested < storage * GpuLimbBits / 4;
    }

    void
    QueueNext(uint64_t index)
    {
        if (m_Capture.End() - index != BatchSize || m_Limit - (m_Capture.End() - 1) < BatchSize)
            return;
        if (CanRestore())
            m_Capture.Checkpoint(m_Staged);
        m_Capture.Queue(BatchSize);
    }

    bool
    StartBatch(uint64_t index, uint32_t requested, bool restoring)
    {
        const bool initial = index == 1 && !restoring;
        const auto route = Route(requested, m_Capture.Active());
        if (route == ProductRoute::Cpu) {
            Stop();
            RecordWidth(requested, std::min(m_Anchor.Bits(), m_Window), route);
            return true;
        }
        const auto limbs = requested / GpuLimbBits;
        const auto storage = HpShark::RoundToSupportedLimbCount(limbs);
        const auto active = HpShark::GetReferenceEffectivePrecisionLimbs(limbs, storage);
        const RefOrbitGpuPlan gpu =
            initial ? *m_Decision.Gpu
                    : RefOrbitGpuPlan{route == ProductRoute::Direct ? HpShark::OrbitProduct::Complete
                                                                    : HpShark::OrbitProduct::Transform,
                                      active,
                                      storage};
        // A transform's tables are tied to its storage family. Stay on a
        // covering transform until the next storage or product crossover.
        const bool covers = Covers(requested);
        m_AnchorError = m_Error;
        if (!covers) {
            if (!m_Capture.Start(gpu,
                                 m_Cx,
                                 m_Cy,
                                 initial ? nullptr : &m_Anchor,
                                 m_Window,
                                 m_Window < m_Cap,
                                 m_Decision.Backend == RefOrbitBackend::AdaptiveGpuDirect))
                return false;
            // Transfer to a new grid can only add error, even when a
            // previous state is widened. Keep the incoming uncertainty.
            if (!initial)
                m_Error = Sum(m_Error, StepNoise(std::min(m_Capture.Bits(), m_Full)));
        }
        RecordWidth(m_Capture.Bits(), m_Capture.WindowBits(), m_Capture.Route());
        const auto count = std::min<uint64_t>(BatchSize, m_Limit - index + 1);
        m_Capture.Run(index, count, m_Stats);
        if (!restoring)
            QueueNext(index);
        return true;
    }

    void
    Propagate(RefOrbitErrorBound z)
    {
        const auto transport = Product(Sum(Twice(z), m_Error), m_Error);
        m_Error = Sum(transport, StepNoise(std::min(m_Full, m_Capture.Bits())));
    }

    // MPIR destinations use the proposed width. All input limbs remain
    // available until the step has finished, including both components
    // of the original parameter. Widening cannot cancel earlier error.
    void
    CpuAdvance(uint32_t bits)
    {
        const auto z = Sum(m_Anchor.Norm(), m_Error);
        const auto x = m_Anchor.X, y = m_Anchor.Y;
        m_CpuNext.Target(bits);
        m_CpuTemp.Target(bits);
        if (m_Decision.Backend == RefOrbitBackend::AdaptiveCpuMT3) {
            if (!m_Squares)
                m_Squares.emplace(*m_Workers, m_Anchor, m_CpuTemp);
            m_Squares->Start();
            mpf_mul(m_CpuNext.Y, x, y);
            mpf_mul_ui(m_CpuNext.Y, m_CpuNext.Y, 2);
            mpf_add(m_CpuNext.Y, m_CpuNext.Y, m_Cy);
            m_Squares->Join();
            mpf_sub(m_CpuNext.X, m_CpuTemp.X, m_CpuTemp.Y);
        } else {
            mpf_add(m_CpuTemp.X, x, y);
            mpf_sub(m_CpuTemp.Y, x, y);
            mpf_mul(m_CpuNext.X, m_CpuTemp.X, m_CpuTemp.Y);
            mpf_mul_2exp(m_CpuTemp.X, x, 1);
            mpf_mul(m_CpuNext.Y, m_CpuTemp.X, y);
            mpf_add(m_CpuNext.Y, m_CpuNext.Y, m_Cy);
        }
        mpf_add(m_CpuNext.X, m_CpuNext.X, m_Cx);
        m_Anchor.Swap(m_CpuNext);
        m_AnchorError = m_Error;
        m_CpuUndo = bits < m_Full;
        m_Error = Sum(Product(Sum(Twice(z), m_Error), m_Error), StepNoise(bits));
        RecordWidth(bits, std::min(bits, m_Window), ProductRoute::Cpu);
    }

    mpf_srcptr m_Cx, m_Cy;
    uint64_t m_Limit;
    uint32_t m_Full, m_Cap, m_Window;
    const RefOrbitDecision &m_Decision;
    Platform::TaskWorkers *m_Workers;
    RefOrbitReturnMapStats &m_Stats;
    Capture m_Capture;
    Pair m_Anchor, m_Staged, m_CpuNext, m_CpuTemp;
    RefOrbitErrorBound m_Error, m_AnchorError;
    bool m_CpuUndo{};
    bool m_Widen{};
    bool m_CpuPending{};
    ProductRoute m_LastRoute{};
    uint32_t m_LastBits{};
    // Join before any pair borrowed by a worker is destroyed.
    std::optional<AdaptiveSquares> m_Squares;
};

} // namespace FractalShark::ReturnMap
