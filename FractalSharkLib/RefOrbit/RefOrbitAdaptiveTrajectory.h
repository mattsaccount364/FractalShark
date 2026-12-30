#pragma once

#include "RefOrbit/RefOrbitAdaptivePolynomial.h"

#include <algorithm>
#include <atomic>
#include <immintrin.h>

namespace FractalShark {

// The two square jobs see a single immutable input pair. The caller
// computes 2xy+c_y and joins both jobs before touching either operand.
// Borrow the regular MT3 pool only while the adaptive trajectory runs.
class RefOrbitAdaptiveSquares {
public:
    RefOrbitAdaptiveSquares(Platform::TaskWorkers &workers,
                            const ScopedMpirComplex &source,
                            ScopedMpirComplex &squares)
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
                      const auto *input = i == 0 ? source.Real() : source.Imag();
                      mpf_mul(i == 0 ? squares.Real() : squares.Imag(), input, input);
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
        std::array<uint8_t, CacheLineBytes - sizeof(std::atomic<bool>)> Padding{};
    };
    static_assert(sizeof(Job) == CacheLineBytes);
    std::array<Job, 2> m_Jobs{};
    std::atomic<bool> m_Stop{};
    Platform::TaskWorkers::Batch m_Batch;
};

// GPU checkpoints hold Z_first for a batch. A CPU stage can roll back
// the last product by exchanging its two ping-pong buffers. Neither
// recurrence ever consumes a clipped projection as its next input.
class RefOrbitAdaptiveTrajectory {
public:
    RefOrbitAdaptiveTrajectory(mpf_srcptr cx,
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
          m_Error(ReturnMapStepNoise(full))
    {
        if (decision.Backend == RefOrbitBackend::AdaptiveCpuMT3 && !workers)
            throw FractalSharkSeriousException("Adaptive MT3 needs two square workers");
        m_Anchor.SetWorkingBits(full);
        mpf_set(m_Anchor.Real(), cx);
        mpf_set(m_Anchor.Imag(), cy);
    }

    uint32_t
    StorageBits() const
    {
        return m_Decision.Gpu ? std::max(m_Full, m_Decision.Gpu->StorageLimbs * RefOrbitGpuLimbBits)
                              : m_Full;
    }

    bool
    Supported() const
    {
        if (!InsideReturnMapDisk(ReturnMapMagnitude(m_Cx, m_Cy)))
            return false;
        if (RefOrbitBackendPolicy::IsAdaptiveCpu(m_Decision.Backend))
            return true;
        const auto &gpu = m_Decision.Gpu;
        return gpu && HpShark::IsSupportedLimbCount(gpu->StorageLimbs) && gpu->WorkingBits() >= m_Full &&
               RefOrbitAdaptiveCapture::ValidSeed(m_Cx) && RefOrbitAdaptiveCapture::ValidSeed(m_Cy);
    }

    RefOrbitProductRoute
    Route(uint32_t bits, bool resident) const
    {
        // Only the automatic policy may cross from one engine to another.
        switch (m_Decision.Backend) {
            case RefOrbitBackend::AdaptiveCpuST:
            case RefOrbitBackend::AdaptiveCpuMT3:
                return RefOrbitProductRoute::Cpu;
            case RefOrbitBackend::AdaptiveGpuDirect:
                return RefOrbitProductRoute::Direct;
            case RefOrbitBackend::AdaptiveGpuNtt:
                return RefOrbitProductRoute::Transform;
            case RefOrbitBackend::AdaptiveReturnMap:
                return SelectRefOrbitProductRoute(bits, resident);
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
    ReadAnchor(uint64_t index, ScopedMpirComplex &point, ReturnMapErrorBound &radius) const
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

    // Only a candidate that needs several independent terms borrows the pool.
    // MT3 holds its batch lock between squares, even after both products finish.
    // CpuAdvance reacquires those workers on the next ordinary CPU step.
    Platform::TaskWorkers *
    BorrowInterpolationWorkers()
    {
        ReleaseSquareWorkers();
        return m_Decision.Backend == RefOrbitBackend::AdaptiveCpuST ? nullptr : m_Workers;
    }

    void
    Drain()
    {
        m_Capture.Wait(m_Stats);
        ReleaseSquareWorkers();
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
    Resume(uint64_t index,
           const ScopedMpirComplex &center,
           ReturnMapErrorBound error,
           uint32_t requested)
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
            Propagate(ReturnMapErrorBound::Add(ReturnMapMagnitude(center), m_Error));
        } else {
            CpuAdvance(requested);
        }
        return true;
    }

    // Width changes at a batch boundary use the unprojected device state.
    // A contraction inside a batch can require an earlier increase. In
    // that case rebuild only this batch from its entry checkpoint.
    bool
    Prepare(uint64_t index,
            uint32_t requested,
            const RefOrbitProjectionPrefix *prefix,
            ScopedMpirComplex &scratch)
    {
        if (m_CpuPending) {
            m_CpuPending = false;
            if (Route(requested, false) != RefOrbitProductRoute::Cpu)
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
          const RefOrbitSampleWords &word,
          ReturnMapErrorBound &z)
    {
        return m_Capture.Active() && m_Capture.Match(index, format, word, m_Error, z);
    }

    bool
    Read(uint64_t index,
         ScopedMpirComplex &h,
         ReturnMapErrorBound &xError,
         ReturnMapErrorBound &yError,
         ReturnMapErrorBound &radius)
    {
        ReturnMapErrorBound clipX, clipY;
        if (m_Capture.Active()) {
            if (const auto *issue = m_Capture.Read(index, h, clipX, clipY)) {
                m_Stats.FailureComponent = issue;
                return false;
            }
        } else {
            h.SetWorkingBits(std::min(m_Anchor.Bits(), m_Window + uint32_t(GMP_NUMB_BITS)));
            clipX = ReturnMapErrorBound::CopyError(m_Anchor.Real(), h.Real());
            clipY = ReturnMapErrorBound::CopyError(m_Anchor.Imag(), h.Imag());
            mpf_set(h.Real(), m_Anchor.Real());
            mpf_set(h.Imag(), m_Anchor.Imag());
        }
        // Coordinate-local clipping is essential for near-axis orbits.
        // The combined disk is used for nonlinear propagation and fitting.
        xError = ReturnMapErrorBound::Add(m_Error, clipX);
        yError = ReturnMapErrorBound::Add(m_Error, clipY);
        radius = ReturnMapErrorBound::Add(m_Error, ReturnMapErrorBound::Add(clipX, clipY));
        return true;
    }

    bool
    CanRestore() const
    {
        return m_Capture.Active() ? m_Capture.Bits() < m_Full : m_CpuUndo;
    }

    bool
    Restore(uint64_t index, ScopedMpirComplex &h)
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
            ReturnMapErrorBound x, y, radius;
            if (!Read(j, h, x, y, radius))
                return false;
            const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(h), radius);
            if (!InsideReturnMapDisk(z))
                return false;
            Propagate(z);
        }
        return true;
    }

    void
    Accept(uint64_t index, ReturnMapErrorBound z, const RefOrbitPrecisionHints &hints)
    {
        if (m_Capture.Active()) {
            if (m_Capture.Route() == RefOrbitProductRoute::Direct)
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
    RecordWidth(uint32_t bits, uint32_t window, RefOrbitProductRoute route)
    {
        if (m_Stats.MaximumBits) {
            m_Stats.PrecisionDrops += bits < m_LastBits;
            m_Stats.PrecisionRises += bits > m_LastBits;
            m_Stats.BackendChanges += route != m_LastRoute;
        } else {
            m_Stats.MinimumBits = bits;
            m_Stats.MinimumCaptureBits = window;
            m_Stats.Transform = route == RefOrbitProductRoute::Transform;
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
        const auto storage = HpShark::RoundToSupportedLimbCount(requested / RefOrbitGpuLimbBits);
        if (route == RefOrbitProductRoute::Transform)
            return RefOrbitTransformLength(m_Capture.Storage(), m_Capture.Bits()) <=
                   RefOrbitTransformLength(storage, requested);
        // The active interval spans half a bucket. Allow one intermediate
        // contraction inside it. Smaller drops rarely change the number of
        // carry tiles and would reallocate the cooperative session each time.
        return m_Capture.Storage() == storage &&
               m_Capture.Bits() - requested < storage * RefOrbitGpuLimbBits / 4;
    }

    void
    QueueNext(uint64_t index)
    {
        if (m_Capture.End() - index != RefOrbitCaptureBatchSize ||
            m_Limit - (m_Capture.End() - 1) < RefOrbitCaptureBatchSize)
            return;
        if (CanRestore())
            m_Capture.Checkpoint(m_Staged);
        m_Capture.Queue(RefOrbitCaptureBatchSize);
    }

    bool
    StartBatch(uint64_t index, uint32_t requested, bool restoring)
    {
        const bool initial = index == 1 && !restoring;
        const auto route = Route(requested, m_Capture.Active());
        if (route == RefOrbitProductRoute::Cpu) {
            Stop();
            RecordWidth(requested, std::min(m_Anchor.Bits(), m_Window), route);
            return true;
        }
        const auto limbs = requested / RefOrbitGpuLimbBits;
        const auto storage = HpShark::RoundToSupportedLimbCount(limbs);
        const auto active = HpShark::GetReferenceEffectivePrecisionLimbs(limbs, storage);
        const RefOrbitGpuPlan gpu = initial ? *m_Decision.Gpu
                                            : RefOrbitGpuPlan{route == RefOrbitProductRoute::Direct
                                                                  ? HpShark::OrbitProduct::Complete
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
                m_Error = ReturnMapErrorBound::Add(
                    m_Error, ReturnMapStepNoise(std::min(m_Capture.Bits(), m_Full)));
        }
        RecordWidth(m_Capture.Bits(), m_Capture.WindowBits(), m_Capture.Route());
        const auto count = std::min<uint64_t>(RefOrbitCaptureBatchSize, m_Limit - index + 1);
        m_Capture.Run(index, count, m_Stats);
        if (!restoring)
            QueueNext(index);
        return true;
    }

    void
    Propagate(ReturnMapErrorBound z)
    {
        const auto transport = ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), m_Error), m_Error);
        m_Error =
            ReturnMapErrorBound::Add(transport, ReturnMapStepNoise(std::min(m_Full, m_Capture.Bits())));
    }

    void
    ReleaseSquareWorkers()
    {
        if (m_Squares) {
            m_Squares->Finish();
            m_Squares.reset();
        }
    }

    // MPIR destinations use the proposed width. All input limbs remain
    // available until the step has finished, including both components
    // of the original parameter. Widening cannot cancel earlier error.
    void
    CpuAdvance(uint32_t bits)
    {
        const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_Anchor), m_Error);
        const auto x = m_Anchor.Real(), y = m_Anchor.Imag();
        m_CpuNext.SetWorkingBits(bits);
        m_CpuTemp.SetWorkingBits(bits);
        if (m_Decision.Backend == RefOrbitBackend::AdaptiveCpuMT3) {
            if (!m_Squares)
                m_Squares.emplace(*m_Workers, m_Anchor, m_CpuTemp);
            m_Squares->Start();
            mpf_mul(m_CpuNext.Imag(), x, y);
            mpf_mul_ui(m_CpuNext.Imag(), m_CpuNext.Imag(), 2);
            mpf_add(m_CpuNext.Imag(), m_CpuNext.Imag(), m_Cy);
            m_Squares->Join();
            mpf_sub(m_CpuNext.Real(), m_CpuTemp.Real(), m_CpuTemp.Imag());
        } else {
            mpf_add(m_CpuTemp.Real(), x, y);
            mpf_sub(m_CpuTemp.Imag(), x, y);
            mpf_mul(m_CpuNext.Real(), m_CpuTemp.Real(), m_CpuTemp.Imag());
            mpf_mul_2exp(m_CpuTemp.Real(), x, 1);
            mpf_mul(m_CpuNext.Imag(), m_CpuTemp.Real(), y);
            mpf_add(m_CpuNext.Imag(), m_CpuNext.Imag(), m_Cy);
        }
        mpf_add(m_CpuNext.Real(), m_CpuNext.Real(), m_Cx);
        m_Anchor.Swap(m_CpuNext);
        m_AnchorError = m_Error;
        m_CpuUndo = bits < m_Full;
        m_Error = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), m_Error), m_Error),
            ReturnMapStepNoise(bits));
        RecordWidth(bits, std::min(bits, m_Window), RefOrbitProductRoute::Cpu);
    }

    mpf_srcptr m_Cx, m_Cy;
    uint64_t m_Limit;
    uint32_t m_Full, m_Cap, m_Window;
    const RefOrbitDecision &m_Decision;
    Platform::TaskWorkers *m_Workers;
    RefOrbitReturnMapStats &m_Stats;
    RefOrbitAdaptiveCapture m_Capture;
    ScopedMpirComplex m_Anchor, m_Staged, m_CpuNext, m_CpuTemp;
    ReturnMapErrorBound m_Error, m_AnchorError;
    bool m_CpuUndo{};
    bool m_Widen{};
    bool m_CpuPending{};
    RefOrbitProductRoute m_LastRoute{};
    uint32_t m_LastBits{};
    // Join before any pair borrowed by a worker is destroyed.
    std::optional<RefOrbitAdaptiveSquares> m_Squares;
};

} // namespace FractalShark
