#pragma once

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "RefOrbit/RefOrbitHierarchicalPolynomial.h"

#include "RefOrbit/RefOrbitHierarchicalRounding.h"
#include "RefOrbit/RefOrbitMT2.h"

#include <algorithm>
#include <utility>

namespace FractalShark {

// The two square jobs see a single immutable input pair. The caller
// computes 2xy+c_y and joins both jobs before touching either operand.
// Borrow the regular MT3 pool only while the hierarchical trajectory runs.
class RefOrbitHierarchicalSquares {
public:
    RefOrbitHierarchicalSquares(Platform::TaskWorkers &workers,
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
                      // Match the ordinary MT3 job's explicit operand copy.
                      auto *square = i == 0 ? squares.Real() : squares.Imag();
                      mpf_set(square, input);
                      mpf_mul(square, square, square);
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
class RefOrbitHierarchicalTrajectory {
public:
    RefOrbitHierarchicalTrajectory(mpf_srcptr cx,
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
          m_CpuNext(StorageBits() + GMP_NUMB_BITS), m_CpuTemp(full + GMP_NUMB_BITS)
    {
        if ((decision.Backend == RefOrbitBackend::HierarchicalCpuMT2 ||
             decision.Backend == RefOrbitBackend::HierarchicalCpuMT3) &&
            !workers)
            throw FractalSharkSeriousException("Parallel Hierarchical needs CPU product workers");
        // A GPU quote is not evidence of a GPU start. Auto can begin
        // below its crossover. Freeze the target before the first row,
        // even if a later stage runs on a different engine.
        m_Stats.GpuTarget = StartingRoute() != RefOrbitProductRoute::Cpu;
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
        // A seed outside the training domain may still be an ordinary
        // escaping orbit. Only the renderer decides its stopping row.
        if (!ReturnMapMagnitude(m_Cx, m_Cy).IsFinite())
            return false;
        if (!m_Stats.GpuTarget)
            return true;
        const auto &gpu = m_Decision.Gpu;
        return gpu && HpShark::IsSupportedLimbCount(gpu->StorageLimbs) && gpu->WorkingBits() >= m_Full &&
               RefOrbitHierarchicalCapture::ValidSeed(m_Cx) &&
               RefOrbitHierarchicalCapture::ValidSeed(m_Cy);
    }

    RefOrbitProductRoute
    StartingRoute() const
    {
        // Explicit extra bits may cross a performance threshold. The
        // nominal start still defines the full-width comparison arithmetic.
        const auto start = m_Decision.Precision.Start;
        if (start == RefOrbitBackend::HierarchicalGpuDirect)
            return RefOrbitProductRoute::Direct;
        if (start == RefOrbitBackend::HierarchicalGpuNtt)
            return RefOrbitProductRoute::Transform;
        if (RefOrbitBackendPolicy::IsHierarchicalCpu(start))
            return RefOrbitProductRoute::Cpu;
        // Direct generator tests can supply a raw device plan.
        return Route(m_Full, false);
    }

    RefOrbitProductRoute
    Route(uint32_t bits, bool resident) const
    {
        // Only the automatic policy may cross from one engine to another.
        switch (m_Decision.Backend) {
            case RefOrbitBackend::HierarchicalCpuST:
            case RefOrbitBackend::HierarchicalCpuMT2:
            case RefOrbitBackend::HierarchicalCpuMT3:
                return RefOrbitProductRoute::Cpu;
            case RefOrbitBackend::HierarchicalGpuDirect:
                return RefOrbitProductRoute::Direct;
            case RefOrbitBackend::HierarchicalGpuNtt:
                return RefOrbitProductRoute::Transform;
            case RefOrbitBackend::HierarchicalReturnMap:
                // An exact recovery at the full CPU width must use MPIR,
                // even if Custom raised that width past GPU admission.
                if (bits == m_Full &&
                    RefOrbitBackendPolicy::IsHierarchicalCpu(m_Decision.Precision.Start))
                    return RefOrbitProductRoute::Cpu;
                return SelectRefOrbitProductRoute(bits, resident);
            default:
                throw FractalSharkSeriousException("Invalid hierarchical reference backend");
        }
    }

    const char *
    EngineName(RefOrbitProductRoute route, uint32_t bits) const
    {
        if (route == RefOrbitProductRoute::Direct)
            return "GPU Direct";
        if (route == RefOrbitProductRoute::Transform)
            return "GPU NTT";
        if (m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3)
            return "CPU MT3";
        return ParallelCpu(bits) ? "CPU MT2" : "CPU ST";
    }

    void
    RetainForFits()
    {
        m_Window = m_Cap;
    }

    bool
    ReadAnchor(uint64_t index, ScopedMpirComplex &point, ReturnMapErrorBound &radius)
    {
        // m_Error is the uncertainty of Z_index until Accept propagates
        // it. Never substitute the narrow projection's clipping error.
        radius = m_Error;
        if (m_Capture.Active()) {
            if (!m_Capture.ReadAnchor(index, point, radius))
                return false;
            // Wide sparse anchors also protect the transition to an
            // interpolated jump. Save only inputs with every active digit.
            // The transport drops an odd low 32-bit limb when aligning to
            // MPIR, in which case this is a fitting anchor only.
            if (m_Error.IsZero() && m_Stats.GpuTarget &&
                m_Capture.Bits() == m_Decision.Gpu->WorkingBits() &&
                m_Capture.Bits() % GMP_NUMB_BITS == 0)
                SaveExact(index, point, false);
            return true;
        }
        if (m_Error.IsZero() && !m_Stats.GpuTarget)
            SaveExact(index, m_Anchor, false);
        // A near return on the CPU already has a wide state in memory.
        // Copy it before accepting the row, while its error is still current.
        point.Set(m_Anchor);
        return radius.IsFinite();
    }

    // Feed an independent training interval with the same MPIR destinations
    // as the starting CPU engine. MT3 explicitly copies each square operand
    // and doubles the rounded cross product. Never substitute the ST order.
    void
    ReplayCpuProduct(ScopedMpirComplex &z, ScopedMpirComplex &next, ScopedMpirComplex &temp) const
    {
        if (m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3) {
            temp.Set(z);
            mpf_mul(temp.Real(), temp.Real(), temp.Real());
            mpf_mul(temp.Imag(), temp.Imag(), temp.Imag());
            mpf_mul(next.Imag(), z.Real(), z.Imag());
            mpf_mul_ui(next.Imag(), next.Imag(), 2);
            mpf_add(next.Imag(), next.Imag(), m_Cy);
            mpf_sub(next.Real(), temp.Real(), temp.Imag());
            mpf_add(next.Real(), next.Real(), m_Cx);
        } else {
            mpf_add(temp.Real(), z.Real(), z.Imag());
            mpf_sub(temp.Imag(), z.Real(), z.Imag());
            mpf_mul(next.Real(), temp.Real(), temp.Imag());
            mpf_add(next.Real(), next.Real(), m_Cx);
            mpf_mul_2exp(temp.Real(), z.Real(), 1);
            mpf_mul(next.Imag(), temp.Real(), z.Imag());
            mpf_add(next.Imag(), next.Imag(), m_Cy);
        }
        z.Swap(next);
    }

    // An ordinary CPU operand is already the exact reference when every
    // previous step landed on the target grid. Reading the live operands
    // avoids rounding away a carry limb in an intermediate mpf_set. The
    // caller must finish publication before the next Prepare or Resume.
    const ScopedMpirComplex *
    ExactCpuState() const
    {
        if (m_Stats.GpuTarget || m_Capture.Active() || m_LastBits != m_Full ||
            m_Anchor.Bits() != m_Full || !m_Error.IsZero())
            return nullptr;
        return &m_Anchor;
    }

    // A scan borrows only fixed-width CPU operands. The bounds and the
    // product schedule do not change during an interval. In particular
    // the current state remains in the same MPIR descriptors on exit.
    struct CpuRun {
        mpf_ptr X{}, Y{}, Sum{}, Difference{}, NextY{};
        mpf_srcptr Cx{}, Cy{};
        RefOrbitMT2Worker *Worker{};

        template <bool parallel>
        void
        Advance() const
        {
            if constexpr (parallel) {
                // Start takes a private copy of 2*x before returning.
                Worker->Start(NextY, X, Y, Cy);
            } else {
                mpf_mul_2exp(Sum, X, 1);
                mpf_mul(NextY, Sum, Y);
                mpf_add(NextY, NextY, Cy);
            }
            mpf_add(Sum, X, Y);
            mpf_sub(Difference, X, Y);
            mpf_mul(X, Sum, Difference);
            mpf_add(X, X, Cx);
            if constexpr (parallel)
                Worker->Join();
            mpf_swap(Y, NextY);
        }
    };

    void
    ReviewCpuOperand()
    {
        m_CpuPending = false;
    }

    CpuRun
    BeginCpuRun()
    {
        if (!m_CpuPending || !ExactCpuState() ||
            m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3)
            return {};
        m_CpuUndo = false;
        m_CpuNext.SetWorkingBits(m_Full);
        m_CpuTemp.SetWorkingBits(m_Full);
        const bool parallel = ParallelCpu(m_Full);
        if (parallel && !m_ProductWorker)
            m_ProductWorker.emplace(*m_Workers);
        return {m_Anchor.Real(),
                m_Anchor.Imag(),
                m_CpuTemp.Real(),
                m_CpuTemp.Imag(),
                m_CpuNext.Imag(),
                m_Cx,
                m_Cy,
                parallel ? &*m_ProductWorker : nullptr};
    }

    // A very small return can erase inherited error on the *next* product.
    // Check a common rounding cell only at the same near returns eligible
    // for a fit. A full-width destination alone cannot erase any error.
    void
    CheckNextCpuReturn(ReturnMapErrorBound upper)
    {
        m_CheckNextCpu = !m_Stats.GpuTarget && !m_Error.IsZero() && !upper.IsZero() &&
                         upper.IsFinite() && upper.BinaryExponent() < -MinimumReturnMapDepth;
    }

    // MT2 and MT3 hold their batch lock between products. Give the team
    // to the fitter or interpolator after joining, even if fitting fails.
    // The next ordinary CPU step reacquires its own product workers.
    Platform::TaskWorkers *
    BorrowMapWorkers()
    {
        ReleaseProductWorkers();
        return m_Decision.Backend == RefOrbitBackend::HierarchicalCpuST ? nullptr : m_Workers;
    }

    void
    Drain()
    {
        m_Capture.Wait(m_Stats);
        ReleaseProductWorkers();
    }

    void
    Stop()
    {
        Drain();
        m_Capture.Stop();
        m_CheckNextCpu = m_Widen = m_CpuUndo = m_CpuPending = false;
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
        // Recover an exact finite state only if both product components
        // land in the same cell on the original full-width grid. Widening
        // alone never licenses resetting an inherited error.
        const bool onTarget =
            m_Capture.Active() ? m_Stats.GpuTarget && m_Capture.Bits() == m_Decision.Gpu->WorkingBits()
                               : !m_Stats.GpuTarget && requested == m_Full;
        const bool exact =
            onTarget &&
            RefOrbitHierarchicalRounding::SameNextInput(
                center, error, m_Cx, m_Cy, m_Full, m_Stats.GpuTarget ? &*m_Decision.Gpu : nullptr);
        if (m_Capture.Active()) {
            if (m_Capture.End() == index + 1 && index < m_Limit)
                return false;
            Propagate(ReturnMapErrorBound::Add(ReturnMapMagnitude(center), m_Error));
        } else {
            CpuAdvance(requested);
        }
        if (exact) {
            ++m_Stats.ExactReturns;
            m_Error = {};
            if (m_Capture.Active())
                SaveExact(index, center, true);
            else
                SaveExact(index + 1, m_Anchor, false);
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
            if (requested < m_Full && m_Error.IsZero())
                RememberBeforeSkip(index - 1);
            m_CpuPending = false;
            if (Route(requested, false) != RefOrbitProductRoute::Cpu)
                return Resume(index - 1, m_Anchor, m_Error, requested);
            const bool exact = std::exchange(m_CheckNextCpu, false) && requested == m_Full &&
                               RefOrbitHierarchicalRounding::SameNextInput(
                                   m_Anchor, m_Error, m_Cx, m_Cy, m_Full, nullptr);
            CpuAdvance(requested);
            if (exact) {
                ++m_Stats.ExactReturns;
                m_Error = {};
                SaveExact(index, m_Anchor, false);
            }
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
            if (CanRestore() || !Covers(requested)) {
                m_Capture.Checkpoint(m_Anchor);
                if (m_Stats.GpuTarget && m_Error.IsZero() && requested < m_Full)
                    SaveExact(index, m_Anchor, false);
            }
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

    // Keep one restart-independent checkpoint. On the CPU it is an
    // exact state. A GPU seed can instead have a proved exact successor:
    // re-uploading the same dyadic and consuming one fused step then
    // recreates the active input words, including across a bucket change.
    // Never label a replay from the initial parameter as a local repair.
    uint64_t
    RecoveryIndex() const
    {
        return m_ExactIndex ? m_ExactIndex + uint64_t(m_ExactAfterStep) : 0;
    }

    void
    RememberBeforeSkip(uint64_t index)
    {
        if (!m_Error.IsZero() || index <= 1)
            return;
        if (m_CpuPending && !m_Stats.GpuTarget) {
            SaveExact(index, m_Anchor, false);
        } else if (m_Capture.Active() && m_Stats.GpuTarget &&
                   m_Capture.WindowBits() == m_Decision.Gpu->WorkingBits() &&
                   index >= m_Capture.First() && index < m_Capture.End()) {
            // The retained input equals the whole active window. Its
            // projection may still have a nonzero clipping radius.
            ReturnMapErrorBound x, y;
            if (!m_Capture.Read(index, m_CpuTemp, x, y))
                SaveExact(index, m_CpuTemp, false);
        }
    }

    bool
    RestoreExact(uint64_t index, ScopedMpirComplex &scratch, bool &cancelled)
    {
        const auto first = RecoveryIndex();
        if (!first || first > index)
            return false;
        Stop();
        m_Anchor.Set(*m_ExactAnchor);
        m_Error = {};
        if (!StartBatch(m_ExactIndex, m_Full, true))
            return false;
        // StartBatch normally charges the upload. Here equality of the
        // active window was checked at save time, either on the saved row
        // itself or after its first fused step.
        m_Error = {};
        ++m_Stats.CheckpointRestores;
        m_Stats.Replayed += uint64_t(m_ExactAfterStep);
        // A terminal miss can be many millions of steps from the retained
        // checkpoint. Report deciles without advancing the publication cursor.
        const auto stride = std::max<uint64_t>(RefOrbitCaptureBatchSize, (index - first) / 10);
        uint64_t nextReport = stride;
        for (auto j = first; j < index; ++j) {
            if (j - first == nextReport) {
                Log::LogLine(__FILE__, __LINE__)
                    << "Hierarchical exact recovery Z" << j << " / Z" << index;
                nextReport += stride;
            }
            if ((j & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal()) {
                cancelled = true;
                return false;
            }
            if (!Prepare(j, m_Full, nullptr, scratch))
                return false;
            // Every replayed row has already passed the projection gate.
            // Do not append, repeat the stopping test or count it twice.
            m_CpuPending = !m_Capture.Active();
            ++m_Stats.Replayed;
        }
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
            if (!z.IsFinite())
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
            if (m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3)
                ++m_Stats.Mt3Steps;
            else if (ParallelCpu(m_LastBits))
                ++m_Stats.Mt2Steps;
            // A CPU stage has no speculative batch. Wait for the caller's
            // next request before multiplying a potentially terminal Z.
            m_CpuPending = true;
        }
    }

    std::pair<RefOrbitBackend, uint32_t>
    CurrentProgress() const
    {
        const auto engine =
            m_LastRoute == RefOrbitProductRoute::Transform ? RefOrbitBackend::HierarchicalGpuNtt
            : m_LastRoute == RefOrbitProductRoute::Direct  ? RefOrbitBackend::HierarchicalGpuDirect
            : m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3
                ? RefOrbitBackend::HierarchicalCpuMT3
            : ParallelCpu(m_LastBits) ? RefOrbitBackend::HierarchicalCpuMT2
                                      : RefOrbitBackend::HierarchicalCpuST;
        return {engine, m_LastBits};
    }

private:
    void
    SaveExact(uint64_t index, const ScopedMpirComplex &state, bool afterStep)
    {
        if (index <= 1 || index <= m_ExactIndex)
            return;
        if (!m_ExactAnchor)
            m_ExactAnchor.emplace(StorageBits() + GMP_NUMB_BITS);
        m_ExactAnchor->Set(state);
        m_ExactIndex = index;
        m_ExactAfterStep = afterStep;
    }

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
        if (m_Stats.StartingEngine == RefOrbitBackend::Auto)
            m_Stats.StartingEngine = CurrentProgress().first;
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
        const auto route = initial ? StartingRoute() : Route(requested, m_Capture.Active());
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
            ReleaseProductWorkers();
            if (!m_Capture.Start(gpu,
                                 m_Cx,
                                 m_Cy,
                                 initial ? nullptr : &m_Anchor,
                                 m_Window,
                                 m_Window < m_Cap,
                                 m_Decision.Backend == RefOrbitBackend::HierarchicalGpuDirect ||
                                     (initial && route == RefOrbitProductRoute::Direct &&
                                      m_Decision.Precision.Guard.Mode == RefOrbitGuardMode::Custom)))
                return false;
            // Transfer to a new grid can only add error, even when a
            // previous state is widened. Keep the incoming uncertainty.
            if (!initial) {
                // Uploading a tiny endpoint loses bits relative to its
                // magnitude, not to unit scale. Charging a unit-scale
                // floor here can erase an entire protected prefix.
                const auto transfer = ReturnMapErrorBound::ScaleByPowerOfTwo(
                    ReturnMapMagnitude(m_Anchor), 3 - int64_t(m_Capture.Bits()));
                m_Error = ReturnMapErrorBound::Add(m_Error, transfer);
            }
        }
        RecordWidth(m_Capture.Bits(), m_Capture.WindowBits(), m_Capture.Route());
        const auto count = std::min<uint64_t>(RefOrbitCaptureBatchSize, m_Limit - index + 1);
        m_Capture.Run(index, count, m_Stats);
        if (!restoring)
            QueueNext(index);
        return true;
    }

    // A matching finite step has zero *comparison* error. Charge the
    // difference of two rounded recurrences only after a change of grid,
    // approximation, or arithmetic. The radius-four noise estimate scales
    // quadratically along the remaining (ordinary-only) escape tail.
    void
    AdvanceError(ReturnMapErrorBound z, uint32_t bits, bool target)
    {
        if (target && m_Error.IsZero())
            return;
        const auto transport = ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), m_Error), m_Error);
        const auto scale = z.IsZero() ? 0 : std::max<int64_t>(0, z.BinaryExponent() - 1);
        const auto noise = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapStepNoise(std::min(bits, m_Full)), 2 * scale);
        m_Error = ReturnMapErrorBound::Add(transport, noise);
    }

    void
    Propagate(ReturnMapErrorBound z)
    {
        AdvanceError(
            z, m_Capture.Bits(), m_Stats.GpuTarget && m_Capture.Bits() == m_Decision.Gpu->WorkingBits());
    }

    bool
    ParallelCpu(uint32_t bits) const
    {
        if (bits == m_Full && m_Decision.Precision.Start == RefOrbitBackend::HierarchicalCpuST)
            return false;
        return m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT2 ||
               (m_Decision.Backend == RefOrbitBackend::HierarchicalReturnMap && m_Workers &&
                bits >= RefOrbitBackendPolicy::HierarchicalParallelBits && m_ParallelCapable);
    }

    void
    ReleaseProductWorkers()
    {
        if (m_Squares) {
            m_Squares->Finish();
            m_Squares.reset();
        }
        if (m_ProductWorker) {
            m_ProductWorker->Finish();
            m_ProductWorker.reset();
        }
    }

    // MPIR destinations use the proposed width. All input limbs remain
    // available until the step has finished, including both components
    // of the original parameter. Widening cannot cancel earlier error.
    void
    CpuAdvance(uint32_t bits)
    {
        ++m_Stats.CpuUpdates;
        const bool target = !m_Stats.GpuTarget && bits == m_Full;
        const auto x = m_Anchor.Real(), y = m_Anchor.Imag();
        m_CpuNext.SetWorkingBits(bits);
        m_CpuTemp.SetWorkingBits(bits);
        if (m_Decision.Backend == RefOrbitBackend::HierarchicalCpuMT3) {
            if (!m_Squares)
                m_Squares.emplace(*m_Workers, m_Anchor, m_CpuTemp);
            m_Squares->Start();
            mpf_mul(m_CpuNext.Imag(), x, y);
            mpf_mul_ui(m_CpuNext.Imag(), m_CpuNext.Imag(), 2);
            mpf_add(m_CpuNext.Imag(), m_CpuNext.Imag(), m_Cy);
            m_Squares->Join();
            mpf_sub(m_CpuNext.Real(), m_CpuTemp.Real(), m_CpuTemp.Imag());
            mpf_add(m_CpuNext.Real(), m_CpuNext.Real(), m_Cx);
        } else {
            const bool parallel = ParallelCpu(bits);
            if (parallel) {
                if (!m_ProductWorker)
                    m_ProductWorker.emplace(*m_Workers);
                m_ProductWorker->Start(m_CpuNext.Imag(), x, y, m_Cy);
            } else {
                ReleaseProductWorkers();
            }
            mpf_add(m_CpuTemp.Real(), x, y);
            mpf_sub(m_CpuTemp.Imag(), x, y);
            mpf_mul(m_CpuNext.Real(), m_CpuTemp.Real(), m_CpuTemp.Imag());
            mpf_add(m_CpuNext.Real(), m_CpuNext.Real(), m_Cx);
            if (parallel) {
                m_ProductWorker->Join();
            } else {
                mpf_mul_2exp(m_CpuTemp.Real(), x, 1);
                mpf_mul(m_CpuNext.Imag(), m_CpuTemp.Real(), y);
                mpf_add(m_CpuNext.Imag(), m_CpuNext.Imag(), m_Cy);
            }
        }
        m_Anchor.Swap(m_CpuNext);
        m_AnchorError = m_Error;
        m_CpuUndo = bits < m_Full;
        // The old input still occupies the opposite ping-pong buffer.
        // A full-width target step with no inherited error is identical
        // by construction and needs no second MPIR norm calculation.
        if (!target || !m_Error.IsZero()) {
            const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_CpuNext), m_Error);
            AdvanceError(z, bits, target);
        }
        RecordWidth(bits, std::min(bits, m_Window), RefOrbitProductRoute::Cpu);
    }

    mpf_srcptr m_Cx, m_Cy;
    uint64_t m_Limit;
    uint32_t m_Full, m_Cap, m_Window;
    const RefOrbitDecision &m_Decision;
    Platform::TaskWorkers *m_Workers;
    const bool m_ParallelCapable{Platform::LogicalProcessorCount() >= 2};
    RefOrbitReturnMapStats &m_Stats;
    RefOrbitHierarchicalCapture m_Capture;
    ScopedMpirComplex m_Anchor, m_Staged, m_CpuNext, m_CpuTemp;
    ReturnMapErrorBound m_Error, m_AnchorError;
    std::optional<ScopedMpirComplex> m_ExactAnchor;
    uint64_t m_ExactIndex{};
    bool m_ExactAfterStep{};
    bool m_CpuUndo{};
    bool m_Widen{};
    bool m_CpuPending{};
    bool m_CheckNextCpu{};
    RefOrbitProductRoute m_LastRoute{};
    uint32_t m_LastBits{};
    // Join before any pair borrowed by a worker is destroyed.
    std::optional<RefOrbitMT2Worker> m_ProductWorker;
    std::optional<RefOrbitHierarchicalSquares> m_Squares;
};

} // namespace FractalShark
