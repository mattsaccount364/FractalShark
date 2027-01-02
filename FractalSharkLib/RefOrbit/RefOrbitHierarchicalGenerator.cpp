#include "stdafx.h"
#include "RefOrbit/RefOrbitHierarchicalGenerator.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "RefOrbit/RefOrbitBlockWords.h"
#include "RefOrbit/RefOrbitHierarchicalInterpolation.h"
#include "RefOrbit/RefOrbitHierarchicalTrajectory.h"
#include "RefOrbit/RefOrbitProgress.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace FractalShark {

namespace {

// Fit disjoint intervals of the prefix independently. Each polynomial
// represents a *difference*, so no segment needs the endpoint computed by
// its predecessor during training. Only the short evaluation chain is
// serial. It carries the full incoming disk across every join.
class RefOrbitPolynomialChain {
public:
    struct Segment {
        size_t First, End;
        std::unique_ptr<RefOrbitReturnPolynomial> Map;
        RefOrbitFitWork Work{};
        double Headroom{std::numeric_limits<double>::infinity()};
        bool Ready{}, Cancelled{};
    };

    RefOrbitPolynomialChain(const RefOrbitFitPlan &plan,
                            ReturnMapErrorBound noise,
                            uint32_t width,
                            size_t threads,
                            const ReturnMapHistory &history,
                            size_t target,
                            RefOrbitSharedPrefix share)
        : m_Threads(threads), m_Delta(width), m_Next(width), m_Zero(GMP_NUMB_BITS)
    {
        // Row j contains H_(j+1). Each piece covers [first,end), leaving
        // the endpoint for the next piece or for the final Horner sum.
        // On a shorter fit, target can stop at an already trained suffix.
        const auto start = plan.Shift ? plan.Shift - 1 : 0;
        const auto count = target - 1 - start;
        auto bound = plan.Shift
                         ? plan.ShiftDomain
                         : ReturnMapErrorBound::Add(ReturnMapErrorBound::Square(plan.Domain), noise);

        // A piece starts with one active coefficient. Restarting that
        // expansion after a strong nonlinearity avoids carrying expensive
        // powers through the entire worker interval. Amortize the serial
        // Horner joins over hundreds of rows and bound coefficient memory
        // independently of orbit length, including for a single worker.
        constexpr size_t rowsPerPiece = 256;
        constexpr size_t maxPieces = 256;
        const bool split = plan.Terms > 1 && !plan.Speculative && (threads > 1 || plan.Shift);
        const auto pieces =
            split ? std::clamp(1 + (count - 1) / rowsPerPiece, threads, maxPieces) : threads;
        m_Segments.reserve(pieces + 1);
        auto first = start;
        for (size_t i = 0; i < pieces;) {
            // Split once at the earlier return q, so [k,q) can later
            // be transferred intact. Do not round q to a worker boundary.
            const auto next = start + count * (i + 1) / pieces;
            const auto end = first + 1 < share.End ? std::min(next, share.End - 1) : next;
            auto part = plan;
            if (first != start || end + 1 <= share.End) {
                part.Shift = first + 1;
                // Twice the predicted radius gives the next measured
                // disk some slack. For the common part, scale by the
                // squared ratio of the two proposed argument domains.
                // No linearity assumption is used for acceptance: Step
                // checks membership afresh at every join on both paths.
                int64_t expansion = 1;
                if (end + 1 <= share.End) {
                    expansion +=
                        2 * std::max<int64_t>(
                                0, share.Domain.BinaryExponent() - plan.Domain.BinaryExponent());
                    m_CommonPieces = m_Segments.size() + 1;
                    m_CommonDomain = share.Domain;
                }
                part.ShiftDomain = ReturnMapErrorBound::ScaleByPowerOfTwo(bound, expansion);
            }
            m_Segments.push_back({first, end, std::make_unique<RefOrbitReturnPolynomial>(part, noise)});
            if (end == target - 1)
                break;
            // This scalar pass reads only row metadata. An unhelpful
            // proposal keeps one piece and offers nothing for reuse.
            for (auto j = first; j < end; ++j) {
                const auto linear = ReturnMapErrorBound::Twice(history.Upper(j));
                bound = ReturnMapErrorBound::Add(
                    ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Add(linear, bound), bound),
                    noise);
            }
            if (!InsideReturnMapDisk(bound)) {
                m_Threads = 1;
                m_CommonPieces = 0;
                m_Segments.clear();
                m_Segments.push_back(
                    {start, target - 1, std::make_unique<RefOrbitReturnPolynomial>(plan, noise)});
                break;
            }
            first = end;
            if (end == next)
                ++i;
        }
    }

    // A later fit can annotate the history even when it is declined.
    // Therefore only the very next fit can claim the old interior gates.
    // Borrow the coefficients until its first endpoint is accepted. The
    // old chain owns them and remains callable on a failed trial.
    static std::span<Segment>
    ClaimPrefix(RefOrbitPolynomialChain *old, size_t length, ReturnMapErrorBound input)
    {
        if (!old)
            return {};
        const auto count = std::exchange(old->m_CommonPieces, 0);
        if (!count || old->m_Segments[count - 1].End != length - 1 ||
            !ReturnMapErrorBound::Less(input, old->m_CommonDomain))
            return {};
        return {old->m_Segments.data(), count};
    }

    void
    Adopt(std::span<Segment> suffix)
    {
        m_Segments.reserve(m_Segments.size() + suffix.size());
        for (auto &segment : suffix)
            m_Segments.emplace_back(std::move(segment));
    }

    const RefOrbitFitPlan &
    Plan() const
    {
        return m_Segments.front().Map->Plan();
    }
    size_t
    PieceCount() const
    {
        return m_Segments.size();
    }

    size_t
    Threads() const
    {
        return m_Threads;
    }

    // A block advances one complete piece. A very short chain cannot
    // supply many independent blocks. Bound temporary device storage
    // by one batch of maps and leave other lengths with the CPU fitter.
    bool
    CanFitOnDevice() const
    {
        constexpr size_t minimumPieces = 16;
        constexpr size_t maxRows = 65536;
        const auto count = m_Segments.back().End - m_Segments.front().First;
        const auto stride = m_Segments.front().Map->DeviceStride();
        return m_Segments.size() >= minimumPieces && count <= maxRows && stride > 0 &&
               stride <= HpShark::RefOrbitFitDigit::MaximumDigits;
    }

    template <bool Device>
    bool
    Train(ReturnMapHistory &history,
          RefOrbitSampleFormat format,
          uint32_t capacity,
          RefOrbitLinearSeries *series,
          Platform::TaskWorkers *workers,
          RefOrbitReturnMapStats &stats,
          RefOrbitFitWork &work,
          bool &cancelled)
    {
        const auto first = m_Segments.front().First;
        const auto count = m_Segments.back().End - first;
        const auto stride = m_Segments.front().Map->DeviceStride();
        std::optional<ReturnMapScratchBuffer<uint8_t>> scratch;
        HpShark::RefOrbitFitRow *layout = nullptr;
        HpShark::RefOrbitFitDigit *bases = nullptr;
        if constexpr (Device) {
            // One page-aligned file mapping. Start the lifetime of both
            // trivial arrays in place. A lane owns distinct grid rows,
            // digit slots and projection bounds until join.
            static_assert(sizeof(HpShark::RefOrbitFitRow) % alignof(HpShark::RefOrbitFitDigit) == 0);
            const auto bytes = sizeof(HpShark::RefOrbitFitRow) * count;
            auto *memory =
                scratch.emplace().Extend(bytes + count * stride * sizeof(HpShark::RefOrbitFitDigit));
            layout = ::new (memory) HpShark::RefOrbitFitRow[count];
            bases = ::new (memory + bytes) HpShark::RefOrbitFitDigit[count * stride];
        }
        const auto fit = [&](Segment &segment) {
            RefOrbitSampleEnvelope gate;
            RefOrbitReturnMapStats local;
            ScopedMpirComplex base(capacity);
            for (size_t j = segment.First; j < segment.End; ++j) {
                if ((j & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                    AbortMonitor::GetStopCalculatingGlobal()) {
                    segment.Cancelled = true;
                    return;
                }
                const auto epsilon = history.Load(j, base);
                const auto variation =
                    Device ? segment.Map->BoundedVariation() : segment.Map->Variation();
                const auto radius = ReturnMapErrorBound::Add(epsilon, variation);
                if (!InsideReturnMapDisk(ReturnMapErrorBound::Add(ReturnMapMagnitude(base), radius)) ||
                    !gate.Accept(base.Real(), format, radius, local) ||
                    !gate.Accept(base.Imag(), format, radius, local))
                    return;
                if constexpr (Device) {
                    if (!segment.Map->PlanDeviceRow(
                            base, epsilon, layout[j - first], bases + (j - first) * stride))
                        return;
                } else {
                    const auto ready =
                        segment.Map->Advance(base, epsilon, series ? &series->At(j) : nullptr);
                    segment.Work.ChargeRow(static_cast<uint32_t>(segment.Map->ActiveTerms()));
                    if (!ready)
                        return;
                }
                // No append or resize until the join. The digit tape is
                // read-only and each row has exactly one metadata writer.
                history.SetVariation(j, variation);
            }
            segment.Headroom = local.MinimumHeadroom;
            segment.Ready = true;
        };
        // Distribute successive pieces across lanes. A near return
        // can make adjacent pieces much more costly than the rest.
        const auto trainLane = [&](size_t lane) {
            for (size_t i = lane; i < m_Segments.size(); i += m_Threads) {
                fit(m_Segments[i]);
                if (!m_Segments[i].Ready)
                    return;
            }
        };
        if (m_Threads == 1) {
            trainLane(0);
        } else {
            // Coefficients outlive the worker TLS arenas. All their MPIR
            // allocations were made on the owner before launching. The
            // batch join publishes the disjoint outputs to that owner.
            Platform::TaskWorkers::Batch batch(
                *workers,
                m_Threads - 1,
                [&](size_t i) {
                    MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                    trainLane(i + 1);
                },
                nullptr);
            trainLane(0);
            batch.Wait();
        }
        bool ready = true;
        for (const auto &segment : m_Segments) {
            work.Rows += segment.Work.Rows;
            work.ScalarProducts += segment.Work.ScalarProducts;
            cancelled |= segment.Cancelled;
            ready &= segment.Ready;
            stats.MinimumHeadroom = std::min(stats.MinimumHeadroom, segment.Headroom);
        }
        if constexpr (Device) {
            if (ready) {
                std::vector<HpShark::RefOrbitFitPiece> pieces;
                pieces.reserve(m_Segments.size());
                for (const auto &part : m_Segments)
                    pieces.push_back({static_cast<uint32_t>(part.First - first),
                                      static_cast<uint32_t>(part.End - part.First)});
                const auto slots = size_t(stride) * HpShark::RefOrbitFitDigit::Powers;
                std::vector<HpShark::RefOrbitFitDigit> output(slots * pieces.size());
                HpShark::FitRefOrbitPolynomials(
                    stride, pieces, {layout, count}, {bases, count * stride}, output);
                for (size_t i = 0; i < pieces.size(); ++i) {
                    auto &part = m_Segments[i];
                    part.Map->SetDeviceCoefficients(
                        layout[part.End - 1 - first], output.data() + i * slots, stride);
                }
                work.DevicePieces += pieces.size();
                work.DeviceRows += count;
                work.Rows += count;
            }
        }
        return ready;
    }

    bool
    Step(const ScopedMpirComplex &base,
         ReturnMapErrorBound baseError,
         const ScopedMpirComplex &center,
         ReturnMapErrorBound error,
         ScopedMpirComplex &out,
         ReturnMapErrorBound &radius,
         std::span<Segment> suffix)
    {
        const auto *input = &center;
        const auto count = m_Segments.size() + suffix.size();
        for (size_t i = 0; i < count; ++i) {
            auto &segment = i < m_Segments.size() ? m_Segments[i] : suffix[i - m_Segments.size()];
            // Only the last piece adds H_p. Adding and subtracting H at
            // each join would throw away the low digits of the difference.
            if (i + 1 == count)
                return segment.Map->Step(base, baseError, *input, error, out, radius);
            if (!segment.Map->Step(m_Zero, {}, *input, error, m_Next, radius))
                return false;
            m_Delta.Swap(m_Next);
            input = &m_Delta;
            error = radius;
        }
        return false;
    }

private:
    size_t m_Threads;
    size_t m_CommonPieces{};
    ReturnMapErrorBound m_CommonDomain;
    std::vector<Segment> m_Segments;
    ScopedMpirComplex m_Delta, m_Next, m_Zero;
};

} // namespace

// One state per attempt. The caller owns parameters and publication, including
// the policy for a failed attempt after all local repairs are exhausted.
// The proposed precision, polynomial degree and product route are never used
// as evidence that a projected sample is safe.
class RefOrbitHierarchicalGenerator::State {
public:
    State(mpf_srcptr cx,
          mpf_srcptr cy,
          uint64_t limit,
          RefOrbitSampleFormat format,
          const RefOrbitDecision &decision,
          Platform::TaskWorkers *workers,
          const RefOrbitProgressSink *progress)
        : m_Limit(limit), m_Format(format), m_Cx(cx), m_Cy(cy),
          m_Full(static_cast<uint32_t>(mpf_get_prec(cx))), m_Cap(std::min(m_Full, RefOrbitFitCeiling)),
          m_Noise(ReturnMapStepNoise(m_Full)), m_Hints(m_Full), m_Decision(decision), m_Workers(workers),
          m_Progress(progress), m_Trajectory(cx,
                                             cy,
                                             limit,
                                             m_Full,
                                             m_Cap,
                                             DeferTraining() ? ProbeWindow() : m_Cap,
                                             m_Decision,
                                             workers,
                                             m_Stats),
          m_H(WorkBits()), m_Base(WorkBits()), m_Return(WorkBits()), m_Output(WorkBits()),
          m_Temp(WorkBits()), m_Delta(WorkBits())
    {
        m_Stats.Precision = decision.Precision;
        m_Stats.ProjectionFormat = format == RefOrbitSampleFormat::Native32   ? "32-bit float"
                                   : format == RefOrbitSampleFormat::Native64 ? "64-bit double"
                                   : format == RefOrbitSampleFormat::Hdr32    ? "HDR 32-bit float"
                                                                              : "HDR 64-bit double";
        // Only the full history can train shifted maps. Sparse
        // interpolation uses its own measured projection margins.
        if (!DeferTraining()) {
            m_GuardBits = RefOrbitHierarchicalRounding::GuardBits(cx, cy, m_Full);
            if (m_GuardBits)
                m_Hints.Reserve(m_GuardBits + GMP_NUMB_BITS);
        }
        // A structurally real orbit must retain exact zero imaginary
        // words. Narrowing a tiny nonzero component is never a zero proof.
        m_FullOnly = !mpf_sgn(cy);
        m_NoMoreFits = m_FullOnly;
        // Until a usable return, keep a CPU start on the exact target
        // grid. Very wide orbits have their own sparse capture path.
        if (!m_FullOnly && !m_Stats.GpuTarget && !DeferTraining())
            m_Discovery.emplace();
        if (m_Format == RefOrbitSampleFormat::Native32) {
            m_MinExponent = std::numeric_limits<float>::min_exponent / GMP_NUMB_BITS + 1;
            m_MaxExponent = (std::numeric_limits<float>::max_exponent - 1) / GMP_NUMB_BITS;
        } else if (m_Format == RefOrbitSampleFormat::Native64) {
            m_MinExponent = std::numeric_limits<double>::min_exponent / GMP_NUMB_BITS + 1;
            m_MaxExponent = (std::numeric_limits<double>::max_exponent - 1) / GMP_NUMB_BITS;
        }
        if (DeferTraining() && !m_FullOnly) {
            m_Probe.emplace();
            // At least a prefix, a second traversal and a target are
            // needed. The ordinary CPU polynomial remains first choice.
            if (limit >= 3 * RefOrbitSparseReturns::MinimumLength)
                m_Sparse.emplace(m_Full, m_Trajectory.StorageBits(), format, m_Stats, &m_Trajectory);
        }
        if (!m_Trajectory.Supported()) {
            m_Stats.Reason = "capture unavailable or unsupported seed";
            m_Stats.FailureIndex = 1;
        }
    }

    auto
    CurrentProgress() const
    {
        return m_Trajectory.CurrentProgress();
    }

    RefOrbitReturnMapStats
    Finish()
    {
        m_Trajectory.Drain();
        auto stats = m_Stats;
        stats.FitWork = m_FitWork;
        // The observer can stop after any word. Finalize a snapshot without
        // committing a partial traversal to the live counters a second time.
        stats.PolynomialLevels = m_PolynomialLevels;
        if (!stats.PolynomialLevels.empty())
            FinishLevel(stats.PolynomialLevels.back());
        stats.InterpolationLengths = m_InterpolationLengths;
        if (m_JumpLength && m_JumpOffset)
            CountJump(
                stats.InterpolationLengths, m_JumpLength, m_JumpOffset, stats.LastInterpolationDepth);
        for (const auto &row : stats.InterpolationLengths) {
            if (row.Depth > 1) {
                stats.NestedApplications += row.Applications;
                stats.NestedSteps += row.Skipped;
            }
        }
        if (m_Sparse)
            stats.SparseBytes = m_Sparse->Bytes();
        stats.ScratchBytes = m_History.Bytes() + (m_Probe ? m_Probe->Bytes() : 0) + stats.SparseBytes +
                             (m_Deferred ? m_Deferred->States.Bytes() : 0);
        for (const auto &run : m_CompletedRuns)
            stats.ScratchBytes += run->States.Bytes() + run->Radii.Bytes();
        if (m_Discovery)
            stats.ScratchBytes += m_Discovery->Bytes();
        return stats;
    }

    void
    ConsumeRepeats(size_t count)
    {
        // An unshifted map has already checked the entire interior. Only
        // its cursor and the number of published words advance here.
        if (m_Phase != Phase::Blocks || !m_Offset || m_Map->Plan().Shift ||
            count >= m_Stats.Block - m_Offset)
            throw FractalSharkSeriousException("Hierarchical repeat exceeds its accepted interior");
        m_Offset += count;
        m_Stats.Repeated += count;
    }

    void
    DeferCpuFit()
    {
        m_RequestHistory = false;
    }

    bool
    NeedsReview(uint64_t index) const
    {
        // Hand off the already computed row before publication at each
        // checkpoint, near return or exceptional coordinate. The scalar
        // path and the streaming publisher share this same cursor.
        return !NormalCpuCoordinate(m_Run.X) || !NormalCpuCoordinate(m_Run.Y) ||
               (m_Discovery && ((index - 1) % RefOrbitCaptureBatchSize == 0 ||
                                (ReturnComponent(m_Run.X) && ReturnComponent(m_Run.Y))));
    }

    void
    ChargeRun(uint64_t count)
    {
        m_Stats.Direct += count;
        m_Stats.CpuSteps += count;
        m_Stats.Mt2Steps += m_Run.Worker ? count : 0;
    }

    template <bool parallel>
    bool
    StreamCpuRange(uint64_t first, PublishSample publish, void *context)
    {
        for (auto index = first; index <= m_Limit; ++index) {
            m_Run.Advance<parallel>();
            if (NeedsReview(index)) {
                m_Stats.CpuUpdates += index - first + 1;
                ChargeRun(index - first);
                m_Ready = true;
                return false;
            }
            if (publish(context, m_Run.X, m_Run.Y) || index == m_Limit) {
                m_Stats.CpuUpdates += index - first + 1;
                ChargeRun(index - first + 1);
                return true;
            }
        }
        return false;
    }

    bool
    StreamCpu(uint64_t index, PublishSample publish, void *context)
    {
        if (!m_Run.X || m_Ready || index > m_Limit)
            return false;
        return m_Run.Worker ? StreamCpuRange<true>(index, publish, context)
                            : StreamCpuRange<false>(index, publish, context);
    }

    RefOrbitHierarchicalSample
    Next(uint64_t index)
    {
        if (m_Run.X) {
            if (!std::exchange(m_Ready, false)) {
                if (m_Run.Worker)
                    m_Run.Advance<true>();
                else
                    m_Run.Advance<false>();
                ++m_Stats.CpuUpdates;
                if (!NeedsReview(index)) {
                    ChargeRun(1);
                    return {RefOrbitHierarchicalSource::Direct, 0, m_Run.X, m_Run.Y};
                }
            }
            m_Run = {};
            const auto &point = *m_Trajectory.ExactCpuState();
            if (NormalCpuCoordinate(point.Real()) && NormalCpuCoordinate(point.Imag())) {
                if (m_Discovery)
                    Discover(index, point);
                return ExactCpuSample(index, point);
            }
            m_Trajectory.ReviewCpuOperand();
        }
        return NextGeneral(index);
    }

private:
    RefOrbitHierarchicalSample
    NextGeneral(uint64_t index)
    {
        const auto sample = TryNext(index);
        const auto first = m_Trajectory.RecoveryIndex();
        if (sample.From != RefOrbitHierarchicalSource::Restart || m_FullOnly || !first ||
            first > index || m_Cancelled)
            return sample;

        return RecoverExact(index, first, m_Stats.Reason);
    }

    RefOrbitHierarchicalSample
    RecoverExact(uint64_t index, uint64_t first, const char *reason)
    {
        // Prefer a slower suffix to discarding a long, validated prefix.
        // Re-enter the original finite recurrence exactly once and pin its
        // width for the remainder. Only a failed repair can ask the caller
        // for an actual restart, which is separately controlled by policy.
        m_FullOnly = m_NoMoreFits = true;
        m_Discovery.reset();
        m_RequestHistory = false;
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical exact recovery starting at Z" << first << " for Z" << index << " ("
            << index - first << " updates, " << reason << ", " << m_Stats.FailureComponent
            << "). Previously published rows remain valid.";
        const auto begin = std::chrono::steady_clock::now();
        ScopedRefOrbitPhase phase(m_Progress, RefOrbitPhase::Recovering);
        if (!m_Trajectory.RestoreExact(index, m_H, m_Cancelled))
            return m_Cancelled ? CancelledSample() : Reject(index, reason);
        m_Stats.RecoveryFirst = first;
        m_Stats.RecoveryThrough = index;
        m_Stats.RecoveryReason = reason;
        m_Stats.RecoveryMilliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
                                           std::chrono::steady_clock::now() - begin)
                                           .count();
        m_Phase = Phase::Ordinary;
        m_Pending.reset();
        m_MaybeJump = m_ResumeJump = false;
        m_JumpLength = 0;
        if (m_Sparse) {
            m_Stats.SparseBytes = m_Sparse->Bytes();
            m_Sparse.reset();
        }
        m_Probe.reset();
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical checkpoint recovery from Z" << first << " through Z" << index
            << ", component=" << m_Stats.FailureComponent;
        ReportContinuation(index, reason, m_Full);
        ClearProbe();
        m_Stats.FailureIndex = 0;
        m_Stats.Reason = "full-width checkpoint recovery";
        return Ordinary(index);
    }

private:
    RefOrbitHierarchicalSample
    TryNext(uint64_t index)
    {
        if (m_Stats.FailureIndex)
            return {RefOrbitHierarchicalSource::Restart, 0, nullptr, nullptr};
        if (m_Cancelled)
            return CancelledSample();
        // A terminal sample needs no fitting or reconstruction. Only
        // commit to that work if the stopping driver asks for another row.
        if (m_RequestHistory && !FinishDiscovery(index - 1))
            return CancelledSample();
        // A return outside the fitted domain can itself start a shorter
        // map. Only scan its history if the stopping driver asks for more.
        if (m_ConsiderDeferred && !ExpandDeferredBlocks())
            return CancelledSample();
        if (m_Pending) {
            // A period may stop on the candidate. Fit only if the caller
            // needs the next sample, before modifying the previous cursor.
            const auto plan = *m_Pending;
            m_Pending.reset();
            const auto start = std::chrono::steady_clock::now();
            ScopedRefOrbitPhase phase(m_Progress, RefOrbitPhase::Fitting);
            if (!Train(plan) && m_Cancelled)
                return CancelledSample();
            m_Stats.FitNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - start)
                                          .count();
        }
        if (m_MaybeJump) {
            m_MaybeJump = false;
            ScopedRefOrbitPhase phase(m_Progress, RefOrbitPhase::Interpolating);
            m_JumpLength =
                m_Sparse->Prepare(index - 1, m_Limit - index + 1, *m_Probe, m_Hints.Gain(), m_Cancelled);
            if (m_Cancelled)
                return CancelledSample();
            if (m_JumpLength) {
                // Discard the old cursor only after acceptance. The missing
                // wide interiors rule out polynomial fitting from this tape.
                // Sparse discovery remains valid on the reserved projections.
                m_Trajectory.Stop();
                m_NoMoreFits = true;
                m_ResumeJump = false;
                m_JumpOffset = 0;
                m_Stats.Reason = "none";
            }
        }
        if (m_JumpLength)
            return EmitJump(index);
        if (m_ResumeJump) {
            // Chains of shorter maps need no intermediate GPU seed.
            // Resume exactly once when the current chain ends.
            m_ResumeJump = false;
            if (!m_Trajectory.Resume(index - 1,
                                     m_Sparse->Endpoint(),
                                     m_Sparse->EndpointError(),
                                     m_Hints.NextBits(index - 1)))
                return Reject(index, "cannot resume interpolated endpoint");
        }
        if (m_Phase == Phase::Protected)
            return ProtectedSample(index);
        if (m_Phase == Phase::Blocks && m_Map->Plan().Shift && !m_Offset) {
            const auto norm = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_Return), m_ReturnError);
            const bool eligible = m_Limit - index + 1 >= m_Map->Plan().Length &&
                                  ReturnMapErrorBound::Less(norm, m_Map->Plan().Domain);
            if (!m_Trajectory.Resume(index - 1, m_Return, m_ReturnError, m_Full))
                return Reject(index, "cannot resume protected recurrence");
            if (eligible) {
                // Resume first tries to put this successor back on the exact
                // target grid. If it cannot, a later repair would have to
                // cross the protected prefix again. When those full-width
                // steps alone cover the entire possible saving, rejoin at
                // the existing checkpoint now. Never start a new orbit just
                // to bound the cost of a speculative passage.
                const auto &plan = m_Map->Plan();
                const auto first = m_Trajectory.RecoveryIndex();
                if (first && first < index && !m_ReturnError.IsZero() &&
                    plan.Shift >= plan.Length - plan.Shift)
                    return RecoverExact(index, first, "protected prefix covers the remaining skip");
                m_Phase = Phase::Protected;
                return ProtectedSample(index);
            }
            // An exhausted domain is normal. Retain every accepted
            // endpoint, resume once and continue looking for smaller maps.
            ReportContinuation(index, "end of protected block run", m_Full);
            m_Phase = Phase::Ordinary;
            return Ordinary(index);
        }
        if (m_Phase == Phase::Blocks) {
            if (m_Offset != 0 || std::exchange(m_PreparedEndpoint, false) ||
                PrepareBlock(m_Limit - index + 1))
                return EmitBlock(index);

            // An exhausted block ends at a validated wide endpoint.
            // Continue the normal trajectory with its entire uncertainty.
            // This retains opportunities for a shorter block and the
            // exact recovery checkpoint, without a separate serial tail.
            if (!ExpandDeferredBlocks())
                return CancelledSample();
            const auto bits = m_Hints.NextBits(index - 1);
            if (!m_Trajectory.Resume(index - 1, m_Return, m_ReturnError, bits))
                return Reject(index, "cannot resume recurrence");
            ReportContinuation(index, "end of block run", bits);
            m_Phase = Phase::Ordinary;
        }
        return Ordinary(index);
    }

    enum class Phase { Ordinary, Protected, Blocks };

    bool
    DeferTraining() const
    {
        return m_Full >= RefOrbitFitCeiling;
    }

    uint32_t
    ProbeWindow() const
    {
        // The projection uses a leading binary64 window even for a
        // narrowed float. Allow an orbit-length guard for hard roundings.
        const bool single =
            m_Format == RefOrbitSampleFormat::Native32 || m_Format == RefOrbitSampleFormat::Hdr32;
        const uint32_t digits =
            single ? std::numeric_limits<float>::digits : std::numeric_limits<double>::digits;
        const auto proposal = digits + 1 + static_cast<uint32_t>(std::bit_width(m_Limit));
        return RoundToMpirLimbBits(std::max<uint32_t>(RefOrbitPublication::Precision + 1, proposal));
    }

    uint32_t
    WorkBits() const
    {
        return m_Cap + GMP_NUMB_BITS;
    }

    static RefOrbitHierarchicalSample
    CancelledSample()
    {
        return {RefOrbitHierarchicalSource::Cancelled, 0, nullptr, nullptr};
    }

    RefOrbitHierarchicalSample
    Reject(uint64_t index, const char *reason)
    {
        m_Stats.FailureIndex = index;
        m_Stats.Reason = reason;
        return {RefOrbitHierarchicalSource::Restart, 0, nullptr, nullptr};
    }

    bool
    StopRequested(uint64_t step)
    {
        if ((step & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
            AbortMonitor::GetStopCalculatingGlobal())
            m_Cancelled = true;
        return m_Cancelled;
    }

    void
    ClearProbe()
    {
        m_Stats.FailureComponent = "none";
        m_Stats.FailureBoundary = "none";
        m_Stats.FailureGapLog2 = m_Stats.FailureErrorLog2 = std::numeric_limits<double>::quiet_NaN();
    }

    // The state error bounds both coordinates. Capture truncation, however,
    // is relative to each independently normalized mantissa. A shared clip
    // can swamp the smaller component of a perfectly certifiable point.
    bool
    CheckProjections(const ScopedMpirComplex &point,
                     ReturnMapErrorBound xError,
                     ReturnMapErrorBound yError)
    {
        const bool x = m_Gate.Accept(point.Real(), m_Format, xError, m_Stats);
        if (x && m_Gate.Accept(point.Imag(), m_Format, yError, m_Stats))
            return true;
        m_Stats.FailureComponent = x ? "imaginary" : "real";
        return false;
    }

    RefOrbitSampleWords
    Words(mpf_srcptr x, mpf_srcptr y) const
    {
        const auto project = [x, y]<class T>() {
            return RefOrbitSampleWords::Capture(ProjectRefOrbitSample<T>(x).Published,
                                                ProjectRefOrbitSample<T>(y).Published);
        };
        switch (m_Format) {
            case RefOrbitSampleFormat::Hdr32:
                return project.template operator()<HDRFloat<float>>();
            case RefOrbitSampleFormat::Hdr64:
                return project.template operator()<HDRFloat<double>>();
            case RefOrbitSampleFormat::Native32:
                return project.template operator()<float>();
            case RefOrbitSampleFormat::Native64:
                return project.template operator()<double>();
        }
        throw FractalSharkSeriousException("Unsupported hybrid projection");
    }

    bool
    Accept(const ScopedMpirComplex &center, ReturnMapErrorBound radius)
    {
        return InsideReturnMapDisk(ReturnMapErrorBound::Add(ReturnMapMagnitude(center), radius)) &&
               CheckProjections(center, radius, radius);
    }

    // Keep the prediction one observation behind the current sample.
    // The first nonlinear term of the new return belongs to the *next*
    // prefix, even when this word came from a shorter repeated run.
    void
    Consider(uint64_t index, ReturnMapErrorBound z)
    {
        if (!InsideReturnMapDisk(z))
            m_NoMoreFits = true;
        if (!m_NoMoreFits)
            m_Pending = m_Hints.Candidate(index, m_Limit - index, z, !m_Probe);
        m_Hints.Observe(z);
    }

    // Only the GPU probe stores projected words here. The CPU publisher
    // already holds an exact prefix's projections during discovery.
    // After promotion the wide tape may include deferred runs.
    std::optional<size_t>
    Record(uint64_t index,
           const ScopedMpirComplex &point,
           ReturnMapErrorBound radius,
           ReturnMapErrorBound norm)
    {
        if (m_Discovery)
            return std::nullopt;
        const auto z = ReturnMapErrorBound::Add(norm, radius);
        std::optional<size_t> source;
        if (m_Probe)
            source = m_Probe->Append(Words(point.Real(), point.Imag()), z, m_Stats);
        else if (!m_NoMoreFits)
            TrainingTip().Append(point, radius, norm);
        Consider(index, z);
        return source;
    }

    // Sparse returns store at most one length per binary scale. Fold
    // repeated jumps into that small set only on completion or final stop.
    static void
    CountJump(std::vector<RefOrbitInterpolationLengthStats> &lengths,
              uint64_t length,
              uint64_t delivered,
              uint32_t depth)
    {
        auto row = std::find_if(lengths.begin(), lengths.end(), [length](const auto &entry) {
            return entry.Length == length;
        });
        if (row == lengths.end()) {
            lengths.push_back({length, 0, 0, depth});
            row = std::prev(lengths.end());
        }
        row->Applications += delivered == length;
        row->Skipped += delivered;
    }

    RefOrbitHierarchicalSample
    EmitJump(uint64_t index)
    {
        if (++m_JumpOffset < m_JumpLength) {
            const auto offset = m_JumpOffset - 1;
            m_Sparse->AppendInterior(*m_Probe, m_Hints, offset);
            ++m_Stats.Repeated;
            ++m_Stats.InterpolationRows;
            return {RefOrbitHierarchicalSource::Repeat, offset, nullptr, nullptr};
        }
        const auto &point = m_Sparse->Endpoint();
        const auto error = m_Sparse->EndpointError();
        const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(point), error);
        const auto word = Words(point.Real(), point.Imag());
        m_Probe->AppendJump(word, z, m_Stats);
        // The endpoint has its own high-precision value and inherited
        // error. It may seed a larger block even if it lacks the extra
        // margin to serve as an interior of a still longer block.
        m_Sparse->CheckMargin(index, point, error, error, word);
        RecordAnchor(index, point, error, z);
        m_Hints.Observe(z);
        ++m_Stats.Endpoints;
        ++m_Stats.InterpolationBlocks;
        CountJump(m_InterpolationLengths, m_JumpLength, m_JumpOffset, m_Stats.LastInterpolationDepth);
        m_Stats.LongestJump = std::max<uint64_t>(m_Stats.LongestJump, m_JumpLength);
        m_JumpLength = 0;
        m_ResumeJump = true;
        return {RefOrbitHierarchicalSource::Endpoint, 0, point.Real(), point.Imag()};
    }

    // Only a measured recurrence state or a checked endpoint reaches here.
    // A copied interior updates the gain, but is never itself a node. Once
    // polynomial discovery stops, keep tracking record returns explicitly.
    // RecordScale needs the nonlinearity *before* observing this point.
    void
    RecordAnchor(uint64_t index,
                 const ScopedMpirComplex &point,
                 ReturnMapErrorBound radius,
                 ReturnMapErrorBound z)
    {
        const auto scale = m_Hints.RecordScale(z);
        m_Sparse->Record(index, point, radius, scale);
        if (scale && m_NoMoreFits)
            m_Hints.RetainPrefix(index, z);
        m_MaybeJump = true;
    }

    void
    CaptureAnchor(uint64_t index, ReturnMapErrorBound z)
    {
        if (!m_Sparse || index < RefOrbitSparseReturns::MinimumLength ||
            !ReturnMapErrorBound::Less(z, ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth)))
            return;
        auto &point = m_Sparse->Anchor();
        ReturnMapErrorBound radius;
        if (m_Trajectory.ReadAnchor(index, point, radius))
            RecordAnchor(index, point, radius, z);
    }

    // Discovery uses at most two intervals per reconstruction lane.
    // Z1 comes from the parameter. When the next boundary would fill the
    // table, keep the even boundaries and double the stride. No stored
    // coordinate is regenerated or rounded during thinning.
    static constexpr size_t TrainingLanes = 16;
    struct CpuBoundaries {
        // Keep construction available to optional::emplace while the
        // enclosing generator is still incomplete on Clang.
        CpuBoundaries() : Count(0), Stride(RefOrbitCaptureBatchSize) {}

        size_t Count;
        size_t Stride;
        std::array<std::unique_ptr<ScopedMpirComplex>, 2 * TrainingLanes - 1> Points;

        void
        Capture(size_t offset, const ScopedMpirComplex &point)
        {
            if (offset % Stride)
                return;
            if (Count == Points.size()) {
                Count /= 2;
                for (size_t i = 0; i < Count; ++i)
                    std::swap(Points[i], Points[2 * i + 1]);
                Stride *= 2;
            }

            // An MPIR sum may retain a carry limb above the normal
            // destination precision. Copy into a wider allocation, then
            // restore the original arithmetic width on the receiving lane.
            auto &entry = Points[Count++];
            if (!entry)
                entry = std::make_unique<ScopedMpirComplex>(point.Bits() + GMP_NUMB_BITS);
            mpf_set(entry->Real(), point.Real());
            mpf_set(entry->Imag(), point.Imag());
        }

        size_t
        Bytes() const
        {
            size_t bytes = 0;
            for (const auto &point : Points)
                if (point)
                    bytes += 2 * (point->Bits() / GMP_NUMB_BITS + 2) * sizeof(mp_limb_t);
            return bytes;
        }
    };

    // A return inside 2^-d requires both component magnitudes below
    // that threshold. A leading limb supplies a necessary test with no
    // logarithm or division. It never grants permission to copy a row.
    static bool
    ReturnComponent(mpf_srcptr value)
    {
        static_assert(MinimumReturnMapDepth < GMP_NUMB_BITS);
        if (!value->_mp_size || value->_mp_exp < 0)
            return true;
        constexpr auto boundary = mp_limb_t{1} << (GMP_NUMB_BITS - MinimumReturnMapDepth);
        return value->_mp_exp == 0 && value->_mp_d[std::abs(value->_mp_size) - 1] < boundary;
    }

    // The leading occupied limb has 1..GMP_NUMB_BITS significant bits.
    // Leave uncertain exponents and subnormals to the full projection
    // gate. An exact zero needs no exponent check.
    bool
    NormalCpuCoordinate(mpf_srcptr value) const
    {
        return !value->_mp_size || (value->_mp_exp >= m_MinExponent && value->_mp_exp <= m_MaxExponent);
    }

    void
    Discover(uint64_t index, const ScopedMpirComplex &point)
    {
        if (index > 1 && (index - 1) % RefOrbitCaptureBatchSize == 0)
            m_Discovery->Capture(index - 1, point);
        if (index < MinimumReturnMapBlock || m_Limit - index < MinimumReturnMapBlock ||
            !ReturnComponent(point.Real()) || !ReturnComponent(point.Imag()))
            return;
        const auto norm = ReturnMapMagnitude(point);
        if (norm.IsZero() || !ReturnMapErrorBound::Less(norm, m_BestSeen))
            return;
        m_BestSeen = norm;
        m_RequestHistory = true;
        // If the return itself saves a full parallel CPU width, its
        // squared displacement is small enough to try training directly.
        // For smaller savings first ask the publisher for a cheap forecast.
        // Neither decision establishes that even one row is reusable.
        m_Deep = -(norm.BinaryExponent() + 1) >= RefOrbitBackendPolicy::HierarchicalParallelBits;
    }

    // Rebuild only on demand. The first interval starts at the actual
    // MPIR parameter and every other interval at a retained full-width
    // input. Replay does not advance the live state or publish new words.
    bool
    RestoreCpuPrefix(size_t count)
    {
        const auto &checkpoints = *m_Discovery;
        const size_t jobs = checkpoints.Count + 1;
        auto *workers = m_Trajectory.BorrowMapWorkers();
        const size_t lanes =
            workers ? std::min<size_t>({jobs, TrainingLanes, Platform::LogicalProcessorCount()}) : 1;

        // Reserve all slots before the workers acquire disjoint intervals.
        // The live operands stay on the owner even during cancellation.
        m_History.ReserveBatch(count, m_Full);
        std::atomic<size_t> cursor{};
        std::atomic<bool> cancelled{};
        const auto replay = [&] {
            // Both ping-pong allocations need the spare copy limb.
            const auto capacity = m_Full + GMP_NUMB_BITS;
            ScopedMpirComplex z(capacity), next(capacity), temp(m_Full);
            next.SetWorkingBits(m_Full);
            for (;;) {
                const auto job = cursor.fetch_add(1, std::memory_order_relaxed);
                if (job >= jobs || cancelled.load(std::memory_order_relaxed))
                    return;
                if (job) {
                    z.Set(*checkpoints.Points[job - 1]);
                    z.SetWorkingBits(m_Full);
                } else {
                    z.SetWorkingBits(m_Full);
                    mpf_set(z.Real(), m_Cx);
                    mpf_set(z.Imag(), m_Cy);
                }
                const auto first = job * checkpoints.Stride;
                const auto end = job + 1 == jobs ? count : first + checkpoints.Stride;
                for (auto i = first; i < end; ++i) {
                    if ((i - first) % AbortMonitor::AbortCheckInterval == 0 &&
                        AbortMonitor::GetStopCalculatingGlobal()) {
                        cancelled.store(true, std::memory_order_relaxed);
                        return;
                    }
                    m_History.StoreReserved(i, z, {});
                    if (i + 1 < end)
                        m_Trajectory.ReplayCpuProduct(z, next, temp);
                }
            }
        };
        if (lanes > 1) {
            Platform::TaskWorkers::Batch batch(
                *workers,
                lanes - 1,
                [&](size_t) {
                    MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                    replay();
                },
                nullptr);
            replay();
            batch.Wait();
        } else {
            replay();
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            m_Cancelled = true;
            return false;
        }
        m_Stats.CpuUpdates += count - jobs;
        m_Stats.HistoryCpuUpdates += count - jobs;
        m_Discovery.reset();
        return true;
    }

    bool
    FinishDiscovery(uint64_t count)
    {
        const auto begin = std::chrono::steady_clock::now();
        m_RequestHistory = false;
        if (!RestoreCpuPrefix(count))
            return false;
        // Restore the gain and every earlier record in chronological
        // order. Deferring training did not consume those shorter maps.
        for (size_t i = 0; i + 1 < count; ++i) {
            if (StopRequested(i))
                return false;
            const auto z = m_History.Upper(i);
            if (!InsideReturnMapDisk(z))
                m_NoMoreFits = true;
            if (!m_NoMoreFits && z.BinaryExponent() < -MinimumReturnMapDepth)
                m_Hints.RetainPrefix(i + 1, z);
            m_Hints.Observe(z);
        }
        Consider(count, m_History.Upper(count - 1));
        m_Stats.FitNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - begin)
                                      .count();
        return true;
    }

    RefOrbitHierarchicalSample
    ExactCpuSample(uint64_t index, const ScopedMpirComplex &point)
    {
        // The exact recovery cursor owns the already published prefix. A
        // suffix needs no more history or gain updates. During discovery
        // retain the same return opportunities as the general CPU path.
        ReturnMapErrorBound norm;
        if (!m_FullOnly && !m_Discovery) {
            norm = ReturnMapMagnitude(point);
            Record(index, point, {}, norm);
        }
        m_Trajectory.Accept(index, norm, m_Hints);
        ++m_Stats.Direct;
        m_Stats.MinimumHeadroom = std::min(m_Stats.MinimumHeadroom, 0.5);
        RefOrbitHierarchicalSample sample{
            RefOrbitHierarchicalSource::Direct, 0, point.Real(), point.Imag()};
        if (m_RequestHistory && !m_Deep) {
            sample.Next = RefOrbitHierarchicalSample::CpuAction::PreviewReturn;
        } else if ((m_FullOnly || m_Discovery) && !m_RequestHistory) {
            m_Run = m_Trajectory.BeginCpuRun();
            if (m_Run.X)
                sample.Next = RefOrbitHierarchicalSample::CpuAction::Stream;
        }
        return sample;
    }

    RefOrbitHierarchicalSample
    Ordinary(uint64_t index)
    {
        if (!m_Trajectory.Prepare(index,
                                  (m_FullOnly || m_Discovery) ? m_Full : m_Hints.NextBits(index - 1),
                                  m_Probe ? &*m_Probe : nullptr,
                                  m_H))
            return Reject(index, "recurrence stage unavailable");

        if (!m_Probe) {
            const auto *exact = m_Trajectory.ExactCpuState();
            if (m_Discovery) {
                if (!exact)
                    throw FractalSharkSeriousException("Non-exact discovery input");
                Discover(index, *exact);
            }
            if (exact && NormalCpuCoordinate(exact->Real()) && NormalCpuCoordinate(exact->Imag()))
                return ExactCpuSample(index, *exact);
        }

        if (m_Probe && m_Probe->Active()) {
            const auto expected = m_Probe->Expected();
            ReturnMapErrorBound z;
            if (m_Trajectory.Match(index, m_Format, expected, z)) {
                CaptureAnchor(index, z);
                m_Trajectory.Accept(index, z, m_Hints);
                ++m_Stats.Direct;
                ++m_Stats.PrefixFast;
                // 5/8 ULP leaves more than half a bit of headroom.
                m_Stats.MinimumHeadroom = std::min(m_Stats.MinimumHeadroom, 0.5);
                const auto source = m_Probe->Append(expected, z, m_Stats);
                Consider(index, z);
                return {RefOrbitHierarchicalSource::Repeat, *source, nullptr, nullptr};
            }
        }

        ReturnMapErrorBound xError, yError, radius, norm;
        for (;;) {
            if (!m_Trajectory.Read(index, m_H, xError, yError, radius))
                return Reject(index, "invalid recurrence capture");
            norm = ReturnMapMagnitude(m_H);
            const auto z = ReturnMapErrorBound::Add(norm, radius);
            // The map domain ends at radius four. The renderer needs
            // the ordinary samples through its later |Z+c| bailout.
            if (z.IsFinite() && CheckProjections(m_H, xError, yError)) {
                if (m_Sparse)
                    m_Sparse->CheckMargin(index, m_H, xError, yError, Words(m_H.Real(), m_H.Imag()));
                CaptureAnchor(index, z);
                m_Trajectory.Accept(index, z, m_Hints);
                if (!m_FullOnly)
                    m_Trajectory.CheckNextCpuReturn(z);
                break;
            }
            if (!z.IsFinite())
                m_Stats.FailureComponent = "invalid state";
            // Restore only the current batch. A full-width attempt cannot
            // take this branch again and never publishes its prefix twice.
            if (!m_Trajectory.CanRestore() || !m_Trajectory.Restore(index, m_H)) {
                if (index == 1)
                    m_Stats.SeedProjectionMatches = Words(m_Cx, m_Cy) == Words(m_H.Real(), m_H.Imag());
                return Reject(index, "recurrence sample not certified");
            }
            ClearProbe();
        }
        ++m_Stats.Direct;
        if (const auto source = Record(index, m_H, radius, norm))
            return {RefOrbitHierarchicalSource::Repeat, *source, nullptr, nullptr};
        return {RefOrbitHierarchicalSource::Direct, 0, m_H.Real(), m_H.Imag()};
    }

    // Before a useful return the bounded path needs only a renderer word
    // and guards. A map needs wider *state* samples. Materialize its first
    // training prefix once on the original full-width grid, without publishing a
    // second time or changing a stopping decision. A mismatch disqualifies
    // the fit. A verified prefix needs no remaining probe storage.
    bool
    PrepareHistory()
    {
        if (!m_Probe)
            return true;
        m_Trajectory.Drain();
        const auto p = m_Probe->Size();
        RefOrbitReturnMapStats scanStats;
        RefOrbitHierarchicalTrajectory scan(
            m_Cx, m_Cy, p, m_Full, m_Cap, m_Cap, m_Decision, m_Workers, scanStats);
        const RefOrbitPrecisionHints full(m_Full);
        const auto fill = [&] {
            for (size_t j = 0; j < p; ++j) {
                if (StopRequested(j) || !scan.Prepare(j + 1, m_Full, nullptr, m_H))
                    return false;
                ReturnMapErrorBound x, y, radius;
                if (!scan.Read(j + 1, m_H, x, y, radius))
                    return false;
                const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_H), radius);
                if (!InsideReturnMapDisk(z) || Words(m_H.Real(), m_H.Imag()) != m_Probe->Get(j))
                    return false;
                m_History.Append(m_H, radius, ReturnMapMagnitude(m_H));
                scan.Accept(j + 1, z, full);
            }
            return true;
        };
        const bool trained = fill();
        scan.Drain();
        if (m_Sparse) {
            m_Stats.SparseBytes = m_Sparse->Bytes();
            m_Sparse.reset();
            m_MaybeJump = false;
        }
        m_Probe.reset();
        // Every larger prefix contains this same discrepancy. A failed
        // promotion leaves the original recurrence intact. Never try to
        // index a partially populated wide history.
        if (trained)
            m_Trajectory.RetainForFits();
        else
            m_NoMoreFits = true;
        m_Stats.HistoryCpuUpdates += scanStats.CpuUpdates;
        m_Stats.HistoryGpuSamples += scanStats.GpuSamples;
        m_Stats.CpuUpdates += scanStats.CpuUpdates;
        m_Stats.GpuSamples += scanStats.GpuSamples;
        m_Stats.MaximumCaptureBits = std::max(m_Stats.MaximumCaptureBits, scanStats.MaximumCaptureBits);
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical template CPU updates=" << scanStats.CpuUpdates
            << " GPU samples=" << scanStats.GpuSamples << " complete=" << trained;
        return trained;
    }

    // A near-return makes the correction small, but the first few
    // rounding errors after it can still dominate all the subsequent
    // work. Estimate their influence backwards. For an error injected
    // after step j, the linear weight at p is the product of 2|H_i|
    // over i=j..p-1. Protect the smallest initial stretch which removes
    // GuardBits of this sensitivity. These estimates only propose k.
    // The ordinary prefix and all suffix bounds are checked separately.
    void
    ChooseProtectedPrefix(RefOrbitFitPlan &plan)
    {
        const auto p = plan.Length;
        const auto gain = plan.PrefixGain;
        // A protected prefix pays off only when another full traversal
        // is possible. Speculative fits use the unshifted argument.
        if (!m_GuardBits || plan.Speculative || p != m_History.Size() || (m_Limit - p) / 2 < p ||
            !gain.IsFinite() || gain.IsZero() || gain.BinaryExponent() < 2 * int64_t(m_GuardBits))
            return;
        auto weight = ReturnMapErrorBound::PowerOfTwo(0);
        ReturnMapErrorBound sum;
        const auto budget = ReturnMapErrorBound::ScaleByPowerOfTwo(gain, -int64_t(m_GuardBits));
        size_t k = p;
        for (; k > 1; --k) {
            if (StopRequested(k))
                return;
            sum = ReturnMapErrorBound::Add(sum, weight);
            if (!ReturnMapErrorBound::Less(sum, budget))
                break;
            const auto h = m_History.Upper(k - 2);
            weight = ReturnMapErrorBound::Multiply(weight, ReturnMapErrorBound::Twice(h));
        }
        if (k <= 1 || p - k < MinimumReturnMapBlock)
            return;

        if (m_Workers && m_Decision.Backend != RefOrbitBackend::HierarchicalCpuST &&
            (p - k) / RowsPerWorker >= RefOrbitFitPlan::MaxTerms)
            m_Hints.WidenForReuse(plan);
        // Bound the entire shifted input domain, starting with D_1=u^2.
        // A particular traversal below must fit in this domain including
        // its own arithmetic and both state uncertainties.
        auto delta = ReturnMapErrorBound::Add(ReturnMapErrorBound::Square(plan.Domain), m_Noise);
        for (size_t j = 1; j < k; ++j) {
            if (StopRequested(j))
                return;
            const auto linear = ReturnMapErrorBound::Twice(m_History.Upper(j - 1));
            delta = ReturnMapErrorBound::Add(
                ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Add(linear, delta), delta), m_Noise);
            if (!InsideReturnMapDisk(delta))
                return;
        }
        plan.Shift = k;
        plan.ShiftDomain = delta;
    }

    void
    ReportContinuation(uint64_t index, const char *reason, uint32_t bits)
    {
        ++m_Stats.OrdinaryContinuations;
        const auto route = m_Trajectory.Route(bits, false);
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical continuing with ordinary " << m_Trajectory.EngineName(route, bits)
            << " at Z" << index << " (" << reason << "), bits=" << bits << " retained=" << index - 1
            << " replayed=" << m_Stats.Replayed;
    }

    // Compute Z_(s+1)..Z_(s+k) on the original grid before committing
    // any part of a shifted skip. The running trajectory is a live
    // rollback point. A failed polynomial just keeps that cursor.
    RefOrbitHierarchicalSample
    ProtectedSample(uint64_t index)
    {
        const auto &plan = m_Map->Plan();
        if (m_Offset && !m_Trajectory.Prepare(index, m_Full, nullptr, m_H))
            return Reject(index, "protected recurrence unavailable");
        ReturnMapErrorBound x, y, radius;
        if (!m_Trajectory.Read(index, m_H, x, y, radius) || !CheckProjections(m_H, x, y))
            return Reject(index, "protected sample not certified");
        const auto norm = ReturnMapMagnitude(m_H);
        const auto z = ReturnMapErrorBound::Add(norm, radius);
        m_Trajectory.Accept(index, z, m_Hints);
        m_History.Append(m_H, radius, norm);
        m_Hints.Observe(z);
        ++m_Stats.Direct;
        ++m_Stats.ProtectedSteps;
        if (++m_Offset == plan.Shift) {
            // The suffix polynomial starts at H_k with coefficient 1.
            // Feed it the measured delta, never the predicted prefix gain.
            const auto baseRadius = m_History.Load(plan.Shift - 1, m_Temp);
            m_Delta.SetWorkingBits(WorkBits());
            const auto difference = ReturnMapArithmetic::Subtract(m_Delta, m_H, m_Temp);
            const auto inputRadius =
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Add(radius, baseRadius), difference);
            ReturnMapErrorBound outputRadius;
            m_Output.SetWorkingBits(WorkBits());
            if (m_Map->Step(m_Base, m_BaseError, m_Delta, inputRadius, m_Output, outputRadius, {}) &&
                Accept(m_Output, outputRadius)) {
                m_Return.Set(m_Output);
                m_ReturnError = outputRadius;
                m_Trajectory.RememberBeforeSkip(index);
                m_Trajectory.Stop();
                m_Phase = Phase::Blocks;
            } else {
                ClearProbe();
                ReportContinuation(index + 1, "shifted endpoint declined", m_Hints.NextBits(index));
                m_Phase = Phase::Ordinary;
                m_Offset = 0;
            }
        }
        return {RefOrbitHierarchicalSource::Direct, 0, m_H.Real(), m_H.Imag()};
    }

    // Each row includes several high-precision products. A few
    // hundred rows already amortize submitting a batch to parked workers.
    static constexpr size_t RowsPerWorker = 512;

    bool
    Train(RefOrbitFitPlan plan)
    {
        // A shorter fit reads only its original prefix and the latest
        // state. It need not expand intervening blocks into individual
        // rows. A longer fit can visit those rows and needs the full tape.
        if ((plan.Length > m_History.Size() && !MaterializeBlocks()) || !PrepareHistory()) {
            m_Stats.Reason = "training prefix unavailable or changed words";
            return false;
        }
        const auto start = TrainingLength();
        const auto &tip = TrainingTip();
        const auto p = plan.Length;
        // Linear maps and shorter maps start from the return itself.
        // Only a new full passage can protect its own initial rows.
        if (p == start && plan.Terms > 1)
            ChooseProtectedPrefix(plan);
        if (m_Cancelled)
            return false;
        // Bound resident coefficient scratch independently of orbit
        // length. Manual ST remains single-threaded.
        const auto suffix =
            RefOrbitPolynomialChain::ClaimPrefix(m_Map.get(), p, tip.Upper(tip.Size() - 1));
        const auto target = suffix.empty() ? p : suffix.front().First + 1;
        constexpr size_t maximumWorkers = 16;
        auto *workers = m_Trajectory.BorrowMapWorkers();
        const size_t threads =
            workers && !DeferTraining()
                ? std::clamp<size_t>(
                      (target - plan.Shift) / RowsPerWorker,
                      1,
                      std::clamp<size_t>(Platform::LogicalProcessorCount(), 1, maximumWorkers))
                : 1;
        const auto makeChain = [&]() {
            return std::make_unique<RefOrbitPolynomialChain>(
                plan, m_Noise, WorkBits(), threads, m_History, target, m_Hints.SharedPrefix(plan));
        };
        auto map = makeChain();
        const auto saved = m_Stats;
        const auto beforeFit = m_FitWork;
        std::unique_ptr<RefOrbitLinearSeries> series;
        if (map->PieceCount() == 1 && !plan.Shift &&
            m_Decision.Backend != RefOrbitBackend::HierarchicalCpuST && plan.Terms > 1 &&
            p >= RefOrbitCaptureBatchSize && plan.Bits.front() >= RefOrbitFitCeiling / 4)
            series = std::make_unique<RefOrbitLinearSeries>(
                m_History, target, plan.Bits.front() + GMP_NUMB_BITS, WorkBits());
        // Only a GPU-enabled decision permits offload. Manual CPU
        // comparisons never start CUDA. A conservative preflight can
        // miss cancellation. In that case use the actual CPU coefficients
        // and their tighter magnitudes, without advancing the recurrence.
        const auto fit = [&]<bool Device>() {
            return map->Train<Device>(
                m_History, m_Format, WorkBits(), series.get(), workers, m_Stats, m_FitWork, m_Cancelled);
        };
        bool ready = false;
        if (m_Decision.Gpu && map->CanFitOnDevice()) {
            ready = fit.template operator()<true>();
            if (!ready && !m_Cancelled) {
                m_Stats = saved;
                map = makeChain();
            }
        }
        if (!ready && (m_Cancelled || !fit.template operator()<false>())) {
            // A failed fit changes neither the live recurrence nor its
            // error. Partially trained coefficients cannot be published.
            m_Stats = saved;
            if (!m_Stats.Block)
                m_Stats.Reason = "interior not certified";
            return false;
        }
        m_Stats.Parallel |= map->Threads() > 1 || series != nullptr;
        if (series)
            m_Stats.MaxFitThreads = std::max(m_Stats.MaxFitThreads, 2u);
        // For a shorter map, H_p is the constant term, but the incoming
        // state is H_start. Verify the *first* endpoint while the old
        // recurrence is still intact. A rejected trial changes
        // neither its cursor nor the last exact checkpoint.
        if (p < start) {
            ScopedMpirComplex base(WorkBits()), endpoint(WorkBits());
            const auto baseError = m_History.Load(p - 1, base);
            const auto seedError = tip.Load(tip.Size() - 1, m_H);
            ReturnMapErrorBound radius;
            if (!map->Step(base, baseError, m_H, seedError, endpoint, radius, suffix) ||
                !Accept(endpoint, radius)) {
                m_Stats = saved;
                return false;
            }
            map->Adopt(suffix);
            m_FitWork.SharedRows += p - target;
            m_Base.Set(base);
            m_BaseError = baseError;
            m_Return.Set(endpoint);
            m_ReturnError = radius;
            m_PreparedEndpoint = true;
            ++m_Stats.ShorterFits;
        } else {
            m_BaseError = m_History.Load(p - 1, m_Base);
            m_Return.Set(m_Base);
            m_ReturnError = m_BaseError;
        }
        m_LevelStart = start;
        m_Map = std::move(map);
        if (m_Phase == Phase::Ordinary)
            m_Trajectory.RememberBeforeSkip(start);
        m_Trajectory.Stop();
        RecordMap(beforeFit);
        m_Offset = m_LevelEndpoints = 0;
        m_Phase = Phase::Blocks;
        return true;
    }

    void
    FinishLevel(RefOrbitPolynomialLevelStats &level) const
    {
        // Read the counters already maintained by the numerical path. The
        // final block can stop before its endpoint, and a protected prefix
        // can return to ordinary arithmetic without skipping anything.
        level.Applications = m_LevelEndpoints;
        level.Skipped =
            m_Stats.Repeated - m_Stats.InterpolationRows - m_LevelFirstInterior + m_LevelEndpoints;
        level.ProtectedSteps = m_Stats.ProtectedSteps - m_LevelFirstProtected;
    }

    void
    RecordMap(const RefOrbitFitWork &beforeFit)
    {
        const auto &plan = m_Map->Plan();
        const auto p = plan.Length;
        const auto start = m_LevelStart;
        m_Stats.MaxFitThreads = std::max(m_Stats.MaxFitThreads, static_cast<uint32_t>(m_Map->Threads()));
        m_Stats.Block = p;
        m_Stats.Reason = "none";
        m_Stats.FitBits = plan.Bits.front();
        m_Stats.Terms = static_cast<uint32_t>(plan.Terms);
        ++m_Stats.Levels;
        if (!m_PolynomialLevels.empty())
            FinishLevel(m_PolynomialLevels.back());
        m_LevelFirstInterior = m_Stats.Repeated - m_Stats.InterpolationRows;
        m_LevelFirstProtected = m_Stats.ProtectedSteps;

        // Failed proposals contribute to the global cost but must not
        // become levels or be charged to a later fit.
        auto &level = m_PolynomialLevels.emplace_back();
        level.Start = start;
        level.Length = p;
        level.ProtectedPrefix = plan.Shift;
        level.Pieces = static_cast<uint32_t>(m_Map->PieceCount());
        level.Threads = static_cast<uint32_t>(m_Map->Threads());
        level.Log2Domain = plan.Domain.BinaryExponent();
        level.CoefficientBits = plan.Bits;
        level.Terms = m_Stats.Terms;
        level.Training = {m_FitWork.Rows - beforeFit.Rows,
                          m_FitWork.ScalarProducts - beforeFit.ScalarProducts,
                          m_FitWork.DeviceRows - beforeFit.DeviceRows,
                          m_FitWork.DevicePieces - beforeFit.DevicePieces,
                          m_FitWork.SharedRows - beforeFit.SharedRows};

        // Keep console progress to one line per accepted level.
        auto log = Log::LogLine(__FILE__, __LINE__);
        log << "Hierarchical return map level=" << m_Stats.Levels << " block=" << p << " start=" << start
            << " pieces=" << m_Map->PieceCount() << " threads=" << m_Map->Threads()
            << " protected=" << plan.Shift << " log2_domain=" << plan.Domain.BinaryExponent()
            << " coefficient_bits=" << plan.Bits.front();
        for (size_t k = 1; k < plan.Terms; ++k)
            log << "," << plan.Bits[k];
    }

    bool
    PrepareBlock(uint64_t remaining)
    {
        ReturnMapErrorBound radius;
        m_Output.SetWorkingBits(WorkBits());
        // A partial final block still crosses piece boundaries. Check
        // every input disk before reusing any word, even if the stopping
        // driver will never need the last endpoint.
        if (!m_Map->Step(m_Base, m_BaseError, m_Return, m_ReturnError, m_Output, radius, {}))
            return false;
        if (remaining < m_Stats.Block)
            return true;
        if (!Accept(m_Output, radius)) {
            ClearProbe();
            return false;
        }
        m_Return.Set(m_Output);
        m_ReturnError = radius;
        return true;
    }

    // A run has K copies of the same interior, each followed by its
    // own endpoint. Ordinary continuation appends to States after those
    // K endpoints. Store the enlarged interior radii once, independent
    // of future variation writes. The original MPIR centers never change.
    struct CompletedRun {
        ReturnMapHistory States;
        ReturnMapScratchRows<ReturnMapErrorBound> Radii;
        size_t Blocks{};

        size_t
        Size() const
        {
            return Blocks * Radii.Size() + States.Size();
        }
    };

    size_t
    TrainingLength() const
    {
        auto size = m_History.Size();
        for (const auto &run : m_CompletedRuns)
            size += run->Size();
        return size;
    }

    ReturnMapHistory &
    TrainingTip()
    {
        return m_CompletedRuns.empty() ? m_History : m_CompletedRuns.back()->States;
    }

    // The coefficients of the forecast transformation are independent
    // of the arriving gain. Read the interior only once per run, then
    // apply that transformation and observe each endpoint in order.
    bool
    SummarizeBlocks()
    {
        auto &run = *m_Deferred;
        auto summary = RefOrbitPrecisionHints::RunSummary();
        for (size_t j = 0; j + 1 < m_Stats.Block; ++j) {
            if (StopRequested(j))
                return false;
            summary.Observe(m_History.SaveRepeatedRadius(j, run.Radii));
        }
        run.Blocks = run.States.Size();
        for (size_t i = 0; i < run.Blocks; ++i) {
            if (StopRequested(i))
                return false;
            m_Hints.AppendSummary(summary);
            const auto z = run.States.Upper(i);
            if (m_ConsiderDeferred && i + 1 == run.Blocks)
                Consider(TrainingLength() + run.Size(), z);
            else
                m_Hints.Observe(z);
        }
        m_CompletedRuns.push_back(std::move(m_Deferred));
        m_ConsiderDeferred = false;
        return true;
    }

    bool
    MaterializeBlocks()
    {
        if (m_CompletedRuns.empty())
            return true;
        ScopedMpirComplex state(WorkBits());
        for (const auto &run : m_CompletedRuns) {
            for (size_t i = 0; i < run->States.Size(); ++i) {
                if (i < run->Blocks) {
                    for (size_t j = 0; j < run->Radii.Size(); ++j) {
                        if (StopRequested(m_History.Size()))
                            return false;
                        m_History.RestoreRepeatedRow(j, run->Radii.Get(j));
                    }
                }
                if (StopRequested(i))
                    return false;
                const auto radius = run->States.Load(i, state);
                m_History.Append(state, radius, ReturnMapMagnitude(state));
            }
        }
        m_CompletedRuns.clear();
        return true;
    }

    // CPU runs can defer expansion until the next fit. The sparse GPU
    // path still consumes the original row-by-row precision hints.
    bool
    ExpandDeferredBlocks()
    {
        if (!m_Deferred)
            return true;
        if (!m_Stats.GpuTarget)
            return SummarizeBlocks();
        ScopedMpirComplex endpoint(WorkBits());
        const auto count = m_Deferred->States.Size();
        for (size_t block = 0; block < count; ++block) {
            for (size_t j = 0; j + 1 < m_Stats.Block; ++j) {
                if (StopRequested(m_History.Size()))
                    return false;
                // Repeat adds the stored variation to the original radius.
                // A later, longer fit must not see the smaller source disk.
                m_Hints.Observe(m_History.Repeat(j));
            }
            const auto radius = m_Deferred->States.Load(block, endpoint);
            const auto norm = ReturnMapMagnitude(endpoint);
            m_History.Append(endpoint, radius, norm);
            const auto z = ReturnMapErrorBound::Add(norm, radius);
            if (m_ConsiderDeferred && block + 1 == count)
                Consider(m_History.Size(), z);
            else
                m_Hints.Observe(z);
        }
        m_ConsiderDeferred = false;
        m_Deferred.reset();
        return true;
    }

    RefOrbitHierarchicalSample
    EmitBlock(uint64_t index)
    {
        const bool deferred = !m_Map->Plan().Shift;
        if (++m_Offset == m_Stats.Block) {
            ++m_Stats.Endpoints;
            ++m_LevelEndpoints;
            m_Offset = 0;
            const auto norm = ReturnMapMagnitude(m_Return);
            const auto z = ReturnMapErrorBound::Add(norm, m_ReturnError);
            const bool inside = ReturnMapErrorBound::Less(z, m_Map->Plan().Domain);
            if (deferred) {
                if (!m_Deferred)
                    m_Deferred = std::make_unique<CompletedRun>();
                m_Deferred->States.Append(m_Return, m_ReturnError, norm);
                m_ConsiderDeferred = !inside;
            } else {
                // Protected prefixes read the hints on their next ordinary
                // step, so maintain that history eagerly.
                m_History.Append(m_Return, m_ReturnError, norm);
                if (inside)
                    m_Hints.Observe(z);
                else
                    Consider(m_History.Size(), z);
            }
            return {RefOrbitHierarchicalSource::Endpoint, 0, m_Return.Real(), m_Return.Imag()};
        }
        ++m_Stats.Repeated;
        if (!deferred)
            m_Hints.Observe(m_History.Repeat(m_Offset - 1));
        const auto following =
            deferred ? std::min<uint64_t>(m_Stats.Block - m_Offset - 1, m_Limit - index) : 0;
        return {RefOrbitHierarchicalSource::Repeat, m_Offset - 1, nullptr, nullptr, following};
    }

    uint64_t m_Limit;
    RefOrbitSampleFormat m_Format;
    mpf_srcptr m_Cx, m_Cy;
    uint32_t m_Full, m_Cap;
    ReturnMapErrorBound m_Noise;
    RefOrbitSampleEnvelope m_Gate;
    RefOrbitPrecisionHints m_Hints;
    RefOrbitFitWork m_FitWork;
    // Keep the history out of speculative copies of m_Stats during training.
    std::vector<RefOrbitPolynomialLevelStats> m_PolynomialLevels;
    std::vector<RefOrbitInterpolationLengthStats> m_InterpolationLengths;
    uint64_t m_LevelFirstInterior{}, m_LevelFirstProtected{};
    RefOrbitReturnMapStats m_Stats;
    RefOrbitDecision m_Decision;
    Platform::TaskWorkers *m_Workers;
    const RefOrbitProgressSink *m_Progress;
    uint32_t m_GuardBits{};
    bool m_NoMoreFits{}, m_FullOnly{};
    std::optional<CpuBoundaries> m_Discovery;
    bool m_RequestHistory{}, m_Deep{};
    RefOrbitHierarchicalTrajectory::CpuRun m_Run;
    bool m_Ready{}; // First unpublished operand was already computed by StreamCpuRange.
    int64_t m_MinExponent{RefOrbitSampleEnvelope::MinimumHdrExponent / GMP_NUMB_BITS + 1};
    int64_t m_MaxExponent{std::numeric_limits<int32_t>::max() / GMP_NUMB_BITS - 1};
    ReturnMapErrorBound m_BestSeen = ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth);
    RefOrbitHierarchicalTrajectory m_Trajectory;
    std::optional<RefOrbitProjectionPrefix> m_Probe;
    std::optional<RefOrbitSparseReturns> m_Sparse;
    size_t m_JumpLength{}, m_JumpOffset{};
    bool m_MaybeJump{}, m_ResumeJump{};
    ReturnMapHistory m_History;
    // One active run, then at most one additional saved run per
    // shorter length scale. A new full passage consumes the entire list.
    std::unique_ptr<CompletedRun> m_Deferred;
    std::vector<std::unique_ptr<CompletedRun>> m_CompletedRuns;
    bool m_ConsiderDeferred{};
    ScopedMpirComplex m_H, m_Base, m_Return, m_Output, m_Temp, m_Delta;
    ReturnMapErrorBound m_BaseError, m_ReturnError;
    std::unique_ptr<RefOrbitPolynomialChain> m_Map;
    std::optional<RefOrbitFitPlan> m_Pending;
    size_t m_Offset{}, m_LevelStart{};
    bool m_PreparedEndpoint{};
    uint64_t m_LevelEndpoints{};
    Phase m_Phase{Phase::Ordinary};
    bool m_Cancelled{};
};

RefOrbitHierarchicalGenerator::RefOrbitHierarchicalGenerator(mpf_srcptr cx,
                                                             mpf_srcptr cy,
                                                             uint64_t limit,
                                                             RefOrbitSampleFormat format,
                                                             const RefOrbitDecision &decision,
                                                             Platform::TaskWorkers *workers,
                                                             const RefOrbitProgressSink *progress)
    : m_State(std::make_unique<State>(cx, cy, limit, format, decision, workers, progress))
{
}

RefOrbitHierarchicalGenerator::~RefOrbitHierarchicalGenerator() = default;

RefOrbitHierarchicalSample
RefOrbitHierarchicalGenerator::NextRefOrbitSample(uint64_t index)
{
    return m_State->Next(index);
}

void
RefOrbitHierarchicalGenerator::ConsumeRefOrbitRepeats(size_t count)
{
    m_State->ConsumeRepeats(count);
}

void
RefOrbitHierarchicalGenerator::DeferCpuFit()
{
    m_State->DeferCpuFit();
}

bool
RefOrbitHierarchicalGenerator::StreamCpuRange(uint64_t first, PublishSample publish, void *context)
{
    return m_State->StreamCpu(first, publish, context);
}

std::pair<RefOrbitBackend, uint32_t>
RefOrbitHierarchicalGenerator::CurrentProgress() const
{
    return m_State->CurrentProgress();
}

RefOrbitReturnMapStats
RefOrbitHierarchicalGenerator::FinishRefOrbit() const
{
    return m_State->Finish();
}

} // namespace FractalShark
