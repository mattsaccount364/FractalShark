#include "stdafx.h"
#include "HybridReturnMap.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "HybridInterpolation.h"
#include "HybridTrajectory.h"
#include "OrbitStorageWords.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace FractalShark::ReturnMap {

// One state per attempt. The caller owns parameters and publication, including
// the decision to abandon this entire attempt for an ordinary GPU reference.
// The proposed precision, polynomial degree and product route are never used
// as evidence that a projected sample is safe.
template <Accuracy Policy> class HybridEngine<Policy>::State {
public:
    State(mpf_srcptr cx,
          mpf_srcptr cy,
          uint64_t limit,
          RefOrbitSampleFormat format,
          const RefOrbitGpuPlan &gpu)
        : m_Limit(limit), m_Format(format), m_Cx(cx), m_Cy(cy),
          m_Full(static_cast<uint32_t>(mpf_get_prec(cx))), m_Cap(std::min(m_Full, FitCeiling)),
          m_Noise(StepNoise(m_Full)), m_Gate(MakeGate(m_Full, cx, cy)), m_Hints(m_Full), m_Gpu(gpu),
          m_Trajectory(
              cx, cy, limit, m_Full, m_Cap, DeferTraining() ? ProbeWindow() : m_Cap, gpu, m_Stats),
          m_Math(WorkBits()), m_H(WorkBits()), m_Base(WorkBits()), m_Return(WorkBits()),
          m_Output(WorkBits()), m_TwoH(WorkBits()), m_Temp(WorkBits()), m_Delta(WorkBits()),
          m_NextDelta(WorkBits())
    {
        m_Stats.Adaptive = Adaptive;
        if (DeferTraining()) {
            m_Probe.emplace();
            // At least a prefix, a second traversal and a target are
            // needed. The ordinary CPU polynomial remains first choice.
            if (limit >= 3 * SparseReturns::MinimumLength)
                m_Sparse.emplace(m_Full, gpu.StorageLimbs * GpuLimbBits, format, m_Stats);
        }
        if (!Trajectory<Adaptive>::Supported(cx, cy, gpu)) {
            m_Stats.Reason = "capture unavailable or unsupported seed";
            m_Stats.FailureIndex = 1;
        }
    }

    RefOrbitReturnMapStats
    Finish()
    {
        m_Trajectory.Drain();
        auto stats = m_Stats;
        if (m_Sparse)
            stats.SparseBytes = m_Sparse->Bytes();
        stats.ScratchBytes = m_History.Bytes() + (m_Probe ? m_Probe->Bytes() : 0) + stats.SparseBytes;
        return stats;
    }

    Reference::Sample
    Next(uint64_t index)
    {
        if (m_Stats.FailureIndex)
            return {Reference::Source::Restart, 0, nullptr, nullptr};
        if (m_Cancelled)
            return CancelledSample();
        if (m_Pending) {
            // A period may stop on the candidate. Fit only if the caller
            // needs the next sample, before modifying the previous cursor.
            const auto plan = *m_Pending;
            m_Pending.reset();
            if (!Train(plan) && m_Cancelled)
                return CancelledSample();
        }
        if constexpr (Adaptive) {
            if (m_MaybeJump) {
                m_MaybeJump = false;
                m_JumpLength = m_Sparse->Prepare(
                    index - 1, m_Limit - index + 1, *m_Probe, m_Hints.Gain(), m_Cancelled);
                if (m_Cancelled)
                    return CancelledSample();
                if (m_JumpLength) {
                    // Only now discard the old cursor. A rejected trial
                    // has not even waited for the speculative GPU batch.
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
        }
        if (m_Phase == Phase::Blocks) {
            if (m_Offset != 0 || std::exchange(m_PreparedEndpoint, false) ||
                PrepareBlock(m_Limit - index + 1))
                return EmitBlock();

            // If the next ordinary step still needs GPU precision, avoid a
            // long MPIR perturbation at that width. The completed endpoint
            // is a checkpoint, even when it was produced by a smaller map.
            const auto bits = m_Hints.NextBits(index - 1);
            if (RouteForBits(bits, false) != ProductRoute::Cpu &&
                RouteForBits(m_Map->Plan().Bits.front(), true) != ProductRoute::Cpu) {
                if (!m_Trajectory.Resume(index - 1, m_Return, m_ReturnError, bits))
                    return Reject(index, "cannot resume GPU recurrence");
                m_Phase = Phase::Ordinary;
            } else {
                BeginTail();
            }
        }
        if (m_Phase == Phase::Tail) {
            if (AdvanceTail(TailUse::Publish) || RetryTail(index)) {
                ++m_Stats.Tail;
                ++m_LevelTail;
                Record(index, m_Output, m_OutputRadius);
                return {Reference::Source::Direct, 0, m_Output.X, m_Output.Y};
            }
            if (m_Cancelled)
                return CancelledSample();
            return Reject(index, "tail not certified");
        }
        return Ordinary(index);
    }

private:
    enum class Phase { Ordinary, Blocks, Tail };
    enum class TailUse { Publish, Rebuild };

    bool
    DeferTraining() const
    {
        return Adaptive && m_Full >= FitCeiling;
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
        return WholeLimbs(std::max<uint32_t>(OrbitPublication::Precision + 1, proposal));
    }

    uint32_t
    WorkBits() const
    {
        return m_Cap + GMP_NUMB_BITS;
    }

    static Reference::Sample
    CancelledSample()
    {
        return {Reference::Source::Cancelled, 0, nullptr, nullptr};
    }

    Reference::Sample
    Reject(uint64_t index, const char *reason)
    {
        m_Stats.FailureIndex = index;
        m_Stats.Reason = reason;
        return {Reference::Source::Restart, 0, nullptr, nullptr};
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

    // Only the exact policy needs the full-width MPIR gap workspace.
    static auto
    MakeGate(uint32_t bits, mpf_srcptr cx, mpf_srcptr cy)
    {
        if constexpr (Adaptive)
            return SampleEnvelope{};
        else
            return RefOrbitPrecisionSchedule{bits, cx, cy};
    }

    // The state error bounds both coordinates. Capture truncation, however,
    // is relative to each independently normalized mantissa. A shared clip
    // can swamp the smaller component of a perfectly certifiable point.
    bool
    CheckProjections(const Pair &point, RefOrbitErrorBound xError, RefOrbitErrorBound yError)
    {
        if constexpr (Adaptive) {
            const bool x = m_Gate.Accept(point.X, m_Format, xError, m_Stats);
            if (x && m_Gate.Accept(point.Y, m_Format, yError, m_Stats))
                return true;
            m_Stats.FailureComponent = x ? "imaginary" : "real";
            return false;
        } else {
            if (m_Gate.CertifyCoordinate(point.X, m_Format, xError, m_Stats.MinimumHeadroom) &&
                m_Gate.CertifyCoordinate(point.Y, m_Format, yError, m_Stats.MinimumHeadroom))
                return true;

            // Detail is off the fast path. Compare logs only for reporting,
            // never for certification. A successful retry clears the probe.
            const auto failure = m_Gate.DescribeProjection(point.X, point.Y, m_Format, xError, yError);
            m_Stats.FailureComponent = failure.Component;
            m_Stats.FailureBoundary = failure.Boundary;
            m_Stats.FailureErrorLog2 = failure.ComparisonErrorBoundLog2;
            m_Stats.FailureGapLog2 = failure.GapLowerBoundLog2;
            return false;
        }
    }

    // Comparing Z1 with c is a seed diagnostic. During adaptive promotion
    // compare the published words only, since these also control stopping.
    struct ProjectionWords {
        OrbitStorage::Blocks::Sample Control, Published;
        bool operator==(const ProjectionWords &) const = default;
    };

    ProjectionWords
    Words(mpf_srcptr x, mpf_srcptr y) const
    {
        const auto project = [x, y]<class T>() -> ProjectionWords {
            const auto a = ProjectOrbitSample<T>(x);
            const auto b = ProjectOrbitSample<T>(y);
            const auto word = OrbitStorage::Blocks::Sample::Capture(a.Published, b.Published);
            if constexpr (Adaptive)
                return {word, word};
            else
                return {OrbitStorage::Blocks::Sample::Capture(a.Control, b.Control), word};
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
    Accept(const Pair &center, RefOrbitErrorBound radius)
    {
        return Inside(Sum(center.Norm(), radius)) && CheckProjections(center, radius, radius);
    }

    // Keep the prediction one observation behind the current sample.
    // The first nonlinear term of the new return belongs to the *next*
    // prefix, even when this word came from a shorter repeated run.
    void
    Consider(uint64_t index, RefOrbitErrorBound z)
    {
        if (!m_NoMoreFits)
            m_Pending = m_Hints.Candidate<Adaptive>(index, m_Limit - index, z, !m_Probe);
        m_Hints.Observe(z);
    }

    // After promotion there is a wide row at every logical index. Before
    // promotion only the projected words are needed, even for a nested run.
    std::optional<size_t>
    Record(uint64_t index, const Pair &point, RefOrbitErrorBound radius)
    {
        const auto norm = point.Norm();
        const auto z = Sum(norm, radius);
        std::optional<size_t> source;
        if constexpr (Adaptive) {
            if (m_Probe)
                source = m_Probe->Append(Words(point.X, point.Y).Published, z, m_Stats);
            else if (!m_NoMoreFits)
                m_History.Append(point, radius, norm);
        } else {
            m_History.Append(point, radius, norm);
        }
        Consider(index, z);
        return source;
    }

    Reference::Sample
    EmitJump(uint64_t index)
    {
        if (++m_JumpOffset < m_JumpLength) {
            const auto offset = m_JumpOffset - 1;
            const auto word = m_Probe->Get(offset);
            const auto z = m_Sparse->InteriorUpper(word);
            m_Probe->AppendJump(word, z, m_Stats);
            m_Hints.Observe(z);
            ++m_Stats.Repeated;
            ++m_Stats.InterpolationRows;
            return {Reference::Source::Repeat, offset, nullptr, nullptr};
        }
        const auto &point = m_Sparse->Endpoint();
        const auto error = m_Sparse->EndpointError();
        const auto z = Sum(point.Norm(), error);
        m_Probe->AppendJump(Words(point.X, point.Y).Published, z, m_Stats);
        m_Hints.Observe(z);
        ++m_Stats.Endpoints;
        ++m_Stats.InterpolationBlocks;
        m_Stats.LongestJump = std::max<uint64_t>(m_Stats.LongestJump, m_JumpLength);
        m_JumpLength = 0;
        m_Sparse->Record(index, point, error, std::nullopt);
        m_ResumeJump = m_MaybeJump = true;
        return {Reference::Source::Endpoint, 0, point.X, point.Y};
    }

    void
    CaptureAnchor(uint64_t index, RefOrbitErrorBound z)
    {
        if constexpr (Adaptive) {
            if (!m_Sparse || index < SparseReturns::MinimumLength ||
                !RefOrbitErrorBound::Less(z, RefOrbitErrorBound::PowerOfTwo(-MinimumDepth)))
                return;
            auto &point = m_Sparse->Anchor();
            RefOrbitErrorBound radius;
            if (m_Trajectory.ReadAnchor(index, point, radius)) {
                m_Sparse->Record(
                    index, point, radius, m_NoMoreFits ? std::nullopt : m_Hints.RecordScale(z));
                m_MaybeJump = true;
            }
        }
    }

    Reference::Sample
    Ordinary(uint64_t index)
    {
        if (!m_Trajectory.Prepare(
                index, m_Hints.NextBits(index - 1), m_Probe ? &*m_Probe : nullptr, m_H))
            return Reject(index, "recurrence stage unavailable");

        if constexpr (Adaptive) {
            if (m_Probe && m_Probe->Active()) {
                const auto expected = m_Probe->Expected();
                RefOrbitErrorBound z;
                if (m_Trajectory.Match(index, m_Format, expected, z)) {
                    CaptureAnchor(index, z);
                    m_Trajectory.Accept(index, z, m_Hints);
                    ++m_Stats.Direct;
                    ++m_Stats.PrefixFast;
                    // 5/8 ULP leaves more than half a bit of headroom.
                    m_Stats.MinimumHeadroom = std::min(m_Stats.MinimumHeadroom, 0.5);
                    const auto source = m_Probe->Append(expected, z, m_Stats);
                    Consider(index, z);
                    return {Reference::Source::Repeat, *source, nullptr, nullptr};
                }
            }
        }

        RefOrbitErrorBound xError, yError, radius;
        for (;;) {
            if (!m_Trajectory.Read(index, m_H, xError, yError, radius))
                return Reject(index, "invalid recurrence capture");
            const auto z = Sum(m_H.Norm(), radius);
            if (Inside(z) && CheckProjections(m_H, xError, yError)) {
                if constexpr (Adaptive) {
                    if (m_Sparse && !m_NoMoreFits)
                        m_Sparse->CheckMargin(index, m_H, xError, yError, Words(m_H.X, m_H.Y).Published);
                    CaptureAnchor(index, z);
                }
                m_Trajectory.Accept(index, z, m_Hints);
                break;
            }
            if (!Inside(z))
                m_Stats.FailureComponent = "state domain";
            // Restore only the current batch. A full-width attempt cannot
            // take this branch again and never publishes its prefix twice.
            if (!m_Trajectory.CanRestore() || !m_Trajectory.Restore(index, m_H)) {
                if (index == 1)
                    m_Stats.SeedProjectionMatches = Words(m_Cx, m_Cy) == Words(m_H.X, m_H.Y);
                return Reject(index, "recurrence sample not certified");
            }
            ClearProbe();
        }
        ++m_Stats.Direct;
        if (const auto source = Record(index, m_H, radius))
            return {Reference::Source::Repeat, *source, nullptr, nullptr};
        return {Reference::Source::Record, static_cast<size_t>(index - 1), m_H.X, m_H.Y};
    }

    // Before a useful return the bounded path needs only a renderer word
    // and guards. A map needs wider *state* samples. Materialize its first
    // training prefix once on the original GPU grid, without publishing a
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
        Trajectory<true> scan(m_Cx, m_Cy, p, m_Full, m_Cap, m_Cap, m_Gpu, scanStats);
        const PrecisionHints full(m_Full);
        const auto fill = [&] {
            for (size_t j = 0; j < p; ++j) {
                if (StopRequested(j) || !scan.Prepare(j + 1, m_Full, nullptr, m_H))
                    return false;
                RefOrbitErrorBound x, y, radius;
                if (!scan.Read(j + 1, m_H, x, y, radius))
                    return false;
                const auto z = Sum(m_H.Norm(), radius);
                if (!Inside(z) || Words(m_H.X, m_H.Y).Published != m_Probe->Get(j))
                    return false;
                m_History.Append(m_H, radius, m_H.Norm());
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
        m_Stats.GpuSamples += scanStats.GpuSamples;
        m_Stats.MaximumCaptureBits = std::max(m_Stats.MaximumCaptureBits, scanStats.MaximumCaptureBits);
        Log::LogLine(__FILE__, __LINE__)
            << "Adaptive template samples=" << scanStats.GpuSamples << " complete=" << trained;
        return trained;
    }

    bool
    Train(const FitPlan &plan)
    {
        if constexpr (Adaptive) {
            if (!PrepareHistory()) {
                m_Stats.Reason = "training prefix unavailable or changed words";
                return false;
            }
        }
        const auto start = m_History.Size();
        const auto p = plan.Length;
        auto map = std::make_unique<ReturnPolynomial>(plan, m_Noise);
        const auto saved = m_Stats;
        std::unique_ptr<LinearSeries> series;
        if (plan.Terms > 1 && p >= BatchSize && plan.Bits.front() >= FitCeiling / 4) {
            series = std::make_unique<LinearSeries>(
                m_History, p, plan.Bits.front() + GMP_NUMB_BITS, WorkBits());
            m_Stats.Parallel = true;
        }
        for (size_t j = 0; j + 1 < p; ++j) {
            if (StopRequested(j))
                return false;
            const auto epsilon = m_History.Load(j, m_H);
            const auto variation = map->Variation();
            if (!Accept(m_H, Sum(epsilon, variation)) ||
                !map->Advance(m_H, epsilon, series ? &series->At(j) : nullptr)) {
                // A failed fit is only a prediction miss. No candidate
                // projection or partially trained map becomes visible.
                m_Stats = saved;
                if (!m_Stats.Block)
                    m_Stats.Reason = "interior not certified";
                return false;
            }
            m_History.SetVariation(j, variation);
        }
        // For a shorter map, H_p is the constant term, but the incoming
        // state is H_start. Verify the *first* endpoint while the old
        // recurrence or tail is still intact. A rejected trial changes
        // neither its cursor nor its retry seed.
        if (p < start) {
            Pair base(WorkBits()), endpoint(WorkBits());
            const auto baseError = m_History.Load(p - 1, base);
            const auto seedError = m_History.Load(start - 1, m_H);
            RefOrbitErrorBound radius;
            if (!map->Step(base, baseError, m_H, seedError, endpoint, radius) ||
                !Accept(endpoint, radius)) {
                m_Stats = saved;
                return false;
            }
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
        m_Trajectory.Stop();
        m_Stats.Block = p;
        m_Stats.Reason = "none";
        m_Stats.FitBits = plan.Bits.front();
        m_Stats.Terms = static_cast<uint32_t>(plan.Terms);
        ++m_Stats.Levels;
        // Retain the precision of each successful level in the log. The
        // final details structure only has room for the last fit. Avoid
        // logging the much more frequent individual recurrence steps.
        auto log = Log::LogLine(__FILE__, __LINE__);
        log << (Adaptive ? "Adaptive" : "Certified") << " return map level=" << m_Stats.Levels
            << " block=" << p << " start=" << start << " log2_domain=" << plan.Domain.BinaryExponent()
            << " coefficient_bits=" << plan.Bits.front();
        for (size_t k = 1; k < plan.Terms; ++k)
            log << "," << plan.Bits[k];
        m_Offset = m_LevelTail = m_LevelEndpoints = 0;
        m_RetriedTail = false;
        m_Phase = Phase::Blocks;
        return true;
    }

    bool
    PrepareBlock(uint64_t remaining)
    {
        if (remaining < m_Stats.Block) {
            // Only interiors are needed, all checked at training time.
            return RefOrbitErrorBound::Less(Sum(m_Return.Norm(), m_ReturnError), m_Map->Plan().Domain);
        }
        RefOrbitErrorBound radius;
        if (!m_Map->Step(m_Base, m_BaseError, m_Return, m_ReturnError, m_Output, radius))
            return false;
        if (!Accept(m_Output, radius)) {
            ClearProbe();
            return false;
        }
        m_Return.Set(m_Output);
        m_ReturnError = radius;
        return true;
    }

    Reference::Sample
    EmitBlock()
    {
        if (++m_Offset == m_Stats.Block) {
            ++m_Stats.Endpoints;
            ++m_LevelEndpoints;
            m_Offset = 0;
            const auto norm = m_Return.Norm();
            m_History.Append(m_Return, m_ReturnError, norm);
            m_Hints.Observe(Sum(norm, m_ReturnError));
            return {Reference::Source::Endpoint, 0, m_Return.X, m_Return.Y};
        }
        ++m_Stats.Repeated;
        m_Hints.Observe(m_History.Repeat(m_Offset - 1));
        return {Reference::Source::Repeat, m_Offset - 1, nullptr, nullptr};
    }

    void
    BeginTail()
    {
        // Rebase on the last mapped endpoint. The first correction has
        // scale u². Retain the leading coefficient's width plus alignment.
        m_Offset = 0;
        m_Delta.Set(m_Return);
        m_DeltaError = m_ReturnError;
        m_StateNorm = Sum(m_Return.Norm(), m_ReturnError);
        const auto bits = m_Return.Bits();
        m_TwoH.Target(bits);
        m_Temp.Target(bits);
        m_NextDelta.Target(bits);
        m_Output.Target(bits);
        m_Phase = Phase::Tail;
    }

    bool
    RebuildTail()
    {
        // Refit this level at the largest available captured width.
        // Previously published words remain authoritative. Silent replay
        // needs an enclosing state, never a replacement projection.
        auto plan = m_Map->Plan();
        plan.Terms = FitPlan::MaxTerms;
        plan.Bits.fill(m_Cap);
        plan.FullWidth = true;
        ReturnPolynomial map(plan, m_Noise);
        for (size_t j = 0; j + 1 < m_Stats.Block; ++j) {
            if (StopRequested(j))
                return false;
            const auto epsilon = m_History.Load(j, m_H);
            map.Variation();
            if (!map.Advance(m_H, epsilon, nullptr))
                return false;
        }
        // The retry starts at the same input as the original fit. For
        // a shortened prefix this is a different row from the map base.
        m_ReturnError = m_History.Load(m_LevelStart - 1, m_Return);
        for (uint64_t k = 0; k < m_LevelEndpoints; ++k) {
            RefOrbitErrorBound radius;
            if (StopRequested(k) ||
                !map.Step(m_Base, m_BaseError, m_Return, m_ReturnError, m_Output, radius))
                return false;
            m_Return.Set(m_Output);
            m_ReturnError = radius;
        }

        // Only the tail of this level needs reconstructing. Earlier levels
        // are already represented by certified rows in the training prefix.
        BeginTail();
        for (uint64_t k = 0; k < m_LevelTail; ++k) {
            if (StopRequested(k) || !AdvanceTail(TailUse::Rebuild))
                return false;
        }
        return true;
    }

    bool
    RetryTail(uint64_t index)
    {
        if (!m_LevelEndpoints || m_RetriedTail)
            return false;
        m_RetriedTail = true;
        ++m_Stats.Retries;
        ClearProbe();
        m_Stats.FailureComponent = "degree-eight reconstruction";
        const bool certified = RebuildTail() && AdvanceTail(TailUse::Publish);
        if (certified)
            ClearProbe();
        if (!m_Cancelled) {
            Log::LogLine(__FILE__, __LINE__)
                << "Hybrid degree-eight retry index=" << index << " p=" << m_Stats.Block
                << " endpoints=" << m_LevelEndpoints << " prior_tail=" << m_LevelTail
                << " certified=" << certified;
        }
        return certified;
    }

    bool
    AdvanceTail(TailUse use)
    {
        // D = X - S_j. Rebase at S_0 = 0 when cancellation makes X a
        // better starting delta, or when the captured prefix runs out.
        RefOrbitErrorBound epsilon;
        if (m_Offset == 0) {
            mpf_set_ui(m_H.X, 0);
            mpf_set_ui(m_H.Y, 0);
        } else {
            epsilon = m_History.Load(m_Offset - 1, m_H);
        }
        const auto v = m_Delta.Norm();
        const auto doubling = Arithmetic::Double(m_TwoH, m_H);
        const auto addition = Arithmetic::Add(m_Temp, m_TwoH, m_Delta);
        const auto multiply = m_Math.Multiply(m_NextDelta, m_Temp, m_Delta);
        const auto rounding = Sum(multiply, Product(Sum(doubling, addition), v));

        // (2S+D)D - (2H+d)d = (2X-(D-d))(D-d) + 2(S-H)d.
        // m_StateNorm bounds the *true* X, including both uncertainties.
        const auto propagation = Product(Sum(Twice(m_StateNorm), m_DeltaError), m_DeltaError);
        m_DeltaError = Sum(Sum(propagation, Twice(Product(epsilon, v))), Sum(m_Noise, rounding));
        m_Delta.Swap(m_NextDelta);

        const auto nextRadius = m_History.Load(m_Offset++, m_H);
        const auto sumError = Arithmetic::Add(m_Output, m_H, m_Delta);
        const auto radius = Sum(Sum(m_DeltaError, nextRadius), sumError);
        m_OutputRadius = radius;
        const auto norm = m_Output.Norm();
        m_StateNorm = Sum(norm, radius);
        // Only an unconsumed sample needs a conversion certificate. Silent
        // reconstruction still needs a valid disk for the next ST step.
        if (!Inside(m_StateNorm)) {
            m_Stats.FailureComponent = "tail domain";
            return false;
        }
        if (use == TailUse::Publish && !CheckProjections(m_Output, radius, radius))
            return false;
        if (m_Offset == m_Stats.Block || RefOrbitErrorBound::Less(norm, m_Delta.Norm())) {
            m_Delta.Set(m_Output);
            m_DeltaError = radius;
            m_Offset = 0;
            if (use == TailUse::Publish)
                ++m_Stats.Rebases;
        }
        return true;
    }

    uint64_t m_Limit;
    RefOrbitSampleFormat m_Format;
    mpf_srcptr m_Cx, m_Cy;
    uint32_t m_Full, m_Cap;
    RefOrbitErrorBound m_Noise;
    std::conditional_t<Adaptive, SampleEnvelope, RefOrbitPrecisionSchedule> m_Gate;
    PrecisionHints m_Hints;
    RefOrbitReturnMapStats m_Stats;
    RefOrbitGpuPlan m_Gpu;
    bool m_NoMoreFits{};
    Trajectory<Adaptive> m_Trajectory;
    std::optional<ProjectionPrefix> m_Probe;
    std::optional<SparseReturns> m_Sparse;
    size_t m_JumpLength{}, m_JumpOffset{};
    bool m_MaybeJump{}, m_ResumeJump{};
    TemplateHistory m_History;
    Arithmetic m_Math;
    Pair m_H, m_Base, m_Return, m_Output, m_TwoH, m_Temp, m_Delta, m_NextDelta;
    RefOrbitErrorBound m_BaseError, m_ReturnError, m_DeltaError, m_StateNorm, m_OutputRadius;
    std::unique_ptr<ReturnPolynomial> m_Map;
    std::optional<FitPlan> m_Pending;
    size_t m_Offset{}, m_LevelStart{};
    bool m_PreparedEndpoint{};
    uint64_t m_LevelTail{}, m_LevelEndpoints{};
    Phase m_Phase{Phase::Ordinary};
    bool m_Cancelled{}, m_RetriedTail{};
};

template <Accuracy Policy>
HybridEngine<Policy>::HybridEngine(mpf_srcptr cx,
                                   mpf_srcptr cy,
                                   uint64_t limit,
                                   RefOrbitSampleFormat format,
                                   const RefOrbitGpuPlan &gpu)
    : m_State(std::make_unique<State>(cx, cy, limit, format, gpu))
{
}

template <Accuracy Policy> HybridEngine<Policy>::~HybridEngine() = default;

template <Accuracy Policy>
Reference::Sample
HybridEngine<Policy>::Next(uint64_t index)
{
    return m_State->Next(index);
}

template <Accuracy Policy>
RefOrbitReturnMapStats
HybridEngine<Policy>::Finish() const
{
    return m_State->Finish();
}

template class HybridEngine<Accuracy::Exact>;
template class HybridEngine<Accuracy::Bounded>;

} // namespace FractalShark::ReturnMap
