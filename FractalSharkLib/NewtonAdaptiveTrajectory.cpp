#include "stdafx.h"

#include "AbortMonitor.h"
#include "AdaptiveNewton.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkNewtonResults.h"
#include "MpirComplex.h"
#include "MpirOrbitEval.h"
#include "NewtonAdaptiveTrajectory.h"
#include "NewtonProgress.h"
#include "NewtonTemporaries.h"

#include <bit>
#include <limits>
#include <utility>

namespace FractalShark::Newton {

NRInnerLoopBackend
SelectAdaptiveTeam(NRInnerLoopBackend selected, uint64_t steps, uint32_t bits, size_t logicalProcessors)
{
    // Three products advance Z and four advance D. All seven have full
    // width on the guarded pass. The three Z products alone can justify
    // the team on a long speculative stage with a shorter slope. These
    // are scheduling thresholds only. Keep the ordinary GPU decision,
    // precision, recurrence and checkpoint arithmetic for either choice.
    constexpr size_t fullTeam = 1 + 3 + 4; // caller and one worker per product
    constexpr uint32_t parallelBits = 4096;
    constexpr uint64_t parallelSteps = 2048;
    if (selected == NRInnerLoopBackend::CpuST && logicalProcessors >= fullTeam && bits >= parallelBits &&
        steps >= parallelSteps)
        return NRInnerLoopBackend::CpuMT;
    return selected;
}

NRInnerLoopBackend
SelectAdaptiveBackend(NRInnerLoopBackend choice,
                      uint64_t period,
                      uint64_t steps,
                      uint32_t bits,
                      bool gpuAvailable,
                      size_t logicalProcessors)
{
    if (choice != NRInnerLoopBackend::AdaptiveReturnMap)
        return EngineChoice(choice);
    return SelectAdaptiveTeam(
        SelectBackend(period, bits, gpuAvailable, logicalProcessors), steps, bits, logicalProcessors);
}

void
BlockCredit::Add(ReturnMap::NewtonJump jump)
{
    ++Jumps;
    Polynomial += jump.Kind == ReturnMap::JumpKind::Polynomial;
    Shifted += jump.Shifted;
    Skipped += jump.Length;
    Shortest = Shortest ? std::min(Shortest, jump.Length) : jump.Length;
    Longest = std::max(Longest, jump.Length);
}

void
BlockCredit::Commit(AdaptiveStats &stats) const
{
    if (!Jumps)
        return;
    stats.Jumps += Jumps;
    stats.Skipped += Skipped;
    stats.PolynomialJumps += Polynomial;
    stats.InterpolationJumps += Jumps - Polynomial;
    stats.ShiftedJumps += Shifted;
    stats.ShortestBlock = stats.ShortestBlock ? std::min(Shortest, stats.ShortestBlock) : Shortest;
    stats.LongestBlock = std::max(Longest, stats.LongestBlock);
}

void
PassWork::Count(AdaptiveStats &stats, NRInnerLoopBackend product, uint64_t from, uint64_t to)
{
    if (to < from || to > stats.Period)
        throw FractalSharkSeriousException("Invalid Newton progress");
    const auto requested = EngineChoice(stats.Choice);
    if (requested != NRInnerLoopBackend::Auto && product != requested)
        throw FractalSharkSeriousException("Adaptive Newton engine changed during a pinned solve");
    switch (product) {
        case NRInnerLoopBackend::GpuDirect:
            stats.DirectSteps += to - from;
            break;
        case NRInnerLoopBackend::GpuNtt:
            stats.NttSteps += to - from;
            break;
        case NRInnerLoopBackend::CpuMT:
            stats.MtSteps += to - from;
            [[fallthrough]];
        case NRInnerLoopBackend::CpuST:
            stats.CpuSteps += to - from;
            break;
        default:
            throw FractalSharkSeriousException("Unresolved adaptive Newton product");
    }
    if (from < HighWater)
        stats.ReplayedSteps += std::min(HighWater, to) - from;
    HighWater = std::max(HighWater, to);
}

} // namespace FractalShark::Newton

namespace FractalShark::ReturnMap {
namespace {

constexpr uint32_t Batch = HpShark::HpSharkNewtonResults<HpShark::SharkParamsNR1>::ChunkIterations;
constexpr uint32_t MinimumWorkingBits = 256;

RefOrbitErrorBound
MagnitudeHead(HpShark::NewtonHead value)
{
    if (!value.Leading)
        return {};
    if (!std::in_range<int32_t>(value.Exponent))
        return RefOrbitErrorBound::FromProjection(std::numeric_limits<double>::infinity(), 0);
    return RefOrbitErrorBound::FromLeadingUpper(value.Leading, static_cast<int32_t>(value.Exponent));
}

JetRadii
Norms(const HpShark::NewtonObservation &row)
{
    return {RefOrbitErrorBound::Norm(MagnitudeHead(row.X), MagnitudeHead(row.Y)),
            RefOrbitErrorBound::Norm(MagnitudeHead(row.Dx), MagnitudeHead(row.Dy)),
            RefOrbitErrorBound::Norm(RefOrbitErrorBound::FromProjection(row.Qx, row.Ex),
                                     RefOrbitErrorBound::FromProjection(row.Qy, row.Ey))};
}

// All six quantities refer to the *same* iteration. Applying the three
// recurrences in place with the new Z and old D would lose cross terms.
struct Transport {
    JetRadii Norm;
    JetRadii Error;

    bool
    Advance(const HpShark::NewtonObservation &row,
            RefOrbitErrorBound noise,
            RefOrbitErrorBound slopeNoise,
            RefOrbitErrorBound curvatureNoise)
    {
        const auto one = RefOrbitErrorBound::PowerOfTwo(0);
        const auto z = Sum(Norm.Z, Error.Z);
        if (!Inside(z))
            return false;
        const auto zRadius = Sum(Product(Sum(Twice(Norm.Z), Error.Z), Error.Z), noise);
        // The host can round Z onto a shorter grid for the four
        // derivative products. Charge that grid without discounting any
        // error already inherited from the full coordinate recurrence.
        const auto dRadius = Sum(Twice(Sum(Product(z, Error.D), Product(Norm.D, Error.Z))),
                                 Product(slopeNoise, Sum(one, Norm.D)));
        const auto cross = Sum(Product(Norm.Q, Error.Z), Product(Sum(Twice(Norm.D), Error.D), Error.D));
        const auto qRadius = Sum(Twice(Sum(Product(z, Error.Q), cross)),
                                 Product(curvatureNoise, Sum(Product(Norm.Z, Norm.Q), Square(Norm.D))));
        Error = {zRadius, dRadius, qRadius};
        Norm = Norms(row);
        return Error.Finite() && Norm.Finite() && Inside(Sum(Norm.Z, Error.Z));
    }
};

// Use the ordinary CPU solver's slope heuristic only on the speculative
// attempt. A retry can recover precision even if the loss came entirely
// from the derivative. No reduced-width state feeds the final scan.
uint32_t
HostSlopeBits(const Newton::AdaptiveState &state)
{
    if (state.Pass != Newton::AdaptivePass::Mapped)
        return state.Width;
    const auto &data = state.Data;
    const auto exponent =
        std::max(approx_ilogb_mpf(data.c_re.backend()), approx_ilogb_mpf(data.c_im.backend()));
    const auto proposal =
        ChooseDerivPrec_ImaginaStyle(data.coord_prec, data.scaleExp2, exponent, MinimumWorkingBits);
    return std::min(state.Width, WholeLimbs(static_cast<uint32_t>(proposal)));
}

class HostStage {
public:
    HostStage(Platform::TaskWorkers &workers,
              NRInnerLoopBackend backend,
              const Newton::AdaptiveState &state)
        : Engine(backend), SlopeBits(HostSlopeBits(state)), Team(workers), Width(state.Width),
          Values(Width)
    {
        auto &c = Values.m_Values[0];
        mpf_set(c.re, state.Data.c_re.backend());
        mpf_set(c.im, state.Data.c_im.backend());
    }

    void
    Restore(uint64_t index, HpShark::NewtonEndpoint point)
    {
        Index = index;
        auto &[c, z, d] = Values.m_Values;
        mpf_set(z.re, point.X);
        mpf_set(z.im, point.Y);
        mpf_set(d.re, point.Dx);
        mpf_set(d.im, point.Dy);
        Qx = point.Qx;
        Qy = point.Qy;
    }

    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::NewtonObservation *rows)
    {
        auto &[c, z, d] = Values.m_Values;
        const auto end = EvaluateObservedNewton(Team,
                                                Engine == NRInnerLoopBackend::CpuMT,
                                                c,
                                                Index + count,
                                                z,
                                                d,
                                                Qx,
                                                Qy,
                                                SlopeBits,
                                                Width,
                                                Index,
                                                {rows, first, -MinimumDepth});
        if (end < Index || end - Index > count)
            throw FractalSharkSeriousException("Invalid MPIR adaptive Newton batch");
        const auto done = static_cast<uint32_t>(end - Index);
        Index = end;
        return done;
    }

    void
    Download(HpShark::NewtonEndpoint point)
    {
        auto &[c, z, d] = Values.m_Values;
        mpf_set(point.X, z.re);
        mpf_set(point.Y, z.im);
        mpf_set(point.Dx, d.re);
        mpf_set(point.Dy, d.im);
        point.Qx = Qx;
        point.Qy = Qy;
    }

    static constexpr int CurvatureBits = std::numeric_limits<double>::digits;
    const NRInnerLoopBackend Engine;
    const uint32_t SlopeBits;

private:
    Platform::TaskWorkers &Team;
    uint32_t Width;
    uint64_t Index{};
    NewtonTemporaries<mpf_complex, 3> Values;
    HDRFloat<double> Qx{}, Qy{};
};

template <class P> class DeviceStage {
private:
    HpShark::AdaptiveNewtonSession<P> Session;

public:
    DeviceStage(const Newton::AdaptiveState &state, NRInnerLoopBackend requested)
        : Session(
              state.Data.c_re.backend(),
              state.Data.c_im.backend(),
              HpShark::GetReferenceEffectivePrecisionLimbs((state.Width + 31) / 32, P::GlobalNumUint32),
              state.Data.period - state.Data.innerIteration,
              requested == NRInnerLoopBackend::GpuDirect ? HpShark::OrbitProduct::Complete
              : requested == NRInnerLoopBackend::GpuNtt  ? HpShark::OrbitProduct::Transform
                                                         : HpShark::OrbitProduct::Automatic),
          Engine(Session.Product() == HpShark::OrbitProduct::Complete ? NRInnerLoopBackend::GpuDirect
                                                                      : NRInnerLoopBackend::GpuNtt),
          SlopeBits(state.Width)
    {
        // Cooperative eligibility can change the product during session
        // setup. Check it before the first upload or recurrence batch.
        if (requested != NRInnerLoopBackend::GPU && requested != Engine)
            throw FractalSharkSeriousException("Requested adaptive Newton GPU product unavailable");
    }

    void
    Restore(uint64_t index, HpShark::NewtonEndpoint point)
    {
        Session.Restore(index, point);
    }
    void
    Download(HpShark::NewtonEndpoint point)
    {
        Session.Download(point);
    }
    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::NewtonObservation *rows)
    {
        return Session.Advance(count, first, -MinimumDepth, rows);
    }

    // The device carries curvature in the HDR subtype. Its uncertainty
    // may disable Halley without losing the value or slope for Newton.
    static constexpr int CurvatureBits = std::numeric_limits<float>::digits;
    const NRInnerLoopBackend Engine;
    const uint32_t SlopeBits;
};

// Precision is proposed from the observed amplification of an initial
// unit perturbation. The 64 spare bits cover arithmetic, batch latency
// and cancellation in the estimate. Only transported disks, followed by
// a checked correction, authorize using a pass.
uint32_t
Suggest(const Newton::AdaptiveState &state, const JetRadii &current)
{
    if (state.Pass == Newton::AdaptivePass::Suffix || !current.Finite())
        return state.Full;
    // The first prefix is a reference for *later* parameters too.
    // A cheap first correction must not permanently limit the accuracy
    // of every future map to that correction's transient target.
    const bool training = !state.Data.iteration || state.Pass == Newton::AdaptivePass::Rebuilt;
    const int64_t required = (training ? int64_t(state.Full) : int64_t(state.Goal) + GMP_NUMB_BITS) +
                             std::bit_width(state.Data.period);
    // Width is selected for the next arithmetic, so forecast the effect
    // of the next quadratic step. Near the critical point a huge D can
    // contract by thousands of bits in a single step. The current width
    // must already cover the new parameter term. Use the observed slope
    // at the boundary so old absolute gains do not hide cancellation.
    const auto after = Sum(RefOrbitErrorBound::PowerOfTwo(0), Product(Twice(current.Z), current.D));
    const auto gain = RefOrbitErrorBound::Less(current.D, after) ? current.D : after;
    const auto saved = gain.IsZero() ? 0 : std::max<int64_t>(0, gain.BinaryExponent());
    return std::min(
        state.Full,
        WholeLimbs(static_cast<uint32_t>(std::max<int64_t>(MinimumWorkingBits, required - saved))));
}

class Trajectory {
public:
    Trajectory(Newton::AdaptiveState &state,
               NewtonMaps &maps,
               Newton::AdaptiveStats &stats,
               Newton::PassWork &work,
               NRCheckpointSavePolicy policy)
        : State(state), Maps(maps), Stats(stats), Work(work), Policy(policy),
          Mapped(state.Pass != Newton::AdaptivePass::Suffix), LastSave(state.Data.innerIteration),
          Next(state.Full), Rows(std::make_unique<HpShark::NewtonObservation[]>(Batch))
    {
    }

    Newton::PassResult
    Run(Platform::TaskWorkers &workers, bool gpuAvailable)
    {
        const auto &d = State.Data;
        if (!d.innerIteration)
            State.Point.Zero();
        if (Mapped) {
            JetDisk parameter(State.Full);
            parameter.Assign(d.c_re.backend(), d.c_im.backend(), {});
            Maps.Begin(parameter, State.Pass == Newton::AdaptivePass::Rebuilt || d.innerIteration > 0);
            // Rehydrated states have no preceding visit archive. A fresh
            // prefix will be built at the next parameter.
            const bool jumped = Apply();
            // A failed translation at the initial point pays for a new
            // prefix anyway. Train it at the current parameter, including
            // after a positive checkpoint erased the old visit history.
            if (!jumped && !d.innerIteration && Maps.Shifted())
                Maps.Begin(parameter, true);
            if (jumped || !d.innerIteration)
                State.Width = Suggest(State, State.Point.Upper());
        }
        const auto processors = Platform::LogicalProcessorCount();
        while (d.innerIteration < d.period && !AbortMonitor::GetStopCalculatingGlobal()) {
            const auto remaining = d.period - d.innerIteration;
            const auto engine = Newton::SelectAdaptiveBackend(
                State.Choice, remaining, remaining, State.Width, gpuAvailable, processors);
            Stats.MinBits = Stats.MinBits ? std::min(Stats.MinBits, State.Width) : State.Width;
            Stats.MaxBits = std::max(Stats.MaxBits, State.Width);
            auto result = Newton::PassResult::Retry;
            if (Newton::IsGpu(engine)) {
                HpShark::DispatchByLimbCount<HpShark::SharkParamsNRFamily>(
                    HpShark::BitsToSupportedLimbCount(State.Width), [&]<class P>() {
                        DeviceStage<P> stage(State, engine);
                        result = RunStage(stage);
                    });
            } else {
                HostStage stage(workers, engine, State);
                result = RunStage(stage);
            }
            if (result != Newton::PassResult::Done)
                return result;
        }
        return AbortMonitor::GetStopCalculatingGlobal() ? Newton::PassResult::Cancelled
                                                        : Newton::PassResult::Done;
    }

private:
    bool
    Apply()
    {
        auto &d = State.Data;
        bool jumped = false;
        while (d.innerIteration < d.period && !AbortMonitor::GetStopCalculatingGlobal()) {
            const auto jump = Maps.Try(d.innerIteration, State.Point, State.Goal, Next);
            if (!jump.Length)
                break;
            State.Mark();
            Work.Safe = Work.Accepted;
            Work.Accepted.Add(jump);
            Work.HighWater = std::max(Work.HighWater, d.innerIteration + jump.Length);
            Work.UsedPrevious |= jump.Shifted;
            State.Point.Swap(Next);
            d.innerIteration += jump.Length;
            jumped = true;
            SaveIfDue();
        }
        Stats.PeakBytes = std::max<uint64_t>(Stats.PeakBytes, Maps.Bytes());
        return jumped;
    }

    void
    SaveIfDue()
    {
        const auto index = State.Data.innerIteration;
        if (index - LastSave >= HpShark::NewtonCheckpointIterations) {
            Newton::WriteAdaptiveState(State, Policy);
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton step " << State.Data.iteration << ", orbit " << index << " / "
                << State.Data.period << ", width " << State.Width << ", mapped "
                << Work.Accepted.Skipped;
            LastSave = index;
        }
    }

    HpShark::NewtonEndpoint
    Endpoint()
    {
        auto &point = State.Point;
        return {point.Z.Center.X, point.Z.Center.Y, point.D.Center.X, point.D.Center.Y, Qx, Qy};
    }

    template <class Backend>
    void
    Upload(Backend &backend)
    {
        const auto &point = State.Point;
        Qx = HDRFloat<double>{point.Q.Center.X};
        Qy = HDRFloat<double>{point.Q.Center.Y};
        backend.Restore(State.Data.innerIteration, Endpoint());
        T.Norm = point.Norms();
        T.Error = point.Errors();
        // Account for conversions at each stage entrance. After this
        // the session owns the live state until an explicit download.
        const auto noise = StepNoise(State.Width);
        const auto slopeNoise = StepNoise(backend.SlopeBits);
        const auto qNoise = RefOrbitErrorBound::PowerOfTwo(3 - Backend::CurvatureBits);
        const JetRadii rounding{
            Product(noise, T.Norm.Z), Product(slopeNoise, T.Norm.D), Product(qNoise, T.Norm.Q)};
        T.Norm = {Sum(T.Norm.Z, rounding.Z), Sum(T.Norm.D, rounding.D), Sum(T.Norm.Q, rounding.Q)};
        T.Error = {Sum(T.Error.Z, rounding.Z), Sum(T.Error.D, rounding.D), Sum(T.Error.Q, rounding.Q)};
    }

    template <class Backend>
    void
    Download(Backend &backend)
    {
        backend.Download(Endpoint());
        State.Point.SetErrors(T.Error);
        // State.Point has at least the session width. A normalized HDR
        // mantissa followed by a binary shift is exact on this grid.
        StoreCurvature(State.Point.Q.Center.X, Qx);
        StoreCurvature(State.Point.Q.Center.Y, Qy);
    }

    template <class Backend>
    Newton::PassResult
    RunStage(Backend &backend)
    {
        const auto noise = StepNoise(State.Width);
        const auto slopeNoise = StepNoise(backend.SlopeBits);
        // Includes both complex products, projection of Z and D, and
        // exponent alignment in the two HDR additions.
        const auto qNoise = RefOrbitErrorBound::PowerOfTwo(8 - Backend::CurvatureBits);
        auto &d = State.Data;
        Upload(backend);
        while (d.innerIteration < d.period) {
            const auto start = d.innerIteration;
            const auto limit = Mapped ? Maps.Boundary() : d.period;
            if (limit <= start || limit > d.period)
                throw FractalSharkSeriousException("Invalid Newton return interval");
            const auto count = static_cast<uint32_t>(std::min<uint64_t>(limit - start, Batch));
            const uint32_t first = !Mapped                ? count + 1
                                   : start < MinimumBlock ? static_cast<uint32_t>(MinimumBlock - start)
                                                          : 1;
            const auto done = backend.Advance(count, first, Rows.get());
            Work.Count(Stats, backend.Engine, start, start + done);
            if (!done) {
                // Earlier batches in the same session may have advanced
                // d.innerIteration without a host transfer.
                Download(backend);
                return AbortMonitor::GetStopCalculatingGlobal() ? Newton::PassResult::Cancelled
                                                                : Newton::PassResult::Rejected;
            }
            for (uint32_t i = 0; i < done; ++i) {
                if (!T.Advance(Rows[i], noise, slopeNoise, qNoise))
                    return Newton::PassResult::Retry;
                if (Mapped)
                    Maps.Observe(start + i + 1, Sum(T.Norm.Z, T.Error.Z));
            }

            const auto end = start + done;
            const bool cancelled = AbortMonitor::GetStopCalculatingGlobal();
            auto proposed = Suggest(State, T.Norm);
            // Reuse a session on small savings, but never defer a
            // requested increase across an entire observation batch.
            const auto change = [&] {
                return proposed > State.Width ||
                       proposed + std::max<uint32_t>(GMP_NUMB_BITS, State.Width / 8) < State.Width;
            };
            const bool small = Mapped && end >= MinimumBlock &&
                               RefOrbitErrorBound::Less(Sum(T.Norm.Z, T.Error.Z),
                                                        RefOrbitErrorBound::PowerOfTwo(-MinimumDepth));
            if (end != limit && !small && !change() && !cancelled &&
                end - LastSave < HpShark::NewtonCheckpointIterations) {
                d.innerIteration = end;
                continue;
            }

            Download(backend);
            d.innerIteration = end;
            SaveIfDue();
            if (cancelled)
                return Newton::PassResult::Cancelled;
            if (end == d.period)
                break;
            if (Mapped && (end == limit || small) && Apply()) {
                if (d.innerIteration == d.period || AbortMonitor::GetStopCalculatingGlobal())
                    break;
                // A jump may have crossed one or several returns.
                // Never reuse the prediction from its old entrance.
                proposed = Suggest(State, State.Point.Upper());
                if (!change()) {
                    Upload(backend);
                    continue;
                }
            }
            if (change()) {
                if (proposed < State.Width && !State.HasSafe) {
                    State.Mark();
                    Work.Safe = Work.Accepted;
                }
                State.Width = proposed;
                ++Stats.WidthChanges;
                break;
            }
        }
        return Newton::PassResult::Done;
    }

    Newton::AdaptiveState &State;
    NewtonMaps &Maps;
    Newton::AdaptiveStats &Stats;
    Newton::PassWork &Work;
    NRCheckpointSavePolicy Policy;
    const bool Mapped;
    uint64_t LastSave;
    Jet Next;
    std::unique_ptr<HpShark::NewtonObservation[]> Rows;
    HDRFloat<double> Qx{}, Qy{};
    Transport T{};
};

} // namespace
} // namespace FractalShark::ReturnMap

namespace FractalShark::Newton {

PassResult
EvaluateMapped(Platform::TaskWorkers &workers,
               bool gpuAvailable,
               AdaptiveState &state,
               ReturnMap::NewtonMaps &maps,
               AdaptiveStats &stats,
               PassWork &work,
               NRCheckpointSavePolicy policy)
{
    ReturnMap::Trajectory pass(state, maps, stats, work, policy);
    return pass.Run(workers, gpuAvailable);
}

} // namespace FractalShark::Newton
