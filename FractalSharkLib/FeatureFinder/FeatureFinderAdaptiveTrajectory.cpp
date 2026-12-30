#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderAdaptiveTrajectory.h"
#include "FeatureFinderObservations.h"
#include "FeatureFinderProgress.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFeatureFinderResults.h"
#include "MpirComplex.h"
#include "MpirOrbitEval.h"
#include "ScopedMpir.h"

#include <bit>
#include <limits>
#include <utility>

namespace FractalShark {

FeatureFinderBackend
SelectFeatureFinderAdaptiveTeam(FeatureFinderBackend selected,
                                uint64_t steps,
                                uint32_t bits,
                                size_t logicalProcessors)
{
    // Three products advance Z and four advance D. All seven have full
    // width on the guarded pass. The three Z products alone can justify
    // the team on a long speculative stage with a shorter slope. These
    // are scheduling thresholds only. Keep the ordinary GPU decision,
    // precision, recurrence and checkpoint arithmetic for either choice.
    constexpr size_t fullTeam = 1 + 3 + 4; // caller and one worker per product
    constexpr uint32_t parallelBits = 4096;
    constexpr uint64_t parallelSteps = 2048;
    if (selected == FeatureFinderBackend::CpuST && logicalProcessors >= fullTeam &&
        bits >= parallelBits && steps >= parallelSteps)
        return FeatureFinderBackend::CpuMT;
    return selected;
}

FeatureFinderBackend
SelectFeatureFinderAdaptiveBackend(FeatureFinderBackend choice,
                                   uint64_t period,
                                   uint64_t steps,
                                   uint32_t bits,
                                   bool gpuAvailable,
                                   size_t logicalProcessors)
{
    if (choice != FeatureFinderBackend::AdaptiveReturnMap)
        return FeatureFinderEngineChoice(choice);
    return SelectFeatureFinderAdaptiveTeam(
        SelectFeatureFinderBackend(period, bits, gpuAvailable, logicalProcessors),
        steps,
        bits,
        logicalProcessors);
}

void
FeatureFinderBlockCredit::Add(FeatureFinderMapJump jump)
{
    ++Jumps;
    Polynomial += jump.Kind == FeatureFinderJumpKind::Polynomial;
    Shifted += jump.Shifted;
    Skipped += jump.Length;
    Shortest = Shortest ? std::min(Shortest, jump.Length) : jump.Length;
    Longest = std::max(Longest, jump.Length);
}

void
FeatureFinderBlockCredit::Commit(FeatureFinderAdaptiveStats &stats) const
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
FeatureFinderPassWork::Count(FeatureFinderAdaptiveStats &stats,
                             FeatureFinderBackend product,
                             uint64_t from,
                             uint64_t to)
{
    if (to < from || to > stats.Period)
        throw FractalSharkSeriousException("Invalid Newton progress");
    const auto requested = FeatureFinderEngineChoice(stats.Choice);
    if (requested != FeatureFinderBackend::Auto && product != requested)
        throw FractalSharkSeriousException("Adaptive Newton engine changed during a pinned solve");
    switch (product) {
        case FeatureFinderBackend::GpuDirect:
            stats.DirectSteps += to - from;
            break;
        case FeatureFinderBackend::GpuNtt:
            stats.NttSteps += to - from;
            break;
        case FeatureFinderBackend::CpuMT:
            stats.MtSteps += to - from;
            [[fallthrough]];
        case FeatureFinderBackend::CpuST:
            stats.CpuSteps += to - from;
            break;
        default:
            throw FractalSharkSeriousException("Unresolved adaptive Newton product");
    }
    if (from < HighWater)
        stats.ReplayedSteps += std::min(HighWater, to) - from;
    HighWater = std::max(HighWater, to);
}

namespace {

constexpr uint32_t Batch =
    HpShark::HpSharkFeatureFinderResults<HpShark::SharkParamsFeatureFinder1>::ChunkIterations;
constexpr uint32_t MinimumWorkingBits = 256;

ReturnMapErrorBound
MagnitudeHead(HpShark::FeatureFinderHead value)
{
    if (!value.Leading)
        return {};
    if (!std::in_range<int32_t>(value.Exponent))
        return ReturnMapErrorBound::Invalid();
    return ReturnMapErrorBound::FromLeadingUpper(value.Leading, static_cast<int32_t>(value.Exponent));
}

FeatureFinderDerivativeBounds
Norms(const HpShark::FeatureFinderObservation &row)
{
    return {ReturnMapErrorBound::Norm(MagnitudeHead(row.X), MagnitudeHead(row.Y)),
            ReturnMapErrorBound::Norm(MagnitudeHead(row.Dx), MagnitudeHead(row.Dy)),
            ReturnMapErrorBound::Norm(ReturnMapErrorBound::FromProjection(row.CurvatureReal()),
                                      ReturnMapErrorBound::FromProjection(row.CurvatureImag()))};
}

// All six quantities refer to the *same* iteration. Applying the three
// recurrences in place with the new Z and old D would lose cross terms.
struct FeatureFinderErrorTransport {
    FeatureFinderDerivativeBounds Norm;
    FeatureFinderDerivativeBounds Error;

    bool
    Advance(const HpShark::FeatureFinderObservation &row,
            ReturnMapErrorBound noise,
            ReturnMapErrorBound slopeNoise,
            ReturnMapErrorBound curvatureNoise)
    {
        const auto one = ReturnMapErrorBound::PowerOfTwo(0);
        const auto z = ReturnMapErrorBound::Add(Norm.Z, Error.Z);
        if (!InsideReturnMapDisk(z))
            return false;
        const auto zRadius = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(Norm.Z), Error.Z), Error.Z),
            noise);
        // The host can round Z onto a shorter grid for the four
        // derivative products. Charge that grid without discounting any
        // error already inherited from the full coordinate recurrence.
        const auto dRadius = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Twice(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(z, Error.D),
                                         ReturnMapErrorBound::Multiply(Norm.D, Error.Z))),
            ReturnMapErrorBound::Multiply(slopeNoise, ReturnMapErrorBound::Add(one, Norm.D)));
        const auto cross = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(Norm.Q, Error.Z),
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(Norm.D), Error.D), Error.D));
        const auto qRadius = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Twice(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(z, Error.Q), cross)),
            ReturnMapErrorBound::Multiply(
                curvatureNoise,
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(Norm.Z, Norm.Q),
                                         ReturnMapErrorBound::Square(Norm.D))));
        Error = {zRadius, dRadius, qRadius};
        Norm = Norms(row);
        return Error.Finite() && Norm.Finite() &&
               InsideReturnMapDisk(ReturnMapErrorBound::Add(Norm.Z, Error.Z));
    }
};

// Use the ordinary CPU solver's slope heuristic only on the speculative
// attempt. A retry can recover precision even if the loss came entirely
// from the derivative. No reduced-width state feeds the final scan.
uint32_t
FeatureFinderSlopeBits(const FeatureFinderAdaptiveState &state)
{
    if (state.Pass != FeatureFinderAdaptivePass::Mapped)
        return state.Width;
    const auto &data = state.Data;
    const auto exponent = std::max(approx_ilogb_mpf(data.centerReal.backend()),
                                   approx_ilogb_mpf(data.centerImag.backend()));
    const auto proposal =
        ChooseDerivPrec_ImaginaStyle(data.coordBits, data.scaleExp2, exponent, MinimumWorkingBits);
    return std::min(state.Width, RoundToMpirLimbBits(static_cast<uint32_t>(proposal)));
}

class FeatureFinderHostStage {
public:
    FeatureFinderHostStage(Platform::TaskWorkers &workers,
                           FeatureFinderBackend backend,
                           const FeatureFinderAdaptiveState &state)
        : Engine(backend), SlopeBits(FeatureFinderSlopeBits(state)), Team(workers), Width(state.Width),
          m_Storage(Width)
    {
        auto &c = m_Storage.Operands()[0];
        mpf_set(c.re, state.Data.centerReal.backend());
        mpf_set(c.im, state.Data.centerImag.backend());
    }

    void
    Restore(uint64_t index, HpShark::FeatureFinderEndpoint point)
    {
        Index = index;
        auto &[c, z, d] = m_Storage.Operands();
        mpf_set(z.re, point.X);
        mpf_set(z.im, point.Y);
        mpf_set(d.re, point.Dx);
        mpf_set(d.im, point.Dy);
        Qx = point.Qx;
        Qy = point.Qy;
    }

    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::FeatureFinderObservation *rows)
    {
        auto &[c, z, d] = m_Storage.Operands();
        const auto end = EvaluateObservedFeatureFinderOrbit(Team,
                                                            Engine == FeatureFinderBackend::CpuMT,
                                                            c,
                                                            Index + count,
                                                            z,
                                                            d,
                                                            Qx,
                                                            Qy,
                                                            SlopeBits,
                                                            Width,
                                                            Index,
                                                            {rows, first, -MinimumReturnMapDepth});
        if (end < Index || end - Index > count)
            throw FractalSharkSeriousException("Invalid MPIR adaptive Newton batch");
        const auto done = static_cast<uint32_t>(end - Index);
        Index = end;
        return done;
    }

    void
    Download(HpShark::FeatureFinderEndpoint point)
    {
        auto &[c, z, d] = m_Storage.Operands();
        mpf_set(point.X, z.re);
        mpf_set(point.Y, z.im);
        mpf_set(point.Dx, d.re);
        mpf_set(point.Dy, d.im);
        point.Qx = Qx;
        point.Qy = Qy;
    }

    static constexpr int CurvatureBits = std::numeric_limits<double>::digits;
    const FeatureFinderBackend Engine;
    const uint32_t SlopeBits;

private:
    Platform::TaskWorkers &Team;
    uint32_t Width;
    uint64_t Index{};
    ScopedMpirTemporaries<mpf_complex, 3> m_Storage;
    HDRFloat<double> Qx{}, Qy{};
};

template <class P> class FeatureFinderDeviceStage {
private:
    HpShark::FeatureFinderAdaptiveSession<P> Session;

public:
    FeatureFinderDeviceStage(const FeatureFinderAdaptiveState &state, FeatureFinderBackend requested)
        : Session(
              state.Data.centerReal.backend(),
              state.Data.centerImag.backend(),
              HpShark::GetReferenceEffectivePrecisionLimbs((state.Width + 31) / 32, P::GlobalNumUint32),
              state.Data.period - state.Data.innerIteration,
              requested == FeatureFinderBackend::GpuDirect ? HpShark::OrbitProduct::Complete
              : requested == FeatureFinderBackend::GpuNtt  ? HpShark::OrbitProduct::Transform
                                                           : HpShark::OrbitProduct::Automatic),
          Engine(Session.Product() == HpShark::OrbitProduct::Complete ? FeatureFinderBackend::GpuDirect
                                                                      : FeatureFinderBackend::GpuNtt),
          SlopeBits(state.Width)
    {
        // Cooperative eligibility can change the product during session
        // setup. Check it before the first upload or recurrence batch.
        if (requested != FeatureFinderBackend::GPU && requested != Engine)
            throw FractalSharkSeriousException("Requested adaptive Newton GPU product unavailable");
    }

    void
    Restore(uint64_t index, HpShark::FeatureFinderEndpoint point)
    {
        Session.Restore(index, point);
    }
    void
    Download(HpShark::FeatureFinderEndpoint point)
    {
        Session.Download(point);
    }
    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::FeatureFinderObservation *rows)
    {
        return Session.Advance(count, first, -MinimumReturnMapDepth, rows);
    }

    // The device carries curvature in the HDR subtype. Its uncertainty
    // may disable Halley without losing the value or slope for Newton.
    static constexpr int CurvatureBits = std::numeric_limits<float>::digits;
    const FeatureFinderBackend Engine;
    const uint32_t SlopeBits;
};

// Precision is proposed from the observed amplification of an initial
// unit perturbation. The 64 spare bits cover arithmetic, batch latency
// and cancellation in the estimate. Only transported disks, followed by
// a checked correction, authorize using a pass.
uint32_t
SuggestFeatureFinderPrecision(const FeatureFinderAdaptiveState &state,
                              const FeatureFinderDerivativeBounds &current)
{
    if (state.Pass == FeatureFinderAdaptivePass::Suffix || !current.Finite())
        return state.Full;
    // The first prefix is a reference for *later* parameters too.
    // A cheap first correction must not permanently limit the accuracy
    // of every future map to that correction's transient target.
    const bool training = !state.Data.iteration || state.Pass == FeatureFinderAdaptivePass::Rebuilt;
    const int64_t required = (training ? int64_t(state.Full) : int64_t(state.Goal) + GMP_NUMB_BITS) +
                             std::bit_width(state.Data.period);
    // Width is selected for the next arithmetic, so forecast the effect
    // of the next quadratic step. Near the critical point a huge D can
    // contract by thousands of bits in a single step. The current width
    // must already cover the new parameter term. Use the observed slope
    // at the boundary so old absolute gains do not hide cancellation.
    const auto after = ReturnMapErrorBound::Add(
        ReturnMapErrorBound::PowerOfTwo(0),
        ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(current.Z), current.D));
    const auto gain = ReturnMapErrorBound::Less(current.D, after) ? current.D : after;
    const auto saved = gain.IsZero() ? 0 : std::max<int64_t>(0, gain.BinaryExponent());
    return std::min(state.Full,
                    RoundToMpirLimbBits(
                        static_cast<uint32_t>(std::max<int64_t>(MinimumWorkingBits, required - saved))));
}

class FeatureFinderAdaptiveTrajectory {
public:
    FeatureFinderAdaptiveTrajectory(FeatureFinderAdaptiveState &state,
                                    FeatureFinderAdaptiveMaps &maps,
                                    FeatureFinderAdaptiveStats &stats,
                                    FeatureFinderPassWork &work,
                                    FeatureFinderCheckpointSavePolicy policy)
        : State(state), Maps(maps), Stats(stats), Work(work), Policy(policy),
          Mapped(state.Pass != FeatureFinderAdaptivePass::Suffix), LastSave(state.Data.innerIteration),
          Next(state.Full), Rows(std::make_unique<HpShark::FeatureFinderObservation[]>(Batch))
    {
    }

    FeatureFinderPassResult
    Run(Platform::TaskWorkers &workers, bool gpuAvailable)
    {
        const auto &d = State.Data;
        if (!d.innerIteration)
            State.Point.Zero();
        if (Mapped) {
            FeatureFinderComplexDisk parameter(State.Full);
            parameter.Assign(d.centerReal.backend(), d.centerImag.backend(), {});
            Maps.Begin(parameter,
                       State.Pass == FeatureFinderAdaptivePass::Rebuilt || d.innerIteration > 0);
            // Rehydrated states have no preceding visit archive. A fresh
            // prefix will be built at the next parameter.
            const bool jumped = Apply();
            // A failed translation at the initial point pays for a new
            // prefix anyway. Train it at the current parameter, including
            // after a positive checkpoint erased the old visit history.
            if (!jumped && !d.innerIteration && Maps.Shifted())
                Maps.Begin(parameter, true);
            if (jumped || !d.innerIteration)
                State.Width = SuggestFeatureFinderPrecision(State, State.Point.Upper());
        }
        const auto processors = Platform::LogicalProcessorCount();
        while (d.innerIteration < d.period && !AbortMonitor::GetStopCalculatingGlobal()) {
            const auto remaining = d.period - d.innerIteration;
            const auto engine = SelectFeatureFinderAdaptiveBackend(
                State.Choice, remaining, remaining, State.Width, gpuAvailable, processors);
            Stats.MinBits = Stats.MinBits ? std::min(Stats.MinBits, State.Width) : State.Width;
            Stats.MaxBits = std::max(Stats.MaxBits, State.Width);
            auto result = FeatureFinderPassResult::Retry;
            if (IsGpuFeatureFinderBackend(engine)) {
                HpShark::DispatchByLimbCount<HpShark::SharkParamsFeatureFinderFamily>(
                    HpShark::BitsToSupportedLimbCount(State.Width), [&]<class P>() {
                        FeatureFinderDeviceStage<P> stage(State, engine);
                        result = RunStage(stage);
                    });
            } else {
                FeatureFinderHostStage stage(workers, engine, State);
                result = RunStage(stage);
            }
            if (result != FeatureFinderPassResult::Done)
                return result;
        }
        return AbortMonitor::GetStopCalculatingGlobal() ? FeatureFinderPassResult::Cancelled
                                                        : FeatureFinderPassResult::Done;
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
        if (index - LastSave >= HpShark::FeatureFinderCheckpointIterations) {
            WriteFeatureFinderAdaptiveState(State, Policy);
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton step " << State.Data.iteration << ", orbit " << index << " / "
                << State.Data.period << ", width " << State.Width << ", mapped "
                << Work.Accepted.Skipped;
            LastSave = index;
        }
    }

    HpShark::FeatureFinderEndpoint
    Endpoint()
    {
        auto &point = State.Point;
        return {point.Z.Center.Real(),
                point.Z.Center.Imag(),
                point.D.Center.Real(),
                point.D.Center.Imag(),
                Qx,
                Qy};
    }

    template <class Backend>
    void
    Upload(Backend &backend)
    {
        const auto &point = State.Point;
        Qx = HDRFloat<double>{point.Q.Center.Real()};
        Qy = HDRFloat<double>{point.Q.Center.Imag()};
        backend.Restore(State.Data.innerIteration, Endpoint());
        T.Norm = point.Norms();
        T.Error = point.Errors();
        // Account for conversions at each stage entrance. After this
        // the session owns the live state until an explicit download.
        const auto noise = ReturnMapStepNoise(State.Width);
        const auto slopeNoise = ReturnMapStepNoise(backend.SlopeBits);
        const auto qNoise = ReturnMapErrorBound::PowerOfTwo(3 - Backend::CurvatureBits);
        const FeatureFinderDerivativeBounds rounding{ReturnMapErrorBound::Multiply(noise, T.Norm.Z),
                                                     ReturnMapErrorBound::Multiply(slopeNoise, T.Norm.D),
                                                     ReturnMapErrorBound::Multiply(qNoise, T.Norm.Q)};
        T.Norm = {ReturnMapErrorBound::Add(T.Norm.Z, rounding.Z),
                  ReturnMapErrorBound::Add(T.Norm.D, rounding.D),
                  ReturnMapErrorBound::Add(T.Norm.Q, rounding.Q)};
        T.Error = {ReturnMapErrorBound::Add(T.Error.Z, rounding.Z),
                   ReturnMapErrorBound::Add(T.Error.D, rounding.D),
                   ReturnMapErrorBound::Add(T.Error.Q, rounding.Q)};
    }

    template <class Backend>
    void
    Download(Backend &backend)
    {
        backend.Download(Endpoint());
        State.Point.SetErrors(T.Error);
        // State.Point has at least the session width. A normalized HDR
        // mantissa followed by a binary shift is exact on this grid.
        Qx.StoreToMpf(State.Point.Q.Center.Real());
        Qy.StoreToMpf(State.Point.Q.Center.Imag());
    }

    template <class Backend>
    FeatureFinderPassResult
    RunStage(Backend &backend)
    {
        const auto noise = ReturnMapStepNoise(State.Width);
        const auto slopeNoise = ReturnMapStepNoise(backend.SlopeBits);
        // Includes both complex products, projection of Z and D, and
        // exponent alignment in the two HDR additions.
        const auto qNoise = ReturnMapErrorBound::PowerOfTwo(8 - Backend::CurvatureBits);
        auto &d = State.Data;
        Upload(backend);
        while (d.innerIteration < d.period) {
            const auto start = d.innerIteration;
            const auto limit = Mapped ? Maps.Boundary() : d.period;
            if (limit <= start || limit > d.period)
                throw FractalSharkSeriousException("Invalid Newton return interval");
            const auto count = static_cast<uint32_t>(std::min<uint64_t>(limit - start, Batch));
            const uint32_t first = !Mapped ? count + 1
                                   : start < MinimumReturnMapBlock
                                       ? static_cast<uint32_t>(MinimumReturnMapBlock - start)
                                       : 1;
            const auto done = backend.Advance(count, first, Rows.get());
            Work.Count(Stats, backend.Engine, start, start + done);
            if (!done) {
                // Earlier batches in the same session may have advanced
                // d.innerIteration without a host transfer.
                Download(backend);
                return AbortMonitor::GetStopCalculatingGlobal() ? FeatureFinderPassResult::Cancelled
                                                                : FeatureFinderPassResult::Rejected;
            }
            for (uint32_t i = 0; i < done; ++i) {
                if (!T.Advance(Rows[i], noise, slopeNoise, qNoise))
                    return FeatureFinderPassResult::Retry;
                if (Mapped)
                    Maps.Observe(start + i + 1, ReturnMapErrorBound::Add(T.Norm.Z, T.Error.Z));
            }

            const auto end = start + done;
            const bool cancelled = AbortMonitor::GetStopCalculatingGlobal();
            auto proposed = SuggestFeatureFinderPrecision(State, T.Norm);
            // Reuse a session on small savings, but never defer a
            // requested increase across an entire observation batch.
            const auto change = [&] {
                return proposed > State.Width ||
                       proposed + std::max<uint32_t>(GMP_NUMB_BITS, State.Width / 8) < State.Width;
            };
            const bool small =
                Mapped && end >= MinimumReturnMapBlock &&
                ReturnMapErrorBound::Less(ReturnMapErrorBound::Add(T.Norm.Z, T.Error.Z),
                                          ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth));
            if (end != limit && !small && !change() && !cancelled &&
                end - LastSave < HpShark::FeatureFinderCheckpointIterations) {
                d.innerIteration = end;
                continue;
            }

            Download(backend);
            d.innerIteration = end;
            SaveIfDue();
            if (cancelled)
                return FeatureFinderPassResult::Cancelled;
            if (end == d.period)
                break;
            if (Mapped && (end == limit || small) && Apply()) {
                if (d.innerIteration == d.period || AbortMonitor::GetStopCalculatingGlobal())
                    break;
                // A jump may have crossed one or several returns.
                // Never reuse the prediction from its old entrance.
                proposed = SuggestFeatureFinderPrecision(State, State.Point.Upper());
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
        return FeatureFinderPassResult::Done;
    }

    FeatureFinderAdaptiveState &State;
    FeatureFinderAdaptiveMaps &Maps;
    FeatureFinderAdaptiveStats &Stats;
    FeatureFinderPassWork &Work;
    FeatureFinderCheckpointSavePolicy Policy;
    const bool Mapped;
    uint64_t LastSave;
    FeatureFinderJet Next;
    std::unique_ptr<HpShark::FeatureFinderObservation[]> Rows;
    HDRFloat<double> Qx{}, Qy{};
    FeatureFinderErrorTransport T{};
};

} // namespace

FeatureFinderPassResult
EvaluateFeatureFinderMappedPass(Platform::TaskWorkers &workers,
                                bool gpuAvailable,
                                FeatureFinderAdaptiveState &state,
                                FeatureFinderAdaptiveMaps &maps,
                                FeatureFinderAdaptiveStats &stats,
                                FeatureFinderPassWork &work,
                                FeatureFinderCheckpointSavePolicy policy)
{
    FeatureFinderAdaptiveTrajectory pass(state, maps, stats, work, policy);
    return pass.Run(workers, gpuAvailable);
}

} // namespace FractalShark
