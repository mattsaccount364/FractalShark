#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalTrajectory.h"
#include "FeatureFinderObservations.h"
#include "FeatureFinderProgress.h"
#include "GpuPrecisionDispatch.h"
#include "HpSharkFeatureFinderResults.h"
#include "MpirComplex.h"
#include "MpirOrbitEval.h"
#include "ScopedMpir.h"

#include <atomic>
#include <bit>
#include <chrono>
#include <limits>
#include <type_traits>
#include <utility>

namespace FractalShark {

FeatureFinderBackend
SelectFeatureFinderHierarchicalTeam(FeatureFinderBackend selected,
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
SelectFeatureFinderHierarchicalBackend(FeatureFinderBackend choice,
                                       uint64_t period,
                                       uint64_t steps,
                                       uint32_t bits,
                                       bool gpuAvailable,
                                       size_t logicalProcessors)
{
    if (choice != FeatureFinderBackend::HierarchicalReturnMap)
        return FeatureFinderEngineChoice(choice);
    return SelectFeatureFinderHierarchicalTeam(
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
FeatureFinderBlockCredit::Commit(FeatureFinderHierarchicalStats &stats) const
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
FeatureFinderPassWork::Count(FeatureFinderHierarchicalStats &stats,
                             FeatureFinderBackend product,
                             uint64_t from,
                             uint64_t to)
{
    if (to < from || to > stats.Period)
        throw FractalSharkSeriousException("Invalid Newton progress");
    const auto requested = FeatureFinderEngineChoice(stats.Choice);
    if (requested != FeatureFinderBackend::Auto && product != requested)
        throw FractalSharkSeriousException("Hierarchical Newton engine changed during a pinned solve");
    if (to > from) {
        stats.Execution.Selection = stats.Choice;
        stats.Execution.Observe(product);
    }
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
            throw FractalSharkSeriousException("Unresolved hierarchical Newton product");
    }
    if (from < HighWater)
        stats.ReplayedSteps += std::min(HighWater, to) - from;
    HighWater = std::max(HighWater, to);
}

namespace {

constexpr uint32_t Batch =
    HpShark::HpSharkFeatureFinderResults<HpShark::SharkParamsFeatureFinder1>::ChunkIterations;
constexpr uint32_t MinimumWorkingBits = 256;

// Holding an existing session is legal only on a precision decrease.
// CPU and Direct products get cheaper with fewer active words. NTT pays
// for a transform rounded up to the next power of two. A precision just
// over a power of two can therefore buy a much smaller transform well
// before halving the number of active bits. Require an eighth of a bucket
// in reserve for this earlier change, then fill the smaller bucket so a
// brief reversal does not force another setup. Avoid short-lived sessions
// near the end. All rounding charges use the width actually selected.
constexpr uint32_t
NextFeatureFinderWidth(FeatureFinderBackend engine, uint32_t width, uint32_t proposed, uint64_t left)
{
    if (proposed >= width)
        return proposed;
    if (engine != FeatureFinderBackend::GpuNtt)
        return width - proposed > std::max<uint32_t>(GMP_NUMB_BITS, width / 8) ? proposed : width;
    if (left <= 2 * Batch)
        return width;
    if (proposed <= width / 2)
        return proposed;
    constexpr auto minimumBits = 32u * HpShark::MinSupportedLimbCount;
    const auto smaller = std::bit_floor(width - 1u);
    return smaller >= minimumBits && proposed <= smaller - smaller / 8 ? smaller : width;
}

static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 32'768, 24'576, 3 * Batch) == 32'768);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 32'768, 16'384, 2 * Batch) == 32'768);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 32'768, 16'384, 3 * Batch) == 16'384);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 24'576, 14'336, 3 * Batch) == 16'384);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 24'576, 14'400, 3 * Batch) == 24'576);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuNtt, 32'768, 32'832, 1) == 32'832);
static_assert(NextFeatureFinderWidth(FeatureFinderBackend::GpuDirect, 32'768, 24'576, 3 * Batch) ==
              24'576);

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

    ReturnMapErrorBound
    HostSlopeNoise(ReturnMapErrorBound unit) const
    {
        // MPIR takes the four products at their own exponents. A small
        // Z scales the local rounding in 2 Z D even when D is enormous.
        // The +1 must still be paid at unit scale. For upper bounds z,d
        // choose a dyadic f <= 1 with 2 z <= f and 2 <= f d, so that
        // 1 + z d <= f (1 + d). The transport below multiplies by 1+d.
        // Never discount the incoming errors or the session upload.
        const auto z = Norm.Z.BinaryExponent();
        const auto d = Norm.D.BinaryExponent();
        if (z >= -2 || d <= 1)
            return unit;
        const auto scaled = ReturnMapErrorBound::ScaleByPowerOfTwo(unit, std::max(z + 2, 1 - d));
        return scaled.IsFinite() ? scaled : unit;
    }

    bool
    Advance(const HpShark::FeatureFinderObservation &row,
            ReturnMapErrorBound noise,
            ReturnMapErrorBound slopeNoise,
            ReturnMapErrorBound curvatureNoise)
    {
        ReturnMapErrorBound::PropagateJetFinite(
            Norm.Z, Norm.D, Norm.Q, noise, slopeNoise, curvatureNoise, Error.Z, Error.D, Error.Q);
        Norm = Norms(row);
        return InsideDisk();
    }

    bool
    InsideDisk() const
    {
        return Error.Finite() && Norm.Finite() &&
               InsideReturnMapDisk(ReturnMapErrorBound::Add(Norm.Z, Error.Z));
    }
};

// Use the ordinary CPU solver's slope heuristic only on the speculative
// attempt. A retry can recover precision even if the loss came entirely
// from the derivative. No reduced-width state feeds the final scan.
uint32_t
FeatureFinderSlopeBits(const FeatureFinderHierarchicalState &state)
{
    if (state.Pass != FeatureFinderHierarchicalPass::Mapped)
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
                           const FeatureFinderHierarchicalState &state,
                           size_t processors)
        : Engine(backend), SlopeBits(FeatureFinderSlopeBits(state)),
          m_Overlap(state.Choice == FeatureFinderBackend::HierarchicalReturnMap &&
                    backend == FeatureFinderBackend::CpuST && processors >= 2),
          Team(workers), Width(state.Width), m_Storage(Width)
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

    template <class Observer>
    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::FeatureFinderObservation *rows, Observer &&observe)
    {
        // Auto may overlap its scalar MPIR recurrence with the independent
        // error transport. Explicit ST stays serial. MT owns this same
        // worker pool for products, so it must never acquire a second batch.
        constexpr uint32_t minimumBatch = Batch / 4;
        if (!m_Overlap || count < minimumBatch)
            return Produce(count, first, rows, nullptr);

        // The caller alone owns MPIR state. The worker is the only writer
        // of the bounds and journal until Wait. No map is queried or fit
        // while it runs. Finish also wakes the worker on exceptional exit.
        constexpr uint32_t stop = std::numeric_limits<uint32_t>::max();
        std::atomic<uint32_t> published{};
        Platform::TaskWorkers::Batch reader(
            Team,
            1,
            [&](size_t) {
                uint32_t seen = 0;
                for (;;) {
                    const auto ready = published.load(std::memory_order_acquire);
                    if (ready == stop)
                        return;
                    if (seen == ready) {
                        Platform::YieldProcessor();
                        continue;
                    }
                    if (!observe(ready))
                        return;
                    seen = ready;
                }
            },
            [&] { published.store(stop, std::memory_order_release); });
        const auto done = Produce(count, first, rows, &published);
        reader.Wait();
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
    uint32_t
    Produce(uint32_t count,
            uint32_t first,
            HpShark::FeatureFinderObservation *rows,
            std::atomic<uint32_t> *published)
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
                                                            {rows, first, -MinimumReturnMapDepth},
                                                            published);
        if (end < Index || end - Index > count)
            throw FractalSharkSeriousException("Invalid MPIR hierarchical Newton batch");
        const auto done = static_cast<uint32_t>(end - Index);
        Index = end;
        return done;
    }

    const bool m_Overlap;
    Platform::TaskWorkers &Team;
    uint32_t Width;
    uint64_t Index{};
    ScopedMpirTemporaries<mpf_complex, 3> m_Storage;
    HDRFloat<double> Qx{}, Qy{};
};

template <class P> class FeatureFinderDeviceStage {
private:
    HpShark::FeatureFinderHierarchicalSession<P> Session;

public:
    FeatureFinderDeviceStage(const FeatureFinderHierarchicalState &state, FeatureFinderBackend requested)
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
            throw FractalSharkSeriousException("Requested hierarchical Newton GPU product unavailable");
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
    template <class Observer>
    uint32_t
    Advance(uint32_t count, uint32_t first, HpShark::FeatureFinderObservation *rows, Observer &&)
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
SuggestFeatureFinderPrecision(const FeatureFinderHierarchicalState &state,
                              const FeatureFinderDerivativeBounds &current)
{
    if (state.Pass == FeatureFinderHierarchicalPass::Suffix || !current.Finite())
        return state.Full;
    // The first prefix is a reference for *later* parameters too.
    // A cheap first correction must not permanently limit the accuracy
    // of every future map to that correction's transient target.
    const bool training = !state.Data.iteration || state.Pass == FeatureFinderHierarchicalPass::Rebuilt;
    // The scalar replay is capped at the coefficient planner's largest
    // grid. A much wider requested root need not make the first pass
    // that wide when both the local goal and the entire fit are cheaper.
    constexpr int64_t maxFit = HpShark::DirectConvolution::Policy::AutoMinimumBits;
    const auto floor = training ? std::min<int64_t>(state.Full, maxFit) : 0;
    const int64_t required = std::max<int64_t>(floor, int64_t(state.Goal) + GMP_NUMB_BITS) +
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

class FeatureFinderHierarchicalTrajectory {
public:
    FeatureFinderHierarchicalTrajectory(FeatureFinderHierarchicalState &state,
                                        FeatureFinderHierarchicalMaps &maps,
                                        FeatureFinderHierarchicalStats &stats,
                                        FeatureFinderPassWork &work,
                                        FeatureFinderCheckpointSavePolicy policy)
        : State(state), Maps(maps), Stats(stats), Work(work), Policy(policy),
          Mapped(state.Pass != FeatureFinderHierarchicalPass::Suffix),
          LastSave(state.Data.innerIteration), Next(state.Full),
          Rows(std::make_unique<HpShark::FeatureFinderObservation[]>(Batch)),
          Study(Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value())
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
                       State.Pass == FeatureFinderHierarchicalPass::Rebuilt || d.innerIteration > 0);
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
            const auto engine = SelectFeatureFinderHierarchicalBackend(
                State.Choice, remaining, remaining, State.Width, gpuAvailable, processors);
            Stats.MinBits = Stats.MinBits ? std::min(Stats.MinBits, State.Width) : State.Width;
            Stats.MaxBits = std::max(Stats.MaxBits, State.Width);
            auto result = FeatureFinderPassResult::Retry;
            const auto started =
                Study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto start = d.innerIteration;
            const auto before = Stats.FitNanoseconds;
            const auto width = State.Width;
            if (IsGpuFeatureFinderBackend(engine)) {
                HpShark::DispatchByLimbCount<HpShark::SharkParamsFeatureFinderFamily>(
                    HpShark::BitsToSupportedLimbCount(State.Width), [&]<class P>() {
                        FeatureFinderDeviceStage<P> stage(State, engine);
                        result = RunStage(stage);
                    });
            } else {
                FeatureFinderHostStage stage(workers, engine, State, processors);
                result = RunStage(stage);
            }
            if (Study)
                Log::LogLine(__FILE__, __LINE__)
                    << "Newton stage " << start << "-" << d.innerIteration << " at " << width
                    << " bits, " << FeatureFinderBackendName(engine)
                    << ", log2 error Z=" << State.Point.Z.Error.Log2()
                    << ", log2 D=" << State.Point.D.Upper().Log2()
                    << ", log2 error D=" << State.Point.D.Error.Log2()
                    << ", including fit us=" << (Stats.FitNanoseconds - before) / 1000 << ", total us="
                    << std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - started)
                           .count();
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
            const auto jump =
                Maps.Try(d.innerIteration, State.Point, {State.Goal, State.SlopeGoal}, Next);
            if (!jump.Length)
                break;
            // A short trace captures both channels behind the final
            // linear residual. Long chains stay bounded in study mode.
            constexpr uint64_t traceJumps = 32;
            if (Study && Work.Accepted.Jumps < traceJumps)
                Log::LogLine(__FILE__, __LINE__)
                    << "Newton jump " << d.innerIteration << " length " << jump.Length
                    << ", log2 Z=" << State.Point.Z.Upper().Log2() << ", error Z=" << Next.Z.Error.Log2()
                    << ", log2 D=" << Next.D.Upper().Log2() << ", error D=" << Next.D.Error.Log2();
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
            WriteFeatureFinderHierarchicalState(State, Policy);
            Log::LogLine(__FILE__, __LINE__)
                << "Hierarchical Newton step " << State.Data.iteration << ", orbit " << index << " / "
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
        if (!T.InsideDisk())
            return FeatureFinderPassResult::Retry;
        while (d.innerIteration < d.period) {
            const auto start = d.innerIteration;
            const auto limit = Mapped ? Maps.Boundary() : d.period;
            if (limit <= start || limit > d.period)
                throw FractalSharkSeriousException("Invalid Newton return interval");
            const auto spacing = Mapped ? Maps.AnchorSpacing() : 0;
            const auto count = static_cast<uint32_t>(
                std::min<uint64_t>(limit - start, spacing ? std::min(spacing, Batch) : Batch));
            const uint32_t first = !Mapped ? count + 1
                                   : start < MinimumReturnMapBlock
                                       ? static_cast<uint32_t>(MinimumReturnMapBlock - start)
                                       : 1;
            // A worker can own a completed prefix. The joining thread
            // finishes the suffix, including any early-return row, in
            // exactly the same order as the serial and device readers.
            uint32_t consumed = 0;
            bool valid = true;
            const auto observe = [&](uint32_t available) {
                for (; consumed < available; ++consumed) {
                    const auto &row = Rows[consumed];
                    // Device arithmetic keeps the existing uniform bound.
                    auto localSlope = slopeNoise;
                    if constexpr (std::is_same_v<Backend, FeatureFinderHostStage>)
                        localSlope = T.HostSlopeNoise(slopeNoise);
                    if (!T.Advance(row, noise, localSlope, qNoise)) {
                        valid = false;
                        return false;
                    }
                    if (Mapped) {
                        // A leading word contributes at least its highest
                        // set bit. Reserve half for the transported error;
                        // if no gap remains, require the independent scan.
                        ReturnMapErrorBound lower{};
                        if (row.X.Leading || row.Y.Leading) {
                            const auto &head =
                                (!row.Y.Leading || (row.X.Leading && row.X.Exponent >= row.Y.Exponent))
                                    ? row.X
                                    : row.Y;
                            const auto half = ReturnMapErrorBound::PowerOfTwo(
                                head.Exponent - std::countl_zero(head.Leading) - 2);
                            if (ReturnMapErrorBound::Less(T.Error.Z, half))
                                lower = half;
                        }
                        Maps.Observe(
                            start + consumed + 1, ReturnMapErrorBound::Add(T.Norm.Z, T.Error.Z), lower);
                    }
                }
                return true;
            };
            const auto done = backend.Advance(count, first, Rows.get(), observe);
            Work.Count(Stats, backend.Engine, start, start + done);
            if (!done) {
                // Earlier batches in the same session may have advanced
                // d.innerIteration without a host transfer.
                Download(backend);
                return AbortMonitor::GetStopCalculatingGlobal() ? FeatureFinderPassResult::Cancelled
                                                                : FeatureFinderPassResult::Rejected;
            }
            if (!valid || !observe(done))
                return FeatureFinderPassResult::Retry;

            const auto end = start + done;
            const bool cancelled = AbortMonitor::GetStopCalculatingGlobal();
            const auto nextWidth = [&](const FeatureFinderDerivativeBounds &norm) {
                // Before Download the live endpoint is 'end'. After a
                // jump, innerIteration may already be much farther along.
                return NextFeatureFinderWidth(backend.Engine,
                                              State.Width,
                                              SuggestFeatureFinderPrecision(State, norm),
                                              d.period - std::max(end, d.innerIteration));
            };
            auto proposed = nextWidth(T.Norm);
            const bool small =
                Mapped && end >= MinimumReturnMapBlock &&
                ReturnMapErrorBound::Less(ReturnMapErrorBound::Add(T.Norm.Z, T.Error.Z),
                                          ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth));
            if (end != limit && !small && proposed == State.Width && !cancelled &&
                end - LastSave < HpShark::FeatureFinderCheckpointIterations) {
                if (spacing) {
                    // Download is read-only. The session keeps the exact
                    // live state, without a host round trip through Restore.
                    Download(backend);
                    Maps.RecordAnchor(end, State.Point.Z);
                }
                d.innerIteration = end;
                continue;
            }

            Download(backend);
            d.innerIteration = end;
            if (spacing)
                Maps.RecordAnchor(end, State.Point.Z);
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
                proposed = nextWidth(State.Point.Upper());
                if (proposed == State.Width) {
                    Upload(backend);
                    if (!T.InsideDisk())
                        return FeatureFinderPassResult::Retry;
                    continue;
                }
            }
            if (proposed != State.Width) {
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

    FeatureFinderHierarchicalState &State;
    FeatureFinderHierarchicalMaps &Maps;
    FeatureFinderHierarchicalStats &Stats;
    FeatureFinderPassWork &Work;
    FeatureFinderCheckpointSavePolicy Policy;
    const bool Mapped;
    uint64_t LastSave;
    FeatureFinderJet Next;
    std::unique_ptr<HpShark::FeatureFinderObservation[]> Rows;
    const bool Study;
    HDRFloat<double> Qx{}, Qy{};
    FeatureFinderErrorTransport T{};
};

} // namespace

FeatureFinderPassResult
EvaluateFeatureFinderMappedPass(Platform::TaskWorkers &workers,
                                bool gpuAvailable,
                                FeatureFinderHierarchicalState &state,
                                FeatureFinderHierarchicalMaps &maps,
                                FeatureFinderHierarchicalStats &stats,
                                FeatureFinderPassWork &work,
                                FeatureFinderCheckpointSavePolicy policy)
{
    FeatureFinderHierarchicalTrajectory pass(state, maps, stats, work, policy);
    return pass.Run(workers, gpuAvailable);
}

} // namespace FractalShark
