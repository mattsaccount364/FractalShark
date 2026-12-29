#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "FeatureSummary.h"
#include "NewtonAdaptive.h"
#include "NewtonAdaptiveTrajectory.h"
#include "NewtonTemporaries.h"
#include "OrbitEndpointEvaluator.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <vector>

namespace FractalShark::Newton {

const char *
BackendName(NRInnerLoopBackend choice)
{
    switch (choice) {
        case NRInnerLoopBackend::Auto:
            return "Auto";
        case NRInnerLoopBackend::CpuST:
            return "CPU ST";
        case NRInnerLoopBackend::CpuMT:
            return "CPU MT";
        case NRInnerLoopBackend::GPU:
            return "GPU (automatic product)";
        case NRInnerLoopBackend::GpuDirect:
            return "GPU Direct";
        case NRInnerLoopBackend::GpuNtt:
            return "GPU NTT";
        case NRInnerLoopBackend::AdaptiveReturnMap:
            return "Auto - Adaptive (Experimental)";
        case NRInnerLoopBackend::AdaptiveCpuST:
            return "CPU ST - Adaptive";
        case NRInnerLoopBackend::AdaptiveCpuMT:
            return "CPU MT - Adaptive";
        case NRInnerLoopBackend::AdaptiveGpuDirect:
            return "GPU Direct - Adaptive";
        case NRInnerLoopBackend::AdaptiveGpuNtt:
            return "GPU NTT - Adaptive";
    }
    throw FractalSharkSeriousException("Unknown Newton backend");
}

namespace {

bool
Stopped()
{
    return AbortMonitor::GetStopCalculatingGlobal();
}

// The comparison is intentionally the ordinary numerical residual test,
// evaluated at guarded width. It does not isolate a complex root.
bool
SmallResidual(const mpf_complex &z, const mpf_complex &d, uint32_t bits, mp_bitcnt_t width)
{
    NewtonTemporaries<mpf_t, 3> buffers(width);
    auto &[value, slope, temp] = buffers.m_Values;
    const auto norm = [&](mpf_ptr out, const mpf_complex &a) {
        mpf_mul(out, a.re, a.re);
        mpf_mul(temp, a.im, a.im);
        mpf_add(out, out, temp);
    };
    norm(value, z);
    norm(slope, d);
    mpf_mul_2exp(value, value, mp_bitcnt_t{2} * bits);
    return mpf_sgn(slope) && mpf_cmp(value, slope) <= 0;
}

bool
InRadius(const NRCheckpointData &data, mpf_srcptr x, mpf_srcptr y, uint32_t width)
{
    NewtonTemporaries<mpf_t, 3> buffers(width);
    auto &[a, b, norm] = buffers.m_Values;
    mpf_sub(a, x, data.cand_re.backend());
    mpf_sub(b, y, data.cand_im.backend());
    mpf_mul(a, a, a);
    mpf_mul(b, b, b);
    mpf_add(norm, a, b);
    return mpf_cmp(norm, data.sqrRadius.backend()) <= 0;
}

// Enumerate divisors in ascending order. All checks share the same
// guarded critical orbit, including Z_1. No O(period) array is needed.
std::vector<uint64_t>
Boundaries(uint64_t period, bool check)
{
    std::vector<uint64_t> ends;
    if (check) {
        for (uint64_t factor = 1; factor <= period / factor; ++factor) {
            if ((factor & 4095u) == 0 && Stopped())
                return {};
            if (period % factor)
                continue;
            ends.push_back(factor);
            if (period / factor != factor)
                ends.push_back(period / factor);
        }
        std::sort(ends.begin(), ends.end());
    } else {
        ends.push_back(period);
    }
    return ends;
}

PassResult
Guarded(Platform::TaskWorkers &workers,
        HpShark::RefinementWorkspace &workspace,
        bool gpuAvailable,
        AdaptiveState &state,
        AdaptiveStats &stats,
        PassWork &work,
        NRCheckpointSavePolicy policy,
        bool &small)
{
    auto &data = state.Data;
    auto &point = state.Point;
    const bool check = state.Pass == AdaptivePass::Validation;
    const auto width = state.Full;
    stats.MaxBits = width;
    stats.MinBits = stats.MinBits ? std::min(stats.MinBits, width) : width;
    const auto processors = Platform::LogicalProcessorCount();
    NewtonTemporaries<mpf_complex, 3> values(width);
    auto &[parameter, z, d] = values.m_Values;
    mpf_set(parameter.re, data.c_re.backend());
    mpf_set(parameter.im, data.c_im.backend());
    mpf_set(z.re, point.Z.Center.X);
    mpf_set(z.im, point.Z.Center.Y);
    mpf_set(d.re, point.D.Center.X);
    mpf_set(d.im, point.D.Center.Y);
    HDRFloat<double> qx{point.Q.Center.X}, qy{point.Q.Center.Y};
    const auto publish = [&](uint64_t index) {
        data.innerIteration = index;
        point.Z.Assign(z.re, z.im, {});
        point.D.Assign(d.re, d.im, {});
        ReturnMap::StoreCurvature(point.Q.Center.X, qx);
        ReturnMap::StoreCurvature(point.Q.Center.Y, qy);
        point.Q.Error = {};
    };
    auto save = [&](uint64_t index) {
        publish(index);
        WriteAdaptiveState(state, policy);
    };
    const auto progress =
        +[](uint64_t index, void *ctx) { (*static_cast<decltype(save) *>(ctx))(index); };

    for (const auto end : Boundaries(data.period, check)) {
        if (Stopped())
            return PassResult::Cancelled;
        // A positive resume must have already checked every earlier
        // divisor. An abort exactly at a boundary still owes that check.
        if (end < data.innerIteration) {
            if (check && end > state.CheckedThrough)
                return PassResult::Rejected;
            continue;
        }
        if (end > data.innerIteration) {
            const auto start = data.innerIteration;
            const auto engine = SelectAdaptiveBackend(
                state.Choice, data.period, end - start, width, gpuAvailable, processors);
            NRInnerLoopBackend actual{};
            const auto done = EvaluateCriticalOrbitAndDerivsTracked(
                workers,
                workspace,
                engine,
                parameter,
                end,
                z,
                d,
                qx,
                qy,
                width,
                width,
                start,
                policy == NRCheckpointSavePolicy::Save ? progress : nullptr,
                &save,
                actual);
            work.Count(stats, actual, start, done);
            if (check)
                stats.ValidationSteps += done - start;
            if (done != end || Stopped()) {
                if (done >= start && done <= end)
                    publish(done);
                return Stopped() ? PassResult::Cancelled : PassResult::Rejected;
            }
            // A stop can arrive between two divisor checks. Advance the
            // saved index together with its jet, even when this boundary
            // is too short to trigger the periodic progress callback.
            publish(done);
        }
        const bool zero = !mpf_sgn(z.re) && !mpf_sgn(z.im);
        const bool singular = !mpf_sgn(d.re) && !mpf_sgn(d.im);
        small = SmallResidual(z, d, static_cast<uint32_t>(data.coord_prec), width);
        if (end == data.period) {
            if (singular)
                return PassResult::Rejected;
        } else {
            if (small || zero) {
                Log::LogLine(__FILE__, __LINE__)
                    << "Adaptive Newton rejected a shorter return at " << end;
                return PassResult::Rejected;
            }
            ++stats.CheckedDivisors;
            state.CheckedThrough = end;
        }
    }
    return Stopped() ? PassResult::Cancelled : PassResult::Done;
}

uint32_t
Goal(uint32_t bits, int64_t estimate)
{
    // A correction accurate to a few extra limbs normally allows the
    // next pass to refine it. The goal alone never decides convergence.
    constexpr int64_t reserve = GMP_NUMB_BITS;
    return static_cast<uint32_t>(std::min<int64_t>(bits, std::max<int64_t>(0, estimate) + reserve));
}

bool
Matching(const NRCheckpointData &a, const NRCheckpointData &b)
{
    return a.period == b.period && a.coord_prec == b.coord_prec && a.scaleExp2 == b.scaleExp2 &&
           a.cand_re == b.cand_re && a.cand_im == b.cand_im && a.sqrRadius == b.sqrRadius;
}

std::unique_ptr<AdaptiveState>
Initial(const PeriodicPointCandidate &candidate, const FeatureSummary &feature, AdaptiveStats &stats)
{
    const auto bits = static_cast<uint32_t>(candidate.mpfPrecBits);
    auto state = std::make_unique<AdaptiveState>(bits, stats.Choice);
    auto &data = state->Data;
    data.period = candidate.period;
    data.scaleExp2 = candidate.scaleExp2_for_mpf;
    data.numIterationsAtFind = feature.GetNumIterationsAtFind();
    mpf_set(data.cand_re.backend(), candidate.cX_hp.backend());
    mpf_set(data.cand_im.backend(), candidate.cY_hp.backend());
    mpf_set(data.sqrRadius.backend(), candidate.sqrRadius_hp.backend());
    mpf_set(data.intrinsicRadius.backend(), feature.GetIntrinsicRadius().backend());
    mpf_set(data.c_re.backend(), data.cand_re.backend());
    mpf_set(data.c_im.backend(), data.cand_im.backend());
    // A seed already halfway to the requested absolute precision can
    // consume the remaining bits in one Newton correction. In that case
    // a low-order first fit may force a completely avoidable retry.
    const auto estimate = std::max<int64_t>(0, -int64_t(data.scaleExp2));
    state->Goal = 2 * estimate >= bits ? bits : Goal(bits, estimate);
    if (std::filesystem::exists(AdaptiveCheckpointFor(stats.Choice))) {
        auto saved = LoadAdaptiveState(stats.Choice);
        if (!saved) {
            Log::LogLine(__FILE__, __LINE__) << "Invalid adaptive Newton checkpoint, file preserved.";
            return {};
        }
        if (Matching(data, saved->Data)) {
            stats.Resumed = true;
            return saved;
        }
    }
    return state;
}

} // namespace
} // namespace FractalShark::Newton

namespace FractalShark::ReturnMap {
namespace {

enum class Correction { Continue, Check, Retry };

// The tolerance is measured against the correction actually applied at
// the requested coordinate width. A small numerator error alone is
// uninformative when the derivative disk reaches the origin.
class Corrector {
public:
    explicit Corrector(uint32_t width)
        : Math(width), Numerator(width), Denominator(width), A(width), B(width), Step(width),
          Position(width), Proposed(width), Stored(width), Applied(width), Defect(width)
    {
    }

    Correction
    Update(Newton::AdaptiveState &state, Newton::AdaptiveStats &stats, bool ordinary)
    {
        const auto &point = state.Point;
        auto &data = state.Data;
        const auto bits = static_cast<uint32_t>(data.coord_prec);
        const auto unit = RefOrbitErrorBound::PowerOfTwo(-int64_t(bits));
        int64_t slope{};
        if (!JetMath::Divisor(point.D, slope))
            return Correction::Retry;
        // rho = |Z Q| / |D|^2. The numerical Halley gate also requires
        // that the computed denominator disk explicitly excludes zero.
        const auto rho =
            RefOrbitErrorBound::ScaleByPowerOfTwo(Product(point.Z.Upper(), point.Q.Upper()), -2 * slope);
        constexpr int64_t halleyLimit = -6;
        bool halley = !ordinary &&
                      RefOrbitErrorBound::Less(rho, RefOrbitErrorBound::PowerOfTwo(halleyLimit)) &&
                      Halley(point) && Accurate(unit);
        if (!halley && !Math.Divide(Step, point.Z, point.D))
            return Correction::Retry;
        const auto size = Step.Upper();
        Log::LogLine(__FILE__, __LINE__)
            << "Adaptive Newton correction " << data.iteration
            << (ordinary ? " (ordinary)"
                : halley ? " (Halley)"
                         : " (Newton)")
            << " goal " << state.Goal << " bits, log2 |step| <= " << size.Log2()
            << ", log2 error <= " << Step.Error.Log2() << ", log2 |Z| <= " << point.Z.Upper().Log2()
            << ", log2 |D| <= " << point.D.Upper().Log2();
        if (!size.IsFinite())
            return Correction::Retry;
        // In validation the independent squared-norm test already failed.
        // If the two rounded tests disagree at the threshold, repeating
        // the same scan without changing c cannot resolve the ambiguity.
        if (RefOrbitErrorBound::Less(size, unit))
            return state.Pass == Newton::AdaptivePass::Validation ? Correction::Retry
                                                                  : Correction::Check;
        if (!ordinary && !Accurate(unit))
            return Correction::Retry;
        if (data.iteration >= Newton::MaxAdaptiveCorrections)
            return Correction::Retry;

        Position.Assign(data.c_re.backend(), data.c_im.backend(), {});
        JetMath::Difference(Proposed, Position, Step);
        if (!Newton::InRadius(data, Proposed.Center.X, Proposed.Center.Y, state.Full))
            return Correction::Retry;

        // Deliberately round once onto the same grid used in FeatureSummary.
        // The dyadic read back from that grid defines the applied update.
        HighPrecision x{HighPrecision::SetPrecision::True, bits};
        HighPrecision y{HighPrecision::SetPrecision::True, bits};
        mpf_set(x.backend(), Proposed.Center.X);
        mpf_set(y.backend(), Proposed.Center.Y);
        if (!Newton::InRadius(data, x.backend(), y.backend(), state.Full))
            return Correction::Retry;
        Stored.Assign(x.backend(), y.backend(), {});
        JetMath::Difference(Applied, Position, Stored);
        JetMath::Difference(Defect, Applied, Step);
        if (Applied.Center.Norm().IsZero() ||
            (!ordinary && !RefOrbitErrorBound::Less(Defect.Upper(), Allowance(unit))))
            return Correction::Retry;

        data.c_re = std::move(x);
        data.c_im = std::move(y);
        ++data.iteration;
        if (halley)
            ++stats.HalleySteps;
        else
            ++stats.NewtonSteps;

        // Local curvature is a forecast, never a convergence theorem.
        // Failure of the forecast just requests another full evaluation.
        const auto second =
            RefOrbitErrorBound::ScaleByPowerOfTwo(Product(Square(size), point.Q.Upper()), -slope);
        const auto next = Sum(Defect.Upper(), second);
        const int64_t useful =
            next.IsZero() ? bits : std::max(-next.BinaryExponent(), -size.BinaryExponent());
        state.Goal = std::max(state.Goal, Newton::Goal(bits, useful));
        // If the uncertainty is confined to the guard region, let the
        // independent scan measure the residual. It will correct and
        // repeat if needed. This forecast cannot publish a coordinate.
        const auto close = RefOrbitErrorBound::ScaleByPowerOfTwo(unit, GMP_NUMB_BITS);
        return (RefOrbitErrorBound::Less(second, unit) && RefOrbitErrorBound::Less(next, close))
                   ? Correction::Check
                   : Correction::Continue;
    }

private:
    bool
    Halley(const Jet &point)
    {
        Math.Multiply(A, point.D, point.D);
        JetMath::Add(B, A, A);
        Math.Multiply(A, point.Z, point.Q);
        JetMath::Difference(Denominator, B, A);
        Math.Multiply(A, point.Z, point.D);
        JetMath::Add(Numerator, A, A);
        return Math.Divide(Step, Numerator, Denominator);
    }

    RefOrbitErrorBound
    Allowance(RefOrbitErrorBound unit) const
    {
        // Use sixteen relative bits with a floor of one absolute P-bit
        // unit. Use a lower bound for the relative tolerance, so no
        // upward-rounded estimate inflates the relative allowance.
        constexpr int64_t relativeBits = 16;
        int64_t power{};
        if (!JetMath::Divisor(Step, power))
            return unit;
        const auto relative = RefOrbitErrorBound::PowerOfTwo(power - relativeBits);
        return RefOrbitErrorBound::Less(unit, relative) ? relative : unit;
    }
    bool
    Accurate(RefOrbitErrorBound unit) const
    {
        return RefOrbitErrorBound::Less(Step.Error, Allowance(unit));
    }

    JetMath Math;
    JetDisk Numerator, Denominator, A, B, Step;
    JetDisk Position, Proposed, Stored, Applied, Defect;
};

} // namespace
} // namespace FractalShark::ReturnMap

namespace FractalShark::Newton {

bool
RefineAdaptive(Platform::TaskWorkers &workers,
               FeatureSummary &feature,
               const PeriodicPointCandidate &candidate,
               NRInnerLoopBackend choice,
               bool gpuAvailable,
               NRCheckpointSavePolicy savePolicy,
               AdaptiveStats &stats)
{
    const bool study = Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value();
    const auto started =
        study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool firstCorrection = true;
    if (!candidate.period || !candidate.mpfPrecBits ||
        candidate.mpfPrecBits > FractalLimits::MaxPrecisionBits ||
        mpf_sgn(candidate.sqrRadius_hp.backend()) <= 0 || Stopped())
        return false;
    // Pinning covers retries and the final guarded scan. Reject a width
    // the selected product cannot finish before touching its checkpoint.
    stats.Choice = choice;
    if (IsGpu(choice)) {
        const auto full =
            ReturnMap::WholeLimbs(static_cast<uint32_t>(candidate.mpfPrecBits) + AdaptiveGuardBits);
        const auto capacity = choice == NRInnerLoopBackend::AdaptiveGpuDirect
                                  ? HpShark::DirectConvolution::MaxActive
                                  : HpShark::MaxSupportedLimbCount;
        if (!gpuAvailable || full > capacity * 32u) {
            Log::LogLine(__FILE__, __LINE__)
                << BackendName(choice) << " requires CUDA and at most " << capacity * 32u
                << " guarded bits (requested " << full << ").";
            return false;
        }
    }
    auto owner = Initial(candidate, feature, stats);
    if (!owner)
        return false;
    auto &state = *owner;
    auto &data = state.Data;
    if (!InRadius(data, data.c_re.backend(), data.c_im.backend(), state.Full))
        return false;
    stats.Period = data.period;
    stats.GoalBits = data.coord_prec;
    stats.ResumedAt = data.innerIteration;
    Log::LogLine(__FILE__, __LINE__)
        << "Newton refinement " << BackendName(choice) << ", " << data.coord_prec << " target / "
        << state.Full << " guarded bits, " << (stats.Resumed ? "resuming " : "fresh, checkpoint ")
        << AdaptiveCheckpointFor(choice);
    const bool completedFile = state.Pass == AdaptivePass::Complete;
    if (completedFile) {
        savePolicy = NRCheckpointSavePolicy::PreserveExisting;
        state.Start(AdaptivePass::Validation);
    }

    ReturnMap::NewtonMaps maps(state.Full, data.period, workers, stats);
    ReturnMap::Corrector corrector(state.Full);
    HpShark::RefinementWorkspace workspace;
    PassWork work{};
    work.HighWater = stats.ResumedAt;
    // A retry is still part of the same parameter evaluation. Track
    // restarts separately so a failed fit cannot inflate the baseline.
    auto lastParameter = std::numeric_limits<uint64_t>::max();
    while (!Stopped()) {
        const bool check = state.Pass == AdaptivePass::Validation;
        const bool plain = check || state.Pass == AdaptivePass::Ordinary;
        if (check)
            ++stats.ValidationPasses;
        else if (lastParameter != data.iteration) {
            ++stats.MainPasses;
            lastParameter = data.iteration;
        }
        bool small = false;
        const auto pass =
            plain ? Guarded(workers, workspace, gpuAvailable, state, stats, work, savePolicy, small)
                  : EvaluateMapped(workers, gpuAvailable, state, maps, stats, work, savePolicy);
        if (pass == PassResult::Cancelled || (Stopped() && pass == PassResult::Done)) {
            WriteAdaptiveState(state, savePolicy);
            return false;
        }
        if (pass == PassResult::Rejected || Stopped())
            return false;
        if (check && small) {
            if (!InRadius(data, data.c_re.backend(), data.c_im.backend(), state.Full))
                return false;
            state.Start(AdaptivePass::Complete);
            WriteAdaptiveState(state, savePolicy);
            if (Stopped())
                return false;
            feature.SetFound(
                data.c_re, data.c_im, data.period, feature.GetResidual2(), feature.GetIntrinsicRadius());
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton accepted period " << data.period << " after a guarded scan at "
                << state.Full << " bits, " << stats.CpuSteps - stats.MtSteps << " CPU ST / "
                << stats.MtSteps << " CPU MT / " << stats.DirectSteps << " Direct / " << stats.NttSteps
                << " NTT including " << stats.ValidationSteps << " validation steps, " << stats.Skipped
                << " skipped in " << stats.Jumps << " jumps, " << stats.TrainingSteps
                << " training steps (" << stats.TrainingProducts << " products), " << stats.ReplayedSteps
                << " replayed, " << stats.ShiftedJumps << " shifted jumps, " << stats.SharedFits
                << " shared fits, " << stats.PromotedFits << " promoted, " << stats.DegreeUpgrades
                << " degree upgrades, " << stats.DeferredFits
                << " deferred, peak fit threads=" << stats.MaxFitThreads << ".";
            return true;
        }
        if (completedFile)
            return false;

        const auto decision = pass == PassResult::Retry ? ReturnMap::Correction::Retry
                                                        : corrector.Update(state, stats, plain);
        if (decision == ReturnMap::Correction::Retry) {
            // Retry graph is acyclic per parameter. A failed translation
            // gets one fresh family. A late failure gets one local restore.
            // Any remaining uncertainty uses the ordinary guarded orbit.
            if (plain || data.iteration >= MaxAdaptiveCorrections)
                return false;
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton retry after " << data.innerIteration << " steps, "
                << work.Accepted.Skipped << " speculative, goal " << state.Goal << ", degree "
                << stats.MaxDegree << ", nodes " << stats.MaxNodes << ", resume at "
                << (state.HasSafe ? state.SafeIndex : 0);
            if (state.HasSafe) {
                state.Restore();
                work.Accepted = work.Safe;
                ++stats.Restores;
            } else if (work.UsedPrevious || state.Goal < data.coord_prec) {
                // A seed can be much closer to a center than the search
                // radius predicts. Try the full target exactly once.
                state.Goal = static_cast<uint32_t>(data.coord_prec);
                state.Start(AdaptivePass::Rebuilt);
                work.Accepted = work.Safe = {};
                work.UsedPrevious = false;
                ++stats.FreshPasses;
            } else {
                state.Start(AdaptivePass::Ordinary);
                work.Accepted = work.Safe = {};
                ++stats.FreshPasses;
            }
            WriteAdaptiveState(state, savePolicy);
            continue;
        }

        // Include failed fits and retries in latency. The first logged proposal
        // can be rejected, so take the measurement after accepting the pass.
        if (study && firstCorrection) {
            const auto elapsed = std::chrono::steady_clock::now() - started;
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton first correction us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            firstCorrection = false;
        }
        if (study)
            Log::LogLine(__FILE__, __LINE__)
                << "Adaptive Newton accepted pass, " << work.Accepted.Skipped << " skipped in "
                << work.Accepted.Jumps << " jumps, " << work.Accepted.Shifted
                << " with an earlier parameter";
        work.Accepted.Commit(stats);
        work = {};
        // No speculative endpoint or derivative can feed the final scan.
        // A correction made during that scan requires another scan at the
        // newly stored coordinate, including all its proper divisors.
        state.Start(check || decision == ReturnMap::Correction::Check ? AdaptivePass::Validation
                                                                      : AdaptivePass::Mapped);
        WriteAdaptiveState(state, savePolicy);
    }
    return false;
}

} // namespace FractalShark::Newton
