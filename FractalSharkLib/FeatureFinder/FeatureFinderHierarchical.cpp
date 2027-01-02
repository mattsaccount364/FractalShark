#include "stdafx.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalTrajectory.h"
#include "FeatureFinder/FeatureFinderHierarchical.h"
#include "FeatureFinder/FeatureSummary.h"
#include "FeatureFinder/RefOrbitEndpointEvaluator.h"
#include "FeatureFinderPolynomialFit.h"
#include "MpirOrbitEval.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

namespace FractalShark {

namespace {

bool
FeatureRefinementCancelled()
{
    return AbortMonitor::GetStopCalculatingGlobal();
}

// The comparison is intentionally the ordinary numerical residual test,
// evaluated at guarded width. It does not isolate a complex root.
bool
HasSmallFeatureResidual(const mpf_complex &z, const mpf_complex &d, uint32_t bits, mp_bitcnt_t width)
{
    ScopedMpirTemporaries<mpf_t, 3> buffers(width);
    auto &[value, slope, temp] = buffers.Operands();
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
WithinFeatureSearchRadius(const FeatureFinderCheckpointData &data,
                          mpf_srcptr x,
                          mpf_srcptr y,
                          uint32_t width)
{
    ScopedMpirTemporaries<mpf_t, 3> buffers(width);
    auto &[a, b, norm] = buffers.Operands();
    mpf_sub(a, x, data.seedReal.backend());
    mpf_sub(b, y, data.seedImag.backend());
    mpf_mul(a, a, a);
    mpf_mul(b, b, b);
    mpf_add(norm, a, b);
    return mpf_cmp(norm, data.sqrRadius.backend()) <= 0;
}

// Enumerate divisors in ascending order. All checks share the same
// guarded critical orbit, including Z_1. No O(period) array is needed.
std::vector<uint64_t>
FeatureValidationBoundaries(uint64_t period, bool check)
{
    std::vector<uint64_t> ends;
    if (check) {
        for (uint64_t factor = 1; factor <= period / factor; ++factor) {
            if ((factor & 4095u) == 0 && FeatureRefinementCancelled())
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

FeatureFinderPassResult
EvaluateFeatureFinderGuardedPass(Platform::TaskWorkers &workers,
                                 HpShark::RefinementWorkspace &workspace,
                                 bool gpuAvailable,
                                 FeatureFinderHierarchicalState &state,
                                 FeatureFinderHierarchicalStats &stats,
                                 FeatureFinderPassWork &work,
                                 FeatureFinderCheckpointSavePolicy policy,
                                 bool &small)
{
    auto &data = state.Data;
    auto &point = state.Point;
    const bool check = state.Pass == FeatureFinderHierarchicalPass::Validation;
    const auto width = state.Full;
    stats.MaxBits = width;
    stats.MinBits = stats.MinBits ? std::min(stats.MinBits, width) : width;
    const auto processors = Platform::LogicalProcessorCount();
    ScopedMpirTemporaries<mpf_complex, 3> values(width);
    auto &[parameter, z, d] = values.Operands();
    mpf_set(parameter.re, data.centerReal.backend());
    mpf_set(parameter.im, data.centerImag.backend());
    mpf_set(z.re, point.Z.Center.Real());
    mpf_set(z.im, point.Z.Center.Imag());
    mpf_set(d.re, point.D.Center.Real());
    mpf_set(d.im, point.D.Center.Imag());
    HDRFloat<double> qx{point.Q.Center.Real()}, qy{point.Q.Center.Imag()};
    const auto publish = [&](uint64_t index) {
        data.innerIteration = index;
        point.Z.Assign(z.re, z.im, {});
        point.D.Assign(d.re, d.im, {});
        if (check) {
            // A validation checkpoint can only resume validation, even
            // when a different engine continues the next divisor span.
            // Its decision and any correction depend on Z and D alone.
            point.Q.Set(0);
        } else {
            qx.StoreToMpf(point.Q.Center.Real());
            qy.StoreToMpf(point.Q.Center.Imag());
            point.Q.Error = {};
        }
    };
    auto save = [&](uint64_t index) {
        publish(index);
        WriteFeatureFinderHierarchicalState(state, policy);
    };
    const auto progress =
        +[](uint64_t index, void *ctx) { (*static_cast<decltype(save) *>(ctx))(index); };

    for (const auto end : FeatureValidationBoundaries(data.period, check)) {
        if (FeatureRefinementCancelled())
            return FeatureFinderPassResult::Cancelled;
        // A positive resume must have already checked every earlier
        // divisor. An abort exactly at a boundary still owes that check.
        if (end < data.innerIteration) {
            if (check && end > state.CheckedThrough)
                return FeatureFinderPassResult::Rejected;
            continue;
        }
        if (end > data.innerIteration) {
            const auto start = data.innerIteration;
            const auto engine = SelectFeatureFinderHierarchicalBackend(
                state.Choice, data.period, end - start, width, gpuAvailable, processors);
            auto actual = engine;
            const auto report = policy == FeatureFinderCheckpointSavePolicy::Save ? progress : nullptr;
            const auto done = check && engine == FeatureFinderBackend::CpuST
                                  ? EvaluateFeatureFinderValidationST(
                                        parameter, end, z, d, width, start, report, &save)
                                  : EvaluateCriticalOrbitAndDerivsTracked(workers,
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
                                                                          report,
                                                                          &save,
                                                                          actual);
            work.Count(stats, actual, start, done);
            if (check)
                stats.ValidationSteps += done - start;
            if (done != end || FeatureRefinementCancelled()) {
                if (done >= start && done <= end)
                    publish(done);
                return FeatureRefinementCancelled() ? FeatureFinderPassResult::Cancelled
                                                    : FeatureFinderPassResult::Rejected;
            }
            // A stop can arrive between two divisor checks. Advance the
            // saved index together with its jet, even when this boundary
            // is too short to trigger the periodic progress callback.
            publish(done);
        }
        const bool zero = !mpf_sgn(z.re) && !mpf_sgn(z.im);
        const bool singular = !mpf_sgn(d.re) && !mpf_sgn(d.im);
        small = HasSmallFeatureResidual(z, d, static_cast<uint32_t>(data.coordBits), width);
        if (end == data.period) {
            if (singular)
                return FeatureFinderPassResult::Rejected;
        } else {
            if (small || zero) {
                Log::LogLine(__FILE__, __LINE__)
                    << "Hierarchical Newton rejected a shorter return at " << end;
                return FeatureFinderPassResult::Rejected;
            }
            ++stats.CheckedDivisors;
            state.CheckedThrough = end;
        }
    }
    return FeatureRefinementCancelled() ? FeatureFinderPassResult::Cancelled
                                        : FeatureFinderPassResult::Done;
}

uint32_t
FeatureFinderCorrectionGoal(uint32_t bits, int64_t estimate)
{
    // A correction accurate to a few extra limbs normally allows the
    // next pass to refine it. The goal alone never decides convergence.
    constexpr int64_t reserve = GMP_NUMB_BITS;
    return static_cast<uint32_t>(std::min<int64_t>(bits, std::max<int64_t>(0, estimate) + reserve));
}

bool
MatchesFeatureFinderCandidate(const FeatureFinderCheckpointData &a, const FeatureFinderCheckpointData &b)
{
    return a.period == b.period && a.coordBits == b.coordBits && a.scaleExp2 == b.scaleExp2 &&
           a.seedReal == b.seedReal && a.seedImag == b.seedImag && a.sqrRadius == b.sqrRadius;
}

std::unique_ptr<FeatureFinderHierarchicalState>
InitializeFeatureFinderSolve(const PeriodicPointCandidate &candidate,
                             const FeatureSummary &feature,
                             FeatureFinderHierarchicalStats &stats)
{
    const auto bits = static_cast<uint32_t>(candidate.mpfPrecBits);
    auto state = std::make_unique<FeatureFinderHierarchicalState>(bits, stats.Choice);
    auto &data = state->Data;
    data.period = candidate.period;
    data.scaleExp2 = candidate.scaleExp2_for_mpf;
    data.numIterationsAtFind = feature.GetNumIterationsAtFind();
    data.seedReal.setFrom(candidate.cX_hp);
    data.seedImag.setFrom(candidate.cY_hp);
    data.sqrRadius.setFrom(candidate.sqrRadius_hp);
    data.intrinsicRadius.setFrom(feature.GetIntrinsicRadius());
    data.centerReal.setFrom(data.seedReal);
    data.centerImag.setFrom(data.seedImag);
    // A seed already halfway to the requested absolute precision can
    // consume the remaining bits in one Newton correction. In that case
    // a low-order first fit may force a completely avoidable retry.
    const auto estimate = std::max<int64_t>(0, -int64_t(data.scaleExp2));
    // If the seed is already beyond the largest coefficient grid, a
    // first low-order map is unlikely to survive another correction.
    // Budget up to the quadratic prediction rather than limiting the
    // next residual to the precision of this pass plus one guard limb.
    const auto prediction =
        estimate > HpShark::DirectConvolution::Policy::AutoMinimumBits ? 2 * estimate : estimate;
    state->Goal = 2 * estimate >= bits ? bits : FeatureFinderCorrectionGoal(bits, prediction);
    // The finder estimates a feature scale from 1/|Zcoeff * D|, which
    // often behaves like 1/|D|^2. The seed itself can be much less
    // accurate. If |Z| is about 2^-r and |D| about 2^s, one step is
    // about 2^-(s+r) and the quadratic residual in parameter units is
    // about 2^-(s+2r). Avoid spending the full feature scale on each
    // early pass. A bare seed has no residual. Once the estimated
    // slope alone exceeds the mixed polynomial grid, starting every
    // pass at the final goal prevents both early precision reductions
    // and reuse. Give this seed zero predicted residual bits, keeping
    // one guard limb as usual. A very close seed can still require
    // a fresh full-goal evaluation through the normal retry path.
    // At intermediate widths the first-pass training floor prevents
    // shrinking the arithmetic. Keep the larger goal there for a reusable
    // bivariate fit. On short operands a smaller goal can unlock the
    // first return and the planner can still buy the full triangle.
    // This is only a starting bid. The correction, retry and independent
    // guarded scan below never treat the search arithmetic as evidence.
    const auto residual = candidate.residual2;
    const auto slope = (estimate + 1) / 2;
    const bool observed = std::isfinite(residual.getMantissa()) && residual.getMantissa() > 0;
    const bool wideSeed = residual.getMantissa() == 0 &&
                          slope > HpShark::FeatureFinderFitDigit::MaxBits &&
                          data.period >= 2 * MinimumReturnMapBlock;
    if ((state->Full > HpShark::DirectConvolution::Policy::AutoMinimumBits ||
         state->Full <= FeatureFinderFitWorkspace::ShortBits) &&
        estimate > 0 && (observed || wideSeed)) {
        const auto twiceGain = observed ? std::max<int64_t>(0, -int64_t(residual.getExp())) : 0;
        state->Goal = std::min(state->Goal, FeatureFinderCorrectionGoal(bits, slope + twiceGain));
    }
    if (std::filesystem::exists(FeatureFinderHierarchicalCheckpointFor(stats.Choice))) {
        auto saved = LoadFeatureFinderHierarchicalState(stats.Choice);
        if (!saved) {
            Log::LogLine(__FILE__, __LINE__)
                << "Invalid hierarchical Newton checkpoint, file preserved.";
            return {};
        }
        if (MatchesFeatureFinderCandidate(data, saved->Data)) {
            stats.Resumed = true;
            return saved;
        }
    }
    return state;
}

} // namespace

namespace {

enum class FeatureFinderCorrection { Continue, Check, Retry };

// The tolerance is measured against the correction actually applied at
// the requested coordinate width. A small numerator error alone is
// uninformative when the derivative disk reaches the origin.
class FeatureFinderCorrector {
public:
    explicit FeatureFinderCorrector(uint32_t width)
        : Math(width), Numerator(width), Denominator(width), A(width), B(width), Step(width),
          Position(width), Proposed(width), Stored(width), Applied(width), Defect(width)
    {
    }

    FeatureFinderCorrection
    Update(FeatureFinderHierarchicalState &state, FeatureFinderHierarchicalStats &stats, bool ordinary)
    {
        const auto &point = state.Point;
        auto &data = state.Data;
        const auto bits = static_cast<uint32_t>(data.coordBits);
        const auto unit = ReturnMapErrorBound::PowerOfTwo(-int64_t(bits));
        int64_t slope{};
        if (!FeatureFinderDerivativeMath::Divisor(point.D, slope))
            return FeatureFinderCorrection::Retry;
        // rho = |Z Q| / |D|^2. The numerical Halley gate also requires
        // that the computed denominator disk explicitly excludes zero.
        const auto rho = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Multiply(point.Z.Upper(), point.Q.Upper()), -2 * slope);
        constexpr int64_t halleyLimit = -6;
        bool halley = !ordinary &&
                      ReturnMapErrorBound::Less(rho, ReturnMapErrorBound::PowerOfTwo(halleyLimit)) &&
                      Halley(point) && Accurate(unit);
        if (!halley && !Math.Divide(Step, point.Z, point.D))
            return FeatureFinderCorrection::Retry;
        const auto size = Step.Upper();
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical Newton correction " << data.iteration
            << (ordinary ? " (ordinary)"
                : halley ? " (Halley)"
                         : " (Newton)")
            << " goal " << state.Goal << " bits, log2 |step| <= " << size.Log2()
            << ", log2 error <= " << Step.Error.Log2() << ", log2 |Z| <= " << point.Z.Upper().Log2()
            << ", log2 |D| <= " << point.D.Upper().Log2();
        if (!size.IsFinite())
            return FeatureFinderCorrection::Retry;
        // In validation the independent squared-norm test already failed.
        // If the two rounded tests disagree at the threshold, repeating
        // the same scan without changing c cannot resolve the ambiguity.
        if (ReturnMapErrorBound::Less(size, unit)) {
            Applied.Set(0);
            return state.Pass == FeatureFinderHierarchicalPass::Validation
                       ? FeatureFinderCorrection::Retry
                       : FeatureFinderCorrection::Check;
        }
        if (!ordinary && !Accurate(unit))
            return FeatureFinderCorrection::Retry;
        if (data.iteration >= MaxFeatureFinderHierarchicalCorrections)
            return FeatureFinderCorrection::Retry;

        Position.Assign(data.centerReal.backend(), data.centerImag.backend(), {});
        FeatureFinderDerivativeMath::Difference(Proposed, Position, Step);
        if (!WithinFeatureSearchRadius(data, Proposed.Center.Real(), Proposed.Center.Imag(), state.Full))
            return FeatureFinderCorrection::Retry;

        // Deliberately round once onto the same grid used in FeatureSummary.
        // The dyadic read back from that grid defines the applied update.
        HighPrecision x{HighPrecision::SetPrecision::True, bits};
        HighPrecision y{HighPrecision::SetPrecision::True, bits};
        x.SetFromMpf(Proposed.Center.Real());
        y.SetFromMpf(Proposed.Center.Imag());
        if (!WithinFeatureSearchRadius(data, x.backend(), y.backend(), state.Full))
            return FeatureFinderCorrection::Retry;
        Stored.Assign(x.backend(), y.backend(), {});
        FeatureFinderDerivativeMath::Difference(Applied, Position, Stored);
        FeatureFinderDerivativeMath::Difference(Defect, Applied, Step);
        if (ReturnMapMagnitude(Applied.Center).IsZero() ||
            (!ordinary && !ReturnMapErrorBound::Less(Defect.Upper(), Allowance(unit))))
            return FeatureFinderCorrection::Retry;

        data.centerReal = std::move(x);
        data.centerImag = std::move(y);
        ++data.iteration;
        if (halley)
            ++stats.HalleySteps;
        else
            ++stats.NewtonSteps;

        // A failed independent scan made a Newton correction at full
        // precision. Always scan its new coordinate again from zero.
        // No curvature estimate is required, even for resumed scans.
        if (state.Pass == FeatureFinderHierarchicalPass::Validation)
            return FeatureFinderCorrection::Check;

        // Local curvature is a forecast, never a convergence theorem.
        // Failure of the forecast just requests another full evaluation.
        const auto second = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Square(size), point.Q.Upper()), -slope);
        const auto next = ReturnMapErrorBound::Add(Defect.Upper(), second);
        const int64_t useful =
            next.IsZero() ? bits : std::max(-next.BinaryExponent(), -size.BinaryExponent());
        // The next step may be as small as 2^-useful. Its quadratic
        // residual is on the scale |Q/D| * 2^(-2*useful). Reserving
        // only "useful" bits here would cap progress at the guard width
        // per pass even deep inside a basin of quadratic convergence.
        // This affects scheduling only. Always charge the true applied
        // correction and re-evaluate the candidate before publication.
        const auto curvature = point.Q.Upper();
        const auto predicted =
            curvature.IsZero() ? int64_t(bits) : 2 * useful - (curvature.BinaryExponent() - slope);
        state.Goal =
            std::max(state.Goal, FeatureFinderCorrectionGoal(bits, std::max(useful, predicted)));
        // A slope error is multiplied by the next displacement in the
        // Newton residual. If that displacement costs n bits, a t-bit
        // correction asks for t-n relative bits of slope. In particular a
        // tiny value remainder alone does not justify dropping mixed terms.
        // The actual quotient and the stored displacement are checked above.
        const auto incoming = static_cast<uint32_t>(std::clamp<int64_t>(useful, 0, state.Goal));
        state.SlopeGoal = state.Goal - incoming;
        // When the applied step still costs more than a target unit,
        // a small curvature term alone can send an unfinished solve
        // through two scans. Keep using the available maps until the
        // combined forecast fits. An ordinary recovery has no reusable
        // maps and retains the guard-limb transition to the scan.
        // Only the final proof or an independent scan can publish.
        const auto close = ordinary ? ReturnMapErrorBound::ScaleByPowerOfTwo(unit, GMP_NUMB_BITS) : unit;
        return (ReturnMapErrorBound::Less(second, unit) && ReturnMapErrorBound::Less(next, close))
                   ? FeatureFinderCorrection::Check
                   : FeatureFinderCorrection::Continue;
    }

    bool
    ProvesStoredResidual(const FeatureFinderHierarchicalState &state,
                         const FeatureFinderHierarchicalMaps &maps)
    {
        // Applied is the old position minus the rounded stored position.
        // A rejected proposal never reaches this check. Re-evaluate the
        // linear residual for that dyadic step even when Halley was used.
        int64_t floor{};
        if (!FeatureFinderDerivativeMath::Divisor(state.Point.D, floor))
            return false;
        Math.Multiply(A, state.Point.D, Applied);
        FeatureFinderDerivativeMath::Difference(B, state.Point.Z, A);
        return maps.CoversCorrection(
            static_cast<uint32_t>(state.Data.coordBits), Applied.Upper(), B.Upper(), floor);
    }

private:
    bool
    Halley(const FeatureFinderJet &point)
    {
        Math.Multiply(A, point.D, point.D);
        FeatureFinderDerivativeMath::Add(B, A, A);
        Math.Multiply(A, point.Z, point.Q);
        FeatureFinderDerivativeMath::Difference(Denominator, B, A);
        Math.Multiply(A, point.Z, point.D);
        FeatureFinderDerivativeMath::Add(Numerator, A, A);
        return Math.Divide(Step, Numerator, Denominator);
    }

    ReturnMapErrorBound
    Allowance(ReturnMapErrorBound unit) const
    {
        // Use sixteen relative bits with a floor of one absolute P-bit
        // unit. Use a lower bound for the relative tolerance, so no
        // upward-rounded estimate inflates the relative allowance.
        constexpr int64_t relativeBits = 16;
        int64_t power{};
        if (!FeatureFinderDerivativeMath::Divisor(Step, power))
            return unit;
        const auto relative = ReturnMapErrorBound::PowerOfTwo(power - relativeBits);
        return ReturnMapErrorBound::Less(unit, relative) ? relative : unit;
    }
    bool
    Accurate(ReturnMapErrorBound unit) const
    {
        return ReturnMapErrorBound::Less(Step.Error, Allowance(unit));
    }

    FeatureFinderDerivativeMath Math;
    FeatureFinderComplexDisk Numerator, Denominator, A, B, Step;
    FeatureFinderComplexDisk Position, Proposed, Stored, Applied, Defect;
};

} // namespace

FeatureFinderHierarchical::FeatureFinderHierarchical(Platform::TaskWorkers &workers,
                                                     FeatureFinderBackend choice,
                                                     bool gpuAvailable,
                                                     FeatureFinderCheckpointSavePolicy savePolicy)
    : m_Workers(workers), m_Backend(choice), m_GpuAvailable(gpuAvailable), m_SavePolicy(savePolicy)
{
}

bool
FeatureFinderHierarchical::RefineHierarchicalCandidate(FeatureSummary &feature) const
{
    // Always solve the candidate owned by the destination. A checked result
    // may be reused only with the same engine selection.
    const auto *selected = feature.GetCandidate();
    if (!selected || !IsHierarchicalFeatureFinderBackend(m_Backend) || FeatureRefinementCancelled())
        return false;
    if (feature.IsHierarchical() && feature.GetHierarchicalStats()->Choice == m_Backend) {
        Log::LogLine(__FILE__, __LINE__)
            << "Reusing " << FeatureFinderBackendName(m_Backend) << " validated Newton result.";
        return true;
    }
    const auto &candidate = *selected;
    FeatureFinderHierarchicalStats stats{};
    auto savePolicy = m_SavePolicy;
    const bool study = Platform::EnvironmentVariable("FS_NEWTON_STUDY").has_value();
    const auto started =
        study ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool firstCorrection = true;
    if (!candidate.period || !candidate.mpfPrecBits ||
        candidate.mpfPrecBits > FractalLimits::MaxPrecisionBits ||
        mpf_sgn(candidate.sqrRadius_hp.backend()) <= 0)
        return false;
    // Pinning covers retries and the final guarded scan. Reject a width
    // the selected product cannot finish before touching its checkpoint.
    stats.Choice = m_Backend;
    if (IsGpuFeatureFinderBackend(m_Backend)) {
        const auto full = RoundToMpirLimbBits(static_cast<uint32_t>(candidate.mpfPrecBits) +
                                              FeatureFinderHierarchicalGuardBits);
        const auto capacity = m_Backend == FeatureFinderBackend::HierarchicalGpuDirect
                                  ? HpShark::DirectConvolution::MaxActive
                                  : HpShark::MaxSupportedLimbCount;
        if (!m_GpuAvailable || full > capacity * 32u) {
            Log::LogLine(__FILE__, __LINE__)
                << FeatureFinderBackendName(m_Backend) << " requires CUDA and at most " << capacity * 32u
                << " guarded bits (requested " << full << ").";
            return false;
        }
    }
    auto owner = InitializeFeatureFinderSolve(candidate, feature, stats);
    if (!owner)
        return false;
    auto &state = *owner;
    auto &data = state.Data;
    if (!WithinFeatureSearchRadius(
            data, data.centerReal.backend(), data.centerImag.backend(), state.Full))
        return false;
    stats.Period = data.period;
    stats.GoalBits = data.coordBits;
    stats.ResumedAt = data.innerIteration;
    Log::LogLine(__FILE__, __LINE__)
        << "Newton refinement " << FeatureFinderBackendName(m_Backend) << ", " << data.coordBits
        << " target / " << state.Full << " guarded bits, "
        << (stats.Resumed ? "resuming " : "fresh, checkpoint ")
        << FeatureFinderHierarchicalCheckpointFor(m_Backend);
    const bool completedFile = state.Pass == FeatureFinderHierarchicalPass::Complete;
    if (completedFile) {
        savePolicy = FeatureFinderCheckpointSavePolicy::PreserveExisting;
        state.Start(FeatureFinderHierarchicalPass::Validation);
    }

    FeatureFinderHierarchicalMaps maps(state.Full, data.period, m_Workers, m_GpuAvailable, stats);
    FeatureFinderCorrector corrector(state.Full);
    HpShark::RefinementWorkspace workspace;
    FeatureFinderPassWork work{};
    work.HighWater = stats.ResumedAt;
    // A retry is still part of the same parameter evaluation. Track
    // restarts separately so a failed fit cannot inflate the baseline.
    auto lastParameter = std::numeric_limits<uint64_t>::max();
    const auto publish = [&] {
        if (!WithinFeatureSearchRadius(
                data, data.centerReal.backend(), data.centerImag.backend(), state.Full))
            return false;
        state.Start(FeatureFinderHierarchicalPass::Complete);
        WriteFeatureFinderHierarchicalState(state, savePolicy);
        if (FeatureRefinementCancelled())
            return false;
        feature.SetFound(data.centerReal,
                         data.centerImag,
                         data.period,
                         feature.GetResidual2(),
                         feature.GetIntrinsicRadius());
        feature.SetHierarchical(stats);
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical Newton accepted period " << data.period
            << (stats.BoundedValidation ? " by bounded validation, " : " after a guarded scan, ")
            << state.Full << " guarded bits, " << stats.CpuSteps - stats.MtSteps << " CPU ST / "
            << stats.MtSteps << " CPU MT / " << stats.DirectSteps << " Direct / " << stats.NttSteps
            << " NTT including " << stats.ValidationSteps << " validation steps, " << stats.Skipped
            << " skipped in " << stats.Jumps << " jumps (" << stats.PolynomialJumps << " polynomial, "
            << stats.InterpolationJumps << " interpolation, " << stats.ShiftedJumps << " shifted), "
            << stats.ReplayedSteps << " replayed, fitting " << stats.FitNanoseconds / 1.e6 << " ms.";
        if (Platform::EnvironmentVariable("FS_NEWTON_STUDY"))
            Log::LogLine(__FILE__, __LINE__)
                << "Hierarchical Newton preparation: " << stats.TrainingSteps << " training steps ("
                << stats.TrainingProducts << " CPU products), " << stats.SharedCoefficientRows
                << " reused coefficient rows, " << stats.SharedFits << " shared fits, "
                << stats.PromotedFits << " promoted, " << stats.DegreeUpgrades << " degree upgrades, "
                << stats.DeferredFits << " deferred, peak fit threads=" << stats.MaxFitThreads << ", "
                << stats.CpuFitPieces << " CPU / " << stats.DeviceFitPieces << " CUDA pieces ("
                << stats.DeviceFitRows << " CUDA rows), " << stats.JoinProducts << " CPU join products, "
                << stats.DeviceFitJoins << " CUDA joins in " << stats.DeviceFitRounds << " rounds, "
                << stats.FitFallbacks << " fit fallbacks, expanded " << stats.ExpandedInteriors << " of "
                << stats.DeferredInteriors << " deferred interiors, " << stats.TableDivisions
                << " table divisions, " << stats.DeferredTables << " tables deferred, peak "
                << stats.MaxNodes << " table nodes.";
        return true;
    };
    while (!FeatureRefinementCancelled()) {
        const bool check = state.Pass == FeatureFinderHierarchicalPass::Validation;
        const bool plain = check || state.Pass == FeatureFinderHierarchicalPass::Ordinary;
        if (check)
            ++stats.ValidationPasses;
        else if (lastParameter != data.iteration) {
            ++stats.MainPasses;
            lastParameter = data.iteration;
        }
        bool small = false;
        const auto pass =
            plain ? EvaluateFeatureFinderGuardedPass(
                        m_Workers, workspace, m_GpuAvailable, state, stats, work, savePolicy, small)
                  : EvaluateFeatureFinderMappedPass(
                        m_Workers, m_GpuAvailable, state, maps, stats, work, savePolicy);
        if (pass == FeatureFinderPassResult::Cancelled ||
            (FeatureRefinementCancelled() && pass == FeatureFinderPassResult::Done)) {
            WriteFeatureFinderHierarchicalState(state, savePolicy);
            return false;
        }
        if (pass == FeatureFinderPassResult::Rejected || FeatureRefinementCancelled())
            return false;
        if (check && small)
            return publish();
        if (completedFile)
            return false;

        const auto decision = pass == FeatureFinderPassResult::Retry
                                  ? FeatureFinderCorrection::Retry
                                  : corrector.Update(state, stats, plain);
        if (decision == FeatureFinderCorrection::Retry) {
            // Retry graph is acyclic per parameter. A failed translation
            // gets one fresh family. A late failure gets one local restore.
            // Any remaining uncertainty uses the ordinary guarded orbit.
            if (plain || data.iteration >= MaxFeatureFinderHierarchicalCorrections)
                return false;
            Log::LogLine(__FILE__, __LINE__)
                << "Hierarchical Newton retry after " << data.innerIteration << " steps, "
                << work.Accepted.Skipped << " speculative, goal " << state.Goal << ", degree "
                << stats.MaxDegree << ", nodes " << stats.MaxNodes << ", resume at "
                << (state.HasSafe ? state.SafeIndex : 0);
            if (state.HasSafe) {
                state.Restore();
                work.Accepted = work.Safe;
                ++stats.Restores;
            } else if (work.UsedPrevious || state.Goal < data.coordBits) {
                // A seed can be much closer to a center than the search
                // radius predicts. Try the full target exactly once.
                state.Goal = static_cast<uint32_t>(data.coordBits);
                state.Start(FeatureFinderHierarchicalPass::Rebuilt);
                work.Accepted = work.Safe = {};
                work.UsedPrevious = false;
                ++stats.FreshPasses;
            } else {
                state.Start(FeatureFinderHierarchicalPass::Ordinary);
                work.Accepted = work.Safe = {};
                ++stats.FreshPasses;
            }
            WriteFeatureFinderHierarchicalState(state, savePolicy);
            continue;
        }

        // Include failed fits and retries in latency. The first logged proposal
        // can be rejected, so take the measurement after accepting the pass.
        if (study && firstCorrection) {
            const auto elapsed = std::chrono::steady_clock::now() - started;
            Log::LogLine(__FILE__, __LINE__)
                << "Hierarchical Newton first correction us="
                << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            firstCorrection = false;
        }
        if (study)
            Log::LogLine(__FILE__, __LINE__)
                << "Hierarchical Newton accepted pass, " << work.Accepted.Skipped << " skipped in "
                << work.Accepted.Jumps << " jumps, " << work.Accepted.Shifted
                << " with an earlier parameter";
        work.Accepted.Commit(stats);
        work = {};
        // A continuous pass may discharge the final check *at the
        // stored coordinate*. Resumes, failed bounds and ordinary
        // retries still take the independent full-width scan.
        if (decision == FeatureFinderCorrection::Check &&
            (state.Pass == FeatureFinderHierarchicalPass::Mapped ||
             state.Pass == FeatureFinderHierarchicalPass::Rebuilt) &&
            corrector.ProvesStoredResidual(state, maps)) {
            stats.BoundedValidation = true;
            return publish();
        }
        // No speculative endpoint or derivative can feed the final scan.
        // A correction made during that scan requires another scan at the
        // newly stored coordinate, including all its proper divisors.
        state.Start(check || decision == FeatureFinderCorrection::Check
                        ? FeatureFinderHierarchicalPass::Validation
                        : FeatureFinderHierarchicalPass::Mapped);
        WriteFeatureFinderHierarchicalState(state, savePolicy);
    }
    return false;
}

} // namespace FractalShark
