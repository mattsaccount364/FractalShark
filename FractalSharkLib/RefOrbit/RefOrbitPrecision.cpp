#include "stdafx.h"

#include "RefOrbit/RefOrbitPrecision.h"
#include "RefOrbit/RefOrbitPublication.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>

#ifdef _MSC_VER
#pragma float_control(precise, on, push)
#endif

namespace FractalShark {
namespace {

constexpr double ScheduleGuardBits = 112.0;
constexpr mp_bitcnt_t ScheduleTierCount = 64;
constexpr mp_bitcnt_t CertificationBits = 256;
constexpr mp_bitcnt_t GapGuardLimbs = 2;
constexpr int FastCertificateTailBits = 32;
constexpr int DoubleSignificandBits = std::numeric_limits<double>::digits;
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::radix == 2 &&
              std::numeric_limits<double>::digits == 53);

bool
CertifiesNearest(RefOrbitSampleFormat format)
{
    return format == RefOrbitSampleFormat::Native64 || format == RefOrbitSampleFormat::Hdr64;
}

bool
SupportsConversion(mpf_srcptr value, int64_t exponent, RefOrbitSampleFormat format)
{
    // Native subnormals/overflow and HDR exponent overflow retain their existing
    // unsupported status, even when dynamic and fixed states are exactly equal.
    return exponent >= std::numeric_limits<int32_t>::min() &&
           exponent <= std::numeric_limits<int32_t>::max() &&
           ((format == RefOrbitSampleFormat::Hdr64 || format == RefOrbitSampleFormat::Hdr32) ||
            value->_mp_size == 0 ||
            (exponent >= std::numeric_limits<double>::min_exponent &&
             exponent <= std::numeric_limits<double>::max_exponent));
}

ReturnMapErrorBound
MpfMagnitudeUpper(mpf_srcptr value)
{
    // Exact zero must remain zero in differential accounting. The scheduling
    // estimate deliberately retains its existing conversion/rounding behavior.
    return value->_mp_size == 0 ? ReturnMapErrorBound{} : ReturnMapErrorBound::FromMpfUpper(value);
}

} // namespace

RefOrbitPrecisionSchedule::RefOrbitPrecisionSchedule(mp_bitcnt_t fullBits,
                                                     mpf_srcptr copiedCx,
                                                     mpf_srcptr copiedCy)
    : m_FullBits(fullBits),
      m_Quantum(std::max(mp_bitcnt_t{GMP_NUMB_BITS},
                         fullBits / (ScheduleTierCount * GMP_NUMB_BITS) * GMP_NUMB_BITS)),
      m_CScale(ReturnMapErrorBound::Norm(ReturnMapErrorBound::FromMpfUpper(copiedCx),
                                         ReturnMapErrorBound::FromMpfUpper(copiedCy))),
      m_FixedCoordinateScale(
          ReturnMapErrorBound::Norm(MpfMagnitudeUpper(copiedCx), MpfMagnitudeUpper(copiedCy))),
      m_RealAxis(copiedCy->_mp_size == 0), m_Boundary(CertificationBits),
      m_Gap(fullBits + GapGuardLimbs * GMP_NUMB_BITS)
{
    assert(fullBits >= GMP_NUMB_BITS && fullBits % GMP_NUMB_BITS == 0);
    m_Stats.FullBits = fullBits;
    m_Stats.MinimumBits = fullBits;
    // A bin boundary differs from the state's limb exponent by at most one.
    // Two extra limbs cover that alignment and the state's stored guard limb,
    // allowing exact gap subtraction even when only bits 100,000 places down differ.
}

RefOrbitPrecisionSchedule::~RefOrbitPrecisionSchedule() = default;

// Independent RAII members also release the first allocation if initializing the
// second scratch value fails, before the caller shuts down bounded allocator TLS.
mp_bitcnt_t
RefOrbitPrecisionSchedule::BeginStep(mpf_srcptr x, mpf_srcptr y, bool allowReduction)
{
    if (m_DiagnosticCapture) {
        m_StepDiagnostics = {};
        m_StepDiagnostics.InputError = m_Error;
    }
    // Evaluate 2*Z*D+1 with one shared exponent per complex number. This tracker
    // only proposes work; dropping a very small aligned term never certifies a sample.
    constexpr int MaximumAlignment =
        -std::numeric_limits<double>::min_exponent + std::numeric_limits<double>::digits;
    const auto z = HDRFloatComplex<double, int64_t>::FromMpfAligned(x, y);
    const auto product = z * m_Derivative;
    double nextX = 2.0 * product.getRe().getMantissa();
    double nextY = 2.0 * product.getIm().getMantissa();
    int64_t nextExponent = product.getExp();
    const double productNorm = std::max(std::abs(nextX), std::abs(nextY));
    if (productNorm != 0.0 && std::isfinite(productNorm)) {
        int shift;
        std::frexp(productNorm, &shift);
        nextX = std::ldexp(nextX, -shift);
        nextY = std::ldexp(nextY, -shift);
        nextExponent += shift;
    }
    if (productNorm == 0.0 || nextExponent < -MaximumAlignment) {
        nextX = 1.0;
        nextY = 0.0;
        nextExponent = 0;
    } else if (nextExponent < 0) {
        nextX = std::ldexp(nextX, static_cast<int>(nextExponent)) + 1.0;
        nextY = std::ldexp(nextY, static_cast<int>(nextExponent));
        nextExponent = 0;
    } else {
        nextX +=
            nextExponent > MaximumAlignment ? 0.0 : std::ldexp(1.0, -static_cast<int>(nextExponent));
    }
    const double nextNorm = std::max(std::abs(nextX), std::abs(nextY));
    if (nextNorm == 0.0) {
        // D can cancel to zero, but its next update must still recover D=1.
        m_Derivative = {int64_t{0}, 0.0, 0.0};
    } else if (std::isfinite(nextNorm) && std::abs(nextExponent) < ReturnMapErrorBound::ExponentLimit) {
        int shift;
        std::frexp(nextNorm, &shift);
        m_Derivative = {nextExponent + shift, std::ldexp(nextX, -shift), std::ldexp(nextY, -shift)};
    } else {
        m_Derivative = {int64_t{0}, std::numeric_limits<double>::quiet_NaN(), 0.0};
    }
    m_StepRadius = ReturnMapErrorBound::Norm(ReturnMapErrorBound::FromMpfUpper(x),
                                             ReturnMapErrorBound::FromMpfUpper(y));
    // Reuse the scheduling radius for ordinary complex states. A structural zero
    // needs no second norm: the remaining component's magnitude is its exact norm.
    m_DifferenceRadius = x->_mp_size == 0   ? MpfMagnitudeUpper(y)
                         : y->_mp_size == 0 ? MpfMagnitudeUpper(x)
                                            : m_StepRadius;
    // The infinity norm underestimates |D| by at most sqrt(2), conservatively asking
    // for up to one extra bit. This derivative is only a proposal, never the certificate.
    const double derivativeLog = std::log2(std::max(std::abs(m_Derivative.getRe().getMantissa()),
                                                    std::abs(m_Derivative.getIm().getMantissa()))) +
                                 static_cast<double>(m_Derivative.getExp());
    const double scaleLog = std::max(2.0 * m_StepRadius.Log2(), m_CScale.Log2());
    const double need = static_cast<double>(m_FullBits) + scaleLog - derivativeLog + ScheduleGuardBits;
    mp_bitcnt_t bits = m_FullBits;
    if (allowReduction && std::isfinite(need) && need < static_cast<double>(m_FullBits)) {
        const double tiers = std::ceil(std::max(static_cast<double>(GMP_NUMB_BITS), need) /
                                       static_cast<double>(m_Quantum));
        bits = std::min(m_FullBits, static_cast<mp_bitcnt_t>(tiers) * m_Quantum);
    }
    ++m_Stats.Steps;
    m_DivergenceActive = m_DivergenceActive || bits < m_FullBits;
    m_Stats.ReducedSteps += bits < m_FullBits ? 1 : 0;
    m_Stats.MinimumBits = std::min(m_Stats.MinimumBits, static_cast<uint64_t>(bits));
    m_Stats.MeanBits +=
        (static_cast<double>(bits) - m_Stats.MeanBits) / static_cast<double>(m_Stats.Steps);
    return bits;
}

void
RefOrbitPrecisionSchedule::AddStateTruncation(ReturnMapErrorBound xError, ReturnMapErrorBound yError)
{
    if (m_DiagnosticCapture) {
        m_StepDiagnostics.ClipX = xError;
        m_StepDiagnostics.ClipY = yError;
    }
    m_Error = ReturnMapErrorBound::Add(m_Error, ReturnMapErrorBound::Norm(xError, yError));
    // Also permits direct accounting of a known truncation in bound tests. A zero
    // allowance during a precision increase does not recover discarded information.
    m_DivergenceActive = m_DivergenceActive || !xError.IsZero() || !yError.IsZero();
}

ReturnMapErrorBound
RefOrbitPrecisionSchedule::FixedRoundingAllowance(ReturnMapErrorBound fixedRadius) const
{
    const auto scale = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(fixedRadius, fixedRadius),
                                                m_FixedCoordinateScale);
    if (!scale.IsFinite() || scale.IsZero()) {
        return scale;
    }
    // S=U^2+|c| covers products and coordinates of every hypothetical fixed
    // state in the current disk. All intermediate magnitudes fit below 8*S.
    // For pi>=2, q<=8*S/beta^(pi-1) makes the primitive <=4*q errors too small
    // to exhaust that slack. This uses MPIR's full limb precision pi=P/w+1.
    constexpr int IntermediateMagnitudeShift = 3;
    const auto intermediate = ReturnMapErrorBound::ScaleByPowerOfTwo(scale, IntermediateMagnitudeShift);
    if (!intermediate.IsFinite()) {
        return intermediate;
    }
    // HDR mantissas are in [1,2). K=floor(e/w)+1 therefore gives the smallest
    // strict limb-power upper bound, including exact powers and negative e.
    // No logarithm, search, or MPIR arithmetic is required in this hot path.
    const int64_t exponent = intermediate.Magnitude().getExp();
    const int64_t limbExponent = exponent / GMP_NUMB_BITS - (exponent % GMP_NUMB_BITS < 0) + 1;
    const int64_t fullLimbs = static_cast<int64_t>(m_FullBits / GMP_NUMB_BITS) + 1;
    const auto quantum = ReturnMapErrorBound::LimbPower(limbExponent - fullLimbs);
    // Real: (1+1+4+4)*q. Imaginary: (2+4+4)*q. The Euclidean local
    // residual is <=sqrt(10^2+10^2)*q<16*q. Copied coordinates are identical
    // in both trajectories, so their common copy error is not divergence.
    constexpr int LocalNormAllowanceShift = 4;
    return ReturnMapErrorBound::ScaleByPowerOfTwo(quantum, LocalNormAllowanceShift);
}

void
RefOrbitPrecisionSchedule::FinishStep(ReturnMapErrorBound localXError, ReturnMapErrorBound localYError)
{
    if (m_DiagnosticCapture) {
        m_StepDiagnostics.LocalX = localXError;
        m_StepDiagnostics.LocalY = localYError;
    }
    if (!m_DivergenceActive) {
        // Both specializations have the same inputs and operation order here.
        // Common rounding does not introduce any dynamic-minus-fixed difference.
        return;
    }
    // Validate once at the finite kernel's boundary. Nonzero input exponents are
    // bounded by L = INT64_MAX/8; nonzero intermediates stay within +/- (2*L+8).
    // Zero's sorting exponent is about -4*L, so alignment differences are at most
    // 6*L+12 and still fit int64_t. Only the final exponent needs another check.
    // An invalid term must never disappear through a zero.
    if (!m_Error.IsFinite() || !m_DifferenceRadius.IsFinite() || !localXError.IsFinite() ||
        !localYError.IsFinite()) {
        m_Error = ReturnMapErrorBound::Invalid();
        if (m_DiagnosticCapture) {
            m_StepDiagnostics.OutputError = m_Error;
        }
        return;
    }
    const auto fixedAllowance =
        FixedRoundingAllowance(ReturnMapErrorBound::Add(m_DifferenceRadius, m_Error));
    if (!fixedAllowance.IsFinite()) {
        m_Error = ReturnMapErrorBound::Invalid();
        if (m_DiagnosticCapture) {
            m_StepDiagnostics.OutputError = m_Error;
        }
        return;
    }
    // e=d-f gives eNext=2*d*e-e^2+rhoDynamic-rhoFixed. Bound both
    // residuals independently after divergence; shared-prefix rounding cancels.
    // The Euclidean disk does not amplify complex rotations spuriously.
    ReturnMapErrorBound linear, quadratic;
    m_Error = ReturnMapErrorBound::PropagateFinite(
        m_DifferenceRadius, m_Error, localXError, localYError, fixedAllowance, linear, quadratic);
    if (m_DiagnosticCapture) {
        m_StepDiagnostics.Linear = linear;
        m_StepDiagnostics.Quadratic = quadratic;
        m_StepDiagnostics.FixedRoundingAllowance = fixedAllowance;
        m_StepDiagnostics.OutputError = m_Error;
    }
}

void
RefOrbitPrecisionSchedule::ComputeStep(mpf_ptr x,
                                       mpf_ptr y,
                                       mpf_ptr xSquared,
                                       mpf_ptr ySquared,
                                       mpf_ptr cross,
                                       mpf_ptr temporary,
                                       mpf_srcptr cx,
                                       mpf_srcptr cy)
{
    // Read each bound before its operands are overwritten. All seven estimates
    // are zero or powers of two; doubling the cross-product error shifts its
    // exponent exactly rather than performing rounded bound multiplication.
    std::array<int64_t, 4> real{ReturnMapErrorBound::ProductQuantum(xSquared, 0),
                                ReturnMapErrorBound::ProductQuantum(ySquared, 0),
                                ReturnMapErrorBound::ZeroQuantum,
                                ReturnMapErrorBound::ZeroQuantum};
    std::array<int64_t, 3> imaginary{ReturnMapErrorBound::ProductQuantum(cross, 1),
                                     ReturnMapErrorBound::DoublingQuantum(cross),
                                     ReturnMapErrorBound::ZeroQuantum};
    mpf_mul_ui(cross, cross, 2);
    imaginary[2] = ReturnMapErrorBound::SumQuantum<false>(cross, cy, y);
    mpf_add(y, cross, cy);
    real[2] = ReturnMapErrorBound::SumQuantum<true>(xSquared, ySquared, temporary);
    mpf_sub(temporary, xSquared, ySquared);
    real[3] = ReturnMapErrorBound::SumQuantum<false>(temporary, cx, x);
    mpf_add(x, temporary, cx);
    if (m_DiagnosticCapture) {
        for (size_t index = 0; index < real.size(); ++index) {
            m_StepDiagnostics.PrimitiveErrors[index] = ReturnMapErrorBound::QuantumBound(real[index]);
        }
        for (size_t index = 0; index < imaginary.size(); ++index) {
            m_StepDiagnostics.PrimitiveErrors[real.size() + index] =
                ReturnMapErrorBound::QuantumBound(imaginary[index]);
        }
    }
    FinishStep(ReturnMapErrorBound::AccumulateRoundingErrors(real),
               ReturnMapErrorBound::AccumulateRoundingErrors(imaginary));
}

void
RefOrbitPrecisionSchedule::EnableDiagnosticCapture(bool enabled)
{
    m_DiagnosticCapture = enabled;
}

const RefOrbitStepDiagnostics &
RefOrbitPrecisionSchedule::GetStepDiagnostics() const
{
    return m_StepDiagnostics;
}

void
RefOrbitPrecisionSchedule::RecordCertificationStatus(CertificationRecord &record,
                                                     RefOrbitErrorBudgetStatus status)
{
    // A finite check supersedes exact checks; any failure supersedes a finite
    // record. Once a failure is observed, retain its earliest state.
    if (record.Failed || (status == RefOrbitErrorBudgetStatus::Exact &&
                          record.Status != RefOrbitErrorBudgetStatus::NotChecked)) {
        return;
    }
    record.Status = status;
    record.StateIteration = m_Stats.Steps + 1;
    record.Failed = status != RefOrbitErrorBudgetStatus::Exact;
}

void
RefOrbitPrecisionSchedule::RecordCertification(CertificationRecord &record,
                                               ReturnMapErrorBound comparison,
                                               ReturnMapErrorBound gap,
                                               int64_t componentExponent,
                                               bool passes)
{
    const auto status = !comparison.IsFinite() || !gap.IsFinite()
                            ? RefOrbitErrorBudgetStatus::InvalidBound
                        : gap.IsZero()        ? RefOrbitErrorBudgetStatus::ZeroGap
                        : comparison.IsZero() ? RefOrbitErrorBudgetStatus::Exact
                                              : RefOrbitErrorBudgetStatus::Bounded;
    if (status != RefOrbitErrorBudgetStatus::Bounded) {
        RecordCertificationStatus(record, status);
        return;
    }
    if (record.Failed) {
        return;
    }

    // Larger comparison/gap means less certification headroom. Separate exponents
    // avoid underflow at deep zooms; the quotient of normalized significands is
    // within [1/2, 2). This ranking is diagnostic only: acceptance still uses the
    // original directed bounds. Equal binary64 pressures retain the earlier state.
    auto pressure = comparison.Magnitude() / gap.Magnitude();
    pressure.Reduce();
    // A failed strict comparison always replaces an accepted record.
    if (passes && record.Status == RefOrbitErrorBudgetStatus::Bounded &&
        pressure.compareToBothPositiveReduced(record.Pressure) <= 0)
        return;
    record.Comparison = comparison;
    record.Gap = gap;
    record.ComponentExponent = componentExponent;
    record.Pressure = pressure;
    record.StateIteration = m_Stats.Steps + 1;
    record.Status = RefOrbitErrorBudgetStatus::Bounded;
    record.Failed = !passes;
}

RefOrbitPrecisionFailure
RefOrbitPrecisionSchedule::CertifyComponent(mpf_srcptr value,
                                            RefOrbitSampleFormat format,
                                            CertificationRecord &record)
{
    int64_t exponent{};
    ReturnMapErrorBound gap;
    if (TryCertifyComponentFast(value, format, m_Error, exponent, gap)) {
        if (m_Error.IsZero())
            RecordCertificationStatus(record, RefOrbitErrorBudgetStatus::Exact);
        else
            RecordCertification(record, m_Error, gap, exponent, true);
        ++m_Stats.FastCertifiedComponents;
        return RefOrbitPrecisionFailure::None;
    }
    ++m_Stats.RegularCertificationComponents;
    const auto certificate = EvaluateComponent(value, format, false, m_Error);
    if (certificate.Status != RefOrbitErrorBudgetStatus::Bounded) {
        RecordCertificationStatus(record, certificate.Status);
        return certificate.Status == RefOrbitErrorBudgetStatus::Exact ? RefOrbitPrecisionFailure::None
               : certificate.Status == RefOrbitErrorBudgetStatus::UnsupportedConversion
                   ? RefOrbitPrecisionFailure::UnsupportedConversion
                   : RefOrbitPrecisionFailure::AmbiguousSample;
    }
    for (size_t index = 0; index < certificate.GapCount; ++index) {
        const auto &boundary = certificate.Gaps[index];
        const bool passes = ReturnMapErrorBound::Less(boundary.Comparison, boundary.Gap);
        if (boundary.Gap.IsZero()) {
            RecordCertificationStatus(record, RefOrbitErrorBudgetStatus::ZeroGap);
        } else {
            RecordCertification(record, boundary.Comparison, boundary.Gap, certificate.Exponent, passes);
        }
        if (!passes) {
            return RefOrbitPrecisionFailure::AmbiguousSample;
        }
    }
    return RefOrbitPrecisionFailure::None;
}

bool
RefOrbitPrecisionSchedule::TryCertifyComponentFast(mpf_srcptr value,
                                                   RefOrbitSampleFormat format,
                                                   ReturnMapErrorBound radius,
                                                   int64_t &exponent,
                                                   ReturnMapErrorBound &gap)
{
    // The bit layout below is deliberately restricted to the supported x64 limb
    // representation. Other layouts retain the original MPIR conversion certificate.
    if constexpr (GMP_NUMB_BITS != 64 || GMP_NAIL_BITS != 0) {
        return false;
    } else {
        if (!ReturnMapErrorBound::HasBoundableExponent(value)) {
            return false;
        }
        constexpr int WordBits = std::numeric_limits<uint64_t>::digits;
        const mp_size_t size = std::abs(value->_mp_size);
        const uint64_t high = size == 0 ? 0 : static_cast<uint64_t>(value->_mp_d[size - 1]);
        const int shift = size == 0 ? 0 : std::countl_zero(high);
        // ReturnMapErrorBound::HasBoundableExponent leaves enough int64_t room for normalization and
        // the additional 85-bit shift, even at the supported exponent endpoints.
        exponent = size == 0 ? 0 : static_cast<int64_t>(value->_mp_exp) * WordBits - shift;
        if (!SupportsConversion(value, exponent, format)) {
            return false;
        }
        // Preserve conversion restrictions even when the state has exact zero
        // error. Such supported checks need neither gap extraction nor MPIR calls.
        if (radius.IsZero())
            return true;
        if (size == 0) {
            return false;
        }
        const uint64_t middle = size > 1 ? static_cast<uint64_t>(value->_mp_d[size - 2]) : 0;
        const uint64_t low = size > 2 ? static_cast<uint64_t>(value->_mp_d[size - 3]) : 0;
        uint64_t normalizedHigh = high;
        uint64_t normalizedLow = middle;
        if (shift != 0) {
            normalizedHigh = (high << shift) | (middle >> (WordBits - shift));
            normalizedLow = (middle << shift) | (low >> (WordBits - shift));
        }
        // After normalization, 11 discarded bits remain in the first word and
        // 21 more come from the second. The cast discards the retained 53 bits.
        constexpr int TailBitsInHigh = WordBits - DoubleSignificandBits;
        constexpr int TailBitsInLow = FastCertificateTailBits - TailBitsInHigh;
        const auto tail = static_cast<uint32_t>((normalizedHigh << TailBitsInLow) |
                                                (normalizedLow >> (WordBits - TailBitsInLow)));
        // Binary64 publication adds the midpoint to the two control
        // boundaries. Select its half-cell without changing the quantum.
        constexpr uint32_t full = std::numeric_limits<uint32_t>::max();
        const uint32_t mask = CertifiesNearest(format) ? full >> 1 : full;
        const uint32_t local = tail & mask;
        const uint32_t coefficient = std::min(local, mask - local);
        if (coefficient == 0) {
            return false;
        }
        // If U=2^(exponent-53), q=U/2^32, and t is the extracted prefix, the
        // unread tail gives t*q <= |v|-B0 < (t+1)*q. Both boundary distances
        // in the selected cell are at least min(local,mask-local)*q. That coefficient
        // converts to double exactly; HDR normalization preserves the exact dyadic
        // lower bound. Upward-rounded multiplication would be unsound here.
        // Subtract in the wide grid even for the smallest supported HDR exponent.
        const HDRFloat<double, HDROrder::Left, int64_t> distance{
            exponent - DoubleSignificandBits - FastCertificateTailBits,
            static_cast<double>(coefficient)};
        gap = ReturnMapErrorBound::FromProjection(distance);
        return ReturnMapErrorBound::Less(radius, gap);
    }
}

RefOrbitPrecisionSchedule::ComponentCertificate
RefOrbitPrecisionSchedule::EvaluateComponent(mpf_srcptr value,
                                             RefOrbitSampleFormat format,
                                             bool detailed,
                                             ReturnMapErrorBound radius)
{
    ComponentCertificate result;
    if (!ReturnMapErrorBound::HasBoundableExponent(value)) {
        result.Status = RefOrbitErrorBudgetStatus::UnsupportedConversion;
        return result;
    }
    const auto projected = HDRFloat<double, HDROrder::Left, int64_t>::FromMpfComponents(value);
    result.Exponent = projected.getExp();
    if (!SupportsConversion(value, result.Exponent, format)) {
        result.Status = RefOrbitErrorBudgetStatus::UnsupportedConversion;
        return result;
    }
    if (radius.IsZero()) {
        return result;
    }
    if (value->_mp_size == 0) {
        result.Status = RefOrbitErrorBudgetStatus::ZeroGap;
        return result;
    }
    // A control value d locates the truncation bin [d,next(d)). The
    // first discarded bit selects which side of its exact midpoint also
    // certifies publication. Positive gaps exclude a tie when E > 0.
    const bool nearest = CertifiesNearest(format);
    constexpr uint64_t half = uint64_t{1} << (RefOrbitPublication::GuardBits - 1);
    const bool upperHalf = nearest && (RefOrbitPublication::ReadLeadingBits(value).Window & half) != 0;
    const double lo = std::abs(projected.getMantissa());
    const double hi = std::nextafter(lo, std::numeric_limits<double>::infinity());
    // This descriptor borrows the input limbs. It changes only the sign and must
    // never be cleared or used as an arithmetic destination.
    __mpf_struct magnitude = *value;
    magnitude._mp_size = static_cast<decltype(magnitude._mp_size)>(std::abs(value->_mp_size));
    result.Status = RefOrbitErrorBudgetStatus::Bounded;
    for (auto &boundary : result.Gaps) {
        const bool upper = result.GapCount != 0;
        boundary.Midpoint = nearest && upper != upperHalf;
        if (boundary.Midpoint) {
            // A binary64 sum would lose the distinguishing 54th bit.
            // Reuse the gap scratch until subtraction begins.
            mpf_set_d(m_Boundary.Get(), lo);
            mpf_set_d(m_Gap.Get(), hi);
            mpf_add(m_Boundary.Get(), m_Boundary.Get(), m_Gap.Get());
            mpf_div_2exp(m_Boundary.Get(), m_Boundary.Get(), 1);
        } else {
            mpf_set_d(m_Boundary.Get(), upper ? hi : lo);
        }
        if (result.Exponent >= 0) {
            mpf_mul_2exp(m_Boundary.Get(), m_Boundary.Get(), static_cast<mp_bitcnt_t>(result.Exponent));
        } else {
            mpf_div_2exp(m_Boundary.Get(), m_Boundary.Get(), static_cast<mp_bitcnt_t>(-result.Exponent));
        }
        mpf_srcptr larger = upper ? m_Boundary.Get() : &magnitude;
        mpf_srcptr smaller = upper ? &magnitude : m_Boundary.Get();
        boundary.Rounding = ReturnMapErrorBound::SubtractError(larger, smaller, m_Gap.Get());
        mpf_sub(m_Gap.Get(), larger, smaller);
        boundary.Gap = mpf_sgn(m_Gap.Get()) > 0 ? ReturnMapErrorBound::FromMpfLower(m_Gap.Get())
                                                : ReturnMapErrorBound{};
        boundary.Comparison = ReturnMapErrorBound::Add(radius, boundary.Rounding);
        ++result.GapCount;
        // Production stops at the first rejected boundary. Diagnostic replay
        // evaluates both, but never changes records, counters, or failure history.
        if (!detailed && !ReturnMapErrorBound::Less(boundary.Comparison, boundary.Gap)) {
            break;
        }
    }
    return result;
}

bool
RefOrbitPrecisionSchedule::CertifyCoordinate(mpf_srcptr value,
                                             RefOrbitSampleFormat format,
                                             ReturnMapErrorBound radius,
                                             double &minimumHeadroom)
{
    if (!radius.IsFinite())
        return false;
    // The same 85 leading bits certify most captured and repeated
    // samples. Record a conservative margin, falling through to the
    // complete MPIR gaps whenever either boundary could be touched.
    int64_t exponent{};
    ReturnMapErrorBound gap;
    if (TryCertifyComponentFast(value, format, radius, exponent, gap)) {
        if (!radius.IsZero())
            minimumHeadroom = std::min(minimumHeadroom, gap.Log2() - radius.Log2());
        return true;
    }
    const auto component = EvaluateComponent(value, format, false, radius);
    if (component.Status == RefOrbitErrorBudgetStatus::Exact)
        return true;
    if (component.Status != RefOrbitErrorBudgetStatus::Bounded)
        return false;
    for (size_t i = 0; i < component.GapCount; ++i) {
        const auto &boundary = component.Gaps[i];
        // Logarithms are diagnostics only. Equal bounds include the
        // conversion boundary and must fail even if it rounds our way.
        if (!ReturnMapErrorBound::Less(boundary.Comparison, boundary.Gap))
            return false;
        minimumHeadroom = std::min(minimumHeadroom, boundary.Gap.Log2() - boundary.Comparison.Log2());
    }
    return true;
}

bool
RefOrbitPrecisionSchedule::CertifyDisk(mpf_srcptr x,
                                       mpf_srcptr y,
                                       RefOrbitSampleFormat format,
                                       ReturnMapErrorBound radius,
                                       double &minimumHeadroom)
{
    return CertifyCoordinate(x, format, radius, minimumHeadroom) &&
           ((m_RealAxis && mpf_sgn(y) == 0) || CertifyCoordinate(y, format, radius, minimumHeadroom));
}

bool
RefOrbitPrecisionSchedule::Certify(mpf_srcptr x, mpf_srcptr y, RefOrbitSampleFormat format)
{
    // Keep checking after a warning, but latch its original cause and state. Later
    // checks and error propagation are diagnostics and never steer the schedule.
    auto failure = RefOrbitPrecisionFailure::None;
    if (!m_Error.IsFinite()) {
        failure = RefOrbitPrecisionFailure::InvalidBound;
        RecordCertificationStatus(m_WorstReal, RefOrbitErrorBudgetStatus::InvalidBound);
        RecordCertificationStatus(m_WorstImaginary, RefOrbitErrorBudgetStatus::InvalidBound);
    } else {
        // A real coordinate has an exactly zero imaginary recurrence independently
        // of the real error disk.
        failure = CertifyComponent(x, format, m_WorstReal);
        if (failure == RefOrbitPrecisionFailure::None) {
            if (m_RealAxis && y->_mp_size == 0) {
                RecordCertificationStatus(m_WorstImaginary, RefOrbitErrorBudgetStatus::Exact);
            } else {
                failure = CertifyComponent(y, format, m_WorstImaginary);
            }
        }
    }
    if (m_Stats.Failure == RefOrbitPrecisionFailure::None && failure != RefOrbitPrecisionFailure::None) {
        m_Stats.Failure = failure;
        m_Stats.FailureIteration = m_Stats.Steps + 1;
        m_Stats.FailureWorkingBits = mpf_get_prec(x);
    }
    return failure == RefOrbitPrecisionFailure::None;
}

const RefOrbitDynamicPrecisionStats &
RefOrbitPrecisionSchedule::GetStats() const
{
    return m_Stats;
}

ReturnMapErrorBound
RefOrbitPrecisionSchedule::GetError() const
{
    return m_Error;
}

RefOrbitComponentErrorBudget
RefOrbitPrecisionSchedule::DescribeBudget(RefOrbitErrorBudgetStatus status,
                                          uint64_t stateIteration,
                                          ReturnMapErrorBound comparison,
                                          ReturnMapErrorBound gap,
                                          int64_t componentExponent) const
{
    RefOrbitComponentErrorBudget budget;
    budget.Status = status;
    budget.StateIteration = stateIteration;
    if (status == RefOrbitErrorBudgetStatus::Bounded) {
        // Cancel integer exponents before converting to double so small budgets
        // survive extreme binary scaling. Logarithms remain outside production checks.
        const int64_t baseline = componentExponent - static_cast<int64_t>(m_FullBits);
        budget.UsedBits = static_cast<double>(comparison.Magnitude().getExp() - baseline) +
                          std::log2(comparison.Magnitude().getMantissa());
        budget.MaxBits = static_cast<double>(gap.Magnitude().getExp() - baseline) +
                         std::log2(gap.Magnitude().getMantissa());
    }
    return budget;
}

RefOrbitWorstCertificationDiagnostics
RefOrbitPrecisionSchedule::DescribeWorstCertification() const
{
    const auto describe = [&](const CertificationRecord &record) {
        return DescribeBudget(record.Status,
                              record.StateIteration,
                              record.Comparison,
                              record.Gap,
                              record.ComponentExponent);
    };
    return {describe(m_WorstReal), describe(m_WorstImaginary)};
}

RefOrbitCertificationDiagnostics
RefOrbitPrecisionSchedule::DescribeCertification(mpf_srcptr x, mpf_srcptr y, RefOrbitSampleFormat format)
{
    return DescribeProjection(x, y, format, m_Error, m_Error);
}

RefOrbitCertificationDiagnostics
RefOrbitPrecisionSchedule::DescribeProjection(mpf_srcptr x,
                                              mpf_srcptr y,
                                              RefOrbitSampleFormat format,
                                              ReturnMapErrorBound xError,
                                              ReturnMapErrorBound yError)
{
    RefOrbitCertificationDiagnostics result;
    result.Real.StateIteration = result.Imaginary.StateIteration = m_Stats.Steps + 1;
    result.AccumulatedErrorBoundLog2 = std::max(xError.Log2(), yError.Log2());
    if (!xError.IsFinite() || !yError.IsFinite()) {
        result.Failure = RefOrbitPrecisionFailure::InvalidBound;
        result.HeadroomBits = std::numeric_limits<double>::quiet_NaN();
        result.Real.Status = result.Imaginary.Status = RefOrbitErrorBudgetStatus::InvalidBound;
        return result;
    }

    // Reuse the regular certificate without changing attempt state. Unlike the
    // production traversal, describe both components and both boundary distances.
    // Unsupported conversions and zero components fix the aggregate result, while
    // the other component's budget is still evaluated for diagnostic completeness.
    bool aggregateComplete = false;
    for (int component = 0; component < 2; ++component) {
        const auto radius = component == 0 ? xError : yError;
        const auto certificate = component == 1 && m_RealAxis && y->_mp_size == 0
                                     ? ComponentCertificate{}
                                     : EvaluateComponent(component == 0 ? x : y, format, true, radius);
        const char *componentName = component == 0 ? "real" : "imaginary";
        auto &budget = component == 0 ? result.Real : result.Imaginary;
        budget.Status = certificate.Status;
        if (certificate.Status == RefOrbitErrorBudgetStatus::Exact) {
            continue;
        }
        if (certificate.Status != RefOrbitErrorBudgetStatus::Bounded) {
            if (!aggregateComplete) {
                const bool unsupported =
                    certificate.Status == RefOrbitErrorBudgetStatus::UnsupportedConversion;
                result.AccumulatedErrorBoundLog2 = radius.Log2();
                result.Component = componentName;
                result.Boundary = unsupported ? "none" : "zero";
                result.Failure = unsupported ? RefOrbitPrecisionFailure::UnsupportedConversion
                                             : RefOrbitPrecisionFailure::AmbiguousSample;
                result.GapRoundingBoundLog2 = -std::numeric_limits<double>::infinity();
                result.ComparisonErrorBoundLog2 =
                    unsupported ? std::numeric_limits<double>::quiet_NaN() : radius.Log2();
                result.GapLowerBoundLog2 = result.HeadroomBits =
                    unsupported ? std::numeric_limits<double>::quiet_NaN()
                                : -std::numeric_limits<double>::infinity();
                aggregateComplete = true;
            }
            continue;
        }
        double componentHeadroom = std::numeric_limits<double>::infinity();
        for (size_t index = 0; index < certificate.GapCount; ++index) {
            const auto &boundary = certificate.Gaps[index];
            if (!aggregateComplete && !ReturnMapErrorBound::Less(boundary.Comparison, boundary.Gap)) {
                result.Failure = RefOrbitPrecisionFailure::AmbiguousSample;
            }
            const auto status = !boundary.Comparison.IsFinite() ? RefOrbitErrorBudgetStatus::InvalidBound
                                : boundary.Gap.IsZero()         ? RefOrbitErrorBudgetStatus::ZeroGap
                                                                : RefOrbitErrorBudgetStatus::Bounded;
            const double headroom = status != RefOrbitErrorBudgetStatus::Bounded
                                        ? -std::numeric_limits<double>::infinity()
                                        : static_cast<double>(boundary.Gap.Magnitude().getExp() -
                                                              boundary.Comparison.Magnitude().getExp()) +
                                              std::log2(boundary.Gap.Magnitude().getMantissa() /
                                                        boundary.Comparison.Magnitude().getMantissa());
            if (headroom < componentHeadroom) {
                componentHeadroom = headroom;
                budget = DescribeBudget(
                    status, m_Stats.Steps + 1, boundary.Comparison, boundary.Gap, certificate.Exponent);
            }
            if (!aggregateComplete && headroom < result.HeadroomBits) {
                result.AccumulatedErrorBoundLog2 = radius.Log2();
                result.Component = componentName;
                result.Boundary = boundary.Midpoint ? "rounding_midpoint"
                                  : index == 0      ? "lower_magnitude"
                                                    : "upper_magnitude";
                result.GapRoundingBoundLog2 = boundary.Rounding.Log2();
                result.ComparisonErrorBoundLog2 = boundary.Comparison.Log2();
                result.GapLowerBoundLog2 = boundary.Gap.Log2();
                result.HeadroomBits = headroom;
            }
        }
    }
    return result;
}

RefOrbitStatePrecision::RefOrbitStatePrecision(
    mpf_ptr x, mpf_ptr y, mpf_ptr xSquared, mpf_ptr ySquared, mpf_ptr cross, mpf_ptr temporary)
    : m_X(x), m_Y(y), m_WorkingPrecision({x, y, xSquared, ySquared, cross, temporary}),
      m_CurrentBits(mpf_get_prec(x))
{
}

void
RefOrbitStatePrecision::Set(mp_bitcnt_t bits, RefOrbitPrecisionSchedule &schedule)
{
    if (bits == m_CurrentBits)
        return;
    m_WorkingPrecision.SetWorkingBits(bits);
    const auto xError = ReturnMapErrorBound::CopyError(m_X, m_X);
    const auto yError = ReturnMapErrorBound::CopyError(m_Y, m_Y);
    // set_prec_raw alone preserves occupied mantissa size. Self-assignment removes
    // low limbs before the narrower worker buffers snapshot the state.
    mpf_set(m_X, m_X);
    mpf_set(m_Y, m_Y);
    schedule.AddStateTruncation(xError, yError);
    m_CurrentBits = bits;
}

} // namespace FractalShark

#ifdef _MSC_VER
#pragma float_control(pop)
#endif
