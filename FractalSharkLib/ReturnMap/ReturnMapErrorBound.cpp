#include "stdafx.h"
#include "ReturnMap/ReturnMapErrorBound.h"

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
// Reserve ample headroom for exponent additions and conversion to limb units. An
// out-of-range bound rejects the attempt rather than wrapping or underflowing to zero.
constexpr int64_t BoundExponentLimit = ReturnMapErrorBound::ExponentLimit;
constexpr int MaximumAlignment =
    -std::numeric_limits<double>::min_exponent + std::numeric_limits<double>::digits;
constexpr int WordSignShift = std::numeric_limits<uint64_t>::digits - 1;
mp_size_t
MagnitudeSize(mpf_srcptr value)
{
    return value->_mp_size < 0 ? -value->_mp_size : value->_mp_size;
}

// Local MPIR errors are either exact zero or a single binary quantum. Reserve two
// tags outside the supported exponent range; no floating-point bound is needed
// until all terms for one component have been collected.
constexpr int64_t InvalidQuantum = std::numeric_limits<int64_t>::max();

int64_t
LimbQuantum(int64_t exponent, int64_t shift)
{
    if (exponent < -BoundExponentLimit / GMP_NUMB_BITS ||
        exponent > BoundExponentLimit / GMP_NUMB_BITS) {
        return InvalidQuantum;
    }
    const int64_t bits = exponent * GMP_NUMB_BITS + shift;
    return bits < -BoundExponentLimit || bits >= BoundExponentLimit ? InvalidQuantum : bits;
}

} // namespace
bool
ReturnMapErrorBound::HasBoundableExponent(mpf_srcptr value)
{
    return value->_mp_exp >= -BoundExponentLimit / GMP_NUMB_BITS &&
           value->_mp_exp <= BoundExponentLimit / GMP_NUMB_BITS;
}

int64_t
ReturnMapErrorBound::CopyQuantum(mpf_srcptr source, mpf_srcptr destination)
{
    if (!HasBoundableExponent(source)) {
        return InvalidQuantum;
    }
    const auto retained = static_cast<mp_size_t>(destination->_mp_prec) + 1;
    return MagnitudeSize(source) <= retained
               ? ZeroQuantum
               : LimbQuantum(static_cast<int64_t>(source->_mp_exp) - retained, 0);
}

int64_t
ReturnMapErrorBound::ProductQuantum(mpf_srcptr product, int64_t shift)
{
    if (!HasBoundableExponent(product)) {
        return InvalidQuantum;
    }
    const auto retained = static_cast<mp_size_t>(product->_mp_prec) + 1;
    return MagnitudeSize(product) < retained
               ? ZeroQuantum
               : LimbQuantum(static_cast<int64_t>(product->_mp_exp) - retained, shift);
}

template <bool Subtract>
int64_t
ReturnMapErrorBound::SumQuantum(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination)
{
    if (!HasBoundableExponent(left) || !HasBoundableExponent(right)) {
        return InvalidQuantum;
    }
    // Zero addition/subtraction is a copy (possibly negated), retaining pi+1 limbs.
    // Aliasing can make the operation exact even sooner; the copy bound remains valid.
    if (left->_mp_size == 0 || right->_mp_size == 0) {
        return CopyQuantum(left->_mp_size == 0 ? right : left, destination);
    }
    const bool sameSign = (left->_mp_size < 0) == (right->_mp_size < 0);
    const bool subtractMagnitudes = Subtract ? sameSign : !sameSign;
    // MPIR/GMP magnitude addition clips aligned inputs to pi limbs. Magnitude
    // subtraction uses pi+1. Its special borrow/cancellation path can retain only
    // pi limbs, but first lowers the common exponent by at least one limb, so the
    // original-exponent pi+1 bound still covers that path. Equal-prefix scans can
    // improve exactness further; no limb scan is needed for this conservative bound.
    const int64_t retained = static_cast<int64_t>(destination->_mp_prec) + subtractMagnitudes;
    const int64_t high = std::max(left->_mp_exp, right->_mp_exp);
    const int64_t low = std::min(static_cast<int64_t>(left->_mp_exp) - MagnitudeSize(left),
                                 static_cast<int64_t>(right->_mp_exp) - MagnitudeSize(right));
    // Four quanta enclose both clipped operand tails and result rounding. Matching
    // the effective operation avoids charging an unnecessary full limb of error.
    return high - low <= retained ? ZeroQuantum : LimbQuantum(high - retained, 2);
}

int64_t
ReturnMapErrorBound::DoublingQuantum(mpf_srcptr source)
{
    if (!HasBoundableExponent(source)) {
        return InvalidQuantum;
    }
    return MagnitudeSize(source) <= source->_mp_prec
               ? ZeroQuantum
               : LimbQuantum(static_cast<int64_t>(source->_mp_exp) - source->_mp_prec, 2);
}

ReturnMapErrorBound
ReturnMapErrorBound::QuantumBound(int64_t quantum)
{
    return quantum == ZeroQuantum ? ReturnMapErrorBound{} : ReturnMapErrorBound::PowerOfTwo(quantum);
}

template int64_t ReturnMapErrorBound::SumQuantum<false>(mpf_srcptr, mpf_srcptr, mpf_srcptr);
template int64_t ReturnMapErrorBound::SumQuantum<true>(mpf_srcptr, mpf_srcptr, mpf_srcptr);

ReturnMapErrorBound
ReturnMapErrorBound::Invalid()
{
    ReturnMapErrorBound result;
    result.m_Value.setMantissa(std::numeric_limits<double>::infinity());
    return result;
}

ReturnMapErrorBound
ReturnMapErrorBound::Checked(ReturnMapErrorBound value)
{
    // Legacy bounds used frexp's [0.5,1) convention. HDR's exponent is one lower;
    // preserve the existing permitted values and overflow behavior at that boundary.
    const int64_t exponent = value.m_Value.getExp();
    return !value.IsZero() && (exponent < -BoundExponentLimit - 1 || exponent >= BoundExponentLimit)
               ? Invalid()
               : value;
}

ReturnMapErrorBound
ReturnMapErrorBound::Normalize(double mantissa, int64_t exponent)
{
    if (!std::isfinite(mantissa) || exponent < -BoundExponentLimit || exponent > BoundExponentLimit) {
        return Invalid();
    }
    ReturnMapErrorBound result;
    result.m_Value = HDRFloat<double, HDROrder::Left, int64_t>{exponent, mantissa};
    result.m_Value.Reduce();
    return Checked(result);
}

ReturnMapErrorBound
ReturnMapErrorBound::PowerOfTwo(int64_t exponent)
{
    if (exponent < -BoundExponentLimit || exponent >= BoundExponentLimit) {
        return Invalid();
    }
    ReturnMapErrorBound result;
    result.m_Value = HDRFloat<double, HDROrder::Left, int64_t>{exponent, 1.0};
    return result;
}

ReturnMapErrorBound
ReturnMapErrorBound::LimbPower(int64_t exponent)
{
    if (exponent < -BoundExponentLimit / GMP_NUMB_BITS ||
        exponent > BoundExponentLimit / GMP_NUMB_BITS) {
        return Invalid();
    }
    return PowerOfTwo(exponent * GMP_NUMB_BITS);
}

ReturnMapErrorBound
ReturnMapErrorBound::FromMpfLower(mpf_srcptr value)
{
    if (!HasBoundableExponent(value)) {
        return Invalid();
    }
    const auto projected = HDRFloat<double, HDROrder::Left, int64_t>::FromMpfComponents(value);
    return Normalize(std::abs(projected.getMantissa()), projected.getExp());
}

ReturnMapErrorBound
ReturnMapErrorBound::FromMpfUpper(mpf_srcptr value)
{
    if (!HasBoundableExponent(value)) {
        return Invalid();
    }
    const auto projected = HDRFloat<double, HDROrder::Left, int64_t>::FromMpfComponents(value);
    // MPIR truncates its conversion; the adjacent double encloses every omitted bit.
    return Normalize(
        std::nextafter(std::abs(projected.getMantissa()), std::numeric_limits<double>::infinity()),
        projected.getExp());
}

ReturnMapErrorBound
ReturnMapErrorBound::Add(ReturnMapErrorBound left, ReturnMapErrorBound right)
{
    if (!left.IsFinite() || !right.IsFinite()) {
        return Invalid();
    }
    return Checked(AddFinite(left, right));
}

ReturnMapErrorBound
ReturnMapErrorBound::AddFinite(ReturnMapErrorBound left, ReturnMapErrorBound right)
{
    const uint64_t rounding =
        static_cast<uint64_t>(!left.IsZero()) & static_cast<uint64_t>(!right.IsZero());
    left.m_Value += right.m_Value;
    // For positive binary64 values the next encoding is the next outward ulp.
    // HDR may discard a tiny aligned addend; that ulp still covers it. Adding an
    // exact zero needs no rounding increment and follows the same arithmetic path.
    // Finite-kernel operands/results are zero or normal, so Reduce's nonfinite and
    // subnormal handling compiles out here and in the other finite kernels.
    left.m_Value.setMantissa(
        std::bit_cast<double>(std::bit_cast<uint64_t>(left.m_Value.getMantissa()) + rounding));
    left.m_Value.Reduce<false, false>();
    return left;
}

ReturnMapErrorBound
ReturnMapErrorBound::Multiply(ReturnMapErrorBound left, ReturnMapErrorBound right)
{
    if (!left.IsFinite() || !right.IsFinite()) {
        return Invalid();
    }
    return Checked(MultiplyFinite(left, right));
}

ReturnMapErrorBound
ReturnMapErrorBound::MultiplyFinite(ReturnMapErrorBound left, ReturnMapErrorBound right)
{
    left.m_Value *= right.m_Value;
    const uint64_t rounding = static_cast<uint64_t>(!left.IsZero());
    left.m_Value.setMantissa(
        std::bit_cast<double>(std::bit_cast<uint64_t>(left.m_Value.getMantissa()) + rounding));
    left.m_Value.Reduce<false, false>();
    return left;
}

ReturnMapErrorBound
ReturnMapErrorBound::ScaleByPowerOfTwo(ReturnMapErrorBound value, int64_t shift)
{
    if (!value.IsFinite() || shift < -BoundExponentLimit || shift > BoundExponentLimit) {
        return Invalid();
    }
    value.m_Value = HdrLdexp(value.m_Value, shift);
    return Checked(value);
}

ReturnMapErrorBound
ReturnMapErrorBound::Norm(ReturnMapErrorBound x, ReturnMapErrorBound y)
{
    if (!x.IsFinite() || !y.IsFinite()) {
        return Invalid();
    }
    return Checked(NormFinite(x, y));
}

ReturnMapErrorBound
ReturnMapErrorBound::NormFinite(ReturnMapErrorBound x, ReturnMapErrorBound y)
{
    const auto squared = AddFinite(MultiplyFinite(x, x), MultiplyFinite(y, y));
    ReturnMapErrorBound result;
    result.m_Value = HdrSqrt(squared.m_Value);
    // The squared norm is already rounded upward. Enclose the correctly rounded
    // square root by one additional ulp, retaining an exact zero without a branch.
    const uint64_t rounding = static_cast<uint64_t>(!result.IsZero());
    result.m_Value.setMantissa(
        std::bit_cast<double>(std::bit_cast<uint64_t>(result.m_Value.getMantissa()) + rounding));
    result.m_Value.Reduce<false, false>();
    return result;
}

bool
ReturnMapErrorBound::Less(ReturnMapErrorBound left, ReturnMapErrorBound right)
{
    return left.IsFinite() && right.IsFinite() &&
           left.m_Value.compareToBothPositiveReduced(right.m_Value) < 0;
}

bool
ReturnMapErrorBound::IsZero() const
{
    return m_Value.getMantissa() == 0.0;
}

bool
ReturnMapErrorBound::IsFinite() const
{
    return std::isfinite(m_Value.getMantissa());
}

double
ReturnMapErrorBound::Log2() const
{
    // Keep the previous evaluation order so a normalization convention change
    // cannot shift a precision tier at a rounding boundary.
    return std::log2(m_Value.getMantissa() * 0.5) + static_cast<double>(m_Value.getExp() + 1);
}

ReturnMapErrorBound
ReturnMapErrorBound::CopyError(mpf_srcptr source, mpf_srcptr destination)
{
    return QuantumBound(CopyQuantum(source, destination));
}

ReturnMapErrorBound
ReturnMapErrorBound::ProductError(mpf_srcptr product)
{
    return QuantumBound(ProductQuantum(product, 0));
}

ReturnMapErrorBound
ReturnMapErrorBound::AddError(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination)
{
    return QuantumBound(SumQuantum<false>(left, right, destination));
}

ReturnMapErrorBound
ReturnMapErrorBound::SubtractError(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination)
{
    return QuantumBound(SumQuantum<true>(left, right, destination));
}

ReturnMapErrorBound
ReturnMapErrorBound::DoublingError(mpf_srcptr source)
{
    return QuantumBound(DoublingQuantum(source));
}

ReturnMapErrorBound
ReturnMapErrorBound::AccumulateRoundingErrors(std::span<const int64_t> quanta)
{
    static_assert(ZeroQuantum == ReturnMapErrorBound::ZeroExponent);
    const int64_t largest = *std::max_element(quanta.begin(), quanta.end());
    if (largest == InvalidQuantum) {
        return ReturnMapErrorBound::Invalid();
    }
    // Zero quanta fall through as zero addends. Their low sorting exponent keeps
    // alignment differences in range, including when the whole component is zero.
    double sum = 0.0;
    for (const int64_t quantum : quanta) {
        const int64_t difference = largest - quantum;
        // OR with unsigned negation moves any set bit into the sign position,
        // producing the zero-quantum factor without a conditional selection.
        const uint64_t tag = static_cast<uint64_t>(quantum) ^ static_cast<uint64_t>(ZeroQuantum);
        const uint64_t nonzero = (tag | (uint64_t{0} - tag)) >> WordSignShift;
        const double aligned = difference > MaximumAlignment ? 0.0
                                                             : std::ldexp(static_cast<double>(nonzero),
                                                                          -static_cast<int>(difference));
        sum = std::bit_cast<double>(std::bit_cast<uint64_t>(sum + aligned) + nonzero);
    }
    // There are at most four terms. Let HDR normalize their outward-rounded sum,
    // including the canonical sorting exponent when every quantum is exact zero.
    assert(quanta.size() <= 4);
    ReturnMapErrorBound result;
    result.m_Value = HDRFloat<double, HDROrder::Left, int64_t>{largest, sum};
    result.m_Value.Reduce<false, false>();
    return ReturnMapErrorBound::Checked(result);
}

ReturnMapErrorBound
ReturnMapErrorBound::PropagateFinite(ReturnMapErrorBound radius,
                                     ReturnMapErrorBound error,
                                     ReturnMapErrorBound localXError,
                                     ReturnMapErrorBound localYError,
                                     ReturnMapErrorBound fixedAllowance,
                                     ReturnMapErrorBound &linear,
                                     ReturnMapErrorBound &quadratic)
{
    auto twiceRadius = radius;
    twiceRadius.m_Value.multiply2_mutable();
    linear = ReturnMapErrorBound::MultiplyFinite(twiceRadius, error);
    quadratic = ReturnMapErrorBound::MultiplyFinite(error, error);
    const auto local = ReturnMapErrorBound::AddFinite(
        ReturnMapErrorBound::NormFinite(localXError, localYError), fixedAllowance);
    return ReturnMapErrorBound::Checked(
        ReturnMapErrorBound::AddFinite(ReturnMapErrorBound::AddFinite(linear, quadratic), local));
}

} // namespace FractalShark
#ifdef _MSC_VER
#pragma float_control(pop)
#endif
