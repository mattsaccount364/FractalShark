#pragma once

#include "Arithmetic.h"
#include "HDRFloat.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace FractalShark {

// A nonnegative binary magnitude with an extended exponent. Upper operations round
// outward; FromMpfLower deliberately truncates and is used only for certification gaps.
// HDRFloat supplies the representation and arithmetic; this wrapper adds directed
// rounding and range validation required for an enclosure, rather than a point value.
class ReturnMapErrorBound {
public:
    static ReturnMapErrorBound PowerOfTwo(int64_t exponent);
    static ReturnMapErrorBound LimbPower(int64_t exponent);
    static ReturnMapErrorBound FromMpfUpper(mpf_srcptr value);
    static ReturnMapErrorBound FromMpfLower(mpf_srcptr value);

    // Magnitude of the stored dyadic itself. A projected word can
    // suggest a future precision, but cannot bound a later orbit state.
    template <HDROrder Order, class TExp>
    static ReturnMapErrorBound
    FromProjection(const HDRFloat<double, Order, TExp> &projection)
    {
        return Normalize(std::abs(projection.getMantissa()), projection.getExp());
    }

    // A normalized capture denotes (leading + tail) * 2^(exponent - 64)
    // with 0 <= tail < 1. Discard eleven bits before rounding up, so both
    // the integer conversion and the increment are exact in binary64.
    static ReturnMapErrorBound
    FromLeadingUpper(uint64_t leading, int32_t exponent)
    {
        constexpr int digits = std::numeric_limits<double>::digits;
        const double bound = static_cast<double>((leading >> (64 - digits)) + 1);
        return Normalize(bound, int64_t(exponent) - digits);
    }

    static ReturnMapErrorBound Add(ReturnMapErrorBound left, ReturnMapErrorBound right);
    static ReturnMapErrorBound Multiply(ReturnMapErrorBound left, ReturnMapErrorBound right);
    static ReturnMapErrorBound ScaleByPowerOfTwo(ReturnMapErrorBound value, int64_t shift);
    static ReturnMapErrorBound
    Twice(ReturnMapErrorBound value)
    {
        return ScaleByPowerOfTwo(value, 1);
    }
    static ReturnMapErrorBound
    Square(ReturnMapErrorBound value)
    {
        return Multiply(value, value);
    }
    static ReturnMapErrorBound Norm(ReturnMapErrorBound x, ReturnMapErrorBound y);
    static bool Less(ReturnMapErrorBound left, ReturnMapErrorBound right);

    bool IsZero() const;
    bool IsFinite() const;
    double Log2() const;
    // Exact exponent for finite positive bounds. Unlike a logarithm,
    // this cannot round a value just below a power of two onto that power.
    int64_t
    BinaryExponent() const
    {
        return m_Value.getExp();
    }

    static ReturnMapErrorBound CopyError(mpf_srcptr source, mpf_srcptr destination);
    static ReturnMapErrorBound ProductError(mpf_srcptr product);
    // Bounds follow the effective magnitude operation, including sign reversal and zeros.
    static ReturnMapErrorBound AddError(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination);
    static ReturnMapErrorBound SubtractError(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination);
    static ReturnMapErrorBound DoublingError(mpf_srcptr source);

    // The caller validates every input once. Preserve the individual terms for
    // diagnostics without rounding an intermediate more than once.
    static ReturnMapErrorBound PropagateFinite(ReturnMapErrorBound radius,
                                               ReturnMapErrorBound error,
                                               ReturnMapErrorBound localXError,
                                               ReturnMapErrorBound localYError,
                                               ReturnMapErrorBound fixedAllowance,
                                               ReturnMapErrorBound &linear,
                                               ReturnMapErrorBound &quadratic);
    // Transport a value, its derivative and its second derivative through
    // one quadratic step. Arguments are finite upper bounds. Keep all
    // three incoming radii live until the three new radii are available.
    static void PropagateJetFinite(ReturnMapErrorBound z,
                                   ReturnMapErrorBound d,
                                   ReturnMapErrorBound q,
                                   ReturnMapErrorBound noise,
                                   ReturnMapErrorBound slopeNoise,
                                   ReturnMapErrorBound curvatureNoise,
                                   ReturnMapErrorBound &errorZ,
                                   ReturnMapErrorBound &errorD,
                                   ReturnMapErrorBound &errorQ);
    const HDRFloat<double, HDROrder::Left, int64_t> &
    Magnitude() const
    {
        return m_Value;
    }

    // Primitive errors can be accumulated as exact binary exponents before
    // conversion. These are also used by the fixed-width comparison path.
    static bool HasBoundableExponent(mpf_srcptr value);
    static constexpr int64_t ZeroQuantum = -std::numeric_limits<int64_t>::max() / 2;
    static int64_t ProductQuantum(mpf_srcptr product, int64_t shift);
    static int64_t DoublingQuantum(mpf_srcptr source);
    template <bool Subtract>
    static int64_t SumQuantum(mpf_srcptr left, mpf_srcptr right, mpf_srcptr destination);
    static ReturnMapErrorBound QuantumBound(int64_t quantum);
    static ReturnMapErrorBound AccumulateRoundingErrors(std::span<const int64_t> quanta);
    static constexpr int64_t ExponentLimit = std::numeric_limits<int64_t>::max() / 8;

    static ReturnMapErrorBound Invalid();

private:
    static int64_t CopyQuantum(mpf_srcptr source, mpf_srcptr destination);
    static ReturnMapErrorBound Checked(ReturnMapErrorBound value);
    static ReturnMapErrorBound Normalize(double mantissa, int64_t exponent);
    // Finite kernels retain zero/alignment handling but defer exponent validation to
    // their caller. The step recurrence has bounded depth and ample int64_t headroom.
    static ReturnMapErrorBound AddFinite(ReturnMapErrorBound left, ReturnMapErrorBound right);
    static ReturnMapErrorBound MultiplyFinite(ReturnMapErrorBound left, ReturnMapErrorBound right);
    static ReturnMapErrorBound NormFinite(ReturnMapErrorBound x, ReturnMapErrorBound y);
    // Sort zero below every nonzero finite-kernel intermediate. Its exponent is
    // ignored by validation, allowing addition to use ordinary alignment for zero.
    static constexpr int64_t ZeroExponent =
        HDRFloat<double, HDROrder::Left, int64_t>::MIN_BIG_EXPONENT();
    HDRFloat<double, HDROrder::Left, int64_t> m_Value;
};

} // namespace FractalShark
