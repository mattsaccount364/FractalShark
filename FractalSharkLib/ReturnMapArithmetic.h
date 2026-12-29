#pragma once

#include "RefOrbitPrecision.h"
#include "RefOrbitPublication.h"
#include "ReturnMapStorage.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace FractalShark::ReturnMap {

// Common proposal thresholds for reference and derivative maps. Neither
// a small return nor its index is evidence of accuracy or periodicity.
inline constexpr uint64_t MinimumBlock = 32;
inline constexpr int MinimumDepth = 53;

inline RefOrbitErrorBound
Magnitude(mpf_srcptr x, mpf_srcptr y)
{
    // A zero coordinate contributes no error, even when the other
    // component is far smaller than the least binary64 subnormal.
    const auto component = [](mpf_srcptr value) {
        return mpf_sgn(value) ? RefOrbitErrorBound::FromMpfUpper(value) : RefOrbitErrorBound{};
    };
    return RefOrbitErrorBound::Norm(component(x), component(y));
}

// All decisions use outward magnitudes. Logarithms below are solely work
// proposals or diagnostics, never an acceptance test.
inline RefOrbitErrorBound
Sum(RefOrbitErrorBound left, RefOrbitErrorBound right)
{
    return RefOrbitErrorBound::Add(left, right);
}

inline RefOrbitErrorBound
Product(RefOrbitErrorBound left, RefOrbitErrorBound right)
{
    return RefOrbitErrorBound::Multiply(left, right);
}

inline RefOrbitErrorBound
Twice(RefOrbitErrorBound value)
{
    return RefOrbitErrorBound::ScaleByPowerOfTwo(value, 1);
}

inline RefOrbitErrorBound
Square(RefOrbitErrorBound value)
{
    return Product(value, value);
}

inline bool
Inside(RefOrbitErrorBound value)
{
    return RefOrbitErrorBound::Less(value, RefOrbitErrorBound::PowerOfTwo(2));
}

// On the open disk |Z|<4, 4096 ulps at unit scale cover a full ST step
// and another ST or normalized fused GPU step, including the parameter
// load. Use the coarser grid for the local allowance, not for history.
inline RefOrbitErrorBound
StepNoise(uint32_t bits)
{
    constexpr int64_t allowance = 12;
    return RefOrbitErrorBound::PowerOfTwo(allowance - bits);
}

inline uint32_t
WholeLimbs(uint32_t bits)
{
    return (bits + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS * GMP_NUMB_BITS;
}

// Both MPIR implementations permit changing an allocation's working
// precision with mpf_set_prec_raw. Never raise it past its allocation and
// restore the allocation precision before freeing. Resize only destinations
// about to be overwritten. A changed width never restores lost accuracy.
struct Pair {
    mpf_t X, Y;

    explicit Pair(uint32_t bits) : m_Allocated(WholeLimbs(bits))
    {
        mpf_init2(X, m_Allocated);
        mpf_init2(Y, m_Allocated);
    }
    ~Pair()
    {
        mpf_set_prec_raw(X, m_Allocated);
        mpf_set_prec_raw(Y, m_Allocated);
        mpf_clear(X);
        mpf_clear(Y);
    }
    Pair(const Pair &) = delete;
    Pair &operator=(const Pair &) = delete;

    void
    Target(uint32_t bits)
    {
        if (!bits || bits > m_Allocated)
            throw FractalSharkSeriousException("Invalid return map operation precision");
        mpf_set_prec_raw(X, bits);
        mpf_set_prec_raw(Y, bits);
    }
    uint32_t
    Bits() const
    {
        return static_cast<uint32_t>(mpf_get_prec(X));
    }
    void
    Set(const Pair &source)
    {
        Target(source.Bits());
        mpf_set(X, source.X);
        mpf_set(Y, source.Y);
    }
    void
    Swap(Pair &other)
    {
        mpf_swap(X, other.X);
        mpf_swap(Y, other.Y);
        std::swap(m_Allocated, other.m_Allocated);
    }
    RefOrbitErrorBound
    Norm() const
    {
        return Magnitude(X, Y);
    }

private:
    uint32_t m_Allocated;
};

// Complex MPIR operations with distinct destinations. Each coefficient
// of the polynomial may have a different precision. mpf_mul also drops
// input limbs *before* multiplication, even at equal nominal precision
// if an input has a spare limb. ProductError alone bounds only the output.
class Arithmetic {
public:
    explicit Arithmetic(uint32_t capacity) : m_Temp(capacity), m_Basis(capacity) {}

    static RefOrbitErrorBound
    Add(Pair &out, const Pair &left, const Pair &right)
    {
        const auto x = RefOrbitPrecisionSchedule::AddError(left.X, right.X, out.X);
        const auto y = RefOrbitPrecisionSchedule::AddError(left.Y, right.Y, out.Y);
        mpf_add(out.X, left.X, right.X);
        mpf_add(out.Y, left.Y, right.Y);
        return Sum(x, y);
    }

    static RefOrbitErrorBound
    Subtract(Pair &out, const Pair &left, const Pair &right)
    {
        const auto x = Combine<true>(out.X, left.X, right.X);
        const auto y = Combine<true>(out.Y, left.Y, right.Y);
        return Sum(x, y);
    }

    static RefOrbitErrorBound
    Double(Pair &out, const Pair &source)
    {
        return Add(out, source, source);
    }

    RefOrbitErrorBound
    Multiply(Pair &out, const Pair &left, const Pair &right)
    {
        m_Temp.Target(out.Bits());
        m_Basis.Target(out.Bits());
        if (&left == &right) {
            // (a+b)(a-b) + 2ab i. Charge both approximated factors
            // before using their product as the real component.
            const auto plus = Combine<false>(m_Basis.X, left.X, left.Y);
            const auto minus = Combine<true>(m_Basis.Y, left.X, left.Y);
            const auto real = Scalar(out.X, m_Basis.X, m_Basis.Y, plus, minus);
            const auto cross = Scalar(m_Temp.X, left.X, left.Y, {}, {});
            const auto twice = Combine<false>(out.Y, m_Temp.X, m_Temp.X);
            return Sum(real, Sum(Twice(cross), twice));
        }

        // Gauss multiplication. For (a+bi)(c+di), share p=a(c+d)
        // between p-d(a+b) and p+c(b-a). The L1 bound charges p twice.
        const auto cd = Combine<false>(m_Basis.X, right.X, right.Y);
        const auto p = Scalar(m_Temp.X, left.X, m_Basis.X, {}, cd);
        const auto ab = Combine<false>(m_Basis.X, left.X, left.Y);
        const auto q = Scalar(m_Temp.Y, right.Y, m_Basis.X, {}, ab);
        const auto real = Combine<true>(out.X, m_Temp.X, m_Temp.Y);
        const auto ba = Combine<true>(m_Basis.X, left.Y, left.X);
        const auto r = Scalar(m_Temp.Y, right.X, m_Basis.X, {}, ba);
        const auto imag = Combine<false>(out.Y, m_Temp.X, m_Temp.Y);
        return Sum(Twice(p), Sum(Sum(q, r), Sum(real, imag)));
    }

private:
    template <bool Subtract>
    static RefOrbitErrorBound
    Combine(mpf_ptr out, mpf_srcptr x, mpf_srcptr y)
    {
        if constexpr (Subtract) {
            const auto error = RefOrbitPrecisionSchedule::SubtractError(x, y, out);
            mpf_sub(out, x, y);
            return error;
        } else {
            const auto error = RefOrbitPrecisionSchedule::AddError(x, y, out);
            mpf_add(out, x, y);
            return error;
        }
    }

    static RefOrbitErrorBound
    Clip(mpf_srcptr value, int retained)
    {
        return std::abs(value->_mp_size) <= retained
                   ? RefOrbitErrorBound{}
                   : RefOrbitErrorBound::LimbPower(static_cast<int64_t>(value->_mp_exp) - retained);
    }

    static RefOrbitErrorBound
    Scalar(mpf_ptr out, mpf_srcptr x, mpf_srcptr y, RefOrbitErrorBound dx, RefOrbitErrorBound dy)
    {
        // First bridge exact factors to the computed sums (+dx*dy).
        // Then clip to the product grid. Clipping moves toward zero, so
        // that second bridge needs no product of the two clip errors.
        const auto xError = Sum(dx, Clip(x, out->_mp_prec));
        const auto yError = Sum(dy, Clip(y, out->_mp_prec));
        mpf_mul(out, x, y);
        auto error = RefOrbitPrecisionSchedule::ProductError(out);
        if (!xError.IsZero() && y->_mp_size)
            error = Sum(error, Product(xError, RefOrbitErrorBound::FromMpfUpper(y)));
        if (!yError.IsZero() && x->_mp_size)
            error = Sum(error, Product(yError, RefOrbitErrorBound::FromMpfUpper(x)));
        return Sum(error, Product(dx, dy));
    }

    Pair m_Temp, m_Basis;
};

// A logical row either owns its two MPIR magnitudes in the flat file or
// names an earlier pair by its immutable word offset. Never store mpf_t
// objects in mapped storage. Repeating a row reuses its projected words,
// but its *state* can differ by the proven interior displacement.
struct TemplateRow {
    size_t Offset;
    int64_t XExponent, YExponent;
    int XSize, YSize;
    uint32_t Bits;
    RefOrbitErrorBound Radius;
    RefOrbitErrorBound Magnitude;
    RefOrbitErrorBound Variation;
};

class TemplateHistory {
public:
    size_t
    Size() const
    {
        return m_Rows.Size();
    }
    size_t
    Bytes() const
    {
        return m_Rows.Bytes() + m_Limbs.Size() * sizeof(uint64_t);
    }

    void
    Append(const Pair &value, RefOrbitErrorBound radius, RefOrbitErrorBound norm)
    {
        static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
        const auto x = value.X, y = value.Y;
        const size_t nx = std::abs(x->_mp_size);
        const size_t ny = std::abs(y->_mp_size);
        const auto offset = m_Limbs.Size();
        auto *digits = m_Limbs.Extend(nx + ny);
        std::memcpy(digits, x->_mp_d, nx * sizeof(mp_limb_t));
        std::memcpy(digits + nx, y->_mp_d, ny * sizeof(mp_limb_t));
        m_Rows.Append(
            {offset, x->_mp_exp, y->_mp_exp, x->_mp_size, y->_mp_size, value.Bits(), radius, norm, {}});
    }

    // The template scan fills these bounds before any reuse. A later,
    // larger map verifies every row again with the enlarged radii.
    void
    SetVariation(size_t i, RefOrbitErrorBound variation)
    {
        auto row = m_Rows.Get(i);
        row.Variation = variation;
        m_Rows.Set(i, row);
    }

    RefOrbitErrorBound
    Repeat(size_t i)
    {
        auto row = m_Rows.Get(i);
        row.Radius = Sum(row.Radius, row.Variation);
        row.Variation = {};
        m_Rows.Append(row);
        return Sum(row.Magnitude, row.Radius);
    }

    RefOrbitErrorBound
    Load(size_t index, Pair &out) const
    {
        const auto row = m_Rows.Get(index);
        out.Target(row.Bits);
        const auto *digits = m_Limbs.Data() + row.Offset;
        const auto copy = [&digits](mpf_ptr target, int size, int64_t exponent) {
            target->_mp_size = size;
            target->_mp_exp = static_cast<mp_exp_t>(exponent);
            const size_t n = std::abs(size);
            std::memcpy(target->_mp_d, digits, n * sizeof(mp_limb_t));
            digits += n;
        };
        copy(out.X, row.XSize, row.XExponent);
        copy(out.Y, row.YSize, row.YExponent);
        return row.Radius;
    }

private:
    ScratchRows<TemplateRow> m_Rows;
    ScratchBuffer<uint64_t> m_Limbs;
};

// Measure the actual emitted dyadic sample, including a possible binade
// carry and any double-to-float rounding. Its distance from the unrounded
// finite ST coordinate is at most |sample - center| + coordinateRadius.
// Compare with the smaller spacing if the enclosure crosses a power of
// two. A disk that might contain zero cannot establish the sign or scale.
class SampleEnvelope {
public:
    SampleEnvelope() : m_Scratch(2 * GMP_NUMB_BITS) {}

    bool
    Accept(mpf_srcptr center,
           RefOrbitSampleFormat format,
           RefOrbitErrorBound radius,
           RefOrbitReturnMapStats &stats)
    {
        if (center->_mp_size == 0 && radius.IsZero())
            return true;
        const auto fail = [&](const char *reason, RefOrbitErrorBound gap, RefOrbitErrorBound error) {
            stats.FailureBoundary = reason;
            stats.FailureErrorLog2 = error.Log2();
            stats.FailureGapLog2 = gap.Log2();
            return false;
        };
        const auto exponent = OrbitPublication::ReadLeading(center).Exponent;
        const auto magnitude = RefOrbitErrorBound::FromMpfLower(center);
        if (!RefOrbitErrorBound::Less(radius, magnitude))
            return fail("zero crossing", magnitude, radius);
        const auto lower = RefOrbitErrorBound::PowerOfTwo(exponent - 1);
        const bool crosses = !RefOrbitErrorBound::Less(Sum(lower, radius), magnitude);
        const bool narrow =
            format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32;
        const int digits =
            narrow ? std::numeric_limits<float>::digits : std::numeric_limits<double>::digits;
        if (exponent < std::numeric_limits<int32_t>::min() + digits ||
            exponent >= std::numeric_limits<int32_t>::max())
            return fail("exponent range", magnitude, radius);

        double mantissa{};
        int64_t scale{};
        switch (format) {
            case RefOrbitSampleFormat::Hdr32: {
                const auto published = ProjectOrbitSample<HDRFloat<float>>(center).Published;
                mantissa = published.getMantissa();
                scale = published.getExp();
                break;
            }
            case RefOrbitSampleFormat::Hdr64: {
                const auto published = ProjectOrbitSample<HDRFloat<double>>(center).Published;
                mantissa = published.getMantissa();
                scale = published.getExp();
                break;
            }
            case RefOrbitSampleFormat::Native32:
                mantissa = ProjectOrbitSample<float>(center).Published;
                break;
            case RefOrbitSampleFormat::Native64:
                mantissa = ProjectOrbitSample<double>(center).Published;
                break;
        }
        if (!std::isfinite(mantissa) || !mantissa)
            return fail("conversion range", magnitude, radius);
        // The mantissa is exactly representable in binary64. Scaling a
        // 53-bit input in two MPIR limbs is exact, including alignment.
        mpf_set_d(m_Scratch.X, mantissa);
        if (scale > 0)
            mpf_mul_2exp(m_Scratch.X, m_Scratch.X, static_cast<mp_bitcnt_t>(scale));
        else if (scale < 0)
            mpf_div_2exp(m_Scratch.X, m_Scratch.X, static_cast<mp_bitcnt_t>(-scale));
        const auto rounding = RefOrbitPrecisionSchedule::SubtractError(center, m_Scratch.X, m_Scratch.Y);
        mpf_sub(m_Scratch.Y, center, m_Scratch.X);
        const auto distance =
            Sum(radius,
                Sum(rounding,
                    m_Scratch.Y->_mp_size ? RefOrbitErrorBound::FromMpfUpper(m_Scratch.Y)
                                          : RefOrbitErrorBound{}));
        const auto ulp = RefOrbitErrorBound::PowerOfTwo(exponent - digits - int(crosses));
        if (!RefOrbitErrorBound::Less(distance, ulp))
            return fail("renderer ULP", ulp, distance);
        stats.MinimumHeadroom = std::min(stats.MinimumHeadroom, ulp.Log2() - distance.Log2());
        return true;
    }

private:
    Pair m_Scratch;
};

} // namespace FractalShark::ReturnMap
