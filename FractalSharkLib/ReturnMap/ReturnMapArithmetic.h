#pragma once

#include "ReturnMap/ReturnMapErrorBound.h"
#include "ReturnMap/ReturnMapStorage.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace FractalShark {

// Common proposal thresholds for reference and derivative maps. Neither
// a small return nor its index is evidence of accuracy or periodicity.
inline constexpr uint64_t MinimumReturnMapBlock = 32;
inline constexpr int MinimumReturnMapDepth = 53;

inline ReturnMapErrorBound
ReturnMapMagnitude(mpf_srcptr x, mpf_srcptr y)
{
    // A zero coordinate contributes no error, even when the other
    // component is far smaller than the least binary64 subnormal.
    const auto component = [](mpf_srcptr value) {
        return mpf_sgn(value) ? ReturnMapErrorBound::FromMpfUpper(value) : ReturnMapErrorBound{};
    };
    return ReturnMapErrorBound::Norm(component(x), component(y));
}

// All decisions use outward magnitudes. Logarithms below are solely work
// proposals or diagnostics, never an acceptance test.
inline bool
InsideReturnMapDisk(ReturnMapErrorBound value)
{
    return ReturnMapErrorBound::Less(value, ReturnMapErrorBound::PowerOfTwo(2));
}

// On the open disk |Z|<4, 4096 ulps at unit scale cover a full ST step
// and another ST or normalized fused GPU step, including the parameter
// load. Use the coarser grid for the local allowance, not for history.
inline constexpr int64_t ReturnMapNoiseBits = 12;

inline ReturnMapErrorBound
ReturnMapStepNoise(uint32_t bits)
{
    return ReturnMapErrorBound::PowerOfTwo(ReturnMapNoiseBits - bits);
}

inline uint32_t
RoundToMpirLimbBits(uint32_t bits)
{
    return (bits + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS * GMP_NUMB_BITS;
}

inline ReturnMapErrorBound
ReturnMapMagnitude(const ScopedMpirComplex &value)
{
    return ReturnMapMagnitude(value.Real(), value.Imag());
}

// Complex MPIR operations with distinct destinations. Each coefficient
// of the polynomial may have a different precision. mpf_mul also drops
// input limbs *before* multiplication, even at equal nominal precision
// if an input has a spare limb. ProductError alone bounds only the output.
class ReturnMapArithmetic {
public:
    explicit ReturnMapArithmetic(uint32_t capacity) : m_Temp(capacity), m_Basis(capacity) {}

    static ReturnMapErrorBound
    Add(ScopedMpirComplex &out, const ScopedMpirComplex &left, const ScopedMpirComplex &right)
    {
        const auto x = ReturnMapErrorBound::AddError(left.Real(), right.Real(), out.Real());
        const auto y = ReturnMapErrorBound::AddError(left.Imag(), right.Imag(), out.Imag());
        mpf_add(out.Real(), left.Real(), right.Real());
        mpf_add(out.Imag(), left.Imag(), right.Imag());
        return ReturnMapErrorBound::Add(x, y);
    }

    static ReturnMapErrorBound
    Subtract(ScopedMpirComplex &out, const ScopedMpirComplex &left, const ScopedMpirComplex &right)
    {
        const auto x = Combine<true, true>(out.Real(), left.Real(), right.Real());
        const auto y = Combine<true, true>(out.Imag(), left.Imag(), right.Imag());
        return ReturnMapErrorBound::Add(x, y);
    }

    static ReturnMapErrorBound
    Double(ScopedMpirComplex &out, const ScopedMpirComplex &source)
    {
        return Add(out, source, source);
    }

    ReturnMapErrorBound
    Multiply(ScopedMpirComplex &out, const ScopedMpirComplex &left, const ScopedMpirComplex &right)
    {
        return MultiplyOnGrid<true>(out, left, right, mpf_mul);
    }

    // Device interpolation can replace the exact integer multiplication
    // while retaining MPIR's input and output cuts. Keep the grid, Gauss
    // evaluation order and outward charges identical for both producers.
    template <class Product>
    ReturnMapErrorBound
    MultiplyUsing(ScopedMpirComplex &out,
                  const ScopedMpirComplex &left,
                  const ScopedMpirComplex &right,
                  const Product &multiply)
    {
        return MultiplyOnGrid<true>(out, left, right, multiply);
    }

    // Polynomial training can account for every rounding on an entire
    // diagonal at once. Keep the same MPIR operations and destination grid
    // as Multiply, without also constructing the individual error disks.
    void
    MultiplyPolynomialCenter(ScopedMpirComplex &out,
                             const ScopedMpirComplex &left,
                             const ScopedMpirComplex &right)
    {
        MultiplyOnGrid<false>(out, left, right, mpf_mul);
    }

private:
    template <bool trackRounding, class Product>
    ReturnMapErrorBound
    MultiplyOnGrid(ScopedMpirComplex &out,
                   const ScopedMpirComplex &left,
                   const ScopedMpirComplex &right,
                   const Product &multiply)
    {
        m_Temp.SetWorkingBits(out.Bits());
        m_Basis.SetWorkingBits(out.Bits());
        if (&left == &right) {
            // (a+b)(a-b) + 2ab i. Charge both approximated factors
            // before using their product as the real component.
            const auto plus = Combine<false, trackRounding>(m_Basis.Real(), left.Real(), left.Imag());
            const auto minus = Combine<true, trackRounding>(m_Basis.Imag(), left.Real(), left.Imag());
            const auto real =
                Scalar<trackRounding>(out.Real(), m_Basis.Real(), m_Basis.Imag(), plus, minus, multiply);
            const auto cross =
                Scalar<trackRounding>(m_Temp.Real(), left.Real(), left.Imag(), {}, {}, multiply);
            const auto twice = Combine<false, trackRounding>(out.Imag(), m_Temp.Real(), m_Temp.Real());
            if constexpr (!trackRounding)
                return {};
            return ReturnMapErrorBound::Add(
                real, ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(cross), twice));
        }

        // Gauss multiplication. For (a+bi)(c+di), share p=a(c+d)
        // between p-d(a+b) and p+c(b-a). The L1 bound charges p twice.
        const auto cd = Combine<false, trackRounding>(m_Basis.Real(), right.Real(), right.Imag());
        const auto p =
            Scalar<trackRounding>(m_Temp.Real(), left.Real(), m_Basis.Real(), {}, cd, multiply);
        const auto ab = Combine<false, trackRounding>(m_Basis.Real(), left.Real(), left.Imag());
        const auto q =
            Scalar<trackRounding>(m_Temp.Imag(), right.Imag(), m_Basis.Real(), {}, ab, multiply);
        const auto real = Combine<true, trackRounding>(out.Real(), m_Temp.Real(), m_Temp.Imag());
        const auto ba = Combine<true, trackRounding>(m_Basis.Real(), left.Imag(), left.Real());
        const auto r =
            Scalar<trackRounding>(m_Temp.Imag(), right.Real(), m_Basis.Real(), {}, ba, multiply);
        const auto imag = Combine<false, trackRounding>(out.Imag(), m_Temp.Real(), m_Temp.Imag());
        if constexpr (!trackRounding)
            return {};
        return ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(p),
                                        ReturnMapErrorBound::Add(ReturnMapErrorBound::Add(q, r),
                                                                 ReturnMapErrorBound::Add(real, imag)));
    }

    template <bool Subtract, bool trackRounding>
    static ReturnMapErrorBound
    Combine(mpf_ptr out, mpf_srcptr x, mpf_srcptr y)
    {
        if constexpr (!trackRounding) {
            if constexpr (Subtract)
                mpf_sub(out, x, y);
            else
                mpf_add(out, x, y);
            return {};
        } else if constexpr (Subtract) {
            const auto error = ReturnMapErrorBound::SubtractError(x, y, out);
            mpf_sub(out, x, y);
            return error;
        } else {
            const auto error = ReturnMapErrorBound::AddError(x, y, out);
            mpf_add(out, x, y);
            return error;
        }
    }

    static ReturnMapErrorBound
    Clip(mpf_srcptr value, int retained)
    {
        return std::abs(value->_mp_size) <= retained
                   ? ReturnMapErrorBound{}
                   : ReturnMapErrorBound::LimbPower(static_cast<int64_t>(value->_mp_exp) - retained);
    }

    template <bool trackRounding, class Product>
    static ReturnMapErrorBound
    Scalar(mpf_ptr out,
           mpf_srcptr x,
           mpf_srcptr y,
           ReturnMapErrorBound dx,
           ReturnMapErrorBound dy,
           const Product &multiply)
    {
        if constexpr (!trackRounding) {
            multiply(out, x, y);
            return {};
        }
        // First bridge exact factors to the computed sums (+dx*dy).
        // Then clip to the product grid. Clipping moves toward zero, so
        // that second bridge needs no product of the two clip errors.
        const auto xError = ReturnMapErrorBound::Add(dx, Clip(x, out->_mp_prec));
        const auto yError = ReturnMapErrorBound::Add(dy, Clip(y, out->_mp_prec));
        multiply(out, x, y);
        auto error = ReturnMapErrorBound::ProductError(out);
        if (!xError.IsZero() && y->_mp_size)
            error = ReturnMapErrorBound::Add(
                error, ReturnMapErrorBound::Multiply(xError, ReturnMapErrorBound::FromMpfUpper(y)));
        if (!yError.IsZero() && x->_mp_size)
            error = ReturnMapErrorBound::Add(
                error, ReturnMapErrorBound::Multiply(yError, ReturnMapErrorBound::FromMpfUpper(x)));
        return ReturnMapErrorBound::Add(error, ReturnMapErrorBound::Multiply(dx, dy));
    }

    ScopedMpirComplex m_Temp, m_Basis;
};

// A logical row either owns its two MPIR magnitudes in the flat file or
// names an earlier pair by its immutable word offset. Never store mpf_t
// objects in mapped storage. Repeating a row reuses its projected words,
// but its *state* can differ by the proven interior displacement.
struct ReturnMapHistoryRow {
    size_t Offset;
    int64_t XExponent, YExponent;
    int XSize, YSize;
    uint32_t Bits;
    ReturnMapErrorBound Radius;
    ReturnMapErrorBound Magnitude;
    ReturnMapErrorBound Variation;
};

class ReturnMapHistory {
public:
    // All logical row handles must be retired before reusing the
    // two mappings for an independent trajectory.
    void
    Clear()
    {
        m_Rows.Clear();
        m_Limbs.Clear();
    }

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
    Append(const ScopedMpirComplex &value, ReturnMapErrorBound radius, ReturnMapErrorBound norm)
    {
        static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
        const auto x = value.Real(), y = value.Imag();
        const size_t nx = std::abs(x->_mp_size);
        const size_t ny = std::abs(y->_mp_size);
        const auto offset = m_Limbs.Size();
        auto *digits = m_Limbs.Extend(nx + ny);
        std::memcpy(digits, x->_mp_d, nx * sizeof(mp_limb_t));
        std::memcpy(digits + nx, y->_mp_d, ny * sizeof(mp_limb_t));
        m_Rows.Append(
            {offset, x->_mp_exp, y->_mp_exp, x->_mp_size, y->_mp_size, value.Bits(), radius, norm, {}});
    }

    // A parallel producer cannot grow or compact a mapping while other
    // lanes are writing. Reserve fixed-size slots before publishing the
    // batch. Each MPIR component has one extra limb in its precision field
    // and one more carry limb in the allocation. Normal Append stays packed.
    void
    ReserveBatch(size_t count, uint32_t bits)
    {
        const size_t stride = BatchStride(bits);
        if (count > SIZE_MAX / stride)
            throw FractalSharkSeriousException("Return map batch exceeds the address space");
        auto offset = m_Limbs.Size();
        m_Limbs.Extend(count * stride);
        for (size_t i = 0; i < count; ++i, offset += stride)
            m_Rows.Append({offset, 0, 0, 0, 0, bits, {}, {}, {}});
    }

    // Each row has exactly one writer. The owner must discard a partially
    // filled batch on cancellation before any later history lookup.
    void
    StoreReserved(size_t index, const ScopedMpirComplex &value, ReturnMapErrorBound radius)
    {
        const auto row = m_Rows.Get(index);
        const auto x = value.Real(), y = value.Imag();
        const size_t nx = std::abs(x->_mp_size), ny = std::abs(y->_mp_size);
        if (value.Bits() != row.Bits || nx + ny > BatchStride(row.Bits))
            throw FractalSharkSeriousException("Invalid return map batch precision");
        auto *digits = m_Limbs.Data() + row.Offset;
        std::memcpy(digits, x->_mp_d, nx * sizeof(mp_limb_t));
        std::memcpy(digits + nx, y->_mp_d, ny * sizeof(mp_limb_t));
        m_Rows.Set(index,
                   {row.Offset,
                    x->_mp_exp,
                    y->_mp_exp,
                    x->_mp_size,
                    y->_mp_size,
                    row.Bits,
                    radius,
                    ReturnMapMagnitude(value),
                    {}});
    }

    // Read only the compact metadata during the reverse sensitivity
    // pass. A long history keeps the MPIR limbs in a separate mapping.
    ReturnMapErrorBound
    Upper(size_t index) const
    {
        const auto row = m_Rows.Get(index);
        return ReturnMapErrorBound::Add(row.Magnitude, row.Radius);
    }

    // The template scan fills these bounds before any reuse. A later,
    // larger map verifies every row again with the enlarged radii.
    void
    SetVariation(size_t i, ReturnMapErrorBound variation)
    {
        auto row = m_Rows.Get(i);
        row.Variation = variation;
        m_Rows.Set(i, row);
    }

    // All visits in one completed run have the same source centers and
    // per-interior displacement bounds. Freeze the enlarged radii once
    // before any shorter fit can overwrite the prefix's variations.
    ReturnMapErrorBound
    SaveRepeatedRadius(size_t i, ReturnMapScratchRows<ReturnMapErrorBound> &radii) const
    {
        const auto row = m_Rows.Get(i);
        const auto radius = ReturnMapErrorBound::Add(row.Radius, row.Variation);
        radii.Append(radius);
        return ReturnMapErrorBound::Add(row.Magnitude, radius);
    }

    void
    RestoreRepeatedRow(size_t i, ReturnMapErrorBound radius)
    {
        auto row = m_Rows.Get(i);
        row.Radius = radius;
        row.Variation = {};
        m_Rows.Append(row);
    }

    ReturnMapErrorBound
    Repeat(size_t i)
    {
        auto row = m_Rows.Get(i);
        row.Radius = ReturnMapErrorBound::Add(row.Radius, row.Variation);
        row.Variation = {};
        m_Rows.Append(row);
        return ReturnMapErrorBound::Add(row.Magnitude, row.Radius);
    }

    ReturnMapErrorBound
    Load(size_t index, ScopedMpirComplex &out) const
    {
        const auto row = m_Rows.Get(index);
        out.SetWorkingBits(row.Bits);
        const auto *digits = m_Limbs.Data() + row.Offset;
        const auto copy = [&digits](mpf_ptr target, int size, int64_t exponent) {
            target->_mp_size = size;
            target->_mp_exp = static_cast<mp_exp_t>(exponent);
            const size_t n = std::abs(size);
            std::memcpy(target->_mp_d, digits, n * sizeof(mp_limb_t));
            digits += n;
        };
        copy(out.Real(), row.XSize, row.XExponent);
        copy(out.Imag(), row.YSize, row.YExponent);
        return row.Radius;
    }

private:
    static constexpr size_t
    BatchStride(uint32_t bits)
    {
        return 2 * (size_t(bits) / GMP_NUMB_BITS + 2);
    }

    ReturnMapScratchRows<ReturnMapHistoryRow> m_Rows;
    ReturnMapScratchBuffer<uint64_t> m_Limbs;
};

} // namespace FractalShark
