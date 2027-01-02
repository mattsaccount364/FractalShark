#pragma once

#include "RefOrbit/RefOrbitHierarchicalCapture.h"

namespace FractalShark {

// An exact return here means agreement with a *finite* full-width
// recurrence. ST/MT2, MT3 and the two fused products need not agree
// with one another, or with an infinite-precision Mandelbrot orbit.
class RefOrbitHierarchicalRounding {
public:
    // A proposal only. Allow for the finest alignment at which an MPIR
    // subtraction against c can retain part of a much smaller product,
    // and for the local noise allowance used inside the radius-four disk.
    // Do not consume an unbounded fraction of a short significand or of
    // an orbit whose parameter happens to be almost on an axis.
    static uint32_t
    GuardBits(mpf_srcptr cx, mpf_srcptr cy, uint32_t bits)
    {
        if (!cx->_mp_size || !cy->_mp_size)
            return 0;
        const int64_t finest = std::min(Alignment(cx, true), Alignment(cy, true));
        constexpr uint32_t reserveDivisor = 16;
        const auto cap = bits / (reserveDivisor * GMP_NUMB_BITS) * GMP_NUMB_BITS;
        const auto gap = ReturnMapStepNoise(bits).BinaryExponent() - finest;
        return RoundToMpirLimbBits(static_cast<uint32_t>(std::clamp<int64_t>(gap, 0, cap)));
    }

    // For a tiny return u we can often prove exact agreement on the
    // *next* input even if u itself has a nonzero error. Both u^2
    // components must lie strictly inside a common truncation cell.
    // This check is intentionally sufficient only. A miss keeps the
    // previous disk, never discards an accepted prefix or widens a gate.
    static bool
    SameNextInput(const ScopedMpirComplex &center,
                  ReturnMapErrorBound radius,
                  mpf_srcptr cx,
                  mpf_srcptr cy,
                  uint32_t bits,
                  const RefOrbitGpuPlan *gpu)
    {
        if (!cx->_mp_size || !cy->_mp_size || radius.IsZero() || !radius.IsFinite())
            return false;
        const auto norm = ReturnMapMagnitude(center);
        const auto z = ReturnMapErrorBound::Add(norm, radius);
        if (z.IsZero() || !z.IsFinite() || z.BinaryExponent() >= -MinimumReturnMapDepth)
            return false;

        // Bound both pre-add products relative to the same dyadic
        // center. Scaling the bilinear part by 2^k scales its local
        // error by 2^(2k). It includes input clipping, the two rounded
        // squares or sum/difference factors, and the cross product.
        const uint32_t work = bits + GMP_NUMB_BITS;
        ScopedMpirComplex square(work);
        ReturnMapArithmetic math(work);
        const auto calculation = math.Multiply(square, center, center);
        const auto transport = ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(norm), radius), radius);
        const auto local = ReturnMapErrorBound::ScaleByPowerOfTwo(ReturnMapStepNoise(bits),
                                                                  2 * (z.BinaryExponent() + 1));
        const auto error =
            ReturnMapErrorBound::Add(transport, ReturnMapErrorBound::Add(local, calculation));
        return SameComponent(square.Real(), error, cx, gpu) &&
               SameComponent(square.Imag(), error, cy, gpu);
    }

    // In |v|, bits [lo,grid) must include both a zero and a one. This
    // witnesses a distance of at least 2^lo from *both* adjacent grid
    // lines, without ever rounding the quotient to a machine float.
    static bool
    InsideCell(mpf_srcptr value, ReturnMapErrorBound radius, int64_t grid)
    {
        if (!value->_mp_size || radius.IsZero() || !radius.IsFinite())
            return false;
        const auto lo = radius.BinaryExponent() + 1;
        if (lo >= grid)
            return false;
        const int count = std::abs(value->_mp_size);
        const int64_t bottom = (int64_t(value->_mp_exp) - count) * GMP_NUMB_BITS;
        bool zero = lo < bottom || grid > int64_t(value->_mp_exp) * GMP_NUMB_BITS;
        bool one = false;
        for (auto bit = std::max(bottom, lo); bit < grid;) {
            const auto i = (bit - bottom) / GMP_NUMB_BITS;
            if (i >= count)
                break;
            const auto first = (bit - bottom) % GMP_NUMB_BITS;
            const auto width = std::min<int64_t>(GMP_NUMB_BITS - first, grid - bit);
            const auto mask = (~mp_limb_t{} >> (GMP_NUMB_BITS - width)) << first;
            const auto chunk = value->_mp_d[i] & mask;
            zero |= chunk != mask;
            one |= chunk != 0;
            if (zero && one)
                return true;
            bit += width;
        }
        return false;
    }

private:
    static int64_t
    Alignment(mpf_srcptr parameter, bool subtract)
    {
        // mpf_add retains prec aligned limbs. mpf_sub retains prec+1
        // when the two leading limb exponents differ by at least two.
        return (int64_t(parameter->_mp_exp) - parameter->_mp_prec - int(subtract)) * GMP_NUMB_BITS;
    }

    static bool
    SameComponent(mpf_srcptr product,
                  ReturnMapErrorBound error,
                  mpf_srcptr parameter,
                  const RefOrbitGpuPlan *gpu)
    {
        if (!product->_mp_size)
            return false;
        const auto size = ReturnMapErrorBound::Add(ReturnMapErrorBound::FromMpfUpper(product), error);
        if (!gpu) {
            if (!ReturnMapErrorBound::Less(
                    size, ReturnMapErrorBound::LimbPower(int64_t(parameter->_mp_exp) - 2)))
                return false;
            return InsideCell(
                product, error, Alignment(parameter, mpf_sgn(parameter) != mpf_sgn(product)));
        }

        // The fixed GPU addend is aligned to the active input grid.
        // A tiny correction may move it one binade down. Test the finer
        // grid, and allow for discarded low bits of the storage bucket.
        // Equality of active inputs suffices even when unused storage
        // digits differ. Publication still pays its own capture error.
        const auto exponent = RefOrbitPublication::ReadLeadingBits(parameter).Exponent;
        if (!ReturnMapErrorBound::Less(size, ReturnMapErrorBound::PowerOfTwo(exponent - 3)))
            return false;
        const auto grid = exponent - int64_t(gpu->WorkingBits()) - 1;
        const auto storage = int64_t(gpu->StorageLimbs) * RefOrbitGpuLimbBits;
        const auto align = ReturnMapErrorBound::PowerOfTwo(exponent - storage + 3);
        return InsideCell(product, ReturnMapErrorBound::Add(error, align), grid);
    }
};

} // namespace FractalShark
