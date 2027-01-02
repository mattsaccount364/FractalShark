#include "stdafx.h"
#include "RefOrbit/RefOrbitHierarchicalPolynomial.h"

#include <bit>
#include <cstring>
#include <limits>

namespace FractalShark {
namespace {

// The grid's high boundary is at least four times the upper magnitude.
// Reserve one full normalization limb in Width(), as on the CPU. Rounding
// down to a whole number of 24-bit digits leaves enough room for the
// complete returned integer and the final partial MPIR limb.
bool
ChooseFitGrid(ReturnMapErrorBound norm, uint32_t width, HpShark::RefOrbitFitGrid &grid)
{
    constexpr int digit = HpShark::RefOrbitFitDigit::Bits;
    if (norm.IsZero()) {
        grid = {};
        return true;
    }
    if (!norm.IsFinite())
        return false;
    const auto exponent = norm.BinaryExponent();
    // Reserve room for adding the alignment slack and subtracting the
    // two operand offsets on the device, without signed overflow.
    if (exponent < INT32_MIN || exponent > INT32_MAX)
        return false;
    const auto upper = exponent + 3;
    const auto high = (upper > 0 ? upper + digit - 1 : upper) / digit;
    const auto count = int(width / digit);
    grid = {static_cast<int32_t>(high - count), count};
    return count > 0 && count <= HpShark::RefOrbitFitDigit::MaximumDigits;
}

ReturnMapErrorBound
FitUnit(HpShark::RefOrbitFitGrid grid)
{
    return grid.Count
               ? ReturnMapErrorBound::PowerOfTwo(int64_t(grid.Low) * HpShark::RefOrbitFitDigit::Bits)
               : ReturnMapErrorBound{};
}

// A 24-bit grid is byte aligned. Extract the overlapping magnitude bytes
// of each MPIR component, including partially covered boundary digits.
// A component too small to overlap contributes zero and costs one unit.
template <int32_t HpShark::RefOrbitFitDigit::*Field>
void
PackFitComponent(mpf_srcptr x, HpShark::RefOrbitFitGrid grid, HpShark::RefOrbitFitDigit *data)
{
    static_assert(std::endian::native == std::endian::little);
    static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
    constexpr auto bytes = HpShark::RefOrbitFitDigit::Bits / 8;
    const int limbs = std::abs(x->_mp_size);
    const auto *source = reinterpret_cast<const unsigned char *>(x->_mp_d);
    const auto length = int64_t(limbs) * int64_t(sizeof(mp_limb_t));
    const auto start = int64_t(grid.Low) * bytes;
    // A component far below the window can have an exponent that
    // cannot be expressed as a signed byte offset. Discard it before
    // converting limbs to bytes.
    if (!limbs || int64_t(x->_mp_exp) < start / int64_t(sizeof(mp_limb_t)) - 1) {
        for (int i = 0; i < grid.Count; ++i)
            data[i].*Field = 0;
        return;
    }
    auto at = start - (int64_t(x->_mp_exp) - limbs) * int64_t(sizeof(mp_limb_t));
    for (int i = 0; i < grid.Count; ++i, at += bytes) {
        int32_t digit = 0;
        if (at >= 0 && at + bytes <= length)
            std::memcpy(&digit, source + at, bytes);
        else if (at < length && at + bytes > 0)
            for (int j = 0; j < bytes; ++j)
                if (at + j >= 0 && at + j < length)
                    digit += int32_t(source[at + j]) << (8 * j);
        data[i].*Field = x->_mp_size < 0 ? -digit : digit;
    }
}

// All prefixes of the returned signed integer fit in the allocated
// precision. The centered top digit is at most half a radix and the
// remaining digits are smaller than three radices. Horner conversion
// and the final power-of-two shift are therefore exact.
template <int32_t HpShark::RefOrbitFitDigit::*Field>
void
UnpackFitComponent(mpf_ptr x, HpShark::RefOrbitFitGrid grid, const HpShark::RefOrbitFitDigit *data)
{
    constexpr int digit = HpShark::RefOrbitFitDigit::Bits;
    mpf_set_ui(x, 0);
    for (int i = grid.Count; i > 0; --i) {
        const auto value = data[i - 1].*Field;
        mpf_mul_2exp(x, x, digit);
        if (value < 0)
            mpf_sub_ui(x, x, static_cast<unsigned long>(-value));
        else
            mpf_add_ui(x, x, static_cast<unsigned long>(value));
    }
    const auto shift = int64_t(grid.Low) * digit;
    if (shift > 0)
        mpf_mul_2exp(x, x, static_cast<mp_bitcnt_t>(shift));
    else if (shift < 0)
        mpf_div_2exp(x, x, static_cast<mp_bitcnt_t>(-shift));
}

} // namespace

// Build the device schedule in a single pass over the old orbit.
// Only coefficient magnitudes are needed to bound subsequent rows.
// This triangle inequality deliberately sacrifices cancellation. The
// same gates as a CPU fit can reject the resulting larger disks.
bool
RefOrbitReturnPolynomial::PlanDeviceRow(const ScopedMpirComplex &h,
                                        ReturnMapErrorBound epsilon,
                                        HpShark::RefOrbitFitRow &row,
                                        HpShark::RefOrbitFitDigit *base)
{
    row = {};
    const auto norm = ReturnMapMagnitude(h);
    if (norm.IsZero())
        std::fill_n(base, DeviceStride(), HpShark::RefOrbitFitDigit{});
    if (!ChooseFitGrid(norm, Width(0), row.Base))
        return false;
    PackFitComponent<&HpShark::RefOrbitFitDigit::Real>(h.Real(), row.Base, base);
    PackFitComponent<&HpShark::RefOrbitFitDigit::Imag>(h.Imag(), row.Base, base);
    const auto z = ReturnMapErrorBound::Add(norm, epsilon);
    const auto omitted = PrepareUpdate(z);
    const auto linear = ReturnMapErrorBound::Twice(norm);
    // Each base component is clipped toward zero by less than one
    // digit unit. In 2*H*A the L1 perturbation is at most 4*unit*|A|.
    const auto clipping = ReturnMapErrorBound::ScaleByPowerOfTwo(FitUnit(row.Base), 2);
    ReturnMapErrorBound rounding;
    HpShark::RefOrbitFitGrid *grids[]{&row.Linear, &row.Quadratic, &row.Cubic, &row.Quartic};
    for (size_t power = m_Active; power > 0; --power) {
        const auto i = power - 1;
        auto size = ReturnMapErrorBound::Multiply(linear, m_Norms[i]);
        for (size_t k = 0; k < i; ++k)
            size = ReturnMapErrorBound::Add(
                size, ReturnMapErrorBound::Multiply(m_Norms[k], m_Norms[i - 1 - k]));
        auto &grid = *grids[i];
        if (!ChooseFitGrid(size, LocalWidth(i), grid))
            return false;
        // The two low guard columns leave <3 units in each component.
        // Eight units cover the complex sum. Include that error in the
        // next magnitude bound as well as this row's residual.
        const auto folded = ReturnMapErrorBound::ScaleByPowerOfTwo(FitUnit(grid), 3);
        const auto error =
            ReturnMapErrorBound::Add(folded, ReturnMapErrorBound::Multiply(clipping, m_Norms[i]));
        rounding = ReturnMapErrorBound::Add(rounding, ReturnMapErrorBound::Multiply(error, m_Powers[i]));
        m_Norms[i] = ReturnMapErrorBound::Add(size, folded);
    }
    return ChargeUpdate(z, epsilon, omitted, rounding);
}

void
RefOrbitReturnPolynomial::SetDeviceCoefficients(const HpShark::RefOrbitFitRow &last,
                                                const HpShark::RefOrbitFitDigit *digits,
                                                int stride)
{
    const HpShark::RefOrbitFitGrid *grids[]{&last.Linear, &last.Quadratic, &last.Cubic, &last.Quartic};
    for (size_t i = 0; i < m_Active; ++i) {
        auto &coefficient = m_Coefficients[i];
        const auto *data = digits + i * stride;
        UnpackFitComponent<&HpShark::RefOrbitFitDigit::Real>(coefficient.Real(), *grids[i], data);
        UnpackFitComponent<&HpShark::RefOrbitFitDigit::Imag>(coefficient.Imag(), *grids[i], data);
    }
}

} // namespace FractalShark
