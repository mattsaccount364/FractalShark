#pragma once

#include "HDRFloat.h"

#include "Arithmetic.h"
#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace FractalShark {

// A worker must take both projections from the same occupied limbs before
// it can reuse the MPIR scratch. The original probe also drives the reset,
// glitch and escape decisions. Only Published enters the renderer/compressor.
template <class T> struct RefOrbitSample {
    T Control{};
    T Published{};
};

// A frexp-style exponent with a left-justified integer significand. The
// low-order allocation beyond abs(_mp_size) is never part of the number.
struct RefOrbitLeadingBits {
    uint64_t Window;
    int64_t Exponent;
    int64_t TailBits;
};

namespace RefOrbitPublication {
constexpr int WindowBits = 64;
constexpr int Precision = std::numeric_limits<double>::digits;
constexpr int FractionBits = Precision - 1;
constexpr int GuardBits = WindowBits - Precision;
constexpr int Bias = std::numeric_limits<double>::max_exponent - 1;
constexpr int MinExponent = std::numeric_limits<double>::min_exponent;
constexpr int SubnormalExponent = MinExponent - Precision;
constexpr uint64_t Sign = uint64_t{1} << (WindowBits - 1);
constexpr uint64_t Fraction = (uint64_t{1} << FractionBits) - 1;
static_assert(Precision == 53 && std::numeric_limits<double>::is_iec559);
static_assert(GMP_NUMB_BITS <= WindowBits);

inline RefOrbitLeadingBits
ReadLeadingBits(mpf_srcptr value)
{
    const auto size = value->_mp_size;
    const int64_t count = size < 0 ? -int64_t{size} : int64_t{size};
    if (count == 0)
        return {};
    const auto *digits = value->_mp_d;
    const uint64_t first = digits[count - 1];
    const int shift = std::countl_zero(first);
    const int width = WindowBits - shift;
    uint64_t window = first << shift;
    if constexpr (GMP_NUMB_BITS == WindowBits) {
        if (shift != 0 && count > 1)
            window |= uint64_t{digits[count - 2]} >> width;
    } else {
        // Narrow limbs need at most ceil(63/GMP_NUMB_BITS) more loads.
        int freeBits = shift;
        for (int64_t i = count - 1; freeBits && i > 0; --i) {
            const uint64_t next = digits[i - 1];
            if (freeBits < GMP_NUMB_BITS) {
                window |= next >> (GMP_NUMB_BITS - freeBits);
                break;
            }
            freeBits -= GMP_NUMB_BITS;
            window |= next << freeBits;
        }
    }
    // Limit only the exponent calculation, outside either output range.
    // In particular, do not overflow a signed product on a 64-bit mp_exp_t.
    constexpr int64_t limit = std::numeric_limits<int64_t>::max() / WindowBits - 1;
    const int64_t e = value->_mp_exp;
    const int64_t exponent = e > limit    ? INT64_MAX
                             : e < -limit ? INT64_MIN
                                          : (e - 1) * GMP_NUMB_BITS + width;
    return {window, exponent, (count - 1) * GMP_NUMB_BITS - shift};
}

// Only an even lower endpoint with an exact half in the window needs
// this test. Mask out the already consumed high part of a split limb.
inline bool
NonzeroTail(mpf_srcptr value, int64_t bits)
{
    if (bits <= 0)
        return false;
    int64_t remaining = bits / GMP_NUMB_BITS;
    const int partial = static_cast<int>(bits % GMP_NUMB_BITS);
    if (partial && (value->_mp_d[remaining] & ((uint64_t{1} << partial) - 1)))
        return true;
    while (remaining > 0) {
        if (value->_mp_d[--remaining])
            return true;
    }
    return false;
}

inline bool
RoundUp(mpf_srcptr value, RefOrbitLeadingBits leading, int discarded)
{
    // At the zero/minimum-subnormal midpoint all 64 bits are discarded.
    // The retained integer there is zero, so only a nonempty tail breaks a tie.
    const uint64_t half = uint64_t{1} << (discarded - 1);
    const uint64_t residue = leading.Window & (half + (half - 1));
    return residue > half || (residue == half && ((leading.Window & (half << 1)) != 0 ||
                                                  NonzeroTail(value, leading.TailBits)));
}

inline RefOrbitSample<double>
Native(mpf_srcptr value, RefOrbitLeadingBits leading, uint64_t sign)
{
    const auto e = leading.Exponent;
    if (e < MinExponent || e > Bias + 1) {
        // MPIR's native underflow convention is +0. Keep it for the probe.
        // Round once in multiples of 2^-1074, including a carry to min-normal.
        const double control = mpf_get_d(value);
        if (e > Bias + 1)
            return {control, std::bit_cast<double>(sign | (uint64_t{2 * Bias + 1} << FractionBits))};
        if (e < SubnormalExponent)
            return {control, std::bit_cast<double>(sign)};
        const int shift = WindowBits + SubnormalExponent - static_cast<int>(e);
        const uint64_t units = shift == WindowBits ? 0 : leading.Window >> shift;
        return {control, std::bit_cast<double>(sign | (units + RoundUp(value, leading, shift)))};
    }
    const uint64_t bits = sign | (static_cast<uint64_t>(e + Bias - 1) << FractionBits) |
                          ((leading.Window >> GuardBits) & Fraction);
    // Adjacent positive magnitudes are adjacent encodings, including the
    // carry to a new binade and the max-finite to infinity transition.
    return {std::bit_cast<double>(bits),
            std::bit_cast<double>(bits + RoundUp(value, leading, GuardBits))};
}

inline RefOrbitSample<HDRFloat<double>>
Extended(mpf_srcptr value, RefOrbitLeadingBits leading, uint64_t sign)
{
    // The probe still consumes the MPIR [1/2,1) encoding. Publish the
    // same [1,2) representation as a device sample. Some consumers use
    // the stored exponent for alignment before reducing the mantissa.
    const auto e = static_cast<int32_t>(leading.Exponent);
    const uint64_t bits =
        sign | (uint64_t{Bias - 1} << FractionBits) | ((leading.Window >> GuardBits) & Fraction);
    const uint64_t rounded = bits + RoundUp(value, leading, GuardBits);
    // Multiplication by two is exact here. A carry to 1.0 is already
    // normalized. At the minimum exponent retain the representable form.
    constexpr uint64_t one = uint64_t{Bias} << FractionBits;
    const bool scale = (rounded & ~Sign) < one && e > std::numeric_limits<int32_t>::min();
    const auto normalized = rounded + (uint64_t{scale} << FractionBits);
    return {{e, std::bit_cast<double>(bits)}, {e - int32_t{scale}, std::bit_cast<double>(normalized)}};
}
} // namespace RefOrbitPublication

template <class T>
inline RefOrbitSample<T>
ProjectRefOrbitSample(mpf_srcptr value)
{
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, HDRFloat<double>>) {
        if (value->_mp_size == 0)
            return {};
        const auto leading = RefOrbitPublication::ReadLeadingBits(value);
        const uint64_t sign = value->_mp_size < 0 ? RefOrbitPublication::Sign : 0;
        if constexpr (std::is_same_v<T, double>)
            return RefOrbitPublication::Native(value, leading, sign);
        else
            return RefOrbitPublication::Extended(value, leading, sign);
    } else if constexpr (std::is_same_v<T, float>) {
        const auto reduced = static_cast<float>(mpf_get_d(value));
        return {reduced, reduced};
    } else {
        const T reduced{value};
        return {reduced, reduced};
    }
}

// MT3 and MT9 historically pass the exponent returned by mpf_get_2exp_d
// through verbatim, including exponent zero for zero. ST stores HDR's
// sentinel instead. Keep both probe conventions. Published HDR doubles
// have a single zero representation across the reference backends.
template <class T>
inline RefOrbitSample<T>
ProjectPipelinedRefOrbitSample(mpf_srcptr value)
{
    if constexpr (std::is_same_v<T, HDRFloat<double>> || std::is_same_v<T, HDRFloat<float>>) {
        if (value->_mp_size == 0) {
            if constexpr (std::is_same_v<T, HDRFloat<double>>)
                return {T{0, 0}, T{}};
            else
                return {T{0, 0}, T{0, 0}};
        }
    }
    return ProjectRefOrbitSample<T>(value);
}
} // namespace FractalShark
