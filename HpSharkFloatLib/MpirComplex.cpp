#include "MpirComplex.h"
#include <algorithm>

#include <climits>

namespace FractalShark {

namespace {

void
CalculateAbsSquared(
    mpf_t outAbs2, const mpf_t re, const mpf_t im, mpf_t realSquare, mpf_t imaginarySquare)
{
    mpf_mul(realSquare, re, re);
    mpf_mul(imaginarySquare, im, im);
    mpf_add(outAbs2, realSquare, imaginarySquare);
}

} // namespace

// ============================================================
// mpf_complex helpers
// ============================================================

void
mpf_complex_init(mpf_complex &z, mp_bitcnt_t prec)
{
    mpf_init2(z.re, prec);
    mpf_init2(z.im, prec);
}

void
mpf_complex_clear(mpf_complex &z)
{
    mpf_clear(z.re);
    mpf_clear(z.im);
}

void
mpf_complex_set(mpf_complex &dst, const mpf_complex &src)
{
    mpf_set(dst.re, src.re);
    mpf_set(dst.im, src.im);
}

void
mpf_complex_set_ui(mpf_complex &z, unsigned long re, unsigned long im)
{
    mpf_set_ui(z.re, re);
    mpf_set_ui(z.im, im);
}

void
mpf_complex_sub(mpf_complex &out, const mpf_complex &a, const mpf_complex &b)
{
    mpf_sub(out.re, a.re, b.re);
    mpf_sub(out.im, a.im, b.im);
}

void
mpf_complex_add(mpf_complex &out, const mpf_complex &a, const mpf_complex &b)
{
    mpf_add(out.re, a.re, b.re);
    mpf_add(out.im, a.im, b.im);
}

void
mpf_complex_norm(mpf_t out, const mpf_complex &z, mpf_t t1, mpf_t t2)
{
    CalculateAbsSquared(out, z.re, z.im, t1, t2);
}

int
approx_ilogb_mpf(const mpf_t x)
{
    if (mpf_cmp_ui(x, 0) == 0)
        return INT32_MIN;
    long exp2;
    (void)mpf_get_d_2exp(&exp2, x);
    return int(exp2 - 1);
}

int
approx_ilogb_mpf_abs2(const mpf_t re, const mpf_t im, mpf_t t1, mpf_t t2, mpf_t outAbs2)
{
    CalculateAbsSquared(outAbs2, re, im, t1, t2);
    return approx_ilogb_mpf(outAbs2);
}

mp_bitcnt_t
ChooseDerivPrec_ImaginaStyle(mp_bitcnt_t coordPrec,
                             int scaleExp2,
                             int coordExp2MaxAbs,
                             mp_bitcnt_t minPrec)
{
    // Compute both exponent differences in a wide signed type. Zero has
    // the INT32_MIN exponent sentinel, and a finite seed may be so small
    // that the relative-precision estimate has no positive range. In
    // either case use the full slope instead of wrapping the unsigned width.
    constexpr int64_t guardBits = 32;
    constexpr int64_t precisionDivisor = 4;
    const int64_t exponentCap = guardBits + coordExp2MaxAbs;
    const auto lost = exponentCap < 0 ? static_cast<mp_bitcnt_t>(-exponentCap) : 0;
    if (lost >= coordPrec)
        return coordPrec;
    const auto cap = coordPrec - lost;
    // Phase A normally requests 256 bits beyond the feature scale. When a
    // wider coordinate is requested independently, apply the same quarter-
    // width rule to that implied scale. A fixed short slope can otherwise
    // limit progress to a few hundred bits per full orbit.
    constexpr int64_t scaleMargin = 256;
    const int64_t implied = static_cast<int64_t>(coordPrec) - scaleMargin;
    const int64_t depth = (std::max)(-static_cast<int64_t>(scaleExp2), implied);
    const int64_t estimate = (guardBits + depth) / precisionDivisor;
    const auto requested = estimate > 0 ? static_cast<mp_bitcnt_t>(estimate) : 0;
    const auto width = requested > minPrec ? requested : minPrec;
    return width == 0 ? coordPrec : (width < cap ? width : cap);
}

} // namespace FractalShark
