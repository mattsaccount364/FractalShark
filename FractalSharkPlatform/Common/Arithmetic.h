#pragma once

// MPIR and GMP expose the same numeric types but reverse the output arguments
// of the mantissa/exponent conversion. Keep that choice local to this interface.
#ifdef _WIN32
#include <mpir.h>
#else
#include <gmp.h>
#endif

namespace FractalShark::Platform {
inline auto
MantissaExponent(double *mantissa, mpf_srcptr value)
{
#ifdef _WIN32
    return mpf_get_2exp_d(mantissa, value);
#else
    long exponent;
    *mantissa = mpf_get_d_2exp(&exponent, value);
    return exponent;
#endif
}
} // namespace FractalShark::Platform
