#include "stdafx.h"
#include "ConsoleLog.h"
#include "NewtonCertificate.h"

#include <algorithm>
#include <limits>

namespace FractalShark::Newton {
namespace {
// Every value is an integer in units of 2^-bits. Products retain both
// operands' fractional bits until their entire numerator has been formed.
struct Integer {
    mpz_t Value;
    Integer() { mpz_init(Value); }
    ~Integer() { mpz_clear(Value); }
    Integer(const Integer &) = delete;
    Integer &operator=(const Integer &) = delete;
    operator mpz_ptr() { return Value; }
    operator mpz_srcptr() const { return Value; }
};

struct Point {
    Integer X, Y;
};

bool
Encode(Integer &out, mpf_srcptr value, mp_bitcnt_t bits)
{
    // Extra limbs cover MPIR's partially used leading limb and carry limb.
    // Reject any off-grid center instead of silently moving the proposal.
    mpf_t scaled;
    mpf_init2(scaled, mpf_get_prec(value) + 3 * GMP_NUMB_BITS);
    mpf_mul_2exp(scaled, value, bits);
    const bool exact = mpf_integer_p(scaled) != 0;
    if (exact)
        mpz_set_f(out, scaled);
    mpf_clear(scaled);
    return exact;
}

void
NormUp(Integer &out, const Point &z)
{
    mpz_mul(out, z.X, z.X);
    mpz_addmul(out, z.Y, z.Y);
    mpz_sqrt(out, out);
    mpz_add_ui(out, out, 1);
}

void
Lower(Integer &out, const Point &z)
{
    mpz_abs(out, mpz_cmpabs(z.X, z.Y) >= 0 ? z.X.Value : z.Y.Value);
}

// Return an upper norm as a short significand and binary shift. Rounding
// each absolute component up before the square root is essential. An
// understated slope norm would invalidate the secant enclosure.
mp_bitcnt_t
ScaledNorm(Integer &out, const Point &z, Point &scratch, mp_bitcnt_t retained)
{
    const auto width = std::max(mpz_sizeinbase(z.X, 2), mpz_sizeinbase(z.Y, 2));
    if (!retained || width <= retained) {
        NormUp(out, z);
        return 0;
    }
    const auto shift = static_cast<mp_bitcnt_t>(width - retained);
    mpz_abs(scratch.X, z.X);
    mpz_abs(scratch.Y, z.Y);
    mpz_cdiv_q_2exp(scratch.X, scratch.X, shift);
    mpz_cdiv_q_2exp(scratch.Y, scratch.Y, shift);
    NormUp(out, scratch);
    return shift;
}

// Multiply by the short significand first. Restore every discarded bit
// position before rounding the numerator, including for very small radii.
void
ScaledProduct(Integer &out, const Integer &factor, const Integer &value, mp_bitcnt_t shift)
{
    mpz_mul(out, factor, value);
    mpz_mul_2exp(out, out, shift);
}

// The two units cover flooring the real and imaginary coordinates separately.
void
AdvanceRadius(
    Integer &radius, const Integer &twiceNorm, mp_bitcnt_t shift, mp_bitcnt_t bits, Integer &scratch)
{
    ScaledProduct(scratch, twiceNorm, radius, shift);
    mpz_addmul(scratch, radius, radius);
    mpz_swap(radius, scratch);
    mpz_cdiv_q_2exp(radius, radius, bits);
    mpz_add_ui(radius, radius, 2);
}
Certificate
Scan(const mpf_complex &candidate,
     const mpf_complex &comparison,
     uint64_t period,
     mp_bitcnt_t goal,
     const mpf_complex *seed,
     mpf_srcptr searchRadiusSquared,
     Isolation isolation,
     mp_bitcnt_t retained,
     bool (*cancel)())
{
    constexpr mp_bitcnt_t guard = 384;
    if (period == 0 || goal == 0 || goal > (std::numeric_limits<mp_bitcnt_t>::max)() / 2 - guard)
        return Certificate::Inconclusive;
    const mp_bitcnt_t bits = goal + guard;
    Point c, delta, z, d, scratch;
    if (!Encode(c.X, candidate.re, bits) || !Encode(c.Y, candidate.im, bits) ||
        !Encode(delta.X, comparison.re, bits) || !Encode(delta.Y, comparison.im, bits))
        return Certificate::Inconclusive;
    mpz_sub(delta.X, delta.X, c.X);
    mpz_sub(delta.Y, delta.Y, c.Y);
    Integer one, radius, h, lower, u, v, e, r, t, a, b, residual;
    mpz_setbit(one, bits);
    mpz_setbit(radius, guard + 1);
    NormUp(h, delta);
    if (mpz_cmp(h, radius) > 0)
        return Certificate::Inconclusive;
    if (seed) {
        // The root, not just the rounded coordinate, must be in the
        // original search disk. Reserve the entire certified error epsilon.
        if (!Encode(scratch.X, seed->re, bits) || !Encode(scratch.Y, seed->im, bits) ||
            !Encode(a, searchRadiusSquared, 2 * bits) || mpz_sgn(a.Value) < 0)
            return Certificate::Inconclusive;
        mpz_sub(scratch.X, scratch.X, c.X);
        mpz_sub(scratch.Y, scratch.Y, c.Y);
        NormUp(b, scratch);
        mpz_setbit(u, guard);
        mpz_add(b, b, u);
        mpz_mul(b, b, b);
        if (mpz_cmp(b, a) > 0)
            return Certificate::Inconclusive;
        if (isolation == Isolation::SearchRegion) {
            mpz_sqrt(a, a);
            mpz_add_ui(a, a, 1);
            mpz_mul_2exp(a, a, 1);
            if (mpz_cmp(a, radius) > 0)
                mpz_set(radius, a);
        }
    }
    for (uint64_t i = 0; i < period; ++i) {
        if (cancel && (i % 64 == 0) && cancel())
            return Certificate::Cancelled;
        if (mpz_cmp(r, one) > 0)
            return Certificate::Inconclusive;
        if (i && period % i == 0) {
            Lower(lower, z);
            if (mpz_cmp(lower, r) <= 0)
                return Certificate::Inconclusive;
        }
        const auto zShift = ScaledNorm(u, z, scratch, retained);
        const auto dShift = ScaledNorm(v, d, scratch, retained);
        mpz_mul_2exp(u, u, 1);

        // t bounds all secants over the parameter disk. It consumes the
        // previous orbit radius r and derivative, before either advances.
        ScaledProduct(a, v, r, dShift);
        mpz_addmul(a, t, r);
        mpz_mul_2exp(a, a, 1);
        ScaledProduct(b, u, t, zShift);
        mpz_add(a, a, b);
        mpz_cdiv_q_2exp(t, a, bits);
        mpz_add_ui(t, t, 2);
        AdvanceRadius(e, u, zShift, bits, a);
        AdvanceRadius(r, u, zShift, bits, a);
        mpz_add(r, r, radius);

        mpz_mul(a, z.X, d.X);
        mpz_submul(a, z.Y, d.Y);
        mpz_mul(b, z.X, d.Y);
        mpz_addmul(b, z.Y, d.X);
        mpz_fdiv_q_2exp(d.X, a, bits - 1);
        mpz_add(d.X, d.X, one);
        mpz_fdiv_q_2exp(d.Y, b, bits - 1);

        mpz_mul(a, z.X, z.X);
        mpz_submul(a, z.Y, z.Y);
        mpz_mul(b, z.X, z.Y);
        mpz_fdiv_q_2exp(z.X, a, bits);
        mpz_add(z.X, z.X, c.X);
        mpz_fdiv_q_2exp(z.Y, b, bits - 1);
        mpz_add(z.Y, z.Y, c.Y);
    }
    Lower(lower, d);
    mpz_sub(lower, lower, t);
    if (mpz_sgn(lower.Value) <= 0)
        return Certificate::Inconclusive;
    // radius >= 2 epsilon. Bounding the center residual by margin *
    // epsilon establishes both self-mapping and the final correction.
    NormUp(residual, z);
    mpz_add(residual, residual, e);
    // Grid.normUp(0) is one grid unit. Include its secant allowance
    // even at the center so the same inequality verifies both points.
    mpz_mul_2exp(residual, residual, bits);
    mpz_add(residual, residual, t);
    mpz_mul_2exp(lower, lower, guard);
    if (mpz_cmp(residual, lower) > 0) {
        // Both sides use the same scale. Their bit lengths separate a near
        // miss from a failed trajectory without converting to machine floats.
        if (!retained)
            FractalSharkLog::LogLine(__FILE__, __LINE__)
                << "Newton correction outside certificate period=" << period << " goal=" << goal
                << " residualBits=" << mpz_sizeinbase(residual, 2)
                << " allowedBits=" << mpz_sizeinbase(lower, 2)
                << " orbitErrorBits=" << mpz_sizeinbase(e, 2)
                << " secantErrorBits=" << mpz_sizeinbase(t, 2);
        return Certificate::Inconclusive;
    }
    if (mpz_sgn(delta.X.Value) == 0 && mpz_sgn(delta.Y.Value) == 0)
        return Certificate::Verified;

    // The comparison residual uses z + delta*d at double grid precision.
    // Round its Euclidean norm upward before adding the secant allowance.
    mpz_mul(a, z.X, one);
    mpz_addmul(a, delta.X, d.X);
    mpz_submul(a, delta.Y, d.Y);
    mpz_mul(b, z.Y, one);
    mpz_addmul(b, delta.X, d.Y);
    mpz_addmul(b, delta.Y, d.X);
    mpz_mul(a, a, a);
    mpz_addmul(a, b, b);
    mpz_cdiv_q_2exp(a, a, 2 * bits);
    mpz_sqrt(a, a);
    mpz_add_ui(a, a, 1);
    mpz_add(a, a, e);
    mpz_mul_2exp(a, a, bits);
    mpz_addmul(a, h, t);
    return mpz_cmp(a, lower) <= 0 ? Certificate::Verified : Certificate::Inconclusive;
}
} // namespace

Certificate
Verify(const mpf_complex &candidate,
       const mpf_complex &comparison,
       uint64_t period,
       mp_bitcnt_t goal,
       bool (*cancel)())
{
    // Independent full-width comparison for two proposed coordinates.
    return Scan(
        candidate, comparison, period, goal, nullptr, nullptr, Isolation::RecoveredRoot, 0, cancel);
}

Certificate
VerifyRefinement(const mpf_complex &candidate,
                 const mpf_complex &seed,
                 uint64_t period,
                 mp_bitcnt_t goal,
                 mpf_srcptr searchRadiusSquared,
                 Isolation isolation,
                 bool (*cancel)())
{
    // Only intermediate upper bounds are shortened. The center, proper
    // divisors and final tests always use the original grid.
    constexpr mp_bitcnt_t retainedBits = 128;
    const auto result = Scan(
        candidate, candidate, period, goal, &seed, searchRadiusSquared, isolation, retainedBits, cancel);
    if (result != Certificate::Inconclusive)
        return result;
    // Retry the identical disk before starting another GPU trajectory.
    return Scan(candidate, candidate, period, goal, &seed, searchRadiusSquared, isolation, 0, cancel);
}
} // namespace FractalShark::Newton
