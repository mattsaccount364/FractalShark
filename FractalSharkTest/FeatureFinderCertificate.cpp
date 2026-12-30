#include "FeatureFinderCertificate.h"

#include "ConsoleLog.h"

#include <algorithm>
#include <limits>

namespace FractalShark::Tests::FeatureFinderCertificate {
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
    // The return value reports exactness. Every coordinate must be exact.
    mpf_t scaled;
    mpf_init2(scaled, mpf_get_prec(value) + 3 * GMP_NUMB_BITS);
    mpf_mul_2exp(scaled, value, bits);
    const bool exact = mpf_integer_p(scaled) != 0;
    mpz_set_f(out, scaled);
    mpf_clear(scaled);
    return exact;
}

// Let S be the nonnegative squared search radius in squared grid units.
// For any integer distance bound B, B^2 <= floor(S) iff B^2 <= S.
// The isolation scan still covers the entire original disk because
// floor(sqrt(floor(S))) + 1 is strictly larger than sqrt(S).
bool
EncodeSquaredRadius(Integer &out, mpf_srcptr squared, mp_bitcnt_t bits)
{
    if (mpf_sgn(squared) <= 0)
        return false;
    (void)Encode(out, squared, 2 * bits);
    return mpz_sgn(out.Value) > 0;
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

// Both checks use this integer recurrence. The derivative is taken at
// the old point. Keep all products signed and full width until each
// complete numerator is ready for its one floor division.
void
AdvanceCenter(Point &z,
              Point &d,
              const Point &c,
              const Integer &one,
              mp_bitcnt_t bits,
              Integer &a,
              Integer &b,
              Point &sums)
{
    if (mpz_sgn(z.Y.Value) == 0 && mpz_sgn(d.Y.Value) == 0) {
        // Includes the initial step even when the parameter is complex.
        // Preserve MPIR's specialized square for a real trajectory.
        mpz_mul(a, z.X, d.X);
        mpz_fdiv_q_2exp(d.X, a, bits - 1);
        mpz_add(d.X, d.X, one);
        mpz_mul(a, z.X, z.X);
        mpz_fdiv_q_2exp(z.X, a, bits);
        mpz_add(z.X, z.X, c.X);
        mpz_set(z.Y, c.Y);
        return;
    }

    // Reuse x+y in both (x+y)(u+v)-xu-yv and (x+y)(x-y).
    // The old d.X is dead after forming the sums and the two diagonals.
    mpz_add(sums.X, z.X, z.Y);
    mpz_add(sums.Y, d.X, d.Y);
    mpz_mul(a, z.X, d.X);
    mpz_mul(b, z.Y, d.Y);
    mpz_mul(d.X, sums.X, sums.Y);
    mpz_sub(d.X, d.X, a);
    mpz_sub(d.X, d.X, b);
    mpz_fdiv_q_2exp(d.Y, d.X, bits - 1);
    mpz_sub(a, a, b);
    mpz_fdiv_q_2exp(d.X, a, bits - 1);
    mpz_add(d.X, d.X, one);

    mpz_sub(sums.Y, z.X, z.Y);
    mpz_mul(a, sums.X, sums.Y);
    mpz_mul(b, z.X, z.Y);
    mpz_fdiv_q_2exp(z.X, a, bits);
    mpz_add(z.X, z.X, c.X);
    mpz_fdiv_q_2exp(z.Y, b, bits - 1);
    mpz_add(z.Y, z.Y, c.Y);
}

bool
ResidualWithin(const Point &z,
               const Point &d,
               const Point &delta,
               const Integer &one,
               const Integer &e,
               const Integer &t,
               const Integer &h,
               const Integer &lower,
               mp_bitcnt_t bits,
               Integer &a,
               Integer &b)
{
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
    return mpz_cmp(a, lower) <= 0;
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
            !EncodeSquaredRadius(a, searchRadiusSquared, bits))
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

        AdvanceCenter(z, d, c, one, bits, a, b, scratch);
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
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Newton correction outside certificate period=" << period << " goal=" << goal
                << " residualBits=" << mpz_sizeinbase(residual, 2)
                << " allowedBits=" << mpz_sizeinbase(lower, 2)
                << " orbitErrorBits=" << mpz_sizeinbase(e, 2)
                << " secantErrorBits=" << mpz_sizeinbase(t, 2);
        return Certificate::Inconclusive;
    }
    if (mpz_sgn(delta.X.Value) == 0 && mpz_sgn(delta.Y.Value) == 0)
        return Certificate::Verified;

    return ResidualWithin(z, d, delta, one, e, t, h, lower, bits, a, b) ? Certificate::Verified
                                                                        : Certificate::Inconclusive;
}

// The bounds in ScaledDisk.step are nonnegative. Keep 32 high bits
// rounded toward +infinity. The center and its derivative stay full width.
constexpr mp_bitcnt_t BoundBits = 32;
constexpr mp_bitcnt_t NormBits = 128;
constexpr mp_bitcnt_t ScanGuard = 384;

void
RoundBound(Integer &value)
{
    const auto width = mpz_sizeinbase(value, 2);
    if (width > BoundBits) {
        const auto shift = static_cast<mp_bitcnt_t>(width - BoundBits);
        mpz_cdiv_q_2exp(value, value, shift);
        mpz_mul_2exp(value, value, shift);
    }
}

// cap(a+b)*c. Do the multiplication before restoring the shift. Upward
// rounding happens after addition so that a low positive addend cannot
// disappear even when the summands are separated by many limbs.
void
BoundProduct(Integer &out, const Integer &a, const Integer &b, const Integer &c)
{
    mpz_add(out, a, b);
    const auto width = mpz_sizeinbase(out, 2);
    const auto shift = width > BoundBits ? static_cast<mp_bitcnt_t>(width - BoundBits) : 0;
    mpz_cdiv_q_2exp(out, out, shift);
    mpz_mul(out, out, c);
    mpz_mul_2exp(out, out, shift);
}

void
FinishBound(Integer &value, const Integer &numerator, mp_bitcnt_t bits)
{
    mpz_cdiv_q_2exp(value, numerator, bits);
    mpz_add_ui(value, value, 2);
    RoundBound(value);
}

struct Stored {
    mpf_complex Point;
    explicit Stored(mp_bitcnt_t bits) { mpf_complex_init(Point, bits); }
    ~Stored() { mpf_complex_clear(Point); }
    Stored(const Stored &) = delete;
    Stored &operator=(const Stored &) = delete;
};

// Form both components of floor(S*c - S*z/d), S = 2^bits. In
// particular, subtract the numerator before the signed floor division.
// Rounding z/d first changes the last bit for nonintegral quotients.
bool
Correct(Point &proposal,
        const Point &c,
        const Point &z,
        const Point &d,
        mp_bitcnt_t bits,
        Integer &denominator)
{
    mpz_mul(denominator, d.X, d.X);
    mpz_addmul(denominator, d.Y, d.Y);
    if (mpz_sgn(denominator.Value) == 0)
        return false;
    mpz_mul(proposal.X, z.X, d.X);
    mpz_addmul(proposal.X, z.Y, d.Y);
    mpz_mul(proposal.Y, z.Y, d.X);
    mpz_submul(proposal.Y, z.X, d.Y);
    const auto divide = [&](Integer &out, const Integer &center) {
        mpz_mul_2exp(out, out, bits);
        mpz_neg(out, out);
        mpz_addmul(out, center, denominator);
        mpz_fdiv_q(out, out, denominator);
    };
    divide(proposal.X, c.X);
    divide(proposal.Y, c.Y);
    return true;
}

Certificate
CorrectingScan(mpf_complex &destination,
               const mpf_complex &seed,
               uint64_t period,
               mp_bitcnt_t goal,
               mpf_srcptr squared,
               bool (*cancel)())
{
    if (!period || !goal || goal > (std::numeric_limits<mp_bitcnt_t>::max)() / 2 - ScanGuard ||
        mpf_get_prec(destination.re) != mpf_get_prec(destination.im))
        return Certificate::Inconclusive;
    const mp_bitcnt_t bits = goal + ScanGuard;
    const mp_bitcnt_t radiusBits = bits - ((goal + 1) / 2 + CorrectionGuard);
    Point c, start, z, d, temp;
    Integer square, search, one, tight, wide, bound, a, b, u, v, e, r, t, lower;
    if (!Encode(c.X, destination.re, bits) || !Encode(c.Y, destination.im, bits) ||
        !Encode(start.X, seed.re, bits) || !Encode(start.Y, seed.im, bits) ||
        !EncodeSquaredRadius(square, squared, bits))
        return Certificate::Inconclusive;
    mpz_setbit(one, bits);
    mpz_setbit(tight, radiusBits);
    mpz_sqrt(search, square);
    mpz_add_ui(search, search, 1);
    mpz_sub(temp.X, c.X, start.X);
    mpz_sub(temp.Y, c.Y, start.Y);
    NormUp(a, temp);
    if (mpz_cmp(a, search) > 0)
        return Certificate::Inconclusive;
    // C = 2^scale covers the original search from this displaced center.
    // The smaller disk bounds the quality of a Newton correction. The
    // larger disk identifies a unique root shared with the incumbent.
    mpz_add_ui(wide, search, 1);
    mpz_mul_2exp(wide, wide, 1);
    if (mpz_cmp(wide, tight) < 0)
        mpz_set(wide, tight);
    mpz_sub_ui(a, wide, 1);
    const auto scale = static_cast<mp_bitcnt_t>(mpz_sizeinbase(a, 2)) - radiusBits;
    for (uint64_t i = 0; i < period; ++i) {
        if (cancel && i % 64 == 0 && cancel())
            return Certificate::Cancelled;
        mpz_mul_2exp(bound, r, scale);
        if (mpz_cmp(bound, one) > 0)
            return Certificate::Inconclusive;
        if (i && period % i == 0) {
            Lower(lower, z);
            if (mpz_cmp(lower, bound) <= 0)
                return Certificate::Inconclusive;
        }
        const auto zShift = ScaledNorm(u, z, temp, NormBits);
        const auto dShift = ScaledNorm(v, d, temp, NormBits);
        mpz_mul_2exp(u, u, 1);
        // The slope enclosure consumes *old* r,t and derivative. Round
        // the orbit error, parameter radius and slope error outward.
        ScaledProduct(a, u, t, zShift);
        mpz_mul_2exp(v, v, dShift);
        mpz_mul_2exp(lower, t, scale);
        BoundProduct(b, v, lower, r);
        mpz_mul_2exp(b, b, 1);
        mpz_add(a, a, b);
        FinishBound(t, a, bits);
        mpz_mul_2exp(u, u, zShift);
        BoundProduct(a, u, e, e);
        FinishBound(e, a, bits);
        BoundProduct(a, u, bound, r);
        mpz_cdiv_q_2exp(r, a, bits);
        mpz_add(r, r, tight);
        mpz_add_ui(r, r, 2);
        RoundBound(r);
        AdvanceCenter(z, d, c, one, bits, a, b, temp);
    }

    // Both disks must map into themselves with a positive slope margin.
    Lower(lower, d);
    NormUp(bound, z);
    mpz_add(bound, bound, e);
    mpz_mul_2exp(bound, bound, bits);
    const auto self = [&](const Integer &radius, mp_bitcnt_t shift) {
        mpz_mul_2exp(a, t, shift);
        mpz_sub(a, lower, a);
        if (mpz_sgn(a.Value) <= 0)
            return false;
        mpz_mul(b, a, radius);
        return mpz_cmp(bound, b) <= 0;
    };
    if (!self(wide, scale) || !self(tight, 0))
        return Certificate::Inconclusive;

    Point proposal, actual, delta;
    if (!Correct(proposal, c, z, d, bits, a))
        return Certificate::Inconclusive;
    Integer epsilon, allowed;
    mpz_setbit(epsilon, ScanGuard);
    mpz_sub(allowed, lower, t);
    mpz_mul_2exp(allowed, allowed, ScanGuard);
    const auto accepts = [&](const Point &point) {
        mpz_sub(temp.X, point.X, start.X);
        mpz_sub(temp.Y, point.Y, start.Y);
        NormUp(a, temp);
        mpz_add(a, a, epsilon);
        mpz_mul(a, a, a);
        if (mpz_cmp(a, square) > 0)
            return false;
        mpz_sub(delta.X, point.X, c.X);
        mpz_sub(delta.Y, point.Y, c.Y);
        NormUp(bound, delta);
        return mpz_cmp(bound, tight) <= 0 &&
               ResidualWithin(z, d, delta, one, e, t, bound, allowed, bits, a, b);
    };
    if (!accepts(proposal))
        return Certificate::Inconclusive;
    // Store into a same-precision MPIR object. Read the resulting dyadics
    // back, check them independently and swap only after both checks pass.
    Stored full{bits + 3 * GMP_NUMB_BITS};
    Stored copy{mpf_get_prec(destination.re)};
    const auto store = [&](mpf_ptr out, mpf_ptr tmp, const Integer &value, Integer &read) {
        mpf_set_z(tmp, value);
        mpf_div_2exp(tmp, tmp, bits);
        mpf_set(out, tmp);
        return Encode(read, out, bits);
    };
    if (!store(copy.Point.re, full.Point.re, proposal.X, actual.X) ||
        !store(copy.Point.im, full.Point.im, proposal.Y, actual.Y) || !accepts(actual))
        return Certificate::Inconclusive;
    if (cancel && cancel())
        return Certificate::Cancelled;
    mpf_swap(destination.re, copy.Point.re);
    mpf_swap(destination.im, copy.Point.im);
    return Certificate::Verified;
}
} // namespace

Certificate
CorrectAndVerify(mpf_complex &destination,
                 const mpf_complex &seed,
                 uint64_t period,
                 mp_bitcnt_t goal,
                 mpf_srcptr squared,
                 bool (*cancel)())
{
    return CorrectingScan(destination, seed, period, goal, squared, cancel);
}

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
VerifyRecoveryPair(const mpf_complex &candidate,
                   const mpf_complex &reference,
                   const mpf_complex &seed,
                   uint64_t period,
                   mp_bitcnt_t goal,
                   mpf_srcptr searchRadiusSquared,
                   bool (*cancel)())
{
    // Center on the fresh full-width reference. Two backends that need
    // local recovery must prove uniqueness on the very same disk, even
    // when their stored proposals are on opposite sides of that root.
    return Scan(reference,
                candidate,
                period,
                goal,
                &seed,
                searchRadiusSquared,
                Isolation::RecoveredRoot,
                0,
                cancel);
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
} // namespace FractalShark::Tests::FeatureFinderCertificate
