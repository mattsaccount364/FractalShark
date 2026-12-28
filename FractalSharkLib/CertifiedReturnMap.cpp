#include "stdafx.h"
#include "CertifiedReturnMap.h"

#include "AbortMonitor.h"
#include "Arithmetic.h"
#include "ScopedMpir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <immintrin.h>
#include <limits>
#include <optional>

namespace FractalShark::ReturnMap {
namespace {

constexpr uint32_t InitialFractionBits = 128;
constexpr uint32_t MaximumFractionBits = 512;
// The upper norm q lies in [2^e, 2^(e+1)). The next power above
// 2q leaves room for a moving return without inflating the entire
// interior enclosure more than fourfold in input magnitude.
constexpr int64_t DomainExponentOffset = 2;

// All values are local to the currently installed MPIR allocator. Neither
// a scratch integer nor a projected endpoint can outlive its caller TLS.
struct Scalar {
    mpf_t Value;
    explicit Scalar(mp_bitcnt_t bits) { mpf_init2(Value, bits); }
    ~Scalar() { mpf_clear(Value); }
    Scalar(const Scalar &) = delete;
    Scalar &operator=(const Scalar &) = delete;
};

struct Point {
    Scalar X, Y;
    explicit Point(mp_bitcnt_t bits) : X(bits), Y(bits) {}
    void
    Set(mpf_srcptr x, mpf_srcptr y)
    {
        mpf_set(X.Value, x);
        mpf_set(Y.Value, y);
    }
};

struct Integer {
    mpz_t Value;
    Integer() { mpz_init(Value); }
    ~Integer() { mpz_clear(Value); }
    Integer(const Integer &) = delete;
    Integer &operator=(const Integer &) = delete;
};

struct Gaussian {
    Integer X, Y;
    void
    Set(const Gaussian &other)
    {
        mpz_set(X.Value, other.X.Value);
        mpz_set(Y.Value, other.Y.Value);
    }
};

// Keep every product exact, including the cross products. All destinations
// of Product and Difference are distinct from both operands.
void
Product(Gaussian &out, const Gaussian &a, const Gaussian &b)
{
    mpz_mul(out.X.Value, a.X.Value, b.X.Value);
    mpz_submul(out.X.Value, a.Y.Value, b.Y.Value);
    mpz_mul(out.Y.Value, a.X.Value, b.Y.Value);
    mpz_addmul(out.Y.Value, a.Y.Value, b.X.Value);
}

void
Difference(Gaussian &out, const Gaussian &a, const Gaussian &b)
{
    mpz_sub(out.X.Value, a.X.Value, b.X.Value);
    mpz_sub(out.Y.Value, a.Y.Value, b.Y.Value);
}

void
SquaredNorm(Integer &out, const Gaussian &a)
{
    mpz_mul(out.Value, a.X.Value, a.X.Value);
    mpz_addmul(out.Value, a.Y.Value, a.Y.Value);
}

void
AddShifted(Gaussian &out, const Gaussian &a, mp_bitcnt_t shift)
{
    Integer temp;
    mpz_mul_2exp(temp.Value, a.X.Value, shift);
    mpz_add(out.X.Value, out.X.Value, temp.Value);
    mpz_mul_2exp(temp.Value, a.Y.Value, shift);
    mpz_add(out.Y.Value, out.Y.Value, temp.Value);
}

// Divide by a nonzero complex integer using its conjugate, then discard
// less than one unit of the target grid in each signed coordinate.
void
Quotient(Gaussian &out, const Gaussian &numerator, const Gaussian &denominator, mp_bitcnt_t shift)
{
    Integer norm;
    SquaredNorm(norm, denominator);
    mpz_mul(out.X.Value, numerator.X.Value, denominator.X.Value);
    mpz_addmul(out.X.Value, numerator.Y.Value, denominator.Y.Value);
    mpz_mul(out.Y.Value, numerator.Y.Value, denominator.X.Value);
    mpz_submul(out.Y.Value, numerator.X.Value, denominator.Y.Value);
    for (auto *component : {&out.X, &out.Y}) {
        mpz_mul_2exp(component->Value, component->Value, shift);
        mpz_tdiv_q(component->Value, component->Value, norm.Value);
    }
}

RefOrbitErrorBound
Sum(RefOrbitErrorBound a, RefOrbitErrorBound b)
{
    return RefOrbitErrorBound::Add(a, b);
}
RefOrbitErrorBound
Times(RefOrbitErrorBound a, RefOrbitErrorBound b)
{
    return RefOrbitErrorBound::Multiply(a, b);
}
RefOrbitErrorBound
Scale(RefOrbitErrorBound a, int64_t shift)
{
    return RefOrbitErrorBound::ScaleByPowerOfTwo(a, shift);
}
// Do not charge a minimum binary64 subnormal for an exactly zero
// component. Real-axis returns can be much smaller than that unit.
RefOrbitErrorBound
ComponentMagnitude(mpf_srcptr x)
{
    return mpf_sgn(x) == 0 ? RefOrbitErrorBound{} : RefOrbitErrorBound::FromMpfUpper(x);
}

// Write X_j = z_j + a_j*d + b_j*d^2 + e_j, where z_j is the *second*
// direct block and d = u^2-r1^2. For |u| <= U, |d| <= 2 U^2.
// L, B and T majorize the two polynomial contributions and the remainder.
// This comparison is between two rounded ST trajectories with the same c.
struct Envelope {
    RefOrbitErrorBound Linear, Quadratic, Tail, Coordinate;
    int64_t Precision{};
    int64_t DomainExponent{};

    RefOrbitErrorBound
    Noise(RefOrbitErrorBound radius) const
    {
        // SingleThreaded.step_error in Euclidean units. ||z||_1^2 <= 2 |z|^2.
        // Charge both the real template and the hypothetical direct orbit.
        return Scale(Sum(Scale(Times(radius, radius), 6), Scale(Coordinate, 1)), 1 - Precision);
    }

    void
    Start(int64_t exponent, mp_bitcnt_t bits, mpf_srcptr cx, mpf_srcptr cy)
    {
        DomainExponent = exponent;
        Precision = static_cast<int64_t>(bits);
        Coordinate = Sum(ComponentMagnitude(cx), ComponentMagnitude(cy));
        Linear = RefOrbitErrorBound::PowerOfTwo(2 * exponent + 1);
        Quadratic = {};
        // Include the first squaring even for the knot at zero (the copy of c is exact).
        Tail = Noise(RefOrbitErrorBound::PowerOfTwo(exponent));
    }

    RefOrbitErrorBound
    Radius() const
    {
        return Sum(Sum(Linear, Quadratic), Tail);
    }

    void
    Advance(RefOrbitErrorBound z)
    {
        const auto twiceZ = Scale(z, 1);
        const auto cross = Times(Sum(Scale(Linear, 1), Quadratic), Quadratic);
        const auto growth = Sum(Scale(Sum(z, Sum(Linear, Quadratic)), 1), Tail);
        Tail = Sum(Sum(Times(growth, Tail), cross), Noise(Sum(z, Radius())));
        Quadratic = Sum(Times(twiceZ, Quadratic), Times(Linear, Linear));
        Linear = Times(twiceZ, Linear);
    }
};

// Use signed fixed point in units U*2^-b. The fitted polynomial H maps
// t=(u/U)^2 to the next normalized return. Its coefficients have b fractional
// bits and the input t has 2b. Horner evaluation ends on the 5b grid.
class Polynomial {
public:
    explicit Polynomial(mp_bitcnt_t bits)
        : Endpoint(MaximumFractionBits + 3 * GMP_NUMB_BITS), m_Scratch(bits + 3 * GMP_NUMB_BITS)
    {
    }

    Point Endpoint;

    bool
    Fit(const Envelope &box, const Point &r1, const Point &r2, mpf_srcptr x, mpf_srcptr y, uint32_t bits)
    {
        m_Bits = bits;
        m_Exponent = box.DomainExponent;
        Gaussian y2, t1, t2, separation, h1, h2, dt, det, first, second, numerator, t11, t22;
        Encode(m_Constant, r1.X.Value, r1.Y.Value);
        Encode(y2, r2.X.Value, r2.Y.Value);
        Encode(m_Center, x, y);
        Product(t1, m_Constant, m_Constant);
        Product(t2, y2, y2);
        Difference(separation, t2, t1);
        // Bounds on the Lagrange basis over the unit disk. The zero node
        // contributes at most 4/(d01*d02), each other node at most 2/(di0*d12).
        const auto inverseDistance = [&](const Gaussian &t) {
            Integer norm;
            SquaredNorm(norm, t);
            if (mpz_sgn(norm.Value) == 0)
                return RefOrbitErrorBound{};
            const int64_t power = static_cast<int64_t>((mpz_sizeinbase(norm.Value, 2) - 1) / 2);
            return RefOrbitErrorBound::PowerOfTwo(2 * static_cast<int64_t>(bits) - power);
        };
        const auto a = inverseDistance(t1);
        const auto b = inverseDistance(t2);
        const auto c = inverseDistance(separation);
        if (a.IsZero() || b.IsZero() || c.IsZero())
            return false;
        const auto lambda = Sum(Scale(Times(a, b), 2), Scale(Times(Sum(a, b), c), 1));

        Difference(h1, y2, m_Constant);
        Difference(h2, m_Center, m_Constant);
        Product(dt, t1, t2);
        Product(det, dt, separation);
        Product(t11, t1, t1);
        Product(t22, t2, t2);
        Product(first, h1, t22);
        Product(second, h2, t11);
        Difference(numerator, first, second);
        Quotient(m_Linear, numerator, det, 2 * bits);
        Product(first, h2, t1);
        Product(second, h1, t2);
        Difference(numerator, first, second);
        Quotient(m_Quadratic, numerator, det, 4 * bits);

        // Bound the residual of the actual coefficients at the two
        // nonzero nodes exactly. The constant node is matched by construction.
        if (!Matches(t1, y2) || !Matches(t2, m_Center))
            return false;
        const auto one = RefOrbitErrorBound::PowerOfTwo(0);
        const auto grid = RefOrbitErrorBound::PowerOfTwo(1 - static_cast<int64_t>(bits));
        const auto remainder = Scale(box.Tail, -m_Exponent);
        // K bounds the derivative of the underlying quadratic on |t|<=1.
        // A clipped knot moves by at most 2h and its output by h. Include
        // 2h fitted residual plus h for the final truncation on every evaluation.
        m_Slope = Scale(Sum(box.Linear, Scale(box.Quadratic, 1)), -1 - m_Exponent);
        const auto three = Sum(one, Scale(one, 1));
        m_Charge = Sum(Times(Sum(one, lambda), remainder),
                       Times(Sum(one, Times(lambda, Sum(three, Scale(m_Slope, 1)))), grid));
        m_Error = grid;
        Decode();
        return m_Charge.IsFinite();
    }

    // Return the first unmet proof obligation, or nullptr for a certified
    // endpoint. Only a failure at the final working width is reported.
    const char *
    Step(RefOrbitPrecisionSchedule &gaps, RefOrbitSampleFormat format, double &minimum)
    {
        const auto mag = Scale(Magnitude(Endpoint.X.Value, Endpoint.Y.Value), -m_Exponent);
        if (!RefOrbitErrorBound::Less(Sum(mag, m_Error), RefOrbitErrorBound::PowerOfTwo(0)))
            return "input disk outside domain";
        const auto inputError = Times(Sum(Scale(mag, 1), m_Error), m_Error);
        m_Error = Sum(Times(m_Slope, inputError), m_Charge);
        Gaussian t, next;
        Product(t, m_Center, m_Center);
        Evaluate(next, t);
        mpz_tdiv_q_2exp(m_Center.X.Value, next.X.Value, 4 * m_Bits);
        mpz_tdiv_q_2exp(m_Center.Y.Value, next.Y.Value, 4 * m_Bits);
        // Ensure both the integer conversion and power-of-two rescaling fit
        // the destination exactly even for an escaping last return.
        if (mpz_sizeinbase(m_Center.X.Value, 2) > m_Bits + GMP_NUMB_BITS ||
            mpz_sizeinbase(m_Center.Y.Value, 2) > m_Bits + GMP_NUMB_BITS)
            return "endpoint width";
        Decode();
        if (!gaps.CertifyDisk(
                Endpoint.X.Value, Endpoint.Y.Value, format, Scale(m_Error, m_Exponent), minimum))
            return "endpoint gap";
        return nullptr;
    }

private:
    void
    Evaluate(Gaussian &out, const Gaussian &t) const
    {
        Gaussian middle;
        Product(middle, m_Quadratic, t);
        AddShifted(middle, m_Linear, 2 * m_Bits);
        Product(out, middle, t);
        AddShifted(out, m_Constant, 4 * m_Bits);
    }

    bool
    Matches(const Gaussian &t, const Gaussian &target) const
    {
        Gaussian value, residual, scaled;
        Evaluate(value, t);
        AddShifted(scaled, target, 4 * m_Bits);
        Difference(residual, value, scaled);
        Integer norm;
        SquaredNorm(norm, residual);
        // Strictly less than (2h * 2^(5b))^2.
        return mpz_sizeinbase(norm.Value, 2) <= 8 * m_Bits + 4;
    }

    void
    Encode(Gaussian &out, mpf_srcptr x, mpf_srcptr y)
    {
        const auto round = [&](mpz_ptr destination, mpf_srcptr source) {
            mpf_mul_2exp(m_Scratch.Value, source, static_cast<mp_bitcnt_t>(m_Bits - m_Exponent));
            mpz_set_f(destination, m_Scratch.Value);
        };
        round(out.X.Value, x);
        round(out.Y.Value, y);
    }

    void
    Decode()
    {
        const auto restore = [&](mpf_ptr destination, mpz_srcptr source) {
            mpf_set_z(destination, source);
            mpf_div_2exp(destination, destination, static_cast<mp_bitcnt_t>(m_Bits - m_Exponent));
        };
        restore(Endpoint.X.Value, m_Center.X.Value);
        restore(Endpoint.Y.Value, m_Center.Y.Value);
    }

    Scalar m_Scratch;
    Gaussian m_Constant, m_Linear, m_Quadratic, m_Center;
    RefOrbitErrorBound m_Error, m_Charge, m_Slope;
    int64_t m_Exponent{};
    uint32_t m_Bits{};
};

// Preserve the ST rounding sites, including doubling before the imaginary
// product. The two destinations never alias the read-only current pair.
class DirectSteps {
public:
    DirectSteps(mpf_srcptr cx, mpf_srcptr cy, mpf_ptr x, mpf_ptr y, Platform::TaskWorkers *workers)
        : m_Cx(cx), m_Cy(cy), m_X(x), m_Y(y), m_Next(mpf_get_prec(x)), m_Sum(mpf_get_prec(x)),
          m_Difference(mpf_get_prec(x)), m_Double(mpf_get_prec(x))
    {
        if (workers) {
            m_Workers.emplace(
                *workers,
                2,
                [this](size_t role) {
                    MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                    auto &request = m_Mail[role].Requested;
                    for (;;) {
                        while (!request.load(std::memory_order_acquire)) {
                            if (m_Stop.load(std::memory_order_acquire))
                                return;
                            _mm_pause();
                        }
                        Compute(role);
                        request.store(false, std::memory_order_release);
                    }
                },
                [this] { m_Stop.store(true, std::memory_order_release); });
        }
    }

    void
    Finish()
    {
        if (m_Workers) {
            m_Workers->Wait();
            m_Workers.reset();
        }
    }

    // The owner can project the old pair, certify the template and update
    // stopping decisions concurrently. Only Advance publishes the new pair.
    void
    Prefetch()
    {
        if (m_Workers) {
            for (auto &box : m_Mail)
                box.Requested.store(true, std::memory_order_release);
        }
    }

    void
    Advance()
    {
        if (m_Workers) {
            for (auto &box : m_Mail) {
                while (box.Requested.load(std::memory_order_acquire)) {
                    if (m_Workers->Failed())
                        m_Workers->Wait();
                    _mm_pause();
                }
            }
        } else {
            Compute(0);
            Compute(1);
        }
        mpf_swap(m_X, m_Next.X.Value);
        mpf_swap(m_Y, m_Next.Y.Value);
    }

private:
    void
    Compute(size_t role)
    {
        if (role == 0) {
            mpf_add(m_Sum.Value, m_X, m_Y);
            mpf_sub(m_Difference.Value, m_X, m_Y);
            mpf_mul(m_Next.X.Value, m_Sum.Value, m_Difference.Value);
            mpf_add(m_Next.X.Value, m_Next.X.Value, m_Cx);
        } else {
            mpf_mul_2exp(m_Double.Value, m_X, 1);
            mpf_mul(m_Next.Y.Value, m_Double.Value, m_Y);
            mpf_add(m_Next.Y.Value, m_Next.Y.Value, m_Cy);
        }
    }

    mpf_srcptr m_Cx, m_Cy;
    mpf_ptr m_X, m_Y;
    Point m_Next;
    Scalar m_Sum, m_Difference, m_Double;
    // Each worker spins on its own line. Keep both request flags and
    // the shared stop flag off one another's cache lines.
    static constexpr size_t CacheLineBytes = 64;
    struct alignas(CacheLineBytes) Mailbox {
        std::atomic<bool> Requested{};
        std::array<std::byte, CacheLineBytes - sizeof(std::atomic<bool>)> Padding{};
    };
    std::array<Mailbox, 2> m_Mail{};
    std::atomic<bool> m_Stop{};
    // Last member so the batch joins before any of its operands are freed.
    std::optional<Platform::TaskWorkers::Batch> m_Workers;
};

} // namespace

RefOrbitErrorBound
Magnitude(mpf_srcptr x, mpf_srcptr y)
{
    return RefOrbitErrorBound::Norm(ComponentMagnitude(x), ComponentMagnitude(y));
}

bool
IsNearReturn(mpf_srcptr x, mpf_srcptr y)
{
    // Cheap component screen before the extended exponent norm.
    const auto small = [](mpf_srcptr v) {
        if (mpf_sgn(v) == 0)
            return true;
        if (v->_mp_exp > 0)
            return false;
        double mantissa;
        return Platform::MantissaExponent(&mantissa, v) <= -MinimumDepth;
    };
    return (mpf_sgn(x) != 0 || mpf_sgn(y) != 0) && small(x) && small(y) &&
           RefOrbitErrorBound::Less(Magnitude(x, y), RefOrbitErrorBound::PowerOfTwo(-MinimumDepth));
}

class Reference::State {
public:
    State(mpf_srcptr cx,
          mpf_srcptr cy,
          mpf_ptr x,
          mpf_ptr y,
          uint64_t limit,
          size_t maxBlock,
          RefOrbitSampleFormat format,
          Platform::TaskWorkers *workers)
        : m_Cx(cx), m_Cy(cy), m_X(x), m_Y(y), m_Limit(limit), m_MaxBlock(maxBlock), m_Format(format),
          m_Bits(mpf_get_prec(x)), m_Gaps(m_Bits, cx, cy), m_First(m_Bits + 2 * GMP_NUMB_BITS),
          m_Second(m_Bits + 2 * GMP_NUMB_BITS), m_Map(m_Bits), m_Direct(cx, cy, x, y, workers)
    {
        m_Stats.Parallel = workers != nullptr;
    }

    RefOrbitReturnMapStats
    Finish()
    {
        m_Direct.Finish();
        return m_Stats;
    }

    Sample
    Next(uint64_t index)
    {
        if (m_Ready) {
            // Preflight the endpoint before using the first interior sample.
            // If widening fails, the checkpoint is still exactly Z_(3p).
            if (!m_Closed && m_Phase == 0 && !PrepareBlock()) {
                if (!Recover())
                    return {Source::Cancelled, 0, nullptr, nullptr};
                m_Ready = false;
                m_Disabled = true;
                m_Block = 0;
            }
            if (m_Ready) {
                if (++m_Phase == m_Block) {
                    ++m_Stats.Endpoints;
                    m_Phase = 0;
                    if (m_Closed)
                        return {Source::Endpoint, 0, m_X, m_Y};
                    return {Source::Endpoint, 0, m_Map.Endpoint.X.Value, m_Map.Endpoint.Y.Value};
                }
                ++m_Stats.Repeated;
                return {Source::Repeat, static_cast<size_t>(m_Phase - 1), nullptr, nullptr};
            }
        }

        if (index > 1)
            m_Direct.Advance();
        ++m_Stats.Direct;
        // Park the workers at the last full checkpoint before any shortcuts.
        if (m_Block != 0 && index == 3 * m_Block)
            m_Direct.Finish();
        else if (index < m_Limit)
            m_Direct.Prefetch();

        const Sample current{Source::Direct, 0, m_X, m_Y};
        if (m_Disabled)
            return current;
        if (m_Block == 0) {
            if (index >= MinimumBlock && index <= m_Limit / 4 && index <= m_MaxBlock &&
                m_Bits >= InitialFractionBits && IsNearReturn(m_X, m_Y)) {
                const auto magnitude = Magnitude(m_X, m_Y);
                // Each attempt must start at a strictly smaller return.
                if (!RefOrbitErrorBound::Less(magnitude, m_Record))
                    return current;
                const auto exponent = magnitude.BinaryExponent() + DomainExponentOffset;
                if (exponent < -static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
                    return current;
                m_Record = magnitude;
                m_Box.Start(exponent, m_Bits, m_Cx, m_Cy);
                m_First.Set(m_X, m_Y);
                m_Block = index;
                m_Stats.Block = index;
                m_Stats.MinimumHeadroom = std::numeric_limits<double>::infinity();
                m_Stats.Reason = "training";
            }
            return current;
        }

        if (index < 2 * m_Block) {
            if (!m_Gaps.CertifyDisk(m_X, m_Y, m_Format, m_Box.Radius(), m_Stats.MinimumHeadroom)) {
                m_Block = 0;
                m_Stats.Reason = "interior gap";
                return current;
            }
            m_Box.Advance(Magnitude(m_X, m_Y));
            return {Source::Record, static_cast<size_t>(index - m_Block - 1), m_X, m_Y};
        }
        if (index == 2 * m_Block || index == 3 * m_Block) {
            const auto magnitude = Magnitude(m_X, m_Y);
            const auto domain = RefOrbitErrorBound::PowerOfTwo(m_Box.DomainExponent);
            if (!RefOrbitErrorBound::Less(magnitude, domain)) {
                m_Block = 0;
                m_Stats.Reason = "anchor outside domain";
            } else if (index == 2 * m_Block) {
                // A trapping disk that also fits the endpoint conversion
                // bins closes the induction. Every later block has these
                // same words, even when the interpolation knots collide.
                // Leave Z_(2p) untouched as the template endpoint.
                const auto radius = m_Box.Radius();
                auto headroom = m_Stats.MinimumHeadroom;
                if (RefOrbitErrorBound::Less(Sum(magnitude, radius), domain) &&
                    m_Gaps.CertifyDisk(m_X, m_Y, m_Format, radius, headroom)) {
                    m_Direct.Finish();
                    m_Closed = true;
                    m_Ready = true;
                    m_Stats.MinimumHeadroom = headroom;
                    m_Stats.Reason = "none";
                } else {
                    m_Second.Set(m_X, m_Y);
                }
            } else {
                m_Ready = true;
                m_Stats.Reason = "none";
            }
        }
        return current;
    }

private:
    bool
    PrepareBlock()
    {
        const auto maximum = static_cast<uint32_t>(std::min<mp_bitcnt_t>(m_Bits, MaximumFractionBits));
        // A retry must start from a genuine anchor. Widening a rounded
        // checkpoint cannot recover its lost bits or reset the error radius.
        bool fit = m_Stats.FractionBits == 0;
        for (;;) {
            const char *failure = nullptr;
            if (fit) {
                m_Stats.FractionBits = m_Stats.FractionBits == 0
                                           ? InitialFractionBits
                                           : std::min(maximum, 2 * m_Stats.FractionBits);
                if (!m_Map.Fit(m_Box, m_First, m_Second, m_X, m_Y, m_Stats.FractionBits))
                    failure = "unresolved interpolation";
            }
            const auto remaining = fit ? m_Stats.Endpoints + 1 : 1;
            for (uint64_t i = 0; !failure && i < remaining; ++i) {
                if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                    AbortMonitor::GetStopCalculatingGlobal())
                    return false;
                failure = m_Map.Step(m_Gaps, m_Format, m_Stats.MinimumHeadroom);
            }
            if (!failure)
                return true;
            if (m_Stats.FractionBits == maximum) {
                m_Stats.Reason = failure;
                return false;
            }
            ++m_Stats.Retries;
            fit = true;
        }
    }

    bool
    Recover()
    {
        // Replay arithmetic only. The caller already applied each accepted
        // control value and submitted its published counterpart to storage.
        const auto count = m_Stats.Endpoints * m_Block;
        if (AbortMonitor::GetStopCalculatingGlobal())
            return false;
        for (uint64_t i = 0; i < count; ++i) {
            if ((i & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal())
                return false;
            m_Direct.Advance();
            ++m_Stats.Replayed;
        }
        return true;
    }

    mpf_srcptr m_Cx, m_Cy;
    mpf_ptr m_X, m_Y;
    uint64_t m_Limit, m_MaxBlock;
    RefOrbitSampleFormat m_Format;
    mp_bitcnt_t m_Bits;
    RefOrbitPrecisionSchedule m_Gaps;
    Point m_First, m_Second;
    Polynomial m_Map;
    DirectSteps m_Direct;
    RefOrbitReturnMapStats m_Stats;
    RefOrbitErrorBound m_Record = RefOrbitErrorBound::PowerOfTwo(-MinimumDepth);
    Envelope m_Box;
    uint64_t m_Block{}, m_Phase{};
    bool m_Ready{}, m_Closed{}, m_Disabled{};
};

Reference::Reference(mpf_srcptr cx,
                     mpf_srcptr cy,
                     mpf_ptr x,
                     mpf_ptr y,
                     uint64_t limit,
                     size_t maxBlock,
                     RefOrbitSampleFormat format,
                     Platform::TaskWorkers *workers)
    : m_State(std::make_unique<State>(cx, cy, x, y, limit, maxBlock, format, workers))
{
}

Reference::~Reference() = default;

Reference::Sample
Reference::Next(uint64_t index)
{
    return m_State->Next(index);
}

RefOrbitReturnMapStats
Reference::Finish()
{
    return m_State->Finish();
}

} // namespace FractalShark::ReturnMap
