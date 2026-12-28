#include "stdafx.h"
#include "NewtonReturnMap.h"

#include "AbortMonitor.h"
#include "CertifiedReturnMap.h"
#include "ConsoleLog.h"
#include "Environment.h"
#include "MpirOrbitEval.h"
#include "NewtonTemporaries.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>

namespace FractalShark::Newton {
namespace {

// Four anchors normally suffice while the residual is large. A second
// estimate, one node shorter, can request four more *direct* anchors.
constexpr size_t FirstCount = 4;
constexpr size_t LastCount = 8;
constexpr uint64_t MinimumReturns = 2 * LastCount;
constexpr mp_bitcnt_t InitialSlope = 64;
constexpr mp_bitcnt_t AgreementBits = 16;
constexpr mp_bitcnt_t ProposalGuard = 8;
constexpr mp_bitcnt_t SlopeGuard = 64;
constexpr uint64_t CancelStride = 64;

// The coordinate and derivative polynomials own separate scratch of the
// requested widths. All products permit the output to alias either input.
class Arithmetic {
public:
    explicit Arithmetic(mp_bitcnt_t bits) : m_Scratch(bits) {}

    void
    Product(mpf_complex &out, const mpf_complex &left, const mpf_complex &right)
    {
        auto &[x, y, a, b, norm] = m_Scratch.m_Values;
        mpf_mul(a, left.re, right.re);
        mpf_mul(b, left.im, right.im);
        mpf_sub(x, a, b);
        mpf_mul(a, left.im, right.re);
        mpf_mul(b, left.re, right.im);
        mpf_add(y, a, b);
        mpf_set(out.re, x);
        mpf_set(out.im, y);
    }

    bool
    Divide(mpf_complex &out, const mpf_complex &left, const mpf_complex &right)
    {
        auto &[x, y, a, b, norm] = m_Scratch.m_Values;
        mpf_complex_norm(norm, right, a, b);
        if (mpf_sgn(norm) == 0)
            return false;
        mpf_mul(a, left.re, right.re);
        mpf_mul(b, left.im, right.im);
        mpf_add(x, a, b);
        mpf_mul(a, left.im, right.re);
        mpf_mul(b, left.re, right.im);
        mpf_sub(y, a, b);
        mpf_div(out.re, x, norm);
        mpf_div(out.im, y, norm);
        return true;
    }

    void
    Norm(mpf_ptr destination, const mpf_complex &value)
    {
        mpf_complex_norm(destination, value, m_Scratch.m_Values[0], m_Scratch.m_Values[1]);
    }

    // Normalize only the independent variable. Values and slopes remain
    // in the original parameter units, avoiding a conversion on output.
    bool
    Node(mpf_complex &t, const mpf_complex &u, mp_bitcnt_t shift)
    {
        mpf_mul_2exp(t.re, u.re, shift);
        mpf_mul_2exp(t.im, u.im, shift);
        auto &square = m_Scratch.m_Values[4];
        Norm(square, t);
        if (mpf_cmp_ui(square, 1) > 0)
            return false;
        Product(t, t, t);
        return true;
    }

    // Chain rule for t=(u/U)^2, where U=2^-shift is fixed for the pass.
    void
    SlopeContribution(mpf_complex &out,
                      const mpf_complex &u,
                      const mpf_complex &du,
                      const mpf_complex &partial,
                      mp_bitcnt_t shift)
    {
        Product(out, u, du);
        mpf_mul_2exp(out.re, out.re, 2 * shift + 1);
        mpf_mul_2exp(out.im, out.im, 2 * shift + 1);
        Product(out, out, partial);
    }

private:
    NewtonTemporaries<mpf_t, 5> m_Scratch;
};

// Agreement only schedules work. Test the derivative as well as the
// correction in both fits. Near a root a tiny residual can hide a bad
// derivative. Only the correction admits an absolute tolerance, set
// below the requested coordinate error. The independent integer scan
// remains the sole authority for accepting the result.
class EstimateAgreement {
public:
    EstimateAgreement(Arithmetic &math, mp_bitcnt_t width, mp_bitcnt_t goal)
        : m_Math(math), m_Scratch(width), m_Squares(width)
    {
        auto &absolute = m_Squares.m_Values.back();
        mpf_set_ui(absolute, 1);
        mpf_div_2exp(absolute, absolute, 2 * (goal + ProposalGuard));
    }

    bool
    Check(const mpf_complex &lowerSlope,
          const mpf_complex &upperSlope,
          const mpf_complex &lowerStep,
          const mpf_complex &upperStep)
    {
        return Within(lowerSlope, upperSlope, Measure::Slope) &&
               Within(lowerStep, upperStep, Measure::Correction);
    }

private:
    enum class Measure { Slope, Correction };

    bool
    Within(const mpf_complex &lower, const mpf_complex &upper, Measure measure)
    {
        auto &difference = m_Scratch.m_Values.front();
        auto &[error, relative, absolute] = m_Squares.m_Values;
        mpf_complex_sub(difference, upper, lower);
        m_Math.Norm(error, difference);
        m_Math.Norm(relative, upper);
        mpf_div_2exp(relative, relative, 2 * AgreementBits);
        return mpf_cmp(error, relative) <= 0 ||
               (measure == Measure::Correction && mpf_cmp(error, absolute) <= 0);
    }

    Arithmetic &m_Math;
    NewtonTemporaries<mpf_complex, 1> m_Scratch;
    NewtonTemporaries<mpf_t, 3> m_Squares;
};

class Interpolant {
public:
    explicit Interpolant(mp_bitcnt_t bits) : m_Coefficients(bits), m_Work(bits), m_Math(bits) {}

    mpf_complex &
    Value(size_t i)
    {
        return m_Coefficients.m_Values[i];
    }

    // Convert function values to Newton divided differences in place.
    // Repeated squared inputs invalidate this interpolant, even when
    // the two original return values have different signs.
    bool
    Fit(size_t count, const std::array<mpf_complex, LastCount> &nodes)
    {
        auto &[delta, numerator] = m_Work.m_Values;
        for (size_t order = 1; order < count; ++order) {
            for (size_t j = count; j-- > order;) {
                mpf_complex_sub(delta, nodes[j], nodes[j - order]);
                mpf_complex_sub(numerator, Value(j), Value(j - 1));
                if (!m_Math.Divide(Value(j), numerator, delta))
                    return false;
            }
        }
        return true;
    }

    void
    Evaluate(size_t count,
             const std::array<mpf_complex, LastCount> &nodes,
             const mpf_complex &t,
             mpf_complex &value,
             mpf_complex *partial)
    {
        auto &delta = m_Work.m_Values[0];
        mpf_complex_set(value, Value(count - 1));
        if (partial)
            mpf_complex_set_ui(*partial, 0, 0);
        for (size_t j = count - 1; j > 0; --j) {
            mpf_complex_sub(delta, t, nodes[j - 1]);
            if (partial) {
                m_Math.Product(*partial, *partial, delta);
                mpf_complex_add(*partial, *partial, value);
            }
            m_Math.Product(value, value, delta);
            mpf_complex_add(value, value, Value(j - 1));
        }
    }

private:
    NewtonTemporaries<mpf_complex, LastCount> m_Coefficients;
    NewtonTemporaries<mpf_complex, 2> m_Work;
    Arithmetic m_Math;
};

// One pass has a single parameter and two immutable precisions. Its direct
// prefix is extended cumulatively, including when a larger fit is needed.
// The interpolation loop never writes a value into this prefix.
class Pass {
public:
    Pass(Platform::TaskWorkers &team,
         const mpf_complex &parameter,
         uint64_t period,
         mp_bitcnt_t width,
         mp_bitcnt_t slope,
         ReturnMapStats &stats)
        : m_Team(team), m_Parameter(parameter), m_Period(period), m_Width(width), m_Slope(slope),
          m_Stats(stats), m_Values(width), m_Slopes(slope), m_Coordinates(width), m_Derivatives(slope)
    {
    }

    bool
    Estimate(mpf_complex &step)
    {
        if (!FindBlock()) {
            m_Stats.Fallback = "no eligible divisor";
            return false;
        }
        const auto &first = m_Values.m_Values[1];
        const auto mag = ReturnMap::Magnitude(first.re, first.im);
        if (!mag.IsFinite() || mag.IsZero() || mag.BinaryExponent() >= -ReturnMap::MinimumDepth ||
            mag.BinaryExponent() < -static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            m_Stats.Fallback = "return scale";
            return false;
        }
        m_Shift = static_cast<mp_bitcnt_t>(-mag.BinaryExponent() - 2);
        NewtonTemporaries<mpf_complex, 1> compare(m_Width);
        auto &lower = compare.m_Values.front();
        NewtonTemporaries<mpf_complex, 2> slopes(m_Slope);
        auto &[lowerSlope, upperSlope] = slopes.m_Values;
        EstimateAgreement agreement(m_Coordinates, m_Width, m_Stats.GoalBits);
        for (const size_t count : {FirstCount, LastCount}) {
            for (size_t i = m_Count + 1; i <= count; ++i) {
                if (!Extend(i * m_Stats.Block, i)) {
                    m_Stats.Fallback = "incomplete anchor";
                    return false;
                }
            }
            m_Stats.MaxAnchors = std::max(m_Stats.MaxAnchors, static_cast<uint32_t>(count));
            if (!Evaluate(count - 1, lower, lowerSlope) || !Evaluate(count, step, upperSlope)) {
                m_Stats.Fallback = "domain, colliding knots or singular slope";
                return false;
            }
            if (agreement.Check(lowerSlope, upperSlope, lower, step))
                return true;
        }
        m_Stats.Fallback = "interpolated slope or correction disagreement";
        return false;
    }

private:
    bool
    FindBlock()
    {
        if (m_Stats.Block)
            return Extend(m_Stats.Block, 1);
        // Visit only proper divisors capable of amortizing all eight
        // anchors. No table proportional to the requested period is needed.
        for (uint64_t p = ReturnMap::MinimumBlock; p <= m_Period / MinimumReturns; ++p) {
            if (p % CancelStride == 0 && AbortMonitor::GetStopCalculatingGlobal())
                return false;
            if (m_Period % p)
                continue;
            if (!Extend(p, 1))
                return false;
            const auto &z = m_Values.m_Values[1];
            if (ReturnMap::IsNearReturn(z.re, z.im)) {
                m_Stats.Block = p;
                return true;
            }
        }
        return false;
    }

    bool
    Extend(uint64_t end, size_t index)
    {
        if (AbortMonitor::GetStopCalculatingGlobal())
            return false;
        auto &z = m_Values.m_Values[index];
        auto &d = m_Slopes.m_Values[index];
        if (index > 1) {
            mpf_complex_set(z, m_Values.m_Values[index - 1]);
            mpf_complex_set(d, m_Slopes.m_Values[index - 1]);
        }
        // Retain CPU-ST/MT's checkpoint convention. At a nonzero index
        // z, d and curvature all describe the same direct prefix.
        const bool parallel =
            SelectBackend(end - m_Position, m_Width, false, Platform::LogicalProcessorCount()) ==
            NRInnerLoopBackend::CpuMT;
        m_Stats.Parallel |= parallel;
        const auto done = parallel ? EvaluateCriticalOrbitAndDerivsMT(m_Team,
                                                                      m_Parameter,
                                                                      end,
                                                                      z,
                                                                      d,
                                                                      m_D2x,
                                                                      m_D2y,
                                                                      m_Slope,
                                                                      m_Width,
                                                                      m_Position,
                                                                      nullptr,
                                                                      nullptr)
                                   : EvaluateCriticalOrbitAndDerivsST(m_Parameter,
                                                                      end,
                                                                      z,
                                                                      d,
                                                                      m_D2x,
                                                                      m_D2y,
                                                                      m_Slope,
                                                                      m_Width,
                                                                      m_Position,
                                                                      nullptr,
                                                                      nullptr);
        if (done < m_Position)
            return false;
        m_Stats.DirectSteps += done - m_Position;
        m_Position = done;
        m_Count = index;
        return done == end && !AbortMonitor::GetStopCalculatingGlobal();
    }

    bool
    Evaluate(size_t count, mpf_complex &step, mpf_complex &du)
    {
        NewtonTemporaries<mpf_complex, LastCount> input(m_Width);
        auto &nodes = input.m_Values;
        Interpolant h(m_Width), j(m_Slope);
        auto &z = m_Values.m_Values;
        auto &d = m_Slopes.m_Values;
        for (size_t i = 0; i < count; ++i) {
            if (!m_Coordinates.Node(nodes[i], z[i], m_Shift))
                return false;
            mpf_complex_set(h.Value(i), z[i + 1]);
        }
        if (!h.Fit(count, nodes))
            return false;

        NewtonTemporaries<mpf_complex, 4> valueWork(m_Width);
        auto &[u, t, next, partial] = valueWork.m_Values;
        NewtonTemporaries<mpf_complex, 2> slopeWork(m_Slope);
        auto &[contribution, dc] = slopeWork.m_Values;
        // H interpolates the next state. The stored derivatives are total
        // derivatives, so subtract the moving input term to recover J=H_c.
        for (size_t i = 0; i < count; ++i) {
            h.Evaluate(count, nodes, nodes[i], next, &partial);
            m_Derivatives.SlopeContribution(contribution, z[i], d[i], partial, m_Shift);
            mpf_complex_sub(j.Value(i), d[i + 1], contribution);
        }
        if (!j.Fit(count, nodes))
            return false;
        mpf_complex_set(u, z[count]);
        mpf_complex_set(du, d[count]);
        const auto returns = m_Period / m_Stats.Block;
        for (uint64_t i = count; i < returns; ++i) {
            if (i % CancelStride == 0 && AbortMonitor::GetStopCalculatingGlobal())
                return false;
            if (!m_Coordinates.Node(t, u, m_Shift))
                return false;
            h.Evaluate(count, nodes, t, next, &partial);
            j.Evaluate(count, nodes, t, dc, nullptr);
            m_Derivatives.SlopeContribution(contribution, u, du, partial, m_Shift);
            mpf_complex_add(du, dc, contribution);
            mpf_complex_set(u, next);
        }
        return m_Coordinates.Divide(step, u, du);
    }

    Platform::TaskWorkers &m_Team;
    const mpf_complex &m_Parameter;
    uint64_t m_Period;
    mp_bitcnt_t m_Width, m_Slope;
    ReturnMapStats &m_Stats;
    NewtonTemporaries<mpf_complex, LastCount + 1> m_Values, m_Slopes;
    Arithmetic m_Coordinates, m_Derivatives;
    mp_bitcnt_t m_Shift{};
    uint64_t m_Position{};
    size_t m_Count{};
    HDRFloat<double> m_D2x{}, m_D2y{};
};

// The coordinates of one genuine critical block, including z0. Allocate
// descriptors once, initialize only the prefix that is actually visited and
// account for MPIR's precision and carry limbs for both coordinates. Only one
// block may be live, even while replacing a failed cross-parameter attempt.
class CriticalBlock {
public:
    CriticalBlock(uint64_t period, mp_bitcnt_t width) : m_Width(width)
    {
        constexpr size_t limbBits = GMP_NUMB_BITS;
        constexpr size_t extraLimbs = 2;
        const auto limbs = (static_cast<uint64_t>(width) + limbBits - 1) / limbBits + extraLimbs;
        m_RowBytes = sizeof(mpf_complex) + 2 * limbs * sizeof(mp_limb_t);
        m_Capacity = static_cast<size_t>(
            std::min<uint64_t>(period / MinimumReturns + 1, ReturnMap::TemplateByteLimit / m_RowBytes));
        if (m_Capacity > ReturnMap::MinimumBlock)
            m_Rows = std::make_unique<mpf_complex[]>(m_Capacity);
    }

    CriticalBlock(const CriticalBlock &) = delete;
    CriticalBlock &operator=(const CriticalBlock &) = delete;
    ~CriticalBlock()
    {
        for (size_t i = 0; i < m_Size; ++i)
            mpf_complex_clear(m_Rows[i]);
    }

    // Perform a fresh forward scan on every rebuild. The divisor search
    // may have skipped the most useful return altogether.
    bool
    Build(const mpf_complex &parameter, Arithmetic &math, ReturnMapStats &stats)
    {
        if (!m_Rows) {
            stats.Fallback = "template exceeds budget";
            return false;
        }
        Append(); // z0 and the incoming parameter derivative both start at zero.
        for (size_t i = 1; i < m_Capacity; ++i) {
            if (i % CancelStride == 0 && AbortMonitor::GetStopCalculatingGlobal())
                return false;
            auto &point = Append();
            const auto &previous = m_Rows[i - 1];
            math.Product(point, previous, previous);
            mpf_complex_add(point, point, parameter);
            ++stats.DirectSteps;
            if (!InsideBox(point)) {
                stats.Fallback = "template escaped";
                return false;
            }
            if (i >= ReturnMap::MinimumBlock && ReturnMap::IsNearReturn(point.re, point.im)) {
                const auto size = ReturnMap::Magnitude(point.re, point.im);
                if (size.BinaryExponent() < -static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
                    break;
                // Allow about two return radii. A parameter shift must
                // be no larger than the squared input scale. These tests
                // bound work and do not prove that an approximation is good.
                const auto exponent = size.BinaryExponent() + 2;
                m_Input = RefOrbitErrorBound::PowerOfTwo(exponent);
                m_Parameter = RefOrbitErrorBound::PowerOfTwo(2 * exponent);
                stats.Block = i;
                ++stats.TemplatesBuilt;
                const uint64_t bytes =
                    m_Capacity * sizeof(mpf_complex) + m_Size * (m_RowBytes - sizeof(mpf_complex));
                stats.PeakTemplateBytes = std::max(stats.PeakTemplateBytes, bytes);
                return true;
            }
        }
        stats.Fallback = "no eligible critical block";
        return false;
    }

    static bool
    InsideBox(const mpf_complex &z)
    {
        // A cheap escape screen before any further MPIR squaring. A
        // critical orbit in the Mandelbrot set stays in the radius-two disk.
        constexpr unsigned long limit = 4;
        return mpf_cmp_si(z.re, -static_cast<long>(limit)) > 0 && mpf_cmp_ui(z.re, limit) < 0 &&
               mpf_cmp_si(z.im, -static_cast<long>(limit)) > 0 && mpf_cmp_ui(z.im, limit) < 0;
    }

    size_t
    Length() const
    {
        return m_Size - 1;
    }
    const mpf_complex &
    operator[](size_t i) const
    {
        return m_Rows[i];
    }

    bool
    ContainsInput(const mpf_complex &u) const
    {
        return RefOrbitErrorBound::Less(ReturnMap::Magnitude(u.re, u.im), m_Input);
    }
    bool
    ContainsShift(const mpf_complex &q) const
    {
        return RefOrbitErrorBound::Less(ReturnMap::Magnitude(q.re, q.im), m_Parameter);
    }

private:
    mpf_complex &
    Append()
    {
        auto &row = m_Rows[m_Size];
        mpf_complex_init(row, m_Width);
        ++m_Size;
        return row;
    }

    mp_bitcnt_t m_Width;
    size_t m_Capacity{}, m_Size{};
    uint64_t m_RowBytes{};
    std::unique_ptr<mpf_complex[]> m_Rows;
    RefOrbitErrorBound m_Input, m_Parameter;
};

// Write t=u² for the block input, q=c-c* for the parameter offset. The
// triangular array stores [t^i q^(k-i)] P_j for positive total degrees k.
// P_1=t+q and P_(j+1)=2 Z_j P_j + P_j² + q, where Z is the stored
// critical block at c*. No constant term is ever folded into the table.
class ReturnPolynomial {
public:
    static constexpr size_t FirstDegree = 2;
    // Compare linear/quadratic first, then cubic/quartic. For small
    // final corrections the cubic term can still dominate the requested
    // tolerance. One additional order checks the quartic without moving
    // the anchor or replaying the original high-precision orbit.
    static constexpr size_t RefinedDegree = 4;
    static constexpr size_t LastDegree = RefinedDegree + 1;
    explicit ReturnPolynomial(mp_bitcnt_t width)
        : m_Terms(width), m_Work(width), m_Powers(width), m_Math(width)
    {
    }

    bool
    Fit(const CriticalBlock &block, size_t degree)
    {
        for (auto &term : m_Terms.m_Values)
            mpf_complex_set_ui(term, 0, 0);
        mpf_complex_set_ui(Term(1, 0), 1, 0);
        mpf_complex_set_ui(Term(1, 1), 1, 0);
        auto &[linear, product, sum] = m_Work.m_Values;
        for (size_t j = 1; j < block.Length(); ++j) {
            if (j % CancelStride == 0 && AbortMonitor::GetStopCalculatingGlobal())
                return false;
            Double(linear, block[j]);
            // Descending degree keeps every factor of the square at the
            // previous iterate. Count unequal pairs twice and diagonals once.
            for (size_t k = degree; k > 0; --k) {
                for (size_t i = 0; i <= k; ++i) {
                    auto &out = Term(k, i);
                    m_Math.Product(sum, linear, out);
                    for (size_t a = 1; 2 * a <= k; ++a) {
                        const auto b = k - a;
                        const auto lo = i > b ? i - b : 0;
                        const auto hi = std::min(a, a == b ? i / 2 : i);
                        for (size_t r = lo; r <= hi; ++r) {
                            m_Math.Product(product, Term(a, r), Term(b, i - r));
                            if (a != b || 2 * r != i)
                                Double(product, product);
                            mpf_complex_add(sum, sum, product);
                        }
                    }
                    if (k == 1 && i == 0)
                        mpf_add_ui(sum.re, sum.re, 1);
                    mpf_complex_set(out, sum);
                }
            }
        }
        m_Degree = degree;
        return true;
    }

    size_t
    Degree() const
    {
        return m_Degree;
    }

    // Evaluate P, P_t, and P_q together, including at t=0 or q=0.
    // Never divide by a small input to recover a derivative.
    void
    Evaluate(size_t degree,
             const mpf_complex &u,
             const mpf_complex &q,
             const mpf_complex &base,
             mpf_complex &next,
             mpf_complex &dt,
             mpf_complex &dq)
    {
        auto *tPowers = m_Powers.m_Values.data();
        auto *qPowers = tPowers + LastDegree + 1;
        mpf_complex_set_ui(tPowers[0], 1, 0);
        mpf_complex_set_ui(qPowers[0], 1, 0);
        m_Math.Product(tPowers[1], u, u);
        mpf_complex_set(qPowers[1], q);
        for (size_t i = 2; i <= degree; ++i) {
            m_Math.Product(tPowers[i], tPowers[i - 1], tPowers[1]);
            m_Math.Product(qPowers[i], qPowers[i - 1], q);
        }
        mpf_complex_set(next, base);
        mpf_complex_set_ui(dt, 0, 0);
        mpf_complex_set_ui(dq, 0, 0);
        auto &[power, product, sum] = m_Work.m_Values;
        for (size_t k = 1; k <= degree; ++k) {
            for (size_t i = 0; i <= k; ++i) {
                const auto j = k - i;
                const auto accumulate =
                    [&](mpf_complex &destination, size_t a, size_t b, size_t factor) {
                        m_Math.Product(power, tPowers[a], qPowers[b]);
                        m_Math.Product(product, Term(k, i), power);
                        mpf_mul_ui(sum.re, product.re, static_cast<unsigned long>(factor));
                        mpf_mul_ui(sum.im, product.im, static_cast<unsigned long>(factor));
                        mpf_complex_add(destination, destination, sum);
                    };
                accumulate(next, i, j, 1);
                if (i)
                    accumulate(dt, i - 1, j, i);
                if (j)
                    accumulate(dq, i, j - 1, j);
            }
        }
    }

    static void
    Double(mpf_complex &out, const mpf_complex &in)
    {
        mpf_mul_2exp(out.re, in.re, 1);
        mpf_mul_2exp(out.im, in.im, 1);
    }

private:
    mpf_complex &
    Term(size_t k, size_t i)
    {
        return m_Terms.m_Values[k * (k + 1) / 2 - 1 + i];
    }

    static constexpr size_t Terms = (LastDegree + 1) * (LastDegree + 2) / 2 - 1;
    NewtonTemporaries<mpf_complex, Terms> m_Terms;
    NewtonTemporaries<mpf_complex, 3> m_Work;
    NewtonTemporaries<mpf_complex, 2 * (LastDegree + 1)> m_Powers;
    Arithmetic m_Math;
    size_t m_Degree{};
};

// A block and its polynomials live across Newton parameters. Each estimate
// has independent state and derivative scratch. No approximate value is ever
// written into the stored critical orbit or a checkpoint.
class ShiftedPass {
public:
    ShiftedPass(uint64_t period, mp_bitcnt_t width, ReturnMapStats &stats)
        : m_Period(period), m_Width(width), m_Stats(stats), m_Block(period, width), m_Map(width),
          m_Math(width), m_Values(width)
    {
    }

    bool
    Build(const mpf_complex &parameter)
    {
        return m_Block.Build(parameter, m_Math, m_Stats);
    }

    uint64_t
    LastTail() const
    {
        return m_LastTail;
    }

    bool
    Estimate(const mpf_complex &parameter, mp_bitcnt_t slopeBits, mpf_complex &step)
    {
        auto &[shift, lower] = m_Values.m_Values;
        mpf_complex_sub(shift, parameter, m_Block[1]);
        if (!m_Block.ContainsShift(shift)) {
            m_Stats.Fallback = "parameter outside block domain";
            return false;
        }

        NewtonTemporaries<mpf_complex, 2> slopes{slopeBits};
        auto &[firstSlope, lastSlope] = slopes.m_Values;
        EstimateAgreement agreement(m_Math, m_Width, m_Stats.GoalBits);
        for (const auto degree : {ReturnPolynomial::FirstDegree,
                                  ReturnPolynomial::RefinedDegree,
                                  ReturnPolynomial::LastDegree}) {
            if (degree < m_Map.Degree())
                continue;
            if (degree > m_Map.Degree()) {
                if (m_Map.Degree())
                    ++m_Stats.DegreeRetries;
                if (!m_Map.Fit(m_Block, degree))
                    return false;
                m_Stats.MaxDegree = std::max(m_Stats.MaxDegree, static_cast<uint32_t>(degree));
            }
            uint64_t lowerTail{}, upperTail{};
            if (Evaluate(degree - 1, shift, slopeBits, lower, firstSlope, lowerTail) &&
                Evaluate(degree, shift, slopeBits, step, lastSlope, upperTail) &&
                agreement.Check(firstSlope, lastSlope, lower, step)) {
                m_LastTail = upperTail;
                return true;
            }
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
        }
        m_Stats.Fallback = "block slope or correction disagreement";
        return false;
    }

private:
    bool
    Evaluate(size_t degree,
             const mpf_complex &shift,
             mp_bitcnt_t slopeBits,
             mpf_complex &step,
             mpf_complex &slope,
             uint64_t &tail)
    {
        NewtonTemporaries<mpf_complex, 5> values(m_Width);
        auto &[state, next, dt, dq, delta] = values.m_Values;
        Arithmetic derivative(slopeBits);
        mpf_complex_set_ui(slope, 0, 0);
        const auto block = m_Block.Length();
        uint64_t position = 0;
        while (m_Period - position >= block && m_Block.ContainsInput(state)) {
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            m_Map.Evaluate(degree, state, shift, m_Block[block], next, dt, dq);
            // t=u², q=c-c*. Keep the anchor fixed. The new total slope
            // is P_q + 2u D P_t, including the shift of the very first step.
            derivative.Product(slope, slope, state);
            ReturnPolynomial::Double(slope, slope);
            derivative.Product(slope, slope, dt);
            mpf_complex_add(slope, slope, dq);
            mpf_complex_set(state, next);
            position += block;
        }

        // A failed domain test is an early handoff, not a claim that
        // the remainder has length period % block. Avoid two near-full
        // passes if this template covers less than half the trajectory.
        tail = m_Period - position;
        if (tail > position)
            return false;
        size_t offset = 0;
        mpf_complex_set(delta, state); // state - Z_0
        for (; position < m_Period; ++position) {
            if ((position % CancelStride == 0 && AbortMonitor::GetStopCalculatingGlobal()) ||
                !CriticalBlock::InsideBox(state))
                return false;
            // Start from the previous state on both sides. Z_j is
            // independent of c and only the numerical delta is rebased.
            derivative.Product(slope, slope, state);
            ReturnPolynomial::Double(slope, slope);
            mpf_add_ui(slope.re, slope.re, 1);
            ReturnPolynomial::Double(next, m_Block[offset]);
            mpf_complex_add(next, next, delta);
            m_Math.Product(delta, next, delta);
            mpf_complex_add(delta, delta, shift);
            ++offset;
            mpf_complex_add(state, m_Block[offset], delta);
            if (offset == block || RefOrbitErrorBound::Less(ReturnMap::Magnitude(state.re, state.im),
                                                            ReturnMap::Magnitude(delta.re, delta.im))) {
                offset = 0;
                mpf_complex_set(delta, state);
            }
        }
        return m_Math.Divide(step, state, slope);
    }

    uint64_t m_Period, m_LastTail{};
    mp_bitcnt_t m_Width;
    ReturnMapStats &m_Stats;
    CriticalBlock m_Block;
    ReturnPolynomial m_Map;
    Arithmetic m_Math;
    NewtonTemporaries<mpf_complex, 2> m_Values;
};

// A Newton step of size 2^-s at feature scale 2^-k can approximately
// double s-k on the next pass. Retain guard bits and round up to a limb.
// This is a cost policy only and never authorizes publication.
mp_bitcnt_t
NextSlope(mp_bitcnt_t current, mp_bitcnt_t cap, int scaleExp, int squaredExponent)
{
    constexpr uint64_t limb = GMP_NUMB_BITS;
    const int64_t extra = std::max<int64_t>(0, 2 * static_cast<int64_t>(scaleExp) - squaredExponent);
    const uint64_t target = (SlopeGuard + static_cast<uint64_t>(extra) + limb - 1) / limb * limb;
    return std::max(current, static_cast<mp_bitcnt_t>(std::min<uint64_t>(target, cap)));
}

} // namespace

Certificate
CheckReturnMapProposal(Platform::TaskWorkers &workers,
                       const mpf_complex &candidate,
                       const mpf_complex &seed,
                       mpf_srcptr radiusSquared,
                       uint64_t period,
                       ReturnMapStats &stats)
{
    if (AbortMonitor::GetStopCalculatingGlobal())
        return Certificate::Cancelled;
    ++stats.CertificateAttempts;
    // The optional bound worker overlaps the integer center scan. Neither
    // path reads an approximated slope, curve or checkpoint certificate.
    stats.ParallelCheck =
        period >= CheckBatchSize * 2 && Platform::EnvironmentVariable("FS_RETURN_MAP_THREADS") == "3";
    const auto begin = std::chrono::steady_clock::now();
    const auto verdict = VerifyReturnMap(stats.ParallelCheck ? &workers : nullptr,
                                         candidate,
                                         seed,
                                         period,
                                         stats.GoalBits,
                                         radiusSquared,
                                         AbortMonitor::GetStopCalculatingGlobal);
    stats.CertificateMilliseconds +=
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin)
            .count();
    if (verdict == Certificate::Cancelled || AbortMonitor::GetStopCalculatingGlobal())
        return Certificate::Cancelled;
    Log::LogLine(__FILE__, __LINE__)
        << "Newton return map " << (verdict == Certificate::Verified ? "verified" : "inconclusive")
        << " period=" << period << " goal=" << stats.GoalBits << " block=" << stats.Block
        << " anchors=" << stats.MaxAnchors << " direct=" << stats.DirectSteps
        << " slopes=" << stats.FirstSlope << ".." << stats.LastSlope
        << " proposals=" << stats.ProposalSteps << " templates=" << stats.TemplatesBuilt
        << " template_bytes=" << stats.PeakTemplateBytes << " reused=" << stats.ReusedSteps
        << " rebuilds=" << stats.ReuseFailures << " degree_retries=" << stats.DegreeRetries
        << " block_applications=" << stats.BlockApplications << " tail=" << stats.TailSteps
        << " fallback=" << stats.Fallback << " checks=" << stats.CertificateAttempts
        << " check_ms=" << stats.CertificateMilliseconds << " parallel_check=" << stats.ParallelCheck;
    return verdict;
}

bool
ProposeReturnMap(Platform::TaskWorkers &workers,
                 mpf_complex &proposal,
                 const mpf_complex &seed,
                 mpf_srcptr radiusSquared,
                 uint64_t period,
                 mp_bitcnt_t width,
                 mp_bitcnt_t slopeCap,
                 int scaleExp,
                 uint32_t maxIterations,
                 ReturnMapStats &stats)
{
    if (period < ReturnMap::MinimumBlock * MinimumReturns) {
        stats.Fallback = "short period";
        return false;
    }
    NewtonTemporaries<mpf_complex, 3> values(width);
    auto &[current, step, delta] = values.m_Values;
    NewtonTemporaries<mpf_t, 3> squares(width);
    auto &[norm, tolerance, displacement] = squares.m_Values;
    Arithmetic math(width);
    mpf_set_ui(tolerance, 1);
    mpf_div_2exp(tolerance, tolerance, 2 * (static_cast<mp_bitcnt_t>(stats.GoalBits) + ProposalGuard));
    mpf_complex_set(current, seed);
    auto slope = std::min(InitialSlope, slopeCap);
    stats.FirstSlope = slope;
    int previousExponent = std::numeric_limits<int>::max();
    std::unique_ptr<ShiftedPass> shifted;
    for (uint32_t iteration = 0; iteration < maxIterations; ++iteration) {
        if (AbortMonitor::GetStopCalculatingGlobal())
            return false;
        stats.LastSlope = slope;
        // Keep the known divisor interpolation fast path. When the first
        // search finds no divisor, a critical block need not divide the
        // period. Only that latter route owns a parameter-shift polynomial.
        const bool reuse = shifted != nullptr;
        bool estimated = false;
        if (reuse) {
            estimated = shifted->Estimate(current, slope, step);
        } else {
            Pass pass(workers, current, period, width, slope, stats);
            estimated = pass.Estimate(step);
            if (!estimated && stats.Block)
                return false;
        }

        // Treat a stalled or out-of-radius proposal as a failed reuse
        // check too. Keep current unchanged until the fresh attempt passes.
        int exponent{};
        const auto usable = [&] {
            math.Norm(norm, step);
            exponent = approx_ilogb_mpf(norm);
            mpf_complex_sub(delta, current, step);
            mpf_complex_sub(delta, delta, seed);
            math.Norm(displacement, delta);
            if (mpf_cmp(displacement, radiusSquared) > 0) {
                stats.Fallback = "proposal outside search";
                return false;
            }
            if (mpf_cmp(norm, tolerance) > 0 && exponent >= previousExponent) {
                stats.Fallback = "stalled correction";
                return false;
            }
            return true;
        };
        if (!estimated || !usable()) {
            if (AbortMonitor::GetStopCalculatingGlobal() || (!reuse && stats.Block))
                return false;
            if (reuse) {
                ++stats.ReuseFailures;
                shifted.reset(); // Release the old allocation before rebuilding.
            }
            shifted = std::make_unique<ShiftedPass>(period, width, stats);
            if (!shifted->Build(current) || !shifted->Estimate(current, slope, step) || !usable())
                return false;
        } else if (reuse) {
            ++stats.ReusedSteps;
        }

        ++stats.ProposalSteps;
        if (shifted) {
            stats.LastTail = shifted->LastTail();
            stats.BlockApplications += (period - stats.LastTail) / stats.Block;
            stats.TailSteps += stats.LastTail;
        }
        Log::LogLine(__FILE__, __LINE__)
            << "Newton return step=" << stats.ProposalSteps << " period=" << period
            << " block=" << stats.Block << " slope=" << slope << " anchors=" << stats.MaxAnchors
            << " degree=" << stats.MaxDegree << " tail=" << stats.LastTail
            << " reused=" << stats.ReusedSteps << " log2_step_squared=" << exponent;
        mpf_complex_sub(current, current, step);
        if (mpf_cmp(norm, tolerance) <= 0) {
            mpf_complex_set(proposal, current);
            stats.Fallback = "none";
            return true;
        }
        previousExponent = exponent;
        slope = NextSlope(slope, slopeCap, scaleExp, exponent);
    }
    stats.Fallback = "proposal iteration limit";
    return false;
}

} // namespace FractalShark::Newton
