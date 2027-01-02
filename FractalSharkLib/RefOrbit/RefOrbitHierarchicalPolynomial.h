#pragma once

#include "RefOrbit/RefOrbitHierarchicalCapture.h"
#include "RefOrbitPolynomialFit.h"
#include "ScopedMpir.h"

#include <optional>

namespace FractalShark {

// Fit up to the existing degree-eight model, using t = u^2 as variable.
// Bits[k] counts significant bits, not an absolute fixed-point position.
struct RefOrbitFitPlan {
    static constexpr size_t MaxTerms = 4;
    size_t Length{};
    size_t Terms{};
    int64_t NonlinearExponent{};
    // A protected prefix evaluates the first Shift steps on the
    // ordinary grid. The polynomial then uses t = X_shift - H_shift
    // directly, instead of t = X_0 squared.
    size_t Shift{};
    ReturnMapErrorBound ShiftDomain;
    ReturnMapErrorBound PrefixGain; // Before the return contracts the gain.
    // A degree forecast above the supported limit gets a bounded
    // unshifted trial. Its domain and error tests remain mandatory.
    bool Speculative{};
    bool FullWidth{};
    std::array<uint32_t, MaxTerms> Bits{};
    ReturnMapErrorBound Domain;
};

// A long fit may contain the end of an earlier, shorter return.
// End is its one-based index. The radius is a proposal for the shorter
// map's *unsquared* argument. An empty proposal requests no sharing.
struct RefOrbitSharedPrefix {
    size_t End{};
    ReturnMapErrorBound Domain;
};

// Keep the predictor independent of the certificate. G estimates how
// errors from earlier steps grow. A estimates the linear response to
// t=u², initialized at Z1. For D'=(2H+D)D the scaled response D/A
// has quadratic coefficient A/(2H), hence the running sum L of its
// magnitudes estimates when the series in t ceases to be useful.
class RefOrbitPrecisionHints {
public:
    explicit RefOrbitPrecisionHints(uint32_t full) : m_Full(full) {}

    // Reserve bits budgeted for later cancellation. This changes only
    // proposals. Admission still uses outward bounds and actual words.
    void
    Reserve(uint32_t bits)
    {
        m_Reserve = bits;
    }

    ReturnMapErrorBound
    Gain() const
    {
        return m_Gain;
    }

    // Proposal only. The interpolation proof independently scans the
    // projected prefix and can reject even a new record return.
    std::optional<int64_t>
    RecordScale(ReturnMapErrorBound z) const
    {
        if (!m_Usable || !ReturnMapErrorBound::Less(z, m_Best) || m_Nonlinear.IsZero() ||
            !m_Nonlinear.IsFinite())
            return std::nullopt;
        return m_Nonlinear.BinaryExponent() + 1;
    }

    void
    Observe(ReturnMapErrorBound z)
    {
        m_Gain = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::PowerOfTwo(0),
            ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(z), m_Gain));
        if (z.IsZero() || !z.IsFinite()) {
            m_Usable = false;
            return;
        }
        // A power-of-two upper estimate avoids a division in the hot path.
        m_Nonlinear = ReturnMapErrorBound::Add(
            m_Nonlinear, ReturnMapErrorBound::ScaleByPowerOfTwo(m_Slope, -1 - z.BinaryExponent()));
        m_Slope = ReturnMapErrorBound::Multiply(m_Slope, ReturnMapErrorBound::Twice(z));
    }

    // A sequence of already checked interior rows transforms the three
    // forecasts by (G,S,L) -> (A*G + B, A*S, L + C*S). Compute A,B,C
    // once by running Observe from (0,1,0), with the same upper radii
    // as a physical history expansion. Regrouping the arithmetic may change
    // a proposed width. No summary participates in an error check.
    static RefOrbitPrecisionHints
    RunSummary()
    {
        RefOrbitPrecisionHints summary(0);
        summary.m_Gain = {};
        return summary;
    }

    void
    AppendSummary(const RefOrbitPrecisionHints &summary)
    {
        m_Usable = m_Usable && summary.m_Usable;
        m_Gain = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(summary.m_Slope, m_Gain),
                                          summary.m_Gain);
        m_Nonlinear = ReturnMapErrorBound::Add(
            m_Nonlinear, ReturnMapErrorBound::Multiply(summary.m_Nonlinear, m_Slope));
        m_Slope = ReturnMapErrorBound::Multiply(summary.m_Slope, m_Slope);
    }

    uint32_t
    NextBits(uint64_t index) const
    {
        if (!m_Gain.IsFinite())
            return static_cast<uint32_t>(m_Full);
        return Budget(m_Full - m_Gain.BinaryExponent() + Allowance(index));
    }

    bool
    NeedsWiderStep(uint64_t index, ReturnMapErrorBound z, uint32_t active) const
    {
        if (active >= m_Full)
            return false;
        const auto gain = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::PowerOfTwo(0),
            ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(z), m_Gain));
        // A small, transient change within the accumulation allowance
        // can wait for the next batch. A contraction may need c at full
        // width *on this very step*, even if much of Z is insignificant.
        return !gain.IsFinite() || m_Full - gain.BinaryExponent() > active + Allowance(index);
    }

    // For a long, repeatedly usable fit with parallel workers, one
    // additional power can cover later, shallower returns. Recompute
    // every width for that larger disk. A broader proposal still needs
    // the full interior and endpoint checks.
    void
    WidenForReuse(RefOrbitFitPlan &plan) const
    {
        if (plan.Terms < 2 || plan.Terms == RefOrbitFitPlan::MaxTerms || plan.Speculative)
            return;
        const auto leading = plan.Bits.front();
        const auto next = plan.Terms + 1;
        const auto domain = DomainExponent(plan.NonlinearExponent, leading, next);
        if (domain <= plan.Domain.BinaryExponent())
            return;
        plan.Terms = next;
        plan.Domain = ReturnMapErrorBound::PowerOfTwo(domain);
        SetWidths(plan, leading);
    }

    // A protected fit covers [k,p). The largest still-eligible earlier
    // return q can later use [k,q) with a different starting displacement.
    // Estimate its disk using the same suppression per retained power as
    // Plan. No future parameter, period or engine-specific data are needed.
    RefOrbitSharedPrefix
    SharedPrefix(const RefOrbitFitPlan &plan) const
    {
        if (plan.Shift < 2 || plan.Terms < 2 || plan.Speculative)
            return {};
        for (auto n = std::bit_width(plan.Length); n > 0; --n) {
            const auto &prefix = m_Prefixes[n - 1];
            if (prefix.Tried || prefix.Length <= plan.Shift || prefix.Length >= plan.Length)
                continue;
            if (prefix.Length - plan.Shift < MinimumReturnMapBlock)
                break;
            const auto exponent = DomainExponent(prefix.LogL, plan.Bits.front(), plan.Terms);
            return {prefix.Length, ReturnMapErrorBound::PowerOfTwo(exponent)};
        }
        return {};
    }

    // Restore earlier records from a reconstructed prefix before
    // including the current row in the slope and nonlinear response.
    // The prefix has not yet been tried as a shorter block.
    bool
    RetainPrefix(size_t index, ReturnMapErrorBound z)
    {
        if (index < MinimumReturnMapBlock || !m_Usable || z.IsZero() || m_Nonlinear.IsZero() ||
            !m_Nonlinear.IsFinite())
            return false;
        const bool record = ReturnMapErrorBound::Less(z, m_Best);
        const auto logL = m_Nonlinear.BinaryExponent() + 1;
        const auto level = std::bit_width(index) - 1;
        if (record) {
            m_Best = z;
            if (!m_Prefixes[level].Tried)
                m_Prefixes[level] = {index, logL, false};
        }
        return record;
    }

    // An origin return at i need not follow the prefix for all i steps.
    // Retain the nonlinearity *before* each smaller record return q. A
    // jump from i uses that prefix's response but the current input and
    // gain. This also permits a non-record return, or one past limit/2.
    std::optional<RefOrbitFitPlan>
    Candidate(size_t index, uint64_t remaining, ReturnMapErrorBound z, bool wideHistory)
    {
        if (index < MinimumReturnMapBlock || remaining < MinimumReturnMapBlock || !m_Usable ||
            z.IsZero() ||
            !ReturnMapErrorBound::Less(z, ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth)) ||
            m_Nonlinear.IsZero() || !m_Nonlinear.IsFinite())
            return std::nullopt;
        const bool record = RetainPrefix(index, z);
        const auto logL = m_Nonlinear.BinaryExponent() + 1;
        const auto level = std::bit_width(index) - 1;

        const auto gain = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::PowerOfTwo(0),
            ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Twice(z), m_Gain));
        if (!gain.IsFinite())
            return std::nullopt;
        const auto exponent = z.BinaryExponent();
        // Perturbations start at u², so only P+2 log2 |u|-log2 G
        // relative bits are needed to aim at the original absolute scale.
        // Wide returns keep the recurrence and can reuse projections.
        const auto leading =
            Budget(m_Full + 2 * (exponent + 1) - gain.BinaryExponent() + Allowance(index));
        if (leading >= RefOrbitFitCeiling)
            return std::nullopt;
        if (record && index <= remaining && logL + 2 * (exponent + 1) < 0) {
            m_Prefixes[level].Tried = true;
            return Plan(index, logL, exponent, leading);
        }

        // A speculative partial fit must not materialize a long
        // high-precision history just to train a short prefix. Try
        // at most one shortened fit per scale, longest viable first.
        if (!wideHistory)
            return std::nullopt;
        for (auto n = level + 1; n > 0; --n) {
            auto &prefix = m_Prefixes[n - 1];
            if (!prefix.Length || prefix.Tried || prefix.Length >= index || prefix.Length > remaining)
                continue;
            const auto contraction = -(prefix.LogL + 2 * (exponent + 1));
            if (contraction <= 0 ||
                (leading + contraction - 1) / contraction > int64_t(RefOrbitFitPlan::MaxTerms))
                continue;
            prefix.Tried = true;
            return Plan(prefix.Length, prefix.LogL, exponent, leading);
        }
        return std::nullopt;
    }

private:
    struct Prefix {
        size_t Length{};
        int64_t LogL{};
        bool Tried{};
    };

    static int64_t
    DomainExponent(int64_t logL, uint32_t leading, size_t terms)
    {
        const auto savings = static_cast<int64_t>((leading + terms - 1) / terms);
        return -(logL + savings + 1) / 2;
    }

    RefOrbitFitPlan
    Plan(size_t length, int64_t logL, int64_t exponent, uint32_t leading) const
    {
        const auto contraction = -(logL + 2 * (exponent + 1));
        RefOrbitFitPlan plan;
        plan.Length = length;
        plan.PrefixGain = m_Gain;
        plan.NonlinearExponent = logL;
        const auto terms = static_cast<size_t>((leading + contraction - 1) / contraction);
        // Saturate at the supported degree. Dropping back to two terms
        // on a *larger* request can lose the next near return even
        // when the first projected endpoint appears accurate. A capped
        // trial still carries its full remainder into the continuation.
        plan.Speculative = terms > RefOrbitFitPlan::MaxTerms;
        plan.Terms = std::clamp<size_t>(terms, 1, RefOrbitFitPlan::MaxTerms);
        // Spread the precision across the fitted domain. Later powers
        // are suppressed by approximately (L |u|²)^(k-1). Keep a small
        // neighborhood of the measured return even for a speculative fit.
        const auto domain = std::max(exponent + 2, DomainExponent(logL, leading, plan.Terms));
        plan.Domain = ReturnMapErrorBound::PowerOfTwo(domain);
        SetWidths(plan, leading);
        return plan;
    }

    void
    SetWidths(RefOrbitFitPlan &plan, uint32_t leading) const
    {
        const auto drop =
            std::max<int64_t>(0, -plan.NonlinearExponent - 2 * plan.Domain.BinaryExponent());
        for (size_t k = 0; k < plan.Terms; ++k)
            plan.Bits[k] = Budget(int64_t(leading) - static_cast<int64_t>(k) * drop);
    }

    int64_t
    Allowance(uint64_t index) const
    {
        // 2 ceil(log2(n+1)) makes the proposed extra per-step noise
        // decrease at least as fast as 1/(n+1)^2. Actual propagated
        // errors below are still checked independently on every use.
        return m_Reserve + 2 * std::bit_width(index);
    }
    uint32_t
    Budget(int64_t proposed) const
    {
        constexpr int64_t sampleBits = std::numeric_limits<double>::digits + 1;
        return std::min(static_cast<uint32_t>(m_Full),
                        RoundToMpirLimbBits(
                            static_cast<uint32_t>(std::clamp<int64_t>(proposed, sampleBits, m_Full))));
    }
    // One slot per binary length scale bounds the sum of speculative
    // shortened training lengths by a geometric series, even on a long
    // orbit with a near return at almost every sample.
    std::array<Prefix, std::numeric_limits<size_t>::digits> m_Prefixes{};
    int64_t m_Full;
    uint32_t m_Reserve{};
    bool m_Usable{true};
    ReturnMapErrorBound m_Gain = ReturnMapErrorBound::PowerOfTwo(0);
    ReturnMapErrorBound m_Slope = ReturnMapErrorBound::PowerOfTwo(0);
    ReturnMapErrorBound m_Nonlinear;
    ReturnMapErrorBound m_Best = ReturnMapErrorBound::PowerOfTwo(-MinimumReturnMapDepth);
};

// A' = 2 H A is independent of all the higher coefficients. Compute it
// ahead on one CPU worker. The consumer still uses the old A for every
// nonlinear product, then installs A' and charges its rounding error.
// A pair of fixed tiles allows the worker to fill one while the fitting
// thread reads the other. No orbit-sized heap allocations or spin waits.
class RefOrbitLinearSeries {
public:
    struct Entry {
        explicit Entry(uint32_t width) : Value(width) {}
        ScopedMpirComplex Value;
        ReturnMapErrorBound Error;
    };

    RefOrbitLinearSeries(const ReturnMapHistory &history,
                         size_t length,
                         uint32_t width,
                         uint32_t capacity)
        : m_History(history), m_Length(length), m_A(width), m_H(capacity), m_TwoH(width), m_Math(width)
    {
        mpf_set_ui(m_A.Real(), 1);
        for (auto &entry : m_Tiles)
            entry.emplace(width);
        Prepare(0);
    }

    const Entry &
    At(size_t index)
    {
        if (!(index % TileSize)) {
            m_Batch->Wait();
            m_Batch.reset();
            Prepare(index + TileSize);
        }
        return *m_Tiles[index % m_Tiles.size()];
    }

private:
    // At the maximum fitting width each tile is about 384 KiB.
    static constexpr size_t TileSize = 128;

    void
    Prepare(size_t first)
    {
        const auto end = std::min(first + TileSize, m_Length - 1);
        if (first >= end)
            return;
        m_Batch.emplace(
            m_Workers,
            1,
            [this, first, end](size_t) {
                MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
                for (size_t j = first; j < end; ++j) {
                    auto &entry = *m_Tiles[j % m_Tiles.size()];
                    m_History.Load(j, m_H);
                    const auto doubling = ReturnMapArithmetic::Double(m_TwoH, m_H);
                    entry.Error = ReturnMapErrorBound::Add(
                        m_Math.Multiply(entry.Value, m_TwoH, m_A),
                        ReturnMapErrorBound::Multiply(doubling, ReturnMapMagnitude(m_A)));
                    m_A.Set(entry.Value);
                }
            },
            nullptr);
    }

    const ReturnMapHistory &m_History;
    const size_t m_Length;
    ScopedMpirComplex m_A, m_H, m_TwoH;
    ReturnMapArithmetic m_Math;
    std::array<std::optional<Entry>, 2 * TileSize> m_Tiles;
    Platform::TaskWorkers m_Workers;
    std::optional<Platform::TaskWorkers::Batch> m_Batch;
};

// A prefix is trained only after the stopping driver asks for another
// sample. For |t| <= U, maintain |D - P(t)| <= B |t| + F. The separate
// floor F includes ST rounding even when the displacement is zero.
class RefOrbitReturnPolynomial {
public:
    RefOrbitReturnPolynomial(const RefOrbitFitPlan &plan, ReturnMapErrorBound noise)
        : m_Plan(plan), m_Noise(noise), m_Floor(plan.Shift ? ReturnMapErrorBound{} : noise),
          m_U(plan.Shift ? plan.ShiftDomain : ReturnMapErrorBound::Square(plan.Domain)),
          m_Coefficients{ScopedMpirComplex(Width(0)),
                         ScopedMpirComplex(Width(1)),
                         ScopedMpirComplex(Width(2)),
                         ScopedMpirComplex(Width(3))},
          m_Math(Width(0)), m_TwoH(Width(0)), m_Product(Width(0)), m_Accumulator(Width(0)),
          m_Sum(Width(0)), m_Square(Width(0))
    {
        // Full-width comparisons retain every requested term. Normal
        // fits activate initially zero slots as their scale grows.
        m_Active = plan.FullWidth ? plan.Terms : 1;
        mpf_set_ui(m_Coefficients.front().Real(), 1);
        m_Powers.front() = m_Norms.front() = ReturnMapErrorBound::PowerOfTwo(0);
        for (size_t i = 1; i < m_Plan.Terms; ++i)
            m_Powers[i] = ReturnMapErrorBound::Multiply(m_Powers[i - 1], m_U);
    }

    const RefOrbitFitPlan &
    Plan() const
    {
        return m_Plan;
    }

    size_t
    ActiveTerms() const
    {
        return m_Active;
    }

    // Compute the radius used when reusing the two recorded words.
    // Every coefficient here multiplies at least one power of t.
    ReturnMapErrorBound
    Variation()
    {
        for (size_t i = 0; i < m_Active; ++i)
            m_Norms[i] = ReturnMapMagnitude(m_Coefficients[i]);
        return BoundedVariation();
    }

    // For device fits m_Norms is an upper envelope propagated without
    // reading back individual coefficients. Either path must pass the
    // same interior and endpoint gates.
    ReturnMapErrorBound
    BoundedVariation()
    {
        m_Slope = {};
        for (size_t i = 0; i < m_Active; ++i) {
            m_Scaled[i] = ReturnMapErrorBound::Multiply(m_Norms[i], m_Powers[i]);
            m_Slope = ReturnMapErrorBound::Add(m_Slope, m_Scaled[i]);
        }
        return ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(ReturnMapErrorBound::Add(m_Slope, m_Remainder), m_U), m_Floor);
    }

    bool
    Advance(const ScopedMpirComplex &h,
            ReturnMapErrorBound epsilon,
            const RefOrbitLinearSeries::Entry *linearStep)
    {
        const auto z = ReturnMapErrorBound::Add(ReturnMapMagnitude(h), epsilon);
        const auto doubling = ReturnMapArithmetic::Double(m_TwoH, h);
        ReturnMapErrorBound rounding;
        const auto omitted = PrepareUpdate(z);
        // Descending order leaves the lower powers intact during
        // convolution. Equal cross products are doubled only once.
        for (size_t power = m_Active; power > 0; --power) {
            const size_t i = power - 1;
            if (!i && linearStep) {
                rounding = ReturnMapErrorBound::Add(
                    rounding, ReturnMapErrorBound::Multiply(linearStep->Error, m_Powers[i]));
                m_Coefficients.front().Set(linearStep->Value);
                break;
            }
            const auto work = LocalWidth(i);
            m_Accumulator.SetWorkingBits(work);
            m_Product.SetWorkingBits(work);
            m_Sum.SetWorkingBits(work);
            const auto linear = m_Math.Multiply(m_Accumulator, m_TwoH, m_Coefficients[i]);
            auto error =
                ReturnMapErrorBound::Add(linear, ReturnMapErrorBound::Multiply(doubling, m_Norms[i]));
            for (size_t k = 0; k < (i + 1) / 2; ++k) {
                const auto j = i - 1 - k;
                auto term = m_Math.Multiply(m_Product, m_Coefficients[k], m_Coefficients[j]);
                if (j != k) {
                    term = ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(term),
                                                    ReturnMapArithmetic::Double(m_Sum, m_Product));
                    m_Product.Swap(m_Sum);
                }
                const auto add = ReturnMapArithmetic::Add(m_Sum, m_Accumulator, m_Product);
                m_Accumulator.Swap(m_Sum);
                error = ReturnMapErrorBound::Add(error, ReturnMapErrorBound::Add(term, add));
            }
            rounding =
                ReturnMapErrorBound::Add(rounding, ReturnMapErrorBound::Multiply(error, m_Powers[i]));
            m_Coefficients[i].Set(m_Accumulator);
        }

        return ChargeUpdate(z, epsilon, omitted, rounding);
    }

    int
    DeviceStride() const
    {
        return static_cast<int>(Width(0) / HpShark::RefOrbitFitDigit::Bits);
    }
    bool PlanDeviceRow(const ScopedMpirComplex &h,
                       ReturnMapErrorBound epsilon,
                       HpShark::RefOrbitFitRow &row,
                       HpShark::RefOrbitFitDigit *base);
    void SetDeviceCoefficients(const HpShark::RefOrbitFitRow &last,
                               const HpShark::RefOrbitFitDigit *digits,
                               int stride);

private:
    ReturnMapErrorBound
    PrepareUpdate(ReturnMapErrorBound z)
    {
        ReturnMapErrorBound omitted;
        if (!z.IsZero())
            m_LocalNonlinear = ReturnMapErrorBound::Add(
                m_LocalNonlinear,
                ReturnMapErrorBound::ScaleByPowerOfTwo(m_Norms.front(), -1 - z.BinaryExponent()));

        // The degree only grows within a piece. Its inactive coefficients,
        // norms and weights are still zero. The omitted part of P^2 must
        // use the *active* cutoff, even when we plan to use more powers
        // later. Those older errors remain in the propagated remainder.
        while (m_Active < m_Plan.Terms && ProposedBits(m_Active) > 0)
            ++m_Active;
        for (size_t i = 0; i < m_Active; ++i)
            for (size_t j = m_Active - i - 1; j < m_Active; ++j)
                omitted = ReturnMapErrorBound::Add(
                    omitted, ReturnMapErrorBound::Multiply(m_Scaled[i], m_Scaled[j]));

        return omitted;
    }

    bool
    ChargeUpdate(ReturnMapErrorBound z,
                 ReturnMapErrorBound epsilon,
                 ReturnMapErrorBound omitted,
                 ReturnMapErrorBound rounding)
    {
        // (2S+D)D - (2H+P)P = (2S+D+P)(D-P) + 2(S-H)P.
        // Separate terms independent of t from those divisible by |t|.
        const auto propagation = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Twice(ReturnMapErrorBound::Add(z, m_Floor)),
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(m_Slope), m_Remainder), m_U));
        const auto transport =
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(propagation, m_Remainder),
                                     ReturnMapErrorBound::Twice(ReturnMapErrorBound::Multiply(
                                         ReturnMapErrorBound::Add(epsilon, m_Floor), m_Slope)));
        m_Remainder = ReturnMapErrorBound::Add(
            transport, ReturnMapErrorBound::Add(rounding, ReturnMapErrorBound::Multiply(omitted, m_U)));
        m_Floor = ReturnMapErrorBound::Add(
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(z), m_Floor), m_Floor),
            m_Noise);
        return m_Remainder.IsFinite() && m_Floor.IsFinite();
    }

public:
    // Evaluate only the new endpoint. All prior interiors have a separate
    // projection guarantee. The input's uncertainty flows through u² once.
    bool
    Step(const ScopedMpirComplex &base,
         ReturnMapErrorBound baseError,
         const ScopedMpirComplex &center,
         ReturnMapErrorBound error,
         ScopedMpirComplex &out,
         ReturnMapErrorBound &radius)
    {
        const auto r = ReturnMapMagnitude(center);
        const auto input = ReturnMapErrorBound::Add(r, error);
        if (!ReturnMapErrorBound::Less(input, m_Plan.Shift ? m_U : m_Plan.Domain))
            return false;
        auto tError = error;
        auto tSize = input;
        if (!m_Plan.Shift) {
            const auto squareError = m_Math.Multiply(m_Square, center, center);
            tError = ReturnMapErrorBound::Add(
                squareError,
                ReturnMapErrorBound::Multiply(
                    ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(r), error), error));
            tSize = ReturnMapErrorBound::Square(input);
        }
        const auto &argument = m_Plan.Shift ? center : m_Square;
        m_Accumulator.Set(m_Coefficients[m_Active - 1]);
        m_Product.SetWorkingBits(Width(0));
        m_Sum.SetWorkingBits(Width(0));
        ReturnMapErrorBound evaluation;
        for (size_t power = m_Active; power > 0; --power) {
            const auto &constant = power == 1 ? base : m_Coefficients[power - 2];
            const auto multiply = m_Math.Multiply(m_Product, m_Accumulator, argument);
            // The correction is small, H_p is not. A final sum in the
            // leading coefficient's precision loses low bits of H_p
            // which later returns may amplify by thousands of bits.
            const auto add = ReturnMapArithmetic::Add(power == 1 ? out : m_Sum, m_Product, constant);
            evaluation = ReturnMapErrorBound::Add(
                ReturnMapErrorBound::Add(
                    ReturnMapErrorBound::Multiply(evaluation, tSize),
                    ReturnMapErrorBound::Multiply(ReturnMapMagnitude(m_Accumulator), tError)),
                ReturnMapErrorBound::Add(multiply, add));
            if (power == 1)
                break;
            m_Accumulator.Swap(m_Sum);
            // The accumulator initially had the narrowest coefficient's
            // precision. Its former buffer is now scratch for the next sum.
            m_Sum.SetWorkingBits(Width(0));
        }
        const auto residual =
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(m_Remainder, tSize), m_Floor);
        radius = ReturnMapErrorBound::Add(baseError, ReturnMapErrorBound::Add(evaluation, residual));
        return InsideReturnMapDisk(ReturnMapErrorBound::Add(ReturnMapMagnitude(out), radius));
    }

private:
    uint32_t
    Width(size_t k) const
    {
        // One additional limb accommodates normalization against the
        // MPIR grid. Unused coefficient slots do not hold a polynomial.
        return m_Plan.Bits[k] + GMP_NUMB_BITS;
    }

    int64_t
    ProposedBits(size_t power) const
    {
        // The higher coefficients grow during the scan. At row j their
        // contributions are suppressed by roughly (L_j U)^power. Use
        // only significant limbs of that contribution. Every product is
        // charged at its actual precision regardless of this prediction.
        if (m_Plan.FullWidth || !power || !m_LocalNonlinear.IsFinite() || m_LocalNonlinear.IsZero())
            return m_Plan.Bits[power];
        const auto scale =
            std::min<int64_t>(0, m_LocalNonlinear.BinaryExponent() + 1 + m_U.BinaryExponent());
        return int64_t(m_Plan.Bits.front()) + scale * int64_t(power);
    }

    uint32_t
    LocalWidth(size_t power) const
    {
        const auto relative = ProposedBits(power);
        return std::min(Width(power),
                        RoundToMpirLimbBits(static_cast<uint32_t>(std::max<int64_t>(1, relative))) +
                            uint32_t(GMP_NUMB_BITS));
    }

    RefOrbitFitPlan m_Plan;
    size_t m_Active{};
    ReturnMapErrorBound m_LocalNonlinear;
    ReturnMapErrorBound m_Noise, m_Floor, m_U, m_Remainder, m_Slope;
    std::array<ReturnMapErrorBound, RefOrbitFitPlan::MaxTerms> m_Powers{}, m_Scaled{}, m_Norms{};
    std::array<ScopedMpirComplex, RefOrbitFitPlan::MaxTerms> m_Coefficients;
    ReturnMapArithmetic m_Math;
    ScopedMpirComplex m_TwoH, m_Product, m_Accumulator, m_Sum, m_Square;
};

} // namespace FractalShark
