#pragma once

#include "HybridCapture.h"
#include "ScopedMpir.h"

#include <optional>

namespace FractalShark::ReturnMap {

// Fit up to the existing degree-eight model, using t = u^2 as variable.
// Bits[k] counts significant bits, not an absolute fixed-point position.
struct FitPlan {
    static constexpr size_t MaxTerms = 4;
    size_t Length{};
    size_t Terms{};
    bool FullWidth{};
    std::array<uint32_t, MaxTerms> Bits{};
    RefOrbitErrorBound Domain;
};

// Keep the predictor independent of the certificate. G estimates how
// errors from earlier steps grow. A estimates the linear response to
// t=u², initialized at Z1. For D'=(2H+D)D the scaled response D/A
// has quadratic coefficient A/(2H), hence the running sum L of its
// magnitudes estimates when the series in t ceases to be useful.
class PrecisionHints {
public:
    explicit PrecisionHints(uint32_t full) : m_Full(full) {}

    RefOrbitErrorBound
    Gain() const
    {
        return m_Gain;
    }

    // Proposal only. The interpolation proof independently scans the
    // projected prefix and can reject even a new record return.
    std::optional<int64_t>
    RecordScale(RefOrbitErrorBound z) const
    {
        if (!m_Usable || !RefOrbitErrorBound::Less(z, m_Best) || m_Nonlinear.IsZero() ||
            !m_Nonlinear.IsFinite())
            return std::nullopt;
        return m_Nonlinear.BinaryExponent() + 1;
    }

    void
    Observe(RefOrbitErrorBound z)
    {
        m_Gain = Sum(RefOrbitErrorBound::PowerOfTwo(0), Product(Twice(z), m_Gain));
        if (z.IsZero() || !z.IsFinite()) {
            m_Usable = false;
            return;
        }
        // A power-of-two upper estimate avoids a division in the hot path.
        m_Nonlinear =
            Sum(m_Nonlinear, RefOrbitErrorBound::ScaleByPowerOfTwo(m_Slope, -1 - z.BinaryExponent()));
        m_Slope = Product(m_Slope, Twice(z));
    }

    uint32_t
    NextBits(uint64_t index) const
    {
        if (!m_Gain.IsFinite())
            return static_cast<uint32_t>(m_Full);
        return Budget(m_Full - m_Gain.BinaryExponent() + Allowance(index));
    }

    bool
    NeedsWiderStep(uint64_t index, RefOrbitErrorBound z, uint32_t active) const
    {
        if (active >= m_Full)
            return false;
        const auto gain = Sum(RefOrbitErrorBound::PowerOfTwo(0), Product(Twice(z), m_Gain));
        // A small, transient change within the accumulation allowance
        // can wait for the next batch. A contraction may need c at full
        // width *on this very step*, even if much of Z is insignificant.
        return !gain.IsFinite() || m_Full - gain.BinaryExponent() > active + Allowance(index);
    }

    // An origin return at i need not follow the prefix for all i steps.
    // Retain the nonlinearity *before* each smaller record return q. A
    // jump from i uses that prefix's response but the current input and
    // gain. This also permits a non-record return, or one past limit/2.
    template <bool Adaptive>
    std::optional<FitPlan>
    Candidate(size_t index, uint64_t remaining, RefOrbitErrorBound z, bool wideHistory)
    {
        if (index < MinimumBlock || remaining < MinimumBlock || !m_Usable || z.IsZero() ||
            !RefOrbitErrorBound::Less(z, RefOrbitErrorBound::PowerOfTwo(-MinimumDepth)) ||
            m_Nonlinear.IsZero() || !m_Nonlinear.IsFinite())
            return std::nullopt;
        const bool record = RefOrbitErrorBound::Less(z, m_Best);
        const auto logL = m_Nonlinear.BinaryExponent() + 1;
        const auto level = std::bit_width(index) - 1;
        if (record) {
            m_Best = z;
            if constexpr (Adaptive) {
                if (!m_Prefixes[level].Tried)
                    m_Prefixes[level] = {index, logL, false};
            }
        }

        const auto gain = Sum(RefOrbitErrorBound::PowerOfTwo(0), Product(Twice(z), m_Gain));
        if (!gain.IsFinite())
            return std::nullopt;
        const auto exponent = z.BinaryExponent();
        // Perturbations start at u², so only P+2 log2 |u|-log2 G
        // relative bits are needed to aim at the original absolute scale.
        // Wide returns keep the recurrence and can reuse projections.
        const auto leading =
            Budget(m_Full + 2 * (exponent + 1) - gain.BinaryExponent() + Allowance(index));
        if (leading >= FitCeiling)
            return std::nullopt;
        if (record && index <= remaining && logL + 2 * (exponent + 1) < 0) {
            if constexpr (Adaptive)
                m_Prefixes[level].Tried = true;
            return Plan(index, logL, exponent, leading);
        }

        if constexpr (Adaptive) {
            // A speculative partial fit must not materialize a long
            // high-precision history just to train a short prefix. Try
            // at most one shortened fit per scale, longest viable first.
            if (!wideHistory)
                return std::nullopt;
            for (auto n = level + 1; n > 0; --n) {
                auto &prefix = m_Prefixes[n - 1];
                if (!prefix.Length || prefix.Tried || prefix.Length >= index ||
                    prefix.Length > remaining)
                    continue;
                const auto contraction = -(prefix.LogL + 2 * (exponent + 1));
                if (contraction <= 0 ||
                    (leading + contraction - 1) / contraction > int64_t(FitPlan::MaxTerms))
                    continue;
                prefix.Tried = true;
                return Plan(prefix.Length, prefix.LogL, exponent, leading);
            }
        }
        return std::nullopt;
    }

private:
    struct Prefix {
        size_t Length{};
        int64_t LogL{};
        bool Tried{};
    };

    FitPlan
    Plan(size_t length, int64_t logL, int64_t exponent, uint32_t leading) const
    {
        const auto contraction = -(logL + 2 * (exponent + 1));
        FitPlan plan;
        plan.Length = length;
        const auto terms = static_cast<size_t>((leading + contraction - 1) / contraction);
        // If even degree eight may not cover the entire future trajectory,
        // use the cheaper quartic for now. An actual failed tail probe
        // may later justify the full octic reconstruction.
        plan.Terms = terms > FitPlan::MaxTerms ? 2 : std::max<size_t>(1, terms);
        const auto savings = static_cast<int64_t>((leading + plan.Terms - 1) / plan.Terms);
        // Spread the precision across the fitted domain. Later powers
        // are suppressed by approximately (L |u|²)^(k-1). Keep a small
        // neighborhood of the measured return even for a speculative fit.
        const auto domain = std::max(exponent + 2, -(logL + savings + 1) / 2);
        plan.Domain = RefOrbitErrorBound::PowerOfTwo(domain);
        const auto drop = std::max<int64_t>(0, -logL - 2 * domain);
        for (size_t k = 0; k < plan.Terms; ++k)
            plan.Bits[k] = Budget(int64_t(leading) - static_cast<int64_t>(k) * drop);
        return plan;
    }

    static int64_t
    Allowance(uint64_t index)
    {
        // 2 ceil(log2(n+1)) makes the proposed extra per-step noise
        // decrease at least as fast as 1/(n+1)^2. Actual propagated
        // errors below are still checked independently on every use.
        return 2 * std::bit_width(index);
    }
    uint32_t
    Budget(int64_t proposed) const
    {
        constexpr int64_t sampleBits = std::numeric_limits<double>::digits + 1;
        return std::min(
            static_cast<uint32_t>(m_Full),
            WholeLimbs(static_cast<uint32_t>(std::clamp<int64_t>(proposed, sampleBits, m_Full))));
    }
    // One slot per binary length scale bounds the sum of speculative
    // shortened training lengths by a geometric series, even on a long
    // orbit with a near return at almost every sample.
    std::array<Prefix, std::numeric_limits<size_t>::digits> m_Prefixes{};
    int64_t m_Full;
    bool m_Usable{true};
    RefOrbitErrorBound m_Gain = RefOrbitErrorBound::PowerOfTwo(0);
    RefOrbitErrorBound m_Slope = RefOrbitErrorBound::PowerOfTwo(0);
    RefOrbitErrorBound m_Nonlinear;
    RefOrbitErrorBound m_Best = RefOrbitErrorBound::PowerOfTwo(-MinimumDepth);
};

// A' = 2 H A is independent of all the higher coefficients. Compute it
// ahead on one CPU worker. The consumer still uses the old A for every
// nonlinear product, then installs A' and charges its rounding error.
// A pair of fixed tiles allows the worker to fill one while the fitting
// thread reads the other. No orbit-sized heap allocations or spin waits.
class LinearSeries {
public:
    struct Entry {
        explicit Entry(uint32_t width) : Value(width) {}
        Pair Value;
        RefOrbitErrorBound Error;
    };

    LinearSeries(const TemplateHistory &history, size_t length, uint32_t width, uint32_t capacity)
        : m_History(history), m_Length(length), m_A(width), m_H(capacity), m_TwoH(width), m_Math(width)
    {
        mpf_set_ui(m_A.X, 1);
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
                    const auto doubling = Arithmetic::Double(m_TwoH, m_H);
                    entry.Error =
                        Sum(m_Math.Multiply(entry.Value, m_TwoH, m_A), Product(doubling, m_A.Norm()));
                    m_A.Set(entry.Value);
                }
            },
            nullptr);
    }

    const TemplateHistory &m_History;
    const size_t m_Length;
    Pair m_A, m_H, m_TwoH;
    Arithmetic m_Math;
    std::array<std::optional<Entry>, 2 * TileSize> m_Tiles;
    Platform::TaskWorkers m_Workers;
    std::optional<Platform::TaskWorkers::Batch> m_Batch;
};

// A prefix is trained only after the stopping driver asks for another
// sample. For |t| <= U, maintain |D - P(t)| <= B |t| + F. The separate
// floor F includes ST rounding even when the displacement is zero.
class ReturnPolynomial {
public:
    ReturnPolynomial(const FitPlan &plan, RefOrbitErrorBound noise)
        : m_Plan(plan), m_Noise(noise), m_Floor(noise), m_U(Square(plan.Domain)),
          m_Coefficients{Pair(Width(0)), Pair(Width(1)), Pair(Width(2)), Pair(Width(3))},
          m_Math(Width(0)), m_TwoH(Width(0)), m_Product(Width(0)), m_Accumulator(Width(0)),
          m_Sum(Width(0)), m_Square(Width(0))
    {
        mpf_set_ui(m_Coefficients.front().X, 1);
        m_Powers.front() = RefOrbitErrorBound::PowerOfTwo(0);
        for (size_t i = 1; i < m_Plan.Terms; ++i)
            m_Powers[i] = Product(m_Powers[i - 1], m_U);
    }

    const FitPlan &
    Plan() const
    {
        return m_Plan;
    }

    // Compute the radius used when reusing the two recorded words.
    // Every coefficient here multiplies at least one power of t.
    RefOrbitErrorBound
    Variation()
    {
        m_Slope = {};
        for (size_t i = 0; i < m_Plan.Terms; ++i) {
            m_Norms[i] = m_Coefficients[i].Norm();
            m_Scaled[i] = Product(m_Norms[i], m_Powers[i]);
            m_Slope = Sum(m_Slope, m_Scaled[i]);
        }
        return Sum(Product(Sum(m_Slope, m_Remainder), m_U), m_Floor);
    }

    bool
    Advance(const Pair &h, RefOrbitErrorBound epsilon, const LinearSeries::Entry *linearStep)
    {
        const auto z = Sum(h.Norm(), epsilon);
        const auto doubling = Arithmetic::Double(m_TwoH, h);
        RefOrbitErrorBound rounding;
        RefOrbitErrorBound omitted;
        for (size_t i = 0; i < m_Plan.Terms; ++i)
            for (size_t j = m_Plan.Terms - i - 1; j < m_Plan.Terms; ++j)
                omitted = Sum(omitted, Product(m_Scaled[i], m_Scaled[j]));

        if (!z.IsZero())
            m_LocalNonlinear =
                Sum(m_LocalNonlinear,
                    RefOrbitErrorBound::ScaleByPowerOfTwo(m_Norms.front(), -1 - z.BinaryExponent()));

        // Descending order leaves the lower powers intact during
        // convolution. Equal cross products are doubled only once.
        for (size_t power = m_Plan.Terms; power > 0; --power) {
            const size_t i = power - 1;
            if (!i && linearStep) {
                rounding = Sum(rounding, Product(linearStep->Error, m_Powers[i]));
                m_Coefficients.front().Set(linearStep->Value);
                break;
            }
            const auto work = LocalWidth(i);
            m_Accumulator.Target(work);
            m_Product.Target(work);
            m_Sum.Target(work);
            const auto linear = m_Math.Multiply(m_Accumulator, m_TwoH, m_Coefficients[i]);
            auto error = Sum(linear, Product(doubling, m_Norms[i]));
            for (size_t k = 0; k < (i + 1) / 2; ++k) {
                const auto j = i - 1 - k;
                auto term = m_Math.Multiply(m_Product, m_Coefficients[k], m_Coefficients[j]);
                if (j != k) {
                    term = Sum(Twice(term), Arithmetic::Double(m_Sum, m_Product));
                    m_Product.Swap(m_Sum);
                }
                const auto add = Arithmetic::Add(m_Sum, m_Accumulator, m_Product);
                m_Accumulator.Swap(m_Sum);
                error = Sum(error, Sum(term, add));
            }
            rounding = Sum(rounding, Product(error, m_Powers[i]));
            m_Coefficients[i].Set(m_Accumulator);
        }

        // (2S+D)D - (2H+P)P = (2S+D+P)(D-P) + 2(S-H)P.
        // Separate terms independent of t from those divisible by |t|.
        const auto propagation =
            Sum(Twice(Sum(z, m_Floor)), Product(Sum(Twice(m_Slope), m_Remainder), m_U));
        const auto transport =
            Sum(Product(propagation, m_Remainder), Twice(Product(Sum(epsilon, m_Floor), m_Slope)));
        m_Remainder = Sum(transport, Sum(rounding, Product(omitted, m_U)));
        m_Floor = Sum(Product(Sum(Twice(z), m_Floor), m_Floor), m_Noise);
        return m_Remainder.IsFinite() && m_Floor.IsFinite();
    }

    // Evaluate only the new endpoint. All prior interiors have a separate
    // projection guarantee. The input's uncertainty flows through u² once.
    bool
    Step(const Pair &base,
         RefOrbitErrorBound baseError,
         const Pair &center,
         RefOrbitErrorBound error,
         Pair &out,
         RefOrbitErrorBound &radius)
    {
        const auto r = center.Norm();
        const auto input = Sum(r, error);
        if (!RefOrbitErrorBound::Less(input, m_Plan.Domain))
            return false;
        const auto squareError = m_Math.Multiply(m_Square, center, center);
        const auto tError = Sum(squareError, Product(Sum(Twice(r), error), error));
        const auto tSize = Square(input);
        m_Accumulator.Set(m_Coefficients[m_Plan.Terms - 1]);
        m_Product.Target(Width(0));
        m_Sum.Target(Width(0));
        RefOrbitErrorBound evaluation;
        for (size_t power = m_Plan.Terms; power > 0; --power) {
            const auto &constant = power == 1 ? base : m_Coefficients[power - 2];
            const auto multiply = m_Math.Multiply(m_Product, m_Accumulator, m_Square);
            const auto add = Arithmetic::Add(m_Sum, m_Product, constant);
            evaluation = Sum(Sum(Product(evaluation, tSize), Product(m_Accumulator.Norm(), tError)),
                             Sum(multiply, add));
            m_Accumulator.Swap(m_Sum);
            // The accumulator initially had the narrowest coefficient's
            // precision. Its former buffer is now scratch for the next sum.
            m_Sum.Target(Width(0));
        }
        const auto residual = Sum(Product(m_Remainder, tSize), m_Floor);
        radius = Sum(baseError, Sum(evaluation, residual));
        out.Set(m_Accumulator);
        return Inside(Sum(out.Norm(), radius));
    }

private:
    uint32_t
    Width(size_t k) const
    {
        // One additional limb accommodates normalization against the
        // MPIR grid. Unused coefficient slots do not hold a polynomial.
        return m_Plan.Bits[k] + GMP_NUMB_BITS;
    }

    uint32_t
    LocalWidth(size_t power) const
    {
        // The higher coefficients grow during the scan. At row j their
        // contributions are suppressed by roughly (L_j U)^power. Use
        // only significant limbs of that contribution. Every product is
        // charged at its actual precision regardless of this prediction.
        if (m_Plan.FullWidth || !power || !m_LocalNonlinear.IsFinite() || m_LocalNonlinear.IsZero())
            return Width(power);
        const auto scale =
            std::min<int64_t>(0, m_LocalNonlinear.BinaryExponent() + 1 + m_U.BinaryExponent());
        const auto relative = int64_t(m_Plan.Bits.front()) + scale * int64_t(power);
        return std::min(
            Width(power),
            WholeLimbs(static_cast<uint32_t>(std::max<int64_t>(1, relative))) + uint32_t(GMP_NUMB_BITS));
    }

    FitPlan m_Plan;
    RefOrbitErrorBound m_LocalNonlinear;
    RefOrbitErrorBound m_Noise, m_Floor, m_U, m_Remainder, m_Slope;
    std::array<RefOrbitErrorBound, FitPlan::MaxTerms> m_Powers{}, m_Scaled{}, m_Norms{};
    std::array<Pair, FitPlan::MaxTerms> m_Coefficients;
    Arithmetic m_Math;
    Pair m_TwoH, m_Product, m_Accumulator, m_Sum, m_Square;
};

} // namespace FractalShark::ReturnMap
