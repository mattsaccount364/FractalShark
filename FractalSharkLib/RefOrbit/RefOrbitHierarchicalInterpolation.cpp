#include "stdafx.h"
#include "RefOrbit/RefOrbitHierarchicalInterpolation.h"

#include "AbortMonitor.h"
#include "ConsoleLog.h"
#include "RefOrbit/RefOrbitHierarchicalTrajectory.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <utility>

namespace FractalShark {

RefOrbitInterpolationDisk::RefOrbitInterpolationDisk(int64_t scale, ReturnMapErrorBound noise)
    : Scale(scale), Noise(noise),
      Variation(ReturnMapErrorBound::Add(ReturnMapErrorBound::PowerOfTwo(scale),
                                         ReturnMapErrorBound::Twice(noise))),
      Sensitivity(ReturnMapErrorBound::PowerOfTwo(0)), Floor(noise)
{
}

bool
RefOrbitInterpolationDisk::Advance(ReturnMapErrorBound upper)
{
    // H is the finite reference at this row. If F = H + D, the next
    // difference is (2H+D)D plus local noise. The positive coefficient
    // norm at R=2^Scale obeys this same inequality. Two noise allowances
    // also enclose a second finite trajectory started inside the disk.
    const auto bound = ReturnMapErrorBound::Add(upper, Variation);
    if (!InsideReturnMapDisk(bound))
        return false;
    // Compare the exponents of the two *bounds* already used by this
    // recurrence. No lower bound on the actual orbit point is needed.
    const auto gap = upper.IsZero() || Variation.IsZero()
                         ? int64_t(0)
                         : upper.BinaryExponent() - Variation.BinaryExponent();
    m_MinExponentGap = m_Length == 1 ? gap : std::min(m_MinExponentGap, gap);
    ++m_Length;

    const auto factor = ReturnMapErrorBound::Twice(bound);
    Sensitivity = ReturnMapErrorBound::Multiply(factor, Sensitivity);
    Floor = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(factor, Floor), Noise);
    Variation = ReturnMapErrorBound::Add(
        ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(upper), Variation), Variation),
        ReturnMapErrorBound::Twice(Noise));
    return Sensitivity.IsFinite() && Floor.IsFinite() && Variation.IsFinite();
}

int64_t
RefOrbitInterpolationDisk::AnalyticRadiusBits() const
{
    // ReturnMapRadius.exponent_room and wider. For p rows and L = 2^h,
    // 2 L p V_j <= H_j at every interior row lets the majorant grow
    // from L to at most 2 L times the ordinary one. The two bits cover
    // the factor 2 and the unknown fractional part of log2 V_j.
    const auto rows = static_cast<int64_t>(std::bit_width(m_Length - 1));
    // Keep the final exponent adjustment representable at every order.
    constexpr int64_t maxBits = std::numeric_limits<int64_t>::max() / RefOrbitSparseReturns::MaxNodes;
    return std::clamp(m_MinExponentGap - rows - 2, int64_t(0), maxBits);
}

ReturnMapErrorBound
RefOrbitInterpolationDisk::Transport(ReturnMapErrorBound input) const
{
    return ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(Sensitivity, input), Floor);
}

bool
RefOrbitInterpolationDisk::Contains(ReturnMapErrorBound input) const
{
    return ReturnMapErrorBound::Less(input, ReturnMapErrorBound::PowerOfTwo(Scale - 1));
}

namespace {

struct RefOrbitTermProduct {
    HpShark::NTT::InterpolationProducts *Device;

    void
    operator()(mpf_ptr out, mpf_srcptr left, mpf_srcptr right) const
    {
        if (Device)
            Device->Multiply(out, left, right);
        else
            mpf_mul(out, left, right);
    }
};

// A product has one rounding term per multiply and one inherited
// uncertainty per operand. Keeping the center separate lets a quotient
// be proposed by MPIR and certified by multiplication alone.
struct Enclosed {
    ScopedMpirComplex Value;
    ReturnMapErrorBound Error;

    explicit Enclosed(uint32_t bits) : Value(bits) {}

    void
    Difference(const ScopedMpirComplex &a, const ScopedMpirComplex &b)
    {
        Error = ReturnMapArithmetic::Subtract(Value, a, b);
    }

    void
    Multiply(ReturnMapArithmetic &math,
             const Enclosed &a,
             const Enclosed &b,
             RefOrbitTermProduct product)
    {
        const auto rounding = math.MultiplyUsing(Value, a.Value, b.Value, product);
        const auto left = ReturnMapErrorBound::Multiply(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(a.Value), a.Error), b.Error);
        const auto right = ReturnMapErrorBound::Multiply(ReturnMapMagnitude(b.Value), a.Error);
        Error = ReturnMapErrorBound::Add(rounding, ReturnMapErrorBound::Add(left, right));
    }

    void
    Swap(Enclosed &other)
    {
        Value.Swap(other.Value);
        std::swap(Error, other.Error);
    }

    bool
    Accumulate(const Enclosed &term, ScopedMpirComplex &scratch)
    {
        const auto rounding = ReturnMapArithmetic::Add(scratch, Value, term.Value);
        Value.Swap(scratch);
        Error = ReturnMapErrorBound::Add(Error, ReturnMapErrorBound::Add(term.Error, rounding));
        return Error.IsFinite();
    }
};

// A term's denominator is independent of the shared target product.
// Its worker can start those multiplications while the caller builds
// the product in the same order as the serial evaluator. Publication
// transfers read access only. Storage outlives the entire worker batch.
class RefOrbitSharedProduct {
public:
    explicit RefOrbitSharedProduct(uint32_t bits) : m_Product(bits) {}

    bool
    Build(std::span<const RefOrbitReturnObservation> data,
          const ScopedMpirComplex &target,
          RefOrbitTermProduct product)
    {
        const auto bits = m_Product.Value.Bits();
        ReturnMapArithmetic math(bits);
        Enclosed delta(bits), temp(bits);
        m_Product.Difference(target, *data.front().Node);
        for (size_t i = 1; i < data.size(); ++i) {
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            delta.Difference(target, *data[i].Node);
            temp.Multiply(math, m_Product, delta, product);
            m_Product.Swap(temp);
        }
        m_State.store(State::Ready, std::memory_order_release);
        return true;
    }

    const Enclosed *
    Wait() const
    {
        auto state = m_State.load(std::memory_order_acquire);
        while (state == State::Pending) {
            _mm_pause();
            state = m_State.load(std::memory_order_acquire);
        }
        return state == State::Ready ? &m_Product : nullptr;
    }

    void
    Stop() noexcept
    {
        // Batch also calls Stop during exception unwinding. Unblock
        // waiters on an abandoned product without revoking a ready one.
        if (m_State.load(std::memory_order_relaxed) == State::Pending)
            m_State.store(State::Cancelled, std::memory_order_release);
    }

private:
    enum class State { Pending, Ready, Cancelled };
    Enclosed m_Product;
    std::atomic<State> m_State{State::Pending};
};

class RefOrbitInterpolationMath {
public:
    RefOrbitInterpolationMath(uint32_t bits, RefOrbitTermProduct product)
        : m_Scalar(product), m_Math(bits), m_Num(bits), m_Den(bits), m_Delta(bits), m_Temp(bits),
          m_Product(bits), m_Residual(bits)
    {
    }

    bool
    Term(std::span<const RefOrbitReturnObservation> data,
         size_t i,
         const ScopedMpirComplex &target,
         const RefOrbitSharedProduct *shared,
         Enclosed &term)
    {
        // A small term only needs enough relative digits to fit the same
        // absolute endpoint budget. Keep differences at the full width:
        // clustered inputs can cancel thousands of their leading limbs.
        const auto bits = term.Value.Bits();
        m_Num.Value.SetWorkingBits(bits);
        m_Den.Value.SetWorkingBits(bits);
        m_Temp.Value.SetWorkingBits(bits);
        m_Product.SetWorkingBits(bits);
        m_Residual.SetWorkingBits(bits);
        // y0 + sum_i (yi-y0) L_i(t). Subtracting the common constant
        // first avoids multiplying a large shared offset by noisy weights.
        const auto measure = [&](Enclosed &offset) {
            offset.Difference(*data[i].Value, *data.front().Value);
            offset.Error = ReturnMapErrorBound::Add(
                offset.Error, ReturnMapErrorBound::Add(data[i].Radius, data.front().Radius));
        };
        if (!shared)
            measure(m_Num);
        mpf_set_ui(m_Den.Value.Real(), 1);
        mpf_set_ui(m_Den.Value.Imag(), 0);
        m_Den.Error = {};
        for (size_t j = 0; j < data.size(); ++j) {
            // A single quotient can now involve 129 multi-million-bit
            // factors. Let the caller cancel between multiplications.
            if (AbortMonitor::GetStopCalculatingGlobal())
                return false;
            if (!shared) {
                if (i == j)
                    continue;
                m_Delta.Difference(target, *data[j].Node);
                m_Temp.Multiply(m_Math, m_Num, m_Delta, m_Scalar);
                m_Num.Swap(m_Temp);
            }
            // With P(t) shared, the omitted factor (t-x_i) goes into
            // the denominator. Its error is paid like every other gap.
            m_Delta.Difference(i == j ? target : *data[i].Node, *data[j].Node);
            m_Temp.Multiply(m_Math, m_Den, m_Delta, m_Scalar);
            m_Den.Swap(m_Temp);
        }
        if (shared) {
            // The differences remain full width even when products are
            // clipped. No worker ever reads a partially written product.
            measure(m_Delta);
            const auto *product = shared->Wait();
            if (!product)
                return false;
            m_Num.Multiply(m_Math, m_Delta, *product, m_Scalar);
        }
        const auto dx = ReturnMapErrorBound::FromMpfLower(m_Den.Value.Real());
        const auto dy = ReturnMapErrorBound::FromMpfLower(m_Den.Value.Imag());
        const auto lower = ReturnMapErrorBound::Less(dx, dy) ? dy : dx;
        if (!lower.IsFinite() || lower.IsZero())
            return false;
        const auto shift = lower.BinaryExponent() - 1;
        if (!ReturnMapErrorBound::Less(m_Den.Error, ReturnMapErrorBound::PowerOfTwo(shift)))
            return false;

        // Form an untrusted complex quotient. Its verified error is
        // |N-Dq| / |D|, with |D| >= 2^shift from the test above. In
        // particular a repeated or unresolved input cannot be divided by.
        const auto &d = m_Den.Value;
        const auto &n = m_Num.Value;
        auto a = m_Temp.Value.Real();
        auto b = m_Temp.Value.Imag();
        auto norm = m_Delta.Value.Real();
        m_Scalar(a, d.Real(), d.Real());
        m_Scalar(b, d.Imag(), d.Imag());
        mpf_add(norm, a, b);
        if (!mpf_sgn(norm))
            return false;
        m_Scalar(a, n.Real(), d.Real());
        m_Scalar(b, n.Imag(), d.Imag());
        mpf_add(a, a, b);
        mpf_div(term.Value.Real(), a, norm);
        m_Scalar(a, n.Imag(), d.Real());
        m_Scalar(b, n.Real(), d.Imag());
        mpf_sub(a, a, b);
        mpf_div(term.Value.Imag(), a, norm);

        const auto multiply = m_Math.MultiplyUsing(m_Product, d, term.Value, m_Scalar);
        const auto subtract = ReturnMapArithmetic::Subtract(m_Residual, n, m_Product);
        const auto residual = ReturnMapErrorBound::Add(ReturnMapMagnitude(m_Residual),
                                                       ReturnMapErrorBound::Add(multiply, subtract));
        const auto inherited = ReturnMapErrorBound::Add(
            m_Num.Error, ReturnMapErrorBound::Multiply(m_Den.Error, ReturnMapMagnitude(term.Value)));
        term.Error = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Add(residual, inherited), -shift);
        return term.Error.IsFinite();
    }

private:
    RefOrbitTermProduct m_Scalar;
    ReturnMapArithmetic m_Math;
    Enclosed m_Num, m_Den, m_Delta, m_Temp;
    ScopedMpirComplex m_Product, m_Residual;
};

// Each nonzero node owns one independently checked quotient. The caller owns
// its MPIR allocation, so no result borrows storage from a worker's TLS arena.
// Keep concurrent publications on separate cache lines.
enum class RefOrbitTermState { Pending, Ready, Rejected, Cancelled };
struct alignas(64) RefOrbitTermSlot {
    std::optional<Enclosed> Term;
    std::atomic<RefOrbitTermState> State{RefOrbitTermState::Pending};
};

RefOrbitInterpolationResult
AccumulateRefOrbitTerms(std::span<const RefOrbitReturnObservation> observations,
                        const ScopedMpirComplex &target,
                        Enclosed &sum,
                        ScopedMpirComplex &scratch,
                        RefOrbitInterpolationWorkers workers)
{
    const auto count = static_cast<uint32_t>(observations.size() - 1);
    const auto threads = workers.Team && count > 1
                             ? std::clamp(Platform::LogicalProcessorCount(),
                                          1u,
                                          std::min(count, RefOrbitSparseReturns::MaxWorkers))
                             : 1u;
    const auto bits = sum.Value.Bits();
    // A wide fit would repeat almost the same numerator in every lane.
    // Compute P(t) = product_j (t-x_j) once, including x_0 = 0. If t
    // hits a node, use the original omitted-factor formula to avoid 0/0.
    // Check exact equality before dispatch. A hit uses full-width
    // omitted factors, including for already scheduled workers.
    const auto hit = [&](const RefOrbitReturnObservation &slot) {
        return !mpf_cmp(target.Real(), slot.Node->Real()) && !mpf_cmp(target.Imag(), slot.Node->Imag());
    };
    std::optional<RefOrbitSharedProduct> product;
    if (count > RefOrbitSparseReturns::InitialNodes &&
        std::ranges::none_of(observations.subspan(1), hit))
        product.emplace(bits);
    auto *shared = product ? &*product : nullptr;
    const auto width = [&](size_t i) {
        const auto requested = observations[i].ProductBits;
        return shared && requested ? std::min(requested, bits) : bits;
    };
    // Preserve the streaming, single-scratch calculation for ST and for
    // short trials. It also provides the order oracle for the threaded path.
    if (threads == 1) {
        if (shared && !shared->Build(observations, target, {workers.Products}))
            return {false, true, threads};
        RefOrbitInterpolationMath math(bits, {workers.Products});
        Enclosed term(bits);
        for (size_t i = 1; i < observations.size(); ++i) {
            term.Value.SetWorkingBits(width(i));
            const bool valid = math.Term(observations, i, target, shared, term);
            if (AbortMonitor::GetStopCalculatingGlobal())
                return {false, true, threads};
            if (!valid || !sum.Accumulate(term, scratch))
                return {false, false, threads};
        }
        return {true, false, threads};
    }

    std::array<RefOrbitTermSlot, RefOrbitSparseReturns::MaxNodes> slots;
    for (size_t i = 0; i < count; ++i)
        slots[i].Term.emplace(width(i + 1));

    // Product widths can differ considerably. Claim terms in index
    // order as lanes become free. Only the ticket needs to be unique.
    // Each slot publishes its own data, including a failed index, so the
    // ordered reader never skips a failure or waits on an unclaimed hole.
    std::atomic<size_t> next{};
    const auto evaluate = [&](uint32_t lane) {
        RefOrbitInterpolationMath math(bits, {lane == 0 ? workers.Products : nullptr});
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count)
                break;
            auto &slot = slots[i];
            if (AbortMonitor::GetStopCalculatingGlobal()) {
                slot.State.store(RefOrbitTermState::Cancelled, std::memory_order_release);
                return;
            }
            const bool valid = math.Term(observations, i + 1, target, shared, *slot.Term);
            slot.State.store(valid ? RefOrbitTermState::Ready : RefOrbitTermState::Rejected,
                             std::memory_order_release);
            if (!valid)
                return;
        }
    };

    // Borrow threads for this endpoint alone. Completed workers can park
    // immediately, including during the subsequent copy of a long interior.
    Platform::TaskWorkers::Batch batch(
        *workers.Team,
        threads - 1,
        [&](size_t lane) {
            MpirTlsScope tls(MpirTlsScope::Mode::Bounded);
            evaluate(static_cast<uint32_t>(lane) + 1);
        },
        [&]() noexcept {
            if (shared)
                shared->Stop();
        });
    if (shared && !shared->Build(observations, target, {workers.Products}))
        return {false, true, threads};
    evaluate(0);

    // Rounding both the MPIR sum and the outward radius is order sensitive.
    // Consume by observation index regardless of the order of completion.
    RefOrbitInterpolationResult result{true, false, threads};
    for (size_t i = 0; i < count; ++i) {
        auto &slot = slots[i];
        RefOrbitTermState state;
        while ((state = slot.State.load(std::memory_order_acquire)) == RefOrbitTermState::Pending) {
            if (batch.Failed())
                batch.Wait();
            _mm_pause();
        }
        if (state != RefOrbitTermState::Ready) {
            result.Accepted = false;
            result.Cancelled = state == RefOrbitTermState::Cancelled;
            break;
        }
        if (!sum.Accumulate(*slot.Term, scratch)) {
            result.Accepted = false;
            break;
        }
    }
    batch.Wait();
    if (AbortMonitor::GetStopCalculatingGlobal())
        return {false, true, threads};
    return result;
}

} // namespace

RefOrbitInterpolationResult
InterpolateRefOrbitEndpoint(const RefOrbitInterpolationDisk &disk,
                            std::span<const RefOrbitReturnObservation> observations,
                            const ScopedMpirComplex &target,
                            ScopedMpirComplex &out,
                            ReturnMapErrorBound &error,
                            RefOrbitInterpolationWorkers workers)
{
    if (AbortMonitor::GetStopCalculatingGlobal())
        return {.Cancelled = true};
    if (observations.empty() || observations.size() > RefOrbitSparseReturns::MaxNodes + 1 ||
        !disk.Contains(ReturnMapMagnitude(target)) ||
        !ReturnMapMagnitude(*observations.front().Node).IsZero())
        return {};

    // Successive synthetic divisions by (t-t_i) increase the coefficient
    // norm on radius R by at most 2/R when |t_i| <= R/2. The remaining
    // polynomial is multiplied by every (target-t_i). This remainder is
    // independent of the conditioning of the calculated Lagrange weights.
    auto remainder = disk.Variation;
    ScopedMpirComplex scratch(out.Bits());
    for (const auto &observation : observations) {
        if (!disk.Contains(ReturnMapMagnitude(*observation.Node)) || !observation.Radius.IsFinite())
            return {};
        const auto rounding = ReturnMapArithmetic::Subtract(scratch, target, *observation.Node);
        const auto ratio = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Add(ReturnMapMagnitude(scratch), rounding), 1 - disk.Scale);
        remainder = ReturnMapErrorBound::Multiply(remainder, ratio);
    }
    // The k+1 inverse radii pay for 2L growth, leaving a factor 2/L^k
    // (ReturnMapRadius.saving). Keep the old bound on exponent overflow.
    // In particular, never scale the measured errors of the observations.
    const auto bits = disk.AnalyticRadiusBits();
    if (bits > 0 && observations.size() > 1) {
        const auto order = static_cast<int64_t>(observations.size() - 1);
        const auto tighter = ReturnMapErrorBound::ScaleByPowerOfTwo(remainder, 1 - bits * order);
        if (tighter.IsFinite())
            remainder = tighter;
    }
    Enclosed sum(out.Bits());
    sum.Error = ReturnMapErrorBound::Add(remainder, observations.front().Radius);
    // Keep the destination at the evaluation width even when the original
    // GPU sample came from a smaller grid.
    const auto &base = *observations.front().Value;
    sum.Error = ReturnMapErrorBound::Add(
        sum.Error,
        ReturnMapErrorBound::Add(ReturnMapErrorBound::CopyError(base.Real(), sum.Value.Real()),
                                 ReturnMapErrorBound::CopyError(base.Imag(), sum.Value.Imag())));
    if (!sum.Error.IsFinite())
        return {};
    mpf_set(sum.Value.Real(), base.Real());
    mpf_set(sum.Value.Imag(), base.Imag());
    const auto result = AccumulateRefOrbitTerms(observations, target, sum, scratch, workers);
    if (result.Accepted) {
        out.Swap(sum.Value);
        error = sum.Error;
    }
    return result;
}

namespace {

struct RefOrbitReturnAnchor {
    uint64_t Index;
    ReturnMapErrorBound SquareBound;
    // The center's magnitude excludes its error, as required for
    // Lagrange weights at the fixed dyadic interpolation nodes.
    double LogMagnitude;
    ReturnMapErrorBound InputError;
    ReturnMapErrorBound OutputError;
};

struct Traversal {
    size_t Input;
    size_t Output;
};

constexpr size_t InitialPool = 2 * RefOrbitSparseReturns::InitialNodes;
// Start with the same first/last 32 observations even when the table can
// grow beyond that window. Only open a wider search if its terms could
// pay for themselves and the narrower history has already failed.
constexpr size_t InitialHistory = 4 * InitialPool;
constexpr size_t CandidateHistory = RefOrbitSparseReturns::MaxNodes;
static_assert(std::has_single_bit(CandidateHistory) && InitialHistory <= CandidateHistory);
constexpr size_t NoAnchor = std::numeric_limits<size_t>::max();

// A cheap, target-independent index into the existing history. For every
// target t, |t - x| <= |t| + |x|. Keeping the smallest input radii minimizes
// the product of these upper bounds, even if the useful entrances occurred
// far from both ends of the tape. Real distances and conditioning still
// decide which of those labels to use. No wide coordinate is copied here.
struct RefOrbitDeepPair {
    ReturnMapErrorBound Radius;
    size_t Position;

    bool
    operator<(const RefOrbitDeepPair &other) const
    {
        if (ReturnMapErrorBound::Less(Radius, other.Radius))
            return true;
        if (ReturnMapErrorBound::Less(other.Radius, Radius))
            return false;
        return Position < other.Position;
    }
};

// One immutable base per length scale. Build its interior certificate
// only once, after enough observations are available to propose a jump.
struct ReturnLength {
    uint64_t Length;
    size_t Base;
    // Freeze the source discount at discovery, before any application.
    // All siblings read this same prefix. Only a new, enclosing length
    // inherits the additional discount computed by its children's scans.
    uint32_t Depth;
    uint32_t SourceDiscount;
    uint32_t CopyDiscount;
    RefOrbitInterpolationDisk Disk;
    // Build once as the first accepted interior is issued. A rejected
    // candidate never pays to compute this forecast.
    RefOrbitPrecisionHints Interior = RefOrbitPrecisionHints::RunSummary();
    bool InteriorReady{};
    ReturnMapScratchRows<Traversal> Pairs;
    std::array<RefOrbitDeepPair, CandidateHistory> Deepest;
    bool Checked{};
    bool Usable{};
    // Only the first open observation asks shorter maps for extra
    // precision. Zero means that no such passage has started yet.
    uint64_t ObserveUntil{};
    uint64_t PriorInteriors{}; // Frozen with the prefix. Never include its subsequent uses.

    ReturnLength(uint64_t length,
                 size_t base,
                 int64_t scale,
                 ReturnMapErrorBound noise,
                 uint32_t prefixDepth,
                 uint32_t discount)
        : Length(length), Base(base), Depth(prefixDepth + 1), SourceDiscount(discount),
          CopyDiscount(discount + 1), Disk(scale, noise)
    {
    }

    void
    Append(Traversal pair, ReturnMapErrorBound radius)
    {
        const RefOrbitDeepPair next{radius, Pairs.Size()};
        Pairs.Append(pair);
        // The heap root is the least useful retained entrance. Equal
        // radii prefer the earlier traversal, giving deterministic ties.
        if (next.Position < Deepest.size()) {
            Deepest[next.Position] = next;
            std::push_heap(Deepest.begin(), Deepest.begin() + Pairs.Size());
        } else if (next < Deepest.front()) {
            std::pop_heap(Deepest.begin(), Deepest.end());
            Deepest.back() = next;
            std::push_heap(Deepest.begin(), Deepest.end());
        }
    }
};

enum class RefOrbitNodePool { Nearest, Early, Deep };

struct RefOrbitSelectedNode {
    Traversal Source;
    double LogWeight; // Work estimate only. The MPIR quotient carries its own checked error.
};

// A fit must amortize its factor products over the block it replaces.
// At million-bit widths a CPU product, amortized across the team, can
// cost tens of ordinary GPU steps. Use one fixed work allowance, without
// timing the user's machine. Small fits pass even at MinimumLength.
// For k > 8 the shared product takes k multiplies, plus k terms with
// one numerator and k+1 denominator factors each. The screen cannot
// affect the per-component bound and is independent of the orbit preset.
constexpr size_t
InterpolationOrderLimit(uint64_t length)
{
    constexpr uint64_t stepsPerProduct = 32;
    size_t count = RefOrbitSparseReturns::InitialNodes;
    static_assert(2 * RefOrbitSparseReturns::InitialNodes * RefOrbitSparseReturns::InitialNodes *
                      stepsPerProduct <=
                  RefOrbitSparseReturns::MinimumLength);
    while (count < RefOrbitSparseReturns::MaxNodes &&
           (count + 1) * (count + 4) <= length / stepsPerProduct)
        ++count;
    return count;
}

struct RefOrbitFitBudget {
    int64_t Scale;
    double Initial;
    double Target;
    double Base;
    double Limit;
    size_t MaxOrder;
    uint32_t MinimumPadding;
    size_t LargestPool{};
    bool RemainderCovered{};

    // The proposal estimates the largest contribution, not their sum.
    // k centered differences each pay for both endpoints. Together with
    // the zero node and the remainder this gives 2(k+1) contributions.
    // Double it to leave a similar allowance for arithmetic. The checked
    // sum is authoritative even when the log estimate is inaccurate.
    // See ReturnMapHierarchy.centered_data and proposal_room.
    double
    Padding(size_t k) const
    {
        return std::max(MinimumPadding, 2u + static_cast<uint32_t>(std::bit_width(k)));
    }
};

struct Candidate {
    Traversal Source;
    double Distance;
    double Magnitude;
    double Error;
    size_t Arrival;
};

// Cache expensive distances only between a selected node and the remaining
// candidates. A one-term fit needs no pair differences. Wider searches
// reuse the same differences, including across nearest and early pools.
struct RefOrbitNodeSearch {
    std::array<Candidate, CandidateHistory> Pool;
    std::array<std::bitset<CandidateHistory>, CandidateHistory> Known;
    std::array<std::array<double, CandidateHistory>, CandidateHistory> Gaps;
    size_t Count{};
};

// At this separation the smaller magnitude contributes less than a
// binary64 significand bit to the larger. The proposal may use the
// larger magnitude alone. Comparable nodes still need a full subtraction
// to detect cancellation. No estimate is used by the arithmetic checks.
bool
SeparatedMagnitudes(double a, double b)
{
    return std::abs(a - b) > std::numeric_limits<double>::digits;
}

double
LogDistance(const ScopedMpirComplex &left, const ScopedMpirComplex &right, ScopedMpirComplex &scratch)
{
    ReturnMapArithmetic::Subtract(scratch, left, right);
    const auto d = ReturnMapMagnitude(scratch);
    return d.IsZero() ? -std::numeric_limits<double>::infinity() : d.Log2();
}

// Use the unbounded-exponent spacing of the published dyadic. This is
// conservative for native subnormals. Upper allows a binade crossing.
int64_t
ProjectionQuantum(const HDRFloat<double> &value, int digits)
{
    return int64_t(std::ilogb(std::abs(value.getMantissa()))) + value.getExp() + 1 - digits;
}

int64_t
MarginExponent(const RefOrbitSampleWords &word, int digits, uint32_t discount)
{
    const auto x = ProjectionQuantum(word.Real(), digits);
    const auto y = ProjectionQuantum(word.Imag(), digits);
    // Ordinary words start with 1/32 of the smaller component spacing.
    // Each additional bit halves the allowance shared by a whole prefix.
    constexpr int reserveBits = 5;
    return std::min(x, y) - reserveBits - discount;
}

// The source has M = 2^exponent of reserve and the scan bounds the
// displacement by D < M. Leave at least M/2^k for a future copy.
// Usually k = 1. In the final binade D = a*M/2 with 1 <= a < 2.
// Then 2-a is exact in binary64 (integers in units of 2^-52), even at
// the predecessor of 2. Extracting its exponent rounds the remainder
// down. At most 53 bits are spent per enclosing length, at most one
// length per binary slot. See ReturnMapHierarchy.tight_credit in Lean.
uint32_t
CopyMarginBits(ReturnMapErrorBound variation, int64_t exponent)
{
    if (variation.IsZero() || variation.BinaryExponent() < exponent - 1)
        return 1;
    return static_cast<uint32_t>(1 - std::ilogb(2.0 - variation.Magnitude().getMantissa()));
}

} // namespace

class RefOrbitSparseReturns::State {
public:
    State(uint32_t full,
          uint32_t storageBits,
          RefOrbitSampleFormat format,
          RefOrbitReturnMapStats &stats,
          RefOrbitHierarchicalTrajectory *trajectory)
        : m_Full(full), m_Format(format), m_Stats(stats), m_Trajectory(trajectory),
          m_Digits(format == RefOrbitSampleFormat::Native32 || format == RefOrbitSampleFormat::Hdr32
                       ? std::numeric_limits<float>::digits
                       : std::numeric_limits<double>::digits),
          m_Noise(ReturnMapStepNoise(full)), m_ValueBits(std::max(full, storageBits) + GMP_NUMB_BITS),
          m_Wide(m_ValueBits), m_Input(full + GMP_NUMB_BITS), m_Output(full + GMP_NUMB_BITS),
          m_Scratch(full + GMP_NUMB_BITS), m_Delta(full + GMP_NUMB_BITS), m_Math(full + GMP_NUMB_BITS)
    {
    }

    ReturnMapErrorBound
    Upper(const RefOrbitSampleWords &word) const
    {
        const auto upper = [&](const HDRFloat<double> &value) {
            const auto quantum = ProjectionQuantum(value, m_Digits);
            return ReturnMapErrorBound::Add(ReturnMapErrorBound::FromProjection(value),
                                            ReturnMapErrorBound::PowerOfTwo(quantum + 1));
        };
        return ReturnMapErrorBound::Norm(upper(word.Real()), upper(word.Imag()));
    }

    // Once a row has no proven spare margin, retain only shorter maps.
    // The 5/8-ULP fast comparison already supplies more than this margin.
    void
    Reserve(uint64_t index,
            const ScopedMpirComplex &center,
            ReturnMapErrorBound x,
            ReturnMapErrorBound y,
            const RefOrbitSampleWords &word)
    {
        if (index >= m_PrefixLimit)
            return;
        RefOrbitReturnMapStats probe;
        const auto extra =
            word.X && word.Y
                ? ReturnMapErrorBound::PowerOfTwo(MarginExponent(word, m_Digits, m_PrefixDiscount))
                : ReturnMapErrorBound{};
        if (!word.X || !word.Y ||
            !m_Gate.Accept(center.Real(), m_Format, ReturnMapErrorBound::Add(x, extra), probe) ||
            !m_Gate.Accept(center.Imag(), m_Format, ReturnMapErrorBound::Add(y, extra), probe)) {
            // The row itself can still end a map. Only a longer length
            // would need to copy this row as part of its interior.
            m_PrefixLimit = index;
            m_Stats.PrefixMarginLimit = index;
        }
    }

    size_t
    Find(uint64_t index) const
    {
        size_t lo = 0;
        size_t hi = m_Anchors.Size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (m_Anchors.Get(mid).Index < index)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo < m_Anchors.Size() && m_Anchors.Get(lo).Index == index ? lo : NoAnchor;
    }

    void
    Save(uint64_t index,
         const ScopedMpirComplex &point,
         ReturnMapErrorBound error,
         std::optional<int64_t> recordScale)
    {
        if (index < MinimumLength)
            return;
        const auto slot = std::bit_width(index) - 1;
        const bool newLength = recordScale && index <= m_PrefixLimit && !m_Lengths[slot];
        const auto norm = ReturnMapMagnitude(point);
        const auto bound = ReturnMapErrorBound::Square(ReturnMapErrorBound::Add(norm, error));
        bool useInput = false;
        const auto id = m_Anchors.Size();
        bool needed = newLength;
        for (auto &entry : m_Lengths) {
            if (!entry || entry->Length >= index || (entry->Checked && !entry->Usable))
                continue;
            useInput |= entry->Disk.Contains(bound);
            const auto from = Find(index - entry->Length);
            if (from != NoAnchor && entry->Disk.Contains(m_Anchors.Get(from).SquareBound)) {
                entry->Append({from, id}, m_Anchors.Get(from).SquareBound);
                if (entry->Length == m_Stats.LongestNestedCandidate)
                    m_Stats.LongestNestedPairs = entry->Pairs.Size();
                needed = true;
            }
        }
        if (!needed && !useInput)
            return;

        // These dyadic squares are fixed nodes. Do not allow uncertainty
        // in them to leak into a denominator. Transport it once to y_i.
        const auto rounding = m_Math.Multiply(m_Input, point, point);
        const auto inputError = ReturnMapErrorBound::Add(
            rounding,
            ReturnMapErrorBound::Multiply(
                ReturnMapErrorBound::Add(ReturnMapErrorBound::Twice(norm), error), error));
        const auto magnitude = ReturnMapMagnitude(m_Input);
        const auto nodeBound = ReturnMapErrorBound::Add(magnitude, inputError);
        m_Anchors.Append({index, nodeBound, magnitude.Log2(), inputError, error});
        m_Values.Append(point, error, norm);
        m_Nodes.Append(m_Input, inputError, nodeBound);
        ++m_Stats.SparseAnchors;
        if (newLength) {
            // L estimates the nonlinearity. Leave two coordinate
            // significands plus an accumulation guard in the proposed
            // disk. Enclose() checks every interior before it can be used.
            const int64_t scale = -*recordScale - 2 * m_Digits - int64_t(std::bit_width(index));
            m_Lengths[slot] = std::make_unique<ReturnLength>(
                index, id, scale, m_Noise, m_PrefixDepth, m_PrefixDiscount);
            if (m_PrefixDepth) {
                m_Lengths[slot]->PriorInteriors = m_Stats.InterpolationRows;
                ++m_Stats.NestedCandidates;
                // Anchors are appended in strictly increasing index order.
                m_Stats.LongestNestedCandidate = index;
                m_Stats.LongestNestedPairs = 0;
                m_Stats.LongestNestedTrials = 0;
            }
        }
    }

    bool
    Enclose(ReturnLength &entry, const RefOrbitProjectionPrefix &prefix, bool &cancelled)
    {
        if (entry.Length > m_PrefixLimit || entry.Length > prefix.Size())
            return false;
        auto &disk = entry.Disk;
        for (size_t j = 0; j + 1 < entry.Length; ++j) {
            if ((j & (AbortMonitor::AbortCheckInterval - 1)) == 0 &&
                AbortMonitor::GetStopCalculatingGlobal()) {
                cancelled = true;
                return false;
            }
            const auto word = prefix.Get(j);
            ++m_Stats.InterpolationScanRows;
            if (!word.X || !word.Y)
                return false;
            const auto exponent = MarginExponent(word, m_Digits, entry.SourceDiscount);
            if (!ReturnMapErrorBound::Less(disk.Variation, ReturnMapErrorBound::PowerOfTwo(exponent)))
                return false;
            // The largest discount is a uniform lower bound on the
            // remaining fraction. No per-point ancestry table is needed.
            entry.CopyDiscount = std::max(
                entry.CopyDiscount, entry.SourceDiscount + CopyMarginBits(disk.Variation, exponent));
            if (!disk.Advance(Upper(word)))
                return false;
        }
        return true;
    }

    void
    Candidates(
        const ReturnLength &entry, RefOrbitNodeSearch &search, double target, size_t window, bool deep)
    {
        const size_t size = entry.Pairs.Size();
        const auto count = std::min(size, window);
        search.Count = 0;
        std::array<size_t, CandidateHistory> positions;
        if (deep) {
            // The heap can contain more labels than the current tier.
            // Reproduce the smaller heap's set without touching wide data.
            const auto retained = std::min(size, entry.Deepest.size());
            std::array<RefOrbitDeepPair, CandidateHistory> ranked;
            std::partial_sort_copy(entry.Deepest.begin(),
                                   entry.Deepest.begin() + retained,
                                   ranked.begin(),
                                   ranked.begin() + count);
            bool middle = false;
            for (size_t i = 0; i < count; ++i) {
                const auto pos = ranked[i].Position;
                positions[i] = pos;
                middle |= pos >= count / 2 && pos < size - count / 2;
            }
            if (!middle)
                return;
            std::sort(positions.begin(), positions.begin() + count);
        } else {
            // A run of nearly identical entrances can evict all of the
            // early well-separated ones. Keep both ends for the first try.
            for (size_t i = 0; i < count; ++i)
                positions[i] = i < count / 2 ? i : size - count + i;
        }
        for (size_t k = 0; k < count; ++k) {
            const auto pair = entry.Pairs.Get(positions[k]);
            const auto seed = m_Anchors.Get(pair.Input);
            const auto result = m_Anchors.Get(pair.Output);
            const auto radius =
                ReturnMapErrorBound::Add(entry.Disk.Transport(seed.InputError), result.OutputError);
            if (!radius.IsFinite() || !entry.Disk.Contains(seed.SquareBound))
                continue;
            const auto magnitude = seed.LogMagnitude;
            auto distance = std::max(target, magnitude);
            if (!SeparatedMagnitudes(target, magnitude)) {
                m_Nodes.Load(pair.Input, m_Scratch);
                distance = LogDistance(m_Input, m_Scratch, m_Delta);
            }
            const auto error = radius.Log2();
            if (!std::isfinite(distance) || !std::isfinite(magnitude) || !std::isfinite(error))
                continue;
            // The workspace is retained across trials. A gap is valid
            // only for two positions in this particular sorted pool.
            search.Known[search.Count].reset();
            search.Pool[search.Count] = {pair, distance, magnitude, error, search.Count};
            ++search.Count;
        }
        std::sort(search.Pool.begin(),
                  search.Pool.begin() + search.Count,
                  [](const Candidate &a, const Candidate &b) {
                      return a.Distance == b.Distance ? a.Arrival < b.Arrival : a.Distance < b.Distance;
                  });
    }

    void
    MeasureGaps(RefOrbitNodeSearch &search, size_t selected, std::span<const size_t> candidates)
    {
        bool loaded = false;
        for (const size_t i : candidates) {
            if (i == selected || search.Known[selected][i])
                continue;
            const auto a = search.Pool[selected].Magnitude;
            const auto b = search.Pool[i].Magnitude;
            auto gap = std::max(a, b);
            if (!SeparatedMagnitudes(a, b)) {
                if (!loaded) {
                    m_Nodes.Load(search.Pool[selected].Source.Input, m_Scratch);
                    loaded = true;
                }
                m_Nodes.Load(search.Pool[i].Source.Input, m_Wide);
                gap = LogDistance(m_Scratch, m_Wide, m_Delta);
            }
            search.Gaps[selected][i] = search.Gaps[i][selected] = gap;
            search.Known[selected].set(i);
            search.Known[i].set(selected);
        }
    }

    size_t
    SelectPool(const ReturnLength &entry,
               RefOrbitFitBudget &fit,
               std::array<RefOrbitSelectedNode, MaxNodes> &chosen,
               RefOrbitNodePool &source)
    {
        // Neither quadratic gap matrix belongs on the render worker's
        // stack. Allocate each only on first use, and reuse its storage.
        if (!m_History)
            m_History = std::make_unique_for_overwrite<RefOrbitNodeSearch>();
        const auto visits = entry.Pairs.Size();
        RefOrbitNodeSearch *deep = nullptr;
        for (size_t window = InitialHistory; window <= CandidateHistory; window *= 2) {
            deep = nullptr;
            Candidates(entry, *m_History, fit.Target, window, false);
            if (const auto used = Search(*m_History, InitialNodes, window / 2, fit, chosen, source))
                return used;
            if (visits > window) {
                if (!m_Deep)
                    m_Deep = std::make_unique_for_overwrite<RefOrbitNodeSearch>();
                deep = m_Deep.get();
                Candidates(entry, *deep, fit.Target, window, true);
                if (const auto used = Search(*m_Deep, InitialNodes, window, fit, chosen, source)) {
                    source = RefOrbitNodePool::Deep;
                    return used;
                }
            }
            if (const auto used = Search(*m_History, window, window, fit, chosen, source))
                return used;
            if (visits <= window || fit.MaxOrder <= window)
                break;
        }
        // If the remainder already ruled out every subset, there
        // is no reason to change the order. Otherwise the closest nodes
        // can amplify a noisy observation long before the remainder fits.
        // Try the same pools with a data budget at every prefix. On an
        // outward excursion these charges can only grow. See
        // ReturnMapHierarchy.prefix_obstruction for the exact geometry.
        // Elsewhere they can shrink, so keep the unrestricted search first.
        // Neither estimate accepts an endpoint.
        if (!fit.RemainderCovered)
            return 0;
        // An extra proposal can make an otherwise useful early anchor
        // too noisy for a longer extrapolation. Ask the second ordering
        // to leave the conditioning allocation intact (training_reserve
        // with saved = extra), even before a parent has been discovered.
        auto retryFit = fit;
        retryFit.MinimumPadding = std::max(fit.MinimumPadding, m_Stats.Precision.InterpolationBits);
        if (retryFit.Base + retryFit.MinimumPadding >= retryFit.Limit)
            return 0;
        const auto retry = [&](RefOrbitNodeSearch &search) {
            std::array<size_t, CandidateHistory> pool;
            for (size_t i = 0; i < search.Count; ++i)
                pool[i] = i;
            return Score(search, {pool.data(), search.Count}, retryFit.MaxOrder, retryFit, chosen, true);
        };
        if (const auto used = retry(*m_History)) {
            source = RefOrbitNodePool::Nearest;
            return used;
        }
        if (deep) {
            source = RefOrbitNodePool::Deep;
            return retry(*deep);
        }
        return 0;
    }

    size_t
    Select(const ReturnLength &entry,
           ReturnMapErrorBound budget,
           uint64_t priorInteriors,
           std::array<RefOrbitSelectedNode, MaxNodes> &chosen,
           RefOrbitNodePool &source)
    {
        const auto &disk = entry.Disk;
        const auto target = ReturnMapMagnitude(m_Input).Log2();
        const auto limit = budget.Log2();
        const auto base =
            ReturnMapErrorBound::Add(m_Anchors.Get(entry.Base).OutputError, disk.Floor).Log2();
        // Keep the original one-limb screen for independent maps. A
        // higher level may have very few distinct, strongly extrapolated
        // observations. Size its proposal slack from the actual order.
        // In a passage collecting observations for the next level, aim
        // at the unscaled noise budget even for the strongest term.
        const auto ordinary = entry.Depth == 1 ? uint32_t(GMP_NUMB_BITS) : 0u;
        if (!std::isfinite(limit) || !std::isfinite(target) || base + ordinary >= limit) {
            ++m_Stats.InterpolationSelectionMisses;
            ++m_Stats.InterpolationNoMargin;
            return 0;
        }

        // The zero node absorbs one factor L. Charge the extra factor
        // two just once, then use the analytic radius per nonzero node.
        const auto analyticBits = disk.AnalyticRadiusBits();
        RefOrbitFitBudget fit{disk.Scale + analyticBits,
                              disk.Variation.Log2() + target + 1 - disk.Scale + (analyticBits > 0),
                              target,
                              base,
                              limit,
                              InterpolationOrderLimit(entry.Length),
                              ordinary};
        // In the first observation of an enclosing length, prefer a
        // child fit that leaves all the conditioning bits available.
        // Withholding an otherwise useful jump is speculative. Charge
        // its entire length against interior rows already copied in
        // that prefix, even if a shorter child immediately succeeds.
        // The cumulative charge is shared by all levels. Neither a new
        // level nor overlapping observation windows can spend a row
        // twice (ReturnMapHierarchy.charged_prefix).
        const auto reserve = std::max(uint32_t(GMP_NUMB_BITS), m_Stats.Precision.InterpolationBits);
        const bool prefer = priorInteriors && reserve > ordinary;
        if (prefer && base + reserve < limit) {
            auto clean = fit;
            clean.MinimumPadding = reserve;
            if (const auto used = SelectPool(entry, clean, chosen, source))
                return used;
        }
        if (const auto used = SelectPool(entry, fit, chosen, source)) {
            const auto spent = m_Stats.InterpolationDeferredSteps;
            if (prefer && spent < priorInteriors && entry.Length <= priorInteriors - spent) {
                ++m_Stats.InterpolationDeferred;
                m_Stats.InterpolationDeferredSteps += entry.Length;
                return 0;
            }
            return used;
        }
        // Report the first unmet requirement. Once the remainder
        // looked affordable, it was the full score (including amplified
        // ordinate errors) that failed. Otherwise report which limit
        // stopped the optimistic product. This does not claim that a
        // larger table would necessarily have succeeded.
        ++m_Stats.InterpolationSelectionMisses;
        if (fit.RemainderCovered)
            ++m_Stats.InterpolationWeightLimited;
        else if (fit.LargestPool < fit.MaxOrder)
            ++m_Stats.InterpolationHistoryLimited;
        else if (fit.MaxOrder < MaxNodes)
            ++m_Stats.InterpolationWorkLimited;
        else
            ++m_Stats.InterpolationOrderLimited;
        return 0;
    }

    // The nearest n inputs minimize the estimated analytic remainder for
    // that n. Ignore data error for this optimistic screen. If even that
    // misses the budget, avoid all pair differences and wide quotients.
    // Neither this screen nor the logarithmic scores authorize a jump.
    size_t
    Search(RefOrbitNodeSearch &search,
           size_t firstTier,
           size_t lastTier,
           RefOrbitFitBudget &fit,
           std::array<RefOrbitSelectedNode, MaxNodes> &chosen,
           RefOrbitNodePool &source)
    {
        fit.LargestPool = std::max(fit.LargestPool, search.Count);
        auto optimistic = fit.Initial;
        size_t minimum = 0;
        do {
            if (minimum == std::min(search.Count, lastTier))
                return 0;
            optimistic += search.Pool[minimum++].Distance + 1 - fit.Scale;
        } while (optimistic + fit.Padding(minimum) >= fit.Limit);
        if (minimum > fit.MaxOrder)
            return 0;
        fit.RemainderCovered = true;

        // Keep smaller fits first, including the separated early pool.
        // Double the ceiling only when the previous tier did not produce
        // a proposal. The actual order grows one node at a time and stops
        // at the first affordable estimate. There is only one MPIR trial.
        for (size_t cap = firstTier; cap <= lastTier; cap *= 2) {
            if (std::min(search.Count, fit.MaxOrder) <= cap / 2 && cap > InitialNodes)
                break;
            if (minimum > cap)
                continue;
            const auto poolSize = std::min(search.Count, std::max(cap, InitialPool));
            for (const bool first : {false, true}) {
                if (first && poolSize == search.Count)
                    break;
                std::array<size_t, MaxNodes> pool;
                size_t count = 0;
                for (size_t i = 0; count < poolSize; ++i)
                    if (!first || search.Pool[i].Arrival < poolSize)
                        pool[count++] = i;
                const auto used = Score(search, {pool.data(), count}, cap, fit, chosen, false);
                if (used) {
                    source = first ? RefOrbitNodePool::Early : RefOrbitNodePool::Nearest;
                    return used;
                }
            }
        }
        return 0;
    }

    size_t
    Score(RefOrbitNodeSearch &search,
          std::span<const size_t> pool,
          size_t cap,
          const RefOrbitFitBudget &fit,
          std::array<RefOrbitSelectedNode, MaxNodes> &chosen,
          bool boundPrefixes)
    {
        // Appending a node multiplies each old Lagrange basis by exactly
        // one factor. Cache its log rather than rebuilding every product
        // for every candidate. This keeps scoring cubic in the order.
        std::array<size_t, MaxNodes> order{};
        std::bitset<CandidateHistory> used;
        double remainder = fit.Initial;
        const size_t available = std::min(pool.size(), cap);
        for (size_t n = 0; n < std::min(available, fit.MaxOrder); ++n) {
            if (n)
                MeasureGaps(search, order[n - 1], pool);
            size_t best = NoAnchor;
            double bestWeight = 0;
            double cost = std::numeric_limits<double>::infinity();
            const auto dataLimit =
                boundPrefixes ? fit.Limit - fit.Padding(n + 1) : std::numeric_limits<double>::infinity();
            for (const size_t next : pool) {
                if (used[next])
                    continue;
                const auto &candidate = search.Pool[next];
                auto weight = fit.Target - candidate.Magnitude;
                auto data = fit.Base;
                for (size_t i = 0; i < n; ++i) {
                    const auto &node = search.Pool[order[i]];
                    const auto gap = search.Gaps[order[i]][next];
                    const auto updated = chosen[i].LogWeight + (candidate.Distance - gap);
                    data = std::max(data, updated + std::max(node.Error, fit.Base));
                    weight += node.Distance - gap;
                }
                data = std::max(data, weight + std::max(candidate.Error, fit.Base));
                const auto estimate = std::max(remainder + (candidate.Distance + 1 - fit.Scale), data);
                if (data < dataLimit && estimate < cost) {
                    cost = estimate;
                    best = next;
                    bestWeight = weight;
                }
            }
            if (best == NoAnchor)
                return 0;
            order[n] = best;
            used.set(best);
            const auto &node = search.Pool[best];
            chosen[n] = {node.Source, bestWeight};
            remainder += node.Distance + 1 - fit.Scale;
            for (size_t i = 0; i < n; ++i)
                chosen[i].LogWeight += node.Distance - search.Gaps[order[i]][best];
            if (cost + fit.Padding(n + 1) < fit.Limit)
                return n + 1;
        }
        return 0;
    }

    bool
    Evaluate(const ReturnLength &entry,
             const RefOrbitReturnAnchor &target,
             ReturnMapErrorBound gain,
             uint64_t priorInteriors,
             bool &cancelled)
    {
        const auto &disk = entry.Disk;
        // Charge the new approximation separately from propagated
        // uncertainty. Do not lose hundreds of thousands of future bits
        // merely because this one projected endpoint would round safely.
        // Only a guarded arithmetic target has spare bits for conditioning.
        // Limit this part of the proposal to the two limbs allocated for it.
        // Neither the actual noise floor nor the error carried out is scaled.
        const auto extra = m_Stats.Precision.InterpolationBits;
        const auto budget = ReturnMapErrorBound::ScaleByPowerOfTwo(
            ReturnMapErrorBound::Multiply(m_Noise,
                                          ReturnMapErrorBound::Multiply(gain, disk.Sensitivity)),
            extra);
        if (!budget.IsFinite() || budget.IsZero()) {
            ++m_Stats.InterpolationBudgetMisses;
            return false;
        }

        std::array<RefOrbitSelectedNode, MaxNodes> selected{};
        RefOrbitNodePool source{};
        const auto selectionStart = std::chrono::steady_clock::now();
        const auto count = Select(entry, budget, priorInteriors, selected, source);
        m_Stats.InterpolationSelectionNanoseconds +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                 selectionStart)
                .count();
        if (!count)
            return false;
        std::array<RefOrbitReturnObservation, MaxNodes + 1> data{};
        std::array<std::optional<ScopedMpirComplex>, MaxNodes + 1> values;
        std::array<std::optional<ScopedMpirComplex>, MaxNodes + 1> nodes;
        const auto load = [&](size_t i, size_t from, size_t to) {
            auto &y = values[i].emplace(m_ValueBits);
            auto &x = nodes[i].emplace(m_Full + GMP_NUMB_BITS);
            const auto measured = m_Values.Load(to, y);
            const auto seed = i ? m_Nodes.Load(from, x) : ReturnMapErrorBound{};
            data[i] = {&x, &y, ReturnMapErrorBound::Add(measured, disk.Transport(seed))};
        };
        load(0, 0, entry.Base);
        for (size_t i = 0; i < count; ++i) {
            load(i + 1, selected[i].Source.Input, selected[i].Source.Output);
            if (count <= InitialNodes)
                continue;
            // A term of size 2^a computed with b bits contributes roughly
            // 2^(a-b) absolute error. Divide the budget among the terms
            // and leave two limbs for products and the checked division.
            // Target the unscaled noise budget, so rounding the products
            // does not spend the interpolation allowance needed by future
            // jumps. A bad estimate can reject work, never authorize it.
            ReturnMapArithmetic::Subtract(m_Delta, *data[i + 1].Value, *data.front().Value);
            const auto size = ReturnMapMagnitude(m_Delta).Log2() + selected[i].LogWeight;
            const auto allowance = 2 * GMP_NUMB_BITS + std::bit_width(count);
            const auto width = std::ceil(size - budget.Log2()) + double(allowance) + extra;
            data[i + 1].ProductBits = static_cast<uint32_t>(
                std::min(double(m_Delta.Bits()), std::max(double(allowance), width)));
        }

        ScopedMpirComplex proposed(m_Full + GMP_NUMB_BITS);
        ReturnMapErrorBound added;
        // Most proposals fail before any wide quotients are needed. Keep
        // the MT3 square jobs live until a multi-term evaluation is certain.
        const auto start = std::chrono::steady_clock::now();
        auto *workers = count > 1 && m_Trajectory ? m_Trajectory->BorrowMapWorkers() : nullptr;
        // At or above 8,192 MPIR limbs the measured speedup for the
        // common product survives even very small node sets. Keep the
        // cheap CPU path below that band, where transfers and launches
        // can cost more than the arithmetic. Either path must return
        // exactly the same clipped scalar product (see ReturnMapProducts).
        constexpr uint32_t deviceBits = 8192u * GMP_NUMB_BITS;
        auto *products =
            m_Trajectory && m_Stats.GpuTarget && m_Full >= deviceBits ? &m_Products : nullptr;
        const auto result = InterpolateRefOrbitEndpoint(
            disk, {data.data(), count + 1}, m_Input, proposed, added, {workers, products});
        const auto elapsed = std::chrono::steady_clock::now() - start;
        m_Stats.InterpolationNanoseconds +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        ++m_Stats.InterpolationEvaluations;
        m_Stats.InterpolationDeviceProducts = m_Products.DeviceProducts();
        m_Stats.MaxInterpolationThreads = std::max(m_Stats.MaxInterpolationThreads, result.Threads);
        m_Stats.Parallel |= result.Threads > 1;
        if (result.Cancelled) {
            cancelled = true;
            return false;
        }
        if (!result.Accepted || !ReturnMapErrorBound::Less(added, budget)) {
            ++m_Stats.InterpolationEndpointMisses;
            return false;
        }
        const auto error = ReturnMapErrorBound::Add(added, disk.Transport(target.InputError));
        RefOrbitReturnMapStats check;
        if (!InsideReturnMapDisk(ReturnMapErrorBound::Add(ReturnMapMagnitude(proposed), error)) ||
            !m_Gate.Accept(proposed.Real(), m_Format, error, check) ||
            !m_Gate.Accept(proposed.Imag(), m_Format, error, check)) {
            ++m_Stats.InterpolationEndpointMisses;
            return false;
        }
        m_Stats.MinimumHeadroom = std::min(m_Stats.MinimumHeadroom, check.MinimumHeadroom);
        m_Output.Swap(proposed);
        m_OutputError = error;
        m_Stats.InterpolationEarlySets += source == RefOrbitNodePool::Early;
        m_Stats.InterpolationDeepSets += source == RefOrbitNodePool::Deep;
        m_Stats.MaxInterpolationNodes = std::max(m_Stats.MaxInterpolationNodes, uint32_t(count));
        if (count <= 8)
            ++m_Stats.InterpolationUpTo8;
        else if (count <= 16)
            ++m_Stats.Interpolation9To16;
        else if (count <= 32)
            ++m_Stats.Interpolation17To32;
        else if (count <= 64)
            ++m_Stats.Interpolation33To64;
        else
            ++m_Stats.Interpolation65To128;
        Log::LogLine(__FILE__, __LINE__)
            << "Hierarchical interpolation Z" << target.Index << " -> Z" << target.Index + entry.Length
            << " length=" << entry.Length << " depth=" << entry.Depth
            << " prefix_discount=" << entry.SourceDiscount << " nonzero_nodes=" << count << " pool="
            << (source == RefOrbitNodePool::Deep    ? "deep"
                : source == RefOrbitNodePool::Early ? "early"
                                                    : "nearest")
            << " remaining_bits=" << budget.Log2() - added.Log2();
        return true;
    }

    size_t
    Try(uint64_t index,
        uint64_t remaining,
        const RefOrbitProjectionPrefix &prefix,
        ReturnMapErrorBound gain,
        bool &cancelled)
    {
        if (!m_Anchors.Size() || remaining < MinimumLength)
            return 0;
        const auto last = m_Anchors.Size() - 1;
        const auto target = m_Anchors.Get(last);
        if (target.Index != index)
            return 0;
        uint64_t priorInteriors = 0;
        for (size_t slot = m_Lengths.size(); slot > 0; --slot) {
            const auto &entry = m_Lengths[slot - 1];
            if (!entry || entry->Length > remaining)
                continue;
            // A record return can be the smallest nonzero node of a
            // later extrapolation. Its error can be amplified by every
            // other factor (ReturnMapHierarchy.early_weight). Protect
            // this first observation once, provided there is also room
            // to use it. Extending the preference until a fit succeeds
            // can suppress good shorter jumps for many passages.
            const bool inDisk = entry->Disk.Contains(target.SquareBound);
            if (entry->Depth > 1 && !entry->ObserveUntil && !entry->Pairs.Size() && inDisk &&
                entry->Length <= remaining / 2)
                entry->ObserveUntil = index + entry->Length;
            const auto childCredit = priorInteriors;
            if (index < entry->ObserveUntil)
                priorInteriors = std::max(priorInteriors, entry->PriorInteriors);
            if (!inDisk || !entry->Pairs.Size())
                continue;
            ++m_Stats.InterpolationAttempts;
            if (entry->Length == m_Stats.LongestNestedCandidate)
                ++m_Stats.LongestNestedTrials;
            if (!entry->Checked) {
                const auto start = std::chrono::steady_clock::now();
                entry->Checked = true;
                entry->Usable = Enclose(*entry, prefix, cancelled);
                m_Stats.InterpolationScanNanoseconds +=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
            }
            if (!entry->Usable) {
                ++m_Stats.InterpolationInteriorMisses;
            } else if (Evaluate(*entry, target, gain, childCredit, cancelled)) {
                // Every interior has a positive residual reserve. The next
                // length can rescan its projected words without inventing
                // a single wide observation. Save() still requires actual
                // state at both ends of each observation interval.
                m_PrefixDepth = std::max(m_PrefixDepth, entry->Depth);
                m_PrefixDiscount = std::max(m_PrefixDiscount, entry->CopyDiscount);
                m_Stats.MaxInterpolationDepth = m_PrefixDepth;
                m_Active = entry.get();
                m_Stats.LastInterpolationDepth = entry->Depth;
                m_Stats.PrefixMarginBits = m_PrefixDiscount;
                return entry->Length;
            }
            ++m_Stats.InterpolationRejected;
            if (cancelled)
                break;
        }
        return 0;
    }

    uint32_t m_Full;
    RefOrbitSampleFormat m_Format;
    RefOrbitReturnMapStats &m_Stats;
    RefOrbitHierarchicalTrajectory
        *m_Trajectory; // Borrowed from the generator, outlives the sparse history.
    int m_Digits;
    ReturnMapErrorBound m_Noise;
    uint32_t m_ValueBits;
    ScopedMpirComplex m_Wide, m_Input, m_Output, m_Scratch, m_Delta;
    ReturnMapArithmetic m_Math;
    HpShark::NTT::InterpolationProducts m_Products;
    RefOrbitSampleEnvelope m_Gate;
    ReturnMapErrorBound m_OutputError;
    uint64_t m_PrefixLimit{std::numeric_limits<uint64_t>::max()};
    uint32_t m_PrefixDepth{};
    uint32_t m_PrefixDiscount{};
    ReturnMapScratchRows<RefOrbitReturnAnchor> m_Anchors;
    ReturnMapHistory m_Nodes, m_Values;
    std::unique_ptr<RefOrbitNodeSearch> m_History, m_Deep;
    ReturnLength *m_Active{}; // Borrowed from the immutable length slots below.
    std::array<std::unique_ptr<ReturnLength>, std::numeric_limits<uint64_t>::digits> m_Lengths;
};

RefOrbitSparseReturns::RefOrbitSparseReturns(uint32_t full,
                                             uint32_t storageBits,
                                             RefOrbitSampleFormat format,
                                             RefOrbitReturnMapStats &stats,
                                             RefOrbitHierarchicalTrajectory *trajectory)
    : m_State(std::make_unique<State>(full, storageBits, format, stats, trajectory))
{
}

RefOrbitSparseReturns::~RefOrbitSparseReturns() = default;

ScopedMpirComplex &
RefOrbitSparseReturns::Anchor()
{
    return m_State->m_Wide;
}

void
RefOrbitSparseReturns::CheckMargin(uint64_t index,
                                   const ScopedMpirComplex &center,
                                   ReturnMapErrorBound x,
                                   ReturnMapErrorBound y,
                                   const RefOrbitSampleWords &word)
{
    m_State->Reserve(index, center, x, y, word);
}

void
RefOrbitSparseReturns::Record(uint64_t index,
                              const ScopedMpirComplex &point,
                              ReturnMapErrorBound error,
                              std::optional<int64_t> recordScale)
{
    m_State->Save(index, point, error, recordScale);
}

size_t
RefOrbitSparseReturns::Prepare(uint64_t index,
                               uint64_t remaining,
                               const RefOrbitProjectionPrefix &prefix,
                               ReturnMapErrorBound gain,
                               bool &cancelled)
{
    return m_State->Try(index, remaining, prefix, gain, cancelled);
}

void
RefOrbitSparseReturns::AppendInterior(RefOrbitProjectionPrefix &prefix,
                                      RefOrbitPrecisionHints &hints,
                                      size_t offset)
{
    auto &entry = *m_State->m_Active;
    const auto word = prefix.Get(offset);
    ReturnMapErrorBound z;
    if (!entry.InteriorReady) {
        if (!offset)
            entry.Interior = RefOrbitPrecisionHints::RunSummary();
        z = m_State->Upper(word);
        entry.Interior.Observe(z);
    } else {
        // Only a possible new projection run still needs the magnitude.
        // A component already >= 2^-depth rules it out. Native, non-unit
        // and very small words can always take the ordinary norm path.
        const auto excludes = [](double value, int32_t exponent) {
            return exponent >= -MinimumReturnMapDepth && std::abs(value) >= 1;
        };
        if (!excludes(word.X, word.Ex) && !excludes(word.Y, word.Ey))
            z = m_State->Upper(word);
    }
    prefix.AppendJump(word, z, m_State->m_Stats);
    // No forecast is consumed inside a jump. Fold once immediately
    // before its distinct endpoint. A partial jump publishes every
    // requested word and never installs an incomplete summary.
    if (offset + 2 == entry.Length) {
        entry.InteriorReady = true;
        hints.AppendSummary(entry.Interior);
    }
}

const ScopedMpirComplex &
RefOrbitSparseReturns::Endpoint() const
{
    return m_State->m_Output;
}

ReturnMapErrorBound
RefOrbitSparseReturns::EndpointError() const
{
    return m_State->m_OutputError;
}

size_t
RefOrbitSparseReturns::Bytes() const
{
    size_t bytes = m_State->m_Anchors.Bytes() + m_State->m_Values.Bytes() + m_State->m_Nodes.Bytes();
    if (m_State->m_History)
        bytes += sizeof(RefOrbitNodeSearch);
    if (m_State->m_Deep)
        bytes += sizeof(RefOrbitNodeSearch);
    for (const auto &entry : m_State->m_Lengths)
        if (entry)
            bytes += sizeof(ReturnLength) + entry->Pairs.Bytes();
    return bytes;
}

} // namespace FractalShark
