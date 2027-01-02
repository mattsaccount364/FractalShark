#include "stdafx.h"

#include "AbortMonitor.h"
#include "Environment.h"
#include "FeatureFinder/Detail/FeatureFinderHierarchicalMaps.h"
#include "FeatureFinderPolynomialFit.h"
#include "ScopedMpir.h"
#include "TaskWorkers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <functional>
#include <limits>
#include <vector>

namespace FractalShark {
namespace {

constexpr uint32_t MaxFitLanes = 16;
constexpr uint32_t FitDigitBits = HpShark::FeatureFinderFitDigit::Bits;
static_assert(FeatureFinderDerivativePolynomial::MaxDegree == HpShark::FeatureFinderFitDigit::MaxDegree);

// A complete complex component must fit strictly inside the middle
// half of the signed top digit. The high end is a multiple of the
// device radix, with room for the two partial low guard columns.
bool
FeatureFitGrid(ReturnMapErrorBound upper, uint32_t bits, HpShark::RefOrbitFitGrid &out)
{
    out = {};
    if (upper.IsZero())
        return true;
    if (!upper.IsFinite() || bits < 2 * FitDigitBits || !std::in_range<int32_t>(upper.BinaryExponent()))
        return false;
    constexpr int64_t digit = FitDigitBits;
    const auto top = upper.BinaryExponent() + 3;
    const auto high = (top > 0 ? top + digit - 1 : top) / digit;
    const auto count = int(bits / digit);
    out = {static_cast<int32_t>(high - count), count};
    return count <= HpShark::FeatureFinderFitDigit::WideDigits;
}

ReturnMapErrorBound
FeatureFitUnit(HpShark::RefOrbitFitGrid grid)
{
    return grid.Count ? ReturnMapErrorBound::PowerOfTwo(int64_t(grid.Low) * FitDigitBits)
                      : ReturnMapErrorBound{};
}

// Signed magnitude slicing, without converting the MPIR operand to a
// floating-point projection. At most two adjacent limbs overlap a digit.
template <int32_t HpShark::FeatureFinderFitDigit::*Field>
void
PackFeatureFit(mpf_srcptr x, HpShark::RefOrbitFitGrid grid, HpShark::FeatureFinderFitDigit *digits)
{
    static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
    constexpr auto mask = HpShark::FeatureFinderFitDigit::Radix - 1;
    const auto n = std::abs(x->_mp_size);
    const int64_t start = int64_t(grid.Low) * FitDigitBits;
    if (!n || int64_t(x->_mp_exp) < start / 64 - 1) {
        for (int j = 0; j < grid.Count; ++j)
            digits[j].*Field = 0;
        return;
    }
    auto offset = start - (int64_t(x->_mp_exp) - n) * 64;
    for (int j = 0; j < grid.Count; ++j, offset += FitDigitBits) {
        const int64_t limb = offset >> 6;
        const auto bit = static_cast<unsigned>(offset & 63);
        uint64_t value = limb >= 0 && limb < n ? x->_mp_d[limb] >> bit : 0;
        if (bit > 64 - FitDigitBits && limb >= -1 && limb + 1 < n)
            value |= x->_mp_d[limb + 1] << (64 - bit);
        const int32_t digit = int32_t(value & mask);
        digits[j].*Field = x->_mp_size < 0 ? -digit : digit;
    }
}

// Normalize the redundant signed digits from low to high, filling MPIR
// limbs once. Shifting the entire partial integer for every digit would
// be quadratic in the number of digits. The centered top digit guarantees
// |value| < B^count, so a negative value has final carry -1. In that case
// normalize the negated digits for MPIR's sign-and-magnitude encoding.
// The integer and its final binary scaling both fit exactly on this grid.
template <int32_t HpShark::FeatureFinderFitDigit::*Field>
void
UnpackFeatureFit(mpf_ptr x, HpShark::RefOrbitFitGrid grid, const HpShark::FeatureFinderFitDigit *digits)
{
    static_assert(GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0);
    if (grid.Count * FitDigitBits > mpf_get_prec(x))
        throw FractalSharkSeriousException("Derivative coefficient exceeds its MPIR grid");
    int limbs = 0;
    const auto normalize = [&](int sign) {
        constexpr int32_t mask = HpShark::FeatureFinderFitDigit::Radix - 1;
        int32_t carry = 0;
        mp_limb_t partial = 0;
        unsigned used = 0;
        limbs = 0;
        for (int j = 0; j < grid.Count; ++j) {
            // A signed arithmetic shift is floor division by the radix.
            // Both the digit and the carry together are below four radices.
            const int32_t column = sign * (digits[j].*Field) + carry;
            const auto word = static_cast<mp_limb_t>(column & mask);
            carry = column >> FitDigitBits;
            partial |= word << used;
            used += FitDigitBits;
            if (used >= GMP_NUMB_BITS) {
                x->_mp_d[limbs++] = partial;
                used -= GMP_NUMB_BITS;
                partial = word >> (FitDigitBits - used);
            }
        }
        if (used)
            x->_mp_d[limbs++] = partial;
        return carry;
    };
    const auto carry = normalize(1);
    if (carry && (carry != -1 || normalize(-1)))
        throw FractalSharkSeriousException("Uncentered derivative coefficient");
    while (limbs && !x->_mp_d[limbs - 1])
        --limbs;
    x->_mp_size = carry ? -limbs : limbs;
    x->_mp_exp = limbs;
    const auto shift = int64_t(grid.Low) * FitDigitBits;
    if (shift > 0)
        mpf_mul_2exp(x, x, static_cast<mp_bitcnt_t>(shift));
    else if (shift < 0)
        mpf_div_2exp(x, x, static_cast<mp_bitcnt_t>(-shift));
}

size_t
DiskBytes(uint32_t bits)
{
    constexpr size_t overhead = 2; // MPIR carry and guard limbs per scalar
    return sizeof(FeatureFinderComplexDisk) +
           2 * sizeof(mp_limb_t) * (RoundToMpirLimbBits(bits) / GMP_NUMB_BITS + overhead);
}

bool
StopFeatureFinderFit(uint64_t index)
{
    return (index & 63) == 0 && AbortMonitor::GetStopCalculatingGlobal();
}

} // namespace

bool
FeatureFinderFitWorkspace::UseDevice(uint64_t length,
                                     size_t degree,
                                     uint32_t bits,
                                     bool entranceOnly) const
{
    const uint32_t cap = entranceOnly && degree <= HpShark::FeatureFinderFitDigit::WideDegree
                             ? HpShark::FeatureFinderFitDigit::WideBits
                             : HpShark::FeatureFinderFitDigit::MaxBits;
    if (bits > cap || bits < 2 * FitDigitBits)
        return false;
    if (Policy != Execution::Automatic)
        return Policy == Execution::CudaPieces;

    // Price the transfer and the fixed launch independently of the
    // recurrence engine. Work grows as digit pairs per active term.
    const auto powers = entranceOnly ? degree : degree * (degree + 3) / 2;
    const auto digits = bits / FitDigitBits;
    constexpr size_t deviceWork = 12'000'000;
    constexpr size_t minimumRows = 768;
    return length >= minimumRows && (degree > 2 || length > 1024) &&
           length > deviceWork / (powers * digits * digits);
}

bool
FeatureFinderFitWorkspace::CanExtend(uint64_t firstBoundary, size_t degree, bool entranceOnly) const
{
    // Extending past an unsaved inner prefix would silently omit one
    // of the requested outputs. The first *new* boundary is a hard stop.
    return Coefficients && FittedLength > 1 && FittedLength < firstBoundary &&
           Coefficients->Degree() >= degree && Coefficients->EntranceOnly() == entranceOnly;
}

void
FeatureFinderFitWorkspace::Clear()
{
    Coefficients.reset();
    FittedLength = 0;
    // Invalidate offsets and coefficient checkpoints together. The
    // solve owns these temporary mappings, so a new trajectory can
    // overwrite them without creating a new set of temporary files.
    History.Clear();
    Window.Clear();
    HistoryBits = 0;
    AnchorIndices.Clear();
    Anchors.Clear();
    CutIndices.Clear();
    Cuts.Clear();
    Grids.Clear();
    Digits.Clear();
}

void
FeatureFinderFitWorkspace::Record(uint64_t index, const FeatureFinderComplexDisk &sample)
{
    // Consecutive tiny returns can end many batches early. Keep at
    // most one wide value per 128 samples, even in that case.
    constexpr uint64_t minimumGap = 128;
    const auto last = AnchorIndices.Size() ? AnchorIndices.Get(AnchorIndices.Size() - 1) : 0;
    if (index <= last || index - last < minimumGap || !InsideReturnMapDisk(sample.Upper()))
        return;
    Anchors.Append(sample.Center, sample.Error, ReturnMapMagnitude(sample.Center));
    AnchorIndices.Append(index);
}

size_t
FeatureFinderFitWorkspace::Bytes() const
{
    return History.Bytes() + Window.Bytes() + AnchorIndices.Bytes() + Anchors.Bytes() +
           CutIndices.Bytes() + Cuts.Bytes() + Grids.Size() + Digits.Size() +
           (Coefficients ? Coefficients->Bytes() : 0);
}

class FeatureFinderDerivativePolynomial::State {
public:
    State(uint32_t bits, uint32_t trainingBits, Variables variables)
        : Bits(bits), TrainingBits(trainingBits), EntranceOnly(variables == Variables::Entrance),
          Math(bits), Parameter(TrainingBits), Z(TrainingBits), Next(TrainingBits), Factor(TrainingBits),
          One(TrainingBits), Term(TrainingBits), Sum(TrainingBits), Accumulator(bits), Row(bits),
          ProductJet(bits)
    {
        if (!TrainingBits || TrainingBits > Bits)
            throw FractalSharkSeriousException("Invalid Newton coefficient precision");
        One.Set(1);
    }

    // k is total degree, i is the power of the squared entrance.
    FeatureFinderComplexDisk &
    Coefficient(size_t k, size_t i)
    {
        return *Terms[k * (k + 1) / 2 + i];
    }

    // A degree-k response is attenuated by the kth power of the
    // normalized input. Budget a fraction of the useful width per power
    // based on the first omitted term. Wide fits stop at degree five.
    // Entrance-only planning already discounts the leading power.
    // Keep the same schedule for every length and requested degree, so
    // a spare diagonal cannot alter an existing coefficient. This is a
    // cost proposal only. JetMath charges clipping and rounding, and
    // the actual disks still have to pass the endpoint and step checks.
    uint32_t
    CoefficientBits(size_t k) const
    {
        constexpr uint32_t guard = 2 * GMP_NUMB_BITS;
        const auto useful = TrainingBits - std::min(TrainingBits, guard);
        // On short MPIR operands the extra clipping and error bookkeeping
        // can dominate. Require at least a guard's worth of savings per
        // power before switching away from the common grid.
        constexpr size_t wideDegree = 5;
        if (useful / (wideDegree + 1) < guard)
            return TrainingBits;
        const auto powers = k - (EntranceOnly ? 1 : 0);
        const auto saved = static_cast<uint32_t>(powers * useful / (std::max(k, wideDegree) + 1));
        return std::min(TrainingBits, RoundToMpirLimbBits(TrainingBits - saved));
    }

    using Triangle =
        std::array<std::unique_ptr<FeatureFinderComplexDisk>, (MaxDegree + 1) * (MaxDegree + 2) / 2>;

    // A snapshot owns its MPIR words. Scratch accumulators, including
    // the scalar recurrence Z, never escape the advancing trainer.
    std::unique_ptr<FeatureFinderDerivativePolynomial>
    Snapshot(size_t degree)
    {
        auto fit = std::make_unique<FeatureFinderDerivativePolynomial>(
            Bits, TrainingBits, EntranceOnly ? Variables::Entrance : Variables::EntranceAndParameter);
        auto &target = *fit->m_State;
        for (size_t k = 1; k <= degree; ++k) {
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &term = target.Terms[k * (k + 1) / 2 + i];
                term = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                term->Center.SetWorkingBits(CoefficientBits(k));
                term->Assign(Coefficient(k, i));
            }
        }
        target.Degree = degree;
        return fit;
    }

    static size_t
    Index(size_t degree, size_t i)
    {
        return degree * (degree + 1) / 2 + i;
    }

    void
    Initialize(size_t degree, bool critical)
    {
        Degree = 0;
        for (size_t k = 1; k <= degree; ++k) {
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &term = Terms[Index(k, i)];
                if (!term)
                    term = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                term->Center.SetWorkingBits(CoefficientBits(k));
                term->Set(k == 1 && (critical || i == 1) ? 1 : 0);
            }
        }
    }

    // Track the 1-norm of every homogeneous diagonal, not one loose
    // integer exponent per recurrence. The product of two diagonal norms
    // bounds the sum over *all* monomial pairs on their output diagonal.
    // This makes the host planning cost quadratic in the degree even for
    // the full bivariate triangle. CUDA pays for clipping and low columns.
    // MPIR pays for local rounding. Both inherit the same error transport.
    // A slot exported to the evaluator gets its entire diagonal's radius,
    // but the next row charges the collective bound only once.
    struct DiagonalBounds {
        std::array<ReturnMapErrorBound, MaxDegree + 1> Mass{}, Error{};
    };

    template <class Charge>
    bool
    AdvanceBounds(size_t degree,
                  DiagonalBounds &bounds,
                  ReturnMapErrorBound h,
                  ReturnMapErrorBound baseError,
                  ReturnMapErrorBound clip,
                  Charge charge) const
    {
        const auto factor = ReturnMapErrorBound::Twice(h);
        const auto wide = ReturnMapErrorBound::Twice(ReturnMapErrorBound::Add(h, baseError));
        const auto delta = ReturnMapErrorBound::Twice(clip);
        for (size_t k = degree; k > 0; --k) {
            auto mass = ReturnMapErrorBound::Multiply(factor, bounds.Mass[k]);
            auto error = ReturnMapErrorBound::Add(ReturnMapErrorBound::Multiply(wide, bounds.Error[k]),
                                                  ReturnMapErrorBound::Multiply(delta, bounds.Mass[k]));
            if (!EntranceOnly && k == 1)
                mass = ReturnMapErrorBound::Add(mass, ReturnMapErrorBound::PowerOfTwo(0));
            for (size_t a = 1; a < k; ++a) {
                const auto b = k - a;
                mass = ReturnMapErrorBound::Add(
                    mass, ReturnMapErrorBound::Multiply(bounds.Mass[a], bounds.Mass[b]));
                const auto twice = ReturnMapErrorBound::Twice(bounds.Mass[a]);
                const auto cross = ReturnMapErrorBound::Multiply(
                    ReturnMapErrorBound::Add(twice, bounds.Error[a]), bounds.Error[b]);
                error = ReturnMapErrorBound::Add(error, cross);
            }
            if (!charge(k, mass, error))
                return false;
        }
        return true;
    }

    // The only readers of a degree-k coefficient in the old row
    // have degree >= k. Descend to update in place. A symmetric pair
    // is evaluated once but contributes twice to its coefficient.
    bool
    Advance(size_t degree, DiagonalBounds &bounds, uint64_t &products)
    {
        // MPIR rounds on the destination grid even for unequal input
        // widths. In units of 2^-bits, at most 256 pay for a complex
        // product (including the doubling of Z), and each accumulation
        // adds at most 8 times the sum of input magnitudes. There are
        // <= 20 summands per slot and <= 8 slots on any diagonal.
        // Round 8 * (256 + 20 * 8) up to 2^12. See the MPIR derivation
        // in NewtonHierarchicalHostFit. No coefficient disk is used until
        // this charge and the inherited terms have both been paid.
        static_assert(MaxDegree <= 7);
        constexpr int64_t diagonalGuardBits = 12;
        const auto charge = [&](size_t k, ReturnMapErrorBound mass, ReturnMapErrorBound error) {
            const auto local = ReturnMapErrorBound::ScaleByPowerOfTwo(
                mass, diagonalGuardBits - int64_t(CoefficientBits(k)));
            bounds.Mass[k] = ReturnMapErrorBound::Add(mass, local);
            bounds.Error[k] = ReturnMapErrorBound::Add(error, local);
            return bounds.Mass[k].IsFinite() && bounds.Error[k].IsFinite();
        };
        if (!AdvanceBounds(degree, bounds, ReturnMapMagnitude(Z.Center), Z.Error, Z.Error, charge))
            return false;

        // Use the same centers as individually charged Gauss products.
        // No scalar rounding information needs to be extracted from MPIR.
        const auto add =
            [](ScopedMpirComplex &out, const ScopedMpirComplex &x, const ScopedMpirComplex &y) {
                mpf_add(out.Real(), x.Real(), y.Real());
                mpf_add(out.Imag(), x.Imag(), y.Imag());
            };
        add(Factor.Center, Z.Center, Z.Center);
        for (size_t k = degree; k > 0; --k) {
            Sum.Center.SetWorkingBits(CoefficientBits(k));
            Term.Center.SetWorkingBits(CoefficientBits(k));
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &out = Coefficient(k, i);
                Math.MultiplyPolynomialCenter(Sum.Center, Factor.Center, out.Center);
                ++products;
                for (size_t a = 1; 2 * a <= k; ++a) {
                    const auto b = k - a;
                    const auto lo = i > b ? i - b : 0;
                    const auto hi = std::min(a, a == b ? i / 2 : i);
                    for (size_t h = lo; h <= hi; ++h) {
                        Math.MultiplyPolynomialCenter(
                            Term.Center, Coefficient(a, h).Center, Coefficient(b, i - h).Center);
                        ++products;
                        add(out.Center, Sum.Center, Term.Center);
                        if (a != b || 2 * h != i)
                            add(Sum.Center, out.Center, Term.Center);
                        else
                            Sum.Center.Swap(out.Center);
                    }
                }
                if (k == 1 && i == 0)
                    add(out.Center, Sum.Center, One.Center);
                else
                    out.Center.Swap(Sum.Center);
                out.Error = bounds.Error[k];
            }
        }
        return true;
    }

    static bool
    ValidRequest(uint64_t length, size_t required, bool reserveNext, std::span<Prefix> prefixes)
    {
        if (!length || !required || required > MaxDegree || (reserveNext && required == MaxDegree))
            return false;
        uint64_t previous = 1;
        for (const auto &prefix : prefixes) {
            if (prefix.Length <= previous || prefix.Length >= length || prefix.Fit)
                return false;
            previous = prefix.Length;
        }
        return true;
    }

    // Streaming MPIR control. No history, extra rounding from composition
    // or team startup is needed for a short fit or an explicit ST solve.
    bool
    TrainSerial(const FeatureFinderComplexDisk &base,
                uint64_t length,
                size_t degree,
                std::span<Prefix> prefixes,
                FeatureFinderHierarchicalStats &stats)
    {
        Initialize(degree, true);
        DiagonalBounds bounds;
        bounds.Mass[1] = ReturnMapErrorBound::PowerOfTwo(EntranceOnly ? 0 : 1);
        Parameter.Assign(base);
        Z.Assign(Parameter);
        stats.MaxFitThreads = std::max(stats.MaxFitThreads, 1u);
        for (uint64_t j = 1; j < length; ++j) {
            if (StopFeatureFinderFit(j) || !InsideReturnMapDisk(Z.Upper()) ||
                !Advance(degree, bounds, stats.TrainingProducts))
                return false;
            Math.Multiply(Next, Z, Z);
            FeatureFinderDerivativeMath::Add(Z, Next, Parameter);
            ++stats.TrainingProducts;
            ++stats.ScalarRows;
            ++stats.TrainingSteps;
            if (!prefixes.empty() && prefixes.front().Length == j + 1) {
                prefixes.front().Fit = Snapshot(degree);
                prefixes = prefixes.subspan(1);
            }
        }
        ++stats.CpuFitPieces;
        stats.MaxDegree = std::max(stats.MaxDegree, static_cast<uint32_t>(degree));
        Degree = degree;
        return true;
    }

    // First anchor strictly after an absolute (one-based) orbit index.
    static size_t
    AfterRow(const ReturnMapScratchRows<uint64_t> &indices, uint64_t step)
    {
        size_t lo = 0, hi = indices.Size();
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (indices.Get(mid) <= step)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    // Normal observations split a launch into more jobs than workers.
    // Jumps can leave several gaps shorter than a launch but long enough
    // to serialize most of each window. Compare each gap to a worker's
    // share instead. With two whole shares the dense pass can at least
    // halve that chain. Sparse preparation itself needs independent gaps
    // to run concurrently, so never pay for a single isolated chain.
    // Both passes execute the same recurrence and store the full disk.
    static void
    PlanWindowCuts(FeatureFinderFitWorkspace &workspace, uint64_t start, uint64_t length, uint32_t cap)
    {
        const auto &anchors = workspace.AnchorIndices;
        const auto first = AfterRow(anchors, start), last = AfterRow(anchors, length);
        const auto end = [&](size_t i) { return i == last ? length : anchors.Get(i) - 1; };
        const auto begin = [&](size_t i) { return i == first ? start : anchors.Get(i - 1); };
        const auto stride = cap / MaxFitLanes;
        const auto minimumGap = 2 * stride;
        size_t gaps = 0;
        for (auto i = first; i <= last && gaps < 2; ++i)
            gaps += end(i) - begin(i) >= minimumGap;
        if (gaps < 2)
            return;
        for (auto i = first; i <= last; ++i) {
            auto index = begin(i);
            if (i != first)
                workspace.CutIndices.Append(index);
            if (end(i) - index >= minimumGap) {
                while (end(i) - index >= stride) {
                    index += stride;
                    workspace.CutIndices.Append(index);
                }
            }
        }
    }

    // Split a new suffix at already observed orbit states. These states
    // approximate the exact orbit at this parameter. They need not be
    // bitwise continuations of the lower-precision replay. Each interval
    // starts with its own coordinate radius including the copy error.
    // Both passes use identical arithmetic. The sparse pass visits just
    // enough rows to publish the selected cuts. The dense pass fills the
    // current window, loading any such cuts without a second rounding.
    template <bool prepareCuts>
    bool
    ReconstructSuffix(FeatureFinderFitWorkspace &workspace,
                      ReturnMapHistory &history,
                      uint64_t offset,
                      uint64_t length,
                      Platform::TaskWorkers &workers,
                      FeatureFinderHierarchicalStats &stats,
                      const std::function<void()> &submit)
    {
        const auto started = std::chrono::steady_clock::now();
        const auto start = offset + history.Size();
        const bool fromCuts = !prepareCuts && workspace.Cuts.Size();
        const auto &indices = fromCuts ? workspace.CutIndices : workspace.AnchorIndices;
        const auto first = AfterRow(indices, start), last = AfterRow(indices, length);
        auto &output = prepareCuts ? workspace.Cuts : history;
        output.ReserveBatch(prepareCuts ? workspace.CutIndices.Size() : length - start, TrainingBits);
        std::atomic<size_t> cursor{};
        std::atomic<uint64_t> products{}, anchors{};
        std::atomic<bool> invalid{};
        // Job zero extends the previous tape. Job i+1 owns the row at
        // anchor first+i and stops immediately before the next anchor.
        // No worker can read a row still being written by another.
        const auto jobs = last - first + 1;
        std::atomic<size_t> finished{};
        std::chrono::steady_clock::duration elapsed{};
        Distribute(workers, jobs, stats, submit, [&] {
            FeatureFinderDerivativeMath math(TrainingBits);
            FeatureFinderComplexDisk z(TrainingBits), next(TrainingBits), sample(Bits);
            // Squaring at an exact zero can repeatedly double the negative
            // exponent of a tiny input radius. Widen a nonzero bound long
            // before exponent arithmetic would fail. Never turn it into zero.
            const auto floor =
                ReturnMapErrorBound::PowerOfTwo(-2 * int64_t(TrainingBits) - GMP_NUMB_BITS);
            for (;;) {
                const auto job = cursor.fetch_add(1, std::memory_order_relaxed);
                if (job >= jobs || invalid.load(std::memory_order_relaxed))
                    return;
                auto end = job == jobs - 1 ? length : indices.Get(first + job) - 1;
                uint64_t index = job ? indices.Get(first + job - 1) : start;
                size_t destination = index - offset - 1;
                if constexpr (prepareCuts) {
                    // Every observed anchor belongs to the cut index.
                    // A short interval copies just that first disk.
                    destination = AfterRow(workspace.CutIndices, index - 1);
                    const auto limit = AfterRow(workspace.CutIndices, end);
                    end = limit > destination ? workspace.CutIndices.Get(limit - 1) : index;
                }
                if (job) {
                    const auto id = first + job - 1;
                    if (fromCuts)
                        z.Error = workspace.Cuts.Load(id, z.Center);
                    else {
                        sample.Error = workspace.Anchors.Load(id, sample.Center);
                        z.Assign(sample);
                    }
                    output.StoreReserved(destination++, z.Center, z.Error);
                    if constexpr (!prepareCuts)
                        anchors.fetch_add(1, std::memory_order_relaxed);
                } else {
                    z.Error = history.Load(start - offset - 1, z.Center);
                    if constexpr (!prepareCuts)
                        ++destination;
                }
                const auto begin = index;
                for (; index < end; ++index) {
                    if (StopFeatureFinderFit(index - begin) || !InsideReturnMapDisk(z.Upper())) {
                        invalid.store(true, std::memory_order_relaxed);
                        break;
                    }
                    math.Multiply(next, z, z);
                    FeatureFinderDerivativeMath::Add(z, next, Parameter);
                    if (!z.Error.IsZero() && ReturnMapErrorBound::Less(z.Error, floor))
                        z.Error = floor;
                    if constexpr (prepareCuts) {
                        if (index + 1 != workspace.CutIndices.Get(destination))
                            continue;
                    }
                    output.StoreReserved(destination++, z.Center, z.Error);
                }
                products.fetch_add(index - begin, std::memory_order_relaxed);
                // Only the last job writes elapsed. The owner reads it after
                // joining all lanes, excluding a possible wait for the GPU.
                if (finished.fetch_add(1, std::memory_order_relaxed) + 1 == jobs)
                    elapsed = std::chrono::steady_clock::now() - started;
            }
        });
        stats.ScalarNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        stats.TrainingProducts += products.load();
        stats.ScalarRows += products.load();
        stats.FitAnchors += anchors.load();
        if (invalid || AbortMonitor::GetStopCalculatingGlobal()) {
            // Some reserved rows may be unwritten. No later job can
            // observe either that partial tape or its previous coefficients.
            workspace.History.Clear();
            workspace.Window.Clear();
            workspace.Cuts.Clear();
            workspace.CutIndices.Clear();
            workspace.HistoryBits = 0;
            workspace.Coefficients.reset();
            workspace.FittedLength = 0;
            return false;
        }
        return true;
    }

    // Only a scalar H_j is needed to form any of the coefficient rows.
    // Use full training precision, never the projected observation heads.
    // Cache the endpoint as well so that extending a tape is O(extension).
    bool
    PrepareScalar(const FeatureFinderComplexDisk &base,
                  uint64_t length,
                  FeatureFinderFitWorkspace &workspace,
                  Platform::TaskWorkers &workers,
                  FeatureFinderHierarchicalStats &stats)
    {
        const auto started = std::chrono::steady_clock::now();
        Parameter.Assign(base);
        // Row zero is the actual rounded parameter used by every piece.
        // Check the disk as well as its grid. Even an equal center can
        // arrive with a larger input uncertainty after a rebase.
        if (workspace.History.Size() && workspace.HistoryBits == TrainingBits) {
            const auto stored = workspace.History.Load(0, Z.Center);
            if (mpf_cmp(Z.Center.Real(), Parameter.Center.Real()) ||
                mpf_cmp(Z.Center.Imag(), Parameter.Center.Imag()) ||
                ReturnMapErrorBound::Less(stored, Parameter.Error) ||
                ReturnMapErrorBound::Less(Parameter.Error, stored))
                workspace.Clear();
        }
        if (!workspace.History.Size() || workspace.HistoryBits != TrainingBits) {
            workspace.Coefficients.reset();
            workspace.FittedLength = 0;
            workspace.HistoryBits = TrainingBits;
            workspace.History.Clear();
            workspace.Window.Clear();
            workspace.History.Append(
                Parameter.Center, Parameter.Error, ReturnMapMagnitude(Parameter.Center));
        }
        auto &history = workspace.History;
        stats.SharedScalarRows += std::min<uint64_t>(history.Size(), length) - 1;
        if (workspace.AnchorIndices.Size() && length > history.Size())
            return ReconstructSuffix<false>(workspace, history, 0, length, workers, stats, {});
        Z.Error = history.Load(history.Size() - 1, Z.Center);
        while (history.Size() < length) {
            if (StopFeatureFinderFit(history.Size()) || !InsideReturnMapDisk(Z.Upper()))
                return false;
            Math.Multiply(Next, Z, Z);
            FeatureFinderDerivativeMath::Add(Z, Next, Parameter);
            history.Append(Z.Center, Z.Error, ReturnMapMagnitude(Z.Center));
            ++stats.TrainingProducts;
            ++stats.ScalarRows;
        }
        stats.ScalarNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started)
                                       .count();
        return true;
    }

    // Carry H_(start+1) across the batch boundary without rounding.
    // For an extension of a previously short fit the endpoint is still
    // in the cached prefix. No already released row is read by a worker.
    void
    BeginWindow(FeatureFinderFitWorkspace &workspace, uint64_t start)
    {
        auto &window = workspace.Window;
        Z.Error = start && window.Size() ? window.Load(window.Size() - 1, Z.Center)
                                         : workspace.History.Load(start, Z.Center);
        window.Clear();
        window.Append(Z.Center, Z.Error, ReturnMapMagnitude(Z.Center));
    }

    bool
    PrepareWindow(FeatureFinderFitWorkspace &workspace,
                  uint64_t start,
                  uint32_t count,
                  Platform::TaskWorkers &workers,
                  FeatureFinderHierarchicalStats &stats,
                  const std::function<void()> &submit)
    {
        BeginWindow(workspace, start);
        auto &window = workspace.Window;
        return ReconstructSuffix<false>(
            workspace, window, start, start + count + 1, workers, stats, submit);
    }

    // Compose R(L(t,b), b) once, with total-degree truncation after
    // each multiplication. Both inputs have zero constant. A dropped
    // term can never feed a retained degree in a subsequent piece.
    // Horner's intermediate at entrance power i needs degrees <= d-i.
    bool
    Compose(State &right, size_t degree, FeatureFinderHierarchicalStats &stats)
    {
        Sum.Center.SetWorkingBits(TrainingBits);
        Term.Center.SetWorkingBits(TrainingBits);
        for (size_t step = 0; step <= degree; ++step) {
            const size_t power = degree - step;
            for (size_t k = 0; k <= step; ++k) {
                for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                    auto &destination = Staged[Index(k, i)];
                    if (!destination)
                        destination = std::make_unique<FeatureFinderComplexDisk>(TrainingBits);
                    auto &out = *destination;
                    out.Center.SetWorkingBits(TrainingBits);
                    if (!i && power + k)
                        out.Assign(right.Coefficient(power + k, power));
                    else
                        out.Set(0);
                    for (size_t a = 1; a <= k; ++a) {
                        const auto lo = i > k - a ? i - (k - a) : 0;
                        for (size_t h = lo; h <= std::min(a, i); ++h) {
                            const auto &prior = *Partial[Index(k - a, i - h)];
                            Math.Multiply(Term, Coefficient(a, h), prior);
                            ++stats.JoinProducts;
                            FeatureFinderDerivativeMath::Add(Sum, out, Term);
                            Sum.Swap(out);
                        }
                    }
                    if (!out.Error.IsFinite())
                        return false;
                }
            }
            Staged.swap(Partial);
        }
        Terms.swap(Partial);
        return true;
    }

    bool
    PlanDiagonal(DiagonalBounds &bounds,
                 size_t k,
                 ReturnMapErrorBound mass,
                 ReturnMapErrorBound error,
                 uint32_t bits,
                 HpShark::RefOrbitFitGrid &grid) const
    {
        if (!FeatureFitGrid(mass, bits, grid))
            return false;
        // At most three grid units per real component per monomial.
        // Round the complex charge up to eight, and round the number
        // of monomials up to a power of two.
        const auto charge = ReturnMapErrorBound::ScaleByPowerOfTwo(
            FeatureFitUnit(grid), 3 + (EntranceOnly ? 0 : std::bit_width(k)));
        bounds.Mass[k] = ReturnMapErrorBound::Add(mass, charge);
        bounds.Error[k] = ReturnMapErrorBound::Add(error, charge);
        return bounds.Error[k].IsFinite();
    }

    bool
    PlanRow(const FeatureFinderComplexDisk &sample,
            size_t degree,
            DiagonalBounds &bounds,
            HpShark::RefOrbitFitGrid *grids,
            HpShark::FeatureFinderFitDigit *digits) const
    {
        const auto h = ReturnMapMagnitude(sample.Center);
        if (!FeatureFitGrid(h, TrainingBits, grids[0]))
            return false;
        PackFeatureFit<&HpShark::FeatureFinderFitDigit::Real>(sample.Center.Real(), grids[0], digits);
        PackFeatureFit<&HpShark::FeatureFinderFitDigit::Imag>(sample.Center.Imag(), grids[0], digits);
        const auto clip =
            ReturnMapErrorBound::Add(sample.Error, ReturnMapErrorBound::Twice(FeatureFitUnit(grids[0])));
        return AdvanceBounds(degree,
                             bounds,
                             h,
                             sample.Error,
                             clip,
                             [&](size_t k, ReturnMapErrorBound mass, ReturnMapErrorBound error) {
                                 return PlanDiagonal(
                                     bounds, k, mass, error, CoefficientBits(k), grids[k]);
                             });
    }

    void
    ReadDevice(size_t degree,
               const DiagonalBounds &bounds,
               const HpShark::RefOrbitFitGrid *grids,
               const HpShark::FeatureFinderFitDigit *digits,
               int stride)
    {
        for (size_t k = 1; k <= degree; ++k)
            for (size_t i = EntranceOnly ? k : 0; i <= k; ++i) {
                auto &value = Coefficient(k, i);
                // Initialize narrows the grid for individual training rows.
                // Horner results use the full allocated working width,
                // including the higher diagonals. Unpack either exactly.
                value.Center.SetWorkingBits(TrainingBits);
                UnpackFeatureFit<&HpShark::FeatureFinderFitDigit::Real>(
                    value.Center.Real(), grids[k], digits);
                UnpackFeatureFit<&HpShark::FeatureFinderFitDigit::Imag>(
                    value.Center.Imag(), grids[k], digits);
                value.Error = bounds.Error[k];
                digits += stride;
            }
    }

    struct Piece {
        HpShark::RefOrbitFitPiece Rows;
        std::unique_ptr<State> Model;
        DiagonalBounds Bounds;
        uint64_t Products{}, Completed{};
        bool Ready{};
    };

    struct DeviceInterval {
        uint32_t First, Last, Grid;
        DiagonalBounds Bounds;
    };

    struct DeviceReduction {
        std::vector<HpShark::FeatureFinderFitJoin> Joins;
        std::vector<HpShark::RefOrbitFitPiece> Rounds;
        std::vector<DeviceInterval> Roots;
    };

    // In a Horner stage of R(L(t,b),b), all slots on diagonal k
    // come from one term of R and the ordered products L_a P_(k-a).
    // Use a complete diagonal's mass for each selected coefficient of
    // R. The zero-power term is read directly, without requantization.
    bool
    PlanCompose(size_t degree,
                const DiagonalBounds &left,
                const DiagonalBounds &right,
                HpShark::RefOrbitFitGrid *grids,
                DiagonalBounds &partial) const
    {
        for (size_t step = 1; step <= degree; ++step) {
            const auto power = degree - step;
            partial.Mass[0] = right.Mass[power + 1];
            partial.Error[0] = right.Error[power + 1];
            // Descend so every product reads the preceding Horner row.
            for (size_t k = step; k > 0; --k) {
                auto mass = EntranceOnly ? ReturnMapErrorBound{} : right.Mass[power + k];
                auto error = EntranceOnly ? ReturnMapErrorBound{} : right.Error[power + k];
                for (size_t a = 1; a <= k; ++a) {
                    const size_t b = k - a;
                    const auto upper = ReturnMapErrorBound::Add(left.Mass[a], left.Error[a]);
                    mass = ReturnMapErrorBound::Add(
                        mass, ReturnMapErrorBound::Multiply(left.Mass[a], partial.Mass[b]));
                    const auto inherited = ReturnMapErrorBound::Add(
                        ReturnMapErrorBound::Multiply(upper, partial.Error[b]),
                        ReturnMapErrorBound::Multiply(left.Error[a], partial.Mass[b]));
                    error = ReturnMapErrorBound::Add(error, inherited);
                }
                if (!PlanDiagonal(partial, k, mass, error, TrainingBits, grids[k]))
                    return false;
            }
            grids += degree + 1;
        }
        return true;
    }

    // A mixed diagonal shares one grid across its t and b powers.
    // In a long tree the bound for a parameter derivative can then
    // dominate every entrance coefficient. Price the tentative error
    // on the actual bidisk (radius 2^domain) before merging another
    // level. The CPU instead composes individual coefficient disks.
    // This is only a scheduling test. Acceptance uses the final jet.
    bool
    UsefulMerge(size_t degree, const DiagonalBounds &bounds, int64_t domain) const
    {
        ReturnMapErrorBound charge{};
        for (auto k = degree; k > 0; --k) {
            const auto diagonal =
                ReturnMapErrorBound::ScaleByPowerOfTwo(bounds.Error[k], std::bit_width(k));
            charge = ReturnMapErrorBound::ScaleByPowerOfTwo(ReturnMapErrorBound::Add(charge, diagonal),
                                                            domain);
        }
        // Reserve half the training precision locally. Individual high
        // degrees deliberately use fewer bits, so requiring most of the
        // leading width here can reject even the first useful pairing.
        const auto reserve = int64_t(TrainingBits) / 2;
        return ReturnMapErrorBound::Less(charge, ReturnMapErrorBound::PowerOfTwo(-reserve));
    }

    bool
    PlanReduction(uint64_t start,
                  size_t degree,
                  const std::vector<Piece> &parts,
                  std::span<const Prefix> prefixes,
                  HpShark::RefOrbitFitGrid *grids,
                  DeviceReduction &plan,
                  int64_t domain,
                  bool forceCuda) const
    {
        // Leave the narrow top of the tree to the CPU. There is little
        // GPU parallelism once a level has only a few independent pairs.
        constexpr size_t hostLimit = 8;
        const auto limit = forceCuda ? size_t(1) : hostLimit;
        if (parts.size() <= limit)
            return false;
        auto &roots = plan.Roots;
        roots.reserve(parts.size());
        for (uint32_t i = 0; i < parts.size(); ++i) {
            const auto &rows = parts[i].Rows;
            roots.push_back({i, i, rows.First + rows.Count - 1, parts[i].Bounds});
        }
        uint32_t nextGrid = roots.back().Grid + 1;
        // Stage a complete round before publishing any of it. Discarding
        // an expensive round leaves every earlier root readable unchanged.
        std::vector<DeviceInterval> next;
        next.reserve(parts.size());
        while (roots.size() > limit) {
            next.clear();
            const auto begin = uint32_t(plan.Joins.size());
            for (size_t i = 0; i < roots.size();) {
                const auto &left = roots[i++];
                const auto &part = parts[left.Last].Rows;
                const auto end = start + part.First + part.Count + 1;
                // Do not absorb an interval on the far side of a requested
                // prefix. The owner must see each such endpoint in order.
                if (i == roots.size() || std::ranges::any_of(prefixes, [end](const auto &prefix) {
                        return prefix.Length == end;
                    })) {
                    next.push_back(left);
                    continue;
                }
                const auto &right = roots[i++];
                auto &result = next.emplace_back();
                result.First = left.First;
                result.Last = right.Last;
                plan.Joins.push_back({left.First, right.First, left.Grid, right.Grid, nextGrid});
                if (!PlanCompose(degree,
                                 left.Bounds,
                                 right.Bounds,
                                 grids + nextGrid * (degree + 1),
                                 result.Bounds) ||
                    (!forceCuda && !EntranceOnly && !UsefulMerge(degree, result.Bounds, domain))) {
                    plan.Joins.resize(begin);
                    return !plan.Rounds.empty();
                }
                nextGrid += uint32_t(degree);
                result.Grid = nextGrid - 1;
            }
            if (plan.Joins.size() == begin)
                break;
            plan.Rounds.push_back({begin, uint32_t(plan.Joins.size() - begin)});
            roots.swap(next);
        }
        return !plan.Rounds.empty();
    }

    // The team only borrows its inputs. A join is also an exception
    // boundary, so no partial triangle can be observed by the caller.
    template <class Work>
    static void
    Distribute(Platform::TaskWorkers &workers,
               size_t jobs,
               FeatureFinderHierarchicalStats &stats,
               const std::function<void()> &submit,
               Work &&work)
    {
        const auto lanes = static_cast<uint32_t>(std::max<size_t>(
            1, std::min<size_t>({jobs, MaxFitLanes, Platform::LogicalProcessorCount()})));
        stats.MaxFitThreads = std::max(stats.MaxFitThreads, lanes);
        // With a CUDA batch in flight the owning thread keeps its CUDA
        // context and all arithmetic lanes run on the existing worker team.
        const auto borrowed = submit ? lanes : lanes - 1;
        if (!borrowed) {
            work();
            return;
        }
        // Feature Finder uses MPIR's ordinary heap hooks. Some coefficients
        // allocated by a worker are consumed and destroyed by the owner
        // after the join. Keep that ownership portable across threads and
        // avoid clearing a reference-orbit scratch arena on every dispatch.
        Platform::TaskWorkers::Batch batch(workers, borrowed, [&](size_t) { work(); }, nullptr);
        if (submit)
            submit();
        else
            work();
        batch.Wait();
    }

    // A join is associative in exact arithmetic, but changing the
    // parenthesization also changes the rounded disks. Use fixed contiguous
    // groups in orbit order regardless of completion order or thread count.
    // A requested prefix must be at the *end* of its group.
    bool
    ReducePieces(uint64_t first,
                 size_t degree,
                 std::vector<Piece> &parts,
                 std::span<Prefix> prefixes,
                 Platform::TaskWorkers &workers,
                 FeatureFinderHierarchicalStats &stats)
    {
        // A block of g pieces costs g-1 serial joins in a lane, then
        // roughly n/g-1 joins on the owner. Balance both parts even
        // for a short final batch and keep small reductions local.
        constexpr size_t serialLimit = 8;
        if (parts.size() <= serialLimit)
            return true;
        size_t groupSize = 1;
        while (groupSize * groupSize < parts.size())
            ++groupSize;
        struct Group {
            size_t Begin, End;
            uint64_t Products;
            bool Ready;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < parts.size();) {
            const size_t begin = i;
            do {
                const auto &rows = parts[i++].Rows;
                if (!prefixes.empty() &&
                    first + rows.First + rows.Count + 1 == prefixes.front().Length) {
                    prefixes = prefixes.subspan(1);
                    break;
                }
            } while (i < parts.size() && i - begin < groupSize);
            groups.push_back({begin, i, 0, false});
        }
        std::atomic<size_t> cursor{};
        Distribute(workers, groups.size(), stats, {}, [&] {
            // The lane borrows the first triangle of its disjoint group.
            // Keep its Horner scratch between groups and return the composed
            // disks by swapping ownership, with no MPIR copies or rounding.
            // A failed join invalidates the entire unpublished batch.
            State accumulator(TrainingBits,
                              TrainingBits,
                              EntranceOnly ? Variables::Entrance : Variables::EntranceAndParameter);
            for (;;) {
                const size_t job = cursor.fetch_add(1, std::memory_order_relaxed);
                if (job >= groups.size() || AbortMonitor::GetStopCalculatingGlobal())
                    return;
                auto &group = groups[job];
                if (group.End - group.Begin > 1) {
                    auto &left = *parts[group.Begin].Model;
                    FeatureFinderHierarchicalStats local{};
                    accumulator.Terms.swap(left.Terms);
                    for (size_t i = group.Begin + 1; i < group.End; ++i)
                        if (!accumulator.Compose(*parts[i].Model, degree, local))
                            return;
                    accumulator.Terms.swap(left.Terms);
                    group.Products = local.JoinProducts;
                }
                group.Ready = true;
            }
        });
        size_t count = 0;
        for (const auto &group : groups) {
            if (!group.Ready)
                return false;
            stats.JoinProducts += group.Products;
            auto &head = parts[group.Begin];
            const auto &last = parts[group.End - 1].Rows;
            head.Rows.Count = last.First + last.Count - head.Rows.First;
            if (count != group.Begin)
                parts[count] = std::move(head);
            ++count;
        }
        parts.resize(count);
        return true;
    }

    // Compute contiguous pieces with one atomic handoff per piece, never
    // one per row. Each lane publishes its model or grid range on join.
    // A failed or cancelled lane leaves its piece unready.
    bool
    FitBatch(FeatureFinderFitWorkspace &workspace,
             uint64_t start,
             bool stream,
             uint32_t nextCount,
             size_t degree,
             std::vector<Piece> &parts,
             bool device,
             bool forceCuda,
             std::span<const Prefix> prefixes,
             Platform::TaskWorkers &workers,
             FeatureFinderHierarchicalStats &stats)
    {
        const auto rows = parts.back().Rows.First + parts.back().Rows.Count;
        const int stride = int(TrainingBits / FitDigitBits);
        // Both arrays have a bounded batch size. Use the same aligned byte
        // mappings as the reference fitter, without new vector specializations.
        // The previous copy, kernel and all host jobs have finished.
        // Reset only the logical extents. Every row gets a new grid
        // and every live digit is packed before the next upload.
        workspace.Grids.Clear();
        workspace.Digits.Clear();
        const auto &history = stream ? workspace.Window : workspace.History;
        const size_t gridCount = rows * (degree + 1);
        // Each join consumes one root, so even a complete tree needs
        // at most n-1 extra sets of Horner stages.
        const size_t capacity = gridCount + (parts.size() - 1) * degree * (degree + 1);
        const size_t digitCount = size_t(rows) * stride;
        auto *grids = device
                          ? ::new (workspace.Grids.Extend(capacity * sizeof(HpShark::RefOrbitFitGrid)))
                                HpShark::RefOrbitFitGrid[capacity]{}
                          : nullptr;
        auto *digits =
            device ? ::new (workspace.Digits.Extend(digitCount * sizeof(HpShark::FeatureFinderFitDigit)))
                         HpShark::FeatureFinderFitDigit[digitCount]
                   : nullptr;
        const auto makeModel = [&](bool critical) {
            auto model = std::make_unique<State>(
                TrainingBits,
                TrainingBits,
                EntranceOnly ? Variables::Entrance : Variables::EntranceAndParameter);
            model->Initialize(degree, critical);
            return model;
        };
        std::atomic<size_t> cursor{};
        const auto train = [&] {
            // For device work the planner needs only one base disk per
            // lane. A full triangle per leaf would be allocated, cleared
            // and destroyed without ever seeing a coefficient when the
            // CUDA reduction combines those leaves in place.
            FeatureFinderComplexDisk sample(TrainingBits);
            for (;;) {
                const auto index = cursor.fetch_add(1, std::memory_order_relaxed);
                if (index >= parts.size())
                    return;
                auto &piece = parts[index];
                const auto first = piece.Rows.First;
                const bool critical = start + first == 0;
                if (!device)
                    piece.Model = makeModel(critical);
                auto &base = device ? sample : piece.Model->Z;
                piece.Bounds.Mass[1] =
                    ReturnMapErrorBound::PowerOfTwo(!EntranceOnly && critical ? 1 : 0);
                for (size_t j = first; j < first + piece.Rows.Count; ++j) {
                    if (StopFeatureFinderFit(j - first))
                        return;
                    base.Error = history.Load(stream ? j : start + j, base.Center);
                    if (device) {
                        if (!PlanRow(base,
                                     degree,
                                     piece.Bounds,
                                     grids + j * (degree + 1),
                                     digits + j * stride))
                            return;
                    } else if (!piece.Model->Advance(degree, piece.Bounds, piece.Products))
                        return;
                    ++piece.Completed;
                }
                piece.Ready = true;
            }
        };
        Distribute(workers, parts.size(), stats, {}, train);
        bool ready = true;
        for (const auto &piece : parts) {
            ready &= piece.Ready;
            if (!device) {
                stats.TrainingSteps += piece.Completed;
                stats.TrainingProducts += piece.Products;
                stats.CpuFitPieces += piece.Ready;
            }
        }
        if (!ready || AbortMonitor::GetStopCalculatingGlobal())
            return false;
        if (!device)
            return true;
        std::vector<HpShark::RefOrbitFitPiece> intervals;
        for (const auto &piece : parts)
            intervals.push_back(piece.Rows);
        const auto slots = (EntranceOnly ? degree : degree * (degree + 3) / 2) * stride;
        std::vector<HpShark::FeatureFinderFitDigit> output(parts.size() * slots);
        DeviceReduction plan;
        if (!PlanReduction(start, degree, parts, prefixes, grids, plan, workspace.Domain, forceCuda))
            plan = {};
        const size_t allGrids = gridCount + plan.Joins.size() * degree * (degree + 1);
        bool merged{};
        const auto submit = [&] {
            merged = HpShark::FitFeatureFinderPolynomials(stride,
                                                          int(degree),
                                                          EntranceOnly,
                                                          start == 0,
                                                          intervals,
                                                          {grids, allGrids},
                                                          {digits, digitCount},
                                                          plan.Joins,
                                                          plan.Rounds,
                                                          output);
        };
        // Training workers have joined. CUDA reads only the packed digit
        // and grid buffers, so the CPU can recycle the MPIR window now.
        // Both operations finish before any composition or repacking.
        if (!nextCount)
            submit();
        else if (!PrepareWindow(workspace, start + rows, nextCount, workers, stats, submit))
            return false;
        stats.DeviceFitPieces += parts.size();
        stats.DeviceFitRows += rows;
        stats.TrainingSteps += rows;
        if (merged) {
            stats.DeviceFitJoins += plan.Joins.size();
            stats.DeviceFitRounds += plan.Rounds.size();
        }
        // Surviving intervals stay ordered. Each output is in its leftmost
        // slot. A device without a cooperative launch returns all leaves.
        const size_t count = merged ? plan.Roots.size() : parts.size();
        for (size_t n = 0; n < count; ++n) {
            const auto index = merged ? size_t(plan.Roots[n].First) : n;
            auto &piece = parts[index];
            if (merged) {
                const auto &last = parts[plan.Roots[n].Last].Rows;
                piece.Rows.Count = last.First + last.Count - piece.Rows.First;
            }
            const auto j = merged ? plan.Roots[n].Grid : piece.Rows.First + piece.Rows.Count - 1;
            const auto &bounds = merged ? plan.Roots[n].Bounds : piece.Bounds;
            // ReadDevice replaces every live coefficient and its radius.
            // Only the roots returned by this launch need CPU models.
            piece.Model = makeModel(false);
            piece.Model->ReadDevice(
                degree, bounds, grids + j * (degree + 1), output.data() + index * slots, stride);
            if (index != n)
                parts[n] = std::move(piece);
        }
        parts.resize(count);
        return !AbortMonitor::GetStopCalculatingGlobal();
    }

    bool
    TrainPieces(const FeatureFinderComplexDisk &base,
                uint64_t length,
                size_t degree,
                std::span<Prefix> prefixes,
                Platform::TaskWorkers &workers,
                FeatureFinderFitWorkspace &workspace,
                FeatureFinderHierarchicalStats &stats)
    {
        const bool forceCuda = workspace.Policy == FeatureFinderFitWorkspace::Execution::CudaPieces;
        const bool device = workspace.UseDevice(length, degree, TrainingBits, EntranceOnly);
        if (forceCuda && !device)
            return false;
        // Bound launch latency and scratch independently of orbit size.
        // A batch has at most 256 pieces plus the sparse prefix boundaries.
        // Target many independent warps on wide coefficients and roughly
        // one piece per host core for inexpensive CPU-only triangles.
        constexpr uint32_t maxBatchRows = 65'536;
        constexpr uint32_t maxPieces = 256;
        constexpr uint32_t hostPieces = 32;
        // A mixed model's merge multiplies two triangles. Keep the
        // number of merges down as the number of diagonals grows.
        constexpr uint32_t basePieceRows = 64;
        const auto minPieceRows =
            basePieceRows * (EntranceOnly || forceCuda || degree <= 5 ? 1u : uint32_t(degree - 4));
        const uint32_t budget = device ? maxPieces : hostPieces;
        const uint32_t cap = device && TrainingBits >= 4096 ? maxBatchRows / 4 : maxBatchRows;
        // Only wide entrance fits exceed the mixed grid. They cannot
        // translate to another parameter. Bound their resident tape by
        // a single launch, retaining the endpoint for exact extensions.
        const bool stream =
            device && TrainingBits > HpShark::FeatureFinderFitDigit::MaxBits && length - 1 > cap;
        workspace.Cuts.Clear();
        workspace.CutIndices.Clear();
        if (!PrepareScalar(base, stream ? 1 : length, workspace, workers, stats))
            return false;
        // Preparing the tape first also verifies the parameter, its
        // radius and grid. Composition starts with the saved critical
        // polynomial. Every new piece is then a *noncritical* suffix,
        // so it must not inject the initial parameter impulse again.
        // Low degrees form a closed triangle under substitution because
        // there is no constant term. Keep the saved disks, including
        // their rounding errors. The tape and model own disjoint words.
        uint64_t first = 0;
        if (workspace.CanExtend(
                prefixes.empty() ? length : prefixes.front().Length, degree, EntranceOnly)) {
            first = workspace.FittedLength - 1;
            auto &saved = *workspace.Coefficients->m_State;
            Initialize(degree, false);
            for (size_t k = 1; k <= degree; ++k)
                for (size_t i = EntranceOnly ? k : 0; i <= k; ++i)
                    Coefficient(k, i).Assign(saved.Coefficient(k, i));
        }
        const auto sharedRows = first;
        if (stream) {
            // Retire the old checkpoint before recycling its endpoint.
            // Publish a replacement only when the last join succeeds.
            workspace.Coefficients.reset();
            workspace.FittedLength = 0;
            stats.SharedScalarRows += first;
            PlanWindowCuts(workspace, first + 1, length, cap);
            if (workspace.CutIndices.Size()) {
                // Seed both passes at the exact right edge of the published
                // prefix. Without an extension it is the parameter H_1.
                BeginWindow(workspace, first);
                auto &window = workspace.Window;
                if (!ReconstructSuffix<true>(workspace, window, first, length, workers, stats, {}))
                    return false;
            }
            const auto count = static_cast<uint32_t>(std::min<uint64_t>(cap, length - 1 - first));
            if (!PrepareWindow(workspace, first, count, workers, stats, {}))
                return false;
        }
        for (; first < length - 1;) {
            const auto count = static_cast<uint32_t>(std::min<uint64_t>(cap, length - 1 - first));
            const auto chunk = std::max(minPieceRows, (count + budget - 1) / budget);
            std::vector<Piece> parts;
            auto pending = prefixes;
            for (uint32_t pos = 0; pos < count;) {
                auto end = std::min(count, pos + chunk);
                if (!pending.empty() && pending.front().Length <= first + end + 1) {
                    end = static_cast<uint32_t>(pending.front().Length - 1 - first);
                    pending = pending.subspan(1);
                }
                auto &part = parts.emplace_back();
                part.Rows = {pos, end - pos};
                pos = end;
            }
            const auto nextCount =
                stream ? static_cast<uint32_t>(std::min<uint64_t>(cap, length - 1 - first - count)) : 0u;
            if (!FitBatch(workspace,
                          first,
                          stream,
                          nextCount,
                          degree,
                          parts,
                          device,
                          forceCuda,
                          prefixes,
                          workers,
                          stats))
                return false;
            const auto joinStart = std::chrono::steady_clock::now();
            if (!ReducePieces(first, degree, parts, prefixes, workers, stats))
                return false;
            for (auto &part : parts) {
                if (!first && !part.Rows.First)
                    Terms.swap(part.Model->Terms);
                else if (!Compose(*part.Model, degree, stats))
                    return false;
                const auto index = first + part.Rows.First + part.Rows.Count + 1;
                if (!prefixes.empty() && index == prefixes.front().Length) {
                    prefixes.front().Fit = Snapshot(degree);
                    prefixes = prefixes.subspan(1);
                }
            }
            stats.JoinNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - joinStart)
                                         .count();
            first += count;
        }
        // Publish only after all suffix pieces join successfully. A
        // cancelled or rejected fit cannot supply a partial checkpoint.
        stats.SharedCoefficientRows += sharedRows;
        workspace.Coefficients = Snapshot(degree);
        if (!stream)
            workspace.Window.Clear();
        workspace.FittedLength = length;
        stats.MaxDegree = std::max(stats.MaxDegree, static_cast<uint32_t>(degree));
        Degree = degree;
        return true;
    }

    bool
    Train(const FeatureFinderComplexDisk &base,
          uint64_t length,
          size_t required,
          bool reserveNext,
          std::span<Prefix> prefixes,
          Platform::TaskWorkers *workers,
          FeatureFinderFitWorkspace &workspace,
          FeatureFinderHierarchicalStats &stats)
    {
        Degree = 0;
        if (!ValidRequest(length, required, reserveNext, prefixes) ||
            AbortMonitor::GetStopCalculatingGlobal())
            return false;
        const size_t degree = required + reserveNext;
        const bool forceCuda = workspace.Policy == FeatureFinderFitWorkspace::Execution::CudaPieces;
        // For a short, narrow fit avoid the mapping, composition and team.
        // A spare diagonal is optional. A failed speculative attempt must
        // not poison a valid lower-degree model or a later retry.
        const bool large = length > 512 && (degree > 2 || length > 1024);
        if (workers &&
            (forceCuda || (large && workspace.Policy != FeatureFinderFitWorkspace::Execution::Serial))) {
            if (TrainPieces(base, length, degree, prefixes, *workers, workspace, stats))
                return true;
            if (forceCuda || AbortMonitor::GetStopCalculatingGlobal())
                return false;
            ++stats.FitFallbacks;
            for (auto &p : prefixes)
                p.Fit.reset();
        }
        if (TrainSerial(base, length, degree, prefixes, stats))
            return true;
        if (!reserveNext || AbortMonitor::GetStopCalculatingGlobal())
            return false;
        for (auto &p : prefixes)
            p.Fit.reset();
        return TrainSerial(base, length, required, prefixes, stats);
    }

    void
    Evaluate(const FeatureFinderJet &base,
             const FeatureFinderJet &t,
             const FeatureFinderJet &b,
             size_t degree,
             FeatureFinderJet &out,
             FeatureFinderHierarchicalStats &stats)
    {
        if (!degree || degree > Degree)
            throw FractalSharkSeriousException("Invalid Newton polynomial evaluation degree");
        if (EntranceOnly) {
            // Evaluate just the pure powers of the squared entrance. The
            // old wide jet already includes every pure parameter term at
            // the unchanged parameter. The caller bounds all mixed terms.
            if (!b.Z.Upper().IsZero())
                throw FractalSharkSeriousException("Cannot shift an entrance-only Newton fit");
            Accumulator.Zero();
            for (size_t k = degree; k > 0; --k) {
                FeatureFinderDerivativeMath::Add(Row.Z, Accumulator.Z, Coefficient(k, k));
                Row.D.Assign(Accumulator.D);
                Row.Q.Assign(Accumulator.Q);
                Math.Multiply(Accumulator, Row, t);
                ++stats.TableTerms;
            }
            FeatureFinderDerivativeMath::Add(out, base, Accumulator);
            return;
        }
        const auto &constant = base.Z;
        // Horner in b for a fixed power of t, then Horner in t. No division
        // by either input, including at the exact critical point.
        Accumulator.Zero();
        for (size_t k = degree + 1; k > 0; --k) {
            const size_t i = k - 1;
            Row.Zero();
            for (size_t h = degree - i + 1; h > 0; --h) {
                const size_t total = i + h - 1;
                Math.Multiply(ProductJet, Row, b);
                FeatureFinderDerivativeMath::Add(
                    Row.Z, ProductJet.Z, total ? Coefficient(total, i) : constant);
                Row.D.Assign(ProductJet.D);
                Row.Q.Assign(ProductJet.Q);
                ++stats.TableTerms;
            }
            Math.Multiply(ProductJet, Accumulator, t);
            FeatureFinderDerivativeMath::Add(Accumulator, ProductJet, Row);
        }
        out.Assign(Accumulator);
    }

    uint32_t Bits, TrainingBits;
    const bool EntranceOnly;
    size_t Degree{};
    FeatureFinderDerivativeMath Math;
    FeatureFinderComplexDisk Parameter, Z, Next, Factor, One, Term, Sum;
    FeatureFinderJet Accumulator, Row, ProductJet;
    Triangle Terms, Partial, Staged;
};

FeatureFinderDerivativePolynomial::FeatureFinderDerivativePolynomial(uint32_t bits,
                                                                     uint32_t trainingBits,
                                                                     Variables variables)
    : m_State(std::make_unique<State>(bits, trainingBits, variables))
{
}
FeatureFinderDerivativePolynomial::~FeatureFinderDerivativePolynomial() = default;
bool
FeatureFinderDerivativePolynomial::Train(const FeatureFinderComplexDisk &base,
                                         uint64_t length,
                                         size_t degree,
                                         bool reserveNext,
                                         std::span<Prefix> prefixes,
                                         Platform::TaskWorkers *workers,
                                         FeatureFinderHierarchicalStats &stats)
{
    FeatureFinderFitWorkspace workspace;
    if (workers)
        workspace.Policy = FeatureFinderFitWorkspace::Execution::CpuPieces;
    return m_State->Train(base, length, degree, reserveNext, prefixes, workers, workspace, stats);
}

bool
FeatureFinderDerivativePolynomial::TrainPieces(const FeatureFinderComplexDisk &base,
                                               uint64_t length,
                                               size_t degree,
                                               bool reserveNext,
                                               std::span<Prefix> prefixes,
                                               Platform::TaskWorkers &workers,
                                               FeatureFinderFitWorkspace &workspace,
                                               FeatureFinderHierarchicalStats &stats)
{
    return m_State->Train(base, length, degree, reserveNext, prefixes, &workers, workspace, stats);
}
void
FeatureFinderDerivativePolynomial::Evaluate(const FeatureFinderJet &base,
                                            const FeatureFinderJet &t,
                                            const FeatureFinderJet &b,
                                            size_t degree,
                                            FeatureFinderJet &out,
                                            FeatureFinderHierarchicalStats &stats)
{
    m_State->Evaluate(base, t, b, degree, out, stats);
}
uint32_t
FeatureFinderDerivativePolynomial::TrainingBits() const
{
    return m_State->TrainingBits;
}
size_t
FeatureFinderDerivativePolynomial::Degree() const
{
    return m_State->Degree;
}
bool
FeatureFinderDerivativePolynomial::EntranceOnly() const
{
    return m_State->EntranceOnly;
}
size_t
FeatureFinderDerivativePolynomial::Bytes() const
{
    const auto degree = m_State->Degree;
    const auto terms = m_State->EntranceOnly ? degree : degree * (degree + 3) / 2;
    const auto scratch = m_State->Partial[0] ? 2 * (terms + 1) : 0;
    return sizeof(State) + (terms + scratch + 7) * DiskBytes(m_State->TrainingBits) +
           19 * DiskBytes(m_State->Bits);
}

} // namespace FractalShark
