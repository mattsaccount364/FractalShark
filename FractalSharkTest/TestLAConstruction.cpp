#include "../FractalSharkGpuLib/LAv3Step.h"
#include "Fractal.h"
#include "LAReference.h"
#include "LAv3Construction.h"
#include "PerturbationResults.h"
#include "QuadraticStudy.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <future>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace FractalShark::Tests {

TEST(RenderDetailsDimensions)
{
    Fractal fractal(320, 200, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    for (uint32_t aa : {1u, 4u}) {
        fractal.ResetDimensions(320, 200, aa);
        std::string summary, clipboard;
        fractal.GetRenderDetails(summary, clipboard);
        ASSERT_TRUE(summary.contains("Dimensions: 320 x 200\r\n"));
        ASSERT_TRUE(summary.contains(aa == 1 ? "Pixel sample dimensions: 320 x 200\r\n"
                                             : "Pixel sample dimensions: 1280 x 800\r\n"));
        ASSERT_TRUE(clipboard.starts_with(summary));
    }
}

namespace {

// One active lane per record. A stage runs once, so the accepted prefix
// determines the round of the (optional) final failure. Combining maxima
// independently would lose failures that occur on different rounds.
struct StageTrace {
    uint32_t m_Accepted{};
    bool m_Failed{};
    bool m_Prepared{};
    uint32_t m_RejectedSlot{};
};

// Bound diagnostic scalar work, never change the LA fuel. An unfinished
// prefix contributes a certified interval, never an inferred escape count.
constexpr uint32_t TailLimit = 1'000'000;

// A suffix or a periodic AT state may only be reused for the very same
// machine inputs. Ordinary equality loses zero signs and HDR normalization.
template <class Complex>
bool
SameState(const Complex &a, const Complex &b)
{
    const auto same = []<class T>(T x, T y) {
        if constexpr (std::is_floating_point_v<T>) {
            using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
            return std::isfinite(x) && std::bit_cast<Bits>(x) == std::bit_cast<Bits>(y);
        } else {
            using Bits = std::conditional_t<sizeof(x.getMantissa()) == 4, uint32_t, uint64_t>;
            return x.getExp() == y.getExp() && std::isfinite(x.getMantissa()) &&
                   std::bit_cast<Bits>(x.getMantissa()) == std::bit_cast<Bits>(y.getMantissa());
        }
    };
    return same(a.getRe(), b.getRe()) && same(a.getIm(), b.getIm());
}

// Raw words and signed binary exponents are separate so the checker can
// distinguish both signed zero and equivalent noncanonical HDR encodings.
template <class T>
void
WriteWord(std::ostream &out, T value)
{
    if constexpr (std::is_floating_point_v<T>) {
        using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
        out << ' ' << std::bit_cast<Bits>(value) << " 0";
    } else {
        using Bits = std::conditional_t<sizeof(value.getMantissa()) == 4, uint32_t, uint64_t>;
        out << ' ' << std::bit_cast<Bits>(value.getMantissa()) << ' ' << value.getExp();
    }
}

template <class Complex>
void
WritePoint(std::ostream &out, const Complex &z)
{
    WriteWord(out, z.getRe());
    WriteWord(out, z.getIm());
}

struct PixelTrace {
    bool m_Open{};

    std::vector<StageTrace> m_Stages;
    uint32_t m_AtReturns{};
    uint32_t m_Handoff{};
    uint32_t m_Count{};
    uint32_t m_Attempts{};
    uint32_t m_Cursor{};
    std::vector<uint32_t> m_Resets;
    uint32_t m_AtIterations{};
    uint32_t m_FirstDifference{}, m_OldSpan{}, m_NewSpan{};
    uint32_t m_LaResets{};
    // The training pass records the most amplifying accepted coefficient
    // per pixel. No holdout state participates in table construction.
    double m_MaxGain{};
    uint32_t m_GainRow{};

    template <class Complex>
    void
    LaOutput(const Complex &, const Complex &, bool reset)
    {
        m_LaResets += reset;
    }

    template <class Complex>
    void
    AtReturn(uint32_t, uint32_t, const Complex &)
    {
        ++m_AtReturns;
    }
};

struct WarpTrace {
    uint64_t m_Stages{}, m_Gates{}, m_Prepares{}, m_Deliveries{}, m_Fallbacks{};
    uint64_t m_At{}, m_Passes{}, m_Workspaces{}, m_Attempts{}, m_Rebases{};
    uint64_t m_Open{}, m_Unpaired{}, m_Upper{}, m_PairedGain{}, m_PairedLoss{};
    uint64_t m_Handoff{}, m_Changed{}, m_CapChanged{}, m_MaxDifference{};

    void
    AddWarp(std::span<const PixelTrace> lanes, std::span<const PixelTrace> baseline, uint32_t cap)
    {
        std::set<uint32_t> resetRounds;
        uint32_t at = 0, passes = 0, upper = 0, gain = 0, loss = 0;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const auto &lane = lanes[i];
            at = std::max(at, lane.m_AtReturns);
            passes = std::max(passes, lane.m_Attempts);
            m_Attempts += lane.m_Attempts;
            m_Handoff += lane.m_Handoff;
            m_Rebases += lane.m_Resets.size();
            resetRounds.insert(lane.m_Resets.begin(), lane.m_Resets.end());
            upper = std::max(upper, lane.m_Open ? cap - lane.m_Handoff : lane.m_Attempts);
            const auto previous = baseline[i].m_Handoff;
            gain = std::max(gain, lane.m_Handoff - std::min(lane.m_Handoff, previous));
            loss = std::max(loss, previous - std::min(lane.m_Handoff, previous));
            m_Open += lane.m_Open;
            if (lane.m_Open || baseline[i].m_Open) {
                ++m_Unpaired;
                continue;
            }
            const auto a = lane.m_Count, b = baseline[i].m_Count;
            m_Changed += a != b;
            m_CapChanged += (a == cap) != (b == cap);
            m_MaxDifference = std::max<uint64_t>(m_MaxDifference, std::max(a, b) - std::min(a, b));
        }
        m_Upper += upper;
        m_PairedGain += gain;
        m_PairedLoss += loss;
        m_At += at;
        m_Passes += passes;
        m_Workspaces += (passes > 0) + resetRounds.size();
        size_t depthCount = 0;
        for (const auto &lane : lanes)
            depthCount = std::max(depthCount, lane.m_Stages.size());
        for (size_t depth = 0; depth < depthCount; ++depth) {
            uint32_t gates = 0, prepares = 0, deliveries = 0;
            std::set<uint32_t> failed;
            for (const auto &lane : lanes) {
                if (depth >= lane.m_Stages.size())
                    continue;
                const auto &s = lane.m_Stages[depth];
                gates = std::max(gates, s.m_Accepted + s.m_Failed);
                prepares = std::max(prepares, s.m_Accepted + s.m_Prepared);
                deliveries = std::max(deliveries, s.m_Accepted);
                if (s.m_Failed)
                    failed.insert(s.m_Accepted);
            }
            ++m_Stages;
            m_Gates += gates;
            m_Prepares += prepares;
            m_Deliveries += deliveries;
            m_Fallbacks += failed.size();
        }
    }
};

// Redirect only table storage and the optional AT initializer. Gate, Prepare,
// Evaluate, fallback, rebase and one-way descent all run in the production code.
template <class Sample, class Mantissa> struct Probe {
    using Table = LAReference<uint32_t, Sample, Mantissa, PerturbExtras::Disable>;
    using Entry = LAConstructionEntry<uint32_t, Sample, Mantissa, PerturbExtras::Disable>;
    using Complex = typename Entry::HDRFloatComplex;
    using Transform = ATInfo<uint32_t, Sample, Mantissa>;
    Table &m_Table;
    Table &m_Initial;
    const Transform *m_Override;
    PixelTrace &m_Trace;
    uint32_t m_LaLimit{UINT32_MAX};
    bool m_LearnGain{};
    const FractalShark::QuadraticStudy::Terms<Complex> *m_Terms{};
    FractalShark::QuadraticStudy::Method m_Method{};
    const FractalShark::QuadraticStudy::Terms<Complex> *m_Origin{};
    uint32_t m_OriginIndex{};

    bool
    IsValid() const
    {
        return true;
    }
    uint32_t
    GetLAStageCount() const
    {
        return static_cast<uint32_t>(m_Table.GetLAStages().GetSize());
    }
    uint32_t
    getLAIndex(uint32_t s)
    {
        return m_Table.getLAIndex(s);
    }
    uint32_t
    getMacroItCount(uint32_t s)
    {
        return m_Table.getMacroItCount(s);
    }
    bool
    IsLAStageInvalid(uint32_t s, Complex dc)
    {
        m_Trace.m_Stages.emplace_back();
        return m_Table.IsLAStageInvalid(s, dc);
    }
    void
    InitializePixel(uint32_t cap, Complex dc, uint32_t &count, Complex &delta, PixelTrace &observer)
    {
        if (m_Origin && m_Override && m_Override->isValid(dc)) {
            // Recompute both the scale and the guard after changing the
            // coefficient. Keep the original offset gate as an outer limit.
            auto row = m_Table.GetLAs()[m_OriginIndex];
            auto endpoint = m_Table.GetLAs()[m_OriginIndex + 1];
            row.ZCoeff = m_Origin->Scale(row.ZCoeff, dc);
            row.ZCoeff.Reduce();
            if (!row.isZCoeffZero()) {
                endpoint.Ref = endpoint.getRef() + m_Origin->W * dc * dc;
                Transform adjusted{};
                row.CreateAT(adjusted, endpoint, false, m_Override->ThresholdC);
                adjusted.StepLength = row.LAi.StepLength;
                adjusted.InitializePixel(true, cap, dc, Complex{}, count, delta, observer);
                observer.m_AtIterations = count;
                return;
            }
        }
        if (m_Override) {
            m_Override->InitializePixel(true, cap, dc, Complex{}, count, delta, observer);
        } else {
            m_Initial.InitializePixel(cap, dc, count, delta, observer);
        }
        observer.m_AtIterations = count;
    }
    auto
    getLA(uint32_t base, Complex dz, const Complex &dc, uint32_t j, uint32_t n, uint32_t cap)
    {
        // An LA-only cap forces normal descent to the correct fallback.
        // The scalar suffix still receives the unmodified iteration cap.
        cap = std::min(cap, m_LaLimit);
        auto step = m_Table.getLA(base, dz, dc, j, n, cap);
        auto &stage = m_Trace.m_Stages.back();
        if (step.unusable) {
            const auto &row = m_Table.GetLAs()[base + j];
            stage.m_Failed = true;
            stage.m_RejectedSlot = j;
            stage.m_Prepared = row.LAi.StepLength <= cap - n &&
                               !FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC);
        } else {
            if (m_LearnGain) {
                const auto &row = m_Table.GetLAs()[base + j];
                const auto gain = row.ZCoeff.chebychevNorm();
                const double value = static_cast<double>(static_cast<Mantissa>(gain));
                if (value > m_Trace.m_MaxGain) {
                    m_Trace.m_MaxGain = value;
                    m_Trace.m_GainRow = base + j;
                }
            }
            ++stage.m_Accepted;
        }
        struct Evaluation : LAstep<uint32_t, Sample, Mantissa, PerturbExtras::Disable> {
            const FractalShark::QuadraticStudy::Terms<Complex> *Correction;
            FractalShark::QuadraticStudy::Method Method;
            Complex
            Evaluate(Complex q) const
            {
                const auto linear = this->LAjdeep->Evaluate(this->newDzDeep, q);
                if (!Correction)
                    return linear;
                auto value = Correction->Apply(Method, linear, this->newDzDeep, q);
                value.Reduce();
                return value;
            }
        };
        const bool selective = m_Method == FractalShark::QuadraticStudy::Method::Selective;
        const bool eligible = m_Terms && !step.unusable && (!selective || base != m_Table.getLAIndex(0));
        return Evaluation{step, eligible ? m_Terms + base + j : nullptr, m_Method};
    }
};

// A fixed pixel can reuse a completed scalar suffix only at an identical
// delivered state, cursor and iteration. Keep one cache per pixel across
// constructions. Cache hits still pay all the simulated warp work.
template <class Complex> struct Suffix {
    Complex m_Delta;
    bool m_Open{};
    uint32_t m_Index{}, m_Start{}, m_Count{}, m_Attempts{};
    std::vector<uint32_t> m_Resets;
};

// Independent full-coordinate recurrence. All workers in a batch use
// the same precision. The process-wide default is restored only after
// joining. Keep squares across iterations to avoid temporary allocations.
std::vector<uint32_t>
ReplayDirect(const Fractal &fractal,
             uint32_t aa,
             const std::vector<std::pair<size_t, size_t>> &points,
             uint64_t bits,
             uint32_t cap,
             uint32_t limit)
{
    MPIRPrecision precision(bits);
    const auto &box = fractal.GetPtz();
    const auto dx = box.GetDeltaX(fractal.GetRenderWidth(), aa);
    const auto dy = box.GetDeltaY(fractal.GetRenderHeight(), aa);
    std::vector<uint32_t> results(points.size());
    std::atomic_size_t next{0};
    const auto worker = [&] {
        for (size_t i = next++; i < points.size(); i = next++) {
            const auto [x, y] = points[i];
            const auto cx = box.GetMinX() + dx * HighPrecision{x};
            const auto cy = box.GetMaxY() - dy * HighPrecision{y};
            HighPrecision real{0}, imag{0}, xx{0}, yy{0}, sum{0}, product{0};
            for (uint32_t n = 0; n < limit; ++n) {
                product.mulFrom(real, imag);
                imag.addFrom(product, product);
                imag.addFrom(imag, cy);
                real.subFrom(xx, yy);
                real.addFrom(real, cx);
                xx.mulFrom(real, real);
                yy.mulFrom(imag, imag);
                sum.addFrom(xx, yy);
                if (mpf_cmp_ui(sum.backend(), PixelBailoutSquared) >= 0) {
                    results[i] = n + 1;
                    break;
                }
            }
            if (!results[i] && limit == cap)
                results[i] = cap + 1;
        }
    };
    {
        std::vector<std::jthread> workers;
        for (size_t i = 1; i < points.size() && i < std::min(16u, std::thread::hardware_concurrency());
             ++i)
            workers.emplace_back(worker);
        worker();
    }
    return results;
}

// Validation coordinates are independent of the table, precision and
// observed discrepancies. All formats share one direct orbit per sample.
template <class Emit>
void
ValidationWarps(size_t width, size_t height, bool outer, Emit emit)
{
    for (size_t j = 0; j < 4; ++j) {
        for (size_t i = 0; i < 4; ++i) {
            if ((i == 0 || i == 3 || j == 0 || j == 3) == outer)
                emit((2 * i + 1) * (width / 16) / 8, (2 * j + 1) * (height / 2) / 8);
        }
    }
}

struct Scan {
    size_t m_X, m_Y, m_Length;
    bool m_Vertical;
};

// Coordinates and lengths below are in samples, before AA averaging.
// The View 28 pairs span the known translated center. View 25 includes
// two disputed edges without using them in the statistical sample.
std::vector<Scan>
ScanLines(size_t view, uint32_t aa)
{
    if (view == 28)
        return {
            {256, 160, 256, false}, {256, 158, 256, false}, {384, 32, 256, true}, {414, 32, 256, true}};
    if (view == 25)
        return {{912, 134, 32, false}, {937, 389, 32, true}};
    const size_t half = (view == 14 ? 256u : 64u) * aa;
    const size_t center = 540u * aa;
    return {{center - half, center, 2 * half, false}, {center, center - half, 2 * half, true}};
}

// View() expands the preset bounds to the current aspect ratio. Applying
// the 768:320 preset to the initial square and only then resizing widens
// its pitch by 768/320. Use the target aspect for both direct and LA runs.
void
SetStudyView(Fractal &fractal, size_t view)
{
    const bool wide = view == 28;
    const size_t width = wide ? 768 : 1080;
    const size_t height = wide ? 320 : 1080;
    if (wide)
        fractal.ResetDimensions(width, height, 1);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(width, height, 1);
    if (wide) {
        // Binary64 pixel pitch from GPU.ViewPrecisionWitness.view28Double.
        // Leave room for rounding in the host coordinate conversion.
        constexpr auto witnessPitch = std::bit_cast<double>(uint64_t{3818856985100920821});
        constexpr double relativeTolerance = 1e-12;
        const auto &box = fractal.GetPtz();
        ASSERT_TRUE(std::abs(static_cast<double>(box.GetDeltaX(width, 1)) / witnessPitch - 1) <
                    relativeTolerance);
        ASSERT_TRUE(std::abs(static_cast<double>(box.GetDeltaY(height, 1)) / witnessPitch - 1) <
                    relativeTolerance);
    }
}

// A physical warp covers two adjacent rows of sixteen samples each.
// Keep coordinates identical between MPIR and native table replay.
template <class Sink>
void
BalanceWarps(size_t view, bool train, size_t columns, size_t bands, Sink warp)
{
    if (view == 25) {
        warp(train ? 1 : columns - 2, bands / 4);
    } else if (train) {
        warp(1, bands / 4);
        warp(columns / 3, bands * 2 / 3);
        warp(columns / 2 - 1, bands / 2 - 2);
    } else {
        warp(columns / 2, bands / 2);
        warp(columns / 3, bands / 4);
        warp(columns - 2, bands / 3);
        warp(1, bands - 2);
    }
}

void
AccuracyWitnesses(size_t view)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    const auto cap = fractal.GetNumIterations<uint32_t>();
    const auto &box = fractal.GetPtz();
    const auto bits = std::max<uint64_t>(256, box.GetMinX().precisionInBits() + 64);
    // Direct iteration at tens of thousands of bits cannot practically
    // traverse billions of updates. Preserve these as lower bounds only.
    const auto limit = view == 14 ? 1024u : view == 28 ? 32768u : cap;
    std::ofstream out(RenderTests::OutputDirectory() / ("accuracy-" + std::to_string(view) + ".txt"));
    for (uint32_t aa : {1u, 4u}) {
        if (aa > 1 && view != 14)
            continue;
        std::vector<std::pair<size_t, size_t>> points;
        for (bool outer : {true, false}) {
            ValidationWarps(fractal.GetRenderWidth() * aa,
                            fractal.GetRenderHeight() * aa,
                            outer,
                            [&](size_t col, size_t band) {
                                for (size_t lane = 0; lane < 32; ++lane)
                                    points.emplace_back(col * 16 + lane % 16, band * 2 + lane / 16);
                            });
        }
        const auto lines = ScanLines(view, aa);
        for (const auto &line : lines)
            for (size_t k = 0; k < line.m_Length; ++k)
                points.emplace_back(line.m_X + (line.m_Vertical ? 0 : k),
                                    line.m_Y + (line.m_Vertical ? k : 0));
        for (const auto precision : {bits, bits + 192}) {
            const auto results = ReplayDirect(fractal, aa, points, precision, cap, limit);
            out << aa << ' ' << cap << ' ' << limit << ' ' << precision << ' ' << lines.size();
            for (const auto &line : lines)
                out << ' ' << line.m_X << ' ' << line.m_Y << ' ' << line.m_Length << ' '
                    << line.m_Vertical;
            for (size_t i = 0; i < points.size(); ++i)
                out << ' ' << points[i].first << ' ' << points[i].second << ' ' << results[i];
            out << std::endl;
            ASSERT_TRUE(out.good());
        }
    }
}

// Keep discovery, held-out viewport, and center stress samples disjoint.
// One physical warp per cell at alternating quarter-cell positions.
template <class Emit>
void
TradeWarps(bool center, Emit emit)
{
    if (center) {
        emit(33, 269);
        emit(34, 270);
        return;
    }
    const auto tile = [](size_t k, size_t count) { return (4 * k + 1 + 2 * (k % 2)) * count / 16; };
    for (bool outer : {true, false})
        for (size_t j = 0; j < 4; ++j)
            for (size_t i = 0; i < 4; ++i)
                if ((i == 0 || j == 0 || i == 3 || j == 3) == outer)
                    emit(tile(i, 1080 / 16), tile(j, 1080 / 2));
}

std::vector<Scan>
TradeLines()
{
    return {{524, 540, 32, false}, {540, 524, 32, true}, {256, 136, 32, false}, {810, 796, 32, true}};
}

void
TradeWitnesses()
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, 25);
    const auto cap = fractal.GetNumIterations<uint32_t>();
    std::vector<std::pair<size_t, size_t>> points;
    for (bool center : {false, true})
        TradeWarps(center, [&](size_t col, size_t band) {
            for (size_t i = 0; i < 32; ++i)
                points.emplace_back(col * 16 + i % 16, band * 2 + i / 16);
        });
    for (const auto &line : TradeLines())
        for (size_t i = 0; i < line.m_Length; ++i)
            points.emplace_back(line.m_X + (line.m_Vertical ? 0 : i),
                                line.m_Y + (line.m_Vertical ? i : 0));
    std::ofstream out(RenderTests::OutputDirectory() / "validation-25.txt");
    for (uint32_t bits : {256u, 448u}) {
        const auto counts = ReplayDirect(fractal, 1, points, bits, cap, cap);
        out << bits << ' ' << cap;
        for (size_t i = 0; i < points.size(); ++i)
            out << ' ' << points[i].first << ' ' << points[i].second << ' ' << counts[i];
        out << std::endl;
        ASSERT_TRUE(out.good());
    }
}

template <class Sample, class Mantissa> class Panel {
    using Orbit = PerturbationResults<uint32_t, Sample, PerturbExtras::Disable>;
    using Reader = Probe<Sample, Mantissa>;
    using Complex = typename Reader::Complex;
    using Table = typename Reader::Table;
    using Transform = typename Reader::Transform;
    const Orbit &m_Orbit;
    uint32_t m_Cap;
    std::vector<Complex> m_Points;
    std::vector<size_t> m_Bounds{0};
    std::vector<std::pair<size_t, size_t>> m_First;
    std::vector<std::vector<Suffix<Complex>>> m_Cache;
    std::vector<PixelTrace> m_Baseline;
    // Compare accepted updates in execution order, ignoring skipped empty
    // stages. Stop recording after the first changed span or delivered state.
    struct Jump {
        uint32_t m_Span;
        Complex m_State;
    };
    struct Comparison : PixelTrace {
        std::vector<Jump> *m_Prefix{};
        size_t m_Pos{};
        bool m_Record{};
        void
        LaJump(uint32_t, uint32_t, uint32_t start, uint32_t span, const Complex &z)
        {
            if (!m_Prefix || m_FirstDifference)
                return;
            if (m_Record) {
                m_Prefix->push_back({span, z});
                return;
            }
            if (m_Pos == m_Prefix->size() || (*m_Prefix)[m_Pos].m_Span != span ||
                !SameState((*m_Prefix)[m_Pos].m_State, z)) {
                m_FirstDifference = start + 1;
                m_OldSpan = m_Pos < m_Prefix->size() ? (*m_Prefix)[m_Pos].m_Span : 0;
                m_NewSpan = span;
            }
            ++m_Pos;
        }
    };
    std::vector<std::vector<Jump>> m_Prefixes;
    std::vector<PixelTrace> m_Latest;
    std::vector<uint32_t> m_Oracle;
    std::vector<uint32_t> m_Skips;
    uint32_t m_Limit;
    uint64_t m_LaResets{};
    uint32_t m_LaLimit{UINT32_MAX};
    bool m_LearnGain{};

    // Match LAKernel.cuh's uncompressed successor loop, including the
    // escaping attempt (charged but not counted), and the final rebase.
    template <class Observer>
    void
    Finish(Complex dc, Complex dz, uint32_t index, PixelTrace &trace, Observer observe) const
    {
        const auto *data = m_Orbit.GetOrbitData();
        const uint32_t last = m_Orbit.GetCountOrbitEntries() - 1;
        auto x = dz.getRe(), y = dz.getIm();
        const auto norm = [](const Sample &a, const Sample &b) {
            Sample value = a * a + b * b;
            HdrReduce(value);
            return value;
        };
        const Sample bailout{4};
        while (trace.m_Count < m_Cap) {
            if (trace.m_Attempts == m_Limit) {
                trace.m_Open = true;
                return;
            }
            const Sample a = Sample(data[index].x) * Sample{2} + x;
            const Sample b = Sample(data[index].y) * Sample{2} + y;
            const auto oldX = x, oldY = y;
            if constexpr (std::is_same_v<Sample, Mantissa>) {
                x = oldX * a - oldY * b + dc.getRe();
                y = oldX * b + oldY * a + dc.getIm();
            } else {
                Sample::custom_perturb2(x, y, oldX, a, oldY, b, dc.getRe(), dc.getIm());
            }
            ++trace.m_Attempts;
            ++index;
            const Sample zx = Sample(data[index].x) + x, zy = Sample(data[index].y) + y;
            const auto square = norm(zx, zy);
            observe(trace.m_Attempts - 1, index, x, y, square);
            if constexpr (std::is_same_v<Sample, Mantissa>) {
                if (!(square < bailout))
                    break;
            } else if (square.getMantissa() != 0 && square.compareToBothPositiveReduced(bailout) >= 0) {
                break;
            }
            if (HdrCompareToBothPositiveReducedLT(square, norm(x, y)) || index >= last) {
                x = zx;
                y = zy;
                index = 0;
                trace.m_Resets.push_back(trace.m_Attempts);
            }
            ++trace.m_Count;
        }
    }

public:
    Panel(const Fractal &fractal, const Orbit &orbit, uint32_t aa, const std::string &split, size_t view)
        : m_Orbit(orbit), m_Cap(fractal.GetNumIterations<uint32_t>()),
          m_Limit(split == "edge" || split == "interior" || split == "repeat" || split == "cycles" ||
                          split == "scan" || split == "sample" || split == "holdout" ||
                          split == "center" || split == "cross"
                      ? m_Cap
                      : TailLimit)
    {
        const auto &box = fractal.GetPtz();
        const size_t w = fractal.GetRenderWidth(), h = fractal.GetRenderHeight();
        const Sample dx(box.GetDeltaX(w, aa)), dy(box.GetDeltaY(h, aa));
        const Sample centerX(orbit.GetHiX() - box.GetMinX()), centerY(orbit.GetHiY() - box.GetMaxY());
        // A physical warp occupies 16 columns in each of two scan lines.
        // Training and holdout use separate tiles at the edge, in the
        // interior and adjacent to the center. Keep clipped edge warps.
        const auto warp = [&](size_t col, size_t band) {
            m_First.emplace_back(col * 16, band * 2);
            for (size_t lane = 0; lane < 32; ++lane) {
                const size_t x = col * 16 + lane % 16, y = band * 2 + lane / 16;
                if (x < w * aa && y < h * aa) {
                    m_Points.emplace_back(dx * Sample(static_cast<Mantissa>(x)) - centerX,
                                          -dy * Sample(static_cast<Mantissa>(y)) - centerY);
                }
            }
            m_Bounds.push_back(m_Points.size());
        };
        const auto columns = (w * aa + 15) / 16, bands = h * aa / 2;
        if (split == "legacy" || split == "cycles") {
            // LAv3NativeCheck.Replay.location, with wrapping 32-bit jitter.
            const auto next = [](uint32_t n) { return 1664525u * n + 1013904223u; };
            constexpr uint64_t range = uint64_t{1} << 32;
            for (uint32_t i = 0; i < 512; ++i) {
                const auto x = next(next(i + 1)), y = next(x);
                warp(((i % 32) * range + x) * columns / (32 * range),
                     ((i / 32) * range + y) * bands / (16 * range));
            }
        } else if (split == "qaHoldout") {
            // The earlier trade-off study uses absolute View 25 tiles. These
            // four disjoint physical warps also fit View 28 and AA panels.
            warp(columns / 2, bands / 2);
            warp(columns / 3, bands / 4);
            warp(columns - 2, bands / 3);
            warp(1, bands - 2);
            ASSERT_EQ(m_Points.size(), 4u * 32u);
        } else if (split == "holdout" || split == "center") {
            TradeWarps(split == "center", warp);
        } else if (split == "sample") {
            for (bool outer : {true, false})
                ValidationWarps(w * aa, h * aa, outer, warp);
        } else if (split == "edge" || split == "interior") {
            // One physical warp per stratum. Use full tiles only, disjoint
            // from both the training set and the four earlier holdout warps.
            ValidationWarps(w * aa, h * aa, split == "edge", warp);
        } else if (split == "scan" || split == "cross") {
            // These groups are scan lines, never costed as physical warps.
            for (const auto &line : split == "cross" ? TradeLines() : ScanLines(view, aa)) {
                for (size_t i = 0; i < line.m_Length; ++i) {
                    const auto x = line.m_X + (line.m_Vertical ? 0 : i);
                    const auto y = line.m_Y + (line.m_Vertical ? i : 0);
                    ASSERT_TRUE(x < w * aa && y < h * aa);
                    m_Points.emplace_back(dx * Sample(static_cast<Mantissa>(x)) - centerX,
                                          -dy * Sample(static_cast<Mantissa>(y)) - centerY);
                }
                m_Bounds.push_back(m_Points.size());
            }
        } else if (split == "resetTrain" || split == "resetTest") {
            const bool training = split == "resetTrain";
            BalanceWarps(view, training, columns, bands, warp);
            if (view == 25) {
                if (training) {
                    warp(33, 270);
                } else {
                    TradeWarps(true, warp);
                    TradeWarps(false, warp);
                    for (const size_t radius : {2, 4, 8, 16}) {
                        warp(33 - radius, 270);
                        warp(33 + radius, 270);
                        warp(33, 270 - radius * 8);
                        warp(33, 270 + radius * 8);
                    }
                }
            }
        } else if (split == "centerStress") {
            warp((w * aa / 2) / 16, bands / 2);
        } else if (split == "balanceTrain" || split == "balanceTest") {
            BalanceWarps(view, split == "balanceTrain", columns, bands, warp);
        } else if (split == "train") {
            warp(1, bands / 4);
            warp(columns / 3, bands * 2 / 3);
            warp(columns / 2 - 1, bands / 2 - 2);
        } else {
            warp(columns - 2, bands * 3 / 4);
            warp(columns * 2 / 3, bands / 3);
            warp((w * aa / 2) / 16, bands / 2);
            warp((w * aa / 2 + 30) / 16, bands / 2 - 1);
        }
        m_Cache.resize(m_Points.size());
        if (split == "repeat" || split == "edge" || split == "interior") {
            m_Prefixes.resize(Pixels());
            m_Oracle.resize(Pixels());
        }
    }

    // Bound only the observed scalar suffix. Keep the preset's full fuel for
    // AT and LA, since shortening it changes the handoff and its cursor.
    void
    ScalarWindows(Table &table, bool v3, std::ostream &output)
    {
        constexpr uint32_t window = 4096;
        m_Limit = window;
        const auto *data = m_Orbit.GetOrbitData();
        const uint32_t last = m_Orbit.GetCountOrbitEntries() - 1;
        const auto read = [data](uint32_t i) { return Complex{data[i].x, data[i].y}; };
        struct HostTable {
            Table &source;
            const auto &
            Row(uint32_t stage, uint32_t slot) const
            {
                return source.GetLAs()[source.getLAIndex(stage) + slot];
            }
        };
        struct Pass {
            unsigned m_Active{}, m_Hits{};
        };
        for (size_t w = 0; w < m_First.size(); ++w) {
            std::vector<Pass> passes(window);
            uint32_t terminal = 0, unsupported = 0, range = 0, large = 0, close = 0;
            uint32_t resets = 0, escapes = 0, open = 0, runs = 0, longest = 0, nearGap = 0;
            uint64_t handoff = 0;
            for (size_t lane = m_Bounds[w]; lane < m_Bounds[w + 1]; ++lane) {
                const auto dc = m_Points[lane];
                uint32_t index = 0, run = 0;
                PixelTrace trace;
                Complex dz{}, z{};
                if (v3) {
                    table.InitializePixel(m_Cap, dc, trace.m_Count, dz);
                    FractalShark::LAv3::Traverse(HostTable{table}, m_Cap, dc, trace.m_Count, index, dz);
                } else {
                    FractalShark::LA::AdvancePixel(table,
                                                   m_Cap,
                                                   dc,
                                                   last,
                                                   m_Orbit.GetPeriodMaybeZero(),
                                                   read,
                                                   trace.m_Count,
                                                   index,
                                                   dz,
                                                   z);
                }
                handoff += trace.m_Count;
                Finish(
                    dc, dz, index, trace, [&](uint32_t n, uint32_t i, Sample x, Sample y, Sample norm) {
                        auto &pass = passes[n];
                        ++pass.m_Active;
                        if (i >= last) {
                            ++terminal;
                        } else if constexpr (std::is_same_v<Sample, Mantissa>) {
                            // Unmodified native controls have no HDR screen.
                            ++unsupported;
                        } else {
                            const auto &ref = data[i];
                            const auto decision =
                                FractalShark::LAv3::Classify(ref.x, Sample{ref.y}, x, y);
                            switch (decision) {
                                case FractalShark::LAv3::Decision::Skip: {
                                    // The reference replay always executes both original decisions.
                                    Sample deltaNorm = x.square() + y.square();
                                    HdrReduce(deltaNorm);
                                    ASSERT_TRUE(norm.getMantissa() != 0);
                                    ASSERT_TRUE(norm.compareToBothPositiveReduced(Sample{4}) < 0);
                                    ASSERT_TRUE(!HdrCompareToBothPositiveReducedLT(norm, deltaNorm));
                                    ++pass.m_Hits;
                                    runs += run == 0;
                                    longest = std::max(longest, ++run);
                                    const int e = std::max(
                                        ref.x.getExp() +
                                            FractalShark::LAv3::MantissaBin(ref.x.getMantissa()),
                                        ref.y.getExp() +
                                            FractalShark::LAv3::MantissaBin(ref.y.getMantissa()));
                                    nearGap += e - std::max(x.getExp(), y.getExp()) == 3;
                                    return;
                                }
                                case FractalShark::LAv3::Decision::Representation:
                                    ++unsupported;
                                    break;
                                case FractalShark::LAv3::Decision::Range:
                                    ++range;
                                    break;
                                case FractalShark::LAv3::Decision::Large:
                                    ++large;
                                    break;
                                case FractalShark::LAv3::Decision::Close:
                                    ++close;
                                    break;
                            }
                        }
                        run = 0;
                    });
                resets += static_cast<uint32_t>(trace.m_Resets.size());
                escapes += !trace.m_Open && trace.m_Count < m_Cap;
                open += trace.m_Open;
            }
            uint32_t attempts = 0, hits = 0, active = 0, all = 0, mixed = 0;
            for (const auto &pass : passes) {
                if (!pass.m_Active)
                    break;
                attempts += pass.m_Active;
                hits += pass.m_Hits;
                ++active;
                all += pass.m_Hits == pass.m_Active;
                mixed += pass.m_Hits != 0 && pass.m_Hits < pass.m_Active;
            }
            output << (v3 ? 3 : 2) << ' ' << w << ' ' << m_First[w].first << ' ' << m_First[w].second
                   << ' ' << handoff << ' ' << attempts << ' ' << hits << ' ' << active << ' ' << all
                   << ' ' << mixed << ' ' << terminal << ' ' << unsupported << ' ' << range << ' '
                   << large << ' ' << close << ' ' << resets << ' ' << escapes << ' ' << open << ' '
                   << runs << ' ' << longest << ' ' << nearGap << '\n';
        }
    }

    // The instrumented traversal starts at the decoded AT state. Keeping
    // the two observers separate is essential: ATInfo prioritizes AtReturn
    // over SkipReturns when both methods exist.
    struct CycleProbe {
        FractalShark::LAv3::AtCycle<uint32_t, Complex> m_Cycle{};
        uint32_t m_Hit{}, m_Period{}, m_Returns{};

        uint32_t
        SkipReturns(uint32_t done, uint32_t limit, const Complex &state)
        {
            const auto mark = m_Cycle.Saved;
            // At the last power of two the checkpoint may be overwritten
            // even on a miss. Compare the old state before advancing.
            const bool hit = mark && mark < limit && done > mark && SameState(state, m_Cycle.Checkpoint);
            const auto skip = m_Cycle.SkipReturns(done, limit, state);
            if (hit) {
                m_Hit = done;
                m_Period = done - mark;
            }
            m_Returns = done + skip;
            return skip;
        }
    };

    struct Seeded : Reader {
        void
        InitializePixel(uint32_t, Complex, uint32_t &, Complex &, PixelTrace &)
        {
            // Already initialized by the cycle observer.
        }
    };

    struct Visit : PixelTrace {
        Complex m_Checkpoint{}, m_FirstInput{}, m_FirstPrepared{}, m_FirstOutput{};
        uint32_t m_Level{UINT32_MAX}, m_Checks{}, m_HitCount{}, m_SavedCount{}, m_CycleLength{};
        uint32_t m_FirstLevel{}, m_FirstSlot{}, m_FirstLength{}, m_Done{};
        uint32_t m_SaveOrdinal{};
        // Keep the current reset ordinal local to a stage. Work and first
        // confirmation counts are cumulative across all visited stages.
        uint32_t m_SkipCap{}, m_Warmup{}, m_MinRows{}, m_Interval{};
        uint32_t m_Delivered{}, m_Saves{}, m_HitLevel{}, m_HitRows{}, m_Remaining{};
        Complex m_Match{}, m_Decoded{}, m_HandoffDelta{}, m_FirstScalar{};
        bool m_Observe{true};
        bool m_Taken{}, m_PendingOutput{};
        std::vector<bool> m_Screen;
        CycleProbe m_At;

        void
        LaInput(const Complex &input, const Complex &prepared)
        {
            if (!m_FirstLength) {
                m_FirstInput = input;
                m_FirstPrepared = prepared;
            }
        }
        void
        LaJump(uint32_t level, uint32_t slot, uint32_t start, uint32_t span, const Complex &)
        {
            if (!m_FirstLength) {
                m_FirstLength = span;
                m_FirstLevel = level;
                m_FirstSlot = slot;
                m_PendingOutput = true;
            }
            if (m_Level != level) {
                m_Level = level;
                m_SaveOrdinal = 0;
            }
            ASSERT_TRUE(span > 0);
            ++m_Delivered;
            m_Done = start + span;
        }
        void
        LaOutput(const Complex &output, const Complex &value, bool reset)
        {
            // LaJump reports the reconstructed orbit. The dyadic witness
            // needs the displacement before adding the endpoint sample.
            if (m_PendingOutput) {
                m_FirstOutput = output;
                m_PendingOutput = false;
            }
            if (!reset)
                return;
            ++m_LaResets;
            if (m_Taken || !m_Observe || m_LaResets <= m_Warmup || m_Delivered < m_MinRows)
                return;
            ++m_Checks;
            // A repetition must be at the origin of the same stage.
            // Record the physical length, never substitute a row count.
            if (m_SaveOrdinal && SameState(m_Checkpoint, value)) {
                m_HitCount = m_Done;
                m_HitLevel = m_Level;
                m_Match = value;
                m_HitRows = m_Delivered;
                m_CycleLength = m_Done - m_SavedCount;
                m_Taken = true;
                // AdvancePixel holds a reference to this lane's m_Count.
                // A full period starts and ends at this stage's slot zero
                // with the same finite delta. Its guards have already passed.
                if (m_SkipCap) {
                    ASSERT_EQ(m_Count, m_Done);
                    ASSERT_TRUE(m_CycleLength > 0 && m_Done <= m_SkipCap);
                    const uint32_t remaining = m_SkipCap - m_Done;
                    m_Remaining = remaining % m_CycleLength;
                    m_Count += remaining - m_Remaining;
                }
            } else {
                ++m_SaveOrdinal;
                if (m_Interval ? (m_SaveOrdinal - 1) % m_Interval != 0
                               : !std::has_single_bit(m_SaveOrdinal))
                    return;
                ++m_Saves;
                m_Checkpoint = value;
                m_SavedCount = m_Done;
            }
        }
    };

    // Saved once on the native pass. A cycle must return the exact
    // machine handoff, even when eventual counts alone would agree.
    std::vector<Complex> m_NativeDelta;
    // Populated only by the reset investigation. The ordinary balance
    // format remains unchanged and continues to drive the five cost models.
    std::string m_Policy;
    std::ostream *m_Evidence{};
    uint32_t m_Aa{};
    bool m_Train{};
    bool m_TransformTrace{};

    // Each output group is a physical warp. Screen hits are counted only
    // when every active lane bypasses both original comparisons.
    void
    Balance(Table &rows,
            Table &initial,
            const Transform *at,
            bool disabled,
            bool factored,
            bool skipCycles,
            Complex endpoint,
            Complex slope,
            bool control,
            std::ostream &out)
    {
        const auto *data = m_Orbit.GetOrbitData();
        const auto last = static_cast<uint32_t>(m_Orbit.GetCountOrbitEntries() - 1);
        const auto read = [data](uint32_t j) { return Complex{data[j].x, data[j].y}; };
        struct HostTable {
            Table &source;
            const auto &
            Row(uint32_t stage, uint32_t slot) const
            {
                return source.GetLAs()[source.getLAIndex(stage) + slot];
            }
        };
        std::vector<Visit> lanes(Pixels());
        const bool saveNative = m_Baseline.empty();
        if (saveNative)
            m_NativeDelta.resize(Pixels());
        std::atomic_size_t next{0};
        const auto worker = [&] {
            for (size_t i = next++; i < lanes.size(); i = next++) {
                auto &lane = lanes[i];
                const auto dc = m_Points[i];
                Complex dz{}, z{};
                uint32_t index = 0;
                lane.m_SkipCap = skipCycles ? m_Cap : 0;
                if (m_Evidence) {
                    lane.m_Observe = skipCycles && !(m_Policy == "noAT" && at);
                    lane.m_Warmup = m_Policy == "delayed" ? 32 : 0;
                    lane.m_MinRows = m_Policy == "heavy" ? 4096 : 0;
                    // Compare against the last reset, a fixed checkpoint,
                    // or the original power-of-two replacement schedule.
                    lane.m_Interval = m_Policy == "each" ? 1 : m_Policy == "fixed" ? 64 : 0;
                }
                if (factored && at && at->isValid(dc)) {
                    // Same mantissa throughout. Keep the original eligibility,
                    // scale, inverse and radius. Form the constant just once.
                    auto c = (dc * slope + endpoint) * at->ZCoeff;
                    c.Reduce();
                    const uint32_t fuel = m_Cap / at->StepLength;
                    Complex w{};
                    for (uint32_t j = 0; j < fuel; ++j) {
                        auto sq = w.norm_squared();
                        HdrReduce(sq);
                        if (HdrCompareToBothPositiveReducedLT(at->SqrEscapeRadius, sq))
                            break;
                        w = w * w + c;
                        j += lane.m_At.SkipReturns(j + 1, fuel, w);
                    }
                    dz = at->getDZ(w);
                    lane.m_Count = lane.m_At.m_Returns * at->StepLength;
                } else if (!disabled && at) {
                    at->InitializePixel(true, m_Cap, dc, Complex{}, lane.m_Count, dz, lane.m_At);
                }
                lane.m_AtIterations = lane.m_Count;
                lane.m_AtReturns = lane.m_At.m_Returns;
                lane.m_Decoded = dz;
                auto checkDelta = dz;
                Seeded reader{{rows, initial, nullptr, lane}};
                FractalShark::LA::AdvancePixel(reader,
                                               m_Cap,
                                               dc,
                                               last,
                                               m_Orbit.GetPeriodMaybeZero(),
                                               read,
                                               lane.m_Count,
                                               index,
                                               dz,
                                               z,
                                               lane);
                lane.m_Handoff = lane.m_Count;
                lane.m_Cursor = index;
                lane.m_HandoffDelta = dz;
                if (saveNative)
                    m_NativeDelta[i] = dz;
                if (skipCycles) {
                    ASSERT_EQ(lane.m_Handoff, m_Baseline[i].m_Handoff);
                    ASSERT_EQ(lane.m_Cursor, m_Baseline[i].m_Cursor);
                    ASSERT_TRUE(SameState(dz, m_NativeDelta[i]));
                }
                // Differentiate both the native initializer and CUDA traversal
                // against the observer at representative lanes of each warp.
                if (control && i % 32 == 0) {
                    uint32_t count = 0, cursor = 0;
                    Complex expected{};
                    initial.InitializePixel(m_Cap, dc, count, expected);
                    ASSERT_EQ(count, lane.m_AtIterations);
                    ASSERT_TRUE(SameState(checkDelta, expected));
                    FractalShark::LAv3::Traverse(HostTable{rows}, m_Cap, dc, count, cursor, expected);
                    ASSERT_EQ(count, lane.m_Count);
                    ASSERT_TRUE(count == m_Cap || cursor == index);
                    ASSERT_TRUE(SameState(dz, expected));
                }
                Finish(dc,
                       dz,
                       index,
                       lane,
                       [&](uint32_t attempt, uint32_t j, Sample x, Sample y, Sample norm) {
                           if (attempt == 0)
                               lane.m_FirstScalar = Complex{x, y};
                           if constexpr (!std::is_same_v<Sample, Mantissa>) {
                               const auto hit = j < last && FractalShark::LAv3::Classify(
                                                                data[j].x, Sample{data[j].y}, x, y) ==
                                                                FractalShark::LAv3::Decision::Skip;
                               if (hit) {
                                   auto sq = x.square() + y.square();
                                   HdrReduce(sq);
                                   ASSERT_TRUE(norm.getMantissa() != 0 &&
                                               norm.compareToBothPositiveReduced(Sample{4}) < 0 &&
                                               !HdrCompareToBothPositiveReducedLT(norm, sq));
                               }
                               lane.m_Screen.push_back(hit);
                           }
                       });
            }
        };
        {
            // Keep CPU work bounded when proofs run alongside capture.
            std::vector<std::future<void>> jobs;
            for (size_t i = 1; i < std::min<size_t>(16, Pixels()); ++i)
                jobs.push_back(std::async(std::launch::async, worker));
            worker();
            for (auto &job : jobs)
                job.get();
        }
        for (size_t w = 0; w < Warps(); ++w) {
            const auto start = m_Bounds[w], end = m_Bounds[w + 1];
            ASSERT_EQ(end - start, 32u);
            std::vector<PixelTrace> base;
            for (size_t i = start; i < end; ++i)
                base.push_back(lanes[i]);
            WarpTrace bill;
            bill.AddWarp(base, base, m_Cap);
            uint32_t unanimous = 0, mixed = 0, runs = 0, streak = 0, pairs = 0, fours = 0, eights = 0;
            if constexpr (!std::is_same_v<Sample, Mantissa>) {
                for (size_t j = 0; j < bill.m_Passes; ++j) {
                    size_t hits = 0, active = 0;
                    for (size_t i = start; i < end; ++i)
                        if (j < lanes[i].m_Screen.size()) {
                            ++active;
                            hits += lanes[i].m_Screen[j];
                        }
                    if (active && hits == active) {
                        ++unanimous;
                        runs += streak == 0;
                        ++streak;
                        pairs += streak % 2 == 0;
                        fours += streak % 4 == 0;
                        eights += streak % 8 == 0;
                    } else {
                        streak = 0;
                        mixed += hits > 0;
                    }
                }
            }
            out << ' ' << m_First[w].first << ' ' << m_First[w].second << ' ' << bill.m_Stages << ' '
                << bill.m_Gates << ' ' << bill.m_Prepares << ' ' << bill.m_Deliveries << ' '
                << bill.m_Fallbacks << ' ' << unanimous << ' ' << mixed << ' ' << runs << ' ' << pairs
                << ' ' << fours << ' ' << eights;
            for (size_t i = start; i < end; ++i) {
                const auto &t = lanes[i];
                if (m_Evidence) {
                    auto &e = *m_Evidence;
                    e << "lane " << m_Aa << ' ' << m_Policy << ' ' << m_Train << ' ' << w << ' '
                      << i - start << ' ' << m_First[w].first << ' ' << m_First[w].second << ' '
                      << t.m_Delivered << ' ' << t.m_LaResets << ' ' << t.m_Checks << ' ' << t.m_Saves
                      << ' ' << t.m_HitLevel << ' ' << t.m_SavedCount << ' ' << t.m_HitCount << ' '
                      << t.m_CycleLength << ' ' << t.m_Remaining << ' ' << t.m_HitRows << ' '
                      << t.m_AtIterations << ' ' << t.m_Handoff << ' ' << t.m_Cursor << ' ' << t.m_Count
                      << ' ' << t.m_Open << ' ' << t.m_Attempts;
                    WritePoint(e, t.m_Checkpoint);
                    WritePoint(e, t.m_Match);
                    WritePoint(e, t.m_HandoffDelta);
                    e << '\n';
                    if (m_TransformTrace) {
                        // Store the exact operands of the first eight guard
                        // decisions and both boundaries of the LA traversal.
                        const auto dc = m_Points[i];
                        e << "at " << m_Aa << ' ' << m_Policy << ' ' << m_Train << ' ' << i << ' '
                          << (at ? at->StepLength : 0) << ' ' << t.m_AtReturns;
                        WritePoint(e, dc);
                        WritePoint(e, t.m_Decoded);
                        WritePoint(e, t.m_FirstScalar);
                        if (at) {
                            auto transform = *at;
                            const auto c = transform.getC(dc);
                            WritePoint(e, transform.RefC);
                            WritePoint(e, transform.ZCoeff);
                            WritePoint(e, transform.CCoeff);
                            WritePoint(e, transform.InvZCoeff);
                            WritePoint(e, c);
                            WriteWord(e, transform.SqrEscapeRadius);
                            WritePoint(e, read(transform.StepLength));
                            Complex value{};
                            for (uint32_t j = 0; j < std::min(8u, t.m_AtReturns + 1); ++j) {
                                auto square = value.norm_squared();
                                HdrReduce(square);
                                WriteWord(e, square);
                                WritePoint(e, value);
                                value = value * value + c;
                            }
                        }
                        e << '\n';
                    }
                }
                out << ' ' << (t.m_Open ? 0 : t.m_Count + 1) << ' ' << t.m_Handoff << ' ' << t.m_Cursor
                    << ' ' << t.m_AtReturns << ' ' << t.m_At.m_Hit << ' ' << t.m_At.m_Period << ' '
                    << t.m_LaResets << ' ' << t.m_Checks << ' ' << t.m_HitCount << ' ' << t.m_CycleLength
                    << ' ' << t.m_Resets.size();
                for (auto r : t.m_Resets)
                    out << ' ' << r;
            }
        }
        out << std::endl;
        // Only the first (native) replay seeds later training decisions.
        // Store small stage summaries, never per-round scalar masks.
        if (m_Baseline.empty()) {
            m_Baseline.resize(lanes.size());
            for (size_t i = 0; i < lanes.size(); ++i) {
                m_Baseline[i].m_Stages = std::move(lanes[i].m_Stages);
                m_Baseline[i].m_Handoff = lanes[i].m_Handoff;
                m_Baseline[i].m_Cursor = lanes[i].m_Cursor;
            }
        }
        // Keep one raw first-jump witness without retaining long trajectories.
        const auto &t = lanes.front();
        out << "w " << t.m_FirstLength;
        if (t.m_FirstLength) {
            const auto &row = rows.GetLAs()[rows.getLAIndex(t.m_FirstLevel) + t.m_FirstSlot];
            out << ' ' << t.m_FirstLevel << ' ' << t.m_FirstSlot << ' '
                << HdrToString<true>(m_Points.front()) << ' ' << HdrToString<true>(t.m_FirstInput) << ' '
                << HdrToString<true>(t.m_FirstPrepared) << ' ' << HdrToString<true>(row.LAThreshold)
                << ' ' << HdrToString<true>(row.LAThresholdC) << ' ' << HdrToString<true>(row.ZCoeff)
                << ' ' << HdrToString<true>(row.CCoeff) << ' ' << HdrToString<true>(t.m_FirstOutput);
        }
        out << std::endl;
    }

    void
    SetLaLimit(uint32_t limit)
    {
        m_LaLimit = limit;
    }
    void
    LearnGain()
    {
        m_LearnGain = true;
    }

    const FractalShark::QuadraticStudy::Terms<Complex> *m_StudyTerms{};
    FractalShark::QuadraticStudy::Method m_StudyMethod{};
    uint32_t m_StudyOrigin{};
    void
    SetTailLimit(uint32_t limit)
    {
        m_Limit = limit;
    }

    WarpTrace
    Run(Table &table, Table &initial, const Transform *transform, std::ofstream &counts)
    {
        std::vector<PixelTrace> lanes(m_Points.size());
        std::atomic_size_t next{0};
        auto worker = [&] {
            const auto *data = m_Orbit.GetOrbitData();
            const auto read = [data](uint32_t index) { return Complex{data[index].x, data[index].y}; };
            for (size_t i = next++; i < lanes.size(); i = next++) {
                Comparison trace;
                if (!m_Prefixes.empty()) {
                    trace.m_Prefix = &m_Prefixes[i];
                    trace.m_Record = m_Baseline.empty();
                }
                const auto dc = m_Points[i];
                Reader reader{table, initial, transform, trace};
                reader.m_LaLimit = m_LaLimit;
                reader.m_LearnGain = m_LearnGain;
                reader.m_Method = m_StudyMethod;
                if (m_StudyMethod == FractalShark::QuadraticStudy::Method::Transform && transform) {
                    reader.m_OriginIndex = m_StudyOrigin;
                    reader.m_Origin = m_StudyTerms + m_StudyOrigin;
                } else
                    reader.m_Terms = m_StudyTerms;
                uint32_t index = 0;
                Complex dz{}, z{};
                FractalShark::LA::AdvancePixel(reader,
                                               m_Cap,
                                               dc,
                                               m_Orbit.GetCountOrbitEntries() - 1,
                                               m_Orbit.GetPeriodMaybeZero(),
                                               read,
                                               trace.m_Count,
                                               index,
                                               dz,
                                               z,
                                               trace);
                trace.m_Handoff = trace.m_Count;
                trace.m_Cursor = index;
                if (trace.m_Prefix && !trace.m_Record && !trace.m_FirstDifference &&
                    trace.m_Pos < trace.m_Prefix->size()) {
                    trace.m_FirstDifference = trace.m_Count + 1;
                    trace.m_OldSpan = (*trace.m_Prefix)[trace.m_Pos].m_Span;
                }
                if (trace.m_Count == m_Cap) {
                    lanes[i] = std::move(trace);
                    continue;
                }
                auto &cache = m_Cache[i];
                const auto hit = std::find_if(cache.begin(), cache.end(), [&](const auto &s) {
                    return s.m_Index == index && s.m_Start == trace.m_Count && SameState(s.m_Delta, dz);
                });
                if (hit != cache.end()) {
                    trace.m_Open = hit->m_Open;
                    trace.m_Count = hit->m_Count;
                    trace.m_Attempts = hit->m_Attempts;
                    trace.m_Resets = hit->m_Resets;
                } else {
                    Finish(dc, dz, index, trace, [](const auto &...) {});
                    cache.push_back({dz,
                                     trace.m_Open,
                                     index,
                                     trace.m_Handoff,
                                     trace.m_Count,
                                     trace.m_Attempts,
                                     trace.m_Resets});
                }
                lanes[i] = std::move(trace);
            }
        };
        {
            std::vector<std::jthread> workers;
            for (unsigned i = 1; i < std::min(24u, std::thread::hardware_concurrency()); ++i) {
                workers.emplace_back(worker);
            }
            worker();
        }
        if (m_Baseline.empty())
            m_Baseline = lanes;
        WarpTrace result;
        for (size_t i = 1; i < m_Bounds.size(); ++i) {
            const auto start = m_Bounds[i - 1], n = m_Bounds[i] - start;
            result.AddWarp(
                std::span(lanes).subspan(start, n), std::span(m_Baseline).subspan(start, n), m_Cap);
        }
        // Encode complete endpoints as count+1. A zero marks an unfinished
        // suffix. Reset offsets let Lean regroup workspace loads and reconstruct
        // every scalar reference sector without per-iteration address logs.
        m_LaResets = 0;
        for (const auto &lane : lanes) {
            m_LaResets += lane.m_LaResets;
            counts << ' ' << (lane.m_Open ? 0u : lane.m_Count + 1) << ' ' << lane.m_Handoff << ' '
                   << lane.m_Cursor << ' ' << lane.m_Resets.size();
            for (const auto offset : lane.m_Resets)
                counts << ' ' << offset;
        }
        counts << std::endl;
        if (!m_Prefixes.empty())
            m_Latest = std::move(lanes);
        return result;
    }
    // Price the transform in isolation on a larger grid without censoring
    // its fuel or paying for billions of scalar-tail iterations.
    void
    TransformGrid(Table &native, const std::optional<Transform> &at, std::ofstream &out)
    {
        m_Baseline.resize(Pixels());
        uint64_t warpReturns = 0;
        for (size_t w = 0; w < Warps(); ++w) {
            uint32_t peak = 0;
            for (size_t i = m_Bounds[w]; i < m_Bounds[w + 1]; ++i) {
                auto &trace = m_Baseline[i];
                Complex delta{};
                native.InitializePixel(m_Cap, m_Points[i], trace.m_AtIterations, delta, trace);
                peak = std::max(peak, trace.m_AtReturns);
            }
            warpReturns += peak;
        }
        out << Pixels() << ' ' << warpReturns << ' ' << (at ? at->StepLength : 1u) << " 256";
        ScreenCycles(native, at, 256, &out);
        out << std::endl;
    }

    // Replay only the AT prefix already accepted by InitializePixel.
    // Compare raw z (not its lossy decode) to a power-of-two checkpoint.
    // A repeat before a guard failure would contradict determinism.
    void
    ScreenCycles(Table &native,
                 const std::optional<Transform> &at,
                 uint32_t warmup,
                 std::ofstream *details)
    {
        ASSERT_TRUE(!warmup || std::has_single_bit(warmup));
        m_Skips.assign(Pixels(), 0);
        for (size_t lane = 0; lane < Pixels(); ++lane) {
            const auto n = m_Baseline[lane].m_AtReturns;
            if (n <= warmup) {
                if (details)
                    *details << ' ' << n << " 0 0";
                continue;
            }
            ASSERT_TRUE(at && at->StepLength && n * at->StepLength == m_Baseline[lane].m_AtIterations);
            const auto dc = m_Points[lane], c = at->getC(dc);
            Complex z{}, checkpoint{}, accelerated{};
            uint32_t saved = 0, detected = 0, period = 0;
            for (uint32_t i = 1; i <= n; ++i) {
                z = z * z + c;
                if (detected || i < warmup)
                    continue;
                if (i > warmup && SameState(z, checkpoint)) {
                    ASSERT_EQ(n, m_Cap / at->StepLength);
                    detected = i;
                    period = i - saved;
                    const auto remaining = (n - i) % period;
                    m_Skips[lane] = n - i - remaining;
                    accelerated = z;
                    for (uint32_t k = 0; k < remaining; ++k)
                        accelerated = accelerated * accelerated + c;
                }
                if (std::has_single_bit(i)) {
                    saved = i;
                    checkpoint = z;
                }
            }
            uint32_t count = 0;
            Complex delta{};
            native.InitializePixel(m_Cap, dc, count, delta);
            ASSERT_EQ(count, m_Baseline[lane].m_AtIterations);
            ASSERT_TRUE(SameState(at->getDZ(z), delta));
            ASSERT_TRUE(!detected || SameState(accelerated, z));
            if (details)
                *details << ' ' << n << ' ' << detected << ' ' << period;
        }
    }

    void
    Evidence(const Fractal &fractal, uint32_t aa, std::ofstream &out)
    {
        // Deep panels have billion-update caps. Prioritize all changed
        // classifications and the largest changed count in each warp.
        std::vector<size_t> selected;
        std::vector<std::pair<size_t, size_t>> points;
        const auto coordinate = [&](size_t i) {
            const auto [x, y] = m_First[i / 32];
            return std::pair{x + i % 16, y + (i % 32) / 16};
        };
        const auto difference = [&](size_t i) {
            const auto n = m_Latest[i].m_Count, b = m_Baseline[i].m_Count;
            return std::max(n, b) - std::min(n, b);
        };
        for (size_t w = 0; w < Warps(); ++w) {
            ASSERT_EQ(m_Bounds[w + 1] - m_Bounds[w], 32u);
            size_t worst = m_Bounds[w];
            for (size_t i = worst; i < m_Bounds[w + 1]; ++i)
                if (difference(i) > difference(worst))
                    worst = i;
            for (size_t i = m_Bounds[w]; i < m_Bounds[w + 1]; ++i) {
                const auto &p = m_Latest[i];
                ASSERT_TRUE(!p.m_Open && p.m_AtIterations == m_Baseline[i].m_AtIterations);
                const bool flip = (p.m_Count == m_Cap) != (m_Baseline[i].m_Count == m_Cap);
                if (!m_Oracle[i] && difference(i) && (m_Cap < 10'000'000 || flip || i == worst)) {
                    selected.push_back(i);
                    points.push_back(coordinate(i));
                }
            }
        }
        if (!selected.empty()) {
            const auto bits = HighPrecision::defaultPrecisionInBits();
            const auto limit = std::min(m_Cap, bits > 4096 ? 1024u : 250'000u);
            const auto low = ReplayDirect(fractal, aa, points, bits + 64, m_Cap, limit);
            const auto high = ReplayDirect(fractal, aa, points, bits + 192, m_Cap, limit);
            // UINT32_MAX memoizes an unresolved prefix or precision disagreement.
            for (size_t k = 0; k < selected.size(); ++k)
                m_Oracle[selected[k]] = low[k] && low[k] == high[k] ? low[k] : UINT32_MAX;
        }
        for (size_t i = 0; i < Pixels(); ++i) {
            const auto &p = m_Latest[i];
            const auto [x, y] = coordinate(i);
            out << ' ' << x << ' ' << y << ' ' << (m_Oracle[i] == UINT32_MAX ? 0 : m_Oracle[i]) << ' '
                << p.m_AtReturns << ' ' << m_Skips[i] << ' ' << p.m_FirstDifference << ' ' << p.m_OldSpan
                << ' ' << p.m_NewSpan << ' ' << p.m_LaResets;
        }
        out << std::endl;
        ASSERT_TRUE(out.good());
    }

    // Independent full-coordinate MPIR recurrence on the first lane of
    // each held-out warp. An unresolved prefix is explicitly inconclusive.
    void
    CheckDirect(const Fractal &fractal, uint32_t aa, std::ofstream &output) const
    {
        const auto &box = fractal.GetPtz();
        const auto dx = box.GetDeltaX(fractal.GetRenderWidth(), aa);
        const auto dy = box.GetDeltaY(fractal.GetRenderHeight(), aa);
        constexpr uint32_t directLimit = 200'000;
        // The very deep preset has over twenty thousand coordinate bits.
        const auto limit =
            std::min(m_Cap, HighPrecision::defaultPrecisionInBits() > 4096 ? 1024u : directLimit);
        const HighPrecision two{2}, bailout{4};
        for (size_t warp = 0; warp < Warps(); ++warp) {
            const auto [x, y] = m_First[warp];
            const auto cx = box.GetMinX() + dx * HighPrecision{x};
            const auto cy = box.GetMaxY() - dy * HighPrecision{y};
            HighPrecision real{0}, imag{0};
            uint32_t n = 0;
            for (; n < limit; ++n) {
                const auto next = real * real - imag * imag + cx;
                imag = two * real * imag + cy;
                real = next;
                if (real * real + imag * imag >= bailout)
                    break;
            }
            const auto &lane = m_Baseline[m_Bounds[warp]];
            output << "direct " << aa << ' ' << x << ' ' << y << ' ' << n << ' '
                   << (n == limit && n < m_Cap ? "open" : "complete") << ' ' << lane.m_Count << ' '
                   << (lane.m_Open ? "open" : "complete") << '\n';
        }
    }
    uint64_t
    LaResets() const
    {
        return m_LaResets;
    }
    size_t
    Warps() const
    {
        return m_Bounds.size() - 1;
    }
    size_t
    Pixels() const
    {
        return m_Points.size();
    }
    const auto &
    Points() const
    {
        return m_Points;
    }
    const auto &
    Baseline() const
    {
        return m_Baseline;
    }
};

// Cuts at every level are raw reference indices. Keeping that coordinate
// system until emission prevents stale fallback slots after a split/merge.
using Cuts = std::vector<uint32_t>;
using Hierarchy = std::vector<Cuts>;

template <class Sample, class Mantissa> class Construction {
    using Reader = Probe<Sample, Mantissa>;
    using Entry = typename Reader::Entry;
    using Complex = typename Reader::Complex;
    using Table = typename Reader::Table;
    using Transform = typename Reader::Transform;
    using Orbit = PerturbationResults<uint32_t, Sample, PerturbExtras::Disable>;
    const Orbit &m_Orbit;
    LAParametersRuntime<Sample> m_Parameters;
    Hierarchy m_Native;
    std::set<uint32_t> m_Hot;

    Complex
    Read(uint32_t i) const
    {
        const auto &z = m_Orbit.GetOrbitData()[i];
        return Complex{z.x, z.y};
    }

    Entry
    Raw(uint32_t start, uint32_t end) const
    {
        Entry row(m_Parameters, Read(start));
        for (uint32_t i = start + 1; i < end; ++i)
            row = row.Step(m_Parameters, Read(i));
        return row;
    }

public:
    Construction(const Orbit &orbit,
                 Table &native,
                 const LAParameters &parameters,
                 const Panel<Sample, Mantissa> &train)
        : m_Orbit(orbit), m_Parameters(parameters)
    {
        for (uint32_t s = 0; s < native.GetLAStageCount(); ++s) {
            const auto &stage = native.GetLAStages()[s];
            Cuts cuts{0};
            for (uint32_t j = 0; j < stage.MacroItCount; ++j) {
                const auto &row = native.GetLAs()[stage.LAIndex + j];
                const auto fallback = row.LAi.NextStageLAIndex;
                ASSERT_EQ(cuts.back(), s ? m_Native.back().at(fallback) : fallback);
                ASSERT_TRUE(row.LAi.StepLength > 0);
                cuts.push_back(cuts.back() + row.LAi.StepLength);
            }
            ASSERT_EQ(cuts.back(), orbit.GetCountOrbitEntries() - 1);
            m_Native.push_back(std::move(cuts));
        }
        for (const auto &pixel : train.Baseline()) {
            if (pixel.m_Stages.size() == m_Native.size() && pixel.m_Stages.back().m_Failed)
                m_Hot.insert(pixel.m_Stages.back().m_RejectedSlot);
        }
    }

    // Change only the parenthesization of one return. The AT radius
    // and eligibility must be derived again from the new coefficients.
    Entry
    Tree(uint32_t start, uint32_t end) const
    {
        if (end - start == 1)
            return Raw(start, end);
        const auto mid = start + (end - start) / 2;
        return Tree(start, mid).Composite(m_Parameters, Tree(mid, end));
    }

    // Move only cuts interior to their existing parent. The sentinel,
    // all parent boundaries and both row counts are invariant.
    Hierarchy
    Shift(int distance) const
    {
        auto cuts = m_Native;
        auto &base = cuts.front();
        for (size_t j = 1; j + 1 < base.size(); ++j) {
            if (std::binary_search(cuts[1].begin(), cuts[1].end(), base[j]))
                continue;
            const int64_t candidate = static_cast<int64_t>(base[j]) + distance;
            if (base[j - 1] < candidate && candidate < base[j + 1])
                base[j] = static_cast<uint32_t>(candidate);
        }
        return cuts;
    }

    // Pay for each split at a training rejection by merging two cold
    // children of the same parent. No decisions see holdout inputs.
    Hierarchy
    Exchange() const
    {
        auto cuts = m_Native;
        const auto &base = m_Native[0];
        for (const auto j : m_Hot) {
            if (base[j + 1] - base[j] < 2)
                continue;
            const auto end = std::upper_bound(cuts[1].begin(), cuts[1].end(), base[j]);
            const auto first = std::lower_bound(base.begin(), base.end(), *(end - 1)) - base.begin();
            for (size_t k = first + 1; base[k] < *end; ++k) {
                if (m_Hot.contains(static_cast<uint32_t>(k)) ||
                    m_Hot.contains(static_cast<uint32_t>(k - 1)) || cuts[0][k] != base[k])
                    continue;
                cuts[0][k] = 0;
                cuts[0].push_back(base[j] + (base[j + 1] - base[j]) / 2);
                break;
            }
        }
        auto &result = cuts[0];
        result.erase(std::remove(result.begin() + 1, result.end(), 0u), result.end());
        std::sort(result.begin(), result.end());
        return cuts;
    }

    // Small, exact resource-constrained paths around rejection sites.
    // A two-row window spans the rejected child and its right sibling.
    // Edges include every raw cut within four updates of their old cut.
    // The additive proxy penalizes an offset rejection by the raw work
    // that would replace the row. It makes no claim about the future dz.
    Hierarchy
    Optimize(const Panel<Sample, Mantissa> &train) const
    {
        auto cuts = m_Native;
        auto &base = cuts[0];
        size_t next = 0;
        for (const auto j : m_Hot) {
            if (j < next || j + 2 >= base.size() ||
                std::binary_search(cuts[1].begin(), cuts[1].end(), base[j + 1]))
                continue;
            const auto lo = base[j], mid = base[j + 1], hi = base[j + 2];
            auto price = [&](uint32_t start, uint32_t end) {
                const auto row = Raw(start, end);
                uint64_t cost = 0;
                for (const auto &dc : train.Points()) {
                    cost += FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC)
                                ? 27ull + 246ull * (end - start)
                                : 170ull;
                }
                return cost;
            };
            auto best = price(lo, mid) + price(mid, hi);
            constexpr uint32_t radius = 4;
            for (auto slot = std::max(lo + 1, mid - std::min(mid, radius));
                 slot < hi && slot <= mid + radius;
                 ++slot) {
                const auto value = price(lo, slot) + price(slot, hi);
                if (value < best) {
                    best = value;
                    base[j + 1] = slot;
                }
            }
            next = j + 2;
        }
        return cuts;
    }

    Hierarchy
    Regroup(size_t fanout, uint32_t width) const
    {
        Hierarchy result{m_Native.front()};
        if (width) {
            auto &base = result.front();
            const auto last = base.back();
            base = {0};
            while (base.back() < last)
                base.push_back(std::min(last, base.back() + width));
        }
        while (result.back().size() > 2) {
            const auto &fine = result.back();
            Cuts coarse{0};
            for (size_t j = fanout; j + 1 < fine.size(); j += fanout)
                coarse.push_back(fine[j]);
            coarse.push_back(fine.back());
            result.push_back(std::move(coarse));
        }
        return result;
    }

    Hierarchy
    Drop() const
    {
        auto cuts = m_Native;
        cuts.erase(cuts.begin() + 1);
        return cuts;
    }

    // Add child cuts only at training rejections. The selective version
    // transplants just the grid's interior boundaries inside the affected
    // Stage 1 parents, so no changed row can cross a preserved parent.
    Hierarchy
    Refine(uint32_t parts, uint32_t width, const Table *grid) const
    {
        auto result = m_Native;
        const auto &base = m_Native.front();
        Cuts fine{0};
        if (grid) {
            const auto &parent = m_Native.at(1);
            std::set<size_t> regions;
            for (const auto j : m_Hot)
                regions.insert(std::upper_bound(parent.begin(), parent.end(), base[j]) - parent.begin());
            Cuts proposed{0};
            const auto &stage = grid->GetLAStages()[0];
            for (uint32_t j = 0; j < stage.MacroItCount; ++j)
                proposed.push_back(proposed.back() + grid->GetLAs()[stage.LAIndex + j].LAi.StepLength);
            ASSERT_EQ(proposed.back(), base.back());
            for (size_t j = 1; j < parent.size(); ++j) {
                const auto &source = regions.contains(j) ? proposed : base;
                fine.insert(fine.end(),
                            std::upper_bound(source.begin(), source.end(), parent[j - 1]),
                            std::lower_bound(source.begin(), source.end(), parent[j]));
                fine.push_back(parent[j]);
            }
        } else {
            for (uint32_t j = 0; j + 1 < base.size(); ++j) {
                const uint32_t length = base[j + 1] - base[j];
                if (width) {
                    for (uint32_t k = width; k < length; k += width)
                        fine.push_back(base[j] + k);
                } else if (m_Hot.contains(j)) {
                    const auto pieces = std::min(parts, length);
                    for (uint32_t k = 1; k < pieces; ++k)
                        fine.push_back(base[j] + uint64_t{k} * length / pieces);
                }
                fine.push_back(base[j + 1]);
            }
        }
        if (width)
            result.insert(result.begin(), std::move(fine));
        else
            result.front() = std::move(fine);
        return result;
    }

    // Rebuild from actual orbit samples with native Step and Composite,
    // including the junction restrictions. Construction minima are dead
    // once the cuts are fixed. The terminal entry supplies only its Ref.
    void
    Emit(const Hierarchy &cuts, Table &table, Table *preserve) const
    {
        auto &stages = table.GetLAStages();
        auto &rows = table.GetLAs();
        size_t size = 0;
        for (const auto &level : cuts)
            size += level.size();
        stages.MutableResize(cuts.size());
        rows.MutableResize(size);
        uint32_t cursor = 0;
        for (size_t s = 0; s < cuts.size(); ++s) {
            auto &stage = stages[s];
            stage.LAIndex = cursor;
            stage.MacroItCount = static_cast<uint32_t>(cuts[s].size() - 1);
            uint32_t child = 0;
            ASSERT_EQ(cuts[s].front(), 0u);
            ASSERT_EQ(cuts[s].back(), m_Orbit.GetCountOrbitEntries() - 1);
            for (uint32_t j = 0; j < stage.MacroItCount; ++j) {
                const auto start = cuts[s][j], end = cuts[s][j + 1];
                ASSERT_TRUE(start < end);
                const auto fallback = s ? child : start;
                Entry row;
                if (s == 0) {
                    row = Raw(start, end);
                } else if (preserve) {
                    // A finer fallback must leave every old rounding decision
                    // intact. Only the fallback slot changes at old Stage 0.
                    const auto &old = preserve->GetLAStages()[s - 1];
                    row = Entry(preserve->GetLAs()[old.LAIndex + j], {});
                    const auto &fine = cuts[s - 1];
                    ASSERT_EQ(fine[child], start);
                    while (fine[child] < end)
                        ++child;
                    ASSERT_EQ(fine[child], end);
                    ASSERT_EQ(row.LAi.StepLength, end - start);
                } else {
                    const auto &fine = cuts[s - 1];
                    ASSERT_EQ(fine[child], start);
                    const auto lower = stages[s - 1].LAIndex;
                    row = Entry(rows[lower + child++], {});
                    while (fine[child] < end) {
                        row = row.Composite(m_Parameters, Entry(rows[lower + child++], {}));
                    }
                    ASSERT_EQ(fine[child], end);
                }
                row.LAi = {end - start, fallback};
                rows[cursor++] = row;
            }
            stage.LAThresholdC = rows[stage.LAIndex].LAThresholdC;
            rows[cursor++] = Entry(m_Parameters, Read(cuts[s].back()));
        }
        ASSERT_EQ(cursor, size);
    }

    // Preserve the renderer's AT usability and per-pixel admission tests.
    // Trying a shorter return never bypasses either test.
    std::optional<Transform>
    Select(Table &table, bool partial) const
    {
        uint32_t origin = 0;
        return Select(table, partial, origin);
    }

    // Distinct stages can have equal lengths and different rounded coefficients.
    std::optional<Transform>
    Select(Table &table, bool partial, uint32_t &origin) const
    {
        auto radius = m_Orbit.GetMaxRadius() * m_Orbit.GetMaxRadius();
        HdrReduce(radius);
        for (size_t s = table.GetLAStages().GetSize(); s > 0; --s) {
            const auto &stage = table.GetLAStages()[s - 1];
            if (partial && stage.MacroItCount == 1)
                continue;
            auto &row = table.GetLAs()[stage.LAIndex];
            Transform at;
            row.CreateAT(at, table.GetLAs()[stage.LAIndex + 1], false, stage.LAThresholdC);
            at.StepLength = row.LAi.StepLength;
            if (at.Usable(radius)) {
                origin = stage.LAIndex;
                return at;
            }
        }
        return std::nullopt;
    }
};

// Signed binary exponents, in construction order followed by the two
// independent runtime admission scales. Names identify configurations
// across precision modes even when native row counts differ.
struct TableSetting {
    int m_First, m_Upper, m_Z, m_C;

    LAParameters
    Parameters(LAParameters settings) const
    {
        settings.AdjustStage0PeriodDetectionThreshold2Exponent(
            m_First - settings.GetStage0PeriodDetectionThreshold2Exp());
        settings.AdjustPeriodDetectionThreshold2Exponent(m_Upper -
                                                         settings.GetPeriodDetectionThreshold2Exp());
        settings.AdjustLAThresholdScaleExponent(m_Z - settings.GetLAThresholdScaleExp());
        settings.AdjustLAThresholdCScaleExponent(m_C - settings.GetLAThresholdCScaleExp());
        return settings;
    }

    std::string
    Name() const
    {
        return "g" + std::to_string(m_First) + std::to_string(m_Upper) + std::to_string(m_Z) +
               std::to_string(m_C);
    }
};

// Paired exponent sweep. Every row policy, including asymmetric and
// frozen-AT controls, is constructed from this same reference. The .balance
// stream uses count+1, reserving zero for an unfinished scalar suffix.
enum class BalanceMode { Sweep, Complete, Center, Reset };

template <class Sample, class M>
void
CaptureBalance(size_t view, const std::string &format, BalanceMode mode)
{
    const bool reset = mode == BalanceMode::Reset;
    const bool finish = mode == BalanceMode::Complete;
    const bool center = mode == BalanceMode::Center;
    using Table = typename Probe<Sample, M>::Table;
    using Complex = typename Probe<Sample, M>::Complex;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    fractal.GetLAParameters() = LAParameters{};
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess(fractal.GetPtz().GetPtX(), fractal.GetPtz().GetPtY());
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         Sample,
                                                         M,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::IncludeLAv3>(
            fractal.GetPtz());
    ASSERT_TRUE(orbit && orbit->GetLaReference());
    auto &native = *orbit->GetLaReference();
    const auto radius = orbit->GetMaxRadius();
    Table old{LAParameters{}, AddPointOptions::DontSave, L"", L""};
    old.GenerateApproximationData(*orbit, radius, false);
    ASSERT_TRUE(old.IsValid() && native.IsValid());
    const auto file =
        RenderTests::OutputDirectory() / ((reset    ? "reset-"
                                           : center ? "center-"
                                           : finish ? "complete-"
                                                    : "sweep-") +
                                          std::to_string(view) + "-" + format + ".balance");
    std::ofstream out(file);
    std::ofstream evidence;
    if (reset)
        evidence.open(file.string() + ".events");
    const auto cap = fractal.GetNumIterations<uint32_t>();
    const uint32_t tail = finish ? cap : 32768;
    out << "balance2 " << view << ' ' << format << ' ' << cap << ' ' << tail << ' '
        << orbit->GetCountOrbitEntries() << '\n';
    for (uint32_t aa : {1u, 4u}) {
        if (aa == 4 && view != 14)
            continue;
        // Separate central stress from the two viewport samples. The long
        // View 25 cases are run as dedicated jobs, with the original fuel.
        Panel<Sample, M> train(fractal, *orbit, aa, reset ? "resetTrain" : "balanceTrain", view);
        Panel<Sample, M> test(fractal,
                              *orbit,
                              aa,
                              reset    ? "resetTest"
                              : center ? "centerStress"
                                       : "balanceTest",
                              view);
        Construction<Sample, M> builder(
            *orbit, native, FractalShark::LAv3::ConstructionParameters(LAParameters{}), train);
        const auto run = [&](const std::string &policy, Table &rows, Table &init, bool control) {
            uint32_t origin = 0;
            auto at = builder.Select(init, policy == "short", origin);
            if (at && policy == "tree") {
                auto row = builder.Tree(0, at->StepLength);
                auto alternate = *at;
                row.CreateAT(alternate, init.GetLAs()[origin + 1], false, at->ThresholdC);
                alternate.StepLength = at->StepLength;
                auto sq = radius * radius;
                HdrReduce(sq);
                if (alternate.Usable(sq))
                    at = alternate;
            }
            const bool disabled = policy == "off";
            if (disabled)
                at.reset();
            Complex z{}, b{};
            if (at) {
                z = init.GetLAs()[origin + 1].getRef();
                b = init.GetLAs()[origin].CCoeff;
            }
            const auto bytes = rows.GetLAs().GetSize() * sizeof(rows.GetLAs()[0]) +
                               rows.GetLAStages().GetSize() * sizeof(rows.GetLAStages()[0]);
            for (auto *panel : {&train, &test}) {
                if (center && panel == &train)
                    continue;
                panel->SetTailLimit(tail);
                const bool replay = policy == "cycle" || policy == "each" || policy == "delayed" ||
                                    policy == "noAT" || policy == "heavy" || policy == "fixed";
                if (reset) {
                    panel->m_Aa = aa;
                    panel->m_Policy = policy;
                    panel->m_Train = panel == &train;
                    panel->m_Evidence = &evidence;
                    panel->m_TransformTrace = (view == 28 || view == 14) && !replay;
                }
                out << aa << ' ' << policy << ' '
                    << (center            ? "center"
                        : panel == &train ? "train"
                                          : "test")
                    << ' ' << bytes << ' ' << (at ? at->StepLength : 0) << ' ' << panel->Warps();
                panel->Balance(rows,
                               init,
                               at ? &*at : nullptr,
                               disabled,
                               policy.starts_with("factor"),
                               replay,
                               z,
                               b,
                               control,
                               out);
            }
        };
        run("v3", native, native, true);
        run("cycle", native, native, false);
        if (reset) {
            for (const auto &policy : {"delayed", "noAT", "heavy", "fixed", "each"})
                run(policy, native, native, false);
            if (view == 28 || view == 14) {
                run("v2at", native, old, false);
                run("short", native, native, false);
                run("tree", native, native, false);
                run("off", native, native, false);
            }
            evidence.flush();
            ASSERT_TRUE(evidence.good());
            continue;
        }
        run("v2", old, old, true);
        if (!finish && !center) {
            run("v2at", native, old, false);
            run("factor", native, native, false);
            run("off", native, native, false);
            run("short", native, native, false);
            run("tree", native, native, false);
            const auto knobs = FractalShark::LAv3::ConstructionParameters(LAParameters{});
            const Construction<Sample, M> trained(*orbit, native, knobs, train);
            for (bool finer : {true, false}) {
                Table custom{knobs, AddPointOptions::DontSave, L"", L""};
                const auto cuts = finer ? trained.Refine(2, 0, nullptr) : trained.Regroup(8, 0);
                builder.Emit(cuts, custom, nullptr);
                run(finer ? "split" : "fan8", custom, native, false);
            }
        }
        for (int g : {3, 2}) {
            auto &base = g == 3 ? native : old;
            const auto settings =
                g == 3 ? FractalShark::LAv3::ConstructionParameters(LAParameters{}) : LAParameters{};
            const auto build = [&](int p, int q) {
                auto tuned = settings;
                tuned.AdjustLAThresholdScaleExponent(p - settings.GetLAThresholdScaleExp());
                tuned.AdjustLAThresholdCScaleExponent(q - settings.GetLAThresholdCScaleExp());
                Table changed{tuned, AddPointOptions::DontSave, L"", L""};
                changed.GenerateApproximationData(*orbit, radius, false);
                ASSERT_TRUE(changed.IsValid());
                const auto id = std::to_string(g) + "-" + std::to_string(-p);
                if (p != q) {
                    run("axis" + id + "-" + std::to_string(-q), changed, base, false);
                    return;
                }
                run("key" + id, changed, changed, true);
                if (!finish && !center) {
                    run("row" + id, changed, base, false);
                    run("at" + id, base, changed, false);
                    if (g == 3 && p >= -22 && p % 2 == 0)
                        run("cross" + id, changed, old, false);
                    if (g == 3 && (p == -20 || p == -16)) {
                        run("factor" + id, changed, changed, false);
                        // Keep the transform fixed. Restore both gates on
                        // longer rows, then restore all composite gates.
                        // Row-local C checks still apply after a reset.
                        ASSERT_EQ(changed.GetLAStageCount(), base.GetLAStageCount());
                        for (bool rawOnly : {false, true}) {
                            for (uint32_t s = 0; s < changed.GetLAStageCount(); ++s) {
                                auto &stage = changed.GetLAStages()[s];
                                const auto &other = base.GetLAStages()[s];
                                ASSERT_EQ(stage.MacroItCount, other.MacroItCount);
                                for (uint32_t j = 0; j < stage.MacroItCount; ++j) {
                                    auto &row = changed.GetLAs()[stage.LAIndex + j];
                                    const auto &prev = base.GetLAs()[other.LAIndex + j];
                                    ASSERT_EQ(row.LAi.StepLength, prev.LAi.StepLength);
                                    constexpr uint32_t ShortRow = 8;
                                    if (row.LAi.StepLength > ShortRow || (rawOnly && s != 0)) {
                                        row.LAThreshold = prev.LAThreshold;
                                        row.LAThresholdC = prev.LAThresholdC;
                                    }
                                }
                                stage.LAThresholdC = changed.GetLAs()[stage.LAIndex].LAThresholdC;
                            }
                            run((rawOnly ? "raw8-" : "len8-") + id, changed, base, false);
                        }
                    }
                }
            };
            for (int exponent = -28; exponent <= -12; ++exponent) {
                // Complete the HDR sweep at both viewport edges. Limit
                // additional controls to the two predeclared widened gates.
                const bool shortList = center || (finish && (g == 2 || std::is_same_v<Sample, M>));
                if (exponent == -24 || (shortList && exponent != -20 && exponent != -16))
                    continue;
                build(exponent, exponent);
            }
            if (!finish && !center && g == 3)
                for (int exponent : {-22, -20, -18, -16, -14, -12}) {
                    build(exponent, -24);
                    build(-24, exponent);
                }
        }
    }
    ASSERT_TRUE(out.good());
}

void
BalanceView(size_t view)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    CaptureBalance<HDRFloat<float>, float>(view, "hdr32", BalanceMode::Sweep);
    CaptureBalance<HDRFloat<double>, double>(view, "hdr64", BalanceMode::Sweep);
}

} // namespace

// Each opt-in capture is sequential across formats and panels. Balance
// uses at most sixteen lane workers including the calling thread.
TEST(LAv3ResetControls)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    for (size_t view : {28u, 5u, 14u}) {
        CaptureBalance<HDRFloat<float>, float>(view, "hdr32", BalanceMode::Reset);
        CaptureBalance<HDRFloat<double>, double>(view, "hdr64", BalanceMode::Reset);
    }
}

TEST(LAv3Reset25)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    CaptureBalance<HDRFloat<float>, float>(25, "hdr32", BalanceMode::Reset);
    CaptureBalance<HDRFloat<double>, double>(25, "hdr64", BalanceMode::Reset);
    CaptureBalance<float, float>(25, "fp32", BalanceMode::Reset);
    CaptureBalance<double, double>(25, "fp64", BalanceMode::Reset);
}

TEST(LAv3Balance5) { BalanceView(5); }
TEST(LAv3Balance14) { BalanceView(14); }
TEST(LAv3Balance28) { BalanceView(28); }
TEST(LAv3Balance25) { BalanceView(25); }

// Direct recurrence on precisely the same grid as the timing panels. Zero
// encodes an unfinished lane, including a budget exhausted before escape.
void
BalanceDirect(size_t view)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    const auto cap = fractal.GetNumIterations<uint32_t>();
    const auto bits = std::max<uint64_t>(256, fractal.GetPtz().GetMinX().precisionInBits() + 64);
    // Twelve million direct updates cover many exterior View 28
    // samples and still place a useful lower bound on long-lived lanes.
    const auto limit = view == 14 ? 1024u : view == 28 ? 12'000'000u : cap;
    std::ofstream out(RenderTests::OutputDirectory() / ("balance-" + std::to_string(view) + ".direct"));
    for (uint32_t aa : {1u, 4u}) {
        if (aa == 4 && view != 14)
            continue;
        const auto columns = (fractal.GetRenderWidth() * aa + 15) / 16;
        const auto bands = fractal.GetRenderHeight() * aa / 2;
        for (bool train : {true, false}) {
            std::vector<std::pair<size_t, size_t>> points;
            BalanceWarps(view, train, columns, bands, [&](size_t col, size_t band) {
                for (size_t lane = 0; lane < 32; ++lane)
                    points.emplace_back(col * 16 + lane % 16, band * 2 + lane / 16);
            });
            for (const auto precision : {bits, bits + 192}) {
                const auto counts = ReplayDirect(fractal, aa, points, precision, cap, limit);
                out << view << ' ' << aa << ' ' << (train ? "train" : "test") << ' ' << cap << ' '
                    << limit << ' ' << precision;
                for (size_t i = 0; i < points.size(); ++i)
                    out << ' ' << points[i].first << ' ' << points[i].second << ' ' << counts[i];
                out << std::endl;
                ASSERT_TRUE(out.good());
            }
        }
    }
}

TEST(LAv3BalanceDirect)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        for (size_t view : {5, 25, 28, 14})
            BalanceDirect(view);
}

TEST(LAv3BalancePlain)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces) {
        CaptureBalance<float, float>(25, "fp32", BalanceMode::Sweep);
        CaptureBalance<double, double>(25, "fp64", BalanceMode::Sweep);
    }
}

TEST(LAv3BalanceCenter)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces) {
        CaptureBalance<HDRFloat<float>, float>(25, "hdr32", BalanceMode::Center);
        CaptureBalance<HDRFloat<double>, double>(25, "hdr64", BalanceMode::Center);
    }
}

TEST(LAv3BalanceComplete)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces) {
        CaptureBalance<float, float>(25, "fp32", BalanceMode::Complete);
        CaptureBalance<double, double>(25, "fp64", BalanceMode::Complete);
        CaptureBalance<HDRFloat<float>, float>(25, "hdr32", BalanceMode::Complete);
        CaptureBalance<HDRFloat<double>, double>(25, "hdr64", BalanceMode::Complete);
    }
}

namespace {

enum class Study { Grid, Coverage, Spatial, Search, Refine, Validate };

// Parse only keys produced by the Lean selector. Keep the input directory
// separate from the runner's unique output directory for each invocation.
struct Variant {
    TableSetting m_Setting;
    std::string m_Change;

    std::string
    Name() const
    {
        return m_Setting.Name() + m_Change;
    }
};

std::vector<Variant>
TradeSettings(Study study, const std::string &format)
{
    std::vector<Variant> result;
    std::set<std::string> seen;
    const auto add = [&](Variant v) {
        if (seen.insert(v.Name()).second)
            result.push_back(v);
    };
    if (study == Study::Search) {
        for (int first : {-3, -2, -4})
            for (int upper = -6; upper <= -1; ++upper)
                for (int scale : {-24, -25, -26, -28, -30})
                    add({{first, upper, scale, scale}, {}});
        return result;
    }
    const bool refining = study == Study::Refine;
    if (!refining)
        add({{-3, -6, -24, -24}, {}});
    for (const std::string source : {"hdr32", "hdr64"}) {
        if (refining && source != format)
            continue;
        const auto file = (refining ? "search-" : "refine-") + source + "-sample.choices";
        std::ifstream input(std::filesystem::path(TestFramework::CurrentOptions().OutputDirectory) /
                            file);
        ASSERT_TRUE(input.good());
        std::set<std::string> selected;
        std::string key;
        while (input >> key) {
            std::istringstream parse(key);
            char tag{};
            TableSetting s{};
            parse >> tag >> s.m_First >> s.m_Upper >> s.m_Z >> s.m_C;
            ASSERT_TRUE(!parse.fail() && tag == 'g' && s.m_First >= -4 && s.m_First <= -2 &&
                        s.m_Upper >= -6 && s.m_Upper <= -1 && s.m_Z >= -32 && s.m_Z <= -24 &&
                        s.m_C >= -32 && s.m_C <= -24);
            std::string suffix;
            parse >> suffix;
            const std::set<std::string> changes{"split", "gain", "fan", "cap2", "cap10"};
            ASSERT_TRUE((suffix.empty() || (!refining && changes.contains(suffix))) &&
                        key == s.Name() + suffix && selected.insert(key).second);
            if (refining) {
                // Independent z and c tightening, with a matched period grid.
                for (int shift : {1, 2}) {
                    auto z = s, c = s;
                    z.m_Z -= shift;
                    c.m_C -= shift;
                    add({z, {}});
                    add({c, {}});
                }
                for (const auto &change : changes)
                    add({s, change});
            } else {
                add({s, suffix});
            }
        }
        ASSERT_TRUE(input.eof() && selected.size() == 6);
    }
    return result;
}

std::string
StudyName(Study study)
{
    switch (study) {
        case Study::Search:
            return "search-";
        case Study::Refine:
            return "refine-";
        case Study::Validate:
            return "validate-";
        case Study::Spatial:
            return "spatial-";
        default:
            return "construction-";
    }
}

// Native construction fixtures use the same uncompressed, periodic reference and
// worker partitioning as the renderer. No rendering or GPU timing is involved.
template <class Sample, class Mantissa>
void
CaptureConstruction(size_t view, const std::string &format, Study study)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    LAParameters parameters;
    parameters.SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
    fractal.GetLAParameters() = parameters;
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2},
                          (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2});
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         Sample,
                                                         Mantissa,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::IncludeLAv2>(
            fractal.GetPtz());
    ASSERT_TRUE(orbit != nullptr);
    auto *native = orbit->GetLaReference();
    ASSERT_TRUE(native && native->IsValid() && native->ValidateTables());
    const auto path =
        RenderTests::OutputDirectory() / (StudyName(study) + std::to_string(view) + "-" + format);
    std::ofstream output(path.string() + ".txt");
    output << view << ' ' << format << ' ' << fractal.GetNumIterations<uint32_t>() << ' '
           << orbit->GetCountOrbitEntries() << ' ' << orbit->GetPeriodMaybeZero() << ' '
           << native->GetLAs().GetSize() << ' ' << native->GetLAStageCount() << std::endl;
    native->WriteMetadata(output);
    for (uint32_t s = 0; s < native->GetLAStageCount(); ++s) {
        const auto &stage = native->GetLAStages()[s];
        output << stage.MacroItCount << ' ' << native->GetLAs()[stage.LAIndex].LAi.StepLength << '\n';
    }
    // Preserve the complete native inputs for local audit. Binary objects are
    // build-local snapshots, never cache files. Metadata records the ABI sizes.
    const auto &rows = native->GetLAs();
    const auto &stages = native->GetLAStages();
    std::ofstream binary(path.string() + ".bin", std::ios::binary);
    const auto save = [&](const auto *ptr, size_t count) {
        output << sizeof(*ptr) << ' ' << count << '\n';
        binary.write(reinterpret_cast<const char *>(ptr), sizeof(*ptr) * count);
    };
    save(orbit->GetOrbitData(), orbit->GetCountOrbitEntries());
    save(stages.GetData(), stages.GetSize());
    save(rows.GetData(), rows.GetSize());
    binary.close();
    ASSERT_TRUE(binary.good());
    ASSERT_TRUE(output.good());

    using Experiment = Probe<Sample, Mantissa>;
    using Table = typename Experiment::Table;
    using Transform = typename Experiment::Transform;
    std::ofstream records(path.string() + ".dat"), counts(path.string() + ".counts"), evidence;
    if (study == Study::Coverage)
        evidence.open(path.string() + ".evidence");
    for (uint32_t aa : {1u, 4u}) {
        if (aa != 1 && view != 14)
            continue;
        Panel<Sample, Mantissa> train(fractal, *orbit, aa, "train", view),
            test(fractal, *orbit, aa, "test", view);
        const auto run = [&](const std::string &name,
                             Table &table,
                             Table &initial,
                             const Transform *at,
                             auto &panel,
                             const std::string &split) {
            counts << aa << ' ' << name << ' ' << split;
            const auto w = panel.Run(table, initial, at, counts);
            records << view << ' ' << format << ' ' << aa << ' ' << name << ' ' << split << ' '
                    << table.GetLAs().GetSize() << ' ' << sizeof(rows[0]) << ' '
                    << table.GetLAStages().GetSize() << ' ' << sizeof(stages[0]) << ' ' << panel.Warps()
                    << ' ' << panel.Pixels() << ' ' << w.m_At << ' ' << w.m_Stages << ' ' << w.m_Gates
                    << ' ' << w.m_Prepares << ' ' << w.m_Deliveries << ' ' << w.m_Fallbacks << ' '
                    << w.m_Passes << ' ' << w.m_Workspaces << ' ' << w.m_Attempts << ' ' << w.m_Rebases
                    << ' ' << w.m_Handoff << ' ' << w.m_Changed << ' ' << w.m_CapChanged << ' '
                    << w.m_MaxDifference << ' ' << w.m_Open << ' ' << w.m_Unpaired << ' ' << w.m_Upper
                    << ' ' << w.m_PairedGain << ' ' << w.m_PairedLoss << std::endl;
        };
        const auto evaluate =
            [&](const std::string &name, Table &table, Table &initial, const Transform *at) {
                run(name, table, initial, at, train, "train");
                run(name, table, initial, at, test, "test");
            };
        if (study == Study::Search || study == Study::Refine || study == Study::Validate) {
            const bool validating = study == Study::Validate;
            // Both discovery and held-out data are fully replayed. The
            // expensive center warps and the scan lines get separate rows.
            const std::string split = validating ? "holdout" : "sample";
            Panel<Sample, Mantissa> sample(fractal, *orbit, aa, split, view);
            Panel<Sample, Mantissa> center(fractal, *orbit, aa, "center", view);
            Panel<Sample, Mantissa> scan(fractal, *orbit, aa, validating ? "cross" : "scan", view);
            std::ofstream resets(path.string() + ".resets");
            const auto measure = [&](const std::string &key, Table &table, uint32_t laLimit) {
                sample.SetLaLimit(laLimit);
                center.SetLaLimit(laLimit);
                scan.SetLaLimit(laLimit);
                run(key, table, *native, nullptr, sample, split);
                resets << key << ' ' << sample.LaResets();
                if (validating) {
                    run(key, table, *native, nullptr, center, "center");
                    resets << ' ' << center.LaResets();
                }
                resets << std::endl;
                run(key, table, *native, nullptr, scan, "scan");
                ASSERT_TRUE(records.good() && counts.good() && resets.good());
            };
            measure("native", *native, UINT32_MAX);
            std::ofstream training(path.string() + ".train");
            for (const auto &v : TradeSettings(study, format)) {
                const auto settings = v.m_Setting.Parameters(parameters);
                Table table{settings, AddPointOptions::DontSave, L"", L""};
                table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                ASSERT_TRUE(table.IsValid() && table.ValidateTables());
                if (v.m_Change.empty() || v.m_Change.starts_with("cap")) {
                    // Native reference has one extra terminal entry.
                    const auto period = static_cast<uint32_t>(orbit->GetCountOrbitEntries() - 1);
                    const auto limit = v.m_Change == "cap2"    ? 2 * period
                                       : v.m_Change == "cap10" ? 10 * period
                                                               : UINT32_MAX;
                    measure(v.Name(), table, limit);
                    continue;
                }
                // Relearn only on the historical three training warps of
                // the target format. No count from validation enters here.
                Panel<Sample, Mantissa> profile(fractal, *orbit, aa, "train", view);
                profile.LearnGain();
                training << v.Name();
                profile.Run(table, *native, nullptr, training);
                if (v.m_Change == "gain") {
                    // Halve the prepared-input limit of the highest-gain
                    // accepted row in each training lane. Never mutate the
                    // origin's offset gate or halve the same row twice.
                    std::set<uint32_t> hot;
                    for (const auto &pixel : profile.Baseline())
                        if (pixel.m_MaxGain > 0)
                            hot.insert(pixel.m_GainRow);
                    for (auto slot : hot) {
                        auto &gate = table.GetLAs()[slot].LAThreshold;
                        gate = gate * Sample{0.5};
                        HdrReduce(gate);
                    }
                    measure(v.Name(), table, UINT32_MAX);
                } else {
                    const Construction<Sample, Mantissa> builder(*orbit, table, settings, profile);
                    Table custom{settings, AddPointOptions::DontSave, L"", L""};
                    const auto cuts =
                        v.m_Change == "split" ? builder.Refine(2, 0, nullptr) : builder.Regroup(8, 0);
                    builder.Emit(cuts, custom, nullptr);
                    measure(v.Name(), custom, UINT32_MAX);
                }
            }
            continue;
        }
        if (study != Study::Grid) {
            std::ofstream training(path.string() + ".train", std::ios::app);
            train.Run(*native, *native, nullptr, training);
            const Construction<Sample, Mantissa> builder(*orbit, *native, parameters, train);
            const auto at = builder.Select(*native, false);
            auto settings = parameters;
            settings.AdjustStage0PeriodDetectionThreshold2Exponent(
                -3 - settings.GetStage0PeriodDetectionThreshold2Exp());
            settings.AdjustPeriodDetectionThreshold2Exponent(-6 -
                                                             settings.GetPeriodDetectionThreshold2Exp());
            Table grid{settings, AddPointOptions::DontSave, L"", L""};
            grid.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
            ASSERT_TRUE(grid.IsValid() && grid.ValidateTables());
            // Both studies must exercise the same candidate list, training, and AT choice.
            Panel<Sample, Mantissa> scans(fractal, *orbit, aa, "scan", view);
            Panel<Sample, Mantissa> wide(fractal, *orbit, aa, "cycles", view);
            Panel<Sample, Mantissa> repeat(fractal, *orbit, aa, "repeat", view);
            Panel<Sample, Mantissa> edge(fractal, *orbit, aa, "edge", view);
            Panel<Sample, Mantissa> interior(fractal, *orbit, aa, "interior", view);
            const auto compare = [&](const std::string &name, Table &table) {
                if (study == Study::Spatial) {
                    run(name, table, *native, nullptr, scans, "scan");
                    // Price combined options on identical 512-warp traces. View 25 has no AT.
                    if (view != 25 &&
                        (name == "native" || name == "grid-3-6-fixed" || name == "fallback2"))
                        run(name, table, *native, nullptr, wide, "cycles");
                    return;
                }
                const auto check = [&](auto &panel, const std::string &split) {
                    run(name, table, *native, nullptr, panel, split);
                    if (name == "native")
                        panel.ScreenCycles(*native, at, 0, nullptr);
                    evidence << aa << ' ' << name << ' ' << split;
                    panel.Evidence(fractal, aa, evidence);
                };
                check(repeat, "repeat");
                check(edge, "edge");
                check(interior, "interior");
            };
            compare("native", *native);
            compare("grid-3-6-fixed", grid);
            const auto refine = [&](const std::string &name, const Hierarchy &cuts, Table *original) {
                Table table{parameters, AddPointOptions::DontSave, L"", L""};
                builder.Emit(cuts, table, original);
                compare(name, table);
            };
            for (uint32_t k : {2u, 4u})
                refine("split" + std::to_string(k), builder.Refine(k, 0, nullptr), nullptr);
            refine("selective", builder.Refine(0, 0, &grid), nullptr);
            for (uint32_t k : {2u, 4u, 8u})
                refine("fallback" + std::to_string(k), builder.Refine(0, k, nullptr), native);
            if (study == Study::Spatial)
                continue;
            // Keep this independent of the table ranking. Most samples
            // leave AT very early. Only arm comparisons after a short
            // unmodified loop, retaining the native transform throughout.
            if (view != 25) {
                constexpr uint32_t warmup = 256;
                run("native", *native, *native, nullptr, wide, "cycles");
                evidence << aa << " native cycles " << warmup;
                wide.ScreenCycles(*native, at, warmup, &evidence);
                evidence << std::endl;
                ASSERT_TRUE(evidence.good());
            }
            continue;
        }
        evaluate("native", *native, *native, nullptr);
        test.CheckDirect(fractal, aa, output);
        if (view == 5) {
            Panel<Sample, Mantissa> legacy(fractal, *orbit, aa, "legacy", view);
            run("native", *native, *native, nullptr, legacy, "legacy");
        }
        const Construction<Sample, Mantissa> builder(*orbit, *native, parameters, train);
        const auto custom = [&](const std::string &name, const Hierarchy &cuts) {
            Table table{parameters, AddPointOptions::DontSave, L"", L""};
            builder.Emit(cuts, table, nullptr);
            evaluate(name, table, *native, nullptr);
            // A replacement AT must be independently usable. Keep the original
            // transform if the proposed hierarchy supplies no legal successor.
            const auto selected = builder.Select(table, false);
            evaluate(name + "-auto", table, *native, selected ? &*selected : nullptr);
        };
        for (int shift : {-4, -2, -1, 1, 2, 4})
            custom("move" + std::to_string(shift), builder.Shift(shift));
        custom("exchange", builder.Exchange());
        custom("local", builder.Optimize(train));
        custom("drop", builder.Drop());
        for (uint32_t width : {2u, 4u, 8u, 16u})
            custom("fan" + std::to_string(width), builder.Regroup(width, 0));
        for (uint32_t width : {3u, 4u, 5u, 6u, 8u})
            custom("raw" + std::to_string(width), builder.Regroup(8, width));
        const auto partial = builder.Select(*native, true);
        evaluate("partial", *native, *native, partial ? &*partial : nullptr);
        // Period-detection grid. A fresh builder is essential because changing
        // a cut changes all enclosing coefficients and sometimes the AT period.
        for (int first = -9; first <= -3; ++first) {
            for (int upper = -6; upper <= -1; ++upper) {
                auto settings = parameters;
                settings.AdjustStage0PeriodDetectionThreshold2Exponent(
                    first - settings.GetStage0PeriodDetectionThreshold2Exp());
                settings.AdjustPeriodDetectionThreshold2Exponent(
                    upper - settings.GetPeriodDetectionThreshold2Exp());
                Table table{settings, AddPointOptions::DontSave, L"", L""};
                table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                ASSERT_TRUE(table.IsValid() && table.ValidateTables());
                const auto name = "grid" + std::to_string(first) + std::to_string(upper);
                const auto selected = builder.Select(table, false);
                evaluate(name, table, selected ? table : *native, nullptr);
                evaluate(name + "-fixed", table, *native, nullptr);
            }
        }
    }
    records.close();
    counts.close();
    output.close();
    ASSERT_TRUE(records.good() && counts.good() && output.good());
}

// View 25 fits entirely inside binary64's exponent range. Promote
// stored binary words exactly before doing the diagnostic arithmetic.
struct WideZ {
    HighPrecision m_X, m_Y;
    WideZ
    operator+(const WideZ &z) const
    {
        return {m_X + z.m_X, m_Y + z.m_Y};
    }
    WideZ
    operator-(const WideZ &z) const
    {
        return {m_X - z.m_X, m_Y - z.m_Y};
    }
    WideZ
    operator*(const WideZ &z) const
    {
        return {m_X * z.m_X - m_Y * z.m_Y, m_X * z.m_Y + m_Y * z.m_X};
    }
    double
    Magnitude() const
    {
        return std::abs(static_cast<double>(m_X)) + std::abs(static_cast<double>(m_Y));
    }
    template <class Complex>
    static WideZ
    Promote(const Complex &z)
    {
        const auto widen = [](auto x) {
            return HighPrecision{std::ldexp(static_cast<double>(x.getMantissa()), x.getExp())};
        };
        return {widen(z.getRe()), widen(z.getIm())};
    }
};

// First pass keeps the accepted path as compact integer decisions.
// Replay only at the first mismatch, its neighbors and the last safe
// jump. Never save a floating-point trajectory of millions of states.
template <class Mantissa> struct PathReader : Probe<HDRFloat<Mantissa>, Mantissa> {
    using Complex = HDRFloatComplex<Mantissa>;
    using Table = typename Probe<HDRFloat<Mantissa>, Mantissa>::Table;
    std::vector<uint64_t> &m_Path;
    bool m_Record;
    size_t m_Pos{}, m_First{SIZE_MAX}, m_LastSafe{SIZE_MAX}, m_Reset{SIZE_MAX};
    uint32_t m_Truth, m_Slot{}, m_Stage{}, m_Begin{}, m_Length{};
    Complex m_Dz{}, m_Prepared{};
    struct Checkpoint {
        size_t m_Index;
        uint32_t m_Stage, m_Slot, m_Begin, m_Length, m_Base;
        Complex m_Dz, m_Prepared, m_Out, m_Z;
        bool m_Rebase;
    };
    std::vector<Checkpoint> m_Points;
    std::set<size_t> m_Wanted;
    std::ostream *m_Gates{};
    uint32_t m_Level{};

    static double
    Margin(const HDRFloat<Mantissa> &gate, const Complex &value)
    {
        const auto x = value.chebychevNorm();
        return std::ldexp(static_cast<double>(gate.getMantissa()), gate.getExp()) -
               std::ldexp(static_cast<double>(x.getMantissa()), x.getExp());
    }

    bool
    IsLAStageInvalid(uint32_t stage, Complex dc)
    {
        m_Level = stage;
        const bool skip = Probe<HDRFloat<Mantissa>, Mantissa>::IsLAStageInvalid(stage, dc);
        if (skip && m_Gates)
            *m_Gates << "skip " << sizeof(Mantissa) * 8 << ' ' << m_Pos << ' ' << stage << ' '
                     << Margin(this->m_Table.GetLAStages()[stage].LAThresholdC, dc) << '\n';
        return skip;
    }
    auto
    getLA(uint32_t base, Complex dz, const Complex &dc, uint32_t j, uint32_t n, uint32_t cap)
    {
        auto step = Probe<HDRFloat<Mantissa>, Mantissa>::getLA(base, dz, dc, j, n, cap);
        if (step.unusable && m_Gates) {
            const auto &row = this->m_Table.GetLAs()[base + j];
            const bool fits = row.LAi.StepLength <= cap - n;
            const bool prepared = this->m_Trace.m_Stages.back().m_Prepared;
            *m_Gates << "deny " << sizeof(Mantissa) * 8 << ' ' << m_Pos << ' ' << n << ' ' << m_Level
                     << ' ' << j << ' '
                     << (!fits      ? "fuel"
                         : prepared ? "z"
                                    : "c")
                     << ' ' << (prepared ? Margin(row.LAThreshold, step.newDzDeep) : 0) << ' '
                     << Margin(row.LAThresholdC, dc) << '\n';
        }
        return step;
    }
    PathReader(Table &table,
               Table &native,
               PixelTrace &trace,
               std::vector<uint64_t> &path,
               bool record,
               uint32_t truth)
        : Probe<HDRFloat<Mantissa>, Mantissa>{table, native, nullptr, trace}, m_Path(path),
          m_Record(record), m_Truth(truth)
    {
    }
    void
    InitializePixel(uint32_t cap, Complex dc, uint32_t &n, Complex &dz, PathReader &)
    {
        Probe<HDRFloat<Mantissa>, Mantissa>::InitializePixel(cap, dc, n, dz, this->m_Trace);
    }
    void
    LaInput(const Complex &dz, const Complex &prepared)
    {
        m_Dz = dz;
        m_Prepared = prepared;
    }
    void
    LaJump(uint32_t stage, uint32_t j, uint32_t start, uint32_t span, const Complex &)
    {
        m_Slot = j;
        m_Stage = stage;
        m_Begin = start;
        m_Length = span;
    }
    void
    LaOutput(const Complex &out, const Complex &z, bool reset)
    {
        // Stage, reset, slot, and span fit 8, 1, 31, and 24 bits on this fixture.
        const auto id =
            (uint64_t{m_Stage} << 56) | (uint64_t{reset} << 55) | (uint64_t{m_Slot} << 24) | m_Length;
        if (m_Wanted.empty()) {
            if (m_Record)
                m_Path.push_back(id);
            else if (m_First == SIZE_MAX && (m_Pos >= m_Path.size() || m_Path[m_Pos] != id))
                m_First = m_Pos;
            if (m_Reset == SIZE_MAX && reset)
                m_Reset = m_Pos;
            if (m_Begin + m_Length <= m_Truth)
                m_LastSafe = m_Pos;
        } else if (m_Wanted.contains(m_Pos)) {
            m_Points.push_back({m_Pos,
                                m_Stage,
                                m_Slot,
                                m_Begin,
                                m_Length,
                                this->m_Table.getLAIndex(m_Stage),
                                m_Dz,
                                m_Prepared,
                                out,
                                z,
                                reset});
        }
        ++m_Pos;
    }
    template <class Orbit>
    uint32_t
    Replay(const Orbit &orbit, const Complex &dc)
    {
        uint32_t n = 0, index = 0;
        Complex dz{}, z{};
        m_Pos = 0;
        const auto read = [&](uint32_t i) {
            const auto &v = orbit.GetOrbitData()[i];
            return Complex{v.x, v.y};
        };
        FractalShark::LA::AdvancePixel(*this,
                                       1100100100u,
                                       dc,
                                       orbit.GetCountOrbitEntries() - 1,
                                       orbit.GetPeriodMaybeZero(),
                                       read,
                                       n,
                                       index,
                                       dz,
                                       z,
                                       *this);
        return n;
    }
};

// Advance the independent MPIR state only between successive checkpoints.
// The full trajectory is already known to survive through the target index.
bool
AdvanceDirect(WideZ &z, const WideZ &c, uint32_t count)
{
    HighPrecision xx, yy, product;
    for (uint32_t i = 0; i < count; ++i) {
        xx.mulFrom(z.m_X, z.m_X);
        yy.mulFrom(z.m_Y, z.m_Y);
        product.mulFrom(z.m_X, z.m_Y);
        z.m_Y.addFrom(product, product);
        z.m_Y.addFrom(z.m_Y, c.m_Y);
        z.m_X.subFrom(xx, yy);
        z.m_X.addFrom(z.m_X, c.m_X);
        if (i % 4 == 0 && z.Magnitude() > 32)
            return false;
    }
    return true;
}

template <class Mantissa, class Orbit>
void
DescribePath(const Orbit &orbit,
             PathReader<Mantissa> &path,
             const HDRFloatComplex<Mantissa> &dc,
             const WideZ &c,
             size_t mismatch,
             std::ostream &output)
{
    const auto length = path.m_Pos;
    path.m_Wanted = {0, path.m_Reset, path.m_LastSafe, length - 1};
    if (mismatch != SIZE_MAX)
        for (size_t step : {0u, 1u, 2u, 8u, 64u})
            path.m_Wanted.insert(mismatch + step);
    if (mismatch > 0 && mismatch != SIZE_MAX)
        path.m_Wanted.insert(mismatch - 1);
    path.m_Gates = &output;
    const auto n = path.Replay(orbit, dc);
    ASSERT_EQ(path.m_Pos, length);
    const WideZ anchor{orbit.GetHiX(), orbit.GetHiY()};
    const auto offset = WideZ::Promote(dc);
    WideZ exact{HighPrecision{0}, HighPrecision{0}};
    uint32_t cursor = 0;
    auto &table = path.m_Table;
    for (const auto &p : path.m_Points) {
        const auto &row = table.GetLAs()[p.m_Base + p.m_Slot];
        const auto &next = table.GetLAs()[p.m_Base + p.m_Slot + 1];
        uint32_t start = 0;
        for (uint32_t slot = 0; slot < p.m_Slot; ++slot)
            start += table.GetLAs()[p.m_Base + slot].LAi.StepLength;
        const auto dz = WideZ::Promote(p.m_Dz);
        const auto ref = WideZ::Promote(row.Ref);
        const auto input = ref + dz;
        const auto delivered = WideZ::Promote(p.m_Z);
        // Negative residual fields indicate a checkpoint after escape.
        double incoming = -1, propagated = -1, omitted = -1, sampling = -1, coefficient = -1,
               evaluation = -1, total = -1;
        if (p.m_Begin + p.m_Length <= path.m_Truth) {
            ASSERT_TRUE(AdvanceDirect(exact, c, p.m_Begin - cursor));
            incoming = (input - exact).Magnitude();
            ASSERT_TRUE(AdvanceDirect(exact, c, p.m_Length));
            cursor = p.m_Begin + p.m_Length;
            auto restarted = input;
            const bool survived = AdvanceDirect(restarted, c, p.m_Length);
            // First update retains the quadratic. Later updates use
            // the evolving local reference or the actual stored samples.
            auto z = ref;
            auto tail = dz * (ref + ref + dz) + (c - anchor);
            auto sampled = dz * (ref + ref + dz) + offset;
            z = z * z + anchor;
            bool referenceValid = true;
            for (uint32_t j = 1; j < p.m_Length; ++j) {
                if (z.Magnitude() > 32) {
                    referenceValid = false;
                    break;
                }
                const auto &u = orbit.GetOrbitData()[start + j];
                const auto r = WideZ::Promote(HDRFloatComplex<Mantissa>{u.x, u.y});
                tail = tail * (z + z) + (c - anchor);
                sampled = sampled * (r + r) + offset;
                z = z * z + anchor;
            }
            const auto ideal = z + tail;
            const auto end = WideZ::Promote(next.Ref);
            const auto projected = sampled + end;
            const auto stored = dz * (ref + ref + dz) * WideZ::Promote(row.ZCoeff) +
                                offset * WideZ::Promote(row.CCoeff) + end;
            if (survived && referenceValid) {
                propagated = (restarted - exact).Magnitude();
                omitted = (ideal - restarted).Magnitude();
                sampling = (projected - ideal).Magnitude();
                coefficient = (stored - projected).Magnitude();
                evaluation = (delivered - stored).Magnitude();
            }
            total = (delivered - exact).Magnitude();
        }
        const auto margin = PathReader<Mantissa>::Margin;
        output << "row " << sizeof(Mantissa) * 8 << ' ' << n << ' ' << p.m_Index << ' ' << p.m_Begin
               << ' ' << p.m_Stage << ' ' << p.m_Slot << ' ' << start << ' ' << p.m_Length << ' '
               << p.m_Rebase << ' ' << margin(row.LAThreshold, p.m_Prepared) << ' '
               << margin(row.LAThresholdC, dc) << ' ' << dz.Magnitude() << ' '
               << WideZ::Promote(p.m_Out).Magnitude() << ' ' << incoming << ' ' << propagated << ' '
               << omitted << ' ' << sampling << ' ' << coefficient << ' ' << evaluation << ' ' << total
               << '\n';
    }
}

template <class Mantissa>
const auto *
DiagnosticOrbit(RefOrbitCalc &calc, const Fractal &fractal)
{
    calc.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calc.ResetGuess((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2},
                    (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2});
    const auto *orbit =
        calc.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                   HDRFloat<Mantissa>,
                                                   Mantissa,
                                                   PerturbExtras::Disable,
                                                   RefOrbitCalc::Extras::IncludeLAv2>(fractal.GetPtz());
    ASSERT_TRUE(orbit && orbit->GetLaReference() && orbit->GetCountOrbitEntries() == 900001);
    return orbit;
}

template <class Mantissa, class Orbit>
HDRFloatComplex<Mantissa>
DiagnosticOffset(const Fractal &fractal, const Orbit &orbit, size_t x, size_t y)
{
    const auto &box = fractal.GetPtz();
    const HDRFloat<Mantissa> dx(box.GetDeltaX(1080, 1)), dy(box.GetDeltaY(1080, 1));
    const HDRFloat<Mantissa> centerX(orbit.GetHiX() - box.GetMinX()),
        centerY(orbit.GetHiY() - box.GetMaxY());
    return HDRFloatComplex<Mantissa>{dx * HDRFloat<Mantissa>(static_cast<Mantissa>(x)) - centerX,
                                     -dy * HDRFloat<Mantissa>(static_cast<Mantissa>(y)) - centerY};
}

void
DiagnosePrecision()
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, 25);
    LAParameters parameters;
    parameters.SetThreading(LAParameters::LAThreadingAlgorithm::MultiThreaded);
    fractal.GetLAParameters() = parameters;
    RefOrbitCalc first(fractal, UINT64_MAX), second(fractal, UINT64_MAX);
    const auto *single = DiagnosticOrbit<float>(first, fractal);
    const auto *dbl = DiagnosticOrbit<double>(second, fractal);
    auto &base32 = *single->GetLaReference();
    auto &base64 = *dbl->GetLaReference();
    const auto settings = TableSetting{-3, -6, -24, -24}.Parameters(parameters);
    PathReader<float>::Table small32{settings, AddPointOptions::DontSave, L"", L""};
    PathReader<double>::Table small64{settings, AddPointOptions::DontSave, L"", L""};
    small32.GenerateApproximationData(*single, single->GetMaxRadius(), false);
    small64.GenerateApproximationData(*dbl, dbl->GetMaxRadius(), false);
    ASSERT_TRUE(small32.ValidateTables() && small64.ValidateTables());
    const auto &box = fractal.GetPtz();
    // Compute native offsets at the same coordinate precision used for
    // rendering. Only the independent replay uses 448-bit arithmetic.
    std::ifstream probes(std::filesystem::path(TestFramework::CurrentOptions().OutputDirectory) /
                         "probes-25.txt");
    struct Target {
        size_t m_X, m_Y;
        uint32_t m_Truth, m_Stress;
        HDRFloatComplex<float> m_Single;
        HDRFloatComplex<double> m_Double;
    };
    std::vector<Target> targets;
    size_t x, y;
    uint32_t truth, stress;
    while (probes >> x >> y >> truth >> stress) {
        ASSERT_TRUE(x < 1080 && y < 1080 && truth <= 1100100100 && stress <= 1);
        targets.push_back({x,
                           y,
                           truth,
                           stress,
                           DiagnosticOffset<float>(fractal, *single, x, y),
                           DiagnosticOffset<double>(fractal, *dbl, x, y)});
    }
    ASSERT_TRUE(probes.eof() && !targets.empty());

    // Set the shared precision once, and join before restoring it. Each
    // worker owns its trace. Futures propagate assertion failures to the
    // test runner. Keep output ordered even for very long escape histories.
    MPIRPrecision precision(448);
    std::vector<std::string> results(targets.size());
    std::atomic_size_t next{0};
    const auto worker = [&] {
        for (size_t i = next++; i < targets.size(); i = next++) {
            const auto &[px, py, t, selected, a, b] = targets[i];
            const WideZ c{box.GetMinX() + box.GetDeltaX(1080, 1) * HighPrecision{px},
                          box.GetMaxY() - box.GetDeltaY(1080, 1) * HighPrecision{py}};
            std::ostringstream out;
            out.precision(17);
            for (bool small : {false, true}) {
                PixelTrace left, right;
                std::vector<uint64_t> path;
                PathReader<float> p(small ? small32 : base32, base32, left, path, true, t);
                PathReader<double> q(small ? small64 : base64, base64, right, path, false, t);
                const auto h32 = p.Replay(*single, a), h64 = q.Replay(*dbl, b);
                const size_t firstMismatch =
                    q.m_First != SIZE_MAX ? q.m_First
                                          : (p.m_Pos == q.m_Pos ? SIZE_MAX : std::min(p.m_Pos, q.m_Pos));
                out << "pair " << px << ' ' << py << ' ' << t << ' ' << selected << ' ' << small << ' '
                    << h32 << ' ' << h64 << ' ' << p.m_Pos << ' ' << q.m_Pos << ' ' << firstMismatch
                    << '\n';
                DescribePath(*single, p, a, c, firstMismatch, out);
                DescribePath(*dbl, q, b, c, firstMismatch, out);
            }
            results[i] = std::move(out).str();
        }
    };
    std::vector<std::future<void>> jobs;
    for (size_t i = 1; i < targets.size() && i < std::thread::hardware_concurrency(); ++i)
        jobs.push_back(std::async(std::launch::async, worker));
    worker();
    for (auto &job : jobs)
        job.get();
    std::ofstream file(RenderTests::OutputDirectory() / "rounding-25.txt");
    for (const auto &result : results)
        file << result;
    file.flush();
    ASSERT_TRUE(file.good());
}

} // namespace

namespace {

template <class Mantissa>
void
CheckLAv3Construction(size_t view)
{
    // Use the actual production lookup, including cache replacement. Compare
    // with an independent construction using the literal study settings.
    using Sample = HDRFloat<Mantissa>;
    using Table = LAReference<uint32_t, Sample, Mantissa, PerturbExtras::Disable>;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    fractal.GetLAParameters() = LAParameters{};
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2},
                          (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2});
    const auto acquire = [&]<RefOrbitCalc::Extras Policy>() {
        return calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                Sample,
                                                                Mantissa,
                                                                PerturbExtras::Disable,
                                                                Policy>(fractal.GetPtz());
    };
    constexpr auto v2 = RefOrbitCalc::Extras::IncludeLAv2;
    constexpr auto v3 = RefOrbitCalc::Extras::IncludeLAv3;
    const auto *orbit = acquire.template operator()<v3>();
    ASSERT_TRUE(orbit && orbit->GetLaReference());
    auto &table = *orbit->GetLaReference();
    const auto settings = TableSetting{-2, -5, -24, -24}.Parameters(LAParameters{});
    ASSERT_TRUE(table.MatchesConstruction(settings, true, false));
    ASSERT_TRUE(table.IsValid() && table.ValidateTables());
    Table control{settings, AddPointOptions::DontSave, L"", L""};
    control.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
    ASSERT_EQ(control.GetLAStageCount(), table.GetLAStageCount());
    ASSERT_EQ(control.GetLAs().GetSize(), table.GetLAs().GetSize());
    if (view == 25)
        ASSERT_EQ(table.GetLAs().GetSize(), size_t{150589});
    for (size_t i = 0; i < table.GetLAs().GetSize(); ++i) {
        const auto &a = table.GetLAs()[i];
        const auto &b = control.GetLAs()[i];
        ASSERT_EQ(a.LAi.StepLength, b.LAi.StepLength);
        ASSERT_EQ(a.LAi.NextStageLAIndex, b.LAi.NextStageLAIndex);
        ASSERT_TRUE(a.LAThreshold == b.LAThreshold && a.LAThresholdC == b.LAThresholdC);
        ASSERT_TRUE(a.Ref == b.Ref && a.ZCoeff == b.ZCoeff && a.CCoeff == b.CCoeff);
    }

    // Compare the kernel's traversal with the instrumented study path.
    // Stop at the scalar handoff, without replaying billion-update tails.
    struct HostTable {
        Table &source;
        const auto &
        Row(uint32_t stage, uint32_t slot) const
        {
            return source.GetLAs()[source.getLAIndex(stage) + slot];
        }
    };
    const auto readOrbit = [&](uint32_t i) {
        const auto &z = orbit->GetOrbitData()[i];
        return HDRFloatComplex<Mantissa>{z.x, z.y};
    };
    const auto length = orbit->GetCountOrbitEntries() - 1;
    // Validate against the raw orbit, independently of the second invocation
    // of the same builder. Descent must preserve the physical starting index.
    // A terminal reference is readable, but is never a fallback destination.
    std::vector<uint64_t> previousStarts;
    size_t nextBase = 0;
    for (uint32_t stage = 0; stage < table.GetLAStageCount(); ++stage) {
        const auto &descriptor = table.GetLAStages()[stage];
        ASSERT_EQ(static_cast<size_t>(descriptor.LAIndex), nextBase);
        // Reserve the terminal slot before indexing a potentially bad descriptor.
        ASSERT_TRUE(nextBase < table.GetLAs().GetSize());
        ASSERT_TRUE(descriptor.MacroItCount > 0 &&
                    descriptor.MacroItCount < table.GetLAs().GetSize() - nextBase);
        std::vector<uint64_t> starts;
        uint64_t physical = 0;
        for (uint32_t slot = 0; slot < descriptor.MacroItCount; ++slot) {
            const auto &row = table.GetLAs()[nextBase + slot];
            const auto &meta = row.GetLAi();
            ASSERT_TRUE(meta.StepLength > 0 && meta.StepLength <= length - physical);
            ASSERT_TRUE(row.getRef() == readOrbit(static_cast<uint32_t>(physical)));
            if (stage == 0) {
                ASSERT_EQ(static_cast<uint64_t>(meta.NextStageLAIndex), physical);
            } else {
                ASSERT_TRUE(meta.NextStageLAIndex < previousStarts.size());
                ASSERT_EQ(previousStarts[meta.NextStageLAIndex], physical);
            }
            starts.push_back(physical);
            physical += meta.StepLength;
        }
        ASSERT_EQ(physical, static_cast<uint64_t>(length));
        nextBase += descriptor.MacroItCount;
        ASSERT_TRUE(table.GetLAs()[nextBase].getRef() == readOrbit(static_cast<uint32_t>(length)));
        ++nextBase;
        previousStarts.swap(starts);
    }
    ASSERT_EQ(nextBase, table.GetLAs().GetSize());
    const auto limit = static_cast<uint32_t>(2 * length + 1);
    for (const auto &dc : {HDRFloatComplex<Mantissa>{Sample{0}, Sample{0}},
                           HDRFloatComplex<Mantissa>{orbit->GetMaxRadius(), Sample{0}}}) {
        uint32_t count = 0, cursor = 0, expected = 0, expectedCursor = 0;
        HDRFloatComplex<Mantissa> delta{}, expectedDelta{}, z{};
        table.InitializePixel(limit, dc, count, delta);
        FractalShark::LAv3::Traverse(HostTable{table}, limit, dc, count, cursor, delta);
        FractalShark::LA::AdvancePixel(control,
                                       limit,
                                       dc,
                                       static_cast<uint32_t>(length),
                                       orbit->GetPeriodMaybeZero(),
                                       readOrbit,
                                       expected,
                                       expectedCursor,
                                       expectedDelta,
                                       z);
        ASSERT_EQ(count, expected);
        ASSERT_TRUE(SameState(delta, expectedDelta));
        if (count < limit)
            ASSERT_EQ(cursor, expectedCursor);
    }

    if (view == 5) {
        // The sample generation is stable across table replacements.
        // Only the upload containing the table needs a fresh identity.
        const auto generation = orbit->GetGenerationNumber();
        const auto initialUpload = orbit->GetUploadGeneration();
        ASSERT_EQ(acquire.template operator()<v3>()->GetUploadGeneration(), initialUpload);
        const auto *baseline = acquire.template operator()<v2>();
        ASSERT_TRUE(baseline->GetLaReference()->MatchesConstruction(LAParameters{}, false, false));
        const auto nativeUpload = baseline->GetUploadGeneration();
        ASSERT_EQ(baseline->GetGenerationNumber(), generation);
        ASSERT_TRUE(nativeUpload > initialUpload);
        const auto *again = acquire.template operator()<v3>();
        ASSERT_EQ(again->GetGenerationNumber(), generation);
        ASSERT_TRUE(again->GetUploadGeneration() > nativeUpload);
        ASSERT_TRUE(again->GetLaReference()->MatchesConstruction(settings, true, false));
        fractal.GetLAParameters().AdjustLAThresholdScaleExponent(-1);
        const auto adjusted = FractalShark::LAv3::ConstructionParameters(fractal.GetLAParameters());
        ASSERT_TRUE(acquire.template operator()<v3>()->GetLaReference()->MatchesConstruction(
            adjusted, true, false));
    }
}

} // namespace

namespace {

template <class M>
void
CheckScalarBins()
{
    using H = HDRFloat<M>;
    const auto skip = [](H zx, H zy, H x, H y) {
        return FractalShark::LAv3::Classify(zx, zy, x, y) == FractalShark::LAv3::Decision::Skip;
    };
    // The fast tail requires e <= -1 and f <= e - 3. Check the
    // boundary in the frexp representation and retain the old large
    // reference as an explicit rejection case.
    const H z{0, M{-0.5}}, d{-4, M{1.875}}, small{-120, M{1}};
    ASSERT_TRUE(FractalShark::LAv3::Classify(H{3, M{-0.5}}, small, H{-1, M{1.875}}, small) ==
                FractalShark::LAv3::Decision::Large);
    ASSERT_TRUE(FractalShark::LAv3::Classify(H{1, M{-0.5}}, small, d, small) ==
                FractalShark::LAv3::Decision::Large);
    ASSERT_TRUE(FractalShark::LAv3::Classify(z, small, H{-3, M{1}}, small) ==
                FractalShark::LAv3::Decision::Close);
    ASSERT_TRUE(skip(z, small, d, small));
    ASSERT_FALSE(skip(z, small, H{0, M{1}}, small));
    ASSERT_FALSE(skip(H{3, M{1}}, z, d, small));
    ASSERT_FALSE(skip(z, small, H{-1, M{0.5}}, small));
    ASSERT_FALSE(skip(z, H{0, M{0}}, d, small));
    ASSERT_FALSE(skip(z, small, H{INT32_MIN, M{1}}, small));
    ASSERT_FALSE(skip(z, small, H{INT32_MAX, M{1}}, small));
    ASSERT_FALSE(skip(z, small, H{0, std::numeric_limits<M>::infinity()}, d));
    ASSERT_FALSE(skip(z, small, H{0, std::numeric_limits<M>::quiet_NaN()}, d));

    // Exercise signed cancellation, exact bin edges, alignment on both
    // sides of the cutoff, and the lowest permitted stored exponent.
    for (int e : {2, 0, -1, -1000, -(1 << 26) + 120}) {
        for (int gap : {2, 3, 4, 119, 120}) {
            for (M m : {M{-1}, M{1}, std::nextafter(M{2}, M{1})}) {
                const H a{e, m}, b{e - gap, -m}, c{e - gap, m};
                ASSERT_EQ(skip(a, b, b, c), e <= -1 && gap >= 3);
                if (e > -1 || gap < 3)
                    continue;
                H norm = (a + b).square() + (b + c).square();
                H delta = b.square() + c.square();
                HdrReduce(norm);
                HdrReduce(delta);
                ASSERT_TRUE(norm.compareToBothPositiveReduced(H{4}) < 0);
                ASSERT_TRUE(norm.compareToBothPositiveReduced(delta) >= 0);
            }
        }
    }
}

template <class M>
void
CheckCpuEscape()
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    const HighPrecision cx{"1.5"}, cy{0};
    ASSERT_TRUE(fractal.RecenterViewCalc(
        PointZoomBBConverter{cx, cy, HighPrecision{32}, PointZoomBBConverter::TestMode::Enabled}));
    fractal.SetNumIterations<uint64_t>(8);
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess(cx, cy);
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint64_t,
                                                         HDRFloat<M>,
                                                         M,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::None>(fractal.GetPtz());
    ASSERT_TRUE(orbit != nullptr);
    // The CPU buffer also holds z0.
    ASSERT_EQ(orbit->GetCountOrbitEntries(), uint64_t{4});
    // MPIR extraction can store the same value with a frexp mantissa.
    ASSERT_EQ(orbit->GetOrbitData()[3].x.toDouble(), 15.5625);
}

template <class Sample, class M>
void
CaptureWindows(size_t view, const std::string &format)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    fractal.GetLAParameters() = LAParameters{};
    const auto path = "windows-" + std::to_string(view) + "-" + format + ".txt";
    std::ofstream output(RenderTests::OutputDirectory() / path);
    const auto capture = [&]<RefOrbitCalc::Extras Policy>() {
        RefOrbitCalc calculator(fractal, UINT64_MAX);
        calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
        calculator.ResetGuess((fractal.GetMinX() + fractal.GetMaxX()) / HighPrecision{2},
                              (fractal.GetMinY() + fractal.GetMaxY()) / HighPrecision{2});
        const auto *orbit = calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                                             Sample,
                                                                             M,
                                                                             PerturbExtras::Disable,
                                                                             Policy>(fractal.GetPtz());
        ASSERT_TRUE(orbit && orbit->GetLaReference() && orbit->GetLaReference()->IsValid());
        Panel<Sample, M> panel(fractal, *orbit, 1, "sample", view);
        panel.ScalarWindows(
            *orbit->GetLaReference(), Policy == RefOrbitCalc::Extras::IncludeLAv3, output);
    };
    capture.template operator()<RefOrbitCalc::Extras::IncludeLAv2>();
    capture.template operator()<RefOrbitCalc::Extras::IncludeLAv3>();
    output.flush();
    ASSERT_TRUE(output.good());
}

} // namespace

TEST(LAv3_ScalarBins)
{
    CheckScalarBins<float>();
    CheckScalarBins<double>();
}

TEST(RefOrbit_ReducedEscape)
{
    CheckCpuEscape<float>();
    CheckCpuEscape<double>();
}

TEST(LAv3_ScalarWindows)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    std::filesystem::create_directories(RenderTests::OutputDirectory());
    for (size_t view : {5, 14, 25, 28}) {
        CaptureWindows<HDRFloat<float>, float>(view, "hdr32");
        CaptureWindows<HDRFloat<double>, double>(view, "hdr64");
    }
    CaptureWindows<float, float>(25, "fp32");
    CaptureWindows<double, double>(25, "fp64");
}

TEST(LAv3_Construction)
{
    for (size_t view : {5, 11, 14, 25, 28}) {
        CheckLAv3Construction<float>(view);
        CheckLAv3Construction<double>(view);
    }
}

TEST(LAConstruction25Rounding)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        DiagnosePrecision();
}

TEST(LAConstruction25Witnesses)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        TradeWitnesses();
}

TEST(LAConstruction25Refine32)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<float>, float>(25, "hdr32", Study::Refine);
}

TEST(LAConstruction25Refine64)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<double>, double>(25, "hdr64", Study::Refine);
}

TEST(LAConstruction25Validate32)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<float>, float>(25, "hdr32", Study::Validate);
}

TEST(LAConstruction25Validate64)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<double>, double>(25, "hdr64", Study::Validate);
}

TEST(LAConstruction25Grid32)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<float>, float>(25, "hdr32", Study::Search);
}

TEST(LAConstruction25Grid64)
{
    if (TestFramework::CurrentOptions().ExportCpuProofTraces)
        CaptureConstruction<HDRFloat<double>, double>(25, "hdr64", Study::Search);
}

TEST(LAConstructionNativeTables)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces) {
        return;
    }
    std::filesystem::create_directories(RenderTests::OutputDirectory());
    for (size_t view : {5, 14, 28, 25}) {
        CaptureConstruction<HDRFloat<float>, float>(view, "hdr32", Study::Grid);
        CaptureConstruction<HDRFloat<double>, double>(view, "hdr64", Study::Grid);
        if (view == 25) {
            CaptureConstruction<float, float>(view, "fp32", Study::Grid);
            CaptureConstruction<double, double>(view, "fp64", Study::Grid);
        }
    }
}

// The long scalar tails are a separate fixture so an investigation of
// the other panels need not repeat billions of View 25 attempts.
TEST(LAConstructionCoverage25)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    CaptureConstruction<HDRFloat<float>, float>(25, "hdr32", Study::Coverage);
    CaptureConstruction<HDRFloat<double>, double>(25, "hdr64", Study::Coverage);
    CaptureConstruction<float, float>(25, "fp32", Study::Coverage);
    CaptureConstruction<double, double>(25, "fp64", Study::Coverage);
}

TEST(LAConstructionAccuracy)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    for (size_t view : {5, 25, 14})
        AccuracyWitnesses(view);
}

TEST(LAConstructionSpatial)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    for (size_t view : {5, 25, 14}) {
        CaptureConstruction<HDRFloat<float>, float>(view, "hdr32", Study::Spatial);
        CaptureConstruction<HDRFloat<double>, double>(view, "hdr64", Study::Spatial);
        if (view == 25) {
            CaptureConstruction<float, float>(view, "fp32", Study::Spatial);
            CaptureConstruction<double, double>(view, "fp64", Study::Spatial);
        }
    }
}

TEST(LAConstructionCoverageAT)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    for (size_t view : {5, 14}) {
        CaptureConstruction<HDRFloat<float>, float>(view, "hdr32", Study::Coverage);
        CaptureConstruction<HDRFloat<double>, double>(view, "hdr64", Study::Coverage);
    }
}

// Keep the non-square control independently reproducible at the pitch
// of the GPU.ViewPrecisionWitness capture.
TEST(LAConstructionCoverage28)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    CaptureConstruction<HDRFloat<float>, float>(28, "hdr32", Study::Coverage);
    CaptureConstruction<HDRFloat<double>, double>(28, "hdr64", Study::Coverage);
}

TEST(LAConstructionSpatial28)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    AccuracyWitnesses(28);
    CaptureConstruction<HDRFloat<float>, float>(28, "hdr32", Study::Spatial);
    CaptureConstruction<HDRFloat<double>, double>(28, "hdr64", Study::Spatial);
}

// Freeze the largest HDR32 grid discrepancy in each affected View 25
// warp. These targeted witnesses are deliberately separate from training
// and from the unweighted viewport comparison. Run once for all formats.
TEST(LAConstructionAnchors)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.View(25, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(1080, 1080, 1);
    const auto cap = fractal.GetNumIterations<uint32_t>();
    ASSERT_EQ(cap, 1'100'100'100u);
    const std::vector<std::pair<size_t, size_t>> points{{1063, 810},
                                                        {732, 361},
                                                        {563, 538},
                                                        {140, 135},
                                                        {412, 135},
                                                        {659, 135},
                                                        {928, 134},
                                                        {140, 405},
                                                        {937, 405},
                                                        {138, 675},
                                                        {941, 675},
                                                        {132, 945},
                                                        {413, 945},
                                                        {671, 945},
                                                        {942, 945},
                                                        {407, 405},
                                                        {662, 404},
                                                        {410, 675},
                                                        {661, 675}};
    std::ofstream out(RenderTests::OutputDirectory() / "anchors-25.txt");
    for (uint32_t bits : {256u, 448u}) {
        const auto results = ReplayDirect(fractal, 1, points, bits, cap, cap);
        for (size_t i = 0; i < points.size(); ++i)
            out << bits << ' ' << points[i].first << ' ' << points[i].second << ' ' << results[i]
                << std::endl;
        ASSERT_TRUE(out.good());
    }
}

namespace {
template <class I, class M, class T>
void
CheckAtCycle()
{
    using Complex = std::conditional_t<std::is_same_v<T, M>, FloatComplex<M>, HDRFloatComplex<M>>;
    ATInfo<I, T, M> at{};
    at.StepLength = 7;
    at.ThresholdC = T{1};
    at.InvZCoeff = Complex{T{1}, T{0}};
    at.SqrEscapeRadius = T{4};
    HdrReduce(at.SqrEscapeRadius);
    HdrReduce(at.ThresholdC);
    for (const int parameter : {0, -1, 1, -2}) {
        at.RefC = Complex{T{static_cast<M>(parameter)}, T{0}};
        for (I limit : {I{0}, I{1}, I{256 * 7}, I{257 * 7 + 2}, I{2048 * 7 + 5}, I{2049 * 7 + 2}}) {
            I a{}, b{};
            Complex old{}, fresh{};
            FractalShark::LAv3::AtCycle<I, Complex> cycle{};
            at.InitializePixel(true, limit, Complex{}, Complex{}, a, old);
            at.InitializePixel(true, limit, Complex{}, Complex{}, b, fresh, cycle);
            ASSERT_EQ(a, b);
            ASSERT_TRUE(SameState(old, fresh));
            if (limit > 300 * 7 && parameter == 0)
                ASSERT_EQ(cycle.Saved, limit / at.StepLength);
        }
    }
    FractalShark::LAv3::AtCycle<I, Complex> cycle{};
    const I cap = std::numeric_limits<I>::max();
    const Complex z{T{1}, T{0}};
    ASSERT_EQ(cycle.SkipReturns(I{256}, cap, z), I{0});
    ASSERT_EQ(cycle.SkipReturns(I{259}, cap, z), cap - 259 - (cap - 259) % 3);
}
} // namespace
TEST(LAv3_AtCycle)
{
    ASSERT_FALSE(FractalShark::LAv3::SameFinite(0.0f, -0.0f));
    ASSERT_FALSE(FractalShark::LAv3::SameFinite(INFINITY, INFINITY));
    ASSERT_FALSE(FractalShark::LAv3::SameFinite(HDRFloat<float>(0, 1.0f), HDRFloat<float>(1, 1.0f)));
    CheckAtCycle<uint32_t, float, float>();
    CheckAtCycle<uint64_t, float, float>();
    CheckAtCycle<uint32_t, double, double>();
    CheckAtCycle<uint64_t, double, double>();
    CheckAtCycle<uint32_t, float, HDRFloat<float>>();
    CheckAtCycle<uint64_t, float, HDRFloat<float>>();
    CheckAtCycle<uint32_t, double, HDRFloat<double>>();
    CheckAtCycle<uint64_t, double, HDRFloat<double>>();
}

namespace {
// All alternatives read the exact same native reference. The delivery path
// keeps the source LA gates, except for the separately named scale trials.
template <class Sample, class M>
void
CaptureQuadratic(size_t view, const std::string &format)
{
    using Reader = Probe<Sample, M>;
    using Table = typename Reader::Table;
    using Complex = typename Reader::Complex;
    using Terms = FractalShark::QuadraticStudy::Terms<Complex>;
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    SetStudyView(fractal, view);
    fractal.GetLAParameters() = LAParameters{};
    RefOrbitCalc calculator(fractal, UINT64_MAX);
    calculator.SetPerturbationAlg(RefOrbitCalc::PerturbationAlg::STPeriodicity);
    calculator.ResetGuess(fractal.GetPtz().GetPtX(), fractal.GetPtz().GetPtY());
    const auto *orbit =
        calculator.GetAndCreateUsefulPerturbationResults<uint32_t,
                                                         Sample,
                                                         M,
                                                         PerturbExtras::Disable,
                                                         RefOrbitCalc::Extras::IncludeLAv3>(
            fractal.GetPtz());
    ASSERT_TRUE(orbit && orbit->GetLaReference());
    auto &native = *orbit->GetLaReference();
    ASSERT_TRUE(native.IsValid());
    const auto path = RenderTests::OutputDirectory() / ("qa-" + std::to_string(view) + "-" + format);
    std::ofstream records(path.string() + ".dat"), counts(path.string() + ".counts"),
        cycles(path.string() + ".cycles"), grid(path.string() + ".wide");
    const auto buildTerms = [&](Table &table) {
        const Complex one{Sample{1}, Sample{0}};
        std::vector<Terms> terms(table.GetLAs().GetSize());
        for (uint32_t stage = 0; stage < table.GetLAStageCount(); ++stage) {
            uint32_t cursor = 0;
            for (uint32_t j = 0; j < table.getMacroItCount(stage); ++j) {
                const auto index = table.getLAIndex(stage) + j;
                const auto len = table.GetLAs()[index].LAi.StepLength;
                FractalShark::QuadraticStudy::Jet<Complex> jet{one, one};
                for (uint32_t i = 1; i < len; ++i) {
                    const auto &point = orbit->GetOrbitData()[cursor + i];
                    jet.Advance(Complex{point.x, point.y}, one);
                }
                terms[index] = jet.Quadratic;
                cursor += len;
            }
            ASSERT_EQ(cursor, orbit->GetCountOrbitEntries() - 1);
        }
        return terms;
    };
    const auto terms = buildTerms(native);
    for (uint32_t aa : {1u, 4u}) {
        if (aa > 1 && view != 14)
            continue;
        for (const std::string split : {"sample", "holdout"}) {
            Panel<Sample, M> panel(fractal, *orbit, aa, split == "holdout" ? "qaHoldout" : split, view);
            // Retain full iteration fuel during AT and LA. Only the measured
            // scalar suffix is censored; the Lean checker bounds its cost.
            panel.SetTailLimit(8192);
            const auto measure = [&](const std::string &name,
                                     Table &table,
                                     Table &initial,
                                     const typename Reader::Transform *at,
                                     FractalShark::QuadraticStudy::Method method,
                                     const Terms *extra) {
                counts << aa << ' ' << name << ' ' << split;
                panel.m_StudyTerms = extra;
                panel.m_StudyMethod = method;
                const auto w = panel.Run(table, initial, at, counts);
                const auto &rows = table.GetLAs();
                const auto &stages = table.GetLAStages();
                records << view << ' ' << format << ' ' << aa << ' ' << name << ' ' << split << ' '
                        << rows.GetSize() << ' ' << sizeof(rows[0]) << ' ' << stages.GetSize() << ' '
                        << sizeof(stages[0]) << ' ' << panel.Warps() << ' ' << panel.Pixels() << ' '
                        << w.m_At << ' ' << w.m_Stages << ' ' << w.m_Gates << ' ' << w.m_Prepares << ' '
                        << w.m_Deliveries << ' ' << w.m_Fallbacks << ' ' << w.m_Passes << ' '
                        << w.m_Workspaces << ' ' << w.m_Attempts << ' ' << w.m_Rebases << ' '
                        << w.m_Handoff << ' ' << w.m_Changed << ' ' << w.m_CapChanged << ' '
                        << w.m_MaxDifference << ' ' << w.m_Open << ' ' << w.m_Unpaired << ' '
                        << w.m_Upper << ' ' << w.m_PairedGain << ' ' << w.m_PairedLoss << std::endl;
            };
            constexpr auto linear = FractalShark::QuadraticStudy::Method::Linear;
            constexpr auto full = FractalShark::QuadraticStudy::Method::Full;
            measure("v3", native, native, nullptr, linear, nullptr);
            Construction<Sample, M> construction(
                *orbit, native, FractalShark::LAv3::ConstructionParameters(LAParameters{}), panel);
            const auto at = construction.Select(native, false, panel.m_StudyOrigin);
            if (split == "sample") {
                Panel<Sample, M> screen(fractal, *orbit, aa, "cycles", view);
                grid << aa << " v3 cycles ";
                screen.TransformGrid(native, at, grid);
            }
            cycles << aa << " v3 " << split << ' ' << (at ? at->StepLength : 1u) << " 256";
            panel.ScreenCycles(native, at, 256, &cycles);
            cycles << std::endl;
            for (const TableSetting setting : {TableSetting{-6, -3, -24, -24},
                                               TableSetting{-2, -3, -24, -24},
                                               TableSetting{-6, -5, -24, -24}}) {
                Table table{setting.Parameters(LAParameters{}), AddPointOptions::DontSave, L"", L""};
                table.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                ASSERT_TRUE(table.IsValid());
                const std::string name = setting.m_First == -2   ? "stage0"
                                         : setting.m_Upper == -5 ? "upper"
                                                                 : "v2";
                measure(name, table, table, nullptr, linear, nullptr);
                if (name == "v2") {
                    measure("v2rows", table, native, nullptr, linear, nullptr);
                    measure("v2at", native, table, nullptr, linear, nullptr);
                }
            }
            measure("qa", native, native, nullptr, full, terms.data());
            measure("u",
                    native,
                    native,
                    nullptr,
                    FractalShark::QuadraticStudy::Method::Displacement,
                    terms.data());
            measure(
                "v", native, native, nullptr, FractalShark::QuadraticStudy::Method::Mixed, terms.data());
            measure("w",
                    native,
                    native,
                    nullptr,
                    FractalShark::QuadraticStudy::Method::Parameter,
                    terms.data());
            measure("selective",
                    native,
                    native,
                    nullptr,
                    FractalShark::QuadraticStudy::Method::Selective,
                    terms.data());
            if (at) {
                measure("qat",
                        native,
                        native,
                        &*at,
                        FractalShark::QuadraticStudy::Method::Transform,
                        terms.data());
            }
            const auto shorter = construction.Select(native, true);
            if (shorter && (!at || shorter->StepLength != at->StepLength))
                measure("shortAT", native, native, &*shorter, linear, nullptr);
            // Test paired widened gates to separate the effects of admitting
            // longer rows and changing the approximation inside the row.
            for (int scale : {-20, -16}) {
                const auto policy = TableSetting{-2, -5, scale, scale}.Parameters(LAParameters{});
                Table wide{policy, AddPointOptions::DontSave, L"", L""};
                wide.GenerateApproximationData(*orbit, orbit->GetMaxRadius(), false);
                ASSERT_TRUE(wide.IsValid());
                const auto corrections = buildTerms(wide);
                measure("linear" + std::to_string(-scale), wide, native, nullptr, linear, nullptr);
                measure("qa" + std::to_string(-scale), wide, native, nullptr, full, corrections.data());
            }
        }
    }
    ASSERT_TRUE(records.good() && counts.good() && cycles.good() && grid.good());
}
} // namespace

TEST(LAv3_QuadraticNative)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces)
        return;
    std::filesystem::create_directories(RenderTests::OutputDirectory());
    for (size_t view : {5, 14, 25, 28}) {
        CaptureQuadratic<HDRFloat<float>, float>(view, "hdr32");
        CaptureQuadratic<HDRFloat<double>, double>(view, "hdr64");
    }
    CaptureQuadratic<float, float>(25, "fp32");
    CaptureQuadratic<double, double>(25, "fp64");
}

TEST(LAv3_QuadraticDynamics)
{
    // Compare with direct iteration, independent of the table builder.
    // All constants and small offsets are dyadic. Three steps have an
    // explicit cubic remainder even when the linear term vanishes.
    using C = std::complex<long double>;
    const FloatComplex<double> one{1, 0};
    for (const C c : {C{0}, C{-1}, C{0, 1}, C{-2}, C{0.25}, C{-0.75}}) {
        for (const C q : {C{1.0L / 256, -1.0L / 512}, C{-1.0L / 1024, 1.0L / 256}}) {
            const FloatComplex<double> offset{double(q.real()), double(q.imag())};
            FractalShark::QuadraticStudy::Jet<FloatComplex<double>> jet{one, one};
            C base = c, shifted = c + q;
            for (int step = 2; step <= 3; ++step) {
                jet.Advance({double(base.real()), double(base.imag())}, one);
                base = base * base + c;
                shifted = shifted * shifted + c + q;
                const auto result = jet.Quadratic.Apply(
                    FractalShark::QuadraticStudy::Method::Full, jet.B * offset, {}, offset);
                const C omitted = step == 2 ? C{} : q * q * q * (4.0L * c + 2.0L + q);
                ASSERT_TRUE(shifted - base == C(result.getRe(), result.getIm()) + omitted);
            }
        }
    }
    const FractalShark::QuadraticStudy::Prediction gain{100, 80, 19, true}, tie{100, 80, 20, true},
        slow{100, 101, 0, true}, unsafe{100, 0, 0, false}, overflow{100, 50, UINT64_MAX, true};
    ASSERT_TRUE(gain.Choose() && !tie.Choose() && !slow.Choose() && !unsafe.Choose() &&
                !overflow.Choose());
}

} // namespace FractalShark::Tests
