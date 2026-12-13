#include "Fractal.h"
#include "LAReference.h"
#include "PerturbationResults.h"
#include "RenderTestSupport.h"
#include "RenderThreadPool.h"
#include "ScopedMpir.h"
#include "TestFramework.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

TEST(RenderDetailsDimensions)
{
    Fractal fractal(320, 200, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    for (uint32_t aa : {1u, 4u}) {
        fractal.ResetDimensions(320, 200, aa);
        std::string summary, clipboard;
        fractal.GetRenderDetails(summary, clipboard);
        ASSERT_TRUE(summary.contains("Dimensions: 320 x 200\r\n"));
        ASSERT_TRUE(summary.contains(aa == 1 ? "Sample dimensions: 320 x 200\r\n"
                                             : "Sample dimensions: 1280 x 800\r\n"));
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
        auto step = m_Table.getLA(base, dz, dc, j, n, cap);
        auto &stage = m_Trace.m_Stages.back();
        if (step.unusable) {
            const auto &row = m_Table.GetLAs()[base + j];
            stage.m_Failed = true;
            stage.m_RejectedSlot = j;
            stage.m_Prepared = row.LAi.StepLength <= cap - n &&
                               !FractalShark::LA::IsThresholdExceeded(dc, row.LAThresholdC);
        } else {
            ++stage.m_Accepted;
        }
        return step;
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

    // Match LAKernel.cuh's uncompressed successor loop, including the
    // escaping attempt (charged but not counted), and the final rebase.
    void
    Finish(Complex dc, Complex dz, uint32_t index, PixelTrace &trace) const
    {
        const auto *data = m_Orbit.GetOrbitData();
        const uint32_t last = m_Orbit.GetCountOrbitEntries() - 1;
        auto x = dz.getRe(), y = dz.getIm();
        const auto norm = [](const Sample &a, const Sample &b) {
            Sample value = a * a + b * b;
            HdrReduce(value);
            return value;
        };
        const Sample bailout{256};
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
            if constexpr (std::is_same_v<Sample, Mantissa>) {
                if (!(square <= bailout))
                    break;
            } else if (square.getMantissa() != 0 && square.compareToBothPositiveReduced(bailout) > 0) {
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
    Panel(const Fractal &fractal, const Orbit &orbit, uint32_t aa, const std::string &split)
        : m_Orbit(orbit), m_Cap(fractal.GetNumIterations<uint32_t>()),
          m_Limit(split == "edge" || split == "interior" || split == "repeat" ? m_Cap : TailLimit)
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
        if (split == "legacy") {
            // LAv3NativeCheck.Replay.location, with wrapping 32-bit jitter.
            const auto next = [](uint32_t n) { return 1664525u * n + 1013904223u; };
            constexpr uint64_t range = uint64_t{1} << 32;
            for (uint32_t i = 0; i < 512; ++i) {
                const auto x = next(next(i + 1)), y = next(x);
                warp(((i % 32) * range + x) * columns / (32 * range),
                     ((i / 32) * range + y) * bands / (16 * range));
            }
        } else if (split == "edge" || split == "interior") {
            // One physical warp per stratum. Use full tiles only, disjoint
            // from both the training set and the four earlier holdout warps.
            for (size_t j = 0; j < 4; ++j) {
                for (size_t i = 0; i < 4; ++i) {
                    if ((i == 0 || i == 3 || j == 0 || j == 3) == (split == "edge"))
                        warp((2 * i + 1) * (w * aa / 16) / 8, (2 * j + 1) * bands / 8);
                }
            }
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
        if (m_Limit == m_Cap) {
            m_Prefixes.resize(Pixels());
            m_Oracle.resize(Pixels());
            m_Skips.resize(Pixels());
        }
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
                    Finish(dc, dz, index, trace);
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
            for (unsigned i = 1; i < std::thread::hardware_concurrency(); ++i) {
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
        for (const auto &lane : lanes) {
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
    // Replay only the AT prefix already accepted by InitializePixel.
    // Compare raw z (not its lossy decode) to a power-of-two checkpoint.
    // A repeat before a guard failure would contradict determinism.
    void
    ScreenCycles(Table &native, const std::optional<Transform> &at)
    {
        for (size_t lane = 0; lane < Pixels(); ++lane) {
            const auto n = m_Baseline[lane].m_AtReturns;
            if (!n)
                continue;
            ASSERT_TRUE(at && at->StepLength && n * at->StepLength == m_Baseline[lane].m_AtIterations);
            const auto dc = m_Points[lane], c = at->getC(dc);
            Complex z{}, checkpoint{}, accelerated{};
            uint32_t saved = 0;
            for (uint32_t i = 1; i <= n; ++i) {
                z = z * z + c;
                if (m_Skips[lane])
                    continue;
                if (SameState(z, checkpoint)) {
                    ASSERT_EQ(n, m_Cap / at->StepLength);
                    const auto remaining = (n - i) % (i - saved);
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
            ASSERT_TRUE(!m_Skips[lane] || SameState(accelerated, z));
        }
    }

    // Recompute full-coordinate orbits at two precisions. Zero is an
    // unresolved earliest escape, including disagreement between precisions.
    uint32_t
    Direct(const Fractal &fractal, uint32_t aa, size_t x, size_t y, uint32_t guardBits) const
    {
        const auto bits = HighPrecision::defaultPrecisionInBits();
        MPIRPrecision precision(bits + guardBits);
        const auto &box = fractal.GetPtz();
        const auto cx = box.GetMinX() + box.GetDeltaX(fractal.GetRenderWidth(), aa) * HighPrecision{x};
        const auto cy = box.GetMaxY() - box.GetDeltaY(fractal.GetRenderHeight(), aa) * HighPrecision{y};
        const HighPrecision two{2}, bailout{256};
        HighPrecision real{0}, imag{0};
        const auto limit = std::min(m_Cap, bits > 4096 ? 1024u : 250'000u);
        for (uint32_t n = 0; n < limit; ++n) {
            const auto next = real * real - imag * imag + cx;
            imag = two * real * imag + cy;
            real = next;
            if (real * real + imag * imag > bailout)
                return n + 1;
        }
        return limit == m_Cap ? limit + 1 : 0;
    }

    void
    Evidence(const Fractal &fractal, uint32_t aa, std::ofstream &out)
    {
        // Deep panels have billion-update caps. Prioritize all changed
        // classifications and the largest changed count in each warp.
        for (size_t w = 0; w < Warps(); ++w) {
            const auto difference = [&](size_t i) {
                const auto n = m_Latest[i].m_Count, b = m_Baseline[i].m_Count;
                return std::max(n,b) - std::min(n,b);
            };
            size_t worst = m_Bounds[w];
            for (size_t i = worst; i < m_Bounds[w + 1]; ++i)
                if (difference(i) > difference(worst))
                    worst = i;
            for (size_t i = m_Bounds[w]; i < m_Bounds[w + 1]; ++i) {
                const auto &p = m_Latest[i];
                ASSERT_TRUE(!p.m_Open && p.m_AtIterations == m_Baseline[i].m_AtIterations);
                const auto x = m_First[w].first + (i % 16), y = m_First[w].second + (i % 32) / 16;
                const bool flip = (p.m_Count == m_Cap) != (m_Baseline[i].m_Count == m_Cap);
                if (!m_Oracle[i] && difference(i) && (m_Cap < 10'000'000 || flip || i == worst)) {
                    const auto n = Direct(fractal, aa, x, y, 64);
                    // UINT32_MAX memoizes an inconclusive prefix.
                    m_Oracle[i] = n && n == Direct(fractal, aa, x, y, 192) ? n : UINT32_MAX;
                }
                out << ' ' << x << ' ' << y << ' ' << (m_Oracle[i] == UINT32_MAX ? 0 : m_Oracle[i])
                    << ' ' << p.m_AtReturns << ' ' << m_Skips[i] << ' ' << p.m_FirstDifference
                    << ' ' << p.m_OldSpan << ' ' << p.m_NewSpan << ' ' << p.m_LaResets;
            }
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
        const HighPrecision two{2}, bailout{256};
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
                if (real * real + imag * imag > bailout)
                    break;
            }
            const auto &lane = m_Baseline[m_Bounds[warp]];
            output << "direct " << aa << ' ' << x << ' ' << y << ' ' << n << ' '
                   << (n == limit && n < m_Cap ? "open" : "complete") << ' ' << lane.m_Count << ' '
                   << (lane.m_Open ? "open" : "complete") << '\n';
        }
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

    // Rebuild from actual orbit samples with native Step and Composite,
    // including the junction restrictions. Construction minima are dead
    // once the cuts are fixed. The terminal entry supplies only its Ref.
    void
    Emit(const Hierarchy &cuts, Table &table) const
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
            if (at.Usable(radius))
                return at;
        }
        return std::nullopt;
    }
};

// Native construction fixtures use the same uncompressed, periodic reference and
// worker partitioning as the renderer. No rendering or GPU timing is involved.
template <class Sample, class Mantissa>
void
CaptureConstruction(size_t view, const std::string &format)
{
    MPIRPrecision restore(HighPrecision::defaultPrecisionInBits());
    Fractal fractal(8, 8, nullptr, false, UINT64_MAX, true, GpuMode::Disabled);
    fractal.GetRenderPool()->Drain();
    fractal.SetResultsAutosave(AddPointOptions::DontSave);
    fractal.View(view, false);
    fractal.SetIterType(IterTypeEnum::Bits32);
    fractal.ResetDimensions(view == 28 ? 768 : 1080, view == 28 ? 320 : 1080, 1);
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
        RenderTests::OutputDirectory() / ("construction-" + std::to_string(view) + "-" + format);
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
    std::ofstream records(path.string() + ".dat"), counts(path.string() + ".counts");
    for (uint32_t aa : {1u, 4u}) {
        if (aa != 1 && view != 14)
            continue;
        Panel<Sample, Mantissa> train(fractal, *orbit, aa, "train"), test(fractal, *orbit, aa, "test");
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
        evaluate("native", *native, *native, nullptr);
        test.CheckDirect(fractal, aa, output);
        if (view == 5) {
            Panel<Sample, Mantissa> legacy(fractal, *orbit, aa, "legacy");
            run("native", *native, *native, nullptr, legacy, "legacy");
        }
        const Construction<Sample, Mantissa> builder(*orbit, *native, parameters, train);
        const auto custom = [&](const std::string &name, const Hierarchy &cuts) {
            Table table{parameters, AddPointOptions::DontSave, L"", L""};
            builder.Emit(cuts, table);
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

} // namespace

TEST(LAConstructionNativeTables)
{
    if (!TestFramework::CurrentOptions().ExportCpuProofTraces) {
        return;
    }
    std::filesystem::create_directories(RenderTests::OutputDirectory());
    for (size_t view : {5, 14, 28, 25}) {
        CaptureConstruction<HDRFloat<float>, float>(view, "hdr32");
        CaptureConstruction<HDRFloat<double>, double>(view, "hdr64");
        if (view == 25) {
            CaptureConstruction<float, float>(view, "fp32");
            CaptureConstruction<double, double>(view, "fp64");
        }
    }
}
