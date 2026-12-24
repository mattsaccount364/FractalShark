#include "stdafx.h"

#include "GPU_LAReference.h"
#include "GPU_Render.h"
#include "LAStudy.h"
#include "LAstep.h"
#include "PerturbationResultsHelpers.h"
#include "TestFramework.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <vector>

// Perturb.cuh requires the GPU orbit and compression declarations above.
#include "../FractalSharkGpuLib/Perturb.cuh"

// The native renderer pads each row to a multiple of the block width.
// Use its indexing convention even for the sparse diagnostic launches.
namespace FractalShark {

static __device__ size_t
ConvertLocToIndex(size_t x, size_t y, size_t width)
{
    constexpr auto blockWidth = GPURenderer::NB_THREADS_W;
    return y * ((width + blockWidth - 1) / blockWidth * blockWidth) + x;
}

} // namespace FractalShark
#include "../FractalSharkGpuLib/LAKernel.cuh"
#include "../FractalSharkGpuLib/LAv3Kernel.cuh"

namespace FractalShark::Tests {

namespace LAStudy {
namespace {
using Orbit = GPUPerturbSingleResults<uint32_t, PairNumber, PerturbExtras::Disable>;
using Table = GPU_LAReference<uint32_t, PairNumber, PairMantissa>;
using Row = GPU_LAInfoDeep<uint32_t, PairNumber, PairMantissa>;
using Complex = Row::HDRFloatComplex;
// Keep the historical walker ID for archived controls. ID 6 is the
// paired screen plus exact AT recurrence used by the renderer.
constexpr int RendererCode = 6;
using NativePolicy =
    FractalShark::LAv3::RenderPolicyFor<uint32_t, PairNumber, PairMantissa, PerturbExtras::Disable>;

constexpr int Warp = 32;
constexpr int BlockWidth = GPURenderer::NB_THREADS_W;
constexpr int BlockHeight = GPURenderer::NB_THREADS_H;
constexpr size_t Pixels = size_t(Width) * Height;
static_assert(Width % BlockWidth == 0 && Height % BlockHeight == 0);
static_assert(BlockWidth == 16 && BlockWidth * BlockHeight % Warp == 0);

struct Stream {
    cudaStream_t Handle{};
    Stream() { ASSERT_EQ(cudaStreamCreate(&Handle), cudaSuccess); }
    ~Stream() { cudaStreamDestroy(Handle); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
};

struct Event {
    cudaEvent_t Handle{};
    Event() { ASSERT_EQ(cudaEventCreate(&Handle), cudaSuccess); }
    ~Event() { cudaEventDestroy(Handle); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
};

template <class T> struct Buffer {
    T *Data{};
    explicit Buffer(size_t size) { ASSERT_EQ(cudaMalloc(&Data, size * sizeof(T)), cudaSuccess); }
    ~Buffer() { cudaFree(Data); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

struct Bits {
    int32_t Exponent;
    uint32_t Head;
    uint32_t Tail;
    bool operator==(const Bits &) const = default;
};

__device__ Bits
Capture(PairNumber value)
{
    const auto m = value.getMantissa();
    return {value.getExp(), __float_as_uint(m.d.head), __float_as_uint(m.d.tail)};
}

struct Handoff {
    unsigned AfterAT, Count, Cursor;
    Bits X, Y;
    bool operator==(const Handoff &) const = default;
};

struct Work {
    unsigned Stages, RejectedStages, Attempts, NoFuel, DC, DZ, Accepted, Resets;
    unsigned StageZero, StageOne, Groups, Unique, TailResets, TailGroups, TailUnique;
    unsigned Probes, Screened, AllScreened, Errors;
};
struct Lane {
    Handoff Input;
    Work Cost;
    unsigned Count;
};

// Count issue groups and distinct row addresses at the instrumentation
// site. These are logical addresses, not DRAM transactions or an assumed
// machine latency. Separate launches below measure the unobserved kernels.
__device__ void
Visit(unsigned address, unsigned &groups, unsigned &unique)
{
    const auto mask = __activemask();
    const auto peers = __match_any_sync(mask, address);
    const int lane = (threadIdx.y * BlockWidth + threadIdx.x) % Warp;
    groups += lane == __ffs(mask) - 1;
    unique += lane == __ffs(peers) - 1;
}

// Both visitors consume the actual uploaded coefficients. All counters
// are private to the thread, including the leaders selected by Visit.
struct Observed {
    const Table &Data;
    Work &Cost;
    unsigned &AfterAT;

    __device__ bool
    IsValid() const
    {
        return Data.IsValid();
    }
    __device__ unsigned
    GetLAStageCount() const
    {
        return Data.GetLAStageCount();
    }
    __device__ unsigned
    getLAIndex(unsigned i) const
    {
        return Data.getLAIndex(i);
    }
    __device__ unsigned
    getMacroItCount(unsigned i) const
    {
        return Data.getMacroItCount(i);
    }

    __device__ bool
    IsLAStageInvalid(unsigned stage, Complex dc) const
    {
        ++Cost.Stages;
        const auto reject = Data.IsLAStageInvalid(stage, dc);
        Cost.RejectedStages += reject;
        return reject;
    }

    __device__ void
    InitializePixel(unsigned limit, const Complex &dc, unsigned &count, Complex &delta) const
    {
        Data.InitializePixel(limit, dc, count, delta);
        AfterAT = count;
    }

    __device__ auto
    getLA(unsigned start, Complex dz, const Complex &dc, unsigned slot, unsigned n, unsigned limit) const
    {
        ++Cost.Attempts;
        Visit(start + slot, Cost.Groups, Cost.Unique);
        const auto step = Data.getLA(start, dz, dc, slot, n, limit);
        if (step.unusable) {
            const auto &entry = Data.GetRow(start + slot);
            if (n + entry.GetLAi().StepLength > limit)
                ++Cost.NoFuel;
            else if (FractalShark::LA::IsThresholdExceeded(dc, entry.LAThresholdC))
                ++Cost.DC;
            else
                ++Cost.DZ;
        }
        return step;
    }

    __device__ void
    LaJump(unsigned stage, unsigned, unsigned, unsigned, const Complex &)
    {
        ++Cost.Accepted;
        Cost.StageZero += stage == 0;
        Cost.StageOne += stage == 1;
    }

    __device__ void
    LaOutput(const Complex &, const Complex &, bool reset)
    {
        Cost.Resets += reset;
    }
};

struct ObservedTable {
    Observed &source;

    __device__ const auto &
    Row(unsigned stage, unsigned slot) const
    {
        return source.Data.GetRow(source.getLAIndex(stage) + slot);
    }
    __device__ void
    Attempt(unsigned stage, unsigned slot) const
    {
        auto &cost = source.Cost;
        ++cost.Attempts;
        Visit(source.getLAIndex(stage) + slot, cost.Groups, cost.Unique);
    }
    __device__ void
    RejectLimit(bool fuel) const
    {
        if (fuel)
            ++source.Cost.NoFuel;
        else
            ++source.Cost.DC;
    }
    __device__ void
    RejectDelta() const
    {
        ++source.Cost.DZ;
    }
    __device__ void
    Accepted(unsigned stage, bool reset) const
    {
        ++source.Cost.Accepted;
        source.Cost.StageZero += stage == 0;
        source.Cost.StageOne += stage == 1;
        source.Cost.Resets += reset;
    }
};

struct ObservedOrbit {
    Orbit &Data;
    Work &Cost;
    using SubType = PairMantissa;
    static constexpr bool IsHDR = true;
    struct SeqWorkspace : Orbit::SeqWorkspace {
        unsigned Next;
        __device__
        SeqWorkspace(ObservedOrbit &orbit, unsigned index)
            : Orbit::SeqWorkspace(orbit.Data, index), Next{index + 1}
        {
            ++orbit.Cost.TailResets;
        }
    };
    __device__ unsigned
    GetCountOrbitEntries() const
    {
        return Data.GetCountOrbitEntries();
    }
    __device__ void
    GetIterSeq(SeqWorkspace &workspace)
    {
        Visit(workspace.Next++, Cost.TailGroups, Cost.TailUnique);
        Data.GetIterSeq(workspace);
    }
    bool Expected{};
    __device__ void
    Predict(const SeqWorkspace &w, const PairNumber &x, const PairNumber &y, unsigned cursor)
    {
        Expected = cursor < Data.GetCountOrbitEntries() - 1 && NativePolicy::SkipPair(w.zx, w.zy, x, y);
        const auto mask = __activemask();
        const auto qualifying = __ballot_sync(mask, Expected);
        Cost.Screened += Expected;
        if ((threadIdx.y * BlockWidth + threadIdx.x) % Warp == __ffs(mask) - 1) {
            ++Cost.Probes;
            Cost.AllScreened += qualifying == mask;
        }
    }
    __device__ void
    Outcome(bool continued)
    {
        Cost.Errors += Expected && !continued;
    }
};

// Sample an actual entry to the perturbation loop before it mutates.
// Export integer component words, never decimal conversions of the pair.
constexpr size_t SampleStride = 4093;
constexpr size_t SampleCount = (Pixels + SampleStride - 1) / SampleStride;
struct Transition {
    Bits Ox, Oy, Dx, Dy, Zx, Zy, Sx, Sy, Ax, Ay, NextX, NextY, TotalX, TotalY, Norm, DeltaNorm;
    unsigned Within;
    unsigned Reset;
};

template <class T>
__device__ void
TraceTransition(Orbit &orbit, unsigned cursor, T ox, T oy, T a, T b, Transition &output)
{
    Orbit::SeqWorkspace w{orbit, cursor};
    const T sx = w.zx * T{2} + a;
    const T sy = w.zy * T{2} + b;
    T nx, ny;
    T::custom_perturb3(nx, ny, a, sx, b, sy, ox, oy);
    const auto x = Capture(w.zx);
    const auto y = Capture(w.zy);
    orbit.GetIterSeq(w);
    const T tx = w.zx + nx;
    const T ty = w.zy + ny;
    const T norm = HdrReduce(tx.square() + ty.square());
    const T delta = HdrReduce(nx.square() + ny.square());
    const bool within =
        norm.getMantissa() == PairMantissa{0.0f} || norm.compareToBothPositiveReduced(T{256.0f}) <= 0;
    output = {Capture(ox),
              Capture(oy),
              Capture(a),
              Capture(b),
              x,
              y,
              Capture(sx),
              Capture(sy),
              Capture(nx),
              Capture(ny),
              Capture(w.zx),
              Capture(w.zy),
              Capture(tx),
              Capture(ty),
              Capture(norm),
              Capture(delta),
              within,
              within && (HdrCompareToBothPositiveReducedLT(norm, delta) ||
                         cursor + 1 >= orbit.GetCountOrbitEntries() - 1)};
}

// Reconstruct a captured pair by raw assignment. A floating constructor
// would add the tail to the head and change some cancellation cases.
__device__ void
Restore(PairNumber &value, Bits bits)
{
    value.exp = bits.Exponent;
    value.mantissa.d.head = __uint_as_float(bits.Head);
    value.mantissa.d.tail = __uint_as_float(bits.Tail);
}

struct DecisionPoint {
    unsigned Count, Cursor;
    Transition Step;
};

// Capture at the actual commit/escape site. Reconstructing a trajectory
// from copied words at every step can add an extra normalization.
struct DecisionOrbit : ObservedOrbit {
    DecisionPoint *Rebase;
    DecisionPoint *Escape;
    unsigned Start;

    template <class T>
    __device__ void
    Record(bool reset, unsigned count, unsigned cursor, const T &ox, const T &oy, const T &a, const T &b)
    {
        constexpr unsigned prefix = 512;
        auto &point = reset ? Rebase : Escape;
        if (!point || count - Start >= prefix)
            return;
        point->Count = count;
        point->Cursor = cursor;
        TraceTransition(Data, cursor, ox, oy, a, b, point->Step);
        point = nullptr;
    }
};

// Price just the dependent scalar chain at the slowest measured pixel.
// Reusing its recorded handoff avoids counting AT or row traversal.
template <class Policy, class T>
__global__ void
TailLane(Orbit orbit,
         T dx,
         T dy,
         T centerX,
         T centerY,
         unsigned limit,
         unsigned index,
         Handoff input,
         unsigned *output)
{
    const T ox = dx * T(int(index % Width)) - centerX;
    const T oy = -dy * T(int(index / Width)) - centerY;
    T a, b;
    Restore(a, input.X);
    Restore(b, input.Y);
    FractalShark::LAv3::ScalarTail<Policy>(orbit, limit, ox, oy, input.Count, input.Cursor, a, b);
    *output = input.Count;
}

template <int Version>
__global__ void
Inspect(Orbit orbit,
        Table reference,
        PairNumber dx,
        PairNumber dy,
        PairNumber centerX,
        PairNumber centerY,
        unsigned limit,
        Lane *out,
        Transition *transitions,
        DecisionPoint *rebases,
        DecisionPoint *escapes)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    const PairNumber ox = dx * PairNumber(int(x)) - centerX;
    const PairNumber oy = -dy * PairNumber(int(y)) - centerY;
    const Complex dc{ox, oy};
    Complex delta{PairNumber{0}, PairNumber{0}};
    unsigned count{}, cursor{}, initial{};
    Work work{};
    Observed rows{reference, work, initial};
    if constexpr (Version == 2) {
        const auto read = [&](unsigned i) {
            PairNumber real, imag;
            orbit.GetIterRandom(i, real, imag);
            return Complex{real, imag};
        };
        Complex z{};
        FractalShark::LA::AdvancePixel(rows,
                                       limit,
                                       dc,
                                       orbit.GetCountOrbitEntries() - 1,
                                       orbit.GetPeriodMaybeZero(),
                                       read,
                                       count,
                                       cursor,
                                       delta,
                                       z,
                                       rows);
    } else {
        rows.InitializePixel(limit, dc, count, delta);
        const ObservedTable table{rows};
        FractalShark::LAv3::Traverse<FractalShark::LAv3::ClassicPolicy>(
            table, limit, dc, count, cursor, delta);
    }
    PairNumber a = delta.getRe(), b = delta.getIm();
    const Handoff input{initial, count, cursor, Capture(a), Capture(b)};
    const auto index = ConvertLocToIndex(x, y, Width);
    if (count < limit && index % SampleStride == 0)
        TraceTransition(orbit, cursor, ox, oy, a, b, transitions[index / SampleStride]);
    const auto sample = index / SampleStride;
    const bool observe = index % SampleStride == 0;
    if (observe) {
        rebases[sample].Count = limit;
        escapes[sample].Count = limit;
    }
    DecisionOrbit tail{{orbit, work},
                       observe ? rebases + sample : nullptr,
                       observe ? escapes + sample : nullptr,
                       count};
    FractalShark::LAv3::ScalarTail<FractalShark::LAv3::ClassicPolicy>(
        tail, limit, ox, oy, count, cursor, a, b);
    // Constructing the first workspace starts the scalar loop. Only
    // subsequent constructions correspond to actual scalar rebases.
    if (work.TailResets)
        --work.TailResets;
    out[ConvertLocToIndex(x, y, Width)] = {input, work, count};
}

std::ostream &
operator<<(std::ostream &out, const Bits &value)
{
    return out << ' ' << value.Exponent << ' ' << value.Head << ' ' << value.Tail;
}

// Row totals reflect per-lane work. Maxima charge a partially occupied
// warp for its longest lane. Physical lane order is 16 pixels by two rows.
struct Summary {
    uint64_t Stages{}, RejectedStages{}, Rows{}, NoFuel{}, DC{}, DZ{}, Accepted{}, Resets{};
    uint64_t StageZero{}, StageOne{}, Groups{}, Unique{}, TailResets{}, TailGroups{}, TailUnique{};
    uint64_t Probes{}, Screened{}, AllScreened{};
    uint64_t Scalar{}, WarpScalar{}, WarpRows{}, Entered{}, Capped{}, AfterAT{}, AfterLA{};
};

Summary
Summarize(const std::vector<Lane> &lanes, const std::vector<uint32_t> &counts, unsigned limit)
{
    Summary sum;
    for (size_t y = 0; y < Height; y += 2) {
        for (size_t x = 0; x < Width; x += BlockWidth) {
            uint64_t tailMax = 0;
            uint64_t rowMax = 0;
            for (size_t lane = 0; lane < Warp; ++lane) {
                const auto index = (y + lane / BlockWidth) * Width + x + lane % BlockWidth;
                const auto &entry = lanes[index];
                const auto &input = entry.Input;
                const auto &work = entry.Cost;
                ASSERT_EQ(entry.Count, counts[index]);
                ASSERT_TRUE(input.AfterAT <= input.Count && input.Count <= entry.Count &&
                            entry.Count <= limit);
                ASSERT_EQ(work.Attempts, work.Accepted + work.NoFuel + work.DC + work.DZ);
                ASSERT_TRUE(work.Resets <= work.Accepted);
                const uint64_t attempts = entry.Count - input.Count + (entry.Count != limit);
                sum.Stages += work.Stages;
                sum.RejectedStages += work.RejectedStages;
                sum.Rows += work.Attempts;
                sum.NoFuel += work.NoFuel;
                sum.DC += work.DC;
                sum.DZ += work.DZ;
                sum.Accepted += work.Accepted;
                sum.Resets += work.Resets;
                sum.StageZero += work.StageZero;
                sum.StageOne += work.StageOne;
                sum.Groups += work.Groups;
                sum.Unique += work.Unique;
                sum.TailResets += work.TailResets;
                sum.TailGroups += work.TailGroups;
                sum.TailUnique += work.TailUnique;
                sum.Screened += work.Screened;
                sum.AllScreened += work.AllScreened;
                sum.Probes += work.Probes;
                ASSERT_EQ(work.Errors, 0u);
                sum.Scalar += attempts;
                sum.Entered += input.Count < limit;
                sum.Capped += entry.Count == limit;
                sum.AfterAT += input.AfterAT;
                sum.AfterLA += input.Count;
                tailMax = std::max(tailMax, attempts);
                rowMax = std::max(rowMax, uint64_t(work.Attempts));
            }
            sum.WarpScalar += tailMax;
            sum.WarpRows += rowMax;
        }
    }
    return sum;
}

void
WriteSummary(std::ofstream &out, int builder, int traversal, bool at, const Summary &s)
{
    out << builder << ' ' << traversal << ' ' << at << ' ' << Pixels << ' ' << s.Stages << ' '
        << s.RejectedStages << ' ' << s.Rows << ' ' << s.NoFuel << ' ' << s.DC << ' ' << s.DZ << ' '
        << s.Accepted << ' ' << s.Resets << ' ' << s.StageZero << ' ' << s.StageOne << ' ' << s.Groups
        << ' ' << s.Unique << ' ' << s.TailResets << ' ' << s.TailGroups << ' ' << s.TailUnique << ' '
        << s.Scalar << ' ' << s.WarpScalar << ' ' << s.WarpRows << ' ' << s.Entered << ' ' << s.Capped
        << ' ' << s.AfterAT << ' ' << s.AfterLA << ' ' << s.Probes << ' ' << s.Screened << ' '
        << s.AllScreened << '\n';
    out.flush();
    ASSERT_TRUE(out.good());
}

struct Case {
    int Builder;
    int Traversal;
    bool At;
    const Table &Reference;
};

class Raster {
    const PairPanel &m_Panel;
    Stream m_Queue;
    Event m_Begin;
    Event m_End;
    Buffer<unsigned> m_Device{Pixels};
    std::unique_ptr<Orbit> m_Orbit;
    std::vector<unsigned> m_Counts;
    dim3 m_Grid{Width / BlockWidth, Height / BlockHeight};
    dim3 m_Block{BlockWidth, BlockHeight};

public:
    explicit Raster(const PairPanel &p) : m_Panel{p}, m_Counts(Pixels)
    {
        m_Orbit =
            std::make_unique<Orbit>(p.Size, p.Size, p.Period, p.Cx, p.Cy, p.Points, m_Queue.Handle);
        ASSERT_EQ(m_Orbit->CheckValid(), static_cast<uint32_t>(cudaSuccess));
        ASSERT_EQ(cudaStreamSynchronize(m_Queue.Handle), cudaSuccess);
    }

    cudaStream_t
    StreamHandle() const
    {
        return m_Queue.Handle;
    }

    // The event interval contains exactly the native kernel. The wall
    // interval adds a full count readback and a stream wait. Comparisons,
    // resource creation and diagnostics are outside both intervals.
    const std::vector<unsigned> &
    Run(const Case &c, int block, int rank, int group, std::ofstream &timing)
    {
        const auto &p = m_Panel;
        const auto stream = m_Queue.Handle;
        const auto start = std::chrono::steady_clock::now();
        ASSERT_EQ(cudaEventRecord(m_Begin.Handle, stream), cudaSuccess);
        if (c.Traversal == 2) {
            mandel_1xHDR_float_perturb_lav2<unsigned,
                                            PairNumber,
                                            PairMantissa,
                                            LAv2Mode::Full,
                                            PerturbExtras::Disable>
                <<<m_Grid, m_Block, 0, stream>>>(m_Device.Data,
                                                 AntialiasedColors{},
                                                 *m_Orbit,
                                                 c.Reference,
                                                 Width,
                                                 Height,
                                                 1,
                                                 p.Cx,
                                                 p.Cy,
                                                 p.Dx,
                                                 p.Dy,
                                                 p.CenterX,
                                                 p.CenterY,
                                                 p.Limit);
        } else {
            const auto launch = [&]<class Policy>() {
                mandel_1xHDR_float_perturb_lav3<unsigned,
                                                PairNumber,
                                                PairMantissa,
                                                PerturbExtras::Disable,
                                                Policy><<<m_Grid, m_Block, 0, stream>>>(m_Device.Data,
                                                                                        *m_Orbit,
                                                                                        c.Reference,
                                                                                        Width,
                                                                                        Height,
                                                                                        p.Dx,
                                                                                        p.Dy,
                                                                                        p.CenterX,
                                                                                        p.CenterY,
                                                                                        p.Limit);
            };
            if (c.Traversal == RendererCode)
                launch.template operator()<NativePolicy>();
            else {
                ASSERT_EQ(c.Traversal, 3);
                launch.template operator()<FractalShark::LAv3::ClassicPolicy>();
            }
        }
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(m_End.Handle, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(m_Counts.data(),
                                  m_Device.Data,
                                  Pixels * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        float ms{};
        ASSERT_EQ(cudaEventElapsedTime(&ms, m_Begin.Handle, m_End.Handle), cudaSuccess);
        timing << group << ' ' << block << ' ' << rank << ' ' << c.Builder << ' ' << c.Traversal << ' '
               << c.At << ' ' << c.Reference.HasUsableAT() << ' '
               << static_cast<uint64_t>(double(ms) * 1e6 + .5) << ' '
               << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
        timing.flush();
        ASSERT_TRUE(timing.good());
        return m_Counts;
    }

    void
    Boundaries(const Case &c,
               const std::vector<Lane> &lanes,
               const Buffer<DecisionPoint> &resets,
               const Buffer<DecisionPoint> &escapes,
               std::ostream &out)
    {
        const auto &p = m_Panel;
        const auto stream = m_Queue.Handle;
        std::vector<DecisionPoint> points(SampleCount);
        for (const auto *source : {resets.Data, escapes.Data}) {
            ASSERT_EQ(cudaMemcpyAsync(points.data(),
                                      source,
                                      SampleCount * sizeof(DecisionPoint),
                                      cudaMemcpyDeviceToHost,
                                      stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            for (size_t i = 0; i < SampleCount; ++i) {
                const auto &point = points[i];
                if (point.Count == p.Limit)
                    continue;
                const auto index = i * SampleStride;
                const auto &lane = lanes[index];
                const auto &s = point.Step;
                ASSERT_TRUE(s.Within ? point.Count < lane.Count : point.Count == lane.Count);
                ASSERT_TRUE(source == resets.Data ? (s.Within && s.Reset) : (!s.Within && !s.Reset));
                out << c.Builder << ' ' << c.Traversal << ' ' << c.At << ' ' << index << ' ' << p.Limit
                    << ' ' << p.Size << ' ' << lane.Input.AfterAT << ' ' << point.Count << ' '
                    << point.Cursor << ' ' << lane.Count << s.Dx << s.Dy << s.Ox << s.Oy << s.Zx << s.Zy
                    << s.Sx << s.Sy << s.Ax << s.Ay << s.NextX << s.NextY << s.TotalX << s.TotalY
                    << s.Norm << s.DeltaNorm << ' ' << s.Within << ' ' << s.Reset << '\n';
            }
        }
        out.flush();
        ASSERT_TRUE(out.good());
    }

    void
    Longest(const Case &c, const std::vector<Lane> &lanes, std::ostream &out)
    {
        const auto &p = m_Panel;
        const auto stream = m_Queue.Handle;
        const auto scalar = [&](const Lane &v) {
            return v.Count - v.Input.Count + (v.Count != p.Limit);
        };
        const auto slowest = [&](const auto &cost) {
            return unsigned(
                std::max_element(lanes.begin(),
                                 lanes.end(),
                                 [&](const Lane &a, const Lane &b) { return cost(a) < cost(b); }) -
                lanes.begin());
        };
        const auto index = slowest(scalar);
        const auto row = slowest([](const Lane &v) { return v.Cost.Attempts; });
        const auto &lane = lanes[index];
        out << c.Builder << ' ' << c.At << ' ' << index << ' ' << scalar(lane) << ' '
            << lane.Cost.Screened << ' ' << lane.Cost.TailResets << ' ' << lane.Input.AfterAT << ' '
            << lane.Input.Count << ' ' << lane.Count << ' ' << row << ' ' << lanes[row].Cost.Attempts;
        const auto replay = [&]<class Policy>() {
            ASSERT_EQ(cudaEventRecord(m_Begin.Handle, stream), cudaSuccess);
            TailLane<Policy><<<1, 1, 0, stream>>>(
                *m_Orbit, p.Dx, p.Dy, p.CenterX, p.CenterY, p.Limit, index, lane.Input, m_Device.Data);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            ASSERT_EQ(cudaEventRecord(m_End.Handle, stream), cudaSuccess);
            unsigned count{};
            ASSERT_EQ(
                cudaMemcpyAsync(&count, m_Device.Data, sizeof(count), cudaMemcpyDeviceToHost, stream),
                cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(count, lane.Count);
            float ms{};
            ASSERT_EQ(cudaEventElapsedTime(&ms, m_Begin.Handle, m_End.Handle), cudaSuccess);
            out << ' ' << static_cast<uint64_t>(double(ms) * 1e6 + .5);
        };
        replay.template operator()<FractalShark::LAv3::ClassicPolicy>();
        replay.template operator()<NativePolicy>();
        out << '\n';
        out.flush();
        ASSERT_TRUE(out.good());
    }

    std::vector<Lane>
    Trace(const Case &c, std::ofstream &sample, std::ostream *decisions)
    {
        Buffer<Lane> buffer(Pixels);
        Buffer<Transition> transitions(SampleCount);
        Buffer<DecisionPoint> resets(SampleCount);
        Buffer<DecisionPoint> escapes(SampleCount);
        const auto stream = m_Queue.Handle;
        const auto &p = m_Panel;
        const auto inspect = [&]<int Version>() {
            Inspect<Version><<<m_Grid, m_Block, 0, stream>>>(*m_Orbit,
                                                             c.Reference,
                                                             p.Dx,
                                                             p.Dy,
                                                             p.CenterX,
                                                             p.CenterY,
                                                             p.Limit,
                                                             buffer.Data,
                                                             transitions.Data,
                                                             resets.Data,
                                                             escapes.Data);
        };
        if (c.Traversal == 2)
            inspect.template operator()<2>();
        else
            inspect.template operator()<3>();
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        std::vector<Lane> result(Pixels);
        std::vector<Transition> steps(SampleCount);
        ASSERT_EQ(cudaMemcpyAsync(
                      result.data(), buffer.Data, Pixels * sizeof(Lane), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(steps.data(),
                                  transitions.Data,
                                  SampleCount * sizeof(Transition),
                                  cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (size_t i = 0; i < SampleCount; ++i) {
            const auto j = i * SampleStride;
            const auto &lane = result[j];
            const auto &v = lane.Input;
            const auto &s = steps[i];
            sample << c.Builder << ' ' << c.Traversal << ' ' << c.At << ' ' << j << ' ' << p.Limit << ' '
                   << p.Size << ' ' << v.AfterAT << ' ' << v.Count << ' ' << v.Cursor << ' '
                   << lane.Count << v.X << v.Y;
            if (v.Count < p.Limit) {
                ASSERT_TRUE(v.X == s.Dx && v.Y == s.Dy);
                sample << s.Ox << s.Oy << s.Zx << s.Zy << s.Sx << s.Sy << s.Ax << s.Ay << s.NextX
                       << s.NextY << s.TotalX << s.TotalY << s.Norm << s.DeltaNorm << ' ' << s.Within
                       << ' ' << s.Reset;
            }
            sample << '\n';
        }
        sample.flush();
        ASSERT_TRUE(sample.good());
        if (decisions)
            Boundaries(c, result, resets, escapes, *decisions);
        return result;
    }
};

void
CheckNative(const std::filesystem::path &directory,
            unsigned view,
            int version,
            const std::vector<uint32_t> &counts)
{
    const auto file = "frame-" + std::to_string(view) + "-" + std::to_string(version) + ".bin";
    const auto path = directory / file;
    if (!std::filesystem::exists(path))
        return;
    std::vector<uint64_t> native(Pixels);
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char *>(native.data()), Pixels * sizeof(uint64_t));
    ASSERT_TRUE(input.good());
    ASSERT_EQ(input.peek(), std::char_traits<char>::eof());
    ASSERT_TRUE(std::equal(native.begin(), native.end(), counts.begin()));
}
} // namespace

void
MeasurePair(const PairPanel &panel,
            const PairTable &second,
            unsigned view,
            const std::filesystem::path &directory,
            bool profile,
            bool diagnostics,
            bool crossed)
{
    ASSERT_EQ(panel.Width, Width);
    ASSERT_EQ(panel.Height, Height);
    const auto suffix = std::to_string(view) + ".txt";
    std::ofstream timing(directory / ("pair-" + suffix));
    std::ofstream totals(directory / ("work-" + suffix));
    std::ofstream samples(directory / ("steps-" + suffix));
    std::ofstream comparisons(directory / ("compare-" + suffix));
    timing << "group block rank builder traversal at enabled gpuNs readbackNs\n";
    totals
        << "builder traversal at pixels stages rejected rows fuel dc dz accepted resets stage0 stage1 "
           "rowGroups uniqueRows rebases tailGroups uniqueOrbit scalar warpScalar warpRows entered "
           "capped afterAt afterLA probes screened allScreened\n";
    comparisons << "group counts handoffs activeAfterAT activeCount activeCursor activeDelta\n";
    Raster raster{panel};
    Table a{second, raster.StreamHandle()};
    Table b{panel.Table, raster.StreamHandle()};
    ASSERT_EQ(a.CheckValid(), unsigned(cudaSuccess));
    ASSERT_EQ(b.CheckValid(), unsigned(cudaSuccess));
    ASSERT_EQ(cudaStreamSynchronize(raster.StreamHandle()), cudaSuccess);
    auto noA = a.WithoutTransform();
    auto noB = b.WithoutTransform();
    ASSERT_TRUE(!noA.HasUsableAT() && !noB.HasUsableAT());
    // Keep the builder, upload, transform and physical cap fixed for
    // verification. Also time the production pair against native v2.
    if (!crossed) {
        const Case baseline{3, 3, true, b};
        const auto qualify = [&] {
            constexpr int code = RendererCode;
            const Case candidate{3, code, true, b};
            const auto first = raster.Run(baseline, -1, 0, code, timing);
            ASSERT_TRUE(first == raster.Run(candidate, -1, 1, code, timing));
            if (profile)
                return;
            CheckNative(directory, view, 3, first);
            const auto time =
                [&](int group, int blocks, const Case &left, const std::vector<unsigned> &leftCounts) {
                    for (int block = 0; block < blocks; ++block) {
                        for (int rank = 0; rank < 4; ++rank) {
                            const bool right = (rank == 1 || rank == 2) != bool(block & 1);
                            const auto &v =
                                raster.Run(right ? candidate : left, block, rank, group, timing);
                            ASSERT_TRUE(v == (right ? first : leftCounts));
                        }
                    }
                };
            const auto file = "candidate-" + std::to_string(view) + ".bin";
            std::ofstream raw(directory / file, std::ios::binary);
            raw.write(reinterpret_cast<const char *>(first.data()), first.size() * sizeof(unsigned));
            raw.close();
            ASSERT_TRUE(raw.good());
            time(code, Blocks, baseline, first);
            const Case previous{2, 2, true, a};
            const auto old = raster.Run(previous, -1, 0, 0, timing);
            CheckNative(directory, view, 2, old);
            time(0, Blocks, previous, old);
            // Cross-check changes of table generation and transform availability
            // independently. Disabling a transform can change the pixel count.
            const auto check = [&](int group, int builder, bool at, const Table &rows) {
                const auto ref = raster.Run({builder, 3, at, rows}, -1, 0, group, timing);
                ASSERT_TRUE(ref == raster.Run({builder, code, at, rows}, -1, 1, group, timing));
            };
            check(1, 2, true, a);
            if (a.HasUsableAT())
                check(2, 2, false, noA);
            if (b.HasUsableAT())
                check(3, 3, false, noB);
        };
        qualify();
        if (diagnostics && !profile) {
            std::ofstream chains(directory / ("chains-" + suffix));
            std::ofstream decisions(directory / ("decisions-" + suffix));
            chains << "builder at index attempts screened rebases afterAT afterLA count rowIndex rows "
                      "tailNs screenNs\n";
            const auto inspect = [&](const Case &c) {
                const auto counts = raster.Run(c, -2, 0, 0, timing);
                const auto lanes = raster.Trace(c, samples, &decisions);
                WriteSummary(
                    totals, c.Builder, c.Traversal, c.At, Summarize(lanes, counts, panel.Limit));
                raster.Longest(c, lanes, chains);
            };
            inspect(baseline);
            if (b.HasUsableAT())
                inspect({3, 3, false, noB});
        }
        return;
    }

    const auto pair = [&](int group, const Case &left, const Case &right) {
        std::vector<unsigned> first = raster.Run(left, -1, 0, group, timing);
        std::vector<unsigned> secondCounts = raster.Run(right, -1, 1, group, timing);
        if (profile)
            return;
        if (group == 0) {
            CheckNative(directory, view, 2, first);
            CheckNative(directory, view, 3, secondCounts);
            for (const int version : {2, 3}) {
                const auto &counts = version == 2 ? first : secondCounts;
                const auto file =
                    "pair-" + std::to_string(view) + "-" + std::to_string(version) + ".bin";
                std::ofstream raw(directory / file, std::ios::binary);
                raw.write(reinterpret_cast<const char *>(counts.data()),
                          counts.size() * sizeof(unsigned));
                raw.close();
                ASSERT_TRUE(raw.good());
            }
        }
        for (int block = 0; block < Blocks; ++block) {
            for (int rank = 0; rank < 4; ++rank) {
                const bool useRight = (rank == 1 || rank == 2) != bool(block & 1);
                const auto &measured = raster.Run(useRight ? right : left, block, rank, group, timing);
                ASSERT_TRUE(measured == (useRight ? secondCounts : first));
            }
        }
        if (!diagnostics)
            return;
        const auto firstLanes = raster.Trace(left, samples, nullptr);
        const auto secondLanes = raster.Trace(right, samples, nullptr);
        WriteSummary(
            totals, left.Builder, left.Traversal, left.At, Summarize(firstLanes, first, panel.Limit));
        WriteSummary(totals,
                     right.Builder,
                     right.Traversal,
                     right.At,
                     Summarize(secondLanes, secondCounts, panel.Limit));
        size_t counts{}, handoffs{}, transform{}, fuel{}, cursor{}, values{};
        for (size_t i = 0; i < Pixels; ++i) {
            const auto &x = firstLanes[i].Input;
            const auto &y = secondLanes[i].Input;
            counts += first[i] != secondCounts[i];
            handoffs += x != y;
            if (x.Count < panel.Limit || y.Count < panel.Limit) {
                transform += x.AfterAT != y.AfterAT;
                fuel += x.Count != y.Count;
                cursor += x.Cursor != y.Cursor;
                values += x.X != y.X || x.Y != y.Y;
            }
        }
        comparisons << group << ' ' << counts << ' ' << handoffs << ' ' << transform << ' ' << fuel
                    << ' ' << cursor << ' ' << values << '\n';
        comparisons.flush();
        ASSERT_TRUE(comparisons.good());
    };
    // Price the user-visible comparison first. Then isolate the traversal
    // on each fixed generation, with and without the optional transform.
    pair(0, {2, 2, true, a}, {3, 3, true, b});
    if (profile)
        return;
    pair(1, {2, 2, true, a}, {2, 3, true, a});
    pair(2, {3, 2, true, b}, {3, 3, true, b});
    if (a.HasUsableAT())
        pair(3, {2, 2, false, noA}, {2, 3, false, noA});
    if (b.HasUsableAT())
        pair(4, {3, 2, false, noB}, {3, 3, false, noB});
}
// Apply the 64-significand-bit reconstruction after rounding for the
// existing HDR64 renderer. Independent Q exponents stay packed until
// an admitted row actually needs their values.
namespace {
using Real64 = HDRFloat<double>;
using Complex64 = HDRFloatComplex<double>;
using Rows64 = GPU_LAReference<unsigned, Real64, double>;
using Row64 = GPU_LAInfoDeep<unsigned, Real64, double>;
using Orbit64 = GPUPerturbSingleResults<unsigned, Real64, PerturbExtras::Disable>;

enum class Route { Previous, Linear, Square, Selective };

__device__ Real64
Decode(int32_t code)
{
    if (!code)
        return Real64{0.0};
    const double m = double(code & 255) / 128;
    return {code >> 9, (code & 256) ? -m : m};
}

__device__ bool
Leading(const Complex64 &value, int &bin)
{
    const double x = fabs(value.getRe().getMantissa());
    const double y = fabs(value.getIm().getMantissa());
    if (!isfinite(x) || !isfinite(y))
        return false;
    const int field = (__double2hiint(fmax(x, y)) >> 20) & 2047;
    if (!field)
        return false;
    bin = value.getExp() + field - 1023;
    return true;
}

// JetRoute.relative bounds the *stored* square compared to the linear
// result. It cannot certify the truncation of the jet itself.
__device__ bool
Small(PackedSquare q, const Complex64 &prepared, const Complex64 &linear)
{
    if (!q.Real && !q.Imag)
        return true;
    int u{}, l{};
    if (!Leading(prepared, u) || !Leading(linear, l))
        return false;
    const int e = q.Real && q.Imag ? max(q.Real >> 9, q.Imag >> 9) : (q.Real ? q.Real : q.Imag) >> 9;
    constexpr int budget = 24;
    return int64_t(e) + 2LL * u + 6 + budget <= l;
}

template <Route Method> struct JetTable {
    const Rows64 &source;
    const PackedSquare *Data;
    unsigned &Visits;
    unsigned &Evaluated;

    struct Entry {
        const Row64 &Native;
        const Real64 &LAThresholdC;
        const PackedSquare *Extra;
        unsigned &Visits;
        unsigned &Evaluated;
        __device__ const auto &
        GetLAi() const
        {
            return Native.GetLAi();
        }
        __device__ auto
        Prepare(Complex64 d) const
        {
            return Native.Prepare(d);
        }
        __device__ auto
        getRef() const
        {
            return Native.getRef();
        }
        __device__ Complex64
        Evaluate(Complex64 prepared, Complex64 dc) const
        {
            const auto linear = Native.Evaluate(prepared, dc);
            ++Visits;
            if constexpr (Method == Route::Linear) {
                return linear;
            } else {
                const auto q = *Extra;
                if constexpr (Method == Route::Selective)
                    if (Small(q, prepared, linear))
                        return linear;
                ++Evaluated;
                const Complex64 square{Decode(q.Real), Decode(q.Imag)};
                return linear + (square * prepared) * prepared;
            }
        }
    };
    __device__ Entry
    Row(unsigned stage, unsigned slot) const
    {
        const auto i = source.getLAIndex(stage) + slot;
        const auto &native = source.GetRow(i);
        return {native, native.LAThresholdC, Data + i, Visits, Evaluated};
    }
};

struct PixelAudit {
    unsigned Count, Visits, Evaluated;
};
template <Route Method>
__global__ void
ProbeRows(Orbit64 orbit,
          Rows64 rows,
          const PackedSquare *square,
          const uint2 *points,
          unsigned size,
          Real64 dx,
          Real64 dy,
          Real64 centerX,
          Real64 centerY,
          unsigned limit,
          PixelAudit *results)
{
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    const auto pixel = points ? points[i] : make_uint2(i % Width, i / Width);
    const Real64 a = dx * Real64{int(pixel.x)} - centerX;
    const Real64 b = -dy * Real64{int(pixel.y)} - centerY;
    const Complex64 dc{a, b};
    Complex64 delta{Real64{0}, Real64{0}};
    unsigned n{}, cursor{}, visits{}, evaluated{};
    if constexpr (Method == Route::Previous) {
        const auto read = [&](unsigned j) {
            Real64 x, y;
            orbit.GetIterRandom(j, x, y);
            return Complex64{x, y};
        };
        Complex64 z{};
        FractalShark::LA::AdvancePixel(rows,
                                       limit,
                                       dc,
                                       orbit.GetCountOrbitEntries() - 1,
                                       orbit.GetPeriodMaybeZero(),
                                       read,
                                       n,
                                       cursor,
                                       delta,
                                       z);
    } else {
        rows.InitializePixel(limit, dc, n, delta);
        const JetTable<Method> table{rows, square, visits, evaluated};
        FractalShark::LAv3::Traverse(table, limit, dc, n, cursor, delta);
    }
    auto x = delta.getRe(), y = delta.getIm();
    // Equal scalar policy across all coefficient ablations.
    FractalShark::LAv3::ScalarTail<FractalShark::LAv3::UnscreenedTailPolicy>(
        orbit, limit, a, b, n, cursor, x, y);
    results[i] = {n, visits, evaluated};
}
} // namespace

void
RunRebuilt(const NativePanel &p,
           const NativeTable &second,
           const Rebuilt &tables,
           const std::filesystem::path &path)
{
    Stream queue;
    Event begin, end;
    std::ofstream out(path);
    out << "source at block rank gpuNs different visits evaluated correct absoluteError maxError\n";
    const auto stream = queue.Handle;
    const unsigned size = p.FullRaster ? unsigned(Pixels) : unsigned(tables.Probes.size());
    ASSERT_TRUE(size && !tables.Square.empty());
    Buffer<PackedSquare> square{tables.Square.size()};
    Buffer<uint2> coords{std::max<size_t>(1, tables.Probes.size())};
    Buffer<PixelAudit> result{size};
    std::vector<PixelAudit> host(size);
    std::vector<uint2> selected;
    for (const auto &v : tables.Probes)
        selected.push_back(make_uint2(v.X, v.Y));
    if (!selected.empty())
        ASSERT_EQ(cudaMemcpyAsync(coords.Data,
                                  selected.data(),
                                  selected.size() * sizeof(uint2),
                                  cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
    Orbit64 orbit{p.Size, p.Size, p.Period, p.Cx, p.Cy, p.Points, stream};
    ASSERT_EQ(orbit.CheckValid(), unsigned(cudaSuccess));
    const auto upload = [&](const char *name, const auto &operation) {
        const auto start = std::chrono::steady_clock::now();
        operation();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        if (p.FullRaster)
            out << "upload " << name << ' '
                << std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count()
                << '\n';
    };
    upload("q", [&] {
        ASSERT_EQ(cudaMemcpyAsync(square.Data,
                                  tables.Square.data(),
                                  tables.Square.size() * sizeof(PackedSquare),
                                  cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
    });
    const auto transfer = [&](const char *name, const NativeTable &table) {
        std::unique_ptr<Rows64> result;
        upload(name, [&] { result = std::make_unique<Rows64>(table, stream); });
        ASSERT_EQ(result->CheckValid(), unsigned(cudaSuccess));
        return result;
    };
    auto previous = transfer("v2", second);
    auto native = transfer("v3", p.Table);
    auto serial = transfer("serial", tables.Serial);
    auto rounded = transfer("rounded", tables.Rounded);
    auto balanced = transfer("balanced", tables.Balanced);
    struct Case64 {
        const char *Name;
        Route Method;
        const Rows64 *Rows;
        std::vector<unsigned> Counts;
    };
    std::vector<Case64> trials{{"v3", Route::Linear, native.get(), {}},
                               {"v2", Route::Previous, previous.get(), {}},
                               {"rounded", Route::Linear, rounded.get(), {}},
                               {"serial", Route::Linear, serial.get(), {}},
                               {"balanced", Route::Linear, balanced.get(), {}},
                               {"square", Route::Square, balanced.get(), {}},
                               {"selective", Route::Selective, balanced.get(), {}}};
    for (bool at : {true, false}) {
        if (!at && !native->HasUsableAT() && !previous->HasUsableAT())
            continue;
        for (auto &test : trials)
            test.Counts.clear();
        const int count = p.FullRaster ? int(trials.size()) : 0;
        for (int block = -1; block < count; ++block) {
            for (unsigned rank = 0; rank < trials.size(); ++rank) {
                auto &test = trials[(rank + block + 1) % trials.size()];
                const auto rows = at ? Rows64{*test.Rows} : test.Rows->WithoutTransform();
                const auto launch = [&]<Route Method>() {
                    constexpr unsigned threads = 128;
                    ProbeRows<Method><<<(size + threads - 1) / threads, threads, 0, stream>>>(
                        orbit,
                        rows,
                        square.Data,
                        p.FullRaster ? nullptr : coords.Data,
                        size,
                        p.Dx,
                        p.Dy,
                        p.CenterX,
                        p.CenterY,
                        p.Limit,
                        result.Data);
                };
                ASSERT_EQ(cudaEventRecord(begin.Handle, stream), cudaSuccess);
                switch (test.Method) {
                    case Route::Previous:
                        launch.template operator()<Route::Previous>();
                        break;
                    case Route::Linear:
                        launch.template operator()<Route::Linear>();
                        break;
                    case Route::Square:
                        launch.template operator()<Route::Square>();
                        break;
                    case Route::Selective:
                        launch.template operator()<Route::Selective>();
                        break;
                }
                ASSERT_EQ(cudaGetLastError(), cudaSuccess);
                ASSERT_EQ(cudaEventRecord(end.Handle, stream), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(host.data(),
                                          result.Data,
                                          size * sizeof(PixelAudit),
                                          cudaMemcpyDeviceToHost,
                                          stream),
                          cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                float ms{};
                if (p.FullRaster)
                    ASSERT_EQ(cudaEventElapsedTime(&ms, begin.Handle, end.Handle), cudaSuccess);
                uint64_t visits{}, evaluated{}, error{}, maximum{}, hits{}, mismatches{};
                if (block < 0)
                    test.Counts.resize(size);
                for (unsigned i = 0; i < size; ++i) {
                    const auto &x = host[i];
                    if (block < 0)
                        test.Counts[i] = x.Count;
                    else
                        ASSERT_EQ(test.Counts[i], x.Count);
                    visits += x.Visits;
                    evaluated += x.Evaluated;
                    mismatches += x.Count != trials.front().Counts[i];
                    if (!p.FullRaster) {
                        const auto &v = tables.Probes[i];
                        const auto e = uint64_t(std::abs(int64_t(v.Expected) - x.Count));
                        error += e;
                        maximum = std::max(maximum, e);
                        hits += e == 0;
                        out << "probe " << test.Name << ' ' << at << ' ' << v.X << ' ' << v.Y << ' '
                            << v.Expected << ' ' << x.Count << ' ' << x.Visits << ' ' << x.Evaluated
                            << '\n';
                    }
                }
                if (p.FullRaster && block < 0) {
                    // Retain the untimed counts for scoring against the independent
                    // direct-iteration labels at exactly the paired sample coordinates.
                    auto counts = path;
                    counts.replace_extension(std::string{test.Name} + (at ? ".at.bin" : ".raw.bin"));
                    std::ofstream data(counts, std::ios::binary);
                    data.write(reinterpret_cast<const char *>(test.Counts.data()),
                               size * sizeof(unsigned));
                    data.close();
                    ASSERT_TRUE(data.good());
                }
                out << test.Name << ' ' << at << ' ' << block << ' ' << rank << ' '
                    << uint64_t(double(ms) * 1e6 + .5) << ' ' << mismatches << ' ' << visits << ' '
                    << evaluated << ' ' << hits << ' ' << error << ' ' << maximum << '\n';
                out.flush();
                ASSERT_TRUE(out.good());
            }
        }
    }
}
namespace {
// The original orbit owns every generation in this session. One render
// stream suffices for this experiment. The transfer stream may retire a
// descriptor only after its recorded last reader. A rejected request
// leaves the previous descriptor untouched.
struct Generation {
    uint64_t Original, Converted, Request;
    bool operator==(const Generation &) const = default;
};

template <class T, class M> class VersionStore {
    using TableType = GPU_LAReference<unsigned, T, M>;
    struct Owner {
        Generation Id;
        std::unique_ptr<TableType> Table;
        Event Reader;
    };
    std::unique_ptr<Owner> m_Current;
    Generation m_Wanted;
    cudaStream_t m_Transfer;
    cudaStream_t m_Render;

public:
    VersionStore(uint64_t original, uint64_t converted, cudaStream_t transfer, cudaStream_t render)
        : m_Wanted{original, converted, 0}, m_Transfer{transfer}, m_Render{render}
    {
    }
    Generation
    Request()
    {
        ++m_Wanted.Request;
        return m_Wanted;
    }
    Generation
    Active() const
    {
        ASSERT_TRUE(m_Current);
        return m_Current->Id;
    }
    const TableType &
    Read() const
    {
        ASSERT_TRUE(m_Current);
        return *m_Current->Table;
    }
    void
    Release()
    {
        ASSERT_EQ(cudaEventRecord(m_Current->Reader.Handle, m_Render), cudaSuccess);
    }
    bool
    Publish(Generation id, std::unique_ptr<TableType> prepared)
    {
        if (id != m_Wanted || !prepared || prepared->CheckValid() != unsigned(cudaSuccess) ||
            !prepared->isValid || (m_Current && m_Current->Id.Request >= id.Request))
            return false;
        auto next = std::make_unique<Owner>();
        next->Id = id;
        next->Table = std::move(prepared);
        Event ready;
        ASSERT_EQ(cudaEventRecord(ready.Handle, m_Transfer), cudaSuccess);
        ASSERT_EQ(cudaStreamWaitEvent(m_Render, ready.Handle, 0), cudaSuccess);
        if (m_Current)
            ASSERT_EQ(cudaStreamWaitEvent(m_Transfer, m_Current->Reader.Handle, 0), cudaSuccess);
        m_Current = std::move(next);
        return true;
    }
    ~VersionStore()
    {
        if (m_Current)
            cudaEventSynchronize(m_Current->Reader.Handle);
    }
};
} // namespace

template <class T, class M>
void
MeasureVersions(const Panel<T, M> &p,
                const LAReference<uint32_t, T, M, PerturbExtras::Disable> &second,
                uint64_t source,
                uint64_t converted,
                const std::filesystem::path &path)
{
    using TableType = GPU_LAReference<uint32_t, T, M>;
    using Samples = GPUPerturbSingleResults<uint32_t, T, PerturbExtras::Disable>;
    using Policy = FractalShark::LAv3::RenderPolicyFor<unsigned, T, M, PerturbExtras::Disable>;
    Stream producer, reader;
    const auto queue = reader.Handle;
    const dim3 grid{Width / BlockWidth, Height / BlockHeight};
    const dim3 block{BlockWidth, BlockHeight};
    Buffer<unsigned> device{Pixels};
    std::vector<unsigned> result(Pixels);
    std::ofstream out(path);
    out << "original converted trial version operation bytes submitNs totalNs\n";
    const auto measure =
        [&](int trial, int version, const char *action, size_t bytes, auto &&call, cudaStream_t stream) {
            const auto t0 = std::chrono::steady_clock::now();
            call();
            const auto t1 = std::chrono::steady_clock::now();
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            const auto t2 = std::chrono::steady_clock::now();
            out << source << ' ' << converted << ' ' << trial << ' ' << version << ' ' << action << ' '
                << bytes << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
                << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count() << '\n';
            out.flush();
            ASSERT_TRUE(out.good());
        };
    const auto upload = [&] {
        return std::make_unique<Samples>(p.Size, p.Size, p.Period, p.Cx, p.Cy, p.Points, queue);
    };
    const size_t bytes = size_t(p.Size) * sizeof(*p.Points);
    std::unique_ptr<Samples> orbit;
    measure(-1, 0, "orbit", bytes, [&] { orbit = upload(); }, queue);
    ASSERT_EQ(orbit->CheckValid(), unsigned(cudaSuccess));
    VersionStore<T, M> versions{source, converted, producer.Handle, queue};
    const auto run = [&](bool old, const Samples &samples, const TableType &table) {
        if (old) {
            mandel_1xHDR_float_perturb_lav2<unsigned, T, M, LAv2Mode::Full, PerturbExtras::Disable>
                <<<grid, block, 0, queue>>>(device.Data,
                                            AntialiasedColors{},
                                            samples,
                                            table,
                                            Width,
                                            Height,
                                            1,
                                            p.Cx,
                                            p.Cy,
                                            p.Dx,
                                            p.Dy,
                                            p.CenterX,
                                            p.CenterY,
                                            p.Limit);
        } else {
            mandel_1xHDR_float_perturb_lav3<unsigned, T, M, PerturbExtras::Disable, Policy>
                <<<grid, block, 0, queue>>>(device.Data,
                                            samples,
                                            table,
                                            Width,
                                            Height,
                                            p.Dx,
                                            p.Dy,
                                            p.CenterX,
                                            p.CenterY,
                                            p.Limit);
        }
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    };
    const auto read = [&] {
        ASSERT_EQ(
            cudaMemcpyAsync(
                result.data(), device.Data, Pixels * sizeof(unsigned), cudaMemcpyDeviceToHost, queue),
            cudaSuccess);
    };
    std::vector<unsigned> control2, control3;
    for (int trial = 0; trial < 8; ++trial) {
        const bool old = (trial & 1) == 0;
        const int version = old ? 2 : 3;
        const auto &input = old ? second : p.Table;
        auto &control = old ? control2 : control3;
        const size_t tableBytes = input.GetLAs().GetSize() * sizeof(GPU_LAInfoDeep<unsigned, T, M>) +
                                  input.GetLAStages().GetSize() * sizeof(LAStageInfo<unsigned, T>);
        // Price a full re-upload on precisely the same inputs.
        std::unique_ptr<Samples> cold;
        std::unique_ptr<TableType> both;
        measure(
            trial,
            version,
            "replace",
            tableBytes + bytes,
            [&] {
                cold = upload();
                both = std::make_unique<TableType>(input, queue);
            },
            queue);
        ASSERT_EQ(cold->CheckValid(), unsigned(cudaSuccess));
        ASSERT_EQ(both->CheckValid(), unsigned(cudaSuccess));
        measure(
            trial,
            version,
            "cold",
            0,
            [&] {
                run(old, *cold, *both);
                read();
            },
            queue);
        if (control.empty())
            control = result;
        ASSERT_TRUE(control == result);
        if (trial) {
            const auto prior = versions.Active();
            const auto stale = versions.Request();
            const auto fresh = versions.Request();
            ASSERT_FALSE(versions.Publish(stale, std::make_unique<TableType>(input, producer.Handle)));
            ASSERT_FALSE(versions.Publish({source + 1, converted, fresh.Request},
                                          std::make_unique<TableType>(input, producer.Handle)));
            ASSERT_FALSE(versions.Publish({source, converted + 1, fresh.Request},
                                          std::make_unique<TableType>(input, producer.Handle)));
            ASSERT_FALSE(versions.Publish(fresh, nullptr));
            ASSERT_TRUE(versions.Active() == prior);
            // Leave the previous reader in flight during replacement.
            ASSERT_EQ(cudaStreamSynchronize(producer.Handle), cudaSuccess);
            run(!old, *orbit, versions.Read());
            versions.Release();
        }
        const auto next = versions.Request();
        std::unique_ptr<TableType> replacement;
        measure(
            trial,
            version,
            "table",
            tableBytes,
            [&] { replacement = std::make_unique<TableType>(input, producer.Handle); },
            producer.Handle);
        ASSERT_TRUE(versions.Publish(next, std::move(replacement)));
        ASSERT_TRUE(versions.Active() == next);
        if (trial) {
            read();
            ASSERT_EQ(cudaStreamSynchronize(queue), cudaSuccess);
            ASSERT_TRUE(result == (old ? control3 : control2));
        }
        for (const auto *action : {"switch", "hit"}) {
            measure(
                trial,
                version,
                action,
                0,
                [&] {
                    run(old, *orbit, versions.Read());
                    versions.Release();
                    read();
                },
                queue);
            ASSERT_TRUE(result == control);
        }
    }
}

template void MeasureVersions(
    const PairPanel &, const PairTable &, uint64_t, uint64_t, const std::filesystem::path &);
template void MeasureVersions(
    const Panel<HDRFloat<float>, float> &,
    const LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable> &,
    uint64_t,
    uint64_t,
    const std::filesystem::path &);
// Check actual normalized pairs as well as raw scaling. Device fast
// math normally flushes denormals, so inspect the stored words before
// performing another floating-point operation.
namespace {
struct TailResult {
    int Exponent;
    unsigned Head, Zero, NegativeZero, Half, Tie, Tiny, Normal;
};

template <class M>
__global__ void
CheckTailScale(TailResult *result)
{
    const int field = int(threadIdx.x) + 1;
    const int exponent = field - 127;
    const float input = __uint_as_float(unsigned(field) << 23);
    HDRFloat<M> x{17, M{input, 0.0f}};
    x.Reduce();
    const auto pair = x.getMantissa();
    const auto scale = [&](uint32_t bits) {
        return __float_as_uint(M::ScaleTail(__uint_as_float(bits), exponent));
    };
    result[threadIdx.x] = {x.getExp(),
                           __float_as_uint(pair.d.head),
                           __float_as_uint(pair.d.tail),
                           scale(0x80000000u),
                           scale(0x00800000u),
                           scale(0x00c00000u),
                           scale(1u),
                           scale(0x32800000u)};
}
} // namespace

TEST(CudaLA_NormalizePair)
{
    constexpr unsigned fields = 254;
    Stream queue;
    Buffer<TailResult> values(fields);
    CheckTailScale<PairMantissa><<<1, fields, 0, queue.Handle>>>(values.Data);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    std::vector<TailResult> samples(fields);
    ASSERT_EQ(cudaMemcpyAsync(samples.data(),
                              values.Data,
                              sizeof(TailResult) * fields,
                              cudaMemcpyDeviceToHost,
                              queue.Handle),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(queue.Handle), cudaSuccess);
    for (int i = 0; i < int(fields); ++i) {
        const auto &v = samples[i];
        const int e = i - 126;
        const auto expected = [&](uint32_t word) {
            return std::bit_cast<uint32_t>(std::ldexp(std::bit_cast<float>(word), -e));
        };
        ASSERT_EQ(v.Exponent, 17 + e);
        ASSERT_EQ(v.Head, 0x3f800000u);
        ASSERT_EQ(v.Zero, 0u);
        ASSERT_EQ(v.NegativeZero, 0x80000000u);
        ASSERT_EQ(v.Half, expected(0x00800000u));
        ASSERT_EQ(v.Tie, expected(0x00c00000u));
        ASSERT_EQ(v.Tiny, expected(1u));
        ASSERT_EQ(v.Normal, expected(0x32800000u));
    }
}
} // namespace LAStudy

} // namespace FractalShark::Tests
