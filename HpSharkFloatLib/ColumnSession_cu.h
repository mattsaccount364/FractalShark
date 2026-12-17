#pragma once
#include "ColumnSession.h"
#include "KernelInvoke.h"
#include "KernelInvokeNewton.h"
#include "KernelInvokeReferenceSetup.h"
#include "OrbitColumns.cuh"

#include <algorithm>
#include <chrono>

namespace HpShark::Columns {
template <class P, Product Strategy>
__global__ void Render(Endpoint<P> *state, Workspace *work, int active, int count);
template <class P, Product Strategy>
__global__ void Newton(Endpoint<P> *state, Workspace *work, int active, int count);

template <class P> struct Session<P>::Storage {
    LaunchParams Launch;
    int Active;
    int Blocks{};
    size_t Shared;
    const void *Kernel{};
    Endpoint<P> State{};
    Report Status{};
    CudaDevicePtr<Endpoint<P>> Device;
    CudaDevicePtr<Workspace> Work;

    Storage(const LaunchParams &launch, const Plan &plan)
        : Launch{launch}, Active{plan.Active}, Shared{plan.Shared},
          Device{ReferenceSetupDetail::AllocateDevice<Endpoint<P>>(sizeof(State),
                                                                   "cudaMalloc(column endpoint)")},
          Work{ReferenceSetupDetail::AllocateDevice<Workspace>(sizeof(Workspace),
                                                               "cudaMalloc(column workspace)")}
    {
    }
};

template <class P>
typename Session<P>::Plan
Session<P>::Prepare(int active, Product strategy)
{
    static_assert(P::GlobalNumUint32 <= MaxActive);
    if (active <= P::GlobalNumUint32 / 2 || active > P::GlobalNumUint32)
        throw FractalSharkSeriousException("Invalid active column width");
    if (strategy != Product::Complete && strategy != Product::Guarded)
        throw FractalSharkSeriousException("Expected a direct column product");
    Plan plan{active, 0, SharedBytes(active), nullptr};
    if constexpr (P::EnableNewtonRaphson)
        plan.Kernel = reinterpret_cast<const void *>(
            strategy == Product::Complete ? Newton<P, Product::Complete> : Newton<P, Product::Guarded>);
    else
        plan.Kernel = reinterpret_cast<const void *>(
            strategy == Product::Complete ? Render<P, Product::Complete> : Render<P, Product::Guarded>);
    int deviceId{};
    int sms{};
    int occupancy{};
    ReferenceSetupDetail::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(columns)");
    ReferenceSetupDetail::CheckCuda(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, deviceId),
        "cudaDeviceGetAttribute(columns)");
    ReferenceSetupDetail::CheckCuda(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, plan.Kernel, Threads, plan.Shared),
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor(columns)");
    const int columns = 2 * (active + AlignmentWords) + 4;
    constexpr int channels = P::EnableNewtonRaphson ? 4 : 2;
    plan.Blocks = std::min(occupancy * sms, (channels * columns + Warps - 1) / Warps);
    if (plan.Blocks < channels || plan.Blocks * Threads < active + AlignmentWords)
        plan.Blocks = 0;
    return plan;
}

template <class P>
typename Session<P>::Plan
Session<P>::Select(uint32_t active, uint64_t remaining, OrbitTables tables, Product requested)
{
    constexpr auto consumer =
        P::EnableNewtonRaphson ? ReferenceConsumer::Newton : ReferenceConsumer::Render;
    auto *trial = Trial::Current();
    if (trial && trial->Strategy != Product::Automatic)
        requested = trial->Strategy;
    const auto product = requested == Product::Automatic
                             ? Policy::Select(consumer, active, remaining, tables)
                             : requested;
    if (product != Product::Transform) {
        auto plan = Prepare(int(active), product);
        if (plan.Blocks)
            return plan;
        if (requested != Product::Automatic)
            throw FractalSharkSeriousException("Insufficient cooperative capacity for forced columns");
    }
    if (trial)
        ++trial->Transforms;
    return {};
}

template <class P>
Session<P>::Session(const LaunchParams &launch,
                    typename P::Float radius,
                    const HpSharkFloat<P> &x,
                    const HpSharkFloat<P> &y,
                    int active,
                    Product strategy)
    : Session(launch, radius, x, y, Prepare(active, strategy))
{
}

template <class P>
Session<P>::Session(const LaunchParams &launch,
                    typename P::Float radius,
                    const HpSharkFloat<P> &x,
                    const HpSharkFloat<P> &y,
                    const Plan &plan)
{
    if (!plan.Blocks || !plan.Kernel)
        throw FractalSharkSeriousException("Invalid cooperative column plan");
    const int active = plan.Active;
    m_Storage = std::make_unique<Storage>(launch, plan);
    auto &s = *m_Storage;
    s.Blocks = plan.Blocks;
    s.Kernel = plan.Kernel;
    auto &state = s.State;
    state.CReal = x;
    state.CImag = y;
    if constexpr (P::EnableNewtonRaphson) {
        state.One.template FromHDRFloat<typename P::SubType>(typename P::Float{typename P::SubType(1)});
    } else {
        state.RadiusY = radius;
        state.ZReal = x;
        state.ZImag = y;
        state.DzdcX = typename P::Float{1};
        state.DzdcY = typename P::Float{0};
    }
    // A positive Newton resume uploads its replacement state to this
    // same allocation using the solver's ordinary checkpoint protocol.
    state.DeviceResults = s.Device.get();
    ReferenceSetupDetail::CheckCuda(cudaMemset(&s.Work->Counters, 0, sizeof(Report)),
                                    "cudaMemset(column report)");
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(state.DeviceResults, &state, sizeof(state), cudaMemcpyHostToDevice),
        "cudaMemcpy(column seed)");
    if (auto *trial = Trial::Current()) {
        ++trial->Sessions;
        trial->MaxWords = std::max(trial->MaxWords, static_cast<unsigned>(active));
    }
}

template <class P> Session<P>::~Session() = default;
template <class P>
Endpoint<P> &
Session<P>::GetResults()
{
    return m_Storage->State;
}
template <class P>
const Report &
Session<P>::GetReport() const
{
    return m_Storage->Status;
}

template <class P>
bool
Session<P>::Advance(uint64_t count)
{
    constexpr uint64_t chunkSize = HpSharkNewtonResults<P>::ChunkIterations;
    static_assert(chunkSize == HpSharkReferenceResults<P>::MaxOutputIters);
    if (!count || count > chunkSize)
        throw FractalSharkSeriousException("Invalid column chunk length");
    auto &s = *m_Storage;
    const auto previous = s.Status;
    int steps = int(count);
    auto *device = s.Device.get();
    auto *work = s.Work.get();
    void *args[]{&device, &work, &s.Active, &steps};
    const auto begin = std::chrono::steady_clock::now();
    ReferenceSetupDetail::CheckCuda(
        cudaLaunchCooperativeKernel(s.Kernel, s.Blocks, Threads, args, s.Shared, nullptr),
        "cudaLaunchCooperativeKernel(columns)");
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&s.Status, &work->Counters, sizeof(Report), cudaMemcpyDeviceToHost),
        "cudaMemcpy(column report)");
    if (auto *observer = s.Launch.Measurements) {
        observer->LaunchNs += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
        ++observer->Chunks;
    }
    if (auto *trial = Trial::Current()) {
        ++trial->Chunks;
        trial->SeparateSteps += s.Status.SeparateSteps - previous.SeparateSteps;
        trial->Repairs += s.Status.Repairs - previous.Repairs;
        trial->GuardedSteps += s.Status.GuardedSteps - previous.GuardedSteps;
    }
    const auto read = std::chrono::steady_clock::now();
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&s.State, device, sizeof(s.State), cudaMemcpyDeviceToHost),
        "cudaMemcpy(column endpoint)");
    if (auto *observer = s.Launch.Measurements)
        observer->ProgressNs +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - read)
                .count();
    return s.State.OutputIterCount == count;
}

template <class P>
void
Session<P>::InvokeRenderChunk(uint64_t count)
{
    if constexpr (!P::EnableNewtonRaphson) {
        const bool complete = Advance(count);
        if (!complete && m_Storage->State.PeriodicityStatus == PeriodicityResult::Continue)
            throw FractalSharkSeriousException("Column render failed to advance");
    }
}
} // namespace HpShark::Columns
