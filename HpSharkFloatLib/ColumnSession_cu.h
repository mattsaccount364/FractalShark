#pragma once
#include "ColumnSession.h"
#include "KernelInvoke.h"
#include "KernelInvokeNewton.h"
#include "KernelInvokeReferenceSetup.h"
#include "OrbitColumns.cuh"

#include <algorithm>
#include <chrono>

namespace HpShark::Columns {
template <class P> __global__ void Render(Endpoint<P> *state, Workspace *work, int active, int count);
template <class P> __global__ void Newton(Endpoint<P> *state, Workspace *work, int active, int count);

template <class P> struct Session<P>::Storage {
    LaunchParams Launch;
    int Active;
    int Blocks{};
    size_t Shared;
    const void *Kernel{};
    Endpoint<P> State{};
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
Session<P>::Prepare(int active)
{
    static_assert(P::GlobalNumUint32 <= MaxActive);
    if (active <= P::GlobalNumUint32 / 2 || active > P::GlobalNumUint32)
        throw FractalSharkSeriousException("Invalid active column width");
    Plan plan{active, 0, SharedBytes(active), nullptr};
    if constexpr (P::EnableNewtonRaphson)
        plan.Kernel = reinterpret_cast<const void *>(Newton<P>);
    else
        plan.Kernel = reinterpret_cast<const void *>(Render<P>);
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
    const auto product = requested == Product::Automatic
                             ? Policy::Select(consumer, active, remaining, tables)
                             : requested;
    if (product != Product::Transform) {
        auto plan = Prepare(int(active));
        if (plan.Blocks)
            return plan;
        if (requested != Product::Automatic)
            throw FractalSharkSeriousException("Insufficient cooperative capacity for forced columns");
    }
    return {};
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
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(state.DeviceResults, &state, sizeof(state), cudaMemcpyHostToDevice),
        "cudaMemcpy(column seed)");
}

template <class P> Session<P>::~Session() = default;
template <class P>
Endpoint<P> &
Session<P>::GetResults()
{
    return m_Storage->State;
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
    int steps = int(count);
    auto *device = s.Device.get();
    auto *work = s.Work.get();
    void *args[]{&device, &work, &s.Active, &steps};
    auto *observer = s.Launch.Measurements;
    std::chrono::steady_clock::time_point begin;
    if (observer)
        begin = std::chrono::steady_clock::now();
    ReferenceSetupDetail::CheckCuda(
        cudaLaunchCooperativeKernel(s.Kernel, s.Blocks, Threads, args, s.Shared, nullptr),
        "cudaLaunchCooperativeKernel(columns)");
    // The blocking endpoint copy below also waits for the kernel. Only an
    // instrumented solve needs an explicit boundary to time the two separately.
    if (observer) {
        ReferenceSetupDetail::CheckCuda(cudaStreamSynchronize(nullptr),
                                        "cudaStreamSynchronize(column timing)");
        const auto finished = std::chrono::steady_clock::now();
        observer->LaunchNs +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - begin).count();
        ++observer->Chunks;
        begin = finished;
    }
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&s.State, device, sizeof(s.State), cudaMemcpyDeviceToHost),
        "cudaMemcpy(column endpoint)");
    if (observer)
        observer->ProgressNs += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - begin)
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
