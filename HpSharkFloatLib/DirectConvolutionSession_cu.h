#pragma once
#include "DirectConvolution.cuh"
#include "DirectConvolutionSession.h"
#include "OrbitDevice.h"

#include <algorithm>
#include <chrono>

namespace HpShark::DirectConvolution {
template <class P>
__global__ void RenderLegacy(Endpoint<P> *state, Workspace *work, int active, int count);
template <class P, DirectLayout layout>
__global__ void Render(Endpoint<P> *state,
                       Workspace *work,
                       int active,
                       int count,
                       ConstantWindow real,
                       ConstantWindow imag);
template <class P> __global__ void Newton(Endpoint<P> *state, Workspace *work, int active, int count);

template <class P> struct Session<P>::Storage {
    LaunchParams Launch;
    int Active;
    int Blocks{};
    size_t Shared;
    const void *Kernel{};
    ConstantWindow Real{};
    ConstantWindow Imag{};
    Endpoint<P> State{};
    CudaDevicePtr<Endpoint<P>> Device;
    CudaDevicePtr<Workspace> Work;

    Storage(const LaunchParams &launch, const Plan &plan)
        : Launch{launch}, Active{plan.Active}, Shared{plan.Shared},
          Device{HpShark::OrbitArithmetic::AllocateDevice<Endpoint<P>>(sizeof(State),
                                                                       "cudaMalloc(column endpoint)")},
          Work{HpShark::OrbitArithmetic::AllocateDevice<Workspace>(sizeof(Workspace),
                                                                   "cudaMalloc(column workspace)")}
    {
    }
};

template <class P>
typename Session<P>::Plan
Session<P>::Prepare(int active, DirectLayout layout)
{
    static_assert(P::GlobalNumUint32 <= MaxActive);
    if (active <= P::GlobalNumUint32 / 2 || active > P::GlobalNumUint32)
        throw FractalSharkSeriousException("Invalid active column width");
    int deviceId{};
    int sms{};
    int cooperative{};
    HpShark::OrbitArithmetic::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(columns)");
    HpShark::OrbitArithmetic::CheckCuda(
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, deviceId),
        "cudaDeviceGetAttribute(cooperative launch)");
    if (!cooperative)
        return {};
    HpShark::OrbitArithmetic::CheckCuda(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, deviceId),
        "cudaDeviceGetAttribute(columns)");
    const auto candidate = [&](const void *kernel, DirectLayout choice, int channels) {
        Plan plan{active, 0, SharedBytes(active), kernel, choice};
        int occupancy{};
        // Account for the register allocation of this exact instantiation.
        HpShark::OrbitArithmetic::CheckCuda(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, Threads, plan.Shared),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor(columns)");
        plan.Blocks = ResidentBlocks(active, channels, sms, occupancy);
        // Only the global capture kernels need one thread per aligned word.
        if ((P::EnableNewtonRaphson || choice == DirectLayout::Legacy) &&
            (plan.Blocks < channels || plan.Blocks * Threads < active + AlignmentWords))
            plan.Blocks = 0;
        return plan;
    };
    if constexpr (P::EnableNewtonRaphson) {
        return candidate(reinterpret_cast<const void *>(Newton<P>), DirectLayout::Automatic, 4);
    } else {
        if (layout == DirectLayout::Legacy)
            return candidate(reinterpret_cast<const void *>(RenderLegacy<P>), layout, 2);
        const auto optimized = [&]<DirectLayout choice>() {
            return candidate(reinterpret_cast<const void *>(Render<P, choice>),
                             choice,
                             P::template Direct<choice>::WarpsPerColumn);
        };
        if (layout == DirectLayout::Paired)
            return optimized.template operator()<DirectLayout::Paired>();
        const auto parallel = optimized.template operator()<DirectLayout::Parallel>();
        if (layout == DirectLayout::Parallel)
            return parallel;
        const auto paired = optimized.template operator()<DirectLayout::Paired>();
        return ChooseLayout(active, parallel.Blocks, paired.Blocks) == DirectLayout::Paired ? paired
                                                                                            : parallel;
    }
}

template <class P>
typename Session<P>::Plan
Session<P>::Select(
    uint32_t active, uint64_t remaining, OrbitTables tables, OrbitProduct requested, DirectLayout layout)
{
    if (layout != DirectLayout::Automatic &&
        (P::EnableNewtonRaphson || requested != OrbitProduct::Complete))
        throw FractalSharkSeriousException("A forced Direct layout requires a Direct render session");
    constexpr auto consumer =
        P::EnableNewtonRaphson ? ReferenceConsumer::Newton : ReferenceConsumer::Render;
    const auto product = requested == OrbitProduct::Automatic
                             ? Policy::Select(consumer, active, remaining, tables)
                             : requested;
    if (product != OrbitProduct::Transform) {
        auto plan = Prepare(int(active), layout);
        if (plan.Blocks)
            return plan;
        if (requested != OrbitProduct::Automatic)
            throw FractalSharkSeriousException(
                "Insufficient cooperative capacity for the selected GPU Direct kernel");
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
        s.Real = ConstantWindow::From(x, s.Active);
        s.Imag = ConstantWindow::From(y, s.Active);
        state.ZReal = x;
        state.ZImag = y;
        state.DzdcX = typename P::Float{1};
        state.DzdcY = typename P::Float{0};
    }
    // A positive Newton resume uploads its replacement state to this
    // same allocation using the solver's ordinary checkpoint protocol.
    state.DeviceResults = s.Device.get();
    HpShark::OrbitArithmetic::CheckCuda(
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
    // The CUDA runtime consumes the parameter count of the selected entry
    // point. Newton and Legacy use only the common four-argument prefix.
    void *args[]{&device, &work, &s.Active, &steps, &s.Real, &s.Imag};
    auto *observer = s.Launch.Measurements;
    std::chrono::steady_clock::time_point begin;
    if (observer)
        begin = std::chrono::steady_clock::now();
    HpShark::OrbitArithmetic::CheckCuda(
        cudaLaunchCooperativeKernel(s.Kernel, s.Blocks, Threads, args, s.Shared, nullptr),
        "cudaLaunchCooperativeKernel(columns)");
    // The blocking endpoint copy below also waits for the kernel. Only an
    // instrumented solve needs an explicit boundary to time the two separately.
    if (observer) {
        HpShark::OrbitArithmetic::CheckCuda(cudaStreamSynchronize(nullptr),
                                            "cudaStreamSynchronize(column timing)");
        const auto finished = std::chrono::steady_clock::now();
        observer->LaunchNs +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - begin).count();
        ++observer->Chunks;
        begin = finished;
    }
    HpShark::OrbitArithmetic::CheckCuda(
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
} // namespace HpShark::DirectConvolution
