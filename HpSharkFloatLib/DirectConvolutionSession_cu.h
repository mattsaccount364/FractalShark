#pragma once
#include "ConsoleLog.h"
#include "DirectConvolution.cuh"
#include "DirectConvolutionSession.h"
#include "RefOrbitDevice.h"

#include <algorithm>
#include <chrono>

namespace HpShark::DirectConvolution {
template <class P, bool capture>
__global__ void Render(Endpoint<P> *state,
                       Workspace *work,
                       int active,
                       int count,
                       ConstantWindow real,
                       ConstantWindow imag,
                       CaptureWindow points);
template <class P, class... Windows>
__global__ void FeatureFinder(
    Endpoint<P> *state, Workspace *work, int active, int count, Windows... windows);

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
    CudaDevicePtr<uint32_t> Points;
    uint32_t Words{};
    uint32_t AnchorWords{};
    bool Capturing{};

    Storage(const LaunchParams &launch, const Plan &plan)
        : Launch{launch}, Active{plan.Active}, Shared{plan.Shared},
          Device{HpShark::RefOrbitArithmetic::AllocateDevice<Endpoint<P>>(
              sizeof(State), "cudaMalloc(column endpoint)")},
          Work{HpShark::RefOrbitArithmetic::AllocateDevice<Workspace>(sizeof(Workspace),
                                                                      "cudaMalloc(column workspace)")}
    {
        Capturing = plan.Capture;
    }
};

template <class P, int lanes>
typename Session<P>::Plan
CapacityForColumns(uint32_t active, const void *kernel)
{
    static_assert(P::GlobalNumUint32 <= MaxActive);
    if (active <= P::GlobalNumUint32 / 2 || active > P::GlobalNumUint32)
        throw FractalShark::FractalSharkSeriousException("Invalid active column width");

    // A cooperative grid must fit simultaneously. Query only the kernel
    // that will run, including the shared memory for this active window.
    int deviceId{};
    int sms{};
    int cooperative{};
    HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(columns)");
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, deviceId),
        "cudaDeviceGetAttribute(cooperative launch)");
    if (!cooperative)
        return {};
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, deviceId),
        "cudaDeviceGetAttribute(columns)");
    const auto shared = SharedBytes(int(active), lanes / Warp);
    int occupancy{};
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, lanes, shared),
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor(columns)");
    return {int(active), sms * occupancy, shared, kernel};
}

template <class P>
typename Session<P>::Plan
Session<P>::DeviceCapacity(uint32_t active, const void *kernel)
{
    return CapacityForColumns<P, Threads>(active, kernel);
}

template <class P>
typename Session<P>::Plan
Session<P>::Select(uint32_t active, uint64_t remaining, OrbitTables tables, OrbitProduct requested)
{
    constexpr auto consumer =
        P::EnableFeatureFinder ? ReferenceConsumer::FeatureFinder : ReferenceConsumer::Render;
    const auto product = requested == OrbitProduct::Automatic
                             ? Policy::Select(consumer, active, remaining, tables)
                             : requested;
    if (product == OrbitProduct::Transform)
        return {};

    Plan plan;
    if constexpr (P::EnableFeatureFinder)
        plan = DeviceCapacity(active, reinterpret_cast<const void *>(FeatureFinder<P>));
    else
        plan = DeviceCapacity(active, reinterpret_cast<const void *>(Render<P, false>));
    plan.Blocks = ResidentBlocks(plan.Active, consumer, plan.Blocks);
    if (plan.Blocks)
        return plan;
    if (requested != OrbitProduct::Automatic)
        throw FractalShark::FractalSharkSeriousException(
            "Insufficient cooperative capacity for GPU Direct Convolution");
    return {};
}

template <class P>
typename Session<P>::Plan
Session<P>::SelectCapture(uint32_t active)
{
    // The captured integers do not depend on the renderer's publication
    // type. Instantiate just one family, even for float and double-float.
    if constexpr (!P::EnableFeatureFinder && std::is_same_v<typename P::SubType, double>) {
        auto plan = CapacityForColumns<P, CaptureThreads>(
            active, reinterpret_cast<const void *>(Render<P, true>));
        constexpr int warps = CaptureThreads / Warp;
        plan.Blocks = std::min(plan.Blocks, (ColumnCount(plan.Active) + warps - 1) / warps);
        if (plan.Blocks < 2)
            return {};
        plan.Capture = true;
        return plan;
    }
    return {};
}

template <class P>
size_t
Session<P>::Capture(uint64_t count, CaptureWindow *output)
{
    auto &s = *m_Storage;
    if (!s.Capturing || !output || !output->Data || !output->Words ||
        output->Words > static_cast<uint32_t>(s.Active) ||
        output->AnchorWords > static_cast<uint32_t>(s.Active))
        throw FractalShark::FractalSharkSeriousException("Invalid column capture buffer");
    if (!s.Points) {
        s.Points = HpShark::RefOrbitArithmetic::AllocateDevice<uint32_t>(
            output->Bytes(HpSharkReferenceResults<P>::MaxOutputIters), "cudaMalloc(column capture)");
        s.Words = output->Words;
        s.AnchorWords = output->AnchorWords;
    } else if (s.Words != output->Words || s.AnchorWords != output->AnchorWords) {
        throw FractalShark::FractalSharkSeriousException("Column capture width changed in session");
    }
    Advance(count);
    const size_t written = s.State.OutputIterCount;
    if (!written || written > count)
        throw FractalShark::FractalSharkSeriousException("Invalid column capture length");
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(output->Data, s.Points.get(), output->Bytes(written), cudaMemcpyDeviceToHost),
        "cudaMemcpy(column capture)");
    return written;
}

template <class P>
Session<P>::Session(const LaunchParams &launch,
                    typename P::Float radius,
                    const HpSharkFloat<P> &x,
                    const HpSharkFloat<P> &y,
                    const Plan &plan)
{
    if (!plan.Blocks || !plan.Kernel)
        throw FractalShark::FractalSharkSeriousException("Invalid cooperative column plan");
    m_Storage = std::make_unique<Storage>(launch, plan);
    auto &s = *m_Storage;
    s.Blocks = plan.Blocks;
    s.Kernel = plan.Kernel;
    auto &state = s.State;
    state.CReal = x;
    state.CImag = y;
    if constexpr (P::EnableFeatureFinder) {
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
    HpShark::RefOrbitArithmetic::CheckCuda(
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
    constexpr uint64_t chunkSize = HpSharkFeatureFinderResults<P>::ChunkIterations;
    static_assert(chunkSize == HpSharkReferenceResults<P>::MaxOutputIters);
    if (!count || count > chunkSize)
        throw FractalShark::FractalSharkSeriousException("Invalid column chunk length");
    auto &s = *m_Storage;
    int steps = int(count);
    auto *device = s.Device.get();
    auto *work = s.Work.get();
    // The CUDA runtime consumes the parameter count of the selected entry
    // point. Both Newton kernels use only the common four-argument prefix.
    CaptureWindow points{s.Points.get(), s.Words, s.AnchorWords};
    void *args[]{&device, &work, &s.Active, &steps, &s.Real, &s.Imag, &points};
    auto *observer = s.Launch.Measurements;
    std::chrono::steady_clock::time_point begin;
    if (observer)
        begin = std::chrono::steady_clock::now();
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaLaunchCooperativeKernel(
            s.Kernel, s.Blocks, s.Capturing ? CaptureThreads : Threads, args, s.Shared, nullptr),
        "cudaLaunchCooperativeKernel(columns)");
    // The blocking endpoint copy below also waits for the kernel. Only an
    // instrumented solve needs an explicit boundary to time the two separately.
    if (observer) {
        HpShark::RefOrbitArithmetic::CheckCuda(cudaStreamSynchronize(nullptr),
                                               "cudaStreamSynchronize(column timing)");
        const auto finished = std::chrono::steady_clock::now();
        observer->LaunchNs +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - begin).count();
        ++observer->Chunks;
        begin = finished;
    }
    if (points.Data) {
        // A capture session resumes from the device state. Only the
        // credited length is needed to download the projected batch.
        HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(&s.State.OutputIterCount,
                                                          &device->OutputIterCount,
                                                          sizeof(s.State.OutputIterCount),
                                                          cudaMemcpyDeviceToHost),
                                               "cudaMemcpy(column capture length)");
    } else {
        HpShark::RefOrbitArithmetic::CheckCuda(
            cudaMemcpy(&s.State, device, sizeof(s.State), cudaMemcpyDeviceToHost),
            "cudaMemcpy(column endpoint)");
    }
    if (observer)
        observer->ProgressNs += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - begin)
                                    .count();
    if (s.State.OutputIterCount)
        FractalShark::Log::GpuProgress();
    return s.State.OutputIterCount == count;
}
} // namespace HpShark::DirectConvolution
