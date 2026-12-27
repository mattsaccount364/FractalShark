// TODO Remove old build tools

// TODO: 2x32 perturb is busted, do git diff
// Re-run  profile on current default view

#include <iostream>
#include <stdio.h>

#include "About.h"
#include "BLAS.h"
#include "CustomFormula.h"
#include "Exceptions.h"
#include "GPU_Render.h"
#include "LAstep.h"
#include "NvencMovieEncoder.h"
#include "QuadDouble/gqd_basic.cuh"
#include "QuadFloat/gqf_basic.cuh"
#include "dbldbl.cuh"
#include "dblflt.cuh"

#include "CudaDblflt.h"

#include "GPU_BLAS.h"

#include "BLA.h"
#include "HDRFloat.h"
#include "HDRFloatComplex.h"

#include "GPU_LAReference.h"

#include "GPU_LAInfoDeep.h"
#include "LAReference.h"

#include <chrono>
#include <limits>
#include <memory>
#include <sstream>
#include <stdint.h>
#include <type_traits>
#include <vector>

namespace FractalShark {

namespace {
// Temporary device buffers must be freed on their allocating stream, even
// if a later host operation throws before the launch or ownership transfer.
struct FreeOnStream {
    cudaStream_t Stream;

    void
    operator()(void *allocation) const noexcept
    {
        cudaFreeAsync(allocation, Stream);
    }
};

// Fence queued uploads and kernels before host buffers or a renderer lease can be released.
class PendingRendererWork {
public:
    explicit PendingRendererWork(cudaStream_t stream) : m_Stream(stream) {}
    ~PendingRendererWork()
    {
        if (m_Stream != nullptr) {
            cudaStreamSynchronize(m_Stream);
        }
    }

    uint32_t
    Finish(uint32_t result)
    {
        const auto syncResult = m_Stream != nullptr ? cudaStreamSynchronize(m_Stream) : cudaSuccess;
        m_Stream = nullptr;
        return result == cudaSuccess ? syncResult : result;
    }

private:
    cudaStream_t m_Stream;
};
} // namespace
// #include <cuda/pipeline>
// #include <cuda_pipeline.h>

enum FractalSharkError : int32_t {
    Error1 = 10000,
    Error2,
    Error3,
    Error4,
    Error5,
    Error6,
    Error7,
    Error8,
    Error9,
};

constexpr static bool Default = true;
constexpr static bool ForceEnable = true;

constexpr static bool EnableGpu1x32 = ForceEnable;
constexpr static bool EnableGpu2x32 = Default;
constexpr static bool EnableGpu4x32 = Default;
constexpr static bool EnableGpu1x64 = Default;
constexpr static bool EnableGpu2x64 = Default;
constexpr static bool EnableGpu4x64 = Default;
constexpr static bool EnableGpuHDRx32 = Default;

constexpr static bool EnableGpu1x64PerturbedBLA = Default;
constexpr static bool EnableGpuHDRx32PerturbedBLA = Default;
constexpr static bool EnableGpuHDRx64PerturbedBLA = Default;

constexpr static bool EnableGpu1x32PerturbedLAv2 = ForceEnable;
constexpr static bool EnableGpu2x32PerturbedLAv2 = Default;
constexpr static bool EnableGpu1x64PerturbedLAv2 = Default;
constexpr static bool EnableGpuHDRx32PerturbedLAv2 = ForceEnable;
constexpr static bool EnableGpuHDRx2x32PerturbedLAv2 = Default;
constexpr static bool EnableGpuHDRx64PerturbedLAv2 = Default;

#define DEFAULT_KERNEL_LAUNCH_PARAMS nb_blocks, threads_per_block, 0, m_ComputeStream

__device__ size_t
ConvertLocToIndex(size_t X, size_t Y, size_t OriginalWidth)
{
    auto RoundedBlocks =
        OriginalWidth / GPURenderer::NB_THREADS_W + (OriginalWidth % GPURenderer::NB_THREADS_W != 0);
    auto RoundedWidth = RoundedBlocks * GPURenderer::NB_THREADS_W;
    return Y * RoundedWidth + X;
}

} // namespace FractalShark

#include "AntialiasingKernel.cuh"
#include "BLA.cuh"
#include "BLAKernels.cuh"
#include "DisabledKernels.cuh"
#include "GPU_RenderLAv3.cuh"
#include "LAKernel.cuh"
#include "LosslessOrbit.cuh"
#include "LowPrecisionKernels.cuh"
#include "Perturb.cuh"
#include "PerturbResultsCollection.cuh"
#include "ReductionKernels.cuh"

namespace FractalShark {

namespace Formula {
namespace {
#if CUDART_VERSION >= 12080
// The regular exception buffer holds 255 characters. PTX diagnostics can
// span many lines, so keep the complete driver message for the editor.
class JitFailure final : public FractalSharkSeriousException {
    std::string m_Diagnostics;

public:
    explicit JitFailure(std::string diagnostics)
        : FractalSharkSeriousException(diagnostics), m_Diagnostics(std::move(diagnostics))
    {
    }
    const char *
    what() const noexcept override
    {
        return m_Diagnostics.c_str();
    }
};

void
CheckJit(cudaError_t status, const char *log)
{
    if (status != cudaSuccess) {
        // The editor can recover from a rejected draft. Consume its per-thread
        // runtime error here so the next valid launch does not report it again.
        cudaGetLastError();
        throw JitFailure(std::string("Formula JIT failed: ") + cudaGetErrorString(status) + "\n" + log);
    }
}
#endif
} // namespace
bool
SupportsSharedSpills()
{
#if CUDART_VERSION >= 12080
    int version{};
    // Source previews and file validation also work on hosts without a GPU.
    if (cudaDriverGetVersion(&version) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return version >= 13000;
#else
    return false;
#endif
}

struct Kernel::Library {
    Library() = default;
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;

    Precision Mode{};
    std::string NarrowDetails, WideDetails;
#if CUDART_VERSION >= 12080
    cudaLibrary_t Handle{};
    cudaKernel_t Narrow{}, Wide{};
    // Library loading can defer assembly until function lookup. Keep the
    // output buffer and JIT option storage alive until after unload.
    std::vector<char> LogBuffer = std::vector<char>(16384);
    std::vector<cudaJitOption> Keys;
    std::vector<void *> Values;
    ~Library()
    {
        if (Handle)
            cudaLibraryUnload(Handle);
    }

    void
    Load(const std::string &text, Precision requested, JitOptions options, bool manual)
    {
        auto check = [&](cudaError_t result) { CheckJit(result, LogBuffer.data()); };
        auto option = [&](cudaJitOption key, uintptr_t value) {
            Keys.push_back(key);
            Values.push_back(reinterpret_cast<void *>(value));
        };
        option(cudaJitErrorLogBuffer, reinterpret_cast<uintptr_t>(LogBuffer.data()));
        option(cudaJitErrorLogBufferSizeBytes, LogBuffer.size() - 1);
        if (options.RegisterLimit) {
            option(cudaJitMaxRegisters, options.RegisterLimit);
#if CUDART_VERSION >= 13000
            // .maxntid otherwise takes precedence over the experimental cap.
            option(cudaJitOverrideDirectiveValues, 1);
#else
            throw FractalSharkSeriousException("Register cap benchmark requires CUDA 13");
#endif
        }
        int maxThreads{};
        check(cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
        const auto start = std::chrono::steady_clock::now();
        check(cudaLibraryLoadData(&Handle,
                                  text.c_str(),
                                  Keys.data(),
                                  Values.data(),
                                  static_cast<unsigned>(Keys.size()),
                                  nullptr,
                                  nullptr,
                                  0));
        check(cudaLibraryGetKernel(&Narrow, Handle, "formula32"));
        check(cudaLibraryGetKernel(&Wide, Handle, "formula64"));
        // Force lazy JIT for both counter widths before accepting a new edit.
        auto details = [&](cudaKernel_t entry, const char *name) {
            cudaFuncAttributes attrs{};
            check(cudaFuncGetAttributes(&attrs, entry));
            int blocks{};
            constexpr int threads = BlockWidth * BlockHeight;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, entry, threads, 0));
            if (blocks <= 0 || attrs.maxThreadsPerBlock < threads)
                throw FractalSharkSeriousException("PTX cannot launch a 16x8 block");
            std::ostringstream s;
            s << "Formula precision = " << Name(requested) << " -> " << Name(Mode)
              << (manual ? " (edited PTX)" : "") << ", " << name << ", " << attrs.numRegs
              << " registers/thread, " << attrs.localSizeBytes << " local bytes/thread, "
              << attrs.sharedSizeBytes << " shared bytes/block, " << blocks << " blocks/SM, "
              << blocks * threads * 100 / maxThreads << "% theoretical occupancy\r\n";
            return s.str();
        };
        NarrowDetails = details(Narrow, "formula32");
        WideDetails = details(Wide, "formula64");
        const auto ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        auto elapsed = "PTX load and JIT = " + std::to_string(ms) + " ms (both entries)\r\n";
        NarrowDetails += elapsed;
        WideDetails += elapsed;
    }
#endif
};

Kernel::Kernel(const Program &program, Precision requested, JitOptions options, const PtxDraft *manual)
    : Requested(requested), Rebasable(program.Rebasable)
{
#if CUDART_VERSION >= 12080
    CheckJit(cudaSetDevice(0), "");
    CheckJit(cudaDeviceGetAttribute(
                 &m_Choices.SingleToDoubleRatio, cudaDevAttrSingleToDoublePrecisionPerfRatio, 0),
             "");
    m_Choices.Perturbation = program.Context == Section::Delta;
    m_Choices.FloatAvailable = !program.NeedsWideRange;
    m_Choices.PairAvailable = m_Choices.FloatAvailable && program.PairError.empty();
    const bool spills = options.AllowSharedSpills && SupportsSharedSpills();
    for (auto mode : Choices) {
        if (mode == Precision::Auto)
            continue;
        if (requested != Precision::Auto && requested != mode)
            continue;
        if (requested == Precision::Auto) {
            if (mode == Precision::Float && !m_Choices.FloatAvailable)
                continue;
            if (mode == Precision::DoubleFloat &&
                (!m_Choices.PairAvailable || m_Choices.Perturbation ||
                 m_Choices.SingleToDoubleRatio < Selection::PreferPairRatio))
                continue;
        }
        std::string ptx;
        if (manual)
            ptx = manual->Module();
        else if (mode == Precision::Float)
            ptx = GeneratePtx<float>(program, spills);
        else if (mode == Precision::Double)
            ptx = GeneratePtx<double>(program, spills);
        else if (requested == Precision::Auto) {
            // Pair expansion can exceed the generator's register budget for a
            // formula that still fits in both native formats. Keep Auto usable.
            try {
                ptx = GeneratePtx<MattDblflt>(program, spills);
            } catch (const PtxExpansionLimit &) {
                m_Choices.PairAvailable = false;
                continue;
            }
        } else
            ptx = GeneratePtx<MattDblflt>(program, spills);
        auto library = std::make_unique<Library>();
        library->Mode = mode;
        library->Load(ptx, requested, options, manual != nullptr);
        m_Libraries.push_back(std::move(library));
    }
#else
    throw FractalSharkSeriousException("Custom formulas require a build with CUDA 12.8 or newer");
#endif
}
Kernel::~Kernel() = default;
const Kernel::Library &
Kernel::Find(Precision precision) const
{
    for (const auto &library : m_Libraries)
        if (library->Mode == precision)
            return *library;
    throw FractalSharkSeriousException("Missing compiled formula precision");
}
const void *
Kernel::Entry(Precision precision, bool wideCounter) const
{
#if CUDART_VERSION >= 12080
    const auto &library = Find(precision);
    return wideCounter ? library.Wide : library.Narrow;
#else
    return nullptr;
#endif
}
std::string
Kernel::Details(Precision precision, bool wideCounter) const
{
    const auto &library = Find(precision);
    return wideCounter ? library.WideDetails : library.NarrowDetails;
}
} // namespace Formula

template <typename IterType, class T>
uint32_t
GPURenderer::RenderFormula(const Formula::Kernel &kernel,
                           T cx,
                           T cy,
                           T dx,
                           T dy,
                           IterType limit,
                           const GPUPerturbResults<IterType, T, PerturbExtras::Disable> *reference)
{
    static_assert(NB_THREADS_W == Formula::BlockWidth && NB_THREADS_H == Formula::BlockHeight);
    constexpr bool pair = std::is_same_v<T, CudaDblflt<MattDblflt>>;
    constexpr auto precision = pair                        ? Formula::Precision::DoubleFloat
                               : std::is_same_v<T, double> ? Formula::Precision::Double
                                                           : Formula::Precision::Float;
    if (!MemoryInitialized() || sizeof(IterType) != m_IterTypeSize)
        return cudaErrorInvalidValue;
    // Arguments are copied during launch. Keep the pitch in samples, as in
    // ConvertLocToIndex, and include any supersampling in the logical extents.
    uint32_t pitch = w_block * NB_THREADS_W;
    std::vector<void *> args{&OutputIterMatrix, &m_Width, &m_Height, &pitch};
    auto scalar = [&](T &value) {
        if constexpr (pair) {
            static_assert(sizeof(GPUReferenceIter<T, PerturbExtras::Disable>) == 4 * sizeof(float));
            args.push_back(&value.d.head);
            args.push_back(&value.d.tail);
        } else
            args.push_back(&value);
    };
    scalar(cx);
    scalar(cy);
    scalar(dx);
    scalar(dy);
    args.push_back(&limit);
    const GPUReferenceIter<T, PerturbExtras::Disable> *base{}, *last{};
    T refX{}, refY{};
    // CUDA copies the pointer value from this argument slot during launch.
    // Keep the slot separate from the owner, which also handles early exits.
    uint32_t *failure = nullptr;
    std::unique_ptr<uint32_t, FreeOnStream> failureOwner{nullptr, FreeOnStream{m_ComputeStream}};
    if (reference) {
        auto *device = m_PerturbResults.GetPtr1<IterType, T, PerturbExtras::Disable>();
        if (!device || !reference->GetUncompressedSize())
            return cudaErrorInvalidValue;
        base = device->GetFullOrbit();
        last = base + (reference->GetUncompressedSize() - 1);
        refX = reference->GetOrbitXLow();
        refY = reference->GetOrbitYLow();
        args.push_back(&base);
        args.push_back(&last);
        scalar(refX);
        scalar(refY);
        args.push_back(&failure);
        // Only a short, stateful orbit needs a device-to-host error flag.
        if (!kernel.Rebasable && limit >= reference->GetUncompressedSize()) {
            auto result = cudaMallocAsync(&failure, sizeof(*failure), m_ComputeStream);
            if (result != cudaSuccess)
                return result;
            failureOwner.reset(failure);
            result = cudaMemsetAsync(failure, 0, sizeof(*failure), m_ComputeStream);
            if (result != cudaSuccess)
                return result;
        }
    }
    auto status = cudaLaunchKernel(kernel.Entry(precision, sizeof(IterType) == sizeof(uint64_t)),
                                   dim3(w_block, h_block),
                                   dim3(NB_THREADS_W, NB_THREADS_H),
                                   args.data(),
                                   0,
                                   m_ComputeStream);
    if (failure) {
        uint32_t exhausted{};
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(
                &exhausted, failure, sizeof(exhausted), cudaMemcpyDeviceToHost, m_ComputeStream);
        // On the normal path report a failed free and fence the stack readback.
        const auto released = cudaFreeAsync(failureOwner.release(), m_ComputeStream);
        const auto completed = cudaStreamSynchronize(m_ComputeStream);
        if (status == cudaSuccess)
            status = released;
        if (status == cudaSuccess)
            status = completed;
        if (status == cudaSuccess && exhausted)
            throw FractalSharkSeriousException("Reference ended before pixel convergence. Cannot rebase "
                                               "a time-dependent or stateful recurrence.");
    }
    return status;
}

template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    float,
    float,
    float,
    float,
    uint32_t,
    const GPUPerturbResults<uint32_t, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    double,
    double,
    double,
    double,
    uint32_t,
    const GPUPerturbResults<uint32_t, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    uint32_t,
    const GPUPerturbResults<uint32_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable> *);
template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    float,
    float,
    float,
    float,
    uint64_t,
    const GPUPerturbResults<uint64_t, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    double,
    double,
    double,
    double,
    uint64_t,
    const GPUPerturbResults<uint64_t, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::RenderFormula(
    const Formula::Kernel &,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    CudaDblflt<MattDblflt>,
    uint64_t,
    const GPUPerturbResults<uint64_t, CudaDblflt<MattDblflt>, PerturbExtras::Disable> *);

GPURenderer::GPURenderer() { ClearLocals(); }

GPURenderer::~GPURenderer()
{
    ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
}

uint32_t
GPURenderer::TestCudaIsWorking(GpuDiagnostics &diagnostics)
{
    // The toolkit runtime is statically linked, even when no driver is present.
    diagnostics.RuntimeVersion = CUDART_VERSION;
    int deviceCount = 0;

    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess)
        return false;

    if (deviceCount <= 0)
        return false;

    // Try to actually select device 0
    err = cudaSetDevice(0);
    if (err != cudaSuccess)
        return false;

    // Force a lightweight runtime interaction
    err = cudaFree(nullptr);
    if (err != cudaSuccess)
        return false;

    // Optional identification must never decide whether the renderer can use CUDA.
    // The thread exits after probing. No device calls are needed to open the About dialog.
    int driverVersion{};
    if (cudaDriverGetVersion(&driverVersion) == cudaSuccess)
        diagnostics.DriverVersion = driverVersion;
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) {
        diagnostics.Device = properties.name;
        diagnostics.Major = properties.major;
        diagnostics.Minor = properties.minor;
        diagnostics.MemoryBytes = properties.totalGlobalMem;
    }
    return true;
}

void
GPURenderer::ResetPalettesOnly()
{
    if (Pals.local_pal != nullptr) {
        cudaFreeAsync(Pals.local_pal, m_ComputeStream);
        Pals.local_pal = nullptr;
    }
}

void
GPURenderer::ResetMemory(ResetLocals locals,
                         ResetPalettes palettes,
                         ResetPerturb perturb,
                         ResetStreams streams)
{

    const cudaStream_t displayStream = m_DisplayStream;
    const cudaStream_t computeStream = m_ComputeStream;

    if (OutputIterMatrix != nullptr) {
        cudaFreeAsync(OutputIterMatrix, m_ComputeStream);
        OutputIterMatrix = nullptr;
    }

    if (OutputReductionResults != nullptr) {
        cudaFreeAsync(OutputReductionResults, m_ComputeStream);
        OutputReductionResults = nullptr;
    }

    if (OutputColorMatrix.aa_colors != nullptr) {
        cudaFreeAsync(OutputColorMatrix.aa_colors, m_ComputeStream);
        OutputColorMatrix.aa_colors = nullptr;
    }

    if (palettes == ResetPalettes::Yes) {
        ResetPalettesOnly();
    }

    if (perturb == ResetPerturb::Yes) {
        m_ReferenceUpload = {};
        m_PerturbResults.DeleteAll();
    }

    if (streams == ResetStreams::Destroy && computeStream != nullptr) {
        cudaStreamSynchronize(computeStream);
    }

    if (streams == ResetStreams::Destroy && displayStream != nullptr) {
        cudaStreamSynchronize(displayStream);
    }

    if (streams == ResetStreams::Destroy && displayStream != nullptr) {
        cudaStreamDestroy(displayStream);
    }

    if (streams == ResetStreams::Destroy && computeStream != nullptr) {
        cudaStreamDestroy(computeStream);
    }

    if (locals == ResetLocals::Yes) {
        ClearLocals();
    }
}

void
GPURenderer::ClearLocals()
{
    // This function assumes memory is freed!
    OutputIterMatrix = nullptr;
    OutputReductionResults = nullptr;
    OutputColorMatrix = {};

    m_Width = 0;
    m_Height = 0;
    m_ColorWidth = 0;
    m_ColorHeight = 0;
    m_Antialiasing = 0;
    m_IterTypeSize = 0;
    w_block = 0;
    h_block = 0;
    m_ColorWidthBlocks = 0;
    m_ColorHeightBlocks = 0;
    N_cu = 0;
    N_color_cu = 0;

    m_ComputeStream = nullptr;
    m_DisplayStream = nullptr;

    // ResetMemory releases perturbation owners before tearing down their streams.
    Pals = {};
}

template <typename IterType>
void
GPURenderer::ClearMemory()
{
    if (OutputIterMatrix != nullptr) {
        cudaMemsetAsync(OutputIterMatrix, 0, N_cu * sizeof(IterType), m_ComputeStream);
    }

    if (OutputReductionResults != nullptr) {
        cudaMemsetAsync(OutputReductionResults, 0, sizeof(IterType), m_ComputeStream);
    }

    if (OutputColorMatrix.aa_colors != nullptr) {
        cudaMemsetAsync(OutputColorMatrix.aa_colors, 0, N_color_cu * sizeof(Color16), m_ComputeStream);
    }
}

template void GPURenderer::ClearMemory<uint32_t>();
template void GPURenderer::ClearMemory<uint64_t>();

template <typename IterType>
uint32_t
GPURenderer::InitializeWorkspace(uint32_t antialiasWidth,
                                 uint32_t antialiasHeight,
                                 uint32_t antialiasing,
                                 bool expectedReuse)
{
    // Ensure compute stream exists before any cudaMallocAsync/cudaFreeAsync calls
    if (m_ComputeStream == nullptr) {
        int streamPriorityLow;
        int streamPriorityHigh;
        cudaError_t err = cudaDeviceGetStreamPriorityRange(&streamPriorityLow, &streamPriorityHigh);
        if (err != cudaSuccess) {
            return err;
        }

        // Compute gets low priority; display gets high priority so
        // progressive frame extraction preempts compute work.
        err = cudaStreamCreateWithPriority(&m_ComputeStream, cudaStreamNonBlocking, streamPriorityLow);
        if (err != cudaSuccess) {
            return err;
        }

        err = cudaStreamCreateWithPriority(&m_DisplayStream, cudaStreamNonBlocking, streamPriorityHigh);
        if (err != cudaSuccess) {
            ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
            return err;
        }
    }

    if ((m_Width == antialiasWidth) && (m_Height == antialiasHeight) &&
        (m_Antialiasing == antialiasing) && (m_IterTypeSize == sizeof(IterType)) && expectedReuse) {
        return 0;
    }

    if (antialiasing > 4 || antialiasing < 1) {
        return FractalSharkError::Error3;
    }

    if (antialiasWidth % antialiasing != 0) {
        return FractalSharkError::Error4;
    }

    if (antialiasHeight % antialiasing != 0) {
        return FractalSharkError::Error5;
    }

    w_block =
        antialiasWidth / GPURenderer::NB_THREADS_W + (antialiasWidth % GPURenderer::NB_THREADS_W != 0);
    h_block =
        antialiasHeight / GPURenderer::NB_THREADS_H + (antialiasHeight % GPURenderer::NB_THREADS_H != 0);
    m_Width = antialiasWidth;
    m_Height = antialiasHeight;
    m_Antialiasing = antialiasing;
    m_IterTypeSize = sizeof(IterType);
    N_cu = static_cast<decltype(N_cu)>(w_block) * NB_THREADS_W * h_block * NB_THREADS_H;

    const auto colorWidth = antialiasWidth / antialiasing;
    const auto colorHeight = antialiasHeight / antialiasing;
    m_ColorWidthBlocks =
        colorWidth / GPURenderer::NB_THREADS_W_AA + (colorWidth % GPURenderer::NB_THREADS_W_AA != 0);
    m_ColorHeightBlocks =
        colorHeight / GPURenderer::NB_THREADS_H_AA + (colorHeight % GPURenderer::NB_THREADS_H_AA != 0);
    m_ColorWidth = colorWidth;
    m_ColorHeight = colorHeight;
    N_color_cu = static_cast<decltype(N_color_cu)>(m_ColorWidthBlocks) * NB_THREADS_W_AA *
                 m_ColorHeightBlocks * NB_THREADS_H_AA;

    ResetMemory(ResetLocals::No, ResetPalettes::No, ResetPerturb::Yes, ResetStreams::No);

    {
        IterType *tempiter = nullptr;
        cudaError_t err = cudaMallocAsync(&tempiter, N_cu * sizeof(IterType), m_ComputeStream);
        if (err != cudaSuccess) {
            ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
            return err;
        }

        OutputIterMatrix = tempiter;
    }

    {
        // Unconditionally allocate uint64_t
        ReductionResults *tempreduction = nullptr;
        cudaError_t err = cudaMallocAsync(&tempreduction, sizeof(ReductionResults), m_ComputeStream);
        if (err != cudaSuccess) {
            ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
            return err;
        }

        OutputReductionResults = tempreduction;
    }

    {
        Color16 *tempaa = nullptr;

        cudaError_t err = cudaMallocAsync(&tempaa, N_color_cu * sizeof(Color16), m_ComputeStream);
        if (err != cudaSuccess) {
            ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
            return err;
        }

        OutputColorMatrix.aa_colors = tempaa;
    }

    ClearMemory<IterType>();

    return 0;
}

template uint32_t GPURenderer::InitializeWorkspace<uint32_t>(uint32_t, uint32_t, uint32_t, bool);
template uint32_t GPURenderer::InitializeWorkspace<uint64_t>(uint32_t, uint32_t, uint32_t, bool);

template <typename IterType>
uint32_t
GPURenderer::InitializeMemory(uint32_t width,
                              uint32_t height,
                              uint32_t aa,
                              PaletteSource source,
                              uint32_t aux,
                              PaletteMapping mapping,
                              uint64_t maximum,
                              uint64_t generation,
                              bool expectedReuse)
{
    if (maximum < 2 || aux >= 64)
        return cudaErrorInvalidValue;
    auto result = InitializeWorkspace<IterType>(width, height, aa, expectedReuse);
    if (result)
        return result;

    // A built-in's stop address identifies the recipe. Count distinguishes
    // depths, and generation distinguishes replacement random/custom data.
    if (Pals.cached_hostPalInterleaved != source.Colors || Pals.local_palIters != source.Count ||
        Pals.cached_paletteGeneration != generation) {
        ResetPalettesOnly();
        Pals = {};
        if (source.Count) {
            Color16 *colors = nullptr;
            const size_t bytes = source.Count * sizeof(Color16);
            result = cudaMallocAsync(&colors, bytes, m_ComputeStream);
            if (result)
                return result;
            std::unique_ptr<Color16, FreeOnStream> pendingColors{colors, FreeOnStream{m_ComputeStream}};
            if (source.IsGradient())
                result = GeneratePaletteGpu(source, colors, m_ComputeStream);
            else
                result = cudaMemcpyAsync(
                    colors, source.Colors, bytes, cudaMemcpyHostToDevice, m_ComputeStream);
            // Progressive reads can use the display stream before the render
            // finishes. Only a cache miss needs this fence.
            const auto completed = SyncComputeStream();
            if (result || completed)
                return result ? result : completed;
            Pals = Palette(colors, source.Count, aux, source.Colors);
            pendingColors.release(); // ResetPalettesOnly now owns the allocation.
        }
        Pals.cached_paletteGeneration = generation;
    }
    Pals.palette_aux_depth = aux;
    Pals.Mapping = mapping;
    Pals.m_MaxPossibleIterations = maximum;
    return 0;
}
template uint32_t GPURenderer::InitializeMemory<uint32_t>(
    uint32_t, uint32_t, uint32_t, PaletteSource, uint32_t, PaletteMapping, uint64_t, uint64_t, bool);
template uint32_t GPURenderer::InitializeMemory<uint64_t>(
    uint32_t, uint32_t, uint32_t, PaletteSource, uint32_t, PaletteMapping, uint64_t, uint64_t, bool);

template <class I, class Target, class TargetSub, class Source, class SourceSub>
uint32_t
GPURenderer::InitializeLossless(size_t generation,
                                const Lossless::View &view,
                                I period,
                                const LAReference<I, Source, SourceSub, PerturbExtras::Disable> *table)
{
    if (!m_ComputeStream || !generation || view.Count > (std::numeric_limits<I>::max)())
        return cudaErrorInvalidValue;

    // A double and a paired PO launch can share the same source generation.
    // Their device dictionaries and LA rows have different scalar layouts.
    const auto *existing = m_PerturbResults.GetLossless();
    if (existing && existing->Matches<Target>(view.Extended) && m_UploadCounterBytes == sizeof(I) &&
        generation == m_PerturbResults.GetHostGenerationNumber1() &&
        (!table || generation == m_PerturbResults.GetHostLaGenerationNumber1()))
        return cudaSuccess;

    m_PerturbResults.DeleteAll();
    const auto upload = [&]() -> uint32_t {
        auto storage = std::make_unique<Lossless::Upload>(m_ComputeStream);
        std::unique_ptr<GPU_LAReference<I, Target, TargetSub>> rows;
        // Host data and temporary conversion buffers remain live until the
        // stream finishes, including on a failed allocation or transfer.
        PendingRendererWork copies(m_ComputeStream);
        if (const auto error = storage->Initialize<Target>(view, period, SIZE_MAX))
            return error;
        if (table) {
            rows = std::make_unique<GPU_LAReference<I, Target, TargetSub>>(*table, m_ComputeStream);
            if (const auto error = rows->CheckValid())
                return error;
        }
        if (const auto error = copies.Finish(cudaSuccess))
            return error;
        m_CustomUpload = false;
        m_UploadCounterBytes = sizeof(I);
        m_ReferenceUpload = {generation,
                             storage->StorageBytes(false),
                             storage->StorageBytes(true),
                             rows ? rows->StorageBytes(false) : 0,
                             rows ? rows->StorageBytes(true) : 0,
                             storage->Direct()};
        m_PerturbResults.SetLossless(generation, std::move(storage));
        if (rows)
            m_PerturbResults.SetLaReference1(generation, std::move(rows));
        return cudaSuccess;
    };
    const auto result = upload();
    if (result != cudaSuccess)
        ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
    return result;
}

template uint32_t GPURenderer::InitializeLossless<uint32_t, float, float, float, float>(
    size_t,
    const Lossless::View &,
    uint32_t,
    const LAReference<uint32_t, float, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint32_t, HDRFloat<float>, float, HDRFloat<float>, float>(
        size_t,
        const Lossless::View &,
        uint32_t,
        const LAReference<uint32_t, HDRFloat<float>, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::InitializeLossless<uint64_t, float, float, float, float>(
    size_t,
    const Lossless::View &,
    uint64_t,
    const LAReference<uint64_t, float, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint64_t, HDRFloat<float>, float, HDRFloat<float>, float>(
        size_t,
        const Lossless::View &,
        uint64_t,
        const LAReference<uint64_t, HDRFloat<float>, float, PerturbExtras::Disable> *);
template uint32_t GPURenderer::InitializeLossless<uint32_t, double, double, double, double>(
    size_t,
    const Lossless::View &,
    uint32_t,
    const LAReference<uint32_t, double, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint32_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, double, double>(
        size_t,
        const Lossless::View &,
        uint32_t,
        const LAReference<uint32_t, double, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint32_t, HDRFloat<double>, double, HDRFloat<double>, double>(
        size_t,
        const Lossless::View &,
        uint32_t,
        const LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::InitializeLossless<uint32_t,
                                                  HDRFloat<CudaDblflt<MattDblflt>>,
                                                  CudaDblflt<MattDblflt>,
                                                  HDRFloat<double>,
                                                  double>(
    size_t,
    const Lossless::View &,
    uint32_t,
    const LAReference<uint32_t, HDRFloat<double>, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::InitializeLossless<uint64_t, double, double, double, double>(
    size_t,
    const Lossless::View &,
    uint64_t,
    const LAReference<uint64_t, double, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint64_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, double, double>(
        size_t,
        const Lossless::View &,
        uint64_t,
        const LAReference<uint64_t, double, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::
    InitializeLossless<uint64_t, HDRFloat<double>, double, HDRFloat<double>, double>(
        size_t,
        const Lossless::View &,
        uint64_t,
        const LAReference<uint64_t, HDRFloat<double>, double, PerturbExtras::Disable> *);
template uint32_t GPURenderer::InitializeLossless<uint64_t,
                                                  HDRFloat<CudaDblflt<MattDblflt>>,
                                                  CudaDblflt<MattDblflt>,
                                                  HDRFloat<double>,
                                                  double>(
    size_t,
    const Lossless::View &,
    uint64_t,
    const LAReference<uint64_t, HDRFloat<double>, double, PerturbExtras::Disable> *);

template <typename IterType, class T1, class SubType, PerturbExtras PExtras, class T2>
uint32_t
GPURenderer::InitializePerturb(bool custom,
                               size_t generation1,
                               const GPUPerturbResults<IterType, T1, PExtras> *first,
                               size_t generation2,
                               const GPUPerturbResults<IterType, T2, PExtras> *second,
                               const LAReference<IterType, T1, SubType, PExtras> *table)
{
    if (!m_ComputeStream || !first || !generation1 || ((second != nullptr) != (generation2 != 0)))
        return cudaErrorInvalidValue;

    // Each renderer owns one upload. The host assigns a new ID whenever
    // rows change, even if the underlying orbit has never moved.
    if (!m_PerturbResults.GetLossless() && custom == m_CustomUpload &&
        m_UploadCounterBytes == sizeof(IterType) &&
        generation1 == m_PerturbResults.GetHostGenerationNumber1() &&
        generation2 == m_PerturbResults.GetHostGenerationNumber2() &&
        (!table || generation1 == m_PerturbResults.GetHostLaGenerationNumber1()))
        return cudaSuccess;

    m_PerturbResults.DeleteAll();
    const auto upload = [&]() -> uint32_t {
        std::unique_ptr<GPUPerturbSingleResults<IterType, T1, PExtras>> orbit1;
        std::unique_ptr<GPUPerturbSingleResults<IterType, T2, PExtras>> orbit2;
        std::unique_ptr<GPU_LAReference<IterType, T1, SubType>> rows;
        // The next worker may replace host rows as soon as calculation
        // unlocks. Finish the copies on this stream before publication,
        // including on errors. Declare the fence last so it runs before
        // any partially initialized allocation is released.
        PendingRendererWork copies(m_ComputeStream);
        const auto stage = [&]<class T>(const GPUPerturbResults<IterType, T, PExtras> &source) {
            return std::make_unique<GPUPerturbSingleResults<IterType, T, PExtras>>(
                source.GetCompressedSize(),
                source.GetUncompressedSize(),
                source.GetPeriodMaybeZero(),
                source.GetOrbitXLow(),
                source.GetOrbitYLow(),
                source.GetFullOrbit(),
                m_ComputeStream);
        };

        orbit1 = stage(*first);
        if (const auto error = orbit1->CheckValid())
            return error;
        if (second) {
            orbit2 = stage(*second);
            if (const auto error = orbit2->CheckValid())
                return error;
        }
        if (table) {
            rows = std::make_unique<GPU_LAReference<IterType, T1, SubType>>(*table, m_ComputeStream);
            if (const auto error = rows->CheckValid())
                return error;
        }
        if (const auto error = copies.Finish(cudaSuccess))
            return error;

        m_CustomUpload = custom;
        m_UploadCounterBytes = sizeof(IterType);
        m_ReferenceUpload = {generation1,
                             orbit1->StorageBytes(false),
                             orbit1->StorageBytes(true),
                             rows ? rows->StorageBytes(false) : 0,
                             rows ? rows->StorageBytes(true) : 0,
                             false};
        m_PerturbResults.SetPtr1(generation1, std::move(orbit1));
        if (orbit2)
            m_PerturbResults.SetPtr2(generation2, std::move(orbit2));
        if (rows)
            m_PerturbResults.SetLaReference1(generation1, std::move(rows));
        return cudaSuccess;
    };
    const auto result = upload();
    if (result != cudaSuccess)
        ResetMemory(ResetLocals::Yes, ResetPalettes::Yes, ResetPerturb::Yes, ResetStreams::Destroy);
    return result;
}

#define DefineInitializePerturb(IterType, T1, SubType, PExtras, T2)                                     \
    template uint32_t GPURenderer::InitializePerturb<IterType, T1, SubType, PExtras, T2>(               \
        bool custom,                                                                                    \
        size_t generation1,                                                                             \
        const GPUPerturbResults<IterType, T1, PExtras> *Perturb1,                                       \
        size_t GenerationNumber2,                                                                       \
        const GPUPerturbResults<IterType, T2, PExtras> *Perturb2,                                       \
        const LAReference<IterType, T1, SubType, PExtras> *LaReferenceHost);

DefineInitializePerturb(uint32_t, float, float, PerturbExtras::Disable, float);
DefineInitializePerturb(uint32_t, double, double, PerturbExtras::Disable, double);
DefineInitializePerturb(uint32_t,
                        CudaDblflt<MattDblflt>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::Disable,
                        CudaDblflt<MattDblflt>);
DefineInitializePerturb(uint32_t, class HDRFloat<float>, float, PerturbExtras::Disable, HDRFloat<float>);
DefineInitializePerturb(
    uint32_t, class HDRFloat<double>, double, PerturbExtras::Disable, HDRFloat<double>);
DefineInitializePerturb(uint32_t,
                        class HDRFloat<CudaDblflt<MattDblflt>>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::Disable,
                        HDRFloat<CudaDblflt<MattDblflt>>);

DefineInitializePerturb(uint32_t, float, float, PerturbExtras::SimpleCompression, float);
DefineInitializePerturb(uint32_t, double, double, PerturbExtras::SimpleCompression, double);
DefineInitializePerturb(uint32_t,
                        CudaDblflt<MattDblflt>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::SimpleCompression,
                        CudaDblflt<MattDblflt>);
DefineInitializePerturb(
    uint32_t, class HDRFloat<float>, float, PerturbExtras::SimpleCompression, HDRFloat<float>);
DefineInitializePerturb(
    uint32_t, class HDRFloat<double>, double, PerturbExtras::SimpleCompression, HDRFloat<double>);
DefineInitializePerturb(uint32_t,
                        class HDRFloat<CudaDblflt<MattDblflt>>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::SimpleCompression,
                        HDRFloat<CudaDblflt<MattDblflt>>);

DefineInitializePerturb(uint64_t, float, float, PerturbExtras::Disable, float);
DefineInitializePerturb(uint64_t, double, double, PerturbExtras::Disable, double);
DefineInitializePerturb(uint64_t,
                        CudaDblflt<MattDblflt>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::Disable,
                        CudaDblflt<MattDblflt>);
DefineInitializePerturb(uint64_t, class HDRFloat<float>, float, PerturbExtras::Disable, HDRFloat<float>);
DefineInitializePerturb(
    uint64_t, class HDRFloat<double>, double, PerturbExtras::Disable, HDRFloat<double>);
DefineInitializePerturb(uint64_t,
                        class HDRFloat<CudaDblflt<MattDblflt>>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::Disable,
                        HDRFloat<CudaDblflt<MattDblflt>>);

DefineInitializePerturb(uint64_t, float, float, PerturbExtras::SimpleCompression, float);
DefineInitializePerturb(uint64_t, double, double, PerturbExtras::SimpleCompression, double);
DefineInitializePerturb(uint64_t,
                        CudaDblflt<MattDblflt>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::SimpleCompression,
                        CudaDblflt<MattDblflt>);
DefineInitializePerturb(
    uint64_t, class HDRFloat<float>, float, PerturbExtras::SimpleCompression, HDRFloat<float>);
DefineInitializePerturb(
    uint64_t, class HDRFloat<double>, double, PerturbExtras::SimpleCompression, HDRFloat<double>);
DefineInitializePerturb(uint64_t,
                        class HDRFloat<CudaDblflt<MattDblflt>>,
                        CudaDblflt<MattDblflt>,
                        PerturbExtras::SimpleCompression,
                        HDRFloat<CudaDblflt<MattDblflt>>);

bool
GPURenderer::MemoryInitialized() const
{
    if (OutputIterMatrix == nullptr) {
        return false;
    }

    if (OutputReductionResults == nullptr) {
        return false;
    }

    if (OutputColorMatrix.aa_colors == nullptr) {
        return false;
    }

    return true;
}

template <typename IterType>
uint32_t
GPURenderer::RenderCurrent(IterType numIterations,
                           IterType *iterBuffer,
                           Color16 *colorBuffer,
                           ReductionResults *reductionResults,
                           bool progressive)
{

    if (!MemoryInitialized()) {
        return cudaSuccess;
    }

    cudaStream_t stream = progressive ? m_DisplayStream : m_ComputeStream;

    // Direct renders and PNG exports only need the original sample grid.
    // Keep the usual padded transfer and stream ordering, but skip the
    // color and reduction kernels when neither output was requested.
    if (!progressive && iterBuffer && !colorBuffer && !reductionResults)
        return ExtractItersAndColors<IterType>(iterBuffer, nullptr, nullptr, stream);

    // Basic grayscale has no lookup table. A full render after a palette
    // change must use the same mode as recoloring the retained counts.
    const auto mode = Pals.local_palIters == 0 ? FractalShark::ColoringMode::BasicGrayscale
                                               : FractalShark::ColoringMode::PaletteLookup;
    uint32_t result = RunAntialiasing(numIterations, stream, mode);

    if (!result) {
        result = ExtractItersAndColors<IterType>(iterBuffer, colorBuffer, reductionResults, stream);
    }

    return result;
}

template uint32_t GPURenderer::RenderCurrent(uint32_t n_iterations,
                                             uint32_t *iter_buffer,
                                             Color16 *color_buffer,
                                             ReductionResults *reduction_results,
                                             bool progressive);
template uint32_t GPURenderer::RenderCurrent(uint64_t n_iterations,
                                             uint64_t *iter_buffer,
                                             Color16 *color_buffer,
                                             ReductionResults *reduction_results,
                                             bool progressive);

template <typename IterType>
uint32_t
GPURenderer::UploadHostIterations(const IterType *hostIters, size_t rowStrideElements)
{
    if (!MemoryInitialized() || hostIters == nullptr || m_Width == 0 || m_Height == 0 ||
        m_IterTypeSize != sizeof(IterType) || rowStrideElements < m_Width ||
        rowStrideElements > std::numeric_limits<size_t>::max() / sizeof(IterType) / m_Height) {
        return cudaErrorInvalidValue;
    }
    return cudaMemcpy2DAsync(OutputIterMatrix,
                             static_cast<size_t>(w_block) * NB_THREADS_W * sizeof(IterType),
                             hostIters,
                             rowStrideElements * sizeof(IterType),
                             static_cast<size_t>(m_Width) * sizeof(IterType),
                             m_Height,
                             cudaMemcpyHostToDevice,
                             m_ComputeStream);
}

template <typename IterType>
uint32_t
GPURenderer::RecolorFromHostIterations(const IterType *hostIters,
                                       size_t rowStrideElements,
                                       IterType numIterations,
                                       FractalShark::ColoringMode coloringMode,
                                       Color16 *hostColors,
                                       size_t hostColorCapacity)
{
    PendingRendererWork pendingWork(m_ComputeStream);
    const size_t colorCount = static_cast<size_t>(m_ColorWidth) * m_ColorHeight;
    if (hostColors == nullptr || hostColorCapacity < colorCount ||
        colorCount > std::numeric_limits<size_t>::max() / sizeof(Color16) || numIterations == 0 ||
        (coloringMode != FractalShark::ColoringMode::PaletteLookup &&
         coloringMode != FractalShark::ColoringMode::BasicGrayscale)) {
        return pendingWork.Finish(cudaErrorInvalidValue);
    }
    uint32_t result = UploadHostIterations(hostIters, rowStrideElements);
    if (result == cudaSuccess) {
        result = RunAntialiasing(numIterations, m_ComputeStream, coloringMode);
    }
    if (result == cudaSuccess) {
        result = cudaMemcpyAsync(hostColors,
                                 OutputColorMatrix.aa_colors,
                                 colorCount * sizeof(Color16),
                                 cudaMemcpyDeviceToHost,
                                 m_ComputeStream);
    }
    return pendingWork.Finish(result);
}

template uint32_t GPURenderer::RecolorFromHostIterations<uint32_t>(
    const uint32_t *, size_t, uint32_t, FractalShark::ColoringMode, Color16 *, size_t);
template uint32_t GPURenderer::RecolorFromHostIterations<uint64_t>(
    const uint64_t *, size_t, uint64_t, FractalShark::ColoringMode, Color16 *, size_t);

uint32_t
GPURenderer::SyncComputeStream()
{
    return cudaStreamSynchronize(m_ComputeStream);
}

uint32_t
GPURenderer::WriteMovieSurface(FractalShark::NvencMovieEncoder &encoder,
                               size_t surface,
                               uint64_t iterations,
                               bool wideIterations)
{
    // Prepare the device iteration buffer on its producing stream. WriteGpu
    // fences this stream before the queue hands the surface to the encoder.
    const auto result = wideIterations
                            ? RunAntialiasing(iterations,
                                              m_ComputeStream,
                                              Pals.local_palIters ? ColoringMode::PaletteLookup
                                                                  : ColoringMode::BasicGrayscale)
                            : RunAntialiasing(static_cast<uint32_t>(iterations),
                                              m_ComputeStream,
                                              Pals.local_palIters ? ColoringMode::PaletteLookup
                                                                  : ColoringMode::BasicGrayscale);
    if (result != 0) {
        cudaStreamSynchronize(m_ComputeStream);
        return result;
    }
    return encoder.WriteGpu(surface, OutputColorMatrix.aa_colors, m_ComputeStream);
}

uint32_t
GPURenderer::SyncDisplayStream()
{
    return cudaStreamSynchronize(m_DisplayStream);
}

uint32_t
GPURenderer::QueryComputeStream()
{
    return cudaStreamQuery(m_ComputeStream);
}

static void CUDART_CB
ComputeDoneCallback(void *userData)
{
    auto *renderer = static_cast<GPURenderer *>(userData);
    renderer->SignalComputeDone();
}

uint32_t
GPURenderer::EnqueueComputeDoneCallback()
{
    return cudaLaunchHostFunc(m_ComputeStream, FractalShark::ComputeDoneCallback, this);
}

template <typename IterType, class T>
uint32_t
GPURenderer::Render(
    RenderAlgorithm algorithm, T cx, T cy, T dx, T dy, IterType n_iterations, int iteration_precision)
{
    if (!MemoryInitialized()) {
        return cudaSuccess;
    }

    dim3 nb_blocks(w_block, h_block, 1);
    dim3 threads_per_block(NB_THREADS_W, NB_THREADS_H, 1);

    if (algorithm == RenderAlgorithmEnum::Gpu1x64) {
        // all are doubleOnly
        if constexpr (EnableGpu1x64 && std::is_same_v<T, double>) {
            switch (iteration_precision) {
                case 1:
                    mandel_1x_double<IterType, 1>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 4:
                    mandel_1x_double<IterType, 4>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 8:
                    mandel_1x_double<IterType, 8>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 16:
                    mandel_1x_double<IterType, 16>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                default:
                    break;
            }
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu2x64) {
        if constexpr (EnableGpu2x64 && std::is_same_v<T, MattDbldbl>) {
            dbldbl cx2{cx.head, cx.tail};
            dbldbl cy2{cy.head, cy.tail};
            dbldbl dx2{dx.head, dx.tail};
            dbldbl dy2{dy.head, dy.tail};

            mandel_2x_double<IterType>
                <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                   OutputColorMatrix,
                                                   m_Width,
                                                   m_Height,
                                                   cx2,
                                                   cy2,
                                                   dx2,
                                                   dy2,
                                                   n_iterations);
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu4x64) {
        // qdbl
        if constexpr (EnableGpu4x64 && std::is_same_v<T, MattQDbldbl>) {
            GQD::gqd_real cx2;
            cx2 = GQD::make_qd(cx.x, cx.y, cx.z, cx.w);

            GQD::gqd_real cy2;
            cy2 = GQD::make_qd(cy.x, cy.y, cy.z, cy.w);

            GQD::gqd_real dx2;
            dx2 = GQD::make_qd(dx.x, dx.y, dx.z, dx.w);

            GQD::gqd_real dy2;
            dy2 = GQD::make_qd(dy.x, dy.y, dy.z, dy.w);

            mandel_4x_double<IterType>
                <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                   OutputColorMatrix,
                                                   m_Width,
                                                   m_Height,
                                                   cx2,
                                                   cy2,
                                                   dx2,
                                                   dy2,
                                                   n_iterations);
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu1x32) {
        if constexpr (EnableGpu1x32 && std::is_same_v<T, float>) {
            // floatOnly
            switch (iteration_precision) {
                case 1:
                    mandel_1x_float<IterType, 1>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 4:
                    mandel_1x_float<IterType, 4>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 8:
                    mandel_1x_float<IterType, 8>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                case 16:
                    mandel_1x_float<IterType, 16>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx,
                                                           cy,
                                                           dx,
                                                           dy,
                                                           n_iterations);
                    break;
                default:
                    break;
            }
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu2x32) {
        // flt
        if constexpr (EnableGpu2x32 && std::is_same_v<T, MattDblflt>) {
            dblflt cx2{cx.head, cx.tail};
            dblflt cy2{cy.head, cy.tail};
            dblflt dx2{dx.head, dx.tail};
            dblflt dy2{dy.head, dy.tail};

            switch (iteration_precision) {
                case 1:
                    mandel_2x_float<IterType, 1>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 4:
                    mandel_2x_float<IterType, 4>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 8:
                    mandel_2x_float<IterType, 8>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 16:
                    mandel_2x_float<IterType, 16>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                default:
                    break;
            }
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu4x32) {
        // qflt
        if constexpr (EnableGpu4x32 && std::is_same_v<T, MattQFltflt>) {
            GQF::gqf_real cx2;
            cx2 = GQF::make_qf(cx.x, cx.y, cx.z, cx.w);

            GQF::gqf_real cy2;
            cy2 = GQF::make_qf(cy.x, cy.y, cy.z, cy.w);

            GQF::gqf_real dx2;
            dx2 = GQF::make_qf(dx.x, dx.y, dx.z, dx.w);

            GQF::gqf_real dy2;
            dy2 = GQF::make_qf(dy.x, dy.y, dy.z, dy.w);

            mandel_4x_float<IterType>
                <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                   OutputColorMatrix,
                                                   m_Width,
                                                   m_Height,
                                                   cx2,
                                                   cy2,
                                                   dx2,
                                                   dy2,
                                                   n_iterations);
        }
    } else if (algorithm == RenderAlgorithmEnum::GpuHDRx32) {
        if constexpr (EnableGpuHDRx32 && std::is_same_v<T, HDRFloat<double>>) {
            HDRFloat<CudaDblflt<dblflt>> cx2{cx};
            HDRFloat<CudaDblflt<dblflt>> cy2{cy};
            HDRFloat<CudaDblflt<dblflt>> dx2{dx};
            HDRFloat<CudaDblflt<dblflt>> dy2{dy};

            switch (iteration_precision) {
                case 1:
                    mandel_hdr_float<IterType, 1>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 4:
                    mandel_hdr_float<IterType, 4>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 8:
                    mandel_hdr_float<IterType, 8>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                case 16:
                    mandel_hdr_float<IterType, 16>
                        <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                           OutputColorMatrix,
                                                           m_Width,
                                                           m_Height,
                                                           cx2,
                                                           cy2,
                                                           dx2,
                                                           dy2,
                                                           n_iterations);
                    break;
                default:
                    break;
            }
        }
    }

    return cudaSuccess;
}

//////////////////////////////////////////////////
template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      double cx,
                                      double cy,
                                      double dx,
                                      double dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      float cx,
                                      float cy,
                                      float dx,
                                      float dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattDbldbl cx,
                                      MattDbldbl cy,
                                      MattDbldbl dx,
                                      MattDbldbl dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattQDbldbl cx,
                                      MattQDbldbl cy,
                                      MattQDbldbl dx,
                                      MattQDbldbl dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattDblflt cx,
                                      MattDblflt cy,
                                      MattDblflt dx,
                                      MattDblflt dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattQFltflt cx,
                                      MattQFltflt cy,
                                      MattQFltflt dx,
                                      MattQFltflt dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      CudaDblflt<MattDblflt> cx,
                                      CudaDblflt<MattDblflt> cy,
                                      CudaDblflt<MattDblflt> dx,
                                      CudaDblflt<MattDblflt> dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      HDRFloat<double> cx,
                                      HDRFloat<double> cy,
                                      HDRFloat<double> dx,
                                      HDRFloat<double> dy,
                                      uint32_t n_iterations,
                                      int iteration_precision);
//////////////////////////////////////////////////
template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      double cx,
                                      double cy,
                                      double dx,
                                      double dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      float cx,
                                      float cy,
                                      float dx,
                                      float dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattDbldbl cx,
                                      MattDbldbl cy,
                                      MattDbldbl dx,
                                      MattDbldbl dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattQDbldbl cx,
                                      MattQDbldbl cy,
                                      MattQDbldbl dx,
                                      MattQDbldbl dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattDblflt cx,
                                      MattDblflt cy,
                                      MattDblflt dx,
                                      MattDblflt dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      MattQFltflt cx,
                                      MattQFltflt cy,
                                      MattQFltflt dx,
                                      MattQFltflt dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      CudaDblflt<MattDblflt> cx,
                                      CudaDblflt<MattDblflt> cy,
                                      CudaDblflt<MattDblflt> dx,
                                      CudaDblflt<MattDblflt> dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);

template uint32_t GPURenderer::Render(RenderAlgorithm algorithm,
                                      HDRFloat<double> cx,
                                      HDRFloat<double> cy,
                                      HDRFloat<double> dx,
                                      HDRFloat<double> dy,
                                      uint64_t n_iterations,
                                      int iteration_precision);
/////////////////////////////////////////////////////////

template <typename IterType, class T, class SubType, LAv2Mode Mode, PerturbExtras PExtras>
uint32_t
GPURenderer::RenderPerturbLAv2(
    RenderAlgorithm algorithm, T cx, T cy, T dx, T dy, T centerX, T centerY, IterType iterations)
{
    uint32_t result = cudaSuccess;

    if (!MemoryInitialized()) {
        return cudaSuccess;
    }

    dim3 grid(w_block, h_block, 1);
    dim3 block(NB_THREADS_W, NB_THREADS_H, 1);

    auto *laReferenceCuda = m_PerturbResults.GetLaReference1<IterType, T, SubType>();
    if constexpr (Mode != LAv2Mode::PO) {
        if (!laReferenceCuda)
            return FractalSharkError::Error7;
    }

    GPU_LAReference<IterType, T, SubType> localTable{
        laReferenceCuda != nullptr ? *laReferenceCuda : GPU_LAReference<IterType, T, SubType>{}};

    // Keep storage dispatch outside the pixel loop. The readers
    // share the LA traversal and perturbation arithmetic unchanged.
    if constexpr (PExtras == PerturbExtras::Disable) {
        if (const auto *upload = m_PerturbResults.GetLossless()) {
            upload->Dispatch<IterType, T>([&](const auto &reader) {
                mandel_1xHDR_float_perturb_lav2<IterType, T, SubType, Mode>
                    <<<grid, block, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                          OutputColorMatrix,
                                                          reader,
                                                          localTable,
                                                          m_Width,
                                                          m_Height,
                                                          m_Antialiasing,
                                                          cx,
                                                          cy,
                                                          dx,
                                                          dy,
                                                          centerX,
                                                          centerY,
                                                          iterations);
            });
            return cudaGetLastError();
        }
    }
    auto *cudaResults = m_PerturbResults.GetPtr1<IterType, T, PExtras>();
    if (!cudaResults)
        return FractalSharkError::Error6;

    if ((algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2PO) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedLAv2LAO) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2PO) ||
        (algorithm == RenderAlgorithmEnum::Gpu1x32PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpu1x32PerturbedLAv2 && std::is_same_v<float, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, float, float, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(static_cast<IterType *>(OutputIterMatrix),
                                                      OutputColorMatrix,
                                                      *cudaResults,
                                                      localTable,
                                                      m_Width,
                                                      m_Height,
                                                      m_Antialiasing,
                                                      cx,
                                                      cy,
                                                      dx,
                                                      dy,
                                                      centerX,
                                                      centerY,
                                                      iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedLAv2LAO) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::Gpu2x32PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpu2x32PerturbedLAv2 && std::is_same_v<CudaDblflt<MattDblflt>, T>) {

            CudaDblflt<dblflt> cx2{cx};
            CudaDblflt<dblflt> cy2{cy};
            CudaDblflt<dblflt> dx2{dx};
            CudaDblflt<dblflt> dy2{dy};

            CudaDblflt<dblflt> centerX2{centerX};
            CudaDblflt<dblflt> centerY2{centerY};

            mandel_1xHDR_float_perturb_lav2<IterType, CudaDblflt<dblflt>, CudaDblflt<dblflt>, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx2,
                    cy2,
                    dx2,
                    dy2,
                    centerX2,
                    centerY2,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedLAv2LAO) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpu1x64PerturbedLAv2 && std::is_same_v<double, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, double, double, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedLAv2LAO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpuHDRx32PerturbedLAv2 && std::is_same_v<HDRFloat<float>, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, HDRFloat<float>, float, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedLAv2LAO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpuHDRx64PerturbedLAv2 && std::is_same_v<HDRFloat<double>, T>) {

            mandel_1xHDR_float_perturb_lav2<IterType, HDRFloat<double>, double, Mode>
                <<<grid, block, 0, m_ComputeStream>>>(

                    static_cast<IterType *>(OutputIterMatrix),
                    OutputColorMatrix,
                    *cudaResults,
                    localTable,
                    m_Width,
                    m_Height,
                    m_Antialiasing,
                    cx,
                    cy,
                    dx,
                    dy,
                    centerX,
                    centerY,
                    iterations);
        }
    } else if ((algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedLAv2LAO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2PO) ||
               (algorithm == RenderAlgorithmEnum::GpuHDRx2x32PerturbedRCLAv2LAO)) {

        if constexpr (EnableGpuHDRx2x32PerturbedLAv2 &&
                      std::is_same_v<HDRFloat<CudaDblflt<MattDblflt>>, T>) {

            HDRFloat<CudaDblflt<dblflt>> cx2{cx};
            HDRFloat<CudaDblflt<dblflt>> cy2{cy};
            HDRFloat<CudaDblflt<dblflt>> dx2{dx};
            HDRFloat<CudaDblflt<dblflt>> dy2{dy};

            HDRFloat<CudaDblflt<dblflt>> centerX2{centerX};
            HDRFloat<CudaDblflt<dblflt>> centerY2{centerY};

            mandel_1xHDR_float_perturb_lav2<IterType,
                                            HDRFloat<CudaDblflt<dblflt>>,
                                            CudaDblflt<dblflt>,
                                            Mode><<<grid, block, 0, m_ComputeStream>>>(

                static_cast<IterType *>(OutputIterMatrix),
                OutputColorMatrix,
                *cudaResults,
                localTable,
                m_Width,
                m_Height,
                m_Antialiasing,
                cx2,
                cy2,
                dx2,
                dy2,
                centerX2,
                centerY2,
                iterations);
        }
    }

    return result;
}

////////////////////////////////////////////////////////

#define InitializeRenderPerturbLAv2(IterType, T, SubType, Mode, PExtras)                                \
    template uint32_t GPURenderer::RenderPerturbLAv2<IterType, T, SubType, Mode, PExtras>(              \
        RenderAlgorithm algorithm,                                                                      \
        T cx,                                                                                           \
        T cy,                                                                                           \
        T dx,                                                                                           \
        T dy,                                                                                           \
        T centerX,                                                                                      \
        T centerY,                                                                                      \
        IterType n_iterations);

InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(
    uint32_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    uint32_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    uint32_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint32_t, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, HDRFloat<float>, float, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint32_t, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t, HDRFloat<double>, double, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(
    uint64_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    uint64_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(
    uint64_t, CudaDblflt<MattDblflt>, CudaDblflt<MattDblflt>, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint64_t, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, HDRFloat<float>, float, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint64_t, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t, HDRFloat<double>, double, LAv2Mode::LAO, PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::Disable);
InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::Disable);

InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t, float, float, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t, double, double, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint32_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<float>, float, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint32_t, HDRFloat<double>, double, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint32_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t, float, float, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t, double, double, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint64_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t,
                            CudaDblflt<MattDblflt>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<float>, float, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<float>, float, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<float>, float, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<double>, double, LAv2Mode::Full, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<double>, double, LAv2Mode::PO, PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(
    uint64_t, HDRFloat<double>, double, LAv2Mode::LAO, PerturbExtras::SimpleCompression);

InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::Full,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::PO,
                            PerturbExtras::SimpleCompression);
InitializeRenderPerturbLAv2(uint64_t,
                            HDRFloat<CudaDblflt<MattDblflt>>,
                            CudaDblflt<MattDblflt>,
                            LAv2Mode::LAO,
                            PerturbExtras::SimpleCompression);

template <typename IterType, class T>
uint32_t
GPURenderer::RenderPerturbBLA(RenderAlgorithm algorithm,
                              const GPUPerturbResults<IterType, T, PerturbExtras::Disable> *perturb,
                              BLAS<IterType, T> *blas,
                              T cx,
                              T cy,
                              T dx,
                              T dy,
                              T centerX,
                              T centerY,
                              IterType n_iterations,
                              int /*iteration_precision*/)
{
    uint32_t result = cudaSuccess;

    if (!MemoryInitialized()) {
        return cudaSuccess;
    }

    dim3 nb_blocks(w_block, h_block, 1);
    dim3 threads_per_block(NB_THREADS_W, NB_THREADS_H, 1);

    if (algorithm == RenderAlgorithmEnum::GpuHDRx32PerturbedBLA) {
        if constexpr (EnableGpuHDRx32PerturbedBLA && std::is_same_v<T, HDRFloat<float>>) {
            GPUPerturbSingleResults<IterType, HDRFloat<float>, PerturbExtras::Disable> cudaResults(
                perturb->GetCompressedSize(),
                perturb->GetUncompressedSize(),
                perturb->GetPeriodMaybeZero(),
                perturb->GetOrbitXLow(),
                perturb->GetOrbitYLow(),
                perturb->GetFullOrbit(),
                m_ComputeStream);

            result = cudaResults.CheckValid();
            if (result != 0) {
                return result;
            }

            auto Run = [&]<int32_t LM2>() -> uint32_t {
                GPU_BLAS<IterType, HDRFloat<float>, BLA<HDRFloat<float>>, LM2> gpu_blas(blas->m_B,
                                                                                        m_ComputeStream);
                result = gpu_blas.CheckValid();
                if (result != 0) {
                    return result;
                }

                mandel_1xHDR_float_perturb_bla<IterType, HDRFloat<float>, LM2>
                    <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                       OutputColorMatrix,
                                                       cudaResults,
                                                       gpu_blas,
                                                       m_Width,
                                                       m_Height,
                                                       cx,
                                                       cy,
                                                       dx,
                                                       dy,
                                                       centerX,
                                                       centerY,
                                                       n_iterations);
                return result;
            };

            LargeSwitch
        }
    } else if (algorithm == RenderAlgorithmEnum::GpuHDRx64PerturbedBLA) {
        if constexpr (EnableGpuHDRx64PerturbedBLA && std::is_same_v<T, HDRFloat<double>>) {
            GPUPerturbSingleResults<IterType, HDRFloat<double>, PerturbExtras::Disable> cudaResults(
                perturb->GetCompressedSize(),
                perturb->GetUncompressedSize(),
                perturb->GetPeriodMaybeZero(),
                perturb->GetOrbitXLow(),
                perturb->GetOrbitYLow(),
                perturb->GetFullOrbit(),
                m_ComputeStream);

            result = cudaResults.CheckValid();
            if (result != 0) {
                return result;
            }

            auto Run = [&]<int32_t LM2>() -> uint32_t {
                GPU_BLAS<IterType, HDRFloat<double>, BLA<HDRFloat<double>>, LM2> gpu_blas(
                    blas->m_B, m_ComputeStream);
                result = gpu_blas.CheckValid();
                if (result != 0) {
                    return result;
                }

                mandel_1xHDR_float_perturb_bla<IterType, HDRFloat<double>, LM2>
                    <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                       OutputColorMatrix,
                                                       cudaResults,
                                                       gpu_blas,
                                                       m_Width,
                                                       m_Height,
                                                       cx,
                                                       cy,
                                                       dx,
                                                       dy,
                                                       centerX,
                                                       centerY,
                                                       n_iterations);
                return result;
            };

            LargeSwitch
        }
    } else if (algorithm == RenderAlgorithmEnum::Gpu1x64PerturbedBLA) {
        if constexpr (EnableGpu1x64PerturbedBLA && std::is_same_v<T, double>) {
            GPUPerturbSingleResults<IterType, double, PerturbExtras::Disable> cudaResults(
                perturb->GetCompressedSize(),
                perturb->GetUncompressedSize(),
                perturb->GetPeriodMaybeZero(),
                perturb->GetOrbitXLow(),
                perturb->GetOrbitYLow(),
                perturb->GetFullOrbit(),
                m_ComputeStream);

            result = cudaResults.CheckValid();
            if (result != 0) {
                return result;
            }

            auto Run = [&]<int32_t LM2>() -> uint32_t {
                GPU_BLAS<IterType, double, BLA<double>, LM2> gpu_blas(blas->m_B, m_ComputeStream);
                result = gpu_blas.CheckValid();
                if (result != 0) {
                    return result;
                }

                // doubleOnly
                mandel_1x_double_perturb_bla<IterType, LM2>
                    <<<DEFAULT_KERNEL_LAUNCH_PARAMS>>>(static_cast<IterType *>(OutputIterMatrix),
                                                       OutputColorMatrix,
                                                       cudaResults,
                                                       gpu_blas,
                                                       m_Width,
                                                       m_Height,
                                                       cx,
                                                       cy,
                                                       dx,
                                                       dy,
                                                       centerX,
                                                       centerY,
                                                       n_iterations);
                return result;
            };

            LargeSwitch
        }
    }

    return result;
}

//////////////////////////////////////////////////////////
template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint32_t, HDRFloat<float>, PerturbExtras::Disable> *perturb,
    BLAS<uint32_t, HDRFloat<float>> *blas,
    HDRFloat<float> cx,
    HDRFloat<float> cy,
    HDRFloat<float> dx,
    HDRFloat<float> dy,
    HDRFloat<float> centerX,
    HDRFloat<float> centerY,
    uint32_t n_iterations,
    int /*iteration_precision*/);

template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint32_t, HDRFloat<double>, PerturbExtras::Disable> *perturb,
    BLAS<uint32_t, HDRFloat<double>> *blas,
    HDRFloat<double> cx,
    HDRFloat<double> cy,
    HDRFloat<double> dx,
    HDRFloat<double> dy,
    HDRFloat<double> centerX,
    HDRFloat<double> centerY,
    uint32_t n_iterations,
    int /*iteration_precision*/);

template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint32_t, double, PerturbExtras::Disable> *perturb,
    BLAS<uint32_t, double> *blas,
    double cx,
    double cy,
    double dx,
    double dy,
    double centerX,
    double centerY,
    uint32_t n_iterations,
    int /*iteration_precision*/);
//////////////////////////////////////////////////////////
template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint64_t, HDRFloat<float>, PerturbExtras::Disable> *perturb,
    BLAS<uint64_t, HDRFloat<float>> *blas,
    HDRFloat<float> cx,
    HDRFloat<float> cy,
    HDRFloat<float> dx,
    HDRFloat<float> dy,
    HDRFloat<float> centerX,
    HDRFloat<float> centerY,
    uint64_t n_iterations,
    int /*iteration_precision*/);

template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint64_t, HDRFloat<double>, PerturbExtras::Disable> *perturb,
    BLAS<uint64_t, HDRFloat<double>> *blas,
    HDRFloat<double> cx,
    HDRFloat<double> cy,
    HDRFloat<double> dx,
    HDRFloat<double> dy,
    HDRFloat<double> centerX,
    HDRFloat<double> centerY,
    uint64_t n_iterations,
    int /*iteration_precision*/);

template uint32_t GPURenderer::RenderPerturbBLA(
    RenderAlgorithm algorithm,
    const GPUPerturbResults<uint64_t, double, PerturbExtras::Disable> *perturb,
    BLAS<uint64_t, double> *blas,
    double cx,
    double cy,
    double dx,
    double dy,
    double centerX,
    double centerY,
    uint64_t n_iterations,
    int /*iteration_precision*/);
//////////////////////////////////////////////////////////

template <typename IterType>
__host__ uint32_t
GPURenderer::RunAntialiasing(IterType numIterations,
                             cudaStream_t stream,
                             FractalShark::ColoringMode coloringMode)
{
    const auto launchResult = LaunchColoring(static_cast<const IterType *>(OutputIterMatrix),
                                             static_cast<size_t>(w_block) * NB_THREADS_W,
                                             OutputColorMatrix.aa_colors,
                                             Pals.local_pal,
                                             Pals.local_palIters,
                                             Pals.palette_aux_depth,
                                             Pals.Mapping,
                                             Pals.m_MaxPossibleIterations,
                                             m_ColorWidth,
                                             m_ColorHeight,
                                             m_Antialiasing,
                                             numIterations,
                                             coloringMode,
                                             stream);
    if (launchResult != cudaSuccess) {
        return launchResult;
    }
    const dim3 aaThreadsPerBlock(NB_THREADS_W_AA, NB_THREADS_H_AA, 1);
    // Reset before launching any reduction block; block-local barriers cannot order this globally.
    auto resetResult = cudaMemsetAsync(OutputReductionResults, 0, sizeof(ReductionResults), stream);
    if (resetResult != cudaSuccess) {
        return resetResult;
    }
    resetResult = cudaMemsetAsync(&OutputReductionResults->Min, 0xff, sizeof(uint64_t), stream);
    if (resetResult != cudaSuccess) {
        return resetResult;
    }
    dim3 maxBlocks(16, 16, 1);
    max_kernel<IterType><<<maxBlocks, aaThreadsPerBlock, 0, stream>>>(
        static_cast<IterType *>(OutputIterMatrix), m_Width, m_Height, OutputReductionResults);
    return cudaGetLastError();
}

template <typename IterType>
uint32_t
GPURenderer::ExtractItersAndColors(IterType *iter_buffer,
                                   Color16 *color_buffer,
                                   ReductionResults *reduction_results,
                                   cudaStream_t stream)
{

    cudaError_t result = cudaSuccess;

    if (iter_buffer) {
        result = cudaMemcpyAsync(iter_buffer,
                                 static_cast<IterType *>(OutputIterMatrix),
                                 sizeof(IterType) * N_cu,
                                 cudaMemcpyDefault,
                                 stream);
        if (result != cudaSuccess) {
            return result;
        }
    }

    if (color_buffer) {
        result = cudaMemcpyAsync(color_buffer,
                                 OutputColorMatrix.aa_colors,
                                 sizeof(Color16) * N_color_cu,
                                 cudaMemcpyDefault,
                                 stream);
        if (result != cudaSuccess) {
            return result;
        }
    }

    if (reduction_results != nullptr) {
        result = cudaMemcpyAsync(reduction_results,
                                 OutputReductionResults,
                                 sizeof(ReductionResults),
                                 cudaMemcpyDefault,
                                 stream);
        if (result != cudaSuccess) {
            return result;
        }
    }

    return cudaSuccess;
}

template uint32_t GPURenderer::ExtractItersAndColors<uint32_t>(uint32_t *iter_buffer,
                                                               Color16 *color_buffer,
                                                               ReductionResults *reduction_results,
                                                               cudaStream_t stream);
template uint32_t GPURenderer::ExtractItersAndColors<uint64_t>(uint64_t *iter_buffer,
                                                               Color16 *color_buffer,
                                                               ReductionResults *reduction_results,
                                                               cudaStream_t stream);

const char *
GPURenderer::ConvertErrorToString(uint32_t err)
{
    auto typeNotExposedOutSideHere = static_cast<cudaError_t>(err);
    return cudaGetErrorString(typeNotExposedOutSideHere);
}

} // namespace FractalShark
