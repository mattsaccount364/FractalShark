#pragma once

#include "ConsoleLog.h"
#include "DirectConvolutionSession.h"
#include "Exceptions.h"
#include "FeatureFinderObservations.h"
#include "FeatureFinderProgress.h"
#include "HpSharkFloat.h"
#include "KernelInvokeFeatureFinder.h"
#include "KernelInvokeInternal.h"
#include "KernelInvokeNttSetup.h"
#include "LaunchParams.h"
#include "Logging.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <sstream>
#include <type_traits>

namespace HpShark {

// The diagnostic path observes existing synchronous host boundaries. In particular,
// measuring a chunk must never force an additional synchronization or operand readback.
class FeatureFinderObservationTimer {
    std::chrono::steady_clock::time_point m_Last{};

public:
    explicit FeatureFinderObservationTimer(const FeatureFinderPassMeasurements *measurements)
    {
        if (measurements)
            m_Last = std::chrono::steady_clock::now();
    }

    uint64_t
    LapNs()
    {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed = now - m_Last;
        m_Last = now;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    }
};

namespace NTT {
template <class SharkFloatParams>
GpuFeatureFinderSession<SharkFloatParams>::GpuFeatureFinderSession(
    const LaunchParams &launchParams,
    const HpSharkFloat<SharkFloatParams> &xNum,
    const HpSharkFloat<SharkFloatParams> &yNum,
    ReferencePreparedTables<SharkFloatParams> &preparedTables)
    : m_Launch{launchParams}
{
    auto combo = std::make_unique<HpSharkFeatureFinderResults<SharkFloatParams>>();
    combo->CReal = xNum;
    combo->CImag = yNum;
    combo->Workspace = preparedTables.GetDeviceDescriptor();
    combo->One.template FromHDRFloat<typename SharkFloatParams::SubType>(
        FractalShark::HDRFloat<typename SharkFloatParams::SubType>{
            typename SharkFloatParams::SubType(1.0)});

    // Allocate the globally shared debug/checksum scratch used by the Newton kernel.
    constexpr size_t BytesToAllocate = HpShark::AdditionalUInt64Global * sizeof(uint64_t);
    auto debugStorage = HpShark::RefOrbitArithmetic::AllocateDevice<uint64_t>(
        BytesToAllocate, "cudaMalloc(Newton debug storage)");
    combo->DeviceDebugStorage = debugStorage.get();
    constexpr int InitialByte = HpShark::TestInitCudaMemory ? 0xCD : 0;
    HpShark::RefOrbitArithmetic::CheckCuda(cudaMemset(debugStorage.get(), InitialByte, BytesToAllocate),
                                           "cudaMemset(Newton debug storage)");

    // Host only
    combo->KernelArgs[0] = (void *)&combo->DeviceResults;
    combo->KernelArgs[1] = (void *)&combo->DeviceDebugStorage;
    static_assert(sizeof(cudaStream_t) == sizeof(combo->Stream),
                  "cudaStream_t size mismatch with combo->Stream");

    const auto destroyStream = [](cudaStream_t stream) { cudaStreamDestroy(stream); };
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(destroyStream)> ownedStream(
        nullptr, destroyStream);
    if constexpr (HpShark::CustomStream) {
        cudaStream_t stream = nullptr;
        HpShark::RefOrbitArithmetic::CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate(Newton)");
        ownedStream.reset(stream);
    }
    combo->Stream = reinterpret_cast<uintptr_t>(ownedStream.get());

    auto deviceResults =
        HpShark::RefOrbitArithmetic::AllocateDevice<HpSharkFeatureFinderResults<SharkFloatParams>>(
            sizeof(*combo), "cudaMalloc(Newton results)");
    combo->DeviceResults = deviceResults.get();
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(deviceResults.get(), combo.get(), sizeof(*combo), cudaMemcpyHostToDevice),
        "cudaMemcpy(initial Newton results H2D)");

    if constexpr (HpShark::CustomStream) {
        cudaDeviceProp prop{};
        int deviceId = 0;
        HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(Newton)");
        HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDeviceProperties(&prop, deviceId),
                                               "cudaGetDeviceProperties(Newton)");
        // Set L2 persisting cache to cover our actual working set, not the full L2.
        const size_t workingSetBytes =
            sizeof(HpSharkFeatureFinderResults<SharkFloatParams>) + BytesToAllocate;
        const size_t persistingSize =
            (workingSetBytes < static_cast<size_t>(prop.persistingL2CacheMaxSize))
                ? workingSetBytes
                : static_cast<size_t>(prop.persistingL2CacheMaxSize);
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingSize);

        auto setAccess = [&](void *ptr, size_t numBytes) {
            cudaStreamAttrValue streamAttribute; // Stream level attributes data structure
            streamAttribute.accessPolicyWindow.base_ptr =
                reinterpret_cast<void *>(ptr); // Global Memory data pointer
            streamAttribute.accessPolicyWindow.num_bytes =
                numBytes; // Number of bytes for persisting accesses.
            // (Must be less than cudaDeviceProp::accessPolicyMaxWindowSize)
            streamAttribute.accessPolicyWindow.hitRatio =
                1.0; // Hint for L2 cache hit ratio for persisting accesses in the numBytes region
            streamAttribute.accessPolicyWindow.hitProp =
                cudaAccessPropertyPersisting; // Type of access property on cache hit
            streamAttribute.accessPolicyWindow.missProp =
                cudaAccessPropertyStreaming; // Type of access property on cache miss.

            // Set the attributes to a CUDA stream of type cudaStream_t
            cudaError_t err = cudaStreamSetAttribute(
                ownedStream.get(), cudaStreamAttributeAccessPolicyWindow, &streamAttribute);
            if (err != cudaSuccess) {
                std::ostringstream oss;
                oss << "cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow) failed: "
                    << cudaGetErrorString(err) << " (code " << static_cast<int>(err) << ")";
                throw FractalShark::FractalSharkSeriousException(oss.str());
            }
        };

        setAccess(combo->DeviceResults, sizeof(HpSharkFeatureFinderResults<SharkFloatParams>));
        setAccess(combo->DeviceDebugStorage, BytesToAllocate);
    }

    // The session owns these resources only after the initial copy and stream setup succeed.
    ownedStream.release();
    deviceResults.release();
    debugStorage.release();
    m_Results = std::move(combo);
}

template <class P> GpuFeatureFinderSession<P>::~GpuFeatureFinderSession()
{
    cudaFree(m_Results->DeviceResults);
    cudaFree(m_Results->DeviceDebugStorage);
    if constexpr (CustomStream)
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(m_Results->Stream));
}

template <class P>
bool
GpuFeatureFinderSession<P>::Advance(uint64_t count)
{
    auto &state = *m_Results;
    auto *device = state.DeviceResults;
    auto *measurements = m_Launch.Measurements;
    FeatureFinderObservationTimer timer{measurements};
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&device->MaxRuntimeIters, &count, sizeof(count), cudaMemcpyHostToDevice),
        "cudaMemcpy(Newton iteration limit)");
    if (measurements)
        measurements->ProgressNs += timer.LapNs();
    ComputeHpSharkFeatureFinderGpuLoop<P>(
        m_Launch, *reinterpret_cast<cudaStream_t *>(&state.Stream), state.KernelArgs);
    if (measurements) {
        measurements->LaunchNs += timer.LapNs();
        ++measurements->Chunks;
    }
    // Unobserved chunks keep all large operands resident. Never advance past
    // an unsupported plan, including a failure partway through a chunk.
    HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(&state.OutputIterCount,
                                                      &device->OutputIterCount,
                                                      sizeof(state.OutputIterCount),
                                                      cudaMemcpyDeviceToHost),
                                           "cudaMemcpy(Newton progress)");
    if (measurements)
        measurements->ProgressNs += timer.LapNs();
    if (state.OutputIterCount == count) {
        FractalShark::Log::GpuProgress();
        return true;
    }

    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&state.Status, &device->Status, sizeof(state.Status), cudaMemcpyDeviceToHost),
        "cudaMemcpy(Newton plan failure)");
    const char *reason = "unexpected progress";
    switch (state.Status) {
        case FeatureFinderPlanStatus::Coefficients:
            reason = "coefficient capacity";
            break;
        case FeatureFinderPlanStatus::MissingPlan:
            reason = "missing prepared transform";
            break;
        case FeatureFinderPlanStatus::Limbs:
            reason = "output limb capacity";
            break;
        case FeatureFinderPlanStatus::CarryTokens:
            reason = "carry token capacity";
            break;
        case FeatureFinderPlanStatus::Ready:
            break;
    }
    FractalShark::Log::LogLine(__FILE__, __LINE__)
        << "Newton chunk rejected (" << reason << "), completed " << state.OutputIterCount << " of "
        << count;
    return false;
}

template <class P>
void
GpuFeatureFinderSession<P>::Publish()
{
    auto &state = *m_Results;
    // The endpoint, its two derivatives and progress form one coherent snapshot.
    const size_t bytes =
        reinterpret_cast<uintptr_t>(&state.Workspace) - reinterpret_cast<uintptr_t>(&state.ZReal);
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&state.ZReal, &state.DeviceResults->ZReal, bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(Newton endpoint)");
}

template <class P>
void
GpuFeatureFinderSession<P>::InvokeChunk(uint64_t count)
{
    if (!Advance(count))
        throw FractalShark::FractalSharkSeriousException("Incomplete Newton diagnostic chunk");
    Publish();
}

} // namespace NTT

// Both arithmetic engines use the same positive-resume, progress,
// cancellation and publication protocol. At iteration zero the session's
// zero endpoint remains authoritative even if the caller has stale outputs.
template <class SharkFloatParams, class Session>
uint64_t
RunFeatureFinderSession(Session &session,
                        FeatureFinderObservationTimer &sessionTimer,
                        FeatureFinderPassMeasurements *measurements,
                        uint64_t period,
                        mpf_t outZReal,
                        mpf_t outZImag,
                        mpf_t outDzdcReal,
                        mpf_t outDzdcImag,
                        FractalShark::HDRFloat<double> &outD2Real,
                        FractalShark::HDRFloat<double> &outD2Imag,
                        uint64_t startIter,
                        bool (*shouldAbort)(),
                        void (*onProgress)(uint64_t, void *),
                        void *progressContext)
{
    auto &combo = session.GetResults();
    // A new session already uploaded the zero endpoint. Only a genuine
    // checkpoint replaces it, without a second full upload on fresh passes.
    if (startIter > 0) {
        combo.ZReal.MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&outZReal[0]),
                               InjectNoiseInLowOrder::Disable);
        combo.ZImag.MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&outZImag[0]),
                               InjectNoiseInLowOrder::Disable);
        combo.DzdcReal.MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&outDzdcReal[0]),
                                  InjectNoiseInLowOrder::Disable);
        combo.DzdcImag.MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&outDzdcImag[0]),
                                  InjectNoiseInLowOrder::Disable);
        combo.D2Real = typename SharkFloatParams::Float{outD2Real};
        combo.D2Imag = typename SharkFloatParams::Float{outD2Imag};
        cudaError_t cudaErr =
            cudaMemcpy(combo.DeviceResults, &combo, sizeof(combo), cudaMemcpyHostToDevice);
        if (cudaErr != cudaSuccess) {
            std::ostringstream oss;
            oss << "cudaMemcpy(Newton initial state H2D) failed: " << cudaGetErrorString(cudaErr)
                << " (code " << static_cast<int>(cudaErr) << ")";
            throw FractalShark::FractalSharkSeriousException(oss.str());
        }
    }
    if (measurements)
        measurements->SessionNs += sessionTimer.LapNs();
    constexpr uint64_t ChunkSize = HpSharkFeatureFinderResults<SharkFloatParams>::ChunkIterations;
    uint64_t done = startIter;
    uint64_t chunks = 0;
    uint64_t lastPublished = startIter;
    const auto publish = [&] {
        FeatureFinderObservationTimer timer{measurements};
        session.Publish();
        combo.ZReal.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outZReal[0]));
        combo.ZImag.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outZImag[0]));
        combo.DzdcReal.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outDzdcReal[0]));
        combo.DzdcImag.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outDzdcImag[0]));
        outD2Real = FractalShark::HDRFloat<double>(combo.D2Real);
        outD2Imag = FractalShark::HDRFloat<double>(combo.D2Imag);
        if (measurements)
            measurements->PublicationNs += timer.LapNs();
    };
    while (done < period) {
        const uint64_t chunk = std::min(ChunkSize, period - done);
        // Return the last coherent checkpoint, never a count paired with stale coordinates.
        if (!session.Advance(chunk)) {
            FractalShark::Log::LogLine(__FILE__, __LINE__)
                << "Newton plan failed at iteration " << done + combo.OutputIterCount << " of "
                << period;
            return lastPublished;
        }
        done += chunk;
        ++chunks;

        const bool observe =
            onProgress && done < period && FeatureFinderCheckpointDue<ChunkSize>(chunks);
        const bool published = observe || done == period;
        if (published) {
            publish();
            lastPublished = done;
        }
        if (observe)
            onProgress(done, progressContext);
        if (shouldAbort && shouldAbort()) {
            if (!published)
                publish();
            break;
        }
    }
    return done;
}

template <class SharkFloatParams>
uint64_t
EvaluateCriticalOrbitAndDerivs_GPU(
    const mpf_t cReal,
    const mpf_t cImag,
    uint64_t period,
    mpf_t outZReal,
    mpf_t outZImag,
    mpf_t outDzdcReal,
    mpf_t outDzdcImag,
    FractalShark::HDRFloat<double> &outD2Real,
    FractalShark::HDRFloat<double> &outD2Imag,
    const HpShark::LaunchParams &externalLaunchParams,
    HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *preparedTables,
    uint64_t startIter,
    bool (*shouldAbort)(),
    void (*onProgress)(uint64_t, void *),
    void *progressContext)
{
    if (startIter > period)
        return startIter;

    auto *measurements = externalLaunchParams.Measurements;
    FeatureFinderObservationTimer sessionTimer{measurements};
    auto hpCR = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpCI = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    hpCR->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&cReal[0]), InjectNoiseInLowOrder::Disable);
    hpCI->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&cImag[0]), InjectNoiseInLowOrder::Disable);

    std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> ownedPreparedTables;
    if (preparedTables == nullptr) {
        ownedPreparedTables = HpShark::NTT::PrepareHpSharkReferenceTables<SharkFloatParams>(
            externalLaunchParams, *hpCR, *hpCI, SharkFloatParams::GlobalNumUint32);
        preparedTables = ownedPreparedTables.get();
    }
    HpShark::NTT::GpuFeatureFinderSession<SharkFloatParams> session(
        externalLaunchParams, *hpCR, *hpCI, *preparedTables);
    return RunFeatureFinderSession<SharkFloatParams>(session,
                                                     sessionTimer,
                                                     measurements,
                                                     period,
                                                     outZReal,
                                                     outZImag,
                                                     outDzdcReal,
                                                     outDzdcImag,
                                                     outD2Real,
                                                     outD2Imag,
                                                     startIter,
                                                     shouldAbort,
                                                     onProgress,
                                                     progressContext);
}

template <class SharkFloatParams>
uint64_t
EvaluateCriticalOrbitAndDerivs_GPU(const mpf_t cReal,
                                   const mpf_t cImag,
                                   uint64_t period,
                                   mpf_t outZReal,
                                   mpf_t outZImag,
                                   mpf_t outDzdcReal,
                                   mpf_t outDzdcImag,
                                   FractalShark::HDRFloat<double> &outD2Real,
                                   FractalShark::HDRFloat<double> &outD2Imag,
                                   const HpShark::LaunchParams &externalLaunchParams,
                                   uint32_t actualPrecisionLimbs,
                                   uint64_t startIter,
                                   bool (*shouldAbort)(),
                                   void (*onProgress)(uint64_t, void *),
                                   void *progressContext)
{
    if (startIter > period)
        return startIter;

    auto *measurements = externalLaunchParams.Measurements;
    FeatureFinderObservationTimer tableTimer{measurements};
    // A cached transform only removes setup at this exact width on
    // this device. A different precision pass gets a fresh quote.
    struct Owned final : RefinementWorkspace::Tables {
        int Device{};
        uint32_t Limbs{};
        int32_t Blocks{};
        int32_t Threads{};
        std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> Prepared;
    };
    auto *owner = externalLaunchParams.Refinement;
    auto *entry = owner ? dynamic_cast<Owned *>(owner->Prepared.get()) : nullptr;
    int device = 0;
    if (owner)
        HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDevice(&device), "cudaGetDevice(Newton)");
    const bool reusable = entry && entry->Device == device && entry->Limbs == actualPrecisionLimbs &&
                          entry->Blocks == externalLaunchParams.NumBlocks &&
                          entry->Threads == externalLaunchParams.ThreadsPerBlock;
    if constexpr (SharkFloatParams::GlobalNumUint32 <= DirectConvolution::MaxActive) {
        const auto plan = DirectConvolution::Session<SharkFloatParams>::Select(
            actualPrecisionLimbs,
            period - startIter,
            reusable ? OrbitTables::Reuse : OrbitTables::Fresh,
            externalLaunchParams.Arithmetic);
        if (plan.Blocks) {
            if (measurements) {
                measurements->Arithmetic = OrbitProduct::Complete;
                measurements->TablesNs += tableTimer.LapNs();
            }
            FeatureFinderObservationTimer sessionTimer{measurements};
            auto real = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            auto imag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            real->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(cReal), InjectNoiseInLowOrder::Disable);
            imag->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(cImag), InjectNoiseInLowOrder::Disable);
            DirectConvolution::Session<SharkFloatParams> session(
                externalLaunchParams, typename SharkFloatParams::Float{}, *real, *imag, plan);
            return RunFeatureFinderSession<SharkFloatParams>(session,
                                                             sessionTimer,
                                                             measurements,
                                                             period,
                                                             outZReal,
                                                             outZImag,
                                                             outDzdcReal,
                                                             outDzdcImag,
                                                             outD2Real,
                                                             outD2Imag,
                                                             startIter,
                                                             shouldAbort,
                                                             onProgress,
                                                             progressContext);
        }
    } else if (externalLaunchParams.Arithmetic == OrbitProduct::Complete) {
        throw FractalShark::FractalSharkSeriousException("GPU Direct Newton pass exceeds 4096 limbs.");
    }
    std::unique_ptr<HpShark::NTT::ReferencePreparedTables<SharkFloatParams>> fresh;
    HpShark::NTT::ReferencePreparedTables<SharkFloatParams> *prepared = nullptr;
    if (!externalLaunchParams.Refinement) {
        fresh = HpShark::NTT::PrepareHpSharkReferenceTables<SharkFloatParams>(
            externalLaunchParams, cReal, cImag, actualPrecisionLimbs);
        prepared = fresh.get();
    } else {
        // This overload always prepares the full supported stage range. The
        // coordinate is loaded by a fresh session even when the tables survive.
        if (!reusable) {
            owner->Prepared.reset();
            auto next = std::make_unique<Owned>();
            next->Device = device;
            next->Limbs = actualPrecisionLimbs;
            next->Blocks = externalLaunchParams.NumBlocks;
            next->Threads = externalLaunchParams.ThreadsPerBlock;
            next->Prepared = HpShark::NTT::PrepareHpSharkReferenceTables<SharkFloatParams>(
                externalLaunchParams, cReal, cImag, actualPrecisionLimbs);
            entry = next.get();
            owner->Prepared = std::move(next);
        } else if (measurements) {
            measurements->ReusedTables = true;
        }
        prepared = entry->Prepared.get();
    }
    if (measurements) {
        measurements->Arithmetic = OrbitProduct::Transform;
        measurements->TablesNs += tableTimer.LapNs();
    }
    return EvaluateCriticalOrbitAndDerivs_GPU<SharkFloatParams>(cReal,
                                                                cImag,
                                                                period,
                                                                outZReal,
                                                                outZImag,
                                                                outDzdcReal,
                                                                outDzdcImag,
                                                                outD2Real,
                                                                outD2Imag,
                                                                externalLaunchParams,
                                                                prepared,
                                                                startIter,
                                                                shouldAbort,
                                                                onProgress,
                                                                progressContext);
}

// An observed run has one owner for its device state, table preparation
// and narrow buffer. Keeping the active trajectory live across chunks is
// important at the upper buckets, where the endpoint alone costs megabytes.
template <class P> struct FeatureFinderHierarchicalSession<P>::Storage {
    static constexpr bool SupportsDirect = P::GlobalNumUint32 <= DirectConvolution::MaxActive;
    LaunchParams Launch{0, 0};
    std::unique_ptr<NTT::ReferencePreparedTables<P>> Prepared;
    std::unique_ptr<NTT::GpuFeatureFinderSession<P>> Transform;
    std::unique_ptr<std::conditional_t<SupportsDirect, DirectConvolution::Session<P>, std::nullptr_t>>
        Direct;
    CudaDevicePtr<FeatureFinderObservation> Rows;

    HpSharkFeatureFinderResults<P> &
    State()
    {
        if constexpr (SupportsDirect) {
            if (Direct)
                return Direct->GetResults();
        }
        return Transform->GetResults();
    }

    void
    Advance(uint32_t count, FeatureFinderWindow window)
    {
        if constexpr (SupportsDirect) {
            if (Direct) {
                Direct->AdvanceHierarchicalFeatureFinder(count, window);
                return;
            }
        }
        auto &state = State();
        uint64_t limit = count;
        RefOrbitArithmetic::CheckCuda(
            cudaMemcpy(
                &state.DeviceResults->MaxRuntimeIters, &limit, sizeof(limit), cudaMemcpyHostToDevice),
            "cudaMemcpy(Hierarchical Newton length)");
        void *arguments[]{&state.DeviceResults, &state.DeviceDebugStorage, nullptr, &window};
        auto stream = reinterpret_cast<cudaStream_t>(state.Stream);
        NTT::ComputeHpSharkFeatureFinderGpuLoop<P, FeatureFinderWindow>(Launch, stream, arguments);
    }
};

template <class P>
FeatureFinderHierarchicalSession<P>::FeatureFinderHierarchicalSession(
    const mpf_t cx, const mpf_t cy, uint32_t active, uint64_t remaining, OrbitProduct product)
    : m_Storage(std::make_unique<Storage>())
{
    auto &s = *m_Storage;
    auto x = std::make_unique<HpSharkFloat<P>>();
    auto y = std::make_unique<HpSharkFloat<P>>();
    x->MpfToHpGpu(cx, InjectNoiseInLowOrder::Disable);
    y->MpfToHpGpu(cy, InjectNoiseInLowOrder::Disable);
    s.Rows = RefOrbitArithmetic::AllocateDevice<FeatureFinderObservation>(
        sizeof(FeatureFinderObservation) * HpSharkFeatureFinderResults<P>::ChunkIterations,
        "cudaMalloc(Hierarchical Newton rows)");
    if (product == OrbitProduct::Automatic)
        product = DirectConvolution::Policy::Select(
            ReferenceConsumer::FeatureFinder, active, remaining, OrbitTables::Fresh);
    if constexpr (Storage::SupportsDirect) {
        if (product == OrbitProduct::Complete) {
            const auto plan = DirectConvolution::Session<P>::SelectHierarchicalFeatureFinder(active);
            if (plan.Blocks) {
                s.Direct = std::make_unique<DirectConvolution::Session<P>>(
                    s.Launch, typename P::Float{}, *x, *y, plan);
                return;
            }
        }
    }
    s.Prepared = NTT::PrepareHpSharkReferenceTables<P>(s.Launch, *x, *y, active);
    s.Transform = std::make_unique<NTT::GpuFeatureFinderSession<P>>(s.Launch, *x, *y, *s.Prepared);
}

template <class P> FeatureFinderHierarchicalSession<P>::~FeatureFinderHierarchicalSession() = default;

template <class P>
OrbitProduct
FeatureFinderHierarchicalSession<P>::Product() const
{
    return m_Storage->Transform ? OrbitProduct::Transform : OrbitProduct::Complete;
}

template <class P>
void
FeatureFinderHierarchicalSession<P>::Restore(uint64_t index, FeatureFinderEndpoint point)
{
    auto &state = m_Storage->State();
    // Session creation supplies the zero input. An explicit zero restore
    // also discards an earlier tentative suffix, including its derivatives.
    if (index) {
        state.ZReal.MpfToHpGpu(point.X, InjectNoiseInLowOrder::Disable);
        state.ZImag.MpfToHpGpu(point.Y, InjectNoiseInLowOrder::Disable);
        state.DzdcReal.MpfToHpGpu(point.Dx, InjectNoiseInLowOrder::Disable);
        state.DzdcImag.MpfToHpGpu(point.Dy, InjectNoiseInLowOrder::Disable);
        state.D2Real = typename P::Float{point.Qx};
        state.D2Imag = typename P::Float{point.Qy};
    } else {
        const auto zero = std::make_unique<HpSharkFloat<P>>();
        state.ZReal = state.ZImag = state.DzdcReal = state.DzdcImag = *zero;
        state.D2Real = state.D2Imag = typename P::Float{};
    }
    state.Status = FeatureFinderPlanStatus::Ready;
    state.OutputIterCount = 0;
    const auto bytes =
        reinterpret_cast<uintptr_t>(&state.Workspace) - reinterpret_cast<uintptr_t>(&state.ZReal);
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&state.DeviceResults->ZReal, &state.ZReal, bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(Hierarchical Newton restore)");
}

template <class P>
uint32_t
FeatureFinderHierarchicalSession<P>::Advance(uint32_t count,
                                             uint32_t first,
                                             int32_t returnExponent,
                                             FeatureFinderObservation *host)
{
    if (!count || count > HpSharkFeatureFinderResults<P>::ChunkIterations || !host)
        throw FractalShark::FractalSharkSeriousException(
            "Invalid Hierarchical Newton observation batch");
    auto &s = *m_Storage;
    s.Advance(count, {s.Rows.get(), first, returnExponent});
    auto &state = s.State();
    // Status and count share a short contiguous span with curvature.
    // A failed plan must never appear to be an intentional short batch.
    const auto bytes =
        reinterpret_cast<uintptr_t>(&state.MaxRuntimeIters) - reinterpret_cast<uintptr_t>(&state.Status);
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&state.Status, &state.DeviceResults->Status, bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(Hierarchical Newton progress)");
    if (state.Status != FeatureFinderPlanStatus::Ready || !state.OutputIterCount ||
        state.OutputIterCount > count)
        throw FractalShark::FractalSharkSeriousException(
            "Hierarchical Newton GPU plan failed or made invalid progress");
    const auto written = uint32_t(state.OutputIterCount);
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(
            host, s.Rows.get(), written * sizeof(FeatureFinderObservation), cudaMemcpyDeviceToHost),
        "cudaMemcpy(Hierarchical Newton rows)");
    if (written < count) {
        const auto &last = host[written - 1];
        if (written < first || (last.X.Leading && last.X.Exponent > returnExponent) ||
            (last.Y.Leading && last.Y.Exponent > returnExponent))
            throw FractalShark::FractalSharkSeriousException("Incomplete Hierarchical Newton GPU batch");
    }
    FractalShark::Log::GpuProgress();
    return written;
}

template <class P>
void
FeatureFinderHierarchicalSession<P>::Download(FeatureFinderEndpoint point)
{
    auto &state = m_Storage->State();
    const auto bytes =
        reinterpret_cast<uintptr_t>(&state.Workspace) - reinterpret_cast<uintptr_t>(&state.ZReal);
    RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(&state.ZReal, &state.DeviceResults->ZReal, bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(Hierarchical Newton endpoint)");
    state.ZReal.HpGpuToMpf(point.X);
    state.ZImag.HpGpuToMpf(point.Y);
    state.DzdcReal.HpGpuToMpf(point.Dx);
    state.DzdcImag.HpGpuToMpf(point.Dy);
    point.Qx = FractalShark::HDRFloat<double>{state.D2Real};
    point.Qy = FractalShark::HDRFloat<double>{state.D2Imag};
}

} // namespace HpShark
