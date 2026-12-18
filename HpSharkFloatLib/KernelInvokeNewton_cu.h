#pragma once

#include "ColumnSession.h"
#include "ConsoleLog.h"
#include "Exceptions.h"
#include "HpSharkFloat.h"
#include "KernelInvokeInternal.h"
#include "KernelInvokeNewton.h"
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
class NewtonObservationTimer {
    std::chrono::steady_clock::time_point m_Last{};

public:
    explicit NewtonObservationTimer(const NewtonPassMeasurements *measurements)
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

template <class SharkFloatParams>
GpuNewtonSession<SharkFloatParams>::GpuNewtonSession(
    const LaunchParams &launchParams,
    const HpSharkFloat<SharkFloatParams> &xNum,
    const HpSharkFloat<SharkFloatParams> &yNum,
    ReferencePreparedTables<SharkFloatParams> &preparedTables)
    : m_Launch{launchParams}
{
    auto combo = std::make_unique<HpSharkNewtonResults<SharkFloatParams>>();
    combo->CReal = xNum;
    combo->CImag = yNum;
    combo->Workspace = preparedTables.GetDeviceDescriptor();
    combo->One.template FromHDRFloat<typename SharkFloatParams::SubType>(
        HDRFloat<typename SharkFloatParams::SubType>{typename SharkFloatParams::SubType(1.0)});

    // Allocate the globally shared debug/checksum scratch used by the Newton kernel.
    constexpr size_t BytesToAllocate = HpShark::AdditionalUInt64Global * sizeof(uint64_t);
    auto debugStorage = ReferenceSetupDetail::AllocateDevice<uint64_t>(
        BytesToAllocate, "cudaMalloc(Newton debug storage)");
    combo->DeviceDebugStorage = debugStorage.get();
    constexpr int InitialByte = HpShark::TestInitCudaMemory ? 0xCD : 0;
    ReferenceSetupDetail::CheckCuda(cudaMemset(debugStorage.get(), InitialByte, BytesToAllocate),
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
        ReferenceSetupDetail::CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate(Newton)");
        ownedStream.reset(stream);
    }
    combo->Stream = reinterpret_cast<uintptr_t>(ownedStream.get());

    auto deviceResults = ReferenceSetupDetail::AllocateDevice<HpSharkNewtonResults<SharkFloatParams>>(
        sizeof(*combo), "cudaMalloc(Newton results)");
    combo->DeviceResults = deviceResults.get();
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(deviceResults.get(), combo.get(), sizeof(*combo), cudaMemcpyHostToDevice),
        "cudaMemcpy(initial Newton results H2D)");

    if constexpr (HpShark::CustomStream) {
        cudaDeviceProp prop{};
        int deviceId = 0;
        ReferenceSetupDetail::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(Newton)");
        ReferenceSetupDetail::CheckCuda(cudaGetDeviceProperties(&prop, deviceId),
                                        "cudaGetDeviceProperties(Newton)");
        // Set L2 persisting cache to cover our actual working set, not the full L2.
        const size_t workingSetBytes = sizeof(HpSharkNewtonResults<SharkFloatParams>) + BytesToAllocate;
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
                throw FractalSharkSeriousException(oss.str());
            }
        };

        setAccess(combo->DeviceResults, sizeof(HpSharkNewtonResults<SharkFloatParams>));
        setAccess(combo->DeviceDebugStorage, BytesToAllocate);
    }

    // The session owns these resources only after the initial copy and stream setup succeed.
    ownedStream.release();
    deviceResults.release();
    debugStorage.release();
    m_Results = std::move(combo);
}

template <class P> GpuNewtonSession<P>::~GpuNewtonSession()
{
    cudaFree(m_Results->DeviceResults);
    cudaFree(m_Results->DeviceDebugStorage);
    if constexpr (CustomStream)
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(m_Results->Stream));
}

template <class P>
bool
GpuNewtonSession<P>::Advance(uint64_t count)
{
    auto &state = *m_Results;
    auto *device = state.DeviceResults;
    auto *measurements = m_Launch.Measurements;
    NewtonObservationTimer timer{measurements};
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&device->MaxRuntimeIters, &count, sizeof(count), cudaMemcpyHostToDevice),
        "cudaMemcpy(Newton iteration limit)");
    if (measurements)
        measurements->ProgressNs += timer.LapNs();
    ComputeHpSharkNewtonGpuLoop<P>(
        m_Launch, *reinterpret_cast<cudaStream_t *>(&state.Stream), state.KernelArgs);
    if (measurements) {
        measurements->LaunchNs += timer.LapNs();
        ++measurements->Chunks;
    }
    // Unobserved chunks keep all large operands resident. Never advance past
    // an unsupported plan, including a failure partway through a chunk.
    ReferenceSetupDetail::CheckCuda(cudaMemcpy(&state.OutputIterCount,
                                               &device->OutputIterCount,
                                               sizeof(state.OutputIterCount),
                                               cudaMemcpyDeviceToHost),
                                    "cudaMemcpy(Newton progress)");
    if (measurements)
        measurements->ProgressNs += timer.LapNs();
    if (state.OutputIterCount == count)
        return true;

    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&state.Status, &device->Status, sizeof(state.Status), cudaMemcpyDeviceToHost),
        "cudaMemcpy(Newton plan failure)");
    const char *reason = "unexpected progress";
    switch (state.Status) {
        case NewtonPlanStatus::Coefficients:
            reason = "coefficient capacity";
            break;
        case NewtonPlanStatus::MissingPlan:
            reason = "missing prepared transform";
            break;
        case NewtonPlanStatus::Limbs:
            reason = "output limb capacity";
            break;
        case NewtonPlanStatus::CarryTokens:
            reason = "carry token capacity";
            break;
        case NewtonPlanStatus::Ready:
            break;
    }
    FractalSharkLog::LogLine(__FILE__, __LINE__)
        << "Newton chunk rejected (" << reason << "), completed " << state.OutputIterCount << " of "
        << count;
    return false;
}

template <class P>
void
GpuNewtonSession<P>::Publish()
{
    auto &state = *m_Results;
    // The endpoint, its two derivatives and progress form one coherent snapshot.
    const size_t bytes =
        reinterpret_cast<uintptr_t>(&state.Workspace) - reinterpret_cast<uintptr_t>(&state.ZReal);
    ReferenceSetupDetail::CheckCuda(
        cudaMemcpy(&state.ZReal, &state.DeviceResults->ZReal, bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(Newton endpoint)");
}

template <class P>
void
GpuNewtonSession<P>::InvokeChunk(uint64_t count)
{
    if (!Advance(count))
        throw FractalSharkSeriousException("Incomplete Newton diagnostic chunk");
    Publish();
}

// Both arithmetic engines use the same positive-resume, progress,
// cancellation and publication protocol. At iteration zero the session's
// zero endpoint remains authoritative even if the caller has stale outputs.
template <class SharkFloatParams, class Session>
uint64_t
RunNewtonSession(Session &session,
                 NewtonObservationTimer &sessionTimer,
                 NewtonPassMeasurements *measurements,
                 uint64_t period,
                 mpf_t outZReal,
                 mpf_t outZImag,
                 mpf_t outDzdcReal,
                 mpf_t outDzdcImag,
                 HDRFloat<double> &outD2Real,
                 HDRFloat<double> &outD2Imag,
                 uint64_t startIter,
                 bool (*shouldAbort)(),
                 void (*onProgress)(uint64_t, void *),
                 void *progressContext,
                 uint64_t progressInterval)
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
            throw FractalSharkSeriousException(oss.str());
        }
    }
    if (measurements)
        measurements->SessionNs += sessionTimer.LapNs();
    constexpr uint64_t ChunkSize = HpSharkNewtonResults<SharkFloatParams>::ChunkIterations;
    uint64_t done = startIter;
    uint64_t chunks = 0;
    uint64_t lastPublished = startIter;
    const auto publish = [&] {
        NewtonObservationTimer timer{measurements};
        session.Publish();
        combo.ZReal.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outZReal[0]));
        combo.ZImag.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outZImag[0]));
        combo.DzdcReal.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outDzdcReal[0]));
        combo.DzdcImag.HpGpuToMpf(*reinterpret_cast<mpf_t *>(&outDzdcImag[0]));
        outD2Real = HDRFloat<double>(combo.D2Real);
        outD2Imag = HDRFloat<double>(combo.D2Imag);
        if (measurements)
            measurements->PublicationNs += timer.LapNs();
    };
    while (done < period) {
        const uint64_t chunk = std::min(ChunkSize, period - done);
        // Return the last coherent checkpoint, never a count paired with stale coordinates.
        if (!session.Advance(chunk)) {
            FractalSharkLog::LogLine(__FILE__, __LINE__)
                << "Newton plan failed at iteration " << done + combo.OutputIterCount << " of "
                << period;
            return lastPublished;
        }
        done += chunk;
        ++chunks;

        const bool observe = onProgress && (progressInterval == 0 || chunks % progressInterval == 0);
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
EvaluateCriticalOrbitAndDerivs_GPU(const mpf_t cReal,
                                   const mpf_t cImag,
                                   uint64_t period,
                                   mpf_t outZReal,
                                   mpf_t outZImag,
                                   mpf_t outDzdcReal,
                                   mpf_t outDzdcImag,
                                   HDRFloat<double> &outD2Real,
                                   HDRFloat<double> &outD2Imag,
                                   const HpShark::LaunchParams &externalLaunchParams,
                                   ReferencePreparedTables<SharkFloatParams> *preparedTables,
                                   uint64_t startIter,
                                   bool (*shouldAbort)(),
                                   void (*onProgress)(uint64_t, void *),
                                   void *progressContext,
                                   uint64_t progressInterval)
{
    if (startIter > period)
        return startIter;

    auto *measurements = externalLaunchParams.Measurements;
    NewtonObservationTimer sessionTimer{measurements};
    auto hpCR = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto hpCI = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    hpCR->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&cReal[0]), InjectNoiseInLowOrder::Disable);
    hpCI->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(&cImag[0]), InjectNoiseInLowOrder::Disable);

    std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> ownedPreparedTables;
    if (preparedTables == nullptr) {
        ownedPreparedTables = PrepareHpSharkReferenceTables<SharkFloatParams>(
            externalLaunchParams, *hpCR, *hpCI, SharkFloatParams::GlobalNumUint32);
        preparedTables = ownedPreparedTables.get();
    }
    GpuNewtonSession<SharkFloatParams> session(externalLaunchParams, *hpCR, *hpCI, *preparedTables);
    return RunNewtonSession<SharkFloatParams>(session,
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
                                              progressContext,
                                              progressInterval);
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
                                   HDRFloat<double> &outD2Real,
                                   HDRFloat<double> &outD2Imag,
                                   const HpShark::LaunchParams &externalLaunchParams,
                                   uint32_t actualPrecisionLimbs,
                                   uint64_t startIter,
                                   bool (*shouldAbort)(),
                                   void (*onProgress)(uint64_t, void *),
                                   void *progressContext,
                                   uint64_t progressInterval)
{
    if (startIter > period)
        return startIter;

    auto *measurements = externalLaunchParams.Measurements;
    NewtonObservationTimer tableTimer{measurements};
    // A cached transform only removes setup at this exact width on
    // this device. A different precision pass gets a fresh quote.
    struct Owned final : RefinementWorkspace::Tables {
        int Device{};
        uint32_t Limbs{};
        int32_t Blocks{};
        int32_t Threads{};
        std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> Prepared;
    };
    auto *owner = externalLaunchParams.Refinement;
    auto *entry = owner ? dynamic_cast<Owned *>(owner->Prepared.get()) : nullptr;
    int device = 0;
    if (owner)
        ReferenceSetupDetail::CheckCuda(cudaGetDevice(&device), "cudaGetDevice(Newton)");
    const bool reusable = entry && entry->Device == device && entry->Limbs == actualPrecisionLimbs &&
                          entry->Blocks == externalLaunchParams.NumBlocks &&
                          entry->Threads == externalLaunchParams.ThreadsPerBlock;
    if constexpr (SharkFloatParams::GlobalNumUint32 <= Columns::MaxActive) {
        const auto plan = Columns::Session<SharkFloatParams>::Select(
            actualPrecisionLimbs,
            period - startIter,
            reusable ? OrbitTables::Reuse : OrbitTables::Fresh,
            externalLaunchParams.Arithmetic);
        if (plan.Blocks) {
            if (measurements) {
                measurements->Arithmetic = Columns::Product::Complete;
                measurements->TablesNs += tableTimer.LapNs();
            }
            NewtonObservationTimer sessionTimer{measurements};
            auto real = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            auto imag = std::make_unique<HpSharkFloat<SharkFloatParams>>();
            real->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(cReal), InjectNoiseInLowOrder::Disable);
            imag->MpfToHpGpu(*reinterpret_cast<const mpf_t *>(cImag), InjectNoiseInLowOrder::Disable);
            Columns::Session<SharkFloatParams> session(
                externalLaunchParams, typename SharkFloatParams::Float{}, *real, *imag, plan);
            return RunNewtonSession<SharkFloatParams>(session,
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
                                                      progressContext,
                                                      progressInterval);
        }
    } else if (externalLaunchParams.Arithmetic == Columns::Product::Complete) {
        throw FractalSharkSeriousException("GPU Direct Newton pass exceeds 4096 limbs.");
    }
    std::unique_ptr<ReferencePreparedTables<SharkFloatParams>> fresh;
    ReferencePreparedTables<SharkFloatParams> *prepared = nullptr;
    if (!externalLaunchParams.Refinement) {
        fresh = PrepareHpSharkReferenceTables<SharkFloatParams>(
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
            next->Prepared = PrepareHpSharkReferenceTables<SharkFloatParams>(
                externalLaunchParams, cReal, cImag, actualPrecisionLimbs);
            entry = next.get();
            owner->Prepared = std::move(next);
        } else if (measurements) {
            measurements->ReusedTables = true;
        }
        prepared = entry->Prepared.get();
    }
    if (measurements) {
        measurements->Arithmetic = Columns::Product::Transform;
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
                                                                progressContext,
                                                                progressInterval);
}

} // namespace HpShark
