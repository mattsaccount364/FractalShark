#pragma once

#include "ConsoleLog.h"
#include "Exceptions.h"
#include "HpSharkFloat.h"
#include "KernelHpSharkReferenceOrbit.h"
#include "KernelInvoke.h"
#include "KernelInvokeInternal.h"
#include "KernelInvokeReferenceSetup.h"
#include "LaunchParams.h"
#include "Logging.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <sstream>
#include <type_traits>

namespace HpShark::NTT {

// Shared by exceptional setup rollback and normal session destruction.
// A failed release must not mask a launch or transfer error.
inline void
DestroyReferenceStream(cudaStream_t stream) noexcept
{
    const auto result = cudaStreamDestroy(stream);
    if (result != cudaSuccess)
        LogCudaError("cudaStreamDestroy(reference)", static_cast<uint32_t>(result), __FILE__, __LINE__);
}

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>
InitHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                           const typename SharkFloatParams::Float hdrRadiusY,
                           const mpf_t srcX,
                           const mpf_t srcY,
                           uint32_t actualPrecisionLimbs)
{
    auto inputX = std::make_unique<HpSharkFloat<SharkFloatParams>>();
    auto inputY = std::make_unique<HpSharkFloat<SharkFloatParams>>();

    // Convert srcX and srcY to HpSharkFloat
    inputX->MpfToHpGpu(srcX, InjectNoiseInLowOrder::Enable);
    inputY->MpfToHpGpu(srcY, InjectNoiseInLowOrder::Enable);

    return InitHpSharkReferenceKernel<SharkFloatParams>(
        launchParams, hdrRadiusY, *inputX, *inputY, actualPrecisionLimbs);
}

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>
InitHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                           const typename SharkFloatParams::Float hdrRadiusY,
                           const HpSharkFloat<SharkFloatParams> &xNum,
                           const HpSharkFloat<SharkFloatParams> &yNum,
                           uint32_t actualPrecisionLimbs)
{
    auto prepared =
        PrepareHpSharkReferenceTables<SharkFloatParams>(launchParams, xNum, yNum, actualPrecisionLimbs);
    const size_t storageBytes = prepared->GetStorageBytes();
    auto combo =
        InitHpSharkReferenceKernel<SharkFloatParams>(launchParams, hdrRadiusY, xNum, yNum, *prepared);
    combo->Workspace = prepared->ReleaseDescriptor();
    combo->OwnedWorkspaceStorage = prepared->ReleaseStorage();
    combo->OwnedWorkspaceStorageBytes = storageBytes;
    return combo;
}

template <class SharkFloatParams>
std::unique_ptr<HpSharkReferenceResults<SharkFloatParams>>
InitHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                           const typename SharkFloatParams::Float hdrRadiusY,
                           const HpSharkFloat<SharkFloatParams> &xNum,
                           const HpSharkFloat<SharkFloatParams> &yNum,
                           ReferencePreparedTables<SharkFloatParams> &preparedTables)
{
    auto combo = std::make_unique<HpSharkReferenceResults<SharkFloatParams>>();

    combo->RadiusY = hdrRadiusY;
    combo->CReal = xNum;
    combo->CImag = yNum;
    combo->ZReal = xNum;
    combo->ZImag = yNum;
    combo->PeriodicityStatus = PeriodicityResult::Unknown;
    combo->DzdcX = typename SharkFloatParams::Float{1};
    combo->DzdcY = typename SharkFloatParams::Float{0};
    combo->OutputIterCount = 0;
    combo->MaxRuntimeIters = 0; // Set below
    combo->Workspace = preparedTables.GetDeviceDescriptor();
    combo->OwnedWorkspaceStorage = nullptr;
    combo->OwnedWorkspaceStorageBytes = 0;

    // Allocate the globally shared debug/checksum scratch used by the reference kernel.
    constexpr size_t BytesToAllocate = HpShark::AdditionalUInt64Global * sizeof(uint64_t);
    auto debugStorage = HpShark::RefOrbitArithmetic::AllocateDevice<uint64_t>(
        BytesToAllocate, "cudaMalloc(reference debug storage)");
    combo->DeviceDebugStorage = debugStorage.get();
    constexpr int InitialByte = HpShark::TestInitCudaMemory ? 0xCD : 0;
    HpShark::RefOrbitArithmetic::CheckCuda(cudaMemset(debugStorage.get(), InitialByte, BytesToAllocate),
                                           "cudaMemset(reference debug storage)");

    // Host only
    combo->KernelArgs[0] = (void *)&combo->DeviceResults;
    combo->KernelArgs[1] = (void *)&combo->DeviceDebugStorage;
    static_assert(sizeof(cudaStream_t) == sizeof(combo->Stream),
                  "cudaStream_t size mismatch with combo->Stream");

    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&DestroyReferenceStream)> ownedStream(
        nullptr, &DestroyReferenceStream);
    if constexpr (HpShark::CustomStream) {
        cudaStream_t stream = nullptr;
        HpShark::RefOrbitArithmetic::CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate(reference)");
        ownedStream.reset(stream);
    }
    combo->Stream = reinterpret_cast<uintptr_t>(ownedStream.get());

    auto deviceResults =
        HpShark::RefOrbitArithmetic::AllocateDevice<HpSharkReferenceResults<SharkFloatParams>>(
            sizeof(*combo), "cudaMalloc(reference results)");
    combo->DeviceResults = deviceResults.get();
    HpShark::RefOrbitArithmetic::CheckCuda(
        cudaMemcpy(deviceResults.get(), combo.get(), sizeof(*combo), cudaMemcpyHostToDevice),
        "cudaMemcpy(initial reference results H2D)");

    if constexpr (HpShark::CustomStream) {
        cudaDeviceProp prop{};
        int deviceId = 0;
        HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDevice(&deviceId), "cudaGetDevice(reference)");
        HpShark::RefOrbitArithmetic::CheckCuda(cudaGetDeviceProperties(&prop, deviceId),
                                               "cudaGetDeviceProperties(reference)");
        // Set L2 persisting cache to cover our actual working set, not the full L2.
        const size_t workingSetBytes =
            sizeof(HpSharkReferenceResults<SharkFloatParams>) + BytesToAllocate;
        const size_t persistingSize =
            (workingSetBytes < static_cast<size_t>(prop.persistingL2CacheMaxSize))
                ? workingSetBytes
                : static_cast<size_t>(prop.persistingL2CacheMaxSize);
        // The L2 reservation is a cache hint. Keep the existing stream
        // policy on unsupported devices, but make a rejected hint visible.
        const auto limit = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingSize);
        if (limit != cudaSuccess)
            LogCudaError("cudaDeviceSetLimit(reference persisting L2)",
                         static_cast<uint32_t>(limit),
                         __FILE__,
                         __LINE__);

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

        setAccess(combo->DeviceResults, sizeof(HpSharkReferenceResults<SharkFloatParams>));
        setAccess(combo->DeviceDebugStorage, BytesToAllocate);
    }

    // Shutdown owns these resources only after the initial copy and stream setup succeed.
    ownedStream.release();
    deviceResults.release();
    debugStorage.release();
    return combo;
}

// Both rendering and diagnostics read the full checkpoint. Preserve the
// host's owning workspace across the borrowed device mirror copy.
template <class SharkFloatParams>
void
InvokeHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                             HpSharkReferenceResults<SharkFloatParams> &combo,
                             uint64_t numIters,
                             CaptureWindow *capture)
{
    auto *deviceResults = combo.DeviceResults;
    if (capture) {
        constexpr auto capacity = HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters;
        if (!numIters || numIters > capacity)
            throw FractalShark::FractalSharkSeriousException("Invalid transform capture length");
        if (!capture->Data || !capture->Words || capture->Words > SharkFloatParams::GlobalNumUint32 ||
            capture->AnchorWords > SharkFloatParams::GlobalNumUint32)
            throw FractalShark::FractalSharkSeriousException("Invalid transform capture width");
        if (!combo.DeviceCapture.Data) {
            auto allocation = HpShark::RefOrbitArithmetic::AllocateDevice<uint32_t>(
                capture->Bytes(capacity), "cudaMalloc(transform capture)");
            const CaptureWindow window{allocation.get(), capture->Words, capture->AnchorWords};
            HpShark::RefOrbitArithmetic::CheckCuda(
                cudaMemcpy(
                    &deviceResults->DeviceCapture, &window, sizeof(window), cudaMemcpyHostToDevice),
                "cudaMemcpy(transform capture address)");
            combo.DeviceCapture = {allocation.release(), capture->Words, capture->AnchorWords};
        } else if (combo.DeviceCapture.Words != capture->Words ||
                   combo.DeviceCapture.AnchorWords != capture->AnchorWords) {
            throw FractalShark::FractalSharkSeriousException(
                "Transform capture width changed in session");
        }
    }
    auto *referenceWorkspace = combo.Workspace;
    void *referenceWorkspaceStorage = combo.OwnedWorkspaceStorage;
    const size_t ownedWorkspaceStorageBytes = combo.OwnedWorkspaceStorageBytes;
    {
        cudaError_t res = cudaMemcpy(
            &deviceResults->MaxRuntimeIters, &numIters, sizeof(uint64_t), cudaMemcpyHostToDevice);
        if (res != cudaSuccess) {
            std::ostringstream oss;
            oss << "cudaMemcpy(MaxRuntimeIters H2D) failed: " << cudaGetErrorString(res) << " (code "
                << static_cast<int>(res) << ")";
            throw FractalShark::FractalSharkSeriousException(oss.str());
        }
    }
    ComputeHpSharkReferenceGpuLoop<SharkFloatParams>(launchParams,
                                                     *reinterpret_cast<cudaStream_t *>(&combo.Stream),
                                                     combo.KernelArgs,
                                                     capture != nullptr);

    if (capture) {
        // Neither the full-width checkpoint nor the ordinary sample
        // array is a CPU input. At the largest bucket the four coordinates
        // alone would cost 8 MiB per batch. Keep the session device-resident.
        HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(&combo.OutputIterCount,
                                                          &deviceResults->OutputIterCount,
                                                          sizeof(combo.OutputIterCount),
                                                          cudaMemcpyDeviceToHost),
                                               "cudaMemcpy(transform capture length)");
        const auto written = combo.OutputIterCount;
        if (written > numIters)
            throw FractalShark::FractalSharkSeriousException("Invalid transform capture count");
        if (written)
            HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(capture->Data,
                                                              combo.DeviceCapture.Data,
                                                              capture->Bytes(written),
                                                              cudaMemcpyDeviceToHost),
                                                   "cudaMemcpy(transform capture)");
        if (written < numIters) {
            // A range stop already includes the failed probe. Only an
            // unsupported alignment needs an extra marker for ST replay.
            HpShark::RefOrbitArithmetic::CheckCuda(cudaMemcpy(&combo.PeriodicityStatus,
                                                              &deviceResults->PeriodicityStatus,
                                                              sizeof(combo.PeriodicityStatus),
                                                              cudaMemcpyDeviceToHost),
                                                   "cudaMemcpy(transform capture stop)");
            if (combo.PeriodicityStatus == PeriodicityResult::Unknown) {
                std::fill_n(capture->Row(written), 2 * (capture->Words + 1), 0u);
                ++combo.OutputIterCount;
            }
        }
        if (!combo.OutputIterCount)
            throw FractalShark::FractalSharkSeriousException("Transform capture made no progress");
        FractalShark::Log::GpuProgress();
        return;
    }

    {
        cudaError_t res = cudaMemcpy(&combo,
                                     deviceResults,
                                     sizeof(HpSharkReferenceResults<SharkFloatParams>),
                                     cudaMemcpyDeviceToHost);
        if (res != cudaSuccess) {
            std::ostringstream oss;
            oss << "cudaMemcpy(deviceResults D2H) failed: " << cudaGetErrorString(res) << " (code "
                << static_cast<int>(res) << ")";
            throw FractalShark::FractalSharkSeriousException(oss.str());
        }
    }
    if (combo.OutputIterCount && combo.PeriodicityStatus != PeriodicityResult::Unknown)
        FractalShark::Log::GpuProgress();
    // The device copy borrows the workspace. Keep ownership exclusively in the host session.
    combo.Workspace = referenceWorkspace;
    combo.OwnedWorkspaceStorage = referenceWorkspaceStorage;
    combo.OwnedWorkspaceStorageBytes = ownedWorkspaceStorageBytes;
}

template <class SharkFloatParams>
void
ShutdownHpSharkReferenceKernel(const HpShark::LaunchParams &launchParams,
                               HpSharkReferenceResults<SharkFloatParams> &combo,
                               DebugGpuCombo *debugCombo)
{
    HpShark::CudaDevicePtr<uint32_t> capture{combo.DeviceCapture.Data};
    combo.DeviceCapture = {};
    if (debugCombo != nullptr) {
        if constexpr (HpShark::DebugChecksums) {
            constexpr size_t debugStateCount = static_cast<size_t>(DebugStatePurpose::NumPurposes);
            debugCombo->States.resize(debugStateCount);
            const cudaError_t copyResult =
                cudaMemcpy(debugCombo->States.data(),
                           &combo.DeviceDebugStorage[HpShark::AdditionalChecksumsOffset],
                           debugStateCount * sizeof(DebugStateRaw),
                           cudaMemcpyDeviceToHost);
            if (copyResult != cudaSuccess) {
                debugCombo->States.clear();
                LogCudaError("cudaMemcpy(reference checksum states D2H)",
                             static_cast<uint32_t>(copyResult),
                             __FILE__,
                             __LINE__);
            }
        }

        if constexpr (HpShark::DebugGlobalState) {
            debugCombo->MultiplyCounts.resize(SharkFloatParams::NumDebugMultiplyCounts);
            const auto result =
                cudaMemcpy(debugCombo->MultiplyCounts.data(),
                           &combo.DeviceDebugStorage[HpShark::AdditionalDebugCountsOffset],
                           SharkFloatParams::NumDebugMultiplyCounts * sizeof(DebugGlobalCountRaw),
                           cudaMemcpyDeviceToHost);
            if (result != cudaSuccess) {
                debugCombo->MultiplyCounts.clear();
                LogCudaError("cudaMemcpy(reference multiply counts D2H)",
                             static_cast<uint32_t>(result),
                             __FILE__,
                             __LINE__);
            }
        }
    }

    // GpuOrbitSession calls this from its destructor. Check every
    // release independently, including after a prior CUDA failure.
    // Only an owning session may free the workspace descriptor.
    if (combo.OwnedWorkspaceStorage) {
        CudaDeviceDeleter::Release(combo.Workspace, "cudaFree(reference workspace descriptor)");
        CudaDeviceDeleter::Release(combo.OwnedWorkspaceStorage, "cudaFree(reference workspace storage)");
        combo.OwnedWorkspaceStorage = nullptr;
        combo.OwnedWorkspaceStorageBytes = 0;
    }
    combo.Workspace = nullptr;
    CudaDeviceDeleter::Release(combo.DeviceResults, "cudaFree(reference results)");
    combo.DeviceResults = nullptr;
    CudaDeviceDeleter::Release(combo.DeviceDebugStorage, "cudaFree(reference debug storage)");
    combo.DeviceDebugStorage = nullptr;
    if constexpr (HpShark::CustomStream) {
        DestroyReferenceStream(reinterpret_cast<cudaStream_t>(combo.Stream));
        combo.Stream = 0;
    }
}

} // namespace HpShark::NTT
