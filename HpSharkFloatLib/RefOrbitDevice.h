#pragma once

#include "Exceptions.h"
#include "Logging.h"

#include <cuda_runtime.h>
#include <memory>
#include <sstream>

// Both orbit engines own device storage for exactly one session. Device
// pointers carry their deleter through allocation failures and early returns.
namespace HpShark {

struct CudaDeviceDeleter {
    // cudaFree can surface earlier asynchronous failures. Destructors
    // must report them without interrupting release of the other buffers.
    static void
    Release(void *pointer, const char *operation) noexcept
    {
        if (pointer) {
            const auto result = cudaFree(pointer);
            if (result != cudaSuccess)
                LogCudaError(operation, static_cast<uint32_t>(result), __FILE__, __LINE__);
        }
    }

    template <typename T>
    void
    operator()(T *pointer) const noexcept
    {
        Release(pointer, "cudaFree(orbit device buffer)");
    }
};

template <typename T> using CudaDevicePtr = std::unique_ptr<T, CudaDeviceDeleter>;

namespace RefOrbitArithmetic {
inline void
CheckCuda(cudaError_t error, const char *operation)
{
    if (error == cudaSuccess)
        return;

    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(error) << " (code "
            << static_cast<int>(error) << ")";
    throw FractalShark::FractalSharkSeriousException(message.str());
}

template <class T>
CudaDevicePtr<T>
AllocateDevice(size_t bytes, const char *operation)
{
    void *devicePointer = nullptr;
    CheckCuda(cudaMalloc(&devicePointer, bytes), operation);
    return CudaDevicePtr<T>{static_cast<T *>(devicePointer)};
}

// Capture batches probe Z before advancing. After a complete batch the two
// device components are the *next* unconsumed Z. Transfer only those fields:
// a session owns its original c, stream, workspace and active-width tables.
// Never round-trip the kernel's pointers or derivative through a checkpoint.
template <class Results>
void
DownloadCaptureState(Results &state)
{
    const auto *device = state.DeviceResults;
    CheckCuda(cudaMemcpy(&state.ZReal, &device->ZReal, sizeof(state.ZReal), cudaMemcpyDeviceToHost),
              "cudaMemcpy(capture real checkpoint)");
    CheckCuda(cudaMemcpy(&state.ZImag, &device->ZImag, sizeof(state.ZImag), cudaMemcpyDeviceToHost),
              "cudaMemcpy(capture imaginary checkpoint)");
}

template <class Results>
void
UploadCaptureState(Results &state)
{
    auto *device = state.DeviceResults;
    CheckCuda(cudaMemcpy(&device->ZReal, &state.ZReal, sizeof(state.ZReal), cudaMemcpyHostToDevice),
              "cudaMemcpy(resume capture real)");
    CheckCuda(cudaMemcpy(&device->ZImag, &state.ZImag, sizeof(state.ZImag), cudaMemcpyHostToDevice),
              "cudaMemcpy(resume capture imaginary)");
}

} // namespace RefOrbitArithmetic
} // namespace HpShark
