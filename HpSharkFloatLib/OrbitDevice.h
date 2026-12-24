#pragma once

#include "Exceptions.h"
#include <cuda_runtime.h>
#include <memory>
#include <sstream>

// Both orbit engines own device storage for exactly one session. Device
// pointers carry their deleter through allocation failures and early returns.
namespace HpShark {

struct CudaDeviceDeleter {
    template <typename T>
    void
    operator()(T *pointer) const noexcept
    {
        if (pointer != nullptr)
            cudaFree(pointer);
    }
};

template <typename T> using CudaDevicePtr = std::unique_ptr<T, CudaDeviceDeleter>;

namespace OrbitArithmetic {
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

} // namespace OrbitArithmetic
} // namespace HpShark
