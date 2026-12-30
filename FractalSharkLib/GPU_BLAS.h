#pragma once

#include "BLAS.h"
#include <vector>

namespace FractalShark {

// One pointer per level fits in the existing per-block shared directory.
// BLAS::Init uses at most 32 levels for the supported GPU BLA v1 depths.
inline constexpr uint32_t GpuBlaMaxLevels = 32;

template <typename IterType, class T> class GPU_BLAS {
public:
    GPU_BLAS(const std::vector<std::vector<BLA<T>>> &levels, cudaStream_t stream);
    ~GPU_BLAS();

    // Kernel arguments borrow the upload. Only the host owner schedules frees.
    GPU_BLAS(const GPU_BLAS &other);
    GPU_BLAS(GPU_BLAS &&other) = delete;
    GPU_BLAS &operator=(const GPU_BLAS &other) = delete;
    GPU_BLAS &operator=(GPU_BLAS &&other) = delete;

    uint32_t
    CheckValid() const
    {
        return m_Err;
    }

#ifdef __CUDA_ARCH__
    CUDA_CRAP const BLA<T> *LookupBackwards(const BLA<T> *__restrict__ *levels,
                                            IterType cursor,
                                            T deltaSquared) const;

    CUDA_CRAP void
    CopyLevels(const BLA<T> *__restrict__ *levels) const
    {
        // The first warp can stage the whole directory in one coalesced read.
        const auto thread = threadIdx.y * blockDim.x + threadIdx.x;
        for (auto i = thread; i < m_LevelCount; i += blockDim.x * blockDim.y)
            levels[i] = m_B[i];
    }
#endif

private:
    BLA<T> *m_BMem{};
    BLA<T> **m_B{};
    uint32_t m_LevelCount{};
    cudaError_t m_Err{cudaSuccess};
    cudaStream_t m_Stream;
    const bool m_Owned;
};

} // namespace FractalShark
